#!/usr/bin/env python3
"""
RAG Management Service - Upload PDFs, Configure Preprocessing, Monitor Status
"""
import os
import shlex
import subprocess
import json
import time
from pathlib import Path
from datetime import datetime
from typing import List, Optional
import shutil

from fastapi import FastAPI, File, UploadFile, HTTPException, Form, BackgroundTasks, Request
from fastapi.responses import HTMLResponse, JSONResponse, RedirectResponse, StreamingResponse, PlainTextResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel
from starlette.middleware.sessions import SessionMiddleware
import psutil

app = FastAPI(title="RAG Management Service")

# Security: Use environment variables for secrets
SESSION_SECRET_KEY = os.getenv("SESSION_SECRET_KEY", "rag-management-secret-key-change-in-production-CHANGE-THIS")
# Normalize password: strip whitespace so env and form input match
ADMIN_PASSWORD = (os.getenv("ADMIN_PASSWORD") or "nilscollins").strip()

if ADMIN_PASSWORD == "nilscollins" and os.getenv("ADMIN_PASSWORD") is None:
    import warnings
    warnings.warn("⚠️  WARNING: Using default admin password! Set ADMIN_PASSWORD environment variable in production!")

if SESSION_SECRET_KEY == "rag-management-secret-key-change-in-production-CHANGE-THIS":
    import warnings
    warnings.warn("⚠️  WARNING: Using default session secret! Set SESSION_SECRET_KEY environment variable in production!")

app.add_middleware(SessionMiddleware, secret_key=SESSION_SECRET_KEY)

# Paths — BASE_DIR can be overridden via env var for Docker deployments
BASE_DIR = Path(os.getenv("BASE_DIR", str(Path(__file__).parent.parent)))
PDF_DIR = BASE_DIR / "pdfs"
DATA_DIR = BASE_DIR / "data"
MODELS_DIR = BASE_DIR / "models"
ACTIVE_LLM_CONFIG = DATA_DIR / "active_llm_model.txt"
ACTIVE_LLM_TAG_CONFIG = DATA_DIR / "active_llm_tag.txt"
PREPROCESS_DIR = BASE_DIR / "preprocess"
RAG_API_DIR = BASE_DIR / "rag-api"
LOGS_DIR = BASE_DIR / "logs"
DOCKER_COMPOSE_FILE = BASE_DIR / "docker-compose.yml"
# Must match top-level `name:` in docker-compose.yml so compose run from
# /workspace (management container) targets the same project as on the host.
COMPOSE_PROJECT_NAME = os.getenv("COMPOSE_PROJECT_NAME", "llmsforexportcontrolreasearch")
# compose service names allowed for admin "docker compose pull"
DOCKER_PULL_SERVICES = frozenset({"open-webui", "grobid"})
BASILISK_PYTHON = Path(os.getenv("BASILISK_PYTHON", str(BASE_DIR / "basilisk" / "bin" / "python3")))
PREPROCESS_LOG_FILE = LOGS_DIR / "preprocessing.log"


def resolve_docker_cli() -> Optional[str]:
    """Locate docker client: DOCKER_BIN env, PATH, then /usr/local/bin and /usr/bin."""
    override = (os.environ.get("DOCKER_BIN") or "").strip()
    if override:
        p = Path(override)
        if p.is_file() and os.access(p, os.X_OK):
            return str(p.resolve())
    w = shutil.which("docker")
    if w:
        return w
    for candidate in ("/usr/local/bin/docker", "/usr/bin/docker"):
        p = Path(candidate)
        if p.is_file() and os.access(p, os.X_OK):
            return str(p)
    return None


def get_disk_usage_dict() -> Optional[dict]:
    """Free/total disk for the project filesystem (shared with /api/stats for the public dashboard)."""
    try:
        proj = shutil.disk_usage(BASE_DIR)
        root = shutil.disk_usage("/")
    except OSError:
        return None

    def gb(n: int) -> float:
        return round(n / (1024**3), 2)

    def pct(used: int, total: int) -> float:
        return round(100.0 * used / total, 1) if total else 0.0

    project_path = str(BASE_DIR.resolve())
    same_fs = proj.total == root.total and abs(proj.free - root.free) < 4 * 1024 * 1024
    return {
        "project_path": project_path,
        "free_gb": gb(proj.free),
        "total_gb": gb(proj.total),
        "percent_used": pct(proj.used, proj.total),
        "root_free_gb": gb(root.free),
        "root_total_gb": gb(root.total),
        "root_percent_used": pct(root.used, root.total),
        "same_filesystem_as_root": same_fs,
    }
LLAMA_DIR = BASE_DIR / "llama.cpp"
VISION_SERVER_SCRIPT = LLAMA_DIR / "start_vision_server.sh"

# Ensure directories exist
PDF_DIR.mkdir(exist_ok=True)
DATA_DIR.mkdir(exist_ok=True)
LOGS_DIR.mkdir(exist_ok=True)

# Global state
rag_process = None
preprocessing_status = {
    "running": False,
    "progress": 0,
    "message": "Idle",
    "last_run": None,
    "log": []
}


def _preprocess_log_reset(initial_lines: List[str]):
    """Reset in-memory preprocessing log and start a new section in logs/preprocessing.log."""
    preprocessing_status["log"] = []
    LOGS_DIR.mkdir(parents=True, exist_ok=True)
    ts = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    try:
        with open(PREPROCESS_LOG_FILE, "a", encoding="utf-8") as f:
            f.write(f"\n=== Preprocessing run {ts} ===\n")
    except Exception:
        pass
    for line in initial_lines:
        _preprocess_log_append(line)


def _preprocess_log_append(line: str):
    """Append a line to status log and persist it to logs/preprocessing.log."""
    if line is None:
        return
    s = str(line).rstrip("\n")
    preprocessing_status["log"].append(s)
    if len(preprocessing_status["log"]) > 50:
        preprocessing_status["log"] = preprocessing_status["log"][-50:]
    LOGS_DIR.mkdir(parents=True, exist_ok=True)
    ts = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    try:
        with open(PREPROCESS_LOG_FILE, "a", encoding="utf-8") as f:
            f.write(f"[{ts}] {s}\n")
    except Exception:
        pass


def _preprocess_log_extend(lines: List[str]):
    for line in lines:
        if line:
            _preprocess_log_append(line)


def _run_host_aware(cmd: List[str], *, cwd: Optional[str] = None, stream: bool = False):
    """Run command on host when inside Docker, otherwise run locally."""
    in_docker = os.path.exists("/.dockerenv")
    host_dir = os.getenv("HOST_PROJECT_DIR", "/home/nilsc/llmsforexportcontrolreasearch")
    host_dir_path = Path(host_dir)
    if not (host_dir_path / "preprocess").exists() and (host_dir_path.parent / "preprocess").exists():
        host_dir_path = host_dir_path.parent
    host_dir = str(host_dir_path)

    def _to_host(s: str) -> str:
        return s.replace("/workspace", host_dir) if in_docker else s

    if in_docker:
        host_cmd = [shlex.quote(_to_host(str(x))) for x in cmd]
        shell_cmd = " ".join(host_cmd)
        if cwd:
            shell_cmd = f"cd {shlex.quote(_to_host(cwd))} && {shell_cmd}"
        args = ["nsenter", "-t", "1", "-m", "-u", "-i", "-n", "--", "bash", "-lc", shell_cmd]
        if stream:
            return subprocess.Popen(
                args,
                stdout=subprocess.PIPE,
                stderr=subprocess.STDOUT,
                text=True,
                bufsize=1,
            )
        return subprocess.run(args, capture_output=True, text=True)

    if stream:
        return subprocess.Popen(
            cmd,
            cwd=cwd,
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            text=True,
            bufsize=1,
        )
    return subprocess.run(cmd, cwd=cwd, capture_output=True, text=True)


class PreprocessConfig(BaseModel):
    use_grobid: bool = True
    use_figure_detection: bool = True
    use_camelot: bool = True
    use_ocr: bool = True
    doclayout_model: str = "docstructbench"
    use_vision_analysis: bool = True
    vision_mode: str = "local"
    vision_server_url: str = "http://localhost:8081"


class RAGStatus(BaseModel):
    running: bool
    pid: Optional[int]
    uptime: Optional[float]
    memory_mb: Optional[float]
    cpu_percent: Optional[float]


def get_rag_status() -> RAGStatus:
    """Check if RAG API is running (matches rag-api or rag_api binary name)."""
    for proc in psutil.process_iter(['pid', 'name', 'cmdline', 'create_time']):
        try:
            cmdline = proc.info['cmdline'] or []
            cmd_str = " ".join(str(a) for a in cmdline)
            # Match actual RAG binary, not the cargo parent process
            if ("rag-api" in cmd_str or "rag_api" in cmd_str) and "cargo" not in cmd_str.lower():
                return RAGStatus(
                    running=True,
                    pid=proc.info['pid'],
                    uptime=time.time() - proc.info['create_time'],
                    memory_mb=proc.memory_info().rss / 1024 / 1024,
                    cpu_percent=proc.cpu_percent(interval=0.1)
                )
        except (psutil.NoSuchProcess, psutil.AccessDenied):
            continue
    return RAGStatus(running=False, pid=None, uptime=None, memory_mb=None, cpu_percent=None)


def count_pdfs() -> dict:
    """Count PDFs in various locations"""
    return {
        "total": len(list(PDF_DIR.rglob("*.pdf"))),
        "main": len(list(PDF_DIR.glob("*.pdf"))),
        "test": len(list((PDF_DIR / "test").glob("*.pdf"))) if (PDF_DIR / "test").exists() else 0,
        "problematic": len(list((PDF_DIR / "problematic").glob("*.pdf"))) if (PDF_DIR / "problematic").exists() else 0
    }


def count_data_files() -> dict:
    """Count processed data files"""
    return {
        "raw_jsonl": (DATA_DIR / "raw.jsonl").exists(),
        "docs_jsonl": (DATA_DIR / "docs.jsonl").exists(),
        "embeddings_npy": (DATA_DIR / "embeddings.npy").exists(),
        "metadata_json": (DATA_DIR / "meta.json").exists(),
        "chunks": count_lines(DATA_DIR / "docs.jsonl") if (DATA_DIR / "docs.jsonl").exists() else 0
    }


def count_lines(filepath: Path) -> int:
    """Count lines in a file"""
    try:
        with open(filepath) as f:
            return sum(1 for _ in f)
    except:
        return 0


def check_admin(request: Request):
    """Check if user is authenticated as admin"""
    if request.session.get("admin_authenticated") != True:
        raise HTTPException(status_code=403, detail="Admin authentication required")


@app.get("/admin/login", response_class=HTMLResponse)
async def admin_login_page():
    """Admin login page"""
    return """
<!DOCTYPE html>
<html>
<head>
    <title>Admin Login - RAG Management</title>
    <style>
        * { margin: 0; padding: 0; box-sizing: border-box; }
        body { font-family: -apple-system, BlinkMacSystemFont, 'Segoe UI', Roboto, Oxygen, Ubuntu, sans-serif; background: #0f1419; min-height: 100vh; display: flex; align-items: center; justify-content: center; }
        .login-container { background: #1a1f2e; padding: 40px; border-radius: 16px; box-shadow: 0 20px 60px rgba(0,0,0,0.5); border: 1px solid #2d3748; max-width: 400px; width: 100%; }
        h1 { color: #e2e8f0; margin-bottom: 8px; font-size: 24px; }
        .subtitle { color: #718096; font-size: 14px; margin-bottom: 24px; }
        input[type="password"] { width: 100%; padding: 12px; border: 1px solid #2d3748; border-radius: 8px; background: #0f1419; color: #e2e8f0; font-size: 14px; margin-bottom: 16px; }
        input[type="password"]:focus { outline: none; border-color: #0065BD; box-shadow: 0 0 0 3px rgba(0,101,189,0.2); }
        button { width: 100%; background: #0065BD; color: white; border: none; padding: 12px; border-radius: 8px; cursor: pointer; font-size: 14px; font-weight: 500; }
        button:hover { background: #0077e6; }
        .error { color: #fc8181; font-size: 13px; margin-top: 8px; }
        a { color: #0065BD; text-decoration: none; font-size: 13px; }
        a:hover { text-decoration: underline; }
    </style>
</head>
<body>
    <div class="login-container">
        <h1>Admin Login</h1>
        <div class="subtitle">Enter password to access admin controls</div>
        <form onsubmit="login(event)">
            <input type="password" id="password" placeholder="Password" required autofocus>
            <button type="submit">Login</button>
            <div id="error" class="error" style="display: none;"></div>
        </form>
        <div style="margin-top: 16px; text-align: center;">
            <a href="/">← Back to Dashboard</a>
        </div>
    </div>
    <script>
        async function login(event) {
            event.preventDefault();
            const password = document.getElementById('password').value;
            const errorDiv = document.getElementById('error');
            
            try {
                const response = await fetch('/api/admin/login', {
                    method: 'POST',
                    headers: { 'Content-Type': 'application/json' },
                    body: JSON.stringify({ password: password })
                });
                
                if (response.ok) {
                    window.location.href = '/admin';
                } else {
                    const data = await response.json();
                    errorDiv.textContent = data.detail || 'Invalid password';
                    errorDiv.style.display = 'block';
                }
            } catch (err) {
                errorDiv.textContent = 'Login failed: ' + err.message;
                errorDiv.style.display = 'block';
            }
        }
    </script>
</body>
</html>
    """


@app.post("/api/admin/login")
async def admin_login(request: Request, password_data: dict):
    """Handle admin login"""
    raw = password_data.get("password")
    password = (raw or "").strip()
    if password == ADMIN_PASSWORD:
        request.session["admin_authenticated"] = True
        return {"success": True}
    raise HTTPException(status_code=401, detail="Invalid password")


@app.post("/api/admin/logout")
async def admin_logout(request: Request):
    """Handle admin logout"""
    request.session.pop("admin_authenticated", None)
    return {"success": True}


@app.get("/admin", response_class=HTMLResponse)
async def admin_page(request: Request):
    """Admin page with RAG controls and model settings"""
    # Check authentication
    if request.session.get("admin_authenticated") != True:
        return RedirectResponse(url="/admin/login", status_code=302)
    
    return """
<!DOCTYPE html>
<html>
<head>
    <title>Admin - RAG Management Service</title>
    <style>
        * { margin: 0; padding: 0; box-sizing: border-box; }
        body { font-family: -apple-system, BlinkMacSystemFont, 'Segoe UI', Roboto, Oxygen, Ubuntu, sans-serif; background: #0f1419; min-height: 100vh; padding: 20px; }
        .container { max-width: 1400px; margin: 0 auto; background: #1a1f2e; border-radius: 16px; box-shadow: 0 20px 60px rgba(0,0,0,0.5); overflow: hidden; border: 1px solid #2d3748; }
        .header { background: linear-gradient(135deg, #c53030 0%, #9b2c2c 100%); color: white; padding: 30px 40px; border-bottom: 2px solid #e53e3e; }
        h1 { font-size: 32px; font-weight: 600; margin-bottom: 8px; color: white; }
        .subtitle { opacity: 0.9; font-size: 14px; color: #e2e8f0; }
        h2 { color: #e2e8f0; font-size: 20px; font-weight: 600; margin-bottom: 20px; }
        .section { background: #0f1419; padding: 24px; margin: 20px 0; border-radius: 12px; border: 1px solid #2d3748; box-shadow: 0 1px 3px rgba(0,0,0,0.3); }
        .card { background: #1a1f2e; padding: 20px; border-radius: 8px; margin: 12px 0; border: 1px solid #2d3748; }
        .status { display: flex; justify-content: space-between; align-items: center; flex-wrap: wrap; gap: 16px; }
        .status-badge { padding: 8px 16px; border-radius: 24px; font-weight: 600; font-size: 13px; display: inline-flex; align-items: center; gap: 6px; }
        .status-running { background: #22543d; color: #9ae6b4; border: 1px solid #38a169; }
        .status-stopped { background: #742a2a; color: #fc8181; border: 1px solid #e53e3e; }
        .status-details { color: #a0aec0; font-size: 13px; }
        button { background: #0065BD; color: white; border: none; padding: 11px 24px; border-radius: 8px; cursor: pointer; font-size: 14px; font-weight: 500; margin: 4px; transition: all 0.2s; box-shadow: 0 2px 4px rgba(0,101,189,0.3); }
        button:hover { background: #0077e6; transform: translateY(-1px); box-shadow: 0 4px 8px rgba(0,101,189,0.5); }
        button.danger { background: #c53030; box-shadow: 0 2px 4px rgba(197,48,48,0.3); }
        button.danger:hover { background: #e53e3e; box-shadow: 0 4px 8px rgba(197,48,48,0.5); }
        button:disabled { background: #2d3748; color: #4a5568; cursor: not-allowed; transform: none; box-shadow: none; }
        .checkbox-group { display: grid; grid-template-columns: repeat(auto-fit, minmax(200px, 1fr)); gap: 12px; margin: 16px 0; }
        .checkbox-label { display: flex; align-items: center; padding: 12px; background: #0f1419; border-radius: 8px; cursor: pointer; transition: all 0.2s; border: 1px solid #2d3748; color: #e2e8f0; }
        .checkbox-label:hover { background: #1a1f2e; border-color: #0065BD; }
        .checkbox-label input[type="checkbox"] { margin-right: 10px; width: 18px; height: 18px; cursor: pointer; }
        .badge { display: inline-block; padding: 4px 12px; border-radius: 12px; font-size: 12px; font-weight: 600; }
        .badge-success { background: #22543d; color: #9ae6b4; border: 1px solid #38a169; }
        .warning { background: #2d2416; border-left: 4px solid #d69e2e; padding: 16px; margin: 16px 0; border-radius: 8px; color: #fbd38d; font-size: 14px; display: flex; align-items: start; gap: 12px; border: 1px solid #3d3020; }
        .warning strong { color: #f6e05e; }
        .form-row { display: grid; grid-template-columns: repeat(auto-fit, minmax(250px, 1fr)); gap: 16px; margin: 16px 0; }
        .form-group { margin: 12px 0; }
        .form-group label { display: block; font-weight: 500; margin-bottom: 8px; color: #a0aec0; font-size: 14px; }
        input[type="text"], select { padding: 10px 12px; border: 1px solid #2d3748; border-radius: 8px; font-size: 14px; width: 100%; transition: all 0.2s; background: #0f1419; color: #e2e8f0; }
        input[type="text"]:focus, select:focus { outline: none; border-color: #0065BD; box-shadow: 0 0 0 3px rgba(0,101,189,0.2); }
        .log { background: #0a0e14; color: #e2e8f0; padding: 20px; border-radius: 8px; max-height: 400px; overflow-y: auto; font-family: 'Courier New', monospace; font-size: 13px; line-height: 1.6; border: 1px solid #2d3748; }
        .progress-bar { width: 100%; height: 8px; background: #2d3748; border-radius: 4px; overflow: hidden; margin: 16px 0; }
        .progress-fill { height: 100%; background: linear-gradient(90deg, #0065BD 0%, #0077e6 100%); transition: width 0.3s; box-shadow: 0 0 10px rgba(0,101,189,0.6); }
        .progress-text { font-size: 13px; color: #a0aec0; margin-top: 8px; }
        .log-actions { margin-bottom: 10px; display: flex; gap: 8px; flex-wrap: wrap; }
        a { color: #0065BD; text-decoration: none; }
        a:hover { text-decoration: underline; }
    </style>
</head>
<body>
    <div class="container">
        <div class="header">
            <h1>Admin Panel</h1>
            <div class="subtitle">RAG Server Controls & Model Configuration</div>
            <div style="margin-top: 12px;">
                <a href="/" style="color: white; text-decoration: none; padding: 8px 16px; background: rgba(255,255,255,0.2); border-radius: 6px; font-size: 14px; font-weight: 500; margin-right: 8px;">← Dashboard</a>
                <button onclick="logout()" style="padding: 8px 16px; font-size: 14px;">Logout</button>
            </div>
        </div>
        
        <div style="padding: 30px 40px;">
            <div class="section">
                <h2>Docker images (Open WebUI &amp; GROBID)</h2>
                <p style="color: #a0aec0; font-size: 13px; margin-bottom: 12px;">Streams <code>docker compose pull</code> then <code>docker compose up -d</code>. Requires host <code>/var/run/docker.sock</code>.</p>
                <label class="checkbox-label" style="display: inline-flex; margin-bottom: 10px; max-width: none;"><input type="checkbox" id="docker-pull-only" style="width: auto;"> Pull only (skip <code>up -d</code>)</label>
                <div style="display: flex; gap: 8px; flex-wrap: wrap; align-items: center;">
                    <button type="button" onclick="pullDockerImages(['open-webui'])" id="pull-open-webui-btn">Pull Open WebUI</button>
                    <button type="button" onclick="pullDockerImages(['grobid'])" id="pull-grobid-btn">Pull GROBID</button>
                    <button type="button" onclick="pullDockerImages(['open-webui','grobid'])" id="pull-both-btn">Pull both</button>
                </div>
                <div id="docker-pull-msg" style="margin-top: 10px; font-size: 14px; color: #a0aec0;">Ready.</div>
                <div id="docker-pull-phase" style="margin-top: 6px; font-size: 13px; color: #718096; font-style: italic;"></div>
                <pre id="docker-pull-log" class="log" style="margin-top: 10px; max-height: 280px; display: none; white-space: pre-wrap;"></pre>
            </div>

            <div class="section">
                <h2>RAG API Status</h2>
                <div class="card">
                    <div style="margin-bottom: 16px; padding: 16px; background: #0f1419; border-radius: 8px; border: 1px solid #2d3748;">
                        <div style="color: #718096; font-size: 12px; text-transform: uppercase; letter-spacing: 1px; margin-bottom: 6px;">Active Model</div>
                        <div id="active-model-display" style="color: #e2e8f0; font-size: 22px; font-weight: 700;">Loading...</div>
                        <div id="active-model-tag" style="color: #0065BD; font-size: 13px; margin-top: 4px;"></div>
                    </div>
                    <div class="status">
                        <div>
                            <span class="status-badge" id="rag-status">Loading...</span>
                            <div class="status-details" id="rag-details"></div>
                        </div>
                        <div>
                            <button onclick="startRAG()">Start RAG</button>
                            <button class="danger" onclick="stopRAG()">Stop RAG</button>
                            <button onclick="restartRAG()">Restart RAG</button>
                        </div>
                    </div>
                    <div id="rag-action-msg" style="margin-top: 10px; font-size: 14px;"></div>
                </div>
            </div>

            <div class="section">
                <h2>RAG Log</h2>
                <div class="log-actions">
                    <button type="button" onclick="openAdminLog('rag', false)">Open Log</button>
                    <button type="button" onclick="openAdminLog('rag', true)">Download Log</button>
                </div>
                <div class="log" id="rag-log">Loading...</div>
            </div>

            <div class="section">
                <h2>Model Configuration</h2>
                <p style="color: #a0aec0; margin-bottom: 24px;">Select which LLM model to load for RAG. Only one model can be loaded at a time. Restart RAG API to apply.</p>
                
                <div class="card" style="margin-bottom: 20px;">
                    <h3 style="color: #e2e8f0; font-size: 16px; margin-bottom: 16px;">Active LLM Model</h3>
                    <p style="color: #a0aec0; font-size: 13px; margin-bottom: 12px;">Select or upload a GGUF model. Stored in <code>models/</code>.</p>
                    <div class="form-row" style="align-items: flex-end;">
                        <div class="form-group" style="flex: 1;">
                            <label>Model</label>
                            <select id="llm-model-select" style="max-width: 400px;">
                                <option value="">Loading...</option>
                            </select>
                        </div>
                        <div class="form-group" style="max-width: 200px;">
                            <label>Custom tag (optional)</label>
                            <input type="text" id="llm-custom-tag" placeholder="e.g. my-model">
                        </div>
                        <div>
                            <button onclick="applyLlmModel(false)" id="applyLlmBtn">Apply</button>
                            <button onclick="applyLlmModel(true)" id="applyRestartBtn">Apply &amp; Restart RAG</button>
                        </div>
                    </div>
                    <div style="margin-top: 16px;">
                        <label style="display: block; margin-bottom: 8px; color: #a0aec0; font-size: 14px;">Upload new GGUF</label>
                        <input type="file" id="llm-upload-input" accept=".gguf" style="margin-right: 12px; padding: 8px;">
                        <button onclick="uploadLlmModel()" id="uploadLlmBtn">Upload</button>
                    </div>
                    <div id="llm-model-status" style="margin-top: 12px; font-size: 14px;"></div>
                    <p style="color: #718096; font-size: 12px; margin-top: 12px;">Use the custom tag (or auto-derived from filename) in Open WebUI when adding the model.</p>
                </div>
            </div>

            <div class="section">
                <h2>Preprocessing Pipeline</h2>
                
                <div class="warning">
                    <span style="font-size: 20px;">⚠</span>
                    <div>
                        <strong>Important:</strong> Stop the RAG API before running preprocessing to avoid conflicts and data corruption. Vision server must be started separately if using remote vision mode.
                    </div>
                </div>

                <h3 style="margin: 24px 0 12px 0; color: #4a5568; font-size: 16px;">Extraction Features</h3>
                <div class="checkbox-group">
                    <label class="checkbox-label"><input type="checkbox" id="use_grobid" checked> GROBID Structure</label>
                    <label class="checkbox-label"><input type="checkbox" id="use_figure_detection" checked> Figure Detection</label>
                    <label class="checkbox-label"><input type="checkbox" id="use_vision_analysis" checked> Vision Analysis</label>
                    <label class="checkbox-label"><input type="checkbox" id="use_camelot" checked> Table Extraction</label>
                    <label class="checkbox-label"><input type="checkbox" id="use_ocr" checked> OCR</label>
                </div>

                <h3 style="margin: 24px 0 12px 0; color: #4a5568; font-size: 16px;">Configuration</h3>
                <div class="form-row">
                    <div class="form-group">
                        <label>DocLayout Model</label>
                        <select id="doclayout_model">
                            <option value="docstructbench" selected>DocStructBench (recommended)</option>
                            <option value="default">Default</option>
                        </select>
                    </div>
                    <div class="form-group">
                        <label>Vision Mode</label>
                        <select id="vision_mode">
                            <option value="local" selected>Local</option>
                            <option value="remote">Remote</option>
                        </select>
                    </div>
                    <div class="form-group">
                        <label>Vision Server URL</label>
                        <input type="text" id="vision_server_url" value="http://localhost:8081">
                    </div>
                </div>

                <div style="margin-top: 24px;">
                    <button onclick="runPreprocessing()" id="preprocessBtn">Run Full Pipeline</button>
                    <button onclick="runChunk()" id="chunkBtn">Chunk</button>
                    <button onclick="runRembed()" id="rembedBtn">Re-embed</button>
                    <button onclick="runSummarize()" id="summarizeBtn">Summarize Chunks</button>
                    <button onclick="rebuildIndexes()" id="rebuildBtn">Rebuild Indexes Only</button>
                </div>
                
                <div id="preprocess-status" style="margin-top: 20px; font-weight: 500;"></div>
                <div class="progress-bar" id="progress-bar" style="display: none;">
                    <div class="progress-fill" id="progress-fill" style="width: 0%;"></div>
                </div>
                <div class="progress-text" id="progress-text" style="display: none;"></div>
            </div>

            <div class="section">
                <h2>Preprocessing Log</h2>
                <div class="log-actions">
                    <button type="button" onclick="openAdminLog('preprocessing', false)">Open Log</button>
                    <button type="button" onclick="openAdminLog('preprocessing', true)">Download Log</button>
                </div>
                <div class="log" id="log">Waiting for preprocessing to start...</div>
            </div>

            <div class="section">
                <h2>Benchmarks</h2>
                <p style="color: #a0aec0; margin-bottom: 16px;">Run evaluation benchmarks against the current model. RAG API must be running.</p>
                <div style="display: flex; gap: 8px; flex-wrap: wrap;">
                    <button onclick="runBenchmark('handcrafted')">Handcrafted (71 problems)</button>
                    <button onclick="runBenchmark('adversarial')">Adversarial (29 problems)</button>
                    <button onclick="runBenchmark('corpus')">Corpus (400 problems)</button>
                    <button onclick="runBenchmark('handcrafted_norag')">Handcrafted No-RAG</button>
                    <button onclick="runBenchmark('corpus_norag')">Corpus No-RAG</button>
                </div>
                <div id="bench-status" style="margin-top: 12px; font-size: 14px;"></div>
                <div class="log" id="bench-log" style="margin-top: 12px; display: none;">Waiting...</div>
            </div>

            <div class="section">
                <h2>Benchmark Results</h2>
                <div style="margin-bottom: 12px;">
                    <button onclick="loadBenchResults()">Refresh Results</button>
                    <select id="bench-compare-a" style="max-width: 300px; margin-left: 12px;"><option value="">Select Run A...</option></select>
                    <span style="color: #718096;"> vs </span>
                    <select id="bench-compare-b" style="max-width: 300px;"><option value="">Select Run B...</option></select>
                    <button onclick="compareBenchmarks()">Compare</button>
                </div>
                <div id="bench-results-list" style="max-height: 300px; overflow-y: auto;"></div>
                <div id="bench-comparison" style="margin-top: 16px;"></div>
                <div class="log" id="bench-detail" style="margin-top: 12px; display: none;"></div>
            </div>
        </div>
    </div>

    <script>
        let statusInterval;

        async function refreshRagLog() {
            try {
                const r = await fetch('/api/rag/log', { credentials: 'include' });
                const data = await r.json();
                const logDiv = document.getElementById('rag-log');
                if (!r.ok) {
                    logDiv.textContent = data.detail || 'Log unavailable (refresh or re-login)';
                    return;
                }
                if (data.log && data.log.length > 0) {
                    logDiv.textContent = data.log.join(String.fromCharCode(10));
                    logDiv.scrollTop = logDiv.scrollHeight;
                } else {
                    logDiv.textContent = data.message || 'No RAG log yet. Start RAG to see output.';
                }
            } catch (err) {
                document.getElementById('rag-log').textContent = 'Unable to load RAG log: ' + (err.message || 'refresh page');
            }
        }

        function openAdminLog(kind, download) {
            const map = {
                rag: '/api/rag/log/raw',
                preprocessing: '/api/preprocessing/log/raw',
            };
            const base = map[kind];
            if (!base) return;
            const url = base + (download ? '?download=1' : '');
            window.open(url, '_blank');
        }

        async function refreshStatus() {
            try {
                const ragStatus = await fetch('/api/status', { credentials: 'include' }).then(r => r.json());
                const statusBadge = document.getElementById('rag-status');
                const statusDetails = document.getElementById('rag-details');
                if (ragStatus.running) {
                    statusBadge.innerHTML = 'Running';
                    statusBadge.className = 'status-badge status-running';
                    const uptime = Math.floor(ragStatus.uptime/60);
                    statusDetails.innerHTML = `PID <strong>${ragStatus.pid}</strong> • Uptime <strong>${uptime}m</strong> • Memory <strong>${ragStatus.memory_mb.toFixed(0)}MB</strong> • CPU <strong>${ragStatus.cpu_percent.toFixed(1)}%</strong>`;
                } else {
                    statusBadge.innerHTML = 'Stopped';
                    statusBadge.className = 'status-badge status-stopped';
                    statusDetails.innerHTML = '<em>API is not running</em>';
                }
                // Fetch active model
                const modelInfo = await fetch('/api/models/llm/active', { credentials: 'include' }).then(r => r.json()).catch(() => ({}));
                const modelDisplay = document.getElementById('active-model-display');
                const tagDisplay = document.getElementById('active-model-tag');
                if (modelInfo.active) {
                    modelDisplay.textContent = modelInfo.active.replace('.gguf','').replace(/_/g,' ');
                } else {
                    modelDisplay.textContent = 'No model selected';
                }
                if (modelInfo.tag) {
                    tagDisplay.textContent = 'Tag: ' + modelInfo.tag;
                } else {
                    tagDisplay.textContent = '';
                }
            } catch (err) {
                console.error('Error refreshing status:', err);
            }
        }

        function setRagMessage(msg, isErr) {
            const el = document.getElementById('rag-action-msg');
            if (el) { el.textContent = msg; el.style.color = isErr ? '#fc8181' : '#68d391'; }
        }

        async function startRAG() {
            setRagMessage('Starting...', false);
            try {
                const r = await fetch('/api/rag/start', { method: 'POST', credentials: 'include' });
                const data = await r.json();
                setRagMessage(r.ok ? (data.message || 'Started') : (data.detail || data.message || 'Start failed'), !r.ok);
                setTimeout(refreshStatus, 1000);
                if (r.ok) setTimeout(refreshRagLog, 2000);
            } catch (e) {
                setRagMessage('Error: ' + (e.message || 'network'), true);
            }
        }

        async function stopRAG() {
            setRagMessage('Stopping...', false);
            try {
                const r = await fetch('/api/rag/stop', { method: 'POST', credentials: 'include' });
                const data = await r.json();
                setRagMessage(r.ok ? (data.message || 'Stopped') : (data.detail || 'Stop failed'), !r.ok);
                setTimeout(refreshStatus, 1000);
            } catch (e) {
                setRagMessage('Error: ' + (e.message || 'network'), true);
            }
        }

        async function restartRAG() {
            setRagMessage('Restarting...', false);
            try {
                const r = await fetch('/api/rag/restart', { method: 'POST', credentials: 'include' });
                const data = await r.json();
                setRagMessage(r.ok ? (data.message || 'Restarting') : (data.detail || 'Restart failed'), !r.ok);
                setTimeout(refreshStatus, 2000);
                if (r.ok) setTimeout(refreshRagLog, 3000);
            } catch (e) {
                setRagMessage('Error: ' + (e.message || 'network'), true);
            }
        }

        async function pullDockerImages(services) {
            const msg = document.getElementById('docker-pull-msg');
            const phase = document.getElementById('docker-pull-phase');
            const logEl = document.getElementById('docker-pull-log');
            const ids = ['pull-open-webui-btn', 'pull-grobid-btn', 'pull-both-btn'];
            const pullOnly = document.getElementById('docker-pull-only') && document.getElementById('docker-pull-only').checked;
            ids.forEach(id => { const b = document.getElementById(id); if (b) b.disabled = true; });
            if (msg) { msg.textContent = 'Connecting…'; msg.style.color = '#a0aec0'; }
            if (phase) phase.textContent = '';
            if (logEl) { logEl.style.display = 'block'; logEl.textContent = ''; }
            try {
                const r = await fetch('/api/docker/pull/stream', {
                    method: 'POST',
                    credentials: 'include',
                    headers: { 'Content-Type': 'application/json' },
                    body: JSON.stringify({ services: services, recreate: !pullOnly })
                });
                if (!r.ok) {
                    const errText = await r.text();
                    let detail = errText;
                    try { const j = JSON.parse(errText); detail = j.detail || errText; } catch (e) {}
                    if (msg) { msg.textContent = 'Error: ' + (r.status + ' ' + detail); msg.style.color = '#fc8181'; }
                    if (logEl) logEl.textContent = errText;
                    return;
                }
                const reader = r.body.getReader();
                const dec = new TextDecoder();
                let buf = '';
                let logText = '';
                while (true) {
                    const { done, value } = await reader.read();
                    if (done) break;
                    buf += dec.decode(value, { stream: true });
                    let nl;
                    while ((nl = buf.indexOf(String.fromCharCode(10))) >= 0) {
                        const line = buf.slice(0, nl);
                        buf = buf.slice(nl + 1);
                        if (line.startsWith('##MGMT##')) {
                            const rest = line.slice(8);
                            if (rest.startsWith('STATUS:')) {
                                const st = rest.slice(7);
                                if (st === 'pull') {
                                    if (msg) {
                                        msg.textContent = pullOnly ? 'Pulling images' : 'Step 1/2: pulling images';
                                        msg.style.color = '#63b3ed';
                                    }
                                    if (phase) phase.textContent = 'docker compose pull — output streams below';
                                } else if (st === 'up') {
                                    if (msg) { msg.textContent = 'Step 2/2: recreating containers'; msg.style.color = '#63b3ed'; }
                                    if (phase) phase.textContent = 'docker compose up -d';
                                }
                            } else if (rest.startsWith('RESULT:')) {
                                try {
                                    const j = JSON.parse(rest.slice(7));
                                    if (msg) {
                                        msg.textContent = j.message || (j.ok ? 'Finished.' : 'Failed');
                                        msg.style.color = j.ok ? '#68d391' : '#fc8181';
                                    }
                                    if (phase) phase.textContent = '';
                                } catch (e) {}
                            }
                        } else {
                            logText += line + String.fromCharCode(10);
                            if (logEl) {
                                logEl.textContent = logText;
                                logEl.scrollTop = logEl.scrollHeight;
                            }
                        }
                    }
                }
                if (buf) {
                    if (buf.startsWith('##MGMT##')) {
                        const line = buf;
                        const rest = line.slice(8);
                        if (rest.startsWith('RESULT:')) {
                            try {
                                const j = JSON.parse(rest.slice(7));
                                if (msg) {
                                    msg.textContent = j.message || (j.ok ? 'Finished.' : 'Failed');
                                    msg.style.color = j.ok ? '#68d391' : '#fc8181';
                                }
                            } catch (e) {}
                        }
                    } else {
                        logText += buf;
                        if (logEl) logEl.textContent = logText;
                    }
                }
            } catch (e) {
                if (msg) { msg.textContent = 'Error: ' + (e.message || 'network'); msg.style.color = '#fc8181'; }
            } finally {
                ids.forEach(id => { const b = document.getElementById(id); if (b) b.disabled = false; });
            }
        }

        async function loadLlmModels() {
            try {
                const data = await fetch('/api/models/llm', { credentials: 'include' }).then(r => r.json());
                const sel = document.getElementById('llm-model-select');
                sel.innerHTML = data.models.length === 0 
                    ? '<option value="">No GGUF models found in models/</option>'
                    : data.models.map(m => `<option value="${m.path}" ${m.path === data.active ? 'selected' : ''}>${m.path}</option>`).join('');
                document.getElementById('llm-custom-tag').value = data.custom_tag || '';
            } catch (err) {
                document.getElementById('llm-model-select').innerHTML = '<option value="">Error loading</option>';
            }
        }

        async function applyLlmModel(andRestart) {
            const sel = document.getElementById('llm-model-select');
            const path = sel.value;
            const tag = document.getElementById('llm-custom-tag').value.trim();
            if (!path) { alert('Select a model first'); return; }
            try {
                const r = await fetch('/api/models/llm/select', {
                    credentials: 'include',
                    method: 'POST',
                    headers: { 'Content-Type': 'application/json' },
                    body: JSON.stringify({ path, tag: tag || undefined })
                });
                const data = await r.json();
                document.getElementById('llm-model-status').innerHTML = '<span class="badge badge-success">' + data.message + '</span>';
                if (andRestart) {
                    document.getElementById('llm-model-status').innerHTML += ' Restarting...';
                    await restartRAG();
                }
                setTimeout(() => document.getElementById('llm-model-status').innerHTML = '', 8000);
            } catch (err) {
                document.getElementById('llm-model-status').innerHTML = '<span style="color: red;">Error: ' + err.message + '</span>';
            }
        }

        async function uploadLlmModel() {
            const input = document.getElementById('llm-upload-input');
            if (!input.files || !input.files[0]) { alert('Select a .gguf file first'); return; }
            const file = input.files[0];
            if (!file.name.endsWith('.gguf')) { alert('Only .gguf files accepted'); return; }
            document.getElementById('uploadLlmBtn').disabled = true;
            document.getElementById('llm-model-status').innerHTML = '<em>Uploading ' + file.name + '...</em>';
            try {
                const fd = new FormData();
                fd.append('file', file);
                const r = await fetch('/api/models/llm/upload', { method: 'POST', credentials: 'include', body: fd });
                const data = await r.json();
                document.getElementById('llm-model-status').innerHTML = '<span class="badge badge-success">' + data.message + '</span>';
                input.value = '';
                loadLlmModels();
                setTimeout(() => document.getElementById('llm-model-status').innerHTML = '', 5000);
            } catch (err) {
                document.getElementById('llm-model-status').innerHTML = '<span style="color: red;">Upload failed: ' + err.message + '</span>';
            } finally {
                document.getElementById('uploadLlmBtn').disabled = false;
            }
        }

        async function logout() {
            await fetch('/api/admin/logout', { method: 'POST', credentials: 'include' });
            window.location.href = '/admin/login';
        }

        async function refreshPreprocessingStatus() {
            try {
                const prepStatus = await fetch('/api/preprocessing/status', { credentials: 'include' }).then(r => r.json());
                const prepStatusDiv = document.getElementById('preprocess-status');
                const progressBar = document.getElementById('progress-bar');
                const progressFill = document.getElementById('progress-fill');
                const progressText = document.getElementById('progress-text');
                const logDiv = document.getElementById('log');

                if (prepStatus.running) {
                    prepStatusDiv.innerHTML = `<span class="badge badge-success">${prepStatus.message}</span>`;
                    progressBar.style.display = 'block';
                    progressText.style.display = 'block';
                    progressFill.style.width = `${prepStatus.progress}%`;
                    progressText.textContent = `${prepStatus.progress}% complete`;
                    document.getElementById('preprocessBtn').disabled = true;
                    document.getElementById('chunkBtn').disabled = true;
                    document.getElementById('rembedBtn').disabled = true;
                    document.getElementById('rebuildBtn').disabled = true;
                } else {
                    if (prepStatus.last_run) {
                        prepStatusDiv.innerHTML = `<span style="color: #718096;">Last run: ${prepStatus.last_run}</span>`;
                    }
                    progressBar.style.display = 'none';
                    progressText.style.display = 'none';
                    document.getElementById('preprocessBtn').disabled = false;
                    document.getElementById('chunkBtn').disabled = false;
                    document.getElementById('rembedBtn').disabled = false;
                    document.getElementById('rebuildBtn').disabled = false;
                }

                if (prepStatus.log && prepStatus.log.length > 0) {
                    logDiv.textContent = prepStatus.log.join('\\n');
                    logDiv.scrollTop = logDiv.scrollHeight;
                }
            } catch (err) {
                console.error('Error refreshing preprocessing status:', err);
            }
        }

        async function runPreprocessing() {
            const config = {
                use_grobid: document.getElementById('use_grobid').checked,
                use_figure_detection: document.getElementById('use_figure_detection').checked,
                use_vision_analysis: document.getElementById('use_vision_analysis').checked,
                use_camelot: document.getElementById('use_camelot').checked,
                use_ocr: document.getElementById('use_ocr').checked,
                doclayout_model: document.getElementById('doclayout_model').value,
                vision_mode: document.getElementById('vision_mode').value,
                vision_server_url: document.getElementById('vision_server_url').value
            };

            const response = await fetch('/api/preprocessing/run', {
                credentials: 'include',
                method: 'POST',
                headers: { 'Content-Type': 'application/json' },
                body: JSON.stringify(config)
            });

            const result = await response.json();
            alert(result.message);
            refreshPreprocessingStatus();
        }

        async function runChunk() {
            if (!confirm('Run chunk only? Requires raw.jsonl. Produces docs.jsonl and meta.json.')) return;
            
            const response = await fetch('/api/preprocessing/chunk', { method: 'POST', credentials: 'include' });
            const result = await response.json();
            alert(result.message);
            refreshPreprocessingStatus();
        }

        async function runRembed() {
            if (!confirm('Re-run embeddings only? Requires docs.jsonl. Produces embeddings.npy. Clears tantivy index.')) return;
            
            const response = await fetch('/api/preprocessing/rembed', { method: 'POST', credentials: 'include' });
            const result = await response.json();
            alert(result.message);
            refreshPreprocessingStatus();
        }

        async function runSummarize() {
            if (!confirm('Generate summaries for all chunks? This takes a while and requires the RAG API to be running.')) return;

            const response = await fetch('/api/preprocessing/summarize', {
                credentials: 'include',
                method: 'POST'
            });

            const result = await response.json();
            alert(result.message);
            refreshPreprocessingStatus();
        }

        async function rebuildIndexes() {
            if (!confirm('Rebuild indexes from existing processed data?')) return;

            const response = await fetch('/api/preprocessing/rebuild', {
                credentials: 'include',
                method: 'POST'
            });

            const result = await response.json();
            alert(result.message);
            refreshPreprocessingStatus();
        }

        // ── Benchmark functions ──
        let benchPollInterval = null;

        async function runBenchmark(type) {
            const msg = document.getElementById('bench-status');
            const logDiv = document.getElementById('bench-log');
            msg.innerHTML = '<em style="color: #68d391;">Starting ' + type + ' benchmark...</em>';
            logDiv.style.display = 'block';
            logDiv.textContent = 'Starting...';
            try {
                const r = await fetch('/api/benchmark/run', {
                    method: 'POST', credentials: 'include',
                    headers: { 'Content-Type': 'application/json' },
                    body: JSON.stringify({ type: type })
                });
                const data = await r.json();
                if (!r.ok) { msg.innerHTML = '<em style="color: #fc8181;">' + (data.detail || 'Failed') + '</em>'; return; }
                msg.innerHTML = '<em style="color: #68d391;">' + data.message + '</em>';
                // Poll benchmark log
                if (benchPollInterval) clearInterval(benchPollInterval);
                benchPollInterval = setInterval(refreshBenchLog, 3000);
            } catch (e) {
                msg.innerHTML = '<em style="color: #fc8181;">Error: ' + e.message + '</em>';
            }
        }

        async function refreshBenchLog() {
            try {
                const r = await fetch('/api/benchmark/status', { credentials: 'include' });
                const data = await r.json();
                const logDiv = document.getElementById('bench-log');
                const msg = document.getElementById('bench-status');
                if (data.log && data.log.length > 0) {
                    logDiv.textContent = data.log.join(String.fromCharCode(10));
                    logDiv.scrollTop = logDiv.scrollHeight;
                }
                if (data.running) {
                    msg.innerHTML = '<em style="color: #68d391;">Running: ' + (data.message || '') + '</em>';
                } else if (benchPollInterval) {
                    clearInterval(benchPollInterval);
                    benchPollInterval = null;
                    msg.innerHTML = '<em style="color: #68d391;">' + (data.message || 'Done') + '</em>';
                    loadBenchResults();
                }
            } catch (e) {}
        }

        async function loadBenchResults() {
            try {
                const r = await fetch('/api/benchmark/results', { credentials: 'include' });
                const data = await r.json();
                const list = document.getElementById('bench-results-list');
                const selA = document.getElementById('bench-compare-a');
                const selB = document.getElementById('bench-compare-b');
                if (!data.files || data.files.length === 0) {
                    list.innerHTML = '<em style="color: #718096;">No benchmark results found.</em>';
                    return;
                }
                // Build table
                let html = '<table style="width: 100%; border-collapse: collapse; font-size: 13px;">';
                html += '<tr style="border-bottom: 1px solid #2d3748; color: #718096;"><th style="text-align:left; padding: 6px;">File</th><th>Problems</th><th>Sem.Sim</th><th>Judge Corr.</th><th>Time</th><th></th></tr>';
                let optionsHtml = '<option value="">Select...</option>';
                for (const f of data.files) {
                    const m = f.metrics || {};
                    html += '<tr style="border-bottom: 1px solid #1a1f2e; color: #e2e8f0;">';
                    html += '<td style="padding: 6px; font-family: monospace; font-size: 12px;">' + f.name + '</td>';
                    html += '<td style="text-align:center;">' + (m.total || '-') + '</td>';
                    html += '<td style="text-align:center;">' + (m.semantic_sim ? m.semantic_sim.toFixed(3) : '-') + '</td>';
                    html += '<td style="text-align:center;">' + (m.judge_correctness ? m.judge_correctness.toFixed(1) : '-') + '</td>';
                    html += '<td style="text-align:center;">' + (m.avg_time ? m.avg_time.toFixed(1) + 's' : '-') + '</td>';
                    html += '<td><button onclick="viewBenchDetail(\\'' + f.name + '\\')" style="padding: 4px 10px; font-size: 12px;">View</button></td>';
                    html += '</tr>';
                    optionsHtml += '<option value="' + f.path + '">' + f.name + '</option>';
                }
                html += '</table>';
                list.innerHTML = html;
                selA.innerHTML = optionsHtml;
                selB.innerHTML = optionsHtml;
            } catch (e) {
                document.getElementById('bench-results-list').innerHTML = '<em style="color: #fc8181;">Error loading results</em>';
            }
        }

        async function viewBenchDetail(name) {
            try {
                const r = await fetch('/api/benchmark/detail?name=' + encodeURIComponent(name), { credentials: 'include' });
                const data = await r.json();
                const detailDiv = document.getElementById('bench-detail');
                detailDiv.style.display = 'block';
                detailDiv.textContent = JSON.stringify(data, null, 2);
            } catch (e) {}
        }

        async function compareBenchmarks() {
            const a = document.getElementById('bench-compare-a').value;
            const b = document.getElementById('bench-compare-b').value;
            if (!a || !b) { alert('Select two runs to compare'); return; }
            try {
                const r = await fetch('/api/benchmark/compare', {
                    method: 'POST', credentials: 'include',
                    headers: { 'Content-Type': 'application/json' },
                    body: JSON.stringify({ file_a: a, file_b: b })
                });
                const data = await r.json();
                const div = document.getElementById('bench-comparison');
                if (data.error) { div.innerHTML = '<em style="color: #fc8181;">' + data.error + '</em>'; return; }
                let html = '<table style="width: 100%; border-collapse: collapse; font-size: 13px;">';
                html += '<tr style="border-bottom: 1px solid #2d3748; color: #718096;"><th style="text-align:left; padding: 6px;">Metric</th><th>Run A</th><th>Run B</th><th>Winner</th></tr>';
                for (const row of (data.metrics || [])) {
                    const winColor = row.winner === 'A' ? '#68d391' : row.winner === 'B' ? '#fc8181' : '#718096';
                    html += '<tr style="border-bottom: 1px solid #1a1f2e; color: #e2e8f0;">';
                    html += '<td style="padding: 6px;">' + row.name + '</td>';
                    html += '<td style="text-align:center;">' + (row.a != null ? row.a.toFixed(4) : '-') + '</td>';
                    html += '<td style="text-align:center;">' + (row.b != null ? row.b.toFixed(4) : '-') + '</td>';
                    html += '<td style="text-align:center; color: ' + winColor + '; font-weight: 600;">' + (row.winner || 'tie') + '</td>';
                    html += '</tr>';
                }
                html += '</table>';
                div.innerHTML = html;
            } catch (e) {
                document.getElementById('bench-comparison').innerHTML = '<em style="color: #fc8181;">Compare failed</em>';
            }
        }

        // Start status refresh
        refreshStatus();
        refreshRagLog();
        refreshPreprocessingStatus();
        loadLlmModels();
        loadBenchResults();
        statusInterval = setInterval(() => {
            refreshStatus();
            refreshRagLog();
            refreshPreprocessingStatus();
        }, 2000);
    </script>
</body>
</html>
    """


@app.get("/", response_class=HTMLResponse)
async def root():
    """Serve the management UI"""
    return """
<!DOCTYPE html>
<html>
<head>
    <title>RAG Management Service</title>
    <style>
        * { margin: 0; padding: 0; box-sizing: border-box; }
        body { font-family: -apple-system, BlinkMacSystemFont, 'Segoe UI', Roboto, Oxygen, Ubuntu, sans-serif; background: #0f1419; min-height: 100vh; padding: 20px; }
        .container { max-width: 1400px; margin: 0 auto; background: #1a1f2e; border-radius: 16px; box-shadow: 0 20px 60px rgba(0,0,0,0.5); overflow: hidden; border: 1px solid #2d3748; }
        .header { background: linear-gradient(135deg, #0065BD 0%, #003d73 100%); color: white; padding: 30px 40px; border-bottom: 2px solid #0077e6; }
        h1 { font-size: 32px; font-weight: 600; margin-bottom: 8px; color: white; }
        .subtitle { opacity: 0.9; font-size: 14px; color: #e2e8f0; }
        h2 { color: #e2e8f0; font-size: 20px; font-weight: 600; margin-bottom: 20px; }
        .tabs { display: flex; background: #0f1419; border-bottom: 2px solid #2d3748; }
        .tab { padding: 16px 32px; cursor: pointer; background: transparent; border: none; border-bottom: 3px solid transparent; font-size: 15px; font-weight: 500; color: #718096; transition: all 0.2s; }
        .tab:hover { background: #1a1f2e; color: #a0aec0; }
        .tab.active { background: #1a1f2e; border-bottom: 3px solid #0065BD; color: #0065BD; }
        .tab-content { display: none; padding: 30px 40px; background: #1a1f2e; }
        .tab-content.active { display: block; }
        .section { background: #0f1419; padding: 24px; margin: 20px 0; border-radius: 12px; border: 1px solid #2d3748; box-shadow: 0 1px 3px rgba(0,0,0,0.3); }
        .card { background: #1a1f2e; padding: 20px; border-radius: 8px; margin: 12px 0; border: 1px solid #2d3748; }
        .status { display: flex; justify-content: space-between; align-items: center; flex-wrap: wrap; gap: 16px; }
        .status-badge { padding: 8px 16px; border-radius: 24px; font-weight: 600; font-size: 13px; display: inline-flex; align-items: center; gap: 6px; }
        .status-running { background: #22543d; color: #9ae6b4; border: 1px solid #38a169; }
        .status-stopped { background: #742a2a; color: #fc8181; border: 1px solid #e53e3e; }
        .status-details { color: #a0aec0; font-size: 13px; }
        button { background: #0065BD; color: white; border: none; padding: 11px 24px; border-radius: 8px; cursor: pointer; font-size: 14px; font-weight: 500; margin: 4px; transition: all 0.2s; box-shadow: 0 2px 4px rgba(0,101,189,0.3); }
        button:hover { background: #0077e6; transform: translateY(-1px); box-shadow: 0 4px 8px rgba(0,101,189,0.5); }
        button.danger { background: #c53030; box-shadow: 0 2px 4px rgba(197,48,48,0.3); }
        button.danger:hover { background: #e53e3e; box-shadow: 0 4px 8px rgba(197,48,48,0.5); }
        button:disabled { background: #2d3748; color: #4a5568; cursor: not-allowed; transform: none; box-shadow: none; }
        .warning { background: #2d2416; border-left: 4px solid #d69e2e; padding: 16px; margin: 16px 0; border-radius: 8px; color: #fbd38d; font-size: 14px; display: flex; align-items: start; gap: 12px; border: 1px solid #3d3020; }
        .warning strong { color: #f6e05e; }
        .upload-form { margin: 20px 0; }
        input[type="file"] { margin: 12px 0; padding: 10px; border: 2px dashed #4a5568; border-radius: 8px; width: 100%; cursor: pointer; background: #0f1419; color: #e2e8f0; }
        input[type="file"]:hover { border-color: #0065BD; background: #1a1f2e; }
        input[type="text"], select { padding: 10px 12px; border: 1px solid #2d3748; border-radius: 8px; font-size: 14px; width: 100%; transition: all 0.2s; background: #0f1419; color: #e2e8f0; }
        input[type="text"]:focus, select:focus { outline: none; border-color: #0065BD; box-shadow: 0 0 0 3px rgba(0,101,189,0.2); }
        .form-row { display: grid; grid-template-columns: repeat(auto-fit, minmax(250px, 1fr)); gap: 16px; margin: 16px 0; }
        .form-group { margin: 12px 0; }
        .form-group label { display: block; font-weight: 500; margin-bottom: 8px; color: #a0aec0; font-size: 14px; }
        .checkbox-group { display: grid; grid-template-columns: repeat(auto-fit, minmax(200px, 1fr)); gap: 12px; margin: 16px 0; }
        .checkbox-label { display: flex; align-items: center; padding: 12px; background: #0f1419; border-radius: 8px; cursor: pointer; transition: all 0.2s; border: 1px solid #2d3748; color: #e2e8f0; }
        .checkbox-label:hover { background: #1a1f2e; border-color: #0065BD; }
        .checkbox-label input[type="checkbox"] { margin-right: 10px; width: 18px; height: 18px; cursor: pointer; }
        .stats { display: grid; grid-template-columns: repeat(auto-fit, minmax(200px, 1fr)); gap: 20px; margin: 20px 0; }
        .stat-card { background: linear-gradient(135deg, #0065BD 0%, #003d73 100%); padding: 24px; border-radius: 12px; color: white; box-shadow: 0 4px 12px rgba(0,101,189,0.4); border: 1px solid #0077e6; }
        .stat-card h3 { margin: 0 0 12px 0; font-size: 13px; opacity: 0.9; font-weight: 500; text-transform: uppercase; letter-spacing: 0.5px; color: #e2e8f0; }
        .stat-card .value { font-size: 36px; font-weight: 700; color: white; }
        .stat-card.stat-disk .value { font-size: 17px; font-weight: 600; line-height: 1.35; }
        .stat-card.stat-disk.stat-disk-warn { background: linear-gradient(135deg, #9b2c2c 0%, #742a2a 100%); border-color: #fc8181; box-shadow: 0 4px 12px rgba(197,48,48,0.35); }
        .log { background: #0a0e14; color: #e2e8f0; padding: 20px; border-radius: 8px; max-height: 400px; overflow-y: auto; font-family: 'Courier New', monospace; font-size: 13px; line-height: 1.6; border: 1px solid #2d3748; }
        .progress-bar { width: 100%; height: 8px; background: #2d3748; border-radius: 4px; overflow: hidden; margin: 16px 0; }
        .progress-fill { height: 100%; background: linear-gradient(90deg, #0065BD 0%, #0077e6 100%); transition: width 0.3s; box-shadow: 0 0 10px rgba(0,101,189,0.6); }
        .progress-text { font-size: 13px; color: #a0aec0; margin-top: 8px; }
        .search-box { width: 100%; padding: 14px 16px; margin: 16px 0; border: 2px solid #2d3748; border-radius: 8px; font-size: 15px; transition: all 0.2s; background: #0f1419; color: #e2e8f0; }
        .search-box:focus { outline: none; border-color: #0065BD; box-shadow: 0 0 0 3px rgba(0,101,189,0.2); }
        .pdf-table { width: 100%; border-collapse: collapse; margin: 20px 0; }
        .pdf-table th { background: #0f1419; color: #a0aec0; padding: 14px; text-align: left; font-weight: 600; font-size: 13px; text-transform: uppercase; letter-spacing: 0.5px; border-bottom: 2px solid #2d3748; }
        .pdf-table td { padding: 14px; border-bottom: 1px solid #2d3748; color: #cbd5e0; }
        .pdf-table tr:hover { background: #0f1419; }
        .pdf-table tbody tr:last-child td { border-bottom: none; }
        .folder-badge { background: #0065BD; color: white; padding: 4px 10px; border-radius: 4px; font-size: 11px; font-weight: 600; text-transform: uppercase; letter-spacing: 0.3px; }
        .pdf-count { color: #a0aec0; font-size: 14px; margin: 12px 0; font-weight: 500; }
        .badge { display: inline-block; padding: 4px 12px; border-radius: 12px; font-size: 12px; font-weight: 600; }
        .badge-success { background: #22543d; color: #9ae6b4; border: 1px solid #38a169; }
        .badge-error { background: #742a2a; color: #fc8181; border: 1px solid #e53e3e; }
    </style>
</head>
<body>
    <div class="container">
        <div class="header">
            <h1>RAG Management Service</h1>
            <div class="subtitle">Manage PDFs, preprocessing, and model configurations</div>
            <div style="margin-top: 12px;">
                <a href="/admin" style="color: white; text-decoration: none; padding: 8px 16px; background: rgba(255,255,255,0.2); border-radius: 6px; font-size: 14px; font-weight: 500;">Admin</a>
            </div>
        </div>
        
        <div class="tabs">
            <button class="tab active" onclick="switchTab('dashboard')">Dashboard</button>
            <button class="tab" onclick="switchTab('pdfs')">PDF Library</button>
        </div>

        <div id="dashboard-tab" class="tab-content active">
        <div class="section">
            <h2>RAG API Status</h2>
            <div class="card">
                <div style="margin-bottom: 12px; padding: 12px; background: #0f1419; border-radius: 8px; border: 1px solid #2d3748;">
                    <div style="color: #718096; font-size: 11px; text-transform: uppercase; letter-spacing: 1px; margin-bottom: 4px;">Active Model</div>
                    <div id="dash-active-model" style="color: #e2e8f0; font-size: 20px; font-weight: 700;">Loading...</div>
                </div>
                <div class="status">
                    <div>
                        <span class="status-badge" id="rag-status">Loading...</span>
                        <div class="status-details" id="rag-details"></div>
                    </div>
                    <div>
                        <em style="color: #718096; font-size: 13px;">RAG controls moved to <a href="/admin" style="color: #0065BD;">Admin page</a></em>
                    </div>
                </div>
            </div>
        </div>

        <div class="section">
            <h2>Statistics</h2>
            <div class="stats" id="stats">
                <div class="stat-card"><h3>Loading...</h3><div class="value">...</div></div>
            </div>
        </div>

        <div class="section">
            <h2>Upload PDFs</h2>
            <form class="upload-form" onsubmit="uploadFiles(event)">
                <input type="file" id="fileInput" multiple accept=".pdf" required>
                <button type="submit" id="uploadBtn">Upload PDFs</button>
            </form>
            <div id="upload-status"></div>
        </div>

        <div class="section">
            <h2>Preprocessing Pipeline</h2>
            <div class="card">
                <p style="color: #a0aec0; margin-bottom: 16px;">Preprocessing controls have been moved to the <a href="/admin" style="color: #0065BD;">Admin page</a> for security.</p>
                <em style="color: #718096; font-size: 13px;">Please log in to the admin panel to run preprocessing operations.</em>
            </div>
        </div>
        </div>


        <div id="pdfs-tab" class="tab-content">
            <div class="section">
                <h2>PDF Library</h2>
                <input type="text" class="search-box" id="pdf-search" placeholder="🔍 Search PDFs by filename..." oninput="searchPDFs()">
                <div class="pdf-count" id="pdf-count">Loading...</div>
                <div style="overflow-x: auto;">
                    <table class="pdf-table" id="pdf-table">
                        <thead>
                            <tr>
                                <th>Filename</th>
                                <th>Folder</th>
                                <th>Size</th>
                                <th>Last Modified</th>
                            </tr>
                        </thead>
                        <tbody id="pdf-table-body">
                            <tr><td colspan="4" style="text-align: center; padding: 20px;">Loading...</td></tr>
                        </tbody>
                    </table>
                </div>
            </div>
        </div>
    </div>

    <script>
        let statusInterval;
        let allPDFs = [];

        function switchTab(tabName) {
            // Hide all tabs
            document.querySelectorAll('.tab-content').forEach(tab => tab.classList.remove('active'));
            document.querySelectorAll('.tab').forEach(tab => tab.classList.remove('active'));
            
            // Show selected tab
            document.getElementById(tabName + '-tab').classList.add('active');
            event.target.classList.add('active');
            
            // Load PDFs if switching to PDF tab
            if (tabName === 'pdfs') {
                loadPDFs();
            }
        }

        async function loadPDFs(search = '') {
            try {
                const response = await fetch(`/api/pdfs?search=${encodeURIComponent(search)}`);
                const data = await response.json();
                allPDFs = data.pdfs;
                
                document.getElementById('pdf-count').textContent = `Found ${data.total} PDF${data.total !== 1 ? 's' : ''}`;
                
                const tbody = document.getElementById('pdf-table-body');
                if (data.pdfs.length === 0) {
                    tbody.innerHTML = '<tr><td colspan="4" style="text-align: center; padding: 20px; color: #999;">No PDFs found</td></tr>';
                    return;
                }
                
                tbody.innerHTML = data.pdfs.map(pdf => `
                    <tr>
                        <td><strong>${pdf.filename}</strong></td>
                        <td><span class="folder-badge">${pdf.folder}</span></td>
                        <td>${pdf.size_mb.toFixed(2)} MB</td>
                        <td>${pdf.modified}</td>
                    </tr>
                `).join('');
            } catch (err) {
                console.error('Error loading PDFs:', err);
                document.getElementById('pdf-table-body').innerHTML = '<tr><td colspan="4" style="text-align: center; padding: 20px; color: red;">Error loading PDFs</td></tr>';
            }
        }

        let searchTimeout;
        function searchPDFs() {
            clearTimeout(searchTimeout);
            searchTimeout = setTimeout(() => {
                const search = document.getElementById('pdf-search').value;
                loadPDFs(search);
            }, 300);
        }

        async function refreshStatus() {
            try {
                const [ragStatus, stats, modelInfo] = await Promise.all([
                    fetch('/api/status').then(r => r.json()),
                    fetch('/api/stats').then(r => r.json()),
                    fetch('/api/models/llm/active').then(r => r.json()).catch(() => ({}))
                ]);

                // Update active model
                const dashModel = document.getElementById('dash-active-model');
                if (dashModel && modelInfo.active) {
                    dashModel.textContent = modelInfo.active.replace('.gguf','').replace(/_/g,' ');
                }

                // Update RAG status
                const statusBadge = document.getElementById('rag-status');
                const statusDetails = document.getElementById('rag-details');
                if (ragStatus.running) {
                    statusBadge.innerHTML = 'Running';
                    statusBadge.className = 'status-badge status-running';
                    const uptime = Math.floor(ragStatus.uptime/60);
                    statusDetails.innerHTML = `PID <strong>${ragStatus.pid}</strong> • Uptime <strong>${uptime}m</strong> • Memory <strong>${ragStatus.memory_mb.toFixed(0)}MB</strong> • CPU <strong>${ragStatus.cpu_percent.toFixed(1)}%</strong>`;
                } else {
                    statusBadge.innerHTML = 'Stopped';
                    statusBadge.className = 'status-badge status-stopped';
                    statusDetails.innerHTML = '<em>API is not running</em>';
                }

                const warnDisk = stats.disk && ((stats.disk.percent_used >= 90) || (stats.disk.free_gb < 2));
                const diskLine = stats.disk
                    ? ('\u2014 ' + stats.disk.free_gb + ' GB free of ' + stats.disk.total_gb + ' GB at project path (' + stats.disk.percent_used + '% used)')
                    : 'Unavailable';
                const diskClasses = 'stat-card stat-disk' + (warnDisk ? ' stat-disk-warn' : '');

                // Update stats (disk as same "bubble" style as chunks / PDFs)
                document.getElementById('stats').innerHTML = `
                    <div class="stat-card">
                        <h3>Total PDFs</h3>
                        <div class="value">${stats.pdfs.total}</div>
                    </div>
                    <div class="stat-card">
                        <h3>Processed Chunks</h3>
                        <div class="value">${stats.data.chunks}</div>
                    </div>
                    <div class="${diskClasses}">
                        <h3>Disk</h3>
                        <div class="value">${diskLine}</div>
                    </div>
                    <div class="stat-card">
                        <h3>Data Files</h3>
                        <div class="value">
                            ${stats.data.raw_jsonl ? '✓' : '✗'} Raw | 
                            ${stats.data.docs_jsonl ? '✓' : '✗'} Docs | 
                            ${stats.data.embeddings_npy ? '✓' : '✗'} Embeddings
                        </div>
                    </div>
                `;

            } catch (err) {
                console.error('Error refreshing status:', err);
            }
        }

        async function startRAG() {
            await fetch('/api/rag/start', { method: 'POST' });
            setTimeout(refreshStatus, 1000);
        }

        async function stopRAG() {
            await fetch('/api/rag/stop', { method: 'POST' });
            setTimeout(refreshStatus, 1000);
        }

        async function restartRAG() {
            await fetch('/api/rag/restart', { method: 'POST' });
            setTimeout(refreshStatus, 1000);
        }

        async function uploadFiles(event) {
            event.preventDefault();
            const formData = new FormData();
            const files = document.getElementById('fileInput').files;
            
            for (let file of files) {
                formData.append('files', file);
            }

            document.getElementById('uploadBtn').disabled = true;
            document.getElementById('upload-status').innerHTML = '<em>Uploading...</em>';

            try {
                const response = await fetch('/api/upload', {
                    method: 'POST',
                    body: formData
                });
                const result = await response.json();
                document.getElementById('upload-status').innerHTML = `<strong style="color: green;">✓ Uploaded ${result.uploaded} files successfully</strong>`;
                document.getElementById('fileInput').value = '';
                refreshStatus();
            } catch (err) {
                document.getElementById('upload-status').innerHTML = `<strong style="color: red;">✗ Upload failed: ${err.message}</strong>`;
            } finally {
                document.getElementById('uploadBtn').disabled = false;
            }
        }


        // Start status refresh
        refreshStatus();
        statusInterval = setInterval(refreshStatus, 2000);
    </script>
</body>
</html>
    """


@app.get("/health")
async def health():
    """Health check endpoint for Docker"""
    return {"status": "ok"}


@app.get("/api/status")
async def api_status():
    """Get RAG API status"""
    return get_rag_status()


@app.get("/api/rag/log")
async def rag_log(request: Request):
    """Get RAG API log (last 500 lines). Tries both logs/ and rag-api/ locations."""
    if request.session.get("admin_authenticated") != True:
        raise HTTPException(status_code=403, detail="Admin authentication required")
    for log_file in (LOGS_DIR / "llm.log", RAG_API_DIR / "llm.log"):
        if log_file.exists():
            try:
                with open(log_file, "r", encoding="utf-8", errors="replace") as f:
                    lines = f.readlines()
                last = lines[-500:] if len(lines) > 500 else lines
                return {"log": [ln.rstrip() for ln in last]}
            except Exception as e:
                return {"log": [], "message": str(e)}
    return {"log": [], "message": "No RAG log yet. Start RAG from this panel or run it manually to see output."}


@app.get("/api/rag/log/raw")
async def rag_log_raw(request: Request, download: bool = False):
    """Get full RAG log as plain text; optional download."""
    if request.session.get("admin_authenticated") != True:
        raise HTTPException(status_code=403, detail="Admin authentication required")
    for log_file in (LOGS_DIR / "llm.log", RAG_API_DIR / "llm.log"):
        if log_file.exists():
            try:
                text = log_file.read_text(encoding="utf-8", errors="replace")
            except Exception as e:
                text = f"Failed to read log: {e}"
            headers = {"Content-Disposition": 'attachment; filename="llm.log"'} if download else None
            return PlainTextResponse(text or "", headers=headers)
    return PlainTextResponse("No RAG log yet. Start RAG from this panel or run it manually to see output.")


@app.get("/api/preprocessing/log/raw")
async def preprocessing_log_raw(request: Request, download: bool = False):
    """Get full preprocessing log as plain text; optional download."""
    if request.session.get("admin_authenticated") != True:
        raise HTTPException(status_code=403, detail="Admin authentication required")
    if not PREPROCESS_LOG_FILE.exists():
        return PlainTextResponse("No preprocessing log yet. Run preprocessing to generate logs.")
    try:
        text = PREPROCESS_LOG_FILE.read_text(encoding="utf-8", errors="replace")
    except Exception as e:
        text = f"Failed to read preprocessing log: {e}"
    headers = {"Content-Disposition": 'attachment; filename="preprocessing.log"'} if download else None
    return PlainTextResponse(text or "", headers=headers)


@app.get("/api/stats")
async def api_stats():
    """Get statistics (includes disk usage for the public dashboard)"""
    out = {
        "pdfs": count_pdfs(),
        "data": count_data_files(),
        "paths": {
            "project": str(BASE_DIR.resolve()),
            "data": str(DATA_DIR.resolve()),
            "pdfs": str(PDF_DIR.resolve()),
        },
    }
    disk = get_disk_usage_dict()
    if disk is not None:
        out["disk"] = disk
    return out


@app.get("/api/system/disk")
async def api_system_disk(request: Request):
    """Same disk fields as /api/stats disk (admin-only; prefer /api/stats for the dashboard)."""
    if request.session.get("admin_authenticated") != True:
        raise HTTPException(status_code=403, detail="Admin authentication required")
    d = get_disk_usage_dict()
    if d is None:
        raise HTTPException(status_code=500, detail="Could not read disk usage")
    return d


@app.get("/api/pdfs")
async def list_pdfs(search: str = ""):
    """List all PDFs with optional search"""
    pdfs = []
    
    for pdf_path in PDF_DIR.rglob("*.pdf"):
        relative_path = pdf_path.relative_to(PDF_DIR)
        folder = str(relative_path.parent) if relative_path.parent != Path('.') else "main"
        filename = pdf_path.name
        
        # Apply search filter
        if search and search.lower() not in filename.lower():
            continue
        
        pdfs.append({
            "filename": filename,
            "folder": folder,
            "size_mb": pdf_path.stat().st_size / 1024 / 1024,
            "modified": datetime.fromtimestamp(pdf_path.stat().st_mtime).strftime("%Y-%m-%d %H:%M:%S"),
            "path": str(relative_path)
        })
    
    # Sort by filename
    pdfs.sort(key=lambda x: x["filename"].lower())
    
    return {"pdfs": pdfs, "total": len(pdfs)}


@app.post("/api/upload")
async def upload_pdfs(files: List[UploadFile] = File(...)):
    """Upload PDF files"""
    uploaded = 0
    for file in files:
        if not file.filename.endswith('.pdf'):
            continue
        
        filepath = PDF_DIR / file.filename
        with open(filepath, 'wb') as f:
            content = await file.read()
            f.write(content)
        uploaded += 1
    
    return {"uploaded": uploaded, "message": f"Uploaded {uploaded} PDF files"}


@app.get("/api/preprocessing/status")
async def preprocessing_status_endpoint():
    """Get preprocessing status"""
    return preprocessing_status


@app.post("/api/preprocessing/run")
async def run_preprocessing(request: Request, config: PreprocessConfig, background_tasks: BackgroundTasks):
    """Run the full preprocessing pipeline"""
    if request.session.get("admin_authenticated") != True:
        raise HTTPException(status_code=403, detail="Admin authentication required")

    if preprocessing_status["running"]:
        raise HTTPException(400, "Preprocessing already running")

    if get_rag_status().running:
        raise HTTPException(400, "Stop the RAG API before running preprocessing. "
                            "Preprocessing modifies data files that the RAG API has loaded.")

    background_tasks.add_task(execute_preprocessing, config)
    return {"message": "Preprocessing started"}


@app.post("/api/preprocessing/rebuild")
async def rebuild_indexes(request: Request, background_tasks: BackgroundTasks):
    """Rebuild indexes from existing processed data"""
    if request.session.get("admin_authenticated") != True:
        raise HTTPException(status_code=403, detail="Admin authentication required")

    if preprocessing_status["running"]:
        raise HTTPException(400, "Preprocessing already running")

    if get_rag_status().running:
        raise HTTPException(400, "Stop the RAG API before rebuilding indexes.")
    
    background_tasks.add_task(execute_rebuild)
    return {"message": "Index rebuild started"}


@app.post("/api/preprocessing/chunk")
async def run_chunk(request: Request, background_tasks: BackgroundTasks):
    """Run chunk step only: raw.jsonl → docs.jsonl + meta.json"""
    if request.session.get("admin_authenticated") != True:
        raise HTTPException(status_code=403, detail="Admin authentication required")

    if preprocessing_status["running"]:
        raise HTTPException(400, "Preprocessing already running")

    if get_rag_status().running:
        raise HTTPException(400, "Stop the RAG API before re-chunking.")
    
    raw_file = DATA_DIR / "raw.jsonl"
    if not raw_file.exists():
        raise HTTPException(400, "raw.jsonl not found. Run full pipeline or ingest first.")
    
    background_tasks.add_task(execute_chunk)
    return {"message": "Chunk step started"}


@app.post("/api/preprocessing/rembed")
async def run_rembed(request: Request, background_tasks: BackgroundTasks):
    """Run embed step only: docs.jsonl → embeddings.npy, then clear tantivy"""
    if request.session.get("admin_authenticated") != True:
        raise HTTPException(status_code=403, detail="Admin authentication required")

    if preprocessing_status["running"]:
        raise HTTPException(400, "Preprocessing already running")

    if get_rag_status().running:
        raise HTTPException(400, "Stop the RAG API before re-embedding.")
    
    docs_file = DATA_DIR / "docs.jsonl"
    if not docs_file.exists():
        raise HTTPException(400, "docs.jsonl not found. Run chunk first.")
    
    background_tasks.add_task(execute_rembed)
    return {"message": "Re-embed step started"}


@app.post("/api/preprocessing/summarize")
async def run_summarize(request: Request, background_tasks: BackgroundTasks):
    """Run chunk summarization: docs.jsonl → docs.jsonl (with summary field).
    Requires RAG API to be running (uses it as LLM backend)."""
    if request.session.get("admin_authenticated") != True:
        raise HTTPException(status_code=403, detail="Admin authentication required")

    if preprocessing_status["running"]:
        raise HTTPException(400, "Preprocessing already running")

    docs_file = DATA_DIR / "docs.jsonl"
    if not docs_file.exists():
        raise HTTPException(400, "docs.jsonl not found. Run chunk first.")

    background_tasks.add_task(execute_summarize)
    return {"message": "Summarization started. This will take a while (43K chunks). Progress in preprocessing log."}


def execute_summarize():
    """Run summarize.py in background."""
    preprocessing_status["running"] = True
    preprocessing_status["progress"] = 0
    preprocessing_status["message"] = "Summarizing chunks..."
    _preprocess_log_reset(["Starting chunk summarization..."])

    try:
        if not BASILISK_PYTHON.exists():
            raise FileNotFoundError(f"Basilisk Python not found at {BASILISK_PYTHON}")

        cmd = [
            str(BASILISK_PYTHON), "-u", str(PREPROCESS_DIR / "summarize.py"),
            "--input", str(DATA_DIR / "docs.jsonl"),
            "--llm-url", "http://localhost:8080/v1",
            "--model", "no-retrieval",
            "--resume",
        ]
        _preprocess_log_append(f"Using Python: {BASILISK_PYTHON}")
        _preprocess_log_append(f"Command: {' '.join(cmd)}")

        process = _run_host_aware(cmd, cwd=str(BASE_DIR), stream=True)
        for line in iter(process.stdout.readline, ''):
            line = line.rstrip()
            if line:
                _preprocess_log_append(line)
        process.wait()

        if process.returncode == 0:
            preprocessing_status["message"] = "Summarization complete"
            preprocessing_status["progress"] = 100
        else:
            preprocessing_status["message"] = f"Summarization failed (exit {process.returncode})"
    except Exception as e:
        preprocessing_status["message"] = f"Error: {e}"
        _preprocess_log_append(f"Error: {e}")
    finally:
        preprocessing_status["running"] = False
        preprocessing_status["last_run"] = str(__import__('datetime').datetime.now())


@app.get("/api/models/llm")
async def list_llm_models(request: Request):
    """List available GGUF model files"""
    if request.session.get("admin_authenticated") != True:
        raise HTTPException(status_code=403, detail="Admin authentication required")
    
    if not MODELS_DIR.exists():
        return {"models": [], "active": None}
    
    models = []
    for p in MODELS_DIR.rglob("*.gguf"):
        if p.is_file():
            rel = str(p.relative_to(MODELS_DIR))
            models.append({"filename": p.name, "path": rel})
    models.sort(key=lambda x: x["path"])
    
    active = None
    custom_tag = None
    if ACTIVE_LLM_CONFIG.exists():
        try:
            active = ACTIVE_LLM_CONFIG.read_text().strip().splitlines()[0].strip()
        except Exception:
            pass
    if ACTIVE_LLM_TAG_CONFIG.exists():
        try:
            custom_tag = ACTIVE_LLM_TAG_CONFIG.read_text().strip().splitlines()[0].strip()
        except Exception:
            pass
    
    return {"models": models, "active": active, "custom_tag": custom_tag}


@app.get("/api/models/llm/active")
async def get_active_llm():
    """Get currently active LLM model filename (public — no auth required)"""
    
    active = None
    tag = None
    try:
        if ACTIVE_LLM_CONFIG.exists():
            active = ACTIVE_LLM_CONFIG.read_text().strip().splitlines()[0].strip()
        if ACTIVE_LLM_TAG_CONFIG.exists():
            tag = ACTIVE_LLM_TAG_CONFIG.read_text().strip().splitlines()[0].strip()
    except Exception:
        pass
    return {"active": active or "No model configured", "tag": tag or None}


@app.post("/api/models/llm/select")
async def select_llm_model(request: Request, body: dict):
    """Set active LLM model by path (relative to models dir)"""
    if request.session.get("admin_authenticated") != True:
        raise HTTPException(status_code=403, detail="Admin authentication required")
    
    path = body.get("path", body.get("filename", "")).strip()
    if not path:
        raise HTTPException(400, "path or filename required")
    
    if not path.endswith(".gguf"):
        raise HTTPException(400, "Must be a .gguf file")
    
    model_path = MODELS_DIR / path
    if not model_path.exists():
        raise HTTPException(400, f"Model file not found: {path}")
    
    DATA_DIR.mkdir(exist_ok=True)
    ACTIVE_LLM_CONFIG.write_text(path)
    
    custom_tag = body.get("tag", "").strip()
    if custom_tag:
        ACTIVE_LLM_TAG_CONFIG.write_text(custom_tag)
    elif ACTIVE_LLM_TAG_CONFIG.exists():
        ACTIVE_LLM_TAG_CONFIG.unlink()
    
    return {"message": f"Active model set to {path}. Restart RAG API to load it."}


@app.post("/api/models/llm/upload")
async def upload_llm_model(request: Request, file: UploadFile = File(...)):
    """Upload a GGUF model file"""
    if request.session.get("admin_authenticated") != True:
        raise HTTPException(status_code=403, detail="Admin authentication required")
    
    if not file.filename or not file.filename.endswith(".gguf"):
        raise HTTPException(400, "Only .gguf files are accepted")
    
    MODELS_DIR.mkdir(exist_ok=True)
    filepath = MODELS_DIR / file.filename
    
    try:
        # Stream to disk in chunks to handle large GGUF files (5-10GB)
        with open(filepath, "wb") as out:
            while True:
                chunk = await file.read(1024 * 1024)  # 1MB chunks
                if not chunk:
                    break
                out.write(chunk)
        size_gb = filepath.stat().st_size / (1024**3)
        return {"message": f"Uploaded {file.filename} ({size_gb:.1f} GB)", "filename": file.filename}
    except Exception as e:
        if filepath.exists():
            filepath.unlink()
        raise HTTPException(500, str(e))


# ---------------------------------------------------------------------------
# Benchmark endpoints
# ---------------------------------------------------------------------------

benchmark_status = {
    "running": False,
    "message": "Idle",
    "log": [],
}


@app.post("/api/benchmark/run")
async def run_benchmark(request: Request, body: dict, background_tasks: BackgroundTasks):
    """Run a benchmark suite in the background."""
    if request.session.get("admin_authenticated") != True:
        raise HTTPException(status_code=403, detail="Admin authentication required")

    if benchmark_status["running"]:
        raise HTTPException(400, "A benchmark is already running")

    if not get_rag_status().running:
        raise HTTPException(400, "RAG API must be running to execute benchmarks")

    bench_type = body.get("type", "handcrafted")
    background_tasks.add_task(execute_benchmark, bench_type)
    return {"message": f"Benchmark '{bench_type}' started. Watch the log for progress."}


def execute_benchmark(bench_type: str):
    """Execute a benchmark run in background."""
    benchmark_status["running"] = True
    benchmark_status["message"] = f"Running {bench_type}..."
    benchmark_status["log"] = [f"Starting {bench_type} benchmark..."]

    try:
        timestamp = __import__('datetime').datetime.now().strftime("%Y%m%d_%H%M%S")
        # Read active model tag for filename
        tag = "unknown"
        if ACTIVE_LLM_TAG_CONFIG.exists():
            tag = ACTIVE_LLM_TAG_CONFIG.read_text().strip().splitlines()[0].strip() or "unknown"

        results_dir = BASE_DIR / "benchmarks" / "results"
        results_dir.mkdir(parents=True, exist_ok=True)

        # Map bench_type to evaluate.py arguments
        bench_configs = {
            "handcrafted": {
                "args": ["--benchmark", "all"],
                "output": f"{tag}_{timestamp}_rag_handcrafted.json",
            },
            "adversarial": {
                "args": ["--benchmark", "adversarial"],
                "output": f"{tag}_{timestamp}_rag_adversarial.json",
            },
            "corpus": {
                "args": ["--benchmark", "custom", "--custom-file",
                         str(BASE_DIR / "benchmarks" / "corpus_tests.json")],
                "output": f"{tag}_{timestamp}_rag_corpus.json",
            },
            "handcrafted_norag": {
                "args": ["--benchmark", "all", "--no-retrieval"],
                "output": f"{tag}_{timestamp}_norag_handcrafted.json",
            },
            "corpus_norag": {
                "args": ["--benchmark", "custom", "--custom-file",
                         str(BASE_DIR / "benchmarks" / "corpus_tests.json"),
                         "--no-retrieval"],
                "output": f"{tag}_{timestamp}_norag_corpus.json",
            },
        }

        config = bench_configs.get(bench_type)
        if not config:
            benchmark_status["log"].append(f"Unknown benchmark type: {bench_type}")
            benchmark_status["message"] = "Failed"
            return

        output_path = str(results_dir / config["output"])
        cmd = [
            "python3", "-m", "benchmarks.evaluate", "eval",
            *config["args"],
            "--api-url", "http://localhost:8080",
            "--top-k", "5",
            "--max-tokens", "500",
            "--output", output_path,
            "--save-detailed",
            "--no-llm-judge",
        ]

        benchmark_status["log"].append(f"Output: {config['output']}")
        benchmark_status["log"].append(f"Command: {' '.join(cmd)}")

        process = subprocess.Popen(
            cmd, stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
            text=True, cwd=str(BASE_DIR),
            env={**os.environ, "PYTHONPATH": str(BASE_DIR)},
        )

        for line in iter(process.stdout.readline, ''):
            line = line.rstrip()
            if line:
                benchmark_status["log"].append(line)
                if len(benchmark_status["log"]) > 100:
                    benchmark_status["log"] = benchmark_status["log"][-100:]
        process.wait()

        if process.returncode == 0:
            benchmark_status["message"] = f"Complete: {config['output']}"
        else:
            benchmark_status["message"] = f"Failed (exit {process.returncode})"
    except Exception as e:
        benchmark_status["message"] = f"Error: {e}"
        benchmark_status["log"].append(f"Error: {e}")
    finally:
        benchmark_status["running"] = False


@app.get("/api/benchmark/status")
async def get_benchmark_status(request: Request):
    """Get benchmark run status and log."""
    if request.session.get("admin_authenticated") != True:
        raise HTTPException(status_code=403, detail="Admin authentication required")
    return benchmark_status


@app.get("/api/benchmark/results")
async def list_benchmark_results(request: Request):
    """List all benchmark result JSON files with summary metrics."""
    if request.session.get("admin_authenticated") != True:
        raise HTTPException(status_code=403, detail="Admin authentication required")

    results_dir = BASE_DIR / "benchmarks" / "results"
    if not results_dir.exists():
        return {"files": []}

    files = []
    for p in sorted(results_dir.rglob("*.json"), key=lambda x: x.stat().st_mtime, reverse=True):
        try:
            with open(p, "r") as f:
                data = json.load(f)
            agg = data.get("aggregate_metrics", {})
            judge = agg.get("llm_judge", {})
            files.append({
                "name": p.name,
                "path": str(p),
                "dir": p.parent.name if p.parent != results_dir else "",
                "metrics": {
                    "total": agg.get("total_problems") or agg.get("successful_evaluations", 0),
                    "semantic_sim": agg.get("avg_semantic_similarity"),
                    "judge_correctness": judge.get("avg_correctness"),
                    "avg_time": agg.get("avg_response_time_seconds"),
                    "pass_rate": agg.get("adversarial_pass_rate"),
                },
            })
        except Exception:
            files.append({"name": p.name, "path": str(p), "dir": "", "metrics": {}})

    return {"files": files[:50]}  # Limit to 50 most recent


@app.get("/api/benchmark/detail")
async def get_benchmark_detail(request: Request, name: str):
    """Get aggregate metrics for a specific benchmark result."""
    if request.session.get("admin_authenticated") != True:
        raise HTTPException(status_code=403, detail="Admin authentication required")

    results_dir = BASE_DIR / "benchmarks" / "results"
    # Search in results dir and subdirs
    for p in results_dir.rglob(name):
        if p.is_file():
            with open(p, "r") as f:
                data = json.load(f)
            # Return config + aggregate only (not detailed_results which can be huge)
            return {
                "file": p.name,
                "config": data.get("evaluation_config", {}),
                "aggregate": data.get("aggregate_metrics", {}),
            }
    raise HTTPException(404, f"Result file not found: {name}")


@app.post("/api/benchmark/compare")
async def compare_benchmarks(request: Request, body: dict):
    """Compare two benchmark result files."""
    if request.session.get("admin_authenticated") != True:
        raise HTTPException(status_code=403, detail="Admin authentication required")

    file_a = body.get("file_a", "")
    file_b = body.get("file_b", "")

    try:
        with open(file_a) as f:
            data_a = json.load(f)
        with open(file_b) as f:
            data_b = json.load(f)
    except Exception as e:
        return {"error": str(e)}

    agg_a = data_a.get("aggregate_metrics", {})
    agg_b = data_b.get("aggregate_metrics", {})
    judge_a = agg_a.get("llm_judge", {})
    judge_b = agg_b.get("llm_judge", {})

    comparisons = [
        ("Semantic Similarity", agg_a.get("avg_semantic_similarity"), agg_b.get("avg_semantic_similarity")),
        ("ROUGE-L", agg_a.get("avg_rouge_l_score"), agg_b.get("avg_rouge_l_score")),
        ("BLEU", agg_a.get("avg_bleu_score"), agg_b.get("avg_bleu_score")),
        ("Judge Correctness", judge_a.get("avg_correctness"), judge_b.get("avg_correctness")),
        ("Judge Completeness", judge_a.get("avg_completeness"), judge_b.get("avg_completeness")),
        ("Judge Quality", judge_a.get("avg_quality"), judge_b.get("avg_quality")),
        ("Retrieval Relevance", agg_a.get("avg_retrieval_relevance"), agg_b.get("avg_retrieval_relevance")),
        ("Response Time (s)", agg_a.get("avg_response_time_seconds"), agg_b.get("avg_response_time_seconds")),
        ("Adversarial Pass Rate", agg_a.get("adversarial_pass_rate"), agg_b.get("adversarial_pass_rate")),
    ]

    metrics = []
    for name, a, b in comparisons:
        if a is None and b is None:
            continue
        winner = "tie"
        if a is not None and b is not None:
            # Lower is better for response time
            if "Time" in name:
                winner = "A" if a < b else ("B" if b < a else "tie")
            else:
                winner = "A" if a > b else ("B" if b > a else "tie")
        metrics.append({"name": name, "a": a, "b": b, "winner": winner})

    return {"metrics": metrics}


@app.post("/api/rag/start")
async def start_rag(request: Request):
    """Start the RAG API"""
    if request.session.get("admin_authenticated") != True:
        raise HTTPException(status_code=403, detail="Admin authentication required")
    status = get_rag_status()
    if status.running:
        return {"message": "RAG API already running"}
    
    log_file = LOGS_DIR / "llm.log"
    LOGS_DIR.mkdir(parents=True, exist_ok=True)
    
    # Check data files exist
    docs_file = DATA_DIR / "docs.jsonl"
    embeddings_file = DATA_DIR / "embeddings.npy"
    if not docs_file.exists() or not embeddings_file.exists():
        raise HTTPException(400, "Missing data files. Run preprocessing first.")
    
    binary_path = RAG_API_DIR / "target" / "release" / "rag-api"
    
    # Inherit current env and add RAG-specific variables so llama-server
    # picks up batch sizes, thread counts, quality floor, etc.
    rag_env = os.environ.copy()
    for key in ("RAG_LLAMA_UBATCH", "RAG_LLAMA_BATCH", "RAG_LLAMA_THREADS",
                "RAG_QUALITY_FLOOR", "RAG_RETRIEVAL_MIN_SIMILARITY",
                "RAG_ENABLE_RERANKER", "LLAMA_SERVER_PATH"):
        val = os.getenv(key)
        if val:
            rag_env[key] = val

    # Detect if running inside Docker (different glibc/toolchain than host).
    # If so, use nsenter for build/run in host namespaces.
    in_docker = os.path.exists("/.dockerenv")
    host_dir = os.getenv("HOST_PROJECT_DIR", "/home/nilsc/llmsforexportcontrolreasearch")
    # HOST_PROJECT_DIR can be set to the wrong directory if docker compose was launched
    # from a subfolder. Normalize it to a path that actually contains rag-api/.
    host_dir_path = Path(host_dir)
    if not (host_dir_path / "rag-api").exists() and (host_dir_path.parent / "rag-api").exists():
        host_dir_path = host_dir_path.parent
    host_dir = str(host_dir_path)
    host_binary = str(binary_path).replace("/workspace", host_dir)
    host_cwd = str(RAG_API_DIR).replace("/workspace", host_dir)

    # Always rebuild on start so restarts pick up latest code changes.
    # When management runs in Docker it is root; nsenter runs cargo with HOME=/root, so rustup
    # has no default. Set RAG_BUILD_USER (see docker-compose) to the host login that owns ~/.rustup.
    rag_build_user = (os.getenv("RAG_BUILD_USER") or "").strip()
    if in_docker:
        if rag_build_user:
            build_cmd = (
                "set -e; "
                f"TARGET_USER={shlex.quote(rag_build_user)}; "
                'TARGET_HOME=$(getent passwd "$TARGET_USER" | cut -d: -f6); '
                'if [ -z "$TARGET_HOME" ]; then echo "RAG_BUILD_USER not found: $TARGET_USER" >&2; exit 1; fi; '
                'export HOME="$TARGET_HOME" RUSTUP_HOME="$TARGET_HOME/.rustup" CARGO_HOME="$TARGET_HOME/.cargo"; '
                'export PATH="$HOME/.cargo/bin:/usr/local/sbin:/usr/local/bin:/usr/sbin:/usr/bin:/sbin:/bin"; '
                f"cd {shlex.quote(host_cwd)} && "
                "command -v cargo >/dev/null || { echo 'cargo not found for this user; install rustup' >&2; exit 127; }; "
                "cargo build --release"
            )
        else:
            build_cmd = (
                f"cd {host_cwd} && "
                "export PATH=\"/usr/local/sbin:/usr/local/bin:/usr/sbin:/usr/bin:/sbin:/bin:$HOME/.cargo/bin:$PATH\"; "
                "CARGO_BIN=\"$(command -v cargo || true)\"; "
                "if [ -z \"$CARGO_BIN\" ]; then "
                "  for p in \"$HOME/.cargo/bin/cargo\" /home/*/.cargo/bin/cargo \"/usr/local/cargo/bin/cargo\" \"/opt/cargo/bin/cargo\"; do "
                "    if [ -x \"$p\" ]; then CARGO_BIN=\"$p\"; break; fi; "
                "  done; "
                "fi; "
                "if [ -z \"$CARGO_BIN\" ]; then "
                "  echo 'cargo not found on host PATH or common locations' >&2; "
                "  exit 127; "
                "fi; "
                "CARGO_HOME=\"$(dirname \"$(dirname \"$CARGO_BIN\")\")\"; "
                "USER_HOME=\"$(dirname \"$CARGO_HOME\")\"; "
                "if [ -d \"$USER_HOME/.rustup\" ]; then "
                "  export HOME=\"$USER_HOME\" CARGO_HOME=\"$USER_HOME/.cargo\" RUSTUP_HOME=\"$USER_HOME/.rustup\"; "
                "fi; "
                "\"$CARGO_BIN\" build --release"
            )
        build_result = subprocess.run(
            [
                "nsenter", "-t", "1", "-m", "-u", "-i", "-n", "--", "bash", "-lc",
                build_cmd
            ],
            capture_output=True,
            text=True
        )
    else:
        build_result = subprocess.run(
            ["cargo", "build", "--release"],
            cwd=RAG_API_DIR,
            capture_output=True,
            text=True
        )
    if build_result.returncode != 0:
        err = (build_result.stderr or build_result.stdout or "unknown error")[:1200]
        raise HTTPException(500, f"Build failed: {err}")

    # Start each RAG run with a fresh log file to keep UI logs scoped to current session.
    with open(log_file, 'w') as f:
        f.write(f"=== Starting RAG API at {datetime.now()} ===\n")

    if in_docker:
        host_log = str(log_file).replace("/workspace", host_dir)
        # Build env exports, translating /workspace paths to host paths
        env_parts = []
        for k, v in rag_env.items():
            if k.startswith("RAG_") or k == "LLAMA_SERVER_PATH":
                v = v.replace("/workspace", host_dir)
                env_parts.append(f'{k}={v}')
        env_exports = " ".join(env_parts)
        shell_cmd = f"cd {host_cwd} && {env_exports} nohup {host_binary} >> {host_log} 2>&1 &"
        subprocess.Popen(
            ["nsenter", "-t", "1", "-m", "-u", "-i", "-n", "--", "bash", "-c", shell_cmd],
            start_new_session=True,
        )
    else:
        with open(log_file, 'a') as f:
            subprocess.Popen(
                [str(binary_path)],
                cwd=RAG_API_DIR,
                stdout=f,
                stderr=subprocess.STDOUT,
                start_new_session=True,
                env=rag_env,
            )

    # Poll health endpoint to confirm startup
    import urllib.request
    api_url = os.getenv("RAG_API_URL", "http://localhost:8080")
    started = False
    for _ in range(30):  # up to 60 seconds
        time.sleep(2)
        try:
            req = urllib.request.urlopen(f"{api_url}/health", timeout=2)
            if req.status == 200:
                started = True
                break
        except Exception:
            pass

    if started:
        return {"message": "RAG API started and healthy."}
    return {"message": "RAG API starting... still loading model. Check logs for progress."}


def _kill_process(pid: int) -> bool:
    """Try to kill a process by PID. Returns True if it was killed or already gone."""
    try:
        proc = psutil.Process(pid)
        proc.kill()
        proc.wait(timeout=3)
        return True
    except psutil.NoSuchProcess:
        return True
    except (psutil.AccessDenied, psutil.TimeoutExpired):
        return False


@app.post("/api/rag/stop")
async def stop_rag(request: Request):
    """Stop the RAG API and its llama-server child processes, force-unload VRAM"""
    if request.session.get("admin_authenticated") != True:
        raise HTTPException(status_code=403, detail="Admin authentication required")
    status = get_rag_status()
    killed_rag = False
    # 1) Kill llama-server first (releases GPU VRAM)
    out = subprocess.run(["pkill", "-9", "-f", "llama-server"], capture_output=True, text=True)
    time.sleep(0.5)
    # 2) Kill RAG API: by PID if we have it (most reliable), else by name
    if status.running and status.pid:
        killed_rag = _kill_process(status.pid)
    if not killed_rag:
        for pattern in ("rag-api", "rag_api"):
            r = subprocess.run(["pkill", "-9", "-f", pattern], capture_output=True)
            if r.returncode == 0:
                killed_rag = True
                break
    time.sleep(0.5)
    # 3) Second pass for any surviving llama-server
    subprocess.run(["pkill", "-9", "-f", "llama-server"], capture_output=True)
    time.sleep(0.5)
    subprocess.run(["pkill", "-9", "-f", "rag-api"], capture_output=True)
    subprocess.run(["pkill", "-9", "-f", "rag_api"], capture_output=True)
    time.sleep(0.5)
    if status.running:
        return {"message": "RAG API stop requested (llama-server and rag-api killed). Refresh status."}
    return {"message": "No RAG process was running; any orphaned llama-server processes were cleaned up."}


@app.post("/api/rag/restart")
async def restart_rag(request: Request):
    """Restart the RAG API"""
    if request.session.get("admin_authenticated") != True:
        raise HTTPException(status_code=403, detail="Admin authentication required")
    await stop_rag(request)
    time.sleep(2)
    await start_rag(request)
    return {"message": "RAG API restarting..."}


@app.post("/api/docker/pull")
async def docker_compose_pull(request: Request, body: dict):
    """Run `docker compose pull` for open-webui and/or grobid (admin only)."""
    if request.session.get("admin_authenticated") != True:
        raise HTTPException(status_code=403, detail="Admin authentication required")
    if not DOCKER_COMPOSE_FILE.is_file():
        raise HTTPException(
            status_code=500,
            detail=f"docker-compose.yml not found at {DOCKER_COMPOSE_FILE}",
        )
    raw = body.get("services")
    if not raw:
        raise HTTPException(status_code=400, detail='Missing "services" list, e.g. ["open-webui"] or ["grobid"]')
    if isinstance(raw, str):
        services = [raw]
    else:
        services = list(raw)
    for s in services:
        if s not in DOCKER_PULL_SERVICES:
            raise HTTPException(
                status_code=400,
                detail=f'Invalid service "{s}". Allowed: {sorted(DOCKER_PULL_SERVICES)}',
            )
    docker_bin = resolve_docker_cli()
    if not docker_bin:
        raise HTTPException(
            status_code=503,
            detail="Docker CLI not found. Set DOCKER_BIN or rebuild management (Docker static CLI in /usr/local/bin/docker). Mount /var/run/docker.sock on the service.",
        )
    recreate = bool(body.get("recreate", True))
    cmd = [
        docker_bin,
        "compose",
        "-p",
        COMPOSE_PROJECT_NAME,
        "-f",
        str(DOCKER_COMPOSE_FILE),
        "pull",
        *services,
    ]
    tail = 12000
    try:
        r = subprocess.run(
            cmd,
            cwd=str(BASE_DIR),
            capture_output=True,
            text=True,
            timeout=900,
        )
    except subprocess.TimeoutExpired:
        raise HTTPException(status_code=504, detail="docker compose pull timed out after 900s")
    pull_ok = r.returncode == 0
    out_pull = (r.stdout or "")[-tail:]
    err_pull = (r.stderr or "")[-tail:]

    up_stdout = ""
    up_stderr = ""
    up_rc: Optional[int] = None
    up_cmd: Optional[list] = None
    up_ok = True

    if pull_ok and recreate:
        up_cmd = [
            docker_bin,
            "compose",
            "-p",
            COMPOSE_PROJECT_NAME,
            "-f",
            str(DOCKER_COMPOSE_FILE),
            "up",
            "-d",
            *services,
        ]
        try:
            ru = subprocess.run(
                up_cmd,
                cwd=str(BASE_DIR),
                capture_output=True,
                text=True,
                timeout=300,
            )
        except subprocess.TimeoutExpired:
            return {
                "ok": False,
                "pull_ok": True,
                "recreate": True,
                "command": cmd,
                "stdout": out_pull,
                "stderr": err_pull,
                "message": "Pull succeeded but docker compose up -d timed out after 300s.",
            }
        up_rc = ru.returncode
        up_ok = ru.returncode == 0
        up_stdout = (ru.stdout or "")[-tail:]
        up_stderr = (ru.stderr or "")[-tail:]

    overall_ok = pull_ok and (not recreate or up_ok)
    if not pull_ok:
        msg = f"Pull failed (exit {r.returncode})."
    elif recreate and up_rc is not None:
        msg = (
            "Pull and recreate finished."
            if overall_ok
            else f"Pull OK but docker compose up failed (exit {up_rc})."
        )
    elif recreate:
        msg = "Pull finished."
    else:
        msg = "Pull finished (recreate skipped)."

    return {
        "ok": overall_ok,
        "pull_ok": pull_ok,
        "recreate": recreate,
        "returncode": r.returncode,
        "command": cmd,
        "stdout": out_pull,
        "stderr": err_pull,
        "up_command": up_cmd,
        "up_returncode": up_rc,
        "up_stdout": up_stdout,
        "up_stderr": up_stderr,
        "message": msg,
    }


def _docker_pull_stream_generate(services: list, recreate: bool, docker_bin: str):
    """Generator: live stdout from docker compose pull then optional up -d. Control lines: ##MGMT##..."""
    cmd = [
        docker_bin,
        "compose",
        "-p",
        COMPOSE_PROJECT_NAME,
        "-f",
        str(DOCKER_COMPOSE_FILE),
        "pull",
        *services,
    ]
    yield "##MGMT##STATUS:pull\n"
    try:
        p = subprocess.Popen(
            cmd,
            cwd=str(BASE_DIR),
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            text=True,
            bufsize=1,
        )
    except OSError as e:
        yield f"##MGMT##RESULT:{json.dumps({'ok': False, 'message': str(e)})}\n"
        return
    if p.stdout:
        for line in p.stdout:
            yield line
    rc = p.wait()
    if rc != 0:
        yield f"##MGMT##RESULT:{json.dumps({'ok': False, 'pull_ok': False, 'message': f'Pull failed (exit {rc})'})}\n"
        return
    if not recreate:
        yield f"##MGMT##RESULT:{json.dumps({'ok': True, 'pull_ok': True, 'message': 'Pull finished (recreate skipped).'})}\n"
        return
    yield "##MGMT##STATUS:up\n"
    up_cmd = [
        docker_bin,
        "compose",
        "-p",
        COMPOSE_PROJECT_NAME,
        "-f",
        str(DOCKER_COMPOSE_FILE),
        "up",
        "-d",
        *services,
    ]
    try:
        p2 = subprocess.Popen(
            up_cmd,
            cwd=str(BASE_DIR),
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            text=True,
            bufsize=1,
        )
    except OSError as e:
        yield f"##MGMT##RESULT:{json.dumps({'ok': False, 'pull_ok': True, 'message': str(e)})}\n"
        return
    if p2.stdout:
        for line in p2.stdout:
            yield line
    rc2 = p2.wait()
    ok = rc2 == 0
    msg = "Pull and recreate finished." if ok else f"Pull OK but docker compose up failed (exit {rc2})."
    yield f"##MGMT##RESULT:{json.dumps({'ok': ok, 'pull_ok': True, 'message': msg})}\n"


@app.post("/api/docker/pull/stream")
async def docker_compose_pull_stream(request: Request):
    """Same as /api/docker/pull but streams stdout live (text/plain). Lines ##MGMT##... are control/status."""
    if request.session.get("admin_authenticated") != True:
        raise HTTPException(status_code=403, detail="Admin authentication required")
    if not DOCKER_COMPOSE_FILE.is_file():
        raise HTTPException(
            status_code=500,
            detail=f"docker-compose.yml not found at {DOCKER_COMPOSE_FILE}",
        )
    body = await request.json()
    raw = body.get("services")
    if not raw:
        raise HTTPException(status_code=400, detail='Missing "services" list')
    services = [raw] if isinstance(raw, str) else list(raw)
    for s in services:
        if s not in DOCKER_PULL_SERVICES:
            raise HTTPException(
                status_code=400,
                detail=f'Invalid service "{s}". Allowed: {sorted(DOCKER_PULL_SERVICES)}',
            )
    docker_bin = resolve_docker_cli()
    if not docker_bin:
        raise HTTPException(
            status_code=503,
            detail="Docker CLI not found. Set DOCKER_BIN or rebuild management image. Mount /var/run/docker.sock.",
        )
    recreate = bool(body.get("recreate", True))
    return StreamingResponse(
        _docker_pull_stream_generate(services, recreate, docker_bin),
        media_type="text/plain; charset=utf-8",
    )


def execute_preprocessing(config: PreprocessConfig):
    """Execute the full preprocessing pipeline"""
    preprocessing_status["running"] = True
    preprocessing_status["progress"] = 0
    preprocessing_status["message"] = "Starting preprocessing..."
    _preprocess_log_reset(["Starting preprocessing pipeline..."])
    
    vision_server_process = None
    
    try:
        # Use the same host-aware command path across the entire preprocessing pipeline.
        def _run_stream(cmd: list, cwd: Optional[str] = None) -> subprocess.Popen:
            return _run_host_aware(cmd, cwd=cwd, stream=True)

        # Verify Python exists
        if not BASILISK_PYTHON.exists():
            raise FileNotFoundError(f"Basilisk Python not found at {BASILISK_PYTHON}")
        
        _preprocess_log_append(f"Using Python: {BASILISK_PYTHON}")
        
        # Start vision server if needed
        if config.use_vision_analysis and config.vision_mode == "local":
            _preprocess_log_append("Starting vision server...")
            if VISION_SERVER_SCRIPT.exists():
                vision_server_process = _run_stream([str(VISION_SERVER_SCRIPT)], cwd=str(LLAMA_DIR))
                _preprocess_log_append("Vision server starting on port 8081...")
                time.sleep(10)  # Give it time to load model
            else:
                _preprocess_log_append(f"Warning: Vision server script not found at {VISION_SERVER_SCRIPT}")
        
        # Step 1: Run ingest.py
        preprocessing_status["message"] = "Ingesting PDFs..."
        preprocessing_status["progress"] = 10
        _preprocess_log_append("Step 1: Running ingest.py...")
        cmd = [
            str(BASILISK_PYTHON), "-u", str(PREPROCESS_DIR / "ingest.py"),
            "--in_dir", str(PDF_DIR),
            "--out", str(DATA_DIR / "raw.jsonl")
        ]
        if config.use_grobid:
            cmd.append("--use-grobid")
        if config.use_figure_detection:
            cmd.extend(["--use-figure-detection", "--doclayout-model", config.doclayout_model])
        if config.use_vision_analysis:
            cmd.extend(["--use-vision-analysis", "--vision-mode", config.vision_mode, "--vision-server-url", config.vision_server_url])
        if config.use_camelot:
            cmd.append("--use-camelot")
        if config.use_ocr:
            cmd.append("--ocr")
        
        _preprocess_log_append(f"Command: {' '.join(cmd)}")
        
        # Run command and stream output
        process = _run_stream(cmd)
        
        for line in iter(process.stdout.readline, ''):
            if line:
                _preprocess_log_append(line.rstrip())
        
        process.wait()
        _preprocess_log_append(f"Exit code: {process.returncode}")
        
        if process.returncode != 0:
            raise RuntimeError(f"ingest.py failed with exit code {process.returncode}")
        
        # Step 2: Run chunk.py
        preprocessing_status["message"] = "Chunking documents..."
        preprocessing_status["progress"] = 40
        _preprocess_log_append("Step 2: Running chunk.py...")
        cmd = [
            str(BASILISK_PYTHON), "-u", str(PREPROCESS_DIR / "chunk.py"),
            "--in", str(DATA_DIR / "raw.jsonl"),
            "--out-docs", str(DATA_DIR / "docs.jsonl"),
            "--out-meta", str(DATA_DIR / "meta.json")
        ]
        process = _run_stream(cmd)
        for line in iter(process.stdout.readline, ''):
            if line:
                _preprocess_log_append(line.rstrip())
        process.wait()
        _preprocess_log_append(f"Exit code: {process.returncode}")
        if process.returncode != 0:
            raise RuntimeError(f"chunk.py failed with exit code {process.returncode}")
        
        # Step 3: Run summarize.py (augment docs.jsonl with summary field)
        preprocessing_status["message"] = "Summarizing chunks..."
        preprocessing_status["progress"] = 60
        _preprocess_log_append("Step 3: Running summarize.py...")
        cmd = [
            str(BASILISK_PYTHON), "-u", str(PREPROCESS_DIR / "summarize.py"),
            "--in", str(DATA_DIR / "docs.jsonl"),
            "--out", str(DATA_DIR / "docs.jsonl"),
        ]
        process = _run_stream(cmd)
        for line in iter(process.stdout.readline, ''):
            if line:
                _preprocess_log_append(line.rstrip())
        process.wait()
        _preprocess_log_append(f"Exit code: {process.returncode}")
        if process.returncode != 0:
            raise RuntimeError(f"summarize.py failed with exit code {process.returncode}")

        # Step 4: Run embed.py
        preprocessing_status["message"] = "Generating embeddings..."
        preprocessing_status["progress"] = 80
        _preprocess_log_append("Step 4: Running embed.py...")
        cmd = [
            str(BASILISK_PYTHON), "-u", str(PREPROCESS_DIR / "embed.py"),
            "--in", str(DATA_DIR / "docs.jsonl"),
            "--out", str(DATA_DIR / "embeddings.npy"),
        ]
        process = _run_stream(cmd)
        embed_progress = 80
        for line in iter(process.stdout.readline, ''):
            if line:
                _preprocess_log_append(line.rstrip())
                # Keep UI alive during long embed runs even without exact %
                if embed_progress < 94:
                    embed_progress += 1
                    preprocessing_status["progress"] = embed_progress
        process.wait()
        _preprocess_log_append(f"Exit code: {process.returncode}")
        if process.returncode != 0:
            raise RuntimeError(f"embed.py failed with exit code {process.returncode}")
        
        # Step 5: Delete tantivy index
        preprocessing_status["message"] = "Cleaning old indexes..."
        preprocessing_status["progress"] = 95
        tantivy_index = DATA_DIR / "tantivy_index"
        if tantivy_index.exists():
            shutil.rmtree(tantivy_index)
        
        preprocessing_status["message"] = "Preprocessing complete!"
        preprocessing_status["progress"] = 100
        preprocessing_status["last_run"] = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
        _preprocess_log_append("✓ Preprocessing completed successfully")
        
    except Exception as e:
        preprocessing_status["message"] = f"Error: {str(e)}"
        _preprocess_log_append(f"✗ Error: {str(e)}")
        import traceback
        _preprocess_log_append(traceback.format_exc())
    finally:
        # Stop vision server if we started it
        if vision_server_process:
            _preprocess_log_append("Stopping vision server...")
            vision_server_process.terminate()
            try:
                vision_server_process.wait(timeout=5)
            except subprocess.TimeoutExpired:
                vision_server_process.kill()
        
        preprocessing_status["running"] = False


def execute_chunk():
    """Run chunk step only: raw.jsonl → docs.jsonl + meta.json"""
    preprocessing_status["running"] = True
    preprocessing_status["progress"] = 0
    preprocessing_status["message"] = "Chunking..."
    _preprocess_log_reset(["Running chunk.py..."])
    
    try:
        if not BASILISK_PYTHON.exists():
            raise FileNotFoundError(f"Basilisk Python not found at {BASILISK_PYTHON}")
        _preprocess_log_append(f"Using Python: {BASILISK_PYTHON}")
        
        cmd = [
            str(BASILISK_PYTHON), "-u", str(PREPROCESS_DIR / "chunk.py"),
            "--in", str(DATA_DIR / "raw.jsonl"),
            "--out-docs", str(DATA_DIR / "docs.jsonl"),
            "--out-meta", str(DATA_DIR / "meta.json")
        ]
        process = _run_host_aware(cmd, cwd=str(BASE_DIR), stream=True)
        for line in iter(process.stdout.readline, ''):
            if line:
                _preprocess_log_append(line.rstrip())
        process.wait()
        _preprocess_log_append(f"Exit code: {process.returncode}")
        if process.returncode != 0:
            raise RuntimeError(f"chunk.py failed with exit code {process.returncode}")
        
        preprocessing_status["message"] = "Chunk complete!"
        preprocessing_status["progress"] = 100
        preprocessing_status["last_run"] = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
        _preprocess_log_append("✓ Chunk step completed")
    except Exception as e:
        preprocessing_status["message"] = f"Error: {str(e)}"
        _preprocess_log_append(f"✗ Error: {str(e)}")
    finally:
        preprocessing_status["running"] = False


def execute_rembed():
    """Run embed step only: docs.jsonl → embeddings.npy, then clear tantivy"""
    preprocessing_status["running"] = True
    preprocessing_status["progress"] = 0
    preprocessing_status["message"] = "Re-embedding..."
    _preprocess_log_reset(["Running embed.py..."])
    
    try:
        if not BASILISK_PYTHON.exists():
            raise FileNotFoundError(f"Basilisk Python not found at {BASILISK_PYTHON}")
        _preprocess_log_append(f"Using Python: {BASILISK_PYTHON}")
        
        cmd = [
            str(BASILISK_PYTHON), "-u", str(PREPROCESS_DIR / "embed.py"),
            "--in", str(DATA_DIR / "docs.jsonl"),
            "--out", str(DATA_DIR / "embeddings.npy"),
        ]
        process = _run_host_aware(cmd, cwd=str(BASE_DIR), stream=True)
        rembed_progress = 20
        for line in iter(process.stdout.readline, ''):
            if line:
                _preprocess_log_append(line.rstrip())
                if rembed_progress < 80:
                    rembed_progress += 2
                    preprocessing_status["progress"] = rembed_progress
        process.wait()
        _preprocess_log_append(f"Exit code: {process.returncode}")
        if process.returncode != 0:
            raise RuntimeError(f"embed.py failed with exit code {process.returncode}")
        
        preprocessing_status["progress"] = 80
        tantivy_index = DATA_DIR / "tantivy_index"
        if tantivy_index.exists():
            shutil.rmtree(tantivy_index)
            _preprocess_log_append("✓ Cleared tantivy index")
        
        preprocessing_status["message"] = "Re-embed complete! Restart RAG API to use new embeddings."
        preprocessing_status["progress"] = 100
        preprocessing_status["last_run"] = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
        _preprocess_log_append("✓ Re-embed step completed")
    except Exception as e:
        preprocessing_status["message"] = f"Error: {str(e)}"
        _preprocess_log_append(f"✗ Error: {str(e)}")
    finally:
        preprocessing_status["running"] = False


def execute_rebuild():
    """Rebuild indexes from existing data"""
    preprocessing_status["running"] = True
    preprocessing_status["progress"] = 0
    preprocessing_status["message"] = "Rebuilding indexes..."
    _preprocess_log_reset([])
    
    try:
        # Delete tantivy index
        preprocessing_status["progress"] = 50
        tantivy_index = DATA_DIR / "tantivy_index"
        if tantivy_index.exists():
            shutil.rmtree(tantivy_index)
            _preprocess_log_append("✓ Deleted old tantivy index")
        
        preprocessing_status["message"] = "Index rebuild complete! Restart RAG API to rebuild."
        preprocessing_status["progress"] = 100
        preprocessing_status["last_run"] = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
        _preprocess_log_append("✓ Indexes cleared. Restart RAG API to rebuild from data.")
        
    except Exception as e:
        preprocessing_status["message"] = f"Error: {str(e)}"
        _preprocess_log_append(f"✗ Error: {str(e)}")
    finally:
        preprocessing_status["running"] = False


if __name__ == "__main__":
    import uvicorn
    uvicorn.run(app, host="0.0.0.0", port=9000)
