# RAG System for Aerospace & Export-Controlled Research

A production-grade Retrieval-Augmented Generation system for scientific PDFs, built for aerospace engineering and export control research. Features hybrid retrieval (dense + BM25 + cross-encoder reranking), scientific document understanding (figures, tables, equations), and a Rust API with OpenAI-compatible endpoints.

---

## Architecture

```
                  ┌─────────────────┐
                  │   Open-WebUI     │  :3001  Chat frontend
                  └────────┬────────┘
                           │ OpenAI-compat API
                  ┌────────▼────────┐
                  │    RAG API       │  :8080  Rust (Axum)
                  │  ┌────────────┐ │
                  │  │llama-server│ │  :8081+ LLM inference (llama.cpp)
                  │  └────────────┘ │
                  │  Dense + BM25   │         HNSW + Tantivy
                  │  Reranker (ONNX)│         bge-reranker cross-encoder
                  │  Embedder (ONNX)│         bge-large-en-v1.5
                  └────────┬────────┘
                           │
              ┌────────────┼──────────────┐
              ▼            ▼              ▼
         data/docs.jsonl  embeddings.npy  models/*.gguf
```

### Retrieval Pipeline

1. Query embedding (BGE-large, ONNX)
2. Dense retrieval (HNSW nearest-neighbor)
3. BM25 retrieval (Tantivy keyword search)
4. Reciprocal Rank Fusion (merge dense + BM25)
5. Cross-encoder reranking (optional, BGE-reranker)
6. Maximal Marginal Relevance (diversity selection)
7. LLM generation with citations

### Preprocessing Pipeline

```
PDFs → GROBID (structure) → ingest.py → raw.jsonl → chunk.py → docs.jsonl → embed.py → embeddings.npy
         ↓                      ↓
    figures/tables/         equations
    equations extracted     figures analyzed
```

---

## Table of Contents

- [Quick Start](#quick-start)
  - [Host-side prerequisites](#host-side-prerequisites-install-once)
  - [1. Clone and configure](#1-clone-and-configure)
  - [2. Three host-side setup steps](#2-three-host-side-setup-steps)
  - [3. Start the containers and use the admin panel](#3-start-the-containers-and-use-the-admin-panel)
- [Manual Setup](#manual-setup)
  - [1. Clone and Setup](#1-clone-and-setup)
  - [2. Python Environment](#2-python-environment)
  - [3. Build llama.cpp](#3-build-llamacpp)
  - [4. Download Models](#4-download-models)
  - [5. Export Models to ONNX](#5-export-models-to-onnx)
  - [6. Add PDFs and Preprocess](#6-add-pdfs-and-preprocess)
  - [7. Build and Run RAG API](#7-build-and-run-rag-api)
- [Docker Compose Services](#docker-compose-services)
- [API Endpoints](#api-endpoints)
- [Preprocessing Options](#preprocessing-options)
- [Benchmarking & Evaluation](#benchmarking--evaluation)
- [Configuration](#configuration)
- [Project Structure](#project-structure)
- [Troubleshooting](#troubleshooting)

---

## Quick Start

Docker Compose runs three services in containers: GROBID, the management UI, and Open-WebUI. **It does not install Rust, Python, or your GPU toolchain** — those live on the host because the RAG API and `llama-server` need direct GPU access. Plan for a bit of host-side setup before the admin panel can do its job.

### Host-side prerequisites (install once)

| Requirement | Version | Notes |
|-------------|---------|-------|
| Python | 3.11–3.12 | For preprocessing scripts |
| Rust | nightly | For the RAG API (install via `rustup`) |
| Docker | 20+ | For the three containerized services |
| CMake | 3.14+ | For the llama.cpp build |
| GPU | NVIDIA (CUDA) or AMD (ROCm) | For LLM inference and ONNX |

**Installing Rust** (if you don't already have it):

```bash
# Install rustup (the Rust toolchain manager)
curl --proto '=https' --tlsv1.2 -sSf https://sh.rustup.rs | sh

# Reload your shell environment, then switch to nightly
source "$HOME/.cargo/env"
rustup default nightly
rustup update
```

On Debian/Ubuntu you may also need `build-essential` and `pkg-config` for native crates:

```bash
sudo apt install build-essential pkg-config libssl-dev
```

### 1. Clone and configure

```bash
git clone --recursive https://github.com/Nils19/llmsforexportcontrolledresearch.git
cd llmsforexportcontrolledresearch
mkdir -p models/onnx pdfs data logs
```

> If you cloned without `--recursive`, run `git submodule update --init` to fetch the `llama.cpp` source.

**Set your admin password** before starting any services. The management UI defaults to `password` / `change-this-in-production`, which you do not want on any machine with a network interface:

```bash
cat > .env <<'EOF'
ADMIN_PASSWORD=pick-something-real
SESSION_SECRET_KEY=$(openssl rand -hex 32)
EOF
```

### 2. Three host-side setup steps

Do these once; after that the management UI handles everything.

1. **Python environment + dependencies** — see [Manual Setup §2](#2-python-environment)
2. **Build `llama.cpp` for your GPU** — see [Manual Setup §3](#3-build-llamacpp)
3. **Export embedding + reranker models to ONNX** — see [Manual Setup §5](#5-export-models-to-onnx)

### 3. Start the containers and use the admin panel

```bash
docker compose up -d --build
```

| Service | URL |
|---------|-----|
| Management UI | http://localhost:9000 |
| Open-WebUI (chat) | http://localhost:3001 |
| GROBID | http://localhost:8070 |

Log into the management UI with the password you set in `.env`. From there you can:

- Upload PDFs (or drop them in `pdfs/`)
- Run preprocessing (ingest → chunk → embed) with one click
- Drop `.gguf` files into `models/` and pick one from the dropdown
- **Start the RAG API** (the UI calls `cargo build --release` and launches the Rust binary on the host with GPU access)
- Run benchmarks and view system health

No terminal needed after the initial setup.

### If you prefer the terminal

```bash
cd rag-api && cargo run --release
```

Useful while developing the RAG API itself; for day-to-day use, the management UI is easier.

---

## Manual Setup

Detailed reference for the three host-side setup steps, plus the optional terminal-only preprocessing flow. Prerequisites are listed in [Quick Start](#host-side-prerequisites-install-once).

### 1. Clone and Setup

```bash
git clone https://github.com/Nils19/llmsforexportcontrolledresearch.git
cd llmsforexportcontrolledresearch
mkdir -p models/onnx pdfs data logs
```

### 2. Python Environment

```bash
python3 -m venv .venv
source .venv/bin/activate

pip install --upgrade pip
pip install -r requirements.txt
```

### 3. Build llama.cpp

The RAG API uses llama.cpp's `llama-server` for LLM inference. You need to build it for your GPU.

#### AMD GPU (ROCm)

Clone llama.cpp (if not already present), then build with ROCm using your system’s HIP/Clang:

```bash
# From repo root
git clone https://github.com/ggerganov/llama.cpp.git llama.cpp   # if needed

# Check your ROCm GPU architecture (e.g. gfx906, gfx1100 for RX 7900)
rocminfo | grep gfx

# Create build dir and configure with HIP from hipconfig
mkdir -p llama.cpp/build-rocm
cd llama.cpp/build-rocm && rm -rf *

HIPCXX="$(hipconfig -l)/clang" HIP_PATH="$(hipconfig -R)" cmake .. \
  -DGGML_HIP=ON \
  -DAMDGPU_TARGETS="gfx906" \
  -DCMAKE_BUILD_TYPE=Release

# Build (from build-rocm)
cmake --build . --config Release -j$(nproc)
```

Use your GPU’s target in `-DAMDGPU_TARGETS` (e.g. `gfx906`, `gfx1100`). Then set the environment variable so the RAG API finds the server:

```bash
# From repo root
export LLAMA_SERVER_PATH="$(pwd)/llama.cpp/build-rocm/bin/llama-server"
```

#### NVIDIA GPU (CUDA)

```bash
git clone https://github.com/ggerganov/llama.cpp.git
cd llama.cpp

cmake -B build-cuda \
  -DGGML_CUDA=ON \
  -DCMAKE_BUILD_TYPE=Release

cmake --build build-cuda --config Release -j$(nproc)

cd ..
```

```bash
export LLAMA_SERVER_PATH="$(pwd)/llama.cpp/build-cuda/bin/llama-server"
```

#### CPU Only (no GPU)

```bash
git clone https://github.com/ggerganov/llama.cpp.git
cd llama.cpp

cmake -B build -DCMAKE_BUILD_TYPE=Release
cmake --build build --config Release -j$(nproc)

cd ..
export LLAMA_SERVER_PATH="$(pwd)/llama.cpp/build/bin/llama-server"
```

### 4. Download Models

```bash
# LLM model (GGUF format) — choose one:

# DeepSeek R1 Distill Qwen 7B (recommended for RAG — reasoning model)
huggingface-cli download bartowski/DeepSeek-R1-Distill-Qwen-7B-GGUF \
  DeepSeek-R1-Distill-Qwen-7B-Q4_K_M.gguf \
  --local-dir models/

# Or Llama 3.1 8B Instruct
huggingface-cli download bartowski/Meta-Llama-3.1-8B-Instruct-GGUF \
  Meta-Llama-3.1-8B-Instruct-Q4_K_M.gguf \
  --local-dir models/
```

Tell the RAG API which model to load:

```bash
echo "DeepSeek-R1-Distill-Qwen-7B-Q4_K_M.gguf" > data/active_llm_model.txt
```

### 5. Export Models to ONNX

The RAG API loads embedding and (optionally) reranker models via ONNX Runtime for fast GPU inference.

```bash
# Embedding model (required)
python export_to_onnx.py \
  --model BAAI/bge-large-en-v1.5 \
  --output models/onnx/bge-large

# Reranker model (optional but recommended — big quality boost)
# (optimum is already installed via requirements.txt)
optimum-cli export onnx \
  --model BAAI/bge-reranker-v2-m3 \
  --task text-classification \
  models/onnx/bge-reranker/
```

### 6. Add PDFs and Preprocess

#### DocLayout-YOLO (figure / layout detection)

This repo uses **[DocLayout-YOLO](https://github.com/opendatalab/DocLayout-YOLO)** when you pass `--use-figure-detection` to `preprocess/ingest.py` (see `preprocess/figure_extractor.py`). The upstream project is the official implementation ([paper](https://arxiv.org/abs/2410.12628)); inference-only install is enough for preprocessing.

**Python package**

Already installed via `requirements.txt` (`doclayout-yolo` + `huggingface_hub`). No extra step needed.

**Install from source (full repo / development, optional)**

```bash
git clone https://github.com/opendatalab/DocLayout-YOLO.git
cd DocLayout-YOLO
conda create -n doclayout_yolo python=3.10   # optional
conda activate doclayout_yolo
pip install -e .
```

**Weights**

- By default, weights are **downloaded automatically** from Hugging Face the first time you run ingest with figure detection (`docstructbench` or `docsynth300k` — see `--doclayout-model` in `preprocess/ingest.py`). For example, DocStructBench uses `juliozhao/DocLayout-YOLO-DocStructBench` and file `doclayout_yolo_docstructbench_imgsz1024.pt` (see upstream README and [HF usage](https://github.com/opendatalab/DocLayout-YOLO)).
- To use a **local checkpoint** instead, pass `--doclayout-weights /path/to/model.pt` (must be a non-empty, valid `.pt` file). A zero-byte placeholder under `models/` will not work.

```bash
# Copy your documents
cp /path/to/your/papers/*.pdf pdfs/

# Start GROBID (if not using docker compose)
docker run -d --name grobid -p 8070:8070 lfoppiano/grobid:0.8.0
# Wait ~60s for startup, then:
curl http://localhost:8070/api/isalive  # → true

# Step 1: Ingest — extract text, figures, tables, equations from PDFs
python preprocess/ingest.py \
  --in_dir ./pdfs \
  --out ./data/raw.jsonl \
  --use-grobid \
  --use-figure-detection \
  --doclayout-model docstructbench \
  --use-equation-extraction \
  --use-camelot \
  --equation-confidence 0.65 \
  --device cuda

# Step 2: Chunk — split into retrieval-sized pieces
python preprocess/chunk.py \
  --in ./data/raw.jsonl \
  --out-docs ./data/docs.jsonl \
  --out-meta ./data/meta.json \
  --min-tok 200 \
  --max-tok 800 \
  --overlap 1 \
  --dedup \
  --semantic \
  --semantic-threshold 0.65

# Step 3: Embed — generate dense vectors
python preprocess/embed.py \
  --in ./data/docs.jsonl \
  --out ./data/embeddings.npy \
  --model BAAI/bge-large-en-v1.5 \
  --batch 64 \
  --device cuda

# Step 4: Validate
python preprocess/eval_retrieval.py \
  --docs ./data/docs.jsonl \
  --emb ./data/embeddings.npy \
  --meta ./data/meta.json
```

### 7. Build and Run RAG API

```bash
cd rag-api
cargo build --release
cargo run --release

# Output:
# Loading 1,234 documents...
# Loading embeddings (1024 dims)...
# Building HNSW index...
# Building BM25 index...
# Loading reranker model... (if available)
# Starting llama-server on port 8081...
# === Server Ready ===
# Listening on http://0.0.0.0:8080
```

---

## Docker Compose Services

```bash
docker compose up -d          # Start all services
docker compose down           # Stop all services
docker compose logs -f        # Follow logs
docker compose up -d --build  # Rebuild and start
```

| Service | Port | Description |
|---------|------|-------------|
| `grobid` | 8070 | PDF structure extraction (GROBID) |
| `management` | 9000 | Admin UI — upload PDFs, manage models, run preprocessing |
| `open-webui` | 3001 | Chat frontend (connects to RAG API on :8080) |
| `preprocessing` | — | On-demand: `docker compose run --rm preprocessing` |

The **RAG API** (port 8080) runs natively on the host because it needs direct GPU access for llama-server and ONNX inference. Start it via the management UI or manually with `cd rag-api && cargo run --release`.

### Environment Variables

Create a `.env` file (optional):

```bash
ADMIN_PASSWORD=your-secure-password
SESSION_SECRET_KEY=your-random-secret-key
```

---

## API Endpoints

### Health Check

```bash
curl http://localhost:8080/health
```

### Direct Query

```bash
curl -X POST http://localhost:8080/query \
  -H "Content-Type: application/json" \
  -d '{
    "query": "What specific impulse was measured for the Hall thruster?",
    "top_k": 8,
    "max_tokens": 800
  }'
```

### Chat Completions (OpenAI-compatible)

```bash
curl -X POST http://localhost:8080/v1/chat/completions \
  -H "Content-Type: application/json" \
  -d '{
    "model": "deepseek-r1-distill-qwen-7b-rag",
    "messages": [{"role": "user", "content": "Compare ion and Hall thrusters"}],
    "stream": true
  }'
```

### Retrieval Only (no generation)

```bash
curl -X POST http://localhost:8080/api/retrieve \
  -H "Content-Type: application/json" \
  -d '{"query": "export control ITAR", "top_k": 10}'
```

### List Models

```bash
curl http://localhost:8080/v1/models
```

---

## Preprocessing Options

### ingest.py

| Flag | Description |
|------|-------------|
| `--use-grobid` | Enable GROBID for scientific structure extraction |
| `--grobid-url URL` | GROBID server URL (default: `http://localhost:8070`) |
| `--use-figure-detection` | Detect figures/diagrams with DocLayout-YOLO |
| `--yolo-model-size {n,s,m,l,x}` | YOLO model size (n=fast, x=accurate) |
| `--use-equation-extraction` | Extract LaTeX equations with pix2tex |
| `--equation-confidence N` | Min confidence for equations (default: 0.65) |
| `--use-camelot` | Extract tables with Camelot |
| `--use-vision-analysis` | Analyze figures with vision model (DeepSeek) |
| `--ocr` | Enable Tesseract OCR fallback |
| `--device {cuda,cpu}` | Device for ML models |

### chunk.py

| Flag | Description |
|------|-------------|
| `--min-tok N` | Minimum chunk size in tokens (default: 200) |
| `--max-tok N` | Maximum chunk size in tokens (default: 800) |
| `--overlap N` | Sentence overlap between chunks |
| `--dedup` | Enable SimHash near-duplicate removal |
| `--simhash-th N` | Hamming distance threshold (default: 3) |
| `--semantic` | Enable semantic boundary detection |
| `--semantic-threshold N` | Topic boundary threshold (default: 0.65) |
| `--hierarchical` | Enable parent-child chunking |
| `--parent-max-tok N` | Parent chunk size (default: 1200) |
| `--child-max-tok N` | Child chunk size (default: 300) |

### embed.py

| Flag | Description |
|------|-------------|
| `--model NAME` | Embedding model (default: `BAAI/bge-large-en-v1.5`) |
| `--batch N` | Batch size (default: 64) |
| `--device {cuda,cpu}` | Device for embedding |
| `--no-metadata` | Disable section/source metadata enrichment |

---

## Benchmarking & Evaluation

### Built-in Benchmarks

31 problems across aerospace domains (APBench + EngiBench):

```bash
# Run evaluation with LLM-as-a-judge
python benchmarks/evaluate.py eval --benchmark both --save-detailed

# Use an external judge (recommended — don't self-judge with 7B)
python benchmarks/evaluate.py eval \
  --judge-url https://api.openai.com/v1 \
  --judge-model gpt-4o \
  --judge-api-key $OPENAI_API_KEY
```

### Corpus-Grounded Tests

Generate test questions from your actual documents:

```bash
# Generate 100 questions grounded in your corpus
python benchmarks/generate_corpus_tests.py \
  --docs data/docs.jsonl \
  --llm-url http://localhost:8080/v1 \
  --num-questions 100

# Evaluate
python benchmarks/evaluate.py eval \
  --benchmark custom \
  --custom-file benchmarks/corpus_tests.json \
  --save-detailed
```

### Compare Runs

```bash
python benchmarks/evaluate.py compare \
  benchmarks/results/baseline.json \
  benchmarks/results/with_reranker.json
```

### Metrics

| Metric | What it measures |
|--------|-----------------|
| BLEU / ROUGE-L | Surface similarity to ground truth |
| Retrieval Recall | Were answer-bearing chunks retrieved? |
| Citation Accuracy | Do [E#] references point to real sources? |
| Source Chunk Hit | Was the exact source chunk retrieved? (corpus tests) |
| Source Doc Hit | Was the correct document retrieved? (corpus tests) |
| LLM Judge (C/Comp/Q) | Correctness, completeness, quality (0-10) |

---

## Configuration

### Environment Variables

| Variable | Default | Description |
|----------|---------|-------------|
| `DATA_PATH` | `../data` | Directory for docs.jsonl, embeddings, meta |
| `MODELS_PATH` | `../models` | Directory for ONNX models and GGUF LLMs |
| `PDFS_PATH` | `../pdfs` | Directory for source PDFs |
| `LLAMA_SERVER_PATH` | (auto-detect) | Path to llama-server binary (**must match your build**) |
| `RAG_LLM_MODEL` | (from active_llm_model.txt) | GGUF model filename |
| `RAG_API_PUBLIC_URL` | `http://localhost:8080/` | Public URL for PDF links |
| `RAG_QUALITY_FLOOR` | `0.65` | Min best-chunk similarity for RAG mode (below = fallback to LLM) |
| `RRF_K` | `30` | Reciprocal rank fusion K constant (lower = stronger rank discrimination) |

> **Important: `LLAMA_SERVER_PATH`**
>
> This must point to **your** llama.cpp build. Update it in `docker-compose.yml` under the management service's environment section to match your build directory:
>
> - **CUDA**: `LLAMA_SERVER_PATH=/workspace/llama.cpp/build-cuda/bin/llama-server`
> - **ROCm**: `LLAMA_SERVER_PATH=/workspace/llama.cpp/build-rocm/bin/llama-server`
> - **CPU-only**: `LLAMA_SERVER_PATH=/workspace/llama.cpp/build/bin/llama-server`
>
> If the RAG API fails to start with "llama-server not found", this is the most likely cause.

### Runtime Tuning

These can be changed via environment variables without recompiling:

- **`RAG_QUALITY_FLOOR`**: When best retrieved chunk similarity is below this, discard all chunks and let the LLM answer from training knowledge (default: 0.65)
- **`RRF_K`**: Controls rank score discrimination in fusion. Lower values make top-ranked chunks stand out more (default: 30)
- **Context top-k**: Number of chunks sent to LLM (default: 8, set in code)
- **Server port**: Default 8080

---

## Project Structure

```
.
├── docker-compose.yml            # One-stop Docker Compose
├── Dockerfile.preprocessing      # Preprocessing container
├── requirements.txt              # Python dependencies
├── export_to_onnx.py             # ONNX model exporter
├── run_preprocessing.sh          # Full preprocessing pipeline script
│
├── rag-api/                      # Rust API server
│   ├── Cargo.toml
│   ├── dockerfile
│   └── src/
│       ├── main.rs               # Server setup, model loading
│       ├── llm.rs                # LLM engine (llama-server wrapper)
│       ├── embedder.rs           # ONNX query embedding
│       ├── data.rs               # Data structures
│       ├── routes/
│       │   ├── query.rs          # /query, /api/retrieve endpoints
│       │   ├── openai_compat.rs  # /v1/chat/completions (streaming SSE)
│       │   └── health.rs         # /health endpoint
│       └── retrieval/
│           ├── dense.rs          # HNSW vector search
│           ├── bm25.rs           # Tantivy keyword search
│           ├── fusion.rs         # Reciprocal Rank Fusion
│           ├── reranker.rs       # Cross-encoder reranking (ONNX)
│           └── mmr.rs            # Maximal Marginal Relevance
│
├── preprocess/                   # Python preprocessing pipeline
│   ├── ingest.py                 # PDF → structured JSONL
│   ├── chunk.py                  # Chunking (semantic, hierarchical, dedup)
│   ├── embed.py                  # Dense embedding generation
│   ├── eval_retrieval.py         # Data validation
│   ├── grobid_parser.py          # GROBID TEI-XML parser
│   ├── figure_extractor.py       # DocLayout-YOLO figure detection
│   ├── table_extractor.py        # Camelot table extraction
│   ├── equation_extractor.py     # pix2tex equation OCR
│   └── vision_analyzer.py        # Vision model figure analysis
│
├── management-service/           # FastAPI admin panel
│   ├── app.py                    # Admin UI, PDF upload, preprocessing controls
│   ├── Dockerfile
│   └── requirements.txt
│
├── benchmarks/                   # Evaluation suite
│   ├── evaluate.py               # LLM-as-judge + traditional metrics
│   ├── generate_corpus_tests.py  # Corpus-grounded test generator
│   ├── apbench/                  # 16 astrodynamics problems
│   ├── engibench/                # 15 engineering problems
│   └── run_evaluation.sh
│
├── data/                         # Runtime data (generated)
│   ├── docs.jsonl                # Document chunks
│   ├── embeddings.npy            # Dense vectors (float32)
│   ├── meta.json                 # Chunk metadata
│   ├── raw.jsonl                 # Raw ingested pages
│   ├── active_llm_model.txt      # Currently loaded LLM
│   └── tantivy_index/            # BM25 index (auto-rebuilt)
│
├── models/                       # ML models
│   ├── onnx/
│   │   ├── bge-large/            # Query embedder
│   │   └── bge-reranker/         # Cross-encoder reranker (optional)
│   └── *.gguf                    # LLM checkpoints
│
├── pdfs/                         # Source documents
└── logs/                         # Runtime logs
```

---

## Troubleshooting

| Problem | Solution |
|---------|----------|
| GROBID not ready | Wait ~60s after start. Check: `curl http://localhost:8070/api/isalive` |
| `llama-server not found` | Set `LLAMA_SERVER_PATH` env var to your llama.cpp build |
| llama.cpp ROCm build fails | Check `rocminfo \| grep gfx` and set correct `-DAMDGPU_TARGETS` |
| `cargo build` errors | Run `rustup default nightly && rustup update` |
| No models appear in OpenWebUI | Set Base URL to `http://host.docker.internal:8080/v1`, click refresh |
| Reranker not loading | Optional — runs without it. Export ONNX model to `models/onnx/bge-reranker/` |
| ONNX GPU errors | Check CUDA/ROCm toolkit is installed. Falls back to CPU if GPU unavailable |
| Low retrieval quality | Enable reranker, try `--semantic` chunking, increase `--max-tok` |
| tiktoken not installed | `pip install tiktoken` — falls back to word-based estimation without it |
| Management can't start RAG API | Ensure `cargo` is in PATH and the project is built (`cargo build --release` in `rag-api/`) |

---

## Hardware Requirements

| Component | Minimum | Recommended |
|-----------|---------|-------------|
| RAM | 8 GB | 16+ GB |
| VRAM | 6 GB (Q4 7B model) | 12+ GB |
| Disk | 10 GB (models + data) | 50+ GB (large corpus) |
| CPU | 4 cores | 8+ cores |

Quantized GGUF models (Q4_K_M) run well on 8 GB VRAM. Larger models or FP16 require more.
