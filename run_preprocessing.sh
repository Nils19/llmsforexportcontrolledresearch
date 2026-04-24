#!/bin/bash
#
# Script to run preprocessing pipeline with vision server
# - Starts vision server in background
# - Runs preprocessing in background
# - Logs all output to files
#

set -e  # Exit on error

# Configuration
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
LOG_DIR="${SCRIPT_DIR}/logs"
VISION_SERVER_LOG="${LOG_DIR}/vision_server.log"
PREPROCESS_LOG="${LOG_DIR}/preprocessing.log"
COMBINED_LOG="${LOG_DIR}/combined.log"
PID_FILE="${LOG_DIR}/pids.txt"

# Default values (can be overridden by environment variables or arguments)
VISION_SERVER_URL="${VISION_SERVER_URL:-http://localhost:8081}"
GROBID_URL="${GROBID_URL:-http://localhost:8070}"
IN_DIR="${IN_DIR:-./pdfs}"
OUT_FILE="${OUT_FILE:-./data/raw.jsonl}"
USE_GROBID="${USE_GROBID:-true}"
USE_FIGURE_DETECTION="${USE_FIGURE_DETECTION:-true}"
USE_EQUATION_EXTRACTION="${USE_EQUATION_EXTRACTION:-true}"
USE_CAMELOT="${USE_CAMELOT:-true}"
USE_VISION_ANALYSIS="${USE_VISION_ANALYSIS:-true}"

# Create log directory
mkdir -p "${LOG_DIR}"

# Function to cleanup on exit
cleanup() {
    echo "[$(date '+%Y-%m-%d %H:%M:%S')] Cleaning up processes..." | tee -a "${COMBINED_LOG}"
    if [ -f "${PID_FILE}" ]; then
        while read -r pid; do
            if kill -0 "$pid" 2>/dev/null; then
                echo "[$(date '+%Y-%m-%d %H:%M:%S')] Killing process $pid" | tee -a "${COMBINED_LOG}"
                kill "$pid" 2>/dev/null || true
            fi
        done < "${PID_FILE}"
        rm -f "${PID_FILE}"
    fi
}

trap cleanup EXIT INT TERM

# Function to check if vision server is already running
check_vision_server() {
    if curl -s "${VISION_SERVER_URL}/health" > /dev/null 2>&1; then
        echo "[$(date '+%Y-%m-%d %H:%M:%S')] Vision server already running at ${VISION_SERVER_URL}" | tee -a "${COMBINED_LOG}"
        return 0
    fi
    return 1
}

# Function to start vision server
start_vision_server() {
    echo "[$(date '+%Y-%m-%d %H:%M:%S')] Starting vision server..." | tee -a "${COMBINED_LOG}"
    
    # Check disk space before starting
    DISK_USAGE=$(df / | tail -1 | awk '{print $5}' | sed 's/%//')
    DISK_FREE_GB=$(df -BG / | tail -1 | awk '{print $4}' | sed 's/G//')
    
    if [ "$DISK_USAGE" -gt 85 ]; then
        echo "[WARN] Disk usage is ${DISK_USAGE}% (only ${DISK_FREE_GB}GB free)" | tee -a "${COMBINED_LOG}"
        echo "[WARN] Cleaning up old temp files before starting vision server..." | tee -a "${COMBINED_LOG}"
        
        # Clean up old temp files (older than 1 hour to avoid deleting active process files)
        OLD_TEMP_COUNT=$(find /tmp -type f \( -name "page_*.png" -o -name "crop_*.png" \) -mmin +60 2>/dev/null | wc -l)
        if [ "$OLD_TEMP_COUNT" -gt 0 ]; then
            find /tmp -type f \( -name "page_*.png" -o -name "crop_*.png" \) -mmin +60 -delete 2>/dev/null
            echo "[INFO] Cleaned up $OLD_TEMP_COUNT old temp files (older than 1 hour)" | tee -a "${COMBINED_LOG}"
        fi
    fi
    
    if [ "$DISK_USAGE" -gt 95 ]; then
        echo "[ERROR] Disk usage is ${DISK_USAGE}% - too high to start vision server safely" | tee -a "${COMBINED_LOG}"
        echo "[ERROR] Please free up disk space or disable vision analysis" | tee -a "${COMBINED_LOG}"
        return 1
    fi
    
    # Check if start script exists
    VISION_SERVER_SCRIPT="${SCRIPT_DIR}/llama.cpp/start_vision_server.sh"
    if [ ! -f "${VISION_SERVER_SCRIPT}" ]; then
        echo "[ERROR] Vision server script not found: ${VISION_SERVER_SCRIPT}" | tee -a "${COMBINED_LOG}"
        echo "[ERROR] Please ensure the vision server script exists or start the server manually" | tee -a "${COMBINED_LOG}"
        return 1
    fi
    
    # Start vision server in background with log rotation
    # Note: start_vision_server.sh needs to be run from llama.cpp directory
    cd "${SCRIPT_DIR}/llama.cpp"
    # Rotate log if it gets too large (> 100MB)
    if [ -f "${VISION_SERVER_LOG}" ] && [ $(stat -f%z "${VISION_SERVER_LOG}" 2>/dev/null || stat -c%s "${VISION_SERVER_LOG}" 2>/dev/null || echo 0) -gt 104857600 ]; then
        mv "${VISION_SERVER_LOG}" "${VISION_SERVER_LOG}.old"
        echo "[$(date '+%Y-%m-%d %H:%M:%S')] Rotated vision server log (was > 100MB)" | tee -a "${COMBINED_LOG}"
    fi
    bash start_vision_server.sh >> "${VISION_SERVER_LOG}" 2>&1 &
    VISION_PID=$!
    echo "$VISION_PID" >> "${PID_FILE}"
    cd "${SCRIPT_DIR}"
    
    echo "[$(date '+%Y-%m-%d %H:%M:%S')] Vision server started with PID: $VISION_PID" | tee -a "${COMBINED_LOG}"
    
    # Wait for server to be ready (max 60 seconds)
    echo "[$(date '+%Y-%m-%d %H:%M:%S')] Waiting for vision server to be ready..." | tee -a "${COMBINED_LOG}"
    for i in {1..60}; do
        sleep 2
        if check_vision_server; then
            echo "[$(date '+%Y-%m-%d %H:%M:%S')] Vision server is ready!" | tee -a "${COMBINED_LOG}"
            return 0
        fi
        echo "[$(date '+%Y-%m-%d %H:%M:%S')] Waiting for vision server... ($i/60)" | tee -a "${COMBINED_LOG}"
        
        # Check if process died (disk space error)
        if ! kill -0 "$VISION_PID" 2>/dev/null; then
            echo "[ERROR] Vision server process died during startup (PID: $VISION_PID)" | tee -a "${COMBINED_LOG}"
            # Check if it's a disk space issue
            if tail -20 "${VISION_SERVER_LOG}" 2>/dev/null | grep -q "No space left\|ENOSPC"; then
                echo "[ERROR] Vision server failed due to disk space issue" | tee -a "${COMBINED_LOG}"
                echo "[ERROR] Please free up disk space or disable vision analysis with USE_VISION_ANALYSIS=false" | tee -a "${COMBINED_LOG}"
                return 1
            fi
            return 1
        fi
    done
    
    # Final check if server is actually running
    if ! check_vision_server; then
        echo "[WARN] Vision server started but health check failed" | tee -a "${COMBINED_LOG}"
        # Check log for errors
        if tail -20 "${VISION_SERVER_LOG}" 2>/dev/null | grep -q "No space left\|ENOSPC"; then
            echo "[ERROR] Vision server failed due to disk space issue" | tee -a "${COMBINED_LOG}"
            return 1
        fi
    fi
    
    echo "[WARN] Vision server may not be ready yet, but continuing..." | tee -a "${COMBINED_LOG}"
    return 0
}

# Function to run preprocessing
run_preprocessing() {
    echo "[$(date '+%Y-%m-%d %H:%M:%S')] Starting preprocessing..." | tee -a "${COMBINED_LOG}"
    
    # Build command (matching link.txt exactly)
    CMD="python preprocess/ingest.py"
    CMD="${CMD} --in_dir '${IN_DIR}'"
    CMD="${CMD} --out '${OUT_FILE}'"
    
    if [ "${USE_GROBID}" = "true" ]; then
        CMD="${CMD} --use-grobid"
        CMD="${CMD} --grobid-url '${GROBID_URL}'"
    fi
    
    if [ "${USE_FIGURE_DETECTION}" = "true" ]; then
        CMD="${CMD} --use-figure-detection"
    fi
    
    if [ "${USE_EQUATION_EXTRACTION}" = "true" ]; then
        CMD="${CMD} --use-equation-extraction"
    fi
    
    if [ "${USE_CAMELOT}" = "true" ]; then
        CMD="${CMD} --use-camelot"
    fi
    
    if [ "${USE_VISION_ANALYSIS}" = "true" ]; then
        CMD="${CMD} --use-vision-analysis"
        CMD="${CMD} --vision-mode local"
        CMD="${CMD} --vision-server-url '${VISION_SERVER_URL}'"
    fi
    
    # Add any additional arguments passed to this script
    if [ $# -gt 0 ]; then
        CMD="${CMD} $@"
    fi
    
    echo "[$(date '+%Y-%m-%d %H:%M:%S')] Running: ${CMD}" | tee -a "${COMBINED_LOG}"
    
    # Run preprocessing in background, logging to both files
    # Rotate log if it gets too large (> 50MB)
    if [ -f "${PREPROCESS_LOG}" ] && [ $(stat -f%z "${PREPROCESS_LOG}" 2>/dev/null || stat -c%s "${PREPROCESS_LOG}" 2>/dev/null || echo 0) -gt 52428800 ]; then
        mv "${PREPROCESS_LOG}" "${PREPROCESS_LOG}.old"
        echo "[$(date '+%Y-%m-%d %H:%M:%S')] Rotated preprocessing log (was > 50MB)" | tee -a "${COMBINED_LOG}"
    fi
    cd "${SCRIPT_DIR}"
    eval "${CMD}" >> "${PREPROCESS_LOG}" 2>&1 &
    PREPROCESS_PID=$!
    
    echo "$PREPROCESS_PID" >> "${PID_FILE}"
    echo "[$(date '+%Y-%m-%d %H:%M:%S')] Preprocessing started with PID: $PREPROCESS_PID" | tee -a "${COMBINED_LOG}"
    echo "[$(date '+%Y-%m-%d %H:%M:%S')] Logs:" | tee -a "${COMBINED_LOG}"
    echo "  - Vision server: ${VISION_SERVER_LOG}" | tee -a "${COMBINED_LOG}"
    echo "  - Preprocessing: ${PREPROCESS_LOG}" | tee -a "${COMBINED_LOG}"
    echo "  - Combined: ${COMBINED_LOG}" | tee -a "${COMBINED_LOG}"
    echo "[$(date '+%Y-%m-%d %H:%M:%S')] PIDs saved to: ${PID_FILE}" | tee -a "${COMBINED_LOG}"
    
    # Wait for preprocessing to complete
    echo "[$(date '+%Y-%m-%d %H:%M:%S')] Waiting for preprocessing to complete..." | tee -a "${COMBINED_LOG}"
    wait $PREPROCESS_PID
    PREPROCESS_EXIT_CODE=$?
    
    if [ $PREPROCESS_EXIT_CODE -eq 0 ]; then
        echo "[$(date '+%Y-%m-%d %H:%M:%S')] Preprocessing completed successfully!" | tee -a "${COMBINED_LOG}"
    else
        echo "[$(date '+%Y-%m-%d %H:%M:%S')] Preprocessing failed with exit code: $PREPROCESS_EXIT_CODE" | tee -a "${COMBINED_LOG}"
    fi
    
    return $PREPROCESS_EXIT_CODE
}

# Main execution
main() {
    echo "=========================================" | tee -a "${COMBINED_LOG}"
    echo "[$(date '+%Y-%m-%d %H:%M:%S')] Starting preprocessing pipeline" | tee -a "${COMBINED_LOG}"
    echo "=========================================" | tee -a "${COMBINED_LOG}"
    echo "Configuration:" | tee -a "${COMBINED_LOG}"
    echo "  - Input directory: ${IN_DIR}" | tee -a "${COMBINED_LOG}"
    echo "  - Output file: ${OUT_FILE}" | tee -a "${COMBINED_LOG}"
    echo "  - GROBID URL: ${GROBID_URL}" | tee -a "${COMBINED_LOG}"
    echo "  - Vision server URL: ${VISION_SERVER_URL}" | tee -a "${COMBINED_LOG}"
    echo "  - Use GROBID: ${USE_GROBID}" | tee -a "${COMBINED_LOG}"
    echo "  - Use figure detection: ${USE_FIGURE_DETECTION}" | tee -a "${COMBINED_LOG}"
    echo "  - Use equation extraction: ${USE_EQUATION_EXTRACTION}" | tee -a "${COMBINED_LOG}"
    echo "  - Use Camelot: ${USE_CAMELOT}" | tee -a "${COMBINED_LOG}"
    echo "  - Use vision analysis: ${USE_VISION_ANALYSIS}" | tee -a "${COMBINED_LOG}"
    echo "=========================================" | tee -a "${COMBINED_LOG}"
    
    # Check if vision server is already running
    if ! check_vision_server; then
        # Start vision server
        start_vision_server || {
            echo "[ERROR] Failed to start vision server" | tee -a "${COMBINED_LOG}"
            exit 1
        }
    fi
    
    # Run preprocessing
    run_preprocessing "$@"
    EXIT_CODE=$?
    
    echo "=========================================" | tee -a "${COMBINED_LOG}"
    echo "[$(date '+%Y-%m-%d %H:%M:%S')] Pipeline finished with exit code: $EXIT_CODE" | tee -a "${COMBINED_LOG}"
    echo "=========================================" | tee -a "${COMBINED_LOG}"
    
    exit $EXIT_CODE
}

# Parse arguments (pass through to ingest.py)
main "$@"

