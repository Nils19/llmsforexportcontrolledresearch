#!/bin/bash
#
# Detached version - runs completely in background with nohup
# Use this if you want to close your terminal and let it run
#

set -e

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
LOG_DIR="${SCRIPT_DIR}/logs"
mkdir -p "${LOG_DIR}"

# Run the main script with nohup, completely detached
cd "${SCRIPT_DIR}"
nohup bash run_preprocessing.sh "$@" > "${LOG_DIR}/nohup.log" 2>&1 &

MAIN_PID=$!
echo "Started preprocessing pipeline in background (PID: $MAIN_PID)"
echo "Logs are in: ${LOG_DIR}/"
echo "To check status: tail -f ${LOG_DIR}/combined.log"
echo "To stop: kill $MAIN_PID"

