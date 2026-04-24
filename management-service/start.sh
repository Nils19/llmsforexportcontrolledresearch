#!/bin/bash
set -euo pipefail

echo "Starting RAG Management Service..."

# Install dependencies if needed
if [ ! -d "venv" ]; then
    echo "Creating virtual environment..."
    python3 -m venv venv
fi

source venv/bin/activate
pip install -q -r requirements.txt

# Start the service
python3 app.py
