# RAG Management Service

Web-based management interface for the RAG API system.

## Features

- **RAG API Control**: Start, stop, and restart the RAG API service
- **PDF Upload**: Upload new PDFs for processing
- **Preprocessing Configuration**: Choose which preprocessing features to use:
  - GROBID structure extraction
  - Figure detection (with YOLO model size selection)
  - Camelot table extraction
  - OCR
- **Real-time Status**: Monitor RAG API status, resource usage, and preprocessing progress
- **Statistics Dashboard**: View PDF counts, processed chunks, and data file status
- **Preprocessing Logs**: Real-time log viewing during preprocessing

## Quick Start

```bash
cd management-service
./start.sh
```

The service will be available at: http://localhost:9000

## Manual Setup

```bash
cd management-service
python3 -m venv venv
source venv/bin/activate
pip install -r requirements.txt
python3 app.py
```

## API Endpoints

- `GET /` - Web UI
- `GET /api/status` - RAG API status
- `GET /api/stats` - System statistics
- `POST /api/upload` - Upload PDFs
- `POST /api/preprocessing/run` - Run full preprocessing pipeline
- `POST /api/preprocessing/rebuild` - Rebuild indexes only
- `POST /api/rag/start` - Start RAG API
- `POST /api/rag/stop` - Stop RAG API
- `POST /api/rag/restart` - Restart RAG API

## Workflow

1. **Upload PDFs** - Add new documents via the web interface
2. **Configure Preprocessing** - Select which features to enable
3. **Run Preprocessing** - Process PDFs to extract text, figures, tables
4. **Monitor Progress** - Watch real-time logs and progress bar
5. **Restart RAG API** - After preprocessing, restart to rebuild indexes
6. **Query** - Use the RAG API with updated knowledge base
