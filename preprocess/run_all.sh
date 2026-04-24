#!/usr/bin/env bash
set -euo pipefail

IN_DIR=${IN_DIR:-/work/pdfs}
OUT_DIR=${OUT_DIR:-/work/data}
GROBID_URL=${GROBID_URL:-http://localhost:8070}

mkdir -p "$OUT_DIR"

sleep 10  # Wait for services to be up

# Now run the pipeline
python /app/preprocess/ingest.py \
  --in_dir "$IN_DIR" \
  --out "$OUT_DIR/raw.jsonl" \
  --use-grobid \
  --use-figure-detection \
  --yolo-model-size n \
  --ocr \
  --use-camelot

python /app/preprocess/chunk.py \
  --in "$OUT_DIR/raw.jsonl" \
  --out-docs "$OUT_DIR/docs.jsonl" \
  --out-meta "$OUT_DIR/meta.json" \
  --min-tok 300 \
  --max-tok 800 \
  --dedup

python /app/preprocess/embed.py \
  --in "$OUT_DIR/docs.jsonl" \
  --out "$OUT_DIR/embeddings.npy" \
  --model intfloat/multilingual-e5-large

python /app/preprocess/eval_retrieval.py \
  --docs "$OUT_DIR/docs.jsonl" \
  --emb "$OUT_DIR/embeddings.npy" \
  --meta "$OUT_DIR/meta.json"
