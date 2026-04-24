# Setup Guide: Reranker, Re-chunking & Re-embedding

This document explains how to download and export the cross-encoder reranker to ONNX, and how to re-chunk and re-embed your documents after changes.

---

## 1. Download & Export the Reranker to ONNX

The reranker uses `BAAI/bge-reranker-v2-m3` (or `BAAI/bge-reranker-base`) as a cross-encoder. The Rust API loads it via ONNX Runtime, so you need to export the model to ONNX format.

### Prerequisites

```bash
pip install transformers optimum[onnxruntime] tokenizers
```

### Step 1: Export to ONNX

```bash
# Create the output directory
mkdir -p models/onnx/bge-reranker

# Export using Hugging Face Optimum
optimum-cli export onnx \
  --model BAAI/bge-reranker-v2-m3 \
  --task text-classification \
  models/onnx/bge-reranker/

# This creates:
#   models/onnx/bge-reranker/model.onnx
#   models/onnx/bge-reranker/tokenizer.json
#   models/onnx/bge-reranker/config.json
#   ... (other files)
```

### Step 2: Verify the export

```python
from optimum.onnxruntime import ORTModelForSequenceClassification
from transformers import AutoTokenizer

tokenizer = AutoTokenizer.from_pretrained("models/onnx/bge-reranker")
model = ORTModelForSequenceClassification.from_pretrained("models/onnx/bge-reranker")

pairs = [["What is propulsion?", "Propulsion is the generation of thrust..."]]
inputs = tokenizer(pairs, padding=True, truncation=True, return_tensors="pt", max_length=512)
scores = model(**inputs).logits
print(f"Relevance score: {scores[0].item():.4f}")
```

### Step 3: Verify Rust loads it

When you start the RAG API, you should see:
```
Loading reranker model from "models/onnx/bge-reranker"...
Reranker model loaded successfully (GPU-accelerated)
Cross-encoder reranker loaded successfully
```

If the model is not found, the API runs without reranking (graceful degradation).

### Alternative: bge-reranker-base (smaller, faster)

If you want a smaller model:
```bash
mkdir -p models/onnx/bge-reranker
optimum-cli export onnx \
  --model BAAI/bge-reranker-base \
  --task text-classification \
  models/onnx/bge-reranker/
```

---

## 2. Re-chunking Documents

After modifying the chunking pipeline (e.g., enabling semantic chunking, hierarchical mode, or changing token limits), you need to re-chunk your documents.

### Standard chunking

```bash
python preprocess/chunk.py \
  --in data/raw.jsonl \
  --out-docs data/docs.jsonl \
  --out-meta data/meta.json \
  --min-tok 200 \
  --max-tok 800 \
  --overlap 1 \
  --dedup \
  --simhash-th 3
```

### With semantic boundary detection

Adds topic-aware chunk breaks using embedding similarity between paragraphs:

```bash
python preprocess/chunk.py \
  --in data/raw.jsonl \
  --out-docs data/docs.jsonl \
  --out-meta data/meta.json \
  --min-tok 200 \
  --max-tok 800 \
  --overlap 1 \
  --dedup \
  --semantic \
  --semantic-threshold 0.65 \
  --semantic-device cuda
```

### With hierarchical (parent-child) chunking

Creates both large parent chunks (for LLM context) and small child chunks (for retrieval):

```bash
python preprocess/chunk.py \
  --in data/raw.jsonl \
  --out-docs data/docs.jsonl \
  --out-meta data/meta.json \
  --min-tok 100 \
  --parent-max-tok 1200 \
  --child-max-tok 300 \
  --overlap 1 \
  --dedup \
  --hierarchical \
  --semantic
```

Child chunks have `parent_chunk_id` in their metadata, allowing the API to expand context to the parent when needed.

### Token estimation

The chunker uses `tiktoken` (cl100k_base) for accurate token counting. Install it:
```bash
pip install tiktoken
```
If tiktoken is not installed, it falls back to a word-based heuristic (1.3 tokens/word).

---

## 3. Re-embedding Documents

After re-chunking, you must re-embed so the embeddings align with the new chunks.

### Standard embedding (with metadata enrichment)

```bash
python preprocess/embed.py \
  --in data/docs.jsonl \
  --out data/embeddings.npy \
  --model BAAI/bge-large-en-v1.5 \
  --batch 64 \
  --device cuda
```

This automatically prepends `[Section: ... | Source: ...]` to each chunk before embedding (metadata enrichment), improving retrieval for section/document-specific queries.

### Without metadata enrichment

```bash
python preprocess/embed.py \
  --in data/docs.jsonl \
  --out data/embeddings.npy \
  --model BAAI/bge-large-en-v1.5 \
  --no-metadata
```

### Output files

- `data/embeddings.npy` — float32 embedding matrix (rows aligned with docs.jsonl)
- `data/embeddings.ids.txt` — chunk IDs sidecar (for debugging)

---

## 4. Full Re-processing Pipeline

When you change the chunking strategy or embedding model, run everything in order:

```bash
# 1. Re-chunk
python preprocess/chunk.py \
  --in data/raw.jsonl \
  --out-docs data/docs.jsonl \
  --out-meta data/meta.json \
  --min-tok 200 --max-tok 800 \
  --overlap 1 --dedup --semantic

# 2. Re-embed
python preprocess/embed.py \
  --in data/docs.jsonl \
  --out data/embeddings.npy \
  --device cuda

# 3. Delete the old BM25 index (it will be rebuilt on server start)
rm -rf data/tantivy_index

# 4. Restart the RAG API
cd rag-api && cargo run --release
```

The server will rebuild the HNSW dense index and Tantivy BM25 index from the new data on startup.

---

## 5. Embedding Model for Reranker (ONNX)

The **embedder** (for queries) also runs as ONNX. If you need to re-export it:

```bash
mkdir -p models/onnx/bge-large
optimum-cli export onnx \
  --model BAAI/bge-large-en-v1.5 \
  --task feature-extraction \
  models/onnx/bge-large/
```

This creates the files the Rust `QueryEmbedder` loads at startup.

---

## Summary of model directory structure

```
models/
├── onnx/
│   ├── bge-large/            # Query embedder (ONNX)
│   │   ├── model.onnx
│   │   └── tokenizer.json
│   └── bge-reranker/         # Cross-encoder reranker (ONNX, optional)
│       ├── model.onnx
│       └── tokenizer.json
└── *.gguf                    # LLM models for llama.cpp
```
