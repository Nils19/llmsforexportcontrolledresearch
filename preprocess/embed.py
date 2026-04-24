#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Embed docs.jsonl → embeddings.npy
Guarantees: float32, L2-normalized rows, order aligned to docs.jsonl lines.
"""
import argparse
import json
import os
import time

import numpy as np
from sentence_transformers import SentenceTransformer


def load_texts(docs_path, enrich_metadata=True):
    """Load texts from docs.jsonl, optionally prepending section/doc metadata.

    When enrich_metadata=True, prepends section title and doc_id to the text
    so the embedding captures structural context. This dramatically improves
    retrieval for queries that reference specific papers or sections.
    """
    texts, ids = [], []
    with open(docs_path, "r", encoding="utf-8") as f:
        for line in f:
            if not line.strip():
                continue
            o = json.loads(line)
            raw_text = o["text"]

            if enrich_metadata:
                # Build metadata prefix for richer embeddings
                parts = []
                section_title = o.get("section_title")
                if section_title and section_title.strip():
                    parts.append(f"Section: {section_title.strip()}")
                doc_id = o.get("doc_id", "")
                if doc_id:
                    parts.append(f"Source: {doc_id}")

                if parts:
                    prefix = " | ".join(parts)
                    raw_text = f"[{prefix}]\n{raw_text}"

            texts.append(raw_text)
            ids.append(o["chunk_id"])
    return texts, ids


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--in", dest="input", required=True, help="/data/docs.jsonl")
    ap.add_argument("--out", required=True, help="/data/embeddings.npy")
    ap.add_argument("--model", default="BAAI/bge-large-en-v1.5", 
                   help="Embedding model (default: BGE-large, better for technical/scientific text)")
    ap.add_argument("--batch", type=int, default=64)
    ap.add_argument("--device", default=None, help="cuda or cpu (None=auto)")
    ap.add_argument("--no-metadata", action="store_true",
                    help="Disable section/doc metadata enrichment in embeddings")
    args = ap.parse_args()

    t0 = time.perf_counter()
    texts, ids = load_texts(args.input, enrich_metadata=not args.no_metadata)
    if not args.no_metadata:
        print("[INFO] Metadata enrichment enabled (section titles + doc IDs prepended to chunks)")
    assert len(texts) > 0, "No texts found"
    print(f"[INFO] Loaded {len(texts)} chunks from {args.input} ({time.perf_counter() - t0:.1f}s)")

    # Init model
    t1 = time.perf_counter()
    model = SentenceTransformer(args.model, device=args.device)
    print(f"[INFO] Model loaded ({time.perf_counter() - t1:.1f}s)")

    # BGE-large-en-v1.5 was trained with instruction on QUERY side only.
    # Documents/passages should NOT have a prefix — only queries get the
    # "Represent this sentence for searching relevant passages: " instruction.
    # E5 models use "passage: " prefix for documents.
    if "e5" in args.model.lower():
        texts = [f"passage: {t}" for t in texts]
    # BGE and other models: no prefix for passages
    t2 = time.perf_counter()
    vecs = model.encode(
        texts,
        batch_size=args.batch,
        convert_to_numpy=True,
        normalize_embeddings=True,
        show_progress_bar=True,
    )
    elapsed_encode = time.perf_counter() - t2
    if vecs.dtype != np.float32:
        vecs = vecs.astype(np.float32)

    os.makedirs(os.path.dirname(args.out) or ".", exist_ok=True)
    np.save(args.out, vecs)

    # Optional: write ids sidecar for debugging (not used by Rust)
    with open(os.path.splitext(args.out)[0] + ".ids.txt", "w", encoding="utf-8") as fid:
        for cid in ids:
            fid.write(cid + "\n")

    total_elapsed = time.perf_counter() - t0
    print(f"Saved embeddings → {args.out} with shape {vecs.shape} (float32, L2-normed)")
    print(f"[INFO] Embedding: {elapsed_encode:.1f}s | Total: {total_elapsed:.1f}s")


if __name__ == "__main__":
    main()