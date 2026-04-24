#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Sanity checks for the fixed three-file contract."""
import argparse, json, numpy as np


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--docs", required=True)
    ap.add_argument("--emb", required=True)
    ap.add_argument("--meta", required=True)
    args = ap.parse_args()

    chunk_ids = []
    with open(args.docs, "r", encoding="utf-8") as f:
        for ln in f:
            if not ln.strip(): continue
            o = json.loads(ln)
            for k in ["doc_id","chunk_id","text","section_title","section_level","page_num","lang"]:
                assert k in o, f"Missing {k} in docs.jsonl line"
            chunk_ids.append(o["chunk_id"])

    emb = np.load(args.emb)
    assert emb.shape[0] == len(chunk_ids), "Row/line mismatch"
    norms = np.linalg.norm(emb, axis=1)
    assert np.allclose(norms, 1.0, atol=1e-3), "Embeddings must be L2-normalized"

    with open(args.meta, "r", encoding="utf-8") as f:
        meta = json.load(f)
    assert set(meta.keys()) == set(chunk_ids), "meta.json keys must equal chunk_ids"

    print("Validation OK")


if __name__ == "__main__":
    main()