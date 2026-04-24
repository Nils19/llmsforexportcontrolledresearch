#!/usr/bin/env python3
"""Export sentence-transformers model to ONNX format."""
from sentence_transformers import SentenceTransformer
from optimum.onnxruntime import ORTModelForFeatureExtraction
from transformers import AutoTokenizer
import torch
import argparse

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--model', default='BAAI/bge-large-en-v1.5',
                       help='Model to export (default: BGE-large)')
    parser.add_argument('--output', default='./models/onnx/bge-large',
                       help='Output directory')
    args = parser.parse_args()
    
    model_name = args.model
    output_dir = args.output

    print(f"Loading model: {model_name}")
    model = SentenceTransformer(model_name)

    print(f"Exporting to ONNX: {output_dir}")
    # Get the underlying transformer model
    tokenizer = AutoTokenizer.from_pretrained(model_name)

    # Export to ONNX
    ort_model = ORTModelForFeatureExtraction.from_pretrained(
        model_name, 
        export=True
    )
    ort_model.save_pretrained(output_dir)
    tokenizer.save_pretrained(output_dir)

    print(f"✓ Model exported to {output_dir}")
    print(f"  - model.onnx")
    print(f"  - tokenizer files")
    print(f"\nNext steps:")
    print(f"1. Regenerate embeddings: python preprocess/embed.py --in ./data/docs.jsonl --out ./data/embeddings.npy --model {model_name}")
    print(f"2. Update RAG API config to use {output_dir}")
    print(f"3. Restart RAG API")

if __name__ == '__main__':
    main()