#!/usr/bin/env python3
"""Embed every unique gene chunk of the INNA-DNABERT dataset with DNABERT (frozen).

Reads reference_chunks.tsv + sample_chunks.tsv from prepare_inna_gene_dataset.py,
de-duplicates sequences (most chunks are identical to the reference across
samples), and stores one mean-pooled DNABERT embedding per unique sequence.
The INNA-DNABERT head (gene-level pooling + drug-conditioned gene attention)
is then trained on these cached embeddings, which makes training, ablations
and leave-one-lineage-out runs take minutes instead of hours.

Encoder choices (--encoder_dir):
  DNA_bert_6                                 pretrained DNABERT-6 (general DNA)
  dnabert_multilabel_output/best_model       DNABERT-6 already fine-tuned on the
                                             resistance windows (domain-adapted)

Outputs (in --output_dir):
  embeddings.npy          float16 [n_unique, hidden]
  embedding_index.tsv     seq_hash, row, length_bp
  config.json

Usage (HPC, GPU recommended):
  python embed_gene_chunks.py \
    --data_dir ../dnabert_preprocess/output_gene \
    --encoder_dir DNA_bert_6 \
    --output_dir ../dnabert_preprocess/output_gene/emb_dnabert6 \
    --batch_size 64 --device auto
"""

from __future__ import annotations

import argparse
import hashlib
import json
import time
from pathlib import Path

import numpy as np
import pandas as pd


def sequence_hash(sequence: str) -> str:
    return hashlib.sha1(sequence.encode("ascii")).hexdigest()


def kmerize(sequence: str, k: int) -> str:
    return " ".join(sequence[i: i + k] for i in range(len(sequence) - k + 1))


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Embed INNA-DNABERT gene chunks with a frozen DNABERT encoder.")
    parser.add_argument("--data_dir", required=True, help="Output folder of prepare_inna_gene_dataset.py")
    parser.add_argument("--encoder_dir", default="DNA_bert_6", help="DNABERT-6 folder or fine-tuned best_model folder.")
    parser.add_argument("--output_dir", required=True)
    parser.add_argument("--kmer", type=int, default=6)
    parser.add_argument("--max_seq_length", type=int, default=512)
    parser.add_argument("--batch_size", type=int, default=64)
    parser.add_argument("--pooling", choices=["mean", "cls"], default="mean")
    parser.add_argument("--device", default="auto", help="auto, cuda, mps, or cpu")
    parser.add_argument("--fp16", action="store_true", help="Use float16 autocast on CUDA.")
    return parser.parse_args()


def resolve_device(name: str):
    import torch

    if name != "auto":
        return torch.device(name)
    if torch.cuda.is_available():
        return torch.device("cuda")
    if torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")


def main() -> None:
    args = parse_args()
    import torch
    from tqdm.auto import tqdm
    from transformers import AutoTokenizer, BertModel

    data_dir = Path(args.data_dir)
    out_dir = Path(args.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    ref_chunks = pd.read_csv(data_dir / "reference_chunks.tsv", sep="\t")
    sample_chunks = pd.read_csv(data_dir / "sample_chunks.tsv", sep="\t", usecols=["sequence"])
    sequences = pd.unique(pd.concat([ref_chunks["sequence"], sample_chunks["sequence"]], ignore_index=True))
    sequences = [str(s) for s in sequences if isinstance(s, str) and len(s) >= args.kmer]
    print(f"[INFO] Unique chunk sequences to embed: {len(sequences)} "
          f"(reference {len(ref_chunks)}, mutated rows {len(sample_chunks)})")

    device = resolve_device(args.device)
    print(f"[INFO] Device: {device} | encoder: {args.encoder_dir}")
    tokenizer = AutoTokenizer.from_pretrained(args.encoder_dir, do_lower_case=False)
    # BertModel (not AutoModel) avoids the remote-code auto_map in DNA_bert_6;
    # it also loads the encoder part of a fine-tuned BertForSequenceClassification.
    model = BertModel.from_pretrained(args.encoder_dir, add_pooling_layer=False)
    model.to(device).eval()

    order = np.argsort([len(s) for s in sequences])  # length-sorted batches = less padding
    hidden = model.config.hidden_size
    embeddings = np.zeros((len(sequences), hidden), dtype=np.float32)
    start_time = time.time()
    use_autocast = args.fp16 and device.type == "cuda"

    with torch.no_grad():
        for begin in tqdm(range(0, len(order), args.batch_size), desc="Embedding"):
            batch_idx = order[begin: begin + args.batch_size]
            texts = [kmerize(sequences[i], args.kmer) for i in batch_idx]
            encoded = tokenizer(texts, padding=True, truncation=True, max_length=args.max_seq_length,
                                return_tensors="pt").to(device)
            with torch.autocast(device_type="cuda", dtype=torch.float16, enabled=use_autocast):
                hidden_states = model(**encoded).last_hidden_state.float()
            if args.pooling == "cls":
                pooled = hidden_states[:, 0]
            else:
                mask = encoded["attention_mask"].clone().float()
                mask[:, 0] = 0.0  # drop [CLS]
                lengths = encoded["attention_mask"].sum(dim=1)
                mask[torch.arange(mask.shape[0]), lengths - 1] = 0.0  # drop [SEP]
                pooled = (hidden_states * mask.unsqueeze(-1)).sum(dim=1) / mask.sum(dim=1, keepdim=True).clamp(min=1.0)
            embeddings[batch_idx] = pooled.cpu().numpy()

    np.save(out_dir / "embeddings.npy", embeddings.astype(np.float16))
    pd.DataFrame({
        "seq_hash": [sequence_hash(s) for s in sequences],
        "row": np.arange(len(sequences)),
        "length_bp": [len(s) for s in sequences],
    }).to_csv(out_dir / "embedding_index.tsv", sep="\t", index=False)
    config = {
        "data_dir": str(data_dir), "encoder_dir": str(args.encoder_dir), "kmer": args.kmer,
        "max_seq_length": args.max_seq_length, "pooling": args.pooling, "hidden_size": hidden,
        "n_sequences": len(sequences), "minutes": round((time.time() - start_time) / 60, 2),
    }
    (out_dir / "config.json").write_text(json.dumps(config, indent=2), encoding="utf-8")
    print(f"[INFO] Saved {len(sequences)} embeddings to {out_dir} in {config['minutes']} min")


if __name__ == "__main__":
    main()
