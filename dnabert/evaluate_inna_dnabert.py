#!/usr/bin/env python3
"""Evaluate a trained INNA-DNABERT checkpoint on any gene-level dataset.

Use cases:
  * re-run interpretation (attention, network, LOGO, ISM) on dev/test
  * external validation: preprocess the external cohort with
      prepare_inna_gene_dataset.py --split_mode none   (same panel/chunk settings)
    embed it with the SAME encoder, then run this script with --split all

Example (external cohort):
  python evaluate_inna_dnabert.py \
    --checkpoint inna_output/full_seed42/best_model.pt \
    --data_dir ../dnabert_preprocess/output_gene_external \
    --emb_dir ../dnabert_preprocess/output_gene_external/emb_dnabert6 \
    --split all --output_dir inna_output/external_eval
"""

from __future__ import annotations

import argparse
from pathlib import Path

from inna_dnabert_core import (
    TensorBank,
    load_checkpoint,
    load_gene_level_data,
    resolve_device,
    resolve_split_indices,
    run_full_evaluation,
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Evaluate an INNA-DNABERT checkpoint.")
    parser.add_argument("--checkpoint", required=True)
    parser.add_argument("--data_dir", required=True)
    parser.add_argument("--emb_dir", required=True)
    parser.add_argument("--output_dir", required=True)
    parser.add_argument("--split", choices=["train", "dev", "test", "all"], default="test")
    parser.add_argument("--no_interpret", action="store_true")
    parser.add_argument("--device", default="auto")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    device = resolve_device(args.device)
    data = load_gene_level_data(args.data_dir, args.emb_dir)
    model = load_checkpoint(Path(args.checkpoint), data, device)
    bank = TensorBank(data, device)
    if args.split == "all":
        sample_idx = resolve_split_indices(data, "all")["test"]
    else:
        sample_idx = resolve_split_indices(data, "random")[args.split]
    run_full_evaluation(model, bank, data, sample_idx, Path(args.output_dir), args.split,
                        interpret=not args.no_interpret)
    print(f"[INFO] Outputs saved to: {args.output_dir}")


if __name__ == "__main__":
    main()
