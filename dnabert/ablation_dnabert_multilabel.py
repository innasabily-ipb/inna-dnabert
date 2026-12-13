#!/usr/bin/env python3
"""Ablation tests for the DNABERT multi-label resistance model.

Runs window-level inference ONCE on a split, then derives every ablation from
the cached probabilities (no retraining, no repeated inference):

1. Leave-One-Gene-Out (LOGO): for each candidate resistance gene, drop all
   windows that overlap it, re-aggregate per sample (max-pooling), and measure
   the per-drug AUROC/AUPRC drop versus baseline. A large drop for the
   expected gene-drug pair (rpoB->RIF, katG->INH, embB->EMB, pncA->PZA) is
   biological validation of what the model learned.
2. Aggregation ablation: max-pooling vs mean-pooling vs top-3 mean.

Outputs (in --output_dir, default: dnabert_ablation_output):
  - ablation_logo_summary.csv          per-gene x per-drug metrics + deltas
  - ablation_logo_heatmap.png          delta-AUROC heatmap (gene x drug)
  - ablation_logo_<DRUG>_bar.png       per-drug delta-AUROC bar chart
  - ablation_aggregation_summary.csv   pooling-method metrics
  - ablation_aggregation_bar.png       pooling-method AUROC comparison
  - window_predictions.csv             cached window-level probabilities
  - config_used.json

Usage (on the training server):
  python ablation_dnabert_multilabel.py \
    --data_dir output \
    --model_dir dnabert_multilabel_output/best_model \
    --output_dir dnabert_ablation_output \
    --max_seq_length 512 \
    --batch_size 32 \
    --device auto
"""

from __future__ import annotations

import argparse
import json
import re
from pathlib import Path

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

DRUGS = ["INH", "RIF", "EMB", "PZA"]

# Candidate genes and the drug each is primarily associated with. Keep in sync
# with DEFAULT_RESISTANCE_GENES in prepare_dnabert_multilabel_dataset.py.
GENE_TO_DRUG = {
    "katG": "INH", "inhA": "INH", "fabG1": "INH", "ahpC": "INH",
    "ndh": "INH", "kasA": "INH", "furA": "INH",
    "rpoB": "RIF", "rpoA": "RIF", "rpoC": "RIF",
    "embA": "EMB", "embB": "EMB", "embC": "EMB", "embR": "EMB", "ubiA": "EMB",
    "pncA": "PZA", "rpsA": "PZA", "panD": "PZA", "clpC1": "PZA",
}
GENE_COMPONENT_SPLIT_PATTERN = re.compile(r"[,;&/\-]")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="DNABERT multi-label ablation tests.")
    parser.add_argument("--data_dir", default="output")
    parser.add_argument("--model_dir", default="dnabert_multilabel_output/best_model")
    parser.add_argument("--output_dir", default="dnabert_ablation_output")
    parser.add_argument("--split", default="test", choices=["train", "dev", "test"])
    parser.add_argument("--max_seq_length", type=int, default=512)
    parser.add_argument("--batch_size", type=int, default=32)
    parser.add_argument("--device", default="auto")
    parser.add_argument("--top_k", type=int, default=3, help="k for the top-k mean aggregation ablation.")
    parser.add_argument(
        "--window_predictions_csv",
        default=None,
        help="Reuse cached window predictions from a previous run instead of re-running inference.",
    )
    return parser.parse_args()


def compute_metrics_per_drug(y_true: np.ndarray, probabilities: np.ndarray, threshold: float) -> pd.DataFrame:
    """Torch-free clone of evaluate_dnabert_multilabel.compute_metrics_per_drug."""
    from sklearn.metrics import average_precision_score, roc_auc_score

    rows = []
    for index, drug in enumerate(DRUGS):
        true_values = y_true[:, index].astype(int)
        prob_values = probabilities[:, index]
        if np.unique(true_values).size < 2:
            auroc = np.nan
            auprc = np.nan
        else:
            auroc = roc_auc_score(true_values, prob_values)
            auprc = average_precision_score(true_values, prob_values)
        rows.append({"drug": drug, "AUROC": auroc, "AUPRC": auprc})
    return pd.DataFrame(rows)


def window_matches_gene(gene_field: str, gene: str) -> bool:
    target = gene.lower()
    return any(part.strip().lower() == target for part in GENE_COMPONENT_SPLIT_PATTERN.split(str(gene_field)))


def aggregate(frame: pd.DataFrame, method: str = "max", top_k: int = 3):
    """Aggregate window probabilities to sample level; returns (ids, probs, true)."""
    prob_cols = [f"prob_{d}" for d in DRUGS]
    true_cols = [f"true_{d}" for d in DRUGS]
    grouped = frame.groupby("sample_id", sort=True)
    if method == "max":
        probs = grouped[prob_cols].max()
    elif method == "mean":
        probs = grouped[prob_cols].mean()
    elif method == "topk_mean":
        probs = grouped[prob_cols].agg(lambda s: s.nlargest(min(top_k, len(s))).mean())
    else:
        raise ValueError(f"Unknown aggregation method: {method}")
    true = grouped[true_cols].first()
    return probs.index.to_numpy(), probs.to_numpy(), true.to_numpy()


def metrics_row(prefix: dict, y_true: np.ndarray, probs: np.ndarray) -> dict:
    metrics = compute_metrics_per_drug(y_true, probs, threshold=0.5)
    row = dict(prefix)
    for _, m in metrics.iterrows():
        row[f"AUROC_{m['drug']}"] = m["AUROC"]
        row[f"AUPRC_{m['drug']}"] = m["AUPRC"]
    return row


def ablate_gene(window_df: pd.DataFrame, all_sample_ids: np.ndarray, gene: str, top_k: int):
    """Drop windows of one gene, re-aggregate. Samples with no windows left get prob 0."""
    mask = window_df["gene"].map(lambda g: window_matches_gene(g, gene))
    kept = window_df.loc[~mask]
    n_removed = int(mask.sum())

    ids, probs, true = aggregate(kept, "max", top_k)
    # Re-index onto the full sample list; samples that lost every window are
    # scored 0 (= "no resistance variant observed"), keeping n constant.
    prob_frame = pd.DataFrame(probs, index=ids).reindex(all_sample_ids).fillna(0.0)
    full_true = (
        window_df.groupby("sample_id", sort=True)[[f"true_{d}" for d in DRUGS]].first().reindex(all_sample_ids)
    )
    n_emptied = int(prob_frame.index.difference(pd.Index(ids)).size)
    return prob_frame.to_numpy(), full_true.to_numpy(), n_removed, n_emptied


def save_heatmap(delta: pd.DataFrame, out_png: Path) -> None:
    fig, ax = plt.subplots(figsize=(7.5, max(4.0, 0.45 * len(delta) + 1.8)))
    values = delta.to_numpy(dtype=float)
    limit = max(0.05, np.nanmax(np.abs(values)))
    im = ax.imshow(values, cmap="RdBu_r", vmin=-limit, vmax=limit, aspect="auto")

    ax.set_xticks(range(len(delta.columns)), delta.columns)
    ax.set_yticks(range(len(delta.index)), delta.index)
    for i in range(values.shape[0]):
        for j in range(values.shape[1]):
            if not np.isnan(values[i, j]):
                ax.text(j, i, f"{values[i, j]:+.3f}", ha="center", va="center", fontsize=8)

    colorbar = fig.colorbar(im, ax=ax, fraction=0.04, pad=0.03)
    colorbar.set_label("Delta AUROC (ablated - baseline)")
    ax.set_title("Leave-One-Gene-Out: AUROC change per drug")
    ax.set_xlabel("Drug")
    ax.set_ylabel("Ablated gene")
    fig.tight_layout()
    fig.savefig(out_png, dpi=200)
    plt.close(fig)


def save_drug_bar(delta: pd.DataFrame, drug: str, out_png: Path) -> None:
    series = delta[drug].dropna().sort_values()
    colors = ["#d62728" if GENE_TO_DRUG.get(g) == drug else "#7f7f7f" for g in series.index]
    fig, ax = plt.subplots(figsize=(8.5, max(3.5, 0.4 * len(series) + 1.5)))
    ax.barh(series.index, series.to_numpy(), color=colors)
    ax.axvline(0, color="black", linewidth=1)
    ax.set_xlabel("Delta AUROC (ablated - baseline)")
    ax.set_title(f"LOGO ablation impact on {drug} (red = gene associated with {drug})")
    ax.grid(axis="x", alpha=0.25)
    fig.tight_layout()
    fig.savefig(out_png, dpi=200)
    plt.close(fig)


def save_aggregation_bar(agg_df: pd.DataFrame, out_png: Path) -> None:
    x = np.arange(len(DRUGS))
    width = 0.8 / len(agg_df)
    fig, ax = plt.subplots(figsize=(9, 5))
    for offset_idx, (_, row) in enumerate(agg_df.iterrows()):
        offset = (offset_idx - (len(agg_df) - 1) / 2) * width
        values = [row[f"AUROC_{d}"] for d in DRUGS]
        bars = ax.bar(x + offset, values, width=width, label=row["method"])
        for bar, value in zip(bars, values):
            if not pd.isna(value):
                ax.text(bar.get_x() + bar.get_width() / 2, value, f"{value:.3f}", ha="center", va="bottom", fontsize=8)
    ax.set_xticks(x, DRUGS)
    ax.set_ylim(0.0, 1.05)
    ax.set_ylabel("Sample-level AUROC")
    ax.set_title("Aggregation ablation: pooling method vs AUROC per drug")
    ax.legend()
    ax.grid(axis="y", alpha=0.25)
    fig.tight_layout()
    fig.savefig(out_png, dpi=200)
    plt.close(fig)


def main() -> None:
    args = parse_args()
    output_dir = Path(args.output_dir).expanduser()
    output_dir.mkdir(parents=True, exist_ok=True)

    if args.window_predictions_csv:
        print(f"[INFO] Reusing cached window predictions: {args.window_predictions_csv}")
        window_df = pd.read_csv(args.window_predictions_csv, dtype={"sample_id": str})
    else:
        from torch.utils.data import DataLoader

        from evaluate_dnabert_multilabel import (
            DNABertMultiLabelDataset,
            load_model_and_tokenizer,
            load_split,
            resolve_device,
            run_inference,
        )

        dataframe = load_split(args.data_dir, args.split)
        if "sample_id" not in dataframe.columns or "gene" not in dataframe.columns:
            raise SystemExit(
                f"{args.split}.tsv must contain sample_id and gene columns "
                "(re-run the preprocessing script to regenerate splits)."
            )

        device = resolve_device(args.device)
        print(f"[INFO] Using device: {device}")
        model, tokenizer = load_model_and_tokenizer(args.model_dir, device)
        dataset = DNABertMultiLabelDataset(dataframe, tokenizer, args.max_seq_length)
        dataloader = DataLoader(dataset, batch_size=args.batch_size, shuffle=False)
        print(f"[INFO] Running window-level inference on {len(dataframe)} windows ({args.split} split)...")
        probabilities, true_labels = run_inference(model, dataloader, device)

        window_df = pd.DataFrame(
            {
                "sample_id": dataframe["sample_id"].astype(str).to_numpy(),
                "gene": dataframe["gene"].astype(str).to_numpy(),
            }
        )
        for index, drug in enumerate(DRUGS):
            window_df[f"prob_{drug}"] = probabilities[:, index]
            window_df[f"true_{drug}"] = true_labels[:, index]
        window_df.to_csv(output_dir / "window_predictions.csv", index=False)
        print(f"[INFO] Window predictions cached to: {output_dir / 'window_predictions.csv'}")

    all_sample_ids, baseline_probs, baseline_true = aggregate(window_df, "max", args.top_k)
    print(f"[INFO] {len(all_sample_ids)} samples, {len(window_df)} windows.")

    # ---------------- Leave-One-Gene-Out ----------------
    baseline_row = metrics_row(
        {"ablated_gene": "NONE (baseline)", "associated_drug": "", "n_windows_removed": 0, "n_samples_emptied": 0},
        baseline_true,
        baseline_probs,
    )
    logo_rows = [baseline_row]

    genes_present = [
        gene for gene in GENE_TO_DRUG
        if window_df["gene"].map(lambda g: window_matches_gene(g, gene)).any()
    ]
    skipped_genes = sorted(set(GENE_TO_DRUG) - set(genes_present))
    if skipped_genes:
        print(f"[INFO] Genes with no windows in this split (skipped): {', '.join(skipped_genes)}")

    for gene in genes_present:
        probs, true, n_removed, n_emptied = ablate_gene(window_df, all_sample_ids, gene, args.top_k)
        row = metrics_row(
            {
                "ablated_gene": gene,
                "associated_drug": GENE_TO_DRUG[gene],
                "n_windows_removed": n_removed,
                "n_samples_emptied": n_emptied,
            },
            true,
            probs,
        )
        logo_rows.append(row)
        print(f"[INFO] LOGO {gene:8s} removed {n_removed:5d} windows")

    logo_df = pd.DataFrame(logo_rows)
    for drug in DRUGS:
        logo_df[f"delta_AUROC_{drug}"] = logo_df[f"AUROC_{drug}"] - baseline_row[f"AUROC_{drug}"]
        logo_df[f"delta_AUPRC_{drug}"] = logo_df[f"AUPRC_{drug}"] - baseline_row[f"AUPRC_{drug}"]
    logo_df.to_csv(output_dir / "ablation_logo_summary.csv", index=False)

    delta = logo_df.loc[logo_df["ablated_gene"] != "NONE (baseline)"].set_index("ablated_gene")[
        [f"delta_AUROC_{d}" for d in DRUGS]
    ]
    delta.columns = DRUGS
    save_heatmap(delta, output_dir / "ablation_logo_heatmap.png")
    for drug in DRUGS:
        save_drug_bar(delta, drug, output_dir / f"ablation_logo_{drug}_bar.png")

    # ---------------- Aggregation ablation ----------------
    agg_rows = []
    for method, label in [("max", "max-pooling"), ("mean", "mean-pooling"), ("topk_mean", f"top-{args.top_k} mean")]:
        _, probs, true = aggregate(window_df, method, args.top_k)
        agg_rows.append(metrics_row({"method": label}, true, probs))
    agg_df = pd.DataFrame(agg_rows)
    agg_df.to_csv(output_dir / "ablation_aggregation_summary.csv", index=False)
    save_aggregation_bar(agg_df, output_dir / "ablation_aggregation_bar.png")

    with open(output_dir / "config_used.json", "w", encoding="utf-8") as handle:
        json.dump(
            {
                "data_dir": str(args.data_dir),
                "model_dir": str(args.model_dir),
                "split": args.split,
                "max_seq_length": args.max_seq_length,
                "n_samples": int(len(all_sample_ids)),
                "n_windows": int(len(window_df)),
                "genes_ablated": genes_present,
                "genes_skipped_no_windows": skipped_genes,
                "empty_sample_policy": "samples that lose all windows are scored probability 0.0",
                "aggregation_methods": ["max", "mean", f"top-{args.top_k} mean"],
            },
            handle,
            indent=2,
        )

    print("[INFO] LOGO summary (delta AUROC per associated drug):")
    for _, row in logo_df.iterrows():
        if row["ablated_gene"] == "NONE (baseline)":
            continue
        drug = row["associated_drug"]
        print(f"  - {row['ablated_gene']:8s} -> {drug}: {row[f'delta_AUROC_{drug}']:+.4f}")
    print(f"[INFO] Ablation outputs saved to: {output_dir}")


if __name__ == "__main__":
    main()
