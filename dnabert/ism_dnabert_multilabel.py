#!/usr/bin/env python3
"""In-silico mutagenesis (ISM) interpretation for the DNABERT resistance model.

For every unique variant in a split, the model scores two windows that differ
by exactly one base: the ALT window (as trained on) and the same window with
the reference base restored. The per-drug probability difference

    delta = P(resistant | ALT window) - P(resistant | REF window)

is the causal contribution of that single mutation to the model's prediction,
labeled biologically (gene|pos ref>alt) — the DNABERT counterpart of the
XGBoost SHAP summary, and far more informative than k-mer beeswarms.

Inputs come from the PREPROCESSING output (all_dnabert_windows.tsv +
sample_split.csv), because the split TSVs no longer carry variant coordinates.

Outputs (in --output_dir, default: dnabert_ism_output):
  - ism_variant_effects.csv        every unique variant x per-drug deltas
  - ism_summary_all_drugs.png      2x2 grid, top variants per drug (signed bars)
  - ism_<DRUG>_bar.png             per-drug top-variant chart
  - config_used.json

Usage (on the training server):
  python ism_dnabert_multilabel.py \
    --windows_tsv ../dnabert_preprocess/output/all_dnabert_windows.tsv \
    --sample_split_csv ../dnabert_preprocess/output/sample_split.csv \
    --model_dir dnabert_multilabel_output/best_model \
    --output_dir dnabert_ism_output \
    --max_seq_length 512 --batch_size 32 --device auto

Re-plot without torch (e.g. on a laptop) from the cached effects:
  python ism_dnabert_multilabel.py \
    --output_dir dnabert_ism_output \
    --cached_effects_csv dnabert_ism_output/ism_variant_effects.csv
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
LABEL_COLUMNS = [f"label_{drug}" for drug in DRUGS]

# Same candidate list as preprocessing; used only to pick the display gene.
CANDIDATE_GENES = {
    "katG", "inhA", "fabG1", "ahpC", "ndh", "kasA", "furA",
    "rpoB", "rpoA", "rpoC",
    "embA", "embB", "embC", "embR", "ubiA",
    "pncA", "rpsA", "panD", "clpC1",
}
GENE_COMPONENT_SPLIT_PATTERN = re.compile(r"[,;&/\-]")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="DNABERT in-silico mutagenesis (variant-level attribution).")
    parser.add_argument("--windows_tsv", default="../dnabert_preprocess/output/all_dnabert_windows.tsv")
    parser.add_argument("--sample_split_csv", default="../dnabert_preprocess/output/sample_split.csv")
    parser.add_argument("--split", default="test", choices=["train", "dev", "test", "all"])
    parser.add_argument("--model_dir", default="dnabert_multilabel_output/best_model")
    parser.add_argument("--output_dir", default="dnabert_ism_output")
    parser.add_argument("--max_seq_length", type=int, default=512)
    parser.add_argument("--batch_size", type=int, default=32)
    parser.add_argument("--device", default="auto")
    parser.add_argument("--window_size", type=int, default=250, help="Must match the preprocessing --window_size.")
    parser.add_argument("--top_n", type=int, default=15, help="Variants shown per drug in the plots.")
    parser.add_argument("--max_variants", type=int, default=None, help="Optional cap for quick tests.")
    parser.add_argument(
        "--cached_effects_csv",
        default=None,
        help="Re-plot from a previous ism_variant_effects.csv without running inference (no torch needed).",
    )
    return parser.parse_args()


def display_gene(gene_field: str) -> str:
    parts = [part.strip() for part in GENE_COMPONENT_SPLIT_PATTERN.split(str(gene_field)) if part.strip()]
    for part in parts:
        if part in CANDIDATE_GENES:
            return part
    return parts[0] if parts else "?"


def dekmerize(kmer_sequence: str) -> tuple[str, int]:
    kmers = str(kmer_sequence).split()
    k = len(kmers[0])
    return kmers[0] + "".join(km[-1] for km in kmers[1:]), k


def kmerize(sequence: str, k: int) -> str:
    return " ".join(sequence[i : i + k] for i in range(len(sequence) - k + 1))


def build_variant_table(args) -> pd.DataFrame:
    windows = pd.read_csv(
        args.windows_tsv,
        sep="\t",
        usecols=["sample_id", "variant_id", "pos", "ref", "alt", "gene", "sequence"],
        dtype={"sample_id": str, "variant_id": str, "ref": str, "alt": str, "gene": str},
    )
    if args.split != "all":
        split_map = pd.read_csv(args.sample_split_csv, dtype=str)
        keep_ids = set(split_map.loc[split_map["split"] == args.split, "sample_id"])
        windows = windows[windows["sample_id"].isin(keep_ids)]
        if windows.empty:
            raise SystemExit(f"No windows for split '{args.split}' — check sample_split.csv.")

    carriers = windows.groupby("variant_id")["sample_id"].nunique().rename("n_samples_carrying")
    variants = windows.drop_duplicates("variant_id").set_index("variant_id")
    variants = variants.join(carriers)

    rows = []
    skipped_mismatch = 0
    for variant_id, row in variants.iterrows():
        alt_raw, k = dekmerize(row["sequence"])
        pos = int(row["pos"])
        offset = (pos - 1) - max(0, pos - 1 - args.window_size)
        if offset >= len(alt_raw) or alt_raw[offset].upper() != str(row["alt"]).upper():
            skipped_mismatch += 1
            continue
        ref_raw = alt_raw[:offset] + str(row["ref"]).upper() + alt_raw[offset + 1 :]
        rows.append(
            {
                "variant_id": variant_id,
                "gene": display_gene(row["gene"]),
                "n_samples_carrying": int(row["n_samples_carrying"]),
                "alt_kmers": row["sequence"],
                "ref_kmers": kmerize(ref_raw, k),
            }
        )
    if skipped_mismatch:
        print(f"[WARN] {skipped_mismatch} variants skipped (ALT base not at the expected window offset).")

    table = pd.DataFrame(rows)
    if args.max_variants is not None:
        table = table.sort_values("n_samples_carrying", ascending=False).head(args.max_variants)
    return table.reset_index(drop=True)


def run_model(sequences: list[str], args) -> np.ndarray:
    from torch.utils.data import DataLoader

    from evaluate_dnabert_multilabel import (
        DNABertMultiLabelDataset,
        load_model_and_tokenizer,
        resolve_device,
        run_inference,
    )

    device = resolve_device(args.device)
    print(f"[INFO] Using device: {device}")
    model, tokenizer = load_model_and_tokenizer(args.model_dir, device)

    frame = pd.DataFrame({"sequence": sequences})
    for column in LABEL_COLUMNS:
        frame[column] = np.float32(0.0)
    dataset = DNABertMultiLabelDataset(frame, tokenizer, args.max_seq_length)
    dataloader = DataLoader(dataset, batch_size=args.batch_size, shuffle=False)
    probabilities, _ = run_inference(model, dataloader, device)
    return probabilities


def label_for_plot(row: pd.Series) -> str:
    variant = str(row["variant_id"])
    # variant_id looks like "Chromosome:761155:C>T" -> keep "761155:C>T"
    parts = variant.split(":", 1)
    short = parts[1] if len(parts) == 2 else variant
    return f"{row['gene']}|{short}"


def plot_drug_bars(ax, effects: pd.DataFrame, drug: str, top_n: int) -> None:
    ordered = effects.reindex(effects[f"delta_{drug}"].abs().sort_values(ascending=False).index)
    top = ordered.head(top_n).iloc[::-1]
    labels = [label_for_plot(row) for _, row in top.iterrows()]
    values = top[f"delta_{drug}"].to_numpy()
    colors = ["#d62728" if value > 0 else "#1f77b4" for value in values]

    ax.barh(labels, values, color=colors)
    ax.axvline(0, color="black", linewidth=1)
    ax.set_title(f"{drug} ISM top variants")
    ax.set_xlabel("delta P(resistant): ALT - REF window")
    ax.tick_params(axis="y", labelsize=8)
    ax.grid(axis="x", alpha=0.25)


def plot_drug_beeswarm(ax, effects: pd.DataFrame, drug: str, top_n: int, rng: np.random.Generator):
    """SHAP-style beeswarm: one row per variant, one dot per carrier sample.

    x = delta P(resistant) of the variant, vertical spread = carrier count,
    color = P(resistant | ALT window) so red dots mark windows the model calls
    resistant. Mirrors the XGBoost SHAP summary layout.
    """
    ordered = effects.reindex(effects[f"delta_{drug}"].abs().sort_values(ascending=False).index)
    top = ordered.head(top_n).iloc[::-1]

    scatter = None
    for y_pos, (_, row) in enumerate(top.iterrows()):
        count = max(1, int(row["n_samples_carrying"]))
        x_values = np.full(count, row[f"delta_{drug}"], dtype=float)
        jitter = rng.normal(0, 0.09, size=count).clip(-0.38, 0.38)
        colors = np.full(count, row[f"prob_alt_{drug}"], dtype=float)
        scatter = ax.scatter(
            x_values,
            np.full(count, y_pos) + jitter,
            c=colors,
            cmap="coolwarm",
            vmin=0.0,
            vmax=1.0,
            s=14,
            alpha=0.8,
            edgecolors="none",
        )

    ax.axvline(0, color="gray", linewidth=1)
    ax.set_yticks(range(len(top)))
    ax.set_yticklabels([label_for_plot(row) for _, row in top.iterrows()], fontsize=8)
    ax.set_xlabel("ISM value: delta P(resistant), ALT - REF window")
    ax.set_title(f"{drug} ISM Summary")
    ax.grid(axis="x", alpha=0.2)
    ax.grid(axis="y", alpha=0.12)
    return scatter


def _attach_beeswarm_colorbar(fig, scatter, ax_or_axes) -> None:
    colorbar = fig.colorbar(scatter, ax=ax_or_axes, fraction=0.03, pad=0.03)
    colorbar.set_label("P(resistant | ALT window)")
    colorbar.ax.text(1.9, 1.0, "High (red)", transform=colorbar.ax.transAxes, va="center", fontsize=9)
    colorbar.ax.text(1.9, 0.0, "Low (blue)", transform=colorbar.ax.transAxes, va="center", fontsize=9)


def make_beeswarm_plots(effects: pd.DataFrame, output_dir: Path, top_n: int) -> None:
    rng = np.random.default_rng(42)

    for drug in DRUGS:
        fig, ax = plt.subplots(figsize=(9.5, max(4.5, 0.42 * top_n + 1.6)))
        scatter = plot_drug_beeswarm(ax, effects, drug, top_n, rng)
        if scatter is not None:
            _attach_beeswarm_colorbar(fig, scatter, ax)
        fig.tight_layout()
        fig.savefig(output_dir / f"ism_{drug}_beeswarm.png", dpi=200)
        plt.close(fig)

    fig, axes = plt.subplots(2, 2, figsize=(17, 13))
    fig.suptitle("ISM Beeswarm Summary per Drug - DNABERT", fontsize=17)
    scatter_for_colorbar = None
    for ax, drug in zip(axes.ravel(), DRUGS):
        scatter = plot_drug_beeswarm(ax, effects, drug, top_n, rng)
        scatter_for_colorbar = scatter or scatter_for_colorbar
    if scatter_for_colorbar is not None:
        _attach_beeswarm_colorbar(fig, scatter_for_colorbar, axes.ravel().tolist())
    fig.text(
        0.5,
        0.015,
        "Catatan: satu titik = satu sampel pembawa varian; x = delta P(resisten) window ALT vs REF; "
        "warna = P(resisten) window ALT (merah = diprediksi resisten).",
        ha="center",
        fontsize=10,
    )
    fig.tight_layout(rect=(0, 0.03, 0.94, 0.96))
    fig.savefig(output_dir / "ism_beeswarm_all_drugs.png", dpi=200)
    plt.close(fig)


def make_plots(effects: pd.DataFrame, output_dir: Path, top_n: int) -> None:
    for drug in DRUGS:
        fig, ax = plt.subplots(figsize=(9, max(4.5, 0.4 * top_n + 1.5)))
        plot_drug_bars(ax, effects, drug, top_n)
        fig.tight_layout()
        fig.savefig(output_dir / f"ism_{drug}_bar.png", dpi=200)
        plt.close(fig)

    fig, axes = plt.subplots(2, 2, figsize=(16, 12))
    fig.suptitle("In-Silico Mutagenesis Summary per Drug - DNABERT", fontsize=17)
    for ax, drug in zip(axes.ravel(), DRUGS):
        plot_drug_bars(ax, effects, drug, top_n)
    fig.text(
        0.5,
        0.015,
        "Catatan: delta = P(resisten) window ALT dikurangi P(resisten) window REF (satu basa dikembalikan); "
        "merah = mutasi menaikkan prediksi resistensi, biru = menurunkan.",
        ha="center",
        fontsize=10,
    )
    fig.tight_layout(rect=(0, 0.035, 1, 0.965))
    fig.savefig(output_dir / "ism_summary_all_drugs.png", dpi=200)
    plt.close(fig)


def main() -> None:
    args = parse_args()
    output_dir = Path(args.output_dir).expanduser()
    output_dir.mkdir(parents=True, exist_ok=True)

    if args.cached_effects_csv:
        print(f"[INFO] Re-plotting from cached effects: {args.cached_effects_csv}")
        effects = pd.read_csv(args.cached_effects_csv, dtype={"variant_id": str, "gene": str})
    else:
        variants = build_variant_table(args)
        print(f"[INFO] Unique variants to score: {len(variants)} (split={args.split})")

        sequences = variants["alt_kmers"].tolist() + variants["ref_kmers"].tolist()
        probabilities = run_model(sequences, args)
        alt_probs = probabilities[: len(variants)]
        ref_probs = probabilities[len(variants) :]

        effects = variants[["variant_id", "gene", "n_samples_carrying"]].copy()
        for index, drug in enumerate(DRUGS):
            effects[f"prob_ref_{drug}"] = ref_probs[:, index]
            effects[f"prob_alt_{drug}"] = alt_probs[:, index]
            effects[f"delta_{drug}"] = alt_probs[:, index] - ref_probs[:, index]
        effects.to_csv(output_dir / "ism_variant_effects.csv", index=False)
        print(f"[INFO] Variant effects cached to: {output_dir / 'ism_variant_effects.csv'}")

    make_plots(effects, output_dir, args.top_n)
    make_beeswarm_plots(effects, output_dir, args.top_n)

    with open(output_dir / "config_used.json", "w", encoding="utf-8") as handle:
        json.dump(
            {
                "windows_tsv": str(args.windows_tsv),
                "sample_split_csv": str(args.sample_split_csv),
                "split": args.split,
                "model_dir": str(args.model_dir),
                "window_size": args.window_size,
                "n_variants": int(len(effects)),
                "top_n": args.top_n,
                "definition": "delta_<drug> = P(resistant|ALT window) - P(resistant|REF window)",
            },
            handle,
            indent=2,
        )

    print("[INFO] Top variant per drug (by |delta|):")
    for drug in DRUGS:
        best = effects.reindex(effects[f"delta_{drug}"].abs().sort_values(ascending=False).index).iloc[0]
        print(f"  - {drug}: {label_for_plot(best)}  delta={best[f'delta_{drug}']:+.4f}")
    print(f"[INFO] ISM outputs saved to: {output_dir}")


if __name__ == "__main__":
    main()
