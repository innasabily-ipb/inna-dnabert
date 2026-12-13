#!/usr/bin/env python3
"""
Build the gene-level INNA-DNABERT dataset from per-sample snpEff TSV files.

Difference with prepare_dnabert_multilabel_dataset.py (window-per-SNP):

* Every sample is represented by the SAME fixed set of loci: the candidate
  resistance genes (+ promoter). Genes without a variant are kept as the
  reference sequence, genes with variants carry the ALT alleles. The model can
  therefore no longer learn "a window exists at locus X" and has to read the
  sequence itself (answers the ISM finding that the window model ignored the
  mutated base).
* SNPs, MNPs, insertions and deletions are applied to the locus sequence
  (indel representation). Use --variant_types snp_only for the no-indel
  ablation dataset.
* Each locus is tiled into fixed reference-coordinate chunks (default 500 bp,
  stride 450 bp) so every chunk fits DNABERT-6 (<= 515 bp = 510 6-mer tokens).
* Lineage is normalised (L1/L2/L3/L4/animal/other/unknown) for
  leave-one-lineage-out validation and lineage-stratified metrics.

Outputs (in --output_dir):
  gene_panel.tsv          gene, drug, coordinates, strand, locus region, n_chunks
  reference_chunks.tsv    chunk_id, gene, chunk_index, ref_start, ref_end, sequence
  sample_chunks.tsv       mutated chunks only (sample_id, chunk_id, variants, sequence)
  variants_panel.tsv      every applied variant (type, gene, chunk, HGVS)
  samples.tsv             sample_id, lineage, split, labels, panel variant counts
  skipped_variants.csv    variants that could not be applied, with reason
  preprocessing_summary.txt, config_used.json
"""

from __future__ import annotations

import argparse
import json
import re
import sys
from collections import Counter, defaultdict
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np
import pandas as pd

LABEL_COLUMNS = ["label_INH", "label_RIF", "label_EMB", "label_PZA"]

# H37Rv (NC_000962.3) coordinates, 1-based inclusive, verified against the
# reference FASTA (valid start/stop codon, CDS length divisible by 3).
# (gene, locus_tag, start, end, strand, primary drug)
GENE_PANEL: List[Tuple[str, str, int, int, str, str]] = [
    ("katG", "Rv1908c", 2153889, 2156111, "-", "INH"),
    ("inhA", "Rv1484", 1674202, 1675011, "+", "INH"),
    ("fabG1", "Rv1483", 1673440, 1674183, "+", "INH"),
    ("ahpC", "Rv2428", 2726193, 2726780, "+", "INH"),
    ("ndh", "Rv1854c", 2101651, 2103042, "-", "INH"),
    ("kasA", "Rv2245", 2518115, 2519365, "+", "INH"),
    ("furA", "Rv1909c", 2156149, 2156601, "-", "INH"),
    ("rpoB", "Rv0667", 759807, 763325, "+", "RIF"),
    ("rpoA", "Rv3457c", 3877464, 3878507, "-", "RIF"),
    ("rpoC", "Rv0668", 763370, 767320, "+", "RIF"),
    ("embA", "Rv3794", 4243233, 4246517, "+", "EMB"),
    ("embB", "Rv3795", 4246514, 4249810, "+", "EMB"),
    ("embC", "Rv3793", 4239863, 4243147, "+", "EMB"),
    ("embR", "Rv1267c", 1416181, 1417347, "-", "EMB"),
    ("ubiA", "Rv3806c", 4268925, 4269833, "-", "EMB"),
    ("pncA", "Rv2043c", 2288681, 2289241, "-", "PZA"),
    ("rpsA", "Rv1630", 1833542, 1834987, "+", "PZA"),
    ("panD", "Rv3601c", 4043862, 4044281, "-", "PZA"),
    ("clpC1", "Rv3596c", 4038158, 4040704, "-", "PZA"),
]
VALID_BASES = set("ACGTN")
DNABERT_MAX_BP = 515  # 510 6-mer tokens + [CLS] + [SEP] = 512


# --------------------------------------------------------------------------
# arguments
# --------------------------------------------------------------------------
def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Build gene-level INNA-DNABERT dataset from snpEff TSV files.")
    parser.add_argument("--snpeff_dir", required=True, type=Path)
    parser.add_argument("--reference_fasta", required=True, type=Path)
    parser.add_argument("--labels_csv", required=True, type=Path,
                        help="CSV with sample_id, label_INH, label_RIF, label_EMB, label_PZA (and optional lineage).")
    parser.add_argument("--output_dir", required=True, type=Path)
    parser.add_argument("--promoter_bp", type=int, default=100, help="Upstream bases added to each gene locus.")
    parser.add_argument("--chunk_bp", type=int, default=500, help="Chunk length on reference coordinates.")
    parser.add_argument("--chunk_stride", type=int, default=450, help="Chunk start step (overlap = chunk_bp - stride).")
    parser.add_argument("--variant_types", choices=["all", "snp_only"], default="all",
                        help="all = SNP+MNP+indel (default). snp_only = single-base SNPs only (no-indel ablation).")
    parser.add_argument("--genes", default=None,
                        help="Optional comma-separated subset of panel genes (default: all 19).")
    parser.add_argument("--split_mode", choices=["random", "none"], default="random",
                        help="random = stratified train/dev/test. none = every sample is 'test' (external dataset).")
    parser.add_argument("--sample_split_csv", type=Path, default=None,
                        help="Reuse an existing sample_id,split file (recommended: the window pipeline split, "
                             "so INNA-DNABERT and the window baseline share the same test samples).")
    parser.add_argument("--train_ratio", type=float, default=0.70)
    parser.add_argument("--dev_ratio", type=float, default=0.15)
    parser.add_argument("--test_ratio", type=float, default=0.15)
    parser.add_argument("--random_state", type=int, default=42)
    return parser.parse_args()


# --------------------------------------------------------------------------
# helpers
# --------------------------------------------------------------------------
def load_reference(path: Path) -> str:
    chunks = []
    with open(path, encoding="utf-8") as handle:
        header_seen = False
        for line in handle:
            if line.startswith(">"):
                if header_seen:
                    break  # single-chromosome reference; ignore extra records
                header_seen = True
                continue
            chunks.append(line.strip())
    sequence = "".join(chunks).upper()
    if not sequence:
        raise ValueError(f"No sequence found in {path}")
    return sequence


def normalize_lineage(value: object) -> str:
    text = str(value).strip()
    if text == "" or text.lower() in {"nan", "none", "na"}:
        return "unknown"
    lowered = text.lower()
    if lowered.startswith(("m. bovis", "m. orygis", "m. caprae", "bcg", "m.bovis")):
        return "animal"
    match = re.match(r"^(?:lineage\s*|l)?(\d+)", lowered)
    if match:
        number = int(match.group(1))
        return f"L{number}" if number in (1, 2, 3, 4) else "other"
    return "other"


def sample_id_from_tsv(path: Path) -> str:
    name = path.name
    for suffix in (".renamed.ann.tsv", ".renamed.tsv", ".ann.tsv", ".tsv"):
        if name.endswith(suffix):
            return name[: -len(suffix)]
    return path.stem


def classify_variant(ref: str, alt: str) -> str:
    if len(ref) == 1 and len(alt) == 1:
        return "snp"
    if len(ref) == len(alt):
        return "mnp"
    if len(alt) > len(ref) and alt.startswith(ref):
        return "ins"
    if len(ref) > len(alt) and ref.startswith(alt):
        return "del"
    return "complex"


def build_loci(reference: str, promoter_bp: int, chunk_bp: int, stride: int, genes_subset: Optional[set]):
    loci = []
    chunk_rows = []
    for gene, locus_tag, start, end, strand, drug in GENE_PANEL:
        if genes_subset and gene not in genes_subset:
            continue
        if strand == "+":
            region_start, region_end = max(1, start - promoter_bp), end
        else:
            region_start, region_end = start, min(len(reference), end + promoter_bp)
        chunk_index = 0
        chunk_start = region_start
        while True:
            chunk_end = min(chunk_start + chunk_bp - 1, region_end)
            chunk_id = f"{gene}_c{chunk_index:02d}"
            chunk_rows.append({
                "chunk_id": chunk_id,
                "gene": gene,
                "chunk_index": chunk_index,
                "ref_start": chunk_start,
                "ref_end": chunk_end,
                "sequence": reference[chunk_start - 1: chunk_end],
            })
            chunk_index += 1
            if chunk_end >= region_end:
                break
            chunk_start += stride
        loci.append({
            "gene": gene, "locus_tag": locus_tag, "drug": drug, "start": start, "end": end, "strand": strand,
            "region_start": region_start, "region_end": region_end, "n_chunks": chunk_index,
        })
    return pd.DataFrame(loci), pd.DataFrame(chunk_rows)


def annotation_for_gene(row: pd.Series, gene: str) -> Tuple[str, str, str]:
    """Pick the snpEff annotation entry (effect, HGVS.c, HGVS.p) belonging to `gene`."""
    genes = str(row.get("ANN[*].GENE", "") or "").split(",")
    effects = str(row.get("ANN[*].EFFECT", "") or "").split(",")
    hgvs_c = str(row.get("ANN[*].HGVS_C", "") or "").split(",")
    hgvs_p = str(row.get("ANN[*].HGVS_P", "") or "").split(",")
    index = 0
    for i, entry in enumerate(genes):
        parts = [p.strip().rstrip("'").lower() for p in re.split(r"[;&/\-]", entry)]
        if gene.lower() in parts:
            index = i
            break
    pick = lambda values: values[index] if index < len(values) else ""
    return pick(effects), pick(hgvs_c), pick(hgvs_p)


def apply_variants_to_locus(region_seq: str, region_start: int, variants: List[dict]):
    """Apply non-overlapping variants (sorted by pos) to a locus sequence.

    Returns (mutated_sequence, ref_to_mut, applied, skipped) where ref_to_mut[i]
    is the index in the mutated sequence where reference base (region_start + i)
    begins (deleted bases point at the next retained base); its last element is
    len(mutated_sequence).
    """
    pieces: List[str] = []
    ref_to_mut = np.zeros(len(region_seq) + 1, dtype=np.int64)
    applied, skipped = [], []
    cursor = 0  # next reference index (0-based within region) not yet emitted
    mut_len = 0
    for variant in sorted(variants, key=lambda v: v["pos"]):
        offset = variant["pos"] - region_start
        ref, alt = variant["ref"], variant["alt"]
        if offset < cursor:
            skipped.append((variant, "overlaps_previous_variant"))
            continue
        if offset < 0 or offset + len(ref) > len(region_seq):
            skipped.append((variant, "crosses_locus_boundary"))
            continue
        if region_seq[offset: offset + len(ref)] != ref:
            skipped.append((variant, "ref_mismatch"))
            continue
        # unchanged stretch before the variant
        stretch = region_seq[cursor:offset]
        ref_to_mut[cursor:offset] = mut_len + np.arange(len(stretch))
        pieces.append(stretch)
        mut_len += len(stretch)
        # the variant itself: reference base i maps to alt base i; reference
        # bases beyond len(alt) were deleted and point just after the alt
        # allele. Extra inserted bases sit between the anchor and the next
        # reference base, so they belong to the chunk holding the anchor.
        for i in range(len(ref)):
            ref_to_mut[offset + i] = mut_len + (i if i < len(alt) else len(alt))
        pieces.append(alt)
        mut_len += len(alt)
        cursor = offset + len(ref)
        applied.append(variant)
    stretch = region_seq[cursor:]
    ref_to_mut[cursor:len(region_seq)] = mut_len + np.arange(len(stretch))
    pieces.append(stretch)
    mut_len += len(stretch)
    ref_to_mut[len(region_seq)] = mut_len
    return "".join(pieces), ref_to_mut, applied, skipped


def split_samples(samples: pd.DataFrame, args) -> pd.Series:
    from sklearn.model_selection import train_test_split

    ids = samples["sample_id"].tolist()
    if args.split_mode == "none":
        return pd.Series("test", index=ids)
    if args.sample_split_csv is not None:
        mapping = pd.read_csv(args.sample_split_csv, dtype=str).set_index("sample_id")["split"]
        result = pd.Series(mapping.reindex(ids).to_numpy(), index=ids)
        missing = result.isna().sum()
        if missing:
            print(f"[WARN] {missing} samples are not in {args.sample_split_csv}; they are assigned to 'train'.")
            result = result.fillna("train")
        return result

    signatures = samples.set_index("sample_id")[LABEL_COLUMNS].astype(int).astype(str).agg("_".join, axis=1)

    def strat(subset_ids):
        sig = signatures.loc[subset_ids]
        return sig if sig.value_counts().min() >= 2 else None

    train_ids, rest_ids = train_test_split(ids, train_size=args.train_ratio, random_state=args.random_state,
                                           shuffle=True, stratify=strat(ids))
    test_fraction = args.test_ratio / (args.dev_ratio + args.test_ratio)
    dev_ids, test_ids = train_test_split(rest_ids, test_size=test_fraction, random_state=args.random_state,
                                         shuffle=True, stratify=strat(rest_ids))
    result = pd.Series("train", index=ids)
    result.loc[dev_ids] = "dev"
    result.loc[test_ids] = "test"
    return result


# --------------------------------------------------------------------------
# main
# --------------------------------------------------------------------------
def main() -> int:
    args = parse_args()
    for path, kind in [(args.snpeff_dir, "dir"), (args.reference_fasta, "file"), (args.labels_csv, "file")]:
        if (kind == "dir" and not path.is_dir()) or (kind == "file" and not path.is_file()):
            print(f"ERROR: not found: {path}", file=sys.stderr)
            return 1
    if args.chunk_bp > DNABERT_MAX_BP:
        print(f"ERROR: --chunk_bp must be <= {DNABERT_MAX_BP} for DNABERT-6.", file=sys.stderr)
        return 1
    if not 0 < args.chunk_stride <= args.chunk_bp:
        print("ERROR: --chunk_stride must be in (0, chunk_bp].", file=sys.stderr)
        return 1
    args.output_dir.mkdir(parents=True, exist_ok=True)

    print("[INFO] Loading reference...")
    reference = load_reference(args.reference_fasta)
    genes_subset = {g.strip() for g in args.genes.split(",")} if args.genes else None
    panel, ref_chunks = build_loci(reference, args.promoter_bp, args.chunk_bp, args.chunk_stride, genes_subset)
    print(f"[INFO] Panel: {len(panel)} genes, {len(ref_chunks)} reference chunks.")
    chunks_by_gene = {gene: grp.reset_index(drop=True) for gene, grp in ref_chunks.groupby("gene", sort=False)}
    region_seq = {r.gene: reference[r.region_start - 1: r.region_end] for r in panel.itertuples()}
    region_starts = panel["region_start"].to_numpy()
    region_ends = panel["region_end"].to_numpy()

    labels = pd.read_csv(args.labels_csv, dtype={"sample_id": str})
    missing_cols = {"sample_id", *LABEL_COLUMNS} - set(labels.columns)
    if missing_cols:
        print(f"ERROR: labels CSV missing columns {sorted(missing_cols)}", file=sys.stderr)
        return 1
    complete = labels[LABEL_COLUMNS].notna().all(axis=1)
    labels = labels.loc[complete].drop_duplicates("sample_id").set_index("sample_id")
    has_lineage = "lineage" in labels.columns

    tsv_files = sorted(p for p in args.snpeff_dir.glob("*.tsv") if not p.name.startswith("._"))
    print(f"[INFO] TSV files found: {len(tsv_files)}")

    sample_rows, chunk_rows, variant_rows, skipped_rows = [], [], [], []
    stats = Counter()

    for file_index, tsv_file in enumerate(tsv_files, start=1):
        sample_id = sample_id_from_tsv(tsv_file)
        if sample_id not in labels.index:
            skipped_rows.append({"sample_id": sample_id, "file": tsv_file.name, "reason": "sample_not_in_labels"})
            continue
        try:
            tsv = pd.read_csv(tsv_file, sep="\t", dtype=str)
        except Exception as exc:  # empty or malformed file
            skipped_rows.append({"sample_id": sample_id, "file": tsv_file.name, "reason": f"read_error: {exc}"})
            continue
        if not {"POS", "REF", "ALT"}.issubset(tsv.columns):
            skipped_rows.append({"sample_id": sample_id, "file": tsv_file.name, "reason": "missing_columns"})
            continue

        tsv = tsv.dropna(subset=["POS", "REF", "ALT"])
        pos = pd.to_numeric(tsv["POS"], errors="coerce")
        tsv = tsv.loc[pos.notna()].copy()
        tsv["POS"] = pos.loc[pos.notna()].astype(np.int64)
        tsv["REF"] = tsv["REF"].str.strip().str.upper()
        tsv["ALT"] = tsv["ALT"].str.strip().str.upper()
        ref_end = tsv["POS"].to_numpy() + tsv["REF"].str.len().to_numpy() - 1
        starts = tsv["POS"].to_numpy()
        in_panel = ((starts[:, None] <= region_ends[None, :]) & (ref_end[:, None] >= region_starts[None, :])).any(axis=1)
        tsv = tsv.loc[in_panel]

        per_gene: Dict[str, List[dict]] = defaultdict(list)
        for _, row in tsv.iterrows():
            ref, alt, position = row["REF"], row["ALT"], int(row["POS"])
            base_record = {"sample_id": sample_id, "pos": position, "ref": ref, "alt": alt}
            if "," in alt or not set(alt) <= VALID_BASES or not set(ref) <= VALID_BASES:
                skipped_rows.append({**base_record, "file": tsv_file.name, "reason": "multiallelic_or_symbolic"})
                stats["skip_multiallelic"] += 1
                continue
            vtype = classify_variant(ref, alt)
            if args.variant_types == "snp_only" and vtype != "snp":
                stats[f"excluded_{vtype}"] += 1
                continue
            end_pos = position + len(ref) - 1
            for locus in panel.itertuples():
                if position <= locus.region_end and end_pos >= locus.region_start:
                    effect, hgvs_c, hgvs_p = annotation_for_gene(row, locus.gene)
                    per_gene[locus.gene].append({**base_record, "vtype": vtype, "gene": locus.gene,
                                                 "effect": effect, "hgvs_c": hgvs_c, "hgvs_p": hgvs_p})

        n_variants = n_indels = 0
        for gene, variants in per_gene.items():
            locus = panel.loc[panel["gene"] == gene].iloc[0]
            mutated, ref_to_mut, applied, skipped = apply_variants_to_locus(
                region_seq[gene], int(locus.region_start), variants)
            for variant, reason in skipped:
                skipped_rows.append({"sample_id": sample_id, "file": tsv_file.name, "pos": variant["pos"],
                                     "ref": variant["ref"], "alt": variant["alt"], "gene": gene, "reason": reason})
                stats[f"skip_{reason}"] += 1
            if not applied:
                continue
            for chunk in chunks_by_gene[gene].itertuples():
                in_chunk = [v for v in applied
                            if v["pos"] <= chunk.ref_end and v["pos"] + len(v["ref"]) - 1 >= chunk.ref_start]
                if not in_chunk:
                    continue
                lo = ref_to_mut[chunk.ref_start - int(locus.region_start)]
                hi = ref_to_mut[chunk.ref_end - int(locus.region_start) + 1]
                sequence = mutated[lo:hi]
                truncated = len(sequence) > DNABERT_MAX_BP
                if truncated:
                    sequence = sequence[:DNABERT_MAX_BP]
                    stats["chunks_truncated"] += 1
                variant_ids = [f"{v['pos']}:{v['ref']}>{v['alt']}" for v in in_chunk]
                chunk_rows.append({
                    "sample_id": sample_id, "chunk_id": chunk.chunk_id, "gene": gene,
                    "n_variants": len(in_chunk),
                    "has_indel": int(any(v["vtype"] in ("ins", "del", "complex") for v in in_chunk)),
                    "truncated": int(truncated), "variant_ids": ";".join(variant_ids), "sequence": sequence,
                })
            for v in applied:
                chunk_ids = [c.chunk_id for c in chunks_by_gene[gene].itertuples()
                             if v["pos"] <= c.ref_end and v["pos"] + len(v["ref"]) - 1 >= c.ref_start]
                variant_rows.append({**v, "variant_id": f"{v['pos']}:{v['ref']}>{v['alt']}",
                                     "chunk_ids": ";".join(chunk_ids)})
                stats[f"applied_{v['vtype']}"] += 1
            n_variants += len(applied)
            n_indels += sum(v["vtype"] in ("ins", "del", "complex") for v in applied)

        label_row = labels.loc[sample_id]
        sample_rows.append({
            "sample_id": sample_id,
            "lineage_raw": label_row["lineage"] if has_lineage else "",
            "lineage": normalize_lineage(label_row["lineage"]) if has_lineage else "unknown",
            **{col: int(float(label_row[col])) for col in LABEL_COLUMNS},
            "n_panel_variants": n_variants,
            "n_panel_indels": n_indels,
        })
        if file_index % 200 == 0:
            print(f"[INFO] processed {file_index}/{len(tsv_files)} files")

    samples = pd.DataFrame(sample_rows)
    if samples.empty:
        print("ERROR: no samples matched the labels CSV.", file=sys.stderr)
        return 1
    samples["split"] = split_samples(samples, args).reindex(samples["sample_id"]).to_numpy()

    out = args.output_dir
    panel.to_csv(out / "gene_panel.tsv", sep="\t", index=False)
    ref_chunks.to_csv(out / "reference_chunks.tsv", sep="\t", index=False)
    pd.DataFrame(chunk_rows, columns=["sample_id", "chunk_id", "gene", "n_variants", "has_indel", "truncated",
                                      "variant_ids", "sequence"]).to_csv(out / "sample_chunks.tsv", sep="\t", index=False)
    pd.DataFrame(variant_rows).to_csv(out / "variants_panel.tsv", sep="\t", index=False)
    samples.to_csv(out / "samples.tsv", sep="\t", index=False)
    pd.DataFrame(skipped_rows).to_csv(out / "skipped_variants.csv", index=False)

    with open(out / "config_used.json", "w", encoding="utf-8") as handle:
        json.dump({k: (str(v) if isinstance(v, Path) else v) for k, v in vars(args).items()}, handle, indent=2)

    lines = [
        "INNA-DNABERT gene-level preprocessing summary",
        "=" * 46,
        f"variant_types: {args.variant_types}",
        f"promoter_bp: {args.promoter_bp}  chunk_bp: {args.chunk_bp}  chunk_stride: {args.chunk_stride}",
        f"genes: {len(panel)}  reference chunks: {len(ref_chunks)}",
        f"TSV files: {len(tsv_files)}  samples kept: {len(samples)}",
        f"mutated chunks: {len(chunk_rows)}  applied variants: {len(variant_rows)}",
        "",
        "Variant counts:",
        *[f"- {key}: {value}" for key, value in sorted(stats.items())],
        "",
        "Samples per split:",
        samples["split"].value_counts().to_string(),
        "",
        "Samples per lineage:",
        samples["lineage"].value_counts().to_string(),
        "",
        "Label counts (positive) per split:",
        samples.groupby("split")[LABEL_COLUMNS].sum().to_string(),
    ]
    (out / "preprocessing_summary.txt").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print("\n".join(lines))
    print(f"[INFO] Gene-level dataset written to: {out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
