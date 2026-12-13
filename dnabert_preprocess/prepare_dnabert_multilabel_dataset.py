#!/usr/bin/env python3
"""
Prepare multi-label DNABERT input windows from snpEff TSV files.

This script converts per-sample snpEff output into k-merized sequence windows
for Mycobacterium tuberculosis drug-resistance prediction. It does not train a
model; it only builds all_dnabert_windows.tsv plus train/dev/test splits.
"""

from __future__ import annotations

import argparse
import re
import sys
from collections import Counter
from pathlib import Path
from typing import Dict, Iterable, List, Optional, Set, Tuple


LABEL_COLUMNS = ["label_INH", "label_RIF", "label_EMB", "label_PZA"]

# Candidate drug-resistance loci (gene names + Rv locus tags) for the four
# first-line drugs. Windows outside these genes carry no resistance signal and
# only teach the model the label base rates.
DEFAULT_RESISTANCE_GENES = {
    "INH": ["katG", "inhA", "fabG1", "ahpC", "ndh", "kasA", "furA", "Rv1908c", "Rv1484", "Rv1483", "Rv2428"],
    "RIF": ["rpoB", "rpoA", "rpoC", "Rv0667", "Rv0668"],
    "EMB": ["embA", "embB", "embC", "embR", "ubiA", "Rv3793", "Rv3794", "Rv3795", "Rv1267c"],
    "PZA": ["pncA", "rpsA", "panD", "clpC1", "Rv2043c", "Rv1630", "Rv3601c"],
}
# Within one snpEff annotation entry, gene names can be joined for intergenic
# regions ("oxyR'-ahpC") or multi-gene effects ("fabG1&inhA").
GENE_COMPONENT_SPLIT_PATTERN = re.compile(r"[;&/\-]")
HGVS_UPSTREAM_PATTERN = re.compile(r"c\.(-\d+)")
# Rv locus tag -> gene name, so the clean `gene` column always uses gene names
# (ablation/ISM scripts match on names such as "rpoB", "katG").
RV_TO_GENE_NAME = {
    "rv1908c": "katG", "rv1484": "inhA", "rv1483": "fabG1", "rv2428": "ahpC",
    "rv0667": "rpoB", "rv0668": "rpoC",
    "rv3793": "embC", "rv3794": "embA", "rv3795": "embB", "rv1267c": "embR",
    "rv2043c": "pncA", "rv1630": "rpsA", "rv3601c": "panD",
}
OUTPUT_COLUMNS = [
    "sample_id",
    "variant_id",
    "chrom",
    "pos",
    "ref",
    "alt",
    "gene",
    "gene_annotation",
    "effect",
    "sequence",
    *LABEL_COLUMNS,
]
DNABERT_COLUMNS = ["sample_id", "gene", "sequence", *LABEL_COLUMNS]
SKIPPED_COLUMNS = [
    "sample_id",
    "file",
    "chrom",
    "pos",
    "ref",
    "alt",
    "reason",
    "details",
]

pd = None
SeqIO = None
train_test_split = None


def import_dependencies() -> None:
    global pd, SeqIO, train_test_split

    try:
        import pandas as pandas_module
        from Bio import SeqIO as seqio_module
        from sklearn.model_selection import train_test_split as split_function
    except ModuleNotFoundError as exc:
        missing_package = exc.name or "unknown"
        raise ModuleNotFoundError(
            f"Missing required Python package: {missing_package}. "
            "Install dependencies with: pip install pandas biopython scikit-learn"
        ) from exc

    pd = pandas_module
    SeqIO = seqio_module
    train_test_split = split_function


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Build DNABERT multi-label preprocessing dataset from snpEff TSV files."
    )
    parser.add_argument("--snpeff_dir", required=True, type=Path, help="Folder containing *.tsv snpEff files.")
    parser.add_argument("--reference_fasta", required=True, type=Path, help="H37Rv reference genome FASTA.")
    parser.add_argument("--labels_csv", required=True, type=Path, help="CSV containing sample labels.")
    parser.add_argument("--output_dir", required=True, type=Path, help="Output folder.")
    parser.add_argument("--window_size", default=250, type=int, help="Bases to include left and right of SNP.")
    parser.add_argument("--kmer", default=6, type=int, help="k-mer size for DNABERT tokenization.")
    parser.add_argument("--train_ratio", default=0.70, type=float, help="Train sample ratio.")
    parser.add_argument("--dev_ratio", default=0.15, type=float, help="Dev sample ratio.")
    parser.add_argument("--test_ratio", default=0.15, type=float, help="Test sample ratio.")
    parser.add_argument("--random_state", default=42, type=int, help="Random seed for sample split.")
    parser.add_argument(
        "--max_n_fraction",
        default=0.10,
        type=float,
        help="Skip windows whose fraction of N bases is greater than this value.",
    )
    parser.add_argument(
        "--no_gene_filter",
        action="store_true",
        help="Disable the candidate resistance-gene filter and keep every SNP window.",
    )
    parser.add_argument(
        "--genes_file",
        type=Path,
        default=None,
        help="Optional text file with one gene name per line, replacing the built-in candidate gene list.",
    )
    parser.add_argument(
        "--promoter_window",
        default=100,
        type=int,
        help="Keep upstream variants of candidate genes only within this many bases of the gene start.",
    )
    return parser.parse_args()


def validate_args(args: argparse.Namespace) -> None:
    if not args.snpeff_dir.is_dir():
        raise FileNotFoundError(f"snpEff directory not found: {args.snpeff_dir}")
    if not args.reference_fasta.is_file():
        raise FileNotFoundError(f"Reference FASTA not found: {args.reference_fasta}")
    if not args.labels_csv.is_file():
        raise FileNotFoundError(f"Labels CSV not found: {args.labels_csv}")
    if args.window_size < 0:
        raise ValueError("--window_size must be >= 0")
    if args.kmer <= 0:
        raise ValueError("--kmer must be > 0")
    if not 0 <= args.max_n_fraction <= 1:
        raise ValueError("--max_n_fraction must be between 0 and 1")

    if args.genes_file is not None and not args.genes_file.is_file():
        raise FileNotFoundError(f"Genes file not found: {args.genes_file}")

    ratio_sum = args.train_ratio + args.dev_ratio + args.test_ratio
    if abs(ratio_sum - 1.0) > 1e-6:
        raise ValueError(
            "--train_ratio + --dev_ratio + --test_ratio must equal 1.0 "
            f"(got {ratio_sum:.6f})"
        )
    if min(args.train_ratio, args.dev_ratio, args.test_ratio) < 0:
        raise ValueError("Split ratios must be non-negative.")


def load_reference(reference_fasta: Path) -> Tuple[Dict[str, str], str]:
    reference_index = SeqIO.index(str(reference_fasta), "fasta")
    try:
        chroms = list(reference_index.keys())
        first_chrom = chroms[0] if chroms else ""
        records = {chrom: str(reference_index[chrom].seq).upper() for chrom in chroms}
    finally:
        reference_index.close()

    if not records:
        raise ValueError(f"No FASTA records found in {reference_fasta}")
    return records, first_chrom


def load_labels(labels_csv: Path) -> Tuple[pd.DataFrame, set]:
    labels = pd.read_csv(labels_csv, dtype={"sample_id": str})
    required = {"sample_id", *LABEL_COLUMNS}
    missing = required - set(labels.columns)
    if missing:
        raise ValueError(f"Labels CSV is missing required columns: {sorted(missing)}")

    labels["sample_id"] = labels["sample_id"].astype(str)
    complete_mask = labels[LABEL_COLUMNS].notna().all(axis=1)
    complete_mask &= labels[LABEL_COLUMNS].astype(str).apply(lambda col: col.str.strip().ne("")).all(axis=1)

    incomplete_samples = set(labels.loc[~complete_mask, "sample_id"].astype(str))
    labels = labels.loc[complete_mask].copy()

    if labels["sample_id"].duplicated().any():
        duplicated = labels.loc[labels["sample_id"].duplicated(), "sample_id"].tolist()
        raise ValueError(f"Duplicate sample_id values in complete labels: {duplicated[:10]}")

    return labels.set_index("sample_id"), incomplete_samples


def sample_id_from_tsv(path: Path) -> str:
    name = path.name
    for suffix in (".renamed.tsv", ".renamed.ann.tsv", ".tsv"):
        if name.endswith(suffix):
            return name[: -len(suffix)]
    return path.stem


def get_column(row: pd.Series, candidates: Iterable[str], default: str = "") -> str:
    for candidate in candidates:
        if candidate in row and pd.notna(row[candidate]):
            return str(row[candidate])
    return default


def normalize_base(value: object) -> str:
    if pd.isna(value):
        return ""
    return str(value).strip().upper()


def load_candidate_genes(genes_file: Optional[Path]) -> Set[str]:
    if genes_file is None:
        genes = [gene for gene_list in DEFAULT_RESISTANCE_GENES.values() for gene in gene_list]
    else:
        genes = []
        for line in genes_file.read_text(encoding="utf-8").splitlines():
            entry = line.strip()
            if entry and not entry.startswith("#"):
                genes.append(entry)
        if not genes:
            raise ValueError(f"Genes file contains no gene names: {genes_file}")
    return {gene.lower() for gene in genes}


def _clean_gene_name(component: str) -> str:
    name = component.strip().rstrip("'")
    return RV_TO_GENE_NAME.get(name.lower(), name)


def primary_annotated_gene(gene_field: str) -> str:
    """First gene of the first snpEff annotation (the highest-impact hit)."""
    first_entry = gene_field.split(",")[0] if gene_field else ""
    parts = [part for part in GENE_COMPONENT_SPLIT_PATTERN.split(first_entry) if part.strip()]
    return _clean_gene_name(parts[0]) if parts else ""


def variant_in_candidate_locus(
    gene_field: str,
    effect_field: str,
    hgvs_c_field: str,
    candidate_genes: Set[str],
    promoter_window: int,
) -> str:
    """Return the candidate gene hit by one snpEff-annotated variant ("" if none).

    ANN[*].GENE, ANN[*].EFFECT, and ANN[*].HGVS_C are parallel comma-joined
    lists (one entry per annotation). snpEff also annotates genes up to ~5 kb
    away as upstream/downstream, so a candidate gene name alone is not enough:
    upstream hits only count within promoter_window bases of the gene start
    (this keeps promoter mutations such as inhA c.-15 or ahpC c.-57), and
    downstream hits never count.

    The filtering decision is identical to the previous boolean version (a
    non-empty string is truthy), so the produced windows do not change. The
    returned name is the single matched candidate gene, which replaces the raw
    comma-joined annotation in the `gene` column (the raw string previously
    made LOGO remove neighbouring genes, e.g. "rpoC" also matched rpoB windows).
    """
    genes = gene_field.split(",")
    effects = effect_field.split(",")
    hgvs_entries = hgvs_c_field.split(",")

    for index, gene_entry in enumerate(genes):
        raw_components = [part for part in GENE_COMPONENT_SPLIT_PATTERN.split(gene_entry) if part.strip()]
        matched = [part for part in raw_components if part.strip().lower() in candidate_genes]
        if not matched:
            continue

        effect = effects[index].lower() if index < len(effects) else ""
        if "downstream" in effect:
            continue
        if "upstream" in effect:
            hgvs_c = hgvs_entries[index] if index < len(hgvs_entries) else ""
            match = HGVS_UPSTREAM_PATTERN.search(hgvs_c)
            if match and abs(int(match.group(1))) <= promoter_window:
                return _clean_gene_name(matched[0])
            continue
        return _clean_gene_name(matched[0])

    return ""


def make_kmers(sequence: str, k: int) -> str:
    if len(sequence) < k:
        return ""
    return " ".join(sequence[i : i + k] for i in range(len(sequence) - k + 1))


def skipped_row(
    sample_id: str,
    file_path: Path,
    reason: str,
    details: str = "",
    chrom: str = "",
    pos: object = "",
    ref: object = "",
    alt: object = "",
) -> dict:
    return {
        "sample_id": sample_id,
        "file": file_path.name if file_path else "",
        "chrom": chrom,
        "pos": pos,
        "ref": ref,
        "alt": alt,
        "reason": reason,
        "details": details,
    }


def choose_reference_sequence(
    chrom: str,
    reference_records: Dict[str, str],
    first_chrom: str,
) -> Tuple[Optional[str], Optional[str]]:
    if chrom in reference_records:
        return chrom, reference_records[chrom]

    # H37Rv projects commonly use one chromosome. If the TSV chrom label differs
    # from FASTA ID but FASTA has only one record, safely use that single record.
    if len(reference_records) == 1:
        return first_chrom, reference_records[first_chrom]

    return None, None


def process_tsv_file(
    tsv_file: Path,
    sample_id: str,
    label_row: pd.Series,
    reference_records: Dict[str, str],
    first_chrom: str,
    window_size: int,
    kmer: int,
    max_n_fraction: float,
    candidate_genes: Optional[Set[str]],
    promoter_window: int,
) -> Tuple[List[dict], List[dict], Counter]:
    stats = Counter()

    try:
        if tsv_file.stat().st_size == 0:
            return [], [skipped_row(sample_id, tsv_file, "empty_tsv", "File size is 0 bytes.")], stats
        tsv = pd.read_csv(tsv_file, sep="\t", dtype=str)
    except pd.errors.EmptyDataError:
        return [], [skipped_row(sample_id, tsv_file, "empty_tsv", "No rows or columns found.")], stats
    except Exception as exc:
        return [], [skipped_row(sample_id, tsv_file, "read_error", str(exc))], stats

    if tsv.empty:
        return [], [skipped_row(sample_id, tsv_file, "empty_tsv", "TSV has no data rows.")], stats

    required_variant_columns = {"POS", "REF", "ALT"}
    missing_columns = required_variant_columns - set(tsv.columns)
    if missing_columns:
        return [], [
            skipped_row(
                sample_id,
                tsv_file,
                "missing_required_columns",
                f"Missing columns: {sorted(missing_columns)}",
            )
        ], stats

    records = []
    skipped = []

    for row_idx, row in tsv.iterrows():
        chrom = get_column(row, ["CHROM"], first_chrom)
        ref = normalize_base(row.get("REF", ""))
        alt = normalize_base(row.get("ALT", ""))
        pos_raw = row.get("POS", "")
        gene = get_column(row, ["ANN[*].GENE", "GENE", "gene"], "")
        effect = get_column(row, ["ANN[*].EFFECT", "EFFECT", "effect"], "")
        hgvs_c = get_column(row, ["ANN[*].HGVS_C", "HGVS_C", "hgvs_c"], "")

        if len(ref) != 1 or len(alt) != 1 or "," in alt:
            stats["non_snp"] += 1
            continue

        stats["snp_seen"] += 1

        if candidate_genes is not None:
            matched_gene = variant_in_candidate_locus(gene, effect, hgvs_c, candidate_genes, promoter_window)
            if not matched_gene:
                stats["non_candidate_gene"] += 1
                continue
        else:
            matched_gene = primary_annotated_gene(gene)

        try:
            pos = int(str(pos_raw).strip())
        except ValueError:
            skipped.append(
                skipped_row(sample_id, tsv_file, "invalid_pos", "POS is not an integer.", chrom, pos_raw, ref, alt)
            )
            stats["skipped"] += 1
            continue

        fasta_chrom, reference_seq = choose_reference_sequence(chrom, reference_records, first_chrom)
        if reference_seq is None:
            skipped.append(
                skipped_row(
                    sample_id,
                    tsv_file,
                    "chrom_not_found",
                    f"CHROM {chrom} not found in reference FASTA.",
                    chrom,
                    pos,
                    ref,
                    alt,
                )
            )
            stats["skipped"] += 1
            continue

        zero_based_pos = pos - 1
        if zero_based_pos < 0 or zero_based_pos >= len(reference_seq):
            skipped.append(
                skipped_row(
                    sample_id,
                    tsv_file,
                    "pos_out_of_range",
                    f"Reference length for {fasta_chrom} is {len(reference_seq)}.",
                    chrom,
                    pos,
                    ref,
                    alt,
                )
            )
            stats["skipped"] += 1
            continue

        reference_base = reference_seq[zero_based_pos].upper()
        if reference_base != ref:
            skipped.append(
                skipped_row(
                    sample_id,
                    tsv_file,
                    "ref_mismatch",
                    f"Reference has {reference_base} at POS {pos}, TSV REF is {ref}.",
                    chrom,
                    pos,
                    ref,
                    alt,
                )
            )
            stats["skipped"] += 1
            continue

        start = max(0, zero_based_pos - window_size)
        end = min(len(reference_seq), zero_based_pos + window_size + 1)
        window = list(reference_seq[start:end])
        window[zero_based_pos - start] = alt
        sequence = "".join(window).upper()

        n_fraction = sequence.count("N") / len(sequence) if sequence else 1.0
        if n_fraction > max_n_fraction:
            skipped.append(
                skipped_row(
                    sample_id,
                    tsv_file,
                    "too_many_n",
                    f"N fraction {n_fraction:.4f} exceeds max_n_fraction {max_n_fraction:.4f}.",
                    chrom,
                    pos,
                    ref,
                    alt,
                )
            )
            stats["skipped"] += 1
            continue

        kmer_sequence = make_kmers(sequence, kmer)
        if not kmer_sequence:
            skipped.append(
                skipped_row(
                    sample_id,
                    tsv_file,
                    "window_shorter_than_kmer",
                    f"Window length {len(sequence)} is shorter than k={kmer}.",
                    chrom,
                    pos,
                    ref,
                    alt,
                )
            )
            stats["skipped"] += 1
            continue

        variant_id = f"{chrom}:{pos}:{ref}>{alt}"
        record = {
            "sample_id": sample_id,
            "variant_id": variant_id,
            "chrom": chrom,
            "pos": pos,
            "ref": ref,
            "alt": alt,
            "gene": matched_gene,
            "gene_annotation": gene,
            "effect": effect,
            "sequence": kmer_sequence,
        }
        for label_col in LABEL_COLUMNS:
            record[label_col] = label_row[label_col]
        records.append(record)
        stats["processed"] += 1

    return records, skipped, stats


def split_sample_ids(
    sample_ids: List[str],
    labels: pd.DataFrame,
    train_ratio: float,
    dev_ratio: float,
    test_ratio: float,
    random_state: int,
) -> Dict[str, str]:
    if not sample_ids:
        return {}
    if len(sample_ids) == 1:
        return {sample_ids[0]: "train"}

    stratify_labels = None
    if labels is not None:
        label_signatures = labels.loc[sample_ids, LABEL_COLUMNS].astype(int).astype(str).agg("_".join, axis=1)
        signature_counts = label_signatures.value_counts()
        if signature_counts.min() >= 2:
            stratify_labels = label_signatures
        else:
            print(
                "Label-combination stratified split skipped because at least one "
                "label combination has fewer than 2 samples."
            )

    train_ids, remainder_ids = train_test_split(
        sample_ids,
        train_size=train_ratio,
        random_state=random_state,
        shuffle=True,
        stratify=stratify_labels,
    )

    if not remainder_ids:
        return {sample_id: "train" for sample_id in train_ids}

    if dev_ratio == 0:
        dev_ids, test_ids = [], remainder_ids
    elif test_ratio == 0:
        dev_ids, test_ids = remainder_ids, []
    elif len(remainder_ids) == 1:
        dev_ids, test_ids = remainder_ids, []
    else:
        test_fraction_of_remainder = test_ratio / (dev_ratio + test_ratio)
        remainder_stratify = None
        if labels is not None and stratify_labels is not None:
            remainder_signatures = labels.loc[remainder_ids, LABEL_COLUMNS].astype(int).astype(str).agg("_".join, axis=1)
            if remainder_signatures.value_counts().min() >= 2:
                remainder_stratify = remainder_signatures
            else:
                print(
                    "Dev/test label-combination stratified split skipped because "
                    "the remainder has a rare label combination."
                )
        dev_ids, test_ids = train_test_split(
            remainder_ids,
            test_size=test_fraction_of_remainder,
            random_state=random_state,
            shuffle=True,
            stratify=remainder_stratify,
        )

    sample_split = {}
    sample_split.update({sample_id: "train" for sample_id in train_ids})
    sample_split.update({sample_id: "dev" for sample_id in dev_ids})
    sample_split.update({sample_id: "test" for sample_id in test_ids})
    return sample_split


def label_distribution(df: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for split_name in ["all", "train", "dev", "test"]:
        subset = df if split_name == "all" else df[df["split"] == split_name]
        row = {"split": split_name, "rows": len(subset), "samples": subset["sample_id"].nunique()}
        for label_col in LABEL_COLUMNS:
            numeric_labels = pd.to_numeric(subset[label_col], errors="coerce")
            row[f"{label_col}_positive"] = int((numeric_labels == 1).sum())
            row[f"{label_col}_negative"] = int((numeric_labels == 0).sum())
            row[f"{label_col}_missing"] = int(numeric_labels.isna().sum())
        rows.append(row)
    return pd.DataFrame(rows)


def write_summary(
    output_path: Path,
    args: argparse.Namespace,
    total_tsv_files: int,
    matched_samples: int,
    stats: Counter,
    split_counts: Dict[str, int],
    label_dist: pd.DataFrame,
) -> None:
    lines = [
        "DNABERT multi-label preprocessing summary",
        "=" * 44,
        f"snpEff directory: {args.snpeff_dir}",
        f"reference FASTA: {args.reference_fasta}",
        f"labels CSV: {args.labels_csv}",
        f"output directory: {args.output_dir}",
        f"window_size: {args.window_size}",
        f"kmer: {args.kmer}",
        f"max_n_fraction: {args.max_n_fraction}",
        f"gene filter: {'disabled' if args.no_gene_filter else (str(args.genes_file) if args.genes_file else 'built-in resistance gene list')}",
        f"promoter_window: {args.promoter_window}",
        "",
        f"TSV files found: {total_tsv_files}",
        f"Samples matched with complete labels: {matched_samples}",
        f"SNP variants seen: {stats['snp_seen']}",
        f"SNPs outside candidate genes ignored: {stats['non_candidate_gene']}",
        f"SNP windows processed: {stats['processed']}",
        f"Non-SNP variants ignored: {stats['non_snp']}",
        f"Variants/skips recorded: {stats['skipped']}",
        "",
        "Rows per split:",
    ]
    for split_name in ["train", "dev", "test"]:
        lines.append(f"- {split_name}: {split_counts.get(split_name, 0)}")

    lines.extend(["", "Label distribution:", label_dist.to_string(index=False), ""])
    output_path.write_text("\n".join(lines), encoding="utf-8")


def main() -> int:
    args = parse_args()
    try:
        validate_args(args)
        import_dependencies()
    except Exception as exc:
        print(f"ERROR: {exc}", file=sys.stderr)
        return 1

    args.output_dir.mkdir(parents=True, exist_ok=True)

    print("Loading reference FASTA...")
    reference_records, first_chrom = load_reference(args.reference_fasta)
    print(f"Loaded {len(reference_records)} FASTA record(s).")

    if args.no_gene_filter:
        candidate_genes = None
        print("Candidate gene filter DISABLED; keeping SNP windows from every gene.")
    else:
        candidate_genes = load_candidate_genes(args.genes_file)
        source = args.genes_file if args.genes_file is not None else "built-in resistance gene list"
        print(f"Candidate gene filter active ({len(candidate_genes)} genes from {source}).")

    print("Loading labels...")
    labels, incomplete_label_samples = load_labels(args.labels_csv)
    print(f"Loaded {len(labels)} samples with complete labels.")
    if incomplete_label_samples:
        print(f"Samples skipped because of incomplete labels: {len(incomplete_label_samples)}")

    tsv_files = sorted(args.snpeff_dir.glob("*.tsv"))
    print(f"TSV files found: {len(tsv_files)}")

    all_records: List[dict] = []
    skipped_records: List[dict] = []
    stats = Counter()
    matched_sample_ids = set()

    for tsv_file in tsv_files:
        sample_id = sample_id_from_tsv(tsv_file)

        if sample_id in incomplete_label_samples:
            skipped_records.append(
                skipped_row(sample_id, tsv_file, "incomplete_labels", "At least one required label is empty.")
            )
            stats["skipped"] += 1
            continue

        if sample_id not in labels.index:
            skipped_records.append(
                skipped_row(sample_id, tsv_file, "sample_not_in_labels", "sample_id was not found in labels CSV.")
            )
            stats["skipped"] += 1
            continue

        matched_sample_ids.add(sample_id)
        records, skipped, file_stats = process_tsv_file(
            tsv_file=tsv_file,
            sample_id=sample_id,
            label_row=labels.loc[sample_id],
            reference_records=reference_records,
            first_chrom=first_chrom,
            window_size=args.window_size,
            kmer=args.kmer,
            max_n_fraction=args.max_n_fraction,
            candidate_genes=candidate_genes,
            promoter_window=args.promoter_window,
        )
        all_records.extend(records)
        skipped_records.extend(skipped)
        stats.update(file_stats)

    stats["skipped"] = len(skipped_records)
    print(f"Samples matched with labels: {len(matched_sample_ids)}")
    if candidate_genes is not None:
        print(f"SNPs outside candidate genes ignored: {stats['non_candidate_gene']}")
    print(f"SNP variants processed: {stats['processed']}")
    print(f"Variants/skips recorded: {stats['skipped']}")

    all_df = pd.DataFrame(all_records, columns=OUTPUT_COLUMNS)
    skipped_df = pd.DataFrame(skipped_records, columns=SKIPPED_COLUMNS)

    all_windows_path = args.output_dir / "all_dnabert_windows.tsv"
    skipped_path = args.output_dir / "skipped_variants.csv"
    sample_split_path = args.output_dir / "sample_split.csv"
    label_distribution_path = args.output_dir / "label_distribution.csv"
    summary_path = args.output_dir / "preprocessing_summary.txt"

    all_df.to_csv(all_windows_path, sep="\t", index=False)
    skipped_df.to_csv(skipped_path, index=False)

    if all_df.empty:
        empty_split = pd.DataFrame(columns=DNABERT_COLUMNS)
        for split_name in ["train", "dev", "test"]:
            empty_split.to_csv(args.output_dir / f"{split_name}.tsv", sep="\t", index=False)
        pd.DataFrame(columns=["sample_id", "split"]).to_csv(sample_split_path, index=False)
        label_dist = label_distribution(pd.DataFrame(columns=[*OUTPUT_COLUMNS, "split"]))
        label_dist.to_csv(label_distribution_path, index=False)
        write_summary(
            summary_path,
            args,
            len(tsv_files),
            len(matched_sample_ids),
            stats,
            {"train": 0, "dev": 0, "test": 0},
            label_dist,
        )
        print("No valid SNP windows were produced. Empty split files were written.")
        print("Preprocessing completed successfully.")
        print("train.tsv, dev.tsv, test.tsv are ready for DNABERT.")
        return 0

    sample_ids = sorted(all_df["sample_id"].unique())
    split_map = split_sample_ids(
        sample_ids,
        labels,
        args.train_ratio,
        args.dev_ratio,
        args.test_ratio,
        args.random_state,
    )
    all_df["split"] = all_df["sample_id"].map(split_map)

    sample_split_df = pd.DataFrame(
        [{"sample_id": sample_id, "split": split_name} for sample_id, split_name in sorted(split_map.items())]
    )
    sample_split_df.to_csv(sample_split_path, index=False)

    split_counts = {}
    for split_name in ["train", "dev", "test"]:
        split_df = all_df.loc[all_df["split"] == split_name, DNABERT_COLUMNS]
        split_counts[split_name] = len(split_df)
        split_df.to_csv(args.output_dir / f"{split_name}.tsv", sep="\t", index=False)

    label_dist = label_distribution(all_df)
    label_dist.to_csv(label_distribution_path, index=False)

    write_summary(
        summary_path,
        args,
        len(tsv_files),
        len(matched_sample_ids),
        stats,
        split_counts,
        label_dist,
    )

    print(f"Rows train/dev/test: {split_counts['train']}/{split_counts['dev']}/{split_counts['test']}")
    print("Label distribution per split:")
    print(label_dist.to_string(index=False))
    print("Preprocessing completed successfully.")
    print("train.tsv, dev.tsv, test.tsv are ready for DNABERT.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
