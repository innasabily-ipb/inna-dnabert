#!/usr/bin/env python3
"""Shared data loading, model and evaluation code for INNA-DNABERT.

Architecture (matches the "Kebaruan 2: INNA-DNABERT" box of the pipeline):

  sequence chunks of each candidate gene (ALT applied, reference otherwise)
     -> frozen DNABERT-6 encoder (cached, see embed_gene_chunks.py)
     -> chunk features [LayerNorm(e_chunk) ; scaled (e_chunk - e_reference)]
     -> GENE-LEVEL REPRESENTATION: attention pooling over the chunks of
        each gene + gene identity embedding  => g_1 ... g_N
     -> DRUG-CONDITIONED GENE ATTENTION: one learnable query per drug
        attends over g_1 ... g_N (multi-head) => z_INH, z_RIF, z_EMB, z_PZA
        plus the attention matrix alpha[drug, gene] per sample
     -> MULTI-LABEL PREDICTION HEADS: a separate MLP head per drug
  Interpretability: attention (alpha), ISM (revert mutated chunks to the
  reference and measure the probability change), LOGO (mask one gene and
  measure the change in AUROC/AUPRC).

Ablation switches (novelty-specific ablation):
  use_gene_level=False      drug queries attend over all chunks directly
  drug_conditioning=False   one shared query for every drug
  presence_only=True        DNABERT content removed; chunk = "has variant" flag
"""

from __future__ import annotations

import hashlib
import json
import warnings
from pathlib import Path
from typing import Dict, List, Optional

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from sklearn.metrics import average_precision_score, roc_auc_score

DRUGS = ["INH", "RIF", "EMB", "PZA"]
LABEL_COLUMNS = [f"label_{drug}" for drug in DRUGS]


# ==========================================================================
# data
# ==========================================================================
def sequence_hash(sequence: str) -> str:
    return hashlib.sha1(str(sequence).encode("ascii")).hexdigest()


def load_gene_level_data(data_dir: str | Path, emb_dir: str | Path) -> Dict:
    data_dir, emb_dir = Path(data_dir), Path(emb_dir)
    panel = pd.read_csv(data_dir / "gene_panel.tsv", sep="\t")
    ref_chunks = pd.read_csv(data_dir / "reference_chunks.tsv", sep="\t")
    sample_chunks = pd.read_csv(data_dir / "sample_chunks.tsv", sep="\t", dtype={"sample_id": str})
    samples = pd.read_csv(data_dir / "samples.tsv", sep="\t", dtype={"sample_id": str})
    emb_index = pd.read_csv(emb_dir / "embedding_index.tsv", sep="\t")
    embeddings = np.load(emb_dir / "embeddings.npy").astype(np.float32)
    emb_config = json.loads((emb_dir / "config.json").read_text(encoding="utf-8"))
    hash_to_row = dict(zip(emb_index["seq_hash"], emb_index["row"]))

    genes = panel["gene"].tolist()
    gene_pos = {gene: i for i, gene in enumerate(genes)}
    max_chunks = int(panel["n_chunks"].max())
    n_genes = len(genes)

    ref_rows = np.zeros((n_genes, max_chunks), dtype=np.int64)
    chunk_mask = np.zeros((n_genes, max_chunks), dtype=bool)
    chunk_grid = np.full((n_genes, max_chunks), "", dtype=object)
    chunk_pos = {}
    for row in ref_chunks.itertuples():
        g, c = gene_pos[row.gene], int(row.chunk_index)
        key = sequence_hash(row.sequence)
        if key not in hash_to_row:
            raise KeyError(f"Reference chunk {row.chunk_id} has no embedding; re-run embed_gene_chunks.py "
                           f"on this data_dir.")
        ref_rows[g, c] = hash_to_row[key]
        chunk_mask[g, c] = True
        chunk_grid[g, c] = row.chunk_id
        chunk_pos[row.chunk_id] = (g, c)

    sample_ids = samples["sample_id"].tolist()
    sample_pos = {sid: i for i, sid in enumerate(sample_ids)}
    idx = np.broadcast_to(ref_rows, (len(sample_ids), n_genes, max_chunks)).copy()
    var = np.zeros((len(sample_ids), n_genes, max_chunks), dtype=np.float32)
    chunk_n_variants: Dict[tuple, int] = {}
    missing = 0
    for row in sample_chunks.itertuples():
        if row.sample_id not in sample_pos or row.chunk_id not in chunk_pos:
            continue
        key = sequence_hash(row.sequence)
        if key not in hash_to_row:
            missing += 1
            continue
        s = sample_pos[row.sample_id]
        g, c = chunk_pos[row.chunk_id]
        idx[s, g, c] = hash_to_row[key]
        var[s, g, c] = 1.0
        chunk_n_variants[(row.sample_id, row.chunk_id)] = int(row.n_variants)
    if missing:
        raise KeyError(f"{missing} mutated chunks have no embedding; embed_gene_chunks.py must be run on the "
                       f"same data_dir as training.")

    variants_path = data_dir / "variants_panel.tsv"
    variants = pd.read_csv(variants_path, sep="\t", dtype={"sample_id": str}) if variants_path.stat().st_size > 1 \
        else pd.DataFrame(columns=["sample_id", "variant_id", "gene", "chunk_ids", "hgvs_p", "vtype"])

    return {
        "panel": panel, "genes": genes, "gene_drug": dict(zip(panel["gene"], panel["drug"])),
        "max_chunks": max_chunks, "chunk_grid": chunk_grid, "chunk_pos": chunk_pos,
        "embeddings": embeddings, "emb_config": emb_config,
        "ref_rows": ref_rows, "chunk_mask": chunk_mask, "idx": idx, "var": var,
        "Y": samples[LABEL_COLUMNS].to_numpy(dtype=np.float32),
        "samples": samples, "sample_ids": sample_ids, "sample_pos": sample_pos,
        "variants": variants, "chunk_n_variants": chunk_n_variants,
    }


def resolve_split_indices(data: Dict, split_mode: str, holdout_lineage: Optional[str] = None,
                          dev_ratio: float = 0.15, seed: int = 42) -> Dict[str, np.ndarray]:
    """random = split column of samples.tsv; lolo = hold out one lineage; all = every sample is test."""
    samples = data["samples"]
    if split_mode == "all":
        return {"train": np.array([], dtype=int), "dev": np.array([], dtype=int), "test": np.arange(len(samples))}
    if split_mode == "random":
        return {name: np.where(samples["split"].to_numpy() == name)[0] for name in ("train", "dev", "test")}
    if split_mode == "lolo":
        if not holdout_lineage:
            raise ValueError("--holdout_lineage is required for split_mode lolo")
        lineage = samples["lineage"].to_numpy()
        test = np.where(lineage == holdout_lineage)[0]
        if len(test) == 0:
            raise ValueError(f"No samples with lineage {holdout_lineage}. Available: {sorted(set(lineage))}")
        pool = np.where(lineage != holdout_lineage)[0]
        from sklearn.model_selection import train_test_split

        signature = pd.Series(["_".join(map(str, r)) for r in data["Y"][pool].astype(int)])
        stratify = signature if signature.value_counts().min() >= 2 else None
        train, dev = train_test_split(pool, test_size=dev_ratio, random_state=seed, shuffle=True, stratify=stratify)
        return {"train": np.sort(train), "dev": np.sort(dev), "test": test}
    raise ValueError(f"Unknown split_mode: {split_mode}")


# ==========================================================================
# model
# ==========================================================================
class InnaDnabert(nn.Module):
    def __init__(self, emb_dim: int, n_genes: int, max_chunks: int, hidden: int = 128, n_heads: int = 4,
                 dropout: float = 0.3, n_drugs: int = 4, use_gene_level: bool = True,
                 drug_conditioning: bool = True, presence_only: bool = False):
        super().__init__()
        self.n_drugs = n_drugs
        self.use_gene_level = use_gene_level
        self.drug_conditioning = drug_conditioning
        self.presence_only = presence_only
        self.register_buffer("delta_scale", torch.tensor(1.0))

        self.content_norm = nn.LayerNorm(emb_dim)
        self.chunk_proj = nn.Sequential(
            nn.Linear(2 * emb_dim, hidden), nn.GELU(), nn.Dropout(dropout), nn.Linear(hidden, hidden))
        self.presence_emb = nn.Embedding(2, hidden)
        self.chunk_pos = nn.Parameter(torch.randn(n_genes, max_chunks, hidden) * 0.02)
        self.gene_id = nn.Parameter(torch.randn(n_genes, hidden) * 0.02)
        self.chunk_score = nn.Linear(hidden, 1)
        self.key_norm = nn.LayerNorm(hidden)
        # unit-scale queries (keys are LayerNorm-ed): a 0.02 init gives near-zero q.k scores and a flat,
        # uninformative attention map that the optimiser barely moves
        self.drug_queries = nn.Parameter(torch.randn(n_drugs if drug_conditioning else 1, hidden))
        self.query_norm = nn.LayerNorm(hidden)
        self.attention = nn.MultiheadAttention(hidden, n_heads, dropout=dropout, batch_first=True)
        self.heads = nn.ModuleList([
            nn.Sequential(nn.LayerNorm(hidden), nn.Linear(hidden, hidden // 2), nn.GELU(),
                          nn.Dropout(dropout), nn.Linear(hidden // 2, 1))
            for _ in range(n_drugs)
        ])

    def forward(self, x, ref, var, chunk_mask, gene_mask=None):
        """x [B,G,C,D] chunk embeddings, ref [G,C,D], var [B,G,C], chunk_mask [G,C] (True = real chunk),
        gene_mask [B,G] or [G] (True = gene removed, used by LOGO). Returns logits [B,4], attention [B,4,G]."""
        batch, n_genes, n_chunks, _ = x.shape
        if self.presence_only:
            h = self.presence_emb(var.long())
        else:
            delta = (x - ref.unsqueeze(0)) * self.delta_scale
            h = self.chunk_proj(torch.cat([self.content_norm(x), delta], dim=-1))
        h = h + self.chunk_pos.unsqueeze(0)
        valid = chunk_mask.unsqueeze(0).expand(batch, n_genes, n_chunks)
        if gene_mask is not None and gene_mask.dim() == 1:
            gene_mask = gene_mask.unsqueeze(0).expand(batch, n_genes)

        if self.use_gene_level:
            scores = self.chunk_score(h).squeeze(-1).masked_fill(~valid, -1e4)
            weights = torch.softmax(scores, dim=-1)
            keys = self.key_norm((weights.unsqueeze(-1) * h).sum(dim=2) + self.gene_id.unsqueeze(0))
            key_padding = gene_mask if gene_mask is not None else torch.zeros(batch, n_genes, dtype=torch.bool,
                                                                              device=x.device)
        else:
            keys = self.key_norm(h + self.gene_id[None, :, None, :]).reshape(batch, n_genes * n_chunks, -1)
            key_padding = ~valid
            if gene_mask is not None:
                key_padding = key_padding | gene_mask.unsqueeze(-1).expand(batch, n_genes, n_chunks)
            key_padding = key_padding.reshape(batch, n_genes * n_chunks)

        queries = self.query_norm(self.drug_queries).unsqueeze(0).expand(batch, -1, -1)
        context, attention = self.attention(queries, keys, keys, key_padding_mask=key_padding,
                                            need_weights=True, average_attn_weights=True)
        if not self.use_gene_level:
            attention = attention.reshape(batch, -1, n_genes, n_chunks).sum(dim=-1)
        if not self.drug_conditioning:
            context = context.expand(batch, self.n_drugs, -1)
            attention = attention.expand(batch, self.n_drugs, n_genes)
        logits = torch.cat([head(context[:, d]) for d, head in enumerate(self.heads)], dim=-1)
        return logits, attention


def build_model(data: Dict, hidden: int, n_heads: int, dropout: float, use_gene_level: bool,
                drug_conditioning: bool, presence_only: bool) -> InnaDnabert:
    return InnaDnabert(
        emb_dim=data["embeddings"].shape[1], n_genes=len(data["genes"]), max_chunks=data["max_chunks"],
        hidden=hidden, n_heads=n_heads, dropout=dropout, use_gene_level=use_gene_level,
        drug_conditioning=drug_conditioning, presence_only=presence_only)


class TensorBank:
    """Keeps the embedding table and index arrays on the device and builds batches."""

    def __init__(self, data: Dict, device: torch.device):
        self.device = device
        self.E = torch.tensor(data["embeddings"], device=device)
        self.idx = torch.tensor(data["idx"], device=device)
        self.var = torch.tensor(data["var"], device=device)
        self.ref_rows = torch.tensor(data["ref_rows"], device=device)
        self.chunk_mask = torch.tensor(data["chunk_mask"], device=device)
        self.Y = torch.tensor(data["Y"], device=device)
        self.ref = self.E[self.ref_rows]

    def batch(self, sample_idx, idx_override=None, var_override=None):
        sample_idx = torch.as_tensor(sample_idx, device=self.device, dtype=torch.long)
        idx = self.idx[sample_idx] if idx_override is None else idx_override
        var = self.var[sample_idx] if var_override is None else var_override
        return self.E[idx], var, self.Y[sample_idx]


def compute_delta_scale(data: Dict, train_idx: np.ndarray) -> float:
    E, idx, var, ref_rows = data["embeddings"], data["idx"], data["var"], data["ref_rows"]
    s, g, c = np.nonzero(var[train_idx] > 0)
    if len(s) == 0:
        return 1.0
    take = np.random.default_rng(0).choice(len(s), size=min(len(s), 20000), replace=False)
    deltas = E[idx[train_idx][s[take], g[take], c[take]]] - E[ref_rows[g[take], c[take]]]
    std = float(deltas.std())
    return 1.0 / std if std > 0 else 1.0


# ==========================================================================
# inference + metrics
# ==========================================================================
@torch.no_grad()
def predict(model: InnaDnabert, bank: TensorBank, sample_idx: np.ndarray, batch_size: int = 64,
            gene_mask: Optional[torch.Tensor] = None):
    model.eval()
    probs, attns = [], []
    for begin in range(0, len(sample_idx), batch_size):
        part = sample_idx[begin: begin + batch_size]
        x, var, _ = bank.batch(part)
        logits, attention = model(x, bank.ref, var, bank.chunk_mask, gene_mask=gene_mask)
        probs.append(torch.sigmoid(logits).cpu().numpy())
        attns.append(attention.cpu().numpy())
    if not probs:
        return np.zeros((0, len(DRUGS))), np.zeros((0, len(DRUGS), bank.idx.shape[1]))
    return np.vstack(probs), np.concatenate(attns, axis=0)


def safe_auc(y_true: np.ndarray, y_prob: np.ndarray):
    if len(np.unique(y_true)) < 2:
        return np.nan, np.nan
    return roc_auc_score(y_true, y_prob), average_precision_score(y_true, y_prob)


def metrics_table(y_true: np.ndarray, probs: np.ndarray, threshold: float = 0.5) -> pd.DataFrame:
    rows = []
    for d, drug in enumerate(DRUGS):
        t = y_true[:, d].astype(int)
        p = probs[:, d]
        pred = (p >= threshold).astype(int)
        auroc, auprc = safe_auc(t, p)
        tp = int(((pred == 1) & (t == 1)).sum()); tn = int(((pred == 0) & (t == 0)).sum())
        fp = int(((pred == 1) & (t == 0)).sum()); fn = int(((pred == 0) & (t == 1)).sum())
        sens = tp / (tp + fn) if tp + fn else np.nan
        spec = tn / (tn + fp) if tn + fp else np.nan
        prec = tp / (tp + fp) if tp + fp else np.nan
        f1 = 2 * tp / (2 * tp + fp + fn) if (2 * tp + fp + fn) else np.nan
        rows.append({"drug": drug, "AUROC": auroc, "AUPRC": auprc, "threshold": threshold,
                     "accuracy": (tp + tn) / len(t) if len(t) else np.nan, "precision": prec,
                     "recall": sens, "specificity": spec, "f1_score": f1,
                     "support_positive": int(t.sum()), "support_negative": int(len(t) - t.sum())})
    return pd.DataFrame(rows)


def save_prediction_table(sample_ids: List[str], y_true: np.ndarray, probs: np.ndarray, path: Path,
                          threshold: float = 0.5) -> None:
    """Same column layout as evaluate_dnabert_multilabel.py prediction_per_sample.csv (stats_dnabert.py reads both)."""
    table = pd.DataFrame({"sample_id": sample_ids})
    for d, drug in enumerate(DRUGS):
        table[f"probability_{drug}"] = probs[:, d]
        table[f"predicted_label_{drug}"] = (probs[:, d] >= threshold).astype(int)
        table[f"true_label_{drug}"] = y_true[:, d].astype(int)
    table.to_csv(path, index=False)


# ==========================================================================
# interpretability: attention, gene-drug network, LOGO, ISM
# ==========================================================================
def _heatmap(matrix: pd.DataFrame, title: str, path: Path, cmap: str = "viridis", center_zero: bool = False,
             fmt: str = "{:.2f}", cbar_label: str = "") -> None:
    values = matrix.to_numpy(dtype=float)
    fig, ax = plt.subplots(figsize=(1.3 * matrix.shape[1] + 3, 0.38 * matrix.shape[0] + 2))
    if center_zero:
        limit = max(1e-6, np.nanmax(np.abs(values)))
        im = ax.imshow(values, cmap="RdBu_r", vmin=-limit, vmax=limit, aspect="auto")
    else:
        im = ax.imshow(values, cmap=cmap, aspect="auto")
    ax.set_xticks(range(matrix.shape[1]), matrix.columns)
    ax.set_yticks(range(matrix.shape[0]), matrix.index)
    for i in range(values.shape[0]):
        for j in range(values.shape[1]):
            if not np.isnan(values[i, j]):
                ax.text(j, i, fmt.format(values[i, j]), ha="center", va="center", fontsize=7,
                        color="white" if (not center_zero and values[i, j] < np.nanmax(values) * 0.6) else "black")
    fig.colorbar(im, ax=ax, fraction=0.04, pad=0.03).set_label(cbar_label)
    ax.set_title(title)
    fig.tight_layout()
    fig.savefig(path, dpi=200)
    plt.close(fig)


def attention_outputs(data: Dict, sample_idx: np.ndarray, probs: np.ndarray, attn: np.ndarray,
                      out_dir: Path, prefix: str) -> pd.DataFrame:
    genes, gene_drug = data["genes"], data["gene_drug"]
    Y = data["Y"][sample_idx]
    sample_ids = [data["sample_ids"][i] for i in sample_idx]

    long_rows = []
    for k, sid in enumerate(sample_ids):
        for d, drug in enumerate(DRUGS):
            for g, gene in enumerate(genes):
                long_rows.append((sid, drug, gene, float(attn[k, d, g])))
    pd.DataFrame(long_rows, columns=["sample_id", "drug", "gene", "attention"]).to_csv(
        out_dir / f"{prefix}attention_per_sample.csv", index=False)

    mean_all = pd.DataFrame(attn.mean(axis=0).T, index=genes, columns=DRUGS)
    mean_res = pd.DataFrame(index=genes, columns=DRUGS, dtype=float)
    for d, drug in enumerate(DRUGS):
        resistant = Y[:, d] == 1
        mean_res[drug] = attn[resistant, d, :].mean(axis=0) if resistant.any() else np.nan
    mean_all.to_csv(out_dir / f"{prefix}gene_drug_attention_all.csv")
    mean_res.to_csv(out_dir / f"{prefix}gene_drug_attention_resistant.csv")
    _heatmap(mean_res, "Drug-conditioned gene attention (resistant samples)",
             out_dir / f"{prefix}gene_drug_attention_heatmap.png", cbar_label="mean attention")

    # concordance with the known gene-drug panel (WHO catalogue tier genes)
    concord = []
    n_genes = len(genes)
    for drug in DRUGS:
        weights = mean_res[drug].to_numpy(dtype=float)
        expected = np.array([gene_drug.get(g) == drug for g in genes])
        if np.isnan(weights).all() or expected.sum() == 0:
            continue
        ranking = list(pd.Series(weights, index=genes).sort_values(ascending=False).index)
        auc = roc_auc_score(expected.astype(int), weights) if 0 < expected.sum() < n_genes else np.nan
        concord.append({
            "drug": drug, "expected_genes": ";".join(np.array(genes)[expected]),
            "attention_mass_on_expected": float(weights[expected].sum()),
            "uniform_expectation": float(expected.sum() / n_genes),
            "best_rank_of_expected_gene": int(min(ranking.index(g) for g in np.array(genes)[expected]) + 1),
            "top3_genes": ";".join(ranking[:3]),
            "AUC_expected_vs_other": auc,
        })
    concord_df = pd.DataFrame(concord)
    concord_df.to_csv(out_dir / f"{prefix}attention_concordance.csv", index=False)
    return mean_res


@torch.no_grad()
def logo_analysis(model: InnaDnabert, bank: TensorBank, data: Dict, sample_idx: np.ndarray,
                  out_dir: Path, prefix: str, batch_size: int = 64) -> pd.DataFrame:
    """Leave-One-Gene-Out: mask gene g from the drug attention, re-predict, compare with the full model."""
    genes = data["genes"]
    Y = data["Y"][sample_idx]
    base_probs, _ = predict(model, bank, sample_idx, batch_size)
    rows = []
    base = {drug: safe_auc(Y[:, d], base_probs[:, d]) for d, drug in enumerate(DRUGS)}
    for g, gene in enumerate(genes):
        mask = torch.zeros(len(genes), dtype=torch.bool, device=bank.device)
        mask[g] = True
        probs, _ = predict(model, bank, sample_idx, batch_size, gene_mask=mask)
        row = {"ablated_gene": gene, "associated_drug": data["gene_drug"].get(gene, "")}
        for d, drug in enumerate(DRUGS):
            auroc, auprc = safe_auc(Y[:, d], probs[:, d])
            row[f"AUROC_{drug}"] = auroc
            row[f"AUPRC_{drug}"] = auprc
            row[f"delta_AUROC_{drug}"] = auroc - base[drug][0]
            row[f"delta_AUPRC_{drug}"] = auprc - base[drug][1]
            resistant = Y[:, d] == 1
            row[f"mean_delta_prob_resistant_{drug}"] = float((probs[resistant, d] - base_probs[resistant, d]).mean()) \
                if resistant.any() else np.nan
        rows.append(row)
    baseline_row = {"ablated_gene": "NONE (baseline)", "associated_drug": ""}
    for drug in DRUGS:
        baseline_row[f"AUROC_{drug}"], baseline_row[f"AUPRC_{drug}"] = base[drug]
    logo = pd.DataFrame([baseline_row] + rows)
    logo.to_csv(out_dir / f"{prefix}logo_summary.csv", index=False)
    delta = logo.iloc[1:].set_index("ablated_gene")[[f"delta_AUROC_{d}" for d in DRUGS]]
    delta.columns = DRUGS
    _heatmap(delta, "Leave-One-Gene-Out: delta AUROC (masked - full)", out_dir / f"{prefix}logo_heatmap.png",
             center_zero=True, fmt="{:+.3f}", cbar_label="delta AUROC")
    return logo


@torch.no_grad()
def ism_revert_analysis(model: InnaDnabert, bank: TensorBank, data: Dict, sample_idx: np.ndarray,
                        out_dir: Path, prefix: str, batch_size: int = 128, top_n: int = 15) -> pd.DataFrame:
    """In-silico mutagenesis by reversion: for each (sample, variant), restore the reference sequence of
    the chunk(s) holding the variant and record delta = P(actual) - P(reverted) per drug.
    `clean` = the reverted chunks contained only this variant (pure single-variant effect)."""
    variants = data["variants"]
    if variants.empty:
        return pd.DataFrame()
    pos_lookup = data["sample_pos"]
    in_split = {data["sample_ids"][i] for i in sample_idx}
    variants = variants[variants["sample_id"].isin(in_split)].drop_duplicates(["sample_id", "variant_id", "gene"])
    base_probs_all, _ = predict(model, bank, sample_idx, batch_size)
    base_lookup = {data["sample_ids"][i]: base_probs_all[k] for k, i in enumerate(sample_idx)}

    jobs = []
    for row in variants.itertuples():
        chunks = [c for c in str(row.chunk_ids).split(";") if c in data["chunk_pos"]]
        if not chunks:
            continue
        clean = all(data["chunk_n_variants"].get((row.sample_id, c), 1) == 1 for c in chunks)
        jobs.append((row.sample_id, row.variant_id, row.gene, getattr(row, "hgvs_p", ""),
                     getattr(row, "vtype", ""), chunks, clean))

    deltas = np.zeros((len(jobs), len(DRUGS)), dtype=np.float32)
    for begin in range(0, len(jobs), batch_size):
        part = jobs[begin: begin + batch_size]
        s_idx = torch.tensor([pos_lookup[j[0]] for j in part], device=bank.device)
        idx = bank.idx[s_idx].clone()
        var = bank.var[s_idx].clone()
        for k, job in enumerate(part):
            for chunk in job[5]:
                g, c = data["chunk_pos"][chunk]
                idx[k, g, c] = bank.ref_rows[g, c]
                var[k, g, c] = 0.0
        model.eval()
        logits, _ = model(bank.E[idx], bank.ref, var, bank.chunk_mask)
        reverted = torch.sigmoid(logits).cpu().numpy()
        for k, job in enumerate(part):
            deltas[begin + k] = base_lookup[job[0]] - reverted[k]

    per_carrier = pd.DataFrame([{"sample_id": j[0], "variant_id": j[1], "gene": j[2], "hgvs_p": j[3],
                                 "vtype": j[4], "clean": j[6]} for j in jobs])
    for d, drug in enumerate(DRUGS):
        per_carrier[f"delta_{drug}"] = deltas[:, d]
    per_carrier.to_csv(out_dir / f"{prefix}ism_per_carrier.csv", index=False)

    agg = per_carrier.groupby(["variant_id", "gene"], as_index=False).agg(
        hgvs_p=("hgvs_p", "first"), vtype=("vtype", "first"), n_carriers=("sample_id", "nunique"),
        clean_fraction=("clean", "mean"), **{f"delta_{d}": (f"delta_{d}", "mean") for d in DRUGS})
    agg.to_csv(out_dir / f"{prefix}ism_variant_effects.csv", index=False)

    fig, axes = plt.subplots(2, 2, figsize=(16, 12))
    for ax, drug in zip(axes.ravel(), DRUGS):
        top = agg.reindex(agg[f"delta_{drug}"].abs().sort_values(ascending=False).index).head(top_n).iloc[::-1]
        labels = [f"{r.gene}|{r.variant_id} {r.hgvs_p if isinstance(r.hgvs_p, str) else ''} (n={r.n_carriers})"
                  for r in top.itertuples()]
        values = top[f"delta_{drug}"].to_numpy()
        ax.barh(labels, values, color=["#d62728" if v > 0 else "#1f77b4" for v in values])
        ax.axvline(0, color="black", linewidth=1)
        ax.set_title(f"{drug}: ISM (revert to reference)")
        ax.set_xlabel("delta P(resistant) = P(with variant) - P(reverted)")
        ax.tick_params(axis="y", labelsize=7)
    fig.tight_layout()
    fig.savefig(out_dir / f"{prefix}ism_summary_all_drugs.png", dpi=200)
    plt.close(fig)
    return agg


def gene_drug_network(data: Dict, attention_res: pd.DataFrame, logo: Optional[pd.DataFrame],
                      out_dir: Path, prefix: str, top_k: int = 3) -> pd.DataFrame:
    """Gene-drug association network: edge weight = mean attention among resistant samples.
    Edge list is Cytoscape-ready (source=gene, target=drug)."""
    genes, gene_drug = data["genes"], data["gene_drug"]
    attention_res = attention_res.astype(float).fillna(0.0)  # drug without resistant samples in this split
    rows = []
    for drug in DRUGS:
        ranking = attention_res[drug].rank(ascending=False, method="min")
        for gene in genes:
            row = {"source": gene, "target": drug, "attention": float(attention_res.loc[gene, drug]),
                   "rank_in_drug": int(ranking.loc[gene]), "expected_pair": gene_drug.get(gene) == drug}
            if logo is not None:
                match = logo.loc[logo["ablated_gene"] == gene, f"delta_AUROC_{drug}"]
                row["logo_delta_AUROC"] = float(match.iloc[0]) if len(match) else np.nan
            row["in_network_topk"] = row["rank_in_drug"] <= top_k
            rows.append(row)
    edges = pd.DataFrame(rows)
    edges.to_csv(out_dir / f"{prefix}gene_drug_network_edges.csv", index=False)

    shown = edges[edges["in_network_topk"]]
    gene_order = [g for g in genes if g in set(shown["source"])]
    fig, ax = plt.subplots(figsize=(7, max(5, 0.45 * len(gene_order) + 1)))
    gy = {g: i for i, g in enumerate(gene_order[::-1])}
    span = max(1, len(gene_order) - 1)
    dy = {d: span * (1 - i / (len(DRUGS) - 1)) for i, d in enumerate(DRUGS)}
    max_w = max(1e-9, shown["attention"].max())
    for e in shown.itertuples():
        ax.plot([0, 1], [gy[e.source], dy[e.target]], color="#d62728" if e.expected_pair else "#7f7f7f",
                linewidth=0.8 + 5 * e.attention / max_w, alpha=0.75)
    for g, y in gy.items():
        ax.scatter(0, y, s=600, color="#90caf9", zorder=3)
        ax.text(0, y, g, ha="center", va="center", fontsize=8, zorder=4)
    for d, y in dy.items():
        ax.scatter(1, y, s=700, color="#ffb74d", zorder=3)
        ax.text(1, y, d, ha="center", va="center", fontsize=9, fontweight="bold", zorder=4)
    ax.set_xlim(-0.3, 1.3)
    ax.axis("off")
    ax.set_title(f"Gene-drug association network (top-{top_k} attention per drug)\n"
                 "red = known gene-drug pair, width = attention")
    fig.tight_layout()
    fig.savefig(out_dir / f"{prefix}gene_drug_network.png", dpi=200)
    plt.close(fig)
    return edges


def run_full_evaluation(model: InnaDnabert, bank: TensorBank, data: Dict, sample_idx: np.ndarray,
                        out_dir: Path, split_name: str, interpret: bool = True, batch_size: int = 64) -> pd.DataFrame:
    out_dir.mkdir(parents=True, exist_ok=True)
    if len(sample_idx) == 0:
        warnings.warn(f"Split {split_name} is empty; skipped.")
        return pd.DataFrame()
    probs, attn = predict(model, bank, sample_idx, batch_size)
    Y = data["Y"][sample_idx]
    sample_ids = [data["sample_ids"][i] for i in sample_idx]
    save_prediction_table(sample_ids, Y, probs, out_dir / f"prediction_per_sample_{split_name}.csv")
    metrics = metrics_table(Y, probs)
    metrics.to_csv(out_dir / f"metrics_per_drug_{split_name}.csv", index=False)
    print(f"[INFO] {split_name} metrics (threshold 0.5, n={len(sample_idx)}):")
    print(metrics[["drug", "AUROC", "AUPRC", "recall", "specificity", "f1_score",
                   "support_positive", "support_negative"]].to_string(index=False))
    if interpret:
        prefix = f"{split_name}_"
        attention_res = attention_outputs(data, sample_idx, probs, attn, out_dir, prefix)
        logo = logo_analysis(model, bank, data, sample_idx, out_dir, prefix, batch_size)
        ism_revert_analysis(model, bank, data, sample_idx, out_dir, prefix)
        gene_drug_network(data, attention_res, logo, out_dir, prefix)
    return metrics


def save_checkpoint(path: Path, model: InnaDnabert, data: Dict, model_kwargs: Dict, args: Dict) -> None:
    torch.save({
        "state_dict": model.state_dict(), "model_kwargs": model_kwargs,
        "genes": data["genes"], "chunk_grid": data["chunk_grid"].tolist(),
        "emb_dim": int(data["embeddings"].shape[1]), "emb_config": data["emb_config"], "args": args,
    }, path)


def load_checkpoint(path: Path, data: Dict, device: torch.device) -> InnaDnabert:
    checkpoint = torch.load(path, map_location=device, weights_only=False)
    if checkpoint["genes"] != data["genes"] or checkpoint["chunk_grid"] != data["chunk_grid"].tolist():
        raise ValueError("Gene panel / chunk layout of this dataset differs from the checkpoint. "
                         "Preprocess the dataset with the same --promoter_bp/--chunk_bp/--chunk_stride/--genes.")
    if checkpoint["emb_config"].get("encoder_dir") != data["emb_config"].get("encoder_dir"):
        warnings.warn("Embeddings were produced by a different encoder than the checkpoint "
                      f"({data['emb_config'].get('encoder_dir')} vs {checkpoint['emb_config'].get('encoder_dir')}).")
    model = build_model(data, **checkpoint["model_kwargs"]).to(device)
    model.load_state_dict(checkpoint["state_dict"])
    return model


def resolve_device(name: str) -> torch.device:
    if name != "auto":
        return torch.device(name)
    if torch.cuda.is_available():
        return torch.device("cuda")
    if torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")
