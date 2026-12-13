#!/usr/bin/env python3
"""Threshold optimisation + statistical CI/significance for DNABERT models (no torch needed).

Works on any per-sample prediction CSV with columns
  sample_id, probability_<DRUG>, true_label_<DRUG>   (DRUG = INH, RIF, EMB, PZA)
which is produced by
  * evaluate_dnabert_multilabel.py   -> prediction_per_sample.csv          (window baseline)
  * train/evaluate_inna_dnabert.py   -> prediction_per_sample_{dev,test}.csv (INNA-DNABERT)

What it computes
  1. Threshold optimisation (point 4): per-drug thresholds chosen on DEV
     (youden, f1, sens90 = highest specificity with sensitivity >= 0.90),
     then applied unchanged to TEST. Threshold 0.5 is kept as reference.
  2. Thresholded metrics on TEST: sensitivity, specificity, PPV, NPV, F1, MCC,
     balanced accuracy, plus multi-label Hamming loss and exact-match ratio.
  3. 95% CI (point 7): bootstrap over samples (joint across drugs) for AUROC,
     AUPRC and every thresholded metric; DeLong CI for AUROC.
  4. Paired significance vs other models (--compare): DeLong test for
     delta AUROC, paired bootstrap CI/p for delta AUPRC, McNemar exact test on
     thresholded calls, Holm correction across the 4 drugs.
  5. Lineage-stratified metrics (point 6a) with DeLong CI and Wilson CI.
  6. Multi-seed summary (--seed_preds): mean, SD, min, max.

Example
  python stats_dnabert.py \
    --model_name INNA-DNABERT \
    --test_pred inna_output/full_seed42/prediction_per_sample_test.csv \
    --dev_pred  inna_output/full_seed42/prediction_per_sample_dev.csv \
    --labels_csv ../dnabert_preprocess/labels/11-meta_labels.csv \
    --compare window_baseline=baseline_eval_test/prediction_per_sample.csv,baseline_eval_dev/prediction_per_sample.csv \
    --compare no_drug_cond=inna_output/abl_no_drug_cond/prediction_per_sample_test.csv,inna_output/abl_no_drug_cond/prediction_per_sample_dev.csv \
    --seed_preds inna_output/full_seed1/prediction_per_sample_test.csv inna_output/full_seed2/prediction_per_sample_test.csv \
    --output_dir stats_inna_full
"""

from __future__ import annotations

import argparse
import re
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy import stats
from sklearn.metrics import average_precision_score, roc_auc_score, roc_curve

DRUGS = ["INH", "RIF", "EMB", "PZA"]
METHODS = ["fixed_0.5", "youden", "f1", "sens90"]


# --------------------------------------------------------------------------
# io
# --------------------------------------------------------------------------
def load_predictions(path: str | Path) -> pd.DataFrame:
    frame = pd.read_csv(path, dtype={"sample_id": str})
    needed = ["sample_id"] + [f"probability_{d}" for d in DRUGS] + [f"true_label_{d}" for d in DRUGS]
    missing = [c for c in needed if c not in frame.columns]
    if missing:
        raise ValueError(f"{path} is missing columns {missing}")
    return frame[needed].drop_duplicates("sample_id").set_index("sample_id").sort_index()


def arrays(frame: pd.DataFrame) -> Tuple[np.ndarray, np.ndarray]:
    probs = frame[[f"probability_{d}" for d in DRUGS]].to_numpy(dtype=float)
    truth = frame[[f"true_label_{d}" for d in DRUGS]].to_numpy(dtype=int)
    return truth, probs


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


# --------------------------------------------------------------------------
# metrics
# --------------------------------------------------------------------------
def safe_auroc(t, p):
    return roc_auc_score(t, p) if len(np.unique(t)) == 2 else np.nan


def safe_auprc(t, p):
    return average_precision_score(t, p) if len(np.unique(t)) == 2 else np.nan


def binary_metrics(t: np.ndarray, pred: np.ndarray) -> Dict[str, float]:
    tp = float(((pred == 1) & (t == 1)).sum()); tn = float(((pred == 0) & (t == 0)).sum())
    fp = float(((pred == 1) & (t == 0)).sum()); fn = float(((pred == 0) & (t == 1)).sum())
    div = lambda a, b: a / b if b else np.nan
    sens, spec = div(tp, tp + fn), div(tn, tn + fp)
    denom = np.sqrt((tp + fp) * (tp + fn) * (tn + fp) * (tn + fn))
    return {
        "sensitivity": sens, "specificity": spec, "PPV": div(tp, tp + fp), "NPV": div(tn, tn + fn),
        "F1": div(2 * tp, 2 * tp + fp + fn), "MCC": div(tp * tn - fp * fn, denom),
        "balanced_accuracy": np.nanmean([sens, spec]) if not (np.isnan(sens) and np.isnan(spec)) else np.nan,
        "accuracy": div(tp + tn, len(t)), "TP": tp, "TN": tn, "FP": fp, "FN": fn,
    }


def choose_thresholds(truth: np.ndarray, probs: np.ndarray) -> Dict[str, np.ndarray]:
    result = {m: np.full(len(DRUGS), 0.5) for m in METHODS}
    for d in range(len(DRUGS)):
        t, p = truth[:, d], probs[:, d]
        if len(np.unique(t)) < 2:
            continue
        fpr, tpr, thr = roc_curve(t, p)
        thr = np.clip(thr, 0.0, 1.0)
        result["youden"][d] = thr[np.argmax(tpr - fpr)]
        ok = np.where(tpr >= 0.90)[0]
        result["sens90"][d] = thr[ok[np.argmin(fpr[ok])]] if len(ok) else thr[-1]
        candidates = np.unique(p)
        f1_scores = [binary_metrics(t, (p >= c).astype(int))["F1"] for c in candidates]
        result["f1"][d] = candidates[int(np.nanargmax(f1_scores))]
    return result


def wilson_ci(successes: float, n: float, z: float = 1.96) -> Tuple[float, float]:
    if n == 0:
        return np.nan, np.nan
    phat = successes / n
    denom = 1 + z ** 2 / n
    centre = (phat + z ** 2 / (2 * n)) / denom
    half = z * np.sqrt(phat * (1 - phat) / n + z ** 2 / (4 * n ** 2)) / denom
    return centre - half, centre + half


# --------------------------------------------------------------------------
# DeLong (Sun & Xu 2014 fast implementation)
# --------------------------------------------------------------------------
def _midrank(x: np.ndarray) -> np.ndarray:
    order = np.argsort(x)
    z = x[order]
    n = len(x)
    ranks = np.zeros(n)
    i = 0
    while i < n:
        j = i
        while j < n and z[j] == z[i]:
            j += 1
        ranks[i:j] = 0.5 * (i + j - 1) + 1
        i = j
    out = np.empty(n)
    out[order] = ranks
    return out


def delong(truth: np.ndarray, predictions: List[np.ndarray]) -> Tuple[np.ndarray, np.ndarray]:
    """Return AUCs [k] and covariance [k, k] for k score vectors on the same samples."""
    truth = np.asarray(truth).astype(int)
    order = np.argsort(-truth, kind="mergesort")  # positives first
    m = int(truth.sum())
    n = len(truth) - m
    preds = np.vstack([np.asarray(p, dtype=float)[order] for p in predictions])
    k = preds.shape[0]
    tx = np.vstack([_midrank(preds[r, :m]) for r in range(k)])
    ty = np.vstack([_midrank(preds[r, m:]) for r in range(k)])
    tz = np.vstack([_midrank(preds[r]) for r in range(k)])
    aucs = tz[:, :m].sum(axis=1) / m / n - (m + 1.0) / 2.0 / n
    v01 = (tz[:, :m] - tx) / n
    v10 = 1.0 - (tz[:, m:] - ty) / m
    cov = np.atleast_2d(np.cov(v01)) / m + np.atleast_2d(np.cov(v10)) / n
    return aucs, cov


def delong_ci(truth, probs, alpha=0.05):
    truth = np.asarray(truth).astype(int)
    if len(np.unique(truth)) < 2:
        return np.nan, np.nan, np.nan
    if min(truth.sum(), len(truth) - truth.sum()) < 2:  # variance undefined with a single case per class
        return float(roc_auc_score(truth, probs)), np.nan, np.nan
    auc, cov = delong(truth, [probs])
    se = np.sqrt(max(cov[0, 0], 0.0))
    z = stats.norm.ppf(1 - alpha / 2)
    return float(auc[0]), float(max(0.0, auc[0] - z * se)), float(min(1.0, auc[0] + z * se))


def delong_test(truth, probs_a, probs_b):
    truth = np.asarray(truth).astype(int)
    if len(np.unique(truth)) < 2 or min(truth.sum(), len(truth) - truth.sum()) < 2:
        return np.nan, np.nan, np.nan
    aucs, cov = delong(truth, [probs_a, probs_b])
    var = cov[0, 0] + cov[1, 1] - 2 * cov[0, 1]
    if var <= 0:
        return float(aucs[0] - aucs[1]), np.nan, 1.0
    z = (aucs[0] - aucs[1]) / np.sqrt(var)
    return float(aucs[0] - aucs[1]), float(z), float(2 * stats.norm.sf(abs(z)))


def holm(pvalues: List[float]) -> List[float]:
    p = np.array([np.nan if v is None else v for v in pvalues], dtype=float)
    valid = ~np.isnan(p)
    adjusted = np.full_like(p, np.nan)
    if valid.sum() == 0:
        return adjusted.tolist()
    idx = np.where(valid)[0]
    order = idx[np.argsort(p[idx])]
    m = len(order)
    running = 0.0
    for rank, i in enumerate(order):
        running = max(running, min(1.0, (m - rank) * p[i]))
        adjusted[i] = running
    return adjusted.tolist()


# --------------------------------------------------------------------------
# bootstrap
# --------------------------------------------------------------------------
def bootstrap_metrics(truth, probs, thresholds: Dict[str, np.ndarray], n_boot: int, rng) -> pd.DataFrame:
    n = len(truth)
    rows = []
    for b in range(n_boot):
        sample = rng.integers(0, n, n)
        t_b, p_b = truth[sample], probs[sample]
        for d, drug in enumerate(DRUGS):
            row = {"boot": b, "drug": drug, "AUROC": safe_auroc(t_b[:, d], p_b[:, d]),
                   "AUPRC": safe_auprc(t_b[:, d], p_b[:, d])}
            for method, thr in thresholds.items():
                bm = binary_metrics(t_b[:, d], (p_b[:, d] >= thr[d]).astype(int))
                for key in ("sensitivity", "specificity", "PPV", "NPV", "F1", "MCC", "balanced_accuracy"):
                    row[f"{method}|{key}"] = bm[key]
            rows.append(row)
        for method, thr in thresholds.items():
            calls = (p_b >= thr[None, :]).astype(int)
            rows.append({"boot": b, "drug": "ALL", f"{method}|hamming_loss": float((calls != t_b).mean()),
                         f"{method}|exact_match": float((calls == t_b).all(axis=1).mean())})
    return pd.DataFrame(rows)


def ci(series: pd.Series) -> Tuple[float, float]:
    values = series.dropna().to_numpy()
    if len(values) < 10:
        return np.nan, np.nan
    return float(np.percentile(values, 2.5)), float(np.percentile(values, 97.5))


# --------------------------------------------------------------------------
# main
# --------------------------------------------------------------------------
def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Threshold optimisation and statistical CI/significance.")
    parser.add_argument("--test_pred", required=True)
    parser.add_argument("--dev_pred", default=None, help="Dev predictions for threshold optimisation.")
    parser.add_argument("--model_name", default="model")
    parser.add_argument("--labels_csv", default=None, help="CSV with sample_id + lineage (11-meta_labels.csv).")
    parser.add_argument("--compare", action="append", default=[],
                        help="NAME=TEST_CSV[,DEV_CSV] other model on the same test samples (repeatable).")
    parser.add_argument("--seed_preds", nargs="*", default=[], help="Test prediction CSVs of extra seeds.")
    parser.add_argument("--primary_method", choices=METHODS, default="youden",
                        help="Threshold method used for lineage tables and McNemar.")
    parser.add_argument("--n_boot", type=int, default=2000)
    parser.add_argument("--min_lineage_n", type=int, default=20)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--output_dir", required=True)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    out = Path(args.output_dir)
    out.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(args.seed)
    report: List[str] = [f"Statistical report: {args.model_name}", "=" * 60]

    test = load_predictions(args.test_pred)
    truth, probs = arrays(test)
    report.append(f"test samples: {len(test)}")

    # ---------------- 1. thresholds (dev) ----------------
    if args.dev_pred:
        dev = load_predictions(args.dev_pred)
        overlap = set(dev.index) & set(test.index)
        if overlap:
            print(f"[WARN] {len(overlap)} samples appear in both dev and test predictions.")
        thresholds = choose_thresholds(*arrays(dev))
        report.append(f"thresholds optimised on dev ({len(dev)} samples)")
    else:
        thresholds = {m: np.full(len(DRUGS), 0.5) for m in METHODS}
        print("[WARN] --dev_pred not given: every method falls back to threshold 0.5.")
        report.append("WARNING: no dev predictions, thresholds fixed at 0.5")
    thr_table = pd.DataFrame(thresholds, index=DRUGS).T
    thr_table.index.name = "method"
    thr_table.to_csv(out / "thresholds.csv")

    # ---------------- 2+3. point estimates + bootstrap CI ----------------
    print(f"[INFO] Bootstrapping {args.n_boot} replicates...")
    boot = bootstrap_metrics(truth, probs, thresholds, args.n_boot, rng)
    boot.to_csv(out / "bootstrap_replicates.csv.gz", index=False, compression="gzip")

    auc_rows = []
    for d, drug in enumerate(DRUGS):
        b = boot[boot["drug"] == drug]
        auc, dl_lo, dl_hi = delong_ci(truth[:, d], probs[:, d])
        lo, hi = ci(b["AUROC"])
        plo, phi = ci(b["AUPRC"])
        auc_rows.append({"drug": drug, "n": len(truth), "n_pos": int(truth[:, d].sum()),
                         "AUROC": safe_auroc(truth[:, d], probs[:, d]), "AUROC_boot_lo": lo, "AUROC_boot_hi": hi,
                         "AUROC_delong_lo": dl_lo, "AUROC_delong_hi": dl_hi,
                         "AUPRC": safe_auprc(truth[:, d], probs[:, d]), "AUPRC_boot_lo": plo, "AUPRC_boot_hi": phi,
                         "prevalence": float(truth[:, d].mean())})
    auc_df = pd.DataFrame(auc_rows)
    auc_df.to_csv(out / "auc_ci.csv", index=False)

    thr_rows = []
    for method, thr in thresholds.items():
        for d, drug in enumerate(DRUGS):
            point = binary_metrics(truth[:, d], (probs[:, d] >= thr[d]).astype(int))
            b = boot[boot["drug"] == drug]
            row = {"method": method, "drug": drug, "threshold": thr[d]}
            for key in ("sensitivity", "specificity", "PPV", "NPV", "F1", "MCC", "balanced_accuracy"):
                lo, hi = ci(b[f"{method}|{key}"])
                row[key] = point[key]
                row[f"{key}_lo"] = lo
                row[f"{key}_hi"] = hi
            row.update({k: point[k] for k in ("TP", "TN", "FP", "FN")})
            thr_rows.append(row)
        calls = (probs >= thr[None, :]).astype(int)
        b_all = boot[boot["drug"] == "ALL"]
        for key, value in (("hamming_loss", float((calls != truth).mean())),
                           ("exact_match", float((calls == truth).all(axis=1).mean()))):
            lo, hi = ci(b_all[f"{method}|{key}"])
            thr_rows.append({"method": method, "drug": "ALL", "threshold": np.nan, key: value,
                             f"{key}_lo": lo, f"{key}_hi": hi})
    thr_df = pd.DataFrame(thr_rows)
    thr_df.to_csv(out / "thresholded_metrics_ci.csv", index=False)

    report.append("\nAUROC / AUPRC with 95% CI (bootstrap; DeLong for AUROC):")
    for r in auc_df.itertuples():
        report.append(f"  {r.drug}: AUROC {r.AUROC:.3f} [{r.AUROC_boot_lo:.3f}, {r.AUROC_boot_hi:.3f}] "
                      f"(DeLong [{r.AUROC_delong_lo:.3f}, {r.AUROC_delong_hi:.3f}])  "
                      f"AUPRC {r.AUPRC:.3f} [{r.AUPRC_boot_lo:.3f}, {r.AUPRC_boot_hi:.3f}]  "
                      f"prevalence {r.prevalence:.2f}")
    report.append(f"\nThresholded metrics (test) per method, see thresholded_metrics_ci.csv. Primary method: "
                  f"{args.primary_method}")
    for r in thr_df[(thr_df["method"] == args.primary_method) & (thr_df["drug"] != "ALL")].itertuples():
        report.append(f"  {r.drug}: thr {r.threshold:.3f} sens {r.sensitivity:.3f} [{r.sensitivity_lo:.3f}, "
                      f"{r.sensitivity_hi:.3f}] spec {r.specificity:.3f} [{r.specificity_lo:.3f}, "
                      f"{r.specificity_hi:.3f}] F1 {r.F1:.3f} MCC {r.MCC:.3f}")
    for method in METHODS:
        h = thr_df[(thr_df["method"] == method) & (thr_df["drug"] == "ALL")].iloc[0]
        report.append(f"  Hamming loss ({method}): {h['hamming_loss']:.4f} "
                      f"[{h['hamming_loss_lo']:.4f}, {h['hamming_loss_hi']:.4f}]")

    # ---------------- 4. paired comparisons ----------------
    comp_rows = []
    forest = [(args.model_name, auc_df)]
    for spec in args.compare:
        name, paths = spec.split("=", 1)
        test_path, *dev_path = paths.split(",")
        other = load_predictions(test_path)
        common = test.index.intersection(other.index)
        if len(common) < len(test.index) or len(common) < len(other.index):
            print(f"[WARN] {name}: comparing on the {len(common)} shared samples "
                  f"(main {len(test)}, other {len(other)}).")
        t_main, p_main = arrays(test.loc[common])
        t_other, p_other = arrays(other.loc[common])
        if not np.array_equal(t_main, t_other):
            print(f"[WARN] {name}: true labels differ on some shared samples; using the main model labels.")
        other_thr = choose_thresholds(*arrays(load_predictions(dev_path[0]))) if dev_path else \
            {m: np.full(len(DRUGS), 0.5) for m in METHODS}
        sample_boot = rng.integers(0, len(common), (args.n_boot, len(common)))
        drug_rows = []
        for d, drug in enumerate(DRUGS):
            t = t_main[:, d]
            delta_auc, z, p_delong = delong_test(t, p_main[:, d], p_other[:, d])
            deltas_pr = []
            for sample in sample_boot:
                if len(np.unique(t[sample])) == 2:
                    deltas_pr.append(average_precision_score(t[sample], p_main[sample, d])
                                     - average_precision_score(t[sample], p_other[sample, d]))
            deltas_pr = np.array(deltas_pr)
            p_boot = float(min(1.0, 2 * min((deltas_pr <= 0).mean(), (deltas_pr >= 0).mean()))) \
                if len(deltas_pr) else np.nan
            call_main = (p_main[:, d] >= thresholds[args.primary_method][d]).astype(int)
            call_other = (p_other[:, d] >= other_thr[args.primary_method][d]).astype(int)
            only_main = int(((call_main == t) & (call_other != t)).sum())
            only_other = int(((call_main != t) & (call_other == t)).sum())
            p_mcnemar = float(stats.binomtest(min(only_main, only_other), only_main + only_other, 0.5).pvalue) \
                if only_main + only_other > 0 else 1.0
            drug_rows.append({
                "comparison": f"{args.model_name} vs {name}", "drug": drug, "n": len(common),
                "AUROC_main": safe_auroc(t, p_main[:, d]), "AUROC_other": safe_auroc(t, p_other[:, d]),
                "delta_AUROC": delta_auc, "delong_z": z, "delong_p": p_delong,
                "AUPRC_main": safe_auprc(t, p_main[:, d]), "AUPRC_other": safe_auprc(t, p_other[:, d]),
                "delta_AUPRC": safe_auprc(t, p_main[:, d]) - safe_auprc(t, p_other[:, d]),
                "delta_AUPRC_lo": float(np.percentile(deltas_pr, 2.5)) if len(deltas_pr) else np.nan,
                "delta_AUPRC_hi": float(np.percentile(deltas_pr, 97.5)) if len(deltas_pr) else np.nan,
                "delta_AUPRC_boot_p": p_boot,
                "mcnemar_only_main_correct": only_main, "mcnemar_only_other_correct": only_other,
                "mcnemar_p": p_mcnemar,
            })
        for key in ("delong_p", "delta_AUPRC_boot_p", "mcnemar_p"):
            adjusted = holm([r[key] for r in drug_rows])
            for r, value in zip(drug_rows, adjusted):
                r[f"{key}_holm"] = value
        comp_rows.extend(drug_rows)
        other_auc = pd.DataFrame([{"drug": drug, "AUROC": r["AUROC_other"],
                                   **dict(zip(("AUROC_boot_lo", "AUROC_boot_hi"),
                                              delong_ci(t_main[:, d], p_other[:, d])[1:]))}
                                  for d, (drug, r) in enumerate(zip(DRUGS, drug_rows))])
        forest.append((name, other_auc))
    if comp_rows:
        comp_df = pd.DataFrame(comp_rows)
        comp_df.to_csv(out / "paired_comparisons.csv", index=False)
        report.append("\nPaired comparisons (DeLong for AUROC, Holm-adjusted p):")
        for r in comp_df.itertuples():
            report.append(f"  {r.comparison} | {r.drug}: dAUROC {r.delta_AUROC:+.3f} p={r.delong_p_holm:.4f} | "
                          f"dAUPRC {r.delta_AUPRC:+.3f} [{r.delta_AUPRC_lo:+.3f}, {r.delta_AUPRC_hi:+.3f}] "
                          f"p={r.delta_AUPRC_boot_p_holm:.4f} | McNemar p={r.mcnemar_p_holm:.4f}")

    # ---------------- 5. lineage-stratified ----------------
    if args.labels_csv:
        labels = pd.read_csv(args.labels_csv, dtype={"sample_id": str})
        if "lineage" in labels.columns:
            lineage = labels.drop_duplicates("sample_id").set_index("sample_id")["lineage"].map(normalize_lineage)
            groups = lineage.reindex(test.index).fillna("unknown")
            lin_rows = []
            thr = thresholds[args.primary_method]
            for group in sorted(groups.unique()):
                mask = (groups == group).to_numpy()
                for d, drug in enumerate(DRUGS):
                    t, p = truth[mask, d], probs[mask, d]
                    auc, lo, hi = delong_ci(t, p) if mask.sum() >= args.min_lineage_n else (np.nan, np.nan, np.nan)
                    bm = binary_metrics(t, (p >= thr[d]).astype(int))
                    s_lo, s_hi = wilson_ci(bm["TP"], bm["TP"] + bm["FN"])
                    c_lo, c_hi = wilson_ci(bm["TN"], bm["TN"] + bm["FP"])
                    lin_rows.append({"lineage": group, "drug": drug, "n": int(mask.sum()), "n_pos": int(t.sum()),
                                     "AUROC": auc, "AUROC_lo": lo, "AUROC_hi": hi,
                                     "sensitivity": bm["sensitivity"], "sens_lo": s_lo, "sens_hi": s_hi,
                                     "specificity": bm["specificity"], "spec_lo": c_lo, "spec_hi": c_hi,
                                     "threshold_method": args.primary_method})
            lin_df = pd.DataFrame(lin_rows)
            lin_df.to_csv(out / "lineage_stratified_metrics.csv", index=False)
            report.append(f"\nLineage-stratified AUROC (DeLong 95% CI, groups with n >= {args.min_lineage_n}):")
            for r in lin_df.dropna(subset=["AUROC"]).itertuples():
                report.append(f"  {r.lineage:7s} {r.drug}: n={r.n} pos={r.n_pos} AUROC {r.AUROC:.3f} "
                              f"[{r.AUROC_lo:.3f}, {r.AUROC_hi:.3f}] sens {r.sensitivity:.3f} spec {r.specificity:.3f}")
        else:
            print("[WARN] labels_csv has no lineage column; lineage-stratified metrics skipped.")

    # ---------------- 6. multi-seed ----------------
    if args.seed_preds:
        seed_rows = []
        for path in [args.test_pred, *args.seed_preds]:
            t_s, p_s = arrays(load_predictions(path))
            for d, drug in enumerate(DRUGS):
                seed_rows.append({"run": path, "drug": drug, "AUROC": safe_auroc(t_s[:, d], p_s[:, d]),
                                  "AUPRC": safe_auprc(t_s[:, d], p_s[:, d])})
        seed_df = pd.DataFrame(seed_rows)
        summary = seed_df.groupby("drug")[["AUROC", "AUPRC"]].agg(["mean", "std", "min", "max", "count"])
        summary = summary.reindex(DRUGS)
        seed_df.to_csv(out / "seed_runs.csv", index=False)
        summary.to_csv(out / "seed_summary.csv")
        report.append(f"\nMulti-seed summary ({len(args.seed_preds) + 1} runs): mean +- SD")
        for drug in DRUGS:
            report.append(f"  {drug}: AUROC {summary.loc[drug, ('AUROC', 'mean')]:.3f} +- "
                          f"{summary.loc[drug, ('AUROC', 'std')]:.3f}  AUPRC {summary.loc[drug, ('AUPRC', 'mean')]:.3f}"
                          f" +- {summary.loc[drug, ('AUPRC', 'std')]:.3f}")

    # ---------------- forest plot ----------------
    fig, ax = plt.subplots(figsize=(8, 1.1 * len(DRUGS) * max(1, len(forest)) * 0.45 + 2))
    y, labels_y, ticks = 0.0, [], []
    colors = plt.cm.tab10.colors
    for d, drug in enumerate(DRUGS):
        for k, (name, frame) in enumerate(forest):
            row = frame[frame["drug"] == drug].iloc[0]
            auc_value, lo, hi = row["AUROC"], row["AUROC_boot_lo"], row["AUROC_boot_hi"]
            if not np.isnan(auc_value):
                # percentile bootstrap CI can exclude the point estimate in small groups: clip at 0
                xerr = None if (np.isnan(lo) or np.isnan(hi)) else [[max(0.0, auc_value - lo)],
                                                                     [max(0.0, hi - auc_value)]]
                ax.errorbar(auc_value, y, xerr=xerr, fmt="o", color=colors[k % 10], capsize=3,
                            label=name if d == 0 else None)
            labels_y.append(f"{drug} | {name}")
            ticks.append(y)
            y += 1
        y += 0.6
    ax.axvline(0.5, color="gray", linestyle="--", linewidth=1)
    ax.set_xlabel("AUROC with 95% CI")
    ax.set_yticks(ticks)
    ax.set_yticklabels(labels_y, fontsize=8)
    ax.invert_yaxis()
    ax.legend(loc="lower left", fontsize=8)
    ax.grid(axis="x", alpha=0.3)
    fig.tight_layout()
    fig.savefig(out / "auroc_forest_plot.png", dpi=200)
    plt.close(fig)

    (out / "summary.txt").write_text("\n".join(report) + "\n", encoding="utf-8")
    print("\n".join(report))
    print(f"[INFO] Stats saved to: {out}")


if __name__ == "__main__":
    main()
