#!/usr/bin/env python3
"""Evaluate a local DNABERT multi-label resistance model."""

from __future__ import annotations

import argparse
import warnings
from pathlib import Path

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch
from sklearn.metrics import (
    accuracy_score,
    average_precision_score,
    f1_score,
    precision_recall_curve,
    precision_score,
    recall_score,
    roc_auc_score,
    roc_curve,
)
from torch.utils.data import DataLoader, Dataset
from tqdm.auto import tqdm
from transformers import AutoModelForSequenceClassification, AutoTokenizer


DRUGS = ["INH", "RIF", "EMB", "PZA"]
LABEL_COLUMNS = [f"label_{drug}" for drug in DRUGS]
ONE_CLASS_WARNING = "AUROC/AUPRC cannot be computed because only one class is present."


def resolve_data_dir(data_dir: str | Path) -> Path:
    """Resolve user data_dir, with a local fallback to the preprocessing output."""
    candidate = Path(data_dir).expanduser()
    if candidate.exists():
        return candidate

    script_dir = Path(__file__).resolve().parent
    fallback = script_dir.parent / "dnabert_preprocess" / "output"
    if str(data_dir) == "output" and fallback.exists():
        print(f"[INFO] data_dir 'output' not found; using {fallback}")
        return fallback

    raise FileNotFoundError(f"Data directory not found: {candidate}")


def resolve_device(device: str) -> torch.device:
    if device != "auto":
        return torch.device(device)
    if torch.backends.mps.is_available():
        return torch.device("mps")
    if torch.cuda.is_available():
        return torch.device("cuda")
    return torch.device("cpu")


def load_split(data_dir: str | Path, split: str) -> pd.DataFrame:
    data_path = resolve_data_dir(data_dir) / f"{split}.tsv"
    if not data_path.exists():
        raise FileNotFoundError(f"Missing split file: {data_path}")

    df = pd.read_csv(data_path, sep="\t")
    required_columns = ["sequence", *LABEL_COLUMNS]
    missing = [column for column in required_columns if column not in df.columns]
    if missing:
        raise ValueError(f"{data_path} is missing columns: {missing}")

    # sample_id/gene are optional metadata used for per-sample aggregation.
    optional_columns = [column for column in ("sample_id", "gene") if column in df.columns]
    df = df[[*optional_columns, *required_columns]].copy()
    df["sequence"] = df["sequence"].astype(str)
    df[LABEL_COLUMNS] = df[LABEL_COLUMNS].astype(np.float32)
    return df


def aggregate_per_sample(
    sample_ids: list[str] | np.ndarray | pd.Series,
    probabilities: np.ndarray,
    y_true: np.ndarray,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Aggregate window-level predictions to sample level.

    A sample is called resistant to a drug when at least one of its variant
    windows looks resistant, so probabilities are max-pooled per sample. True
    labels are identical for all windows of a sample, so the first is taken.
    Returns (sample_ids, probabilities, true_labels) in sample_id sort order.
    """
    frame = pd.DataFrame({"sample_id": np.asarray(sample_ids)})
    probability_columns = [f"prob_{drug}" for drug in DRUGS]
    true_columns = [f"true_{drug}" for drug in DRUGS]
    for index, drug in enumerate(DRUGS):
        frame[f"prob_{drug}"] = probabilities[:, index]
        frame[f"true_{drug}"] = y_true[:, index]

    grouped = frame.groupby("sample_id", sort=True)
    aggregated_probabilities = grouped[probability_columns].max()
    aggregated_true = grouped[true_columns].first()
    return (
        aggregated_probabilities.index.to_numpy(),
        aggregated_probabilities.to_numpy(),
        aggregated_true.to_numpy(),
    )


def limit_multilabel_dataframe(
    dataframe: pd.DataFrame,
    max_samples: int | None,
    seed: int = 42,
) -> pd.DataFrame:
    """Limit rows while preserving both classes per label when available."""
    if max_samples is None or max_samples >= len(dataframe):
        return dataframe.copy()
    if max_samples <= 0:
        raise ValueError("max_samples must be greater than 0.")

    rng = np.random.default_rng(seed)
    selected_indices: set[int] = set()

    for column in LABEL_COLUMNS:
        values = dataframe[column].astype(int)
        for class_value in (0, 1):
            candidate_indices = dataframe.index[values == class_value].to_numpy()
            if len(candidate_indices) > 0:
                selected_indices.add(int(rng.choice(candidate_indices)))

    selected = dataframe.loc[sorted(selected_indices)]
    if len(selected) >= max_samples:
        return selected.sample(n=max_samples, random_state=seed).reset_index(drop=True)

    remaining_count = max_samples - len(selected)
    remaining = dataframe.drop(index=selected.index)
    filler = remaining.sample(n=remaining_count, random_state=seed) if remaining_count > 0 else remaining.head(0)
    limited = pd.concat([selected, filler], axis=0)
    return limited.sample(frac=1, random_state=seed).reset_index(drop=True)


def sample_multilabel_by_quotas(
    dataframe: pd.DataFrame,
    total_samples: int | None,
    quotas: dict[str, int],
    seed: int = 42,
) -> pd.DataFrame:
    """Select a small multi-label subset that tries to satisfy per-label class quotas."""
    if total_samples is None or total_samples >= len(dataframe):
        return dataframe.copy()
    if total_samples <= 0:
        raise ValueError("total_samples must be greater than 0.")

    rng = np.random.default_rng(seed)
    labels = dataframe[LABEL_COLUMNS].astype(int)
    selected_indices: set[int] = set()
    remaining_indices = set(dataframe.index.tolist())

    def current_counts() -> dict[tuple[str, int], int]:
        if not selected_indices:
            return {(column, class_value): 0 for column in LABEL_COLUMNS for class_value in (0, 1)}
        selected_labels = labels.loc[list(selected_indices)]
        return {
            (column, class_value): int((selected_labels[column] == class_value).sum())
            for column in LABEL_COLUMNS
            for class_value in (0, 1)
        }

    def unmet_counts() -> dict[tuple[str, int], int]:
        counts = current_counts()
        unmet = {}
        for drug in DRUGS:
            column = f"label_{drug}"
            quota = quotas.get(drug, 0)
            for class_value in (0, 1):
                need = quota - counts[(column, class_value)]
                if need > 0:
                    unmet[(column, class_value)] = need
        return unmet

    while len(selected_indices) < total_samples:
        unmet = unmet_counts()
        if not unmet:
            break

        best_score = 0
        best_indices = []
        for row_index in remaining_indices:
            row = labels.loc[row_index]
            score = sum(need for (column, class_value), need in unmet.items() if row[column] == class_value)
            if score > best_score:
                best_score = score
                best_indices = [row_index]
            elif score == best_score and score > 0:
                best_indices.append(row_index)

        if best_score == 0:
            break

        chosen = int(rng.choice(best_indices))
        selected_indices.add(chosen)
        remaining_indices.remove(chosen)

    if len(selected_indices) < total_samples and remaining_indices:
        remaining_needed = total_samples - len(selected_indices)
        filler_count = min(remaining_needed, len(remaining_indices))
        filler = rng.choice(list(remaining_indices), size=filler_count, replace=False)
        selected_indices.update(int(index) for index in filler)

    subset = dataframe.loc[sorted(selected_indices)].sample(frac=1, random_state=seed).reset_index(drop=True)

    unmet = []
    for drug in DRUGS:
        column = f"label_{drug}"
        quota = quotas.get(drug, 0)
        for class_value in (0, 1):
            actual = int((subset[column].astype(int) == class_value).sum())
            if actual < quota:
                unmet.append(f"{drug}={class_value}: requested {quota}, got {actual}")
    if unmet:
        warnings.warn("Could not fully satisfy balanced sample quotas: " + "; ".join(unmet))

    return subset


def label_count_summary(dataframe: pd.DataFrame) -> str:
    parts = []
    for drug in DRUGS:
        column = f"label_{drug}"
        values = dataframe[column].astype(int)
        parts.append(f"{drug}(0={(values == 0).sum()}, 1={(values == 1).sum()})")
    return ", ".join(parts)


class DNABertMultiLabelDataset(Dataset):
    def __init__(self, dataframe: pd.DataFrame, tokenizer, max_seq_length: int):
        self.sequences = dataframe["sequence"].tolist()
        self.labels = dataframe[LABEL_COLUMNS].to_numpy(dtype=np.float32)
        self.tokenizer = tokenizer
        self.max_seq_length = max_seq_length

    def __len__(self) -> int:
        return len(self.sequences)

    def __getitem__(self, index: int) -> dict[str, torch.Tensor]:
        encoded = self.tokenizer(
            self.sequences[index],
            padding="max_length",
            truncation=True,
            max_length=self.max_seq_length,
            return_tensors="pt",
        )
        item = {key: value.squeeze(0) for key, value in encoded.items()}
        item["labels"] = torch.tensor(self.labels[index], dtype=torch.float32)
        return item


def move_batch_to_device(batch: dict[str, torch.Tensor], device: torch.device) -> dict[str, torch.Tensor]:
    return {key: value.to(device) for key, value in batch.items()}


@torch.no_grad()
def run_inference(
    model: torch.nn.Module,
    dataloader: DataLoader,
    device: torch.device,
) -> tuple[np.ndarray, np.ndarray]:
    model.eval()
    all_probabilities: list[np.ndarray] = []
    all_labels: list[np.ndarray] = []

    for batch in tqdm(dataloader, desc="Predict", leave=False):
        batch = move_batch_to_device(batch, device)
        labels = batch.pop("labels")
        logits = model(**batch).logits
        probabilities = torch.sigmoid(logits)

        all_probabilities.append(probabilities.detach().cpu().numpy())
        all_labels.append(labels.detach().cpu().numpy())

    return np.vstack(all_probabilities), np.vstack(all_labels)


def compute_metrics_per_drug(
    y_true: np.ndarray,
    probabilities: np.ndarray,
    threshold: float,
) -> pd.DataFrame:
    rows = []
    predicted = (probabilities >= threshold).astype(int)

    for index, drug in enumerate(DRUGS):
        true_values = y_true[:, index].astype(int)
        prob_values = probabilities[:, index]
        pred_values = predicted[:, index]
        support_positive = int(true_values.sum())
        support_negative = int(len(true_values) - support_positive)

        if len(np.unique(true_values)) < 2:
            warnings.warn(f"{drug}: {ONE_CLASS_WARNING}")
            auroc = np.nan
            auprc = np.nan
        else:
            auroc = roc_auc_score(true_values, prob_values)
            auprc = average_precision_score(true_values, prob_values)

        rows.append(
            {
                "drug": drug,
                "AUROC": auroc,
                "AUPRC": auprc,
                "accuracy": accuracy_score(true_values, pred_values),
                "precision": precision_score(true_values, pred_values, zero_division=0),
                "recall": recall_score(true_values, pred_values, zero_division=0),
                "f1_score": f1_score(true_values, pred_values, zero_division=0),
                "support_positive": support_positive,
                "support_negative": support_negative,
            }
        )

    return pd.DataFrame(rows)


def save_prediction_tables(
    y_true: np.ndarray,
    probabilities: np.ndarray,
    threshold: float,
    output_dir: Path,
) -> None:
    labels = (probabilities >= threshold).astype(int)

    probability_df = pd.DataFrame({"sample_index": np.arange(len(probabilities))})
    label_df = pd.DataFrame({"sample_index": np.arange(len(probabilities))})

    for index, drug in enumerate(DRUGS):
        probability_df[f"probability_{drug}"] = probabilities[:, index]
        probability_df[f"true_label_{drug}"] = y_true[:, index].astype(int)
        label_df[f"predicted_label_{drug}"] = labels[:, index]
        label_df[f"true_label_{drug}"] = y_true[:, index].astype(int)

    probability_df.to_csv(output_dir / "prediction_probabilities.csv", index=False)
    label_df.to_csv(output_dir / "prediction_labels.csv", index=False)


def _write_unavailable_curve(ax, drug: str, curve_type: str) -> None:
    ax.text(0.5, 0.5, ONE_CLASS_WARNING, ha="center", va="center", wrap=True)
    ax.set_title(f"{curve_type} curve {drug}")
    ax.set_axis_off()


def save_individual_curves(y_true: np.ndarray, probabilities: np.ndarray, output_dir: Path) -> None:
    for index, drug in enumerate(DRUGS):
        true_values = y_true[:, index].astype(int)
        prob_values = probabilities[:, index]

        fig, ax = plt.subplots(figsize=(6, 5))
        if len(np.unique(true_values)) < 2:
            _write_unavailable_curve(ax, drug, "ROC")
        else:
            fpr, tpr, _ = roc_curve(true_values, prob_values)
            auroc = roc_auc_score(true_values, prob_values)
            ax.plot(fpr, tpr, label=f"AUROC = {auroc:.4f}")
            ax.plot([0, 1], [0, 1], linestyle="--", color="gray", linewidth=1)
            ax.set_xlabel("False Positive Rate")
            ax.set_ylabel("True Positive Rate")
            ax.set_title(f"ROC curve {drug}")
            ax.legend(loc="lower right")
            ax.grid(alpha=0.3)
        fig.tight_layout()
        fig.savefig(output_dir / f"roc_curve_{drug}.png", dpi=200)
        plt.close(fig)

        fig, ax = plt.subplots(figsize=(6, 5))
        if len(np.unique(true_values)) < 2:
            _write_unavailable_curve(ax, drug, "Precision-Recall")
        else:
            precision, recall, _ = precision_recall_curve(true_values, prob_values)
            auprc = average_precision_score(true_values, prob_values)
            ax.plot(recall, precision, label=f"AUPRC = {auprc:.4f}")
            ax.set_xlabel("Recall")
            ax.set_ylabel("Precision")
            ax.set_title(f"Precision-Recall curve {drug}")
            ax.legend(loc="lower left")
            ax.grid(alpha=0.3)
        fig.tight_layout()
        fig.savefig(output_dir / f"pr_curve_{drug}.png", dpi=200)
        plt.close(fig)


def save_sample_prediction_table(
    sample_ids: np.ndarray,
    y_true: np.ndarray,
    probabilities: np.ndarray,
    threshold: float,
    output_dir: Path,
) -> None:
    table = pd.DataFrame({"sample_id": sample_ids})
    for index, drug in enumerate(DRUGS):
        table[f"probability_{drug}"] = probabilities[:, index]
        table[f"predicted_label_{drug}"] = (probabilities[:, index] >= threshold).astype(int)
        table[f"true_label_{drug}"] = y_true[:, index].astype(int)
    table.to_csv(output_dir / "prediction_per_sample.csv", index=False)


def save_summary_plot(
    metrics: pd.DataFrame,
    y_true: np.ndarray,
    probabilities: np.ndarray,
    output_dir: Path,
    filename: str = "roc_pr_summary.png",
) -> None:
    fig, axes = plt.subplots(1, 2, figsize=(13, 5))
    plotted_any_curve = False

    for index, drug in enumerate(DRUGS):
        true_values = y_true[:, index].astype(int)
        prob_values = probabilities[:, index]
        if len(np.unique(true_values)) < 2:
            continue

        fpr, tpr, _ = roc_curve(true_values, prob_values)
        precision, recall, _ = precision_recall_curve(true_values, prob_values)
        metric_row = metrics.loc[metrics["drug"] == drug].iloc[0]
        axes[0].plot(fpr, tpr, label=f"{drug} AUROC={metric_row['AUROC']:.3f}")
        axes[1].plot(recall, precision, label=f"{drug} AUPRC={metric_row['AUPRC']:.3f}")
        plotted_any_curve = True

    axes[0].plot([0, 1], [0, 1], linestyle="--", color="gray", linewidth=1)
    axes[0].set_title("ROC summary")
    axes[0].set_xlabel("False Positive Rate")
    axes[0].set_ylabel("True Positive Rate")
    axes[0].grid(alpha=0.3)
    axes[0].legend(loc="lower right")

    axes[1].set_title("Precision-Recall summary")
    axes[1].set_xlabel("Recall")
    axes[1].set_ylabel("Precision")
    axes[1].grid(alpha=0.3)
    axes[1].legend(loc="lower left")

    if not plotted_any_curve:
        axes[0].text(0.5, 0.5, ONE_CLASS_WARNING, ha="center", va="center", wrap=True)
        axes[1].text(0.5, 0.5, ONE_CLASS_WARNING, ha="center", va="center", wrap=True)

    fig.tight_layout()
    fig.savefig(output_dir / filename, dpi=200)
    plt.close(fig)


def _safe_feature_name(feature: str, max_chars: int = 70) -> str:
    if len(feature) <= max_chars:
        return feature
    return feature[: max_chars - 3] + "..."


def _is_model_token(token: str, tokenizer) -> bool:
    special_tokens = set(tokenizer.all_special_tokens)
    if token in special_tokens:
        return False
    if token in {"[PAD]", "[CLS]", "[SEP]", "<pad>", "<s>", "</s>"}:
        return False
    return bool(token and token.strip())


def compute_gradient_shap_like_attributions(
    model: torch.nn.Module,
    tokenizer,
    dataframe: pd.DataFrame,
    max_seq_length: int,
    device: torch.device,
    max_samples: int,
) -> tuple[dict[str, list[dict[str, float]]], list[dict[str, int]]]:
    """Compute DNABERT token attributions with gradient x input embeddings.

    This is a SHAP-like local attribution for transformer k-mer tokens. It is
    not TreeSHAP; it is designed to produce comparable per-drug interpretation
    plots without adding a heavy SHAP dependency.
    """
    model.eval()
    sample_df = dataframe.head(max_samples).copy()
    embedding_layer = model.get_input_embeddings()

    per_drug_attributions = {drug: [] for drug in DRUGS}
    per_sample_feature_counts: list[dict[str, int]] = []

    for sample_idx, sequence in enumerate(tqdm(sample_df["sequence"], desc="DNABERT SHAP-like", leave=False)):
        encoded = tokenizer(
            str(sequence),
            padding="max_length",
            truncation=True,
            max_length=max_seq_length,
            return_tensors="pt",
        )

        input_ids = encoded["input_ids"].to(device)
        attention_mask = encoded.get("attention_mask")
        if attention_mask is not None:
            attention_mask = attention_mask.to(device)

        token_type_ids = encoded.get("token_type_ids")
        if token_type_ids is not None:
            token_type_ids = token_type_ids.to(device)

        input_embeddings = embedding_layer(input_ids).detach()
        input_embeddings.requires_grad_(True)

        model_kwargs = {"inputs_embeds": input_embeddings}
        if attention_mask is not None:
            model_kwargs["attention_mask"] = attention_mask
        if token_type_ids is not None:
            model_kwargs["token_type_ids"] = token_type_ids

        outputs = model(**model_kwargs)
        tokens = tokenizer.convert_ids_to_tokens(input_ids.squeeze(0).detach().cpu().tolist())
        if attention_mask is None:
            valid_positions = [idx for idx, token in enumerate(tokens) if _is_model_token(token, tokenizer)]
        else:
            mask_values = attention_mask.squeeze(0).detach().cpu().tolist()
            valid_positions = [
                idx
                for idx, token in enumerate(tokens)
                if mask_values[idx] == 1 and _is_model_token(token, tokenizer)
            ]

        feature_counts: dict[str, int] = {}
        for position in valid_positions:
            token = str(tokens[position])
            feature_counts[token] = feature_counts.get(token, 0) + 1
        per_sample_feature_counts.append(feature_counts)

        for drug_idx, drug in enumerate(DRUGS):
            model.zero_grad(set_to_none=True)
            if input_embeddings.grad is not None:
                input_embeddings.grad.zero_()

            outputs.logits[0, drug_idx].backward(retain_graph=drug_idx < len(DRUGS) - 1)
            token_attribution = (input_embeddings.grad[0] * input_embeddings.detach()[0]).sum(dim=-1)
            token_attribution = token_attribution.detach().cpu().numpy()

            sample_attributions: dict[str, float] = {}
            for position in valid_positions:
                token = str(tokens[position])
                sample_attributions[token] = sample_attributions.get(token, 0.0) + float(token_attribution[position])
            per_drug_attributions[drug].append(sample_attributions)

    return per_drug_attributions, per_sample_feature_counts


def _feature_arrays(
    sample_attributions: list[dict[str, float]],
    sample_feature_counts: list[dict[str, int]],
) -> tuple[list[str], np.ndarray, np.ndarray]:
    features = sorted({feature for sample in sample_attributions for feature in sample})
    shap_values = np.zeros((len(sample_attributions), len(features)), dtype=np.float32)
    feature_values = np.zeros((len(sample_attributions), len(features)), dtype=np.float32)
    feature_to_index = {feature: index for index, feature in enumerate(features)}

    for sample_idx, sample in enumerate(sample_attributions):
        for feature, value in sample.items():
            shap_values[sample_idx, feature_to_index[feature]] = value
    for sample_idx, sample in enumerate(sample_feature_counts):
        for feature, value in sample.items():
            if feature in feature_to_index:
                feature_values[sample_idx, feature_to_index[feature]] = value

    return features, shap_values, feature_values


def _save_shap_bar(
    importance: pd.DataFrame,
    drug: str,
    output_path: Path,
    top_features: int,
) -> None:
    top = importance.head(top_features).iloc[::-1]
    fig_height = max(6, 0.42 * len(top) + 1.8)
    fig, ax = plt.subplots(figsize=(10, fig_height))
    ax.barh(top["feature"], top["mean_abs_shap"], color="#1e88e5")
    ax.set_title(f"SHAP Bar - label_{drug}")
    ax.set_xlabel("mean(|SHAP-like value|) (average impact on model output)")
    ax.grid(axis="x", alpha=0.25)
    fig.tight_layout()
    fig.savefig(output_path, dpi=200)
    plt.close(fig)


def _save_shap_summary(
    features: list[str],
    shap_values: np.ndarray,
    feature_values: np.ndarray,
    importance: pd.DataFrame,
    drug: str,
    output_path: Path,
    top_features: int,
    ax=None,
) -> None:
    own_fig = ax is None
    if own_fig:
        fig, ax = plt.subplots(figsize=(9, max(6, 0.42 * top_features + 1.8)))
    else:
        fig = ax.figure

    feature_to_index = {feature: index for index, feature in enumerate(features)}
    selected_features = [feature for feature in importance.head(top_features)["feature"] if feature in feature_to_index]
    selected_features = selected_features[::-1]
    rng = np.random.default_rng(42)

    all_feature_values = []
    for feature in selected_features:
        all_feature_values.extend(feature_values[:, feature_to_index[feature]].tolist())
    if all_feature_values:
        vmin = float(np.min(all_feature_values))
        vmax = float(np.max(all_feature_values))
    else:
        vmin, vmax = 0.0, 1.0
    if vmin == vmax:
        vmax = vmin + 1.0

    scatter = None
    for y_pos, feature in enumerate(selected_features):
        idx = feature_to_index[feature]
        x_values = shap_values[:, idx]
        c_values = feature_values[:, idx]
        jitter = rng.normal(0, 0.06, size=len(x_values))
        scatter = ax.scatter(
            x_values,
            np.full(len(x_values), y_pos) + jitter,
            c=c_values,
            cmap="coolwarm",
            vmin=vmin,
            vmax=vmax,
            s=16,
            alpha=0.85,
            edgecolors="none",
        )

    ax.axvline(0, color="gray", linewidth=1)
    ax.set_yticks(range(len(selected_features)))
    ax.set_yticklabels([_safe_feature_name(feature) for feature in selected_features], fontsize=8)
    ax.set_xlabel("SHAP-like value (impact on model logit)")
    ax.set_title(f"{drug} SHAP-like Summary")
    ax.grid(axis="x", alpha=0.2)
    ax.grid(axis="y", alpha=0.12)

    if own_fig and scatter is not None:
        colorbar = fig.colorbar(scatter, ax=ax, fraction=0.046, pad=0.04)
        colorbar.set_label("Feature value")
        colorbar.ax.set_yticklabels([])
        colorbar.ax.text(1.8, 1.0, "High", transform=colorbar.ax.transAxes, va="center")
        colorbar.ax.text(1.8, 0.0, "Low", transform=colorbar.ax.transAxes, va="center")
        fig.tight_layout()
        fig.savefig(output_path, dpi=200)
        plt.close(fig)
    elif own_fig:
        fig.tight_layout()
        fig.savefig(output_path, dpi=200)
        plt.close(fig)


def _save_combined_shap_summary(
    shap_payload: dict[str, tuple[list[str], np.ndarray, np.ndarray, pd.DataFrame]],
    output_path: Path,
    top_features: int,
) -> None:
    fig, axes = plt.subplots(2, 2, figsize=(17, 13))
    fig.suptitle("SHAP-like Summary per Drug - DNABERT", fontsize=18)
    scatter_for_colorbar = None

    for ax, drug in zip(axes.ravel(), DRUGS):
        features, shap_values, feature_values, importance = shap_payload[drug]
        _save_shap_summary(
            features,
            shap_values,
            feature_values,
            importance,
            drug,
            output_path,
            top_features,
            ax=ax,
        )
        scatter_for_colorbar = ax.collections[-1] if ax.collections else scatter_for_colorbar

    if scatter_for_colorbar is not None:
        colorbar = fig.colorbar(scatter_for_colorbar, ax=axes.ravel().tolist(), fraction=0.025, pad=0.04)
        colorbar.set_label("Feature value")
        colorbar.ax.set_yticklabels([])
        colorbar.ax.text(1.8, 1.0, "High", transform=colorbar.ax.transAxes, va="center")
        colorbar.ax.text(1.8, 0.0, "Low", transform=colorbar.ax.transAxes, va="center")

    fig.text(
        0.5,
        0.02,
        "Catatan: attribution DNABERT dihitung dengan gradient x input embedding; "
        "merah = k-mer sering muncul, biru = rendah/tidak muncul.",
        ha="center",
        fontsize=10,
    )
    fig.tight_layout(rect=(0, 0.04, 0.92, 0.96))
    fig.savefig(output_path, dpi=200)
    plt.close(fig)


def generate_dnabert_shap_outputs(
    model: torch.nn.Module,
    tokenizer,
    dataframe: pd.DataFrame,
    output_dir: Path,
    max_seq_length: int,
    device: torch.device,
    max_samples: int = 32,
    top_features: int = 20,
) -> None:
    shap_dir = output_dir / "dnabert_shap_output"
    shap_dir.mkdir(parents=True, exist_ok=True)

    n_samples = min(max_samples, len(dataframe))
    if n_samples == 0:
        warnings.warn("Skipping SHAP-like output because the evaluation dataframe is empty.")
        return

    print(f"[INFO] Generating DNABERT SHAP-like outputs for {n_samples} sample(s).")
    per_drug_attributions, per_sample_counts = compute_gradient_shap_like_attributions(
        model=model,
        tokenizer=tokenizer,
        dataframe=dataframe,
        max_seq_length=max_seq_length,
        device=device,
        max_samples=n_samples,
    )

    combined_rows = []
    long_rows = []
    shap_payload = {}

    for drug in DRUGS:
        features, shap_values, feature_values = _feature_arrays(per_drug_attributions[drug], per_sample_counts)
        if not features:
            warnings.warn(f"No token features available for {drug}; skipping SHAP-like plots.")
            continue

        importance = pd.DataFrame(
            {
                "feature": features,
                "mean_abs_shap": np.mean(np.abs(shap_values), axis=0),
                "mean_shap": np.mean(shap_values, axis=0),
                "mean_feature_value": np.mean(feature_values, axis=0),
                "nonzero_samples": np.sum(feature_values > 0, axis=0),
            }
        ).sort_values("mean_abs_shap", ascending=False)

        drug_dir = shap_dir / f"label_{drug}"
        drug_dir.mkdir(parents=True, exist_ok=True)
        importance.to_csv(drug_dir / "shap_importance.csv", index=False)

        top_feature_set = set(importance.head(top_features)["feature"])
        feature_to_index = {feature: index for index, feature in enumerate(features)}
        for sample_idx in range(shap_values.shape[0]):
            for feature in top_feature_set:
                idx = feature_to_index[feature]
                long_rows.append(
                    {
                        "drug": drug,
                        "sample_index": sample_idx,
                        "feature": feature,
                        "shap_like_value": shap_values[sample_idx, idx],
                        "feature_value": feature_values[sample_idx, idx],
                    }
                )

        _save_shap_bar(importance, drug, drug_dir / f"label_{drug}_shap_bar.png", top_features)
        _save_shap_summary(
            features,
            shap_values,
            feature_values,
            importance,
            drug,
            drug_dir / f"label_{drug}_shap_summary.png",
            top_features,
        )

        for _, row in importance.head(top_features).iterrows():
            combined_rows.append({"drug": drug, **row.to_dict()})
        shap_payload[drug] = (features, shap_values, feature_values, importance)

    if combined_rows:
        pd.DataFrame(combined_rows).to_csv(shap_dir / "summary_all_labels.csv", index=False)
    if long_rows:
        pd.DataFrame(long_rows).to_csv(shap_dir / "shap_values_top_features_long.csv", index=False)
    if len(shap_payload) == len(DRUGS):
        _save_combined_shap_summary(
            shap_payload,
            shap_dir / "shap_summary_all_drugs.png",
            min(15, top_features),
        )

    print(f"[INFO] DNABERT SHAP-like files saved to: {shap_dir}")


def load_model_and_tokenizer(model_dir: str | Path, device: torch.device):
    tokenizer = AutoTokenizer.from_pretrained(model_dir, do_lower_case=False)
    model = AutoModelForSequenceClassification.from_pretrained(model_dir)
    model.to(device)
    return model, tokenizer


def evaluate_model(
    model_dir: str | Path,
    data_dir: str | Path,
    output_dir: str | Path,
    split: str = "test",
    max_seq_length: int = 512,
    batch_size: int = 8,
    threshold: float = 0.5,
    device: str = "auto",
    max_samples: int | None = None,
    sample_seed: int = 42,
    balanced_sample_size: int | None = None,
    balance_quotas: dict[str, int] | None = None,
    run_shap: bool = False,
    shap_max_samples: int = 32,
    shap_top_features: int = 20,
) -> pd.DataFrame:
    output_path = Path(output_dir).expanduser()
    output_path.mkdir(parents=True, exist_ok=True)

    torch_device = resolve_device(device)
    print(f"[INFO] Using device: {torch_device}")

    model, tokenizer = load_model_and_tokenizer(model_dir, torch_device)
    dataframe = load_split(data_dir, split)
    if balanced_sample_size is not None:
        dataframe = sample_multilabel_by_quotas(
            dataframe,
            total_samples=balanced_sample_size,
            quotas=balance_quotas or {},
            seed=sample_seed,
        )
        print(f"[INFO] Limited {split} split to {len(dataframe)} balanced rows.")
        print(f"[INFO] {split} label counts: {label_count_summary(dataframe)}")
    elif max_samples is not None:
        dataframe = limit_multilabel_dataframe(dataframe, max_samples, sample_seed)
        print(f"[INFO] Limited {split} split to {len(dataframe)} representative rows.")
        print(f"[INFO] {split} label counts: {label_count_summary(dataframe)}")
    dataset = DNABertMultiLabelDataset(dataframe, tokenizer, max_seq_length)
    dataloader = DataLoader(dataset, batch_size=batch_size, shuffle=False)

    probabilities, true_labels = run_inference(model, dataloader, torch_device)
    metrics = compute_metrics_per_drug(true_labels, probabilities, threshold)

    save_prediction_tables(true_labels, probabilities, threshold, output_path)
    metrics.to_csv(output_path / "metrics_per_drug.csv", index=False)
    save_individual_curves(true_labels, probabilities, output_path)
    save_summary_plot(metrics, true_labels, probabilities, output_path)

    sample_metrics = None
    if "sample_id" in dataframe.columns:
        sample_ids, sample_probabilities, sample_true = aggregate_per_sample(
            dataframe["sample_id"], probabilities, true_labels
        )
        sample_metrics = compute_metrics_per_drug(sample_true, sample_probabilities, threshold)
        sample_metrics.to_csv(output_path / "metrics_per_drug_per_sample.csv", index=False)
        save_sample_prediction_table(sample_ids, sample_true, sample_probabilities, threshold, output_path)
        save_summary_plot(
            sample_metrics,
            sample_true,
            sample_probabilities,
            output_path,
            filename="roc_pr_summary_per_sample.png",
        )
    else:
        warnings.warn(
            "Split file has no sample_id column; per-sample aggregated metrics were skipped. "
            "Re-run the preprocessing script to regenerate splits with sample_id."
        )
    if run_shap:
        generate_dnabert_shap_outputs(
            model=model,
            tokenizer=tokenizer,
            dataframe=dataframe,
            output_dir=output_path,
            max_seq_length=max_seq_length,
            device=torch_device,
            max_samples=shap_max_samples,
            top_features=shap_top_features,
        )

    print(f"[INFO] Evaluation files saved to: {output_path}")
    print("[INFO] Window-level metrics:")
    print(metrics.to_string(index=False))
    if sample_metrics is not None:
        print(f"[INFO] Sample-level metrics (max-pooled over {len(dataframe['sample_id'].unique())} samples):")
        print(sample_metrics.to_string(index=False))
    return metrics


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Evaluate DNABERT multi-label drug resistance model.")
    parser.add_argument("--data_dir", default="output", help="Directory containing train/dev/test TSV files.")
    parser.add_argument("--model_dir", default="dnabert_multilabel_output/best_model", help="Saved model directory.")
    parser.add_argument("--output_dir", default="dnabert_multilabel_output", help="Directory for evaluation outputs.")
    parser.add_argument("--split", default="test", choices=["train", "dev", "test"], help="Split to evaluate.")
    parser.add_argument("--max_seq_length", type=int, default=512)
    parser.add_argument("--batch_size", type=int, default=8)
    parser.add_argument("--threshold", type=float, default=0.5)
    parser.add_argument("--device", default="auto", help="auto, mps, cuda, or cpu.")
    parser.add_argument("--max_samples", type=int, default=None, help="Limit evaluated rows for quick local tests.")
    parser.add_argument("--sample_seed", type=int, default=42, help="Random seed for representative sample limits.")
    parser.add_argument("--balanced_sample_size", type=int, default=None, help="Select a quota-balanced subset.")
    parser.add_argument("--balance_quota_INH", type=int, default=15)
    parser.add_argument("--balance_quota_RIF", type=int, default=15)
    parser.add_argument("--balance_quota_EMB", type=int, default=10)
    parser.add_argument("--balance_quota_PZA", type=int, default=15)
    parser.add_argument("--run_shap", action="store_true", help="Generate DNABERT SHAP-like token attribution plots.")
    parser.add_argument("--shap_max_samples", type=int, default=32, help="Number of evaluated rows used for SHAP-like attribution.")
    parser.add_argument("--shap_top_features", type=int, default=20, help="Top k-mer features shown in SHAP-like plots.")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    evaluate_model(
        model_dir=args.model_dir,
        data_dir=args.data_dir,
        output_dir=args.output_dir,
        split=args.split,
        max_seq_length=args.max_seq_length,
        batch_size=args.batch_size,
        threshold=args.threshold,
        device=args.device,
        max_samples=args.max_samples,
        sample_seed=args.sample_seed,
        balanced_sample_size=args.balanced_sample_size,
        balance_quotas={
            "INH": args.balance_quota_INH,
            "RIF": args.balance_quota_RIF,
            "EMB": args.balance_quota_EMB,
            "PZA": args.balance_quota_PZA,
        },
        run_shap=args.run_shap,
        shap_max_samples=args.shap_max_samples,
        shap_top_features=args.shap_top_features,
    )


if __name__ == "__main__":
    main()
