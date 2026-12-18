"""Leak-free zero-day anomaly evaluation, calibration, and per-attack recall."""

from __future__ import annotations

from typing import Any

import numpy as np
from sklearn.metrics import (
    average_precision_score,
    brier_score_loss,
    f1_score,
    roc_auc_score,
    roc_curve,
)


def _compute_ece(y_true: np.ndarray, y_prob: np.ndarray, n_bins: int = 10) -> float:
    bins = np.linspace(0.0, 1.0, n_bins + 1)
    ece = 0.0
    n = len(y_true)
    for i in range(n_bins):
        lo, hi = bins[i], bins[i + 1]
        mask = (y_prob >= lo) & (y_prob <= hi if i == n_bins - 1 else y_prob < hi)
        if not np.any(mask):
            continue
        acc = float(y_true[mask].mean())
        conf = float(y_prob[mask].mean())
        ece += (mask.sum() / n) * abs(acc - conf)
    return float(ece)


def _score_to_prob_from_val(val_scores: np.ndarray, test_scores: np.ndarray) -> np.ndarray:
    """Convert raw anomaly scores to calibrated-style [0, 1] probabilities using val Benign stats."""
    mu = float(np.mean(val_scores))
    sigma = float(np.std(val_scores)) + 1e-8
    z = (test_scores - mu) / sigma
    # Center around ~95th percentile (~2 std above benign mean)
    logits = np.clip(z - 2.0, -20.0, 20.0)
    return (1.0 / (1.0 + np.exp(-logits))).astype(np.float32)


def evaluate_zero_day_scores(
    val_scores: np.ndarray,
    test_scores: np.ndarray,
    y_test_binary: np.ndarray,
    y_test_labels: np.ndarray | None = None,
    percentiles: tuple[int, ...] = (95, 98, 99),
) -> dict[str, Any]:
    """Evaluate threshold-independent, fixed-FPR, calibration, and per-attack metrics."""
    roc_auc = float(roc_auc_score(y_test_binary, test_scores))
    pr_auc = float(average_precision_score(y_test_binary, test_scores))

    fpr_curve, tpr_curve, _ = roc_curve(y_test_binary, test_scores)
    recall_at_1pct_fpr = float(np.interp(0.01, fpr_curve, tpr_curve))
    recall_at_5pct_fpr = float(np.interp(0.05, fpr_curve, tpr_curve))

    probs = _score_to_prob_from_val(val_scores, test_scores)
    ece = _compute_ece(y_test_binary, probs)
    brier = float(brier_score_loss(y_test_binary, probs))

    percentile_results: dict[str, dict[str, float]] = {}
    for pct in percentiles:
        tau = float(np.percentile(val_scores, pct))
        preds = (test_scores > tau).astype(np.int64)
        benign_mask = y_test_binary == 0
        attack_mask = y_test_binary == 1
        fpr = float(preds[benign_mask].mean()) if np.any(benign_mask) else 0.0
        recall = float(preds[attack_mask].mean()) if np.any(attack_mask) else 0.0
        macro_f1 = float(f1_score(y_test_binary, preds, average="macro", zero_division=0))
        percentile_results[f"p{pct}"] = {
            "threshold": tau,
            "fpr": fpr,
            "attack_recall": recall,
            "macro_f1": macro_f1,
        }

    per_attack_recall: dict[str, dict[str, float | int]] = {}
    if y_test_labels is not None:
        tau_95 = percentile_results["p95"]["threshold"]
        preds_95 = (test_scores > tau_95).astype(np.int64)
        for lbl in sorted(set(map(str, y_test_labels))):
            if lbl == "Benign":
                continue
            mask = y_test_labels == lbl
            count = int(mask.sum())
            per_attack_recall[lbl] = {
                "count": count,
                "recall_at_p95": float(preds_95[mask].mean()) if count > 0 else 0.0,
            }

    return {
        "roc_auc": roc_auc,
        "pr_auc": pr_auc,
        "recall_at_1pct_fpr": recall_at_1pct_fpr,
        "recall_at_5pct_fpr": recall_at_5pct_fpr,
        "ece": ece,
        "brier_score": brier,
        "thresholds": percentile_results,
        "per_attack_recall_p95": per_attack_recall,
    }

