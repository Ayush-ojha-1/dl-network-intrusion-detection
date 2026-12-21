"""Stage-2 leak-free unsupervised stacking models fit strictly on Benign validation outputs."""

from __future__ import annotations

import time
from typing import Any

import numpy as np
from sklearn.ensemble import IsolationForest


def _fit_val_zscore_params(val_scores_dict: dict[str, np.ndarray]) -> dict[str, tuple[float, float]]:
    params: dict[str, tuple[float, float]] = {}
    for name, sc in val_scores_dict.items():
        mu = float(np.mean(sc))
        sigma = float(np.std(sc)) + 1e-8
        params[name] = (mu, sigma)
    return params


def _apply_zscore(
    scores_dict: dict[str, np.ndarray],
    params: dict[str, tuple[float, float]],
    clip: float = 20.0,
) -> np.ndarray:
    cols = []
    for name in sorted(params.keys()):
        mu, sigma = params[name]
        z = (scores_dict[name] - mu) / sigma
        cols.append(np.clip(z, -clip, clip).astype(np.float32))
    return np.column_stack(cols)


def _compute_ecdf_scores(ref_sorted: np.ndarray, query: np.ndarray) -> np.ndarray:
    """Map query scores into [0, 1] empirical CDF percentiles relative to Benign ref_sorted."""
    idx = np.searchsorted(ref_sorted, query, side="right")
    return (idx / max(len(ref_sorted), 1)).astype(np.float32)


def run_score_fusion_stackers(
    val_scores_dict: dict[str, np.ndarray],
    test_scores_dict: dict[str, np.ndarray],
) -> dict[str, dict[str, Any]]:
    """Build non-parametric score-level ensembles (mean_zscore, max_zscore, rank_mean)."""
    results: dict[str, dict[str, Any]] = {}

    # 1. Z-score standardization fit strictly on Benign val
    t0 = time.perf_counter()
    z_params = _fit_val_zscore_params(val_scores_dict)
    Z_val = _apply_zscore(val_scores_dict, z_params)
    Z_test = _apply_zscore(test_scores_dict, z_params)
    t_z = (time.perf_counter() - t0) * 1000.0 / max(len(Z_test) / 1000.0, 1e-9)

    results["mean_zscore"] = {
        "val_scores": Z_val.mean(axis=1).astype(np.float32),
        "test_scores": Z_test.mean(axis=1).astype(np.float32),
        "latency_ms_per_1k_flows": float(t_z),
        "models_used": sorted(z_params.keys()),
    }
    results["max_zscore"] = {
        "val_scores": Z_val.max(axis=1).astype(np.float32),
        "test_scores": Z_test.max(axis=1).astype(np.float32),
        "latency_ms_per_1k_flows": float(t_z),
        "models_used": sorted(z_params.keys()),
    }

    # 2. Scale-free Benign-percentile rank (ECDF) average
    t0 = time.perf_counter()
    rank_val_cols = []
    rank_test_cols = []
    for name in sorted(val_scores_dict.keys()):
        ref_sorted = np.sort(val_scores_dict[name])
        rank_val_cols.append(_compute_ecdf_scores(ref_sorted, val_scores_dict[name]))
        rank_test_cols.append(_compute_ecdf_scores(ref_sorted, test_scores_dict[name]))
    R_val = np.column_stack(rank_val_cols)
    R_test = np.column_stack(rank_test_cols)
    t_r = (time.perf_counter() - t0) * 1000.0 / max(len(R_test) / 1000.0, 1e-9)

    results["rank_mean"] = {
        "val_scores": R_val.mean(axis=1).astype(np.float32),
        "test_scores": R_test.mean(axis=1).astype(np.float32),
        "latency_ms_per_1k_flows": float(t_r),
        "models_used": sorted(val_scores_dict.keys()),
    }
    return results


def _build_fused_representation(
    scores_dict: dict[str, np.ndarray],
    latents_dict: dict[str, np.ndarray],
    z_params: dict[str, tuple[float, float]],
    latent_stats: dict[str, tuple[np.ndarray, np.ndarray]],
    clip: float = 10.0,
) -> np.ndarray:
    """Concatenate standardized Stage-1 anomaly scores + standardized neural latent embeddings."""
    parts: list[np.ndarray] = [_apply_zscore(scores_dict, z_params, clip=clip)]
    for name in sorted(latents_dict.keys()):
        mu, sigma = latent_stats[name]
        z_lat = np.clip((latents_dict[name] - mu) / sigma, -clip, clip).astype(np.float32)
        parts.append(z_lat)
    return np.hstack(parts).astype(np.float32)


def run_latent_stackers(
    val_scores_dict: dict[str, np.ndarray],
    test_scores_dict: dict[str, np.ndarray],
    val_latents_dict: dict[str, np.ndarray],
    test_latents_dict: dict[str, np.ndarray],
    seed: int = 42,
    iforest_estimators: int = 150,
    max_fit_rows: int = 100_000,
) -> dict[str, dict[str, Any]]:
    """Build feature-level stackers (latent_iforest & latent_mahalanobis) on Benign val."""
    z_params = _fit_val_zscore_params(val_scores_dict)
    latent_stats: dict[str, tuple[np.ndarray, np.ndarray]] = {}
    for name, lat in val_latents_dict.items():
        mu = lat.mean(axis=0).astype(np.float32)
        sigma = (lat.std(axis=0) + 1e-6).astype(np.float32)
        latent_stats[name] = (mu, sigma)

    F_val = _build_fused_representation(val_scores_dict, val_latents_dict, z_params, latent_stats)
    F_test = _build_fused_representation(test_scores_dict, test_latents_dict, z_params, latent_stats)

    if len(F_val) > max_fit_rows:
        rng = np.random.default_rng(seed)
        fit_idx = rng.choice(len(F_val), size=max_fit_rows, replace=False)
        F_fit = F_val[fit_idx]
    else:
        F_fit = F_val

    results: dict[str, dict[str, Any]] = {}

    # 1. Latent-space IsolationForest
    t0 = time.perf_counter()
    iso = IsolationForest(
        n_estimators=iforest_estimators,
        max_samples=min(2048, len(F_fit)),
        random_state=seed,
        n_jobs=-1,
    )
    iso.fit(F_fit)
    val_iso = -iso.decision_function(F_val).astype(np.float32)
    test_parts = []
    batch_size = 100_000
    for i in range(0, len(F_test), batch_size):
        test_parts.append(-iso.decision_function(F_test[i : i + batch_size]).astype(np.float32))
    test_iso = np.concatenate(test_parts, axis=0)
    t_iso = (time.perf_counter() - t0) * 1000.0 / max(len(F_test) / 1000.0, 1e-9)

    results["latent_iforest"] = {
        "val_scores": val_iso,
        "test_scores": test_iso,
        "latency_ms_per_1k_flows": float(t_iso),
        "fused_dim": int(F_val.shape[1]),
        "models_used": sorted(val_scores_dict.keys()),
    }

    # 2. Regularized Mahalanobis distance on fused Benign representations
    t0 = time.perf_counter()
    mu_m = F_fit.mean(axis=0, keepdims=True).astype(np.float64)
    centered_fit = (F_fit.astype(np.float64) - mu_m)
    cov = (centered_fit.T @ centered_fit) / max(len(F_fit) - 1, 1)
    # Ledoit-style diagonal shrinkage for numerical stability
    reg = 1e-3 * float(np.trace(cov) / max(cov.shape[0], 1)) + 1e-6
    cov_reg = cov + reg * np.eye(cov.shape[0], dtype=np.float64)
    prec = np.linalg.inv(cov_reg).astype(np.float32)
    mu_f32 = mu_m.astype(np.float32)

    def _mahal(X: np.ndarray) -> np.ndarray:
        out = np.empty(len(X), dtype=np.float32)
        for i in range(0, len(X), batch_size):
            diff = X[i : i + batch_size] - mu_f32
            dist_sq = np.einsum("ij,jk,ik->i", diff, prec, diff)
            out[i : i + batch_size] = np.sqrt(np.maximum(dist_sq, 0.0))
        return out

    val_mahal = _mahal(F_val)
    test_mahal = _mahal(F_test)
    t_mahal = (time.perf_counter() - t0) * 1000.0 / max(len(F_test) / 1000.0, 1e-9)

    results["latent_mahalanobis"] = {
        "val_scores": val_mahal,
        "test_scores": test_mahal,
        "latency_ms_per_1k_flows": float(t_mahal),
        "fused_dim": int(F_val.shape[1]),
        "models_used": sorted(val_scores_dict.keys()),
    }

    return results


FINAL_STACK_COMPONENTS = ("mean_zscore", "rank_mean", "latent_iforest", "latent_mahalanobis")


def run_final_stacked_nids(
    stage2_outputs: dict[str, dict[str, Any]],
    components: tuple[str, ...] = FINAL_STACK_COMPONENTS,
    clip: float = 50.0,
) -> dict[str, Any]:
    """Final ZeroDayStackedNIDS layer: unbounded Benign-val Z-score fusion of Stage-2 models."""
    used = [c for c in components if c in stage2_outputs]
    if not used:
        raise ValueError("No Stage-2 component outputs available for final fusion.")

    t0 = time.perf_counter()
    val_cols = []
    test_cols = []
    for name in used:
        vsc = stage2_outputs[name]["val_scores"]
        tsc = stage2_outputs[name]["test_scores"]
        mu = float(np.mean(vsc))
        sigma = float(np.std(vsc)) + 1e-8
        val_cols.append(np.clip((vsc - mu) / sigma, -clip, clip).astype(np.float32))
        test_cols.append(np.clip((tsc - mu) / sigma, -clip, clip).astype(np.float32))

    val_final = np.column_stack(val_cols).mean(axis=1).astype(np.float32)
    test_final = np.column_stack(test_cols).mean(axis=1).astype(np.float32)
    latency_ms = (time.perf_counter() - t0) * 1000.0 / max(len(test_final) / 1000.0, 1e-9)

    return {
        "val_scores": val_final,
        "test_scores": test_final,
        "latency_ms_per_1k_flows": float(latency_ms),
        "components_used": used,
    }

