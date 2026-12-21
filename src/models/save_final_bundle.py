"""Build and save the deployable ZeroDayStackedNIDS bundle (all 6 Stage-1 + Stage-2 layers)."""

from __future__ import annotations

import argparse
from pathlib import Path
from typing import Any

import joblib
import numpy as np
from sklearn.ensemble import IsolationForest

from src.models.baselines import IsolationForestBaseline, PCAReconstructionBaseline
from src.models.stacker import (
    FINAL_STACK_COMPONENTS,
    _apply_zscore,
    _build_fused_representation,
    _compute_ecdf_scores,
    _fit_val_zscore_params,
)

NEURAL_MODELS = ("mlp_ae", "dae", "vae", "res_ae")


def build_and_save_final_bundle(
    dataset: str = "iomt",
    processed_root: Path = Path("data/processed"),
    artifacts_root: Path = Path("artifacts"),
    seed: int = 42,
    ecdf_subsample: int = 2000,
) -> Path:
    """Save pca, iforest, latent_iforest, Mahalanobis, and ECDF/Z-score refs into one joblib."""
    data_dir = processed_root / dataset
    s1_dir = artifacts_root / "stage1" / dataset
    out_dir = artifacts_root / "final" / dataset
    out_dir.mkdir(parents=True, exist_ok=True)

    X_train = np.load(data_dir / "X_train.npy")
    val_scores: dict[str, np.ndarray] = {}
    val_latents: dict[str, np.ndarray] = {}

    for nm in ("pca", "iforest", *NEURAL_MODELS):
        val_scores[nm] = np.load(s1_dir / f"{nm}_val_scores_seed{seed}.npy")
    for nm in NEURAL_MODELS:
        val_latents[nm] = np.load(s1_dir / f"{nm}_val_latents_seed{seed}.npy")

    # Fit lightweight Stage-1 classical models for live inference
    pca_model = PCAReconstructionBaseline(n_components=0.95, random_state=seed)
    pca_model.fit(X_train)
    iso_model = IsolationForestBaseline(random_state=seed)
    iso_model.fit(X_train)

    # Fit Stage-2 Z-score & latent normalization strictly on Benign val
    z_params = _fit_val_zscore_params(val_scores)
    latent_stats: dict[str, tuple[np.ndarray, np.ndarray]] = {
        nm: (lat.mean(axis=0).astype(np.float32), (lat.std(axis=0) + 1e-6).astype(np.float32))
        for nm, lat in val_latents.items()
    }

    F_val = _build_fused_representation(val_scores, val_latents, z_params, latent_stats)

    # Stage-2 latent_iforest
    latent_iso = IsolationForest(
        n_estimators=150,
        max_samples=min(2048, len(F_val)),
        random_state=seed,
        n_jobs=-1,
    )
    latent_iso.fit(F_val)

    # Stage-2 regularized Mahalanobis
    mu_m = F_val.mean(axis=0, keepdims=True).astype(np.float64)
    centered = F_val.astype(np.float64) - mu_m
    cov = (centered.T @ centered) / max(len(F_val) - 1, 1)
    reg = 1e-3 * float(np.trace(cov) / max(cov.shape[0], 1)) + 1e-6
    prec = np.linalg.inv(cov + reg * np.eye(cov.shape[0], dtype=np.float64)).astype(np.float32)

    # Compute compact sorted Benign ECDF reference curves for Stage-1 & Stage-2
    def _subsample_sorted(arr: np.ndarray) -> np.ndarray:
        s = np.sort(arr)
        if len(s) <= ecdf_subsample:
            return s.astype(np.float32)
        idx = np.linspace(0, len(s) - 1, ecdf_subsample).astype(int)
        return s[idx].astype(np.float32)

    s1_ecdf_refs = {nm: _subsample_sorted(sc) for nm, sc in val_scores.items()}

    # Stage-2 val scores for final ECDF references
    Z_val = _apply_zscore(val_scores, z_params)
    s2_val = {
        "mean_zscore": Z_val.mean(axis=1).astype(np.float32),
        "rank_mean": np.column_stack(
            [_compute_ecdf_scores(s1_ecdf_refs[nm], val_scores[nm]) for nm in sorted(val_scores)]
        ).mean(axis=1).astype(np.float32),
        "latent_iforest": -latent_iso.decision_function(F_val).astype(np.float32),
        "latent_mahalanobis": np.sqrt(
            np.maximum(np.einsum("ij,jk,ik->i", F_val - mu_m.astype(np.float32), prec, F_val - mu_m.astype(np.float32)), 0.0)
        ).astype(np.float32),
    }
    s2_ecdf_refs = {nm: _subsample_sorted(sc) for nm, sc in s2_val.items()}

    s2_z_params = {
        nm: (float(np.mean(s2_val[nm])), float(np.std(s2_val[nm])) + 1e-8)
        for nm in FINAL_STACK_COMPONENTS
    }
    final_val = np.column_stack(
        [np.clip((s2_val[nm] - s2_z_params[nm][0]) / s2_z_params[nm][1], -50.0, 50.0) for nm in FINAL_STACK_COMPONENTS]
    ).mean(axis=1).astype(np.float32)
    final_thresholds = {
        f"p{p}": float(np.percentile(final_val, p)) for p in (95, 98, 99)
    }

    bundle: dict[str, Any] = {
        "dataset": dataset,
        "seed": seed,
        "pca_model": pca_model,
        "iforest_model": iso_model,
        "z_params": z_params,
        "latent_stats": latent_stats,
        "latent_iso": latent_iso,
        "mahal_mu": mu_m.astype(np.float32),
        "mahal_prec": prec,
        "s1_ecdf_refs": s1_ecdf_refs,
        "s2_z_params": s2_z_params,
        "s2_ecdf_refs": s2_ecdf_refs,
        "final_components": list(FINAL_STACK_COMPONENTS),
        "final_thresholds": final_thresholds,
    }

    out_path = out_dir / f"final_stack_bundle_seed{seed}.joblib"
    joblib.dump(bundle, out_path, compress=3)
    print(f"Saved ZeroDayStackedNIDS bundle -> {out_path} ({out_path.stat().st_size / 1024:.1f} KB)")
    return out_path


def main() -> None:
    parser = argparse.ArgumentParser(description="Save deployable ZeroDayStackedNIDS bundle.")
    parser.add_argument("--dataset", type=str, default="iomt", choices=["in_domain", "temporal", "iomt"])
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()
    build_and_save_final_bundle(dataset=args.dataset, seed=args.seed)


if __name__ == "__main__":
    main()

