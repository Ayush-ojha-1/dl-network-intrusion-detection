"""Stage-2 leak-free stacking runner built on saved Stage-1 scores and latents."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

import numpy as np

from src.eval.metrics import evaluate_zero_day_scores
from src.models.stacker import (
    run_final_stacked_nids,
    run_latent_stackers,
    run_score_fusion_stackers,
)

DEFAULT_BASE_MODELS = ("pca", "iforest", "mlp_ae", "dae", "vae", "res_ae")
NEURAL_MODELS = ("mlp_ae", "dae", "vae", "res_ae")


def _load_stage1_artifacts(
    art_dir: Path,
    models: tuple[str, ...],
    seed: int,
) -> tuple[
    dict[str, np.ndarray],
    dict[str, np.ndarray],
    dict[str, np.ndarray],
    dict[str, np.ndarray],
]:
    val_scores: dict[str, np.ndarray] = {}
    test_scores: dict[str, np.ndarray] = {}
    val_latents: dict[str, np.ndarray] = {}
    test_latents: dict[str, np.ndarray] = {}

    for name in models:
        vs_path = art_dir / f"{name}_val_scores_seed{seed}.npy"
        ts_path = art_dir / f"{name}_test_scores_seed{seed}.npy"
        if vs_path.exists() and ts_path.exists():
            val_scores[name] = np.load(vs_path)
            test_scores[name] = np.load(ts_path)

        if name in NEURAL_MODELS:
            vl_path = art_dir / f"{name}_val_latents_seed{seed}.npy"
            tl_path = art_dir / f"{name}_test_latents_seed{seed}.npy"
            if vl_path.exists() and tl_path.exists():
                val_latents[name] = np.load(vl_path)
                test_latents[name] = np.load(tl_path)

    if not val_scores:
        raise FileNotFoundError(f"No Stage-1 score files found in {art_dir} for seed={seed}")
    return val_scores, test_scores, val_latents, test_latents


def run_stage2(
    dataset_name: str,
    data_dir: Path,
    artifacts_dir: Path,
    results_dir: Path,
    models: tuple[str, ...] = DEFAULT_BASE_MODELS,
    seed: int = 42,
    save_scores: bool = True,
) -> dict[str, Any]:
    """Run all 5 leak-free Stage-2 stackers on saved Stage-1 outputs."""
    art_in = artifacts_dir / dataset_name
    val_scores, test_scores, val_latents, test_latents = _load_stage1_artifacts(
        art_in, models, seed
    )

    y_test_binary = np.load(data_dir / "y_test_binary.npy")
    y_test_labels = np.load(data_dir / "y_test_labels.npy", allow_pickle=True)

    print(
        f"[{dataset_name}] Stage-2 stacking using {len(val_scores)} score models "
        f"({sorted(val_scores.keys())}) and {len(val_latents)} latent models ({sorted(val_latents.keys())})..."
    )

    stacker_outputs = run_score_fusion_stackers(val_scores, test_scores)
    if val_latents and test_latents:
        latent_outputs = run_latent_stackers(
            val_scores, test_scores, val_latents, test_latents, seed=seed
        )
        stacker_outputs.update(latent_outputs)

    # Final unified ZeroDayStackedNIDS layer (fuses complementary Stage-2 models)
    stacker_outputs["final_stacked_nids"] = run_final_stacked_nids(stacker_outputs)

    out_art = artifacts_dir.parent / "stage2" / dataset_name
    if save_scores:
        out_art.mkdir(parents=True, exist_ok=True)
    results_dir.mkdir(parents=True, exist_ok=True)

    summary: dict[str, Any] = {
        "dataset": dataset_name,
        "seed": int(seed),
        "stage1_score_models": sorted(val_scores.keys()),
        "stage1_latent_models": sorted(val_latents.keys()),
        "models": {},
    }

    for name, out in stacker_outputs.items():
        vs = out["val_scores"]
        ts = out["test_scores"]
        if save_scores:
            np.save(out_art / f"{name}_val_scores_seed{seed}.npy", vs)
            np.save(out_art / f"{name}_test_scores_seed{seed}.npy", ts)

        metrics = evaluate_zero_day_scores(
            val_scores=vs,
            test_scores=ts,
            y_test_binary=y_test_binary,
            y_test_labels=y_test_labels,
        )
        meta = {
            k: v
            for k, v in out.items()
            if k not in {"val_scores", "test_scores"}
        }
        summary["models"][name] = {
            "meta": meta,
            "metrics": metrics,
        }
        print(
            f"  -> {name:20s}: ROC-AUC={metrics['roc_auc']:.4f} | PR-AUC={metrics['pr_auc']:.4f} "
            f"| Recall@1%FPR={metrics['recall_at_1pct_fpr']:.4f} "
            f"| Recall@5%FPR={metrics['recall_at_5pct_fpr']:.4f} "
            f"| MacroF1(p95)={metrics['thresholds']['p95']['macro_f1']:.4f}"
        )

    out_json = results_dir / f"{dataset_name}_stage2_seed{seed}.json"
    out_json.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    return summary


def main() -> None:
    parser = argparse.ArgumentParser(description="Run leak-free Stage-2 stacking on Stage-1 artifacts.")
    parser.add_argument(
        "--dataset",
        type=str,
        default="iomt",
        choices=["in_domain", "temporal", "iomt"],
    )
    parser.add_argument("--processed-root", type=Path, default=Path("data/processed"))
    parser.add_argument("--artifacts-dir", type=Path, default=Path("artifacts/stage1"))
    parser.add_argument("--results-dir", type=Path, default=Path("results"))
    parser.add_argument("--models", nargs="+", default=list(DEFAULT_BASE_MODELS))
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    run_stage2(
        dataset_name=args.dataset,
        data_dir=args.processed_root / args.dataset,
        artifacts_dir=args.artifacts_dir,
        results_dir=args.results_dir,
        models=tuple(args.models),
        seed=args.seed,
    )


if __name__ == "__main__":
    main()

