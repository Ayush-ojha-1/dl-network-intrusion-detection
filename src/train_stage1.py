"""Stage-1 training and evaluation runner for classical & neural NIDS models."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

import numpy as np
import torch

from src.eval.metrics import evaluate_zero_day_scores
from src.models.autoencoders import build_neural_model, train_autoencoder
from src.models.baselines import IsolationForestBaseline, PCAReconstructionBaseline

ALL_STAGE1_MODELS = ("pca", "iforest", "mlp_ae", "dae", "vae", "res_ae")


def load_processed_dataset(data_dir: Path) -> dict[str, np.ndarray]:
    return {
        "X_train": np.load(data_dir / "X_train.npy"),
        "X_val": np.load(data_dir / "X_val.npy"),
        "X_test": np.load(data_dir / "X_test.npy"),
        "y_test_binary": np.load(data_dir / "y_test_binary.npy"),
        "y_test_labels": np.load(data_dir / "y_test_labels.npy", allow_pickle=True),
    }


def run_stage1(
    dataset_name: str,
    data_dir: Path,
    artifacts_dir: Path,
    results_dir: Path,
    models: tuple[str, ...] = ALL_STAGE1_MODELS,
    epochs: int = 25,
    batch_size: int = 1024,
    latent_dim: int = 16,
    loss_name: str = "huber",
    seed: int = 42,
    max_train_rows: int | None = None,
) -> dict[str, Any]:
    """Train requested Stage-1 models on Benign X_train and export scores/latents/metrics."""
    data = load_processed_dataset(data_dir)
    X_train = data["X_train"]
    X_val = data["X_val"]
    X_test = data["X_test"]

    if max_train_rows is not None and len(X_train) > max_train_rows:
        rng = np.random.default_rng(seed)
        idx = rng.choice(len(X_train), size=max_train_rows, replace=False)
        X_train = X_train[idx]

    input_dim = X_train.shape[1]
    out_art = artifacts_dir / dataset_name
    out_art.mkdir(parents=True, exist_ok=True)
    results_dir.mkdir(parents=True, exist_ok=True)

    device = "cuda" if torch.cuda.is_available() else "cpu"
    summary: dict[str, Any] = {
        "dataset": dataset_name,
        "input_dim": int(input_dim),
        "train_rows": int(len(X_train)),
        "val_rows": int(len(X_val)),
        "test_rows": int(len(X_test)),
        "seed": int(seed),
        "device": device,
        "models": {},
    }

    for name in models:
        print(f"[{dataset_name}] Training Stage-1 model: {name} (seed={seed}, device={device})...")
        if name == "pca":
            mdl = PCAReconstructionBaseline(n_components=0.95, random_state=seed)
            train_info = mdl.fit(X_train)
            val_scores, _ = mdl.predict_scores(X_val)
            test_scores, latency_ms = mdl.predict_scores(X_test)
            val_latents, test_latents = None, None
        elif name == "iforest":
            mdl = IsolationForestBaseline(random_state=seed)
            train_info = mdl.fit(X_train)
            val_scores, _ = mdl.predict_scores(X_val)
            test_scores, latency_ms = mdl.predict_scores(X_test)
            val_latents, test_latents = None, None
        else:
            mdl = build_neural_model(name, input_dim=input_dim, latent_dim=latent_dim)
            train_info = train_autoencoder(
                mdl,
                X_train=X_train,
                X_val=X_val,
                epochs=epochs,
                batch_size=batch_size,
                loss_name=loss_name,
                seed=seed,
                device=device,
            )
            val_scores, val_latents, _ = mdl.predict_scores_and_latents(
                X_val, batch_size=batch_size * 2, device=device
            )
            test_scores, test_latents, latency_ms = mdl.predict_scores_and_latents(
                X_test, batch_size=batch_size * 2, device=device
            )
            torch.save(mdl.state_dict(), out_art / f"{name}_seed{seed}.pt")

        np.save(out_art / f"{name}_val_scores_seed{seed}.npy", val_scores)
        np.save(out_art / f"{name}_test_scores_seed{seed}.npy", test_scores)
        if val_latents is not None and test_latents is not None:
            np.save(out_art / f"{name}_val_latents_seed{seed}.npy", val_latents)
            np.save(out_art / f"{name}_test_latents_seed{seed}.npy", test_latents)

        metrics = evaluate_zero_day_scores(
            val_scores=val_scores,
            test_scores=test_scores,
            y_test_binary=data["y_test_binary"],
            y_test_labels=data["y_test_labels"],
        )
        summary["models"][name] = {
            "train_info": {k: v for k, v in train_info.items() if k != "history"},
            "inference_ms_per_1k_flows": latency_ms,
            "metrics": metrics,
        }
        print(
            f"  -> {name}: ROC-AUC={metrics['roc_auc']:.4f} | PR-AUC={metrics['pr_auc']:.4f} "
            f"| Recall@5%FPR={metrics['recall_at_5pct_fpr']:.4f} | MacroF1(p95)={metrics['thresholds']['p95']['macro_f1']:.4f}"
        )

    out_json = results_dir / f"{dataset_name}_stage1_seed{seed}.json"
    out_json.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    return summary


def main() -> None:
    parser = argparse.ArgumentParser(description="Train and evaluate Stage-1 NIDS models.")
    parser.add_argument(
        "--dataset",
        type=str,
        default="in_domain",
        choices=["in_domain", "temporal", "iomt"],
    )
    parser.add_argument("--processed-root", type=Path, default=Path("data/processed"))
    parser.add_argument("--artifacts-dir", type=Path, default=Path("artifacts/stage1"))
    parser.add_argument("--results-dir", type=Path, default=Path("results"))
    parser.add_argument("--models", nargs="+", default=list(ALL_STAGE1_MODELS))
    parser.add_argument("--epochs", type=int, default=25)
    parser.add_argument("--batch-size", type=int, default=1024)
    parser.add_argument("--latent-dim", type=int, default=16)
    parser.add_argument("--loss", type=str, default="huber", choices=["huber", "mse"])
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--max-train-rows", type=int, default=None)
    args = parser.parse_args()

    run_stage1(
        dataset_name=args.dataset,
        data_dir=args.processed_root / args.dataset,
        artifacts_dir=args.artifacts_dir,
        results_dir=args.results_dir,
        models=tuple(args.models),
        epochs=args.epochs,
        batch_size=args.batch_size,
        latent_dim=args.latent_dim,
        loss_name=args.loss,
        seed=args.seed,
        max_train_rows=args.max_train_rows,
    )


if __name__ == "__main__":
    main()

