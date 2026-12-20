"""Unit tests for leak-free Stage-2 stacking models."""

import numpy as np

from src.eval.metrics import evaluate_zero_day_scores
from src.models.stacker import run_latent_stackers, run_score_fusion_stackers


def test_stage2_score_and_latent_stackers():
    rng = np.random.default_rng(42)
    n_val, n_test_b, n_test_a, lat_dim = 200, 150, 100, 8

    val_scores = {
        "m1": rng.normal(0.1, 0.05, size=n_val).astype(np.float32),
        "m2": rng.normal(10.0, 2.0, size=n_val).astype(np.float32),
    }
    test_scores = {
        "m1": np.concatenate(
            [rng.normal(0.1, 0.05, size=n_test_b), rng.normal(0.8, 0.1, size=n_test_a)]
        ).astype(np.float32),
        "m2": np.concatenate(
            [rng.normal(10.0, 2.0, size=n_test_b), rng.normal(25.0, 3.0, size=n_test_a)]
        ).astype(np.float32),
    }

    val_latents = {
        "m1": rng.normal(0.0, 1.0, size=(n_val, lat_dim)).astype(np.float32),
    }
    test_latents = {
        "m1": np.vstack(
            [
                rng.normal(0.0, 1.0, size=(n_test_b, lat_dim)),
                rng.normal(3.0, 1.0, size=(n_test_a, lat_dim)),
            ]
        ).astype(np.float32),
    }

    y_bin = np.array([0] * n_test_b + [1] * n_test_a, dtype=np.int64)

    score_out = run_score_fusion_stackers(val_scores, test_scores)
    assert set(score_out.keys()) == {"mean_zscore", "max_zscore", "rank_mean"}
    for name, out in score_out.items():
        m = evaluate_zero_day_scores(out["val_scores"], out["test_scores"], y_bin)
        assert m["roc_auc"] > 0.95, f"{name} roc_auc too low: {m['roc_auc']}"

    lat_out = run_latent_stackers(val_scores, test_scores, val_latents, test_latents, seed=42)
    assert set(lat_out.keys()) == {"latent_iforest", "latent_mahalanobis"}
    for name, out in lat_out.items():
        m = evaluate_zero_day_scores(out["val_scores"], out["test_scores"], y_bin)
        assert m["roc_auc"] > 0.95, f"{name} roc_auc too low: {m['roc_auc']}"


if __name__ == "__main__":
    test_stage2_score_and_latent_stackers()
    print("ALL STAGE-2 TESTS PASSED")

