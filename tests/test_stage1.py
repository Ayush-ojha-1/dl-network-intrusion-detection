"""Unit tests for Stage-1 models, training loop, baselines, and zero-day metrics."""

import numpy as np

from src.eval.metrics import evaluate_zero_day_scores
from src.models.autoencoders import build_neural_model, train_autoencoder
from src.models.baselines import IsolationForestBaseline, PCAReconstructionBaseline


def _make_synthetic_nids(n_train=300, n_val=80, n_test_benign=80, n_test_attack=40, dim=16):
    rng = np.random.default_rng(42)
    X_train = rng.normal(0.0, 0.5, size=(n_train, dim)).astype(np.float32)
    X_val = rng.normal(0.0, 0.5, size=(n_val, dim)).astype(np.float32)
    X_test_b = rng.normal(0.0, 0.5, size=(n_test_benign, dim)).astype(np.float32)
    X_test_a = rng.normal(3.5, 0.8, size=(n_test_attack, dim)).astype(np.float32)
    X_test = np.vstack([X_test_b, X_test_a])
    y_bin = np.array([0] * n_test_benign + [1] * n_test_attack, dtype=np.int64)
    y_lbl = np.array(["Benign"] * n_test_benign + ["DDoS"] * 20 + ["Infiltration"] * 20)
    return X_train, X_val, X_test, y_bin, y_lbl


def test_stage1_neural_models_and_metrics():
    X_train, X_val, X_test, y_bin, y_lbl = _make_synthetic_nids()
    for name in ("mlp_ae", "dae", "vae", "res_ae"):
        mdl = build_neural_model(name, input_dim=16, latent_dim=4)
        info = train_autoencoder(mdl, X_train, X_val, epochs=4, batch_size=64, device="cpu")
        assert info["epochs_ran"] >= 1
        assert info["parameters"] > 0

        val_sc, val_lat, _ = mdl.predict_scores_and_latents(X_val, batch_size=64, device="cpu")
        test_sc, test_lat, latency = mdl.predict_scores_and_latents(X_test, batch_size=64, device="cpu")
        assert val_lat.shape == (len(X_val), 4)
        assert test_lat.shape == (len(X_test), 4)
        assert latency >= 0.0

        metrics = evaluate_zero_day_scores(val_sc, test_sc, y_bin, y_lbl)
        assert metrics["roc_auc"] > 0.90
        assert "DDoS" in metrics["per_attack_recall_p95"]
        assert "Infiltration" in metrics["per_attack_recall_p95"]


def test_stage1_classical_baselines():
    X_train, X_val, X_test, y_bin, y_lbl = _make_synthetic_nids()
    for mdl in (PCAReconstructionBaseline(n_components=4), IsolationForestBaseline(n_estimators=20)):
        mdl.fit(X_train)
        val_sc, _ = mdl.predict_scores(X_val)
        test_sc, _ = mdl.predict_scores(X_test)
        metrics = evaluate_zero_day_scores(val_sc, test_sc, y_bin, y_lbl)
        assert metrics["roc_auc"] > 0.85


if __name__ == "__main__":
    test_stage1_neural_models_and_metrics()
    test_stage1_classical_baselines()
    print("ALL STAGE-1 TESTS PASSED")

