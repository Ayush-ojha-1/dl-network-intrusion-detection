"""Classical Stage-1 baselines (PCA reconstruction & IsolationForest)."""

from __future__ import annotations

import time
from typing import Any

import numpy as np
from sklearn.decomposition import PCA
from sklearn.ensemble import IsolationForest


class PCAReconstructionBaseline:
    """Linear PCA baseline scoring anomalies by MSE reconstruction error."""

    def __init__(self, n_components: float | int = 0.95, random_state: int = 42):
        self.pca = PCA(n_components=n_components, random_state=random_state)

    def fit(self, X_train: np.ndarray) -> dict[str, Any]:
        start = time.perf_counter()
        self.pca.fit(X_train)
        return {
            "train_time_sec": float(time.perf_counter() - start),
            "n_components": int(self.pca.n_components_),
            "parameters": int(self.pca.components_.size),
        }

    def predict_scores(self, X: np.ndarray) -> tuple[np.ndarray, float]:
        start = time.perf_counter()
        projected = self.pca.transform(X)
        reconstructed = self.pca.inverse_transform(projected)
        scores = np.mean((X - reconstructed) ** 2, axis=1).astype(np.float32)
        ms_per_1k = (time.perf_counter() - start) * 1000.0 / max(len(X) / 1000.0, 1e-9)
        return scores, float(ms_per_1k)


class IsolationForestBaseline:
    """Classical IsolationForest baseline trained strictly on Benign flows."""

    def __init__(
        self,
        n_estimators: int = 100,
        max_samples: int | float = 2048,
        random_state: int = 42,
        n_jobs: int = -1,
    ):
        self.model = IsolationForest(
            n_estimators=n_estimators,
            max_samples=max_samples,
            random_state=random_state,
            n_jobs=n_jobs,
        )

    def fit(self, X_train: np.ndarray, max_fit_rows: int = 200_000) -> dict[str, Any]:
        start = time.perf_counter()
        if len(X_train) > max_fit_rows:
            rng = np.random.default_rng(self.model.random_state)
            idx = rng.choice(len(X_train), size=max_fit_rows, replace=False)
            X_fit = X_train[idx]
        else:
            X_fit = X_train
        self.model.fit(X_fit)
        return {
            "train_time_sec": float(time.perf_counter() - start),
            "fit_rows": int(len(X_fit)),
            "parameters": int(self.model.n_estimators),
        }

    def predict_scores(self, X: np.ndarray, batch_size: int = 100_000) -> tuple[np.ndarray, float]:
        start = time.perf_counter()
        parts = []
        for i in range(0, len(X), batch_size):
            # Negate decision_function so higher = more anomalous
            parts.append(-self.model.decision_function(X[i : i + batch_size]))
        scores = np.concatenate(parts, axis=0).astype(np.float32)
        ms_per_1k = (time.perf_counter() - start) * 1000.0 / max(len(X) / 1000.0, 1e-9)
        return scores, float(ms_per_1k)

