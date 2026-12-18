"""Unit tests for leak-free CICIoMT2024 preprocessing."""

import tempfile
from pathlib import Path

import numpy as np
import pandas as pd

from src.data.preprocess_iomt import preprocess_iomt


def test_preprocess_iomt_zero_leakage():
    with tempfile.TemporaryDirectory() as tmp:
        raw_dir = Path(tmp) / "raw"
        out_dir = Path(tmp) / "out"
        raw_dir.mkdir(parents=True, exist_ok=True)

        train_rows = []
        for i in range(40):
            train_rows.append(
                {
                    "Header_Length": float(20 + i),
                    "Rate": float(100 + i * 5),
                    "Const_Col": 0.0,
                    "label": "benign",
                }
            )
        # Attacks in train_iomt.csv must be excluded completely from X_train & X_val
        for i in range(10):
            train_rows.append(
                {
                    "Header_Length": 999.0,
                    "Rate": 99999.0,
                    "Const_Col": 0.0,
                    "label": "DDoS UDP",
                }
            )
        pd.DataFrame(train_rows).to_csv(raw_dir / "train_iomt.csv", index=False)

        test_rows = [
            {"Header_Length": 25.0, "Rate": 120.0, "Const_Col": 0.0, "label": "benign"},
            {"Header_Length": 500.0, "Rate": 50000.0, "Const_Col": 0.0, "label": "DDoS UDP"},
            {"Header_Length": 60.0, "Rate": np.inf, "Const_Col": 0.0, "label": "Port Scan"},
        ]
        pd.DataFrame(test_rows).to_csv(raw_dir / "test_iomt.csv", index=False)

        stats = preprocess_iomt(raw_dir, out_dir, val_ratio=0.20, random_state=42)
        assert stats["train_benign_final"] == 40
        assert stats["test_na_inf_dropped"] == 1
        assert stats["constant_columns_dropped"] == ["Const_Col"]
        assert stats["final_feature_count"] == 2
        assert stats["split_summary"]["X_train_shape"] == [32, 2]
        assert stats["split_summary"]["X_val_shape"] == [8, 2]
        assert stats["split_summary"]["test_benign_count"] == 1
        assert stats["split_summary"]["test_attack_count"] == 1


if __name__ == "__main__":
    test_preprocess_iomt_zero_leakage()
    print("ALL CICIOMT PREPROCESSING TESTS PASSED")

