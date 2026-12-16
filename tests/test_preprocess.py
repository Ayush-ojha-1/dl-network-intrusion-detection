"""Unit tests for leak-free CIC-IDS2017 preprocessing and splitting."""

import numpy as np
import pandas as pd

from src.data.preprocess import (
    clean_cicids2017,
    create_in_domain_splits,
    create_temporal_splits,
)


def _make_sample_df() -> pd.DataFrame:
    rows = []
    # Monday-Wednesday Benign
    for day_idx, day in enumerate(["Monday", "Tuesday", "Wednesday"]):
        for i in range(20):
            rows.append(
                {
                    "Protocol": 6 if i % 2 == 0 else 17,
                    " Flow Duration ": float(100 + day_idx * 100 + i),
                    "Flow Bytes/s": float(500 + day_idx * 100 + i * 10),
                    "Bwd PSH Flags": 0,  # constant column
                    "Destination Port": 80,  # metadata column
                    "Label": "BENIGN",
                    "Day": day,
                }
            )
    # Thursday-Friday Benign + Attacks
    for day in ["Thursday", "Friday"]:
        for i in range(10):
            rows.append(
                {
                    "Protocol": 6,
                    " Flow Duration ": float(120 + i),
                    "Flow Bytes/s": float(550 + i * 10),
                    "Bwd PSH Flags": 0,
                    "Destination Port": 443,
                    "Label": "Benign",
                    "Day": day,
                }
            )
    rows.append(
        {
            "Protocol": 6,
            " Flow Duration ": np.inf,
            "Flow Bytes/s": 100.0,
            "Bwd PSH Flags": 0,
            "Destination Port": 80,
            "Label": "Benign",
            "Day": "Monday",
        }
    )
    rows.append(
        {
            "Protocol": 6,
            " Flow Duration ": -5.0,
            "Flow Bytes/s": 1e6,
            "Bwd PSH Flags": 0,
            "Destination Port": 80,
            "Label": "Web Attack \ufffd XSS",
            "Day": "Thursday",
        }
    )
    rows.append(
        {
            "Protocol": 17,
            " Flow Duration ": 5000.0,
            "Flow Bytes/s": 2e6,
            "Bwd PSH Flags": 0,
            "Destination Port": 80,
            "Label": "DDoS",
            "Day": "Friday",
        }
    )
    return pd.DataFrame(rows)


def test_clean_cicids2017_removes_traps():
    df = _make_sample_df()
    cleaned, stats = clean_cicids2017(df)

    assert "Flow Duration" in cleaned.columns
    assert "Destination Port" not in cleaned.columns
    assert "Bwd PSH Flags" not in cleaned.columns
    assert stats["na_or_inf_rows_dropped"] == 1
    assert not np.isinf(cleaned["Flow Duration"]).any()
    assert (cleaned["Flow Duration"] >= 0).all()
    assert "Web Attack - XSS" in set(cleaned["Label"])
    assert "Benign" in set(cleaned["Label"])


def test_in_domain_and_temporal_splits_have_zero_attack_leakage():
    df = _make_sample_df()
    cleaned, _ = clean_cicids2017(df)

    in_dom = create_in_domain_splits(cleaned, random_state=42)
    assert in_dom["X_train"].shape[1] == 4  # 2 numeric + 2 one-hot Protocol cols (6, 17)
    assert "Protocol_6" in in_dom["feature_cols"]
    assert in_dom["y_test_binary"].sum() == 2  # only 2 attacks, all in test

    temp = create_temporal_splits(cleaned, random_state=42)
    assert temp["X_train"].shape[0] + temp["X_val"].shape[0] == 60  # Mon-Wed benign only
    assert temp["y_test_binary"].sum() == 2  # Thu-Fri attacks


if __name__ == "__main__":
    test_clean_cicids2017_removes_traps()
    test_in_domain_and_temporal_splits_have_zero_attack_leakage()
    print("ALL PREPROCESSING TESTS PASSED")
