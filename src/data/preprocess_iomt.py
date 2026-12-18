"""Leak-free chunked preprocessing and splitting for CICIoMT2024."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import RobustScaler

from src.data.preprocess import apply_signed_log1p, save_split_bundle


def _clean_chunk(df: pd.DataFrame) -> tuple[pd.DataFrame, int]:
    """Strip columns, normalize Benign label, downcast float64->float32, drop inf/NaN."""
    df = df.copy()
    df.columns = df.columns.str.strip()
    if "label" in df.columns and "Label" not in df.columns:
        df.rename(columns={"label": "Label"}, inplace=True)

    df["Label"] = df["Label"].astype(str).str.strip()
    df.loc[df["Label"].str.lower() == "benign", "Label"] = "Benign"

    for col in df.select_dtypes(include=["float64"]).columns:
        df[col] = df[col].astype(np.float32)
    for col in df.select_dtypes(include=["int64"]).columns:
        df[col] = df[col].astype(np.int32)

    df.replace([np.inf, -np.inf], np.nan, inplace=True)
    before = len(df)
    df.dropna(inplace=True)
    return df, before - len(df)


def load_iomt_benign_train(
    train_csv: Path,
    chunksize: int = 250_000,
) -> tuple[pd.DataFrame, dict[str, int]]:
    """Stream train_iomt.csv and retain only cleaned, deduplicated Benign flows."""
    benign_chunks: list[pd.DataFrame] = []
    raw_rows = 0
    na_inf_dropped = 0

    for chunk in pd.read_csv(train_csv, chunksize=chunksize, low_memory=False):
        raw_rows += len(chunk)
        cleaned, dropped = _clean_chunk(chunk)
        na_inf_dropped += dropped
        benign_only = cleaned[cleaned["Label"] == "Benign"]
        if not benign_only.empty:
            benign_chunks.append(benign_only)

    df_benign = pd.concat(benign_chunks, ignore_index=True) if benign_chunks else pd.DataFrame()
    before_dup = len(df_benign)
    df_benign.drop_duplicates(inplace=True)
    df_benign.reset_index(drop=True, inplace=True)

    return df_benign, {
        "train_raw_rows": int(raw_rows),
        "train_benign_before_dedup": int(before_dup),
        "train_benign_duplicates_dropped": int(before_dup - len(df_benign)),
        "train_na_inf_dropped": int(na_inf_dropped),
        "train_benign_final": int(len(df_benign)),
    }


def load_iomt_test(
    test_csv: Path,
    chunksize: int = 250_000,
) -> tuple[pd.DataFrame, dict[str, int]]:
    """Stream test_iomt.csv, clean, and deduplicate."""
    chunks: list[pd.DataFrame] = []
    raw_rows = 0
    na_inf_dropped = 0

    for chunk in pd.read_csv(test_csv, chunksize=chunksize, low_memory=False):
        raw_rows += len(chunk)
        cleaned, dropped = _clean_chunk(chunk)
        na_inf_dropped += dropped
        if not cleaned.empty:
            chunks.append(cleaned)

    df_test = pd.concat(chunks, ignore_index=True) if chunks else pd.DataFrame()
    before_dup = len(df_test)
    df_test.drop_duplicates(inplace=True)
    df_test.reset_index(drop=True, inplace=True)

    return df_test, {
        "test_raw_rows": int(raw_rows),
        "test_duplicates_dropped": int(before_dup - len(df_test)),
        "test_na_inf_dropped": int(na_inf_dropped),
        "test_final_rows": int(len(df_test)),
    }


def preprocess_iomt(
    iomt_dir: Path,
    out_dir: Path,
    val_ratio: float = 0.15,
    random_state: int = 42,
    clip_range: tuple[float, float] = (-10.0, 10.0),
) -> dict[str, Any]:
    """Run leak-free CICIoMT2024 preprocessing (Benign-only train/val, full test)."""
    train_csv = iomt_dir / "train_iomt.csv"
    test_csv = iomt_dir / "test_iomt.csv"

    df_train_benign, train_stats = load_iomt_benign_train(train_csv)
    df_test, test_stats = load_iomt_test(test_csv)

    # Detect constant columns strictly on training Benign data
    candidate_cols = [c for c in df_train_benign.columns if c != "Label"]
    constant_cols = [c for c in candidate_cols if df_train_benign[c].nunique(dropna=False) <= 1]
    feature_cols = [c for c in candidate_cols if c not in constant_cols]

    benign_train, benign_val = train_test_split(
        df_train_benign, test_size=val_ratio, random_state=random_state
    )

    X_train_log = apply_signed_log1p(benign_train[feature_cols].to_numpy(dtype=np.float32))
    X_val_log = apply_signed_log1p(benign_val[feature_cols].to_numpy(dtype=np.float32))
    X_test_log = apply_signed_log1p(df_test[feature_cols].to_numpy(dtype=np.float32))

    scaler = RobustScaler()
    X_train = scaler.fit_transform(X_train_log).astype(np.float32)
    X_val = scaler.transform(X_val_log).astype(np.float32)
    X_test = scaler.transform(X_test_log).astype(np.float32)

    if clip_range is not None:
        lo, hi = clip_range
        X_train = np.clip(X_train, lo, hi)
        X_val = np.clip(X_val, lo, hi)
        X_test = np.clip(X_test, lo, hi)

    bundle = {
        "feature_cols": feature_cols,
        "X_train": X_train,
        "X_val": X_val,
        "X_test": X_test,
        "y_test_binary": (df_test["Label"] != "Benign").to_numpy(dtype=np.int64),
        "y_test_labels": df_test["Label"].to_numpy(),
        "scaler": {"scaler": scaler, "num_cols": feature_cols, "cat_cols": []},
    }

    split_summary = save_split_bundle(bundle, out_dir)
    test_label_dist = df_test["Label"].value_counts().to_dict()

    stats: dict[str, Any] = {
        **train_stats,
        **test_stats,
        "constant_columns_dropped": constant_cols,
        "final_feature_count": int(len(feature_cols)),
        "split_summary": split_summary,
        "test_label_distribution": {str(k): int(v) for k, v in test_label_dist.items()},
    }
    (out_dir / "iomt_preprocessing_stats.json").write_text(
        json.dumps(stats, indent=2), encoding="utf-8"
    )
    return stats


def main() -> None:
    parser = argparse.ArgumentParser(description="Preprocess CICIoMT2024 for zero-day NIDS.")
    parser.add_argument("--iomt-dir", type=Path, default=Path("data/CIC IoMT"))
    parser.add_argument("--out-dir", type=Path, default=Path("data/processed/iomt"))
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    stats = preprocess_iomt(args.iomt_dir, args.out_dir, random_state=args.seed)
    print(json.dumps(stats, indent=2))


if __name__ == "__main__":
    main()

