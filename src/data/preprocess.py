"""Leak-free data loading, cleaning, transformation, and splitting for CIC-IDS2017."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

import joblib
import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import OneHotEncoder, RobustScaler

METADATA_COLS = {
    "Flow ID",
    "Source IP",
    "Destination IP",
    "Timestamp",
    "Destination Port",
}

CATEGORICAL_COLS = ["Protocol"]

NON_NEGATIVE_COLS = [
    "Flow Duration",
    "Flow Bytes/s",
    "Flow Packets/s",
    "Fwd Header Length",
    "Bwd Header Length",
    "Fwd Packets/s",
    "Bwd Packets/s",
]

DAY_KEYWORDS = ("Monday", "Tuesday", "Wednesday", "Thursday", "Friday")


def _infer_day_from_filename(filename: str) -> str:
    for day in DAY_KEYWORDS:
        if day.lower() in filename.lower():
            return day
    return "Unknown"


def _downcast_numeric(df: pd.DataFrame) -> pd.DataFrame:
    for col in df.select_dtypes(include=["float64"]).columns:
        df[col] = df[col].astype(np.float32)
    for col in df.select_dtypes(include=["int64"]).columns:
        df[col] = df[col].astype(np.int32)
    return df


def load_cicids2017(raw_dir: Path | str) -> pd.DataFrame:
    """Load all Parquet or CSV files from raw_dir and tag each row with its capture Day."""
    raw_path = Path(raw_dir)
    parquet_files = sorted(raw_path.glob("*.parquet"))
    csv_files = sorted(raw_path.glob("*.csv"))

    if parquet_files:
        files = parquet_files
        reader = lambda p: pd.read_parquet(p)
    elif csv_files:
        files = csv_files
        reader = lambda p: pd.read_csv(p, encoding="latin1", low_memory=False)
    else:
        raise FileNotFoundError(f"No .parquet or .csv files found in {raw_path}")

    frames: list[pd.DataFrame] = []
    for file_path in files:
        df_part = reader(file_path)
        df_part.columns = df_part.columns.str.strip()
        df_part = _downcast_numeric(df_part)
        df_part["Day"] = _infer_day_from_filename(file_path.name)
        frames.append(df_part)

    return pd.concat(frames, ignore_index=True)


def clean_cicids2017(df: pd.DataFrame) -> tuple[pd.DataFrame, dict[str, Any]]:
    """Clean CIC-IDS2017 data defensively and return (cleaned_df, audit_stats)."""
    df = df.copy()
    df.columns = df.columns.str.strip()
    initial_rows = len(df)
    initial_cols = len(df.columns)

    # Normalize label text (fixes replacement char in Web Attack labels)
    if "Label" in df.columns:
        df["Label"] = (
            df["Label"]
            .astype(str)
            .str.strip()
            .str.replace("\ufffd", "-", regex=False)
            .str.replace(r"\s*-\s*", " - ", regex=True)
        )
        # Normalize BENIGN -> Benign for consistency
        df.loc[df["Label"].str.upper() == "BENIGN", "Label"] = "Benign"

    # Drop identifier/metadata columns if present
    dropped_meta = [c for c in df.columns if c in METADATA_COLS]
    if dropped_meta:
        df.drop(columns=dropped_meta, inplace=True)

    # Replace +/- inf with NaN and drop NaN rows
    df.replace([np.inf, -np.inf], np.nan, inplace=True)
    rows_before_na = len(df)
    df.dropna(inplace=True)
    na_inf_dropped = rows_before_na - len(df)

    # Drop exact duplicate feature+label rows (excluding Day tag from duplicate check? keep full row or feature+label)
    feature_and_label_cols = [c for c in df.columns if c != "Day"]
    rows_before_dup = len(df)
    df.drop_duplicates(subset=feature_and_label_cols, inplace=True)
    duplicates_dropped = rows_before_dup - len(df)

    # Drop zero-variance constant columns (excluding Label and Day)
    constant_cols = [
        c
        for c in df.columns
        if c not in {"Label", "Day"} and df[c].nunique(dropna=False) <= 1
    ]
    if constant_cols:
        df.drop(columns=constant_cols, inplace=True)

    # Clip invalid negatives on strictly non-negative physical flow metrics
    clipped_cols = []
    for col in NON_NEGATIVE_COLS:
        if col in df.columns and (df[col] < 0).any():
            df[col] = df[col].clip(lower=0)
            clipped_cols.append(col)

    df = _downcast_numeric(df)
    df.reset_index(drop=True, inplace=True)

    feature_cols = [c for c in df.columns if c not in {"Label", "Day"}]
    label_counts = df["Label"].value_counts().to_dict() if "Label" in df.columns else {}

    stats: dict[str, Any] = {
        "initial_rows": int(initial_rows),
        "initial_columns": int(initial_cols),
        "dropped_metadata_columns": dropped_meta,
        "na_or_inf_rows_dropped": int(na_inf_dropped),
        "duplicate_rows_dropped": int(duplicates_dropped),
        "constant_columns_dropped": constant_cols,
        "clipped_negative_columns": clipped_cols,
        "final_rows": int(len(df)),
        "final_feature_count": int(len(feature_cols)),
        "benign_rows": int(label_counts.get("Benign", 0)),
        "attack_rows": int(len(df) - label_counts.get("Benign", 0)),
        "label_distribution": {str(k): int(v) for k, v in label_counts.items()},
    }
    return df, stats


def apply_signed_log1p(X: np.ndarray) -> np.ndarray:
    """Apply signed log1p transform to compress multi-order-of-magnitude skew."""
    return np.sign(X) * np.log1p(np.abs(X))


def _fit_and_transform_splits(
    train_df: pd.DataFrame,
    val_df: pd.DataFrame,
    test_df: pd.DataFrame,
    feature_cols: list[str],
    clip_range: tuple[float, float] = (-10.0, 10.0),
) -> tuple[np.ndarray, np.ndarray, np.ndarray, list[str], dict[str, Any]]:
    """Fit OneHotEncoder (categorical) and RobustScaler (continuous) strictly on train_df (Benign)."""
    cat_cols = [c for c in CATEGORICAL_COLS if c in feature_cols]
    num_cols = [c for c in feature_cols if c not in cat_cols]

    X_train_num = apply_signed_log1p(train_df[num_cols].to_numpy(dtype=np.float32))
    X_val_num = apply_signed_log1p(val_df[num_cols].to_numpy(dtype=np.float32))
    X_test_num = apply_signed_log1p(test_df[num_cols].to_numpy(dtype=np.float32))

    scaler = RobustScaler()
    X_train_scaled = scaler.fit_transform(X_train_num).astype(np.float32)
    X_val_scaled = scaler.transform(X_val_num).astype(np.float32)
    X_test_scaled = scaler.transform(X_test_num).astype(np.float32)

    if clip_range is not None:
        lo, hi = clip_range
        X_train_scaled = np.clip(X_train_scaled, lo, hi)
        X_val_scaled = np.clip(X_val_scaled, lo, hi)
        X_test_scaled = np.clip(X_test_scaled, lo, hi)

    transformers: dict[str, Any] = {"scaler": scaler, "num_cols": num_cols, "cat_cols": cat_cols}
    final_feature_names = list(num_cols)

    if cat_cols:
        ohe = OneHotEncoder(sparse_output=False, handle_unknown="ignore", dtype=np.float32)
        X_train_cat = ohe.fit_transform(train_df[cat_cols])
        X_val_cat = ohe.transform(val_df[cat_cols])
        X_test_cat = ohe.transform(test_df[cat_cols])

        X_train = np.hstack([X_train_scaled, X_train_cat]).astype(np.float32)
        X_val = np.hstack([X_val_scaled, X_val_cat]).astype(np.float32)
        X_test = np.hstack([X_test_scaled, X_test_cat]).astype(np.float32)

        final_feature_names.extend(ohe.get_feature_names_out(cat_cols).tolist())
        transformers["ohe"] = ohe
    else:
        X_train, X_val, X_test = X_train_scaled, X_val_scaled, X_test_scaled

    return X_train, X_val, X_test, final_feature_names, transformers


def create_in_domain_splits(
    df: pd.DataFrame,
    random_state: int = 42,
) -> dict[str, Any]:
    """70% Benign train / 15% Benign val / 15% Benign test + 100% Attack test."""
    feature_cols = [c for c in df.columns if c not in {"Label", "Day"}]
    df_benign = df[df["Label"] == "Benign"]
    df_attack = df[df["Label"] != "Benign"]

    strat_col = df_benign["Day"] if "Day" in df_benign.columns and df_benign["Day"].nunique() > 1 else None
    benign_train, benign_temp = train_test_split(
        df_benign, test_size=0.30, random_state=random_state, stratify=strat_col
    )
    strat_temp = benign_temp["Day"] if strat_col is not None else None
    benign_val, benign_test = train_test_split(
        benign_temp, test_size=0.50, random_state=random_state, stratify=strat_temp
    )

    test_df = pd.concat([benign_test, df_attack], ignore_index=True)

    X_train, X_val, X_test, final_features, transformers = _fit_and_transform_splits(
        benign_train, benign_val, test_df, feature_cols
    )

    return {
        "feature_cols": final_features,
        "X_train": X_train,
        "X_val": X_val,
        "X_test": X_test,
        "y_test_binary": (test_df["Label"] != "Benign").to_numpy(dtype=np.int64),
        "y_test_labels": test_df["Label"].to_numpy(),
        "scaler": transformers,
    }


def create_temporal_splits(
    df: pd.DataFrame,
    train_days: tuple[str, ...] = ("Monday", "Tuesday", "Wednesday"),
    test_days: tuple[str, ...] = ("Thursday", "Friday"),
    val_ratio: float = 0.15,
    random_state: int = 42,
) -> dict[str, Any]:
    """Shifted-condition temporal split: train/val on Mon-Wed Benign, test on Thu-Fri Benign+Attacks."""
    feature_cols = [c for c in df.columns if c not in {"Label", "Day"}]
    df_train_days_benign = df[(df["Day"].isin(train_days)) & (df["Label"] == "Benign")]
    df_test_days = df[df["Day"].isin(test_days)]

    benign_train, benign_val = train_test_split(
        df_train_days_benign,
        test_size=val_ratio,
        random_state=random_state,
        stratify=df_train_days_benign["Day"] if df_train_days_benign["Day"].nunique() > 1 else None,
    )

    X_train, X_val, X_test, final_features, transformers = _fit_and_transform_splits(
        benign_train, benign_val, df_test_days, feature_cols
    )

    return {
        "feature_cols": final_features,
        "X_train": X_train,
        "X_val": X_val,
        "X_test": X_test,
        "y_test_binary": (df_test_days["Label"] != "Benign").to_numpy(dtype=np.int64),
        "y_test_labels": df_test_days["Label"].to_numpy(),
        "scaler": transformers,
    }


def save_split_bundle(bundle: dict[str, Any], out_dir: Path) -> dict[str, Any]:
    """Save numpy arrays and fitted scaler to out_dir and return shape summary."""
    out_dir.mkdir(parents=True, exist_ok=True)
    np.save(out_dir / "X_train.npy", bundle["X_train"])
    np.save(out_dir / "X_val.npy", bundle["X_val"])
    np.save(out_dir / "X_test.npy", bundle["X_test"])
    np.save(out_dir / "y_test_binary.npy", bundle["y_test_binary"])
    np.save(out_dir / "y_test_labels.npy", bundle["y_test_labels"], allow_pickle=True)
    joblib.dump(bundle["scaler"], out_dir / "scaler.joblib")
    (out_dir / "features.json").write_text(
        json.dumps(bundle["feature_cols"], indent=2), encoding="utf-8"
    )
    return {
        "X_train_shape": list(bundle["X_train"].shape),
        "X_val_shape": list(bundle["X_val"].shape),
        "X_test_shape": list(bundle["X_test"].shape),
        "test_benign_count": int((bundle["y_test_binary"] == 0).sum()),
        "test_attack_count": int((bundle["y_test_binary"] == 1).sum()),
    }


def run_pipeline(raw_dir: Path, out_dir: Path, random_state: int = 42) -> dict[str, Any]:
    """Execute full ingestion, cleaning, and dual-split export."""
    raw_df = load_cicids2017(raw_dir)
    cleaned_df, stats = clean_cicids2017(raw_df)

    in_domain = create_in_domain_splits(cleaned_df, random_state=random_state)
    temporal = create_temporal_splits(cleaned_df, random_state=random_state)

    stats["in_domain_split"] = save_split_bundle(in_domain, out_dir / "in_domain")
    stats["temporal_split"] = save_split_bundle(temporal, out_dir / "temporal")

    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "preprocessing_stats.json").write_text(
        json.dumps(stats, indent=2), encoding="utf-8"
    )
    return stats


def main() -> None:
    parser = argparse.ArgumentParser(description="Preprocess CIC-IDS2017 for zero-day NIDS.")
    parser.add_argument("--raw-dir", type=Path, default=Path("data/raw"))
    parser.add_argument("--out-dir", type=Path, default=Path("data/processed"))
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    stats = run_pipeline(args.raw_dir, args.out_dir, random_state=args.seed)
    print(json.dumps(stats, indent=2))


if __name__ == "__main__":
    main()

