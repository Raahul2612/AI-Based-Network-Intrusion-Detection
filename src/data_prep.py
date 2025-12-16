"""
Download and preprocess the NSL-KDD dataset.

Outputs:
- data/raw/KDDTrain+.txt, KDDTest+.txt
- data/processed/train_clean.csv, test_clean.csv
- artifacts/preprocessor.joblib
- artifacts/label_map.json, artifacts/feature_spec.json
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Tuple

import joblib
import pandas as pd
import requests
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import MinMaxScaler, OneHotEncoder
from tqdm import tqdm

from .config import (
    ARTIFACT_DIR,
    NSL_KDD_COLUMNS,
    NSL_KDD_TEST_URL,
    NSL_KDD_TRAIN_URL,
    PROCESSED_DIR,
    RAW_DIR,
)


def _download(url: str, dest: Path) -> None:
    dest.parent.mkdir(parents=True, exist_ok=True)
    if dest.exists():
        print(f"[skip] {dest} already exists")
        return

    print(f"[download] {url} -> {dest}")
    with requests.get(url, stream=True, timeout=30) as r:
        r.raise_for_status()
        total = int(r.headers.get("content-length", 0))
        with open(dest, "wb") as f, tqdm(
            total=total if total else None, unit="B", unit_scale=True
        ) as pbar:
            for chunk in r.iter_content(chunk_size=8192):
                if chunk:
                    f.write(chunk)
                    pbar.update(len(chunk))


def _load_nsl_kdd(path: Path) -> pd.DataFrame:
    df = pd.read_csv(path, names=NSL_KDD_COLUMNS)
    df["label"] = df["label"].str.strip()
    df["difficulty"] = pd.to_numeric(df["difficulty"], errors="coerce")

    # Binary target: 0 = Benign/Normal, 1 = Attack
    df["binary_label"] = (~df["label"].str.lower().str.startswith("normal")).astype(int)
    return df


def _build_preprocessor(df: pd.DataFrame) -> Tuple[ColumnTransformer, list, list]:
    categorical_cols = ["protocol_type", "service", "flag"]
    drop_cols = ["label", "difficulty", "binary_label"]
    numeric_cols = [c for c in df.columns if c not in categorical_cols + drop_cols]

    preprocessor = ColumnTransformer(
        transformers=[
            ("categorical", OneHotEncoder(handle_unknown="ignore"), categorical_cols),
            ("numeric", MinMaxScaler(), numeric_cols),
        ],
        remainder="drop",
        sparse_threshold=0.3,
    )
    return preprocessor, categorical_cols, numeric_cols


def main() -> None:
    RAW_DIR.mkdir(parents=True, exist_ok=True)
    PROCESSED_DIR.mkdir(parents=True, exist_ok=True)
    ARTIFACT_DIR.mkdir(parents=True, exist_ok=True)

    train_raw = RAW_DIR / "KDDTrain+.txt"
    test_raw = RAW_DIR / "KDDTest+.txt"
    _download(NSL_KDD_TRAIN_URL, train_raw)
    _download(NSL_KDD_TEST_URL, test_raw)

    train_df = _load_nsl_kdd(train_raw)
    test_df = _load_nsl_kdd(test_raw)
    combined = pd.concat([train_df, test_df], ignore_index=True)

    preprocessor, categorical_cols, numeric_cols = _build_preprocessor(combined)

    print("[fit] preprocessing pipeline")
    preprocessor.fit(combined[categorical_cols + numeric_cols])
    joblib.dump(preprocessor, ARTIFACT_DIR / "preprocessor.joblib")

    # Save cleaned CSVs with binary labels for model training
    train_out = PROCESSED_DIR / "train_clean.csv"
    test_out = PROCESSED_DIR / "test_clean.csv"
    train_df.to_csv(train_out, index=False)
    test_df.to_csv(test_out, index=False)
    print(f"[save] cleaned train -> {train_out}")
    print(f"[save] cleaned test  -> {test_out}")

    feature_spec = {
        "categorical": categorical_cols,
        "numeric": numeric_cols,
        "target": "binary_label",
    }
    with open(ARTIFACT_DIR / "feature_spec.json", "w", encoding="utf-8") as f:
        json.dump(feature_spec, f, indent=2)

    label_map = {"Benign": 0, "Malicious": 1}
    with open(ARTIFACT_DIR / "label_map.json", "w", encoding="utf-8") as f:
        json.dump(label_map, f, indent=2)

    print("[done] preprocessing complete")


if __name__ == "__main__":
    main()

