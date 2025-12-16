"""
Train a baseline Random Forest on the NSL-KDD dataset.
"""

from __future__ import annotations

import json
from pathlib import Path

import joblib
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import classification_report, confusion_matrix
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline

from .config import ARTIFACT_DIR, PROCESSED_DIR


def load_feature_spec() -> dict:
    with open(ARTIFACT_DIR / "feature_spec.json", "r", encoding="utf-8") as f:
        return json.load(f)


def load_data() -> tuple[pd.DataFrame, pd.Series, pd.DataFrame, pd.Series]:
    train_df = pd.read_csv(PROCESSED_DIR / "train_clean.csv")
    test_df = pd.read_csv(PROCESSED_DIR / "test_clean.csv")
    spec = load_feature_spec()
    feature_cols = spec["categorical"] + spec["numeric"]
    target_col = spec["target"]

    X_train = train_df[feature_cols]
    y_train = train_df[target_col]
    X_test = test_df[feature_cols]
    y_test = test_df[target_col]
    return X_train, y_train, X_test, y_test


def main() -> None:
    ARTIFACT_DIR.mkdir(parents=True, exist_ok=True)
    spec = load_feature_spec()
    preprocessor = joblib.load(ARTIFACT_DIR / "preprocessor.joblib")

    clf = RandomForestClassifier(
        n_estimators=200,
        max_depth=20,
        n_jobs=-1,
        class_weight="balanced",
        random_state=42,
    )

    model = Pipeline([("preprocessor", preprocessor), ("clf", clf)])

    X_train, y_train, X_test, y_test = load_data()

    # Optional holdout from train for quick validation
    X_train_split, X_val, y_train_split, y_val = train_test_split(
        X_train, y_train, test_size=0.1, random_state=42, stratify=y_train
    )

    print("[fit] training model")
    model.fit(X_train_split, y_train_split)

    print("[eval] validation")
    val_report = classification_report(y_val, model.predict(X_val), output_dict=True)
    print(f"Validation F1 (attack class): {val_report['1']['f1-score']:.3f}")

    print("[eval] test")
    y_pred = model.predict(X_test)
    test_report = classification_report(y_test, y_pred, output_dict=True)
    cm = confusion_matrix(y_test, y_pred).tolist()

    metrics = {
        "validation": val_report,
        "test": test_report,
        "confusion_matrix": cm,
    }
    with open(ARTIFACT_DIR / "metrics.json", "w", encoding="utf-8") as f:
        json.dump(metrics, f, indent=2)
    print(f"[save] metrics -> {ARTIFACT_DIR / 'metrics.json'}")

    model_path = ARTIFACT_DIR / "model.joblib"
    joblib.dump(model, model_path)
    print(f"[save] model -> {model_path}")


if __name__ == "__main__":
    main()

