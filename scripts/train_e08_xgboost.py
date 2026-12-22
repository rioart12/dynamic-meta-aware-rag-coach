"""Script to Train and Serialize the Pre-Registered E01 XGBoost Draft Model
========================================================================
Trains the locked SET_B (20 features) XGBoost classifier on the historical
MLBB tournament match features (candidate_features.csv) using exact E01
hyperparameters (max_depth=2, learning_rate=0.05, n_estimators=100, seed=42).

Outputs:
- app/models/artifacts/xgboost_draft_model.json (Trained XGBoost model)
- app/models/artifacts/model_metadata.json (Feature names, importance, metrics)
"""

from __future__ import annotations

import json
from pathlib import Path
import numpy as np
import pandas as pd
from sklearn.impute import SimpleImputer
from xgboost import XGBClassifier

BASE_DIR = Path(".")
FEATURES_FILE = BASE_DIR / "mlbb_dynamic_dataset" / "processed" / "candidate_features.csv"
FEATURE_SETS_FILE = BASE_DIR / "mlbb_dynamic_dataset" / "processed" / "feature_sets.json"
ARTIFACTS_DIR = BASE_DIR / "app" / "models" / "artifacts"


def train_and_serialize():
    print("=" * 70)
    print("TRAINING PRE-REGISTERED E01 XGBOOST MODEL (SET B, 20 FEATURES)")
    print("=" * 70)

    ARTIFACTS_DIR.mkdir(parents=True, exist_ok=True)

    if not FEATURES_FILE.exists():
        raise FileNotFoundError(f"Feature matrix not found: {FEATURES_FILE}")

    with open(FEATURE_SETS_FILE, "r", encoding="utf-8") as f:
        fsets = json.load(f)

    feature_list = fsets["set_b_moderate"]["features"]
    print(f"Loaded SET B feature definitions: {len(feature_list)} features")

    df = pd.read_csv(FEATURES_FILE)
    print(f"Loaded match feature dataset: {df.shape} (Matches: {len(df)})")

    # Features and Target
    X = df[feature_list].copy()
    y = df["is_blue_win"].values

    # Preprocessing with median imputer
    imputer = SimpleImputer(strategy="median")
    X_imputed = imputer.fit_transform(X)

    # Pre-registered E01 XGBoost configuration
    model = XGBClassifier(
        n_estimators=100,
        max_depth=2,
        learning_rate=0.05,
        subsample=0.8,
        colsample_bytree=0.8,
        reg_alpha=0.5,
        reg_lambda=2.0,
        objective="binary:logistic",
        eval_metric="logloss",
        random_state=42,
        n_jobs=-1,
    )

    model.fit(X_imputed, y)
    print("XGBoost model training completed successfully.")

    # Model evaluation on historical training data
    train_preds = model.predict(X_imputed)
    train_probs = model.predict_proba(X_imputed)[:, 1]
    train_acc = float(np.mean(train_preds == y))
    print(f"Historical Fit Accuracy: {train_acc:.2%}")

    # Feature Importance
    importances = model.feature_importances_
    feat_imp = sorted(zip(feature_list, importances), key=lambda x: x[1], reverse=True)
    print("\nTop Contributing Features (Gain/Weight):")
    for feat, imp in feat_imp[:8]:
        print(f"  - {feat:<28}: {imp:.4f}")

    # Save model
    model_path = ARTIFACTS_DIR / "xgboost_draft_model.json"
    model.save_model(str(model_path))
    print(f"\nSaved XGBoost model to: {model_path}")

    # Save metadata & median values for imputation
    meta = {
        "model_type": "XGBClassifier",
        "feature_set": "SET_B_MODERATE",
        "n_features": len(feature_list),
        "features": feature_list,
        "medians": {feat: float(imputer.statistics_[i]) for i, feat in enumerate(feature_list)},
        "hyperparameters": {
            "n_estimators": 100,
            "max_depth": 2,
            "learning_rate": 0.05,
            "subsample": 0.8,
            "colsample_bytree": 0.8,
            "reg_alpha": 0.5,
            "reg_lambda": 2.0,
            "objective": "binary:logistic",
            "random_state": 42,
        },
        "feature_importance": {feat: float(imp) for feat, imp in feat_imp},
        "training_sample_count": len(df),
        "dataset_version": "EXP-BASE-v1.0",
        "target": "is_blue_win",
    }

    meta_path = ARTIFACTS_DIR / "model_metadata.json"
    with open(meta_path, "w", encoding="utf-8") as f:
        json.dump(meta, f, indent=2)
    print(f"Saved model metadata to: {meta_path}")
    print("=" * 70)


if __name__ == "__main__":
    train_and_serialize()
