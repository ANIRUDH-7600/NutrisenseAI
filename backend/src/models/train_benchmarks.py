"""
Comprehensive Multi-Model Benchmark & Scientific Evaluation for NutriSense AI.
Compares 7 algorithm families across 3 targets on the Validation split (N = 33,153).
The locked test set (N = 33,069) remains untouched and unaccessed.

Algorithms evaluated:
1. Logistic Regression (Linear Reference)
2. Random Forest
3. Extra Trees
4. HistGradientBoosting (Sklearn Tree Ensemble)
5. XGBoost
6. CatBoost
7. LightGBM (Baseline)
8. LightGBM (Tuned + Domain Feature Engineered)
"""

import os
import sys
import time
import json
import numpy as np
import pandas as pd

from sklearn.pipeline import Pipeline
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler, OneHotEncoder
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier, ExtraTreesClassifier, HistGradientBoostingClassifier
from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    roc_auc_score,
    average_precision_score,
    brier_score_loss,
    confusion_matrix
)
from xgboost import XGBClassifier
from lightgbm import LGBMClassifier
from catboost import CatBoostClassifier

sys.path.insert(0, os.path.abspath("."))
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..")))

from src.features.build_features import transform_candidate_features_v2
from src.models.feature_engineering import DomainFeatureTransformer

DATA_PATH = "data/interim/cleaned_u5_with_targets.csv.gz"
if not os.path.exists(DATA_PATH) and os.path.exists(os.path.join("backend", DATA_PATH)):
    DATA_PATH = os.path.join("backend", DATA_PATH)

OUTPUT_JSON = "data/interim/model_benchmark_candidates.json"
OUTPUT_CSV = "data/interim/model_benchmark_candidates.csv"
if not os.path.exists("data/interim") and os.path.exists("backend/data/interim"):
    OUTPUT_JSON = os.path.join("backend", OUTPUT_JSON)
    OUTPUT_CSV = os.path.join("backend", OUTPUT_CSV)

RANDOM_SEED = 42
TARGETS = ["stunting", "underweight", "wasting"]
OPERATING_THRESHOLDS = {
    "stunting": 0.36,
    "underweight": 0.30,
    "wasting": 0.17
}


def build_preprocessor_base(cat_cols, num_cols):
    """Standard preprocessor without domain feature engineering."""
    num_pipe = Pipeline([
        ("imputer", SimpleImputer(strategy="median")),
        ("scaler", StandardScaler())
    ])
    cat_pipe = Pipeline([
        ("imputer", SimpleImputer(strategy="most_frequent")),
        ("onehot", OneHotEncoder(handle_unknown="ignore", sparse_output=False))
    ])
    return ColumnTransformer([
        ("num", num_pipe, num_cols),
        ("cat", cat_pipe, cat_cols)
    ])


def build_preprocessor_with_fe(cat_cols, num_cols, derived_cols):
    """Preprocessor that applies domain feature transformer first, then scales & encodes."""
    num_pipe = Pipeline([
        ("imputer", SimpleImputer(strategy="median")),
        ("scaler", StandardScaler())
    ])
    cat_pipe = Pipeline([
        ("imputer", SimpleImputer(strategy="most_frequent")),
        ("onehot", OneHotEncoder(handle_unknown="ignore", sparse_output=False))
    ])
    ct = ColumnTransformer([
        ("num", num_pipe, num_cols + derived_cols),
        ("cat", cat_pipe, cat_cols)
    ])
    return Pipeline([
        ("fe", DomainFeatureTransformer()),
        ("preprocessor", ct)
    ])


def get_candidate_models():
    """Returns candidate estimators with reproducible random states."""
    return [
        (
            "Logistic Regression",
            LogisticRegression(solver="lbfgs", max_iter=1000, random_state=RANDOM_SEED)
        ),
        (
            "Random Forest",
            RandomForestClassifier(
                n_estimators=100, max_depth=12, min_samples_leaf=10,
                random_state=RANDOM_SEED, n_jobs=-1
            )
        ),
        (
            "Extra Trees",
            ExtraTreesClassifier(
                n_estimators=100, max_depth=12, min_samples_leaf=10,
                random_state=RANDOM_SEED, n_jobs=-1
            )
        ),
        (
            "HistGradientBoosting",
            HistGradientBoostingClassifier(
                max_iter=100, max_depth=6, learning_rate=0.08,
                random_state=RANDOM_SEED
            )
        ),
        (
            "XGBoost",
            XGBClassifier(
                n_estimators=100, max_depth=5, learning_rate=0.08,
                subsample=0.8, colsample_bytree=0.8, eval_metric="logloss",
                random_state=RANDOM_SEED, n_jobs=-1
            )
        ),
        (
            "CatBoost",
            CatBoostClassifier(
                iterations=150, depth=6, learning_rate=0.08,
                verbose=0, random_seed=RANDOM_SEED, thread_count=-1
            )
        ),
        (
            "LightGBM (Baseline)",
            LGBMClassifier(
                n_estimators=100, max_depth=6, num_leaves=31, learning_rate=0.08,
                subsample=0.8, colsample_bytree=0.8,
                random_state=RANDOM_SEED, verbose=-1, n_jobs=-1
            )
        ),
        (
            "LightGBM (Tuned + Engineered)",
            LGBMClassifier(
                n_estimators=160, max_depth=6, num_leaves=31, learning_rate=0.05,
                subsample=0.85, colsample_bytree=0.75, min_child_samples=40,
                reg_alpha=0.1, reg_lambda=1.0,
                random_state=RANDOM_SEED, verbose=-1, n_jobs=-1
            )
        )
    ]


def run_benchmarks():
    print("=" * 70)
    print("STARTING SCIENTIFIC MODEL BENCHMARKING (VALIDATION PARTITION)")
    print("=" * 70)

    df = pd.read_csv(DATA_PATH)
    X_raw = transform_candidate_features_v2(df)

    cat_cols = [
        "child_age_group",
        "delivery_place_type",
        "drinking_water_type",
        "sanitation_facility_type",
        "state_id"
    ]
    num_cols = [c for c in X_raw.columns if c not in cat_cols]
    derived_cols = DomainFeatureTransformer().derived_feature_names

    train_mask = df["split"] == "train"
    val_mask = df["split"] == "val"

    print(f"Training samples:   {train_mask.sum():,}")
    print(f"Validation samples: {val_mask.sum():,}")

    benchmark_results = []

    for target in TARGETS:
        print(f"\n--- Target: {target.upper()} ---")
        thresh = OPERATING_THRESHOLDS[target]
        
        # Valid non-null target masks
        y_series = df[target]
        valid_train = train_mask & y_series.notna()
        valid_val = val_mask & y_series.notna()

        X_train = X_raw[valid_train]
        y_train = y_series[valid_train].astype(int).values
        X_val = X_raw[valid_val]
        y_val = y_series[valid_val].astype(int).values

        models = get_candidate_models()

        for model_name, clf in models:
            t0 = time.time()
            if "Tuned + Engineered" in model_name:
                pipeline = build_preprocessor_with_fe(cat_cols, num_cols, derived_cols)
                pipeline.steps.append(("classifier", clf))
            else:
                base_ct = build_preprocessor_base(cat_cols, num_cols)
                pipeline = Pipeline([
                    ("preprocessor", base_ct),
                    ("classifier", clf)
                ])

            pipeline.fit(X_train, y_train)
            train_sec = round(time.time() - t0, 2)

            y_probs = pipeline.predict_proba(X_val)[:, 1]
            y_preds = (y_probs >= thresh).astype(int)

            acc = float(accuracy_score(y_val, y_preds))
            prec = float(precision_score(y_val, y_preds, zero_division=0))
            rec = float(recall_score(y_val, y_preds, zero_division=0))
            f1 = float(f1_score(y_val, y_preds, zero_division=0))
            roc_auc = float(roc_auc_score(y_val, y_probs))
            pr_auc = float(average_precision_score(y_val, y_probs))
            brier = float(brier_score_loss(y_val, y_probs))
            cm = confusion_matrix(y_val, y_preds).tolist()

            row = {
                "target": target,
                "model": model_name,
                "operating_threshold": thresh,
                "val_samples": len(y_val),
                "accuracy": round(acc, 4),
                "precision": round(prec, 4),
                "recall": round(rec, 4),
                "f1_score": round(f1, 4),
                "roc_auc": round(roc_auc, 4),
                "pr_auc": round(pr_auc, 4),
                "brier_score": round(brier, 4),
                "train_time_sec": train_sec,
                "confusion_matrix": cm
            }
            benchmark_results.append(row)
            print(f"[{target[:5]}] {model_name:<30} | AUC: {roc_auc:.4f} | F1: {f1:.4f} | Rec: {rec:.4f} | Brier: {brier:.4f} | {train_sec}s")

    # Save to JSON and CSV
    with open(OUTPUT_JSON, "w", encoding="utf-8") as f:
        json.dump({
            "benchmark_date": "2026-10-12",
            "validation_sample_size": int(val_mask.sum()),
            "evaluation_split": "validation",
            "operating_thresholds": OPERATING_THRESHOLDS,
            "results": benchmark_results
        }, f, indent=2)

    df_out = pd.DataFrame(benchmark_results)
    df_out.to_csv(OUTPUT_CSV, index=False)
    print(f"\n[+] Benchmark complete. Saved to {OUTPUT_JSON} and {OUTPUT_CSV}")
    return benchmark_results


if __name__ == "__main__":
    run_benchmarks()
