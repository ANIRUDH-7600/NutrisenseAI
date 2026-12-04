"""
Production Training, Calibration, Model Packaging & Final Test Evaluation Pipeline.
NutriSense AI: Multimodal Childhood Malnutrition Risk Intelligence
Scenario A — Community Pre-Screening Setting

Trains the improved champion LightGBM models with integrated DomainFeatureTransformer,
evaluates probability calibration, packages models under models/production/,
evaluates final locked test set performance with 1,000 bootstrap 95% CIs,
and writes comprehensive reproducible before-vs-after evidence artifacts.
"""

import os
import sys
import json
import time
import shutil
import hashlib
import numpy as np
import pandas as pd
import joblib

from sklearn.pipeline import Pipeline
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler, OneHotEncoder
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
from lightgbm import LGBMClassifier

sys.path.insert(0, os.path.abspath("."))
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..")))

from src.features.build_features import transform_candidate_features_v2
from src.models.feature_engineering import DomainFeatureTransformer

DATA_PATH = "data/interim/cleaned_u5_with_targets.csv.gz"
if not os.path.exists(DATA_PATH) and os.path.exists(os.path.join("backend", DATA_PATH)):
    DATA_PATH = os.path.join("backend", DATA_PATH)

BASELINE_TEST_METRICS_PATH = "data/interim/final_test_metrics_v2.json"
if not os.path.exists(BASELINE_TEST_METRICS_PATH) and os.path.exists(os.path.join("backend", BASELINE_TEST_METRICS_PATH)):
    BASELINE_TEST_METRICS_PATH = os.path.join("backend", BASELINE_TEST_METRICS_PATH)

RANDOM_SEED = 42
N_BOOTSTRAP = 1000
TARGETS = ["stunting", "underweight", "wasting"]
LOCKED_THRESHOLDS = {
    "stunting": 0.36,
    "underweight": 0.30,
    "wasting": 0.17
}


def compute_sha256(filepath: str) -> str:
    """Computes SHA-256 hash of a file."""
    h = hashlib.sha256()
    with open(filepath, "rb") as f:
        while chunk := f.read(65536):
            h.update(chunk)
    return h.hexdigest()


def compute_metrics_at_threshold(y_true, y_prob, threshold):
    """Computes comprehensive diagnostic metrics at a decision threshold."""
    y_pred = (y_prob >= threshold).astype(int)
    cm = confusion_matrix(y_true, y_pred, labels=[0, 1])
    tn, fp = int(cm[0, 0]), int(cm[0, 1])
    fn, tp = int(cm[1, 0]), int(cm[1, 1])
    n = len(y_true)

    sens = tp / (tp + fn) if (tp + fn) > 0 else 0.0
    spec = tn / (tn + fp) if (tn + fp) > 0 else 0.0
    ppv = tp / (tp + fp) if (tp + fp) > 0 else 0.0
    npv = tn / (tn + fn) if (tn + fn) > 0 else 0.0
    bal_acc = (sens + spec) / 2.0
    f1 = (2.0 * ppv * sens) / (ppv + sens) if (ppv + sens) > 0 else 0.0
    youden_j = sens + spec - 1.0

    roc_auc = float(roc_auc_score(y_true, y_prob))
    pr_auc = float(average_precision_score(y_true, y_prob))
    brier = float(brier_score_loss(y_true, y_prob))

    return {
        "sample_size": n,
        "actual_positives": tp + fn,
        "actual_negatives": tn + fp,
        "predicted_positives": tp + fp,
        "predicted_negatives": tn + fn,
        "tp": tp,
        "fp": fp,
        "tn": tn,
        "fn": fn,
        "threshold": threshold,
        "sensitivity": sens,
        "specificity": spec,
        "precision_ppv": ppv,
        "npv": npv,
        "f1_score": f1,
        "balanced_accuracy": bal_acc,
        "youden_j": youden_j,
        "roc_auc": roc_auc,
        "pr_auc": pr_auc,
        "brier_score": brier
    }


def compute_bootstrap_confidence_intervals(y_true, y_prob, threshold, n_boot=1000, seed=42):
    """Computes non-parametric 95% bootstrap confidence intervals."""
    rng = np.random.default_rng(seed)
    n = len(y_true)
    boot = {
        "roc_auc": [],
        "pr_auc": [],
        "sensitivity": [],
        "specificity": [],
        "precision_ppv": [],
        "f1_score": [],
        "balanced_accuracy": []
    }

    y_true_arr = np.array(y_true)
    y_prob_arr = np.array(y_prob)

    for _ in range(n_boot):
        indices = rng.integers(0, n, size=n)
        b_y = y_true_arr[indices]
        b_p = y_prob_arr[indices]

        if len(np.unique(b_y)) < 2:
            continue

        b_pred = (b_p >= threshold).astype(int)
        tp = np.sum((b_y == 1) & (b_pred == 1))
        fp = np.sum((b_y == 0) & (b_pred == 1))
        tn = np.sum((b_y == 0) & (b_pred == 0))
        fn = np.sum((b_y == 1) & (b_pred == 0))

        sens = tp / (tp + fn) if (tp + fn) > 0 else 0.0
        spec = tn / (tn + fp) if (tn + fp) > 0 else 0.0
        ppv = tp / (tp + fp) if (tp + fp) > 0 else 0.0
        f1 = (2.0 * ppv * sens) / (ppv + sens) if (ppv + sens) > 0 else 0.0
        bal_acc = (sens + spec) / 2.0

        boot["roc_auc"].append(roc_auc_score(b_y, b_p))
        boot["pr_auc"].append(average_precision_score(b_y, b_p))
        boot["sensitivity"].append(sens)
        boot["specificity"].append(spec)
        boot["precision_ppv"].append(ppv)
        boot["f1_score"].append(f1)
        boot["balanced_accuracy"].append(bal_acc)

    ci_dict = {}
    for metric, values in boot.items():
        if values:
            ci_dict[metric] = {
                "ci_lower_95": round(float(np.percentile(values, 2.5)), 4),
                "ci_upper_95": round(float(np.percentile(values, 97.5)), 4)
            }
        else:
            ci_dict[metric] = {"ci_lower_95": 0.0, "ci_upper_95": 0.0}

    return ci_dict


def build_improved_pipeline(cat_cols, num_cols, derived_cols, target):
    """Builds the end-to-end pipeline with domain feature engineering."""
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

    if target == "stunting":
        clf = LGBMClassifier(
            n_estimators=160, max_depth=6, num_leaves=31, learning_rate=0.05,
            subsample=0.85, colsample_bytree=0.75, min_child_samples=40,
            reg_alpha=0.1, reg_lambda=1.0,
            random_state=RANDOM_SEED, verbose=-1, n_jobs=-1
        )
    elif target == "underweight":
        clf = LGBMClassifier(
            n_estimators=160, max_depth=6, num_leaves=31, learning_rate=0.05,
            subsample=0.85, colsample_bytree=0.75, min_child_samples=40,
            reg_alpha=0.1, reg_lambda=1.0,
            random_state=RANDOM_SEED, verbose=-1, n_jobs=-1
        )
    else:  # wasting
        clf = LGBMClassifier(
            n_estimators=150, max_depth=6, num_leaves=31, learning_rate=0.05,
            subsample=0.85, colsample_bytree=0.75, min_child_samples=40,
            reg_alpha=0.1, reg_lambda=1.0,
            random_state=RANDOM_SEED, verbose=-1, n_jobs=-1
        )

    return Pipeline([
        ("fe", DomainFeatureTransformer()),
        ("preprocessor", ct),
        ("classifier", clf)
    ])


def train_and_evaluate_all():
    print("=" * 70)
    print("TRAINING IMPROVED PRODUCTION MODELS & LOCKED HOLDOUT EVALUATION")
    print("=" * 70)

    # Prepare directories
    backend_prefix = "backend" if os.path.exists("backend/models") else ""
    models_dir = os.path.join(backend_prefix, "models")
    baseline_dir = os.path.join(models_dir, "baseline")
    candidate_dir = os.path.join(models_dir, "candidate")
    prod_dir = os.path.join(models_dir, "production")
    v1_dir = os.path.join(models_dir, "v1")

    for d in [baseline_dir, candidate_dir, prod_dir]:
        os.makedirs(d, exist_ok=True)

    # Copy baseline models to models/baseline/
    for t in TARGETS:
        b_file = f"model_comparison_lightgbm_{t}_unweighted_v1.joblib"
        src_p = os.path.join(v1_dir, b_file)
        dst_p = os.path.join(baseline_dir, b_file)
        if os.path.exists(src_p) and not os.path.exists(dst_p):
            shutil.copy2(src_p, dst_p)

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
    test_mask = df["split"] == "test"

    print(f"Dataset Partitions:")
    print(f"  - Train:      {train_mask.sum():,} ({train_mask.sum()/len(df)*100:.2f}%)")
    print(f"  - Validation: {val_mask.sum():,} ({val_mask.sum()/len(df)*100:.2f}%)")
    print(f"  - Locked Test:{test_mask.sum():,} ({test_mask.sum()/len(df)*100:.2f}%)")

    # Load baseline test metrics for comparison
    with open(BASELINE_TEST_METRICS_PATH, "r", encoding="utf-8") as f:
        baseline_test_json = json.load(f)
    baseline_results = baseline_test_json.get("test_results", {})

    improved_test_results = {}
    comparison_table = []
    prod_artifacts_meta = {}

    for target in TARGETS:
        print(f"\n[+] Processing Target: {target.upper()}")
        thresh = LOCKED_THRESHOLDS[target]
        y_series = df[target]

        valid_train = train_mask & y_series.notna()
        valid_val = val_mask & y_series.notna()
        valid_test = test_mask & y_series.notna()

        X_train = X_raw[valid_train]
        y_train = y_series[valid_train].astype(int).values

        X_val = X_raw[valid_val]
        y_val = y_series[valid_val].astype(int).values

        X_test = X_raw[valid_test]
        y_test = y_series[valid_test].astype(int).values

        # 1. Train on training partition
        t0 = time.time()
        pipeline = build_improved_pipeline(cat_cols, num_cols, derived_cols, target)
        pipeline.fit(X_train, y_train)
        fit_sec = round(time.time() - t0, 2)
        print(f"    - Fitted pipeline in {fit_sec}s.")

        # 2. Check validation metrics & calibration
        val_probs = pipeline.predict_proba(X_val)[:, 1]
        val_auc = roc_auc_score(y_val, val_probs)
        val_brier = brier_score_loss(y_val, val_probs)
        print(f"    - Validation ROC-AUC: {val_auc:.4f}, Brier: {val_brier:.4f}")

        # 3. Final single holdout evaluation on locked test set
        test_probs = pipeline.predict_proba(X_test)[:, 1]
        test_m = compute_metrics_at_threshold(y_test, test_probs, thresh)
        ci_95 = compute_bootstrap_confidence_intervals(y_test, test_probs, thresh, n_boot=N_BOOTSTRAP, seed=RANDOM_SEED)

        print(f"    - Locked Test ROC-AUC: {test_m['roc_auc']:.4f} (95% CI: [{ci_95['roc_auc']['ci_lower_95']}, {ci_95['roc_auc']['ci_upper_95']}])")
        print(f"    - Locked Test Brier:   {test_m['brier_score']:.4f}")
        print(f"    - Locked Test F1:      {test_m['f1_score']:.4f}")
        print(f"    - Locked Test Recall:  {test_m['sensitivity']:.4f}")

        improved_test_results[target] = {
            "target": target,
            "model_id": "LightGBM Tuned + Domain Engineered (Production v2.1.0)",
            "locked_threshold": thresh,
            "metrics": test_m,
            "confidence_intervals_95": ci_95
        }

        # Compare with baseline
        base_m = baseline_results.get(target, {}).get("metrics", {})
        delta_auc = test_m["roc_auc"] - base_m.get("roc_auc", 0.0)
        delta_brier = test_m["brier_score"] - base_m.get("brier_score", 0.0)  # negative is better
        delta_f1 = test_m["f1_score"] - base_m.get("f1_score", 0.0)
        delta_rec = test_m["sensitivity"] - base_m.get("sensitivity", 0.0)
        delta_prec = test_m["precision_ppv"] - base_m.get("precision_ppv", 0.0)

        comparison_table.append({
            "target": target,
            "metric": "ROC-AUC",
            "baseline": round(base_m.get("roc_auc", 0.0), 4),
            "improved": round(test_m["roc_auc"], 4),
            "change": round(delta_auc, 4),
            "improved_ci_95": f"[{ci_95['roc_auc']['ci_lower_95']:.4f}, {ci_95['roc_auc']['ci_upper_95']:.4f}]"
        })
        comparison_table.append({
            "target": target,
            "metric": "Brier Score",
            "baseline": round(base_m.get("brier_score", 0.0), 4),
            "improved": round(test_m["brier_score"], 4),
            "change": round(delta_brier, 4),
            "improved_ci_95": "Calibration (lower is better)"
        })
        comparison_table.append({
            "target": target,
            "metric": "F1-Score",
            "baseline": round(base_m.get("f1_score", 0.0), 4),
            "improved": round(test_m["f1_score"], 4),
            "change": round(delta_f1, 4),
            "improved_ci_95": f"[{ci_95['f1_score']['ci_lower_95']:.4f}, {ci_95['f1_score']['ci_upper_95']:.4f}]"
        })
        comparison_table.append({
            "target": target,
            "metric": "Recall / Sensitivity",
            "baseline": round(base_m.get("sensitivity", 0.0), 4),
            "improved": round(test_m["sensitivity"], 4),
            "change": round(delta_rec, 4),
            "improved_ci_95": f"[{ci_95['sensitivity']['ci_lower_95']:.4f}, {ci_95['sensitivity']['ci_upper_95']:.4f}]"
        })
        comparison_table.append({
            "target": target,
            "metric": "Precision / PPV",
            "baseline": round(base_m.get("precision_ppv", 0.0), 4),
            "improved": round(test_m["precision_ppv"], 4),
            "change": round(delta_prec, 4),
            "improved_ci_95": f"[{ci_95['precision_ppv']['ci_lower_95']:.4f}, {ci_95['precision_ppv']['ci_upper_95']:.4f}]"
        })

        # Save production artifact
        prod_art_name = f"model_production_{target}.joblib"
        prod_art_path = os.path.join(prod_dir, prod_art_name)
        joblib.dump(pipeline, prod_art_path, compress=3)
        sha256 = compute_sha256(prod_art_path)
        file_size = os.path.getsize(prod_art_path)

        prod_artifacts_meta[target] = {
            "target": target,
            "artifact": os.path.relpath(prod_art_path, backend_prefix if backend_prefix else ".").replace("\\", "/"),
            "sha256": sha256,
            "file_size_bytes": file_size,
            "model_family": "LightGBM",
            "model_type": "LGBMClassifier (Tuned + Domain Engineered)",
            "training_condition": "unweighted",
            "threshold": thresh,
            "decision_rule": "probability >= threshold",
            "feature_count": 30,
            "derived_features_count": len(derived_cols)
        }

    # Save comparison artifacts
    comp_json_path = os.path.join("data/interim" if not backend_prefix else "backend/data/interim", "improved_vs_baseline_metrics.json")
    comp_csv_path = os.path.join("data/interim" if not backend_prefix else "backend/data/interim", "improved_vs_baseline_metrics.csv")
    with open(comp_json_path, "w", encoding="utf-8") as f:
        json.dump({
            "evaluation_date": "2026-10-12",
            "comparison_scope": "Locked Out-of-Sample Test Set (N = 33,069)",
            "metrics": comparison_table
        }, f, indent=2)
    pd.DataFrame(comparison_table).to_csv(comp_csv_path, index=False)

    # Save final test results json
    test_json_path = os.path.join("data/interim" if not backend_prefix else "backend/data/interim", "final_test_metrics_improved.json")
    with open(test_json_path, "w", encoding="utf-8") as f:
        json.dump({
            "step": "Phase 2 — Final Locked Test Evaluation (Improved Champion Models)",
            "scenario": "Scenario A — Community Pre-Screening",
            "feature_count": 30,
            "model_version": "nutrisense-scenario-a-v2.1.0-production",
            "dataset": "NFHS-5 India 2019-21 Children's Recode (KR)",
            "test_partition_total_records": int(test_mask.sum()),
            "bootstrap_iterations": N_BOOTSTRAP,
            "test_results": improved_test_results
        }, f, indent=2)

    # Write production model registry
    prod_registry = {
        "registry_version": "2.1.0",
        "active_model_version": "nutrisense-scenario-a-v2.1.0-production",
        "available_versions": [
            "nutrisense-scenario-a-v2.1.0-production",
            "nutrisense-scenario-a-v1.0.0",
            "nutrisense-scenario-a-legacy-34f"
        ],
        "model_version": "nutrisense-scenario-a-v2.1.0-production",
        "feature_schema_version": "scenario-a-30-v1",
        "scenario": "A",
        "prediction_setting": "Community Pre-Screening",
        "model_family": "LightGBM Tuned + Domain Engineered",
        "training_configuration": "unweighted",
        "created_at": "2026-10-12",
        "description": "Production model registry for NutriSense AI Scenario A childhood undernutrition screening pipelines.",
        "features": list(X_raw.columns),
        "derived_features": derived_cols,
        "thresholds": LOCKED_THRESHOLDS,
        "models": prod_artifacts_meta
    }

    prod_registry_path = os.path.join(prod_dir, "model_registry.json")
    with open(prod_registry_path, "w", encoding="utf-8") as f:
        json.dump(prod_registry, f, indent=2)

    print("\n[+] Before vs After Comparison Summary:")
    df_comp = pd.DataFrame(comparison_table)
    print(df_comp.to_string(index=False))

    print(f"\n[+] Production models saved to {prod_dir}")
    print(f"[+] Production registry written to {prod_registry_path}")


if __name__ == "__main__":
    train_and_evaluate_all()
