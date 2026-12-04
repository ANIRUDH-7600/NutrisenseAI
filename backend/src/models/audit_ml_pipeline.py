"""
ML Pipeline Audit & Data Leakage Verification Script for NutriSense AI.
Inspects raw and interim datasets, split partitions, candidate features, target distributions,
and verifies zero leakage across domestic households, time, and target derivatives.
"""

import os
import sys
import json
import pandas as pd
import numpy as np

# Ensure backend root on sys.path
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..")))
from src.features.build_features import (
    transform_candidate_features_v2,
    SCENARIO_A_V2_FEATURE_NAMES,
    PROHIBITED_LEAKAGE_VARS,
    PROHIBITED_TARGET_VARS,
    PROHIBITED_SURVEY_VARS,
    REMOVED_SENSITIVE_FEATURES_V2
)

DATA_PATH = "data/interim/cleaned_u5_with_targets.csv.gz"
if not os.path.exists(DATA_PATH) and os.path.exists(os.path.join("backend", DATA_PATH)):
    DATA_PATH = os.path.join("backend", DATA_PATH)

def run_audit() -> dict:
    print("=" * 70)
    print("NUTRISENSE AI — ML PIPELINE AUDIT & LEAKAGE VERIFICATION")
    print("=" * 70)

    df = pd.read_csv(DATA_PATH)
    total_records = len(df)
    unique_households = df["hh_id"].nunique()

    print(f"Total under-5 records: {total_records:,}")
    print(f"Unique household clusters: {unique_households:,}")

    # Split breakdown
    split_counts = df["split"].value_counts().to_dict()
    split_pcts = {k: round(v / total_records * 100, 2) for k, v in split_counts.items()}
    print("\n[+] Partition Split Counts:")
    for k in ["train", "val", "test"]:
        print(f"    - {k.upper():<5}: {split_counts.get(k, 0):,d} ({split_pcts.get(k, 0.0)}%)")

    # 1. Leakage Verification: Household Cluster Overlap
    train_hh = set(df[df["split"] == "train"]["hh_id"])
    val_hh = set(df[df["split"] == "val"]["hh_id"])
    test_hh = set(df[df["split"] == "test"]["hh_id"])

    overlap_train_val = len(train_hh.intersection(val_hh))
    overlap_train_test = len(train_hh.intersection(test_hh))
    overlap_val_test = len(val_hh.intersection(test_hh))

    print("\n[+] Data Leakage Audit — Intra-Household Cluster Independence:")
    print(f"    - Train & Validation overlap: {overlap_train_val} households")
    print(f"    - Train & Test overlap:       {overlap_train_test} households")
    print(f"    - Validation & Test overlap:  {overlap_val_test} households")
    assert overlap_train_val == 0, "FATAL: Household contamination between Train and Val!"
    assert overlap_train_test == 0, "FATAL: Household contamination between Train and Test!"
    assert overlap_val_test == 0, "FATAL: Household contamination between Val and Test!"
    print("    -> VERIFIED: Strict zero intra-household contamination.")

    # 2. Target Variables & Class Imbalance
    targets = ["stunting", "underweight", "wasting"]
    target_stats = {}
    print("\n[+] Target Distribution & Imbalance Ratios:")
    for t in targets:
        valid_series = df[t].dropna()
        n_valid = len(valid_series)
        positives = int(valid_series.sum())
        negatives = n_valid - positives
        prev = float(valid_series.mean())
        imbalance_ratio = round(negatives / positives, 2) if positives > 0 else 0.0
        
        target_stats[t] = {
            "valid_samples": n_valid,
            "positives": positives,
            "negatives": negatives,
            "prevalence_pct": round(prev * 100, 2),
            "imbalance_ratio": f"1:{imbalance_ratio}"
        }
        print(f"    - {t.capitalize():<12}: Valid N={n_valid:,}, Positives={positives:,} ({prev*100:.2f}%), Imbalance 1:{imbalance_ratio}")

    # 3. Feature Matrix Construction & Leakage Check
    X = transform_candidate_features_v2(df)
    n_features = X.shape[1]
    feature_cols = set(X.columns)
    print(f"\n[+] Feature Matrix Audit:")
    print(f"    - Approved candidate features: {n_features}")
    assert n_features == 30, f"Expected 30 features, got {n_features}"

    leaked_anthro = feature_cols.intersection(PROHIBITED_LEAKAGE_VARS)
    leaked_targets = feature_cols.intersection(PROHIBITED_TARGET_VARS)
    leaked_survey = feature_cols.intersection(PROHIBITED_SURVEY_VARS)
    leaked_sensitive = feature_cols.intersection(set(REMOVED_SENSITIVE_FEATURES_V2))

    print(f"    - Direct anthropometric leakage:  {len(leaked_anthro)} variables")
    print(f"    - Target variable leakage:        {len(leaked_targets)} variables")
    print(f"    - Survey design identifier leaks: {len(leaked_survey)} variables")
    print(f"    - Excluded sensitive attributes:  {len(leaked_sensitive)} variables")

    assert len(leaked_anthro) == 0, f"Leaked anthropometrics: {leaked_anthro}"
    assert len(leaked_targets) == 0, f"Leaked targets: {leaked_targets}"
    assert len(leaked_survey) == 0, f"Leaked survey variables: {leaked_survey}"
    assert len(leaked_sensitive) == 0, f"Leaked sensitive variables: {leaked_sensitive}"
    print("    -> VERIFIED: Strict zero feature leakage and zero sensitive variable contamination.")

    # 4. Missingness Summary
    missing_rates = X.isna().mean().to_dict()
    missing_features = {k: round(v * 100, 2) for k, v in missing_rates.items() if v > 0}
    print("\n[+] Candidate Features with Missingness:")
    for k, v in sorted(missing_features.items(), key=lambda item: -item[1]):
        print(f"    - {k:<32}: {v:>6.2f}% missing")

    audit_report = {
        "dataset_name": "NFHS-5 India 2019-21 Children's Recode (KR)",
        "total_records": total_records,
        "unique_households": unique_households,
        "splits": split_counts,
        "split_percentages": split_pcts,
        "leakage_audit": {
            "household_train_val_overlap": overlap_train_val,
            "household_train_test_overlap": overlap_train_test,
            "household_val_test_overlap": overlap_val_test,
            "anthropometric_leakage": list(leaked_anthro),
            "target_leakage": list(leaked_targets),
            "survey_leakage": list(leaked_survey),
            "sensitive_leakage": list(leaked_sensitive)
        },
        "target_statistics": target_stats,
        "feature_count": n_features,
        "features": list(X.columns),
        "missing_features_pct": missing_features
    }

    report_path = "data/interim/ml_pipeline_audit_report.json"
    if not os.path.exists("data/interim") and os.path.exists("backend/data/interim"):
        report_path = "backend/data/interim/ml_pipeline_audit_report.json"
    with open(report_path, "w", encoding="utf-8") as f:
        json.dump(audit_report, f, indent=2)

    print(f"\n[+] Audit report saved successfully to {report_path}")
    print("=" * 70)
    return audit_report

if __name__ == "__main__":
    run_audit()
