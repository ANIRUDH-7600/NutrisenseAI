import os
import json
import pytest
from fastapi.testclient import TestClient

from src.api.main import app

RESEARCH_DIR = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "research"))

def test_research_artifacts_exist():
    expected_files = [
        os.path.join(RESEARCH_DIR, "calibration", "calibration_analysis_report.json"),
        os.path.join(RESEARCH_DIR, "ablation", "ablation_study_results.json"),
        os.path.join(RESEARCH_DIR, "ablation", "ablation_study_results.csv"),
        os.path.join(RESEARCH_DIR, "thresholds", "threshold_optimization_report.json"),
        os.path.join(RESEARCH_DIR, "subgroup_analysis", "subgroup_performance_report.json"),
        os.path.join(RESEARCH_DIR, "subgroup_analysis", "subgroup_performance_report.csv"),
        os.path.join(RESEARCH_DIR, "feature_stability", "feature_stability_5fold.json"),
        os.path.join(RESEARCH_DIR, "error_analysis", "research_error_analysis.json"),
        os.path.join(RESEARCH_DIR, "statistical_comparison", "statistical_significance_report.json"),
        os.path.join(RESEARCH_DIR, "performance_ceiling_investigation.md"),
    ]
    for filepath in expected_files:
        assert os.path.exists(filepath), f"Expected research artifact missing: {filepath}"
        assert os.path.getsize(filepath) > 0, f"Artifact is empty: {filepath}"

def test_calibration_artifact_content():
    calib_file = os.path.join(RESEARCH_DIR, "calibration", "calibration_analysis_report.json")
    with open(calib_file, "r") as f:
        data = json.load(f)
    assert "results" in data
    for target in ["stunting", "underweight", "wasting"]:
        assert target in data["results"]
        target_calib = data["results"][target]
        assert "baseline" in target_calib
        assert "improved_uncalibrated" in target_calib
        assert "improved_calibrated_sigmoid" in target_calib
        assert "brier_score" in target_calib["baseline"]
        assert "calibration_slope" in target_calib["baseline"]
        assert "calibration_intercept" in target_calib["baseline"]
        assert "reliability_curve" in target_calib["baseline"]

def test_ablation_artifact_content():
    ablation_file = os.path.join(RESEARCH_DIR, "ablation", "ablation_study_results.json")
    with open(ablation_file, "r") as f:
        data = json.load(f)
    assert len(data) == 18  # 6 experiments * 3 targets
    experiment_prefixes = {row["experiment"].split("_")[0] + "_" + row["experiment"].split("_")[1] for row in data}
    assert experiment_prefixes == {"Exp_A", "Exp_B", "Exp_C", "Exp_D", "Exp_E", "Exp_F"}

def test_threshold_artifact_content():
    thresh_file = os.path.join(RESEARCH_DIR, "thresholds", "threshold_optimization_report.json")
    with open(thresh_file, "r") as f:
        data = json.load(f)
    for target in ["stunting", "underweight", "wasting"]:
        assert target in data
        assert "operating_modes" in data[target]
        modes = data[target]["operating_modes"]
        assert "balanced_max_f1" in modes
        assert "screening_triage_mode" in modes
        assert "high_specificity_mode" in modes
        assert "threshold_sweep_sample" in data[target]

def test_subgroup_artifact_content():
    subgroup_file = os.path.join(RESEARCH_DIR, "subgroup_analysis", "subgroup_performance_report.json")
    with open(subgroup_file, "r") as f:
        data = json.load(f)
    for target in ["stunting", "underweight", "wasting"]:
        assert target in data
        dimensions = {row["dimension"] for row in data[target]}
        assert "Age Bracket" in dimensions
        assert "Child Sex" in dimensions
        assert "Residential Setting" in dimensions
        assert "Wealth Quintile" in dimensions

def test_feature_stability_artifact_content():
    feat_file = os.path.join(RESEARCH_DIR, "feature_stability", "feature_stability_5fold.json")
    with open(feat_file, "r") as f:
        data = json.load(f)
    for target in ["stunting", "underweight", "wasting"]:
        assert target in data
        assert "top_10_stable_features" in data[target]
        assert len(data[target]["top_10_stable_features"]) == 10

def test_statistical_significance_content():
    stat_file = os.path.join(RESEARCH_DIR, "statistical_comparison", "statistical_significance_report.json")
    with open(stat_file, "r") as f:
        data = json.load(f)
    for target in ["stunting", "underweight", "wasting"]:
        assert target in data
        comp = data[target]
        assert "bootstrap_95_ci_delta" in comp
        assert "statistically_significant_at_005" in comp
        # 95% CIs must cross zero
        ci = comp["bootstrap_95_ci_delta"]
        assert ci[0] <= 0.0 <= ci[1]
        assert comp["statistically_significant_at_005"] is False

def test_error_analysis_content():
    err_file = os.path.join(RESEARCH_DIR, "error_analysis", "research_error_analysis.json")
    with open(err_file, "r") as f:
        data = json.load(f)
    for target in ["stunting", "underweight", "wasting"]:
        assert target in data
        assert "confusion_counts" in data[target]
        assert "feature_profiles" in data[target]
        assert "pathology_interpretation" in data[target]

def test_model_performance_api_endpoint():
    client = TestClient(app)
    response = client.get("/api/v1/model/performance")
    assert response.status_code == 200
    payload = response.json()
    assert payload["success"] is True
    
    # Check that all deep research fields are populated in the root payload
    assert "calibration_analysis" in payload and payload["calibration_analysis"] is not None
    assert "ablation_study" in payload and len(payload["ablation_study"]) > 0
    assert "threshold_optimization" in payload and payload["threshold_optimization"] is not None
    assert "subgroup_analysis" in payload and len(payload["subgroup_analysis"]) > 0
    assert "feature_stability" in payload and payload["feature_stability"] is not None
    assert "statistical_significance" in payload and payload["statistical_significance"] is not None
    assert "error_analysis" in payload and payload["error_analysis"] is not None
