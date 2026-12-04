"""
What-If Scenario Simulator Service for NutriSense AI.
Allows health workers to simulate counterfactual lifestyle, maternal, and environmental interventions.
Executes identical LightGBM model inference and TreeSHAP explainability without altering original assessments.
"""

import logging
from typing import Dict, Any, List, Optional
import numpy as np

import src.models.inference_pipeline as inference_pipeline
from src.api.services.explainability_service import (
    ExplainabilityService,
    FEATURE_DISPLAY_METADATA,
    normalize_input_aliases,
)

logger = logging.getLogger("nutrisense_api")

ACTIONABLE_SCENARIO_FIELDS = {
    "still_breastfeeding",
    "diarrhea_recent",
    "fever_recent",
    "cough_recent",
    "mother_bmi",
    "drinking_water_type",
    "sanitation_facility_type",
    "clean_cooking_fuel",
    "has_electricity",
    "anc_visits_count"
}


class ScenarioService:
    """Singleton service executing counterfactual What-If risk simulations."""

    _instance: Optional["ScenarioService"] = None

    @classmethod
    def get_instance(cls) -> "ScenarioService":
        if cls._instance is None:
            cls._instance = cls()
        return cls._instance

    def simulate_scenario(
        self,
        original_inputs: Dict[str, Any],
        scenario_inputs: Dict[str, Any]
    ) -> Dict[str, Any]:
        """
        Executes counterfactual simulation:
        1. Merges scenario overrides into original inputs
        2. Re-runs identical v2 LightGBM inference pipelines
        3. Computes TreeSHAP explanations for scenario
        4. Calculates exact risk probability deltas and status shifts
        5. Generates dynamic, model-derived explanation of why predictions changed
        """
        norm_orig = normalize_input_aliases(original_inputs)
        norm_scen_updates = normalize_input_aliases(scenario_inputs)

        # Merge scenario adjustments into full copy of original inputs
        merged_scenario = dict(norm_orig)
        for k, v in norm_scen_updates.items():
            if v is not None and v != "":
                merged_scenario[k] = v

        # Synchronize missingness flags with final values so stale flags from original_inputs
        # never override newly supplied valid values (or vice versa).
        optional_missing_pairs = (
            ("birth_weight_kg", "birth_weight_missing"),
            ("mother_bmi", "mother_bmi_missing"),
            ("anc_visits_count", "anc_visits_missing"),
        )
        for val_key, flag_key in optional_missing_pairs:
            if val_key in norm_scen_updates:
                scen_val = norm_scen_updates[val_key]
                if scen_val is None or scen_val == "" or (isinstance(scen_val, float) and np.isnan(scen_val)):
                    # If scenario explicitly clears an optional value to None, mark unavailable
                    if scen_val is None:
                        merged_scenario[val_key] = None
                        merged_scenario[flag_key] = 1
                else:
                    merged_scenario[flag_key] = 0

        # Validate both payloads before running model inference or TreeSHAP
        orig_valid, orig_errors, orig_constructed = inference_pipeline.validate_single_record(norm_orig)
        if not orig_valid:
            raise ValueError(f"Original inputs invalid: {'; '.join(orig_errors)}")

        scen_valid, scen_errors, scen_constructed = inference_pipeline.validate_single_record(merged_scenario)
        if not scen_valid:
            raise ValueError(f"Scenario inputs invalid: {'; '.join(scen_errors)}")

        # Use validated payloads with synchronized missingness flags for inference & SHAP
        norm_orig_sync = dict(orig_constructed)
        merged_scenario_sync = dict(scen_constructed)

        # 1. Run inference on original inputs
        orig_inference = inference_pipeline.predict_child_screening(norm_orig_sync)
        if not orig_inference.get("valid", False):
            raise ValueError(f"Original inputs invalid: {'; '.join(orig_inference.get('errors', []))}")

        # 2. Run inference on scenario inputs using EXACT SAME MODEL
        scen_inference = inference_pipeline.predict_child_screening(merged_scenario_sync)
        if not scen_inference.get("valid", False):
            raise ValueError(f"Scenario inputs invalid: {'; '.join(scen_inference.get('errors', []))}")

        # 3. Compute TreeSHAP explanations for both states
        explainer_svc = ExplainabilityService.get_instance()
        orig_shap = explainer_svc.explain_all_targets(norm_orig_sync)
        scen_shap = explainer_svc.explain_all_targets(merged_scenario_sync)

        # 4. Identify modified features
        changed_features: List[Dict[str, Any]] = []
        for feat, meta in FEATURE_DISPLAY_METADATA.items():
            val_orig = norm_orig_sync.get(feat)
            val_scen = merged_scenario_sync.get(feat)
            if val_orig != val_scen and not (
                (val_orig is None and val_scen is None) or 
                (isinstance(val_orig, float) and isinstance(val_scen, float) and np.isnan(val_orig) and np.isnan(val_scen))
            ):
                changed_features.append({
                    "feature": feat,
                    "label": meta["label"],
                    "original_value": meta["format"](val_orig),
                    "scenario_value": meta["format"](val_scen),
                    "is_actionable": meta["actionable"]
                })

        # 5. Target-by-target comparative analysis
        comparison_results: Dict[str, Any] = {}
        total_orig_positive = 0
        total_scen_positive = 0
        total_points_improved = 0.0

        for target in ["stunting", "underweight", "wasting"]:
            o_pred = orig_inference["predictions"][target]
            s_pred = scen_inference["predictions"][target]
            threshold = o_pred["threshold"]

            o_prob = float(o_pred["probability"])
            s_prob = float(s_pred["probability"])
            delta_prob = s_prob - o_prob  # negative delta = risk decreased
            points_improved = round((o_prob - s_prob) * 100, 2)  # positive = improvement
            total_points_improved += points_improved

            o_pos = o_pred["screen_positive"]
            s_pos = s_pred["screen_positive"]
            if o_pos:
                total_orig_positive += 1
            if s_pos:
                total_scen_positive += 1

            # Determine clinical status shift
            if o_pos and not s_pos:
                status_shift = "Improved: Shifted from Screen-Positive to Screen-Negative"
                badge = "success"
            elif not o_pos and s_pos:
                status_shift = "Worsened: Shifted from Screen-Negative to Screen-Positive"
                badge = "danger"
            elif points_improved >= 1.5:
                status_shift = f"Risk Reduced ({points_improved:+.1f} percentage points)"
                badge = "success"
            elif points_improved <= -1.5:
                status_shift = f"Risk Increased ({points_improved:+.1f} percentage points)"
                badge = "danger"
            else:
                status_shift = "Minimal Change (<1.5 percentage points)"
                badge = "neutral"

            # Dynamic explanation of target change from SHAP
            o_target_shap = {f["feature"]: f["shap_value"] for f in orig_shap["targets"][target]["all_features"]}
            s_target_shap = {f["feature"]: f["shap_value"] for f in scen_shap["targets"][target]["all_features"]}

            target_reasons = []
            for cf in changed_features:
                f_name = cf["feature"]
                s_before = o_target_shap.get(f_name, 0.0)
                s_after = s_target_shap.get(f_name, 0.0)
                s_diff = s_after - s_before  # negative = reduced log-odds contribution
                
                if s_diff < -0.01:
                    target_reasons.append(
                        f"{cf['label']} intervention ({cf['original_value']} -> {cf['scenario_value']}) reduced predicted log-odds by {abs(s_diff):.3f}."
                    )
                elif s_diff > 0.01:
                    target_reasons.append(
                        f"{cf['label']} alteration ({cf['original_value']} -> {cf['scenario_value']}) increased predicted log-odds by {s_diff:.3f}."
                    )

            if not target_reasons:
                if points_improved > 0:
                    target_reasons.append(f"Combined multivariate interaction reduced overall {target} probability.")
                elif points_improved < 0:
                    target_reasons.append(f"Combined multivariate interaction increased {target} risk.")
                else:
                    target_reasons.append("Simulated changes produced no detectable shift on this condition.")

            comparison_results[target] = {
                "target_title": target.capitalize(),
                "threshold": threshold,
                "original": {
                    "probability": round(o_prob, 4),
                    "probability_pct": round(o_prob * 100, 1),
                    "screen_positive": o_pos
                },
                "scenario": {
                    "probability": round(s_prob, 4),
                    "probability_pct": round(s_prob * 100, 1),
                    "screen_positive": s_pos
                },
                "delta_probability": round(delta_prob, 4),
                "improvement_percentage_points": points_improved,
                "status_shift": status_shift,
                "badge": badge,
                "target_reasons": target_reasons,
                "scenario_shap_top": scen_shap["targets"][target]["top_contributing_factors"][:5]
            }

        # 6. Overall multi-condition scenario assessment
        avg_improvement = round(total_points_improved / 3.0, 1)
        if total_scen_positive < total_orig_positive:
            overall_verdict = f"Substantial Improvement: Positive screening conditions reduced from {total_orig_positive} to {total_scen_positive}."
        elif avg_improvement >= 2.0:
            overall_verdict = f"Favorable Intervention: Average risk probability reduced by {avg_improvement} percentage points across all 3 conditions."
        elif avg_improvement <= -2.0:
            overall_verdict = f"Unfavorable Shift: Average risk probability increased by {abs(avg_improvement)} percentage points."
        else:
            overall_verdict = "Modest Effect: Intervention resulted in minimal composite variance across conditions."

        return {
            "success": True,
            "disclaimer": (
                "NutriSense AI scenario simulation uses statistical models for educational counterfactual "
                "analysis only. Results are not medical diagnoses or treatment guarantees."
            ),
            "changed_features": changed_features,
            "summary": {
                "original_positive_count": total_orig_positive,
                "scenario_positive_count": total_scen_positive,
                "average_risk_improvement_points": avg_improvement,
                "overall_verdict": overall_verdict
            },
            "comparisons": comparison_results
        }
