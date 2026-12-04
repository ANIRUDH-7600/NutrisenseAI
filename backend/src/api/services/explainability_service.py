"""
Explainability Service for NutriSense AI (Scenario A v2, 30 features).
Calculates real-time observation-level TreeSHAP feature attributions on locked LightGBM models.
Aggregates one-hot transformed column SHAP values back to candidate parent features
using Shapley additivity.
"""

import logging
from typing import Dict, Any, List, Optional
import numpy as np
import pandas as pd
import shap
from src.models.inference_pipeline import (
    load_model_pipelines,
    APPROVED_30_FEATURES,
    LOCKED_THRESHOLDS,
    validate_single_record,
)

logger = logging.getLogger("nutrisense_api")

# Human-readable labels and metadata for the approved 30 Scenario-A features
FEATURE_DISPLAY_METADATA: Dict[str, Dict[str, Any]] = {
    "child_age_months": {
        "label": "Child Age",
        "category": "Child Demographics",
        "actionable": False,
        "format": lambda v: f"{int(v)} months" if v is not None and not (isinstance(v, float) and np.isnan(v)) else "N/A"
    },
    "child_age_group": {
        "label": "Age Group Bracket",
        "category": "Child Demographics",
        "actionable": False,
        "format": lambda v: str(v).replace("_", " ") if v is not None else "N/A"
    },
    "child_sex_male": {
        "label": "Child Sex",
        "category": "Child Demographics",
        "actionable": False,
        "format": lambda v: "Male" if v == 1 else "Female"
    },
    "birth_order": {
        "label": "Birth Order",
        "category": "Child Demographics",
        "actionable": False,
        "format": lambda v: f"Child #{int(v)}" if v is not None and not (isinstance(v, float) and np.isnan(v)) else "N/A"
    },
    "is_multiple_birth": {
        "label": "Twin / Multiple Birth",
        "category": "Child Demographics",
        "actionable": False,
        "format": lambda v: "Multiple Birth" if v == 1 else "Single Birth"
    },
    "is_firstborn": {
        "label": "Firstborn Child",
        "category": "Child Demographics",
        "actionable": False,
        "format": lambda v: "Firstborn" if v == 1 else "Later-born"
    },
    "preceding_birth_interval_months": {
        "label": "Preceding Birth Interval",
        "category": "Child Demographics",
        "actionable": False,
        "format": lambda v: f"{int(v)} months" if v is not None and not (isinstance(v, float) and np.isnan(v)) else "Firstborn / None"
    },
    "birth_size_ordinal": {
        "label": "Size at Birth",
        "category": "Child Health History",
        "actionable": False,
        "format": lambda v: {1: "Very Large", 2: "Larger Than Average", 3: "Average", 4: "Smaller Than Average", 5: "Very Small"}.get(int(v), f"Scale {v}") if v is not None and not (isinstance(v, float) and np.isnan(v)) else "N/A"
    },
    "birth_weight_kg": {
        "label": "Birth Weight",
        "category": "Child Health History",
        "actionable": False,
        "format": lambda v: f"{float(v):.2f} kg" if v is not None and not (isinstance(v, float) and np.isnan(v)) else "Unrecorded"
    },
    "birth_weight_missing": {
        "label": "Birth Weight Missing",
        "category": "Child Health History",
        "actionable": False,
        "format": lambda v: "Yes" if v == 1 else "No"
    },
    "delivery_place_type": {
        "label": "Place of Delivery",
        "category": "Maternal & Perinatal",
        "actionable": False,
        "format": lambda v: str(v).replace("_", " ") if v is not None else "N/A"
    },
    "still_breastfeeding": {
        "label": "Current Breastfeeding",
        "category": "Feeding Practices",
        "actionable": True,
        "format": lambda v: "Currently Breastfed" if v == 1 else "Not Currently Breastfed"
    },
    "diarrhea_recent": {
        "label": "Recent Diarrheal Episode",
        "category": "Recent Morbidity",
        "actionable": True,
        "format": lambda v: "Yes (Had Diarrhea)" if v == 1 else "No Diarrhea"
    },
    "fever_recent": {
        "label": "Recent Fever Episode",
        "category": "Recent Morbidity",
        "actionable": True,
        "format": lambda v: "Yes (Had Fever)" if v == 1 else "No Fever"
    },
    "cough_recent": {
        "label": "Recent Cough / ARI",
        "category": "Recent Morbidity",
        "actionable": True,
        "format": lambda v: "Yes (Had Cough/ARI)" if v == 1 else "No Cough"
    },
    "mother_age_years": {
        "label": "Mother's Age",
        "category": "Maternal Profile",
        "actionable": False,
        "format": lambda v: f"{int(v)} years" if v is not None and not (isinstance(v, float) and np.isnan(v)) else "N/A"
    },
    "mother_age_first_birth": {
        "label": "Mother's Age at First Birth",
        "category": "Maternal Profile",
        "actionable": False,
        "format": lambda v: f"{int(v)} years" if v is not None and not (isinstance(v, float) and np.isnan(v)) else "N/A"
    },
    "mother_bmi": {
        "label": "Maternal BMI",
        "category": "Maternal Profile",
        "actionable": True,
        "format": lambda v: f"{float(v):.1f} kg/m²" if v is not None and not (isinstance(v, float) and np.isnan(v)) else "Unrecorded"
    },
    "mother_bmi_missing": {
        "label": "Maternal BMI Missing",
        "category": "Maternal Profile",
        "actionable": False,
        "format": lambda v: "Yes" if v == 1 else "No"
    },
    "total_children_born": {
        "label": "Total Children Born",
        "category": "Maternal Profile",
        "actionable": False,
        "format": lambda v: f"{int(v)} children" if v is not None and not (isinstance(v, float) and np.isnan(v)) else "N/A"
    },
    "anc_visits_count": {
        "label": "Antenatal Care (ANC) Visits",
        "category": "Maternal Healthcare",
        "actionable": True,
        "format": lambda v: f"{int(v)} visits" if v is not None and not (isinstance(v, float) and np.isnan(v)) else "Unrecorded"
    },
    "anc_visits_missing": {
        "label": "ANC Visits Missing",
        "category": "Maternal Healthcare",
        "actionable": False,
        "format": lambda v: "Yes" if v == 1 else "No"
    },
    "wealth_quintile": {
        "label": "Household Wealth Quintile",
        "category": "Socioeconomic & Environment",
        "actionable": False,
        "format": lambda v: {1: "Poorest", 2: "Poorer", 3: "Middle", 4: "Richer", 5: "Richest"}.get(int(v), f"Quintile {v}") if v is not None and not (isinstance(v, float) and np.isnan(v)) else "N/A"
    },
    "is_rural": {
        "label": "Place of Residence",
        "category": "Socioeconomic & Environment",
        "actionable": False,
        "format": lambda v: "Rural" if v == 1 else "Urban"
    },
    "drinking_water_type": {
        "label": "Drinking Water Source",
        "category": "Water & Sanitation",
        "actionable": True,
        "format": lambda v: str(v).replace("_", " ") if v is not None else "N/A"
    },
    "sanitation_facility_type": {
        "label": "Sanitation / Toilet Facility",
        "category": "Water & Sanitation",
        "actionable": True,
        "format": lambda v: str(v).replace("_", " ") if v is not None else "N/A"
    },
    "has_electricity": {
        "label": "Household Electricity",
        "category": "Household Environment",
        "actionable": False,
        "format": lambda v: "Connected" if v == 1 else "No Electricity"
    },
    "clean_cooking_fuel": {
        "label": "Clean Cooking Fuel",
        "category": "Household Environment",
        "actionable": True,
        "format": lambda v: "Clean Fuel (LPG/Electric)" if v == 1 else "Solid Biomass / Unclean"
    },
    "household_size": {
        "label": "Household Size",
        "category": "Household Environment",
        "actionable": False,
        "format": lambda v: f"{int(v)} members" if v is not None and not (isinstance(v, float) and np.isnan(v)) else "N/A"
    },
    "state_id": {
        "label": "State / Administrative Region",
        "category": "Geographic",
        "actionable": False,
        "format": lambda v: f"State Code {int(v)}" if v is not None and not (isinstance(v, float) and np.isnan(v)) else "N/A"
    }
}


def normalize_input_aliases(data: Dict[str, Any]) -> Dict[str, Any]:
    """Ensures incoming data dict has standard Scenario A v2 keys by mapping common aliases."""
    normalized = dict(data)
    alias_map = {
        "had_diarrhea_recently": "diarrhea_recent",
        "had_fever_recently": "fever_recent",
        "had_cough_recently": "cough_recent",
        "breastfeeding_current": "still_breastfeeding",
        "delivery_place": "delivery_place_type"
    }
    for old_k, new_k in alias_map.items():
        if old_k in normalized and new_k not in normalized:
            normalized[new_k] = normalized[old_k]
    return normalized


def aggregate_observation_shap(
    sv_transformed: np.ndarray,
    transformed_cols: List[str],
    original_features: List[str]
) -> np.ndarray:
    """
    Aggregates one-hot transformed column SHAP values back to their original 30 candidate features.
    Maintains strict Shapley additivity.
    """
    n_samples = sv_transformed.shape[0]
    n_orig = len(original_features)
    sv_original = np.zeros((n_samples, n_orig), dtype=float)

    for orig_idx, orig_col in enumerate(original_features):
        matching_indices = [
            t_idx for t_idx, t_col in enumerate(transformed_cols)
            if t_col == f"num__{orig_col}" or t_col.startswith(f"cat__{orig_col}_")
        ]
        if not matching_indices:
            continue
        sv_original[:, orig_idx] = sv_transformed[:, matching_indices].sum(axis=1)

    return sv_original


class ExplainabilityService:
    """Singleton service maintaining cached TreeExplainer instances for v2 models."""

    _instance: Optional["ExplainabilityService"] = None

    def __init__(self):
        self.explainers: Dict[str, Any] = {}
        self.transformed_feature_names: Dict[str, List[str]] = {}
        self._initialize_explainers()

    @classmethod
    def get_instance(cls) -> "ExplainabilityService":
        if cls._instance is None:
            cls._instance = cls()
        return cls._instance

    def _initialize_explainers(self) -> None:
        """Initializes and caches shap.TreeExplainer for each locked LightGBM pipeline."""
        pipelines = load_model_pipelines()
        for target, pipeline in pipelines.items():
            preprocessor = pipeline.named_steps["preprocessor"]
            classifier = pipeline.named_steps["classifier"]
            
            # Cache transformed feature names
            self.transformed_feature_names[target] = list(preprocessor.get_feature_names_out())
            
            # TreeExplainer runs on the underlying tree classifier
            explainer = shap.TreeExplainer(classifier)
            self.explainers[target] = explainer
        logger.info("ExplainabilityService: TreeExplainers successfully initialized for all targets.")

    def explain_prediction(
        self,
        input_data: Dict[str, Any],
        target_name: str = "stunting"
    ) -> Dict[str, Any]:
        """
        Computes exact observation-level TreeSHAP feature attributions for a single child screening record.
        """
        normalized_data = normalize_input_aliases(input_data)
        valid, errors, constructed = validate_single_record(normalized_data)
        if not valid:
            raise ValueError("; ".join(errors))

        pipelines = load_model_pipelines()
        if target_name not in pipelines:
            raise ValueError(f"Unknown target '{target_name}'. Allowed: {list(pipelines.keys())}")

        pipeline = pipelines[target_name]
        preprocessor = pipeline.named_steps["preprocessor"]
        classifier = pipeline.named_steps["classifier"]
        explainer = self.explainers[target_name]
        transformed_cols = self.transformed_feature_names[target_name]

        # Convert to 1-row DataFrame with exact 30 columns
        df_features = pd.DataFrame([constructed], columns=APPROVED_30_FEATURES)

        # 1. Transform raw input features through fitted ColumnTransformer
        X_trans = preprocessor.transform(df_features)

        # 2. Compute exact raw SHAP values (log-odds impact on class 1)
        shap_raw = explainer.shap_values(X_trans)
        if isinstance(shap_raw, list):
            # For some LightGBM binary versions, returns list [class0, class1]
            shap_vec = np.array(shap_raw[1])
        else:
            shap_vec = np.array(shap_raw)

        if shap_vec.ndim == 1:
            shap_vec = shap_vec.reshape(1, -1)

        # 3. Aggregate transformed one-hot SHAP values back to candidate 30 features
        orig_shap_matrix = aggregate_observation_shap(
            shap_vec,
            transformed_cols,
            APPROVED_30_FEATURES
        )
        orig_shap_values = orig_shap_matrix[0]

        # 4. Model probability and baseline
        prob = float(classifier.predict_proba(X_trans)[:, 1][0])
        threshold = LOCKED_THRESHOLDS[target_name]
        screen_positive = bool(prob >= threshold)
        base_value = float(explainer.expected_value) if hasattr(explainer, "expected_value") else 0.0

        # Assess risk level
        if prob >= threshold * 1.25:
            risk_level = "High"
        elif prob >= threshold:
            risk_level = "Moderate"
        elif prob >= threshold * 0.7:
            risk_level = "Mild / Borderline"
        else:
            risk_level = "Low"

        # Model operational margin (certainty metric)
        margin = abs(prob - threshold)
        confidence_pct = min(99.0, max(50.0, 50.0 + (margin / max(threshold, 1.0 - threshold)) * 50.0))

        # 5. Build feature contributions list
        contributions: List[Dict[str, Any]] = []
        for idx, feat_name in enumerate(APPROVED_30_FEATURES):
            val = constructed.get(feat_name)
            s_val = float(orig_shap_values[idx])
            meta = FEATURE_DISPLAY_METADATA.get(feat_name, {
                "label": feat_name,
                "category": "General",
                "actionable": False,
                "format": str
            })
            formatted_val = meta["format"](val)
            
            if s_val > 0.0001:
                direction = "increases_risk"
                symbol = "↑"
                desc = f"{meta['label']} ({formatted_val}) increased predicted risk"
            elif s_val < -0.0001:
                direction = "reduces_risk"
                symbol = "↓"
                desc = f"{meta['label']} ({formatted_val}) reduced predicted risk"
            else:
                direction = "neutral"
                symbol = "→"
                desc = f"{meta['label']} had neutral contribution"

            contributions.append({
                "feature": feat_name,
                "label": meta["label"],
                "category": meta["category"],
                "value": val if not (isinstance(val, float) and np.isnan(val)) else None,
                "formatted_value": formatted_val,
                "shap_value": round(s_val, 5),
                "abs_shap_value": round(abs(s_val), 5),
                "direction": direction,
                "symbol": symbol,
                "explanation": desc,
                "is_actionable": meta["actionable"]
            })

        # Rank all features by absolute SHAP impact
        ranked_contributions = sorted(contributions, key=lambda x: x["abs_shap_value"], reverse=True)

        # Top positive risk drivers (features that increased risk)
        top_risk_increasing = [c for c in ranked_contributions if c["direction"] == "increases_risk"][:8]

        # Top protective factors (features that reduced risk)
        top_risk_reducing = [c for c in ranked_contributions if c["direction"] == "reduces_risk"][:8]

        # Actionable areas to improve (modifiable features where contribution pushed risk higher)
        actionable_improvements = []
        for c in ranked_contributions:
            if c["is_actionable"] and c["direction"] == "increases_risk":
                advice = self._get_actionable_guidance(c["feature"], c["value"], target_name)
                actionable_improvements.append({
                    "feature": c["feature"],
                    "label": c["label"],
                    "current_value": c["formatted_value"],
                    "shap_contribution": c["shap_value"],
                    "priority": "High" if c["abs_shap_value"] >= 0.08 else "Moderate",
                    "guidance": advice
                })

        # Overall prediction assessment message
        assessment_msg = (
            f"The model estimates a {prob*100:.1f}% risk probability for {target_name.capitalize()}, "
            f"which is {'ABOVE' if screen_positive else 'BELOW'} the pre-specified operational screening threshold ({threshold*100:.1f}%). "
            f"Overall risk assessment: {risk_level}."
        )

        return {
            "target": target_name,
            "target_title": target_name.capitalize(),
            "predicted_probability": round(prob, 4),
            "predicted_probability_pct": round(prob * 100, 1),
            "threshold": threshold,
            "threshold_pct": round(threshold * 100, 1),
            "screen_positive": screen_positive,
            "risk_level": risk_level,
            "model_confidence_pct": round(confidence_pct, 1),
            "base_log_odds": round(base_value, 4),
            "assessment": assessment_msg,
            "top_contributing_factors": ranked_contributions[:12],
            "risk_increasing_factors": top_risk_increasing,
            "risk_reducing_factors": top_risk_reducing,
            "actionable_improvements": actionable_improvements,
            "all_features": ranked_contributions
        }

    def explain_all_targets(self, input_data: Dict[str, Any]) -> Dict[str, Any]:
        """Runs SHAP explanation across all three malnutrition targets."""
        normalized_data = normalize_input_aliases(input_data)
        results = {}
        for target in ["stunting", "underweight", "wasting"]:
            results[target] = self.explain_prediction(normalized_data, target_name=target)

        # Cross-target overall assessment
        total_positive = sum(1 for r in results.values() if r["screen_positive"])
        overall_level = "High" if total_positive >= 2 else ("Moderate" if total_positive == 1 else "Low")

        return {
            "success": True,
            "overall_risk_level": overall_level,
            "screen_positive_count": total_positive,
            "targets": results
        }

    def _get_actionable_guidance(self, feature: str, value: Any, target: str) -> str:
        """Generates evidence-backed guidance for actionable risk factors."""
        guidance_map = {
            "still_breastfeeding": "Promote continuation of breastfeeding alongside diverse age-appropriate complementary feeding.",
            "diarrhea_recent": "Administer Oral Rehydration Salts (ORS) and Zinc supplementation (20 mg/day for 14 days) per WHO/IAP protocols.",
            "fever_recent": "Seek primary healthcare consultation to rule out malaria, viral, or bacterial pediatric infections.",
            "cough_recent": "Evaluate for acute respiratory infection (ARI); ensure adequate warm hydration and clean indoor air.",
            "mother_bmi": "Support maternal nutrition with calorie and protein-dense foods, iron-folic acid, and lactation support.",
            "drinking_water_type": "Ensure water is boiled or treated with chlorine; use covered containers to avoid fecal recontamination.",
            "sanitation_facility_type": "Practice safe disposal of child feces, promote handwashing with soap before feeding and after defecation.",
            "clean_cooking_fuel": "Reduce indoor biomass smoke exposure; ensure adequate cross-ventilation during cooking.",
            "anc_visits_count": "Advocate for complete antenatal and postnatal care checkups at the nearest Anganwadi / Primary Health Centre."
        }
        return guidance_map.get(feature, "Discuss with local community health worker (ASHA/Anganwadi) for targeted support.")
