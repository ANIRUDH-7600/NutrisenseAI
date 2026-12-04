"""
Domain Feature Engineering for NutriSense AI (Scenario A — Community Pre-Screening).

Constructs non-invasive, domain-informed clinical and epidemiological features
strictly derived from the approved 30 Scenario-A candidate features.
Zero direct anthropometric leakage (no hw2, hw3, hw70-hw73).
Zero sensitive social attribute leakage (no caste, religion, female household head).
Zero external clinical hardware required.
"""

import re
from typing import List, Optional
import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, TransformerMixin

CANONICAL_WATER_TYPES = {
    "Improved_Piped",
    "Improved_Groundwater_Bottled",
    "Unimproved_Surface",
    "Unimproved_Surface_Other",
}

UNIMPROVED_WATER_CATEGORIES = {
    "Unimproved_Surface",
    "Unimproved_Surface_Other",
}

CANONICAL_SANITATION_TYPES = {
    "Flush_Toilet",
    "Pit_Latrine",
    "Open_Defecation_None",
    "Other_Facility",
}

UNIMPROVED_SANITATION_CATEGORIES = {
    "Open_Defecation_None",
    "Other_Facility",
}

_WATER_NORMALIZATION_MAP = {
    "improved_piped": "Improved_Piped",
    "piped": "Improved_Piped",
    "improved_groundwater_bottled": "Improved_Groundwater_Bottled",
    "groundwater": "Improved_Groundwater_Bottled",
    "unimproved_surface": "Unimproved_Surface",
    "surface": "Unimproved_Surface",
    "surface_water": "Unimproved_Surface",
    "unimproved": "Unimproved_Surface",
    "unimproved_surface_other": "Unimproved_Surface_Other",
}

_SANITATION_NORMALIZATION_MAP = {
    "flush_toilet": "Flush_Toilet",
    "flush": "Flush_Toilet",
    "pit_latrine": "Pit_Latrine",
    "pit": "Pit_Latrine",
    "open_defecation_none": "Open_Defecation_None",
    "open_defecation": "Open_Defecation_None",
    "open": "Open_Defecation_None",
    "other_facility": "Other_Facility",
    "other": "Other_Facility",
    "unimproved": "Other_Facility",
}


def normalize_water_category(value) -> Optional[str]:
    """Normalizes a drinking water category string to its canonical Schema A category."""
    if value is None or (isinstance(value, float) and np.isnan(value)):
        return None
    key = re.sub(r"[\s\-]+", "_", str(value).strip().lower())
    if not key or key == "nan":
        return None
    return _WATER_NORMALIZATION_MAP.get(key, str(value).strip())


def normalize_sanitation_category(value) -> Optional[str]:
    """Normalizes a sanitation facility category string to its canonical Schema A category."""
    if value is None or (isinstance(value, float) and np.isnan(value)):
        return None
    key = re.sub(r"[\s\-]+", "_", str(value).strip().lower())
    if not key or key == "nan":
        return None
    return _SANITATION_NORMALIZATION_MAP.get(key, str(value).strip())

DERIVED_FEATURE_NAMES = [
    "mother_underweight",
    "mother_overweight",
    "teenage_mother_first_birth",
    "reproductive_years_span",
    "low_birth_weight",
    "morbidity_burden",
    "has_any_morbidity",
    "infant_under_6m",
    "toddler_6_to_23m",
    "adequate_anc",
    "short_birth_interval",
    "wash_vulnerability_score"
]


class DomainFeatureTransformer(BaseEstimator, TransformerMixin):
    """
    Leakage-free transformer that enriches the 30 raw candidate features
    with 12 clinically and epidemiologically validated derived features.
    """

    def __init__(self):
        self.derived_feature_names = DERIVED_FEATURE_NAMES

    def fit(self, X: pd.DataFrame, y=None):
        return self

    def transform(self, X: pd.DataFrame) -> pd.DataFrame:
        """
        Transforms input dataframe X (containing the 30 raw features)
        by calculating derived indicators.
        """
        if not isinstance(X, pd.DataFrame):
            # If passed as numpy array or similar, wrap with appropriate column names
            raise TypeError("DomainFeatureTransformer requires a pandas DataFrame input.")

        df_out = X.copy()

        # Ensure standard candidate columns exist if raw dict or unconstructed df was passed
        if "child_age_group" not in df_out.columns and "child_age_months" in df_out.columns:
            def _age_grp(m):
                try:
                    val = float(m)
                    if val < 6: return "00_05_mo"
                    elif val < 12: return "06_11_mo"
                    elif val < 24: return "12_23_mo"
                    elif val < 36: return "24_35_mo"
                    elif val < 48: return "36_47_mo"
                    else: return "48_59_mo"
                except Exception:
                    return "24_35_mo"
            df_out["child_age_group"] = df_out["child_age_months"].apply(_age_grp)

        if "is_firstborn" not in df_out.columns:
            bo = pd.to_numeric(df_out.get("birth_order", 1), errors="coerce").fillna(1)
            df_out["is_firstborn"] = (bo == 1).astype(float)

        if "birth_weight_missing" not in df_out.columns:
            bw = pd.to_numeric(df_out.get("birth_weight_kg", np.nan), errors="coerce")
            df_out["birth_weight_missing"] = bw.isna().astype(float)

        if "mother_bmi_missing" not in df_out.columns:
            mbmi = pd.to_numeric(df_out.get("mother_bmi", np.nan), errors="coerce")
            df_out["mother_bmi_missing"] = mbmi.isna().astype(float)

        if "anc_visits_missing" not in df_out.columns:
            anc = pd.to_numeric(df_out.get("anc_visits_count", np.nan), errors="coerce")
            df_out["anc_visits_missing"] = anc.isna().astype(float)

        # 1. Maternal BMI categories (WHO adult BMI cutoffs)
        # mother_underweight: BMI < 18.5
        # mother_overweight: BMI >= 25.0
        mother_bmi = pd.to_numeric(df_out["mother_bmi"], errors="coerce")
        df_out["mother_underweight"] = (mother_bmi < 18.5).astype(float)
        df_out["mother_overweight"] = (mother_bmi >= 25.0).astype(float)
        # If mother_bmi was missing, set flag features to 0.0
        df_out.loc[mother_bmi.isna(), "mother_underweight"] = 0.0
        df_out.loc[mother_bmi.isna(), "mother_overweight"] = 0.0

        # 2. Maternal reproductive history
        # Teenage pregnancy (< 18 at first birth)
        mother_age_fb = pd.to_numeric(df_out["mother_age_first_birth"], errors="coerce")
        df_out["teenage_mother_first_birth"] = (mother_age_fb < 18.0).astype(float)
        df_out.loc[mother_age_fb.isna(), "teenage_mother_first_birth"] = 0.0

        # Reproductive span (mother_age_years - mother_age_first_birth)
        mother_age = pd.to_numeric(df_out["mother_age_years"], errors="coerce")
        rep_span = mother_age - mother_age_fb
        rep_span = rep_span.clip(lower=0.0, upper=40.0)
        df_out["reproductive_years_span"] = rep_span.fillna(0.0)

        # 3. Low birth weight indicator (WHO cutoff < 2.5 kg)
        bw_kg = pd.to_numeric(df_out["birth_weight_kg"], errors="coerce")
        df_out["low_birth_weight"] = ((bw_kg > 0) & (bw_kg < 2.5)).astype(float)
        df_out.loc[bw_kg.isna(), "low_birth_weight"] = 0.0

        # 4. Morbidity burden (composite infectious illness count: diarrhea + fever + cough)
        d = pd.to_numeric(df_out.get("diarrhea_recent", 0), errors="coerce").fillna(0.0)
        f = pd.to_numeric(df_out.get("fever_recent", 0), errors="coerce").fillna(0.0)
        c = pd.to_numeric(df_out.get("cough_recent", 0), errors="coerce").fillna(0.0)
        morbidity_sum = d + f + c
        df_out["morbidity_burden"] = morbidity_sum
        df_out["has_any_morbidity"] = (morbidity_sum > 0).astype(float)

        # 5. Critical vulnerability age windows
        # Infant under 6 months (predominantly breastfeeding phase)
        child_age = pd.to_numeric(df_out["child_age_months"], errors="coerce").fillna(0.0)
        df_out["infant_under_6m"] = (child_age < 6.0).astype(float)
        # Toddler 6-23 months (complementary feeding transition phase)
        df_out["toddler_6_to_23m"] = ((child_age >= 6.0) & (child_age < 24.0)).astype(float)

        # 6. Adequate Antenatal Care (WHO recommended >= 4 visits)
        anc = pd.to_numeric(df_out["anc_visits_count"], errors="coerce")
        df_out["adequate_anc"] = (anc >= 4.0).astype(float)
        df_out.loc[anc.isna(), "adequate_anc"] = 0.0

        # 7. Short birth interval (< 24 months, if not firstborn)
        interval = pd.to_numeric(df_out["preceding_birth_interval_months"], errors="coerce")
        firstborn = pd.to_numeric(df_out["is_firstborn"], errors="coerce").fillna(0.0)
        short_bi = ((interval < 24.0) & (firstborn == 0.0)).astype(float)
        df_out["short_birth_interval"] = short_bi.fillna(0.0)

        # 8. WASH Vulnerability Score (0 to 4 scale based on household environment)
        # Canonical unimproved water sources
        normalized_water = df_out["drinking_water_type"].apply(normalize_water_category)
        unimproved_water = normalized_water.isin(UNIMPROVED_WATER_CATEGORIES).astype(float)
        # Canonical unimproved/vulnerable sanitation facilities
        normalized_san = df_out["sanitation_facility_type"].apply(normalize_sanitation_category)
        unimproved_san = normalized_san.isin(UNIMPROVED_SANITATION_CATEGORIES).astype(float)
        # No electricity
        no_elec = (pd.to_numeric(df_out["has_electricity"], errors="coerce").fillna(1.0) == 0.0).astype(float)
        # Unclean cooking fuel
        unclean_fuel = (pd.to_numeric(df_out["clean_cooking_fuel"], errors="coerce").fillna(1.0) == 0.0).astype(float)

        wash_score = unimproved_water + unimproved_san + no_elec + unclean_fuel
        df_out["wash_vulnerability_score"] = wash_score

        return df_out
