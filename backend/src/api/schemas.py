"""
Pydantic schemas for request validation and response serialization.
NutriSense AI Scenario A Community Pre-Screening API (v2.0.0, 30 features).
"""

import re
from typing import Dict, Any, List, Optional, Union
from pydantic import BaseModel, Field, ConfigDict, model_validator, field_validator


# Excluded anthropometric, clinical, survey leakage variables, and sensitive social attributes
PROHIBITED_VARS = {
    "hw70", "hw71", "hw72", "hw73",
    "hw70_clean", "hw71_clean", "hw72_clean", "hw73_clean",
    "hw2", "hw3", "hw2_clean", "hw3_clean",
    "hw4", "hw5", "hw6", "hw7", "hw8", "hw9", "hw10", "hw11", "hw12",
    "hw13", "hw57", "v457",
    "stunting", "underweight", "wasting",
    "stunting_severe", "underweight_severe", "wasting_severe",
    "v001", "v002", "v003", "v005", "v021", "v022", "sample_weight",
    # Four excluded sensitive social attributes
    "household_head_female", "caste_category", "religion_category", "mother_education_level"
}

ALLOWED_AGE_GROUPS = {"00_05_mo", "06_11_mo", "12_23_mo", "24_35_mo", "36_47_mo", "48_59_mo"}
ALLOWED_DELIVERY_PLACES = {"Home_Delivery", "Public_Facility", "Private_Facility", "Other"}
ALLOWED_WATER_TYPES = {"Improved_Piped", "Improved_Groundwater_Bottled", "Unimproved_Surface_Other", "Unimproved_Surface"}
ALLOWED_TOILET_TYPES = {"Flush_Toilet", "Pit_Latrine", "Open_Defecation_None", "Other_Facility"}


class ChildScreeningRequest(BaseModel):
    """
    Scenario A v2 Community Pre-Screening Child Profile Request (30 Features).
    Accepts exclusively non-invasive demographic, maternal, household, and morbidity features.
    Strictly forbids sensitive social attributes, extra unapproved fields, and anthropometric leakage.
    """
    model_config = ConfigDict(extra="forbid")

    # Metadata / Identification (Non-ML feature)
    child_name: Optional[str] = Field("Anonymous Child", max_length=100, description="Optional child's name or alias for record keeping.")

    # 1. Child Demographics
    child_age_months: float = Field(..., ge=0, le=59, description="Child's exact age in completed months (0 to 59).")
    child_age_group: Optional[str] = Field(None, description="Optional clinical age bracket (e.g. '12_23_mo'). Derived if omitted.")
    child_sex_male: int = Field(..., ge=0, le=1, description="Biological sex (1=Male, 0=Female).")
    birth_order: float = Field(..., ge=1, description="Birth order relative to mother's full birth history (>= 1).")
    is_multiple_birth: Optional[int] = Field(0, ge=0, le=1, description="Twin/multiple birth indicator (1=Multiple, 0=Single).")
    is_firstborn: Optional[int] = Field(None, ge=0, le=1, description="Firstborn indicator (1=Firstborn, 0=Later born). Derived if omitted.")
    preceding_birth_interval_months: Optional[float] = Field(None, ge=0, description="Months since previous live birth (None/NaN for firstborn).")

    # 2. Birth Characteristics
    birth_size_ordinal: Optional[float] = Field(None, ge=1, le=5, description="Mother's subjective birth size rating (1=Very large to 5=Very small).")
    birth_weight_kg: Optional[float] = Field(None, ge=0.5, le=7.0, description="Birth weight in kg (None/NaN if unrecorded/missing).")
    birth_weight_missing: Optional[int] = Field(None, ge=0, le=1, description="Birth weight missingness flag (1=Missing, 0=Recorded). Derived if omitted.")
    delivery_place_type: Optional[str] = Field("Other", description="Delivery location ('Home_Delivery', 'Public_Facility', 'Private_Facility', 'Other').")

    # 3. Feeding & Recent Morbidities
    still_breastfeeding: float = Field(..., ge=0, le=1, description="Child is currently breastfeeding (1=Yes, 0=No).")
    diarrhea_recent: float = Field(..., ge=0, le=1, description="Recent diarrhea episode in past 2 weeks (1=Yes, 0=No).")
    fever_recent: float = Field(..., ge=0, le=1, description="Recent fever episode in past 2 weeks (1=Yes, 0=No).")
    cough_recent: float = Field(..., ge=0, le=1, description="Recent cough episode in past 2 weeks (1=Yes, 0=No).")

    # 4. Maternal Characteristics
    mother_age_years: float = Field(..., ge=12, le=55, description="Mother's age at interview in completed years (12 to 55).")
    mother_age_first_birth: float = Field(..., ge=10, le=50, description="Mother's age at first live birth in years (10 to 50).")
    mother_bmi: Optional[float] = Field(None, ge=10.0, le=60.0, description="Mother's body mass index in kg/m^2 (None/NaN if unmeasured).")
    mother_bmi_missing: Optional[int] = Field(None, ge=0, le=1, description="Maternal BMI missingness flag (1=Missing, 0=Recorded). Derived if omitted.")
    total_children_born: float = Field(..., ge=1, description="Total number of children ever born to mother (>= 1).")
    anc_visits_count: Optional[float] = Field(None, ge=0, description="Number of antenatal care visits during pregnancy (None/NaN if missing).")
    anc_visits_missing: Optional[int] = Field(None, ge=0, le=1, description="ANC visits missingness flag (1=Missing, 0=Recorded). Derived if omitted.")

    # 5. Household Socioeconomics & Environment
    wealth_quintile: float = Field(..., ge=1, le=5, description="Household wealth index quintile (1=Poorest to 5=Richest).")
    is_rural: float = Field(..., ge=0, le=1, description="Place of residence (1=Rural, 0=Urban).")
    drinking_water_type: Optional[str] = Field("Improved_Piped", description="JMP water category ('Improved_Piped', 'Improved_Groundwater_Bottled', 'Unimproved_Surface_Other', 'Unimproved_Surface').")
    sanitation_facility_type: Optional[str] = Field("Flush_Toilet", description="JMP sanitation category ('Flush_Toilet', 'Pit_Latrine', 'Open_Defecation_None', 'Other_Facility').")
    has_electricity: float = Field(..., ge=0, le=1, description="Household has electricity connection (1=Yes, 0=No).")
    clean_cooking_fuel: float = Field(..., ge=0, le=1, description="Household uses clean cooking fuel (1=Yes [LPG/Electricity/Biogas], 0=Solid/Biomass).")
    household_size: float = Field(..., ge=1, description="Total number of usual household members (>= 1).")
    state_id: Union[int, str] = Field(..., description="Administrative State / Union Territory identifier (1 to 36).")

    @field_validator("child_age_group")
    @classmethod
    def validate_age_group(cls, v: Optional[str]) -> Optional[str]:
        if v is not None and v not in ALLOWED_AGE_GROUPS:
            raise ValueError(f"child_age_group '{v}' is invalid. Allowed: {sorted(list(ALLOWED_AGE_GROUPS))}.")
        return v

    @field_validator("delivery_place_type")
    @classmethod
    def validate_delivery_place(cls, v: Optional[str]) -> str:
        if v is None:
            return "Other"
        norm_map = {
            "home": "Home_Delivery", "home_delivery": "Home_Delivery",
            "public": "Public_Facility", "public_facility": "Public_Facility",
            "health_facility_public": "Public_Facility",
            "private": "Private_Facility", "private_facility": "Private_Facility",
            "health_facility_private": "Private_Facility", "other": "Other"
        }
        v_norm = norm_map.get(str(v).lower(), str(v))
        if v_norm not in ALLOWED_DELIVERY_PLACES:
            raise ValueError(f"delivery_place_type '{v}' is invalid. Allowed: {sorted(list(ALLOWED_DELIVERY_PLACES))}.")
        return v_norm

    @field_validator("drinking_water_type")
    @classmethod
    def validate_water(cls, v: Optional[str]) -> str:
        if v is None:
            return "Improved_Piped"
        norm_map = {
            "improved_piped": "Improved_Piped",
            "piped": "Improved_Piped",
            "improved_groundwater_bottled": "Improved_Groundwater_Bottled",
            "groundwater": "Improved_Groundwater_Bottled",
            "unimproved_surface_other": "Unimproved_Surface_Other",
            "unimproved_surface": "Unimproved_Surface",
            "surface": "Unimproved_Surface"
        }
        cleaned = re.sub(r"[\s\-]+", "_", str(v).strip().lower())
        v_norm = norm_map.get(cleaned, str(v).strip())
        if v_norm not in ALLOWED_WATER_TYPES:
            raise ValueError(f"drinking_water_type '{v}' is invalid. Allowed: {sorted(list(ALLOWED_WATER_TYPES))}.")
        return v_norm

    @field_validator("sanitation_facility_type")
    @classmethod
    def validate_sanitation(cls, v: Optional[str]) -> str:
        if v is None:
            return "Flush_Toilet"
        norm_map = {
            "flush": "Flush_Toilet", "flush_toilet": "Flush_Toilet",
            "pit": "Pit_Latrine", "pit_latrine": "Pit_Latrine",
            "open": "Open_Defecation_None", "open_defecation": "Open_Defecation_None",
            "open_defecation_none": "Open_Defecation_None",
            "other": "Other_Facility", "other_facility": "Other_Facility"
        }
        cleaned = re.sub(r"[\s\-]+", "_", str(v).strip().lower())
        v_norm = norm_map.get(cleaned, str(v).strip())
        if v_norm not in ALLOWED_TOILET_TYPES:
            raise ValueError(f"sanitation_facility_type '{v}' is invalid. Allowed: {sorted(list(ALLOWED_TOILET_TYPES))}.")
        return v_norm

    @field_validator("state_id")
    @classmethod
    def validate_state(cls, v: Union[int, str]) -> int:
        try:
            sid = int(v)
            if not (1 <= sid <= 36):
                raise ValueError(f"state_id must be an administrative integer between 1 and 36, got {sid}.")
            return sid
        except (ValueError, TypeError) as e:
            raise ValueError(f"state_id must be an administrative integer between 1 and 36, got {v}.") from e

    @model_validator(mode="before")
    @classmethod
    def check_prohibited_variables(cls, data: Any) -> Any:
        """Strictly rejects any prohibited anthropometric, survey, or sensitive social variables."""
        if isinstance(data, dict):
            found_prohibited = set(data.keys()).intersection(PROHIBITED_VARS)
            if found_prohibited:
                raise ValueError(
                    f"Prohibited variable(s) supplied: {sorted(list(found_prohibited))}. "
                    "Direct anthropometric measurements, survey design variables, and sensitive social attributes "
                    "are strictly forbidden in Scenario A v2."
                )
        return data

    @model_validator(mode="after")
    def check_logical_consistency(self) -> "ChildScreeningRequest":
        """Validates biological and logical consistency."""
        if self.mother_age_first_birth > self.mother_age_years:
            raise ValueError(
                f"mother_age_first_birth ({self.mother_age_first_birth}) cannot exceed mother_age_years ({self.mother_age_years})."
            )
        if self.birth_order > self.total_children_born:
            raise ValueError(
                f"birth_order ({self.birth_order}) cannot exceed total_children_born ({self.total_children_born})."
            )
        return self


class TargetScreeningPrediction(BaseModel):
    """Screening prediction for an individual undernutrition target."""
    probability: float = Field(..., ge=0.0, le=1.0, description="Unrounded predicted risk probability.")
    threshold: float = Field(..., ge=0.0, le=1.0, description="Pre-specified locked decision threshold.")
    screen_positive: bool = Field(..., description="Screening outcome: True if probability >= threshold, else False.")
    decision_rule: Optional[str] = Field("probability >= threshold", description="Deterministic decision boundary rule.")
    model_family: Optional[str] = Field("LightGBM", description="Underlying model family.")
    condition: Optional[str] = Field("unweighted", description="Model training class weighting condition.")


class ScreeningResponse(BaseModel):
    """Structured response for child screening prediction."""
    success: bool = True
    child_name: Optional[str] = "Anonymous Child"
    model_version: str = "nutrisense-scenario-a-v1.0.0"
    feature_schema_version: str = "scenario-a-30-v1"
    predictions: Dict[str, TargetScreeningPrediction]


class HealthResponse(BaseModel):
    """General service health status."""
    status: str = "healthy"


class ScreeningRecord(BaseModel):
    """Stored screening assessment record in MongoDB with user ownership."""
    screening_id: str
    user_id: Optional[str] = None
    child_name: Optional[str] = "Anonymous Child"
    created_at: str
    inputs: Dict[str, Any]
    predictions: Dict[str, Any]
    triage: Optional[Dict[str, Any]] = None
    model_version: Optional[str] = None
    feature_schema_version: Optional[str] = None


class ScreeningListResponse(BaseModel):
    """List of recent screening records."""
    total: int
    screenings: List[ScreeningRecord]


class ModelHealthResponse(BaseModel):
    """Readiness and model integrity diagnostic status."""
    status: str
    model_version: str
    registry_version: str
    feature_schema_version: str
    model_family: str
    targets: List[str]
    model_integrity_verified: bool


class MetadataResponse(BaseModel):
    """Public application and model provenance metadata."""
    application_name: str
    model_version: str
    feature_schema_version: str
    scenario: str
    model_family: str
    target_names: List[str]
    threshold_values: Dict[str, float]
    disclaimer: str


class ErrorDetail(BaseModel):
    code: str
    message: str
    details: Optional[List[Any]] = None


class ErrorResponse(BaseModel):
    success: bool = False
    error: ErrorDetail


# ==============================================================================
# Authentication Schemas (Phase 1)
# ==============================================================================

EMAIL_REGEX = re.compile(r"^[a-zA-Z0-9_.+-]+@[a-zA-Z0-9-]+\.[a-zA-Z0-9-.]+$")
DEFAULT_USER_ROLE = "health_worker"
ALLOWED_SELF_REGISTRATION_ROLES = {DEFAULT_USER_ROLE}


class UserRegisterRequest(BaseModel):
    """Registration request payload for health worker account creation."""
    model_config = ConfigDict(extra="forbid")

    name: str = Field(..., min_length=2, max_length=100, description="Full name of health worker or clinician.")
    email: str = Field(..., max_length=255, description="Unique account email address.")
    password: str = Field(..., min_length=8, max_length=128, description="Account password (min 8 characters).")
    confirm_password: Optional[str] = Field(None, max_length=128, description="Password confirmation.")
    role: Optional[str] = Field(DEFAULT_USER_ROLE, description="Account authorization role (restricted to default health_worker on self-registration).")

    @field_validator("role")
    @classmethod
    def validate_self_registration_role(cls, v: Optional[str]) -> str:
        if v is None:
            return DEFAULT_USER_ROLE
        normalized = v.strip().lower()
        if not normalized:
            return DEFAULT_USER_ROLE
        if normalized not in ALLOWED_SELF_REGISTRATION_ROLES:
            raise ValueError(
                "Clients cannot self-assign elevated or custom roles during registration. "
                "Elevated roles require authorized administrative provisioning."
            )
        return DEFAULT_USER_ROLE

    @field_validator("name")
    @classmethod
    def sanitize_name(cls, v: str) -> str:
        name = v.strip()
        if len(name) < 2:
            raise ValueError("Name must be at least 2 characters long.")
        return name

    @field_validator("email")
    @classmethod
    def validate_and_normalize_email(cls, v: str) -> str:
        email = v.strip().lower()
        if not EMAIL_REGEX.match(email):
            raise ValueError("Invalid email address format.")
        return email

    @field_validator("password")
    @classmethod
    def validate_password_strength(cls, v: str) -> str:
        if len(v) < 8:
            raise ValueError("Password must be at least 8 characters long.")
        if len(v) > 128:
            raise ValueError("Password cannot exceed 128 characters.")
        has_letter = any(c.isalpha() for c in v)
        has_digit = any(c.isdigit() for c in v)
        if not (has_letter and has_digit):
            raise ValueError("Password must contain at least one letter and one number.")
        return v

    @model_validator(mode="after")
    def check_password_match(self) -> "UserRegisterRequest":
        if self.confirm_password is not None and self.password != self.confirm_password:
            raise ValueError("Passwords do not match.")
        return self


class UserLoginRequest(BaseModel):
    """Login credentials payload."""
    model_config = ConfigDict(extra="forbid")

    email: str = Field(..., description="Registered account email.")
    password: str = Field(..., description="Account password.")

    @field_validator("email")
    @classmethod
    def normalize_email(cls, v: str) -> str:
        return v.strip().lower()


class UserResponse(BaseModel):
    """Public user identity information (strictly excludes password_hash)."""
    user_id: str = Field(..., description="Unique internal user identifier.")
    name: str = Field(..., description="Full user name.")
    email: str = Field(..., description="Normalized email address.")
    role: str = Field("health_worker", description="User role.")
    created_at: Optional[str] = Field(None, description="Account creation timestamp (ISO 8601 UTC).")
    is_active: bool = Field(True, description="Account active status.")


class TokenResponse(BaseModel):
    """Authentication token response issued upon successful login or registration."""
    access_token: str = Field(..., description="Cryptographically signed JWT bearer token.")
    token_type: str = Field("bearer", description="Token authorization type.")
    expires_in: int = Field(..., description="Token lifespan in seconds.")
    user: UserResponse = Field(..., description="Authenticated user profile.")


class LogoutResponse(BaseModel):
    """Structured response for successful logout and token revocation."""
    success: bool = Field(True, description="Indicates whether logout succeeded.")
    message: str = Field("Successfully logged out.", description="User-facing confirmation message.")


# ==============================================================================
# Phase 8: Explainability, Recommendations & What-If Simulation Schemas
# ==============================================================================

class ExplainabilityRequest(BaseModel):
    """Payload for observation-level TreeSHAP feature attribution."""
    model_config = ConfigDict(extra="ignore")
    inputs: Dict[str, Any] = Field(..., description="Child screening inputs (30 Scenario-A features).")
    target: Optional[str] = Field(None, description="Optional target ('stunting', 'underweight', 'wasting'). If omitted, explains all 3.")


class ExplainabilityResponse(BaseModel):
    """Observation-level TreeSHAP explanation response."""
    success: bool = True
    overall_risk_level: Optional[str] = None
    screen_positive_count: Optional[int] = None
    targets: Optional[Dict[str, Any]] = None
    # If single target requested:
    target: Optional[str] = None
    predicted_probability: Optional[float] = None
    predicted_probability_pct: Optional[float] = None
    threshold: Optional[float] = None
    threshold_pct: Optional[float] = None
    screen_positive: Optional[bool] = None
    risk_level: Optional[str] = None
    model_confidence_pct: Optional[float] = None
    assessment: Optional[str] = None
    top_contributing_factors: Optional[List[Dict[str, Any]]] = None
    risk_increasing_factors: Optional[List[Dict[str, Any]]] = None
    risk_reducing_factors: Optional[List[Dict[str, Any]]] = None
    actionable_improvements: Optional[List[Dict[str, Any]]] = None
    all_features: Optional[List[Dict[str, Any]]] = None


ALLOWED_RECOMMENDATION_TARGETS = {"stunting", "underweight", "wasting"}


class RecommendationPredictionSummary(BaseModel):
    """Validated prediction summary passed to the nutrition recommendation engine."""
    model_config = ConfigDict(extra="ignore")
    screen_positive: bool = False
    probability: float = Field(0.0, ge=0.0, le=1.0)


class RecommendationRequest(BaseModel):
    """Payload for personalized nutrition and care recommendations."""
    model_config = ConfigDict(extra="forbid")
    inputs: ChildScreeningRequest = Field(..., description="Child screening inputs adhering to Scenario A.")
    predictions: Optional[Dict[str, RecommendationPredictionSummary]] = Field(
        None, description="Screening prediction results keyed by stunting, underweight, or wasting."
    )

    @field_validator("predictions")
    @classmethod
    def validate_prediction_targets(
        cls, v: Optional[Dict[str, RecommendationPredictionSummary]]
    ) -> Optional[Dict[str, RecommendationPredictionSummary]]:
        if v is None:
            return v
        invalid_targets = set(v.keys()) - ALLOWED_RECOMMENDATION_TARGETS
        if invalid_targets:
            raise ValueError(
                f"Invalid prediction target(s): {sorted(list(invalid_targets))}. "
                f"Allowed: {sorted(list(ALLOWED_RECOMMENDATION_TARGETS))}."
            )
        return v


class RecommendationResponse(BaseModel):
    """Personalized pediatric nutrition and care recommendation response."""
    success: bool = True
    disclaimer: str
    child_profile: Dict[str, Any]
    malnutrition_risk_summary: Dict[str, Any]
    daily_targets: Dict[str, Any]
    nutrient_assessment: List[Dict[str, Any]]
    dietary_guidance: Dict[str, Any]
    food_recommendations: List[Dict[str, Any]]
    top_priorities: List[Dict[str, Any]]


class WhatIfRequest(BaseModel):
    """Payload for What-If scenario counterfactual risk simulation."""
    model_config = ConfigDict(extra="ignore")
    original_inputs: Dict[str, Any] = Field(..., description="Original child screening inputs.")
    scenario_inputs: Dict[str, Any] = Field(..., description="Modified counterfactual inputs.")


class WhatIfResponse(BaseModel):
    """Counterfactual scenario simulation comparative response."""
    success: bool = True
    disclaimer: str
    changed_features: List[Dict[str, Any]]
    summary: Dict[str, Any]
    comparisons: Dict[str, Any]


class ModelPerformanceResponse(BaseModel):
    """Research evaluation metrics and algorithmic benchmark response."""
    success: bool = True
    dataset_profile: Dict[str, Any]
    champion_models: Dict[str, Any]
    benchmark_comparison: List[Dict[str, Any]]
    evaluation_principles: Dict[str, Any]
    model_versioning: Optional[Dict[str, Any]] = None
    before_vs_after_comparison: Optional[List[Dict[str, Any]]] = None
    candidate_models_benchmark: Optional[List[Dict[str, Any]]] = None
    calibration_summary: Optional[Dict[str, Any]] = None
    calibration_analysis: Optional[Dict[str, Any]] = None
    ablation_study: Optional[List[Dict[str, Any]]] = None
    threshold_optimization: Optional[Dict[str, Any]] = None
    subgroup_analysis: Optional[Dict[str, Any]] = None
    feature_stability: Optional[Dict[str, Any]] = None
    statistical_significance: Optional[Dict[str, Any]] = None
    error_analysis: Optional[Dict[str, Any]] = None





