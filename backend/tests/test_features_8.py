"""
Test Suite for Feature 1 (Explainable AI Dashboard),
Feature 2 (Personalized Nutrition Recommendations),
and Feature 3 (What-If Scenario Simulator).
"""

import copy
import unittest
from unittest.mock import patch, AsyncMock, MagicMock
from fastapi.testclient import TestClient

from src.api.main import app
from src.api.security import create_access_token
from tests.test_inference_pipeline import get_sample_valid_input


class TestFeatures8(unittest.TestCase):
    """Verifies Explainability, Recommendations, and What-If simulator services and API routes."""

    @classmethod
    def setUpClass(cls):
        cls.client_context = TestClient(app, raise_server_exceptions=False)
        cls.client = cls.client_context.__enter__()

        cls.mock_db = MagicMock()
        cls.test_user = {
            "user_id": "usr_test_features_worker",
            "name": "Dr. Feature Tester",
            "email": "features.tester@nutrisense.ai",
            "role": "health_worker",
            "is_active": True,
            "created_at": "2026-10-09T10:00:00Z"
        }

        async def mock_find_one_users(filter_dict, projection=None):
            if filter_dict.get("user_id") == "usr_test_features_worker":
                return copy.deepcopy(cls.test_user)
            return None

        cls.mock_db.users.find_one = AsyncMock(side_effect=mock_find_one_users)
        cls.mock_db.revoked_tokens.find_one = AsyncMock(return_value=None)
        cls.mock_db.screenings.insert_one = AsyncMock(return_value=MagicMock(inserted_id="mock_screening_id"))

        cls.db_patcher = patch("src.api.database._db", cls.mock_db)
        cls.conn_patcher = patch("src.api.database._is_connected", True)
        cls.db_patcher.start()
        cls.conn_patcher.start()

        cls.token = create_access_token(user_id="usr_test_features_worker", email="features.tester@nutrisense.ai")
        cls.auth_headers = {"Authorization": f"Bearer {cls.token}"}
        cls.sample_input = get_sample_valid_input()

    @classmethod
    def tearDownClass(cls):
        cls.db_patcher.stop()
        cls.conn_patcher.stop()
        cls.client_context.__exit__(None, None, None)

    # -------------------------------------------------------------------------
    # Feature 1: Explainable AI Dashboard Tests
    # -------------------------------------------------------------------------
    def test_explain_all_targets(self):
        """Verifies TreeSHAP explanation for all 3 targets simultaneously."""
        payload = {"inputs": self.sample_input}
        response = self.client.post("/api/v1/explain", json=payload, headers=self.auth_headers)
        self.assertEqual(response.status_code, 200)
        data = response.json()
        self.assertTrue(data["success"])
        self.assertIn("targets", data)
        self.assertIn("stunting", data["targets"])
        self.assertIn("underweight", data["targets"])
        self.assertIn("wasting", data["targets"])

        stunting = data["targets"]["stunting"]
        self.assertIn("predicted_probability", stunting)
        self.assertIn("threshold", stunting)
        self.assertIn("screen_positive", stunting)
        self.assertIn("risk_level", stunting)
        self.assertIn("top_contributing_factors", stunting)
        self.assertGreater(len(stunting["top_contributing_factors"]), 0)
        
        # Verify feature metadata and direction
        first_factor = stunting["top_contributing_factors"][0]
        self.assertIn("feature", first_factor)
        self.assertIn("label", first_factor)
        self.assertIn("shap_value", first_factor)
        self.assertIn("direction", first_factor)
        self.assertIn(first_factor["direction"], ["increases_risk", "reduces_risk", "neutral"])

    def test_explain_single_target(self):
        """Verifies TreeSHAP explanation for a single specified target."""
        payload = {"inputs": self.sample_input, "target": "wasting"}
        response = self.client.post("/api/v1/explain", json=payload, headers=self.auth_headers)
        self.assertEqual(response.status_code, 200)
        data = response.json()
        self.assertTrue(data["success"])
        self.assertEqual(data["target"], "wasting")
        self.assertIn("predicted_probability_pct", data)
        self.assertIn("actionable_improvements", data)

    def test_explain_unauthorized(self):
        """Verifies that unauthenticated request to /explain is rejected with 401."""
        response = self.client.post("/api/v1/explain", json={"inputs": self.sample_input})
        self.assertEqual(response.status_code, 401)

    # -------------------------------------------------------------------------
    # Feature 2: Personalized Nutrition Recommendations Tests
    # -------------------------------------------------------------------------
    def test_recommendations_generation(self):
        """Verifies generation of personalized pediatric daily targets and food recommendations."""
        payload = {
            "inputs": self.sample_input,
            "predictions": {
                "stunting": {"screen_positive": True, "probability": 0.48},
                "underweight": {"screen_positive": False, "probability": 0.22},
                "wasting": {"screen_positive": False, "probability": 0.11}
            }
        }
        response = self.client.post("/api/v1/recommendations", json=payload, headers=self.auth_headers)
        self.assertEqual(response.status_code, 200)
        data = response.json()
        self.assertTrue(data["success"])

        # Check disclaimer
        self.assertIn("disclaimer", data)
        self.assertIn("not a medical diagnosis", data["disclaimer"])

        # Check daily targets
        targets = data["daily_targets"]
        self.assertIn("calories_kcal", targets)
        self.assertIn("protein_g", targets)
        self.assertIn("calcium_mg", targets)
        self.assertIn("iron_mg", targets)
        self.assertIn("zinc_mg", targets)
        self.assertIn("scientific_basis", targets)

        # Check nutrient assessment
        nutrients = data["nutrient_assessment"]
        self.assertGreater(len(nutrients), 3)
        nutrient_names = [n["nutrient"] for n in nutrients]
        self.assertIn("Protein", nutrient_names)

        # Check food recommendations
        foods = data["food_recommendations"]
        self.assertGreater(len(foods), 0)
        first_food = foods[0]
        self.assertIn("food", first_food)
        self.assertIn("nutrients", first_food)

        # Check top ranked priorities
        priorities = data["top_priorities"]
        self.assertGreater(len(priorities), 0)
        self.assertEqual(priorities[0]["rank"], 1)

    def test_recommendations_rejects_prohibited_fields(self):
        """Regression: /recommendations rejects prohibited anthropometric and sensitive variables."""
        from src.api.services.recommendation_service import RecommendationService

        for prohibited in ("hw70", "hw2", "caste_category", "mother_education_level"):
            bad_inputs = copy.deepcopy(self.sample_input)
            bad_inputs[prohibited] = 1
            res = self.client.post(
                "/api/v1/recommendations",
                json={"inputs": bad_inputs},
                headers=self.auth_headers,
            )
            self.assertEqual(res.status_code, 422, f"Expected 422 for prohibited field {prohibited}")

            # Direct service invocation must also reject prohibited variables
            svc = RecommendationService.get_instance()
            with self.assertRaises(ValueError):
                svc.generate_recommendations(bad_inputs)

    def test_recommendations_rejects_invalid_and_extra_fields(self):
        """Regression: /recommendations rejects out-of-range, biologically inconsistent, and extra fields."""
        # Out-of-range age
        bad_age = copy.deepcopy(self.sample_input)
        bad_age["child_age_months"] = 72
        res_age = self.client.post(
            "/api/v1/recommendations",
            json={"inputs": bad_age},
            headers=self.auth_headers,
        )
        self.assertEqual(res_age.status_code, 422)

        # Biological inconsistency
        bad_maternal = copy.deepcopy(self.sample_input)
        bad_maternal["mother_age_years"] = 20
        bad_maternal["mother_age_first_birth"] = 25
        res_maternal = self.client.post(
            "/api/v1/recommendations",
            json={"inputs": bad_maternal},
            headers=self.auth_headers,
        )
        self.assertEqual(res_maternal.status_code, 422)

        # Extra unapproved field inside inputs
        extra_input = copy.deepcopy(self.sample_input)
        extra_input["unexpected_field"] = "injected"
        res_extra = self.client.post(
            "/api/v1/recommendations",
            json={"inputs": extra_input},
            headers=self.auth_headers,
        )
        self.assertEqual(res_extra.status_code, 422)

        # Invalid prediction probability
        res_bad_pred = self.client.post(
            "/api/v1/recommendations",
            json={
                "inputs": self.sample_input,
                "predictions": {"stunting": {"screen_positive": True, "probability": 2.5}},
            },
            headers=self.auth_headers,
        )
        self.assertEqual(res_bad_pred.status_code, 422)

    def test_recommendations_rejects_missing_required_fields(self):
        """Regression: /recommendations rejects payloads missing required screening fields."""
        for required_field in ("child_age_months", "mother_age_years", "state_id"):
            incomplete = copy.deepcopy(self.sample_input)
            del incomplete[required_field]
            res = self.client.post(
                "/api/v1/recommendations",
                json={"inputs": incomplete},
                headers=self.auth_headers,
            )
            self.assertEqual(res.status_code, 422, f"Expected 422 when missing {required_field}")

    # -------------------------------------------------------------------------
    # Feature 3: What-If / Scenario Simulator Tests
    # -------------------------------------------------------------------------
    def test_what_if_scenario_simulation(self):
        """Verifies counterfactual simulation, probability deltas, and model-derived explanations."""
        scenario_adjustments = {
            "diarrhea_recent": 0,
            "still_breastfeeding": 1,
            "mother_bmi": 22.0,
            "sanitation_facility_type": "Flush_Toilet",
            "drinking_water_type": "Improved_Piped"
        }
        payload = {
            "original_inputs": self.sample_input,
            "scenario_inputs": scenario_adjustments
        }
        response = self.client.post("/api/v1/what-if", json=payload, headers=self.auth_headers)
        self.assertEqual(response.status_code, 200)
        data = response.json()
        self.assertTrue(data["success"])

        # Check changed features list
        self.assertIn("changed_features", data)
        self.assertIn("summary", data)
        self.assertIn("comparisons", data)

        comparisons = data["comparisons"]
        for target in ["stunting", "underweight", "wasting"]:
            self.assertIn(target, comparisons)
            comp = comparisons[target]
            self.assertIn("original", comp)
            self.assertIn("scenario", comp)
            self.assertIn("delta_probability", comp)
            self.assertIn("improvement_percentage_points", comp)
            self.assertIn("status_shift", comp)
            self.assertIn("target_reasons", comp)
            self.assertGreater(len(comp["target_reasons"]), 0)

    def test_what_if_invalid_inputs(self):
        """Verifies that invalid scenario values return 400 with descriptive error details."""
        bad_scenario = {"mother_bmi": 99.0}  # Biological impossibility
        payload = {
            "original_inputs": self.sample_input,
            "scenario_inputs": bad_scenario
        }
        response = self.client.post("/api/v1/what-if", json=payload, headers=self.auth_headers)
        self.assertEqual(response.status_code, 400)
        data = response.json()
        self.assertEqual(data["error"]["code"], "INVALID_INPUT")

    def test_what_if_missing_bmi_changed_to_valid(self):
        """Regression: missing mother_bmi (flag=1) changed to valid BMI updates mother_bmi_missing to 0."""
        orig = copy.deepcopy(self.sample_input)
        orig["mother_bmi"] = None
        orig["mother_bmi_missing"] = 1

        response = self.client.post(
            "/api/v1/what-if",
            json={"original_inputs": orig, "scenario_inputs": {"mother_bmi": 21.5}},
            headers=self.auth_headers,
        )
        self.assertEqual(response.status_code, 200)
        data = response.json()
        changed_map = {cf["feature"]: cf for cf in data["changed_features"]}
        self.assertIn("mother_bmi", changed_map)
        self.assertEqual(changed_map["mother_bmi"]["original_value"], "Unrecorded")
        self.assertEqual(changed_map["mother_bmi"]["scenario_value"], "21.5 kg/m²")
        self.assertIn("mother_bmi_missing", changed_map)
        self.assertEqual(changed_map["mother_bmi_missing"]["original_value"], "Yes")
        self.assertEqual(changed_map["mother_bmi_missing"]["scenario_value"], "No")

    def test_what_if_missing_anc_visits_changed_to_valid(self):
        """Regression: missing anc_visits_count (flag=1) changed to valid count updates anc_visits_missing to 0."""
        orig = copy.deepcopy(self.sample_input)
        orig["anc_visits_count"] = None
        orig["anc_visits_missing"] = 1

        response = self.client.post(
            "/api/v1/what-if",
            json={"original_inputs": orig, "scenario_inputs": {"anc_visits_count": 6}},
            headers=self.auth_headers,
        )
        self.assertEqual(response.status_code, 200)
        data = response.json()
        changed_map = {cf["feature"]: cf for cf in data["changed_features"]}
        self.assertIn("anc_visits_count", changed_map)
        self.assertEqual(changed_map["anc_visits_count"]["original_value"], "Unrecorded")
        self.assertEqual(changed_map["anc_visits_count"]["scenario_value"], "6 visits")
        self.assertIn("anc_visits_missing", changed_map)
        self.assertEqual(changed_map["anc_visits_missing"]["original_value"], "Yes")
        self.assertEqual(changed_map["anc_visits_missing"]["scenario_value"], "No")

    def test_what_if_missing_birth_weight_changed_to_valid(self):
        """Regression: missing birth_weight_kg (flag=1) changed to valid value updates birth_weight_missing to 0."""
        orig = copy.deepcopy(self.sample_input)
        orig["birth_weight_kg"] = None
        orig["birth_weight_missing"] = 1

        response = self.client.post(
            "/api/v1/what-if",
            json={"original_inputs": orig, "scenario_inputs": {"birth_weight_kg": 3.1}},
            headers=self.auth_headers,
        )
        self.assertEqual(response.status_code, 200)
        data = response.json()
        changed_map = {cf["feature"]: cf for cf in data["changed_features"]}
        self.assertIn("birth_weight_kg", changed_map)
        self.assertEqual(changed_map["birth_weight_kg"]["original_value"], "Unrecorded")
        self.assertEqual(changed_map["birth_weight_kg"]["scenario_value"], "3.10 kg")
        self.assertIn("birth_weight_missing", changed_map)
        self.assertEqual(changed_map["birth_weight_missing"]["original_value"], "Yes")
        self.assertEqual(changed_map["birth_weight_missing"]["scenario_value"], "No")

    def test_what_if_input_remaining_missing_keeps_missingness_flag_one(self):
        """Regression: an input remaining unavailable keeps its missingness flag at 1."""
        from src.models.inference_pipeline import validate_single_record

        orig = copy.deepcopy(self.sample_input)
        orig["mother_bmi"] = None
        orig["mother_bmi_missing"] = 1
        orig["anc_visits_count"] = None
        orig["anc_visits_missing"] = 1
        orig["birth_weight_kg"] = None
        orig["birth_weight_missing"] = 1

        # Even if stale flag=0 were passed for a missing value, validation enforces flag=1
        stale_missing_payload = copy.deepcopy(orig)
        stale_missing_payload["mother_bmi_missing"] = 0
        valid, errors, constructed = validate_single_record(stale_missing_payload)
        self.assertTrue(valid, errors)
        self.assertEqual(constructed["mother_bmi_missing"], 1)
        self.assertEqual(constructed["anc_visits_missing"], 1)
        self.assertEqual(constructed["birth_weight_missing"], 1)

        # Unrelated scenario adjustment keeps missing fields unchanged
        response = self.client.post(
            "/api/v1/what-if",
            json={"original_inputs": orig, "scenario_inputs": {"clean_cooking_fuel": 0}},
            headers=self.auth_headers,
        )
        self.assertEqual(response.status_code, 200)
        data = response.json()
        changed_names = {cf["feature"] for cf in data["changed_features"]}
        self.assertNotIn("mother_bmi", changed_names)
        self.assertNotIn("mother_bmi_missing", changed_names)
        self.assertNotIn("anc_visits_count", changed_names)
        self.assertNotIn("anc_visits_missing", changed_names)

    def test_what_if_stale_missingness_flags_not_retained_after_override(self):
        """Regression: stale missingness flags in original/scenario payloads never overwrite computed flags."""
        from src.models.inference_pipeline import validate_single_record, predict_child_screening

        # Direct pipeline check: valid values with stale missing=1 must yield identical predictions to missing=0
        with_stale_flags = copy.deepcopy(self.sample_input)
        with_stale_flags["mother_bmi_missing"] = 1
        with_stale_flags["anc_visits_missing"] = 1
        with_stale_flags["birth_weight_missing"] = 1

        valid, errors, constructed = validate_single_record(with_stale_flags)
        self.assertTrue(valid, errors)
        self.assertEqual(constructed["mother_bmi_missing"], 0)
        self.assertEqual(constructed["anc_visits_missing"], 0)
        self.assertEqual(constructed["birth_weight_missing"], 0)

        pred_stale = predict_child_screening(with_stale_flags)
        pred_clean = predict_child_screening(self.sample_input)
        for target in ["stunting", "underweight", "wasting"]:
            self.assertAlmostEqual(
                pred_stale["predictions"][target]["probability"],
                pred_clean["predictions"][target]["probability"],
                places=8,
            )

        # Scenario override with stale flag in scenario_inputs still produces flag=0 prediction
        orig_missing = copy.deepcopy(self.sample_input)
        orig_missing["mother_bmi"] = None
        orig_missing["mother_bmi_missing"] = 1

        res_with_stale = self.client.post(
            "/api/v1/what-if",
            json={
                "original_inputs": orig_missing,
                "scenario_inputs": {"mother_bmi": 21.5, "mother_bmi_missing": 1},
            },
            headers=self.auth_headers,
        )
        self.assertEqual(res_with_stale.status_code, 200)
        data = res_with_stale.json()
        for target in ["stunting", "underweight", "wasting"]:
            self.assertAlmostEqual(
                data["comparisons"][target]["scenario"]["probability"],
                pred_clean["predictions"][target]["probability"],
                places=4,
            )
