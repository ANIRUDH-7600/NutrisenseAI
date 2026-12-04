"""
Unit and Integration Test Suite for Phase 2 ML Model Improvement & Research Evidence.

Verifies:
1. Domain Feature Transformer logic and schema preservation.
2. Production model loading and cryptographic integrity.
3. Production pipeline end-to-end inference on valid inputs.
4. Model Performance API response covering candidate benchmarks, before-vs-after evidence,
   and calibration metrics.
5. Strict prohibition of leakage variables and sensitive attributes.
"""

import os
import copy
import json
import hashlib
import unittest
from unittest.mock import patch, MagicMock, AsyncMock
import pandas as pd
import numpy as np
import joblib
from fastapi.testclient import TestClient

from src.api.main import app
from src.api.security import create_access_token
from src.models.feature_engineering import DomainFeatureTransformer, DERIVED_FEATURE_NAMES
from tests.test_inference_pipeline import get_sample_valid_input


class TestModelImprovementPhase2(unittest.TestCase):
    """Test suite for research model improvements, calibration, and versioning."""

    @classmethod
    def setUpClass(cls):
        cls.client_context = TestClient(app, raise_server_exceptions=False)
        cls.client = cls.client_context.__enter__()

        cls.mock_db = MagicMock()
        cls.test_user = {
            "user_id": "usr_phase2_tester",
            "name": "Dr. Research Scientist",
            "email": "scientist@nutrisense.ai",
            "role": "health_worker",
            "is_active": True,
            "created_at": "2026-10-12T10:00:00Z"
        }

        async def mock_find_one_users(filter_dict, projection=None):
            if filter_dict.get("user_id") == "usr_phase2_tester":
                return copy.deepcopy(cls.test_user)
            return None

        cls.mock_db.users.find_one = AsyncMock(side_effect=mock_find_one_users)
        cls.mock_db.revoked_tokens.find_one = AsyncMock(return_value=None)
        cls.mock_db.screenings.insert_one = AsyncMock(return_value=MagicMock(inserted_id="mock_id"))

        cls.db_patcher = patch("src.api.database._db", cls.mock_db)
        cls.conn_patcher = patch("src.api.database._is_connected", True)
        cls.db_patcher.start()
        cls.conn_patcher.start()

        cls.token = create_access_token(user_id="usr_phase2_tester", email="scientist@nutrisense.ai")
        cls.auth_headers = {"Authorization": f"Bearer {cls.token}"}
        cls.sample_input = get_sample_valid_input()

    @classmethod
    def tearDownClass(cls):
        cls.db_patcher.stop()
        cls.conn_patcher.stop()
        cls.client_context.__exit__(None, None, None)

    # -------------------------------------------------------------------------
    # 1. Feature Engineering Transformer Tests
    # -------------------------------------------------------------------------
    def test_feature_engineering_derived_features(self):
        """Verifies that DomainFeatureTransformer calculates expected clinical indicators."""
        transformer = DomainFeatureTransformer()
        df = pd.DataFrame([{
            "child_age_months": 4.0,
            "child_age_group": "00_05_mo",
            "child_sex_male": 1,
            "birth_order": 1,
            "is_multiple_birth": 0,
            "is_firstborn": 1,
            "preceding_birth_interval_months": None,
            "birth_size_ordinal": 3,
            "birth_weight_kg": 2.2,  # Low birth weight (< 2.5)
            "birth_weight_missing": 0,
            "delivery_place_type": "health_facility",
            "still_breastfeeding": 1,
            "diarrhea_recent": 1,
            "fever_recent": 1,
            "cough_recent": 0,  # morbidity sum = 2
            "mother_age_years": 22.0,
            "mother_age_first_birth": 16.0,  # Teenage mother (< 18)
            "mother_bmi": 17.5,  # Underweight (< 18.5)
            "mother_bmi_missing": 0,
            "total_children_born": 1,
            "anc_visits_count": 5,  # Adequate (>= 4)
            "anc_visits_missing": 0,
            "wealth_quintile": 2,
            "is_rural": 1,
            "drinking_water_type": "unimproved",  # Unimproved water
            "sanitation_facility_type": "open_defecation",  # Unimproved san
            "has_electricity": 0,  # No electricity
            "clean_cooking_fuel": 0,  # Unclean fuel (WASH score = 4)
            "household_size": 5,
            "state_id": 10
        }])

        df_t = transformer.transform(df)

        self.assertEqual(df_t["mother_underweight"].iloc[0], 1.0)
        self.assertEqual(df_t["mother_overweight"].iloc[0], 0.0)
        self.assertEqual(df_t["teenage_mother_first_birth"].iloc[0], 1.0)
        self.assertEqual(df_t["reproductive_years_span"].iloc[0], 6.0)
        self.assertEqual(df_t["low_birth_weight"].iloc[0], 1.0)
        self.assertEqual(df_t["morbidity_burden"].iloc[0], 2.0)
        self.assertEqual(df_t["has_any_morbidity"].iloc[0], 1.0)
        self.assertEqual(df_t["infant_under_6m"].iloc[0], 1.0)
        self.assertEqual(df_t["toddler_6_to_23m"].iloc[0], 0.0)
        self.assertEqual(df_t["adequate_anc"].iloc[0], 1.0)
        self.assertEqual(df_t["short_birth_interval"].iloc[0], 0.0)  # firstborn = 1
        self.assertEqual(df_t["wash_vulnerability_score"].iloc[0], 4.0)

    def test_wash_canonical_categories_and_normalization(self):
        """Verifies DomainFeatureTransformer classifies all canonical WASH categories and preserves feature order."""
        transformer = DomainFeatureTransformer()
        base_row = copy.deepcopy(self.sample_input)
        base_row["has_electricity"] = 1
        base_row["clean_cooking_fuel"] = 1
        base_row["child_age_group"] = "24_35_mo"

        # Expected WASH contribution for every canonical water & sanitation pair (with electricity=1, clean_fuel=1)
        cases = [
            # Improved water + improved sanitation -> 0
            ("Improved_Piped", "Flush_Toilet", 0.0),
            ("Improved_Groundwater_Bottled", "Pit_Latrine", 0.0),
            # Unimproved water + improved sanitation -> 1
            ("Unimproved_Surface", "Flush_Toilet", 1.0),
            ("Unimproved_Surface_Other", "Pit_Latrine", 1.0),
            # Improved water + unimproved/vulnerable sanitation -> 1
            ("Improved_Piped", "Open_Defecation_None", 1.0),
            ("Improved_Groundwater_Bottled", "Other_Facility", 1.0),
            # Both unimproved -> 2
            ("Unimproved_Surface", "Open_Defecation_None", 2.0),
            ("Unimproved_Surface_Other", "Other_Facility", 2.0),
            # Case + whitespace + hyphen variations
            ("  unimproved_surface  ", "  OPEN_DEFECATION_NONE ", 2.0),
            ("Unimproved Surface Other", "other-facility", 2.0),
            (" improved piped ", " flush toilet ", 0.0),
        ]

        rows = []
        expected_scores = []
        for water, san, score in cases:
            row = copy.deepcopy(base_row)
            row["drinking_water_type"] = water
            row["sanitation_facility_type"] = san
            rows.append(row)
            expected_scores.append(score)

        df_in = pd.DataFrame(rows)
        df_out = transformer.transform(df_in)

        # Verify expected feature names and preserved column order (original + DERIVED_FEATURE_NAMES)
        self.assertEqual(list(df_out.columns), list(df_in.columns) + DERIVED_FEATURE_NAMES)

        for idx, (water, san, expected) in enumerate(cases):
            actual = float(df_out["wash_vulnerability_score"].iloc[idx])
            self.assertEqual(
                actual,
                expected,
                f"Mismatch for water={water!r}, san={san!r}: expected {expected}, got {actual}",
            )

        # Also verify API schema & inference pipeline accept canonical + whitespace-normalized WASH inputs
        from src.api.schemas import ChildScreeningRequest
        from src.models.inference_pipeline import validate_single_record

        req = ChildScreeningRequest(**{
            **base_row,
            "drinking_water_type": "  unimproved surface other ",
            "sanitation_facility_type": " open_defecation_none ",
        })
        self.assertEqual(req.drinking_water_type, "Unimproved_Surface_Other")
        self.assertEqual(req.sanitation_facility_type, "Open_Defecation_None")

        ok, errs, constructed = validate_single_record({
            **base_row,
            "drinking_water_type": "  unimproved surface ",
            "sanitation_facility_type": " other facility ",
        })
        self.assertTrue(ok, errs)
        self.assertEqual(constructed["drinking_water_type"], "Unimproved_Surface")
        self.assertEqual(constructed["sanitation_facility_type"], "Other_Facility")

    # -------------------------------------------------------------------------
    # 2. Production Model Artifacts & Integrity
    # -------------------------------------------------------------------------
    def test_production_artifacts_exist_and_verified(self):
        """Verifies that models/production/ contains valid model files matching registered hashes."""
        reg_path = "models/production/model_registry.json"
        if not os.path.exists(reg_path) and os.path.exists(os.path.join("backend", reg_path)):
            reg_path = os.path.join("backend", reg_path)

        self.assertTrue(os.path.exists(reg_path), "Missing production model registry.")
        with open(reg_path, "r", encoding="utf-8") as f:
            registry = json.load(f)

        self.assertEqual(registry["registry_version"], "2.1.0")
        self.assertEqual(registry["active_model_version"], "nutrisense-scenario-a-v2.1.0-production")

        for target in ["stunting", "underweight", "wasting"]:
            self.assertIn(target, registry["models"])
            entry = registry["models"][target]
            art_path = entry["artifact"]
            if not os.path.exists(art_path) and os.path.exists(os.path.join("backend", art_path)):
                art_path = os.path.join("backend", art_path)

            self.assertTrue(os.path.exists(art_path), f"Missing production model artifact for {target}")

            # Verify hash
            h = hashlib.sha256()
            with open(art_path, "rb") as f:
                while chunk := f.read(65536):
                    h.update(chunk)
            self.assertEqual(h.hexdigest().lower(), entry["sha256"].lower())

            # Load pipeline and test inference
            pipeline = joblib.load(art_path)
            self.assertTrue(hasattr(pipeline, "predict_proba"))
            df_in = pd.DataFrame([self.sample_input])
            prob = pipeline.predict_proba(df_in)[0, 1]
            self.assertTrue(0.0 <= prob <= 1.0)

    # -------------------------------------------------------------------------
    # 3. Model Performance API Phase 2 Fields
    # -------------------------------------------------------------------------
    def test_performance_api_exposes_benchmark_and_versioning(self):
        """Verifies GET /api/v1/model/performance returns before-vs-after and candidate benchmarks."""
        response = self.client.get("/api/v1/model/performance", headers=self.auth_headers)
        self.assertEqual(response.status_code, 200)
        data = response.json()

        self.assertTrue(data["success"])
        self.assertIn("before_vs_after_comparison", data)
        self.assertIn("candidate_models_benchmark", data)
        self.assertIn("model_versioning", data)
        self.assertIn("calibration_summary", data)

        # Before-vs-after comparison check
        bva = data["before_vs_after_comparison"]
        self.assertGreaterEqual(len(bva), 5)
        metrics_found = {row["metric"] for row in bva}
        self.assertIn("ROC-AUC", metrics_found)
        self.assertIn("Brier Score", metrics_found)
        self.assertIn("F1-Score", metrics_found)

        # Candidate benchmarks check
        cands = data["candidate_models_benchmark"]
        self.assertGreaterEqual(len(cands), 5)
        cand_models = {row["model"] for row in cands}
        self.assertIn("LightGBM (Tuned + Engineered)", cand_models)
        self.assertIn("Logistic Regression", cand_models)
        self.assertIn("Random Forest", cand_models)

        # Versioning check — active model must match served v1.0.0 model
        ver = data["model_versioning"]
        self.assertEqual(ver["active_model_version"], "nutrisense-scenario-a-v1.0.0")
        self.assertEqual(ver["features_schema"], "scenario-a-30-v1")
        self.assertEqual(ver["raw_features_count"], 30)
        self.assertEqual(ver["derived_features_count"], 0)
        self.assertIn("active", ver["model_directories"])
        self.assertEqual(ver["model_directories"]["active"], "models/v1")

        # Calibration check
        cal = data["calibration_summary"]
        for target in ["stunting", "underweight", "wasting"]:
            self.assertIn(target, cal)
            self.assertIn("brier_score", cal[target])

    def test_active_model_version_consistency_across_endpoints(self):
        """Verifies inference, explainability, health, metadata, and performance reporting all agree on v1.0.0."""
        health_res = self.client.get("/api/v1/health/model")
        self.assertEqual(health_res.status_code, 200)
        health_data = health_res.json()

        meta_res = self.client.get("/api/v1/metadata")
        self.assertEqual(meta_res.status_code, 200)
        meta_data = meta_res.json()

        perf_res = self.client.get("/api/v1/model/performance")
        self.assertEqual(perf_res.status_code, 200)
        perf_data = perf_res.json()

        screen_res = self.client.post("/api/v1/screen", json=self.sample_input, headers=self.auth_headers)
        self.assertEqual(screen_res.status_code, 200)
        screen_data = screen_res.json()

        explain_res = self.client.post(
            "/api/v1/explain",
            json={"inputs": self.sample_input, "target": "stunting"},
            headers=self.auth_headers,
        )
        self.assertEqual(explain_res.status_code, 200)
        explain_data = explain_res.json()

        active_version = "nutrisense-scenario-a-v1.0.0"
        expected_schema = "scenario-a-30-v1"
        expected_thresholds = {"stunting": 0.36, "underweight": 0.30, "wasting": 0.17}

        self.assertEqual(health_data["model_version"], active_version)
        self.assertEqual(health_data["feature_schema_version"], expected_schema)
        self.assertTrue(health_data["model_integrity_verified"])

        self.assertEqual(meta_data["model_version"], active_version)
        self.assertEqual(meta_data["feature_schema_version"], expected_schema)
        self.assertEqual(meta_data["threshold_values"], expected_thresholds)

        self.assertEqual(screen_data["model_version"], active_version)
        self.assertEqual(screen_data["feature_schema_version"], expected_schema)
        for target, thresh in expected_thresholds.items():
            self.assertAlmostEqual(screen_data["predictions"][target]["threshold"], thresh, places=4)

        self.assertAlmostEqual(explain_data["predicted_probability"], screen_data["predictions"]["stunting"]["probability"], places=3)
        self.assertAlmostEqual(explain_data["threshold"], expected_thresholds["stunting"], places=4)

        self.assertEqual(perf_data["model_versioning"]["active_model_version"], active_version)
        self.assertEqual(perf_data["model_versioning"]["features_schema"], expected_schema)
        self.assertEqual(perf_data["model_versioning"]["raw_features_count"], 30)
        self.assertEqual(perf_data["model_versioning"]["derived_features_count"], 0)
        for target, thresh in expected_thresholds.items():
            champ = perf_data["champion_models"][target]
            self.assertEqual(champ["model_version"], active_version)
            self.assertAlmostEqual(champ["threshold"], thresh, places=4)
            self.assertEqual(champ["model_family"], "LightGBM Unweighted")

    # -------------------------------------------------------------------------
    # 4. Data Leakage & Household Independence Assertion
    # -------------------------------------------------------------------------
    def test_pipeline_audit_report_confirms_zero_leakage(self):
        """Verifies ml_pipeline_audit_report.json confirms strict zero leakage."""
        audit_path = "data/interim/ml_pipeline_audit_report.json"
        if not os.path.exists(audit_path) and os.path.exists(os.path.join("backend", audit_path)):
            audit_path = os.path.join("backend", audit_path)

        self.assertTrue(os.path.exists(audit_path), "Missing audit report.")
        with open(audit_path, "r", encoding="utf-8") as f:
            audit = json.load(f)

        leak = audit["leakage_audit"]
        self.assertEqual(leak["household_train_val_overlap"], 0)
        self.assertEqual(leak["household_train_test_overlap"], 0)
        self.assertEqual(leak["household_val_test_overlap"], 0)
        self.assertEqual(len(leak["anthropometric_leakage"]), 0)
        self.assertEqual(len(leak["target_leakage"]), 0)
        self.assertEqual(len(leak["sensitive_leakage"]), 0)


if __name__ == "__main__":
    unittest.main()
