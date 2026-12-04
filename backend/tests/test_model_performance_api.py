"""
Test Suite for Model Performance & Benchmark Evidence API endpoints
and backwards-compatibility alias endpoints (/api/predict, /api/explain, /api/recommendations, /api/what-if, /api/model/performance).
"""

import copy
import unittest
from unittest.mock import patch, AsyncMock, MagicMock
from fastapi.testclient import TestClient

from src.api.main import app
from src.api.security import create_access_token
from tests.test_inference_pipeline import get_sample_valid_input


class TestModelPerformanceAPI(unittest.TestCase):
    """Verifies Model Performance & Evidence endpoints and API route aliases."""

    @classmethod
    def setUpClass(cls):
        cls.client_context = TestClient(app, raise_server_exceptions=False)
        cls.client = cls.client_context.__enter__()

        cls.mock_db = MagicMock()
        cls.test_user = {
            "user_id": "usr_test_benchmark_worker",
            "name": "Dr. Benchmark Tester",
            "email": "benchmark.tester@nutrisense.ai",
            "role": "health_worker",
            "is_active": True,
            "created_at": "2026-10-09T10:00:00Z"
        }

        async def mock_find_one_users(filter_dict, projection=None):
            if filter_dict.get("user_id") == "usr_test_benchmark_worker":
                return copy.deepcopy(cls.test_user)
            return None

        cls.mock_db.users.find_one = AsyncMock(side_effect=mock_find_one_users)
        cls.mock_db.revoked_tokens.find_one = AsyncMock(return_value=None)
        cls.mock_db.screenings.insert_one = AsyncMock(return_value=MagicMock(inserted_id="mock_screening_id"))

        cls.db_patcher = patch("src.api.database._db", cls.mock_db)
        cls.conn_patcher = patch("src.api.database._is_connected", True)
        cls.db_patcher.start()
        cls.conn_patcher.start()

        cls.token = create_access_token(user_id="usr_test_benchmark_worker", email="benchmark.tester@nutrisense.ai")
        cls.auth_headers = {"Authorization": f"Bearer {cls.token}"}
        cls.sample_input = get_sample_valid_input()

    @classmethod
    def tearDownClass(cls):
        cls.db_patcher.stop()
        cls.conn_patcher.stop()
        cls.client_context.__exit__(None, None, None)

    # -------------------------------------------------------------------------
    # Model Performance API
    # -------------------------------------------------------------------------
    def test_get_model_performance_v1(self):
        """Verifies GET /api/v1/model/performance returns multi-family benchmarks and CIs."""
        response = self.client.get("/api/v1/model/performance", headers=self.auth_headers)
        self.assertEqual(response.status_code, 200)
        data = response.json()
        self.assertTrue(data["success"])
        self.assertIn("champion_models", data)
        self.assertIn("benchmark_comparison", data)
        self.assertIn("dataset_profile", data)
        self.assertIn("evaluation_principles", data)

        # Check champion models for stunting, underweight, wasting
        for target in ["stunting", "underweight", "wasting"]:
            self.assertIn(target, data["champion_models"])
            champ = data["champion_models"][target]
            self.assertIn("LightGBM", champ["model_family"])
            self.assertIn("roc_auc", champ)
            self.assertIn("confusion_matrix", champ)
            self.assertIn("confidence_intervals_95", champ)

        # Benchmark comparison must cover multiple model families
        self.assertGreaterEqual(len(data["benchmark_comparison"]), 5)
        families = {row["model_family"] for row in data["benchmark_comparison"]}
        self.assertIn("LightGBM", families)
        self.assertIn("Random Forest", families)
        self.assertIn("Logistic Regression", families)

    def test_get_model_performance_alias(self):
        """Verifies alias GET /api/model/performance routes cleanly."""
        response = self.client.get("/api/model/performance", headers=self.auth_headers)
        self.assertEqual(response.status_code, 200)
        data = response.json()
        self.assertTrue(data["success"])
        self.assertIn("champion_models", data)

    def test_model_performance_public_access(self):
        """Verifies that GET /api/v1/model/performance provides open research transparency."""
        response = self.client.get("/api/v1/model/performance")
        self.assertEqual(response.status_code, 200)
        data = response.json()
        self.assertTrue(data["success"])

    # -------------------------------------------------------------------------
    # Backward-Compatibility Route Aliases
    # -------------------------------------------------------------------------
    def test_alias_predict(self):
        """Verifies backward-compatible alias POST /api/predict routes to prediction."""
        payload = {"inputs": self.sample_input}
        response = self.client.post("/api/predict", json=payload, headers=self.auth_headers)
        self.assertEqual(response.status_code, 200)
        data = response.json()
        self.assertTrue(data["success"])
        self.assertIn("predictions", data)
        self.assertIn("stunting", data["predictions"])

    def test_alias_explain(self):
        """Verifies backward-compatible alias POST /api/explain routes to explainability."""
        payload = {"inputs": self.sample_input}
        response = self.client.post("/api/explain", json=payload, headers=self.auth_headers)
        self.assertEqual(response.status_code, 200)
        data = response.json()
        self.assertTrue(data["success"])
        self.assertIn("targets", data)

    def test_alias_recommendations(self):
        """Verifies backward-compatible alias POST /api/recommendations routes to nutrition engine."""
        payload = {
            "inputs": self.sample_input,
            "predictions": {
                "stunting": {"screen_positive": True, "probability": 0.45},
                "underweight": {"screen_positive": False, "probability": 0.20},
                "wasting": {"screen_positive": False, "probability": 0.15}
            }
        }
        response = self.client.post("/api/recommendations", json=payload, headers=self.auth_headers)
        self.assertEqual(response.status_code, 200)
        data = response.json()
        self.assertTrue(data["success"])
        self.assertIn("daily_targets", data)

    def test_alias_what_if(self):
        """Verifies backward-compatible alias POST /api/what-if routes to simulator."""
        payload = {
            "original_inputs": self.sample_input,
            "scenario_inputs": {"diarrhea_recent": 0, "mother_bmi": 21.5}
        }
        response = self.client.post("/api/what-if", json=payload, headers=self.auth_headers)
        self.assertEqual(response.status_code, 200)
        data = response.json()
        self.assertTrue(data["success"])
        self.assertIn("comparisons", data)
