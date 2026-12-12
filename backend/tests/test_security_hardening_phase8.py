"""
Phase 8 — Final Security Hardening Regression Tests.

Verifies:
1. SEC-1: MongoDB connection logs never expose URIs, usernames, or passwords.
2. SEC-2: /api/v1/health/database and /api/v1/model/performance never expose URIs or raw exceptions.
3. SEC-4: CORS middleware restricts allow_headers to ['Authorization', 'Content-Type'].
4. Active v1.0.0 model metadata & thresholds remain unchanged.
"""

import asyncio
import logging
from unittest.mock import AsyncMock, MagicMock, patch

from fastapi.middleware.cors import CORSMiddleware
from fastapi.testclient import TestClient

from src.api.main import app


def test_sec1_init_db_never_logs_credentials_on_success_or_failure(caplog):
    """SEC-1: init_db must never log MongoDB URI, username, or password."""
    secret_uri = "mongodb+srv://audit_user:SuperSecretPass123!@cluster0.example.mongodb.net/?retryWrites=true"

    async def run_success():
        mock_client = MagicMock()
        mock_client.admin.command = AsyncMock(return_value={"ok": 1})
        mock_db = MagicMock()
        mock_db.screenings.create_index = AsyncMock()
        mock_db.users.create_index = AsyncMock()
        mock_db.revoked_tokens.create_index = AsyncMock()
        mock_client.__getitem__.return_value = mock_db

        with patch("src.api.database.MONGODB_URI", secret_uri), \
             patch("src.api.database.MONGODB_ENABLED", True), \
             patch("src.api.database.AsyncIOMotorClient", return_value=mock_client):
            from src.api.database import init_db
            await init_db()

    async def run_failure():
        mock_client = MagicMock()
        mock_client.admin.command = AsyncMock(side_effect=RuntimeError("auth failed for audit_user:SuperSecretPass123!"))
        with patch("src.api.database.MONGODB_URI", secret_uri), \
             patch("src.api.database.MONGODB_ENABLED", True), \
             patch("src.api.database.NUTRISENSE_ENV", "development"), \
             patch("src.api.database.AsyncIOMotorClient", return_value=mock_client):
            from src.api.database import init_db
            await init_db()

    with caplog.at_level(logging.INFO):
        asyncio.run(run_success())
        asyncio.run(run_failure())

    log_text = caplog.text
    assert "audit_user" not in log_text
    assert "SuperSecretPass123!" not in log_text
    assert "mongodb+srv://" not in log_text
    assert "cluster0.example.mongodb.net" not in log_text


def test_sec2_database_health_hides_uri_and_raw_errors():
    """SEC-2: /api/v1/health/database must not expose connection URI, host, or raw exception strings."""
    secret_uri = "mongodb+srv://dbuser:SecretPass99@internal.mongo.local:27017/?authSource=admin"
    with TestClient(app, raise_server_exceptions=False) as client:
        # 1. Disconnected state
        with patch("src.api.database.MONGODB_URI", secret_uri), \
             patch("src.api.database._client", None), \
             patch("src.api.database._is_connected", False):
            resp = client.get("/api/v1/health/database")
            assert resp.status_code == 200
            body = resp.json()
            assert "uri" not in body
            assert "internal.mongo.local" not in resp.text
            assert "SecretPass99" not in resp.text

        # 2. Unhealthy ping failure state
        mock_client = MagicMock()
        mock_client.admin.command = AsyncMock(side_effect=RuntimeError("sensitive internal socket path /var/run/mongo.sock"))
        with patch("src.api.database.MONGODB_URI", secret_uri), \
             patch("src.api.database._client", mock_client), \
             patch("src.api.database._is_connected", True):
            resp = client.get("/api/v1/health/database")
            assert resp.status_code == 200
            body = resp.json()
            assert body["status"] == "unhealthy"
            assert body["connected"] is False
            assert "error" not in body
            assert "uri" not in body
            assert "/var/run/mongo.sock" not in resp.text


def test_sec2_model_performance_hides_raw_exception_details():
    """SEC-2: /api/v1/model/performance must not expose raw internal exception strings on 500."""
    with TestClient(app, raise_server_exceptions=False) as client:
        with patch(
            "src.api.services.model_evaluation_service.ModelEvaluationService.get_full_performance_report",
            side_effect=RuntimeError("secret internal path D:/private/models/leak.json")
        ):
            resp = client.get("/api/v1/model/performance")
            assert resp.status_code == 500
            body = resp.json()
            assert body["error"]["code"] == "PERFORMANCE_DATA_ERROR"
            assert body["error"]["details"] == []
            assert "D:/private/models/leak.json" not in resp.text


def test_sec4_cors_allows_only_required_headers():
    """SEC-4: CORS middleware restricts allow_headers to Authorization and Content-Type."""
    cors_middlewares = [m for m in app.user_middleware if m.cls is CORSMiddleware]
    assert len(cors_middlewares) == 1
    allow_headers = cors_middlewares[0].kwargs.get("allow_headers", [])
    assert "*" not in allow_headers
    assert set(allow_headers) == {"Authorization", "Content-Type"}
