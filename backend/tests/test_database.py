"""
Tests for MongoDB database integration and fail-soft behavior.
"""

import asyncio
import pytest
from unittest.mock import AsyncMock, MagicMock, patch

from src.api.database import (
    init_db,
    close_db,
    check_db_health,
    save_screening_record,
    get_screening_records,
    get_screening_record_by_id,
    delete_screening_record,
    create_user,
    get_user_by_email,
    get_user_by_id,
    delete_user,
)



def test_database_health_disconnected():
    """Verify check_db_health reports disconnected gracefully when client is not active."""
    async def run():
        with patch("src.api.database._client", None), patch("src.api.database._is_connected", False):
            health = await check_db_health()
            assert health["status"] == "disconnected"
            assert health["connected"] is False
            assert "stateless" in health["message"]

    asyncio.run(run())


def test_database_health_disabled():
    """Verify check_db_health reports disabled when MONGODB_ENABLED is False."""
    async def run():
        with patch("src.api.database.MONGODB_ENABLED", False):
            health = await check_db_health()
            assert health["status"] == "disabled"
            assert health["connected"] is False

    asyncio.run(run())


def test_save_screening_fail_soft_when_disconnected():
    """Verify save_screening_record returns None without raising exceptions when DB is disconnected."""
    async def run():
        with patch("src.api.database._db", None), patch("src.api.database._is_connected", False):
            record_id = await save_screening_record({"dummy": "value"})
            assert record_id is None

    asyncio.run(run())


def test_get_screenings_returns_empty_when_disconnected():
    """Verify get_screening_records returns empty list when DB is disconnected."""
    async def run():
        with patch("src.api.database._db", None), patch("src.api.database._is_connected", False):
            records = await get_screening_records()
            assert records == []

    asyncio.run(run())


def test_get_screening_by_id_returns_none_when_disconnected():
    """Verify get_screening_record_by_id returns None when DB is disconnected."""
    async def run():
        with patch("src.api.database._db", None), patch("src.api.database._is_connected", False):
            record = await get_screening_record_by_id("nonexistent_id")
            assert record is None

    asyncio.run(run())


def test_delete_screening_returns_false_when_disconnected():
    """Verify delete_screening_record returns False when DB is disconnected."""
    async def run():
        with patch("src.api.database._db", None), patch("src.api.database._is_connected", False):
            deleted = await delete_screening_record("nonexistent_id")
            assert deleted is False

    asyncio.run(run())


def test_save_and_retrieve_with_mocked_db():
    """Verify document insertion and retrieval logic with mocked Motor database."""
    async def run():
        mock_db = MagicMock()
        mock_screenings = MagicMock()

        # Mock insert_one
        mock_insert_result = MagicMock()
        mock_insert_result.inserted_id = "mock_obj_id_123"
        mock_screenings.insert_one = AsyncMock(return_value=mock_insert_result)

        # Mock find_one
        mock_doc = {
            "screening_id": "scr_test123",
            "created_at": "2026-09-27T12:00:00Z",
            "inputs": {"child_age_months": 24},
            "predictions": {"stunting": {"risk_level": "Elevated Risk"}},
        }
        mock_screenings.find_one = AsyncMock(return_value=mock_doc)

        mock_db.screenings = mock_screenings

        with patch("src.api.database._db", mock_db), patch("src.api.database._is_connected", True):
            # Test save
            screening_id = await save_screening_record({
                "screening_id": "scr_test123",
                "inputs": {"child_age_months": 24},
                "predictions": {"stunting": {"risk_level": "Elevated Risk"}},
            })
            assert screening_id == "scr_test123"
            mock_screenings.insert_one.assert_called_once()

            # Test retrieve by ID
            fetched = await get_screening_record_by_id("scr_test123")
            assert fetched is not None
            assert fetched["screening_id"] == "scr_test123"
            assert fetched["inputs"]["child_age_months"] == 24

    asyncio.run(run())


def test_user_database_operations_mocked_db():
    """Verify user creation, retrieval by email/id, and deletion logic with mocked Motor database."""
    async def run():
        mock_db = MagicMock()
        mock_users = MagicMock()

        user_doc = {
            "user_id": "usr_db_test_123",
            "name": "Dr. Testing",
            "email": "dr.testing@clinic.org",
            "password_hash": "$2b$12$fakehashstring12345678901234567890",
            "role": "health_worker",
            "is_active": True,
            "created_at": "2026-09-28T10:00:00Z",
            "updated_at": "2026-09-28T10:00:00Z"
        }

        mock_users.insert_one = AsyncMock(return_value=MagicMock(inserted_id="mock_uid_1"))
        mock_users.find_one = AsyncMock(return_value=user_doc)
        mock_users.delete_one = AsyncMock(return_value=MagicMock(deleted_count=1))
        mock_db.users = mock_users

        with patch("src.api.database._db", mock_db), patch("src.api.database._is_connected", True):
            # Test create
            created = await create_user({
                "user_id": "usr_db_test_123",
                "name": "Dr. Testing",
                "email": "  DR.TESTING@CLINIC.ORG  ",
                "password_hash": "$2b$12$fakehashstring12345678901234567890"
            })
            assert created["user_id"] == "usr_db_test_123"
            assert created["email"] == "dr.testing@clinic.org"
            mock_users.insert_one.assert_called_once()

            # Test retrieve by email (normalized)
            by_email = await get_user_by_email("Dr.Testing@Clinic.Org")
            assert by_email is not None
            assert by_email["user_id"] == "usr_db_test_123"

            # Test retrieve by id
            by_id = await get_user_by_id("usr_db_test_123")
            assert by_id is not None
            assert by_id["email"] == "dr.testing@clinic.org"

            # Test delete
            deleted = await delete_user("usr_db_test_123")
            assert deleted is True
            mock_users.delete_one.assert_called_once()

    asyncio.run(run())


def test_user_database_disconnected_fail_safety():
    """Verify user operations safely handle disconnected database state."""
    async def run():
        with patch("src.api.database._db", None), patch("src.api.database._is_connected", False):
            # create_user raises RuntimeError to inform API service
            with pytest.raises(RuntimeError):
                await create_user({"name": "Test", "email": "test@test.org", "password_hash": "hash"})

            # get operations return None
            assert await get_user_by_email("test@test.org") is None
            assert await get_user_by_id("usr_123") is None
            assert await delete_user("usr_123") is False

    asyncio.run(run())


def test_database_startup_does_not_seed_demo_account():
    """Normal MongoDB initialization creates indexes but no built-in account."""
    async def run():
        mock_db = MagicMock()
        for collection_name in ("screenings", "users", "revoked_tokens"):
            getattr(mock_db, collection_name).create_index = AsyncMock()
        mock_db.users.find_one = AsyncMock(return_value=None)
        mock_db.users.insert_one = AsyncMock()

        mock_client = MagicMock()
        mock_client.admin.command = AsyncMock(return_value={"ok": 1})
        mock_client.__getitem__.return_value = mock_db

        with patch("src.api.database.AsyncIOMotorClient", return_value=mock_client), \
             patch("src.api.database.MONGODB_ENABLED", True), \
             patch("src.api.database.MONGODB_URI", "mongodb://configured.example:27017"), \
             patch("src.api.database.NUTRISENSE_ENV", "development"), \
             patch("src.api.database.ALLOW_LOCAL_MONGODB_FALLBACK", False):
            await init_db()

        mock_db.users.find_one.assert_not_called()
        mock_db.users.insert_one.assert_not_called()

    asyncio.run(run())


def test_production_database_failure_does_not_fallback_to_local():
    """Production startup fails clearly rather than connecting to an unintended local DB."""
    async def run():
        mock_client = MagicMock()
        mock_client.admin.command = AsyncMock(side_effect=RuntimeError("connection failed"))

        with patch("src.api.database.AsyncIOMotorClient", return_value=mock_client) as client_factory, \
             patch("src.api.database.MONGODB_ENABLED", True), \
             patch("src.api.database.MONGODB_URI", "mongodb://configured.example:27017"), \
             patch("src.api.database.NUTRISENSE_ENV", "production"), \
             patch("src.api.database.ALLOW_LOCAL_MONGODB_FALLBACK", True):
            with pytest.raises(RuntimeError, match="MongoDB initialization failed for the configured URI"):
                await init_db()

        assert client_factory.call_count == 1

    asyncio.run(run())


def test_local_database_fallback_requires_development_opt_in():
    """An explicit development setting permits trying local MongoDB after the configured URI."""
    async def run():
        failed_client = MagicMock()
        failed_client.admin.command = AsyncMock(side_effect=RuntimeError("connection failed"))

        mock_db = MagicMock()
        for collection_name in ("screenings", "users", "revoked_tokens"):
            getattr(mock_db, collection_name).create_index = AsyncMock()
        mock_db.users.find_one = AsyncMock()
        mock_db.users.insert_one = AsyncMock()

        local_client = MagicMock()
        local_client.admin.command = AsyncMock(return_value={"ok": 1})
        local_client.__getitem__.return_value = mock_db

        with patch("src.api.database.AsyncIOMotorClient", side_effect=[failed_client, local_client]) as client_factory, \
             patch("src.api.database.MONGODB_ENABLED", True), \
             patch("src.api.database.MONGODB_URI", "mongodb://configured.example:27017"), \
             patch("src.api.database.NUTRISENSE_ENV", "development"), \
             patch("src.api.database.ALLOW_LOCAL_MONGODB_FALLBACK", True):
            await init_db()

        attempted_uris = [call.args[0] for call in client_factory.call_args_list]
        assert attempted_uris == ["mongodb://configured.example:27017", "mongodb://127.0.0.1:27017"]
        mock_db.users.find_one.assert_not_called()
        mock_db.users.insert_one.assert_not_called()

    asyncio.run(run())
