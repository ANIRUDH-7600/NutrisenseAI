"""
Configuration module for NutriSense AI Backend API.
Environment variables control execution mode, CORS, and model paths.
"""

import os
from pathlib import Path
from typing import List
from dotenv import load_dotenv

# Load .env file from backend/ or project root if present
_current_dir = Path(__file__).resolve().parent
_backend_env = _current_dir.parent.parent / ".env"
_root_env = _current_dir.parent.parent.parent / ".env"

if _backend_env.exists():
    load_dotenv(dotenv_path=_backend_env)
elif _root_env.exists():
    load_dotenv(dotenv_path=_root_env)
else:
    load_dotenv()

# Environment: 'development' or 'production'
NUTRISENSE_ENV: str = os.getenv("NUTRISENSE_ENV", "development").lower()
ALLOW_LOCAL_MONGODB_FALLBACK: bool = (
    NUTRISENSE_ENV == "development"
    and os.getenv("ALLOW_LOCAL_MONGODB_FALLBACK", "false").lower() in ("true", "1", "yes")
)

# Default development origins
DEFAULT_DEV_ORIGINS = [
    "http://localhost:3000",
    "http://localhost:5173",
    "http://127.0.0.1:3000",
    "http://127.0.0.1:5173"
]

def get_allowed_origins() -> List[str]:
    """Retrieves allowed CORS origins from environment or safe defaults."""
    env_origins = os.getenv("NUTRISENSE_ALLOWED_ORIGINS")
    if env_origins:
        return [origin.strip() for origin in env_origins.split(",") if origin.strip()]
    if NUTRISENSE_ENV == "development":
        return DEFAULT_DEV_ORIGINS
    return []

ALLOWED_ORIGINS: List[str] = get_allowed_origins()

# Registry path
MODEL_REGISTRY_PATH: str = os.getenv("MODEL_REGISTRY_PATH", "models/model_registry.json")

# Database Configuration (MongoDB)
MONGODB_URI: str = os.getenv("MONGODB_URI", "mongodb://localhost:27017")
MONGODB_DB_NAME: str = os.getenv("MONGODB_DB_NAME", "nutrisense_ai")
MONGODB_ENABLED: bool = os.getenv("MONGODB_ENABLED", "true").lower() in ("true", "1", "yes")
MONGODB_SERVER_SELECTION_TIMEOUT_MS: int = int(os.getenv("MONGODB_TIMEOUT_MS", "2000"))

# Authentication & Security Configuration (JWT & Password Hashing)
JWT_SECRET: str = os.getenv("JWT_SECRET", "").strip()
if not JWT_SECRET or JWT_SECRET == "replace_with_a_secure_random_secret_at_least_32_characters_long":
    raise RuntimeError("JWT_SECRET must be configured with a secure random value before starting the application.")
JWT_ALGORITHM: str = os.getenv("JWT_ALGORITHM", "HS256")
ACCESS_TOKEN_EXPIRE_MINUTES: int = int(os.getenv("ACCESS_TOKEN_EXPIRE_MINUTES", "1440"))
BCRYPT_ROUNDS: int = int(os.getenv("BCRYPT_ROUNDS", "12"))


# API Metadata
API_TITLE: str = "NutriSense AI: Childhood Malnutrition Risk Intelligence API"
API_VERSION: str = "1.0.0"
API_DESCRIPTION: str = (
    "Community pre-screening risk intelligence API for early childhood undernutrition "
    "(Stunting, Underweight, Wasting) under Scenario A (non-invasive community pre-screening support). "
    "All outputs are statistical screening predictions and do not represent clinical diagnoses."
)
