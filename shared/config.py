"""Shared settings for all microservices."""

from pydantic_settings import BaseSettings
from functools import lru_cache


class SharedSettings(BaseSettings):
    """Settings shared across all microservices, loaded from .env."""

    # Google Gemini
    gemini_api_key: str = ""
    gemini_vision_model: str = "gemini-2.0-flash-lite"
    gemini_text_model: str = "gemini-2.0-flash-lite"
    gemini_embedding_model: str = "models/gemini-embedding-001"

    # MongoDB
    mongodb_uri: str = "mongodb://localhost:27017"
    mongodb_db_name: str = "job_agent"

    chroma_persist_dir: str = "./chroma_data"

    # Rate Limiting
    max_rpm: int = 15

    # JWT Auth — jwt_secret has no usable default; auth code must raise
    # rather than sign/verify with an empty secret. Generate one with:
    #   python -c "import secrets; print(secrets.token_urlsafe(48))"
    jwt_secret: str = ""
    jwt_algorithm: str = "HS256"
    access_token_expire_minutes: int = 15
    refresh_token_expire_days: int = 30

    # Per-user secret encryption (Task 1.2) — the Fernet key shared/crypto.py
    # uses to encrypt each user's own Gemini/Resend API keys before they're
    # written to Mongo. Also has no usable default; shared/crypto.py must
    # raise rather than encrypt/decrypt with an empty key. Generate one with:
    #   python -c "from cryptography.fernet import Fernet; print(Fernet.generate_key().decode())"
    encryption_key: str = ""

    model_config = {"env_file": ".env", "env_file_encoding": "utf-8", "extra": "ignore"}


@lru_cache()
def get_shared_settings() -> SharedSettings:
    return SharedSettings()
