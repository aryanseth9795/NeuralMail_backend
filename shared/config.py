"""Shared settings for all microservices."""

from pydantic_settings import BaseSettings
from functools import lru_cache


class SharedSettings(BaseSettings):
    """Settings shared across all microservices, loaded from .env."""

    # Google Gemini
    gemini_api_key: str = ""
    gemini_vision_model: str = "gemini-3.5-flash-lite"
    gemini_text_model: str = "gemini-3.5-flash-lite"
    gemini_embedding_model: str = "models/gemini-embedding-001"

    # MongoDB
    mongodb_uri: str = "mongodb://localhost:27017"
    mongodb_db_name: str = "job_agent"

    # ChromaDB. Two modes, chosen by whether `chroma_host` is set.
    #
    # Unset (the default) — the store is opened in-process from
    # `chroma_persist_dir`, which is how local development and the whole test
    # suite run: no container, no network, nothing to start first.
    #
    # Set — the store is a ChromaDB *server* reached over HTTP, which is how
    # production runs. The client and server versions have to agree; see the
    # `chromadb` pin in requirements.txt and the image tag in
    # docker-compose.yml, which are chosen as a pair.
    chroma_persist_dir: str = "./chroma_data"
    chroma_host: str = ""
    chroma_port: int = 8000

    # Browser origins allowed to call this API, comma-separated.
    #
    # A `str` rather than a `list[str]`: pydantic-settings parses a list field
    # from the environment as JSON, so the obvious `ALLOWED_ORIGINS=https://a`
    # would raise at startup and the value that actually worked would be
    # `["https://a"]`. Splitting a string ourselves keeps the .env readable.
    #
    # In production the frontend is served from the same host as the API, so
    # this list is largely redundant there — the `chrome-extension://` rule in
    # main.py is what actually matters, and it is deliberately not
    # configurable.
    allowed_origins: str = "http://localhost:3000,http://127.0.0.1:3000"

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

    def allowed_origin_list(self) -> list[str]:
        """`allowed_origins` split, trimmed, and emptied of blanks."""
        return [origin.strip() for origin in self.allowed_origins.split(",") if origin.strip()]


@lru_cache()
def get_shared_settings() -> SharedSettings:
    return SharedSettings()
