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

    model_config = {"env_file": ".env", "env_file_encoding": "utf-8", "extra": "ignore"}


@lru_cache()
def get_shared_settings() -> SharedSettings:
    return SharedSettings()
