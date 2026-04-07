from pydantic_settings import BaseSettings
from functools import lru_cache


class Settings(BaseSettings):
    """Application settings loaded from .env file."""

    # Google Gemini
    gemini_api_key: str = ""
    gemini_vision_model: str = "gemini-3.1-flash-lite-preview"
    gemini_text_model: str = "gemini-3.1-flash-lite-preview"
    gemini_embedding_model: str = "models/gemini-embedding-001"

    # MongoDB
    mongodb_uri: str = "mongodb://localhost:27017"
    mongodb_db_name: str = "job_agent"

    # Resend (Email)
    resend_api_key: str = ""
    sender_email: str = "aryanseth@aryantechie.in"
    reply_to_email: str = "iiitianaryan@gmail.com"

    # ChromaDB
    chroma_persist_dir: str = "./chroma_data"

    # Profile data
    profile_dir: str = "./data/profile"

    model_config = {"env_file": ".env", "env_file_encoding": "utf-8", "extra": "ignore"}


@lru_cache()
def get_settings() -> Settings:
    return Settings()
