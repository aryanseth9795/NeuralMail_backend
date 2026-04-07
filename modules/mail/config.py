"""NeuralMailer service configuration."""

from pydantic_settings import BaseSettings
from functools import lru_cache


class MailerSettings(BaseSettings):
    """NeuralMailer-specific settings."""

    # Resend (Email)
    resend_api_key: str = ""
    sender_email: str = "aryanseth@aryantechie.in"
    reply_to_email: str = "iiitianaryan@gmail.com"

    # Profile data (for fallback directory-based ingestion)
    profile_dir: str = "./data/profile"

    # Service
    port: int = 8001

    model_config = {"env_file": ".env", "env_file_encoding": "utf-8", "extra": "ignore"}


@lru_cache()
def get_settings() -> MailerSettings:
    return MailerSettings()
