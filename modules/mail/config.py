"""NeuralMailer service configuration.

Nothing here is a per-user value any more (Task 1.5e). The Resend API key
and the user's own sender/reply-to addresses moved to `users.settings`,
encrypted, and are read per request via
`modules.mail.services.email_service.resolve_send_credentials`. What is
left is genuinely deployment-wide: the shared "platform" sender identity
used for mode (b) of the two-mode sender rule, for the majority of users
who have not verified a domain of their own with Resend.
"""

from pydantic import AliasChoices, Field
from pydantic_settings import BaseSettings
from functools import lru_cache


class MailerSettings(BaseSettings):
    """NeuralMailer-specific settings."""

    # ── Platform sender identity (mode (b) of the two-mode sender rule) ──
    #
    # The address this deployment sends from on behalf of users who have not
    # saved a `sender_email` of their own. It must be on a domain verified in
    # the *sending user's* Resend account, which in practice means a shared
    # domain the operator has each user verify, or a self-hosted single-tenant
    # deployment. Empty is a valid state: it simply means mode (b) is
    # unavailable here and users must configure their own sender address
    # (email_service.SenderNotConfigured says exactly that).
    #
    # SENDER_EMAIL is accepted as a legacy alias because that is what this
    # field was called before 1.5e, when it was the single global sender for
    # the whole (single-user) application. The rename is the point: it is not
    # "your address" any more, it is the platform's.
    platform_sender_email: str = Field(
        default="",
        validation_alias=AliasChoices("PLATFORM_SENDER_EMAIL", "SENDER_EMAIL"),
    )

    # Display name shown next to the platform address. There is deliberately
    # no per-user equivalent: `users.settings` has no display-name field, and
    # inventing one here would be a setting nothing else in the system knows
    # about (see email_service.resolve_sender). Task 1.6 may want to add one
    # properly.
    #
    # No validation_alias here, unlike the address above: this field is new in
    # 1.5e, so it has no legacy name to accept, and `PLATFORM_SENDER_NAME` is
    # what pydantic-settings reads for it by default anyway.
    platform_sender_name: str = ""

    # Profile data (for fallback directory-based ingestion)
    profile_dir: str = "./data/profile"

    # Service
    port: int = 8001

    model_config = {"env_file": ".env", "env_file_encoding": "utf-8", "extra": "ignore"}


@lru_cache()
def get_settings() -> MailerSettings:
    return MailerSettings()
