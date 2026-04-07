"""Resend email service — simple API-based email sending."""

import os
from pathlib import Path
from typing import Optional, List

import resend

from modules.mail.config import get_settings


def _init():
    """Configure Resend API key."""
    settings = get_settings()
    resend.api_key = settings.resend_api_key


def send_email(
    to: str,
    subject: str,
    body: str,
    attachment_paths: Optional[List[str]] = None,
) -> dict:
    """Send an email via Resend API.

    Args:
        to: Recipient email address
        subject: Email subject
        body: Email body (plain text)
        attachment_paths: Optional list of file paths to attach (e.g., resume + cover letter PDFs)

    Returns:
        Resend API response dict
    """
    _init()
    settings = get_settings()

    # Handle multiple email addresses separated by commas
    to_emails = [e.strip() for e in to.replace(";", ",").split(",") if e.strip()]

    params: dict = {
        "from": f"Aryan Seth <{settings.sender_email}>",
        "to": to_emails,
        "subject": subject,
        "text": body,
        "reply_to": settings.reply_to_email,
    }

    # Attach files if provided
    if attachment_paths:
        attachments = []
        for path in attachment_paths:
            if path and os.path.exists(path):
                filename = Path(path).name
                with open(path, "rb") as f:
                    file_content = list(f.read())
                attachments.append({
                    "filename": filename,
                    "content": file_content,
                })
        if attachments:
            params["attachments"] = attachments

    result = resend.Emails.send(params)
    return result
