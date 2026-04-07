"""AES-256 encryption for secure session cookie storage."""

import json
import base64
from typing import List, Dict

from cryptography.fernet import Fernet

from modules.gform.config import get_settings


class SessionEncryptor:
    """Encrypts and decrypts Playwright session cookies."""

    def __init__(self, key: str = None):
        """Initialize with Fernet encryption key."""
        if not key:
            key = get_settings().session_encryption_key
        
        # Ensure key is bytes
        if isinstance(key, str):
            key = key.encode()
            
        self._fernet = Fernet(key)

    def encrypt_session(self, cookies: List[Dict]) -> bytes:
        """Encrypt cookie list into secure bytes."""
        json_data = json.dumps(cookies)
        return self._fernet.encrypt(json_data.encode("utf-8"))

    def decrypt_session(self, encrypted_bytes: bytes) -> List[Dict]:
        """Decrypt secure bytes back into a cookie list."""
        try:
            decrypted_data = self._fernet.decrypt(encrypted_bytes)
            return json.loads(decrypted_data.decode("utf-8"))
        except Exception as e:
            print(f"Session decryption failed: {e}")
            return []

    @staticmethod
    def generate_key() -> str:
        """Helper to generate a new key for the .env file."""
        return Fernet.generate_key().decode()
