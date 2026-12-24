"""Authenticated symmetric encryption for biometric face embeddings at rest.

Uses cryptography.fernet.Fernet (AES-128-CBC + HMAC-SHA256) with a key from:
  1. CROWDPULSE_BIOMETRIC_KEY environment variable (base64url 32-byte Fernet key), or
  2. Local key file data/.biometric.key (0o600, gitignored & gcloudignored).

Plaintext float32 embeddings are never persisted to SQLite.
"""

from __future__ import annotations

import json
import os
from pathlib import Path
import stat

from cryptography.fernet import Fernet, InvalidToken
import numpy as np

from config.settings import DATA_DIR

_KEY_FILE = DATA_DIR / ".biometric.key"
ENCRYPTION_SCHEME = "fernet-aes128-hmac-sha256"


def _load_or_create_key() -> bytes:
    env_key = os.getenv("CROWDPULSE_BIOMETRIC_KEY", "").strip()
    if env_key:
        raw = env_key.encode("utf-8")
        # Validate immediately so misconfigured keys fail loud
        Fernet(raw)
        return raw

    if _KEY_FILE.exists():
        raw = _KEY_FILE.read_bytes().strip()
        Fernet(raw)
        return raw

    _KEY_FILE.parent.mkdir(parents=True, exist_ok=True)
    new_key = Fernet.generate_key()
    _KEY_FILE.write_bytes(new_key)
    try:
        os.chmod(_KEY_FILE, stat.S_IRUSR | stat.S_IWUSR)
    except OSError:
        pass
    return new_key


def _fernet() -> Fernet:
    return Fernet(_load_or_create_key())


def encrypt_embedding(embedding: np.ndarray) -> str:
    """Serialize and Fernet-encrypt a 1-D float32 face embedding."""
    vec = np.asarray(embedding, dtype=np.float32).flatten()
    payload = json.dumps(vec.round(6).tolist()).encode("utf-8")
    return _fernet().encrypt(payload).decode("utf-8")


def decrypt_embedding(token: str) -> np.ndarray:
    """Decrypt a Fernet token back into a (1, D) float32 face embedding."""
    try:
        raw = _fernet().decrypt(token.encode("utf-8"))
        arr = json.loads(raw.decode("utf-8"))
        return np.asarray(arr, dtype=np.float32).reshape(1, -1)
    except (InvalidToken, ValueError, TypeError) as exc:
        raise ValueError("Unable to decrypt biometric template (key mismatch or corrupted token).") from exc
