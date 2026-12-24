"""Role-based administrator authentication for sensitive identity & biometric data.

Roles:
  - VIEWER   : Public aggregate counts & anonymized recognition stats (no PII/contact/deletion)
  - OPERATOR : Live recognition, entry/exit logs, basic name/ID lookup (no contact PII/deletion)
  - ADMIN    : Full profile retrieval (incl. optional contact), registration, update, consent revoke/delete

Uses salted PBKDF2-HMAC-SHA256 password hashing (120,000 iterations). Zero plaintext
passwords are stored in source code or SQLite. Optional env vars:
  - CROWDPULSE_ADMIN_PASSWORD
  - CROWDPULSE_OPERATOR_PASSWORD
"""

from __future__ import annotations

import hashlib
import hmac
import os
import secrets
from typing import Optional

from core.database import CrowdDatabase

ROLE_LEVEL = {"VIEWER": 0, "OPERATOR": 1, "ADMIN": 2}
_ITERATIONS = 120_000


def hash_password(password: str, salt_hex: Optional[str] = None) -> str:
    salt = bytes.fromhex(salt_hex) if salt_hex else secrets.token_bytes(16)
    dk = hashlib.pbkdf2_hmac("sha256", password.encode("utf-8"), salt, _ITERATIONS)
    return f"pbkdf2_sha256${_ITERATIONS}${salt.hex()}${dk.hex()}"


def verify_password(password: str, stored_hash: str) -> bool:
    try:
        alg, iters_s, salt_hex, expected_hex = stored_hash.split("$")
        if alg != "pbkdf2_sha256":
            return False
        dk = hashlib.pbkdf2_hmac("sha256", password.encode("utf-8"), bytes.fromhex(salt_hex), int(iters_s))
        return hmac.compare_digest(dk.hex(), expected_hex)
    except Exception:
        return False


def has_role_at_least(current_role: str, required_role: str) -> bool:
    return ROLE_LEVEL.get(current_role.upper(), 0) >= ROLE_LEVEL.get(required_role.upper(), 99)


def permissions_for(role: str) -> dict[str, bool]:
    r = role.upper()
    return {
        "view_aggregates": True,
        "run_live_recognition": has_role_at_least(r, "OPERATOR"),
        "view_profiles": has_role_at_least(r, "OPERATOR"),
        "view_entry_exit": has_role_at_least(r, "OPERATOR"),
        "view_contact_pii": has_role_at_least(r, "ADMIN"),
        "manage_identities": has_role_at_least(r, "ADMIN"),
        "revoke_consent": has_role_at_least(r, "ADMIN"),
    }


def is_auth_configured(db: CrowdDatabase) -> dict[str, bool]:
    """Return whether ADMIN / OPERATOR passphrases are configured via env or SQLite."""
    env_admin = bool(os.getenv("CROWDPULSE_ADMIN_PASSWORD", "").strip())
    env_op = bool(os.getenv("CROWDPULSE_OPERATOR_PASSWORD", "").strip())
    db_admin = db.get_auth_hash("ADMIN") is not None
    db_op = db.get_auth_hash("OPERATOR") is not None
    return {
        "ADMIN": env_admin or db_admin,
        "OPERATOR": env_op or db_op,
        "any_configured": env_admin or env_op or db_admin or db_op,
    }


def configure_role_password(db: CrowdDatabase, role: str, password: str) -> tuple[bool, str]:
    r = role.upper()
    if r not in {"ADMIN", "OPERATOR"}:
        return False, "Role must be ADMIN or OPERATOR."
    if len(password.strip()) < 6:
        return False, "Passphrase must be at least 6 characters."
    pw_hash = hash_password(password.strip())
    db.set_auth_hash(r, pw_hash)
    return True, f"{r} passphrase saved securely (PBKDF2-SHA256)."


def authenticate_role(db: CrowdDatabase, role: str, password: str) -> bool:
    """Verify passphrase against env var (preferred) or SQLite salted PBKDF2 hash."""
    r = role.upper()
    if r == "VIEWER":
        return True
    env_val = os.getenv(f"CROWDPULSE_{r}_PASSWORD", "").strip()
    if env_val:
        return hmac.compare_digest(password.strip().encode("utf-8"), env_val.encode("utf-8"))
    stored = db.get_auth_hash(r)
    if stored:
        return verify_password(password.strip(), stored)
    return False
