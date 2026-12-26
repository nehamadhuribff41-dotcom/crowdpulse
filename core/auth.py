"""Coordinator Email & Password authentication and shareable event invite code/link management."""

from __future__ import annotations

from datetime import datetime, timedelta, timezone
import hashlib
import hmac
import re
import secrets
from typing import Any, Optional
import uuid

from core.database import CrowdDatabase

PUBLIC_APP_BASE_URL = "https://crowdpulse-ai.cloud.run"
_INVITE_ALPHABET = "ABCDEFGHJKLMNPQRSTUVWXYZ23456789"
_EMAIL_RE = re.compile(r"^[^@\s]+@[^@\s]+\.[^@\s]+$")


def normalize_identifier(raw: str) -> str:
    """Normalize email address (lowercase, trimmed) for account lookup."""
    return raw.strip().lower()


def _is_valid_email(email: str) -> bool:
    return bool(_EMAIL_RE.match(email.strip()))


def _hash_password(password: str, salt: str) -> str:
    return hashlib.pbkdf2_hmac("sha256", password.encode("utf-8"), salt.encode("utf-8"), 120_000).hex()


def _public_account(account: dict[str, Any]) -> dict[str, Any]:
    """Strip password hashes/salts before storing user dict in Streamlit session state."""
    return {k: v for k, v in account.items() if k not in {"password_hash", "password_salt"}}


def generate_invite_code(prefix: str = "CP") -> str:
    body = "".join(secrets.choice(_INVITE_ALPHABET) for _ in range(6))
    return f"{prefix}-{body}"


def build_invite_link(invite_code: str, base_url: str = PUBLIC_APP_BASE_URL) -> str:
    return f"{base_url.rstrip('/')}/?invite={invite_code.strip().upper()}"


def normalize_ntfy_topic(raw: str) -> str:
    """Return clean ntfy topic slug (or empty string if blank)."""
    s = raw.strip()
    if not s:
        return ""
    if s.startswith(("http://", "https://")):
        return s.rstrip("/").split("/")[-1].strip()
    return re.sub(r"[^a-zA-Z0-9_-]", "-", s.lstrip("/")).strip("-")


class CoordinatorAuthManager:
    """Manages Email & Password login/signup, coordinator accounts, and shareable event invite links."""

    def __init__(self, db: CrowdDatabase) -> None:
        self.db = db

    def register_with_password(
        self,
        email: str,
        password: str,
        display_name: str = "",
        ntfy_topic: str = "",
        invite_code: str = "",
    ) -> dict[str, Any]:
        """Create a coordinator account with a valid email and salted PBKDF2-SHA256 password hash."""
        ident = normalize_identifier(email)
        if not _is_valid_email(ident):
            return {"ok": False, "error": "Enter a valid email address (for example, name@event.org)."}
        if len(password) < 6:
            return {"ok": False, "error": "Password must be at least 6 characters long."}

        invite_row: Optional[dict[str, Any]] = None
        inv_clean = invite_code.strip().upper()
        if inv_clean:
            inv_chk = self.validate_invite_code(inv_clean)
            if not inv_chk["ok"]:
                return {"ok": False, "error": inv_chk["error"]}
            invite_row = inv_chk["invite"]

        existing = self.db.get_coordinator_account_by_identifier(ident)
        if existing is not None and str(existing.get("password_hash", "")).strip():
            return {"ok": False, "error": "An account with this email already exists. Switch to **Sign In**."}

        salt = secrets.token_hex(16)
        pw_hash = _hash_password(password, salt)
        topic = normalize_ntfy_topic(ntfy_topic)
        now_iso = datetime.now(timezone.utc).isoformat()

        if existing is None:
            role = str(invite_row["role"]) if invite_row else "OWNER"
            event_id = str(invite_row["event_id"]) if invite_row else ""
            name_use = display_name.strip() or ident.split("@")[0].replace(".", " ").title()
            account = {
                "account_id": f"acc_{uuid.uuid4().hex[:8]}",
                "identifier": ident,
                "display_name": name_use,
                "role": role,
                "event_id": event_id,
                "ntfy_topic": topic,
                "invite_code_used": inv_clean,
                "password_hash": pw_hash,
                "password_salt": salt,
                "active": 1,
                "created_at": now_iso,
                "last_login_at": now_iso,
            }
        else:
            account = dict(existing)
            if display_name.strip():
                account["display_name"] = display_name.strip()
            if topic:
                account["ntfy_topic"] = topic
            if invite_row:
                account["event_id"] = str(invite_row["event_id"])
                account["invite_code_used"] = inv_clean
            account["password_hash"] = pw_hash
            account["password_salt"] = salt
            account["last_login_at"] = now_iso

        self.db.upsert_coordinator_account(account)
        if invite_row:
            self.db.increment_invite_usage(inv_clean)
        return {
            "ok": True,
            "account": _public_account(account),
            "joined_event_id": str(invite_row["event_id"]) if invite_row else account.get("event_id", ""),
        }

    def login_with_password(
        self,
        email: str,
        password: str,
        invite_code: str = "",
    ) -> dict[str, Any]:
        """Verify email + salted PBKDF2 password hash and optionally attach an event invite code."""
        ident = normalize_identifier(email)
        if not ident or not password:
            return {"ok": False, "error": "Enter both email and password."}
        if not _is_valid_email(ident):
            return {"ok": False, "error": "Enter a valid email address."}

        existing = self.db.get_coordinator_account_by_identifier(ident)
        if existing is None:
            return {"ok": False, "error": "No account found for that email. Select **Create Account** first."}

        stored_hash = str(existing.get("password_hash", "")).strip()
        stored_salt = str(existing.get("password_salt", "")).strip()
        if not stored_hash or not stored_salt:
            return {"ok": False, "error": "Please set a password for this email using **Create Account**."}

        if not hmac.compare_digest(stored_hash, _hash_password(password, stored_salt)):
            return {"ok": False, "error": "Incorrect password. Please try again."}

        invite_row: Optional[dict[str, Any]] = None
        inv_clean = invite_code.strip().upper()
        if inv_clean:
            inv_chk = self.validate_invite_code(inv_clean)
            if not inv_chk["ok"]:
                return {"ok": False, "error": inv_chk["error"]}
            invite_row = inv_chk["invite"]

        account = dict(existing)
        if invite_row:
            account["event_id"] = str(invite_row["event_id"])
            account["invite_code_used"] = inv_clean
        account["last_login_at"] = datetime.now(timezone.utc).isoformat()
        self.db.upsert_coordinator_account(account)
        if invite_row:
            self.db.increment_invite_usage(inv_clean)
        return {
            "ok": True,
            "account": _public_account(account),
            "joined_event_id": str(invite_row["event_id"]) if invite_row else account.get("event_id", ""),
        }

    def create_invite(
        self,
        event_id: str,
        created_by: str,
        role: str = "COORDINATOR",
        max_uses: int = 10,
        valid_hours: int = 72,
    ) -> dict[str, Any]:
        code = generate_invite_code()
        now = datetime.now(timezone.utc)
        expires = now + timedelta(hours=max(1, int(valid_hours)))
        rec = {
            "invite_code": code,
            "event_id": str(event_id),
            "role": role.upper(),
            "created_by": str(created_by),
            "max_uses": max(1, int(max_uses)),
            "uses": 0,
            "expires_at": expires.isoformat(),
            "active": 1,
            "created_at": now.isoformat(),
        }
        self.db.create_event_invite(rec)
        rec["invite_link"] = build_invite_link(code)
        return rec

    def validate_invite_code(self, invite_code: str) -> dict[str, Any]:
        code = invite_code.strip().upper()
        if not code:
            return {"ok": False, "error": "Invite code is empty."}
        inv = self.db.get_event_invite(code)
        if not inv:
            return {"ok": False, "error": f"Invite code `{code}` was not found."}
        if int(inv.get("active", 0)) != 1:
            return {"ok": False, "error": f"Invite code `{code}` has been revoked."}
        if int(inv.get("uses", 0)) >= int(inv.get("max_uses", 1)):
            return {"ok": False, "error": f"Invite code `{code}` has reached its max uses."}
        exp = datetime.fromisoformat(str(inv["expires_at"]))
        if datetime.now(timezone.utc) > exp:
            return {"ok": False, "error": f"Invite code `{code}` has expired."}
        return {"ok": True, "invite": inv}
