"""Coordinator OTP authentication and shareable event invite code/link management."""

from __future__ import annotations

from datetime import datetime, timedelta, timezone
import hashlib
import hmac
import re
import secrets
from typing import Any, Optional
import uuid

from core.coordinators import CoordinatorManager
from core.database import CrowdDatabase

OTP_TTL_MINUTES = 5
OTP_MAX_ATTEMPTS = 5
PUBLIC_APP_BASE_URL = "https://crowdpulse-ai.cloud.run"
_INVITE_ALPHABET = "ABCDEFGHJKLMNPQRSTUVWXYZ23456789"


def normalize_identifier(raw: str) -> str:
    """Normalize phone or email identifier consistently for OTP & account lookup."""
    s = raw.strip()
    if "@" in s:
        return s.lower()
    digits = re.sub(r"[^0-9+]", "", s)
    return digits or s.lower()


def _hash_otp(otp: str, salt: str) -> str:
    return hashlib.pbkdf2_hmac("sha256", otp.encode("utf-8"), salt.encode("utf-8"), 60_000).hex()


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
    """Manages OTP login, Email & Password login, coordinator accounts, and invite links."""

    def __init__(self, db: CrowdDatabase) -> None:
        self.db = db

    def request_otp(
        self,
        identifier: str,
        ntfy_topic: str = "",
        purpose: str = "login",
    ) -> dict[str, Any]:
        """Generate a 6-digit OTP, store only its salted PBKDF2 hash, and deliver via ntfy or labeled demo fallback."""
        ident = normalize_identifier(identifier)
        if not ident or len(ident) < 4:
            return {"ok": False, "error": "Enter a valid phone number or email address."}

        existing = self.db.get_coordinator_account_by_identifier(ident)
        topic = normalize_ntfy_topic(ntfy_topic) or (
            normalize_ntfy_topic(str(existing.get("ntfy_topic", ""))) if existing else ""
        )

        otp = f"{secrets.randbelow(1_000_000):06d}"
        salt = secrets.token_hex(12)
        otp_hash = _hash_otp(otp, salt)
        now = datetime.now(timezone.utc)
        expires = now + timedelta(minutes=OTP_TTL_MINUTES)
        cid = f"otp_{uuid.uuid4().hex[:10]}"

        channel = "demo"
        delivery_detail = "SMS/email OTP gateway is not connected — showing Demo OTP on-screen (use Email & Password or enter an ntfy topic for live phone push)."
        if topic:
            status, code, _ms, detail = CoordinatorManager._send_over_channel(
                channel="ntfy",
                endpoint=f"https://ntfy.sh/{topic}",
                title="CrowdPulse Login OTP",
                body=(
                    f"Your CrowdPulse Coordinator {purpose} OTP is: {otp}\n"
                    f"Expires in {OTP_TTL_MINUTES} minutes. Do not share this code."
                ),
                severity="WARNING",
                payload={"type": "OTP", "identifier": ident},
            )
            if status == "DELIVERED":
                channel = "ntfy"
                delivery_detail = f"OTP sent live via ntfy topic `{topic}` (HTTP {code})."
            else:
                channel = "demo"
                delivery_detail = f"ntfy delivery unavailable ({detail}); showing Demo OTP on screen."

        self.db.create_otp_challenge(
            challenge_id=cid,
            identifier=ident,
            otp_hash=otp_hash,
            salt=salt,
            expires_at=expires.isoformat(),
            delivery_channel=channel,
        )
        return {
            "ok": True,
            "challenge_id": cid,
            "identifier": ident,
            "channel": channel,
            "ntfy_topic": topic,
            "expires_minutes": OTP_TTL_MINUTES,
            "detail": delivery_detail,
            # Only surfaced in UI when channel == 'demo' so real ntfy pushes stay secret
            "demo_otp": otp if channel == "demo" else None,
        }

    def verify_otp_and_login(
        self,
        identifier: str,
        otp_input: str,
        display_name: str = "",
        ntfy_topic: str = "",
        invite_code: str = "",
    ) -> dict[str, Any]:
        """Verify hashed OTP, enforce expiry & attempt cap, optionally redeem invite code, and return session user."""
        ident = normalize_identifier(identifier)
        code_clean = re.sub(r"\s+", "", otp_input.strip())
        if not re.fullmatch(r"\d{6}", code_clean):
            return {"ok": False, "error": "Enter the 6-digit OTP code."}

        challenge = self.db.get_latest_otp_challenge(ident)
        if not challenge:
            return {"ok": False, "error": "No active OTP request found. Request a new OTP first."}
        if int(challenge.get("consumed", 0)) == 1:
            return {"ok": False, "error": "That OTP was already used. Request a new OTP."}
        if int(challenge.get("attempts", 0)) >= OTP_MAX_ATTEMPTS:
            return {"ok": False, "error": "Too many failed attempts. Request a new OTP."}

        exp = datetime.fromisoformat(str(challenge["expires_at"]))
        if datetime.now(timezone.utc) > exp:
            return {"ok": False, "error": "OTP expired. Please request a new code."}

        expected_hash = str(challenge["otp_hash"])
        actual_hash = _hash_otp(code_clean, str(challenge["salt"]))
        if not hmac.compare_digest(expected_hash, actual_hash):
            self.db.increment_otp_attempts(str(challenge["challenge_id"]))
            left = max(0, OTP_MAX_ATTEMPTS - (int(challenge.get("attempts", 0)) + 1))
            return {"ok": False, "error": f"Incorrect OTP. {left} attempt(s) remaining."}

        # Validate invite code BEFORE consuming account creation if provided
        invite_row: Optional[dict[str, Any]] = None
        inv_clean = invite_code.strip().upper()
        if inv_clean:
            inv_chk = self.validate_invite_code(inv_clean)
            if not inv_chk["ok"]:
                return {"ok": False, "error": inv_chk["error"]}
            invite_row = inv_chk["invite"]

        self.db.mark_otp_consumed(str(challenge["challenge_id"]))

        existing = self.db.get_coordinator_account_by_identifier(ident)
        topic = normalize_ntfy_topic(ntfy_topic)
        now_iso = datetime.now(timezone.utc).isoformat()
        if existing is None:
            role = str(invite_row["role"]) if invite_row else "OWNER"
            event_id = str(invite_row["event_id"]) if invite_row else ""
            acc_id = f"acc_{uuid.uuid4().hex[:8]}"
            name_use = display_name.strip() or (ident.split("@")[0].title() if "@" in ident else f"Coordinator {ident[-4:]}")
            account = {
                "account_id": acc_id,
                "identifier": ident,
                "display_name": name_use,
                "role": role,
                "event_id": event_id,
                "ntfy_topic": topic,
                "invite_code_used": inv_clean,
                "active": 1,
                "created_at": now_iso,
                "last_login_at": now_iso,
            }
            self.db.upsert_coordinator_account(account)
        else:
            account = dict(existing)
            if display_name.strip():
                account["display_name"] = display_name.strip()
            if topic:
                account["ntfy_topic"] = topic
            if invite_row:
                account["event_id"] = str(invite_row["event_id"])
                account["invite_code_used"] = inv_clean
            account["last_login_at"] = now_iso
            self.db.upsert_coordinator_account(account)

        if invite_row:
            self.db.increment_invite_usage(inv_clean)

        return {"ok": True, "account": _public_account(account), "joined_event_id": str(invite_row["event_id"]) if invite_row else account.get("event_id", "")}

    def register_with_password(
        self,
        email: str,
        password: str,
        display_name: str = "",
        ntfy_topic: str = "",
        invite_code: str = "",
    ) -> dict[str, Any]:
        """Create a coordinator account (or set password for an existing OTP-only account) with salted PBKDF2 hash."""
        ident = normalize_identifier(email)
        if not ident or ("@" not in ident and len(ident) < 6):
            return {"ok": False, "error": "Enter a valid email address (or phone number)."}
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
            return {"ok": False, "error": "An account with this email already has a password. Use **Sign In** instead."}

        salt = secrets.token_hex(16)
        pw_hash = _hash_password(password, salt)
        topic = normalize_ntfy_topic(ntfy_topic)
        now_iso = datetime.now(timezone.utc).isoformat()

        if existing is None:
            role = str(invite_row["role"]) if invite_row else "OWNER"
            event_id = str(invite_row["event_id"]) if invite_row else ""
            name_use = display_name.strip() or (ident.split("@")[0].title() if "@" in ident else f"Coordinator {ident[-4:]}")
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
        return {"ok": True, "account": _public_account(account), "joined_event_id": str(invite_row["event_id"]) if invite_row else account.get("event_id", "")}

    def login_with_password(
        self,
        email: str,
        password: str,
        invite_code: str = "",
    ) -> dict[str, Any]:
        """Verify email + salted PBKDF2 password hash and optionally attach an invite code."""
        ident = normalize_identifier(email)
        if not ident or not password:
            return {"ok": False, "error": "Enter both email and password."}

        existing = self.db.get_coordinator_account_by_identifier(ident)
        if existing is None:
            return {"ok": False, "error": "No account found for that email. Switch to **Create Account** first."}

        stored_hash = str(existing.get("password_hash", "")).strip()
        stored_salt = str(existing.get("password_salt", "")).strip()
        if not stored_hash or not stored_salt:
            return {"ok": False, "error": "This account was created via OTP and has no password yet. Switch to **Create Account** to set a password, or use **OTP Login**."}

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
        return {"ok": True, "account": _public_account(account), "joined_event_id": str(invite_row["event_id"]) if invite_row else account.get("event_id", "")}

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
