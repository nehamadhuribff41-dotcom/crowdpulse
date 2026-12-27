"""Lightweight zero-dependency Firestore REST sync for CrowdPulse persistent state.

Syncs the 4 critical user-owned tables across Cloud Run restarts & redeploys:
  - coordinator_accounts (email, display_name, role, ntfy_topic, salted PBKDF2 hash/salt)
  - registered_events    (name, type, GPS, radius, zones, exits, camera feeds, ntfy_topic)
  - event_invites        (invite_code, event_id, role, max_uses, uses, active, expires_at)
  - coordinators         (zone coordinator alert devices)

Uses only Python stdlib + Cloud Run's built-in metadata server OAuth token
(`roles/datastore.user`). Locally (without metadata server or explicit env var),
every operation degrades gracefully to a fast no-op so local dev & pytest stay offline-safe.
"""

from __future__ import annotations

import json
import os
import threading
import time
from typing import Any, Optional
import urllib.error
import urllib.parse
import urllib.request

DEFAULT_PROJECT_ID = os.getenv("CROWDPULSE_FIRESTORE_PROJECT", "helpful-argon-n4flp")
DEFAULT_DATABASE_ID = os.getenv("CROWDPULSE_FIRESTORE_DB", "crowdpulse-db")
_METADATA_TOKEN_URL = (
    "http://metadata.google.internal/computeMetadata/v1/instance/service-accounts/default/token"
)
_SYNC_COLLECTIONS = (
    "coordinator_accounts",
    "registered_events",
    "event_invites",
    "coordinators",
)


def _to_fs_value(val: Any) -> dict[str, Any]:
    if val is None:
        return {"nullValue": None}
    if isinstance(val, bool):
        return {"booleanValue": val}
    if isinstance(val, int):
        return {"integerValue": str(val)}
    if isinstance(val, float):
        return {"doubleValue": val}
    if isinstance(val, (list, dict)):
        return {"stringValue": json.dumps(val)}
    return {"stringValue": str(val)}


def _from_fs_value(v: dict[str, Any]) -> Any:
    if "nullValue" in v:
        return None
    if "booleanValue" in v:
        return bool(v["booleanValue"])
    if "integerValue" in v:
        try:
            return int(v["integerValue"])
        except Exception:
            return 0
    if "doubleValue" in v:
        try:
            return float(v["doubleValue"])
        except Exception:
            return 0.0
    if "stringValue" in v:
        return str(v["stringValue"])
    return None


class FirestoreSync:
    """Thread-safe REST client persisting critical CrowdPulse records to Firestore."""

    def __init__(
        self,
        project_id: str = DEFAULT_PROJECT_ID,
        database_id: str = DEFAULT_DATABASE_ID,
    ) -> None:
        self.project_id = project_id.strip()
        self.database_id = database_id.strip()
        self.base_url = (
            f"https://firestore.googleapis.com/v1/projects/{self.project_id}"
            f"/databases/{self.database_id}/documents"
        )
        self._lock = threading.Lock()
        self._token: str = ""
        self._token_exp: float = 0.0
        self._available: Optional[bool] = None
        self._last_fail_ts: float = 0.0
        # Only probe metadata server on Cloud Run (K_SERVICE set) or when explicitly opted in
        self._enabled_env = bool(os.getenv("K_SERVICE")) or os.getenv("CROWDPULSE_ENABLE_FIRESTORE") == "1"

    def is_enabled(self) -> bool:
        if not self._enabled_env or not self.project_id or not self.database_id:
            return False
        if self._available is False and (time.time() - self._last_fail_ts) < 30.0:
            return False
        return bool(self._get_token())

    def _get_token(self) -> str:
        now = time.time()
        with self._lock:
            if self._token and now < self._token_exp - 60:
                return self._token
            if not self._enabled_env:
                return ""
            if self._available is False and (now - self._last_fail_ts) < 30.0:
                return ""
            try:
                req = urllib.request.Request(
                    _METADATA_TOKEN_URL,
                    headers={"Metadata-Flavor": "Google"},
                )
                with urllib.request.urlopen(req, timeout=2.5) as resp:
                    data = json.loads(resp.read().decode("utf-8"))
                tok = str(data.get("access_token", ""))
                expires_in = float(data.get("expires_in", 300))
                if tok:
                    self._token = tok
                    self._token_exp = now + expires_in
                    self._available = True
                    self._last_fail_ts = 0.0
                    return tok
            except Exception:
                self._available = False
                self._last_fail_ts = now
                return ""
        return ""

    def _request(
        self,
        method: str,
        url: str,
        body: Optional[dict[str, Any]] = None,
        timeout: float = 4.5,
    ) -> Optional[dict[str, Any]]:
        tok = self._get_token()
        if not tok:
            return None
        headers = {"Authorization": f"Bearer {tok}"}
        data_bytes = None
        if body is not None:
            data_bytes = json.dumps(body).encode("utf-8")
            headers["Content-Type"] = "application/json"
        req = urllib.request.Request(url, data=data_bytes, headers=headers, method=method)
        try:
            with urllib.request.urlopen(req, timeout=timeout) as resp:
                raw = resp.read().decode("utf-8")
                return json.loads(raw) if raw.strip() else {}
        except urllib.error.HTTPError as exc:
            if exc.code == 404:
                return None
            return None
        except Exception:
            return None

    def upsert_doc(self, collection: str, doc_id: str, record: dict[str, Any]) -> bool:
        if not self._enabled_env or not doc_id:
            return False
        safe_id = urllib.parse.quote(str(doc_id), safe="")
        url = f"{self.base_url}/{collection}/{safe_id}"
        fields = {k: _to_fs_value(v) for k, v in record.items()}
        res = self._request("PATCH", url, body={"fields": fields})
        return res is not None

    def delete_doc(self, collection: str, doc_id: str) -> bool:
        if not self._enabled_env or not doc_id:
            return False
        safe_id = urllib.parse.quote(str(doc_id), safe="")
        url = f"{self.base_url}/{collection}/{safe_id}"
        res = self._request("DELETE", url)
        return res is not None

    def list_docs(self, collection: str, page_size: int = 200) -> list[dict[str, Any]]:
        if not self._enabled_env:
            return []
        url = f"{self.base_url}/{collection}?pageSize={int(page_size)}"
        res = self._request("GET", url, timeout=5.0)
        if not res or "documents" not in res:
            return []
        out: list[dict[str, Any]] = []
        for doc in res.get("documents", []):
            fields = doc.get("fields", {})
            if isinstance(fields, dict):
                out.append({k: _from_fs_value(v) for k, v in fields.items()})
        return out
