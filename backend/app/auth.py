from __future__ import annotations

import base64
import hashlib
import hmac
import os
import time

from fastapi import Request

SESSION_COOKIE_NAME = "skysolver_session"


def get_auth_user() -> str:
    return os.environ.get("SKYSOLVER_AUTH_USER", "admin")


def get_auth_password() -> str:
    return os.environ.get("SKYSOLVER_AUTH_PASSWORD", "")


def is_auth_enabled() -> bool:
    return bool(get_auth_password())


def get_session_days() -> int:
    raw = os.environ.get("SKYSOLVER_SESSION_DAYS", "7")
    try:
        days = int(raw)
    except ValueError:
        days = 7
    return max(1, days)


def _get_session_secret() -> bytes:
    secret = os.environ.get("SKYSOLVER_SESSION_SECRET", "")
    if not secret:
        seed = f"skysolver:{get_auth_user()}:{get_auth_password()}"
        secret = hashlib.sha256(seed.encode("utf-8")).hexdigest()
    return secret.encode("utf-8")


def verify_credentials(username: str, password: str) -> bool:
    if not is_auth_enabled():
        return True
    user_ok = hmac.compare_digest(username.encode("utf-8"), get_auth_user().encode("utf-8"))
    pass_ok = hmac.compare_digest(password.encode("utf-8"), get_auth_password().encode("utf-8"))
    return bool(user_ok and pass_ok)


def create_session_token(username: str) -> tuple[str, int]:
    """Return (signed_token, max_age_seconds) valid for SKYSOLVER_SESSION_DAYS."""
    max_age = get_session_days() * 86400
    exp = int(time.time()) + max_age
    payload = f"{username}|{exp}".encode("utf-8")
    payload_b64 = base64.urlsafe_b64encode(payload).decode("ascii").rstrip("=")
    sig = hmac.new(_get_session_secret(), payload_b64.encode("ascii"), hashlib.sha256).hexdigest()
    return f"{payload_b64}.{sig}", max_age


def verify_session_token(token: str | None) -> str | None:
    """Verify HMAC signature and expiry. Returns username if valid, else None."""
    if not token or "." not in token:
        return None
    payload_b64, sig = token.split(".", 1)
    expected = hmac.new(
        _get_session_secret(), payload_b64.encode("ascii"), hashlib.sha256
    ).hexdigest()
    if not hmac.compare_digest(sig, expected):
        return None
    try:
        padded = payload_b64 + "=" * (-len(payload_b64) % 4)
        decoded = base64.urlsafe_b64decode(padded.encode("ascii")).decode("utf-8")
        username, exp_str = decoded.rsplit("|", 1)
        exp = int(exp_str)
    except Exception:
        return None
    if exp <= int(time.time()):
        return None
    if not hmac.compare_digest(username.encode("utf-8"), get_auth_user().encode("utf-8")):
        return None
    return username


def is_https_request(request: Request) -> bool:
    proto = request.headers.get("x-forwarded-proto", "").split(",")[0].strip().lower()
    if proto == "https":
        return True
    return request.url.scheme.lower() == "https"
