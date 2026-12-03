"""
Varuna authentication + server-enforced roles.

Fixes Varuna bugs B1/B2: roles used to be a UI-only choice and every authority route was
open. Now:

  * Clients send a Firebase ID token: `Authorization: Bearer <token>`.
  * The server verifies it (signature, expiry, audience = FIREBASE_PROJECT_ID).
  * The ROLE is decided here, never by the client:
        admin      -> uid/email in VARUNA_ADMIN_UIDS / VARUNA_ADMIN_EMAILS
        authority  -> verified email in VARUNA_AUTHORITY_EMAILS, OR redeemed a valid
                      VARUNA_AUTHORITY_INVITE_CODES code (stored server-side in `roles`)
        fisher     -> everyone else who is signed in
        guest      -> no/invalid token (only allowed on routes that opt in)

Roles rank: guest < fisher < authority < admin. `authority` can do everything `fisher` can.

Dev mode: if VARUNA_ALLOW_DEV_AUTH=1 a token of the form `dev:<uid>` is accepted so you can
demo without Firebase. It is OFF by default and logs a loud warning when enabled. The role
is STILL looked up server-side, so a dev token cannot self-promote.
"""
from __future__ import annotations

import hmac
import logging
import os
import threading
import time
from collections import defaultdict, deque
from dataclasses import dataclass
from typing import Callable

from fastapi import Depends, HTTPException, Request

from varuna_store import get_store

logger = logging.getLogger("varuna.auth")

RANK = {"guest": 0, "fisher": 1, "authority": 2, "admin": 3}


def _csv(name: str) -> set[str]:
    return {x.strip().lower() for x in os.getenv(name, "").split(",") if x.strip()}


@dataclass
class Principal:
    uid: str
    role: str = "guest"
    email: str = ""
    name: str = ""
    org: str = ""

    @property
    def is_guest(self) -> bool:
        return self.role == "guest"

    def at_least(self, role: str) -> bool:
        return RANK.get(self.role, 0) >= RANK[role]


def dev_auth_enabled() -> bool:
    return os.getenv("VARUNA_ALLOW_DEV_AUTH", "0").strip() == "1"


if dev_auth_enabled():
    logger.warning("VARUNA_ALLOW_DEV_AUTH=1 -- dev tokens are accepted. NEVER enable this in production.")


def _verify_firebase(token: str) -> dict:
    project = os.getenv("FIREBASE_PROJECT_ID", "").strip()
    if not project:
        raise HTTPException(503, "Server auth is not configured (FIREBASE_PROJECT_ID missing).")
    try:
        from google.auth.transport import requests as g_requests
        from google.oauth2 import id_token
        return id_token.verify_firebase_token(token, g_requests.Request(), audience=project)
    except Exception as exc:
        raise HTTPException(401, f"Invalid or expired sign-in token: {str(exc)[:120]}")


def resolve_role(uid: str, email: str, email_verified: bool, claim_role: str | None = None) -> tuple[str, str]:
    """Return (role, org). Server-side only."""
    if uid.lower() in _csv("VARUNA_ADMIN_UIDS") or (email_verified and email.lower() in _csv("VARUNA_ADMIN_EMAILS")):
        return "admin", "admin"
    if email_verified and email and email.lower() in _csv("VARUNA_AUTHORITY_EMAILS"):
        return "authority", ""
    rec = get_store().get("roles", uid)
    if rec and rec.get("role") in RANK:
        return rec["role"], rec.get("org", "")
    # Firebase custom claim is also server-set (Admin SDK), so honour it.
    if claim_role in ("authority", "admin"):
        return claim_role, ""
    return "fisher", ""


def principal_from_request(request: Request) -> Principal:
    header = request.headers.get("Authorization", "")
    if not header.lower().startswith("bearer "):
        return Principal(uid=f"guest:{request.client.host if request.client else 'unknown'}")
    token = header[7:].strip()
    if dev_auth_enabled() and token.startswith("dev:"):
        uid = token[4:].strip()[:64] or "dev-user"
        role, org = resolve_role(uid, "", False)
        return Principal(uid=uid, role=role, org=org, name=uid)
    claims = _verify_firebase(token)
    uid = claims.get("user_id") or claims.get("sub")
    email = claims.get("email", "") or ""
    role, org = resolve_role(uid, email, bool(claims.get("email_verified")), claims.get("role"))
    return Principal(uid=uid, role=role, email=email, name=claims.get("name", "") or email, org=org)


def optional_principal(request: Request) -> Principal:
    """Guest allowed. Used by legacy read-only routes."""
    try:
        return principal_from_request(request)
    except HTTPException:
        raise


def require_role(minimum: str) -> Callable[[Request], Principal]:
    def dep(request: Request) -> Principal:
        p = principal_from_request(request)
        if p.is_guest:
            raise HTTPException(401, "Sign in required.")
        if not p.at_least(minimum):
            raise HTTPException(403, f"Requires role '{minimum}'.")
        request.state.principal = p
        return p
    return dep


current_user = require_role("fisher")
require_authority = require_role("authority")
require_admin = require_role("admin")


def redeem_invite(principal: Principal, code: str) -> str:
    """Grant `authority` for a valid invite code. Constant-time comparison."""
    codes = [c.strip() for c in os.getenv("VARUNA_AUTHORITY_INVITE_CODES", "").split(",") if c.strip()]
    ok = any(hmac.compare_digest(code.strip().encode(), c.encode()) for c in codes) if code.strip() else False
    if not ok:
        raise HTTPException(403, "Invalid invite code.")
    get_store().put("roles", principal.uid, {
        "uid": principal.uid, "role": "authority", "org": "", "granted_at": time.time(),
        "granted_via": "invite", "email": principal.email,
    })
    return "authority"


# --------------------------------------------------------------------------
# Rate limiting (in-process; enough to stop casual abuse of Gemini-backed routes)
# --------------------------------------------------------------------------
_hits: dict[str, deque] = defaultdict(deque)
_hits_lock = threading.Lock()


def rate_limit(name: str, limit: int, per_s: int = 60) -> Callable[[Request], None]:
    def dep(request: Request) -> None:
        key = request.headers.get("Authorization", "")[-24:] or (request.client.host if request.client else "x")
        k = f"{name}:{key}"
        now = time.time()
        with _hits_lock:
            q = _hits[k]
            while q and now - q[0] > per_s:
                q.popleft()
            if len(q) >= limit:
                raise HTTPException(429, "Too many requests, slow down.")
            q.append(now)
    return dep


def audit(principal: Principal, action: str, target: str = "", detail: dict | None = None) -> None:
    ts = time.time()
    get_store().put("audit", f"{int(ts * 1000)}-{principal.uid[:8]}", {
        "ts": ts, "uid": principal.uid, "email": principal.email, "role": principal.role,
        "action": action, "target": target, "detail": detail or {},
    })
