"""
Varuna HTTP API: four routers on one server.

  /auth/*     who am I, redeem authority invite
  /public/*   no sign-in: bulletins, boundaries, UI strings
  /fisher/*   any signed-in user: ask, SOS, trip check-in, position, media
  /command/*  authority only: SOS inbox, overdue, vessels, breaches, bulletins, brief, audit

Safety rules kept from Varuna: verdicts are deterministic; Gemini explains/translates/triages;
simulated data is never presented as real; geofence wording is 'requires verification'.
"""
from __future__ import annotations

import asyncio
import base64
import hashlib
import json
import os
import time
import uuid
from typing import Optional

from fastapi import (APIRouter, BackgroundTasks, Depends, File, Form, HTTPException,
                     Query, Request, UploadFile)
from fastapi.responses import Response, StreamingResponse
from pydantic import BaseModel, Field

import llm_client
import varuna_ai as ai
from auth import (Principal, audit, current_user, rate_limit, redeem_invite,
                  require_authority, principal_from_request)
from varuna_store import get_store

MAX_UPLOAD = 6 * 1024 * 1024
MEDIA_STORE_LIMIT = 700 * 1024          # Firestore doc limit is 1 MB
OVERDUE_GRACE_S = int(os.getenv("VARUNA_OVERDUE_GRACE_MIN", "0") or 0) * 60
POSITION_STALE_S = 3 * 3600

auth_router = APIRouter(prefix="/auth", tags=["auth"])
public_router = APIRouter(prefix="/public", tags=["public"])
fisher_router = APIRouter(prefix="/fisher", tags=["fisher"])
command_router = APIRouter(prefix="/command", tags=["command"])

_ai_limit = Depends(rate_limit("ai", 20, 60))


def _now() -> float:
    return time.time()


async def _read_upload(f: UploadFile | None) -> tuple[bytes, str] | None:
    if f is None:
        return None
    data = await f.read()
    if not data:
        return None
    if len(data) > MAX_UPLOAD:
        raise HTTPException(413, "File too large (max 6 MB).")
    return data, f.content_type or "application/octet-stream"


def _valid_pos(lat: float, lon: float) -> None:
    if not (-90 <= lat <= 90 and -180 <= lon <= 180):
        raise HTTPException(422, "Invalid coordinates.")


# ============================== auth ======================================
class InviteBody(BaseModel):
    code: str


@auth_router.get("/me")
def me(request: Request):
    p = principal_from_request(request)
    return {"uid": p.uid, "role": p.role, "email": p.email, "name": p.name, "org": p.org}


@auth_router.post("/redeem-invite", dependencies=[Depends(rate_limit("invite", 5, 300))])
def redeem(body: InviteBody, p: Principal = Depends(current_user)):
    role = redeem_invite(p, body.code)
    audit(p, "role.redeem_invite", p.uid, {"role": role})
    return {"role": role}


# ============================== public ====================================
FISHER_STRINGS = {
    "speak": "Speak", "type_instead": "Type instead", "fish_zone": "Fish zone", "advice": "Advice",
    "waves": "Waves", "gusts": "Gusts", "wind": "Wind", "swell": "Swell", "current": "Current", "tide": "Tide",
    "sea_temp": "Sea temp", "visibility": "Visibility", "limit": "limit", "readings": "Sea now",
    "go": "Good to go", "caution": "Be careful", "no_go": "Stay ashore", "unknown": "No data",
    "ask": "Ask Varuna", "listening": "Listening...", "sos": "SOS", "sos_hold": "Hold to send SOS",
    "sos_sent": "Help request sent. Stay calm. Keep your phone on.", "i_am_safe": "I am safe, cancel",
    "start_trip": "Start trip", "i_am_back": "I am back safely", "trip_active": "Trip in progress",
    "return_by": "Return by", "hours": "hours", "home": "Home", "map": "Map", "trip": "Trip",
    "alerts": "Alerts", "evidence": "Why?", "updated": "Updated", "offline": "Offline. Showing last saved advice.",
    "boundary_near": "Near the sea boundary. Check your position.", "type_or_speak": "Type or speak your question",
    "send": "Send", "sign_in": "Sign in with Google", "language": "Language",
    "share_position": "Share my position with the Coast Guard during this trip",
    "ai_note": "Advice is explained by AI. The Go / Caution / No-go signal comes from live data thresholds.",
}


@public_router.get("/bulletins")
def public_bulletins(lang: str = "en", limit: int = 20):
    rows = get_store().list("bulletins", order_by="created_at", limit=limit)
    out = []
    for b in rows:
        tr = (b.get("translations") or {}).get(lang)
        out.append({"id": b["id"], "created_at": b["created_at"], "region": b.get("region", ""),
                    "org": b.get("org", ""), "title": (tr or {}).get("title") or b["title"],
                    "body": (tr or {}).get("body") or b["body"],
                    "language": lang if tr else "en", "ai_translated": bool(tr)})
    return {"bulletins": out}


@public_router.get("/boundaries")
def public_boundaries():
    path = os.path.join(os.path.dirname(__file__), "data", "marine_boundaries.geojson")
    with open(path, encoding="utf-8") as f:
        return json.load(f)


@public_router.get("/i18n/{lang}", dependencies=[Depends(rate_limit("i18n", 10, 60))])
def public_i18n(lang: str):
    if lang not in ai.LANGS:
        raise HTTPException(404, "Unsupported language.")
    if lang == "en":
        return {"lang": "en", "strings": FISHER_STRINGS, "ai_translated": False}
    ver = hashlib.md5(json.dumps(FISHER_STRINGS, sort_keys=True).encode()).hexdigest()[:10]
    cached = get_store().get("i18n", lang)
    if cached and cached.get("version") == ver:
        return {"lang": lang, "strings": cached["strings"], "ai_translated": True}
    tr = ai.translate_texts(FISHER_STRINGS, [lang]).get(lang)
    if not tr:
        return {"lang": "en", "strings": FISHER_STRINGS, "ai_translated": False, "fallback": True}
    merged = {**FISHER_STRINGS, **tr}
    get_store().put("i18n", lang, {"strings": merged, "version": ver})
    return {"lang": lang, "strings": merged, "ai_translated": True}


# ============================== fisher ====================================
class AskBody(BaseModel):
    query: str = Field(min_length=1, max_length=600)
    lat: float
    lon: float
    language: str = "en"
    vessel_class: str = "small_fishing_boat"


def _sse(event: str, data: dict) -> str:
    return f"event: {event}\ndata: {json.dumps(data, ensure_ascii=False)}\n\n"


@fisher_router.post("/ask/stream", dependencies=[_ai_limit])
async def ask_stream(body: AskBody, p: Principal = Depends(current_user)):
    """Verdict FIRST (deterministic, fast), then Gemini's grounded narrative."""
    _valid_pos(body.lat, body.lon)

    async def gen():
        verdict = await asyncio.to_thread(ai.compute_verdict, body.lat, body.lon, body.vessel_class)
        yield _sse("verdict", verdict)
        tools_seen: asyncio.Queue = asyncio.Queue()
        loop = asyncio.get_running_loop()
        task = asyncio.create_task(asyncio.to_thread(
            ai.ask_grounded, body.query, body.lat, body.lon, body.language, verdict, body.vessel_class,
            lambda n, a: loop.call_soon_threadsafe(tools_seen.put_nowait, n)))
        while not task.done() or not tools_seen.empty():
            try:
                yield _sse("tool", {"name": await asyncio.wait_for(tools_seen.get(), 0.5)})
            except asyncio.TimeoutError:
                continue
        res = task.result()
        yield _sse("narrative", res)
        yield _sse("done", {})

    return StreamingResponse(gen(), media_type="text/event-stream",
                             headers={"Cache-Control": "no-cache", "X-Accel-Buffering": "no"})


@fisher_router.get("/pfz-nearest", dependencies=[Depends(rate_limit("pfz", 10, 60))])
async def pfz_nearest(lat: float, lon: float, p: Principal = Depends(current_user)):
    """Distance + bearing to the nearest INCOIS potential fishing zone (for the compass)."""
    _valid_pos(lat, lon)
    try:
        r = await asyncio.to_thread(ai._tool_dispatch_factory(lat, lon, "small_fishing_boat"), "find_fishing_zone", {})
    except Exception:
        r = {"status": "unavailable"}
    return r


@fisher_router.post("/transcribe", dependencies=[_ai_limit])
async def transcribe(audio: UploadFile = File(...), p: Principal = Depends(current_user)):
    up = await _read_upload(audio)
    if not up:
        raise HTTPException(422, "No audio.")
    try:
        text = await asyncio.to_thread(llm_client.transcribe_audio, up[0], audio.filename or "speech.webm", up[1])
    except llm_client.LLMUnavailableError as exc:
        raise HTTPException(503, f"Speech recognition unavailable: {str(exc)[:120]}")
    return {"text": text}


@fisher_router.post("/catch-check", dependencies=[_ai_limit])
async def catch_check(photo: UploadFile = File(...), p: Principal = Depends(current_user)):
    up = await _read_upload(photo)
    if not up:
        raise HTTPException(422, "No photo.")
    try:
        return await asyncio.to_thread(ai.identify_catch, up)
    except llm_client.LLMUnavailableError as exc:
        raise HTTPException(503, f"Unavailable: {str(exc)[:120]}")


@fisher_router.post("/document-scan", dependencies=[_ai_limit])
async def document_scan(photo: UploadFile = File(...), p: Principal = Depends(current_user)):
    """Photo of a boat registration / permit -> suggested vessel profile fields (user confirms)."""
    up = await _read_upload(photo)
    if not up:
        raise HTTPException(422, "No photo.")
    schema = {"type": "object", "properties": {k: {"type": "string"} for k in
              ("vessel_name", "registration_number", "owner_name", "port", "vessel_type")}}
    try:
        out = await asyncio.to_thread(
            llm_client.generate_json_multimodal,
            "Extract the fields from this boat registration or fishing permit. Leave a field empty if not clearly visible.",
            schema=schema, parts=[up])
    except llm_client.LLMUnavailableError as exc:
        raise HTTPException(503, f"Unavailable: {str(exc)[:120]}")
    return {"fields": out, "note": "Check these before saving."}


# ---- SOS -------------------------------------------------------------------
SOS_TYPES = {"medical", "sinking_or_capsize", "engine_failure", "fire", "collision", "lost_or_adrift", "other"}


def _run_triage(sos_id: str, note: str, declared: str, photo, audio) -> None:
    store = get_store()
    tri = ai.triage_sos(note=note, declared_type=declared, photo=photo, audio=audio)
    sev = ai.effective_severity(tri.get("severity"), declared)
    store.update("sos_events", sos_id, {"triage": tri, "severity": sev, "triaged_at": _now()})


@fisher_router.post("/sos", dependencies=[Depends(rate_limit("sos", 10, 300))])
async def create_sos(
    background: BackgroundTasks,
    lat: float = Form(...), lon: float = Form(...),
    sos_type: str = Form("other"), note: str = Form("", max_length=1000),
    vessel_name: str = Form("", max_length=80), people_on_board: Optional[int] = Form(None),
    language: str = Form("en"), accuracy_m: Optional[float] = Form(None),
    photo: UploadFile | None = File(None), audio: UploadFile | None = File(None),
    p: Principal = Depends(current_user),
):
    """Works with partial data: position alone is enough. The SOS is saved BEFORE any AI runs."""
    _valid_pos(lat, lon)
    declared = sos_type if sos_type in SOS_TYPES else "other"
    ph, au = await _read_upload(photo), await _read_upload(audio)
    sid = uuid.uuid4().hex[:12]
    store = get_store()
    doc = {"id": sid, "uid": p.uid, "reporter": p.name or p.uid, "created_at": _now(),
           "status": "open", "severity": ai.effective_severity(None, declared), "sos_type": declared,
           "lat": lat, "lon": lon, "accuracy_m": accuracy_m, "note": note, "vessel_name": vessel_name,
           "people_on_board": people_on_board, "language": language, "has_photo": False,
           "has_audio": bool(au), "triage": {"status": "pending"}, "history": []}
    if ph and len(ph[0]) <= MEDIA_STORE_LIMIT:
        store.put("sos_media", sid, {"id": sid, "mime": ph[1], "b64": base64.b64encode(ph[0]).decode()})
        doc["has_photo"] = True
    store.put("sos_events", sid, doc)
    background.add_task(_run_triage, sid, note, declared, ph, au)
    return {"id": sid, "status": "open", "message": "Help request received."}


@fisher_router.post("/sos/{sid}/details", dependencies=[Depends(rate_limit("sos", 10, 300))])
async def sos_details(
    sid: str, background: BackgroundTasks,
    sos_type: str = Form("other"), note: str = Form("", max_length=1000),
    people_on_board: Optional[int] = Form(None),
    photo: UploadFile | None = File(None), audio: UploadFile | None = File(None),
    p: Principal = Depends(current_user),
):
    """Add details AFTER the instant position-only SOS was sent (photo, voice note, type, people)."""
    r = get_store().get("sos_events", sid)
    if not r or r["uid"] != p.uid:
        raise HTTPException(404, "Not found.")
    declared = sos_type if sos_type in SOS_TYPES else r["sos_type"]
    ph, au = await _read_upload(photo), await _read_upload(audio)
    upd = {"sos_type": declared, "note": note or r.get("note", ""),
           "people_on_board": people_on_board if people_on_board is not None else r.get("people_on_board"),
           "has_audio": r.get("has_audio") or bool(au), "triage": {"status": "pending"},
           "severity": ai.effective_severity(None, declared)}
    if ph and len(ph[0]) <= MEDIA_STORE_LIMIT:
        get_store().put("sos_media", sid, {"id": sid, "mime": ph[1], "b64": base64.b64encode(ph[0]).decode()})
        upd["has_photo"] = True
    r["history"].append({"ts": _now(), "by": "reporter", "action": "details_added"})
    upd["history"] = r["history"]
    get_store().update("sos_events", sid, upd)
    background.add_task(_run_triage, sid, upd["note"], declared, ph, au)
    return {"id": sid, "status": r["status"]}


@fisher_router.get("/sos/mine")
def my_sos(p: Principal = Depends(current_user)):
    rows = get_store().list("sos_events", where=lambda r: r["uid"] == p.uid, order_by="created_at", limit=10)
    return {"sos": [{k: r[k] for k in ("id", "status", "created_at", "severity")} for r in rows]}


@fisher_router.post("/sos/{sid}/cancel")
def cancel_sos(sid: str, p: Principal = Depends(current_user)):
    r = get_store().get("sos_events", sid)
    if not r or r["uid"] != p.uid:
        raise HTTPException(404, "Not found.")
    if r["status"] in ("resolved", "cancelled"):
        return {"status": r["status"]}
    r["history"].append({"ts": _now(), "by": "reporter", "action": "cancelled"})
    get_store().update("sos_events", sid, {"status": "cancelled", "history": r["history"]})
    return {"status": "cancelled"}


# ---- Trips / safe-return ---------------------------------------------------
class TripBody(BaseModel):
    vessel_name: str = Field("", max_length=80)
    crew: int = Field(1, ge=1, le=200)
    hours: float = Field(..., gt=0.25, le=24 * 7)
    lat: float
    lon: float
    share_position: bool = False
    note: str = Field("", max_length=300)


def _trip_view(t: dict) -> dict:
    over = t["status"] == "active" and _now() > t["expected_return"] + OVERDUE_GRACE_S
    return {**t, "overdue": over, "overdue_minutes": int((_now() - t["expected_return"]) / 60) if over else 0}


@fisher_router.post("/trips")
def start_trip(b: TripBody, p: Principal = Depends(current_user)):
    _valid_pos(b.lat, b.lon)
    store = get_store()
    active = store.list("trips", where=lambda r: r["uid"] == p.uid and r["status"] == "active")
    for a in active:  # one active trip per person; starting a new one closes the old
        store.update("trips", a["id"], {"status": "replaced"})
    tid = uuid.uuid4().hex[:12]
    t = {"id": tid, "uid": p.uid, "who": p.name or p.uid, "vessel_name": b.vessel_name, "crew": b.crew,
         "started_at": _now(), "expected_return": _now() + b.hours * 3600, "status": "active",
         "departure": {"lat": b.lat, "lon": b.lon}, "share_position": b.share_position, "note": b.note}
    store.put("trips", tid, t)
    if b.share_position:
        store.put("positions", p.uid, {"uid": p.uid, "who": t["who"], "vessel_name": b.vessel_name, "trip_id": tid,
                                       "lat": b.lat, "lon": b.lon, "ts": _now()})
    return _trip_view(t)


@fisher_router.get("/trips/active")
def active_trip(p: Principal = Depends(current_user)):
    rows = get_store().list("trips", where=lambda r: r["uid"] == p.uid and r["status"] == "active", limit=1)
    return {"trip": _trip_view(rows[0]) if rows else None}


def _own_trip(tid: str, p: Principal) -> dict:
    t = get_store().get("trips", tid)
    if not t or t["uid"] != p.uid:
        raise HTTPException(404, "Trip not found.")
    return t


@fisher_router.post("/trips/{tid}/return")
def trip_return(tid: str, p: Principal = Depends(current_user)):
    _own_trip(tid, p)
    get_store().update("trips", tid, {"status": "returned", "returned_at": _now()})
    get_store().delete("positions", p.uid)
    return {"status": "returned"}


class ExtendBody(BaseModel):
    hours: float = Field(..., gt=0, le=24)


@fisher_router.post("/trips/{tid}/extend")
def trip_extend(tid: str, b: ExtendBody, p: Principal = Depends(current_user)):
    t = _own_trip(tid, p)
    t = get_store().update("trips", tid, {"expected_return": max(t["expected_return"], _now()) + b.hours * 3600})
    return _trip_view(t)


class PositionBody(BaseModel):
    lat: float
    lon: float


@fisher_router.post("/position")
def post_position(b: PositionBody, p: Principal = Depends(current_user)):
    """Latest position only, and only while an active trip has position sharing switched on."""
    _valid_pos(b.lat, b.lon)
    rows = get_store().list("trips", where=lambda r: r["uid"] == p.uid and r["status"] == "active"
                            and r.get("share_position"), limit=1)
    if not rows:
        return {"stored": False}
    t = rows[0]
    get_store().put("positions", p.uid, {"uid": p.uid, "who": t["who"], "vessel_name": t["vessel_name"],
                                         "trip_id": t["id"], "lat": b.lat, "lon": b.lon, "ts": _now()})
    return {"stored": True}


# ============================== command ===================================
def _breach_for(pos: dict) -> dict | None:
    from sar.boundary import distance_to_boundary
    km, seg, zt = distance_to_boundary(pos["lat"], pos["lon"])
    limit = 0.0 if zt in ("MPA", "ECO") else float(os.getenv("VARUNA_BOUNDARY_ALERT_KM", "10"))
    if km <= limit:
        return {"uid": pos["uid"], "who": pos["who"], "vessel_name": pos.get("vessel_name", ""),
                "lat": pos["lat"], "lon": pos["lon"], "distance_km": km, "zone": seg, "zone_type": zt,
                "ts": pos["ts"], "wording": "Requires verification. Position is approximate; geometry is simplified."}
    return None


def _overdue_trips() -> list[dict]:
    rows = get_store().list("trips", where=lambda r: r["status"] == "active", order_by="expected_return", desc=False)
    return [_trip_view(t) for t in rows if _trip_view(t)["overdue"]]


def _positions() -> list[dict]:
    return get_store().list("positions", where=lambda r: _now() - r["ts"] < POSITION_STALE_S)


_SEV_ORDER = {"critical": 0, "high": 1, "medium": 2, "low": 3}


@command_router.get("/overview")
def overview(p: Principal = Depends(require_authority)):
    sos = get_store().list("sos_events", where=lambda r: r["status"] in ("open", "acknowledged", "assigned"))
    breaches = [b for b in (_breach_for(x) for x in _positions()) if b]
    return {"open_sos": len(sos), "overdue": len(_overdue_trips()), "vessels_sharing": len(_positions()),
            "breaches": len(breaches), "ai_available": llm_client.is_available(), "now": _now()}


@command_router.get("/sos")
def sos_inbox(status: str = "active", p: Principal = Depends(require_authority)):
    act = ("open", "acknowledged", "assigned")
    rows = get_store().list("sos_events", where=(lambda r: r["status"] in act) if status == "active" else None, limit=200)
    rows.sort(key=lambda r: (_SEV_ORDER.get(r.get("severity"), 1), -r["created_at"]))
    return {"sos": rows}


@command_router.get("/sos/{sid}/photo")
def sos_photo(sid: str, p: Principal = Depends(require_authority)):
    m = get_store().get("sos_media", sid)
    if not m:
        raise HTTPException(404, "No photo.")
    return Response(base64.b64decode(m["b64"]), media_type=m["mime"])


class SosAction(BaseModel):
    action: str = Field(pattern="^(acknowledge|assign|resolve)$")
    assignee: str = Field("", max_length=80)
    note: str = Field("", max_length=500)


@command_router.post("/sos/{sid}/action")
def sos_action(sid: str, b: SosAction, p: Principal = Depends(require_authority)):
    r = get_store().get("sos_events", sid)
    if not r:
        raise HTTPException(404, "Not found.")
    status = {"acknowledge": "acknowledged", "assign": "assigned", "resolve": "resolved"}[b.action]
    r["history"].append({"ts": _now(), "by": p.name or p.uid, "action": b.action, "assignee": b.assignee, "note": b.note})
    upd = {"status": status, "history": r["history"]}
    if b.assignee:
        upd["assignee"] = b.assignee
    get_store().update("sos_events", sid, upd)
    audit(p, f"sos.{b.action}", sid, {"assignee": b.assignee, "note": b.note})
    return {"id": sid, "status": status}


@command_router.get("/trips/overdue")
def overdue(p: Principal = Depends(require_authority)):
    return {"trips": _overdue_trips()}


@command_router.get("/vessels")
def vessels(p: Principal = Depends(require_authority)):
    pos = _positions()
    return {"vessels": pos, "breaches": [b for b in (_breach_for(x) for x in pos) if b]}


class BulletinBody(BaseModel):
    title: str = Field(min_length=1, max_length=120)
    body: str = Field(min_length=1, max_length=1200)
    region: str = Field("", max_length=80)
    languages: list[str] = Field(default_factory=lambda: list(ai.COASTAL_LANGS))


def _translate_bulletin(bid: str, title: str, body: str, langs: list[str]) -> None:
    tr = ai.translate_texts({"title": title, "body": body}, langs)
    get_store().update("bulletins", bid, {"translations": tr, "translation_status": "done" if tr else "unavailable"})


@command_router.post("/bulletins")
def post_bulletin(b: BulletinBody, bg: BackgroundTasks, p: Principal = Depends(require_authority)):
    bid = uuid.uuid4().hex[:12]
    get_store().put("bulletins", bid, {"id": bid, "created_at": _now(), "title": b.title, "body": b.body,
                                       "region": b.region, "org": p.org or p.name, "by": p.uid,
                                       "translations": {}, "translation_status": "pending"})
    bg.add_task(_translate_bulletin, bid, b.title, b.body, [x for x in b.languages if x in ai.LANGS])
    audit(p, "bulletin.create", bid, {"title": b.title, "region": b.region})
    return {"id": bid, "translation_status": "pending"}


@command_router.post("/brief", dependencies=[_ai_limit])
async def brief(hours: int = Query(12, ge=1, le=48), lang: str = "en", p: Principal = Depends(require_authority)):
    since = _now() - hours * 3600
    ev: list[dict] = []
    for s in get_store().list("sos_events", where=lambda r: r["created_at"] >= since):
        ev.append({"kind": "sos", "status": s["status"], "severity": s.get("severity"), "type": s["sos_type"],
                   "summary": (s.get("triage") or {}).get("summary_english") or s.get("note", ""),
                   "lat": s["lat"], "lon": s["lon"], "ts": s["created_at"], "actions": s["history"]})
    for t in _overdue_trips():
        ev.append({"kind": "overdue_trip", "vessel": t["vessel_name"], "crew": t["crew"],
                   "overdue_minutes": t["overdue_minutes"], "departure": t["departure"]})
    for bch in (x for x in (_breach_for(v) for v in _positions()) if x):
        ev.append({"kind": "boundary_item_requires_verification", **bch})
    for bl in get_store().list("bulletins", where=lambda r: r["created_at"] >= since):
        ev.append({"kind": "advisory_issued", "title": bl["title"], "region": bl["region"]})
    audit(p, "brief.generate", "", {"hours": hours})
    return await asyncio.to_thread(ai.shift_brief, ev, lang)


@command_router.get("/audit")
def audit_log(limit: int = 100, p: Principal = Depends(require_authority)):
    return {"audit": get_store().list("audit", order_by="ts", limit=min(limit, 500))}


ALL_ROUTERS = (auth_router, public_router, fisher_router, command_router)
