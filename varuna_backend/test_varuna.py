"""Tests for Varuna roles, SOS, trips, command console and the Gemini client wrapper (mocked)."""
import os
import time

os.environ["VARUNA_ALLOW_DEV_AUTH"] = "1"
os.environ["VARUNA_AUTHORITY_INVITE_CODES"] = "test-code"
os.environ["VARUNA_ADMIN_UIDS"] = "boss"

import pytest
from fastapi.testclient import TestClient

import auth
import llm_client
import varuna_ai as ai
from main import app
from varuna_store import get_store, reset_store_for_tests

client = TestClient(app)


@pytest.fixture(autouse=True)
def _fresh(monkeypatch):
    reset_store_for_tests()
    auth._hits.clear()
    monkeypatch.setattr(llm_client, "GEMINI_API_KEY", "")  # force deterministic paths


def H(uid):
    return {"Authorization": f"Bearer dev:{uid}"}


def make_authority(uid="officer"):
    assert client.post("/auth/redeem-invite", json={"code": "test-code"}, headers=H(uid)).status_code == 200


# ---- B1/B2: server-enforced roles ------------------------------------------
@pytest.mark.parametrize("method,path", [
    ("get", "/users"), ("post", "/sar/scan"), ("post", "/sar/clear"), ("post", "/fleet/clear"),
    ("get", "/command/overview"), ("get", "/command/sos"), ("get", "/debug/telemetry"),
])
def test_authority_routes_closed_to_guests_and_fishers(method, path):
    kw = {"json": {}} if method == "post" else {}
    assert getattr(client, method)(path, **kw).status_code == 401
    assert getattr(client, method)(path, headers=H("fisher1"), **kw).status_code == 403


def test_role_cannot_be_self_selected():
    h = {**H("sneaky"), "X-Role": "authority"}
    assert client.get("/auth/me", headers=h).json()["role"] == "fisher"
    assert client.post("/auth/redeem-invite", json={"code": "wrong"}, headers=H("sneaky")).status_code == 403
    assert client.get("/command/overview", headers=H("sneaky")).status_code == 403


def test_invite_grants_authority():
    make_authority()
    assert client.get("/auth/me", headers=H("officer")).json()["role"] == "authority"
    assert client.get("/command/overview", headers=H("officer")).status_code == 200


def test_bad_token_rejected_when_dev_auth_off(monkeypatch):
    monkeypatch.delenv("VARUNA_ALLOW_DEV_AUTH")
    assert client.get("/fisher/trips/active", headers=H("x")).status_code in (401, 503)


def test_users_list_masks_phone():
    make_authority()
    import asyncio
    from agents.proactive_monitor import register_user, unregister_user
    asyncio.run(register_user("u-phone", 17.0, 73.0, phone="9876543210"))
    users = client.get("/users", headers=H("officer")).json()["users"]
    asyncio.run(unregister_user("u-phone"))
    assert users and all("9876543210" not in str(u) for u in users)


# ---- SOS loop ---------------------------------------------------------------
def test_sos_saved_without_ai_and_visible_to_command():
    r = client.post("/fisher/sos", data={"lat": 16.99, "lon": 73.3, "sos_type": "sinking_or_capsize",
                                         "note": "boat taking water"}, headers=H("ganesh"))
    assert r.status_code == 200
    sid = r.json()["id"]
    make_authority()
    sos = client.get("/command/sos", headers=H("officer")).json()["sos"]
    assert sos[0]["id"] == sid and sos[0]["severity"] == "critical"
    assert client.post(f"/command/sos/{sid}/action", json={"action": "acknowledge"}, headers=H("officer")).status_code == 200
    assert client.get("/command/audit", headers=H("officer")).json()["audit"][0]["action"] == "sos.acknowledge"


def test_sos_requires_signin_and_valid_position():
    assert client.post("/fisher/sos", data={"lat": 1, "lon": 1}).status_code == 401
    assert client.post("/fisher/sos", data={"lat": 99, "lon": 1}, headers=H("g")).status_code == 422


def test_gemini_cannot_downgrade_declared_severity():
    assert ai.effective_severity("low", "sinking_or_capsize") == "critical"
    assert ai.effective_severity("critical", "engine_failure") == "critical"
    assert ai.effective_severity(None, None) == "high"  # unknown SOS is never ranked low


def test_only_owner_can_cancel_sos():
    sid = client.post("/fisher/sos", data={"lat": 16.9, "lon": 73.3}, headers=H("a")).json()["id"]
    assert client.post(f"/fisher/sos/{sid}/cancel", headers=H("b")).status_code == 404
    assert client.post(f"/fisher/sos/{sid}/cancel", headers=H("a")).json()["status"] == "cancelled"


# ---- Safe-return timer -----------------------------------------------------
def test_overdue_trip_reaches_command():
    t = client.post("/fisher/trips", json={"vessel_name": "Sagar", "crew": 3, "hours": 0.5, "lat": 17, "lon": 73},
                    headers=H("ganesh")).json()
    assert not t["overdue"]
    get_store().update("trips", t["id"], {"expected_return": time.time() - 600})
    make_authority()
    od = client.get("/command/trips/overdue", headers=H("officer")).json()["trips"]
    assert od and od[0]["overdue_minutes"] >= 9
    client.post(f"/fisher/trips/{t['id']}/return", headers=H("ganesh"))
    assert client.get("/command/trips/overdue", headers=H("officer")).json()["trips"] == []


def test_position_only_stored_when_sharing():
    client.post("/fisher/trips", json={"hours": 2, "lat": 17, "lon": 73, "share_position": False}, headers=H("a"))
    assert client.post("/fisher/position", json={"lat": 17.1, "lon": 73}, headers=H("a")).json()["stored"] is False
    client.post("/fisher/trips", json={"hours": 2, "lat": 17, "lon": 73, "share_position": True}, headers=H("a"))
    assert client.post("/fisher/position", json={"lat": 17.1, "lon": 73}, headers=H("a")).json()["stored"] is True


def test_boundary_breach_wording_is_not_accusatory():
    client.post("/fisher/trips", json={"hours": 2, "lat": 9.5, "lon": 79.8, "share_position": True}, headers=H("a"))
    make_authority()
    b = client.get("/command/vessels", headers=H("officer")).json()["breaches"]
    assert b and "verification" in b[0]["wording"].lower()


# ---- Bulletins / public ----------------------------------------------------
def test_bulletin_flow_without_ai_stays_english():
    make_authority()
    client.post("/command/bulletins", json={"title": "Squall", "body": "Stay ashore", "region": "Konkan"}, headers=H("officer"))
    b = client.get("/public/bulletins?lang=mr").json()["bulletins"]
    assert b[0]["title"] == "Squall" and b[0]["ai_translated"] is False


def test_i18n_rejects_unknown_language():
    assert client.get("/public/i18n/xx").status_code == 404
    assert client.get("/public/i18n/en").json()["strings"]["sos"] == "SOS"


# ---- Verdict + agent -------------------------------------------------------
def test_unknown_when_ocean_data_missing(monkeypatch):
    from agents.ocean_state_agent import OceanStateAgent
    monkeypatch.setattr(OceanStateAgent, "run", lambda self, loc, tw: (_ for _ in ()).throw(RuntimeError("down")))
    v = ai.compute_verdict(17.0, 73.0)
    assert v["verdict"] == "UNKNOWN" and "not" in v["reasons"][0].lower()


def test_ask_falls_back_to_template_without_key():
    v = {"verdict": "NO_GO", "headline": "High waves", "reasons": ["Waves: 4 m"]}
    r = ai.ask_grounded("is it safe?", 17, 73, "mr", v, "small_fishing_boat")
    assert r["generated_by"] == "template" and "Do not go out" in r["text"]


def test_tool_dispatch_boundary():
    d = ai._tool_dispatch_factory(9.5, 79.8, "small_fishing_boat")("check_maritime_boundary", {})
    assert "distance_km" in d


# ---- Gemini client (mocked SDK) -------------------------------------------
class _Resp:
    def __init__(self, text): self.text, self.candidates = text, []


class _Models:
    def __init__(self, text): self.text, self.calls = text, []
    def generate_content(self, **kw):
        self.calls.append(kw); return _Resp(self.text)


class _Client:
    def __init__(self, text): self.models = _Models(text)


def test_complete_structured_parses_json(monkeypatch):
    c = _Client('```json\n{"intent": "pfz"}\n```')
    monkeypatch.setattr(llm_client, "GEMINI_API_KEY", "k")
    monkeypatch.setattr(llm_client, "_get_client", lambda timeout=None: c)
    out = llm_client.complete_structured("sys", "q", tool_name="route", tool_description="d",
                                         schema={"type": "object", "properties": {"intent": {"type": "string"}}})
    assert out == {"intent": "pfz"}
    assert c.models.calls[0]["model"] == llm_client.LLM_MODEL


def test_complete_requires_key():
    with pytest.raises(llm_client.LLMUnavailableError):
        llm_client.complete("s", "u")


def test_retry_then_unavailable(monkeypatch):
    class Boom:
        class models:
            @staticmethod
            def generate_content(**kw): raise RuntimeError("503")
    monkeypatch.setattr(llm_client, "GEMINI_API_KEY", "k")
    monkeypatch.setattr(llm_client, "_get_client", lambda timeout=None: Boom)
    monkeypatch.setattr(llm_client.time, "sleep", lambda s: None)
    with pytest.raises(llm_client.LLMUnavailableError):
        llm_client.complete("s", "u")


def test_sos_details_after_instant_send():
    sid = client.post("/fisher/sos", data={"lat": 17, "lon": 73.2}, headers=H("a")).json()["id"]
    r = client.post(f"/fisher/sos/{sid}/details", data={"sos_type": "fire", "note": "smoke from engine"},
                    files={"photo": ("p.jpg", b"\xff\xd8fake", "image/jpeg")}, headers=H("a"))
    assert r.status_code == 200
    make_authority()
    s = client.get("/command/sos", headers=H("officer")).json()["sos"][0]
    assert s["sos_type"] == "fire" and s["severity"] == "critical" and s["has_photo"]
    assert client.get(f"/command/sos/{sid}/photo", headers=H("officer")).status_code == 200
    assert client.post(f"/fisher/sos/{sid}/details", data={"note": "x"}, headers=H("b")).status_code == 404


def test_ask_stream_sends_verdict_before_narrative(monkeypatch):
    monkeypatch.setattr(ai, "compute_verdict", lambda lat, lon, vc="x": {
        "verdict": "CAUTION", "headline": "Gusty", "reasons": ["Gusts: 40 km/h"], "data": {}, "generated_at": 1})
    r = client.post("/fisher/ask/stream", json={"query": "safe?", "lat": 17, "lon": 73, "language": "mr"}, headers=H("g"))
    assert r.status_code == 200
    body = r.text
    assert body.index("event: verdict") < body.index("event: narrative") < body.index("event: done")
    assert "Be careful" in body  # deterministic fallback narrative (no Gemini key in tests)


def test_ask_requires_signin():
    assert client.post("/fisher/ask/stream", json={"query": "x", "lat": 1, "lon": 1}).status_code == 401


def test_verdict_carries_real_limits(monkeypatch):
    from agents.ocean_state_agent import OceanStateAgent
    from agents.hazard_agent import HazardAgent
    from models import SafetyStatus, RiskAssessment
    monkeypatch.setattr(OceanStateAgent, "run", lambda self, loc, tw: (object(), None))
    monkeypatch.setattr(HazardAgent, "run", lambda self, o, vc: (RiskAssessment(status=SafetyStatus.CAUTION, headline="h"), None))
    v = ai.compute_verdict(17, 73, "mechanized_trawler")
    assert v["verdict"] == "CAUTION"
    assert v["limits"]["wave_height_m"] == {"caution": 2.25, "unsafe": 3.5}


def test_pfz_nearest_requires_signin_and_degrades(monkeypatch):
    assert client.get("/fisher/pfz-nearest?lat=17&lon=73").status_code == 401
    monkeypatch.setattr(ai, "_tool_dispatch_factory", lambda *a: (lambda n, args: (_ for _ in ()).throw(RuntimeError("x"))))
    assert client.get("/fisher/pfz-nearest?lat=17&lon=73", headers=H("a")).json()["status"] == "unavailable"
