"""
Varuna AI layer: Gemini reasons, translates and triages -- it never decides safety.

  compute_verdict()    deterministic Go/Caution/No-go from the existing Hazard agent over live data
  ask_grounded()       Gemini function-calling agent; answers are grounded in tool output
  triage_sos()         photo / voice note / text -> structured incident (advisory)
  identify_catch()     photo -> candidate species; rules come ONLY from data/catch_rules.json
  translate_texts()    bulletins / UI strings into coastal languages
  shift_brief()        long-context handover brief for the Command console

Every function degrades to a deterministic result when Gemini is unavailable.
"""
from __future__ import annotations

import json
import logging
import os
import time
from typing import Any, Callable

import llm_client
from models import Location

logger = logging.getLogger("varuna.ai")

LANGS = {
    "en": "English", "hi": "Hindi", "mr": "Marathi", "gu": "Gujarati", "ml": "Malayalam",
    "ta": "Tamil", "te": "Telugu", "kn": "Kannada", "bn": "Bengali", "or": "Odia",
}
COASTAL_LANGS = ["mr", "hi", "gu", "ml", "ta", "te", "kn", "bn"]

_VERDICT_MAP = {"SAFE": "GO", "CAUTION": "CAUTION", "UNSAFE": "NO_GO"}
_OCEAN_FIELDS = ("sst_celsius", "wave_height_m", "primary_swell_height_m", "wind_speed_kmh",
                 "wind_gust_kmh", "wind_direction", "surface_current_mps", "tide_level_m", "visibility_km")


# --------------------------------------------------------------------------
# Deterministic safety verdict (NOT Gemini)
# --------------------------------------------------------------------------
def _ocean_dict(ocean) -> dict:
    if ocean is None:
        return {}
    fs = getattr(ocean, "field_sources", {}) or {}
    out: dict[str, Any] = {}
    for f in _OCEAN_FIELDS:
        v = getattr(ocean, f, None)
        if v is None or str(fs.get(f, "")) == "unavailable":
            continue
        out[f] = {"value": v, "source": str(fs.get(f, "live"))}
    return out


def compute_verdict(lat: float, lon: float, vessel_class: str = "small_fishing_boat") -> dict:
    """Go / Caution / No-go over live INCOIS + IMD data. UNKNOWN when data is missing:
    unavailable is never reported as clear."""
    from agents.hazard_agent import HazardAgent
    from agents.ocean_state_agent import OceanStateAgent

    loc = Location(name=f"{lat:.3f}, {lon:.3f}", lat=lat, lon=lon)
    base = {"generated_at": time.time(), "lat": lat, "lon": lon, "vessel_class": vessel_class}
    try:
        ocean, _ = OceanStateAgent().run(loc, "today")
    except Exception as exc:
        logger.warning("verdict: ocean fetch failed: %s", exc)
        ocean = None
    if ocean is None:
        return {**base, "verdict": "UNKNOWN", "headline": "Live sea data is not available right now.",
                "reasons": ["Do not treat this as safe. Check the official INCOIS/IMD bulletin or ask your harbour office."],
                "data": {}}
    try:
        risk, _ = HazardAgent().run(ocean, vessel_class)
    except Exception as exc:
        logger.warning("verdict: hazard failed: %s", exc)
        risk = None
    if risk is None:
        return {**base, "verdict": "UNKNOWN", "headline": "Could not assess hazards.",
                "reasons": ["Hazard assessment failed. Do not treat this as safe."], "data": _ocean_dict(ocean)}
    status = str(getattr(getattr(risk, "status", None), "value", getattr(risk, "status", "")) or "")
    reasons = []
    for fl in (getattr(risk, "flags", None) or []):
        label = getattr(fl, "label", "") or ""
        detail = getattr(fl, "detail", "") or ""
        if label:
            reasons.append(f"{label}: {detail}" if detail else label)
    from agents.hazard_agent import get_thresholds
    thr = get_thresholds(vessel_class)
    limits = {"wave_height_m": {"caution": thr["wave_height_caution_m"], "unsafe": thr["wave_height_unsafe_m"]},
              "wind_gust_kmh": {"caution": thr["wind_gust_caution_kmh"], "unsafe": thr["wind_gust_unsafe_kmh"]}}
    return {**base, "limits": limits, "verdict": _VERDICT_MAP.get(status, "UNKNOWN"),
            "headline": getattr(risk, "headline", "") or "", "reasons": reasons[:6],
            "cap_alerts": len(getattr(risk, "cap_polygons", None) or []),
            "data": _ocean_dict(ocean)}


def template_narrative(v: dict) -> str:
    """Language-neutral fallback used when Gemini is unavailable (English)."""
    head = {"GO": "Conditions look acceptable.", "CAUTION": "Be careful: some limits are close.",
            "NO_GO": "Do not go out: conditions are dangerous.",
            "UNKNOWN": "No reliable data. Do not assume it is safe."}[v["verdict"]]
    extra = " ".join(v.get("reasons", [])[:3])
    return f"{head} {v.get('headline', '')} {extra}".strip()


# --------------------------------------------------------------------------
# Gemini function-calling agent
# --------------------------------------------------------------------------
TOOLS: list[dict] = [
    {"name": "get_ocean_conditions",
     "description": "Live sea state (waves, swell, wind, gusts, current, tide, SST, visibility) with data source per field, from INCOIS/IMD. Defaults to the user's position.",
     "parameters": {"type": "object", "properties": {"lat": {"type": "number"}, "lon": {"type": "number"}}}},
    {"name": "get_safety_verdict",
     "description": "The deterministic Go/Caution/No-go verdict and the reasons behind it for a vessel class. This is the ONLY source of safety verdicts.",
     "parameters": {"type": "object", "properties": {
         "lat": {"type": "number"}, "lon": {"type": "number"},
         "vessel_class": {"type": "string", "enum": ["small_fishing_boat", "mechanized_trawler", "coastal_cargo"]}}}},
    {"name": "check_maritime_boundary",
     "description": "Distance in km from a point to the nearest simplified maritime boundary (IMBL) or protected zone. Approximate, not for navigation.",
     "parameters": {"type": "object", "properties": {"lat": {"type": "number"}, "lon": {"type": "number"}}}},
    {"name": "geocode_place",
     "description": "Resolve a place name (e.g. a harbour or town) to lat/lon.",
     "parameters": {"type": "object", "properties": {"name": {"type": "string"}}, "required": ["name"]}},
    {"name": "find_fishing_zone",
     "description": "Nearest INCOIS potential fishing zone (distance, bearing, SST) from a point.",
     "parameters": {"type": "object", "properties": {"lat": {"type": "number"}, "lon": {"type": "number"}}}},
]


def _tool_dispatch_factory(lat: float, lon: float, vessel_class: str) -> Callable[[str, dict], dict]:
    def dispatch(name: str, args: dict) -> dict:
        la = float(args.get("lat", lat)); lo = float(args.get("lon", lon))
        if name == "get_ocean_conditions":
            from agents.ocean_state_agent import OceanStateAgent
            ocean, _ = OceanStateAgent().run(Location("point", la, lo), "today")
            d = _ocean_dict(ocean)
            return {"status": "live" if d else "unavailable", "fields": d}
        if name == "get_safety_verdict":
            return compute_verdict(la, lo, args.get("vessel_class") or vessel_class)
        if name == "check_maritime_boundary":
            from sar.boundary import distance_to_boundary
            km, seg, zt = distance_to_boundary(la, lo)
            return {"distance_km": km, "nearest": seg, "zone_type": zt,
                    "note": "approximate, simplified geometry, verify with official charts"}
        if name == "geocode_place":
            from data_connectors.geocode import geocode
            r = geocode(str(args.get("name", "")))
            return {"lat": r[0], "lon": r[1], "name": r[2]} if r else {"status": "not_found"}
        if name == "find_fishing_zone":
            from agents.ocean_state_agent import OceanStateAgent
            from agents.pfz_agent import PFZAgent
            loc = Location("point", la, lo)
            ocean, _ = OceanStateAgent().run(loc, "today")
            res = PFZAgent().run(loc, ocean, "today")
            pfz = res[0] if isinstance(res, tuple) else res
            if pfz is None:
                return {"status": "unavailable"}
            return {"status": "live", **{k: getattr(pfz, k) for k in
                    ("distance_from_reference_km", "bearing_deg", "sst_at_zone_celsius") if getattr(pfz, k, None) is not None}}
        return {"error": f"unknown tool {name}"}
    return dispatch


SYSTEM = """You are Varuna, a sea-safety copilot for Indian fishers.
Rules you must follow:
1. Answer in {lang}. Short, plain words, at most 5 sentences. The reader may be on a boat with low literacy.
2. Every number or fact about the sea MUST come from a tool result. Never guess or invent figures.
3. The safety verdict is fixed and given to you: {verdict}. Never contradict it, soften it, or override it.
4. If data is unavailable, say so plainly. Unavailable does not mean safe.
5. Say which source a number came from only if it helps (INCOIS / IMD).
6. Boundary distances are approximate. Say 'may need verification', never accuse anyone of a crime.
The user is at lat {lat:.4f}, lon {lon:.4f}. Vessel class: {vc}."""


def ask_grounded(question: str, lat: float, lon: float, language: str, verdict: dict,
                 vessel_class: str, on_tool: Callable[[str, dict], None] | None = None) -> dict:
    lang = LANGS.get(language, "English")
    if not llm_client.is_available():
        return {"text": template_narrative(verdict), "generated_by": "template", "language": "en", "tools": []}
    sys_prompt = SYSTEM.format(lang=lang, verdict=verdict["verdict"], lat=lat, lon=lon, vc=vessel_class)
    try:
        text, log = llm_client.generate_with_tools(
            sys_prompt, question, declarations=TOOLS,
            dispatch=_tool_dispatch_factory(lat, lon, vessel_class), on_tool=on_tool,
            timeout=llm_client.LLM_TIMEOUT_S)
        return {"text": text, "generated_by": "gemini", "language": language,
                "tools": [{"name": t["name"], "args": t["args"]} for t in log]}
    except llm_client.LLMUnavailableError as exc:
        logger.warning("grounded ask failed: %s", exc)
        return {"text": template_narrative(verdict), "generated_by": "template", "language": "en", "tools": []}


# --------------------------------------------------------------------------
# SOS triage (advisory)
# --------------------------------------------------------------------------
TRIAGE_SCHEMA = {
    "type": "object",
    "properties": {
        "incident_type": {"type": "string", "enum": ["medical", "sinking_or_capsize", "engine_failure", "fire",
                                                     "collision", "lost_or_adrift", "weather_distress",
                                                     "detention_or_boundary", "other", "unclear"]},
        "severity": {"type": "string", "enum": ["critical", "high", "medium", "low"]},
        "people_on_board": {"type": ["integer", "null"]},
        "vessel_description": {"type": "string"},
        "visible_hazard": {"type": "string"},
        "language_detected": {"type": "string"},
        "transcript_original": {"type": "string"},
        "transcript_english": {"type": "string"},
        "summary_english": {"type": "string"},
        "confidence": {"type": "string", "enum": ["low", "medium", "high"]},
    },
    "required": ["incident_type", "severity", "summary_english", "confidence"],
}
_SEV = {"low": 1, "medium": 2, "high": 3, "critical": 4}
_DECLARED_MIN = {"sinking_or_capsize": "critical", "fire": "critical", "medical": "high",
                 "collision": "high", "engine_failure": "medium", "lost_or_adrift": "high"}


def effective_severity(triage_sev: str | None, declared_type: str | None) -> str:
    """Gemini can raise severity but never lower what the fisher declared."""
    floor = _DECLARED_MIN.get(declared_type or "", "high")  # unknown SOS => treat as high
    s = triage_sev if triage_sev in _SEV else floor
    return s if _SEV[s] >= _SEV[floor] else floor


def triage_sos(*, note: str, declared_type: str, photo: tuple[bytes, str] | None,
               audio: tuple[bytes, str] | None) -> dict:
    if not llm_client.is_available() or not (note or photo or audio):
        return {"status": "untriaged", "reason": "no AI or no details"}
    parts = [p for p in (photo, audio) if p]
    try:
        out = llm_client.generate_json_multimodal(
            "Triage this sea emergency for a Coast Guard duty officer. Use only what is in the photo, "
            "audio and text. If something is not visible or stated, write 'not stated'. Do not invent "
            "people counts. Transcribe any audio in its original language, then translate to English.",
            schema=TRIAGE_SCHEMA, parts=parts,
            text=f"Fisher-declared type: {declared_type or 'not given'}\nFisher note: {note or 'none'}",
            system_prompt="You assist emergency triage. Your output is advisory; a human officer decides.")
        out["status"] = "triaged"
        return out
    except llm_client.LLMUnavailableError as exc:
        return {"status": "untriaged", "reason": str(exc)[:160]}


# --------------------------------------------------------------------------
# Catch photo (guidance only; rules from a curated table)
# --------------------------------------------------------------------------
_RULES_PATH = os.path.join(os.path.dirname(__file__), "data", "catch_rules.json")


def _rules() -> dict:
    try:
        with open(_RULES_PATH, encoding="utf-8") as f:
            return {r["species"].lower(): r for r in json.load(f).get("species", [])}
    except Exception:
        return {}


CATCH_SCHEMA = {"type": "object", "properties": {
    "candidates": {"type": "array", "items": {"type": "object", "properties": {
        "common_name": {"type": "string"}, "scientific_name": {"type": "string"},
        "confidence": {"type": "string", "enum": ["low", "medium", "high"]}}, "required": ["common_name", "confidence"]}},
    "notes": {"type": "string"}}, "required": ["candidates"]}


def identify_catch(photo: tuple[bytes, str]) -> dict:
    if not llm_client.is_available():
        raise llm_client.LLMUnavailableError("AI not configured")
    out = llm_client.generate_json_multimodal(
        "List up to 3 likely fish species in this photo with confidence. Do not state any regulations.",
        schema=CATCH_SCHEMA, parts=[photo])
    rules = _rules()
    for c in out.get("candidates", []):
        r = rules.get((c.get("common_name") or "").lower()) or rules.get((c.get("scientific_name") or "").lower())
        c["rule"] = r if r else None
    out["disclaimer"] = ("Guidance only, not legal advice. Species identification from a photo can be wrong. "
                         "Rules shown come from a curated table; where none is shown, ask your local fisheries office.")
    return out


# --------------------------------------------------------------------------
# Translation + brief
# --------------------------------------------------------------------------
def translate_texts(texts: dict[str, str], langs: list[str]) -> dict[str, dict[str, str]]:
    """{key: english} -> {lang: {key: translated}}. Missing languages are simply absent."""
    out: dict[str, dict[str, str]] = {}
    if not llm_client.is_available():
        return out
    for lg in langs:
        if lg not in LANGS or lg == "en":
            continue
        try:
            res = llm_client.generate_json_multimodal(
                f"Translate every value into {LANGS[lg]} for coastal fishers. Plain, simple words. "
                "Keep numbers, units, place names and placeholders like {x} unchanged. Return the same keys.",
                schema={"type": "object", "properties": {k: {"type": "string"} for k in texts},
                        "required": list(texts)},
                text=json.dumps(texts, ensure_ascii=False))
            out[lg] = {k: str(res.get(k, "")) for k in texts if res.get(k)}
        except llm_client.LLMUnavailableError as exc:
            logger.warning("translate %s failed: %s", lg, exc)
    return out


def shift_brief(events: list[dict], language: str = "en") -> dict:
    counts = {}
    for e in events:
        counts[e["kind"]] = counts.get(e["kind"], 0) + 1
    fallback = "Last hours: " + (", ".join(f"{v} {k}" for k, v in counts.items()) or "no events") + "."
    if not llm_client.is_available() or not events:
        return {"brief": fallback, "generated_by": "template", "counts": counts}
    try:
        text = llm_client.complete(
            f"You write a one-page shift handover brief for a Coast Guard / port duty officer in {LANGS.get(language, 'English')}. "
            "Use only the events given. Sections: Open emergencies, Overdue vessels, Boundary/geofence items "
            "(say 'requires verification'), Advisories issued, Next actions. Short bullet lines. Do not invent facts.",
            json.dumps(events, ensure_ascii=False)[:60000], max_tokens=1200, timeout=30)
        return {"brief": text, "generated_by": "gemini", "counts": counts}
    except llm_client.LLMUnavailableError:
        return {"brief": fallback, "generated_by": "template", "counts": counts}
