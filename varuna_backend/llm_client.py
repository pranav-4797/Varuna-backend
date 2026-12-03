"""
LLM client for Varuna -- Gemini is the core.

Single place where every agent's LLM / speech call goes through. This module
keeps the public surface the rest of the backend already imports
(`complete`, `complete_structured`, `transcribe_audio`, `is_available`,
`LLMUnavailableError`, `LLM_MAX_TOKENS_ROUTING`, `LLM_TIMEOUT_FAST_S`, ...), so
the ~84 existing call sites keep working, but everything now goes to the
Gemini API via the official `google-genai` SDK.

Configuration (loaded from .env if present):
    GEMINI_API_KEY            -- required (Google AI Studio key). GOOGLE_API_KEY also accepted.
    GEMINI_MODEL              -- default "gemini-flash-latest" (alias, survives model churn;
                                 pin an exact ID from AI Studio on the day if you prefer)
    GEMINI_STT_MODEL          -- default: same as GEMINI_MODEL
    GEMINI_THINKING_LEVEL     -- optional: minimal | low | medium | high (Gemini 3.x)
    GEMINI_THINKING_BUDGET    -- optional int (Gemini 2.5 only)
    GEMINI_SEND_TEMPERATURE   -- "1" to send temperature. Default off: newer Gemini
                                 models deprecate temperature/top_p/top_k.
    GEMINI_MIN_OUTPUT_TOKENS  -- floor for max_output_tokens (default 1024) so hidden
                                 "thinking" tokens cannot truncate a short answer.

Design guarantees (unchanged from the earlier ORCA codebase):
    - Structured calls return schema-shaped JSON (native JSON-schema output).
    - Every call retries once on failure (API error or unparseable response).
    - With no key configured `LLMUnavailableError` is raised so callers fall
      back to their deterministic path. Safety verdicts never depend on this module.
"""

from __future__ import annotations

import json
import os
import re
import time
from typing import Any, Optional

from dotenv import load_dotenv

load_dotenv()

GEMINI_API_KEY: str = (os.getenv("GEMINI_API_KEY") or os.getenv("GOOGLE_API_KEY") or "").strip()
LLM_MODEL: str = os.getenv("GEMINI_MODEL", "gemini-flash-latest").strip()
STT_MODEL: str = os.getenv("GEMINI_STT_MODEL", "").strip() or LLM_MODEL
THINKING_LEVEL: str = os.getenv("GEMINI_THINKING_LEVEL", "").strip().lower()
THINKING_BUDGET: str = os.getenv("GEMINI_THINKING_BUDGET", "").strip()
SEND_TEMPERATURE: bool = os.getenv("GEMINI_SEND_TEMPERATURE", "0").strip() == "1"
MIN_OUTPUT_TOKENS: int = int(os.getenv("GEMINI_MIN_OUTPUT_TOKENS", "1024").strip() or 1024)

LLM_TIMEOUT_S: float = float(os.getenv("LLM_TIMEOUT_S", "20").strip() or 20)
LLM_TIMEOUT_FAST_S: float = float(os.getenv("LLM_TIMEOUT_FAST_S", "10").strip() or 10)
LLM_MAX_TOKENS_ROUTING: int = int(os.getenv("LLM_MAX_TOKENS_ROUTING", "400").strip() or 400)
LLM_MAX_TOKENS_RESPONSE: int = int(os.getenv("LLM_MAX_TOKENS_RESPONSE", "350").strip() or 350)

_clients: dict[float, Any] = {}


class LLMUnavailableError(Exception):
    """Raised when no API key is configured or the call failed after retry."""


def is_available() -> bool:
    """True when an API key is configured and LLM calls can be attempted."""
    return bool(GEMINI_API_KEY)


def _sdk():
    """Import the SDK lazily so the backend still boots without it installed."""
    try:
        from google import genai
        from google.genai import types
    except Exception as exc:  # pragma: no cover - import guard
        raise LLMUnavailableError(f"google-genai SDK not installed: {exc}") from exc
    return genai, types


def _get_client(timeout: float | None = None):
    if not GEMINI_API_KEY:
        raise LLMUnavailableError(
            "GEMINI_API_KEY is not set. Create a key in Google AI Studio "
            "(https://aistudio.google.com/apikey) and put it in your .env (see .env.example)."
        )
    effective = float(timeout if timeout is not None else LLM_TIMEOUT_S)
    client = _clients.get(effective)
    if client is None:
        genai, types = _sdk()
        client = genai.Client(
            api_key=GEMINI_API_KEY,
            http_options=types.HttpOptions(timeout=int(effective * 1000)),
        )
        _clients[effective] = client
    return client


def _call_with_retry(fn, *, attempts: int = 2, delay_s: float = 0.8):
    """Retry-once wrapper: on failure wait briefly and try once more."""
    last_error: Exception | None = None
    for attempt in range(attempts):
        try:
            return fn()
        except LLMUnavailableError:
            raise  # never retry a missing-key error
        except Exception as exc:  # network, rate limit, parse errors, ...
            last_error = exc
            if attempt < attempts - 1:
                time.sleep(delay_s)
    raise LLMUnavailableError(f"LLM call failed after {attempts} attempt(s): {last_error}")


def _config(types, *, system_prompt: str | None, temperature: float | None,
            max_tokens: int, json_schema: dict | None = None, extra: dict | None = None):
    kwargs: dict[str, Any] = {"max_output_tokens": max(int(max_tokens), MIN_OUTPUT_TOKENS)}
    if system_prompt:
        kwargs["system_instruction"] = system_prompt
    if SEND_TEMPERATURE and temperature is not None:
        kwargs["temperature"] = temperature
    if THINKING_LEVEL:
        kwargs["thinking_config"] = types.ThinkingConfig(thinking_level=THINKING_LEVEL)
    elif THINKING_BUDGET.lstrip("-").isdigit():
        kwargs["thinking_config"] = types.ThinkingConfig(thinking_budget=int(THINKING_BUDGET))
    if json_schema is not None:
        kwargs["response_mime_type"] = "application/json"
        if "response_json_schema" in types.GenerateContentConfig.model_fields:
            kwargs["response_json_schema"] = json_schema
    if extra:
        kwargs.update(extra)
    return types.GenerateContentConfig(**kwargs)


def _text_of(response) -> str:
    """Extract text and fail loudly on truncation / blocked output."""
    cands = getattr(response, "candidates", None) or []
    if cands:
        reason = str(getattr(cands[0], "finish_reason", "") or "")
        if "MAX_TOKENS" in reason:
            raise ValueError("completion truncated (hit max_output_tokens)")
    text = getattr(response, "text", None)
    if not text or not text.strip():
        raise ValueError("empty completion")
    return text.strip()


def _parse_json(text: str) -> Any:
    t = text.strip()
    t = re.sub(r"^```(?:json)?\s*|\s*```$", "", t, flags=re.IGNORECASE)
    return json.loads(t)


def complete(system_prompt: str, user_prompt: str, *, temperature: float = 0.3,
             max_tokens: int = 400, timeout: float | None = None,
             attempts: int = 2) -> str:
    """Free-form text completion with retry-once. Use attempts=1 + low timeout for fast fallback."""
    client = _get_client(timeout=timeout)
    _, types = _sdk()

    def _do() -> str:
        response = client.models.generate_content(
            model=LLM_MODEL,
            contents=user_prompt,
            config=_config(types, system_prompt=system_prompt,
                           temperature=temperature, max_tokens=max_tokens),
        )
        return _text_of(response)

    return _call_with_retry(_do, attempts=attempts)


def complete_structured(
    system_prompt: str,
    user_prompt: str,
    *,
    tool_name: str,
    tool_description: str,
    schema: dict[str, Any],
    temperature: float = 0.1,
    max_tokens: int = 700,
    timeout: float | None = None,
    attempts: int = 2,
) -> dict[str, Any]:
    """Schema-shaped JSON completion (same signature the existing agents already use).

    The earlier ORCA code forced an OpenAI-style tool call; Gemini's native JSON-schema output is the
    equivalent and does not depend on a compatibility layer. `tool_name` and
    `tool_description` are folded into the prompt so routing quality is unchanged.
    """
    client = _get_client(timeout=timeout)
    _, types = _sdk()
    sys_prompt = f"{system_prompt}\n\nReturn a single JSON object for `{tool_name}`: {tool_description}"

    def _do() -> dict[str, Any]:
        response = client.models.generate_content(
            model=LLM_MODEL,
            contents=user_prompt,
            config=_config(types, system_prompt=sys_prompt, temperature=temperature,
                           max_tokens=max_tokens, json_schema=schema),
        )
        args = _parse_json(_text_of(response))
        if not isinstance(args, dict):
            raise ValueError("structured output was not a JSON object")
        return args

    return _call_with_retry(_do, attempts=attempts)


def transcribe_audio(
    audio_bytes: bytes,
    filename: str = "speech.webm",
    mime_type: str = "audio/webm",
) -> str:
    """Speech-to-text with Gemini audio understanding (any Indian language).

    Returns the transcript in the speaker's own language and script.
    """
    client = _get_client()
    _, types = _sdk()
    mime = (mime_type or "audio/webm").split(";")[0].strip() or "audio/webm"

    def _do() -> str:
        response = client.models.generate_content(
            model=STT_MODEL,
            contents=[
                types.Part.from_bytes(data=audio_bytes, mime_type=mime),
                "Transcribe this audio exactly as spoken, in the speaker's own language "
                "and script. Output only the transcript text. If there is no intelligible "
                "speech, output exactly: [no speech]",
            ],
            config=_config(types, system_prompt=None, temperature=0.0, max_tokens=800),
        )
        text = _text_of(response)
        if text.strip().lower() == "[no speech]":
            raise ValueError("no intelligible speech")
        return text

    return _call_with_retry(_do)


# --------------------------------------------------------------------------
# Multimodal helpers (new in Varuna)
# --------------------------------------------------------------------------

def generate_json_multimodal(
    instruction: str,
    *,
    schema: dict[str, Any],
    parts: list[tuple[bytes, str]] | None = None,
    text: str = "",
    system_prompt: str | None = None,
    max_tokens: int = 900,
    timeout: float | None = None,
    attempts: int = 2,
) -> dict[str, Any]:
    """Send images/audio (+ text) to Gemini and get schema-shaped JSON back.

    `parts` is a list of (bytes, mime_type), e.g. an SOS photo and a voice note.
    """
    client = _get_client(timeout=timeout)
    _, types = _sdk()

    def _do() -> dict[str, Any]:
        contents: list[Any] = [
            types.Part.from_bytes(data=b, mime_type=(m or "application/octet-stream").split(";")[0])
            for b, m in (parts or [])
        ]
        contents.append(f"{instruction}\n\n{text}".strip())
        response = client.models.generate_content(
            model=LLM_MODEL,
            contents=contents,
            config=_config(types, system_prompt=system_prompt, temperature=0.1,
                           max_tokens=max_tokens, json_schema=schema),
        )
        out = _parse_json(_text_of(response))
        if not isinstance(out, dict):
            raise ValueError("structured output was not a JSON object")
        return out

    return _call_with_retry(_do, attempts=attempts)


def generate_with_tools(
    system_prompt: str,
    user_prompt: str,
    *,
    declarations: list[dict[str, Any]],
    dispatch,
    max_rounds: int = 4,
    max_tokens: int = 700,
    timeout: float | None = None,
    on_tool=None,
) -> tuple[str, list[dict[str, Any]]]:
    """Gemini function-calling loop.

    `declarations` are {name, description, parameters(JSON schema)} dicts.
    `dispatch(name, args) -> dict` executes a tool. The model decides which tools
    to call; the final text is grounded in their JSON output. Returns
    (final_text, tool_log) where tool_log is [{name, args, result}].
    """
    client = _get_client(timeout=timeout)
    _, types = _sdk()
    tool = types.Tool(function_declarations=[
        types.FunctionDeclaration(
            name=d["name"], description=d["description"],
            parameters_json_schema=d["parameters"],
        ) for d in declarations
    ])
    cfg = _config(types, system_prompt=system_prompt, temperature=0.2, max_tokens=max_tokens,
                  extra={
                      "tools": [tool],
                      "automatic_function_calling": types.AutomaticFunctionCallingConfig(disable=True),
                  })
    contents: list[Any] = [types.Content(role="user", parts=[types.Part(text=user_prompt)])]
    log: list[dict[str, Any]] = []

    def _round():
        return client.models.generate_content(model=LLM_MODEL, contents=contents, config=cfg)

    for _ in range(max_rounds):
        response = _call_with_retry(_round, attempts=2)
        cands = getattr(response, "candidates", None) or []
        content = cands[0].content if cands else None
        calls = [p.function_call for p in (getattr(content, "parts", None) or [])
                 if getattr(p, "function_call", None)]
        if not calls:
            return _text_of(response), log
        contents.append(content)
        reply_parts = []
        for call in calls:
            args = dict(call.args or {})
            if on_tool:
                try:
                    on_tool(call.name, args)
                except Exception:
                    pass
            try:
                result = dispatch(call.name, args)
            except Exception as exc:  # a failed tool must be visible to the model
                result = {"error": f"{type(exc).__name__}: {str(exc)[:200]}", "status": "unavailable"}
            log.append({"name": call.name, "args": args, "result": result})
            reply_parts.append(types.Part.from_function_response(name=call.name, response={"result": result}))
        contents.append(types.Content(role="user", parts=reply_parts))
    raise LLMUnavailableError("tool loop did not converge")
