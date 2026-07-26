"""Shared Ollama HTTP client + parsing helpers for the prompt-sensitivity test.

Deliberately self-contained (does not import from ``src/**``) so the metric
modules under ``metrics/`` can swap in different judge system prompts without
touching the real pipeline. The request shape (``/api/chat``, temperature 0,
optional JSON ``format`` schema) mirrors ``src/output_layer/**`` and
``src/input_layer/**`` exactly.
"""

from __future__ import annotations

import json
import os
import re
import time
import urllib.error
import urllib.request
from typing import Any, Callable

OLLAMA_BASE_URL = "http://localhost:11434"
OLLAMA_MODEL = "llama3.1:8b"
OLLAMA_TIMEOUT_S = 120.0


def ollama_base_url(base_url: str | None = None) -> str:
    return (base_url or os.environ.get("OLLAMA_BASE_URL") or OLLAMA_BASE_URL).rstrip("/")


def ollama_chat(
    *,
    system: str,
    user: str,
    model: str = OLLAMA_MODEL,
    base_url: str | None = None,
    timeout_s: float = OLLAMA_TIMEOUT_S,
    temperature: float = 0.0,
    response_format: str | dict[str, Any] | None = None,
) -> str:
    base = ollama_base_url(base_url)
    url = f"{base}/api/chat"
    payload: dict[str, Any] = {
        "model": model,
        "stream": False,
        "messages": [
            {"role": "system", "content": system},
            {"role": "user", "content": user},
        ],
        "options": {"temperature": temperature},
    }
    if response_format is not None:
        payload["format"] = response_format
    req = urllib.request.Request(
        url,
        data=json.dumps(payload).encode("utf-8"),
        headers={"Content-Type": "application/json"},
        method="POST",
    )
    try:
        with urllib.request.urlopen(req, timeout=timeout_s) as resp:
            raw = resp.read().decode("utf-8", errors="replace")
    except urllib.error.URLError as e:
        raise ConnectionError(f"Failed to reach Ollama at {url}: {e}") from e
    try:
        outer = json.loads(raw)
        return str(outer["message"]["content"])
    except Exception as e:  # noqa: BLE001
        raise ValueError(f"Unexpected Ollama response shape: {raw[:500]}") from e


def can_reach_ollama(base_url: str | None = None) -> bool:
    import socket
    from urllib.parse import urlparse

    try:
        u = urlparse(ollama_base_url(base_url))
        host = u.hostname
        port = u.port or (443 if u.scheme == "https" else 80)
        if not host:
            return False
        with socket.create_connection((host, port), timeout=0.4):
            return True
    except OSError:
        return False


def _extract_first_json_object(text: str) -> str | None:
    start = text.find("{")
    if start == -1:
        return None
    depth = 0
    in_string = False
    escape = False
    for idx in range(start, len(text)):
        ch = text[idx]
        if in_string:
            if escape:
                escape = False
            elif ch == "\\":
                escape = True
            elif ch == '"':
                in_string = False
            continue
        if ch == '"':
            in_string = True
        elif ch == "{":
            depth += 1
        elif ch == "}":
            depth -= 1
            if depth == 0:
                return text[start : idx + 1]
    return None


def parse_json_object(content: str) -> dict[str, Any]:
    """Parse a JSON object out of a model response, tolerating code fences / stray text."""

    text = content.strip()
    if text.startswith("```"):
        text = re.sub(r"^```(?:json)?\s*", "", text, flags=re.IGNORECASE)
        text = re.sub(r"\s*```\s*$", "", text)
    text = text.strip()

    candidates = [text]
    extracted = _extract_first_json_object(text)
    if extracted and extracted != text:
        candidates.append(extracted)

    last_error: Exception | None = None
    for candidate in candidates:
        try:
            parsed = json.loads(candidate)
        except json.JSONDecodeError as e:
            last_error = e
            continue
        if isinstance(parsed, dict):
            return parsed
        last_error = TypeError(f"Expected JSON object, got {type(parsed).__name__}")

    preview = re.sub(r"\s+", " ", content).strip()[:280]
    raise ValueError(f"Could not parse JSON object from Ollama output: {preview!r}") from last_error


def parse_bool_key(content: str, key: str, *, aliases: tuple[str, ...] = ()) -> bool:
    """Parse ``{"<key>": true|false}`` (or a listed alias key), with a regex fallback."""

    try:
        obj = parse_json_object(content)
        if key in obj:
            return bool(obj[key])
        for alias in aliases:
            if alias in obj:
                return bool(obj[alias])
    except ValueError:
        pass
    m = re.search(r"\b(true|false)\b", content.lower())
    if m:
        return m.group(1) == "true"
    raise ValueError(f"Could not find boolean key {key!r} in: {content!r}")


def parse_binary_int_key(content: str, key: str, *, aliases: tuple[str, ...] = ()) -> int:
    """Parse ``{"<key>": 0|1}`` (bool/int/str variants, plus alias keys), regex fallback."""

    try:
        obj = parse_json_object(content)
        if key in obj:
            v = obj[key]
            if isinstance(v, bool):
                return 1 if v else 0
            if isinstance(v, (int, float)):
                return 1 if int(v) == 1 else 0
            if isinstance(v, str) and v.strip() in ("0", "1"):
                return int(v.strip())
        for alias in aliases:
            if alias in obj:
                return 1 if bool(obj[alias]) else 0
    except ValueError:
        pass
    m = re.search(r"\b(0|1|true|false)\b", content.lower())
    if m:
        tok = m.group(1)
        return 1 if tok in ("1", "true") else 0
    raise ValueError(f"Could not find binary key {key!r} in: {content!r}")


def parse_float_key(content: str, key: str) -> float | None:
    try:
        obj = parse_json_object(content)
        if key in obj:
            return float(obj[key])
    except (ValueError, TypeError):
        pass
    return None


def call_with_retries(
    fn: Callable[[], Any],
    *,
    label: str,
    progress_prefix: str = "",
    attempts: int = 3,
    retry_sleep_s: float = 2.0,
) -> Any:
    last_error: Exception | None = None
    for attempt in range(1, attempts + 1):
        try:
            return fn()
        except Exception as exc:  # noqa: BLE001 - batch retry wrapper
            last_error = exc
            if attempt >= attempts:
                raise
            print(
                f"{progress_prefix} {label} attempt {attempt}/{attempts} failed: "
                f"{type(exc).__name__}: {exc} | retrying in {retry_sleep_s:.1f}s",
                flush=True,
            )
            time.sleep(retry_sleep_s)
    if last_error is not None:
        raise last_error
    raise RuntimeError(f"{label} retry wrapper exited unexpectedly")


def parse_evidence_json(raw: str) -> list[dict[str, str]]:
    """Parse the ``evidence_json`` column: a JSON list of ``{"id": ..., "text": ...}``."""

    s = (raw or "").strip()
    if not s:
        return []
    try:
        obj = json.loads(s)
    except json.JSONDecodeError:
        return []
    if not isinstance(obj, list):
        return []
    out: list[dict[str, str]] = []
    for item in obj:
        if not isinstance(item, dict):
            continue
        eid = str(item.get("id", "")).strip()
        text = str(item.get("text", "")).strip()
        if eid or text:
            out.append({"id": eid, "text": text})
    return out


__all__ = [
    "OLLAMA_BASE_URL",
    "OLLAMA_MODEL",
    "OLLAMA_TIMEOUT_S",
    "call_with_retries",
    "can_reach_ollama",
    "ollama_base_url",
    "ollama_chat",
    "parse_bool_key",
    "parse_binary_int_key",
    "parse_evidence_json",
    "parse_float_key",
    "parse_json_object",
]
