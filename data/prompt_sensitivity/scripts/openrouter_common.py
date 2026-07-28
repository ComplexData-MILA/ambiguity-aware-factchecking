"""Shared OpenRouter HTTP client for the cross-model (3-provider) check.

Mirrors ollama_common.ollama_chat's signature (system/user/model/timeout ->
raw content string) so the same parse_* helpers in ollama_common work
unchanged against OpenRouter responses.
"""

from __future__ import annotations

import json
import os
import urllib.error
import urllib.request
from pathlib import Path
from typing import Any

OPENROUTER_BASE_URL = "https://openrouter.ai/api/v1"
OPENROUTER_MODEL = "openai/gpt-4o-mini"
OPENROUTER_TIMEOUT_S = 120.0

_REPO_ROOT = Path(__file__).resolve().parents[3]
_ENV_PATH = _REPO_ROOT / ".env"


def _load_dotenv_key(key: str) -> str | None:
    if not _ENV_PATH.exists():
        return None
    for line in _ENV_PATH.read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        k, v = line.split("=", 1)
        if k.strip() == key:
            return v.strip().strip('"').strip("'")
    return None


def openrouter_api_key() -> str:
    key = os.environ.get("OPENROUTER_API_KEY") or _load_dotenv_key("OPENROUTER_API_KEY")
    if not key:
        raise RuntimeError("OPENROUTER_API_KEY not found in env or .env")
    return key


def openrouter_chat(
    *,
    system: str,
    user: str,
    model: str = OPENROUTER_MODEL,
    timeout_s: float = OPENROUTER_TIMEOUT_S,
    temperature: float = 0.0,
) -> str:
    url = f"{OPENROUTER_BASE_URL}/chat/completions"
    payload: dict[str, Any] = {
        "model": model,
        "messages": [
            {"role": "system", "content": system},
            {"role": "user", "content": user},
        ],
        "temperature": temperature,
    }
    req = urllib.request.Request(
        url,
        data=json.dumps(payload).encode("utf-8"),
        headers={
            "Content-Type": "application/json",
            "Authorization": f"Bearer {openrouter_api_key()}",
        },
        method="POST",
    )
    try:
        with urllib.request.urlopen(req, timeout=timeout_s) as resp:
            raw = resp.read().decode("utf-8", errors="replace")
    except urllib.error.HTTPError as e:
        body = e.read().decode("utf-8", errors="replace")
        raise ConnectionError(f"OpenRouter HTTP {e.code}: {body[:500]}") from e
    except urllib.error.URLError as e:
        raise ConnectionError(f"Failed to reach OpenRouter at {url}: {e}") from e
    try:
        outer = json.loads(raw)
        return str(outer["choices"][0]["message"]["content"])
    except Exception as e:  # noqa: BLE001
        raise ValueError(f"Unexpected OpenRouter response shape: {raw[:500]}") from e


__all__ = [
    "OPENROUTER_BASE_URL",
    "OPENROUTER_MODEL",
    "OPENROUTER_TIMEOUT_S",
    "openrouter_api_key",
    "openrouter_chat",
]
