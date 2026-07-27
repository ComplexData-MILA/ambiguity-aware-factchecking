"""Geographic underspecification metric.

This module provides an Ollama judge implementation of the theory from the
specification ambiguity writeup. It uses heuristics as auxiliary features and
asks the model to score geographic dependence and specification for each claim.
"""

from __future__ import annotations

import argparse
import json
import logging
import os
import re
import shlex
import shutil
import subprocess
import time
import urllib.error
import urllib.request
from dataclasses import dataclass
from pathlib import Path
from typing import Any

logger = logging.getLogger(__name__)

_WORD_RE = re.compile(r"[A-Za-z]+(?:'[A-Za-z]+)?")

EXPLICIT_LOCATION_RE = re.compile(
    r"\b(?:in|at|near|from|to|within|outside|around|across|throughout|through)\s+(?:the\s+)?(?:country|state|province|city|county|district|region|territory|nation|kingdom|republic|union|world|america|europe|asia|africa|canada|china|india|usa|us|u\.s\.a\.|uk|britain|british|france|germany|russia|brazil|mexico|argentina|australia|new\s+york|california|texas|london|paris|moscow|tokyo|berlin|ireland|spain|italy|sweden|norway|poland|japan|south\s+korea|north\s+korea|iran|iraq|ukraine|venezuela|argentina|chile)\b",
    flags=re.IGNORECASE,
)
PLACE_NAME_RE = re.compile(
    r"\b(?:america|europe|asia|africa|canada|china|india|usa|us|uk|britain|france|germany|russia|brazil|mexico|australia|new\s+york|california|texas|london|paris|moscow|tokyo|berlin|ireland|spain|italy|sweden|norway|poland|japan|south\s+korea|north\s+korea|iran|iraq|ukraine|venezuela|argentina|chile)\b",
    flags=re.IGNORECASE,
)
VAGUE_LOCATION_RE = re.compile(
    r"\b(?:some countries|many countries|certain regions|many states|some areas|in some areas|across the world|around the world|globally|internationally|locally|nationally|regionally|abroad|elsewhere)\b",
    flags=re.IGNORECASE,
)
GEO_SENSITIVE_RE = re.compile(
    r"\b(?:law|policy|regulation|tax|immigration|border|trade|election|crime|education|healthcare|vaccination|transport|transportation|economy|health|pandemic|environment|housing|water|energy|climate)\b",
    flags=re.IGNORECASE,
)
HTML_TAG_RE = re.compile(r"<[^>]+>")
URL_RE = re.compile(r"https?://\S+|www\.\S+|\burl\b", flags=re.IGNORECASE)
EMOJI_RE = re.compile(
    "["
    "\U0001F600-\U0001F64F"
    "\U0001F300-\U0001F5FF"
    "\U0001F680-\U0001F6FF"
    "\U0001F1E0-\U0001F1FF"
    "\U00002700-\U000027BF"
    "\U000024C2-\U0001F251"
    "]+",
    flags=re.UNICODE,
)

OLLAMA_BASE_URL = os.environ.get("OLLAMA_BASE_URL", "http://localhost:11434")
OLLAMA_MODEL = os.environ.get("OLLAMA_MODEL", "llama3.1:8b")
OLLAMA_TIMEOUT_S = 300.0


@dataclass(frozen=True)
class GeographicConfig:
    min_words: int = 5
    use_llm_judge: bool = True
    ollama_model: str = OLLAMA_MODEL
    ollama_base_url: str = OLLAMA_BASE_URL
    ollama_timeout_s: float = OLLAMA_TIMEOUT_S


@dataclass(frozen=True)
class GeographicResult:
    claim: str
    geo_dependence: float
    geographic_specification: float
    geographic_underspecification: float
    anchor_type: str
    num_words: int
    used_llm: bool


def clamp01(value: float) -> float:
    return max(0.0, min(1.0, float(value)))


def score_to_level(score: float) -> str:
    s = clamp01(score)
    if s < 1.0 / 3.0:
        return "low"
    if s < 2.0 / 3.0:
        return "medium"
    return "high"


def words_in_text(text: str) -> list[str]:
    return [m.group(0) for m in _WORD_RE.finditer(text)]


def clean_claim(text: str) -> str:
    text = HTML_TAG_RE.sub("", text)
    text = URL_RE.sub("", text)
    text = EMOJI_RE.sub("", text)
    text = text.replace("\n", " ").replace("\r", " ")
    text = re.sub(r"[\s]+", " ", text)
    return text.strip()


def detect_geographic_anchor(text: str) -> tuple[float, str]:
    if EXPLICIT_LOCATION_RE.search(text) or PLACE_NAME_RE.search(text):
        return 1.0, "explicit"
    if VAGUE_LOCATION_RE.search(text):
        return 0.5, "vague"
    return 0.0, "none"


def detect_geo_dependence(text: str) -> float:
    if EXPLICIT_LOCATION_RE.search(text) or PLACE_NAME_RE.search(text) or VAGUE_LOCATION_RE.search(text):
        return 1.0
    if GEO_SENSITIVE_RE.search(text):
        return 0.8
    return 0.0


def _strip_json_fence(text: str) -> str:
    t = text.strip()
    if t.startswith("```"):
        t = re.sub(r"^```(?:json)?\s*", "", t, flags=re.IGNORECASE)
        t = re.sub(r"\s*```\s*$", "", t)
    return t.strip()


def _text_preview(text: str | None, *, max_len: int = 240) -> str | None:
    if text is None:
        return None
    preview = text.replace("\n", "\\n").replace("\r", "\\r").strip()
    if len(preview) > max_len:
        preview = preview[: max_len - 3] + "..."
    return preview or None


def _sanitize_json_text(text: str) -> str:
    return text.replace("\ufeff", "").replace("\x00", "").strip()


def _extract_first_json_value(text: str) -> str | None:
    start = -1
    for idx, ch in enumerate(text):
        if ch in "{[":
            start = idx
            break
    if start < 0:
        return None

    stack: list[str] = []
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
            continue
        if ch == "{":
            stack.append("}")
            continue
        if ch == "[":
            stack.append("]")
            continue
        if ch in "}]":
            if not stack or ch != stack[-1]:
                return None
            stack.pop()
            if not stack:
                return text[start : idx + 1]
    return None


def _remove_trailing_commas(text: str) -> str:
    return re.sub(r",\s*([}\]])", r"\1", text)


def _parse_json_content(content: str) -> tuple[dict[str, Any] | None, str | None]:
    cleaned = _sanitize_json_text(_strip_json_fence(content))
    candidates: list[str] = [cleaned]
    extracted = _extract_first_json_value(cleaned)
    if extracted and extracted != cleaned:
        candidates.append(extracted)

    for candidate in candidates:
        for attempt in (candidate, _remove_trailing_commas(candidate)):
            try:
                parsed = json.loads(attempt)
            except json.JSONDecodeError:
                continue
            if isinstance(parsed, dict):
                return parsed, _text_preview(attempt)
    return None, _text_preview(cleaned)


_GEOGRAPHIC_JSON_SCHEMA: dict[str, Any] = {
    "type": "object",
    "properties": {
        "D_geo": {"type": "number"},
        "M_geo": {"type": "number"},
    },
    "required": ["D_geo", "M_geo"],
    "additionalProperties": False,
}


def _find_ollama_cli() -> str | None:
    cli_path = os.environ.get("OLLAMA_CLI_PATH")
    if cli_path and Path(cli_path).exists():
        return cli_path
    return shutil.which("ollama")


def _ollama_run_cli(prompt_text: str, cfg: GeographicConfig) -> str | None:
    cli_path = _find_ollama_cli()
    if cli_path is None:
        logger.warning("Ollama CLI not found in PATH and OLLAMA_CLI_PATH is not set")
        return None
    try:
        completed = subprocess.run(
            [
                cli_path,
                "run",
                cfg.ollama_model,
                prompt_text,
                "--format",
                "json",
            ],
            capture_output=True,
            text=True,
            timeout=cfg.ollama_timeout_s,
        )
    except (OSError, subprocess.TimeoutExpired) as e:
        logger.warning("Ollama geographic CLI judge failed: %s", e)
        return None
    if completed.returncode != 0:
        logger.warning(
            "Ollama geographic CLI judge failed: exit %s stderr=%s",
            completed.returncode,
            completed.stderr.strip(),
        )
        return None
    return completed.stdout.strip()


def _ollama_chat_http(prompt_text: str, cfg: GeographicConfig) -> str | None:
    url = cfg.ollama_base_url.rstrip("/") + "/api/chat"
    payload = {
        "model": cfg.ollama_model,
        "stream": False,
        "messages": [
            {
                "role": "system",
                "content": (
                    "You are a strict geographic underspecification judge. "
                    "Return only valid JSON with keys: D_geo and M_geo. "
                    "No explanations, no markdown, no code fences."
                ),
            },
            {"role": "user", "content": prompt_text},
        ],
        "format": _GEOGRAPHIC_JSON_SCHEMA,
        "options": {"temperature": 0},
    }
    req = urllib.request.Request(
        url,
        data=json.dumps(payload).encode("utf-8"),
        headers={"Content-Type": "application/json"},
        method="POST",
    )
    try:
        with urllib.request.urlopen(req, timeout=cfg.ollama_timeout_s) as resp:
            raw = resp.read().decode("utf-8", errors="replace")
    except (urllib.error.URLError, OSError, TimeoutError) as e:
        logger.warning("Ollama geographic HTTP judge failed: %s", e)
        return None
    try:
        outer = json.loads(raw)
        return outer["message"]["content"]
    except (KeyError, json.JSONDecodeError) as e:
        logger.warning("Ollama geographic HTTP judge invalid response: %s", e)
        return None


# Affirmed via data/prompt_sensitivity (see RESULTS.md): v1 + few-shot
# worked examples (dropping the question-first variant, which integrated the
# examples worse) reached ICC(2,1)=0.812 (CovidFact) / 0.645 (FEVER) on
# llama3.1:8b, gemma2:9b 0.730/0.601, up from 0.569 unmodified. This file
# stays llama3.1:8b-only (D_geo/M_geo key names); gemma2:9b needs those keys
# renamed to dependence/specification (see
# claim_geographic_underspecification_gemma.py) -- not ported here since the
# main pipeline runs on llama3.1:8b.
_FEWSHOT_EXAMPLES = (
    "\n\nWorked examples (for calibration only -- score the actual claim below independently):\n"
    'Claim: "The unemployment rate in France reached 8% in 2023." -> {"D_geo": 1.0, "M_geo": 1.0} '
    "(explicit named place \"France\"; the statistic is inherently location-dependent, but since it "
    "IS anchored, underspecification is low).\n"
    'Claim: "The FDA approved a new vaccine for use in the United States." -> {"D_geo": 1.0, '
    '"M_geo": 1.0} (explicit anchor: a named institution/country counts as an explicit anchor, not '
    "just a bare place name).\n"
    'Claim: "Hospitals do not have enough beds to handle a severe pandemic outbreak." -> '
    '{"D_geo": 0.8, "M_geo": 0.0} (no place or institution named anywhere -- hospital capacity is '
    "genuinely jurisdiction-sensitive policy, so this IS underspecified).\n"
    'Claim: "The rat brain vasculature expresses ACE2 receptors that facilitate viral entry." -> '
    '{"D_geo": 0.0, "M_geo": 0.0} (no anchor, but also no geographic dependence at all -- this is a '
    "biological finding true regardless of location, so underspecification is low despite the "
    "missing anchor).\n"
    'Claim: "Vaccination rates have increased across several countries this year." -> '
    '{"D_geo": 1.0, "M_geo": 0.5} ("several countries" is a vague, not explicit, anchor).\n'
)


def _ollama_chat_geographic(claim: str, heuristics: dict[str, Any], cfg: GeographicConfig) -> dict[str, Any] | None:
    prompt = (
        "You are a geographic underspecification judge for factual claims. "
        "Given a claim and heuristic indicators, assign two scores between 0 and 1: "
        "D_geo(c) for geographic dependence and M_geo(c) for geographic specification. "
        "Use 1.0 for an explicit geographic anchor, 0.5 for a vague geographic anchor, "
        "and 0.0 for no anchor. Use 1.0 for claims whose truth is highly location dependent, "
        "0.8 for claims that are likely jurisdiction-sensitive, and 0.0 for location-invariant claims. "
        "Return only valid JSON with keys: D_geo, M_geo."
        + _FEWSHOT_EXAMPLES
    )
    heuristics_text = json.dumps(heuristics, ensure_ascii=False)
    user = (
        "Claim:\n" + claim + "\n\n"
        "Heuristic signals:\n" + heuristics_text + "\n\n"
        "Respond with JSON only."
    )
    full_prompt = prompt + "\n\n" + user
    claim_preview = claim.replace("\n", " ").strip()
    if len(claim_preview) > 96:
        claim_preview = claim_preview[:93] + "..."

    last_error = "no response"
    for attempt in range(1, 4):
        response_text = _ollama_chat_http(full_prompt, cfg)
        if response_text is None:
            response_text = _ollama_run_cli(full_prompt, cfg)
        if response_text is not None:
            parsed, preview = _parse_json_content(response_text)
            if parsed is not None:
                if attempt > 1:
                    logger.info(
                        "Ollama geographic judge recovered on attempt %d/3 for claim %r",
                        attempt,
                        claim_preview,
                    )
                return parsed
            last_error = f"invalid JSON content={preview!r}"
        if attempt < 3:
            logger.info(
                "Ollama geographic judge retrying (%d/3) for claim %r after %s",
                attempt + 1,
                claim_preview,
                last_error,
            )
            time.sleep(1.0 * (2 ** (attempt - 1)))
    logger.warning("Ollama geographic judge failed for claim %r: %s", claim_preview, last_error)
    return None


def _llm_geographic_scores(parsed: dict[str, Any]) -> tuple[float, float]:
    d = parsed.get("D_geo")
    m = parsed.get("M_geo")
    try:
        d_score = float(d)
    except (TypeError, ValueError):
        d_score = -1.0
    try:
        m_score = float(m)
    except (TypeError, ValueError):
        m_score = -1.0
    return clamp01(d_score), clamp01(m_score)


def geographic_heuristics(claim: str) -> dict[str, Any]:
    explicit_anchor = bool(EXPLICIT_LOCATION_RE.search(claim) or PLACE_NAME_RE.search(claim))
    vague_anchor = bool(VAGUE_LOCATION_RE.search(claim))
    sensitive = bool(GEO_SENSITIVE_RE.search(claim))
    geo_words = len(words_in_text(claim))
    return {
        "explicit_geo_anchor": explicit_anchor,
        "vague_geo_anchor": vague_anchor,
        "geo_sensitive_terms": sensitive,
        "geo_sensitive_density": 1.0 if sensitive else 0.0,
        "geo_word_count": geo_words,
        "heuristic_D_geo": 1.0 if explicit_anchor or vague_anchor or sensitive else 0.0,
        "heuristic_M_geo": 1.0 if explicit_anchor else 0.5 if vague_anchor else 0.0,
    }


class GeographicUnderspecificationScorer:
    def __init__(self, config: GeographicConfig | None = None) -> None:
        self.config = config or GeographicConfig()

    def analyze(self, claim: str) -> GeographicResult:
        claim_clean = clean_claim(claim)
        num_words = len(words_in_text(claim_clean))

        if num_words < self.config.min_words:
            return GeographicResult(
                claim=claim_clean,
                geo_dependence=0.0,
                geographic_specification=0.0,
                geographic_underspecification=0.0,
                anchor_type="none",
                num_words=num_words,
                used_llm=False,
            )

        heuristics = geographic_heuristics(claim_clean)
        d_score = heuristics["heuristic_D_geo"]
        m_score = heuristics["heuristic_M_geo"]
        anchor_type = "explicit" if heuristics["explicit_geo_anchor"] else "vague" if heuristics["vague_geo_anchor"] else "none"
        used_llm = False

        if self.config.use_llm_judge:
            parsed = _ollama_chat_geographic(claim_clean, heuristics, self.config)
            if parsed is not None:
                llm_d, llm_m = _llm_geographic_scores(parsed)
                if 0.0 <= llm_d <= 1.0 and 0.0 <= llm_m <= 1.0:
                    d_score = llm_d
                    m_score = llm_m
                    used_llm = True

        underspecification = d_score * (1.0 - m_score)
        return GeographicResult(
            claim=claim_clean,
            geo_dependence=clamp01(d_score),
            geographic_specification=clamp01(m_score),
            geographic_underspecification=clamp01(underspecification),
            anchor_type=anchor_type,
            num_words=num_words,
            used_llm=used_llm,
        )


def load_jsonl(path: Path) -> list[dict[str, Any]]:
    with path.open("r", encoding="utf-8") as infile:
        return [json.loads(line) for line in infile if line.strip()]


def save_jsonl(path: Path, rows: list[dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as outfile:
        for row in rows:
            outfile.write(json.dumps(row, ensure_ascii=False) + "\n")


def root_data_path() -> Path:
    return Path(__file__).resolve().parents[4].joinpath("data")


def evaluate_dataset(input_path: Path, output_path: Path, use_llm: bool = True) -> None:
    records = load_jsonl(input_path)
    scorer = GeographicUnderspecificationScorer(GeographicConfig(use_llm_judge=use_llm))
    out_rows: list[dict[str, Any]] = []
    totals = {"geo_dependence": 0.0, "geographic_specification": 0.0, "geographic_underspecification": 0.0}

    for record in records:
        result = scorer.analyze(str(record.get("claim", "")))
        out_row = {
            **record,
            "geo_dependence": result.geo_dependence,
            "geographic_specification": result.geographic_specification,
            "geographic_underspecification": result.geographic_underspecification,
            "geographic_level": score_to_level(result.geographic_underspecification),
            "anchor_type": result.anchor_type,
            "used_llm": result.used_llm,
        }
        out_rows.append(out_row)
        totals["geo_dependence"] += result.geo_dependence
        totals["geographic_specification"] += result.geographic_specification
        totals["geographic_underspecification"] += result.geographic_underspecification

    count = len(out_rows)
    if count > 0:
        logger.info("Processed %d rows", count)
        logger.info(
            "avg geo_dependence=%.3f, avg geographic_specification=%.3f, avg geographic_underspecification=%.3f",
            totals["geo_dependence"] / count,
            totals["geographic_specification"] / count,
            totals["geographic_underspecification"] / count,
        )
    save_jsonl(output_path, out_rows)
    logger.info("Saved scored dataset to %s", output_path)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Score geographic underspecification for a claim dataset.")
    parser.add_argument(
        "--input",
        type=Path,
        default=root_data_path().joinpath("misinfo_dataset_slice.jsonl"),
        help="Input JSONL dataset path.",
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=root_data_path().joinpath("misinfo_dataset_geographic_scores.jsonl"),
        help="Output scored JSONL path.",
    )
    group = parser.add_mutually_exclusive_group()
    group.add_argument(
        "--use-llm",
        dest="use_llm",
        action="store_true",
        help="Enable the Ollama judge for scoring (default).",
    )
    group.add_argument(
        "--no-llm",
        dest="use_llm",
        action="store_false",
        help="Disable the Ollama judge and use heuristic scoring only.",
    )
    parser.set_defaults(use_llm=True)
    return parser.parse_args()


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(levelname)s: %(message)s")
    args = parse_args()
    evaluate_dataset(args.input, args.output)
