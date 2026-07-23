#!/usr/bin/env python3
"""Daily Veracity dataset runner.

Supports two execution modes:

1. `single`: submit one claim per HTTP request to a configured verification URL.
2. `batch`: submit many claims through the live Veri-Fact batch API, poll for
   background completion, and fetch analyses/searches/sources in parallel.

Both modes checkpoint every claim to SQLite, export CSV snapshots
 periodically, and resume from the same output directory without duplicating
completed work.

Example:
    python run_veracity_daily.py \
        --input claims.jsonl \
        --claim-column claim \
        --id-column id \
        --output-dir experiments/veracity_run \
        --daily-limit 4000 \
        --mode batch

Input formats: CSV, JSONL/NDJSON, JSON list.
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import os
import sqlite3
import sys
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, Iterable, Iterator, List, Optional, Sequence, Tuple

import requests

try:
    from dotenv import load_dotenv
except ImportError:
    def load_dotenv(*_: Any, **__: Any) -> bool:
        return False


TEMPORARY_HTTP_STATUSES = {429, 500, 502, 503, 504}
SEARCH_COLLECTION_KEYS = {
    "searches", "search_queries", "queries", "retrieval_steps", "retrievals",
    "tool_calls", "tools", "trace", "steps",
}
SOURCE_COLLECTION_KEYS = {
    "sources", "evidence", "citations", "references", "documents", "results",
    "web_results", "search_results",
}


class TokenRejected(RuntimeError):
    """The single daily token was rejected; stop rather than generating another."""


def utc_now() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


def json_dumps(value: Any) -> str:
    return json.dumps(value, ensure_ascii=False, default=str, separators=(",", ":"))


def as_list(value: Any) -> List[Any]:
    if value is None:
        return []
    return value if isinstance(value, list) else [value]


def scalar(value: Any) -> Optional[str]:
    if value is None:
        return None
    if isinstance(value, (str, int, float, bool)):
        return str(value)
    return None


def number(value: Any) -> Optional[float]:
    try:
        return float(value) if value not in (None, "") else None
    except (TypeError, ValueError):
        return None


def first_present(obj: Dict[str, Any], aliases: Sequence[str]) -> Any:
    lowered = {str(k).lower(): v for k, v in obj.items()}
    for alias in aliases:
        value = lowered.get(alias.lower())
        if value not in (None, "", [], {}):
            return value
    return None


def deep_get(obj: Any, path: str) -> Any:
    current = obj
    for part in path.split("."):
        if not isinstance(current, dict):
            return None
        current = current.get(part)
    return current


def parse_json_maybe(value: Any) -> Any:
    if not isinstance(value, str):
        return value
    try:
        return json.loads(value)
    except json.JSONDecodeError:
        return value


def unique_json_items(items: Iterable[Any]) -> List[Any]:
    seen: set[str] = set()
    unique: List[Any] = []
    for item in items:
        signature = json_dumps(item)
        if signature not in seen:
            seen.add(signature)
            unique.append(item)
    return unique


def claim_key(dataset_id: Optional[str], claim_text: str) -> str:
    raw = f"{dataset_id or ''}\x00{claim_text.strip()}".encode("utf-8")
    return hashlib.sha256(raw).hexdigest()


def required_env(name: str) -> str:
    value = os.getenv(name)
    if not value:
        raise RuntimeError(f"Missing required environment variable: {name}")
    return value


def json_env_object(name: str, default: str = "{}") -> Dict[str, Any]:
    raw = os.getenv(name, default)
    try:
        value = json.loads(raw)
    except json.JSONDecodeError as exc:
        raise RuntimeError(f"{name} must be valid JSON: {exc}") from exc
    if not isinstance(value, dict):
        raise RuntimeError(f"{name} must be a JSON object.")
    return value


def load_environment_files() -> None:
    load_dotenv()
    if Path(".env").exists():
        load_dotenv(".env", override=False)
    if Path("env").exists():
        load_dotenv("env", override=False)


def normalize_base_url(value: Optional[str]) -> Optional[str]:
    if not value:
        return None
    return value.rstrip("/")


def api_url(base_url: str, path: str) -> str:
    return f"{base_url}{path}"


def token_url() -> str:
    explicit = os.getenv("AUTH0_TOKEN_URL")
    if explicit:
        return explicit
    domain = os.getenv("AUTH0_DOMAIN", "veri-fact.ca.auth0.com").strip()
    if domain.startswith(("http://", "https://")):
        return f"{domain.rstrip('/')}/oauth/token"
    return f"https://{domain}/oauth/token"


def read_dataset(
    path: Path,
    claim_column: str,
    id_column: Optional[str],
    context_column: Optional[str],
) -> Iterator[Tuple[Optional[str], str, str]]:
    """Yield (dataset_id, claim_text, context_text) from CSV, JSONL/NDJSON, or JSON list."""
    suffix = path.suffix.lower()

    if suffix == ".csv":
        with path.open("r", encoding="utf-8-sig", newline="") as handle:
            reader = csv.DictReader(handle)
            if not reader.fieldnames or claim_column not in reader.fieldnames:
                raise KeyError(f"Column '{claim_column}' is not in the CSV header: {reader.fieldnames}")
            for row in reader:
                claim = str(row.get(claim_column) or "").strip()
                if not claim:
                    continue
                dataset_id = str(row[id_column]) if id_column and row.get(id_column) not in (None, "") else None
                context = str(row.get(context_column) or "").strip() if context_column else ""
                yield dataset_id, claim, context
        return

    if suffix in {".jsonl", ".ndjson"}:
        with path.open("r", encoding="utf-8") as handle:
            for line_number, line in enumerate(handle, start=1):
                if not line.strip():
                    continue
                row = json.loads(line)
                if not isinstance(row, dict) or claim_column not in row:
                    raise KeyError(f"Missing '{claim_column}' in JSONL line {line_number}.")
                claim = str(row[claim_column] or "").strip()
                if not claim:
                    continue
                dataset_id = str(row[id_column]) if id_column and row.get(id_column) not in (None, "") else None
                context = str(row.get(context_column) or "").strip() if context_column else ""
                yield dataset_id, claim, context
        return

    if suffix == ".json":
        parsed = json.loads(path.read_text(encoding="utf-8"))
        rows = parsed.get("data", parsed) if isinstance(parsed, dict) else parsed
        if not isinstance(rows, list):
            raise ValueError("A .json input must be a list of records or an object containing a 'data' list.")
        for record_number, row in enumerate(rows, start=1):
            if not isinstance(row, dict) or claim_column not in row:
                raise KeyError(f"Missing '{claim_column}' in JSON record {record_number}.")
            claim = str(row[claim_column] or "").strip()
            if not claim:
                continue
            dataset_id = str(row[id_column]) if id_column and row.get(id_column) not in (None, "") else None
            context = str(row.get(context_column) or "").strip() if context_column else ""
            yield dataset_id, claim, context
        return

    raise ValueError("Supported inputs: .csv, .jsonl, .ndjson, .json")


def get_one_daily_token(session: requests.Session, max_attempts: int = 8) -> str:
    """Fetch an Auth0 client-credentials token, patiently retrying transient
    throttling. The token endpoint returns 429 when hit too often (e.g. after
    many quick run restarts); crashing on that strands in-flight claims, so we
    back off (honoring Retry-After) and try again instead."""
    last_error: Exception | None = None
    for attempt in range(max_attempts):
        response = session.post(
            token_url(),
            headers={"content-type": "application/json"},
            json={
                "client_id": required_env("AUTH0_CLIENT_ID"),
                "client_secret": required_env("AUTH0_CLIENT_SECRET"),
                "audience": required_env("AUTH0_AUDIENCE"),
                "grant_type": "client_credentials",
            },
            timeout=30,
        )
        if response.status_code in TEMPORARY_HTTP_STATUSES:
            retry_after = response.headers.get("Retry-After")
            try:
                wait = float(retry_after) if retry_after else min(15 * (2 ** attempt), 300)
            except ValueError:
                wait = min(15 * (2 ** attempt), 300)
            last_error = requests.HTTPError(
                f"{response.status_code} on token endpoint", response=response
            )
            print(
                f"Token endpoint returned HTTP {response.status_code}; "
                f"backing off {wait:.0f}s (attempt {attempt + 1}/{max_attempts}).",
                file=sys.stderr,
            )
            time.sleep(wait)
            continue
        response.raise_for_status()
        data = response.json()
        token = data.get("access_token")
        if not token:
            raise RuntimeError("The Auth0 token response did not include access_token.")
        return str(token)
    raise RuntimeError(f"Could not obtain Auth0 token after {max_attempts} attempts: {last_error}")


def unwrap_response(payload: Any) -> Any:
    if isinstance(payload, dict):
        for key in ("data", "result", "response"):
            child = payload.get(key)
            if isinstance(child, (dict, list)):
                return child
    return payload


def analysis_items(payload: Any) -> List[Dict[str, Any]]:
    root = unwrap_response(payload)
    if isinstance(root, list):
        objects = [item for item in root if isinstance(item, dict)]
        return objects or [{"output": root}]
    if not isinstance(root, dict):
        return [{"output": root}]

    for key in ("analyses", "analysis", "verification", "verdict", "output"):
        candidate = root.get(key)
        if isinstance(candidate, list):
            objects = [item for item in candidate if isinstance(item, dict)]
            if objects:
                return objects
        if isinstance(candidate, dict):
            return [candidate]
        if key == "analysis" and candidate is not None:
            return [{"analysis_text": candidate, **root}]
    return [root]


def looks_like_search_call(item: Dict[str, Any]) -> bool:
    name = first_present(item, ("name", "tool", "tool_name", "function_name", "type"))
    function_name = deep_get(item, "function.name")
    text = " ".join(str(value).lower() for value in (name, function_name) if value)
    return any(word in text for word in ("search", "retrieve", "browse", "google", "bing", "web"))


def query_from_item(item: Any) -> Optional[str]:
    if isinstance(item, str):
        return item.strip() or None
    if not isinstance(item, dict):
        return None

    query = first_present(item, ("query", "search_query", "searchQuery", "query_text", "q", "text", "prompt"))
    if isinstance(query, str) and query.strip():
        return query.strip()

    for path in ("arguments", "function.arguments", "input", "params", "parameters"):
        args = parse_json_maybe(deep_get(item, path))
        if isinstance(args, dict):
            query = first_present(args, ("query", "search_query", "q", "text", "prompt"))
            if isinstance(query, str) and query.strip():
                return query.strip()
    return None


def collect_searches(obj: Any) -> List[Any]:
    found: List[Any] = []

    def visit(node: Any) -> None:
        if isinstance(node, dict):
            if looks_like_search_call(node) and query_from_item(node):
                found.append(node)
            for key, value in node.items():
                if str(key).lower() in SEARCH_COLLECTION_KEYS:
                    for item in as_list(value):
                        if isinstance(item, (str, dict)) and (query_from_item(item) or (isinstance(item, dict) and looks_like_search_call(item))):
                            found.append(item)
                        visit(item)
                elif isinstance(value, (dict, list)):
                    visit(value)
        elif isinstance(node, list):
            for item in node:
                visit(item)

    visit(obj)
    return unique_json_items(found)


def collect_sources(obj: Any) -> List[Any]:
    found: List[Any] = []

    def visit(node: Any) -> None:
        if isinstance(node, dict):
            if first_present(node, ("url", "link", "source_url", "href", "uri")):
                found.append(node)
            for key, value in node.items():
                if str(key).lower() in SOURCE_COLLECTION_KEYS:
                    for item in as_list(value):
                        if isinstance(item, (str, dict)):
                            found.append(item)
                            visit(item)
                elif isinstance(value, (dict, list)):
                    visit(value)
        elif isinstance(node, list):
            for item in node:
                visit(item)

    visit(obj)
    return unique_json_items(found)


def normalize_analysis(item: Dict[str, Any]) -> Dict[str, Any]:
    analysis_text = first_present(item, ("analysis_text", "analysis", "explanation", "summary", "answer", "response", "output_text"))
    reasoning = first_present(item, ("reasoning", "reasoning_summary", "rationale", "justification"))
    return {
        "verdict": scalar(first_present(item, ("verdict", "label", "classification", "rating", "decision", "status"))),
        "score": number(first_present(item, ("score", "veracity_score", "truth_score", "rating_score"))),
        "confidence": number(first_present(item, ("confidence", "confidence_score", "certainty"))),
        "analysis_text": scalar(analysis_text) if not isinstance(analysis_text, (dict, list)) else json_dumps(analysis_text),
        "reasoning_summary": scalar(reasoning) if not isinstance(reasoning, (dict, list)) else json_dumps(reasoning),
    }


def normalize_source(item: Any) -> Dict[str, Optional[str]]:
    if isinstance(item, str):
        is_url = item.startswith(("http://", "https://"))
        return {
            "url": item if is_url else None,
            "title": None,
            "snippet": None if is_url else item,
            "publisher": None,
            "published_at": None,
            "credibility_score": None,
        }
    if not isinstance(item, dict):
        return {"url": None, "title": None, "snippet": None, "publisher": None, "published_at": None, "credibility_score": None}

    publisher = scalar(first_present(item, ("publisher", "domain", "site_name", "source", "outlet")))
    domain_info = item.get("domain")
    if publisher is None and isinstance(domain_info, dict):
        publisher = scalar(first_present(domain_info, ("domain_name", "name")))

    credibility = scalar(first_present(item, ("credibility_score", "source_score", "reliability_score")))
    if credibility is None and isinstance(domain_info, dict):
        credibility = scalar(first_present(domain_info, ("credibility_score",)))

    return {
        "url": scalar(first_present(item, ("url", "link", "source_url", "href", "uri"))),
        "title": scalar(first_present(item, ("title", "name", "headline", "source_title"))),
        "snippet": scalar(first_present(item, ("snippet", "excerpt", "content", "text", "description", "quote"))),
        "publisher": publisher,
        "published_at": scalar(first_present(item, ("published_at", "date", "publication_date", "publishedDate", "created_at"))),
        "credibility_score": credibility,
    }


class Store:
    def __init__(self, db_path: Path):
        self.conn = sqlite3.connect(db_path)
        self.conn.row_factory = sqlite3.Row
        self.conn.execute("PRAGMA foreign_keys = ON")
        self.conn.execute("PRAGMA journal_mode = WAL")
        self._create_schema()
        self._ensure_compatibility_columns()

    def _create_schema(self) -> None:
        self.conn.executescript(
            """
            CREATE TABLE IF NOT EXISTS runs (
                run_id TEXT PRIMARY KEY,
                started_at TEXT NOT NULL,
                ended_at TEXT,
                input_path TEXT NOT NULL,
                daily_limit INTEGER NOT NULL,
                processed_count INTEGER NOT NULL DEFAULT 0,
                note TEXT
            );

            CREATE TABLE IF NOT EXISTS claims (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                claim_key TEXT NOT NULL UNIQUE,
                dataset_id TEXT,
                claim_text TEXT NOT NULL,
                status TEXT NOT NULL,
                remote_claim_id TEXT,
                first_submitted_at TEXT,
                completed_at TEXT,
                http_status INTEGER,
                request_json TEXT,
                raw_response_json TEXT,
                error_text TEXT,
                last_run_id TEXT REFERENCES runs(run_id)
            );

            CREATE TABLE IF NOT EXISTS analyses (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                claim_id INTEGER NOT NULL REFERENCES claims(id) ON DELETE CASCADE,
                analysis_index INTEGER NOT NULL,
                remote_analysis_id TEXT,
                verdict TEXT,
                score REAL,
                confidence REAL,
                analysis_text TEXT,
                reasoning_summary TEXT,
                raw_json TEXT NOT NULL
            );

            CREATE TABLE IF NOT EXISTS searches (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                analysis_id INTEGER NOT NULL REFERENCES analyses(id) ON DELETE CASCADE,
                search_index INTEGER NOT NULL,
                query_text TEXT,
                purpose TEXT,
                raw_json TEXT NOT NULL
            );

            CREATE TABLE IF NOT EXISTS sources (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                analysis_id INTEGER NOT NULL REFERENCES analyses(id) ON DELETE CASCADE,
                search_id INTEGER REFERENCES searches(id) ON DELETE SET NULL,
                source_index INTEGER NOT NULL,
                url TEXT,
                title TEXT,
                snippet TEXT,
                publisher TEXT,
                published_at TEXT,
                credibility_score TEXT,
                raw_json TEXT NOT NULL
            );

            CREATE TABLE IF NOT EXISTS attempts (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                claim_id INTEGER NOT NULL REFERENCES claims(id) ON DELETE CASCADE,
                run_id TEXT NOT NULL REFERENCES runs(run_id) ON DELETE CASCADE,
                attempted_at TEXT NOT NULL,
                http_status INTEGER,
                outcome TEXT NOT NULL,
                error_text TEXT
            );

            CREATE UNIQUE INDEX IF NOT EXISTS idx_claims_remote_claim_id
            ON claims(remote_claim_id)
            WHERE remote_claim_id IS NOT NULL;
            """
        )
        self.conn.commit()

    def _table_columns(self, table: str) -> set[str]:
        rows = self.conn.execute(f"PRAGMA table_info({table})").fetchall()
        return {str(row["name"]) for row in rows}

    def _ensure_column(self, table: str, name: str, definition: str) -> None:
        if name in self._table_columns(table):
            return
        self.conn.execute(f"ALTER TABLE {table} ADD COLUMN {definition}")
        self.conn.commit()

    def _ensure_compatibility_columns(self) -> None:
        self._ensure_column("claims", "remote_claim_id", "remote_claim_id TEXT")
        self._ensure_column("analyses", "remote_analysis_id", "remote_analysis_id TEXT")
        self.conn.execute(
            """
            CREATE UNIQUE INDEX IF NOT EXISTS idx_claims_remote_claim_id
            ON claims(remote_claim_id)
            WHERE remote_claim_id IS NOT NULL
            """
        )
        self.conn.commit()

    def begin_run(self, run_id: str, input_path: Path, daily_limit: int) -> None:
        self.conn.execute(
            "INSERT INTO runs (run_id, started_at, input_path, daily_limit) VALUES (?, ?, ?, ?)",
            (run_id, utc_now(), str(input_path), daily_limit),
        )
        self.conn.commit()

    def finish_run(self, run_id: str, processed_count: int, note: str = "") -> None:
        self.conn.execute(
            "UPDATE runs SET ended_at = ?, processed_count = ?, note = ? WHERE run_id = ?",
            (utc_now(), processed_count, note, run_id),
        )
        self.conn.commit()

    def existing_status(self, key: str) -> Optional[str]:
        row = self.conn.execute("SELECT status FROM claims WHERE claim_key = ?", (key,)).fetchone()
        return str(row["status"]) if row else None

    def create_or_reopen_claim(self, key: str, dataset_id: Optional[str], text: str, request_json: str, run_id: str) -> int:
        row = self.conn.execute("SELECT id FROM claims WHERE claim_key = ?", (key,)).fetchone()
        if row:
            claim_id = int(row["id"])
            self.conn.execute("DELETE FROM analyses WHERE claim_id = ?", (claim_id,))
            self.conn.execute(
                """UPDATE claims SET status = 'pending', remote_claim_id = NULL, first_submitted_at = ?, completed_at = NULL,
                   http_status = NULL, request_json = ?, raw_response_json = NULL, error_text = NULL, last_run_id = ?
                   WHERE id = ?""",
                (utc_now(), request_json, run_id, claim_id),
            )
        else:
            cursor = self.conn.execute(
                """INSERT INTO claims
                   (claim_key, dataset_id, claim_text, status, remote_claim_id, first_submitted_at, request_json, last_run_id)
                   VALUES (?, ?, ?, 'pending', NULL, ?, ?, ?)""",
                (key, dataset_id, text, utc_now(), request_json, run_id),
            )
            claim_id = int(cursor.lastrowid)
        self.conn.commit()
        return claim_id

    def mark_claim_submitted(self, claim_id: int, remote_claim_id: str, http_status: int, response: Any, run_id: str) -> None:
        self.conn.execute(
            """UPDATE claims
               SET status = 'submitted', remote_claim_id = ?, http_status = ?, raw_response_json = ?, error_text = NULL, last_run_id = ?
               WHERE id = ?""",
            (remote_claim_id, http_status, json_dumps(response), run_id, claim_id),
        )
        self.conn.commit()

    def submitted_claims(self) -> List[sqlite3.Row]:
        return self.conn.execute(
            """SELECT id, dataset_id, claim_text, remote_claim_id
               FROM claims
               WHERE status = 'submitted' AND remote_claim_id IS NOT NULL
               ORDER BY id"""
        ).fetchall()

    def record_attempt(self, claim_id: int, run_id: str, http_status: Optional[int], outcome: str, error_text: Optional[str] = None) -> None:
        self.conn.execute(
            "INSERT INTO attempts (claim_id, run_id, attempted_at, http_status, outcome, error_text) VALUES (?, ?, ?, ?, ?, ?)",
            (claim_id, run_id, utc_now(), http_status, outcome, error_text),
        )
        self.conn.commit()

    def complete_claim(self, claim_id: int, status: str, http_status: Optional[int], response: Any = None, error_text: Optional[str] = None) -> None:
        self.conn.execute(
            """UPDATE claims SET status = ?, completed_at = ?, http_status = ?, raw_response_json = ?, error_text = ?
               WHERE id = ?""",
            (status, utc_now(), http_status, json_dumps(response) if response is not None else None, error_text, claim_id),
        )
        self.conn.commit()

    def add_analysis(self, claim_id: int, analysis_index: int, item: Dict[str, Any]) -> int:
        data = normalize_analysis(item)
        remote_analysis_id = scalar(first_present(item, ("id", "analysis_id")))
        cursor = self.conn.execute(
            """INSERT INTO analyses
               (claim_id, analysis_index, remote_analysis_id, verdict, score, confidence, analysis_text, reasoning_summary, raw_json)
               VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)""",
            (
                claim_id,
                analysis_index,
                remote_analysis_id,
                data["verdict"],
                data["score"],
                data["confidence"],
                data["analysis_text"],
                data["reasoning_summary"],
                json_dumps(item),
            ),
        )
        self.conn.commit()
        return int(cursor.lastrowid)

    def add_search(self, analysis_id: int, search_index: int, item: Any) -> int:
        raw = item if isinstance(item, dict) else {"query": item}
        purpose = scalar(first_present(raw, ("purpose", "reason", "rationale", "step", "summary"))) if isinstance(raw, dict) else None
        cursor = self.conn.execute(
            "INSERT INTO searches (analysis_id, search_index, query_text, purpose, raw_json) VALUES (?, ?, ?, ?, ?)",
            (analysis_id, search_index, query_from_item(item), purpose, json_dumps(item)),
        )
        self.conn.commit()
        return int(cursor.lastrowid)

    def add_source(self, analysis_id: int, search_id: Optional[int], source_index: int, item: Any) -> None:
        data = normalize_source(item)
        self.conn.execute(
            """INSERT INTO sources
               (analysis_id, search_id, source_index, url, title, snippet, publisher, published_at, credibility_score, raw_json)
               VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)""",
            (
                analysis_id,
                search_id,
                source_index,
                data["url"],
                data["title"],
                data["snippet"],
                data["publisher"],
                data["published_at"],
                data["credibility_score"],
                json_dumps(item),
            ),
        )
        self.conn.commit()

    def export_csv(self, output_dir: Path) -> None:
        for table in ("runs", "claims", "attempts", "analyses", "searches", "sources"):
            rows = self.conn.execute(f"SELECT * FROM {table}").fetchall()
            with (output_dir / f"{table}.csv").open("w", newline="", encoding="utf-8") as handle:
                writer = csv.writer(handle)
                if rows:
                    writer.writerow(rows[0].keys())
                    writer.writerows(tuple(row) for row in rows)
                else:
                    writer.writerow([])


def persist_response(store: Store, claim_id: int, response: Any) -> None:
    root_searches = collect_searches(response)
    root_sources = collect_sources(response)

    for analysis_index, analysis in enumerate(analysis_items(response)):
        analysis_id = store.add_analysis(claim_id, analysis_index, analysis)
        searches = collect_searches(analysis) or root_searches
        seen_sources: set[str] = set()

        for search_index, search in enumerate(searches):
            search_id = store.add_search(analysis_id, search_index, search)
            for source_index, source in enumerate(collect_sources(search)):
                signature = json_dumps(source)
                seen_sources.add(signature)
                store.add_source(analysis_id, search_id, source_index, source)

        source_index = 0
        for source in unique_json_items(collect_sources(analysis) + root_sources):
            signature = json_dumps(source)
            if signature in seen_sources:
                continue
            store.add_source(analysis_id, None, source_index, source)
            source_index += 1


def persist_batch_bundle(store: Store, claim_id: int, bundle: Dict[str, Any]) -> None:
    analyses = as_list(bundle.get("analyses"))
    searches_by_analysis = bundle.get("searches", {})
    sources_by_analysis = bundle.get("sources", {})

    for analysis_index, analysis in enumerate(analyses):
        if not isinstance(analysis, dict):
            continue
        analysis_id = store.add_analysis(claim_id, analysis_index, analysis)
        remote_analysis_id = scalar(first_present(analysis, ("id", "analysis_id")))
        remote_search_to_local: Dict[str, int] = {}

        for search_index, search in enumerate(as_list(searches_by_analysis.get(remote_analysis_id))):
            local_search_id = store.add_search(analysis_id, search_index, search)
            if isinstance(search, dict):
                remote_search_id = scalar(first_present(search, ("id", "search_id")))
                if remote_search_id:
                    remote_search_to_local[remote_search_id] = local_search_id

        for source_index, source in enumerate(as_list(sources_by_analysis.get(remote_analysis_id))):
            remote_search_id = None
            if isinstance(source, dict):
                remote_search_id = scalar(first_present(source, ("search_id",)))
            store.add_source(analysis_id, remote_search_to_local.get(remote_search_id), source_index, source)


def build_json_headers(token: str) -> Dict[str, str]:
    headers = {"Content-Type": "application/json"}
    headers.update({str(k): str(v) for k, v in json_env_object("VERACITY_EXTRA_HEADERS_JSON").items()})
    auth_header = os.getenv("VERACITY_AUTH_HEADER", "Authorization")
    auth_prefix = os.getenv("VERACITY_AUTH_PREFIX", "Bearer").strip()
    headers[auth_header] = f"{auth_prefix} {token}".strip()
    return headers


def request_json(
    session: requests.Session,
    method: str,
    url: str,
    *,
    headers: Optional[Dict[str, str]] = None,
    json_body: Any = None,
    timeout: int,
    retries: int,
) -> Tuple[int, Any]:
    last_error: Optional[Exception] = None
    for attempt_number in range(retries + 1):
        try:
            response = session.request(method, url, headers=headers, json=json_body, timeout=timeout)
            try:
                payload = response.json()
            except ValueError:
                payload = {"non_json_response": response.text}

            if response.status_code == 401:
                raise TokenRejected("Veracity rejected the daily token (HTTP 401). Stopping without requesting another token.")
            if response.status_code in TEMPORARY_HTTP_STATUSES and attempt_number < retries:
                time.sleep(min(2 ** attempt_number, 30))
                continue
            return response.status_code, payload
        except TokenRejected:
            raise
        except requests.RequestException as exc:
            last_error = exc
            if attempt_number < retries:
                time.sleep(min(2 ** attempt_number, 30))
                continue
    raise RuntimeError(f"Request failed after {retries + 1} tries: {last_error}")


def post_claim(
    session: requests.Session,
    token: str,
    verify_url: str,
    payload_key: str,
    claim: str,
    timeout: int,
    retries: int,
) -> Tuple[int, Any, Dict[str, Any]]:
    body = json_env_object("VERACITY_STATIC_PAYLOAD_JSON")
    body[payload_key] = claim
    status_code, payload = request_json(
        session,
        "POST",
        verify_url,
        headers=build_json_headers(token),
        json_body=body,
        timeout=timeout,
        retries=retries,
    )
    return status_code, payload, body


def post_claim_batch(
    session: requests.Session,
    token: str,
    api_base_url: str,
    items: List[Dict[str, Any]],
    timeout: int,
    retries: int,
) -> Tuple[int, Any]:
    return request_json(
        session,
        "POST",
        api_url(api_base_url, "/v1/claims/batch"),
        headers=build_json_headers(token),
        json_body=items,
        timeout=timeout,
        retries=retries,
    )


def fetch_batch_results(
    session: requests.Session,
    token: str,
    api_base_url: str,
    remote_claim_ids: List[str],
    timeout: int,
    retries: int,
) -> Tuple[int, Any]:
    return request_json(
        session,
        "POST",
        api_url(api_base_url, "/v1/claims/batch/results"),
        headers=build_json_headers(token),
        json_body=remote_claim_ids,
        timeout=timeout,
        retries=retries,
    )


def fetch_claim_bundle(
    token: str,
    api_base_url: str,
    remote_claim_id: str,
    timeout: int,
    retries: int,
) -> Dict[str, Any]:
    headers = build_json_headers(token)
    with requests.Session() as session:
        analysis_status, analyses = request_json(
            session,
            "GET",
            api_url(api_base_url, f"/v1/analysis/claim/{remote_claim_id}"),
            headers=headers,
            timeout=timeout,
            retries=retries,
        )
        if not 200 <= analysis_status < 300:
            raise RuntimeError(f"Analysis fetch returned HTTP {analysis_status}")
        if not isinstance(analyses, list):
            raise RuntimeError("Expected /v1/analysis/claim/{claim_id} to return a list.")

        bundle: Dict[str, Any] = {"analyses": analyses, "searches": {}, "sources": {}}
        for analysis in analyses:
            if not isinstance(analysis, dict):
                continue
            remote_analysis_id = scalar(first_present(analysis, ("id", "analysis_id")))
            if not remote_analysis_id:
                continue

            searches_status, searches = request_json(
                session,
                "GET",
                api_url(api_base_url, f"/v1/searches/analysis/{remote_analysis_id}"),
                headers=headers,
                timeout=timeout,
                retries=retries,
            )
            if not 200 <= searches_status < 300:
                raise RuntimeError(f"Search fetch returned HTTP {searches_status}")
            sources_status, sources = request_json(
                session,
                "GET",
                api_url(api_base_url, f"/v1/sources/analysis/{remote_analysis_id}/all"),
                headers=headers,
                timeout=timeout,
                retries=retries,
            )
            if not 200 <= sources_status < 300:
                raise RuntimeError(f"Source fetch returned HTTP {sources_status}")

            bundle["searches"][remote_analysis_id] = searches if isinstance(searches, list) else []
            bundle["sources"][remote_analysis_id] = sources if isinstance(sources, list) else []
        return bundle


def resolve_mode(args: argparse.Namespace) -> str:
    if args.mode != "auto":
        return args.mode
    if args.verify_url:
        return "single"
    if args.api_base_url:
        return "batch"
    return "single"


def maybe_export(store: Store, output_dir: Path, export_every: int, counter: int) -> None:
    if export_every > 0 and counter > 0 and counter % export_every == 0:
        store.export_csv(output_dir)


def run_single(args: argparse.Namespace) -> int:
    if not args.verify_url:
        raise RuntimeError("Set VERACITY_VERIFY_URL in .env/env or pass --verify-url.")

    store = Store(args.output_dir / "veracity_results.sqlite")
    run_id = hashlib.sha256(f"{utc_now()}-{args.input}-{time.time_ns()}".encode()).hexdigest()[:16]
    store.begin_run(run_id, args.input, args.daily_limit)

    session = requests.Session()
    token = get_one_daily_token(session)

    processed = completed = failed = skipped = 0
    stop_note = ""

    try:
        for dataset_id, claim, _context in read_dataset(args.input, args.claim_column, args.id_column, args.context_column):
            key = claim_key(dataset_id, claim)
            prior_status = store.existing_status(key)
            if prior_status == "completed":
                skipped += 1
                continue
            if prior_status is not None and not args.retry_failed:
                skipped += 1
                continue
            if processed >= args.daily_limit:
                stop_note = f"Reached daily limit of {args.daily_limit} new/retried claims."
                break

            request_preview = json_env_object("VERACITY_STATIC_PAYLOAD_JSON")
            request_preview[args.payload_key] = claim
            claim_id = store.create_or_reopen_claim(key, dataset_id, claim, json_dumps(request_preview), run_id)

            try:
                http_status, payload, _ = post_claim(
                    session=session,
                    token=token,
                    verify_url=args.verify_url,
                    payload_key=args.payload_key,
                    claim=claim,
                    timeout=args.timeout,
                    retries=args.retries,
                )
                if 200 <= http_status < 300:
                    store.complete_claim(claim_id, "completed", http_status, response=payload)
                    persist_response(store, claim_id, payload)
                    store.record_attempt(claim_id, run_id, http_status, "completed")
                    completed += 1
                    print(f"[{processed + 1}/{args.daily_limit}] completed - dataset id: {dataset_id or '-'}")
                else:
                    store.complete_claim(claim_id, "http_error", http_status, response=payload, error_text=f"HTTP {http_status}")
                    store.record_attempt(claim_id, run_id, http_status, "http_error", f"HTTP {http_status}")
                    failed += 1
                    print(f"[{processed + 1}/{args.daily_limit}] HTTP {http_status} - dataset id: {dataset_id or '-'}", file=sys.stderr)

            except TokenRejected as exc:
                store.complete_claim(claim_id, "failed", 401, error_text=str(exc))
                store.record_attempt(claim_id, run_id, 401, "token_rejected", str(exc))
                failed += 1
                stop_note = str(exc)
                print(stop_note, file=sys.stderr)
                break
            except Exception as exc:
                store.complete_claim(claim_id, "failed", None, error_text=str(exc))
                store.record_attempt(claim_id, run_id, None, "failed", str(exc))
                failed += 1
                print(f"[{processed + 1}/{args.daily_limit}] failed - dataset id: {dataset_id or '-'} - {exc}", file=sys.stderr)

            processed += 1
            maybe_export(store, args.output_dir, args.export_every, processed)
            if args.pause > 0:
                time.sleep(args.pause)
    finally:
        store.export_csv(args.output_dir)
        store.finish_run(run_id, processed, stop_note)

    print("\nRun complete")
    print(f"Mode: single")
    print(f"Processed this run: {processed}")
    print(f"Completed this run: {completed}")
    print(f"Failed this run: {failed}")
    print(f"Skipped from prior runs: {skipped}")
    print(f"Database: {args.output_dir / 'veracity_results.sqlite'}")
    print(f"CSV exports: {args.output_dir}")
    if stop_note:
        print(stop_note)
    return 0 if failed == 0 else 2


def run_batch(args: argparse.Namespace) -> int:
    if not args.api_base_url:
        raise RuntimeError("Set VERACITY_API_BASE_URL in .env/env or pass --api-base-url for batch mode.")

    store = Store(args.output_dir / "veracity_results.sqlite")
    run_id = hashlib.sha256(f"{utc_now()}-{args.input}-{time.time_ns()}".encode()).hexdigest()[:16]
    store.begin_run(run_id, args.input, args.daily_limit)

    session = requests.Session()
    token = get_one_daily_token(session)

    processed = completed = failed = skipped = 0
    stop_note = ""
    max_inflight_claims = max(1, args.batch_size * args.max_inflight_batches)
    pending: Dict[str, Dict[str, Any]] = {
        str(row["remote_claim_id"]): {
            "local_id": int(row["id"]),
            "dataset_id": scalar(row["dataset_id"]),
            "claim_text": str(row["claim_text"]),
        }
        for row in store.submitted_claims()
        if row["remote_claim_id"]
    }
    if pending:
        print(f"Resuming {len(pending)} previously submitted claims.")

    dataset_iter = read_dataset(args.input, args.claim_column, args.id_column, args.context_column)
    input_exhausted = False
    lifecycle_events = 0

    def next_batch_candidates(remaining_budget: int) -> List[Dict[str, Any]]:
        nonlocal input_exhausted, skipped
        batch: List[Dict[str, Any]] = []
        target_size = min(args.batch_size, remaining_budget)

        while len(batch) < target_size:
            try:
                dataset_id, claim, context = next(dataset_iter)
            except StopIteration:
                input_exhausted = True
                break

            key = claim_key(dataset_id, claim)
            prior_status = store.existing_status(key)
            if prior_status == "completed":
                skipped += 1
                continue
            if prior_status == "submitted":
                skipped += 1
                continue
            if prior_status is not None and not args.retry_failed:
                skipped += 1
                continue

            batch_user_id = dataset_id or key[:16]
            request_payload = {
                "claim_text": claim,
                "context": context,
                "language": args.language,
                "batch_user_id": batch_user_id,
                "batch_post_id": run_id,
            }
            claim_id = store.create_or_reopen_claim(key, dataset_id, claim, json_dumps(request_payload), run_id)
            batch.append(
                {
                    "local_id": claim_id,
                    "dataset_id": dataset_id,
                    "claim_text": claim,
                    "payload": request_payload,
                }
            )
        return batch

    def settle_pending() -> int:
        nonlocal completed, failed, lifecycle_events
        if not pending:
            return 0

        successes: List[Dict[str, Any]] = []
        failures_payload: List[Dict[str, Any]] = []
        remote_ids = list(pending.keys())
        chunk_size = min(max_inflight_claims, 250)

        for index in range(0, len(remote_ids), chunk_size):
            chunk = remote_ids[index:index + chunk_size]
            http_status, payload = fetch_batch_results(
                session=session,
                token=token,
                api_base_url=args.api_base_url,
                remote_claim_ids=chunk,
                timeout=args.timeout,
                retries=args.retries,
            )
            if not 200 <= http_status < 300:
                print(f"Batch results polling returned HTTP {http_status}; will retry pending claims.", file=sys.stderr)
                continue
            if not isinstance(payload, dict):
                print("Batch results payload was not a JSON object; will retry pending claims.", file=sys.stderr)
                continue
            successes.extend(item for item in as_list(payload.get("successes")) if isinstance(item, dict))
            failures_payload.extend(item for item in as_list(payload.get("failures")) if isinstance(item, dict))

        settled = 0
        for item in failures_payload:
            remote_claim_id = scalar(first_present(item, ("claim_id",)))
            if not remote_claim_id or remote_claim_id not in pending:
                continue
            info = pending.pop(remote_claim_id)
            error_text = f"{scalar(first_present(item, ('status',))) or 'failed'}: {scalar(first_present(item, ('message',))) or 'no message'}"
            store.complete_claim(info["local_id"], "failed", 200, response={"batch_result": item}, error_text=error_text)
            store.record_attempt(info["local_id"], run_id, 200, "failed", error_text)
            failed += 1
            settled += 1
            lifecycle_events += 1
            print(f"[pending] failed - dataset id: {info['dataset_id'] or '-'} - {error_text}", file=sys.stderr)

        success_items = []
        for item in successes:
            remote_claim_id = scalar(first_present(item, ("claim_id",)))
            if remote_claim_id and remote_claim_id in pending:
                success_items.append((remote_claim_id, item))

        if not success_items:
            return settled

        if args.fetch_workers > 1 and len(success_items) > 1:
            with ThreadPoolExecutor(max_workers=min(args.fetch_workers, len(success_items))) as executor:
                future_map = {
                    executor.submit(
                        fetch_claim_bundle,
                        token,
                        args.api_base_url,
                        remote_claim_id,
                        args.timeout,
                        args.retries,
                    ): (remote_claim_id, item)
                    for remote_claim_id, item in success_items
                }
                for future in as_completed(future_map):
                    remote_claim_id, item = future_map[future]
                    info = pending.get(remote_claim_id)
                    if info is None:
                        continue
                    try:
                        bundle = future.result()
                    except Exception as exc:
                        print(f"[pending] artifact fetch not ready yet - dataset id: {info['dataset_id'] or '-'} - {exc}", file=sys.stderr)
                        continue
                    persist_batch_bundle(store, info["local_id"], bundle)
                    store.complete_claim(info["local_id"], "completed", 200, response={"batch_result": item, "bundle": bundle})
                    store.record_attempt(info["local_id"], run_id, 200, "completed")
                    pending.pop(remote_claim_id, None)
                    completed += 1
                    settled += 1
                    lifecycle_events += 1
                    print(f"[pending] completed - dataset id: {info['dataset_id'] or '-'}")
        else:
            for remote_claim_id, item in success_items:
                info = pending.get(remote_claim_id)
                if info is None:
                    continue
                try:
                    bundle = fetch_claim_bundle(token, args.api_base_url, remote_claim_id, args.timeout, args.retries)
                except Exception as exc:
                    print(f"[pending] artifact fetch not ready yet - dataset id: {info['dataset_id'] or '-'} - {exc}", file=sys.stderr)
                    continue
                persist_batch_bundle(store, info["local_id"], bundle)
                store.complete_claim(info["local_id"], "completed", 200, response={"batch_result": item, "bundle": bundle})
                store.record_attempt(info["local_id"], run_id, 200, "completed")
                pending.pop(remote_claim_id, None)
                completed += 1
                settled += 1
                lifecycle_events += 1
                print(f"[pending] completed - dataset id: {info['dataset_id'] or '-'}")

        return settled

    try:
        while pending or (not input_exhausted and processed < args.daily_limit):
            submitted_any = False

            while not input_exhausted and processed < args.daily_limit and len(pending) < max_inflight_claims:
                remaining_budget = args.daily_limit - processed
                batch = next_batch_candidates(remaining_budget)
                if not batch:
                    break

                payload = [item["payload"] for item in batch]
                try:
                    http_status, response = post_claim_batch(
                        session=session,
                        token=token,
                        api_base_url=args.api_base_url,
                        items=payload,
                        timeout=args.timeout,
                        retries=args.retries,
                    )
                    processed += len(batch)
                    if 200 <= http_status < 300:
                        claim_ids = as_list(response.get("claim_ids")) if isinstance(response, dict) else []
                        if len(claim_ids) != len(batch) or not all(isinstance(item, str) and item for item in claim_ids):
                            raise RuntimeError(f"Batch response returned {len(claim_ids)} claim ids for {len(batch)} submitted claims.")

                        for batch_item, remote_claim_id in zip(batch, claim_ids):
                            store.mark_claim_submitted(batch_item["local_id"], str(remote_claim_id), http_status, response, run_id)
                            store.record_attempt(batch_item["local_id"], run_id, http_status, "submitted")
                            pending[str(remote_claim_id)] = {
                                "local_id": batch_item["local_id"],
                                "dataset_id": batch_item["dataset_id"],
                                "claim_text": batch_item["claim_text"],
                            }
                        submitted_any = True
                        lifecycle_events += len(batch)
                        print(f"Submitted batch of {len(batch)} claims. Pending remote claims: {len(pending)}")
                    else:
                        for batch_item in batch:
                            store.complete_claim(
                                batch_item["local_id"],
                                "http_error",
                                http_status,
                                response=response,
                                error_text=f"HTTP {http_status}",
                            )
                            store.record_attempt(batch_item["local_id"], run_id, http_status, "http_error", f"HTTP {http_status}")
                            failed += 1
                            lifecycle_events += 1
                        print(f"Batch submission returned HTTP {http_status} for {len(batch)} claims.", file=sys.stderr)

                except TokenRejected as exc:
                    processed += len(batch)
                    for batch_item in batch:
                        store.complete_claim(batch_item["local_id"], "failed", 401, error_text=str(exc))
                        store.record_attempt(batch_item["local_id"], run_id, 401, "token_rejected", str(exc))
                        failed += 1
                        lifecycle_events += 1
                    stop_note = str(exc)
                    print(stop_note, file=sys.stderr)
                    input_exhausted = True
                    break
                except Exception as exc:
                    processed += len(batch)
                    for batch_item in batch:
                        store.complete_claim(batch_item["local_id"], "failed", None, error_text=str(exc))
                        store.record_attempt(batch_item["local_id"], run_id, None, "failed", str(exc))
                        failed += 1
                        lifecycle_events += 1
                    print(f"Batch submission failed for {len(batch)} claims - {exc}", file=sys.stderr)

                maybe_export(store, args.output_dir, args.export_every, lifecycle_events)
                if len(pending) >= max_inflight_claims:
                    break

            settled = settle_pending()
            maybe_export(store, args.output_dir, args.export_every, lifecycle_events)

            if stop_note:
                break
            if pending and settled == 0 and args.poll_interval > 0:
                time.sleep(args.poll_interval)
            if not pending and (input_exhausted or processed >= args.daily_limit):
                break
            if not submitted_any and settled == 0 and not pending and processed >= args.daily_limit:
                break
    finally:
        if processed >= args.daily_limit and pending and not stop_note:
            stop_note = f"Submitted {processed} claims and still waiting on {len(pending)} remote claims."
        store.export_csv(args.output_dir)
        store.finish_run(run_id, processed, stop_note)

    print("\nRun complete")
    print("Mode: batch")
    print(f"Processed this run: {processed}")
    print(f"Completed this run: {completed}")
    print(f"Failed this run: {failed}")
    print(f"Skipped from prior runs: {skipped}")
    print(f"Still pending remotely: {len(pending)}")
    print(f"Database: {args.output_dir / 'veracity_results.sqlite'}")
    print(f"CSV exports: {args.output_dir}")
    if stop_note:
        print(stop_note)
    return 0 if failed == 0 and not pending else 2


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path, required=True, help="CSV, JSONL/NDJSON, or JSON dataset.")
    parser.add_argument("--claim-column", default="claim", help="Column/key containing claim text.")
    parser.add_argument("--id-column", default=None, help="Optional stable claim ID column/key.")
    parser.add_argument("--context-column", default=None, help="Optional context column/key for batch submissions.")
    parser.add_argument("--mode", choices=("auto", "single", "batch"), default="auto", help="Use the legacy single-claim endpoint or the Veri-Fact batch API.")
    parser.add_argument("--verify-url", default=os.getenv("VERACITY_VERIFY_URL"), help="Endpoint that verifies one claim in single mode.")
    parser.add_argument("--api-base-url", default=normalize_base_url(os.getenv("VERACITY_API_BASE_URL")), help="Base URL for batch mode, e.g. https://api.veri-fact.ai")
    parser.add_argument("--payload-key", default=os.getenv("VERACITY_PAYLOAD_KEY", "claim"), help="JSON field name used by the single-claim API for a claim.")
    parser.add_argument("--language", default=os.getenv("VERACITY_LANGUAGE", "english"), help="Language string used for Veri-Fact batch submissions.")
    parser.add_argument("--output-dir", type=Path, default=Path("veracity_results"), help="Keep this identical between resumptions.")
    parser.add_argument("--daily-limit", type=int, default=1960, help="Maximum NEW or retried claims to submit in this run.")
    parser.add_argument("--timeout", type=int, default=180, help="Per-request timeout, in seconds.")
    parser.add_argument("--retries", type=int, default=2, help="Retries only for temporary network/server failures.")
    parser.add_argument("--pause", type=float, default=0.25, help="Pause between single-mode claims, in seconds.")
    parser.add_argument("--retry-failed", action="store_true", help="Retry claims whose prior status is failed/http_error. Completed claims are always skipped.")
    parser.add_argument("--export-every", type=int, default=50, help="Refresh CSV exports after this many lifecycle events.")
    parser.add_argument("--batch-size", type=int, default=50, help="Claims per batch request in batch mode.")
    parser.add_argument("--max-inflight-batches", type=int, default=4, help="Maximum number of in-flight batches to keep pending at once.")
    parser.add_argument("--poll-interval", type=float, default=5.0, help="Seconds between polling rounds when remote claims are still pending.")
    parser.add_argument("--fetch-workers", type=int, default=8, help="Parallel workers used to fetch completed analyses/searches/sources.")
    return parser.parse_args()


def main() -> int:
    load_environment_files()
    args = parse_args()

    if not args.input.exists():
        raise FileNotFoundError(f"Input file not found: {args.input}")
    if args.daily_limit < 1:
        raise ValueError("--daily-limit must be at least 1.")
    if args.batch_size < 1:
        raise ValueError("--batch-size must be at least 1.")
    if args.max_inflight_batches < 1:
        raise ValueError("--max-inflight-batches must be at least 1.")
    if args.fetch_workers < 1:
        raise ValueError("--fetch-workers must be at least 1.")

    args.output_dir.mkdir(parents=True, exist_ok=True)
    args.api_base_url = normalize_base_url(args.api_base_url)
    mode = resolve_mode(args)

    if mode == "batch":
        return run_batch(args)
    return run_single(args)


if __name__ == "__main__":
    try:
        raise SystemExit(main())
    except KeyboardInterrupt:
        print("\nInterrupted. Completed claims are already checkpointed in SQLite.", file=sys.stderr)
        raise SystemExit(130)
