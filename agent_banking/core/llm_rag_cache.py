"""Persistent SQLite WAL cache & JSON caller for Model-First RAG components."""

import hashlib
import json
import sqlite3
from pathlib import Path
from threading import Lock

from agent_banking.config.settings import settings
from agent_banking.core.chat import FallbackChatClient
from agent_banking.core.model_json import ModelJSONDecoder
from agent_banking.core.models import chain_fingerprint, get_model_chain, model_configured

DEFAULT_LLM_RAG_CACHE_DB = "agent_banking/vector_db/llm_rag_cache.db"
_DB_LOCK = Lock()
_INITIALIZED_PATHS = set()


def _resolve_cache_path(cache_db_path=None) -> Path:
    """Resolve the SQLite LLM RAG cache path from argument or default setting."""
    raw = str(cache_db_path or DEFAULT_LLM_RAG_CACHE_DB).strip()
    return settings.path(raw).resolve()


def _ensure_table(db_path: Path):
    """Ensure the WAL-mode llm_rag_cache table exists at db_path."""
    key = str(db_path)
    if key in _INITIALIZED_PATHS and db_path.is_file():
        return
    with _DB_LOCK:
        if key in _INITIALIZED_PATHS and db_path.is_file():
            return
        db_path.parent.mkdir(parents=True, exist_ok=True)
        conn = sqlite3.connect(db_path, timeout=5.0)
        try:
            conn.execute("PRAGMA journal_mode=WAL;")
            conn.execute("PRAGMA synchronous=NORMAL;")
            conn.execute("PRAGMA busy_timeout=5000;")
            conn.execute(
                """
                CREATE TABLE IF NOT EXISTS llm_rag_cache (
                    cache_key TEXT PRIMARY KEY,
                    payload TEXT NOT NULL
                );
                """
            )
            conn.commit()
            _INITIALIZED_PATHS.add(key)
        finally:
            conn.close()


_RESPONSE_DECODER = ModelJSONDecoder(strict=False)


def decode_json_response(raw_text: str):
    """Read one JSON value while preserving delimiters inside string values."""
    if not isinstance(raw_text, str) or not raw_text.strip():
        raise ValueError("No valid JSON content found")
    text = raw_text.strip().removeprefix("\ufeff").strip()
    while text.startswith("<think>"):
        end = text.find("</think>")
        if end == -1:
            raise ValueError("Structured response was truncated inside think tags")
        text = text[end + len("</think>"):].strip()
    try:
        return _RESPONSE_DECODER.decode(text)
    except json.JSONDecodeError:
        pass
    starts = [position for position in (text.find("{"), text.find("[")) if position >= 0]
    if not starts:
        raise json.JSONDecodeError("Expecting a JSON object or array", text, 0)
    start = min(starts)
    prefix = text[:start].rstrip()
    if prefix.startswith('"'):
        raise ValueError("Unexpected JSON string before model response")
    if prefix.rsplit("\n", 1)[-1].strip().casefold() in ("```", "```json"):
        body, separator, closing = text[start:].rpartition("\n")
        if not separator or closing.strip() != "```":
            raise ValueError("Unclosed or ambiguous JSON code fence")
        return _RESPONSE_DECODER.decode(body.strip())
    result, end = _RESPONSE_DECODER.raw_decode(text, start)
    suffix = text[end:].strip()
    if suffix and (
        any(character in suffix for character in "{[")
        or suffix[0] in '\"0123456789+-]},`'
        or suffix.split(maxsplit=1)[0] in {"true", "false", "null", "NaN", "Infinity"}
    ):
        raise ValueError("Multiple JSON values in model response")
    return result


def extract_json_object(raw_text: str):
    """Read one object, or wrap a top-level array in the selected field."""
    try:
        parsed = decode_json_response(raw_text)
    except (ValueError, TypeError):
        return None
    if isinstance(parsed, dict):
        return parsed
    if isinstance(parsed, list):
        return {"selected": parsed}
    return None


def rag_llm_available(module: str = "chunking.text") -> bool:
    """True when configured cloud LLM endpoint has non-empty URL, model, and API key."""
    try:
        chain = get_model_chain(module, routed=False)
        for cand in chain:
            if model_configured(cand):
                url_low = str(cand.url or "").casefold()
                if ".invalid" not in url_low and "://mock" not in url_low:
                    return True
    except Exception:
        return False
    return False


def get_cached_json(cache_key: str, cache_db_path=None):
    """Fetch and decode a cached JSON dictionary by key, returning None on miss or error."""
    db_path = _resolve_cache_path(cache_db_path)
    if not db_path.is_file():
        return None
    try:
        _ensure_table(db_path)
        conn = sqlite3.connect(db_path, timeout=5.0)
        try:
            conn.execute("PRAGMA busy_timeout=5000;")
            row = conn.execute(
                "SELECT payload FROM llm_rag_cache WHERE cache_key = ?",
                (cache_key,),
            ).fetchone()
            if row and isinstance(row[0], str):
                data = _RESPONSE_DECODER.decode(row[0])
                if isinstance(data, dict):
                    return data
        finally:
            conn.close()
    except Exception:
        return None
    return None


def put_cached_json(cache_key: str, payload: dict, cache_db_path=None):
    """Persist a JSON dictionary payload in the SQLite cache, suppressing write errors."""
    if not isinstance(payload, dict):
        return
    db_path = _resolve_cache_path(cache_db_path)
    try:
        _ensure_table(db_path)
        encoded = json.dumps(payload, ensure_ascii=False, allow_nan=False, separators=(",", ":"))
        conn = sqlite3.connect(db_path, timeout=5.0)
        try:
            conn.execute("PRAGMA busy_timeout=5000;")
            conn.execute(
                "INSERT OR REPLACE INTO llm_rag_cache (cache_key, payload) VALUES (?, ?);",
                (cache_key, encoded),
            )
            conn.commit()
        finally:
            conn.close()
    except Exception:
        pass


def build_cache_key(namespace: str, model_id: str, seed_text: str) -> str:
    """Compute a SHA-256 cache key from namespace, model identifier, and seed text."""
    material = f"{namespace}:{model_id}:{seed_text}"
    return hashlib.sha256(material.encode("utf-8")).hexdigest()


def call_rag_llm_json(
    namespace: str,
    seed_key: str,
    system_prompt: str,
    user_prompt: str,
    max_tokens: int = 800,
    temperature: float = 0.0,
    cache_db_path=None,
    chat_client=None,
    module: str = "chunking.text",
    validator=None,
):
    """Call configured cloud LLM expecting JSON output (thinking disabled) with WAL cache."""
    model_id = "injected"
    is_mock_client = chat_client is not None
    if chat_client is None:
        chain = get_model_chain(module, routed=False)
        if not any(model_configured(candidate) for candidate in chain):
            return None
        model_id = chain_fingerprint(module, routed=False)
    else:
        cands = getattr(chat_client, "candidates", ())
        if cands:
            model_id = str(getattr(cands[0], "model", "") or "injected")

    request_seed = json.dumps(
        {
            "seed": seed_key,
            "system": system_prompt,
            "user": user_prompt,
            "max_tokens": max_tokens,
            "temperature": temperature,
            "response_contract": 2,
        },
        ensure_ascii=False, allow_nan=False, sort_keys=True, separators=(",", ":"),
    )
    cache_key = build_cache_key(namespace, model_id, request_seed)
    cached = get_cached_json(cache_key, cache_db_path=cache_db_path)
    if cached is not None:
        if validator is None or validator(cached):
            return cached

    client = chat_client
    if client is None:
        try:
            client = FallbackChatClient(module)
        except Exception:
            return None

    messages = [
        {"role": "system", "content": system_prompt},
        {"role": "user", "content": user_prompt},
    ]

    effective_max = max(int(max_tokens or 0), 800)
    if is_mock_client:
        attempts = ({"temperature": temperature, "max_tokens": max_tokens},)
    else:
        attempts = (
            {
                "temperature": temperature,
                "max_tokens": effective_max,
                "extra_body": {"chat_template_kwargs": {"enable_thinking": False}},
            },
            {"temperature": temperature, "max_tokens": effective_max},
        )

    for extra_kwargs in attempts:
        try:
            resp = client.chat.completions.create(messages=messages, **extra_kwargs)
            raw_content = ""
            if resp and getattr(resp, "choices", None):
                choice = resp.choices[0]
                if getattr(choice, "finish_reason", None) not in (None, "stop"):
                    continue
                raw_content = choice.message.content
            parsed = extract_json_object(raw_content)
            if isinstance(parsed, dict) and (validator is None or validator(parsed)):
                put_cached_json(cache_key, parsed, cache_db_path=cache_db_path)
                return parsed
        except Exception:
            continue
    return None
