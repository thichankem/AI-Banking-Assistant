"""Coordinate cloud request pacing across chat, OCR and worker processes."""

from contextlib import closing
from hashlib import sha256
import math
from os import getpid
from pathlib import Path
import sqlite3
import threading
import time

from agent_banking.config.settings import settings

_RATE_CFG = settings.get("core.cloud_rate_limit")
_RATE_ENV = _RATE_CFG["env_var"]
_DEFAULT_RPM = float(_RATE_CFG["default_requests_per_minute"])
_DB_RELPATH = _RATE_CFG["database_relpath"]
_SQLITE_TIMEOUT = float(_RATE_CFG["sqlite_timeout_sec"])
_POLL_MIN_SLEEP = float(_RATE_CFG["poll_min_sleep_sec"])
_POLL_MAX_SLEEP = float(_RATE_CFG["poll_max_sleep_sec"])
_MAX_RETRY_DELAY = float(_RATE_CFG["max_retry_delay_sec"])
_ENDPOINT_SUFFIXES = tuple(_RATE_CFG["endpoint_suffixes"])
_MESSAGES = settings.prompt_data("core.messages.cloud_rate_limit")
_INIT_LOCK = threading.Lock()
_SLOT_LOCK = threading.Lock()
_MEMORY_LOCK = threading.Lock()
_INITIALIZED_DBS: set[tuple[str, int]] = set()
_MEMORY_NEXT_AT: dict[str, float] = {}


def _acquire_memory_slot(identity: str, interval: float) -> float:
    """Reserve the next process-local slot for identity or return seconds to sleep."""
    with _MEMORY_LOCK:
        now = time.time()
        due = min(_MEMORY_NEXT_AT.get(identity, now), now + interval)
        if due <= now:
            _MEMORY_NEXT_AT[identity] = now + interval
            return 0.0
        return min(_POLL_MAX_SLEEP, max(_POLL_MIN_SLEEP, due - now))


def _db_init_key(database: Path) -> tuple[str, int]:
    """Return the (resolved path, PID) key tracking schema initialization."""
    return (str(database.resolve()), getpid())


def _remove_corrupted_db(database: Path) -> None:
    """Delete a SQLite rate-limit database and its WAL/SHM sidecars if present."""
    for suffix in ("", "-wal", "-shm"):
        target = Path(str(database) + suffix)
        try:
            target.unlink(missing_ok=True)
        except OSError:
            pass


def _sqlite_primary_code(error: sqlite3.DatabaseError) -> int:
    """Extract the primary SQLite error code byte from a DatabaseError."""
    return getattr(error, "sqlite_errorcode", 0) & 0xff


_CORRUPTION_CODES = {sqlite3.SQLITE_CORRUPT, sqlite3.SQLITE_NOTADB}
_CONTENTION_CODES = {sqlite3.SQLITE_BUSY, sqlite3.SQLITE_LOCKED}
_IOERR_CODES = {sqlite3.SQLITE_IOERR}


def _ensure_db_initialized(database: Path) -> bool:
    """Initialize the WAL-mode cloud_slots table, returning True to fall back to in-memory pacing."""
    init_key = _db_init_key(database)
    if init_key in _INITIALIZED_DBS:
        return False
    with _INIT_LOCK:
        if init_key in _INITIALIZED_DBS:
            return False
        deadline = time.monotonic() + _SQLITE_TIMEOUT
        repaired = False
        while True:
            try:
                remaining = max(0.0, deadline - time.monotonic())
                with closing(sqlite3.connect(database, timeout=remaining)) as connection:
                    connection.execute("PRAGMA journal_mode=WAL;")
                    connection.execute("PRAGMA synchronous=NORMAL;")
                    connection.execute(
                        "CREATE TABLE IF NOT EXISTS cloud_slots (identity TEXT PRIMARY KEY, next_at REAL NOT NULL)"
                    )
                    connection.commit()
            except sqlite3.DatabaseError as exc:
                code = _sqlite_primary_code(exc)
                if code in (_CORRUPTION_CODES | _IOERR_CODES) and not repaired:
                    _remove_corrupted_db(database)
                    repaired = True
                    continue
                if code in _IOERR_CODES:
                    # Fall back to process-local rate pacing when shared mounts reject SQLite I/O.
                    return True
                remaining = deadline - time.monotonic()
                if code in _CONTENTION_CODES and remaining > 0:
                    time.sleep(min(_POLL_MIN_SLEEP, remaining))
                    continue
                raise
            _INITIALIZED_DBS.add(init_key)
            return False


def _default_database_path():
    """Resolve the cloud rate-limit SQLite path from env override or config default."""
    override = settings.env("ABANK_CLOUD_RATE_LIMIT_DB").strip()
    return settings.path(override or _DB_RELPATH)


def acquire_cloud_slot(model, endpoint, *, database=None):
    """Block until a shared rate-limit slot is available for the given model and endpoint."""
    configured_rate = settings.env(_RATE_ENV).strip()
    rate = _DEFAULT_RPM
    if configured_rate:
        rate = float(configured_rate)
    if not math.isfinite(rate) or rate < 0:
        raise ValueError(_MESSAGES["invalid_rate_error"])
    if rate == 0:
        return
    if database is None:
        database = _default_database_path()
    database = Path(database)
    database.parent.mkdir(parents=True, exist_ok=True)
    # Only a hash of provider identity is persisted; never store credentials.
    provider = endpoint
    for suffix in _ENDPOINT_SUFFIXES:
        provider = provider.removesuffix(suffix)
    provider = provider.rstrip("/")
    identity = sha256((provider + "\n" + model).encode("utf-8")).hexdigest()
    interval = 60 / rate
    use_memory = _ensure_db_initialized(database)
    recovered = False
    while True:
        sleep_for = 0.0
        if use_memory:
            sleep_for = _acquire_memory_slot(identity, interval)
            if sleep_for <= 0.0:
                return
            time.sleep(sleep_for)
            continue
        with _SLOT_LOCK:
            try:
                with closing(sqlite3.connect(database, timeout=_SQLITE_TIMEOUT)) as connection:
                    connection.execute("PRAGMA busy_timeout=5000;")
                    connection.execute("BEGIN IMMEDIATE")
                    row = connection.execute("SELECT next_at FROM cloud_slots WHERE identity=?", (identity,)).fetchone()
                    now = time.time()
                    due = now
                    if row:
                        due = min(row[0], now + interval)
                    if due <= now:
                        connection.execute("INSERT OR REPLACE INTO cloud_slots VALUES (?, ?)", (identity, now + interval))
                        connection.commit()
                        return
                    sleep_for = min(_POLL_MAX_SLEEP, max(_POLL_MIN_SLEEP, due - now))
            except sqlite3.DatabaseError as exc:
                code = _sqlite_primary_code(exc)
                if code in _CONTENTION_CODES:
                    sleep_for = _POLL_MIN_SLEEP
                elif not recovered and (
                    code in _CORRUPTION_CODES or code in _IOERR_CODES or str(exc) == "no such table: cloud_slots"
                ):
                    with _INIT_LOCK:
                        _INITIALIZED_DBS.discard(_db_init_key(database))
                    use_memory = _ensure_db_initialized(database)
                    recovered = True
                elif code in _IOERR_CODES:
                    use_memory = True
                else:
                    raise
        if sleep_for > 0.0:
            time.sleep(sleep_for)


def retry_delay(error, default):
    """Compute retry backoff using Retry-After metadata bounded by max_retry_delay_sec."""
    cause = getattr(error, "last_error", error)
    headers = getattr(getattr(cause, "response", None), "headers", {})
    value = headers.get("retry-after", getattr(cause, "retry_after", default))
    try:
        delay = float(value)
    except (ValueError, TypeError):
        return default
    if not math.isfinite(delay) or delay < 0:
        return default
    return min(_MAX_RETRY_DELAY, max(default, delay))
