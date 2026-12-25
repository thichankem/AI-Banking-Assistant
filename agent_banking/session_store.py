# -*- coding: utf-8 -*-
"""Persistent session history, title summarization, and debug trace storage."""

import json
from datetime import datetime, timezone
from threading import Lock, Thread
from uuid import uuid4

from agent_banking.config.settings import settings
from agent_banking.core.model_routing import apply_chat_options, ordered_candidates
from agent_banking.core.models import model_configured
from agent_banking.tracing.tracer import _sanitize_value, fingerprint

_AP_CFG = settings.section("core")["agent_pipeline"]
_MESSAGES = settings.prompt_data("core.pipeline.agent_pipeline")

_FILLER_PREFIXES = (
    "cho tôi hỏi về ", "cho tôi hỏi ", "cho mình hỏi về ", "cho mình hỏi ",
    "cho em hỏi về ", "cho em hỏi ", "cho hỏi về ", "cho hỏi ", "cho tôi biết ",
    "xin hỏi về ", "xin hỏi ", "tôi muốn tìm hiểu về ", "tôi muốn hỏi về ",
    "tôi muốn biết về ", "tôi muốn hỏi ", "tôi cần tìm hiểu về ", "tôi cần hỏi về ",
    "tôi cần hỏi ", "mình muốn tìm hiểu về ", "mình muốn hỏi về ", "mình muốn hỏi ",
    "bạn ơi cho hỏi ", "bạn ơi ", "trợ lý ơi ", "ad ơi ", "bạn hãy giúp tôi ",
    "bạn hãy ", "hãy giúp tôi ", "giúp tôi ", "làm ơn ", "vui lòng ", "hãy ",
)
_GREETINGS = frozenset({
    "xin chào", "chào", "chào bạn", "chào ad", "chào shop", "chào trợ lý",
    "hello", "hi", "hey", "alo", "good morning", "good afternoon", "good evening",
    "test", "ok",
})
_DEFAULT_TITLE = "Cuộc hội thoại mới"


def _utc_now_iso() -> str:
    """Return the current UTC timestamp as an ISO-8601 string."""
    return datetime.now(timezone.utc).isoformat()


def _bound_text(value: object, limit: int = 240) -> str:
    """Collapse whitespace and truncate text to at most limit characters."""
    clean = " ".join(str(value or "").split()).strip()
    if len(clean) <= limit:
        return clean
    if limit <= 3:
        return clean[:limit]
    return clean[:limit - 3] + "..."


def _parse_json(raw_txt: object, fallback):
    """Parse a JSON string, returning fallback on any parsing failure."""
    try:
        return json.loads(raw_txt or "")
    except Exception:
        return fallback


def _can_upgrade_title(existing_title: str, existing_source: str, is_greeting: bool, allow_upgrade: bool = True) -> bool:
    """Return True if an existing session title may be replaced by a newly derived title."""
    if not allow_upgrade or existing_source == "manual":
        return False
    if not existing_title or existing_title == _DEFAULT_TITLE or existing_source == "new":
        return True
    return existing_source == "auto_greeting" and not is_greeting


def _title_source_for(is_greeting: bool) -> str:
    """Return 'auto_greeting' for greeting-only titles, else 'auto'."""
    if is_greeting:
        return "auto_greeting"
    return "auto"


class SessionStore:
    """SQLite (or in-memory fallback) session history and debug trace persistence."""

    def __init__(self, pipeline):
        """Initialize locks, in-memory fallbacks, and title summarization state."""
        self.pipeline = pipeline
        self.lock = Lock()
        self.memory_sessions: dict[str, dict] = {}
        self.memory_debug_traces: dict[str, dict] = {}
        self._title_lock = Lock()
        self._pending_title_threads: dict[str, Thread] = {}
        self._title_summarizer = None

    def _conn(self):
        """Return the checkpointer SQLite connection, or None when running in memory."""
        return getattr(self.pipeline.graph.checkpointer, "conn", None)

    def _run_sqlite(self, fn):
        """Run a callable against the SQLite connection under store and checkpointer locks."""
        conn = self._conn()
        if conn is None:
            return None
        cp_lock = getattr(self.pipeline.graph.checkpointer, "lock", None)
        with self.lock:
            if cp_lock is not None:
                with cp_lock:
                    return fn(conn)
            return fn(conn)

    def ensure_tables(self) -> None:
        """Create session_meta, session_turns, and debug_traces schemas if absent."""
        def _init_tables(conn):
            """Create and migrate SQLite tables and indexes for sessions and traces."""
            conn.execute("""
                CREATE TABLE IF NOT EXISTS session_meta (
                    session_id TEXT PRIMARY KEY,
                    title TEXT NOT NULL,
                    pinned INTEGER NOT NULL DEFAULT 0,
                    created_at TEXT NOT NULL,
                    updated_at TEXT NOT NULL,
                    deleted INTEGER NOT NULL DEFAULT 0,
                    preview TEXT NOT NULL DEFAULT '',
                    message_count INTEGER NOT NULL DEFAULT 0,
                    status TEXT NOT NULL DEFAULT 'idle',
                    audit_status TEXT NOT NULL DEFAULT ''
                )
            """)
            existing_cols = {str(r[1]) for r in conn.execute("PRAGMA table_info(session_meta)").fetchall()}
            migrations = (
                ("preview", "TEXT NOT NULL DEFAULT ''"),
                ("message_count", "INTEGER NOT NULL DEFAULT 0"),
                ("status", "TEXT NOT NULL DEFAULT 'idle'"),
                ("audit_status", "TEXT NOT NULL DEFAULT ''"),
                ("title_source", "TEXT NOT NULL DEFAULT 'auto'"),
                ("traces_cleared", "INTEGER NOT NULL DEFAULT 0"),
            )
            for col_name, col_def in migrations:
                if col_name not in existing_cols:
                    conn.execute(f"ALTER TABLE session_meta ADD COLUMN {col_name} {col_def}")
            conn.execute("""
                CREATE TABLE IF NOT EXISTS session_turns (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    session_id TEXT NOT NULL,
                    user_query TEXT NOT NULL,
                    assistant_answer TEXT NOT NULL,
                    status TEXT NOT NULL,
                    audit_status TEXT NOT NULL,
                    intent TEXT NOT NULL,
                    trace_id TEXT NOT NULL,
                    turn_id TEXT NOT NULL,
                    latency_ms REAL NOT NULL DEFAULT 0,
                    citations_json TEXT NOT NULL DEFAULT '[]',
                    sources_json TEXT NOT NULL DEFAULT '[]',
                    images_json TEXT NOT NULL DEFAULT '[]',
                    plan_json TEXT NOT NULL DEFAULT '[]',
                    dag_json TEXT NOT NULL DEFAULT '{}',
                    interaction_json TEXT NOT NULL DEFAULT '{}',
                    visualization_json TEXT NOT NULL DEFAULT 'null',
                    follow_up_questions_json TEXT NOT NULL DEFAULT '[]',
                    created_at TEXT NOT NULL
                )
            """)
            turn_cols = {row[1] for row in conn.execute("PRAGMA table_info(session_turns)")}
            for col_name, col_def in (("visualization_json", "TEXT NOT NULL DEFAULT 'null'"), ("follow_up_questions_json", "TEXT NOT NULL DEFAULT '[]'")):
                if col_name not in turn_cols:
                    conn.execute(f"ALTER TABLE session_turns ADD COLUMN {col_name} {col_def}")
            conn.execute("CREATE INDEX IF NOT EXISTS idx_session_turns_sid ON session_turns(session_id)")
            conn.execute("""
                CREATE TABLE IF NOT EXISTS debug_traces (
                    trace_id TEXT PRIMARY KEY,
                    session_id TEXT NOT NULL DEFAULT '',
                    session_ref TEXT NOT NULL DEFAULT '',
                    turn_id TEXT NOT NULL DEFAULT '',
                    timestamp TEXT NOT NULL,
                    entrypoint TEXT NOT NULL DEFAULT 'chat',
                    outcome TEXT NOT NULL DEFAULT 'completed',
                    duration_ms REAL NOT NULL DEFAULT 0,
                    record_json TEXT NOT NULL
                )
            """)
            for idx_name, idx_col in (("idx_debug_traces_sref", "session_ref"), ("idx_debug_traces_sid", "session_id"), ("idx_debug_traces_ts", "timestamp")):
                conn.execute(f"CREATE INDEX IF NOT EXISTS {idx_name} ON debug_traces({idx_col})")
            conn.commit()

        try:
            self._run_sqlite(_init_tables)
        except Exception as err:
            print(f"[Session Store Init Error]: {type(err).__name__}")

    @staticmethod
    def extract_query_and_image_context(text: str) -> tuple[str, str]:
        """Split customer text from appended Cloud Vision extraction context."""
        raw = str(text or "")
        marker = "\n\n[Thông tin trích xuất từ ảnh đính kèm"
        image_context = ""
        if marker in raw:
            user_part, img_tail = raw.split(marker, 1)
            img_clean = img_tail.strip()
            for prefix in ("của khách hàng:", "của khách hàng", ":"):
                if img_clean.startswith(prefix):
                    img_clean = img_clean[len(prefix):].strip()
            if img_clean.endswith("]"):
                img_clean = img_clean[:-1].strip()
            if "Không thể trích xuất chi tiết từ ảnh" not in img_clean:
                image_context = " ".join(img_clean.split()).strip()
            raw = user_part
        return " ".join(raw.split()).strip(), image_context

    @staticmethod
    def is_greeting_only(text: str) -> bool:
        """Return True if the message is only a short conversational greeting."""
        clean = " ".join(str(text or "").split()).strip().lower()
        while clean and clean[-1] in ".!?,~":
            clean = clean[:-1].strip()
        return clean in _GREETINGS

    @staticmethod
    def _truncate_title_words(text: str, max_len: int = 58) -> str:
        """Truncate a title cleanly on a word boundary when longer than max_len."""
        clean = " ".join(str(text or "").split()).strip()
        if len(clean) <= max_len:
            return clean
        cutoff = clean[:max_len - 3].rstrip()
        last_space = cutoff.rfind(" ")
        if last_space >= 16:
            cutoff = cutoff[:last_space].rstrip()
        return cutoff + "..."

    @staticmethod
    def _capitalize_first(text: str) -> str:
        """Uppercase the first character of text while leaving the rest unchanged."""
        if not text:
            return ""
        return text[0].upper() + text[1:]

    @classmethod
    def derive_session_title(cls, text: str) -> str:
        """Build a concise fallback session title directly from the customer's question."""
        clean, image_context = cls.extract_query_and_image_context(text)
        default_img_prompt = str(_MESSAGES["attachment_default_query"])
        if not clean or clean == default_img_prompt:
            if image_context:
                return "Phân tích hình ảnh đính kèm"
            if not clean:
                return _DEFAULT_TITLE

        lowered = clean.lower()
        changed = True
        while changed:
            changed = False
            for prefix in _FILLER_PREFIXES:
                if lowered.startswith(prefix) and len(clean) > len(prefix) + 3:
                    clean = clean[len(prefix):].strip()
                    lowered = clean.lower()
                    changed = True
                    break

        while clean and clean[-1] in ".?!,;:-":
            clean = clean[:-1].strip()
        if not clean:
            return _DEFAULT_TITLE
        return cls._truncate_title_words(cls._capitalize_first(clean), max_len=58)

    def _sanitize_summarized_title(self, raw_title: str) -> str:
        """Strip reasoning tags, prefixes, quotes, and unsafe text from an LLM-generated title."""
        text = str(raw_title or "").strip()
        if "</think>" in text:
            text = text.split("</think>", 1)[1].strip()
        lines = [line.strip() for line in text.splitlines() if line.strip()]
        if len(lines) != 1:
            return ""
        candidate = lines[0]
        for label_prefix in ("Tiêu đề:", "tiêu đề:", "Title:", "title:", "Tóm tắt:", "tóm tắt:"):
            if candidate.startswith(label_prefix):
                candidate = candidate[len(label_prefix):].strip()
        while candidate and candidate[0] in "\"'`*«“‘[-•":
            candidate = candidate[1:].strip()
        while candidate and candidate[-1] in "\"'`*»”’].!?,:;":
            candidate = candidate[:-1].strip()
        candidate = " ".join(candidate.split()).strip()
        if (
            not candidate or len(candidate) > 58
            or candidate.casefold().startswith(("we need ", "we should ", "chúng ta cần ", "câu hỏi khách hàng:"))
        ):
            return ""
        runtime = getattr(self.pipeline, "runtime", None)
        if runtime is not None and hasattr(runtime, "guard_artifact"):
            guarded = runtime.guard_artifact(candidate)
            if not guarded:
                return ""
            candidate = guarded
        return self._truncate_title_words(self._capitalize_first(candidate), max_len=58)

    def _can_use_llm_title_summarizer(self) -> bool:
        """Return True when a custom summarizer or configured chat candidate is available."""
        if self._title_summarizer is not None:
            return True
        runtime = getattr(self.pipeline, "runtime", None)
        client = getattr(runtime, "client", None)
        if client is None or "create" in getattr(client, "__dict__", {}):
            return False
        candidates = getattr(client, "candidates", None) or []
        return any(model_configured(item) for item in candidates)

    def _summarize_session_title_with_llm(self, user_query: str) -> str:
        """Generate a concise session title using the custom summarizer or routed LLM client."""
        user_text, image_context = self.extract_query_and_image_context(user_query)
        if not user_text and not image_context:
            return ""
        prompt_parts = []
        if user_text:
            prompt_parts.append("Câu hỏi khách hàng: " + user_text[:500])
        if image_context:
            prompt_parts.append("Ngữ cảnh ảnh đính kèm: " + image_context[:300])
        user_prompt = "\n".join(prompt_parts)

        if self._title_summarizer is not None:
            try:
                return self._sanitize_summarized_title(self._title_summarizer(user_prompt))
            except Exception:
                return ""

        runtime = getattr(self.pipeline, "runtime", None)
        client = getattr(runtime, "client", None)
        if client is None:
            return ""
        title_temp = float(_AP_CFG["session_title_temperature"])
        title_max_tokens = int(_AP_CFG["session_title_max_tokens"])
        messages = [
            {"role": "system", "content": str(_MESSAGES["session_title_system"])},
            {"role": "user", "content": user_prompt},
        ]
        try:
            if getattr(client, "routed", False) is True:
                for candidate in ordered_candidates(client.candidates, prefer_deep=False):
                    if candidate.protocol != "chat":
                        continue
                    payload = {"messages": messages, "temperature": title_temp}
                    apply_chat_options(payload, candidate, title_max_tokens, sdk=True)
                    if candidate.send_temperature:
                        payload["temperature"] = title_temp
                    try:
                        resp = client.create(_candidate=candidate, **payload)
                        cleaned = self._sanitize_summarized_title(str(resp.choices[0].message.content or ""))
                        if cleaned:
                            return cleaned
                    except Exception:
                        continue
                return ""
            resp = client.create(
                model=getattr(runtime, "model", ""),
                messages=messages,
                temperature=title_temp,
                max_tokens=title_max_tokens,
            )
            return self._sanitize_summarized_title(str(resp.choices[0].message.content or ""))
        except Exception:
            return ""

    def _apply_summarized_title(self, session_id: str, expected_title: str, new_title: str, new_source: str) -> None:
        """Persist a summarized title only if the session was not manually renamed or deleted."""
        if not session_id or not new_title:
            return
        if self._conn() is None:
            with self.lock:
                mem = self.memory_sessions.get(session_id)
                if mem is None or mem.get("deleted") or mem.get("title_source") == "manual":
                    return
                if str(mem.get("title") or "") in ("", _DEFAULT_TITLE, expected_title):
                    mem["title"] = new_title
                    mem["title_source"] = new_source
            return

        def _update_title(db_conn):
            """Conditionally update session_meta title if it still matches expected_title."""
            row = db_conn.execute(
                "SELECT title, title_source, deleted FROM session_meta WHERE session_id = ?",
                (session_id,),
            ).fetchone()
            if row is None or int(row[2] or 0) == 1 or str(row[1] or "auto") == "manual":
                return
            if str(row[0] or "") in ("", _DEFAULT_TITLE, expected_title):
                db_conn.execute(
                    "UPDATE session_meta SET title = ?, title_source = ? WHERE session_id = ?",
                    (new_title, new_source, session_id),
                )
                db_conn.commit()

        try:
            self._run_sqlite(_update_title)
        except Exception:
            pass

    def _start_title_summarization(self, session_id: str, raw_query: str, expected_title: str, new_source: str) -> None:
        """Launch a daemon thread to summarize and apply a session title asynchronously."""
        def _worker():
            """Compute and apply the summarized title, then clear thread tracking."""
            try:
                summarized = self._summarize_session_title_with_llm(raw_query)
                if summarized and summarized != expected_title:
                    self._apply_summarized_title(session_id, expected_title, summarized, new_source)
            finally:
                with self._title_lock:
                    if self._pending_title_threads.get(session_id) is thread:
                        self._pending_title_threads.pop(session_id, None)

        thread = Thread(target=_worker, name="session-title-summary", daemon=True)
        with self._title_lock:
            self._pending_title_threads[session_id] = thread
        thread.start()

    def _wait_for_title_thread(self, session_id: str, timeout: float = 1.2) -> None:
        """Wait briefly for any in-flight title summarization thread for session_id."""
        with self._title_lock:
            thread = self._pending_title_threads.get(session_id)
        if thread is not None and thread.is_alive():
            thread.join(timeout=timeout)

    def _extract_checkpoint_info(self, thread_id: str) -> dict:
        """Extract messages, metadata, and pending interaction from the latest LangGraph checkpoint."""
        info = {
            "first_user_query": "", "last_assistant": "", "timestamp": "",
            "message_count": 0, "audit_status": "", "intent": "",
            "plan": [], "citations": [], "sources": [], "images": [],
            "messages": [], "interaction": None,
        }
        try:
            tup = self.pipeline.graph.checkpointer.get_tuple(self.pipeline._thread_config(thread_id))
            if tup is None or not isinstance(tup.checkpoint, dict):
                return info
            if isinstance(tup.checkpoint.get("ts"), str) and tup.checkpoint["ts"]:
                info["timestamp"] = tup.checkpoint["ts"]
            ch = tup.checkpoint.get("channel_values")
            if not isinstance(ch, dict):
                return info
            root = ch.get("__root__")
            if not isinstance(root, dict):
                root = ch
            history = root.get("chat_history")
            if not isinstance(history, list):
                history = []
            msgs = []
            for item in history:
                if not isinstance(item, dict):
                    continue
                role = str(item.get("role") or "")
                content = str(item.get("content") or "")
                if role in ("user", "assistant") and content:
                    if role == "user" and not info["first_user_query"]:
                        info["first_user_query"] = content
                    if role == "assistant":
                        info["last_assistant"] = content
                    msgs.append({"role": role, "content": content})

            last_q = str(root.get("user_query") or "").strip()
            last_a = str(root.get("final_answer") or "").strip()
            if last_q and not info["first_user_query"]:
                info["first_user_query"] = last_q

            if last_q:
                turn_meta = {
                    "citations": list(root.get("citations") or []),
                    "sources": list(root.get("sources") or []),
                    "images": list(root.get("images") or []),
                    "visualization": root.get("visualization"),
                    "follow_up_questions": list(root.get("follow_up_questions") or []),
                    "audit_status": str(root.get("audit_status") or "PASS"),
                    "intent": str(root.get("intent") or ""),
                }
                already = (
                    len(msgs) >= 2 and msgs[-1]["role"] == "assistant"
                    and (msgs[-2]["content"] == last_q or last_q.startswith(msgs[-2]["content"]) or (last_a and msgs[-1]["content"] == last_a))
                )
                if already:
                    msgs[-1].update(turn_meta)
                    if (root.get("visualization") or {}).get("filename"):
                        msgs[-1]["content"] = ""
                else:
                    msgs.append({"role": "user", "content": last_q})
                    if last_a:
                        info["last_assistant"] = last_a
                        msgs.append({"role": "assistant", "content": last_a, **turn_meta})

            info["messages"] = msgs
            info["message_count"] = len(msgs)
            info["audit_status"] = str(root.get("audit_status") or "")
            info["intent"] = str(root.get("intent") or "")
            info["plan"] = list(root.get("plan") or [])
            info["citations"] = list(root.get("citations") or [])
            info["sources"] = list(root.get("sources") or [])
            info["images"] = list(root.get("images") or [])
            if isinstance(root.get("interaction"), dict):
                info["interaction"] = root["interaction"]
        except Exception:
            pass
        return info

    @staticmethod
    def _is_automated_thread_id(thread_id: str) -> bool:
        """Return True for default, eval, e2e, or test checkpoint thread IDs."""
        lower = str(thread_id or "").strip().lower()
        if not lower or lower == "default_banking_session":
            return True
        return lower.startswith(("eval_", "e2e_", "test_", "test-"))

    def touch_session_on_turn_start(self, session_id: str, user_query: str) -> None:
        """Create or update session metadata at turn start and trigger background title summarization."""
        if not session_id:
            return
        clean_query = _bound_text(user_query or "", 2000)
        if not clean_query:
            return
        user_text, image_context = self.extract_query_and_image_context(clean_query)
        is_greeting = self.is_greeting_only(user_text) and not image_context
        derived_title = self.derive_session_title(clean_query)
        target_source = _title_source_for(is_greeting)
        preview_val = _bound_text(user_text or clean_query, 110) or "Đang xử lý yêu cầu..."
        now_iso = _utc_now_iso()
        should_summarize = False

        if self._conn() is None:
            with self.lock:
                mem = self.memory_sessions.get(session_id)
                if mem is None:
                    self.memory_sessions[session_id] = {
                        "session_id": session_id, "title": derived_title, "title_source": target_source,
                        "created_at": now_iso, "updated_at": now_iso, "deleted": False, "turns": [],
                    }
                    should_summarize = not is_greeting
                else:
                    if _can_upgrade_title(str(mem.get("title") or ""), str(mem.get("title_source") or "auto"), is_greeting):
                        mem["title"] = derived_title
                        mem["title_source"] = target_source
                        should_summarize = not is_greeting
                    mem["updated_at"] = now_iso
                    mem["deleted"] = False
            if should_summarize and self._can_use_llm_title_summarizer():
                self._start_title_summarization(session_id, clean_query, derived_title, target_source)
            return

        def _upsert_start(db_conn):
            """Insert or mark session_meta running and report whether to start LLM title summarization."""
            row = db_conn.execute(
                "SELECT title, title_source FROM session_meta WHERE session_id = ?",
                (session_id,),
            ).fetchone()
            start_llm = False
            if row is None:
                db_conn.execute(
                    """
                    INSERT INTO session_meta (
                        session_id, title, pinned, created_at, updated_at, deleted,
                        preview, message_count, status, audit_status, title_source
                    )
                    VALUES (?, ?, 0, ?, ?, 0, ?, 1, 'running', 'RUNNING', ?)
                    """,
                    (session_id, derived_title, now_iso, now_iso, preview_val, target_source),
                )
                start_llm = not is_greeting
            else:
                next_title = str(row[0] or "")
                next_source = str(row[1] or "auto")
                if _can_upgrade_title(next_title, next_source, is_greeting):
                    next_title = derived_title
                    next_source = target_source
                    start_llm = not is_greeting
                db_conn.execute(
                    """
                    UPDATE session_meta
                    SET title = ?, title_source = ?, updated_at = ?, deleted = 0,
                        preview = ?, status = 'running'
                    WHERE session_id = ?
                    """,
                    (next_title, next_source, now_iso, preview_val, session_id),
                )
            db_conn.commit()
            return start_llm

        try:
            should_summarize = bool(self._run_sqlite(_upsert_start))
        except Exception:
            should_summarize = False

        if should_summarize and self._can_use_llm_title_summarizer():
            self._start_title_summarization(session_id, clean_query, derived_title, target_source)

    def _sync_checkpoints_to_session_meta(self, specific_session_id: str = "") -> None:
        """Backfill session_meta entries for checkpoint threads missing from metadata."""
        if self._conn() is None:
            return
        target_sid = str(specific_session_id or "").strip()

        def _find_missing(db_conn):
            """Return checkpoint thread IDs not yet recorded in session_meta."""
            known = {str(row[0]) for row in db_conn.execute("SELECT session_id FROM session_meta").fetchall()}
            cp_threads = []
            try:
                if target_sid:
                    if target_sid not in known:
                        hit = db_conn.execute("SELECT 1 FROM checkpoints WHERE thread_id = ? LIMIT 1", (target_sid,)).fetchone()
                        if hit is not None:
                            cp_threads.append(target_sid)
                else:
                    rows = db_conn.execute(
                        "SELECT thread_id, MAX(rowid) AS max_rid FROM checkpoints GROUP BY thread_id ORDER BY max_rid DESC LIMIT 200"
                    ).fetchall()
                    for row in rows:
                        tid = str(row[0] or "").strip()
                        if tid and tid not in known and not self._is_automated_thread_id(tid):
                            cp_threads.append(tid)
            except Exception:
                pass
            return cp_threads

        missing_threads = self._run_sqlite(_find_missing) or []
        if not missing_threads:
            return

        to_insert = []
        now_iso = _utc_now_iso()
        for tid in missing_threads:
            cp_info = self._extract_checkpoint_info(tid)
            first_q = cp_info.get("first_user_query") or ""
            user_part, img_part = self.extract_query_and_image_context(first_q)
            cp_title_source = _title_source_for(self.is_greeting_only(user_part) and not img_part)
            ts = cp_info.get("timestamp") or now_iso
            preview = _bound_text(str(cp_info.get("last_assistant") or first_q), 110) or "Chưa có tin nhắn"
            msg_count = int(cp_info.get("message_count") or 0)
            cp_status = "idle"
            if cp_info.get("interaction") is not None:
                cp_status = "awaiting_input"
            elif msg_count > 0:
                cp_status = "completed"
            to_insert.append((
                tid, self.derive_session_title(first_q), 0, ts, ts, 0,
                preview, msg_count, cp_status, str(cp_info.get("audit_status") or ""), cp_title_source,
            ))

        def _insert_missing(db_conn):
            """Insert backfilled session_meta rows for threads that still exist in checkpoints."""
            for rec in to_insert:
                db_conn.execute(
                    """
                    INSERT OR IGNORE INTO session_meta (
                        session_id, title, pinned, created_at, updated_at, deleted,
                        preview, message_count, status, audit_status, title_source
                    )
                    SELECT ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?
                    WHERE EXISTS (SELECT 1 FROM checkpoints WHERE thread_id = ?)
                    """,
                    rec + (rec[0],),
                )
            db_conn.commit()

        self._run_sqlite(_insert_missing)

    def get_latest_session_dag(self, session_id: str) -> dict | None:
        """Return the most recent non-empty DAG telemetry dictionary stored for a session."""
        if not session_id:
            return None
        if self._conn() is None:
            mem = self.memory_sessions.get(session_id)
            if isinstance(mem, dict) and mem.get("turns"):
                dag = mem["turns"][-1].get("dag_telemetry")
                if isinstance(dag, dict) and dag:
                    return dag
            return None

        raw = self._run_sqlite(
            lambda db_conn: (
                db_conn.execute(
                    "SELECT dag_json FROM session_turns WHERE session_id = ? ORDER BY id DESC LIMIT 1",
                    (session_id,),
                ).fetchone() or ("",)
            )[0]
        )
        if raw:
            parsed = _parse_json(raw, None)
            if isinstance(parsed, dict) and parsed:
                return parsed
        return None

    @staticmethod
    def _trace_filter(session_ref: str | None, session_id: str | None) -> tuple[str, str]:
        """Normalize session_ref and session_id, computing a fingerprint when session_ref is absent."""
        eff_ref = str(session_ref or "").strip()
        if not eff_ref and session_id:
            eff_ref = str(fingerprint(session_id) or "")
        return eff_ref, str(session_id or "").strip()

    @staticmethod
    def _trace_where(eff_ref: str, clean_sid: str) -> tuple[str, tuple]:
        """Build the parameterized SQL WHERE clause matching a trace by session_ref or session_id."""
        if eff_ref and clean_sid:
            return "session_ref = ? OR session_id = ?", (eff_ref, clean_sid)
        return "session_ref = ?", (eff_ref,)

    def save_debug_trace_record(self, record: dict, session_id: str = "") -> None:
        """Sanitize and upsert a debug trace record in SQLite or in-memory storage."""
        if not isinstance(record, dict):
            return
        trace_id = str(record.get("trace_id") or "").strip()
        if not trace_id:
            return
        safe_record = _sanitize_value(dict(record))
        sref = str(safe_record.get("session_ref") or "").strip()
        if not sref and session_id:
            sref = str(fingerprint(session_id) or "")
            safe_record["session_ref"] = sref
        ts_val = str(safe_record.get("timestamp") or _utc_now_iso())
        safe_record["timestamp"] = ts_val

        if self._conn() is None:
            with self.lock:
                self.memory_debug_traces[trace_id] = safe_record
                if session_id and session_id in self.memory_sessions:
                    self.memory_sessions[session_id]["traces_cleared"] = False
            return

        rec_json = json.dumps(safe_record, ensure_ascii=False)
        params = (
            trace_id,
            str(session_id or ""),
            sref,
            str(safe_record.get("turn_id") or ""),
            ts_val,
            str(safe_record.get("entrypoint") or "chat"),
            str(safe_record.get("outcome") or "completed"),
            float(safe_record.get("duration_ms") or 0.0),
            rec_json,
        )

        def _upsert_trace(db_conn):
            """Upsert a debug_traces row and clear the session's traces_cleared flag."""
            db_conn.execute(
                """
                INSERT INTO debug_traces (
                    trace_id, session_id, session_ref, turn_id,
                    timestamp, entrypoint, outcome, duration_ms, record_json
                )
                VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)
                ON CONFLICT(trace_id) DO UPDATE SET
                    session_id = CASE WHEN excluded.session_id != '' THEN excluded.session_id ELSE debug_traces.session_id END,
                    session_ref = CASE WHEN excluded.session_ref != '' THEN excluded.session_ref ELSE debug_traces.session_ref END,
                    turn_id = CASE WHEN excluded.turn_id != '' THEN excluded.turn_id ELSE debug_traces.turn_id END,
                    timestamp = excluded.timestamp,
                    entrypoint = excluded.entrypoint,
                    outcome = excluded.outcome,
                    duration_ms = excluded.duration_ms,
                    record_json = excluded.record_json
                """,
                params,
            )
            if session_id:
                db_conn.execute("UPDATE session_meta SET traces_cleared = 0 WHERE session_id = ?", (session_id,))
            db_conn.commit()

        try:
            self._run_sqlite(_upsert_trace)
        except Exception as err:
            print(f"[Debug Trace Save Error]: {type(err).__name__}")

    def list_persisted_debug_traces(
        self,
        session_ref: str | None = None,
        session_id: str | None = None,
        scope: str = "session",
        limit: int = 100,
    ) -> list[dict]:
        """Return persisted debug trace records ordered newest-first for a session or globally."""
        clean_scope = str(scope or "session").strip().lower()
        bounded_limit = max(1, min(int(limit), 500))
        eff_ref, clean_sid = self._trace_filter(session_ref, session_id)

        if self._conn() is None:
            with self.lock:
                items = list(self.memory_debug_traces.values())
            filtered = []
            for rec in items:
                if clean_scope == "session" and (not eff_ref or rec.get("session_ref") != eff_ref):
                    continue
                filtered.append(dict(rec))
            filtered.sort(key=lambda r: str(r.get("timestamp") or ""), reverse=True)
            return filtered[:bounded_limit]

        def _query_traces(db_conn):
            """Select persisted debug trace JSON payloads matching scope and limit."""
            if clean_scope == "session":
                if not eff_ref and not clean_sid:
                    return []
                where, params = self._trace_where(eff_ref, clean_sid)
                return db_conn.execute(
                    f"SELECT record_json FROM debug_traces WHERE {where} ORDER BY timestamp DESC, rowid DESC LIMIT ?",
                    params + (bounded_limit,),
                ).fetchall()
            return db_conn.execute(
                "SELECT record_json FROM debug_traces ORDER BY timestamp DESC, rowid DESC LIMIT ?",
                (bounded_limit,),
            ).fetchall()

        rows = self._run_sqlite(_query_traces) or []
        out = []
        for row in rows:
            parsed = _parse_json(row[0], None)
            if isinstance(parsed, dict) and parsed.get("trace_id"):
                out.append(parsed)
        return out

    def count_persisted_debug_traces(
        self,
        session_ref: str | None = None,
        session_id: str | None = None,
        scope: str = "session",
    ) -> int:
        """Count persisted debug trace records matching the requested scope."""
        clean_scope = str(scope or "session").strip().lower()
        eff_ref, clean_sid = self._trace_filter(session_ref, session_id)

        if self._conn() is None:
            with self.lock:
                items = list(self.memory_debug_traces.values())
            if clean_scope == "session":
                if not eff_ref:
                    return 0
                return sum(1 for r in items if r.get("session_ref") == eff_ref)
            return len(items)

        def _count_rows(db_conn):
            """Count debug_traces rows matching the requested scope filter."""
            if clean_scope == "session":
                if not eff_ref and not clean_sid:
                    return 0
                where, params = self._trace_where(eff_ref, clean_sid)
                row = db_conn.execute(f"SELECT COUNT(*) FROM debug_traces WHERE {where}", params).fetchone()
            else:
                row = db_conn.execute("SELECT COUNT(*) FROM debug_traces").fetchone()
            if row:
                return int(row[0] or 0)
            return 0

        return int(self._run_sqlite(_count_rows) or 0)

    def get_persisted_debug_trace(self, trace_id: str) -> dict | None:
        """Fetch and deserialize a single persisted debug trace by trace_id."""
        key = str(trace_id or "").strip()
        if not key:
            return None
        if self._conn() is None:
            with self.lock:
                rec = self.memory_debug_traces.get(key)
                if isinstance(rec, dict):
                    return dict(rec)
                return None
        raw = self._run_sqlite(
            lambda db_conn: (db_conn.execute("SELECT record_json FROM debug_traces WHERE trace_id = ?", (key,)).fetchone() or ("",))[0]
        )
        if raw:
            parsed = _parse_json(raw, None)
            if isinstance(parsed, dict):
                return parsed
        return None

    def clear_persisted_debug_traces(
        self,
        session_ref: str | None = None,
        session_id: str | None = None,
        exclude_trace_ids: set[str] | None = None,
    ) -> int:
        """Delete persisted debug traces for a session or globally, returning non-excluded deletions."""
        excluded = set()
        if exclude_trace_ids is not None:
            excluded = {str(x) for x in exclude_trace_ids}
        eff_ref, clean_sid = self._trace_filter(session_ref, session_id)

        if self._conn() is None:
            with self.lock:
                extra_count = 0
                if not eff_ref and not clean_sid:
                    extra_count = sum(1 for tid in self.memory_debug_traces if tid not in excluded)
                    self.memory_debug_traces.clear()
                    for mem in self.memory_sessions.values():
                        mem["traces_cleared"] = True
                else:
                    for tid in list(self.memory_debug_traces.keys()):
                        if self.memory_debug_traces[tid].get("session_ref") == eff_ref:
                            if tid not in excluded:
                                extra_count += 1
                            self.memory_debug_traces.pop(tid, None)
                    for sid_k, mem in self.memory_sessions.items():
                        if sid_k == clean_sid or (eff_ref and fingerprint(sid_k) == eff_ref):
                            mem["traces_cleared"] = True
                return extra_count

        def _clear_rows(db_conn):
            """Delete matching debug_traces rows and mark session_meta.traces_cleared."""
            if not eff_ref and not clean_sid:
                rows = db_conn.execute("SELECT trace_id FROM debug_traces").fetchall()
                db_conn.execute("DELETE FROM debug_traces")
                db_conn.execute("UPDATE session_meta SET traces_cleared = 1")
            else:
                where, params = self._trace_where(eff_ref, clean_sid)
                rows = db_conn.execute(f"SELECT trace_id FROM debug_traces WHERE {where}", params).fetchall()
                db_conn.execute(f"DELETE FROM debug_traces WHERE {where}", params)
                if clean_sid:
                    db_conn.execute("UPDATE session_meta SET traces_cleared = 1 WHERE session_id = ?", (clean_sid,))
                elif eff_ref:
                    for ms in db_conn.execute("SELECT session_id FROM session_meta").fetchall():
                        if fingerprint(str(ms[0])) == eff_ref:
                            db_conn.execute("UPDATE session_meta SET traces_cleared = 1 WHERE session_id = ?", (str(ms[0]),))
            db_conn.commit()
            return sum(1 for r in rows if r[0] and str(r[0]) not in excluded)

        return int(self._run_sqlite(_clear_rows) or 0)

    def record_session_turn(
        self,
        session_id: str,
        user_query: str,
        result_payload: dict,
        trace_id: str = "",
        turn_id: str = "",
        allow_title_upgrade: bool = True,
    ) -> str:
        """Persist a completed or interrupted session turn and return the resolved session title."""
        if not session_id or not isinstance(result_payload, dict):
            return ""
        self._wait_for_title_thread(session_id, timeout=1.2)
        now_iso = _utc_now_iso()
        clean_query = _bound_text(user_query or "", 2000)
        user_text, image_context = self.extract_query_and_image_context(clean_query)
        is_greeting = self.is_greeting_only(user_text) and not image_context
        derived_title = self.derive_session_title(clean_query)
        target_source = _title_source_for(is_greeting)

        status_val = str(result_payload.get("status") or "completed")
        raw_audit = result_payload.get("audit_status")
        if raw_audit:
            audit_val = str(raw_audit)
        elif status_val == "awaiting_input":
            audit_val = "AWAITING_INPUT"
        else:
            audit_val = "PASS"
        intent_val = str(result_payload.get("intent") or "")
        effective_trace = str(trace_id or result_payload.get("trace_id") or "").strip() or uuid4().hex
        effective_turn = str(turn_id or result_payload.get("turn_id") or effective_trace)
        latency_val = float(result_payload.get("latency_ms") or 0.0)

        interaction_obj = result_payload.get("interaction")
        if not isinstance(interaction_obj, dict):
            interaction_obj = {}
        assistant_text = str(result_payload.get("answer") or "") or str(interaction_obj.get("message") or "")
        citations_val = list(result_payload.get("citations") or [])
        sources_val = list(result_payload.get("sources") or [])
        images_val = list(result_payload.get("images") or [])
        visualization = None
        if audit_val == "PASS":
            visualization = result_payload.get("visualization")
        follow_ups = []
        if audit_val == "PASS" and status_val == "completed":
            follow_ups = result_payload.get("follow_up_questions", [])
        plan_val = list(result_payload.get("plan") or [])
        dag_val = result_payload.get("dag_telemetry")
        if not isinstance(dag_val, dict):
            dag_val = {}

        if self._conn() is None:
            resolved_title = derived_title
            with self.lock:
                mem = self.memory_sessions.get(session_id)
                if mem is None:
                    mem = {
                        "session_id": session_id, "title": derived_title, "title_source": target_source,
                        "created_at": now_iso, "updated_at": now_iso, "deleted": False, "turns": [],
                    }
                    self.memory_sessions[session_id] = mem
                else:
                    if allow_title_upgrade and clean_query and _can_upgrade_title(
                        str(mem.get("title") or ""), str(mem.get("title_source") or "auto"), is_greeting
                    ):
                        mem["title"] = derived_title
                        mem["title_source"] = target_source
                    resolved_title = str(mem.get("title") or derived_title)
                    mem["updated_at"] = now_iso
                    mem["deleted"] = False
                    mem["traces_cleared"] = False
                mem["turns"].append({
                    "user_query": clean_query, "assistant_answer": assistant_text, "status": status_val,
                    "audit_status": audit_val, "intent": intent_val, "trace_id": effective_trace,
                    "turn_id": effective_turn, "latency_ms": latency_val, "citations": citations_val,
                    "sources": sources_val, "images": images_val, "visualization": visualization,
                    "follow_up_questions": follow_ups, "plan": plan_val, "dag_telemetry": dag_val,
                    "interaction": interaction_obj, "created_at": now_iso,
                })
            return resolved_title

        def _write_turn(db_conn):
            """Upsert session_meta counters and insert the session_turns row."""
            preview_val = _bound_text(assistant_text or user_text or clean_query, 110) or "Chưa có tin nhắn"
            added_msgs = int(bool(clean_query)) + int(bool(assistant_text))
            row = db_conn.execute(
                "SELECT title, created_at, message_count, title_source FROM session_meta WHERE session_id = ?",
                (session_id,),
            ).fetchone()
            if row is None:
                next_title = derived_title
                db_conn.execute(
                    """
                    INSERT INTO session_meta (
                        session_id, title, pinned, created_at, updated_at, deleted,
                        preview, message_count, status, audit_status, title_source, traces_cleared
                    )
                    VALUES (?, ?, 0, ?, ?, 0, ?, ?, ?, ?, ?, 0)
                    """,
                    (session_id, next_title, now_iso, now_iso, preview_val, added_msgs, status_val, audit_val, target_source),
                )
            else:
                next_title = str(row[0] or "")
                next_source = str(row[3] or "auto")
                if allow_title_upgrade and clean_query and _can_upgrade_title(next_title, next_source, is_greeting):
                    next_title = derived_title
                    next_source = target_source
                next_count = int(row[2] or 0) + added_msgs
                db_conn.execute(
                    """
                    UPDATE session_meta
                    SET title = ?, title_source = ?, updated_at = ?, deleted = 0,
                        preview = ?, message_count = ?, status = ?, audit_status = ?, traces_cleared = 0
                    WHERE session_id = ?
                    """,
                    (next_title, next_source, now_iso, preview_val, next_count, status_val, audit_val, session_id),
                )
            db_conn.execute(
                """
                INSERT INTO session_turns (
                    session_id, user_query, assistant_answer, status, audit_status, intent,
                    trace_id, turn_id, latency_ms, citations_json, sources_json, images_json,
                    plan_json, dag_json, interaction_json, created_at, visualization_json, follow_up_questions_json
                )
                VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    session_id, clean_query, assistant_text, status_val, audit_val, intent_val,
                    effective_trace, effective_turn, latency_val,
                    json.dumps(citations_val, ensure_ascii=False), json.dumps(sources_val, ensure_ascii=False),
                    json.dumps(images_val, ensure_ascii=False), json.dumps(plan_val, ensure_ascii=False),
                    json.dumps(dag_val, ensure_ascii=False), json.dumps(interaction_obj, ensure_ascii=False),
                    now_iso, json.dumps(visualization, ensure_ascii=False), json.dumps(follow_ups, ensure_ascii=False),
                ),
            )
            db_conn.commit()
            return next_title

        try:
            saved_title = self._run_sqlite(_write_turn)
            if saved_title:
                return str(saved_title)
        except Exception as err:
            print(f"[Session Turn Save Error]: {type(err).__name__}")
        return derived_title

    def record_resume_turn(
        self,
        session_id: str,
        pending_question: str,
        human_reply_label: str,
        result_payload: dict,
        trace_id: str = "",
        turn_id: str = "",
    ) -> None:
        """Mark the prior awaiting_input turn as resumed and append the resumed turn payload."""
        if self._conn() is None:
            with self.lock:
                mem = self.memory_sessions.get(session_id)
                if mem and mem.get("turns"):
                    last_t = mem["turns"][-1]
                    if last_t.get("status") == "awaiting_input":
                        last_t["status"] = "resumed"
                        if pending_question and not last_t.get("assistant_answer"):
                            last_t["assistant_answer"] = pending_question
        else:
            def _mark_resumed(db_conn):
                """Transition the latest awaiting_input turn row for session_id to resumed."""
                row = db_conn.execute(
                    "SELECT id, assistant_answer FROM session_turns WHERE session_id = ? AND status = 'awaiting_input' ORDER BY id DESC LIMIT 1",
                    (session_id,),
                ).fetchone()
                if row is not None:
                    ans = str(row[1] or "") or pending_question
                    db_conn.execute("UPDATE session_turns SET status = 'resumed', assistant_answer = ? WHERE id = ?", (ans, int(row[0])))
                    db_conn.commit()
            try:
                self._run_sqlite(_mark_resumed)
            except Exception:
                pass
        self.record_session_turn(
            session_id,
            human_reply_label or "[Phản hồi lựa chọn]",
            result_payload,
            trace_id=trace_id,
            turn_id=turn_id,
            allow_title_upgrade=False,
        )

    @staticmethod
    def _build_session_summary_item(meta: dict, turns: list, cp_info: dict | None = None) -> dict:
        """Build a session list summary dict from metadata, turns, or checkpoint fallback info."""
        title = str(meta.get("title") or "").strip() or _DEFAULT_TITLE
        preview = ""
        msg_count = 0
        status_val = "idle"
        audit_val = ""
        if turns:
            msg_count = sum(int(bool(t.get("user_query"))) + int(bool(t.get("assistant_answer"))) for t in turns)
            last_turn = turns[-1]
            status_val = str(last_turn.get("status") or "completed")
            audit_val = str(last_turn.get("audit_status") or "")
            preview = _bound_text(str(last_turn.get("assistant_answer") or last_turn.get("user_query") or ""), 110)
        elif cp_info is not None and cp_info.get("message_count", 0) > 0:
            msg_count = int(cp_info["message_count"])
            audit_val = str(cp_info.get("audit_status") or "")
            if cp_info.get("interaction") is not None:
                status_val = "awaiting_input"
            else:
                status_val = "completed"
            preview = _bound_text(str(cp_info.get("last_assistant") or cp_info.get("first_user_query") or ""), 110)
        return {
            "session_id": str(meta["session_id"]),
            "title": title,
            "created_at": str(meta.get("created_at") or ""),
            "updated_at": str(meta.get("updated_at") or ""),
            "message_count": msg_count,
            "preview": preview or "Chưa có tin nhắn",
            "status": status_val,
            "audit_status": audit_val,
        }

    def list_sessions(self, search_query: str = "", limit: int = 100, *, session_prefix: str = "") -> dict:
        """List non-deleted sessions filtered by optional search query and account prefix."""
        self._sync_checkpoints_to_session_meta()
        q_lower = str(search_query or "").strip().lower()
        bounded_limit = max(1, min(int(limit), 500))
        from agent_banking.core.workspace_access import ACCOUNT_SESSION_PREFIX

        match = " NOT GLOB "
        pattern = ACCOUNT_SESSION_PREFIX + "*"
        if session_prefix:
            match = " GLOB "
            pattern = session_prefix + "*"

        if self._conn() is None:
            with self.lock:
                raw_items = [
                    dict(rec)
                    for sid, rec in self.memory_sessions.items()
                    if not rec.get("deleted")
                    and (not session_prefix or sid.startswith(session_prefix))
                    and (session_prefix or not sid.startswith(ACCOUNT_SESSION_PREFIX))
                ]
            summaries = []
            for mem in raw_items:
                turns = list(mem.get("turns") or [])
                item = self._build_session_summary_item(mem, turns)
                if q_lower:
                    parts = [item["title"], item["preview"], item["session_id"].removeprefix(session_prefix)]
                    for t in turns:
                        parts.extend((str(t.get("user_query") or ""), str(t.get("assistant_answer") or "")))
                    if q_lower not in " ".join(parts).lower():
                        continue
                summaries.append(item)
        else:
            def _fetch_all(db_conn):
                """Query active session_meta rows and optional turn text for search filtering."""
                meta_rows = db_conn.execute(
                    f"SELECT session_id, title, created_at, updated_at, preview, message_count, status, audit_status FROM session_meta WHERE deleted = 0 AND session_id {match} ?",
                    (pattern,),
                ).fetchall()
                turn_rows = []
                if q_lower:
                    turn_rows = db_conn.execute(
                        f"SELECT session_id, user_query, assistant_answer FROM session_turns WHERE session_id {match} ? ORDER BY id ASC",
                        (pattern,),
                    ).fetchall()
                return meta_rows, turn_rows

            meta_rows, turn_rows = self._run_sqlite(_fetch_all) or ([], [])
            turns_text: dict[str, list[str]] = {}
            for tr in turn_rows:
                turns_text.setdefault(str(tr[0]), []).extend((str(tr[1] or ""), str(tr[2] or "")))
            summaries = []
            for mr in meta_rows:
                sid = str(mr[0])
                item = {
                    "session_id": sid,
                    "title": str(mr[1] or "").strip() or _DEFAULT_TITLE,
                    "created_at": str(mr[2] or ""),
                    "updated_at": str(mr[3] or ""),
                    "message_count": int(mr[5] or 0),
                    "preview": str(mr[4] or "").strip() or "Chưa có tin nhắn",
                    "status": str(mr[6] or "idle"),
                    "audit_status": str(mr[7] or ""),
                }
                if q_lower:
                    parts = [item["title"], item["preview"], sid.removeprefix(session_prefix), *turns_text.get(sid, ())]
                    if q_lower not in " ".join(parts).lower():
                        continue
                summaries.append(item)

        summaries.sort(key=lambda e: e.get("updated_at") or "", reverse=True)
        return {"total": len(summaries), "sessions": summaries[:bounded_limit]}

    def get_session_detail(self, session_id: str) -> dict | None:
        """Load full session metadata, ordered messages, pending interaction, plan, and latest DAG."""
        if not session_id:
            return None
        self._sync_checkpoints_to_session_meta(specific_session_id=session_id)
        meta_dict = None
        turns = []

        if self._conn() is None:
            with self.lock:
                mem = self.memory_sessions.get(session_id)
                if mem and not mem.get("deleted"):
                    meta_dict = {
                        "session_id": session_id,
                        "title": mem.get("title") or _DEFAULT_TITLE,
                        "created_at": mem.get("created_at") or "",
                        "updated_at": mem.get("updated_at") or "",
                    }
                    turns = list(mem.get("turns") or [])
        else:
            def _fetch_one(db_conn):
                """Load session_meta and ordered session_turns rows for a single session."""
                m_row = db_conn.execute(
                    "SELECT session_id, title, created_at, updated_at, deleted FROM session_meta WHERE session_id = ?",
                    (session_id,),
                ).fetchone()
                t_rows = db_conn.execute(
                    """
                    SELECT user_query, assistant_answer, status, audit_status, intent,
                           trace_id, turn_id, latency_ms, citations_json, sources_json,
                           images_json, plan_json, dag_json, interaction_json, created_at,
                           visualization_json, follow_up_questions_json
                    FROM session_turns WHERE session_id = ? ORDER BY id ASC
                    """,
                    (session_id,),
                ).fetchall()
                return m_row, t_rows

            m_row, t_rows = self._run_sqlite(_fetch_one) or (None, [])
            if m_row is not None:
                if int(m_row[4] or 0) == 1:
                    return None
                meta_dict = {
                    "session_id": str(m_row[0]),
                    "title": str(m_row[1] or _DEFAULT_TITLE),
                    "created_at": str(m_row[2] or ""),
                    "updated_at": str(m_row[3] or ""),
                }
            for tr in t_rows:
                turns.append({
                    "user_query": str(tr[0] or ""), "assistant_answer": str(tr[1] or ""),
                    "status": str(tr[2] or ""), "audit_status": str(tr[3] or ""),
                    "intent": str(tr[4] or ""), "trace_id": str(tr[5] or ""),
                    "turn_id": str(tr[6] or ""), "latency_ms": float(tr[7] or 0.0),
                    "citations": _parse_json(tr[8], []), "sources": _parse_json(tr[9], []),
                    "images": _parse_json(tr[10], []), "plan": _parse_json(tr[11], []),
                    "dag_telemetry": _parse_json(tr[12], {}), "interaction": _parse_json(tr[13], {}),
                    "created_at": str(tr[14] or ""), "visualization": _parse_json(tr[15], None),
                    "follow_up_questions": _parse_json(tr[16], []),
                })

        snapshot = None
        try:
            with self.pipeline._session_lock(session_id):
                snapshot = self.pipeline.graph.get_state(self.pipeline._thread_config(session_id))
        except Exception:
            snapshot = None

        cp_info = self._extract_checkpoint_info(session_id)
        if meta_dict is None:
            if not turns and cp_info.get("message_count", 0) == 0:
                return None
            ts_fb = cp_info.get("timestamp") or _utc_now_iso()
            meta_dict = {
                "session_id": session_id,
                "title": self.derive_session_title(cp_info.get("first_user_query") or ""),
                "created_at": ts_fb,
                "updated_at": ts_fb,
            }

        pending_interaction = None
        active_plan = cp_info.get("plan") or []
        if snapshot is not None:
            if getattr(snapshot, "interrupts", None):
                pending_interaction = snapshot.interrupts[0].value
            if isinstance(getattr(snapshot, "values", None), dict) and snapshot.values.get("plan"):
                active_plan = list(snapshot.values.get("plan") or [])

        messages = []
        latest_dag = None
        if turns:
            for idx, t in enumerate(turns):
                is_last = idx == len(turns) - 1
                if t.get("user_query"):
                    messages.append({"role": "user", "content": t["user_query"]})
                is_pending = is_last and pending_interaction is not None and t.get("status") == "awaiting_input"
                if not is_pending and (t.get("assistant_answer") or t.get("visualization")):
                    messages.append({
                        "role": "assistant", "content": t["assistant_answer"],
                        "citations": list(t.get("citations") or []), "sources": list(t.get("sources") or []),
                        "images": list(t.get("images") or []), "visualization": t.get("visualization"),
                        "follow_up_questions": list(t.get("follow_up_questions") or []),
                        "trace_id": t.get("trace_id") or "", "turn_id": t.get("turn_id") or "",
                        "audit_status": t.get("audit_status") or "PASS",
                        "latency_ms": float(t.get("latency_ms") or 0.0),
                        "dag_telemetry": t.get("dag_telemetry") or None,
                    })
                if isinstance(t.get("dag_telemetry"), dict) and t["dag_telemetry"]:
                    latest_dag = t["dag_telemetry"]
                if t.get("plan"):
                    active_plan = list(t["plan"])
        else:
            cp_msgs = list(cp_info.get("messages") or [])
            if pending_interaction is not None and cp_msgs and cp_msgs[-1].get("role") == "assistant":
                cp_msgs.pop()
            messages = cp_msgs
            if snapshot is not None and isinstance(getattr(snapshot, "values", None), dict) and snapshot.values:
                latest_dag = self.pipeline._build_dag_from_run_and_state(
                    None, snapshot.values, 0.0, paused=pending_interaction is not None
                )

        summary_item = self._build_session_summary_item(meta_dict, turns, cp_info=cp_info)
        status_out = "idle"
        if pending_interaction is not None:
            status_out = "awaiting_input"
        elif messages:
            status_out = summary_item.get("status") or "completed"

        latest_trace_id = ""
        for msg in reversed(messages):
            if msg.get("role") == "assistant" and msg.get("trace_id"):
                latest_trace_id = str(msg["trace_id"])
                break
        if messages or pending_interaction is not None:
            persisted = self.list_persisted_debug_traces(session_id=session_id, scope="session", limit=max(10, len(messages)))
            if persisted:
                if not latest_trace_id:
                    latest_trace_id = str(persisted[0].get("trace_id") or "")
                ordered = list(reversed(persisted))
                assistant_msgs = [m for m in messages if m.get("role") == "assistant"]
                for idx, a_msg in enumerate(assistant_msgs):
                    if not a_msg.get("trace_id") and idx < len(ordered):
                        a_msg["trace_id"] = str(ordered[idx].get("trace_id") or "")

        return {
            **summary_item,
            "status": status_out,
            "messages": messages,
            "interaction": pending_interaction,
            "plan": active_plan,
            "dag_telemetry": latest_dag,
            "latest_trace_id": latest_trace_id,
        }

    def create_session(self, session_id: str | None = None, title: str = "") -> dict:
        """Create a new session metadata entry or return the existing active entry."""
        sid = str(session_id or "").strip() or uuid4().hex
        clean_title = " ".join(str(title or "").split()).strip()
        if not clean_title or clean_title == _DEFAULT_TITLE:
            clean_title = _DEFAULT_TITLE
            initial_source = "new"
        else:
            if len(clean_title) > 64:
                clean_title = clean_title[:61] + "..."
            initial_source = "manual"
        now_iso = _utc_now_iso()

        if self._conn() is None:
            with self.lock:
                existing = self.memory_sessions.get(sid)
                if existing is None or existing.get("deleted"):
                    existing = {
                        "session_id": sid, "title": clean_title, "title_source": initial_source,
                        "created_at": now_iso, "updated_at": now_iso, "deleted": False, "turns": [],
                    }
                    self.memory_sessions[sid] = existing
                return self._build_session_summary_item(existing, existing.get("turns") or [])

        def _create_or_get(db_conn):
            """Insert a fresh session_meta row if absent or deleted, else return existing metadata."""
            row = db_conn.execute(
                "SELECT session_id, title, created_at, updated_at, deleted, preview, message_count, status, audit_status FROM session_meta WHERE session_id = ?",
                (sid,),
            ).fetchone()
            if row is None or int(row[4] or 0) == 1:
                db_conn.execute(
                    """
                    INSERT OR REPLACE INTO session_meta (
                        session_id, title, pinned, created_at, updated_at, deleted,
                        preview, message_count, status, audit_status, title_source
                    )
                    VALUES (?, ?, 0, ?, ?, 0, 'Chưa có tin nhắn', 0, 'idle', '', ?)
                    """,
                    (sid, clean_title, now_iso, now_iso, initial_source),
                )
                db_conn.commit()
                return {
                    "session_id": sid, "title": clean_title, "created_at": now_iso, "updated_at": now_iso,
                    "preview": "Chưa có tin nhắn", "message_count": 0, "status": "idle", "audit_status": "",
                }
            return {
                "session_id": str(row[0]), "title": str(row[1] or clean_title),
                "created_at": str(row[2] or now_iso), "updated_at": str(row[3] or now_iso),
                "preview": str(row[5] or "Chưa có tin nhắn"), "message_count": int(row[6] or 0),
                "status": str(row[7] or "idle"), "audit_status": str(row[8] or ""),
            }

        return self._run_sqlite(_create_or_get)

    def update_session_meta(self, session_id: str, title: str | None = None) -> dict | None:
        """Rename a session and mark its title_source as manual, returning updated summary."""
        if not session_id:
            return None
        self._sync_checkpoints_to_session_meta(specific_session_id=session_id)
        now_iso = _utc_now_iso()
        cleaned_title = None
        if title is not None:
            cleaned_title = " ".join(str(title).split()).strip() or _DEFAULT_TITLE
            if len(cleaned_title) > 80:
                cleaned_title = cleaned_title[:77] + "..."

        if self._conn() is None:
            with self.lock:
                mem = self.memory_sessions.get(session_id)
                if mem is None or mem.get("deleted"):
                    return None
                if cleaned_title is not None:
                    mem["title"] = cleaned_title
                    mem["title_source"] = "manual"
                mem["updated_at"] = now_iso
                return self._build_session_summary_item(mem, mem.get("turns") or [])

        def _update(db_conn):
            """Persist updated title and updated_at timestamp on an active session_meta row."""
            row = db_conn.execute(
                "SELECT session_id, title, created_at, updated_at, deleted, preview, message_count, status, audit_status, title_source FROM session_meta WHERE session_id = ?",
                (session_id,),
            ).fetchone()
            if row is None or int(row[4] or 0) == 1:
                return None
            next_title = str(row[1] or _DEFAULT_TITLE)
            next_source = str(row[9] or "auto")
            if cleaned_title is not None:
                next_title = cleaned_title
                next_source = "manual"
            db_conn.execute(
                "UPDATE session_meta SET title = ?, title_source = ?, updated_at = ? WHERE session_id = ?",
                (next_title, next_source, now_iso, session_id),
            )
            db_conn.commit()
            return {
                "session_id": session_id, "title": next_title,
                "created_at": str(row[2] or ""), "updated_at": now_iso,
                "preview": str(row[5] or "").strip() or "Chưa có tin nhắn",
                "message_count": int(row[6] or 0), "status": str(row[7] or "idle"),
                "audit_status": str(row[8] or ""),
            }

        return self._run_sqlite(_update)

    def delete_session(self, session_id: str) -> bool:
        """Delete a session's metadata, turns, debug traces, and checkpoints."""
        if not session_id:
            return False
        sref = str(fingerprint(session_id) or "")
        if self._conn() is None:
            with self.lock:
                existed = session_id in self.memory_sessions
                self.memory_sessions.pop(session_id, None)
                if sref:
                    for tid in [k for k, v in self.memory_debug_traces.items() if v.get("session_ref") == sref]:
                        self.memory_debug_traces.pop(tid, None)
            cp = self.pipeline.graph.checkpointer
            if hasattr(cp, "delete_thread"):
                try:
                    cp.delete_thread(session_id)
                except Exception:
                    pass
            return existed

        def _delete(db_conn):
            """Remove session rows from metadata, turns, traces, and checkpoint tables."""
            meta_del = db_conn.execute("DELETE FROM session_meta WHERE session_id = ?", (session_id,)).rowcount or 0
            turns_del = db_conn.execute("DELETE FROM session_turns WHERE session_id = ?", (session_id,)).rowcount or 0
            traces_del = 0
            try:
                where, params = self._trace_where(sref, session_id)
                traces_del = db_conn.execute(f"DELETE FROM debug_traces WHERE {where}", params).rowcount or 0
            except Exception:
                pass
            cp_del = 0
            for sql in ("DELETE FROM checkpoints WHERE thread_id = ?", "DELETE FROM writes WHERE thread_id = ?"):
                try:
                    cp_del += db_conn.execute(sql, (session_id,)).rowcount or 0
                except Exception:
                    pass
            db_conn.commit()
            return (meta_del + turns_del + traces_del + cp_del) > 0

        return bool(self._run_sqlite(_delete))
