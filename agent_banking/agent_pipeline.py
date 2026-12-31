# -*- coding: utf-8 -*-
"""Banking deep agent entrypoint for synchronous chat, resume, and SSE streaming."""

import asyncio
import contextlib
import json
import sys
import threading
import time
from threading import RLock
from langgraph.types import Command

if sys.platform == "win32":
    try:
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")
        sys.stderr.reconfigure(encoding="utf-8", errors="replace")
    except Exception:
        pass

from agent_banking.agent.deep import BankingDeepAgent
from agent_banking.agent.graph import build_banking_agent_graph
from agent_banking.agent.react import FALLBACK_ANSWER, fallback_answer_for_query
from agent_banking.config.settings import settings
from agent_banking.pipeline import BankingRAGPipeline
from agent_banking.session_store import SessionStore, _bound_text
from agent_banking.tracing.tracer import LangSmithTraceRun, trace_span

PROJECT_ROOT = settings.ROOT_DIR
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

_AP_CFG = settings.section("core")["agent_pipeline"]
_MESSAGES = settings.prompt_data("core.pipeline.agent_pipeline")
_NODE_LABELS = dict(_MESSAGES["node_labels"])

_SESSION_LOCK_BUCKETS = int(_AP_CFG["session_lock_buckets"])
_RECURSION_LIMIT = int(_AP_CFG["recursion_limit"])
_CUSTOM_PERSONA_MAX_CHARS = int(_AP_CFG["custom_persona_max_chars"])
_MAX_RESUME_REPLY_CHARS = int(_AP_CFG["max_resume_reply_chars"])
_DEFAULT_SESSION_ID = str(_AP_CFG["default_session_id"])
_DEFAULT_PERSONA = str(_AP_CFG["default_persona"])
_DEFAULT_TONE = str(_AP_CFG["default_tone"])
_DEFAULT_FORMAT_TYPE = str(_AP_CFG["default_format_type"])
_DEFAULT_CUSTOM_PERSONA = str(_AP_CFG["default_custom_persona"])
_STREAM_ACTION_NODES = tuple(_AP_CFG["stream_action_nodes"])
_OUTPUT_GUARDRAIL_KEYS = tuple(_AP_CFG["output_guardrail_keys"])

_DAG_STAGE_ORDER = ("input_guardrail", "coordinator", "workers_tools", "answer_review", "output_guardrail")
_DAG_STAGE_LABELS = {
    "input_guardrail": "Input Guardrail",
    "coordinator": "Coordinator",
    "workers_tools": "Parallel Workers / Tools",
    "answer_review": "Answer Review",
    "output_guardrail": "Output Guardrail",
}
_NODE_TO_DAG_STAGE = {
    "vision_ocr": "input_guardrail", "input_guardrail": "input_guardrail", "context_prepare": "input_guardrail",
    "deep_decide": "coordinator", "plan_update": "coordinator", "memory_update": "coordinator",
    "react_action": "workers_tools", "subagent": "workers_tools", "skill_inspect": "workers_tools",
    "prepare_interaction": "workers_tools", "await_interaction": "workers_tools",
    "answer_review": "answer_review",
    "output_guardrail": "output_guardrail",
}
_LLM_DRIVEN_NODES = frozenset({"deep_decide", "answer_review", "subagent"})
_DEFAULT_NODE_LATENCIES = {
    "input_guardrail": 2.0, "context_prepare": 1.5, "deep_decide": 28.0, "react_action": 22.0,
    "prepare_interaction": 2.0, "await_interaction": 2.0, "answer_review": 24.0, "output_guardrail": 2.0,
}


def _as_dict(val) -> dict:
    """Return val if it is a dict, otherwise an empty dict."""
    if isinstance(val, dict):
        return val
    return {}


def _as_list(val) -> list:
    """Return val if it is a list, otherwise an empty list."""
    if isinstance(val, list):
        return val
    return []


def _default_sqlite_db_path() -> str:
    """Resolve the default SQLite path for checkpoints, sessions, and traces."""
    configured = settings.env("ABANK_AGENT_DB").strip()
    if configured:
        return str(settings.path(configured))
    default = settings.path(str(_AP_CFG["default_sqlite_relpath"]))
    if settings.env("ABANK_ACCOUNTS_FILE").strip():
        return str(default.with_name(default.stem + "_workspace" + default.suffix))
    return str(default)


class InteractionError(ValueError):
    """Error raised when a human-in-the-loop resume request is invalid or stale."""

    def __init__(self, status_code: int, message: str):
        """Store the HTTP status code alongside the error message."""
        super().__init__(message)
        self.status_code = status_code


class BankingAgentPipeline:
    """Enterprise AI Banking Agent orchestrator using LangGraph StateGraph."""

    def __init__(
        self,
        config=None,
        use_memory: bool = False,
        sqlite_db_path: str | None = None,
        rag_pipeline: BankingRAGPipeline | None = None,
        checkpointer=None,
    ):
        """Initialize the RAG pipeline, deep agent runtime, StateGraph, and session store."""
        self.config = config
        self.use_memory = use_memory
        if sqlite_db_path is not None:
            self.sqlite_db_path = sqlite_db_path
        else:
            self.sqlite_db_path = _default_sqlite_db_path()
        self.checkpointer = checkpointer

        print("=" * 70)
        print(_MESSAGES["init_banner"])
        print("=" * 70)

        self.rag_pipeline = rag_pipeline
        if self.rag_pipeline is None:
            self.rag_pipeline = BankingRAGPipeline(config=self.config, use_memory=self.use_memory)
        self._session_locks = [RLock() for _ in range(_SESSION_LOCK_BUCKETS)]
        self._tracer_obj = None

        self.runtime = BankingDeepAgent(self.rag_pipeline, self.config)
        self.graph = build_banking_agent_graph(
            nodes=self.runtime,
            sqlite_db_path=self.sqlite_db_path,
            checkpointer=self.checkpointer,
        )
        print(_MESSAGES["graph_initialized"])

        self.session_store = SessionStore(self)
        self._session_store_lock = self.session_store.lock
        self.session_store.ensure_tables()
        self.tracer = getattr(self.rag_pipeline, "tracer", None)

    @property
    def tracer(self):
        """Return the attached tracer instance, if any."""
        return getattr(self, "_tracer_obj", None)

    @tracer.setter
    def tracer(self, value) -> None:
        """Attach a tracer and register this pipeline as its persistent backend."""
        self._tracer_obj = value
        if value is not None and hasattr(value, "set_persistent_backend"):
            value.set_persistent_backend(self)

    @property
    def _title_summarizer(self):
        """Return the session store's optional custom title summarizer callback."""
        return self.session_store._title_summarizer

    @_title_summarizer.setter
    def _title_summarizer(self, fn) -> None:
        """Set the session store's optional custom title summarizer callback."""
        self.session_store._title_summarizer = fn

    def build_initial_state(
        self,
        query: str,
        session_id: str = _DEFAULT_SESSION_ID,
        persona: str = _DEFAULT_PERSONA,
        tone: str = _DEFAULT_TONE,
        format_type: str = _DEFAULT_FORMAT_TYPE,
        custom_persona: str = _DEFAULT_CUSTOM_PERSONA,
    ) -> dict:
        """Build the initial StateGraph payload shared by sync and streaming entrypoints."""
        screened = self.runtime.screen_input(str(query).strip())
        return {
            "user_query": screened["query"],
            "screened_input": screened,
            "session_id": session_id,
            "persona": persona,
            "tone": tone,
            "format_type": format_type,
            "custom_persona": self.runtime.guard_artifact(str(custom_persona or "")[:_CUSTOM_PERSONA_MAX_CHARS]),
        }

    def _session_lock(self, session_id: str):
        """Return the bucketed re-entrant lock guarding a session."""
        return self._session_locks[hash(session_id) % len(self._session_locks)]

    def _trace(self, entrypoint: str, session_id: str):
        """Open a tracing context manager for an agent entrypoint execution."""
        if hasattr(self.tracer, "trace_agent"):
            return self.tracer.trace_agent(entrypoint, session_id)
        return LangSmithTraceRun(None, entrypoint, session_id).capture()

    def _snapshot(self, config):
        """Load the current LangGraph checkpoint snapshot under a trace span."""
        with trace_span("checkpoint.load"):
            return self.graph.get_state(config)

    @staticmethod
    def _thread_config(session_id: str) -> dict:
        """Build the LangGraph runnable config for the given session thread."""
        return {"configurable": {"thread_id": session_id}, "recursion_limit": _RECURSION_LIMIT}

    def _attach_snapshot(
        self,
        run,
        state: dict,
        *,
        query: str = "",
        persona: str = "",
        tone: str = "",
        format_type: str = "",
        latency_ms: float | None = None,
        nodes_detail: dict | None = None,
        dag_telemetry: dict | None = None,
    ) -> None:
        """Attach a debug snapshot to the active trace run when supported."""
        if hasattr(run, "attach_debug_snapshot"):
            run.attach_debug_snapshot(
                self._build_debug_snapshot(
                    state, query=query, persona=persona, tone=tone, format_type=format_type,
                    latency_ms=latency_ms, nodes_detail=nodes_detail, dag_telemetry=dag_telemetry,
                )
            )

    def _initial_turn(self, run, snapshot, query, session_id, persona, tone, format_type, custom_persona):
        """Prepare initial turn state, restore prior history, and attach the initial snapshot."""
        with trace_span("request.prepare") as details:
            state = self.build_initial_state(query, session_id, persona, tone, format_type, custom_persona)
            details["input_safe"] = state["screened_input"]["is_safe"]
            if run.turn_id:
                state["agent_turn_id"] = run.turn_id
            self._restore_history(state, snapshot.values)
            self._attach_snapshot(state=state, run=run, query=query, persona=persona, tone=tone, format_type=format_type)
            return state

    def _waiting(self, snapshot, session_id: str, dag_telemetry: dict | None = None) -> dict:
        """Format the response payload for a session paused on a human interrupt."""
        if dag_telemetry is None:
            dag_telemetry = self.session_store.get_latest_session_dag(session_id)
        if dag_telemetry is None:
            dag_telemetry = self._build_dag_from_run_and_state(None, snapshot.values, 0.0, paused=True)
        response = {
            "status": "awaiting_input",
            "session_id": session_id,
            "answer": "",
            "interaction": snapshot.interrupts[0].value,
            "plan": snapshot.values.get("plan", []),
            "plan_revision": snapshot.values.get("plan_revision", 0),
            "dag_telemetry": dag_telemetry,
        }
        if snapshot.values.get("agent_turn_id"):
            response["turn_id"] = snapshot.values["agent_turn_id"]
        return response

    def _finalize_interrupt(
        self,
        run,
        snapshot,
        session_id: str,
        latency_ms: float,
        *,
        dag_telemetry: dict | None = None,
        query: str = "",
        persona: str = "",
        tone: str = "",
        format_type: str = "",
    ) -> dict:
        """Attach a paused debug snapshot and return the awaiting_input payload."""
        nodes_detail = self._format_result(snapshot.values, session_id, latency_ms, include_dag=False).get("nodes")
        self._attach_snapshot(
            run, snapshot.values, query=query, persona=persona, tone=tone,
            format_type=format_type, latency_ms=latency_ms, nodes_detail=nodes_detail, dag_telemetry=dag_telemetry,
        )
        return self._waiting(snapshot, session_id, dag_telemetry=dag_telemetry)

    def status(self, session_id: str) -> dict:
        """Return whether the session is idle, awaiting_input, or finished an accepted interaction."""
        with self._session_lock(session_id):
            snapshot = self.graph.get_state(self._thread_config(session_id))
            if snapshot.interrupts:
                return self._waiting(snapshot, session_id)
            if snapshot.values.get("accepted_interaction_id") and not snapshot.next:
                return self._format_result(
                    snapshot.values, session_id, 0.0, dag_telemetry=self.session_store.get_latest_session_dag(session_id)
                )
        return {"status": "idle", "session_id": session_id}

    @staticmethod
    def _extract_human_reply_label(pending_value: dict, selected_ids: list[str], reply_text: str | None) -> str:
        """Convert selected interaction choice IDs and optional free text into a display label."""
        options_map = {
            str(opt["id"]): str(opt.get("label") or opt["id"])
            for opt in pending_value.get("options") or []
            if isinstance(opt, dict) and opt.get("id")
        }
        labels = []
        for cid in selected_ids:
            if cid == "other" and reply_text:
                labels.append(str(reply_text).strip())
            elif cid in options_map:
                labels.append(options_map[cid])
            else:
                labels.append(str(cid))
        return "; ".join(labels)

    def _prepare_resume(self, run, session_id, interaction_id, choice_id, text, choice_ids, started):
        """Validate a resume request against the pending interrupt and screen free-text replies."""
        config = self._thread_config(session_id)
        snapshot = self._snapshot(config)
        run.link_turn(snapshot.values)
        if not snapshot.interrupts or snapshot.interrupts[0].value["id"] != interaction_id:
            raise InteractionError(409, _MESSAGES["stale_interaction_error"])
        pending = snapshot.interrupts[0]
        selected_ids = []
        if choice_ids is not None:
            if not isinstance(choice_ids, list) or not choice_ids:
                raise InteractionError(422, _MESSAGES["invalid_choice_error"])
            for item in choice_ids:
                if not isinstance(item, str) or not item:
                    raise InteractionError(422, _MESSAGES["invalid_choice_error"])
                if item not in selected_ids:
                    selected_ids.append(item)
            if choice_id is not None and choice_id not in selected_ids:
                raise InteractionError(422, _MESSAGES["invalid_choice_error"])
        elif isinstance(choice_id, str) and choice_id:
            selected_ids = [choice_id]
        else:
            raise InteractionError(422, _MESSAGES["invalid_choice_error"])

        valid_ids = {option["id"] for option in pending.value["options"]}
        if any(cid not in valid_ids for cid in selected_ids):
            raise InteractionError(422, _MESSAGES["invalid_choice_error"])
        is_multi = pending.value.get("multi_select") is True
        if len(selected_ids) > 1:
            if not is_multi:
                err_msg = _MESSAGES.get("single_choice_only_error") or _MESSAGES["invalid_choice_error"]
                raise InteractionError(422, err_msg)
            if "cancel" in selected_ids or "reject" in selected_ids:
                raise InteractionError(422, _MESSAGES["invalid_choice_error"])

        reply = {"interaction_id": interaction_id, "choice_id": selected_ids[0], "choice_ids": selected_ids}
        if "other" in selected_ids:
            if not text or not text.strip() or len(text) > _MAX_RESUME_REPLY_CHARS:
                raise InteractionError(422, _MESSAGES["invalid_free_text_error"])
            screened = self.runtime.screen_input(text)
            if not screened["is_safe"]:
                raise InteractionError(422, _MESSAGES["unsafe_reply_error"])
            guarded = self.runtime.guard_artifact(screened["query"])
            if not guarded:
                raise InteractionError(422, _MESSAGES["unsafe_reply_error"])
            reply["text"] = guarded
        elif text is not None:
            raise InteractionError(422, _MESSAGES["other_only_text_error"])
        pending_question = str(pending.value.get("message") or "")
        human_reply_label = self._extract_human_reply_label(pending.value, selected_ids, reply.get("text"))
        pre_latency = round((time.perf_counter() - started) * 1000, 2)
        pre_nodes = self._format_result(snapshot.values, session_id, pre_latency).get("nodes")
        self._attach_snapshot(
            run, snapshot.values,
            query=str(snapshot.values.get("user_query") or "[resume]"),
            latency_ms=pre_latency, nodes_detail=pre_nodes,
        )
        return config, snapshot, pending, reply, pending_question, human_reply_label

    def resume(
        self,
        session_id: str,
        interaction_id: str,
        choice_id: str | None = None,
        text: str | None = None,
        choice_ids: list[str] | None = None,
    ) -> dict:
        """Resume a paused session interaction synchronously under tracing and session locking."""
        run = None
        try:
            with self._session_lock(session_id), self._trace("resume", session_id) as run:
                return run.result(self._resume(run, session_id, interaction_id, choice_id, text, choice_ids))
        except Exception as error:
            if run is not None and run.trace_id:
                error.trace_id = run.trace_id
            raise

    def _resume(self, run, session_id, interaction_id, choice_id, text, choice_ids=None):
        """Invoke the graph with a validated resume reply and record the turn outcome."""
        started = time.perf_counter()
        with self._session_lock(session_id):
            config, _, pending, reply, pending_question, human_reply_label = self._prepare_resume(
                run, session_id, interaction_id, choice_id, text, choice_ids, started
            )
            self.graph.invoke(Command(resume={pending.id: reply}), config=config, durability="sync")
            snapshot = self._snapshot(config)
            prev_dag = self.session_store.get_latest_session_dag(session_id)
            total_ms = round((time.perf_counter() - started) * 1000, 2)
            paused = bool(snapshot.interrupts)
            dag_telemetry = self._build_dag_from_run_and_state(
                run, snapshot.values, total_ms, paused=paused, previous_dag=prev_dag
            )
            if paused:
                res = self._finalize_interrupt(run, snapshot, session_id, total_ms, dag_telemetry=dag_telemetry)
            else:
                res = self._format_result(snapshot.values, session_id, total_ms, dag_telemetry=dag_telemetry)
                self._attach_snapshot(
                    run, snapshot.values, latency_ms=res.get("latency_ms"),
                    nodes_detail=res.get("nodes"), dag_telemetry=dag_telemetry,
                )
            self.session_store.record_resume_turn(
                session_id, pending_question, human_reply_label, res,
                trace_id=getattr(run, "trace_id", None) or "", turn_id=getattr(run, "turn_id", None) or "",
            )
            return res

    def _restore_history(self, state: dict, previous: dict) -> None:
        """Carry forward guarded chat history, memory, unresolved counts, and recent visuals."""
        history = previous.get("chat_history", [])
        memory = previous.get("session_memory")
        if memory is None:
            history = [
                {"role": item["role"], "content": self.runtime.guard_artifact(item["content"])}
                for item in history if item.get("role") in ("user", "assistant")
            ]
            history = [item for item in history if item["content"]]
        else:
            state["session_memory"] = memory
        state["chat_history"] = history
        prev_ver = previous.get("verification")
        prev_insufficient = isinstance(prev_ver, dict) and (
            bool(prev_ver.get("insufficient_evidence")) or int(prev_ver.get("limited_items") or 0) > 0
        )
        prior_count = int(previous.get("prior_unresolved_interactions") or 0) + len(previous.get("human_replies") or [])
        if previous.get("audit_status") == "NEEDS_INPUT" or (prior_count > 0 and prev_insufficient):
            state["prior_unresolved_interactions"] = prior_count
        else:
            state["prior_unresolved_interactions"] = 0
        if previous.get("recent_visualizations"):
            state["recent_visualizations"] = previous["recent_visualizations"]

    def chat(
        self,
        query: str,
        session_id: str = _DEFAULT_SESSION_ID,
        persona: str = _DEFAULT_PERSONA,
        tone: str = _DEFAULT_TONE,
        format_type: str = _DEFAULT_FORMAT_TYPE,
        custom_persona: str = _DEFAULT_CUSTOM_PERSONA,
    ) -> dict:
        """Execute chat turn with LangGraph Agent and persistent session memory."""
        with self._session_lock(session_id), self._trace("chat", session_id) as run:
            return run.result(self._chat(run, query, session_id, persona, tone, format_type, custom_persona))

    def _chat(self, run, query, session_id, persona, tone, format_type, custom_persona):
        """Execute one synchronous chat turn, handling empty queries, interrupts, and errors."""
        start_time = time.perf_counter()
        clean_query = query.strip()
        if clean_query == "":
            run.details["empty_input"] = True
            reply = self.runtime.guardrails.guard_output(_MESSAGES["empty_query_prompt"])
            self._attach_snapshot(
                run,
                {"user_query": query, "persona": persona, "tone": tone, "format_type": format_type, "intent": "CHIT_CHAT", "audit_status": "PASS"},
                query=query, persona=persona, tone=tone, format_type=format_type, latency_ms=0.0,
            )
            return {
                "answer": reply.sanitized_answer, "citations": [], "sources": [], "images": [],
                "intent": "CHIT_CHAT", "retry_count": 0, "audit_status": "PASS",
                "evaluation_metrics": None, "session_id": session_id, "latency_ms": 0.0,
                "execution_steps": [], "nodes": {},
            }

        self.session_store.touch_session_on_turn_start(session_id, clean_query)
        thread_config = self._thread_config(session_id)
        try:
            with self._session_lock(session_id):
                snapshot = self._snapshot(thread_config)
                if snapshot.interrupts:
                    run.link_turn(snapshot.values)
                    paused_ms = round((time.perf_counter() - start_time) * 1000.0, 2)
                    return self._finalize_interrupt(
                        run, snapshot, session_id, paused_ms,
                        query=query, persona=persona, tone=tone, format_type=format_type,
                    )
                initial_state = self._initial_turn(run, snapshot, query, session_id, persona, tone, format_type, custom_persona)
                final_state = self.graph.invoke(initial_state, config=thread_config, durability="sync")
                if "__interrupt__" in final_state:
                    paused_snap = self._snapshot(thread_config)
                    paused_ms = round((time.perf_counter() - start_time) * 1000.0, 2)
                    dag_telemetry = self._build_dag_from_run_and_state(run, paused_snap.values, paused_ms, paused=True)
                    waiting_res = self._finalize_interrupt(
                        run, paused_snap, session_id, paused_ms, dag_telemetry=dag_telemetry,
                        query=query, persona=persona, tone=tone, format_type=format_type,
                    )
                    self.session_store.record_session_turn(
                        session_id, query, waiting_res,
                        trace_id=getattr(run, "trace_id", None) or "", turn_id=getattr(run, "turn_id", None) or "",
                    )
                    return waiting_res
        except Exception as e:
            run.details["error_type"] = type(e).__name__
            print(f"[LangGraph Execution Error]: {type(e).__name__}")
            latency_err = round((time.perf_counter() - start_time) * 1000.0, 2)
            reply = self.runtime.guardrails.guard_output(fallback_answer_for_query(query))
            err_state = {
                "user_query": query, "persona": persona, "tone": tone, "format_type": format_type,
                "intent": "ERROR", "audit_status": "ERROR", "error_category": type(e).__name__,
            }
            err_dag = self._build_dag_from_run_and_state(run, err_state, latency_err, paused=False)
            self._attach_snapshot(
                run, err_state, query=query, persona=persona, tone=tone, format_type=format_type,
                latency_ms=latency_err, dag_telemetry=err_dag,
            )
            err_payload = {
                "answer": reply.sanitized_answer, "citations": [], "sources": [], "images": [],
                "intent": "ERROR", "retry_count": 0, "audit_status": "ERROR", "evaluation_metrics": None,
                "session_id": session_id, "latency_ms": latency_err, "execution_steps": [], "nodes": {}, "dag_telemetry": err_dag,
            }
            self.session_store.record_session_turn(
                session_id, query, err_payload,
                trace_id=getattr(run, "trace_id", None) or "", turn_id=getattr(run, "turn_id", None) or "",
            )
            return err_payload

        total_ms = round((time.perf_counter() - start_time) * 1000.0, 2)
        dag_telemetry = self._build_dag_from_run_and_state(run, final_state, total_ms, paused=False)
        formatted = self._format_result(final_state, session_id, total_ms, dag_telemetry=dag_telemetry)
        self._attach_snapshot(
            run, final_state, query=query, persona=persona, tone=tone, format_type=format_type,
            latency_ms=total_ms, nodes_detail=formatted.get("nodes"), dag_telemetry=dag_telemetry,
        )
        self.session_store.record_session_turn(
            session_id, query, formatted,
            trace_id=getattr(run, "trace_id", None) or "", turn_id=getattr(run, "turn_id", None) or "",
        )
        return formatted

    @staticmethod
    def _extract_chunk_pages(chunk: dict) -> list:
        """Extract sorted 1-based page numbers from a chunk's citation or provenance metadata."""
        meta = chunk.get("business_metadata")
        if not isinstance(meta, dict):
            return []
        cit = meta.get("citation")
        if isinstance(cit, dict) and isinstance(cit.get("page_numbers"), list) and cit["page_numbers"]:
            return sorted({p for p in cit["page_numbers"] if isinstance(p, int) and p > 0})
        prov = meta.get("provenance")
        if not isinstance(prov, dict) or not isinstance(prov.get("locations"), list):
            return []
        pages = set()
        for loc in prov["locations"]:
            if not isinstance(loc, dict):
                continue
            pnum = loc.get("page_number")
            if not isinstance(pnum, int) and isinstance(loc.get("page_index"), int):
                pnum = loc["page_index"] + 1
            if isinstance(pnum, int) and pnum > 0:
                pages.add(pnum)
        return sorted(pages)

    def _build_debug_snapshot(
        self,
        state: dict,
        *,
        query: str = "",
        persona: str = "",
        tone: str = "",
        format_type: str = "",
        latency_ms: float | None = None,
        nodes_detail: dict | None = None,
        dag_telemetry: dict | None = None,
    ) -> dict:
        """Build a bounded debug inspector snapshot of state, chunks, nodes, and DAG telemetry."""
        if not isinstance(state, dict):
            state = {}
        raw_query = _bound_text(query or state.get("user_query") or "", 500)
        chunks_preview = []
        raw_chunks = state.get("retrieved_chunks")
        if isinstance(raw_chunks, list):
            for idx, chunk in enumerate(raw_chunks[:15], 1):
                if not isinstance(chunk, dict):
                    continue
                full_content = str(chunk.get("content") or chunk.get("original_text") or "").strip()
                chunks_preview.append({
                    "index": idx,
                    "chunk_id": str(chunk.get("chunk_id") or ""),
                    "source": str(chunk.get("source") or ""),
                    "section_title": str(chunk.get("section_title") or ""),
                    "breadcrumb": str(chunk.get("breadcrumb") or ""),
                    "chunk_type": str(chunk.get("chunk_type") or "text"),
                    "page_numbers": self._extract_chunk_pages(chunk),
                    "char_count": len(full_content),
                    "rerank_score": chunk.get("rerank_score"),
                    "rrf_score": chunk.get("rrf_score"),
                    "excerpt_preview": _bound_text(full_content, 240),
                    "content": full_content[:4000],
                })

        interaction_payload = state.get("interaction")
        if not isinstance(interaction_payload, dict):
            interaction_payload = None
        raw_audit = state.get("audit_status")
        if interaction_payload and raw_audit in (None, "", "PENDING"):
            raw_audit = "AWAITING_INPUT"
        raw_intent = state.get("intent")
        if interaction_payload and (not raw_intent or raw_intent == "ROUTING"):
            raw_intent = "INTERACTION_" + str(interaction_payload.get("kind") or "clarify").upper()

        normalized_plan = []
        for item in list(state.get("plan") or []):
            if isinstance(item, dict):
                copied = dict(item)
                if raw_audit == "PASS" and not interaction_payload and copied.get("status") in ("pending", "in_progress"):
                    copied["status"] = "done"
                normalized_plan.append(copied)
            else:
                normalized_plan.append(item)

        eff_latency = 0.0
        if isinstance(latency_ms, (int, float)):
            eff_latency = float(latency_ms)
        resolved_nodes = nodes_detail
        if resolved_nodes is None:
            resolved_nodes = self._format_result(state, "", eff_latency, include_dag=False).get("nodes")
        resolved_dag = dag_telemetry
        if resolved_dag is None:
            resolved_dag = self._build_dag_from_run_and_state(None, state, eff_latency)

        citations = _as_list(state.get("citations"))
        images = _as_list(state.get("images"))
        sources = list(_as_list(state.get("sources")))
        return {
            "query": raw_query,
            "persona": persona or str(state.get("persona") or ""),
            "tone": tone or str(state.get("tone") or ""),
            "format_style": format_type or str(state.get("format_type") or ""),
            "intent": raw_intent,
            "audit_status": raw_audit,
            "error_category": state.get("error_category"),
            "retry_count": int(state.get("retry_count") or 0),
            "hallucination_retries": int(state.get("hallucination_retries") or 0),
            "audit_feedback": str(state.get("audit_feedback") or ""),
            "input_guard": state.get("input_guard") or {"is_safe": state.get("is_safe", True), "flags": []},
            "output_guard": state.get("output_guard") or {},
            "plan": normalized_plan,
            "plan_revision": int(state.get("plan_revision") or 0),
            "execution_steps": list(state.get("execution_steps") or []),
            "tool_calls": list(state.get("tool_outputs") or []),
            "delegations": list(state.get("delegations") or []),
            "review_outcomes": list(state.get("reviews") or []),
            "verification": dict(state.get("verification") or {}),
            "memory": dict(state.get("memory_status") or {}),
            "interaction": interaction_payload,
            "human_replies": list(state.get("human_replies") or []),
            "citations_count": len(citations),
            "sources": sources,
            "images_count": len(images),
            "latency_ms": latency_ms,
            "nodes": resolved_nodes,
            "dag_telemetry": resolved_dag,
            "retrieved_chunks": chunks_preview,
        }

    def _format_result(
        self,
        final_state: dict,
        session_id: str,
        total_latency_ms: float,
        dag_telemetry: dict | None = None,
        include_dag: bool = True,
    ) -> dict:
        """Format final graph state into the public API response dictionary."""
        intent = final_state.get("intent", "RAG_SEARCH")
        retries = int(final_state.get("retry_count", 0))
        audit_stat = final_state.get("audit_status", "PASS")
        tool_outputs = final_state.get("tool_outputs", [])
        is_input_safe = final_state.get("is_safe", True) and final_state.get("input_guard", {}).get("is_safe", True) is not False
        status_guardrail = "passed"
        if not is_input_safe:
            status_guardrail = "blocked"

        nodes_detail = {
            "00_guardrail": {"name": _NODE_LABELS["guardrail"], "is_safe": is_input_safe, "status": status_guardrail},
            "01_react": {"name": _NODE_LABELS["react"], "detected_intent": intent, "last_action": final_state.get("last_action")},
            "02_retrieval": {"name": _NODE_LABELS["retrieval"], "total_documents_found": len(final_state.get("retrieved_chunks", [])), "search_count": final_state.get("search_count", 0), "retry_count": retries},
            "03_tools": {"name": _NODE_LABELS["tools"], "executed_tools": [to.get("tool") for to in tool_outputs]},
            "04_audit": {"name": _NODE_LABELS["audit"], "audit_status": audit_stat, "hallucination_retries": final_state.get("hallucination_retries", 0), "audit_feedback": final_state.get("audit_feedback", "")},
            "05_output_guard": {"name": _NODE_LABELS["output_guard"], "is_safe": final_state.get("output_guard", {}).get("is_safe", True), "flags": final_state.get("output_guard", {}).get("flags", [])},
        }
        status = "completed"
        if audit_stat == "CANCELED":
            status = "canceled"
        resolved_dag = dag_telemetry
        if include_dag and resolved_dag is None:
            resolved_dag = self._build_dag_from_run_and_state(None, final_state, total_latency_ms)
        return {
            "status": status,
            "accepted_interaction_id": final_state.get("accepted_interaction_id"),
            "answer": final_state.get("final_answer", ""),
            "citations": final_state.get("citations", []),
            "sources": final_state.get("sources", []),
            "images": final_state.get("images", []),
            "visualization": final_state.get("visualization"),
            "follow_up_questions": final_state.get("follow_up_questions", []),
            "intent": intent,
            "retry_count": retries,
            "audit_status": audit_stat,
            "error_category": final_state.get("error_category"),
            "evaluation_metrics": None,
            "tool_calls": tool_outputs,
            "session_id": session_id,
            "latency_ms": total_latency_ms,
            "execution_steps": final_state.get("execution_steps", []),
            "plan": final_state.get("plan", []),
            "plan_revision": final_state.get("plan_revision", 0),
            "delegations": final_state.get("delegations", []),
            "review_outcomes": final_state.get("reviews", []),
            "verification": final_state.get("verification", {}),
            "memory": final_state.get("memory_status", {}),
            "nodes": nodes_detail,
            "dag_telemetry": resolved_dag,
        }

    def query(self, query: str) -> dict:
        """Convenience wrapper executing chat() with default session and style settings."""
        return self.chat(query=query)

    @staticmethod
    def _seed_previous_dag_events(previous_dag: dict | None, paused: bool = True, audit_status: str = "") -> tuple[list, float]:
        """Copy prior DAG node events for a resumed turn and normalize completed statuses."""
        events = []
        prev_total_ms = 0.0
        if not isinstance(previous_dag, dict):
            return events, prev_total_ms
        prev_events = previous_dag.get("node_events")
        if not isinstance(prev_events, list) or not prev_events:
            return events, prev_total_ms
        prev_total_ms = float(previous_dag.get("total_latency_ms") or 0.0)
        for p_evt in prev_events:
            if not isinstance(p_evt, dict):
                continue
            evt_copy = dict(p_evt)
            evt_status = str(evt_copy.get("status") or "PASS").upper()
            if evt_status in ("SUCCESS", "COMPLETED"):
                evt_copy["status"] = "PASS"
            elif evt_copy.get("node") in ("prepare_interaction", "await_interaction") and evt_status == "AWAITING_INPUT":
                if not paused and audit_status == "CANCELED":
                    evt_copy["status"] = "CANCELED"
                else:
                    evt_copy["status"] = "PASS"
            events.append(evt_copy)
        return events, prev_total_ms

    def _consume_graph_stream(
        self, run, graph_input, thread_config, session_id: str, query: str, persona: str, tone: str, format_type: str,
        queue, loop, stop_event, stream_started: float, initial_dag_events: list | None = None,
        base_latency_ms: float = 0.0, on_output_guardrail=None,
    ) -> tuple[bool, list]:
        """Iterate synchronous graph.stream events, update DAG telemetry, and enqueue UI updates."""
        paused = False
        dag_node_events = list(initial_dag_events or [])
        prev_node_perf = stream_started
        prev_span_count = len(getattr(run, "spans", None) or [])
        with contextlib.closing(self.graph.stream(graph_input, config=thread_config, durability="sync")) as events:
            while not stop_event.is_set():
                event = next(events, None)
                if event is None:
                    break
                if "__interrupt__" in event:
                    paused = True
                    continue
                progress = {}
                for node, node_state in event.items():
                    now_perf = time.perf_counter()
                    node_ms = round(max(0.0, (now_perf - prev_node_perf) * 1000.0), 2)
                    elapsed_ms = round((now_perf - stream_started) * 1000.0, 2)
                    total_elapsed_ms = round(base_latency_ms + elapsed_ms, 2)
                    prev_node_perf = now_perf

                    state_obj = _as_dict(node_state)
                    dag_node = self._build_dag_node_event(
                        run, node, state_obj, node_latency_ms=node_ms, elapsed_ms=total_elapsed_ms, span_start_count=prev_span_count
                    )
                    prev_span_count = len(getattr(run, "spans", None) or [])
                    dag_node_events.append(dag_node)
                    dag_telemetry = self._aggregate_dag_telemetry(dag_node_events, total_latency_ms=total_elapsed_ms, state=state_obj)

                    if isinstance(node_state, dict):
                        live_nodes = self._format_result(node_state, session_id, elapsed_ms, include_dag=False).get("nodes")
                        self._attach_snapshot(
                            run, node_state, query=query, persona=persona, tone=tone, format_type=format_type,
                            latency_ms=elapsed_ms, nodes_detail=live_nodes, dag_telemetry=dag_telemetry,
                        )
                    public = {"dag_node": dag_node, "dag_telemetry": dag_telemetry}
                    if node in _STREAM_ACTION_NODES and node_state.get("last_action"):
                        public["last_action"] = node_state["last_action"]
                    if node == "plan_update":
                        public["plan"] = node_state["plan"]
                    if node == "answer_review":
                        public["audit_status"] = node_state["audit_status"]
                    if node == "output_guardrail":
                        for key in _OUTPUT_GUARDRAIL_KEYS:
                            public[key] = node_state[key]
                        public["intent"] = node_state.get("intent")
                        public["visualization"] = node_state.get("visualization")
                        public["follow_up_questions"] = node_state.get("follow_up_questions", [])
                        public["error_category"] = node_state.get("error_category")
                        public["review_outcomes"] = node_state["reviews"]
                        public["verification"] = node_state.get("verification", {})
                        public["memory"] = node_state["memory_status"]
                        if node_state.get("accepted_interaction_id"):
                            public["accepted_interaction_id"] = node_state["accepted_interaction_id"]
                        run.result(public)
                        turn_status = "completed"
                        if (public.get("audit_status") or "PASS") == "CANCELED":
                            turn_status = "canceled"
                        turn_record = {
                            "status": turn_status,
                            "answer": public.get("final_answer", ""),
                            "citations": public.get("citations", []), "sources": public.get("sources", []),
                            "images": public.get("images", []), "visualization": public["visualization"],
                            "follow_up_questions": public["follow_up_questions"],
                            "intent": public.get("intent") or "RAG_SEARCH",
                            "audit_status": public.get("audit_status") or "PASS",
                            "plan": list(node_state.get("plan") or public.get("plan") or []),
                            "latency_ms": elapsed_ms, "dag_telemetry": dag_telemetry,
                        }
                        if node_state.get("accepted_interaction_id"):
                            turn_record["accepted_interaction_id"] = node_state["accepted_interaction_id"]
                        if on_output_guardrail is not None:
                            on_output_guardrail(public, turn_record)
                    if getattr(run, "trace_id", None):
                        public["trace_id"] = run.trace_id
                    progress[node] = public
                loop.call_soon_threadsafe(queue.put_nowait, ("event", progress))
        return paused, dag_node_events

    async def _run_async_stream(self, entrypoint: str, session_id: str, stream_fn):
        """Execute a blocking stream function on a daemon thread and yield events via asyncio.Queue."""
        loop = asyncio.get_running_loop()
        queue = asyncio.Queue()
        stop_event = threading.Event()
        sentinel = object()

        def _worker():
            """Run stream_fn under session lock and tracing, forwarding results or errors to queue."""
            run = None
            try:
                with self._session_lock(session_id), self._trace(entrypoint, session_id) as run:
                    terminal = stream_fn(run, queue, loop, stop_event)
                    if stop_event.is_set() and "audit_status" not in run.details:
                        run.outcome = "disconnected"
                if terminal is not None:
                    loop.call_soon_threadsafe(queue.put_nowait, ("event", terminal))
            except Exception as exc:
                if run is not None and run.trace_id:
                    exc.trace_id = run.trace_id
                loop.call_soon_threadsafe(queue.put_nowait, ("error", exc))
            finally:
                loop.call_soon_threadsafe(queue.put_nowait, ("done", sentinel))

        threading.Thread(target=_worker, daemon=True).start()
        try:
            while True:
                kind, payload = await queue.get()
                if kind == "event":
                    yield payload
                elif kind == "error":
                    raise payload
                else:
                    break
        finally:
            stop_event.set()

    async def astream_chat(
        self,
        query: str,
        session_id: str = _DEFAULT_SESSION_ID,
        persona: str = _DEFAULT_PERSONA,
        tone: str = _DEFAULT_TONE,
        format_type: str = _DEFAULT_FORMAT_TYPE,
        custom_persona: str = _DEFAULT_CUSTOM_PERSONA,
    ):
        """Stream all super-step events from graph execution without blocking the event loop."""
        clean_stream_query = str(query or "").strip()
        thread_config = self._thread_config(session_id)

        def _stream(run, queue, loop, stop_event):
            """Execute the chat graph stream inside the worker thread and emit terminal interrupts."""
            stream_started = time.perf_counter()
            with self._session_lock(session_id):
                if stop_event.is_set():
                    run.outcome = "disconnected"
                    return None
                if clean_stream_query:
                    self.session_store.touch_session_on_turn_start(session_id, clean_stream_query)
                snapshot = self._snapshot(thread_config)
                if snapshot.interrupts:
                    run.link_turn(snapshot.values)
                    paused_ms = round((time.perf_counter() - stream_started) * 1000.0, 2)
                    waiting = self._finalize_interrupt(
                        run, snapshot, session_id, paused_ms, query=query, persona=persona, tone=tone, format_type=format_type
                    )
                    return {"awaiting_input": run.result(waiting)}
                initial_state = self._initial_turn(run, snapshot, query, session_id, persona, tone, format_type, custom_persona)

                def _on_output(public, turn_record):
                    """Persist the completed chat turn and attach session title and trace ID."""
                    resolved_title = self.session_store.record_session_turn(
                        session_id, query, turn_record,
                        trace_id=getattr(run, "trace_id", None) or "", turn_id=getattr(run, "turn_id", None) or "",
                    )
                    if resolved_title:
                        public["session_title"] = resolved_title
                    if turn_record.get("trace_id") and not public.get("trace_id"):
                        public["trace_id"] = turn_record["trace_id"]

                paused, dag_events = self._consume_graph_stream(
                    run, initial_state, thread_config, session_id, query, persona, tone, format_type,
                    queue, loop, stop_event, stream_started, on_output_guardrail=_on_output,
                )
                if paused and not stop_event.is_set():
                    snapshot = self._snapshot(thread_config)
                    paused_ms = round((time.perf_counter() - stream_started) * 1000.0, 2)
                    dag_tel = self._aggregate_dag_telemetry(dag_events, total_latency_ms=paused_ms, state=snapshot.values, paused=True)
                    waiting_payload = run.result(self._finalize_interrupt(
                        run, snapshot, session_id, paused_ms, dag_telemetry=dag_tel,
                        query=query, persona=persona, tone=tone, format_type=format_type,
                    ))
                    resolved_title = self.session_store.record_session_turn(
                        session_id, query, waiting_payload,
                        trace_id=getattr(run, "trace_id", None) or "", turn_id=getattr(run, "turn_id", None) or "",
                    )
                    if resolved_title:
                        waiting_payload["session_title"] = resolved_title
                    return {"awaiting_input": waiting_payload}
            return None

        async for item in self._run_async_stream("stream", session_id, _stream):
            yield item

    async def astream_resume(
        self,
        session_id: str,
        interaction_id: str,
        choice_id: str | None = None,
        text: str | None = None,
        choice_ids: list[str] | None = None,
    ):
        """Stream all resumed super-step events without blocking the event loop."""
        def _stream(run, queue, loop, stop_event):
            """Execute the resumed graph stream inside the worker thread, seeded with prior DAG events."""
            stream_started = time.perf_counter()
            with self._session_lock(session_id):
                if stop_event.is_set():
                    run.outcome = "disconnected"
                    return None
                thread_config, snapshot, pending, reply, pending_question, human_reply_label = self._prepare_resume(
                    run, session_id, interaction_id, choice_id, text, choice_ids, stream_started
                )
                prev_dag = self.session_store.get_latest_session_dag(session_id)
                seeded_events, base_ms = self._seed_previous_dag_events(prev_dag)
                orig_query = str(snapshot.values.get("user_query") or "[resume]")
                persona = str(snapshot.values.get("persona") or _DEFAULT_PERSONA)
                tone = str(snapshot.values.get("tone") or _DEFAULT_TONE)
                format_type = str(snapshot.values.get("format_type") or _DEFAULT_FORMAT_TYPE)

                def _on_output(public, turn_record):
                    """Persist the resumed turn and attach trace ID to the public event payload."""
                    self.session_store.record_resume_turn(
                        session_id, pending_question, human_reply_label, turn_record,
                        trace_id=getattr(run, "trace_id", None) or "", turn_id=getattr(run, "turn_id", None) or "",
                    )
                    if turn_record.get("trace_id") and not public.get("trace_id"):
                        public["trace_id"] = turn_record["trace_id"]

                paused, dag_events = self._consume_graph_stream(
                    run, Command(resume={pending.id: reply}), thread_config, session_id, orig_query,
                    persona, tone, format_type, queue, loop, stop_event, stream_started,
                    initial_dag_events=seeded_events, base_latency_ms=base_ms, on_output_guardrail=_on_output,
                )
                if paused and not stop_event.is_set():
                    snapshot = self._snapshot(thread_config)
                    paused_ms = round((time.perf_counter() - stream_started) * 1000.0, 2)
                    dag_tel = self._aggregate_dag_telemetry(
                        dag_events, total_latency_ms=round(base_ms + paused_ms, 2), state=snapshot.values, paused=True
                    )
                    waiting_payload = run.result(self._finalize_interrupt(
                        run, snapshot, session_id, paused_ms, dag_telemetry=dag_tel,
                        query=orig_query, persona=persona, tone=tone, format_type=format_type,
                    ))
                    self.session_store.record_resume_turn(
                        session_id, pending_question, human_reply_label, waiting_payload,
                        trace_id=getattr(run, "trace_id", None) or "", turn_id=getattr(run, "turn_id", None) or "",
                    )
                    return {"awaiting_input": waiting_payload}
            return None

        async for item in self._run_async_stream("resume", session_id, _stream):
            yield item

    def _build_node_io_summary(self, node_name: str, state: dict) -> tuple[dict, dict]:
        """Build compact input and output summary dicts for one graph node's DAG event."""
        if not isinstance(state, dict):
            state = {}
        query_preview = _bound_text(state.get("user_query") or "", 180)
        if node_name == "vision_ocr":
            return {"attachments": "image_ocr"}, {"extracted_query_preview": query_preview}
        if node_name == "input_guardrail":
            in_guard = _as_dict(state.get("input_guard"))
            return {"user_query": query_preview}, {"is_safe": bool(state.get("is_safe", True)), "flags": list(in_guard.get("flags") or [])}
        if node_name == "context_prepare":
            hints = _as_dict(state.get("query_hints"))
            return (
                {"user_query": query_preview, "history_messages": len(state.get("chat_history") or [])},
                {
                    "intent_hint": hints.get("intent") or "", "domain": hints.get("domain") or "",
                    "keywords": list(hints.get("keywords") or [])[:6], "compactions": int(state.get("compactions_this_turn") or 0),
                },
            )
        if node_name in ("deep_decide", "plan_update", "memory_update"):
            turn = _as_dict(state.get("react_turn"))
            decision = _as_dict(turn.get("decision"))
            decision_kind = decision.get("kind")
            if not decision_kind:
                if state.get("final_answer"):
                    decision_kind = "final"
                elif node_name == "plan_update":
                    decision_kind = "plan"
                elif node_name == "memory_update":
                    decision_kind = "memory"
                else:
                    decision_kind = "decide"
            target = decision.get("name") or decision.get("tool") or decision.get("skill") or ""
            return (
                {
                    "user_query": query_preview, "evidence_count": len(turn.get("evidence") or []),
                    "observations_count": len(turn.get("observations") or []), "plan_revision": int(state.get("plan_revision") or 0),
                },
                {
                    "decision_kind": str(decision_kind), "target": _bound_text(target, 80),
                    "plan_steps": len(state.get("plan") or []), "has_draft": bool(state.get("final_answer") or decision.get("answer")),
                },
            )
        if node_name in ("react_action", "subagent", "skill_inspect", "prepare_interaction", "await_interaction"):
            last_act = _as_dict(state.get("last_action"))
            inter = _as_dict(state.get("interaction"))
            action_kind = last_act.get("kind") or node_name
            action_name = last_act.get("name") or inter.get("kind") or node_name
            action_status = last_act.get("status")
            if not action_status:
                if inter:
                    action_status = "AWAITING_INPUT"
                else:
                    action_status = "SUCCESS"
            return (
                {"action_kind": str(action_kind), "action_name": _bound_text(action_name, 80), "search_count": int(state.get("search_count") or 0)},
                {"status": str(action_status), "retrieved_chunks": len(state.get("retrieved_chunks") or []), "tool_calls": len(state.get("tool_outputs") or []), "delegations": len(state.get("delegations") or [])},
            )
        if node_name == "answer_review":
            reviews = list(state.get("reviews") or [])
            last_verdict = ""
            if reviews:
                last_verdict = str(reviews[-1])
            draft_text = state.get("draft_answer") or state.get("final_answer") or ""
            return (
                {"draft_preview": _bound_text(draft_text, 180), "citations_checked": len(state.get("citations") or []), "hallucination_retries": int(state.get("hallucination_retries") or 0)},
                {"audit_status": str(state.get("audit_status") or "PASS"), "verdict": last_verdict, "verification": dict(state.get("verification") or {}), "audit_feedback": _bound_text(state.get("audit_feedback") or "", 180)},
            )
        if node_name == "output_guardrail":
            out_g = _as_dict(state.get("output_guard"))
            return (
                {"audit_status": str(state.get("audit_status") or "PASS"), "candidate_citations": len(state.get("citations") or [])},
                {"is_safe": bool(out_g.get("is_safe", True)), "flags": list(out_g.get("flags") or []), "final_citations": len(state.get("citations") or []), "images_count": len(state.get("images") or []), "answer_chars": len(str(state.get("final_answer") or ""))},
            )
        return {"user_query": query_preview}, {"audit_status": str(state.get("audit_status") or "PASS")}

    def _extract_node_llm_metrics(
        self, run, span_start_count: int, node_name: str, input_summary: dict, output_summary: dict, spans_override: list | None = None
    ) -> dict:
        """Aggregate model name, profile tier, and real or estimated token counts from node spans."""
        if spans_override is not None:
            candidate_spans = list(spans_override)
        else:
            candidate_spans = list(_as_list(getattr(run, "spans", None))[span_start_count:])

        has_deep = False
        has_standard = False
        picked_model = ""
        in_tokens = out_tokens = total_tokens = 0
        for sp in candidate_spans:
            if not isinstance(sp, dict):
                continue
            sp_name = str(sp.get("name") or "")
            sp_type = str(sp.get("run_type") or "")
            attrs = _as_dict(sp.get("attributes"))
            if sp_type == "embedding" or attrs.get("role") == "embedding" or sp_name == "query_embedding":
                continue
            if sp_name in ("model.attempt", "model.route") or sp_type == "llm":
                m_name = str(attrs.get("model") or attrs.get("ls_model_name") or "")
                if m_name:
                    picked_model = m_name
                alias = str(attrs.get("alias") or attrs.get("profile") or "").lower()
                reason = str(attrs.get("reason") or "").lower()
                if "deep" in alias or (reason and reason not in ("standard", "standard_fallback", "contract_repair")):
                    has_deep = True
                else:
                    has_standard = True
                usage_obj = attrs.get("usage")
                if not isinstance(usage_obj, dict):
                    usage_obj = attrs.get("usage_metadata")
                if isinstance(usage_obj, dict):
                    u_in = usage_obj.get("input_tokens")
                    if u_in is None:
                        u_in = usage_obj.get("prompt_tokens")
                    u_out = usage_obj.get("output_tokens")
                    if u_out is None:
                        u_out = usage_obj.get("completion_tokens")
                    in_val = int(u_in or 0)
                    out_val = int(u_out or 0)
                    u_tot = usage_obj.get("total_tokens")
                    if u_tot is not None:
                        tot_val = int(u_tot or 0)
                    else:
                        tot_val = in_val + out_val
                    in_tokens += in_val
                    out_tokens += out_val
                    total_tokens += tot_val

        if has_deep:
            profile = "DEEP"
        elif has_standard or node_name in _LLM_DRIVEN_NODES:
            profile = "STANDARD"
        else:
            profile = "DETERMINISTIC"

        if not picked_model:
            if node_name in _LLM_DRIVEN_NODES:
                picked_model = "agent-llm"
            elif node_name == "vision_ocr":
                picked_model = "cloud-vision"
            else:
                picked_model = "deterministic-engine"

        estimated = False
        if total_tokens == 0 and (node_name in _LLM_DRIVEN_NODES or node_name in ("plan_update", "memory_update", "vision_ocr")):
            in_tokens = max(4, len(json.dumps(input_summary, ensure_ascii=False).encode("utf-8")) // 4)
            out_tokens = max(4, len(json.dumps(output_summary, ensure_ascii=False).encode("utf-8")) // 4)
            total_tokens = in_tokens + out_tokens
            estimated = True

        return {
            "model": picked_model,
            "profile": profile,
            "tokens": {"input_tokens": in_tokens, "output_tokens": out_tokens, "total_tokens": total_tokens, "estimated": estimated},
        }

    @staticmethod
    def _resolve_dag_node_status(node_name: str, state: dict) -> str:
        """Derive normalized DAG status string for a node from its state output."""
        if not isinstance(state, dict):
            return "PASS"
        if node_name == "input_guardrail":
            if state.get("is_safe") is False:
                return "BLOCKED"
            return "PASS"
        if node_name == "output_guardrail":
            out_g = state.get("output_guard")
            if (isinstance(out_g, dict) and out_g.get("is_safe") is False) or state.get("audit_status") == "BLOCKED":
                return "BLOCKED"
            if state.get("audit_status") == "CANCELED":
                return "CANCELED"
            return "PASS"
        if node_name == "answer_review":
            return str(state.get("audit_status") or "PASS")
        if node_name in ("prepare_interaction", "await_interaction"):
            if state.get("interaction"):
                return "AWAITING_INPUT"
            if state.get("audit_status") == "CANCELED":
                return "CANCELED"
            return "PASS"
        if node_name in ("react_action", "subagent", "skill_inspect"):
            last_act = state.get("last_action")
            if isinstance(last_act, dict) and last_act.get("status"):
                if str(last_act["status"]).upper() in ("SUCCESS", "COMPLETED"):
                    return "PASS"
                return str(last_act["status"])
        return "PASS"

    def _build_dag_node_event(
        self, run, node_name: str, state: dict, node_latency_ms: float = 0.0,
        elapsed_ms: float = 0.0, span_start_count: int = 0, spans_override: list | None = None, status_override: str | None = None,
    ) -> dict:
        """Construct a single DAG telemetry event record for a graph node execution."""
        stage_id = _NODE_TO_DAG_STAGE.get(str(node_name or "").strip(), "coordinator")
        in_sum, out_sum = self._build_node_io_summary(node_name, state)
        llm_meta = self._extract_node_llm_metrics(run, span_start_count, node_name, in_sum, out_sum, spans_override=spans_override)
        if status_override:
            node_status = str(status_override)
        else:
            node_status = self._resolve_dag_node_status(node_name, state)
        return {
            "stage_id": stage_id, "stage_label": _DAG_STAGE_LABELS.get(stage_id, stage_id),
            "node": node_name, "status": node_status,
            "latency_ms": round(float(node_latency_ms), 2), "elapsed_ms": round(float(elapsed_ms), 2),
            "model": llm_meta["model"], "profile": llm_meta["profile"], "tokens": llm_meta["tokens"],
            "input_summary": in_sum, "output_summary": out_sum,
        }

    def _aggregate_dag_telemetry(
        self, node_events: list, total_latency_ms: float = 0.0, state: dict | None = None, paused: bool = False
    ) -> dict:
        """Roll node events up into ordered stage metrics, token totals, profile, and retry counts."""
        stages = {
            sid: {
                "stage_id": sid, "label": _DAG_STAGE_LABELS[sid], "status": "IDLE",
                "executed": False, "call_count": 0, "latency_ms": 0.0, "model": "",
                "profile": "DETERMINISTIC",
                "tokens": {"input_tokens": 0, "output_tokens": 0, "total_tokens": 0, "estimated": False},
                "nodes": [], "input_summary": {}, "output_summary": {}, "executions": [],
            }
            for sid in _DAG_STAGE_ORDER
        }
        sum_in = sum_out = sum_total = retry_loops = 0
        any_estimated = False
        first_llm_model = first_deep_model = ""

        for evt in node_events:
            if not isinstance(evt, dict):
                continue
            sid = evt.get("stage_id") or "coordinator"
            if sid not in stages:
                continue
            st = stages[sid]
            st["executed"] = True
            st["call_count"] += 1
            st["latency_ms"] = round(st["latency_ms"] + float(evt.get("latency_ms") or 0.0), 2)
            st["status"] = str(evt.get("status") or "PASS")
            if sid == "answer_review" and st["status"] == "RETRY":
                retry_loops += 1

            evt_prof = str(evt.get("profile") or "DETERMINISTIC")
            evt_model = str(evt.get("model") or "")
            if evt_prof == "DEEP":
                st["profile"] = "DEEP"
                if evt_model:
                    st["model"] = evt_model
                    if not first_deep_model:
                        first_deep_model = evt_model
            elif evt_prof == "STANDARD":
                if st["profile"] != "DEEP":
                    st["profile"] = "STANDARD"
                if evt_model and (not st["model"] or st["model"] == "deterministic-engine"):
                    st["model"] = evt_model
                if evt_model and not first_llm_model:
                    first_llm_model = evt_model
            elif not st["model"]:
                st["model"] = evt_model

            tok = evt.get("tokens") or {}
            t_in = int(tok.get("input_tokens") or 0)
            t_out = int(tok.get("output_tokens") or 0)
            t_tot = int(tok.get("total_tokens") or 0)
            st["tokens"]["input_tokens"] += t_in
            st["tokens"]["output_tokens"] += t_out
            st["tokens"]["total_tokens"] += t_tot
            if bool(tok.get("estimated", False)):
                st["tokens"]["estimated"] = True
                any_estimated = True
            sum_in += t_in
            sum_out += t_out
            sum_total += t_tot

            node_name = str(evt.get("node") or "")
            if node_name and node_name not in st["nodes"]:
                st["nodes"].append(node_name)
            st["input_summary"] = dict(evt.get("input_summary") or {})
            st["output_summary"] = dict(evt.get("output_summary") or {})
            st["executions"].append({
                "node": node_name, "status": evt.get("status") or "PASS",
                "latency_ms": float(evt.get("latency_ms") or 0.0),
                "model": evt_model, "profile": evt_prof, "tokens": dict(tok),
            })

        if isinstance(state, dict):
            retry_loops = max(retry_loops, int(state.get("hallucination_retries") or 0))
        active_profile = "DETERMINISTIC"
        for sid in _DAG_STAGE_ORDER:
            if stages[sid]["profile"] == "DEEP":
                active_profile = "DEEP"
                break
            if stages[sid]["profile"] == "STANDARD":
                active_profile = "STANDARD"
        active_model = first_deep_model or first_llm_model or "deterministic-engine"
        if paused:
            audit_status = "AWAITING_INPUT"
        elif isinstance(state, dict) and state.get("audit_status"):
            audit_status = str(state["audit_status"])
        elif node_events:
            audit_status = str(node_events[-1].get("status") or "PASS")
        else:
            audit_status = "PASS"
        ttft_ms = 0.0
        if node_events:
            ttft_ms = float(node_events[0].get("latency_ms") or 0.0)
        return {
            "total_latency_ms": round(float(total_latency_ms), 2), "ttft_ms": round(ttft_ms, 2),
            "active_model": active_model, "active_profile": active_profile,
            "token_usage": {"input_tokens": sum_in, "output_tokens": sum_out, "total_tokens": sum_total, "estimated": any_estimated},
            "audit_status": audit_status, "retry_loops": retry_loops, "stages": stages, "node_events": list(node_events),
        }

    def _build_dag_from_run_and_state(
        self, run, state: dict, total_latency_ms: float = 0.0, paused: bool = False, previous_dag: dict | None = None
    ) -> dict:
        """Reconstruct DAG telemetry from trace spans or inferred state merged with prior DAG events."""
        if not isinstance(state, dict):
            state = {}
        raw_spans = []
        if run is not None:
            raw_spans = list(_as_list(getattr(run, "spans", None)))
        graph_spans = [sp for sp in raw_spans if isinstance(sp, dict) and str(sp.get("name") or "").startswith("graph.")]
        current_events = []

        if graph_spans:
            root_ns = next((sp["started_ns"] for sp in raw_spans if isinstance(sp, dict) and isinstance(sp.get("started_ns"), int)), None)
            for gsp in graph_spans:
                node_name = str(gsp.get("name") or "")[len("graph."):]
                g_sid = str(gsp.get("span_id") or "")
                child_spans = [
                    sp for sp in raw_spans
                    if isinstance(sp, dict) and (str(sp.get("parent_span_id") or "") == g_sid or str(sp.get("parent_run_id") or "") == g_sid)
                ]
                g_attrs = _as_dict(gsp.get("attributes"))
                g_status = None
                if node_name == "answer_review" and g_attrs.get("audit_status"):
                    g_status = str(g_attrs["audit_status"])
                elif gsp.get("status") == "suspended":
                    g_status = "AWAITING_INPUT"
                elif gsp.get("status") == "error":
                    g_status = "ERROR"
                elif not paused and node_name in ("prepare_interaction", "await_interaction"):
                    if state.get("audit_status") == "CANCELED":
                        g_status = "CANCELED"
                    else:
                        g_status = "PASS"
                elapsed_ms = 0.0
                if isinstance(gsp.get("started_ns"), int) and root_ns is not None:
                    elapsed_ms = round(max(0.0, (gsp["started_ns"] - root_ns) / 1_000_000.0), 2)
                dur_ms = float(gsp.get("duration_ms") or 0.0)
                current_events.append(
                    self._build_dag_node_event(
                        run, node_name, state, node_latency_ms=dur_ms, elapsed_ms=round(elapsed_ms + dur_ms, 2),
                        spans_override=child_spans, status_override=g_status,
                    )
                )
        else:
            inferred = []
            if "is_safe" in state or "input_guard" in state:
                inferred.append("input_guardrail")
            if state.get("query_hints"):
                inferred.append("context_prepare")
            if state.get("intent") or state.get("plan") or state.get("execution_steps") or state.get("final_answer"):
                inferred.append("deep_decide")
            if state.get("tool_outputs") or state.get("retrieved_chunks") or state.get("delegations"):
                inferred.append("react_action")
            if paused or state.get("interaction") or state.get("human_replies") or state.get("accepted_interaction_id"):
                inferred.extend(("prepare_interaction", "await_interaction"))
            if (state.get("reviews") or (state.get("audit_status") and not paused)) and (state.get("audit_status") != "BLOCKED" or state.get("reviews")):
                inferred.append("answer_review")
            if state.get("output_guard") or (state.get("final_answer") and not paused):
                inferred.append("output_guardrail")
            if not inferred and state.get("audit_status") == "ERROR":
                inferred.append("input_guardrail")
            per_ms = None
            if inferred and total_latency_ms > 0:
                per_ms = round(float(total_latency_ms) / len(inferred), 2)
            running_elapsed = 0.0
            for n_name in inferred:
                if per_ms is not None:
                    node_ms = per_ms
                else:
                    node_ms = float(_DEFAULT_NODE_LATENCIES.get(n_name, 5.0))
                running_elapsed = round(running_elapsed + node_ms, 2)
                st_override = None
                if not paused and n_name in ("prepare_interaction", "await_interaction"):
                    if state.get("audit_status") == "CANCELED":
                        st_override = "CANCELED"
                    else:
                        st_override = "PASS"
                current_events.append(self._build_dag_node_event(None, n_name, state, node_latency_ms=node_ms, elapsed_ms=running_elapsed, status_override=st_override))

        merged_events, prev_ms = self._seed_previous_dag_events(
            previous_dag, paused=paused, audit_status=str(state.get("audit_status") or "")
        )
        effective_total_ms = float(total_latency_ms or 0.0) + prev_ms
        node_events = merged_events + current_events
        present_stages = {str(e.get("stage_id") or "") for e in node_events if isinstance(e, dict)}
        if "input_guardrail" not in present_stages and (
            any(s in present_stages for s in ("coordinator", "workers_tools", "answer_review", "output_guardrail"))
            or "is_safe" in state or "input_guard" in state
        ):
            node_events.insert(0, self._build_dag_node_event(None, "input_guardrail", state, node_latency_ms=1.5, elapsed_ms=1.5))
            present_stages.add("input_guardrail")
        if not paused and state.get("final_answer"):
            if state.get("is_safe", True) is not False and state.get("audit_status") not in ("BLOCKED", "CANCELED", "ERROR"):
                for req_stage, req_node in (("coordinator", "deep_decide"), ("answer_review", "answer_review"), ("output_guardrail", "output_guardrail")):
                    if req_stage not in present_stages:
                        node_events.append(self._build_dag_node_event(None, req_node, state, node_latency_ms=5.0, elapsed_ms=round(effective_total_ms, 2)))
                        present_stages.add(req_stage)
            elif "output_guardrail" not in present_stages:
                node_events.append(self._build_dag_node_event(None, "output_guardrail", state, node_latency_ms=1.5, elapsed_ms=round(effective_total_ms, 2)))
                present_stages.add("output_guardrail")
        if effective_total_ms <= 0.0 and node_events:
            effective_total_ms = round(sum(float(e.get("latency_ms") or 0.0) for e in node_events if isinstance(e, dict)), 2)
        return self._aggregate_dag_telemetry(node_events, total_latency_ms=effective_total_ms, state=state, paused=paused)

    # Delegated session history & trace persistence APIs (backed by SessionStore)

    def save_debug_trace_record(self, record: dict, session_id: str = "") -> None:
        """Persist a debug trace record via SessionStore."""
        self.session_store.save_debug_trace_record(record, session_id=session_id)

    def list_persisted_debug_traces(self, session_ref: str | None = None, session_id: str | None = None, scope: str = "session", limit: int = 100) -> list[dict]:
        """List persisted debug trace records via SessionStore."""
        return self.session_store.list_persisted_debug_traces(session_ref=session_ref, session_id=session_id, scope=scope, limit=limit)

    def count_persisted_debug_traces(self, session_ref: str | None = None, session_id: str | None = None, scope: str = "session") -> int:
        """Count persisted debug trace records via SessionStore."""
        return self.session_store.count_persisted_debug_traces(session_ref=session_ref, session_id=session_id, scope=scope)

    def get_persisted_debug_trace(self, trace_id: str) -> dict | None:
        """Fetch a single persisted debug trace record via SessionStore."""
        return self.session_store.get_persisted_debug_trace(trace_id)

    def clear_persisted_debug_traces(self, session_ref: str | None = None, session_id: str | None = None, exclude_trace_ids: set[str] | None = None) -> int:
        """Delete persisted debug trace records via SessionStore."""
        return self.session_store.clear_persisted_debug_traces(session_ref=session_ref, session_id=session_id, exclude_trace_ids=exclude_trace_ids)

    def record_session_turn(self, session_id: str, user_query: str, result_payload: dict, trace_id: str = "", turn_id: str = "", allow_title_upgrade: bool = True) -> str:
        """Record a completed or paused session turn via SessionStore."""
        return self.session_store.record_session_turn(session_id, user_query, result_payload, trace_id=trace_id, turn_id=turn_id, allow_title_upgrade=allow_title_upgrade)

    def list_sessions(self, search_query: str = "", limit: int = 100, *, session_prefix: str = "") -> dict:
        """List persisted chat sessions matching optional search text and prefix."""
        return self.session_store.list_sessions(search_query=search_query, limit=limit, session_prefix=session_prefix)

    def get_session_detail(self, session_id: str) -> dict | None:
        """Retrieve full conversation history, telemetry, and pending interaction for a session."""
        return self.session_store.get_session_detail(session_id)

    def create_session(self, session_id: str | None = None, title: str = "") -> dict:
        """Create or retrieve a session metadata entry via SessionStore."""
        return self.session_store.create_session(session_id=session_id, title=title)

    def update_session_meta(self, session_id: str, title: str | None = None) -> dict | None:
        """Update session metadata (such as title) via SessionStore."""
        return self.session_store.update_session_meta(session_id, title=title)

    def delete_session(self, session_id: str) -> bool:
        """Delete a session and its persisted history under the session lock."""
        with self._session_lock(session_id):
            return self.session_store.delete_session(session_id)
