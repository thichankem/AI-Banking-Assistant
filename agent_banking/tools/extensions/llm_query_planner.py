# -*- coding: utf-8 -*-
"""Model-First LLM Query Planner (Cloud LLM with SQLite WAL Cache).

Replaces rigid hardcoded synonym/split hacks with semantic query rewriting,
sub-query decomposition, dual-track domain intent routing, and adaptive dense weight.

COMPLIANCE WITH GEMINI.md:
- 0% REGEX LAW: Pure string methods only.
- ZERO TERNARY LAW: Explicit if/else statements only.
- NO __INIT__.PY: Direct module imports.
"""

from agent_banking.config.settings import settings
from agent_banking.core.llm_rag_cache import call_rag_llm_json, rag_llm_available
from jsonschema import Draft202012Validator

_QP_CFG = settings.get("tools.query_planner")
_PLANNER_CACHE_NAMESPACE = str(_QP_CFG["cache_namespace"])
_PLANNER_SYSTEM_PROMPT = settings.prompt("tools.query_planner_system")
_PLAN_VALIDATOR = Draft202012Validator({
    "type": "object",
    "required": ["rewritten_query"],
    "properties": {
        "rewritten_query": {"type": "string", "minLength": 1},
        "sub_queries": {"type": "array", "items": {"type": "string"}},
        "semantic_terms": {"type": "array", "items": {"type": "string"}},
        "needs_app_guide": {"type": "boolean"},
        "needs_policy_doc": {"type": "boolean"},
        "needs_fee_schedule": {"type": "boolean"},
        "needs_network_lookup": {"type": "boolean"},
        "dense_weight": {"type": "number"},
    },
})


class LLMQueryPlanner:
    """Semantic query analyzer powered by configured LLM with persistent WAL cache."""

    def __init__(self, cache_db_path=None, chat_client=None, use_llm=True):
        """Configure optional cache path, chat client override, and LLM enable flag."""
        self.cache_db_path = cache_db_path
        self.chat_client = chat_client
        self.use_llm = bool(use_llm)

    def _is_enabled(self) -> bool:
        """Return True when LLM planning is enabled and a client or configured model is available."""
        if not self.use_llm:
            return False
        if self.chat_client is not None:
            return True
        return rag_llm_available(str(_QP_CFG["model_module"]))

    def plan(self, query: str) -> dict:
        """Analyze query with the cached LLM planner and return normalized routing and rewrite hints."""
        clean = " ".join(str(query or "").split())
        if not clean:
            return {
                "rewritten_query": "",
                "sub_queries": [],
                "needs_app_guide": False,
                "needs_policy_doc": True,
                "needs_fee_schedule": False,
                "needs_network_lookup": False,
                "dense_weight": 0.5,
                "semantic_terms": [],
                "method": "empty",
            }
        if not self._is_enabled():
            return {
                "rewritten_query": clean,
                "sub_queries": [],
                "needs_app_guide": False,
                "needs_policy_doc": True,
                "needs_fee_schedule": False,
                "needs_network_lookup": False,
                "dense_weight": 0.5,
                "semantic_terms": [],
                "method": "offline_disabled",
            }

        raw = call_rag_llm_json(
            namespace=_PLANNER_CACHE_NAMESPACE,
            seed_key=clean,
            system_prompt=_PLANNER_SYSTEM_PROMPT,
            user_prompt=f"Cau hoi: {clean}",
            max_tokens=int(_QP_CFG["max_tokens"]),
            temperature=float(_QP_CFG["temperature"]),
            cache_db_path=self.cache_db_path,
            chat_client=self.chat_client,
            validator=lambda d: _PLAN_VALIDATOR.is_valid(d) and bool(d["rewritten_query"].strip()),
        )
        if not isinstance(raw, dict):
            return {
                "rewritten_query": clean,
                "sub_queries": [],
                "needs_app_guide": False,
                "needs_policy_doc": True,
                "needs_fee_schedule": False,
                "needs_network_lookup": False,
                "dense_weight": 0.5,
                "semantic_terms": [],
                "method": "llm_fallback",
            }

        rewritten = str(raw.get("rewritten_query") or clean).strip()
        if not rewritten:
            rewritten = clean

        sub_queries = []
        raw_subs = raw.get("sub_queries")
        if isinstance(raw_subs, list):
            for item in raw_subs[:2]:
                s = " ".join(str(item or "").split()).strip()
                if s and s.casefold() != clean.casefold() and s not in sub_queries:
                    sub_queries.append(s)

        semantic_terms = []
        raw_terms = raw.get("semantic_terms")
        if isinstance(raw_terms, list):
            for term in raw_terms[:6]:
                t = " ".join(str(term or "").split()).strip()
                if t and t not in semantic_terms:
                    semantic_terms.append(t)

        try:
            dw = float(raw.get("dense_weight", 0.5))
        except (TypeError, ValueError):
            dw = 0.5
        if dw < 0.35:
            dw = 0.35
        if dw > 0.70:
            dw = 0.70

        return {
            "rewritten_query": rewritten,
            "sub_queries": sub_queries,
            "needs_app_guide": raw.get("needs_app_guide", False),
            "needs_policy_doc": raw.get("needs_policy_doc", True),
            "needs_fee_schedule": raw.get("needs_fee_schedule", False),
            "needs_network_lookup": raw.get("needs_network_lookup", False),
            "dense_weight": round(dw, 2),
            "semantic_terms": semantic_terms,
            "method": "llm_model",
        }
