# -*- coding: utf-8 -*-
"""
Global Configuration Aggregator and Path Configuration.
Module-specific parameters are maintained independently in each module's config folder.
Complies with 0% Regex Law, Zero Ternary Law.
"""

from agent_banking.core.config.settings import CoreConfig
from agent_banking.core.environment import ROOT_DIR


def _resolve_relpath(relpath):
    target = ROOT_DIR
    for part in str(relpath).replace("\\", "/").split("/"):
        if part:
            target = target / part
    return target


_paths = CoreConfig.CORE_PATHS

retrieval_dir = _resolve_relpath(_paths["retrieval_dataset_relpath"])
dataset_abank_dir = _resolve_relpath(_paths["dataset_abank_relpath"])
chunking_input_dir = _resolve_relpath(_paths["chunking_input_relpath"])
chunking_output_dir = _resolve_relpath(_paths["chunking_output_relpath"])
chunking_abank_dir = chunking_input_dir / _paths["chunking_abank_subdir"]

if not retrieval_dir.exists():
    retrieval_dir = dataset_abank_dir

if chunking_abank_dir.exists():
    chunking_dir = chunking_abank_dir
elif chunking_input_dir.exists():
    chunking_dir = chunking_input_dir
else:
    chunking_dir = dataset_abank_dir

if chunking_dir.exists():
    active_dataset_dir = chunking_dir
else:
    active_dataset_dir = dataset_abank_dir


class PathConfig:
    """Core path definitions for dataset, storage, and tracing."""
    ROOT_DIR = ROOT_DIR
    RETRIEVAL_DATASET_DIR = retrieval_dir
    CHUNKING_INPUT_DIR = chunking_input_dir
    CHUNKING_OUTPUT_DIR = chunking_output_dir
    CHUNKING_DATASET_DIR = chunking_dir
    DATASET_DIR = active_dataset_dir
    STORAGE_DIR = _resolve_relpath(_paths["storage_relpath"])
    TRACE_DIR = _resolve_relpath(_paths["trace_relpath"])


from agent_banking.config.settings import settings
from agent_banking.core.models import model_primary
from agent_banking.tracing.config.settings import TracingConfig

from agent_banking.skills.config.settings import SkillsConfig
from agent_banking.tools.config.settings import ToolsConfig


def _storage_compat_attrs() -> dict:
    emb = settings.section("embedding")
    vdb = settings.section("vector_db")
    ret = settings.section("retrieval")
    rr = settings.section("reranking")
    gd = settings.section("guardrails")
    ag = settings.section("agent")
    ck = settings.section("chunking")
    try:
        emb_primary = model_primary("embedding")
        emb_model = emb_primary.model
        emb_url = emb_primary.url
    except Exception:
        emb_model = settings.env("EMBEDDING_MODEL")
        emb_url = settings.env("EMBEDDING_URL")
    try:
        ag_primary = model_primary("agent")
        ag_model = ag_primary.model
        ag_url = ag_primary.url
        ag_key = ag_primary.api_key
    except Exception:
        ag_model = ""
        ag_url = ""
        ag_key = ""
    return {
        "EMBEDDING_MODEL_1024": emb_model,
        "EMBEDDING_URL": emb_url,
        "EMBEDDING_DIM": int(settings.env("EMBEDDING_DIM") or emb["embedding_dim"]),
        "BATCH_SIZE": int(emb["batch_size"]),
        "QDRANT_COLLECTION": settings.env("QDRANT_COLLECTION") or str(vdb["collection_name"]),
        "QDRANT_STORAGE_PATH": str(vdb["qdrant_storage_path"]),
        "QDRANT_SERVER_URL": settings.env("ABANK_QDRANT_SERVER_URL", "").strip(),
        "QDRANT_SERVER_API_KEY": settings.secret("ABANK_QDRANT_SERVER_API_KEY").get_secret_value(),
        "BM25_K1": float(ret["bm25_k1"]),
        "BM25_B": float(ret["bm25_b"]),
        "BREADCRUMB_BOOST": float(ret["breadcrumb_boost"]),
        "HYBRID_TOP_K": int(settings.env("HYBRID_TOP_K") or ret["hybrid_top_k"]),
        "HYBRID_CANDIDATE_K": int(settings.env("HYBRID_CANDIDATE_K") or ret["hybrid_candidate_k"]),
        "RRF_K": int(ret["rrf_k"]),
        "DENSE_WEIGHT": float(ret["dense_weight"]),
        "RERANK_TOP_K": int(settings.env("RERANK_TOP_K") or rr["rerank_top_k"]),
        "RERANKER_MODEL": settings.env("RERANKER_MODEL"),
        "ENABLE_SEMANTIC_GUARDRAIL": settings.flag("ENABLE_SEMANTIC_GUARDRAIL", bool(gd["enable_semantic_guardrail"])),
        "SEMANTIC_SIMILARITY_THRESHOLD": float(settings.env("SEMANTIC_SIMILARITY_THRESHOLD") or gd["semantic_similarity_threshold"]),
        "ENABLE_INDIRECT_INJECTION_SCAN": settings.flag("ENABLE_INDIRECT_INJECTION_SCAN", bool(gd["enable_indirect_injection_scan"])),
        "REQUIRE_INDEX_READY": settings.flag("REQUIRE_INDEX_READY", bool(gd["require_index_ready"])),
        "MAX_LOAN_AMOUNT_VND": int(settings.env("MAX_LOAN_AMOUNT_VND") or gd["max_loan_amount_vnd"]),
        "MAX_LOAN_TENURE_MONTHS": int(settings.env("MAX_LOAN_TENURE_MONTHS") or gd["max_loan_tenure_months"]),
        "MIN_SAVINGS_AMOUNT_VND": int(settings.env("MIN_SAVINGS_AMOUNT_VND") or gd["min_savings_amount_vnd"]),
        "DECISION_CACHE_MAX_SIZE": int(settings.env("DECISION_CACHE_MAX_SIZE") or gd["decision_cache_max_size"]),
        "AGENT_LLM_MODEL": ag_model,
        "AGENT_LLM_BASE_URL": ag_url,
        "AGENT_LLM_API_KEY": ag_key,
        "KNOWLEDGE_PUBLICATION_SCOPE": settings.env("ABANK_KNOWLEDGE_SCOPE") or str(ag.get("knowledge_publication_scope", "")),
        "ABANK_QDRANT_STORAGE_PATH": settings.env("ABANK_QDRANT_STORAGE_PATH") or str(ag.get("qdrant_storage_path", "")),
        "MAX_ACTIONS": int(ag["max_actions"]),
        "MAX_DELEGATIONS": int(ag["max_delegations"]),
        "MAX_WORKER_ACTIONS": int(ag["max_worker_actions"]),
        "MAX_REVISIONS": int(ag["max_revisions"]),
        "MAX_INTERACTIONS": int(ag["max_interactions"]),
        "MAX_ACTIVE_SKILL_BYTES": int(ag["max_active_skill_bytes"]),
        "MAX_EVIDENCE": int(ag["max_evidence"]),
        "RECENT_MESSAGES": int(ag["recent_messages"]),
        "MAX_HISTORY_MESSAGES": int(ag["max_history_messages"]),
        "MAX_HISTORY_CHARS": int(ag["max_history_chars"]),
        "MAX_NOTES": int(ag["max_notes"]),
        "MAX_COMPACT_PER_TURN": int(ag["max_compact_per_turn"]),
        "AGENT_CONTEXT_BYTES": int(settings.env("AGENT_CONTEXT_BYTES") or ag["context_bytes_default"]),
        "CHUNK_MAX_SIZE": ck["chunk_max_size"],
        "KEEP_TABLE_ATOMIC": ck["keep_table_atomic"],
        "CHUNK_SIZE_TOKENS": ck["chunk_size_tokens"],
        "CHUNK_MAX_TOKENS": ck["chunk_max_tokens"],
        "CHUNK_MIN_TOKENS": ck["chunk_min_tokens"],
        "CHUNK_SEARCH_LANGUAGE": ck["search_language"],
        "OVERLAP_TOKENS": ck["overlap_tokens"],
        "TABLE_ROWS_PER_CHUNK": ck["table_rows_per_chunk"],
        "OCR_WORKERS": ck["ocr_workers"],
    }


_STORAGE_COMPAT = _storage_compat_attrs()


class Config(
    PathConfig,
    CoreConfig,
    TracingConfig,
    SkillsConfig,
    ToolsConfig
):
    """Unified Config class aggregating all modular configurations."""

    locals().update(_STORAGE_COMPAT)
