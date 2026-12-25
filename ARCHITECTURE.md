# Architecture

This document describes the runtime architecture, data flows, and security boundaries of the **AI Banking Assistant (A-Bank)**.

## 1. High-Level System Overview

```mermaid
flowchart LR
    Client["Web Browser / API Client"] --> FastAPI["FastAPI Server (main.py)"]
    FastAPI --> Access["Workspace Auth (core/workspace_access.py)"]
    Access --> Pipeline["Agent Pipeline (agent_pipeline.py)"]
    Pipeline --> Graph["LangGraph Engine (agent/graph.py)"]
    Graph --> GuardIn["Input & Semantic Guardrails"]
    GuardIn --> Deep["Deep Coordinator & Subagents (agent/deep.py)"]
    Deep --> Tools["Tool & Skill Registries (tools/, skills/)"]
    Tools --> Retrieval["Hybrid RAG + Temporal + Graph (retrieval/, reranking/)"]
    Retrieval --> Store["Qdrant + BM25F (vector_db/qdrant_store.py)"]
    Deep --> Review["Independent Grounding Review"]
    Review --> GuardOut["Output Guardrail & Citation Formatter"]
    GuardOut --> Trace["LangSmith / Offline Tracer (tracing/tracer.py)"]
    FastAPI --> Viewer["Document Evidence Viewer (document_viewer.py)"]
    Viewer --> Store
```

## 2. Chat & HITL Request Lifecycle

```mermaid
sequenceDiagram
    participant U as User (Web UI)
    participant API as FastAPI (/api/agent/stream)
    participant G as LangGraph + SQLite Checkpoint
    participant R as Hybrid RAG & Tools
    participant V as Independent Reviewer

    U->>API: POST message (+ optional image attachments)
    API->>API: Validate & screen attachments via Cloud Vision
    API->>G: Stream state turn (session_id)
    G->>G: input_guardrail -> context_prepare
    G->>G: deep_decide (coordinator LLM)
    alt Missing required parameter
        G-->>U: SSE awaiting_input (clarify/confirm card)
        U->>API: POST /api/agent/resume (interaction_id, choice)
        API->>G: Resume from SQLite checkpoint
    else Needs evidence or calculation
        G->>R: react_action / subagent / skill_inspect
        R-->>G: Verified passages, Excel rows, or tool outputs
        G->>G: deep_decide (draft final answer)
    end
    G->>V: answer_review (grounding, numeric, citation check)
    opt Revision needed
        V-->>G: Feedback & specific claim issues (retry loop)
    end
    G->>G: output_guardrail (PII & safety screening)
    G-->>U: SSE done (answer, citations, visualization, trace_id)
```

## 3. Document Ingestion & Hybrid Retrieval

1. **Extraction (`chunking/universal/extraction/`)**:
   - **PDF**: Renders pages to images for cloud OCR/vision extraction, keeping page numbers, tables, figures, and OCR confidence warnings.
   - **DOCX**: Parses OpenXML natively (headings, tables, equations, captions, footnotes) with optional embedded-image OCR.
   - **XLSX**: Extracts visible worksheets with sheet names, A1 cell ranges, structured row payloads, and skipped-formula logs.
2. **Enrichment & Planning (`enrichment/`, `planning/`, `text/`)**:
   - Builds hierarchical breadcrumbs, attaches surrounding context, scores semantic boundaries, enforces exact tokenizer budgets, and outputs the 13-field universal chunk schema.
3. **Indexing (`embedding/embedder.py`, `vector_db/qdrant_store.py`)**:
   - Generates normalized dense embeddings via cloud API with SQLite caching (`embedding_cache.db`).
   - Persists vectors and keyword payload indexes in Qdrant while maintaining an in-memory multi-field Okapi BM25F inverted index.
4. **Retrieval & Reranking (`retrieval/`, `reranking/`)**:
   - Normalizes banking queries and resolves temporal `as_of` policy revisions (`policy_versions.py`).
   - Fuses dense Qdrant hits and BM25F hits via Reciprocal Rank Fusion (RRF), diversifies candidates across sources, expands verified one-hop policy links (`policy_graph.py`), and reranks via cloud cross-encoder with domain/code/year bonuses.
   - Supports deterministic row-level Excel filtering and aggregation (`tools/excel_rows.py`, `tools/excel_fee_search.py`).

## 4. Guardrails & Security Boundaries

| Layer | Module | Responsibility |
| --- | --- | --- |
| **Input screening** | `guardrails/rag_guardrails.py`, `semantic_guardrail.py` | Detects prompt injection, credential leaks, fraud/eKYC bypass attempts, and off-topic queries using rule and embedding similarity checks |
| **Indirect injection** | `guardrails/indirect_injection_guardrail.py` | Scans retrieved passages and attachment OCR text before agent consumption |
| **Tool enforcement** | `guardrails/tool_guardrail.py`, `tools/tool_registry.py` | Fail-closed whitelist, JSON Schema Draft 2020-12 input/output validation, numeric bounds, and confirmation gating for ticket/transfer actions |
| **Config & secret masking** | `config/settings.py` | Single environment-reading entrypoint; wraps credentials in `MaskedSecret` and redacts tokens, headers, and provider URLs from logs, traces, and API responses |
| **Attachment privacy** | `core/attachment_privacy.py`, `vision_attachments.py` | Validates MIME/size/count (max 3 images, 5 MB each) and screens sensitive data before sending to Cloud Vision |

## 5. Configuration & Model Routing

- All operational parameters reside in `agent_banking/config/app.yaml`.
- All default prompts reside in `agent_banking/config/prompt_defaults/*.yaml` and can be overridden in `agent_banking/config/prompts/` (git-ignored).
- `core/model_routing.py` and `core/fallback.py` handle `STANDARD`/`DEEP` profile selection (when `AUTO_MODEL_ROUTING=true`), retries, circuit breaking, and cross-process SQLite rate limiting (`core/cloud_rate_limit.py`).

## 6. Observability & Persistence

- **Sessions**: `session_store.py` stores conversation metadata and messages in SQLite; LangGraph checkpoints store resumable turn state.
- **Traces**: `tracing/tracer.py` synchronizes turn, node, `model.attempt`, RAG, and document spans to LangSmith when enabled, or uses an offline no-network client locally.
- **Visualizations**: `agent/visualization.py`, `agent/simulator.py`, and `agent/visual_layout.py` validate declarative ECharts, Mermaid, and calculator schemas before `frontend/visualization.js` renders them client-side.
