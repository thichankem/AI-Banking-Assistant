# AI Banking Assistant (A-Bank)

A concise, production-oriented Agentic RAG banking assistant built with **FastAPI**, **LangGraph**, **Qdrant**, **BM25 Hybrid Retrieval**, **Temporal Policy Versioning**, **Policy Graph**, **Cloud Vision Attachment Analysis**, and deterministic **Excel / Visualization / Guardrail** pipelines.

## Key Capabilities

- **Agentic Orchestration**: LangGraph state machine (`deep` coordinator + isolated worker subagents) with persistent SQLite checkpoints, multi-turn clarification/confirmation cards (HITL), session memory, independent draft review, and strict citation verification.
- **Hybrid RAG & Temporal Retrieval**: Qdrant dense embeddings fused with Okapi BM25 via Reciprocal Rank Fusion (RRF), cloud cross-encoder reranking with domain bonuses, effective-date policy resolution, and verified one-hop policy graph traversal.
- **Universal Document Chunking**: Layout-aware extraction and chunking for PDF, DOCX, and XLSX workbooks with cloud OCR/vision review, table preservation, source-span provenance, and exact tokenizer budgeting.
- **Safety Guardrails**: Rule-based and semantic input screening, indirect prompt-injection filtering, tool argument validation, and fail-closed output redaction.
- **15 Tools & 12 Skills**: MCP-style YAML-defined tools and Agent Skills covering RAG search, structured Excel fee/network lookups, loan amortization, savings simulation, biometric compliance (Decision 2345), support ticket drafts, legal web search, and inline charts/diagrams/simulators.
- **Web UI & Observability**: Streaming SSE chat interface with multi-session history, image attachments, voice input, PDF/DOCX/XLSX citation viewer, operator queues, and a live LangSmith-compatible Debug & Tracing Inspector.

## Architecture Snapshot

```mermaid
flowchart TD
    UI["Web UI & Citation Viewer (frontend/)"] --> API["FastAPI Server (main.py)"]
    API --> GR["Guardrails (agent_banking/guardrails/)"]
    GR --> AG["LangGraph Deep Agent (agent_banking/agent/)"]
    AG --> TL["15 Tools & 12 Skills (tools/ & skills/)"]
    TL --> RET["Hybrid RAG + Temporal + Policy Graph (retrieval/ & reranking/)"]
    RET --> VDB["Qdrant + BM25 Store (vector_db/)"]
    AG --> REV["Independent Review & Output Guardrail"]
    REV --> TR["LangSmith & Local Trace Store (tracing/)"]
    ING["PDF / DOCX / XLSX Corpus"] --> CHK["Universal Chunker (chunking/)"]
    CHK --> EMB["Cloud Embedder + Cache (embedding/)"]
    EMB --> VDB
```

See [ARCHITECTURE.md](ARCHITECTURE.md) for detailed request, agent, retrieval, and ingestion diagrams.

## Requirements

- **Python** `>= 3.11` (`uv` or `pip`)
- **Node.js** `>= 22.12` (only required when rebuilding `frontend/visualizations/dist/`)
- OpenAI-compatible cloud API endpoints for chat, embeddings, reranking, and optional vision/decision models

## Quick Start

1. **Install dependencies**:
   ```bash
   uv sync --locked
   # or: pip install -r requirements.txt
   ```
2. **Configure environment**:
   Copy `.env.example` to `.env` and populate `API_KEY`, `BASE_URL`, `MODEL`, `EMBEDDING_MODEL`, and `RERANKER_MODEL` (plus `TOKENIZER_URL` or `CHUNKING_TOKENIZER_PATH` if the verified tokenizer is not cached yet).
3. **Rebuild frontend visualization bundles** (only needed if editing `frontend/visualizations/`):
   ```bash
   npm --prefix frontend/visualizations ci
   npm --prefix frontend/visualizations run build
   ```
4. **Run the server**:
   ```bash
   uv run --locked python main.py
   ```
   Open `http://127.0.0.1:8000` (Web UI), `http://127.0.0.1:8000/docs` (OpenAPI), and `GET /api/ready` (index readiness).

## CLI Entrypoints

| Command | Purpose |
| --- | --- |
| `python main.py` | Start the FastAPI server and Web UI |
| `python -m agent_banking.knowledge_builder` | Chunk, embed, and index PDF, DOCX, and XLSX sources |
| `python -m agent_banking.retrieval.policy_graph <links.json>` | Load verified policy links into SQLite |
| `python -m agent_banking.core.workspace_access` | Create or manage hashed customer/operator accounts |
| `python -m agent_banking.core.knowledge_release` | Approve or roll back indexed knowledge releases |

## API Endpoints

| Group | Routes |
| --- | --- |
| **Chat & HITL** | `POST /api/agent/chat`, `POST /api/agent/stream`, `POST /api/agent/resume`, `POST /api/agent/resume/stream`, `POST /api/agent/status`, `POST /api/chat` |
| **Sessions & Status** | `GET/POST /api/sessions`, `GET/PATCH/DELETE /api/sessions/{session_id}`, `GET /api/config`, `GET /api/persona/profiles`, `GET /api/ready`, `GET /api/access` |
| **Documents & Vision** | `GET /api/documents/file`, `GET /api/documents/pdf`, `/pdf/manifest`, `/pdf/page`, `/pdf/region`, `/pdf/search`, `POST /api/documents/pdf/locate`, `GET /api/documents/docx/preview`, `/docx/media`, `/xlsx/preview`, `GET /api/assets/{asset_id}`, `POST /api/vision/analyze` |
| **Workspace Ops** | `POST /api/answer-feedback`, `GET /api/operator/feedback`, `PATCH /api/operator/feedback/{report_id}`, `GET/POST /api/support/tickets`, `GET /api/support/tickets/{ticket_id}`, `POST /api/support/tickets/{ticket_id}/retry`, `GET /api/operator/tickets`, `PATCH /api/operator/tickets/{ticket_id}` |
| **Observability** | `GET/DELETE /api/debug/traces`, `GET /api/debug/traces/{trace_id}` |

## Repository Layout

```text
main.py                      FastAPI entrypoint
agent_banking/
  agent/                     LangGraph coordinator, deep/react loops, context, charts & simulators
  agent_pipeline.py          Stateful session and streaming orchestration wrapper
  chunking/                  Universal PDF/DOCX/XLSX extraction, enrichment, planning & publication
  config/                    Centralized settings.py, app.yaml & prompt_defaults/
  core/                      Chat clients, fallback routing, rate limiting, caching, workspace & releases
  document_viewer.py         PDF/DOCX/XLSX evidence preview and citation highlighter
  embedding/                 Cloud embedding client with SQLite cache
  guardrails/                Rule, semantic, indirect-injection & tool guardrails
  knowledge_builder.py       End-to-end document ingestion and indexing CLI
  pipeline.py                RAG pipeline facade
  reranking/                 Cloud cross-encoder reranker with metadata scoring
  retrieval/                 Hybrid dense/BM25 retriever, temporal policy versions & policy graph
  session_store.py           Persistent SQLite session store
  skills/                    12 Agent Skills (SKILL.md + runtime bindings) and registry
  tools/                     15 MCP-style tools (tool.yaml + runtime.yaml), RAG & Excel engines
  tracing/                   LangSmith integration & offline trace store
  vector_db/                 Qdrant dense + BM25 storage layer
  vision_attachments.py      Cloud Vision attachment validation, privacy screening & OCR
  web_operations.py          Workspace access, feedback & support ticket routes
frontend/                    Web UI (chat, citation viewer, simulator, debug trace inspector)
```

## Documentation

- [ARCHITECTURE.md](ARCHITECTURE.md) — System architecture, LangGraph flow, RAG pipeline, and security model
- [CONTRIBUTING.md](CONTRIBUTING.md) — Mandatory coding standards, extension workflow, and contribution checklist
- [agent_banking/agent/README.md](agent_banking/agent/README.md) — Agent runtime, HITL cards, routing, tools/skills, and workspace operations
- [agent_banking/chunking/README.md](agent_banking/chunking/README.md) — Universal document chunking, Excel lookup, and policy versioning
