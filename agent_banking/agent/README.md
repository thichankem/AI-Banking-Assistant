# Agent Runtime & Workspace Guide

This guide covers startup, human-in-the-loop (HITL) interactions, extending tools and skills, interactive visualizations, automatic cloud model routing, observability, and workspace operations.

## Fresh Checkout Setup

1. Install dependencies from `uv.lock`:
   ```bash
   uv sync --locked
   ```
2. Copy `.env.example` to `.env` and fill in your cloud API provider credentials and model names.
3. For embedding and retrieval, configure `TOKENIZER_URL` or `CHUNKING_TOKENIZER_PATH` pointing to a tokenizer matching the SHA-256 hash recorded in `agent_banking/config/app.yaml`.
4. Launch the server:
   ```bash
   uv run --locked python main.py
   ```
   Open `http://127.0.0.1:8000` in your browser.

Default prompts live in `agent_banking/config/prompt_defaults/`. To override keys locally without editing tracked files, place a YAML file with the same name under `agent_banking/config/prompts/` (git-ignored).

When running under WSL with the repository on a Windows mount, point `ABANK_CLOUD_RATE_LIMIT_DB` to a file on the Linux filesystem (for example `/home/<user>/.cache/abank/cloud_requests.db`). All processes sharing the same cloud API quota should share that SQLite path.

## Answering Agent Clarification & Confirmation Cards

In the Web UI, pick one option (or multiple when `multi_select` is enabled) directly inside the card whenever the agent requests clarification or confirmation. Use **Other** to supply custom clarification text, or **Cancel request** / **Do not continue** to abort. Reloading the same tab restores pending cards from the SQLite checkpoint.

For programmatic clients:
- Synchronous chat returns `status: "awaiting_input"`, and SSE streaming ends with an `awaiting_input` event.
- Send `session_id`, `interaction_id` (from `interaction.id`), and `choice_id` (or `choice_ids` when `interaction.multi_select` is `true`) to `POST /api/agent/resume` (or `/api/agent/resume/stream`). Include `text` when choosing `other`.
- Send `session_id` to `POST /api/agent/status` to retrieve the pending card or latest resumed result. Keep session IDs private.

## Charts, Diagrams, and Interactive Calculators

With Node.js `>= 22.12`, rebuild the frontend visualization bundles before starting FastAPI or packaging a release. Deploy the entire `frontend/` folder including `frontend/visualizations/dist/`.

```bash
npm --prefix frontend/visualizations ci
npm --prefix frontend/visualizations run build
```

When using a shared folder between Windows and WSL, run `npm ci` inside the target OS so `esbuild` installs the matching platform binary.

- **ECharts & Mermaid (`engine: "echarts" | "mermaid"`)**: The agent invokes `present_visualization` with schema version `1` and a structured `layout` tree. Follow-up messages can reference recent visuals via `update_of`, preserving original data and incrementing `revision`.
- **Interactive Simulator (`engine: "simulator"`, `kind: "calculator"`)**: Defines `inputs`, `calculations`, `assumptions`, and `layout`. The backend validates references and default evaluations before rendering; browser slider adjustments stay client-side in the active page.
- If deploying behind a strict CSP, allow same-origin module scripts and `blob:` in `img-src`.

## Adding a Tool

Tool metadata follows the [MCP Tool specification](https://modelcontextprotocol.io/specification/2025-11-25/server/tools) with JSON Schema Draft 2020-12. Runtime execution metadata stays in `runtime.yaml`.

1. Implement the handler under `agent_banking/tools/extensions/<module>.py`:
   ```python
   def estimate_copy_cost(pages: int) -> dict:
       """Estimate simulated document copy cost from page count."""
       return {"estimated_cost_vnd": pages * 1000, "simulation": True}
   ```
2. Create `agent_banking/tools/estimate_copy_cost/tool.yaml` (directory name must match `name`):
   ```yaml
   name: estimate_copy_cost
   title: Estimate Document Copy Cost
   description: Compute a simulated copy fee from the requested page count.
   inputSchema:
     type: object
     additionalProperties: false
     properties:
       pages: {type: integer, minimum: 1, maximum: 100}
     required: [pages]
   outputSchema:
     type: object
     properties:
       estimated_cost_vnd: {type: integer}
       simulation: {type: boolean}
     required: [estimated_cost_vnd, simulation]
   annotations:
     readOnlyHint: true
   ```
3. Add `agent_banking/tools/estimate_copy_cost/runtime.yaml`:
   ```yaml
   category: CALCULATION
   handler:
     module: agent_banking.tools.extensions.document_copy
     function: estimate_copy_cost
   policy:
     access: read_only
     workers: [financial_analysis]
   ```

The registry validates input schemas before and after guardrails, dispatches to the configured handler, and validates outputs before returning. Restart the server after modifying imported Python modules.

## Adding a Skill

Skills follow the [Agent Skills Open Standard](https://agentskills.io/specification). Each subdirectory under `agent_banking/skills/` contains a `SKILL.md` whose YAML frontmatter `name` matches the directory name:

```markdown
---
name: estimate-copy-cost
description: Estimate simulated copy fees when the customer supplies a page count.
metadata:
  a-bank-category: "OPERATIONS"
  a-bank-tool: "estimate_copy_cost"
---

# Estimate Copy Cost

Ask for the page count if missing. Call `estimate_copy_cost` with `pages` and clearly mark the output as simulated.
```

At turn start, the agent reads only skill names, descriptions, and categories. Calling `inspect_skill` loads `SKILL.md` and lists Markdown references in `references/`. Tool permissions remain enforced exclusively by `ToolRegistry`.

## Automatic Cloud Model Routing

Set `AUTO_MODEL_ROUTING=true` and restart the server to enable profile-based model routing (default is `false`). A single configured model per role is sufficient; adding a `DEEP` candidate allows escalating harder tasks.

| Role | Environment Prefix | Protocol |
| --- | --- | --- |
| Coordinator, workers, and memory summary | `AGENT` | `chat` |
| Independent answer review | `AGENT_REVIEW` | `chat` |
| Document enrichment | `CHUNKING_TEXT` | `chat` |
| Image and PDF page OCR | `CHUNKING_VISION` | `vision` |
| Secondary image and crop review | `CHUNKING_VISION_REVIEW` | `vision` |
| Document structure decisions | `CHUNKING_DECISION` | `systemone` |

Each prefix accepts `STANDARD` and `DEEP` profiles (for example `AGENT_STANDARD_MODEL`, `AGENT_DEEP_MODEL`), supporting suffixes: `MODEL`, `BASE_URL`, `API_KEY`, `PROTOCOL`, `CONTEXT_WINDOW`, `MAX_OUTPUT_TOKENS`, `TOKEN_PARAMETER` (`max_tokens` or `max_completion_tokens`), `SEND_TEMPERATURE`, `TEMPERATURE`, `REASONING_EFFORT`, `THINKING`, `JSON_MODE`, `IMAGE_DETAIL`, `IMAGE_TOKEN_RESERVE`, `TIMEOUT`, and `ATTEMPTS`.

## Tracing & Observability

Tracing uses **LangSmith** via `agent_banking/tracing/tracer.py`. When `ENABLE_TRACING=true` and `LANGSMITH_API_KEY` are set, turns, graph nodes, `model.attempt` calls, RAG stages, and document spans synchronize to `LANGSMITH_PROJECT`. Without `LANGSMITH_API_KEY`, the tracer falls back safely to `OfflineLangSmithClient` with no outbound network calls.

## Legal Web Search

`search_legal_web` searches public Vietnamese legal documents on `thuvienphapluat.vn` and Official Gazette sources, attaching citation links. It activates when `TAVILY_API_KEY` or `BRAVE_SEARCH_API_KEY` is configured in `.env`. Default provider order is Brave then Tavily; set `LEGAL_WEB_SEARCH_PRIMARY=tavily` to reverse it. Local SQLite quota tracking limits monthly attempts per provider (adjustable via `LEGAL_WEB_SEARCH_TAVILY_MONTHLY_LIMIT` and `LEGAL_WEB_SEARCH_BRAVE_MONTHLY_LIMIT`).

## Source Document Access & Vector Storage

- Document viewer endpoints enforce the active `ABANK_KNOWLEDGE_SCOPE`. Citations carrying a SHA-256 revision digest open that exact stored snapshot.
- In account mode, document APIs require HTTP Basic authentication. In shared demo mode, set `ABANK_KNOWLEDGE_ACCESS_TOKEN` (HTTP Basic username `banking`, or `Authorization: Bearer <token>`).
- Embedded Qdrant runs on local disk storage by default. For HNSW multi-process access, configure `ABANK_QDRANT_SERVER_URL` and optional `ABANK_QDRANT_SERVER_API_KEY`.

## Workspace Operations

### Accounts and Answer Feedback

```bash
python -m agent_banking.core.workspace_access --file agent_banking/outputs/workspace/accounts.json --username customer1 --role customer
python -m agent_banking.core.workspace_access --file agent_banking/outputs/workspace/accounts.json --username reviewer1 --role operator
```

Set `ABANK_ACCOUNTS_FILE=agent_banking/outputs/workspace/accounts.json` in `.env` and restart. Customers have isolated chat histories; operators can inspect/clear traces, review **Report Answer Issue** submissions, export verified cases, and manage internal support tickets. Optional overrides: `ABANK_AGENT_DB` and `ABANK_OPERATIONS_DB`.

### Support Ticket Integration

In account mode, chat tools draft tickets for customer review in the **Support** dialog. Without an external connector, submitted tickets enter the operator queue. To connect an external intake API, configure `ABANK_SUPPORT_TICKETS_URL` (HTTPS collection URL supporting `Idempotency-Key`, returning `ticket_id` and `status`) and `ABANK_SUPPORT_API_TOKEN`. Supported statuses: `received`, `in_progress`, `resolved`, and `closed`.

### Knowledge Build, Approval, and Rollback

Build or rebuild an indexed snapshot using `agent_banking.knowledge_builder`:

```bash
python -m agent_banking.knowledge_builder --source <input_dir> --index <candidate_index_dir>
```

Approve a verified candidate release (with its quality report JSON) or roll back to the previous release:

```bash
python -m agent_banking.core.knowledge_release --file agent_banking/outputs/workspace/release.json approve --index <candidate_index_dir> --report <gate_report.json> --reviewer reviewer1
python -m agent_banking.core.knowledge_release --file agent_banking/outputs/workspace/release.json rollback --reviewer reviewer1
```

Set `ABANK_KNOWLEDGE_RELEASE_FILE=agent_banking/outputs/workspace/release.json` in `.env` and restart to serve the approved release.
