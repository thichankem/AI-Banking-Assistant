# Universal Document Chunking (PDF, DOCX & XLSX)

The `agent_banking.chunking` package extracts, enriches, validates, and partitions PDF, DOCX, and Excel workbooks into schema-validated chunks ready for hybrid dense + BM25 indexing.

## Module Layout

| Path inside `universal/` | Responsibility |
| --- | --- |
| `pipeline.py`, `fingerprint.py` | End-to-end document orchestration and cache fingerprinting |
| `extraction/docx/`, `extraction/pdf/`, `extraction/xlsx/` | Format-specific extraction of text, layouts, tables, images, and source spans |
| `enrichment/`, `enrichment/decisions/` | Contextual enrichment, structural review, and heading/table/image decisions |
| `planning/` | Chunk planning, table rendering, parent context assembly, and coverage checks |
| `text/` | Language detection, Unicode boundaries, and exact tokenizer budgeting |
| `models/` | Cloud text and vision clients plus SQLite response caching |

The primary Python entrypoint is `agent_banking.chunking.universal.pipeline.UniversalDocxChunker`. To build and index a full corpus from the CLI, run:

```bash
python -m agent_banking.knowledge_builder --source <input_dir> --index <index_dir>
```

## Supported Formats

### Excel (`.xlsx`)

- Reads visible worksheets and emits citations with exact sheet names and A1 cell ranges.
- Formula cells without verified cached values are skipped and recorded in the manifest.
- Embedded worksheet images are processed via the configured cloud vision OCR model with caching and optional secondary review.
- When managing multiple versions of a fee schedule, store each file under its own path and supply document keys, versions, and effective dates via revision metadata JSON (keyed by relative path), or include recognizable labels (`Document Code`, `Version`, `Effective Date`) inside the sheet.
- At query time, `search_banking_knowledge` accepts structured `excel` filters (`table_id`, `as_of`, `filters`, and `group_by`) evaluated strictly per row on the effective version.

### PDF & Word (`.pdf`, `.docx`)

- **PDF**: Renders pages and runs cloud OCR/vision extraction to capture labels, axes, legends, tables, footnotes, and app mockup UI instructions. Partial or failed pages are recorded explicitly in document artifacts and surfaced in retrieval warnings.
- **DOCX**: Parses OpenXML structure directly, retaining headings, paragraphs, tables, text boxes, captions, footnotes, and equations (TeX or OMML). Enable `ocr_docx_images` to transcribe embedded raster images with XPath and image-hash provenance.
- **Citations**: PDF chunks include 1-based `page_numbers`; DOCX chunks cite the filename and section without fabricated page numbers.

## Policy Versioning & Policy Graph

- Each published revision stores `policy_revision` metadata (`document_version` SHA-256, `policy_id`, `effective_from`, `effective_to`, `uploaded_at`, and `first_ingested_at`).
- Explicit effective-date clauses extracted from text are validated; conflicting dates within the same document are flagged rather than silently resolved.
- Original revision snapshots are retained by SHA-256 inside the publication/index `revisions/` directory.
- Verified cross-document links (`amends`, `replaces`, `references`) can be loaded into SQLite with:
  ```bash
  python -m agent_banking.retrieval.policy_graph agent_banking/retrieval/abank_policy_links.json
  ```
  Pass `--replace` to replace all existing rows in the target SQLite database.

## Cloud Model Configuration

Configure role-specific endpoints in `.env` using prefixes `CHUNKING_TEXT`, `CHUNKING_VISION`, `CHUNKING_VISION_REVIEW`, or `CHUNKING_DECISION`, with suffixes `_MODEL`, `_BASE_URL`, `_API_KEY`, `_TEMPERATURE`, `_SEND_TEMPERATURE`, `_MAX_OUTPUT_TOKENS`, `_TOKEN_PARAMETER`, `_JSON_MODE`, `_DISABLE_THINKING`, `_IMAGE_DETAIL`, `_TIMEOUT`, `_ATTEMPTS`, and `_ENABLED`. Legacy variables (`MODEL`, `VISION_MODEL`, `VISION_REVIEW_MODEL`, `DECISION_MODEL`, `BASE_URL`, `API_KEY`) serve as fallbacks when role-specific variables are unset.

Prompt templates live in `agent_banking/config/prompt_defaults/chunking.yaml` and can be overridden under `agent_banking/config/prompts/`. Cache fingerprints automatically invalidate whenever model IDs, URLs, or generation settings change.

## Chunking & Token Budget Rules

- Files are processed independently; within-file tasks execute with bounded parallelism.
- Target chunk size, minimum size, and maximum token limits are configured in `agent_banking/config/app.yaml` (`chunking.pipeline`).
- Oversized table rows, headings, and formulas are kept intact where splitting would break semantics.
- Embedding requests enforce the configured tokenizer limit; oversized chunks are represented by weighted pooled embeddings while preserving full text in the stored payload.
- Repeating table headers across PDF page breaks retain both row and header page provenance.
- Foreign-language-only segments (when `search_language` filtering is enabled) are preserved with role `attachment_only` without polluting retrieval hits.

## Output Artifacts & Recovery

- Source identifiers use relative paths from the common input root; case-insensitive duplicate names are rejected prior to processing.
- `chunking_manifest.json` indexes per-file outputs (`chunks_per_file/`) and per-document evidence (`artifacts/`).
- Quality counters (`ocr_pages_processed`, `ocr_partial_pages`, `ocr_failed_pages`) and issue logs track extraction fidelity per page and image.
- Recoverable document-level errors retry automatically with backoff (`30s`, `60s`, `120s`); previously indexed snapshots remain untouched if a document fails after all retries.
