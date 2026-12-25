"""Fingerprint the code, prompts, models and effective planner settings."""

import hashlib
from importlib.metadata import version
import json

from agent_banking.config.settings import settings
from .enrichment import enricher as model_enrichment
from .planning import semantic_boundaries
from .enrichment.image_context import IMAGE_POLICY

_PIPELINE = settings.get("chunking.pipeline")


def chunker_fingerprint(chunker, pipeline_version):
    """Compute a SHA-256 fingerprint over prompts, settings, models, and source files."""
    from .extraction.pdf import page_review

    configuration = {"pipeline": pipeline_version,
                     "prompts": {"version": model_enrichment.PROMPT_VERSION,
                                 "structure": model_enrichment.STRUCTURE_SYSTEM_PROMPT,
                                 "pdf_version": page_review.PDF_PROMPT_VERSION,
                                 "pdf_schema": page_review.PDF_SCHEMA_VERSION,
                                 "page": page_review.SCAN_PAGE_PROMPT,
                                 "start": semantic_boundaries.START_PROMPT,
                                 "boundary": semantic_boundaries.BOUNDARY_PROMPT},
                     "semantic": chunker.semantic, "image_mode": chunker.image_mode,
                     "ocr_docx_images": chunker.ocr_docx_images,
                     "excel_metadata": getattr(chunker, "excel_metadata", {}),
                     "include_hidden_sheets": bool(getattr(chunker, "include_hidden_sheets", False)),
                     "search_language": chunker.planner.search_language,
                     "dpi": chunker.dpi, "max_pdf_pages": chunker.pdf_extractor.max_pages,
                     "max_page_pixels": chunker.pdf_extractor.max_page_pixels,
                     "vision_client": getattr(chunker.pdf_extractor.vision_client, "model", None),
                     "review_client": getattr(chunker.pdf_extractor.review_client, "model", None),
                     "review_incomplete_pdf": getattr(chunker.pdf_extractor, "review_incomplete", False),
                     "image_policy": IMAGE_POLICY, "max_words": chunker.max_chunk_words,
                     "target_tokens": chunker.planner.budget.target, "max_tokens": chunker.planner.budget.maximum,
                     "min_tokens": chunker.planner.min_tokens,
                     "tokenizer_sha256": chunker.planner.budget.tokenizer_sha256,
                     "table_rows": chunker.planner.table_rows, "llm_enabled": chunker.use_llm,
                     "max_chars": chunker.planner.max_chars, "min_words": chunker.planner.min_words, "min_chars": chunker.planner.min_chars,
                     "decision_enabled": chunker.use_decision, "llm_model": settings.env("MODEL") or None,
                     "decision_model": settings.env("DECISION_MODEL") or None,
                     "llm_provider": settings.env("BASE_URL") or None, "decision_provider": settings.env("DECISION_BASE_URL") or None,
                     "llm_max_tokens": settings.env("CHUNKING_LLM_MAX_TOKENS") or _PIPELINE["default_llm_max_tokens"],
                     "models_disable_json": settings.env("MODELS_DISABLE_JSON_MODE") or None,
                     "embedding_model": settings.env("EMBEDDING_MODEL") or None,
                     "dependencies": {package: version(package) for package in _PIPELINE["tracked_packages"]}}
    # Code changes invalidate document outputs even if the version constant
    # was accidentally left unchanged. Secrets are never part of manifests.
    from agent_banking.core.models import chain_fingerprint
    configuration["model_chains"] = {name: chain_fingerprint("chunking." + name)
                                      for name in ("text", "decision", "vision", "vision_review")}
    for role, client in (("extraction", chunker.pdf_extractor.vision_client), ("review", chunker.pdf_extractor.review_client)):
        if callable(getattr(client, "identity", None)):
            configuration[role + "_identity"] = client.identity()
    configuration["sources"] = chunker._code_snapshot
    shared_parsers = ("agent_banking/core/model_json.py", "agent_banking/core/policy_dates.py")
    configuration["shared_parsers"] = {
        name: hashlib.sha256((settings.ROOT_DIR / name).read_bytes()).hexdigest()
        for name in shared_parsers
    }
    config_files = [
        settings.CONFIG_DIR / "app.yaml",
        settings.CONFIG_DIR / "prompt_defaults" / "chunking.yaml",
        settings.CONFIG_DIR / "prompts" / "chunking.yaml",
    ]
    configuration["config_settings"] = {
        path.relative_to(settings.CONFIG_DIR).as_posix(): hashlib.sha256(path.read_bytes()).hexdigest()
        for path in config_files
        if path.is_file()
    }
    return hashlib.sha256(json.dumps(configuration, sort_keys=True).encode("utf-8")).hexdigest()
