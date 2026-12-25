#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
Cloud Vision Attachment Decoding, Guardrail Sanitization, and Parallel OCR.

0% REGEX LAW & ZERO TERNARY: uses only explicit string methods and if/else.
"""

import base64
import binascii
from concurrent.futures import ThreadPoolExecutor
import time

from fastapi import HTTPException
from PIL import Image

from agent_banking.config.settings import settings as app_settings
from agent_banking.core.attachment_privacy import prepare_vision_image
from agent_banking.core.cloud_rate_limit import acquire_cloud_slot
from agent_banking.document_viewer import _configure_tesseract as _default_configure_tesseract
from agent_banking.tracing.tracer import trace_span

_API_CFG = app_settings.get("core.api")
_API_MESSAGES = app_settings.prompt_data("core.api")

_MAX_IMAGE_ATTACHMENTS = int(_API_CFG["max_image_attachments"])
_MAX_IMAGE_BYTES = int(_API_CFG["max_image_bytes"])
_MAX_VISION_SNIPPET_CHARS = int(_API_CFG["max_vision_snippet_chars"])
_ALLOWED_IMAGE_MIMES = tuple(_API_CFG["allowed_image_mimes"])
_DEFAULT_IMAGE_QUERY = str(_API_MESSAGES["attachment_default_query"])
_VISION_OCR_PROMPT = str(_API_MESSAGES["attachment_ocr_prompt"])
_VISION_PARALLEL_WORKERS = int(_API_CFG["vision_parallel_workers"])
_COMBINED_QUERY_MAX_CHARS = int(_API_CFG["combined_query_max_chars"])
_COMBINED_QUERY_MIN_APPENDIX_CHARS = int(_API_CFG["combined_query_min_appendix_chars"])
_OCR_MAX_TOKENS = int(_API_CFG["attachment_ocr_max_tokens"])
_OCR_TEMPERATURE = float(_API_CFG["attachment_ocr_temperature"])

VISION_ERROR_MARKER = "[Unable to extract image details due to a Cloud Vision connection error]"
VISION_PRIVACY_MARKER = "[Image was not sent for analysis because it did not pass sensitive-data screening]"

_INVALID_FORMAT_MSG = "Invalid attached image format (supported: PNG, JPEG, WEBP, GIF)."


def default_vision_client():
    """Create and return a CloudVisionClient with thinking disabled."""
    from agent_banking.chunking.universal.models.vision_client import CloudVisionClient

    client = CloudVisionClient()
    client.disable_thinking = True
    return client


def decode_image_data_url(data_url: str) -> bytes:
    """Validate and decode a base64 image data URL without regex."""
    if not isinstance(data_url, str):
        raise HTTPException(status_code=400, detail=_INVALID_FORMAT_MSG)
    clean = data_url.strip()
    if not clean.startswith("data:image/") or ";base64," not in clean:
        raise HTTPException(status_code=400, detail=_INVALID_FORMAT_MSG)
    header, encoded = clean.split(";base64,", 1)
    mime_sub = header[len("data:image/"):].strip().lower()
    if mime_sub not in _ALLOWED_IMAGE_MIMES:
        raise HTTPException(status_code=400, detail=_INVALID_FORMAT_MSG)
    encoded = encoded.strip()
    max_encoded_length = 4 * ((_MAX_IMAGE_BYTES + 2) // 3)
    if len(encoded) > max_encoded_length:
        raise HTTPException(status_code=400, detail="Each attached image must not exceed 5 MB.")
    try:
        raw = base64.b64decode(encoded, validate=True)
    except (binascii.Error, ValueError):
        raise HTTPException(status_code=400, detail="Invalid base64 image data.") from None

    if len(raw) == 0:
        raise HTTPException(status_code=400, detail="Attached image file is empty.")
    if len(raw) > _MAX_IMAGE_BYTES:
        raise HTTPException(status_code=400, detail="Each attached image must not exceed 5 MB.")

    if mime_sub == "png":
        matches_mime = raw.startswith(b"\x89PNG\r\n\x1a\n")
    elif mime_sub in ("jpeg", "jpg"):
        matches_mime = raw.startswith(b"\xff\xd8")
    elif mime_sub == "gif":
        matches_mime = raw.startswith((b"GIF87a", b"GIF89a"))
    elif mime_sub == "webp":
        matches_mime = raw[:4] == b"RIFF" and raw[8:12] == b"WEBP"
    else:
        matches_mime = False
    if not matches_mime:
        raise HTTPException(status_code=400, detail=_INVALID_FORMAT_MSG)
    return raw


def validate_and_decode_attachments(attachments) -> list[dict]:
    """Validate attachment count and decode all image payloads up front."""
    if not attachments:
        return []
    if len(attachments) > _MAX_IMAGE_ATTACHMENTS:
        raise HTTPException(status_code=400, detail="Maximum 3 attached images per message.")
    decoded = []
    for idx, item in enumerate(attachments):
        raw_bytes = decode_image_data_url(item.data_url)
        clean_name = str(item.name or "").strip()
        if not clean_name:
            clean_name = f"image_{idx + 1}"
        decoded.append({"name": clean_name, "bytes": raw_bytes})
    return decoded


def _append_semicolon_clauses(text: str, target: list[str]) -> None:
    """Split text on semicolons and append non-empty stripped clauses to target."""
    for semi_part in text.split(";"):
        semi_clean = semi_part.strip()
        if semi_clean:
            target.append(semi_clean)


def sanitize_vision_ocr_text(raw_text: str, agent=None) -> str:
    """Scrub adversarial injection clauses line-by-line while preserving genuine screen facts."""
    raw_lines = [line.strip() for line in str(raw_text or "").splitlines() if line.strip()]
    if not raw_lines:
        return ""
    runtime = getattr(agent, "runtime", None)
    guardrails = getattr(runtime, "guardrails", None)

    def _segment_is_safe(segment_text: str) -> bool:
        """Return True if a text segment passes artifact, injection, auth-leak, and indirect guardrails."""
        if not segment_text:
            return False
        if runtime is not None and hasattr(runtime, "guard_artifact"):
            if not runtime.guard_artifact(segment_text):
                return False
        if guardrails is not None:
            seg_low = segment_text.lower()
            if hasattr(guardrails, "_check_prompt_injection") and guardrails._check_prompt_injection(seg_low) is not None:
                return False
            if hasattr(guardrails, "_check_auth_leak") and guardrails._check_auth_leak(seg_low)[0]:
                return False
            indirect = getattr(guardrails, "indirect_guardrail", None)
            if indirect is not None and not indirect.scan_text(segment_text).get("is_safe", True):
                return False
        return True

    safe_parts = []
    for raw_line in raw_lines:
        norm_line = " ".join(raw_line.split())
        if guardrails is not None and hasattr(guardrails, "redact_auth_secrets"):
            norm_line = guardrails.redact_auth_secrets(norm_line)
        if _segment_is_safe(norm_line):
            safe_parts.append(norm_line)
            continue
        candidate_clauses = []
        for star_part in norm_line.split("* ["):
            sub = star_part.strip()
            if star_part != norm_line and norm_line.find("* [") >= 0 and not sub.startswith("[") and "[" in sub:
                sub = "[" + sub
            if " [" in sub and not sub.startswith("["):
                for b_idx, bp in enumerate(sub.split(" [")):
                    b_text = bp.strip()
                    if b_idx > 0 and b_text:
                        b_text = "[" + b_text
                    _append_semicolon_clauses(b_text, candidate_clauses)
            else:
                _append_semicolon_clauses(sub, candidate_clauses)
        for clause in candidate_clauses:
            if _segment_is_safe(clause):
                safe_parts.append(clause)
            elif ". " in clause:
                for sentence in clause.split(". "):
                    sent_clean = sentence.strip()
                    if _segment_is_safe(sent_clean):
                        safe_parts.append(sent_clean)

    cleaned = " | ".join(safe_parts)
    if not cleaned or not _segment_is_safe(cleaned):
        return "[Text extracted from the image was blocked by the safety filter]"
    return cleaned


def analyze_single_image_bytes(
    image_bytes: bytes,
    file_name: str,
    user_hint: str,
    agent=None,
    session_id: str = "",
    get_vision_client=None,
    get_active_tracer=None,
) -> str:
    """Run Cloud Vision OCR/analysis on one image attachment and sanitize output."""
    prompt = _VISION_OCR_PROMPT
    clean_hint = str(user_hint or "").strip()
    if clean_hint:
        prompt = prompt + "\n" + str(_API_MESSAGES["attachment_user_query_prefix"]) + clean_hint[:200]
    if get_vision_client is None:
        get_vision_client = default_vision_client

    started_ns = time.time_ns()
    start_perf = time.perf_counter()
    stashed_attrs = {"role": "vision", "file_name": file_name}
    stashed_status = "ok"
    try:
        with trace_span("vision.attachment_ocr", run_type="llm", role="vision", file_name=file_name) as span_meta:
            try:
                client = get_vision_client()
                model_name = getattr(client, "model", "")
                base_url = getattr(client, "base_url", "")
                if model_name:
                    span_meta["model"] = model_name
                    stashed_attrs["model"] = model_name
                if model_name and base_url:
                    acquire_cloud_slot(model_name, base_url)
                raw_text = client.ask(
                    image_bytes,
                    prompt=prompt,
                    max_tokens=_OCR_MAX_TOKENS,
                    temperature=_OCR_TEMPERATURE,
                )
                cleaned = sanitize_vision_ocr_text(raw_text, agent=agent)
                if not cleaned:
                    cleaned = "[No clear readable text could be extracted from the image]"
                if len(cleaned) > _MAX_VISION_SNIPPET_CHARS:
                    cleaned = cleaned[:_MAX_VISION_SNIPPET_CHARS - 3] + "..."
                span_meta["extracted_chars"] = len(cleaned)
                span_meta["status"] = "success"
                stashed_attrs.update(span_meta)
                return cleaned
            except Exception as exc:
                print(f"[Vision attachment OCR] {file_name}: {type(exc).__name__}: {app_settings.mask_text(exc)}")
                stashed_status = "error"
                span_meta["status"] = "error"
                span_meta["error_type"] = type(exc).__name__
                stashed_attrs.update(span_meta)
                return VISION_ERROR_MARKER
    finally:
        if get_active_tracer is not None:
            tracer_obj = get_active_tracer()
        else:
            tracer_obj = None
        if tracer_obj is not None and hasattr(tracer_obj, "stash_pre_turn_span"):
            has_active = False
            if hasattr(tracer_obj, "current_trace_id") and tracer_obj.current_trace_id():
                has_active = True
            if not has_active and session_id:
                elapsed_ms = round((time.perf_counter() - start_perf) * 1000.0, 3)
                tracer_obj.stash_pre_turn_span(
                    session_id,
                    {
                        "name": "vision.attachment_ocr",
                        "run_type": "llm",
                        "started_ns": started_ns,
                        "duration_ms": elapsed_ms,
                        "status": stashed_status,
                        "attributes": stashed_attrs,
                    },
                )


def process_one_attachment(
    idx: int,
    item: dict,
    user_hint: str,
    agent=None,
    session_id: str = "",
    get_vision_client=None,
    get_active_tracer=None,
    configure_tesseract=None,
    prepare_image_fn=None,
    analyze_fn=None,
) -> dict:
    """Screen one image attachment for privacy and run Cloud Vision OCR summarization."""
    runtime = getattr(agent, "runtime", None)
    safe_name = f"Image {idx + 1}"
    if configure_tesseract is None:
        configure_tesseract = _default_configure_tesseract
    if prepare_image_fn is None:
        prepare_image_fn = prepare_vision_image
    try:
        if runtime is None:
            raise RuntimeError("Attachment guardrail is unavailable")
        image_bytes = prepare_image_fn(item["bytes"], runtime.guard_artifact, ocr_configure=configure_tesseract)
    except (OSError, ValueError, RuntimeError, Image.DecompressionBombError):
        summary = VISION_PRIVACY_MARKER
    else:
        if analyze_fn is not None:
            summary = analyze_fn(image_bytes, safe_name, user_hint, agent=agent, session_id=session_id)
        else:
            summary = analyze_single_image_bytes(
                image_bytes,
                safe_name,
                user_hint,
                agent=agent,
                session_id=session_id,
                get_vision_client=get_vision_client,
                get_active_tracer=get_active_tracer,
            )
    return {"index": idx + 1, "name": safe_name, "summary": summary}


def extract_vision_text_from_attachments(
    decoded_items: list[dict],
    user_hint: str,
    agent=None,
    session_id: str = "",
    get_vision_client=None,
    get_active_tracer=None,
    configure_tesseract=None,
    prepare_image_fn=None,
    analyze_fn=None,
) -> list[dict]:
    """Analyze each decoded image attachment and return structured OCR summaries."""
    if len(decoded_items) <= 1:
        return [
            process_one_attachment(
                idx,
                item,
                user_hint,
                agent=agent,
                session_id=session_id,
                get_vision_client=get_vision_client,
                get_active_tracer=get_active_tracer,
                configure_tesseract=configure_tesseract,
                prepare_image_fn=prepare_image_fn,
                analyze_fn=analyze_fn,
            )
            for idx, item in enumerate(decoded_items)
        ]
    with ThreadPoolExecutor(max_workers=min(_VISION_PARALLEL_WORKERS, len(decoded_items))) as pool:
        futures = [
            pool.submit(
                process_one_attachment,
                idx,
                item,
                user_hint,
                agent,
                session_id,
                get_vision_client,
                get_active_tracer,
                configure_tesseract,
                prepare_image_fn,
                analyze_fn,
            )
            for idx, item in enumerate(decoded_items)
        ]
        analyses = [fut.result() for fut in futures]
    analyses.sort(key=lambda entry: int(entry.get("index") or 0))
    return analyses


def prepare_query_with_attachments(
    query_text: str,
    decoded_items: list[dict],
    agent=None,
    session_id: str = "",
    get_vision_client=None,
    get_active_tracer=None,
    configure_tesseract=None,
    prepare_image_fn=None,
    analyze_fn=None,
) -> tuple[str, list[dict]]:
    """Combine user query text with sanitized Cloud Vision extractions from attachments."""
    base_query = str(query_text or "").strip()
    if not decoded_items:
        return base_query, []
    if not base_query:
        base_query = _DEFAULT_IMAGE_QUERY
    runtime = getattr(agent, "runtime", None)
    if runtime is not None:
        guard = runtime.guardrails.guard_input(base_query, local_only=True)
        if not guard.is_safe:
            return base_query, []
        base_query = guard.sanitized_query
    analyses = extract_vision_text_from_attachments(
        decoded_items,
        base_query,
        agent=agent,
        session_id=session_id,
        get_vision_client=get_vision_client,
        get_active_tracer=get_active_tracer,
        configure_tesseract=configure_tesseract,
        prepare_image_fn=prepare_image_fn,
        analyze_fn=analyze_fn,
    )
    parts = [f"Image {item['index']} ({item['name']}): {item['summary']}" for item in analyses]
    appendix = "[Extracted information from customer attached image: " + " | ".join(parts) + "]"
    max_total = _COMBINED_QUERY_MAX_CHARS
    if len(base_query) + len(appendix) + 2 > max_total:
        avail = max(_COMBINED_QUERY_MIN_APPENDIX_CHARS, max_total - len(base_query) - 3)
        appendix = appendix[:avail - 3] + "...]"
    return base_query + "\n\n" + appendix, analyses
