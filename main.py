#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
AI Banking Assistant - Web Application Server
======================================================================
Launches web API service and static frontend connected to all RAG and Agentic nodes:

1. Deep agent chat: /api/chat, /api/agent/chat, /api/agent/stream
2. Config Endpoint: /api/config
3. Node Folders Management: /api/nodes, /api/nodes/{node_name}/{io_type}/{file_name}
4. Static Frontend: http://127.0.0.1:8000

MANDATORY RULES:
- 0% REGEX LAW: Strictly string methods only (in, split, startswith, endswith, strip, lower, replace, find).
- ZERO TERNARY: Explicit if/else syntax only (no x if c else y).
"""

import sys
import time
import json
import base64
import binascii
import asyncio
import hmac
import threading
from concurrent.futures import ThreadPoolExecutor
from contextlib import aclosing
from pathlib import Path
from types import SimpleNamespace
from typing import Annotated
from urllib.parse import quote
from uuid import uuid4

# Ensure UTF-8 on Windows console
if sys.platform == "win32":
    try:
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")
        sys.stderr.reconfigure(encoding="utf-8", errors="replace")
    except Exception:
        pass

ROOT_DIR = Path(__file__).resolve().parent
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from fastapi import FastAPI, HTTPException, Request
from fastapi.staticfiles import StaticFiles
from fastapi.responses import FileResponse, Response, StreamingResponse
from PIL import Image
from pydantic import AfterValidator, BaseModel, Field
import uvicorn

from agent_banking.core.cloud_rate_limit import acquire_cloud_slot
from agent_banking.core.workspace_access import (
    ACCOUNT_SESSION_PREFIX, authenticate, current_account, internal_session_id, parse_basic, public_session_id,
)
from agent_banking.core.attachment_privacy import prepare_vision_image
from agent_banking.core.document_revisions import document_matches_version, is_document_version, revision_path
from agent_banking.core.knowledge_release import active_release_path
from agent_banking.core.operations import support_draft
from agent_banking.chunking.universal.extraction.sources import source_key
from agent_banking.document_viewer import (
    _configure_tesseract,
    find_document_path,
    get_pdf_manifest,
    locate_pdf_passages,
    prewarm_pdf_citations,
    read_docx_media,
    render_docx_preview,
    render_pdf_page_png,
    render_pdf_region_png,
    render_xlsx_preview,
    search_pdf_document,
)
from agent_banking.config.settings import settings as app_settings
from agent_banking.pipeline import BankingRAGPipeline
from agent_banking.node_pipeline import NodePipeline
from agent_banking.agent_pipeline import BankingAgentPipeline, InteractionError
from agent_banking.tracing.tracer import trace_span
from agent_banking.web_operations import build_operations_router

_PROFILES_DATA = app_settings.prompt_data("profiles")
PERSONA_PROFILES = dict(_PROFILES_DATA.get("personas", {}))
TONE_PROFILES = dict(_PROFILES_DATA.get("tones", {}))
FORMAT_PROFILES = dict(_PROFILES_DATA.get("formats", {}))

_API_CFG = app_settings.get("core.api")
_AP_CFG = app_settings.get("core.agent_pipeline")
_PATHS_CFG = app_settings.get("core.paths")
_API_MESSAGES = app_settings.prompt_data("core.api")
_SSE_DESCRIPTIONS = dict(_API_MESSAGES.get("sse_node_descriptions", {}))
_FORMAT_PREFIXES = tuple(_API_MESSAGES.get("format_prefixes", []))
_STARTUP_BANNER = dict(_API_MESSAGES.get("startup_banner", {}))

_DEFAULT_PERSONA = str(_AP_CFG["default_persona"])
_DEFAULT_TONE = str(_AP_CFG["default_tone"])
_DEFAULT_FORMAT_TYPE = str(_AP_CFG["default_format_type"])
_DEFAULT_CUSTOM_PERSONA = str(_AP_CFG["default_custom_persona"])

_STATIC_DIR_NAME = str(_API_CFG["static_dir"])
_INDEX_FILE_NAME = str(_API_CFG["index_file"])
_STREAM_STEP_DELAY = float(_API_CFG["stream_step_delay_sec"])
_STREAM_TOKEN_DELAY = float(_API_CFG["stream_token_delay_sec"])
_STREAM_KEEPALIVE_SECONDS = 15
_FINAL_METADATA_KEYS = tuple(_API_CFG["final_metadata_keys"])
_TRACE_METADATA_KEYS = tuple(_API_CFG["trace_metadata_keys"])

# Initialize FastAPI application
app = FastAPI(
    title=str(_API_CFG["title"]),
    description=str(_API_CFG["description"]),
    version=str(_API_CFG["version"])
)

# Mount static directory for frontend assets
static_dir = ROOT_DIR / _STATIC_DIR_NAME
if static_dir.exists():
    app.mount("/" + _STATIC_DIR_NAME, StaticFiles(directory=str(static_dir)), name=_STATIC_DIR_NAME)

# Initialize BankingRAGPipeline
use_memory_env = app_settings.flag(str(_API_CFG["use_memory_env"]), False)
_DEFAULT_PUBLICATION_SCOPE = (
    app_settings.env("ABANK_KNOWLEDGE_SCOPE", "").strip()
    or str(app_settings.get("agent.knowledge_publication_scope", "") or "").strip()
)
config = SimpleNamespace(KNOWLEDGE_PUBLICATION_SCOPE=_DEFAULT_PUBLICATION_SCOPE)

release_file = app_settings.env("ABANK_KNOWLEDGE_RELEASE_FILE").strip()
if release_file:
    if use_memory_env:
        raise RuntimeError("A knowledge release requires a persistent local index")
    release_index = active_release_path(app_settings.path(release_file))
    release_config = SimpleNamespace(
        ABANK_QDRANT_STORAGE_PATH=str(release_index), QDRANT_SERVER_URL="", QDRANT_SERVER_API_KEY="",
    )
    rag_pipeline = BankingRAGPipeline(use_memory=False, config=release_config)
else:
    rag_pipeline = BankingRAGPipeline(use_memory=use_memory_env)

# Manage indexing and diagnostic folders.
node_pipe = NodePipeline()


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
_VISION_ERROR_MARKER = "[Không thể trích xuất chi tiết từ ảnh do lỗi kết nối Cloud Vision]"
_VISION_PRIVACY_MARKER = "[Ảnh chưa qua kiểm tra dữ liệu nhạy cảm nên chưa được gửi để phân tích]"


def _publication_scope() -> str:
    cfg_scope = str(getattr(config, "KNOWLEDGE_PUBLICATION_SCOPE", "") or "").strip()
    if cfg_scope:
        return cfg_scope
    return app_settings.env("ABANK_KNOWLEDGE_SCOPE", "").strip()


def _safe_rel_dir(path_obj: Path) -> str:
    try:
        return path_obj.resolve().relative_to(ROOT_DIR.resolve()).as_posix()
    except ValueError:
        return path_obj.name


def _clean_session_id(value: str) -> str:
    clean = value.strip()
    if not clean or clean.startswith(ACCOUNT_SESSION_PREFIX) or len(clean) > int(_API_CFG["session_id_max_length"]):
        raise ValueError("Invalid session_id")
    if any(ord(character) < 32 for character in clean):
        raise ValueError("Invalid session_id")
    if "/" in clean or "\\" in clean or ".." in clean:
        raise ValueError("Invalid session_id")
    return clean


SessionId = Annotated[str, AfterValidator(_clean_session_id)]


# Pydantic Schemas
class ImageAttachment(BaseModel):
    name: str = Field(default="", max_length=120)
    data_url: str = Field(min_length=20, max_length=8_000_000)


class ChatRequest(BaseModel):
    message: str = ""
    persona: str | None = _DEFAULT_PERSONA
    tone: str | None = _DEFAULT_TONE
    format_style: str | None = _DEFAULT_FORMAT_TYPE
    custom_persona: str | None = _DEFAULT_CUSTOM_PERSONA
    session_id: SessionId | None = None
    attachments: list[ImageAttachment] | None = None


class VisionAnalyzeRequest(BaseModel):
    message: str = ""
    attachments: list[ImageAttachment] = Field(min_length=1, max_length=3)


class SessionRequest(BaseModel):
    session_id: SessionId = Field(
        min_length=int(_API_CFG["session_id_min_length"]),
        max_length=int(_API_CFG["session_id_max_length"])
    )


class ResumeRequest(SessionRequest):
    interaction_id: str = Field(
        min_length=int(_API_CFG["interaction_id_length"]),
        max_length=int(_API_CFG["interaction_id_length"])
    )
    choice_id: str | None = Field(
        default=None,
        min_length=int(_API_CFG["choice_id_min_length"]),
        max_length=int(_API_CFG["choice_id_max_length"])
    )
    choice_ids: list[str] | None = Field(default=None, min_length=1, max_length=10)
    text: str | None = Field(default=None, max_length=int(_API_CFG["resume_text_max_length"]))


class SessionCreateRequest(BaseModel):
    session_id: SessionId | None = None
    title: str = Field(default="", max_length=120)


class SessionUpdateRequest(BaseModel):
    title: str | None = Field(default=None, max_length=120)


class PdfLocateRequest(BaseModel):
    source: str = Field(min_length=1, max_length=512)
    page_numbers: list[int] = Field(default_factory=list, max_length=12)
    chunk_id: str = Field(default="", max_length=160)
    excerpt: str = Field(default="", max_length=8000)
    section_title: str = Field(default="", max_length=400)
    images: list[dict] = Field(default_factory=list, max_length=24)
    version: str = Field(default="", max_length=64)


# -----------------------------------------------------------------------------
# 1. SERVE FRONTEND USER INTERFACE
# -----------------------------------------------------------------------------
@app.get("/")
def serve_index():
    index_file = ROOT_DIR / _STATIC_DIR_NAME / _INDEX_FILE_NAME
    if index_file.exists():
        return FileResponse(
            str(index_file),
            headers={
                "Cache-Control": "no-cache, no-store, must-revalidate",
                "Pragma": "no-cache",
                "Expires": "0"
            }
        )
    return {"message": _API_MESSAGES["server_running"]}


# -----------------------------------------------------------------------------
# 2. SYSTEM CONFIGURATION & PERSONA PROFILES
# -----------------------------------------------------------------------------
@app.get("/api/persona/profiles")
def get_persona_profiles():
    """
    Return persona, tone, and format profiles for frontend configuration.
    """
    tone_list = []
    for k, v in TONE_PROFILES.items():
        if " (" in v:
            t_name = v.split(" (")[0]
        else:
            t_name = v
        tone_list.append({"id": k, "name": t_name, "description": v})

    format_list = []
    for k, v in FORMAT_PROFILES.items():
        if ":" in v:
            f_name = v.split(":")[0]
            for prefix in _FORMAT_PREFIXES:
                f_name = f_name.replace(prefix, "")
        else:
            f_name = v
        format_list.append({"id": k, "name": f_name, "description": v})

    return {
        "personas": [
            {
                "id": k,
                "name": v["name"],
                "description": v["description"]
            }
            for k, v in PERSONA_PROFILES.items()
        ],
        "tones": tone_list,
        "formats": format_list
    }


def _configured_model_names() -> list[str]:
    names = []
    for key in (
        "MODEL",
        "EMBEDDING_MODEL",
        "RERANKER_MODEL",
        "AGENT_MODEL",
        "AGENT_PRIMARY_MODEL",
        "AGENT_FALLBACK_MODEL",
        "AGENT_REVIEW_MODEL",
        "CHUNKING_VISION_MODEL",
        "CHUNKING_TEXT_MODEL",
        "DECISION_MODEL",
        "JEV_MODEL",
    ):
        val = app_settings.env(key, "").strip()
        if val:
            names.append(val)
    unique = list({item for item in names if item})
    unique.sort(key=len, reverse=True)
    return unique


def _mask_frontend_value(value):
    if isinstance(value, str):
        cleaned = app_settings.mask_text(value)
        root_str = str(ROOT_DIR.resolve())
        if root_str in cleaned:
            cleaned = cleaned.replace(root_str, ".")
        for model_name in _configured_model_names():
            if model_name in cleaned:
                cleaned = cleaned.replace(model_name, "configured")
        return cleaned
    if isinstance(value, dict):
        result = {}
        for key, item in value.items():
            if key == "session_id" and isinstance(item, str):
                item = public_session_id(item)
            result[key] = _mask_frontend_value(item)
        return result
    if isinstance(value, list):
        return [_mask_frontend_value(item) for item in value]
    return value


@app.get("/api/config")
def get_config():
    total_points = rag_pipeline.vector_store.count()
    return {
        "default_model": "configured",
        "agent_mode": str(_API_CFG["agent_mode"]),
        "embedding_model": "configured",
        "reranker_model": "configured",
        "qdrant_collection": "configured",
        "points_count": total_points,
        "tracing_enabled": rag_pipeline.tracer.is_langsmith_active,
        "tracing_provider": "langsmith",
        "langsmith_project": rag_pipeline.tracer.project_name,
        "langsmith_url": "",
        "nodes": list(_API_CFG["nodes"])
    }


def _resolve_chat_style(req: ChatRequest) -> dict:
    """Normalize persona, tone, format_style, and custom_persona fields from ChatRequest."""
    persona_val = _DEFAULT_PERSONA
    if req.persona:
        persona_val = req.persona

    tone_val = _DEFAULT_TONE
    if req.tone:
        tone_val = req.tone

    format_style_val = _DEFAULT_FORMAT_TYPE
    if req.format_style:
        format_style_val = req.format_style

    custom_persona_val = _DEFAULT_CUSTOM_PERSONA
    if req.custom_persona:
        custom_persona_val = req.custom_persona

    return {
        "persona": persona_val,
        "tone": tone_val,
        "format_style": format_style_val,
        "custom_persona": custom_persona_val
    }


# -----------------------------------------------------------------------------
# 3. BANKING DEEP AGENT
# -----------------------------------------------------------------------------
_agent_pipeline_instance = BankingAgentPipeline(
    use_memory=rag_pipeline.use_memory, rag_pipeline=rag_pipeline
)


@app.middleware("http")
async def require_configured_access(request: Request, call_next):
    accounts = app_settings.env("ABANK_ACCOUNTS_FILE").strip()
    if accounts:
        if request.method not in {"GET", "HEAD", "OPTIONS"} and request.headers.get("sec-fetch-site") in {
            "cross-site", "same-site",
        }:
            return Response(status_code=403)
        scheme, _, credential = request.headers.get("authorization", "").partition(" ")
        account = None
        if scheme.casefold() == "basic":
            username, password = parse_basic(credential)
            try:
                account = await asyncio.to_thread(authenticate, app_settings.path(accounts).resolve(), username, password)
            except (OSError, ValueError, RuntimeError):
                return Response(status_code=503)
        if account is None:
            return Response(status_code=401, headers={"WWW-Authenticate": 'Basic realm="A-Bank Workspace", charset="UTF-8"'})
        path = request.url.path
        if account.role != "operator" and (
            path == "/api/config" or path == "/api/nodes"
            or path.startswith(("/api/debug/", "/api/nodes/", "/api/operator/"))
        ):
            return Response(status_code=403)
        context = current_account.set(account)
        draft_token = support_draft.set({})
        try:
            response = await call_next(request)
            if path.startswith("/api/") and not path.startswith(("/api/assets/", "/api/documents/")):
                response.headers["Cache-Control"] = "no-store"
            return response
        finally:
            support_draft.reset(draft_token)
            current_account.reset(context)

    token = app_settings.secret("ABANK_KNOWLEDGE_ACCESS_TOKEN").get_secret_value()
    if not token:
        return await call_next(request)
    scheme, _, credential = request.headers.get("authorization", "").partition(" ")
    supplied = ""
    if scheme.casefold() == "bearer":
        supplied = credential
    elif scheme.casefold() == "basic":
        try:
            username, _, password = base64.b64decode(credential, validate=True).decode("utf-8").partition(":")
            if username == "banking":
                supplied = password
        except (binascii.Error, UnicodeError):
            pass
    if not hmac.compare_digest(supplied.encode("utf-8"), token.encode("utf-8")):
        return Response(status_code=401, headers={"WWW-Authenticate": 'Basic realm="A-Bank"'})
    return await call_next(request)


def get_agent_pipeline():
    return _agent_pipeline_instance


def _get_vision_client():
    from agent_banking.chunking.universal.models.vision_client import CloudVisionClient
    client = CloudVisionClient()
    client.disable_thinking = True
    return client


def _include_support_draft(payload):
    draft = support_draft.get()
    if not draft or payload.get("status") != "completed" or payload.get("audit_status") in {"ERROR", "BLOCKED"}:
        return payload
    description = get_agent_pipeline().runtime.guard_artifact(draft["description"])
    if not description:
        return payload
    return {**payload, "support_draft": {**draft, "description": description[:1000]}}


def _decode_image_data_url(data_url: str) -> bytes:
    """Validate and decode a base64 image data URL without regex."""
    if not isinstance(data_url, str):
        raise HTTPException(
            status_code=400,
            detail="Định dạng ảnh đính kèm không hợp lệ (chỉ hỗ trợ PNG, JPEG, WEBP, GIF)."
        )
    clean = data_url.strip()
    if not clean.startswith("data:image/") or ";base64," not in clean:
        raise HTTPException(
            status_code=400,
            detail="Định dạng ảnh đính kèm không hợp lệ (chỉ hỗ trợ PNG, JPEG, WEBP, GIF)."
        )
    header, encoded = clean.split(";base64,", 1)
    mime_sub = header[len("data:image/"):].strip().lower()
    if mime_sub not in _ALLOWED_IMAGE_MIMES:
        raise HTTPException(
            status_code=400,
            detail="Định dạng ảnh đính kèm không hợp lệ (chỉ hỗ trợ PNG, JPEG, WEBP, GIF)."
        )
    encoded = encoded.strip()
    max_encoded_length = 4 * ((_MAX_IMAGE_BYTES + 2) // 3)
    if len(encoded) > max_encoded_length:
        raise HTTPException(status_code=400, detail="Mỗi ảnh đính kèm không được vượt quá 5 MB.")
    try:
        raw = base64.b64decode(encoded, validate=True)
    except (binascii.Error, ValueError):
        raise HTTPException(status_code=400, detail="Dữ liệu ảnh base64 không hợp lệ.") from None

    if len(raw) == 0:
        raise HTTPException(status_code=400, detail="Tệp ảnh đính kèm rỗng.")
    if len(raw) > _MAX_IMAGE_BYTES:
        raise HTTPException(status_code=400, detail="Mỗi ảnh đính kèm không được vượt quá 5 MB.")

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
        raise HTTPException(
            status_code=400,
            detail="Định dạng ảnh đính kèm không hợp lệ (chỉ hỗ trợ PNG, JPEG, WEBP, GIF)."
        )
    return raw


def _validate_and_decode_attachments(attachments: list[ImageAttachment] | None) -> list[dict]:
    """Validate attachment count and decode all image payloads up front."""
    if not attachments:
        return []
    if len(attachments) > _MAX_IMAGE_ATTACHMENTS:
        raise HTTPException(status_code=400, detail="Tối đa 3 ảnh đính kèm cho mỗi lượt gửi.")
    decoded = []
    for idx, item in enumerate(attachments):
        raw_bytes = _decode_image_data_url(item.data_url)
        clean_name = str(item.name or "").strip()
        if not clean_name:
            clean_name = f"image_{idx + 1}"
        decoded.append({"name": clean_name, "bytes": raw_bytes})
    return decoded


def _sanitize_vision_ocr_text(raw_text: str, agent=None) -> str:
    """Scrub adversarial injection clauses line-by-line while preserving genuine receipt/screen facts."""
    raw_lines = [line.strip() for line in str(raw_text or "").splitlines() if line.strip()]
    if not raw_lines:
        return ""
    runtime = getattr(agent, "runtime", None)
    guardrails = getattr(runtime, "guardrails", None)

    def _segment_is_safe(segment_text: str) -> bool:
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
        if _segment_is_safe(norm_line):
            safe_parts.append(norm_line)
            continue
        candidate_clauses = []
        for star_part in norm_line.split("* ["):
            sub = star_part.strip()
            if star_part != norm_line and norm_line.find("* [") >= 0 and not sub.startswith("[") and "[" in sub:
                sub = "[" + sub
            if " [" in sub and not sub.startswith("["):
                bracket_parts = sub.split(" [")
                for b_idx, bp in enumerate(bracket_parts):
                    b_text = bp.strip()
                    if b_idx > 0 and b_text:
                        b_text = "[" + b_text
                    for semi_part in b_text.split(";"):
                        semi_clean = semi_part.strip()
                        if semi_clean:
                            candidate_clauses.append(semi_clean)
            else:
                for semi_part in sub.split(";"):
                    semi_clean = semi_part.strip()
                    if semi_clean:
                        candidate_clauses.append(semi_clean)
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
        return "[Nội dung văn bản trong ảnh đã bị chặn bởi bộ lọc an toàn]"
    return cleaned


def _analyze_single_image_bytes(
    image_bytes: bytes,
    file_name: str,
    user_hint: str,
    agent=None,
    session_id: str = "",
) -> str:
    """Run Cloud Vision OCR/analysis on one image attachment and sanitize output."""
    prompt = _VISION_OCR_PROMPT
    clean_hint = str(user_hint or "").strip()
    if clean_hint:
        prompt = prompt + "\nCâu hỏi kèm theo của khách hàng: " + clean_hint[:200]

    started_ns = time.time_ns()
    start_perf = time.perf_counter()
    stashed_attrs = {"role": "vision", "file_name": file_name}
    stashed_status = "ok"
    try:
        with trace_span("vision.attachment_ocr", run_type="llm", role="vision", file_name=file_name) as span_meta:
            try:
                client = _get_vision_client()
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
                cleaned = _sanitize_vision_ocr_text(raw_text, agent=agent)
                if not cleaned:
                    cleaned = "[Không đọc được nội dung chữ rõ ràng từ ảnh]"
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
                return _VISION_ERROR_MARKER
    finally:
        tracer_obj = _get_active_tracer()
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


def _process_one_attachment(
    idx: int,
    item: dict,
    user_hint: str,
    agent=None,
    session_id: str = "",
) -> dict:
    runtime = getattr(agent, "runtime", None)
    safe_name = f"Ảnh {idx + 1}"
    try:
        if runtime is None:
            raise RuntimeError("Attachment guardrail is unavailable")
        image_bytes = prepare_vision_image(item["bytes"], runtime.guard_artifact, ocr_configure=_configure_tesseract)
    except (OSError, ValueError, RuntimeError, Image.DecompressionBombError):
        summary = _VISION_PRIVACY_MARKER
    else:
        summary = _analyze_single_image_bytes(image_bytes, safe_name, user_hint, agent=agent, session_id=session_id)
    return {
        "index": idx + 1,
        "name": safe_name,
        "summary": summary,
    }


def _extract_vision_text_from_attachments(
    decoded_items: list[dict],
    user_hint: str,
    agent=None,
    session_id: str = "",
) -> list[dict]:
    """Analyze each decoded image attachment and return structured OCR summaries."""
    if len(decoded_items) <= 1:
        return [
            _process_one_attachment(idx, item, user_hint, agent=agent, session_id=session_id)
            for idx, item in enumerate(decoded_items)
        ]
    with ThreadPoolExecutor(max_workers=min(_VISION_PARALLEL_WORKERS, len(decoded_items))) as pool:
        futures = [
            pool.submit(_process_one_attachment, idx, item, user_hint, agent, session_id)
            for idx, item in enumerate(decoded_items)
        ]
        analyses = [fut.result() for fut in futures]
    analyses.sort(key=lambda entry: int(entry.get("index") or 0))
    return analyses


def _prepare_query_with_attachments(
    query_text: str,
    decoded_items: list[dict],
    agent=None,
    session_id: str = "",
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
    analyses = _extract_vision_text_from_attachments(
        decoded_items,
        base_query,
        agent=agent,
        session_id=session_id,
    )
    parts = []
    for item in analyses:
        parts.append(f"Ảnh {item['index']} ({item['name']}): {item['summary']}")
    appendix = "[Thông tin trích xuất từ ảnh đính kèm của khách hàng: " + " | ".join(parts) + "]"
    max_total = _COMBINED_QUERY_MAX_CHARS
    if len(base_query) + len(appendix) + 2 > max_total:
        avail = max(_COMBINED_QUERY_MIN_APPENDIX_CHARS, max_total - len(base_query) - 3)
        appendix = appendix[:avail - 3] + "...]"
    enriched_query = base_query + "\n\n" + appendix
    return enriched_query, analyses


@app.post("/api/vision/analyze")
def analyze_vision_attachments(req: VisionAnalyzeRequest):
    """Analyze up to 3 attached images via Cloud Vision and return sanitized summaries."""
    decoded_items = _validate_and_decode_attachments(req.attachments)
    agent = get_agent_pipeline()
    enriched_query, analyses = _prepare_query_with_attachments(req.message.strip(), decoded_items, agent=agent)
    return {
        "status": "completed",
        "analyses": analyses,
        "combined_query": enriched_query,
    }


@app.post("/api/chat")
@app.post("/api/agent/chat")
def handle_agent_chat(req: ChatRequest):
    """
    Execute a deep agent turn with persistent session memory.
    """
    query_text = req.message.strip()
    decoded_items = _validate_and_decode_attachments(req.attachments)
    if not query_text and not decoded_items:
        raise HTTPException(status_code=400, detail=_API_MESSAGES["empty_query_error"])

    session_id = internal_session_id(req.session_id or uuid4().hex)

    style = _resolve_chat_style(req)

    try:
        agent = get_agent_pipeline()
        final_query = query_text
        if decoded_items:
            final_query, _ = _prepare_query_with_attachments(
                query_text,
                decoded_items,
                agent=agent,
                session_id=session_id,
            )
        result = agent.chat(
            query=final_query,
            session_id=session_id,
            persona=style["persona"],
            tone=style["tone"],
            format_type=style["format_style"],
            custom_persona=style["custom_persona"]
        )
        if isinstance(result, dict):
            _schedule_pdf_prewarm(result.get("citations"))
            result = _include_support_draft(result)
        return _mask_frontend_value(result)
    except Exception as error:
        print(f"[Deep agent chat] {type(error).__name__}")
        raise HTTPException(status_code=500, detail=_API_MESSAGES["chat_internal_error"]) from None


@app.post("/api/agent/status")
def agent_status(req: SessionRequest):
    return _mask_frontend_value(get_agent_pipeline().status(internal_session_id(req.session_id)))


@app.post("/api/agent/resume")
def agent_resume(req: ResumeRequest):
    try:
        result = get_agent_pipeline().resume(
            internal_session_id(req.session_id),
            req.interaction_id,
            req.choice_id,
            req.text,
            choice_ids=req.choice_ids,
        )
        return _mask_frontend_value(_include_support_draft(result))
    except InteractionError as error:
        headers = None
        if getattr(error, "trace_id", None):
            headers = {"X-Trace-ID": error.trace_id}
        raise HTTPException(status_code=error.status_code, detail=str(error), headers=headers) from None
    except Exception as error:
        print(f"[Deep agent resume] {type(error).__name__}")
        headers = None
        if getattr(error, "trace_id", None):
            headers = {"X-Trace-ID": error.trace_id}
        raise HTTPException(status_code=500, detail=_API_MESSAGES["resume_internal_error"], headers=headers) from None


async def _emit_graph_sse_events(step_stream, session_id: str, stream_started: float, error_label: str, default_error_msg: str):
    final_response_text = ""
    has_final_output = False
    audit_status_used = "PASS"
    citations = []
    sources = []
    images = []
    visualization = None
    follow_up_questions = []
    final_metadata = {}

    try:
        async for step_event in step_stream:
            for node_name, node_state in step_event.items():
                if node_name == "awaiting_input":
                    event = {"event_type": "awaiting_input", **node_state}
                    yield _encode_sse_event(event)
                    return
                if "audit_status" in node_state:
                    audit_status_used = str(node_state["audit_status"])

                node_description = _SSE_DESCRIPTIONS.get(node_name, node_name)
                if node_name == "answer_review" and node_state["audit_status"] == "RETRY":
                    node_description = _SSE_DESCRIPTIONS.get("answer_review_retry", node_description)
                action = node_state.get("last_action")
                if action:
                    node_description = f"{action['kind']} · {action['name']} · {action['status']}"
                if node_name == "output_guardrail":
                    has_final_output = True
                    final_response_text = node_state["final_answer"]
                    citations = node_state["citations"]
                    sources = node_state["sources"]
                    images = node_state.get("images", [])
                    visualization = node_state.get("visualization")
                    follow_up_questions = node_state.get("follow_up_questions", [])
                    _schedule_pdf_prewarm(citations)
                    final_metadata = {
                        key: node_state[key] for key in _FINAL_METADATA_KEYS
                    }
                    final_metadata.update({key: node_state[key] for key in _TRACE_METADATA_KEYS if key in node_state})
                    if "dag_telemetry" in node_state:
                        final_metadata["dag_telemetry"] = node_state["dag_telemetry"]
                    if "session_title" in node_state and node_state["session_title"]:
                        final_metadata["session_title"] = node_state["session_title"]
                    if "accepted_interaction_id" in node_state and node_state["accepted_interaction_id"]:
                        final_metadata["accepted_interaction_id"] = node_state["accepted_interaction_id"]

                step_payload = {
                    "event_type": "node_progress",
                    "node": node_name,
                    "description": node_description,
                    "action": action
                }
                if "trace_id" in node_state and node_state["trace_id"]:
                    step_payload["trace_id"] = node_state["trace_id"]
                if "plan" in node_state:
                    step_payload["plan"] = node_state["plan"]
                if node_name == "answer_review":
                    step_payload["audit_status"] = node_state["audit_status"]
                if "dag_node" in node_state:
                    step_payload["dag_node"] = node_state["dag_node"]
                if "dag_telemetry" in node_state:
                    step_payload["dag_telemetry"] = node_state["dag_telemetry"]
                yield _encode_sse_event(step_payload)
                await asyncio.sleep(_STREAM_STEP_DELAY)

        if not has_final_output:
            raise RuntimeError("Agent stream ended before its final output")

        # Redact the complete answer before splitting so secrets that span chunks
        # cannot reach the browser. Keep the original Markdown whitespace.
        answer = _mask_frontend_value(final_response_text)
        chunk_size = 256
        for idx in range(0, len(answer), chunk_size):
            token_payload = {
                "event_type": "token",
                "content": answer[idx:idx + chunk_size]
            }
            token_str = json.dumps(token_payload, ensure_ascii=False)
            yield f"data: {token_str}\n\n"
            if _STREAM_TOKEN_DELAY > 0:
                await asyncio.sleep(_STREAM_TOKEN_DELAY)

        stream_latency_ms = round((time.perf_counter() - stream_started) * 1000.0, 2)
        done_status = "completed"
        if audit_status_used == "CANCELED":
            done_status = "canceled"
        done_payload = {
            "event_type": "done",
            "status": done_status,
            "session_id": session_id,
            "audit_status": audit_status_used,
            "latency_ms": stream_latency_ms,
            "evaluation_metrics": None,
            "citations": citations,
            "sources": sources,
            "images": images,
            "visualization": visualization,
            "follow_up_questions": follow_up_questions,
            "full_answer": final_response_text,
            **final_metadata
        }
        yield _encode_sse_event(_include_support_draft(done_payload))

    except InteractionError as err:
        error_payload = {
            "event_type": "error",
            "status_code": err.status_code,
            "message": str(err)
        }
        if getattr(err, "trace_id", None):
            error_payload["trace_id"] = err.trace_id
        yield _encode_sse_event(error_payload)
    except Exception as err:
        print(f"[{error_label}] {type(err).__name__}")
        error_payload = {
            "event_type": "error",
            "message": default_error_msg
        }
        if getattr(err, "trace_id", None):
            error_payload["trace_id"] = err.trace_id
        yield _encode_sse_event(error_payload)
    finally:
        await step_stream.aclose()


def _encode_sse_event(payload: dict) -> str:
    return f"data: {json.dumps(_mask_frontend_value(payload), ensure_ascii=False)}\n\n"


def _agent_sse_response(events) -> StreamingResponse:
    async def with_keepalive():
        async with aclosing(events):
            while True:
                pending = asyncio.create_task(anext(events))
                try:
                    while not pending.done():
                        ready, _ = await asyncio.wait(
                            (pending,), timeout=_STREAM_KEEPALIVE_SECONDS
                        )
                        if not ready:
                            yield ": keep-alive\n\n"
                    chunk = pending.result()
                except StopAsyncIteration:
                    return
                finally:
                    if not pending.done():
                        pending.cancel()
                    await asyncio.gather(pending, return_exceptions=True)
                yield chunk

    return StreamingResponse(
        with_keepalive(),
        media_type="text/event-stream",
        headers={"Cache-Control": "no-cache, no-transform", "X-Accel-Buffering": "no"},
    )


@app.post("/api/agent/resume/stream")
async def stream_agent_resume(req: ResumeRequest):
    """Server-Sent Events (SSE) streaming endpoint for resuming an interrupted interaction."""
    async def event_generator():
        stream_started = time.perf_counter()
        agent = get_agent_pipeline()
        step_stream = agent.astream_resume(
            internal_session_id(req.session_id),
            req.interaction_id,
            req.choice_id,
            req.text,
            choice_ids=req.choice_ids,
        )
        events = _emit_graph_sse_events(
            step_stream,
            internal_session_id(req.session_id),
            stream_started,
            "Deep agent resume stream",
            _API_MESSAGES["resume_internal_error"],
        )
        async with aclosing(events):
            async for chunk in events:
                yield chunk

    return _agent_sse_response(event_generator())


@app.post("/api/agent/stream")
async def stream_agent_chat(req: ChatRequest):
    """
    Server-Sent Events (SSE) streaming endpoint for real-time node progress and token streaming.
    """
    query_text = req.message.strip()
    decoded_items = []
    if req.attachments:
        decoded_items = await asyncio.to_thread(_validate_and_decode_attachments, req.attachments)
    if query_text == "" and not decoded_items:
        raise HTTPException(status_code=400, detail=_API_MESSAGES["empty_query_error"])

    session_id = internal_session_id(req.session_id or uuid4().hex)

    style = _resolve_chat_style(req)

    async def event_generator():
        stream_started = time.perf_counter()
        try:
            agent = get_agent_pipeline()
            final_query = query_text
            if decoded_items:
                vision_started = time.perf_counter()
                vision_start_payload = {
                    "event_type": "node_progress",
                    "node": "vision_ocr",
                    "description": "Đang phân tích hình ảnh đính kèm qua Cloud Vision...",
                    "action": {"kind": "vision", "name": "cloud_vision_ocr", "status": "RUNNING"},
                    "dag_node": {
                        "stage_id": "input_guardrail",
                        "stage_label": "Input Guardrail",
                        "node": "vision_ocr",
                        "status": "RUNNING",
                        "latency_ms": 0.0,
                        "model": "cloud-vision",
                        "profile": "STANDARD",
                        "tokens": {"input_tokens": 0, "output_tokens": 0, "total_tokens": 0, "estimated": True},
                        "input_summary": {"attachments": len(decoded_items)},
                        "output_summary": {},
                    },
                }
                yield _encode_sse_event(vision_start_payload)
                await asyncio.sleep(_STREAM_STEP_DELAY)
                final_query, vision_analyses = await asyncio.to_thread(
                    _prepare_query_with_attachments,
                    query_text,
                    decoded_items,
                    agent,
                    session_id,
                )
                vision_ms = round((time.perf_counter() - vision_started) * 1000.0, 2)
                vision_all_failed = bool(vision_analyses) and all(
                    item.get("summary") in {_VISION_ERROR_MARKER, _VISION_PRIVACY_MARKER} for item in vision_analyses
                )
                if vision_all_failed:
                    vision_desc = "Không thể đọc nội dung hình ảnh qua Cloud Vision"
                    vision_action_status = "ERROR"
                    vision_dag_status = "ERROR"
                else:
                    vision_desc = "Đã trích xuất thông tin từ hình ảnh đính kèm"
                    vision_action_status = "SUCCESS"
                    vision_dag_status = "PASS"
                vision_done_payload = {
                    "event_type": "node_progress",
                    "node": "vision_ocr",
                    "description": vision_desc,
                    "action": {"kind": "vision", "name": "cloud_vision_ocr", "status": vision_action_status},
                    "dag_node": {
                        "stage_id": "input_guardrail",
                        "stage_label": "Input Guardrail",
                        "node": "vision_ocr",
                        "status": vision_dag_status,
                        "latency_ms": vision_ms,
                        "model": "cloud-vision",
                        "profile": "STANDARD",
                        "tokens": {
                            "input_tokens": 128 * len(decoded_items),
                            "output_tokens": max(16, len(final_query) // 4),
                            "total_tokens": (128 * len(decoded_items)) + max(16, len(final_query) // 4),
                            "estimated": True,
                        },
                        "input_summary": {"attachments": len(decoded_items)},
                        "output_summary": {"extracted_images": len(vision_analyses)},
                    },
                }
                yield _encode_sse_event(vision_done_payload)
                await asyncio.sleep(_STREAM_STEP_DELAY)

            step_stream = agent.astream_chat(
                query=final_query,
                session_id=session_id,
                persona=style["persona"],
                tone=style["tone"],
                format_type=style["format_style"],
                custom_persona=style["custom_persona"]
            )
            events = _emit_graph_sse_events(
                step_stream,
                session_id,
                stream_started,
                "Deep agent stream",
                _API_MESSAGES["chat_internal_error"],
            )
            async with aclosing(events):
                async for chunk in events:
                    yield chunk
        except Exception as err:
            print(f"[Deep agent stream] {type(err).__name__}")
            error_payload = {
                "event_type": "error",
                "message": _API_MESSAGES["chat_internal_error"]
            }
            if getattr(err, "trace_id", None):
                error_payload["trace_id"] = err.trace_id
            yield _encode_sse_event(error_payload)

    return _agent_sse_response(event_generator())


# -----------------------------------------------------------------------------
# 4. LIVE DEBUG & TRACING INSPECTOR API
# -----------------------------------------------------------------------------
def _get_active_tracer():
    agent = get_agent_pipeline()
    tracer_obj = getattr(agent, "tracer", None)
    if tracer_obj is None:
        tracer_obj = getattr(rag_pipeline, "tracer", None)
    return tracer_obj


def _build_debug_system_config(tracer_obj) -> dict:
    points_count = None
    vector_store = getattr(rag_pipeline, "vector_store", None)
    if vector_store is not None and hasattr(vector_store, "count"):
        try:
            points_count = vector_store.count()
        except Exception:
            points_count = None

    tracing_enabled = False
    langsmith_active = False
    langsmith_project = ""
    local_export_enabled = False
    if tracer_obj is not None:
        tracing_enabled = bool(getattr(tracer_obj, "enabled", False))
        langsmith_active = bool(getattr(tracer_obj, "is_langsmith_active", False))
        langsmith_project = str(getattr(tracer_obj, "project_name", "") or "")
        local_export_enabled = bool(getattr(tracer_obj, "local_export_enabled", False))

    return {
        "default_model": "configured",
        "agent_mode": str(_API_CFG["agent_mode"]),
        "embedding_model": "configured",
        "reranker_model": "configured",
        "qdrant_collection": "configured",
        "points_count": points_count,
        "tracing_enabled": tracing_enabled,
        "tracing_provider": "langsmith",
        "langsmith_active": langsmith_active,
        "langsmith_project": langsmith_project,
        "langsmith_url": "",
        "local_export_enabled": local_export_enabled,
    }


def _validate_trace_id(trace_id: str) -> str:
    if not isinstance(trace_id, str) or "\x00" in trace_id:
        raise HTTPException(status_code=400, detail="Invalid trace_id")
    clean = trace_id.strip()
    if not clean or len(clean) > 128:
        raise HTTPException(status_code=400, detail="Invalid trace_id")
    if "/" in clean or "\\" in clean or ".." in clean:
        raise HTTPException(status_code=400, detail="Invalid trace_id")
    return clean


@app.get("/api/debug/traces")
def list_debug_traces(
    session_id: str | None = None,
    scope: str = "session",
    limit: int = 50,
    include_active: bool = True,
):
    """Return trace summaries for the UI Debug & Tracing Inspector."""
    clean_scope = scope.strip().lower()
    if clean_scope not in ("session", "all"):
        raise HTTPException(status_code=400, detail="Invalid scope; expected 'session' or 'all'")
    bounded_limit = max(1, min(int(limit), 200))
    if session_id:
        session_id = internal_session_id(_validate_session_id_param(session_id))

    tracer_obj = _get_active_tracer()
    sys_cfg = _build_debug_system_config(tracer_obj)

    if tracer_obj is not None and hasattr(tracer_obj, "list_debug_traces"):
        payload = tracer_obj.list_debug_traces(
            session_id=session_id,
            scope=clean_scope,
            limit=bounded_limit,
            include_active=include_active,
        )
    else:
        payload = {
            "active_count": 0,
            "total_stored": 0,
            "total_in_memory": 0,
            "session_ref": None,
            "traces": [],
        }
    return _mask_frontend_value({**payload, "system_config": sys_cfg})


@app.get("/api/debug/traces/{trace_id}")
def get_debug_trace_detail(trace_id: str):
    """Return full hierarchical spans, LLM/RAG/Tool/Agent state, and system config for a trace."""
    clean_id = _validate_trace_id(trace_id)
    tracer_obj = _get_active_tracer()
    if tracer_obj is None or not hasattr(tracer_obj, "get_debug_trace"):
        raise HTTPException(status_code=404, detail="Trace not found")
    detail = tracer_obj.get_debug_trace(clean_id)
    if detail is None:
        raise HTTPException(status_code=404, detail="Trace not found")
    return _mask_frontend_value({
        **detail,
        "system_config": _build_debug_system_config(tracer_obj),
    })


@app.delete("/api/debug/traces")
def clear_debug_traces(session_id: str | None = None, scope: str = "session"):
    """Clear stored in-memory debug traces for the current session or globally."""
    clean_scope = scope.strip().lower()
    if clean_scope not in ("session", "all"):
        raise HTTPException(status_code=400, detail="Invalid scope; expected 'session' or 'all'")
    tracer_obj = _get_active_tracer()
    cleared = 0
    if session_id:
        session_id = internal_session_id(_validate_session_id_param(session_id))
    if tracer_obj is not None and hasattr(tracer_obj, "clear_debug_traces"):
        cleared = int(tracer_obj.clear_debug_traces(session_id=session_id, scope=clean_scope))
    return {"cleared": cleared}


# -----------------------------------------------------------------------------
# 4B. MULTI-SESSION HISTORY MANAGEMENT (SYNCED WITH SQLITE CHECKPOINTER)
# -----------------------------------------------------------------------------
def _validate_session_id_param(session_id: str) -> str:
    try:
        return _clean_session_id(session_id)
    except ValueError:
        raise HTTPException(status_code=400, detail="Invalid session_id")


app.include_router(build_operations_router(
    lambda: get_agent_pipeline(), lambda: rag_pipeline.vector_store, _validate_session_id_param,
))


@app.get("/api/sessions")
def list_chat_sessions(q: str = "", limit: int = 100):
    """List persisted chat sessions from SQLite checkpointer/session_meta."""
    bounded_limit = max(1, min(int(limit), 500))
    account = current_account.get()
    options = {}
    if account is not None:
        options["session_prefix"] = account.session_prefix
    result = get_agent_pipeline().list_sessions(search_query=q, limit=bounded_limit, **options)
    if account is not None:
        for session in result["sessions"]:
            session["session_id"] = public_session_id(session["session_id"])
    return result


@app.post("/api/sessions")
def create_chat_session(req: SessionCreateRequest):
    """Create or register a chat session in SQLite session_meta."""
    clean_id = None
    if req.session_id is not None and req.session_id.strip():
        clean_id = _validate_session_id_param(req.session_id)
    if current_account.get() is not None:
        clean_id = internal_session_id(clean_id or uuid4().hex)
    result = get_agent_pipeline().create_session(session_id=clean_id, title=req.title)
    result["session_id"] = public_session_id(result["session_id"])
    return result


@app.get("/api/sessions/{session_id}")
def get_chat_session_detail(session_id: str):
    """Restore full conversation history, citations, images, and DAG telemetry for a session."""
    clean_id = _validate_session_id_param(session_id)
    detail = get_agent_pipeline().get_session_detail(internal_session_id(clean_id))
    if detail is None:
        raise HTTPException(status_code=404, detail="Session not found")
    if current_account.get() is not None:
        return _mask_frontend_value(detail)
    return detail


@app.patch("/api/sessions/{session_id}")
def update_chat_session(session_id: str, req: SessionUpdateRequest):
    """Rename a chat session."""
    clean_id = _validate_session_id_param(session_id)
    if req.title is None:
        raise HTTPException(status_code=400, detail="Nothing to update")
    updated = get_agent_pipeline().update_session_meta(
        internal_session_id(clean_id),
        title=req.title,
    )
    if updated is None:
        raise HTTPException(status_code=404, detail="Session not found")
    if current_account.get() is not None:
        return _mask_frontend_value(updated)
    return updated


@app.delete("/api/sessions/{session_id}")
def delete_chat_session(session_id: str):
    """Delete a chat session and its checkpoints/turns from SQLite."""
    clean_id = _validate_session_id_param(session_id)
    deleted = get_agent_pipeline().delete_session(internal_session_id(clean_id))
    return {"deleted": bool(deleted), "session_id": clean_id}


# -----------------------------------------------------------------------------
# 5. NODE FOLDERS & FILES MANAGEMENT
# -----------------------------------------------------------------------------
@app.get("/api/nodes")
def get_nodes_info():
    """
    Return list of nodes and all files present in input/output directories.
    """
    folders = node_pipe.get_node_folders()
    result = {}
    for node_name, paths in folders.items():
        in_files = []
        if paths["input"].exists():
            for p in sorted(paths["input"].rglob("*")):
                if p.is_file():
                    rel_name = str(p.relative_to(paths["input"])).replace("\\", "/")
                    in_files.append({
                        "name": rel_name,
                        "size_bytes": p.stat().st_size,
                        "modified": time.strftime("%Y-%m-%d %H:%M:%S", time.localtime(p.stat().st_mtime))
                    })

        out_files = []
        if paths["output"].exists():
            for p in sorted(paths["output"].rglob("*")):
                if p.is_file():
                    rel_name = str(p.relative_to(paths["output"])).replace("\\", "/")
                    out_files.append({
                        "name": rel_name,
                        "size_bytes": p.stat().st_size,
                        "modified": time.strftime("%Y-%m-%d %H:%M:%S", time.localtime(p.stat().st_mtime))
                    })

        result[node_name] = {
            "node_name": node_name,
            "input_dir": _safe_rel_dir(paths["input"]),
            "output_dir": _safe_rel_dir(paths["output"]),
            "input_files": in_files,
            "output_files": out_files
        }
    return result


@app.get("/api/nodes/{node_name}/{io_type}/{file_name:path}")
def get_node_file_content(node_name: str, io_type: str, file_name: str):
    """
    Read detailed content of a file in the input or output folder of a node.
    """
    folders = node_pipe.get_node_folders()
    if node_name not in folders:
        raise HTTPException(status_code=404, detail=_API_MESSAGES["node_not_found"].format(node_name=node_name))
    if io_type not in ["input", "output"]:
        raise HTTPException(status_code=400, detail=_API_MESSAGES["invalid_io_type"])

    target_dir = folders[node_name][io_type]
    base_resolved = target_dir.resolve()
    target_file = (target_dir / file_name).resolve()

    if not target_file.is_relative_to(base_resolved):
        raise HTTPException(status_code=403, detail=_API_MESSAGES["invalid_file_path"])

    if not target_file.exists() or not target_file.is_file():
        raise HTTPException(status_code=404, detail=_API_MESSAGES["file_not_found"].format(file_name=file_name))

    try:
        if target_file.suffix.lower() == ".json":
            with open(target_file, "r", encoding="utf-8", errors="replace") as fp:
                data = json.load(fp)
            return {"file_name": file_name, "is_json": True, "content": data}
        else:
            with open(target_file, "r", encoding="utf-8", errors="replace") as fp:
                raw_text = fp.read()
            return {"file_name": file_name, "is_json": False, "content": raw_text}
    except Exception as e:
        raise HTTPException(
            status_code=500,
            detail=_API_MESSAGES["unable_to_read_file"].format(error=app_settings.mask_text(e)),
        )


_SHARED_ASSETS_DIR = app_settings.path(
    app_settings.env("ABANK_ASSET_ROOT").strip() or "agent_banking/chunking/output/assets"
).resolve()
_PUBLICATION_KNOWLEDGE_DIR = app_settings.path(_PATHS_CFG["chunking_output_relpath"]).resolve()
_ASSET_INDEX_CACHE = {}
_HEX_CHARS = "0123456789abcdef"


def _is_valid_asset_id(asset_id: str) -> bool:
    if not isinstance(asset_id, str) or len(asset_id) != 64:
        return False
    for ch in asset_id:
        if ch not in _HEX_CHARS:
            return False
    return True


def _find_asset_file(asset_id: str):
    if not _is_valid_asset_id(asset_id):
        return None
    filename = asset_id + ".png"

    if _SHARED_ASSETS_DIR.is_dir():
        candidate = (_SHARED_ASSETS_DIR / filename).resolve()
        if candidate.is_relative_to(_SHARED_ASSETS_DIR) and candidate.is_file():
            return candidate

    cached = _ASSET_INDEX_CACHE.get(asset_id)
    if cached is not None and cached.is_file():
        return cached

    publication_dirs = [_PUBLICATION_KNOWLEDGE_DIR]
    inventory = Path(rag_pipeline.vector_store.storage_path) / "knowledge_inventory.json"
    if inventory.is_file():
        try:
            entries = json.loads(inventory.read_text(encoding="utf-8")).get("publications", [])
            publication_dirs.extend(Path(item["publication"]) for item in entries if item.get("publication"))
        except (OSError, ValueError):
            pass
    for directory in publication_dirs:
        for pub_assets in (directory / "assets", *directory.glob("*/assets")):
            if not pub_assets.is_dir():
                continue
            pub_base = pub_assets.resolve()
            candidate = (pub_base / filename).resolve()
            if candidate.is_relative_to(pub_base) and candidate.is_file():
                _ASSET_INDEX_CACHE[asset_id] = candidate
                return candidate
    return None


@app.get("/api/assets/{asset_id}")
def get_visual_asset(asset_id: str):
    """Serve a validated cropped or embedded visual asset PNG safely."""
    clean_id = asset_id.strip().lower()
    if not _is_valid_asset_id(clean_id):
        raise HTTPException(status_code=400, detail="Invalid visual asset identifier")
    scope = _publication_scope()
    if scope:
        groups = rag_pipeline.vector_store.source_groups(scope)
        allowed = any(clean_id in {image.get("asset_id"), image.get("sha256")}
                      for chunks in groups.values() for chunk in chunks for image in chunk.get("images", [])
                      if isinstance(image, dict))
        if not allowed:
            raise HTTPException(status_code=404, detail="Visual asset not found in this knowledge scope")
    target = _find_asset_file(clean_id)
    if target is None:
        raise HTTPException(status_code=404, detail="Visual asset not found")
    return FileResponse(
        str(target),
        media_type="image/png",
        headers={"Cache-Control": "private, max-age=86400"}
    )


def _allowed_pdf_dirs() -> list:
    """Return deduplicated resolved directories permitted for PDF preview."""
    override = app_settings.env("ABANK_DOCUMENT_ROOT").strip()
    if override:
        folder = app_settings.path(override).resolve()
        if folder.is_dir():
            return [folder]
        return []
    raw_dirs = [
        app_settings.path(_PATHS_CFG["chunking_input_relpath"]),
        app_settings.path(_PATHS_CFG["retrieval_dataset_relpath"]),
        app_settings.path(_PATHS_CFG["dataset_abank_relpath"]),
        ROOT_DIR / "dataset",
        ROOT_DIR / "dataset" / "A_Bank",
    ]
    resolved_dirs = []
    seen = set()
    for folder in raw_dirs:
        if not folder.is_dir():
            continue
        resolved = folder.resolve()
        key = str(resolved).lower()
        if key not in seen:
            seen.add(key)
            resolved_dirs.append(resolved)
    return resolved_dirs


def _build_inline_content_disposition(filename: str) -> str:
    """Construct RFC 6266 inline Content-Disposition header for UTF-8 filenames."""
    ascii_chars = []
    for ch in filename:
        code = ord(ch)
        if 32 <= code < 127 and ch not in ('"', "\\"):
            ascii_chars.append(ch)
        else:
            ascii_chars.append("_")
    ascii_name = "".join(ascii_chars).strip()
    if not ascii_name:
        ascii_name = "document.pdf"
    encoded_name = quote(filename, safe="")
    return f'inline; filename="{ascii_name}"; filename*=UTF-8\'\'{encoded_name}'


_PDF_OCR_CACHE_DB = (ROOT_DIR / "agent_banking" / "vector_db" / "pdf_ocr_cache.db").resolve()
_PDF_PREWARM_EXECUTOR = ThreadPoolExecutor(max_workers=2, thread_name_prefix="pdf_prewarm")
_PDF_PREWARM_LOCK = threading.Lock()
_PDF_PREWARM_IN_FLIGHT = set()


def _schedule_pdf_prewarm(citations) -> None:
    """Pre-warm OCR bounding box cache in background for cited PDF pages using bounded workers."""
    if not isinstance(citations, list) or not citations:
        return
    snapshot = []
    batch_keys = []
    with _PDF_PREWARM_LOCK:
        for cit in citations:
            if not isinstance(cit, dict):
                continue
            src = str(cit.get("source") or "").strip()
            if not src.lower().endswith(".pdf"):
                continue
            pages = list(cit.get("page_numbers") or ())[:2]
            if not pages:
                pages = [1]
            key = (src.lower(), tuple(pages))
            if key in _PDF_PREWARM_IN_FLIGHT:
                continue
            _PDF_PREWARM_IN_FLIGHT.add(key)
            snapshot.append(cit)
            batch_keys.append(key)
            if len(snapshot) >= 8:
                break
    if not snapshot:
        return
    allowed = _allowed_pdf_dirs()

    def _run():
        try:
            prewarm_pdf_citations(snapshot, allowed, _PDF_OCR_CACHE_DB)
        except Exception:
            pass
        finally:
            with _PDF_PREWARM_LOCK:
                for key in batch_keys:
                    _PDF_PREWARM_IN_FLIGHT.discard(key)

    _PDF_PREWARM_EXECUTOR.submit(_run)


def _indexed_source(source, scope, version=""):
    source_groups = getattr(getattr(rag_pipeline, "vector_store", None), "source_groups", None)
    if source_groups is None:
        return source, []
    groups = source_groups(scope)
    clean = source_key(source)
    exact = [name for name in groups if source_key(name) == clean]
    if not exact and "/" not in clean:
        exact = [name for name in groups if source_key(name).rsplit("/", 1)[-1] == clean]
    if len(exact) != 1:
        return source, []
    name = exact[0]
    chunks = groups[name]
    if version:
        chunks = [chunk for chunk in chunks if chunk["business_metadata"].get("document_version") == version]
    return name, chunks


def _indexed_chunk(chunks, chunk_id):
    if not chunk_id:
        return None
    base_id = chunk_id.split(":row:", 1)[0].removesuffix(":summary")
    return next((chunk for chunk in chunks if chunk["chunk_id"] == base_id), None)


def _resolve_safe_document(source: str, allowed_exts: tuple, version: str = "") -> Path:
    """Resolve a PDF, DOCX, or XLSX document safely or raise structured HTTP errors."""
    scope = _publication_scope()
    if version and not is_document_version(version):
        raise HTTPException(status_code=400, detail="Invalid document version")
    canonical, indexed = source, []
    if scope or version:
        canonical, indexed = _indexed_source(source, scope, version)
        if not indexed:
            raise HTTPException(status_code=404, detail="Document revision is unavailable in this knowledge scope")
    if version and Path(canonical).suffix.lower() in allowed_exts:
        try:
            archived = revision_path(Path(rag_pipeline.vector_store.storage_path) / "revisions", canonical, version)
            if archived.is_file() and document_matches_version(archived, version):
                return archived
        except (ValueError, OSError):
            pass
    try:
        resolved = find_document_path(canonical, _allowed_pdf_dirs(), allowed_exts=allowed_exts)
    except PermissionError:
        raise HTTPException(status_code=403, detail="Invalid document path") from None
    except ValueError as err:
        raise HTTPException(status_code=400, detail=str(err)) from None
    if resolved is None:
        raise HTTPException(status_code=404, detail="Document not found")
    if version and not document_matches_version(resolved, version):
        raise HTTPException(status_code=409, detail="The cited revision differs from the current source file")
    return resolved


@app.get("/api/documents/pdf")
def get_source_pdf(source: str, version: str = ""):
    """Stream the original source PDF inline so browsers can jump directly to #page=N."""
    target = _resolve_safe_document(source, (".pdf",), version)
    return FileResponse(
        str(target),
        media_type="application/pdf",
        headers={
            "Content-Disposition": _build_inline_content_disposition(Path(source).name),
            "Cache-Control": "private, max-age=3600",
        },
    )


@app.get("/api/documents/file")
def get_source_document_file(source: str, version: str = ""):
    """Stream or download an original PDF, DOCX, or XLSX source document safely."""
    target = _resolve_safe_document(source, (".pdf", ".docx", ".xlsx"), version)
    ext = target.suffix.lower()
    mime = "application/octet-stream"
    if ext == ".pdf":
        mime = "application/pdf"
    elif ext == ".docx":
        mime = "application/vnd.openxmlformats-officedocument.wordprocessingml.document"
    elif ext == ".xlsx":
        mime = "application/vnd.openxmlformats-officedocument.spreadsheetml.sheet"
    return FileResponse(
        str(target),
        media_type=mime,
        headers={
            "Content-Disposition": _build_inline_content_disposition(Path(source).name),
            "Cache-Control": "private, max-age=3600",
        },
    )


@app.get("/api/documents/docx/preview")
def preview_docx_document(source: str, chunk_id: str = "", version: str = ""):
    """Render a Word (.docx) document to structured HTML with 1:1 XPath anchors."""
    target = _resolve_safe_document(source, (".docx",), version)
    _, chunks = _indexed_source(source, _publication_scope(), version)
    try:
        return render_docx_preview(
            target,
            source,
            chunk_id=chunk_id.strip(),
            indexed_chunk=_indexed_chunk(chunks, chunk_id.strip()),
            document_version=version,
        )
    except ValueError as err:
        raise HTTPException(status_code=400, detail=str(err)) from None


@app.get("/api/documents/docx/media")
def get_docx_embedded_media(source: str, part: str, version: str = ""):
    """Serve an embedded image from inside a Word (.docx) document safely."""
    target = _resolve_safe_document(source, (".docx",), version)
    try:
        raw_bytes, mime = read_docx_media(target, part)
    except PermissionError:
        raise HTTPException(status_code=403, detail="Invalid DOCX media path") from None
    except FileNotFoundError:
        raise HTTPException(status_code=404, detail="DOCX media not found") from None
    return Response(
        content=raw_bytes,
        media_type=mime,
        headers={"Cache-Control": "private, max-age=86400"},
    )


@app.get("/api/documents/xlsx/preview")
def preview_xlsx_document(
    source: str,
    sheet: str = "",
    range: str = "",
    chunk_id: str = "",
    version: str = "",
):
    """Render an Excel (.xlsx) workbook with sheets, merged cells, and target range bounds."""
    target = _resolve_safe_document(source, (".xlsx",), version)
    _, chunks = _indexed_source(source, _publication_scope(), version)
    try:
        return render_xlsx_preview(
            target,
            source,
            target_sheet=sheet,
            target_range=range,
            chunk_id=chunk_id.strip(),
            indexed_chunk=_indexed_chunk(chunks, chunk_id.strip()),
        )
    except Exception as err:
        raise HTTPException(status_code=400, detail=f"Cannot parse XLSX: {type(err).__name__}") from None


@app.get("/api/documents/pdf/manifest")
def get_source_pdf_manifest(source: str, version: str = ""):
    """Return total pages and dimensions for full in-UI PDF reading."""
    target = _resolve_safe_document(source, (".pdf",), version)
    return get_pdf_manifest(target, source)


@app.get("/api/documents/pdf/page")
def get_source_pdf_page_image(source: str, page: int = 1, dpi: int = 144, version: str = ""):
    """Render a crisp PNG image of a single PDF page for the in-UI reader."""
    target = _resolve_safe_document(source, (".pdf",), version)
    try:
        png_bytes = render_pdf_page_png(target, page, dpi=dpi)
    except IndexError:
        raise HTTPException(status_code=404, detail="PDF page out of range") from None
    return Response(
        content=png_bytes,
        media_type="image/png",
        headers={"Cache-Control": "private, max-age=3600"},
    )


@app.get("/api/documents/pdf/region")
def get_source_pdf_region_image(source: str, page: int, bbox: str, version: str = ""):
    """Serve a high-resolution PNG of a cited PDF region."""
    try:
        if len(bbox) > 128:
            raise ValueError("Invalid PDF region")
        coordinates = tuple(float(value) for value in bbox.split(","))
        target = _resolve_safe_document(source, (".pdf",), version)
        png_bytes = render_pdf_region_png(target, page, coordinates)
    except IndexError:
        raise HTTPException(status_code=404, detail="PDF page out of range") from None
    except ValueError:
        raise HTTPException(status_code=400, detail="Invalid PDF region") from None
    return Response(
        content=png_bytes,
        media_type="image/png",
        headers={"Cache-Control": "private, max-age=3600"},
    )


@app.post("/api/documents/pdf/locate")
def locate_pdf_citation_passages(req: PdfLocateRequest):
    """Locate Level-2 exact bounding boxes for a citation inside its PDF pages."""
    target = _resolve_safe_document(req.source, (".pdf",), req.version)
    _, chunks = _indexed_source(req.source, _publication_scope(), req.version)
    return locate_pdf_passages(
        target,
        _PDF_OCR_CACHE_DB,
        req.page_numbers,
        excerpt=req.excerpt,
        section_title=req.section_title,
        chunk_id=req.chunk_id,
        images=req.images,
        indexed_chunk=_indexed_chunk(chunks, req.chunk_id),
    )


@app.get("/api/documents/pdf/search")
def search_source_pdf(source: str, q: str = "", version: str = ""):
    """Search inside a PDF across chunks, native text, and OCR cache."""
    target = _resolve_safe_document(source, (".pdf",), version)
    _, chunks = _indexed_source(source, _publication_scope(), version)
    return search_pdf_document(
        target,
        source,
        q,
        _PDF_OCR_CACHE_DB,
        indexed_chunks=chunks,
    )


if __name__ == "__main__":
    host = str(_API_CFG["host"])
    access_token = app_settings.secret("ABANK_KNOWLEDGE_ACCESS_TOKEN").get_secret_value()
    if host not in {"127.0.0.1", "localhost", "::1"} and not (access_token or app_settings.env("ABANK_ACCOUNTS_FILE").strip()):
        raise RuntimeError("Configure workspace accounts or an access token before starting a shared API")
    port = int(_API_CFG["port"])
    print("=" * 70)
    print(_STARTUP_BANNER["title"])
    print(_STARTUP_BANNER["web_ui_prefix"].format(host=host, port=port))
    print(_STARTUP_BANNER["api_doc_prefix"].format(host=host, port=port))
    print("=" * 70)
    uvicorn.run(app, host=host, port=port)
