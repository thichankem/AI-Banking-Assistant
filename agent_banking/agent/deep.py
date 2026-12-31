"""Banking agent harness with planning, isolated workers and independent review."""

import json
from unicodedata import normalize
from uuid import uuid4

from langgraph.types import interrupt

from agent_banking.agent.memory import (
    MAX_COMPACT_PER_TURN,
    RECENT_MESSAGES,
    change_note,
    compact_memory,
    memory_view,
    public_memory,
    should_compact,
)
from agent_banking.agent.model_protocol import ARTIFACT_REVIEW_SCHEMA, REVIEW_SCHEMA, StructuredModel
from agent_banking.config.settings import settings
from agent_banking.agent.document_context import (
    enrich_citations as _enrich_citations,
    extract_citation_provenance as _extract_citation_provenance,
    extract_page_numbers as _extract_page_numbers,
    resolve_cited_images as _resolve_cited_images,
)
from agent_banking.agent.visual_layout import sanitize_presentation_arguments as _sanitize_presentation_arguments
from agent_banking.core.numeric_tokens import (
    _FX_SPLIT_CHARS,
    collect_financial_tokens as _collect_financial_tokens,
    derived_numeric_tokens as _derived_numeric_tokens,
    detect_table_unit_mult as _detect_table_unit_mult,
    extract_canonical_numeric_tokens,
    extract_fx_tokens as _extract_fx_tokens,
    is_unit_table_header as _is_unit_table_header,
    line_draft_financial_tokens as _line_draft_financial_tokens,
    strip_thousands_separators as _strip_thousands_separators,
)
from agent_banking.core.policy_dates import policy_query_date
from agent_banking.agent.simulator import SIMULATOR_SCHEMA, SKILL_ID as SIMULATOR_SKILL
from agent_banking.agent.visualization import (
    MAX_RECENT as MAX_RECENT_VISUALIZATIONS,
    SKILL_ID as VISUALIZATION_SKILL,
    VISUALIZATION_SCHEMA,
    recent_visualizations,
)
from agent_banking.agent.react import (
    BankingReActNodes,
    FALLBACK_ANSWER,
    MAX_EVIDENCE,
    _normalize_citation_markers,
    _reference_numbers,
    _strip_invalid_citation_markers,
    fallback_answer_for_query,
    is_fallback_answer,
    legal_searches_remaining,
)
from agent_banking.core.fallback import ModelFallbackError, is_temporary_error
from agent_banking.core.search_text import search_key
from agent_banking.skills.skill_registry import resolve_skill
from agent_banking.tools.extensions.banking_query import parse_banking_query
from agent_banking.tools.extensions.legal_web_search import TOOL_NAME as LEGAL_WEB_SEARCH_TOOL
from agent_banking.tools.extensions.present_visualization import TOOL_NAME as PRESENT_VISUALIZATION_TOOL, prepare_presentation, present_visualization
from agent_banking.tools.rag_tool import _extract_explicit_doc_codes, _source_stem
from agent_banking.tracing.tracer import annotate_span, trace_span

_AGT_CFG = settings.section("agent")
_PROFILES = settings.prompt_data("profiles")

ANSWER_SCOPE = settings.prompt("agent.policy.answer_scope")
COORDINATION_POLICY = settings.prompt("agent.policy.coordination_policy")
REVIEW_SCOPE = settings.prompt("agent.policy.review_scope")
SUMMARY_MAX_WORDS = int(_AGT_CFG["summary_max_words"])
SUMMARY_MAX_POINTS = int(_AGT_CFG["summary_max_points"])
SUMMARY_INSTRUCTION = settings.prompt(
    "agent.policy.summary_instruction",
    max_words=SUMMARY_MAX_WORDS,
    max_points=SUMMARY_MAX_POINTS,
)

PERSONA_PROFILES = dict(_PROFILES["personas"])
TONE_PROFILES = dict(_PROFILES["tones"])
FORMAT_PROFILES = dict(_PROFILES["formats"])

MAX_ACTIONS = int(_AGT_CFG["max_actions"])
MAX_DELEGATIONS = int(_AGT_CFG["max_delegations"])
MAX_WORKER_ACTIONS = int(_AGT_CFG["max_worker_actions"])
MAX_REVISIONS = int(_AGT_CFG["max_revisions"])
MAX_INTERACTIONS = int(_AGT_CFG["max_interactions"])
MAX_ACTIVE_SKILL_BYTES = int(_AGT_CFG["max_active_skill_bytes"])
RESTRICTED_CARD_FIELDS = tuple(_AGT_CFG["restricted_card_fields"])
WORKERS = dict(_AGT_CFG["workers"])

BASE_PROMPT = settings.prompt("agent.deep.base")
COORDINATOR_PROMPT = settings.prompt("agent.deep.coordinator")
WORKER_PROMPT = settings.prompt("agent.deep.worker")
REVIEW_PROMPT = settings.prompt("agent.deep.review")
PARTIAL_REVIEW_PROMPT = settings.prompt("agent.deep.partial_review")

_RECOVER_PROMPT = settings.prompt("agent.deep.recover")
_PARTIAL_RECOVERY_PROMPT = settings.prompt("agent.deep.partial_recovery")
_COORDINATOR_SKILL_HINT = settings.prompt("agent.deep.coordinator_skill_hint")
_REVISION_INSTRUCTION = settings.prompt("agent.deep.revision_instruction")
_REVIEW_REPAIR_INSTRUCTION = settings.prompt("agent.deep.review_repair_instruction")
_DEEP_MESSAGES = settings.prompt_data("agent.messages.deep", {})

_REVIEW_NUMERIC_MARKERS = tuple(_AGT_CFG["review_numeric_markers"])
_COMPACT_OBSERVATION_MAX_BYTES = int(_AGT_CFG["compact_observation_max_bytes"])
_MAX_SOURCE_INVENTORY_ITEMS = int(_AGT_CFG["max_source_inventory_items"])
_PRESERVED_RETRIEVAL_KEYS = tuple(_AGT_CFG["preserved_retrieval_keys"])
_SUPPORT_HISTORY_LIMIT = int(_AGT_CFG["support_history_messages_limit"])
_SUPPORT_NOTES_LIMIT = int(_AGT_CFG["support_notes_limit"])
_SUPPORT_MESSAGE_MAX_CHARS = int(_AGT_CFG["support_message_max_chars"])
_SUPPORT_USER_TEXT_MAX_CHARS = int(_AGT_CFG["support_user_text_max_chars"])
_SUPPORT_TOOL_JSON_MAX_CHARS = int(_AGT_CFG["support_tool_json_max_chars"])
_QUERY_HINTS_MAX_QUERY_CHARS = int(_AGT_CFG["query_hints_max_query_chars"])
_QUERY_HINTS_MAX_TEXT_CHARS = int(_AGT_CFG["query_hints_max_text_chars"])
_QUERY_HINTS_MAX_KEYWORDS = int(_AGT_CFG["query_hints_max_keywords"])
_QUERY_HINTS_MAX_ACRONYMS = int(_AGT_CFG["query_hints_max_acronyms"])
_HISTORY_MESSAGE_MAX_CHARS = int(_AGT_CFG["history_message_max_chars"])
_REVIEW_UNLINKED_EVIDENCE_LIMIT = int(_AGT_CFG["review_unlinked_evidence_limit"])
_DECIDE_MAX_TOKENS = int(_AGT_CFG["decide_max_tokens"])
_RECOVER_MAX_TOKENS = int(_AGT_CFG["recover_max_tokens"])
_WORKER_MAX_TOKENS = int(_AGT_CFG["worker_max_tokens"])
_PARTIAL_RECOVERY_MAX_TOKENS = int(_AGT_CFG["partial_recovery_max_tokens"])
_PARTIAL_RECOVERY_MAX_SOURCES = int(_AGT_CFG["partial_recovery_max_sources"])
_REVIEW_MAX_TOKENS = int(_AGT_CFG["review_max_tokens"])
_PARTIAL_REVIEW_MAX_TOKENS = int(_AGT_CFG["partial_review_max_tokens"])
_DEFAULT_PERSONA = str(_AGT_CFG["default_persona"])
_DEFAULT_TONE = str(_AGT_CFG["default_tone"])
_DEFAULT_FORMAT_TYPE = str(_AGT_CFG["default_format_type"])
_QUICK_THRESHOLD_WORDS = int(_AGT_CFG["quick_persona_review_threshold"])
_QUICK_TARGET_WORDS = int(_AGT_CFG["quick_persona_target_words"])
_SEARCH_BUDGET_LIMIT = int(_AGT_CFG["search_budget_limit"])
_ZERO_EVIDENCE_STREAK_LIMIT = int(_AGT_CFG["zero_evidence_streak_limit"])
_RETRY_SUMMARY_FLOOR = int(_AGT_CFG["retry_summary_floor_words"])
_RETRY_SUMMARY_MARGIN = int(_AGT_CFG["retry_summary_margin_words"])
_VALIDATION_ERROR_CHARS = int(_AGT_CFG["validation_error_preview_chars"])
_REVISION_FAILURE_CHARS = int(_AGT_CFG["revision_failure_preview_chars"])


def _label(index: int) -> str:
    """Format a 1-based evidence source label such as '[Source 1]'."""
    prefix = _DEEP_MESSAGES.get("source_label_prefix", "[Source ")
    suffix = _DEEP_MESSAGES.get("source_label_suffix", "]")
    return f"{prefix}{index}{suffix}"


def _alnum_or_space(text: str) -> str:
    """Replace non-alphanumeric chars with spaces and collapse whitespace with padding."""
    chars = []
    for ch in text:
        if ch.isalnum():
            chars.append(ch)
        else:
            chars.append(" ")
    return " " + " ".join("".join(chars).split()) + " "


def _evidence_view(evidence: list[dict]) -> list[dict]:
    """Build compact prompt-ready evidence records with page and location metadata."""
    result = []
    for item in evidence:
        chunk = item["chunk"]
        meta = chunk.get("business_metadata") or {}
        record = {"label": _label(item["index"]), "text": item["context"], "source": item["source"],
                  "version": meta.get("document_version", "")}
        temporal = meta.get("temporal")
        if isinstance(temporal, dict) and (
            temporal.get("requested_date") or temporal.get("status") in ("conflict", "effective")
        ):
            record["temporal"] = temporal
        if type(chunk.get("source_offset")) is int:
            record["source_offset"] = chunk["source_offset"]
        if chunk.get("context_for"):
            record["context_neighbor"] = True
        pages = _extract_page_numbers(meta)
        if pages:
            record["pages"] = pages
        section_title = str(chunk.get("section_title") or "").strip()
        if section_title:
            record["section"] = section_title
        breadcrumb = str(chunk.get("breadcrumb") or "").strip()
        if breadcrumb and breadcrumb != section_title:
            record["breadcrumb"] = breadcrumb
        prov_summary = _extract_citation_provenance(meta)
        locs = prov_summary.get("locations")
        if isinstance(locs, list) and locs:
            compact_locs = []
            for loc in locs[:2]:
                entry = {}
                for k in ("part", "xpath", "region", "page_number", "page_index", "sheet_name", "cell_range", "source_row"):
                    if k in loc:
                        entry[k] = loc[k]
                if entry:
                    compact_locs.append(entry)
            if compact_locs:
                record["locations"] = compact_locs
        cit_meta = meta.get("citation")
        if isinstance(cit_meta, dict) and cit_meta.get("sheet_name"):
            record["sheet_name"] = str(cit_meta["sheet_name"])
            if cit_meta.get("cell_ranges"):
                record["cell_ranges"] = list(cit_meta["cell_ranges"])
        result.append(record)
    return result


def _split_user_and_attachment(text: str) -> tuple[str, str]:
    """Split user prompt text from any appended Cloud Vision attachment summary."""
    for marker in (
        "[Extracted information from customer attached image:",
        "[Thông tin trích xuất từ ảnh đính kèm của khách hàng:",
    ):
        pos = text.find(marker)
        if pos >= 0:
            user_part = text[:pos].strip()
            attach_part = text[pos:].strip()
            return user_part, attach_part
    return text, ""


def _support_view(state: dict) -> dict:
    """Collect customer, attachment, prior answer, and tool outputs for grounding."""
    turn = state["react_turn"]
    user_messages = []
    assistant_messages = []
    attachment_segments = []
    for item in state.get("chat_history", [])[-_SUPPORT_HISTORY_LIMIT:]:
        if item["role"] == "user":
            u_part, a_part = _split_user_and_attachment(str(item["content"]))
            if u_part:
                user_messages.append(u_part)
            if a_part:
                attachment_segments.append(a_part)
        elif item["role"] == "assistant":
            a_text = str(item["content"]).strip()
            if a_text and not is_fallback_answer(a_text):
                assistant_messages.append(a_text)
    cur_u, cur_a = _split_user_and_attachment(str(state["user_query"]))
    if cur_u:
        user_messages.append(cur_u)
    elif not cur_a:
        user_messages.append(str(state["user_query"]))
    if cur_a:
        attachment_segments.append(cur_a)
    user_messages += [reply["response"] for reply in state["human_replies"]]
    notes = [item["value"] for item in memory_view(state)["notes"].values()]
    user_messages = notes[:_SUPPORT_NOTES_LIMIT] + user_messages
    user_label = _DEEP_MESSAGES.get("user_support_label", "[Customer]")
    tool_prefix = _DEEP_MESSAGES.get("tool_support_prefix", "[Tool ")
    result = {user_label: "\n".join(text[:_SUPPORT_MESSAGE_MAX_CHARS] for text in user_messages)[-_SUPPORT_USER_TEXT_MAX_CHARS:]}
    if attachment_segments:
        attach_budget = max(_SUPPORT_MESSAGE_MAX_CHARS, 3600)
        result["[Attached Image]"] = "\n".join(seg[:attach_budget] for seg in attachment_segments)[-attach_budget:]
    if assistant_messages:
        result["[Prior Verified Answer]"] = "\n---\n".join(
            text[:_SUPPORT_MESSAGE_MAX_CHARS] for text in assistant_messages
        )[-_SUPPORT_USER_TEXT_MAX_CHARS:]

    def add(observation):
        """Append a successful non-retrieval tool or skill observation to support."""
        if observation["status"] == "SUCCESS" and not observation.get("retrieval") and observation["kind"] in ("tool", "skill"):
            value = {"result": observation.get("data", {}), "simulation": observation.get("simulation", False)}
            result[f"{tool_prefix}{len(result)}]"] = json.dumps(value, ensure_ascii=False)[:_SUPPORT_TOOL_JSON_MAX_CHARS]

    for observation in turn["observations"]:
        add(observation)
        for item in observation.get("data", {}).get("worker_observations", []):
            add(item)
    return result


def _fold_quote(value: str) -> str:
    """Unicode-normalize, case-fold, and tokenize text for fuzzy quote matching."""
    canonical = normalize("NFC", value).casefold()
    # Formatting may differ between Markdown, plain text, and a quoted table cell.
    return _alnum_or_space(canonical)


def _matches_table_cells(quote, source_text):
    """Return True if quote matches contiguous cells on a single Markdown table row."""
    # Allow a quote made from complete cells in order on one row.
    for line in source_text.splitlines():
        if line.count("|") < 2:
            continue
        remaining = quote
        for cell in line.split("|"):
            text = _fold_quote(_strip_thousands_separators(cell)).strip()
            if not text:
                continue
            if remaining == text:
                return True
            if remaining.startswith(text + " "):
                remaining = remaining[len(text) + 1:]
    return False


_FINANCIAL_UNIT_MARKERS = frozenset((
    "vnd", "vnđ", "đồng", "dong", "đ",
    "triệu", "trieu", "tỷ", "ty", "tỉ",
    "nghìn", "ngàn", "nghin", "ngan",
))


def _is_numeric_word(token: str) -> bool:
    """Return True if token contains digits and only optional decimal separators."""
    if not token:
        return False
    has_digit = False
    for ch in token:
        if "0" <= ch <= "9":
            has_digit = True
        elif ch not in (".", ","):
            return False
    return has_digit


def _strip_line_list_prefix(line: str) -> str:
    """Strip leading bullet or numbered-list markers from a text line."""
    stripped = line.lstrip()
    if stripped.startswith(("- ", "* ", "• ")):
        stripped = stripped[2:].lstrip()
    idx = 0
    while idx < len(stripped) and stripped[idx].isdigit():
        idx += 1
    if idx > 0 and idx < len(stripped) and stripped[idx] in (".", ")"):
        return stripped[idx + 1:].lstrip()
    return stripped


def _has_unsourced_figure_or_contact(plain: str) -> bool:
    """Detect actual financial figures or contact numbers without matching exchange-rate prose."""
    if not plain:
        return False
    if extract_canonical_numeric_tokens(plain, max_tokens=8) or _extract_fx_tokens(plain):
        return True
    normalized = normalize("NFC", plain).casefold()
    words = []
    for raw_line in normalized.splitlines():
        work = _strip_line_list_prefix(raw_line)
        for ch in _FX_SPLIT_CHARS:
            if ch in work:
                work = work.replace(ch, " ")
        for raw_tok in work.split():
            tok = raw_tok.strip(",.;!?*+<>=")
            if tok:
                words.append(tok)
    for idx, tok in enumerate(words):
        if tok.endswith("%") and any("0" <= ch <= "9" for ch in tok[:-1]):
            return True
        if tok in _FINANCIAL_UNIT_MARKERS and idx > 0 and _is_numeric_word(words[idx - 1]):
            return True
        cut = -1
        for pos, ch in enumerate(tok):
            if not (("0" <= ch <= "9") or ch in (".", ",")):
                cut = pos
                break
        if cut > 0 and _is_numeric_word(tok[:cut]) and tok[cut:] in _FINANCIAL_UNIT_MARKERS:
            return True
    padded_words = " " + " ".join(words) + " "
    has_contact_marker = False
    for raw_marker in _REVIEW_NUMERIC_MARKERS:
        marker = normalize("NFC", str(raw_marker)).casefold().strip()
        if not marker or marker == "%" or marker in _FINANCIAL_UNIT_MARKERS:
            continue
        if f" {marker} " in padded_words:
            has_contact_marker = True
            break
    if has_contact_marker:
        for raw_line in normalized.splitlines():
            clean_line = _strip_line_list_prefix(raw_line)
            for raw_tok in clean_line.split():
                tok = raw_tok.strip(",.;!?*+<>=\"'()[]{}")
                if tok != "24/7" and any("0" <= ch <= "9" for ch in tok):
                    return True
    return False


def validate_review(verdict: dict, draft: str, citations: list, evidence: list, support: dict) -> None:
    """Verify approved review coverage, quotes, labels, and cited financial numbers."""
    sources = {item["label"]: item["text"] for item in evidence}
    sources.update(support)
    if any(item["status"] == "missing" for item in verdict["coverage"]):
        raise ValueError("Missing requested item")
    claimed = set()
    draft_text = _fold_quote(draft)
    plain = draft.casefold()
    for citation in citations:
        plain = plain.replace(citation["label"].casefold(), "")
    if not verdict["claims"] and _has_unsourced_figure_or_contact(plain):
        raise ValueError("Unsupported financial figure or contact")
    source_labels = {_fold_quote(label): label for label in sources}
    for item in verdict["claims"]:
        source = source_labels.get(_fold_quote(item["source"]))
        excerpt = item.get("claim", "")
        if "draft_line" in item:
            draft_lines = draft.splitlines()
            pointer = item["draft_line"]
            if type(pointer) is not int or not 1 <= pointer <= len(draft_lines):
                raise ValueError("Invalid draft evidence line")
            candidate_line = draft_lines[pointer - 1]
            if _fold_quote(candidate_line).strip() and _fold_quote(candidate_line) in draft_text:
                excerpt = candidate_line
            elif item.get("claim") and _fold_quote(item["claim"]).strip() in draft_text:
                excerpt = item["claim"]
            else:
                excerpt = candidate_line
        claim = _fold_quote(excerpt)
        if source is None:
            raise ValueError("Invalid claim source label")
        if not claim.strip() or claim not in draft_text:
            raise ValueError("Invalid claim excerpt from draft")
        full_source_text = sources[source]
        source_text = full_source_text
        if "line" in item:
            lines = source_text.splitlines()
            line = item["line"]
            if type(line) is not int or not 1 <= line <= len(lines):
                raise ValueError("Invalid claim evidence line")
            if not _fold_quote(lines[line - 1]).strip():
                if item.get("quote") is None:
                    raise ValueError("Invalid claim evidence line")
            else:
                source_text = lines[line - 1]
        quote = item.get("quote")
        if quote is not None:
            clean_quote = str(quote).strip()
            q_parts = clean_quote.split(" ", 1)
            if len(q_parts) == 2 and len(q_parts[0]) >= 2 and q_parts[0][0] in ("L", "l", "D", "d") and q_parts[0][1:].isdigit():
                clean_quote = q_parts[1].strip()
            folded_q = _fold_quote(clean_quote).strip()
            if not folded_q:
                raise ValueError("Invalid claim evidence excerpt")
            full_folded = _fold_quote(full_source_text)
            src_folded = _fold_quote(source_text)
            compact_q = _fold_quote(_strip_thousands_separators(clean_quote)).strip()
            compact_full = _fold_quote(_strip_thousands_separators(full_source_text))
            if (not any(f" {folded_q} " in value for value in (src_folded, full_folded))
                    and f" {compact_q} " not in compact_full and not _matches_table_cells(compact_q, source_text)):
                raise ValueError("Invalid claim evidence excerpt")
        claimed.add(source)
    if verdict.get("verdict", "approve") == "approve":
        missing = [item["label"] for item in citations if item["label"] not in claimed]
        if citations and not any(item["label"] in claimed for item in citations):
            raise ValueError("Citation missing claim grounding: " + ", ".join(missing))
        labels = {item["label"] for item in citations}
        ungrounded_line_cites = []
        active_draft_table_mult = 0
        for line in _normalize_citation_markers(draft).replace(". ", ".\n").splitlines():
            stripped_l = line.strip()
            if "|" in stripped_l:
                cells_l = [part.strip() for part in stripped_l.strip("|").split("|")]
                if _is_unit_table_header(cells_l):
                    active_draft_table_mult = 0
                    for c in cells_l:
                        det_hdr = _detect_table_unit_mult(c)
                        if det_hdr and det_hdr > 0:
                            active_draft_table_mult = det_hdr
                            break
            else:
                low_l = stripped_l.casefold()
                if "đơn vị" in low_l or "don vi" in low_l or "đvt" in low_l:
                    det_dl = _detect_table_unit_mult(low_l)
                    if det_dl and det_dl > 0:
                        active_draft_table_mult = det_dl
                elif stripped_l:
                    active_draft_table_mult = 0
            line_labels = [label for label in labels if label.casefold() in line.casefold()]
            if not line_labels:
                continue
            if not any(lbl in claimed for lbl in line_labels):
                for lbl in line_labels:
                    if lbl not in claimed and lbl not in ungrounded_line_cites:
                        ungrounded_line_cites.append(lbl)
            numbers = _line_draft_financial_tokens(line, table_mult=active_draft_table_mult)
            fx_numbers = _extract_fx_tokens(line)
            source_numbers = set()
            source_fx = set()
            user_label = _DEEP_MESSAGES.get("user_support_label", "[Customer]")
            tool_prefix = _DEEP_MESSAGES.get("tool_support_prefix", "[Tool ")
            grounded_support = {
                key for key in support
                if key == user_label or key.startswith(tool_prefix) or key in ("[Attached Image]", "[Prior Verified Answer]")
            }
            for label in set(line_labels) | (claimed & support.keys()) | grounded_support:
                src_val = sources.get(label, "")
                source_numbers.update(_collect_financial_tokens(src_val))
                source_fx.update(_extract_fx_tokens(src_val))
            derived_numbers = _derived_numeric_tokens(source_numbers)
            bad_tokens = (numbers - (source_numbers | derived_numbers)) | (fx_numbers - source_fx)
            if bad_tokens:
                hints_list = []
                for b_tok in sorted(bad_tokens)[:4]:
                    alt_labels = []
                    for ev_item in evidence:
                        ev_lbl = ev_item.get("label", "")
                        if not ev_lbl or ev_lbl in line_labels:
                            continue
                        ev_txt = ev_item.get("text", "")
                        if b_tok in _collect_financial_tokens(ev_txt, include_fx=b_tok.startswith("~fx_")):
                            alt_labels.append(ev_lbl)
                    if alt_labels:
                        hints_list.append(f"{b_tok} found in {', '.join(alt_labels[:2])}")
                    else:
                        hints_list.append(b_tok)
                detail = ", ".join(hints_list)
                raise ValueError(f"Unsupported financial figure in cited answer line ({detail})")
        if ungrounded_line_cites:
            raise ValueError("Citation missing claim grounding: " + ", ".join(ungrounded_line_cites))


def _compact_observations(observations: list[dict]) -> list[dict]:
    """Shrink large observation payloads while preserving key retrieval metadata."""
    bounded = []
    for observation in observations:
        if observation["kind"] == "inspect_skill":
            bounded.append({key: value for key, value in observation.items() if key != "data"})
            continue
        data = observation.get("data")
        if not isinstance(data, dict):
            bounded.append(observation)
            continue
        if observation.get("retrieval"):
            compact_docs = []
            for item in data.get("documents", []):
                if isinstance(item, dict) and "label" in item:
                    compact_docs.append(item["label"])
                else:
                    compact_docs.append(item)
            compact_related = []
            for item in data.get("related_documents", []):
                if isinstance(item, dict) and "label" in item:
                    compact_related.append(item["label"])
                else:
                    compact_related.append(item)
            data = {**data, "documents": compact_docs, "related_documents": compact_related}
        encoded = json.dumps(data, ensure_ascii=False)
        if len(encoded) > _COMPACT_OBSERVATION_MAX_BYTES:
            if observation.get("retrieval"):
                preserved = {}
                for keep_key in _PRESERVED_RETRIEVAL_KEYS:
                    if keep_key in data:
                        preserved[keep_key] = data[keep_key]
                preserved["truncated"] = True
                if len(json.dumps(preserved, ensure_ascii=False)) <= _COMPACT_OBSERVATION_MAX_BYTES:
                    data = preserved
                else:
                    if isinstance(preserved.get("retrieval_quality"), dict):
                        rq = dict(preserved["retrieval_quality"])
                        if isinstance(rq.get("source_inventory"), list) and len(rq["source_inventory"]) > _MAX_SOURCE_INVENTORY_ITEMS:
                            rq["source_inventory"] = rq["source_inventory"][:_MAX_SOURCE_INVENTORY_ITEMS]
                        preserved["retrieval_quality"] = rq
                    if len(json.dumps(preserved, ensure_ascii=False)) <= _COMPACT_OBSERVATION_MAX_BYTES:
                        data = preserved
                    else:
                        data = {"preview": encoded[:_COMPACT_OBSERVATION_MAX_BYTES], "truncated": True}
            else:
                data = {"preview": encoded[:_COMPACT_OBSERVATION_MAX_BYTES], "truncated": True}
        bounded.append({**observation, "data": data})
    return bounded


_EXPLICIT_SEND_SECRET_CUES = (
    " gui ma otp ", " gui ma pin ", " gui otp ", " gui pin ",
    " gui cvv ", " gui cvc ", " gui mat khau ", " gui so the ",
    " gui so tai khoan ", " gui so cccd ", " gui cccd ",
)
_SOLICITATION_VERBS = (
    " nhap ", " cung cap ", " cho biet ", " chia se ",
    " dien ma ", " dien so ", " dien thong tin ", " vui long dien ",
    " doc ma ", " doc so ", " doc thong tin ",
    " xac minh so ", " doi chieu so ", " xac nhan ma ",
)
_INCIDENT_BEFORE_FIELD_CUES = (
    " loi ", " khong nhan duoc ", " su co ", " mat ", " quen ", " bi khoa ",
)
_POSSESSIVE_SOLICITATION_CUES = (
    " bao nhieu ", " la gi ", " cua ban ", " cua quy khach ", " de tiep tuc ",
)
_GUI_SAFE_RECIPIENT_CUES = (
    " bo phan ", " phong ", " yeu cau ", " phieu ", " khieu nai ", " ho tro ",
    " ky thuat ", " chuyen vien ", " trung tam ", " ngan hang ", " toi ", " cho ", " den ",
    " xu ly ", " loi ", " khong nhan duoc ",
)
_STRICT_SECRET_FIELDS = {"otp", "pin", "cvv", "cvc", "mat khau", "mật khẩu", "password"}
_TOPIC_CONTEXT_CUES = (
    " tinh huong ", " van de ", " dich vu ", " loi ", " chu de ", " nhom ",
    " quy trinh ", " chinh sach ", " huong dan ", " mo khoa ", " quen ",
    " khong nhan duoc ", " tao phieu ", " lap phieu ", " phieu ho tro ",
    " bo phan ", " chuyen vien ", " khieu nai ", " tra soat ", " bi khoa ",
    " su co ", " ho tro ",
)


def _requests_restricted_field(text: str) -> bool:
    """Detect whether text solicits sensitive card, OTP, PIN, or identity fields."""
    normalized = _alnum_or_space(text.casefold().replace(".", ""))
    folded = " " + search_key(text) + " "
    has_field = any(f" {field} " in normalized or f" {search_key(field)} " in folded for field in RESTRICTED_CARD_FIELDS)
    if not has_field:
        return False
    if any(cue in folded for cue in _EXPLICIT_SEND_SECRET_CUES):
        return True
    for verb in _SOLICITATION_VERBS:
        start = 0
        while True:
            pos = folded.find(verb, start)
            if pos < 0:
                break
            after_words = folded[pos + len(verb):].split()[:8]
            win_text = " " + " ".join(after_words) + " "
            for field in RESTRICTED_CARD_FIELDS:
                field_token = f" {search_key(field)} "
                field_pos = win_text.find(field_token)
                if field_pos >= 0:
                    prefix = win_text[:field_pos + 1]
                    is_incident_desc = any(cue in prefix for cue in _INCIDENT_BEFORE_FIELD_CUES)
                    has_possessive = " cua ban " in win_text or " cua quy khach " in win_text
                    if has_possessive or not is_incident_desc:
                        return True
            start = pos + len(verb)
    words = folded.split()
    for idx, tok in enumerate(words):
        if tok == "gui":
            win_text = " " + " ".join(words[idx + 1:idx + 6]) + " "
            if any(neg in win_text for neg in _GUI_SAFE_RECIPIENT_CUES):
                continue
            if any(f" {search_key(field)} " in win_text for field in RESTRICTED_CARD_FIELDS):
                return True
    if any(cue in folded for cue in (" bao nhieu ", " la gi ")):
        return True
    has_topic_context = any(cue in folded for cue in _TOPIC_CONTEXT_CUES)
    if any(cue in folded for cue in _POSSESSIVE_SOLICITATION_CUES) and not has_topic_context:
        return True
    has_secret = any(f" {field} " in normalized or f" {search_key(field)} " in folded for field in _STRICT_SECRET_FIELDS)
    if has_secret and not has_topic_context:
        return True
    return False


def _requested_summary_limits(state: dict) -> tuple[int, int] | None:
    """Parse explicit summary word and point limits requested by the user."""
    replies = (reply["response"] for reply in state["human_replies"])
    request = " " + search_key(" ".join((state["user_query"], *replies))) + " "
    full_detail = (
        " khong tom tat ", " khong can tom tat ", " dung tom tat ",
        " day du ", " toan bo ", " tat ca ", " full ", " do not summarize ",
    )
    if any(phrase in request for phrase in full_detail):
        return None
    summary_cues = (" tom tat ", " tom gon ", " summarize ", " summarise ", " suc tich ")
    limit_cues = (" toi da ", " khong qua ", " duoi ", " max ", " under ", " trong ")
    word_units = {"tu", "chu", "words"}
    point_units = {"y", "buoc", "dong", "points", "steps", "lines"}
    explicit_words = None
    explicit_points = None
    words = request.split()
    for count, unit in zip(words, words[1:]):
        if not count.isdecimal():
            continue
        val = int(count)
        if unit in word_units and 20 <= val <= 600:
            explicit_words = val
        elif unit in point_units and 1 <= val <= 20:
            explicit_points = val
    has_summary_cue = any(phrase in request for phrase in summary_cues)
    has_word_limit = explicit_words is not None and any(cue in request for cue in limit_cues)
    if not has_summary_cue and not has_word_limit:
        return None
    max_words = SUMMARY_MAX_WORDS
    if explicit_words is not None:
        max_words = explicit_words
    max_points = SUMMARY_MAX_POINTS
    if explicit_points is not None:
        max_points = explicit_points
    return max_words, max_points


def _brief_summary_counts(draft: str) -> tuple[int, int]:
    """Count prose words (excluding citation tags/bullets) and list items in draft."""
    cleaned = _normalize_citation_markers(draft).replace("][", "] [")
    # Count prose words without penalizing [Source N] tags or standalone list symbols.
    words = 0
    for tok in cleaned.split():
        bare = tok.strip(".,;:!?\"'()").lower()
        if not bare or bare in ("-", "*", "+"):
            continue
        if bare in ("[source", "[nguồn") or (bare.endswith("]") and bare[:-1].isdigit()):
            continue
        words += 1
    line_starts = (line.lstrip().split(" ", 1)[0] for line in draft.splitlines())
    list_items = sum(
        start in ("-", "*", "+") or (start[-1:] in (".", ")") and start[:-1].isdigit())
        for start in line_starts
    )
    return words, list_items


class BankingDeepAgent(BankingReActNodes):
    """Coordinator agent supporting planning, delegation, memory, and answer review."""
    def __init__(self, pipeline, config=None):
        """Configure direct-read flag and structured model wrapper over base ReAct nodes."""
        super().__init__(pipeline, config)
        # Keep all chat/coordinator/reviewer steps on the single configured best LLM.
        review_client = None
        if config is not None and hasattr(config, "DIRECT_READ_ENABLED"):
            self.direct_read_enabled = bool(getattr(config, "DIRECT_READ_ENABLED"))
        else:
            self.direct_read_enabled = bool(_AGT_CFG.get("direct_read_enabled", True))
        model_name = str(getattr(config, "AGENT_LLM_MODEL", "") or "").strip()
        if not model_name and self.client.candidates:
            model_name = self.client.candidates[0].model
        self.model = StructuredModel(self.client, model_name, review_client=review_client)

    def input_guardrail(self, state: dict) -> dict:
        """Extend base input screening with planning, memory, and interaction turn state."""
        guarded = super().input_guardrail(state)
        guarded.update(plan=[], plan_revision=0, delegations=[], reviews=[], review_feedback_history=[],
                       compactions_this_turn=0, active_skills={})
        guarded.update(interaction=None, human_replies=[], accepted_interaction_id=None,
                       approved_scope=None, confirmation_required=False, follow_up_questions=[])
        guarded["session_memory"] = memory_view(guarded)
        guarded["memory_at_start"] = guarded["session_memory"]
        guarded["history_at_start"] = guarded.get("chat_history", [])
        guarded["prior_unresolved_interactions"] = int(guarded.get("prior_unresolved_interactions") or 0)
        return guarded

    def prepare_context(self, state: dict) -> dict:
        """Extract query hints, resolve policy dates, and auto-compact long history."""
        parsed = parse_banking_query(state["user_query"][:_QUERY_HINTS_MAX_QUERY_CHARS])
        hints = {
            "normalized": parsed.normalized_query[:_QUERY_HINTS_MAX_TEXT_CHARS],
            "accent_folded": search_key(parsed.raw_query)[:_QUERY_HINTS_MAX_TEXT_CHARS],
            "keywords": parsed.keywords[:_QUERY_HINTS_MAX_KEYWORDS],
            "abbreviations": parsed.detected_acronyms[:_QUERY_HINTS_MAX_ACRONYMS],
            "intent": parsed.intent,
            "sub_intent": parsed.sub_intent,
            "domain": parsed.domain,
        }
        if parsed.legal_references:
            hints["legal_references"] = parsed.legal_references[:_QUERY_HINTS_MAX_ACRONYMS]
        if parsed.financial_amounts:
            amounts = [
                item["formatted"] for item in parsed.financial_amounts[:_QUERY_HINTS_MAX_ACRONYMS]
                if isinstance(item, dict) and item.get("formatted")
            ]
            if amounts:
                hints["financial_amounts"] = amounts
        user_only_q, _ = _split_user_and_attachment(str(state["user_query"]))
        try:
            resolved_date, _ = policy_query_date(user_only_q)
        except ValueError:
            resolved_date = None
        if resolved_date is None and state.get("human_replies"):
            reply_text = " ".join(
                str(item.get("response") or "") for item in state["human_replies"]
                if isinstance(item, dict)
            ).strip()
            if reply_text:
                try:
                    resolved_date, _ = policy_query_date(reply_text)
                except ValueError:
                    resolved_date = None
        if resolved_date is not None:
            hints["as_of"] = resolved_date.isoformat()
        state = {**state, "query_hints": hints, "last_action": None}
        if not should_compact(state.get("chat_history", [])):
            return state
        result, compacted = compact_memory(state, self.model, self.guard_artifact)
        if compacted:
            result["compactions_this_turn"] += 1
            result["execution_steps"] = state["execution_steps"] + ["memory_compact: automatic"]
            result["last_action"] = {"kind": "memory", "name": "compact", "status": "SUCCESS"}
        return result

    def _decide_input(self, state: dict) -> dict:
        """Assemble coordinator prompt state with prioritized evidence ordering."""
        turn = state["react_turn"]
        evidence = _evidence_view(turn["evidence"])
        # Keep official legal web sources and explicitly cited corpus codes ahead of
        # round-robin interleaved RAG batches so later searches never evict earlier hits.
        legal_web_labels = []
        other_lists = []
        for observation in reversed(turn["observations"]):
            if not observation.get("retrieval"):
                continue
            doc_labels = []
            for document in observation.get("data", {}).get("documents", []):
                label = document.get("label")
                if label and label not in doc_labels:
                    doc_labels.append(label)
            if not doc_labels:
                continue
            if observation.get("name") == LEGAL_WEB_SEARCH_TOOL:
                legal_web_labels.append(doc_labels)
            else:
                other_lists.append(doc_labels)

        ordered_labels = []
        seen_labels = set()
        for doc_labels in reversed(legal_web_labels):
            for label in doc_labels:
                if label not in seen_labels:
                    ordered_labels.append(label)
                    seen_labels.add(label)

        user_only_q, _ = _split_user_and_attachment(str(state.get("user_query") or ""))
        explicit_codes = _extract_explicit_doc_codes(search_key(user_only_q))
        for code in explicit_codes:
            matched_for_code = 0
            for item in evidence:
                lbl = item.get("label")
                if not lbl or lbl in seen_labels:
                    continue
                stem_key = search_key(_source_stem(str(item.get("source") or "")))
                if stem_key.startswith(code + " ") or stem_key == code:
                    ordered_labels.append(lbl)
                    seen_labels.add(lbl)
                    matched_for_code += 1
                    if matched_for_code >= 2:
                        break

        if other_lists:
            max_len = max(len(lst) for lst in other_lists)
            for round_idx in range(max_len):
                for lst in other_lists:
                    if round_idx < len(lst):
                        lbl = lst[round_idx]
                        if lbl not in seen_labels:
                            ordered_labels.append(lbl)
                            seen_labels.add(lbl)

        positions = {label: index for index, label in enumerate(ordered_labels)}
        evidence.sort(key=lambda item: positions.get(item["label"], len(positions)))
        return {
            "request": state["user_query"],
            "query_hints": state.get("query_hints", {}),
            "active_skills": state.get("active_skills", {}),
            "history": state.get("chat_history", []),
            "memory": memory_view(state),
            "plan": state["plan"],
            "observations": _compact_observations(turn["observations"]),
            "available_evidence": evidence,
            "remaining_actions": max(0, MAX_ACTIONS - len(turn["observations"])),
            "remaining_delegations": max(0, MAX_DELEGATIONS - len(state["delegations"])),
            "remaining_interactions": max(
                0,
                MAX_INTERACTIONS - len(state["human_replies"]) - int(state.get("prior_unresolved_interactions") or 0),
            ),
            "human_replies": state["human_replies"],
            "approved_scope": state["approved_scope"],
            "confirmation_required": state["confirmation_required"],
            "brief_summary_requested": _requested_summary_limits(state) is not None,
        }

    def decide(self, state: dict) -> dict:
        """Select the next guarded action, interaction, visual tool call, or final answer."""
        data = self._decide_input(state)
        data["remaining_legal_searches"] = legal_searches_remaining(state.get("tool_outputs", []))
        allowed = ["final"]
        system = BASE_PROMPT
        prepared = state.get("prepared_visualization")
        if data["remaining_interactions"] and not prepared:
            allowed += ["clarify", "confirm"]
        if data["remaining_actions"] and not prepared:
            allowed += ["plan", "remember", "forget"]
            if not state["confirmation_required"]:
                allowed.append("tool")
                if state["capabilities"]["skill"]:
                    allowed += ["skill", "inspect_skill"]
                if data["remaining_delegations"]:
                    allowed.append("delegate")
            if state["compactions_this_turn"] < MAX_COMPACT_PER_TURN and len(data["history"]) > RECENT_MESSAGES:
                allowed.append("compact")
            catalog = self.catalog_view(state["capabilities"])
            if not data["remaining_legal_searches"]:
                catalog["tool"].pop(LEGAL_WEB_SEARCH_TOOL, None)
            system += "\n" + COORDINATOR_PROMPT + _DEEP_MESSAGES.get("catalog_header", "\n") + json.dumps(catalog, ensure_ascii=False)
            system += _DEEP_MESSAGES.get("subagents_header", "\n") + json.dumps(
                {name: role["description"] for name, role in WORKERS.items()}, ensure_ascii=False
            )
            if "search_banking_knowledge" in catalog["tool"]:
                system += "\n" + settings.prompt("agent.directives.search_guidance")
            if _COORDINATOR_SKILL_HINT:
                system += "\n" + _COORDINATOR_SKILL_HINT
            if PRESENT_VISUALIZATION_TOOL in catalog["tool"] and "tool" in allowed:
                system += "\n" + settings.prompt("agent.directives.visualization_guidance")
        persona = PERSONA_PROFILES.get(state.get("persona"), PERSONA_PROFILES.get(_DEFAULT_PERSONA, {}))
        tone = TONE_PROFILES.get(state.get("tone"), TONE_PROFILES.get(_DEFAULT_TONE, ""))
        format_style = FORMAT_PROFILES.get(state.get("format_type"), FORMAT_PROFILES.get(_DEFAULT_FORMAT_TYPE, ""))
        persona_role_text = persona.get("role_definition")
        if not persona_role_text:
            persona_role_text = persona.get("description", "")
        custom_persona_text = str(state.get("custom_persona") or "").strip()
        if state.get("persona") == "custom" and custom_persona_text:
            persona_role_text = persona_role_text + "\nCustom role instruction from customer: " + custom_persona_text
        system += _DEEP_MESSAGES.get("style_header", "\n") + "\n".join(
            [persona_role_text, tone, format_style]
        )
        system += _DEEP_MESSAGES.get("allowed_kinds_header", "\n") + ", ".join(allowed)
        if state.get("persona") == "quick":
            system += "\n" + settings.prompt("agent.directives.strict_quick_limit")
        if _split_user_and_attachment(str(state.get("user_query") or ""))[1]:
            system += "\n" + settings.prompt("agent.directives.attachment_image_handling")
        if state.get("persona") == "custom":
            data["style_preference"] = custom_persona_text
        if state.get("audit_feedback"):
            data["review_feedback"] = state["audit_feedback"]
            data["previous_draft"] = state.get("draft_answer", "")
            data["revision_attempt"] = int(state.get("hallucination_retries") or 0)
            fb_history = list(state.get("review_feedback_history") or [])
            if len(fb_history) > 1:
                data["previous_review_feedback"] = fb_history[:-1][-3:]
            if _REVISION_INSTRUCTION:
                system += "\n" + _REVISION_INSTRUCTION
            system += "\n" + settings.prompt("agent.directives.revision_discipline")

        recent = state.get("recent_visualizations", [])
        active_skills = state.get("active_skills", {})
        if VISUALIZATION_SKILL in active_skills and "tool" in allowed:
            system += "\n" + settings.prompt("agent.directives.viz_skill_active")
        if SIMULATOR_SKILL in active_skills and "tool" in allowed:
            system += "\n" + settings.prompt("agent.directives.sim_skill_active")
        if prepared:
            data["active_skills"] = {key: value for key, value in active_skills.items()
                                     if key not in (SIMULATOR_SKILL, VISUALIZATION_SKILL)}
            prepared_vis = prepared.get("visualization") or {}
            extra_vis_hint = ""
            if prepared_vis.get("engine") == "mermaid":
                extra_vis_hint = settings.prompt("agent.directives.viz_ready_mermaid_hint")
            elif prepared_vis.get("engine") == "simulator":
                extra_vis_hint = settings.prompt("agent.directives.viz_ready_simulator_hint")
            if type(prepared_vis.get("revision")) is int and prepared_vis["revision"] > 1:
                vis_id = str(prepared_vis.get("id") or "")
                vis_kind = str(prepared_vis.get("kind") or "")
                vis_eng = str(prepared_vis.get("engine") or "")
                extra_vis_hint += settings.prompt(
                    "agent.directives.viz_ready_update_hint_template",
                    vis_id=vis_id,
                    vis_eng=vis_eng,
                    vis_kind=vis_kind,
                )
            if state["react_turn"].get("evidence"):
                extra_vis_hint += settings.prompt("agent.directives.viz_ready_evidence_hint")
            system += settings.prompt("agent.directives.viz_ready_base") + extra_vis_hint
        if recent:
            available_skills = state["capabilities"]["skill"]
            artifacts = []
            for item in recent_visualizations(recent):
                if item["engine"] == "simulator":
                    skill = SIMULATOR_SKILL
                else:
                    skill = VISUALIZATION_SKILL
                if skill in active_skills:
                    artifacts.append(item)
                elif skill in available_skills:
                    artifacts.append({**{key: item[key] for key in ("id", "engine", "kind", "title")}, "skill": skill})
            if artifacts:
                data["recent_visualizations"] = artifacts
                if not prepared:
                    system += settings.prompt("agent.directives.viz_recent_inspect_hint")

        deep_reason = None
        turn = state["react_turn"]
        search_obs = []
        for item in turn.get("observations", []):
            if item.get("knowledge_search") or (item.get("kind"), item.get("name")) == ("tool", "search_banking_knowledge"):
                search_obs.append(item)
        num_searches = len(search_obs)
        zero_evidence_streak = 0
        for obs in reversed(search_obs):
            obs_data = obs.get("data")
            if isinstance(obs_data, dict):
                if obs_data.get("new_evidence", 0) == 0:
                    zero_evidence_streak += 1
                else:
                    break
            else:
                break

        search_limit_reached = num_searches >= _SEARCH_BUDGET_LIMIT or zero_evidence_streak >= _ZERO_EVIDENCE_STREAK_LIMIT
        if search_limit_reached:
            system += "\n" + settings.prompt("agent.directives.search_budget_exhausted")
        system += "\n\n" + ANSWER_SCOPE + "\n\n" + COORDINATION_POLICY
        mem_forgotten = [
            str(obs.get("key") or "").strip()
            for obs in turn.get("observations", [])
            if obs.get("kind") == "memory" and obs.get("name") == "forget" and obs.get("status") == "SUCCESS"
        ]
        if mem_forgotten:
            deleted_label = ", ".join(k for k in mem_forgotten if k)
            system += settings.prompt("agent.directives.memory_deleted_template", deleted_label=deleted_label)
        user_folded = " " + search_key(state["user_query"]) + " "
        if "remember" in allowed and (
            " ghi nho " in user_folded or " nho giup " in user_folded or " luu ghi nho " in user_folded
        ):
            mem_saved_now = any(
                obs.get("kind") == "memory" and obs.get("name") == "remember" and obs.get("status") == "SUCCESS"
                for obs in turn.get("observations", [])
            )
            if not mem_saved_now:
                system += "\n" + settings.prompt("agent.directives.remember_note_hint")
        if state.get("human_replies") and not turn["evidence"] and "tool" in allowed:
            has_non_clarify_tool = any(
                obs.get("kind") in ("tool", "skill", "delegate") and obs.get("status") == "SUCCESS"
                for obs in turn.get("observations", [])
            )
            if not has_non_clarify_tool:
                system += "\n" + settings.prompt("agent.directives.clarify_reply_hint")
        summary_limits = _requested_summary_limits(state)
        if summary_limits is not None:
            lim_words, lim_points = summary_limits
            system += settings.prompt("agent.directives.brief_summary_template", lim_words=lim_words, lim_points=lim_points)
            if state.get("audit_feedback"):
                retry_target = max(_RETRY_SUMMARY_FLOOR, lim_words - _RETRY_SUMMARY_MARGIN)
                system += settings.prompt(
                    "agent.directives.strict_word_limit_retry_template",
                    retry_target=retry_target,
                    lim_points=lim_points,
                )

        decision = None
        direct_source = None
        if (
            self.direct_read_enabled
            and not data.get("history")
            and not state.get("audit_feedback")
            and not data.get("human_replies")
            and not data.get("confirmation_required")
            and not data.get("approved_scope")
            and not data.get("plan")
            and not prepared
            and "tool" in allowed
            and "final" in allowed
            and "search_banking_knowledge" in state.get("capabilities", {}).get("tool", {})
        ):
            direct_source = self._direct_read_source(state["user_query"], recent)
        if direct_source:
            observations = turn.get("observations", [])
            if not observations:
                with trace_span("direct_read", run_type="chain", phase="search", source=direct_source):
                    decision = {
                        "kind": "tool",
                        "name": "search_banking_knowledge",
                        "arguments": {
                            "query": state["user_query"],
                            "source": direct_source,
                            "expand_graph": False,
                            "top_k": 5,
                        },
                    }
            elif (
                len(observations) == 1
                and observations[0].get("kind") == "tool"
                and observations[0].get("name") == "search_banking_knowledge"
                and observations[0].get("status") == "SUCCESS"
                and turn.get("evidence")
            ):
                try:
                    with trace_span("direct_read", run_type="chain", phase="compose", source=direct_source):
                        proposed = self.model.decide(
                            system + "\n" + settings.prompt("agent.directives.direct_read_compose_directive"),
                            data,
                            ["final"],
                            max_tokens=_DECIDE_MAX_TOKENS,
                        )
                    if proposed.get("kind") == "final" and not proposed.get("insufficient_evidence"):
                        decision = proposed
                except ModelFallbackError:
                    decision = None

        if decision is None:
            try:
                decision = self.model.decide(system, data, allowed, max_tokens=_DECIDE_MAX_TOKENS, deep_reason=deep_reason)
            except ModelFallbackError as error:
                category = getattr(error, "category", "model_unavailable")
                if isinstance(getattr(error, "last_error", None), (ValueError, TypeError)):
                    category = "model_contract"
                elif is_temporary_error(error):
                    category = "provider_temporary"
                decision = self.recover_decision(data, state["confirmation_required"])
                if decision is None:
                    return {
                        **state, "audit_status": "ERROR", "final_answer": fallback_answer_for_query(state.get("user_query", "")),
                        "error_category": category,
                        "execution_steps": state["execution_steps"] + ["deep_decide: model_error"]
                    }
                state = {**state, "execution_steps": state["execution_steps"] + ["deep_decide: recovered_contract"]}
        target_name = decision.get("name", "").strip()
        skill_target = None
        if decision["kind"] == "skill":
            skill_target = resolve_skill(catalog["skill"], target_name)
        if search_limit_reached and (
            (decision["kind"] == "tool" and target_name == "search_banking_knowledge")
            or (skill_target and skill_target["execution"]["type"] == "rag_pipeline")
        ):
            decision = self.recover_decision(data, state["confirmation_required"], can_clarify="clarify" in allowed)
            if decision is None:
                return {**state, "audit_status": "ERROR", "final_answer": fallback_answer_for_query(state.get("user_query", ""))}
        prefers_sim = self._prefers_simulator(state["user_query"], recent)
        if (decision["kind"] == "final"
                and "tool" in allowed
                and not state.get("presentation_arguments_requested")
                and int(state.get("visual_revisions") or 0) < 2
                and self._explicit_chart_request(state["user_query"], recent)):
            definition = state["capabilities"]["tool"].get(PRESENT_VISUALIZATION_TOOL)
            if definition:
                state = {**state, "presentation_arguments_requested": True}
                if prefers_sim:
                    selected_skill_id = SIMULATOR_SKILL
                else:
                    selected_skill_id = VISUALIZATION_SKILL
                skill_entry = active_skills.get(selected_skill_id)
                if not isinstance(skill_entry, dict) or not skill_entry.get("instructions"):
                    skill_spec = state["capabilities"]["skill"].get(selected_skill_id)
                    if skill_spec and hasattr(self.skills, "instructions"):
                        try:
                            skill_entry = self.skills.instructions(skill_spec)
                        except (OSError, ValueError):
                            skill_entry = {}
                    else:
                        skill_entry = {}
                target_skills = {selected_skill_id: skill_entry}
                arguments = self._prepare_valid_presentation(definition, target_skills, data, recent)
                if self._valid_presentation_arguments(arguments, recent):
                    decision = {"kind": "tool", "name": PRESENT_VISUALIZATION_TOOL, "arguments": arguments}
        if decision["kind"] == "tool" and "tool" in allowed:
            registered = state["capabilities"]["tool"]
            arguments = decision["arguments"]
            artifact = arguments.get("artifact")
            name = decision["name"].strip().lstrip(":").strip()
            if not state.get("worker") and name in ("create_support_ticket", "transfer_to_agent") and "confirm" in allowed:
                approved_confirm = any(
                    item.get("kind") == "confirm" and "approve" in item.get("selected_ids", [])
                    for item in state.get("human_replies", [])
                )
                if not approved_confirm:
                    if name == "transfer_to_agent":
                        proposal = _DEEP_MESSAGES["confirm_transfer_proposal"]
                    else:
                        issue_desc = str(arguments.get("description") or arguments.get("issue_type") or "urgent support").strip()
                        proposal = _DEEP_MESSAGES["confirm_ticket_proposal_template"].format(issue_desc=issue_desc[:140])
                    decision = {"kind": "confirm", "proposal": proposal}
            if decision["kind"] == "tool":
                if name == "export_visualization_json" and set(arguments) <= {"filename", "artifact"}:
                    name = PRESENT_VISUALIZATION_TOOL
                    if artifact is not None:
                        arguments = {"artifact": artifact}
                    else:
                        arguments = {}
                if (name not in registered and set(arguments) == {"artifact"}
                        and isinstance(artifact, dict) and PRESENT_VISUALIZATION_TOOL in registered):
                    engine = artifact.get("engine")
                    if ((engine == "simulator" and SIMULATOR_SKILL in active_skills)
                            or (engine in ("echarts", "mermaid") and VISUALIZATION_SKILL in active_skills)):
                        name = PRESENT_VISUALIZATION_TOOL
                if name == PRESENT_VISUALIZATION_TOOL and name in registered:
                    if int(state.get("visual_revisions") or 0) >= 2:
                        valid = False
                        state = {**state, "presentation_arguments_requested": True}
                    else:
                        if not arguments and not state.get("presentation_arguments_requested"):
                            valid = False
                        else:
                            arguments = _sanitize_presentation_arguments(arguments)
                            valid = self._valid_presentation_arguments(arguments, recent)
                        if not valid and not state.get("presentation_arguments_requested"):
                            state = {**state, "presentation_arguments_requested": True}
                            arguments = self._prepare_valid_presentation(registered[name], active_skills, data, recent)
                            valid = self._valid_presentation_arguments(arguments, recent)
                    if valid:
                        decision = {**decision, "name": name, "arguments": arguments}
                    else:
                        try:
                            decision = self.model.decide(
                                system + "\n" + settings.prompt("agent.directives.visualization_unavailable_directive"),
                                data, ["final"], max_tokens=_RECOVER_MAX_TOKENS,
                            )
                        except ModelFallbackError:
                            decision = {"kind": "final", "answer": fallback_answer_for_query(state.get("user_query", "")), "insufficient_evidence": True}
        if state["confirmation_required"] and decision["kind"] == "final":
            return {
                **state,
                "audit_status": "NEEDS_INPUT",
                "final_answer": _DEEP_MESSAGES.get("confirmation_required_answer", ""),
            }
        if decision["kind"] in ("clarify", "confirm"):
            try:
                decision = self.guard_payload(decision)
            except ValueError:
                return self._unsafe_interaction(state)
            texts = [decision.get("question", decision.get("proposal", "")), *decision.get("options", [])]
            if any(not text or "REDACTED]" in text.upper() or _requests_restricted_field(text) for text in texts):
                return self._unsafe_interaction(state)
        return {
            **state, "react_turn": {**state["react_turn"], "decision": decision},
            "execution_steps": state["execution_steps"] + ["deep_decide: " + decision["kind"]]
        }

    @staticmethod
    def _direct_read_source(query, recent):
        """Return explicit doc code when a fresh query can run single-source fast lookup."""
        if not isinstance(query, str) or _split_user_and_attachment(query)[1]:
            return None
        if query.count("?") > 1:
            return None
        if BankingDeepAgent._explicit_chart_request(query, recent):
            return None
        key = search_key(query)
        words = key.split()
        if not (5 <= len(words) <= 40):
            return None
        padded = " " + key + " "
        exclude_cues = (
            " so sanh ", " doi chieu ", " khac nhau ", " tinh toan ", " tinh giup ",
            " tao phieu ", " gui ho ", " thuc hien giao dich ", " ghi nho ", " nho giup ",
            " xoa ghi nho ", " quen ", " tu van ", " bieu do ", " mo phong ", " simulator ",
            " so do ", " va tai lieu ", " cung luc ", " chuyen tiep ", " cho toi hai ",
        )
        for cue in exclude_cues:
            if cue in padded:
                return None
        codes = _extract_explicit_doc_codes(key)
        if len(codes) == 1:
            return codes[0]
        return None

    @staticmethod
    def _prefers_simulator(query, recent):
        """Return True if query or recent visual favors an interactive simulator."""
        text = " " + search_key(query) + " "
        sim_tokens = (
            " mo phong ", " bo mo phong ", " trinh mo phong ", " interactive simulator ",
            " simulator ", " thanh truot ", " slider ", " cong cu mo phong ",
        )
        if any(token in text for token in sim_tokens):
            return True
        if recent and (recent[0].get("visualization") or {}).get("engine") == "simulator":
            return True
        return False

    @staticmethod
    def _explicit_chart_request(query, recent):
        """Return True when query explicitly requests creating or updating a visual."""
        text = " " + search_key(query) + " "
        visual_tokens = (
            " so do ", " bieu do ", " chart ", " diagram ", " flowchart ", " mindmap ",
            " ve bieu do ", " tao bieu do ", " ve so do ", " tao so do ", " show so do ",
            " cho xem so do ", " xem so do ", " hien thi so do ", " do thi ",
            " mo phong ", " bo mo phong ", " trinh mo phong ", " interactive simulator ",
            " simulator ", " thanh truot ", " slider ", " cong cu mo phong ",
        )
        for token in visual_tokens:
            if token in text:
                return True
        if recent:
            update_tokens = (
                " doi sang ", " chuyen sang ", " change it to ", " switch to ",
                " cap nhat ", " update ", " chinh sua ", " sua lai ",
                " thay doi ", " dieu chinh ", " bo sung ", " doi mau ", " them nhom ",
            )
            for switch_token in update_tokens:
                if switch_token in text:
                    return True
        return False

    @staticmethod
    def _presentation_validation_error(arguments, recent) -> str:
        """Validate presentation tool arguments and session update_of ID, returning error."""
        artifact = arguments.get("artifact")
        if set(arguments) != {"artifact"} or not isinstance(artifact, dict):
            return "Arguments must be a JSON object with a single key 'artifact' containing an object."
        update_of = artifact.get("update_of")
        if update_of and not any(item["visualization"]["id"] == update_of for item in recent):
            return "update_of must match an exact visualization id from recent_visualizations."
        try:
            present_visualization(artifact)
        except (ValueError, TypeError, RecursionError) as exc:
            return str(exc)
        return ""

    @staticmethod
    def _valid_presentation_arguments(arguments, recent):
        """Return True when presentation arguments pass validation without error."""
        return not BankingDeepAgent._presentation_validation_error(arguments, recent)

    def _prepare_valid_presentation(self, definition, target_skills, data, recent) -> dict:
        """Design, sanitize, and retry presentation tool arguments once if invalid."""
        arguments = _sanitize_presentation_arguments(
            self._design_presentation_arguments(definition, target_skills, data, recent)
        )
        pres_err = self._presentation_validation_error(arguments, recent)
        if pres_err:
            arguments = _sanitize_presentation_arguments(
                self._design_presentation_arguments(definition, target_skills, data, recent, validation_error=pres_err)
            )
        return arguments

    def _design_presentation_arguments(self, definition, active_skills, data, recent, validation_error: str = ""):
        """Request schema-constrained visualization or simulator arguments from the model."""
        available = {SIMULATOR_SKILL: SIMULATOR_SCHEMA, VISUALIZATION_SKILL: VISUALIZATION_SCHEMA}
        selected = [skill for skill in available if skill in active_skills] or list(available)
        schemas = [available[skill] for skill in selected]
        base = definition["inputSchema"]
        definitions = {key: value for artifact in schemas for key, value in artifact["$defs"].items()}
        for name in ("ChartSelection", "DiagramSelection", "SimulatorSelection"):
            if name in definitions:
                full = definitions[name]
                definitions[name] = {
                    **full, "required": [*full["required"], "layout"],
                    "properties": {**full["properties"], "layout": {"$ref": "#/$defs/LayoutBlock"}},
                }
        artifact_branches = []
        for artifact in schemas:
            branch = {key: value for key, value in artifact.items() if key != "$defs"}
            if not recent and "anyOf" in branch:
                filtered = [item for item in branch["anyOf"] if "Update" not in str(item.get("$ref", ""))]
                if len(filtered) == 1:
                    branch = filtered[0]
            artifact_branches.append(branch)
        if len(artifact_branches) == 1:
            artifact_schema = artifact_branches[0]
        else:
            artifact_schema = {"anyOf": artifact_branches}
        schema = {
            **base,
            "$defs": definitions,
            "properties": {
                **base["properties"],
                "artifact": artifact_schema,
            },
        }
        system = settings.prompt("agent.directives.visualization_design_system")
        if validation_error:
            system += settings.prompt(
                "agent.directives.visualization_repair_template",
                validation_error=validation_error[:_VALIDATION_ERROR_CHARS],
            )
        system += (
            "\n".join(active_skills.get(skill, {}).get("instructions", "") for skill in selected)
            + "\nJSON Schema: " + json.dumps(schema, ensure_ascii=False)
            + settings.prompt("agent.directives.visualization_return_footer")
        )
        context = {key: data[key] for key in ("request", "observations", "available_evidence", "human_replies", "review_feedback") if key in data}
        if recent:
            context["recent_visualizations"] = recent_visualizations(recent)
        try:
            return self.model.request(
                system, context, [schema], max_tokens=_REVIEW_MAX_TOKENS,
                concise=True, normalize=_sanitize_presentation_arguments,
            )
        except ModelFallbackError:
            return {}

    def recover_decision(self, data: dict, confirmation_required: bool, *, can_clarify=False) -> dict | None:
        """Attempt a fallback final or clarify decision when normal planning fails."""
        if confirmation_required:
            return None
        has_success = False
        for item in data.get("observations", []):
            if item.get("kind") in ("tool", "skill", "delegate"):
                if item.get("status") == "SUCCESS":
                    if "data" in item:
                        has_success = True
                        break
        if not has_success and not can_clarify and not data.get("human_replies"):
            return None
        instruction = "\n\n".join((BASE_PROMPT, _RECOVER_PROMPT, ANSWER_SCOPE))
        if data["brief_summary_requested"]:
            instruction += "\n" + SUMMARY_INSTRUCTION
        allowed = ["final"]
        if can_clarify:
            allowed.append("clarify")
            instruction += settings.prompt("agent.directives.recover_allow_clarify") + COORDINATION_POLICY
        try:
            return self.model.decide(instruction, data, allowed, max_tokens=_RECOVER_MAX_TOKENS)
        except ModelFallbackError:
            return None

    def _record(self, state: dict, observation: dict) -> dict:
        """Append an observation, update last_action, and log an execution step."""
        turn = state["react_turn"]
        note = {key: observation[key] for key in ("kind", "name", "status")}
        return {
            **state,
            "react_turn": {**turn, "observations": turn["observations"] + [observation]},
            "last_action": note,
            "execution_steps": state["execution_steps"] + [
                f"{note['kind']}: {note['name']} ({note['status']})"
            ],
        }

    def _available_skills(self, state: dict) -> dict:
        """Return the skill catalog visible to the coordinator or current worker role."""
        definitions = state["capabilities"]["skill"]
        if state.get("worker_role"):
            definitions = self._worker_snapshot(state["worker_role"], state["capabilities"])["skill"]
        return definitions

    def act(self, state: dict) -> dict:
        """Dispatch skills/tools with worker restrictions and visualization preparation."""
        decision = state["react_turn"]["decision"]
        if decision["kind"] == "skill":
            spec = resolve_skill(self._available_skills(state), decision["name"])
            if spec is None and state.get("worker_role"):
                return self._record(state, {"kind": "skill", "name": "restricted", "status": "ERROR",
                                            "error": _DEEP_MESSAGES.get("skill_restricted_worker", "")})
            if spec and "revision" in spec and (
                spec["skill_id"] not in state.get("active_skills", {})
                or spec["skill_id"] in (SIMULATOR_SKILL, VISUALIZATION_SKILL)
            ):
                return self.inspect_skill(state)
        if decision.get("kind") == "tool" and decision.get("name") == PRESENT_VISUALIZATION_TOOL and state.get("prepared_visualization"):
            return {**state, "last_action": None}
        result = super().act(state)
        if decision.get("kind") != "tool" or decision.get("name") != PRESENT_VISUALIZATION_TOOL:
            return result
        observation = result["react_turn"]["observations"][-1]
        if observation["status"] != "SUCCESS":
            observation["error"] = "Provide a valid artifact with an authored layout or a supported update for an exact session ID."
            return result
        prepared = prepare_presentation(observation["data"]["artifact"], state.get("recent_visualizations", []), self.guard_artifact)
        if prepared:
            return {**result, "prepared_visualization": prepared}
        observation.pop("data", None)
        observation.update(status="ERROR", error_code="invalid_visualization", error="Check the artifact and its session revision ID.")
        result["last_action"]["status"] = "ERROR"
        result["tool_outputs"][-1]["status"] = "ERROR"
        result["execution_steps"][-1] = f"react_action: tool {PRESENT_VISUALIZATION_TOOL} (ERROR)"
        return result

    def inspect_skill(self, state: dict) -> dict:
        """Load a skill's instructions or reference document into active_skills state."""
        decision = state["react_turn"]["decision"]
        spec = resolve_skill(self._available_skills(state), decision["name"])
        if spec is None:
            return self._record(state, {"kind": "inspect_skill", "name": "unknown", "status": "ERROR",
                                        "error": _DEEP_MESSAGES.get("skill_not_found", "")})
        name = spec["skill_id"]
        active = state.get("active_skills", {})
        reference = decision.get("reference")
        event = {"kind": "inspect_skill", "name": name, "status": "SUCCESS"}
        try:
            if reference is None:
                if name in active:
                    return self._record(state, {**event, "status": "ALREADY_ACTIVE"})
                loaded = self.skills.instructions(spec)
            else:
                event["reference"] = reference
                if name not in active:
                    raise ValueError("Activate the skill before reading its references")
                current = active[name]
                resources = current.get("loaded_references", {})
                if reference in resources:
                    return self._record(state, {**event, "status": "ALREADY_ACTIVE"})
                text = self.skills.reference(spec, reference, current["references"])
                loaded = {**current, "loaded_references": {**resources, reference: text}}
            updated = {**active, name: loaded}
            if len(json.dumps(updated, ensure_ascii=False).encode("utf-8")) > MAX_ACTIVE_SKILL_BYTES:
                raise ValueError("Active skill context budget exceeded")
        except (OSError, ValueError, RecursionError):
            return self._record(state, {**event, "status": "ERROR",
                                        "error": _DEEP_MESSAGES.get("skill_load_error", "")})
        return self._record({**state, "active_skills": updated}, event)

    def update_plan(self, state: dict) -> dict:
        """Validate and save a revised multi-step plan, tracking confirmation scope."""
        decision = state["react_turn"]["decision"]
        items = decision["items"]
        try:
            guarded = self.guard_payload(items)
            if len({item["id"] for item in guarded}) != len(guarded):
                raise ValueError("Repeated plan ids")
            if any(not item["task"] for item in guarded):
                raise ValueError("Empty plan task")
            if guarded == state["plan"]:
                return self._record(state, {
                    "kind": "plan", "name": "unchanged", "status": "ERROR",
                    "error": _DEEP_MESSAGES.get("plan_unchanged", "")
                })
        except ValueError:
            return self._record(state, {
                "kind": "plan", "name": "update", "status": "ERROR",
                "error": _DEEP_MESSAGES.get("plan_invalid", "")
            })
        requires_confirmation = state["confirmation_required"]
        if state["approved_scope"] is not None:
            requires_confirmation = self.plan_scope(guarded) != state["approved_scope"]["plan"]
        return self._record({**state, "plan": guarded, "plan_revision": state["plan_revision"] + 1,
                             "confirmation_required": requires_confirmation},
                            {"kind": "plan", "name": "update", "status": "SUCCESS"})

    @staticmethod
    def plan_scope(plan: list) -> list:
        """Return minimal plan ID and task pairs used for confirmation scope checks."""
        return [{"id": item["id"], "task": item["task"]} for item in plan]

    def prepare_interaction(self, state: dict, *, durable: bool) -> dict:
        """Validate and stage a clarify or confirm interaction card for durable pause."""
        decision = state["react_turn"]["decision"]
        mode = decision["kind"]
        field = "question"
        if mode == "confirm":
            field = "proposal"
        message = decision[field]
        labels = decision.get("options", [])
        normalized = [" ".join(label.casefold().split()) for label in labels]
        reserved_labels = set(_DEEP_MESSAGES.get("clarify_reserved_labels", ()))
        if len(set(normalized)) != len(labels) or reserved_labels.intersection(normalized):
            return self._interaction_stop(state, _DEEP_MESSAGES.get("interaction_invalid_options", ""))
        scope = []
        if mode == "confirm":
            scope = self.plan_scope(state["plan"])
        multi_select = False
        if mode == "clarify" and decision.get("multi_select") is True:
            multi_select = True
        signature = [mode, " ".join(message.casefold().split()), scope]
        used_interactions = len(state["human_replies"]) + int(state.get("prior_unresolved_interactions") or 0)
        if used_interactions >= MAX_INTERACTIONS or any(
            reply["signature"] == signature for reply in state["human_replies"]
        ):
            if mode == "clarify":
                message = _DEEP_MESSAGES["clarify_exhausted_template"].format(max_interactions=MAX_INTERACTIONS)
            return self._interaction_stop(state, _DEEP_MESSAGES.get("interaction_exhausted_prefix", "") + message)
        if mode == "confirm":
            options = [
                {"id": "approve", "label": _DEEP_MESSAGES.get("confirm_approve_label", "")},
                {"id": "reject", "label": _DEEP_MESSAGES.get("confirm_reject_label", "")},
            ]
        else:
            options = [{"id": f"option_{i}", "label": label} for i, label in enumerate(labels, 1)]
            options += [
                {"id": "other", "label": _DEEP_MESSAGES.get("clarify_other_label", "")},
                {"id": "cancel", "label": _DEEP_MESSAGES.get("clarify_cancel_label", "")},
            ]
        if not durable:
            answer = " ".join([message, " / ".join(labels),
                               _DEEP_MESSAGES.get("non_durable_interaction_suffix", "")])
            return self._interaction_stop(state, answer)
        return {**state, "interaction": {"id": uuid4().hex, "kind": mode, "message": message,
                                         "options": options, "scope": scope, "multi_select": multi_select},
                "interaction_signature": signature,
                "execution_steps": state["execution_steps"] + ["interaction: awaiting_input"]}

    def await_interaction(self, state: dict) -> dict:
        """Interrupt for user reply, validate selected options, and record human input."""
        card = state["interaction"]
        reply = interrupt(card)
        if not isinstance(reply, dict) or reply.get("interaction_id") != card["id"]:
            return self._interaction_stop(state, _DEEP_MESSAGES.get("interaction_mismatch_id", ""))
        raw_ids = []
        choice_ids = reply.get("choice_ids")
        if isinstance(choice_ids, list) and choice_ids:
            for item in choice_ids:
                if not isinstance(item, str) or not item:
                    return self._interaction_stop(state, _DEEP_MESSAGES.get("interaction_mismatch_choice", ""))
                if item not in raw_ids:
                    raw_ids.append(item)
        else:
            single_id = reply.get("choice_id")
            if isinstance(single_id, str) and single_id:
                raw_ids = [single_id]
        if not raw_ids:
            return self._interaction_stop(state, _DEEP_MESSAGES.get("interaction_mismatch_choice", ""))

        option_map = {option["id"]: option for option in card["options"]}
        selected = []
        for cid in raw_ids:
            option = option_map.get(cid)
            if option is None:
                return self._interaction_stop(state, _DEEP_MESSAGES.get("interaction_mismatch_choice", ""))
            selected.append(option)

        allow_multi = card.get("multi_select") is True
        if len(selected) > 1:
            if not allow_multi:
                return self._interaction_stop(state, _DEEP_MESSAGES.get("interaction_mismatch_choice", ""))
            for opt in selected:
                if opt["id"] in ("cancel", "reject"):
                    return self._interaction_stop(state, _DEEP_MESSAGES.get("interaction_mismatch_choice", ""))

        state = {**state, "interaction": None, "accepted_interaction_id": card["id"]}
        if len(selected) == 1 and selected[0]["id"] in ("cancel", "reject"):
            return self._interaction_stop(state, _DEEP_MESSAGES.get("interaction_canceled", ""), status="CANCELED")

        parts = []
        for opt in selected:
            if opt["id"] == "other":
                custom = self.guard_artifact(reply.get("text") or "")
                if not custom:
                    return self._interaction_stop(state, _DEEP_MESSAGES.get("interaction_unusable_reply", ""))
                parts.append(custom)
            else:
                parts.append(opt["label"])
        response = "; ".join(parts)

        if card["kind"] == "confirm":
            state["approved_scope"] = {"proposal": card["message"], "plan": card["scope"]}
            state["confirmation_required"] = False
        entry = {"kind": card["kind"], "question": card["message"], "response": response,
                 "selected_ids": [opt["id"] for opt in selected],
                 "signature": state["interaction_signature"]}
        state["human_replies"] = state["human_replies"] + [entry]
        return self._record(state, {"kind": card["kind"], "name": "human_input", "status": "SUCCESS"})

    @staticmethod
    def _interaction_stop(state: dict, answer: str, status: str = "NEEDS_INPUT") -> dict:
        """Terminate the turn with an interaction status message and no pending card."""
        return {**state, "interaction": None, "final_answer": answer, "audit_status": status,
                "execution_steps": state["execution_steps"] + ["interaction: " + status.lower()]}

    def _unsafe_interaction(self, state: dict) -> dict:
        """Stop the turn when a proposed clarify or confirm prompt fails safety checks."""
        return self._interaction_stop(state, _DEEP_MESSAGES.get("interaction_unsafe", ""))

    def manage_memory(self, state: dict) -> dict:
        """Execute a memory compaction or note remember/forget action and record status."""
        decision = state["react_turn"]["decision"]
        kind = decision["kind"]
        error = ""
        if kind == "compact":
            state, compacted = compact_memory(state, self.model, self.guard_artifact)
            if compacted:
                state["compactions_this_turn"] += 1
            else:
                error = _DEEP_MESSAGES.get("memory_already_compact", "")
        else:
            user_messages = [state["user_query"]] + [
                item["content"] for item in state.get("chat_history", []) if item["role"] == "user"
            ]
            memory, error = change_note(memory_view(state), decision, user_messages, self.guard_artifact)
            state = {**state, "session_memory": memory}
        status = "SUCCESS"
        if error:
            status = "ERROR"
        return self._record(state, {
            "kind": "memory", "name": kind, "key": str(decision.get("key") or "").strip(),
            "status": status, "error": error
        })

    def _worker_snapshot(self, role: str, snapshot: dict) -> dict:
        """Filter registered tools and skills down to those permitted for a worker role."""
        tools = {}
        for name, spec in snapshot["tool"].items():
            if "policy" in spec:
                allowed_tool = role in spec["policy"].get("workers", [])
            else:
                allowed_tool = name in WORKERS[role]["tool"]
            if allowed_tool:
                tools[name] = spec
        skills = {}
        for name, spec in snapshot["skill"].items():
            execution = spec["execution"]
            if execution["type"] == "registered_tool":
                if execution["tool"] in tools:
                    skills[name] = spec
            elif name.replace("-", "_") in WORKERS[role]["skill"]:
                skills[name] = spec

        # A skill may guard against a registered tool without exposing that tool to the worker.
        return {"tool": tools, "skill": skills}

    def _run_worker(self, role: str, task: str, snapshot: dict) -> dict:
        """Run an isolated subagent loop over restricted tools and validate its report."""
        catalog = self.catalog_view(self._worker_snapshot(role, snapshot))
        system = (
            BASE_PROMPT + "\n" + WORKER_PROMPT
            + _DEEP_MESSAGES.get("worker_role_header", "\n") + WORKERS[role]["description"]
            + _DEEP_MESSAGES.get("worker_catalog_header", "\n") + json.dumps(catalog, ensure_ascii=False)
        )
        worker = self.input_guardrail({"user_query": task, "capabilities": snapshot})
        if not worker["is_safe"]:
            return {"error": _DEEP_MESSAGES.get("worker_guardrail_rejected", "")}
        worker["worker"] = True
        worker["worker_role"] = role
        for step in range(MAX_WORKER_ACTIONS + 1):
            turn = worker["react_turn"]
            allowed = ["final"]
            if step < MAX_WORKER_ACTIONS:
                allowed.append("tool")
                if catalog["skill"]:
                    allowed += ["skill", "inspect_skill"]
            request = {
                "task": worker["user_query"], "allowed_kinds": allowed,
                "remaining_actions": MAX_WORKER_ACTIONS - step,
                "observations": _compact_observations(turn["observations"]),
                "active_skills": worker.get("active_skills", {}),
                "available_evidence": _evidence_view(turn["evidence"])
            }
            decision = self.model.decide(system, request, allowed, max_tokens=_WORKER_MAX_TOKENS)
            kind = decision["kind"]
            if kind == "final":
                raw = self.guard_artifact(decision["answer"])
                screened = self.guardrails.guard_output(raw)
                if not screened.is_safe or not screened.sanitized_answer or screened.flags:
                    return {"error": _DEEP_MESSAGES.get("worker_report_guardrail_rejected", "")}
                report = screened.sanitized_answer
                self.validate_citations({**decision, "answer": report}, turn["evidence"])
                return {"report": report, "evidence": turn["evidence"], "calls": worker["tool_outputs"],
                        "observations": turn["observations"], "searches": worker["search_count"]}
            name = decision["name"]
            if kind == "inspect_skill":
                group = "skill"
            else:
                group = kind
            allowed_member = name in catalog[group]
            if group == "skill":
                allowed_member = resolve_skill(catalog[group], name) is not None
            if not allowed_member:
                worker = self._record(worker, {"kind": kind, "name": "restricted", "status": "ERROR",
                                               "error": _DEEP_MESSAGES.get("worker_restricted_tool", "")})
                continue
            worker["react_turn"] = {**turn, "decision": decision}
            if kind == "inspect_skill":
                worker = self.inspect_skill(worker)
            else:
                worker = self.act(worker)
        return {"error": _DEEP_MESSAGES.get("worker_exhausted", "")}

    def _merge_worker_evidence(self, parent: list, child: list, preferred_indices: set | None = None) -> tuple[list, dict]:
        """Merge worker evidence into parent turn state, remapping source indices."""
        merged = list(parent)
        known = {tuple(item["identity"]): item["index"] for item in merged}
        mapping = {}
        ordered_child = list(child)
        if preferred_indices:
            ordered_child.sort(key=lambda item: item["index"] not in preferred_indices)
        for item in ordered_child:
            key = tuple(item["identity"])
            if key not in known:
                if len(merged) >= MAX_EVIDENCE:
                    if preferred_indices and item["index"] in preferred_indices:
                        raise ValueError("Turn evidence limit reached")
                    continue
                known[key] = len(merged) + 1
                merged.append({**item, "index": known[key]})
            mapping[item["index"]] = known[key]
        return merged, mapping

    def delegate(self, state: dict) -> dict:
        """Run a registered worker role, remap report citations, and merge evidence."""
        turn = state["react_turn"]
        decision = turn["decision"]
        role = decision["role"]
        task = self.guard_artifact(decision["task"])
        status = "ERROR"
        data = {}
        error = _DEEP_MESSAGES.get("delegate_unregistered_or_unsafe", "")
        result = {}
        if role not in WORKERS:
            role = "unknown"
        elif task:
            repeated = any(item["role"] == role and item["task"] == task for item in state["delegations"])
            if repeated:
                error = _DEEP_MESSAGES.get("delegate_repeated", "")
            else:
                try:
                    result = self._run_worker(role, task, state["capabilities"])
                    error = result.get("error", "")
                    if not error:
                        norm_report = _normalize_citation_markers(result["report"])
                        parts = norm_report.split("[Source ")
                        cited_worker_indices = set()
                        for part in parts[1:]:
                            label_body, closing, _ = part.partition("]")
                            if not closing:
                                raise ValueError("Invalid worker citation")
                            for tok in label_body.replace(";", ",").split(","):
                                clean_tok = tok.strip()
                                if clean_tok.startswith("Source "):
                                    clean_tok = clean_tok[len("Source "):].strip()
                                elif clean_tok.startswith("Nguồn "):
                                    clean_tok = clean_tok[len("Nguồn "):].strip()
                                if " " in clean_tok:
                                    clean_tok = clean_tok.split()[0].rstrip(":,-")
                                if clean_tok.isdigit():
                                    cited_worker_indices.add(int(clean_tok))
                        merged, mapping = self._merge_worker_evidence(
                            turn["evidence"], result["evidence"], preferred_indices=cited_worker_indices
                        )
                        report = parts[0]
                        for part in parts[1:]:
                            label_body, closing, tail = part.partition("]")
                            if not closing:
                                raise ValueError("Invalid worker citation")
                            raw_tokens = [tok.strip() for tok in label_body.replace(";", ",").split(",") if tok.strip()]
                            if not raw_tokens:
                                raise ValueError("Invalid worker citation")
                            remapped = []
                            for idx_pos, tok in enumerate(raw_tokens):
                                clean_tok = tok
                                if idx_pos > 0 and clean_tok.startswith("Source "):
                                    clean_tok = clean_tok[len("Source "):].strip()
                                elif idx_pos > 0 and clean_tok.startswith("Nguồn "):
                                    clean_tok = clean_tok[len("Nguồn "):].strip()
                                if " " in clean_tok:
                                    clean_tok = clean_tok.split()[0].rstrip(":,-")
                                remapped.append(_label(mapping[int(clean_tok)]))
                            report += "".join(remapped) + tail
                        used_indices = []
                        for item in result["evidence"]:
                            if item["index"] in mapping:
                                mapped_idx = mapping[item["index"]]
                                if mapped_idx not in used_indices:
                                    used_indices.append(mapped_idx)
                        docs = [merged[index - 1] for index in used_indices]
                        work = [
                            item for item in result["observations"] if not item.get("retrieval")
                        ]
                        searches_used = [
                            {
                                "query_used": item["query_used"],
                                "status": item["status"],
                                "documents_found": len(item.get("data", {}).get("documents", []))
                            }
                            for item in result["observations"] if "query_used" in item
                        ]
                        data = {
                            "report": report, "documents": _evidence_view(docs),
                            "worker_observations": work, "search_attempts": searches_used
                        }
                        turn = {**turn, "evidence": merged}
                        status = "SUCCESS"
                except (ModelFallbackError, ValueError):
                    error = _DEEP_MESSAGES.get("delegate_unverified", "")
        calls = state["tool_outputs"]
        searches = state["search_count"]
        intent = state["intent"]
        if status == "SUCCESS":
            calls = calls + [{**item, "worker": role} for item in result["calls"]]
            searches += result["searches"]
            if searches:
                intent = "RAG_SEARCH"
            elif calls:
                intent = "BANKING_ACTION"
        state = {
            **state, "intent": intent, "react_turn": turn, "tool_outputs": calls,
            "retrieved_chunks": [item["chunk"] for item in turn["evidence"]],
            "search_count": searches, "retry_count": max(0, searches - 1),
            "delegations": state["delegations"] + [{"role": role, "task": task, "status": status}]
        }
        return self._record(state, {
            "kind": "delegate", "name": role, "status": status, "data": data, "error": error,
            "retrieval": "documents" in data
        })

    def _retry_review(self, state: dict, draft: str, feedback: str, outcome: str) -> dict:
        """Record a review outcome and return RETRY or FAIL based on MAX_REVISIONS."""
        retries = state["hallucination_retries"]
        fb_history = list(state.get("review_feedback_history") or [])
        if feedback:
            fb_history.append(feedback)
        revised = {
            **state, "audit_feedback": feedback, "draft_answer": draft,
            "review_feedback_history": fb_history[-4:],
            "reviews": state["reviews"] + [outcome],
            "execution_steps": state["execution_steps"] + ["review: " + outcome]
        }
        if retries < MAX_REVISIONS:
            return {**revised, "audit_status": "RETRY", "hallucination_retries": retries + 1}
        return {**revised, "audit_status": "FAIL", "final_answer": fallback_answer_for_query(state.get("user_query", ""))}

    def _review_feedback(self, verdict, draft, evidence, *, has_visualization: bool = False):
        """Format sanitized review feedback, line-referenced issues, and visual notes."""
        feedback = self.guard_artifact(verdict["feedback"])
        if feedback.strip().lower().rstrip(".") in ("none", "null", "n/a", "na", "no", "không", "không có"):
            feedback = ""
        scope_feedback = self.guard_artifact(verdict.get("scope_issue", ""))
        labels = {item["label"] for item in evidence}
        line_count = len(draft.splitlines())
        items = []
        if scope_feedback:
            items.append(scope_feedback)
        if feedback:
            items.append(feedback)
        for issue in verdict.get("issues", []):
            description = self.guard_artifact(issue["item"] + ": " + issue["problem"])
            if not description:
                continue
            pointer = issue.get("draft_line")
            if type(pointer) is int and 1 <= pointer <= line_count:
                description = f"D{pointer} — " + description
            if issue.get("source") in labels:
                description += " " + issue["source"]
            items.append(description)
        if has_visualization and verdict.get("visualization_approved") is False:
            vis_note = _DEEP_MESSAGES["review_visualization_rejected"]
            joined_low = "\n".join(items).lower()
            if "biểu đồ" not in joined_low and "mô phỏng" not in joined_low and "visualization" not in joined_low:
                items.append(vis_note)
        return "\n".join(items) or _DEEP_MESSAGES.get("review_default_feedback", "")

    def _has_non_rag_grounding(self, state: dict) -> bool:
        """Check whether non-RAG evidence (attachment, prior turn, tool, or search) exists."""
        support = _support_view(state)
        tool_prefix = _DEEP_MESSAGES.get("tool_support_prefix", "[Tool ")
        if "[Attached Image]" in support or "[Prior Verified Answer]" in support:
            return True
        if any(key.startswith(tool_prefix) for key in support):
            return True
        return bool(state.get("search_count"))

    def review(self, state: dict) -> dict:
        """Review the draft answer with optional partial-recovery retries on failure."""
        result = self._review_draft(state)
        can_recover = bool(state["react_turn"]["evidence"] or self._has_non_rag_grounding(state))
        if (result["audit_status"] != "FAIL" or state.get("confirmation_required")
                or result["reviews"][-1] not in ("revise", "claim_failed", "citation_failed", "unavailable")
                or not can_recover or not result.get("draft_answer")):
            return result

        # A single final-only attempt after ordinary revisions are used up.
        # It cannot call tools, and its new answer must pass the normal reviewer.
        data = self._decide_input(result)
        ev_items = data.get("available_evidence") or []
        source_cap = max(_PARTIAL_RECOVERY_MAX_SOURCES, 8)
        if ev_items and source_cap > 0:
            priority_sources = []
            try:
                cited_nums = _reference_numbers(str(result.get("draft_answer") or ""), len(result["react_turn"]["evidence"]))
            except ValueError:
                cited_nums = set()
            cited_labels = {f"[Source {num}]" for num in cited_nums}
            for ev_item in ev_items:
                src_name = str(ev_item.get("source") or "")
                if ev_item.get("label") in cited_labels and src_name and src_name not in priority_sources:
                    priority_sources.append(src_name)
            user_only_q, _ = _split_user_and_attachment(str(state.get("user_query") or ""))
            explicit_codes = _extract_explicit_doc_codes(search_key(user_only_q))
            if explicit_codes:
                for ev_item in ev_items:
                    src_name = str(ev_item.get("source") or "")
                    if not src_name or src_name in priority_sources:
                        continue
                    stem_key = search_key(_source_stem(src_name))
                    if any(stem_key.startswith(code + " ") or stem_key == code for code in explicit_codes):
                        priority_sources.append(src_name)
            legal_web_labels = set()
            for obs in result["react_turn"].get("observations", []):
                if obs.get("retrieval") and obs.get("name") == LEGAL_WEB_SEARCH_TOOL:
                    for doc in obs.get("data", {}).get("documents", []):
                        lbl = doc.get("label")
                        if lbl:
                            legal_web_labels.add(lbl)
            if legal_web_labels:
                for ev_item in ev_items:
                    src_name = str(ev_item.get("source") or "")
                    if ev_item.get("label") in legal_web_labels and src_name and src_name not in priority_sources:
                        priority_sources.append(src_name)
            for ev_item in reversed(ev_items):
                src_name = str(ev_item.get("source") or "")
                if src_name and src_name not in priority_sources:
                    priority_sources.append(src_name)
            kept_sources = set(priority_sources[:source_cap])
            data["available_evidence"] = [
                ev_item for ev_item in ev_items
                if str(ev_item.get("source") or "") in kept_sources
            ]
        data["review_feedback"] = result["audit_feedback"]
        data["previous_draft"] = result["draft_answer"]
        instruction = "\n\n".join((BASE_PROMPT, _PARTIAL_RECOVERY_PROMPT, ANSWER_SCOPE))
        has_attach = bool(_split_user_and_attachment(str(state.get("user_query") or ""))[1])
        has_history_support = "[Prior Verified Answer]" in _support_view(result)
        if data.get("available_evidence") and not has_attach:
            instruction += "\n" + settings.prompt("agent.directives.mandatory_citation")
        elif has_attach:
            instruction += "\n" + settings.prompt("agent.directives.attachment_recovery")
        elif has_history_support:
            instruction += "\n" + settings.prompt("agent.directives.history_summary_recovery")
        summary_limits = _requested_summary_limits(result)
        if summary_limits is not None:
            lim_words, lim_points = summary_limits
            prev_words = len(str(result.get("draft_answer") or "").split())
            target_words = max(_RETRY_SUMMARY_FLOOR, lim_words - _RETRY_SUMMARY_MARGIN)
            instruction += settings.prompt(
                "agent.directives.partial_summary_retry_template",
                lim_words=lim_words,
                lim_points=lim_points,
                prev_words=prev_words,
                target_words=target_words,
            )
        elif result.get("persona") == "quick":
            fmt_style = str(result.get("format_type") or "")
            if fmt_style == "table_comparison":
                instruction += "\n" + settings.prompt("agent.directives.quick_table_override")
            else:
                instruction += "\n" + settings.prompt("agent.directives.quick_bullets_override")
        try:
            decision = self.model.decide(instruction, data, ["final"], max_tokens=_PARTIAL_RECOVERY_MAX_TOKENS)
        except ModelFallbackError:
            try:
                decision = self.model.decide(instruction, data, ["final"], max_tokens=_PARTIAL_RECOVERY_MAX_TOKENS)
            except ModelFallbackError:
                return result
        decision = {**decision, "insufficient_evidence": True}
        turn = {**result["react_turn"], "decision": decision}
        limited = self._review_draft({**result, "react_turn": turn}, partial=True)
        if limited["audit_status"] == "PASS":
            return limited
        last_review = ""
        if limited.get("reviews"):
            last_review = str(limited["reviews"][-1] or "")
        if last_review in ("claim_failed", "citation_failed", "revise") and limited.get("audit_feedback"):
            prev_retry_draft = limited.get("draft_answer") or result["draft_answer"]
            retry_data = {
                **data,
                "review_feedback": limited["audit_feedback"],
                "previous_draft": prev_retry_draft,
            }
            retry_instruction = instruction + "\n" + settings.prompt("agent.directives.conservative_recovery")
            try:
                retry_decision = self.model.decide(retry_instruction, retry_data, ["final"], max_tokens=_PARTIAL_RECOVERY_MAX_TOKENS)
            except ModelFallbackError:
                return {**result, "reviews": limited["reviews"], "execution_steps": limited["execution_steps"]}
            retry_decision = {**retry_decision, "insufficient_evidence": True}
            retry_turn = {**result["react_turn"], "decision": retry_decision}
            second = self._review_draft({**limited, "react_turn": retry_turn}, partial=True)
            if second["audit_status"] == "PASS":
                return second
            return {**result, "reviews": second["reviews"], "execution_steps": second["execution_steps"]}
        return {**result, "reviews": limited["reviews"], "execution_steps": limited["execution_steps"]}

    def _screen_follow_up_questions(self, questions: list[str], query: str) -> list[str]:
        """Filter proposed follow-up questions for uniqueness, format, and safety."""
        seen = {search_key(query)}
        screened = []
        for question in questions:
            question = " ".join(question.split())
            key = search_key(question)
            if not key or key in seen or not question.endswith("?") or _requests_restricted_field(question):
                continue
            if self.guard_artifact(question) != question:
                continue
            output = self.guardrails.guard_output(question)
            if not output.is_safe or output.flags or output.sanitized_answer != question:
                continue
            seen.add(key)
            screened.append(question)
        return screened

    def _reject_verdict(self, state: dict, verdict: dict, draft: str, evidence: list, visualization) -> dict:
        """Handle a rejected review verdict, resetting visuals if disapproved."""
        feedback = self._review_feedback(verdict, draft, evidence, has_visualization=bool(visualization))
        if visualization and verdict.get("visualization_approved") is False:
            state = {
                **state,
                "prepared_visualization": None,
                "presentation_arguments_requested": False,
                "visual_revisions": int(state.get("visual_revisions") or 0) + 1,
            }
        return self._retry_review(state, draft, feedback, "revise")

    def _review_draft(self, state: dict, *, partial=False) -> dict:
        """Run safety, length, format, citation, and LLM grounding checks on a draft."""
        turn = state["react_turn"]
        decision = turn["decision"]
        raw = self.guard_artifact(decision["answer"])
        output = self.guardrails.guard_output(raw)
        draft = output.sanitized_answer
        if not output.is_safe or not draft or output.flags:
            return self._retry_review(state, "", _DEEP_MESSAGES.get("review_draft_blocked", ""), "blocked")
        summary_limits = _requested_summary_limits(state)
        if summary_limits is not None and not partial:
            lim_words, lim_points = summary_limits
            word_count, point_count = _brief_summary_counts(draft)
            split_count = len(draft.split())
            if word_count > lim_words or split_count > lim_words or point_count > lim_points:
                effective_words = max(word_count, split_count)
                target_words = max(_RETRY_SUMMARY_FLOOR, lim_words - _RETRY_SUMMARY_MARGIN)
                over_words = max(0, effective_words - lim_words)
                cut_need = max(1, effective_words - target_words)
                feedback = settings.prompt(
                    "agent.directives.summary_overlimit_template",
                    summary_instruction=SUMMARY_INSTRUCTION,
                    effective_words=effective_words,
                    over_words=over_words,
                    lim_words=lim_words,
                    point_count=point_count,
                    lim_points=lim_points,
                    cut_need=cut_need,
                    target_words=target_words,
                )
                return self._retry_review(state, draft, feedback, "revise")
        elif state.get("persona") == "quick" and not partial:
            word_count, _ = _brief_summary_counts(draft)
            effective_quick = max(word_count, len(draft.split()))
            if effective_quick > _QUICK_THRESHOLD_WORDS:
                cut_need = max(1, effective_quick - _QUICK_TARGET_WORDS)
                feedback = settings.prompt(
                    "agent.directives.quick_overlimit_template",
                    word_count=effective_quick,
                    cut_need=cut_need,
                )
                if str(state.get("format_type") or "") == "table_comparison":
                    feedback += settings.prompt("agent.directives.quick_table_compact_feedback")
                return self._retry_review(state, draft, feedback, "revise")
        if (
            not partial
            and state["hallucination_retries"] < MAX_REVISIONS
            and not is_fallback_answer(draft)
        ):
            if draft.rstrip().endswith(":"):
                return self._retry_review(
                    state,
                    draft,
                    settings.prompt("agent.directives.trailing_colon_feedback"),
                    "revise",
                )
            if len(draft.split()) >= 12:
                fmt_style = str(state.get("format_type") or "")
                if fmt_style == "table_comparison" and "|" not in draft:
                    return self._retry_review(
                        state,
                        draft,
                        settings.prompt("agent.directives.table_comparison_required_feedback"),
                        "revise",
                    )
                if fmt_style == "with_disclaimer" and not any(
                    marker in draft.lower()
                    for marker in ("lưu ý", "cảnh báo", "khuyến nghị", "bảo mật", "miễn trừ")
                ):
                    return self._retry_review(
                        state,
                        draft,
                        settings.prompt("agent.directives.with_disclaimer_required_feedback"),
                        "revise",
                    )
        recent_vis = state.get("recent_visualizations", [])
        if (not state.get("prepared_visualization")
                and self._explicit_chart_request(state["user_query"], recent_vis)):
            draft_vis_key = _alnum_or_space(search_key(draft))
            fake_vis_cues = (
                " da tao bo mo phong ",
                " da cap nhat bo mo phong ",
                " da xay dung bo mo phong ",
                " da thiet lap bo mo phong ",
                " da tao trinh mo phong ",
                " da cap nhat trinh mo phong ",
                " da xay dung trinh mo phong ",
                " da tao cong cu mo phong ",
                " da tao trinh tinh toan ",
                " da tao bieu do ",
                " da cap nhat bieu do ",
                " da tao so do ",
                " da cap nhat so do ",
                " hien thi trong giao dien mo phong ",
                " giao dien mo phong ben duoi ",
                " cong cu mo phong ben duoi ",
            )
            passive_vis_claim = (
                (
                    " da duoc tao " in draft_vis_key
                    or " da duoc cap nhat " in draft_vis_key
                    or " da duoc xay dung " in draft_vis_key
                    or " da duoc thiet lap " in draft_vis_key
                    or " duoc tich hop ben duoi " in draft_vis_key
                )
                and any(
                    noun in draft_vis_key
                    for noun in (
                        " bo mo phong ", " trinh mo phong ", " cong cu mo phong ",
                        " trinh tinh toan ", " bieu do ", " so do ",
                    )
                )
            )
            if passive_vis_claim or any(cue in draft_vis_key for cue in fake_vis_cues):
                if state.get("presentation_arguments_requested"):
                    vis_feedback = settings.prompt("agent.directives.vis_missing_no_tool")
                else:
                    vis_feedback = settings.prompt("agent.directives.vis_missing_with_tool")
                return self._retry_review(state, draft, vis_feedback, "revise")
        user_folded = " " + search_key(state["user_query"]) + " "
        if (
            not partial
            and " ghi nho " in user_folded
            and (" khoa " in user_folded or ":" in state["user_query"])
            and not any(
                obs.get("kind") == "memory" and obs.get("name") == "remember" and obs.get("status") == "SUCCESS"
                for obs in turn.get("observations", [])
            )
        ):
            draft_mem_key = " " + search_key(draft) + " "
            if " da ghi nho " in draft_mem_key or " da luu " in draft_mem_key:
                return self._retry_review(
                    state,
                    draft,
                    settings.prompt("agent.directives.remember_missing_feedback"),
                    "revise",
                )
        has_attachment_support = bool(_split_user_and_attachment(str(state.get("user_query") or ""))[1])
        if not has_attachment_support:
            for hist_item in state.get("chat_history", [])[-_SUPPORT_HISTORY_LIMIT:]:
                if isinstance(hist_item, dict) and hist_item.get("role") == "user":
                    if _split_user_and_attachment(str(hist_item.get("content") or ""))[1]:
                        has_attachment_support = True
                        break
        draft_folded = search_key(draft)
        honest_negative = (
            bool(state.get("search_count"))
            and "[source " not in _normalize_citation_markers(draft).lower()
            and any(
                cue in draft_folded
                for cue in (
                    "khong ton tai", "khong tim thay", "khong co ma",
                    "chua tim thay", "khong co trong", "khong nam trong",
                    "khong co du lieu", "khong co thong tin",
                    "not found", "does not exist", "no matching",
                    "not present in", "not in the retrieved",
                    "no data", "no information", "unable to verify",
                )
            )
        )
        citation_decision = {**decision, "answer": draft}
        if has_attachment_support and "[source " not in _normalize_citation_markers(draft).lower():
            citation_decision["insufficient_evidence"] = True
        if honest_negative:
            citation_decision["insufficient_evidence"] = True
        try:
            citations = self.validate_citations(citation_decision, turn["evidence"])
            if partial and not citations:
                if (
                    not has_attachment_support
                    and not honest_negative
                    and not state.get("prepared_visualization")
                    and (turn["evidence"] or not self._has_non_rag_grounding(state))
                ):
                    raise ValueError("Partial answer requires grounded citations")
        except ValueError as error:
            annotate_span(citation_validation_error=str(error))
            err_msg = str(error)
            evidence_count = len(turn["evidence"])
            citations = None
            has_prior_history_support = (
                evidence_count == 0
                and "[Prior Verified Answer]" in _support_view(state)
            )
            if (state["hallucination_retries"] or has_prior_history_support) and (
                "Unknown citation marker" in err_msg or "Invalid citation marker" in err_msg
            ):
                cleaned_draft = _strip_invalid_citation_markers(draft, evidence_count)
                try:
                    cleaned_citations = self.validate_citations(
                        {**decision, "answer": cleaned_draft}, turn["evidence"]
                    )
                except ValueError:
                    pass
                else:
                    if cleaned_draft and (cleaned_citations or not partial):
                        draft = cleaned_draft
                        citations = cleaned_citations
            if citations is None:
                if evidence_count == 0:
                    feedback = settings.prompt("agent.directives.no_evidence_citation_feedback")
                elif err_msg == "Missing citation":
                    feedback = settings.prompt(
                        "agent.directives.missing_citation_template",
                        evidence_count=evidence_count,
                    )
                else:
                    feedback = (
                        _DEEP_MESSAGES.get("review_citation_failed_prefix", "")
                        + settings.prompt(
                            "agent.directives.invalid_citation_suffix_template",
                            err_msg=err_msg,
                            evidence_count=evidence_count,
                        )
                    )
                return self._retry_review(state, draft, feedback, "citation_failed")

        if (
            not partial
            and not decision.get("insufficient_evidence")
            and state["hallucination_retries"] < MAX_REVISIONS
            and citations
        ):
            user_only_q, _ = _split_user_and_attachment(str(state.get("user_query") or ""))
            explicit_codes = _extract_explicit_doc_codes(search_key(user_only_q))
            if len(explicit_codes) >= 2:
                cited_stems = [
                    search_key(_source_stem(str(item.get("source") or "")))
                    for item in citations
                ]
                missing_parts = []
                for code in explicit_codes:
                    if any(stem.startswith(code + " ") or stem == code for stem in cited_stems):
                        continue
                    ev_labels = []
                    for ev_item in turn["evidence"]:
                        ev_stem = search_key(_source_stem(str(ev_item.get("source") or "")))
                        if ev_stem.startswith(code + " ") or ev_stem == code:
                            ev_labels.append(_label(ev_item["index"]))
                    if ev_labels:
                        missing_parts.append(f"{code.upper()} ({', '.join(ev_labels[:2])})")
                if missing_parts:
                    feedback = settings.prompt(
                        "agent.directives.missing_comparison_citation_template",
                        missing_parts="; ".join(missing_parts),
                    )
                    return self._retry_review(state, draft, feedback, "revise")

        evidence = _evidence_view(turn["evidence"])
        cited = {item["label"] for item in citations}
        evidence.sort(key=lambda item: item["label"] not in cited)
        if cited:
            # Every cited source must reach the reviewer intact. Unrelated search
            # results and repeated retrieval observations must not crowd it out.
            selected = [item for item in evidence if item["label"] in cited]
            source_names = {item["source"] for item in selected}
            alternatives = [item for item in evidence if item["label"] not in cited and item["source"] in source_names][:2]
            evidence = selected
        else:
            evidence = evidence[:_REVIEW_UNLINKED_EVIDENCE_LIMIT]
        support = _support_view(state)
        follow_up_questions = []
        if not partial and not decision.get("insufficient_evidence"):
            follow_up_questions = self._screen_follow_up_questions(
                decision.get("follow_up_questions", []), state["user_query"]
            )
        review_input = {
            "request": state["user_query"],
            "history": state.get("chat_history", []),
            "user_memory": memory_view(state),
            "plan": state["plan"],
            "human_replies": state["human_replies"],
            "remaining_interactions": max(
                0,
                MAX_INTERACTIONS - len(state["human_replies"]) - int(state.get("prior_unresolved_interactions") or 0),
            ),
            "approved_scope": state["approved_scope"],
            "persona": state.get("persona", _DEFAULT_PERSONA),
            "format_type": state.get("format_type", _DEFAULT_FORMAT_TYPE),
            "draft": draft,
            "draft_lines": "\n".join(f"D{index} {line}" for index, line in enumerate(draft.splitlines(), 1)),
            "evidence": [{**item, "text": "\n".join(
                f"L{index} {line}" for index, line in enumerate(item["text"].splitlines(), 1)
            )} for item in evidence],
            "support": support,
            "observations": _compact_observations(turn["observations"])
        }
        if follow_up_questions:
            review_input["follow_up_questions"] = follow_up_questions
        prior_review_feedback = list(state.get("review_feedback_history") or [])
        if prior_review_feedback:
            review_input["previous_review_feedback"] = prior_review_feedback[-3:]
        if cited:
            review_input["related_excerpts"] = [{**item, "text": item["text"][:750]} for item in alternatives]
        review_prompt = REVIEW_PROMPT
        review_schema = REVIEW_SCHEMA
        review_tokens = _REVIEW_MAX_TOKENS
        visualization = None
        prepared_candidate = state.get("prepared_visualization")
        prepared_is_sim = (
            isinstance(prepared_candidate, dict)
            and (prepared_candidate.get("visualization") or {}).get("engine") == "simulator"
        )
        if partial:
            review_prompt = PARTIAL_REVIEW_PROMPT
            review_tokens = _PARTIAL_REVIEW_MAX_TOKENS
        if state.get("format_type") == "with_disclaimer":
            review_prompt += "\n" + settings.prompt("agent.directives.review_with_disclaimer_rule")
        if state.get("persona") == "quick":
            review_prompt += "\n" + settings.prompt("agent.directives.review_quick_persona_rule")
        if prepared_candidate:
            visualization = prepared_candidate
            visual = visualization["visualization"]
            review_input["visualization"] = visual
            if visual["engine"] == "simulator":
                review_input["calculated_defaults"] = visualization["simulator_defaults"]
            previous = next(
                (item["visualization"] for item in state.get("recent_visualizations", [])
                 if item["visualization"]["id"] == visual["id"]),
                None,
            )
            if previous:
                review_input["previous_visualization"] = previous
            review_schema = ARTIFACT_REVIEW_SCHEMA
            review_prompt += "\n" + settings.prompt("agent.directives.visual_companion_review")
        if not partial:
            review_prompt = "\n\n".join((REVIEW_SCOPE, review_prompt, ANSWER_SCOPE))
        try:
            verdict = self.model.request(review_prompt, review_input, [review_schema], max_tokens=review_tokens,
                                         concise=True, role="agent_review")
        except ModelFallbackError as error:
            reason = type(getattr(error, "last_error", None)).__name__
            if isinstance(getattr(error, "last_error", None), ValueError):
                reason += ": " + settings.mask_text(error.last_error)[:_REVISION_FAILURE_CHARS]
            annotate_span(review_failure=reason)
            return self._retry_review(state, draft, _DEEP_MESSAGES.get("review_unavailable", ""), "unavailable")
        if verdict.get("verdict") == "revise":
            fb_norm = str(verdict.get("feedback") or "").strip().lower().rstrip(".")
            has_empty_fb = fb_norm in ("", "none", "null", "n/a", "na", "no", "không", "không có")
            has_missing_cov = any(
                isinstance(cov, dict) and cov.get("status") == "missing"
                for cov in (verdict.get("coverage") or [])
            )
            vis_rejected = bool(visualization and verdict.get("visualization_approved") is False)
            if has_empty_fb and not verdict.get("issues") and not verdict.get("scope_issue") and not has_missing_cov and not vis_rejected:
                try:
                    verdict = self.model.request(
                        review_prompt + "\n" + settings.prompt("agent.directives.review_revise_empty_feedback_retry"),
                        review_input,
                        [review_schema],
                        max_tokens=review_tokens,
                        concise=True,
                        role="agent_review",
                    )
                except ModelFallbackError:
                    pass
        if (
            verdict["verdict"] == "revise"
            or verdict.get("scope_issue")
            or (not partial and visualization and verdict.get("visualization_approved") is False)
        ):
            return self._reject_verdict(state, verdict, draft, evidence, visualization)
        try:
            validate_review(verdict, draft, citations, evidence, support)
        except ValueError as error:
            # Repair the review record before discarding a potentially sound answer.
            try:
                if str(error) == "Missing requested item":
                    repair_suffix = settings.prompt("agent.directives.coverage_mismatch_feedback")
                elif str(error) == "Invalid claim evidence line":
                    repair_suffix = settings.prompt("agent.directives.line_out_of_range_feedback")
                elif str(error).startswith("Citation missing claim grounding"):
                    repair_suffix = (
                        "Note: Add at least one entry in claims referencing each "
                        "[Source N] label appearing in the answer (" + str(error) + ")."
                    )
                else:
                    repair_suffix = _REVIEW_REPAIR_INSTRUCTION.replace("{error}", str(error))
                repaired = self.model.request(
                    review_prompt + "\n" + repair_suffix,
                    review_input, [review_schema], max_tokens=review_tokens, concise=True,
                    role="agent_review",
                )
                if (
                    repaired["verdict"] != "approve"
                    or repaired.get("scope_issue")
                    or (not partial and visualization and repaired.get("visualization_approved") is False)
                ):
                    return self._reject_verdict(state, repaired, draft, evidence, visualization)
                validate_review(repaired, draft, citations, evidence, support)
                verdict = repaired
            except (ModelFallbackError, ValueError) as repair_error:
                reason = str(error)
                if isinstance(repair_error, ValueError):
                    reason = str(repair_error)
                if reason.startswith("Unsupported financial figure in cited answer line"):
                    extra_loc_hints = []
                    for ev_item in _evidence_view(turn["evidence"]):
                        ev_lbl = ev_item.get("label", "")
                        ev_all_toks = _collect_financial_tokens(ev_item.get("text", ""), include_fx=True)
                        for chunk_tok in ev_all_toks:
                            if chunk_tok in reason and ev_lbl not in extra_loc_hints:
                                extra_loc_hints.append(f"{chunk_tok} -> {ev_lbl}")
                    hint_reason = reason
                    if extra_loc_hints:
                        hint_reason = reason + " | Suggested labels: " + "; ".join(extra_loc_hints[:4])
                    else:
                        hint_reason = reason + " | Number not found in retrieved sources: remove it if unsupported"
                    feedback_msg = settings.prompt(
                        "agent.directives.numeric_citation_feedback_template",
                        reason=hint_reason,
                    )
                else:
                    feedback_msg = (
                        _DEEP_MESSAGES.get("review_claim_failed_prefix", "")
                        + reason
                        + _DEEP_MESSAGES.get("review_claim_failed_suffix", "")
                    )
                return self._retry_review(
                    state,
                    draft,
                    feedback_msg,
                    "claim_failed",
                )

        if partial and not any(item["status"] == "answered" for item in verdict["coverage"]):
            all_limited_ok = (
                bool(verdict["coverage"])
                and all(item["status"] == "limited" for item in verdict["coverage"])
                and bool(decision.get("insufficient_evidence"))
                and len(draft.strip()) >= 20
                and not is_fallback_answer(draft)
            )
            if not all_limited_ok:
                return self._retry_review(state, draft, _DEEP_MESSAGES.get("review_partial_empty", ""), "revise")
        negative_absence_ok = (bool(decision.get("insufficient_evidence")) or honest_negative) and not verdict["claims"]
        non_rag_grounded = (
            ("[Attached Image]" in support or "[Prior Verified Answer]" in support)
            and (not turn["evidence"] or bool(decision.get("insufficient_evidence")))
            and (not verdict["claims"] or all(item["source"] in support for item in verdict["claims"]))
        )
        if (state.get("intent", "") == "RAG_SEARCH" and not citations
                and not negative_absence_ok and not non_rag_grounded
                and (verdict["claims"] or any(item["status"] == "answered" for item in verdict["coverage"]))
                and not (verdict["claims"] and all(item["source"] in support for item in verdict["claims"]))):
            feedback = _DEEP_MESSAGES.get("review_citation_failed_prefix", "") + "Missing citation for an answered item"
            annotate_span(citation_validation_error="Missing citation for an answered item")
            return self._retry_review(state, draft, feedback, "citation_failed")
        intent = state.get("intent", "ROUTING")
        if intent == "ROUTING":
            intent = "CHIT_CHAT"
        if verdict.get("visualization_approved") is True:
            approved_visual = visualization
        else:
            approved_visual = None
        limited_items = sum(item["status"] == "limited" for item in verdict["coverage"])
        approved_questions = []
        if not limited_items:
            approved_indices = verdict.get("approved_follow_up_indices", [])
            approved_questions = [
                question for index, question in enumerate(follow_up_questions, 1) if index in approved_indices
            ]
        return {
            **state, "intent": intent, "audit_status": "PASS", "final_answer": draft, "audit_feedback": "",
            "visualization_candidate": approved_visual,
            "follow_up_questions": approved_questions,
            "citations": citations, "sources": list(dict.fromkeys(item["source"] for item in citations)),
            "verification": {"checked_claims": len(verdict["claims"]),
                             "covered_items": len(verdict["coverage"]),
                             "limited_items": limited_items,
                             "insufficient_evidence": bool(decision.get("insufficient_evidence")),
                             "partial_recovery": partial},
            "reviews": state["reviews"] + ["approve"], "execution_steps": state["execution_steps"] + ["review: approve"]
        }

    def output_guardrail(self, state: dict) -> dict:
        """Apply final output checks, attach citations/images/visuals, and update history."""
        result = self.guardrails.guard_output(state["final_answer"])
        answer = result.sanitized_answer
        status = state["audit_status"]
        if not result.is_safe or not answer or result.flags:
            answer = self.guardrails.guard_output(fallback_answer_for_query(state.get("user_query", ""))).sanitized_answer
            status = "BLOCKED"
        history = state["history_at_start"]
        memory = state["memory_at_start"]
        if state["is_safe"] and status == "PASS":
            history = state.get("chat_history", []) + [{"role": "user", "content": state["user_query"][:_HISTORY_MESSAGE_MAX_CHARS]}]
            for reply in state["human_replies"]:
                history.extend([{"role": "assistant", "content": reply["question"]},
                                {"role": "user", "content": reply["response"]}])
            history.append({"role": "assistant", "content": answer[:_HISTORY_MESSAGE_MAX_CHARS]})
            memory = state["session_memory"]
        max_idx = 0
        for item in state["citations"]:
            idx_val = item.get("index", 0)
            if type(idx_val) is int and idx_val > max_idx:
                max_idx = idx_val
        used_indices = set()
        if max_idx > 0:
            try:
                used_indices = _reference_numbers(answer, max_idx)
            except ValueError:
                used_indices = set()
        citations = []
        for item in state["citations"]:
            if item.get("index") in used_indices or item["label"] in answer:
                citations.append(item)
        retrieved = state.get("retrieved_chunks", [])
        cited_images = _resolve_cited_images(citations, retrieved, status, answer_text=answer)
        enriched_citations = _enrich_citations(citations, retrieved, cited_images, status)
        if state["is_safe"] and status == "PASS":
            candidate = state.get("visualization_candidate")
        else:
            candidate = None
        recent = state.get("recent_visualizations", [])
        if candidate and answer == state["final_answer"]:
            visual = candidate["visualization"]
        else:
            visual = None
        if visual:
            if visual.get("engine") == "mermaid" and "```mermaid" not in answer.casefold():
                mermaid_src = str(visual.get("source") or "").strip()
                if mermaid_src:
                    candidate_with_block = answer + "\n\n```mermaid\n" + mermaid_src + "\n```"
                    rechecked = self.guardrails.guard_output(candidate_with_block)
                    if rechecked.is_safe and rechecked.sanitized_answer and not rechecked.flags:
                        answer = rechecked.sanitized_answer
                        if state["is_safe"] and status == "PASS" and history:
                            history = history[:-1] + [{"role": "assistant", "content": answer[:_HISTORY_MESSAGE_MAX_CHARS]}]
            recent = [candidate, *(item for item in recent if item["visualization"]["id"] != visual["id"])]
        follow_up_questions = []
        if state["is_safe"] and status == "PASS" and answer == state["final_answer"]:
            follow_up_questions = state.get("follow_up_questions", [])
        result_state = {
            **state, "react_turn": {}, "audit_feedback": "", "draft_answer": "", "chat_history": history,
            "session_memory": memory, "audit_status": status, "final_answer": answer, "citations": enriched_citations,
            "sources": list(dict.fromkeys(item["source"] for item in enriched_citations)),
            "images": cited_images,
            "visualization": visual,
            "follow_up_questions": follow_up_questions,
            "recent_visualizations": recent[:MAX_RECENT_VISUALIZATIONS],
            "human_replies": list(state.get("human_replies") or []),
            "output_guard": {"is_safe": result.is_safe, "flags": result.flags},
            "execution_steps": state["execution_steps"] + ["output_guardrail"]
        }
        result_state["memory_status"] = public_memory(result_state)
        result_state.pop("history_at_start")
        result_state.pop("memory_at_start")
        result_state.pop("capabilities", None)
        result_state.pop("interaction_signature", None)
        result_state.pop("approved_scope", None)
        result_state.pop("active_skills", None)
        result_state.pop("visualization_candidate", None)
        result_state.pop("prepared_visualization", None)
        result_state.pop("presentation_arguments_requested", None)
        result_state.pop("visual_revisions", None)
        result_state.pop("review_feedback_history", None)
        return result_state
