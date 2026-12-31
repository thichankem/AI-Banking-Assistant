"""Guarded banking capability execution and deterministic citation checks."""

import json
from types import SimpleNamespace

from jsonschema import Draft202012Validator

from agent_banking.agent.document_context import (
    _format_retrieved_doc_context, _unwrap_doc_dict
)
from agent_banking.config.settings import settings
from agent_banking.core.chat import FallbackChatClient
from agent_banking.core.models import auto_routing_enabled
from agent_banking.core.policy_dates import policy_query_date
from agent_banking.core.search_text import search_key
from agent_banking.guardrails.rag_guardrails import BankingGuardrailManager
from agent_banking.skills.skill_registry import SkillRegistry, mapped_arguments, resolve_skill
from agent_banking.tools.extensions.legal_web_search import MAX_SEARCHES_PER_TURN, TOOL_NAME as LEGAL_WEB_SEARCH_TOOL
from agent_banking.tools.rag_tool import _extract_explicit_doc_codes
from agent_banking.tools.tool_registry import BankingToolRegistry, ONCE_PER_TURN, is_extension, tool_contract, tool_input_schema
from agent_banking.tracing.tracer import trace_span

_AGT_CFG = settings.section("agent")

MAX_EVIDENCE = int(_AGT_CFG["max_evidence"])
FALLBACK_ANSWER = settings.prompt("agent.messages.fallback_answer", "")
FALLBACK_ANSWER_VI = settings.prompt("agent.messages.fallback_answer_vi", "") or FALLBACK_ANSWER

_VI_DIACRITICS = set(
    "ăâđêôơưáàảãạắằẳẵặấầẩẫậéèẻẽẹếềểễệíìỉĩịóòỏõọốồổỗộớờởỡợúùủũụứừửữựýỳỷỹỵ"
)
_VI_UNACCENTED_PHRASES = (
    " cho toi ", " lam sao ", " the nao ", " tai khoan ", " tai khaon ",
    " mo tai khoan ", " gui tiet kiem ", " lai suat ", " ngan hang ",
    " bao nhieu ", " co duoc ", " o dau ", " khi nao ", " cach tao ",
    " cach mo ", " tra cuu ", " kiem tra ", " the tin dung ", " bao hiem ",
    " khoan vay ", " chuyen tien ", " quy trinh ", " bieu phi ",
)


def _looks_vietnamese(text: str) -> bool:
    """Return True if text contains Vietnamese diacritics or common unaccented phrases."""
    lowered = str(text or "").casefold()
    if any(ch in _VI_DIACRITICS for ch in lowered):
        return True
    cleaned_chars = []
    for ch in lowered:
        if ch.isalnum() or ch.isspace():
            cleaned_chars.append(ch)
        else:
            cleaned_chars.append(" ")
    padded = " " + " ".join("".join(cleaned_chars).split()) + " "
    return any(phrase in padded for phrase in _VI_UNACCENTED_PHRASES)


def fallback_answer_for_query(query: str) -> str:
    """Return the localized fallback answer matching the customer's query language."""
    if _looks_vietnamese(query):
        return FALLBACK_ANSWER_VI
    return FALLBACK_ANSWER


def is_fallback_answer(text: str) -> bool:
    """Return True when text matches either the English or Vietnamese fallback answer."""
    stripped = str(text or "").strip()
    return stripped == FALLBACK_ANSWER or stripped == FALLBACK_ANSWER_VI
SIMULATED_TOOLS = set(_AGT_CFG["simulated_tools"])
FINANCIAL_OPERATIONS = {
    op_name: (str(spec["tool"]), dict(spec["arg_mapping"]))
    for op_name, spec in _AGT_CFG["financial_operations"].items()
    if isinstance(spec, dict) and spec.get("tool") and isinstance(spec.get("arg_mapping"), dict)
}

_EVIDENCE_CONTEXT_MAX_CHARS = int(_AGT_CFG["evidence_context_max_chars"])
_EVIDENCE_MERGED_MAX_CHARS = int(_AGT_CFG["evidence_merged_max_chars"])
_SEARCH_TOP_K_MIN = int(_AGT_CFG["search_top_k_min"])
_SEARCH_TOP_K_MAX = int(_AGT_CFG["search_top_k_max"])
_SEARCH_TOP_K_DEFAULT = int(_AGT_CFG["search_top_k_default"])
_SEARCH_CANDIDATE_K_MAX = int(_AGT_CFG["search_candidate_k_max"])
_SEARCH_CANDIDATE_K_DEFAULT = int(_AGT_CFG["search_candidate_k_default"])
_CALCULATION_TOLERANCE_VND = int(_AGT_CFG["calculation_tolerance_vnd"])
_CALCULATION_MAX_VALUE = float(_AGT_CFG["calculation_max_value"])
_MAX_CITATION_DIGITS = int(_AGT_CFG["max_citation_number_digits"])
_INTERNAL_THINKING_TAGS = tuple(_AGT_CFG["internal_thinking_tags"])
_INCIDENT_DEFAULTS = dict(_AGT_CFG["incident_defaults"])
_REACT_MESSAGES = settings.prompt_data("agent.messages.react", {})


def legal_searches_remaining(calls):
    """Return remaining legal web search calls permitted in the current turn."""
    return max(0, MAX_SEARCHES_PER_TURN - sum(call.get("tool") == LEGAL_WEB_SEARCH_TOOL for call in calls))


def _strip_attachment_appendix(text: str) -> str:
    """Return only the customer-authored portion before extracted image OCR context."""
    raw = str(text or "")
    for marker in (
        "[Extracted information from customer attached image:",
        "[Thông tin trích xuất từ ảnh đính kèm của khách hàng:",
    ):
        pos = raw.find(marker)
        if pos >= 0:
            return raw[:pos].strip()
    return raw


def _preserve_explicit_excel_hints(user_query: str, search_query: str) -> str:
    """Preserve explicit sheet name and Excel row numbers omitted by LLM search queries."""
    user_only = _strip_attachment_appendix(user_query)
    if not user_only or not search_query:
        return search_query
    u_key = " " + search_key(user_only) + " "
    q_key = " " + search_key(search_query) + " "
    words = u_key.split()
    missing_rows = []
    for idx, tok in enumerate(words):
        if tok in ("dong", "hang") and idx + 1 < len(words) and words[idx + 1].isascii() and words[idx + 1].isdecimal():
            num = words[idx + 1]
            if f" dong {num} " not in q_key and f" hang {num} " not in q_key and num not in missing_rows:
                missing_rows.append(num)
                if len(missing_rows) >= 2:
                    break
    if not missing_rows:
        return search_query
    extras = []
    low_u = user_only.casefold()
    pos_sh = low_u.find("sheet ")
    if pos_sh >= 0:
        rest = user_only[pos_sh + 6:].lstrip()
        if rest and rest[0] in ("'", '"', "“", "‘"):
            if rest[0] == "“":
                close_q = "”"
            elif rest[0] == "‘":
                close_q = "’"
            else:
                close_q = rest[0]
            end_q = rest.find(close_q, 1)
            if 2 <= end_q <= 42:
                sheet_val = rest[1:end_q].strip()
                sh_key = search_key(sheet_val)
                if sh_key and f" {sh_key} " not in q_key:
                    extras.append(f"sheet {sheet_val}")
    for num in missing_rows:
        extras.append(f"dòng {num}")
    if not extras:
        return search_query
    return search_query.rstrip() + " " + " ".join(extras)


def _preserve_explicit_doc_codes(user_query: str, tool_query: str, search_count: int) -> str:
    """Preserve explicit doc codes from user_query on the first broad or comparison search."""
    if search_count != 0 or not isinstance(user_query, str) or not isinstance(tool_query, str):
        return tool_query
    user_only = _strip_attachment_appendix(user_query).strip()
    cleaned_tool = tool_query.strip()
    if not user_only or not cleaned_tool:
        return tool_query
    user_codes = _extract_explicit_doc_codes(search_key(user_only))
    if not user_codes:
        return tool_query
    tool_codes = _extract_explicit_doc_codes(search_key(cleaned_tool))
    if not tool_codes:
        code_suffix = " ".join(code.upper() for code in user_codes[:3])
        return cleaned_tool + " " + code_suffix
    if len(user_codes) >= 2:
        tool_key = " " + search_key(cleaned_tool) + " "
        is_compare_q = any(
            cue in tool_key
            for cue in (" so sanh ", " thay doi ", " ket hop ", " giua ", " dong thoi ", " va ")
        )
        if is_compare_q:
            missing = [code.upper() for code in user_codes if code not in tool_codes]
            if missing:
                return cleaned_tool + " " + " ".join(missing[:2])
    return tool_query


def verify_calculation(tool_name: str, data: dict, params: dict) -> bool:
    """Cross-check loan amortization or savings profit outputs against formulas."""
    if tool_name == "calculate_loan_amortization":
        keys = ("principal_vnd", "total_interest_vnd", "total_payable_vnd",
                "annual_rate_percent", "first_month_payment_vnd")
        principal = params.get("principal_vnd", params.get("principal"))
    elif tool_name == "calculate_savings_profit":
        keys = ("principal_amount_vnd", "interest_earned_vnd", "total_at_maturity_vnd", "applicable_rate_percent")
        principal = params.get("amount_vnd", params.get("principal"))
    else:
        return True
    result = data.get("calculation_data", data)
    if not isinstance(result, dict) or result.get("status") != "SUCCESS":
        return False
    values = [result.get(key) for key in keys]
    if any(type(value) not in (int, float) or not 0 <= value <= _CALCULATION_MAX_VALUE for value in values):
        return False
    months = result.get("term_months")
    if values[0] != principal or type(months) is not int or months <= 0 or months != params.get("term_months"):
        return False
    monthly_rate = values[3] / 1200
    if tool_name == "calculate_loan_amortization":
        if values[3] != params.get("annual_rate_percent"):
            return False
        expected_interest = principal * monthly_rate * (months + 1) / 2
        if abs(values[4] - principal * (1 / months + monthly_rate)) > _CALCULATION_TOLERANCE_VND:
            return False
    else:
        expected_interest = principal * monthly_rate * months
    # Monetary fields are independently rounded to whole VND.
    return (
        abs(values[1] - expected_interest) <= _CALCULATION_TOLERANCE_VND
        and abs(values[0] + values[1] - values[2]) <= _CALCULATION_TOLERANCE_VND
    )


def _preview_trace_dict(payload, max_chars=300):
    """Build a bounded preview dict of tool inputs or outputs for tracing."""
    if not isinstance(payload, dict):
        return {}
    out = {}
    for k, v in list(payload.items())[:25]:
        if isinstance(v, str):
            if len(v) > max_chars:
                out[k] = v[:max_chars - 3] + "..."
            else:
                out[k] = v
        elif isinstance(v, (int, float, bool)) or v is None:
            out[k] = v
        elif isinstance(v, list):
            out[k] = f"[{len(v)} items]"
        elif isinstance(v, dict):
            out[k] = _preview_trace_dict(v, max_chars=max_chars)
        else:
            text_val = str(v)
            if len(text_val) > max_chars:
                out[k] = text_val[:max_chars - 3] + "..."
            else:
                out[k] = text_val
    return out


def _normalize_citation_markers(answer: str) -> str:
    """Normalize accepted citation bracket prefixes to canonical '[Source '."""
    norm_answer = answer
    for prefix in ("[nguồn ", "[Nguon ", "[nguon ", "[NGUỒN ", "[Nguồn ", "[source ", "[SOURCE "):
        if prefix in norm_answer:
            norm_answer = norm_answer.replace(prefix, "[Source ")
    for colon_prefix in ("[Nguồn: ", "[Nguon: ", "[nguồn: ", "[nguon: ", "[Source: ", "[source: ", "[SOURCE: "):
        if colon_prefix in norm_answer:
            norm_answer = norm_answer.replace(colon_prefix, "[Source ")
    return norm_answer


def _strip_invalid_citation_markers(text: str, evidence_count: int) -> str:
    """Strip out-of-range or malformed citation tags while keeping valid indices."""
    if not text:
        return ""
    norm = _normalize_citation_markers(text)
    if "[Source " not in norm:
        return norm
    chunks = norm.split("[Source ")
    result_parts = [chunks[0]]
    for tail in chunks[1:]:
        label, closing, rest = tail.partition("]")
        if not closing:
            result_parts.append("[Source " + tail)
            continue
        parts = [p.strip() for p in label.replace(";", ",").split(",") if p.strip()]
        valid_numbers = []
        for p in parts:
            tok = p
            if tok.startswith("Source "):
                tok = tok[len("Source "):].strip()
            elif tok.startswith("Nguồn "):
                tok = tok[len("Nguồn "):].strip()
            if " " in tok:
                tok = tok.split()[0].rstrip(":,-")
            if tok.isascii() and tok.isdecimal():
                num = int(tok)
                if 1 <= num <= evidence_count:
                    valid_numbers.append(str(num))
        if valid_numbers:
            result_parts.append(f"[Source {', '.join(valid_numbers)}]" + rest)
        else:
            result_parts.append(rest)
    result = "".join(result_parts)
    while "  " in result:
        result = result.replace("  ", " ")
    result = result.replace(" .", ".").replace(" ,", ",")
    return result.strip()


def _reference_numbers(answer: str, evidence_count: int) -> set[int]:
    """Parse and validate all [Source N] citation indices present in an answer."""
    references = set()
    norm_answer = _normalize_citation_markers(answer)
    if norm_answer.lower().count("[source ") != norm_answer.count("[Source "):
        raise ValueError("Invalid citation marker")
    for tail in norm_answer.split("[Source ")[1:]:
        label, closing, _ = tail.partition("]")
        if not closing:
            raise ValueError("Invalid citation marker")
        parts = [part.strip() for part in label.replace(";", ",").split(",") if part.strip()]
        if not parts:
            raise ValueError("Invalid citation marker")
        for idx, part in enumerate(parts):
            token = part
            if idx > 0 and part.startswith("Source "):
                token = part[len("Source "):].strip()
            elif idx > 0 and part.startswith("Nguồn "):
                token = part[len("Nguồn "):].strip()
            if " " in token:
                token = token.split()[0].rstrip(":,-")
            if not token.isascii() or not token.isdecimal() or len(token) > _MAX_CITATION_DIGITS:
                raise ValueError("Invalid citation marker")
            number = int(token)
            if number < 1 or number > evidence_count or token != str(number):
                raise ValueError("Unknown citation marker")
            references.add(number)
    return references


class BankingReActNodes:
    """Execution nodes for guarded banking tools, skills, retrieval, and citations."""
    def __init__(self, pipeline, config=None):
        """Initialize config, guardrails, tool/skill registries, and fallback chat client."""
        if config is not None:
            self.config = config
        elif getattr(pipeline, "config", None) is not None:
            self.config = pipeline.config
        else:
            self.config = SimpleNamespace(
                HYBRID_CANDIDATE_K=_SEARCH_CANDIDATE_K_DEFAULT,
            )
        self.guardrails = BankingGuardrailManager(embedder=getattr(pipeline, "embedder", None))
        self.tools = BankingToolRegistry(pipeline_instance=pipeline)
        self.skills = SkillRegistry(pipeline_instance=pipeline, config=self.config, tool_registry=self.tools)
        agent_overrides = None
        if config is not None:
            model_name = str(getattr(config, "AGENT_LLM_MODEL", "") or "").strip()
            base_url = str(getattr(config, "AGENT_LLM_BASE_URL", "") or "").strip()
            api_key = str(getattr(config, "AGENT_LLM_API_KEY", "") or "").strip()
            if model_name or base_url or api_key:
                agent_overrides = {
                    "model": model_name,
                    "url": base_url,
                    "api_key": api_key,
                }
        self.client = FallbackChatClient("agent", agent_overrides, routed=auto_routing_enabled())

    def snapshot(self) -> dict:
        """Return a consistent snapshot of currently registered tools and skills."""
        tools = self.tools.snapshot()
        return {"tool": tools, "skill": self.skills.snapshot(tools)}

    def catalog_view(self, snapshot: dict) -> dict:
        """Project registered tool and skill snapshots into prompt-ready summaries."""
        return {
            "tool": {name: tool_contract(spec) for name, spec in snapshot["tool"].items()},
            "skill": {
                name: {"description": spec.get("description", ""), "category": spec.get("category", "GENERAL")}
                for name, spec in snapshot["skill"].items()
            },
        }

    def screen_input(self, query: str) -> dict:
        """Run input guardrails and return sanitized query text or a refusal message."""
        guard = self.guardrails.guard_input(query)
        if guard.is_safe:
            return {"query": guard.sanitized_query, "is_safe": True}
        return {"query": "", "is_safe": False, "refusal": guard.refusal_message or FALLBACK_ANSWER}

    def guard_artifact(self, text: str) -> str:
        """Check model-generated or externally supplied text before it crosses a trust boundary."""
        text = text.strip()
        lowered = text.lower()
        if any(marker in lowered for marker in _INTERNAL_THINKING_TAGS):
            return ""
        leak, _, _ = self.guardrails._check_auth_leak(lowered)
        if leak or not self.guardrails.indirect_guardrail.scan_text(text)["is_safe"]:
            return ""
        return self.guardrails._mask_pii(text)

    def guard_payload(self, value):
        """Recursively run guard_artifact on strings inside a JSON-like payload."""
        if isinstance(value, str):
            guarded = self.guard_artifact(value)
            if value.strip() and not guarded:
                raise ValueError("Unsafe text")
            return guarded
        if isinstance(value, dict):
            return {key: self.guard_payload(item) for key, item in value.items()}
        if isinstance(value, list):
            return [self.guard_payload(item) for item in value]
        return value

    def input_guardrail(self, state: dict) -> dict:
        """Initialize per-turn state after screening the incoming user query."""
        query = str(state.get("user_query") or state.get("query") or "").strip()
        screened = state.get("screened_input")
        if screened is None or screened["is_safe"]:
            screened = self.screen_input(query)
        state = {
            **state,
            "input_guard": {"is_safe": screened["is_safe"]},
            "is_safe": screened["is_safe"],
            "user_query": screened["query"],
            "intent": "ROUTING",
            "last_action": None,
            "retry_count": 0,
            "search_count": 0,
            "hallucination_retries": 0,
            "retrieved_chunks": [],
            "tool_outputs": [],
            "citations": [],
            "sources": [],
            "final_answer": "",
            "audit_status": "PENDING",
            "audit_feedback": "",
            "review_feedback_history": [],
            "execution_steps": ["input_guardrail"],
            "react_turn": {"observations": [], "attempts": [], "evidence": [], "decision": {}}
        }
        state.pop("screened_input", None)
        state.pop("query", None)
        if not screened["is_safe"]:
            state.update(intent="REFUSAL", final_answer=screened["refusal"], audit_status="BLOCKED")
        elif "capabilities" not in state:
            state["capabilities"] = self.snapshot()
        return state

    def _schema_error(self, schema: dict, params: dict) -> str:
        """Validate params against a strict schema and return a user-facing error message."""
        schema = {**schema, "additionalProperties": False}
        error = next(Draft202012Validator(schema).iter_errors(params), None)
        if error is None:
            return ""
        if error.validator == "required":
            missing = [key for key in error.validator_value if key not in params]
            return _REACT_MESSAGES.get("missing_required_params_prefix", "") + ", ".join(missing)
        path = ".".join(str(part) for part in error.path)
        return _REACT_MESSAGES.get("invalid_params_prefix", "") + (path or "arguments")

    def _guard_tool(self, name: str, params: dict, tools: dict) -> tuple[dict, str]:
        """Validate tool existence, schema, search bounds, and tool safety guardrails."""
        spec = tools.get(name)
        if spec is None:
            return {}, _REACT_MESSAGES.get("tool_not_registered", "")
        error = self._schema_error(tool_input_schema(spec), params)
        if error:
            return {}, error
        if name == "search_banking_knowledge":
            if not params["query"].strip() or not _SEARCH_TOP_K_MIN <= params.get("top_k", _SEARCH_TOP_K_DEFAULT) <= _SEARCH_TOP_K_MAX:
                return {}, _REACT_MESSAGES.get("invalid_search_params", "")
        result = self.guardrails.guard_tool_call(name, params, registered_readonly=is_extension(spec))
        if not result["is_safe"]:
            return {}, result["error_message"]
        return result["sanitized_params"], ""

    def _prepare_skill(self, spec: dict, params: dict, evidence: list, tools: dict) -> tuple[dict, str, str]:
        """Validate skill arguments and map them to the backing tool or engine inputs."""
        error = self._schema_error(spec["parameters_schema"], params)
        if error:
            return {}, "", error
        execution = spec["execution"]
        mode = execution.get("type")
        if mode == "guidance":
            return {}, "", _REACT_MESSAGES.get("skill_guidance_only", "")
        if mode == "registered_tool":
            target = execution["tool"]
            if target in ONCE_PER_TURN:
                return {}, "", _REACT_MESSAGES.get("skill_must_be_readonly", "")
            guarded, error = self._guard_tool(target, mapped_arguments(execution, params), tools)
            return guarded, target, error
        if mode == "rag_pipeline":
            query = params.get("query", "")
            top_k = params.get("top_k", _SEARCH_TOP_K_DEFAULT)
            candidate_k = params.get(
                "candidate_k",
                max(top_k, getattr(self.config, "HYBRID_CANDIDATE_K", _SEARCH_CANDIDATE_K_DEFAULT)),
            )
            if (
                not query.strip()
                or not _SEARCH_TOP_K_MIN <= top_k <= _SEARCH_TOP_K_MAX
                or not top_k <= candidate_k <= _SEARCH_CANDIDATE_K_MAX
            ):
                return {}, "", _REACT_MESSAGES.get("invalid_rag_skill_params", "")
            search = {key: value for key, value in params.items() if key != "candidate_k"}
            search.update(query=query, top_k=top_k)
            guarded, error = self._guard_tool("search_banking_knowledge", search, tools)
            return {**guarded, "candidate_k": candidate_k}, "", error
        if mode == "fact_checker_engine":
            if not evidence:
                return {}, "", _REACT_MESSAGES.get("fact_check_needs_evidence", "")
            if params.get("check_type") == "grade_documents":
                required = "query"
            else:
                required = "draft_answer"
            if not params.get(required, "").strip():
                return {}, "", _REACT_MESSAGES.get("missing_required_params_prefix", "") + required
            return {**params, "documents": [entry["chunk"] for entry in evidence]}, "", ""
        if mode == "incident_dispatcher":
            if params.get("card_number"):
                return {}, "", _REACT_MESSAGES.get("incident_forbids_card", "")
            request = {
                "customer_name": params.get("user_contact", _INCIDENT_DEFAULTS.get("customer_name", "")),
                "issue_type": params.get("issue_type", _INCIDENT_DEFAULTS.get("issue_type", "")),
                "description": params.get("details", ""),
                "priority": params.get("urgency", _INCIDENT_DEFAULTS.get("urgency", "")).replace("CRITICAL", "URGENT")
            }
            guarded, error = self._guard_tool("create_support_ticket", request, tools)
            if error:
                return {}, "", error
            return {
                "user_contact": guarded["customer_name"], "issue_type": guarded["issue_type"],
                "details": guarded["description"], "urgency": guarded["priority"].replace("URGENT", "CRITICAL")
            }, "create_support_ticket", ""
        if mode == "financial_dispatcher":
            operation = FINANCIAL_OPERATIONS.get(params.get("operation"))
            if operation is None:
                return {}, "", _REACT_MESSAGES.get("financial_needs_operation", "")
            tool_name, mapping = operation
        elif mode == "tool_call":
            tool_name, mapping = execution["function"], execution.get("arg_mapping", {})
        else:
            return {}, "", _REACT_MESSAGES.get("skill_unsupported_execution", "")

        request = {key: params[source] for key, source in mapping.items() if source in params}
        guarded, error = self._guard_tool(tool_name, request, tools)
        skill_params = {mapping[key]: value for key, value in guarded.items() if key in mapping}
        if "operation" in params:
            skill_params["operation"] = params["operation"]
        return skill_params, tool_name, error

    def _observe_retrieval(self, data: dict, evidence: list) -> dict:
        """Guard retrieved chunks, deduplicate turn evidence, and summarize Excel lookups."""
        previous_count = len(evidence)
        chunks = data.get("documents") or data.get("chunks", [])
        related = data.get("related_documents") or []
        safe_chunks, blocked_count, _ = self.guardrails.guard_retrieved_chunks([*chunks, *related])
        references = []
        anchors = set()
        default_source = _REACT_MESSAGES.get("default_source_name", "")
        for chunk in safe_chunks:
            record = _unwrap_doc_dict(chunk)
            context_for = record.get("context_for")
            source = str(record.get("source") or default_source)
            if context_for and (source, context_for) not in anchors:
                continue
            context = _format_retrieved_doc_context(record, max_chars=_EVIDENCE_CONTEXT_MAX_CHARS, query=data.get("query", ""))
            if not context:
                continue
            meta = record.get("business_metadata") or {}
            temporal = meta.get("temporal") or {}
            identity = (source, record.get("chunk_id"), meta.get("document_version"),
                        meta.get("publication_revision") or record.get("content", ""))
            if temporal:
                identity += (temporal.get("as_of"), temporal.get("status"))
            entry = next((item for item in evidence if tuple(item["identity"]) == identity), None)
            if entry is None:
                if len(evidence) >= MAX_EVIDENCE:
                    continue
                entry = {
                    "identity": identity, "chunk": record, "context": context,
                    "index": len(evidence) + 1, "source": source
                }
                evidence.append(entry)
            elif context not in entry["context"] and len(entry["context"]) + len(context) <= _EVIDENCE_MERGED_MAX_CHARS:
                entry = {**entry, "context": entry["context"] + "\n\n" + context}
                evidence[entry["index"] - 1] = entry
            if not context_for:
                anchors.add((source, record.get("chunk_id")))
            reference = {"label": f"[Source {entry['index']}]", "text": entry["context"]}
            if meta.get("excel_table_id"):
                reference["excel_table_id"] = meta["excel_table_id"]
                raw_td = record.get("table_data")
                if isinstance(raw_td, dict):
                    table = raw_td.get("excel")
                else:
                    table = None
                if table:
                    reference["excel_columns"] = table["columns"]
            if type(record.get("source_offset")) is int:
                reference["source_offset"] = record["source_offset"]
            references.append(reference)
        result = {"documents": references, "blocked_count": blocked_count,
                  "new_evidence": len(evidence) - previous_count}
        if (
            not references
            and data.get("status") == "no_results"
            and data.get("excel_match_count") == 0
            and data.get("excel_checked_source")
            and len(evidence) < MAX_EVIDENCE
        ):
            chk_src = str(data["excel_checked_source"])
            chk_sheet = str(data.get("excel_checked_sheet") or "")
            total_rows = int(data.get("excel_total_rows") or 0)
            sheet_lbl = ""
            if chk_sheet:
                sheet_lbl = f" | Sheet {chk_sheet}"
            verify_ctx = settings.prompt(
                "agent.react.excel_lookup_prefix",
                chk_src=chk_src,
                sheet_lbl=sheet_lbl,
                total_rows=total_rows,
            )
            verify_id = (chk_src, f"excel-zero:{chk_sheet}:{total_rows}", "", verify_ctx)
            entry = next((item for item in evidence if tuple(item["identity"]) == verify_id), None)
            if entry is None:
                entry = {
                    "identity": verify_id,
                    "chunk": {
                        "chunk_id": f"excel-zero-{chk_sheet}",
                        "source": chk_src,
                        "chunk_type": "table",
                        "section_title": chk_sheet,
                        "breadcrumb": chk_sheet,
                        "content": verify_ctx,
                        "business_metadata": {"document_name": chk_src},
                    },
                    "context": verify_ctx,
                    "index": len(evidence) + 1,
                    "source": chk_src,
                }
                evidence.append(entry)
            references.append({"label": f"[Source {entry['index']}]", "text": entry["context"]})
            result["new_evidence"] = len(evidence) - previous_count
        if isinstance(data.get("retrieval_quality"), dict):
            result["retrieval_quality"] = data["retrieval_quality"]
        if "status" in data:
            result["status"] = data["status"]
        if data.get("excel_match_count") is not None or str(data.get("status", "")).startswith("excel_"):
            result.update({key: data[key] for key in ("status", "excel_columns", "excel_units", "excel_match_count",
                                                    "excel_summary", "excel_unverified_row_count", "next_offset")
                           if key in data})
        return result

    def act(self, state: dict) -> dict:
        """Guard, execute, trace, and record a selected tool or skill action."""
        turn = state["react_turn"]
        decision = turn["decision"]
        kind, name, params = decision["kind"], decision["name"], decision["arguments"]
        evidence = list(turn["evidence"])
        attempts = list(turn["attempts"])
        snapshot = state["capabilities"]
        tools = snapshot["tool"]
        if kind == "skill":
            definition = resolve_skill(snapshot["skill"], name)
        else:
            definition = tools.get(name)
        tool_name = name
        error = ""
        try:
            params = self.guard_payload(params)
        except ValueError:
            error = _REACT_MESSAGES.get("guardrail_rejected_params", "")
        if definition is None:
            error = _REACT_MESSAGES.get("action_not_registered", "")
            name = "unknown"
        elif not error and kind == "skill":
            params, tool_name, error = self._prepare_skill(definition, params, evidence, tools)
        elif not error:
            params, error = self._guard_tool(name, params, tools)
        knowledge_search = tool_name == "search_banking_knowledge"
        if kind == "skill" and definition and definition["execution"]["type"] == "rag_pipeline":
            knowledge_search = True
        dated_search = knowledge_search or tool_name == LEGAL_WEB_SEARCH_TOOL
        if not error and dated_search and "as_of" not in params and not (params.get("excel") or {}).get("as_of"):
            user_text_only = _strip_attachment_appendix(state.get("user_query", ""))
            try:
                requested_date, _ = policy_query_date(user_text_only)
            except ValueError:
                requested_date = None
            if requested_date is None and state.get("human_replies"):
                reply_text = " ".join(
                    str(item.get("response") or "") for item in state["human_replies"]
                    if isinstance(item, dict)
                ).strip()
                if reply_text:
                    try:
                        requested_date, _ = policy_query_date(reply_text)
                    except ValueError:
                        requested_date = None
            if requested_date is not None:
                params = {**params, "as_of": requested_date.isoformat()}
        if (
            not error
            and knowledge_search
            and isinstance(params.get("query"), str)
            and not params.get("excel")
            and params.get("offset") is None
            and params.get("page") is None
        ):
            enriched_q = _preserve_explicit_excel_hints(state.get("user_query", ""), params["query"])
            if enriched_q != params["query"]:
                params = {**params, "query": enriched_q}
            if not params.get("source"):
                code_enriched_q = _preserve_explicit_doc_codes(
                    state.get("user_query", ""),
                    params["query"],
                    int(state.get("search_count") or 0),
                )
                if code_enriched_q != params["query"]:
                    params = {**params, "query": code_enriched_q}
        key = ""
        read_fingerprint = None
        calls = list(state.get("tool_outputs", []))
        if not error and tool_name == LEGAL_WEB_SEARCH_TOOL and not legal_searches_remaining(calls):
            error = _REACT_MESSAGES.get("legal_search_limit") or "Legal search limit reached for this turn."
        if not error and state.get("worker") and tool_name in ONCE_PER_TURN:
            error = _REACT_MESSAGES.get("worker_readonly_only", "")
        if not error:
            if tool_name in ONCE_PER_TURN:
                key = tool_name
            else:
                # Fact-checking documents come from state and need not be stored twice.
                fingerprint_input = {k: v for k, v in params.items() if k != "documents"}
                if tool_name == LEGAL_WEB_SEARCH_TOOL:
                    fingerprint_input["query"] = search_key(params["query"])
                if knowledge_search and params.get("offset") is not None and params.get("source"):
                    fingerprint_input.pop("query", None)
                    raw_src = str(params["source"]).strip().replace("\\", "/").casefold()
                    fingerprint_input["source"] = raw_src
                    read_fingerprint = fingerprint_input
                if kind == "skill" and name.replace("_", "-") == "fact-checking-audit":
                    fingerprint_input["evidence_count"] = len(evidence)
                if kind == "skill":
                    identity = definition["skill_id"]
                else:
                    identity = name
                key = kind + ":" + identity + ":" + json.dumps(fingerprint_input, ensure_ascii=False, sort_keys=True)
            if key in attempts:
                if kind == "tool" and name == "search_banking_knowledge" and params.get("offset") is not None:
                    error = _REACT_MESSAGES.get("offset_already_read_template", "").replace(
                        "{offset}", str(params.get("offset"))
                    )
                else:
                    error = _REACT_MESSAGES.get("action_already_executed", "")

        observation = {"kind": kind, "name": name, "status": "ERROR", "error": error}
        if error:
            observation["error_code"] = "invalid_action"
        intent = state["intent"]
        searches = state.get("search_count", 0)
        if not error:
            attempts.append(key)
            web_search = tool_name == LEGAL_WEB_SEARCH_TOOL
            retrieval = web_search or tool_name == "search_banking_knowledge"
            if kind == "skill" and definition["execution"]["type"] == "rag_pipeline":
                retrieval = True
            execution = self.tools.execute_tool
            arguments = (tool_name, params)
            kwargs = {}
            if kind == "tool" or definition["execution"]["type"] == "registered_tool":
                kwargs["definition"] = tools[tool_name]
            else:
                execution = self.skills.get_skill(name, definition=definition).execute
                arguments = (params,)
            with trace_span(
                f"{kind}.{name}",
                run_type="tool",
                kind=kind,
                action_name=name,
                tool_name=tool_name,
                params=_preview_trace_dict(params, max_chars=300),
            ) as span_details:
                result = execution(*arguments, **kwargs)
                retried = False
                elapsed = result.get("latency_ms", 0.0)
                if result.get("temporary") is True and tool_name not in ONCE_PER_TURN:
                    result = execution(*arguments, **kwargs)
                    elapsed += result.get("latency_ms", 0.0)
                    retried = True
                data = result.get("data")
                web_details = {}
                if web_search and isinstance(data, dict):
                    web_details = {key: data[key] for key in ("provider", "providers", "attempts") if key in data}
                    web_details["web_evidence_status"] = data.get("status")
                if result.get("status") == "SUCCESS" and isinstance(data, dict) and str(data.get("status", "")).lower() not in ("failed", "error"):
                    observation = {"kind": kind, "name": name, "status": "SUCCESS"}
                    simulated = tool_name in SIMULATED_TOOLS or data.get("simulation") is True
                    documents = data.get("documents") or data.get("chunks")
                    if isinstance(documents, list) and documents and all(_unwrap_doc_dict(item).get("content") for item in documents):
                        retrieval = True
                    if retrieval:
                        observation["retrieval"] = True
                        if knowledge_search:
                            observation["knowledge_search"] = True
                        if read_fingerprint is not None:
                            primary_sources = {str(_unwrap_doc_dict(doc).get("source") or "") for doc in (documents or [])}
                            if len(primary_sources) == 1 and (resolved := next(iter(primary_sources))):
                                resolved = resolved.replace("\\", "/").casefold()
                                canonical = {**read_fingerprint, "source": resolved}
                                canonical_key = kind + ":" + identity + ":" + json.dumps(
                                    canonical, ensure_ascii=False, sort_keys=True)
                                if canonical_key not in attempts:
                                    attempts.append(canonical_key)
                        data = self._observe_retrieval({**data, "query": params.get("query", "")}, evidence)
                        data.update(web_details)
                        searches += 1
                        intent = "RAG_SEARCH"
                    elif intent != "RAG_SEARCH":
                        intent = "BANKING_ACTION"
                    if simulated:
                        observation["simulation"] = True
                    if retrieval:
                        observation["data"] = data
                        if not data["documents"]:
                            code = data.get("retrieval_quality", {}).get("source_status")
                            if not code and data.get("status") not in {None, "success", "no_results"}:
                                code = data["status"]
                            code = code or "insufficient_evidence"
                            observation.update(status="ERROR", error_code=code,
                                               error=_REACT_MESSAGES.get(code, _REACT_MESSAGES.get("insufficient_evidence", "")))
                    elif not verify_calculation(tool_name, data, params):
                        observation.update(status="ERROR", error_code="verification_failed",
                                           error=_REACT_MESSAGES.get("calculation_verification_failed", ""))
                    else:
                        try:
                            observation["data"] = self.guard_payload(data)
                        except ValueError:
                            observation.update(status="ERROR", error_code="unsafe_result",
                                               error=_REACT_MESSAGES.get("unsafe_result", ""))
                else:
                    observation["error"] = _REACT_MESSAGES.get("tool_failed", "")
                    observation["error_code"] = "tool_failed"
                    if result.get("error") == "ToolInputError":
                        observation.update(error_code="invalid_action", error=_REACT_MESSAGES.get("tool_input_error", ""))
                    elif result.get("error") == "ToolOutputError":
                        observation.update(error_code="invalid_tool_output", error=_REACT_MESSAGES.get("tool_output_error", ""))
                    elif result.get("temporary") is True:
                        observation["error_code"] = "temporary_failure"

                docs_count = None
                out_keys = []
                out_preview = None
                obs_data = observation.get("data")
                if observation.get("retrieval") and isinstance(obs_data, dict):
                    docs_val = obs_data.get("documents")
                    if isinstance(docs_val, list):
                        docs_count = len(docs_val)
                elif isinstance(obs_data, dict):
                    out_keys = list(obs_data.keys())[:20]
                    out_preview = _preview_trace_dict(obs_data, max_chars=240)

                span_details.update(
                    status=observation["status"],
                    error_code=observation.get("error_code"),
                    retried=retried,
                    latency_ms=elapsed,
                    simulation=bool(observation.get("simulation", False)),
                    retrieval=bool(observation.get("retrieval", False)),
                    documents_count=docs_count,
                    output_keys=out_keys,
                    output_preview=out_preview,
                    **web_details,
                )

            if retried:
                observation["retried"] = True

            if retrieval and isinstance(params.get("query"), str):
                observation["query_used"] = params["query"]

            call_entry = {
                "kind": kind, "tool": name, "status": observation["status"],
                "latency_ms": elapsed,
                "simulation": observation.get("simulation", False),
                **web_details,
            }
            if not retrieval and observation["status"] == "SUCCESS" and isinstance(obs_data, dict):
                call_entry["output_preview"] = _preview_trace_dict(obs_data, max_chars=240)
            calls.append(call_entry)
            if retried:
                calls[-1]["retried"] = True
        return {
            **state, "intent": intent, "tool_outputs": calls,
            "search_count": searches, "retry_count": max(0, searches - 1),
            "retrieved_chunks": [entry["chunk"] for entry in evidence],
            "react_turn": {**turn, "attempts": attempts, "evidence": evidence,
                           "observations": turn["observations"] + [observation]},
            "last_action": {"kind": kind, "name": name, "status": observation["status"]},
            "execution_steps": state["execution_steps"] + [f"react_action: {kind} {name} ({observation['status']})"]
        }

    def validate_citations(self, decision: dict, evidence: list) -> list:
        """Verify answer citation indices, temporal tags, and legal grounding metadata."""
        draft = decision["answer"]
        used = _reference_numbers(draft, len(evidence))
        if evidence and not used and not decision.get("insufficient_evidence"):
            raise ValueError("Missing citation")
        documents = [evidence[index - 1]["chunk"] for index in sorted(used)]
        if documents:
            temporal = [(doc.get("business_metadata") or {}).get("temporal") or {} for doc in documents]
            if any(item.get("requested_date") and item.get("status") in {
                       "reference_only", "conflict", "order_unknown", "latest_available"}
                   for item in temporal) and not decision.get("insufficient_evidence"):
                raise ValueError("Dated reference passages require insufficient_evidence and a reference-only answer")
            grounding = self.guardrails.verify_citation_grounding(draft, documents)
            if grounding["unsupported_citations"]:
                raise ValueError("Unsupported legal citation")

        citations = []
        for index in sorted(used):
            entry = evidence[index - 1]
            chunk = entry["chunk"]
            meta = chunk.get("business_metadata") or {}
            citations.append({
                "index": index, "label": f"[Source {index}]", "source": entry["source"],
                "chunk_id": chunk.get("chunk_id", ""), "breadcrumb": chunk.get("breadcrumb", ""),
                "section_title": chunk.get("section_title", ""),
                "document_version": meta.get("document_version") or (meta.get("policy_revision") or {}).get("document_version", ""),
                **{key: meta[key] for key in ("temporal", "graph_link") if key in meta},
            })
        return citations
