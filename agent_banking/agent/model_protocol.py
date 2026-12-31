"""Structured model calls used by planning, delegation, memory and review."""

import json
import time

from jsonschema import Draft202012Validator

from agent_banking.config.settings import settings
from agent_banking.core.chat import CHAT_TRACE_METADATA
from agent_banking.core.cloud_rate_limit import retry_delay
from agent_banking.core.llm_rag_cache import decode_json_response
from agent_banking.core.fallback import ModelFallbackError, is_temporary_error
from agent_banking.core.model_routing import apply_chat_options, ordered_candidates, request_metadata, usage_metadata
from agent_banking.tracing.tracer import trace_span

_AGT_CFG = settings.section("agent")

_CONTEXT_BYTES_DEFAULT = int(_AGT_CFG["context_bytes_default"])
_PROMPT_OVERHEAD_BYTES = int(_AGT_CFG["prompt_overhead_bytes"])
_MAX_STRUCTURED_RESPONSE_CHARS = int(_AGT_CFG["max_structured_response_chars"])
_MAX_REQUEST_ATTEMPTS = int(_AGT_CFG["max_request_attempts"])
_DEFAULT_REQUEST_MAX_TOKENS = int(_AGT_CFG["default_request_max_tokens"])
_DEFAULT_TEMPERATURE = float(_AGT_CFG["default_temperature"])
_RETRY_BACKOFF_CAP_SECONDS = int(_AGT_CFG["retry_backoff_cap_seconds"])
_PACK_WEIGHTS = dict(_AGT_CFG["context_pack_weights"])
_REVIEW_FEEDBACK_MAX_CHARS = int(_AGT_CFG["review_feedback_max_chars"])
_REVIEW_ISSUE_ITEM_MAX_CHARS = int(_AGT_CFG["review_issue_item_max_chars"])
_REVIEW_ISSUE_PROBLEM_MAX_CHARS = int(_AGT_CFG["review_issue_problem_max_chars"])

_JSON_REPAIR_STRICT_PROMPT = settings.prompt("agent.protocol.json_repair_strict")
_JSON_REPAIR_ROUTED_PROMPT = settings.prompt("agent.protocol.json_repair_routed")
_ACTION_FIELDS_PREFIX = settings.prompt("agent.protocol.action_fields_header")


def object_schema(properties: dict, required: list[str]) -> dict:
    """Build a strict JSON Schema object definition forbidding extra properties."""
    return {
        "type": "object", "properties": properties,
        "required": required, "additionalProperties": False
    }


def text_schema(max_length: int) -> dict:
    """Build a non-empty JSON Schema string definition capped at max_length."""
    return {"type": "string", "minLength": 1, "maxLength": max_length}


def action_schema(kind: str, properties: dict, optional: tuple = ()) -> dict:
    """Build a JSON Schema for a tagged agent action with optional fields."""
    return object_schema(
        {"kind": {"const": kind}, **properties},
        ["kind"] + [name for name in properties if name not in optional]
    )


PLAN_ITEM = object_schema({
    "id": {"type": "integer", "minimum": 1, "maximum": 99},
    "task": text_schema(180),
    "status": {"enum": ["pending", "in_progress", "done", "blocked"]},
}, ["id", "task", "status"])

CLAIM = object_schema({
    "claim": text_schema(600),
    "draft_line": {"type": "integer", "minimum": 1, "maximum": 500},
    "source": text_schema(32),
    "quote": text_schema(720),
    "line": {"type": "integer", "minimum": 1, "maximum": 500},
}, ["source"])
CLAIM["allOf"] = [
    {"anyOf": [{"required": ["quote"]}, {"required": ["line"]}]},
    {"anyOf": [{"required": ["claim"]}, {"required": ["draft_line"]}]},
]

COVERAGE = object_schema({
    "item": text_schema(240),
    "status": {"enum": ["answered", "limited", "missing"]},
}, ["item", "status"])

REVIEW_ISSUE = object_schema({
    "item": text_schema(_REVIEW_ISSUE_ITEM_MAX_CHARS),
    "problem": text_schema(_REVIEW_ISSUE_PROBLEM_MAX_CHARS),
    "draft_line": {"type": "integer", "minimum": 1, "maximum": 500},
    "source": text_schema(32),
}, ["item", "problem"])

MAX_FOLLOW_UP_QUESTIONS = 2
MAX_FOLLOW_UP_QUESTION_CHARS = 120

SCHEMAS = {
    "tool": action_schema("tool", {"name": text_schema(100), "arguments": {"type": "object"}}),
    "skill": action_schema("skill", {"name": text_schema(100), "arguments": {"type": "object"}}),
    "inspect_skill": action_schema("inspect_skill", {"name": text_schema(100), "reference": text_schema(240)},
                                   optional=("reference",)),
    "plan": action_schema("plan", {"items": {"type": "array", "items": PLAN_ITEM, "minItems": 1, "maxItems": 8}}),
    "delegate": action_schema("delegate", {"role": text_schema(50), "task": text_schema(600)}),
    "clarify": action_schema("clarify", {
        "question": text_schema(300),
        "options": {"type": "array", "items": text_schema(120), "minItems": 2, "maxItems": 6},
        "multi_select": {"type": "boolean"},
    }, optional=("multi_select",)),
    "confirm": action_schema("confirm", {"proposal": text_schema(480)}),
    "remember": action_schema("remember", {
        "key": text_schema(48), "value": text_schema(300), "category": {"enum": ["preference", "fact", "pending"]}
    }),
    "forget": action_schema("forget", {"key": text_schema(48)}),
    "compact": action_schema("compact", {}),
    "final": action_schema("final", {
        "answer": text_schema(8000), "insufficient_evidence": {"type": "boolean"},
        "follow_up_questions": {"type": "array", "items": text_schema(MAX_FOLLOW_UP_QUESTION_CHARS),
                                "maxItems": MAX_FOLLOW_UP_QUESTIONS},
    }, optional=("insufficient_evidence", "follow_up_questions")),
}
REVIEW_SCHEMA = object_schema(
    {"verdict": {"enum": ["approve", "revise"]}, "feedback": {"type": "string", "maxLength": _REVIEW_FEEDBACK_MAX_CHARS},
     "coverage": {"type": "array", "items": COVERAGE, "maxItems": 16},
     "claims": {"type": "array", "items": CLAIM, "maxItems": 40},
     "issues": {"type": "array", "items": REVIEW_ISSUE, "maxItems": 4},
     "scope_issue": text_schema(_REVIEW_ISSUE_PROBLEM_MAX_CHARS),
     "approved_follow_up_indices": {"type": "array", "maxItems": MAX_FOLLOW_UP_QUESTIONS,
                                    "items": {"type": "integer", "minimum": 1, "maximum": MAX_FOLLOW_UP_QUESTIONS}},
     "visualization_approved": {"type": "boolean"}},
    ["verdict", "feedback", "coverage", "claims"]
)
REVIEW_SCHEMA["if"] = {"properties": {"verdict": {"const": "approve"}}}
REVIEW_SCHEMA["then"] = {"properties": {"coverage": {"minItems": 1}}}
ARTIFACT_REVIEW_SCHEMA = {**REVIEW_SCHEMA, "required": [*REVIEW_SCHEMA["required"], "visualization_approved"]}
SUMMARY_SCHEMA = object_schema({"summary": text_schema(1800)}, ["summary"])


def _coerce_line_int(value):
    """Parse a line index integer from an int or prefixed line string."""
    if type(value) is int:
        return value
    if isinstance(value, str):
        s = value.strip()
        low = s.lower()
        for prefix in ("line ", "dòng ", "dong "):
            if low.startswith(prefix):
                s = s[len(prefix):].strip()
                break
        if len(s) >= 2 and s[0] in ("d", "D", "l", "L") and s[1].isdecimal():
            s = s[1:]
        end = 0
        while end < len(s) and s[end].isdecimal():
            end += 1
        if 1 <= end <= 10 and (end == len(s) or not s[end].isdigit()):
            return int(s[:end])
    return None


def _normalize_review(result):
    """Normalize provider review output into canonical coverage, claims, and issues."""
    # Ignore provider metadata. Preserve required approval fields and grounding checks.
    result = {key: value for key, value in result.items() if key in REVIEW_SCHEMA["properties"]}
    if type(result.get("visualization_approved")) is not bool:
        result.pop("visualization_approved", None)
    approved = result.pop("approved_follow_up_indices", None)
    if isinstance(approved, list):
        result["approved_follow_up_indices"] = sorted({
            index for index in approved if type(index) is int and 1 <= index <= MAX_FOLLOW_UP_QUESTIONS
        })
    scope_issue = result.pop("scope_issue", None)
    if isinstance(scope_issue, str):
        cleaned_scope = scope_issue.strip()
        if cleaned_scope and cleaned_scope.lower().rstrip(".") not in {
            "none", "null", "n/a", "na", "no", "không", "không có",
        }:
            result["scope_issue"] = cleaned_scope[:_REVIEW_ISSUE_PROBLEM_MAX_CHARS]
    if "feedback" in result and result.get("feedback") is None:
        result["feedback"] = ""
    elif isinstance(result.get("feedback"), str):
        result["feedback"] = result["feedback"][:_REVIEW_FEEDBACK_MAX_CHARS]
    if isinstance(result.get("coverage"), dict):
        result["coverage"] = [result["coverage"]]
    coverage = result.get("coverage")
    if isinstance(coverage, list):
        default_status = "answered"
        if result.get("verdict") == "revise":
            default_status = "missing"
        item_synonyms = (
            "requirement", "point", "topic", "criterion", "name", "title", "description",
            "question", "aspect", "part", "sub_question", "task", "request",
            "content", "detail", "field", "label", "issue", "subject", "element", "query",
        )
        status_map = {
            "pass": "answered",
            "ok": "answered",
            "covered": "answered",
            "complete": "answered",
            "completed": "answered",
            "partial": "limited",
            "partially_answered": "limited",
            "fail": "missing",
            "incomplete": "missing",
            "unanswered": "missing",
        }
        clean_cov = []
        for item in coverage:
            if isinstance(item, str):
                stripped = item.strip()
                if stripped:
                    clean_cov.append({"item": stripped[:240], "status": default_status})
                continue
            if isinstance(item, dict):
                normalized_cov = dict(item)
                raw_item = normalized_cov.get("item")
                if not isinstance(raw_item, str) or not raw_item.strip():
                    for alt_key in item_synonyms:
                        alt_val = normalized_cov.get(alt_key)
                        if isinstance(alt_val, str) and alt_val.strip():
                            normalized_cov["item"] = alt_val.strip()
                            break
                raw_item = normalized_cov.get("item")
                if not isinstance(raw_item, str) or not raw_item.strip():
                    for alt_key, alt_val in normalized_cov.items():
                        if alt_key != "status" and isinstance(alt_val, str) and alt_val.strip():
                            normalized_cov["item"] = alt_val.strip()
                            break
                raw_item = normalized_cov.get("item")
                if isinstance(raw_item, str) and not raw_item.strip():
                    continue
                if isinstance(normalized_cov.get("status"), str):
                    st_lower = normalized_cov["status"].strip().lower()
                    if st_lower in status_map:
                        normalized_cov["status"] = status_map[st_lower]
                    elif st_lower in ("answered", "limited", "missing"):
                        normalized_cov["status"] = st_lower
                if normalized_cov.get("item") and (
                    not isinstance(normalized_cov.get("status"), str) or not normalized_cov["status"].strip()
                ):
                    normalized_cov["status"] = default_status
                entry = {}
                for key, value in normalized_cov.items():
                    if key not in COVERAGE["properties"]:
                        continue
                    if key == "item" and isinstance(value, str):
                        entry[key] = value.strip()[:240]
                    else:
                        entry[key] = value
                clean_cov.append(entry)
            else:
                clean_cov.append(item)
        result["coverage"] = clean_cov[:16]
    if result.get("verdict") == "revise":
        result.setdefault("coverage", [])
        result.setdefault("claims", [])
        if isinstance(result["coverage"], list):
            result["coverage"] = [item for item in result["coverage"] if Draft202012Validator(COVERAGE).is_valid(item)]
        # Draft repair uses feedback and issues. A rejected draft needs no claim proof.
        if isinstance(result["claims"], list):
            result["claims"] = []
    issues = result.get("issues")
    if isinstance(issues, list):
        cleaned = []
        for issue in issues:
            if isinstance(issue, dict):
                advice = {key: issue[key][:limit] for key, limit in (("item", _REVIEW_ISSUE_ITEM_MAX_CHARS),
                          ("problem", _REVIEW_ISSUE_PROBLEM_MAX_CHARS)) if isinstance(issue.get(key), str) and issue[key].strip()}
                if len(advice) != 2:
                    continue
                if isinstance(issue.get("source"), str) and 1 <= len(issue["source"]) <= 32:
                    advice["source"] = issue["source"]
                d_line = _coerce_line_int(issue.get("draft_line"))
                if d_line is not None and 1 <= d_line <= 500:
                    advice["draft_line"] = d_line
                cleaned.append(advice)
        result["issues"] = cleaned[:4]
    claims = result.get("claims")
    if isinstance(claims, list):
        clean_claims = []
        for item in claims:
            if isinstance(item, dict):
                copied = dict(item)
                if "quote" not in copied and "line" not in copied:
                    for alt_key in (
                        "evidence", "text", "excerpt", "source_quote",
                        "source_text", "source_excerpt", "snippet", "passage", "evidence_quote",
                    ):
                        alt_val = copied.get(alt_key)
                        if isinstance(alt_val, str) and alt_val.strip():
                            copied["quote"] = alt_val
                            break
                if "line" not in copied:
                    for alt_key in ("source_line", "evidence_line", "line_number", "src_line"):
                        if copied.get(alt_key) is not None:
                            copied["line"] = copied.get(alt_key)
                            break
                if "claim" not in copied and "draft_line" not in copied:
                    for alt_key in (
                        "statement", "draft_excerpt", "assertion",
                        "claim_text", "draft_text", "supported_claim",
                    ):
                        alt_val = copied.get(alt_key)
                        if isinstance(alt_val, str) and alt_val.strip():
                            copied["claim"] = alt_val
                            break
                if "draft_line" not in copied:
                    for alt_key in ("answer_line", "response_line", "d_line"):
                        if copied.get(alt_key) is not None:
                            copied["draft_line"] = copied.get(alt_key)
                            break
                entry = {}
                for key, value in copied.items():
                    if key not in CLAIM["properties"] or value is None:
                        continue
                    if key in ("draft_line", "line"):
                        coerced = _coerce_line_int(value)
                        if coerced is not None and 1 <= coerced <= 500:
                            entry[key] = coerced
                        continue
                    if isinstance(value, str):
                        if not value.strip():
                            continue
                        if key == "source":
                            entry[key] = value.strip()[:32]
                        elif key == "claim":
                            entry[key] = value.strip()[:600]
                        else:
                            entry[key] = value
                    else:
                        entry[key] = value
                clean_claims.append(entry)
            else:
                clean_claims.append(item)
        result["claims"] = clean_claims[:40]
    return result


def pack_context(data: dict, budget: int, *, keep_evidence=False) -> str:
    """Keep complete records and reserve the request, live replies and review draft."""
    def encode(value):
        """Serialize value as compact UTF-8 JSON without NaN or ASCII escaping."""
        return json.dumps(value, ensure_ascii=False, allow_nan=False, separators=(",", ":"))

    sized = tuple(_PACK_WEIGHTS.keys())
    if keep_evidence:
        sized = tuple(key for key in sized if key != "evidence")
    packed = {key: value for key, value in data.items() if key not in sized}
    total = len(encode(packed).encode("utf-8"))
    if total > budget:
        raise ModelFallbackError("agent", [("context", "required input exceeds the context budget")])
    weights = _PACK_WEIGHTS
    available = sum(weights[key] for key in sized if data.get(key))
    for key in sized:
        if key not in data:
            continue
        value = data[key]
        remaining = budget - total - len(key) - 6
        if remaining <= 0:
            continue
        if available and value:
            remaining = remaining * weights[key] // available
            available -= weights[key]
        if len(encode(value).encode("utf-8")) > remaining:
            if isinstance(value, list):
                reverse = key in ("history", "older_messages", "observations")
                if reverse:
                    items = reversed(value)
                else:
                    items = iter(value)
                selected = []
                for item in items:
                    size = len(encode(item).encode("utf-8")) + 1
                    if size <= remaining:
                        selected.append(item)
                        remaining -= size
                if reverse:
                    value = list(reversed(selected))
                else:
                    value = selected
            else:
                continue
        packed[key] = value
        total += len(encode(value).encode("utf-8")) + len(key) + 4
    result = encode(packed)
    if len(result.encode("utf-8")) > budget:
        raise ModelFallbackError("agent", [("context", "input exceeds the context budget")])
    return result


def _repair_minor_json(text: str) -> str:
    """Repair unescaped interior double quotes and trailing commas in JSON objects/arrays without regex."""
    n = len(text)
    escaped_chars = []
    in_str = False
    escape = False
    ws = (" ", "\t", "\r", "\n")
    for idx, ch in enumerate(text):
        if not in_str:
            if ch == '"':
                in_str = True
            escaped_chars.append(ch)
            continue
        if escape:
            escaped_chars.append(ch)
            escape = False
            continue
        if ch == "\\":
            escaped_chars.append(ch)
            escape = True
            continue
        if ch == '"':
            j = idx + 1
            while j < n and text[j] in ws:
                j += 1
            is_closing = False
            if j >= n or text[j] in ("}", "]", ":"):
                is_closing = True
            elif text[j] == ",":
                k = j + 1
                while k < n and text[k] in ws:
                    k += 1
                if k >= n or text[k] in ('"', "{", "[", "}", "]") or text[k].isdigit() or text[k] == "-":
                    is_closing = True
            if is_closing:
                in_str = False
                escaped_chars.append(ch)
            else:
                escaped_chars.append('\\"')
            continue
        escaped_chars.append(ch)

    stage1 = "".join(escaped_chars)
    out = []
    in_str = False
    escape = False
    m = len(stage1)
    for idx, ch in enumerate(stage1):
        if in_str:
            out.append(ch)
            if escape:
                escape = False
            elif ch == "\\":
                escape = True
            elif ch == '"':
                in_str = False
            continue
        if ch == '"':
            in_str = True
            out.append(ch)
            continue
        if ch == ",":
            j = idx + 1
            while j < m and stage1[j] in ws:
                j += 1
            if j < m and stage1[j] in ("}", "]"):
                continue
        out.append(ch)
    return "".join(out)


def _non_retryable(error: Exception) -> Exception:
    """Mark a contract/schema validation error non-retryable without changing its exception type."""
    try:
        setattr(error, "retryable", False)
    except AttributeError:
        pass
    return error


def _parse(text: str) -> dict:
    """Decode a JSON object response, attempting minor quote/comma repairs once."""
    def load(candidate):
        """Decode candidate JSON and verify object shape and readable final answer."""
        result = decode_json_response(candidate)
        if not isinstance(result, dict):
            raise ValueError("Expected a JSON object")
        if result.get("kind") == "final":
            answer = result.get("answer")
            if not isinstance(answer, str) or not any(ch.isalnum() for ch in answer):
                raise ValueError("Final answer must contain readable text")
        return result

    try:
        return load(text)
    except ValueError as error:
        if not isinstance(text, str):
            raise _non_retryable(error)
        repaired = _repair_minor_json(text)
        if repaired != text:
            try:
                return load(repaired)
            except ValueError:
                pass
        raise _non_retryable(error)


def _to_provider_strict_schema(schema: dict) -> dict:
    """Normalize a schema into strict provider-compatible JSON Schema (0% Regex, no ternaries)."""
    drop_keys = {"if", "then", "else", "allOf"}

    def walk(node):
        """Recursively convert object schemas to strict nullable-optional definitions."""
        if isinstance(node, list):
            return [walk(item) for item in node]
        if not isinstance(node, dict):
            return node
        out = {}
        for key, value in node.items():
            if key in drop_keys:
                continue
            out[key] = walk(value)
        if out.get("type") == "object" and isinstance(out.get("properties"), dict):
            req_set = set(out.get("required") or [])
            new_props = {}
            new_req = []
            for prop_key, prop_val in out["properties"].items():
                new_req.append(prop_key)
                if prop_key not in req_set and isinstance(prop_val, dict):
                    copied = dict(prop_val)
                    prop_type = copied.get("type")
                    if isinstance(prop_type, str):
                        copied["type"] = [prop_type, "null"]
                    elif isinstance(prop_type, list) and "null" not in prop_type:
                        copied["type"] = list(prop_type) + ["null"]
                    elif "anyOf" in copied and isinstance(copied["anyOf"], list):
                        copied["anyOf"] = list(copied["anyOf"]) + [{"type": "null"}]
                    elif "enum" in copied or "const" in copied:
                        copied = {"anyOf": [copied, {"type": "null"}]}
                    new_props[prop_key] = copied
                else:
                    new_props[prop_key] = prop_val
            out["properties"] = new_props
            out["required"] = new_req
            out["additionalProperties"] = False
        return out

    return walk(schema)


def _strict_response_format(schemas: list[dict], role: str) -> tuple[dict | None, bool]:
    """Build OpenAI-style strict json_schema response_format; return (format_dict, wrapped)."""
    if not schemas:
        return None, False
    if len(schemas) == 1:
        normalized = _to_provider_strict_schema(schemas[0])
        return {
            "type": "json_schema",
            "json_schema": {
                "name": str(role or "agent").replace(".", "_") + "_response",
                "strict": True,
                "schema": normalized,
            },
        }, False
    variants = [_to_provider_strict_schema(schema) for schema in schemas]
    wrapped_schema = object_schema({"decision": {"anyOf": variants}}, ["decision"])
    return {
        "type": "json_schema",
        "json_schema": {
            "name": str(role or "agent").replace(".", "_") + "_decision",
            "strict": True,
            "schema": wrapped_schema,
        },
    }, True


def _strip_null_optionals(node):
    """Remove null values emitted for nullable optional properties while preserving feedback."""
    if isinstance(node, list):
        return [_strip_null_optionals(item) for item in node]
    if not isinstance(node, dict):
        return node
    cleaned = {}
    for key, value in node.items():
        if value is None and key != "feedback":
            continue
        cleaned[key] = _strip_null_optionals(value)
    return cleaned


class StructuredModel:
    """Wrapper executing schema-validated and routed structured LLM requests."""
    def __init__(self, client, model: str, *, review_client=None):
        """Store the primary client, optional review client, model name, and byte budget."""
        self.client = client
        self.review_client = review_client
        self.model = model
        self.context_bytes = int(settings.env("AGENT_CONTEXT_BYTES", str(_CONTEXT_BYTES_DEFAULT)))

    def request(self, system: str, data: dict, schemas: list[dict], max_tokens=None, *, concise=False,
                role="agent", deep_reason=None, normalize=None) -> dict:
        """Send a structured LLM request with schema validation, normalization, and retries."""
        if max_tokens is None:
            max_tokens = _DEFAULT_REQUEST_MAX_TOKENS
        validators = [Draft202012Validator(schema) for schema in schemas]
        parsed = {}

        def validate(response):
            """Parse, normalize, and validate a model response against allowed schemas."""
            choice = response.choices[0]
            try:
                result = _parse(choice.message.content)
            except ValueError as err:
                if getattr(choice, "finish_reason", None) == "length":
                    raise _non_retryable(ValueError("Structured response reached the token budget")) from None
                raise _non_retryable(err)
            if (
                isinstance(result, dict)
                and isinstance(result.get("decision"), dict)
                and "kind" not in result
                and "verdict" not in result
            ):
                result = result["decision"]
            if isinstance(result, dict):
                result = _strip_null_optionals(result)
            if isinstance(result.get("kind"), str):
                fields = SCHEMAS.get(result["kind"], {}).get("properties")
            else:
                fields = None
            if fields:
                # A provider may add prose fields to an otherwise valid decision.
                # They have no effect on execution and must not enter the checkpoint.
                result = {key: value for key, value in result.items() if key in fields}
            if result.get("kind") == "final":
                questions = result.pop("follow_up_questions", None)
                if isinstance(questions, list):
                    result["follow_up_questions"] = [
                        question.strip() for question in questions
                        if isinstance(question, str) and 1 <= len(question.strip()) <= MAX_FOLLOW_UP_QUESTION_CHARS
                    ][:MAX_FOLLOW_UP_QUESTIONS]
            elif result.get("kind") == "plan" and isinstance(result.get("items"), list):
                trimmed_items = []
                for item in result["items"][:8]:
                    if isinstance(item, dict):
                        fixed = dict(item)
                        if isinstance(fixed.get("task"), str):
                            fixed["task"] = fixed["task"].strip()[:180]
                        trimmed_items.append(fixed)
                    else:
                        trimmed_items.append(item)
                result["items"] = trimmed_items
            elif result.get("kind") == "clarify":
                if isinstance(result.get("question"), str):
                    result["question"] = result["question"].strip()[:300]
                if isinstance(result.get("options"), list):
                    clean_opts = []
                    for opt in result["options"]:
                        if isinstance(opt, str):
                            stripped = opt.strip()[:120]
                            if stripped:
                                clean_opts.append(stripped)
                        else:
                            clean_opts.append(opt)
                    result["options"] = clean_opts[:6]
            elif result.get("kind") == "confirm":
                if isinstance(result.get("proposal"), str):
                    result["proposal"] = result["proposal"].strip()[:480]
            elif result.get("kind") in ("tool", "skill"):
                if result.get("arguments") is None:
                    result["arguments"] = {}
            if any(schema is REVIEW_SCHEMA or schema is ARTIFACT_REVIEW_SCHEMA for schema in schemas):
                result = _normalize_review(result)
            if normalize is not None:
                normalized = normalize(result)
                if isinstance(normalized, dict):
                    result = normalized
            if not any(validator.is_valid(result) for validator in validators):
                issues = []
                for validator in validators:
                    expected = validator.schema.get("properties", {}).get("kind", {}).get("const")
                    if expected is not None and result.get("kind") != expected:
                        continue
                    error = next(validator.iter_errors(result), None)
                    if error is not None:
                        path = ".".join(str(part) for part in error.path)
                        if error.validator == "required":
                            msg_parts = str(error.message).split("'")
                            if len(msg_parts) >= 2 and msg_parts[1]:
                                if path:
                                    path = path + "." + msg_parts[1]
                                else:
                                    path = msg_parts[1]
                        issues.append(str(error.validator) + ":" + path)
                if not issues:
                    raw_kind = result.get("kind")
                    if isinstance(raw_kind, str) and raw_kind.strip():
                        issues.append("unexpected_kind:" + raw_kind.strip()[:40])
                    else:
                        issues.append("missing_kind")
                raise _non_retryable(ValueError("Model output does not match the response schema (" + ",".join(issues[:2]) + ")"))
            if len(json.dumps(result, ensure_ascii=False)) > _MAX_STRUCTURED_RESPONSE_CHARS:
                raise _non_retryable(ValueError("Structured response is too large"))
            parsed.clear()
            parsed.update(result)

        contract = json.dumps(schemas, ensure_ascii=False, separators=(",", ":"))
        strict_rf, strict_wrapped = _strict_response_format(schemas, role)
        if getattr(self.client, "routed", False) is True:
            self._routed_request(
                system, data, contract, max_tokens, validate, role, deep_reason,
                concise=concise, strict_rf=strict_rf, strict_wrapped=strict_wrapped,
            )
            return parsed
        # Account for prompts and schema repair on every attempt; reserve output headroom.
        reserved = len(system.encode("utf-8")) + len(contract.encode("utf-8")) + max_tokens * 4 + _PROMPT_OVERHEAD_BYTES
        input_budget_bytes = max(0, self.context_bytes - reserved)
        payload = pack_context(data, input_budget_bytes, keep_evidence=role == "agent_review")
        base_system = system
        if strict_wrapped and isinstance(candidates := getattr(self.client, "candidates", None), (list, tuple)) and candidates:
            if str(getattr(candidates[0], "json_mode", "auto") or "auto").strip().lower() == "schema":
                base_system = system + '\nWrap the chosen action object under {"decision": ...} matching response_format.'
        messages = [{"role": "system", "content": base_system}, {"role": "user", "content": payload}]
        candidates = getattr(self.client, "candidates", None)
        primary_json_mode = "auto"
        if isinstance(candidates, (list, tuple)) and candidates:
            primary_json_mode = str(getattr(candidates[0], "json_mode", "auto") or "auto").strip().lower()
        review_thinking_rejected = False
        json_mode_rejected = False
        for attempt in range(_MAX_REQUEST_ATTEMPTS):
            options = {}
            keep_review_concise = role == "agent_review" and not review_thinking_rejected
            if concise and (keep_review_concise or role != "agent_review" and attempt < _MAX_REQUEST_ATTEMPTS - 1):
                options["extra_body"] = {"chat_template_kwargs": {"enable_thinking": False}}
            if primary_json_mode == "schema":
                if not json_mode_rejected and isinstance(strict_rf, dict) and attempt < _MAX_REQUEST_ATTEMPTS - 1:
                    options["response_format"] = strict_rf
            elif primary_json_mode == "on":
                if not json_mode_rejected and attempt < _MAX_REQUEST_ATTEMPTS - 1:
                    options["response_format"] = {"type": "json_object"}
            elif primary_json_mode != "off" and attempt == 1:
                options["response_format"] = {"type": "json_object"}
            if deep_reason:
                reason_val = str(deep_reason)
            elif attempt > 0:
                reason_val = "contract_repair"
            else:
                reason_val = "standard"
            msg_bytes = sum(len(str(msg.get("content") or "").encode("utf-8")) for msg in messages)
            pending_meta = {
                "role": role,
                "configured_role": getattr(self.client, "module", role),
                "reason": reason_val,
                "attempt": attempt + 1,
                "input_bytes": msg_bytes,
                "input_budget_bytes": input_budget_bytes,
                "output_tokens_limit": max_tokens,
                "repair": bool(attempt > 0),
            }
            trace_token = CHAT_TRACE_METADATA.set(pending_meta)
            try:
                self.client.create(
                    model=self.model, messages=messages, validate=validate,
                    temperature=_DEFAULT_TEMPERATURE, max_tokens=max_tokens, **options
                )
                return parsed
            except ModelFallbackError as error:
                cause = getattr(error, "last_error", None)
                rejected_mode = bool(options) and getattr(cause, "status_code", None) in (400, 422)
                if rejected_mode and "response_format" in options and primary_json_mode in ("on", "schema"):
                    json_mode_rejected = True
                    messages = [{"role": "system", "content": system}, {"role": "user", "content": payload}]
                if keep_review_concise and rejected_mode and "response_format" not in options:
                    # This request used only the thinking toggle as an optional provider setting.
                    review_thinking_rejected = True
                temporary = is_temporary_error(error)
                if attempt == _MAX_REQUEST_ATTEMPTS - 1 or not (temporary or rejected_mode or isinstance(cause, (ValueError, TypeError))):
                    raise
                if temporary:
                    time.sleep(retry_delay(error, 2 ** (attempt + 1)))
                    continue
                repair_suffix = _JSON_REPAIR_STRICT_PROMPT.replace("{contract}", contract)
                messages = [
                    {"role": "system", "content": system + "\n" + repair_suffix},
                    {"role": "user", "content": payload}
                ]
            finally:
                CHAT_TRACE_METADATA.reset(trace_token)
        raise RuntimeError("Unreachable structured model state")

    def _routed_request(self, system, data, contract, max_tokens, validate, role, deep_reason,
                        *, concise=False, strict_rf=None, strict_wrapped=False):
        """Execute a structured request across prioritized routed model candidates."""
        review = role == "agent_review"
        clients = [self.client]
        if review and self.review_client is not None:
            clients.insert(0, self.review_client)
        routes = [(client, candidate) for client in clients
                  for candidate in ordered_candidates(client.candidates, bool(deep_reason))
                  if candidate.protocol == "chat"]
        failures = []
        last_error = None
        calls = 0
        repair = False
        context_limited = False
        while routes and calls < _MAX_REQUEST_ATTEMPTS:
            client, candidate = routes.pop(0)
            output_tokens = min(max_tokens, candidate.max_output_tokens or max_tokens)
            prompt = system
            if strict_wrapped and candidate.json_mode == "schema" and not repair and isinstance(strict_rf, dict):
                prompt += '\nWrap the chosen action object under {"decision": ...} matching response_format.'
            if repair:
                prompt += "\n" + _JSON_REPAIR_ROUTED_PROMPT.replace("{contract}", contract)
            overhead = max(
                len(prompt.encode("utf-8")),
                len(system.encode("utf-8")) + len(contract.encode("utf-8")),
            ) + _PROMPT_OVERHEAD_BYTES
            budget = self.context_bytes - overhead - output_tokens * 4
            if candidate.context_window:
                # Bound unknown tokenizers conservatively using UTF-8 input bytes while honoring configured context_bytes.
                win_budget = candidate.context_window - overhead - output_tokens
                budget = min(win_budget, budget)
            try:
                packed = pack_context(data, budget, keep_evidence=review)
            except ModelFallbackError:
                context_limited = True
                failures.append((candidate.profile, "context_budget_exceeded"))
                with trace_span("model.route", run_type="chain", role=role, alias=candidate.profile,
                                reason="context_budget_exceeded", input_budget_bytes=budget):
                    pass
                continue
            payload = {"messages": [{"role": "system", "content": prompt}, {"role": "user", "content": packed}],
                       "temperature": _DEFAULT_TEMPERATURE}
            apply_chat_options(
                payload, candidate, output_tokens,
                repair=repair, sdk=True, concise=concise, response_format=strict_rf,
            )
            reason = deep_reason or "standard"
            if last_error is not None:
                if repair:
                    reason = "contract_repair"
                else:
                    reason = "provider_fallback"
            elif context_limited:
                reason = "larger_context"
            elif candidate.profile == "standard" and deep_reason:
                reason = "standard_fallback"
            calls += 1
            with trace_span("model.attempt", run_type="llm", role=role, configured_role=client.module,
                            reason=reason, attempt=calls, input_budget_bytes=budget,
                            input_bytes=len(packed.encode("utf-8")),
                            output_tokens_limit=output_tokens,
                            repair=bool(repair),
                            **request_metadata(payload, candidate)) as details:
                try:
                    client.create(_candidate=candidate, _usage=lambda usage: details.update(usage=usage_metadata(usage)),
                                  validate=validate, **payload)
                    details["result"] = "success"
                    return
                except Exception as error:
                    last_error = error
                    status = getattr(error, "status_code", None)
                    repair = isinstance(error, (ValueError, TypeError)) or status in (400, 422)
                    details.update(result="failed", error_type=type(error).__name__)
                    if type(status) is int:
                        details["http_status"] = status
                    failures.append((candidate.profile, type(error).__name__))
            if calls < _MAX_REQUEST_ATTEMPTS and is_temporary_error(last_error):
                time.sleep(retry_delay(last_error, min(_RETRY_BACKOFF_CAP_SECONDS, 2 ** calls)))
            if repair or is_temporary_error(last_error) or calls < candidate.attempts:
                routes.append((client, candidate))
        error = ModelFallbackError(role, failures or [("configuration", "no eligible model")])
        error.last_error = last_error
        if calls == 0 and context_limited:
            error.category = "context_budget_exceeded"
        raise error from None

    def decide(self, system: str, data: dict, allowed: list[str], max_tokens=None, *, deep_reason=None) -> dict:
        """Prompt the model to pick one allowed action schema and return the parsed dict."""
        if max_tokens is None:
            max_tokens = _DEFAULT_REQUEST_MAX_TOKENS
        # Show the action shapes up front to avoid a repair call for an unknown action shape.
        action_fields = {kind: list(SCHEMAS[kind]["properties"])[1:] for kind in allowed}
        system += "\n" + _ACTION_FIELDS_PREFIX + " " + json.dumps(action_fields, ensure_ascii=False)
        return self.request(system, data, [SCHEMAS[kind] for kind in allowed], max_tokens=max_tokens,
                            concise=True, deep_reason=deep_reason)
