# -*- coding: utf-8 -*-
"""
Chat adapter with ordered fallback and bounded retries.
Complies with 0% Regex Law, Zero Ternary Law.
"""

import atexit
from contextvars import ContextVar
from hashlib import sha256
import threading

import httpx
from openai import APIConnectionError

from agent_banking.config.settings import settings
from agent_banking.core.cloud_rate_limit import acquire_cloud_slot
from agent_banking.core.fallback import run_fallback
from agent_banking.core.model_routing import request_metadata, usage_metadata
from agent_banking.core.models import chain_fingerprint, get_model_chain
from agent_banking.tracing.tracer import trace_span

_CHAT_CFG = settings.get("core.chat")
_DEFAULT_RETRY_DELAYS = tuple(_CHAT_CFG["retry_delays"])
_SDK_MAX_RETRIES = int(_CHAT_CFG["openai_sdk_max_retries"])
_VALID_FINISH_REASONS = tuple([None] + list(_CHAT_CFG["valid_finish_reasons"]))
_MESSAGES = settings.prompt_data("core.messages.chat")
CHAT_TRACE_METADATA = ContextVar("chat_trace_metadata", default=None)


_POOL_LOCK = threading.Lock()
_CLIENT_POOL: dict[tuple, object] = {}
_MAX_POOL_SIZE = 32


def _close_client_quietly(client) -> None:
    """Close an HTTP or SDK client if callable, suppressing close errors."""
    if client is None:
        return
    try:
        close_fn = getattr(client, "close", None)
        if callable(close_fn):
            close_fn()
    except Exception:
        pass


def _close_all_pooled_clients() -> None:
    """Close and clear all thread-local pooled OpenAI clients."""
    with _POOL_LOCK:
        clients = list(_CLIENT_POOL.values())
        _CLIENT_POOL.clear()
    for client in clients:
        _close_client_quietly(client)


atexit.register(_close_all_pooled_clients)


def _evict_pooled_client(pool_key: tuple) -> None:
    """Remove a pooled client by key and close it outside the pool lock."""
    if pool_key is None:
        return
    with _POOL_LOCK:
        client = _CLIENT_POOL.pop(pool_key, None)
    _close_client_quietly(client)


def _get_pooled_openai_client(openai_cls, api_key: str, base_url: str, timeout: float):
    """Return a cached per-thread OpenAI client and pool key, evicting the oldest entry if full."""
    mod = getattr(openai_cls, "__module__", "") or ""
    if not mod.startswith("openai"):
        return None, None
    pool_key = (
        threading.get_ident(),
        sha256(str(api_key).encode("utf-8")).hexdigest(),
        str(base_url),
        float(timeout),
        _SDK_MAX_RETRIES,
    )
    with _POOL_LOCK:
        client = _CLIENT_POOL.get(pool_key)
        if client is not None:
            return pool_key, client
        if len(_CLIENT_POOL) >= _MAX_POOL_SIZE:
            oldest_key = next(iter(_CLIENT_POOL))
            oldest_client = _CLIENT_POOL.pop(oldest_key)
            _close_client_quietly(oldest_client)
        http_client = httpx.Client(
            timeout=timeout,
            limits=httpx.Limits(max_connections=32, max_keepalive_connections=16, keepalive_expiry=20.0),
        )
        client = openai_cls(
            api_key=api_key,
            base_url=base_url,
            timeout=timeout,
            max_retries=_SDK_MAX_RETRIES,
            http_client=http_client,
        )
        _CLIENT_POOL[pool_key] = client
        return pool_key, client


class FallbackChatClient:
    """OpenAI-compatible chat wrapper exposing .chat.completions.create with ordered fallback."""

    def __init__(self, module, primary=None, retry_delays=None, *, routed=False):
        """Resolve the module's model chain, fingerprint, and retry delays."""
        self.module = module
        self.routed = routed
        self.candidates = get_model_chain(module, primary, routed=routed)
        self.fingerprint = chain_fingerprint(module, primary, routed=routed)
        if retry_delays is None:
            self.retry_delays = _DEFAULT_RETRY_DELAYS
        else:
            self.retry_delays = retry_delays
        self.chat = self
        self.completions = self

    def create(self, validate=None, *, _candidate=None, _usage=None, **kwargs):
        """Invoke the chat completion API through fallback candidates with tracing and validation."""
        from openai import OpenAI

        def call(candidate):
            """Execute one completion request against a single candidate and validate its response."""
            payload = dict(kwargs)
            payload["model"] = candidate.model
            acquire_cloud_slot(candidate.model, candidate.url)
            # SDK retries are disabled: the chain owns the complete retry budget.
            pool_key, pooled_client = _get_pooled_openai_client(
                OpenAI,
                candidate.api_key,
                candidate.url,
                candidate.timeout,
            )
            if pooled_client is not None:
                try:
                    response = pooled_client.chat.completions.create(**payload)
                except (APIConnectionError, httpx.NetworkError, httpx.TimeoutException, OSError):
                    _evict_pooled_client(pool_key)
                    raise
            else:
                with OpenAI(
                    api_key=candidate.api_key,
                    base_url=candidate.url,
                    timeout=candidate.timeout,
                    max_retries=_SDK_MAX_RETRIES,
                ) as client:
                    response = client.chat.completions.create(**payload)
            if _usage is not None:
                _usage(getattr(response, "usage", None))
            if not response.choices:
                raise ValueError(_MESSAGES["empty_choices"])
            message = response.choices[0].message
            content_str = message.content
            if not isinstance(content_str, str) or not content_str.strip():
                has_reasoning = False
                if hasattr(message, "reasoning_content"):
                    if isinstance(message.reasoning_content, str):
                        if message.reasoning_content.strip():
                            has_reasoning = True
                if has_reasoning:
                    message.content = message.reasoning_content
                else:
                    raise ValueError(_MESSAGES["empty_answer"])
            if response.choices[0].finish_reason not in _VALID_FINISH_REASONS:
                raise ValueError(_MESSAGES["incomplete_answer"])
            if validate is not None:
                validate(response)
            return response

        if _candidate is not None:
            return call(_candidate)

        trace_meta = CHAT_TRACE_METADATA.get()
        if not isinstance(trace_meta, dict):
            trace_meta = {}

        span_role = str(trace_meta.get("role") or self.module)
        configured_role = str(trace_meta.get("configured_role") or self.module)
        base_reason = str(trace_meta.get("reason") or "legacy_order")
        base_attempt = int(trace_meta.get("attempt") or 1)
        input_bytes = trace_meta.get("input_bytes")
        if input_bytes is None and isinstance(kwargs.get("messages"), list):
            input_bytes = sum(len(str(msg.get("content") or "").encode("utf-8")) for msg in kwargs["messages"])
        input_budget_bytes = trace_meta.get("input_budget_bytes")
        output_tokens_limit = trace_meta.get("output_tokens_limit")
        if output_tokens_limit is None:
            output_tokens_limit = kwargs.get("max_tokens")
            if output_tokens_limit is None:
                output_tokens_limit = kwargs.get("max_completion_tokens")
        is_repair = bool(trace_meta.get("repair", False))
        fallback_attempt_idx = 0

        def legacy_call(candidate):
            """Wrap a single candidate attempt in a traced model.attempt span with error metadata."""
            nonlocal _usage, fallback_attempt_idx
            attempt_num = base_attempt + fallback_attempt_idx
            if fallback_attempt_idx > 0 and base_reason == "standard":
                attempt_reason = "provider_fallback"
            else:
                attempt_reason = base_reason
            fallback_attempt_idx += 1
            span_attrs = {
                "role": span_role,
                "configured_role": configured_role,
                "reason": attempt_reason,
                "attempt": attempt_num,
                "input_bytes": input_bytes,
                "input_budget_bytes": input_budget_bytes,
                "output_tokens_limit": output_tokens_limit,
                "repair": is_repair,
            }
            span_attrs.update(request_metadata(kwargs, candidate))
            with trace_span(
                "model.attempt",
                run_type="llm",
                **span_attrs,
            ) as details:
                _usage = lambda usage: details.update(usage=usage_metadata(usage))
                try:
                    response = call(candidate)
                    details["result"] = "success"
                    return response
                except Exception as error:
                    status = getattr(error, "status_code", None)
                    details.update(
                        result="failed",
                        error_type=type(error).__name__,
                        error_message=settings.mask_text(error)[:240],
                    )
                    if type(status) is int:
                        details["http_status"] = status
                    raise

        return run_fallback(self.module, self.candidates, legacy_call, self.retry_delays)
