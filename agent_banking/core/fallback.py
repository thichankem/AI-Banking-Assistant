"""Ordered, bounded fallback shared by every model consumer."""
from dataclasses import dataclass, field
import logging
import math
import random
import threading
import time

from httpx import NetworkError, TimeoutException
from openai import APIConnectionError

from agent_banking.core.config.settings import CoreConfig, get_core_messages

logger = logging.getLogger(__name__)

_EP_DEFAULTS = CoreConfig.CORE_MODELS["endpoint_defaults"]
_FALLBACK_CFG = CoreConfig.CORE_FALLBACK
_DEFAULT_RETRY_DELAYS = tuple(_FALLBACK_CFG["retry_delays"])
_TEMP_STATUS_CODES = tuple(_FALLBACK_CFG["temporary_status_codes"])
_PERMANENT_STATUS_CODES = frozenset({400, 401, 403, 404, 422})
_MESSAGES = get_core_messages("fallback", "core_messages.yaml", "CORE_FALLBACK_MESSAGES")

_CB_FAILURE_THRESHOLD = 3
_CB_COOLDOWN_SECONDS = 30.0
_CB_LOCK = threading.Lock()
_CB_STATE: dict[tuple[str, str], dict] = {}


def reset_circuit_breakers() -> None:
    """Clear all recorded endpoint circuit-breaker states (primarily for tests)."""
    with _CB_LOCK:
        _CB_STATE.clear()


def _endpoint_cb_key(candidate) -> tuple[str, str]:
    return (str(getattr(candidate, "url", "") or ""), str(getattr(candidate, "model", "") or ""))


def _is_circuit_open(candidate, now: float) -> bool:
    key = _endpoint_cb_key(candidate)
    with _CB_LOCK:
        entry = _CB_STATE.get(key)
        if not entry:
            return False
        open_until = float(entry.get("open_until") or 0.0)
        if open_until > now:
            return True
        if open_until > 0.0:
            entry["failures"] = 0
            entry["open_until"] = 0.0
        return False


def _record_cb_success(candidate) -> None:
    key = _endpoint_cb_key(candidate)
    with _CB_LOCK:
        _CB_STATE.pop(key, None)


def _record_cb_failure(candidate, error) -> None:
    if not is_temporary_error(error):
        return
    key = _endpoint_cb_key(candidate)
    now = time.monotonic()
    with _CB_LOCK:
        entry = _CB_STATE.get(key)
        if entry is None:
            entry = {"failures": 0, "open_until": 0.0}
            _CB_STATE[key] = entry
        entry["failures"] = int(entry.get("failures") or 0) + 1
        if entry["failures"] >= _CB_FAILURE_THRESHOLD:
            entry["open_until"] = now + _CB_COOLDOWN_SECONDS


@dataclass(frozen=True)
class ModelEndpoint:
    name: str
    model: str
    url: str = field(repr=False)
    api_key: str = field(repr=False)
    timeout: float = _EP_DEFAULTS["timeout"]
    attempts: int = _EP_DEFAULTS["attempts"]
    dimension: int = _EP_DEFAULTS["dimension"]
    token_parameter: str = _EP_DEFAULTS["token_parameter"]
    max_output_tokens: int = _EP_DEFAULTS["max_output_tokens"]
    json_mode: str = _EP_DEFAULTS["json_mode"]
    send_temperature: bool = _EP_DEFAULTS["send_temperature"]
    temperature: float | None = _EP_DEFAULTS["temperature"]
    disable_thinking: bool = _EP_DEFAULTS["disable_thinking"]
    image_detail: str = _EP_DEFAULTS["image_detail"]
    context_window: int = _EP_DEFAULTS["context_window"]
    reasoning_effort: str = _EP_DEFAULTS["reasoning_effort"]
    thinking: bool | None = _EP_DEFAULTS["thinking"]
    profile: str = _EP_DEFAULTS["profile"]
    protocol: str = _EP_DEFAULTS["protocol"]
    image_token_reserve: int = _EP_DEFAULTS["image_token_reserve"]


class ModelFallbackError(RuntimeError):
    """Contains safe diagnostics only, never provider bodies or credentials."""

    def __init__(self, module, failures):
        self.module = module
        self.failures = tuple(failures)
        details = "; ".join(name + ": " + reason for name, reason in failures)
        super().__init__(module + ": all model candidates failed (" + details + ")")


def is_temporary_error(error):
    if isinstance(error, ModelFallbackError):
        error = getattr(error, "last_error", None)
    if isinstance(error, (TimeoutError, ConnectionError, APIConnectionError, NetworkError, TimeoutException)):
        return True
    return getattr(error, "status_code", None) in _TEMP_STATUS_CODES


def run_fallback(module, candidates, operation, retry_delays=None):
    """Restart from highest priority for each request; validate inside operation."""
    if retry_delays is None:
        retry_delays = _DEFAULT_RETRY_DELAYS
    failures = []
    last_error = None
    now = time.monotonic()
    use_cb = len(candidates) >= 2 and any(not _is_circuit_open(cand, now) for cand in candidates)
    for index, candidate in enumerate(candidates, start=1):
        # Use positional labels so a misconfigured name cannot leak a secret.
        label = "candidate " + str(index)
        if not candidate.model or not candidate.url or not candidate.api_key:
            failures.append((label, _MESSAGES["missing_credential"]))
            continue
        if candidate.attempts < 1 or not math.isfinite(candidate.timeout) or candidate.timeout <= 0:
            failures.append((label, _MESSAGES["invalid_limits"]))
            continue
        if use_cb and _is_circuit_open(candidate, now):
            failures.append((label, "circuit_open"))
            continue
        for attempt in range(candidate.attempts):
            try:
                result = operation(candidate)
                _record_cb_success(candidate)
                return result
            except Exception as error:
                last_error = error
                _record_cb_failure(candidate, error)
                reason = type(error).__name__
                status = getattr(error, "status_code", getattr(error, "code", None))
                is_permanent_4xx = False
                if isinstance(status, int):
                    reason += " HTTP " + str(status)
                    is_permanent_4xx = status in _PERMANENT_STATUS_CODES
                elif isinstance(error, ValueError):
                    snippet = " ".join(str(error).split())[:80]
                    if snippet:
                        reason += ": " + snippet
                if attempt + 1 == candidate.attempts or getattr(error, "retryable", True) is False or is_permanent_4xx:
                    failures.append((label, reason))
                    if index < len(candidates):
                        logger.warning("%s %s failed (%s); trying next priority", module, label, reason)
                    else:
                        logger.warning("%s %s failed (%s)", module, label, reason)
                    break
                elif retry_delays:
                    base_delay = float(retry_delays[min(attempt, len(retry_delays) - 1)])
                    jitter = 0.8 + random.random() * 0.4
                    time.sleep(base_delay * jitter)
    if not failures:
        failures.append((_MESSAGES["empty_chain_source"], _MESSAGES["empty_chain"]))
    error = ModelFallbackError(module, failures)
    error.last_error = last_error
    raise error from None
