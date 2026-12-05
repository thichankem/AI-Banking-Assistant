"""Exercise the public A-Bank chat API with isolated virtual conversations."""

import asyncio
from dataclasses import dataclass
from hashlib import sha256
import json
import math
import os
import time
from urllib.parse import urlsplit

import httpx

_DEFAULT = [{
    "name": "tra-cuu",
    "messages": ["Có thể tra biểu phí chuyển tiền ở đâu?"],
}]
_ENDPOINTS = {"chat": "/api/agent/chat", "stream": "/api/agent/stream"}
ERROR_OUTCOMES = {
    "http_error", "rate_limited", "timeout", "transport_error", "invalid_response",
    "incomplete_stream", "application_error",
}


@dataclass(frozen=True)
class Scenario:
    name: str
    messages: tuple[str, ...]


@dataclass
class Attempt:
    outcome: str = "invalid_response"
    elapsed_ms: float = 0.0
    headers_ms: float | None = None
    first_token_ms: float | None = None
    server_ms: float | None = None
    http_status: int | None = None
    application_status: int | None = None


def target(value):
    parsed = urlsplit(value)
    if (
        parsed.scheme not in {"http", "https"} or not parsed.hostname
        or parsed.username is not None or parsed.password is not None
        or parsed.query or parsed.fragment
    ):
        raise ValueError("Base URL phải là HTTP(S), có hostname và không chứa thông tin xác thực")
    _ = parsed.port
    return value.rstrip("/")


def load_scenarios(path):
    raw = _DEFAULT
    if path is not None:
        raw = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(raw, list) or not raw:
        raise ValueError("Kịch bản cần một mảng JSON có ít nhất một mục")
    scenarios = []
    names = set()
    for item in raw:
        if not isinstance(item, dict) or item.keys() != {"name", "messages"}:
            raise ValueError("Mỗi kịch bản cần name và messages")
        name, messages = item["name"], item["messages"]
        if not isinstance(name, str) or not 1 <= len(name) <= 80 or any(ord(char) < 32 for char in name):
            raise ValueError("Tên kịch bản không hợp lệ")
        if name in names:
            raise ValueError("Tên kịch bản cần phân biệt với nhau")
        if not isinstance(messages, list) or not messages or any(
            not isinstance(message, str) or not message.strip() or len(message) > 5000 for message in messages
        ):
            raise ValueError("Mỗi messages cần một hoặc nhiều câu hỏi tối đa 5.000 ký tự")
        names.add(name)
        scenarios.append(Scenario(name, tuple(messages)))
    digest = sha256(json.dumps(raw, ensure_ascii=False, sort_keys=True).encode()).hexdigest()
    return scenarios, digest


def load_credentials(path):
    """Read credential values from the environment. Artifacts record only the auth mode."""
    token = os.environ.get("ABANK_PERF_BEARER_TOKEN")
    username = os.environ.get("ABANK_PERF_USERNAME")
    password = os.environ.get("ABANK_PERF_PASSWORD")
    if path is not None:
        if token or username or password:
            raise ValueError("Chọn --accounts hoặc bộ biến môi trường xác thực")
        raw = json.loads(path.read_text(encoding="utf-8"))
        if not isinstance(raw, list) or not raw:
            raise ValueError("Danh sách tài khoản phải có ít nhất một mục")
        credentials = []
        for item in raw:
            if not isinstance(item, dict) or item.keys() != {"username", "password_env"} or any(
                not isinstance(value, str) or not value.strip() for value in item.values()
            ):
                raise ValueError("Mỗi tài khoản cần username và password_env")
            value = os.environ.get(item["password_env"])
            if not value:
                raise ValueError("Thiếu mật khẩu của một tài khoản trong biến môi trường")
            credentials.append(httpx.BasicAuth(item["username"], value))
        return {}, credentials, "basic_accounts"
    if token:
        if username or password:
            raise ValueError("Chọn Bearer token hoặc xác thực Basic")
        if not token.isascii() or any(char.isspace() for char in token):
            raise ValueError("Bearer token không hợp lệ")
        return {"Authorization": "Bearer " + token}, [None], "bearer"
    if username or password:
        if not username or not password:
            raise ValueError("Xác thực Basic cần cả username và password")
        return {}, [httpx.BasicAuth(username, password)], "basic"
    return {}, [None], "none"


async def _events(response):
    fields = []
    async for line in response.aiter_lines():
        if line == "":
            if fields:
                yield json.loads("\n".join(fields))
                fields.clear()
        else:
            field, _, value = line.partition(":")
            if field == "data":
                fields.append(value.removeprefix(" "))
    if fields:
        yield json.loads("\n".join(fields))


def _finish(result, attempt):
    if not isinstance(result, dict):
        return "invalid_response"
    server_ms = result.get("latency_ms")
    if type(server_ms) in (float, int):
        try:
            if math.isfinite(server_ms) and server_ms >= 0:
                attempt.server_ms = float(server_ms)
        except OverflowError:
            pass
    status = result.get("status")
    audit_status = result.get("audit_status")
    if status == "awaiting_input":
        return "awaiting_input"
    if status == "canceled" or audit_status == "CANCELED":
        return "canceled"
    if audit_status == "BLOCKED" or status == "blocked":
        return "blocked"
    if audit_status == "ERROR" or status == "error":
        return "application_error"
    if status == "completed":
        if isinstance(result.get("answer"), str) or isinstance(result.get("full_answer"), str):
            return "completed"
    return "invalid_response"


async def _read_stream(response, attempt, started):
    async for event in _events(response):
        if not isinstance(event, dict) or not isinstance(event.get("event_type"), str):
            return "invalid_response"
        kind = event["event_type"]
        if kind == "token":
            token = event.get("content")
            if not isinstance(token, str):
                return "invalid_response"
            if token and attempt.first_token_ms is None:
                attempt.first_token_ms = (time.perf_counter() - started) * 1000
        elif kind == "done":
            return _finish(event, attempt)
        elif kind == "awaiting_input":
            return "awaiting_input"
        elif kind == "error":
            code = event.get("status_code")
            if type(code) is int and 100 <= code <= 599:
                attempt.application_status = code
            if code == 429:
                return "rate_limited"
            return "application_error"
    return "incomplete_stream"


async def request(client, mode, payload, auth, timeout, attempt):
    started = time.perf_counter()
    accept = "application/json"
    if mode == "stream":
        accept = "text/event-stream"
    try:
        async with asyncio.timeout(timeout):
            async with client.stream("POST", _ENDPOINTS[mode], json=payload, auth=auth,
                                     headers={"Accept": accept}) as response:
                attempt.headers_ms = (time.perf_counter() - started) * 1000
                attempt.http_status = response.status_code
                media_type = response.headers.get("content-type", "").partition(";")[0].strip().lower()
                if response.status_code == 429:
                    attempt.outcome = "rate_limited"
                elif not response.is_success:
                    attempt.outcome = "http_error"
                elif media_type != accept:
                    attempt.outcome = "invalid_response"
                elif mode == "stream":
                    attempt.outcome = await _read_stream(response, attempt, started)
                else:
                    await response.aread()
                    attempt.outcome = _finish(response.json(), attempt)
    except (TimeoutError, httpx.TimeoutException):
        attempt.outcome = "timeout"
    except httpx.HTTPError:
        attempt.outcome = "transport_error"
    except (UnicodeError, ValueError, RecursionError):
        attempt.outcome = "invalid_response"
    except asyncio.CancelledError:
        attempt.outcome = "interrupted"
        raise
    finally:
        attempt.elapsed_ms = (time.perf_counter() - started) * 1000
