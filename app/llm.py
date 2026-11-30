"""Minimal OpenRouter chat client built on the standard library."""
from __future__ import annotations

import http.client
import json
import math
import queue
import socket
import threading
import time
import urllib.error
import urllib.request
from dataclasses import dataclass

from .config import Settings

MAX_RESPONSE_BYTES = 200_000
MAX_CHAT_RESPONSE_BYTES = 1_000_000  # tool calls carry the model's reasoning details back and forth
CHAT_EFFORTS = ("low", "medium", "high")
CHAT_MAX_TOKENS = 1500  # used when the settings object has no agent_max_tokens

HTTP_REASONS = {
    401: "the API key was rejected",
    402: "the OpenRouter account has insufficient credit for this request",
    403: "the request was refused by the AI service",
    404: "the model or endpoint was not found",
    408: "the AI service timed out",
    429: "the AI service rate limit was reached",
}


class LLMError(RuntimeError):
    """A failed model call. The message never contains the key or the raw response."""

    def __init__(self, message: str, kind: str = "model_error", usage: dict | None = None) -> None:
        super().__init__(message)
        self.kind = kind  # "model_error" | "timeout"
        self.usage = usage  # reported by the service for a call that was billed but unusable


TIMED_OUT = "the AI service did not reply in time"
BAD_FORMAT = "the AI response was not in the expected format"


@dataclass(frozen=True)
class ToolCall:
    """One tool the model asked for. The arguments are the raw JSON text it wrote."""

    id: str
    name: str
    arguments: str


@dataclass(frozen=True)
class ChatReply:
    """One model turn."""

    message: dict  # the assistant message exactly as returned, to be sent back unmodified
    content: str
    tool_calls: tuple[ToolCall, ...]
    finish_reason: str
    usage: dict  # prompt_tokens, completion_tokens, reasoning_tokens, cost; None if not reported


def _count(value: object) -> int | None:
    return value if type(value) is int and value >= 0 else None


def _amount(value: object) -> float | None:
    if type(value) not in (int, float):
        return None
    try:
        number = float(value)
    except OverflowError:
        return None
    return number if math.isfinite(number) and number >= 0 else None


def read_usage(raw: object) -> dict:
    """The figures the service reported. Anything missing or malformed is None."""
    usage = raw if isinstance(raw, dict) else {}
    details = usage.get("completion_tokens_details")
    details = details if isinstance(details, dict) else {}
    return {
        "prompt_tokens": _count(usage.get("prompt_tokens")),
        "completion_tokens": _count(usage.get("completion_tokens")),
        "reasoning_tokens": _count(details.get("reasoning_tokens")),
        "cost": _amount(usage.get("cost")),
    }


def _tool_calls(raw: object) -> tuple[ToolCall, ...]:
    """Parse the requested tool calls. Raises ValueError if any of them is unusable."""
    if raw is None:
        return ()
    if not isinstance(raw, list):
        raise ValueError("tool_calls is not a list")
    calls: list[ToolCall] = []
    for item in raw:
        function = item.get("function") if isinstance(item, dict) else None
        if not isinstance(function, dict) or item.get("type", "function") != "function":
            raise ValueError("not a function call")
        call_id, name = item.get("id"), function.get("name")
        arguments = function.get("arguments")
        if arguments is None:
            arguments = "{}"
        if not isinstance(call_id, str) or not call_id or not isinstance(name, str) or not name:
            raise ValueError("a tool call has no id or name")
        if not isinstance(arguments, str):
            raise ValueError("tool arguments are not text")
        calls.append(ToolCall(call_id, name, arguments))
    if len({call.id for call in calls}) != len(calls):
        raise ValueError("repeated tool call id")
    return tuple(calls)


class _NoRedirect(urllib.request.HTTPRedirectHandler):
    """Refuse redirects so the Authorization header cannot be forwarded elsewhere."""

    def redirect_request(self, req, fp, code, msg, headers, newurl):  # noqa: D102
        return None


class OpenRouterClient:
    def __init__(self, settings: Settings) -> None:
        self._settings = settings
        self._opener = urllib.request.build_opener(_NoRedirect)

    @property
    def model(self) -> str:
        return self._settings.model

    def _fetch_within_deadline(
        self, request, limit: float | None = None, max_bytes: int = MAX_RESPONSE_BYTES
    ) -> bytes:
        """Bound the whole call. A socket timeout alone restarts whenever a byte arrives."""
        limit = self._settings.timeout_seconds if limit is None else limit
        deadline = time.monotonic() + limit
        outcome: queue.Queue = queue.Queue(maxsize=1)

        def work() -> None:
            try:
                outcome.put((self._fetch(request, deadline, limit, max_bytes), None))
            except BaseException as error:  # handed to the calling thread
                outcome.put((b"", error))

        threading.Thread(target=work, daemon=True).start()
        try:
            raw, error = outcome.get(timeout=limit)
        except queue.Empty:
            raise LLMError(TIMED_OUT, "timeout") from None
        if error is not None:
            raise error
        return raw

    def _fetch(self, request, deadline: float, limit: float, max_bytes: int) -> bytes:
        received = bytearray()
        try:
            with self._opener.open(request, timeout=limit) as response:
                while len(received) <= max_bytes:
                    if time.monotonic() >= deadline:
                        raise LLMError(TIMED_OUT, "timeout")
                    chunk = response.read1(16384)
                    if not chunk:
                        if response.length:  # closed before the declared length arrived
                            raise LLMError("the AI response was incomplete")
                        break
                    received += chunk
        except urllib.error.HTTPError as error:
            error.close()
            reason = HTTP_REASONS.get(error.code, f"the AI service returned HTTP {error.code}")
            raise LLMError(reason, "timeout" if error.code == 408 else "model_error") from None
        except (socket.timeout, TimeoutError):
            raise LLMError(TIMED_OUT, "timeout") from None
        except http.client.HTTPException:
            raise LLMError("the AI service sent a broken response") from None
        except urllib.error.URLError as error:
            if isinstance(error.reason, (socket.timeout, TimeoutError)):
                raise LLMError(TIMED_OUT, "timeout") from None
            raise LLMError("the AI service could not be reached") from None
        except (OSError, ValueError):
            raise LLMError("the AI service could not be reached") from None
        return bytes(received)

    def complete(self, system: str, user: str) -> str:
        payload = {
            "model": self._settings.model,
            "messages": [
                {"role": "system", "content": system},
                {"role": "user", "content": user},
            ],
            "max_tokens": self._settings.max_tokens,
            "reasoning": {"effort": "none"},
        }
        request = urllib.request.Request(
            f"{self._settings.base_url}/chat/completions",
            data=json.dumps(payload).encode("utf-8"),
            headers={
                "Authorization": f"Bearer {self._settings.api_key}",
                "Content-Type": "application/json",
            },
            method="POST",
        )
        raw = self._fetch_within_deadline(request)
        if len(raw) > MAX_RESPONSE_BYTES:
            raise LLMError("the AI response was too large")
        try:
            choice = json.loads(raw.decode("utf-8"))["choices"][0]
            content = choice["message"]["content"]
        except (ValueError, KeyError, IndexError, TypeError, RecursionError):
            raise LLMError("the AI response was not in the expected format") from None
        if not isinstance(content, str) or not content.strip():
            raise LLMError("the AI response was empty")
        if choice.get("finish_reason") == "length":
            raise LLMError("the AI response was cut off by the length limit")
        return content.strip()

    def chat(
        self, messages: list[dict], tools: list[dict], effort: str = "low", timeout: float | None = None
    ) -> ChatReply:
        """One turn of a tool-using conversation. The caller runs the tools and calls again."""
        limit = self._settings.timeout_seconds
        if timeout is not None:
            limit = min(limit, timeout)
        if not limit > 0:
            raise LLMError(TIMED_OUT, "timeout")
        payload = {
            "model": self._settings.model,
            "messages": messages,
            "max_tokens": getattr(self._settings, "agent_max_tokens", CHAT_MAX_TOKENS),
            "reasoning": {"effort": effort if effort in CHAT_EFFORTS else "low"},
        }
        if tools:
            payload["tools"] = tools
        request = urllib.request.Request(
            f"{self._settings.base_url}/chat/completions",
            data=json.dumps(payload).encode("utf-8"),
            headers={
                "Authorization": f"Bearer {self._settings.api_key}",
                "Content-Type": "application/json",
            },
            method="POST",
        )
        raw = self._fetch_within_deadline(request, limit, MAX_CHAT_RESPONSE_BYTES)
        if len(raw) > MAX_CHAT_RESPONSE_BYTES:
            raise LLMError("the AI response was too large")
        try:
            body = json.loads(raw.decode("utf-8"))
        except (ValueError, RecursionError):
            raise LLMError(BAD_FORMAT) from None
        if not isinstance(body, dict):
            raise LLMError(BAD_FORMAT)
        usage = read_usage(body.get("usage")) if isinstance(body.get("usage"), dict) else None

        def failed(reason: str) -> LLMError:
            return LLMError(reason, usage=usage)

        choices = body.get("choices")
        choice = choices[0] if isinstance(choices, list) and choices else None
        message = choice.get("message") if isinstance(choice, dict) else None
        if not isinstance(message, dict) or message.get("role", "assistant") != "assistant":
            raise failed(BAD_FORMAT)
        finish = choice.get("finish_reason")
        finish = finish if isinstance(finish, str) else ""
        if finish == "length":
            raise failed("the AI response was cut off by the length limit")
        if finish in ("error", "content_filter"):
            raise failed("the AI service did not complete the response")
        content = message.get("content")
        if content is not None and not isinstance(content, str):
            raise failed(BAD_FORMAT)
        try:
            calls = _tool_calls(message.get("tool_calls"))
        except ValueError:
            raise failed(BAD_FORMAT) from None
        content = (content or "").strip()
        if not content and not calls:
            raise failed("the AI response was empty")
        return ChatReply(message, content, calls, finish, usage or read_usage(None))
