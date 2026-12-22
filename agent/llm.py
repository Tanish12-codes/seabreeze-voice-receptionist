"""Streaming chat client for Groq, with an automatic switch to a backup model."""
import logging
import time
from dataclasses import dataclass
from functools import lru_cache
from typing import Any, AsyncIterator, Union

import groq
import httpx

from config import settings

log = logging.getLogger(__name__)


@dataclass
class ToolCall:
    id: str
    name: str
    arguments: str  # raw JSON from the model


Chunk = Union[str, list[ToolCall]]  # streamed text, or (last) the tools the model wants


class LLMError(Exception):
    pass


class GroqLLM:
    def __init__(self) -> None:
        self.models = [settings.llm_model]
        if settings.llm_fallback_model and settings.llm_fallback_model != settings.llm_model:
            self.models.append(settings.llm_fallback_model)
        self.model = self.models[0]  # the model that answered last
        self._resting: dict[str, float] = {}  # rate-limited model -> when to try it again
        # Idle connections close after 5 s by default, less than a normal gap between turns.
        limits = httpx.Limits(max_connections=20, max_keepalive_connections=5, keepalive_expiry=120)
        self._client = groq.AsyncGroq(
            api_key=settings.groq_api_key, max_retries=0, timeout=10.0,
            http_client=groq.DefaultAsyncHttpxClient(limits=limits)) if settings.groq_api_key else None

    async def close(self) -> None:
        if self._client:
            await self._client.close()

    async def stream(self, messages: list[dict], tools: list[dict], allow_tools: bool = True) -> AsyncIterator[Chunk]:
        if self._client is None:
            raise LLMError("GROQ_API_KEY is not set")
        ready = [m for m in self.models if self._resting.get(m, 0) <= time.monotonic()]
        error: Exception | None = None
        for model in ready or self.models:
            started = False
            try:
                async for chunk in self._stream_one(model, messages, tools, allow_tools):
                    started, self.model = True, model
                    yield chunk
                return
            except groq.APIError as e:
                log.warning("%s failed: %s", model, type(e).__name__)
                error = e
                if isinstance(e, groq.RateLimitError):
                    self._resting[model] = time.monotonic() + _retry_after(e)
                if started:  # the guest already heard part of this answer; don't start another
                    break
        raise LLMError(type(error).__name__) from error

    async def _stream_one(self, model: str, messages: list[dict], tools: list[dict],
                          allow_tools: bool) -> AsyncIterator[Chunk]:
        options: dict[str, Any] = {}
        if "gpt-oss" in model:
            # The small backup model needs more thinking to follow corrections and remember details.
            effort = "medium" if model.endswith("20b") else "low"
            options = {"reasoning_effort": effort, "include_reasoning": False}
        response = await self._client.chat.completions.create(
            model=model, messages=messages, tools=tools, tool_choice="auto" if allow_tools else "none",
            temperature=0.3, max_completion_tokens=600, stream=True, **options)
        calls: dict[int, ToolCall] = {}
        try:
            async for chunk in response:
                if not chunk.choices:
                    continue
                delta = chunk.choices[0].delta
                if delta.content:
                    yield delta.content
                for part in delta.tool_calls or []:
                    call = calls.setdefault(part.index, ToolCall("", "", ""))
                    call.id = part.id or call.id
                    if part.function:
                        call.name = part.function.name or call.name
                        call.arguments += part.function.arguments or ""
        finally:
            await response.close()
        if calls:
            yield [calls[i] for i in sorted(calls)]


def _retry_after(error: groq.RateLimitError) -> float:
    try:
        return min(float(error.response.headers["retry-after"]), 600)
    except (KeyError, ValueError):
        return 20.0


@lru_cache(maxsize=1)
def shared_llm() -> GroqLLM:
    """One client for all guests, so connections to Groq are reused."""
    return GroqLLM()
