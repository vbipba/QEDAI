"""A LangChain chat model for Anthropic-format endpoints (``POST {base}/messages``).

The OpenMathOS gateway serves Kimi K3.1 Pro only in this format: on
2026-11-22 its ``/v1/chat/completions`` route answered 404 "model not found or
disabled" for ``claude-openmathos-k3-1-pro`` while ``/v1/messages`` answered
with a thinking block and a text block.  QEDAI's other clients speak the
OpenAI format, so this small client stands in for ``ChatOpenAI`` wherever a
role is configured with ``*_API_FORMAT=anthropic``.  It uses ``httpx`` (already
installed with the OpenAI library) and needs no Anthropic package, so the
cluster's Python environment does not change.

Behaviour that matters to QEDAI:

* System messages become the top-level ``system`` field; consecutive messages
  of the same role are merged (the format requires alternating turns).
* Only ``text`` blocks form the reply; ``thinking`` blocks are kept in
  ``additional_kwargs["reasoning_content"]`` and never parsed as a proof.
* Token usage is reported as ``usage_metadata`` (QEDAI's usage tracker reads it).
* ``top_p`` is sent only when set; ``temperature`` likewise.  With
  ``temperature=None`` the model takes no sampling controls at all (Claude Opus
  5.5 and Fable reject the fields): per-call values are dropped too.
* The key goes as ``x-api-key``; gateways that read a bearer token also get
  ``authorization``, the Anthropic API itself (``*.anthropic.com``) only
  ``x-api-key``.  Request fields a model needs beyond these (Claude's
  ``output_config.effort``) come through ``extra_body``.
* HTTP 408/409/429/5xx/529 and connection errors are retried with backoff
  (``max_retries``); other errors raise ``AnthropicAPIError`` with the
  response text (never the key).
"""

from __future__ import annotations

import asyncio
import time
from typing import Any, Dict, List, Optional, Tuple
from urllib.parse import urlparse

import httpx
from langchain_core.language_models.chat_models import BaseChatModel
from langchain_core.messages import AIMessage, BaseMessage, SystemMessage
from langchain_core.outputs import ChatGeneration, ChatResult
from pydantic import Field, PrivateAttr

ANTHROPIC_VERSION = "2023-06-01"
_RETRY_STATUS = {408, 409, 429, 500, 502, 503, 504, 529}


class AnthropicAPIError(RuntimeError):
    """The endpoint refused the request (status and response text, no key)."""

    def __init__(self, status: int, text: str) -> None:
        super().__init__(f"HTTP {status}: {text[:400]}")
        self.status = status


def _text(content: Any) -> str:
    if isinstance(content, str):
        return content
    if isinstance(content, list):
        return "".join(
            block.get("text", "") if isinstance(block, dict) else str(block) for block in content
        )
    return str(content or "")


class AnthropicMessagesChat(BaseChatModel):
    """Chat model for an Anthropic Messages API (``{base_url}/messages``)."""

    model: str
    base_url: str
    api_key: str = Field(default="", repr=False)
    max_tokens: int = 4096
    temperature: Optional[float] = None
    top_p: Optional[float] = None
    timeout: Optional[float] = 600.0
    max_retries: int = 2
    extra_body: Dict[str, Any] = Field(default_factory=dict)
    default_headers: Dict[str, str] = Field(default_factory=dict, repr=False)

    # Tests inject an httpx transport here; production uses the network.
    _transport: Any = PrivateAttr(default=None)

    @property
    def _llm_type(self) -> str:
        return "anthropic-messages"

    @property
    def _identifying_params(self) -> Dict[str, Any]:
        return {"model": self.model, "base_url": self.base_url, "max_tokens": self.max_tokens}

    # -- request ---------------------------------------------------------------

    def _url(self) -> str:
        return self.base_url.rstrip("/") + "/messages"

    def _headers(self) -> Dict[str, str]:
        headers = {"anthropic-version": ANTHROPIC_VERSION, "content-type": "application/json"}
        if self.api_key:
            # Gateways differ in which header they read; both go to this endpoint only.
            # The Anthropic API reads x-api-key and gets nothing else.
            headers["x-api-key"] = self.api_key
            if not self._anthropic_api():
                headers["authorization"] = f"Bearer {self.api_key}"
        headers.update(self.default_headers or {})
        return headers

    def _anthropic_api(self) -> bool:
        host = (urlparse(self.base_url).hostname or "").lower()
        return host == "anthropic.com" or host.endswith(".anthropic.com")

    def _payload(self, messages: List[BaseMessage], stop: Optional[List[str]], **kwargs: Any) -> Dict[str, Any]:
        system: List[str] = []
        turns: List[Tuple[str, str]] = []
        for message in messages:
            text = _text(message.content)
            if isinstance(message, SystemMessage) or message.type == "system":
                system.append(text)
                continue
            role = "assistant" if message.type in ("ai", "assistant") else "user"
            if turns and turns[-1][0] == role:
                turns[-1] = (role, turns[-1][1] + "\n\n" + text)
            else:
                turns.append((role, text))
        if not turns or turns[0][0] != "user":
            turns.insert(0, ("user", "Continue."))
        payload: Dict[str, Any] = {
            "model": self.model,
            "max_tokens": int(kwargs.get("max_tokens") or self.max_tokens),
            "messages": [{"role": role, "content": text} for role, text in turns],
        }
        if system:
            payload["system"] = "\n\n".join(system)
        if self.temperature is not None:   # None: a model without sampling controls
            temperature = kwargs.get("temperature", self.temperature)
            if temperature is not None:
                payload["temperature"] = float(temperature)
            top_p = kwargs.get("top_p", self.top_p)
            if top_p is not None:
                payload["top_p"] = float(top_p)
        if stop:
            payload["stop_sequences"] = list(stop)
        payload.update(self.extra_body or {})
        return payload

    # -- response --------------------------------------------------------------

    def _result(self, data: Dict[str, Any]) -> ChatResult:
        blocks = [block for block in data.get("content") or [] if isinstance(block, dict)]
        text = "".join(block.get("text", "") for block in blocks if block.get("type") == "text")
        thinking = "".join(block.get("thinking", "") for block in blocks if block.get("type") == "thinking")
        usage = data.get("usage") or {}
        input_tokens = int(usage.get("input_tokens") or 0) + int(usage.get("cache_read_input_tokens") or 0) \
            + int(usage.get("cache_creation_input_tokens") or 0)
        output_tokens = int(usage.get("output_tokens") or 0)
        metadata = {"model": data.get("model", self.model), "stop_reason": data.get("stop_reason"), "usage": usage}
        extra = {"reasoning_content": thinking} if thinking else {}
        usage_metadata = {
            "input_tokens": input_tokens, "output_tokens": output_tokens, "total_tokens": input_tokens + output_tokens,
        }
        try:
            message = AIMessage(
                content=text, additional_kwargs=extra, response_metadata=metadata, usage_metadata=usage_metadata
            )
        except (TypeError, ValueError):  # older langchain-core without usage_metadata
            message = AIMessage(content=text, additional_kwargs=extra, response_metadata=metadata)
        return ChatResult(
            generations=[ChatGeneration(message=message)],
            llm_output={"token_usage": usage_metadata, "model_name": self.model},
        )

    @staticmethod
    def _delay(attempt: int, response: Optional[httpx.Response]) -> float:
        retry_after = response.headers.get("retry-after") if response is not None else None
        try:
            if retry_after:
                return min(60.0, max(0.5, float(retry_after)))
        except ValueError:
            pass
        return min(60.0, 2.0 * (2 ** attempt))

    # -- LangChain hooks -------------------------------------------------------

    async def _agenerate(
        self, messages: List[BaseMessage], stop: Optional[List[str]] = None, run_manager: Any = None, **kwargs: Any
    ) -> ChatResult:
        payload = self._payload(messages, stop, **kwargs)
        async with httpx.AsyncClient(timeout=self.timeout, transport=self._transport) as client:
            for attempt in range(max(0, int(self.max_retries)) + 1):
                last = attempt >= max(0, int(self.max_retries))
                try:
                    response = await client.post(self._url(), headers=self._headers(), json=payload)
                except (httpx.TimeoutException, httpx.TransportError):
                    if last:
                        raise
                    await asyncio.sleep(self._delay(attempt, None))
                    continue
                if response.status_code in _RETRY_STATUS and not last:
                    await asyncio.sleep(self._delay(attempt, response))
                    continue
                if response.status_code >= 400:
                    raise AnthropicAPIError(response.status_code, response.text)
                return self._result(response.json())
        raise AnthropicAPIError(0, "no attempt made")  # pragma: no cover

    def _generate(
        self, messages: List[BaseMessage], stop: Optional[List[str]] = None, run_manager: Any = None, **kwargs: Any
    ) -> ChatResult:
        payload = self._payload(messages, stop, **kwargs)
        with httpx.Client(timeout=self.timeout, transport=self._transport) as client:
            for attempt in range(max(0, int(self.max_retries)) + 1):
                last = attempt >= max(0, int(self.max_retries))
                try:
                    response = client.post(self._url(), headers=self._headers(), json=payload)
                except (httpx.TimeoutException, httpx.TransportError):
                    if last:
                        raise
                    time.sleep(self._delay(attempt, None))
                    continue
                if response.status_code in _RETRY_STATUS and not last:
                    time.sleep(self._delay(attempt, response))
                    continue
                if response.status_code >= 400:
                    raise AnthropicAPIError(response.status_code, response.text)
                return self._result(response.json())
        raise AnthropicAPIError(0, "no attempt made")  # pragma: no cover
