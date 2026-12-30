"""A model reply's text together with the provider's stop signal.

Reasoning models spend their reply budget thinking.  When the budget runs out,
the text ends without a code block, and the step that reads it cannot tell a
model that answered badly from one that was cut off, unless the stop signal
travels with the text.  ``reply_text`` keeps it (Anthropic ``stop_reason:
max_tokens``, OpenAI ``finish_reason: length``) in a ``str`` subclass, so every
caller keeps treating the reply as text and the ones that care read
``.truncated``.
"""

from __future__ import annotations

from typing import Any

# Provider stop signals meaning "the reply budget ran out".
CUT_OFF_SIGNALS = frozenset({"max_tokens", "length"})


class ModelText(str):
    """Reply text that remembers whether the provider cut it off."""

    truncated: bool
    output_tokens: int
    stop_reason: str

    def __new__(
        cls,
        text: Any = "",
        *,
        truncated: bool = False,
        output_tokens: int = 0,
        stop_reason: str = "",
    ) -> "ModelText":
        obj = super().__new__(cls, "" if text is None else str(text))
        obj.truncated = bool(truncated)
        obj.output_tokens = int(output_tokens or 0)
        obj.stop_reason = str(stop_reason or "")
        return obj

    def with_text(self, text: Any) -> "ModelText":
        """The same stop signal on other text (after cleaning the reply)."""
        return ModelText(
            text, truncated=self.truncated, output_tokens=self.output_tokens, stop_reason=self.stop_reason
        )


def content_text(response: Any) -> str:
    """The text of a LangChain reply, joining provider content blocks."""
    content = getattr(response, "content", response)
    if isinstance(content, list):  # provider content blocks
        content = "".join(
            block.get("text", "") if isinstance(block, dict) else str(block) for block in content
        )
    return str(content or "")


def stop_signal(response: Any) -> str:
    metadata = getattr(response, "response_metadata", None)
    if not isinstance(metadata, dict):
        return ""
    return str(metadata.get("stop_reason") or metadata.get("finish_reason") or "")


def output_tokens(response: Any) -> int:
    usage = getattr(response, "usage_metadata", None)
    if isinstance(usage, dict):
        try:
            return int(usage.get("output_tokens") or 0)
        except (TypeError, ValueError):
            return 0
    return 0


def reply_text(response: Any) -> ModelText:
    """Text plus stop signal of a LangChain reply (or of plain text)."""
    if isinstance(response, ModelText):
        return response
    stop = stop_signal(response)
    return ModelText(
        content_text(response),
        truncated=stop in CUT_OFF_SIGNALS,
        output_tokens=output_tokens(response),
        stop_reason=stop,
    )


def is_truncated(reply: Any) -> bool:
    return bool(getattr(reply, "truncated", False))


def cut_off_note(reply: Any) -> str:
    """'cut off at the token limit after 32768 output tokens' for the evidence."""
    tokens = int(getattr(reply, "output_tokens", 0) or 0)
    return "cut off at the token limit" + (f" after {tokens} output tokens" if tokens else "")
