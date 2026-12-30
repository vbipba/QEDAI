"""Provider-neutral LLM usage accounting for reproducible benchmarks."""

from __future__ import annotations

from dataclasses import dataclass
from threading import Lock
from typing import Any, Dict, Iterable, Mapping, Optional

from langchain_core.callbacks import BaseCallbackHandler


@dataclass(frozen=True)
class LLMUsageSnapshot:
    """Aggregated token metadata observed through LangChain callbacks."""

    calls: int = 0
    reported_calls: int = 0
    input_tokens: int = 0
    output_tokens: int = 0
    total_tokens: int = 0

    @property
    def available(self) -> bool:
        return self.reported_calls > 0

    def to_dict(self) -> Dict[str, Any]:
        return {
            "calls": self.calls,
            "reported_calls": self.reported_calls,
            "input_tokens": self.input_tokens,
            "output_tokens": self.output_tokens,
            "total_tokens": self.total_tokens,
            "available": self.available,
        }


class LLMUsageTracker(BaseCallbackHandler):
    """Collect token usage without depending on one model provider's schema."""

    def __init__(self) -> None:
        super().__init__()
        self._lock = Lock()
        self.reset()

    def reset(self) -> None:
        with self._lock:
            self._calls = 0
            self._reported_calls = 0
            self._input_tokens = 0
            self._output_tokens = 0
            self._total_tokens = 0

    def snapshot(self) -> LLMUsageSnapshot:
        with self._lock:
            return LLMUsageSnapshot(
                calls=self._calls,
                reported_calls=self._reported_calls,
                input_tokens=self._input_tokens,
                output_tokens=self._output_tokens,
                total_tokens=self._total_tokens,
            )

    def on_llm_end(self, response: Any, **kwargs: Any) -> None:
        usages = list(self._message_usages(response))
        if not usages:
            fallback = self._normalise_usage(getattr(response, "llm_output", None))
            if fallback is not None:
                usages = [fallback]

        with self._lock:
            self._calls += 1
            if not usages:
                return
            self._reported_calls += 1
            for usage in usages:
                self._input_tokens += usage[0]
                self._output_tokens += usage[1]
                self._total_tokens += usage[2]

    def _message_usages(self, response: Any) -> Iterable[tuple[int, int, int]]:
        for generation_group in getattr(response, "generations", ()) or ():
            for generation in generation_group or ():
                message = getattr(generation, "message", None)
                candidates = (
                    getattr(message, "usage_metadata", None),
                    (getattr(message, "response_metadata", None) or {}).get("usage"),
                    (getattr(message, "response_metadata", None) or {}).get(
                        "token_usage"
                    ),
                    getattr(generation, "generation_info", None),
                )
                for candidate in candidates:
                    usage = self._normalise_usage(candidate)
                    if usage is not None:
                        yield usage
                        break

    @staticmethod
    def _normalise_usage(raw: Any) -> Optional[tuple[int, int, int]]:
        if not isinstance(raw, Mapping):
            return None

        nested = raw.get("token_usage") or raw.get("usage")
        if isinstance(nested, Mapping):
            raw = nested

        def integer(*names: str) -> int:
            for name in names:
                value = raw.get(name)
                if value is not None:
                    try:
                        return max(0, int(value))
                    except (TypeError, ValueError):
                        continue
            return 0

        input_tokens = integer("input_tokens", "prompt_tokens")
        output_tokens = integer("output_tokens", "completion_tokens")
        total_tokens = integer("total_tokens") or input_tokens + output_tokens
        if not (input_tokens or output_tokens or total_tokens):
            return None
        return input_tokens, output_tokens, total_tokens


def combine_usage(*snapshots: LLMUsageSnapshot) -> LLMUsageSnapshot:
    """Sum snapshots from the formalizer and proof-planner clients."""

    return LLMUsageSnapshot(
        calls=sum(item.calls for item in snapshots),
        reported_calls=sum(item.reported_calls for item in snapshots),
        input_tokens=sum(item.input_tokens for item in snapshots),
        output_tokens=sum(item.output_tokens for item in snapshots),
        total_tokens=sum(item.total_tokens for item in snapshots),
    )
