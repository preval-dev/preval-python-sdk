"""Auto-instrumentation for OpenAI chat completions.

Monkey-patches ``openai.chat.completions.create`` (both sync and async)
to automatically create LLM spans with model, token, latency, and cost data.

Usage::

    from preval import PrevalObserve

    observe = PrevalObserve(api_key="...")
    observe.instrument_openai()

    # All subsequent openai.chat.completions.create() calls will be traced
"""

from __future__ import annotations

import logging
import time
from datetime import datetime, timezone
from typing import TYPE_CHECKING, Any, Optional

from preval._context import _current_trace
from preval.trace import Span

if TYPE_CHECKING:
    from preval.client import PrevalObserve

logger = logging.getLogger("preval.integrations.openai")

# Rough per-token cost estimates (USD) for common models
_COST_PER_1K: dict[str, tuple[float, float]] = {
    "gpt-4o": (0.0025, 0.01),
    "gpt-4o-mini": (0.00015, 0.0006),
    "gpt-4-turbo": (0.01, 0.03),
    "gpt-4": (0.03, 0.06),
    "gpt-3.5-turbo": (0.0005, 0.0015),
    "o1": (0.015, 0.06),
    "o1-mini": (0.003, 0.012),
    "o3-mini": (0.0011, 0.0044),
}


def _estimate_cost(model: str, tokens_in: int, tokens_out: int) -> Optional[float]:
    """Estimate cost based on model and token counts."""
    # Match by prefix for versioned model names like gpt-4o-2024-08-06
    for model_prefix, (in_cost, out_cost) in _COST_PER_1K.items():
        if model.startswith(model_prefix):
            return round((tokens_in * in_cost + tokens_out * out_cost) / 1000, 6)
    return None


def instrument(observe_client: PrevalObserve) -> None:
    """Patch OpenAI's chat completions to auto-create LLM spans.

    Args:
        observe_client: The PrevalObserve instance (used for context,
            though spans are attached to the thread-local active trace).
    """
    try:
        import openai
    except ImportError:
        raise ImportError(
            "openai package is required for OpenAI instrumentation. "
            "Install it with: pip install preval[openai]"
        )

    _patch_sync(openai)
    _patch_async(openai)
    logger.info("OpenAI auto-instrumentation enabled")


def _patch_sync(openai_module: Any) -> None:
    """Patch the synchronous chat.completions.create method."""
    original_create = openai_module.resources.chat.completions.Completions.create

    def patched_create(self: Any, *args: Any, **kwargs: Any) -> Any:
        model = kwargs.get("model", "unknown")
        messages = kwargs.get("messages", [])
        input_text = messages[-1].get("content", "") if messages else ""

        started_at = datetime.now(timezone.utc)
        start_ns = time.perf_counter_ns()
        try:
            response = original_create(self, *args, **kwargs)
        except Exception:
            raise

        duration_ms = int((time.perf_counter_ns() - start_ns) / 1_000_000)

        # Extract usage and record span on the active trace
        try:
            usage = response.usage
            tokens_in = usage.prompt_tokens if usage else None
            tokens_out = usage.completion_tokens if usage else None
            output_text = response.choices[0].message.content if response.choices else None
            cost = _estimate_cost(model, tokens_in or 0, tokens_out or 0)

            span = Span(
                name=f"openai.{model}",
                type="llm",
                provider="openai",
                model=model,
                started_at=started_at,
                duration_ms=duration_ms,
                input_text=input_text[:500] if isinstance(input_text, str) else None,
                output_text=output_text[:500] if output_text else None,
                tokens_in=tokens_in,
                tokens_out=tokens_out,
                cost=cost,
            )

            # Auto-add to active trace if one exists
            active_trace = _current_trace.get()
            if active_trace is not None:
                active_trace.add_span(span)

            # Also store on response for manual access
            response._preval_span_data = span.to_dict()
        except Exception as exc:
            logger.debug("Failed to extract OpenAI span data: %s", exc)

        return response

    openai_module.resources.chat.completions.Completions.create = patched_create


def _patch_async(openai_module: Any) -> None:
    """Patch the async chat.completions.create method."""
    original_acreate = openai_module.resources.chat.completions.AsyncCompletions.create

    async def patched_acreate(self: Any, *args: Any, **kwargs: Any) -> Any:
        model = kwargs.get("model", "unknown")
        messages = kwargs.get("messages", [])
        input_text = messages[-1].get("content", "") if messages else ""

        started_at = datetime.now(timezone.utc)
        start_ns = time.perf_counter_ns()
        try:
            response = await original_acreate(self, *args, **kwargs)
        except Exception:
            raise

        duration_ms = int((time.perf_counter_ns() - start_ns) / 1_000_000)

        try:
            usage = response.usage
            tokens_in = usage.prompt_tokens if usage else None
            tokens_out = usage.completion_tokens if usage else None
            output_text = response.choices[0].message.content if response.choices else None
            cost = _estimate_cost(model, tokens_in or 0, tokens_out or 0)

            span = Span(
                name=f"openai.{model}",
                type="llm",
                provider="openai",
                model=model,
                started_at=started_at,
                duration_ms=duration_ms,
                input_text=input_text[:500] if isinstance(input_text, str) else None,
                output_text=output_text[:500] if output_text else None,
                tokens_in=tokens_in,
                tokens_out=tokens_out,
                cost=cost,
            )

            # Auto-add to active trace if one exists
            active_trace = _current_trace.get()
            if active_trace is not None:
                active_trace.add_span(span)

            response._preval_span_data = span.to_dict()
        except Exception as exc:
            logger.debug("Failed to extract OpenAI span data: %s", exc)

        return response

    openai_module.resources.chat.completions.AsyncCompletions.create = patched_acreate
