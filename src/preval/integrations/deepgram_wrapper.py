"""Auto-instrumentation for Deepgram speech-to-text.

Monkey-patches Deepgram's listen methods to automatically create STT spans
with transcription text, confidence, and latency data.

Usage::

    from preval import PrevalObserve

    observe = PrevalObserve(api_key="...")
    observe.instrument_deepgram()

    # All subsequent Deepgram transcription calls will be traced
"""

from __future__ import annotations

import logging
import time
from datetime import datetime, timezone
from typing import TYPE_CHECKING, Any

from preval._context import _current_trace
from preval.trace import Span

if TYPE_CHECKING:
    from preval.client import PrevalObserve

logger = logging.getLogger("preval.integrations.deepgram")


def instrument(observe_client: PrevalObserve) -> None:
    """Patch Deepgram's prerecorded and live transcription to auto-create STT spans.

    Args:
        observe_client: The PrevalObserve instance.
    """
    try:
        from deepgram import DeepgramClient
    except ImportError:
        raise ImportError(
            "deepgram-sdk package is required for Deepgram instrumentation. "
            "Install it with: pip install deepgram-sdk"
        )

    _patch_prerecorded(DeepgramClient)
    logger.info("Deepgram auto-instrumentation enabled")


def _patch_prerecorded(deepgram_client_cls: Any) -> None:
    """Patch the synchronous prerecorded transcription method."""
    try:
        original_transcribe = deepgram_client_cls.listen.rest.v1.transcribe_file
    except AttributeError:
        logger.debug("Could not locate Deepgram transcribe_file method, skipping patch")
        return

    def patched_transcribe(self: Any, *args: Any, **kwargs: Any) -> Any:
        started_at = datetime.now(timezone.utc)
        start_ns = time.perf_counter_ns()
        try:
            response = original_transcribe(self, *args, **kwargs)
        except Exception:
            raise

        duration_ms = int((time.perf_counter_ns() - start_ns) / 1_000_000)

        try:
            results = response.results
            if results and results.channels:
                channel = results.channels[0]
                if channel.alternatives:
                    alt = channel.alternatives[0]
                    span = Span(
                        name="deepgram.stt",
                        type="stt",
                        provider="deepgram",
                        model=kwargs.get("model", "nova-2"),
                        started_at=started_at,
                        duration_ms=duration_ms,
                        output_text=alt.transcript[:500] if alt.transcript else None,
                        confidence=alt.confidence,
                    )

                    # Auto-add to active trace if one exists
                    active_trace = _current_trace.get()
                    if active_trace is not None:
                        active_trace.add_span(span)

                    response._preval_span_data = span.to_dict()
        except Exception as exc:
            logger.debug("Failed to extract Deepgram span data: %s", exc)

        return response

    deepgram_client_cls.listen.rest.v1.transcribe_file = patched_transcribe
