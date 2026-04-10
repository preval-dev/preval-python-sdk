"""LangChain integration -- auto-capture chains, agents, and tool calls as traces.

Implements a LangChain callback handler that creates spans for LLM calls,
tool calls, chain steps, and retrieval operations.

Usage::

    from preval.integrations.langchain_wrapper import PrevalCallbackHandler
    from preval import PrevalObserve

    observe = PrevalObserve(api_key="th_...")
    handler = PrevalCallbackHandler(observe)

    chain.invoke(input, config={"callbacks": [handler]})
"""

from __future__ import annotations

import logging
import time
import uuid
from datetime import datetime, timezone
from typing import TYPE_CHECKING, Any, Dict, List, Optional, Sequence, Union

from preval._context import _current_trace
from preval.trace import Span, Trace

if TYPE_CHECKING:
    from preval.client import PrevalObserve

try:
    from langchain_core.callbacks import BaseCallbackHandler
    from langchain_core.outputs import LLMResult
except ImportError:
    raise ImportError(
        "langchain-core is required for LangChain instrumentation. "
        "Install it with: pip install preval[langchain]"
    )

logger = logging.getLogger("preval.integrations.langchain")


class PrevalCallbackHandler(BaseCallbackHandler):
    """LangChain callback handler that creates spans for LLM calls, tool calls, and chain steps.

    Automatically maps LangChain's callback lifecycle to Preval traces and
    spans.  When used inside an existing ``observe.trace()`` context, spans are
    attached to that trace.  Otherwise a new trace is created on ``chain_start``
    and sent on ``chain_end``.

    Usage::

        from preval.integrations.langchain_wrapper import PrevalCallbackHandler
        from preval import PrevalObserve

        observe = PrevalObserve(api_key="th_...")
        handler = PrevalCallbackHandler(observe)

        chain.invoke(input, config={"callbacks": [handler]})
    """

    def __init__(self, observe_client: "PrevalObserve") -> None:
        super().__init__()
        self._observe = observe_client
        # Maps run_id -> (Span, start_ns) for in-flight operations
        self._spans: Dict[str, tuple[Span, int]] = {}
        # Maps run_id -> Trace for traces we created (so we can send them)
        self._owned_traces: Dict[str, Trace] = {}

    # ------------------------------------------------------------------
    # Helpers
    # ------------------------------------------------------------------

    def _get_or_create_trace(self, run_id: str, name: str = "langchain") -> Trace:
        """Return the active trace or create a new one owned by this handler."""
        trace = _current_trace.get()
        if trace is not None:
            return trace

        trace = Trace(
            trace_id=f"lc-{uuid.uuid4().hex[:16]}",
            project_id=self._observe._project,
            modality="chat",
            agent_name=name,
            metadata={"source": "langchain"},
        )
        _current_trace.set(trace)
        self._owned_traces[run_id] = trace
        return trace

    def _start_span(
        self,
        run_id: str,
        name: str,
        span_type: str,
        provider: Optional[str] = None,
        model: Optional[str] = None,
        input_text: Optional[str] = None,
        parent_run_id: Optional[str] = None,
    ) -> Span:
        """Create a span and register it by run_id."""
        trace = self._get_or_create_trace(run_id, name)

        parent_span_id: Optional[str] = None
        if parent_run_id and parent_run_id in self._spans:
            parent_span_id = self._spans[parent_run_id][0].span_id

        span = Span(
            trace_id=trace.trace_id,
            parent_span_id=parent_span_id,
            name=name,
            type=span_type,  # type: ignore[arg-type]
            provider=provider,
            model=model,
            input_text=input_text[:500] if input_text else None,
        )
        start_ns = time.perf_counter_ns()
        self._spans[run_id] = (span, start_ns)
        return span

    def _finish_span(
        self,
        run_id: str,
        output_text: Optional[str] = None,
        tokens_in: Optional[int] = None,
        tokens_out: Optional[int] = None,
        error: Optional[str] = None,
    ) -> Optional[Span]:
        """Finish a span and add it to the active trace."""
        entry = self._spans.pop(run_id, None)
        if entry is None:
            return None

        span, start_ns = entry
        span.duration_ms = int((time.perf_counter_ns() - start_ns) / 1_000_000)

        if output_text:
            span.output_text = output_text[:500]
        if tokens_in is not None:
            span.tokens_in = tokens_in
        if tokens_out is not None:
            span.tokens_out = tokens_out
        if error:
            span.set_error(error)

        trace = _current_trace.get()
        if trace is not None:
            trace.add_span(span)

        return span

    def _send_if_owned(self, run_id: str) -> None:
        """If we created the trace for this run_id, finish and send it."""
        trace = self._owned_traces.pop(run_id, None)
        if trace is not None:
            trace._finish()
            if not self._observe._is_shutdown:
                self._observe._transport.send(trace.to_dict())
            _current_trace.set(None)

    # ------------------------------------------------------------------
    # LLM callbacks
    # ------------------------------------------------------------------

    def on_llm_start(
        self,
        serialized: Dict[str, Any],
        prompts: List[str],
        *,
        run_id: Optional[Any] = None,
        parent_run_id: Optional[Any] = None,
        **kwargs: Any,
    ) -> None:
        """Create an LLM span when a language model call starts."""
        rid = str(run_id or uuid.uuid4().hex)
        prid = str(parent_run_id) if parent_run_id else None
        model = kwargs.get("invocation_params", {}).get("model_name") or serialized.get("id", ["unknown"])[-1]
        input_text = prompts[0] if prompts else None

        try:
            self._start_span(
                run_id=rid,
                name=f"llm.{model}",
                span_type="llm",
                provider=serialized.get("id", ["langchain"])[0] if serialized.get("id") else "langchain",
                model=str(model),
                input_text=input_text,
                parent_run_id=prid,
            )
        except Exception as exc:
            logger.debug("Failed to start LLM span: %s", exc)

    def on_llm_end(
        self,
        response: "LLMResult",
        *,
        run_id: Optional[Any] = None,
        **kwargs: Any,
    ) -> None:
        """Finish the LLM span with token usage and output text."""
        rid = str(run_id or "")
        try:
            output_text = None
            if response.generations and response.generations[0]:
                output_text = response.generations[0][0].text

            tokens_in: Optional[int] = None
            tokens_out: Optional[int] = None
            if response.llm_output and isinstance(response.llm_output, dict):
                usage = response.llm_output.get("token_usage", {})
                tokens_in = usage.get("prompt_tokens")
                tokens_out = usage.get("completion_tokens")

            self._finish_span(
                run_id=rid,
                output_text=output_text,
                tokens_in=tokens_in,
                tokens_out=tokens_out,
            )
        except Exception as exc:
            logger.debug("Failed to finish LLM span: %s", exc)

    def on_llm_error(
        self,
        error: BaseException,
        *,
        run_id: Optional[Any] = None,
        **kwargs: Any,
    ) -> None:
        """Mark the LLM span as errored."""
        rid = str(run_id or "")
        self._finish_span(run_id=rid, error=str(error))

    # ------------------------------------------------------------------
    # Tool callbacks
    # ------------------------------------------------------------------

    def on_tool_start(
        self,
        serialized: Dict[str, Any],
        input_str: str,
        *,
        run_id: Optional[Any] = None,
        parent_run_id: Optional[Any] = None,
        **kwargs: Any,
    ) -> None:
        """Create a tool span when a tool call starts."""
        rid = str(run_id or uuid.uuid4().hex)
        prid = str(parent_run_id) if parent_run_id else None
        tool_name = serialized.get("name", "unknown_tool")

        try:
            self._start_span(
                run_id=rid,
                name=f"tool.{tool_name}",
                span_type="tool",
                input_text=input_str,
                parent_run_id=prid,
            )
        except Exception as exc:
            logger.debug("Failed to start tool span: %s", exc)

    def on_tool_end(
        self,
        output: Any,
        *,
        run_id: Optional[Any] = None,
        **kwargs: Any,
    ) -> None:
        """Finish the tool span with the tool output."""
        rid = str(run_id or "")
        try:
            output_text = str(output) if output is not None else None
            self._finish_span(run_id=rid, output_text=output_text)
        except Exception as exc:
            logger.debug("Failed to finish tool span: %s", exc)

    def on_tool_error(
        self,
        error: BaseException,
        *,
        run_id: Optional[Any] = None,
        **kwargs: Any,
    ) -> None:
        """Mark the tool span as errored."""
        rid = str(run_id or "")
        self._finish_span(run_id=rid, error=str(error))

    # ------------------------------------------------------------------
    # Chain callbacks
    # ------------------------------------------------------------------

    def on_chain_start(
        self,
        serialized: Dict[str, Any],
        inputs: Dict[str, Any],
        *,
        run_id: Optional[Any] = None,
        parent_run_id: Optional[Any] = None,
        **kwargs: Any,
    ) -> None:
        """Create a trace (top-level) or nested span when a chain starts."""
        rid = str(run_id or uuid.uuid4().hex)
        prid = str(parent_run_id) if parent_run_id else None
        chain_name = serialized.get("id", ["chain"])[-1] if serialized.get("id") else "chain"

        try:
            input_text = None
            if isinstance(inputs, dict):
                # Try common input keys
                for key in ("input", "question", "query", "text"):
                    if key in inputs:
                        input_text = str(inputs[key])
                        break
                if input_text is None:
                    input_text = str(inputs)[:500]

            self._start_span(
                run_id=rid,
                name=f"chain.{chain_name}",
                span_type="custom",
                input_text=input_text,
                parent_run_id=prid,
            )
        except Exception as exc:
            logger.debug("Failed to start chain span: %s", exc)

    def on_chain_end(
        self,
        outputs: Dict[str, Any],
        *,
        run_id: Optional[Any] = None,
        **kwargs: Any,
    ) -> None:
        """Finish the chain span and send the trace if we created it."""
        rid = str(run_id or "")
        try:
            output_text = None
            if isinstance(outputs, dict):
                for key in ("output", "answer", "result", "text"):
                    if key in outputs:
                        output_text = str(outputs[key])
                        break
                if output_text is None:
                    output_text = str(outputs)[:500]
            elif outputs is not None:
                output_text = str(outputs)[:500]

            self._finish_span(run_id=rid, output_text=output_text)
        except Exception as exc:
            logger.debug("Failed to finish chain span: %s", exc)

        self._send_if_owned(rid)

    def on_chain_error(
        self,
        error: BaseException,
        *,
        run_id: Optional[Any] = None,
        **kwargs: Any,
    ) -> None:
        """Mark the chain span as errored and send if we own the trace."""
        rid = str(run_id or "")
        self._finish_span(run_id=rid, error=str(error))
        self._send_if_owned(rid)

    # ------------------------------------------------------------------
    # Retriever callbacks
    # ------------------------------------------------------------------

    def on_retriever_start(
        self,
        serialized: Dict[str, Any],
        query: str,
        *,
        run_id: Optional[Any] = None,
        parent_run_id: Optional[Any] = None,
        **kwargs: Any,
    ) -> None:
        """Create a retrieval span when a retriever starts."""
        rid = str(run_id or uuid.uuid4().hex)
        prid = str(parent_run_id) if parent_run_id else None
        retriever_name = serialized.get("id", ["retriever"])[-1] if serialized.get("id") else "retriever"

        try:
            self._start_span(
                run_id=rid,
                name=f"retrieval.{retriever_name}",
                span_type="retrieval",
                input_text=query,
                parent_run_id=prid,
            )
        except Exception as exc:
            logger.debug("Failed to start retrieval span: %s", exc)

    def on_retriever_end(
        self,
        documents: Sequence[Any],
        *,
        run_id: Optional[Any] = None,
        **kwargs: Any,
    ) -> None:
        """Finish the retrieval span with document count and preview."""
        rid = str(run_id or "")
        try:
            doc_count = len(documents)
            preview_parts: list[str] = []
            for doc in documents[:3]:
                content = getattr(doc, "page_content", str(doc))
                preview_parts.append(content[:100])
            output_text = f"[{doc_count} docs] " + " | ".join(preview_parts)
            self._finish_span(run_id=rid, output_text=output_text)
        except Exception as exc:
            logger.debug("Failed to finish retrieval span: %s", exc)

    def on_retriever_error(
        self,
        error: BaseException,
        *,
        run_id: Optional[Any] = None,
        **kwargs: Any,
    ) -> None:
        """Mark the retrieval span as errored."""
        rid = str(run_id or "")
        self._finish_span(run_id=rid, error=str(error))
