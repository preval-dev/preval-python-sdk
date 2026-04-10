"""OpenAI Assistants API integration -- trace assistant thread runs.

Wraps an OpenAI client to automatically trace Assistants API calls, including
thread runs, run steps (message creation, tool calls), and token usage.

Usage::

    from preval.integrations.openai_assistants import PrevalAssistantWrapper
    from preval import PrevalObserve

    observe = PrevalObserve(api_key="th_...")
    client = PrevalAssistantWrapper(openai_client, observe)

    run = client.beta.threads.runs.create_and_poll(
        thread_id="thread_...",
        assistant_id="asst_...",
    )
"""

from __future__ import annotations

import functools
import logging
import time
import uuid
from datetime import datetime, timezone
from typing import TYPE_CHECKING, Any, Optional

from preval._context import _current_trace
from preval.trace import Span, Trace

if TYPE_CHECKING:
    from preval.client import PrevalObserve

try:
    import openai
except ImportError:
    openai = None  # type: ignore[assignment]

logger = logging.getLogger("preval.integrations.openai_assistants")


class PrevalAssistantWrapper:
    """Wraps an OpenAI client to auto-trace Assistants API calls.

    Proxies attribute access to the underlying client.  Intercepts
    ``beta.threads.runs.create`` and ``beta.threads.runs.create_and_poll``
    to create traces with per-step spans.

    Args:
        client: An ``openai.OpenAI`` client instance.
        observe_client: The PrevalObserve client for sending traces.

    Usage::

        from preval.integrations.openai_assistants import PrevalAssistantWrapper
        from preval import PrevalObserve

        observe = PrevalObserve(api_key="th_...")
        client = PrevalAssistantWrapper(openai_client, observe)

        # Use client.beta.threads.* as normal -- all calls traced
        run = client.beta.threads.runs.create_and_poll(
            thread_id="thread_...",
            assistant_id="asst_...",
        )
    """

    def __init__(self, client: Any, observe_client: "PrevalObserve") -> None:
        if openai is None:
            raise ImportError(
                "openai package is required for Assistants API instrumentation. "
                "Install it with: pip install preval[openai-assistants]"
            )
        self._client = client
        self._observe = observe_client
        self._beta: Optional[_BetaProxy] = None

    @property
    def beta(self) -> "_BetaProxy":
        """Return a proxy for ``client.beta`` that intercepts runs."""
        if self._beta is None:
            self._beta = _BetaProxy(self._client.beta, self._observe)
        return self._beta

    def __getattr__(self, name: str) -> Any:
        """Proxy all other attribute access to the underlying client."""
        return getattr(self._client, name)


class _BetaProxy:
    """Proxy for ``client.beta`` that wraps the threads property."""

    def __init__(self, beta: Any, observe_client: "PrevalObserve") -> None:
        self._beta = beta
        self._observe = observe_client
        self._threads: Optional[_ThreadsProxy] = None

    @property
    def threads(self) -> "_ThreadsProxy":
        if self._threads is None:
            self._threads = _ThreadsProxy(self._beta.threads, self._observe)
        return self._threads

    def __getattr__(self, name: str) -> Any:
        return getattr(self._beta, name)


class _ThreadsProxy:
    """Proxy for ``client.beta.threads`` that wraps the runs property."""

    def __init__(self, threads: Any, observe_client: "PrevalObserve") -> None:
        self._threads = threads
        self._observe = observe_client
        self._runs: Optional[_RunsProxy] = None

    @property
    def runs(self) -> "_RunsProxy":
        if self._runs is None:
            self._runs = _RunsProxy(self._threads.runs, self._observe)
        return self._runs

    def __getattr__(self, name: str) -> Any:
        return getattr(self._threads, name)


class _RunsProxy:
    """Proxy for ``client.beta.threads.runs`` that instruments create and create_and_poll."""

    def __init__(self, runs: Any, observe_client: "PrevalObserve") -> None:
        self._runs = runs
        self._observe = observe_client

    def create(self, *args: Any, **kwargs: Any) -> Any:
        """Traced version of ``runs.create``.

        Creates a trace and an initial span for the run.  Since ``create``
        returns immediately, run steps are not captured inline -- use
        ``create_and_poll`` for full step tracing.
        """
        thread_id = kwargs.get("thread_id", "unknown")
        assistant_id = kwargs.get("assistant_id", "unknown")

        trace = self._make_trace(thread_id, assistant_id)
        token = _current_trace.set(trace)

        start_ns = time.perf_counter_ns()
        try:
            run = self._runs.create(*args, **kwargs)
        except Exception as exc:
            duration_ms = int((time.perf_counter_ns() - start_ns) / 1_000_000)
            span = Span(
                trace_id=trace.trace_id,
                name="assistants.run.create",
                type="llm",
                provider="openai",
                duration_ms=duration_ms,
            )
            span.set_error(str(exc))
            trace.add_span(span)
            trace.status = "failed"
            trace._finish()
            if not self._observe._is_shutdown:
                self._observe._transport.send(trace.to_dict())
            _current_trace.reset(token)
            raise

        duration_ms = int((time.perf_counter_ns() - start_ns) / 1_000_000)
        span = Span(
            trace_id=trace.trace_id,
            name="assistants.run.create",
            type="llm",
            provider="openai",
            model=getattr(run, "model", None),
            duration_ms=duration_ms,
        )
        _extract_run_usage(run, span)
        trace.add_span(span)

        trace._finish()
        if not self._observe._is_shutdown:
            self._observe._transport.send(trace.to_dict())
        _current_trace.reset(token)

        return run

    def create_and_poll(self, *args: Any, **kwargs: Any) -> Any:
        """Traced version of ``runs.create_and_poll``.

        Creates a full trace with the completed run and then fetches run steps
        to create individual spans for message creation and tool calls.
        """
        thread_id = kwargs.get("thread_id", "unknown")
        assistant_id = kwargs.get("assistant_id", "unknown")

        trace = self._make_trace(thread_id, assistant_id)
        token = _current_trace.set(trace)

        start_ns = time.perf_counter_ns()
        try:
            run = self._runs.create_and_poll(*args, **kwargs)
        except Exception as exc:
            duration_ms = int((time.perf_counter_ns() - start_ns) / 1_000_000)
            span = Span(
                trace_id=trace.trace_id,
                name="assistants.run.create_and_poll",
                type="llm",
                provider="openai",
                duration_ms=duration_ms,
            )
            span.set_error(str(exc))
            trace.add_span(span)
            trace.status = "failed"
            trace._finish()
            if not self._observe._is_shutdown:
                self._observe._transport.send(trace.to_dict())
            _current_trace.reset(token)
            raise

        total_duration_ms = int((time.perf_counter_ns() - start_ns) / 1_000_000)

        # Create main run span
        run_span = Span(
            trace_id=trace.trace_id,
            name="assistants.run.create_and_poll",
            type="llm",
            provider="openai",
            model=getattr(run, "model", None),
            duration_ms=total_duration_ms,
        )
        _extract_run_usage(run, run_span)
        trace.add_span(run_span)

        # Fetch and trace run steps
        try:
            self._trace_run_steps(trace, run, run_span.span_id)
        except Exception as exc:
            logger.debug("Failed to trace run steps: %s", exc)

        trace._finish()
        if not self._observe._is_shutdown:
            self._observe._transport.send(trace.to_dict())
        _current_trace.reset(token)

        return run

    def _make_trace(self, thread_id: str, assistant_id: str) -> Trace:
        """Create a new trace for an assistant run."""
        return Trace(
            trace_id=f"asst-{uuid.uuid4().hex[:16]}",
            project_id=self._observe._project,
            modality="chat",
            agent_name=assistant_id,
            metadata={
                "source": "openai_assistants",
                "thread_id": thread_id,
                "assistant_id": assistant_id,
            },
        )

    def _trace_run_steps(self, trace: Trace, run: Any, parent_span_id: str) -> None:
        """Fetch run steps and create spans for each."""
        thread_id = getattr(run, "thread_id", None)
        run_id = getattr(run, "id", None)
        if not thread_id or not run_id:
            return

        try:
            steps = self._runs._client.beta.threads.runs.steps.list(
                thread_id=thread_id, run_id=run_id
            )
        except AttributeError:
            # Older SDK versions may not expose steps via this path;
            # try the parent client
            try:
                steps = self._observe._transport  # noqa: placeholder
                return  # Cannot retrieve steps, skip
            except Exception:
                return

        for step in steps.data:
            step_type = getattr(step, "type", "unknown")
            step_detail = getattr(step, "step_details", None)

            if step_type == "message_creation":
                span = Span(
                    trace_id=trace.trace_id,
                    parent_span_id=parent_span_id,
                    name="step.message_creation",
                    type="llm",
                    provider="openai",
                )
                if step_detail and hasattr(step_detail, "message_creation"):
                    msg_id = getattr(step_detail.message_creation, "message_id", None)
                    if msg_id:
                        span.output_text = f"message:{msg_id}"
                trace.add_span(span)

            elif step_type == "tool_calls":
                if step_detail and hasattr(step_detail, "tool_calls"):
                    for tool_call in step_detail.tool_calls:
                        tool_type = getattr(tool_call, "type", "unknown")
                        span = Span(
                            trace_id=trace.trace_id,
                            parent_span_id=parent_span_id,
                            name=f"step.tool.{tool_type}",
                            type="tool",
                            provider="openai",
                        )
                        _extract_tool_call_data(tool_call, span)
                        trace.add_span(span)

    def __getattr__(self, name: str) -> Any:
        return getattr(self._runs, name)


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------


def _extract_run_usage(run: Any, span: Span) -> None:
    """Extract token usage from a completed run object."""
    usage = getattr(run, "usage", None)
    if usage is not None:
        tokens_in = getattr(usage, "prompt_tokens", None)
        tokens_out = getattr(usage, "completion_tokens", None)
        if tokens_in is not None or tokens_out is not None:
            span.set_tokens(input=tokens_in or 0, output=tokens_out or 0)


def _extract_tool_call_data(tool_call: Any, span: Span) -> None:
    """Extract input/output from an assistant tool call step detail."""
    tool_type = getattr(tool_call, "type", "")

    if tool_type == "code_interpreter":
        ci = getattr(tool_call, "code_interpreter", None)
        if ci:
            code_input = getattr(ci, "input", None)
            if code_input:
                span.input_text = str(code_input)[:500]
            outputs = getattr(ci, "outputs", [])
            if outputs:
                output_parts: list[str] = []
                for out in outputs[:3]:
                    if hasattr(out, "logs") and out.logs:
                        output_parts.append(out.logs[:200])
                    elif hasattr(out, "type"):
                        output_parts.append(f"[{out.type}]")
                span.output_text = " | ".join(output_parts)[:500]

    elif tool_type == "function":
        fn = getattr(tool_call, "function", None)
        if fn:
            fn_name = getattr(fn, "name", "")
            fn_args = getattr(fn, "arguments", "")
            fn_output = getattr(fn, "output", None)
            span.name = f"step.tool.function.{fn_name}"
            span.input_text = str(fn_args)[:500] if fn_args else None
            span.output_text = str(fn_output)[:500] if fn_output else None

    elif tool_type == "file_search":
        span.name = "step.tool.file_search"
        fs = getattr(tool_call, "file_search", None)
        if fs:
            results = getattr(fs, "results", [])
            if results:
                span.output_text = f"[{len(results)} results]"
