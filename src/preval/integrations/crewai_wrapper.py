"""CrewAI integration -- trace crew task execution.

Monkey-patches a CrewAI ``Crew`` instance so that ``kickoff()`` automatically
creates a Preval trace with spans for each task and tool call.

Usage::

    from preval.integrations.crewai_wrapper import instrument_crew
    from preval import PrevalObserve

    observe = PrevalObserve(api_key="th_...")
    instrument_crew(my_crew, observe)
    result = my_crew.kickoff()  # Automatically traced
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
    from crewai import Crew
except ImportError:
    Crew = None  # type: ignore[misc,assignment]

logger = logging.getLogger("preval.integrations.crewai")


def instrument_crew(crew: Any, observe_client: "PrevalObserve") -> None:
    """Instrument a CrewAI Crew instance to auto-trace all task executions.

    Monkey-patches the crew's ``kickoff()`` method so that every invocation
    creates a workflow trace with individual spans per task.

    Args:
        crew: A CrewAI ``Crew`` instance.
        observe_client: The PrevalObserve client for sending traces.

    Raises:
        ImportError: If the ``crewai`` package is not installed.
        TypeError: If *crew* is not a CrewAI Crew instance.

    Usage::

        from preval.integrations.crewai_wrapper import instrument_crew
        from preval import PrevalObserve

        observe = PrevalObserve(api_key="th_...")
        instrument_crew(my_crew, observe)
        result = my_crew.kickoff()  # Automatically traced
    """
    if Crew is None:
        raise ImportError(
            "crewai is required for CrewAI instrumentation. "
            "Install it with: pip install preval[crewai]"
        )
    if not isinstance(crew, Crew):
        raise TypeError(f"Expected a crewai.Crew instance, got {type(crew).__name__}")

    # Avoid double-patching
    if getattr(crew, "_preval_instrumented", False):
        logger.debug("Crew already instrumented, skipping")
        return

    original_kickoff = crew.kickoff

    @functools.wraps(original_kickoff)
    def traced_kickoff(*args: Any, **kwargs: Any) -> Any:
        trace = Trace(
            trace_id=f"crew-{uuid.uuid4().hex[:16]}",
            project_id=observe_client._project,
            modality="workflow",
            agent_name=_get_crew_name(crew),
            metadata={
                "source": "crewai",
                "task_count": len(crew.tasks) if hasattr(crew, "tasks") else 0,
                "agent_count": len(crew.agents) if hasattr(crew, "agents") else 0,
            },
        )
        token = _current_trace.set(trace)

        # Patch individual tasks to capture per-task spans
        _patch_tasks(crew, trace)

        start_ns = time.perf_counter_ns()
        try:
            result = original_kickoff(*args, **kwargs)
        except Exception as exc:
            trace.status = "failed"
            duration_ms = int((time.perf_counter_ns() - start_ns) / 1_000_000)
            span = Span(
                trace_id=trace.trace_id,
                name="crew.kickoff",
                type="custom",
                duration_ms=duration_ms,
            )
            span.set_error(str(exc))
            trace.add_span(span)
            trace._finish()
            if not observe_client._is_shutdown:
                observe_client._transport.send(trace.to_dict())
            _current_trace.reset(token)
            raise

        # Restore tasks and finish trace
        _unpatch_tasks(crew)
        trace._finish()
        if not observe_client._is_shutdown:
            observe_client._transport.send(trace.to_dict())
        _current_trace.reset(token)

        return result

    crew.kickoff = traced_kickoff  # type: ignore[assignment]
    crew._preval_instrumented = True  # type: ignore[attr-defined]
    logger.info("CrewAI crew instrumented: %s", _get_crew_name(crew))


def _get_crew_name(crew: Any) -> str:
    """Extract a human-readable name from a Crew instance."""
    if hasattr(crew, "name") and crew.name:
        return str(crew.name)
    if hasattr(crew, "config") and isinstance(crew.config, dict):
        name = crew.config.get("name")
        if name:
            return str(name)
    return "crew"


def _patch_tasks(crew: Any, trace: Trace) -> None:
    """Patch each task's execute method to create a span."""
    if not hasattr(crew, "tasks"):
        return

    for i, task in enumerate(crew.tasks):
        if hasattr(task, "execute") and not getattr(task, "_preval_original_execute", None):
            original_execute = task.execute

            @functools.wraps(original_execute)
            def traced_execute(
                *args: Any,
                _orig: Any = original_execute,
                _task: Any = task,
                _idx: int = i,
                _trace: Trace = trace,
                **kwargs: Any,
            ) -> Any:
                task_desc = _get_task_description(_task)
                agent_name = _get_task_agent_name(_task)

                span = Span(
                    trace_id=_trace.trace_id,
                    name=f"task.{_idx}.{agent_name}",
                    type="custom",
                    input_text=task_desc[:500] if task_desc else None,
                    _start_time_ns=time.perf_counter_ns(),
                )

                try:
                    result = _orig(*args, **kwargs)
                except Exception as exc:
                    span._finish()
                    span.set_error(str(exc))
                    _trace.add_span(span)
                    raise

                span._finish()

                # Capture output
                output_text = None
                if result is not None:
                    if hasattr(result, "raw"):
                        output_text = str(result.raw)
                    elif hasattr(result, "output"):
                        output_text = str(result.output)
                    else:
                        output_text = str(result)
                if output_text:
                    span.output_text = output_text[:500]

                _trace.add_span(span)
                return result

            task._preval_original_execute = original_execute  # type: ignore[attr-defined]
            task.execute = traced_execute  # type: ignore[assignment]


def _unpatch_tasks(crew: Any) -> None:
    """Restore original task execute methods."""
    if not hasattr(crew, "tasks"):
        return

    for task in crew.tasks:
        original = getattr(task, "_preval_original_execute", None)
        if original is not None:
            task.execute = original  # type: ignore[assignment]
            del task._preval_original_execute


def _get_task_description(task: Any) -> Optional[str]:
    """Extract description from a CrewAI task."""
    if hasattr(task, "description") and task.description:
        return str(task.description)
    if hasattr(task, "name") and task.name:
        return str(task.name)
    return None


def _get_task_agent_name(task: Any) -> str:
    """Extract agent name from a CrewAI task."""
    if hasattr(task, "agent") and task.agent:
        agent = task.agent
        if hasattr(agent, "role") and agent.role:
            return str(agent.role)
        if hasattr(agent, "name") and agent.name:
            return str(agent.name)
    return "unknown_agent"
