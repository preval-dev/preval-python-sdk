"""LiveKit VoicePipelineAgent integration for Preval.

Auto-captures STT, LLM, and TTS events from a LiveKit VoicePipelineAgent
and records them as spans in a Preval trace.

Usage::

    from livekit.agents import VoicePipelineAgent
    from preval import PrevalObserve
    from preval.integrations.livekit import PrevalLiveKitPlugin

    observe = PrevalObserve(api_key="your-api-key", project="voice-bot")
    plugin = PrevalLiveKitPlugin(observe)

    agent = VoicePipelineAgent(...)
    plugin.attach(agent, trace_id="room-abc")
"""

from __future__ import annotations

import logging
import time
from datetime import datetime, timezone
from typing import TYPE_CHECKING, Any, Optional

from preval.trace import Span, Trace

if TYPE_CHECKING:
    from preval.client import PrevalObserve

logger = logging.getLogger("preval.integrations.livekit")


class PrevalLiveKitPlugin:
    """LiveKit VoicePipelineAgent plugin that auto-captures pipeline events.

    Hooks into the agent's event system to record STT, LLM, and TTS spans
    along with conversation events (user speech, interruptions, etc.).

    Args:
        observe: A configured PrevalObserve client instance.
        agent_name: Optional agent name to tag traces with.
    """

    def __init__(self, observe: PrevalObserve, agent_name: Optional[str] = None) -> None:
        self._observe = observe
        self._agent_name = agent_name
        self._active_traces: dict[str, Trace] = {}
        self._pending_spans: dict[str, dict[str, Any]] = {}

    def attach(
        self,
        agent: Any,
        trace_id: str,
        language: Optional[str] = None,
        metadata: Optional[dict[str, Any]] = None,
    ) -> Trace:
        """Attach to a VoicePipelineAgent and start tracing.

        Registers event listeners on the agent for STT, LLM, TTS,
        and user speech events.

        Args:
            agent: A ``livekit.agents.VoicePipelineAgent`` instance.
            trace_id: Unique identifier for this trace (e.g. room name).
            language: Primary language of the interaction.
            metadata: Additional metadata for the trace.

        Returns:
            The created Trace instance.
        """
        trace = Trace(
            trace_id=trace_id,
            project_id=self._observe._project,
            modality="voice",
            agent_name=self._agent_name,
            language=language,
            metadata=metadata or {},
        )
        trace.metadata["source"] = "livekit-plugin"
        self._active_traces[trace_id] = trace

        # Register event handlers
        self._register_events(agent, trace_id)

        logger.info("Attached PrevalLiveKitPlugin to agent for trace %s", trace_id)
        return trace

    def detach(self, trace_id: str) -> Optional[Trace]:
        """Detach from the agent and finalize the trace.

        Sends the completed trace to the Preval API.

        Args:
            trace_id: The trace identifier passed to ``attach()``.

        Returns:
            The finalized Trace, or None if not found.
        """
        trace = self._active_traces.pop(trace_id, None)
        if trace is None:
            logger.warning("No active trace found for %s", trace_id)
            return None

        trace._finish()
        self._observe._transport.send(trace.to_dict())
        logger.info("Detached and sent trace %s with %d spans", trace_id, len(trace.spans))
        return trace

    def _register_events(self, agent: Any, trace_id: str) -> None:
        """Register event listeners on the VoicePipelineAgent.

        Handles events:
        - ``user_speech_committed``: Records user speech events.
        - ``agent_speech_committed``: Records agent speech events.
        - ``user_started_speaking``: Detects interruptions during agent speech.
        - ``function_calls_collected``: Records tool call spans.
        """

        @agent.on("user_speech_committed")
        def on_user_speech(msg: Any) -> None:
            trace = self._active_traces.get(trace_id)
            if trace is None:
                return
            text = getattr(msg, "text", str(msg)) if msg else ""
            turn = len([e for e in trace.events if e.event_type == "user_spoke"]) + 1

            # Create STT span
            span = Span(
                trace_id=trace_id,
                name="livekit-stt",
                type="stt",
                status="ok",
                output_text=text[:500] if text else None,
            )
            trace.spans.append(span)
            trace.event("user_spoke", turn_number=turn, properties={"text": text[:500] if text else ""})

        @agent.on("agent_speech_committed")
        def on_agent_speech(msg: Any) -> None:
            trace = self._active_traces.get(trace_id)
            if trace is None:
                return
            text = getattr(msg, "text", str(msg)) if msg else ""
            turn = len([e for e in trace.events if e.event_type == "agent_response"]) + 1

            # Create TTS span
            span = Span(
                trace_id=trace_id,
                name="livekit-tts",
                type="tts",
                status="ok",
                input_text=text[:500] if text else None,
            )
            trace.spans.append(span)
            trace.event("agent_response", turn_number=turn, properties={"text": text[:500] if text else ""})

        @agent.on("user_started_speaking")
        def on_interruption() -> None:
            trace = self._active_traces.get(trace_id)
            if trace is None:
                return
            # Check if agent was speaking (heuristic: recent agent_response event)
            recent_events = trace.events[-3:] if trace.events else []
            was_agent_speaking = any(e.event_type == "agent_response" for e in recent_events)
            if was_agent_speaking:
                trace.event("interruption", properties={"type": "barge_in"})

        @agent.on("function_calls_collected")
        def on_tool_calls(calls: Any) -> None:
            trace = self._active_traces.get(trace_id)
            if trace is None:
                return
            call_list = calls if isinstance(calls, list) else [calls]
            for call in call_list:
                fn_name = getattr(call, "function_name", getattr(call, "name", "unknown"))
                span = Span(
                    trace_id=trace_id,
                    name=f"tool.{fn_name}",
                    type="tool",
                    status="ok",
                )
                trace.spans.append(span)
                trace.event("tool_call", properties={"function": fn_name})
