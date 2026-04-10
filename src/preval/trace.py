"""Trace, Span, and Event data classes for the Preval SDK."""

from __future__ import annotations

import threading
import time
import uuid
from contextlib import contextmanager
from dataclasses import dataclass, field
from datetime import datetime, timezone
from typing import Any, Dict, Generator, List, Literal, Optional


SpanType = Literal["stt", "llm", "tts", "tool", "retrieval", "custom"]
Modality = Literal["voice", "chat", "email", "workflow"]
TraceStatus = Literal["in_progress", "completed", "failed", "cancelled"]


@dataclass
class Event:
    """A discrete event within a trace (e.g. user_spoke, agent_responded, interrupt)."""

    event_id: str = field(default_factory=lambda: uuid.uuid4().hex)
    trace_id: str = ""
    event_type: str = ""
    timestamp: datetime = field(default_factory=lambda: datetime.now(timezone.utc))
    turn_number: Optional[int] = None
    properties: Dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> Dict[str, Any]:
        """Serialize to dictionary for transport."""
        return {
            "event_id": self.event_id,
            "trace_id": self.trace_id,
            "event_type": self.event_type,
            "timestamp": self.timestamp.isoformat(),
            "turn_number": self.turn_number,
            "properties": self.properties,
        }


@dataclass
class Span:
    """A timed operation within a trace (STT, LLM, TTS, tool call, etc.)."""

    span_id: str = field(default_factory=lambda: uuid.uuid4().hex)
    trace_id: str = ""
    parent_span_id: Optional[str] = None
    name: str = ""
    type: SpanType = "custom"
    provider: Optional[str] = None
    model: Optional[str] = None
    started_at: datetime = field(default_factory=lambda: datetime.now(timezone.utc))
    duration_ms: Optional[int] = None
    status: Literal["ok", "error"] = "ok"
    input_text: Optional[str] = None
    output_text: Optional[str] = None
    tokens_in: Optional[int] = None
    tokens_out: Optional[int] = None
    cost: Optional[float] = None
    confidence: Optional[float] = None
    error_message: Optional[str] = None

    _start_time_ns: int = field(default=0, repr=False, compare=False)

    def set_output(self, text: str, confidence: Optional[float] = None) -> None:
        """Record the output text and optional confidence score."""
        self.output_text = text
        if confidence is not None:
            self.confidence = confidence

    def set_tokens(self, input: int, output: int) -> None:
        """Record token usage for LLM spans."""
        self.tokens_in = input
        self.tokens_out = output

    def set_cost(self, cost: float) -> None:
        """Record the monetary cost of this span."""
        self.cost = cost

    def set_error(self, message: str) -> None:
        """Mark this span as errored with a message."""
        self.status = "error"
        self.error_message = message

    def _finish(self) -> None:
        """Compute duration from start time. Called automatically by context manager."""
        if self._start_time_ns > 0:
            elapsed_ns = time.perf_counter_ns() - self._start_time_ns
            self.duration_ms = int(elapsed_ns / 1_000_000)

    def to_dict(self) -> Dict[str, Any]:
        """Serialize to dictionary for transport."""
        return {
            "span_id": self.span_id,
            "trace_id": self.trace_id,
            "parent_span_id": self.parent_span_id,
            "name": self.name,
            "type": self.type,
            "provider": self.provider,
            "model": self.model,
            "started_at": self.started_at.isoformat(),
            "duration_ms": self.duration_ms,
            "status": self.status,
            "input_text": self.input_text,
            "output_text": self.output_text,
            "tokens_in": self.tokens_in,
            "tokens_out": self.tokens_out,
            "cost": self.cost,
            "confidence": self.confidence,
            "error_message": self.error_message,
        }


@dataclass
class Trace:
    """A complete trace representing one agent interaction (call, chat session, workflow run)."""

    trace_id: str = ""
    project_id: Optional[str] = None
    modality: Modality = "voice"
    agent_name: Optional[str] = None
    language: Optional[str] = None
    started_at: datetime = field(default_factory=lambda: datetime.now(timezone.utc))
    ended_at: Optional[datetime] = None
    status: TraceStatus = "in_progress"
    quality_score: Optional[float] = None
    total_cost: Optional[float] = None
    user_phone: Optional[str] = None
    user_email: Optional[str] = None
    user_id: Optional[str] = None
    outcome_status: Optional[str] = None
    outcome_reason: Optional[str] = None
    metadata: Dict[str, Any] = field(default_factory=dict)
    spans: List[Span] = field(default_factory=list)
    events: List[Event] = field(default_factory=list)

    _active_span_stack: List[str] = field(default_factory=list, repr=False, compare=False)
    _lock: threading.Lock = field(default_factory=threading.Lock, repr=False, compare=False)

    @contextmanager
    def span(
        self,
        name: str,
        type: SpanType = "custom",
        provider: Optional[str] = None,
        model: Optional[str] = None,
        input_text: Optional[str] = None,
    ) -> Generator[Span, None, None]:
        """Create a timed span within this trace.

        Usage::

            with trace.span("transcribe", type="stt", provider="deepgram") as s:
                result = stt_engine.transcribe(audio)
                s.set_output(result.text, confidence=result.confidence)
        """
        with self._lock:
            parent_span_id = self._active_span_stack[-1] if self._active_span_stack else None
            s = Span(
                trace_id=self.trace_id,
                parent_span_id=parent_span_id,
                name=name,
                type=type,
                provider=provider,
                model=model,
                input_text=input_text,
                _start_time_ns=time.perf_counter_ns(),
            )
            self._active_span_stack.append(s.span_id)
        try:
            yield s
        except Exception as exc:
            s.set_error(str(exc))
            raise
        finally:
            s._finish()
            with self._lock:
                self._active_span_stack.pop()
                self.spans.append(s)

    def add_span(self, span: Span) -> None:
        """Add a pre-built span to this trace in a thread-safe manner."""
        span.trace_id = self.trace_id
        with self._lock:
            self.spans.append(span)

    def event(
        self,
        event_type: str,
        turn_number: Optional[int] = None,
        properties: Optional[Dict[str, Any]] = None,
    ) -> Event:
        """Record a discrete event in the trace timeline.

        Args:
            event_type: Type of event (e.g. "user_spoke", "interrupt", "transfer").
            turn_number: Optional conversation turn number.
            properties: Arbitrary key-value properties for the event.

        Returns:
            The created Event instance.
        """
        evt = Event(
            trace_id=self.trace_id,
            event_type=event_type,
            turn_number=turn_number,
            properties=properties or {},
        )
        self.events.append(evt)
        return evt

    def set_user(
        self,
        phone: Optional[str] = None,
        email: Optional[str] = None,
        user_id: Optional[str] = None,
    ) -> None:
        """Attach user identity to this trace."""
        if phone is not None:
            self.user_phone = phone
        if email is not None:
            self.user_email = email
        if user_id is not None:
            self.user_id = user_id

    def set_outcome(self, status: str, reason: Optional[str] = None) -> None:
        """Record the business outcome of this interaction.

        Args:
            status: Outcome status (e.g. "resolved", "escalated", "abandoned").
            reason: Optional human-readable reason.
        """
        self.outcome_status = status
        self.outcome_reason = reason

    def set_metadata(self, **kwargs: Any) -> None:
        """Merge additional metadata into the trace."""
        self.metadata.update(kwargs)

    def _finish(self) -> None:
        """Mark the trace as completed. Called automatically by the context manager."""
        self.ended_at = datetime.now(timezone.utc)
        if self.status == "in_progress":
            has_errors = any(s.status == "error" for s in self.spans)
            self.status = "failed" if has_errors else "completed"
        # Sum costs from spans
        costs = [s.cost for s in self.spans if s.cost is not None]
        if costs:
            self.total_cost = sum(costs)

    def to_dict(self) -> Dict[str, Any]:
        """Serialize to dictionary for transport."""
        return {
            "trace_id": self.trace_id,
            "project_id": self.project_id,
            "modality": self.modality,
            "agent_name": self.agent_name,
            "language": self.language,
            "started_at": self.started_at.isoformat(),
            "ended_at": self.ended_at.isoformat() if self.ended_at else None,
            "status": self.status,
            "quality_score": self.quality_score,
            "total_cost": self.total_cost,
            "user_phone": self.user_phone,
            "user_email": self.user_email,
            "user_id": self.user_id,
            "outcome_status": self.outcome_status,
            "outcome_reason": self.outcome_reason,
            "metadata": self.metadata,
            "spans": [s.to_dict() for s in self.spans],
            "events": [e.to_dict() for e in self.events],
        }
