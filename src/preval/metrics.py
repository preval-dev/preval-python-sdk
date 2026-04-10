"""Built-in metric calculators for Preval traces.

All functions accept a :class:`~preval.trace.Trace` and return computed
metrics. They are pure functions with no side effects and can be called
at any time after the trace is finished.
"""

from __future__ import annotations

from typing import List, Optional

from preval.trace import Trace


def calculate_e2e_latency(trace: Trace) -> Optional[int]:
    """Total end-to-end latency of the trace in milliseconds.

    Returns None if the trace has not ended yet.
    """
    if trace.started_at and trace.ended_at:
        delta = trace.ended_at - trace.started_at
        return int(delta.total_seconds() * 1000)
    return None


def calculate_stt_latency(trace: Trace) -> Optional[int]:
    """Average STT span duration in milliseconds.

    Returns None if no STT spans are present.
    """
    stt_spans = [s for s in trace.spans if s.type == "stt" and s.duration_ms is not None]
    if not stt_spans:
        return None
    return int(sum(s.duration_ms for s in stt_spans) / len(stt_spans))  # type: ignore[arg-type]


def calculate_llm_ttft(trace: Trace) -> Optional[int]:
    """Average LLM span duration (proxy for time-to-first-token) in milliseconds.

    For streaming, the span should measure time until first token arrives.
    Returns None if no LLM spans are present.
    """
    llm_spans = [s for s in trace.spans if s.type == "llm" and s.duration_ms is not None]
    if not llm_spans:
        return None
    return int(sum(s.duration_ms for s in llm_spans) / len(llm_spans))  # type: ignore[arg-type]


def calculate_tts_latency(trace: Trace) -> Optional[int]:
    """Average TTS span duration in milliseconds.

    Returns None if no TTS spans are present.
    """
    tts_spans = [s for s in trace.spans if s.type == "tts" and s.duration_ms is not None]
    if not tts_spans:
        return None
    return int(sum(s.duration_ms for s in tts_spans) / len(tts_spans))  # type: ignore[arg-type]


def calculate_turn_count(trace: Trace) -> int:
    """Count conversation turns based on events.

    Counts events with type "user_spoke" or "user_message" as turn boundaries.
    Falls back to counting LLM spans if no turn events are recorded.
    """
    turn_events = [
        e for e in trace.events if e.event_type in ("user_spoke", "user_message", "agent_response")
    ]
    if turn_events:
        return len(turn_events)
    # Fallback: each LLM span is roughly one turn
    return len([s for s in trace.spans if s.type == "llm"])


def calculate_interruption_count(trace: Trace) -> int:
    """Count user interruptions during agent speech.

    Looks for events with type "interruption" or "barge_in".
    """
    return len([e for e in trace.events if e.event_type in ("interruption", "barge_in")])


def calculate_talk_to_listen_ratio(trace: Trace) -> Optional[float]:
    """Ratio of agent talk time to user talk time.

    Computed from TTS span durations (agent) vs STT span durations (user).
    Returns None if either side has zero duration.
    """
    agent_ms = sum(s.duration_ms for s in trace.spans if s.type == "tts" and s.duration_ms)
    user_ms = sum(s.duration_ms for s in trace.spans if s.type == "stt" and s.duration_ms)
    if user_ms == 0:
        return None
    return round(agent_ms / user_ms, 3)


def calculate_silence_gaps(trace: Trace) -> List[int]:
    """Detect silence gaps between consecutive spans in milliseconds.

    A gap is defined as time between one span ending and the next span
    starting. Only gaps > 100ms are included (to filter out noise).

    Returns a list of gap durations sorted chronologically.
    """
    if len(trace.spans) < 2:
        return []

    sorted_spans = sorted(trace.spans, key=lambda s: s.started_at)
    gaps: List[int] = []

    for i in range(1, len(sorted_spans)):
        prev = sorted_spans[i - 1]
        curr = sorted_spans[i]
        if prev.duration_ms is not None:
            from datetime import timedelta
            prev_end = prev.started_at + timedelta(milliseconds=prev.duration_ms)
            gap_ms = int((curr.started_at - prev_end).total_seconds() * 1000)
            if gap_ms > 100:
                gaps.append(gap_ms)

    return gaps


def calculate_total_cost(trace: Trace) -> float:
    """Sum of all span costs in the trace.

    Returns 0.0 if no spans have cost data.
    """
    return sum(s.cost for s in trace.spans if s.cost is not None)


def calculate_stt_confidence_avg(trace: Trace) -> Optional[float]:
    """Average STT confidence score across all STT spans.

    Returns None if no STT spans have confidence data.
    """
    confidences = [s.confidence for s in trace.spans if s.type == "stt" and s.confidence is not None]
    if not confidences:
        return None
    return round(sum(confidences) / len(confidences), 4)
