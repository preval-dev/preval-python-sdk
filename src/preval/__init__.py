"""Preval Observability SDK.

Trace and monitor voice, chat, and workflow AI agents with zero-overhead
async batching and automatic instrumentation.

Usage::

    from preval import PrevalObserve

    observe = PrevalObserve(api_key="your-api-key", project="my-project")

    with observe.trace("call-123", modality="voice", agent_name="support-bot") as t:
        with t.span("transcribe", type="stt", provider="deepgram") as s:
            s.set_output("Hello, how can I help?", confidence=0.95)
        with t.span("generate", type="llm", provider="openai", model="gpt-4o") as s:
            s.set_output("I can help you with that.")
            s.set_tokens(input=120, output=45)

    observe.shutdown()
"""

from preval._context import _current_trace
from preval._version import __version__
from preval.client import PrevalObserve
from preval.trace import Event, Span, Trace

__all__ = ["PrevalObserve", "Trace", "Span", "Event", "_current_trace", "init", "__version__"]


def init(api_key: str, project: str | None = None, **kwargs) -> PrevalObserve:
    """Quick-start entry point.

    Usage::

        import preval
        p = preval.init(api_key="your-api-key", project="my-project")
        p.init_opentelemetry()
        # All OpenAI/LangChain calls are now auto-traced
    """
    return PrevalObserve(api_key=api_key, project=project, **kwargs)
