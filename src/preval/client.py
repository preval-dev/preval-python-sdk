"""Main PrevalObserve client for the Preval Observability SDK."""

from __future__ import annotations

import logging
from contextlib import contextmanager
from typing import Any, Dict, Generator, List, Optional

import httpx

from preval._context import _current_trace
from preval.trace import Modality, Trace
from preval.transport import AsyncBatchTransport

logger = logging.getLogger("preval")


class PrevalObserve:
    """Entry point for the Preval Observability SDK.

    Creates traces, manages the background transport, and provides
    auto-instrumentation for common providers.

    Args:
        api_key: Your Preval API key.
        project: Optional project identifier to tag all traces.
        base_url: API base URL (default: ``https://api.preval.dev``).
        flush_interval: Seconds between automatic batch flushes.
        max_batch_size: Max traces buffered before a flush is forced.

    Usage::

        observe = PrevalObserve(api_key="tk_...", project="my-bot")

        with observe.trace("call-42", modality="voice") as t:
            with t.span("stt", type="stt", provider="deepgram") as s:
                s.set_output("Hi there", confidence=0.97)

        observe.shutdown()
    """

    def __init__(
        self,
        api_key: str,
        project: Optional[str] = None,
        base_url: str = "https://api.preval.dev",
        flush_interval: float = 5.0,
        max_batch_size: int = 100,
    ) -> None:
        if not api_key:
            raise ValueError("api_key is required")

        self._api_key = api_key
        self._project = project
        self._project_id = project  # alias used by convenience methods
        self._base_url = base_url.rstrip("/")
        self._transport = AsyncBatchTransport(
            api_key=api_key,
            base_url=base_url,
            flush_interval=flush_interval,
            max_batch_size=max_batch_size,
        )
        self._is_shutdown = False

    def __enter__(self) -> "PrevalObserve":
        """Support ``with PrevalObserve(...) as observe:`` usage."""
        return self

    def __exit__(self, exc_type: Any, exc_val: Any, exc_tb: Any) -> None:
        """Shutdown transport on context manager exit."""
        self.shutdown()

    @contextmanager
    def trace(
        self,
        trace_id: str,
        modality: Modality = "voice",
        agent_name: Optional[str] = None,
        language: Optional[str] = None,
        metadata: Optional[Dict[str, Any]] = None,
    ) -> Generator[Trace, None, None]:
        """Create a new trace context.

        The trace is automatically finished and sent to the API when the
        context manager exits.

        Args:
            trace_id: Unique identifier for this trace (e.g. call SID).
            modality: Interaction type -- "voice", "chat", "email", or "workflow".
            agent_name: Name of the agent handling this interaction.
            language: Primary language (e.g. "en", "hi").
            metadata: Arbitrary key-value metadata.

        Yields:
            A :class:`~preval.trace.Trace` instance to record spans and events.
        """
        t = Trace(
            trace_id=trace_id,
            project_id=self._project,
            modality=modality,
            agent_name=agent_name,
            language=language,
            metadata=metadata or {},
        )
        token = _current_trace.set(t)
        try:
            yield t
        except Exception:
            t.status = "failed"
            raise
        finally:
            _current_trace.reset(token)
            t._finish()
            if not self._is_shutdown:
                self._transport.send(t.to_dict())

    def init_opentelemetry(self, app_name: str | None = None) -> None:
        """Initialize OpenLLMetry auto-instrumentation.

        This auto-instruments 20+ LLM providers (OpenAI, Anthropic, LangChain,
        Cohere, HuggingFace, etc.) and sends traces to the Preval backend
        via the OTLP endpoint.

        Usage::

            observe = PrevalObserve(api_key="th_...")
            observe.init_opentelemetry()
            # Now all OpenAI/Anthropic/LangChain calls are automatically traced

        Args:
            app_name: Application name for trace metadata.  Defaults to the
                ``project`` value passed at init time, or ``"preval-app"``.

        Requires the ``opentelemetry`` extra::

            pip install preval[opentelemetry]
        """
        try:
            from traceloop.sdk import Traceloop

            Traceloop.init(
                app_name=app_name or self._project or "preval-app",
                api_endpoint=f"{self._base_url}/v1/otel",
                headers={
                    "Authorization": f"Bearer {self._api_key}",
                    "X-API-Key": self._api_key,
                },
                disable_batch=False,
            )
            logger.info("OpenLLMetry initialized -- 20+ providers auto-instrumented")

            # Verify connection (non-blocking, best-effort)
            try:
                from opentelemetry import trace

                tracer = trace.get_tracer("preval-health-check")
                if tracer:
                    logger.info("OpenTelemetry tracer active")
            except Exception as exc:
                logger.warning("OpenTelemetry health check failed: %s", exc)
        except ImportError:
            logger.warning(
                "traceloop-sdk not installed. Run: pip install preval[opentelemetry]"
            )

    def instrument_openai(self) -> None:
        """Auto-instrument OpenAI chat completions.

        Monkey-patches ``openai.chat.completions.create`` so every call
        automatically produces an LLM span in the current trace.

        Must be called before any OpenAI API calls. Requires the ``openai``
        extra: ``pip install preval[openai]``.
        """
        from preval.integrations.openai_wrapper import instrument

        instrument(self)

    def instrument_deepgram(self) -> None:
        """Auto-instrument Deepgram transcription.

        Monkey-patches Deepgram's listen methods to automatically produce
        STT spans in the current trace.
        """
        from preval.integrations.deepgram_wrapper import instrument

        instrument(self)

    def langchain_handler(self) -> Any:
        """Create a LangChain callback handler for auto-tracing.

        Returns a ``PrevalCallbackHandler`` that can be passed to any
        LangChain chain or agent via ``config={"callbacks": [handler]}``.

        Requires the ``langchain`` extra: ``pip install preval[langchain]``.
        """
        from preval.integrations.langchain_wrapper import PrevalCallbackHandler

        return PrevalCallbackHandler(self)

    def wrap_openai_assistants(self, client: Any) -> Any:
        """Wrap an OpenAI client to auto-trace Assistants API calls.

        Returns a ``PrevalAssistantWrapper`` that proxies the client
        and instruments ``beta.threads.runs`` methods.

        Requires the ``openai-assistants`` extra:
        ``pip install preval[openai-assistants]``.

        Args:
            client: An ``openai.OpenAI`` client instance.

        Returns:
            A wrapped client with automatic tracing.
        """
        from preval.integrations.openai_assistants import PrevalAssistantWrapper

        return PrevalAssistantWrapper(client, self)

    # ---- HTTP helpers for convenience methods ----

    @property
    def _http_client(self) -> httpx.AsyncClient:
        """Lazily create an async HTTP client for API calls."""
        if not hasattr(self, "_async_client") or self._async_client is None:
            self._async_client = httpx.AsyncClient(
                base_url=self._base_url,
                headers={
                    "Authorization": f"Bearer {self._api_key}",
                    "Content-Type": "application/json",
                    "User-Agent": "preval-python/0.1.0",
                },
                timeout=30.0,
            )
        return self._async_client

    async def _get(self, path: str) -> Any:
        """Send an authenticated GET request and return JSON."""
        resp = await self._http_client.get(path)
        resp.raise_for_status()
        return resp.json()

    async def _post(self, path: str, body: Dict[str, Any]) -> Any:
        """Send an authenticated POST request and return JSON."""
        resp = await self._http_client.post(path, json=body)
        resp.raise_for_status()
        return resp.json()

    # ---- Query Assistant ----

    async def ask(self, question: str) -> dict:
        """Natural language query of your call data."""
        return await self._post("/api/query", {"question": question, "project_id": self._project_id})

    # ---- Playground ----

    async def playground_chat(
        self,
        messages: List[dict],
        model: str = "gpt-4o-mini",
        system_prompt: str = "",
        temperature: float = 0.7,
    ) -> dict:
        """Test a prompt in the playground."""
        return await self._post("/api/playground/chat", {
            "model": model,
            "system_prompt": system_prompt,
            "messages": messages,
            "temperature": temperature,
        })

    # ---- Test Execution ----

    async def run_test(self, test_case_id: str, voice_config: Optional[Dict[str, Any]] = None) -> dict:
        """Run a test case with optional voice configuration."""
        body: Dict[str, Any] = {"test_case_ids": [test_case_id], "mode": "voice"}
        if voice_config:
            body.update(voice_config)
        return await self._post(f"/api/tests/run-evaluators?project_id={self._project_id}", body)

    async def get_test_runs(self, test_id: str, limit: int = 20) -> List[dict]:
        """Get test run results."""
        return await self._get(f"/api/tests/{test_id}/runs?limit={limit}")

    # ---- Call Analysis ----

    async def get_call_analysis(self, trace_id: str) -> dict:
        """Get 5-tier analysis + Deepgram intelligence for a call."""
        return await self._get(f"/api/dashboard/calls/{trace_id}/analysis?project_id={self._project_id}")

    async def annotate_call(self, trace_id: str, rating: Optional[str] = None, comment: str = "") -> dict:
        """Add human annotation (thumbs up/down + comment) to a call."""
        return await self._post(f"/api/dashboard/calls/{trace_id}/annotate", {
            "project_id": self._project_id,
            "rating": rating,
            "comment": comment,
        })

    # ---- Improve ----

    async def analyze_failures(self, agent_name: str) -> dict:
        """Analyze failure patterns for an agent."""
        return await self._post(f"/api/improve/analyze?project_id={self._project_id}&agent_name={agent_name}", {})

    async def suggest_improvement(self, agent_name: str) -> dict:
        """Get AI-powered prompt improvement suggestions."""
        return await self._post(f"/api/improve/suggest?project_id={self._project_id}&agent_name={agent_name}", {})

    # ---- Personalities ----

    async def list_personalities(self) -> List[dict]:
        """List available test caller personalities."""
        return await self._get("/api/personalities")

    # ---- Rubric ----

    async def get_rubric(self) -> dict:
        """Get pass/fail rubric rules."""
        return await self._get(f"/api/evaluations/rubric?project_id={self._project_id}")

    async def save_rubric(self, rules: List[dict]) -> dict:
        """Save pass/fail rubric rules."""
        return await self._post("/api/evaluations/rubric", {
            "project_id": self._project_id,
            "rules": rules,
        })

    def flush(self) -> None:
        """Force flush all pending traces to the API.

        Blocks until the current buffer has been sent.
        """
        self._transport.flush()

    def shutdown(self) -> None:
        """Flush remaining traces and shut down the background transport.

        After calling this method the client cannot send more traces.
        """
        self._is_shutdown = True
        self._transport.shutdown()
        # Close the async HTTP client if it was created
        if hasattr(self, "_async_client") and self._async_client is not None:
            try:
                import asyncio
                loop = asyncio.get_event_loop()
                if loop.is_running():
                    loop.create_task(self._async_client.aclose())
                else:
                    loop.run_until_complete(self._async_client.aclose())
            except Exception:
                pass
            self._async_client = None
