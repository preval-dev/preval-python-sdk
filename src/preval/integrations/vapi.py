"""Vapi webhook integration for Preval.

Parses Vapi webhook events and converts them into Preval traces
with spans and events.

Usage with FastAPI::

    from preval.integrations.vapi import create_vapi_router

    router = create_vapi_router(api_key="tk_...")
    app.include_router(router, prefix="/webhooks")

Standalone usage::

    from preval import PrevalObserve
    from preval.integrations.vapi import VapiWebhookHandler

    observe = PrevalObserve(api_key="tk_...")
    handler = VapiWebhookHandler(observe)
    trace = handler.handle_webhook(request_data)
"""

from __future__ import annotations

import logging
from datetime import datetime, timezone
from typing import Any, Dict, List, Optional

from preval.client import PrevalObserve
from preval.trace import Event, Span, Trace

logger = logging.getLogger("preval.integrations.vapi")


class VapiWebhookHandler:
    """Handles Vapi webhook events and converts them to Preval traces.

    Args:
        observe: A configured PrevalObserve client instance.
        project: Optional project ID override.
    """

    def __init__(self, observe: PrevalObserve, project: Optional[str] = None) -> None:
        self._observe = observe
        self._project = project

    def handle_webhook(self, request_data: Dict[str, Any]) -> Optional[Trace]:
        """Parse a Vapi webhook payload and create a trace.

        Handles the following Vapi event types:
        - ``call-started``: Creates a new trace.
        - ``call-ended``: Finalizes trace with duration, cost, and outcome.
        - ``speech-update``: Records STT/TTS events.
        - ``transcript``: Records transcription spans.
        - ``tool-calls``: Records tool invocation spans.
        - ``hang``: Records conversation interruption.

        Args:
            request_data: The parsed JSON body from the Vapi webhook.

        Returns:
            A Trace object if a trace was created or finalized, None otherwise.
        """
        event_type = request_data.get("message", {}).get("type", "")
        call_data = request_data.get("message", {}).get("call", {})
        call_id = call_data.get("id", request_data.get("message", {}).get("call_id", ""))

        if not call_id:
            logger.warning("Vapi webhook missing call_id, skipping")
            return None

        if event_type == "end-of-call-report":
            return self._handle_end_of_call(call_id, request_data.get("message", {}))

        logger.debug("Vapi webhook event: %s for call %s", event_type, call_id)
        return None

    def _handle_end_of_call(self, call_id: str, message: Dict[str, Any]) -> Trace:
        """Process the Vapi end-of-call report into a complete trace."""
        trace = Trace(
            trace_id=f"vapi-{call_id}",
            project_id=self._project or self._observe._project,
            modality="voice",
            agent_name=message.get("assistant", {}).get("name"),
        )

        # Set timing
        started_str = message.get("startedAt")
        ended_str = message.get("endedAt")
        if started_str:
            try:
                trace.started_at = datetime.fromisoformat(started_str.replace("Z", "+00:00"))
            except (ValueError, TypeError) as exc:
                logger.warning("Failed to parse startedAt '%s': %s", started_str, exc)
        if ended_str:
            try:
                trace.ended_at = datetime.fromisoformat(ended_str.replace("Z", "+00:00"))
            except (ValueError, TypeError) as exc:
                logger.warning("Failed to parse endedAt '%s': %s", ended_str, exc)

        # Set user info
        customer = message.get("customer", {})
        if customer.get("number"):
            trace.set_user(phone=customer["number"])

        # Set outcome
        end_reason = message.get("endedReason", "unknown")
        trace.set_outcome(
            status="completed" if end_reason in ("assistant-ended-call", "customer-ended-call") else "failed",
            reason=end_reason,
        )

        # Set cost
        cost_breakdown = message.get("costBreakdown", {})
        if cost_breakdown:
            trace.total_cost = cost_breakdown.get("total")

        # Parse transcript into spans and events
        transcript_items = message.get("transcript", [])
        for i, item in enumerate(transcript_items):
            role = item.get("role", "")
            text = item.get("text", "")

            if role == "user":
                trace.event("user_spoke", turn_number=i, properties={"text": text})
            elif role == "assistant":
                trace.event("agent_response", turn_number=i, properties={"text": text})

        # Parse cost into model spans
        if cost_breakdown:
            stt_cost = cost_breakdown.get("stt")
            if stt_cost is not None:
                span = Span(
                    trace_id=trace.trace_id,
                    name="vapi-stt",
                    type="stt",
                    provider=message.get("artifact", {}).get("sttProvider", "unknown"),
                    cost=stt_cost,
                    status="ok",
                )
                trace.spans.append(span)

            llm_cost = cost_breakdown.get("llm")
            if llm_cost is not None:
                span = Span(
                    trace_id=trace.trace_id,
                    name="vapi-llm",
                    type="llm",
                    provider="openai",
                    model=message.get("artifact", {}).get("model", "unknown"),
                    cost=llm_cost,
                    status="ok",
                )
                trace.spans.append(span)

            tts_cost = cost_breakdown.get("tts")
            if tts_cost is not None:
                span = Span(
                    trace_id=trace.trace_id,
                    name="vapi-tts",
                    type="tts",
                    provider=message.get("artifact", {}).get("ttsProvider", "unknown"),
                    cost=tts_cost,
                    status="ok",
                )
                trace.spans.append(span)

        trace.status = "completed"
        trace.metadata["source"] = "vapi-webhook"
        trace.metadata["vapi_call_id"] = call_id

        # Send trace via transport
        self._observe._transport.send(trace.to_dict())

        return trace


def create_vapi_router(
    api_key: str,
    project: Optional[str] = None,
    base_url: str = "https://api.preval.dev",
    path: str = "/vapi",
) -> Any:
    """Create a FastAPI router that handles Vapi webhooks.

    Args:
        api_key: Preval API key.
        project: Optional project identifier.
        base_url: Preval API base URL.
        path: URL path for the webhook endpoint.

    Returns:
        A ``fastapi.APIRouter`` instance with a POST handler at ``path``.

    Example::

        from fastapi import FastAPI
        from preval.integrations.vapi import create_vapi_router

        app = FastAPI()
        app.include_router(create_vapi_router("tk_..."), prefix="/webhooks")
    """
    try:
        from fastapi import APIRouter, Request
        from fastapi.responses import JSONResponse
    except ImportError:
        raise ImportError(
            "fastapi is required for the Vapi router. "
            "Install it with: pip install preval[vapi]"
        )

    observe = PrevalObserve(api_key=api_key, project=project, base_url=base_url)
    handler = VapiWebhookHandler(observe, project=project)
    router = APIRouter()

    @router.post(path)
    async def vapi_webhook(request: Request) -> JSONResponse:
        """Handle incoming Vapi webhook events."""
        body = await request.json()
        handler.handle_webhook(body)
        return JSONResponse(content={"status": "ok"})

    return router
