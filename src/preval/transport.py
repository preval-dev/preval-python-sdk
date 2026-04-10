"""Async batch transport for sending trace data to the Preval API.

Uses a background daemon thread to flush events periodically or when the
batch reaches max size. All public methods are thread-safe.
"""

from __future__ import annotations

import gzip
import json
import logging
import queue
import threading
import time
from typing import Any, Dict, List, Optional

import httpx

logger = logging.getLogger("preval.transport")

_DEFAULT_TIMEOUT = 10.0
_MAX_RETRIES = 3
_INITIAL_BACKOFF = 0.5  # seconds


class AsyncBatchTransport:
    """Background batch transport that sends trace data to the ingest API.

    Events are queued in a thread-safe buffer and flushed either when
    ``max_batch_size`` is reached or every ``flush_interval`` seconds,
    whichever comes first. Payloads are gzip-compressed before sending.

    Args:
        api_key: API key for authentication.
        base_url: Base URL of the Preval API.
        flush_interval: Seconds between automatic flushes.
        max_batch_size: Maximum events before a flush is triggered.
    """

    def __init__(
        self,
        api_key: str,
        base_url: str = "https://api.preval.dev",
        flush_interval: float = 5.0,
        max_batch_size: int = 100,
    ) -> None:
        self._api_key = api_key
        self._base_url = base_url.rstrip("/")
        self._flush_interval = flush_interval
        self._max_batch_size = max_batch_size

        self._queue: queue.Queue[Dict[str, Any]] = queue.Queue()
        self._pending_count = 0
        self._count_lock = threading.Lock()
        self._shutdown_event = threading.Event()
        self._flush_requested = threading.Event()

        try:
            self._client = httpx.Client(
                base_url=self._base_url,
                timeout=_DEFAULT_TIMEOUT,
                headers={
                    "X-API-Key": self._api_key,
                    "Authorization": f"Bearer {self._api_key}",
                    "Content-Type": "application/json",
                    "Content-Encoding": "gzip",
                    "User-Agent": "preval-python/0.1.0",
                },
            )
        except Exception:
            self._client = None  # type: ignore[assignment]
            logger.error("Failed to create httpx client; transport will not send data")
            raise

        self._thread = threading.Thread(
            target=self._run_loop,
            name="preval-transport",
            daemon=True,
        )
        self._thread.start()

    def send(self, trace_data: Dict[str, Any]) -> None:
        """Add a trace payload to the outgoing queue.

        This method returns immediately and never blocks the caller.

        Args:
            trace_data: Serialized trace dictionary.
        """
        if self._shutdown_event.is_set():
            logger.warning("Transport is shut down; dropping trace %s", trace_data.get("trace_id"))
            return
        self._queue.put(trace_data)
        with self._count_lock:
            self._pending_count += 1
            if self._pending_count >= self._max_batch_size:
                self._flush_requested.set()

    def flush(self) -> None:
        """Force an immediate flush of all pending events.

        Blocks until the current batch has been sent (or fails).
        """
        self._flush_requested.set()
        # Give the background thread a moment to process
        # We wait up to 2x the timeout to ensure it completes
        deadline = time.monotonic() + _DEFAULT_TIMEOUT * 2
        while not self._queue.empty() and time.monotonic() < deadline:
            time.sleep(0.05)

    def shutdown(self) -> None:
        """Flush remaining events and stop the background thread.

        Blocks until the thread has exited or 10 seconds have elapsed.
        """
        self._shutdown_event.set()
        self._flush_requested.set()
        self._thread.join(timeout=10.0)
        # Final drain in calling thread in case background thread exited early
        self._drain_and_send()
        if self._client is not None:
            try:
                self._client.close()
            except Exception:
                pass
            self._client = None  # type: ignore[assignment]

    def __del__(self) -> None:
        """Safety net: close httpx client if not already shut down."""
        client = getattr(self, "_client", None)
        if client is not None:
            try:
                client.close()
            except Exception:
                pass

    # ---- internal ----

    def _run_loop(self) -> None:
        """Background loop: wait for flush signal or interval, then send."""
        while not self._shutdown_event.is_set():
            triggered = self._flush_requested.wait(timeout=self._flush_interval)
            if triggered:
                self._flush_requested.clear()
            self._drain_and_send()

    def _drain_and_send(self) -> None:
        """Drain the queue into batches and send them."""
        batch: List[Dict[str, Any]] = []
        drained = 0
        while True:
            try:
                item = self._queue.get_nowait()
                batch.append(item)
                drained += 1
                if len(batch) >= self._max_batch_size:
                    self._send_batch(batch)
                    batch = []
            except queue.Empty:
                break
        if batch:
            self._send_batch(batch)
        if drained:
            with self._count_lock:
                self._pending_count = max(0, self._pending_count - drained)

    def _send_batch(self, batch: List[Dict[str, Any]]) -> None:
        """Send a batch of traces to the ingest endpoint with retry logic.

        Retries up to ``_MAX_RETRIES`` times with exponential backoff.
        Payloads are gzip-compressed.
        """
        payload = json.dumps({"traces": batch}).encode("utf-8")
        compressed = gzip.compress(payload)

        backoff = _INITIAL_BACKOFF
        for attempt in range(1, _MAX_RETRIES + 1):
            try:
                response = self._client.post(
                    "/v1/ingest",
                    content=compressed,
                )
                if response.status_code < 300:
                    logger.debug(
                        "Sent batch of %d traces (%d bytes compressed)",
                        len(batch),
                        len(compressed),
                    )
                    return
                if response.status_code < 500:
                    # Client error -- retrying won't help
                    logger.error(
                        "Ingest rejected batch (HTTP %d): %s",
                        response.status_code,
                        response.text[:200],
                    )
                    return
                logger.warning(
                    "Ingest server error (HTTP %d), attempt %d/%d",
                    response.status_code,
                    attempt,
                    _MAX_RETRIES,
                )
            except httpx.HTTPError as exc:
                logger.warning(
                    "Ingest network error on attempt %d/%d: %s",
                    attempt,
                    _MAX_RETRIES,
                    exc,
                )

            if attempt < _MAX_RETRIES:
                time.sleep(backoff)
                backoff *= 2

        logger.error("Failed to send batch of %d traces after %d attempts", len(batch), _MAX_RETRIES)
