"""Shared context variable for tracking the active trace.

Uses ``contextvars.ContextVar`` so it works correctly in both threaded
and async (asyncio) code.
"""

from __future__ import annotations

from contextvars import ContextVar
from typing import TYPE_CHECKING, Optional

if TYPE_CHECKING:
    from preval.trace import Trace

_current_trace: ContextVar[Optional["Trace"]] = ContextVar(
    "preval_current_trace", default=None
)
