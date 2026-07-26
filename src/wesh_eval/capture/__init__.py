"""Inline capture (Surface 1) — spec 02 §1.1."""

from __future__ import annotations

from .inline import SpanRecorder, TraceContext, trace

__all__ = ["trace", "TraceContext", "SpanRecorder"]
