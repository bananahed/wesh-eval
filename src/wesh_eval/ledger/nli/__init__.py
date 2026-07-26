"""Optional NLI prose-suggestion layer (spec 03 §2.4) — never gates a run."""

from __future__ import annotations

from .base import NLIClassifier, get_classifier

__all__ = ["NLIClassifier", "get_classifier"]
