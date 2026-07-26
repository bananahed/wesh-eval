"""Evidence ledger — reference-free grounding (spec 03 §2).

Deterministic structured-state tracking + user-declared invariants (verdict
authority), value provenance, prompt/harness hygiene, and efficiency/structural
findings; plus an optional NLI prose-suggestion layer that never gates a run.
"""

from __future__ import annotations

from .runner import run_ledger
from .state import StateTimeline, build_timeline

__all__ = ["run_ledger", "build_timeline", "StateTimeline"]
