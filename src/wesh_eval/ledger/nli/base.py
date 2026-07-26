"""Optional prose-suggestion interface — NEVER gates a run (spec 03 §2.4).

Free text cannot be checked deterministically, and we will not restructure it
(03 §2.1). The only option for prose is a model, so if the user opts in, a small
discriminative NLI/grounding classifier scores an (evidence, claim) pair as
SUPPORTED / CONTRADICTED / UNSUPPORTED, reference-locked to evidence the run
produced.

Its output is a SUGGESTION shown to a human — it can never fail a run. All verdict
authority lives in the deterministic structured layer (invariants/provenance).
"""

from __future__ import annotations

from typing import Protocol, runtime_checkable


@runtime_checkable
class NLIClassifier(Protocol):
    """A discriminative entailment classifier (not a generative judge)."""

    def classify(self, evidence: str, claim: str) -> tuple[str, float]:
        """Return (label, confidence) where label in
        {"supported", "contradicted", "unsupported"}. Deterministic (greedy)."""
        ...


def get_classifier(model: str | None) -> NLIClassifier | None:
    """Load the configured local NLI classifier, or None if unavailable.

    Requires the [grounding] extra. Returns None (never raises) when the extra or
    model is not present, so the suggestion layer simply no-ops.
    """
    if not model:
        return None
    try:
        from .local_nli import LocalNLI
    except ImportError:
        return None
    try:
        return LocalNLI(model)
    except Exception:
        return None
