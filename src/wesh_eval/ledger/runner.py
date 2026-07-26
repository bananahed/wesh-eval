"""Evidence ledger orchestrator (spec 03 §2, §6).

Runs the ledger lanes at end_trace, in the spec's execution order:

    track_structured_state()  -> keyed timeline + invariant checks (verdict)   [content on]
    run_provenance()          -> value lineage over structured keys            [content on]
    run_harness_checks()      -> input-side hygiene                            [content on]
    run_structural_findings() -> efficiency/structural (always, metadata-only)
    run_nli_suggestions()     -> optional prose suggestions (never gates)      [content on + [grounding]]
    attribute()               -> weight waste-class findings with cost/time (05 §2)

Deterministic lanes carry verdict authority; NLI is suggestion-only. Findings are
persisted via repo.save_ledger_findings.
"""

from __future__ import annotations

from typing import Any

from ..config import get_config
from ..models import LedgerFinding, Span, Trace, Verdict
from .harness import check_harness
from .impact import attribute
from .invariants import check_invariants
from .provenance import check_provenance
from .state import StateTimeline, build_timeline
from .structural import find_structural


def run_ledger(
    trace: Trace,
    spans: list[Span],
    *,
    observed_keys: list[str] | None = None,
    invariants: list[dict] | None = None,
    content_enabled: bool | None = None,
) -> tuple[list[LedgerFinding], StateTimeline | None]:
    """Run all ledger lanes; return (findings, timeline).

    `observed_keys` / `invariants` come from the contract document (loader.load_raw).
    """
    cfg = get_config()
    if content_enabled is None:
        content_enabled = cfg.capture.content

    findings: list[LedgerFinding] = []
    timeline: StateTimeline | None = None

    # structural/efficiency findings always run (metadata-only, content-independent)
    findings.extend(find_structural(spans))

    if content_enabled:
        # keyed-value timeline (observability) + invariant checks (verdict authority)
        timeline = build_timeline(spans)
        if invariants:
            findings.extend(check_invariants(timeline, invariants, spans))
        # provenance over scoped keys
        if observed_keys:
            findings.extend(check_provenance(spans, observed_keys))
        # input-side harness hygiene
        findings.extend(check_harness(spans))
        # optional NLI prose suggestions (never gates)
        if cfg.grounding.nli_enabled:
            findings.extend(_run_nli_suggestions(spans, cfg.grounding.nli_model))

    # Weight the waste-class findings so downstream surfaces can rank by what
    # fixing them returns, not just list them (spec 05 §2).
    attribute(findings, spans)

    return findings, timeline


def _run_nli_suggestions(spans: list[Span], model: str | None) -> list[LedgerFinding]:
    """Attach NLI suggestions for prose claims against run-produced evidence.

    No-ops gracefully if the [grounding] extra / model is unavailable.
    """
    from .nli import get_classifier

    clf = get_classifier(model)
    if clf is None:
        return []

    # Build evidence pool from structured tool/retrieval results (run-produced only).
    evidence_parts: list[str] = []
    for s in spans:
        for item in s.retrieved or []:
            if isinstance(item, dict) and isinstance(item.get("text"), str):
                evidence_parts.append(item["text"])
        if isinstance(s.tool_result, str):
            evidence_parts.append(s.tool_result)
    evidence = "\n".join(evidence_parts)
    if not evidence:
        return []

    findings: list[LedgerFinding] = []
    for s in spans:
        for msg in s.output_messages or []:
            claim = msg.get("content") if isinstance(msg, dict) else None
            if not isinstance(claim, str) or not claim.strip():
                continue
            label, conf = clf.classify(evidence, claim)
            if label != "supported":
                findings.append(
                    LedgerFinding(
                        kind=f"nli_{label}",
                        span_id=s.id,
                        detail={"claim": claim[:200]},
                        severity="warn",
                        verdict=Verdict(
                            label=label,
                            source="nli",
                            authority="suggestion",
                            confidence=conf,
                        ),
                    )
                )
    return findings
