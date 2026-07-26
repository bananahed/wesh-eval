"""Finding impact attribution (spec 05 §2).

A finding list is triage-hostile: eleven kinds, all equally loud, no order. This
lane answers the one question that makes the list a work queue — **what would
fixing this have returned on this run?** — by attaching the cost, wall-clock and
tokens the finding accounts for.

It runs at end_trace where the spans are already in hand, so attribution is free
(D16), and the number is stored so a fleet aggregate stays a joinless SUM.

Only waste-class findings get an impact. Correctness findings — invariant
violations, fabricated values, NLI suggestions — deliberately get None: what a
correctness bug "costs" is not a number we can read off a span, and inventing one
would rank real bugs against rounding error. Those are ordered by severity.
"""

from __future__ import annotations

from ..models import FindingImpact, LedgerFinding, Span, TokenUsage

# Kinds whose waste is exactly the span they point at: the work happened, and it
# bought nothing.
_SPAN_COST_KINDS = {
    "efficiency:redundant_tool_call",
    "efficiency:repeated_query",
    "unused_retrieval",
    "dangling_tool",
    "error_no_recovery",
}


def _span_impact(span: Span) -> FindingImpact:
    return FindingImpact(
        cost_usd=span.cost_usd,
        duration_ms=span.duration_ms,
        tokens=span.tokens.total if span.tokens else None,
    )


def _sum_impact(spans: list[Span]) -> FindingImpact:
    costs = [s.cost_usd for s in spans if s.cost_usd is not None]
    durations = [s.duration_ms for s in spans if s.duration_ms is not None]
    tokens = [s.tokens.total for s in spans if s.tokens is not None]
    return FindingImpact(
        cost_usd=sum(costs) if costs else None,
        duration_ms=sum(durations) if durations else None,
        tokens=sum(tokens) if tokens else None,
    )


def _oversized_context_impact(span: Span, detail: dict) -> FindingImpact | None:
    """The tokens sent beyond the allowed fraction of the window, priced at the
    model's input rate — i.e. what trimming the prompt to the limit would save."""
    window = detail.get("window")
    fraction = detail.get("fraction")
    if not (window and fraction) or span.tokens is None:
        return None
    excess = int(span.tokens.input_tokens - window * fraction)
    if excess <= 0:
        return None

    from ..model.pricing import compute_cost

    cost = compute_cost(
        TokenUsage(input_tokens=excess, output_tokens=0),
        provider=span.provider,
        model=span.model,
    )
    return FindingImpact(cost_usd=cost, tokens=excess)


def attribute(findings: list[LedgerFinding], spans: list[Span]) -> list[LedgerFinding]:
    """Attach impact to the waste-class findings, in place. Returns the same list."""
    by_id = {s.id: s for s in spans}
    ordered = sorted(spans, key=lambda s: s.sequence)

    for finding in findings:
        if finding.impact is not None:
            continue  # a lane that knows better already priced it

        if finding.kind in _SPAN_COST_KINDS:
            span = by_id.get(finding.span_id) if finding.span_id else None
            if span is not None:
                finding.impact = _span_impact(span)

        elif finding.kind == "efficiency:excess_steps":
            # Everything from the threshold onward is the overrun. The threshold
            # is read off the finding itself, so attribution can never drift from
            # whatever detection actually used.
            threshold = finding.detail.get("threshold")
            if isinstance(threshold, int) and threshold >= 0:
                finding.impact = _sum_impact(ordered[threshold:])

        elif finding.kind == "harness:oversized_context":
            span = by_id.get(finding.span_id) if finding.span_id else None
            if span is not None:
                finding.impact = _oversized_context_impact(span, finding.detail)

    return findings
