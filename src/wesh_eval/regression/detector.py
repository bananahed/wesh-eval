"""Regression detector (spec 03 §5).

Compares a current trace against a baseline (a labeled known-good run stored like
any trace). All deterministic — no scores, no judge:

  - New failure  = a contract that passed on the baseline but fails now (headline).
  - Cost/latency/token deltas = objective numbers vs baseline.
  - Span diff    = structural comparison (tool sequence changed, new/removed steps).

"This used to pass and now it doesn't, here's the step that changed."
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from ..models import (
    ContractResult,
    LedgerFinding,
    RegressionReport,
    Span,
    Trace,
)
from ..storage import Repository, get_repository


def _load_baseline_from_file(path: Path) -> tuple[Trace, list[Span]]:
    """A baseline may be stored as an exported JSON blob {trace, spans}."""
    data = json.loads(path.read_text())
    trace = Trace(**data["trace"])
    spans = [Span(**s) for s in data.get("spans", [])]
    return trace, spans


def _resolve(
    ref: str | Path, repo: Repository
) -> tuple[Trace | None, list[Span]]:
    """Resolve a baseline/current reference: a trace id in the repo, or a file."""
    if isinstance(ref, (str, Path)) and Path(str(ref)).is_file():
        return _load_baseline_from_file(Path(ref))
    trace = repo.get_trace(str(ref))
    if trace is None:
        return None, []
    return trace, repo.get_spans(str(ref))


def _contract_map(results: list[ContractResult]) -> dict[str, bool]:
    return {r.contract_name: r.passed for r in results}


def _finding_keys(findings: list[LedgerFinding]) -> set[tuple]:
    keys = set()
    for f in findings:
        keys.add((f.kind, json.dumps(f.detail, sort_keys=True, default=str)))
    return keys


def _span_signature(spans: list[Span]) -> list[str]:
    """Structural signature of the trajectory: ordered type/tool sequence."""
    sig = []
    for s in sorted(spans, key=lambda s: s.sequence):
        label = s.tool_name or s.type.value
        sig.append(label)
    return sig


def _span_diff(baseline: list[Span], current: list[Span]) -> list[dict]:
    """A simple positional structural diff of the trajectory."""
    b_sig = _span_signature(baseline)
    c_sig = _span_signature(current)
    diff: list[dict] = []
    for i in range(max(len(b_sig), len(c_sig))):
        b = b_sig[i] if i < len(b_sig) else None
        c = c_sig[i] if i < len(c_sig) else None
        if b != c:
            if b is None:
                diff.append({"position": i, "change": "added", "step": c})
            elif c is None:
                diff.append({"position": i, "change": "removed", "step": b})
            else:
                diff.append({"position": i, "change": "changed", "from": b, "to": c})
    return diff


def detect_regression(
    current: str | Path,
    baseline: str | Path,
    *,
    repo: Repository | None = None,
) -> RegressionReport:
    """Compare a current trace against a baseline; return a RegressionReport."""
    repo = repo or get_repository()
    base_trace, base_spans = _resolve(baseline, repo)
    cur_trace, cur_spans = _resolve(current, repo)
    if base_trace is None:
        raise ValueError(f"baseline {baseline!r} not found")
    if cur_trace is None:
        raise ValueError(f"current {current!r} not found")

    base_contracts = _contract_map(base_trace.contract_results)
    cur_contracts = _contract_map(cur_trace.contract_results)

    # new failures: passed on baseline, fails now
    new_failures = [
        r
        for r in cur_trace.contract_results
        if not r.passed and base_contracts.get(r.contract_name) is True
    ]
    # fixed: failed on baseline, passes now
    fixed = [
        name
        for name, passed in cur_contracts.items()
        if passed and base_contracts.get(name) is False
    ]

    # new findings: present now, absent on baseline
    base_finding_keys = _finding_keys(base_trace.ledger_findings)
    new_findings = [
        f
        for f in cur_trace.ledger_findings
        if (f.kind, json.dumps(f.detail, sort_keys=True, default=str))
        not in base_finding_keys
    ]

    return RegressionReport(
        baseline_id=base_trace.id,
        current_id=cur_trace.id,
        new_contract_failures=new_failures,
        fixed=fixed,
        cost_delta_usd=cur_trace.total_cost_usd - base_trace.total_cost_usd,
        duration_delta_ms=(cur_trace.total_duration_ms or 0.0)
        - (base_trace.total_duration_ms or 0.0),
        token_delta=cur_trace.total_tokens - base_trace.total_tokens,
        new_findings=new_findings,
        span_diff=_span_diff(base_spans, cur_spans),
    )
