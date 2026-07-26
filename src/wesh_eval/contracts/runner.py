"""Contract runner — run_contracts() (spec 03 §1.3).

Loads contracts, evaluates each assertion against the stored trace + spans, saves
results, and flips status to CONTRACT_VIOLATION on any failure. Deterministic, $0.
"""

from __future__ import annotations

from pathlib import Path

from ..models import ContractReport, ContractResult, Span, Trace, TraceStatus
from ..storage import Repository, get_repository
from .assertions import Assertion
from .loader import load


def _evaluate_assertions(
    assertions: list[Assertion], trace: Trace, spans: list[Span]
) -> list[ContractResult]:
    """Evaluate assertions against a trace + spans. Shared by run_contracts and
    the end_trace pipeline so both paths behave identically."""
    return [a.evaluate(trace, spans) for a in assertions]


def run_contracts(
    trace_id: str,
    contracts: str | Path | list[dict] | dict,
    *,
    repo: Repository | None = None,
) -> ContractReport:
    """Evaluate contracts against a stored trace and persist the results."""
    repo = repo or get_repository()
    trace = repo.get_trace(trace_id)
    if trace is None:
        raise ValueError(f"trace {trace_id!r} not found")
    spans = repo.get_spans(trace_id)

    assertions = load(contracts)
    results = _evaluate_assertions(assertions, trace, spans)

    repo.save_contract_results(trace_id, results)

    report = ContractReport(trace_id=trace_id, results=results)
    if report.failed:
        repo.finalize_status(trace_id, TraceStatus.CONTRACT_VIOLATION)
    return report
