"""Evaluation pipeline — wires contracts + ledger into end_trace (spec 03 §6).

Registers a finalize hook (lifecycle.register_finalize_hook) so that when a trace
ends, if the agent has a contract file configured, we:

    run_contracts()  -> save results, maybe CONTRACT_VIOLATION
    run_ledger()     -> structured state/invariants/provenance/harness/structural
                        (+ optional NLI), save findings

Kept in its own module (imported for its side effect) so lifecycle stays decoupled
from the contracts/ledger engines and there is no import cycle.
"""

from __future__ import annotations

from ..config import get_config
from ..contracts.loader import load, load_raw
from ..contracts.runner import _evaluate_assertions  # internal reuse
from ..ledger.runner import run_ledger
from ..lifecycle import register_finalize_hook
from ..models import ContractReport, Trace, TraceStatus
from ..storage import Repository


def evaluate_trace(
    repo: Repository,
    trace: Trace,
    contracts: str | list[dict] | dict | None,
) -> TraceStatus | None:
    """Run contracts + ledger for a finalized trace; persist results.

    Returns a status override (CONTRACT_VIOLATION) or None to leave status as-is.
    """
    spans = repo.get_spans(trace.id)
    status_override: TraceStatus | None = None

    observed_keys: list[str] = []
    invariants: list[dict] = []

    if contracts is not None:
        raw = load_raw(contracts)
        observed_keys = raw.get("observed_keys", []) or []
        invariants = raw.get("invariants", []) or []

        assertions = load(contracts)
        results = _evaluate_assertions(assertions, trace, spans)
        repo.save_contract_results(trace.id, results)
        report = ContractReport(trace_id=trace.id, results=results)
        if report.failed:
            status_override = TraceStatus.CONTRACT_VIOLATION

    findings, _timeline = run_ledger(
        trace, spans, observed_keys=observed_keys, invariants=invariants
    )
    if findings:
        repo.save_ledger_findings(trace.id, findings)

    return status_override


def _finalize_hook(repo: Repository, trace: Trace) -> TraceStatus | None:
    """Hook invoked by lifecycle.end_trace. Resolves the agent's contract file
    from config; if none, still runs the always-on structural ledger lane."""
    cfg = get_config()
    agent_cfg = cfg.agent(trace.agent_id)
    contracts = agent_cfg.contracts  # path or None
    return evaluate_trace(repo, trace, contracts)


# Register on import (the module is imported for this side effect).
register_finalize_hook(_finalize_hook)
