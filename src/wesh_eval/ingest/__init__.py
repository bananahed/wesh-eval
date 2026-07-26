"""Surface 2 — offline ingest (spec 02 §1.2).

Consume a finished run emitted independently — an OTel GenAI / OpenInference JSON
file, a directory of them, or an in-memory dict. This is how Copilot / Codex /
Claude Code and any OTel-emitting framework get in.

Pipeline: detect format -> adapter normalizes -> repo writes (spans + trace) ->
contracts + ledger -> return report. Because the run is already complete, the
incremental writes happen back-to-back, then finalize immediately.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from ..config import get_config
from ..models import ContractReport, TraceStatus
from ..storage import Repository, get_repository
from .base import TraceAdapter
from .openinference import OpenInferenceAdapter
from .otel_genai import OTelGenAIAdapter

# Registered adapters, tried in order; first detect() match wins (spec 02 §2.1).
_ADAPTERS: list[TraceAdapter] = [OTelGenAIAdapter(), OpenInferenceAdapter()]


def register_adapter(adapter: TraceAdapter, *, first: bool = False) -> None:
    """Register a custom TraceAdapter (BYO format, spec 02 §2.1)."""
    if first:
        _ADAPTERS.insert(0, adapter)
    else:
        _ADAPTERS.append(adapter)


def _select_adapter(payload: Any) -> TraceAdapter:
    for adapter in _ADAPTERS:
        try:
            if adapter.detect(payload):
                return adapter
        except Exception:
            continue
    raise ValueError(
        "No registered adapter could parse this payload. "
        "Register a custom adapter via ingest.register_adapter()."
    )


def _load_payload(path: Path) -> Any:
    return json.loads(path.read_text())


def _ingest_one(
    payload: Any,
    *,
    contracts: str | Path | list[dict] | dict | None,
    repo: Repository,
) -> ContractReport | None:
    """Normalize one payload, write it, run contracts+ledger, return the report."""
    from ..contracts.loader import load, load_raw
    from ..contracts.runner import _evaluate_assertions
    from ..ledger.runner import run_ledger
    from ..model.pricing import compute_cost, is_known_model
    from ..models import LedgerFinding

    adapter = _select_adapter(payload)
    trace, spans = adapter.to_trace(payload)

    # incremental writes, back-to-back (spec 02 §1.2)
    cfg = get_config()
    if not cfg.capture.content:
        for s in spans:
            s.input_messages = None
            s.output_messages = None
            s.system_instructions = None

    repo.insert_trace(trace)
    total_cost = 0.0
    total_tokens = 0
    cost_warnings: list[LedgerFinding] = []
    for s in spans:
        s.finalize()
        # Cost is not an OTel attribute — compute it when tokens are present but
        # cost was not supplied (spec 02 §4). Unknown model -> null + warning.
        if s.cost_usd is None and s.tokens is not None and (
            s.tokens.input_tokens or s.tokens.output_tokens
        ):
            if is_known_model(s.provider, s.model):
                s.cost_usd = compute_cost(s.tokens, provider=s.provider, model=s.model)
            elif s.model:
                cost_warnings.append(
                    LedgerFinding(
                        kind="cost:unknown_model",
                        span_id=s.id,
                        detail={"provider": s.provider, "model": s.model},
                        severity="warn",
                    )
                )
        repo.insert_span(s)
        total_cost += s.cost_usd or 0.0
        total_tokens += s.tokens.total if s.tokens else 0
    repo.bump_trace_rollups(
        trace.id, cost=total_cost, tokens=total_tokens, spans=len(spans)
    )

    # trace duration: from adapter if set, else span time bounds (spec 01 §1.3)
    duration_ms = trace.total_duration_ms
    if duration_ms is None:
        starts = [s.start_time for s in spans if s.start_time]
        ends = [s.end_time for s in spans if s.end_time]
        if starts and ends:
            duration_ms = (max(ends) - min(starts)).total_seconds() * 1000.0

    # finalize immediately (run already complete)
    from .._util import utcnow

    repo.finalize_trace(
        trace.id,
        status=trace.status,
        output=trace.output,
        total_duration_ms=duration_ms or 0.0,
        ended_at=utcnow(),
    )
    # refresh rollups into the object for contract evaluation
    trace = repo.get_trace(trace.id) or trace

    report: ContractReport | None = None
    observed_keys: list[str] = []
    invariants: list[dict] = []
    if contracts is not None:
        raw = load_raw(contracts)
        observed_keys = raw.get("observed_keys", []) or []
        invariants = raw.get("invariants", []) or []
        results = _evaluate_assertions(load(contracts), trace, spans)
        repo.save_contract_results(trace.id, results)
        report = ContractReport(trace_id=trace.id, results=results)
        if report.failed:
            repo.finalize_status(trace.id, TraceStatus.CONTRACT_VIOLATION)

    findings, _ = run_ledger(
        trace, spans, observed_keys=observed_keys, invariants=invariants
    )
    findings = cost_warnings + findings
    if findings:
        repo.save_ledger_findings(trace.id, findings)

    return report


def ingest(
    source: str | Path | dict | list,
    *,
    contracts: str | Path | list[dict] | dict | None = None,
    repo: Repository | None = None,
) -> ContractReport | list[ContractReport] | None:
    """Ingest a trace file, a directory of files, or an in-memory payload.

    Returns a single ContractReport for one payload, or a list for a directory.
    When no contracts are supplied, still normalizes + stores + runs the ledger,
    and returns None (or a list of Nones for a directory).
    """
    repo = repo or get_repository()

    # directory -> ingest each *.json
    if isinstance(source, (str, Path)) and Path(source).is_dir():
        reports: list[ContractReport | None] = []
        for path in sorted(Path(source).glob("*.json")):
            reports.append(
                _ingest_one(_load_payload(path), contracts=contracts, repo=repo)
            )
        return reports

    if isinstance(source, (str, Path)):
        payload = _load_payload(Path(source))
    else:
        payload = source

    return _ingest_one(payload, contracts=contracts, repo=repo)
