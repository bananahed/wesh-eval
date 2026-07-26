"""wesh-eval CLI (spec 04 §5).

    wesh-eval serve                             start FastAPI + built UI ([serve])
    wesh-eval ingest ./traces/ -c contracts.yaml   batch ingest + contracts
    wesh-eval check <trace_id> -c contracts.yaml   run contracts, exit 1 on fail (CI)
    wesh-eval regress <trace_id> --baseline <id>   print RegressionReport
    wesh-eval migrate                           apply pending schema migrations

`check` is the CI gate — deterministic, exits non-zero on any contract violation.
"""

from __future__ import annotations

import argparse
import json
import sys
from typing import Any


def _cmd_ingest(args: argparse.Namespace) -> int:
    from .ingest import ingest

    reports = ingest(args.path, contracts=args.contracts)
    reports = reports if isinstance(reports, list) else [reports]
    failed = 0
    for r in reports:
        if r is None:
            continue
        print(r.render())
        if r.failed:
            failed += 1
    if failed:
        print(f"\n{failed} trace(s) had contract violations.")
        return 1
    return 0


def _cmd_check(args: argparse.Namespace) -> int:
    from .contracts.runner import run_contracts

    if not args.contracts:
        print("error: --contracts/-c is required for check", file=sys.stderr)
        return 2
    report = run_contracts(args.trace_id, args.contracts)
    print(report.render())
    return 1 if report.failed else 0


def _cmd_regress(args: argparse.Namespace) -> int:
    from .regression.detector import detect_regression

    report = detect_regression(args.trace_id, args.baseline)
    print(_render_regression(report))
    # a regression (new failure) is a non-zero exit for CI
    return 1 if report.new_contract_failures else 0


def _cmd_migrate(args: argparse.Namespace) -> int:
    from .config import get_config
    from .storage.sqlite import SQLiteRepository

    cfg = get_config()
    if cfg.storage.backend != "sqlite":
        print(f"migrate is only for the sqlite backend (current: {cfg.storage.backend})")
        return 2
    # constructing the repo applies pending migrations
    repo = SQLiteRepository(path=cfg.storage.sqlite_path)
    from .storage.migrations import current_version

    version = current_version(repo._conn)
    repo.close()
    print(f"schema at version {version} ({cfg.storage.sqlite_path})")
    return 0


def _cmd_stats(args: argparse.Namespace) -> int:
    """The ranked 'top fixes' view (spec 05 §6) — the terminal form of the fleet
    dashboard, so the analysis is usable in CI and over SSH, not only in a UI."""
    from datetime import datetime

    from .analytics import cache_report
    from .storage import get_repository

    since = None
    if args.since:
        try:
            since = datetime.fromisoformat(args.since)
        except ValueError:
            print(f"error: --since must be ISO-8601, got {args.since!r}", file=sys.stderr)
            return 2

    repo = get_repository()
    agent = args.agent
    traces = repo.trace_stats(agent_id=agent, since=since)
    print(_render_stats(repo, traces, agent, since, cache_report))
    return 0


def _render_stats(repo: Any, traces: Any, agent: str | None, since: Any, cache_report) -> str:
    scope = agent or "all agents"
    lines = [f"Fleet stats — {scope}" + (f" since {since.isoformat()}" if since else "")]
    if not traces.traces:
        lines.append("  no traces in range.")
        return "\n".join(lines)

    status = ", ".join(f"{k}={v}" for k, v in sorted(traces.by_status.items()))
    lines += [
        f"  traces: {traces.traces} ({status})",
        f"  spend:  {traces.cost_usd:.4f} USD  (mean {traces.mean_cost_usd:.4f})",
        f"  tokens: {traces.tokens}   mean duration: {traces.mean_duration_ms:.0f} ms",
    ]

    findings = repo.finding_stats(agent_id=agent, since=since, limit=10)
    if findings:
        lines.append("")
        lines.append("  Top findings by recoverable cost:")
        lines.append(f"    {'kind':<38} {'n':>4} {'traces':>7} {'USD':>10} {'ms':>10}")
        for f in findings:
            lines.append(
                f"    {f.kind[:38]:<38} {f.count:>4} {f.traces_affected:>7} "
                f"{f.cost_usd:>10.4f} {f.duration_ms:>10.0f}"
            )

    contracts = [c for c in repo.contract_stats(agent_id=agent, since=since) if c.failures]
    if contracts:
        lines.append("")
        lines.append("  Failing contracts:")
        for c in contracts:
            lines.append(
                f"    {c.contract_name:<38} {c.failures}/{c.runs} "
                f"({c.failure_rate:.0%} of runs)"
            )

    report = cache_report(agent_id=agent, since=since, repo=repo)
    if report.models:
        lines.append("")
        rate = "n/a" if report.hit_rate is None else f"{report.hit_rate:.0%}"
        lines.append(f"  Cache: hit rate {rate}, saved {report.savings_usd:.4f} USD")
        for m in report.models:
            if m.note:
                lines.append(f"    {m.model}: {m.note}")
    return "\n".join(lines)


def _cmd_serve(args: argparse.Namespace) -> int:
    try:
        from .server.app import run_server
    except ImportError:
        print(
            "error: the server requires the [serve] extra: pip install wesh-eval[serve]",
            file=sys.stderr,
        )
        return 2
    run_server(host=args.host, port=args.port)
    return 0


def _render_regression(report: Any) -> str:
    lines = [f"Regression: current {report.current_id} vs baseline {report.baseline_id}"]
    if report.new_contract_failures:
        lines.append("  NEW FAILURES:")
        for r in report.new_contract_failures:
            lines.append(f"    - {r.contract_name}: {r.failure_reason}")
    if report.fixed:
        lines.append(f"  FIXED: {', '.join(report.fixed)}")
    lines.append(f"  cost Δ:     {report.cost_delta_usd:+.4f} USD")
    lines.append(f"  duration Δ: {report.duration_delta_ms:+.0f} ms")
    lines.append(f"  tokens Δ:   {report.token_delta:+d}")
    if report.new_findings:
        lines.append(f"  new findings: {len(report.new_findings)}")
    if report.span_diff:
        lines.append("  span diff:")
        for d in report.span_diff:
            lines.append(f"    {d}")
    if not report.new_contract_failures:
        lines.append("  no new contract failures.")
    return "\n".join(lines)


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="wesh-eval", description="Agent trace debugger.")
    sub = parser.add_subparsers(dest="command", required=True)

    p_serve = sub.add_parser("serve", help="start the FastAPI server + UI")
    p_serve.add_argument("--host", default=None)
    p_serve.add_argument("--port", type=int, default=None)
    p_serve.set_defaults(func=_cmd_serve)

    p_ingest = sub.add_parser("ingest", help="ingest a file/dir + run contracts")
    p_ingest.add_argument("path")
    p_ingest.add_argument("-c", "--contracts", default=None)
    p_ingest.set_defaults(func=_cmd_ingest)

    p_check = sub.add_parser("check", help="run contracts on a trace (CI gate)")
    p_check.add_argument("trace_id")
    p_check.add_argument("-c", "--contracts", default=None)
    p_check.set_defaults(func=_cmd_check)

    p_regress = sub.add_parser("regress", help="compare a trace vs a baseline")
    p_regress.add_argument("trace_id")
    p_regress.add_argument("--baseline", required=True)
    p_regress.set_defaults(func=_cmd_regress)

    p_stats = sub.add_parser("stats", help="fleet analytics: top fixes, ranked by cost")
    p_stats.add_argument("--agent", default=None, help="scope to one agent_id")
    p_stats.add_argument("--since", default=None, help="ISO-8601 lower bound")
    p_stats.set_defaults(func=_cmd_stats)

    p_migrate = sub.add_parser("migrate", help="apply pending schema migrations")
    p_migrate.set_defaults(func=_cmd_migrate)

    return parser


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    return args.func(args)


if __name__ == "__main__":  # pragma: no cover
    raise SystemExit(main())
