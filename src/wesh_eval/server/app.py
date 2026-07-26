"""FastAPI server — thin local read API (spec 04 §4). Extra: [serve].

The React UI cannot call Python directly, so the package exposes a read-only API
over the configured repository. The library remains fully usable without it.

Security posture (spec 04 §4.3):
  - Binds to 127.0.0.1 by default (local-first). Read-only endpoints.
  - If a non-loopback host is set, the server refuses to start without an explicit
    WESH_EVAL_ALLOW_REMOTE=true, since trace content may include captured prompts.

Near-real-time without streaming (spec 04 §4.2): because writes are incremental,
the UI polls GET /api/traces/{id}/spans and spans appear as they land. No
websockets/SSE in v1 (v2, D10).
"""

from __future__ import annotations

import os
from typing import Any

from ..config import get_config
from ..models import SpanType, TraceStatus
from ..storage import get_repository

_LOOPBACK_HOSTS = {"127.0.0.1", "localhost", "::1"}


def _build_span_tree(spans: list) -> list[dict]:
    """Reconstruct a nested tree from flat parent_id/sequence spans for the UI."""
    nodes: dict[str, dict] = {}
    for s in spans:
        d = s.model_dump()
        d["children"] = []
        nodes[s.id] = d
    roots: list[dict] = []
    for s in spans:
        node = nodes[s.id]
        parent = nodes.get(s.parent_id) if s.parent_id else None
        if parent is not None:
            parent["children"].append(node)
        else:
            roots.append(node)
    return roots


def create_app(repo: Any | None = None, *, require_token: str | None = None):
    """Create the FastAPI app. `repo` is injectable for testing.

    If `require_token` is set, every endpoint except /api/health requires a
    matching `Authorization: Bearer <token>` header. This is enforced when the
    server binds to a non-loopback host (spec 04 §4.3), since trace content may
    contain captured prompts.
    """
    try:
        from fastapi import FastAPI, HTTPException, Query, Request
        from fastapi.middleware.cors import CORSMiddleware
        from fastapi.responses import JSONResponse
    except ImportError as e:  # pragma: no cover - guarded by extra
        raise ImportError(
            "The server requires the [serve] extra: pip install wesh-eval[serve]"
        ) from e

    cfg = get_config()
    repository = repo or get_repository()
    app = FastAPI(title="wesh-eval", version="0.1.0")

    app.add_middleware(
        CORSMiddleware,
        allow_origins=cfg.server.cors_origins,
        allow_methods=["GET"],
        allow_headers=["*"],
    )

    if require_token:
        @app.middleware("http")
        async def _token_guard(request: Request, call_next):
            if request.url.path != "/api/health":
                header = request.headers.get("authorization", "")
                expected = f"Bearer {require_token}"
                if header != expected:
                    return JSONResponse(
                        status_code=401, content={"detail": "invalid or missing token"}
                    )
            return await call_next(request)

    @app.get("/api/health")
    def health() -> dict:
        return {"status": "ok"}

    @app.get("/api/traces")
    def list_traces(
        agent_id: str | None = Query(default=None),
        status: str | None = Query(default=None),
        limit: int = Query(default=50, le=500),
        offset: int = Query(default=0, ge=0),
    ) -> list[dict]:
        status_enum = TraceStatus(status) if status else None
        traces = repository.list_traces(
            agent_id=agent_id, status=status_enum, limit=limit, offset=offset
        )
        return [t.model_dump() for t in traces]

    @app.get("/api/traces/{trace_id}")
    def get_trace(trace_id: str) -> dict:
        trace = repository.get_trace(trace_id)
        if trace is None:
            raise HTTPException(status_code=404, detail="trace not found")
        return trace.model_dump()

    @app.get("/api/traces/{trace_id}/spans")
    def get_spans(trace_id: str, tree: bool = Query(default=True)) -> Any:
        spans = repository.get_spans(trace_id)
        if tree:
            return _build_span_tree(spans)
        return [s.model_dump() for s in spans]

    @app.get("/api/messages")
    def query_messages(
        trace_id: str | None = Query(default=None),
        span_id: str | None = Query(default=None),
        direction: str | None = Query(default=None, pattern="^(input|output)$"),
        role: str | None = Query(default=None),
        contains: str | None = Query(default=None),
        limit: int = Query(default=100, le=1000),
    ) -> list[dict]:
        """Search captured prompts/responses across traces (spec 01 §3.1).

        Content is stored normalized (one row per message), so the debugger can
        ask "every tool message in this trace" or "which calls mentioned REF-9"
        instead of pulling whole traces and filtering client-side.
        """
        records = repository.query_messages(
            trace_id=trace_id,
            span_id=span_id,
            direction=direction,
            role=role,
            contains=contains,
            limit=limit,
        )
        return [m.model_dump() for m in records]

    @app.get("/api/traces/{trace_id}/messages")
    def get_trace_messages(
        trace_id: str,
        direction: str | None = Query(default=None, pattern="^(input|output)$"),
        role: str | None = Query(default=None),
        contains: str | None = Query(default=None),
        limit: int = Query(default=500, le=5000),
    ) -> list[dict]:
        records = repository.query_messages(
            trace_id=trace_id,
            direction=direction,
            role=role,
            contains=contains,
            limit=limit,
        )
        return [m.model_dump() for m in records]

    @app.get("/api/traces/{trace_id}/contracts")
    def get_contracts(trace_id: str) -> list[dict]:
        return [r.model_dump() for r in repository.get_contract_results(trace_id)]

    @app.get("/api/traces/{trace_id}/findings")
    def get_findings(trace_id: str) -> list[dict]:
        return [f.model_dump() for f in repository.get_ledger_findings(trace_id)]

    @app.get("/api/traces/{trace_id}/regression")
    def get_regression(trace_id: str, baseline: str = Query(...)) -> dict:
        from ..regression.detector import detect_regression

        report = detect_regression(trace_id, baseline, repo=repository)
        return report.model_dump()

    # --- fleet analytics (spec 05 §6) — cross-trace, not per-trace --- #

    def _window(since: str | None, until: str | None) -> tuple[Any, Any]:
        """Parse ISO-8601 bounds, rejecting garbage with a 400 rather than
        silently widening the window to everything."""
        from datetime import datetime

        parsed = []
        for label, value in (("since", since), ("until", until)):
            if value is None:
                parsed.append(None)
                continue
            try:
                parsed.append(datetime.fromisoformat(value))
            except ValueError:
                raise HTTPException(
                    status_code=400, detail=f"{label} must be ISO-8601"
                ) from None
        return parsed[0], parsed[1]

    @app.get("/api/stats/findings")
    def stat_findings(
        agent_id: str | None = Query(default=None),
        kind_prefix: str | None = Query(default=None),
        since: str | None = Query(default=None),
        until: str | None = Query(default=None),
        limit: int = Query(default=50, le=500),
    ) -> list[dict]:
        """Finding kinds ranked by what fixing them would return."""
        s, u = _window(since, until)
        stats = repository.finding_stats(
            agent_id=agent_id, kind_prefix=kind_prefix, since=s, until=u, limit=limit
        )
        return [x.model_dump() for x in stats]

    @app.get("/api/stats/contracts")
    def stat_contracts(
        agent_id: str | None = Query(default=None),
        since: str | None = Query(default=None),
        until: str | None = Query(default=None),
        limit: int = Query(default=50, le=500),
    ) -> list[dict]:
        s, u = _window(since, until)
        stats = repository.contract_stats(
            agent_id=agent_id, since=s, until=u, limit=limit
        )
        return [{**x.model_dump(), "failure_rate": x.failure_rate} for x in stats]

    @app.get("/api/stats/traces")
    def stat_traces(
        agent_id: str | None = Query(default=None),
        since: str | None = Query(default=None),
        until: str | None = Query(default=None),
    ) -> dict:
        s, u = _window(since, until)
        stats = repository.trace_stats(agent_id=agent_id, since=s, until=u)
        return {
            **stats.model_dump(),
            "mean_cost_usd": stats.mean_cost_usd,
            "mean_duration_ms": stats.mean_duration_ms,
        }

    @app.get("/api/stats/models")
    def stat_models(
        agent_id: str | None = Query(default=None),
        since: str | None = Query(default=None),
        until: str | None = Query(default=None),
        limit: int = Query(default=50, le=500),
    ) -> list[dict]:
        s, u = _window(since, until)
        stats = repository.model_stats(agent_id=agent_id, since=s, until=u, limit=limit)
        return [
            {
                **x.model_dump(),
                "prompt_tokens": x.prompt_tokens,
                "cache_hit_rate": x.cache_hit_rate,
            }
            for x in stats
        ]

    @app.get("/api/stats/cache")
    def stat_cache(
        agent_id: str | None = Query(default=None),
        since: str | None = Query(default=None),
        until: str | None = Query(default=None),
    ) -> dict:
        from ..analytics import cache_report

        s, u = _window(since, until)
        report = cache_report(agent_id=agent_id, since=s, until=u, repo=repository)
        return {
            "hit_rate": report.hit_rate,
            "savings_usd": report.savings_usd,
            "models": [
                {**m.model_dump(), "note": m.note} for m in report.models
            ],
        }

    @app.get("/api/agents")
    def list_agents() -> list[dict]:
        agents = repository.list_agents()
        result = []
        for a in agents:
            ac = cfg.agent(a)
            result.append({"agent_id": a, "contracts": ac.contracts, "baseline": ac.baseline})
        return result

    return app


def _check_bind_security(host: str) -> str | None:
    """Refuse a non-loopback bind without explicit opt-in + token (spec 04 §4.3).

    Returns the required token when binding remotely (so callers can enforce it),
    or None for a loopback bind.
    """
    if host in _LOOPBACK_HOSTS:
        return None
    allow = os.environ.get("WESH_EVAL_ALLOW_REMOTE", "").lower() in {"1", "true", "yes"}
    if not allow:
        raise RuntimeError(
            f"Refusing to bind to non-loopback host {host!r} without "
            "WESH_EVAL_ALLOW_REMOTE=true. Trace content may include captured "
            "prompts; do not expose it on a network interface unintentionally."
        )
    token = os.environ.get("WESH_EVAL_TOKEN", "").strip()
    if not token:
        raise RuntimeError(
            f"Binding to non-loopback host {host!r} requires WESH_EVAL_TOKEN to be "
            "set (a shared secret clients must send as 'Authorization: Bearer "
            "<token>'). Trace content may include captured prompts."
        )
    return token


def run_server(host: str | None = None, port: int | None = None) -> None:
    """Start uvicorn serving the app (spec 04 §5)."""
    try:
        import uvicorn
    except ImportError as e:  # pragma: no cover
        raise ImportError(
            "The server requires the [serve] extra: pip install wesh-eval[serve]"
        ) from e

    cfg = get_config()
    host = host or cfg.server.host
    port = port or cfg.server.port
    token = _check_bind_security(host)
    if token:
        import logging

        logging.getLogger("wesh_eval").warning(
            "Serving on non-loopback host %s with token auth enabled.", host
        )
    uvicorn.run(create_app(require_token=token), host=host, port=port)
