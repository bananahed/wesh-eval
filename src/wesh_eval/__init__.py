"""wesh_eval — agent trace debugger.

Record agent runs as normalized traces, check them against deterministic
contracts (no LLM-as-judge on the run path), detect regressions, and replay/debug
where a run went wrong. Debugger, not scorer.

Public API (spec 04 §2):
    trace            — inline capture context manager (Surface 1)
    ingest           — offline ingest (Surface 2)
    model            — unified live model function (Surface 3)
    run_contracts    — deterministic contract runner
    detect_regression
    configure        — programmatic config override
"""

from __future__ import annotations

from typing import Any

from .config import configure, get_config, load_config
from .storage import flush
from .models import (
    ContractReport,
    ContractResult,
    LedgerFinding,
    MessageRecord,
    RegressionReport,
    Span,
    SpanStatus,
    SpanType,
    TokenUsage,
    Trace,
    TraceStatus,
    Verdict,
)

__version__ = "0.1.0"

__all__ = [
    "trace",
    "ingest",
    "model",
    "run_contracts",
    "detect_regression",
    "configure",
    "get_config",
    "load_config",
    "flush",
    # models
    "Trace",
    "Span",
    "SpanType",
    "SpanStatus",
    "TraceStatus",
    "TokenUsage",
    "MessageRecord",
    "ContractResult",
    "ContractReport",
    "LedgerFinding",
    "Verdict",
    "RegressionReport",
    "__version__",
]


# Lazy resolution for API surfaces whose modules pull optional deps or are wired
# up across phases. Keeps `import wesh_eval` cheap and avoids import cycles.
def __getattr__(name: str) -> Any:
    import importlib

    if name == "trace":
        return importlib.import_module(".capture.inline", __name__).trace
    if name == "ingest":
        return importlib.import_module(".ingest", __name__).ingest
    if name == "model":
        return importlib.import_module(".model", __name__)
    if name == "run_contracts":
        return importlib.import_module(".contracts.runner", __name__).run_contracts
    if name == "detect_regression":
        return importlib.import_module(".regression.detector", __name__).detect_regression
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
