"""Storage layer — repository interface + shipped backends (spec 01 §3)."""

from __future__ import annotations

from .background import BackgroundRepository
from .base import Repository
from .sqlite import SQLiteRepository

__all__ = [
    "Repository",
    "SQLiteRepository",
    "BackgroundRepository",
    "get_repository",
    "reset_repository",
    "flush",
]


def _build_backend(cfg) -> Repository:
    backend = cfg.storage.backend
    if backend == "sqlite":
        return SQLiteRepository(
            path=cfg.storage.sqlite_path,
            content_offload=cfg.storage.content_offload,
        )
    if backend == "mongo":
        try:
            from .mongo import MongoRepository
        except ImportError as e:  # pragma: no cover - optional extra
            raise ImportError(
                "MongoDB backend requires the [mongo] extra: pip install wesh-eval[mongo]"
            ) from e
        return MongoRepository(uri=cfg.storage.mongo_uri, db=cfg.storage.mongo_db)
    raise ValueError(f"Unknown storage backend: {backend!r}")


# Process-wide cached repository. When async writes are enabled we wrap the
# backend in a single BackgroundRepository (one worker thread) and reuse it, so
# the whole process shares one writer queue.
_cached: Repository | None = None


def get_repository(config: "object | None" = None) -> Repository:
    """Construct (or return the cached) configured repository backend.

    Defaults to SQLite (local-first, zero infra — spec 01 §3.1). MongoDB is
    selected via config and requires the [mongo] extra. When
    ``capture.async_writes`` is set, the backend is wrapped in a non-blocking
    BackgroundRepository so persistence stays off the caller's hot path.
    """
    from ..config import get_config

    cfg = config or get_config()

    if not cfg.capture.async_writes:
        # synchronous path — a fresh backend each call (cheap, no shared state)
        return _build_backend(cfg)

    global _cached
    if _cached is None:
        _cached = BackgroundRepository(_build_backend(cfg))
    return _cached


def reset_repository() -> None:
    """Close and clear the cached background repository (tests / shutdown)."""
    global _cached
    if _cached is not None:
        try:
            _cached.close()
        finally:
            _cached = None


def flush() -> None:
    """Drain the background writer queue, if async writes are active.

    Blocks until every queued write and offloaded finalization has completed.
    Call this before reading results synchronously (e.g. a CI gate) or before a
    short-lived script exits. No-op when async writes are disabled.
    """
    if _cached is not None and hasattr(_cached, "flush"):
        _cached.flush()
