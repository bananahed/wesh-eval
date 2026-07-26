"""Migration runner for the SQLite backend (spec 01 §4).

On startup the package checks schema_meta.version vs the code's expected version
and runs pending migrations. Migrations are additive-first and numbered
NNN_description.{sql,py}. Old traces keep their schema_version; readers tolerate
older versions (best-effort upcasting in the model layer).

Schema changes are .sql (the file *is* the schema record). Data migrations are
.py, exposing `upgrade(conn)`, so a backfill can reuse the same helpers as the
live write path instead of reimplementing them in SQL and drifting from it.
"""

from __future__ import annotations

import importlib
import re
import sqlite3
from pathlib import Path

_MIGRATIONS_DIR = Path(__file__).parent
_NAME_RE = re.compile(r"^(\d+)_.*\.(sql|py)$")


def _discover() -> list[tuple[int, Path]]:
    found: list[tuple[int, Path]] = []
    for path in sorted(_MIGRATIONS_DIR.iterdir()):
        m = _NAME_RE.match(path.name)
        if m:
            found.append((int(m.group(1)), path))
    return sorted(found, key=lambda t: t[0])


def _apply_one(conn: sqlite3.Connection, path: Path) -> None:
    if path.suffix == ".sql":
        conn.executescript(path.read_text())
        return
    module = importlib.import_module(f".{path.stem}", __package__)
    upgrade = getattr(module, "upgrade", None)
    if upgrade is None:
        raise RuntimeError(f"migration {path.name} defines no upgrade(conn)")
    upgrade(conn)


def current_version(conn: sqlite3.Connection) -> int:
    row = conn.execute(
        "SELECT name FROM sqlite_master WHERE type='table' AND name='schema_meta'"
    ).fetchone()
    if row is None:
        return 0
    r = conn.execute("SELECT version FROM schema_meta LIMIT 1").fetchone()
    return int(r[0]) if r else 0


def target_version() -> int:
    migs = _discover()
    return migs[-1][0] if migs else 0


def apply_pending(conn: sqlite3.Connection) -> int:
    """Apply all migrations newer than the DB's recorded version.

    Returns the resulting schema version.
    """
    version = current_version(conn)
    applied = 0
    for num, path in _discover():
        if num <= version:
            continue
        _apply_one(conn, path)
        version = num
        applied += 1
    if applied:
        conn.execute("DELETE FROM schema_meta")
        conn.execute("INSERT INTO schema_meta (version) VALUES (?)", (version,))
        conn.commit()
    return version
