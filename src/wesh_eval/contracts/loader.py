"""Contract loader — YAML/dict -> assertions (spec 03 §1).

A contract file is a list of named assertions with a `type`. Schemas referenced by
path (e.g. output.schema: ./schemas/response.json) are resolved relative to the
contract file and inlined so assertions receive plain dicts.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import yaml

from .assertions import Assertion, build_assertion


def _resolve_schema_refs(spec: dict, base_dir: Path | None) -> dict:
    """Inline a `schema: ./path.json` reference into the spec, if present."""
    schema = spec.get("schema")
    if isinstance(schema, str):
        schema_path = Path(schema)
        if base_dir is not None and not schema_path.is_absolute():
            schema_path = base_dir / schema_path
        spec = dict(spec)
        spec["schema"] = json.loads(schema_path.read_text())
    return spec


def load(contracts: str | Path | list[dict] | dict) -> list[Assertion]:
    """Load contracts from a YAML path, a list of dicts, or a single dict.

    Returns a list of ready-to-evaluate Assertion instances.
    """
    base_dir: Path | None = None
    raw: Any

    if isinstance(contracts, (str, Path)):
        path = Path(contracts)
        base_dir = path.parent
        data = yaml.safe_load(path.read_text()) or {}
        raw = data.get("contracts", data) if isinstance(data, dict) else data
    elif isinstance(contracts, dict):
        raw = contracts.get("contracts", [contracts])
    else:
        raw = contracts

    if not isinstance(raw, list):
        raise ValueError("contracts must resolve to a list of assertion specs")

    return [build_assertion(_resolve_schema_refs(spec, base_dir)) for spec in raw]


def load_raw(contracts: str | Path | list[dict] | dict) -> dict:
    """Load the full contract document (including invariants/observed_keys blocks
    consumed by the ledger, spec 03 §2.3) without building assertions.
    """
    if isinstance(contracts, (str, Path)):
        data = yaml.safe_load(Path(contracts).read_text()) or {}
    elif isinstance(contracts, dict):
        data = contracts
    else:
        data = {"contracts": contracts}
    return data if isinstance(data, dict) else {"contracts": data}
