"""Cost computation — deterministic, local (spec 02 §4).

Cost is not returned uniformly by provider APIs, and our cost-attribution pillar
must be deterministic and offline. So we compute it from a local, user-editable
price table:

    cost = input_tokens/1000      * input_per_1k
         + output_tokens/1000     * output_per_1k
         + cache_read_tokens/1000 * cache_read_per_1k     (spec 05 §4.2)
         + cache_write_tokens/1000 * cache_write_per_1k

`input_tokens` means *uncached* input on every provider (D20) — the adapters
normalize to that — so the four terms are disjoint and none is double-counted.

When a cache rate is absent from the table, those tokens are billed at the full
input rate, never at zero (D21): a missing rate must not silently look like free
tokens, and for a number people budget against, over-estimating is the safe
direction.

Unknown model -> cost None + a warning finding (never a hard error). The table is
versioned with the package but overridable via config.pricing.table.
"""

from __future__ import annotations

from functools import lru_cache
from pathlib import Path
from typing import Any

import yaml

from ..config import get_config
from ..models import TokenUsage


@lru_cache(maxsize=8)
def _load_table(path: str) -> dict[str, Any]:
    p = Path(path)
    if not p.exists():
        return {}
    return yaml.safe_load(p.read_text()) or {}


def _lookup(table: dict, provider: str | None, model: str | None) -> dict | None:
    if not model:
        return None
    # try provider-scoped first, then any provider
    if provider and provider in table and model in table[provider]:
        return table[provider][model]
    for prov_models in table.values():
        if isinstance(prov_models, dict) and model in prov_models:
            return prov_models[model]
    return None


def compute_cost(
    tokens: TokenUsage | None,
    *,
    provider: str | None = None,
    model: str | None = None,
    table_path: str | None = None,
) -> float | None:
    """Return the computed cost in USD, or None if the model is unknown/no tokens."""
    if tokens is None:
        return None
    path = table_path or get_config().pricing.table
    table = _load_table(path)
    entry = _lookup(table, provider, model)
    if entry is None:
        return None
    in_rate = entry.get("input_per_1k", 0.0)
    out_rate = entry.get("output_per_1k", 0.0)
    # Absent cache rates fall back to the full input rate, not to zero (D21).
    read_rate = entry.get("cache_read_per_1k", in_rate)
    write_rate = entry.get("cache_write_per_1k", in_rate)
    return (
        tokens.input_tokens / 1000.0 * in_rate
        + tokens.output_tokens / 1000.0 * out_rate
        + (tokens.cache_read_tokens or 0) / 1000.0 * read_rate
        + (tokens.cache_write_tokens or 0) / 1000.0 * write_rate
    )


def rate_card(
    provider: str | None, model: str | None, table_path: str | None = None
) -> dict | None:
    """The raw price-table entry for a model, or None if it isn't listed."""
    path = table_path or get_config().pricing.table
    return _lookup(_load_table(path), provider, model)


def cache_rates_known(
    provider: str | None, model: str | None, table_path: str | None = None
) -> bool:
    """Whether the table declares real cache rates for this model.

    Callers that report *savings* must check this: with the D21 fallback in play,
    an undeclared model prices cache reads at the input rate, so its computed
    savings would be exactly zero — which is an unknown, not a measurement.
    """
    entry = rate_card(provider, model, table_path)
    return bool(entry) and "cache_read_per_1k" in entry


def is_known_model(provider: str | None, model: str | None, table_path: str | None = None) -> bool:
    path = table_path or get_config().pricing.table
    return _lookup(_load_table(path), provider, model) is not None
