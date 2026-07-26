"""Invariant checks — the only deterministic pass/fail in the ledger (spec 03 §2.3b).

The user declares, per key, rules that must hold. Violating a *declared* invariant
is a real, deterministic bug signal — no gold answer, no guessing. Legitimate drift
is recorded (state.py); illegitimate drift is caught only when it breaks a rule the
user stated.

Supported invariant kinds (pure logic over keyed values):
    stable_once_set, must_not_change, relational bounds (<=, <, ==, !=, >, >=)
    across keys, member_of a prior span's set, range/format constraints,
    not_in_future / temporal ordering.

Invariant violations carry VERDICT authority (a contract can gate on them).
"""

from __future__ import annotations

import re
from datetime import date, datetime, timezone
from typing import Any

from ..models import LedgerFinding, Span, Verdict
from .state import StateTimeline

_REL_RE = re.compile(r"^\s*(\w[\w.]*)\s*(<=|>=|==|!=|<|>)\s*([\w.\-]+)\s*$")


def _verdict() -> Verdict:
    return Verdict(label="contradicted", source="invariant", authority="verdict")


def _finding(kind: str, span_id: str | None, detail: dict) -> LedgerFinding:
    return LedgerFinding(
        kind=kind, span_id=span_id, detail=detail, severity="error", verdict=_verdict()
    )


def _as_number(value: Any) -> float | None:
    if isinstance(value, bool):
        return None
    if isinstance(value, (int, float)):
        return float(value)
    if isinstance(value, str):
        try:
            return float(value)
        except ValueError:
            return None
    return None


def _parse_temporal(value: Any) -> datetime | None:
    if isinstance(value, datetime):
        return value
    if isinstance(value, date):
        return datetime(value.year, value.month, value.day, tzinfo=timezone.utc)
    if isinstance(value, str):
        try:
            dt = datetime.fromisoformat(value.replace("Z", "+00:00"))
            return dt if dt.tzinfo else dt.replace(tzinfo=timezone.utc)
        except ValueError:
            return None
    return None


def _check_stable(timeline: StateTimeline, key: str) -> LedgerFinding | None:
    obs = timeline.timelines.get(key, [])
    if len(obs) < 2:
        return None
    first = obs[0].value
    for o in obs[1:]:
        if o.value != first:
            return _finding(
                "invariant_violation",
                o.span_id,
                {
                    "key": key,
                    "rule": "stable_once_set",
                    "timeline": timeline.values(key),
                    "first": first,
                    "changed_to": o.value,
                },
            )
    return None


def _check_relational(timeline: StateTimeline, expr: str) -> LedgerFinding | None:
    m = _REL_RE.match(expr)
    if not m:
        return None
    left, op, right = m.group(1), m.group(2), m.group(3)

    left_vals = timeline.values(left)
    if not left_vals:
        return None
    lval = _as_number(left_vals[-1])

    # right side is either another tracked key or a literal number
    right_vals = timeline.values(right)
    if right_vals:
        rval = _as_number(right_vals[-1])
        right_repr = right
    else:
        rval = _as_number(right)
        right_repr = right
    if lval is None or rval is None:
        return None

    ok = {
        "<=": lval <= rval,
        ">=": lval >= rval,
        "<": lval < rval,
        ">": lval > rval,
        "==": lval == rval,
        "!=": lval != rval,
    }[op]
    if ok:
        return None
    span_id = timeline.timelines[left][-1].span_id
    return _finding(
        "invariant_violation",
        span_id,
        {"rule": expr, "left": lval, "op": op, "right": rval, "right_key": right_repr},
    )


def _check_member_of(
    timeline: StateTimeline, key: str, spans: list[Span], source: str
) -> LedgerFinding | None:
    obs = timeline.timelines.get(key, [])
    if not obs:
        return None
    # build the allowed set from the named source across spans
    allowed: set = set()
    for s in spans:
        if source == "retrieval" or source == "retrieved":
            for item in s.retrieved or []:
                if isinstance(item, dict):
                    for v in item.values():
                        if isinstance(v, (str, int, float)):
                            allowed.add(v)
                else:
                    allowed.add(item)
    value = obs[-1].value
    if allowed and value not in allowed:
        return _finding(
            "fabricated_value",
            obs[-1].span_id,
            {"key": key, "rule": "member_of", "source": source, "value": value},
        )
    return None


def _check_not_in_future(timeline: StateTimeline, key: str) -> LedgerFinding | None:
    obs = timeline.timelines.get(key, [])
    if not obs:
        return None
    dt = _parse_temporal(obs[-1].value)
    if dt is None:
        return None
    if dt > datetime.now(timezone.utc):
        return _finding(
            "invariant_violation",
            obs[-1].span_id,
            {"key": key, "rule": "not_in_future", "value": obs[-1].value},
        )
    return None


def _check_range(
    timeline: StateTimeline, key: str, rule: dict
) -> LedgerFinding | None:
    obs = timeline.timelines.get(key, [])
    if not obs:
        return None
    value = obs[-1].value
    num = _as_number(value)
    if "min" in rule and num is not None and num < rule["min"]:
        return _finding(
            "invariant_violation",
            obs[-1].span_id,
            {"key": key, "rule": f"min {rule['min']}", "value": value},
        )
    if "max" in rule and num is not None and num > rule["max"]:
        return _finding(
            "invariant_violation",
            obs[-1].span_id,
            {"key": key, "rule": f"max {rule['max']}", "value": value},
        )
    if "format" in rule and isinstance(value, str):
        if not re.search(rule["format"], value):
            return _finding(
                "invariant_violation",
                obs[-1].span_id,
                {"key": key, "rule": f"format {rule['format']}", "value": value},
            )
    return None


def check_invariants(
    timeline: StateTimeline, invariants: list[dict], spans: list[Span]
) -> list[LedgerFinding]:
    """Evaluate user-declared invariants against the keyed-value timeline.

    Each invariant is a dict, e.g.:
        {key: order_id, rule: stable_once_set}
        {rule: "refund <= order_total"}
        {key: cited_doc_id, rule: member_of, source: retrieval}
        {key: delivery_date, rule: not_in_future}
        {key: score, rule: range, min: 0, max: 1}
    """
    findings: list[LedgerFinding] = []
    for inv in invariants:
        rule = inv.get("rule")
        key = inv.get("key")
        f: LedgerFinding | None = None
        if rule in ("stable_once_set", "must_not_change") and key:
            f = _check_stable(timeline, key)
        elif rule == "member_of" and key:
            f = _check_member_of(timeline, key, spans, inv.get("source", "retrieval"))
        elif rule == "not_in_future" and key:
            f = _check_not_in_future(timeline, key)
        elif rule == "range" and key:
            f = _check_range(timeline, key, inv)
        elif rule and _REL_RE.match(str(rule)):
            f = _check_relational(timeline, str(rule))
        if f is not None:
            findings.append(f)
    return findings
