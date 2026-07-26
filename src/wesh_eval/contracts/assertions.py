"""Contract assertions — deterministic, $0-per-run (spec 03 §1.1).

Each assertion is a pure function `(trace, spans) -> ContractResult`. Adding an
assertion type = one class implementing `evaluate`. No external judge, no network.
"""

from __future__ import annotations

import re
from abc import ABC, abstractmethod
from typing import Any

from ..models import ContractResult, Span, SpanStatus, SpanType, Trace


# --------------------------------------------------------------------------- #
# small JSON-schema-like arg matcher (spec 03 §1.1)
# --------------------------------------------------------------------------- #
def _check_arg(name: str, value: Any, rule: dict) -> str | None:
    """Return a failure message, or None if the value satisfies the rule."""
    expected_type = rule.get("type")
    if expected_type:
        type_ok = {
            "string": str,
            "number": (int, float),
            "integer": int,
            "boolean": bool,
            "array": list,
            "object": dict,
        }.get(expected_type)
        if type_ok is None:
            return f"arg {name!r}: unknown type constraint {expected_type!r}"
        # bool is a subclass of int — exclude it from number/integer unless asked
        if expected_type in ("number", "integer") and isinstance(value, bool):
            return f"arg {name!r}: expected {expected_type}, got boolean"
        if not isinstance(value, type_ok):
            return f"arg {name!r}: expected {expected_type}, got {type(value).__name__}"

    if "min_length" in rule and hasattr(value, "__len__"):
        if len(value) < rule["min_length"]:
            return f"arg {name!r}: length {len(value)} < min_length {rule['min_length']}"
    if "max_length" in rule and hasattr(value, "__len__"):
        if len(value) > rule["max_length"]:
            return f"arg {name!r}: length {len(value)} > max_length {rule['max_length']}"
    if "min" in rule and isinstance(value, (int, float)):
        if value < rule["min"]:
            return f"arg {name!r}: {value} < min {rule['min']}"
    if "max" in rule and isinstance(value, (int, float)):
        if value > rule["max"]:
            return f"arg {name!r}: {value} > max {rule['max']}"
    if "enum" in rule and value not in rule["enum"]:
        return f"arg {name!r}: {value!r} not in enum {rule['enum']}"
    if "pattern" in rule and isinstance(value, str):
        if not re.search(rule["pattern"], value):
            return f"arg {name!r}: {value!r} does not match pattern {rule['pattern']!r}"
    return None


# --------------------------------------------------------------------------- #
# assertion base + registry
# --------------------------------------------------------------------------- #
class Assertion(ABC):
    type: str

    def __init__(self, spec: dict) -> None:
        self.spec = spec
        self.name = spec.get("name", self.type)

    @abstractmethod
    def evaluate(self, trace: Trace, spans: list[Span]) -> ContractResult: ...

    def _pass(self) -> ContractResult:
        return ContractResult(contract_name=self.name, passed=True)

    def _fail(self, reason: str, span_id: str | None = None) -> ContractResult:
        return ContractResult(
            contract_name=self.name, passed=False, failure_reason=reason, span_id=span_id
        )


_REGISTRY: dict[str, type[Assertion]] = {}


def register(cls: type[Assertion]) -> type[Assertion]:
    _REGISTRY[cls.type] = cls
    return cls


def build_assertion(spec: dict) -> Assertion:
    atype = spec.get("type")
    if atype not in _REGISTRY:
        raise ValueError(
            f"Unknown contract type {atype!r}. Known: {sorted(_REGISTRY)}"
        )
    return _REGISTRY[atype](spec)


# --------------------------------------------------------------------------- #
# assertion types (spec 03 §1.1)
# --------------------------------------------------------------------------- #
def _tool_spans(spans: list[Span]) -> list[Span]:
    return [s for s in spans if s.type == SpanType.EXECUTE_TOOL]


@register
class ToolAssertion(Assertion):
    """A tool was called, and (optional) its args match a schema."""

    type = "tool"

    def evaluate(self, trace: Trace, spans: list[Span]) -> ContractResult:
        tool = self.spec["tool"]
        matches = [s for s in _tool_spans(spans) if s.tool_name == tool]
        if not matches:
            return self._fail(f"tool {tool!r} was never called")
        arg_rules = self.spec.get("args")
        if not arg_rules:
            return self._pass()
        # at least one call must satisfy all arg rules
        last_err = None
        for span in matches:
            args = span.tool_args or {}
            err = None
            for arg_name, rule in arg_rules.items():
                if arg_name not in args:
                    err = f"tool {tool!r}: missing arg {arg_name!r}"
                    break
                err = _check_arg(arg_name, args[arg_name], rule)
                if err:
                    err = f"tool {tool!r}: {err}"
                    break
            if err is None:
                return self._pass()
            last_err = (err, span.id)
        return self._fail(last_err[0], last_err[1])


@register
class ToolAbsenceAssertion(Assertion):
    """Forbidden tools were NOT called."""

    type = "tool_absence"

    def evaluate(self, trace: Trace, spans: list[Span]) -> ContractResult:
        forbidden = set(self.spec.get("forbidden", []))
        for span in _tool_spans(spans):
            if span.tool_name in forbidden:
                return self._fail(
                    f"forbidden tool {span.tool_name!r} was called", span.id
                )
        return self._pass()


@register
class SequenceAssertion(Assertion):
    """Tool/step A occurred before B."""

    type = "sequence"

    @staticmethod
    def _first_index(spans: list[Span], selector: dict) -> int | None:
        tool = selector.get("tool")
        stype = selector.get("type")
        for i, s in enumerate(spans):
            if tool is not None and s.tool_name == tool:
                return i
            if stype is not None and s.type.value == stype:
                return i
        return None

    def evaluate(self, trace: Trace, spans: list[Span]) -> ContractResult:
        before = self.spec["before"]
        after = self.spec["after"]
        bi = self._first_index(spans, before)
        ai = self._first_index(spans, after)
        if bi is None:
            return self._fail(f"'before' step {before} never occurred")
        if ai is None:
            return self._fail(f"'after' step {after} never occurred")
        if bi >= ai:
            return self._fail(
                f"{before} (seq {spans[bi].sequence}) did not precede "
                f"{after} (seq {spans[ai].sequence})",
                spans[ai].id,
            )
        return self._pass()


@register
class ResourceAssertion(Assertion):
    """Cost / latency / token / step budgets."""

    type = "resource"

    def evaluate(self, trace: Trace, spans: list[Span]) -> ContractResult:
        if "max_cost_usd" in self.spec:
            limit = self.spec["max_cost_usd"]
            if trace.total_cost_usd > limit:
                return self._fail(
                    f"cost ${trace.total_cost_usd:.4f} exceeds max ${limit}"
                )
        if "max_duration_ms" in self.spec:
            limit = self.spec["max_duration_ms"]
            if trace.total_duration_ms is not None and trace.total_duration_ms > limit:
                return self._fail(
                    f"duration {trace.total_duration_ms:.0f}ms exceeds max {limit}ms"
                )
        if "max_tokens" in self.spec:
            limit = self.spec["max_tokens"]
            if trace.total_tokens > limit:
                return self._fail(f"tokens {trace.total_tokens} exceeds max {limit}")
        if "max_spans" in self.spec:
            limit = self.spec["max_spans"]
            if trace.span_count > limit:
                return self._fail(f"span_count {trace.span_count} exceeds max {limit}")
        return self._pass()


@register
class OutputAssertion(Assertion):
    """Final output matches a JSON schema and/or required fields."""

    type = "output"

    def evaluate(self, trace: Trace, spans: list[Span]) -> ContractResult:
        output = trace.output
        fields = self.spec.get("fields_present")
        if fields:
            if not isinstance(output, dict):
                return self._fail("output is not an object; required fields absent")
            missing = [f for f in fields if f not in output]
            if missing:
                return self._fail(f"output missing required fields: {missing}")
        schema = self.spec.get("schema")
        if schema:
            err = _validate_schema(output, schema)
            if err:
                return self._fail(f"output schema violation: {err}")
        return self._pass()


@register
class StatusAssertion(Assertion):
    """Error/recovery expectations."""

    type = "status"

    def evaluate(self, trace: Trace, spans: list[Span]) -> ContractResult:
        error_spans = [s for s in spans if s.status == SpanStatus.ERROR]
        if "max_errors" in self.spec:
            limit = self.spec["max_errors"]
            if len(error_spans) > limit:
                return self._fail(
                    f"{len(error_spans)} error spans exceed max_errors {limit}",
                    error_spans[limit].id if len(error_spans) > limit else None,
                )
        if self.spec.get("must_recover"):
            # every error span must be followed by a later OK span of the same kind
            for i, s in enumerate(spans):
                if s.status != SpanStatus.ERROR:
                    continue
                recovered = any(
                    later.status == SpanStatus.OK
                    and later.type == s.type
                    and later.tool_name == s.tool_name
                    for later in spans[i + 1 :]
                )
                if not recovered:
                    return self._fail(
                        f"error span {s.name!r} never recovered", s.id
                    )
        return self._pass()


# --------------------------------------------------------------------------- #
# minimal JSON-schema validation (subset — deterministic, no network)
# --------------------------------------------------------------------------- #
def _validate_schema(value: Any, schema: dict | str) -> str | None:
    """Validate against a small JSON-schema subset.

    If `schema` is a path string, it is loaded by the loader before reaching here;
    a bare string at this point is treated as an already-loaded error.
    """
    if not isinstance(schema, dict):
        return f"schema must be an object, got {type(schema).__name__}"

    stype = schema.get("type")
    type_map = {
        "object": dict,
        "array": list,
        "string": str,
        "number": (int, float),
        "integer": int,
        "boolean": bool,
    }
    if stype and stype in type_map:
        if stype in ("number", "integer") and isinstance(value, bool):
            return f"expected {stype}, got boolean"
        if not isinstance(value, type_map[stype]):
            return f"expected {stype}, got {type(value).__name__}"

    if stype == "object":
        required = schema.get("required", [])
        if not isinstance(value, dict):
            return "expected object"
        for key in required:
            if key not in value:
                return f"missing required property {key!r}"
        props = schema.get("properties", {})
        for key, subschema in props.items():
            if key in value:
                err = _validate_schema(value[key], subschema)
                if err:
                    return f"property {key!r}: {err}"
    if stype == "array":
        items = schema.get("items")
        if items and isinstance(value, list):
            for i, item in enumerate(value):
                err = _validate_schema(item, items)
                if err:
                    return f"item[{i}]: {err}"
    return None
