"""Surface 1 — inline capture (spec 02 §1.1).

For dev loops, CI, and embedding in an existing agent. Wrap the run; spans are
captured as the code executes and written per-artefact (01 §2). Contracts run when
the caller invokes run_contracts after the block, or the block finalizes the trace
on exit.

Two capture modes:
  - Manual — explicit helpers `t.chat(...)` / `t.tool(...)` (implemented here).
  - Auto   — subscribe to an active OTel/OpenInference instrumentor (capture/
             otel_hook.py seam; wired when an instrumentor is present).
"""

from __future__ import annotations

from contextlib import contextmanager
from typing import Any, Iterator

from ..lifecycle import end_trace, on_span_complete, start_trace
from ..models import Span, SpanStatus, SpanType, TokenUsage, Trace, TraceStatus
from ..storage import Repository, get_repository


class SpanRecorder:
    """Handle yielded by `t.chat()` / `t.tool()` for manual capture.

    The caller sets fields (args/result/tokens/...) during the `with` block; on
    exit the span is finalized and written (one on_span_complete = one DB insert).
    """

    def __init__(self, span: Span) -> None:
        self.span = span

    # convenience setters (attribute-style also works: rec.span.tool_args = ...)
    @property
    def args(self) -> dict[str, Any] | None:
        return self.span.tool_args

    @args.setter
    def args(self, value: dict[str, Any] | None) -> None:
        self.span.tool_args = value

    @property
    def result(self) -> Any:
        return self.span.tool_result

    @result.setter
    def result(self, value: Any) -> None:
        self.span.tool_result = value

    def record(self, response: Any) -> None:
        """Extract tokens / finish_reason / content from a provider response.

        Best-effort duck-typing across OpenAI/Anthropic-style responses; unknown
        shapes are stored raw in attributes so nothing is lost.
        """
        _extract_response(self.span, response)


class TraceContext:
    """Active trace handle returned by `trace(...)`."""

    def __init__(self, trace: Trace, repo: Repository) -> None:
        self._trace = trace
        self._repo = repo

    @property
    def id(self) -> str:
        return self._trace.id

    @property
    def trace(self) -> Trace:
        return self._trace

    def _new_span(self, name: str, type: SpanType, **kw) -> Span:
        return Span(
            trace_id=self._trace.id,
            parent_id=kw.pop("parent_id", None),
            name=name,
            type=type,
            **kw,
        )

    @contextmanager
    def chat(
        self, *, model: str | None = None, provider: str | None = None, name: str = "chat"
    ) -> Iterator[SpanRecorder]:
        span = self._new_span(name, SpanType.CHAT, model=model, provider=provider)
        rec = SpanRecorder(span)
        try:
            yield rec
        except Exception as e:
            _mark_error(span, e)
            on_span_complete(self._trace, span, repo=self._repo)
            raise
        on_span_complete(self._trace, span, repo=self._repo)

    @contextmanager
    def tool(self, tool_name: str, *, name: str | None = None) -> Iterator[SpanRecorder]:
        span = self._new_span(name or tool_name, SpanType.EXECUTE_TOOL, tool_name=tool_name)
        rec = SpanRecorder(span)
        try:
            yield rec
        except Exception as e:
            _mark_error(span, e)
            on_span_complete(self._trace, span, repo=self._repo)
            raise
        on_span_complete(self._trace, span, repo=self._repo)

    @contextmanager
    def span(self, name: str, type: SpanType, **kw) -> Iterator[SpanRecorder]:
        """Generic span for retrieval/decision/etc."""
        s = self._new_span(name, type, **kw)
        rec = SpanRecorder(s)
        try:
            yield rec
        except Exception as e:
            _mark_error(s, e)
            on_span_complete(self._trace, s, repo=self._repo)
            raise
        on_span_complete(self._trace, s, repo=self._repo)

    def add_span(self, span: Span) -> None:
        """Attach a pre-built span (e.g. from model.call) to this trace."""
        span.trace_id = self._trace.id
        on_span_complete(self._trace, span, repo=self._repo)


@contextmanager
def trace(
    agent_id: str,
    *,
    metadata: dict[str, Any] | None = None,
    input: Any | None = None,
    repo: Repository | None = None,
) -> Iterator[TraceContext]:
    """Inline capture context manager (spec 02 §1.1).

    Example:
        with trace("support-agent", metadata={"git": "a3f2"}) as t:
            result = my_agent.run(user_input)
        report = run_contracts(t.id, "contracts/support.yaml")
    """
    repo = repo or get_repository()
    t = start_trace(agent_id, metadata=metadata, source="inline", input=input, repo=repo)
    ctx = TraceContext(t, repo)
    status = TraceStatus.OK
    output: Any = None
    try:
        yield ctx
    except Exception:
        status = TraceStatus.ERROR
        raise
    finally:
        end_trace(t, output=output, status=status, repo=repo)


# --------------------------------------------------------------------------- #
# response extraction helpers (best-effort, duck-typed)
# --------------------------------------------------------------------------- #
def _mark_error(span: Span, exc: BaseException) -> None:
    span.status = SpanStatus.ERROR
    span.error = {"type": type(exc).__name__, "message": str(exc)}


def _as_dict(obj: Any) -> dict | None:
    if isinstance(obj, dict):
        return obj
    for attr in ("model_dump", "to_dict", "dict"):
        fn = getattr(obj, attr, None)
        if callable(fn):
            try:
                return fn()
            except Exception:  # pragma: no cover - defensive
                return None
    return None


def _extract_response(span: Span, response: Any) -> None:
    data = _as_dict(response) or {}

    usage = data.get("usage") or {}
    in_tok = usage.get("input_tokens") or usage.get("prompt_tokens") or usage.get("inputTokens") or 0
    out_tok = (
        usage.get("output_tokens")
        or usage.get("completion_tokens")
        or usage.get("outputTokens")
        or 0
    )
    # per-call breakdown across provider shapes (all optional)
    completion_details = usage.get("completion_tokens_details") or {}
    prompt_details = usage.get("prompt_tokens_details") or {}
    reasoning_tokens = completion_details.get("reasoning_tokens")
    cache_read = (
        prompt_details.get("cached_tokens")            # openai
        or usage.get("cache_read_input_tokens")        # anthropic
        or usage.get("cacheReadInputTokens")           # bedrock
    )
    cache_write = (
        usage.get("cache_creation_input_tokens")       # anthropic
        or usage.get("cacheWriteInputTokens")          # bedrock
    )
    if prompt_details.get("cached_tokens"):
        # OpenAI counts cached_tokens INSIDE prompt_tokens; Anthropic/Bedrock keep
        # cache reads separate. `prompt_tokens_details` only exists on the OpenAI
        # shape, so it is the reliable discriminator. Normalize to the disjoint
        # convention — input_tokens = uncached input everywhere (D20).
        in_tok = max(0, int(in_tok or 0) - int(prompt_details["cached_tokens"]))
    if in_tok or out_tok or reasoning_tokens or cache_read or cache_write:
        span.tokens = TokenUsage(
            input_tokens=int(in_tok or 0),
            output_tokens=int(out_tok or 0),
            reasoning_tokens=reasoning_tokens,
            cache_read_tokens=cache_read,
            cache_write_tokens=cache_write,
        )

    # response text + reasoning across shapes
    text: str | None = None
    structured_reasoning: str | None = None
    tool_calls: list[dict] = []

    choices = data.get("choices")
    if choices and isinstance(choices, list):  # openai-style
        span.finish_reason = choices[0].get("finish_reason")
        msg = choices[0].get("message") or {}
        if msg:
            span.output_messages = [msg]
            text = msg.get("content")
            tool_calls = msg.get("tool_calls") or []
    elif data.get("stop_reason") or data.get("stopReason"):  # anthropic / bedrock
        span.finish_reason = data.get("stop_reason") or data.get("stopReason")
        content = data.get("content")
        if content is None:  # bedrock nests under output.message.content
            content = ((data.get("output") or {}).get("message") or {}).get("content")
        if content is not None:
            span.output_messages = [{"role": "assistant", "content": content}]
            text, structured_reasoning, tool_calls = _split_blocks(content)

    # segment for auditability (reasoning / parsed answer), non-destructively
    from ..model.parsing import segment_response

    parsed = segment_response(
        text, structured_reasoning=structured_reasoning, tool_calls=tool_calls
    )
    if parsed.reasoning:
        span.reasoning = parsed.reasoning
    if parsed.answer_parsed is not None:
        span.output_parsed = parsed.answer_parsed

    if model := data.get("model"):
        span.model = span.model or model

    # keep the raw response so nothing is lost
    if data:
        span.attributes["raw_response"] = data


def _split_blocks(content: Any) -> tuple[str | None, str | None, list[dict]]:
    """From an Anthropic/Bedrock content-block list, return
    (text, reasoning, tool_calls). A plain string content returns as-is."""
    if isinstance(content, str):
        return content, None, []
    text_parts: list[str] = []
    reasoning_parts: list[str] = []
    tool_calls: list[dict] = []
    for block in content or []:
        if not isinstance(block, dict):
            continue
        btype = block.get("type")
        if "text" in block and btype in (None, "text"):
            text_parts.append(block["text"])
        elif btype == "thinking" and block.get("thinking"):
            reasoning_parts.append(block["thinking"])
        elif "reasoningContent" in block:
            rc = block["reasoningContent"] or {}
            rtext = (rc.get("reasoningText") or {}).get("text")
            if rtext:
                reasoning_parts.append(rtext)
        elif btype == "tool_use" or "toolUse" in block:
            tool_calls.append(block.get("toolUse", block))
    return (
        "".join(text_parts) or None,
        "\n\n".join(reasoning_parts) or None,
        tool_calls,
    )
