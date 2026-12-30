"""Request-local evidence for OpenAI streaming calls. Never infer missing counts."""

from __future__ import annotations

from typing import Any

from cubeloop.providers.base import StreamOptions, Usage, _log_listener_exception


def _read(raw: Any, *, chat: bool) -> Usage | None:
    key = "prompt_tokens" if chat else "input_tokens"
    prompt = getattr(raw, key, None)
    output = getattr(raw, "completion_tokens" if chat else "output_tokens", None)
    total = getattr(raw, "total_tokens", None)
    details = getattr(raw, f"{key}_details", None)
    cached = getattr(details, "cached_tokens", None)
    # SDKs materialize absent optional breakdown fields as None. The
    # authoritative prompt count still includes the entire cached prefix.
    if cached is None:
        cached = 0
    if (
        type(prompt) is not int
        or type(output) is not int
        or type(cached) is not int
        or min(prompt, output, cached) < 0
        or cached > prompt
        or prompt + output == 0
        or (total is not None and (type(total) is not int or total != prompt + output))
    ):
        return None
    return Usage(
        input_tokens=prompt - cached, output_tokens=output, cache_read_tokens=cached
    )


class OpenAIUsage:
    """Keep ordinary usage separate from evidence safe to use on abnormal exit."""

    def __init__(self, options: StreamOptions) -> None:
        self._observer = options.on_terminal_usage
        self._id: str | None = None
        self._invalid = False
        self._finished = False
        self._ambiguous = False
        self._final: Usage | None = None
        self.normal = Usage()

    def _notify(self, usage: Usage | None) -> None:
        if self._observer is None:
            return
        try:
            self._observer(usage)
        except Exception as exc:
            _log_listener_exception(self._observer, exc)

    def _invalidate(self) -> None:
        self._invalid = True
        self.normal = Usage()
        if self._final is not None:
            self._final = None
            self._notify(None)

    def _bind(self, packet: Any) -> None:
        value = getattr(packet, "id", None)
        if value:
            if self._id is not None and self._id != value:
                self._invalidate()
            self._id = value

    def _record(self, raw: Any, *, chat: bool, terminal: bool) -> None:
        if raw is None or self._invalid:
            return
        usage = _read(raw, chat=chat)
        if usage is None:
            # Some servers emit empty running statistics before the final
            # record. Never let provisional data certify an interrupted call.
            if terminal or self._final is not None:
                self._invalidate()
            else:
                self.normal = Usage()
            return
        if self._final is not None and self._final != usage:
            self._invalidate()
            return
        self.normal = usage
        # Some compatible servers omit the total on normal completion. During
        # failure recovery require independent agreement with an explicit total.
        details = getattr(
            raw, "prompt_tokens_details" if chat else "input_tokens_details", None
        )
        if (
            not terminal
            or getattr(details, "cached_tokens", 0) is None
            or getattr(raw, "total_tokens", None) is None
            or self._final is not None
        ):
            return
        self._final = usage.model_copy()
        self._notify(usage.model_copy())

    def chat(self, chunk: Any) -> None:
        self._bind(chunk)
        choices = getattr(chunk, "choices", None)
        if choices:
            # Chat usage is a per-request total even for multiple choices.
            # Keep a normal completion's counters, but require a single,
            # unambiguous finish boundary to recover from a later failure.
            if (
                len(choices) != 1
                or self._finished
                or getattr(choices[0], "index", 0) != 0
            ):
                self._ambiguous = True
                if self._final is not None:
                    self._final = None
                    self._notify(None)
            self._finished = bool(getattr(choices[0], "finish_reason", None))
        self._record(
            getattr(chunk, "usage", None),
            chat=True,
            terminal=self._finished and not self._ambiguous,
        )

    def responses(self, event: Any) -> None:
        response = getattr(event, "response", None)
        self._bind(response)
        if event.type not in {
            "response.completed",
            "response.failed",
            "response.incomplete",
            "response.cancelled",
        }:
            return
        status = getattr(response, "status", None)
        if status and event.type != f"response.{status}":
            self._invalidate()
            return
        self._record(getattr(response, "usage", None), chat=False, terminal=True)

    def on_failure(self) -> Usage:
        return self._final.model_copy() if self._final is not None else Usage()
