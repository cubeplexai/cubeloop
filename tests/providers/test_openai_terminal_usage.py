"""A final usage record can precede a stream error. No network or real account."""

from __future__ import annotations
import asyncio
import json
from functools import partial
from typing import Any
import httpx
import openai
import pytest
from cubeloop.providers.base import Model, StreamOptions
from cubeloop.providers.openai import OpenAIProvider
from cubeloop.providers.openai_responses import OpenAIResponsesProvider


def wire(obj: dict[str, Any]) -> bytes:
    return b"data: " + json.dumps(obj).encode() + b"\n\n"


def chunks(api: str, kind: str) -> list[bytes]:
    usage: dict[str, Any] = {
        "input_tokens": 12,
        "output_tokens": 3,
        "input_tokens_details": {"cached_tokens": 4},
        "total_tokens": 15,
    }
    if kind == "missing":
        del usage["output_tokens"]
    if kind == "null":
        usage["input_tokens"] = None
    if kind == "negative":
        usage.update(input_tokens=-1, total_tokens=2)
    if kind == "cache":
        usage["input_tokens_details"] = {"cached_tokens": 13}
    if kind == "total":
        usage["total_tokens"] = 16
    if kind == "zero":
        usage.update(
            input_tokens=0, output_tokens=0, input_tokens_details=None, total_tokens=0
        )
    if kind == "no_total":
        del usage["total_tokens"]
    if api == "responses":
        status = "failed" if kind == "failed" else "completed"
        event = "response." + status
        if kind == "interim":
            event = "response.in_progress"
        return [
            wire({"type": "response.created", "response": {"id": "r"}}),
            wire(
                {
                    "type": event,
                    "response": {
                        "id": "r" if kind != "cross" else "other",
                        "status": status,
                        "usage": usage,
                        "output": [],
                    },
                }
            ),
        ]
    mapped = {
        k.replace("input_tokens", "prompt_tokens").replace(
            "output_tokens", "completion_tokens"
        ): v
        for k, v in usage.items()
    }
    prefix = wire(
        {
            "id": "r",
            "choices": [
                {
                    "index": 0,
                    "delta": {"content": "ok"},
                    "finish_reason": None if kind == "interim" else "stop",
                }
            ],
        }
    )
    tail = wire(
        {"id": "r" if kind != "cross" else "other", "choices": [], "usage": mapped}
    )
    extra = []
    if kind == "conflict":
        extra.append(
            wire(
                {
                    "id": "r",
                    "choices": [],
                    "usage": dict(mapped, prompt_tokens=11, total_tokens=14),
                }
            )
        )
    if kind == "duplicate":
        extra.append(tail)
    return [prefix, tail, *extra]


async def run(
    monkeypatch, api, kind, *, signal=False, clean=False, hook=None, packets=None
):
    stop = asyncio.Event()

    class Stream(httpx.AsyncByteStream):
        async def __aiter__(self):
            for i, chunk in enumerate(packets or chunks(api, kind)):
                if i == 1 and signal:
                    stop.set()
                yield chunk
            if clean:
                yield b"data: [DONE]\n\n"
            else:
                raise httpx.ReadError("fixture")

    async def send(_):
        return httpx.Response(
            200, headers={"content-type": "text/event-stream"}, stream=Stream()
        )

    async with httpx.AsyncClient(transport=httpx.MockTransport(send)) as client:
        monkeypatch.setattr(
            openai, "AsyncOpenAI", partial(openai.AsyncOpenAI, http_client=client)
        )
        provider = (OpenAIProvider if api == "chat" else OpenAIResponsesProvider)(
            api_key="fixture", base_url="https://offline.invalid/v1"
        )
        options = StreamOptions(signal=stop)
        if hook:
            options = options.model_copy(update={"on_terminal_usage": hook})
        return await provider.generate(
            Model(id="test", provider_id="openai"), [], options=options
        )


@pytest.mark.parametrize(
    "api,kind",
    [
        ("chat", "drop"),
        ("chat", "duplicate"),
        ("responses", "failed"),
        ("responses", "empty"),
    ],
)
@pytest.mark.parametrize("signal", [False, True])
async def test_terminal_usage_survives_failure(monkeypatch, api, kind, signal):
    msg = await run(monkeypatch, api, kind, signal=signal)
    assert msg.stop_reason == ("aborted" if signal else "error")
    assert (
        msg.usage.input_tokens,
        msg.usage.output_tokens,
        msg.usage.cache_read_tokens,
    ) == (8, 3, 4)


@pytest.mark.parametrize("api", ["chat", "responses"])
@pytest.mark.parametrize(
    "kind",
    [
        "missing",
        "null",
        "negative",
        "cache",
        "total",
        "zero",
        "no_total",
        "interim",
        "cross",
    ],
)
@pytest.mark.parametrize("signal", [False, True])
async def test_unproved_usage_stays_unknown(monkeypatch, api, kind, signal):
    msg = await run(monkeypatch, api, kind, signal=signal)
    assert not msg.usage.model_fields_set


@pytest.mark.parametrize("clean", [True, False])
async def test_conflicting_usage_revokes_observation(monkeypatch, clean):
    seen = []
    msg = await run(monkeypatch, "chat", "conflict", clean=clean, hook=seen.append)
    assert len(seen) == 2 and seen[0].input_tokens == 8 and seen[1] is None
    assert not msg.usage.model_fields_set


async def test_observation_is_isolated_from_failing_listener(monkeypatch):
    def observer(value):
        value.input_tokens = 999
        raise RuntimeError("listener")

    msg = await run(monkeypatch, "chat", "duplicate", clean=True, hook=observer)
    assert msg.stop_reason == "stop"
    assert msg.usage.input_tokens == 8 and msg.usage.cache_read_tokens == 4


async def test_later_calls_do_not_inherit_terminal_usage(monkeypatch):
    first = await run(monkeypatch, "chat", "duplicate")
    monkeypatch.undo()
    second = await run(monkeypatch, "chat", "missing")
    assert first.usage.input_tokens == 8 and not second.usage.model_fields_set


def success_packets(api: str, case: str) -> list[bytes]:
    details = {"cached_tokens": 4}
    if case == "cache_null":
        details = {"cached_tokens": None}
    if case == "cache_omitted":
        details = {}
    if api == "responses":
        return [
            wire(
                {
                    "type": "response.output_item.added",
                    "item": {"id": "msg", "type": "message", "content": []},
                }
            ),
            wire({"type": "response.output_text.delta", "delta": "ok"}),
            wire(
                {
                    "type": "response.completed",
                    "response": {
                        "id": "r",
                        "status": "completed",
                        "output": [],
                        "usage": {
                            "input_tokens": 12,
                            "output_tokens": 3,
                            "total_tokens": 15,
                            "input_tokens_details": details,
                        },
                    },
                }
            ),
        ]
    usage = {
        "prompt_tokens": 12,
        "completion_tokens": 3,
        "total_tokens": 15,
        "prompt_tokens_details": details,
    }
    choices = [{"index": 0, "delta": {"content": "ok"}, "finish_reason": "stop"}]
    if case in {"inline", "metadata", "inline_metadata"}:
        choices[0]["finish_reason"] = None
    if case == "multi":
        choices.append(
            {"index": 1, "delta": {"content": "second"}, "finish_reason": "stop"}
        )
    prefix = {"id": "r", "choices": choices}
    if case == "inline":
        return [wire(dict(prefix, usage=usage))]
    if case == "inline_metadata":
        return [
            wire(prefix),
            wire(
                {
                    "id": "r",
                    "choices": [{"index": 0, "delta": {}, "finish_reason": None}],
                    "usage": usage,
                }
            ),
        ]
    tail = wire({"id": "r", "choices": [], "usage": usage})
    if case == "separate_choices":
        return [
            wire(prefix),
            wire(
                {
                    "id": "r",
                    "choices": [
                        {
                            "index": 1,
                            "delta": {"content": "second"},
                            "finish_reason": "stop",
                        }
                    ],
                }
            ),
            tail,
        ]
    if case == "preliminary":
        return [
            wire(
                {
                    "id": "r",
                    "choices": [],
                    "usage": {
                        "prompt_tokens": 0,
                        "completion_tokens": 0,
                        "total_tokens": 0,
                    },
                }
            ),
            wire(prefix),
            tail,
        ]
    return [wire(prefix), tail]


@pytest.mark.parametrize(
    "api,case",
    [
        ("responses", "cache_null"),
        ("responses", "cache_omitted"),
        ("chat", "cache_null"),
        ("chat", "cache_omitted"),
        ("chat", "multi"),
        ("chat", "separate_choices"),
        ("chat", "inline"),
        ("chat", "metadata"),
        ("chat", "inline_metadata"),
        ("chat", "preliminary"),
    ],
)
async def test_success_counts_once_even_when_cache_breakdown_is_absent(
    monkeypatch, api, case
):
    msg = await run(
        monkeypatch, api, case, packets=success_packets(api, case), clean=True
    )
    assert msg.stop_reason == "stop"
    expected_cache = 0 if case in {"cache_null", "cache_omitted"} else 4
    assert msg.usage.input_tokens + msg.usage.cache_read_tokens == 12
    assert msg.usage.cache_read_tokens == expected_cache
    assert msg.usage.output_tokens == 3


@pytest.mark.parametrize(
    "case", ["multi", "separate_choices", "inline", "metadata", "inline_metadata"]
)
async def test_ambiguous_completion_cannot_recover_on_failure(monkeypatch, case):
    seen = []
    msg = await run(
        monkeypatch,
        "chat",
        case,
        packets=success_packets("chat", case),
        hook=seen.append,
    )
    assert msg.stop_reason == "error"
    assert not msg.usage.model_fields_set and not seen


@pytest.mark.parametrize("api", ["chat", "responses"])
@pytest.mark.parametrize("case", ["cache_null", "cache_omitted"])
async def test_incomplete_cache_breakdown_does_not_enlarge_failure_recovery(
    monkeypatch, api, case
):
    packets = success_packets(api, case)
    if api == "responses":
        packets[-1] = packets[-1].replace(b"completed", b"failed")
    msg = await run(monkeypatch, api, case, packets=packets)
    assert msg.stop_reason == "error"
    assert not msg.usage.model_fields_set
