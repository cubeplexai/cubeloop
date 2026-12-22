from __future__ import annotations

from collections.abc import Callable

from cubeloop.providers.base import (
    ImageContent,
    Message,
    TextContent,
    ToolResultMessage,
)

_PRUNE_KEEP_CHARS = 120

ToolResultCompressor = Callable[[ToolResultMessage], str | None]


def prune_tool_results(
    messages: list[Message],
    *,
    tail_start: int,
    compressor: ToolResultCompressor | None = None,
) -> tuple[list[Message], dict[int, str]]:
    """Replace old ToolResultMessage content with a compact one-liner.

    Messages at indices ``>= tail_start`` are the protected tail and are left
    intact. Among ``messages[:tail_start]``, results that contain no images and
    whose text content is already short (<= ``_PRUNE_KEEP_CHARS`` chars) are
    also kept as-is — pruning them would not save tokens worth the loss of
    context.

    When *compressor* is provided it is called for each candidate message.
    Returning a ``str`` marks that tool result as **preserved** — the text
    will be attached verbatim to the compaction summary (handled by the
    caller). Returning ``None`` falls through to the default pruning logic.

    Returns:
        A ``(pruned_messages, preserved)`` tuple.  ``preserved`` maps the
        original message index to the text returned by the compressor.

    Input is never mutated; new messages are produced via ``model_copy``.
    """
    if tail_start <= 0:
        return list(messages), {}

    result: list[Message] = []
    preserved: dict[int, str] = {}
    for i, msg in enumerate(messages):
        if i >= tail_start or not isinstance(msg, ToolResultMessage):
            result.append(msg)
            continue

        if compressor is not None:
            action = compressor(msg)
            if action is not None:
                preserved[i] = action
                summary = f"[{msg.tool_name}] preserved"
                result.append(
                    msg.model_copy(update={"content": [TextContent(text=summary)]})
                )
                continue

        text = _extract_text(msg)
        image_count = _count_images(msg)
        if image_count == 0 and len(text) <= _PRUNE_KEEP_CHARS:
            result.append(msg)
            continue

        summary = _format_pruned_summary(msg.tool_name, text, image_count)
        result.append(msg.model_copy(update={"content": [TextContent(text=summary)]}))

    return result, preserved


def _extract_text(msg: ToolResultMessage) -> str:
    parts: list[str] = []
    for block in msg.content:
        if isinstance(block, TextContent) and block.text:
            parts.append(block.text)
    return "\n".join(parts)


def _count_images(msg: ToolResultMessage) -> int:
    return sum(1 for block in msg.content if isinstance(block, ImageContent))


def _format_pruned_summary(tool_name: str, text: str, image_count: int) -> str:
    text_len = len(text)
    if image_count == 0:
        return f"[{tool_name}] {text_len} chars"
    image_label = "1 image" if image_count == 1 else f"{image_count} images"
    if text_len == 0:
        return f"[{tool_name}] {image_label}"
    if text_len <= _PRUNE_KEEP_CHARS:
        return f"{text}\n[{image_label} omitted]"
    return f"[{tool_name}] {text_len} chars, {image_label}"
