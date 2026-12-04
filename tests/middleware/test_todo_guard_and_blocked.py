from __future__ import annotations

from typing import Any

from cubeloop import Agent
from cubeloop.checkpointer.memory import MemoryCheckpointer
from cubeloop.middleware.todo import TodoListMiddleware, _write_todos_payload_error
from cubeloop.providers.base import UserMessage, is_synthetic_message
from cubeloop.providers.faux import FauxProvider, faux_assistant_message, faux_tool_call
from cubeloop.session import PromptExecutionRequest


def _make_agent(
    responses: list[Any],
    *,
    checkpointer: MemoryCheckpointer | None = None,
) -> tuple[Agent, FauxProvider, MemoryCheckpointer]:
    provider = FauxProvider(provider_id="faux")
    provider.set_responses(responses)
    storage = checkpointer or MemoryCheckpointer()
    todo = TodoListMiddleware(extra_ref=lambda: agent.session.state_context)
    agent = Agent(
        model=provider.model("faux"),
        tools=[],
        middleware=[todo],
        checkpointer=storage,
        thread_id="todo-blocked-test",
    )
    return agent, provider, storage


def test_blocked_status_validation_rules() -> None:
    # Valid: blocked + completed + pending with no in_progress
    assert (
        _write_todos_payload_error(
            [
                {"content": "Read-only check", "status": "completed"},
                {"content": "Run RESET MASTER after approval", "status": "blocked"},
                {"content": "Verify replication", "status": "pending"},
            ]
        )
        is None
    )

    # Valid: blocked alongside a single in_progress task
    assert (
        _write_todos_payload_error(
            [
                {"content": "Wait for approval", "status": "blocked"},
                {"content": "Prepare rollback notes", "status": "in_progress"},
            ]
        )
        is None
    )

    # Invalid: pending without in_progress or blocked
    assert (
        _write_todos_payload_error(
            [
                {"content": "Read-only check", "status": "completed"},
                {"content": "Next step", "status": "pending"},
            ]
        )
        is not None
    )


async def test_guard_retries_do_not_reset_on_write_todos_loop() -> None:
    """Alternating write_todos (still unfinished) and plain-text turns must escalate to blocked."""
    in_progress_todos = [
        {"content": "Read-only check", "status": "completed"},
        {"content": "Run RESET MASTER after approval", "status": "in_progress"},
    ]
    call_write = lambda: faux_assistant_message(  # noqa: E731
        faux_tool_call("write_todos", {"todos": in_progress_todos})
    )
    responses = [
        call_write(),
        faux_assistant_message("Waiting for approval."),  # retry 1 -> todo_guard
        call_write(),
        faux_assistant_message("Still waiting."),  # retry 2 -> todo_guard
        call_write(),
        faux_assistant_message("Still waiting again."),  # retry 3 -> todo_blocked
        faux_assistant_message("Run paused because todos could not be finalized."),
        faux_assistant_message("Should never be reached."),
    ]
    agent, provider, storage = _make_agent(responses)
    result = await agent.session.execute(
        PromptExecutionRequest(run_id="run-1", attempt_id="att-1", message="check")
    )

    assert result.outcome == "completed"
    # Must stop via blocked-guard escalation rather than looping indefinitely.
    assert provider.call_count == 7
    checkpoint = await storage.load("todo-blocked-test")
    assert checkpoint is not None
    assert any(
        isinstance(msg, UserMessage)
        and is_synthetic_message(msg)
        and msg.metadata.get("synthetic_source") == "todo_blocked"
        for msg in checkpoint.messages
    )


async def test_blocked_status_allows_clean_finalization() -> None:
    """Marking waiting tasks as blocked with no in_progress allows the turn to finish cleanly."""
    blocked_todos = [
        {"content": "Read-only check", "status": "completed"},
        {"content": "Run RESET MASTER after approval", "status": "blocked"},
        {"content": "Verify replication", "status": "pending"},
    ]
    responses = [
        faux_assistant_message(faux_tool_call("write_todos", {"todos": blocked_todos})),
        faux_assistant_message("Plan ready; waiting for your approval to proceed."),
        faux_assistant_message("Should never be reached."),
    ]
    agent, provider, _ = _make_agent(responses)
    result = await agent.session.execute(
        PromptExecutionRequest(run_id="run-1", attempt_id="att-1", message="plan")
    )

    assert result.outcome == "completed"
    assert provider.call_count == 2
    assert agent.session.state_context["todos"] == blocked_todos


async def test_blocked_todos_persist_to_next_turn_and_complete() -> None:
    """On the next user turn, the model sees the blocked todos and can complete them."""
    storage = MemoryCheckpointer()
    blocked_todos = [
        {"content": "Read-only check", "status": "completed"},
        {"content": "Run RESET MASTER after approval", "status": "blocked"},
    ]
    completed_todos = [
        {"content": "Read-only check", "status": "completed"},
        {"content": "Run RESET MASTER after approval", "status": "completed"},
    ]
    agent, provider, _ = _make_agent(
        [
            faux_assistant_message(
                faux_tool_call("write_todos", {"todos": blocked_todos})
            ),
            faux_assistant_message("Waiting for approval."),
        ],
        checkpointer=storage,
    )
    res1 = await agent.session.execute(
        PromptExecutionRequest(run_id="run-1", attempt_id="att-1", message="plan")
    )
    assert res1.outcome == "completed"

    # Turn 2: user approves; model sees blocked todo in [Current todo list] and completes it.
    provider.set_responses(
        [
            faux_assistant_message(
                faux_tool_call("write_todos", {"todos": completed_todos})
            ),
            faux_assistant_message("Approved steps completed."),
        ]
    )
    res2 = await agent.session.execute(
        PromptExecutionRequest(
            run_id="run-2", attempt_id="att-1", message="Approved, proceed."
        )
    )
    assert res2.outcome == "completed"
    assert provider.call_count == 4

    # Verify the persisted blocked todos remain in state/context across turns.
    assert agent.session.state_context["todos"] == completed_todos
    checkpoint = await storage.load("todo-blocked-test")
    assert checkpoint is not None
    assert not any(
        isinstance(msg, UserMessage)
        and is_synthetic_message(msg)
        and msg.metadata.get("synthetic_source") == "todo_guard"
        for msg in checkpoint.messages
    )
