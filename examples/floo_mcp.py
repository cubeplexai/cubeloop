"""Floo MCP agent — recipe example.

Loads Floo's remote MCP tools over Streamable HTTP and hands them to a
CubeLoop agent, so the agent can build and run production web apps:
hosting, Postgres, auth, scheduled jobs, and storage.

    export FLOO_KEY=...            # your Floo API key
    uv run --extra mcp python examples/floo_mcp.py
    uv run --extra mcp python examples/floo_mcp.py "List my Floo apps."

Requires: cubeloop[mcp]
Set ANTHROPIC_API_KEY or OPENAI_API_KEY before running (see _provider.py).
Floo MCP docs: https://getfloo.com/docs/guides/mcp
"""

import asyncio
import os
import sys

from cubeloop import Agent
from cubeloop.mcp import load_mcp_tools_http

from _provider import MODEL_ID, provider


async def main() -> None:
    floo_key = os.environ.get("FLOO_KEY")
    if not floo_key:
        print(
            "Error: set FLOO_KEY to your Floo API key before running.",
            file=sys.stderr,
        )
        sys.exit(1)

    discovery = await load_mcp_tools_http(
        server_url="https://api.getfloo.com/mcp",
        headers={"Authorization": f"Bearer {floo_key}"},
        transport="streamable_http",
        timeout=30.0,
    )
    print(f"Loaded {len(discovery.tools)} Floo tools.")

    agent = Agent(
        model=provider.model(MODEL_ID),
        system_prompt=(
            "You are a helpful assistant with Floo tools for building and "
            "running production web apps. Use the tools; don't guess."
        ),
        tools=discovery.tools,
    )

    def on_event(event, signal=None):
        if event.type == "message_update" and event.stream_event.type == "text_delta":
            print(event.stream_event.delta, end="", flush=True)
        elif event.type == "tool_execution_start":
            print(f"\n[calling {event.tool_name}({event.args})]")
        elif event.type == "agent_end":
            print()

    agent.subscribe(on_event)

    prompt = " ".join(sys.argv[1:]) or "List my Floo apps and summarize what is running."
    task = asyncio.create_task(agent.prompt(prompt))
    try:
        await task
    except KeyboardInterrupt:
        agent.abort()
        await agent.wait_for_idle()


if __name__ == "__main__":
    asyncio.run(main())
