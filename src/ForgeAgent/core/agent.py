from collections.abc import Iterator

from .state import RuntimeState


def _content_text(content) -> str:
    if isinstance(content, str):
        return content
    if isinstance(content, list):
        parts = []
        for item in content:
            if isinstance(item, str):
                parts.append(item)
            elif isinstance(item, dict):
                parts.append(str(item.get("text", item)))
            else:
                parts.append(str(item))
        return "".join(parts)
    return str(content or "")


def stream_agent_events(task: str, *, workspace, max_attempts: int = 3, max_parallel_agents: int = 3, max_parallel_searches: int = 3, max_loops: int = 10) -> Iterator[dict]:
    """Run the planner/actor/verifier graph and normalize graph updates for the CLI."""
    from ForgeAgent.graph.workflow import build_workflow

    runtime = RuntimeState(workspace)
    graph = build_workflow()
    inputs = {"task": task, "runtime": runtime, "attempts": 0, "max_attempts": max_attempts, "max_parallel_agents": max_parallel_agents, "max_parallel_searches": max_parallel_searches, "messages": []}
    try:
        for event in graph.stream(inputs, config={"max_concurrency": max_parallel_agents}, stream_mode=["updates", "custom"]):
            if isinstance(event, tuple) and len(event) == 2:
                mode, payload = event
            else:
                mode, payload = "updates", event
            if mode == "custom":
                if isinstance(payload, dict):
                    yield payload
                continue
            if not isinstance(payload, dict):
                continue
            for node, update in payload.items():
                if node == "planner":
                    yield {"type": "planner", "content": update}
                elif node in {"actor_dispatch", "actor_aggregate"}:
                    events = update.get("actor_events", [])
                    if node == "actor_dispatch":
                        for event_item in events:
                            if event_item.get("type") == "actor_batch_started":
                                yield event_item
                        for handoff in update.get("actor_handoffs", []):
                            yield {"type": "handoff", **handoff}
                        for event_item in events:
                            if event_item.get("type") != "actor_batch_started":
                                yield event_item
                    else:
                        yield from events
                elif node == "actor_worker":
                    yield from update.get("actor_events", [])
                elif node == "verifier":
                    yield {"type": "verifier", "passed": update.get("passed", False), "content": update}
                elif node == "final":
                    yield {"type": "final_answer", "content": update.get("final_answer", "")}
    except Exception as exc:
        yield {"type": "final_answer", "content": f"ForgeAgent stopped before completion: {exc}"}
