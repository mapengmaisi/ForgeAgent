import operator
from typing import Annotated, Literal, TypedDict

from langchain_core.messages import BaseMessage
from langgraph.graph.message import add_messages

from ForgeAgent.core.state import RuntimeState

ActorKind = Literal["search", "code", "test", "review"]
ActorTaskStatus = Literal[
    "pending", "ready", "queued", "running", "succeeded", "failed",
    "retry_wait", "blocked", "cancelled",
]


class TodoItem(TypedDict):
    id: str
    content: str
    status: str
    note: str


class VerificationResult(TypedDict):
    command: str
    ok: bool
    exit_code: int | None
    stdout: str
    stderr: str


class ActorTask(TypedDict, total=False):
    id: str
    todo_ids: list[str]
    title: str
    actor_kind: ActorKind
    instruction: str
    depends_on: list[str]
    status: ActorTaskStatus
    write_set: list[str]
    output_contract: dict
    attempt: int
    max_retries: int
    timeout_seconds: int
    error: str


class ActorResult(TypedDict, total=False):
    task_id: str
    actor_kind: ActorKind
    ok: bool
    summary: str
    changed_files: list[str]
    sources: list[dict]
    verification: list[dict]
    error: str
    started_at: str
    finished_at: str
    duration_ms: int


class ActorHandoff(TypedDict, total=False):
    from_agent: str
    to_agent: str
    task_id: str
    instruction: str
    status: str
    timestamp: str


class ForgeGraphState(TypedDict, total=False):
    task: str
    runtime: RuntimeState
    messages: Annotated[list[BaseMessage], add_messages]
    plan_summary: str
    todos: list[TodoItem]
    acceptance_criteria: list[str]
    verification_commands: list[str]
    verification_results: list[VerificationResult]
    verification_checks: list[dict]
    passed: bool
    attempts: int
    max_attempts: int
    last_error: str
    last_actor_summary: str
    final_answer: str
    actor_tasks: list[ActorTask]
    actor_results: Annotated[list[ActorResult], operator.add]
    actor_handoffs: Annotated[list[ActorHandoff], operator.add]
    actor_events: Annotated[list[dict], operator.add]
    actor_batch_id: str
    max_parallel_agents: int
    max_parallel_searches: int
    actor_summary: str
    actor_conflicts: list[str]
    plan_revision: int
    actor_plan_revision: int
    failed_todo_ids: list[str]
    actor_task_input: ActorTask
    actor_dependency_results: list[ActorResult]
