import json
import os
import re
import subprocess
import sys
import time
import uuid
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from langchain_core.messages import HumanMessage, SystemMessage, ToolMessage
from langchain_core.tools import StructuredTool

from ForgeAgent.providers.openai_provider import create_model
from ForgeAgent.core.paths import resolve_workspace_path
from ForgeAgent.prompts.stage2 import PLANNER_PROMPT
from ForgeAgent.prompts.stage3_parallel import (
    ACTOR_SUPERVISOR_PROMPT, CODE_ACTOR_PROMPT, REVIEW_ACTOR_PROMPT,
    SEARCH_ACTOR_PROMPT, TEST_ACTOR_PROMPT, VERIFIER_PROMPT,
)
from ForgeAgent.tools.file_tools import FileEditTool, FileReadTool, FileWriteTool
from ForgeAgent.tools.grep_tool import GrepTool
from ForgeAgent.tools.bash_tool import _bash
from ForgeAgent.tools.registry import build_tools
from .state import ActorResult, ActorTask, ForgeGraphState, TodoItem, VerificationResult

MAX_TEXT = 4000


def _content_text(content: Any) -> str:
    if isinstance(content, str):
        return content
    if isinstance(content, list):
        return "".join(item if isinstance(item, str) else str(item.get("text", item) if isinstance(item, dict) else item) for item in content)
    return str(content or "")


def _json_from_content(content: Any) -> dict:
    text = _content_text(content).strip()
    if text.startswith("```"):
        text = text.strip("`").removeprefix("json").strip()
    try:
        return json.loads(text)
    except json.JSONDecodeError:
        start, end = text.find("{"), text.rfind("}")
        if start >= 0 and end > start:
            try:
                return json.loads(text[start:end + 1])
            except json.JSONDecodeError:
                pass
    return {}


def _now() -> str:
    return datetime.now(timezone.utc).isoformat()


def _short(value: Any) -> str:
    text = _content_text(value)
    return text if len(text) <= MAX_TEXT else text[:MAX_TEXT] + "..."


def _todo_write(state: ForgeGraphState, plan_summary: str, todos: list[TodoItem], acceptance_criteria: list[str], verification_commands: list[str]) -> dict:
    return {"plan_summary": plan_summary, "todos": todos, "acceptance_criteria": acceptance_criteria, "verification_commands": verification_commands}


def _todo_update(state: ForgeGraphState, todo_id: str, status: str, note: str = "") -> dict:
    todos = [dict(item) for item in state.get("todos", [])]
    for item in todos:
        if item["id"] == todo_id:
            item["status"], item["note"] = status, note
            return {"updated": item}
    return {"error": f"Unknown todo id: {todo_id}"}


def _plan_tool(name: str, state: ForgeGraphState) -> StructuredTool:
    if name == "TodoWriteTool":
        def write_plan(plan_summary: str, todos: list[TodoItem], acceptance_criteria: list[str], verification_commands: list[str]) -> dict:
            return _todo_write(state, plan_summary, todos, acceptance_criteria, verification_commands)
        return StructuredTool.from_function(write_plan, name=name, description="Write the complete implementation plan.")

    def update_todo(todo_id: str, status: str, note: str = "") -> dict:
        return _todo_update(state, todo_id, status, note)
    return StructuredTool.from_function(update_todo, name=name, description="Update one plan todo status.")


class TodoWriteTool:
    @staticmethod
    def build(state: ForgeGraphState) -> StructuredTool:
        return _plan_tool("TodoWriteTool", state)


class TodoUpdateTool:
    @staticmethod
    def build(state: ForgeGraphState) -> StructuredTool:
        return _plan_tool("TodoUpdateTool", state)


def _ps_quote(value: str) -> str:
    return "'" + value.replace("'", "''") + "'"


def _powershell_command(script: str) -> str:
    import base64
    encoded = base64.b64encode(script.encode("utf-16le")).decode("ascii")
    return f"powershell -NoProfile -EncodedCommand {encoded}"


def _normalize_verification_command(command: str) -> str:
    """Make workspace-relative paths and common Unix checks usable on Windows."""
    if os.name != "nt":
        return re.sub(r"(?<![\w.])workspace[\\/]", "", command)
    normalized = re.sub(r"(?<![\w.])workspace[\\/]", "", command).strip()
    if normalized == "ls" or normalized.startswith("ls "):
        return _powershell_command("$ErrorActionPreference='Stop'; Get-ChildItem -Force -LiteralPath . | Out-Null")
    match = re.match(r"test\s+-s\s+([^&;]+)(?:\s*&&\s*echo\s+(.+))?", normalized)
    if match:
        path, marker = match.group(1).strip().strip("'\""), match.group(2) or "FILE_OK"
        quoted = _ps_quote(path)
        return _powershell_command(f"if ((Test-Path -LiteralPath {quoted}) -and ((Get-Item -LiteralPath {quoted}).Length -gt 0)) {{ Write-Output {_ps_quote(marker.strip())} }} else {{ exit 1 }}")
    match = re.match(r"grep\s+-c\s+(['\"])(.*?)\1\s+(.+)$", normalized)
    if match:
        pattern, path = match.group(2), match.group(3).strip().strip("'\"")
        return _powershell_command(f"if (Select-String -SimpleMatch -Quiet -LiteralPath {_ps_quote(path)} -Pattern {_ps_quote(pattern)}) {{ exit 0 }} else {{ exit 1 }}")
    match = re.match(r"grep\s+-o\s+(['\"])(.*?)\1\s+([^|]+)", normalized)
    if match:
        pattern, path = match.group(2).replace(r"\?", "?"), match.group(3).strip().strip("'\"")
        script = f"$text=Get-Content -Raw -LiteralPath {_ps_quote(path)}; $count=[regex]::Matches($text,{_ps_quote(pattern)}).Count; Write-Output $count; if ($count -eq 0) {{ exit 1 }}"
        return _powershell_command(script)
    match = re.match(r"(?:python3|python)\s+-c\s+(.+)$", normalized, re.DOTALL)
    if match:
        code = match.group(1).strip()
        if len(code) >= 2 and code[0] == code[-1] and code[0] in "'\"":
            code = code[1:-1]
        return _powershell_command(f"& {_ps_quote(sys.executable)} -c {_ps_quote(code)}; exit $LASTEXITCODE")
    return normalized


def planner_node(state: ForgeGraphState) -> dict:
    prompt = PLANNER_PROMPT + f"\nTask:\n{state['task']}"
    if state.get("todos") and state.get("last_error"):
        prompt += f"\nPrevious verification failure:\n{state['last_error']}\nFailed todo ids: {state.get('failed_todo_ids', [])}\nPreserve completed todo ids and revise only failed or unfinished work."
    prompt += f"\nExecution environment: os.name={os.name}, platform={sys.platform}, workspace root is {state.get('runtime').workspace if state.get('runtime') else 'provided runtime'}. All file and verification paths must be relative to the workspace root. On Windows, emit PowerShell commands or Python commands using `python`, never Unix-only commands."
    model = create_model().bind_tools([TodoWriteTool.build(state)])
    response = model.invoke([SystemMessage(content=prompt), HumanMessage(content=json.dumps({"todos": state.get("todos", [])}, ensure_ascii=False))])
    calls = getattr(response, "tool_calls", []) or []
    plan = calls[0].get("args", {}) if calls else _json_from_content(response.content)
    old_todos = {item.get("id"): dict(item) for item in state.get("todos", [])}
    failed_ids = set(state.get("failed_todo_ids", []))
    revised_todos = []
    for item in plan.get("todos", state.get("todos", [])):
        item = dict(item)
        old = old_todos.get(item.get("id"), {})
        if old.get("status") == "completed" and item.get("id") not in failed_ids:
            item["status"], item["note"] = "completed", old.get("note", item.get("note", ""))
        elif item.get("status") == "completed" or item.get("id") in failed_ids:
            item["status"] = "pending"
        else:
            item.setdefault("status", "pending")
        revised_todos.append(item)
    revised_ids = {item.get("id") for item in revised_todos}
    for todo_id, old in old_todos.items():
        if todo_id not in revised_ids:
            if todo_id in failed_ids:
                old["status"] = "pending"
            revised_todos.append(old)
    commands = plan.get("verification_commands", state.get("verification_commands", []))
    commands = [_normalize_verification_command(item) for item in commands]
    return {"plan_summary": plan.get("plan_summary", state.get("plan_summary", "")), "todos": revised_todos, "acceptance_criteria": plan.get("acceptance_criteria", state.get("acceptance_criteria", [])), "verification_commands": commands, "plan_revision": state.get("plan_revision", 0) + 1}


def _latest_results(state: ForgeGraphState) -> dict[str, ActorResult]:
    latest: dict[str, ActorResult] = {}
    for result in state.get("actor_results", []):
        latest[result["task_id"]] = dict(result)
    return latest


def validate_actor_tasks(tasks: list[ActorTask]) -> None:
    ids = [task.get("id", "") for task in tasks]
    if any(not item for item in ids) or len(ids) != len(set(ids)):
        raise ValueError("Actor task ids must be unique and non-empty")
    known = set(ids)
    graph = {item: set() for item in ids}
    for task in tasks:
        if not task.get("instruction") or not task.get("output_contract"):
            raise ValueError(f"Actor task {task['id']} needs instruction and output_contract")
        if task.get("actor_kind") not in {"search", "code", "test", "review"}:
            raise ValueError(f"Actor task {task['id']} has invalid actor_kind")
        if task.get("actor_kind") == "code" and task.get("output_contract", {}).get("requires_write", True) and not task.get("write_set"):
            raise ValueError(f"Code task {task['id']} requires an explicit write_set")
        for dependency in task.get("depends_on", []):
            if dependency not in known:
                raise ValueError(f"Actor task {task['id']} has unknown dependency {dependency}")
            graph[task["id"]].add(dependency)
        for path in task.get("write_set", []):
            if not path or Path(path).is_absolute() or ".." in Path(path).parts or str(Path(path)) in {".", ""}:
                raise ValueError(f"Illegal write_set path in {task['id']}: {path}")
            if task.get("actor_kind") == "test" and not _is_test_path(path):
                raise ValueError(f"Test task {task['id']} write_set must target a test/spec path: {path}")
    visiting, visited = set(), set()
    def visit(node: str) -> None:
        if node in visiting:
            raise ValueError("Actor task dependency graph contains a cycle")
        if node in visited:
            return
        visiting.add(node)
        for dependency in graph[node]:
            visit(dependency)
        visiting.remove(node)
        visited.add(node)
    for node in graph:
        visit(node)


def _tasks_from_plan(state: ForgeGraphState) -> list[ActorTask]:
    tasks: list[ActorTask] = []
    for index, todo in enumerate(state.get("todos", []), 1):
        content = todo.get("content", "")
        lower = content.lower()
        kind = "test" if any(word in lower for word in ("test", "校验", "验证", "检查", "版本", "目录", "运行命令", "静态检查")) else "code"
        if "review" in lower:
            kind = "review"
        paths = re.findall(r"[\w./-]+\.(?:html?|css|js|ts|py|md|json)", content)
        tasks.append({"id": f"actor-{todo.get('id', index)}", "todo_ids": [todo.get("id", str(index))], "title": content, "actor_kind": kind, "instruction": content, "depends_on": [], "status": "succeeded" if todo.get("status") == "completed" else "pending", "write_set": paths if kind == "code" else [], "output_contract": {"summary": "string", "changed_files": "list[string]", "requires_write": kind == "code"}, "attempt": 0, "max_retries": 1, "timeout_seconds": 180, "error": ""})
    return tasks


def _normalize_actor_task(task: ActorTask) -> ActorTask:
    """Repair common model omissions without weakening write safety."""
    normalized = dict(task)
    instruction = str(normalized.get("instruction", ""))
    title = str(normalized.get("title", ""))
    text = f"{title} {instruction}".lower()
    contract = dict(normalized.get("output_contract") or {})
    write_set = list(normalized.get("write_set") or [])
    read_only_markers = ("确认", "检查", "验证", "目录", "版本", "列出", "读取", "审查", "review", "inspect", "check", "list", "version")
    write_markers = ("创建", "编写", "修改", "编辑", "实现", "写入", "生成", "create", "write", "edit", "implement", "modify")
    if normalized.get("actor_kind") == "code" and not write_set and any(marker in text for marker in write_markers):
        inferred_paths = re.findall(r"(?:[\w.-]+[\\/])*[\w.-]+\.(?:html?|css|js|ts|py|md|json)", instruction + " " + title, flags=re.IGNORECASE)
        if inferred_paths:
            write_set = sorted(set(path.replace("\\", "/").removeprefix("workspace/") for path in inferred_paths if not Path(path).is_absolute() and ".." not in Path(path).parts))
    if normalized.get("actor_kind") == "code" and not write_set and any(marker in text for marker in read_only_markers) and not any(marker in text for marker in write_markers):
        normalized["actor_kind"] = "test" if any(marker in text for marker in ("检查", "验证", "版本", "check", "test", "命令")) else "review"
        contract["requires_write"] = False
    contract.setdefault("requires_write", normalized.get("actor_kind") == "code")
    normalized["output_contract"] = contract
    normalized["write_set"] = write_set
    normalized.setdefault("depends_on", [])
    normalized.setdefault("attempt", 0)
    normalized.setdefault("max_retries", 1)
    normalized.setdefault("timeout_seconds", 180)
    normalized.setdefault("status", "pending")
    return normalized


def _supervisor_tasks(state: ForgeGraphState) -> list[ActorTask]:
    """Ask the supervisor to turn the plan into a small dependency-aware DAG."""
    def write_tasks(tasks: list[ActorTask]) -> dict:
        return {"actor_tasks": tasks}
    tool = StructuredTool.from_function(write_tasks, name="ActorTaskWriteTool", description="Create the actor task DAG for the current plan.")
    unfinished = [todo for todo in state.get("todos", []) if todo.get("status") != "completed"]
    assigned: set[str] = set()
    try:
        model = create_model().bind_tools([tool])
        prompt = ACTOR_SUPERVISOR_PROMPT + "\nCreate tasks only for unfinished todos. Every task must include todo_ids, complete write_set for any writes, relative paths without a workspace/ prefix, and an output_contract with required evidence.\nPlanner plan:\n" + json.dumps({"task": state.get("task", ""), "plan_summary": state.get("plan_summary", ""), "todos": unfinished, "failed_todo_ids": state.get("failed_todo_ids", [])}, ensure_ascii=False)
        response = model.invoke([SystemMessage(content=prompt), HumanMessage(content="Return only the actor task DAG.")])
        calls = getattr(response, "tool_calls", []) or []
        candidate = calls[0].get("args", {}).get("tasks", []) if calls else _json_from_content(response.content).get("actor_tasks", [])
    except Exception:
        return _tasks_from_plan(state)
    if not candidate:
        return _tasks_from_plan(state)
    candidate = [_normalize_actor_task(task) for task in candidate]
    todo_items = state.get("todos", [])
    for task in candidate:
        if not task.get("todo_ids"):
            text = (task.get("title", "") + " " + task.get("instruction", "")).lower()
            matched = [todo["id"] for todo in todo_items if todo.get("status") != "completed" and todo.get("content", "").lower() in text]
            if not matched:
                task_id = str(task.get("id", ""))
                remaining = [todo["id"] for todo in unfinished if todo["id"] not in assigned]
                by_id = next((todo["id"] for todo in unfinished if task_id.endswith(str(todo["id"]))), None)
                if by_id:
                    remaining = [by_id]
                if remaining:
                    matched = [remaining[0]]
            task["todo_ids"] = matched
        assigned.update(task.get("todo_ids", []))
    all_todo_ids = {todo["id"] for todo in todo_items}
    unfinished_ids = {todo["id"] for todo in unfinished}
    for task in candidate:
        if not set(task.get("todo_ids", [])).issubset(all_todo_ids):
            raise ValueError(f"Actor task {task['id']} references an unknown todo id")
    candidate = [task for task in candidate if any(todo_id in unfinished_ids for todo_id in task.get("todo_ids", []))]
    for task in candidate:
        task["todo_ids"] = [todo_id for todo_id in task.get("todo_ids", []) if todo_id in unfinished_ids]
        if not task.get("todo_ids"):
            raise ValueError(f"Actor task {task['id']} must map only to unfinished todo ids")
    validate_actor_tasks(candidate)
    return candidate


def _ready_tasks(tasks: list[ActorTask], results: dict[str, ActorResult], max_agents: int, max_searches: int) -> tuple[list[ActorTask], list[str]]:
    ready, conflicts, active_writes = [], [], set()
    searches = 0
    for task in tasks:
        if task.get("status") not in {"pending", "retry_wait", "ready"}:
            continue
        dependencies = task.get("depends_on", [])
        if any(results.get(dep, {}).get("ok") is not True for dep in dependencies):
            if any(results.get(dep, {}).get("ok") is False for dep in dependencies):
                task["status"] = "blocked"
            continue
        writes = {str(Path(path)).replace("\\", "/").rstrip("/").casefold() for path in task.get("write_set", [])}
        overlaps = any(left == right or left.startswith(right + "/") or right.startswith(left + "/") for left in active_writes for right in writes)
        if overlaps:
            conflicts.append(f"write_set conflict prevented concurrent task {task['id']}")
            continue
        if len(ready) >= max_agents or (task.get("actor_kind") == "search" and searches >= max_searches):
            continue
        task["status"] = "queued"
        ready.append(task)
        active_writes.update(writes)
        if task.get("actor_kind") == "search":
            searches += 1
    return ready, conflicts


def _search_tool() -> StructuredTool:
    def search(query: str) -> dict:
        if not os.getenv("WEB_SEARCH_API_KEY"):
            return {"ok": False, "error": "WEB_SEARCH_API_KEY is not configured; search result was not fabricated", "query": query}
        return {"ok": False, "error": "No WebSearchTool backend configured; set WEB_SEARCH_ENDPOINT", "query": query}
    return StructuredTool.from_function(search, name="WebSearchTool", description="Search external sources when configured.")


def _allowed_path(path: str, write_set: list[str]) -> bool:
    candidate = Path(path).as_posix().casefold().rstrip("/")
    return bool(write_set) and any(candidate == Path(item).as_posix().casefold().rstrip("/") or candidate.startswith(Path(item).as_posix().casefold().rstrip("/") + "/") for item in write_set)


def _is_test_path(path: str) -> bool:
    candidate = Path(path)
    parts = {part.lower() for part in candidate.parts}
    name = candidate.name.lower()
    return bool(parts.intersection({"test", "tests", "spec", "specs"})) or name.startswith("test_") or "_test." in name


def _scoped_bash_tool(runtime, actor_kind: str) -> StructuredTool:
    allowed = re.compile(r"^(?:(?:python3|python|py)\s+(?:--version|-V)\b|(?:python3|python|py)\s+-m\s+(?:pytest|unittest|compileall)\b|pytest\b|powershell\s+-NoProfile\s+-Command\s+.+)$", re.IGNORECASE | re.DOTALL)
    readonly_powershell = re.compile(r"\b(Get-ChildItem|Test-Path|Get-Content|Select-String|Get-Item|Write-Output)\b", re.IGNORECASE)
    forbidden_powershell = re.compile(r"\b(Set-Content|Add-Content|Out-File|Remove-Item|Move-Item|Copy-Item|New-Item|Start-Process|Invoke-WebRequest|Invoke-RestMethod|curl|wget)\b", re.IGNORECASE)
    def run(command: str, timeout_seconds: int = 30) -> dict:
        normalized = command.strip()
        absolute_path = re.search(r"(?:^|\s)(?:[A-Za-z]:[\\/]|\\\\|/)", normalized)
        powershell_readonly = normalized.lower().startswith("powershell ") and bool(readonly_powershell.search(normalized)) and not forbidden_powershell.search(normalized)
        shell_chain = any(token in normalized for token in (("..", ">", "<", "&") if powershell_readonly else ("..", "|", ">", "<", "&")))
        if not allowed.match(normalized) or (not powershell_readonly and ";" in normalized) or shell_chain or absolute_path:
            return {"returncode": 2, "stdout": "", "stderr": f"{actor_kind} BashTool only permits workspace-local pytest, unittest, or compileall commands without shell chaining/redirection"}
        return _bash(runtime, normalized, timeout_seconds)
    return StructuredTool.from_function(run, name="BashTool", description="Run a workspace-local test or compile check.")


def _scoped_test_file_tools(runtime, write_set: list[str]) -> list[StructuredTool]:
    raw_write = FileWriteTool.build(runtime)
    raw_edit = FileEditTool.build(runtime)
    def write_test_file(file_path: str, content: str) -> dict:
        if not _is_test_path(file_path) or not _allowed_path(file_path, write_set):
            return {"error": "test write_set violation: only explicitly declared test/spec paths may be changed"}
        return raw_write.invoke({"file_path": file_path, "content": content})
    def edit_test_file(file_path: str, old_text: str, new_text: str) -> dict:
        if not _is_test_path(file_path) or not _allowed_path(file_path, write_set):
            return {"error": "test write_set violation: only explicitly declared test/spec paths may be changed"}
        return raw_edit.invoke({"file_path": file_path, "old_text": old_text, "new_text": new_text})
    return [
        StructuredTool.from_function(write_test_file, name="TestFileWriteTool", description="Create a test file inside the declared test write_set."),
        StructuredTool.from_function(edit_test_file, name="TestFileEditTool", description="Edit a test file inside the declared test write_set."),
    ]


def _worker_sync(task: ActorTask, state: ForgeGraphState, dependency_results: list[ActorResult]) -> ActorResult:
    started = time.perf_counter()
    deadline = started + max(1, task.get("timeout_seconds", 180))
    result: ActorResult = {"task_id": task["id"], "actor_kind": task["actor_kind"], "ok": False, "summary": "", "changed_files": [], "sources": [], "verification": [], "error": "", "started_at": _now()}
    try:
        if task["actor_kind"] == "search" and not os.getenv("WEB_SEARCH_API_KEY"):
            result["error"] = "WEB_SEARCH_API_KEY is not configured"
        else:
            kind = task["actor_kind"]
            if kind == "search":
                result["error"] = "No WebSearchTool backend is configured; refusing to report unsourced search success"
                result["finished_at"], result["duration_ms"] = _now(), int((time.perf_counter() - started) * 1000)
                return result
            if kind == "code":
                tools = [tool for tool in build_tools(state["runtime"]) if tool.name != "BashTool"]
                tools += [_scoped_bash_tool(state["runtime"], "code"), TodoUpdateTool.build(state)]
                system = CODE_ACTOR_PROMPT
            elif kind == "test":
                tools = [FileReadTool.build(state["runtime"]), GrepTool.build(state["runtime"]), _scoped_bash_tool(state["runtime"], "test")]
                if task.get("write_set"):
                    tools += _scoped_test_file_tools(state["runtime"], task.get("write_set", []))
                system = TEST_ACTOR_PROMPT
            else:
                tools, system = [FileReadTool.build(state["runtime"]), GrepTool.build(state["runtime"])], REVIEW_ACTOR_PROMPT
            request_timeout = max(1, min(45, task.get("timeout_seconds", 180) / 6))
            model = create_model(timeout_seconds=request_timeout).bind_tools(tools)
            messages = [SystemMessage(content=system), HumanMessage(content=json.dumps({"task": task, "dependency_results": dependency_results, "workspace": str(state["runtime"].workspace)}, ensure_ascii=False))]
            tool_map, summary = {tool.name: tool for tool in tools}, ""
            tool_calls, successful_writes, successful_reads, successful_checks = 0, 0, 0, 0
            read_paths: set[str] = set()
            for _ in range(6):
                if time.perf_counter() >= deadline:
                    result["error"] = "worker deadline exceeded"
                    break
                response = model.invoke(messages)
                if time.perf_counter() >= deadline:
                    result["error"] = "worker deadline exceeded while waiting for model"
                    break
                messages.append(response)
                summary = _content_text(response.content)
                calls = getattr(response, "tool_calls", []) or []
                if not calls:
                    break
                for call in calls:
                    name, args = call["name"], call.get("args", {})
                    tool_calls += 1
                    file_path = args.get("file_path", "")
                    normalized_path = Path(file_path).as_posix().casefold()
                    edit_tool = name in {"FileEditTool", "TestFileEditTool"}
                    write_tool = name in {"FileWriteTool", "TestFileWriteTool"}
                    if edit_tool and normalized_path not in read_paths:
                        tool_result = {"error": "read the target file with FileReadTool before editing it"}
                    elif write_tool and normalized_path not in read_paths and resolve_workspace_path(state["runtime"].workspace, file_path).exists():
                        tool_result = {"error": "read the existing target file with FileReadTool before overwriting it"}
                    elif kind == "code" and write_tool | edit_tool and not _allowed_path(file_path, task.get("write_set", [])):
                        tool_result = {"error": "write_set violation"}
                    else:
                        try:
                            if name == "BashTool":
                                args = dict(args)
                                args["timeout_seconds"] = max(1, min(args.get("timeout_seconds", 30), int(deadline - time.perf_counter())))
                            tool_result = tool_map[name].invoke(args)
                        except Exception as exc:
                            tool_result = {"error": str(exc)}
                    if isinstance(tool_result, dict) and tool_result.get("file_path") and name in {"FileWriteTool", "FileEditTool", "TestFileWriteTool", "TestFileEditTool"}:
                        result.setdefault("changed_files", []).append(tool_result["file_path"])
                        successful_writes += 1
                    if isinstance(tool_result, dict) and not tool_result.get("error") and name in {"FileReadTool", "GrepTool"}:
                        successful_reads += 1
                        if name == "FileReadTool":
                            read_paths.add(normalized_path)
                    if name == "BashTool" and isinstance(tool_result, dict):
                        if tool_result.get("returncode") == 0:
                            successful_checks += 1
                        else:
                            result.setdefault("verification", []).append({"command": args.get("command", ""), "ok": False, "detail": tool_result.get("stderr", "")})
                    if isinstance(tool_result, dict) and tool_result.get("error"):
                        result.setdefault("verification", []).append({"tool": name, "ok": False, "detail": _short(tool_result["error"])})
                    messages.append(ToolMessage(content=json.dumps(tool_result, ensure_ascii=False), tool_call_id=call.get("id", name)))
            result["summary"] = _short(summary)
            parsed = _json_from_content(summary)
            if isinstance(parsed.get("sources"), list):
                result["sources"] = [source for source in parsed["sources"] if isinstance(source, dict) and str(source.get("url", "")).startswith(("http://", "https://"))]
            if not tool_calls:
                result["error"] = "worker returned text without using an assigned tool; work is unverified"
                result["finished_at"], result["duration_ms"] = _now(), int((time.perf_counter() - started) * 1000)
                return result
            elif kind == "code":
                requires_write = task.get("output_contract", {}).get("requires_write", True)
                result["ok"] = successful_writes > 0 if requires_write else successful_reads + successful_checks > 0
                if not result["ok"]:
                    result["error"] = "code task did not produce a successful declared file write" if requires_write else "code task produced no verifiable tool result"
            elif kind == "test":
                result["ok"] = successful_checks > 0 or successful_writes > 0
                if not result["ok"]:
                    result["error"] = "test task neither wrote an allowed test artifact nor completed a successful test/check command"
            elif kind == "review":
                result["ok"] = successful_reads > 0 and bool(summary.strip())
                if not result["ok"]:
                    result["error"] = "review task did not inspect workspace files"
            elif kind == "search":
                result["ok"] = bool(result.get("sources"))
                if not result["ok"]:
                    result["error"] = "search result contained no validated source URLs"
            if result.get("verification"):
                result["ok"] = False
                if not result.get("error"):
                    result["error"] = "one or more actor tool checks failed"
            if "deadline exceeded" in result.get("error", ""):
                result["ok"] = False
    except Exception as exc:
        result["error"] = _short(exc)
    result["finished_at"], result["duration_ms"] = _now(), int((time.perf_counter() - started) * 1000)
    return result


def actor_dispatch_node(state: ForgeGraphState) -> dict:
    plan_revision = state.get("plan_revision", 0)
    same_plan = state.get("actor_plan_revision", -1) == plan_revision
    tasks = [dict(item) for item in state.get("actor_tasks", [])] if same_plan else _supervisor_tasks(state)
    tasks = [_normalize_actor_task(task) for task in tasks]
    if not same_plan and plan_revision > 1:
        old_to_new = {item["id"]: f"{item['id']}-r{plan_revision}" for item in tasks}
        for task in tasks:
            task["id"] = old_to_new[task["id"]]
            task["depends_on"] = [old_to_new.get(dep, dep) for dep in task.get("depends_on", [])]
            task["attempt"] = 0
            task["status"] = "pending"
    validate_actor_tasks(tasks)
    ready, conflicts = _ready_tasks(tasks, _latest_results(state), max(1, state.get("max_parallel_agents", 3)), max(1, state.get("max_parallel_searches", 3)))
    batch_id = f"batch-{uuid.uuid4().hex[:8]}"
    events = [{"type": "actor_batch_started", "batch_id": batch_id, "task_ids": [item["id"] for item in ready], "timestamp": _now()}]
    handoffs = []
    for task in ready:
        task["attempt"] = task.get("attempt", 0) + 1
        task["status"] = "running"
        handoffs.append({"from_agent": "ActorSupervisor", "to_agent": f"{task['actor_kind']}-worker", "task_id": task["id"], "instruction": task["instruction"], "status": "queued", "timestamp": _now()})
        events.append({"type": "actor_started", "batch_id": batch_id, "task_id": task["id"], "actor_kind": task["actor_kind"], "attempt": task["attempt"], "timestamp": _now()})
        events.append({"type": "tool_call", "batch_id": batch_id, "task_id": task["id"], "name": f"{task['actor_kind']}_worker", "timestamp": _now()})
    events.extend({"type": "actor_conflict", "batch_id": batch_id, "detail": detail, "timestamp": _now()} for detail in conflicts)
    if not ready:
        for task in tasks:
            if task.get("status") in {"pending", "retry_wait", "ready"}:
                task["status"] = "blocked"
    return {"actor_tasks": tasks, "actor_handoffs": handoffs, "actor_events": events, "actor_batch_id": batch_id, "actor_conflicts": conflicts, "actor_plan_revision": plan_revision}


def actor_dispatch_route(state: ForgeGraphState):
    """Fan out the current ready batch as tracked LangGraph Send tasks."""
    from langgraph.types import Send

    tasks = [task for task in state.get("actor_tasks", []) if task.get("status") == "running"]
    if not tasks:
        return "actor_aggregate"
    latest = _latest_results(state)
    dependencies = {task["id"]: [latest[item] for item in task.get("depends_on", []) if item in latest] for task in tasks}
    return [
        Send("actor_worker", {
            "actor_task_input": task,
            "runtime": state["runtime"],
            "actor_dependency_results": dependencies[task["id"]],
            "actor_batch_id": state.get("actor_batch_id", ""),
        })
        for task in tasks
    ]


def actor_worker(state: ForgeGraphState) -> dict:
    """Execute one specialist actor branch and append its isolated result."""
    task = state["actor_task_input"]
    started = time.perf_counter()
    if task.get("attempt", 0) > 1:
        time.sleep(min(2 ** (task["attempt"] - 2), 4))
    result = _worker_sync(task, state, state.get("actor_dependency_results", []))
    event = {"type": "actor_completed", "batch_id": state.get("actor_batch_id", ""), "task_id": task["id"], "ok": result.get("ok", False), "duration_ms": result.get("duration_ms", int((time.perf_counter() - started) * 1000)), "error": result.get("error", ""), "timestamp": _now()}
    return {"actor_results": [result], "actor_events": [event]}


def actor_aggregate_node(state: ForgeGraphState) -> dict:
    tasks, latest = [dict(item) for item in state.get("actor_tasks", [])], _latest_results(state)
    conflicts = list(state.get("actor_conflicts", []))
    events = []
    for task in tasks:
        result = latest.get(task["id"])
        if not result:
            continue
        illegal = [path for path in result.get("changed_files", []) if not _allowed_path(path, task.get("write_set", []))]
        if illegal:
            conflicts.append(f"task {task['id']} reported files outside write_set: {illegal}")
            result["ok"] = False
            result["error"] = "changed_files exceeded write_set"
        if result.get("ok"):
            task["status"], task["error"] = "succeeded", ""
        elif any(marker in result.get("error", "").lower() for marker in ("not configured", "no websearchtool backend")):
            task["status"], task["error"] = "blocked", result.get("error", "worker unavailable")
        elif task.get("attempt", 0) <= task.get("max_retries", 1):
            task["status"], task["error"] = "retry_wait", result.get("error", "worker failed")
            events.append({"type": "actor_retry", "task_id": task["id"], "attempt": task.get("attempt", 0), "error": task["error"], "timestamp": _now()})
        else:
            task["status"], task["error"] = "blocked", result.get("error", "worker failed")
    summary = "; ".join(f"{task['id']}={task.get('status')}" for task in tasks)
    todos = [dict(item) for item in state.get("todos", [])]
    for todo in todos:
        linked = [task for task in tasks if todo.get("id") in task.get("todo_ids", [])]
        if linked and all(task.get("status") == "succeeded" for task in linked):
            todo["status"], todo["note"] = "completed", "Actor tasks completed; awaiting independent verification"
        elif any(task.get("status") == "blocked" for task in linked):
            todo["status"], todo["note"] = "pending", "Actor work blocked; planner must revise this todo"
        elif any(task.get("status") in {"running", "queued", "retry_wait", "pending"} for task in linked):
            todo["status"] = "in_progress"
    event = {"type": "actor_aggregate", "batch_id": state.get("actor_batch_id", ""), "summary": summary, "conflicts": conflicts, "timestamp": _now()}
    return {"actor_tasks": tasks, "todos": todos, "actor_summary": summary, "actor_conflicts": conflicts, "actor_events": [*events, event]}


def actor_route(state: ForgeGraphState) -> str:
    return "verifier" if not state.get("actor_tasks") or all(task.get("status") in {"succeeded", "blocked", "cancelled"} for task in state.get("actor_tasks", [])) else "dispatch"


def actor_node(state: ForgeGraphState) -> dict:
    """Compatibility wrapper for callers of the former single-actor node."""
    dispatched = actor_dispatch_node(state)
    worker_results, worker_events = [], []
    for task in dispatched.get("actor_tasks", []):
        if task.get("status") != "running":
            continue
        result_update = actor_worker({"actor_task_input": task, "runtime": state["runtime"], "actor_dependency_results": [], "actor_batch_id": dispatched["actor_batch_id"]})
        worker_results.extend(result_update.get("actor_results", []))
        worker_events.extend(result_update.get("actor_events", []))
    merged = {**state, **dispatched, "actor_results": [*state.get("actor_results", []), *worker_results]}
    aggregated = actor_aggregate_node(merged)
    return {**dispatched, "actor_results": worker_results, "actor_events": [*dispatched.get("actor_events", []), *worker_events, *aggregated.get("actor_events", [])], **aggregated}


def _run_verification(runtime, commands: list[str]) -> list[VerificationResult]:
    results = []
    for command in commands:
        try:
            completed = subprocess.run(command, cwd=runtime.workspace, shell=True, text=True, capture_output=True, timeout=120)
            results.append({"command": command, "ok": completed.returncode == 0, "exit_code": completed.returncode, "stdout": _short(completed.stdout), "stderr": _short(completed.stderr)})
        except subprocess.TimeoutExpired as exc:
            results.append({"command": command, "ok": False, "exit_code": None, "stdout": _short(exc.stdout or ""), "stderr": "Command timed out after 120s"})
    return results


def verifier_node(state: ForgeGraphState) -> dict:
    results = _run_verification(state["runtime"], state.get("verification_commands", []))
    tools = [FileReadTool.build(state["runtime"]), GrepTool.build(state["runtime"])]
    model = create_model().bind_tools(tools)
    context = {"task": state["task"], "plan": state.get("plan_summary", ""), "acceptance_criteria": state.get("acceptance_criteria", []), "verification_results": results, "actor_summary": state.get("actor_summary", ""), "actor_results": state.get("actor_results", [])}
    messages, verdict = [SystemMessage(content=VERIFIER_PROMPT), HumanMessage(content=json.dumps(context, ensure_ascii=False))], {}
    for _ in range(4):
        response = model.invoke(messages)
        messages.append(response)
        calls = getattr(response, "tool_calls", []) or []
        if not calls:
            verdict = _json_from_content(response.content)
            break
        for call in calls:
            tool = next((item for item in tools if item.name == call["name"]), None)
            try:
                tool_result = tool.invoke(call.get("args", {})) if tool else {"error": "unknown read-only tool"}
            except Exception as exc:
                tool_result = {"error": str(exc)}
            messages.append(ToolMessage(content=json.dumps(tool_result, ensure_ascii=False), tool_call_id=call.get("id", call["name"])))
    actors_ok = all(task.get("status") == "succeeded" for task in state.get("actor_tasks", []))
    passed = bool(verdict.get("passed", False)) and all(item["ok"] for item in results) and actors_ok
    reason = verdict.get("reason", "") or (next((item["stderr"] or item["stdout"] for item in results if not item["ok"]), "Acceptance criteria were not met") if not passed else "")
    failed_todo_ids = verdict.get("failed_todo_ids", []) if not passed else []
    if not passed and not failed_todo_ids:
        failed_todo_ids = list(dict.fromkeys(todo_id for task in state.get("actor_tasks", []) if task.get("status") != "succeeded" for todo_id in task.get("todo_ids", [])))
        failed_todo_ids.extend(todo["id"] for todo in state.get("todos", []) if todo.get("status") != "completed" and todo["id"] not in failed_todo_ids)
        if not failed_todo_ids and state.get("todos"):
            failed_todo_ids = [state["todos"][-1]["id"]]
    todos = [dict(todo) for todo in state.get("todos", [])]
    for todo in todos:
        if todo.get("id") in failed_todo_ids:
            todo["status"] = "pending"
            todo["note"] = reason[:500]
    return {"passed": passed, "attempts": state.get("attempts", 0) + 1, "verification_results": results, "verification_checks": verdict.get("checks", []), "failed_todo_ids": failed_todo_ids, "todos": todos, "last_error": "" if passed else reason}


def verifier_route(state: ForgeGraphState) -> str:
    return "final" if state.get("passed", False) or state.get("attempts", 0) >= state.get("max_attempts", 3) else "planner"


def final_node(state: ForgeGraphState) -> dict:
    status = "passed" if state.get("passed") else "failed"
    lines = [f"Task {status} after {state.get('attempts', 0)} verification attempt(s).", state.get("plan_summary", ""), f"Actor: {state.get('actor_summary', '')}"]
    for result in state.get("verification_results", []):
        lines.append(f"{'OK' if result['ok'] else 'FAIL'}: {result['command']}")
    if state.get("last_error"):
        lines.append(f"Reason: {state['last_error']}")
    return {"final_answer": "\n".join(line for line in lines if line)}
