import base64
import json
import tempfile
import threading
import time
import unittest
from pathlib import Path
from unittest.mock import patch

from ForgeAgent.core.state import RuntimeState
from ForgeAgent.graph import nodes


class _Response:
    def __init__(self, content="", tool_calls=None):
        self.content = content
        self.tool_calls = tool_calls or []


class _NoToolModel:
    def bind_tools(self, tools):
        return self

    def invoke(self, messages):
        return _Response("I finished the work.")


class ActorRecoveryTests(unittest.TestCase):
    def test_replan_rebuilds_actor_tasks_with_new_revision_ids(self):
        state = {
            "task": "fix page", "runtime": RuntimeState(Path(tempfile.mkdtemp())),
            "plan_revision": 2, "actor_plan_revision": 1,
            "actor_tasks": [{"id": "old", "instruction": "old", "output_contract": {"summary": "str"}, "status": "succeeded", "depends_on": [], "write_set": []}],
            "actor_results": [{"task_id": "old", "ok": True}],
            "todos": [{"id": "5", "content": "fix the copy", "status": "pending", "note": ""}],
            "max_parallel_agents": 1, "max_parallel_searches": 1,
        }
        new_task = {"id": "t5", "todo_ids": ["5"], "title": "fix copy", "actor_kind": "review", "instruction": "inspect the copy", "depends_on": [], "status": "pending", "write_set": [], "output_contract": {"summary": "string", "requires_write": False}, "attempt": 0, "max_retries": 1, "timeout_seconds": 10}
        with patch.object(nodes, "_supervisor_tasks", return_value=[new_task]):
            update = nodes.actor_dispatch_node(state)
        self.assertEqual(update["actor_plan_revision"], 2)
        self.assertEqual(update["actor_tasks"][0]["id"], "t5-r2")
        self.assertEqual(update["actor_tasks"][0]["status"], "running")

    def test_text_only_worker_cannot_report_success(self):
        task = {"id": "code-1", "actor_kind": "code", "instruction": "edit foo.py", "write_set": ["foo.py"], "depends_on": [], "output_contract": {"requires_write": True}}
        state = {"runtime": RuntimeState(Path(tempfile.mkdtemp()))}
        with patch.object(nodes, "create_model", return_value=_NoToolModel()):
            result = nodes._worker_sync(task, state, [])
        self.assertFalse(result["ok"])
        self.assertIn("without using", result["error"])

    def test_code_worker_write_must_stay_inside_declared_write_set(self):
        workspace = Path(tempfile.mkdtemp())
        class WriteModel:
            def __init__(self, path):
                self.path = path
                self.calls = 0
            def bind_tools(self, tools):
                return self
            def invoke(self, messages):
                self.calls += 1
                if self.calls == 1:
                    return _Response(tool_calls=[{"name": "FileWriteTool", "args": {"file_path": self.path, "content": "value = 1\n"}, "id": "w"}])
                return _Response("write attempted")
        task = {"id": "code-1", "actor_kind": "code", "instruction": "create foo.py", "write_set": ["foo.py"], "depends_on": [], "output_contract": {"requires_write": True}, "timeout_seconds": 20}
        with patch.object(nodes, "create_model", return_value=WriteModel("other.py")):
            denied = nodes._worker_sync(task, {"runtime": RuntimeState(workspace)}, [])
        self.assertFalse(denied["ok"])
        self.assertFalse((workspace / "other.py").exists())
        with patch.object(nodes, "create_model", return_value=WriteModel("foo.py")):
            written = nodes._worker_sync(task, {"runtime": RuntimeState(workspace)}, [])
        self.assertTrue(written["ok"])
        self.assertEqual(written["changed_files"], ["foo.py"])

    def test_langgraph_fans_out_independent_actors_with_bounded_concurrency(self):
        from ForgeAgent.graph.workflow import build_workflow

        workspace = Path(tempfile.mkdtemp())
        (workspace / "facts.txt").write_text("facts", encoding="utf-8")
        counters = {"active": 0, "peak": 0}
        lock = threading.Lock()

        class FakeModel:
            def bind_tools(self, tools):
                self.tools = tools
                return self

            def invoke(self, messages):
                system = str(messages[0].content)
                if "actor supervisor" in system.lower():
                    tasks = [{"id": f"r-{todo_id}", "todo_ids": [todo_id], "title": f"review {todo_id}", "actor_kind": "review", "instruction": "Read facts.txt and review it", "depends_on": [], "status": "pending", "write_set": [], "output_contract": {"summary": "string", "requires_write": False}, "attempt": 0, "max_retries": 0, "timeout_seconds": 20} for todo_id in ["a", "b"]]
                    return _Response(tool_calls=[{"name": "ActorTaskWriteTool", "args": {"tasks": tasks}, "id": "s"}])
                if "you are forgeagent's planner" in system.lower():
                    return _Response(tool_calls=[{"name": "TodoWriteTool", "args": {"plan_summary": "two read tasks", "todos": [{"id": "a", "content": "review a", "status": "pending", "note": ""}, {"id": "b", "content": "review b", "status": "pending", "note": ""}], "acceptance_criteria": ["both read"], "verification_commands": []}, "id": "p"}])
                if "read-only reviewer" in system.lower():
                    if not any(isinstance(getattr(message, "type", None), str) and getattr(message, "type") == "tool" for message in messages):
                        with lock:
                            counters["active"] += 1
                            counters["peak"] = max(counters["peak"], counters["active"])
                        time.sleep(0.2)
                        with lock:
                            counters["active"] -= 1
                        return _Response(tool_calls=[{"name": "FileReadTool", "args": {"file_path": "facts.txt"}, "id": "read"}])
                    return _Response("Reviewed facts.txt")
                if "independent verifier" in system.lower():
                    return _Response('{"passed": true, "reason": "ok", "checks": [], "failed_todo_ids": []}')
                return _Response("ok")

        with patch.object(nodes, "create_model", side_effect=lambda **kwargs: FakeModel()):
            graph = build_workflow()
            output = graph.invoke({"task": "review facts", "runtime": RuntimeState(workspace), "attempts": 0, "max_attempts": 1, "max_parallel_agents": 2, "max_parallel_searches": 2, "messages": []}, config={"max_concurrency": 2})
        self.assertEqual(counters["peak"], 2)
        self.assertEqual(len(output["actor_results"]), 2)
        self.assertTrue(all(todo["status"] == "completed" for todo in output["todos"]))
        self.assertTrue(output["passed"])

    def test_aggregator_marks_only_successfully_mapped_todos_complete(self):
        state = {
            "todos": [{"id": "ok", "content": "done", "status": "pending", "note": ""}, {"id": "retry", "content": "fix", "status": "pending", "note": ""}],
            "actor_tasks": [
                {"id": "a", "todo_ids": ["ok"], "status": "running", "attempt": 1, "max_retries": 1},
                {"id": "b", "todo_ids": ["retry"], "status": "running", "attempt": 2, "max_retries": 1},
            ],
            "actor_results": [{"task_id": "a", "ok": True}, {"task_id": "b", "ok": False, "error": "write failed"}],
        }
        update = nodes.actor_aggregate_node(state)
        statuses = {todo["id"]: todo["status"] for todo in update["todos"]}
        self.assertEqual(statuses, {"ok": "completed", "retry": "pending"})

    def test_verifier_failure_replans_and_reruns_only_failed_todo(self):
        from ForgeAgent.graph.workflow import build_workflow

        workspace = Path(tempfile.mkdtemp())
        (workspace / "facts.txt").write_text("facts", encoding="utf-8")
        counts = {"planner": 0, "supervisor": 0, "verifier": 0}
        actor_ids = []

        class FakeModel:
            def bind_tools(self, tools):
                return self

            def invoke(self, messages):
                system = str(messages[0].content).lower()
                if "actor supervisor" in system:
                    counts["supervisor"] += 1
                    todo_ids = ["a", "b"] if counts["supervisor"] == 1 else ["b"]
                    tasks = [{"id": f"review-{todo_id}-v{counts['supervisor']}", "todo_ids": [todo_id], "title": f"review {todo_id}", "actor_kind": "review", "instruction": "Read facts.txt and review the assigned section", "depends_on": [], "status": "pending", "write_set": [], "output_contract": {"summary": "string", "requires_write": False}, "attempt": 0, "max_retries": 0, "timeout_seconds": 20} for todo_id in todo_ids]
                    return _Response(tool_calls=[{"name": "ActorTaskWriteTool", "args": {"tasks": tasks}, "id": "s"}])
                if "you are forgeagent's planner" in system:
                    counts["planner"] += 1
                    todos = [{"id": "a", "content": "review section A", "status": "pending", "note": ""}, {"id": "b", "content": "review section B", "status": "pending", "note": ""}]
                    return _Response(tool_calls=[{"name": "TodoWriteTool", "args": {"plan_summary": "review sections", "todos": todos, "acceptance_criteria": ["both checked"], "verification_commands": []}, "id": "p"}])
                if "read-only reviewer" in system:
                    human = json.loads(str(messages[1].content))
                    if not any(getattr(message, "type", None) == "tool" for message in messages):
                        actor_ids.append(human["task"]["id"])
                        return _Response(tool_calls=[{"name": "FileReadTool", "args": {"file_path": "facts.txt"}, "id": "read"}])
                    return _Response("Reviewed assigned section")
                if "independent verifier" in system:
                    counts["verifier"] += 1
                    if counts["verifier"] == 1:
                        return _Response('{"passed": false, "reason": "section B needs another review", "checks": [], "failed_todo_ids": ["b"]}')
                    return _Response('{"passed": true, "reason": "ok", "checks": [], "failed_todo_ids": []}')
                return _Response("ok")

        with patch.object(nodes, "create_model", side_effect=lambda **kwargs: FakeModel()):
            graph = build_workflow()
            output = graph.invoke({"task": "review two sections", "runtime": RuntimeState(workspace), "attempts": 0, "max_attempts": 3, "max_parallel_agents": 2, "max_parallel_searches": 2, "messages": []}, config={"max_concurrency": 2})
        self.assertEqual(counts["planner"], 2)
        self.assertEqual(counts["verifier"], 2)
        self.assertEqual(len(actor_ids), 3)
        self.assertEqual(sum("b" in task_id for task_id in actor_ids), 2)
        self.assertTrue(output["passed"])
        self.assertEqual({todo["id"]: todo["status"] for todo in output["todos"]}, {"a": "completed", "b": "completed"})

    def test_completed_todos_survive_plan_revision_but_failed_todo_reopens(self):
        plan = {
            "plan_summary": "revise", "todos": [
                {"id": "done", "content": "already done", "status": "pending", "note": ""},
                {"id": "failed", "content": "fix issue", "status": "pending", "note": ""},
            ], "acceptance_criteria": ["fixed"], "verification_commands": [],
        }
        class Planner:
            def bind_tools(self, tools):
                return self
            def invoke(self, messages):
                return _Response(tool_calls=[{"name": "TodoWriteTool", "args": plan, "id": "p"}])
        state = {"task": "fix", "todos": [{"id": "done", "content": "already done", "status": "completed", "note": "ok"}, {"id": "failed", "content": "fix issue", "status": "pending", "note": "old"}], "failed_todo_ids": ["failed"], "plan_revision": 1}
        with patch.object(nodes, "create_model", return_value=Planner()):
            update = nodes.planner_node(state)
        statuses = {todo["id"]: todo["status"] for todo in update["todos"]}
        self.assertEqual(statuses, {"done": "completed", "failed": "pending"})
        self.assertEqual(update["plan_revision"], 2)

    @unittest.skipUnless(__import__("os").name == "nt", "PowerShell translation is Windows-specific")
    def test_linux_verification_commands_are_normalized_for_windows_and_workspace(self):
        command = nodes._normalize_verification_command("test -s workspace/amiya.html && echo FILE_OK")
        self.assertIn("-EncodedCommand", command)
        encoded = command.split()[-1]
        script = base64.b64decode(encoded).decode("utf-16le")
        self.assertIn("amiya.html", script)
        self.assertNotIn("workspace/amiya.html", script)
        self.assertIn("Test-Path", script)

    def test_test_actor_write_access_is_limited_to_declared_test_files(self):
        workspace = Path(tempfile.mkdtemp())
        tools = {tool.name: tool for tool in nodes._scoped_test_file_tools(RuntimeState(workspace), ["tests/test_case.py"])}
        denied = tools["TestFileWriteTool"].invoke({"file_path": "src/app.py", "content": "bad"})
        self.assertIn("error", denied)
        written = tools["TestFileWriteTool"].invoke({"file_path": "tests/test_case.py", "content": "def test_ok(): pass\n"})
        self.assertIn("file_path", written)
        self.assertTrue((workspace / "tests" / "test_case.py").exists())

    def test_scoped_bash_rejects_shell_mutations_and_python_one_liners(self):
        tool = nodes._scoped_bash_tool(RuntimeState(Path(tempfile.mkdtemp())), "test")
        self.assertEqual(tool.invoke({"command": "python -c \"open('app.py','w').write('x')\""})["returncode"], 2)
        self.assertEqual(tool.invoke({"command": "pytest tests > output.txt"})["returncode"], 2)

    def test_scoped_bash_allows_read_only_environment_checks(self):
        tool = nodes._scoped_bash_tool(RuntimeState(Path(tempfile.mkdtemp())), "test")
        self.assertEqual(tool.invoke({"command": "python --version"})["returncode"], 0)
        self.assertEqual(tool.invoke({"command": "powershell -NoProfile -Command \"Get-ChildItem -Force | Select-Object Name\""})["returncode"], 0)

    def test_read_only_code_task_is_normalized_to_test_without_write_set(self):
        task = {"id": "t1-env-check", "actor_kind": "code", "instruction": "确认 workspace 目录内容与可用工具（python 版本）", "write_set": [], "output_contract": {"summary": "string"}}
        normalized = nodes._normalize_actor_task(task)
        self.assertEqual(normalized["actor_kind"], "test")
        self.assertFalse(normalized["output_contract"]["requires_write"])
        nodes.validate_actor_tasks([normalized])

    def test_code_task_can_infer_relative_write_set_from_filename(self):
        task = {"id": "html", "actor_kind": "code", "instruction": "编写单文件 HTML 到 workspace/amiya.html", "write_set": [], "output_contract": {"summary": "string"}}
        normalized = nodes._normalize_actor_task(task)
        self.assertEqual(normalized["actor_kind"], "code")
        self.assertEqual(normalized["write_set"], ["amiya.html"])
        nodes.validate_actor_tasks([normalized])


if __name__ == "__main__":
    unittest.main()
