import unittest

from ForgeAgent.graph.nodes import _ready_tasks, validate_actor_tasks


class ParallelActorTests(unittest.TestCase):
    def task(self, task_id, *, depends_on=None, write_set=None):
        return {
            "id": task_id,
            "title": task_id,
            "actor_kind": "code",
            "instruction": f"do {task_id}",
            "depends_on": depends_on or [],
            "status": "pending",
            "write_set": write_set or [],
            "output_contract": {"summary": "string", "requires_write": bool(write_set)},
            "attempt": 0,
            "max_retries": 1,
        }

    def test_independent_tasks_fill_one_batch(self):
        tasks = [self.task("a"), self.task("b")]
        validate_actor_tasks(tasks)
        ready, conflicts = _ready_tasks(tasks, {}, 2, 3)
        self.assertEqual({item["id"] for item in ready}, {"a", "b"})
        self.assertEqual(conflicts, [])

    def test_parallel_agent_limit_is_respected_by_batch_selection(self):
        tasks = [self.task("a"), self.task("b"), self.task("c")]
        ready, _ = _ready_tasks(tasks, {}, 1, 3)
        self.assertEqual([item["id"] for item in ready], ["a"])

    def test_dependency_waits_for_success(self):
        tasks = [self.task("search"), self.task("code", depends_on=["search"])]
        ready, _ = _ready_tasks(tasks, {}, 2, 3)
        self.assertEqual([item["id"] for item in ready], ["search"])
        tasks[0]["status"] = "succeeded"
        ready, _ = _ready_tasks(tasks, {"search": {"task_id": "search", "ok": True}}, 2, 3)
        self.assertEqual([item["id"] for item in ready], ["code"])

    def test_overlapping_write_sets_are_serialized(self):
        tasks = [self.task("a", write_set=["src/a.py"]), self.task("b", write_set=["src/a.py"])]
        ready, conflicts = _ready_tasks(tasks, {}, 2, 3)
        self.assertEqual([item["id"] for item in ready], ["a"])
        self.assertTrue(conflicts)

    def test_parent_and_child_write_paths_conflict_case_insensitively(self):
        tasks = [self.task("a", write_set=["src/".rstrip("/")]), self.task("b", write_set=["SRC/a.py"])]
        ready, conflicts = _ready_tasks(tasks, {}, 2, 3)
        self.assertEqual([item["id"] for item in ready], ["a"])
        self.assertTrue(conflicts)

    def test_code_write_requires_a_declared_write_set(self):
        code_task = self.task("code")
        code_task["output_contract"]["requires_write"] = True
        with self.assertRaises(ValueError):
            validate_actor_tasks([code_task])

    def test_dag_validation_rejects_cycle(self):
        tasks = [self.task("a", depends_on=["b"]), self.task("b", depends_on=["a"])]
        with self.assertRaises(ValueError):
            validate_actor_tasks(tasks)


if __name__ == "__main__":
    unittest.main()
