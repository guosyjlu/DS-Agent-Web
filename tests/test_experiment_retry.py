import copy
import json
import tempfile
import unittest
from pathlib import Path

import server
import node_worker
from agent import run_agent


class ExperimentRetryTest(unittest.TestCase):
    def setUp(self):
        self.task = dict(files=[dict(name="test.csv", id="upload", size=4)], file_scope="first",
                         messages={"experiment": []}, runs=[])
        server.register_experiment(self.task, "initial", dict(
            file_scope="first", rounds=5, brief="original", model={"id": "model-a"}))
        self.run = self.task["runs"][0]
        self.run.update(status="Failed", resumable=False)

    def test_restart_uses_original_inputs_and_fresh_journal(self):
        self.run.update(count=7, rounds=[{"name": "v1"}], cursor=30, events=[{"job": "initial"}])
        old = copy.deepcopy(self.run)
        self.task.update(file_scope="other", files=[], final_brief="new brief")
        server.retry_experiment(self.task, dict(run="initial", model={"id": "model-b"}))
        active = self.task["active"]
        req = active["request"]
        self.assertEqual((req["brief"], req["rounds"], req["file_scope"]), ("original", 5, "first"))
        self.assertNotIn("run_id", req)
        self.assertNotIn("allow_uploads", req)
        self.assertEqual(req["model"]["id"], "model-b")
        new = self.task["runs"][-1]
        self.assertEqual(new["id"], active["id"])
        self.assertNotEqual(new["id"], "initial")
        self.assertEqual(new["rounds"], [])
        self.assertNotIn("cursor", new)
        self.assertNotIn("events", new)
        self.assertEqual(new["dialogue"][0]["text"], server.launch_message(5))
        server.complete(self.task, "experiment", dict(ok=True, reply="done"))
        self.assertEqual(self.task["runs"][0], old)
        self.assertEqual(new["status"], "Completed")

    def test_repeated_failure_reuses_original_snapshot(self):
        server.retry_experiment(self.task, dict(run="initial"))
        self.assertTrue(self.task["active"]["request"]["allow_uploads"])
        retry = self.task["active"]["id"]
        server.complete(self.task, "experiment", dict(ok=False, error="busy"))
        with self.assertRaises(ValueError):
            server.retry_experiment(self.task, dict(run="initial"))
        self.task["files"][0]["id"] = "replacement"
        server.retry_experiment(self.task, dict(run=retry))
        req = self.task["active"]["request"]
        self.assertNotIn("allow_uploads", req)
        self.assertEqual(req["retry_root"], "initial")
        self.assertEqual(req["model"], self.run["model"])

    def test_only_failed_runs_can_restart(self):
        for state in ("Completed", "Running", "Stopped"):
            self.run["status"] = state
            with self.assertRaises(ValueError):
                server.retry_experiment(self.task, dict(run="initial"))

    def test_resume_appended_rounds_twice(self):
        run = self.run
        run.update(resumable=True, rounds=[dict(name=f"v{i}",test={"score":0}) for i in range(1,7)])
        run["versions"] = run["rounds"]+[dict(name="v7",test={})]
        run["dialogue"].append(dict(role="user", job="extra", rounds=0, parent="v4",
                                    text="5 more with trees", plan=dict(first=6,last=10)))
        self.assertEqual(server.run_view(run)["recovery"]["pending"], [7,8,9,10])
        body = dict(run="initial",job="extra",model={"id":"new"})
        server.resume_experiment(self.task, body)
        job = self.task["active"]
        self.assertEqual(job["request"]["rounds"], 4)
        self.assertEqual(job["request"]["run_id"], "initial")
        self.assertEqual(run["origins"]["v7"], job["id"])
        self.assertEqual(len(self.task["runs"]), 1)
        with self.assertRaises(ValueError):
            server.resume_experiment(self.task, body)
        run["rounds"].append(dict(name="v7",test={"score":1}))
        server.complete(self.task, "experiment", dict(ok=False,error="API timeout"))
        with self.assertRaises(ValueError):
            server.resume_experiment(self.task, body)
        server.resume_experiment(self.task, dict(run="initial",job=job["id"]))
        req = self.task["active"]["request"]
        self.assertEqual(req["rounds"], 3)
        self.assertEqual(req["text"], "5 more with trees")
        self.assertEqual(req["parent"], "v4")
        self.assertEqual(req["model"]["id"], "new")
        self.assertEqual(req["recover"], dict(first=6,last=10))

    def test_all_scored_only_needs_report(self):
        self.run.update(resumable=True, rounds=[dict(name=f"v{i}",test={"a":1}) for i in range(1,6)])
        server.resume_experiment(self.task, dict(run="initial",job="initial"))
        req = self.task["active"]["request"]
        self.assertEqual(req["rounds"], 0)
        self.assertNotIn("recover", req)

    def test_recovery_archives_only_partial_work(self):
        with tempfile.TemporaryDirectory() as tmp:
            run = Path(tmp)
            for number in (6,7,8):
                path = run / f"v{number}"
                path.mkdir()
                (path/"metrics.json").write_text('{"test":{"x":0}}' if number!=7 else 'incomplete')
            (run/"v7/weights").write_text("checkpoint")
            pending = run_agent.prepare_recovery(run, run/"newjob", 6, 10)
            self.assertEqual(pending, ["v7","v9","v10"])
            self.assertFalse((run/"v7").exists())
            self.assertEqual((run/".interrupted/newjob/v7/weights").read_text(),"checkpoint")
            self.assertTrue((run/"v8/metrics.json").exists())

    def test_old_session_does_not_borrow_a_previous_turn(self):
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp)
            run=root/"runs/dataset/pi-demo"
            run.mkdir(parents=True)
            (root/"output.log").write_text(f"run={run}\n")
            (root/"request.json").touch()
            (root/"done.json").touch()
            record=dict(timestamp="2000-01-01T00:00:00Z",message=dict(role="user",content=[
                dict(text="Run exactly 5 NEW rounds, numbered v6 through v10 inclusive.\n")]))
            (run/"pi.jsonl").write_text(json.dumps(record))
            self.assertIsNone(node_worker.round_plan(root, root))
            (root/"round-plan.json").write_text('{"first":11,"last":15}')
            self.assertEqual(node_worker.round_plan(root, root), dict(first=11,last=15))


if __name__ == "__main__":
    unittest.main()
