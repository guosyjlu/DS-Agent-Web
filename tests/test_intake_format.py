import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import node_worker
from agent import run_agent


class IntakeFormatTest(unittest.TestCase):
    def test_after_experiment_summary_ignores_reserved_note_and_keeps_edits(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            data = root / "data/dataset"
            data.mkdir(parents=True)
            (data / "DATA_DESC.MD").write_text("legacy internal note")
            (data / "spec.md").write_text("Use five folds.")
            request = dict(files=["spec.md"], intake=dict(requirement_files=[
                "DATA_DESC.MD", "./data/dataset/data_desc.md", "spec.md"]),
                dialogue=[dict(role="user", text="Predict attrition."),
                          dict(role="user", text="Report average out-of-fold AUC.")])

            def editor(command, **kwargs):
                payload = json.loads(Path(command[-2][1:]).read_text())
                self.assertEqual(payload["intake"]["requirement_files"], ["spec.md"])
                self.assertEqual(set(payload["manuscripts"]), {"turn:1", "turn:2", "file:spec.md"})
                review = dict(sources={k:"include" for k in payload["manuscripts"]},
                              edits=[], additions=[])
                return node_worker.subprocess.CompletedProcess(command, 0, json.dumps(review))

            with patch.object(node_worker.subprocess, "run", side_effect=editor):
                result = node_worker.summarize(root, request)
            self.assertIn("Report average out-of-fold AUC.", result)
            self.assertIn("Use five folds.", result)
            self.assertNotIn("legacy internal note", result)

    def test_invalid_requirements_still_fail(self):
        with tempfile.TemporaryDirectory() as tmp:
            data = Path(tmp)
            (data / "private.md").write_text("not uploaded")
            for filename in ("missing.md", "../DATA_DESC.MD", "private.md", "train.csv"):
                with self.subTest(filename=filename), self.assertRaisesRegex(ValueError, "Invalid requirement file"):
                    node_worker.requirement_names({"requirement_files":[filename]}, data, ["train.csv"])

    def test_web_description_stays_in_run_and_cli_keeps_original(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            for file in ("agent/AGENT.MD", "task/dataset.MD", "data/dataset/train.csv"):
                (root/file).parent.mkdir(parents=True)
                (root/file).write_text("input")
            desc = root/"data/dataset/DATA_DESC.MD"
            for name in ("first", "second"):
                (root/name).mkdir()
                _, _, docs = run_agent.prepare_workspace(root,"dataset",root/name,web=True)
                self.assertIn("dataset.MD", docs[1].read_text())
                self.assertFalse(desc.exists())
            desc.write_text("CLI user description")
            (root/"cli").mkdir()
            _, _, docs = run_agent.prepare_workspace(root,"dataset",root/"cli")
            self.assertEqual(docs[1].read_text(), "CLI user description")

    def test_example_in_sent_prompt_passes_evaluation_check(self):
        with tempfile.TemporaryDirectory() as tmp:
            directory = Path(tmp)
            prompt = node_worker.intake_prompt(directory, {"text": "Predict target."}, "")
            example, _ = json.JSONDecoder().raw_decode(prompt[prompt.index('{"mode":"holdout_from_labeled"'):])
            (directory / "train.csv").write_text("id,target\n1,0\n2,1\n")
            (directory / "test.csv").write_text("id\n3\n")
            roles, issues = node_worker.evaluation_plan({"evaluation": example}, directory)
            self.assertEqual(issues, [])
            self.assertEqual(roles, ["internal holdout: train.csv", "prediction only: test.csv"])

    def test_wrong_entry_types_report_the_field(self):
        for key, item in (("prediction_only", {"file": "test.csv"}), ("ground_truth", "train.csv")):
            with self.subTest(field=key), self.assertRaisesRegex(ValueError, rf"evaluation\.{key}\[0\]"):
                node_worker.evaluation_plan({"evaluation": {key: [item]}}, Path("."))
