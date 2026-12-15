import json
import os
import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from agent import run_agent as runner


class ModelRetryTests(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.job = Path(tmp.name)

    def test_policy_is_scoped_to_pi_process(self):
        settings = self.job / "settings.json"
        original = dict(defaultProvider="demo", retry=dict(provider=dict(timeoutMs=80000)))
        settings.write_text(json.dumps(original))
        with patch.dict(os.environ, PI_CODING_AGENT_DIR=str(self.job)), \
             patch.object(runner.shutil, "which", return_value="/usr/bin/bwrap"), \
             tempfile.TemporaryFile() as fd:
            cmd = runner.pi_command(["pi"], None, fd)
            self.assertIn("--ro-bind-data", cmd)
            config = json.load(fd)
        self.assertEqual(json.loads(settings.read_text()), original)
        retry = config["retry"]
        self.assertEqual(retry["baseDelayMs"], 10000)
        self.assertEqual(retry["maxAgentDelayMs"], 10000)
        self.assertGreater(retry["maxRetries"] * 10, 300)
        self.assertEqual(retry["provider"], dict(timeoutMs=80000, maxRetries=0))

    def test_deadline_only_resets_after_recovery(self):
        window = runner.RetryWindow(self.job)
        with patch.object(runner.time, "monotonic", return_value=40) as clock:
            window.start({"attempt": 1})
            clock.return_value = 335
            window.start({"attempt": 15})
            self.assertEqual(window.remaining(), 5)
            window.reset()
            self.assertIsNone(window.remaining())
            self.assertFalse(window.path.exists())
            window.start({"attempt": 1})
            self.assertEqual(window.remaining(), 300)

    def simulated_pi(self, events, sleep=0):
        output = "".join(json.dumps(event) + "\n" for event in events)
        script = f"import time; print({output!r}, flush=True); time.sleep({sleep})"
        with patch.object(runner, "pi_command", side_effect=lambda cmd, *_: cmd):
            return runner.run_pi([sys.executable, "-c", script], self.job, self.job)

    def test_tool_time_and_earlier_errors_do_not_affect_reply(self):
        events = [
            dict(type="message_end", message=dict(role="assistant", stopReason="error")),
            dict(type="auto_retry_start", attempt=1),
            dict(type="auto_retry_end", success=True),
            dict(type="message_end", message=dict(role="toolResult", content="private")),
            dict(type="message_end", message=dict(role="assistant", stopReason="stop",
                                                 content=[dict(type="text", text="Recovered")])),
        ]
        with patch.object(runner, "RETRY_WINDOW", .08):
            self.assertEqual(self.simulated_pi(events, sleep=.15), "Recovered")
        self.assertFalse((self.job / "model-retry.json").exists())

    def test_silent_retry_is_interrupted_at_deadline(self):
        with patch.object(runner, "RETRY_WINDOW", .05), self.assertRaisesRegex(SystemExit, "5 minutes"):
            self.simulated_pi([dict(type="auto_retry_start", attempt=1)], sleep=2)
        self.assertTrue((self.job / "model-timeout").exists())
        self.assertFalse((self.job / "model-retry.json").exists())

    def test_auth_error_and_non_retryable_json_error(self):
        with self.assertRaisesRegex(SystemExit, "authentication"):
            self.simulated_pi([dict(type="auto_retry_start", errorMessage="401: server_error")])
        with self.assertRaisesRegex(SystemExit, "invalid model"):
            self.simulated_pi([dict(type="message_end", message=dict(
                role="assistant", stopReason="error", errorMessage="invalid model"))])
