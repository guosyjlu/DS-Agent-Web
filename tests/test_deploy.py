import argparse
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch
import zipfile

import deploy
from agent.run_agent import gpu_indices


class DeploymentTests(unittest.TestCase):
    def test_package_excludes_local_state_and_credentials(self):
        with tempfile.TemporaryDirectory() as d:
            file = Path(d)/"app.zip"
            deploy.pack(file)
            first = file.read_bytes()
            with zipfile.ZipFile(file) as bundle:
                self.assertIsNone(bundle.testzip())
                names = set(bundle.namelist())
                self.assertIn("dsagent/agent/AGENT.MD", names)
                self.assertIn("dsagent/static/markdown-it.LICENSE.txt", names)
                self.assertIn("dsagent/static/ds-agent-logo.png", names)
                self.assertIn("dsagent/static/ds-agent-icon.svg", names)
                self.assertFalse(any(x in p for p in names for x in
                                    [".state", ".pi/", ".ssh", ".env", "web_tasks", "models.json", "config.json"]))
            deploy.pack(file)
            self.assertEqual(file.read_bytes(), first)

    def test_gpu_limits(self):
        self.assertEqual(gpu_indices("0,3"), (0,3))
        self.assertEqual(gpu_indices("1"), (1,))
        for invalid in ("-1", "", "0,0", "0,1,2", "0,"):
            with self.assertRaises(ValueError):
                gpu_indices(invalid)

    def test_failed_install_preserves_profile(self):
        with tempfile.TemporaryDirectory() as d:
            home=Path(d)
            opts=argparse.Namespace(host="compute",gpus="0,1",profile="test",root=None,
                                    python="env/bin/python",pi_bin=None,port=8793)
            response=dict(tasks="/x/web_tasks",worker="/x/node_worker.py",python="/usr/bin/python3",report={})
            with patch.object(deploy,"run_compute",return_value=json.dumps(response)) as ssh:
                deploy.install(opts,home)
                files=json.loads(ssh.call_args.args[2])["files"]
                self.assertIn("agent/AGENT.MD",files)
                self.assertNotIn("server.py",files)
            before=(home/"config.json").read_bytes()
            with patch.object(deploy,"run_compute",side_effect=OSError), self.assertRaises(OSError):
                deploy.install(opts,home)
            opts.host="other"
            with self.assertRaises(SystemExit):
                deploy.install(opts,home)
            self.assertEqual((home/"config.json").read_bytes(),before)

    def test_local_install_uses_active_python_and_no_ssh(self):
        import sys
        with tempfile.TemporaryDirectory() as d:
            home = Path(d)
            response = dict(tasks="/x/web_tasks", worker="/x/node_worker.py",
                            python=sys.executable, report={})
            with patch.dict(deploy.os.environ, {"DSAGENT_HOME": d}), \
                 patch.object(sys, "argv", ["deploy.py", "install", "--local", "--gpus", "0"]), \
                 patch.object(deploy.subprocess, "check_output", return_value=json.dumps(response)) as run:
                deploy.main()
                self.assertEqual(run.call_args.args[0][:2], [sys.executable, "-c"])
                request = json.loads(run.call_args.kwargs["input"])
                self.assertEqual(request["python"], sys.executable)
                self.assertEqual(request["root"], str(Path.home()/"dsagent-portable/default"))
                config = json.loads((home/"default/config.json").read_text())
                self.assertIsNone(config["host"])
                with patch.object(sys, "argv", ["deploy.py", "check"]):
                    deploy.main()
                self.assertEqual(run.call_args.args[0], [sys.executable, "-B", "/x/preflight.py"])

    def test_worker_transport(self):
        import server
        with patch.object(server, "LOCAL", True), patch.object(server, "WORKER", "/path with space/worker.py"):
            cmd = server.worker_command("upload", "task", "a b.csv", 3)
            self.assertEqual(cmd, [server.REMOTE_PYTHON, server.WORKER, "upload", "task", "a b.csv", "3"])
            with patch.object(server.subprocess, "run", return_value=argparse.Namespace(
                    returncode=0, stdout=b"ok")):
                self.assertEqual(server.remote("models"), b"ok")
        with patch.object(server, "LOCAL", False):
            cmd = server.worker_command("upload", "task", "a b.csv", 3)
            self.assertEqual(cmd[0], "ssh")
            self.assertTrue(cmd[-1].endswith("upload task 'a b.csv' 3"))
