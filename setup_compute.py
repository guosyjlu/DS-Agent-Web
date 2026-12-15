"""Compute installation helper invoked by deploy.py."""
import hashlib
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile


def absolute(value):
    return Path(os.path.abspath(os.path.expanduser(value)))


def main():
    if not sys.platform.startswith("linux") or sys.version_info < (3, 9):
        sys.exit("The worker requires Linux and Python 3.9+")
    os.umask(0o077)
    request = json.load(sys.stdin)
    root = absolute(request["root"])
    python = str(absolute(request["python"])) if "/" in request["python"] else shutil.which(request["python"])
    if not python or not os.access(python, os.X_OK):
        sys.exit("Python unavailable on the compute server. Specify --python /path/to/venv/bin/python")
    pi_bin = absolute(request["pi_bin"]) if request["pi_bin"] else Path.home()/".pi/agent/bin"
    if not (pi_bin/"pi").is_file() and not request["pi_bin"] and shutil.which("pi"):
        pi_bin = Path(shutil.which("pi")).parent
    if not os.access(pi_bin/"pi",os.X_OK):
        sys.exit("Install pi on the compute server or specify --pi-bin /path/to/bin")
    for exe in ("nvidia-smi", "bwrap", "cp"):
        if not shutil.which(exe):
            sys.exit("Missing command on the compute server: "+exe)
    config = dict(gpus=request["gpus"], pi_bin=str(pi_bin), tasks=str(root/"web_tasks"))
    files = request["files"]
    files["deployment.json"] = json.dumps(config,sort_keys=True)
    digest = hashlib.sha256(json.dumps(files,sort_keys=True).encode()).hexdigest()[:20]
    releases = root/"releases"
    releases.mkdir(parents=True,exist_ok=True)
    target = releases/digest
    staging = Path(tempfile.mkdtemp(dir=releases))
    try:
        for name, text in files.items():
            path = staging/name
            if not path.resolve().is_relative_to(staging.resolve()):
                sys.exit("Invalid release path")
            path.parent.mkdir(parents=True,exist_ok=True)
            path.write_text(text,encoding="utf-8")
        check = subprocess.run([python,"-B","web_mvp/preflight.py"],cwd=staging,
                               stdout=subprocess.PIPE,text=True,check=True,timeout=120)
        report = json.loads(check.stdout)
        if target.exists():
            if not all((target/name).read_bytes()==content.encode() for name,content in files.items()):
                sys.exit("Remote release has local modifications. Choose another --root.")
        else:
            staging.rename(target)
        print(json.dumps(dict(worker=str(target/"web_mvp/node_worker.py"),python=python,
                              tasks=config["tasks"],report=report)))
    finally:
        if staging.exists():
            shutil.rmtree(staging)


if __name__=="__main__":
    main()
