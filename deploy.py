#!/usr/bin/env python3
"""Run DS-Agent Web on one Linux server or with a separate SSH worker."""
import argparse
import fcntl
import hashlib
import json
import os
from pathlib import Path
import re
import shlex
import signal
import socket
import subprocess
import sys
import tempfile
import time
import urllib.request
import zipfile

BASE = Path(__file__).resolve().parent
REMOTE = ("node_worker.py", "experiment_analysis.py", "intake_rpc.py", "preflight.py",
          "agent/run_agent.py", "agent/AGENT.MD")
STATIC = ("app.js", "ds-agent-icon.svg", "ds-agent-logo.png", "experiment.js", "icons.svg",
          "index.html", "markdown-it.LICENSE.txt", "markdown-it.min.js", "markdown.js",
          "signal.svg", "style.css")
FILES = REMOTE + tuple("static/"+name for name in STATIC) + (
    "deploy.py", "setup_compute.py", "server.py", "cluster_link.py", "warm_link.py",
    "README.md", "README.zh-CN.md", ".gitignore", "requirements-compute.txt", "tests/test_deploy.py", "tests/test_intake_format.py",
    "tests/test_model_retry.py", "tests/test_experiment_retry.py")


def pack(dest):
    if dest.suffix != ".zip" or dest.is_symlink():
        sys.exit("Select a regular .zip destination")
    dest.parent.mkdir(parents=True,exist_ok=True)
    with zipfile.ZipFile(dest,"w",compression=zipfile.ZIP_DEFLATED) as archive:
        for name in sorted(FILES):
            file = BASE/name
            if file.is_symlink() or not file.resolve().is_relative_to(BASE):
                sys.exit("Refusing link: "+name)
            entry=zipfile.ZipInfo("dsagent/"+name)
            entry.external_attr=0o100644 << 16
            archive.writestr(entry,file.read_bytes(),compress_type=zipfile.ZIP_DEFLATED)
    digest=hashlib.sha256(dest.read_bytes()).hexdigest()
    dest.with_suffix(".zip.sha256").write_text(digest+"  "+dest.name+"\n")
    print(dest, digest)


def run_compute(host, command, payload=None):
    if host is None:
        return subprocess.check_output(command, input=payload, text=True, timeout=160)
    if not host or host.startswith("-") or any(c.isspace() for c in host):
        sys.exit("Use an SSH alias or user@host")
    return subprocess.check_output(["ssh","-oBatchMode=yes","-oConnectTimeout=12",host,
                                    shlex.join(command)], input=payload,text=True,timeout=160)


def install(args, home):
    from agent.run_agent import gpu_indices
    gpu_indices(args.gpus)
    target=args.root or "dsagent-portable/"+args.profile
    if args.host is None:
        target = str(Path(target).expanduser().resolve()) if args.root else str(Path.home()/target)
    config=home/"config.json"
    old=json.loads(config.read_text()) if config.exists() else None
    if old and (old["host"],old["root"])!=(args.host,target):
        sys.exit("A different server or path owns this profile. Choose another --profile.")
    files={("web_mvp/"+name if "/" not in name else name):(BASE/name).read_text(encoding="utf-8")
           for name in REMOTE}
    bootstrap = sys.executable if args.host is None else "python3"
    request=dict(root=target,python=args.python or bootstrap,pi_bin=args.pi_bin,gpus=args.gpus,files=files)
    result=json.loads(run_compute(args.host,[bootstrap,"-c",(BASE/"setup_compute.py").read_text()],
                          json.dumps(request)))
    if old and old["tasks"]!=result["tasks"]:
        sys.exit("The remote task directory changed. Choose another --profile.")
    result.update(host=args.host,port=args.port,root=target)
    tmp=home/"config.tmp"
    tmp.write_text(json.dumps(result,indent=2)+"\n")
    tmp.replace(config)
    print("Installed",result["worker"],result["report"])
    print("Start with: python3 deploy.py start --profile",args.profile)


def start(config,home):
    with socket.socket() as port:
        port.setsockopt(socket.SOL_SOCKET,socket.SO_REUSEADDR,1)
        port.bind(("127.0.0.1",config["port"]))
    with tempfile.TemporaryDirectory(dir="/tmp",prefix="ds-link-") as tmp:
        sock=Path(tmp)/"master.sock"
        local = config["host"] is None
        env=dict(os.environ, DSAGENT_LOCAL="1" if local else "0",
                 DSAGENT_HOST=config["host"] or "", DSAGENT_SOCKET=str(sock),
                 DSAGENT_PORT=str(config["port"]),DSAGENT_STATE=str(home/".state"),
                 DSAGENT_WORKER=config["worker"],DSAGENT_PYTHON=config["python"])
        link = web = None
        try:
            if not local:
                link=subprocess.Popen([sys.executable,str(BASE/"cluster_link.py")],env=env,start_new_session=True)
            for _ in range(160):
                if local or sock.is_socket():
                    break
                if link.poll() is not None:
                    sys.exit("SSH master exited")
                time.sleep(.1)
            else:
                sys.exit("No SSH connection. Verify ssh -oBatchMode=yes "+config["host"]+" true")
            web=subprocess.Popen([sys.executable,str(BASE/"server.py")],env=env,start_new_session=True)
            url=f"http://127.0.0.1:{config['port']}"
            for _ in range(80):
                if web.poll() is not None:
                    sys.exit("Web server exited. Check the port.")
                time.sleep(.1)
                try:
                    with urllib.request.urlopen(url+"/api/tasks",timeout=1) as response:
                        if response.status==200:
                            break
                except OSError:
                    continue
            else:
                sys.exit("Web server startup timed out")
            print(url, " (Ctrl+C to stop)",flush=True)
            while web.poll() is None and (link is None or link.poll() is None):
                time.sleep(1)
            sys.exit("Web or SSH supervisor exited")
        finally:
            for proc in (web,link):
                if proc and proc.poll() is None:
                    os.killpg(proc.pid,signal.SIGTERM)
                    proc.wait(timeout=10)


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    sub=parser.add_subparsers(dest="command",required=True)
    p=sub.add_parser("pack")
    p.add_argument("--out",type=Path,default=BASE/"dist/dsagent.zip")
    for action in ("install","check","start"):
        p=sub.add_parser(action)
        p.add_argument("--profile",default="default")
        if action=="install":
            target = p.add_mutually_exclusive_group(required=True)
            target.add_argument("--host", help="SSH alias or user@host")
            target.add_argument("--local", dest="host", action="store_const", const=None,
                                help="Run the worker on this Linux machine without SSH")
            p.add_argument("--gpus",required=True,help="One or two nvidia-smi indices, e.g. 0,1")
            p.add_argument("--root",help="Compute directory, default ~/dsagent-portable/PROFILE")
            p.add_argument("--python",help="Worker interpreter (local: current Python, SSH: python3)")
            p.add_argument("--pi-bin",help="Directory containing pi on the compute server")
            p.add_argument("--port",type=int,default=8793)
    args=parser.parse_args()
    os.umask(0o077)
    if args.command=="pack":
        return pack(args.out)
    if not re.fullmatch(r"[a-zA-Z0-9_-]{1,48}",args.profile):
        parser.error("Use letters, digits, underscores or hyphens for profile names")
    if not 1<=getattr(args,"port",8793)<=65535:
        parser.error("Invalid port")
    home=Path(os.environ.get("DSAGENT_HOME") or Path.home()/".local/share/dsagent").expanduser().resolve()/args.profile
    home.mkdir(parents=True,exist_ok=True)
    with (home/"lock").open("a") as lock:
        if args.command!="check":
            try:
                fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
            except BlockingIOError:
                sys.exit("This profile is in use")
        if args.command=="install":
            return install(args,home)
        if not (home/"config.json").exists():
            sys.exit("Run install for this profile first")
        config=json.loads((home/"config.json").read_text())
        if args.command=="check":
            probe=str(Path(config["worker"]).with_name("preflight.py"))
            print(run_compute(config["host"],[config["python"],"-B",probe]).strip())
            return
        signal.signal(signal.SIGTERM,lambda *_: sys.exit(0))
        start(config,home)


if __name__=="__main__":
    try:
        main()
    except KeyboardInterrupt:
        pass
    except (OSError,ValueError,subprocess.SubprocessError) as exc:
        sys.exit(f"Deployment failed: {exc}" if not isinstance(exc,subprocess.SubprocessError)
                 else "Compute command or preflight failed. See output above.")
