"""One warm native pi on the compute server, with a durable result for each web request ID."""
import fcntl
import json
import os
import queue
import signal
import subprocess
import sys
import threading
from pathlib import Path

from node_worker import TOOL_NAMES, finish_intake, intake_prompt, previous_brief, put, valid_id

IDLE_SECONDS = 15 * 60


def emit(kind, **fields):
    # Keep processing an accepted turn even if the SSH client goes away.
    try:
        sys.stdout.write(json.dumps(dict(type=kind, **fields)) + "\n")
        sys.stdout.flush()
    except BrokenPipeError:
        with open(os.devnull, "wb") as sink:
            os.dup2(sink.fileno(), 1)


def command(pi, ident, kind, **fields):
    pi.stdin.write(json.dumps(dict(id=ident, type=kind, **fields)) + "\n")
    pi.stdin.flush()


def events(pi):
    for line in pi.stdout:
        try:
            yield json.loads(line)
        except ValueError:
            continue
    raise ConnectionError("Compute pi RPC process exited")


def rpc_result(pi, kind, **fields):
    command(pi, kind, kind, **fields)
    for event in events(pi):
        if event.get("type") == "response" and event.get("id") == kind:
            if not event.get("success"):
                raise ValueError(event.get("error") or f"pi {kind} failed")
            return event.get("data")


def model_catalog():
    pi = subprocess.Popen(["pi","--mode","rpc","--no-session","--offline"], cwd=Path.home(),
                          stdin=subprocess.PIPE,stdout=subprocess.PIPE,text=True)
    try:
        available = rpc_result(pi,"get_available_models")["models"]
        current = rpc_result(pi,"get_state").get("model") or {}
        def identity(model):
            return {k:model[k] for k in ("provider","id")}
        return {"models":[identity(m) for m in available],
                "default":identity(current) if current.get("id") else None}
    finally:
        close_pi(pi)


def run_turn(pi, root, job, request, previous):
    if request.get("model"):
        model = request["model"]
        rpc_result(pi, "set_model", provider=model["provider"], modelId=model["id"])
    command(pi, job.name, "prompt", message=intake_prompt(job, request, previous))
    reply = ""
    error = ""
    for event in events(pi):
        kind = event.get("type")
        if kind == "response" and event.get("id") == job.name:
            if not event.get("success"):
                raise ValueError(event.get("error", "pi did not accept the request."))
            if (event.get("data") or {}).get("disposition") == "handled":
                raise ValueError("pi processed the command but did not start the data review.")
            emit("accepted", job=job.name)
        elif kind == "tool_execution_start":
            label = TOOL_NAMES.get(event.get("toolName"), "Use tool")
            emit("phase", job=job.name, phase="Data agent · " + label)
        elif kind == "message_end":
            msg = event.get("message", {})
            if msg.get("role") == "assistant":
                reply = "".join(b.get("text","") for b in msg.get("content",[])
                                if isinstance(b,dict) and b.get("type") == "text")
                error = msg.get("errorMessage") or ("pi stopped" if msg.get("stopReason") in ("error","aborted") else "")
        elif kind == "extension_ui_request":
            command_id = event.get("id")
            # Unattended intake has no interactive extension UI.
            if event.get("method") in ("select","confirm","input","editor"):
                pi.stdin.write(json.dumps({"type":"extension_ui_response","id":command_id,"cancelled":True})+"\n")
                pi.stdin.flush()
        elif kind == "agent_settled":
            if error:
                raise ValueError(error)
            result = finish_intake(root, job, request.get("language"), request.get("source_messages"))
            (job / "output.log").write_text(reply)
            return dict(result, reply=reply)


STOPPED = {"ok": False, "stopped": True}


def cancel(job):
    # Shared filesystem journal also handles cancel-before-accept and dropped SSH links.
    job.mkdir(parents=True, exist_ok=True)
    (job / "stop").touch()
    with (job / "turn.lock").open("a") as lock:
        try:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            return {"stopping":True}
        done = job / "done.json"
        if done.exists():
            return json.loads(done.read_text())
        put(done, STOPPED)
        return STOPPED


def terminate_tree(pid):
    # Freeze the parent before enumerating children so a tool cannot fork during cleanup.
    try:
        os.kill(pid, signal.SIGSTOP)
        children = set()
        for thread in Path(f"/proc/{pid}/task").glob("*/children"):
            try:
                children.update(int(child) for child in thread.read_text().split())
            except FileNotFoundError:
                pass
        for child in children:
            terminate_tree(child)
        os.kill(pid, signal.SIGKILL)
    except ProcessLookupError:
        pass


def launch_pi(root, session):
    file = "intake.jsonl" if session=="main" else f"intake-{valid_id(session)}.jsonl"
    return subprocess.Popen(["pi","--mode","rpc","--session",str(root / file)], cwd=root,
                            stdin=subprocess.PIPE, stdout=subprocess.PIPE, text=True,
                            encoding="utf-8", start_new_session=True)


def close_pi(pi):
    try:
        pi.stdin.close()
    except BrokenPipeError:
        pass
    try:
        pi.wait(timeout=2)
    except subprocess.TimeoutExpired:
        terminate_tree(pi.pid)
        pi.wait()
    pi.stdout.close()


def guarded_turn(pi, root, job, req):
    stop = job / "stop"
    if stop.exists():
        return STOPPED
    finished = threading.Event()

    def watch():
        while not finished.wait(0.08):
            if stop.exists():
                if pi.poll() is None:
                    terminate_tree(pi.pid)
                return

    watcher = threading.Thread(target=watch, daemon=True)
    watcher.start()
    try:
        result = run_turn(pi, root, job, req, req.get("previous_brief", previous_brief(root)))
    except (OSError, ValueError, KeyError, TypeError) as exc:
        result = {"ok":False,"error":str(exc)}
    finally:
        finished.set()
        watcher.join()
    return STOPPED if stop.exists() else result


def receive_commands(jobs, inbox):
    # Read control frames while the main thread is consuming pi tool events.
    buf = bytearray()
    try:
        while True:
            chunk = os.read(0, 65536)
            if not chunk:
                break
            buf.extend(chunk)
            while b"\n" in buf:
                line, _, rest = buf.partition(b"\n")
                buf = bytearray(rest)
                req = json.loads(line)
                if req.get("type") == "cancel":
                    cancel(jobs / valid_id(req["job"]))
                else:
                    inbox.put(req)
    finally:
        inbox.put(None)


def serve(root):
    signal.signal(signal.SIGHUP, signal.SIG_IGN)
    (root / "data/dataset").mkdir(parents=True, exist_ok=True)
    jobs = root / "jobs"
    jobs.mkdir(exist_ok=True)
    with (root / ".intake-rpc.lock").open("a") as lock:
        # A replacement SSH client waits for the old worker to finish its accepted turn.
        fcntl.flock(lock, fcntl.LOCK_EX)
        session = "main"
        pi = launch_pi(root, session)
        try:
            command(pi, "warm", "get_state")
            for event in events(pi):
                if event.get("id") == "warm" and event.get("type") == "response":
                    if not event.get("success"):
                        raise RuntimeError("pi failed to initialize.")
                    break
            emit("warm", pid=pi.pid)
            inbox = queue.Queue()
            threading.Thread(target=receive_commands,args=(jobs,inbox),daemon=True).start()
            while True:
                try:
                    req = inbox.get(timeout=IDLE_SECONDS)
                except queue.Empty:
                    break
                if req is None:
                    break
                job = jobs / valid_id(req["job"])
                job.mkdir(exist_ok=True)
                with (job / "turn.lock").open("a") as turn_lock:
                    fcntl.flock(turn_lock, fcntl.LOCK_EX)
                    done = job / "done.json"
                    if done.exists():
                        result = json.loads(done.read_text())
                    elif (job / "stop").exists():
                        result = STOPPED
                        put(done,result)
                    elif (job / "started").exists():
                        result = {"ok":False,"error":"The previous data session was interrupted."}
                        put(done,result)
                    else:
                        wanted = req.get("session","main")
                        if wanted != session or pi.poll() is not None:
                            close_pi(pi)
                            pi = launch_pi(root, wanted)
                            session = wanted
                        (job / "started").touch()
                        result = guarded_turn(pi, root, job, req)
                        put(done,result)
                emit("done", job=job.name, result=result)
        finally:
            close_pi(pi)
