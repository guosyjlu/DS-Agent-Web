"""Loopback-only web server. Durable task cards; remote jobs survive disconnects."""
import json
import logging
import os
import re
import shlex
import shutil
import subprocess
import tempfile
import threading
import time
import uuid
from contextlib import contextmanager
from warm_link import WarmLink
from http.server import SimpleHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import urlparse, parse_qs

BASE = Path(__file__).resolve().parent
STATE = Path(os.environ.get("DSAGENT_STATE", BASE / ".state"))
LOCAL = os.environ.get("DSAGENT_LOCAL") == "1"
COMPUTE = os.environ.get("DSAGENT_HOST", "compute")
SOCKET = Path(os.environ.get("DSAGENT_SOCKET", BASE / ".compute.sock"))
WORKER = os.environ.get("DSAGENT_WORKER", "dsagent/web_mvp/node_worker.py")
REMOTE_PYTHON = os.environ.get("DSAGENT_PYTHON", "python3")
STATE.mkdir(exist_ok=True, mode=0o700)
LOCK = threading.RLock()
LINKS = {}
ACK = threading.Condition(LOCK)
PORT = int(os.getenv("DSAGENT_PORT", "8793"))


def worker_command(action, *args):
    command = [REMOTE_PYTHON, WORKER, action, *map(str,args)]
    if LOCAL:
        return command
    remote_command = shlex.join(command)
    return ["ssh", "-S", str(SOCKET), "-oProxyCommand=/usr/bin/false", "-oBatchMode=yes", "-oConnectTimeout=10", "-oServerAliveInterval=15", "-oServerAliveCountMax=3",
            "-oLogLevel=ERROR", COMPUTE, remote_command]


class ClusterUnavailable(ValueError):
    pass


def remote(*args, payload=None, file=None, timeout=60):
    if not LOCAL and not SOCKET.is_socket():
        raise ClusterUnavailable("Reconnecting to the compute server. The workbench will resume this task automatically.")
    res = subprocess.run(worker_command(*args), input=payload, stdin=file, stdout=subprocess.PIPE,
                         stderr=subprocess.PIPE, timeout=timeout)
    if res.returncode:
        detail=res.stderr.decode(errors="replace")[-1200:] or "Compute server request failed"
        if not LOCAL and res.returncode == 255:
            raise ClusterUnavailable(detail if SOCKET.is_socket()
                                     else "Reconnecting to the compute server. The workbench will resume this task automatically.")
        raise ValueError(detail)
    return res.stdout


def path(key):
    return STATE / (uuid.UUID(key).hex + ".json")


MODEL_FILE = STATE / "models.cache"
MODEL_LOCK = threading.Lock()
model_refresh = None
next_refresh = 0
try:
    model_cache = json.loads(MODEL_FILE.read_text())
except (OSError, ValueError):
    model_cache = None


def refresh_models():
    global model_cache, next_refresh
    try:
        catalog = json.loads(remote("models", timeout=45))
        if not isinstance(catalog.get("models"),list):
            raise ValueError("Missing model list")
        model_cache = catalog
        tmp = MODEL_FILE.with_suffix(".tmp")
        tmp.write_text(json.dumps(catalog))
        tmp.replace(MODEL_FILE)
        next_refresh = time.monotonic() + 300
    except (OSError, ValueError, subprocess.SubprocessError):
        next_refresh = time.monotonic() + 15
        logging.warning("Could not refresh the model list")


def available_models(*, warm=False):
    # Return the previous snapshot immediately, even while the gateway is reconnecting.
    global model_refresh
    with MODEL_LOCK:
        if time.monotonic() >= next_refresh and not (model_refresh and model_refresh.is_alive()):
            model_refresh = threading.Thread(target=refresh_models,daemon=True)
            model_refresh.start()
        pending = model_refresh
    if warm:
        return
    if model_cache is None:
        pending.join(timeout=46)
    if model_cache is None:
        raise ValueError("The model list is temporarily unavailable.")
    return model_cache


def validate_model(body):
    if "model" in body and body["model"] not in available_models()["models"]:
        raise ValueError("This model is no longer available. Refresh and choose another model.")


LEGACY_LABELS = {
    "运行中": "Running", "已完成": "Completed", "已停止": "Stopped", "未完成": "Incomplete",
    "失败": "Failed", "完成": "Completed", "执行命令": "Run command", "读取文件": "Read file",
    "写入文件": "Write file", "编辑文件": "Edit file", "列出目录": "List directory",
    "检索文本": "Search text", "查找文件": "Find file", "调用工具": "Use tool",
}


def load(key):
    t = json.loads(path(key).read_text())
    # Legacy snapshots use localized strings as run states, including in resume checks.
    for run in t["runs"]:
        run["status"] = LEGACY_LABELS.get(run["status"], run["status"])
    for i, msg in enumerate(t["messages"]["data"]):
        if "id" not in msg:
            msg["id"] = uuid.uuid5(uuid.UUID(key), str(i)).hex
    return t


def save(task):
    dest = path(task["id"])
    tmp = dest.with_suffix(".tmp")
    tmp.write_text(json.dumps(task, ensure_ascii=False))
    tmp.replace(dest)


HANDOFF = ("brief", "intake", "ready", "blockers", "brief_revision", "summary", "final_brief")


def file_stamp(task):
    return [(f["name"], f.get("id", ""), f.get("size", 0)) for f in task["files"]]


def scoped(key, scope):
    return f"{key}:{scope}" if scope else key


def archive_branch(t):
    branch = t.get("branch", "main")
    scope = t.get("file_scope", "")
    t.setdefault("file_sets", {})[scope] = [dict(f) for f in t["files"]]
    t.setdefault("branches", {})[branch] = dict(file_scope=scope,
        messages=t["messages"]["data"][:], files=file_stamp(t),
        handoff={k:t[k] for k in HANDOFF if k in t}, resume_context=t.get("resume_context", False), rpc_session=t.get("rpc_session",branch))


def launch_message(rounds):
    unit = "round" if rounds == 1 else "rounds"
    return f"Perform {rounds} {unit} of experiments according to the task description."


def experiment_messages(messages):
    for message in messages:
        match = re.fullmatch(r"按最终任务需求启动 (\d+) 轮实验。", message.get("text", ""))
        if match and message["role"] == "user":
            message = dict(message, text=launch_message(int(match[1])))
        yield message


def run_view(run):
    # Keep the original analysis and session journal intact on disk.
    view = run.copy()
    if run["status"] == "Failed" and run.get("resumable"):
        view["recovery"] = recovery_info(run)
    if "dialogue" in run:
        view["dialogue"] = list(experiment_messages(run["dialogue"]))
    if "analysis" in run:
        view["analysis"] = {k: a.get("english", a) for k, a in run["analysis"].items()}
    for key in ("events", "versions", "rounds"):
        if key in run:
            view[key] = [dict(row, **{k: LEGACY_LABELS[row[k]] for k in ("label", "state")
                                     if row.get(k) in LEGACY_LABELS}) for row in run[key]]
    return view


def task_view(t):
    # Return the visible path and sibling selectors, not every branch's manuscript.
    out = {k:v for k,v in t.items() if k not in ("branches","file_sets")}
    out["runs"] = [run_view(r) for r in t["runs"]]
    out["messages"] = dict(t["messages"], experiment=list(experiment_messages(t["messages"]["experiment"])))
    visible = t["messages"]["data"]
    current = t.get("branch", "main")
    branches = dict(t.get("branches", {}))
    branches[current] = {"messages":visible}
    options = []
    prefix = []
    for i, m in enumerate(visible):
        siblings = {}
        for branch, saved in branches.items():
            msgs = saved["messages"]
            if len(msgs)>i and msgs[i]["role"]==m["role"] and [x["id"] for x in msgs[:i]]==prefix:
                siblings[msgs[i]["id"]] = branch
        siblings[m["id"]] = current
        options.append(list(siblings.values()))
        prefix.append(m["id"])
    out.update(branch=current, versions=options)
    return out


def restore_branch(t, branch):
    archive_branch(t)
    saved = t["branches"][branch]
    scope = saved.get("file_scope", "")
    if t.get("file_scope","") != scope:
        t["files"] = t["file_sets"][scope][:]
        t["file_scope"] = scope
    t["branch"] = branch
    t["messages"]["data"] = saved["messages"][:]
    for k in HANDOFF:
        t.pop(k,None)
    t.update(saved["handoff"])
    t["rpc_session"] = saved.get("rpc_session",branch)
    t["resume_context"] = saved.get("resume_context", False)
    if list(map(tuple,saved["files"])) != file_stamp(t):
        invalidate_handoff(t)
    elif t.get("ready") and (t.get("summary") or {}).get("state")=="pending":
        start_summary(t,resume=True)


def fork_turn(t, action, body):
    msgs = t["messages"]["data"]
    role = "user" if action=="edit" else "pi"
    idx = next((i for i,m in enumerate(msgs) if m["id"]==body.get("message") and m["role"]==role),None)
    if idx is None:
        raise ValueError("This message is not on the current branch.")
    archive_branch(t)
    prefix = msgs[:idx]
    recheck = action=="retry" and (msgs[idx].get("recheck") or not prefix or prefix[-1]["role"]!="user")
    source = msgs[idx] if action=="edit" else (prefix[-1] if prefix else {})
    t["messages"]["data"] = prefix if recheck or action=="edit" else prefix[:-1]
    t["branch"] = uuid.uuid4().hex
    for k in HANDOFF:
        t.pop(k,None)
    t.update(brief="",ready=False,resume_context=True)
    return source, recheck


def stop_turn(key, jid):
    with LOCK:
        link = LINKS.get(key)
    if link and not link.closed and link.ready.is_set():
        try:
            link.send({"type":"cancel","job":jid})
        except (OSError,ValueError):
            pass
    delay = 1
    while True:
        with LOCK:
            t = load(key)
            if (t.get("active") or {}).get("id") != jid:
                return
        try:
            result = json.loads(remote("cancel-intake", scoped(key,t.get("file_scope")), jid, timeout=12))
            if "ok" in result:
                with ACK:
                    t = load(key)
                    if (t.get("active") or {}).get("id")==jid:
                        complete(t,"data",result)
                        save(t)
                        ACK.notify_all()
                return
        except (ValueError,OSError,subprocess.SubprocessError):
            delay = min(5,delay*2)
        time.sleep(delay)


def merge_events(run, update, job=None):
    events = run.setdefault("events", [])
    by_id = {event["id"]: event for event in events}
    for item in update.get("events", []):
        if "id" in item:
            if item["id"] not in by_id:
                if job:
                    item["job"] = job
                events.append(item)
                by_id[item["id"]] = item
        elif item.get("result") in by_id:
            event = by_id[item["result"]]
            event.update(state="Failed" if item["error"] else "Completed", duration=item.get("duration"))
    run["cursor"] = update.get("cursor", run.get("cursor", 0))


LEGACY_RECHECK = "请重新检查本地评测标签来自哪些文件，区分仅用于预测的文件，并更新切分建议。"


def summary_worker(key, revision, payload):
    try:
        response = json.loads(remote("summarize", scoped(key,payload.get("file_scope")), payload=json.dumps(payload, ensure_ascii=False).encode(),
                                     timeout=390))
        text = response["brief"]
        if not isinstance(text, str) or not text.strip():
            raise ValueError("The summary agent returned an empty task description.")
        outcome = {"state":"ready", "text":text}
    except (OSError, ValueError, KeyError, TypeError, subprocess.SubprocessError) as exc:
        outcome = {"state":"failed", "error":str(exc)[:400]}
    with LOCK:
        if not path(key).exists():
            return
        t = load(key)
        summary = t.get("summary") or {}
        if not t["ready"] or summary.get("revision") != revision or t.get("brief_revision") != revision:
            return  # A newer intake turn or file change superseded this draft.
        summary.update(outcome)
        if summary.get("accepted") and outcome["state"] == "ready":
            t["final_brief"] = outcome["text"]
        save(t)


def start_summary(t, *, resume=False):
    # Caller holds LOCK. Each revision gets one in-flight summary, independent of active intake.
    revision = t.get("brief_revision") or uuid.uuid4().hex
    t["brief_revision"] = revision
    current = t.get("summary") or {}
    if current.get("revision") == revision and current.get("state") in ("pending", "ready") and not resume:
        return
    t["summary"] = {"revision":revision, "state":"pending", "accepted":bool(current.get("accepted"))}
    t.pop("final_brief", None)
    dialogue = [{"role":m["role"], "text":m["text"]} for m in t["messages"]["data"]
                if not m.get("stopped") and not (m["role"] == "user" and m["text"] == LEGACY_RECHECK)]
    payload = {"file_scope":t.get("file_scope",""),"dialogue":dialogue, "intake":t["intake"], "files":[f["name"] for f in t["files"]]}
    save(t)
    threading.Thread(target=summary_worker, args=(t["id"], revision, payload), daemon=True).start()


ANALYZING = set()
ANALYSIS_SLOTS = threading.Semaphore(2)


def find_run(task, run_id):
    run = next((r for r in task["runs"] if r["id"] == run_id),None)
    if not run:
        raise ValueError("Experiment not found")
    return run


def register_experiment(task, jid, req, previous=None):
    rounds = req["rounds"]
    text = launch_message(rounds)
    req.update(text=text, language="en")
    run = dict(id=jid, file_scope=req["file_scope"], model=req.get("model"), count=rounds,
               rounds=[], status="Running", brief=req["brief"], started=time.time(),
               dialogue=[dict(role="user", text=text, job=jid, rounds=rounds)])
    if previous:
        run.update(retry_of=previous["id"], retry_root=req["retry_root"])
    else:
        run["inputs"] = [list(f) for f in file_stamp(task)]
    task["runs"].append(run)
    task["messages"]["experiment"].append(dict(role="user", text=text))


def retry_experiment(task, body):
    previous = find_run(task, body.get("run"))
    if previous["status"] != "Failed" or any(r.get("retry_of") == previous["id"] for r in task["runs"]):
        raise ValueError("Only the latest failed attempt can be retried.")
    original = find_run(task, previous.get("retry_root", previous["id"]))
    # count may include extra rounds requested in later turns.
    first = next((m for m in original.get("dialogue", []) if m.get("job") == original["id"]), {})
    rounds = first.get("rounds", original.get("count"))
    if not original.get("brief") or type(rounds) is not int or not 1 <= rounds <= 100:
        raise ValueError("The original task or round count is missing.")
    scope = original.get("file_scope", "")
    req = dict(kind="experiment", retry_root=original["id"], file_scope=scope,
               brief=original["brief"], rounds=rounds, model=body.get("model", previous.get("model")))
    # A failure before the workspace was copied can only reuse unchanged uploads.
    if scope == task.get("file_scope", "") and original.get("inputs") == [list(f) for f in file_stamp(task)]:
        req["allow_uploads"] = True
    jid = uuid.uuid4().hex
    register_experiment(task, jid, req, previous)
    task["active"] = dict(id=jid, request=req, since=time.time(), phase="Restarting experiment on the compute server")


def last_request(run):
    return next((m for m in reversed(run.get("dialogue", [])) if m["role"] == "user"), {})


def recovery_info(run):
    message = last_request(run)
    jid = message.get("job")
    if not jid:
        return None
    plan = message.get("plan")
    if jid == run["id"] and message.get("rounds"):
        plan = dict(first=1, last=message["rounds"])
    elif "plan" not in message:
        return dict(job=jid, lookup=True)
    if not isinstance(plan, dict):
        return None
    first, last = plan.get("first"), plan.get("last")
    if type(first) is not int or type(last) is not int or first < 1 or not 0 <= last-first < 100:
        return None
    done = {v["name"] for v in run["rounds"] if v.get("test")}
    pending = [i for i in range(first, last+1) if f"v{i}" not in done]
    return dict(job=jid, first=first, last=last, pending=pending)


def resume_experiment(task, body):
    run = find_run(task, body.get("run"))
    info = recovery_info(run)
    if (task.get("active") or run["status"] != "Failed" or not run.get("resumable")
            or not info or info.get("lookup") or info["job"] != body.get("job")):
        raise ValueError("This failed request is no longer available to resume. Refresh the experiment.")
    previous = last_request(run)
    source = previous.get("source_job", info["job"])
    original = next(m for m in run["dialogue"] if m.get("job") == source)
    plan = dict(first=info["first"], last=info["last"])
    missing = info["pending"]
    jid = uuid.uuid4().hex
    run["model"] = body.get("model", run.get("model"))
    req = dict(kind="experiment", run_id=run["id"], file_scope=run.get("file_scope",""),
               model=run["model"], rounds=len(missing))
    if missing:
        req.update(recover=plan, text=original["text"], parent=original.get("parent"))
        missing_names = {f"v{i}" for i in missing}
        for version in run.get("versions", []):
            if version["name"] in missing_names:
                run.setdefault("origins", {})[version["name"]] = jid
        run["count"] = max(run["count"], plan["last"])
        if original.get("parent") and missing[0] == plan["first"]:
            run.setdefault("parents", {})[f"v{missing[0]}"] = original["parent"]
        label = (f"Resume from v{missing[0]} and complete the remaining rounds through v{plan['last']}."
                 if len(missing)>1 else f"Resume and complete v{missing[0]}.")
    else:
        label = "All rounds are evaluated. Finish the interrupted report without running new experiments."
        req.update(text=label)
    run["status"] = "Running"
    run["resumed_at"] = time.time()
    run["dialogue"].append(dict(role="user", job=jid, text=label, plan=plan,
                                rounds=len(missing), source_job=source))
    task["active"] = dict(id=jid, request=req, since=time.time(), phase="Resuming the experiment agent")


def request_analysis(key, run_id, name, *args, payload=None):
    """Retry read-only analysis without holding a slot while waiting for the node."""
    delay = 5
    while path(key).exists():
        try:
            with ANALYSIS_SLOTS:
                if not path(key).exists():
                    return
                result = json.loads(remote(*args,payload=payload,timeout=300))
            if name == "targets":
                if not isinstance(result,list):
                    raise ValueError("Missing target metrics")
            elif not isinstance(result,dict) or not all(
                isinstance(result.get(field),str) and result[field].strip()
                for field in ("title","algorithm","change","interpretation")
            ):
                raise ValueError("Incomplete version summary")
            return result
        except (OSError,ValueError,subprocess.SubprocessError) as exc:
            logging.warning("Analysis %s/%s will retry in %ds: %s",run_id,name,delay,str(exc)[-350:])
            time.sleep(delay)
            delay = min(delay * 2, 300)


def analyze_targets(key, run_id, brief, fields):
    payload = json.dumps({"task":brief, "fields":fields},ensure_ascii=False).encode()
    targets = request_analysis(key,run_id,"targets","analyze-targets",payload=payload)
    with LOCK:
        ANALYZING.discard((key,run_id,"targets"))
        if not path(key).exists():
            return
        task = load(key)
        run = find_run(task,run_id)
        run["metric_analysis"].update(state="ready",targets=targets)
        # A new round may have added test fields while the analyst was running.
        queue_targets(task,run)
        save(task)


def queue_targets(task,run,retry=False):
    fields = sorted({key for row in run["rounds"] for key in row.get("test",{})})
    ident = (task["id"],run["id"],"targets")
    if not fields or ident in ANALYZING:
        return False
    record = run.get("metric_analysis",{})
    if not retry and record.get("fields")==fields and record.get("state")=="ready":
        return False
    ANALYZING.add(ident)
    record.update(state="pending",fields=fields)
    run["metric_analysis"]=record
    args=(task["id"],run["id"],run.get("brief") or "",fields)
    threading.Thread(target=analyze_targets,args=args,daemon=True).start()
    return True


def analyze_round(key, run_id, name, dest, parent):
    ident = (key,run_id,name)
    analysis = request_analysis(*ident,"analyze-round",dest,run_id,name,*([parent] if parent else []))
    with LOCK:
        ANALYZING.discard(ident)
        if path(key).exists():
            t=load(key)
            find_run(t,run_id).setdefault("analysis",{})[name]={**analysis,"state":"ready"}
            save(t)


def queue_analysis(t,run,name,retry=False):
    ident=(t["id"],run["id"],name)
    records=run.setdefault("analysis",{})
    if ident in ANALYZING or (records.get(name,{}).get("state")=="ready" and not retry):
        return
    prior=[v["name"] for v in run["rounds"] if int(v["name"][1:])<int(name[1:])]
    parent=run.get("parents",{}).get(name) or (prior[-1] if prior else None)
    ANALYZING.add(ident)
    records[name]={"state":"pending"}
    dest=scoped(t["id"],run.get("file_scope"))
    threading.Thread(target=analyze_round,args=(*ident,dest,parent),daemon=True).start()


def experiment_run(t, req, jid):
    return find_run(t,req.get("run_id") or jid)


def complete(t, stage, result):
    if stage=="data" and result.get("stopped"):
        t["messages"]["data"].append(dict(role="pi",id=uuid.uuid4().hex,text="Generation stopped.",stopped=True,
                                          recheck=t["active"]["request"].get("recheck",False)))
        t["resume_context"] = True
        t["active"] = None
        return
    reply = result.get("reply", "")
    if stage == "experiment":
        reply = re.sub(r"^run=[^\n]*\n(?:gpu=[^\n]*\n)?", "", reply)
    if not result["ok"]:
        reply = result.get("error", "Run failed") + "\n" + reply
    elif stage == "data":
        t.pop("final_brief", None)
        t["brief"] = result["brief"]
        t["brief_revision"] = uuid.uuid4().hex
        t["intake"] = result.get("intake")
        t["blockers"] = result.get("blockers", [])
        t["ready"] = result.get("ready", False)
    if stage == "experiment":
        job=t["active"]
        run=experiment_run(t,job["request"],job["id"])
        run["status"] = "Stopped" if result.get("stopped") else "Completed" if result["ok"] else "Failed"
        reply = "Stopped." if result.get("stopped") else reply
        run.setdefault("dialogue",[]).append({"role":"pi","text":reply or run["status"]})
        run["ended"]=time.time()
        duration=result.get("wall_seconds")
        if duration is None and job.get("since"):
            duration=max(0,run["ended"]-job["since"])
        if duration is not None:
            run["elapsed_s"]=run.get("elapsed_s",0)+duration
    t["messages"][stage].append({"role": "pi", "text": reply or "Completed."})
    if stage=="data":
        t["messages"]["data"][-1].update(id=uuid.uuid4().hex,recheck=t["active"]["request"].get("recheck",False))
    t["active"] = None
    if stage == "data" and result["ok"] and t["ready"]:
        start_summary(t)


def link_for(key, scope=""):
    # Caller holds LOCK, including when deleting a task.
    current = LINKS.get(key)
    if current and current.scope != scope:
        current.close()
        current = None
    if not current or current.closed or current.process.poll() is not None:
        current = LINKS[key] = WarmLink(worker_command("rpc", scoped(key,scope)))
        current.scope = scope
    return current


def intake_turn(key, jid, request, received):
    delay = 1
    while True:
        link = None
        try:
            with LOCK:
                link = link_for(key,request.get("file_scope",""))
            for event in link.turn(jid, request):
                elapsed = round((time.monotonic() - received) * 1000) if received is not None else None
                with ACK:
                    task = load(key)
                    active = task["active"]
                    if not active or active["id"] != jid:
                        return
                    if event["type"] == "accepted":
                        active["phase"] = "Data agent received your message"
                        active["ack_ms"] = elapsed
                    elif event["type"] == "phase":
                        active["phase"] = event["phase"]
                    elif event["type"] == "done":
                        complete(task, "data", event["result"])
                        task["messages"]["data"][-1].update(ack_ms=active.get("ack_ms"), total_ms=elapsed)
                    save(task)
                    ACK.notify_all()
            return
        except (OSError, ValueError, subprocess.SubprocessError) as exc:
            with LOCK:
                if link and LINKS.get(key) is link:
                    LINKS.pop(key)
                    link.close()
                task = load(key)
                if not task["active"] or task["active"]["id"] != jid:
                    return
                task["active"]["phase"] = "Reconnecting to the data agent · " + str(exc)[:140]
                save(task)
            time.sleep(delay)
            delay = min(30, delay * 2)


def monitor(key, jid, request):
    dest = scoped(key,request.get("file_scope"))
    started = False
    experiment = request["kind"] == "experiment"
    delay = 1
    while True:
        try:
            with LOCK:
                t = load(key)
                cursor = experiment_run(t,request,jid).get("cursor",0) if experiment else 0
                stopping = (t["active"] or {}).get("stopping")
            if stopping and experiment:
                remote("stop-experiment",dest,jid,timeout=15)
            if not started:
                # The compute worker locks the job ID and reuses an existing PID on reconnect.
                remote("start", dest, jid, payload=json.dumps(request).encode())
                started = True
            result = json.loads(remote("status", dest, jid, cursor, timeout=25 if experiment else 60))
            with LOCK:
                t = load(key)
                if not t["active"] or t["active"]["id"] != jid:
                    return
                stage = request["kind"]
                t["active"]["phase"] = result["phase"]
                if stage == "experiment":
                    if "running_since" in result:
                        t["active"]["running_since"] = result["running_since"]
                    run=experiment_run(t,request,jid)
                    turn = last_request(run)
                    if turn.get("job") == jid and "plan" in result and "plan" not in turn:
                        turn["plan"] = result["plan"]
                    if "versions" in result:
                        old={v["name"] for v in run.get("versions",run["rounds"])}
                        run["versions"]=result["versions"]
                        run["rounds"]=result["rounds"]
                        queue_targets(t,run)
                        run["resumable"]=result["resumable"]
                        for version in run["versions"]:
                            name=version["name"]
                            if name not in old and name not in run.setdefault("origins",{}):
                                run["origins"][name]=jid
                                if request.get("auto_turn"):
                                    run["count"]+=1
                                if request.get("parent") and list(run["origins"].values()).count(jid)==1:
                                    run.setdefault("parents",{})[name]=request["parent"]
                            if version["test"]:
                                queue_analysis(t,run,name)
                    merge_events(run,result,jid)
                if "ok" in result:
                    complete(t, stage, result)
                save(t)
            if "ok" in result:
                return
            delay = 3
        except (OSError, ValueError, subprocess.SubprocessError) as e:
            with LOCK:
                t = load(key)
                if not t["active"] or t["active"]["id"] != jid:
                    return
                t["active"]["phase"] = "Reconnecting · " + str(e)[:180]
                save(t)
            delay = min(30, delay * 2)
        time.sleep(delay)


def spawn(key, job, received=None):
    if job["request"].get("transport") == "rpc":
        threading.Thread(target=intake_turn, args=(key, job["id"], job["request"], received), daemon=True).start()
        return
    threading.Thread(target=monitor, args=(key, job["id"], job["request"]), daemon=True).start()


def purge_files(marker, link=None):
    # The marker is the persisted job. A second purge after a crash is harmless.
    delay = 2
    while True:
        try:
            if link:
                link.close()
                try:
                    link.process.wait(timeout=30)
                except subprocess.TimeoutExpired:
                    # This session was idle at admission. Retire a stuck local SSH client.
                    link.process.terminate()
                    link.process.wait(timeout=10)
                link = None
            remote("purge", marker.stem, timeout=600)
            marker.unlink(missing_ok=True)
            return
        except (OSError, ValueError, subprocess.SubprocessError) as exc:
            logging.warning("Session cleanup %s: %s; retry in %ss", marker.stem, exc, delay)
            time.sleep(delay)
            delay = min(300, delay * 2)


def start_cleanup(marker, link=None):
    threading.Thread(target=purge_files, args=(marker, link), daemon=True).start()


@contextmanager
def file_change(key, name, operation, total=0):
    if (not name or name.startswith(".") or Path(name).name != name or name.upper() == "DATA_DESC.MD"
            or len(name.encode()) > 240 or any(ord(c) < 32 for c in name)):
        raise ValueError("This file name is invalid or reserved by the experiment runner.")
    with LOCK:
        t = load(key)
        if t.get("deleting") or t["active"] or ".edit" in UPLOADS.get(key,{}) or name in UPLOADS.get(key, {}):
            raise ValueError("A file or task is being processed.")
        exists = any(f["name"] == name for f in t["files"])
        if operation == "upload" and exists:
            raise ValueError("A file with this name already exists.")
        if operation == "delete" and not exists:
            raise ValueError("This attachment is no longer part of the task.")
        UPLOADS.setdefault(key, {})[name] = {"state": operation, "total": total, "received": 0}
    try:
        yield
    finally:
        with LOCK:
            del UPLOADS[key][name]
            if not UPLOADS[key]:
                del UPLOADS[key]


def stream_upload(key, name, length, source, command, header=b""):
    # Read the SSH acknowledgements concurrently so a full pipe cannot stall the sender.
    with tempfile.TemporaryFile() as errors, subprocess.Popen(
        command, stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=errors
    ) as worker:
        def acknowledgements():
            for line in worker.stdout:
                count = line.strip()
                if count.isdigit():
                    with LOCK:
                        UPLOADS[key][name]["received"] = min(int(count), length)

        reader = threading.Thread(target=acknowledgements)
        reader.start()
        try:
            worker.stdin.write(header)
            remaining = length
            while remaining:
                block = source.read(min(64 * 1024, remaining))
                if not block:
                    raise ValueError("Upload interrupted")
                worker.stdin.write(block)
                remaining -= len(block)
            worker.stdin.close()
            worker.wait()
        except BrokenPipeError:
            worker.wait()
        finally:
            if worker.poll() is None:
                worker.kill()
                worker.wait()
            reader.join()
        if worker.returncode:
            errors.seek(0)
            raise ValueError(errors.read().decode(errors="replace")[-1200:] or "Upload to the compute server failed")


def invalidate_handoff(t):
    t.pop("summary", None)
    t.pop("final_brief", None)
    t["blockers"] = ["Files have changed. Review them in Data."]
    t["ready"] = False


class Handler(SimpleHTTPRequestHandler):
    def __init__(self, *args, **kwargs):
        super().__init__(*args, directory=str(BASE / "static"), **kwargs)

    def reply(self, value, status=200):
        if isinstance(value,dict) and "messages" in value and "runs" in value:
            value = task_view(value)
        body = json.dumps(value, ensure_ascii=False).encode()
        self.send_response(status)
        self.send_header("Content-Type", "application/json; charset=utf-8")
        self.send_header("Cache-Control", "no-store")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def local(self):
        host = self.headers.get("Host")
        return host in {f"localhost:{PORT}", f"127.0.0.1:{PORT}"} and self.headers.get("Origin") in {None, "http://" + host}

    def do_GET(self):
        if not self.local():
            return self.send_error(403)
        u = urlparse(self.path)
        if u.path == "/api/models":
            try:
                return self.reply(available_models())
            except (OSError,ValueError,subprocess.SubprocessError):
                return self.reply({"error":"Cannot load models from the compute server right now."},503)
        progress = re.fullmatch(r"/api/tasks/([a-f0-9]{32})/upload-progress", u.path)
        if progress:
            with LOCK:
                values = {n: dict(op) for n, op in UPLOADS.get(progress[1], {}).items()}
            return self.reply(values)
        if u.path == "/api/tasks":
            with LOCK:
                tasks = [json.loads(p.read_text()) for p in sorted(STATE.glob("*.json"), key=lambda p:p.stat().st_mtime, reverse=True)]
                tasks.sort(key=lambda t: t.get("pinned", 0), reverse=True)
                return self.reply([{k:t.get(k) for k in ("id","title","active","pinned","deleting")} for t in tasks])
        artifact = re.fullmatch(r"/api/tasks/([a-f0-9]{32})/artifacts/([a-f0-9]{32})/(v[1-9][0-9]*)",u.path)
        if artifact:
            key,jid,version=artifact.groups()
            try:
                with LOCK:
                    run=find_run(load(key),jid)
                    if not any(v["name"]==version for v in run["rounds"]):
                        return self.send_error(404)
                    dest=scoped(key,run.get("file_scope"))
                name=parse_qs(u.query).get("file",[""])[0]
                if not name:
                    return self.reply(json.loads(remote("artifact-list",dest,jid,version)))
                from urllib.parse import quote
                with tempfile.TemporaryFile() as tmp:
                    proc=subprocess.run(worker_command("artifact-file",dest,jid,version,name),stdout=tmp,stderr=subprocess.PIPE)
                    if proc.returncode:
                        return self.send_error(404)
                    self.send_response(200)
                    self.send_header("Content-Type","application/octet-stream")
                    self.send_header("Content-Disposition","attachment; filename*=UTF-8''"+quote(Path(name).name,safe=""))
                    self.send_header("Content-Length",str(tmp.tell()))
                    self.end_headers()
                    tmp.seek(0)
                    shutil.copyfileobj(tmp,self.wfile)
                return
            except (ValueError,OSError,subprocess.SubprocessError) as exc:
                return self.reply({"error":str(exc)},400)
        match = re.fullmatch(r"/api/tasks/([a-f0-9]{32})(?:/download/([a-f0-9]{32})/(v[1-9][0-9]*))?", u.path)
        if match:
            key, job, version = match.groups()
            try:
                with LOCK:
                    task = load(key)
                    task["file_changes"] = {n: op["state"] for n, op in UPLOADS.get(key, {}).items()}
                    task["upload_progress"] = {n: dict(op) for n, op in UPLOADS.get(key, {}).items()}
                if not job:
                    return self.reply(task)
                if not any(r["id"] == job and any(v["name"] == version for v in r["rounds"]) for r in task["runs"]):
                    return self.send_error(404)
                with tempfile.TemporaryFile() as bundle:
                    res = subprocess.run(worker_command("download",scoped(key,next(r for r in task["runs"] if r["id"]==job).get("file_scope")),job,version), stdout=bundle, stderr=subprocess.PIPE)
                    if res.returncode:
                        return self.send_error(502)
                    self.send_response(200)
                    self.send_header("Content-Type","application/gzip")
                    self.send_header("Content-Disposition",f'attachment; filename="{version}.tar.gz"')
                    self.send_header("Content-Length",str(bundle.tell()))
                    self.end_headers()
                    bundle.seek(0)
                    shutil.copyfileobj(bundle,self.wfile)
            except FileNotFoundError:
                self.send_error(404)
            return
        super().do_GET()

    def do_DELETE(self):
        if not self.local():
            return self.send_error(403)
        u = urlparse(self.path)
        attachment = re.fullmatch(r"/api/tasks/([a-f0-9]{32})/file", u.path)
        if attachment:
            key = attachment[1]
            query = parse_qs(u.query)
            name = query.get("name", [""])[0]
            try:
                with file_change(key, name, "delete"):
                    with LOCK:
                        t = load(key)
                        item = next(f for f in t["files"] if f["name"] == name)
                        if item.get("id", "") != query.get("id", [""])[0]:
                            raise ValueError("Attachments have changed. Refresh and try again.")
                    remote("remove-file", scoped(key,t.get("file_scope")), name)
                    with LOCK:
                        t = load(key)
                        t["files"] = [f for f in t["files"] if f["name"] != name]
                        invalidate_handoff(t)
                        save(t)
                return self.reply({"ok": True})
            except (ValueError, OSError, subprocess.SubprocessError) as e:
                return self.reply({"error": str(e)}, 409)
        match = re.fullmatch(r"/api/tasks/([a-f0-9]{32})/purge", urlparse(self.path).path)
        if not match:
            return self.reply({"error":"Refresh the page and confirm permanent deletion."}, 400)
        key = match[1]
        marker = path(key).with_suffix(".purge")
        with LOCK:
            try:
                task = load(key)
            except FileNotFoundError:
                return self.reply({"ok": True}, 202 if marker.exists() else 200)
            if task["active"] or key in UPLOADS:
                return self.reply({"error":"This task is busy. Try again later."}, 409)
            try:
                # One local rename removes the visible session and durably queues cleanup.
                path(key).replace(marker)
            except OSError as exc:
                return self.reply({"error":"Could not save the deletion request. " + str(exc)}, 500)
            link = LINKS.pop(key, None)
        start_cleanup(marker, link)
        self.reply({"ok": True}, 202)

    def do_POST(self):
        self.received = time.monotonic()
        if not self.local():
            return self.send_error(403)
        try:
            self.mutate()
        except (KeyError, ValueError, OSError, subprocess.SubprocessError) as e:
            self.reply({"error": str(e)}, 400)

    def mutate(self):
        u = urlparse(self.path)
        length = int(self.headers.get("Content-Length", "0"))
        if length < 0:
            raise ValueError("Invalid request length")
        if u.path.endswith("/upload"):
            key = re.fullmatch(r"/api/tasks/([a-f0-9]{32})/upload", u.path)
            if not key:
                return self.send_error(404)
            key = key[1]
            name = parse_qs(u.query).get("name", [""])[0]
            with file_change(key, name, "upload", length):
                with LOCK:
                    dest=scoped(key, load(key).get("file_scope"))
                stream_upload(key,name,length,self.rfile,worker_command("upload",dest,name,length))
                with LOCK:
                    t = load(key)
                    item = {"name": name, "size": length, "id": uuid.uuid4().hex, "pending": True}
                    t["files"].append(item)
                    invalidate_handoff(t)
                    save(t)
            return self.reply({"ok": True, "file": item})
        edit = re.fullmatch(r"/api/tasks/([a-f0-9]{32})/edit", u.path)
        if edit and self.headers.get_content_type() == "application/octet-stream":
            return self.edit_attachments(edit[1],u,length)
        if length > 200000:
            raise ValueError("Input too long")
        body = json.loads(self.rfile.read(length) or b"{}")
        if not isinstance(body,dict):
            raise ValueError("Expected a JSON object")
        validate_model(body)
        return self.dispatch(u,body)

    def edit_attachments(self,key,u,length):
        # One bounded JSON line followed by the new file bodies in manifest order.
        line = self.rfile.readline(min(length,200001))
        if not line.endswith(b"\n") or len(line)>200000:
            raise ValueError("Edit request is too large or incomplete.")
        body=json.loads(line)
        if not isinstance(body,dict) or not isinstance(body.get("text"),str) or not body["text"].strip():
            raise ValueError("Enter a message.")
        validate_model(body)
        with LOCK:
            t=load(key)
            if t.get("deleting") or t["active"] or key in UPLOADS or body.get("branch")!=t.get("branch","main"):
                raise ValueError("The task has changed. Try again.")
            msgs=t["messages"]["data"]
            idx=next((i for i,m in enumerate(msgs) if m["id"]==body.get("message") and m["role"]=="user"),None)
            if idx is None:
                raise ValueError("Could not find the message to edit.")
            current={f["name"]:f for f in t["files"]}
            old=set(msgs[idx].get("files",[]))
            prior={n for m in msgs[:idx] for n in m.get("files",[])}
            later={n for m in msgs[idx+1:] for n in m.get("files",[])}
            keep={n:dict(f) for n,f in current.items() if n in prior or
                  (n not in old|later and not f.get("pending"))}
            manifest=[{"name":n} for n in keep]
            names=[]
            total=0
            if not isinstance(body.get("attachments"),list):
                raise ValueError("Invalid attachment list")
            for entry in body["attachments"]:
                if not isinstance(entry,dict):
                    raise ValueError("Invalid attachment")
                n=entry.get("name")
                if not isinstance(n,str) or not n or n.startswith(".") or Path(n).name!=n or n.upper()=="DATA_DESC.MD" or len(n.encode())>240 or any(ord(c)<32 for c in n) or n in names:
                    raise ValueError("Duplicate or invalid attachment name")
                names.append(n)
                if "size" in entry:
                    size=entry["size"]
                    if type(size)!=int or size<0 or n in keep:
                        raise ValueError("Invalid attachment size or name already used by another message.")
                    total+=size
                    keep[n]=dict(name=n,size=size,id=uuid.uuid4().hex)
                    manifest.append({"name":n,"upload":size})
                else:
                    if n not in old or n not in current or entry.get("id","")!=current[n].get("id",""):
                        raise ValueError(f"Attachment changed. Select it again. {n}")
                    if n not in keep:
                        manifest.append({"name":n})
                        keep[n]=dict(current[n])
            if len(line)+total!=length:
                raise ValueError("Attachment size mismatch")
            reservation={".edit":{"state":"upload","received":0,"total":total}}
            UPLOADS[key]=reservation
            dest=scoped(key,t.get("file_scope"))
        scope=uuid.uuid4().hex
        try:
            stream_upload(key,".edit",total,self.rfile,worker_command("prepare-edit",dest,scope),
                          json.dumps(manifest).encode()+b"\n")
            with LOCK:
                del UPLOADS[key]
                return self.dispatch(u,body,prepared=(scope,list(keep.values()),names))
        finally:
            with LOCK:
                if UPLOADS.get(key) is reservation:
                    del UPLOADS[key]

    def dispatch(self,u,body,prepared=None):
        lookup = re.fullmatch(r"/api/tasks/([a-f0-9]{32})/experiment-plan", u.path)
        if lookup:
            key = lookup[1]
            with LOCK:
                run = find_run(load(key), body.get("run"))
                info = recovery_info(run)
                if run["status"] != "Failed" or not info or not info.get("lookup"):
                    return self.reply({"ok":True})
                dest = scoped(key, run.get("file_scope"))
            plan = json.loads(remote("round-plan", dest, info["job"], timeout=15))
            with LOCK:
                t = load(key)
                run = find_run(t, body["run"])
                if run["status"] == "Failed" and recovery_info(run) == info:
                    last_request(run)["plan"] = plan
                    save(t)
            return self.reply({"ok":True})
        previous = re.fullmatch(r"/api/tasks/([a-f0-9]{32})/session-model",u.path)
        if previous:
            with LOCK:
                t=load(previous[1])
                stage=body.get("stage")
                if stage=="data":
                    scope=t.get("file_scope")
                    session=t.get("rpc_session",t.get("branch","main"))
                    if session!=body.get("session"):
                        raise ValueError("The data session has changed.")
                elif stage=="experiment":
                    run=find_run(t,body.get("run"))
                    scope,session=run.get("file_scope"),run["id"]
                else:
                    raise ValueError("Invalid stage")
            model=json.loads(remote("session-model",scoped(t["id"],scope),stage,session))
            return self.reply({"model":model})
        selection = re.fullmatch(r"/api/tasks/([a-f0-9]{32})/model",u.path)
        if selection:
            model=body.get("model")
            if model not in available_models()["models"]:
                raise ValueError("This pi model is unavailable. Refresh the list.")
            with LOCK:
                t=load(selection[1])
                if t.get("deleting") or t["active"]:
                    return self.reply({"error":"Wait for the current operation to finish before switching models."},409)
                stage=body.get("stage")
                if stage not in ("experiment","data"):
                    raise ValueError("Invalid stage")
                if stage=="experiment" and body.get("run"):
                    find_run(t,body["run"])["model"]=model
                else:
                    t.setdefault("models",{})[stage]=model
                save(t)
                return self.reply(t)
        history = re.fullmatch(r"/api/tasks/([a-f0-9]{32})/history/([a-f0-9]{32})", u.path)
        if history:
            key, jid = history.groups()
            with LOCK:
                r = next((r for r in load(key)["runs"] if r["id"] == jid), None)
                if not r or r["status"] == "Running":
                    raise ValueError("This run has not been archived yet.")
                if "versions" in r and "events" in r:
                    return self.reply({"ok":True})
            update = json.loads(remote("history", scoped(key,r.get("file_scope")), jid))
            with LOCK:
                t = load(key)
                r=find_run(t,jid)
                merge_events(r,update)
                r["versions"]=update.get("versions") or r["rounds"]
                r["resumable"]=update.get("resumable",False)
                queue_targets(t,r)
                for v in r["rounds"]:
                    queue_analysis(t,r,v["name"])
                save(t)
            return self.reply({"ok":True})
        with LOCK:
            if u.path == "/api/tasks":
                title = str(body.get("title","")).strip()[:100] or "Untitled task"
                t = dict(id=uuid.uuid4().hex,title=title,files=[],brief="",ready=False,draft="",active=None,
                         messages={"data":[],"experiment":[]},runs=[])
                save(t)
                return self.reply(t,201)
            m = re.fullmatch(r"/api/tasks/([a-f0-9]{32})/(draft|data|recheck|confirm|experiment|rename|pin|warm|retry|edit|version|stop|experiment-turn|experiment-retry|experiment-resume|experiment-stop|analyze)", u.path)
            if not m:
                return self.send_error(404)
            key, action = m.groups()
            t = load(key)
            if t.get("deleting"):
                raise ValueError("Task deletion is pending.")
            if action in ("retry","edit","version","stop") and body.get("branch") != t.get("branch","main"):
                raise ValueError("The current branch has changed. Refresh and try again.")
            if action=="analyze":
                run=find_run(t,body.get("run"))
                if body.get("targets") is True:
                    queue_targets(t,run,retry=True)
                    save(t)
                    return self.reply(t,202)
                name=body.get("version")
                if name not in [v["name"] for v in run["rounds"]]:
                    raise ValueError("This version has not been evaluated yet.")
                queue_analysis(t,run,name,retry=True)
                save(t)
                return self.reply(t,202)
            if action=="experiment-stop":
                job=t.get("active")
                if not job or job["id"]!=body.get("job") or job["request"]["kind"]!="experiment":
                    raise ValueError("The experiment has already ended.")
                job["stopping"]=True
                save(t)
                # Monitor also retries this durable request after a disconnect.
                dest=scoped(key,job["request"].get("file_scope"))
                threading.Thread(target=remote,args=("stop-experiment",dest,job["id"]),daemon=True).start()
                return self.reply(t,202)
            if action in ("experiment-retry", "experiment-resume"):
                if t["active"] or key in UPLOADS:
                    return self.reply({"error":"Wait for the current operation to finish."},409)
                if action == "experiment-resume":
                    resume_experiment(t, body)
                else:
                    retry_experiment(t, body)
                save(t)
                spawn(key,t["active"])
                return self.reply(t,202)
            if action=="experiment-turn":
                if t["active"] or key in UPLOADS:
                    return self.reply({"error":"Wait for the current operation to finish."},409)
                run=find_run(t,body.get("run"))
                if not run.get("resumable") or run["status"]=="Running":
                    raise ValueError("This experiment has no pi session to resume yet.")
                text=body.get("text")
                auto_turn="rounds" not in body
                rounds=body.get("rounds",0)
                parent=body.get("parent")
                if not isinstance(text,str) or not text.strip() or type(rounds)!=int or not 0<=rounds<=100:
                    raise ValueError("Enter a message and select the number of rounds.")
                if parent and parent not in [v["name"] for v in run["rounds"]]:
                    raise ValueError("Referenced version not found")
                if "model" in body:
                    run["model"]=body["model"]
                req=dict(kind="experiment",run_id=run["id"],file_scope=run.get("file_scope",""),
                         text=text.strip(),rounds=rounds,parent=parent,auto_turn=auto_turn,model=run.get("model"))
                jid=uuid.uuid4().hex
                run["status"]="Running"
                run["count"]+=rounds
                if "dialogue" not in run:
                    old_pi=[m for m in t["messages"]["experiment"] if m["role"]=="pi"]
                    idx=t["runs"].index(run)
                    run["dialogue"]=[old_pi[idx]] if idx<len(old_pi) else []
                run["dialogue"].append(dict(role="user",text=text.strip(),parent=parent,rounds=rounds,job=jid))
                t["active"]=dict(id=jid,request=req,since=time.time(),phase="Resuming the experiment agent")
                save(t)
                spawn(key,t["active"])
                return self.reply(t,202)
            if action == "stop":
                job=t.get("active")
                if not job or job["id"]!=body.get("job") or job["request"].get("transport")!="rpc":
                    raise ValueError("The data agent has already finished responding.")
                if not job.get("stopping"):
                    job["stopping"]=True
                    save(t)
                    threading.Thread(target=stop_turn,args=(key,job["id"]),daemon=True).start()
                return self.reply(t,202)
            if action == "warm":
                if t["active"] and t["active"]["request"].get("transport") != "rpc":
                    return self.reply({"ready":False})
                link = link_for(key,t.get("file_scope",""))
                return self.reply({"ready":link.ready.is_set() and not link.closed})
            if action == "rename":
                title = body.get("title")
                if not isinstance(title,str) or not 1 <= len(title.strip()) <= 100:
                    raise ValueError("Use 1 to 100 characters for the task name.")
                t["title"] = title.strip()
                t["named"] = True
                save(t)
                return self.reply(t)
            if action == "pin":
                if type(body.get("pinned")) is not bool:
                    raise ValueError("Invalid pin setting")
                t["pinned"] = time.time() if body["pinned"] else 0
                save(t)
                return self.reply(t)
            if action == "draft":
                t["draft"] = str(body["text"])
                save(t)
                return self.reply({"ok":True})
            if action == "confirm":
                if (key in UPLOADS or not t["ready"] or not t["files"]
                        or not (t.get("intake") or {}).get("evaluation")):
                    raise ValueError("Finish reviewing the data first.")
                if not ((body.get("revision") and body["revision"] == t.get("brief_revision"))
                        or body.get("brief") == t["brief"]):
                    raise ValueError("The task description has changed. Review the latest version.")
                summary = t.get("summary") or {}
                if summary.get("state") == "failed" and not body.get("retry"):
                    return self.reply({"error":summary["error"]}, 409)
                start_summary(t)
                summary = t["summary"]
                summary["accepted"] = True
                if summary["state"] == "ready":
                    t["final_brief"] = summary["text"]
                save(t)
                return self.reply({"accepted":True, "final_brief":t.get("final_brief")},
                                  200 if t.get("final_brief") else 202)
            if t["active"] or key in UPLOADS or (action == "experiment" and not t["files"]):
                raise ValueError("Finish uploading and wait for the current operation to complete.")
            if action == "version":
                branch=body.get("target")
                if branch not in t.get("branches",{}):
                    raise ValueError("Unknown version")
                restore_branch(t,branch)
                save(t)
                return self.reply(t)
            source = {}
            operation = action
            if action in ("retry","edit"):
                source, again = fork_turn(t,action,body)
                if prepared:
                    t["file_scope"],t["files"],body["files"]=prepared
                else:
                    body["files"] = source.get("files",[])
                if action=="retry":
                    body["text"] = source.get("text","")
                action = "recheck" if again else "data"
            recheck = action == "recheck" or (action == "data" and body.get("text") == LEGACY_RECHECK)
            if recheck:
                action = "data"
            req = {"kind":action,"file_scope":t.get("file_scope","")}
            if "model" in body:
                t.setdefault("models",{})[action]=body["model"]
            req["model"]=t.get("models",{}).get(action)
            jid = uuid.uuid4().hex
            if action == "data":
                text = "Check whether the task is ready using the user statements and verified uploads. Flag only missing mandatory information." if recheck else str(body["text"]).strip()
                if not text:
                    raise ValueError("Describe your task.")
                originals = [m["text"] for m in t["messages"]["data"]
                             if m["role"] == "user" and m["text"] != LEGACY_RECHECK]
                if not recheck:
                    originals.append(text)
                req.update(text=text, source_messages=originals, transport="rpc", recheck=recheck, language="en")
                req["session"] = t.get("rpc_session", t.get("branch","main"))
                if t.pop("resume_context",False):
                    t["rpc_session"] = req["session"] = uuid.uuid4().hex
                    req["dialogue"] = [{"role":m["role"],"text":m["text"]} for m in t["messages"]["data"] if not m.get("stopped")]
                req["previous_brief"] = t.get("brief","")
                if not t.get("named") and not t["messages"]["data"] and t["title"] == "New task":
                    t["title"] = text.splitlines()[0][:32]
                t["draft"] = ""
                t.pop("summary", None)
                t.pop("final_brief", None)
                t["ready"] = False
            else:
                if not t["ready"] or not (t.get("intake") or {}).get("evaluation"):
                    raise ValueError("In Data, confirm the prediction target, inputs, outputs, metrics and split first.")
                rounds = int(body["rounds"])
                if not 1 <= rounds <= 100:
                    raise ValueError("Select 1–100 rounds.")
                if (("revision" in body and body["revision"] != t.get("brief_revision"))
                        or ("final_brief" in body and body["final_brief"] != t.get("final_brief"))):
                    raise ValueError("The task description has changed. Review it in Experiments.")
                summary = t.get("summary") or {}
                if summary.get("state") != "ready" or not summary.get("accepted") or not t.get("final_brief"):
                    raise ValueError("Wait for the final task description in Experiments and confirm the current version.")
                req.update(rounds=rounds, brief=t["final_brief"])
                register_experiment(t, jid, req)
            if action == "data":
                message = {"role":"user","text":text}
                names = {f["name"] for f in t["files"]}
                message["id"] = source["id"] if operation=="retry" and not recheck else uuid.uuid4().hex
                message["files"] = [n for n in body.get("files",[]) if isinstance(n,str) and n in names]
            if action == "data" and not recheck:
                for item in t["files"]:
                    if item["name"] in message["files"]:
                        item.pop("pending", None)
                t["messages"][action].append(message)
            t["active"] = dict(id=jid,request=req,since=time.time(),phase="Connecting to the compute server")
            save(t)
            warm = action == "data" and key in LINKS and LINKS[key].ready.is_set() and not LINKS[key].closed
            spawn(key,t["active"],self.received)
            if warm:
                # Return an actual pi acknowledgement on a warm request; never hold up a cold request.
                def accepted():
                    current = load(key)["active"]
                    return not current or current["id"] != jid or "ack_ms" in current
                ACK.wait_for(accepted, timeout=0.4)
                t = load(key)
            self.reply(t,202)


UPLOADS = {}
if __name__ == "__main__":
    httpd = ThreadingHTTPServer(("127.0.0.1",PORT), Handler)
    available_models(warm=True)
    for marker in STATE.glob("*.purge"):
        start_cleanup(marker)
    for p in STATE.glob("*.json"):
        t = json.loads(p.read_text())
        if t.get("deleting") and not t["active"]:
            # Resume deletions accepted by older releases.
            marker = p.with_suffix(".purge")
            p.replace(marker)
            start_cleanup(marker)
        elif t["active"]:
            if t["active"].get("stopping") and t["active"]["request"]["kind"]=="data":
                threading.Thread(target=stop_turn,args=(t["id"],t["active"]["id"]),daemon=True).start()
            else:
                spawn(t["id"],t["active"])
        elif t["ready"] and (t.get("summary") or {}).get("state") == "pending":
            with LOCK:
                start_summary(t, resume=True)
        with LOCK:
            latest=load(t["id"]) if path(t["id"]).exists() else {}
            for run in latest.get("runs",[]):
                changed=queue_targets(latest,run)
                for name,entry in list(run.get("analysis",{}).items()):
                    if entry.get("state") in ("pending","failed"):
                        queue_analysis(latest,run,name)
                        changed=True
                if changed:
                    save(latest)
    httpd.serve_forever()
