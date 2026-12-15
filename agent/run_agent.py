#!/usr/bin/env python3
"""Launch one native pi session and display its completed test evaluations."""
import argparse
import ctypes
import fcntl
import json
import math
import os
import queue
import shutil
import subprocess
import sys
import tempfile
import threading
import time
import re
import uuid
from pathlib import Path


# Physical nvidia-smi indices, independent of CUDA's enumeration order.
def gpu_indices(value):
    if not re.fullmatch(r"[0-9]+(?:,[0-9]+)*", value):
        raise ValueError("Expected comma-separated GPU indices, e.g. 0,1")
    indices = tuple(map(int, value.split(",")))
    if len(indices) != len(set(indices)) or len(indices) > 2:
        raise ValueError("Select one or two different GPUs")
    return indices


EXPERIMENT_GPUS = gpu_indices(os.environ.get("DSAGENT_GPUS", "0"))
GPU_LOCKS = Path("/tmp") / f"dsagent-gpus-{os.getuid()}"
RETRY_INTERVAL = 10
RETRY_WINDOW = 300


def experiment_devices():
    driver = ctypes.CDLL("libcuda.so.1")
    count = ctypes.c_int()
    if driver.cuInit(0) or driver.cuDeviceGetCount(ctypes.byref(count)) or not count.value:
        sys.exit("No CUDA device is available to this experiment.")

    # Ask CUDA itself to resolve inherited ordinal or UUID masks before narrowing them.
    devices = []
    for ordinal in range(count.value):
        device = ctypes.c_int()
        raw = (ctypes.c_ubyte * 16)()
        if driver.cuDeviceGet(ctypes.byref(device), ordinal) or driver.cuDeviceGetUuid(ctypes.byref(raw), device):
            sys.exit("Cannot identify the GPUs available to this experiment.")
        devices.append("GPU-" + str(uuid.UUID(bytes=bytes(raw))))

    result = subprocess.run(["nvidia-smi", "--query-gpu=index,uuid,memory.free",
                             "--format=csv,noheader,nounits"], capture_output=True, text=True, check=True)
    allowed = []
    for row in result.stdout.splitlines():
        index, gpu, memory = map(str.strip, row.split(","))
        if int(index) in EXPERIMENT_GPUS and gpu in devices:
            allowed.append((int(index), gpu, int(memory) if memory.isdigit() else 0))
    if not allowed:
        sys.exit(f"No permitted GPU is CUDA-visible (nvidia-smi indices {EXPERIMENT_GPUS}).")
    return sorted(allowed, key=lambda device: device[2], reverse=True)


def gpu_device(gpu):
    # The driver minor number need not equal the CUDA or nvidia-smi ordinal.
    for info in Path("/proc/driver/nvidia/gpus").glob("*/information"):
        fields = dict(line.split(":", 1) for line in info.read_text().splitlines() if ":" in line)
        if fields.get("GPU UUID", "").strip() == gpu:
            device = Path(f"/dev/nvidia{int(fields['Device Minor'])}")
            break
    else:
        sys.exit(f"Cannot identify the device node for {gpu}; refusing unisolated training.")
    if not device.is_char_device():
        sys.exit(f"GPU isolation requires {device}; refusing unisolated training.")
    return device


def pi_command(command, gpu, settings, protected=()):
    """Scope pi's retry policy and visible GPU to this process and its children."""
    bwrap = shutil.which("bwrap")
    if not bwrap:
        sys.exit("Experiment isolation requires bubblewrap.")
    agent = Path(os.environ.get("PI_CODING_AGENT_DIR") or "~/.pi/agent").expanduser().resolve()
    path = agent / "settings.json"
    config = json.loads(path.read_text()) if path.is_file() else {}
    retry = config.setdefault("retry", {})
    # pi owns continuation, including omission of the failed response from context.
    # Disable a second layer of HTTP retries and cap pi's exponential backoff.
    retry.update(enabled=True, maxRetries=math.ceil(RETRY_WINDOW / RETRY_INTERVAL) + 1,
                 baseDelayMs=RETRY_INTERVAL * 1000, maxAgentDelayMs=RETRY_INTERVAL * 1000)
    retry.setdefault("provider", {})["maxRetries"] = 0
    settings.write(json.dumps(config).encode())
    settings.seek(0)
    args = [bwrap, "--die-with-parent", "--unshare-pid", "--dev-bind", "/", "/",
            "--proc", "/proc", "--dev", "/dev", "--dev-bind", "/dev/shm", "/dev/shm",
            "--ro-bind-data", str(settings.fileno()), str(path)]
    # Include NVIDIA control and UVM nodes, never the other cards.
    if gpu:
        for node in [gpu_device(gpu), Path("/dev/nvidiactl"), *sorted(Path("/dev").glob("nvidia-*"))]:
            args.extend(["--dev-bind", str(node), str(node)])
    for path in protected:
        args.extend(["--ro-bind", str(path), str(path)])
    return [*args, "--", *command]


def try_lock(path):
    lock = path.open("a")
    try:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
    except BlockingIOError:
        lock.close()
        return None
    return lock


def queue_position(ticket):
    """Caller holds the queue lock. A dead waiter's file is unlocked, even after SIGKILL."""
    position = 1
    for path in sorted(GPU_LOCKS.glob("*.wait")):
        if path == ticket:
            return position
        stale = try_lock(path)
        if stale is None:
            position += 1
        else:
            with stale:
                path.unlink()
    raise RuntimeError("GPU queue ticket disappeared")


def report_gpu(job, **state):
    if job:
        tmp = job / "gpu.tmp"
        tmp.write_text(json.dumps(state))
        tmp.replace(job / "gpu.json")
    elif "position" in state:
        print(f"Waiting for a GPU, queue position {state['position']}", file=sys.stderr, flush=True)


def reserve_gpu(job=None):
    """Admit only the FIFO head, keeping the UUID lock through all rounds."""
    GPU_LOCKS.mkdir(mode=0o700, exist_ok=True)
    with (GPU_LOCKS / "queue.lock").open("a") as gate:
        fcntl.flock(gate, fcntl.LOCK_EX)
        ticket = GPU_LOCKS / f"{time.monotonic_ns():020d}-{os.getpid()}.wait"
        with ticket.open("x") as waiter:
            fcntl.flock(waiter, fcntl.LOCK_EX)
            fcntl.flock(gate, fcntl.LOCK_UN)
            previous = None
            try:
                devices = experiment_devices()
                while True:
                    fcntl.flock(gate, fcntl.LOCK_EX)
                    if job and (job / "stop-experiment").exists():
                        sys.exit(1)
                    position = queue_position(ticket)
                    if position == 1:
                        for index, gpu, _ in devices:
                            lease = try_lock(GPU_LOCKS / gpu)
                            if lease is not None:
                                report_gpu(job, index=index, uuid=gpu)
                                return gpu, lease
                    fcntl.flock(gate, fcntl.LOCK_UN)
                    if position != previous:
                        report_gpu(job, position=position)
                        previous = position
                    time.sleep(.4)
            finally:
                fcntl.flock(gate, fcntl.LOCK_EX)
                ticket.unlink(missing_ok=True)


def prepare_workspace(root, task, run, *, web=False):
    """Give pi one project root for both input discovery and round outputs."""
    data = run / "data" / task
    data.parent.mkdir()
    # GNU cp uses copy-on-write when the filesystem supports it, otherwise a private copy.
    if sys.platform.startswith("linux"):
        subprocess.run(["cp", "-RL", "--reflink=auto", "--", str(root / "data" / task), str(data)],
                       check=True)
    else:
        shutil.copytree(root / "data" / task, data)
    instructions = run / "agent" / "AGENT.MD"
    task_file = run / "task" / (task + ".MD")
    for path in (instructions, task_file):
        path.parent.mkdir()
        shutil.copy2(root / path.relative_to(run), path)
    description = data / "DATA_DESC.MD"
    if web and not description.exists():
        # The web handoff already combines both descriptions. Keep this compatibility
        # note inside the experiment copy, out of the intake agent's upload directory.
        description.write_text(f"The confirmed dataset and task description is in the attached {task}.MD.\n")
    return data, instructions, [task_file, description]


def pi_events(stream, events):
    """Drain pi's JSON stream without copying tool output into the public reply."""
    try:
        for line in stream:
            try:
                event = json.loads(line)
            except (ValueError, UnicodeError):
                continue
            if not isinstance(event, dict):
                continue
            kind = event.get("type")
            if kind == "message_end" and event.get("message", {}).get("role") == "assistant":
                events.put(event)
            elif kind in ("auto_retry_start", "auto_retry_end", "summarization_retry_scheduled",
                          "summarization_retry_finished"):
                events.put(event)
    finally:
        events.put(None)


class RetryWindow:
    """Time one uninterrupted sequence of native pi retries, never tool execution."""
    def __init__(self, job):
        self.path = job / "model-retry.json" if job else None
        self.deadline = None

    def start(self, event):
        # Some gateways label even a 401 response as "server_error", which
        # otherwise matches pi's transient-error pattern.
        error = event.get("errorMessage") or ""
        if re.match(r"^(?:HTTP\s+)?(?:401|403)\b", error, re.I) or re.search(r"\binvalid[_ ]api[_ ]key\b", error, re.I):
            sys.exit("Model API authentication or permission denied. Check the selected model and credentials.")
        if self.deadline is None:
            self.deadline = time.monotonic() + RETRY_WINDOW
        attempt = event.get("attempt", 1)
        if self.path:
            tmp = self.path.with_suffix(".tmp")
            tmp.write_text(json.dumps(dict(attempt=attempt, interval=RETRY_INTERVAL)))
            tmp.replace(self.path)
        else:
            print(f"Model API unavailable. Retry {attempt} in {RETRY_INTERVAL}s.", file=sys.stderr, flush=True)

    def reset(self):
        if self.path and self.deadline is not None:
            self.path.unlink(missing_ok=True)
        self.deadline = None

    def remaining(self):
        if self.deadline is None:
            return None
        return self.deadline - time.monotonic()


def run_pi(command, run, job, *, gpu=None, lease=None, observe=None, protected=()):
    """Run one pi process, enforcing a wall-clock limit on its native retries."""
    events = queue.SimpleQueue()
    retries = RetryWindow(job)
    env = dict(os.environ, CUDA_VISIBLE_DEVICES=gpu or "")
    last = {}
    with tempfile.TemporaryFile() as settings:
        isolated = pi_command(command, gpu, settings, protected)
        fds = (settings.fileno(),) + ((lease.fileno(),) if lease else ())
        with subprocess.Popen(isolated, cwd=run, stdin=subprocess.DEVNULL, stdout=subprocess.PIPE,
                              env=env, pass_fds=fds) as process:
            reader = threading.Thread(target=pi_events, args=(process.stdout, events), daemon=True)
            reader.start()
            try:
                while True:
                    if observe:
                        observe(False)
                    remaining = retries.remaining()
                    if remaining is not None and remaining <= 0:
                        if job:
                            (job / "model-timeout").touch()
                        sys.exit("Model API unavailable for 5 minutes. Completed rounds have been saved.")
                    try:
                        event = events.get(timeout=.5 if remaining is None else min(.5, remaining))
                    except queue.Empty:
                        continue
                    if event is None:
                        break
                    kind = event["type"]
                    if kind in ("auto_retry_start", "summarization_retry_scheduled"):
                        retries.start(event)
                    elif kind == "message_end":
                        last = event["message"]
                        if last.get("stopReason") != "error":
                            retries.reset()
                    else:
                        retries.reset()
                code = process.wait()
            finally:
                if process.poll() is None:
                    process.kill()
                process.wait()
                reader.join()
                retries.reset()
    if observe:
        observe(True)
    # pi's JSON mode reports provider errors as events even when the CLI exits 0.
    if last.get("stopReason") in ("error", "aborted", "length"):
        sys.exit(last.get("errorMessage") or f"Model response ended early: {last['stopReason']}")
    if code or not last:
        sys.exit(f"pi exited with status {code} without a complete reply; see {run}")
    return "\n".join(c["text"] for c in last.get("content", []) if c.get("type") == "text")


def conversation_turn(command, run, message, parent, job):
    """Let the same pi answer directly or request the existing training loop."""
    prompt = """Handle the user's next message in this experiment session. You can inspect the
existing artifacts with read-only tools. Answer questions, including hypothetical experiments,
directly in English. When the user asks you to actually conduct a new experiment,
delegate execution to the runner by replying with exactly DSAGENT_RUN N on one line. N is the
requested number of additional rounds (1 by default, up to 100). The runner will restore your
training tools and deliver the original message to this same session. For a changed evaluation
protocol, explain how to start a separate experiment. If intent is unclear ask for clarification."""
    if parent:
        prompt += f"\nReferenced version: {parent}."
    reply = run_pi([*command,"--no-extensions","--no-mcp","--tools","read,ls,find,grep",
                    "--",prompt+"\nUser message:\n"+message],run,job).strip()
    match = re.fullmatch(r"DSAGENT_RUN ([1-9][0-9]?|100)",reply)
    if match:
        return int(match[1])
    if not reply or reply.startswith("DSAGENT_RUN"):
        sys.exit("pi returned an invalid experiment request.")
    print(reply,flush=True)
    return 0


def observe_starts(run, timing, waiting):
    # A missing or malformed metrics file must never block timing other rounds.
    for folder in run.iterdir():
        if folder.name in waiting and folder.is_dir() and not folder.is_symlink():
            mark = timing / folder.name
            if not mark.exists():
                mark.touch(exist_ok=False)
            waiting.remove(folder.name)


def test_scores(path):
    raw = json.loads(path.read_text())["test"]
    if not isinstance(raw, dict):
        raise ValueError("expected a dictionary of test scores")
    # Per-fold arrays and other diagnostics can accompany the scalar scores.
    scores = {k: v for k, v in raw.items() if type(v) in (float, int) and math.isfinite(v)}
    if not scores:
        raise ValueError("expected at least one finite numeric test score")
    return scores


def prepare_recovery(run, job, first, last):
    """After GPU admission, preserve incomplete outputs and recheck scores on disk."""
    pending = []
    for i in range(first, last + 1):
        folder = run / f"v{i}"
        if folder.is_symlink():
            sys.exit(f"Cannot resume a symlinked round: {folder.name}")
        try:
            test_scores(folder / "metrics.json")
        except (FileNotFoundError, KeyError, TypeError, ValueError):
            pending.append(folder.name)
    archive = run / ".interrupted" / job.name
    for name in pending:
        for path in (run / name, run / ".round-times" / name, run / ".round-times" / (name+".state.json")):
            if path.exists():
                dest = archive / path.relative_to(run)
                dest.parent.mkdir(parents=True, exist_ok=True)
                path.rename(dest)
    return pending


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("task", help="Dataset name shared by data/<name> and task/<name>.MD")
    parser.add_argument("--rounds", type=int, default=3)
    parser.add_argument("--model", help="Optional pi model override")
    parser.add_argument("--provider", help="Provider of the selected pi model")
    parser.add_argument("--auto-turn", action="store_true", help="Respond or continue in the resumed session")
    parser.add_argument("--recover-from", type=int, help="First round of an interrupted training request")
    parser.add_argument("--root", type=Path, default=Path(__file__).resolve().parents[1])
    parser.add_argument("--job-dir", type=Path, help="Web job directory for queue status and cancellation")
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--resume-run", type=Path, help="Existing experiment workspace to resume")
    mode.add_argument("--input-run", type=Path, help="Copy inputs only from a previous attempt into a fresh run")
    parser.add_argument("--instruction", help="Follow-up from the user")
    parser.add_argument("--parent", help="Selected model version")
    args = parser.parse_args()
    recovering = args.recover_from is not None
    if recovering and (not args.resume_run or not args.job_dir or args.auto_turn
                       or args.recover_from < 1 or not 1 <= args.rounds <= 100):
        parser.error("Recovery requires a saved experiment and its original round range")
    if args.auto_turn and (not args.resume_run or not args.instruction):
        parser.error("--auto-turn requires a session and a message")
    if args.rounds < (0 if args.resume_run else 1) or args.task in {"", ".", ".."} or Path(args.task).name != args.task:
        parser.error("provide a dataset name and a positive round count")

    root = args.root.resolve()
    parent = root / "runs" / args.task
    inputs = args.input_run.resolve() if args.input_run else root
    if args.input_run and inputs.parent != parent.resolve():
        parser.error("The original input workspace is unavailable.")
    data = inputs / "data" / args.task
    instructions = inputs / "agent" / "AGENT.MD"
    documents = [inputs / "task" / (args.task + ".MD")]
    if not args.job_dir:
        documents.append(data / "DATA_DESC.MD")
    if not args.resume_run:
        if not data.is_dir():
            parser.error(f"missing dataset: {data}")
        for path in [instructions, *documents]:
            if not path.is_file():
                parser.error(f"missing input: {path}")
    pi = shutil.which("pi")
    if not pi:
        parser.error("pi is missing from PATH")

    parent.mkdir(parents=True, exist_ok=True)
    if args.resume_run:
        run = args.resume_run.resolve()
        if run.parent != parent.resolve() or not (run / "pi.jsonl").is_file():
            parser.error("The experiment session is unavailable.")
        data = run / "data" / args.task
        instructions = run / "agent/AGENT.MD" if (run / "agent/AGENT.MD").is_file() else instructions
        already = [int(p.name[1:]) for p in run.iterdir() if re.fullmatch(r"v[1-9][0-9]*",p.name)]
        first = args.recover_from if recovering else max(already, default=0)+1
    else:
        run = Path(tempfile.mkdtemp(prefix="pi-", dir=parent))
        first = 1
    print(f"run={run}", flush=True)
    if not args.resume_run:
        gpu, lease = reserve_gpu(args.job_dir)
        data, instructions, documents = prepare_workspace(inputs, args.task, run, web=bool(args.job_dir))
        if args.input_run and args.job_dir:
            shutil.copyfile(args.job_dir / "brief.md", documents[0])
    command = [pi, "--mode", "json", "--session", str(run / "pi.jsonl"),
               "--append-system-prompt", str(instructions)]
    if args.provider:
        command += ["--provider",args.provider]
    if args.model:
        command += ["--model",args.model]
    if args.auto_turn:
        args.rounds = conversation_turn(command,run,args.instruction,args.parent,args.job_dir)
        if not args.rounds:
            return
    last = first+args.rounds-1
    if args.job_dir and args.rounds:
        # Persist pi's resolved plan even when the original --auto-turn supplied no count.
        tmp = args.job_dir / "round-plan.tmp"
        tmp.write_text(json.dumps(dict(first=first, last=last)))
        tmp.replace(args.job_dir / "round-plan.json")
    objective = f"Run exactly {args.rounds} NEW rounds, numbered v{first} through v{last} inclusive."
    protected = []
    pending = [f"v{i}" for i in range(first, last+1)]
    if recovering:
        gpu, lease = reserve_gpu(args.job_dir)
        pending = prepare_recovery(run, args.job_dir, first, last)
        if not pending:
            lease.close()
            print("All requested rounds have already been evaluated.", flush=True)
            return
        protected = [p for p in run.iterdir() if (re.fullmatch(r"v[1-9][0-9]*", p.name)
                     or p.name == ".interrupted") and p.is_dir() and not p.is_symlink()]
        objective = f"""The previous experiment was interrupted. Resume the same request, ending at v{last}.
Complete ONLY these missing rounds, in order: {', '.join(pending)}.
Do not repeat any evaluated round or add extra rounds. The original request is context only;
the list above supersedes its round count. Inspect .interrupted/ for saved partial work and reuse
compatible scripts and checkpoints when possible. Leave these backups intact."""
    prompt = f"""{objective}
Keep existing round directories immutable. Use only the assigned CUDA device (cuda:0).
Inherit CUDA_VISIBLE_DEVICES unchanged. Never set it to 0, unset it, or override it in code or shell commands.
Use the dataset in {data} and write each round into {run}/vN.
Create the version directory as the round starts. Use the SAME task, split, scale, metric definitions
and validation-only selection protocol for every version. If a follow-up needs a different evaluation
protocol, explain that it requires a new experiment rather than combining incomparable scores.
After evaluation, atomically write vN/metrics.json with "test" and, when measured, "validation"
metric dictionaries for the selected checkpoint. Report measured metrics only. Save code and checkpoints.
Keep unbuffered progress in the version directory for long commands. Finish after v{last}."""
    if args.parent:
        if not re.fullmatch(r"v[1-9][0-9]*",args.parent) or not (run/args.parent/"metrics.json").is_file():
            parser.error("Unknown parent version")
        prompt += f"\nOriginal reference: {args.parent}." if recovering else f"\nUse {args.parent} as the starting point of the first new round."
    if not args.rounds:
        prompt = "Answer the user's question in English about this experiment using its existing artifacts. This is a discussion turn; do not train or modify files."
    if not args.rounds and args.parent:
        prompt += f"\nThe user is referring to {args.parent}."
    if args.instruction:
        prompt += "\nUser message:\n" + args.instruction
    if args.job_dir:
        prompt += "\nWrite all user-facing updates, replies and reports in English, including in resumed sessions."
        prompt += ("\nIf the task explicitly defines testing performance using out-of-fold scores, "
                   "report that exact aggregate under test in metrics.json with a descriptive key, "
                   "and identify it as cross-validation in the report. Never score unlabeled rows.")
    if not args.rounds:
        command += ["--no-extensions","--no-mcp","--tools","read,ls,find,grep","--",prompt]
        print(run_pi(command,run,args.job_dir), flush=True)
        return
    if args.resume_run:
        if not recovering:
            gpu, lease = reserve_gpu(args.job_dir)
        command += ["--tools","read,bash,write,edit,ls,find,grep"]
        prompt += "\nThis is an execution turn. Your bash, write and edit tools are enabled for this turn. Use them now to run the experiment and verify its files before replying."
    attachments = [] if args.resume_run else ["@" + str(path) for path in documents]
    command += ["--", *attachments, prompt]

    # pi owns every round. This loop only observes finished score files.
    waiting = set(pending)
    timing = run / ".round-times"
    timing.mkdir(exist_ok=True)

    def observe(finished):
        if waiting:
            observe_starts(run, timing, waiting)
        while pending:
            path = run / pending[0] / "metrics.json"
            if not path.is_file():
                break
            try:
                scores = test_scores(path)
            except (KeyError, TypeError, ValueError) as error:
                if not finished:
                    break
                sys.exit(f"Invalid test results in {path}: {error}")
            print(f"[{pending.pop(0)}] test " + " ".join(f"{k}={v:.8g}" for k, v in scores.items()), flush=True)

    print(f"gpu={gpu} (cuda:0)", flush=True)
    with lease:
        reply = run_pi(command, run, args.job_dir, gpu=gpu, lease=lease, observe=observe, protected=protected)
    print(reply, flush=True)
    if pending:
        sys.exit(f"pi finished without {pending[0]}/metrics.json; see {run}")


if __name__ == "__main__":
    main()
