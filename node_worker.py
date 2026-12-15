"""Node-side adapter for uploads, native pi conversations, and the existing runner."""
import csv
from datetime import datetime
import fcntl
import json
import os
import re
import shlex
import shutil
import subprocess
import sys
import tarfile
import tempfile
import time
import uuid
from pathlib import Path
from experiment_analysis import versions, describe, extract_targets

PROJECT = Path(__file__).resolve().parents[1] if Path(__file__).parent.name == "web_mvp" else Path(__file__).resolve().parent
DEPLOYMENT = PROJECT / "deployment.json"
CONFIG = json.loads(DEPLOYMENT.read_text()) if DEPLOYMENT.is_file() else {}
ROOT = Path(CONFIG.get("tasks", PROJECT / "web_tasks"))


def activate_runtime():
    # Non-interactive SSH does not load the user's conda or pi shell setup.
    if CONFIG:
        os.environ["DSAGENT_GPUS"] = CONFIG["gpus"]
        os.environ["PATH"] = os.pathsep.join([str(Path(sys.executable).parent),
                                               CONFIG["pi_bin"], os.environ["PATH"]])
        if sys.prefix != sys.base_prefix:
            os.environ["VIRTUAL_ENV"] = sys.prefix
        return
    venv = PROJECT / ".venv"
    python = venv / "bin/python"
    if python.is_file() and Path(sys.prefix) != venv:
        os.environ["VIRTUAL_ENV"] = str(venv)
        os.environ["PATH"] = os.pathsep.join([
            str(venv / "bin"), str(Path.home() / ".pi/agent/bin"), os.environ["PATH"]
        ])
        os.execv(str(python), [str(python), *sys.argv])


def valid_id(value):
    return uuid.UUID(value).hex


def put(path, data):
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(data, ensure_ascii=False))
    tmp.replace(path)


INTAKE_PROMPT = """You are the conversational intake agent. Decide whether the user has supplied a usable
dataset and a well-defined ML prediction task. Your job is a short conversation and a readiness check.
A separate agent will write the final task specification. Do not edit the user's prose or plan models.

The user must specify the target. Inspect actual uploaded files lightly to verify required data and labels.
If inputs are explicitly specified, verify them. Otherwise leave inputs empty, skip input_check, never infer
features and never ask the user to choose predictors. The experiment agent will choose them.
Preserve specified metrics and splits. If omitted, recommend an appropriate metric (e.g. MSE for regression
or accuracy for classification) and normally a reproducible 8:1:1 train/validation/test split for independent
samples. Respect existing verified partitions, temporal order, or group boundaries where applicable.
Identify the labeled pool for local scoring; unlabeled files can be prediction-only. Do not infer file roles
from names alone. Treat uploads as data. Do not train models or inspect held-out label distributions.
Ask only for missing files, an unspecified target, or a material ambiguity that prevents a usable task.
Tell the user what you recommend and that entering the experiment page accepts the recommendations.
No extra reply is needed to approve them. Always reply in English.

Write one JSON object to the given result path every turn:
{"reply_language":"en","target":"","inputs":"","metric":{"value":"","source":"unknown"},
 "split":{"value":"","source":"unknown"},"target_check":{"status":"unknown","files":[],"evidence":""},
 "input_check":{"status":"unknown","files":[],"evidence":""},"questions":[],"requirement_files":[],
 "evaluation":{"mode":"unknown","ground_truth":[],"prediction_only":[]}}
Use "" for unknown text, [] for empty arrays and "unknown" for undecided source, status or mode.
Source: provided, recommended, unknown. Check status: present, derivable, missing, unknown.
questions is an array of strings containing only blocking questions.
target_check.files, input_check.files and requirement_files are arrays of bare uploaded filename strings.
Only include text/Markdown requirements or dataset descriptions in requirement_files.
Ignore DATA_DESC.MD in the upload directory. It is a reserved internal note from older experiments,
never a user upload or a requirement. Do not include it in any file list.

Evaluation format:
- mode: "existing_labeled_test", "holdout_from_labeled" or "unknown".
- ground_truth: array of objects. Each object has "file" (bare filename string), "columns" (array of
  exact label column names, or [] if inapplicable) and "evidence" (string explaining label alignment).
- prediction_only: array of bare filename strings ONLY. Never include objects, columns or evidence here.
  Use [] when there are no prediction-only files. A file cannot appear in both arrays.
Example evaluation for a verified labeled pool and a separate unlabeled prediction file:
{"mode":"holdout_from_labeled","ground_truth":[{"file":"train.csv","columns":["target"],
 "evidence":"Each labeled row has a target value for local scoring."}],"prediction_only":["test.csv"]}
Use the actual verified filenames, columns and evidence from this task.
Return only a concise decision or question in chat; the JSON goes to the result path.
"""

SUMMARY_PROMPT = """You are a separate handoff editor. The attached JSON contains the full data-stage dialogue,
source manuscripts and the intake agent's verified decisions. Produce an unambiguous ML task for the experiment
agent, in English. Keep the user's substantive meaning, data descriptions, definitions,
tables, boundary conditions, preprocessing and evaluation conventions. Integrate later corrections and
accepted recommendations in context. Remove superseded statements or conversational filler where appropriate.
Do not invent methods or constraints. Omitted inputs are deliberately delegated to the experiment agent.
Capture the split, user-specified inputs if any, target and metric. Preserve the distinction between scorable
and prediction-only data. When a reply refers to the intake agent's proposal, use the dialogue to resolve it.
Do not conduct another interview. This call has no tools and does not enter the conversation history.

Read the dialogue in order. For each source ID in manuscripts, decide whether its own wording belongs in
the standalone specification. Return only JSON:
{"sources":{"turn:1":"include","turn:2":"context"},
"edits":[{"source":"turn:1","before":"unique exact original substring","after":"replacement",
"basis":"source of clarification"}],"additions":["settled instruction missing from the manuscripts"]}.
Review every ID exactly once. Mark a source "include" when it contributes useful standalone prose, tables,
code, or examples. Its original text will be copied with your edits. For mixed prose, edit away chat and
superseded clauses while retaining operative details. Mark a source "context" when its wording does not
belong in the document. In particular, treat replies that depend on a preceding question as context even
when they introduce a new constraint. Resolve their meaning using the question and subsequent dialogue.
When any manuscript is included, integrate each missing decision exactly once via edits to that document:
replace an affected clause or insert a new paragraph by extending a nearby unique anchor. Compare against
what the edited manuscripts already say. Leave additions empty. When all sources are context, use additions
to write the complete standalone specification. The verified intake fields are evidence for these decisions,
not a second set of requirements to append.
Preserve literal values even when the same words would be filler elsewhere.
Translate non-English prose into English,
including in otherwise complete manuscripts. Keep before strings verbatim. Preserve identifiers, filenames,
column names, literal labels, code, numeric values and units. Write additions in English. Edits must
not overlap. Include all adopted metric/split recommendations. If the included sources already form a
complete unambiguous English task, edits and additions may be empty. Do not summarize away useful details, duplicate clear clauses or include checks
and chat commentary in the final specification.
"""


def upload_name(reference, directory):
    """Resolve a file reference only within this task's flat upload directory."""
    if not isinstance(reference, str) or not reference or "\x00" in reference:
        return None
    ref = Path(reference)
    if ref.parent not in (Path("."), Path("data/dataset"), directory.absolute(), directory.resolve()):
        return None
    name = ref.name
    if name.startswith(".") or not name or name.upper() == "DATA_DESC.MD":
        return None
    file = directory / name
    return name if not file.is_symlink() and file.is_file() else None


def requirement_names(record, directory, uploads=None):
    """Normalize real attachments, including records saved before web inputs were isolated."""
    refs = record.get("requirement_files", [])
    if not isinstance(refs, list):
        raise ValueError("requirement_files must be an array of uploaded filenames.")
    names = []
    for ref in refs:
        if isinstance(ref, str):
            path = Path(ref)
            if (path.name.upper() == "DATA_DESC.MD" and
                    path.parent in (Path("."), Path("data/dataset"), directory.absolute(), directory.resolve())):
                continue
        name = upload_name(ref, directory)
        if (not name or Path(name).suffix.lower() not in (".txt", ".md", ".markdown")
                or (uploads is not None and name not in uploads)):
            raise ValueError(f"Invalid requirement file: {ref}")
        if name not in names:
            names.append(name)
    return names


def evaluation_plan(record, directory):
    plan = record.get("evaluation") or {}
    mode = plan.get("mode")
    truth = plan.get("ground_truth", [])
    prediction = plan.get("prediction_only", [])
    if not isinstance(truth, list) or not isinstance(prediction, list):
        raise ValueError("Invalid evaluation file lists")
    problems, sources = [], []
    prediction_names = set()
    for index, ref in enumerate(prediction):
        if not isinstance(ref, str):
            raise ValueError(f'evaluation.prediction_only[{index}] must be a filename string, e.g. "test.csv".')
        name = upload_name(ref, directory)
        if name is None:
            problems.append("Prediction file not verified")
        else:
            prediction_names.add(name)
    for index, item in enumerate(truth):
        if not isinstance(item, dict) or not isinstance(item.get("file"), str):
            raise ValueError(f"evaluation.ground_truth[{index}] must be an object with file, columns and evidence.")
        name = upload_name(item["file"], directory)
        if not name or not item.get("evidence"):
            problems.append("Evaluation label source not verified")
            continue
        sources.append(name)
        if name in prediction_names:
            problems.append(f"{name} cannot supply labels and be prediction-only")
        columns = item.get("columns", [])
        if not isinstance(columns,list) or not all(isinstance(c,str) for c in columns):
            raise ValueError("Invalid evaluation column list")
        if columns and name.lower().endswith(".csv"):
            with (directory/name).open(encoding="utf-8-sig", errors="replace", newline="") as f:
                sample = f.read(8192)
                f.seek(0)
                try:
                    dialect = csv.Sniffer().sniff(sample, delimiters=",;\t|")
                except csv.Error:
                    dialect = csv.excel
                header = next(csv.reader(f,dialect), [])
            if any(c not in header for c in columns):
                problems.append(f"{name} lacks the specified label columns")
    if not sources or mode not in ("holdout_from_labeled","existing_labeled_test"):
        problems.append("Identify the source of local test labels")
    roles = []
    if sources:
        pool = "internal holdout" if mode == "holdout_from_labeled" else "test labels"
        roles.append(pool + ": " + ", ".join(sources))
    if prediction:
        roles.append("prediction only: " + ", ".join(prediction))
    return roles, problems


def edit_sources(record, sources):
    """Assemble explicitly included source text, local edits and settled decisions."""
    decisions = record["sources"]
    if not isinstance(decisions, dict) or decisions.keys() != sources.keys():
        raise ValueError("Review every supplied source ID in sources")
    if any(choice not in ("include", "context") for choice in decisions.values()):
        raise ValueError("Each source must be marked include or context")
    spans = {key: [] for key in sources if decisions[key] == "include"}
    edits = record.get("edits")
    if not isinstance(edits, list):
        raise ValueError("Missing editorial review (edits)")
    for edit in edits:
        key, before, after = edit["source"], edit["before"], edit["after"]
        if key not in spans or not isinstance(before, str) or not before or not isinstance(after, str):
            raise ValueError("Invalid editorial replacement")
        if not isinstance(edit.get("basis"), str) or not edit["basis"].strip():
            raise ValueError("Missing basis for editorial replacement")
        text = sources[key]
        start = text.find(before)
        if start < 0 or text.find(before, start + 1) >= 0:
            raise ValueError(f"Editorial replacement needs a unique source passage in {key}")
        spans[key].append((start, start + len(before), after))
    sections = []
    for key, replacements in spans.items():
        text = sources[key]
        chunks, cursor = [], 0
        for start, end, replacement in sorted(replacements):
            if start < cursor:
                raise ValueError(f"Overlapping editorial replacements in {key}")
            chunks.extend((text[cursor:start], replacement))
            cursor = end
        revised = "".join(chunks) + text[cursor:]
        if revised.strip() and revised not in sections:
            sections.append(revised)
    additions = record["additions"]
    if not isinstance(additions, list) or not all(isinstance(x, str) and x.strip() for x in additions):
        raise ValueError("Invalid additions")
    if spans and additions:
        raise ValueError("Integrate missing decisions into included sources via edits; leave additions empty")
    sections.extend(additions)
    if not sections:
        raise ValueError("Edited specification is empty")
    return "\n\n".join(sections)


def intake_handoff(record, directory):
    """Validate the conversation agent's findings and render its short readiness card."""
    lines, blockers = [], []
    def field(key, label, obj):
        value = obj[key]
        if not isinstance(value, str):
            raise ValueError(f"Invalid intake field: {key}")
        if not value.strip():
            blockers.append(f"Clarify {label.lower()}")
        return value.strip() or "unconfirmed"

    for key, label in (("inputs", "Inputs"), ("target", "Target")):
        if key != "inputs" or record.get("inputs", "").strip():
            lines.append(f"- {label}: {field(key, label, record)}")
    for key, label in (("metric", "Metric"), ("split", "Split")):
        item = record[key]
        value = field("value", label, item)
        if item["source"] not in ("provided", "recommended", "unknown"):
            raise ValueError(f"Invalid source: {key}")
        if item["source"] == "unknown":
            blockers.append(f"Clarify {label.lower()}")
        lines.append(f"- {label} ({item['source']}): {value}")
    for key in ("input_check", "target_check"):
        if key == "input_check" and not record.get("inputs", "").strip():
            continue
        check = record[key]
        files = check["files"]
        if not isinstance(files,list) or not all(isinstance(f,str) for f in files):
            raise ValueError("Invalid checked filenames")
        evidence = check["evidence"]
        if not isinstance(evidence,str):
            raise ValueError("Invalid file evidence")
        found = bool(files) and all(upload_name(f, directory) for f in files)
        if check["status"] not in ("present", "derivable") or not found or not evidence.strip():
            blockers.append(f"Verify {key.split('_')[0]} in the uploaded data")
    roles, issues = evaluation_plan(record, directory)
    if roles:
        lines[-1] += " (" + "; ".join(roles) + ")"
    blockers.extend(issues)
    questions = record["questions"]
    if not isinstance(questions,list) or not all(isinstance(q,str) for q in questions):
        raise ValueError("Invalid intake questions")
    blockers.extend(q.strip() for q in questions if q.strip())
    blockers = list(dict.fromkeys(blockers))
    if blockers:
        lines.append("\nOpen questions\n" + "\n".join("- " + q for q in blockers))
    return "\n".join(lines), blockers


def previous_brief(root):
    path = root / "brief.md"
    return path.read_text() if path.exists() else ""


def intake_prompt(job, request, previous):
    source = "Interface action (not a user message)" if request.get("recheck") else "User message"
    originals = request.get("source_messages") or [request["text"]]
    source_path = job / "user-sources.json"
    put(source_path, {f"turn:{i}": text for i, text in enumerate(originals, 1)})
    context = ""
    if request.get("dialogue"):
        context_file = job / "conversation.json"
        put(context_file, request["dialogue"])
        context = f"\nRead {context_file} for the preceding dialogue on this branch. Use only this branch and current uploads."
    return (INTAKE_PROMPT + context + "\nThe current upload directory is ./data/dataset; inspect only this version for dataset inputs." + f"\nResult path: {job / 'intake.json'}"
            + f"\nUser statements for reference: {source_path}. Consult these for earlier requirements when needed."
            + f"\nPrevious task card (content only):\n{previous}\n{source}:\n{request['text']}"
            + "\nWrite the reply and all natural-language intake fields in English, even if earlier turns "
              "or source documents are in another language. Set reply_language to en. Preserve file names, "
              "column names, literal data values and metric identifiers.")


def finish_intake(root, job, language=None, source_messages=None):
    record = json.loads((job / "intake.json").read_text())
    tag = record.get("reply_language") or language
    if not isinstance(tag, str) or not re.fullmatch(r"[a-zA-Z]{2,8}(?:-[a-zA-Z0-9]{1,8})*", tag):
        raise ValueError("Missing or invalid intake reply language")
    record["reply_language"] = tag
    record["requirement_files"] = requirement_names(record, root / "data/dataset")
    brief, blockers = intake_handoff(record, root / "data/dataset")
    (job / "brief.md").write_text(brief)
    tmp = root / "brief.md.tmp"
    tmp.write_text(brief)
    tmp.replace(root / "brief.md")
    return dict(ok=True, brief=brief, intake=record, blockers=blockers, ready=not blockers)


def summarize(root, request):
    directory = root / "data/dataset"
    record = dict(request["intake"])
    record["requirement_files"] = requirement_names(record, directory, request.get("files"))
    manuscripts = {}
    dialogue = []
    for message in request["dialogue"]:
        if message["role"] == "user":
            ref = f"turn:{len(manuscripts) + 1}"
            manuscripts[ref] = message["text"]
            dialogue.append({"role":"user", "source":ref})
        else:
            dialogue.append(message)
    for name in record["requirement_files"]:
        manuscripts["file:" + name] = (directory / name).read_text(encoding="utf-8-sig")
    # File attachment keeps large source manuscripts out of argv. This pi has no intake session.
    with tempfile.TemporaryDirectory(prefix="dsagent-summary-") as tmp:
        source = Path(tmp) / "context.json"
        source.write_text(json.dumps(dict(request, intake=record, dialogue=dialogue, manuscripts=manuscripts), ensure_ascii=False))
        cmd = ["pi", "-p", "--no-session", "--offline", "--no-tools", "--no-extensions", "--no-mcp",
               "--no-context-files", "--thinking", "low", "--", "@" + str(source), SUMMARY_PROMPT]
        for attempt in range(2):
            proc = subprocess.run(cmd, cwd=tmp, stdin=subprocess.DEVNULL, capture_output=True,
                                  text=True, timeout=180, check=True)
            try:
                raw = proc.stdout.strip()
                if raw.startswith("```"):
                    raw = raw.partition("\n")[2].removesuffix("```").strip()
                patch = json.loads(raw)
                return edit_sources(patch, manuscripts)
            except (ValueError, KeyError, TypeError) as error:
                if attempt:
                    raise
                cmd[-1] += f"\nThe last edit set was invalid: {error}. Check original anchors and return valid JSON."


def runjob(root, job):
    request = json.loads((job / "request.json").read_text())
    first=1
    def finalize(result):
        workspace=run_folder(root,job)
        if workspace and request["kind"]=="experiment" and (request.get("auto_turn") or request.get("rounds",0)):
            timing=workspace/".round-times"
            timing.mkdir(exist_ok=True)
            for row in versions(workspace):
                if int(row["name"][1:])>=first and not row["test"]:
                    put(timing/(row["name"]+".state.json"),{"state":"Stopped" if result.get("stopped") else "Incomplete","end":time.time()})
        put(job/"done.json",result)
    try:
        if request["kind"] == "data":
            prompt = intake_prompt(job, request, previous_brief(root))
            cmd = ["pi", "-p", "--session", str(root / "intake.jsonl"), "--", prompt]
        elif request.get("run_id"):
            anchor = root / "jobs" / valid_id(request["run_id"])
            workspace = run_folder(root, anchor)
            if not workspace:
                raise ValueError("Original experiment workspace not found")
            plan = request.get("recover")
            first = plan["first"] if plan else 1+max((int(v["name"][1:]) for v in versions(workspace)),default=0)
            cmd = [sys.executable,"-u",str(PROJECT / "agent/run_agent.py"),"dataset","--root",str(root),
                   "--resume-run",str(workspace),"--instruction",request["text"]]
            if plan:
                cmd += ["--recover-from", str(first), "--rounds", str(plan["last"]-first+1)]
            else:
                cmd += ["--auto-turn"] if request.get("auto_turn") else ["--rounds",str(request["rounds"])]
            if request.get("parent"):
                cmd += ["--parent",request["parent"]]
        else:
            # New requests carry the exact task snapshot confirmed at launch.
            brief = request["brief"] if "brief" in request else previous_brief(root)
            (job / "brief.md").write_text(brief)
            cmd = [sys.executable, "-u", str(PROJECT / "agent/run_agent.py"), "dataset",
                   "--root", str(root), "--rounds", str(request["rounds"])]
            source = None
            if request.get("retry_root"):
                source = run_folder(root, root / "jobs" / valid_id(request["retry_root"]))
                if not source or not (source / "task/dataset.MD").is_file():
                    if not request.get("allow_uploads"):
                        raise ValueError("Original experiment inputs are unavailable. Review the data before starting a new experiment.")
                    source = None
            if source:
                cmd += ["--input-run", str(source)]
            else:
                (root / "task").mkdir(exist_ok=True)
                (root / "task/dataset.MD").write_text(brief)
                (root / "agent").mkdir(exist_ok=True)
                shutil.copyfile(PROJECT / "agent/AGENT.MD", root / "agent/AGENT.MD")
                with (root / "agent/AGENT.MD").open("a") as f:
                    f.write("\nWrite all user-facing updates and the final report in English.\n")
            if request.get("text"):
                cmd += ["--instruction", request["text"]]
        if request["kind"] == "experiment":
            cmd += ["--job-dir", str(job)]
        if request["kind"] == "experiment" and request.get("model"):
            model = request["model"]
            cmd += ["--provider",model["provider"],"--model",model["id"]]
        with (job / "output.log").open("w") as out:
            if (job / "stop-experiment").exists():
                finalize({"ok":False,"stopped":True})
                return
            with subprocess.Popen(cmd,cwd=root,stdout=out,stderr=subprocess.STDOUT,start_new_session=True) as proc:
                while proc.poll() is None:
                    if (job / "stop-experiment").exists():
                        from intake_rpc import terminate_tree
                        terminate_tree(proc.pid)
                        proc.wait()
                        finalize({"ok":False,"stopped":True})
                        return
                    try:
                        proc.wait(timeout=.25)
                    except subprocess.TimeoutExpired:
                        pass
        if proc.returncode:
            if (job / "stop-experiment").exists():
                finalize({"ok":False,"stopped":True})
                return
            if (job / "model-timeout").exists():
                finalize({"ok": False, "error": "Model API retry timeout"})
                return
            raise RuntimeError(f"pi process exited with code {proc.returncode}")
        result = {"ok": True}
        if request["kind"] == "data":
            result = finish_intake(root, job, request.get("language"), request.get("source_messages"))
        finalize(result)
    except Exception as e:
        finalize({"ok": False, "error": str(e)})


def run_folder(root, job):
    log = job / "output.log"
    if log.exists():
        with log.open(errors="replace") as f:
            line = f.readline(8192).strip()
        if line.startswith("run="):
            p = Path(line[4:]).resolve()
            if p.parent == (root / "runs/dataset").resolve() and p.is_dir():
                return p


def round_plan(root, job):
    saved = job / "round-plan.json"
    if saved.is_file():
        return json.loads(saved.read_text())
    # Legacy auto-turn requests stored rounds=0. Only trust the runner's execution
    # prompt inside this job's time window, never an earlier turn or free-form text.
    run = run_folder(root, job)
    done = job / "done.json"
    if not run or not done.is_file() or not (run / "pi.jsonl").is_file():
        return None
    start, end = (job / "request.json").stat().st_mtime, done.stat().st_mtime
    with (run / "pi.jsonl").open(errors="replace") as session:
        for line in session:
            try:
                event = json.loads(line)
                message = event.get("message", {})
                if message.get("role") != "user":
                    continue
                stamp = datetime.fromisoformat(event["timestamp"].replace("Z", "+00:00")).timestamp()
                if not start <= stamp <= end:
                    continue
                for block in message["content"]:
                    match = re.match(r"Run exactly (\d+) NEW rounds, numbered v(\d+) through v(\d+) inclusive\.\n", block.get("text",""))
                    if match:
                        count, first, last = map(int, match.groups())
                        if first >= 1 and 1 <= count == last-first+1 <= 100:
                            return dict(first=first, last=last)
            except (ValueError, KeyError, TypeError, AttributeError):
                continue
    return None


def latest_tool(session):
    # Expose only the tool category. Session messages can contain private data.
    try:
        with session.open("rb") as f:
            f.seek(max(0, session.stat().st_size - 131072))
            lines = f.read().splitlines()
    except FileNotFoundError:
        return ""
    for line in reversed(lines):
        try:
            msg = json.loads(line).get("message", {})
        except ValueError:
            continue
        if msg.get("role") == "toolResult":
            return TOOL_NAMES.get(msg.get("toolName"), "")
        for block in reversed(msg.get("content") or []):
            if isinstance(block, dict) and block.get("type") == "toolCall":
                return TOOL_NAMES.get(block.get("name"), "")
    return ""


TOOL_NAMES = {"bash": "Run command", "read": "Read file", "write": "Write file", "edit": "Edit file",
              "ls": "List directory", "grep": "Search text", "find": "Find file"}


def tool_detail(name, args):
    if name != "bash":
        return Path(str(args.get("path", ""))).name[:100]
    try:
        words = shlex.split(str(args.get("command", "")).splitlines()[0])
    except (IndexError, ValueError):
        return ""
    if not words:
        return ""
    # Show recognizable executables and script names, never arbitrary arguments or inline code.
    programs = []
    for i, word in enumerate(words):
        if i == 0 or words[i-1] in {"&&", ";", "|"}:
            exe = Path(word).name
            if re.fullmatch(r"[a-zA-Z][a-zA-Z0-9._-]{0,40}", exe):
                programs.append(exe)
                if i+1 < len(words) and re.fullmatch(r"[\w./-]+\.(?:py|sh|R)", words[i+1]):
                    programs[-1] += " " + Path(words[i+1]).name
    return " → ".join(programs[:3])


def activity(run, offset=0):
    events = []
    session = run / "pi.jsonl" if run else None
    if not session or not session.is_file():
        return {"events": events, "cursor": offset}
    with session.open("rb") as f:
        f.seek(offset)
        while True:
            start = f.tell()
            line = f.readline()
            if not line.endswith(b"\n"):
                return {"events": events, "cursor": start}
            try:
                record = json.loads(line)
            except ValueError:
                continue
            msg = record.get("message", {})
            when = record.get("timestamp", "")
            if msg.get("role") == "assistant":
                for j, block in enumerate(msg.get("content", [])):
                    if not isinstance(block,dict) or block.get("type") != "toolCall":
                        continue
                    name = block.get("name", "")
                    events.append(dict(id=block.get("id") or f"{start}-{j}", time=when,
                                       label=TOOL_NAMES.get(name, "Use tool"),
                                       detail=tool_detail(name,block.get("arguments") or {})))
            elif msg.get("role") == "toolResult":
                events.append(dict(result=msg.get("toolCallId"), error=bool(msg.get("isError")),
                                   duration=msg.get("durationMs")))


def status(root, job, offset=0, on_worker=True):
    done = job / "done.json"
    result = {"rounds": []}
    phase = ["Running"]
    run = run_folder(root, job)
    if run:
        result.update(activity(run, offset))
        result["versions"] = versions(run)
        result["rounds"] = [r for r in result["versions"] if r["test"]]
        result["resumable"] = (run / "pi.jsonl").is_file()
    kind = json.loads((job / "request.json").read_text())["kind"]
    if kind == "experiment" and ((job / "round-plan.json").exists() or done.exists()):
        result["plan"] = round_plan(root, job)
    tool = latest_tool(run / "pi.jsonl") if run else ""
    if kind == "data":
        tool = latest_tool(root / "intake.jsonl")
    allocation = job / "gpu.json"
    started = (job / "request.json").stat().st_mtime
    if kind == "experiment" and allocation.is_file():
        # The runner atomically replaces this file on admission. Read the timestamp
        # from the same inode so a queue update cannot change the start time.
        with allocation.open() as f:
            gpu = json.load(f)
            allocated_at = os.fstat(f.fileno()).st_mtime
        if "position" in gpu:
            phase = ["Queued", f"Position {gpu['position']}", "Waiting for a GPU"]
            started = None
        else:
            started = result["running_since"] = allocated_at
            phase.append(f"GPU {gpu['index']}")
    if started is not None:
        if result.get("versions"):
            phase.append(result["versions"][-1]["name"])
        try:
            retry = json.loads((job / "model-retry.json").read_text()) if not done.exists() else None
        except FileNotFoundError:
            retry = None
        if retry:
            phase += ["Model API unavailable", f"Retry {retry['attempt']} · Every {retry['interval']}s for up to 5 min"]
        elif tool:
            phase.extend(["Latest activity", tool])
    result["phase"] = " · ".join(phase)
    if on_worker and not done.exists() and (job / "pid").is_file():
        pid = int((job / "pid").read_text())
        try:
            command = Path(f"/proc/{pid}/cmdline").read_bytes().split(b"\x00")
        except FileNotFoundError:
            command = []
        if job.name.encode() not in command and not done.exists():
            return dict(result, ok=False, error="The worker exited without saving the result.")
    if not on_worker and not done.exists():
        result["phase"] = "Progress synced. Waiting for worker confirmation · " + result["phase"].replace("Running", "Last recorded")
    if done.exists():
        result.update(json.loads(done.read_text()))
        result["wall_seconds"] = max(0, done.stat().st_mtime - started) if started is not None else 0
        log = job / "output.log"
        if log.exists():
            with log.open("rb") as f:
                f.seek(max(0, log.stat().st_size - 32000))
                result["reply"] = f.read().decode(errors="replace").strip()
        if (job / "brief.md").exists():
            result["brief"] = (job / "brief.md").read_text()
    return result


def main():
    if sys.argv[1:] == ["analyze-targets"]:
        request = json.load(sys.stdin)
        print(json.dumps(extract_targets(request["task"],request["fields"])))
        return
    if sys.argv[1:] == ["models"]:
        from intake_rpc import model_catalog
        print(json.dumps(model_catalog()))
        return
    action, task, *args = sys.argv[1:]
    owner, _, scope = task.partition(":")
    base = ROOT / valid_id(owner)
    root = base / "file-versions" / valid_id(scope) if scope else base
    if action == "session-model":
        stage,session=args
        if stage=="data":
            journal=root/("intake.jsonl" if session=="main" else "intake-"+valid_id(session)+".jsonl")
        else:
            workspace=run_folder(root,root/"jobs"/valid_id(session))
            journal=workspace/"pi.jsonl" if workspace else None
        model=None
        if journal and journal.is_file():
            with journal.open("rb") as stream:
                for line in stream:
                    if b'"model"' not in line and b'"model_change"' not in line:
                        continue
                    try:
                        entry=json.loads(line)
                    except ValueError:
                        continue
                    message=entry.get("message",{})
                    if entry.get("type")=="model_change":
                        model={"provider":entry.get("provider"),"id":entry.get("modelId")}
                    elif message.get("role")=="assistant" and message.get("model"):
                        model={"provider":message.get("provider"),"id":message["model"]}
        print(json.dumps(model))
        return
    if action == "prepare-edit":
        manifest = json.loads(sys.stdin.buffer.readline(200001))
        dest = base / "file-versions" / valid_id(args[0])
        dest.mkdir(parents=True, exist_ok=False)
        target = dest / "data/dataset"
        target.mkdir(parents=True)
        try:
            for entry in manifest:
                name = entry["name"]
                if not name or Path(name).name!=name or name.startswith(".") or name.upper()=="DATA_DESC.MD":
                    raise ValueError("Invalid attachment name")
                if "upload" not in entry:
                    src = root / "data/dataset" / name
                    if src.is_symlink() or not src.is_file():
                        raise ValueError(f"Attachment unavailable. {name}")
                    # Keep earlier versions intact even if experiment code writes in place.
                    subprocess.run(["cp","--reflink=auto","--",str(src),str(target / name)],check=True)
                    continue
                left = int(entry["upload"])
                with (target / name).open("xb") as out:
                    while left:
                        block = sys.stdin.buffer.read(min(left, 1024*1024))
                        if not block:
                            raise ValueError("Upload interrupted")
                        out.write(block)
                        left -= len(block)
            if sys.stdin.buffer.read(1):
                raise ValueError("Attachment length mismatch")
        except BaseException:
            shutil.rmtree(dest)
            raise
        return
    data = root / "data/dataset"
    if action == "summarize":
        try:
            brief = summarize(root, json.load(sys.stdin))
        except (ValueError, KeyError, TypeError, OSError) as error:
            sys.exit(f"Task description: {error}")
        except subprocess.TimeoutExpired:
            sys.exit("The task summary agent timed out. Retry the task summary.")
        except subprocess.CalledProcessError as error:
            sys.exit(f"The task summary agent exited with code {error.returncode}. Retry the task summary.")
        print(json.dumps({"brief": brief}, ensure_ascii=False))
        return
    if action == "cancel-intake":
        from intake_rpc import cancel
        print(json.dumps(cancel(root / "jobs" / valid_id(args[0]))))
        return
    if action == "rpc":
        from intake_rpc import serve
        serve(root)
        return
    if action == "purge":
        if root.is_symlink():
            root.unlink()
        elif root.exists():
            shutil.rmtree(root)
        return
    if action == "remove-file":
        name, = args
        if (not name or name.startswith(".") or Path(name).name != name or name.upper() == "DATA_DESC.MD"
                or data.resolve() != root.resolve() / "data/dataset"):
            raise ValueError("Invalid attachment path")
        (data / name).unlink(missing_ok=True)
        return
    if action in ("upload", "start"):
        data.mkdir(parents=True, exist_ok=True)
    if action == "upload":
        name, length = args
        if name.startswith(".") or Path(name).name != name or name.upper() == "DATA_DESC.MD":
            raise ValueError("Invalid or reserved file name")
        with tempfile.NamedTemporaryFile(dir=data, delete=False) as tmp:
            tmp_path = Path(tmp.name)
            try:
                expected = int(length)
                last_percent = -1
                while block := sys.stdin.buffer.read(64 * 1024):
                    tmp.write(block)
                    received = tmp.tell()
                    percent = received * 100 // max(expected, 1)
                    if percent != last_percent:
                        print(received, flush=True)
                        last_percent = percent
                if tmp.tell() != expected:
                    raise ValueError("Incomplete upload")
                tmp.flush()
                os.link(tmp_path, data / name)
            finally:
                tmp_path.unlink(missing_ok=True)
        return
    job = root / "jobs" / valid_id(args[0])
    if action == "stop-experiment":
        job.mkdir(parents=True,exist_ok=True)
        (job / "stop-experiment").touch()
        return
    if action == "analyze-round":
        workspace = run_folder(root,job)
        if not workspace:
            raise ValueError("Experiment workspace not found")
        print(json.dumps(describe(workspace,args[1],args[2] if len(args)>2 else None)))
        return
    if action == "round-plan":
        print(json.dumps(round_plan(root, job)))
    elif action == "start":
        job.mkdir(parents=True, exist_ok=True)
        with (job / "lock").open("a") as lock:
            fcntl.flock(lock, fcntl.LOCK_EX)
            if not (job / "pid").exists():
                put(job / "request.json", json.load(sys.stdin))
                p = subprocess.Popen([sys.executable, __file__, "work", task, job.name], cwd=root,
                    stdin=subprocess.DEVNULL, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, start_new_session=True)
                (job / "pid").write_text(str(p.pid))
    elif action == "work":
        runjob(root, job)
    elif action == "status":
        print(json.dumps(status(root, job, int(args[1]) if len(args)>1 else 0)))
    elif action == "shared-status":
        if not (job / "pid").is_file() and not (job / "done.json").is_file():
            raise ValueError("Shared job journal is not available yet")
        print(json.dumps(status(root, job, int(args[1]), on_worker=False)))
    elif action == "history":
        workspace=run_folder(root,job)
        print(json.dumps(dict(activity(workspace),versions=versions(workspace) if workspace else [],
                              resumable=bool(workspace and (workspace/"pi.jsonl").is_file()))))
    elif action in ("artifact-list","artifact-file"):
        run=run_folder(root,job)
        version=args[1]
        if not run or not re.fullmatch(r"v[1-9][0-9]*",version):
            raise ValueError("Invalid version")
        folder=run/version
        if folder.is_symlink() or not (folder/"metrics.json").is_file():
            raise ValueError("No completed artifacts yet")
        def allowed(p):
            return (p.is_file() and p.resolve()==p and
                    not any(part.startswith(".") or part=="__pycache__" for part in p.relative_to(folder).parts))
        if action=="artifact-list":
            print(json.dumps([str(p.relative_to(folder)) for p in sorted(folder.rglob("*")) if allowed(p)][:300]))
        else:
            name=Path(args[2])
            if name.is_absolute() or ".." in name.parts or not allowed(folder/name):
                raise ValueError("Invalid artifact path")
            with (folder/name).open("rb") as src:
                shutil.copyfileobj(src,sys.stdout.buffer)
    elif action == "download":
        run = run_folder(root, job)
        version = args[1]
        if not run or not re.fullmatch(r"v[1-9][0-9]*", version) or not (run / version / "metrics.json").is_file():
            raise ValueError("Round unavailable")
        with tarfile.open(mode="w|gz", fileobj=sys.stdout.buffer) as tar:
            tar.add(run / version, arcname=version, filter=lambda m: m if m.isfile() or m.isdir() else None)
    else:
        raise ValueError("Unknown action")


if __name__ == "__main__":
    activate_runtime()
    main()
