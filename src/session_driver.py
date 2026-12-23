"""What a GPU session does, called step by step from the notebook.

Kaggle keeps a copy of a notebook's cells from the day it was imported, so any
logic that lives in a cell can only be changed by importing the notebook again.
The notebook therefore holds only what has to run before the repository is on
the machine (installing packages, cloning) and calls this module for the rest.
Everything here is read from the checkout at `origin/main`, like the session
definition itself, and can change without touching the hosted copy.

The steps, in the order the notebook calls them:
  load_session      read notebooks/session.json and check that this checkout
                    understands every flag and plan it asks for;
  prepare_data      adopt the attached files and rebuild the rest, every one
                    checked against its frozen hash before any weights load;
  check_hardware    an accelerator is present and 4-bit loading works here;
  run               each model at its pinned revision, one per card; the
                    session's CPU scoring commands, if it lists any, run
                    beside the models (`score_first`) and after them
                    (`score_last`);
  summarize         one paragraph per results file.

Outputs. A hosted session saves everything under /kaggle/working, so the
repository is cloned elsewhere and this session's files alone are copied into
one folder there, named after the session: its results and call logs, the
console log of every run, the data report and a provenance note. That folder is
what to download.
"""

import glob
import json
import os
import shlex
import shutil
import subprocess
import sys
import time

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
SESSION_FILE = os.path.join(ROOT, "notebooks", "session.json")


def sh(cmd):
    """Run a command and stream its output into the notebook cell.

    A subprocess writing to fd 1 reaches the kernel log rather than the cell, so a
    long run would appear to hang. Reading the pipe and printing from Python puts
    the progress where it can be seen.
    """
    print(f"$ {cmd}", flush=True)
    # tabmemcheck opens CSVs in the interpreter's default encoding; pin it to
    # UTF-8 so the Russian files load the same way on every machine
    process = subprocess.Popen(cmd, shell=True, stdout=subprocess.PIPE,
                               stderr=subprocess.STDOUT, text=True, cwd=ROOT,
                               encoding="utf-8", errors="replace", bufsize=1,
                               env=dict(os.environ, PYTHONUTF8="1"))
    for line in process.stdout:
        print(line.rstrip(), flush=True)
    return process.wait()


def output_dir(session):
    """/kaggle/working/<session id> on Kaggle, outputs/<session id> elsewhere."""
    base = "/kaggle/working" if os.path.isdir("/kaggle/working") else os.path.join(ROOT, "outputs")
    path = os.path.join(base, session["session_id"])
    os.makedirs(path, exist_ok=True)
    return path


# ----------------------------------------------------------------- the session

def load_session(path=SESSION_FILE):
    """Read the session definition and verify the checkout supports it."""
    session = json.load(open(path, encoding="utf-8"))
    runs = session["runs"]
    print(f"SESSION {session['session_id']}: {len(runs)} runs")
    print(session["purpose"])
    for run in runs:
        print(f"   {run['model']}  {run['extra']}")

    help_text = subprocess.run([sys.executable, os.path.join(ROOT, "src", "run_hf_gate.py"), "--help"],
                               capture_output=True, text=True, cwd=ROOT).stdout
    for script in sorted({run["script"] for run in runs if run.get("script")}):
        assert os.path.exists(os.path.join(ROOT, script)), f"{script} is not in the checkout"
    missing = [f for f in session["requires"]["flags"] if f not in help_text]
    assert not missing, (f"the checkout does not support {missing}; it is behind the "
                         "session definition")
    for plan in session["requires"]["plans"]:
        assert plan in help_text, f"plan '{plan}' unknown to the checkout"
    print("\ncheckout supports every flag and plan this session requires")

    commit = subprocess.run(["git", "log", "-1", "--format=%H %ci"], capture_output=True,
                            text=True, cwd=ROOT).stdout.strip()
    out = output_dir(session)
    with open(os.path.join(out, "session_info.json"), "w", encoding="utf-8") as f:
        json.dump({"session_id": session["session_id"], "repo_commit": commit,
                   "started_at_epoch": os.environ.get("SESSION_STARTED_AT"),
                   "runs": runs}, f, ensure_ascii=False, indent=1)
    print(f"outputs of this session go to {out}")
    return session


# ----------------------------------------------------------------------- data

def prepare_data(session, attached="/kaggle/input"):
    """Adopt the attached files, then fetch and hash-check every dataset named.

    The CSVs are not committed: they are other people's data, and two carry
    licences that do not permit redistribution. `src/fetch_data.py` rebuilds
    them from pinned sources and checks each against the SHA-256 frozen in
    `AMENDMENT_1_DATASETS.md`, while a source is being chosen, not after. Files
    that cannot be fetched from a hosted session (the fresh control, the
    data.mos.ru and St Petersburg exports, the Kaggle competition file) travel as
    an attached Kaggle dataset and are picked up from /kaggle/input by name.
    """
    sys.path.insert(0, os.path.join(ROOT, "src"))
    from fetch_data import adopt_attached

    adopted = adopt_attached(attached)
    for r in adopted:
        print(f"{r['dataset']:26s} {r['status']:20s} {r['source']}")
    bad = [r["dataset"] for r in adopted if r["status"] != "adopted"]
    assert not bad, f"attached copies that are not the frozen bytes: {bad}"

    group = session["dataset_group"]
    only = session.get("datasets")
    report = os.path.join(ROOT, "data", f"fetch_report_{group.replace(',', '+')}.json")
    sh(f"{sys.executable} src/fetch_data.py --group {group} "
       + (f"--only {','.join(only)} " if only else "") + f"--report {report}")
    rows = json.load(open(report, encoding="utf-8"))
    missing = [r["dataset"] for r in rows if r["status"] not in ("cached", "fetched")]
    assert not missing, f"these datasets are not the frozen bytes: {missing}"
    shutil.copy(report, output_dir(session))
    print(f"{len(rows)} datasets verified against the freeze")


# ------------------------------------------------------------------- hardware

def check_hardware(session):
    """An accelerator, and 4-bit loading that demonstrably works in this image.

    These plans are hundreds of model calls each, days of CPU time. A large model
    whose quantization did not take effect either exhausts the card or is
    measured in a precision other than the one recorded, so 4-bit loading is
    confirmed on a 1 GB model first. Compute capability is printed because Turing
    cards have no bfloat16, and the backend selects float16 accordingly.
    """
    import torch

    os.environ["PYTORCH_CUDA_ALLOC_CONF"] = "expandable_segments:True"
    assert torch.cuda.is_available(), "no GPU: enable an accelerator in the notebook settings"
    for i in range(torch.cuda.device_count()):
        props = torch.cuda.get_device_properties(i)
        print(f"gpu {i}: {props.name}, {props.total_memory / 1e9:.1f} GB, "
              f"compute capability {props.major}.{props.minor}"
              + ("  (Turing: no bfloat16)" if props.major == 7 else ""))
    if session["load_in_4bit"]:
        status = sh(f"{sys.executable} -u src/check_quantization.py")
        assert status == 0, ("4-bit loading is not working in this image; see the output "
                             "above. Continuing would either exhaust the card or measure "
                             "the model in an unrecorded precision.")
    drop_closed_models(session)


def drop_closed_models(session):
    """Take out the runs of a gated model this account cannot download, and say so now.

    A gated repository answers 401 or 403 until its licence is accepted on the
    model page. Without this check the refusal would appear hours later, in the
    log of one run."""
    lock = json.load(open(os.path.join(ROOT, "models.lock"), encoding="utf-8"))["models"]
    gated = [m for m in dict.fromkeys(run["model"] for run in session["runs"])
             if lock.get(m, {}).get("gated")]
    if not gated:
        return
    if not os.environ.get("HF_TOKEN"):
        try:
            from kaggle_secrets import UserSecretsClient
            os.environ["HF_TOKEN"] = UserSecretsClient().get_secret("HF_TOKEN")
        except Exception:  # noqa: BLE001 — not on Kaggle, or no secret attached
            print("[access] no HF_TOKEN", flush=True)
    from huggingface_hub import hf_hub_download
    for model in gated:
        refusal = None
        for wait in (5, 20, 60, 0):
            try:
                hf_hub_download(model, "config.json", revision=lock[model]["revision"],
                                token=os.environ.get("HF_TOKEN"))
                print(f"[access] {model}: open to this account", flush=True)
                break
            except Exception as e:  # noqa: BLE001 — told apart by the status code
                if getattr(getattr(e, "response", None), "status_code", None) in (401, 403):
                    refusal = e
                    break
                print(f"[access] {model}: {type(e).__name__}: {str(e)[:200]}", flush=True)
                time.sleep(wait)
        else:       # no answer is not a refusal: the runs stay
            print(f"[access] {model}: not verified, its runs are kept", flush=True)
        if refusal is not None:
            e = refusal
            session["runs"] = [run for run in session["runs"] if run["model"] != model]
            print("!" * 78 + f"\n[access] {model} CANNOT BE DOWNLOADED ({type(e).__name__}). Its runs are "
                  f"left out.\n[access] Accept the licence at https://huggingface.co/{model} with the "
                  "account of HF_TOKEN\n[access] and start the session again, or let the other models "
                  "run without it.\n" + "!" * 78, flush=True)


# ------------------------------------------------------------------------ run

def _result_files():
    return {path for pattern in ("gateA_*.json", "mirror_*.json", "calls_*.jsonl")
            for path in glob.glob(os.path.join(ROOT, "results", pattern))}


def _produced(before):
    return sorted(_result_files() - before)


def collect(session, before):
    """Copy this session's results, call logs and run logs into its output folder.

    Called after every run, not only at the end, so that whatever the session
    wrote last is in the output even if it is killed. A log is still being
    appended to while its run is in progress; the copy taken then is a prefix,
    and the next call replaces it.
    """
    out = output_dir(session)
    produced = _produced(before)
    for path in produced + sorted(glob.glob(os.path.join(ROOT, "run*_gpu*.log"))):
        shutil.copy(path, out)
    return produced


# ------------------------------------------------------------------ scoring

def session_hours():
    """Hours since the notebook started, or None without the clock."""
    try:
        return (time.time() - float(os.environ["SESSION_STARTED_AT"])) / 3600
    except (KeyError, ValueError):
        return None


def start_scoring(session, key):
    """Start the session's CPU scoring commands for `key`, in the background.

    The St Petersburg and data.mos.ru exports and the fresh control cannot be
    fetched from outside a hosted session, so the scripts that need the frozen
    CSVs (src/prefix_baseline.py, classifier_diagnostics.py, sequence_recall.py,
    rescore_calls.py) run here, where the session has just hash-checked them.
    Each command is a string in notebooks/session.json; `{py}` is this
    interpreter and `{out}` the session's output folder, where every scored file
    is written. The commands run one after another at the lowest priority, a
    failing one does not stop the next, and nothing here can stop a model run.
    """
    commands = (session.get(key) or {}).get("commands") or []
    if not commands:
        return None
    out = output_dir(session)
    lines = []
    for raw in commands:
        cmd = raw.format(py=sys.executable, out=out)
        lines.append(f"echo {shlex.quote('$ ' + cmd)}; nice -n 19 {cmd}; echo \"[exit $?]\"; echo")
    log = open(os.path.join(out, f"{key}.log"), "w", encoding="utf-8")
    process = subprocess.Popen("\n".join(lines), shell=True, cwd=ROOT, stdout=log,
                               stderr=subprocess.STDOUT, text=True, start_new_session=True,
                               env=dict(os.environ, PYTHONUTF8="1"))
    print(f"[score] {key}: {len(commands)} commands started in the background -> {key}.log",
          flush=True)
    return {"process": process, "log": log, "key": key}


def finish_scoring(job, until_hours):
    """Wait for a scoring job, but not past `until_hours` of session."""
    if job is None:
        return
    while job["process"].poll() is None:
        hours = session_hours()
        if hours is not None and hours > until_hours:
            try:  # the whole group: the shell and the command it is running
                os.killpg(job["process"].pid, 9)
            except OSError:
                job["process"].kill()
            job["process"].wait(timeout=30)
            job["log"].write(f"\n[stopped at {hours:.2f} h of session: scoring may not run past "
                             f"{until_hours} h]\n")
            print(f"[score] {job['key']}: stopped at {hours:.2f} h", flush=True)
            break
        time.sleep(30)
    job["log"].close()
    print(f"[score] {job['key']}: finished, exit status {job['process'].returncode}", flush=True)


def command(session, run):
    if run.get("script"):       # a runner of its own; it takes the model and its own flags
        return (f"{sys.executable} -u {run['script']} --model {run['model']}"
                + (" --load-in-4bit" if session["load_in_4bit"] else "")
                + (" " + run["extra"] if run.get("extra") else ""))
    return (f"{sys.executable} -u src/run_hf_gate.py --model {run['model']} "
            f"--group {session['dataset_group']} --variant {session['variant']} "
            f"--language {session['prompt_language']} "
            f"--seed {session['seed']} --scale {session['scale']}"
            + (" --load-in-4bit" if session["load_in_4bit"] else "")
            + (" " + run["extra"] if run.get("extra") else ""))


def _tail(path, default="starting"):
    try:
        lines = [l.rstrip() for l in open(path, encoding="utf-8", errors="replace") if l.strip()]
        return lines[-1][:96] if lines else default
    except OSError:
        return default


def _run_in_parallel(session, runs, gpus, before, poll_seconds=15, report_seconds=120):
    """One run per GPU, several at a time.

    Each model is placed entirely on one card, which is what makes its precision
    self-evident; CUDA_VISIBLE_DEVICES decides which card that is, so running two
    different models side by side needs no change to the runner. Output goes to a
    file per run, because two interleaved streams are unreadable, and the tail of
    each is printed while they work.
    """
    pending, active, done, reported = list(enumerate(runs)), {}, [], time.time()
    while pending or active:
        for gpu in gpus:
            if gpu not in active and pending:
                index, run = pending.pop(0)
                path = os.path.join(ROOT, f"run{index}_gpu{gpu}.log")
                handle = open(path, "w", encoding="utf-8")
                process = subprocess.Popen(
                    command(session, run), shell=True, stdout=handle, cwd=ROOT,
                    stderr=subprocess.STDOUT, text=True,
                    env=dict(os.environ, CUDA_VISIBLE_DEVICES=str(gpu), PYTHONUTF8="1"))
                active[gpu] = {"process": process, "log": path, "handle": handle,
                               "run": run, "gpu": gpu, "started": time.time()}
                print(f"[gpu {gpu}] started {run['model']}  -> {os.path.basename(path)}", flush=True)
        time.sleep(poll_seconds)
        report = time.time() - reported >= report_seconds
        reported = time.time() if report else reported
        for gpu, job in list(active.items()):
            minutes = (time.time() - job["started"]) / 60
            if job["process"].poll() is None:
                if report:
                    print(f"[gpu {gpu}] {minutes:5.0f} min  {_tail(job['log'])}", flush=True)
                continue
            job["handle"].close()
            job["status"] = job["process"].returncode
            done.append(job)
            del active[gpu]
            print(f"[gpu {gpu}] finished {job['run']['model']} in {minutes:.0f} min, "
                  f"exit status {job['status']}", flush=True)
            print(f"           collected {len(collect(session, before))} files so far", flush=True)
            pending = _drop_broken_model(job["log"], job["run"]["model"], pending)
    return done


# printed by src/run_hf_gate.py (MALFORMED_MARKER there); not imported, because
# importing the runner would load tabmemcheck into the notebook's own process
MALFORMED_MARKER = "[guard] malformed anchor:"


def _drop_broken_model(log_path, model, pending):
    """Pending runs, less those of a model whose iris anchor came back malformed.

    The runner stops a run whose iris row answers are mostly not CSV rows and
    prints a fixed marker. Every further run of that model would download and
    convert it again only to stop at the same cell (session G1 did so twice).
    """
    text = open(log_path, encoding="utf-8", errors="replace").read()
    if MALFORMED_MARKER not in text:
        return pending
    # a runner of its own (src/run_mirror.py) has a control of its own
    skipped = [entry for entry in pending if entry[1]["model"] == model and not entry[1].get("script")]
    for index, one in skipped:
        print(f"[skip] run {index} ({model}, {one.get('extra', '')[:60]}...): "
              f"this model's iris anchor came back malformed in {os.path.basename(log_path)}",
              flush=True)
    return [entry for entry in pending if entry not in skipped]


def run(session):
    """Every run of the session; one per card when `parallel` and several cards.

    Nothing in the runner changes and neither does any measurement — the runs are
    independent processes writing separate files — so the wall clock simply
    divides by the number of cards. Exit status 1 means the decision rule was not
    met, not that the run crashed; both write their results file.
    """
    import torch

    before = _result_files()
    session["_before"] = before
    for stale in glob.glob(os.path.join(ROOT, "run*_gpu*.log")):  # a checkout reused
        os.remove(stale)
    try:
        scoring = start_scoring(session, "score_first")
    except Exception as e:  # noqa: BLE001 — scoring must never stop a measurement
        print(f"[score] score_first not started: {type(e).__name__}: {e}", flush=True)
        scoring = None
    runs = session["runs"]
    gpus = list(range(torch.cuda.device_count()))
    if session.get("parallel") and len(gpus) > 1:
        print(f"running {len(runs)} runs across {len(gpus)} GPUs\n", flush=True)
        for job in _run_in_parallel(session, runs, gpus, before):
            print("\n" + "=" * 78)
            print(f"{job['run']['model']}   [{job['run'].get('extra', '')}]   gpu {job.get('gpu', '')}")
            print("=" * 78)
            print(open(job["log"], encoding="utf-8", errors="replace").read())
    else:
        pending = list(enumerate(runs))
        while pending:
            index, one = pending.pop(0)
            started = time.time()
            print("\n" + "=" * 78 + f"\n{one['model']}   [{one.get('extra', '')}]\n" + "=" * 78,
                  flush=True)
            path = os.path.join(ROOT, f"run{index}_gpu0.log")
            with open(path, "w", encoding="utf-8") as handle:
                process = subprocess.Popen(command(session, one), shell=True, cwd=ROOT,
                                           stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                                           text=True, encoding="utf-8", errors="replace",
                                           env=dict(os.environ, PYTHONUTF8="1"))
                for line in process.stdout:
                    print(line.rstrip(), flush=True)
                    handle.write(line)
                status = process.wait()
            print(f"\nexit status {status} after {(time.time() - started) / 60:.0f} min",
                  flush=True)
            print(f"collected {len(collect(session, before))} files so far", flush=True)
            pending = _drop_broken_model(path, one["model"], pending)
    try:
        finish_scoring(scoring, until_hours=11.6)
        hours = session_hours()
        if session.get("score_last") and (hours is None or hours < 11.3):
            finish_scoring(start_scoring(session, "score_last"), until_hours=11.7)
        elif session.get("score_last"):
            print(f"[score] score_last not started: {hours:.2f} h of session", flush=True)
    except Exception as e:  # noqa: BLE001
        print(f"[score] {type(e).__name__}: {e}", flush=True)
    return collect(session, before)


# ---------------------------------------------------------------- the summary

def summarize(session):
    """One paragraph per results file this session produced."""
    before = session.get("_before", set())
    produced = collect(session, before)
    out = output_dir(session)
    print(f"{len(produced)} files produced by this session, copied to {out}\n")
    for path in sorted(os.listdir(out)):
        print(f"{os.path.getsize(os.path.join(out, path)) / 1e6:7.2f} MB  {path}")

    for path in [p for p in produced if p.endswith(".json")]:
        outcome = json.load(open(path, encoding="utf-8"))
        if os.path.basename(path).startswith("mirror_"):
            print(f"\n{outcome['model']}  [mirror]  {outcome['queries_answered']}/{outcome['queries_planned']} "
                  f"answered" + (f", stopped by: {outcome['stopped_by']}" if outcome["stopped_by"] else ""))
            for system, cells in outcome["results"].items():
                print(f"   {system:9s} " + "  ".join(
                    f"{lang}: close {c['close']}/{c['n']}, exact {c['exact']}" for lang, c in cells.items()))
            continue
        template = (outcome.get("chat_template") or {}).get("system_position")
        header = [r for r in outcome["results"] if r.get("test") == "header"]
        passed = [r["dataset_key"] for r in header if r.get("verdict") == "pass"]
        fired = [f"{r['dataset_key']}/{r['test']} {r['matches']}/{r['n']}"
                 for r in outcome["results"] if r.get("matches")]
        print(f"\n{outcome['model']}  [{outcome.get('plan')}, {outcome.get('prompting')}]")
        print(f"   revision   : {outcome['revision_loaded']}")
        print(f"   template   : system prompt {template}")
        print(f"   loaded     : {json.dumps(outcome.get('load', {}), ensure_ascii=False)[:110]}")
        print(f"   verdict    : {outcome['gate']['verdict']} — {outcome['gate']['reason']}")
        if not outcome["gate"].get("complete", True):
            print(f"   INCOMPLETE : {outcome['gate']['cells_run']}/"
                  f"{outcome['gate']['cells_planned']} cells ran"
                  + (f"; stopped by: {outcome['gate'].get('stopped_by')}"
                     if outcome["gate"].get("stopped_by") else ""))
        print(f"   header pass: {len(passed)}/{len(header)} {passed}")
        print(f"   non-zero   : {fired or 'nothing'}")
    print(f"\nDownload the folder {out}: it holds everything this session produced.")
