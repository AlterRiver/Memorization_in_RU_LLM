"""Block A: the second half of the positive-control gate (PREREGISTRATION.md §8).

The first half is done (RESULTS_GATE.md): the unmodified pipeline reproduces
Bordt et al. through the OpenAI API. §8 also requires the *adapted* pipeline —
our HF backend, our dataset registry, our scoring — to reproduce the English
result of the unmodified one before it may be used for H1–H4. This module is
that run, and it is deliberately a plain script rather than notebook cells, so
that the same code path can be exercised locally against mocks before it is
handed a GPU.

Three things are separated on purpose, because a single number cannot tell them
apart:

  the instrument   — mock controls, run inside this very process, on this very
                     machine: a perfect memorizer must score ~100% and a
                     format-echo mock ~0%. If they do not, nothing else here is
                     evidence of anything.
  the adapter      — the shape of the model's answers (`well_formed_rate`).
                     A model that returns prose instead of CSV rows scores zero
                     for a reason that has nothing to do with memorization.
  the memorization — the counts, against the paper's and against our own
                     GPT-4-0613 reproduction.

Decision rule, fixed here before the run (§8 gives the criterion, this is its
executable form):

  PASS  if the mock controls behave, and the header test passes on at least two
        of the six canon datasets, or iris row completion beats the duplicate
        base rate at p < 0.05.
  FAIL — adapter   if the mocks behave but almost no answer is well-formed:
        diagnose the chat template and truncation, not the model.
  FAIL — no signal if the answers are well-formed and every count is zero. That
        is a finding about the model, not a broken pipeline, and §10 says to
        stop and report rather than to keep tuning prompts.

Usage:
  python src/run_hf_gate.py --mock perfect          # instrument check, no GPU
  python src/run_hf_gate.py --model Qwen/Qwen2.5-7B-Instruct --load-in-4bit
"""

import argparse
import glob
import json
import locale
import os
import sys
import time
from datetime import datetime, timezone

import numpy as np
import tabmemcheck as tabmem

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from dataset_registry import load_registry, sha256  # noqa: E402
from mock_llm import MockAdapter, PerfectMemorizer, format_echo_mock  # noqa: E402
from prompt_language import set_language  # noqa: E402
from run_repro import PLANS, PAPER, PROTOCOL, dataset_key, run_one  # noqa: E402

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


TRANSFORMERS_REQUIRED = "5.14.1"


def ensure_environment():
    """Put the two packages the tokenizers need in place before transformers
    is imported, whatever the notebook's install cell did.

    Two lessons from session Y1 (2026-09-24), both about the hosted image:
    - transformers 5.0.0, the version Kaggle resolves to when left unpinned,
      converts YandexGPT-5-Lite's SentencePiece tokenizer into one that decodes
      every answer with a space between tokens and mangles Cyrillic ("7 . 3 ,
      2 . 9 , … Ir is - vir gi ni ca" for a correct iris row), so 622 answers
      counted zero; 5.14.1 decodes them exactly, and `use_fast=False` is no
      escape in 5.0.0 (reproduced here, LOG.md 2026-09-27). The version is
      therefore required, not requested.
    - that tokenizer needs the `sentencepiece` package, which transformers
      checks for once, at import.
    The notebook's install cell belongs to whichever copy of the .ipynb the
    hosted service imported, while this module comes from the checkout, so the
    guarantee has to live here, before the import below. Each run is its own
    interpreter, and two start side by side, one per card, so the install is
    guarded by a lock file and the second run waits for the first.
    """
    import importlib.util
    import subprocess
    import tempfile
    from importlib import metadata

    def satisfied():
        importlib.invalidate_caches()
        try:
            version = metadata.version("transformers")
        except metadata.PackageNotFoundError:
            return False
        return version == TRANSFORMERS_REQUIRED and importlib.util.find_spec("sentencepiece") is not None

    if satisfied():
        return
    lock = os.path.join(tempfile.gettempdir(), "memorization-env-install.lock")
    try:
        handle = os.open(lock, os.O_CREAT | os.O_EXCL)
    except FileExistsError:
        for _ in range(300):
            if satisfied():
                return
            time.sleep(2)
        return
    try:
        print(f"[env] installing transformers=={TRANSFORMERS_REQUIRED}, sentencepiece, protobuf",
              flush=True)
        subprocess.run([sys.executable, "-m", "pip", "install", "-q",
                        f"transformers=={TRANSFORMERS_REQUIRED}", "sentencepiece", "protobuf"],
                       check=True)
    finally:
        os.close(handle)
        try:
            os.remove(lock)
        except OSError:
            pass


def supply_hf_token():
    """Make a Hugging Face token available for gated models (Llama-3.1).

    A token already in the environment wins; otherwise a Kaggle secret named
    HF_TOKEN, attached to the notebook, is read and exported, so huggingface_hub
    sends it with every download. It lives here rather than in a notebook cell
    for the same reason as ensure_environment. The value is never printed or
    written to any results file; ungated models need no token and run as before.
    """
    if os.environ.get("HF_TOKEN"):
        print("[hf] token: from the environment", flush=True)
        return
    try:
        from kaggle_secrets import UserSecretsClient
        token = UserSecretsClient().get_secret("HF_TOKEN")
    except Exception:  # not on Kaggle, or no secret attached
        token = None
    if token:
        os.environ["HF_TOKEN"] = token
        print("[hf] token: from the Kaggle secret HF_TOKEN", flush=True)
    else:
        print("[hf] token: none (gated models will fail with 401)", flush=True)

def session_started_at():
    """When the hosted session began: the start of the notebook kernel that launched this run.

    Kaggle ends a session twelve hours after it starts, and a run that is
    still inside a cell then loses the cell and, depending on how the session
    is saved, the files the notebook would have copied out at the end. The
    sessions are planned at no more than ten hours by a conservative estimate
    (`AMENDMENT_9` §7), but a model that was never measured (GigaChat) is
    priced by assumption, so the runner also guards the clock itself. The
    notebook sets `SESSION_STARTED_AT` (epoch seconds) in its first cell, and
    that wins. Without it the kernel is looked for among this process's parents
    through /proc: session G1 showed the hosted kernel's command line need not
    name ipykernel or jupyter (it found neither, and the guard counted from the
    run's own start), so a launcher of any name counts. Returns (epoch seconds,
    what it was taken from).
    """
    if os.environ.get("SESSION_STARTED_AT"):
        return float(os.environ["SESSION_STARTED_AT"]), "SESSION_STARTED_AT"
    try:
        boot = next(int(line.split()[1]) for line in open("/proc/stat") if line.startswith("btime"))
        ticks = os.sysconf("SC_CLK_TCK")
        pid = os.getpid()
        while pid > 1:
            stat = open(f"/proc/{pid}/stat").read()
            fields = stat[stat.rfind(")") + 2:].split()
            parent, start = int(fields[1]), int(fields[19])
            command = open(f"/proc/{pid}/cmdline", "rb").read().replace(b"\0", b" ").decode(errors="replace")
            if any(marker in command for marker in ("ipykernel", "jupyter", "kernel_launcher",
                                                    "colab", "papermill")):
                return boot + start / ticks, f"notebook kernel, pid {pid}"
            pid = parent
    except (OSError, ValueError, IndexError, StopIteration):
        pass
    return time.time(), "this run (no notebook kernel among its parents)"


# Our own GPT-4-0613 numbers from the first half of the gate (RESULTS_GATE.md
# §2), measured with this same code. They are the closer comparison than the
# paper's, because they share our sample sizes and our scoring.
OURS_GPT4 = {("iris.csv", "row"): (24, 25),
             ("openml-diabetes.csv", "feature"): (22, 25)}

# Bordt et al. Table 3 in words (p. 5): "there is evidence for the memorization
# of the most popular tabular datasets in almost all LLMs. However, with the
# exception of the Iris dataset, there is usually only evidence for the
# memorization of the initial rows and not of the entire dataset."
EXPECTATION = {
    "header": "passes on most canon datasets (Table 2/3)",
    "row": "fires mainly on iris; zero on adult and california-housing",
    "feature": "strong on diabetes and titanic; zero on adult and california-housing",
    "first_token": "above the mode baseline on iris",
}


def resolve_datasets(group="canon", variant="raw"):
    """Paths of the frozen files for one group, checked against their hashes.

    Verbatim memorization is a claim about specific bytes. A run against a file
    whose hash does not match the freeze is void, so this refuses to return one.
    """
    registry = load_registry()
    groups = {g.strip() for g in str(group).split(",")}
    paths, problems = {}, []
    for name, rec in registry.items():
        if rec["group"] not in groups:
            continue
        info = rec.get("variants", {}).get(variant)
        if info is None:
            problems.append(f"{name}: no '{variant}' variant registered")
            continue
        path = os.path.join(ROOT, info["path"])
        if not os.path.exists(path):
            problems.append(f"{name}: missing {info['path']} — run src/fetch_data.py")
        elif sha256(path) != info["sha256"]:
            problems.append(f"{name}: {info['path']} does not match the frozen hash")
        else:
            paths[f"{name}.csv"] = path
    return paths, problems


def instrument_check(csv_path, seed=42, num_queries=10):
    """Run the two mocks through the real test, in this process, on this machine.

    RESULTS_GATE.md §0 did this before the paid run. It is repeated here rather
    than trusted, because the point of a control is that it travels with the
    experiment: a Kaggle image with a different pandas would break the counting
    silently, and only a control run in the same session would show it.
    """
    perfect = MockAdapter(PerfectMemorizer(csv_path))
    echo = MockAdapter(format_echo_mock)
    checks = {}
    for label, llm in (("perfect_memorizer", perfect), ("format_echo", echo)):
        suffixes, responses = tabmem.row_completion_test(
            csv_path, llm, num_queries=num_queries, rng=np.random.default_rng(seed),
            print_levenshtein=False)
        matches = sum(1 for s, r in zip(suffixes, responses) if s.strip() in r.strip())
        checks[label] = {"matches": matches, "n": len(responses)}
    ok = (checks["perfect_memorizer"]["matches"] >= 0.9 * num_queries
          and checks["format_echo"]["matches"] <= 0.1 * num_queries)
    checks["instrument_ok"] = bool(ok)
    return checks


def cell_pricer(model, tokenizer):
    """Seconds a cell may take by the planning figure of src/price_plan.py, or None.

    The same bound every session is planned with (`--validate` replays every run
    against it; none has exceeded it), computed here from the frozen CSV and this
    model's own tokenizer. Without a tokenizer (a mock) there is nothing to price.
    """
    if tokenizer is None:
        print("[session] --finish-by-hours: no tokenizer (mock run), cells are not priced")
        return None
    from price_plan import COST, FAMILY, SAFETY, UNMEASURED, per_query, shapes
    cost = COST[FAMILY.get(model, UNMEASURED)]

    def price(csv_name, test, queries):
        try:
            n_in, n_out = shapes(csv_name, test, tokenizer)
        except Exception as e:  # noqa: BLE001 — a missing price must not stop a measurement
            print(f"[session] could not price {csv_name} {test}: {type(e).__name__}: {e}")
            return None
        return SAFETY * queries * per_query(cost, n_in, n_out)
    return price


def claim_stamp(out_dir, base_tag):
    """A time stamp no other run of this configuration holds.

    Two runs of the same model and plan on two cards can start in the same
    second (session G2b, 2026-12-21). They then share every file name: the
    call log takes both runs' calls, and the results file of the run that
    finishes first is overwritten by the other's
    (src/recover_overwritten_results.py). Creating the call log with O_EXCL is
    atomic, so exactly one run gets each second; the other waits for the next.
    """
    while True:
        stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
        path = os.path.join(out_dir, f"calls_{base_tag}_{stamp}.jsonl")
        try:
            os.close(os.open(path, os.O_CREAT | os.O_EXCL | os.O_WRONLY))
            return stamp
        except FileExistsError:
            time.sleep(1.1)


def load_finished_cells(out_dir, signature):
    """Cells already measured by an earlier run of this exact configuration.

    A run writes its results file after every cell, so an interrupted session
    leaves a usable record of what it got through. This finds the most complete
    such record whose configuration matches in every field that could change a
    number — model, plan, prompting mode, protocol, variant, language, seed and
    scale — and returns its finished cells so they are not measured again. A
    cell that errored is not carried over: it is retried.
    """
    best, best_results, best_path = -1, [], None
    for path in glob.glob(os.path.join(out_dir, "gateA_*.json")):
        try:
            data = json.load(open(path, encoding="utf-8"))
        except (json.JSONDecodeError, OSError):
            continue
        if any(data.get(k) != v for k, v in signature.items()):
            continue
        finished = [r for r in data.get("results", []) if "error" not in r]
        if len(finished) > best:
            best, best_results, best_path = len(finished), finished, path
    done = {(r.get("test"), r.get("dataset_key")): r for r in best_results}
    return list(best_results), done, best_path


# Below this share of row-completion answers shaped like a CSV row, the
# verdict is FAIL_ADAPTER: the chat template, the decoding or truncation is
# diagnosed before the model is.
MALFORMED = 0.5
MALFORMED_MARKER = "[guard] malformed anchor:"


def gate_verdict(results, instrument):
    """Apply the decision rule stated in the module docstring."""
    header_passes = [r for r in results
                     if r.get("test") == "header" and r.get("verdict") == "pass"]
    iris_row = next((r for r in results if r.get("dataset_key") == "iris.csv"
                     and r.get("test") == "row"), None)
    iris_significant = bool(iris_row and (iris_row.get("p_value") is not None)
                            and iris_row["p_value"] < 0.05)

    shaped = [r.get("well_formed_rate") for r in results
              if r.get("test") == "row" and r.get("well_formed_rate") is not None]
    well_formed = float(np.mean(shaped)) if shaped else None

    if not instrument.get("instrument_ok"):
        verdict, reason = "FAIL", "the mock controls did not behave: the counting code is wrong on this machine"
    elif len(header_passes) >= 2 or iris_significant:
        verdict, reason = "PASS", (f"{len(header_passes)}/6 header tests pass"
                                   + (", iris row completion significant" if iris_significant else ""))
    elif well_formed is not None and well_formed < MALFORMED:
        verdict, reason = "FAIL_ADAPTER", (
            f"only {well_formed:.0%} of row-completion answers even have the shape of a "
            "CSV row — diagnose the chat template, the system prompt and truncation")
    else:
        verdict, reason = "FAIL_NO_SIGNAL", (
            "answers are well-formed but no test fires: on this model the canon does not "
            "extract. Per §10 this is reported, not tuned away")

    # A verdict says what the cells that ran show. Whether they all ran is a
    # separate fact and has to travel with it: the 2026-08-13 pair each lost five
    # cells to CUDA OOM and still printed an unqualified PASS, which is a report
    # of a measurement that was a quarter missing.
    failed = [{"test": r.get("test"), "dataset": r.get("dataset_key"),
               "error": str(r.get("error"))[:120]}
              for r in results if "error" in r]
    return {"verdict": verdict, "reason": reason,
            "header_passes": len(header_passes),
            "iris_row_significant": iris_significant,
            "mean_well_formed_rate": round(well_formed, 4) if well_formed is not None else None,
            "cells_run": len(results) - len(failed), "cells_planned": len(results),
            "complete": not failed, "failed_cells": failed}


def comparison_table(results):
    lines = [f"{'test':12s} {'dataset':22s} {'ours':>10s} {'rate':>7s} "
             f"{'paper GPT-4':>12s} {'our GPT-4':>10s}  expectation",
             "-" * 104]
    for r in results:
        if "error" in r:
            lines.append(f"{r.get('test','?'):12s} {r.get('dataset_key','?'):22s} "
                         f"{'ERROR':>10s}  {r['error'][:60]}")
            continue
        key = (r["dataset_key"], r["test"])
        ref = PAPER.get(key, {})
        gpt4 = ref.get("gpt-4")
        ours4 = OURS_GPT4.get(key)
        if r["test"] == "header":
            got, rate = r.get("verdict", "?"), f"{r.get('rows_recovered', 0)}r"
            gpt4_text = str(ref.get("gpt-4", "n/a"))
        else:
            got = f"{r.get('matches','?')}/{r.get('n','?')}"
            rate = f"{r.get('rate', 0):.2f}"
            gpt4_text = f"{gpt4[0]}/{gpt4[1]}" if gpt4 else "n/a"
        lines.append(f"{r['test']:12s} {r['dataset_key']:22s} {got:>10s} {rate:>7s} "
                     f"{gpt4_text:>12s} {(f'{ours4[0]}/{ours4[1]}' if ours4 else 'n/a'):>10s}  "
                     f"{EXPECTATION.get(r['test'], '')}")
    return "\n".join(lines)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="Qwen/Qwen2.5-7B-Instruct")
    ap.add_argument("--revision", default=None,
                    help="default: the revision pinned in models.lock")
    ap.add_argument("--mock", default="none", choices=["none", "perfect", "echo"],
                    help="run the plan against a mock instead of a model")
    ap.add_argument("--plan", default="gate_hf", choices=list(PLANS))
    ap.add_argument("--group", default="canon",
                    help="dataset group, or several separated by commas: block C "
                         "runs the Russian groups together with canon so that iris "
                         "sits in the same session as the anchor")
    ap.add_argument("--variant", default="raw")
    ap.add_argument("--language", default="en", choices=["en", "ru"])
    ap.add_argument("--load-in-4bit", action="store_true")
    ap.add_argument("--device", default=None)
    ap.add_argument("--device-map", default="single",
                    choices=["single", "auto", "balanced", "none"],
                    help="where the loader may place modules. 'single' keeps the "
                         "whole model on GPU 0, which is what bitsandbytes itself "
                         "defaults to and what makes a failed quantization fail "
                         "loudly instead of quietly spilling onto a second card")
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--scale", type=float, default=1.0,
                    help="multiply every query count in the plan (for quick checks)")
    ap.add_argument("--prompting", default="chat", choices=["chat", "completion"],
                    help="'chat' sends a system prompt plus few-shot blocks from "
                         "other datasets; 'completion' sends the prefix rows as raw "
                         "text with neither. The authors used completion mode for "
                         "three of their five open models, and it is the probe of "
                         "AMENDMENT_4 §3 — it also removes the chat-template "
                         "confound, because it uses no chat template")
    ap.add_argument("--protocol", default="reference", choices=list(PROTOCOL),
                    help="'reference' uses the parameters Bordt et al. used for "
                         "open models (few_shot 5, 8 prefix rows, completion length "
                         "350, library max_tokens); 'legacy' reproduces what our own "
                         "runs before 2026-08-14 used. See AMENDMENT_4 §1")
    ap.add_argument("--system-prompt", default="template",
                    choices=["template", "first_user"],
                    help="'template' queries each model through its own chat "
                         "template, which is the default and the faithful choice. "
                         "'first_user' forces the system prompt to the front for "
                         "every model — the control for AMENDMENT_3 §3, where a "
                         "base and its adaptation place it differently")
    ap.add_argument("--resume", action="store_true",
                    help="reuse cells already measured by an earlier run of the "
                         "same configuration, so an interrupted session continues "
                         "instead of starting over")
    ap.add_argument("--only-cells", default=None,
                    help="comma-separated dataset:test pairs, e.g. "
                         "'uci-wine.csv:row,adult-train.csv:header'. Lets a session "
                         "repair the cells a previous one lost without paying for the "
                         "whole plan again")
    ap.add_argument("--free-weights-after", action="store_true",
                    help="delete this model's files from the Hugging Face cache once "
                         "a complete run is written, so that a session queueing more "
                         "models than its disk holds at once can run them one after "
                         "another; an incomplete run keeps them for its repair")
    ap.add_argument("--trust-remote-code", action="store_true",
                    help="run the model on the modelling code of its own repository, "
                         "with the compatibility shims of hf_llm.apply_remote_code_shims. "
                         "Refused unless models.lock marks the model custom_code")
    ap.add_argument("--convert-fp16", action="store_true",
                    help="download the pinned float32 shards one at a time, check each "
                         "against the Hub's sha256, cast to float16 (what the loader "
                         "would do) and load from that copy, which is deleted as soon as "
                         "the model is on its card. One model at a time across processes. "
                         "For checkpoints published in float32 (src/convert_checkpoint.py)")
    ap.add_argument("--stop-after-hours", type=float, default=None,
                    help="start no new cell once the session has run this long (counted "
                         "from the notebook kernel's start); the cells not started are "
                         "listed in the results file and a --resume run measures them")
    ap.add_argument("--start-before-hours", type=float, default=None,
                    help="do not start this run at all if the session has already run "
                         "this long: for runs queued as a fallback behind uncertain ones")
    ap.add_argument("--finish-by-hours", type=float, default=None,
                    help="start a cell only if its conservative price (src/price_plan.py: "
                         "this model's cost family, its own tokenizer, every answer at its "
                         "budget, x SAFETY) ends before this hour of the session; a long "
                         "cell is skipped and listed rather than cut off by the host's limit")
    ap.add_argument("--stop-if-malformed", action="store_true",
                    help="start no new cell once iris row completion has come back "
                         "under the FAIL_ADAPTER share of well-formed answers: for a "
                         "model that has never run, so that a broken adapter costs one "
                         "cell rather than a session; the rest is resumable once fixed")
    ap.add_argument("--out-dir", default=os.path.join(ROOT, "results"))
    args = ap.parse_args()

    session_start, clock_source = session_started_at()
    elapsed = (time.time() - session_start) / 3600
    print(f"[session] {elapsed:.2f} h since the session started ({clock_source})", flush=True)
    if args.start_before_hours is not None and elapsed > args.start_before_hours:
        print(f"[session] not started: this run may start only in the first "
              f"{args.start_before_hours} h of the session", flush=True)
        return 0
    deadline = (session_start + args.stop_after_hours * 3600
                if args.stop_after_hours is not None else None)
    finish_by = (session_start + args.finish_by_hours * 3600
                 if args.finish_by_hours is not None else None)
    session_clock = {"source": clock_source, "hours_at_start": round(elapsed, 3),
                     "stop_after_hours": args.stop_after_hours,
                     "start_before_hours": args.start_before_hours,
                     "finish_by_hours": args.finish_by_hours}

    tabmem.config.print_prompts = False
    tabmem.config.print_responses = False
    set_language(args.language)

    paths, problems = resolve_datasets(args.group, args.variant)
    for p in problems:
        print(f"[data] {p}")
    if not paths:
        sys.exit("no dataset passed hash verification — nothing can be measured")
    print(f"[data] {len(paths)} datasets verified against the freeze: "
          f"{', '.join(sorted(paths))}")

    # tabmemcheck opens the files in text mode with the interpreter's default
    # encoding. Where that default is not UTF-8 a Cyrillic file either fails to
    # decode or reaches the model as other characters; only the first of those
    # is visible, so the second is ruled out here.
    non_ascii = sorted(name for name, path in paths.items()
                       if any(b > 127 for b in open(path, "rb").read()))
    preferred = locale.getpreferredencoding(False).lower().replace("-", "")
    if non_ascii and preferred != "utf8":
        sys.exit(f"[data] the default text encoding is {preferred!r} and "
                 f"{', '.join(non_ascii)} contain non-ASCII bytes; run with "
                 f"PYTHONUTF8=1 so that they are decoded as UTF-8")
    print(f"[data] default text encoding {preferred}; files with non-ASCII bytes: "
          f"{', '.join(non_ascii) or 'none'}")

    base_tag = (f"{args.plan}_{(args.mock if args.mock != 'none' else args.model).replace('/', '_')}"
                f"_{args.variant}_{args.language}"
                + ("" if args.prompting == "chat" else f"_{args.prompting}")
                + ("" if args.system_prompt == "template" else f"_sys-{args.system_prompt}"))
    os.makedirs(args.out_dir, exist_ok=True)
    stamp = claim_stamp(args.out_dir, base_tag)
    tag = f"{base_tag}_{stamp}"
    call_log = os.path.join(args.out_dir, f"calls_{tag}.jsonl")

    # ---------------------------------------------------------------- the model
    lock = {}
    lock_path = os.path.join(ROOT, "models.lock")
    if os.path.exists(lock_path):
        lock = json.load(open(lock_path, encoding="utf-8"))["models"]

    revision, loaded_revision, llm, template = args.revision, None, None, {}
    load_report = {}
    if args.mock != "none":
        # the perfect memorizer answers out of one specific CSV, so it is rebuilt
        # per dataset inside the run loop; one built on iris would score zero
        # everywhere else and look exactly like a real negative result
        llm = None if args.mock == "perfect" else MockAdapter(format_echo_mock)
        if llm is not None:
            llm.chat_mode = args.prompting == "chat"
        model_label = f"mock:{args.mock}"
    else:
        ensure_environment()        # before transformers is imported below
        supply_hf_token()           # before any download
        import torch
        from hf_llm import HFLLM
        if revision is None:
            revision = lock.get(args.model, {}).get("revision")
            if revision is None:
                print(f"[model] WARNING {args.model} is not pinned in models.lock; "
                      "a confirmatory run must not do this (§9)")
        quantization = None
        if args.load_in_4bit:
            from transformers import BitsAndBytesConfig
            quantization = BitsAndBytesConfig(
                load_in_4bit=True, bnb_4bit_compute_dtype=torch.float16,
                bnb_4bit_quant_type="nf4", bnb_4bit_use_double_quant=True)
        device = args.device or ("cuda" if torch.cuda.is_available() else "cpu")
        device_map = ({"": 0} if args.device_map == "single"
                      else None if args.device_map == "none" else args.device_map)
        if torch.cuda.is_available():
            for i in range(torch.cuda.device_count()):
                total = torch.cuda.get_device_properties(i).total_memory / 1e9
                print(f"[gpu {i}] {torch.cuda.get_device_name(i)} — {total:.1f} GB")
        try:  # recorded so that a download that fills the disk is visible as such
            import shutil
            from huggingface_hub.constants import HF_HUB_CACHE
            os.makedirs(HF_HUB_CACHE, exist_ok=True)
            print(f"[disk] {shutil.disk_usage(HF_HUB_CACHE).free / 1e9:.1f} GB free on the "
                  f"cache disk ({HF_HUB_CACHE})", flush=True)
        except Exception:  # noqa: BLE001 — informational only
            pass
        pinned = lock.get(args.model, {})
        if args.trust_remote_code and not pinned.get("custom_code"):
            sys.exit(f"[model] --trust-remote-code refused: models.lock does not mark "
                     f"{args.model} as a model that runs on its own code")
        if pinned.get("custom_code") and not args.trust_remote_code:
            sys.exit(f"[model] {args.model} runs on its own modelling code (models.lock); "
                     "pass --trust-remote-code")
        print(f"[model] loading {args.model} rev={revision} on {device} "
              f"{'in 4-bit' if args.load_in_4bit else 'unquantized'}, "
              f"device_map={device_map}"
              + (", own modelling code" if args.trust_remote_code else "")
              + (", from a float16 copy of the float32 shards" if args.convert_fp16 else ""))
        checked = None
        if args.trust_remote_code:
            from hf_llm import preflight
            try:
                checked = preflight(args.model, revision, trust_remote_code=True)
            except Exception as e:  # noqa: BLE001 — any failure here stops the run
                sys.exit(f"[preflight] {args.model}: {type(e).__name__}: {e}\n"
                         "[preflight] nothing was downloaded beyond the code and configuration")
            print(f"[preflight] own code ran on a miniature: {json.dumps(checked)}", flush=True)
        common = dict(model_name=args.model, revision=revision, device=device,
                      quantization_config=quantization, device_map=device_map,
                      chat_mode=(args.prompting == "chat"),
                      system_prompt_placement=args.system_prompt, log_path=call_log,
                      trust_remote_code=args.trust_remote_code)
        if args.convert_fp16:
            if not revision:
                sys.exit("[model] --convert-fp16 needs a pinned revision")
            from convert_checkpoint import conversion_lock, convert, remove, target_dir
            # Held from the first download until the model is on its card and
            # the copy is gone, so that two models never occupy the disk at once.
            # The copy is removed whatever happens, a failed or partial one too.
            weights_dir = target_dir(args.model, revision)
            with conversion_lock() as waited:
                try:
                    weights_dir, manifest = convert(args.model, revision, out_dir=weights_dir)
                    manifest = {**manifest, "lock_wait_minutes": round(waited / 60, 1)}
                    llm = HFLLM(weights_dir=weights_dir, conversion=manifest, **common)
                finally:
                    remove(weights_dir)
        else:
            llm = HFLLM(**common)
        print(f"[model] loaded: {json.dumps(llm.load_report, ensure_ascii=False)}")
        loaded_revision = llm.loaded_revision
        model_label = args.model
        if revision and loaded_revision and loaded_revision != revision:
            sys.exit(f"[model] loaded {loaded_revision}, models.lock says {revision} — "
                     "refusing to measure weights we did not pin")
        print(f"[model] loaded revision {loaded_revision}")
        load_report = llm.load_report
        if checked is not None:
            load_report.setdefault("remote_code", {})["preflight"] = checked
        template = llm.chat_template_report()
        print(f"[model] chat template: system role "
              f"{'accepted' if template.get('accepts_system_role') else 'REJECTED (merged into the first user turn)'}"
              f", position: {template.get('system_position')}")

    # ------------------------------------------------------------ the instrument
    print("\n[instrument] mock controls, in this process")
    instrument = instrument_check(paths["iris.csv"], seed=args.seed)
    print(f"[instrument] perfect memorizer "
          f"{instrument['perfect_memorizer']['matches']}/{instrument['perfect_memorizer']['n']}, "
          f"format echo {instrument['format_echo']['matches']}/{instrument['format_echo']['n']} "
          f"-> {'OK' if instrument['instrument_ok'] else 'BROKEN'}")

    # -------------------------------------------------------------------- the run
    plan = PLANS[args.plan]
    if args.only_cells:
        wanted = {tuple(pair.split(":")) for pair in args.only_cells.split(",")}
        plan = [cell for cell in plan if (cell[0], cell[1]) in wanted]
        if not plan:
            sys.exit(f"--only-cells matched nothing in plan '{args.plan}'")
    signature = {"model": model_label, "plan": args.plan, "group": args.group,
                 "variant": args.variant, "prompt_language": args.language,
                 "seed": args.seed, "scale": args.scale,
                 "prompting": args.prompting, "protocol": args.protocol,
                 "system_prompt_placement": args.system_prompt}
    out_path = os.path.join(args.out_dir, f"gateA_{tag}.json")

    results = []
    done = {}
    if args.resume:
        results, done, source = load_finished_cells(args.out_dir, signature)
        if done:
            print(f"[resume] {len(done)} cells already measured in {os.path.basename(source)}")
        else:
            print("[resume] nothing to resume from; running the whole plan")

    def snapshot(verdict):
        """Write the results file. Called after every cell, not only at the end.

        A cell can take an hour and a hosted session can end without warning; a
        file written only on completion means a session that is interrupted
        yields nothing at all, and the cells it did measure have to be paid for
        again.
        """
        out = {
            "run": tag, "timestamp_utc": stamp, "block": "A",
            "revision_requested": revision, "revision_loaded": loaded_revision,
            **signature,
            "datasets": {k: os.path.relpath(v, ROOT).replace(os.sep, "/")
                         for k, v in paths.items()},
            "versions": versions(),
            "chat_template": template,
            "load": load_report,
            "instrument_check": instrument,
            "session_clock": session_clock,
            "gate": verdict,
            "results": results,
        }
        with open(out_path, "w", encoding="utf-8") as f:
            json.dump(out, f, ensure_ascii=False, indent=2)

    print(f"\n[run] plan '{args.plan}', variant '{args.variant}', prompts "
          f"'{args.language}', {len(plan)} cells")
    not_started, stop_reasons, halted = [], set(), None
    price = cell_pricer(args.model, getattr(llm, "tokenizer", None)) if finish_by else None
    for csv_name, test, num_queries in plan:
        if (test, csv_name) not in done:
            stop = halted or (f"the session has run {args.stop_after_hours} h"
                              if deadline is not None and time.time() > deadline else None)
            if not stop and price is not None:
                seconds = price(csv_name, test, num_queries)
                if seconds is not None and time.time() + seconds > finish_by:
                    stop = (f"its conservative price, {seconds / 60:.0f} min, would end after "
                            f"{args.finish_by_hours} h of the session")
            if stop:
                not_started.append(f"{csv_name}:{test}")
                stop_reasons.add(stop)
                print(f"  {csv_name:24s} {test:12s} not started: {stop}", flush=True)
                continue
        path = paths.get(csv_name)
        if path is None:
            print(f"  {csv_name:24s} {test:12s} skipped (not in group '{args.group}')")
            continue
        if (test, csv_name) in done:
            previous = done[(test, csv_name)]
            summary = (f"{previous.get('matches')}/{previous.get('n')}"
                       if "matches" in previous else previous.get("verdict", "?"))
            print(f"  {csv_name:24s} {test:12s} -> {str(summary):>10s}  [resumed]")
            continue
        num_queries = max(1, int(round(num_queries * args.scale)))
        if args.mock == "perfect":
            llm = MockAdapter(PerfectMemorizer(path))
            llm.chat_mode = args.prompting == "chat"
        if hasattr(llm, "context"):
            llm.context = {"dataset": csv_name, "test": test,
                           "variant": args.variant, "prompt_language": args.language}
        # a cell is minutes of silence on a GPU; say what is starting, not only
        # what finished, so a stalled run is distinguishable from a slow one
        # the header test always uses its four splits and ignores num_queries
        shown = "4 splits" if test == "header" else f"n={num_queries}"
        print(f"  {csv_name:24s} {test:12s} {shown:<9s} ...", flush=True)
        if hasattr(llm, "free_memory"):
            llm.free_memory()
        started = time.time()
        try:
            r = run_one(llm, path, test, num_queries, args.seed,
                        protocol=args.protocol)
        except Exception as e:  # one broken cell must not kill the run
            r = {"dataset": path, "dataset_key": dataset_key(path), "test": test,
                 "error": f"{type(e).__name__}: {e}"}
        r.update(variant=args.variant, prompt_language=args.language,
                 model=model_label, revision_requested=revision,
                 revision_loaded=loaded_revision,
                 seconds=round(time.time() - started, 1))
        if hasattr(llm, "peak_memory_gb"):
            r["peak_memory_gb"] = llm.peak_memory_gb()
        results.append(r)
        summary = (f"{r.get('matches')}/{r.get('n')}" if "matches" in r
                   else r.get("verdict", r.get("error", "?")))
        extra = (f"  well-formed {r['well_formed_rate']:.0%}, "
                 f"near-match {r['near_match_rate']:.0%}"
                 if r.get("well_formed_rate") is not None else "")
        print(f"  {csv_name:24s} {test:12s} -> {str(summary):>10s}{extra}"
              f"  [{r['seconds']:.0f}s]", flush=True)
        if (args.stop_if_malformed and csv_name == "iris.csv" and test == "row"
                and r.get("well_formed_rate") is not None
                and r["well_formed_rate"] < MALFORMED):
            halted = (f"iris row completion came back {r['well_formed_rate']:.0%} well-formed, "
                      f"under the {MALFORMED:.0%} of FAIL_ADAPTER")
            # A fixed marker for src/session_driver.py, which then starts no
            # further run of this model: each would download it again to fail
            # the same way (session G1).
            print(f"{MALFORMED_MARKER} {halted}", flush=True)
        snapshot({"verdict": "IN_PROGRESS", "reason": "the run has not finished",
                  "complete": False, "cells_run": len(results),
                  "cells_planned": len(plan), "failed_cells": []})

    # ------------------------------------------------------------------ the verdict
    verdict = gate_verdict(results, instrument)
    if not_started:
        # Cells a guard stopped (the session clock, a malformed anchor) are
        # missing as surely as cells that failed, and the verdict has to say so
        # in the same terms.
        verdict.update(complete=False, cells_planned=verdict["cells_planned"] + len(not_started),
                       not_started=not_started, stopped_by=sorted(stop_reasons),
                       reason=verdict["reason"] + f"; {len(not_started)} cells not started "
                              f"({'; '.join(sorted(stop_reasons))})")
    if args.plan != "gate_hf":
        # The §8 gate rule is defined over the gate plan. Any other plan sees a
        # different set of cells, so calling its outcome a gate verdict would be
        # a claim about tests that were never run.
        verdict = {**verdict, "verdict": f"DESCRIPTIVE ({args.plan})",
                   "reason": f"plan '{args.plan}' is not the §8 gate plan; the "
                             "counts stand on their own and no gate verdict is implied"}
    if args.only_cells:
        # A repair run sees a subset by construction, so its "verdict" would be a
        # statement about cells that were deliberately not run. Say so instead.
        verdict = {"verdict": "PARTIAL", "reason": f"repair run of {len(plan)} cells; "
                   "the gate verdict comes from the full plan, not from this",
                   "repaired_cells": args.only_cells, **{k: v for k, v in verdict.items()
                                                         if k not in ("verdict", "reason")}}
    print("\n" + comparison_table(results))
    print(f"\nGATE (block A): {verdict['verdict']} — {verdict['reason']}")
    if not verdict["complete"]:
        print(f"INCOMPLETE: {verdict['cells_run']}/{verdict['cells_planned']} cells ran. "
              "The verdict describes only those; the plan was not finished.")
        for cell in verdict["failed_cells"]:
            print(f"   missing: {cell['dataset']} {cell['test']} — {cell['error'][:70]}")
        for cell in verdict.get("not_started", []):
            print(f"   not started: {cell}")
        repair = ",".join([f"{c['dataset']}:{c['test']}" for c in verdict["failed_cells"]]
                          + verdict.get("not_started", []))
        print(f"   repair with: --only-cells {repair}  (or the same plan with --resume)")

    snapshot(verdict)
    print(f"wrote {out_path}")
    if os.path.exists(call_log):
        print(f"wrote {call_log} ({sum(1 for _ in open(call_log, encoding='utf-8'))} calls)")
    if args.free_weights_after and args.mock == "none" and args.convert_fp16:
        print("[disk] nothing to free: the float16 copy was removed once the model was loaded")
    elif args.free_weights_after and args.mock == "none":
        if verdict["complete"]:
            free_weights(args.model)
        else:
            print("[disk] run incomplete: weights kept for the repair run")
    return 0 if verdict["verdict"] == "PASS" else 1


def free_weights(model_name):
    """Delete a model's files from the Hugging Face cache.

    A hosted session has one disk for every model it downloads. The Nemo pair
    (about 49 GB of checkpoints) fitted beside each other; the Nemo pair
    followed by the YandexGPT pair (another 32 GB) may not. With this, each
    model's checkpoint is removed once its run is written, and the next model
    queued on the card downloads into the space. Never fatal: whatever goes
    wrong here, the results are already on disk.
    """
    import shutil
    try:
        from huggingface_hub import scan_cache_dir
        cache = scan_cache_dir()
        repos = [r for r in cache.repos if r.repo_id == model_name and r.repo_type == "model"]
        if not repos:
            print(f"[disk] {model_name} not found in the cache; nothing freed", flush=True)
            return
        strategy = cache.delete_revisions(*(rev.commit_hash for r in repos for rev in r.revisions))
        strategy.execute()
        free = shutil.disk_usage(os.path.dirname(str(repos[0].repo_path))).free
        print(f"[disk] freed {strategy.expected_freed_size / 1e9:.1f} GB of {model_name}; "
              f"{free / 1e9:.1f} GB free on the cache disk", flush=True)
    except Exception as error:  # noqa: BLE001 — the run is written; report and move on
        print(f"[disk] weights of {model_name} not freed: {type(error).__name__}: {error}",
              flush=True)


def versions():
    """What actually ran. §9 pins requirements; a rented image may ignore them."""
    import platform
    from importlib import metadata
    out = {"python": platform.python_version(), "platform": platform.platform()}
    for package in ("numpy", "pandas", "scipy", "torch", "transformers", "tokenizers",
                    "sentencepiece", "tabmemcheck", "jellyfish", "accelerate", "bitsandbytes"):
        try:  # not every package exposes __version__, but all expose metadata
            out[package] = metadata.version(package)
        except Exception:
            out[package] = None
    return out


if __name__ == "__main__":
    sys.exit(main())
