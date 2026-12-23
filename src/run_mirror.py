"""Ask one model for the names of the mirror set (AMENDMENT_14, part B).

Same loading path as src/run_hf_gate.py: the pinned revision, nf4 on one card,
greedy decoding, raw text without a chat template. The queries come from
data/mirror/mirror_items.json (src/build_mirror.py), Russian and English
alternating, so an interrupted run holds both languages in equal number.

The answer is the text up to the first line break. Generation stops there, or
once the text holds LIMIT characters, whichever is earlier. The limit exceeds
the longest official name of both classifications in both languages (231), and
it is counted in characters, so that it is the same for every tokenizer: a
limit in tokens would cut Russian names shorter in the models whose tokenizers
split Russian words into more pieces. Scoring (`score`) is the similarity used for close names in the paper:
one minus the normalized edit distance, after lower-casing; an answer is close
from CLOSE, exact at equality.

Outputs, next to those of run_hf_gate.py:
  results/calls_mirror_<model>_<stamp>.jsonl   every prompt and answer
  results/mirror_<model>_<stamp>.json          counts, revision, load report

Usage:
  python src/run_mirror.py --model Qwen/Qwen2.5-7B --load-in-4bit --resume
"""
import argparse
import glob
import hashlib
import json
import os
import sys
import time

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from build_mirror import LANGUAGES, prompts  # noqa: E402

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
ITEMS = os.path.join(ROOT, "data", "mirror", "mirror_items.json")
CLOSE = 0.6
LIMIT = 240


def plain(name):
    return " ".join(name.lower().replace("ё", "е").split()).strip(" .;,\"«»")


def score(answer, truth):
    """Similarity of an answer to the official name, 0 to 1."""
    import jellyfish
    a, b = plain(answer), plain(truth)
    return 1 - jellyfish.levenshtein_distance(a, b) / max(len(a), len(b), 1)


def summary(calls):
    """Counts per system and language."""
    table = {}
    for c in calls:
        cell = table.setdefault(c["system"], {}).setdefault(
            c["language"], {"n": 0, "exact": 0, "close": 0, "blank": 0})
        cell["n"] += 1
        cell["exact"] += c["similarity"] == 1
        cell["close"] += c["similarity"] >= CLOSE
        cell["blank"] += not plain(c["answer"])
    return table


def load(args):
    """The model, as run_hf_gate.py loads it."""
    from run_hf_gate import ensure_environment, supply_hf_token
    ensure_environment()
    supply_hf_token()
    import torch
    from hf_llm import HFLLM
    lock = json.load(open(os.path.join(ROOT, "models.lock"), encoding="utf-8"))["models"]
    pinned = lock.get(args.model)
    if pinned is None and args.revision is None:
        sys.exit(f"[model] {args.model} is not pinned in models.lock")
    revision = args.revision or pinned["revision"]
    if bool((pinned or {}).get("custom_code")) != args.trust_remote_code:
        sys.exit(f"[model] --trust-remote-code must match models.lock for {args.model}")
    quantization = None
    if args.load_in_4bit:
        from transformers import BitsAndBytesConfig
        quantization = BitsAndBytesConfig(load_in_4bit=True, bnb_4bit_compute_dtype=torch.float16,
                                          bnb_4bit_quant_type="nf4", bnb_4bit_use_double_quant=True)
    if args.trust_remote_code:
        from hf_llm import preflight
        print(f"[preflight] {json.dumps(preflight(args.model, revision, trust_remote_code=True))}", flush=True)
    cuda = torch.cuda.is_available()
    common = dict(model_name=args.model, revision=revision, device="cuda" if cuda else "cpu",
                  quantization_config=quantization, device_map={"": 0} if cuda else None,
                  chat_mode=False, trust_remote_code=args.trust_remote_code)
    print(f"[model] loading {args.model} rev={revision}", flush=True)
    if args.convert_fp16:
        from convert_checkpoint import conversion_lock, convert, remove, target_dir
        folder = target_dir(args.model, revision)
        with conversion_lock() as waited:
            try:
                folder, manifest = convert(args.model, revision, out_dir=folder)
                llm = HFLLM(weights_dir=folder, conversion={**manifest, "lock_wait_minutes": round(waited / 60, 1)},
                            **common)
            finally:
                remove(folder)
    else:
        llm = HFLLM(**common)
    if llm.loaded_revision and llm.loaded_revision != revision:
        sys.exit(f"[model] loaded {llm.loaded_revision}, not the pinned {revision}")
    print(f"[model] loaded: {json.dumps(llm.load_report, ensure_ascii=False)}", flush=True)
    return llm, revision


def ask(llm, prompt):
    """Greedy continuation up to the first line break or LIMIT characters; (answer, raw text, tokens in)."""
    import torch
    from transformers import StoppingCriteria, StoppingCriteriaList
    from hf_llm import encode_prompt
    encoded = encode_prompt(llm.tokenizer, prompt, bool((llm.load_report.get("tokenizer") or {}).get("appends_eos")))
    ids = encoded["input_ids"].to(llm.model.device)
    start = ids.shape[1]

    class LineBreak(StoppingCriteria):
        def __call__(self, input_ids, scores, **kwargs):
            text = llm._decode(input_ids[0][start:])
            done = "\n" in text or len(text) >= LIMIT
            return torch.full((input_ids.shape[0],), done, device=input_ids.device, dtype=torch.bool)

    with torch.no_grad():
        out = llm.model.generate(input_ids=ids, attention_mask=torch.ones_like(ids), max_new_tokens=2 * LIMIT,
                                 do_sample=False, temperature=None, top_p=None, top_k=None,
                                 pad_token_id=llm.tokenizer.pad_token_id or llm.tokenizer.eos_token_id,
                                 stopping_criteria=StoppingCriteriaList([LineBreak()]), **llm._logits_kwargs)
    text = llm._decode(out[0][start:])
    return text.split("\n")[0].strip(), text, start


def finished(out_dir, model, items_sha):
    """Calls of an earlier run of this model on this item file, by query key."""
    done = {}
    for path in sorted(glob.glob(os.path.join(out_dir, f"calls_mirror_{model.replace('/', '_')}_*.jsonl"))):
        for line in open(path, encoding="utf-8"):
            try:
                c = json.loads(line)
            except json.JSONDecodeError:    # the last line of a killed session
                continue
            if c["items_sha256"] == items_sha:
                done[c["system"], c["language"], c["code"]] = c
    return done


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)
    ap.add_argument("--revision", default=None, help="for a test on a model outside models.lock")
    ap.add_argument("--load-in-4bit", action="store_true")
    ap.add_argument("--trust-remote-code", action="store_true")
    ap.add_argument("--convert-fp16", action="store_true")
    ap.add_argument("--stop-after-hours", type=float, default=None,
                    help="ask nothing after this hour of the session; the rest is resumable")
    ap.add_argument("--start-before-hours", type=float, default=None,
                    help="do not load the model after this hour of the session")
    ap.add_argument("--free-weights-after", action="store_true")
    ap.add_argument("--resume", action="store_true")
    ap.add_argument("--limit", type=int, default=None, help="queries per system, for a test")
    ap.add_argument("--out-dir", default=os.path.join(ROOT, "results"))
    args = ap.parse_args()

    from run_hf_gate import claim_stamp, free_weights, session_started_at, versions
    began, clock = session_started_at()
    hours = lambda: (time.time() - began) / 3600  # noqa: E731
    print(f"[session] {hours():.2f} h since the session started ({clock})", flush=True)
    if args.start_before_hours is not None and hours() > args.start_before_hours:
        print(f"[session] not started: allowed only in the first {args.start_before_hours} h", flush=True)
        return 0

    raw = open(ITEMS, "rb").read()
    items_sha = hashlib.sha256(raw).hexdigest()
    data = json.loads(raw)
    if args.limit:
        for system in data["items"]:
            keep = data["items"][system]
            data["items"][system] = keep[:args.limit] + [dict(i, skip=True) for i in keep[args.limit:]]
    queries = [q for q in prompts(data) if not q[2].get("skip")]
    done = finished(args.out_dir, args.model, items_sha) if args.resume else {}
    todo = [q for q in queries if (q[0], q[1], q[2]["code"]) not in done]
    print(f"[mirror] {len(queries)} queries, {len(done)} already answered", flush=True)
    if not todo:
        return 0

    llm, revision = load(args)
    os.makedirs(args.out_dir, exist_ok=True)
    stamp = claim_stamp(args.out_dir, f"mirror_{args.model.replace('/', '_')}")
    log_path = os.path.join(args.out_dir, f"calls_mirror_{args.model.replace('/', '_')}_{stamp}.jsonl")
    out_path = os.path.join(args.out_dir, f"mirror_{args.model.replace('/', '_')}_{stamp}.json")
    calls, stopped = list(done.values()), None

    def save():
        with open(out_path, "w", encoding="utf-8") as f:
            json.dump({"model": args.model, "revision_loaded": llm.loaded_revision, "revision_requested": revision,
                       "timestamp_utc": stamp, "items_sha256": items_sha, "queries_planned": len(queries),
                       "queries_answered": len(calls), "stopped_by": stopped, "close_from": CLOSE,
                       "load": llm.load_report, "versions": versions(), "results": summary(calls)},
                      f, ensure_ascii=False, indent=1)

    with open(log_path, "a", encoding="utf-8") as log:
        for k, (system, language, item, prompt) in enumerate(todo, 1):
            if args.stop_after_hours is not None and hours() > args.stop_after_hours:
                stopped = f"the session has run {args.stop_after_hours} h"
                print(f"[session] stopped: {stopped}; {len(todo) - k + 1} queries left", flush=True)
                break
            t0 = time.time()
            truth = item[language]
            answer, text, n_in = ask(llm, prompt)
            call = {"model": args.model, "revision_loaded": llm.loaded_revision, "items_sha256": items_sha,
                    "system": system, "language": language, "code": item["code"], "prompt": prompt, "truth": truth,
                    "answer": answer, "response": text, "similarity": round(score(answer, truth), 4),
                    "n_input_tokens": n_in, "max_characters": LIMIT, "cut": "\n" not in text and len(text) >= LIMIT, "seconds": round(time.time() - t0, 2)}
            calls.append(call)
            log.write(json.dumps(call, ensure_ascii=False) + "\n")
            log.flush()
            if k % 50 == 0 or k == len(todo):
                save()
                print(f"[mirror] {k}/{len(todo)} at {hours():.2f} h  {json.dumps(summary(calls))}", flush=True)
    save()
    for system, cells in summary(calls).items():
        print(f"{system:9s} " + "  ".join(f"{l}: close {cells[l]['close']}/{cells[l]['n']}, exact {cells[l]['exact']}"
                                          for l in LANGUAGES if l in cells))
    print(f"wrote {out_path}\nwrote {log_path}")
    if args.free_weights_after and not args.convert_fp16 and not stopped:
        free_weights(args.model)
    return 0


if __name__ == "__main__":
    sys.exit(main())
