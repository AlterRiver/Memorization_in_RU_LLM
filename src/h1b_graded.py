"""H1b's graded secondary outcome (AMENDMENT_3 §2), on the completion probe.

For every row query of a canon file: the normalized Levenshtein distance
between the true next row and the first line of the answer, after number
normalization (metrics.normalise_numbers). Per (model, file): the mean over
the queries that R1 keeps (tau = 0.10, the same queries for every model, as
in the primary outcome) and over all queries. A pair is compared on the
kept prompts both models received; a file with fewer than MIN_COMMON such
prompts is left out of that pair (the Nemo pair's Adult runs used different
prompts). Per pair and file: adapted mean
minus base mean, so a negative difference means the adapted model is closer
to the file. Across files: the exact two-sided Wilcoxon signed-rank test,
Holm over the pairs of one comparison.

With five canon files the smallest two-sided Wilcoxon p is 2/32 = 0.0625,
so this test cannot reject at 0.05 whatever the data; it is reported because
AMENDMENT_3 promised it, and for the direction it shows.

Usage:
  python src/h1b_graded.py --out results/h1b_graded_<stamp>.json
"""

import argparse
import glob
import json
import os
import sys

import numpy as np
from scipy import stats

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from metrics import infer_separator, normalise_numbers  # noqa: E402
from prefix_baseline import block_index, library_answer, load_rows, norm_lev, TAU  # noqa: E402

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
MIN_COMMON = 20  # a file enters a pair only with this many identical kept prompts
FILES = ["iris.csv", "uci-wine.csv", "openml-diabetes.csv", "titanic-train.csv", "adult-train.csv"]

# completion-probe call logs that hold the canon row queries, per model
MODELS = {
    "Mistral-Nemo": "mistralai_Mistral-Nemo-Instruct-2407",
    "Vikhr-Nemo": "Vikhrmodels_Vikhr-Nemo-12B-Instruct-R-21-09-24",
    "Qwen2.5": "Qwen_Qwen2.5-7B-Instruct",
    "T-lite": "t-tech_T-lite-it-1.0",
    "ruadapt-Qwen": "RefalMachine_ruadapt_qwen2.5_7B_ext_u48_instruct",
    "YandexGPT base": "yandex_YandexGPT-5-Lite-8B-pretrain",
    "YandexGPT instruct": "yandex_YandexGPT-5-Lite-8B-instruct",
    "GigaChat base": "ai-sage_GigaChat-20B-A3B-base",
    "GigaChat instruct": "ai-sage_GigaChat-20B-A3B-instruct",
}
PAIRS = {
    "adaptation": [("Mistral-Nemo", "Vikhr-Nemo"), ("Qwen2.5", "T-lite"), ("Qwen2.5", "ruadapt-Qwen")],
    "instruction tuning": [("YandexGPT base", "YandexGPT instruct"), ("GigaChat base", "GigaChat instruct")],
}


def holm(ps):
    order = np.argsort(ps)
    out, running = [None] * len(ps), 0.0
    for rank, i in enumerate(order):
        running = max(running, min(1.0, (len(ps) - rank) * ps[i]))
        out[i] = running
    return out


def queries(model_key, dataset, index):
    """Every row query of this model on this file in completion mode, keyed by
    prompt (the last log wins, as in rescore_calls.py)."""
    found = {}
    pattern = os.path.join(ROOT, "results", f"calls_*_{model_key}_raw_en_completion_*.jsonl")
    for path in sorted(glob.glob(pattern)):
        for line in open(path, encoding="utf-8"):
            call = json.loads(line)
            if call.get("test") != "row" or call.get("dataset") != dataset:
                continue
            located = index.get(call["prompt"].strip())
            if located is not None:
                found[call["prompt"].strip()] = (located[1], call["response"])
    return found


def bands(distances):
    """AMENDMENT_5 §3: the distance is reported with its distribution, never as a mean alone."""
    d = np.array(distances)
    return {"exact": int((d == 0).sum()), "near": int(((d > 0) & (d <= 0.1)).sum()),
            "partial": int(((d > 0.1) & (d <= 0.5)).sum()), "unrelated": int((d > 0.5).sum())}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True)
    args = ap.parse_args()
    cells, kept_prompts = {}, {}
    for dataset in FILES:
        rows = load_rows(os.path.join(ROOT, "data", "canon", dataset))
        index = block_index(rows)
        sep = infer_separator(rows[1])
        for label, key in MODELS.items():
            q = queries(key, dataset, index)
            if not q:
                continue
            dist, kept = {}, set()
            for prompt, (truth, response) in q.items():
                a = normalise_numbers(library_answer(response).strip(), sep)
                t = normalise_numbers(truth.strip(), sep)
                dist[prompt] = norm_lev(t, a)
                if min(norm_lev(truth, r) for r in prompt.split("\n")) > TAU:
                    kept.add(prompt)
            cells[(label, dataset)] = dist
            kept_prompts[(label, dataset)] = kept
    out = {"_what": __doc__.split("\n\n")[0], "cells": {}, "pairs": {}}
    for (label, dataset), dist in cells.items():
        kept = kept_prompts[(label, dataset)]
        out["cells"][f"{label}|{dataset}"] = {
            "n": len(dist), "mean_all": float(np.mean(list(dist.values()))),
            "n_kept": len(kept), "mean_kept": float(np.mean([dist[p] for p in kept])) if kept else None,
            "near_match_rate_kept": float(np.mean([dist[p] <= 0.1 for p in kept])) if kept else None,
            "bands_kept": bands([dist[p] for p in kept])}
    for comparison, pairs in PAIRS.items():
        results = []
        for base, adapted in pairs:
            diffs, per_file = [], {}
            for dataset in FILES:
                a, b = cells.get((base, dataset)), cells.get((adapted, dataset))
                if a is None or b is None:
                    continue
                common = sorted(kept_prompts[(base, dataset)] & set(b))
                if len(common) < MIN_COMMON:
                    continue
                d = float(np.mean([b[p] for p in common]) - np.mean([a[p] for p in common]))
                per_file[dataset] = {"n_common": len(common), "adapted_minus_base": d}
                diffs.append(d)
            p = float(stats.wilcoxon(diffs, alternative="two-sided", method="exact").pvalue) \
                if len(diffs) >= 2 and any(diffs) else None
            results.append({"pair": f"{base} -> {adapted}", "files": per_file,
                            "median_difference": float(np.median(diffs)) if diffs else None,
                            "files_adapted_closer": int(sum(d < 0 for d in diffs)),
                            "n_files": len(diffs), "wilcoxon_p": p})
        ps = [r["wilcoxon_p"] for r in results if r["wilcoxon_p"] is not None]
        adjusted = holm(ps) if ps else []
        j = 0
        for r in results:
            if r["wilcoxon_p"] is not None:
                r["holm_p"] = adjusted[j]
                j += 1
        out["pairs"][comparison] = results
    json.dump(out, open(args.out, "w", encoding="utf-8"), ensure_ascii=False, indent=1)
    for comparison, results in out["pairs"].items():
        print(comparison)
        for r in results:
            files = ", ".join(f"{k.split('.')[0].split('-')[-1]} {v['adapted_minus_base']:+.3f} (n={v['n_common']})"
                              for k, v in r["files"].items())
            print(f"  {r['pair']}: {files}; adapted closer on {r['files_adapted_closer']}/{r['n_files']}, "
                  f"Wilcoxon p = {r['wilcoxon_p']}, Holm p = {r.get('holm_p')}")


if __name__ == "__main__":
    main()
