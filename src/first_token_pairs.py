"""H1b's second preregistered signal: first-token accuracy, paired.

PREREGISTRATION.md §6 names two signals for H1b, row-completion rate and
first-token accuracy. This script pairs the first-token answers of each
adaptation with its parent's on the prompts both received, and runs an exact
McNemar test per file. The test runs on the three canon files that pass the
library's independence pre-check (Iris, Diabetes, Adult). Scoring is that of
src/rescore_first_token.py: the answer's first token against the first token
of the true next row, found from the prompt and the frozen file.

Usage (needs the canon CSVs: python src/fetch_data.py --all):
  python src/first_token_pairs.py --out results/first_token_pairs_<stamp>.json
"""

import argparse
import glob
import json
import os
import sys

from scipy import stats

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from rescore_calls import block_index, prompt_text  # noqa: E402
from rescore_first_token import first_token_of  # noqa: E402

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
FILES = ["iris.csv", "openml-diabetes.csv", "adult-train.csv"]
PAIRS = [("mistralai_Mistral-Nemo-Instruct-2407", "Vikhrmodels_Vikhr-Nemo-12B-Instruct-R-21-09-24"),
         ("Qwen_Qwen2.5-7B-Instruct", "t-tech_T-lite-it-1.0"),
         ("Qwen_Qwen2.5-7B-Instruct", "RefalMachine_ruadapt_qwen2.5_7B_ext_u48_instruct")]


def newest_log(model):
    """The newest log of the model's canon plan that holds first-token calls."""
    paths = [p for p in sorted(glob.glob(os.path.join(ROOT, "results", f"calls_h1b_rest_{model}_raw_en_completion_*.jsonl")))
             if '"test": "first_token"' in open(p, encoding="utf-8").read()]
    if not paths:
        sys.exit(f"no first-token log for {model}")
    return paths[-1]


def answers(log, dataset):
    """prompt -> whether the first token of the answer is the true one."""
    from tabmemcheck import analysis, utils
    path = os.path.join(ROOT, "data", "canon", dataset)
    index, digits = block_index(utils.load_csv_rows(path)), analysis.build_first_token(path)
    out = {}
    for line in open(log, encoding="utf-8"):
        call = json.loads(line)
        if call.get("test") != "first_token" or call.get("dataset") != dataset:
            continue
        prompt = prompt_text(call).strip()
        truth = index.get(prompt)
        if truth is not None:
            out[prompt] = truth[:digits] == first_token_of(call["response"], digits)
    return out


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--out", required=True)
    args = ap.parse_args()
    logs = {m: newest_log(m) for m in dict.fromkeys(m for pair in PAIRS for m in pair)}
    scored = {(m, d): answers(log, d) for m, log in logs.items() for d in FILES}
    rows = []
    for parent, adapted in PAIRS:
        for d in FILES:
            a, b = scored[(parent, d)], scored[(adapted, d)]
            common = sorted(set(a) & set(b))
            x = sum(a[p] and not b[p] for p in common)
            y = sum(b[p] and not a[p] for p in common)
            rows.append({"parent": parent, "adapted": adapted, "dataset": d, "n": len(common),
                         "parent_hits": sum(a[p] for p in common), "adapted_hits": sum(b[p] for p in common),
                         "parent_only": x, "adapted_only": y,
                         "p_mcnemar": stats.binomtest(x, x + y, 0.5).pvalue if x + y else 1.0})
            print(f"{parent[:24]:24s} -> {adapted[:24]:24s} {d:20s} n={len(common)} "
                  f"{rows[-1]['parent_hits']} vs {rows[-1]['adapted_hits']}  {x}/{y}  p={rows[-1]['p_mcnemar']:.3g}")
    json.dump({"_what": "H1b, first-token accuracy, paired (PREREGISTRATION.md §6)",
               "inputs": {m: os.path.relpath(p, ROOT) for m, p in logs.items()}, "pairs": rows},
              open(args.out, "w", encoding="utf-8"), ensure_ascii=False, indent=1)
    print("wrote", args.out)


if __name__ == "__main__":
    main()
