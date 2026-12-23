"""The analysis of the mirror set, fixed before any model of the study answered it (AMENDMENT_14, part B).

Per model and language: close names (similarity from 0.6) and exact names of
the 500 ICD-10 and industry codes, beside the number of close names expected
if the answers were paired with the names of other codes. The country control
must reach FLOOR in a language, or the model is inconclusive there.

G is a model's rate of close names in Russian minus its rate in English, on
the same codes. A family's value is the mean over its checkpoints. The six
families are compared with an exact permutation test, three Russian-pretrained
against three multilingual; the smallest one-sided p-value it can give is 1/20.
The interval beside it resamples codes and holds the models fixed. The three
adaptations stay out of the test; each is compared with its instruct parent by
an exact McNemar test, with Holm's correction within a language.

    python src/mirror_analysis.py --out results/mirror_analysis_<stamp>.json
"""
import argparse
import glob
import itertools
import json
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from build_mirror import LANGUAGES  # noqa: E402
from run_mirror import CLOSE, ITEMS, ROOT, score  # noqa: E402

FAMILIES = {
    "YandexGPT": ["yandex/YandexGPT-5-Lite-8B-pretrain", "yandex/YandexGPT-5-Lite-8B-instruct"],
    "GigaChat": ["ai-sage/GigaChat-20B-A3B-base", "ai-sage/GigaChat-20B-A3B-instruct"],
    "ruGPT-3.5": ["ai-forever/ruGPT-3.5-13B"],
    "Mistral-Nemo": ["mistralai/Mistral-Nemo-Base-2407", "mistralai/Mistral-Nemo-Instruct-2407"],
    "Qwen2.5": ["Qwen/Qwen2.5-7B", "Qwen/Qwen2.5-7B-Instruct"],
    "Llama-3.1": ["meta-llama/Llama-3.1-8B", "meta-llama/Llama-3.1-8B-Instruct"],
}
RUSSIAN = ("YandexGPT", "GigaChat", "ruGPT-3.5")
ADAPTED = {"Vikhrmodels/Vikhr-Nemo-12B-Instruct-R-21-09-24": "mistralai/Mistral-Nemo-Instruct-2407",
           "t-tech/T-lite-it-1.0": "Qwen/Qwen2.5-7B-Instruct",
           "RefalMachine/ruadapt_qwen2.5_7B_ext_u48_instruct": "Qwen/Qwen2.5-7B-Instruct"}
SYSTEMS = ("icd10", "industry")
FLOOR = 0.8
MISMATCHED = 20             # names of other codes drawn per answer
DRAWS = 10000


def answers(folder):
    """model -> (system, language, code) -> answer; the last answer to a query counts."""
    said = {}
    for path in sorted(glob.glob(os.path.join(folder, "calls_mirror_*.jsonl"))):
        for line in open(path, encoding="utf-8"):
            c = json.loads(line)
            said.setdefault(c["model"], {})[c["system"], c["language"], c["code"]] = c["answer"]
    return said


def mcnemar(a, b):
    from scipy.stats import binomtest
    up, down = int((a & ~b).sum()), int((b & ~a).sum())
    return up, down, float(binomtest(up, up + down).pvalue) if up + down else 1.0


def holm(ps):
    order, out, worst = sorted(ps, key=ps.get), {}, 0.0
    for rank, key in enumerate(order):
        worst = max(worst, min(1.0, ps[key] * (len(ps) - rank)))
        out[key] = worst
    return out


def permutation(values):
    """One-sided exact p of mean(Russian) - mean(other) over all 3-of-6 splits."""
    names = sorted(values)
    gap = lambda chosen: np.mean([values[n] for n in chosen]) - \
        np.mean([values[n] for n in names if n not in chosen])  # noqa: E731
    seen = gap(RUSSIAN)
    splits = list(itertools.combinations(names, len(RUSSIAN)))
    return {"difference": float(seen), "p_one_sided": sum(gap(s) >= seen - 1e-12 for s in splits) / len(splits),
            "separated": bool(min(values[n] for n in RUSSIAN) > max(v for n, v in values.items() if n not in RUSSIAN))}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--calls", default=os.path.join(ROOT, "results"))
    ap.add_argument("--out", required=True)
    args = ap.parse_args()
    items = json.load(open(ITEMS, encoding="utf-8"))["items"]
    codes = [(s, i["code"]) for s in SYSTEMS for i in items[s]]
    truth = {(s, l, i["code"]): i[l] for s in items for i in items[s] for l in LANGUAGES}
    said = answers(args.calls)

    close, table = {}, {}
    for model, got in said.items():
        row = {"complete": all(k in got for k in truth)}
        for l in LANGUAGES:
            control = [score(got[k], t) >= CLOSE for k, t in truth.items() if k[0] == "country" and k[1] == l and k in got]
            asked = [c for c in codes if (c[0], l, c[1]) in got]
            sim = np.array([score(got[s, l, c], truth[s, l, c]) for s, c in asked])
            pick = np.random.default_rng(42)
            wrong = [score(got[s, l, c], truth[s, l, other]) >= CLOSE for s, c in asked
                     for other in pick.choice([o["code"] for o in items[s]], MISMATCHED) if other != c]
            close[model, l] = sim >= CLOSE
            row[l] = {"n": len(asked), "close": int((sim >= CLOSE).sum()), "exact": int((sim == 1).sum()),
                      "close_expected_mismatched": round(float(np.mean(wrong)) * len(asked), 2) if wrong else None,
                      "by_system": {s: [int(sum(v >= CLOSE for v, a in zip(sim, asked) if a[0] == s)),
                                        sum(a[0] == s for a in asked)] for s in SYSTEMS},
                      "country_control": [int(sum(control)), len(control)],
                      "valid": bool(control and np.mean(control) >= FLOOR)}
        table[model] = row

    ready = [m for m, r in table.items() if r["complete"] and r["ru"]["valid"] and r["en"]["valid"]]
    out = {"_what": __doc__.split("\n\n")[0], "models": table, "inconclusive": sorted(set(table) - set(ready))}
    members = {f: [m for m in ms if m in ready] for f, ms in FAMILIES.items()}
    if all(members.values()):
        rate = {(m, l): close[m, l].astype(float) for m in ready for l in LANGUAGES}
        per_code = {"ru": lambda m: rate[m, "ru"], "en": lambda m: rate[m, "en"],
                    "gap": lambda m: rate[m, "ru"] - rate[m, "en"]}
        rng = np.random.default_rng(42)
        draws = rng.integers(0, len(codes), (DRAWS, len(codes)))
        out["families"] = {}
        for key, f in per_code.items():
            by_family = {name: np.mean([f(m) for m in ms], axis=0) for name, ms in members.items()}
            contrast = np.mean([by_family[n] for n in RUSSIAN], axis=0) - \
                np.mean([v for n, v in by_family.items() if n not in RUSSIAN], axis=0)
            low, high = np.percentile(contrast[draws].mean(axis=1), [2.5, 97.5])
            out["families"][key] = {"values": {n: float(v.mean()) for n, v in by_family.items()},
                                    **permutation({n: v.mean() for n, v in by_family.items()}),
                                    "ci95_over_codes": [float(low), float(high)]}
    out["adaptations"] = {}
    for l in LANGUAGES:
        pairs = {m: mcnemar(close[m, l], close[p, l]) for m, p in ADAPTED.items()
                 if table.get(m, {}).get("complete") and table.get(p, {}).get("complete")}
        adjusted = holm({m: v[2] for m, v in pairs.items()})
        out["adaptations"][l] = {m: {"only_adapted": v[0], "only_parent": v[1], "p": v[2], "p_holm": adjusted[m]}
                                 for m, v in pairs.items()}
    with open(args.out, "w", encoding="utf-8") as f:
        json.dump(out, f, ensure_ascii=False, indent=1)
    for m, r in sorted(table.items()):
        print(f"{m:52s}" + "".join(f" {l}: close {r[l]['close']}/{r[l]['n']} (mismatched {r[l]['close_expected_mismatched']}) "
                                   f"exact {r[l]['exact']} control {r[l]['country_control']}" for l in LANGUAGES))
    print(json.dumps(out.get("families"), indent=1), json.dumps(out["adaptations"], indent=1), out["inconclusive"])


if __name__ == "__main__":
    main()
