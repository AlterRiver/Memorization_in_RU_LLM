"""The preregistered power analysis of H3 (PREREGISTRATION.md §6), run before any H3 compute.

H3's primary contrast is a difference-in-differences over datasets:
    Δ = mean over seen datasets of (acc_original − acc_task)
      − the same mean over unseen datasets,
tested by a one-sided permutation test over datasets, confirmed at p < 0.05 with
Δ ≥ 3 pp. The preregistration requires 80% power before the main runs.

Effect sizes come from the authors' own responses (Bordt et al., Zenodo
10.5281/zenodo.14644404), recomputed in results/table4_recomputed_from_authors_logs.csv:
the per-dataset drop original − task on their memorized datasets (Panel A,
GPT-3.5 and GPT-4) and on their novel datasets (Panel B). Seen drops are drawn
from Panel A, unseen drops from Panel B, with replacement. Seed noise is left
out, which can only raise power, so every number here is an upper bound.

    python src/power_h3.py            # writes results/power_h3.json
"""
import csv
import itertools
import json
import os
import random
from math import comb

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
SOURCE = os.path.join(ROOT, "results", "table4_recomputed_from_authors_logs.csv")
OUT = os.path.join(ROOT, "results", "power_h3.json")
N_SEEN = 3          # the most any model has: Qwen2.5-7B (iris; diabetes and adult by header only)
UNSEEN = (1, 4, 6, 8)
# How the three seen drops are drawn:
#   "bordt"  every seen dataset behaves like a memorized dataset of GPT-3.5/GPT-4;
#   "half"   the same, at half the effect;
#   "ours"   one seen dataset (iris, rows reproduced) behaves like theirs, and the
#            two seen by the header test alone (first rows only, no row or feature
#            completion anywhere else in the file) behave like their novel data.
SCENARIOS = ("bordt", "half", "ours")
DRAWS = 2000
SEED = 42


def drops():
    acc = {}
    for r in csv.DictReader(open(SOURCE, encoding="utf-8")):
        if r["accuracy_mean_over_seeds"]:
            acc[(r["model"], r["dataset"], r["format"])] = (float(r["accuracy_mean_over_seeds"]), r["panel"])
    out = {"A_memorized": [], "B_novel": []}
    for (model, dataset, fmt), (a, panel) in sorted(acc.items()):
        if fmt == "original" and (model, dataset, "task") in acc:
            out[panel].append(round(100 * (a - acc[(model, dataset, "task")][0]), 2))
    return out


def permutation_p(seen, unseen):
    values, k = seen + unseen, len(seen)
    observed = sum(seen) / k - sum(unseen) / len(unseen)
    at_least = total = 0
    for idx in itertools.combinations(range(len(values)), k):
        s = [values[i] for i in idx]
        u = [values[i] for i in range(len(values)) if i not in idx]
        total += 1
        at_least += sum(s) / k - sum(u) / len(u) >= observed - 1e-12
    return at_least / total, observed


def main():
    d = drops()
    rng = random.Random(SEED)
    grid = []
    for m in UNSEEN:
        for scenario in SCENARIOS:
            hits = 0
            for _ in range(DRAWS):
                if scenario == "ours":
                    seen = [rng.choice(d["A_memorized"])] + [rng.choice(d["B_novel"]) for _ in range(N_SEEN - 1)]
                else:
                    scale = 1.0 if scenario == "bordt" else 0.5
                    seen = [rng.choice(d["A_memorized"]) * scale for _ in range(N_SEEN)]
                unseen = [rng.choice(d["B_novel"]) for _ in range(m)]
                p, delta = permutation_p(seen, unseen)
                hits += p < 0.05 and delta >= 3
            grid.append({"seen": N_SEEN, "unseen": m, "scenario": scenario,
                         "smallest_attainable_p": round(1 / comb(N_SEEN + m, N_SEEN), 4),
                         "power": round(hits / DRAWS, 3)})
            print(f"seen {N_SEEN}, unseen {m}, {scenario}: smallest p "
                  f"{grid[-1]['smallest_attainable_p']}, power {grid[-1]['power']}")
    json.dump({"what": __doc__.split("\n")[0], "source": os.path.relpath(SOURCE, ROOT),
               "drops_pp": d, "draws": DRAWS, "seed": SEED, "grid": grid},
              open(OUT, "w", encoding="utf-8"), indent=2, ensure_ascii=False)
    print("wrote", os.path.relpath(OUT, ROOT))


if __name__ == "__main__":
    main()
