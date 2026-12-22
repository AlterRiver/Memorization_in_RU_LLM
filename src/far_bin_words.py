"""The ICD-10 far bin (paper §5.3): shared entries, a paired test, and words.

The far bin holds the row-completion queries whose true next name lies at
normalized edit distance 0.5 or more from every name in the prompt.

1. Without the frozen ICD-10 file the true names of most far queries are not in
   the repository, but those that the six models outside the Russian-pretrained
   group wrote can be found: SHARED lists three official names, and their hits
   in the committed logs add up to the stored total of each of the six models
   (asserted), so they are all of these models' far hits. Every
   Russian-pretrained model wrote all three too. This fixes the overlap of
   every pair, hence exact McNemar tests, and the exact within-query exchange
   test of okved_descriptions.py, with related models counted once.
2. With --csv (the frozen mkb10_v2.csv) each far query is also classified by
   whether every content word of the true name already stands in the prompt
   names, compared by five-letter stems; the rule never reads an answer.

Exploratory, written on 2026-12-22 after every run.

    python src/far_bin_words.py --out results/far_bin_words_<stamp>.json [--csv mkb10_v2.csv]
"""
import argparse
import csv
import glob
import json
import os
import re

from scipy import stats

from okved_descriptions import ROOT, exchange_p, family
from rescore_calls import norm_lev

NAME, CODE = 3, 2
FAR = "[0.50, 1.01)"
SHARED = {"N43.3": "Сперматоцеле", "E78.4": "Гиперлипидемия неуточненная",
          "Q30.3": "Другие врожденные аномалии носа"}       # last code in the prompt: true next name
GENERIC = re.compile(r"(друг|проч|уточн|неуточн)")
SMALL = {"при", "без", "для", "или", "под", "над", "его", "как"}


def fields(line):
    try:
        values = next(csv.reader([line]))
    except (csv.Error, StopIteration):
        return []
    return [v.strip() for v in values]


def name_of(line):
    values = fields(line)
    return values[NAME] if len(values) > NAME else ""


def stems(name):
    words = re.findall(r"[а-яa-z]+", name.lower().replace("ё", "е"))
    return {w[:5] for w in words if len(w) > 2 and w not in SMALL and not GENERIC.match(w)}


def answers():
    """model -> {prompt: name in the first line of the answer}"""
    out = {}
    for path in sorted(glob.glob(os.path.join(ROOT, "results", "calls_exposure_1_*_completion_*.jsonl"))):
        with open(path, encoding="utf-8") as f:
            for line in f:
                c = json.loads(line)
                if c.get("dataset") == "mkb10_v2.csv" and c.get("test") == "row" and c.get("kind") == "prompt":
                    response = c["response"].strip("\n").split("\n")[0] if c["response"].strip() else ""
                    out.setdefault(c["model"] if "model" in c else path, {})[c["prompt"].strip()] = name_of(response)
    return out


def stored_far():
    """model -> (names in the far bin, queries), from the scoring against the frozen file"""
    from paper_tables import SEQ_LABEL, latest, load
    bins = load(latest("sequence_recall_*.json"))["datasets"]["mkb10_v2.csv"]["bins"]
    return {SEQ_LABEL[k]: (b[FAR]["name"], b[FAR]["n"]) for k, b in bins.items()}


def compare(hits, far):
    """The exchange test and McNemar of every Russian-pretrained model."""
    others = [m for m in hits if family(m)]
    fams = [[any(hits[m][q] for m in others if family(m) == f) for q in far]
            for f in sorted({family(m) for m in others})]
    out = {}
    for m in hits:
        if family(m):
            continue
        mine = [hits[m][q] for q in far]
        pairs = {}
        for o in others:
            a = sum(x and not hits[o][q] for x, q in zip(mine, far))
            b = sum(hits[o][q] and not x for x, q in zip(mine, far))
            pairs[o] = {"model_only": a, "other_only": b,
                        "p": stats.binomtest(a, a + b).pvalue if a + b else 1.0}
        out[m] = {"hits": sum(mine), "exchange_p": exchange_p(mine, fams), "mcnemar": pairs}
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--csv", default=None)
    ap.add_argument("--out", required=True)
    args = ap.parse_args()
    said, stored = answers(), stored_far()
    said = {next(m for m in stored if m.replace("/", "_") in k.replace("/", "_")): v for k, v in said.items()}
    prompts = list(next(iter(said.values())))
    assert all(list(v) == prompts for v in said.values()), "prompts differ between models"
    n_far = {n for _, n in stored.values()}.pop()

    # 1. the shared entries
    shared = {}
    for prompt in prompts:
        rows = [fields(r) for r in prompt.split("\n")]
        truth = SHARED.get(rows[-1][CODE])
        if truth:
            assert min(norm_lev(truth, r[NAME]) for r in rows) >= 0.5, truth
            shared[prompt] = truth
    assert len(shared) == len(SHARED)
    shared_hits = {m: {t: said[m][p] == t for p, t in shared.items()} for m in said}
    for m, h in shared_hits.items():
        if family(m):
            assert sum(h.values()) == stored[m][0], f"{m}: {h} against {stored[m][0]} stored far hits"
        else:
            assert all(h.values()), m
    # the Russian-pretrained models' further hits fall on queries where no other
    # model scores; which queries they are does not matter for these tests
    far = list(SHARED.values()) + list(range(n_far - len(SHARED)))
    hits = {}
    for m, h in shared_hits.items():
        extra = stored[m][0] - sum(h.values())
        hits[m] = {**h, **{i: i < extra for i in range(n_far - len(SHARED))}}
    result = {"_what": __doc__.split("\n\n")[0], "far_queries": n_far,
              "shared_entries": {t: [m for m in said if shared_hits[m][t]] for t in SHARED.values()},
              "test": "exact within-query exchange against three base families, two-sided; exact McNemar per pair",
              "models": compare(hits, far)}

    # 2. new words, with the frozen file
    if args.csv:
        from prefix_baseline import block_index, load_rows
        index = block_index(load_rows(args.csv))
        truth = {p: name_of(index[p][1]) for p in prompts if p in index}
        truth = {p: t for p, t in truth.items() if t}
        far_q = [p for p, t in truth.items() if min(norm_lev(t, name_of(r)) for r in p.split("\n")) >= 0.5]
        shown = [p for p in far_q if stems(truth[p]) <= set().union(*(stems(name_of(r)) for r in p.split("\n")))]
        new = [p for p in far_q if p not in shown]
        real = {m: {p: said[m][p] == truth[p] for p in far_q} for m in said}
        result["words"] = {"located": len(truth), "far": len(far_q),
                           "agrees_with_stored_scoring": len(far_q) == n_far and all(
                               sum(real[m].values()) == stored[m][0] for m in real),
                           "all_words_shown": len(shown),
                           "new_word": len(new),
                           "hits_all_words_shown": {m: sum(real[m][p] for p in shown) for m in real},
                           "hits_new_word": {m: sum(real[m][p] for p in new) for m in real},
                           "new_word_tests": compare(real, new)}
        print({k: v for k, v in result["words"].items() if k != "new_word_tests"})
    for m, r in result["models"].items():
        print(m, r["hits"], f"exchange p={r['exchange_p']:.2g}",
              {o.split("/")[1][:12]: (v["model_only"], v["other_only"], round(v["p"], 4)) for o, v in r["mcnemar"].items()})
    with open(args.out, "w", encoding="utf-8") as f:
        json.dump(result, f, ensure_ascii=False, indent=1)


if __name__ == "__main__":
    main()
