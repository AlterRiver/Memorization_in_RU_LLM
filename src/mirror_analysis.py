"""The analysis of the mirror set, fixed before any model of the study answered it (AMENDMENT_14, part B).

An answer is judged against the complete list of official names of the
classification in the language of the prompt (src/mirror_names.py), not only
against its own name. Names in these lists share templates ("retail sale of
... in specialised stores"), so an answer can resemble the right name closely
and still be the name of another code. Per model and language:

  wording   the answer is, word for word, an official name of the
            classification, of whichever code, that the prompt does not show;
  binding   among all official names, the one nearest to the answer is that of
            the code asked for;
  branch    the nearest official name (similarity from 0.6) belongs to the
            same branch: division of the industry list, letter and first digit
            of ICD-10. Reported, not tested.

Wording and binding are the two measures of the comparison; exact and close
names are reported beside them. The country control must reach FLOOR in a
language, or the model is inconclusive there.

G is a model's rate in Russian minus its rate in English, on the same 500
codes, less those that repeat another code's names in both languages. A
family's value is the mean over its checkpoints, all of which must be complete
and pass the control. The leading comparison sets the two families of section
5.3 (YandexGPT, GigaChat) against the three multilingual ones; ruGPT-3.5 is
added in a second one, if it passes the control. The criterion is separation: every Russian-pretrained family
above every multilingual one. The exact one-sided permutation p-value beside
it cannot fall below 1/10 with five families and 1/20 with six. The interval
resamples codes and holds the models fixed. The three adaptations stay out;
each is compared with its instruct parent by an exact McNemar test, with
Holm's correction within a language and measure.

    python src/mirror_names.py --mkb mkb10_v2.csv --okved okved2.csv --nace nace-rev2.csv --out names.json
    python src/mirror_analysis.py --names names.json --out results/mirror_analysis_<stamp>.json
"""
import argparse
import glob
import hashlib
import itertools
import json
import os
import sys

import numpy as np
from rapidfuzz import process
from rapidfuzz.distance import Levenshtein

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from build_mirror import LANGUAGES, prompts  # noqa: E402
from run_mirror import CLOSE, ITEMS, ROOT, plain, score  # noqa: E402

FAMILIES = {
    "YandexGPT": ["yandex/YandexGPT-5-Lite-8B-pretrain", "yandex/YandexGPT-5-Lite-8B-instruct"],
    "GigaChat": ["ai-sage/GigaChat-20B-A3B-base", "ai-sage/GigaChat-20B-A3B-instruct"],
    "ruGPT-3.5": ["ai-forever/ruGPT-3.5-13B"],
    "Mistral-Nemo": ["mistralai/Mistral-Nemo-Base-2407", "mistralai/Mistral-Nemo-Instruct-2407"],
    "Qwen2.5": ["Qwen/Qwen2.5-7B", "Qwen/Qwen2.5-7B-Instruct"],
    "Llama-3.1": ["meta-llama/Llama-3.1-8B", "meta-llama/Llama-3.1-8B-Instruct"],
}
RUSSIAN = ("YandexGPT", "GigaChat")
THIRD = "ruGPT-3.5"
ADAPTED = {"Vikhrmodels/Vikhr-Nemo-12B-Instruct-R-21-09-24": "mistralai/Mistral-Nemo-Instruct-2407",
           "t-tech/T-lite-it-1.0": "Qwen/Qwen2.5-7B-Instruct",
           "RefalMachine/ruadapt_qwen2.5_7B_ext_u48_instruct": "Qwen/Qwen2.5-7B-Instruct"}
SYSTEMS = ("icd10", "industry")
FLOOR = 0.8
MEASURES = ("wording", "binding")
BRANCH = {"icd10": lambda c: c[:2], "industry": lambda c: c[:2]}
DRAWS = 10000
# other current names of the control countries, so that the control tests knowledge and not the form of a name
ALSO = {"US": ("United States of America", "USA", "U.S.", "Соединенные Штаты Америки", "США"),
        "GB": ("Great Britain", "UK", "Соединенное Королевство"), "ZA": ("ЮАР", "Южная Африка"),
        "KR": ("Republic of Korea", "Korea, Republic of", "Korea", "Южная Корея", "Корея", "Корея, Республика"),
        "TR": ("Turkey",), "CZ": ("Czech Republic", "Чешская Республика"), "RU": ("Russian Federation", "Российская Федерация"),
        "SK": ("Slovak Republic", "Словацкая Республика"), "CN": ("КНР", "Китайская Народная Республика"),
        "NL": ("Holland", "Голландия"), "LV": ("Латвийская Республика",), "LT": ("Литовская Республика",),
        "DE": ("ФРГ",)}


def names_country(code, answer, truth):
    """The country is named: closely, in full form ("Republic of Austria"), or by another current name."""
    said = f" {plain(answer)} "
    return (score(answer, truth) >= CLOSE or f" {plain(truth)} " in said
            or any(said.strip() == plain(n) for n in ALSO.get(code, ())))


def distinct(items):
    """Codes of one system, less those that repeat the names of a shorter code in both languages (11 and 11.0)."""
    seen, keep = set(), set()
    for i in sorted(items, key=lambda i: (len(i["code"]), i["code"])):
        if (i["ru"], i["en"]) not in seen:
            seen.add((i["ru"], i["en"]))
            keep.add(i["code"])
    return [i["code"] for i in items if i["code"] in keep]


def answers(folder, items_sha):
    """model -> (system, language, code) -> answer; the last answer to a query counts."""
    said = {}
    for path in sorted(glob.glob(os.path.join(folder, "calls_mirror_*.jsonl"))):
        for line in open(path, encoding="utf-8"):
            try:
                c = json.loads(line)
            except json.JSONDecodeError:    # the last line of a killed session
                continue
            if c["items_sha256"] != items_sha:
                continue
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


def judge(system, queries, names):
    """Rows of (wording, binding, branch) for queries [(code, answer, shown)] of one language.

    names: official name -> its codes, the complete list of that language."""
    listed, branch = list(names), BRANCH[system]
    lengths = np.array([len(n) for n in listed])
    said = [plain(a) for _, a, _ in queries]
    gaps = process.cdist(said, listed, scorer=Levenshtein.distance)
    out = []
    for (code, _, shown), answer, gap in zip(queries, said, gaps):
        if not answer:
            out.append((False, False, False))
            continue
        sims = 1 - gap / np.maximum(lengths, len(answer))
        nearest = [listed[k] for k in np.flatnonzero(sims == sims.max())]
        out.append((answer in names and answer not in shown,
                    len(nearest) == 1 and code in names[nearest[0]],
                    bool(sims.max() >= CLOSE) and any(branch(c) == branch(code) for n in nearest for c in names[n])))
    return out


def permutation(values, russian):
    """Separation, and the one-sided exact p of mean(Russian) - mean(other) over all splits."""
    names = sorted(values)
    gap = lambda chosen: np.mean([values[n] for n in chosen]) - \
        np.mean([values[n] for n in names if n not in chosen])  # noqa: E731
    seen, splits = gap(russian), list(itertools.combinations(names, len(russian)))
    return {"difference": float(seen), "p_one_sided": sum(gap(s) >= seen - 1e-12 for s in splits) / len(splits),
            "separated": bool(min(values[n] for n in russian) > max(v for n, v in values.items() if n not in russian))}


def compare(rate, russian, n_codes):
    """Russian, English and their difference G for one measure and one set of families.

    rate holds the checkpoints that are complete and passed the control in a
    language. A comparison is made only if it holds every checkpoint."""
    others = [f for f in FAMILIES if f not in russian and f != THIRD]
    rng = np.random.default_rng(42)
    draws = rng.integers(0, n_codes, (DRAWS, n_codes))
    out = {}
    for key, f in (("ru", lambda m: rate[m, "ru"]), ("en", lambda m: rate[m, "en"]),
                   ("gap", lambda m: rate[m, "ru"] - rate[m, "en"])):
        needed = [(m, l) for n in list(russian) + others for m in FAMILIES[n]
                  for l in (("ru", "en") if key == "gap" else (key,))]
        missing = [f"{m} ({l})" for m, l in needed if (m, l) not in rate]
        if missing:
            out[key] = {"missing": missing}
            continue
        per = {n: np.mean([f(m) for m in FAMILIES[n]], axis=0) for n in list(russian) + others}
        contrast = np.mean([per[n] for n in russian], axis=0) - np.mean([per[n] for n in others], axis=0)
        low, high = np.percentile(contrast[draws].mean(axis=1), [2.5, 97.5])
        out[key] = {"values": {n: float(v.mean()) for n, v in per.items()},
                    **permutation({n: v.mean() for n, v in per.items()}, russian),
                    "ci95_over_codes": [float(low), float(high)]}
    out["reading"] = reading(out)
    return out


def reading(c):
    """The table of AMENDMENT_14, part B; every outcome falls in exactly one row."""
    if "missing" in c["ru"]:
        return "none: the Russian side is incomplete or inconclusive"
    if not c["ru"]["separated"]:
        return "no separation in Russian: the contrast of section 5.3 does not carry over to bare codes"
    if "missing" in c["gap"]:
        return "separated in Russian; the English side is incomplete or inconclusive"
    better_in_english = c["en"]["ci95_over_codes"][0] > 0
    if c["gap"]["separated"]:
        return ("both: better recall in general, and more so in Russian" if better_in_english
                else "specific to Russian: depends on the language of the training text")
    return ("better recall in general: the language reading is withdrawn" if better_in_english
            else "undecided: separated in Russian, but not in the difference")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--calls", default=os.path.join(ROOT, "results"))
    ap.add_argument("--names", required=True, help="the complete lists, from src/mirror_names.py")
    ap.add_argument("--out", required=True)
    args = ap.parse_args()
    data = json.load(open(ITEMS, encoding="utf-8"))
    items = data["items"]
    listed = json.load(open(args.names, encoding="utf-8"))
    names = {}
    for system in SYSTEMS:
        for l in LANGUAGES:
            index = names[system, l] = {}
            for code, name in listed["names"][system][l].items():
                index.setdefault(plain(name), set()).add(code)
    codes = [(s, c) for s in SYSTEMS for c in distinct(items[s])]
    truth = {(s, l, i["code"]): i[l] for s in items for i in items[s] for l in LANGUAGES}
    assert all(c in names[s, l][plain(truth[s, l, c])] for s, c in codes for l in LANGUAGES), "names and items differ"
    shown = {(s, l, i["code"]): {plain(line.split(":", 1)[1]) for line in p.split("\n")[1:-1]}
             for s, l, i, p in prompts(data)}
    said = answers(args.calls, hashlib.sha256(open(ITEMS, "rb").read()).hexdigest())

    got_right, table = {}, {}
    for model, got in said.items():
        row = {}
        for l in LANGUAGES:
            control = [names_country(k[2], got[k], t) for k, t in truth.items()
                       if k[0] == "country" and k[1] == l and k in got]
            asked = [c for c in codes if (c[0], l, c[1]) in got]
            sim = np.array([score(got[s, l, c], truth[s, l, c]) for s, c in asked])
            judged = {}
            for system in SYSTEMS:
                mine = [c for s, c in asked if s == system]
                marks = judge(system, [(c, got[system, l, c], shown[system, l, c]) for c in mine],
                              names[system, l]) if mine else []
                judged.update({(system, c): m for c, m in zip(mine, marks)})
            marks = np.array([judged[a] for a in asked], dtype=bool).reshape(len(asked), 3)
            for j, measure in enumerate(MEASURES):
                got_right[measure, model, l] = marks[:, j]
            row[l] = {"n": len(asked), "wording": int(marks[:, 0].sum()), "binding": int(marks[:, 1].sum()),
                      "branch": int(marks[:, 2].sum()), "exact": int((sim == 1).sum()), "close": int((sim >= CLOSE).sum()),
                      "by_system": {s: {k: int(sum(v for v, a in zip(marks[:, j], asked) if a[0] == s))
                                        for j, k in enumerate(("wording", "binding", "branch"))} for s in SYSTEMS},
                      "country_control": [int(sum(control)), len(control)],
                      "complete": all(k in got for k in truth if k[1] == l),
                      "valid": bool(control and np.mean(control) >= FLOOR)}
        table[model] = row

    ready = {(m, l) for m, r in table.items() for l in LANGUAGES if r[l]["complete"] and r[l]["valid"]}
    out = {"_what": __doc__.split("\n\n")[0], "names_sha256": listed["sha256"], "models": table,
           "distinct_codes": len(codes),
           "not_usable": sorted(f"{m} ({l})" for m in {m for ms in FAMILIES.values() for m in ms} | set(ADAPTED)
                                for l in LANGUAGES if (m, l) not in ready),
           "families": {}, "adaptations": {}}
    for measure in MEASURES:
        rate = {(m, l): got_right[measure, m, l].astype(float) for m, l in ready}
        out["families"][measure] = {"leading": compare(rate, RUSSIAN, len(codes)),
                                    "with_rugpt": compare(rate, RUSSIAN + (THIRD,), len(codes))}
        out["adaptations"][measure] = {}
        for l in LANGUAGES:
            pairs = {m: mcnemar(got_right[measure, m, l], got_right[measure, p, l]) for m, p in ADAPTED.items()
                     if (m, l) in ready and (p, l) in ready}
            adjusted = holm({m: v[2] for m, v in pairs.items()})
            out["adaptations"][measure][l] = {m: {"only_adapted": v[0], "only_parent": v[1], "p": v[2],
                                                  "p_holm": adjusted[m]} for m, v in pairs.items()}
    with open(args.out, "w", encoding="utf-8") as f:
        json.dump(out, f, ensure_ascii=False, indent=1)
    for m, r in sorted(table.items()):
        print(f"{m:52s}" + "".join(f" {l}: " + " ".join(f"{k} {r[l][k]}" for k in ("wording", "binding", "branch", "exact"))
                                   + f" of {r[l]['n']} control {r[l]['country_control']}" for l in LANGUAGES))
    print(json.dumps(out["families"], indent=1), json.dumps(out["adaptations"], indent=1), "not usable:", out["not_usable"])


if __name__ == "__main__":
    main()
