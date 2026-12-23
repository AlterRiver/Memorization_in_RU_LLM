"""What the models know of two classifications, measured on the content (paper section 5.3).

OKVED 2, names from codes. The answer is the first line of the response. On the
records whose prompt shows no description of the class:

  right     the answer is the name of the class asked for;
  wording   it is, word for word, an official name of the classification, of
            whichever class, that the prompt does not show;
  nearest   of all official names, the one nearest to the answer is the right one;
  division  the nearest official name (similarity from 0.6) belongs to the
            two-digit division of the code asked for; beside it, the count
            expected if the answers were dealt to other records.

ICD-10, row completion, exact names of the next entry, by what the prompt shows:

  far       the name lies at distance 0.5 or more from every name in the prompt;
  new word  far, and at least one content word of the name appears in no name of
            the prompt. Words match if they share their first letters (all but
            the last, at most five), so that case endings do not count as new.
            The place-of-occurrence phrases of the external causes ("At home",
            each printed over 200 times) name no entry and are left out.

The same split of the OKVED 2 rows is reported beside it. Every measure is
compared by the exact within-query exchange test of src/okved_descriptions.py
against the three base families of the other models, and Holm's correction runs
over all tests of the section. The measures were chosen after all runs reported
in the paper; wording was then fixed for the next session by AMENDMENT_14. The
four base checkpoints of that session (BASES) stay out of the tests above; they
have the tests of the amendment's part A, McNemar on the wording measure.

    python src/content_measures.py --okved okved2.csv --mkb mkb10_v2.csv \\
        --out results/content_measures_<stamp>.json
"""
import argparse
import collections
import csv
import glob
import json
import os
import re

import numpy as np
from rapidfuzz import process
from rapidfuzz.distance import Levenshtein
from scipy import stats

from far_bin_words import NAME, SMALL, answers, fields, name_of
from okved_descriptions import FEATURE, IDENT, RECORD, RESIDUAL, ROOT, exchange_p, family, first_line, logs
from prefix_baseline import block_index, load_rows
from rescore_calls import norm_lev
from run_mirror import CLOSE, plain

GENERIC = re.compile(r"(друг|проч|уточн|неуточн|вид|форм)")
BASES = ("mistralai/Mistral-Nemo-Base-2407", "Qwen/Qwen2.5-7B", "meta-llama/Llama-3.1-8B", "ai-forever/ruGPT-3.5-13B")
RUSSIAN_BASES = ("yandex/YandexGPT-5-Lite-8B-pretrain", "ai-sage/GigaChat-20B-A3B-base")
REPEATED = 50               # an ICD-10 name printed more often than this names no entry
LONG = 60
NEAR = 0.9


def words(name):
    found = re.findall(r"[а-яa-z]+", name.lower().replace("ё", "е"))
    return [w for w in found if len(w) > 2 and w not in SMALL and not GENERIC.match(w)]


def same(a, b):
    """Do two words share their first letters: all but the last, at most five, at least three?"""
    return len(os.path.commonprefix([a, b])) >= max(3, min(5, len(a) - 1, len(b) - 1))


def new_word(name, shown):
    pool = {w for s in shown for w in words(s)}
    return any(not any(same(w, v) for v in pool) for w in words(name))


def mcnemar(a, b):
    up, down = sum(x and not y for x, y in zip(a, b)), sum(y and not x for x, y in zip(a, b))
    return {"model_only": up, "other_only": down,
            "p": float(stats.binomtest(up, up + down).pvalue) if up + down else 1.0}


def base_models(hits):
    """Part A of AMENDMENT_14: base against base, on the wording measure."""
    new = [m for m in BASES[:3] if m in hits]
    parts = {"russian_pretrained_base_vs_multilingual_base": [(r, m) for r in RUSSIAN_BASES for m in new],
             "rugpt_vs_multilingual_base": [(BASES[3], m) for m in new] if BASES[3] in hits else []}
    out = {}
    for name, pairs in parts.items():
        tests = {f"{a} vs {b}": mcnemar(hits[a], hits[b]) for a, b in pairs}
        for key, p in holm({k: t["p"] for k, t in tests.items()}).items():
            tests[key]["p_holm"] = p
        out[name] = tests
    return out


def compare(hits):
    """hits: model -> list of bool, on the same queries -> tests of the Russian-pretrained models."""
    hits = {m: h for m, h in hits.items() if m not in BASES}
    others = [m for m in hits if family(m)]
    n = len(next(iter(hits.values())))
    fams = [[any(hits[m][q] for m in others if family(m) == f) for q in range(n)]
            for f in sorted({family(m) for m in others})]
    out = {}
    for m in hits:
        if family(m):
            continue
        pairs = {o: mcnemar(hits[m], hits[o]) for o in others}
        out[m] = {"exchange_p": exchange_p(hits[m], fams), "mcnemar": pairs}
    return out


def by_model(test):
    """model -> its OKVED 2 calls of one test, once per prompt, in one order for all models."""
    calls = {}
    for _, part in logs():
        for c in part:
            if c.get("test") == test and (test != "row" or c.get("kind") == "prompt"):
                calls.setdefault(c["model"], {})[c["prompt"]] = c
    full = max(len(v) for v in calls.values())
    for m in [m for m, v in calls.items() if len(v) < full]:
        print(f"[incomplete] {m}: {len(calls.pop(m))} of {full} {test} calls, left out")
    return {m: [v[p] for p in sorted(v)] for m, v in calls.items()}


def dealt(asked, answered, codes):
    """Hits expected if each answer were dealt to the other records of its section, whose letter the prompt shows."""
    total = 0.0
    for i, a in enumerate(answered):
        others = [j for j in range(len(codes)) if j != i and codes[j][0] == codes[i][0]]
        total += sum(asked[j] in a for j in others) / len(others) if others else 0
    return total


def okved_codes(path):
    """Names from codes: per model the four measures, and the raw marks."""
    with open(path, encoding="utf-8-sig", newline="") as f:
        table = {r["Идентификатор"].strip(): r for r in csv.DictReader(f)}
    code = {i: r["Код"].strip() for i, r in table.items()}
    official = collections.defaultdict(set)
    for i, r in table.items():
        official[plain(r[FEATURE])].add(code[i])
    listed = list(official)
    lengths = np.array([len(n) for n in listed])
    division = lambda c: c[1:3]  # noqa: E731
    group = lambda c: c[1:].replace(".", "")[:3]  # noqa: E731
    out, marks = {}, {k: {} for k in ("right", "wording", "nearest", "division")}
    for model, feature in by_model("feature").items():
        row, near, asked, seen = collections.Counter(), [], [], collections.Counter()
        codes, named = [], []
        got = {k: [] for k in marks}
        for c in feature:
            target = c["prompt"].strip().split("\n\n")[-1]
            if RECORD.search(target).group(2).strip() != "nan":
                continue
            ident = IDENT.search(target).group(1)
            said, shown = plain(first_line(c)), " ".join(c["prompt"].lower().replace("ё", "е").split())
            sims = 1 - process.cdist([said], listed, scorer=Levenshtein.distance)[0] / np.maximum(lengths, len(said))
            best = [listed[k] for k in np.flatnonzero(sims == sims.max())] if said else []
            wording = said in official and said not in shown
            got["wording"].append(wording)
            got["right"].append(said == plain(table[ident][FEATURE]))
            got["nearest"].append(len(best) == 1 and code[ident] in official[best[0]])
            near.append({division(k) for n in best for k in official[n]} if said and sims.max() >= CLOSE else set())
            asked.append(division(code[ident]))
            got["division"].append(asked[-1] in near[-1])
            row["close"] += 1 - Levenshtein.normalized_distance(said, plain(table[ident][FEATURE])) >= CLOSE
            row["close_other_class"] += (said in official and not got["right"][-1] and
                                         1 - Levenshtein.normalized_distance(said, plain(table[ident][FEATURE])) >= CLOSE)
            row["wording_long"] += wording and len(said) >= LONG
            row["wording_template"] += wording and RESIDUAL in said
            row["wording_right_division"] += wording and got["division"][-1]
            row["wording_right"] += wording and got["right"][-1]
            row["right_template"] += got["right"][-1] and RESIDUAL in said
            seen[said] += wording
            codes.append(code[ident])
            named.append({group(k) for k in official[said]} if wording else set())
            row["wording_right_group"] += group(code[ident]) in named[-1]
            # one or two letters off an official name: what composing, rather than recalling, would leave
            row["wording_near_miss"] += bool(said) and said not in official and sims.max() >= NEAR
        n = len(asked)
        for k in marks:
            marks[k][model] = got[k]
        out[model] = {"n": n, **{k: sum(v) for k, v in got.items()}, **{k: int(v) for k, v in row.items()},
                      "wording_distinct": sum(v > 0 for v in seen.values()),
                      "wording_right_group_expected": dealt([group(k) for k in codes], named, codes),
                      "division_expected_in_section": dealt(asked, near, codes),
                      "asked_five_digits_or_more": sum(len(k[1:].replace(".", "")) >= 5 for k in codes),
                      "division_expected": sum(asked[j] in near[i] for i in range(n) for j in range(n) if i != j) / (n - 1)}
    return {"official_names": len(listed), "models": out}, marks


def icd_rows(path):
    said = answers()
    index = block_index(load_rows(path))
    full = max(len(v) for v in said.values())
    for m in [m for m, v in said.items() if len(v) < full]:
        print(f"[incomplete] {m}: {len(said.pop(m))} of {full} ICD-10 rows, left out")
    prompts = list(next(iter(said.values())))
    truth = {p: name_of(index[p][1]) for p in prompts}
    with open(path, encoding="utf-8-sig") as f:
        printed = collections.Counter(name_of(r) for r in f.read().split("\n") if r.strip() and len(fields(r)) > NAME)
    names = {p: [name_of(r) for r in p.split("\n")] for p in prompts}
    far = [p for p in prompts if min(norm_lev(truth[p], n) for n in names[p]) >= 0.5]
    entry = [p for p in prompts if printed[truth[p]] < REPEATED]
    fresh = [p for p in entry if new_word(truth[p], names[p])]
    sets = {"far": far, "far_entry": [p for p in far if p in entry], "far_new_word": [p for p in far if p in fresh],
            "new_word_any_distance": fresh}
    hits = {k: {m: [said[m][p] == truth[p] for p in q] for m in said} for k, q in sets.items()}
    return {"place_phrases_in_far_bin": len(far) - len(sets["far_entry"]),
            "queries": {k: len(q) for k, q in sets.items()},
            "models": {m: {k: sum(hits[k][m]) for k in sets} for m in said}}, hits


def okved_rows(path):
    """The far bin of the OKVED 2 row test and its new words."""
    with open(path, encoding="utf-8-sig", newline="") as f:
        table = list(csv.reader(f))
    at, ident, table = table[0].index(FEATURE), table[0].index("Идентификатор"), table[1:]
    place = {tuple(r[ident].strip() for r in table[i:i + 8]): i for i in range(len(table) - 8)}
    parse = lambda text: [r for r in csv.reader(text.strip("\n").split("\n")) if len(r) > at]  # noqa: E731
    said, truth, shown = {}, {}, {}
    for model, calls in by_model("row").items():
        for c in calls:
            p = c["prompt"]
            rows = parse(p)
            truth[p] = table[place[tuple(r[ident].strip() for r in rows)] + 8][at].strip()
            shown[p] = [r[at].strip() for r in rows]
            reply = parse(c["response"].strip().split("\n")[0]) if c["response"].strip() else []
            said.setdefault(model, {})[p] = reply[0][at].strip() if reply else ""
    far = [p for p in truth if min(norm_lev(truth[p], n) for n in shown[p]) >= 0.5]
    sets = {"far": far, "far_new_word": [p for p in far if new_word(truth[p], shown[p])]}
    hits = {k: {m: [said[m][p] == truth[p] for p in q] for m in said} for k, q in sets.items()}
    return {"queries": {k: len(q) for k, q in sets.items()},
            "models": {m: {k: sum(hits[k][m]) for k in sets} for m in said}}, hits


def holm(ps):
    order, out, worst = sorted(ps, key=ps.get), {}, 0.0
    for rank, key in enumerate(order):
        worst = max(worst, min(1.0, ps[key] * (len(ps) - rank)))
        out[key] = worst
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--okved", required=True)
    ap.add_argument("--mkb", required=True)
    ap.add_argument("--out", required=True)
    args = ap.parse_args()
    codes, code_hits = okved_codes(args.okved)
    icd, icd_hits = icd_rows(args.mkb)
    rows, row_hits = okved_rows(args.okved)
    tests = {f"okved_{k}": compare(v) for k, v in code_hits.items()}
    tests.update({f"icd_{k}": compare(v) for k, v in icd_hits.items()})
    side = {f"okved_rows_{k}": compare(v) for k, v in row_hits.items()}
    family_of_tests = ("icd_far", "icd_far_new_word", "okved_right", "okved_wording", "okved_nearest", "okved_division")
    adjusted = holm({(t, m): r["exchange_p"] for t in family_of_tests for m, r in tests[t].items()})
    for (t, m), p in adjusted.items():
        tests[t][m]["exchange_p_holm"] = p
    out = {"_what": __doc__.split("\n\n")[0], "test": "exact within-query exchange against three base families, two-sided",
           "holm_family": {"measures": family_of_tests, "tests": len(adjusted)},
           "base_models": base_models(code_hits["wording"]),
           "okved_codes": codes, "icd_rows": icd, "okved_rows": rows, "tests": {**tests, **side}}
    with open(args.out, "w", encoding="utf-8") as f:
        json.dump(out, f, ensure_ascii=False, indent=1)
    for name, part in (("OKVED 2 codes", codes), ("ICD-10 rows", icd), ("OKVED 2 rows", rows)):
        print(name, {k: v for k, v in part.items() if k != "models"})
        for m, v in part["models"].items():
            print("  ", m.split("/")[1][:28].ljust(28), {k: round(x, 1) if isinstance(x, float) else x for k, x in v.items()})
    for t, r in out["tests"].items():
        print(t, {m.split("/")[1][:22]: (float(f"{v['exchange_p']:.2g}"), float(f"{v.get('exchange_p_holm', -1):.2g}"),
                                         float(f"{max(x['p'] for x in v['mcnemar'].values()):.2g}")) for m, v in r.items()})


if __name__ == "__main__":
    main()
