"""OKVED 2 names from codes, split by whether the record shows a description.

The feature-completion prompt gives every field of a record except its name.
For part of the records one of those fields is the official description of
the class, which often paraphrases the name. A name written for such a record
can be composed from the description, so only the records without one ask for
the name from the code alone.

The true names are read from the committed prompts: every record that any
model was shown, as a feature-completion example or as a row of the
row-completion test, carries its name. Records are matched by their id, since
the file holds several versions of some codes. With --csv (the frozen
okved2.csv) all 250 targets are identified. The split was made on
2026-12-22, after every run, and is exploratory.

Per model and part, the script reports exact names under the library's
reading, the answers the library could not read, exact names when the first
line of every answer is read, and near matches (similarity = 1 - normalized
edit distance) beside the rate expected from mismatched names.

The test keeps the prompts paired and counts related models once: within each
query, the model is exchanged with the three base families of the other
models (Mistral, Qwen, Llama); a family scores if any of its members does.
The p-value is exact, twice the upper tail.

    python src/okved_descriptions.py --out results/okved_descriptions_<stamp>.json
"""
import argparse
import csv
import glob
import json
import os
import re

from rescore_calls import feature_response, library_feature_value, norm_lev

ROOT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..")
FEATURE = "Наименование"
RECORD = re.compile(r"Код = (\S+?), Описание = (.*?), Описание \(окончание\) = ", re.S)
IDENT = re.compile(r"Идентификатор = (\d+)")
CODE = re.compile(r"[A-U]\d{2}(\.\d+)*$")
FAMILY = {"mistralai/": "Mistral", "Vikhrmodels/": "Mistral", "Qwen/": "Qwen", "t-tech/": "Qwen",
          "RefalMachine/": "Qwen", "meta-llama/": "Llama"}
CUTS = (0.6, 0.7, 0.8, 0.9)
RESIDUAL = "не включенн"     # "... not elsewhere classified": a template, not a name to remember


def family(model):
    """The base family of a model outside the Russian-pretrained group, else None."""
    return next((f for prefix, f in FAMILY.items() if model.startswith(prefix)), None)


def exchange_p(hits, families):
    """Exact within-query exchange test of one model against the families.

    hits: bool per query; families: list of bool lists. Under the null the
    model's answer is exchangeable with the families' within each query, so its
    hit count is a sum of independent Bernoulli(h / units). Two-sided: 2 x tail."""
    dist = [1.0]
    for q, hit in enumerate(hits):
        h = hit + sum(f[q] for f in families)
        if h:
            p = h / (len(families) + 1)
            dist = [(dist[i] * (1 - p) if i < len(dist) else 0) + (dist[i - 1] * p if i else 0)
                    for i in range(len(dist) + 1)]
    return min(1.0, 2 * sum(dist[sum(hits):]))


def logs():
    for path in sorted(glob.glob(os.path.join(ROOT, "results", "calls_exposure_*_completion_*.jsonl"))):
        with open(path, encoding="utf-8") as f:
            calls = [json.loads(line) for line in f if "okved2.csv" in line]
        calls = [c for c in calls if c.get("dataset") == "okved2.csv"]
        if calls:
            yield path, calls


def names_from_csv(path):
    with open(path, encoding="utf-8-sig", newline="") as f:
        return {r["Идентификатор"].strip(): r[FEATURE].strip() for r in csv.DictReader(f)}


def names_from_prompts(all_calls):
    names = {}
    for calls in all_calls:
        for c in calls:
            if c.get("test") == "feature":
                for record in c["prompt"].split("\n\n"):
                    ident, parts = IDENT.search(record), record.split(FEATURE + " = ")
                    if ident and len(parts) > 1:
                        names[ident.group(1)] = parts[-1].strip()
            elif c.get("test") == "row":
                for line in c["prompt"].strip().split("\n"):
                    values = next(csv.reader([line]))
                    at = [i for i, v in enumerate(values) if CODE.match(v)]
                    if values[0].isdigit() and at and at[0] + 1 < len(values):
                        names.setdefault(values[0], values[at[0] + 1].strip())
    return names


def first_line(call):
    """The first line of the answer, without the field's name if it is there."""
    line = str(call["response"]).lstrip("\n ").split("\n")[0].strip()
    return re.sub(rf"^(?:.*?{FEATURE})?\s*=\s*", "", line).strip()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--csv", default=None)
    ap.add_argument("--out", required=True)
    args = ap.parse_args()

    loaded = list(logs())
    names = names_from_csv(args.csv) if args.csv else names_from_prompts([c for _, c in loaded])
    models, prompts, hits, near, parts, truth = {}, None, {}, {}, None, None
    for path, calls in loaded:
        feature = [c for c in calls if c.get("test") == "feature"]
        if not feature:
            continue
        shown = [c["prompt"] for c in feature]
        assert prompts is None or shown == prompts, f"prompts differ in {path}"
        if prompts is None:
            prompts = shown
            targets = [p.strip().split("\n\n")[-1] for p in prompts]
            truth = [names.get(IDENT.search(t).group(1)) for t in targets]
            bare = [RECORD.search(t).group(2).strip() == "nan" for t in targets]
            parts = {"no_description": [i for i, b in enumerate(bare) if b and truth[i]],
                     "description": [i for i, b in enumerate(bare) if not b and truth[i]]}
        name = calls[0].get("model") or os.path.basename(path)
        read = [library_feature_value(feature_response(c), FEATURE) for c in feature]
        first = [first_line(c) for c in feature]
        hits[name] = [r is not None and r == t for r, t in zip(read, truth)]
        near[name] = [t is not None and 1 - norm_lev(f.lower(), t.lower()) >= CUTS[0] for f, t in zip(first, truth)]
        row = {"log": os.path.basename(path), "group": "Russian-pretrained" if family(name) is None else "other"}
        for part, idx in parts.items():
            sim = [1 - norm_lev(first[i].lower(), truth[i].lower()) for i in idx]
            chance = [1 - norm_lev(first[i].lower(), truth[j].lower()) for i in idx for j in idx if i != j]
            row[part] = {"n": len(idx), "exact": sum(hits[name][i] for i in idx),
                         "unread": sum(read[i] is None for i in idx),
                         "exact_first_line": sum(first[i] == truth[i] for i in idx),
                         "residual_classes": sum(hits[name][i] and RESIDUAL in truth[i] for i in idx),
                         "near": {str(c): sum(s >= c for s in sim) for c in CUTS},
                         "near_expected_mismatched": {str(c): len(idx) * sum(s >= c for s in chance) / len(chance)
                                                      for c in CUTS}}
        models[name] = row

    others = [m for m in models if family(m)]
    pooled = {}
    for part, idx in parts.items():
        for key, score in (("exchange_p", hits), ("near_exchange_p", near)):
            fams = [[any(score[m][i] for m in others if family(m) == f) for i in idx]
                    for f in sorted(set(FAMILY.values()))]
            for m, row in models.items():
                if row["group"] != "other":
                    row[part][key] = exchange_p([score[m][i] for i in idx], fams)
        pooled[part] = {k: sum(models[m][part][k] for m in others) for k in ("exact", "n", "unread", "exact_first_line")}
    ours = [m for m in models if not family(m)]
    distinct = {i for m in ours for i in parts["no_description"] if hits[m][i]}
    summary = {"identified": sum(t is not None for t in truth), "targets": len(truth),
               "no_description_hits": sum(models[m]["no_description"]["exact"] for m in ours),
               "no_description_distinct_classes": len(distinct),
               "no_description_residual_hits": sum(models[m]["no_description"]["residual_classes"] for m in ours)}
    for m, row in models.items():
        for part in parts:
            r = row[part]
            print(f"{m:52s} {part:15s} {r['exact']}/{r['n']} unread {r['unread']} first line {r['exact_first_line']} "
                  f"near {list(r['near'].values())} p={r.get('exchange_p', float('nan')):.2g} near p={r.get('near_exchange_p', float('nan')):.2g}")
    print(pooled, summary)
    with open(args.out, "w", encoding="utf-8") as f:
        json.dump({"_what": __doc__.split("\n\n")[0], "names_from": args.csv or "committed prompts",
                   "test": "exact within-query exchange against three base families, two-sided",
                   "summary": summary, "others_pooled": pooled, "models": models}, f, ensure_ascii=False, indent=1)


if __name__ == "__main__":
    main()
