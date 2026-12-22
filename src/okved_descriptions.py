"""OKVED 2 names from codes, split by whether the record shows a description.

The feature-completion prompt gives every field of a record except its name.
For part of the records one of those fields is the official description of
the class, which often paraphrases the name. A name written for such a record
can be composed from the description, so only the records without one ask for
the name from the code alone.

The true names are read from the committed prompts: every record that any
model was shown, as a feature-completion example or as a row of the
row-completion test, carries its name. That identifies 175 of the 250 target
records without the frozen CSV. With --csv (the frozen okved2.csv) all 250
are identified. The split was made on 2026-12-22, after every run, and is
exploratory.

    python src/okved_descriptions.py --out results/okved_descriptions_<stamp>.json
"""
import argparse
import csv
import glob
import json
import os
import re

from scipy import stats

from rescore_calls import feature_response, library_feature_value

ROOT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..")
FEATURE = "Наименование"
RECORD = re.compile(r"Код = (\S+?), Описание = (.*?), Описание \(окончание\) = ", re.S)
CODE = re.compile(r"[A-U]\d{2}(\.\d+)*$")
FROM_SCRATCH = ("yandex/", "ai-sage/")


def logs():
    for path in sorted(glob.glob(os.path.join(ROOT, "results", "calls_exposure_*_completion_*.jsonl"))):
        with open(path, encoding="utf-8") as f:
            calls = [json.loads(line) for line in f if "okved2.csv" in line]
        calls = [c for c in calls if c.get("dataset") == "okved2.csv"]
        if calls:
            yield path, calls


def names_from_csv(path):
    with open(path, encoding="utf-8", newline="") as f:
        return {r["Код"].strip(): r[FEATURE].strip() for r in csv.DictReader(f)}


def names_from_prompts(all_calls):
    names = {}
    for calls in all_calls:
        for c in calls:
            if c.get("test") == "feature":
                for record in c["prompt"].split("\n\n"):
                    m, parts = RECORD.search(record), record.split(FEATURE + " = ")
                    if m and len(parts) > 1:
                        names[m.group(1)] = parts[-1].strip()
            elif c.get("test") == "row":
                for line in c["prompt"].strip().split("\n"):
                    values = next(csv.reader([line]))
                    at = [i for i, v in enumerate(values) if CODE.match(v)]
                    if at and at[0] + 1 < len(values):
                        names.setdefault(values[at[0]], values[at[0] + 1].strip())
    return names


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--csv", default=None)
    ap.add_argument("--out", required=True)
    args = ap.parse_args()

    loaded = list(logs())
    names = names_from_csv(args.csv) if args.csv else names_from_prompts([c for _, c in loaded])
    models, prompts = {}, None
    for path, calls in loaded:
        feature = [c for c in calls if c.get("test") == "feature"]
        if not feature:
            continue
        shown = [c["prompt"] for c in feature]
        assert prompts is None or shown == prompts, f"prompts differ in {path}"
        prompts = shown
        row = {"log": os.path.basename(path), "no_description": [0, 0], "description": [0, 0],
               "unidentified": 0}
        for c in feature:
            code, text = RECORD.search(c["prompt"].strip().split("\n\n")[-1]).groups()
            if code not in names:
                row["unidentified"] += 1
                continue
            cell = row["no_description" if text.strip() == "nan" else "description"]
            cell[1] += 1
            cell[0] += library_feature_value(feature_response(c), FEATURE) == names[code]
        name = calls[0].get("model") or os.path.basename(path)
        models[name] = row

    def group(name):
        return "from scratch" if any(k.strip("/") in name for k in FROM_SCRATCH) else "other"
    others = {k: [sum(v[k][i] for m, v in models.items() if group(m) == "other") for i in (0, 1)]
              for k in ("no_description", "description")}
    for m, v in models.items():
        v["group"] = group(m)
        if v["group"] == "from scratch":
            for k in ("no_description", "description"):
                a, n = v[k]
                b, w = others[k]
                v["fisher_p_" + k] = float(stats.fisher_exact([[a, n - a], [b, w - b]])[1])
        print(f"{m:58s} no description {v['no_description']}  description {v['description']}"
              f"  unidentified {v['unidentified']}  "
              + "  ".join(f"{k[9:]} p={v[k]:.2g}" for k in v if k.startswith("fisher")))
    print("other models pooled", others)
    with open(args.out, "w", encoding="utf-8") as f:
        json.dump({"_what": __doc__.split("\n\n")[0], "names_from": args.csv or "committed prompts",
                   "test": "two-sided Fisher exact test against the pooled others",
                   "others_pooled": others, "models": models}, f, ensure_ascii=False, indent=1)


if __name__ == "__main__":
    main()
