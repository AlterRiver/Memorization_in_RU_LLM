"""The complete lists of official names behind the mirror set, in both languages.

src/mirror_analysis.py compares an answer with every official name of the
classification, so it needs more than the 500 sampled codes. The lists hold
the codes present in both editions, under the cleaning rules of
src/build_mirror.py but without its exclusions. They are rebuilt from the
sources and not stored in the repository; AMENDMENT_14 records their hash.

    python src/mirror_names.py --mkb mkb10_v2.csv --okved okved2.csv \\
        --nace nace-rev2.csv --out names.json
"""
import argparse
import hashlib
import json

from build_mirror import clean, rows, unique, who_categories, who_children, who_many  # noqa: F401


def who_all(cache=None):
    """Three- and four-character codes of the WHO edition, 2019."""
    if cache:
        return json.load(open(cache, encoding="utf-8"))
    names = who_categories()
    for children in who_many(sorted(names)).values():
        names.update(children)
    return names


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--mkb", required=True)
    ap.add_argument("--okved", required=True)
    ap.add_argument("--nace", required=True)
    ap.add_argument("--who", default=None, help="an earlier download of the WHO names, to skip the crawl")
    ap.add_argument("--out", required=True)
    args = ap.parse_args()
    # a name printed twice for one code keeps its first form here: the list only has to be complete
    first = lambda pairs: {c: n for c, n in reversed(list(pairs))}  # noqa: E731
    icd_ru = first((r["Код состояния по МКБ"].strip(), clean(r["Наименование"])) for r in rows(args.mkb)
                   if r["Статус"] == "Актуальный")
    ind_ru = first((r["Код позиции"].strip(), clean(r["Наименование"])) for r in rows(args.okved)
                   if r["Статус"] == "Актуальный" and r["Код позиции"].strip())
    ind_en = first((r["code"], " ".join(r["title"].split())) for r in rows(args.nace) if r["level"] != "section")
    names = {}
    for system, ru, en in (("icd10", icd_ru, who_all(args.who)), ("industry", ind_ru, ind_en)):
        shared = sorted(set(ru) & set(en))
        names[system] = {"ru": {c: ru[c] for c in shared}, "en": {c: " ".join(en[c].split()) for c in shared}}
    digest = hashlib.sha256(json.dumps(names, ensure_ascii=False, sort_keys=True).encode()).hexdigest()
    with open(args.out, "w", encoding="utf-8") as f:
        json.dump({"_what": __doc__.split("\n\n")[0], "sha256": digest, "names": names}, f, ensure_ascii=False)
    print({s: len(v["ru"]) for s, v in names.items()}, digest)


if __name__ == "__main__":
    main()
