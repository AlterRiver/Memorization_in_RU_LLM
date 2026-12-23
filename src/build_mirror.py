"""The mirror set: the same codes with their official names in Russian and English.

Section 5.3 of the paper finds that the Russian-pretrained models name entries
of Russian classifiers that the other models do not. Two readings remain: they
saw more classifier text in Russian, or they recall such text better in any
language. The mirror set separates them. Every code in it has an official name
in both languages:

  icd10     ICD-10, the WHO English edition of 2019 (icd.who.int) and the
            Russian edition (the frozen mkb10_v2.csv);
  industry  NACE Rev. 2 in English (Eurostat's list, pinned copy) and OKVED 2
            in Russian (the frozen okved2.csv), which is harmonized with NACE
            down to four digits;
  country   ISO 3166-1 alpha-2 codes of the G20 and EU states with the common
            country names of Unicode CLDR: a control that every model should
            pass in both languages, so that a low rate elsewhere is not a
            failure of the format.

A prompt is one title line, five example lines "code: name", and the code asked
for. The examples of a code are the same in both languages, are drawn from
other branches of the classifier, and give no neighbor of the target, so the
name has to come from the model. Left out before sampling: codes flagged with
a dagger or an asterisk, codes whose name has a colon in either edition (the
subcategories of a neoplasm are printed as modifiers of the parent's name, and
the two editions assemble them differently), and division 85, education, where
OKVED 2 numbers its groups differently from NACE. Sampling is seeded; the output holds every
code, both names and the example codes, and `prompts()` rebuilds the text.

Usage (the inputs are not redistributed; the output is what a session reads):
  python src/build_mirror.py --mkb mkb10_v2.csv --okved okved2.csv \\
      --nace nace-rev2.csv --out data/mirror/mirror_items.json
"""
import argparse
import concurrent.futures
import csv
import hashlib
import json
import os
import random
import re
import time
import urllib.request

SEED = 42
N_EXAMPLES = 5
WHO = "https://icd.who.int/browse10/2019/en/"
NACE_SOURCE = ("https://raw.githubusercontent.com/datasets/nace/"
               "4b50364adaf6c06b5a99722638a30e5493b192a4/data/nace-rev2.csv")
TITLE = {
    ("icd10", "en"): "International Classification of Diseases, 10th revision (ICD-10)",
    ("icd10", "ru"): "Международная классификация болезней, 10-й пересмотр (МКБ-10)",
    ("industry", "en"): "Statistical classification of economic activities (NACE Rev. 2)",
    ("industry", "ru"): "Общероссийский классификатор видов экономической деятельности (ОКВЭД 2)",
    ("country", "en"): "Country codes (ISO 3166-1 alpha-2)",
    ("country", "ru"): "Коды стран (ISO 3166-1 alpha-2)",
}
LANGUAGES = ("ru", "en")
G20 = "AR AU BR CA CN DE FR GB ID IN IT JP KR MX RU SA TR US ZA".split()
EU = "AT BE BG CY CZ DE DK EE ES FI FR GR HR HU IE IT LT LU LV MT NL PL PT RO SE SI SK".split()


def prompts(data):
    """Every query in the order it is asked: (system, language, item, prompt)."""
    for system in data["order"]:
        items = data["items"][system]
        names = {i["code"]: i for i in items}
        for item in items:
            for language in LANGUAGES:
                lines = [TITLE[system, language]]
                lines += [f"{c}: {names[c][language]}" for c in item["examples"]]
                yield system, language, item, "\n".join(lines + [f"{item['code']}:"])


def who_children(code):
    url = f"{WHO}JsonGetChildrenConcepts?ConceptId={code}&useHtml=false&showAdoptedChildren=false"
    for attempt in range(4):
        try:
            with urllib.request.urlopen(url, timeout=30) as r:
                rows = json.loads(r.read())
            return {x["ID"]: x["label"][len(x["ID"]):].strip() for x in rows}
        except OSError:
            time.sleep(2 * (attempt + 1))
    raise RuntimeError(f"no answer for {code}")


def who_many(codes):
    """The children of several codes, four requests at a time."""
    with concurrent.futures.ThreadPoolExecutor(4) as pool:
        return dict(zip(codes, pool.map(who_children, codes)))


def who_categories():
    """English names of the three-character categories, through the browser's tree."""
    found, level = {}, "I II III IV V VI VII VIII IX X XI XII XIII XIV XV XVI XVII XVIII XIX XX XXI".split()
    while level:
        deeper = []
        for labels in who_many(level).values():
            for child, label in labels.items():
                (deeper.append(child) if "-" in child else found.update({child: label}))
        level = deeper
    return found


def rows(path):
    with open(path, encoding="utf-8-sig", newline="") as f:
        return list(csv.DictReader(f))


def clean(name):
    """One line; the St Petersburg export prints a backslash for some semicolons."""
    return " ".join(name.replace("\\", ";").split())


def unique(pairs):
    seen, twice = {}, set()
    for code, name in pairs:
        (twice.add(code) if code in seen else seen.update({code: name}))
    return {c: n for c, n in seen.items() if c not in twice}


def icd10(path, per_level, rng):
    """Half three-character categories, half four-character subcategories, present in both editions."""
    ru = unique((r["Код состояния по МКБ"].strip(), clean(r["Наименование"]))
                for r in rows(path) if r["Статус"] == "Актуальный"
                and not r['Дополнительный флаг (1 "+", 2 "*")'].strip())
    ru = {c: n for c, n in ru.items() if ":" not in n}
    top = {c: n for c, n in who_categories().items() if ":" not in n}
    shared = sorted(c for c in ru if c in top)
    picked = [(c, ru[c], top[c]) for c in rng.sample(shared, per_level)]
    pool = sorted(c for c in ru if re.fullmatch(r"[A-Z]\d\d\.\d", c) and c[:3] in top)
    rng.shuffle(pool)
    children, deep = who_many(sorted({c[:3] for c in pool[:3 * per_level // 2]})), []
    for code in pool:
        if len(deep) == per_level:
            break
        if code[:3] not in children:
            children[code[:3]] = who_children(code[:3])
        if ":" not in children[code[:3]].get(code, ":"):
            deep.append((code, ru[code], children[code[:3]][code]))
    return picked + deep, {"categories_shared": len(shared), "subcategories_eligible": len(pool)}


def industry(okved, nace, total, rng):
    ru = unique((r["Код позиции"].strip(), clean(r["Наименование"]))
                for r in rows(okved) if r["Статус"] == "Актуальный" and r["Код позиции"].strip())
    en = unique((r["code"], " ".join(r["title"].split())) for r in rows(nace) if r["level"] != "section")
    shared = sorted(c for c in set(ru) & set(en) if c[:2] != "85" and ":" not in ru[c] + en[c])
    return [(c, ru[c], en[c]) for c in rng.sample(shared, total)], {"shared": len(shared)}


def countries():
    from babel import Locale
    ru, en = Locale("ru").territories, Locale("en").territories
    return [(c, ru[c], en[c]) for c in sorted(set(G20 + EU))], {"shared": len(set(G20 + EU))}


BRANCH = {"icd10": lambda c: c[0], "industry": lambda c: c[:2], "country": lambda c: c}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--mkb", required=True)
    ap.add_argument("--okved", required=True)
    ap.add_argument("--nace", required=True, help=NACE_SOURCE)
    ap.add_argument("--out", required=True)
    args = ap.parse_args()

    rng = random.Random(SEED)
    drawn = {"icd10": icd10(args.mkb, 125, rng), "industry": industry(args.okved, args.nace, 250, rng),
             "country": countries()}
    data = {"_what": __doc__.split("\n\n")[0], "seed": SEED, "order": ["country", "icd10", "industry"],
            "sources": {"mkb10_v2.csv": hashlib.sha256(open(args.mkb, "rb").read()).hexdigest(),
                        "okved2.csv": hashlib.sha256(open(args.okved, "rb").read()).hexdigest(),
                        "nace-rev2.csv": hashlib.sha256(open(args.nace, "rb").read()).hexdigest(),
                        "nace_source": NACE_SOURCE, "who": WHO,
                        "attribution": "ICD-10, 2019: World Health Organization. NACE Rev. 2: Eurostat, CC BY 4.0. "
                                       "Country names: Unicode CLDR."},
            "eligible": {k: v[1] for k, v in drawn.items()}, "items": {}}
    for system, (picked, _) in drawn.items():
        rng.shuffle(picked)
        items = [{"code": c, "ru": ru, "en": en} for c, ru, en in picked]
        for item in items:
            apart = [i["code"] for i in items if BRANCH[system](i["code"]) != BRANCH[system](item["code"])]
            item["examples"] = rng.sample(apart, N_EXAMPLES)
        data["items"][system] = items
    os.makedirs(os.path.dirname(args.out), exist_ok=True)
    with open(args.out, "w", encoding="utf-8") as f:
        json.dump(data, f, ensure_ascii=False, indent=1)
    print({k: len(v) for k, v in data["items"].items()}, data["eligible"],
          sum(1 for _ in prompts(data)), "queries")


if __name__ == "__main__":
    main()
