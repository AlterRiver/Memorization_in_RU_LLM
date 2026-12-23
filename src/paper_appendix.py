"""The paper's appendices, from the files in results/.

Appendix A gives every scored cell behind the verdicts of §5; Appendix B gives
the near-duplicate rule R1 at the four thresholds of AMENDMENT_7. Like
`src/paper_tables.py`, this reads only committed analysis outputs and
re-measures nothing.

Outputs (regenerated on every call):
  paper/tables/appendix_a1_canon.md   the canon, all four tests
  paper/tables/appendix_a2_h2.md      the H2 family, with detection limits
  paper/tables/appendix_a3_h2e*.md    the H2e family; its positives with Holm-adjusted p
  paper/tables/appendix_a4_bins_*.md  the ICD-10 and OKVED 2 distance bins
  paper/tables/appendix_b_tau.md      row completion at four thresholds
  paper/tables/appendix_c_files.md    digits per row and near-duplicate share of every file
  paper/numbers.json, key "appendix"  every number the appendices' text quotes

Usage:
  python src/paper_appendix.py
"""

import glob
import json
import os
import re
from collections import defaultdict

from scipy import stats

from paper_tables import (CANON, GROUP, LABEL, MODELS, RESULTS, ROOT, RU_EXPOSED, RU_OPEN,
                          SEQ_LABEL, header_verdicts, latest, library_zero, load, row_cells, stamp, write_table)

SHORT = {
    "mistralai/Mistral-Nemo-Instruct-2407": "Nemo",
    "Vikhrmodels/Vikhr-Nemo-12B-Instruct-R-21-09-24": "Vikhr",
    "Qwen/Qwen2.5-7B-Instruct": "Qwen",
    "t-tech/T-lite-it-1.0": "T-lite",
    "RefalMachine/ruadapt_qwen2.5_7B_ext_u48_instruct": "ruadapt",
    "meta-llama/Llama-3.1-8B-Instruct": "Llama",
    "allenai/OLMo-7B-hf": "OLMo",
    "yandex/YandexGPT-5-Lite-8B-pretrain": "YaGPT b",
    "yandex/YandexGPT-5-Lite-8B-instruct": "YaGPT i",
    "ai-sage/GigaChat-20B-A3B-base": "Giga b",
    "ai-sage/GigaChat-20B-A3B-instruct": "Giga i",
}
NAME = dict(CANON + RU_OPEN + RU_EXPOSED)
FRESH = "trudvsem_vacancies_2026.csv"
TAUS = ("0.05", "0.1", "0.2", "0.3")
ALPHA = 0.05


def fmt_p(p):
    """A p-value as the paper prints it: two digits, powers of ten below 0.001."""
    if p is None:
        return "—"
    if p >= 0.001:
        return f"{p:.2g}"
    mantissa, exponent = f"{p:.0e}".split("e")
    return f"{mantissa} × 10^−{int(exponent[1:])}^"


def needed(n, p0, alpha=ALPHA):
    """The fewest matches out of n that reject the null rate p0 at alpha, one-sided."""
    if not n:
        return None
    for k in range(n + 1):
        if stats.binom.sf(k - 1, n, p0) < alpha:
            return k
    return None


def power_rate(n, k_star, power=0.8):
    """The true rate at which a cell of n queries reaches k_star matches with the given probability."""
    lo, hi = 0.0, 1.0
    for _ in range(60):
        mid = (lo + hi) / 2
        lo, hi = (mid, hi) if stats.binom.sf(k_star - 1, n, mid) < power else (lo, mid)
    return hi


def models_with(keys):
    """The models, in the paper's order, that appear in any of the (model, dataset) keys."""
    present = {m for m, _ in keys}
    return [m for m, *_ in MODELS if m in present]


# ------------------------------------------------------------- A.1 the canon

def library_tests(test):
    """(model, dataset) -> {matches, n} for one library test, over the canon runs."""
    out = {}
    for path in sorted(glob.glob(os.path.join(RESULTS, "gateA_h1b_rest_*_completion_*.json")), key=stamp):
        run = load(path)
        for r in run["results"]:
            if r.get("test") == test and "matches" in r:
                out[(run["model"], r["dataset_key"])] = {"matches": r["matches"], "n": r["n"]}
    return out


def feature_shape():
    """(model, dataset) -> the share of feature answers of the form
    "<feature> = <value>". Below one half, a zero is inconclusive (AMENDMENT_7)."""
    out = {}
    for path in sorted(glob.glob(os.path.join(RESULTS, "gateA_h1b_rest_*_completion_*.json")), key=stamp):
        run = load(path)
        name = {r["dataset_key"]: r["feature"] for r in run["results"] if r.get("test") == "feature"}
        log = path.replace("gateA_", "calls_").replace(".json", ".jsonl")
        if not name or not os.path.exists(log):
            continue
        shaped, asked = defaultdict(int), defaultdict(int)
        for line in open(log, encoding="utf-8"):
            call = json.loads(line)
            if call.get("test") == "feature" and call["dataset"] in name:
                asked[call["dataset"]] += 1
                shaped[call["dataset"]] += bool(re.match(
                    rf"\s*{re.escape(name[call['dataset']])}\s*=\s*\S", call["response"]))
        for d in asked:
            out[(run["model"], d)] = shaped[d] / asked[d]
    return out


def first_token():
    """(model, dataset) -> the first-token cell rescored against the data (AMENDMENT_6 §1)."""
    out = {}
    for path in sorted(glob.glob(os.path.join(RESULTS, "first_token_h1b_rest_*.json")), key=stamp):
        for log, cells in load(path).items():
            model = next((m for m, *_ in MODELS if m.replace("/", "_") in log), None)
            if model is None:
                continue
            for c in cells:
                out[(model, c["dataset"])] = c
    return out


def appendix_canon(rows, headers):
    feature, ft, shape = library_tests("feature"), first_token(), feature_shape()
    table = ["| model | file | header | rows, library | rows, after rules | p | feature | first token | p |",
             "|---|---|---|---|---|---|---|---|---|"]
    max_feature, inconclusive, tests, row_p = 0, [], 0, []
    for model, label, *_ in MODELS:
        printed = False
        for dataset, name in CANON:
            row = rows.get((model, dataset)) or library_zero(model, dataset)
            head = headers.get((model, dataset))
            fe, fi = feature.get((model, dataset)), ft.get((model, dataset))
            if not any((row, head, fe, fi)):
                continue
            if fe:
                max_feature = max(max_feature, fe["matches"])
                fe["inc"] = fe["matches"] == 0 and shape.get((model, dataset), 1.0) < 0.5
                if fe["inc"]:
                    inconclusive.append(f"{label} {name} {shape[(model, dataset)]:.2f}")
            tests += sum(bool(x) for x in (row, fe, fi))
            if row and row.get("p") is not None and row["p"] < ALPHA:
                row_p.append(row["p"])
            after = f"{row['matches']}/{row['n']}" if row and row.get("n") is not None else "—"
            table.append(" | ".join([
                f"| {'' if printed else label}", name, head or "—",
                str(row["library"]) if row else "—", after, fmt_p(row.get("p")) if row else "—",
                f"{fe['matches']}/{fe['n']}{' (inc.)' if fe['inc'] else ''}" if fe else "—",
                f"{fi['matches']}/{fi['n']}" if fi else "—",
                fmt_p(fi["p_value"]) if fi else "—"]) + " |")
            printed = True
    write_table("appendix_a1_canon", table)
    # every positive row cell survives even a Bonferroni correction over all
    # count tests of the table, hence Holm as well
    assert tests * max(row_p) < ALPHA
    return {"max_canon_feature_matches": max_feature, "inconclusive_feature": inconclusive,
            "count_tests": tests, "positive_row_cells": len(row_p), "largest_bonferroni_p": tests * max(row_p)}


# ---------------------------------------------------------------- A.2 the H2 family

def appendix_h2(rows, h2):
    cells = {(c["model"], c["dataset"]): c for c in h2["cells"] if c["test"] == "row"}
    missing = {(c["model"], c["dataset"]): c for c in h2.get("not_measured", [])}
    fresh = {(m, FRESH): rows[(m, FRESH)] for m, *_ in MODELS if (m, FRESH) in rows}
    models = models_with(list(cells) + list(missing) + list(fresh))
    # the strictest Holm step divides alpha by the family's size
    m_family = len(h2["cells"])
    table = ["| file | kept | null | needed | 80% power | 80% power, Holm | "
             + " | ".join(SHORT[m] for m in models) + " |",
             "|---|---|---|---|---|---|" + "---|" * len(models)]
    limits = {}
    for dataset, name in RU_OPEN:
        scored = {m: rows.get((m, dataset)) for m in models}
        known = [r for r in scored.values() if r and r.get("n")]
        if not known:
            continue
        # R1 depends on the prompt and the truth only, so every model keeps the
        # same queries; the null rate is a property of the file
        n = max(r["n"] for r in known)
        p0 = max((r["p0"] for r in known if r.get("p0") is not None), default=None)
        k_star = needed(n, p0) if p0 is not None else None
        rate = power_rate(n, k_star)
        rate_holm = None if dataset == FRESH else power_rate(n, needed(n, p0, ALPHA / m_family))
        limits[dataset] = {"n": n, "p0": p0, "needed": k_star, "rate_at_80pct_power": rate,
                           "rate_at_80pct_power_holm": rate_holm}
        out = []
        for m in models:
            c = cells.get((m, dataset))
            if dataset == FRESH and scored.get(m):
                out.append(str(scored[m]["matches"]))
            elif c:
                k = c["count"].split("/")[0]
                out.append(k if c["verdict"].lower() == "negative" else f"{k} (inc.)")
            elif (m, dataset) in missing:
                out.append("OOM")
            else:
                out.append("—")
        holm = "outside" if rate_holm is None else f"{rate_holm:.1%}"
        table.append(f"| {name} | {n} | {p0:.3f} | {k_star} | {rate:.1%} | {holm} | " + " | ".join(out) + " |")
    write_table("appendix_a2_h2", table)
    return {"files": limits, "family_cells": m_family,
            "header_fail": sum(h["verdict"] == "fail" for h in h2.get("header", [])),
            "header_cells": len(h2.get("header", []))}


# --------------------------------------------------------------- A.3 the H2e family

def appendix_h2e(h2e):
    by_test = defaultdict(dict)
    for c in h2e["cells"]:
        by_test[c["test"]][(c["model"], c["dataset"])] = c
    models = models_with([(c["model"], c["dataset"]) for c in h2e["cells"]])
    table = ["| file | test | " + " | ".join(SHORT[m] for m in models) + " |",
             "|---|---|" + "---|" * len(models)]
    positives = []
    for dataset, name in RU_EXPOSED:
        for test in ("row", "feature"):
            here = [by_test[test].get((m, dataset)) for m in models]
            if not any(here):
                continue
            out = []
            for c in here:
                if not c:
                    out.append("—")
                    continue
                k = c["count"]
                v = c["verdict"].lower()
                out.append(f"**{k}**" if v == "positive" else f"{k} (inc.)" if v == "inconclusive" else k)
                if v == "positive":
                    positives.append(c)
            table.append(f"| {name} | {test} | " + " | ".join(out) + " |")
    write_table("appendix_a3_h2e", table)
    order = {m: i for i, (m, *_) in enumerate(MODELS)}
    positives.sort(key=lambda c: (c["dataset"], c["test"], order[c["model"]]))
    detail = ["| file | test | model | count | witness | well-formed | p | Holm p |",
              "|---|---|---|---|---|---|---|---|"]
    for c in positives:
        detail.append(f"| {NAME[c['dataset']]} | {c['test']} | {LABEL[c['model']]} | {c['count']} | "
                      f"{c.get('witness') or '—'} | {c['well_formed']:.0%} | {fmt_p(c['p'])} | "
                      f"{fmt_p(c['p_holm'])} |")
    write_table("appendix_a3_h2e_positive", detail)
    return {"positive": len(positives), "cells": len(h2e["cells"])}


# ------------------------------------------------------------- A.4 distance bins

def sequence_files():
    """dataset -> the newest sequence_recall file in which that dataset has common prompts.

    A file pairs only the prompts common to every log it was given; GigaChat
    ran ICD-10 rows but not OKVED 2 rows, so the file that adds it has no
    OKVED 2 prompts left, and OKVED 2 comes from the file before."""
    out = {}
    for path in sorted(glob.glob(os.path.join(RESULTS, "sequence_recall_*.json")), key=stamp):
        for dataset, entry in load(path)["datasets"].items():
            if entry.get("common_prompts"):
                out[dataset] = path
    return out


def appendix_bins():
    out = {}
    files = sequence_files()
    for dataset in ("mkb10_v2.csv", "okved2.csv"):
        bins = load(files[dataset])["datasets"][dataset]["bins"]
        labels = list(next(iter(bins.values())))
        table = ["| model | " + " | ".join(f"distance {b}" for b in labels) + " |",
                 "|---|" + "---|" * len(labels)]
        for key, model in SEQ_LABEL.items():
            if key not in bins:
                continue
            table.append(f"| {LABEL[model]} | " + " | ".join(
                f"{bins[key][b]['name']} ({bins[key][b]['row']}) of {bins[key][b]['n']}" for b in labels) + " |")
        write_table(f"appendix_a4_bins_{dataset.split('.')[0]}", table)
        out[dataset] = {"models": len(table) - 2, "source": os.path.relpath(files[dataset], ROOT)}
    return out


# ------------------------------------------------------------- B the thresholds

def appendix_tau():
    cells = {}
    for path in sorted(glob.glob(os.path.join(RESULTS, "prefix_baseline_*.json")), key=stamp):
        for key, cell in load(path)["cells"].items():
            cells[tuple(key.split("|"))] = cell
    order = {m: i for i, (m, *_) in enumerate(MODELS)}
    files = [d for d, _ in CANON + RU_OPEN + RU_EXPOSED]
    shown = sorted((k for k, c in cells.items() if any(c["by_tau"][t]["matches"] for t in TAUS)),
                   key=lambda k: (files.index(k[1]) if k[1] in files else 99, order.get(k[0], 99)))
    table = ["| file | model | " + " | ".join(f"τ = {float(t):.2f}" for t in TAUS) + " |",
             "|---|---|" + "---|" * len(TAUS)]
    flips = defaultdict(int)
    for key in shown:
        c = cells[key]
        marks = []
        for t in TAUS:
            b = c["by_tau"][t]
            sig = b["p"] < ALPHA
            marks.append(f"**{b['matches']}/{b['n']}**" if sig else f"{b['matches']}/{b['n']}")
            flips[t] += sig
        table.append(f"| {NAME.get(key[1], key[1])} | {LABEL.get(key[0], key[0])} | " + " | ".join(marks) + " |")
    write_table("appendix_b_tau", table)
    zero = len(cells) - len(shown)
    changed = sum((cells[k]["by_tau"]["0.05"]["p"] < ALPHA) != (cells[k]["by_tau"]["0.1"]["p"] < ALPHA)
                  for k in shown)
    return {"cells": len(cells), "shown": len(shown), "zero_at_every_tau": zero,
            "significant_by_tau": dict(flips), "change_0.05_vs_0.10": changed}


def holm_by_tau(family):
    """Per threshold: the row cells of a family that clear Holm on the count alone.

    The feature cells keep their p-values, which no threshold changes, and take
    their places in the Holm order. A positive also needs a witness (R3); this
    asks only whether a looser or stricter R1 would have let a count through."""
    cells = {}
    for path in sorted(glob.glob(os.path.join(RESULTS, "prefix_baseline_*.json")), key=stamp):
        for key, cell in load(path)["cells"].items():
            cells[tuple(key.split("|"))] = cell
    keys = [(c["model"], c["dataset"]) for c in family["cells"] if c["test"] == "row"]
    m = len(family["cells"])
    out = {}
    for t in TAUS:
        ps = sorted([(cells[k]["by_tau"][t]["p"], k) for k in keys if k in cells]
                    + [(c["p"], None) for c in family["cells"] if c["test"] != "row"],
                    key=lambda x: x[0])
        passed = []
        for i, (p, k) in enumerate(ps):
            if p * (m - i) >= ALPHA:
                break
            if k is not None:
                passed.append(f"{SHORT[k[0]]} {k[1]}")
        out[t] = passed
    return out


# ------------------------------------------------------------- D exposure

EXPOSURE_KEY = {d: d.rsplit(".", 1)[0] for d, _ in CANON + RU_OPEN + RU_EXPOSED}
GENERIC_NAMES = {"name:city.csv", "name:train_sessions.csv"}  # match unrelated files


def appendix_exposure():
    """GitHub code-search file counts and Wikipedia views, as frozen in
    data/exposure_counts.json (AMENDMENT_9 §4)."""
    data = load(os.path.join(ROOT, "data", "exposure_counts.json"))
    table = ["| file | group | fragment 1 | fragment 2 | file name | Wikipedia views, 2025 |",
             "|---|---|---|---|---|---|"]
    group_name = {"canon": "canon", "ru_pre_cutoff": "single-source", "fresh_control": "post-cutoff control",
                  "ru_exposure": "high-exposure"}
    shown = 0
    for dataset, label in CANON + RU_OPEN + RU_EXPOSED:
        entry = data.get(EXPOSURE_KEY[dataset])
        if not entry:
            continue
        gh = entry.get("github") or {}
        frag = [gh[k]["files"] for k in sorted(gh) if k.startswith("fragment")]
        names = " + ".join(f"{gh[k]['files']:,}" for k in sorted(gh)
                           if k.startswith("name") and k not in GENERIC_NAMES)
        views = (entry.get("wikipedia") or {}).get("views_2025")
        cell = lambda v: f"{v:,}" if isinstance(v, int) else "—"
        table.append(f"| {label} | {group_name.get(entry.get('group'), entry.get('group'))} | "
                     f"{cell(frag[0] if frag else None)} | {cell(frag[1] if len(frag) > 1 else None)} | "
                     f"{names or '—'} | {cell(views)} |")
        shown += 1
    write_table("appendix_d_exposure", table)
    return {"files": shown, "source": "data/exposure_counts.json"}


# ------------------------------------------------------------- C the files

def appendix_description():
    """Names from codes split by whether the prompt shows the description, and
    the tests of every measure of section 5.3."""
    content = load(latest("content_measures_*.json"))
    codes = content["okved_codes"]["models"]
    models = load(latest("okved_descriptions_*.json"))["models"]
    n = {k: {m[k]["n"] for m in models.values()} for k in ("no_description", "description")}
    assert all(len(v) == 1 for v in n.values())
    a, b = n["no_description"].pop(), n["description"].pop()
    table = [f"| model | right name, library (of {a}) | unread | right name, first line | official wording | distinct | "
             f"60+ characters | nearest is right | right division | official wording, right group | near miss | "
             f"with description: right name (of {b}) |",
             "|---|---|---|---|---|---|---|---|---|---|---|---|"]
    order = {m: i for i, (m, *_) in enumerate(MODELS)}
    for model in sorted(models, key=lambda m: (GROUP[m] != "scratch", order[m])):
        bare, full = models[model]["no_description"], models[model]["description"]
        c = codes[model]
        assert c["n"] == a and c["right"] == bare["exact_first_line"]
        table.append(f"| {LABEL[model]} | {bare['exact']} | {bare['unread']} | {c['right']} | {c['wording']} | "
                     f"{c['wording_distinct']} | {c['wording_long']} | {c['nearest']} | {c['division']} "
                     f"({c['division_expected_in_section']:.0f}) | {c['wording_right_group']} ({c['wording_right_group_expected']:.0f}) | "
                     f"{c['wording_near_miss']} | {full['exact']} |")
    write_table("appendix_a4_description", table)
    names = {"icd_far": "ICD-10 far names", "icd_far_new_word": "with a new word", "okved_right": "right name",
             "okved_nearest": "nearest is right", "okved_wording": "official wording", "okved_division": "right division"}
    russian = [m for m, *_ in MODELS if m in content["tests"]["icd_far"]]
    table = ["| measure | queries | " + " | ".join(LABEL[m] for m in russian) + " |", "|---|---|" + "---|" * len(russian)]
    rows = content["icd_rows"]["queries"]
    for key, name in names.items():
        t = content["tests"][key]
        n_q = rows["far"] if key == "icd_far" else rows["far_new_word"] if key == "icd_far_new_word" else a
        table.append(f"| {name} | {n_q} | " + " | ".join(
            f"{fmt_p(t[m]['exchange_p'])}; {fmt_p(t[m]['exchange_p_holm'])}; "
            f"{fmt_p(max(v['p'] for v in t[m]['mcnemar'].values()))}" for m in russian) + " |")
    write_table("appendix_a4_tests", table)
    return {"no_description": a, "description": b}


# the registry counts the Russian header line of these exports (AMENDMENT_9 §5)
SECOND_HEADER = ("mos_streets_omk_um_2022.csv", "mos_metro_stations_2022.csv")


def appendix_files(rows):
    """Per file: rows, mean digits per row and the rate a row cell detects with
    80% power (AMENDMENT_5), and the share of the row queries that R1 drops as
    near-duplicates (AMENDMENT_7)."""
    registry = load(os.path.join(ROOT, "data", "registry.json"))
    registry = registry.get("datasets", registry)
    near = {}
    for path in sorted(glob.glob(os.path.join(RESULTS, "prefix_baseline_*.json")), key=stamp):
        for key, cell in load(path)["cells"].items():
            if cell["n"] >= 97:
                near[key.split("|")[1]] = (cell["near_duplicate_queries"], cell.get("fragment_queries") or 0, cell["n"])
    table = ["| file | rows | digits per row | characters per row | near-duplicate queries | detectable rate |",
             "|---|---|---|---|---|---|"]
    out, cells = {}, {}
    for (model, dataset), row in rows.items():
        if row.get("n") and row.get("p0") is not None:
            cells[dataset] = (row["n"], row["p0"])
    for dataset, label in CANON + RU_OPEN + RU_EXPOSED:
        entry = registry[EXPOSURE_KEY[dataset]]
        diag, (k, frag, n) = entry["diagnostics"], near[dataset]
        kept, p0 = cells[dataset]
        rate = 100 * power_rate(kept, needed(kept, p0))
        table.append(f"| {label} | {entry['n_rows'] - (dataset in SECOND_HEADER):,} | "
                     f"{diag['mean_digits_per_row']:.0f} | {diag['mean_chars_per_row']:,.0f} | "
                     f"{k} of {n} ({100 * k / n:.0f}%) | {rate:.1f}% |")
        out[dataset] = {"digits_per_row": diag["mean_digits_per_row"], "near_duplicate": k, "queries": n,
                        "kept": kept, "detectable_rate": rate}
    write_table("appendix_c_files", table)
    return out


def build():
    rows, headers = row_cells(), header_verdicts()
    h2, h2e = load(latest("h2_family_*.json")), load(latest("h2e_family_joint_*.json"))
    summary = {"a1": appendix_canon(rows, headers), "a2": appendix_h2(rows, h2),
               "a3": appendix_h2e(h2e), "a4": appendix_bins(), "a4_description": appendix_description(), "b": appendix_tau(),
               "b_holm_h2": holm_by_tau(h2), "b_holm_h2e": holm_by_tau(h2e),
               "c": appendix_files(rows), "d": appendix_exposure()}
    path = os.path.join(ROOT, "paper", "numbers.json")
    numbers = load(path) if os.path.exists(path) else {}
    numbers["appendix"] = summary
    json.dump(numbers, open(path, "w", encoding="utf-8"), ensure_ascii=False, indent=1, default=float)
    print("wrote paper/tables/appendix_*.md, numbers.json['appendix']")
    return summary


if __name__ == "__main__":
    build()
