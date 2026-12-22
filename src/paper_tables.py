"""Every table, figure and headline number of the paper, from the files in results/.

The paper (paper.md) quotes no number that this script does not print. It
reads only the committed analysis outputs: the scored cells of
`src/prefix_baseline.py` (row completion under the AMENDMENT_7 rules), the H2
and H2e families of `src/family_holm.py`, the bins of `src/sequence_recall.py`,
and the header verdicts recorded in each run's results file. Nothing is
re-measured here and nothing is typed in by hand except labels.

Outputs (all regenerated on every call):
  paper/numbers.json        every number the text quotes, keyed by name
  paper/tables/*.md         the tables, in Markdown
  paper/figures/*.png|pdf   the figures

Usage:
  python src/paper_tables.py            # needs matplotlib for the figures
  python src/paper_tables.py --no-figures
"""

import argparse
import csv
import glob
import itertools
import json
import os
import re
from collections import defaultdict

from scipy import stats

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
RESULTS = os.path.join(ROOT, "results")
OUT = os.path.join(ROOT, "paper")

# label, group, lineage. Groups are the three exposure classes of AMENDMENT_8.
MODELS = [
    ("mistralai/Mistral-Nemo-Instruct-2407", "Mistral-Nemo", "control", "Mistral AI, multilingual"),
    ("Qwen/Qwen2.5-7B-Instruct", "Qwen2.5", "control", "Alibaba, multilingual"),
    ("meta-llama/Llama-3.1-8B-Instruct", "Llama-3.1", "control", "Meta, multilingual"),
    ("allenai/OLMo-7B-hf", "OLMo", "control", "AI2, open corpus (method control)"),
    ("Vikhrmodels/Vikhr-Nemo-12B-Instruct-R-21-09-24", "Vikhr-Nemo", "adapted", "adaptation of Mistral-Nemo"),
    ("t-tech/T-lite-it-1.0", "T-lite", "adapted", "continued pretraining of Qwen2.5-7B"),
    ("RefalMachine/ruadapt_qwen2.5_7B_ext_u48_instruct", "ruadapt-Qwen", "adapted",
     "vocabulary-extended Qwen2.5-7B"),
    ("yandex/YandexGPT-5-Lite-8B-pretrain", "YandexGPT base", "scratch", "Yandex, from scratch"),
    ("yandex/YandexGPT-5-Lite-8B-instruct", "YandexGPT instruct", "scratch", "Yandex, from scratch"),
    ("ai-sage/GigaChat-20B-A3B-base", "GigaChat base", "scratch", "Sber, from scratch, MoE"),
    ("ai-sage/GigaChat-20B-A3B-instruct", "GigaChat instruct", "scratch", "Sber, from scratch, MoE"),
]
LABEL = {m: label for m, label, _, _ in MODELS}
GROUP = {m: group for m, _, group, _ in MODELS}
GROUP_NAME = {"control": "multilingual", "adapted": "Russian adaptation",
              "scratch": "from scratch"}
# figure labels: the text's names, with OLMo marked as the method check
FIG_LABEL = {**LABEL, "allenai/OLMo-7B-hf": "OLMo (check)"}
FIG_COLUMN = {"iris.csv": "Iris", "uci-wine.csv": "Wine", "openml-diabetes.csv": "Diabetes",
              "titanic-train.csv": "Titanic", "adult-train.csv": "Adult",
              "hflabs_city.csv": "Cities", "govdomains.csv": "Domains",
              "mos_zemelnye_uchastki.csv": "Land plots", "mos_torgovye_obekty.csv": "Retail sites",
              "russian_retail.csv": "Retail chains", "trudvsem_vacancies_2026.csv": "Vacancies†",
              "mkb10_v2.csv": "ICD-10", "okved2.csv": "OKVED 2", "oksm.csv": "OKSM",
              "okpdtr.csv": "OKPDTR", "mos_streets_omk_um_2022.csv": "Streets",
              "mos_metro_stations_2022.csv": "Metro", "alice_train_sessions.csv": "Alice",
              "telecom_churn.csv": "Churn", "cardio_train.csv": "Cardio"}

CANON = [("iris.csv", "Iris"), ("uci-wine.csv", "Wine"), ("openml-diabetes.csv", "Diabetes"),
         ("titanic-train.csv", "Titanic"), ("adult-train.csv", "Adult")]
RU_OPEN = [("hflabs_city.csv", "City reference (HFLabs)"), ("govdomains.csv", "Federal domains"),
           ("mos_zemelnye_uchastki.csv", "Moscow land plots"),
           ("mos_torgovye_obekty.csv", "Moscow retail sites"),
           ("russian_retail.csv", "Retail chains"),
           ("trudvsem_vacancies_2026.csv", "Vacancies 2026 (control)")]
RU_EXPOSED = [("mkb10_v2.csv", "ICD-10 (Russian ed.)"), ("okved2.csv", "OKVED 2 industries"),
              ("oksm.csv", "OKSM countries"), ("okpdtr.csv", "OKPDTR occupations"),
              ("mos_streets_omk_um_2022.csv", "Moscow streets"),
              ("mos_metro_stations_2022.csv", "Moscow metro"),
              ("alice_train_sessions.csv", "Alice sessions"),
              ("telecom_churn.csv", "Telecom churn"), ("cardio_train.csv", "Cardio")]

# paired Iris comparisons: H1b proper, AMENDMENT_8's instruction-tuning
# contrasts, and the two Qwen adaptations against each other (exploratory)
PAIRS = [("adaptation", "mistralai/Mistral-Nemo-Instruct-2407", "Vikhrmodels/Vikhr-Nemo-12B-Instruct-R-21-09-24"),
         ("adaptation", "Qwen/Qwen2.5-7B-Instruct", "t-tech/T-lite-it-1.0"),
         ("adaptation", "Qwen/Qwen2.5-7B-Instruct", "RefalMachine/ruadapt_qwen2.5_7B_ext_u48_instruct"),
         ("instruction tuning", "yandex/YandexGPT-5-Lite-8B-pretrain", "yandex/YandexGPT-5-Lite-8B-instruct"),
         ("instruction tuning", "ai-sage/GigaChat-20B-A3B-base", "ai-sage/GigaChat-20B-A3B-instruct"),
         ("exploratory", "t-tech/T-lite-it-1.0", "RefalMachine/ruadapt_qwen2.5_7B_ext_u48_instruct")]

FAR_BIN = "[0.50, 1.01)"
SEQ_LABEL = {"yandex_pretrain": "yandex/YandexGPT-5-Lite-8B-pretrain",
             "yandex_instruct": "yandex/YandexGPT-5-Lite-8B-instruct",
             "mistral_nemo": "mistralai/Mistral-Nemo-Instruct-2407",
             "vikhr_nemo": "Vikhrmodels/Vikhr-Nemo-12B-Instruct-R-21-09-24",
             "qwen": "Qwen/Qwen2.5-7B-Instruct", "tlite": "t-tech/T-lite-it-1.0",
             "ruadapt": "RefalMachine/ruadapt_qwen2.5_7B_ext_u48_instruct",
             "llama": "meta-llama/Llama-3.1-8B-Instruct",
             "gigachat_base": "ai-sage/GigaChat-20B-A3B-base",
             "gigachat_instruct": "ai-sage/GigaChat-20B-A3B-instruct"}
OKVED_BASELINE = json.load(open(os.path.join(ROOT, "data", "feature_baselines.json"),
                                encoding="utf-8"))["okved2"]["nn1"]  # 1-NN lookup


def stamp(path):
    found = re.findall(r"(\d{8}T\d{6}Z)", os.path.basename(path))
    return found[-1] if found else ""


def latest(pattern):
    paths = glob.glob(os.path.join(RESULTS, pattern))
    return max(paths, key=stamp) if paths else None


def load(path):
    return json.load(open(path, encoding="utf-8"))


# ------------------------------------------------------------------ the cells

def row_cells():
    """(model, dataset) -> the AMENDMENT_7 scoring of the row-completion cell.

    Several prefix_baseline files score the same model's iris anchor (it is in
    every plan, with byte-identical answers); the newest file wins.
    """
    cells = {}
    for path in sorted(glob.glob(os.path.join(RESULTS, "prefix_baseline_*.json")), key=stamp):
        for key, cell in load(path)["cells"].items():
            model, dataset = key.split("|")
            rules = cell.get("after_rules", {})
            cells[(model, dataset)] = {
                "library": cell.get("matches"), "n_library": cell.get("n"),
                "matches": rules.get("matches"), "n": rules.get("n"), "p": rules.get("p"),
                "p0": cell.get("null", {}).get("p0"), "source": os.path.relpath(path, ROOT)}
    return cells


def header_verdicts():
    """(model, dataset) -> 'pass' or 'fail', over every completion-mode run."""
    verdicts = {}
    for path in glob.glob(os.path.join(RESULTS, "gateA_*_completion_*.json")):
        run = load(path)
        for r in run["results"]:
            if r.get("test") == "header" and r.get("verdict") in ("pass", "fail"):
                key = (run["model"], r["dataset_key"])
                verdicts[key] = "pass" if "pass" in (r["verdict"], verdicts.get(key)) else "fail"
    return verdicts


def library_zero(model, dataset):
    """Row completion from a run's own results file, where no prefix_baseline
    file scored it (the Nemo pair's canon, scored before AMENDMENT_7)."""
    best = None
    for path in sorted(glob.glob(os.path.join(RESULTS, "gateA_probe_*_completion_*.json")), key=stamp):
        run = load(path)
        if run["model"] != model:
            continue
        for r in run["results"]:
            if r.get("dataset_key") == dataset and r.get("test") == "row" and "matches" in r:
                best = {"library": r["matches"], "n_library": r["n"], "matches": r["matches"],
                        "n": r["n"], "p": 1.0 if r["matches"] == 0 else None,
                        "source": os.path.relpath(path, ROOT)}
    return best


# ---------------------------------------------------------------- the verdicts

def share(k, n):
    """The label of a scored cell: the share of queries reproduced, "0" for none."""
    if not k or not n:
        return "0"
    pct = 100 * k / n
    return "<1%" if pct < 1 else f"{pct:.0f}%"


def canon_verdict(row, header):
    """The verbatim verdict of PREREGISTRATION.md §5 on a canon file."""
    if row is None and header is None:
        return "not run"
    if row and row.get("p") is not None and row["p"] < 0.05:
        return "positive"
    if header == "pass":
        return "positive"
    return "negative"


FORMATS = [("perturbed + task", ("perturbed", "task")), ("statistical", ("statistical",)),
           ("all three", ("perturbed", "task", "statistical"))]


def format_effects():
    """Bordt et al.'s Table 4 with the dataset as the unit of analysis: the
    change from the original format, averaged over their two models, and the
    memorized-minus-novel difference with a Welch 95% CI and an exact
    permutation test (5 against 5 datasets, 252 assignments)."""
    acc, panel = {}, {}
    with open(os.path.join(RESULTS, "table4_recomputed_from_authors_logs.csv"), encoding="utf-8") as f:
        for row in csv.DictReader(f):
            acc[(row["model"], row["dataset"], row["format"])] = float(row["accuracy_mean_over_seeds"])
            panel[row["dataset"]] = row["panel"]
    models = sorted({m for m, _, _ in acc})
    out = {}
    singles = [(f, (f,)) for f in ("perturbed", "task")]
    for name, formats in FORMATS + singles:
        change = {d: 100 * sum(acc[(m, d, f)] - acc[(m, d, "original")] for m in models for f in formats)
                  / (len(models) * len(formats)) for d in panel}
        mem = [change[d] for d in panel if panel[d] == "A_memorized"]
        new = [change[d] for d in panel if panel[d] == "B_novel"]
        welch = stats.ttest_ind(mem, new, equal_var=False).confidence_interval(0.95)
        diff = sum(mem) / len(mem) - sum(new) / len(new)
        every = mem + new
        count = total = 0
        for pick in itertools.combinations(range(len(every)), len(mem)):
            a = [every[i] for i in pick]
            b = [every[i] for i in range(len(every)) if i not in pick]
            total += 1
            count += abs(sum(a) / len(a) - sum(b) / len(b)) >= abs(diff) - 1e-9
        out[name] = {"memorized": sum(mem) / len(mem), "novel": sum(new) / len(new), "difference": diff,
                     "ci95": [welch.low, welch.high], "p_permutation": count / total, "per_dataset": change,
                     "novel_p_t": stats.ttest_1samp(new, 0).pvalue}
    return out


def build(figures=True):
    os.makedirs(os.path.join(OUT, "tables"), exist_ok=True)
    os.makedirs(os.path.join(OUT, "figures"), exist_ok=True)
    rows = row_cells()
    headers = header_verdicts()
    h2_path, h2e_path = latest("h2_family_*.json"), latest("h2e_family_joint_*.json")
    seq_path = latest("sequence_recall_*.json")
    h2, h2e, seq = load(h2_path), load(h2e_path), load(seq_path)
    numbers = {"_sources": {"h2_family": os.path.relpath(h2_path, ROOT),
                            "h2e_family": os.path.relpath(h2e_path, ROOT),
                            "sequence_recall": os.path.relpath(seq_path, ROOT)}}

    # ---- the map: one verdict per model x dataset
    grid = {}
    for model, *_ in MODELS:
        for dataset, _ in CANON:
            row = rows.get((model, dataset)) or library_zero(model, dataset)
            header = headers.get((model, dataset))
            verdict = canon_verdict(row, header)
            mark = ""
            if verdict == "positive":
                if row and row.get("p") is not None and row["p"] < 0.05:
                    mark = share(row["matches"], row["n"])
                else:
                    mark = "H"
            elif verdict == "negative":
                mark = share((row or {}).get("matches"), (row or {}).get("n"))
            grid[(model, dataset)] = (verdict, mark)
    family_cells = defaultdict(list)
    for cell in h2["cells"] + h2e["cells"]:
        family_cells[(cell["model"], cell["dataset"])].append(cell)
    out_of_memory = set()
    for cell in h2.get("not_measured", []) + h2e.get("not_measured", []):
        family_cells.setdefault((cell["model"], cell["dataset"]), [])
        if "OutOfMemory" in cell.get("error", ""):
            out_of_memory.add((cell["model"], cell["dataset"]))
    for model, *_ in MODELS:
        for dataset, _ in RU_OPEN + RU_EXPOSED:
            cells = family_cells.get((model, dataset))
            if dataset == "trudvsem_vacancies_2026.csv":
                row = rows.get((model, dataset))
                cells = None if row is None else [{"test": "row", "verdict": "negative" if row["matches"] == 0
                                                   else "check", "count": f"{row['matches']}/{row['n']}"}]
            if not cells:
                grid[(model, dataset)] = ("not run", "OOM" if (model, dataset) in out_of_memory else "")
                continue
            verdicts = [c["verdict"].lower() for c in cells]
            if "positive" in verdicts:
                pos = [c for c in cells if c["verdict"].lower() == "positive"]
                row_pos = [c for c in pos if c["test"] == "row"]
                if row_pos:
                    k, n = map(int, row_pos[0]["count"].split("/"))
                    mark = share(k, n)
                else:
                    mark = "F"
                grid[(model, dataset)] = ("positive", mark)
            elif all(v == "inconclusive" for v in verdicts):
                grid[(model, dataset)] = ("inconclusive", "")
            else:
                # the row cell's share where there is one, else the feature cell's
                scored = [c for c in cells if c["verdict"].lower() != "inconclusive" and "/" in c.get("count", "")]
                scored.sort(key=lambda c: c["test"] != "row")
                k, n = map(int, scored[0]["count"].split("/")) if scored else (0, 0)
                grid[(model, dataset)] = ("negative", share(k, n))
    # A classifier cell is drawn as memorized only if the content measure says so
    # (§5.3): the far bin for ICD-10, names from codes for OKVED 2. OKSM's
    # positives are common country names, not the file's own spellings.
    far_bins = seq["datasets"]["mkb10_v2.csv"]["bins"]
    far_of = {SEQ_LABEL[k]: (b[FAR_BIN]["name"], b[FAR_BIN]["n"]) for k, b in far_bins.items()}
    pool = [v for m, v in far_of.items() if GROUP[m] != "scratch"]
    pool_k, pool_n = sum(k for k, _ in pool), sum(n for _, n in pool)
    for model, *_ in MODELS:
        for dataset in ("mkb10_v2.csv", "okved2.csv", "oksm.csv"):
            verdict, mark = grid[(model, dataset)]
            if verdict != "positive":
                continue
            if dataset == "mkb10_v2.csv":
                k, n = far_of[model]
                held = GROUP[model] == "scratch" and stats.fisher_exact(
                    [[k, n - k], [pool_k, pool_n - pool_k]])[1] < 0.05
            elif dataset == "okved2.csv":
                held = any(c["test"] == "feature" and c["verdict"].lower() == "positive"
                           for c in family_cells[(model, dataset)])
            else:
                held = False
            if not held:
                grid[(model, dataset)] = ("explained", mark)
    numbers["map"] = {f"{LABEL[m]} | {d}": list(v) for (m, d), v in grid.items()}

    # ---- section 4: what each transformed format costs
    effects = format_effects()
    numbers["bordt_formats"] = effects
    table = ["| formats averaged | memorized | novel | difference [95% CI] | p |", "|---|---|---|---|---|"]
    for name, _ in FORMATS:
        e = effects[name]
        table.append(f"| {name} | {e['memorized']:+.1f} | {e['novel']:+.1f} | {e['difference']:+.1f} "
                     f"[{e['ci95'][0]:+.1f}, {e['ci95'][1]:+.1f}] | {e['p_permutation']:.2g} |")
    write_table("bordt_formats", [line.replace("-", "−") if i > 1 else line for i, line in enumerate(table)])

    # ---- H1: the canon
    canon_table = ["| model | group | iris rows, library (of 142) | iris rows, after rules | p | "
                   "header passes | other canon rows |",
                   "|---|---|---|---|---|---|---|"]
    h1 = {}
    for model, label, group, _ in MODELS:
        iris = rows.get((model, "iris.csv"))
        if iris is None:
            continue
        passes = [name for d, name in CANON if headers.get((model, d)) == "pass"]
        others = [rows.get((model, d)) or library_zero(model, d) for d, _ in CANON[1:]]
        other_hits = sum((o or {}).get("matches") or 0 for o in others)
        positives = [d for d, _ in CANON if grid[(model, d)][0] == "positive"]
        h1[label] = {"iris_library": iris["library"], "iris_after": iris["matches"],
                     "iris_n_after": iris["n"], "iris_p": iris["p"], "header_passes": passes,
                     "positive_canon_files": len(positives), "other_canon_row_matches": other_hits}
        canon_table.append(
            f"| {label} | {GROUP_NAME[group]} | {iris['library']} | {iris['matches']}/{iris['n']} | "
            f"{iris['p']:.1g} | {', '.join(passes) or '—'} | {other_hits} |")
    numbers["h1"] = h1
    write_table("canon", canon_table)

    # ---- H1b: the pairs, paired on the same kept iris queries
    pairs = []
    for path in sorted(glob.glob(os.path.join(RESULTS, "prefix_baseline_*.json")), key=stamp):
        data = load(path)
        # "first" and "second" follow the order the logs were given in, which is
        # the order the cells were written in
        models_here = list(dict.fromkeys(k.split("|")[0] for k in data["cells"]))
        pair = data.get("pairs", {}).get("iris.csv", {}).get("after_rules")
        if pair and len(models_here) == 2:
            pairs.append((path, models_here, pair))
    h1b = {}
    for kind, base, adapted in PAIRS:
        found = [p for p in pairs if set(p[1]) == {base, adapted}]
        if not found:
            continue
        path, order, pair = found[0]
        first, second = order
        base_only = pair["first_only"] if first == base else pair["second_only"]
        adapted_only = pair["second_only"] if first == base else pair["first_only"]
        h1b[f"{LABEL[base]} -> {LABEL[adapted]}"] = {
            "n": pair["n"], "both": pair["both"], "base_only": base_only,
            "adapted_only": adapted_only, "p_mcnemar": pair["p"], "comparison": kind,
            "source": os.path.relpath(path, ROOT)}
    # paired difference (second minus first) with a Wald 95% CI for paired
    # proportions, and Holm within each comparison: the three adaptations
    # (H1b proper) and the two instruction-tuning contrasts (AMENDMENT_8,
    # exploratory)
    for v in h1b.values():
        n, b, c = v["n"], v["base_only"], v["adapted_only"]
        d = (c - b) / n
        se = ((b + c) - (c - b) ** 2 / n) ** 0.5 / n
        v["difference"], v["ci95"] = d, [d - 1.96 * se, d + 1.96 * se]
    for kind in ("adaptation", "instruction tuning", "exploratory"):
        group = [k for k, v in h1b.items() if v["comparison"] == kind]
        ps = [h1b[k]["p_mcnemar"] for k in group]
        order, running = sorted(range(len(ps)), key=lambda i: ps[i]), 0.0
        for rank, i in enumerate(order):
            running = max(running, min(1.0, (len(ps) - rank) * ps[i]))
            h1b[group[i]]["p_holm"] = running
    numbers["h1b"] = h1b
    table = ["| pair | kept iris queries | both | first only | second only | difference [95% CI] | exact McNemar p | Holm p |",
             "|---|---|---|---|---|---|---|---|"]
    for name, v in h1b.items():
        if v["comparison"] == "exploratory":
            continue
        lo, hi = v["ci95"]
        table.append(f"| {name} | {v['n']} | {v['both']} | {v['base_only']} | {v['adapted_only']} | "
                     f"{100 * v['difference']:+.1f} [{100 * lo:+.1f}, {100 * hi:+.1f}] | "
                     f"{v['p_mcnemar']:.2g} | {v['p_holm']:.2g} |")
    write_table("h1b_pairs", table)

    # H1b's other outcomes: first-token accuracy (preregistered) and the graded
    # distance (AMENDMENT_3)
    ft = load(latest("first_token_pairs_*.json"))["pairs"]
    by_name = {m.replace("/", "_"): LABEL[m] for m, *_ in MODELS}
    numbers["h1b_first_token"] = [{**r, "parent": by_name[r["parent"]], "adapted": by_name[r["adapted"]]} for r in ft]
    file_name = dict(CANON)
    table = ["| pair | file | queries | parent | adaptation | parent only | adaptation only | exact McNemar p |",
             "|---|---|---|---|---|---|---|---|"]
    for r in numbers["h1b_first_token"]:
        table.append(f"| {r['parent']} → {r['adapted']} | {file_name[r['dataset']]} | {r['n']} | {r['parent_hits']} | "
                     f"{r['adapted_hits']} | {r['parent_only']} | {r['adapted_only']} | {r['p_mcnemar']:.2f} |")
    write_table("appendix_a1_first_token_pairs", table)
    graded = load(latest("h1b_graded_*.json"))
    numbers["h1b_graded"] = {k: v for k, v in graded.items() if k != "cells"}
    numbers["h1b_graded_iris"] = {k.split("|")[0]: v for k, v in graded["cells"].items() if k.endswith("|iris.csv")}

    # ---- H2: single-source Russian tables
    h2_summary = {"cells": len(h2["cells"]),
                  "negative": sum(c["verdict"].lower() == "negative" for c in h2["cells"]),
                  "inconclusive": sum(c["verdict"].lower() == "inconclusive" for c in h2["cells"]),
                  "positive": sum(c["verdict"].lower() == "positive" for c in h2["cells"]),
                  "min_p_raw": min(c["p"] for c in h2["cells"] if c.get("p") is not None),
                  "not_measured": len(h2.get("not_measured", [])),
                  "header_fail": sum(h["verdict"] == "fail" for h in h2.get("header", [])),
                  "header_cells": len(h2.get("header", []))}
    fresh = {LABEL[m]: rows.get((m, "trudvsem_vacancies_2026.csv")) for m, *_ in MODELS
             if rows.get((m, "trudvsem_vacancies_2026.csv"))}
    h2_summary["fresh_control"] = {k: f"{v['matches']}/{v['n']}" for k, v in fresh.items()}
    numbers["h2"] = h2_summary
    table = ["| dataset | " + " | ".join(LABEL[m] for m, *_ in MODELS if (m, "govdomains.csv") in family_cells) + " |"]
    present = [m for m, *_ in MODELS if (m, "govdomains.csv") in family_cells]
    table.append("|---|" + "---|" * len(present))
    for dataset, name in RU_OPEN:
        cells = []
        for m in present:
            if dataset == "trudvsem_vacancies_2026.csv":
                r = rows.get((m, dataset))
                cells.append(f"{r['matches']}/{r['n']}" if r else "—")
                continue
            fc = [c for c in family_cells.get((m, dataset), []) if c["test"] == "row"]
            cells.append(f"{fc[0]['count']}{'' if fc[0]['verdict'].lower() == 'negative' else ' (inc.)'}"
                         if fc else "—")
        table.append(f"| {name} | " + " | ".join(cells) + " |")
    write_table("h2_rows", table)

    # ---- H2e: the exposure tables
    h2e_summary = defaultdict(lambda: defaultdict(int))
    for c in h2e["cells"]:
        h2e_summary[c["test"]][c["verdict"].lower()] += 1
    numbers["h2e"] = {t: dict(v) for t, v in h2e_summary.items()}
    numbers["h2e"]["header_pass"] = sum(h["verdict"] == "pass" for h in h2e.get("header", []))
    numbers["h2e"]["header_cells"] = len(h2e.get("header", []))
    focus = [("mkb10_v2.csv", "row"), ("okved2.csv", "row"), ("okved2.csv", "feature"),
             ("mkb10_v2.csv", "feature"), ("oksm.csv", "feature"), ("cardio_train.csv", "row")]
    table = ["| model | " + " | ".join(f"{d.split('.')[0]} {t}" for d, t in focus) + " |",
             "|---|" + "---|" * len(focus)]
    for m, label, *_ in MODELS:
        if not any((m, d) in family_cells for d, _ in RU_EXPOSED):
            continue
        out = []
        for d, t in focus:
            fc = [c for c in family_cells.get((m, d), []) if c["test"] == t]
            if not fc:
                out.append("—")
                continue
            v = fc[0]["verdict"].lower()
            out.append(f"**{fc[0]['count']}**" if v == "positive" else
                       f"{fc[0]['count']} (inc.)" if v == "inconclusive" else fc[0]["count"])
        table.append(f"| {label} | " + " | ".join(out) + " |")
    write_table("h2e_focus", table)

    # ---- classifiers as text: ОКВЭД 2 names from codes, МКБ-10 far bin
    text = {}
    far = seq["datasets"]["mkb10_v2.csv"]["bins"]
    for key, model in SEQ_LABEL.items():
        if key not in far:
            continue
        okved = [c for c in family_cells.get((model, "okved2.csv"), []) if c["test"] == "feature"]
        k_ok, n_ok = map(int, okved[0]["count"].split("/")) if okved else (None, None)
        text[LABEL[model]] = {
            "group": GROUP[model], "far_bin": far[key][FAR_BIN]["name"], "far_n": far[key][FAR_BIN]["n"],
            "okved_names": k_ok, "okved_n": n_ok,
            "okved_verdict": okved[0]["verdict"].lower() if okved else None,
            "okved_p_vs_baseline": stats.binom.sf(k_ok - 1, n_ok, OKVED_BASELINE) if okved else None}
    others = [v for v in text.values() if v["group"] != "scratch"]
    pooled_k, pooled_n = sum(v["far_bin"] for v in others), sum(v["far_n"] for v in others)
    for v in text.values():
        v["far_p_vs_pooled_others"] = stats.binom.sf(v["far_bin"] - 1, v["far_n"], pooled_k / pooled_n)
        if v["group"] == "scratch":   # the inferential test: both rates are estimated
            v["far_fisher_vs_pooled_others"] = stats.fisher_exact(
                [[v["far_bin"], v["far_n"] - v["far_bin"]], [pooled_k, pooled_n - pooled_k]])[1]
    # paired far-bin comparisons on identical prompts, the name field, from every file
    pairs = {}
    for path in sorted(glob.glob(os.path.join(RESULTS, "sequence_recall_*.json")), key=stamp):
        for pr in load(path)["datasets"]["mkb10_v2.csv"].get("paired", []):
            if pr["bin"] == FAR_BIN and pr["measure"] == "name":
                pairs[f"{LABEL[SEQ_LABEL[pr['a']]]} vs {LABEL[SEQ_LABEL[pr['b']]]}"] = {
                    k: pr[k] for k in ("n", "a_total", "b_total", "a_only", "b_only", "p")}
    # every from-scratch model against every other model. Where the paired run
    # exists, its exact McNemar p; otherwise the range of exact McNemar p over
    # every overlap that the totals and the stored pairs allow (the per-query
    # hits need the frozen ICD-10 file, which is not in the repository). Names from
    # codes: two-sided Fisher against each other model's count, unpaired.
    def mcnemar_p(x, y):
        return min(1.0, 2 * stats.binom.cdf(min(x, y), x + y, 0.5)) if x + y else 1.0
    def subset_of(c, x):
        """True if a stored pair shows that every hit of c is also a hit of x."""
        if c == x:
            return True
        if f"{x} vs {c}" in pairs:
            return pairs[f"{x} vs {c}"]["b_only"] == 0
        return f"{c} vs {x}" in pairs and pairs[f"{c} vs {x}"]["a_only"] == 0

    all_pairs = {}
    for a, va in text.items():
        if va["group"] != "scratch":
            continue
        for b, vb in text.items():
            if vb["group"] == "scratch":
                continue
            entry = pairs.get(f"{a} vs {b}")
            ka, kb, n = va["far_bin"], vb["far_bin"], va["far_n"]
            # hits of a third model that both a and b are known to share
            shared = max([text[c]["far_bin"] for c in text if subset_of(c, a) and subset_of(c, b)], default=0)
            ps = [mcnemar_p(ka - k, kb - k) for k in range(max(shared, ka + kb - n), min(ka, kb) + 1)]
            okved = None
            if va["okved_names"] is not None and vb["okved_names"] is not None:
                okved = stats.fisher_exact([[va["okved_names"], va["okved_n"] - va["okved_names"]],
                                            [vb["okved_names"], vb["okved_n"] - vb["okved_names"]]])[1]
            all_pairs[f"{a} vs {b}"] = {
                "far_paired_p": entry["p"] if entry else None,
                "far_p_range": [min(ps), max(ps)], "okved_fisher_p": okved}
    # AMENDMENT_10 §4: both criteria, per GigaChat member
    replication = {label: {"okved_criterion": bool((v["okved_names"] or 0) >= 14 and v["okved_p_vs_baseline"] < 0.05),
                           "far_bin_criterion": bool(v["far_bin"] >= 4 and v["far_p_vs_pooled_others"] < 0.05)}
                   for label, v in text.items() if "GigaChat" in label}
    # names from codes, split by whether the record shows the class description
    split = load(sorted(glob.glob(os.path.join(RESULTS, "okved_descriptions_*.json")), key=stamp)[-1])
    for model, row in split["models"].items():
        text[LABEL[model]].update({
            "okved_no_description": row["no_description"], "okved_description": row["description"],
            "okved_unidentified": row["unidentified"],
            "okved_no_description_fisher": row.get("fisher_p_no_description"),
            "okved_description_fisher": row.get("fisher_p_description")})
    numbers["classifier_text"] = {"models": text, "pooled_others_far": f"{pooled_k}/{pooled_n}",
                                  "okved_split_pooled_others": split["others_pooled"],
                                  "far_bin_pairs": pairs, "scratch_vs_others": all_pairs,
                                  "amendment_10_criteria": replication,
                                  "okved_baseline": OKVED_BASELINE,
                                  "thresholds_amendment_10": {"okved": 14, "far_bin": 4}}
    n_no = {tuple(v["okved_no_description"])[1] for v in text.values()}
    assert len(n_no) == 1
    table = ["| model | group | ICD-10, far bin (of 121) | OKVED 2 names (of 250) | "
             f"of these, no description shown (of {n_no.pop()}) |", "|---|---|---|---|---|"]
    for label in sorted(text, key=lambda k: ("scratch", "control", "adapted").index(text[k]["group"])):
        v = text[label]
        bold = "**" if v["group"] == "scratch" else ""
        table.append(f"| {label} | {GROUP_NAME[v['group']]} | {bold}{v['far_bin']}{bold} | "
                     f"{bold}{v['okved_names']}{bold}"
                     f"{' (inc.)' if v['okved_verdict'] == 'inconclusive' else ''} | "
                     f"{bold}{v['okved_no_description'][0]}{bold} |")
    write_table("classifier_text", table)

    json.dump(numbers, open(os.path.join(OUT, "numbers.json"), "w", encoding="utf-8"),
              ensure_ascii=False, indent=1, default=float)
    if figures:
        figure_map(grid)
        figure_text(text, f"{pooled_k}/{pooled_n}")
    print(f"wrote {os.path.relpath(OUT, ROOT)}/numbers.json, tables/, "
          f"{'figures/' if figures else '(no figures)'}")
    return numbers


def write_table(name, lines):
    with open(os.path.join(OUT, "tables", f"{name}.md"), "w", encoding="utf-8") as f:
        f.write("\n".join(lines) + "\n")


# -------------------------------------------------------------------- figures

INK, INK2, SURFACE = "#191919", "#666666", "#ffffff"
POSITIVE, EXPLAINED, NEGATIVE, INCONCLUSIVE = "#2b3a55", "#8fa3c4", "#e3e7ee", "#ffffff"
GROUP_COLOR = {"control": "#257de0", "adapted": "#f47230", "scratch": "#00b894"}


def figure_map(grid):
    """Figure 1 at ACL text width (6.3 in), fonts of 6.5 pt and up."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.patches import Patch, Rectangle

    models = [m for m, *_ in MODELS if any(grid.get((m, d), ("not run",))[0] != "not run"
                                            for d, _ in CANON + RU_OPEN + RU_EXPOSED)]
    blocks = [("Canon", CANON), ("Single-source Russian (H2)", RU_OPEN),
              ("High-exposure Russian (H2e)", RU_EXPOSED)]
    columns, xs, x = [], [], 0.0
    for _, block in blocks:
        for dataset, _ in block:
            if dataset == "trudvsem_vacancies_2026.csv":
                x += 0.25          # the post-cutoff control is outside the H2 family
            columns.append(dataset)
            xs.append(x)
            x += 1
        x += 0.5
    # rows, with a gap and a heading above each lineage
    rows, y, headings = {}, 0.0, []
    for group, name in (("control", "Multilingual"), ("adapted", "Russian adaptations"),
                        ("scratch", "Trained from scratch")):
        members = [m for m in models if GROUP[m] == group]
        if not members:
            continue
        headings.append((name, y))
        y += 0.55
        for m in members:
            rows[m] = y
            y += 1
        y += 0.15
    height = y
    fig, ax = plt.subplots(figsize=(6.3, 0.2 * height + 1.55))
    for model, y0 in rows.items():
        for dataset, x0 in zip(columns, xs):
            verdict, mark = grid.get((model, dataset), ("not run", ""))
            face = {"positive": POSITIVE, "explained": EXPLAINED, "negative": NEGATIVE,
                    "inconclusive": INCONCLUSIVE,
                    "not run": SURFACE}.get(verdict, NEGATIVE)
            ax.add_patch(Rectangle((x0 + 0.05, y0 + 0.07), 0.9, 0.86, facecolor=face,
                                   edgecolor="#bdbdbd" if verdict in ("inconclusive", "not run") else SURFACE,
                                   hatch="/////" if verdict == "inconclusive" else None,
                                   linestyle=(0, (2, 2)) if verdict == "not run" else "-", linewidth=0.5))
            if mark:
                ax.text(x0 + 0.5, y0 + 0.52, mark, ha="center", va="center",
                        color=SURFACE if verdict == "positive" else INK2 if verdict == "not run" else INK,
                        fontsize=4.8 if mark == "OOM" else 5.6,
                        fontweight="bold" if verdict == "positive" else "normal")
    for name, y0 in headings:
        ax.text(-0.1, y0 + 0.3, name, ha="right", va="center", fontsize=6.5, color=INK2,
                style="italic")
    ax.set_xlim(-0.1, xs[-1] + 1.05)
    ax.set_ylim(height, -1.05)
    ax.set_yticks([y0 + 0.5 for y0 in rows.values()])
    ax.set_yticklabels([FIG_LABEL[m] for m in rows], fontsize=7, color=INK)
    ax.set_xticks([x0 + 0.5 for x0 in xs])
    ax.set_xticklabels([FIG_COLUMN[d] for d in columns], rotation=90, fontsize=6.5, color=INK)
    ax.xaxis.tick_top()
    start = 0
    for title, block in blocks:
        x0, x1 = xs[start], xs[start + len(block) - 1] + 1
        ax.plot([x0 + 0.05, x1 - 0.05], [-0.15, -0.15], color=INK2, linewidth=0.6, clip_on=False)
        ax.text((x0 + x1) / 2, -0.3, title, ha="center", va="bottom", fontsize=7, color=INK,
                fontweight="bold")
        start += len(block)
    for side in ("top", "right", "left", "bottom"):
        ax.spines[side].set_visible(False)
    ax.tick_params(length=0, pad=1.5)
    legend = [Patch(facecolor=POSITIVE, label="memorized"),
              Patch(facecolor=EXPLAINED, label="test positive, explained without memory (§5.3)"),
              Patch(facecolor=NEGATIVE, label="negative"),
              Patch(facecolor=INCONCLUSIVE, edgecolor="#bdbdbd", hatch="/////", label="inconclusive"),
              Patch(facecolor=SURFACE, edgecolor="#bdbdbd", linestyle=(0, (2, 2)), label="not run")]
    ax.legend(handles=legend, loc="upper center", bbox_to_anchor=(0.42, -0.01), ncol=5, frameon=False,
              fontsize=6.5, handlelength=1.2, columnspacing=1.1)
    fig.tight_layout(pad=0.2)
    for ext in ("png", "pdf"):
        fig.savefig(os.path.join(OUT, "figures", f"verdict_map.{ext}"), dpi=300, bbox_inches="tight")
    plt.close(fig)


def figure_text(text, pooled_others=None):
    """Figure 2 at ACL text width: the far bin first, as in the text and Table 6."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.patches import Patch

    by_label = {LABEL[m]: m for m, *_ in MODELS}
    order = [label for label in (LABEL[m] for m, *_ in MODELS) if label in text]
    fig, axes = plt.subplots(1, 2, figsize=(6.3, 2.9), sharey=True)
    pooled = None
    if pooled_others:
        k, n = pooled_others.split("/")
        pooled = 100 * int(k) / int(n)
    panels = [("far_bin", "far_n", "ICD-10: name of a far next entry", 4,
               "threshold\n(4 of 121)", pooled, "six other\nmodels pooled"),
              ("okved_names", "okved_n", "OKVED 2: entry name from its code", 14,
               "threshold\n(14 of 250)", OKVED_BASELINE * 100, "lookup\nbaseline")]
    for ax, (key, nkey, title, threshold, tlabel, base, blabel) in zip(axes, panels):
        ys = list(range(len(order)))
        values = [100 * text[k][key] / text[k][nkey] if text[k][key] is not None else 0 for k in order]
        colors = [GROUP_COLOR[text[k]["group"]] for k in order]
        ax.barh(ys, values, color=colors, height=0.66, edgecolor=SURFACE, linewidth=1.5)
        for y0, k, v in zip(ys, order, values):
            if text[k][key] is not None:
                ax.text(v + 0.25, y0, f"{text[k][key]}", va="center", fontsize=6.5, color=INK2,
                        zorder=4, bbox=dict(facecolor=SURFACE, edgecolor="none", pad=0.5))
        n = text[order[0]][nkey]
        ax.axvline(100 * threshold / n, color=INK, linestyle="--", linewidth=0.9, zorder=2)
        ax.text(100 * threshold / n + 0.25, -0.9, tlabel, fontsize=6.3, color=INK, va="bottom")
        if base is not None:
            ax.axvline(base, color=INK2, linestyle=":", linewidth=0.9, zorder=2)
            ax.text(base - 0.25, -0.9, blabel, fontsize=6.3, color=INK2, ha="right", va="bottom")
        ax.set_title(title, fontsize=7.5, color=INK, loc="left", pad=16)
        ax.set_xlabel("% of queries", fontsize=6.5, color=INK2)
        ax.tick_params(labelsize=6.5, colors=INK2, length=0)
        ax.grid(axis="x", color="#eeeeee", linewidth=0.6)
        ax.set_axisbelow(True)
        for side in ("top", "right", "left"):
            ax.spines[side].set_visible(False)
        ax.spines["bottom"].set_color("#bdbdbd")
    axes[0].set_yticks(range(len(order)))
    axes[0].set_yticklabels([FIG_LABEL[by_label[k]] for k in order], fontsize=7, color=INK)
    axes[0].set_ylim(len(order) - 0.4, -1.0)
    fig.legend(handles=[Patch(facecolor=GROUP_COLOR[g], label=GROUP_NAME[g])
                        for g in ("control", "adapted", "scratch")],
               loc="lower center", ncol=3, frameon=False, fontsize=6.5, bbox_to_anchor=(0.55, -0.01))
    fig.tight_layout(rect=(0, 0.06, 1, 1), pad=0.3)
    for ext in ("png", "pdf"):
        fig.savefig(os.path.join(OUT, "figures", f"classifier_text.{ext}"), dpi=300, bbox_inches="tight")
    plt.close(fig)


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--no-figures", action="store_true")
    build(figures=not ap.parse_args().no_figures)
