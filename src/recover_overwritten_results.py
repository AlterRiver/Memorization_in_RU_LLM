"""Rebuild the results of cells whose gateA file another run overwrote.

Session G2b (2026-12-21) ran two `ru_probe` subsets of the same model on two
cards. Both processes started within the same second, took the same time
stamp, and so wrote the same file names. Each call is appended to the call log
as it happens, so the log holds every call of both runs. The `gateA_` file is
written once, at the end, and the run that finished last kept only its own
cells. The cells of the other card are lost from it (src/run_hf_gate.py now
claims a unique stamp; see `claim_stamp`).

This script rebuilds the lost cells from what survives:
  - the verdict, the count and the delimiter-count `well_formed_rate` from the
    other card's run log, which prints one line per finished cell;
  - the count again from `rescore_calls.py`'s output on the merged call log,
    which must agree;
  - `csv_shape_rate` (the FAIL_ADAPTER floor, src/row_shape.py) from the call
    log. The true next row is not in the log, so the target width is the one
    field count that every prompt row of the cell has. Where prompt rows
    differ in width the rate is left out, not guessed. On the surviving
    hflabs_city cell of the same log this gives 0.956, the recorded value.

Usage:
  python src/recover_overwritten_results.py results/calls_<run>.jsonl \
      --results results/gateA_<run>.json --run-log <other card's log> \
      --rescored results/rescored_<run>.json --out results/gateA_<run>_card1.json
"""

import argparse
import csv
import json
import re
from collections import Counter

LINE = re.compile(r"^\s+(\S+\.csv)\s+(header|row|feature)\s+->\s+(\S+)"
                  r"(?:\s+well-formed (\d+)%)?")


def first_line(text):
    for line in str(text).strip().split("\n"):
        if line.strip():
            return line.strip()
    return ""


def n_fields(line, sep):
    try:
        return len(next(csv.reader([line], delimiter=sep)))
    except (csv.Error, StopIteration):
        return 0


def csv_shape_rate(calls):
    """Share of answers whose first line has the width of every prompt row."""
    sep = "\t" if "\t" in calls[0]["prompt"] else ","
    widths = Counter(n_fields(line, sep) for c in calls
                     for line in c["prompt"].strip().split("\n"))
    if len(widths) != 1:
        return None, dict(widths)
    width = next(iter(widths))
    shaped = sum(bool(first_line(c["response"])) and
                 n_fields(first_line(c["response"]), sep) == width for c in calls)
    return round(shaped / len(calls), 4), dict(widths)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("call_log")
    ap.add_argument("--results", required=True, help="the surviving gateA file")
    ap.add_argument("--run-log", required=True, help="the overwritten run's own log")
    ap.add_argument("--rescored", required=True, help="rescore_calls.py output on the call log")
    ap.add_argument("--out", required=True)
    args = ap.parse_args()

    surviving = json.load(open(args.results, encoding="utf-8"))
    kept = {(r["dataset_key"], r["test"]) for r in surviving["results"]}
    calls = [json.loads(line) for line in open(args.call_log, encoding="utf-8")]
    rescored = {(r["dataset"], r["test"]): r["rescored"]
                for r in json.load(open(args.rescored, encoding="utf-8"))}

    results = []
    for line in open(args.run_log, encoding="utf-8"):
        m = LINE.match(line)
        if not m or "[resumed]" in line:
            continue
        dataset, test, outcome, wf = m.groups()
        if (dataset, test) in kept:
            continue
        entry = {"dataset_key": dataset, "test": test,
                 "recovered_from": f"run log line: {line.strip()}"}
        if test == "header":
            entry["verdict"] = outcome
        else:
            matches, n = (int(x) for x in outcome.split("/"))
            again = rescored.get((dataset, test))
            if again is None or (again["matches"], again["n"]) != (matches, n):
                raise SystemExit(f"{dataset} {test}: run log {matches}/{n}, "
                                 f"rescored {again} — they must agree")
            group = [c for c in calls if c.get("dataset") == dataset
                     and c.get("test") == test and c.get("kind") == "prompt"]
            shape, widths = csv_shape_rate(group)
            entry.update({"matches": matches, "n": n, "rate": matches / n,
                          "well_formed_rate": int(wf) / 100 if wf else None,
                          "csv_shape_rate": shape, "prompt_row_widths": widths,
                          "mean_normalized_levenshtein": again["mean_normalized_levenshtein"],
                          "near_match_rate": again["near_match_rate"]})
        results.append(entry)

    out = {key: surviving[key] for key in ("run", "timestamp_utc", "model", "plan", "group",
                                            "variant", "prompt_language", "prompting",
                                            "protocol", "revision_loaded") if key in surviving}
    out["_recovered"] = __doc__.split("\n\n")[0] + " " + __doc__.split("\n\n")[1].replace("\n", " ")
    out["results"] = results
    with open(args.out, "w", encoding="utf-8") as f:
        json.dump(out, f, ensure_ascii=False, indent=2)
    for r in results:
        print(r["dataset_key"], r["test"], r.get("verdict") or f"{r['matches']}/{r['n']}",
              "csv shape", r.get("csv_shape_rate", "-"))
    print("wrote", args.out)


if __name__ == "__main__":
    main()
