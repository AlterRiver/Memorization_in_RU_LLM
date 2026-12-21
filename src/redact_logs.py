"""A copy of results/ that can be published: rows of files whose licence does
not allow redistribution are replaced by their SHA-256 hashes.

DATA_LICENCES.md: the retail-chain table (Kaggle, no licence stated) and the
"Alice" competition sessions (competition rules only) may be used for testing
but not redistributed. Their rows reach results/ inside the call logs, as
prompts and responses, and inside the header-test entries of the gateA
summaries (the true continuation, the answer, the library's printout). This
script copies results/ to --out; in every call log it replaces the prompt and
the response of each call on those files by "sha256:<hex digest>" of the
original text, marking the call "redacted", and in every other JSON file it
does the same to each text field of an entry that names one of those files,
except the fields that identify the entry. Everything else is copied
unchanged. results/ itself is
never modified: the private repository keeps the raw logs, from which every
count is rebuilt.

After writing, the copy is scanned for every prompt line of the redacted
calls that is at least 20 characters long; any file in which such a line
still occurs is listed and the exit status is 1.

Usage:
  python src/redact_logs.py --out release/results
"""

import argparse
import hashlib
import json
import os
import shutil
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
RESTRICTED = ("russian_retail.csv", "alice_train_sessions.csv")


def digest(text):
    return "sha256:" + hashlib.sha256((text or "").encode("utf-8")).hexdigest()


KEEP = {"model", "dataset", "dataset_key", "test", "verdict", "variant", "prompt_language",
        "revision", "revision_requested", "revision_loaded", "kind", "t", "error"}


def redact_entries(node, restricted, inside):
    """Hash every long text field of an entry that names a restricted file.
    Returns True if anything changed."""
    changed = False
    if isinstance(node, dict):
        here = inside or node.get("dataset") in restricted or node.get("dataset_key") in restricted
        for key, value in node.items():
            if here and isinstance(value, str) and key not in KEEP and len(value) >= 20 \
                    and not value.startswith("sha256:"):
                node[key] = digest(value)
                changed = True
            elif isinstance(value, (dict, list)):
                changed |= redact_entries(value, restricted, here)
    elif isinstance(node, list):
        for i, value in enumerate(node):
            if inside and isinstance(value, str) and len(value) >= 20 and not value.startswith("sha256:"):
                node[i] = digest(value)
                changed = True
            elif isinstance(value, (dict, list)):
                changed |= redact_entries(value, restricted, inside)
    return changed


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True)
    ap.add_argument("--datasets", nargs="+", default=list(RESTRICTED))
    args = ap.parse_args()
    src = os.path.join(ROOT, "results")
    out = os.path.abspath(args.out)
    if os.path.commonpath([out, src]) == src:
        sys.exit("--out must be outside results/")
    if os.path.exists(out):
        shutil.rmtree(out)
    shutil.copytree(src, out)
    restricted, secrets, redacted_calls = set(args.datasets), set(), 0
    for folder, _, files in os.walk(out):
        for name in files:
            if not name.endswith(".jsonl"):
                continue
            path = os.path.join(folder, name)
            lines, changed = [], False
            with open(path, encoding="utf-8") as f:
                for line in f:
                    call = json.loads(line)
                    if call.get("dataset") in restricted:
                        for line_of_prompt in (call.get("prompt") or "").split("\n"):
                            if len(line_of_prompt.strip()) >= 20:
                                secrets.add(line_of_prompt.strip())
                        call["prompt"] = digest(call.get("prompt"))
                        call["response"] = digest(call.get("response"))
                        call["redacted"] = True
                        redacted_calls += 1
                        changed = True
                    lines.append(json.dumps(call, ensure_ascii=False))
            if changed:
                with open(path, "w", encoding="utf-8") as f:
                    f.write("\n".join(lines) + "\n")
    for folder, _, files in os.walk(out):
        for name in files:
            if name.endswith(".json"):
                path = os.path.join(folder, name)
                try:
                    data = json.load(open(path, encoding="utf-8"))
                except (UnicodeDecodeError, json.JSONDecodeError):
                    continue
                if redact_entries(data, restricted, inside=False):
                    with open(path, "w", encoding="utf-8") as f:
                        json.dump(data, f, ensure_ascii=False, indent=1)
    leaks = []
    for folder, _, files in os.walk(out):
        for name in files:
            path = os.path.join(folder, name)
            try:
                text = open(path, encoding="utf-8").read()
            except (UnicodeDecodeError, OSError):
                continue
            if any(s in text for s in secrets):
                leaks.append(os.path.relpath(path, out))
    print(f"redacted {redacted_calls} calls on {', '.join(sorted(restricted))}; "
          f"scanned for {len(secrets)} prompt lines")
    if leaks:
        print("rows still present in:", *leaks, sep="\n  ")
        sys.exit(1)
    print("no restricted row left in", out)


if __name__ == "__main__":
    main()
