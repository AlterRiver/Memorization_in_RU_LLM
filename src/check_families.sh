#!/usr/bin/env bash
# Recompute the paper's two Holm families from the committed files and compare
# them with the committed ones. Needs no dataset file and no GPU.
#   bash src/check_families.sh
set -euo pipefail
cd "$(dirname "$0")/.."
out=$(mktemp -d); trap 'rm -rf "$out"' EXIT
shape=results/row_shape_20261003T124625Z.json

python src/family_holm.py --group ru_pre_cutoff --shape $shape \
  --prefix results/prefix_baseline_ru_probe_*.json \
  --diagnostics results/classifier_diagnostics_exposure_20260929T045154Z.json \
  --results "results/gateA_ru_probe*_completion_*.json" --out "$out/h2.json" > /dev/null
python src/family_holm.py --group ru_exposure --shape $shape \
  --prefix results/prefix_baseline_exposure_*.json \
  --diagnostics results/classifier_diagnostics_exposure_*.json \
  --results "results/gateA_exposure_*_completion_*.json" --out "$out/h2e.json" > /dev/null

python - "$out" <<'PY'
import json, sys
out = sys.argv[1]
ok = True
for new, old in (("h2.json", "results/h2_family_20261220T180929Z.json"),
                 ("h2e.json", "results/h2e_family_joint_20261220T150920Z.json")):
    a, b = json.load(open(f"{out}/{new}")), json.load(open(old))
    # the order of the entries follows the order of the input files, not a result
    same = all(sorted(map(json.dumps, a[k])) == sorted(map(json.dumps, b[k]))
               for k in ("cells", "header", "not_measured"))
    ok &= same
    print(f"{old}: {len(b['cells'])} cells, {'identical' if same else 'DIFFERENT'}")
sys.exit(0 if ok else 1)
PY
