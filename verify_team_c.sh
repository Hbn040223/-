#!/usr/bin/env bash
# Run from an environment with the pinned vendor module and PyTorch available.
set -euo pipefail
cd "$(dirname "$0")"
root=$(cd .. && pwd)
bank=${BANK:-$root/03_runs/bank}
data=$root/02_data/images
split=$root/02_data/split.json
if [[ $# == 0 ]]; then
    run=$(mktemp -d "$root/03_runs/verify-XXXXXXXX")
    echo "Verification directory $run"
    python -u src/wht_tiles/bench_c.py --bank "$bank" --data "$data" --split "$split" --out "$run/03_runs/paired"
elif [[ $# == 1 && $1 == --existing ]]; then
    run=$root
else
    echo 'Usage: bash verify_team_c.sh [--existing]' >&2
    exit 2
fi
pair=$run/03_runs/paired
report=$run/04_reports
python - "$pair" "$split" <<'PY'
import hashlib, json, sys
from pathlib import Path
pair, split = map(Path, sys.argv[1:])
s = json.loads((pair/'summary.json').read_bytes())
info = json.loads((pair/'run.json').read_bytes())
if (s['n'], s['exact'], s['categories'], s['max_delta']) != (1760,1760,30,0):
    raise SystemExit('Incomplete benchmark or outputs differ')
if hashlib.sha256(split.read_bytes()).hexdigest() != info['split']:
    raise SystemExit('Split mismatch')
for name, digest in info['source'].items():
    if hashlib.sha256((Path('src/wht_tiles')/name).read_bytes()).hexdigest() != digest:
        raise SystemExit(f'Source mismatch: {name}')
PY
if [[ ! -f $report/dev/diagnostic.json ]]; then
    mkdir -p "$report"
    stage=$(mktemp -d "$report/score-XXXXXXXX")
    python -u src/wht_tiles/diagnose_c.py --run "$pair" --split "$split" --data "$data" --out "$stage/dev"
    mv -T -n "$stage/dev" "$report/dev"
    rmdir "$stage"
fi
python - "$report/dev/diagnostic.json" <<'PY'
import json,sys
with open(sys.argv[1]) as f:
    d=json.load(f)
if (d['categories'],d['images']) != (30,1760):
    raise SystemExit('Incomplete diagnostic')
PY
python src/wht_tiles/summarize_c.py "$run"
echo "$report/本轮结果.md"
