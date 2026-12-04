#!/bin/bash
set -euo pipefail
cd "$(dirname "$0")"

if [ ! -f "data/particles_half1_guide.star" ] || [ ! -d "data/particles_half1" ]; then
  echo "Experimental Hsp90 particle stacks were not found in $(pwd)/data/." >&2
  echo "Download EMPIAR-11028 particles and STAR files (see README.md) and place them in data/." >&2
  exit 1
fi

ROOT="${CRYOWEIGHT_ROOT:-$(pwd)}"
while [ ! -f "$ROOT/cryoWEight.py" ] && [ "$ROOT" != "/" ]; do ROOT="$(dirname "$ROOT")"; done
if [ ! -f "$ROOT/cryoWEight.py" ]; then
  ROOT="$(python -c 'import os, cryoweight; print(os.path.dirname(os.path.dirname(os.path.abspath(cryoweight.__file__))))' 2>/dev/null || true)"
fi
if [ -f "$ROOT/cryoWEight.py" ]; then
  export PYTHONPATH="$ROOT${PYTHONPATH:+:$PYTHONPATH}"
  export CRYOWEIGHT_ROOT="$ROOT"
  CMD=(python "$ROOT/cryoWEight.py")
elif command -v cryoweight >/dev/null 2>&1; then
  CMD=(cryoweight)
else
  echo "cryoWEight not found. Install the package or set CRYOWEIGHT_ROOT." >&2
  exit 1
fi

N_WORKERS="${N_WORKERS:-4}"
rm -rf run1 run2 reweight_run0 reweight_run1 reweight_run2
"${CMD[@]}" config.json --local --n-workers "$N_WORKERS" --range 2 2 "$@"
