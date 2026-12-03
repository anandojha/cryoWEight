#!/bin/bash
set -euo pipefail
REPO="$(cd "$(dirname "$0")/../.." && pwd)"
WORK="${1:-run}"
SYS="examples/hsp90"

cd "$(dirname "$0")"
if [ ! -f "data/open.pdb" ] || [ ! -f "data/particles_half1_guide.star" ]; then
  echo "Place open.pdb and the RELION half-set particle stack under examples/hsp90/data/ first."
  echo "See examples/hsp90/README.md for exact file layout."
  exit 1
fi

python "$REPO/assemble.py" --system "$SYS" --dest "$WORK"
cd "$WORK"
python "$REPO/cryoWEight.py" --system config.json --local --n-workers 0 init
python "$REPO/cryoWEight.py" --system config.json --local --n-workers 0 iterate --range 2 8
