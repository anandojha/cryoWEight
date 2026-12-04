"""Generate the initial Hsp90 homodimer implicit-solvent MD prior from ../config.json."""

import json
from pathlib import Path

from cryoweight.md.init_md import run_init_md

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
CFG = json.loads((ROOT / "config.json").read_text(encoding="utf-8"))
run_init_md(CFG, HERE, input_pdb=ROOT / CFG["inputs"]["open_pdb"], seed=1)
