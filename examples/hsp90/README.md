# Human Hsp90alpha experimental cryo-EM example

Iterative reweighting of the open human Hsp90alpha homodimer against experimental single particle cryo-EM images (EMPIAR-11028, PDB 7KRJ).

## Required inputs under `examples/hsp90/data/`

- `open.pdb` open homodimer starting structure (1,264 residues, 20,546 atoms)
- `closed.pdb` closed reference homodimer (PDB 7KRJ, evaluation only)
- `particles_half1_guide.star` and `particles_half1/` (10,000 half 1 particle images for iterative reweighting)
- `particles_half2_heldout.star` and `particles_half2/` (10,000 withheld half 2 particle images for evaluation)

## Environment

If CryoJAX runs in a separate conda environment from WESTPA, set `runtime.cryojax_python` in `config.json` to the absolute path of the CryoJAX Python binary. When CryoJAX is installed in the same environment (`pip install -e ".[cryojax]"`), keep `runtime.cryojax_python` empty.

## Run

```bash
bash run.sh
```
