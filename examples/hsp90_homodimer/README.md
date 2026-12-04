# hsp90_homodimer

Experimental cryo-EM reweighting of the 1,264 residue human Hsp90 alpha homodimer (`amber14-all.xml`, `implicit/gbn2.xml`, 20,546 atoms). Collective variables are inter protomer N terminal domain separation $d_{\text{NTD}}$ (Angstrom) and twist angle $\phi_{\text{twist}}$ (degrees) after C terminal domain alignment. CryoJAX evaluates RELION particle stacks from EMPIAR-11028 in the `27.0` to `10.0 A` bandpass with $C_2$ symmetry marginalization.

## Input files

```
config.json                 cryoWEight experimental JSON configuration (2 WE iterations per round, 100 prior frames)
run.sh                      Runs 2 rounds of iterative reweighting on one workstation
submit.sh                   SLURM GPU batch script
data/
├── open.pdb                Open state homodimer topology and rigid alignment reference
└── closed.pdb              Closed state reference structure (evaluation coordinate excluded from reweighting)
init_MD/
├── hsp90.dcd               100 prior MD conformations from the open basin
├── simulation.py           OpenMM seeding MD script for a longer prior
└── build_system.py         Shared OpenMM forcefield factory
WE_files/
├── west.cfg                WESTPA configuration (minimal adaptive binning, 2 iterations)
├── env.sh, init.sh, run.sh WESTPA environment and startup scripts
├── submit_WE.sh            Standalone SLURM script for individual WE rounds
├── simtime.py              Cumulative WE simulation time script
├── common_files/           bstate.pdb, production.py, cv.py, cv_families.py, build_system.py, seg_config.json
└── westpa_scripts/         runseg.sh, get_pcoord.sh, gen_istate.sh, post_iter.sh
```

## Downloading the experimental cryo-EM dataset

The experimental particle stacks are several gigabytes and excluded from git. Download the human Hsp90 alpha dataset from EMPIAR-11028 (https://www.ebi.ac.uk/empiar/EMPIAR-11028/), split the RELION particles into guiding (`half1`) and withheld (`half2`) sets, and store the files in `examples/hsp90_homodimer/data/` as below.

```
data/
├── open.pdb                      Included in repository
├── closed.pdb                    Included in repository
├── particles_half1_guide.star    RELION STAR file for guiding half1 particles
├── particles_half1/              Half1 .mrcs particle image stacks
├── particles_half2_heldout.star  RELION STAR file for withheld half2 evaluation particles
├── particles_half2/              Half2 .mrcs particle image stacks
├── halfmap1.mrc                  Optional half1 reconstruction map
└── halfmap2.mrc                  Optional half2 reconstruction map
```

If the files sit elsewhere, point `inputs.half1_star`, `inputs.half1_project_dir`, `inputs.half2_star`, and `inputs.half2_project_dir` in `config.json` to that directory or symlink into `data/`.

## Workstation run

```bash
cd ~/cryoWEight/examples/hsp90_homodimer
conda activate cryoweight
bash run.sh
```

Pass `--eval-half2` (`bash run.sh --eval-half2`) to evaluate withheld half2 log likelihood gains each round. Set `N_WORKERS=8 bash run.sh` to change the worker count (default 4).

## SLURM cluster run

```bash
cd ~/cryoWEight/examples/hsp90_homodimer
sbatch submit.sh
```

Edit `--gpus-per-node`, `--partition`, and `--time` in `submit.sh` for your cluster.

## Scaling to the production run

Edit `config.json` and `init_MD/simulation.py` for the 8 round production run.

| Parameter | Example default | Production run | Location |
|---|---|---|---|
| Iterative reweighting rounds | `2` (`--range 2 2`) | `8` (`--range 2 8`) | `run.sh` or command line |
| WE iterations per round | `2` | `30` | `max_total_iterations` in `config.json` |
| Segment length | `5,000` steps (`1.0×10⁻¹¹ s`) | `50,000` steps (`1.0×10⁻¹⁰ s`) | `md.seg_steps` in `config.json` |
| DCD frame interval | `2,500` steps | `25,000` steps | `md.seg_dcd_interval` in `config.json` |
| Prior MD conformations | `100` frames | `1,000` frames (`1.0×10⁻⁹ s`) | `md.init_md_steps` and `init_MD/simulation.py` |

## Output files

Outputs are written in the example directory (see [`TUTORIAL.md`](../../TUTORIAL.md#10-output-files)).

```
reweight_run0/output/       selected_frames.dcd, log_lik_half1.npy, rescaled_weights.npy, round_summary.json, bottleneck_coordinates.txt
reweight_run0/bstates/      Minimized OpenMM basis states and bstates.txt for run1
run1/                       Round 1 WESTPA run (west.h5, traj_segs/, merged_WE/traj_all.dcd, merged_WE/merge_summary.json)
reweight_run1/              Round 1 CryoJAX reweighting and updated basis states
run2/                       Round 2 WESTPA run
reweight_run2/              Round 2 CryoJAX reweighting and updated basis states
```

Evaluate any completed round on withheld half2 particles with `eval`.

```bash
cryoweight eval --config config.json --reweight-dir reweight_run2 --score-half2
```
