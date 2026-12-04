# chignolin

Explicit solvent unfolding of the 10 residue CLN025 hairpin (`amber14-all.xml`, `amber14/tip3p.xml`, 2,535 atoms, 138 solute atoms). Collective variables are alpha carbon root mean square deviation and radius of gyration relative to the folded hairpin. Synthetic cryo-EM images (`128 x 128`, `0.2 A`, signal to noise ratio `1.0`) are projected from unfolded conformations with root mean square deviation at least `4.0 A`.

## Input files

```
config.xml                  cryoWEight XML configuration (2 WE iterations per round, 100 prior frames)
run.sh                      Runs 2 rounds of iterative reweighting on one workstation
submit.sh                   SLURM GPU batch script
data/
├── topology_explicit.pdb   Solvated Chignolin topology for OpenMM and WESTPA
├── topology_implicit.pdb   Solute topology for synthetic cryo-EM image comparison
└── image.dcd               1,000 target pool frames
init_MD/
├── 1UAO.pdb                Starting experimental hairpin structure
├── chignolin.pdb           Minimized solvated structure
├── topology_explicit.pdb   Solvated topology for chignolin.dcd
├── chignolin.dcd           100 prior MD conformations from the folded basin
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

## Workstation run

```bash
cd ~/cryoWEight/examples/chignolin
conda activate cryoweight
bash run.sh
```

Set `N_WORKERS=8 bash run.sh` to change the worker count (default 4).

## SLURM cluster run

```bash
cd ~/cryoWEight/examples/chignolin
sbatch submit.sh
```

Edit `--gpus-per-node`, `--partition`, and `--time` in `submit.sh` for your cluster.

## Scaling to the production run

Edit `config.xml` and `init_MD/simulation.py` for the full production run.

| Parameter | Example default | Production run | Location |
|---|---|---|---|
| Iterative reweighting rounds | `2` (`--range 2 2`) | `4` to `6` (`--until-converged`) | `run.sh` or command line |
| WE iterations per round | `2` | `30` | `<n_iterations>` in `config.xml` |
| Segment length | `2,500` steps (`5.0×10⁻¹² s`) | `10,000` steps (`2.0×10⁻¹¹ s`) | `<n_steps_per_segment>` in `config.xml` |
| DCD frame interval | `1,250` steps | `5,000` steps | `<dcd_report_interval>` in `config.xml` |
| Resampling time | `5` ps (`5.0×10⁻¹² s`) | `20` ps (`2.0×10⁻¹¹ s`) | `<resampling_time_ps>` in `config.xml` |
| Prior MD conformations | `100` frames | `50,000` frames (`1.0×10⁻⁶ s`) | `<init_md_max_frames>` and `init_MD/simulation.py` |
| Target Boltzmann draw | `100` frames (`step=2`, `50` images) | `1,000` frames (`step=2`, `500` images) | `<N_draw>` and `<step>` in `config.xml` |

## Output files

Outputs are written in the example directory (see [`TUTORIAL.md`](../../TUTORIAL.md#10-output-files)).

```
reweight_run0/              Round 0 reweighting of init_MD/chignolin.dcd and basis states for run1
run1/                       Round 1 WESTPA run (west.h5, traj_segs/, merged_WE/fes.png)
reweight_run1/              Round 1 reweighting, bottleneck coordinates, and filtered basis states
run2/                       Round 2 WESTPA run
reweight_run2/              Round 2 reweighting and updated basis states
```
