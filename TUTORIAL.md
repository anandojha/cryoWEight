# cryoWEight tutorial

cryoWEight recovers conformational ensembles from cryo-EM particle images with weighted ensemble simulations. Sections 1 through 11 document installation, `config.xml` and `config.json` parameters, collective variables, command line runs, production scaling, and output files. Example inputs for all four systems sit in `examples/`.

## 1. Installation

```bash
git clone https://github.com/anandojha/cryoWEight.git
cd cryoWEight
bash install.sh
conda activate cryoweight
```

`install.sh` creates the `cryoweight` conda environment with OpenMM, WESTPA, PyTorch, JAX, Equinox, CryoJAX, CryoSPAX, `mrcfile`, MDTraj, and MDAnalysis, then runs the unit tests. Linux hosts with an NVIDIA GPU receive CUDA 12 builds of OpenMM, PyTorch, and JAX. CPU hosts and macOS receive CPU builds.

## 2. Working directory layout

Each simulation directory holds the input files for MD propagation and reweighting.

```
examples/chignolin/
├── config.xml          XML configuration (or config.json for experimental CryoJAX runs)
├── run.sh              Runs 2 iterative rounds on one workstation
├── submit.sh           SLURM batch submission script
├── data/               Topologies and target conformations or cryo-EM particle stacks
├── init_MD/            Starting PDB, 100 frame prior MD trajectory, simulation.py, build_system.py
└── WE_files/           west.cfg, env.sh, init.sh, run.sh, submit_WE.sh, simtime.py, common_files/, westpa_scripts/
```

The scripts find cryoWEight from parent directories or the installed package. For a copy stored outside the repository, export the checkout path once.

```bash
export CRYOWEIGHT_ROOT=~/cryoWEight
```

## 3. Synthetic cryo-EM configuration (`config.xml`)

Synthetic cryo-EM and collective variable systems (`chignolin`, `ntl9`, `adk`) read `config.xml` with root tag `<cryoweight>`. Top level tags control WESTPA and convergence. Nested blocks `<reweight_config>` and `<seg_config>` hold reweighting and OpenMM segment settings.

### Top level tags

| Tag | Meaning | Example (`chignolin`) |
|---|---|---|
| `n_iterations` | WESTPA subiterations per reweighting round | `2` (production `30`) |
| `walkers_per_bin` | Target WESTPA walkers per bin (`bin_target_counts`) | `4` |
| `segs_per_state` | Initial segments per basis state at `w_init` | `4` |
| `resampling_time_ps` | Weighted ensemble resampling interval in picoseconds (`5.0×10⁻¹² s` for `5`) | `5` (production `20`) |
| `base_boundary_0`, `base_boundary_1` | Outer rectilinear bin edges along collective variables 0 and 1 | `[0.0, 1.0, 2.0, 11.0]` |
| `mab_nbins` | Number of minimal adaptive binning subdivisions | `[15,15]` |
| `mab_at` | Initial anchor location updated after every reweighting round | `[2.5, 4.5]` |
| `sigma_sign` | Anchor direction along collective variable 0 (`+`, `-`, or `auto`) | `+` |
| `sigma_strategy` | Anchor aggressiveness (`permissive`, `moderate`, or `strict`) | `permissive` |
| `topology_explicit`, `topology_stripped` | Full topology PDB and solute analysis topology PDB under `data/` | `topology_explicit.pdb`, `topology_implicit.pdb` |
| `ssh_host` | Remote SLURM submission host (empty when running with `--local`) | empty |
| `convergence/kl_threshold` | Kullback Leibler divergence threshold for `--until-converged` | `0.05` |
| `convergence/max_iterations` | Maximum round index for `--until-converged` | `5` |

### `<reweight_config>` tags

| Tag | Meaning | Example (`chignolin`) |
|---|---|---|
| `likelihood` | Likelihood backend (`cryoem`, `synthetic_cryoem`, or `cv`). `cryoem` and `synthetic_cryoem` project alpha carbon coordinates in PyTorch with contrast transfer function modulation and signal to noise control. `cv` reweights against a collective variable reference. | `cryoem` (default) |
| `solvent_model` | OpenMM solvent type (`explicit` or `implicit`) | `explicit` |
| `ff_main`, `ff_solvent` | OpenMM XML forcefield files | `amber14-all.xml`, `amber14/tip3p.xml` |
| `cv_family` | Collective variable implementation (`rmsd_rg`, `adk_angles`, `dimer_domain_twist`, or `module:func`) | `rmsd_rg` |
| `strip_selection` | MDTraj atom selection retaining solute atoms before reweighting | `not water` |
| `init_md_dir`, `init_md_dcd` | Directory and DCD filename of the Round 0 MD prior | `../init_MD`, `chignolin.dcd` |
| `init_md_max_frames` | Maximum frames read from the Round 0 MD prior | `100` |
| `bin_width` | Two dimensional collective variable clustering grid spacing | `0.1` |
| `select_mode` | Target pool filter (`thresh`, `window`, `ge`, `le`, or `angle_window`) | `thresh` |
| `N_draw`, `step` | Boltzmann target draw size and frame stride before synthetic image projection | `100`, `2` |
| `n_pixel`, `pixel_size` | Synthetic cryo-EM box size in pixels and pixel width in Angstrom | `128`, `0.2` |
| `sigma`, `snr`, `add_ctf` | Atomic Gaussian width (Angstrom), signal to noise ratio, contrast transfer function switch | `1.5`, `1.0`, `true` |
| `defocus_min`, `defocus_max` | Contrast transfer function defocus bounds (micrometers) | `0.027`, `0.09` |
| `em_iterations` | Maximum likelihood weight solver iterations | `5000` |
| `bstate_minimize_max_iterations`, `bstate_md_steps` | OpenMM minimization iterations and relaxation steps per basis state | `100`, `100` |

### `<seg_config>` tags

| Tag | Meaning | Example (`chignolin`) |
|---|---|---|
| `n_steps_per_segment` | OpenMM integration steps per WESTPA segment | `2500` (production `10000`) |
| `dcd_report_interval` | Trajectory write interval per segment (`pcoord_len = n_steps / interval + 1`) | `1250` |
| `timestep_ps` | Langevin integration timestep in picoseconds (`2.0×10⁻¹⁵ s`) | `0.002` |
| `temperature_K`, `friction_per_ps` | Thermostat temperature (Kelvin) and friction coefficient (inverse picoseconds) | `300`, `1` |
| `platform` | OpenMM platform (`CUDA` or `CPU`) | `CUDA` |

## 4. Experimental cryo-EM configuration (`config.json`)

Experimental cryo-EM runs (`examples/hsp90_homodimer/config.json`) compute marginalized Gaussian image likelihoods in CryoJAX against RELION `.star` and `.mrcs` particle stacks, with Peng atomic scattering potentials, Fourier bandpass filtering, optional focus masks, and optional $C_2$ symmetry marginalization.

| Block | Fields | Purpose |
|---|---|---|
| `inputs` | `open_pdb`, `closed_pdb_eval_only`, `half1_star`, `half1_project_dir`, `half2_star`, `half2_project_dir`, `focus_mask` | Starting topology, optional evaluation reference, RELION guiding half1 and withheld half2 particle stacks, optional 3D focus mask |
| `cv` | `family`, `ntd_res_min/max`, `md_res_min/max`, `ctd_res_min/max`, `alignment_selection` | Dimer collective variable definitions and C terminal domain rigid alignment selection |
| `md` | `solvent_model`, `forcefield`, `nonbonded_cutoff_nm`, `timestep_ps`, `init_md_dcd`, `init_md_steps`, `seg_steps`, `seg_dcd_interval` | OpenMM implicit or explicit solvent propagation settings |
| `cryojax` | `band`, `likelihood_dof`, `atom_selection`, `data_sign`, `marginalize_c2`, `b_factors`, `n_images_in_parallel`, `score_block_size` | Fourier bandpass in Angstrom, likelihood degrees of freedom (`float` or `"auto"`), contrast polarity, $C_2$ dimer marginalization, GPU batch sizes |
| `reweight` | `cluster_bin_width_x`, `cluster_bin_width_y`, `em_iterations`, `retain_prev_bstates`, `asymmetric_bstate_filter`, `asymmetric_filter_sigma`, `bstate_mass_cutoff`, `bstate_min_count`, `bstate_max_count`, `sigma_sign`, `sigma_strategy`, `mab_x_bounds`, `mab_y_bounds` | 2D grid clustering, Frank Wolfe stopped float64 maximum likelihood solver, parent basis state retention, asymmetric target filtering, and clamped minimal adaptive binning anchor |
| `we` | `max_total_iterations`, `bin_target_counts`, `segs_per_state`, `mab_nbins`, `mab_at` | WESTPA subiterations, walker counts, and adaptive binning layout |
| `convergence` | `kl_threshold`, `max_iterations` | Outer loop convergence criteria |

## 5. Collective variables and WESTPA settings

Built in collective variable families are in `cryoweight/cv/families.py`.

1. `rmsd_rg` computes alpha carbon root mean square deviation (Angstrom) and radius of gyration (Angstrom) relative to `cv_reference_pdb`.
2. `adk_angles` computes $\theta_{\text{NMP}}$ and $\theta_{\text{LID}}$ hinge angles (degrees) from the five residue selections in `resid_groups`.
3. `dimer_domain_twist` (alias `hsp90_clamp_twist`) aligns homodimer C terminal domains onto `open_pdb` and computes inter protomer N terminal domain distance $d_{\text{NTD}}$ (Angstrom) and twist angle $\phi_{\text{twist}}$ (degrees).
4. Set `cv_family` to `module.path:function_name` for a custom function `fn(traj, ref, cfg)` that returns an `(n_frames, 2)` array.

WESTPA minimal adaptive binning anchors move every round by `sigma_strategy`. `permissive` tries `±3σ`, then `±2σ`, then `±1σ`. `moderate` tries `±2σ`, then `±1σ`. `strict` picks `±1σ`. The direction is set by `sigma_sign`.

## 6. Running cryoWEight

```bash
cd examples/chignolin
conda activate cryoweight
bash run.sh
```

Run the command line interface directly with a config path.

```bash
# Auto mode (init plus rounds 2 through 2)
cryoweight config.xml --local --n-workers 4

# Step by step execution
cryoweight config.xml --local --n-workers 4 init
cryoweight config.xml --local --n-workers 4 iterate --range 2 4

# Convergence stopped loop
cryoweight config.xml --local --n-workers 4 iterate --until-converged

# Experimental CryoJAX run with withheld half2 evaluation every round
cryoweight config.json --local --n-workers 4 --eval-half2 iterate --range 2 8

# Standalone round evaluation on withheld half2 particles
cryoweight eval --config config.json --reweight-dir reweight_run2 --score-half2

# Build a fresh standalone run tree outside examples/
cryoweight assemble --system chignolin --dest /path/to/run_chignolin
```

For SLURM, edit the partition and GPU lines in `submit.sh`.

```bash
cd examples/chignolin
sbatch submit.sh
```

## 7. Scaling from the example runs to production

All four examples default to 2 rounds, 2 WE iterations per round, and 100 starting MD frames. Edit the settings below for the full production runs.

| System | Example defaults | Production parameters |
|---|---|---|
| `chignolin` | 2 rounds, 2 iterations, `5.0×10⁻¹² s` segments, 100 prior frames | 4 to 6 rounds, 30 iterations, `2.0×10⁻¹¹ s` segments (`10,000` steps), 50,000 prior frames (`1.0×10⁻⁶ s`) |
| `ntl9` | 2 rounds, 2 iterations, `5.0×10⁻¹² s` segments, 100 prior frames | 5 to 8 rounds, 40 iterations, `4.0×10⁻¹¹ s` segments (`20,000` steps), 50,000 prior frames (`1.0×10⁻⁶ s`) |
| `adk` | 2 rounds, 2 iterations, `5.0×10⁻¹² s` segments, 100 prior frames | 4 to 6 rounds, 25 iterations, `1.0×10⁻¹⁰ s` segments (`50,000` steps), 10,000 prior frames (`1.0×10⁻⁶ s`) |
| `hsp90_homodimer` | 2 rounds, 2 iterations, `1.0×10⁻¹¹ s` segments, 100 prior frames | 8 rounds, 30 iterations, `1.0×10⁻¹⁰ s` segments (`50,000` steps), 1,000 prior frames (`1.0×10⁻⁹ s`) |

To build a longer MD prior before `init`, increase `<n_steps>` in `config.xml` (or `md.init_md_steps` in `config.json`) and run `python simulation.py` in `init_MD/`.

## 8. Preparing the Hsp90 homodimer experimental dataset

Download the human Hsp90 alpha particle stacks from EMPIAR-11028 (https://www.ebi.ac.uk/empiar/EMPIAR-11028/).

1. Download the aligned RELION particle stacks and metadata from EMPIAR-11028.
2. Split the particles into guiding (`particles_half1_guide.star` and `particles_half1/`) and withheld (`particles_half2_heldout.star` and `particles_half2/`) half sets.
3. Copy or symlink the STAR files, `.mrcs` folders, and optional half maps (`halfmap1.mrc`, `halfmap2.mrc`) into `examples/hsp90_homodimer/data/`.
4. Run `bash run.sh --eval-half2` or `sbatch submit.sh --eval-half2` in `examples/hsp90_homodimer/`.

## 9. Adding a new molecular system

Write a starter config with `cryoweight new-system`.

Synthetic cryo-EM XML example.

```bash
cryoweight new-system \
  --name my_protein \
  --dest my_protein_run \
  --likelihood cryoem \
  --solvent explicit \
  --cv rmsd_rg \
  --input-pdb start.pdb \
  --topology-we solvated.pdb \
  --reference-pdb folded.pdb \
  --topology-stripped solute.pdb \
  --cv-range 0 12 4 14 \
  --n-iterations 10 \
  --tau-ps 20
```

Experimental CryoJAX JSON example.

```bash
cryoweight new-system \
  --name my_dimer \
  --dest my_dimer_run \
  --likelihood experimental_cryoem \
  --solvent implicit \
  --cv dimer_domain_twist \
  --input-pdb open.pdb \
  --reference-pdb closed.pdb \
  --half1-star data/particles_half1.star \
  --half1-project-dir data/particles_half1/ \
  --marginalize-c2 \
  --n-iterations 10 \
  --tau-ps 100
```

Build the run tree (`WE_files/`, `init_MD/`, `scripts/`) from the config file.

```bash
cryoweight assemble --system my_protein_run/my_protein.xml --dest my_protein_run
```

## 10. Output files

Each round writes `runN/` and `reweight_runN/`.

```
reweight_runN/
├── output/
│   ├── selected_frames.dcd           Cluster representative conformations
│   ├── rescaled_weights.txt          Maximum likelihood cluster weights (and .npy for experimental runs)
│   ├── mergd_bins_wght_rescld.txt    Per bin weights read by Kullback Leibler convergence checks
│   ├── bottleneck_coordinates.txt    Minimal adaptive binning anchor positions by sigma level
│   ├── imgs_grid.png                 Synthetic cryo-EM particle gallery (synthetic backend)
│   ├── log_lik_half1.npy             Particle by structure log likelihood matrix (experimental backend)
│   ├── round_summary.json            Effective sample size, anchor, basis state counts, and timings (experimental backend)
│   └── eval_summary.json             Structural and withheld half2 log likelihood metrics (--eval-half2 or eval)
└── bstates/
    ├── bstates.txt                   WESTPA basis state probability table for round N+1
    └── 0000/, 0001/                  Minimized OpenMM XML states and pcoord.init files

runN/
├── west.h5                           WESTPA trajectory, weight, and progress coordinate archive
├── traj_segs/                        Per iteration OpenMM segments (archived as .tar archives)
└── merged_WE/
    ├── traj_all.dcd                  Merged weighted ensemble trajectory passed into reweight_runN
    ├── fes.png                       Two dimensional free energy surface (synthetic backend)
    └── merge_summary.json            Segment count and total MD time (experimental backend)
```

## 11. Troubleshooting

OpenMM falls back to `CPU` if `CUDA` is unavailable. On a GPU node, run `nvidia-smi` and check for a CUDA 12 driver.

In `examples/hsp90_homodimer/`, `run.sh` checks for `data/particles_half1_guide.star` and `data/particles_half1/` before running OpenMM and stops if either is missing.

Running `cryoweight config.xml --local iterate --range 2 4` again skips completed `runN/`, `merged_WE/`, and `reweight_runN/` directories. Pass `--fresh` to overwrite completed stages.
