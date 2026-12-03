# cryoWEight Tutorial

This guide covers configuring and running both synthetic cryo-EM benchmarks (`config.xml`) and experimental single-particle cryo-EM systems (`config.json`).

## 1. Synthetic cryo-EM benchmark (`chignolin`)

1. Assemble the run tree and run three iterations locally:

```bash
cd examples/chignolin
bash run.sh
```

2. Outputs per iteration `k`:
- `run<k>/west.h5` WESTPA trajectory database
- `run<k>/merged_WE/fes.png` 2D free energy landscape over the collective variables
- `reweight_run<k>/output/rescaled_weights.txt` reweighted ensemble weights
- `reweight_run<k>/bstates/bstates.txt` weighted WESTPA basis states for iteration `k + 1`

3. Stopping automatically by KL divergence:

```bash
cryoweight --system examples/chignolin --local iterate --until-converged
```

## 2. Experimental single-particle cryo-EM (`hsp90`)

1. Prepare `data/` with:
- `open.pdb` starting structure aligned to the consensus reconstruction frame
- `particles_half1_guide.star` and particle image stacks for iterative reweighting
- `particles_half2_heldout.star` and particle image stacks for independent evaluation
- optional `closed.pdb` reference for evaluation only

2. Configure `config.json`:
- `likelihood`: `"experimental_cryoem"`
- `cv.family`: `"dimer_domain_twist"` (or `"rmsd_rg"`, `"adk_angles"`, or `"your_module:your_cv_fn"`)
- `cv.alignment_selection`: MDTraj selection for Kabsch alignment onto the consensus frame
- `cryojax.band`: `[low_A, high_A]` Fourier bandpass limits in Angstrom
- `cryojax.likelihood_dof`: effective degrees of freedom (numeric value or `"auto"`)
- `cryojax.marginalize_c2`: `true` for symmetric $C_2$ homodimers
- `runtime.cryojax_python`: optional path to a separate CryoJAX Python binary

3. Run on a GPU allocation:

```bash
cryoweight --system config.json --local --n-workers 0 init
cryoweight --system config.json --local --n-workers 0 iterate --range 2 8 --eval-half2
```

4. Evaluate any round independently against withheld half 2 particles:

```bash
cryoweight eval --config config.json --reweight-dir reweight_run8 --score-half2
```

## 3. Scaffolding a new system

Synthetic benchmark:

```bash
cryoweight new-system --name myprot --solvent implicit --cv rmsd_rg \
  --input-pdb start.pdb --topology-we start.pdb --reference-pdb target.pdb \
  --cv-range 0 12 6 16 --n-pixel 128 --pixel-size 0.5 --snr 1.0 --sigma 1.5
```

Experimental single-particle cryo-EM:

```bash
cryoweight new-system --name mycomplex --likelihood experimental_cryoem \
  --solvent implicit --cv dimer_domain_twist --input-pdb open.pdb \
  --half1-star data/half1.star --half1-project-dir data/half1/ \
  --half2-star data/half2.star --half2-project-dir data/half2/ \
  --band 27.0 10.0 --marginalize-c2
```
