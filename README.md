<div align="center">

<pre>
  ___ _ __ _   _  ___ __      _____(_) __ _| |__ | |_
 / __| '__| | | |/ _ \\ \ /\ / / _ \ |/ _` | '_ \| __|
| (__| |  | |_| | (_) |\ V  V /  __/ | (_| | | | | |_
 \___|_|   \__, |\___/  \_/\_/ \___|_|\__, |_| |_|\__|
           |___/                      |___/
</pre>

### Iterative Weighted Ensemble Molecular Dynamics Reweighted Against Cryo-EM Particle Images

[![CI](https://github.com/anandojha/cryoWEight/actions/workflows/ci.yml/badge.svg)](https://github.com/anandojha/cryoWEight/actions/workflows/ci.yml)
[![codecov](https://codecov.io/gh/anandojha/cryoWEight/graph/badge.svg?token=zMOvXWY6Kb)](https://codecov.io/gh/anandojha/cryoWEight)
[![Python 3.10+](https://img.shields.io/badge/python-3.10+-blue.svg)](https://www.python.org/downloads/)
[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](https://opensource.org/licenses/MIT)
[![Code style: black](https://img.shields.io/badge/code%20style-black-000000.svg)](https://github.com/psf/black)

</div>

## Overview

`cryoWEight` couples WESTPA weighted ensemble molecular dynamics simulations with iterative likelihood reweighting against single-particle cryo-EM images. One unified package supports three likelihood families:

- `synthetic_cryoem` (`cryoem`): Gaussian C-alpha forward model in PyTorch against synthetic particle images with CTF and controlled SNR.
- `experimental_cryoem` (`cryojax`): Marginalized Gaussian image likelihood in CryoJAX against RELION `.star` and `.mrcs` particle stacks with Peng atomic scattering potentials, Fourier bandpass filtering, optional volumetric masking, and optional $C_2$ symmetry averaging.
- `cv`: Collective variable target reweighting for method benchmarks without particle images.

## Installation

Base stack (synthetic cryo-EM, collective variable targets, WESTPA, OpenMM):

```bash
git clone https://github.com/anandojha/cryoWEight.git
cd cryoWEight
bash install.sh
conda activate cryoweight
```

Add the experimental cryo-EM CryoJAX environment (optional):

```bash
bash install.sh --with-cryojax
```

When CryoJAX is installed in a separate environment from WESTPA, set `runtime.cryojax_python` in `config.json` to that environment's Python binary. When CryoJAX is installed in the same environment (`pip install -e ".[cryojax]"`), leave `runtime.cryojax_python` empty.

## Testing

```bash
python -m pytest tests/ -v
```

Without `pytest`:

```bash
python tests/test_cryoweight.py
python -m unittest discover -s tests -p "test_*.py" -v
```

## Quick start

Synthetic benchmark examples (`chignolin`, `trpcage`, `ntl9`, `adk`):

```bash
bash examples/chignolin/run.sh
bash examples/trpcage/run.sh
bash examples/ntl9/run.sh
bash examples/adk/run.sh
```

Experimental cryo-EM (`hsp90`, EMPIAR-11028):

```bash
bash examples/hsp90/run.sh
```

Command-line interface:

```bash
cryoweight --system examples/chignolin --local init
cryoweight --system examples/chignolin --local iterate --range 2 4
cryoweight --system examples/hsp90/config.json --local --n-workers 0 iterate --range 2 8 --eval-half2
cryoweight assemble --system chignolin --dest run_chignolin
cryoweight eval --config config.json --reweight-dir reweight_run8 --score-half2
```

## Package layout

```
cryoweight/
├── cli/          command-line entry point (cryoweight)
├── config/       config.xml and config.json I/O, run-tree assembly, scaffolding
├── cv/           rmsd_rg, adk_angles, dimer_domain_twist, custom module:func hook
├── likelihood/   synthetic cryoER, experimental CryoJAX, CV target, float64 EM solver
├── md/           OpenMM system factory, seeding MD, single-context basis state builder
├── we/           MAB anchors, trajectory merging, basis state filtering, WESTPA runner
└── pipeline/     reweighting rounds, outer loop driver, half-set evaluation, FES plotting
examples/         chignolin, trpcage, ntl9, adk, and hsp90
systems/          production XML and JSON system configurations
shared/           shared WESTPA scripts staged into run directories
templates/        rendered WESTPA templates
tests/            unit, parity, and end-to-end tests
```

## Citation

When using cryoWEight, please cite

> Anupam Anand Ojha, Praveen Ranganath Prabhakar, Ioan Andricioaei, Sonya M. Hanson. cryoWEight: Conformational ensembles from cryo-EM particle images with weighted ensemble simulations (2026). https://doi.org/10.64898/2026.09.28.755042

## License

MIT
