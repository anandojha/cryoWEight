<div align="center">

<pre>
                                      ██╗    ██╗ ███████╗ ██╗           ██╗        ██╗  
                                      ██║    ██║ ██╔════╝ ╚═╝           ██║        ██║  
 ██████╗ ██╗████╗ ██╗   ██╗  ██████╗  ██║    ██║ ██║      ██╗  ██████╗  ██████╗  ██████╗
██╔════╝ ████╔══╝ ██║   ██║ ██╔═══██╗ ██║ █╗ ██║ █████╗   ██║ ██╔═══██╗ ██╔══██╗ ╚═██╔═╝
██║      ██╔═╝    ██║   ██║ ██║   ██║ ██║███╗██║ ██╔══╝   ██║ ██║   ██║ ██║  ██║   ██║  
██║      ██║      ╚███████║ ██║   ██║ ██║███║██║ ██║      ██║ ╚███████║ ██║  ██║   ██║  
╚██████╗ ██║       ╚════██║ ╚██████╔╝ ╚███╔███╔╝ ███████╗ ██║  ╚════██║ ██║  ██║   ╚███╗
 ╚═════╝ ╚═╝       ██████╔╝  ╚═════╝   ╚══╝╚══╝  ╚══════╝ ╚═╝  ██████╔╝ ╚═╝  ╚═╝    ╚══╝
                   ╚═════╝                                     ╚═════╝                  
</pre>

### Conformational ensembles from cryo-EM particle images with weighted ensemble simulations

<br>

[![CI](https://github.com/anandojha/cryoWEight/actions/workflows/ci.yml/badge.svg)](https://github.com/anandojha/cryoWEight/actions/workflows/ci.yml)
[![codecov](https://codecov.io/gh/anandojha/cryoWEight/graph/badge.svg)](https://codecov.io/gh/anandojha/cryoWEight)

[![Python 3.10+](https://img.shields.io/badge/python-3.10+-blue.svg)](https://www.python.org/downloads/)
[![CUDA](https://img.shields.io/badge/CUDA-12%2B-green.svg)](https://developer.nvidia.com/cuda-toolkit)
[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](https://opensource.org/licenses/MIT)
[![Code style: black](https://img.shields.io/badge/code%20style-black-000000.svg)](https://github.com/psf/black)

</div>

---

## Overview

cryoWEight runs WESTPA weighted ensemble MD in OpenMM and reweights sampled conformations against synthetic or experimental cryo-EM particle images. Each round clusters conformations, computes image log likelihoods, and seeds the next round from reweighted basis states. Simulations run on NVIDIA GPUs with CUDA 12 or newer, or on CPUs.

## Installation

```bash
git clone https://github.com/anandojha/cryoWEight.git
cd cryoWEight
bash install.sh
conda activate cryoweight
```

`install.sh` creates the `cryoweight` conda environment with CUDA 12 builds on Linux GPUs and CPU builds on macOS or CPU machines.

## Testing

```bash
python -m pytest tests/
python -m pytest tests/ -v
```

## Quick start

```bash
conda activate cryoweight
cd examples/chignolin
bash run.sh
```

Each example runs 2 reweighting rounds, 2 WE iterations per round, and 100 starting MD frames. Production settings are in each example README.

## Tutorials

[`TUTORIAL.md`](TUTORIAL.md) documents `config.xml`, `config.json`, collective variables, command line options, and output files.

See [`examples/`](examples/) for the four systems. Each folder has input files, `WE_files/`, `run.sh`, `submit.sh`, and a README.

```
examples/
├── chignolin/          CLN025 hairpin unfolding in explicit water (synthetic cryo-EM)
├── ntl9/               NTL9 folding in implicit OBC2 solvent (synthetic cryo-EM)
├── adk/                Adenylate kinase closed to open transition in explicit water (synthetic cryo-EM)
└── hsp90_homodimer/    Human Hsp90 alpha homodimer open to closed transition (experimental EMPIAR-11028 cryo-EM)
```

## Requirements

```
Python 3.10+
OpenMM 8.1+
WESTPA
PyTorch
JAX
Equinox
CryoJAX
CryoSPAX
mrcfile
MDTraj
MDAnalysis
NumPy
SciPy
Matplotlib
Pandas
scikit-learn
h5py
PyYAML
```

## License

MIT

## Citation

> Anupam Anand Ojha, Praveen Ranganath Prabhakar, Ioan Andricioaei, Sonya M. Hanson. cryoWEight: Conformational ensembles from cryo-EM particle images with weighted ensemble simulations (2026). https://doi.org/10.64898/2026.09.28.755042
