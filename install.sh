#!/bin/bash
#  cryoWEight clean install (OpenMM, WESTPA, PyTorch, CryoJAX, CryoSPAX, JAX)
#  Usage: bash install.sh
set -euo pipefail

ENV_NAME="cryoweight"
SCRIPT_DIR="$(cd "$(dirname "$0")" && pwd)"

if [ "$#" -gt 0 ]; then
    echo "Unknown argument $1 (run bash install.sh with no flags)"
    exit 1
fi

if ! command -v conda >/dev/null 2>&1; then
    echo "ERROR conda not found in PATH. Load conda before running install.sh."
    exit 1
fi

OS="$(uname -s)"
ARCH="$(uname -m)"
SOLVER="conda"
if command -v mamba >/dev/null 2>&1; then
    SOLVER="mamba"
fi

HAS_GPU=false
GPU_NAME="none"
if [ "$OS" = "Linux" ] && command -v nvidia-smi >/dev/null 2>&1 && nvidia-smi -L >/dev/null 2>&1; then
    HAS_GPU=true
    GPU_NAME="$(nvidia-smi --query-gpu=name --format=csv,noheader 2>/dev/null | head -1)"
fi

echo ""
echo "  cryoWEight clean install"
echo "  Date $(date)"
echo "  Host $(uname -n) ($OS $ARCH)    Solver $SOLVER    GPU $GPU_NAME"

if [ "$OS" = "Linux" ] && command -v module >/dev/null 2>&1; then
    module load cuda 2>/dev/null || true
fi

eval "$(conda shell.bash hook)"

echo ""
echo "[1/6] Deactivating active conda environment."
conda deactivate 2>/dev/null || true
conda deactivate 2>/dev/null || true

echo ""
echo "[2/6] Creating fresh $ENV_NAME environment."
conda env remove -n "$ENV_NAME" --yes 2>/dev/null || true
"$SOLVER" create -n "$ENV_NAME" -c conda-forge --override-channels --yes \
    python=3.11 "numpy>=1.26,<2.6" "scipy>=1.12" matplotlib mdtraj tqdm pandas \
    MDAnalysis "openmm>=8.1" scikit-learn pytorch pyyaml h5py westpa mrcfile \
    pytest pytest-cov pytest-sugar pip
conda activate "$ENV_NAME"
ENV_PY="$CONDA_PREFIX/bin/python"
echo "Active interpreter $ENV_PY ($("$ENV_PY" --version))"

echo ""
echo "[3/6] Installing CryoJAX and GPU runtime packages."
if [ "$HAS_GPU" = true ]; then
    echo "NVIDIA GPU detected ($GPU_NAME). Installing CUDA 12 builds of OpenMM, PyTorch, and JAX."
    "$SOLVER" install -n "$ENV_NAME" -c conda-forge --override-channels --yes \
        "cuda-version>=12.0,<13" pytorch-gpu || \
    "$SOLVER" install -n "$ENV_NAME" -c conda-forge --override-channels --yes \
        "cuda-version>=12.0,<13" || true
    "$ENV_PY" -m pip install --quiet "jax[cuda12]" equinox cryojax cryospax
else
    echo "No NVIDIA GPU detected. Installing CPU builds of JAX, CryoJAX, and CryoSPAX."
    "$ENV_PY" -m pip install --quiet jax equinox cryojax cryospax
fi

echo ""
echo "[4/6] Installing cryoWEight from current source."
"$ENV_PY" -m pip install --no-deps -e "$SCRIPT_DIR" --quiet

echo ""
echo "[5/6] Checking OpenMM, WESTPA, PyTorch, and CryoJAX."
"$ENV_PY" - <<'PY'
import cryoweight
import numpy, scipy, matplotlib, mdtraj, tqdm, MDAnalysis, sklearn, pandas, torch, yaml, h5py
import openmm, westpa, jax, jax.numpy as jnp, equinox, cryojax, cryospax, mrcfile
from openmm import Context, LangevinMiddleIntegrator, Platform, System
from openmm.unit import kelvin, picosecond

names = [Platform.getPlatform(i).getName() for i in range(Platform.getNumPlatforms())]
sys_test = System()
sys_test.addParticle(1.0)
plat = Platform.getPlatformByName("CUDA" if "CUDA" in names else "CPU")
try:
    integ = LangevinMiddleIntegrator(300 * kelvin, 1.0 / picosecond, 0.002 * picosecond)
    ctx = Context(sys_test, integ, plat)
except Exception:
    plat = Platform.getPlatformByName("CPU")
    integ = LangevinMiddleIntegrator(300 * kelvin, 1.0 / picosecond, 0.002 * picosecond)
    ctx = Context(sys_test, integ, plat)
del ctx

jax_devs = [str(d) for d in jax.devices()]
float(jnp.ones(4).sum())
print(
    f"cryoWEight {cryoweight.__version__}, OpenMM {openmm.version.version} ({plat.getName()}), "
    f"PyTorch {torch.__version__} (cuda={torch.cuda.is_available()}), "
    f"JAX {jax.__version__} ({jax_devs}), CryoJAX {cryojax.__version__}"
)
PY

echo ""
echo "[6/6] Running unit tests."
cd "$SCRIPT_DIR"
if ! "$ENV_PY" -m pytest tests/ --tb=short; then
    echo "WARNING some unit tests failed (see output above)."
fi

echo ""
echo "  Installation complete."
echo ""
echo "  Run an example with"
echo "    conda activate $ENV_NAME"
echo "    cd examples/chignolin"
echo "    bash run.sh"
