#!/bin/bash
# cryoWEight - Clean install
# Usage:
#   bash install.sh                 # synthetic + collective variable + WESTPA stack
#   bash install.sh --with-cryojax  # also create cryoweight-cryojax env for experimental cryo-EM
set -euo pipefail

ENV_NAME="cryoweight"
CJ_ENV_NAME="cryoweight-cryojax"
WITH_CRYOJAX=false
SCRIPT_DIR="$(cd "$(dirname "$0")" && pwd)"

for arg in "$@"; do
    case "$arg" in
        --with-cryojax) WITH_CRYOJAX=true ;;
        *)
            echo "Unknown option: $arg (supported: --with-cryojax)"
            exit 1
            ;;
    esac
done

if ! command -v conda >/dev/null 2>&1; then
    echo "ERROR: conda not found in PATH. Nothing was removed or installed."
    exit 1
fi

OS="$(uname -s)"
ARCH="$(uname -m)"
echo "cryoWEight clean install on $OS $ARCH (with_cryojax=$WITH_CRYOJAX)"

if [ "$OS" = "Linux" ] && command -v module >/dev/null 2>&1; then
    module load cuda 2>/dev/null || true
fi

eval "$(conda shell.bash hook)"
conda deactivate 2>/dev/null || true

if ! command -v mamba >/dev/null 2>&1; then
    echo "[1/5] Installing mamba into base environment."
    conda install -n base -c conda-forge mamba --yes
fi

echo "[2/5] Creating fresh $ENV_NAME environment."
conda env remove -n "$ENV_NAME" --yes 2>/dev/null || true
mamba env create -f "$SCRIPT_DIR/environment.yml" --yes

if [ "$OS" = "Linux" ] && command -v nvidia-smi >/dev/null 2>&1; then
    echo "[3/5] Installing CUDA build of OpenMM."
    mamba install -n "$ENV_NAME" -c conda-forge "cuda-version>=12.0" --yes || true
else
    echo "[3/5] No NVIDIA GPU detected; keeping CPU OpenMM build."
fi

echo "[4/5] Installing cryoWEight package (editable)."
conda run -n "$ENV_NAME" python -m pip install -e "$SCRIPT_DIR" --quiet

if [ "$WITH_CRYOJAX" = true ]; then
    echo "[4b/5] Creating $CJ_ENV_NAME environment for experimental CryoJAX scoring."
    conda env remove -n "$CJ_ENV_NAME" --yes 2>/dev/null || true
    mamba env create -f "$SCRIPT_DIR/environment_cryojax.yml" --yes
    conda run -n "$CJ_ENV_NAME" python -m pip install --no-deps -e "$SCRIPT_DIR" --quiet
fi

echo "[5/5] Verifying installation."
conda run -n "$ENV_NAME" python - <<'PY'
import cryoweight
import numpy, scipy, matplotlib, mdtraj, tqdm, MDAnalysis, sklearn, pandas, torch, yaml, h5py
import openmm, westpa
from openmm import Platform
names = [Platform.getPlatform(i).getName() for i in range(Platform.getNumPlatforms())]
print(f"cryoWEight {cryoweight.__version__}, OpenMM {openmm.version.version}, platforms {names}")
PY

echo "Install complete. Activate with: conda activate $ENV_NAME"
if [ "$WITH_CRYOJAX" = true ]; then
    echo "Set runtime.cryojax_python in config.json to the Python binary inside $CJ_ENV_NAME."
fi
