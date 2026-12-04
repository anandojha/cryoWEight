#!/bin/bash
#SBATCH --job-name=cryoWEight       
#SBATCH --partition=gpu   
#SBATCH --nodes=1
#SBATCH --gpus-per-node=4                    
#SBATCH --ntasks-per-node=8
#SBATCH --cpus-per-task=4
#SBATCH --mem=256G
#SBATCH --time=30:00:00

module load cuda 2>/dev/null || true
source "$(conda info --base)/etc/profile.d/conda.sh"
conda activate cryoweight
source env.sh
rm -f west.log
w_run --n-workers "${WM_N_WORKERS:-32}" --work-manager processes "$@" &> west.log
