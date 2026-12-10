#!/bin/bash
#SBATCH --job-name=sr_gradvar
#SBATCH --account=etur168
#SBATCH --qos=gp_ehpc
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=28
#SBATCH --time=04:00:00
#SBATCH --output=logs/gradvar_%j.out
#SBATCH --error=logs/gradvar_%j.err
set -euo pipefail
module load anaconda/2024.02
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
cd "$SLURM_SUBMIT_DIR/size_study"
echo "start $(date) host $(hostname)"
python qsim.py
mkdir -p ../results
python gradvar.py ../primary/locked_dataset.csv ../results/gradient_statistics.json --ncpu 28
echo "end $(date)"
