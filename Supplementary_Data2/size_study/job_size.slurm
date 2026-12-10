#!/bin/bash
#SBATCH --job-name=sr_size
#SBATCH --account=etur168
#SBATCH --qos=gp_ehpc
#SBATCH --array=0-29
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=28
#SBATCH --time=06:00:00
#SBATCH --output=logs/size_%A_%a.out
#SBATCH --error=logs/size_%A_%a.err
# Slurm copies this script at submission; later edits do not change queued jobs.
set -euo pipefail
module load anaconda/2024.02
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
cd "$SLURM_SUBMIT_DIR/size_study"
B=(cicids nslkdd unsw); bench=${B[$((SLURM_ARRAY_TASK_ID / 10))]}; real=$((SLURM_ARRAY_TASK_ID % 10))
echo "start $(date) host $(hostname) bench $bench realisation $real"
python qsim.py            # stage 0: gradient self-test; the job stops here if it fails
python run_size.py "$bench" "$real" ../raw_data ../primary/locked_dataset.csv ../results --ncpu 28
echo "end $(date)"
