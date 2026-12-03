#!/bin/bash
# Submit from the repo root. Create the log folder first: mkdir -p outputs/logs
#SBATCH -J mlb-features
#SBATCH -p hdr
#SBATCH -N 1 -n 48
#SBATCH -t 02:00:00
#SBATCH -o outputs/logs/features-%j.out

cd "${SLURM_SUBMIT_DIR:-.}"
.venv/bin/python ml_baselines/features.py