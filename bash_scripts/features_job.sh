#!/bin/bash
#SBATCH -J mlb-features
#SBATCH -p hdr
#SBATCH -N 1 -n 48
#SBATCH -t 02:00:00
#SBATCH -o /net/fs06/d2/dinkinst/outputs/ml-baselines/features-%j.out

cd ~/projects/ml-baselines
.venv/bin/python ml_baselines/features.py