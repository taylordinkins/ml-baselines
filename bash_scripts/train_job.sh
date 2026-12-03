#!/bin/bash
# Retrain baseline classifiers as a Slurm array job: one task per site.
# Each task gets a full HDR node (48 cores, required on HDR) and trains all
# model types for that site in parallel, splitting the cores evenly.
#
# Submit from the repo root. Create the log folder first: mkdir -p outputs/logs
#
# Default: all 9 sites (9 tasks, max 4 at once), settings from the shipped final models.
#   sbatch bash_scripts/train_job.sh
#
# Settings are environment variables (pass with --export=ALL,...). Set --array to
# 0..(number of sites - 1), and always keep a %N throttle:
#   MODELS   model types              (default: "mlp random_forest gradient_boosting")
#   SITES    sites                    (default: all 9)
#   MODE     manual | grid            (default: manual)
#   SHIPPED  1 = --from-shipped       (default: 1; manual mode only)
#   SAVE     1 = save trained models  (default: 0)
#   SUFFIX   file name suffix         (default: repl)
#   SKIP_MISSING 1 = --skip-missing-years (default: 0; needed for RPB, THD)
#   EXTRA    other arguments for scripts/train_model.py
#
# Examples:
#   sbatch --array=0-8%4 --export=ALL,MODELS=mlp bash_scripts/train_job.sh
#   sbatch --array=0%1 --export=ALL,MODELS=mlp,SITES=MHD,SAVE=1 bash_scripts/train_job.sh
#   sbatch --array=0-8%4 --export=ALL,MODE=grid,SUFFIX=grid bash_scripts/train_job.sh
#   sbatch --array=0-1%2 --export=ALL,SITES="RPB THD",SKIP_MISSING=1 bash_scripts/train_job.sh
#
# Per-model logs: $LOGDIR/train-<jobid>_<task>-<model>.log
# Then summarise: .venv/bin/python scripts/summarise_results.py

#SBATCH -J mlb-train
#SBATCH -p hdr
#SBATCH -N 1
#SBATCH -n 1
#SBATCH -c 48
#SBATCH -t 04:00:00
#SBATCH --array=0-8%4
#SBATCH -o outputs/logs/train-%A_%a.out

set -euo pipefail

read -r -a MODEL_LIST <<< "${MODELS:-mlp random_forest gradient_boosting}"
read -r -a SITE_LIST <<< "${SITES:-CGO CMN GSN JFJ MHD RPB SMO THD ZEP}"
MODE="${MODE:-manual}"
SHIPPED="${SHIPPED:-1}"
SAVE="${SAVE:-0}"
SUFFIX="${SUFFIX:-repl}"
SKIP_MISSING="${SKIP_MISSING:-0}"
EXTRA="${EXTRA:-}"
LOGDIR=outputs/logs

N_SITES=${#SITE_LIST[@]}
IDX=${SLURM_ARRAY_TASK_ID:-0}
if (( IDX >= N_SITES )); then
    echo "Task ${IDX} is out of range (${N_SITES} sites). Nothing to do."
    exit 0
fi
SITE=${SITE_LIST[$IDX]}

# Split the node's cores evenly between the models running side by side.
CORES=${SLURM_CPUS_PER_TASK:-48}
THREADS=$(( CORES / ${#MODEL_LIST[@]} ))
# LOKY_MAX_CPU_COUNT also limits scikit-learn n_jobs=-1 (random forest, grid search).
export OMP_NUM_THREADS=$THREADS MKL_NUM_THREADS=$THREADS OPENBLAS_NUM_THREADS=$THREADS LOKY_MAX_CPU_COUNT=$THREADS

cd "${SLURM_SUBMIT_DIR:-.}"
mkdir -p "$LOGDIR"
echo "Host $(hostname), task ${IDX}: ${SITE} / ${MODEL_LIST[*]} / ${MODE} / ${THREADS} threads each / commit $(git rev-parse --short HEAD)"

PIDS=()
for MODEL in "${MODEL_LIST[@]}"; do
    ARGS=(--site "$SITE" --model-type "$MODEL" --mode "$MODE" --suffix "$SUFFIX")
    if [[ "$MODE" == "manual" && "$SHIPPED" == "1" ]]; then ARGS+=(--from-shipped); fi
    if [[ "$SAVE" == "1" ]]; then ARGS+=(--save); fi
    if [[ "$SKIP_MISSING" == "1" ]]; then ARGS+=(--skip-missing-years); fi

    .venv/bin/python scripts/train_model.py "${ARGS[@]}" $EXTRA \
        > "${LOGDIR}/train-${SLURM_ARRAY_JOB_ID:-local}_${IDX}-${MODEL}.log" 2>&1 &
    PIDS+=($!)
    echo "Started ${SITE} / ${MODEL} (pid $!)"
done

# Wait for each model; fail the task if any of them failed.
STATUS=0
for i in "${!PIDS[@]}"; do
    if ! wait "${PIDS[$i]}"; then
        echo "FAILED: ${SITE} / ${MODEL_LIST[$i]} (see its .log file)"
        STATUS=1
    fi
done
echo "Done: ${SITE} (status ${STATUS})"
exit $STATUS