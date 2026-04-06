#!/usr/bin/env bash
# run_hpc.sh
#
# Submit federated-learning experiments to an HPC cluster using SLURM + Singularity.
# Each row of the parameter CSV becomes one SLURM array task.
#
# Prerequisites:
#   - Singularity/Apptainer installed on the cluster
#   - A pre-built .sif image (built from configs/federated.def or equivalent)
#   - SLURM scheduler
#
# Usage:
#   sbatch run_hpc.sh [SIF_FILE] [PARAMS_FILE]
#
#   SIF_FILE     – path to your Singularity image   (default: federated.sif)
#   PARAMS_FILE  – CSV under configs/run_params/     (default: test.csv)
#
# Environment variable overrides (set before sbatch or as --export= flags):
#   SIF_FILE, PARAMS_FILE, BIND_PATHS
#
# Examples:
#   sbatch run_hpc.sh
#   sbatch run_hpc.sh /scratch/myproject/federated.sif my_grid.csv
#   SIF_FILE=/data/fl.sif sbatch run_hpc.sh
#   sbatch --array=0-3 run_hpc.sh   # run only the first 4 experiments
#
# ── SLURM directives ────────────────────────────────────────────────────────
# Adjust these to match your cluster's partition, time, and resource limits.
#
#SBATCH -p GPU48Go
#SBATCH --job-name=fl_backdoor
#SBATCH --output=logs/slurm_%A_%a.out
#SBATCH --error=logs/slurm_%A_%a.err
#SBATCH --partition=gpu
#SBATCH --gres=gpu:1
# Array range is set dynamically below; you can also hard-code it here, e.g.:
#   ##SBATCH --array=0-7
# ────────────────────────────────────────────────────────────────────────────

set -euo pipefail

# ── Configuration ────────────────────────────────────────────────────────────
SIF_FILE="${1:-${SIF_FILE:-federated.sif}}"
PARAMS_FILE="${2:-${PARAMS_FILE:-test.csv}}"

# Extra host paths to bind into the container (colon-separated, same as --bind)
# Defaults to the workspace and a shared data directory if DATA_DIR is set.
WORKSPACE="$(cd "$(dirname "$0")" && pwd)"
BIND_PATHS="${BIND_PATHS:-${WORKSPACE}:/workspace}"

CSV_PATH="${WORKSPACE}/configs/run_params/${PARAMS_FILE}"
LOGS_DIR="${WORKSPACE}/logs"

# ── Validation ───────────────────────────────────────────────────────────────
if [[ ! -f "${SIF_FILE}" ]]; then
    echo "ERROR: Singularity image '${SIF_FILE}' not found."
    echo "  Build it with:  singularity build federated.sif configs/federated.def"
    exit 1
fi

if [[ ! -f "${CSV_PATH}" ]]; then
    echo "ERROR: parameter file '${CSV_PATH}' not found."
    exit 1
fi

mkdir -p "${LOGS_DIR}"

# ── Dynamic array range ──────────────────────────────────────────────────────
# If SLURM_ARRAY_TASK_ID is not already set (i.e. script is re-submitted without
# an explicit --array flag), compute the range from the CSV and re-submit.
if [[ -z "${SLURM_ARRAY_TASK_ID:-}" ]]; then
    TOTAL=$(tail -n +2 "${CSV_PATH}" | wc -l | tr -d ' ')
    if [[ "${TOTAL}" -eq 0 ]]; then
        echo "ERROR: '${CSV_PATH}' contains no data rows."
        exit 1
    fi
    MAX_ID=$((TOTAL - 1))

    echo "Re-submitting as SLURM array job with --array=0-${MAX_ID} ..."
    sbatch --array="0-${MAX_ID}" \
           --export=ALL,SIF_FILE="${SIF_FILE}",PARAMS_FILE="${PARAMS_FILE}",BIND_PATHS="${BIND_PATHS}" \
           "$0" "${SIF_FILE}"
    exit 0
fi

# ── Per-task execution ───────────────────────────────────────────────────────
PARAM_ID="${SLURM_ARRAY_TASK_ID}"

echo "=========================================="
echo " SLURM job      : ${SLURM_JOB_ID:-N/A} (task ${PARAM_ID})"
echo " SIF image      : ${SIF_FILE}"
echo " Parameter file : ${PARAMS_FILE}  (row ${PARAM_ID})"
echo " Bind paths     : ${BIND_PATHS}"
echo " Workspace      : ${WORKSPACE}"
echo "=========================================="

# Check for GPU availability (informational)
if command -v nvidia-smi &>/dev/null; then
    nvidia-smi --query-gpu=name,memory.total --format=csv,noheader || true
fi

singularity exec \
    --nv \
    --bind "${BIND_PATHS}" \
    --pwd  /workspace \
    "${SIF_FILE}" \
    python training.py \
        --paramId  "${PARAM_ID}"

echo "Task ${PARAM_ID} finished at $(date)"
