#!/usr/bin/env bash
# sync_to_cluster.sh
#
# Synchronise the local workspace to a remote HPC cluster using rsync.
# Heavy/generated directories (datasets, outputs, caches) are excluded.
#
# Usage:
#   ./sync_to_cluster.sh [REMOTE] [REMOTE_DIR]
#
#   REMOTE      – SSH target, e.g.  user@cluster.example.com
#                 (default: read from env var CLUSTER_HOST)
#   REMOTE_DIR  – Absolute path on the remote host
#                 (default: read from env var CLUSTER_DIR, fallback ~/fl_project)
#
# Environment variable overrides:
#   CLUSTER_HOST   – remote SSH host (overridden by positional arg 1)
#   CLUSTER_DIR    – remote destination path (overridden by positional arg 2)
#   SSH_KEY        – path to SSH private key (optional)
#   SSH_PORT       – SSH port (default: 22)
#   DRY_RUN        – set to "1" to preview changes without transferring
#
# Examples:
#   ./sync_to_cluster.sh user@gpu-cluster.univ.fr /home/user/fl
#   DRY_RUN=1 ./sync_to_cluster.sh                         # preview only
#   CLUSTER_HOST=user@hpc SSH_PORT=2222 ./sync_to_cluster.sh

set -euo pipefail

# ── Configuration ────────────────────────────────────────────────────────────
REMOTE="remotename@ip_address"
REMOTE_DIR="/example/remote/path"
# SSH_KEY="${SSH_KEY:-}"
# SSH_PORT="${SSH_PORT:-22}"
# DRY_RUN="${DRY_RUN:-0}"

LOCAL_DIR="$(cd "$(dirname "$0")" && pwd)"

if [[ -z "${REMOTE}" ]]; then
    echo "ERROR: No remote host specified."
    echo "  Usage:  ./sync_to_cluster.sh user@host /remote/path"
    echo "  Or set: export CLUSTER_HOST=user@host"
    exit 1
fi

# ── SSH options ──────────────────────────────────────────────────────────────
# SSH_OPTS="-p ${SSH_PORT} -o StrictHostKeyChecking=no -o BatchMode=yes"
# if [[ -n "${SSH_KEY}" ]]; then
#     SSH_OPTS="${SSH_OPTS} -i ${SSH_KEY}"
# fi

# ── rsync flags ───────────────────────────────────────────────────────────────
RSYNC_FLAGS=(
    --archive           # preserve permissions, timestamps, symlinks, etc.
    --compress          # compress during transfer
    --human-readable    # human-readable sizes in output
    --progress          # per-file progress
    --partial           # keep partial files on interruption (resume-friendly)
    --delete            # remove remote files that no longer exist locally
    # --rsh="ssh ${SSH_OPTS}"
)

# if [[ "${DRY_RUN}" == "1" ]]; then
#     RSYNC_FLAGS+=(--dry-run)
#     echo "[DRY-RUN] No files will be transferred."
# fi

# ── Exclusions ────────────────────────────────────────────────────────────────
# Add or remove patterns to match your project layout.
EXCLUDES=(
    # Python caches
    "__pycache__/"
    "*.pyc"
    "*.pyo"
    ".pytest_cache/"
    ".mypy_cache/"
    ".ruff_cache/"

    # Virtual environments / conda envs
    ".venv/"
    "venv/"
    "env/"
    ".conda/"

    # Generated experiment outputs (large, reproducible)
    "experiment_outcomes/"
    "logs/"

    # Raw / downloaded datasets
    ".data/"
    "data/"
    "datasets/"

    # Singularity images (large – copy separately if needed)
    "*.sif"
    "*.simg"

    # Git internals
    ".git/"
    ".gitignore"

    # Editor / OS artefacts
    ".vscode/"
    ".idea/"
    "*.DS_Store"
    "Thumbs.db"

    # Temporary files
    "*.tmp"
    "*.log"
    "tmp/"
)

RSYNC_EXCLUDE_ARGS=()
for pattern in "${EXCLUDES[@]}"; do
    RSYNC_EXCLUDE_ARGS+=(--exclude="${pattern}")
done

# ── Summary ──────────────────────────────────────────────────────────────────
echo "=========================================="
echo " Source      : ${LOCAL_DIR}/"
echo " Destination : ${REMOTE}:${REMOTE_DIR}/"
# echo " SSH port    : ${SSH_PORT}"
# [[ -n "${SSH_KEY}" ]] && echo " SSH key     : ${SSH_KEY}"
# [[ "${DRY_RUN}" == "1" ]] && echo " Mode        : DRY-RUN (no transfer)"
echo "=========================================="

# Create the remote destination directory if it does not exist
# ssh ${SSH_OPTS} "${REMOTE}" "mkdir -p '${REMOTE_DIR}'"

# ── Transfer ─────────────────────────────────────────────────────────────────
rsync "${RSYNC_FLAGS[@]}" \
      "${RSYNC_EXCLUDE_ARGS[@]}" \
      "${LOCAL_DIR}/" \
      "${REMOTE}:${REMOTE_DIR}/"

echo ""
echo "Sync complete → ${REMOTE}:${REMOTE_DIR}/"
