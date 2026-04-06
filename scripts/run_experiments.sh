#!/usr/bin/env bash
# run_experiments.sh
#
# Loop over every row of a parameter CSV and run one experiment per row.
#
# Usage:
#   ./run_experiments.sh
#
# Examples:
#   ./run_experiments.sh                          # runs all rows in test.csv
#   ./run_experiments.sh my_grid.csv              # custom CSV
#   ./run_experiments.sh test.csv python3         # explicit Python binary
#   ./run_experiments.sh test.csv "python -u"     # unbuffered output

set -euo pipefail

CSV_PATH="configs/run_params/experiments_file.csv"

if [[ ! -f "${CSV_PATH}" ]]; then
    echo "ERROR: parameter file '${CSV_PATH}' not found."
    exit 1
fi

# Count data rows (total lines minus the header)
TOTAL=$(tail -n +2 "${CSV_PATH}" | wc -l)
TOTAL=$((TOTAL))  # trim whitespace

if [[ "${TOTAL}" -eq 0 ]]; then
    echo "ERROR: '${CSV_PATH}' contains no data rows."
    exit 1
fi

echo "=========================================="
echo " Parameter file : ${CSV_PATH}"
echo " Experiments    : ${TOTAL}"
echo " Python command : python"
echo "=========================================="

FAILED=()

for PARAM_ID in $(seq 0 $((TOTAL - 1))); do
    echo ""
    echo "------------------------------------------"
    echo " Running experiment ${PARAM_ID} / $((TOTAL - 1))"
    echo "------------------------------------------"

    if python training.py --paramId "${PARAM_ID}"; then
        echo "[OK] Experiment ${PARAM_ID} finished."
    else
        echo "[FAIL] Experiment ${PARAM_ID} returned a non-zero exit code."
        FAILED+=("${PARAM_ID}")
    fi
done

echo ""
echo "=========================================="
if [[ ${#FAILED[@]} -eq 0 ]]; then
    echo " All ${TOTAL} experiments completed successfully."
else
    echo " ${#FAILED[@]} experiment(s) failed: ${FAILED[*]}"
    exit 1
fi
echo "=========================================="
