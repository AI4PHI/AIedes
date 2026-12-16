#!/usr/bin/env bash
# Reproduce the AIedes results. Run from any directory:
#
#   ./reproduce.sh check             # automatic tests (minutes)
#   ./reproduce.sh site-validation   # Counter at new sites: train, then make the tables
#   ./reproduce.sh site-tables       # same tables from the saved predictions, no training
#   ./reproduce.sh trap-validation   # same nested selection on the published trap folds
#   ./reproduce.sh trap-tables       # its tables, no training
#   ./reproduce.sh extra-checks      # extra comparisons from saved predictions, no training
#
# Options, as environment variables:
#   PYTHON   Python of the project environment (default: python)
#   WORKERS  parallel fits, one CPU each (default: all CPUs but one)
set -euo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")"

PYTHON="${PYTHON:-python}"
WORKERS="${WORKERS:-$(( $(nproc) > 1 ? $(nproc) - 1 : 1 ))}"
export PYTHONPATH="$PWD/src${PYTHONPATH:+:$PYTHONPATH}"
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 PYTHONUNBUFFERED=1

case "${1:-}" in
    check)
        "$PYTHON" -m unittest discover -s experiments/counter/tests -v
        ;;
    site-validation)
        "$PYTHON" -m experiments.counter.site_validation train --workers "$WORKERS"
        "$PYTHON" -m experiments.counter.site_validation report
        ;;
    site-tables)
        "$PYTHON" -m experiments.counter.site_validation report
        ;;
    trap-validation)
        "$PYTHON" -m experiments.counter.site_validation train --folds trap --workers "$WORKERS"
        "$PYTHON" -m experiments.counter.site_validation report --folds trap
        ;;
    trap-tables)
        "$PYTHON" -m experiments.counter.site_validation report --folds trap
        ;;
    extra-checks)
        "$PYTHON" -m experiments.counter.extra_checks
        "$PYTHON" experiments/classifier/unmasked_cells_metrics.py
        ;;
    *)
        sed -n '2,/^set /{/^#/s/^# \{0,1\}//p}' "$0"
        exit 2
        ;;
esac
