#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
export PYTHONPATH="$PWD/src${PYTHONPATH:+:$PYTHONPATH}"
mkdir -p outputs/openbmi_full
if [[ ! -f outputs/openbmi_full/initial_protocol.json ]]; then
  .venv310/bin/python scripts/openbmi_full_experiment.py freeze
fi
.venv310/bin/python scripts/openbmi_full_data.py >> outputs/openbmi_full/download_extract.log 2>&1
if [[ ! -f outputs/openbmi_full/frozen_protocol.json ]]; then
  .venv310/bin/python scripts/openbmi_full_experiment.py develop > outputs/openbmi_full/development.log 2>&1
fi
if [[ ! -f outputs/openbmi_full/confirmation_trials.json ]]; then
  .venv310/bin/python scripts/openbmi_full_experiment.py confirm > outputs/openbmi_full/confirmation.log 2>&1
fi
.venv310/bin/python scripts/openbmi_full_report.py > outputs/openbmi_full/report.log 2>&1
