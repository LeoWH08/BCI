#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
export PYTHONPATH="$PWD/src${PYTHONPATH:+:$PYTHONPATH}"
# Do not run concurrently with the existing pipeline: a single raw file is owned
# by exactly one downloader. Re-run only after a stopped/failed pipeline.
if [[ ! -f outputs/openbmi/initial_protocol.json ]]; then
  .venv310/bin/python scripts/openbmi_experiment.py freeze
fi
.venv310/bin/python scripts/openbmi_data.py >> outputs/openbmi/download_extract.log 2>&1
if [[ ! -f outputs/openbmi/frozen_protocol.json ]]; then
  .venv310/bin/python scripts/openbmi_experiment.py develop > outputs/openbmi/development.log 2>&1
fi
if [[ ! -f outputs/openbmi/confirmation_trials.json ]]; then
  .venv310/bin/python scripts/openbmi_experiment.py confirm > outputs/openbmi/confirmation.log 2>&1
fi
.venv310/bin/python scripts/openbmi_report.py > outputs/openbmi/report.log 2>&1
