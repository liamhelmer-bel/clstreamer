#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."
export OPENBLAS_NUM_THREADS=4 OMP_NUM_THREADS=4 OMP_WAIT_POLICY=PASSIVE TOKENIZERS_PARALLELISM=false
run=results/logtag-20261108
# This replays the saved protocol; changing its design requires a new run directory.
.venv/bin/python -m clstreamer.logtag_data
.venv/bin/python -m clstreamer.logtag_human
for suite in operational human; do
  .venv/bin/python -m clstreamer.logtag_benchmark baselines --suite "$suite"
  .venv-rocm/bin/python -m clstreamer.logtag_benchmark neural --suite "$suite" --device cuda
done
.venv-rocm/bin/python -m clstreamer.logtag_refine
bash scripts/profile-logtag.sh
.venv/bin/python scripts/verify-logtag.py
.venv/bin/python scripts/report-logtag.py
.venv/bin/python -m ontology.validate
