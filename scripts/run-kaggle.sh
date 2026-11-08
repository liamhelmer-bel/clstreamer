#!/usr/bin/env bash
# Reproduce the registered supplied-archive experiment using the pinned local models.
set -euo pipefail
cd "$(dirname "$0")/.."
export OPENBLAS_NUM_THREADS=4 OMP_NUM_THREADS=4 OMP_WAIT_POLICY=PASSIVE TOKENIZERS_PARALLELISM=false
run=results/kaggle-20261108
mkdir -p "$run"
.venv/bin/python -m clstreamer.kaggle_data > "$run/prepare.log" 2>&1
.venv/bin/python -m clstreamer.kaggle_benchmark baselines > "$run/baselines.log" 2>&1
.venv-rocm/bin/python -m clstreamer.kaggle_benchmark neural > "$run/neural.log" 2>&1
.venv/bin/python -m clstreamer.kaggle_benchmark lexical_refinements > "$run/lexical_refinements.log" 2>&1
.venv-rocm/bin/python -m clstreamer.kaggle_benchmark path > "$run/path.log" 2>&1
.venv-rocm/bin/python -m clstreamer.kaggle_benchmark low_budget > "$run/low_budget.log" 2>&1
bash scripts/profile-kaggle.sh
.venv/bin/python scripts/verify-kaggle.py
.venv/bin/python scripts/report-kaggle.py
.venv/bin/python -m ontology.validate
