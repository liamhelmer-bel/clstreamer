#!/usr/bin/env bash
set -euo pipefail
# A fresh interpreter per method/device; do not overlap profiles.
.venv/bin/python -m clstreamer.compaction_profile manifest > results/compaction-20261109/profile_commands.txt
while read -r method device; do
  python_env=.venv
  if [[ "$device" == cuda ]]; then python_env=.venv-rocm; fi
  OPENBLAS_NUM_THREADS=4 OMP_NUM_THREADS=4 "$python_env/bin/python" -m clstreamer.compaction_profile "$method" --device "$device" > "results/compaction-20261109/profile_${method}_${device}.log" 2>&1
done < results/compaction-20261109/profile_commands.txt
