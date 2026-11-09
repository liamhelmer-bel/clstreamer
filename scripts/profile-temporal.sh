#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."
export OPENBLAS_NUM_THREADS=4 OMP_NUM_THREADS=4 TOKENIZERS_PARALLELISM=false
run=results/temporal-20261109
selected=$(.venv/bin/python -c 'import json; print(json.load(open("results/temporal-20261109/decoder_selection.json"))["selected"]["name"])')
for method in word_line char_line event_counts event_sequence counters markov gru minilm_history_d0_mean minilm_line_d0_mean decoder_history_d30_last "$selected" decoder_line refine_cheap_hybrid refine_decoder_counters; do
  .venv/bin/python -m clstreamer.temporal_profile "$method" --device cpu > "$run/${method}_cpu_profile.log" 2>&1
done
for method in minilm_history_d0_mean "$selected" refine_decoder_counters; do
  .venv-rocm/bin/python -m clstreamer.temporal_profile "$method" --device cuda > "$run/${method}_cuda_profile.log" 2>&1
done
.venv/bin/python -m clstreamer.temporal_profile state > "$run/state_profile.log" 2>&1
