#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."
export OPENBLAS_NUM_THREADS=4 OMP_NUM_THREADS=4 OMP_WAIT_POLICY=PASSIVE TOKENIZERS_PARALLELISM=false
run=results/logtag-20261108
.venv/bin/python -m clstreamer.logtag_profile --audit
for method in rules tfidf_word tfidf_char word_extra_trees minilm decoder_full decoder_selected minilm_descriptions; do
  .venv/bin/python -m clstreamer.logtag_profile --method "$method" >> "$run/profile.log" 2>&1
done
for method in minilm decoder_selected; do
  .venv-rocm/bin/python -m clstreamer.logtag_profile --method "$method" --device cuda >> "$run/profile.log" 2>&1
done
# Reference uncached replay on GPU saves expensive redundant CPU inference.
# CPU streams below are actual measured executions, with fresh caches every trial.
for method in rules tfidf_char minilm decoder_selected; do
  if [[ "$method" == minilm || "$method" == decoder_selected ]]; then
    .venv-rocm/bin/python -m clstreamer.logtag_profile --method "$method" --device cuda --cache none >> "$run/profile.log" 2>&1
    .venv/bin/python -m clstreamer.logtag_profile --method "$method" --cache none >> "$run/profile.log" 2>&1
  else
    .venv/bin/python -m clstreamer.logtag_profile --method "$method" --cache none >> "$run/profile.log" 2>&1
  fi
  for mode in exact numeric; do
    .venv/bin/python -m clstreamer.logtag_profile --method "$method" --cache "$mode" >> "$run/profile.log" 2>&1
  done
done
