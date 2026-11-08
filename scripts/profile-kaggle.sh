#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."
export OPENBLAS_NUM_THREADS=4 OMP_NUM_THREADS=4 OMP_WAIT_POLICY=PASSIVE TOKENIZERS_PARALLELISM=false
for method in path_lookup query_lookup tfidf_word tfidf_char onehot_linear decision_tree extra_trees hist_gradient_boosting minilm decoder_full_last decoder_initial decoder_refined minilm_path decoder_initial_path decoder_refined_path tfidf_char_path; do
    .venv/bin/python -m clstreamer.kaggle_profile --method "$method"
done
for method in minilm decoder_refined; do
    .venv/bin/python -m clstreamer.kaggle_profile --method "$method" --int8
    .venv-rocm/bin/python -m clstreamer.kaggle_profile --method "$method" --device cuda --bf16
done
