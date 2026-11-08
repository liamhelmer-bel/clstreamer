#!/usr/bin/env bash
# Run after the initial benchmark completes; profiles are serialized for less contention.
set -euo pipefail
cd "$(dirname "$0")/.."
export TOKENIZERS_PARALLELISM=false OMP_WAIT_POLICY=PASSIVE KMP_BLOCKTIME=0
export OMP_NUM_THREADS=4 OPENBLAS_NUM_THREADS=4
.venv/bin/python -m compileall -q src scripts tests
.venv/bin/python scripts/verify-inputs.py
for dataset in bgl csic clinc; do
    for method in tfidf_word tfidf_char minilm_linear minilm_int8_refit decoder_pooling_refined decoder_int8_refit; do
        .venv/bin/python -m clstreamer.profile --dataset "$dataset" --method "$method" \
            --output "results/profiles/${dataset}_${method}_cpu4.json"
    done
    for method in minilm_linear decoder_pooling_refined; do
        .venv-rocm/bin/python -m clstreamer.profile --dataset "$dataset" --method "$method" --device cuda \
            --output "results/profiles/${dataset}_${method}_gpu_fp32.json"
        .venv-rocm/bin/python -m clstreamer.profile --dataset "$dataset" --method "$method" --device cuda --dtype bfloat16 \
            --output "results/profiles/${dataset}_${method}_gpu_bf16.json"
    done
    .venv-rocm/bin/python -m clstreamer.finetune --dataset "$dataset" \
        --output "results/finetune/${dataset}.json"
    .venv/bin/python -m clstreamer.profile --dataset "$dataset" --method minilm_supervised_finetune \
        --output "results/profiles/${dataset}_minilm_supervised_finetune_cpu4.json"
done
.venv/bin/python -m clstreamer.profile --dataset bgl --method decoder_full_last \
    --output results/profiles/bgl_decoder_full_last_cpu4.json
for threads in 1 8; do
    for method in minilm_linear decoder_pooling_refined; do
        .venv/bin/python -m clstreamer.profile --dataset clinc --method "$method" --threads "$threads" \
            --output "results/profiles/clinc_${method}_cpu${threads}.json"
    done
done
.venv-rocm/bin/python -m clstreamer.refine_http --output results/http_refinements.json
.venv-rocm/bin/python -m clstreamer.ood_baselines
.venv/bin/python -m clstreamer.calibrate
.venv/bin/python scripts/paired_stats.py
.venv/bin/python scripts/report.py
