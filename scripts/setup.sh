#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."
uv venv --python 3.12 .venv
uv pip install --python .venv/bin/python torch==2.6.0 --index-url https://download.pytorch.org/whl/cpu
uv pip install --python .venv/bin/python -r requirements.lock
.venv/bin/python scripts/download-data.py
hf download HuggingFaceTB/SmolLM2-135M config.json tokenizer.json tokenizer_config.json model.safetensors \
    --revision 93efa2f097d58c2a74874c7e644dbc9b0cee75a2 --local-dir models/smollm2-135m
hf download sentence-transformers/all-MiniLM-L6-v2 config.json tokenizer.json tokenizer_config.json vocab.txt special_tokens_map.json model.safetensors \
    --revision 1110a243fdf4706b3f48f1d95db1a4f5529b4d41 --local-dir models/minilm-l6
.venv/bin/python scripts/verify-inputs.py
