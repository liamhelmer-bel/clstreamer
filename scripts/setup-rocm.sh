#!/usr/bin/env bash
# AMD's ROCm wheels for the gfx1151 chipset described in /home/models.
set -euo pipefail
cd "$(dirname "$0")/.."
uv venv --python 3.12 .venv-rocm
uv pip install --python .venv-rocm/bin/python torch==2.10.0 \
    --find-links https://repo.radeon.com/rocm/manylinux/rocm-rel-7.2.4/
uv pip install --python .venv-rocm/bin/python -r requirements-rocm.lock \
    --find-links https://repo.radeon.com/rocm/manylinux/rocm-rel-7.2.4/
.venv-rocm/bin/python - <<'PY'
import torch
assert torch.cuda.is_available(), 'ROCm is unavailable; check /dev/kfd and render-node access.'
print(torch.__version__, torch.version.hip, torch.cuda.get_device_name(0))
PY
