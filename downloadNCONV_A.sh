#!/usr/bin/env bash
# Installs AOTI4onnx: its Python environment (.venv, uv, Python 3.12) with the packages of requirements.txt, and pytest for
# its tests. installer.txt names this script; it runs from any folder, and again over an environment already made.
set -euo pipefail

here="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
env="$here/.venv"
command -v uv >/dev/null || { echo "AOTI4onnx: uv is required: https://docs.astral.sh/uv/" >&2; exit 1; }

uv venv --allow-existing --python "${MODELRT_PYTHON_VERSION:-3.12}" "$env"
uv pip install --python "$env/bin/python" -r "$here/requirements.txt" pytest pytest-cov
"$env/bin/python" -E -s -c "import torch, onnx, onnx2pytorch; print(\"torch\", torch.__version__)"

# The C++ library (libaoti_ffi, on LibTorch) and the Kotlin demo jar with it inside. initModelOptimized uses neither, so they are
# built only when asked, with LIBTORCH (the libtorch root, containing lib/ and include/), where their tools are.
missing=()
[[ -n "${LIBTORCH:-}" ]] || missing+=("LIBTORCH")
for tool in cmake kotlinc jar; do command -v "$tool" >/dev/null || missing+=("$tool"); done
if [[ ${#missing[@]} -gt 0 ]]; then
    echo "note: the C++ library and the Kotlin demo jar are not built, without ${missing[*]}; initModelOptimized doesn't need them"
    exit 0
fi
"$here/onnx_aoti/build.sh"
