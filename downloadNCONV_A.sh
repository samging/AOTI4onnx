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

# The Rust library (libaoti_ffi) and the Kotlin demo jar with it inside. initModOptim uses neither, so they are built
# only where their tools are: LIBTORCH (the libtorch root, containing lib/ and include/), cargo and kotlinc.
missing=()
[[ -n "${LIBTORCH:-}" ]] || missing+=("LIBTORCH")
for tool in cargo rustc kotlinc jar; do command -v "$tool" >/dev/null || missing+=("$tool"); done
if [[ ${#missing[@]} -gt 0 ]]; then
    echo "note: the Rust library and the Kotlin demo jar are not built, without ${missing[*]}; initModOptim doesn't need them"
    exit 0
fi

case "$(uname -s)" in
    Darwin) os=macos; lib=libaoti_ffi.dylib ;;
    Linux)  os=linux; lib=libaoti_ffi.so ;;
    *) echo "unsupported OS: $(uname -s)" >&2; exit 1 ;;
esac
# What Rust builds for, which uname doesn't say in a shell under Rosetta
arch="$(rustc -vV | sed -n 's/^host: \([^-]*\)-.*/\1/p')"
case "$arch" in
    aarch64|x86_64) ;;
    *) echo "unsupported architecture: $arch" >&2; exit 1 ;;
esac
platform="$os-$arch"

(cd "$here/onnx_aoti/rust" && cargo build --release)
resources="$here/onnx_aoti/kotlin/src/main/resources/native/$platform"
mkdir -p "$resources"
cp "$here/onnx_aoti/rust/target/release/$lib" "$resources/$lib"

cd "$here/onnx_aoti/kotlin"
kotlinc src/main/kotlin/*.kt -include-runtime -d aoti-demo.jar
jar uf aoti-demo.jar -C src/main/resources native
echo "built $PWD/aoti-demo.jar with native/$platform/$lib"
