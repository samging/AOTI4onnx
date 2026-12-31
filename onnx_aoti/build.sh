#!/usr/bin/env bash
# Builds libaoti_ffi (C++, on the LibTorch C++ API) and puts it where the Kotlin sources bundle it from; then, where kotlinc
# is, kotlin/aoti-demo.jar with the library inside.
#
# LIBTORCH is the libtorch to link (the folder with lib/, include/ and share/cmake); without it, the torch of ../.venv, which
# is the one that compiles the packages: a package runs on the libtorch version it was compiled with.
# Usage: [LIBTORCH=/path/to/torch] build.sh
set -euo pipefail

here="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
python="$here/../.venv/bin/python"
if [[ -z "${LIBTORCH:-}" ]]; then
    [[ -x "$python" ]] || { echo "build.sh: set LIBTORCH, or run downloadNCONV_A.sh first: there is no $python" >&2; exit 1; }
    LIBTORCH="$("$python" -E -s -c 'import os, torch; print(os.path.dirname(torch.__file__))')"
fi
[[ -f "$LIBTORCH/share/cmake/Torch/TorchConfig.cmake" ]] || { echo "build.sh: no libtorch at $LIBTORCH" >&2; exit 1; }

options=()
case "$(uname -s)" in
    Darwin)
        os=macos; lib=libaoti_ffi.dylib
        # What libtorch is built for: uname says x86_64 in a shell under Rosetta
        machine="$(lipo -archs "$LIBTORCH/lib/libtorch_cpu.dylib")"
        options+=("-DCMAKE_OSX_ARCHITECTURES=$machine") ;;
    Linux) os=linux; lib=libaoti_ffi.so; machine="$(uname -m)" ;;
    *) echo "build.sh: unsupported OS: $(uname -s)" >&2; exit 1 ;;
esac
case "$machine" in
    arm64|aarch64) arch=aarch64 ;;
    x86_64|amd64) arch=x86_64 ;;
    *) echo "build.sh: unsupported architecture: $machine" >&2; exit 1 ;;
esac

cmake -S "$here/cpp" -B "$here/cpp/build" -DCMAKE_BUILD_TYPE=Release -DCMAKE_PREFIX_PATH="$LIBTORCH" ${options[@]+"${options[@]}"}
cmake --build "$here/cpp/build" --parallel

resources="$here/kotlin/src/main/resources/native/$os-$arch"
mkdir -p "$resources"
cp "$here/cpp/build/$lib" "$resources/$lib"
echo "built $resources/$lib"

for tool in kotlinc jar; do
    command -v "$tool" >/dev/null || { echo "note: no $tool, so the Kotlin demo jar is not built"; exit 0; }
done
cd "$here/kotlin"
kotlinc src/main/kotlin/*.kt -include-runtime -d aoti-demo.jar
jar uf aoti-demo.jar -C src/main/resources native
echo "built $PWD/aoti-demo.jar with native/$os-$arch/$lib"
