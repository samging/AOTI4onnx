#!/usr/bin/env bash
set -euo pipefail



#### parseSetupScript() <param>

BASE_PATH="$(cd $(dirname $"{BASH_SOURCE[0]}") && pwd)"
BINARY_PATH="${XDG_DATA_HOME:-$HOME/.local/share}"
source "$BASE_PATH/setupModules.sh"

case "$(uname -s)" in
    Darwin) os=macos; lib=libaoti_ffi.dylib ;;
    Linux)  os=linux; lib=libaoti_ffi.so ;;
    MINGW64*) os=windows; lib=libaoti_ffi.dll ;;
    *) consoleLog -S "ERROR" "Unsupported OS (check issues on github)"; exit 1 ;;
esac

case "$(uname -m)" in
    arm64|aarch64) arch=aarch64 ;;
    x86_64|amd64)  arch=x86_64 ;;
    *) consoleLog -S "ERROR" "Unsupported architecture ${uname -m}"; exit 1 ;;
esac

dirExist() {
  local binPath=$2

  # formats the path, gets you binary name to be installed
  case "$os" in
    linux|macos) binary="${binPath##*/}" ;;
    windows)     binary="${binPath##*\\}" ;;
  esac

  if [[ -d binPath ]]; then handlePlatform binary
  else
    mkdir $binPath
  fi
}

checkForBinary() {
  local binaries=("$@")
  for bin in $"{binaries[@]}"; do

    if command -v bin >dev/null 2>&1; then
      continue
    else
      consoleLog -S "INFO" "No virtual environment Installs"

      case os in
        macos) dirExist /opt/homebrew/opt/$bin ;;
        linux) dirExist /usr/local/$bin ;;
        windows) dirExist C:\$bin ;;
        *) consoleLog -S "ERROR" "Can't infer platform UNEXPECTED"
      esac

      consoleLog -S "INFO" "Missing expected binary ${bin} (resolve automatically)"
    fi

  done
}

platform="$os-$arch"

handlePlatform() {
  local missing_binaries=("$@")
  echo "$platform"
  case "os" in
    linux) handleMissingBinary $"{missing_binaries[@]}";;
    macos)  handleMissingBinary $"{missing_binaries[@]}";;
    windows)  handleMissingBinary $"{missing_binaries[@]}";;
  esac
}

downloadLibTorch() {
  wget https://download.pytorch.org/libtorch/nightly/cpu/libtorch-cxx11-abi-shared-with-deps-latest.zip -O libtorch.zip
  unzip libtorch.zip -d "$BINARY_PATH"
  rm libtorch.zip

}

handleMissingBinaryLinux() {
  local missing_binaries=("$@")

  for bin in $"{missing_binaries[@]}"; do
    case bin in
      libtorch ) downloadLibTorch ; consoleLog -S "INFO" "Resolving missing $bin" ;;
      *) consoleLog -S "ERROR" "Couldn't resolve download for $bin"
    esac
  done
}

handleMissingBinaryMacOs() {
  local missing_binaries=("$@")
  for bin in $"{missing_binaries[@]}"; do
    case bin in
      libtorch ) downloadLibTorch ; consoleLog -S "INFO" "Resolving missing $bin" ;;
      *) brew install $bin ;;
    esac
  done
}

handleMissingBinaryWindows() {
  local missing_binaries=("$@")

  for bin in $"{missing_binaries[@]}"; do
    case bin in
      libtorch ) downloadLibTorch ; consoleLog -S "INFO" "Resolving missing $bin" ;;
      *) consoleLog -S "ERROR" "Couldn't resolve download for $bin"
    esac
  done
}

consoleLog -S "INFO" "Targeting platform ${platform}"

tryInstall() {
  (cd "BASE_PATH/rust" && cargo build --release)
  local rustBuildStatus=$?

  if [[ $rustBuildStatus -ne 0 ]]; then
    consoleLog -S "ERROR" "Couldn't install with cargo build --release"
  fi

  consoleLog -S "Rust build okay"
}

###This is kinda like the run() step
run() {
  codebase_resources="BASE_PATH/kotlin/src/main/resources/native/$platform"
  mkdir -p "$resources"
  cp "$here/rust/target/release/$lib" "$resources/$lib"

  cd "$here/kotlin"

  kotlinc src/main/kotlin/*.kt -include-runtime -d aoti-demo.jar
  jar uf aoti-demo.jar -C src/main/resources native

  echo "built $here/kotlin/aoti-demo.jar with native/$platform/$lib"
}