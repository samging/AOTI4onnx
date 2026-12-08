#!/usr/bin/env bash
set -euo pipefail

BASE_PATH="$(cd $(dirname $"{BASH_SOURCE[0]}") && pwd)"
BINARY_PATH="${XDG_DATA_HOME:-$HOME/.local/share}"
SHELL_PATH=setupSHELL_PATH
source "$BASE_PATH/setupModules.sh"
platform="$os-$arch"


setupSHELL_PATH() {
  makeDirIfNot "${XDG_DATA_HOME:-$HOME/.local/share/amie/scripts}"
}