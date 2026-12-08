#!/usr/bin/env bash
set -euo pipefail

BASE_PATH="$(cd $(dirname $"{BASH_SOURCE[0]}") && pwd)"
BINARY_PATH="${XDG_DATA_HOME:-$HOME/.local/share}"
source "$BASE_PATH/setupModules.sh"
platform="$os-$arch"
