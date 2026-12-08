#!/usr/bin/env bash

set -euo pipefail

#read requriement file and install with installer by default with <whatever> when asked to.

# should get directory for that repo like parseReqruire <repo>
SCRIPT_INSTALL_PATH="${1:-}"

parseSetupScript(){
  IFS=$'\n' read -r -d '' -a dependencies < "$PWD/require.txt" || true
  regex="^(\([a-zA-Z_-]+\)|installer)?(\<[a-zA-Z_-]+\>)?(==)?([0-9_-]+\.[0-9_-])?"


  for dep in "${dependencies[@]}"; do
    if [[ "$dep" =~ $regex ]]; then
        specifier="${BASH_REMATCH[1]}"
        specifier="${specifier#(}"
        specifier="${specifier%)}"

        package="${BASH_REMATCH[2]}"
        package="${package#<}"
        package="${package%>}"
        operator="${BASH_REMATCH[3]}"

        version="${BASH_REMATCH[4]}"
        ##can pipe it and install using the tryInstallDependencies :D 
        echo "$specifier $package $version"
      fi
  done
}
