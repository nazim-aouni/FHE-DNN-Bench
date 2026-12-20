#!/bin/bash
# Alternative to the archives in compilers/<name>/src-archive: clone the same commits
# into compilers/<name>/src (login node, needs github.com).
# Usage: bash "Slurm scripts/fetch_compilers.sh" [ant_ace fhelipe orbit]
set -euo pipefail
cd "$(dirname "$0")/../compilers"
clone() { [[ -e $2/.git ]] || { rm -rf "$2"; git clone -q "$1" "$2"; }; git -C "$2" checkout -q "$3"; }
for c in "${@:-ant_ace fhelipe orbit}"; do
  for c in $c; do
    case $c in
      orbit)
        clone https://github.com/cmu-cryptosystems/Orbit.git orbit/src ec4c2a3ef98ef2f6811772c3834f3f27e1b2c6ad
        clone https://github.com/tuneinsight/lattigo.git orbit/src/backend/lattigo 5dbffbdea05394de2ca3a432ed5318aa832e3f40
        clone https://github.com/corelab-src/dacapo.git orbit/src/frontend/dacapo 4616402710f39df3e5f5bd7930a6c036025aaac3
        [[ -d orbit/src/.deps/SEAL ]] || git clone -q --depth 1 --branch 4.0.0 https://github.com/microsoft/SEAL.git orbit/src/.deps/SEAL ;;
      ant_ace)
        clone https://github.com/ant-research/ace-compiler.git ant_ace/src 929e9b621f11bebbaa9ec1e215f4a52e3d07109b ;;
      fhelipe)
        clone https://github.com/fhelipe-compiler/fhelipe.git fhelipe/src 891b3086bf6a144deebac79290801253b9cc510c
        git -C fhelipe/src submodule update --init --recursive -q ;;
      *) echo "unknown compiler $c" >&2; exit 1 ;;
    esac
    echo "done: compilers/$c/src"
  done
done
