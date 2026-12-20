#!/bin/bash
# Unpack the exact upstream code of ANT-ACE, Fhelipe and Orbit into compilers/<name>/src.
#
#   bash compilers/unpack_sources.sh [ant_ace fhelipe orbit]
#
# The code ships as compilers/<name>/src-archive/*.tar.xz.partNN (split so each piece
# stays below upload limits; commits in compilers/COMPILERS_MANIFEST.txt). A src folder
# that already holds code is left alone. The setup scripts call this themselves.
# On Windows (PowerShell), the same for one compiler, e.g. Orbit:
#   cd compilers\orbit; cmd /c "copy /b src-archive\Orbit.tar.xz.part* src.tar.xz"
#   tar -xf src.tar.xz --strip-components=1 -C src; del src.tar.xz
set -euo pipefail
cd "$(dirname "$0")"
declare -A NAME=([ant_ace]=ace-compiler [fhelipe]=fhelipe [orbit]=Orbit)
for c in "${@:-ant_ace fhelipe orbit}"; do
    for c in $c; do
        n=${NAME[$c]:?unknown compiler $c}
        src=$c/src
        mkdir -p "$src"
        if [[ -n $(ls -A "$src" 2>/dev/null) ]]; then
            echo "$c: code already in $src"
            continue
        fi
        compgen -G "$c/src-archive/$n.tar.xz.part*" >/dev/null \
            || { echo "$c: no archive in $c/src-archive" >&2; exit 1; }
        tmp=$(mktemp "${TMPDIR:-/tmp}/$n.XXXXXX.tar.xz")
        cat "$c/src-archive/$n.tar.xz.part"* > "$tmp"
        (cd "$c/src-archive" && sed "s|  $n.tar.xz$|  $tmp|" SHA256SUMS | sha256sum -c --quiet -) \
            || { rm -f "$tmp"; echo "$c: checksum mismatch" >&2; exit 1; }
        tar -xJf "$tmp" --strip-components=1 -C "$src"
        rm -f "$tmp"
        echo "$c: unpacked into $src ($(find "$src" -type f | wc -l) files)"
    done
done
