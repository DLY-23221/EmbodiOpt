#!/usr/bin/env bash
# Optional acceleration. Never compile while processing a live scan.
set -eu
cd -- "$(dirname -- "$0")/.."
mkdir -p build
build_accelerator() (
    src="$1"
    out="build/$(basename "$src" .cpp).so"
    if [[ -f "$out" && "$out" -nt "$src" ]]; then exit 0; fi
    tmp="$(mktemp "$out.XXXXXXXX")"
    trap 'rm -f -- "$tmp"' EXIT
    c++ -std=c++17 -O3 -fPIC -shared "$@" -o "$tmp"
    mv -f -- "$tmp" "$out"
)
build_accelerator core/linkage64.cpp
build_accelerator src/as2_agent/inspection/route_search.cpp
build_accelerator src/as2_agent/navigation/swept_cells.cpp -ffp-contract=off
