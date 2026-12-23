#!/usr/bin/env bash
# Run only after reviewing both models and the dependency environment.
set -eu
root=$(cd "$(dirname "$0")"/../.. && pwd)
out=${1:?Supply a new scratch directory}
mkdir "$out"
cd "$out"
p="$root/models/polycrystal"
t="$root/models/two_phase"
nautilus-prepare --trusted --entries umat --include "$p/include/hcp.hpp" \
    --include-dir "${EIGEN:-/usr/include/eigen3}" --cxx-flag=-O2 --cxx-flag=-DNDEBUG \
    --cxx-flag=-std=c++17 -o hcp.so "$p/src/hcp.cpp" "$p/src/card.cpp" "$p/src/umat.cpp"
nautilus-prepare --trusted --entries umat --include "$t/include/homogenization.hpp" \
    --cxx-flag=-O2 --cxx-flag=-std=c++17 -o two.so \
    "$t/src/umat.f" "$t/src/umat.cpp" "$t/src/homogenization.cpp"
c++ -O2 -std=c++17 -I"$t/include" "$root/verification/nautilus/reference.cpp" \
    "$t/src/homogenization.cpp" -o reference
sha256sum hcp.so two.so
