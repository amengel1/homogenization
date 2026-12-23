#!/usr/bin/env bash
# Run from the project root. Arguments are an unpacked Step 1 folder and fresh output.
set -eu
step1=${1:?Supply original HCP-Step1 directory}
out=${2:?Supply new output directory}
mkdir "$out"
p=models/polycrystal
flags=(-O2 -DNDEBUG -std=c++17 -isystem "${EIGEN:-/usr/include/eigen3}")
cat "$step1/hcp.cpp" verification/benchmark.cpp > "$out/before.cpp"
c++ "${flags[@]}" -DSTEP1 "$out/before.cpp" -o "$out/before"
c++ "${flags[@]}" -I"$p/include" verification/benchmark.cpp "$p/src/hcp.cpp" "$p/src/card.cpp" -o "$out/after"
"$out/before" > "$out/original.csv"
echo N,z,mode,prepared_bytes > "$out/storage.csv"
"$out/after" > "$out/integrated.csv" 2>> "$out/storage.csv"
c++ "${flags[@]}" -shared -fPIC "$step1/hcp.cpp" -o "$out/hcp.so"
cp "$step1/point.py" "$out/"
PYTHONPATH="$out" python3 -B verification/time_abi.py > "$out/original-python.csv"
c++ "${flags[@]}" -shared -fPIC -I"$p/include" "$p"/src/{hcp,card,umat}.cpp -o "$out/integrated.so"
HCP_LIBRARY="$out/integrated.so" PYTHONPATH="$p/examples" python3 -B verification/time_abi.py > "$out/integrated-python.csv"
