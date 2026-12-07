#!/bin/sh
# Streaming clocks of every -12392 row-unit / SOFTMAX shape in the C model (hpr_cycles.cpp), then the per-chunk
# time (hp_plan.py). sh run_cycles.sh  ->  results/cycles.csv, results/hp_plan.json, results/hp_plan.txt
export PATH="/c/Xilinx/Vitis_HLS/2022.2/tps/win64/msys64/mingw64/bin:/c/Xilinx/Vitis_HLS/2022.2/tps/win64/msys64/usr/bin:/c/Windows/System32:/c/Windows"
here=$(cd "$(dirname "$0")" && pwd)
mkdir -p "$here/build" "$here/results"
g++ -O2 -std=c++14 -ffp-contract=off -static -Wno-unused-function -DHPR_COUNT -I/c/Xilinx/Vitis_HLS/2022.2/include \
  -o "$here/build/hpr_cycles.exe" "$here/hpr_cycles.cpp" || exit 2
"$here/build/hpr_cycles.exe" "$here/build/chunk.bin" > "$here/results/cycles.csv" 2> "$here/build/cycles.err" || exit 3
grep -v 'WARNING' "$here/build/cycles.err"
