#!/bin/sh
# End-to-end integration check of hp_reads (e2e_hpr.py): a scratch copy of the fpga/hls + fpga/kernels sources with
# patches/hp_reads.patch applied, its seq_shim.dll built with the Makefile's flags (+ the patch's QZ_SC_ENGINES = 4),
# then the integrator's e2e_seq.py lockstep run with FLD_HPR set on the list.
#   [CKPT=dir] sh e2e_hpr.sh [--frames 0,3563,7489]   -> results/e2e_hpr.json, results/e2e_hpr.log
#   Offline, transformers needs the checkpoint's config.json vlm_model_name to be the local VLM snapshot path:
#   CKPT = a copy of the -12392 checkpoint with that one field changed (as the integrator's e2e runs used).
here=$(cd "$(dirname "$0")" && pwd)
root=$(cd "$here/../../../.." && pwd)
S="$here/build/scratch"
rm -rf "$S"
mkdir -p "$S"
(cd "$root" && git ls-files -co --exclude-standard fpga/hls fpga/kernels | grep -v '/build/\|\.Xil\|hs_err\|__pycache__\|/results/\|/vectors/\|retired' |
  grep -E '\.(h|hpp|cpp|py|tcl|sh|md)$' | while read f; do mkdir -p "$S/$(dirname "$f")"; cp "$f" "$S/$f"; done)
(cd "$S" && patch -p1 < "$here/patches/hp_reads.patch") || exit 2
(
  export PATH="/c/Xilinx/Vitis_HLS/2022.2/tps/win64/msys64/mingw64/bin:/c/Xilinx/Vitis_HLS/2022.2/tps/win64/msys64/usr/bin:/c/Windows/System32:/c/Windows"
  cd "$S/fpga/hls" && mkdir -p build &&
  g++ -std=c++14 -O2 -DFSTREAM_ARITH=16 -ffp-contract=off -Wno-unused-function -DGS_NSB=10 -DQZ_SC_ENGINES=4 \
    -Wno-unknown-pragmas -Wno-unused-label -shared -static -I/c/Xilinx/Vitis_HLS/2022.2/include -I../kernels \
    -I../kernels/quantize -o build/seq_shim.dll seq_shim.cpp
) || exit 3
mkdir -p "$here/results"
HF_HUB_OFFLINE=1 /c/kp/lerobot-venv/Scripts/python.exe "$here/e2e_hpr.py" "$S" \
  "${CKPT:-$root/build/ckpt/smolvla-12392/smolvla-so101_medicine_bottle_pickplace-12392-native}" \
  "$root/build/ckpt/smolvla-12392/batches-12392" --dll "$S/fpga/hls/build/seq_shim.dll" \
  --out "$here/results/e2e_hpr.json" "$@"
