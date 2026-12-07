#!/bin/sh
# The contract's own checks (fpga/kernels/run_contract_tests.sh) on the patched contract (integration/kernels):
# contract.py selftest + vectors (64 records: the 45 of contract 1.0 + 19 QK_SOFTMAX cases), tb_contract
# (contract.h against contract.py for validate and validate_hw, quantizer, epilogue), and the -12392 list
# unfused (2,701 records) and fused (2,514, --fuse-qk) at bases 0x8_0000_0000 and 0x4000_0000, validated in
# Python and C++. Runs in build/contract (a copy: nothing in fpga/kernels is touched).
#   sh fpga/kernels/phaseB/qk_softmax/run_contract_tests.sh
set -e
HERE="$(cd "$(dirname "$0")" && pwd)"
REPO="$(cd "$HERE/../../../.." && pwd)"
B="$HERE/build/contract"
PY="$REPO/.venv/Scripts/python.exe"
[ -x "$PY" ] || PY=/c/kp/lerobot-venv/Scripts/python.exe
rm -rf "$B"
mkdir -p "$B/kernels" "$B/hls"
cp "$HERE/integration/kernels/contract.h" "$HERE/integration/kernels/contract.py" "$HERE/integration/kernels/contract_plan.py" "$B/kernels/"
cp "$REPO/fpga/kernels/tb_contract.cpp" "$B/kernels/"
cp -r "$REPO/fpga/kernels/quantize" "$B/kernels/"
cp "$REPO/fpga/hls/pack_float.py" "$B/hls/"
cd "$B/kernels"
"$PY" contract.py --selftest --vectors "$B/vec" | tail -2
"$PY" contract_plan.py --mhz 250 --out "$B/chunk_hi.bin" | head -2
"$PY" contract_plan.py --mhz 250 --fuse-qk --out "$B/chunk_fused.bin" | head -2
"$PY" contract_plan.py --mhz 250 --fuse-qk --base 0x40000000 --out "$B/chunk_fused_lo.bin" > /dev/null
export PATH="/c/Xilinx/Vitis_HLS/2022.2/tps/win64/msys64/mingw64/bin:/c/Xilinx/Vitis_HLS/2022.2/tps/win64/msys64/usr/bin:/c/Windows/System32:/c/Windows"
export TMP="$B" TEMP="$B"
g++ -std=c++14 -O2 -ffp-contract=off -w -I/c/Xilinx/Vitis_HLS/2022.2/include -I"$B/kernels" -o "$B/tb_contract.exe" tb_contract.cpp
"$B/tb_contract.exe" "$B/vec" "$B/chunk_hi.bin" "$B/chunk_fused.bin" "$B/chunk_fused_lo.bin"
