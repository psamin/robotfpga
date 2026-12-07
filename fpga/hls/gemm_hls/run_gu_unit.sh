#!/bin/sh
# run_gu_unit.sh <tag> [extra -D flags]: one csynth of run_gu_unit.tcl at GU_PERIOD (default 4.0 ns).
# Log fpga/hls/build/gu_unit_<tag>.log; prints the gemm_unit row of the report.
HERE="$(cd "$(dirname "$0")" && pwd)"
B="$HERE/../build"
mkdir -p "$B"
cd "$HERE"
GU_TAG=$1 GU_DEFS="$2" GU_PERIOD=${GU_PERIOD:-4.0} PATH=/c/Windows/System32:/c/Windows \
  cmd //c "C:\Xilinx\Vitis_HLS\2022.2\bin\vitis_hls.bat -f run_gu_unit.tcl" > "$B/gu_unit_$1.log" 2>&1
rc=$?
echo "rc=$rc gu_unit_$1"
R="$B/gu_unit_$1/sol1/syn/report/csynth.rpt"
[ -f "$R" ] && grep -m 2 -E "^\s*\|\s*\+ (float_top|gemm_unit)" "$R"
exit $rc
