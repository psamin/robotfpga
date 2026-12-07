#!/bin/sh
# One unit-level csynth (run_gu_hls.tcl): run_gu_hls.sh <top: lw|lio|xp|dq|st|plan> [tag] [src dir] [old: 0|1]
# Waits while another vitis_hls.exe of this machine runs only if WAIT=1; otherwise starts at once (the machine's
# memory budget is the caller's call). Log: fpga/hls/build/gu_<top>_<tag>.log; prints the process's resource row.
HERE="$(cd "$(dirname "$0")" && pwd)"
TOP=$1
TAG=${2:-new}
SRC=${3:-$HERE/..}
OLD=${4:-0}
B="$HERE/../build"
mkdir -p "$B"
if [ "${WAIT:-0}" = 1 ]; then
  while tasklist 2>/dev/null | grep -qi vitis_hls.exe; do sleep 30; done
fi
SRCW=$(cd "$SRC" && (pwd -W 2>/dev/null || pwd))
cd "$HERE"
GU_TOP=$TOP GU_TAG=$TAG GU_SRC="$SRCW" GU_OLD=$OLD PATH=/c/Windows/System32:/c/Windows \
  cmd //c "C:\Xilinx\Vitis_HLS\2022.2\bin\vitis_hls.bat -f run_gu_hls.tcl" > "$B/gu_${TOP}_${TAG}.log" 2>&1
rc=$?
R="$B/gu_${TOP}_${TAG}/sol1/syn/report/csynth.rpt"
echo "rc=$rc gu_${TOP}_${TAG}"
[ -f "$R" ] && grep -m 3 -E "^\s*\|\+ gu_top|^\s*\|\s+\+ (load_|xpose|dequant|store)" "$R"
exit $rc
