#!/bin/sh
# Deadlock model of the GEMM unit (CONTRACT.md 7, C4): tb_gemm.cpp on a threaded copy of gemm_contract.h, every
# DATAFLOW process of gemm_item a thread, every FIFO bounded at its STREAM pragma depth (patch.py), so an order
# that the sequential C model runs but the hardware cannot (a consumer reading in another order than its producer
# writes, past a FIFO's depth) stops with "DEADLOCK" and the state of every process and FIFO. Each command's DDR
# image must still equal ctr::ref bit for bit.
#   sh fpga/hls/tsim/run_tsim.sh [random cases per seed, default 20]      (outputs under fpga/hls/build/tsim)
# Runs: NBX = 2 seeds 11 12 13 21 22 (three DDR bases), NBX = 1 seeds 31 32, tb_emit_act (P_ACT; NBX 2 and 1), and
# every GEMM shape of the -12392 chunk list (contract_plan.py: M K N B bias epilogue) once at NBX = 2.
set -e
HERE=$(cd "$(dirname "$0")" && pwd)
FPGA=$(cd "$HERE/../.." && pwd)
ROOT=$(cd "$FPGA/.." && pwd)
B="$FPGA/hls/build/tsim"
CASES=${1:-20}
PY="$ROOT/.venv/Scripts/python.exe"
[ -x "$PY" ] || PY=/c/kp/lerobot-venv/Scripts/python.exe
[ -x "$PY" ] || PY=python3
rm -rf "$B/tree"
mkdir -p "$B/tmp"
# g++'s temporary files: started from the MinGW sh of the Vitis install, TMP / TEMP can come out as C:\WINDOWS
TMP=$(cd "$B/tmp" && (pwd -W 2>/dev/null || pwd))
TEMP=$TMP
export TMP TEMP
"$PY" "$HERE/patch.py" "$FPGA" "$B/tree"
export PATH="/c/Xilinx/Vitis_HLS/2022.2/tps/win64/msys64/mingw64/bin:/c/Xilinx/Vitis_HLS/2022.2/tps/win64/msys64/usr/bin:/c/Windows/System32:/c/Windows"
CXX="g++ -std=c++14 -O2 -DFSTREAM_ARITH=16 -ffp-contract=off -static -pthread -Wno-unknown-pragmas -I/c/Xilinx/Vitis_HLS/2022.2/include"
cd "$B"
$CXX -o tb_gemm_t.exe tree/hls/tb_gemm.cpp "$HERE/tsim_rt.cpp"
$CXX -DFSTREAM_NBX=1 -o tb_gemm_t_nbx1.exe tree/hls/tb_gemm.cpp "$HERE/tsim_rt.cpp"
EA="$FPGA/kernels/phaseB/emit_act/tb_emit_act.cpp"
$CXX -DGS_NSB=10 -Itree/hls -o tb_emit_act_t.exe "$EA" "$HERE/tsim_rt.cpp"
$CXX -DGS_NSB=10 -DFSTREAM_NBX=1 -Itree/hls -o tb_emit_act_t_nbx1.exe "$EA" "$HERE/tsim_rt.cpp"
run() {  # name, command...
  n=$1
  shift
  if "$@" > "$n.log" 2>&1; then
    grep -E "^(PASS|FAIL)" "$n.log" | tail -1
  else
    echo "FAIL ($n):"
    tail -20 "$n.log"
    exit 1
  fi
}
run seed11 ./tb_gemm_t.exe "$CASES" 11 800000000
run seed12 ./tb_gemm_t.exe "$CASES" 12 40000000
run seed13 ./tb_gemm_t.exe "$CASES" 13 800000000
run seed21 ./tb_gemm_t.exe "$CASES" 21 FFC0000000
run seed22 ./tb_gemm_t.exe "$CASES" 22 800000000
run nbx1_31 ./tb_gemm_t_nbx1.exe "$CASES" 31 800000000
run nbx1_32 ./tb_gemm_t_nbx1.exe "$CASES" 32 40000000
# P_ACT (emit_act): the four -12392 act GEMMs at full size + random shapes, fused == unfused byte for byte
run emit_act_5 ./tb_emit_act_t.exe "$CASES" 5 --no-h
run emit_act_nbx1_6 ./tb_emit_act_t_nbx1.exe "$CASES" 6 FFC0000000 --no-h
# the -12392 list's GEMM shapes, "M K N B bias ep" (ep 0 none, 1 D rows, 2 D broadcast, 4 F_ACC), from
# contract_plan.build() (the act GEMMs fc1 / gu / t_in have these shapes with P_ACT). A plain list, not a
# here-document: the MinGW sh of the Vitis install cannot create here-document temp files.
i=0
for s in "32 720 50 1 1 4" "64 64 144 5 0 0" "64 64 156 5 0 0" "64 64 156 5 0 4" "64 256 256 12 0 0" \
  "128 64 156 5 0 0" "256 64 256 24 0 0" "320 320 45 1 0 0" "640 960 45 1 0 0" "736 32 50 1 1 0" \
  "736 720 50 1 0 2" "736 720 50 1 1 0" "736 960 50 1 0 1" "736 2048 50 1 0 1" "768 768 256 2 1 1" \
  "768 768 512 1 1 1" "768 3072 512 1 1 1" "960 32 1 1 1 0" "960 720 50 1 0 0" "960 960 45 1 0 1" \
  "960 2560 45 1 0 1" "960 4096 32 1 0 0" "960 4096 32 1 0 4" "1600 720 50 1 0 0" "1600 960 45 1 0 0" \
  "2304 768 512 1 1 0" "3072 768 512 1 1 0" "4096 720 50 1 0 0" "5120 960 45 1 0 0"; do
  set -- $s
  i=$((i + 1))
  TB_FORCE="$1,$2,$3,$4,$5,$6" run "shape_${1}x${2}x${3}x${4}_b${5}_e${6}" ./tb_gemm_t.exe 1 $((100 + i)) 800000000
done
echo "tsim: ALL PASS (no deadlock, every image bit-exact)"
# TSIM_FUSE=1: the FUSED variant (-DFSTREAM_FUSE=1: the region with the QK_SOFTMAX tail) as well: tb_gemm (GEMM mode
# of the FUSED unit), and tb_qks (QK_SOFTMAX == the GEMM + SOFTMAX pair, whole image) threaded
unset TB_FORCE  # (a prefix assignment before a shell function call persists in this sh)
if [ "${TSIM_FUSE:-0}" = 1 ]; then
  QKS="$FPGA/kernels/phaseB/qk_softmax/tb_qks.cpp"
  $CXX -DFSTREAM_FUSE=1 -o tb_gemm_tf.exe tree/hls/tb_gemm.cpp "$HERE/tsim_rt.cpp"
  $CXX -DFSTREAM_FUSE=1 -D__USE_MINGW_ANSI_STDIO=1 -Itree/hls -o tb_qks_t.exe "$QKS" "$HERE/tsim_rt.cpp"
  $CXX -DFSTREAM_FUSE=1 -DFSTREAM_NBX=1 -D__USE_MINGW_ANSI_STDIO=1 -Itree/hls -o tb_qks_t_nbx1.exe "$QKS" "$HERE/tsim_rt.cpp"
  run fuse_gemm11 ./tb_gemm_tf.exe "$CASES" 11 800000000
  run fuse_gemm21 ./tb_gemm_tf.exe "$CASES" 21 FFC0000000
  run fuse_qks1 ./tb_qks_t.exe "$CASES" 1 800000000
  run fuse_qks3 ./tb_qks_t.exe "$CASES" 3 ffc0000000
  run fuse_qks_nbx1_5 ./tb_qks_t_nbx1.exe "$CASES" 5 800000000
  echo "tsim FUSED: ALL PASS (no deadlock, every image bit-exact)"
fi
