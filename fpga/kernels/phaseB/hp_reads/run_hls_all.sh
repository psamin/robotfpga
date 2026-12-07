#!/bin/sh
# The hp_reads csynth runs, one at a time, each started only when no other vitis_hls.exe runs on this machine
# (other agents share the tool). Logs in build/hls_<tag>.log.
#   sh run_hls_all.sh [tag...]      tags: fused467 base467 fused400 dsp467 (default: all four, in that order)
here=$(cd "$(dirname "$0")" && pwd)
tags=${*:-"fused467 base467 fused400 dsp467"}

for t in $tags; do
  while tasklist 2>/dev/null | grep -qi 'vitis_hls.exe'; do sleep 20; done
  case $t in
    fused467) envs="HPR_PERIOD=4.67" ;;
    base467) envs="HPR_PERIOD=4.67 HPR_BASELINE=1" ;;
    fused400) envs="HPR_PERIOD=4.0" ;;
    base400) envs="HPR_PERIOD=4.0 HPR_BASELINE=1" ;;
    dsp467) envs="HPR_PERIOD=4.67 HPR_G1DSP=1" ;;
    fused467v2) envs="HPR_PERIOD=4.67 HPR_TAG=v2" ;;
    fused467v3) envs="HPR_PERIOD=4.67 HPR_TAG=v3" ;;
    fused400v3) envs="HPR_PERIOD=4.0 HPR_TAG=v3" ;;
    fused400v2) envs="HPR_PERIOD=4.0 HPR_TAG=v2" ;;
    *) echo "unknown tag $t"; continue ;;
  esac
  echo "$(date) start $t ($envs)"
  # PATH without the Git directories (their tools break Vitis HLS); cmd runs the .bat
  (cd "$here" && env PATH="/c/Windows/System32:/c/Windows:/c/Windows/System32/Wbem" $envs \
     cmd //c "C:\\Xilinx\\Vitis_HLS\\2022.2\\bin\\vitis_hls.bat -f run_hpr_hls.tcl" > "build/hls_$t.log" 2>&1)
  echo "$(date) done $t: exit $?"
  grep -E 'Estimated|ERROR' "$here/build/hls_$t.log" | head -5
done
