#!/bin/sh
# The final (v3) csynth runs, strictly one after the other. Each starts when at least 3 GB are free (other agents
# run up to 3 HLS runs at once on this machine, back to back: waiting for an idle tool never ends).
#   sh run_hls_v3.sh   -> build/hls_fused467v3.log, build/hls_fused400v3.log, projects build/hpr_fused_p{467,40}_v3
here=$(cd "$(dirname "$0")" && pwd)
freegb10() { powershell.exe -NoProfile -Command "[math]::Floor((Get-CimInstance Win32_OperatingSystem).FreePhysicalMemory/1MB*10)" | tr -d '\r'; }
nhls() { tasklist 2>/dev/null | grep -ci 'vitis_hls.exe'; }
for spec in "fused467v3 4.67" "fused400v3 4.0"; do
  set -- $spec
  until [ "$(freegb10)" -ge 30 ]; do sleep 20; done
  echo "$(date) start $1 (period $2, $(nhls) other HLS runs, $(freegb10)/10 GB free)"
  (cd "$here" && env PATH="/c/Windows/System32:/c/Windows:/c/Windows/System32/Wbem" HPR_PERIOD=$2 HPR_TAG=v3 \
     cmd //c "C:\\Xilinx\\Vitis_HLS\\2022.2\\bin\\vitis_hls.bat -f run_hpr_hls.tcl" > "build/hls_$1.log" 2>&1)
  echo "$(date) done $1: $(grep -c 'Estimated Fmax' build/hls_$1.log) Fmax lines"
done
