@echo off
set PATH=C:\Xilinx\Vitis_HLS\2022.2\bin;C:\Windows\System32;C:\Windows
cd /d %~dp0
set AMX_BASELINE=
set AMX_PERIOD=4.67
set AMX_QL=
set AMX_RECIP=
set AMX_QDSP=1
call vitis_hls.bat -f run_hls.tcl > build_fused_p467_qdsp.log 2>&1
echo done > run_qdsp.done
