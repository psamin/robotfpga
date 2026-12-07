@echo off
set PATH=C:\Xilinx\Vitis_HLS\2022.2\bin;C:\Windows\System32;C:\Windows
cd /d %~dp0
set AMX_BASELINE=
set AMX_QL=
set AMX_RECIP=
set AMX_QDSP=
set AMX_PERIOD=4.67
call vitis_hls.bat -f run_hls.tcl > build_fused_p467.log 2>&1
set AMX_PERIOD=4.0
call vitis_hls.bat -f run_hls.tcl > build_fused_p40.log 2>&1
echo done > run_final.done
