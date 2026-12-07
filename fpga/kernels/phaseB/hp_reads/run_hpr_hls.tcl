# Vitis HLS 2022.2 csynth (no csim: the tbs run with g++, run_tests.sh) of the hp_reads fusion for the KR260 (K26).
#   cd fpga/kernels/phaseB/hp_reads && vitis_hls -f run_hpr_hls.tcl      (PATH without the Git directories)
#   HPR_PERIOD=4.0 ...     clock period in ns (default 4.67, about 214 MHz: the run-time clock 300 x 5 / 7)
#   HPR_BASELINE=1 ...     the integrator's unfused qz::row_mode + smx::softmax_mode in the same top (the delta)
#   HPR_G1DSP=1 ...        lanes 4..7 on DSPs instead of fabric multipliers
#   HPR_TAG=x ...          project name suffix
# Project build/hpr_<fused|base>_p<period>[_dsp][_tag].
set here [file dirname [file normalize [info script]]]
set period 4.67
if {[info exists ::env(HPR_PERIOD)]} { set period $::env(HPR_PERIOD) }
set cflags "-std=c++14 -I$here/../.. -I$here/../../quantize"
set kind fused
if {[info exists ::env(HPR_BASELINE)] && $::env(HPR_BASELINE) eq "1"} {
    append cflags " -DHPR_BASELINE"
    set kind base
}
set proj "hpr_${kind}_p[string map {. {}} $period]"
if {[info exists ::env(HPR_G1DSP)] && $::env(HPR_G1DSP) eq "1"} {
    append cflags " -DHPR_G1_DSP=1"
    append proj "_dsp"
}
if {[info exists ::env(HPR_TAG)]} { append proj "_$::env(HPR_TAG)" }

file mkdir "$here/build"
cd "$here/build"
open_project -reset $proj
set_top hpr_top
add_files "$here/hpr_top.cpp" -cflags $cflags
open_solution -reset sol1 -flow_target vivado
set_part xck26-sfvc784-2LV-c
create_clock -period $period -name default
config_interface -m_axi_addr64
csynth_design
exit
