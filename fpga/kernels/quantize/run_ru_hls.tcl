# Vitis HLS 2022.2 synthesis (csynth only; tb_row_unit.cpp is the C model check) of the merged row unit, driven by
# ru_top.cpp (record fetch + decode + validate_hw + ru::row_mode on float_top's hp0 / io bundles). The unit's own
# cost is the row_mode instance in the report.
#   RU_PERIOD=4.0      clock period in ns (default 4.0 = 250 MHz, float_top's)
#   RU_TAG=x           project suffix;  RU_CFLAGS="-D..."  extra defines (e.g. -DRU_FMUL_IMPL=fulldsp)
#   RU_OLD=1           the replaced four mode functions (-DRU_TOP_OLD; run it in a tree of the replaced headers)
#   cd fpga/kernels/quantize && vitis_hls -f run_ru_hls.tcl   -> build/ru_p<period>[_old][_<tag>]/sol1
set here [file dirname [file normalize [info script]]]
set period [expr {[info exists ::env(RU_PERIOD)] ? $::env(RU_PERIOD) : 4.0}]
set ptag [string map {. ""} $period]
set proj "ru_p${ptag}"
# GS_NSB=10: float_top's table size (run_float_hls.tcl)
set cflags "-std=c++14 -DGS_NSB=10 -I$here -I$here/.. -I$here/../norm_residual"
if {[info exists ::env(RU_OLD)]} {
    append cflags " -DRU_TOP_OLD"
    append proj "_old"
}
if {[info exists ::env(RU_CFLAGS)]} { append cflags " $::env(RU_CFLAGS)" }
if {[info exists ::env(RU_TAG)]} { append proj "_$::env(RU_TAG)" }
file mkdir "$here/build"
cd "$here/build"
open_project -reset $proj
set_top ru_top
add_files "$here/ru_top.cpp" -cflags $cflags
open_solution -reset sol1 -flow_target vivado
set_part xck26-sfvc784-2LV-c
create_clock -period $period -name default
config_interface -m_axi_addr64
csynth_design
exit
