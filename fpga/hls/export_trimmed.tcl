# Export an already-synthesized HLS solution as an IP after trimming its static pseudo-ports (tools/trim_tbgen.py).
#   FSTREAM_EXPORT_PROJ=build/float_hls_... vitis_hls -f export_trimmed.tcl
set proj $::env(FSTREAM_EXPORT_PROJ)
cd [file dirname [file normalize $proj]]
open_project [file tail $proj]
open_solution sol1
set t [clock seconds]
export_design -format ip_catalog -rtl verilog
puts "EXPORT done in [expr {[clock seconds] - $t}] s"
exit
