# Vivado 2022.2: rebuild the bitstream of an existing build_bd.tcl project with a newer HLS export of
# float_top, without regenerating the Zynq PS IP (its simulation-wrapper template is missing from this
# Vivado install, which makes build_bd.tcl's fresh project fail at IP generation).
#   cd fpga/hls && FSTREAM_TP=4 FSTREAM_SRC_TAG= FSTREAM_TAG=v4ip vivado -mode batch -source rebuild_ip.tcl
#   FSTREAM_SRC=_tp4 FSTREAM_TP=8 FSTREAM_TAG=v4ip ...                # TP=8 export into the TP=4 project
#   FSTREAM_STRATEGY=Performance_ExplorePostRoutePhysOpt FSTREAM_OUT=tp4_v4ip_300 ...   # timing-closure re-run
#   FSTREAM_PL_PERIOD=4.0 ...   # time clk_pl_0 at 250 MHz (the run-time clock) instead of the BD's 300 MHz
#   FSTREAM_RETIMING=1 ...      # synth_design -retiming in float_top's OOC synthesis run
#   FSTREAM_BRAM_CASCADE=1 ...  # synth_design -max_bram_cascade_height 1 in that run (no BRAM cascades)
# (FSTREAM_MHZ changes the block design's PL clock, which regenerates the SmartConnect IPs: that fails on this
#  Vivado install, so leave it unset and set the PL clock at run time instead.)
# Opens build/vivado_tp<TP><SRC_TAG>/float_kr260.xpr, points it at build/float_hls_tp<TP>_<TAG>/sol1/impl/ip,
# upgrades the float_top IP, re-runs synthesis + implementation, writes build/float_tp<TP>_<TAG>.bit/.hwh.
set here [file dirname [file normalize [info script]]]
set tp ""
if {[info exists ::env(FSTREAM_TP)]} { set tp "_tp$::env(FSTREAM_TP)" }
set src "$tp"
if {[info exists ::env(FSTREAM_SRC_TAG)] && $::env(FSTREAM_SRC_TAG) ne ""} { append src "_$::env(FSTREAM_SRC_TAG)" }
if {[info exists ::env(FSTREAM_SRC)]} { set src $::env(FSTREAM_SRC) }  ;# e.g. _tp4: any built project
set sfx "$tp"
if {[info exists ::env(FSTREAM_TAG)]} { append sfx "_$::env(FSTREAM_TAG)" }
set mhz ""
if {[info exists ::env(FSTREAM_MHZ)]} { set mhz $::env(FSTREAM_MHZ) }  ;# PL clock of the block design
set outsfx $sfx
if {[info exists ::env(FSTREAM_OUT)]} { set outsfx "_$::env(FSTREAM_OUT)" }  ;# output file suffix (default = $sfx)
set strategy ""
if {[info exists ::env(FSTREAM_STRATEGY)]} { set strategy $::env(FSTREAM_STRATEGY) }  ;# e.g. Performance_ExplorePostRoutePhysOpt
set jobs 8
if {[info exists ::env(VIVADO_JOBS)]} { set jobs $::env(VIVADO_JOBS) }
set out [file normalize "$here/build"]
set ip_repo [file normalize "$here/build/float_hls$sfx/sol1/impl/ip"]
if {![file isdirectory $ip_repo]} { error "no HLS export at $ip_repo" }

open_project "$out/vivado$src/float_kr260.xpr"
set_property ip_repo_paths $ip_repo [current_project]
update_ip_catalog -rebuild
open_bd_design [get_files float.bd]
set ips [get_ips -filter {NAME =~ *float_top*}]
puts "float_top IP(s): $ips"
upgrade_ip $ips -log "$out/upgrade$sfx.log"
report_ip_status
if {$mhz ne ""} { set_property CONFIG.PSU__CRL_APB__PL0_REF_CTRL__FREQMHZ $mhz [get_bd_cells zynq] }
validate_bd_design
save_bd_design
if {$strategy ne ""} { set_property strategy $strategy [get_runs impl_1] }
# FSTREAM_PLACE_OPTS="...": extra place_design options of impl_1 (after the strategy), e.g. "-no_bufg_opt" so placement
# does not move the engine's 32 shadow clock-enable nets (1,376 loads each) onto BUFGCEs (OOC: +0.40 on a BUFGCE
# against +0.96 in fabric). Unset: none (the run as before). The option's name is not verified on this install.
# FSTREAM_ROUTE_DIRECTIVE=AlternateCLBRouting|AggressiveExplore|MoreGlobalIterations|...: route_design directive of
# impl_1 (after the strategy), e.g. a congestion-aware router on top of a timing-driven placement.
if {[info exists ::env(FSTREAM_ROUTE_DIRECTIVE)] && $::env(FSTREAM_ROUTE_DIRECTIVE) ne ""} {
  set_property STEPS.ROUTE_DESIGN.ARGS.DIRECTIVE $::env(FSTREAM_ROUTE_DIRECTIVE) [get_runs impl_1]
  puts "impl_1 route_design directive: $::env(FSTREAM_ROUTE_DIRECTIVE)"
}
# FSTREAM_PLACE_DIRECTIVE=AltSpreadLogic_high: impl_1's place_design directive (after the strategy). On the
# round-4 build it placed at -0.185 ns (Explore: -0.509) and routed with 200k first-pass overlaps (Explore: 207k).
if {[info exists ::env(FSTREAM_PLACE_DIRECTIVE)] && $::env(FSTREAM_PLACE_DIRECTIVE) ne ""} {
  set_property STEPS.PLACE_DESIGN.ARGS.DIRECTIVE $::env(FSTREAM_PLACE_DIRECTIVE) [get_runs impl_1]
  puts "impl_1 place_design directive: $::env(FSTREAM_PLACE_DIRECTIVE)"
}
if {[info exists ::env(FSTREAM_PLACE_OPTS)] && $::env(FSTREAM_PLACE_OPTS) ne ""} {
  set_property -name {STEPS.PLACE_DESIGN.ARGS.MORE OPTIONS} -value $::env(FSTREAM_PLACE_OPTS) -objects [get_runs impl_1]
  puts "impl_1 place_design more options: $::env(FSTREAM_PLACE_OPTS)"
}
# FSTREAM_PL_PERIOD=4.0: time clk_pl_0 at the run-time clock (the runtime sets 250 MHz) instead of the block
# design's 3.333 ns, via a LATE xdc that re-creates clk_pl_0 on the same pin. The block design and the PS
# configuration are untouched; the runtime must still set the PL clock (it does: list path default 250).
set pxdc [file normalize "$out/vivado$src/pl_period.xdc"]
foreach f [get_files -quiet -of_objects [get_filesets constrs_1] *pl_period.xdc] { remove_files -fileset constrs_1 $f }
if {[info exists ::env(FSTREAM_PL_PERIOD)] && $::env(FSTREAM_PL_PERIOD) ne ""} {
  set fh [open $pxdc w]
  puts $fh "create_clock -name clk_pl_0 -period $::env(FSTREAM_PL_PERIOD) \[get_pins \[get_property SOURCE_PINS \[get_clocks clk_pl_0\]\]\]"
  close $fh
  add_files -fileset constrs_1 -norecurse $pxdc
  set_property PROCESSING_ORDER LATE [get_files $pxdc]
  set_property USED_IN {implementation} [get_files $pxdc]
  puts "clk_pl_0 timed at $::env(FSTREAM_PL_PERIOD) ns ($pxdc)"
}
# FSTREAM_RETIMING=1: global retiming in float_top's out-of-context synthesis run (the BD synthesizes each IP OOC).
# The float_top OOC synthesis run only exists after its target is generated and its run created; make sure it
# exists before setting its options (otherwise the options below silently apply to nothing).
if {([info exists ::env(FSTREAM_RETIMING)] && $::env(FSTREAM_RETIMING) eq "1") || ([info exists ::env(FSTREAM_BRAM_CASCADE)] && $::env(FSTREAM_BRAM_CASCADE) ne "")} {
  set bdf [get_files float.bd]
  if {[llength [get_runs -quiet *float_top*synth*]] == 0} {
    generate_target all $bdf
    if {[catch {create_ip_run $bdf} err]} { puts "create_ip_run: $err" }
  }
  if {[llength [get_runs -quiet *float_top*synth*]] == 0} { error "no float_top OOC synthesis run to apply FSTREAM_RETIMING/FSTREAM_BRAM_CASCADE to" }
}
foreach r [get_runs -quiet *float_top*synth*] {
  set rt [expr {[info exists ::env(FSTREAM_RETIMING)] && $::env(FSTREAM_RETIMING) eq "1"}]
  set_property STEPS.SYNTH_DESIGN.ARGS.RETIMING $rt $r
  # FSTREAM_BRAM_CASCADE=1: no cascaded BRAM in float_top (the m_axi read buffers are 4096-deep cascades);
  # same BRAM count, no cascade-mux delay; the IP's bus-interface parameters are untouched.
  set mo ""
  if {[info exists ::env(FSTREAM_BRAM_CASCADE)] && $::env(FSTREAM_BRAM_CASCADE) ne ""} { set mo "-max_bram_cascade_height $::env(FSTREAM_BRAM_CASCADE)" }
  set_property -name {STEPS.SYNTH_DESIGN.ARGS.MORE OPTIONS} -value $mo -objects $r
  puts "OOC run $r: retiming $rt, more options '$mo'"
  # Changed synthesis options must re-synthesize the IP: an up-to-date OOC run would otherwise be reused as is.
  if {$rt || $mo ne ""} {
    # The IP cache keys on the IP, not on run options: a cached netlist would be reused without the options.
    config_ip_cache -disable_cache
    reset_run $r; puts "OOC run $r reset (re-synthesis with the options, IP cache disabled)"
  }
}
if {[info exists ::env(FSTREAM_DRYRUN)]} { foreach r [get_runs -quiet *float_top*synth*] { puts "DRYRUN $r retiming=[get_property STEPS.SYNTH_DESIGN.ARGS.RETIMING $r] more='[get_property {STEPS.SYNTH_DESIGN.ARGS.MORE OPTIONS} $r]'" }; exit }
reset_run synth_1
# FSTREAM_THREADS=N: Vivado's Windows default is 2 threads per run; set general.maxThreads in every synthesis and
# implementation step through a TCL.PRE hook (the runs are separate processes and do not inherit set_param).
if {[info exists ::env(FSTREAM_THREADS)] && $::env(FSTREAM_THREADS) ne ""} {
  set thr_tcl "$out/threads$outsfx.tcl"
  set fh [open $thr_tcl w]; puts $fh "set_param general.maxThreads $::env(FSTREAM_THREADS)"; close $fh
  # FSTREAM_SYNTH_THREADS=M (optional): a lower maxThreads for synthesis only. Synthesis forks ~maxThreads/2
  # task_worker processes of ~2.8 GB each (8 threads: ~16 GB commit peak on this laptop); place/route keep N.
  set syn_tcl $thr_tcl
  if {[info exists ::env(FSTREAM_SYNTH_THREADS)] && $::env(FSTREAM_SYNTH_THREADS) ne ""} {
    set syn_tcl "$out/threads_synth$outsfx.tcl"
    set fh [open $syn_tcl w]; puts $fh "set_param general.maxThreads $::env(FSTREAM_SYNTH_THREADS)"; close $fh
    puts "threads: synthesis general.maxThreads $::env(FSTREAM_SYNTH_THREADS) ($syn_tcl)"
  }
  foreach r [get_runs -quiet *synth*] { set_property STEPS.SYNTH_DESIGN.TCL.PRE $syn_tcl $r }
  foreach s {OPT_DESIGN PLACE_DESIGN PHYS_OPT_DESIGN ROUTE_DESIGN POST_ROUTE_PHYS_OPT_DESIGN WRITE_BITSTREAM} {
    set_property STEPS.$s.TCL.PRE $thr_tcl [get_runs impl_1]
  }
  puts "threads: general.maxThreads $::env(FSTREAM_THREADS) in every run step ($thr_tcl)"
}
launch_runs impl_1 -to_step write_bitstream -jobs $jobs
wait_on_run impl_1
if {[get_property PROGRESS [get_runs impl_1]] ne "100%"} { error "impl_1 did not finish; see the run log" }
open_run impl_1
report_timing_summary -file "$out/timing$outsfx.rpt"
report_utilization -file "$out/utilization$outsfx.rpt"
file copy -force [glob "$out/vivado$src/float_kr260.runs/impl_1/*.bit"] "$out/float$outsfx.bit"
file copy -force [glob "$out/vivado$src/float_kr260.gen/sources_1/bd/float/hw_handoff/*.hwh"] "$out/float$outsfx.hwh"
set wns [get_property STATS.WNS [get_runs impl_1]]
set per 3.333
if {[info exists ::env(FSTREAM_PL_PERIOD)] && $::env(FSTREAM_PL_PERIOD) ne ""} { set per $::env(FSTREAM_PL_PERIOD) }
puts "wrote $out/float$outsfx.bit and $out/float$outsfx.hwh; WNS = $wns ns against clk_pl_0 = $per ns (>= 0 means it closed at [expr {1000.0/$per}] MHz)"
