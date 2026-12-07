# Vitis HLS 2022.2 build of the full-precision linear engine for the KR260 (K26), issue #148.
#   make -C fpga/hls test          # once: writes ../../build/stream/float/case_*
#   cd fpga/hls && vitis_hls -f run_float_hls.tcl
#   FSTREAM_TP=8 vitis_hls -f run_float_hls.tcl    # other TP: project build/float_hls_tp8
#   FSTREAM_PERIOD=4.0 ...                          # clock period in ns (default 3.333 = 300 MHz)
#   FSTREAM_NO_CSIM=1 ...                           # skip the C simulation (run make test instead)
#   FSTREAM_TAG=v4 ...                              # project name suffix (keeps older exports)
#   FSTREAM_IP_MUL=maxdsp|fulldsp|meddsp ...        # FP32 multiplier core implementation (default maxdsp)
#   FSTREAM_BF16_MUL=1 ...                          # one-DSP exact multiplier instead of the core
#   FSTREAM_ARITH=16 FSTREAM_NBX=2 ...              # the int16 engine (int16_linear.h), NBX token blocks per tile
#                                                   (project float_hls_i16_nbx<NBX>[_TAG]; FSTREAM_TP is unused)
#   FSTREAM_ARITH=16 FSTREAM_SEQ=1 ...              # the integrated top (float_seq.h: contract 1.0 lists),
#                                                   project float_hls_i16seq_nbx<NBX>[_TAG]
#   FSTREAM_ARITH=16 FSTREAM_SEQ=1 FSTREAM_FUSE=1 ...  # its FUSED variant (-DFSTREAM_FUSE=1); give it its own TAG
# Target 300 MHz; the four weight bundles go to S_AXI_HP0..HP3_FPD in the block design.
set here [file dirname [file normalize [info script]]]
set case [file normalize "$here/../../build/stream/float/case_2560x960x50"]
set cflags "-std=c++14"
set proj float_hls
if {[info exists ::env(FSTREAM_TP)]} {
    append cflags " -DFSTREAM_TP=$::env(FSTREAM_TP)"
    set proj float_hls_tp$::env(FSTREAM_TP)
}
if {[info exists ::env(FSTREAM_ARITH)] && $::env(FSTREAM_ARITH) eq "16"} {
    set nbx 2
    if {[info exists ::env(FSTREAM_NBX)]} { set nbx $::env(FSTREAM_NBX) }
    append cflags " -DFSTREAM_ARITH=16 -DFSTREAM_NBX=$nbx"
    set proj float_hls_i16_nbx$nbx
    set case [file normalize "$here/../../build/stream/int16/case_2560x960x50"]
    if {[info exists ::env(FSTREAM_SEQ)] && $::env(FSTREAM_SEQ) eq "1"} {
        # the integrated top: sequencer + contract GEMM unit + the kernels' mode functions (float_seq.h)
        append cflags " -DFSTREAM_SEQ=1 -DGS_NSB=10 -I$here/../kernels -I$here/../kernels/quantize"
        set proj float_hls_i16seq_nbx$nbx
        # FSTREAM_FUSE=1: the FUSED variant (qk_softmax in the GEMM unit, hp_reads in the row unit; meant for
        # 214.29 MHz). Unset or 0: the LEAN variant (its preprocessed source does not change with the FUSED code).
        if {[info exists ::env(FSTREAM_FUSE)] && $::env(FSTREAM_FUSE) eq "1"} { append cflags " -DFSTREAM_FUSE=1" }
    }
}
# FSTREAM_CASCADE=1 (int16 engine): the MAC array as 32 RTL blackbox columns of cascaded DSP48E2
# (cascade/mac_col32.v, int16_linear.h FSTREAM_CASCADE)
set cascade 0
if {[info exists ::env(FSTREAM_CASCADE)] && $::env(FSTREAM_CASCADE) eq "1"} {
    append cflags " -DFSTREAM_CASCADE=1 -DAP_INT_MAX_W=2048"  ;# the blackbox returns 32 x 43 bits
    set cascade 1
}
# FSTREAM_FANOUT=1|2 (int16 engine, with FSTREAM_CASCADE=1): control fan-out copies (int16_fanout.h). 1: the column
# blackbox comes from cascade/mac_col32_fo.v (+ its C model mac_col32_fo.cpp) instead of mac_col32.v; 2: the
# blackbox is cascade/mac_pair.json (two columns and their shadow chain per instance)
set coljson mac_col32
set colsrc mac_col32
if {[info exists ::env(FSTREAM_FANOUT)] && $::env(FSTREAM_FANOUT) ne "0"} {
    append cflags " -DFSTREAM_FANOUT=$::env(FSTREAM_FANOUT)"
    if {$::env(FSTREAM_FANOUT) eq "2"} {
        set coljson mac_pair
        set colsrc mac_pair
    } else {
        set colsrc mac_col32_fo
    }
}
# FSTREAM_PDRAIN=1 (int16 engine, with FSTREAM_FANOUT=2): the block sums leave the DSPs through the P cascade
# (int16_pdrain.h); the blackbox is cascade/mac_pd.json. FSTREAM_PDRAIN_SEG=<2..32> (default 32): rows per drain
# segment (the RTL's SEG parameter is set in a copy of mac_pd.v under build/).
set pdseg 32
if {[info exists ::env(FSTREAM_PDRAIN)] && $::env(FSTREAM_PDRAIN) ne "0"} {
    if {![info exists ::env(FSTREAM_FANOUT)] || $::env(FSTREAM_FANOUT) ne "2"} { error "FSTREAM_PDRAIN needs FSTREAM_FANOUT=2" }
    append cflags " -DFSTREAM_PDRAIN=1"
    set coljson mac_pd
    set colsrc mac_pd
    if {[info exists ::env(FSTREAM_PDRAIN_SEG)]} {
        set pdseg $::env(FSTREAM_PDRAIN_SEG)
        append cflags " -DFSTREAM_PDRAIN_SEG=$pdseg"
    }
}
if {[info exists ::env(FSTREAM_SHADOW_SHIFT)]} { append cflags " -DFSTREAM_SHADOW_SHIFT=$::env(FSTREAM_SHADOW_SHIFT)" }
# FSTREAM_LUTRAM_CUT=<mask> (gemm_contract.h, quant_mode.h): 1 xpose stage, 2 dequant prev, 4 qz_wb buf, 8 qz_wb win/ring in BRAM
if {[info exists ::env(FSTREAM_LUTRAM_CUT)]} { append cflags " -DFSTREAM_LUTRAM_CUT=$::env(FSTREAM_LUTRAM_CUT)" }
# FSTREAM_RU_FRP=<mask> (row unit, quant_mode.h): its II = 1 loops as free-running pipelines (1 ru_act, 2 fe_stats,
# 4 fe_affine, 8 qz_qt, 16 route / merge / amx / ss / f2cp); scheduling only, the same C
if {[info exists ::env(FSTREAM_RU_FRP)]} { append cflags " -DFSTREAM_RU_FRP=$::env(FSTREAM_RU_FRP)" }
# FSTREAM_DQ_FRP=<mask> (gemm_contract.h): 1 dequant_ep dq loop style = frp, 2 emit_act h_bits D f product split
if {[info exists ::env(FSTREAM_DQ_FRP)]} { append cflags " -DFSTREAM_DQ_FRP=$::env(FSTREAM_DQ_FRP)" }
# FSTREAM_XOVL=1 (int16_linear.h compute16): no X prefill; the MACs of a tile start on its first staged 64-k chunk
if {[info exists ::env(FSTREAM_XOVL)] && $::env(FSTREAM_XOVL) ne "0"} { append cflags " -DFSTREAM_XOVL=$::env(FSTREAM_XOVL)" }
# FSTREAM_DQ2=1 (gemm_contract.h, LEAN variant, FSTREAM_URAM_REBIND=0): dequant_ep -> store at two io words a clock
# (8 dequantizer lanes for commands without P_ACT / bias / D, a 256-bit ys, one store loop per item); the same bits
if {[info exists ::env(FSTREAM_DQ2)] && $::env(FSTREAM_DQ2) ne "0"} { append cflags " -DFSTREAM_DQ2=1" }
if {[info exists ::env(FSTREAM_TAG)]} {
    append proj "_$::env(FSTREAM_TAG)"  ;# e.g. FSTREAM_TAG=v4: project build/float_hls_tp8_v4
}
if {[info exists ::env(FSTREAM_IP_MUL)]} {
    append cflags " -DFSTREAM_FMUL_IMPL=$::env(FSTREAM_IP_MUL)"  ;# maxdsp (default) | fulldsp | meddsp
}
if {[info exists ::env(FSTREAM_BF16_MUL)]} {
    append cflags " -DFSTREAM_BF16_MUL"  ;# the one-DSP exact multiplier (LUT-hungry, see float_linear.h)
}
# FSTREAM_URAM_REBIND=1|2|3 (timing round 4): storage bindings only, the same C (bit-exact by construction).
#   1  dequant_ep s_row / bias -> 2 URAM (were 16 RAMB36), stok -> LUTRAM, softmax dtab -> LUTRAM   (+2 URAM)
#   2  1 + the row unit's d FIFO (1024 x 128) -> 2 URAM                                              (+4 URAM)
#   3  2 + -DNR_URAM (norm gamma | beta table and row FIFO f2 -> URAM)                              (+8 URAM)
# URAM288 budget 64: 48 without, 60 with FSTREAM_MAXI_BUF=uram (12 for the five m_axi buffers), so with
# FSTREAM_MAXI_BUF=uram level 2 is the most that fits (64 of 64); level 3 needs the m_axi buffers in BRAM.
if {[info exists ::env(FSTREAM_URAM_REBIND)] && $::env(FSTREAM_URAM_REBIND) ne "0"} {
    set ur $::env(FSTREAM_URAM_REBIND)
    if {$ur >= 3 && [info exists ::env(FSTREAM_MAXI_BUF)] && $::env(FSTREAM_MAXI_BUF) eq "uram"} {
        error "FSTREAM_URAM_REBIND=$ur with FSTREAM_MAXI_BUF=uram needs 68 URAM288 (64 on the K26)"
    }
    append cflags " -DFSTREAM_URAM_REBIND=$ur"
    if {$ur >= 3} { append cflags " -DNR_URAM" }
}
set period 3.333
if {[info exists ::env(FSTREAM_PERIOD)]} {
    set period $::env(FSTREAM_PERIOD)
}

# Vitis HLS 2022.2 on Windows refuses '/' in a project name, so build inside build/.
file mkdir "$here/build"
cd "$here/build"
open_project -reset $proj
set_top float_top
add_files "$here/float_top.cpp" -cflags $cflags
if {$cascade} {
    # the blackbox description with absolute source paths (its C model and RTL live in cascade/)
    set fi [open "$here/cascade/$coljson.json" r]
    set js [read $fi]
    close $fi
    set js [string map [list "\"$coljson.cpp\"" "\"$here/cascade/$colsrc.cpp\""                              "\"$coljson.v\"" "\"$here/cascade/$colsrc.v\""] $js]
    if {$pdseg ne "32"} {
        # FSTREAM_PDRAIN_SEG: mac_pd.v with its SEG default set (HLS instantiates the blackbox without parameters)
        set fv [open "$here/cascade/mac_pd.v" r]
        set vs [read $fv]
        close $fv
        set vs [string map [list "parameter integer SEG = 32" "parameter integer SEG = $pdseg"] $vs]  ;# both modules
        set fv [open "$here/build/mac_pd_seg$pdseg.v" w]
        puts -nonewline $fv $vs
        close $fv
        set js [string map [list "\"$here/cascade/mac_pd.v\"" "\"$here/build/mac_pd_seg$pdseg.v\""] $js]
    }
    set fo [open "$here/build/mac_col32_abs.json" w]
    puts -nonewline $fo $js
    close $fo
    add_files -blackbox "$here/build/mac_col32_abs.json"
}
add_files -tb "$here/tb_float.cpp" -cflags $cflags
add_files -tb "$here/float_shim.cpp" -cflags $cflags
if {[string match "*FSTREAM_ARITH=16*" $cflags]} { add_files -tb "$here/tb_int16_units.cpp" -cflags $cflags }

open_solution -reset sol1 -flow_target vivado
set_part xck26-sfvc784-2LV-c
create_clock -period $period -name default
config_interface -m_axi_addr64
# FSTREAM_MAXI_LAT=<clocks>: the m_axi latency HLS schedules for (default 0). On silicon (final10) latency 0 left about one
# short io burst in flight (each waiting a DDR round trip): GEMM/row-unit io at ~2-4 B/clk of 16. 64 lets ~8-16 bursts overlap.
if {[info exists ::env(FSTREAM_MAXI_LAT)] && $::env(FSTREAM_MAXI_LAT) ne "0"} { config_interface -m_axi_latency $::env(FSTREAM_MAXI_LAT) }
if {[info exists ::env(FSTREAM_MAXI_BUF)]} { config_interface -m_axi_buffer_impl $::env(FSTREAM_MAXI_BUF) }  ;# e.g. uram: m_axi read/write buffers in URAM (not a bus parameter)
# The integrated top (timing round 2, group N1): the IP's internal reset tree starts from its own registers
# (FSTREAM_RESET_REGS stages, default 3; 0 = HLS's default) instead of the block design's proc_sys_reset output.
if {[string match "*FSTREAM_SEQ=1*" $cflags]} {
    set rr 3
    if {[info exists ::env(FSTREAM_RESET_REGS)]} { set rr $::env(FSTREAM_RESET_REGS) }
    if {$rr > 0} { config_rtl -register_reset_num $rr }
}

if {![info exists ::env(FSTREAM_NO_CSIM)]} {
    csim_design -argv "$case"
}
csynth_design
if {![info exists ::env(FSTREAM_NO_EXPORT)]} { export_design -format ip_catalog -rtl verilog }
exit
