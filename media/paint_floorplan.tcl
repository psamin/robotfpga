# Paint the SmolVLA engine's modules in the Vivado Device view (routed checkpoint already open).
#   Tcl Console:  source <repo>/media/paint_floorplan.tcl
# Colours: red = MAC array, orange = dequant epilogue, yellow = activation load/store,
#          green = row unit (norms, activations, rotary, quantize), magenta = softmax, blue = AXI memory ports.

unhighlight_objects

proc paint {pattern rgb} {
  set n 0
  foreach c [get_cells -quiet -hierarchical -filter "IS_PRIMITIVE == 0 && NAME =~ $pattern"] {
    set leaves [get_cells -quiet -hierarchical -filter "IS_PRIMITIVE == 1 && NAME =~ $c/*"]
    if {[llength $leaves]} { highlight_objects -rgb $rgb $leaves; incr n [llength $leaves] }
  }
  puts [format "%-40s %6d cells" $pattern $n]
}

paint */compute16_U0                          {230 57 70}
paint */dequant_ep_U0                         {247 127 0}
paint */load_io_ap_uint_128_U0                {252 191 73}
paint */store_ap_uint_128_U0                  {252 191 73}
paint */grp_row_unit_ap_uint_128_ap_uint_128_s_fu_2071 {110 200 70}
paint */grp_smx_unit_ap_uint_128_s_fu_2012    {199 81 192}
paint *float_top_0/inst/hp?_m_axi_U           {70 130 255}
paint *float_top_0/inst/io_m_axi_U            {70 130 255}
