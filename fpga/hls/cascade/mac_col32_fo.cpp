// C model of the RTL blackbox fstream16_mac_col32, FSTREAM_FANOUT=1 variant (mac_col32_fo.v: P is reset from the
// column's clr register, one clock after clr; run_float_hls.tcl uses this file then) for Vitis HLS. Only the C
// simulation flow would run it (broken on the Windows install); every C++ testbench runs fstream16::col_step
// (int16_linear.h) with one register set per lane instead. A single static register set: one call site per
// instance, i.e. this model is exact only for one column.
#ifndef AP_INT_MAX_W
#define AP_INT_MAX_W 2048  // the 1,376-bit return value
#endif
#include <ap_int.h>

ap_uint<43 * 32> fstream16_mac_col32(ap_int<16> w_in, ap_uint<16 * 32> x_in, ap_uint<1> clr) {
  static ap_int<16> a2[32], b2[32], ma[32], mb[32];
  static ap_int<48> p[32];
  static ap_uint<1> clr_q = 0;  // mac_col32_fo.v clr_q
  ap_uint<43 * 32> cap = 0;
  for (int a = 0; a < 32; a++) {
    cap.range(43 * a + 42, 43 * a) = p[a].range(42, 0);
    if (clr_q) {
      p[a] = 0;
    } else {
      p[a] = p[a] + (ap_int<48>)(ma[a] * mb[a]);
    }
    ma[a] = a2[a];
    mb[a] = b2[a];
    b2[a] = (ap_int<16>)x_in.range(16 * a + 15, 16 * a);
  }
  for (int a = 31; a > 0; a--) a2[a] = a2[a - 1];
  a2[0] = w_in;
  clr_q = clr;
  return cap;
}
