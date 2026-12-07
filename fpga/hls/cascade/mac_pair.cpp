// C model of the RTL blackbox fstream16_mac_pair (mac_pair.v, mac_pair.json; FSTREAM_FANOUT=2) for Vitis HLS. Only
// the C simulation flow would run it (broken on the Windows install); every C++ testbench runs fstream16::pair_step
// (int16_linear.h) with one register set per pair instead. A single static register set: exact for one pair only.
#ifndef AP_INT_MAX_W
#define AP_INT_MAX_W 2048
#endif
#include <ap_int.h>

ap_uint<43> fstream16_mac_pair(ap_int<16> w_lo, ap_int<16> w_hi, ap_uint<16 * 32> x_in, ap_uint<1> clr,
                               ap_uint<32> cap_in, ap_uint<1> sh_in) {
  static ap_int<16> a2[2][32], b2[2][32], ma[2][32], mb[2][32];
  static ap_int<48> p[2][32];
  static ap_uint<1> clr_q[2];
  static ap_uint<43> sh[64];
  static ap_uint<32> cap_q = 0;
  static ap_uint<1> sh_q = 0;
  const ap_uint<43> out = sh[0];
  ap_uint<43> nx[64];
  for (int w = 0; w < 64; w++) {
    if (cap_q[w / 2])
      nx[w] = (ap_uint<43>)p[w % 2][w / 2].range(42, 0);
    else if (sh_q && w < 63)
      nx[w] = sh[w + 1];
    else
      nx[w] = sh[w];
  }
  for (int w = 0; w < 64; w++) sh[w] = nx[w];
  cap_q = cap_in;
  sh_q = sh_in;
  for (int h = 0; h < 2; h++) {
    for (int a = 0; a < 32; a++) {
      if (clr_q[h]) {
        p[h][a] = 0;
      } else {
        p[h][a] = p[h][a] + (ap_int<48>)(ma[h][a] * mb[h][a]);
      }
      ma[h][a] = a2[h][a];
      mb[h][a] = b2[h][a];
      b2[h][a] = (ap_int<16>)x_in.range(16 * a + 15, 16 * a);
    }
    for (int a = 31; a > 0; a--) a2[h][a] = a2[h][a - 1];
    a2[h][0] = h ? w_hi : w_lo;
    clr_q[h] = clr;
  }
  return out;
}
