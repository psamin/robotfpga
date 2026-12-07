// C model of the RTL blackbox fstream16_mac_pd (mac_pd.v, mac_pd.json; FSTREAM_PDRAIN=1) for Vitis HLS. Only the C
// simulation flow would run it (broken on the Windows install); every C++ testbench runs fstream16::pd_step
// (int16_pdrain.h) with one register set per pair instead. A single static register set: exact for one pair only.
#ifndef AP_INT_MAX_W
#define AP_INT_MAX_W 2048
#endif
#include <ap_int.h>
#ifndef FSTREAM_PDRAIN_SEG
#define FSTREAM_PDRAIN_SEG 32
#endif

ap_uint<43> fstream16_mac_pd(ap_int<16> w_lo, ap_int<16> w_hi, ap_uint<16 * 32> x_in, ap_uint<1> ld_in,
                             ap_uint<32> cap_in, ap_uint<1> sh_in, ap_uint<1> clr) {
  const int S = FSTREAM_PDRAIN_SEG, NS = 32 / FSTREAM_PDRAIN_SEG;
  const int LG = S == 2 ? 1 : S == 4 ? 2 : S == 8 ? 3 : S == 16 ? 4 : 5;
  static ap_int<16> a2[2][32], b2[2][32], ma[2][32], mb[2][32];
  static ap_int<48> p[2][32];
  static ap_uint<9> opm[2][32];
  static bool lc[32], capq[32], shs[32], shq;
  static ap_uint<43> pq[2][32 / FSTREAM_PDRAIN_SEG], mem[2][32 / FSTREAM_PDRAIN_SEG][2 * FSTREAM_PDRAIN_SEG];
  static bool wen[32 / FSTREAM_PDRAIN_SEG], wh[32 / FSTREAM_PDRAIN_SEG];
  static int wix[32 / FSTREAM_PDRAIN_SEG];
  static int cnt;
  static ap_uint<43> hd;
  const ap_uint<43> out = hd;
  const int na = (cnt + (shq ? 1 : 0)) & 127;
  const int t = (na >> 1) & 31, col = na & 1, rh = na >> 6;
  const ap_uint<43> hdn = mem[col][NS - 1 - (t >> LG)][rh * S + (t & (S - 1))];
  for (int g = 0; g < NS; g++) {
    const int r = g * S + S - 1;
    if (wen[g])
      for (int h = 0; h < 2; h++) mem[h][g][(wh[g] ? S : 0) + wix[g]] = pq[h][g];
    if (capq[r]) {
      wen[g] = true;
      wix[g] = 0;
    } else if (wen[g]) {
      if (wix[g] == S - 1) {
        wen[g] = false;
        wh[g] = !wh[g];
      }
      wix[g] = (wix[g] + 1) & (S - 1);
    }
    for (int h = 0; h < 2; h++) pq[h][g] = (ap_uint<43>)p[h][r].range(42, 0);
  }
  ap_uint<9> opn[32];
  bool shn[32];
  for (int a = 0; a < 32; a++) {
    const int q = a % S, r = a - q + S - 1;
    shn[a] = !lc[a] && (capq[r - 1] || shs[a]);
    opn[a] = lc[a] ? 0x005 : shn[a] ? (q == 0 ? 0x000 : 0x010) : 0x025;
  }
  for (int h = 0; h < 2; h++) {
    ap_int<48> pn[32];
    for (int a = 0; a < 32; a++) {
      const ap_int<48> m = (ap_int<48>)(ma[h][a] * mb[h][a]);
      pn[a] = opm[h][a] == 0x025 ? (ap_int<48>)(p[h][a] + m) : opm[h][a] == 0x005 ? m
            : opm[h][a] == 0x010 ? p[h][a - 1] : (ap_int<48>)0;
    }
    for (int a = 0; a < 32; a++) {
      p[h][a] = pn[a];
      ma[h][a] = a2[h][a];
      mb[h][a] = b2[h][a];
      b2[h][a] = (ap_int<16>)x_in.range(16 * a + 15, 16 * a);
      opm[h][a] = opn[a];
    }
    for (int a = 31; a > 0; a--) a2[h][a] = a2[h][a - 1];
    a2[h][0] = h ? w_hi : w_lo;
  }
  for (int a = 0; a < 32; a++) shs[a] = shn[a];
  for (int a = 31; a > 0; a--) lc[a] = lc[a - 1];
  lc[0] = ld_in == 1;
  for (int a = 0; a < 32; a++) capq[a] = cap_in[a] == 1;
  cnt = na;
  shq = sh_in == 1;
  hd = hdn;
  if (clr == 1) {  // resync (mac_pd.v): the control state takes its power-up values
    for (int a = 0; a < 32; a++) lc[a] = capq[a] = shs[a] = false;
    for (int g = 0; g < NS; g++) {
      wen[g] = wh[g] = false;
      wix[g] = 0;
    }
    cnt = 0;
    shq = false;
  }
  return out;
}
