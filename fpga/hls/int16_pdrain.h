// FSTREAM_PDRAIN=1 (routing round 6: the DSP columns, where every level-5 congestion window of the routed builds
// sits): the block sums leave the MAC array through the DSP48E2 P cascade instead of the 44,032 P wires into the
// fabric shadow chain. Included by int16_linear.h inside FSTREAM_CASCADE, after pair_step. Unset or 0: nothing
// changes (this header then defines nothing but the macro; the preprocessed sources, -E -P, are those without it).
// Needs FSTREAM_FANOUT=2 (FSTREAM_CASCADE=1, FSTREAM_SHADOW_SHIFT=1, RG = 1, OPD = 2). run_float_hls.tcl picks the
// blackbox cascade/mac_pd.json (RTL cascade/mac_pd.v, C model cascade/mac_pd.cpp) with FSTREAM_PDRAIN=1.
//
// The column (32 DSPs, row a = DSP a of the A cascade, A2 / B2 / M / P as FSTREAM_CASCADE) is cut into segments of
// PSEG rows (FSTREAM_PDRAIN_SEG, default 32: one segment); in a segment DSP a's PCOUT feeds DSP a + 1's PCIN. Each DSP
// has a dynamic OPMODE (OPMODEREG = 1, the DSP's own register, CE = ap_ce):
//   ACC   9'h025  P <= P + M   (W = 0, Z = P, Y:X = M)       the block's k = 1 .. K - 1, and the idle clocks (M = 0)
//   LOAD  9'h005  P <= M       (Z = 0)                       the block's k = 0: no reset, no capture difference
//   SHIFT 9'h010  P <= PCIN    (Z = PCIN, X = Y = 0)         the drain (a segment's bottom row: 9'h000, P <= 0)
// Row a holds TOKEN TB - 1 - a (compute16 feeds xa[a] from token 31 - a): the cascade moves values up (a -> a + 1)
// and a segment's top row leaves first, so the drain hands out the tokens in ascending order, the emit order.
// Timeline of one block (i_L: the clock of the block's last MAC decision; C_a = i_L + 5 + a: the clock in which
// P_a holds the finished sum v_a, the old capture clock of group a; segment s = rows Ds .. r = Ds + D - 1, D = PSEG):
//   rows a < r keep v_a in ACC with M = 0 (the MAC side issues bubbles) until C_r;
//   row Ds + p shifts in the clocks C_r .. C_r + p - 1 (p shifts: v_{p-1} .. v_0 pass through it) and loads the
//   next block's first product in clock C_r + p at the earliest, which is that product's clock when the next block's
//   first MAC decision comes D clocks after i_L instead of 1: PSTALL = D - 1 bubbles per block (compute16: dsc);
//   the top row r shows v_r, v_{r-1}, .., v_{Ds} in the clocks C_r .. C_r + D - 1: tokens 31 - r .. 31 - Ds.
// The pair registers the top's P (pq, 43 bits, clock C_r + 1 + i holds the value of clock C_r + i) and writes it
// into a LUTRAM per (column, segment) of 2 D words (two halves: block b in half b % 2) at local index i; the emit
// reads its words in order through a 7-bit counter (half, token, column) advanced by the registered emit event, so
// only 2 x 43 bits per segment top leave the DSPs (D = 32: 32 x 43 = 1,376 wires for the array instead of 44,032),
// and the 44k-flip-flop shadow, its 64 capture enables and its shift muxes are gone. The OPMODE pins come from
// per-row flags of the pair (one copy per pair, each driving the row's 2 DSPs): lc (the k = 0 flag, ld_in
// delayed a + 1 clocks: LOAD in the DSP's register one clock later), and shs (shifting: from the segment top's
// neighbour's capture flag cap_q[r - 1], one clock ahead of C_r, until the row's LOAD).
// HLS side (compute16): ld_in = the k = 0 decision delayed 2 clocks (beside xa: the clock row 0's X enters B2);
// the next block's first MAC waits PSTALL clocks after a block's last (dsc); the drained buffer has two halves, so
// a block's last MAC waits only when two blocks are still to be emitted (nbuf); the emit of a block starts two clocks
// after its old start (capd one stage longer + the pending count pend): token 0 is the top segment's first
// value, in the LUTRAM from clock C_31 + 2 on, and token t is read at least 2 t clocks after the first. Same values
// in the same order on es; the values are the block sums themselves, so cap_diff returns the capture (the
// dequantizer's prev subtraction falls away).
// Resync (round 22): the pair's counters (cnt, wh, wix, wen) and flag lines (lc, shs, capq) persist across calls and
// one extra or missing event would swap halves, columns or tokens for good. HLS clocks the blackbox in EVERY clock
// (ap_ce = 1: the main loop's pipeline has one state and never stalls), also in the idle clocks between calls and the
// 3 fill clocks, where its inputs are combinations of stale (or, after power-up, uninitialised) loop registers. So
// compute16 (a) gates ld_in, cap_in and sh_in with pv (the static pd_run, reset by ap_rst, 1 from the call's second
// iteration to its exit iteration: 0 in the first iteration, where the inputs are 0 anyway, and in every clock
// outside the iterations, as its pipeline copies hold the values read while idle), and (b) drives clr = !pv || the
// call's first-iteration flag, which sets the control state to its power-up values (pd_step clr, mac_pd.v clr).
#ifndef FSTREAM_INT16_PDRAIN_H
#define FSTREAM_INT16_PDRAIN_H
#ifndef FSTREAM_PDRAIN
#define FSTREAM_PDRAIN 0
#endif
#if FSTREAM_PDRAIN
#ifndef FSTREAM_PDRAIN_SEG
#define FSTREAM_PDRAIN_SEG 32
#endif
static_assert(FSTREAM_FANOUT == 2, "FSTREAM_PDRAIN: needs FSTREAM_FANOUT=2 (the pair blackbox)");
constexpr int PSEG = FSTREAM_PDRAIN_SEG;  // DSP rows per drain segment (one P cascade chain)
constexpr int PNS = TB / PSEG;            // segments per column
constexpr int PSTALL = PSEG - 1;          // extra bubble clocks between a block's last MAC and the next block's first
constexpr int PLG = PSEG == 2 ? 1 : PSEG == 4 ? 2 : PSEG == 8 ? 3 : PSEG == 16 ? 4 : 5;
static_assert(PSEG == 2 || PSEG == 4 || PSEG == 8 || PSEG == 16 || PSEG == 32, "FSTREAM_PDRAIN_SEG: 2, 4, 8, 16, 32");
static_assert(PSTALL + 1 + 5 > 0, "");
constexpr unsigned OPM_ACC = 0x025, OPM_LOAD = 0x005, OPM_SHIFT = 0x010, OPM_ZERO = 0x000;
// One column of the drain pair (mac_pd.v fstream16_pd_col32): A2, B2, M (as its operands), P and the OPMODE register.
struct PdCol {
  I16 a2[TB], b2[TB], ma[TB], mb[TB];
  Acc p[TB];
  unsigned opm[TB];
};
// The registers of one drain pair (mac_pd.v; pair j = lanes j and j + 16, as mac_pair.v).
struct PdRegs {
  PdCol c[2];
  bool lc[TB], capq[TB], shs[TB], shq;  // k = 0 flag line, capture flags, shifting flags, emit event
  Cap pq[2][PNS];                       // the segment tops' P, registered
  bool wen[PNS], wh[PNS];               // drain write active, write half
  int wix[PNS];                         // drain write index (local token)
  Cap mem[2][PNS][2 * PSEG];            // [column][segment][half * PSEG + local token]
  int cnt;                              // emit read counter: bit 6 half, bits 5..1 token, bit 0 column
  Cap hd;                               // the emit head (ap_return)
};
// The OPMODE that the pin logic of row a selects from the flags (before the edge): the DSP's OPMODE register next.
static inline unsigned pd_opm_pin(const PdRegs& s, int a, bool& shp) {
  const int p = a % PSEG, r = a - p + PSEG - 1;
  shp = !s.lc[a] && (s.capq[r - 1] || s.shs[a]);
  return s.lc[a] ? OPM_LOAD : shp ? (p == 0 ? OPM_ZERO : OPM_SHIFT) : OPM_ACC;
}
// One clock of a drain pair: returns the emit head before the edge, then clocks every register (mac_pd.v).
// clr: the resync; the control state (lc, capq, shs, wen, wh, wix, cnt, shq) takes its power-up values at this edge
// (this clock's ld_in / cap_in / sh_in are ignored); the DSPs, pq, hd and mem are clocked as usual.
static inline Cap pd_step(PdRegs& s, const I16& w_lo, const I16& w_hi, const I16 x_in[TB], bool ld_in,
                          const bool cap_in[TB], bool sh_in, bool clr) {
  const Cap out = s.hd;
  // emit read (LUTRAM, asynchronous: the contents before this edge's writes)
  const int na = (s.cnt + (s.shq ? 1 : 0)) & 127;
  const int t = (na >> 1) & (TB - 1), col = na & 1, rh = na >> 6;
  const int sg = PNS - 1 - (t >> PLG), li = t & (PSEG - 1);
  const Cap hd_n = s.mem[col][sg][rh * PSEG + li];
  // drain writes and their control (cap_q of the segment top, before the edge)
  for (int g = 0; g < PNS; g++) {
    const int r = g * PSEG + PSEG - 1;
    if (s.wen[g]) {
      for (int h = 0; h < 2; h++) s.mem[h][g][(s.wh[g] ? PSEG : 0) + s.wix[g]] = s.pq[h][g];
    }
    if (s.capq[r]) {
      s.wen[g] = true;
      s.wix[g] = 0;
    } else if (s.wen[g]) {
      if (s.wix[g] == PSEG - 1) {
        s.wen[g] = false;
        s.wh[g] = !s.wh[g];
      }
      s.wix[g] = (s.wix[g] + 1) & (PSEG - 1);
    }
    for (int h = 0; h < 2; h++) s.pq[h][g] = cap_of(s.c[h].p[r]);
  }
  // the next OPMODE registers (from the flags before the edge)
  unsigned opn[TB];
  bool shn[TB];
  for (int a = 0; a < TB; a++) opn[a] = pd_opm_pin(s, a, shn[a]);
  // the DSPs (OPMODE register before the edge; PCIN = P of the row below before the edge)
  for (int h = 0; h < 2; h++) {
    PdCol& c = s.c[h];
    Acc pn[TB];
    for (int a = 0; a < TB; a++) {
      switch (c.opm[a]) {
        case OPM_ACC:
          pn[a] = c.p[a];
          acc_add(pn[a], c.ma[a], c.mb[a]);
          break;
        case OPM_LOAD:
          pn[a] = 0;
          acc_add(pn[a], c.ma[a], c.mb[a]);
          break;
        case OPM_SHIFT:
          pn[a] = c.p[a - 1];  // never row 0 of a segment (pd_opm_pin)
          break;
        default:
          pn[a] = 0;
          break;
      }
    }
    for (int a = 0; a < TB; a++) {
      c.p[a] = pn[a];
      c.ma[a] = c.a2[a];
      c.mb[a] = c.b2[a];
      c.b2[a] = x_in[a];
      c.opm[a] = opn[a];
    }
    for (int a = TB - 1; a > 0; a--) c.a2[a] = c.a2[a - 1];
    c.a2[0] = h ? w_hi : w_lo;
  }
  for (int a = 0; a < TB; a++) s.shs[a] = shn[a];
  for (int a = TB - 1; a > 0; a--) s.lc[a] = s.lc[a - 1];
  s.lc[0] = ld_in;
  for (int a = 0; a < TB; a++) s.capq[a] = cap_in[a];
  s.cnt = na;
  s.shq = sh_in;
  s.hd = hd_n;
  if (clr) {
    for (int a = 0; a < TB; a++) s.lc[a] = s.capq[a] = s.shs[a] = false;
    for (int g = 0; g < PNS; g++) {
      s.wen[g] = s.wh[g] = false;
      s.wix[g] = 0;
    }
    s.cnt = 0;
    s.shq = false;
  }
  return out;
}
#endif
#endif
