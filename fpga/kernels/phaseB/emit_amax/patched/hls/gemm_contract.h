// The GEMM unit of the integrated float_top: the int16 engine (int16_linear.h compute16, unchanged) behind the
// integration contract's record (fpga/kernels/CONTRACT.md 1.1, 2.3, 3.3, 5 and engine changes E-1..E-6, E-8,
// E-10). Header-only; builds in Vitis HLS 2022.2 and in g++ (the C model: one process after the other).
//
//   y[b][n][m] = ((fl(sum_k X[b][n][k] W[b][m][k]) * s_row[b][m]) * s_tok[b][n]) [+ bias[b][m]] [+ D[b][n][m] | + C]
//   every step one FP32 core operation (round to nearest even, denormals flushed to zero with the sign kept), the
//   sum exact (|sum| < 2^42 because every producer clamps to +-32767, CONTRACT.md 2.1; review R7).
//
// Slots (byte addresses, 64-bit, item b adds b * stride):
//   A  X int16 rows: row n at A + n * pitch, K values (K % 8 == 0)                         io read
//   B  weight blob, the engine's tiling: port p's [Mp/32][K] words at B + p * pitch          hp0..hp3
//   C  Y FP32 rows, exactly N rows x Mp columns; row t at C + (t / R) P1 + (t % R) pitch    io write
//      (R = p2 rows per row group, P1 = p3; R = 0: C + t pitch)
//   D  addend rows (F_ADD_D, pitch 0 = one row for every n), or C itself (F_ACC, C's addressing)  io read
//   E  s_row FP32 [Mp], F  s_tok FP32 [pad4(N)], G  bias FP32 [Mp] (F_BIAS)                  io read
//
// Processes of one item (one DATAFLOW region):
//   load_w   hp0..hp3 -> s0..s3        the group's weights, once per tile (as int16_linear.h load_w16)
//   load_io  io       -> xr, stok_s, srow_s, bias_s, ds   every io read (one reading process per bundle)
//                       X rows in 8-word units (64 k of one token, a 128-byte burst), tile by tile; tokens n >= N
//                       read row 0 and send zeros (no read outside the item's rows; a row's last unit may read up to
//                       7 words past its K values, inside the pitch or up to 112 bytes past the last row); the
//                       addend rows of (tile t, group g) interleaved with slices of X(t + 1) (E-4)
//   xpose    xr -> xs                   32 tokens x 64 k staging (LUTRAM, ping-pong) -> compute16's X words (8 tokens
//                                       at one k), one word in and one word out per clock (E-2)
//   compute16                           the MAC array (int16_linear.h), unchanged
//   dequant_ep  es + scales + ds -> ys  4 lanes (E-1): i43 -> FP32, * s_row, * s_tok, + bias, + D; rows n < N only
//   store    ys -> io                   row-major Y, one 128-byte burst per (token, group) (E-3)
// The dequantizer and the store run 4 FP32 per clock: a block of 1,024 outputs takes 256 clocks, so blocks of
// K < 256 are bound by the store (attention Q.K^T, K = 64), as the contract's time model assumes.
//
// Phase B emit_amax (fpga/kernels/phaseB/emit_amax/emit_amax.h, INTEGRATION.md):
//   p7 = P_AMX_SG (producer): the store also writes the absmax of every (row, segment of P_AMX_SG
//     groups) of the bits it writes to slot H, one word per 4 rows after a segment's last group (the store loop is
//     word-level at II = 1: one io word a clock as before, + ceil(rows / 4) clocks per segment and tile).
//   p8 = P_XQ (consumer): slot A holds FP32 rows and F the absmax parts; load_io quantizes X on the way in
//     (AMX_QL values a clock) with the contract quantizer and sends s_tok = s 2^p4 itself. No QUANT_X command.
#pragma once
#include "int16_linear.h"
#include "../kernels/contract.h"
#include "../kernels/phaseB/emit_amax/emit_amax.h"

namespace fgemm {

using fstream::F4;
using fstream::IoWord;
using fstream::LANES;
using fstream::PORTS;
using fstream::WPort;
using fstream16::Cap;
using fstream16::EROWS;
using fstream16::EW;
using fstream16::EWord;
using fstream16::Fifo16;
using fstream16::M_MAX;
using fstream16::NBX;
using fstream16::NTT;
using fstream16::TB;
using fstream16::U43;

constexpr int CK = 64;           // k per staging chunk
constexpr int UW = CK / 8;       // io words per (token, chunk): one 128-byte unit
constexpr int DQL = 4;           // dequantizer lanes (E-1)
constexpr int DQS = EW / DQL;    // clocks per emit word
constexpr int YU = LANES / F4;   // io words per (token, group) of Y: 8

// ---------------------------------------------------------------- 16-bit lanes of an io word
#ifdef __VITIS_HLS__
static inline uint16_t h16(const IoWord& w, int j) {
#pragma HLS INLINE
  return (uint16_t)w.range(16 * j + 15, 16 * j);
}
static inline void set16(IoWord& w, int j, uint16_t v) {
#pragma HLS INLINE
  w.range(16 * j + 15, 16 * j) = v;
}
static inline IoWord zero_word() {
#pragma HLS INLINE
  return IoWord(0);
}
static inline IoWord ones_word() {  // four 1.0f
#pragma HLS INLINE
  IoWord w;
  for (int j = 0; j < F4; j++) w.range(32 * j + 31, 32 * j) = ctr::ONE_BITS;
  return w;
}
static inline float fadd_ep(float a, float b) {
#pragma HLS INLINE
  return a + b;  // FP32 adder core (denormals flush to zero)
}
template <class W>
static inline IoWord to_io(const W& w) {
#pragma HLS INLINE
  return (IoWord)w;
}
template <class W>
static inline W from_io(const IoWord& w) {
#pragma HLS INLINE
  return (W)w;
}
#else
static inline uint16_t h16(const IoWord& w, int j) {
  uint16_t v;
  memcpy(&v, (const char*)&w + 2 * j, 2);
  return v;
}
static inline void set16(IoWord& w, int j, uint16_t v) { memcpy((char*)&w + 2 * j, &v, 2); }
static inline IoWord zero_word() {
  IoWord w;
  memset(&w, 0, sizeof w);
  return w;
}
static inline IoWord ones_word() {
  IoWord w;
  for (int j = 0; j < F4; j++) w.v[j] = 1.0f;
  return w;
}
static inline float fadd_ep(float a, float b) { return ctr::ref::fadd_hw(a, b); }
template <class W>
static inline IoWord to_io(const W& w) {
  static_assert(sizeof(W) == 16, "io words are 128 bits");
  IoWord r;
  memcpy(&r, &w, 16);
  return r;
}
template <class W>
static inline W from_io(const IoWord& w) {
  static_assert(sizeof(W) == 16, "io words are 128 bits");
  W r;
  memcpy(&r, &w, 16);
  return r;
}
#endif

// ---------------------------------------------------------------- one item's addresses and sizes (64-bit)
struct Item {
  uint64_t w[PORTS];       // word index of port p's array
  uint64_t xa, ya, da;     // byte addresses: X row 0, Y row 0, addend row 0
  uint64_t ea, fa, ga;     // s_row, s_tok, bias
  uint64_t xp, yp, dp;     // pitches
  uint64_t yR, yP1, dR, dP1;  // row groups of Y and of the addend (F_ACC: C's), R = 0: none
  int N, K, groups, nblk, ntiles, nch;
  bool bias, addd;
  // emit_amax
  int asg;           // producer: groups per absmax segment (0 = no absmax output)
  uint64_t ha, hp;   // slot H of this item, bytes between absmax parts
  int xq;            // consumer: absmax parts at F (0 = int16 X rows, the 1.0 GEMM)
  uint64_t fpp;      // F pitch: bytes between parts
  int shift;         // consumer: s_tok = s 2^p4
};

// rows per tile that hold tokens n < N
static inline int valid_rows(int N, int t) {
#pragma HLS INLINE
  const int rest = N - t * NTT;
  return rest < NTT ? rest : NTT;
}

// Row-group address walker: row t at base + (t / R) P1 + (t % R) pitch, advanced one row at a time (no divider).
struct RowWalk {
  uint64_t grp, row;  // byte offset of the current row group, of the row inside it
  uint64_t r;         // t % R
  void start(uint64_t t0, uint64_t R, uint64_t P1, uint64_t pitch) {
#pragma HLS INLINE
    if (R == 0) {
      grp = 0;
      row = t0 * pitch;
      r = 0;
    } else {
      grp = (t0 / R) * P1;
      r = t0 % R;
      row = r * pitch;
    }
  }
  void next(uint64_t R, uint64_t P1, uint64_t pitch) {
#pragma HLS INLINE
    if (R != 0 && r + 1 == R) {
      r = 0;
      row = 0;
      grp += P1;
    } else {
      r++;
      row += pitch;
    }
  }
  uint64_t off() const {
#pragma HLS INLINE
    return grp + row;
  }
};

// ---------------------------------------------------------------- process 1: weights
static void load_w(const WPort* w0, const WPort* w1, const WPort* w2, const WPort* w3, const Item it, Fifo16<WPort>& s0,
                   Fifo16<WPort>& s1, Fifo16<WPort>& s2, Fifo16<WPort>& s3) {
  const uint64_t words = (uint64_t)it.groups * it.K;
tiles_w:
  for (int t = 0; t < it.ntiles; t++) {
  load_w:
    for (uint64_t i = 0; i < words; i++) {
#pragma HLS PIPELINE II = 1
#pragma HLS LOOP_TRIPCOUNT min = 256 max = 1048576
      s0.write(w0[it.w[0] + i]);
      s1.write(w1[it.w[1] + i]);
      s2.write(w2[it.w[2] + i]);
      s3.write(w3[it.w[3] + i]);
    }
  }
}

// ---------------------------------------------------------------- process 2: every io read
// HLS allows one reading process per bus bundle in a DATAFLOW region (HLS 200-1013), so this process makes every io
// read of the item, in an order that cannot deadlock and keeps the next tile's X ahead of the MACs:
//   s_tok(0), X(0) (compute16 needs it before its first MAC), s_row, bias, then per tile t:
//   s_tok(t) (t >= 1), and per group g of tile t: the addend rows of (t, g) (F_ADD_D / F_ACC), then the g-th of G
//   slices of X(t + 1). The slices are cut by credit counting (units * G against (g + 1) * units of the tile), no
//   divider. Consumers: the transposer (X: compute16 takes X(t + 1) while tile t computes), the dequantizer (D(t, g)
//   when group g of tile t comes out). Neither waits on a later item of this order, so no cycle.
struct XGen {  // the X unit walk of one item: unit = 8 words (64 k) of one token row; tokens n >= N read row 0
  int a, c, n0;
  uint64_t row, blk_row0;
  int bt;  // block of the tile (emit_amax: the loader's scale bank row is bt * TB + a)
};
static inline void x_next(const Item& it, XGen& x) {
#pragma HLS INLINE
  if (x.a == TB - 1) {
    x.a = 0;
    if (x.c == it.nch - 1) {
      x.c = 0;
      x.blk_row0 += (uint64_t)TB * it.xp;
      x.n0 += TB;
      x.bt = (x.bt + 1) & (NBX - 1);
    } else {
      x.c++;
    }
    x.row = x.blk_row0;
  } else {
    x.a++;
    x.row += it.xp;
  }
}
template <class W>
static inline void x_unit(const W* io, const Item& it, XGen& x, Fifo16<IoWord>& xr) {
#pragma HLS INLINE
  const bool live = x.n0 + x.a < it.N;
  const uint64_t base = ((live ? x.row : it.xa) + (uint64_t)x.c * (CK * 2)) >> 4;
  for (int w = 0; w < UW; w++) {
#pragma HLS UNROLL
    const IoWord v = to_io(io[base + w]);
    xr.write(live ? v : zero_word());
  }
  x_next(it, x);
}

// ---- emit_amax consumer: FP32 X rows quantized on load (P_XQ)
// The quantizer state of the 64 rows of a tile in two banks (tile parity): load_io fills tile t + 1's bank before
// it reads X(t + 1), and tile 0's before X(0). stk holds the s_tok words of the bank's tile.
typedef famx::XScale XBank[2][NTT];
typedef IoWord SBank[2][NTT / F4];
// Tile t's bank from the absmax parts at F: a = max over the parts (exact), then one row a clock through s, the
// divider and the stored scale (emit_amax.h xscale: the row unit's path).
template <class W>
static inline void xq_scales(const W* io, const Item& it, int t, int bank, XBank& rsb, SBank& stk) {
#pragma HLS INLINE
  const uint64_t f_words = (uint64_t)ctr::pad4((uint32_t)it.N) / F4;
  famx::abits am[NTT / F4][F4];
#pragma HLS ARRAY_PARTITION variable = am complete dim = 2
#pragma HLS BIND_STORAGE variable = am type = ram_2p impl = lutram
  uint64_t pw = it.fa >> 4;  // word index of part j
  const uint64_t t0 = (uint64_t)t * (NTT / F4);
  int j = 0, w = 0;
xq_am:
  for (int i = 0; i < it.xq * (NTT / F4); i++) {
#pragma HLS PIPELINE II = 1
#pragma HLS DEPENDENCE variable = am inter true distance = 16  // word w again after the other 15 words
#pragma HLS LOOP_TRIPCOUNT min = 16 max = 1024
    const uint64_t wi = t0 + (uint64_t)w;
    const IoWord v = wi < f_words ? to_io(io[pw + wi]) : zero_word();
    for (int l = 0; l < F4; l++) {
#pragma HLS UNROLL
      const famx::abits a = famx::abits(famx::lane_bits(v, l) & 0x7FFFFFFFu);
      am[w][l] = j == 0 ? a : famx::amax2(am[w][l], a);
    }
    if (w == NTT / F4 - 1) {
      w = 0;
      j++;
      pw += it.fpp >> 4;
    } else {
      w++;
    }
  }
  ap_uint<32> sv[F4];  // the stored scales of rows 4 w .. 4 w + 3 (constant lanes: no 128-bit shifter)
#pragma HLS ARRAY_PARTITION variable = sv complete
#if AMX_RECIP == 0
xq_sc:  // one row a clock: the unrolled divider (25 compare-subtract stages)
  for (int r = 0; r < NTT; r++) {
#pragma HLS PIPELINE II = 1
    ap_uint<32> st;
    rsb[bank][r] = famx::xscale(am[r >> 2][r & 3], st, ap_int<5>(it.shift));
    sv[r & 3] = st;
    if ((r & 3) == 3) {
      IoWord sw = zero_word();
      for (int l = 0; l < F4; l++) {
#pragma HLS UNROLL
        famx::set_lane_bits(sw, l, l == 3 ? (uint32_t)st : (uint32_t)sv[l]);
      }
      stk[bank][r >> 2] = sw;
    }
  }
#else
  // AMX_RECIP engines of quant_int16.h's restoring divider, 1 quotient bit a clock: rows r = g * NE + e take
  // 1 + RECIP_STEPS clocks per group (the row unit's sr stage does the same with 2 engines).
  constexpr int NE = famx::RECIP_ENGINES, NS = 1 + qz::RECIP_STEPS;
  famx::XScale xs[NE];
  qz::RecipState rst[NE];
#pragma HLS ARRAY_PARTITION variable = xs complete
#pragma HLS ARRAY_PARTITION variable = rst complete
  int step = 0, grp = 0;
xq_sc:
  for (int i = 0; i < (NTT / NE) * NS; i++) {
#pragma HLS PIPELINE II = 1
    for (int e = 0; e < NE; e++) {
#pragma HLS UNROLL
      const int r = grp * NE + e;
      if (step == 0) {
        ap_uint<32> st;
        xs[e] = famx::xscale_noR(am[r >> 2][r & 3], st, ap_int<5>(it.shift));
        rst[e] = qz::recip_init(xs[e].S);
        sv[r & 3] = st;
      } else {
        qz::recip_step(rst[e], xs[e].S);
      }
      if (step == NS - 1) {
        famx::XScale o = xs[e];
        o.R = qz::recip_result(rst[e]);
        rsb[bank][r] = o;
      }
    }
    if (step == NS - 1 && ((grp + 1) * NE & 3) == 0) {  // the last row of a word is done: its 4 scales are in sv
      IoWord sw = zero_word();
      for (int l = 0; l < F4; l++) {
#pragma HLS UNROLL
        famx::set_lane_bits(sw, l, (uint32_t)sv[l]);
      }
      stk[bank][((grp + 1) * NE >> 2) - 1] = sw;
    }
    if (step == NS - 1) {
      step = 0;
      grp++;
    } else {
      step++;
    }
  }
#endif
}
// Units of X (x_unit's walk) from FP32 rows until the credit xg reaches thr, AMX_QL values a clock: a live unit reads
// its chunk's kc / 4 words (16 at most, none past the row's K values) and sends 8 int16 words; a unit of a token
// n >= N reads nothing and sends 8 zero words (8 clocks).
template <class W>
static inline void xq_run(const W* io, const Item& it, XGen& x, Fifo16<IoWord>& xr, const XBank& rsb, int bank,
                          uint64_t& xg, uint64_t thr, uint64_t step) {
#pragma HLS INLINE
  const int klast = it.K - CK * (it.nch - 1);
  int w = 0;  // clock of the unit
  bool live = false;
  uint64_t base = 0;
  int kw = 0;  // FP32 words of the chunk
  IoWord v = zero_word();
  ap_uint<16> qb[2 * F4];  // the output word's 8 int16 (constant lanes when it is sent)
#pragma HLS ARRAY_PARTITION variable = qb complete
xq_x:
  while (xg < thr) {
#pragma HLS PIPELINE II = 1
#pragma HLS LOOP_TRIPCOUNT min = 0 max = 65536
    if (w == 0) {
      live = x.n0 + x.a < it.N;
      base = (x.row + (uint64_t)x.c * (CK * 4)) >> 4;
      kw = (x.c == it.nch - 1 ? klast : CK) / F4;
    }
    // control first (no data in the recurrence w -> live -> last -> w), then the datapath on every clock (a dead
    // unit quantizes a stale word and sends zeros), then one write site, so every xr write has the same latency
    const int wd = w / famx::QIT, ph = w % famx::QIT;  // FP32 word of the chunk, lane group
    const bool last = live ? w == 2 * UW * famx::QIT - 1 : w == UW - 1;
    const bool wr = live ? (wd & 1) && ph == famx::QIT - 1 : true;
    if (live && ph == 0) v = wd < kw ? to_io(io[base + (uint64_t)wd]) : zero_word();
    const famx::XScale rs = rsb[bank][x.bt * TB + x.a];
    ap_uint<16> qn[famx::QL];
    for (int l = 0; l < famx::QL; l++) {
#pragma HLS UNROLL
      const int lane = ph * famx::QL + l;
      qn[l] = ap_uint<16>(famx::quant_elem_fab(qz::fbits_t(famx::lane_bits(v, lane)), rs));
      qb[(wd & 1) * F4 + lane] = qn[l];
    }
    IoWord o = zero_word();
    for (int j = 0; j < 2 * F4; j++) {
#pragma HLS UNROLL
      // this clock's lanes straight from the quantizer, the others from qb
      const bool now = j >= F4 + ph * famx::QL;
      set16(o, j, (uint16_t)(now ? qn[(j - F4 - ph * famx::QL) & (famx::QL - 1)] : qb[j]));
    }
    if (wr) xr.write(live ? o : zero_word());
    if (last) {
      w = 0;
      x_next(it, x);
      xg += step;
    } else {
      w++;
    }
  }
}
template <class W>
static void load_io(const W* io, const Item it, Fifo16<IoWord>& xr, Fifo16<IoWord>& stok_s, Fifo16<IoWord>& srow_s,
                    Fifo16<IoWord>& bias_s, Fifo16<IoWord>& ds) {
  const uint64_t f_words = (uint64_t)ctr::pad4((uint32_t)it.N) / F4;  // s_tok words the slot holds
  XGen x;
  x.a = 0;
  x.c = 0;
  x.n0 = 0;
  x.row = it.xa;
  x.blk_row0 = it.xa;
  x.bt = 0;
  const int G = it.groups;
  XBank rsb;  // emit_amax consumer (it.xq != 0): quantizer state and s_tok words of tiles t, t + 1
#pragma HLS BIND_STORAGE variable = rsb type = ram_2p impl = bram
  SBank stk;
#pragma HLS ARRAY_PARTITION variable = stk complete dim = 1
#pragma HLS BIND_STORAGE variable = stk type = ram_2p impl = lutram
  // One pass t = -1 .. ntiles - 1 (t = -1: the prologue, X(0) as one credit run of step 1), so that every loop, and
  // the emit_amax quantizer and divider, have one call site each. The io read order is the 1.0 order: s_tok(0),
  // X(0), s_row, bias, then per tile t: s_tok(t) (t >= 1), per group g: D(t, g), slice g of X(t + 1). With P_XQ the
  // absmax parts of tile t + 1 come first in iteration t (the s_tok words then come from the bank, on chip).
  const int units0 = fstream16::blocks_of_tile(it.nblk, 0) * it.nch * TB;
tiles_io:
  for (int t = -1; t < it.ntiles; t++) {
#pragma HLS LOOP_TRIPCOUNT min = 2 max = 1025
    if (it.xq && t + 1 < it.ntiles) xq_scales(io, it, t + 1, (t + 1) & 1, rsb, stk);
    if (t != 0) {  // s_tok of tile ts (t = -1: tile 0)
      const int ts = t < 0 ? 0 : t;
    stok_t:
      for (int w = 0; w < NTT / F4; w++) {
#pragma HLS PIPELINE II = 1
        const uint64_t wi = (uint64_t)ts * (NTT / F4) + w;
        stok_s.write(it.xq ? stk[ts & 1][w] : wi < f_words ? to_io(io[(it.fa >> 4) + wi]) : ones_word());
      }
    }
    const bool pro = t < 0;
    const int nv = pro ? 0 : valid_rows(it.N, t);
    const int unext = pro ? units0 : t + 1 < it.ntiles ? fstream16::blocks_of_tile(it.nblk, t + 1) * it.nch * TB : 0;
    const uint64_t step = pro ? 1 : (uint64_t)G;
    uint64_t thr = 0, xg = 0;  // credit: (g + 1) * unext against units emitted * step
    RowWalk rw0;
    rw0.start(pro ? 0 : (uint64_t)t * NTT, it.dR, it.dP1, it.dp);
  groups_io:
    for (int g = 0; g < (pro ? 1 : G); g++) {
#pragma HLS LOOP_TRIPCOUNT min = 1 max = 256
      if (it.addd && !pro) {
        RowWalk rw = rw0;
      load_dr:
        for (int i = 0; i < nv; i++) {
#pragma HLS PIPELINE II = UW
#pragma HLS LOOP_TRIPCOUNT min = 1 max = 64
          const uint64_t base = (it.da + rw.off() + (uint64_t)g * (LANES * 4)) >> 4;
          for (int w = 0; w < YU; w++) {
#pragma HLS UNROLL
            ds.write(to_io(io[base + w]));
          }
          rw.next(it.dR, it.dP1, it.dp);
        }
      }
      thr += (uint64_t)unext;
      if (it.xq) {
        xq_run(io, it, x, xr, rsb, (t + 1) & 1, xg, thr, step);
      } else {
      load_xs:
        while (xg < thr) {
#pragma HLS PIPELINE II = UW
#pragma HLS LOOP_TRIPCOUNT min = 0 max = 1024
          x_unit(io, it, x, xr);
          xg += step;
        }
      }
    }
    if (pro) {
    load_srow:
      for (int i = 0; i < G * (LANES / F4); i++) {
#pragma HLS PIPELINE II = 1
        srow_s.write(to_io(io[(it.ea >> 4) + i]));
      }
      if (it.bias) {
      load_bias:
        for (int i = 0; i < G * (LANES / F4); i++) {
#pragma HLS PIPELINE II = 1
          bias_s.write(to_io(io[(it.ga >> 4) + i]));
        }
      }
    }
  }
}

// ---------------------------------------------------------------- process 3: rows -> compute16's X words
// In: per (block, chunk), 32 tokens x 8 words (word w = k 8w..8w+7 of the chunk, lane = k % 8). Out: per
// (block, chunk), for k < kc, q < 4: the word of tokens 8q..8q+7 at k (lane j = token 8q + j), as the per-call
// xmem image had them. Staging bank j holds tokens with a % 8 == j: one write and one 8-bank read per clock.
constexpr int XSETTLE = 4;  // clocks between a half's last write and its first read (pipeline distance)
#ifdef __VITIS_HLS__
typedef ap_uint<2> occ_t;  // 0..2 halves
#else
typedef uint8_t occ_t;
#endif
// The read side keeps the word it offers in an output register (obuf): a word is loaded from the staging (LUTRAM
// read + lane select) whenever obuf is free or being taken this clock, so no path runs from the staging through
// the lane select into the FIFO handshake (csynth int16seq v1: 4.95 ns; the FIFO's full flag now only enables
// the register).
static void xpose(Fifo16<IoWord>& xr, Fifo16<IoWord>& xs, const Item it) {
  IoWord stage[8][2 * 32];  // [token % 8][half * 32 + (token / 8) * 8 + word]
#pragma HLS ARRAY_PARTITION variable = stage complete dim = 1
#pragma HLS BIND_STORAGE variable = stage type = ram_s2p impl = lutram
  const int halves_total = it.nblk * it.nch;
  const int klast = it.K - CK * (it.nch - 1);  // k of the last chunk of a block
  // write side
  int wh = 0, wa = 0, ww = 0, wdone = 0;  // half, token, word, halves written
  bool wmore = halves_total > 0;           // wdone < halves_total
  // read side: the load pointer (half, k, q, chunk of the block) and the halves fully loaded into obuf
  int rh = 0, rk = 0, rq = 0, rc = 0, rdone = 0;
  bool ov = false;  // obuf holds a word not yet taken by xs
  IoWord obuf = zero_word();
  int sent = 0;  // halves whose last word xs has taken
  bool last_in_obuf = false;  // obuf holds the last word of a half
  bool wd_dl[XSETTLE], rd_dl[XSETTLE];  // half-written / half-loaded events, delayed
#pragma HLS ARRAY_PARTITION variable = wd_dl complete
#pragma HLS ARRAY_PARTITION variable = rd_dl complete
  for (int i = 0; i < XSETTLE; i++) {
#pragma HLS UNROLL
    wd_dl[i] = false;
    rd_dl[i] = false;
  }
  // 2-bit occupancy counters instead of differences of the half counters (csynth int16seq v2: the 32-bit
  // wdone - rseen compare was the 3.76 ns path): halves written and not yet loaded, as each side sees them
  occ_t wbusy = 0;  // write side: halves written (or being written) that the read side has not loaded
  occ_t ravail = 0;  // read side: halves written (seen XSETTLE clocks late) and not yet loaded
xpose_main:
  while (true) {
#pragma HLS PIPELINE II = 1
#pragma HLS DEPENDENCE variable = stage inter false
#pragma HLS DEPENDENCE variable = stage intra false
#pragma HLS LOOP_TRIPCOUNT min = 256 max = 1048576
    const bool fin = sent == halves_total;  // exit test from the registered state (taken at the end)
    // read side, output: the registered word
    const bool taken = ov && xs.write_nb(obuf);
    if (taken && last_in_obuf) sent++;
    // read side, load: the next word into obuf while obuf is free (or taken now) and its half is written
    const int kc = rc == it.nch - 1 ? klast : CK;
    bool rfin = false;
    if ((!ov || taken) && ravail != 0) {
      const int addr = rh * 32 + rq * 8 + (rk >> 3);
      IoWord o;
      for (int j = 0; j < 8; j++) {
#pragma HLS UNROLL
        set16(o, j, h16(stage[j][addr], rk & 7));
      }
      obuf = o;
      ov = true;
      last_in_obuf = rq == 3 && rk == kc - 1;
      if (rq == 3) {
        rq = 0;
        if (rk == kc - 1) {
          rk = 0;
          rfin = true;
          rh ^= 1;
          rc = rc == it.nch - 1 ? 0 : rc + 1;
        } else {
          rk++;
        }
      } else {
        rq++;
      }
    } else if (taken) {
      ov = false;
    }
    // write side: one input word into half wh while it is free (at most 2 halves written and not loaded)
    bool wfin = false;
    if (wmore && wbusy != 2) {
      IoWord v;
      if (xr.read_nb(v)) {
        stage[wa & 7][wh * 32 + (wa >> 3) * 8 + ww] = v;
        if (ww == UW - 1) {
          ww = 0;
          if (wa == TB - 1) {
            wa = 0;
            wfin = true;
            wh ^= 1;
          } else {
            wa++;
          }
        } else {
          ww++;
        }
      }
    }
    if (wfin) {
      wmore = wdone + 1 < halves_total;
      wdone++;
    }
    if (rfin) rdone++;
    const bool wseen_ev = wd_dl[XSETTLE - 1], rseen_ev = rd_dl[XSETTLE - 1];
    if (wfin && !rseen_ev) wbusy++;
    if (!wfin && rseen_ev) wbusy--;
    if (wseen_ev && !rfin) ravail++;
    if (!wseen_ev && rfin) ravail--;
    for (int i = XSETTLE - 1; i > 0; i--) {
#pragma HLS UNROLL
      wd_dl[i] = wd_dl[i - 1];
      rd_dl[i] = rd_dl[i - 1];
    }
    wd_dl[0] = wfin;
    rd_dl[0] = rfin;
    if (fin) break;
  }
}

// ---------------------------------------------------------------- process 6: block sums -> outputs (4 lanes)
static void dequant_ep(Fifo16<IoWord>& srow_s, Fifo16<IoWord>& bias_s, Fifo16<IoWord>& stok_s,
                       Fifo16<EWord>& es, Fifo16<IoWord>& ds, Fifo16<IoWord>& ys, const Item it) {
  float srow[M_MAX], bsv[M_MAX];
#pragma HLS ARRAY_PARTITION variable = srow cyclic factor = 4
#pragma HLS ARRAY_PARTITION variable = bsv cyclic factor = 4
  float stok[NTT];
  Cap prev[EROWS * DQS][DQL];  // [row * 4 + quarter][lane]
#pragma HLS ARRAY_PARTITION variable = prev complete dim = 2
#pragma HLS BIND_STORAGE variable = prev type = ram_2p impl = lutram
prev_zero:
  for (int r = 0; r < EROWS * DQS; r++) {
#pragma HLS PIPELINE II = 1
    for (int j = 0; j < DQL; j++) {
#pragma HLS UNROLL
      prev[r][j] = 0;
    }
  }
srow_in:
  for (int i = 0; i < it.groups * (LANES / F4); i++) {
#pragma HLS PIPELINE II = 1
    const IoWord v = srow_s.read();
    IoWord bw = zero_word();
    if (it.bias) bw = bias_s.read();
    for (int j = 0; j < F4; j++) {
#pragma HLS UNROLL
      srow[F4 * i + j] = fstream::io_lane(v, j);
      bsv[F4 * i + j] = fstream::io_lane(bw, j);
    }
  }
tiles_dq:
  for (int t = 0; t < it.ntiles; t++) {
    const int nbt = fstream16::blocks_of_tile(it.nblk, t);
  stok_in:
    for (int i = 0; i < NTT / F4; i++) {
#pragma HLS PIPELINE II = 1
      const IoWord v = stok_s.read();
      for (int j = 0; j < F4; j++) {
#pragma HLS UNROLL
        stok[F4 * i + j] = fstream::io_lane(v, j);
      }
    }
    int g = 0, b = 0, r = 0, q = 0;
    EWord cw = EWord();
  dq:
    for (int itr = 0; itr < it.groups * nbt * EROWS * DQS; itr++) {
#pragma HLS PIPELINE II = 1
#pragma HLS DEPENDENCE variable = prev inter false
#pragma HLS LOOP_TRIPCOUNT min = 256 max = 1048576
      if (q == 0) cw = es.read();
      const int tok = b * TB + (r >> 1);
      const bool valid = t * NTT + tok < it.N;
      const float st = stok[tok];
      IoWord dv = zero_word();
      if (it.addd && valid) dv = ds.read();
      IoWord o;
      for (int j = 0; j < DQL; j++) {
#pragma HLS UNROLL
        const Cap c = fstream16::ew_get(cw, j);  // lanes 4q..4q+3: the word shifts down by 4 values per clock
        const U43 d = fstream16::cap_diff(c, prev[r * DQS + q][j]);
        prev[r * DQS + q][j] = c;
        const int m = g * LANES + (r & 1) * EW + DQL * q + j;
        float y = fstream16::fmul_dq(fstream16::fmul_dq(fstream16::i43_to_f32(d), srow[m]), st);
        if (it.bias) y = fadd_ep(y, bsv[m]);
        if (it.addd) y = fadd_ep(y, fstream::io_lane(dv, j));
        fstream::io_set(o, j, y);
      }
      if (valid) ys.write(o);
      cw = fstream16::ew_shift4(cw);
      if (q == DQS - 1) {
        q = 0;
        if (r == EROWS - 1) {
          r = 0;
          if (b == nbt - 1) {
            b = 0;
            g++;
          } else {
            b++;
          }
        } else {
          r++;
        }
      } else {
        q++;
      }
    }
  }
}

// ---------------------------------------------------------------- process 7: row-major Y
// One io word a clock (the 1.0 loop wrote 8-word units at II = 8). emit_amax (it.asg != 0): the absmax of every
// (row, segment) over the bits written, as FP32 bits. After a row's unit in a segment's last group its value goes
// into lane i % 4 of pk, and every 4 rows (and after row nv - 1) pk is written to slot H in an extra clock.
template <class W>
static void store(Fifo16<IoWord>& ys, W* io, const Item it) {
  famx::abits amem[NTT];  // running absmax of the tile's rows over the groups of the current segment
#pragma HLS BIND_STORAGE variable = amem type = ram_2p impl = lutram
  const bool amx = it.asg != 0;
  const ap_uint<15> R4 = ap_uint<15>(it.yR >> 2);  // absmax words per C row group (validate: R % 4 == 0)
  const ap_uint<40> ha = ap_uint<40>(it.ha), hp = ap_uint<40>(it.hp);
  famx::AWalk aw;  // the item's absmax word walk: continues across tiles
  aw.gb = 0;
  aw.row = 0;
  aw.r = 0;
tiles_st:
  for (int t = 0; t < it.ntiles; t++) {
    const int nv = valid_rows(it.N, t);
    RowWalk rw0;
    rw0.start((uint64_t)t * NTT, it.yR, it.yP1, it.yp);
    RowWalk rw = rw0;
    const famx::AWalk aw0 = aw;  // the tile's first absmax word
    famx::AWalk awx = aw;        // the current segment's next absmax word
    ap_uint<40> hs = ha;         // H + segment * hp (R = 0)
    int g = 0, i = 0, w = 0, gs = 0;
    uint64_t base = 0;
    famx::abits run = 0;
    famx::abits pk[F4];  // absmax of rows 4 w .. 4 w + 3 (constant lanes: no 128-bit shifter)
#pragma HLS ARRAY_PARTITION variable = pk complete
    for (int l = 0; l < F4; l++) {
#pragma HLS UNROLL
      pk[l] = 0;
    }
    bool apend = false, afin = false;  // an absmax word is due in this clock; it is the segment's last
  store_y:
    while (true) {
#pragma HLS PIPELINE II = 1
#pragma HLS DEPENDENCE variable = amem inter true distance = 4  // one row a unit of >= 4 words (YU; emit_act yu = 4)
#pragma HLS LOOP_TRIPCOUNT min = 8 max = 131072
      bool done = false;
      uint64_t wa;
      IoWord wv;
      if (apend) {
        wa = (uint64_t)((hs + awx.gb + awx.row) >> 4);
        wv = zero_word();
        for (int l = 0; l < F4; l++) {
#pragma HLS UNROLL
          famx::set_lane_bits(wv, l, (uint32_t)pk[l]);
          pk[l] = 0;
        }
        apend = false;
        famx::aw_next(awx, R4, hp);
        if (afin) {
          if (g == it.groups) {
            aw = awx;  // the next tile starts 16 words on (only the last tile holds fewer than 64 rows)
            done = true;
          } else {
            awx = aw0;
            hs += hp;
          }
        }
      } else {
        if (w == 0) base = (it.ya + rw.off() + (uint64_t)g * (LANES * 4)) >> 4;
        wv = ys.read();
        wa = base + (uint64_t)w;
        const famx::abits m4 = famx::word_amax(wv);
        const famx::abits r = w == 0 ? m4 : famx::amax2(run, m4);
        run = r;
        if (w == YU - 1) {
          w = 0;
          if (amx) {
            const famx::abits a = gs == 0 ? r : famx::amax2(r, amem[i]);
            if (gs == it.asg - 1) {
              pk[i & 3] = a;
              if ((i & 3) == 3 || i == nv - 1) {
                apend = true;
                afin = i == nv - 1;
              }
            } else {
              amem[i] = a;
            }
          }
          if (i == nv - 1) {
            i = 0;
            g++;
            rw = rw0;
            gs = gs == it.asg - 1 ? 0 : gs + 1;
          } else {
            i++;
            rw.next(it.yR, it.yP1, it.yp);
          }
          done = g == it.groups && !apend;
        } else {
          w++;
        }
      }
      io[wa] = from_io<W>(wv);
      if (done) break;
    }
  }
}

// ---------------------------------------------------------------- one item
template <class WP, class W>
static void gemm_item(const WP* w0, const WP* w1, const WP* w2, const WP* w3, const W* xmem, W* ymem, const Item it) {
#pragma HLS INLINE off
#pragma HLS DATAFLOW
  Fifo16<WPort> s0, s1, s2, s3;
  Fifo16<IoWord> xr, xs, srow_s, stok_s, bias_s, ds, ys;
  Fifo16<EWord> es;
#pragma HLS STREAM variable = s0 depth = fstream16::WFIFO16
#pragma HLS STREAM variable = s1 depth = fstream16::WFIFO16
#pragma HLS STREAM variable = s2 depth = fstream16::WFIFO16
#pragma HLS STREAM variable = s3 depth = fstream16::WFIFO16
#if FSTREAM_NBX > 1
#pragma HLS BIND_STORAGE variable = s0 type = fifo impl = uram
#pragma HLS BIND_STORAGE variable = s1 type = fifo impl = uram
#pragma HLS BIND_STORAGE variable = s2 type = fifo impl = uram
#pragma HLS BIND_STORAGE variable = s3 type = fifo impl = uram
#endif
#pragma HLS STREAM variable = xr depth = 64
#pragma HLS STREAM variable = xs depth = 32
#pragma HLS STREAM variable = srow_s depth = 64
#pragma HLS STREAM variable = bias_s depth = 64
#pragma HLS STREAM variable = stok_s depth = 32
#pragma HLS STREAM variable = es depth = 4
#pragma HLS STREAM variable = ds depth = 64
#pragma HLS STREAM variable = ys depth = 32
#pragma HLS BIND_STORAGE variable = xr type = fifo impl = lutram
#pragma HLS BIND_STORAGE variable = xs type = fifo impl = srl
#pragma HLS BIND_STORAGE variable = srow_s type = fifo impl = srl
#pragma HLS BIND_STORAGE variable = bias_s type = fifo impl = srl
#pragma HLS BIND_STORAGE variable = stok_s type = fifo impl = srl
#pragma HLS BIND_STORAGE variable = es type = fifo impl = srl
#pragma HLS BIND_STORAGE variable = ds type = fifo impl = lutram
#pragma HLS BIND_STORAGE variable = ys type = fifo impl = srl
  load_w(w0, w1, w2, w3, it, s0, s1, s2, s3);
  load_io(xmem, it, xr, stok_s, srow_s, bias_s, ds);
  xpose(xr, xs, it);
  fstream16::compute16(s0, s1, s2, s3, xs, es, it.groups, it.K, it.nblk, it.ntiles);
  dequant_ep(srow_s, bias_s, stok_s, es, ds, ys, it);
  store(ys, ymem, it);
}

// hoff = b * H.stride, kept as a running sum by gemm_unit (no new multiplier)
static inline Item plan_item(const ctr::Cmd& c, uint64_t b, uint64_t hoff) {
#pragma HLS INLINE
  Item it;
  const ctr::Slot &A = c.s[ctr::SLOT_A], &Bw = c.s[ctr::SLOT_B], &C = c.s[ctr::SLOT_C], &D = c.s[ctr::SLOT_D];
  const ctr::Slot &E = c.s[ctr::SLOT_E], &F = c.s[ctr::SLOT_F], &G = c.s[ctr::SLOT_G];
  for (int p = 0; p < PORTS; p++) {
#pragma HLS UNROLL
    it.w[p] = (Bw.addr + (uint64_t)p * Bw.pitch + b * Bw.stride) >> 4;
  }
  it.xa = A.addr + b * A.stride;
  it.xp = A.pitch;
  it.ya = C.addr + b * C.stride;
  it.yp = C.pitch;
  it.yR = c.p[ctr::P_SEGC];
  it.yP1 = c.p[ctr::P_SEGF];
  const bool acc = (c.flags & ctr::F_ACC) != 0;
  it.addd = acc || (c.flags & ctr::F_ADD_D) != 0;
  it.da = acc ? it.ya : D.addr + b * D.stride;
  it.dp = acc ? it.yp : (uint64_t)D.pitch;
  it.dR = acc ? it.yR : 0;
  it.dP1 = acc ? it.yP1 : 0;
  it.ea = E.addr + b * E.stride;
  it.fa = F.addr + b * F.stride;
  it.ga = G.addr + b * G.stride;
  it.bias = (c.flags & ctr::F_BIAS) != 0;
  it.N = (int)c.N;
  it.K = (int)c.K;
  it.groups = (int)(c.M / LANES);
  it.nblk = (int)((c.N + TB - 1) / TB);
  it.ntiles = (it.nblk + NBX - 1) / NBX;
  it.nch = (int)((c.K + CK - 1) / CK);
  const ctr::Slot& H = c.s[ctr::SLOT_H];
  it.asg = (int)c.p[ctr::P_AMX_SG];
  it.ha = H.addr + hoff;
  it.hp = H.pitch;
  it.xq = (int)c.p[ctr::P_XQ];
  it.fpp = F.pitch;
  it.shift = (int)(int32_t)c.p[ctr::P_SHIFT];
  return it;
}

// The unit: one command (validate_hw passed: Mp 32..8192 % 32, K 8..4096 % 8, N, B 1..65535, slots aligned,
// addresses < 2^40). Items one after the other (each a DATAFLOW run; E-7 would overlap them). Returns ctr::ME_OK
// after the last write response of the last item (the store's writes end the region).
template <class WP, class W>
static uint32_t gemm_unit(const ctr::Cmd& c, const WP* hp0, const WP* hp1, const WP* hp2, const WP* hp3,
                          const W* io_rd, W* io_wr) {
#pragma HLS INLINE off
  uint64_t hoff = 0;
items:
  for (uint32_t b = 0; b < c.B; b++) {
#pragma HLS LOOP_TRIPCOUNT min = 1 max = 24
    const Item it = plan_item(c, b, hoff);
    gemm_item(hp0, hp1, hp2, hp3, io_rd, io_wr, it);
    hoff += c.s[ctr::SLOT_H].stride;
  }
  return ctr::ME_OK;
}

}  // namespace fgemm
