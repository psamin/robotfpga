// The GEMM unit of the integrated float_top: the int16 engine (int16_linear.h compute16, unchanged) behind the
// integration contract's record (fpga/kernels/CONTRACT.md 1.1, 2.3, 3.3, 5 and engine changes E-1..E-6, E-8,
// E-10), with phase B emit_act folded in (p6 = P_ACT, fpga/kernels/phaseB/emit_act/INTEGRATION.md). Header-only;
// builds in Vitis HLS 2022.2 and in g++ (the C model: one process after the other; fpga/hls/tsim runs the same
// processes as threads over FIFOs bounded at the pragma depths, the deadlock model).
//
//   y[b][n][m] = ((fl(sum_k X[b][n][k] W[b][m][k]) * s_row[b][m]) * s_tok[b][n]) [+ bias[b][m]] [+ D[b][n][m] | + C]
//   every step one FP32 core operation (round to nearest even, denormals flushed to zero with the sign kept), the
//   sum exact (|sum| < 2^42 because every producer clamps to +-32767, CONTRACT.md 2.1; review R7).
//   p6 = P_ACT: C = act(y): EPI_GELU gelu_tanh(y), EPI_SILU silu(y) (M columns), EPI_SILU_MUL
//   C[n][16 i + c] = silu(y[n][32 i + c]) * y[n][32 i + 16 + c] (M / 2 columns; the packer interleaves the
//   gate|up blob per 16 rows), with the gelu_silu front end's arithmetic (emit_act.h, NSB 10), bit for bit.
//
// Slots (byte addresses, 64-bit, item b adds b * stride):
//   A  X int16 rows: row n at A + n * pitch, K values (K % 8 == 0)                         io read
//   B  weight blob, the engine's tiling: port p's [Mp/32][K] words at B + p * pitch          hp0..hp3
//   C  Y FP32 rows, exactly N rows x Mp columns (EPI_SILU_MUL: Mp / 2); row t at C + (t / R) P1 + (t % R) pitch
//      (R = p2 rows per row group, P1 = p3; R = 0: C + t pitch)                              io write
//   D  addend rows (F_ADD_D, pitch 0 = one row for every n), or C itself (F_ACC, C's addressing)  io read
//   E  s_row FP32 [Mp], F  s_tok FP32 [pad4(N)], G  bias FP32 [Mp] (F_BIAS)                  io read
//
// Processes of one item (one DATAFLOW region):
//   load_w   hp_p -> u_p (p = 0..3)    the group's weights, once per tile (as int16_linear.h load_w16), one process
//                                       per port; w_copy u_p -> s_p (4-deep): compute16 pops the four s_p together
//   load_io  io       -> xr, stok_s, srow_s, bias_s, ds   every io read (one reading process per bundle)
//                       X rows in 8-word units (64 k of one token, a 128-byte burst), tile by tile; tokens n >= N
//                       read row 0 and send zeros (no read outside the item's rows; a row's last unit may read up to
//                       7 words past its K values, inside the pitch or up to 112 bytes past the last row); the
//                       addend rows of (tile t, group g) interleaved with slices of X(t + 1) (E-4)
//   xpose    xr -> xs                   32 tokens x 64 k staging (LUTRAM, ping-pong) -> compute16's X words (8 tokens
//                                       at one k), one word in and one word out per clock (E-2)
//   compute16                           the MAC array (int16_linear.h), unchanged
//   dequant_ep  es + scales + ds -> ys  4 lanes (E-1): i43 -> FP32, * s_row, * s_tok, + bias, + D; rows n < N only
//                                       p6 = P_ACT (emit_act): then GELU / SILU / SILU_MUL on y, 2 values a clock
//   store    ys -> io                   row-major Y, one 128-byte burst per (token, group) (E-3); EPI_SILU_MUL:
//                                       64 bytes (16 output columns per group)
// The dequantizer and the store run 4 FP32 per clock: a block of 1,024 outputs takes 256 clocks, so blocks of
// K < 256 are bound by the store (attention Q.K^T, K = 64), as the contract's time model assumes. With P_ACT the
// dequantizer takes 512 clocks per block (every act GEMM of -12392 has K >= 720: hidden behind the MACs).
//
// No divider and no address multiplier: every row address is walked one row at a time (RowWalk, carried from tile
// to tile), every per-tile count is chosen between a full-tile and a last-tile value that plan_item computes once
// per command with narrow LUT multipliers (mul_fab), and items advance by adding the slots' strides.
//
// FUSED variant only (-DFSTREAM_FUSE=1, contract.h CTR_FUSE): OP_QK_SOFTMAX (phase B, fpga/kernels/phaseB/qk_softmax)
// runs Q.K^T and the softmax of an attention item as one command in the same region. Slots A, B as the GEMM;
// G = s_tok, H = s_row (the GEMM's F, E); C, D, E, F as SOFTMAX (P rows, rank_q, rank_k, P scales). The extra
// processes (qks_tail.h):
//   load_io     + rs: rank_k (once per item) and rank_q (per tile, beside s_tok(t)), F_MASK only (load_lin segments)
//   dequant_ep  writes ss instead of ys (same arithmetic; no bias / D / activation: validate)
//   sbuf        ss -> score buffer (2 tiles, URAM) + row max + visibility -> sxs / smx, a tile at a time
//   smx::compute, smx::divider   the SOFTMAX unit's own processes (softmax_core.h, unchanged)
//   store       eq / rq -> P rows + scale vector (the SOFTMAX writer's pattern) instead of Y
// A GEMM command runs the tail processes with zero iterations and a QK_SOFTMAX command never touches ys. In the LEAN
// variant (default) none of this exists: every FUSED line is inside `#if CTR_FUSE`.
#pragma once
#include "int16_linear.h"
#include "../kernels/contract.h"
#include "../kernels/phaseB/emit_act/emit_act.h"
#if CTR_FUSE
#include "qks_tail.h"
#endif  // CTR_FUSE

// FSTREAM_LUTRAM_CUT (bit mask, timing round 4, default 0 = the LUTRAM bindings): storage bindings of small arrays
// outside the engine moved from LUTRAM to BRAM, to cut their high-fanout LUTRAM address / enable nets (a 128-bit
// LUTRAM bank is ~150 RAM64M8 / RAM32M16 cells on one address net; a BRAM bank is 2 RAMB36). Same latency (1), same
// schedule, same bits. 1: xpose 'stage' (8 x 64 x 128 b); 2: dequant_ep 'prev' (4 x 256 x 43 b); 4: quantize qz_wb
// 'buf' (8 x 8 x 128 b, quant_mode.h); 8: qz_wb 'win' / 'ring' (small: 156 LUTRAM for 8 BRAM18). 7: the three big ones.
#ifndef FSTREAM_LUTRAM_CUT
#define FSTREAM_LUTRAM_CUT 0
#endif
// FSTREAM_DQ_FRP (bit mask, routing round 5, default 0 = the stalling dq pipeline): control fan-out of dequant_ep.
// 1: the dq loop as a free-running pipeline (style = frp): no global stall enable on every pipeline register and FP
// core (the 2.9k-load empty_n / CE nets); HLS stalls only at the loop's input and buffers the outputs. 2: emit_act.h
// h_bits' 15 x 12 fabric product D f as two 15 x 6 products plus a register stage (EA_DF_SPLIT; worst pre-route path
// of the round-4 build). Schedule / control only: the same operations on the same values, the same bits.
#ifndef FSTREAM_DQ_FRP
#define FSTREAM_DQ_FRP 0
#endif
// FSTREAM_DQ2 (default 0 = the 4-lane dequantizer, ys 128 bits): the output path of the output-bound small-K GEMMs
// (attention Q.K^T / P.V, K = 64: 256 outputs per 64 MAC clocks) at two io words a clock out of dequant_ep.
//   dequant_ep  4 more epilogue lanes (lanes 4..7: i43 -> FP32, * s_row, * s_tok; 8 FP32 multipliers): a command
//               without P_ACT, F_BIAS, F_ADD_D / F_ACC (a "dual" command) runs two quarters (8 values, two io
//               words) per dq iteration, half the iterations; every other command runs as before (lanes 0..3, one
//               quarter per iteration, P_ACT two). The same operations on the same values: the same bits.
//   ys          256 bits (YPair: two io words of one Y row, in row order), 64 deep (128 words): the dequantizer runs
//               ahead of the store, so its per-tile restart (stok_in + the dq pipeline's fill) no longer starves it
//   store       reads YW / 2 pairs per (token, group) and writes the same YW-beat bursts at 1 beat a clock, all
//               tiles of an item in one pipelined loop (no per-tile drain of the write pipeline)
// Then the io write port (16 B / clock) and its write-response round trip bound these GEMMs. Needs the LEAN
// variant and FSTREAM_URAM_REBIND = 0 (s_row: 8 values a clock from 8 cyclic banks).
#ifndef FSTREAM_DQ2
#define FSTREAM_DQ2 0
#endif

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
constexpr int SW = NTT / F4;     // s_tok words per tile: 16
#if FSTREAM_DQ2
#if CTR_FUSE
#error "FSTREAM_DQ2: the LEAN variant only (the FUSED score path writes ss one word a clock)"
#endif
#if defined(FSTREAM_URAM_REBIND) && FSTREAM_URAM_REBIND >= 1
#error "FSTREAM_DQ2 reads 8 s_row values a clock (8 cyclic banks): needs FSTREAM_URAM_REBIND=0"
#endif
constexpr int DQL2 = 2 * DQL;  // dequantizer lanes with FSTREAM_DQ2
struct YPair {                 // two io words of one Y row (columns 8p..8p+3, 8p+4..8p+7 of a group): ys
  IoWord w0, w1;
};
#endif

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
// a * b in LUTs: both operands fit WA / WB bits (validate_hw bounds), once per command, off every loop
template <int WA, int WB>
static inline uint32_t mul_fab(uint32_t a, uint32_t b) {
#pragma HLS INLINE
  const ap_uint<WA> x = a;
  const ap_uint<WB> y = b;
  const ap_uint<WA + WB> p = x * y;
#pragma HLS BIND_OP variable = p op = mul impl = fabric
  return (uint32_t)p;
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
template <int WA, int WB>
static inline uint32_t mul_fab(uint32_t a, uint32_t b) {
  if (a >= (1u << WA) || b >= (1u << WB)) abort();  // the operand widths the hardware multiplier has
  return a * b;
}
#endif

// A pipeline register (timing round 2): one clock of latency in hardware, as its own INLINE-off module of latency 1
// (the recipe of nr_reg / hls::reg; ap_wait() orders only side effects and need not split pure logic), the
// identity in C. Every call site is one register stage of the value's width.
template <class T>
static T g_reg(T d) {
#pragma HLS PIPELINE II = 1
#pragma HLS LATENCY min = 1 max = 1
#pragma HLS INLINE off
  return d;
}

// g_reg of an FP32 value: through its bits (a call that returns its scalar argument unchanged is folded away before
// HLS sees it; a class type such as ap_uint keeps the module)
#ifdef __VITIS_HLS__
static inline float f_reg(float x) {
#pragma HLS INLINE
  uint32_t u;
  memcpy(&u, &x, 4);
  const uint32_t v = (uint32_t)g_reg(ap_uint<32>(u));
  float y;
  memcpy(&y, &v, 4);
  return y;
}
#else
static inline float f_reg(float x) { return x; }
#endif

// fstream16::i43_to_f32 (43-bit two's complement -> FP32, round to nearest even) with the same operations in the
// same order, cut by four register stages (csynth at 4.0 ns: the 6-stage normalizer and the rounding chained
// into 3.3 .. 3.6 ns states of the dq pipeline). tb_gemm checks it against i43_to_f32 on random and edge values.
struct I43N {
  U43 nrm;      // |d| shifted so far
  uint32_t lz;  // leading-zero count so far
  bool neg;
};
struct I43R {
  uint32_t sig, msb;
  bool up, neg, nz;
};
static inline void i43_shift(I43N& a, int st) {
#pragma HLS INLINE
  const int sh = 1 << st;
  if ((a.nrm >> (fstream16::CW - sh)) == 0) {
#ifdef __VITIS_HLS__
    a.nrm = a.nrm << sh;
#else
    a.nrm = (a.nrm << sh) & ((1ULL << fstream16::CW) - 1);
#endif
    a.lz |= (uint32_t)sh;
  }
}
static inline float i43_to_f32_r(const U43& d) {
#pragma HLS INLINE
  constexpr int CW = fstream16::CW;
  I43N a;
  a.neg = (d >> (CW - 1)) & 1;
#ifdef __VITIS_HLS__
  a.nrm = a.neg ? (U43)(-d) : d;  // |d| <= 2^42 fits 43 unsigned bits
#else
  a.nrm = (a.neg ? (U43)(0 - d) : d) & ((1ULL << CW) - 1);
#endif
  a.lz = 0;
  a = g_reg(a);
  i43_shift(a, 5);
  i43_shift(a, 4);
  a = g_reg(a);
  i43_shift(a, 3);
  i43_shift(a, 2);
  a = g_reg(a);
  i43_shift(a, 1);
  i43_shift(a, 0);
  // the normalized value is 0 exactly when |d| is (the shifts move a leading one to bit 42 and never drop it)
  I43R b;
  b.nz = a.nrm != 0;
  b.neg = a.neg;
  b.msb = (uint32_t)(CW - 1) - a.lz;                        // position of the leading one (|d| != 0)
  b.sig = (uint32_t)(a.nrm >> (CW - 24));                   // 24 bits with the leading one
  const uint32_t rem = (uint32_t)(a.nrm & ((1u << (CW - 24)) - 1));  // 19 dropped bits
  const uint32_t half = 1u << (CW - 25);
  b.up = rem > half || (rem == half && (b.sig & 1));
  b = g_reg(b);
  const uint32_t r = b.sig + (b.up ? 1u : 0u);  // 2^24 after a carry out of an all-ones significand
  const uint32_t carry = r >> 24;
  const uint32_t e = b.msb + 127u + carry;
  const uint32_t frac = (carry ? (r >> 1) : r) & 0x7FFFFFu;
  uint32_t out = !b.nz ? 0u : (((b.neg ? 1u : 0u) << 31) | (e << 23) | frac);
  float f;
  memcpy(&f, &out, sizeof f);
  return f;
}

// ---------------------------------------------------------------- one item's addresses and sizes (64-bit)
struct Item {
  uint64_t w[PORTS];       // word index of port p's array
  uint64_t xa, ya, da;     // byte addresses: X row 0, Y row 0, addend row 0
  uint64_t ea, fa, ga;     // s_row, s_tok, bias
  uint64_t xp, yp, dp;     // pitches
  uint64_t yP1, dP1;       // row group pitches of Y and of the addend (F_ACC: C's)
  uint32_t yR, dR;         // rows per row group, 0: none
  int N, K, groups, nblk, ntiles, nch;
  bool bias, addd;
  int act;  // p6 = P_ACT: ctr::EPI_* (0 = none)
  int yu;   // io words of Y per (token, group): YU, or YU / 2 for EPI_SILU_MUL
  // per-command counts (plan_item), so no loop multiplies: full tile / last tile
  uint32_t wwords;          // weight words per port per tile: groups * K
  int xhalves;              // X staging halves: nblk * nch
  int ux_full, ux_last;     // X units of a tile: blocks * nch * TB
  int dq_full, dq_last;     // dequantizer iterations of a tile: groups * blocks * EROWS * DQS (x 2 with P_ACT)
  int st_full, st_last;     // store iterations of a tile: groups * valid rows
  int f_last;               // s_tok words of the last tile (1..SW; every other tile SW)
#if CTR_FUSE
  bool qks, mask;           // OP_QK_SOFTMAX, F_MASK (with QK_SOFTMAX)
  uint64_t qa, ka;          // rank_q, rank_k byte addresses (F_MASK)
#endif  // CTR_FUSE
};

// rows per tile that hold tokens n < N
static inline int valid_rows(int N, int t) {
#pragma HLS INLINE
  const int rest = N - t * NTT;
  return rest < NTT ? rest : NTT;
}

// Row-group address walker: row t at (t / R) P1 + (t % R) pitch, advanced one row at a time from row 0 (no
// divider, no multiplier). Tile t + 1 starts where the walk of tile t's NTT rows ends (every tile but the last is
// full), so the walkers carry over from tile to tile.
struct RowWalk {
  uint64_t grp, row;  // byte offset of the current row group, of the row inside it
  uint32_t r;         // t % R (R = 0: t, unused)
  void zero() {
#pragma HLS INLINE
    grp = 0;
    row = 0;
    r = 0;
  }
  void next(uint32_t R, uint64_t P1, uint64_t pitch) {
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

// The store's Y walker (timing round 3): RowWalk with the group wrap decided one row ahead and the row offset kept as
// one sum. The placed 4.0 ns build had rw.r -> r + 1 == R -> the 64-bit grp + P1 add in one clock (14 levels,
// -0.36 ns). Here wrap (the current row is the last of its group) comes from a count-down of the group's remaining
// rows, registered: next() starts both 64-bit adds from registers and only selects. Same offsets as RowWalk:
// off = grp + row, wrap = (R != 0 && t % R == R - 1), rem = R - 1 - t % R (R = 0: rem never reaches 1 within an
// item's N <= 65535 rows, and wrap is gated by R != 0 anyway).
struct YWalk {
  uint64_t grp, off;  // byte offset of the current row group; of the current row (grp + its row offset)
  uint32_t rem;       // rows of the group after the current one
  bool wrap;          // the current row is the last of its group
  void zero(uint32_t Rm1, bool R1) {
#pragma HLS INLINE
    grp = 0;
    off = 0;
    rem = Rm1;
    wrap = R1;
  }
  void next(uint32_t Rm1, bool R1, bool Rnz, uint64_t P1, uint64_t pitch) {
#pragma HLS INLINE
    if (wrap) {
      grp += P1;
      off = grp;
      rem = Rm1;
      wrap = R1;
    } else {
      off += pitch;
      wrap = Rnz && rem == 1;
      rem--;
    }
  }
};

// ---------------------------------------------------------------- process 1: weights
// One process per port (timing round 2: one pipeline reading hp0..hp3 together tied each port's RREADY to the other
// three ports' RVALID and FIFOs). One inner loop (one burst stream) per tile, not flattened: the flattened trip
// count was a product (DSPs); a tile restarts the pipeline once (about 10 clocks against >= 256 words).
template <int P, class WP>
static void load_w(const WP* w, const Item it, Fifo16<WPort>& s) {
tiles_w:
  for (int t = 0; t < it.ntiles; t++) {
  load_w:
    for (uint32_t i = 0; i < it.wwords; i++) {
#pragma HLS PIPELINE II = 1
#pragma HLS LOOP_FLATTEN off
#pragma HLS LOOP_TRIPCOUNT min = 256 max = 1048576
      s.write(w[it.w[P] + i]);
    }
  }
}
// The weight FIFO's read side (timing round 2, placed probe I3: compute16 pops s0..s3 together, so s0's dout_vld
// drove the read enables of the s2 / s3 URAMs, fo 56, -0.36 ns): each URAM FIFO is emptied by its own copy loop into
// a 4-deep SRL FIFO, and compute16 pops the four SRL FIFOs. Same words, same order; + 2 clocks of latency.
static void w_copy(Fifo16<WPort>& u, Fifo16<WPort>& s, const Item it) {
tiles_wc:
  for (int t = 0; t < it.ntiles; t++) {
  w_copy:
    for (uint32_t i = 0; i < it.wwords; i++) {
#pragma HLS PIPELINE II = 1
#pragma HLS LOOP_FLATTEN off
#pragma HLS LOOP_TRIPCOUNT min = 256 max = 1048576
      s.write(u.read());
    }
  }
}

// ---------------------------------------------------------------- process 2: every io read
// HLS allows one reading process per bus bundle in a DATAFLOW region (HLS 200-1013), so this process makes every io
// read of the item, in an order that cannot deadlock and keeps the next tile's X ahead of the MACs:
//   s_tok(0), X(0) (compute16 needs it before its first MAC), s_row (all of it), bias (all of it), then per tile t:
//   s_tok(t) (t >= 1), and per group g of tile t: the addend rows of (t, g) (F_ADD_D / F_ACC), then the g-th of G
//   slices of X(t + 1). The slices are cut by credit counting (units * G against (g + 1) * units of the tile), no
//   divider. Consumers: the transposer (X: compute16 takes X(t + 1) while tile t computes), the dequantizer (s_row,
//   then bias, in this order and each in full: Mp / 4 words, more than the FIFOs hold; D(t, g) when group g of tile
//   t comes out). Neither waits on a later item of this order, so no cycle (fpga/hls/tsim checks it threaded).
// Every read is a clean burst: an X unit 8 words, an addend row 8 words (one request per row), s_row / bias one
// stream each, s_tok one 16-word (or the last tile's shorter) burst per tile, then the 1.0 pad without a read.
struct XGen {  // the X unit walk of one item: unit = 8 words (64 k) of one token row; tokens n >= N read row 0
  int a, c, n0;
  uint64_t row, blk_row0;
};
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
  if (x.a == TB - 1) {
    x.a = 0;
    if (x.c == it.nch - 1) {
      x.c = 0;
      x.blk_row0 += (uint64_t)TB * it.xp;
      x.n0 += TB;
    } else {
      x.c++;
    }
    x.row = x.blk_row0;
  } else {
    x.a++;
    x.row += it.xp;
  }
}
// Timing (4.0 ns): one loop over passes t = -1 (the prologue: s_tok(0), X(0)) .. ntiles - 1, and three read sites
// on the io read-data bus and its request OR-tree (was 7): load_lin (every linear read: s_tok, s_row, bias), load_dr
// (addend rows), load_xs (X units). Every per-pass and per-group control value is computed one pass / group ahead
// and carried in a register (p_*, gl), so no compare sits between the state register and a sub-loop's start (the
// placed probe: g < G -> load_dr start -> io RREADY / ARVALID, -0.75 ns).
constexpr int LIN_STOK = 0, LIN_SROW = 1, LIN_BIAS = 2;  // load_lin's destination FIFO
#if CTR_FUSE
// FUSED: QK_SOFTMAX with F_MASK adds rank_k (segment 1 of pass 0, L / 4 words) and rank_q of tile t (the last
// segment of pass t >= 0, the same word range as s_tok(t), then zeros up to SW words) for sbuf, through rs. sbuf reads
// rank_k first, then each tile's rank_q before its scores, so the order rule above holds (tsim checks it threaded).
constexpr int LIN_RS = 3;
template <class W>
static void load_io(const W* io, const Item it, Fifo16<IoWord>& xr, Fifo16<IoWord>& stok_s, Fifo16<IoWord>& srow_s,
                    Fifo16<IoWord>& bias_s, Fifo16<IoWord>& ds, Fifo16<IoWord>& rs) {
#else
template <class W>
static void load_io(const W* io, const Item it, Fifo16<IoWord>& xr, Fifo16<IoWord>& stok_s, Fifo16<IoWord>& srow_s,
                    Fifo16<IoWord>& bias_s, Fifo16<IoWord>& ds) {
#endif  // CTR_FUSE
  const uint64_t fbase = it.fa >> 4;
  XGen x;
  x.a = 0;
  x.c = 0;
  x.n0 = 0;
  x.row = it.xa;
  x.blk_row0 = it.xa;
  const int G = it.groups;
  RowWalk rwt;  // the addend walker at row t * NTT
  rwt.zero();
  uint64_t fw = 0;  // s_tok word of the next s_tok read
  // the pass's control values, computed one pass ahead: pass -1 reads s_tok(0) and all of X(0) as one group
  int pt = -1;                                                   // the pass
  bool p_stok = true;                                            // pass t != 0 reads s_tok(max(t, 0))
  int p_nrd = it.ntiles == 1 ? it.f_last : SW;                   // its words
  // the pass's linear reads: segment 0 (s_tok(t), or s_row in pass 0), segment 1 (bias in pass 0, F_BIAS)
  int p_nseg = 1;
  uint64_t p_b0 = fbase, p_b1 = it.ga >> 4;                      // word addresses
  int p_n0 = p_nrd, p_n1 = G * (LANES / F4);                     // words
  int p_d0 = LIN_STOK;                                           // segment 0's FIFO (segment 1: bias_s)
  bool p_dr = false;                                             // addend rows (t >= 0 and F_ADD_D / F_ACC)
  int p_nv = 0;                                                  // valid rows of tile t
  int p_gn = 1;                                                  // groups of the pass
  uint64_t p_gs = 1;                                             // credit per X unit
  uint64_t p_un = (uint64_t)(it.ntiles == 1 ? it.ux_last : it.ux_full);  // X units of the pass: X(t + 1)
  bool p_last = it.ntiles == 0;                                  // never: ntiles >= 1 (pass -1 is not the last)
#if CTR_FUSE
  const uint64_t qbase = it.qa >> 4;  // rank_q words (QK_SOFTMAX + F_MASK)
  int p_d1 = LIN_BIAS;                // segment 1's FIFO (pass 0: bias_s, or rs with rank_k)
  uint64_t p_b2 = 0;                  // segment 2 (rank_q(0) in pass 0 after rank_k)
  int p_n2 = 0;
  bool p_rq = false;                  // the pass ends with rank_q(t): pad rs with zeros up to SW words
  int p_nrq = 0;                      // rank_q words read in the pass
#endif  // CTR_FUSE
tiles_io:
  while (true) {
#pragma HLS LOOP_TRIPCOUNT min = 2 max = 1025
  segs_io:
    for (int sg = 0; sg < p_nseg; sg++) {
#if CTR_FUSE
#pragma HLS LOOP_TRIPCOUNT min = 1 max = 3
      const uint64_t base = sg == 0 ? p_b0 : sg == 1 ? p_b1 : p_b2;
      const int n = sg == 0 ? p_n0 : sg == 1 ? p_n1 : p_n2;
      const int dst = sg == 0 ? p_d0 : sg == 1 ? p_d1 : LIN_RS;
#else
#pragma HLS LOOP_TRIPCOUNT min = 1 max = 2
      const uint64_t base = sg == 0 ? p_b0 : p_b1;
      const int n = sg == 0 ? p_n0 : p_n1;
      const int dst = sg == 0 ? p_d0 : LIN_BIAS;
#endif  // CTR_FUSE
    load_lin:  // one burst: s_tok(t) (nrd words), s_row or bias (Mp / 4 words)
      for (int i = 0; i < n; i++) {
#pragma HLS PIPELINE II = 1
#pragma HLS LOOP_TRIPCOUNT min = 1 max = 2048
        const IoWord v = to_io(io[base + i]);
        if (dst == LIN_STOK) {
          stok_s.write(v);
        } else if (dst == LIN_SROW) {
          srow_s.write(v);
#if CTR_FUSE
        } else if (dst == LIN_RS) {
          rs.write(v);
#endif  // CTR_FUSE
        } else {
          bias_s.write(v);
        }
      }
    }
#if CTR_FUSE
    if (p_rq) {
    rq_pad:  // the tile's rank_q words past the slot's: 0, no read
      for (int w = p_nrq; w < SW; w++) {
#pragma HLS PIPELINE II = 1
#pragma HLS LOOP_TRIPCOUNT min = 0 max = 15
        rs.write(zero_word());
      }
    }
#endif  // CTR_FUSE
    if (p_stok) {
    stok_pad:  // the tile's s_tok words past the slot's: 1.0, no read
      for (int w = p_nrd; w < SW; w++) {
#pragma HLS PIPELINE II = 1
#pragma HLS LOOP_TRIPCOUNT min = 0 max = 15
        stok_s.write(ones_word());
      }
      fw += SW;
    }
    uint64_t thr = 0, xg = 0;  // credit: (g + 1) * units against units emitted * credit step
    RowWalk rw = rwt;
    uint64_t dtb = it.da + rwt.off();  // byte address of the addend row t * NTT in group g (+ 128 per group)
    bool gl = p_gn == 1;                     // this group is the pass's last
  groups_io:
    for (int g = 0;; g++) {
#pragma HLS LOOP_TRIPCOUNT min = 1 max = 256
      if (p_dr) {
        rw = rwt;
        const uint64_t dg = it.da + ((uint64_t)g << 7);  // + g * 32 FP32
        // the row's word address is registered one iteration ahead: computed in the same iteration as its reads
        // (csynth: one 6-beat burst + 2 single beats per row), it splits the row's burst. The first row's is
        // carried from the previous group (dtb), off the start path of the loop.
        uint64_t dbase = dtb >> 4;
      load_dr:
        for (int i = 0; i < p_nv; i++) {
#pragma HLS PIPELINE II = UW
#pragma HLS LOOP_TRIPCOUNT min = 1 max = 64
          for (int w = 0; w < YU; w++) {
#pragma HLS UNROLL
            const IoWord v = to_io(io[dbase + w]);
            ds.write(v);
          }
          rw.next(it.dR, it.dP1, it.dp);
          dbase = (dg + rw.off()) >> 4;
        }
      }
      thr += p_un;
    load_xs:
      while (xg < thr) {
#pragma HLS PIPELINE II = UW
#pragma HLS LOOP_TRIPCOUNT min = 0 max = 1024
        x_unit(io, it, x, xr);
        xg += p_gs;
      }
      dtb += (uint64_t)LANES * 4;
      if (gl) break;
      gl = g + 2 == p_gn;
    }
    rwt = rw;  // walked nv = NTT rows: the start of tile t + 1 (unused after the last tile)
    if (p_last) break;
    // the next pass t = pt + 1
    const int t = pt + 1;
    pt = t;
    p_stok = t != 0;
    p_nrd = t == it.ntiles - 1 ? it.f_last : SW;
    p_nseg = t == 0 && it.bias ? 2 : 1;
    p_b0 = t == 0 ? it.ea >> 4 : fbase + fw;
    p_n0 = t == 0 ? G * (LANES / F4) : p_nrd;
    p_d0 = t == 0 ? LIN_SROW : LIN_STOK;
#if CTR_FUSE
    // QK_SOFTMAX + F_MASK (validate: no F_BIAS): pass 0 = s_row, rank_k, rank_q(0); pass t >= 1 = s_tok(t), rank_q(t)
    p_rq = it.mask;
    p_nrq = p_nrd;
    if (it.mask) {
      p_nseg = t == 0 ? 3 : 2;
      p_b1 = t == 0 ? it.ka >> 4 : qbase + fw;
      p_n1 = t == 0 ? G * (LANES / F4) : p_nrd;
      p_d1 = LIN_RS;
      p_b2 = qbase;  // pass 0 only (fw = 0 there for rank_q: tile 0)
      p_n2 = p_nrd;
    } else {
      p_d1 = LIN_BIAS;
    }
#endif  // CTR_FUSE
    p_dr = it.addd;
    p_nv = valid_rows(it.N, t);
    p_gn = G;
    p_gs = (uint64_t)G;
    p_un = (uint64_t)(t + 2 < it.ntiles ? it.ux_full : t + 2 == it.ntiles ? it.ux_last : 0);  // units of X(t + 1)
    p_last = t == it.ntiles - 1;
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
#if FSTREAM_LUTRAM_CUT & 1
  // BRAM (round 4): 2 RAMB36 a bank instead of ~148 LUTRAM cells on one 6-bit address net (1,338 loads); read
  // latency 1 as the LUTRAM's (same pipeline). The closest write -> read and read -> write distances of one word
  // are XSETTLE + 3 clocks or more, so no access collides with the other port in the same clock.
#pragma HLS BIND_STORAGE variable = stage type = ram_s2p impl = bram
#else
#pragma HLS BIND_STORAGE variable = stage type = ram_s2p impl = lutram
#endif
  const int halves_total = it.xhalves;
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
  // wbusy counts with the half-written event one clock late (wfin_r), so the FIFO read's flag (read_nb) reaches
  // only registers (csynth 4.0 ns: xr read -> wfin -> wbusy update was the 3.44 ns path); the write gate uses
  // wbusy + wfin_r, which equals the old count in every clock (same schedule, same words)
  occ_t wbusy = 0;  // write side: halves written (or being written) that the read side has not loaded, but wfin_r
  bool wfin_r = false;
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
    const bool wfree = wfin_r ? wbusy == 0 : wbusy != 2;  // wbusy + wfin_r < 2
    if (wmore && wfree) {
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
    if (wfin_r && !rseen_ev) wbusy++;
    if (!wfin_r && rseen_ev) wbusy--;
    wfin_r = wfin;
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
// Without P_ACT: one quarter (4 values) of an emit word a clock, lane j the epilogue of value 4q + j.
// With P_ACT (emit_act.h): two clocks per quarter (h = 0, 1). Lanes 0, 1 run the epilogue of values 4q + 2h and
// 4q + 2h + 1 (h = 1: their inputs are lanes 2, 3 of the quarter, kept from h = 0 in the stash); lanes 2, 3 lend
// their second multiplier for the activation: fmul(x, h(x)) (GELU, SILU, SILU_MUL gate half) or fmul(up, gb)
// (SILU_MUL up half, gb = silu(gate) of the same column, written 8 iterations earlier). One io word of y leaves
// every second clock (SILU_MUL: of the up half only). Each FP32 operator stays one core per lane (2 fmul, 2 fadd).
// s_row and bias come in load_io's order: all s_row words, then all bias words (Mp / 4 words each; an interleaved
// read deadlocks against the 64-deep FIFOs for Mp >= 288).
#if CTR_FUSE
static void dequant_ep(Fifo16<IoWord>& srow_s, Fifo16<IoWord>& bias_s, Fifo16<IoWord>& stok_s,
                       Fifo16<EWord>& es, Fifo16<IoWord>& ds, Fifo16<IoWord>& ys, Fifo16<IoWord>& ss, const Item it) {
#elif FSTREAM_DQ2
static void dequant_ep(Fifo16<IoWord>& srow_s, Fifo16<IoWord>& bias_s, Fifo16<IoWord>& stok_s,
                       Fifo16<EWord>& es, Fifo16<IoWord>& ds, Fifo16<YPair>& ys, const Item it) {
#else
static void dequant_ep(Fifo16<IoWord>& srow_s, Fifo16<IoWord>& bias_s, Fifo16<IoWord>& stok_s,
                       Fifo16<EWord>& es, Fifo16<IoWord>& ds, Fifo16<IoWord>& ys, const Item it) {
#endif  // CTR_FUSE
#if FSTREAM_DQ2
  // s_row as [M / 8][8] (8 banks, 1024 x 32 each: 8 RAMB36 as the 4 x 2048 x 32 of the 4-lane build): every dq
  // iteration reads one value of each bank, the 8 values of its quarter pair (lanes 0..3 take the half of their
  // quarter, lanes 4..7 the odd quarter)
  float srow8[M_MAX / DQL2][DQL2], bsv[M_MAX];
#pragma HLS ARRAY_PARTITION variable = srow8 complete dim = 2
#pragma HLS ARRAY_PARTITION variable = bsv cyclic factor = 4
#else
  float srow[M_MAX], bsv[M_MAX];
#endif
#if FSTREAM_DQ2
#elif defined(FSTREAM_URAM_REBIND) && FSTREAM_URAM_REBIND >= 1
  // FSTREAM_URAM_REBIND (timing round 4, congestion beside the engine's DSP / RAMB columns): s_row and bias leave
  // the 16 RAMB36 (4 x 2048 x 32 each) for one URAM each: two values per 64-bit word (4096 x 64 = one URAM288),
  // both ports (t2p) read the quarter's two words in dq and write the io word's two words in srow_in / bias_in;
  // latency 2 = the URAM output register (as compute16's xbuf / wbuf). stok (64 values, 4 written a clock) to
  // LUTRAM banks. Storage only: the same reads and writes, the same bits.
#pragma HLS ARRAY_RESHAPE variable = srow cyclic factor = 2
#pragma HLS ARRAY_RESHAPE variable = bsv cyclic factor = 2
#pragma HLS BIND_STORAGE variable = srow type = ram_t2p impl = uram latency = 2
#pragma HLS BIND_STORAGE variable = bsv type = ram_t2p impl = uram latency = 2
#else
#pragma HLS ARRAY_PARTITION variable = srow cyclic factor = 4
#pragma HLS ARRAY_PARTITION variable = bsv cyclic factor = 4
#endif
  float stok[NTT];
#if defined(FSTREAM_URAM_REBIND) && FSTREAM_URAM_REBIND >= 1
#pragma HLS ARRAY_PARTITION variable = stok cyclic factor = 4
#pragma HLS BIND_STORAGE variable = stok type = ram_s2p impl = lutram
#endif
  Cap prev[EROWS * DQS][DQL];  // [row * 4 + quarter][lane]
#pragma HLS ARRAY_PARTITION variable = prev complete dim = 2
#if FSTREAM_LUTRAM_CUT & 2
  // BRAM (round 4): 1 RAMB36 a lane instead of ~200 LUTRAM cells on one 8-bit address net (900 loads); read
  // latency 1 as the LUTRAM's. An address is read again EROWS * DQS (x 2 with P_ACT) iterations after its write
  // (the h = 1 read of a P_ACT quarter, one iteration after the write, is not used: lanes 0, 1 take the stash and
  // lanes 2, 3 the activation operands).
#pragma HLS BIND_STORAGE variable = prev type = ram_2p impl = bram
#else
#pragma HLS BIND_STORAGE variable = prev type = ram_2p impl = lutram
#endif
#if FSTREAM_DQ2
  // lanes 4..7 (dual commands: the odd quarter of the pair, q + 1): their own captures, [row * 2 + q / 2][lane], so
  // each prev bank keeps one read and one write a clock (a command is dual or not for all its items; both arrays
  // are zeroed per item)
  Cap prev2[EROWS * DQS / 2][DQL];
#pragma HLS ARRAY_PARTITION variable = prev2 complete dim = 2
#if FSTREAM_LUTRAM_CUT & 2
#pragma HLS BIND_STORAGE variable = prev2 type = ram_2p impl = bram
#else
#pragma HLS BIND_STORAGE variable = prev2 type = ram_2p impl = lutram
#endif
#endif
  float gb[2][2 * DQS];  // EPI_SILU_MUL: silu(gate) of the token's 16 gate columns, [act lane][2 q + h]
#pragma HLS ARRAY_PARTITION variable = gb complete dim = 1
#pragma HLS BIND_STORAGE variable = gb type = ram_s2p impl = lutram
prev_zero:
  for (int r = 0; r < EROWS * DQS; r++) {
#pragma HLS PIPELINE II = 1
    for (int j = 0; j < DQL; j++) {
#pragma HLS UNROLL
      prev[r][j] = 0;
#if FSTREAM_DQ2
      if (r < EROWS * DQS / 2) prev2[r][j] = 0;
#endif
    }
    if (r < 2 * DQS) {
      gb[0][r] = 0.0f;
      gb[1][r] = 0.0f;
    }
  }
srow_in:
  for (int i = 0; i < it.groups * (LANES / F4); i++) {
#pragma HLS PIPELINE II = 1
#pragma HLS LOOP_TRIPCOUNT min = 8 max = 2048
    const IoWord v = srow_s.read();
    for (int j = 0; j < F4; j++) {
#pragma HLS UNROLL
#if FSTREAM_DQ2
      srow8[i >> 1][F4 * (i & 1) + j] = fstream::io_lane(v, j);
#else
      srow[F4 * i + j] = fstream::io_lane(v, j);
#endif
    }
  }
bias_in:  // without F_BIAS: zeros (never added; read as the operand muxes' other input)
  for (int i = 0; i < it.groups * (LANES / F4); i++) {
#pragma HLS PIPELINE II = 1
#pragma HLS LOOP_TRIPCOUNT min = 8 max = 2048
    IoWord bw = zero_word();
    if (it.bias) bw = bias_s.read();
    for (int j = 0; j < F4; j++) {
#pragma HLS UNROLL
      bsv[F4 * i + j] = fstream::io_lane(bw, j);
    }
  }
  const bool am = it.act != ea::ACT_NONE;      // an activation follows the epilogue
  const bool tsilu = it.act != ea::ACT_GELU;   // h = sigmoid (else Phi_tanh)
  const bool mul = it.act == ea::ACT_SILU_MUL;  // gate | up halves
  // the epilogue lanes' inputs for h = 1 (lanes 2, 3 of the quarter, kept from h = 0) and the h = 0 results
  float sd[2], ssr[2], sbs[2], sdv[2], ylo[2];
#pragma HLS ARRAY_PARTITION variable = sd complete
#pragma HLS ARRAY_PARTITION variable = ssr complete
#pragma HLS ARRAY_PARTITION variable = sbs complete
#pragma HLS ARRAY_PARTITION variable = sdv complete
#pragma HLS ARRAY_PARTITION variable = ylo complete
  for (int j = 0; j < 2; j++) {
#pragma HLS UNROLL
    sd[j] = 0.0f;
    ssr[j] = 0.0f;
    sbs[j] = 0.0f;
    sdv[j] = 0.0f;
    ylo[j] = 0.0f;
  }
#if FSTREAM_DQ2
  const bool dual = !am && !it.bias && !it.addd;  // two quarters (two io words) per dq iteration
  IoWord yh = zero_word();                          // not dual: the first io word of the next pair
  bool yhv = false;                                 // yh holds it
#endif
tiles_dq:
  for (int t = 0; t < it.ntiles; t++) {
    const int nbt = fstream16::blocks_of_tile(it.nblk, t);
#if FSTREAM_DQ2
    const int ndq0 = t == it.ntiles - 1 ? it.dq_last : it.dq_full;
    const int ndq = dual ? ndq0 >> 1 : ndq0;  // dq_* are multiples of EROWS * DQS
#else
    const int ndq = t == it.ntiles - 1 ? it.dq_last : it.dq_full;
#endif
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
    bool h1 = false;  // the second clock of a quarter (P_ACT only)
    EWord cw = EWord();
  dq:
    for (int itr = 0; itr < ndq; itr++) {
#if FSTREAM_DQ_FRP & 1
#pragma HLS PIPELINE II = 1 style = frp
#else
#pragma HLS PIPELINE II = 1
#endif
#pragma HLS DEPENDENCE variable = prev inter false
#if FSTREAM_DQ2
#pragma HLS DEPENDENCE variable = prev2 inter false
#endif
#pragma HLS DEPENDENCE variable = gb type = inter direction = RAW distance = 8 dependent = true
#pragma HLS LOOP_TRIPCOUNT min = 256 max = 1048576
      if (q == 0 && !h1) cw = es.read();
      const int tok = b * TB + (r >> 1);
      const bool valid = t * NTT + tok < it.N;
      const float st = f_reg(stok[tok]);  // registered: the stok read reaches no multiplier directly
      IoWord dv = zero_word();
      if (it.addd && valid && !h1) dv = ds.read();
      // front: the quarter's 4 block sums (prev written once, at h = 0)
      float dfv[DQL], srv[DQL], bsj[DQL], dvj[DQL];
#pragma HLS ARRAY_PARTITION variable = dfv complete
#pragma HLS ARRAY_PARTITION variable = srv complete
#pragma HLS ARRAY_PARTITION variable = bsj complete
#pragma HLS ARRAY_PARTITION variable = dvj complete
#if FSTREAM_DQ2
      // the quarter pair's 8 s_row values (q / 2 of the row's two pairs), one from each bank
      const int k8 = g * (LANES / DQL2) + (r & 1) * (EW / DQL2) + (q >> 1);
      float slo[DQL], shi[DQL];
#pragma HLS ARRAY_PARTITION variable = slo complete
#pragma HLS ARRAY_PARTITION variable = shi complete
      for (int j = 0; j < DQL; j++) {
#pragma HLS UNROLL
        slo[j] = srow8[k8][j];
        shi[j] = srow8[k8][DQL + j];
      }
#endif
      for (int j = 0; j < DQL; j++) {
#pragma HLS UNROLL
        const Cap c = fstream16::ew_get(cw, j);  // lanes 4q..4q+3: the word shifts down by 4 values per quarter
        const U43 d = g_reg(fstream16::cap_diff(c, prev[r * DQS + q][j]));  // prev read + subtract, then a register
        if (!h1) prev[r * DQS + q][j] = c;
        const int m = g * LANES + (r & 1) * EW + DQL * q + j;
        dfv[j] = i43_to_f32_r(d);
#if FSTREAM_DQ2
        srv[j] = (q & 1) ? shi[j] : slo[j];  // srow[m]
#else
        srv[j] = srow[m];
#endif
        bsj[j] = bsv[m];
        dvj[j] = fstream::io_lane(dv, j);
      }
#if FSTREAM_DQ2
      // lanes 4..7 (dual commands): values 4 (q + 1) + j of the pair's odd quarter, the plain epilogue
      // fl(fl(fl(d) * s_row) * s_tok) of lanes 0..3 without bias, D or activation (dual excludes them)
      float yhi[DQL];
#pragma HLS ARRAY_PARTITION variable = yhi complete
      for (int j = 0; j < DQL; j++) {
#pragma HLS UNROLL
        const Cap c = fstream16::ew_get(cw, DQL + j);
        const int pi = r * (DQS / 2) + (q >> 1);
        const U43 d = g_reg(fstream16::cap_diff(c, prev2[pi][j]));
        if (dual) prev2[pi][j] = c;
        const float dh = f_reg(i43_to_f32_r(d));
        const float sh = f_reg(shi[j]);
        yhi[j] = fstream16::fmul_dq(fstream16::fmul_dq(dh, sh), st);
      }
#endif
      // lanes 0, 1 at h = 1: values 4q + 2, 4q + 3 from the stash
      float ind[DQL], ins[DQL], inb[DQL], ina[DQL];
#pragma HLS ARRAY_PARTITION variable = ind complete
#pragma HLS ARRAY_PARTITION variable = ins complete
#pragma HLS ARRAY_PARTITION variable = inb complete
#pragma HLS ARRAY_PARTITION variable = ina complete
      for (int j = 0; j < DQL; j++) {
#pragma HLS UNROLL
        const bool st_in = j < 2 && h1;
        // the stash muxes end in a register (csynth 4.0 ns: mux -> FP core first stage over budget)
        ind[j] = f_reg(st_in ? sd[j & 1] : dfv[j]);
        ins[j] = f_reg(st_in ? ssr[j & 1] : srv[j]);
        inb[j] = f_reg(st_in ? sbs[j & 1] : bsj[j]);
        ina[j] = f_reg(st_in ? sdv[j & 1] : dvj[j]);
      }
      if (!h1) {
        for (int j = 0; j < 2; j++) {
#pragma HLS UNROLL
          sd[j] = dfv[2 + j];
          ssr[j] = srv[2 + j];
          sbs[j] = bsj[2 + j];
          sdv[j] = dvj[2 + j];
        }
      }
      float outv[DQL];
#pragma HLS ARRAY_PARTITION variable = outv complete
      float xv[2];
#pragma HLS ARRAY_PARTITION variable = xv complete
      for (int j = 0; j < 2; j++) {  // lanes 0, 1: the epilogue
#pragma HLS UNROLL
        float y = fstream16::fmul_dq(fstream16::fmul_dq(ind[j], ins[j]), st);
        if (it.bias) y = fadd_ep(y, inb[j]);
        if (it.addd) y = fadd_ep(y, ina[j]);
        xv[j] = f_reg(y);  // the activation's input from a register (fadd -> select -> h's shift was 3.68 ns)
        outv[j] = y;
      }
      const bool uph = mul && (r & 1) != 0;  // SILU_MUL: the up half of the token's group
      const int gi = 2 * q + (h1 ? 1 : 0);
      for (int j = 2; j < DQL; j++) {  // lanes 2, 3: the epilogue, or the activation of lane j - 2's value
#pragma HLS UNROLL
        const int p = j - 2;
        const float m1 = fstream16::fmul_dq(ind[j], ins[j]);
        const float hv = ea::hval(xv[p], tsilu);
        const float gv = gb[p][gi];
        // gv last in the operand mux (uph implies am): one select between the gb read and the multiplier
        // both operands registered (gb read -> mux -> register -> 5-stage core -> gb write fits the 8 iterations of
        // the dependence; a register after the core as well does not: II 2)
        const float pa = f_reg(am ? xv[p] : m1);
        const float pb = f_reg(uph ? gv : (am ? hv : st));
        const float pr = fstream16::fmul_dq(pa, pb);
        // the gb recurrence (gb read -> operand mux -> this multiplier -> gb write, 8 iterations) holds the default
        // 6-stage core only by chaining the LUTRAM read and the mux into its first stage (csynth at 3.333 ns:
        // 3.54 ns); 5 stages and the operand register leave the chain a clock. Same core, same bits.
#pragma HLS BIND_OP variable = pr op = fmul impl = maxdsp latency = 5
        if (mul && !uph) gb[p][gi] = pr;
        float y = pr;
        if (it.bias) y = fadd_ep(y, inb[j]);
        if (it.addd) y = fadd_ep(y, ina[j]);
        outv[j] = am ? pr : y;
      }
      IoWord o;
      fstream::io_set(o, 0, am ? ylo[0] : outv[0]);
      fstream::io_set(o, 1, am ? ylo[1] : outv[1]);
      fstream::io_set(o, 2, outv[2]);
      fstream::io_set(o, 3, outv[3]);
      if (am && !h1) {
        ylo[0] = outv[2];
        ylo[1] = outv[3];
      }
#if CTR_FUSE
      if (valid && (!am || (h1 && (!mul || uph)))) {
        if (it.qks)
          ss.write(o);  // QK_SOFTMAX: the scores stay on chip (sbuf); P_ACT is 0 (validate)
        else
          ys.write(o);
      }
#elif FSTREAM_DQ2
      if (dual) {
        if (valid) {
          YPair yp;
          yp.w0 = o;
          for (int j = 0; j < DQL; j++) {
#pragma HLS UNROLL
            fstream::io_set(yp.w1, j, yhi[j]);
          }
          ys.write(yp);
        }
      } else if (valid && (!am || (h1 && (!mul || uph)))) {
        // one io word: pairs in output order (every (token, group) row has an even number of words: 8, or 4)
        if (yhv) {
          YPair yp;
          yp.w0 = yh;
          yp.w1 = o;
          ys.write(yp);
        } else {
          yh = o;
        }
        yhv = !yhv;
      }
#else
      if (valid && (!am || (h1 && (!mul || uph)))) ys.write(o);
#endif  // CTR_FUSE
      const bool qend = !am || h1;  // the quarter is done
      h1 = am && !h1;
      if (qend) {
#if FSTREAM_DQ2
        cw = dual ? fstream16::ew_shift4(fstream16::ew_shift4(cw)) : fstream16::ew_shift4(cw);
        if (q == (dual ? DQS - 2 : DQS - 1)) {
#else
        cw = fstream16::ew_shift4(cw);
        if (q == DQS - 1) {
#endif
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
#if FSTREAM_DQ2
          q += dual ? 2 : 1;
#else
          q++;
#endif
        }
      }
    }
  }
}

// ---------------------------------------------------------------- process 7: row-major Y
// it.yu io words per (token, group): 8 (32 FP32 columns), or 4 for EPI_SILU_MUL (the group's 16 output columns).
// One loop per width, so each (token, group) is one burst of YW beats (csynth: a width chosen inside the loop body
// split the 8-beat row into two 4-beat bursts).
#if FSTREAM_DQ2
// FSTREAM_DQ2: ys carries pairs (YW / 2 per (token, group)); one pipelined loop over every (tile, group, row) of the
// item, so the write pipeline (writereq .. writeresp, ~80 clocks) drains once per item, not once per tile. The tile
// change is one more count-down level of the walk (grem: groups after the current one in this tile; trem: tiles
// after the current one), decided one row ahead as lst; the same addresses in the same order as below.
template <int YW, class W>
static inline void store_rows(Fifo16<YPair>& ys, W* io, const Item& it) {
#pragma HLS INLINE
  const uint64_t gstep = (uint64_t)YW * 16;  // bytes per group in a Y row
  const uint32_t Rm1 = it.yR - 1;
  const bool R1 = it.yR == 1, Rnz = it.yR != 0;
  const int lvm1 = valid_rows(it.N, it.ntiles - 1) - 1;  // the last tile's valid rows - 1
  const int gm1 = it.groups - 1;
  const bool g1 = it.groups == 1;
  YWalk rwt;  // the Y walker at row t * NTT
  rwt.zero(Rm1, R1);
  YWalk rw = rwt;
  int trem = it.ntiles - 1;              // tiles after the current one
  int nvm1 = trem == 0 ? lvm1 : NTT - 1;  // the current tile's valid rows - 1
  bool nv1 = nvm1 == 0;
  int irem = nvm1;       // rows of the tile after the current one, in this group
  bool lst = nv1;        // the current row is the tile's last valid row
  int grem = gm1;        // groups of the tile after the current one
  bool glst = g1;        // the current group is the tile's last
  uint64_t yg = it.ya;   // ya + g * gstep
  bool done = false;
store_y:
  while (!done) {
#pragma HLS PIPELINE II = YW
#pragma HLS LOOP_TRIPCOUNT min = 1 max = 16384
    const uint64_t base = (yg + rw.off) >> 4;  // (ya + row offset + g * gstep) >> 4: the same sum mod 2^64
    for (int w = 0; w < YW / 2; w++) {
#pragma HLS UNROLL
      const YPair p = ys.read();
      io[base + 2 * w] = from_io<W>(p.w0);
      io[base + 2 * w + 1] = from_io<W>(p.w1);
    }
    YWalk nx = rw;
    nx.next(Rm1, R1, Rnz, it.yP1, it.yp);
    if (lst) {
      if (glst) {  // the tile's last row of its last group: tile t + 1 starts at row t * NTT + nv (nv = NTT)
        done = trem == 0;
        rwt = nx;
        rw = nx;
        yg = it.ya;
        grem = gm1;
        glst = g1;
        const int nvm1n = trem == 1 ? lvm1 : NTT - 1;
        nvm1 = nvm1n;
        nv1 = nvm1n == 0;
        irem = nvm1n;
        lst = nvm1n == 0;
        trem--;
      } else {
        irem = nvm1;
        lst = nv1;
        yg += gstep;
        rw = rwt;
        glst = grem == 1;
        grem--;
      }
    } else {
      lst = irem == 1;
      irem--;
      rw = nx;
    }
  }
}
#else
template <int YW, class W>
static inline void store_rows(Fifo16<IoWord>& ys, W* io, const Item& it) {
#pragma HLS INLINE
  const uint64_t gstep = (uint64_t)YW * 16;  // bytes per group in a Y row
  // timing round 3: the walker's per-command constants, and per tile the end-of-group-run flag one row ahead (lst:
  // row i == nv - 1, from a count-down), so the loop's next-state logic has no compare and no add chain
  const uint32_t Rm1 = it.yR - 1;
  const bool R1 = it.yR == 1, Rnz = it.yR != 0;
  YWalk rwt;  // the Y walker at row t * NTT
  rwt.zero(Rm1, R1);
tiles_st:
  for (int t = 0; t < it.ntiles; t++) {
    const int nv = valid_rows(it.N, t);
    const int nst = t == it.ntiles - 1 ? it.st_last : it.st_full;
    const int nvm1 = nv - 1;
    const bool nv1 = nv == 1;
    YWalk rw = rwt, rwn = rwt;
    int irem = nvm1;      // rows of the tile after the current one, in this group
    bool lst = nv1;       // the current row is the tile's last valid row (i == nv - 1)
    uint64_t yg = it.ya;  // ya + g * gstep
  store_y:
    for (int u = 0; u < nst; u++) {
#pragma HLS PIPELINE II = YW
#pragma HLS LOOP_TRIPCOUNT min = 1 max = 16384
      const uint64_t base = (yg + rw.off) >> 4;  // (ya + row offset + g * gstep) >> 4: the same sum mod 2^64
      for (int w = 0; w < YW; w++) {
#pragma HLS UNROLL
        io[base + w] = from_io<W>(ys.read());
      }
      YWalk nx = rw;
      nx.next(Rm1, R1, Rnz, it.yP1, it.yp);
      if (lst) {
        irem = nvm1;
        lst = nv1;
        yg += gstep;
        rwn = nx;  // row t * NTT + nv: the start of tile t + 1 (every tile but the last has nv = NTT)
        rw = rwt;
      } else {
        lst = irem == 1;
        irem--;
        rw = nx;
      }
    }
    rwt = rwn;
  }
}
#endif  // FSTREAM_DQ2
#if CTR_FUSE
template <class W>
static void store(Fifo16<IoWord>& ys, smx::QStream& eq, smx::RStream& rq, W* io, const Item it,
                  const smx::Params sp) {
  if (it.qks) {  // QK_SOFTMAX: P rows + scales, the same io write port
    qks::store_p(eq, rq, io, sp);
  } else if (it.yu != YU) {
#elif FSTREAM_DQ2
template <class W>
static void store(Fifo16<YPair>& ys, W* io, const Item it) {
  if (it.yu != YU) {
#else
template <class W>
static void store(Fifo16<IoWord>& ys, W* io, const Item it) {
  if (it.yu != YU) {
#endif  // CTR_FUSE
    store_rows<YU / 2>(ys, io, it);
  } else {
    store_rows<YU>(ys, io, it);
  }
}

// ---------------------------------------------------------------- one item
template <class WP, class W>
#if CTR_FUSE
static void gemm_item(const WP* w0, const WP* w1, const WP* w2, const WP* w3, const W* xmem, W* ymem, const Item it,
                      const qks::Tail tl, const smx::Params sp) {
#else
static void gemm_item(const WP* w0, const WP* w1, const WP* w2, const WP* w3, const W* xmem, W* ymem, const Item it) {
#endif  // CTR_FUSE
#pragma HLS INLINE off
#pragma HLS DATAFLOW
  Fifo16<WPort> u0, u1, u2, u3, s0, s1, s2, s3;
#if FSTREAM_DQ2
  Fifo16<IoWord> xr, xs, srow_s, stok_s, bias_s, ds;
  Fifo16<YPair> ys;  // 256 bits: two io words of Y
#else
  Fifo16<IoWord> xr, xs, srow_s, stok_s, bias_s, ds, ys;
#endif
  Fifo16<EWord> es;
#if CTR_FUSE
  Fifo16<IoWord> ss, rs;  // QK_SOFTMAX: scores dequant_ep -> sbuf, ranks load_io -> sbuf
  smx::XStream sxs;
  smx::MStream smx_s;
  smx::QStream eq;
  smx::SStream sq;
  smx::RStream rq;
#pragma HLS STREAM variable = ss depth = 32
#pragma HLS STREAM variable = rs depth = 32
#pragma HLS BIND_STORAGE variable = ss type = fifo impl = srl
#pragma HLS BIND_STORAGE variable = rs type = fifo impl = srl
#pragma HLS STREAM variable = sxs depth = smx::XS_DEPTH
#pragma HLS BIND_STORAGE variable = sxs type = fifo impl = lutram
#pragma HLS STREAM variable = smx_s depth = smx::MX_DEPTH
#pragma HLS STREAM variable = eq depth = smx::EQ_DEPTH
#pragma HLS BIND_STORAGE variable = eq type = fifo impl = srl
#pragma HLS STREAM variable = sq depth = smx::SQ_DEPTH
#pragma HLS STREAM variable = rq depth = smx::RQ_DEPTH
#pragma HLS BIND_STORAGE variable = rq type = fifo impl = lutram
#endif  // CTR_FUSE
#pragma HLS STREAM variable = u0 depth = fstream16::WFIFO16
#pragma HLS STREAM variable = u1 depth = fstream16::WFIFO16
#pragma HLS STREAM variable = u2 depth = fstream16::WFIFO16
#pragma HLS STREAM variable = u3 depth = fstream16::WFIFO16
#if FSTREAM_NBX > 1
#pragma HLS BIND_STORAGE variable = u0 type = fifo impl = uram
#pragma HLS BIND_STORAGE variable = u1 type = fifo impl = uram
#pragma HLS BIND_STORAGE variable = u2 type = fifo impl = uram
#pragma HLS BIND_STORAGE variable = u3 type = fifo impl = uram
#endif
#pragma HLS STREAM variable = s0 depth = 4
#pragma HLS STREAM variable = s1 depth = 4
#pragma HLS STREAM variable = s2 depth = 4
#pragma HLS STREAM variable = s3 depth = 4
#pragma HLS BIND_STORAGE variable = s0 type = fifo impl = srl
#pragma HLS BIND_STORAGE variable = s1 type = fifo impl = srl
#pragma HLS BIND_STORAGE variable = s2 type = fifo impl = srl
#pragma HLS BIND_STORAGE variable = s3 type = fifo impl = srl
#pragma HLS STREAM variable = xr depth = 64
#pragma HLS STREAM variable = xs depth = 32
#pragma HLS STREAM variable = srow_s depth = 64
#pragma HLS STREAM variable = bias_s depth = 64
#pragma HLS STREAM variable = stok_s depth = 32
#pragma HLS STREAM variable = es depth = 4
#pragma HLS STREAM variable = ds depth = 64
#if FSTREAM_DQ2
#pragma HLS STREAM variable = ys depth = 64
#else
#pragma HLS STREAM variable = ys depth = 32
#endif
#pragma HLS BIND_STORAGE variable = xr type = fifo impl = lutram
#pragma HLS BIND_STORAGE variable = xs type = fifo impl = srl
#pragma HLS BIND_STORAGE variable = srow_s type = fifo impl = srl
#pragma HLS BIND_STORAGE variable = bias_s type = fifo impl = srl
#pragma HLS BIND_STORAGE variable = stok_s type = fifo impl = srl
#pragma HLS BIND_STORAGE variable = es type = fifo impl = srl
#pragma HLS BIND_STORAGE variable = ds type = fifo impl = lutram
#if FSTREAM_DQ2
#pragma HLS BIND_STORAGE variable = ys type = fifo impl = lutram  // 64 x 256: ~37 RAM64M8
#else
#pragma HLS BIND_STORAGE variable = ys type = fifo impl = srl
#endif
  load_w<0>(w0, it, u0);
  load_w<1>(w1, it, u1);
  load_w<2>(w2, it, u2);
  load_w<3>(w3, it, u3);
  w_copy(u0, s0, it);
  w_copy(u1, s1, it);
  w_copy(u2, s2, it);
  w_copy(u3, s3, it);
#if CTR_FUSE
  load_io(xmem, it, xr, stok_s, srow_s, bias_s, ds, rs);
#else
  load_io(xmem, it, xr, stok_s, srow_s, bias_s, ds);
#endif  // CTR_FUSE
  xpose(xr, xs, it);
  fstream16::compute16(s0, s1, s2, s3, xs, es, it.groups, it.K, it.nblk, it.ntiles);
#if CTR_FUSE
  dequant_ep(srow_s, bias_s, stok_s, es, ds, ys, ss, it);
  qks::sbuf(ss, rs, sxs, smx_s, tl);
  smx::compute(sxs, smx_s, eq, sq, sp);  // sp.B = 0 for a GEMM command: no iteration
  qks::divider_if(sq, rq, tl);
  store(ys, eq, rq, ymem, it, sp);
#else
  dequant_ep(srow_s, bias_s, stok_s, es, ds, ys, it);
  store(ys, ymem, it);
#endif  // CTR_FUSE
}

// The record fields the unit reads (timing, 4.0 ns: the walker's c_* registers sit far from the GEMM unit; the
// placed probe had 2.4 ns of route from c_s_pitch_1 into the plan adds). gc_reg copies them into the unit's own
// registers (one clock, identity in C), so plan_item's arithmetic starts from local registers.
struct GCmd {
  uint64_t a, b, c, d, e, f, g;            // slot addresses A..G
  uint32_t ap, bp, cp, dp;                 // pitches of A..D
  uint32_t as, bs, cs, ds, es, fs, gs;     // strides of A..G
  uint32_t M, K, N, B, flags, segc, segf, act;
#if CTR_FUSE
  uint64_t h;          // slot H address (QK_SOFTMAX s_row)
  uint32_t hs;         // slot H stride
  uint32_t eps, np;    // p0 (score multiplier), p5 (NP)
  bool qks;            // OP_QK_SOFTMAX
#endif  // CTR_FUSE
};
static inline GCmd gcmd_of(const ctr::Cmd& c) {
#pragma HLS INLINE
  GCmd g;
  g.a = c.s[ctr::SLOT_A].addr;
  g.b = c.s[ctr::SLOT_B].addr;
  g.c = c.s[ctr::SLOT_C].addr;
  g.d = c.s[ctr::SLOT_D].addr;
  g.e = c.s[ctr::SLOT_E].addr;
  g.f = c.s[ctr::SLOT_F].addr;
  g.g = c.s[ctr::SLOT_G].addr;
  g.ap = c.s[ctr::SLOT_A].pitch;
  g.bp = c.s[ctr::SLOT_B].pitch;
  g.cp = c.s[ctr::SLOT_C].pitch;
  g.dp = c.s[ctr::SLOT_D].pitch;
  g.as = c.s[ctr::SLOT_A].stride;
  g.bs = c.s[ctr::SLOT_B].stride;
  g.cs = c.s[ctr::SLOT_C].stride;
  g.ds = c.s[ctr::SLOT_D].stride;
  g.es = c.s[ctr::SLOT_E].stride;
  g.fs = c.s[ctr::SLOT_F].stride;
  g.gs = c.s[ctr::SLOT_G].stride;
  g.M = c.M;
  g.K = c.K;
  g.N = c.N;
  g.B = c.B;
  g.flags = c.flags;
  g.segc = c.p[ctr::P_SEGC];
  g.segf = c.p[ctr::P_SEGF];
  g.act = c.p[ctr::P_ACT];
#if CTR_FUSE
  g.h = c.s[ctr::SLOT_H].addr;
  g.hs = c.s[ctr::SLOT_H].stride;
  g.eps = c.p[ctr::P_EPS];
  g.np = c.p[ctr::P_NP];
  g.qks = c.op == ctr::OP_QK_SOFTMAX;
#endif  // CTR_FUSE
  return g;
}
// item 0 of a command; next_item adds the slots' strides (no b * stride multiply)
static inline Item plan_item(const GCmd& c) {
#pragma HLS INLINE
  Item it;
  // port p's word index: B + p pitch as independent sums of a registered pitch (no chain of 3 dependent adds)
  const uint64_t p1 = c.bp, p2 = (uint64_t)c.bp << 1;
  it.w[0] = c.b >> 4;
  it.w[1] = (c.b + p1) >> 4;
  it.w[2] = (c.b + p2) >> 4;
  it.w[3] = (c.b + p1 + p2) >> 4;
  it.xa = c.a;
  it.xp = c.ap;
  it.ya = c.c;
  it.yp = c.cp;
  it.yR = c.segc;
  it.yP1 = c.segf;
  const bool acc = (c.flags & ctr::F_ACC) != 0;
  it.addd = acc || (c.flags & ctr::F_ADD_D) != 0;
  it.da = acc ? it.ya : c.d;
  it.dp = acc ? it.yp : (uint64_t)c.dp;
  it.dR = acc ? it.yR : 0;
  it.dP1 = acc ? it.yP1 : 0;
  it.ea = c.e;
  it.fa = c.f;
  it.ga = c.g;
  it.bias = (c.flags & ctr::F_BIAS) != 0;
  it.act = (int)c.act;
  it.yu = it.act == ea::ACT_SILU_MUL ? YU / 2 : YU;
  it.N = (int)c.N;
  it.K = (int)c.K;
  it.groups = (int)(c.M / LANES);
  it.nblk = (int)((c.N + TB - 1) / TB);
  it.ntiles = (it.nblk + NBX - 1) / NBX;
  it.nch = (int)((c.K + CK - 1) / CK);
  // the counts (validate_hw: groups <= 256, K <= 4096, nblk <= 2048, nch <= 64; a tile <= NBX <= 4 blocks)
  const int lnb = fstream16::blocks_of_tile(it.nblk, it.ntiles - 1);  // blocks of the last tile
  const int lnv = valid_rows(it.N, it.ntiles - 1);                   // valid rows of the last tile
  const int dqs = it.act != ea::ACT_NONE ? 1 : 0;                      // P_ACT: 2 clocks per quarter
  it.wwords = mul_fab<9, 13>((uint32_t)it.groups, (uint32_t)it.K);
  it.xhalves = (int)mul_fab<12, 7>((uint32_t)it.nblk, (uint32_t)it.nch);
  it.ux_full = it.nch * (NBX * TB);
  it.ux_last = (int)mul_fab<3, 7>((uint32_t)lnb, (uint32_t)it.nch) * TB;
  it.dq_full = (it.groups * (NBX * EROWS * DQS)) << dqs;
  it.dq_last = ((int)mul_fab<9, 3>((uint32_t)it.groups, (uint32_t)lnb) * (EROWS * DQS)) << dqs;
  it.st_full = it.groups * NTT;
  it.st_last = (int)mul_fab<9, 7>((uint32_t)it.groups, (uint32_t)lnv);
  // s_tok words the last tile reads (the slot holds pad4(N) / 4 words; every other tile reads SW)
  it.f_last = (int)(((ctr::pad4(c.N) / F4) - (uint32_t)(it.ntiles - 1) * SW));
#if CTR_FUSE
  // QK_SOFTMAX: s_row from slot H, s_tok from slot G; rank_q (D) and rank_k (E) with F_MASK. validate: no F_BIAS,
  // F_ACC, F_ADD_D, P_ACT, row groups (so addd, bias, act are already off)
  it.qks = c.qks;
  it.mask = c.qks && (c.flags & ctr::F_MASK) != 0;
  it.ea = c.qks ? c.h : c.e;
  it.fa = c.qks ? c.g : c.f;
  it.qa = c.d;
  it.ka = c.e;
  if (c.qks) it.addd = false;
#endif  // CTR_FUSE
  return it;
}
static inline void next_item(const GCmd& c, Item& it) {
#pragma HLS INLINE
  const bool acc = (c.flags & ctr::F_ACC) != 0;
  for (int p = 0; p < PORTS; p++) {
#pragma HLS UNROLL
    it.w[p] += (uint64_t)(c.bs >> 4);
  }
  it.xa += c.as;
  it.ya += c.cs;
  it.da += acc ? (uint64_t)c.cs : (uint64_t)c.ds;
#if CTR_FUSE
  it.ea += c.qks ? c.hs : c.es;
  it.fa += c.qks ? c.gs : c.fs;
  it.qa += c.ds;
  it.ka += c.es;
#else
  it.ea += c.es;
  it.fa += c.fs;
#endif  // CTR_FUSE
  it.ga += c.gs;
}
#if CTR_FUSE
// QK_SOFTMAX: the softmax side of the command (smx::Params as smx::make_params builds it for one item; B = 0 for a
// GEMM command, so smx::compute runs no iteration); next_smx moves it to the next item (no multiply)
static inline qks::Tail plan_tail(const Item& it, const GCmd& c) {
#pragma HLS INLINE
  qks::Tail tl;
  tl.on = it.qks;
  tl.mask = it.mask;
  tl.N = it.N;
  tl.G = it.groups;
  tl.ntiles = it.ntiles;
  tl.W = (int)(c.M >> 2);
  return tl;
}
static inline smx::Params plan_smx(const GCmd& c) {
#pragma HLS INLINE
  smx::Params p;
  const uint32_t np = c.np ? c.np : c.N;
  p.B = c.qks ? 1 : 0;
  p.N = c.N;
  p.NP = np;
  p.NP4 = (np + 3) & ~3u;
  p.W = c.M >> 2;
  p.W2 = c.M >> 3;
  p.mask = (c.flags & ctr::F_MASK) != 0;
  ap_int<10> ec;
  smx::c_params(c.eps, p.mc, ec);
  p.kc = (ap_int<11>)153 - (ap_int<11>)ec;
  p.a = 0;
  p.d = 0;
  p.e = 0;
  p.c = (smx::WAddr)(c.c >> 4);
  p.f = (smx::WAddr)(c.f >> 4);
  p.ap = 0;
  p.cp = c.cp >> 4;
  p.as = 0;
  p.cs = 0;
  p.ds = 0;
  p.es = 0;
  p.fs = 0;
  p.a_contig = false;
  p.c_contig = p.cp == p.W2;
  return p;
}
static inline void next_smx(const GCmd& c, smx::Params& p) {
#pragma HLS INLINE
  p.c += (smx::WAddr)(c.cs >> 4);
  p.f += (smx::WAddr)(c.fs >> 4);
}
#endif  // CTR_FUSE

// The unit: one command (validate_hw passed: Mp 32..8192 % 32, K 8..4096 % 8, N, B 1..65535, slots aligned,
// addresses < 2^40). Items one after the other (each a DATAFLOW run; E-7 would overlap them). Returns ctr::ME_OK
// after the last write response of the last item (the store's writes end the region).
// Timing round 2 (A6 and the done chain): the record's fields are registered at the unit's entry (g_reg: the walker's
// c_* registers sit far from the unit; the placed probe had 2.4 ns of route from c_s_pitch_1 into the plan adds),
// and plan_item's result is registered once more (g_reg_GCmd, g_reg_Item in the RTL): + 2 clocks per GEMM command.
// The unit's ap_done is its loop-exit state (b + 1 == B on its own registers); the last item's done reaches it
// through a state transition (RTL gu_unit_r2f: ap_done = state7 & icmp_ln1075).
template <class WP, class W>
static uint32_t gemm_unit(const ctr::Cmd& cmd, const WP* hp0, const WP* hp1, const WP* hp2, const WP* hp3,
                          const W* io_rd, W* io_wr) {
#pragma HLS INLINE off
  const GCmd c = g_reg(gcmd_of(cmd));
  Item it = g_reg(plan_item(c));
#if CTR_FUSE
  const qks::Tail tl = g_reg(plan_tail(it, c));
  smx::Params sp = g_reg(plan_smx(c));
items:
  for (uint32_t b = 0; b < c.B; b++) {
#pragma HLS LOOP_TRIPCOUNT min = 1 max = 24
    gemm_item(hp0, hp1, hp2, hp3, io_rd, io_wr, it, tl, sp);
    next_item(c, it);
    next_smx(c, sp);
  }
#else
items:
  for (uint32_t b = 0; b < c.B; b++) {
#pragma HLS LOOP_TRIPCOUNT min = 1 max = 24
    gemm_item(hp0, hp1, hp2, hp3, io_rd, io_wr, it);
    next_item(c, it);
  }
#endif  // CTR_FUSE
  return ctr::ME_OK;
}

}  // namespace fgemm
