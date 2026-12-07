// int16 linear engine for SmolVLA on the KR260: the -DFSTREAM_ARITH=16 variant of float_top.
//
// Y[n][m] = (float(sum_k Xq[n][k] * Wq[m][k]) * s_row[m]) * s_tok[n]      (FP32, round to nearest even)
//   Wq: int16 weights, per-output-row scale s_row[m] = rowmax|w| / 32767 (pack_float.quantize_int16_rows)
//   Xq: int16 activations, per-token scale s_tok[n] = tokmax|x| / 32767 (pack_float.quantize_int16_tokens)
//   Wq and Xq never hold -32768: every producer clamps to +-32767 (review R7). The 43-bit block capture below is
//   exact only then (|block sum| <= 4096 * 32767^2 < 2^42); a -32768 x -32768 block of K = 4096 reaches +2^42
//   and flips sign. tb_gemm.cpp asserts it on every operand it generates.
//   the sum is exact (integer); the dequantization is two FP32 multiplies (the Xilinx core: denormals flush to
//   zero); bias stays on the host.
//
// Same bus interfaces and s_axi_control register map as the FP32 engine (float_top.cpp; the generated
// xfloat_top_hw.h is identical): four 128-bit weight bundles hp0..hp3 in today's packing (pack_float.pack of the
// int16 bit patterns), X and Y over io. The scales travel in the X buffer: no register is added.
//
// Architecture (fpga/hls/model_int16.py models it per call):
//  - 32 tokens ("a block") x 32 output lanes = 1,024 int16 MACs per clock, one DSP48E2 each. The loop runs
//    (tile, group, block, k) with k innermost, so every (token, lane) accumulator serves exactly one block of K
//    products at a time: one accumulator per MAC, no partial-sum RAM, no fabric adder.
//  - A tile is NBX blocks (NBX = 2: 64 tokens). The weights of a group arrive once per tile over the four HP
//    ports (one 128-bit word per port per k) and are kept on chip (wbuf, URAM) while block 1 re-uses them, so
//    the weight stream runs at 1 / NBX of the MAC rate (8 GB/s at 250 MHz for full tiles, against ~14 GB/s of
//    DDR). The weight FIFOs hold a whole group (K_MAX words, URAM), so the next group streams in during the
//    re-use. NBX = 1 is the same engine without re-use (weight stream = MAC rate, DDR-bound).
//  - Accumulators are never zeroed. A block's sums are captured into a shadow register file (1,024 x 43 bit)
//    CAPD + g = 4 + g clocks after the block's last MAC decision for token group g (32 groups of one token by
//    default, FSTREAM_RG; their operands, products and captures run g clocks apart: compute16, 250 MHz
//    structure), from the accumulator registers (review R1: the MAC operands sit in registers, the product in
//    the DSP's M register, the accumulator is the register after the post-adder, i.e. the P register, and the
//    capture reads that register, never the adder output), and the dequantizer takes the
//    difference to the previous capture of the same accumulator. Two's-complement wrap makes that exact: one
//    block's sum is below K_MAX * 32767^2 < 2^42 in magnitude, so 43 low bits of the running 48-bit sums carry
//    it. The loop body stays a pure acc += x * w (no `first ? 0 : acc` mux) and one flat pipelined loop runs a
//    whole call without a drain per block.
//  - The loop has no blocking FIFO access, so it never stalls (no stall enable fanning out to the ~93k
//    accumulator/shadow flip-flops); bubbles multiply by zero. The MAC side, the emit side and the X fill side
//    each decide from their own registered state; the MAC side sees the other two through short delay lines.
//  - The shadow empties one 16-value word per clock into the emit FIFO (the MAC side sees it free EDONE = 6 clocks
//    after its last word) while the next block computes. The dequantizer takes 4 values per clock (review R2 /
//    CONTRACT E-1: 43-bit integer -> FP32 (i43_to_f32), * s_row, * s_tok), the rate of the 128-bit io store, so a
//    block of 1,024 outputs takes 256 clocks and calls with K < 256 are bound by the Y store (no SmolVLA linear
//    is; attention's Q.K^T with K = 64 is).
//  - X is double-buffered (URAM, 4 int16 per 64-bit word, 8 banks, 32 URAMs at NBX = 2): the next tile streams
//    in over io while the current one computes; the first tile of a call (4 * K * blocks clocks) is loaded
//    before the MACs start.
//
// Processes (one DATAFLOW region per call): load_w16 (hp0..3) -> 4 FIFOs -> compute16 <- xs <- load_io16 (io
// read: s_tok, X, s_row) ; compute16 -> es (16 x 43-bit captures) -> dequant16 -> ys (4 x FP32) -> store16 (io
// write). The integrated top's GEMM unit (gemm_contract.h) runs the same compute16 behind the contract record.
//
// DRIVER CONTRACT (float_top built with -DFSTREAM_ARITH=16; registers as fpga/board/runtime.py REG_*):
//   0x00 ap_ctrl (bit 0 ap_start, bit 1 ap_done, bit 2 ap_idle), 0x10 ap_return, 64-bit pointers (low word at the
//   offset, high at +4): 0x18 w0, 0x24 w1, 0x30 w2, 0x3c w3, 0x48 xmem, 0x54 ymem; 32-bit 0x60 M, 0x68 K, 0x70 N.
//   M  = output channels, a multiple of 32 (the host pads: zero weight rows, s_row 1.0), 32..8192 (M_MAX)
//   K  = reduction length of this call, 1..4096 (longer reductions: 4096-wide chunks, the host adds the FP32
//        outputs in chunk order; X is quantized once over the whole row, the same s_tok goes with every chunk)
//   N  = tokens, >= 1. Np = 32 * ceil(N / 32).
//   w0..w3: pack_float.pack(Wq.view(uint16)) for this K chunk: port p's array is [M/32 groups][K] 128-bit words,
//           lane l (bits 16l+15:16l) = Wq[32 g + 8 p + l][k] (two's complement); the four arrays are back to back
//           (w_p = chunk base + 16 * p * (M/32) * K bytes), as runtime.chunk_layout. 16-byte aligned. 2 M K bytes.
//   xmem: one buffer of 128-bit words, 16-byte aligned (page-aligned is best), 4 M + 4 Np + 2 Np K bytes:
//           words [0, M/4)                   s_row[m] FP32, value j of word i = s_row[4 i + j]
//           words [M/4, M/4 + Np/4)          s_tok[n] FP32 (n >= N: any finite value; 1.0)
//           words [(M + Np)/4, ... + Np K/4) Xq: for block b < Np/32, for k < K, 4 words; word q holds
//                                            Xq[32 b + 8 q + j][k] in lane j (bits 16j+15:16j), j < 8;
//                                            tokens n >= N are zero
//           (s_row is per layer: a host may keep one xmem buffer per layer with s_row written once.)
//   ymem: Y[g][Np][32] FP32 (the FP32 engine's Y_tiled), 16-byte aligned, 4 M Np bytes: y[n][32 g + l] =
//           Y[g][n][l]; rows n >= N and padded columns hold 0.
//   return value 0, or 1 when M, K, N are out of range (nothing is read or written then).
// pack_float.pack_xmem_int16 / unpack_y_int16 implement it; float_shim.cpp linear_int16_raw runs this core on
// such an image, and tb_float (int16 mode) checks the Python image against the shim's own, bit for bit.
#pragma once
#include "float_linear.h"

#ifndef __VITIS_HLS__
#include <vector>
#endif
#if !defined(__SYNTHESIS__)
#include <cstdio>
#include <cstdlib>
#endif

namespace fstream16 {

using fstream::F4;
using fstream::FL;
using fstream::IoWord;
using fstream::K_MAX;
using fstream::LANES;
using fstream::PORTS;
using fstream::WPort;

#ifndef FSTREAM_NBX
#define FSTREAM_NBX 2
#endif
constexpr int TB = 32;                   // tokens per block: MAC rows (TB x LANES MACs per clock)
constexpr int NBX = FSTREAM_NBX;         // blocks per tile: the weights of a group are re-used NBX times
constexpr int NTT = TB * NBX;            // tokens per tile
constexpr int XB = 8;                    // X banks, 4 int16 tokens per 64-bit word: 32 tokens per clock
constexpr int XHALF = NBX * K_MAX;       // words per bank per X buffer half
constexpr int XW_K = TB / 8;             // io words of X per (block, k): 4
constexpr int EW = 16;                   // values per emit word (per clock)
constexpr int EROWS = TB * LANES / EW;   // emit words per block: 64
constexpr int CW = 43;                   // captured accumulator bits: |block sum| < 2^42
constexpr int KMIN = 8;                  // shortest block in clocks (URAM write -> read distance)
constexpr int SETTLE = 8;                // clocks between an X half's last write and first read (and back)
constexpr int EDONE = 6;                 // clocks from a block's last emitted row until the MAC side may capture
constexpr int M_MAX = 8192;              // longest output (s_row kept on chip)
constexpr int YW_BLK = TB * LANES / F4;  // io words of Y per (group, block): 256 (4 KB)
constexpr int WFIFO16 = NBX > 1 ? K_MAX : 512;  // weight words buffered per port: a whole group when re-used
constexpr int SFIFO = 64;                // io read FIFOs (X: LUTRAM; scales: shift registers)

static_assert(NBX == 1 || NBX == 2 || NBX == 4, "NBX: 1, 2 or 4 blocks per tile (X addresses are bit fields)");
static_assert((K_MAX & (K_MAX - 1)) == 0, "K_MAX must be a power of 2");

#ifdef __VITIS_HLS__
typedef ap_int<16> I16;
typedef ap_int<48> Acc;   // the DSP48E2 P register
typedef ap_uint<CW> Cap;  // low 43 bits of an accumulator
typedef ap_uint<64> XWord;
typedef ap_uint<EW * CW> EWord;  // 16 captures, value j in bits [43j+42:43j]
typedef ap_uint<CW> U43;
template <class T>
using Fifo16 = hls::stream<T>;

static inline I16 w_lane16(const WPort& w, int l) {
#pragma HLS INLINE
  return (I16)w.range(16 * l + 15, 16 * l);
}
static inline XWord io_half(const IoWord& w, int h) {
#pragma HLS INLINE
  return (XWord)w.range(64 * h + 63, 64 * h);
}
static inline I16 x_lane(const XWord& w, int j) {
#pragma HLS INLINE
  return (I16)w.range(16 * j + 15, 16 * j);
}
static inline Cap cap_of(const Acc& a) {
#pragma HLS INLINE
  return (Cap)a.range(CW - 1, 0);
}
static inline Cap ew_get(const EWord& e, int j) {
#pragma HLS INLINE
  return (Cap)e.range(CW * j + CW - 1, CW * j);
}
static inline void ew_set(EWord& e, int j, const Cap& c) {
#pragma HLS INLINE
  e.range(CW * j + CW - 1, CW * j) = c;
}
static inline EWord ew_shift4(const EWord& e) {  // value j + 4 -> j (the dequantizer's 4 lanes per clock)
#pragma HLS INLINE
  return e >> (4 * CW);
}
static inline void acc_add(Acc& a, const I16& x, const I16& w) {
#pragma HLS INLINE
  // review R1: a named product bound to the DSP with latency 2 gives the MAC core an M register; x, w come from
  // the operand registers and a is the register after the post-adder (the P register), so no path runs from the
  // URAM output through the multiplier and the adder in one clock (HLS probe: mac_muladd_..._2_1 with m_reg)
  ap_int<32> pr = x * w;
#pragma HLS BIND_OP variable = pr op = mul impl = dsp latency = 2
  a += pr;
}
static inline float fmul_dq(float a, float b) {
#pragma HLS INLINE
  return a * b;  // FP32 multiplier core (denormals flush to zero)
}
#else
typedef int16_t I16;
typedef int64_t Acc;   // holds a 48-bit two's-complement value (acc_add wraps like the DSP)
typedef uint64_t Cap;  // 43-bit field
typedef uint64_t XWord;
typedef uint64_t U43;
struct EWord {
  Cap v[EW];
};
// -DFSTREAM_CHAOS=p: every non-blocking FIFO operation fails with probability p % (data "not there yet", FIFO
// "full"), so the C model runs the stall paths of compute16 (late weights, late X, a full emit FIFO) and must still
// give the same bits (tb_float int16 mode is built that way once in make test-int16).
static inline bool fifo_chaos() {
#ifdef FSTREAM_CHAOS
  static thread_local uint64_t s = 0x9E3779B97F4A7C15ull;  // per OpenMP thread
  s ^= s << 13;
  s ^= s >> 7;
  s ^= s << 17;
  return (s % 100) < (uint64_t)(FSTREAM_CHAOS);
#else
  return false;
#endif
}
template <class T>
class Fifo16 {  // the host runs the processes one after another: an unbounded queue
 public:
  void write(const T& v) { q.push_back(v); }
  bool full() {  // a FIFO reported not full takes the write of the same clock (as the hardware's full_n)
    wseen = !fifo_chaos();
    return !wseen;
  }
  bool write_nb(const T& v) {
    if (!wseen && fifo_chaos()) return false;
    wseen = false;
    q.push_back(v);
    return true;
  }
  T read() { return q[r++]; }
  bool empty() {  // a FIFO reported non-empty is read successfully in the same clock (as the hardware's empty_n)
    seen = r < q.size() && !fifo_chaos();
    return !seen;
  }
  bool read_nb(T& v) {
    if (r >= q.size() || (!seen && fifo_chaos())) return false;
    seen = false;
    v = q[r++];
    return true;
  }

 private:
  std::vector<T> q;
  size_t r = 0;
  bool seen = false, wseen = false;
};
static inline I16 w_lane16(const WPort& w, int l) { return (I16)w.v[l]; }
static inline XWord io_half(const IoWord& w, int h) {
  XWord x;
  memcpy(&x, (const char*)&w + 8 * h, 8);  // little-endian: lane j of the word at bits [16j+15:16j]
  return x;
}
static inline I16 x_lane(const XWord& w, int j) { return (I16)(uint16_t)(w >> (16 * j)); }
static inline Cap cap_of(const Acc& a) { return (Cap)a & ((1ULL << CW) - 1); }
static inline Cap ew_get(const EWord& e, int j) { return e.v[j]; }
static inline void ew_set(EWord& e, int j, const Cap& c) { e.v[j] = c; }
static inline EWord ew_shift4(const EWord& e) {
  EWord r;
  for (int j = 0; j < EW; j++) r.v[j] = j + 4 < EW ? e.v[j + 4] : 0;
  return r;
}
static inline void acc_add(Acc& a, const I16& x, const I16& w) {
  const uint64_t s = (uint64_t)a + (uint64_t)(int64_t)((int32_t)x * (int32_t)w);
  a = (int64_t)(s << 16) >> 16;  // 48-bit wrap, as the P register
}
static inline float ftz(float f) {  // the Xilinx FP32 cores flush denormal inputs and results to zero
  uint32_t u;
  memcpy(&u, &f, sizeof u);
  if (((u >> 23) & 0xFF) == 0) u &= 0x80000000u;
  memcpy(&f, &u, sizeof f);
  return f;
}
static inline float fmul_dq(float a, float b) { return ftz(ftz(a) * ftz(b)); }
#endif

// Signed block sum from two captures of the same accumulator: (cap - prev) mod 2^43, sign-extended.
// In: 43-bit fields. Out: the 43-bit two's-complement difference (as a 43-bit field).
static inline U43 cap_diff(const Cap& cap, const Cap& prev) {
#pragma HLS INLINE
#if FSTREAM_PDRAIN
  (void)prev;
  return (U43)cap;  // FSTREAM_PDRAIN (int16_pdrain.h): every block starts from P = M, the capture IS the block sum
#endif
#ifdef __VITIS_HLS__
  return (U43)(cap - prev);  // ap_uint<43> arithmetic wraps mod 2^43
#else
  return (cap - prev) & ((1ULL << CW) - 1);
#endif
}

// 43-bit two's-complement integer -> FP32, round to nearest even (exact below 2^24); the same bits as
// (float)(int64_t) of the value (tb_int16_units.cpp checks it). A 6-stage logarithmic shifter normalizes (shift by
// 32, 16, 8, 4, 2, 1 while the top bits are zero; the stage bits are the leading-zero count), one increment rounds.
static inline float i43_to_f32(const U43& d) {
#pragma HLS INLINE
  const bool neg = (d >> (CW - 1)) & 1;
#ifdef __VITIS_HLS__
  const U43 mag = neg ? (U43)(-d) : d;  // |d| <= 2^42 fits 43 unsigned bits
#else
  const U43 mag = (neg ? (U43)(0 - d) : d) & ((1ULL << CW) - 1);
#endif
  U43 nrm = mag;  // shifted until the leading one is at bit 42
  uint32_t lz = 0;
  for (int st = 5; st >= 0; st--) {
#pragma HLS UNROLL
    const int sh = 1 << st;
    if ((nrm >> (CW - sh)) == 0) {
#ifdef __VITIS_HLS__
      nrm = nrm << sh;
#else
      nrm = (nrm << sh) & ((1ULL << CW) - 1);
#endif
      lz |= (uint32_t)sh;
    }
  }
  const uint32_t msb = (uint32_t)(CW - 1) - lz;  // position of the leading one (mag != 0)
  const uint32_t sig = (uint32_t)(nrm >> (CW - 24));                  // 24 bits with the leading one
  const uint32_t rem = (uint32_t)(nrm & ((1u << (CW - 24)) - 1));     // 19 dropped bits
  const uint32_t half = 1u << (CW - 25);
  const bool up = rem > half || (rem == half && (sig & 1));
  const uint32_t r = sig + (up ? 1u : 0u);  // 2^24 after a carry out of an all-ones significand
  const uint32_t carry = r >> 24;
  const uint32_t e = msb + 127u + carry;
  const uint32_t frac = (carry ? (r >> 1) : r) & 0x7FFFFFu;
  uint32_t out = (mag == 0) ? 0u : (((neg ? 1u : 0u) << 31) | (e << 23) | frac);
  float f;
  memcpy(&f, &out, sizeof f);
  return f;
}

static inline int blocks_of_tile(int nblk, int t) {
#pragma HLS INLINE
  const int rest = nblk - t * NBX;
  return rest < NBX ? rest : NBX;
}

// Process 1: the weights of every group, once per tile, the four ports in one loop.
static void load_w16(const WPort* w0, const WPort* w1, const WPort* w2, const WPort* w3, int words, int ntiles,
                     Fifo16<WPort>& s0, Fifo16<WPort>& s1, Fifo16<WPort>& s2, Fifo16<WPort>& s3) {
tiles_w:
  for (int t = 0; t < ntiles; t++) {
  load_w:
    for (int i = 0; i < words; i++) {
#pragma HLS PIPELINE II = 1
      s0.write(w0[i]);
      s1.write(w1[i]);
      s2.write(w2[i]);
      s3.write(w3[i]);
    }
  }
}

// Process 2: all reads of the io bundle. Tile 0's s_tok and X first (the MACs wait for them), then s_row (the
// dequantizer needs it after the first block), then the other tiles.
static void load_io16(const IoWord* xmem, int groups, int K, int nblk, int ntiles, int off_stok, int off_x,
                      Fifo16<IoWord>& srow_s, Fifo16<IoWord>& stok_s, Fifo16<IoWord>& xs) {
tiles_io:
  for (int t = 0; t < ntiles; t++) {
    const int nbt = blocks_of_tile(nblk, t);
    const int sbase = off_stok + t * NBX * (TB / F4);
  load_stok:
    for (int i = 0; i < nbt * (TB / F4); i++) {
#pragma HLS PIPELINE II = 1
      stok_s.write(xmem[sbase + i]);
    }
    const size_t xbase = (size_t)off_x + (size_t)t * NBX * K * XW_K;
  load_x:
    for (int i = 0; i < nbt * K * XW_K; i++) {
#pragma HLS PIPELINE II = 1
      xs.write(xmem[xbase + i]);
    }
    if (t == 0) {
    load_srow:
      for (int i = 0; i < groups * (LANES / F4); i++) {
#pragma HLS PIPELINE II = 1
        srow_s.write(xmem[i]);
      }
    }
  }
}

#ifndef __VITIS_HLS__
// C model only: clocks of compute16's main loop (one per pipelined iteration), and why the MACs idled.
struct SimStats {
  long clocks = 0, macs = 0, wait_x = 0, wait_w = 0, wait_cap = 0;
};
static SimStats sim_stats;
#endif

// Process 3: the MAC array. One flat loop; every clock it may (in this order) capture a finished block into the
// shadow, emit one shadow word, do one k of 1,024 MACs, and store one io word of the next X tile.
// Bubbles (no X or weights yet, shadow busy) multiply by zero, so the accumulators never need a reset or an
// enable. The loop has no blocking FIFO access (weights: empty() then read_nb, emit: write_nb, X: read_nb), so
// the pipeline never stalls: no stall enable fans out to the 49k accumulator and 44k shadow flip-flops, and the
// loop's control decisions (capture, exit) use only the state registered at the start of the clock.
//
// 250 MHz structure (review T2: the placed integrated top at 4.0 ns failed on the buffer reads and on the
// capture enable):
//  - Buffer reads come from registered URAM outputs (latency 2: the URAM's OREG) and every X array is exactly one
//    URAM (K_MAX words), so no depth multiplexer sits behind a URAM output. Every URAM output (all four X arrays
//    of a bank, both weight sources) goes straight into a flip-flop (stage R: xrr, wrf, wrb); the (half, block)
//    4:1 select, the FIFO / re-use select and the bubble zeroing follow in the next clock, into the operand stage
//    xa / wa next to the buffers.
//  - Operand distribution (a systolic weight flow): the MAC rows form NG = TB / RG groups of RG tokens (RG = 1
//    by default: one group per token). Group g multiplies stage g + OPD - 1 of the delay lines xop / wop (stage
//    A, then OPD = 2 registers before group 0, one more per group), so its products, and its capture, run g
//    clocks behind group 0. Each weight register drives the RG DSPs of one group and the next stage; each X
//    operand register (xmac, the last stage of its token's line) the 32 DSPs of its token, and the registers
//    written from the buffer outputs (xa / wa) drive nothing but the next stage. xmac has a reset (ap_rst), so
//    Vivado keeps it out of the shift register (SRL) it builds from the untapped X stages and can replicate it. A block's group g is captured CAPD + g (CAPD = OPD + 2) clocks after its last
//    MAC decision, from the registered accumulators, as before. The capture enables are the NG stages of the
//    capture delay line capd: distinct registers by construction (each holds the decision of another clock,
//    so neither HLS nor Vivado can merge them), each driving the RG x 32 x 43 shadow flip-flops of its group
//    (1,376 at RG = 1, i.e. 32 shadow values per enable) instead of one enable of 44,032.
//  - The operand delay lines, the capture flags and the shadow are persistent (C16_STATE: static; the C model
//    keeps one copy per thread) and are never written outside the main loop: no loop-entry initialisation
//    (a synchronous reset of every chain register from the loop-start signal) and no loop-carried phi
//    (HLS gates the update of a loop-carried register with the loop's exit flag, a LUT in front of every
//    clock enable), so each chain register is enabled by its pipeline stage's own enable register only. The
//    first products of a call are zero because the X chain is: xa is 0 in every clock without a live MAC, and
//    every call ends with at least CAPD + EROWS + EDONE > NST + 1 such clocks (the last block's emit), which
//    shift zeros through every X stage; static storage starts at zero. The weight chain may hold anything (it
//    is always multiplied by a zero X entry of the same clock of origin until real data arrive). A hardware
//    reset in the middle of a call (ap_rst while compute16 runs) would break that invariant for the next call:
//    re-program or run one call with N = 1 after such a reset (FSTREAM_C16_RESET=1 resets the X chain with
//    ap_rst instead, at the cost of ~9k reset loads).
//  - The emit starts one clock after group 0's capture and takes token 0 from the shadow through the same row
//    multiplexer as every other row (no accumulator -> emit word path: with one, HLS drops the DSP input
//    registers of token 0's MACs). Token a is read first 2a + 1 clocks after group 0's capture, after its
//    group's capture (g = a / RG <= a <= 2a), so the shadow is still read in program order after its write.
//  - The buffer writes (X fill, weight re-use copy) are issued one clock after their decision, from registered
//    address, data and enable: the URAM enables no longer depend on a FIFO status of the same clock. The X fill
//    keeps SETTLE clocks to the first read, the weight copy KMIN.
// The arithmetic and the order of every value written to es are unchanged; only clocks are added. Per call: a
// block's last MAC decision to its first emitted row takes 7 instead of 3 loop iterations (+4; the main loop's
// pipeline depth is 4 instead of 5, so about +3 clocks per call in hardware). Per block: the shadow turnaround
// (last row into es -> next block's first row) grows from 10 to 14 clocks; it costs nothing while the dequantizer
// paces the emit (es holds 4 words = 16 dequantizer clocks), and the C model, whose es never fills, shows it
// on blocks of K < ~80.
#if defined(__VITIS_HLS__)
#define C16_STATE static
#else
#define C16_STATE static thread_local
#endif
constexpr int XSUB = 2 * NBX;            // X arrays per bank: (half, block), one URAM of K_MAX words each
#ifndef FSTREAM_RG
#define FSTREAM_RG 1
#endif
constexpr int RG = FSTREAM_RG;           // MAC rows (tokens) per operand group (1: one capture enable per token)
constexpr int NG = TB / RG;              // operand groups: group g runs g clocks behind group 0
#ifndef FSTREAM_C16_RESET
#define FSTREAM_C16_RESET 0
#endif
#ifndef FSTREAM_OPD
#define FSTREAM_OPD 2
#endif
constexpr int OPD = FSTREAM_OPD;         // operand registers between stage A and group 0's DSPs
constexpr int NST = NG + OPD - 1;        // operand delay-line stages: group g multiplies stage g + OPD - 1
                                         // (for X: xmac, loaded from stage g + OPD - 2)
constexpr int CAPD = OPD + 3;            // clocks from a block's last MAC decision to group 0's capture
constexpr int NCAPD = CAPD + NG - 1;     // capture delay line: capd[i] = a capture decided i + 1 clocks ago
static_assert(TB % RG == 0, "RG must divide the block");
static_assert(NCAPD > CAPD, "the emit starts one clock after group 0's capture");
// FSTREAM_SHADOW_SHIFT=1 (routing round 4): the shadow is a shift chain of EROWS emit words (word w = token w / 2,
// lanes 16 (w % 2) .. + 15, the emit order). The old emit read word er1 of the 64 through a 64:1 multiplexer of
// 688 bits (44,032 wires from the whole DSP array into one place: the congestion hot spot of the routed builds).
// Now a capture loads every word in place (each shadow flip-flop from its own accumulator, as before) and an emit
// event moves every word one place towards word 0 (word w <= word w + 1: each flip-flop is fed by its accumulator
// or by its neighbour word only) while word 0 goes into a 2-word output queue (q0, q1) in front of es. The emit
// starts only after the block's LAST group is captured (one clock after capd[NCAPD - 1]: + NG - 1 clocks per
// block against the old start one clock after group 0), so a capture never meets a moving chain. The event
// enables are registered (decided one clock ahead from the queue fill) and split per token group (shg[g]: the
// words of group g still carry data for event s <= EROWS - 2 - 2 RG g), so each drives 2 RG x 16 x 43 = 1,376
// flip-flops (like capd) and no FIFO status of the same clock reaches the 44k shadow enables. The emit-done event
// (EDONE, sbusy) is still the block's last word written to es. Same values in the same order on es.
#ifndef FSTREAM_SHADOW_SHIFT
#define FSTREAM_SHADOW_SHIFT 1
#endif
// FSTREAM_XOVL=1 (speed round L8: the X prefill of single-tile records): no prefill loop. The main loop's fill side
// stages tile 0 like any other tile, and the MAC side may run tile t before its X is complete, one X chunk (XCK
// k of one block, the transposer's 64-k unit) at a time: a chunk becomes usable SETTLE clocks after its last word
// was decided (the delay line cdl, beside fdl), and the MAC side counts the chunks of the oldest incomplete tile it
// has seen (xsc) against the chunks of the current tile it has finished (xmc, counted while !am1). xok (registered,
// decided at the end of the clock from the next values) replaces am1 in the MAC decision: am1 || xsc > xmc.
// Group 0 of tile t then runs at the fill rate (one io word a clock) and the X read of a single-tile record
// overlaps its first group's MACs. Same products in the same order on es; only clocks change. 0: unchanged.
// New with it: bubbles inside a group's block 0 (waiting for a chunk). Their weights are wbuf[k] (wr_take = 0), a word
// that may never have been written since configuration; as every bubble operand it is multiplied by a zero X entry
// (UltraRAM powers up to zero, so the value is finite on silicon). RTL simulation: the HLS URAM model has no initial
// block, so such a word reads as X and X * 0 is X in the DSP model; simulate with the RAM zero-initialized (the
// URAM's power-up state; rtlsim_hang/wbuf_zero_sim.v).
#ifndef FSTREAM_XOVL
#define FSTREAM_XOVL 0
#endif
#if FSTREAM_XOVL
constexpr int XCK = 64;  // k per X chunk (gemm_contract.h CK)
#ifdef __VITIS_HLS__
typedef ap_uint<9> XcCnt;  // chunks per tile: <= NBX * K_MAX / XCK = 256
#else
typedef int XcCnt;
#endif
#endif
#include "int16_fanout.h"  // FSTREAM_FANOUT (control fan-out copies, default 0)

// FSTREAM_CASCADE=1 (timing round 3, congestion in the DSP columns): the MAC array is 32 columns (one per lane) of
// 32 DSP48E2 (one per token), hls/cascade/mac_col32.v, an RTL blackbox (hls/cascade/mac_col32.json). The weight
// delay line of a lane IS the A registers of its column: DSP a's A2 register holds what wop[a] held, and the
// next DSP loads it over ACOUT -> ACIN (dedicated cascade wires, no fabric net, no fabric flip-flop). The X operand
// register of token a (xmac) is the DSP's own B2 register, loaded from the stage before it (xa for token 0,
// xop[a - 1][a] otherwise; one fabric register per token drives the 32 DSPs of its token, as xmac's source did),
// the product sits in M and the accumulator in P. Register for register (iteration j of the main loop):
//   A2_a(j) = wop[a](j), B2_a(j) = xmac_a(j + 1), M_a(j) = xmac_a(j) * wop[a + 1](j), P_a(j) = acc_a after j - 1,
// so P_a is exactly the old acc (the capture reads it as before) and every product is the old one in the same
// clock. Iteration 0 of a call resets P (RSTP, the old acc = 0; its product is 0: the X chain is zero between
// calls). Outputs, clocks and II are unchanged; only where the registers sit changes. RG = 1 only (one DSP per
// delay stage), OPD = 2.
#ifndef FSTREAM_CASCADE
#define FSTREAM_CASCADE 0
#endif
#if FSTREAM_CASCADE
static_assert(RG == 1, "FSTREAM_CASCADE: one token per operand group (one cascade stage per DSP)");
static_assert(OPD == 2, "FSTREAM_CASCADE: DSP 0 loads its A2 (= wop[0]) from wa, its B2 from a register");
// The registers of one column (the C model of mac_col32.v, one DSP48E2 per token): A2 (weight), B2 (X), M (the
// product, kept as its two operands: the same bits), P (the accumulator).
struct ColRegs {
  I16 a2[TB], b2[TB], ma[TB], mb[TB];
  Acc p[TB];
#if FSTREAM_FANOUT
  bool clrq;  // mac_col32_fo.v clr_q: the column's own copy of clr, which drives its RSTP pins
#endif
};
// One clock of a column: returns P (the registers before the edge) in pout, then clocks every register.
static inline void col_step(ColRegs& s, const I16& w_in, const I16 x_in[TB], bool clr, Acc pout[TB]) {
  for (int a = 0; a < TB; a++) {
    pout[a] = s.p[a];
#if FSTREAM_FANOUT
    if (s.clrq) {  // RSTP = clr_q: the reset one (enabled) clock after clr
#else
    if (clr) {
#endif
      s.p[a] = 0;  // RSTP
    } else {
      acc_add(s.p[a], s.ma[a], s.mb[a]);  // P <= P + M (ALUMODE 0, OPMODE W=0 Z=P Y=M X=M)
    }
    s.ma[a] = s.a2[a];  // M <= A2 * B2
    s.mb[a] = s.b2[a];
    s.b2[a] = x_in[a];  // B2 <= B (direct)
  }
  for (int a = TB - 1; a > 0; a--) s.a2[a] = s.a2[a - 1];  // A2 <= ACIN = ACOUT of DSP a - 1 (ACASCREG = AREG = 1)
  s.a2[0] = w_in;                                          // DSP 0: A2 <= A (direct)
#if FSTREAM_FANOUT
  s.clrq = clr;  // clr_q <= clr
#endif
}
#if FSTREAM_FANOUT == 2
static_assert(FSTREAM_SHADOW_SHIFT, "FSTREAM_FANOUT=2: the pairs hold the shadow chain (FSTREAM_SHADOW_SHIFT=1)");
// The registers of one column pair (the C model of cascade/mac_pair.v; pair j = lanes j and j + 16): the two
// columns, the pair's shadow chain (word w: token w / 2, lane j + 16 (w % 2), i.e. emit value j of word w) and the
// pair's copies of the capture (capq[a]: token a's two words) and shift (shq) enables.
constexpr int NPAIR = LANES / 2;
struct PairRegs {
  ColRegs c[2];
  Cap sh[EROWS];
  bool capq[TB], shq;
};
// One clock of a pair: returns the chain head (emit value j of this clock's word 0) and clocks every register:
// a capture loads token a's two words from P of the two columns (before the edge, as the shadow did), an emit event
// moves every word one place towards the head (word EROWS - 1 holds), cap_in / sh_in are the next clock's flags.
static inline Cap pair_step(PairRegs& s, const I16& w_lo, const I16& w_hi, const I16 x_in[TB], bool clr,
                            const bool cap_in[TB], bool sh_in) {
  const Cap out = s.sh[0];
  Cap nx[EROWS];
  for (int w = 0; w < EROWS; w++) {
    if (s.capq[w / 2])
      nx[w] = cap_of(s.c[w % 2].p[w / 2]);
    else if (s.shq && w + 1 < EROWS)
      nx[w] = s.sh[w + 1];
    else
      nx[w] = s.sh[w];
  }
  for (int w = 0; w < EROWS; w++) s.sh[w] = nx[w];
  for (int a = 0; a < TB; a++) s.capq[a] = cap_in[a];
  s.shq = sh_in;
  Acc pa[TB];
  col_step(s.c[0], w_lo, x_in, clr, pa);
  col_step(s.c[1], w_hi, x_in, clr, pa);
  return out;
}
#endif
#include "int16_pdrain.h"  // FSTREAM_PDRAIN (default 0)
#ifdef __VITIS_HLS__
typedef ap_uint<16 * TB> ColX;  // x_in: token a in bits [16a+15:16a]
typedef ap_uint<CW * TB> ColP;  // P[42:0] of DSP a in bits [43a+42:43a] (1,376 bits: AP_INT_MAX_W=2048, see below)
static_assert(AP_INT_MAX_W >= CW * TB, "FSTREAM_CASCADE: build with -DAP_INT_MAX_W=2048 (run_float_hls.tcl does)");
#endif
#ifdef __SYNTHESIS__
}  // namespace fstream16
// The RTL blackbox (hls/cascade/mac_col32.json; global scope: HLS looks the JSON's c_function_name up unqualified).
// ap_ctrl_none, latency 0, II 1, and every port a wire: HLS accepts an ap_ctrl_none blackbox in a pipeline only
// with wire ports, and an output passed by reference needs a valid signal (ap_vld), so the 32 captures come back
// as the return value (ap_return): P[42:0] of every DSP before this clock's edge, then every register is clocked,
// as fstream16::col_step. ap_ce: HLS drives it with the pipeline's stage enable, which is 1 in every clock (the main
// loop never stalls), so the DSPs are also clocked in the clocks between calls and while the pipeline fills (HLS
// schedules the call in the last of the 4 stages: 3 fill clocks, the first with clr = 0, then two with clr = 1).
// Those clocks shift the held wa into the A registers and load the held X into B2; the X line is zero at both ends
// of a call and P is reset by iteration 0, so the outputs do not change (checked: the host model with these extra
// clocks gives the same bits on every case; build/brief/r3e of the main repo).
ap_uint<43 * 32> fstream16_mac_col32(ap_int<16> w_in, ap_uint<16 * 32> x_in, ap_uint<1> clr);
#if FSTREAM_FANOUT == 2
// FSTREAM_FANOUT=2: the pair blackbox (hls/cascade/mac_pair.json), the same protocol; returns the chain head.
ap_uint<43> fstream16_mac_pair(ap_int<16> w_lo, ap_int<16> w_hi, ap_uint<16 * 32> x_in, ap_uint<1> clr,
                               ap_uint<32> cap_in, ap_uint<1> sh_in);
#endif
#if FSTREAM_PDRAIN
// FSTREAM_PDRAIN=1: the drain pair blackbox (hls/cascade/mac_pd.json, int16_pdrain.h); returns the emit head.
ap_uint<43> fstream16_mac_pd(ap_int<16> w_lo, ap_int<16> w_hi, ap_uint<16 * 32> x_in, ap_uint<1> ld_in,
                             ap_uint<32> cap_in, ap_uint<1> sh_in, ap_uint<1> clr);
#endif
namespace fstream16 {
#endif
#endif

static void compute16(Fifo16<WPort>& s0, Fifo16<WPort>& s1, Fifo16<WPort>& s2, Fifo16<WPort>& s3,
                      Fifo16<IoWord>& xs, Fifo16<EWord>& es, int groups, int K, int nblk, int ntiles) {
#ifdef __VITIS_HLS__
  XWord xbuf[XB][XSUB][K_MAX];  // [bank][half * NBX + block][k]: 4 tokens per word
#pragma HLS BIND_STORAGE variable = xbuf type = ram_s2p impl = uram latency = 2
#pragma HLS ARRAY_PARTITION variable = xbuf complete dim = 1
#pragma HLS ARRAY_PARTITION variable = xbuf complete dim = 2
#if FSTREAM_NBX > 1
  WPort wbuf[PORTS][K_MAX];  // the current group's weights, for blocks 1..NBX-1
#pragma HLS BIND_STORAGE variable = wbuf type = ram_s2p impl = uram latency = 2
#pragma HLS ARRAY_PARTITION variable = wbuf complete dim = 1
#endif
#else
  std::vector<XWord> xv((size_t)XB * XSUB * K_MAX);
  XWord(*xbuf)[XSUB][K_MAX] = (XWord(*)[XSUB][K_MAX])xv.data();
#if FSTREAM_NBX > 1
  std::vector<WPort> wv((size_t)PORTS * K_MAX);
  WPort(*wbuf)[K_MAX] = (WPort(*)[K_MAX])wv.data();
#endif
#endif
#if !FSTREAM_CASCADE
  Acc acc[TB][LANES];
#pragma HLS ARRAY_PARTITION variable = acc complete dim = 0
#endif
#if FSTREAM_FANOUT != 2
  C16_STATE Cap shadow[TB][LANES];  // persistent (see C16_STATE): every row is captured before it is emitted
#pragma HLS ARRAY_PARTITION variable = shadow complete dim = 0
#endif
  WPort wcur[PORTS];
#pragma HLS ARRAY_PARTITION variable = wcur complete
#if !FSTREAM_CASCADE
zero_a:
  for (int a = 0; a < TB; a++) {
#pragma HLS UNROLL
    for (int l = 0; l < LANES; l++) {
#pragma HLS UNROLL
      acc[a][l] = 0;  // the only reset: block sums are differences of captures
    }
  }
#endif
  for (int q = 0; q < PORTS; q++) {
#pragma HLS UNROLL
    wcur[q] = WPort();
  }

#if !FSTREAM_XOVL
  // tile 0 before the MACs start
  const int nb0 = blocks_of_tile(nblk, 0);
  // nb0 * K * XW_K without a multiplier (nb0 <= NBX <= 4: shifts and adds; a DSP multiply here was a timing path
  // from the call arguments)
  int pre_n = 0;
  for (int j = 0; j < 3; j++) {
#pragma HLS UNROLL
    if ((nb0 >> j) & 1) pre_n += K << j;
  }
  pre_n = pre_n * XW_K;
  int pb = 0, pk = 0, pq = 0;
prefill:
  for (int i = 0; i < pre_n; i++) {
#pragma HLS PIPELINE II = 1
    const IoWord v = xs.read();
    xbuf[2 * pq][pb][pk] = io_half(v, 0);  // half 0, block pb
    xbuf[2 * pq + 1][pb][pk] = io_half(v, 1);
    if (pq == XW_K - 1) {
      pq = 0;
      if (pk == K - 1) {
        pk = 0;
        pb++;
      } else {
        pk++;
      }
    } else {
      pq++;
    }
  }
#endif

  const int klast = (K < KMIN ? KMIN : K) - 1;  // blocks of K < KMIN pad with zero products
  const int kfill_last = K - 1, groups_m1 = groups - 1;
  const int last_nbt_m1 = blocks_of_tile(nblk, ntiles - 1) - 1;  // the last tile may have fewer blocks
  // Three sides, each deciding from its own registered state: the MACs (and the capture at a block's last MAC),
  // the emit (shadow -> es, paced by es), the X fill (xs -> the free half). The MAC side sees the other two
  // through delay lines (EDONE, SETTLE clocks), so no decision depends on a FIFO status of the same clock on
  // another side, and the shadow is read in program order after its write (no forwarding muxes).
  int g = 0, b = 0, k = 0;                       // MAC position in tile t
  bool kin = true, kend = klast == 0;            // k < K, k == klast (flags: no compare on the decision path)
  int tleft = ntiles - 1;                        // tiles after t
  int nbt_m1 = ntiles == 1 ? last_nbt_m1 : NBX - 1;  // blocks of tile t, minus one
  bool b0 = true, bend = nbt_m1 == 0;            // b == 0, b == nbt_m1
  bool gend = groups_m1 == 0, tlast = ntiles == 1;  // g == groups - 1, tleft == 0
  bool thalf = false;                            // X half of tile t (t & 1)
  bool done = false;
  bool sbusy = false;                            // MAC side: the shadow holds a block (until EDONE after its emit)
#if FSTREAM_PDRAIN
  // FSTREAM_PDRAIN (int16_pdrain.h): the drained buffer has two halves (nbuf: blocks captured and not yet EDONE
  // after their emit; sfull: nbuf == 2, sbusy: nbuf != 0), the drain stall (dsc clocks left, dz: none), the k = 0
  // flag (k0) and its line to the pairs (ldr, lda: beside live_r, xa), the blocks drained and not yet emitted (pend)
  int nbuf = 0;
  bool sfull = false;
  int dsc = 0;
  bool dz = true;
  bool k0 = true, ldr = false, lda = false;
  int pend = 0;
#endif
  bool edl[EDONE];                               // emit-done events of the last EDONE clocks
#pragma HLS ARRAY_PARTITION variable = edl complete
#if FSTREAM_SHADOW_SHIFT
  bool emitting = false;                         // emit side: a block is in the chain / the queue, still to go
  int ecnt = EROWS;                              // emit events decided for this block (EROWS: all)
  bool shp = false;                              // an emit event in this clock: word 0 -> queue, chain shifts
#if FSTREAM_FANOUT != 2
  bool shg[NG];                                  // the same event's shift enable of group g's words
#pragma HLS ARRAY_PARTITION variable = shg complete
  for (int i = 0; i < NG; i++) {
#pragma HLS UNROLL
    shg[i] = false;
  }
#endif
  EWord q0 = EWord(), q1 = EWord();              // output queue: q0 is offered to es (an output register)
  int qn = 0;                                    // words in the queue (0..2)
#else
  bool emitting = false;                         // emit side: obuf holds shadow row er, still to go
  int er = EROWS - 1;                            // shadow row in obuf (EROWS - 1 between blocks: er1 = row 0)
  EWord obuf = EWord();                          // the emit word being offered to es (an output register)
#endif
#if FSTREAM_XOVL
  // FSTREAM_XOVL: no prefill, the fill side starts at tile ft = 0 (= t), the MAC side waits for its chunks
  bool a1f = false, a2f = false;                 // fill side: ft - t >= 1, ft - t == 2
  bool am1 = false, am2 = false;                 // MAC side: the same, a fill counting SETTLE clocks after it ends
  bool cdl[SETTLE];                              // chunk-done events of the last SETTLE clocks (fdl: the tile's last)
#pragma HLS ARRAY_PARTITION variable = cdl complete
  for (int i = 0; i < SETTLE; i++) {
#pragma HLS UNROLL
    cdl[i] = false;
  }
  XcCnt xsc = 0;                                 // MAC side: chunks seen of the oldest incomplete tile
  XcCnt xmc = 0;                                 // MAC side: chunks of tile t finished (while !am1)
  bool xok = false;                              // am1 || xsc > xmc (registered)
#else
  bool a1f = true, a2f = false;                  // fill side: ft - t >= 1, ft - t == 2
  bool am1 = true, am2 = false;                  // MAC side: the same, a fill counting SETTLE clocks after it ends
#endif
  bool fdl[SETTLE];                              // fill-done events of the last SETTLE clocks
#pragma HLS ARRAY_PARTITION variable = fdl complete
#if FSTREAM_XOVL
  int fleft = ntiles;                            // tiles still to fill, from ft on
  bool fmore = true;                             // fleft > 0
#else
  int fleft = ntiles - 1;                        // tiles still to fill, from ft on
  bool fmore = ntiles > 1;                       // fleft > 0
#endif
  bool fklast = kfill_last == 0;                 // fk == kfill_last
  int fb = 0, fk = 0, fq = 0;                    // fill position in tile ft (block, k, io word)
#if FSTREAM_XOVL
  bool fhalf = false;                            // X half of tile ft
  int fnb_m1 = ntiles == 1 ? last_nbt_m1 : NBX - 1;  // blocks of tile ft, minus one
#else
  bool fhalf = true;                             // X half of tile ft
  int fnb_m1 = ntiles == 2 ? last_nbt_m1 : NBX - 1;  // blocks of tile ft, minus one
#endif
  bool fqlast = false, fblast = fnb_m1 == 0;     // fq == XW_K - 1, fb == fnb_m1
  int tage = SETTLE;                             // clocks since tile t started (saturating at SETTLE)
  bool tsettled = true;                          // tage >= SETTLE: the reads of tile t - 1 are done
  // MAC operands: stage A beside the buffers (xa gated by live: bubbles multiply by zero), then the per-group
  // delay lines; row a of group g = a / RG multiplies xop[g][a] by wop[g][l] (the DSP's A / B inputs).
  C16_STATE I16 xa[TB], wa[LANES];
#pragma HLS ARRAY_PARTITION variable = xa complete
#pragma HLS ARRAY_PARTITION variable = wa complete
#if FSTREAM_CASCADE
  // the weight line is in the DSPs' A registers, xmac in their B2 registers (see FSTREAM_CASCADE)
  C16_STATE I16 xop[NST][TB];
#pragma HLS ARRAY_PARTITION variable = xop complete dim = 0
#if FSTREAM_PDRAIN
  // pd_run (int16_pdrain.h, resync): 1 from the call's second iteration to its exit iteration; pv, its value read
  // by an iteration, gates the pairs' ld_in / cap_in / sh_in and drives their clr (!pv). Reset by ap_rst, written 0
  // by the exit iteration: outside the iterations (idle clocks, fill clocks) its pipeline copies hold 0.
  C16_STATE bool pd_run;
#pragma HLS RESET variable = pd_run
#endif
#if !defined(__SYNTHESIS__)
#if FSTREAM_PDRAIN
  C16_STATE PdRegs pds[NPAIR];  // the C model of the 16 drain pairs (the hardware: mac_pd.v)
#elif FSTREAM_FANOUT == 2
  C16_STATE PairRegs prs[NPAIR];  // the C model of the 16 column pairs (the hardware: mac_pair.v)
#else
  C16_STATE ColRegs colr[LANES];  // the C model of the 32 columns (the hardware: mac_col32.v)
#endif
#endif
#else
  C16_STATE I16 xop[NST][TB], wop[NST][LANES];
#pragma HLS ARRAY_PARTITION variable = xop complete dim = 0
#pragma HLS ARRAY_PARTITION variable = wop complete dim = 0
#endif
  // stage R registers (see the main loop, step 1)
  C16_STATE XWord xrr[XB][XSUB];
#pragma HLS ARRAY_PARTITION variable = xrr complete dim = 0
  C16_STATE WPort wrb[PORTS];
#pragma HLS ARRAY_PARTITION variable = wrb complete
#if FSTREAM_NBX > 1
  C16_STATE WPort wrf[PORTS];
#pragma HLS ARRAY_PARTITION variable = wrf complete
  C16_STATE bool wr_take;
#endif
  C16_STATE bool live_r;
  C16_STATE int xsub_r;
  // xmac: the last X stage of each token (the DSP's A / B input, 32 DSPs each), kept out of the shift registers
  // that Vivado makes of the untapped X stages (an SRL output cannot be replicated; a flip-flop with a reset can)
#if FSTREAM_CASCADE
  // xb: the X register in front of the B2 registers of token a >= 1 (what was stage xop[a + OPD - 3][a]: the B2
  // register of the DSP is the old xmac); token 0 (OPD = 2) takes xa. One register drives the 32 DSPs of its token,
  // kept out of SRLs by its reset as xmac was.
  C16_STATE I16 xb[TB];
#pragma HLS ARRAY_PARTITION variable = xb complete
#pragma HLS RESET variable = xb
#else
  C16_STATE I16 xmac[TB];
#pragma HLS ARRAY_PARTITION variable = xmac complete
#pragma HLS RESET variable = xmac
#endif
#if FSTREAM_C16_RESET
#pragma HLS RESET variable = xa
#pragma HLS RESET variable = xop
#endif
#if FSTREAM_PDRAIN
  constexpr int NCAPX = NCAPD + 1;  // FSTREAM_PDRAIN: the emit starts from capd[NCAPD] (+ pend: 2 clocks later)
  C16_STATE bool capd[NCAPX];  // capd[i]: a capture decided i + 1 clocks ago; group g captures at capd[CAPD - 1 + g]
#else
  C16_STATE bool capd[NCAPD];  // capd[i]: a capture decided i + 1 clocks ago; group g captures at capd[CAPD - 1 + g]
#endif
#pragma HLS ARRAY_PARTITION variable = capd complete
  // registered buffer writes: decided in one clock, written in the next
  bool xw = false;  // an X fill word
  int xw_sub = 0, xw_k = 0, xw_q = 0;
  IoWord xw_v = IoWord();
#if FSTREAM_NBX > 1
  bool ww = false;  // the weight words of block 0 (for blocks 1..NBX-1)
  int ww_k = 0;
  WPort ww_v[PORTS];
#pragma HLS ARRAY_PARTITION variable = ww_v complete
  for (int q = 0; q < PORTS; q++) {
#pragma HLS UNROLL
    ww_v[q] = WPort();
  }
#endif
  for (int i = 0; i < EDONE; i++) {
#pragma HLS UNROLL
    edl[i] = false;
  }
  for (int i = 0; i < SETTLE; i++) {
#pragma HLS UNROLL
    fdl[i] = false;
  }
#if FSTREAM_CASCADE
  bool c16_first = true;  // this main-loop iteration is the call's first: the columns reset P (the old acc = 0)
#endif
#if FSTREAM_PDRAIN && (defined(CAS_RTL_CLOCKING) || defined(PD_IDLE_GARBAGE)) && !defined(__VITIS_HLS__)
  {  // TEST ONLY: the clocks the RTL gives the pairs outside the iterations (ap_ce = 1 always, the call in the last
     // of 4 stages): idle clocks and 3 fill clocks.
     // CAS_RTL_CLOCKING: what compute16 presents there (clr = 1, ld_in / cap_in / sh_in gated to 0, w / x held).
     // PD_IDLE_GARBAGE: the worst case, as if neither the gating nor the idle clr existed: random w, x, ld_in, cap_in,
     // sh_in and clr = 0 in every such clock; the resync of the call's first iteration must leave the outputs unchanged.
    C16_STATE unsigned seed = 12345;
    seed = seed * 1103515245u + 12345u;
    const int nidle = (seed >> 16) % 40;
    for (int c = 0; c < nidle + 3; c++) {
      I16 xin[TB], wl[NPAIR], wh[NPAIR];
      bool capb[TB];
      bool ldx = false, shx = false, clx = true;
      for (int a = 0; a < TB; a++) xin[a] = a + OPD - 2 == 0 ? xa[a] : xb[a];
      for (int j = 0; j < NPAIR; j++) {
        wl[j] = wa[j];
        wh[j] = wa[j + NPAIR];
      }
      for (int a = 0; a < TB; a++) capb[a] = false;
#if defined(PD_IDLE_GARBAGE)
      auto rnd = [&]() { seed = seed * 1103515245u + 12345u; return seed >> 8; };
      clx = false;
      ldx = rnd() & 1;
      shx = rnd() & 1;
      for (int a = 0; a < TB; a++) {
        xin[a] = (I16)(int)(rnd() & 0xFFFF) - 32768;
        capb[a] = (rnd() % 8) == 0;
      }
      for (int j = 0; j < NPAIR; j++) {
        wl[j] = (I16)(int)(rnd() & 0xFFFF) - 32768;
        wh[j] = (I16)(int)(rnd() & 0xFFFF) - 32768;
      }
      for (int j = 0; j < NPAIR; j++) pd_step(pds[j], wl[j], wh[j], xin, ldx, capb, shx, clx);
#else
      for (int j = 0; j < NPAIR; j++) pd_step(pds[j], wl[j], wh[j], xin, ldx, capb, shx, clx);
#endif
    }
  }
#endif
main:
  while (true) {
#pragma HLS PIPELINE II = 1
#pragma HLS DEPENDENCE variable = xbuf inter false
#pragma HLS DEPENDENCE variable = xbuf intra false
#if FSTREAM_NBX > 1
#pragma HLS DEPENDENCE variable = wbuf inter false
#pragma HLS DEPENDENCE variable = wbuf intra false
#endif
    // MAC side. The exit test is taken at the end of the body (a break here would put every register of the
    // body under !exit and turn the conditional capture into selects); in the exit clock nothing happens.
    const bool fin = done && !sbusy;
    // next values of the flags, from the registered counters, beside the decisions
    const bool kin_next = k + 1 < K, kend_next = k + 1 == klast;
    const bool bend_next = b + 1 == nbt_m1, gend_next = g + 1 == groups_m1;
    const int nbt_m1_next = tleft == 1 ? last_nbt_m1 : NBX - 1;  // of tile t + 1
#if FSTREAM_NBX > 1
    const bool need_w = kin && b0;  // block 0 takes the group's weights from the FIFOs, blocks 1.. from wbuf
#else
    const bool need_w = kin;  // every block reads the FIFOs (b0 unused)
    (void)b0;
#endif
    const bool wok = !need_w || (!s0.empty() && !s1.empty() && !s2.empty() && !s3.empty());
    // a block's last MAC also captures it, so it waits for a free shadow
#if FSTREAM_PDRAIN
    // FSTREAM_PDRAIN: no MAC in the PSTALL clocks after a block's last (the drain), and a block's last waits for a
    // free half of the drained buffer (fin: sbusy = nbuf != 0)
#if FSTREAM_XOVL
    const bool mac = !done && xok && wok && dz && !(kend && sfull);
#else
    const bool mac = !done && am1 && wok && dz && !(kend && sfull);
#endif
#else
#if FSTREAM_XOVL
    const bool mac = !done && xok && wok && !(kend && sbusy);
#else
    const bool mac = !done && am1 && wok && !(kend && sbusy);
#endif
#endif
    const bool live = mac && kin;
    const bool capture = mac && kend;
#ifndef __VITIS_HLS__
    sim_stats.clocks++;
    sim_stats.macs += mac;
    if (!done && !mac) {
#if FSTREAM_PDRAIN
      if (!dz || (kend && sfull))  // (the drain stall counts as shadow idle)
#else
      if (kend && sbusy)
#endif
        sim_stats.wait_cap++;
#if FSTREAM_XOVL
      else if (!xok)
#else
      else if (!am1)
#endif
        sim_stats.wait_x++;
      else
        sim_stats.wait_w++;
    }
#endif

    // 0. the buffer writes decided in the last clock (registered address, data and enable)
    if (xw) {
      xbuf[2 * xw_q][xw_sub][xw_k] = io_half(xw_v, 0);
      xbuf[2 * xw_q + 1][xw_sub][xw_k] = io_half(xw_v, 1);
    }
#if FSTREAM_NBX > 1
    if (ww) {
      for (int q = 0; q < PORTS; q++) {
#pragma HLS UNROLL
        wbuf[q][ww_k] = ww_v[q];
      }
    }
#endif

    // 1. one k of the current block. X / weight buffer addresses are registered fields (array: half, block; word:
    //    k): no adder on the k path; a padding step of a K < KMIN block (k >= K) reads whatever is at k, times zero.
    const int kk = k;
    const int xsub = (thalf ? NBX : 0) | b;
    XWord xr[XB][XSUB];  // every X array of every bank: the (half, block) select happens a clock later, on xrr
    for (int u = 0; u < XB; u++) {
#pragma HLS UNROLL
      for (int j = 0; j < XSUB; j++) {
#pragma HLS UNROLL
        xr[u][j] = xbuf[u][j][kk];
      }
    }
#if FSTREAM_NBX > 1
    WPort wf[PORTS], wb[PORTS];  // the FIFO words (block 0) and the re-used words (blocks 1..)
#pragma HLS ARRAY_PARTITION variable = wf complete
#pragma HLS ARRAY_PARTITION variable = wb complete
    const bool wtake = live && need_w;
    for (int q = 0; q < PORTS; q++) {
#pragma HLS UNROLL
      wf[q] = WPort();
      wb[q] = wbuf[q][kk];
    }
    if (wtake) {  // the four FIFOs are filled in lock step (load_w16) and all non-empty here
      s0.read_nb(wf[0]);
      s1.read_nb(wf[1]);
      s2.read_nb(wf[2]);
      s3.read_nb(wf[3]);
    }
    ww = wtake;  // copied to wbuf in the next clock
    ww_k = kk;
    for (int q = 0; q < PORTS; q++) {
#pragma HLS UNROLL
      ww_v[q] = wf[q];
    }
#else
    if (live) {
      s0.read_nb(wcur[0]);
      s1.read_nb(wcur[1]);
      s2.read_nb(wcur[2]);
      s3.read_nb(wcur[3]);
    }
#endif
    // stage R (review T4): the buffer and FIFO words are registered as read (URAM OREG -> flip-flop, no logic),
    // the selects (X: half and block, weights: FIFO or re-use buffer) and the bubble zeroing come after it, into
    // xa / wa. xrr / wrf / wrb / wr_take / xsub_r / live_r hold the previous clock's words and decisions.
    I16 xnext[TB], wnext[LANES];
#pragma HLS ARRAY_PARTITION variable = xnext complete
#pragma HLS ARRAY_PARTITION variable = wnext complete
    for (int a = 0; a < TB; a++) {
#pragma HLS UNROLL
#if FSTREAM_PDRAIN
      // FSTREAM_PDRAIN: MAC row a holds token TB - 1 - a (the drain hands the tokens out in ascending order)
      xnext[a] = live_r ? x_lane(xrr[(TB - 1 - a) / 4][xsub_r], (TB - 1 - a) % 4) : (I16)0;
#else
      xnext[a] = live_r ? x_lane(xrr[a / 4][xsub_r], a % 4) : (I16)0;
#endif
    }
    for (int l = 0; l < LANES; l++) {
#pragma HLS UNROLL
#if FSTREAM_NBX > 1
      wnext[l] = w_lane16(wr_take ? wrf[l / FL] : wrb[l / FL], l % FL);
#else
      wnext[l] = w_lane16(wrb[l / FL], l % FL);
#endif
    }
    for (int u = 0; u < XB; u++) {
#pragma HLS UNROLL
      for (int j = 0; j < XSUB; j++) {
#pragma HLS UNROLL
        xrr[u][j] = xr[u][j];
      }
    }
    for (int q = 0; q < PORTS; q++) {
#pragma HLS UNROLL
#if FSTREAM_NBX > 1
      wrf[q] = wf[q];
      wrb[q] = wb[q];
#else
      wrb[q] = wcur[q];
#endif
    }
#if FSTREAM_NBX > 1
    wr_take = wtake;
#endif
    xsub_r = xsub;
    live_r = live;
    // 2. the MAC pipeline (review R1): this clock's operands go into registers (xa, wa beside the buffers), the
    //    delay lines move them one group on (xop, wop: the DSP's A / B inputs come from flip-flops), the products
    //    of the operands registered in earlier clocks go into acc (acc <= acc + xop * wop: the DSP's P register
    //    with its own Z = P feedback). Group g of a block is captured from the registered acc CAPD + g clocks
    //    after the block's last MAC decision, i.e. from the P register's output (never from the adder output),
    //    before this clock's add.
#if FSTREAM_FANOUT == 2
    // FSTREAM_FANOUT=2: the columns and the shadow are the 16 pairs (cascade/mac_pair.v), called in step 3 once this
    // clock's emit event is decided; here their inputs are taken from the operand registers before this clock's
    // update, as the column calls below take them: token a's X (xin) and lane l's weight (wcol).
    I16 xin[TB], wcol[LANES];
#pragma HLS ARRAY_PARTITION variable = xin complete
#pragma HLS ARRAY_PARTITION variable = wcol complete
    for (int a = 0; a < TB; a++) {
#pragma HLS UNROLL
      xin[a] = a + OPD - 2 == 0 ? xa[a] : xb[a];
    }
    for (int l = 0; l < LANES; l++) {
#pragma HLS UNROLL
      wcol[l] = wa[l];
    }
    const bool clr_now = c16_first;
    c16_first = false;
#if FSTREAM_PDRAIN
    // resync (int16_pdrain.h): pv gates the pairs' ld_in / cap_in / sh_in; clr = !pv (the first iteration and every
    // clock outside the iterations) || the call's first-iteration flag
    const bool pv = pd_run;
    pd_run = !fin;
    const bool clr_pd = clr_now || !pv;
    const bool ld_now = lda;  // row 0 multiplies the k = 0 operands two clocks later (pd_step: lc, OPMODEREG)
    lda = ldr;
    ldr = mac && k0;
#endif
#elif FSTREAM_CASCADE
    // the 32 columns: lane l's weight enters DSP 0 from wa (A2 = wop[0]); token a's X enters every DSP of the
    // token from X stage T = a + OPD - 2 (xa, or xb ~ xop[T - 1]) into B2 (= the old xmac of the next clock).
    // ccap: P of every DSP before this clock's edge, i.e. the old acc (read by the capture below, as before).
    Cap ccap[TB][LANES];
#pragma HLS ARRAY_PARTITION variable = ccap complete dim = 0
    {
      I16 xin[TB];
#pragma HLS ARRAY_PARTITION variable = xin complete
      for (int a = 0; a < TB; a++) {
#pragma HLS UNROLL
        xin[a] = a + OPD - 2 == 0 ? xa[a] : xb[a];
      }
#ifdef __VITIS_HLS__
      ColX xp = 0;
      for (int a = 0; a < TB; a++) {
#pragma HLS UNROLL
        xp.range(16 * a + 15, 16 * a) = (ap_uint<16>)xin[a];
      }
#endif
      for (int l = 0; l < LANES; l++) {
#pragma HLS UNROLL
#ifdef __VITIS_HLS__
#ifdef __SYNTHESIS__
        const ColP cp = ::fstream16_mac_col32(wa[l], xp, c16_first ? 1 : 0);
#else
        ColP cp = 0;
        {  // the C model behind the same packed ports
          I16 xu[TB];
          Acc pa[TB];
          for (int a = 0; a < TB; a++) xu[a] = (I16)xp.range(16 * a + 15, 16 * a);
          col_step(colr[l], wa[l], xu, c16_first, pa);
          for (int a = 0; a < TB; a++) cp.range(CW * a + CW - 1, CW * a) = cap_of(pa[a]);
        }
#endif
        for (int a = 0; a < TB; a++) {
#pragma HLS UNROLL
          ccap[a][l] = (Cap)cp.range(CW * a + CW - 1, CW * a);
        }
#else
        Acc pa[TB];
        col_step(colr[l], wa[l], xin, c16_first, pa);
        for (int a = 0; a < TB; a++) ccap[a][l] = cap_of(pa[a]);
#endif
      }
    }
    c16_first = false;
#define C16_CAPV(a, l) ccap[a][l]  // the capture source: P of DSP (a, l) before this clock's edge (ap_return)
#else
#define C16_CAPV(a, l) cap_of(acc[a][l])  // the capture source: the registered accumulator
#endif
#if FSTREAM_FANOUT == 2
    // (the shadow is in the pairs: step 3)
#elif FSTREAM_SHADOW_SHIFT
    // the emit event of this clock (decided last clock): word 0 to the queue (below), every word w <= w + 1, or
    // a capture of group g's words from their accumulators (FSTREAM_CASCADE: from their DSPs' P outputs, the
    // blackbox's ap_return): one write per shadow register and clock, from the registered values (sv). Never both
    // in one clock (the emit starts after the block's last group is captured; the next block captures after its
    // emit).
    Cap sv[TB][LANES];
#pragma HLS ARRAY_PARTITION variable = sv complete dim = 0
    for (int a = 0; a < TB; a++) {
#pragma HLS UNROLL
      for (int l = 0; l < LANES; l++) {
#pragma HLS UNROLL
        sv[a][l] = shadow[a][l];
      }
    }
    EWord w0;
    for (int j = 0; j < EW; j++) {
#pragma HLS UNROLL
      ew_set(w0, j, sv[0][j]);
    }
    for (int a = 0; a < TB; a++) {
#pragma HLS UNROLL
      for (int l = 0; l < LANES; l++) {
#pragma HLS UNROLL
        const int w = 2 * a + l / EW, w1 = w + 1 < EROWS ? w + 1 : w;  // word w and its neighbour (the last: itself)
        const int gg = a / RG;
        if (capd[CAPD - 1 + gg]) {
          shadow[a][l] = C16_CAPV(a, l);
        } else if (shg[gg]) {
          shadow[a][l] = sv[w1 >> 1][(w1 & 1) * EW + l % EW];
        }
      }
    }
#else
    const int er1 = (er + 1) & (EROWS - 1);  // the emit's next row, read before this clock's capture (below)
    EWord onext;
    for (int j = 0; j < EW; j++) {
#pragma HLS UNROLL
      ew_set(onext, j, shadow[er1 >> 1][(er1 & 1) * EW + j]);
    }
    for (int gg = 0; gg < NG; gg++) {
#pragma HLS UNROLL
      if (capd[CAPD - 1 + gg]) {
        for (int r = 0; r < RG; r++) {
#pragma HLS UNROLL
          for (int l = 0; l < LANES; l++) {
#pragma HLS UNROLL
            shadow[gg * RG + r][l] = C16_CAPV(gg * RG + r, l);
          }
        }
      }
    }
#endif
#undef C16_CAPV
#if FSTREAM_CASCADE
    for (int a = 0; a < TB; a++) {  // xb (token a, T = a + OPD - 2 >= 1) <= X stage T - 1
#pragma HLS UNROLL
      const int T = a + OPD - 2;
      if (T >= 1) xb[a] = T == 1 ? xa[a] : xop[T - 2][a];
    }
    for (int s = NST - 1; s > 0; s--) {  // the X delay line, last stage first: stage s feeds xb of T = s + 2
#pragma HLS UNROLL
      for (int a = (s - OPD + 4 > 0 ? s - OPD + 4 : 0); a < TB; a++) {  // tokens whose T - 2 is >= s
#pragma HLS UNROLL
        xop[s][a] = xop[s - 1][a];
      }
    }
    for (int a = 0; a < TB; a++) {
#pragma HLS UNROLL
      if (a + OPD - 2 >= 2) xop[0][a] = xa[a];
      xa[a] = xnext[a];
    }
    for (int l = 0; l < LANES; l++) {
#pragma HLS UNROLL
      wa[l] = wnext[l];
    }
#else
    for (int a = 0; a < TB; a++) {
#pragma HLS UNROLL
      for (int l = 0; l < LANES; l++) {
#pragma HLS UNROLL
        acc_add(acc[a][l], xmac[a], wop[a / RG + OPD - 1][l]);
      }
    }
    for (int a = 0; a < TB; a++) {  // the X operand registers: stage a / RG + OPD - 1 of token a's line
#pragma HLS UNROLL
      const int sl = a / RG + OPD - 1;
      xmac[a] = sl == 0 ? xa[a] : xop[sl - 1][a];
    }
    for (int s = NST - 1; s > 0; s--) {  // the delay lines, last stage first
#pragma HLS UNROLL
      for (int a = (s < OPD - 1 ? 0 : (s - OPD + 2) * RG); a < TB; a++) {  // tokens whose xmac stage is > s
#pragma HLS UNROLL
        xop[s][a] = xop[s - 1][a];
      }
      for (int l = 0; l < LANES; l++) {
#pragma HLS UNROLL
        wop[s][l] = wop[s - 1][l];
      }
    }
    for (int a = 0; a < TB; a++) {
#pragma HLS UNROLL
      xop[0][a] = xa[a];
      xa[a] = xnext[a];
    }
    for (int l = 0; l < LANES; l++) {
#pragma HLS UNROLL
      wop[0][l] = wa[l];
      wa[l] = wnext[l];
    }
#endif
#if FSTREAM_PDRAIN
    const bool cap_last = capd[NCAPD];  // the block's token 0 is in the pairs' LUTRAM from the next clock on
#elif FSTREAM_SHADOW_SHIFT
    const bool cap_last = capd[NCAPD - 1];  // the block's last group is captured in this clock: the emit starts
#else
    const bool cap_now = capd[CAPD];  // group 0 (token 0) was captured in the last clock: the emit starts
#endif
#if FSTREAM_PDRAIN
    for (int i = NCAPX - 1; i > 0; i--) {
#else
    for (int i = NCAPD - 1; i > 0; i--) {
#endif
#pragma HLS UNROLL
      capd[i] = capd[i - 1];
    }
    capd[0] = capture;
#if FSTREAM_FANOUT == 2
    // 3. emit side, FSTREAM_FANOUT=2: the same decisions as below, with the shadow in the pairs. The event of the
    //    next clock (ev) does not depend on the words, so it is decided first and goes into the pairs (sh_in, their
    //    copy of shp), with the capture flags of the next clock (cap_in: capd[CAPD - 1 + g] after this clock's
    //    shift). The pairs return this clock's chain heads (w0, value j from pair j), which the event pushes.
    bool edone = false;
    bool wrote = false;
    if (qn != 0) wrote = es.write_nb(q0);
    const int qa = wrote ? qn - 1 : qn;
    const int qn1 = shp ? qa + 1 : qa;
    const bool last_out = emitting && ecnt == EROWS && !shp && qn1 == 0;  // the block's last word is in es
#if FSTREAM_PDRAIN
    // FSTREAM_PDRAIN: a drained block (pend) starts its emit when the previous one is out (two buffer halves)
    const bool begin = pend != 0 && !emitting;
    const int ec = begin ? 0 : ecnt;
    const bool ev = (begin || (emitting && ecnt != EROWS)) && qn1 <= 1;
#else
    const int ec = cap_last ? 0 : ecnt;  // never while emitting: the MAC side saw the shadow free
    const bool ev = (cap_last || (emitting && ecnt != EROWS)) && qn1 <= 1;
#endif
    EWord w0;
    {
#ifdef __VITIS_HLS__
      ColX xp = 0;
      for (int a = 0; a < TB; a++) {
#pragma HLS UNROLL
        xp.range(16 * a + 15, 16 * a) = (ap_uint<16>)xin[a];
      }
      ap_uint<TB> capin = 0;
      for (int a = 0; a < TB; a++) {
#pragma HLS UNROLL
#if FSTREAM_PDRAIN
        capin[a] = capd[CAPD - 1 + a / RG] && pv ? 1 : 0;
#else
        capin[a] = capd[CAPD - 1 + a / RG] ? 1 : 0;
#endif
      }
#else
      bool capb[TB];
#if FSTREAM_PDRAIN
      for (int a = 0; a < TB; a++) capb[a] = capd[CAPD - 1 + a / RG] && pv;
#else
      for (int a = 0; a < TB; a++) capb[a] = capd[CAPD - 1 + a / RG];
#endif
#endif
#if FSTREAM_PDRAIN
      const bool ld_g = ld_now && pv, ev_g = ev && pv;  // gated: 0 outside the iterations and in the first
#if !defined(__SYNTHESIS__)
      if (!pv) {  // the gating must not change a value: the first iteration's are 0
        bool any = ld_now || ev;
        for (int a = 0; a < TB; a++) any = any || capd[CAPD - 1 + a / RG];
        if (any) {
          fprintf(stderr, "compute16: PDRAIN first-iteration input not 0 (ld %d ev %d)\n", (int)ld_now, (int)ev);
          abort();
        }
      }
#endif
#endif
      for (int j = 0; j < NPAIR; j++) {
#pragma HLS UNROLL
#if FSTREAM_PDRAIN
#ifdef __SYNTHESIS__
        const Cap hj = (Cap)::fstream16_mac_pd(wcol[j], wcol[j + NPAIR], xp, ld_g ? 1 : 0, capin, ev_g ? 1 : 0,
                                               clr_pd ? 1 : 0);
#elif defined(__VITIS_HLS__)
        bool capb[TB];
        for (int a = 0; a < TB; a++) capb[a] = capin[a] == 1;
        const Cap hj = pd_step(pds[j], wcol[j], wcol[j + NPAIR], xin, ld_g, capb, ev_g, clr_pd);
#else
        const Cap hj = pd_step(pds[j], wcol[j], wcol[j + NPAIR], xin, ld_g, capb, ev_g, clr_pd);
#endif
#else
#ifdef __SYNTHESIS__
        const Cap hj = (Cap)::fstream16_mac_pair(wcol[j], wcol[j + NPAIR], xp, clr_now ? 1 : 0, capin, ev ? 1 : 0);
#elif defined(__VITIS_HLS__)
        bool capb[TB];
        for (int a = 0; a < TB; a++) capb[a] = capin[a] == 1;
        const Cap hj = pair_step(prs[j], wcol[j], wcol[j + NPAIR], xin, clr_now, capb, ev);
#else
        const Cap hj = pair_step(prs[j], wcol[j], wcol[j + NPAIR], xin, clr_now, capb, ev);
#endif
#endif
        ew_set(w0, j, hj);
      }
    }
    if (wrote) q0 = q1;
    if (shp) {
      if (qa == 0)
        q0 = w0;
      else
        q1 = w0;
    }
    shp = ev;
    ecnt = ev ? ec + 1 : ec;
    qn = qn1;
#if FSTREAM_PDRAIN
    pend = pend + (cap_last ? 1 : 0) - (begin ? 1 : 0);
    if (begin) {
#else
    if (cap_last) {
#endif
      emitting = true;
    } else if (last_out) {
      emitting = false;
      edone = true;
    }
#elif FSTREAM_SHADOW_SHIFT
    // 3. emit side: q0 goes to es (its write's own result pops the queue), this clock's event pushes word 0,
    //    and the next clock's event is decided from the queue fill after both (at most 1 word left: the push
    //    of the next clock fits), into registers (shp, shg): only these ~35 flip-flops see the FIFO handshake.
    bool edone = false;
    bool wrote = false;
    if (qn != 0) wrote = es.write_nb(q0);
    const int qa = wrote ? qn - 1 : qn;
    if (wrote) q0 = q1;
    if (shp) {
      if (qa == 0)
        q0 = w0;
      else
        q1 = w0;
    }
    const int qn1 = shp ? qa + 1 : qa;
    const bool last_out = emitting && ecnt == EROWS && !shp && qn1 == 0;  // the block's last word is in es
    const int ec = cap_last ? 0 : ecnt;  // never while emitting: the MAC side saw the shadow free
    const bool ev = (cap_last || (emitting && ecnt != EROWS)) && qn1 <= 1;
    for (int gg = 0; gg < NG; gg++) {
#pragma HLS UNROLL
      shg[gg] = ev && ec <= EROWS - 2 - 2 * RG * gg;  // group gg's words still carry data at event ec
    }
    shp = ev;
    ecnt = ev ? ec + 1 : ec;
    qn = qn1;
    if (cap_last) {
      emitting = true;
    } else if (last_out) {
      emitting = false;
      edone = true;
    }
#else
    // 3. emit side: obuf (shadow row er; r = 2 * token + half of the 32 lanes) goes to es; its write's own
    //    result advances the emit (a full() test would be hoisted to the start of the clock and then has to follow
    //    the previous clock's late write: II = 2). The next row (onext) was read from the registered er before
    //    the capture in program order, so only a 2:1 select follows the FIFO handshake.
    bool edone = false;
    if (emitting) {
      if (es.write_nb(obuf)) {
        if (er == EROWS - 1) {  // the block's last row: er stays, so the next block starts at er1 = 0
          emitting = false;
          edone = true;
        } else {
          er = er1;
          obuf = onext;
        }
      }
    }
    if (cap_now) {  // never while emitting: the MAC side saw the shadow free, EDONE clocks after its last row
      obuf = onext;  // row 0 (er1 = 0): token 0, lanes 0..15 of the block group 0 captured in the last clock
      emitting = true;
      er = 0;
    }
#endif
    const bool sfree = edl[EDONE - 1];
    for (int i = EDONE - 1; i > 0; i--) {
#pragma HLS UNROLL
      edl[i] = edl[i - 1];
    }
    edl[0] = edone;
#if FSTREAM_PDRAIN
    nbuf = nbuf + (capture ? 1 : 0) - (sfree ? 1 : 0);
    sbusy = nbuf != 0;
    sfull = nbuf == 2;
    if (capture) {
      dsc = PSTALL;
      dz = false;
    } else if (!dz) {
      dz = dsc == 1;
      dsc--;
    }
#else
    if (capture) {
      sbusy = true;
    } else if (sfree) {
      sbusy = false;
    }
#endif

#if FSTREAM_XOVL
    // FSTREAM_XOVL: this MAC finishes an X chunk of tile t (its last k, or the block's last)
    const bool xadv = mac && (kend || (k & (XCK - 1)) == XCK - 1);
#endif
    // MAC position
    bool tinc = false;
    if (mac) {
#if FSTREAM_PDRAIN
      k0 = kend;
#endif
      if (kend) {
        k = 0;
        kin = true;
        kend = klast == 0;
        if (bend) {
          b = 0;
          b0 = true;
          if (gend) {
            g = 0;
            gend = groups_m1 == 0;
            if (tlast) {
              done = true;
            } else {
              tinc = true;
            }
          } else {
            g++;
            gend = gend_next;
          }
          bend = (tinc ? nbt_m1_next : nbt_m1) == 0;
        } else {
          b++;
          b0 = false;
          bend = bend_next;
        }
      } else {
        k++;
        kin = kin_next;
        kend = kend_next;
      }
    }
    if (tinc) {
      nbt_m1 = nbt_m1_next;
      tlast = tleft == 1;
      tleft--;
      thalf = !thalf;
    }

    // 4. fill side: one io word of tile ft: tile t + 1 (the other half) once tile t has run SETTLE clocks, or
    //    tile t itself when its X came later than the MACs of tile t - 1 ran. The word is written in the next
    //    clock (step 0).
    const bool fill_ok = fmore && (!a1f || (!a2f && tsettled));
    const bool fklast_next = fk + 1 == kfill_last, fqlast_next = fq + 1 == XW_K - 1;
    const bool fblast_next = fb + 1 == fnb_m1;
    const int fnb_m1_next = fleft == 2 ? last_nbt_m1 : NBX - 1;  // of tile ft + 1
    const bool fill_go = fill_ok && !xs.empty();
#if FSTREAM_XOVL
    // FSTREAM_XOVL: this word ends an X chunk of tile ft (its last k, or the block's last)
    const bool cfill = fill_go && fqlast && (fklast || (fk & (XCK - 1)) == XCK - 1);
#endif
    bool filled = false;
    xw = false;
    if (fill_go) {
      IoWord v = IoWord();
      xs.read_nb(v);  // not empty (fill_go): succeeds
      xw = true;
      xw_v = v;
      xw_sub = (fhalf ? NBX : 0) | fb;
      xw_k = fk;
      xw_q = fq;
      if (fqlast) {
        fq = 0;
        fqlast = false;
        if (fklast) {
          fk = 0;
          fklast = kfill_last == 0;
          if (fblast) {
            fb = 0;
            fblast = fnb_m1_next == 0;
            filled = true;
          } else {
            fb++;
            fblast = fblast_next;
          }
        } else {
          fk++;
          fklast = fklast_next;
        }
      } else {
        fq++;
        fqlast = fqlast_next;
      }
    }
    if (filled) {
      fnb_m1 = fnb_m1_next;
      fmore = fleft > 1;
      fleft--;
      fhalf = !fhalf;
    }
    if (filled && !tinc) {  // fill side: ft - t + 1 (a fill starts only with ft - t <= 1)
      a2f = a1f;
      a1f = true;
    } else if (tinc && !filled) {  // ft - t - 1
      a1f = a2f;
      a2f = false;
    }
    const bool fseen = fdl[SETTLE - 1];  // MAC side: a tile is in SETTLE clocks after its last word
    for (int i = SETTLE - 1; i > 0; i--) {
#pragma HLS UNROLL
      fdl[i] = fdl[i - 1];
    }
    fdl[0] = filled;
#if FSTREAM_XOVL
    const bool cseen = cdl[SETTLE - 1];  // MAC side: a chunk is in SETTLE clocks after its last word (fseen: the tile's)
    for (int i = SETTLE - 1; i > 0; i--) {
#pragma HLS UNROLL
      cdl[i] = cdl[i - 1];
    }
    cdl[0] = cfill;
    const bool xcount = xadv && !am1;  // a finished chunk of a tile still being filled
#endif
    if (fseen && !tinc) {
      am2 = am1;
      am1 = true;
    } else if (tinc && !fseen) {
      am1 = am2;
      am2 = false;
    }
#if FSTREAM_XOVL
    // next xsc / xmc, and xok from them: the three compares from registers, the MAC side's events only select
    const XcCnt xsc_n = fseen ? (XcCnt)0 : cseen ? (XcCnt)(xsc + 1) : xsc;
    const bool xc0 = xsc_n != 0, xc1 = xsc_n > xmc, xc2 = xsc_n > xmc + 1;
    xok = am1 || (tinc ? xc0 : xcount ? xc2 : xc1);
    xmc = tinc ? (XcCnt)0 : xcount ? (XcCnt)(xmc + 1) : xmc;
    xsc = xsc_n;
#endif
    tsettled = !tinc && tage >= SETTLE - 1;
    tage = tinc ? 0 : (tage < SETTLE ? tage + 1 : SETTLE);
    if (fin) break;
  }
}

// Process 4: block sums -> FP32, 4 values per clock (review R2 / CONTRACT E-1: the io store takes 4 FP32 per clock,
// so 16 dequantizer lanes bought nothing but 72 DSPs). One emit word (16 captures) is held for 4 clocks.
// Captures of one accumulator differ by exactly its block sum (mod 2^43).
constexpr int DQL = 4;         // dequantizer lanes
constexpr int DQS = EW / DQL;  // clocks per emit word
static void dequant16(Fifo16<IoWord>& srow_s, Fifo16<IoWord>& stok_s, Fifo16<EWord>& es, Fifo16<IoWord>& ys,
                      int groups, int nblk, int ntiles) {
  float srow[M_MAX];
#pragma HLS ARRAY_PARTITION variable = srow cyclic factor = 4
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
  for (int i = 0; i < groups * (LANES / F4); i++) {
#pragma HLS PIPELINE II = 1
    const IoWord v = srow_s.read();
    for (int j = 0; j < F4; j++) {
#pragma HLS UNROLL
      srow[F4 * i + j] = fstream::io_lane(v, j);
    }
  }
tiles_dq:
  for (int t = 0; t < ntiles; t++) {
    const int nbt = blocks_of_tile(nblk, t);
  stok_in:
    for (int i = 0; i < nbt * (TB / F4); i++) {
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
    for (int it = 0; it < groups * nbt * EROWS * DQS; it++) {
#pragma HLS PIPELINE II = 1
#pragma HLS DEPENDENCE variable = prev inter false
      if (q == 0) cw = es.read();
      const float st = stok[b * TB + (r >> 1)];
      IoWord o;
      for (int j = 0; j < DQL; j++) {
#pragma HLS UNROLL
        const Cap c = ew_get(cw, j);  // lanes 4q..4q+3 of the word: shifted down by 4 values per clock
        const U43 d = cap_diff(c, prev[r * DQS + q][j]);
        prev[r * DQS + q][j] = c;
        const float sr = srow[g * LANES + (r & 1) * EW + DQL * q + j];
        fstream::io_set(o, j, fmul_dq(fmul_dq(i43_to_f32(d), sr), st));
      }
      ys.write(o);
      cw = ew_shift4(cw);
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

// Process 5: one burst per (tile, group): Y[g][rows of the tile][32] FP32.
static void store16(Fifo16<IoWord>& ys, IoWord* ymem, int groups, int nblk, int ntiles) {
tiles_st:
  for (int t = 0; t < ntiles; t++) {
    const int nbt = blocks_of_tile(nblk, t);
  groups_st:
    for (int g = 0; g < groups; g++) {
      const size_t base = ((size_t)g * nblk + (size_t)t * NBX) * YW_BLK;
    store_y:
      for (int i = 0; i < nbt * YW_BLK; i++) {
#pragma HLS PIPELINE II = 1
        ymem[base + i] = ys.read();
      }
    }
  }
}

static void run_all16(const WPort* w0, const WPort* w1, const WPort* w2, const WPort* w3, const IoWord* xmem,
                      IoWord* ymem, int groups, int K, int nblk, int ntiles, int off_stok, int off_x) {
#pragma HLS DATAFLOW
  Fifo16<WPort> s0, s1, s2, s3;
  Fifo16<IoWord> xs, srow_s, stok_s;
  Fifo16<EWord> es;
  Fifo16<IoWord> ys;
#pragma HLS STREAM variable = s0 depth = WFIFO16
#pragma HLS STREAM variable = s1 depth = WFIFO16
#pragma HLS STREAM variable = s2 depth = WFIFO16
#pragma HLS STREAM variable = s3 depth = WFIFO16
#if FSTREAM_NBX > 1
#pragma HLS BIND_STORAGE variable = s0 type = fifo impl = uram
#pragma HLS BIND_STORAGE variable = s1 type = fifo impl = uram
#pragma HLS BIND_STORAGE variable = s2 type = fifo impl = uram
#pragma HLS BIND_STORAGE variable = s3 type = fifo impl = uram
#endif
#pragma HLS STREAM variable = xs depth = SFIFO
#pragma HLS STREAM variable = srow_s depth = SFIFO
#pragma HLS STREAM variable = stok_s depth = SFIFO
#pragma HLS STREAM variable = es depth = 4
#pragma HLS STREAM variable = ys depth = 16  // 4 FP32 per word
#pragma HLS BIND_STORAGE variable = xs type = fifo impl = lutram
#pragma HLS BIND_STORAGE variable = srow_s type = fifo impl = srl
#pragma HLS BIND_STORAGE variable = stok_s type = fifo impl = srl
#pragma HLS BIND_STORAGE variable = es type = fifo impl = srl
#pragma HLS BIND_STORAGE variable = ys type = fifo impl = srl
  load_w16(w0, w1, w2, w3, groups * K, ntiles, s0, s1, s2, s3);
  load_io16(xmem, groups, K, nblk, ntiles, off_stok, off_x, srow_s, stok_s, xs);
  compute16(s0, s1, s2, s3, xs, es, groups, K, nblk, ntiles);
  dequant16(srow_s, stok_s, es, ys, groups, nblk, ntiles);
  store16(ys, ymem, groups, nblk, ntiles);
}

// One call. w0..w3: the four port arrays of this K chunk ([M/32][K] words each). xmem: the buffer of the DRIVER
// CONTRACT with s_row at word 0, s_tok at word off_stok, X at word off_x (the HLS top passes M/4 and (M+Np)/4;
// the shim shifts them to run slices of groups). ymem: Y[M/32][Np][32] FP32.
static int linear_int16_core(const WPort* w0, const WPort* w1, const WPort* w2, const WPort* w3, const IoWord* xmem,
                             IoWord* ymem, int M, int K, int N, int off_stok, int off_x) {
  if (M % LANES || M < LANES || M > M_MAX || K < 1 || K > K_MAX || N < 1 || N > 65535) return 1;  // N + 31 in int
  const int groups = M / LANES;
  const int nblk = (N + TB - 1) / TB;
  const int ntiles = (nblk + NBX - 1) / NBX;
  run_all16(w0, w1, w2, w3, xmem, ymem, groups, K, nblk, ntiles, off_stok, off_x);
  return 0;
}

}  // namespace fstream16
