// Integration contract of the SmolVLA float_top: command record, opcodes, flags, status, limits, layouts,
// and the reference arithmetic (int16 quantizer, GEMM epilogue). fpga/kernels/CONTRACT.md is the text;
// this header is the single source of truth for every number in it: contract.py parses the
// `constexpr uint32_t|uint64_t NAME = expr;` lines below (one per line, expr of literals, earlier names, | << +),
// so C++ and Python cannot drift.
//
// Plain C++14, no Vitis types: builds in Vitis HLS (the decode / validate / address helpers are synthesizable,
// all arithmetic 64-bit) and in g++. The reference arithmetic in namespace ctr::ref is host only.
#pragma once
#include <math.h>
#include <stdint.h>
#include <string.h>

// Variants (one source): LEAN (default) is contract 1.0 as written. FUSED (-DFSTREAM_FUSE=1, CTR_FUSE = 1) adds the
// phase-B records: OP_QK_SOFTMAX (Q.K^T + softmax in the GEMM unit; the standalone SOFTMAX unit is not built and
// returns ME_UNIT) and FLD_HPR (field 56: slot A of QUANT_X / QUANT_W / QUANT_WT / COPY also read over hp1). Every
// FUSED-only line is inside `#if CTR_FUSE` ... `#endif  // CTR_FUSE`; contract.py reads those blocks only in its FUSED
// variant (contract.set_variant(True), or CONTRACT_FUSE=1 in the environment). A LEAN bitstream stops a FUSED list
// at its first QK_SOFTMAX with ST_BAD_OPCODE and ignores field 56 (decode never reads it); a FUSED bitstream stops a
// LEAN list at its first SOFTMAX with ST_MODE_ERROR / ME_UNIT. Neither touches memory before it stops.
#ifndef CTR_FUSE
#if defined(FSTREAM_FUSE) && FSTREAM_FUSE
#define CTR_FUSE 1
#else
#define CTR_FUSE 0
#endif
#endif
#if CTR_FUSE
#define CTR_QKS 1  // the QK_SOFTMAX branches of validate_t / validate_hw (and seq::unit_of)
#endif  // CTR_FUSE

namespace ctr {

// ---------------------------------------------------------------- version
constexpr uint32_t CONTRACT_VERSION = 0x00010000;  // 1.0: f6 of every record and word 2 of the status block

// ---------------------------------------------------------------- record (256 bytes = 16 io words, CONTRACT.md 3)
constexpr uint32_t REC_BYTES = 256;
constexpr uint32_t REC_WORDS = 16;
constexpr uint32_t REC_FIELDS = 64;
constexpr uint32_t FLD_OP = 0;       // [7:0] opcode  [15:8] REC_MAGIC  [31:16] flags
constexpr uint32_t FLD_TAG = 1;      // host-defined, reported in the status block
constexpr uint32_t FLD_M = 2;        // output columns (GEMM: Mp, a multiple of 32)
constexpr uint32_t FLD_K = 3;        // input columns / reduction length / keys
constexpr uint32_t FLD_N = 4;        // rows (tokens) per item
constexpr uint32_t FLD_B = 5;        // items (0 means 1)
constexpr uint32_t FLD_VERSION = 6;  // must equal CONTRACT_VERSION
constexpr uint32_t FLD_RSV7 = 7;     // 0
constexpr uint32_t SLOT_BASE = 8;    // slot s = fields 8 + 4 s .. 11 + 4 s: addr[31:0], addr[63:32], pitch, stride
constexpr uint32_t SLOT_FIELDS = 4;
constexpr uint32_t NSLOTS = 8;
constexpr uint32_t PARAM_BASE = 40;  // p0..p15 = fields 40..55
constexpr uint32_t NPARAMS = 16;
constexpr uint32_t RSV_BASE = 56;    // fields 56..62: 0
constexpr uint32_t NRSV = 7;
constexpr uint32_t CHECK_FIELD = 63;  // CHECK_SEED ^ f0 ^ ... ^ f62
constexpr uint32_t REC_MAGIC = 0xC6;  // 0xC5 was the 128-byte draft (fpga/kernels/sequencer): rejected
constexpr uint32_t CHECK_SEED = 0x5EC0C6ED;

constexpr uint32_t SLOT_A = 0;  // main input rows
constexpr uint32_t SLOT_B = 1;  // GEMM weight blob / SILU_MUL up rows
constexpr uint32_t SLOT_C = 2;  // output
constexpr uint32_t SLOT_D = 3;  // GEMM addend rows / SOFTMAX rank_q
constexpr uint32_t SLOT_E = 4;  // GEMM s_row / NORM gamma,beta / ROPE table / SOFTMAX rank_k
constexpr uint32_t SLOT_F = 5;  // scales: GEMM s_tok in, q-out scales out
constexpr uint32_t SLOT_G = 6;  // GEMM bias
constexpr uint32_t SLOT_H = 7;  // unused in 1.0 (must be 0)

// parameter indices (p<i> = field PARAM_BASE + i)
constexpr uint32_t P_EPS = 0;     // NORM: eps, FP32 bits.  SOFTMAX: score multiplier, FP32 bits
constexpr uint32_t P_SEG = 1;     // row ops: values per segment (one scale per (row, segment)): 0 (= K) or SEG_HEAD
constexpr uint32_t P_SEGC = 2;    // row ops: bytes between segments in C.  GEMM: R, rows per C row group (0 = off)
constexpr uint32_t P_SEGF = 3;    // row ops: bytes between segments in F.  GEMM: P1, bytes between C row groups
constexpr uint32_t P_SHIFT = 4;   // row ops: stored scale = s * 2^p4 (int32, -8..8; the 1/8 of Q is -3)
constexpr uint32_t P_NP = 5;      // row ops / SOFTMAX: rows written incl. zero rows [N, NP) (0 = N);
                                  // QUANT_WT: keys of the V^T blob (its K)
constexpr uint32_t P_ACT = 6;     // GEMM (phase B emit_act): activation of the epilogue output, EPI_* (0 = none)

// ---------------------------------------------------------------- registers (the shipped s_axi_control map)
constexpr uint32_t REG_AP_CTRL = 0x00;
constexpr uint32_t REG_GIE = 0x04;
constexpr uint32_t REG_IER = 0x08;
constexpr uint32_t REG_ISR = 0x0C;
constexpr uint32_t REG_AP_RETURN = 0x10;
constexpr uint32_t REG_W0 = 0x18;  // w0..w3, xmem, ymem: 64-bit, low word at the offset; all 0 in list mode
constexpr uint32_t REG_W1 = 0x24;
constexpr uint32_t REG_W2 = 0x30;
constexpr uint32_t REG_W3 = 0x3C;
constexpr uint32_t REG_XMEM = 0x48;
constexpr uint32_t REG_YMEM = 0x54;
constexpr uint32_t REG_M = 0x60;   // MODE_MAGIC << 24 | step << 23 | first index
constexpr uint32_t REG_K = 0x68;   // list base >> 4
constexpr uint32_t REG_N = 0x70;   // status block >> 4 (0 = none)
constexpr uint32_t CTRL_ADDR_BITS = 7;  // s_axi_control address width: must stay 7 (0x00..0x7F)
constexpr uint32_t MODE_MAGIC = 0xA5;
constexpr uint32_t MODE_STEP_BIT = 23;
constexpr uint32_t MAX_INDEX = 0x7FFFFF;

// ---------------------------------------------------------------- status block (3 io words = 48 bytes)
// word 0: code, next index, tag, commands done in this start
// word 1: mode error, STATUS_MAGIC, starts since configuration, last opcode
// word 2: CONTRACT_VERSION, index of the last finished command, cycles of this start [31:0], [63:32]
constexpr uint32_t STATUS_WORDS = 3;
constexpr uint32_t STATUS_BYTES = 48;
constexpr uint32_t STATUS_MAGIC = 0x53455153;

// ---------------------------------------------------------------- opcodes and the unit that runs each
constexpr uint32_t OP_NOP = 0x00;       // sequencer
constexpr uint32_t OP_END = 0x01;       // sequencer
constexpr uint32_t OP_GEMM = 0x10;      // engine (fpga/hls int16_linear.h + the Engine changes)
constexpr uint32_t OP_QUANT_X = 0x20;   // row unit: FP32 rows -> int16 rows (+ per-segment scales)
constexpr uint32_t OP_QUANT_W = 0x21;   // row unit: FP32 rows -> KW weight tiling (rows = blob rows)
constexpr uint32_t OP_QUANT_WT = 0x22;  // row unit: FP32 rows transposed -> VW weight tiling, column scales
constexpr uint32_t OP_NORM = 0x30;      // row unit: LayerNorm / RMSNorm (-> int16 or FP32)
constexpr uint32_t OP_SOFTMAX = 0x40;   // softmax unit: masked rows -> int16 P + 1/sum scale
constexpr uint32_t OP_GELU = 0x50;      // row unit: tanh-GELU -> int16
constexpr uint32_t OP_SILU_MUL = 0x51;  // row unit: SiLU(A) * B, or SiLU(A) with F_NOMUL -> int16
constexpr uint32_t OP_ROPE = 0x60;      // row unit: rotate (i, i+32) per 64-segment -> int16 / KW / FP32
constexpr uint32_t OP_COPY = 0x70;      // row unit: FP32 rows -> FP32 rows (pixel shuffle, constant rows)
// retired draft opcodes (BAD_OPCODE in 1.0): GATHER 0x71 (language rows are constants), AXPY 0x80 (Euler is
// the epilogue of action_out_proj)

// ---------------------------------------------------------------- flags (f0[31:16])
constexpr uint32_t F_YIELD = 0x0001;   // stop after this command with ST_YIELD (resume at index + 1)
constexpr uint32_t F_QOUT = 0x0002;    // row ops: int16 rows to C + scales to F (else FP32 rows to C)
constexpr uint32_t F_LN = 0x0010;      // NORM: LayerNorm, gamma at E, beta at E + 4 K (else RMSNorm, gamma at E)
constexpr uint32_t F_BIAS = 0x0020;    // GEMM: + bias[m] (slot G)
constexpr uint32_t F_ACC = 0x0040;     // GEMM: + C (read before written; D slot must be 0; C's addressing)
constexpr uint32_t F_ADD_D = 0x0080;   // GEMM: + D[n][m] (pitch 0 = one row broadcast; may alias C)
constexpr uint32_t F_MASK = 0x0100;    // SOFTMAX: key k visible to row n iff 0 <= E[k] <= D[n] (int32)
constexpr uint32_t F_NOMUL = 0x0200;   // SILU_MUL: no B operand
constexpr uint32_t F_KW = 0x0800;      // ROPE: write the KW weight tiling (as QUANT_W) instead of int16 rows
constexpr uint32_t F_RETIRED = 0xF40C; // RESID 0x4, SUM 0x8, BF16 0x400, ENGINE 0x1000, EMPTY_UNIFORM 0x2000,
                                       // 0x4000, 0x8000: must be 0
constexpr uint32_t FLAGS_GEMM = F_YIELD | F_BIAS | F_ACC | F_ADD_D;
constexpr uint32_t FLAGS_QUANT = F_YIELD | F_QOUT;
constexpr uint32_t FLAGS_NORM = F_YIELD | F_QOUT | F_LN;
constexpr uint32_t FLAGS_ACT = F_YIELD | F_QOUT | F_NOMUL;
constexpr uint32_t FLAGS_ROPE = F_YIELD | F_QOUT | F_KW;
constexpr uint32_t FLAGS_SOFTMAX = F_YIELD | F_QOUT | F_MASK;
constexpr uint32_t FLAGS_COPY = F_YIELD;

// ---------------------------------------------------------------- status codes (ap_return[7:0])
constexpr uint32_t ST_END = 0x00;
constexpr uint32_t ST_YIELD = 0x01;
constexpr uint32_t ST_STEP = 0x02;
constexpr uint32_t ST_NO_LEGACY = 0x03;  // M without MODE_MAGIC: nothing read or written (no per-call protocol)
constexpr uint32_t ST_BAD_MAGIC = 0x10;
constexpr uint32_t ST_BAD_CHECK = 0x11;
constexpr uint32_t ST_BAD_OPCODE = 0x12;
constexpr uint32_t ST_MODE_ERROR = 0x13;  // next index = the failing command; status word 1 lane 0 = ME_*
constexpr uint32_t ST_LIMIT = 0x14;       // index past MAX_INDEX
constexpr uint32_t ST_BAD_VERSION = 0x15;

// ---------------------------------------------------------------- mode errors (validate(); nothing is touched)
constexpr uint32_t ME_OK = 0;
constexpr uint32_t ME_DIMS = 1;   // M, K, N, B, segment or NP out of range
constexpr uint32_t ME_ALIGN = 2;  // a used slot's addr, pitch or stride not a multiple of 16; pitch too small
constexpr uint32_t ME_ADDR = 3;   // an extent ends at or past ADDR_LIMIT
constexpr uint32_t ME_FLAGS = 4;  // a flag the opcode does not take, or F_ACC with F_ADD_D
constexpr uint32_t ME_PARAM = 5;  // a parameter out of range, or non-zero where unused
constexpr uint32_t ME_SLOT = 6;   // an unused slot or reserved field not zero

// ---------------------------------------------------------------- limits
constexpr uint64_t ADDR_LIMIT = 1ull << 40;  // KR260 PS DDR: 0x0_0000_0000-0x0_7FFF_FFFF, 0x8_0000_0000-0x8_7FFF_FFFF
constexpr uint32_t ALIGN = 16;               // every used addr, pitch, stride
constexpr uint32_t N_MAX = 65535;            // rows per item, every op
constexpr uint32_t B_MAX = 65535;            // items, every op
constexpr uint32_t GEMM_M_MAX = 8192;        // Mp (s_row and bias on chip)
constexpr uint32_t GEMM_K_MAX = 4096;        // reduction per command (longer: K chunks + F_ACC)
constexpr uint32_t ROW_K_MAX = 16384;        // QUANT_X / COPY values per row (the connector is 12288)
constexpr uint32_t ROW_BUF = 3072;           // values held on chip per row: longer rows are read twice
constexpr uint32_t ACT_K_MAX = 3072;         // GELU / SILU_MUL values per row (one read)
constexpr uint32_t NORM_K_MAX = 1024;        // NORM values per row
constexpr uint32_t SEG_MAX = 64;             // segments per row
constexpr uint32_t SEG_HEAD = 64;            // the only segment size besides the whole row (no divider in hardware)
constexpr uint32_t ROPE_SEG = 64;            // ROPE: head dim (pairs i, i + 32)
constexpr uint32_t ROPE_TAB_BYTES = 256;     // ROPE: table row = 32 int32 -cos + 32 int32 -sin, Q1.17
constexpr uint32_t SMX_L_MAX = 256;          // SOFTMAX keys per row
constexpr uint32_t SHIFT_MAX = 8;            // |p4|

// ---------------------------------------------------------------- phase B records (FUSED variant only)
#if CTR_FUSE
// OP_QK_SOFTMAX (fpga/kernels/phaseB/qk_softmax/INTEGRATION.md 2): the (GEMM Q.K^T, SOFTMAX) pair of one attention
// site as one command of the GEMM unit. M = L keys (32..256, % 32), K = head dim (8..4096, % 8), N rows, B items;
// slots A Q int16 rows, B KW blob, C P int16 rows, D rank_q, E rank_k (F_MASK), F P scales, G s_tok of Q, H s_row
// of K; p0 score multiplier (FP32 bits), p5 NP. Same bytes as the pair (minus the score scratch).
constexpr uint32_t OP_QK_SOFTMAX = 0x41;
constexpr uint32_t FLAGS_QKSMX = F_YIELD | F_QOUT | F_MASK;
constexpr uint32_t QKS_L_MAX = 256;  // keys per row: the score buffer holds 2 x 64 rows of them
constexpr uint32_t ME_UNIT = 7;      // the opcode's unit is not in this bitstream (OP_SOFTMAX in FUSED): nothing touched
// FLD_HPR (fpga/kernels/phaseB/hp_reads/INTEGRATION.md 1): field 56 (reserved in LEAN). [3:0] slot A ports read
// besides io (bit p = hp<p>), [31:4] 0. This build: 0, or HPR_A_HP1 on QUANT_X / QUANT_W / QUANT_WT / COPY (slot A's
// 8-word units alternate io / hp1; same values, same order, same bytes); any other value or opcode: ME_SLOT.
constexpr uint32_t FLD_HPR = 56;
constexpr uint32_t HPR_PORT = 1;
constexpr uint32_t HPR_A_HP1 = 2;
#endif  // CTR_FUSE

// ---------------------------------------------------------------- arithmetic constants
constexpr uint32_t QMAX = 32767;
constexpr uint32_t TINY_BITS = 0x0DA24260;  // 1e-30f, the scale floor (precision_emulation.quant_sym)
constexpr uint32_t ONE_BITS = 0x3F800000;   // 1.0f: the scale of an all-zero row, of pad rows, of pad lanes
constexpr uint32_t ENGINE_LANES = 32;       // output channels per group (weight tiling)
constexpr uint32_t ENGINE_PORTS = 4;        // hp0..hp3; port p holds rows 8p..8p+7 of each group
constexpr uint32_t ENGINE_TB = 32;          // tokens per engine block
// GEMM p6 = P_ACT (phase B emit_act, fpga/kernels/phaseB/emit_act): the activation applied to the epilogue's
// FP32 y before the store, with the gelu_silu front end's arithmetic (NSB 10). EPI_SILU_MUL takes a gate|up blob
// interleaved per 16 rows (blob row 32 i + c = gate row 16 i + c, 32 i + 16 + c = up row 16 i + c, c < 16) and
// writes M / 2 columns: C[n][16 i + c] = silu(y[n][32 i + c]) * y[n][32 i + 16 + c].
constexpr uint32_t EPI_NONE = 0;
constexpr uint32_t EPI_GELU = 1;      // tanh-GELU (SigLIP fc1)
constexpr uint32_t EPI_SILU_MUL = 2;  // silu(gate) * up (LM / expert gate|up); not with F_ADD_D
constexpr uint32_t EPI_SILU = 3;      // silu (action_time_mlp_in)
constexpr uint32_t EPI_MAX = 3;

// ---------------------------------------------------------------- decoded record
struct Slot {
  uint64_t addr;    // physical byte address
  uint32_t pitch;   // bytes between rows
  uint32_t stride;  // bytes between items
};

struct Cmd {
  uint32_t op, flags, tag;
  uint32_t M, K, N, B;  // B >= 1 after decode
  Slot s[NSLOTS];
  uint32_t p[NPARAMS];
#if CTR_FUSE
  uint32_t hpr;  // FLD_HPR
#endif  // CTR_FUSE
};

static inline uint32_t f2u(float f) {
#pragma HLS INLINE
  uint32_t u;
  memcpy(&u, &f, sizeof u);
  return u;
}
static inline float u2f(uint32_t u) {
#pragma HLS INLINE
  float f;
  memcpy(&f, &u, sizeof f);
  return f;
}

static inline bool known_op(uint32_t op) {
#pragma HLS INLINE
  return op == OP_NOP || op == OP_END || op == OP_GEMM || op == OP_QUANT_X || op == OP_QUANT_W ||
         op == OP_QUANT_WT || op == OP_NORM || op == OP_SOFTMAX || op == OP_GELU || op == OP_SILU_MUL ||
#if CTR_FUSE
         op == OP_ROPE || op == OP_COPY || op == OP_QK_SOFTMAX;
#else
         op == OP_ROPE || op == OP_COPY;
#endif  // CTR_FUSE
}
#if CTR_FUSE
// FLD_HPR: the opcodes whose unit reads slot A over hp1 in this build (the row unit's hp_reads half, ru_hpr.h)
static inline bool hpr_op(uint32_t op) {
#pragma HLS INLINE
  return op == OP_QUANT_X || op == OP_QUANT_W || op == OP_QUANT_WT || op == OP_COPY;
}
#endif  // CTR_FUSE

static inline uint32_t rec_check(const uint32_t f[REC_FIELDS]) {
  uint32_t x = CHECK_SEED;
  for (uint32_t j = 0; j < CHECK_FIELD; j++) {
#pragma HLS UNROLL
    x ^= f[j];
  }
  return x;
}

static inline void encode(const Cmd& c, uint32_t f[REC_FIELDS]) {
  for (uint32_t j = 0; j < REC_FIELDS; j++) f[j] = 0;
  f[FLD_OP] = (c.op & 0xFF) | (REC_MAGIC << 8) | (c.flags << 16);
  f[FLD_TAG] = c.tag;
  f[FLD_M] = c.M;
  f[FLD_K] = c.K;
  f[FLD_N] = c.N;
  f[FLD_B] = c.B;
  f[FLD_VERSION] = CONTRACT_VERSION;
  for (uint32_t s = 0; s < NSLOTS; s++) {
    f[SLOT_BASE + SLOT_FIELDS * s + 0] = (uint32_t)c.s[s].addr;
    f[SLOT_BASE + SLOT_FIELDS * s + 1] = (uint32_t)(c.s[s].addr >> 32);
    f[SLOT_BASE + SLOT_FIELDS * s + 2] = c.s[s].pitch;
    f[SLOT_BASE + SLOT_FIELDS * s + 3] = c.s[s].stride;
  }
  for (uint32_t i = 0; i < NPARAMS; i++) f[PARAM_BASE + i] = c.p[i];
#if CTR_FUSE
  f[FLD_HPR] = c.hpr;
#endif  // CTR_FUSE
  f[CHECK_FIELD] = rec_check(f);
}

// Unpack one record: ST_END (= 0, ok) or ST_BAD_MAGIC / ST_BAD_CHECK / ST_BAD_VERSION / ST_BAD_OPCODE.
// The opcode's own limits are validate()'s (ME_*).
static inline uint32_t decode(const uint32_t f[REC_FIELDS], Cmd& c) {
  if (((f[FLD_OP] >> 8) & 0xFF) != REC_MAGIC) return ST_BAD_MAGIC;
  if (rec_check(f) != f[CHECK_FIELD]) return ST_BAD_CHECK;
  if (f[FLD_VERSION] != CONTRACT_VERSION) return ST_BAD_VERSION;
  c.op = f[FLD_OP] & 0xFF;
  c.flags = f[FLD_OP] >> 16;
  c.tag = f[FLD_TAG];
  c.M = f[FLD_M];
  c.K = f[FLD_K];
  c.N = f[FLD_N];
  c.B = f[FLD_B] == 0 ? 1 : f[FLD_B];
  for (uint32_t s = 0; s < NSLOTS; s++) {
    c.s[s].addr = (uint64_t)f[SLOT_BASE + SLOT_FIELDS * s] | ((uint64_t)f[SLOT_BASE + SLOT_FIELDS * s + 1] << 32);
    c.s[s].pitch = f[SLOT_BASE + SLOT_FIELDS * s + 2];
    c.s[s].stride = f[SLOT_BASE + SLOT_FIELDS * s + 3];
  }
  for (uint32_t i = 0; i < NPARAMS; i++) c.p[i] = f[PARAM_BASE + i];
#if CTR_FUSE
  c.hpr = f[FLD_HPR];
#endif  // CTR_FUSE
  if (!known_op(c.op)) return ST_BAD_OPCODE;
  // reserved fields travel through validate() as ME_SLOT: decode only reports the record-level faults
  return ST_END;
}

// ---------------------------------------------------------------- addressing (64-bit everywhere)
// Row n of item b: addr + b * stride + n * pitch.
static inline uint64_t row_addr(const Slot& s, uint64_t b, uint64_t n) {
#pragma HLS INLINE
  return s.addr + b * (uint64_t)s.stride + n * (uint64_t)s.pitch;
}
// GEMM output row t of item b with row groups (R = p2 > 0): addr + b stride + (t / R) P1 + (t % R) pitch.
static inline uint64_t row_addr2(const Slot& s, uint64_t b, uint64_t t, uint64_t R, uint64_t P1) {
#pragma HLS INLINE
  return R == 0 ? row_addr(s, b, t) : s.addr + b * (uint64_t)s.stride + (t / R) * P1 + (t % R) * (uint64_t)s.pitch;
}
// Segmented row ops: element (b, n, j-th segment, k-th value of it) of an int16 / FP32 row output, and its scale.
static inline uint64_t seg_addr(const Slot& s, uint64_t b, uint64_t n, uint64_t j, uint64_t seg_bytes) {
#pragma HLS INLINE
  return s.addr + b * (uint64_t)s.stride + j * seg_bytes + n * (uint64_t)s.pitch;
}
static inline uint64_t scale_addr(const Slot& f, uint64_t b, uint64_t j, uint64_t segf, uint64_t n) {
#pragma HLS INLINE
  return f.addr + b * (uint64_t)f.stride + j * segf + 4 * n;
}
// Weight tiling (engine DRIVER CONTRACT, kept): blob row m (output channel), reduction index k, K_blob words per
// group. The 128-bit word holding W[m][k] and its 16-bit lane. Port p's array starts at addr + p * pitch.
static inline uint64_t w_word_addr(const Slot& w, uint64_t b, uint64_t m, uint64_t k, uint64_t kblob) {
#pragma HLS INLINE
  return w.addr + b * (uint64_t)w.stride + ((m % ENGINE_LANES) / 8) * (uint64_t)w.pitch + ((m / ENGINE_LANES) * kblob + k) * 16;
}
static inline uint32_t w_lane(uint64_t m) {
#pragma HLS INLINE
  return (uint32_t)(m % 8);
}
static inline uint32_t pad32(uint32_t n) { return (n + 31) / 32 * 32; }
static inline uint32_t pad8(uint32_t n) { return (n + 7) / 8 * 8; }
static inline uint32_t pad4(uint32_t n) { return (n + 3) / 4 * 4; }

// ---------------------------------------------------------------- validation (CONTRACT.md 3.4)
// The sequencer calls validate_hw() on every decoded command before it dispatches it, and stops with
// ST_MODE_ERROR (nothing touched) when it is not ME_OK. The host runs validate() (the same rules plus the extent
// checks) on every list it builds; contract.py implements both: a list that passes contract.validate_list()
// never makes the IP return ST_MODE_ERROR.
static inline bool slot_zero(const Slot& s) { return s.addr == 0 && s.pitch == 0 && s.stride == 0; }
static inline bool slot_aligned(const Slot& s) {
  return s.addr % ALIGN == 0 && s.pitch % ALIGN == 0 && s.stride % ALIGN == 0;
}
// end (exclusive) of rows [0, rows) of items [0, B) of row_bytes each, 1-level addressing
static inline uint64_t slot_end(const Slot& s, uint64_t B, uint64_t rows, uint64_t row_bytes) {
  return s.addr + (B - 1) * (uint64_t)s.stride + (rows - 1) * (uint64_t)s.pitch + row_bytes;
}

template <bool FULL>
static inline uint32_t check_slot(const Slot& s, uint64_t B, uint64_t rows, uint64_t row_bytes, uint64_t min_pitch,
                                  bool pitch0_ok) {
  if (!slot_aligned(s)) return ME_ALIGN;
  if (rows > 1 && !(pitch0_ok && s.pitch == 0) && s.pitch < min_pitch) return ME_ALIGN;
  if (s.addr >= ADDR_LIMIT || (FULL && slot_end(s, B, rows, row_bytes) > ADDR_LIMIT)) return ME_ADDR;
  return ME_OK;
}

#if defined(CTR_QKS) && CTR_QKS
// OP_QK_SOFTMAX (phase B, fpga/kernels/phaseB/qk_softmax/INTEGRATION.md 2). CTR_QKS = 1 comes with the opcode block
// (OP_QK_SOFTMAX, FLAGS_QKSMX, QKS_L_MAX): M = L keys, K = head dim; slots A Q int16 rows, B KW blob, C P int16
// rows, D rank_q, E rank_k (F_MASK), F P scales, G s_tok of Q, H s_row of K; p0 score multiplier, p5 NP. The GEMM
// and SOFTMAX rules with these slot roles; FULL adds the extent checks (host).
template <bool FULL>
static inline uint32_t validate_qks_t(const Cmd& c) {
  const uint64_t B = c.B, N = c.N, K = c.K, M = c.M;
  const uint32_t* p = c.p;
  if (c.flags & F_RETIRED) return ME_FLAGS;
  if (c.flags & ~FLAGS_QKSMX) return ME_FLAGS;
  if (!(c.flags & F_QOUT)) return ME_FLAGS;
#if CTR_FUSE
  if (c.hpr != 0) return ME_SLOT;  // FLD_HPR: not on QK_SOFTMAX
#endif  // CTR_FUSE
  if (N < 1 || N > N_MAX || B < 1 || B > B_MAX) return ME_DIMS;
  if (M < ENGINE_LANES || M > QKS_L_MAX || M % ENGINE_LANES) return ME_DIMS;
  if (K < 8 || K > GEMM_K_MAX || K % 8) return ME_DIMS;
  const uint64_t NP = p[P_NP] ? p[P_NP] : N;
  if (NP < N || NP > N_MAX) return ME_PARAM;
  const float mul = u2f(p[P_EPS]);
  if (!(mul > 0.0f && mul < 1e30f)) return ME_PARAM;
  for (uint32_t i = 0; i < NPARAMS; i++)
    if (i != P_EPS && i != P_NP && p[i]) return ME_PARAM;
  uint32_t r, used = (1u << SLOT_A) | (1u << SLOT_B) | (1u << SLOT_C) | (1u << SLOT_F) | (1u << SLOT_G) |
                     (1u << SLOT_H);
  if ((r = check_slot<FULL>(c.s[SLOT_A], B, N, 2 * K, 2 * K, false))) return r;
  const uint64_t port_bytes = (M / ENGINE_LANES) * K * 16;
  if (!slot_aligned(c.s[SLOT_B])) return ME_ALIGN;
  if (c.s[SLOT_B].pitch < port_bytes) return ME_ALIGN;
  if (c.s[SLOT_B].addr >= ADDR_LIMIT || (FULL && slot_end(c.s[SLOT_B], B, ENGINE_PORTS, port_bytes) > ADDR_LIMIT))
    return ME_ADDR;
  if ((r = check_slot<FULL>(c.s[SLOT_C], B, NP, 2 * M, 2 * M, false))) return r;
  if ((r = check_slot<FULL>(c.s[SLOT_F], B, 1, 4 * pad4((uint32_t)NP), 0, true))) return r;
  if ((r = check_slot<FULL>(c.s[SLOT_G], B, 1, 4 * pad4(c.N), 0, true))) return r;
  if ((r = check_slot<FULL>(c.s[SLOT_H], B, 1, 4 * M, 0, true))) return r;
  if (c.flags & F_MASK) {
    used |= (1u << SLOT_D) | (1u << SLOT_E);
    if ((r = check_slot<FULL>(c.s[SLOT_D], B, 1, 4 * pad4(c.N), 0, true))) return r;
    if ((r = check_slot<FULL>(c.s[SLOT_E], B, 1, 4 * M, 0, true))) return r;
  }
  for (uint32_t s = 0; s < NSLOTS; s++)
    if (!(used & (1u << s)) && !slot_zero(c.s[s])) return ME_SLOT;
  return ME_OK;
}
#endif

template <bool FULL>
static inline uint32_t validate_t(const Cmd& c) {
  const uint64_t B = c.B, N = c.N, K = c.K, M = c.M;
  uint32_t allowed = 0, used = 0;  // flags allowed, slots used (bit s)
  const uint32_t* p = c.p;
#if defined(CTR_QKS) && CTR_QKS
  if (c.op == OP_QK_SOFTMAX) return validate_qks_t<FULL>(c);
#endif
  if (c.flags & F_RETIRED) return ME_FLAGS;
  if (c.op == OP_NOP || c.op == OP_END) {
    allowed = F_YIELD;
  } else if (c.op == OP_GEMM) {
    allowed = FLAGS_GEMM;
  } else if (c.op == OP_QUANT_X || c.op == OP_QUANT_W || c.op == OP_QUANT_WT) {
    allowed = FLAGS_QUANT;
  } else if (c.op == OP_NORM) {
    allowed = FLAGS_NORM;
  } else if (c.op == OP_GELU || c.op == OP_SILU_MUL) {
    allowed = FLAGS_ACT;
  } else if (c.op == OP_ROPE) {
    allowed = FLAGS_ROPE;
  } else if (c.op == OP_SOFTMAX) {
    allowed = FLAGS_SOFTMAX;
  } else if (c.op == OP_COPY) {
    allowed = FLAGS_COPY;
  }
  if (c.flags & ~allowed) return ME_FLAGS;
#if CTR_FUSE
  if (c.hpr != 0 && !(c.hpr == HPR_A_HP1 && hpr_op(c.op))) return ME_SLOT;  // FLD_HPR (NOP / END: 0 as well)
#endif  // CTR_FUSE
  if (c.op == OP_NOP || c.op == OP_END) {
    for (uint32_t s = 0; s < NSLOTS; s++)
      if (!slot_zero(c.s[s])) return ME_SLOT;
    for (uint32_t i = 0; i < NPARAMS; i++)
      if (p[i]) return ME_PARAM;
    return ME_OK;
  }
  if (N < 1 || N > N_MAX || B < 1 || B > B_MAX) return ME_DIMS;
  uint32_t r;
  if (c.op == OP_GEMM) {
    const bool acc = c.flags & F_ACC, addd = c.flags & F_ADD_D, bias = c.flags & F_BIAS;
    if (acc && addd) return ME_FLAGS;
    if (M < ENGINE_LANES || M > GEMM_M_MAX || M % ENGINE_LANES || K < 8 || K > GEMM_K_MAX || K % 8) return ME_DIMS;
    const uint64_t R = p[P_SEGC], P1 = p[P_SEGF];
    if (R > N || (R == 0 && P1 != 0) || P1 % ALIGN) return ME_PARAM;
    const uint32_t act = p[P_ACT];
    if (act > EPI_MAX || (act && R)) return ME_PARAM;  // no C row groups with an activation
    if (act && (acc || (act == EPI_SILU_MUL && addd))) return ME_FLAGS;
    const uint64_t MO = act == EPI_SILU_MUL ? M / 2 : M;  // output columns
    for (uint32_t i = 0; i < NPARAMS; i++)
      if (i != P_SEGC && i != P_SEGF && i != P_ACT && p[i]) return ME_PARAM;
    used = (1u << SLOT_A) | (1u << SLOT_B) | (1u << SLOT_C) | (1u << SLOT_E) | (1u << SLOT_F);
    if ((r = check_slot<FULL>(c.s[SLOT_A], B, N, 2 * K, 2 * K, false))) return r;
    // weight blob: 4 port arrays of (M/32) K words each, port p at addr + p * pitch
    const uint64_t port_bytes = (M / ENGINE_LANES) * K * 16;
    if (!slot_aligned(c.s[SLOT_B])) return ME_ALIGN;
    if (c.s[SLOT_B].pitch < port_bytes) return ME_ALIGN;
    if (c.s[SLOT_B].addr >= ADDR_LIMIT || (FULL && slot_end(c.s[SLOT_B], B, ENGINE_PORTS, port_bytes) > ADDR_LIMIT))
      return ME_ADDR;
    // output rows, 1- or 2-level
    const Slot& y = c.s[SLOT_C];
    if (!slot_aligned(y) || (N > 1 && R != 1 && y.pitch < 4 * MO)) return ME_ALIGN;
    const uint64_t in_grp = R ? (N < R ? N : R) : N, ngrp = R ? (N - 1) / R : 0;
    if (y.addr >= ADDR_LIMIT ||
        (FULL && y.addr + (B - 1) * (uint64_t)y.stride + ngrp * P1 + (in_grp - 1) * (uint64_t)y.pitch + 4 * MO > ADDR_LIMIT))
      return ME_ADDR;
    if (addd) {
      used |= 1u << SLOT_D;
      if ((r = check_slot<FULL>(c.s[SLOT_D], B, N, 4 * M, 4 * M, true))) return r;
    }
    if ((r = check_slot<FULL>(c.s[SLOT_E], B, 1, 4 * M, 0, true))) return r;
    if ((r = check_slot<FULL>(c.s[SLOT_F], B, 1, 4 * pad4(c.N), 0, true))) return r;
    if (bias) {
      used |= 1u << SLOT_G;
      if ((r = check_slot<FULL>(c.s[SLOT_G], B, 1, 4 * M, 0, true))) return r;
    }
  } else if (c.op == OP_SOFTMAX) {
    if (K < 8 || K > SMX_L_MAX || K % 8) return ME_DIMS;
    const uint64_t NP = p[P_NP] ? p[P_NP] : N;
    if (NP < N || NP > N_MAX) return ME_PARAM;
    const float mul = u2f(p[P_EPS]);
    if (!(mul > 0.0f && mul < 1e30f)) return ME_PARAM;
    for (uint32_t i = 0; i < NPARAMS; i++)
      if (i != P_EPS && i != P_NP && p[i]) return ME_PARAM;
    if (!(c.flags & F_QOUT)) return ME_FLAGS;  // FP32 P is not an output of the integrated unit
    used = (1u << SLOT_A) | (1u << SLOT_C) | (1u << SLOT_F);
    if ((r = check_slot<FULL>(c.s[SLOT_A], B, N, 4 * K, 4 * K, false))) return r;
    if ((r = check_slot<FULL>(c.s[SLOT_C], B, NP, 2 * K, 2 * K, false))) return r;
    if ((r = check_slot<FULL>(c.s[SLOT_F], B, 1, 4 * pad4(NP), 0, true))) return r;
    if (c.flags & F_MASK) {
      used |= (1u << SLOT_D) | (1u << SLOT_E);
      if ((r = check_slot<FULL>(c.s[SLOT_D], B, 1, 4 * pad4(c.N), 0, true))) return r;
      if ((r = check_slot<FULL>(c.s[SLOT_E], B, 1, 4 * K, 0, true))) return r;
    }
  } else {  // row unit
    if (p[P_SEG] != 0 && p[P_SEG] != SEG_HEAD) return ME_DIMS;
    const uint64_t SEG = p[P_SEG] ? (uint64_t)SEG_HEAD : K;
    if (K < 8 || K % 8 || (p[P_SEG] && (K % SEG_HEAD || K / SEG_HEAD > SEG_MAX))) return ME_DIMS;
    const uint64_t nseg = p[P_SEG] ? K / SEG_HEAD : 1, NP = p[P_NP] ? p[P_NP] : N;
    const uint64_t segc = p[P_SEGC], segf = p[P_SEGF];
    const int32_t sh = (int32_t)p[P_SHIFT];
    if (sh < -(int32_t)SHIFT_MAX || sh > (int32_t)SHIFT_MAX) return ME_PARAM;
    if (segc % ALIGN || segf % ALIGN || (nseg == 1 && (segc || segf))) return ME_PARAM;
    for (uint32_t i = P_NP + 1; i < NPARAMS; i++)
      if (p[i]) return ME_PARAM;
    const bool q = c.flags & F_QOUT;
    used = (1u << SLOT_A) | (1u << SLOT_C);
    if (c.op == OP_COPY) {
      if (K % 4 || K > ROW_K_MAX || nseg != 1 || NP != N || sh || p[P_EPS]) return ME_DIMS;
      if ((r = check_slot<FULL>(c.s[SLOT_A], B, N, 4 * K, 4 * K, false))) return r;
      if ((r = check_slot<FULL>(c.s[SLOT_C], B, N, 4 * K, 4 * K, false))) return r;
    } else {
      if (p[P_EPS] && c.op != OP_NORM) return ME_PARAM;
      if (NP < N || NP > N_MAX) return ME_PARAM;
      if ((r = check_slot<FULL>(c.s[SLOT_A], B, N, 4 * K, 4 * K, false))) return r;
      const bool kw = c.op == OP_QUANT_W || (c.op == OP_ROPE && (c.flags & F_KW));
      if (c.op == OP_QUANT_W || c.op == OP_QUANT_WT) {
        if (q) return ME_FLAGS;  // their output format is the weight tiling
      }
      if (c.op == OP_ROPE && q && (c.flags & F_KW)) return ME_FLAGS;
      const bool scales = q || kw || c.op == OP_QUANT_WT;
      if (c.op == OP_QUANT_X && !q) return ME_FLAGS;
      if (c.op == OP_NORM) {
        if (K > NORM_K_MAX || nseg != 1) return ME_DIMS;
        const float eps = u2f(p[P_EPS]);
        if (!(eps > 0.0f && eps < 1.0f)) return ME_PARAM;
        used |= 1u << SLOT_E;
        if ((r = check_slot<FULL>(c.s[SLOT_E], 1, 1, (c.flags & F_LN ? 8 : 4) * K, 0, true))) return r;
      } else if (c.op == OP_GELU || c.op == OP_SILU_MUL) {
        if (K > ACT_K_MAX || nseg != 1) return ME_DIMS;
        if (c.op == OP_GELU && (c.flags & F_NOMUL)) return ME_FLAGS;
        if (c.op == OP_SILU_MUL && !(c.flags & F_NOMUL)) {
          used |= 1u << SLOT_B;
          if ((r = check_slot<FULL>(c.s[SLOT_B], B, N, 4 * K, 4 * K, false))) return r;
        }
      } else if (c.op == OP_ROPE) {
        if (SEG != ROPE_SEG) return ME_DIMS;
        used |= 1u << SLOT_E;
        if ((r = check_slot<FULL>(c.s[SLOT_E], B, N, ROPE_TAB_BYTES, ROPE_TAB_BYTES, false))) return r;
      } else if (K > ROW_K_MAX) {
        return ME_DIMS;
      }
      if (!scales && (sh || NP != N)) return ME_PARAM;
      const Slot& o = c.s[SLOT_C];
      if (!slot_aligned(o)) return ME_ALIGN;
      uint64_t end;
      if (kw) {  // KW: blob rows n < NP (NP % 32 == 0), K_blob = SEG; port pitch >= (NP / 32) SEG 16
        if (NP % ENGINE_LANES) return ME_DIMS;
        const uint64_t port = (NP / ENGINE_LANES) * SEG * 16;
        if (o.pitch < port || (nseg > 1 && segc < port)) return ME_ALIGN;
        end = o.addr + (B - 1) * (uint64_t)o.stride + (nseg - 1) * segc + 3 * (uint64_t)o.pitch + port;
      } else if (c.op == OP_QUANT_WT) {  // VW: blob of SEG channels x NP keys per segment
        if (SEG % ENGINE_LANES || NP % 8) return ME_DIMS;
        const uint64_t port = (SEG / ENGINE_LANES) * NP * 16;
        if (o.pitch < port || (nseg > 1 && segc < port)) return ME_ALIGN;
        end = o.addr + (B - 1) * (uint64_t)o.stride + (nseg - 1) * segc + 3 * (uint64_t)o.pitch + port;
      } else {  // rows: int16 (F_QOUT) or FP32; segment j of row n at C + n pitch + j segc (head-major when segc
                // is a whole head block, in-row when segc = SEG x element bytes; overlap is the builder's to avoid)
        const uint64_t eb = q ? 2 : 4, seg_row = nseg > 1 ? SEG * eb : K * eb;
        if (NP > 1 && o.pitch < seg_row) return ME_ALIGN;
        if (nseg > 1 && segc < seg_row) return ME_ALIGN;
        end = o.addr + (B - 1) * (uint64_t)o.stride + (nseg - 1) * segc + (NP - 1) * (uint64_t)o.pitch + seg_row;
      }
      if (o.addr >= ADDR_LIMIT || (FULL && end > ADDR_LIMIT)) return ME_ADDR;
      if (scales) {
        used |= 1u << SLOT_F;
        const uint64_t nsc = c.op == OP_QUANT_WT ? SEG : NP;  // QUANT_WT: one scale per channel
        const Slot& f = c.s[SLOT_F];
        if (!slot_aligned(f)) return ME_ALIGN;
        if (nseg > 1 && segf < 4 * pad4((uint32_t)nsc)) return ME_ALIGN;  // scale vectors never share a word
        if (f.addr >= ADDR_LIMIT ||
            (FULL && f.addr + (B - 1) * (uint64_t)f.stride + (nseg - 1) * segf + 4 * pad4((uint32_t)nsc) > ADDR_LIMIT))
          return ME_ADDR;
      } else if (segf) {
        return ME_PARAM;
      }
    }
  }
  for (uint32_t s = 0; s < NSLOTS; s++)
    if (!(used & (1u << s)) && !slot_zero(c.s[s])) return ME_SLOT;
  return ME_OK;
}

// validate(): the full rules (host: list builder, golden executor, contract.py). validate_hw(): the same without the
// extent sums (no 64-bit products: what the sequencer checks in hardware before each dispatch). A list that the host
// validated never fails validate_hw; validate_hw alone still catches every flag, dims, param, alignment, slot and
// address-bit fault of a corrupted or stale list.
static inline uint32_t validate(const Cmd& c) { return validate_t<true>(c); }
// validate_t<false> as written above: the reference of validate_hw (host checks; contract.py validate(c, False)).
static inline uint32_t validate_hw_ref(const Cmd& c) { return validate_t<false>(c); }

// ---------------------------------------------------------------- validate_hw: validate_t<false> in register stages
// validate_hw(c) == validate_t<false>(c) for every Cmd c, including unknown opcodes (sequencer/tb_seq.cpp fuzzes the
// two against each other, and every host walk compares them on each record it checks). In synthesis it is one module
// (INLINE off) of five register stages, so no path runs from the walker's command registers through a priority chain
// into the return value, and no loop walks the slots or parameters (csynth 2022.2 at 4.0 ns: 11 clocks, 1 DSP; the
// loop form took 39 clocks and 7 DSP):
//   V1  every elementary test of validate_t<false> (a compare of command fields with a constant, with another field
//       or with one shift / sum), and the two operands of the one product it needs       -> registers (ctr_reg)
//   V2  that product, a port bound: GEMM (M/32) K, KW blob (NP/32) SEG, VW blob (SEG/32) NP -> DSP (1), registers
//   V3  the two pitch-versus-port compares (x 16 bytes)                                     -> registers
//   V4  each opcode branch's if-return sequence on the registered tests, in two segments    -> registers
//   V5  validate_t's top level: the first failing segment of the command's branch            -> register (return)
// Every test is evaluated for every command, in parallel. The product's operands are cut to the widths validate_t's
// earlier returns guarantee before it reaches the product (GEMM: 32 <= M <= 8192, K <= 4096; KW: NP <= 65535,
// SEG <= 16384 (QUANT_W: K <= ROW_K_MAX; ROPE: SEG = 64); VW: SEG <= 16384, NP <= 65535), so the product is exact
// whenever validate_t would compute it and is masked by an earlier return otherwise. The FP32 range tests of eps and
// of the softmax multiplier are the same tests on the bit pattern (x > 0: sign 0 and not +0, NaN excluded by the
// upper bound; x < bound: an unsigned compare, +inf and NaN are above every finite bound), exactly what the C
// compares do with IEEE denormals (no flush to zero; the earlier FP compare core of csynth may have flushed them).
// ctr_reg<ID>(x): x through one clock of registers, as its own pipelined module of latency 1 (an ap_wait() orders
// only operations with side effects, so it need not split pure logic). Host: the identity. The recipe of Vitis
// HLS's hls::reg (include/utils/x_hls_utils.h) including its hls_preserve attribute: without it the front end
// replaces a call that returns a scalar by its argument (csynth 2022.2 dropped every scalar ctr_reg; the struct
// ones survived).
template <int ID, class T>
#if defined(__SYNTHESIS__) && !defined(_MSC_VER)
__attribute__((hls_preserve))
#endif
static T ctr_reg(T d) {
#pragma HLS PIPELINE II = 1
#pragma HLS LATENCY min = 1 max = 1
#pragma HLS INLINE off
  return d;
}
static inline bool vh_bit(uint32_t w, uint32_t i) {
#pragma HLS INLINE
  return (w >> i) & 1u;
}
// FP32 bits u as a float x: 0 < x < the float of bits `below` (below a finite positive bound)
static inline bool vh_f32_pos_below(uint32_t u, uint32_t below) {
#pragma HLS INLINE
  return (u >> 31) == 0 && u != 0 && u < below;
}
// any slot outside `used` not all zero (sz bit s = slot s zero)
static inline bool vh_stray(uint32_t sz, uint32_t used) {
#pragma HLS INLINE
  return (~sz & ~used & 0xFFu) != 0;
}

struct VhOp {  // opcode classes and flag bits: compares of c.op, single bits of c.flags
  bool ne, g, s, qx, qw, qwt, norm, gelu, silu, rope, copy, qks;  // qks: OP_QK_SOFTMAX (CTR_QKS builds only)
  bool acc, addd, bias, q, mask, nomul, kwf;
};
static inline VhOp vh_op(const Cmd& c) {
#pragma HLS INLINE
  VhOp o;
  o.ne = c.op == OP_NOP || c.op == OP_END;
  o.g = c.op == OP_GEMM;
  o.s = c.op == OP_SOFTMAX;
  o.qx = c.op == OP_QUANT_X;
  o.qw = c.op == OP_QUANT_W;
  o.qwt = c.op == OP_QUANT_WT;
  o.norm = c.op == OP_NORM;
  o.gelu = c.op == OP_GELU;
  o.silu = c.op == OP_SILU_MUL;
  o.rope = c.op == OP_ROPE;
  o.copy = c.op == OP_COPY;
#if defined(CTR_QKS) && CTR_QKS
  o.qks = c.op == OP_QK_SOFTMAX;
#else
  o.qks = false;
#endif
  o.acc = (c.flags & F_ACC) != 0;
  o.addd = (c.flags & F_ADD_D) != 0;
  o.bias = (c.flags & F_BIAS) != 0;
  o.q = (c.flags & F_QOUT) != 0;
  o.mask = (c.flags & F_MASK) != 0;
  o.nomul = (c.flags & F_NOMUL) != 0;
  o.kwf = (c.flags & F_KW) != 0;
  return o;
}

struct VhPred {  // V1: the tests, named after the validate_t<false> line they are
  VhOp o;                           // opcode class, flag bits (registered with the tests)
  bool ret, flg, dims_nb;           // retired flag; flag outside allowed(op); N, B range
  uint8_t sz, al, ad;               // bit s: slot s all zero / not 16-aligned / addr >= ADDR_LIMIT
  uint16_t pnz;                     // bit i: p[i] != 0
  bool g_dims, g_r, g_actp, g_actf;  // GEMM: M/K dims; R, P1; p6 range; p6 flags
  bool g_pa, g_pc, g_pd;            // GEMM pitch: A < 2K, C < 4 MO, D < 4M (rows N)
  bool s_dims, np_bad, s_mul, s_pc;  // SOFTMAX: K dims; NP range (row ops too); multiplier; C pitch < 2K (rows NP)
  bool pa4, pb4, pc4, pe256;        // rows N: A, B, C pitch < 4K; E pitch < ROPE_TAB_BYTES
  bool r_seg, r_dims, r_sh, r_segp, r_cdims, r_normd, r_eps, r_actd, r_rseg, kbig;
  bool np_ne, np32, wtd, prow1, prow2, pf, nseg_gt1;
  bool q_mdims, q_pc;               // QK_SOFTMAX: M range; C pitch < 2M (rows NP)
  uint16_t ma, mb;                  // V2 operands
#if CTR_FUSE
  bool hpr_bad;                     // FLD_HPR not 0 and not (HPR_A_HP1 on an hpr_op opcode)
#endif  // CTR_FUSE
};
static inline VhPred vh_pred(const Cmd& c) {
#pragma HLS INLINE
  // Every test as plain logic: bitwise & | on bools (no short-circuit branches, so HLS builds no phi chains), each
  // compare against its own bound in parallel, then a select. Where a test is written differently from
  // validate_t<false>, the comment gives the identity.
  static_assert(SEG_HEAD == ROPE_SEG && SEG_HEAD == 64, "row-op segment tests below assume 64-value segments");
  const VhOp o = vh_op(c);
  const uint64_t B = c.B, N = c.N, K = c.K, M = c.M;
  const uint32_t* p = c.p;
  VhPred v;
  v.o = o;
  // allowed(op): the opcode classes are mutually exclusive, so the OR is validate_t's if-chain
  const uint32_t allowed = (o.ne ? F_YIELD : 0u) | (o.g ? FLAGS_GEMM : 0u) | (o.qx | o.qw | o.qwt ? FLAGS_QUANT : 0u) |
                           (o.norm ? FLAGS_NORM : 0u) | (o.gelu | o.silu ? FLAGS_ACT : 0u) |
                           (o.rope ? FLAGS_ROPE : 0u) | (o.s ? FLAGS_SOFTMAX : 0u) | (o.copy ? FLAGS_COPY : 0u);
#if defined(CTR_QKS) && CTR_QKS
  const uint32_t allowed_q = allowed | (o.qks ? FLAGS_QKSMX : 0u);
#else
  const uint32_t allowed_q = allowed;
#endif
  v.ret = (c.flags & F_RETIRED) != 0;
  v.flg = (c.flags & ~allowed_q) != 0;
  v.dims_nb = (N < 1) | (N > N_MAX) | (B < 1) | (B > B_MAX);
  uint32_t sz = 0, al = 0, ad = 0, pnz = 0;
  for (uint32_t s = 0; s < NSLOTS; s++) {
#pragma HLS UNROLL
    sz |= (slot_zero(c.s[s]) ? 1u : 0u) << s;
    al |= (slot_aligned(c.s[s]) ? 0u : 1u) << s;
    ad |= (c.s[s].addr >= ADDR_LIMIT ? 1u : 0u) << s;
  }
  for (uint32_t i = 0; i < NPARAMS; i++) {
#pragma HLS UNROLL
    pnz |= (p[i] != 0 ? 1u : 0u) << i;
  }
  v.sz = (uint8_t)sz;
  v.al = (uint8_t)al;
  v.ad = (uint8_t)ad;
  v.pnz = (uint16_t)pnz;
  const uint64_t pa = c.s[SLOT_A].pitch, pb = c.s[SLOT_B].pitch, pc = c.s[SLOT_C].pitch, pd = c.s[SLOT_D].pitch,
                 pe = c.s[SLOT_E].pitch;
  const bool n1 = N > 1;
  // GEMM branch
  v.g_dims = (M < ENGINE_LANES) | (M > GEMM_M_MAX) | (M % ENGINE_LANES != 0) | (K < 8) | (K > GEMM_K_MAX) | (K % 8 != 0);
  const uint64_t R = p[P_SEGC], P1 = p[P_SEGF];
  v.g_r = (R > N) | ((R == 0) & (P1 != 0)) | (P1 % ALIGN != 0);
  const uint32_t act = p[P_ACT];
  const bool silu_mul = act == EPI_SILU_MUL;
  v.g_actp = (act > EPI_MAX) | ((act != 0) & (R != 0));
  v.g_actf = (act != 0) & (o.acc | (silu_mul & o.addd));
  v.g_pa = n1 & (pa < 2 * K);  // check_slot A
  // output rows: 4 MO with MO = act == SILU_MUL ? M / 2 : M; 4 (M / 2) = (M & ~1) << 1
  v.g_pc = n1 & (R != 1) & (silu_mul ? pc < ((M & ~1ull) << 1) : pc < 4 * M);
  v.g_pd = n1 & (pd != 0) & (pd < 4 * M);  // check_slot D, pitch 0 ok
  // SOFTMAX branch
  v.s_dims = (K < 8) | (K > SMX_L_MAX) | (K % 8 != 0);
  // NP = p5 ? p5 : N; each NP test as the two tests on p5 and on N, then the select on p5 != 0
  const uint64_t P5 = p[P_NP], NP = P5 ? P5 : N;
  const bool np0 = P5 == 0;
  v.np_bad = np0 ? N > N_MAX : (P5 < N) | (P5 > N_MAX);  // NP < N | NP > N_MAX (NP = N: N < N is false)
  const bool np1 = np0 ? n1 : P5 > 1;                      // NP > 1
  v.np_ne = (!np0) & (P5 != N);                           // NP != N
  v.s_mul = !vh_f32_pos_below(p[P_EPS], 0x7149F2CAu);  // !(mul > 0 && mul < 1e30f)
  v.s_pc = np1 & (pc < 2 * K);
  v.pa4 = n1 & (pa < 4 * K);
  v.pb4 = n1 & (pb < 4 * K);
  v.pc4 = n1 & (pc < 4 * K);
  v.pe256 = n1 & (pe < ROPE_TAB_BYTES);
  // row-unit branch. p1: 64-value segments, SEG = p1 ? 64 : K, nseg = p1 ? K / 64 : 1, so
  // nseg == 1 <=> !p1 | (64 <= K < 128) and nseg > 1 <=> p1 & K >= 128
  const bool p1 = p[P_SEG] != 0;
  v.r_seg = p1 & (p[P_SEG] != SEG_HEAD);
  const uint64_t SEG = p1 ? (uint64_t)SEG_HEAD : K;
  const bool nseg1 = (!p1) | ((K >= SEG_HEAD) & (K < 2 * SEG_HEAD)), ngt1 = p1 & (K >= 2 * SEG_HEAD);
  v.r_dims = (K < 8) | (K % 8 != 0) | (p1 & ((K % SEG_HEAD != 0) | (K / SEG_HEAD > SEG_MAX)));
  const uint64_t segc = p[P_SEGC], segf = p[P_SEGF];
  const int32_t sh = (int32_t)p[P_SHIFT];
  v.r_sh = (sh < -(int32_t)SHIFT_MAX) | (sh > (int32_t)SHIFT_MAX);
  v.r_segp = (segc % ALIGN != 0) | (segf % ALIGN != 0) | (nseg1 & ((segc | segf) != 0));
  v.kbig = K > ROW_K_MAX;
  v.r_cdims = (K % 4 != 0) | (K > ROW_K_MAX) | !nseg1 | v.np_ne | (sh != 0) | (p[P_EPS] != 0);
  v.r_normd = (K > NORM_K_MAX) | !nseg1;
  v.r_eps = !vh_f32_pos_below(p[P_EPS], ONE_BITS);  // !(eps > 0 && eps < 1)
  v.r_actd = (K > ACT_K_MAX) | !nseg1;
  v.r_rseg = (!p1) & (K != ROPE_SEG);  // SEG != ROPE_SEG (p1: SEG = 64 = ROPE_SEG)
  v.np32 = NP % ENGINE_LANES != 0;
  v.wtd = ((!p1) & (K % ENGINE_LANES != 0)) | (NP % 8 != 0);  // SEG % 32 || NP % 8 (p1: SEG = 64)
  // seg_row = (nseg > 1 ? SEG : K) * (q ? 2 : 4); nseg > 1: SEG = 64
  const bool q = o.q;
  v.prow1 = np1 & (ngt1 ? (q ? pc < 2 * SEG_HEAD : pc < 4 * SEG_HEAD) : (q ? pc < 2 * K : pc < 4 * K));
  v.prow2 = ngt1 & (q ? segc < 2 * SEG_HEAD : segc < 4 * SEG_HEAD);
  // segf < 4 pad4(nsc), nsc = QUANT_WT ? SEG : NP; nseg > 1: SEG = 64, 4 pad4(64) = 256. For NP the form without
  // the pad4 adder: segf = 16 s (else r_segp returned ME_PARAM before this test is reached) and NP <= N_MAX (else
  // np_bad / dims_nb returned first, so validate_t's uint32 product 4 pad4(NP) does not wrap):
  // 16 s < 16 ceil(NP / 4) <=> s < NP / 4 <=> segf / 4 < NP
  v.pf = ngt1 & (o.qwt ? segf < 4 * SEG_HEAD : (segf >> 2) < NP);
  v.nseg_gt1 = ngt1;
  // QK_SOFTMAX: M range (QKS_L_MAX), C rows NP of 2 M bytes
#if defined(CTR_QKS) && CTR_QKS
  v.q_mdims = (M < ENGINE_LANES) | (M > QKS_L_MAX) | (M % ENGINE_LANES != 0);
#else
  v.q_mdims = false;
#endif
  v.q_pc = np1 & (pc < 2 * M);
#if CTR_FUSE
  v.hpr_bad = (c.hpr != 0) & !((c.hpr == HPR_A_HP1) & (o.qx | o.qw | o.qwt | o.copy));  // hpr_op(c.op)
#endif  // CTR_FUSE
  // V2 operands (widths: see the head comment)
  const bool kw = o.qw | (o.rope & o.kwf);
  v.ma = (uint16_t)(o.g | o.qks ? ((M >> 5) & 0x1FF) : kw ? ((NP >> 5) & 0x7FF) : ((SEG >> 5) & 0x3FF));
  v.mb = (uint16_t)(o.g | o.qks ? (K & 0x1FFF) : kw ? (SEG & 0x7FFF) : (NP & 0xFFFF));
  return v;
}

struct VhCodes {  // V4: ME code of each segment, 0 = the segment passes
  uint8_t ne, g1, g2, s1, s2, r1, r2, q1, q2;
};
static inline uint32_t vh_g1(const VhOp& o, const VhPred& v, bool pp_g) {
#pragma HLS INLINE
  if (o.acc && o.addd) return ME_FLAGS;
  if (v.g_dims) return ME_DIMS;
  if (v.g_r) return ME_PARAM;
  if (v.g_actp) return ME_PARAM;
  if (v.g_actf) return ME_FLAGS;
  if (v.pnz & ~((1u << P_SEGC) | (1u << P_SEGF) | (1u << P_ACT))) return ME_PARAM;
  if (vh_bit(v.al, SLOT_A) || v.g_pa) return ME_ALIGN;
  if (vh_bit(v.ad, SLOT_A)) return ME_ADDR;
  if (vh_bit(v.al, SLOT_B) || pp_g) return ME_ALIGN;
  if (vh_bit(v.ad, SLOT_B)) return ME_ADDR;
  return ME_OK;
}
static inline uint32_t vh_g2(const VhOp& o, const VhPred& v) {
#pragma HLS INLINE
  if (vh_bit(v.al, SLOT_C) || v.g_pc) return ME_ALIGN;
  if (vh_bit(v.ad, SLOT_C)) return ME_ADDR;
  if (o.addd) {
    if (vh_bit(v.al, SLOT_D) || v.g_pd) return ME_ALIGN;
    if (vh_bit(v.ad, SLOT_D)) return ME_ADDR;
  }
  if (vh_bit(v.al, SLOT_E)) return ME_ALIGN;
  if (vh_bit(v.ad, SLOT_E)) return ME_ADDR;
  if (vh_bit(v.al, SLOT_F)) return ME_ALIGN;
  if (vh_bit(v.ad, SLOT_F)) return ME_ADDR;
  if (o.bias) {
    if (vh_bit(v.al, SLOT_G)) return ME_ALIGN;
    if (vh_bit(v.ad, SLOT_G)) return ME_ADDR;
  }
  const uint32_t used = (1u << SLOT_A) | (1u << SLOT_B) | (1u << SLOT_C) | (1u << SLOT_E) | (1u << SLOT_F) |
                        (o.addd ? 1u << SLOT_D : 0u) | (o.bias ? 1u << SLOT_G : 0u);
  return vh_stray(v.sz, used) ? ME_SLOT : ME_OK;
}
static inline uint32_t vh_s1(const VhOp& o, const VhPred& v) {
#pragma HLS INLINE
  if (v.s_dims) return ME_DIMS;
  if (v.np_bad) return ME_PARAM;
  if (v.s_mul) return ME_PARAM;
  if (v.pnz & ~((1u << P_EPS) | (1u << P_NP))) return ME_PARAM;
  if (!o.q) return ME_FLAGS;
  if (vh_bit(v.al, SLOT_A) || v.pa4) return ME_ALIGN;
  if (vh_bit(v.ad, SLOT_A)) return ME_ADDR;
  return ME_OK;
}
static inline uint32_t vh_s2(const VhOp& o, const VhPred& v) {
#pragma HLS INLINE
  if (vh_bit(v.al, SLOT_C) || v.s_pc) return ME_ALIGN;
  if (vh_bit(v.ad, SLOT_C)) return ME_ADDR;
  if (vh_bit(v.al, SLOT_F)) return ME_ALIGN;
  if (vh_bit(v.ad, SLOT_F)) return ME_ADDR;
  if (o.mask) {
    if (vh_bit(v.al, SLOT_D)) return ME_ALIGN;
    if (vh_bit(v.ad, SLOT_D)) return ME_ADDR;
    if (vh_bit(v.al, SLOT_E)) return ME_ALIGN;
    if (vh_bit(v.ad, SLOT_E)) return ME_ADDR;
  }
  const uint32_t used =
      (1u << SLOT_A) | (1u << SLOT_C) | (1u << SLOT_F) | (o.mask ? (1u << SLOT_D) | (1u << SLOT_E) : 0u);
  return vh_stray(v.sz, used) ? ME_SLOT : ME_OK;
}
static inline uint32_t vh_r1(const VhOp& o, const VhPred& v) {
#pragma HLS INLINE
  if (v.r_seg) return ME_DIMS;
  if (v.r_dims) return ME_DIMS;
  if (v.r_sh) return ME_PARAM;
  if (v.r_segp) return ME_PARAM;
  if (v.pnz & (0xFFFFu << (P_NP + 1)) & 0xFFFFu) return ME_PARAM;
  if (o.copy) {
    if (v.r_cdims) return ME_DIMS;
    if (vh_bit(v.al, SLOT_A) || v.pa4) return ME_ALIGN;
    if (vh_bit(v.ad, SLOT_A)) return ME_ADDR;
    if (vh_bit(v.al, SLOT_C) || v.pc4) return ME_ALIGN;
    if (vh_bit(v.ad, SLOT_C)) return ME_ADDR;
    return ME_OK;
  }
  if (vh_bit(v.pnz, P_EPS) && !o.norm) return ME_PARAM;
  if (v.np_bad) return ME_PARAM;
  if (vh_bit(v.al, SLOT_A) || v.pa4) return ME_ALIGN;
  if (vh_bit(v.ad, SLOT_A)) return ME_ADDR;
  if ((o.qw || o.qwt) && o.q) return ME_FLAGS;
  if (o.rope && o.q && o.kwf) return ME_FLAGS;
  if (o.qx && !o.q) return ME_FLAGS;
  if (o.norm) {
    if (v.r_normd) return ME_DIMS;
    if (v.r_eps) return ME_PARAM;
    if (vh_bit(v.al, SLOT_E)) return ME_ALIGN;
    if (vh_bit(v.ad, SLOT_E)) return ME_ADDR;
  } else if (o.gelu || o.silu) {
    if (v.r_actd) return ME_DIMS;
    if (o.gelu && o.nomul) return ME_FLAGS;
    if (o.silu && !o.nomul) {
      if (vh_bit(v.al, SLOT_B) || v.pb4) return ME_ALIGN;
      if (vh_bit(v.ad, SLOT_B)) return ME_ADDR;
    }
  } else if (o.rope) {
    if (v.r_rseg) return ME_DIMS;
    if (vh_bit(v.al, SLOT_E) || v.pe256) return ME_ALIGN;
    if (vh_bit(v.ad, SLOT_E)) return ME_ADDR;
  } else if (v.kbig) {
    return ME_DIMS;
  }
  return ME_OK;
}
static inline uint32_t vh_r2(const VhOp& o, const VhPred& v, bool pp_r) {
#pragma HLS INLINE
  const bool kw = o.qw || (o.rope && o.kwf), scales = o.q || kw || o.qwt;
  uint32_t used = (1u << SLOT_A) | (1u << SLOT_C);
  if (!o.copy) {
    if (!scales && (vh_bit(v.pnz, P_SHIFT) || v.np_ne)) return ME_PARAM;
    if (vh_bit(v.al, SLOT_C)) return ME_ALIGN;
    if (kw) {
      if (v.np32) return ME_DIMS;
      if (pp_r) return ME_ALIGN;
    } else if (o.qwt) {
      if (v.wtd) return ME_DIMS;
      if (pp_r) return ME_ALIGN;
    } else {
      if (v.prow1) return ME_ALIGN;
      if (v.prow2) return ME_ALIGN;
    }
    if (vh_bit(v.ad, SLOT_C)) return ME_ADDR;
    if (scales) {
      if (vh_bit(v.al, SLOT_F)) return ME_ALIGN;
      if (v.pf) return ME_ALIGN;
      if (vh_bit(v.ad, SLOT_F)) return ME_ADDR;
    } else if (vh_bit(v.pnz, P_SEGF)) {
      return ME_PARAM;
    }
    used |= (o.norm || o.rope ? 1u << SLOT_E : 0u) | (o.silu && !o.nomul ? 1u << SLOT_B : 0u) |
            (scales ? 1u << SLOT_F : 0u);
  }
  return vh_stray(v.sz, used) ? ME_SLOT : ME_OK;
}
// QK_SOFTMAX (validate_qks_t after its flag, N / B tests), in two segments; the port product is the GEMM one
static inline uint32_t vh_q1(const VhPred& v, bool pp_g) {
#pragma HLS INLINE
  if (v.q_mdims) return ME_DIMS;
  if (v.g_dims) return ME_DIMS;  // its K part (M is in range here: 32 <= M <= 256 passes GEMM's M tests)
  if (v.np_bad) return ME_PARAM;
  if (v.s_mul) return ME_PARAM;
  if (v.pnz & ~((1u << P_EPS) | (1u << P_NP))) return ME_PARAM;
  if (vh_bit(v.al, SLOT_A) || v.g_pa) return ME_ALIGN;
  if (vh_bit(v.ad, SLOT_A)) return ME_ADDR;
  if (vh_bit(v.al, SLOT_B) || pp_g) return ME_ALIGN;
  if (vh_bit(v.ad, SLOT_B)) return ME_ADDR;
  return ME_OK;
}
static inline uint32_t vh_q2(const VhOp& o, const VhPred& v) {
#pragma HLS INLINE
  if (vh_bit(v.al, SLOT_C) || v.q_pc) return ME_ALIGN;
  if (vh_bit(v.ad, SLOT_C)) return ME_ADDR;
  const uint32_t rows1[3] = {SLOT_F, SLOT_G, SLOT_H};  // one row each: alignment, then address
  for (uint32_t i = 0; i < 3; i++) {
#pragma HLS UNROLL
    if (vh_bit(v.al, rows1[i])) return ME_ALIGN;
    if (vh_bit(v.ad, rows1[i])) return ME_ADDR;
  }
  if (o.mask) {
    if (vh_bit(v.al, SLOT_D)) return ME_ALIGN;
    if (vh_bit(v.ad, SLOT_D)) return ME_ADDR;
    if (vh_bit(v.al, SLOT_E)) return ME_ALIGN;
    if (vh_bit(v.ad, SLOT_E)) return ME_ADDR;
  }
  const uint32_t used = (1u << SLOT_A) | (1u << SLOT_B) | (1u << SLOT_C) | (1u << SLOT_F) | (1u << SLOT_G) |
                        (1u << SLOT_H) | (o.mask ? (1u << SLOT_D) | (1u << SLOT_E) : 0u);
  return vh_stray(v.sz, used) ? ME_SLOT : ME_OK;
}
static inline VhCodes vh_codes(const VhPred& v, uint32_t pp) {
#pragma HLS INLINE
  const VhOp& o = v.o;
  VhCodes k;
  k.ne = (uint8_t)(v.sz != 0xFF ? ME_SLOT : v.pnz ? ME_PARAM : ME_OK);
  k.g1 = (uint8_t)vh_g1(o, v, vh_bit(pp, 0));
  k.g2 = (uint8_t)vh_g2(o, v);
  k.s1 = (uint8_t)vh_s1(o, v);
  k.s2 = (uint8_t)vh_s2(o, v);
  k.r1 = (uint8_t)vh_r1(o, v);
  k.r2 = (uint8_t)vh_r2(o, v, vh_bit(pp, 1));
  k.q1 = (uint8_t)vh_q1(v, vh_bit(pp, 0));
  k.q2 = (uint8_t)vh_q2(o, v);
  return k;
}
static inline uint32_t vh_final(const VhPred& v, const VhCodes& k) {
#pragma HLS INLINE
  const VhOp& o = v.o;
  if (v.ret || v.flg) return ME_FLAGS;
#if CTR_FUSE
  // FLD_HPR after the flag tests (validate_t; validate_qks_t after its F_QOUT test: QK_SOFTMAX is no hpr_op)
  if (o.qks) return !o.q ? ME_FLAGS : v.hpr_bad ? ME_SLOT : v.dims_nb ? ME_DIMS : k.q1 ? k.q1 : k.q2;
  if (v.hpr_bad) return ME_SLOT;
#else
  if (o.qks) return !o.q ? ME_FLAGS : v.dims_nb ? ME_DIMS : k.q1 ? k.q1 : k.q2;
#endif  // CTR_FUSE
  if (o.ne) return k.ne;
  if (v.dims_nb) return ME_DIMS;
  if (o.g) return k.g1 ? k.g1 : k.g2;
  if (o.s) return k.s1 ? k.s1 : k.s2;
  return k.r1 ? k.r1 : k.r2;
}
static inline uint32_t validate_hw(const Cmd& c) {
#pragma HLS INLINE off
  const VhPred v = ctr_reg<1>(vh_pred(c));
  const uint32_t mp = (uint32_t)v.ma * (uint32_t)v.mb;  // < 2^27
#pragma HLS BIND_OP variable = mp op = mul impl = dsp latency = 2
  const uint64_t port = (uint64_t)ctr_reg<2>(mp) * 16;
  const uint32_t pp = (c.s[SLOT_B].pitch < port ? 1u : 0u) |
                      ((c.s[SLOT_C].pitch < port || (v.nseg_gt1 && c.p[P_SEGC] < port)) ? 2u : 0u);
  const VhCodes k = ctr_reg<4>(vh_codes(v, ctr_reg<3>(pp)));
  return ctr_reg<5>(vh_final(v, k));
}

// list-mode start registers and ap_return
static inline uint32_t start_m(uint32_t first, bool step) {
  return (MODE_MAGIC << 24) | ((step ? 1u : 0u) << MODE_STEP_BIT) | (first & MAX_INDEX);
}

#ifndef __SYNTHESIS__
// ---------------------------------------------------------------- reference arithmetic (host only)
namespace ref {

// The int16 quantizer (CONTRACT.md 2), = fpga/kernels/quantize/quant_int16.h = pack_float._quantize_int16 =
// precision_emulation.quant_sym except all-zero rows (s = 1.0). Build with -ffp-contract=off (SSE, no x87).
static inline float scale_of_amax(uint32_t amax_bits) {
  if (amax_bits == 0) return 1.0f;
  const float a = u2f(amax_bits > TINY_BITS ? amax_bits : TINY_BITS);
  return a / 32767.0f;
}
static inline int16_t quant_elem(float x, float s) {
  float v = x / s;          // fl32
  v = nearbyintf(v);        // round half to even (default rounding mode)
  if (v > 32767.0f) v = 32767.0f;
  if (v < -32767.0f) v = -32767.0f;
  return (int16_t)v;
}
// one row (or segment) of n values: q[n], returns s; shift: the stored s is s * 2^shift (exact power of two)
static inline float quant_row(const float* x, uint32_t n, int16_t* q, int shift = 0) {
  uint32_t a = 0;
  for (uint32_t j = 0; j < n; j++) {
    const uint32_t m = f2u(x[j]) & 0x7FFFFFFFu;
    a = m > a ? m : a;
  }
  const float s = scale_of_amax(a);
  for (uint32_t j = 0; j < n; j++) q[j] = quant_elem(x[j], s);
  return a == 0 ? 1.0f : ldexpf(s, shift);  // zero rows store 1.0 whatever the shift
}

// The Xilinx FP32 cores flush denormal inputs and results to zero and keep the sign (int16_linear.h ftz).
static inline float ftz(float f) {
  uint32_t u = f2u(f);
  if (((u >> 23) & 0xFF) == 0) u &= 0x80000000u;
  return u2f(u);
}
static inline float fmul_hw(float a, float b) { return ftz(ftz(a) * ftz(b)); }
static inline float fadd_hw(float a, float b) { return ftz(ftz(a) + ftz(b)); }

// GEMM epilogue (CONTRACT.md 2.3): acc = exact sum_k Xq[n][k] Wq[m][k] (|acc| < 2^42)
//   y = ((fl(acc) * s_row[m]) * s_tok[n]) [+ bias[m]] [+ D[n][m] or + C[n][m] (F_ACC)], each step one FP32 op.
static inline float gemm_out(int64_t acc, float s_row, float s_tok, const float* bias, const float* addend) {
  float y = fmul_hw(fmul_hw((float)acc, s_row), s_tok);
  if (bias) y = fadd_hw(y, *bias);
  if (addend) y = fadd_hw(y, *addend);
  return y;
}

}  // namespace ref
#endif

}  // namespace ctr
