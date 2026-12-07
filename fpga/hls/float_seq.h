// The integrated float_top (-DFSTREAM_ARITH=16 -DFSTREAM_SEQ=1): the sequencer's command walk as the body
// (fpga/kernels/sequencer/seq_core.h, CONTRACT.md 3 and E-9), dispatching every record to its unit:
//   GEMM                          fgemm::gemm_unit (gemm_contract.h: the int16 engine behind the contract record)
//   QUANT_X / QUANT_W / QUANT_WT / COPY / NORM / GELU / SILU_MUL / ROPE
//                                 ru::row_mode                     (fpga/kernels/quantize/row_unit.h)
//   SOFTMAX                       smx::softmax_mode                (fpga/kernels/softmax/softmax_core.h)
// FUSED variant (-DFSTREAM_FUSE=1): QK_SOFTMAX also goes to fgemm::gemm_unit (Q.K^T + the softmax processes, qks_tail.h),
// the row unit reads slot A of QUANT_* / COPY over io + hp1 when FLD_HPR asks for it (quantize/ru_hpr.h), and there
// is no standalone SOFTMAX unit: OP_SOFTMAX returns ME_UNIT (ST_MODE_ERROR, nothing touched); the FUSED list has
// no SOFTMAX records (contract_plan.py --fuse).
// Every mode function has exactly one call site (below) and is INLINE off: one hardware instance each. The row ops
// are the contract's one shared row unit (CONTRACT.md 4.1): one DATAFLOW region with one reader, one row buffer,
// one quantizer and one writer, and the NORM / GELU-SiLU / RoPE front ends beside them; for every record it writes
// what nr::norm_mode, gs::act_mode, rope::rope_mode and qz::row_mode wrote (quantize/tb_row_unit.cpp).
//
// Ports: every pointer register is 0 in list mode, so port[addr >> 4] is the byte address of the record.
//   hp0..hp3   weight blobs (GEMM), hp0 also the host constants: NORM gamma/beta, the RoPE tables
//   io         xmem = every activation read (records, X, scales, rows), ymem = every write
//   (HLS allows one io-reading process per DATAFLOW region: the GEMM unit's reader also fetches the addend rows)
// The C model (host) instantiates the same template with the host word types (fstream::WPort / IoWord, 16-byte
// structs); the kernels take their ap_uint<128> view of the same bytes.
#pragma once
#include "gemm_contract.h"

#include "../kernels/sequencer/seq_core.h"
#include "../kernels/quantize/row_unit.h"
#include "../kernels/softmax/softmax_core.h"

namespace fseq {

typedef ap_uint<128> KWord;  // the kernels' io / hp word

template <class T>
static inline const KWord* kw(const T* p) {
#pragma HLS INLINE
  static_assert(sizeof(T) == sizeof(KWord), "io words are 128 bits");
  return reinterpret_cast<const KWord*>(p);
}
template <class T>
static inline KWord* kw(T* p) {
#pragma HLS INLINE
  static_assert(sizeof(T) == sizeof(KWord), "io words are 128 bits");
  return reinterpret_cast<KWord*>(p);
}

// The row ops: one call site, one merged row unit (hp0: NORM gamma / beta and the RoPE tables).
#if RU_HPR
// FSTREAM_FUSE=1: the hp_reads row unit also reads slot A over hp1 when the record's FLD_HPR (field 56) asks for it
// (quantize/ru_hpr.h). FSEQ_HPR(c) is that field as the decoded command carries it.
#ifndef FSEQ_HPR
#define FSEQ_HPR(c) ((c).hpr)
#endif
static_assert(rh::HPR_A_HP1 == ctr::HPR_A_HP1, "ru_hpr.h and contract.h name the same FLD_HPR value");
template <class WP, class W>
static uint32_t row_unit(const ctr::Cmd& c, const WP* hp0, const WP* hp1, const W* io_rd, W* io_wr) {
#pragma HLS INLINE off
  const uint32_t r = ru::row_mode(c, FSEQ_HPR(c), kw(hp0), kw(hp1), kw(io_rd), kw(io_wr));
  QZ_WAIT();  // timing round 2: the unit's done and return value leave from a state register (one clock)
  return r;
}
#else
template <class WP, class W>
static uint32_t row_unit(const ctr::Cmd& c, const WP* hp0, const W* io_rd, W* io_wr) {
#pragma HLS INLINE off
  const uint32_t r = ru::row_mode(c, kw(hp0), kw(io_rd), kw(io_wr));
  QZ_WAIT();  // timing round 2: the unit's done and return value leave from a state register (one clock)
  return r;
}
#endif

#if !CTR_FUSE
// The softmax unit (LEAN): one call site, INLINE off, so its done and return value leave from a state register of
// its own (timing round 2, group E1: softmax_mode's ap_done is its DATAFLOW region's, which otherwise reached the
// walker's FSM combinationally; csynth int16seq_fix2: softmax_mode ap_done = state5 & the region's done).
template <class W>
static uint32_t smx_unit(const ctr::Cmd& c, const W* io_rd, W* io_wr) {
#pragma HLS INLINE off
  const uint32_t r = smx::softmax_mode(c, kw(io_rd), kw(io_wr));
  QZ_WAIT();  // one clock: the unit's done comes from its own state register
  return r;
}
#endif  // CTR_FUSE

struct Units {
  template <class WP, class WW>
  static uint32_t gemm(const ctr::Cmd& c, const WP* hp0, const WP* hp1, const WP* hp2, const WP* hp3, const WW* io_rd,
                       WW* io_wr) {
#pragma HLS INLINE
    return fgemm::gemm_unit(c, hp0, hp1, hp2, hp3, io_rd, io_wr);
  }
  template <class WP, class WW>
#if RU_HPR
  static uint32_t row(const ctr::Cmd& c, const WP* hp0, const WP* hp1, const WP*, const WP*, const WW* io_rd,
                      WW* io_wr) {
#pragma HLS INLINE
    return row_unit(c, hp0, hp1, io_rd, io_wr);
  }
#else
  static uint32_t row(const ctr::Cmd& c, const WP* hp0, const WP*, const WP*, const WP*, const WW* io_rd, WW* io_wr) {
#pragma HLS INLINE
    return row_unit(c, hp0, io_rd, io_wr);
  }
#endif
  template <class WP, class WW>
  static uint32_t softmax(const ctr::Cmd& c, const WP*, const WP*, const WP*, const WP*, const WW* io_rd, WW* io_wr) {
#pragma HLS INLINE
#if CTR_FUSE
    (void)c;
    (void)io_rd;
    (void)io_wr;
    return ctr::ME_UNIT;  // FUSED: no SOFTMAX unit (its processes live in the GEMM unit, for QK_SOFTMAX)
#else
    return smx_unit(c, io_rd, io_wr);
#endif  // CTR_FUSE
  }
};

}  // namespace fseq
