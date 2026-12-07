// Vitis HLS unit top of the merged row unit (row_unit.h): record fetch + contract decode + validate_hw +
// ru::row_mode, on float_top's hp0 / io bundles. The unit's own cost is the row_mode instance in the report (the top
// adds the fetch, decode, validate_hw and the m_axi / s_axilite adapters that float_top already has).
// -DRU_TOP_OLD (for the before / after comparison, built in a tree of the replaced headers): the four mode
// functions behind float_seq.h's former dispatch switch instead, in one INLINE-off function (row_unit_old).
// -DFSTREAM_FUSE=1: the hp_reads row unit (ru_hpr.h) with float_top's hp1 bundle beside hp0 and io; FLD_HPR is the
// record's field 56 (raw, as the contract's decode will carry it).
//   cd fpga/kernels/quantize && vitis_hls -f run_ru_hls.tcl
#ifdef RU_TOP_OLD
#include "quant_mode.h"
#include "../norm_residual/norm_residual.h"
#include "../gelu_silu/gelu_silu.h"
#include "../rope/rope_mode.h"
static uint32_t row_unit_old(const ctr::Cmd& c, const qz::word_t* hp0, const qz::word_t* io_rd, qz::word_t* io_wr) {
#pragma HLS INLINE off
  uint32_t r = ctr::ME_OK;
  switch (c.op) {
    case ctr::OP_NORM: r = nr::norm_mode(c, hp0, io_rd, io_wr); break;
    case ctr::OP_GELU:
    case ctr::OP_SILU_MUL: r = gs::act_mode(c, io_rd, io_wr); break;
    case ctr::OP_ROPE: r = rope::rope_mode(c, hp0, io_rd, io_wr); break;
    default: r = qz::row_mode(c, io_rd, io_wr); break;
  }
  return r;
}
#else
#include "row_unit.h"
#endif

#if RU_HPR
int ru_top(const qz::word_t* hp, const qz::word_t* hp1, const qz::word_t* xmem, qz::word_t* ymem, int M, int K, int N) {
#pragma HLS INTERFACE mode = m_axi port = hp1 offset = slave bundle = hp1 max_read_burst_length = 256 num_read_outstanding = 16 depth = 1048576
#else
int ru_top(const qz::word_t* hp, const qz::word_t* xmem, qz::word_t* ymem, int M, int K, int N) {
#endif
#pragma HLS INTERFACE mode = m_axi port = hp offset = slave bundle = hp0 max_read_burst_length = 256 num_read_outstanding = 16 depth = 1048576
#pragma HLS INTERFACE mode = m_axi port = xmem offset = slave bundle = io max_read_burst_length = 256 depth = 1048576
#pragma HLS INTERFACE mode = m_axi port = ymem offset = slave bundle = io max_write_burst_length = 256 depth = 1048576
#pragma HLS INTERFACE mode = s_axilite port = M
#pragma HLS INTERFACE mode = s_axilite port = K
#pragma HLS INTERFACE mode = s_axilite port = N
#pragma HLS INTERFACE mode = s_axilite port = return
  (void)N;
  const qz::wa_t rec = qz::wa_t((uint32_t)K) + qz::wa_t((uint32_t)M & ctr::MAX_INDEX) * ctr::REC_WORDS;
  uint32_t f[ctr::REC_FIELDS];
#pragma HLS ARRAY_PARTITION variable = f complete
fetch:
  for (unsigned w = 0; w < ctr::REC_WORDS; w++) {
#pragma HLS PIPELINE II = 1
    const qz::word_t v = xmem[rec + w];
    for (int j = 0; j < 4; j++) {
#pragma HLS UNROLL
      f[4 * w + j] = (uint32_t)v.range(32 * j + 31, 32 * j);
    }
  }
  ctr::Cmd c;
  const uint32_t st = ctr::decode(f, c);
  if (st) return (int)(st << 8);
  const uint32_t me = ctr::validate_hw(c);
  if (me) return (int)((ctr::ST_MODE_ERROR << 8) | me);
#ifdef RU_TOP_OLD
  const uint32_t r = row_unit_old(c, hp, xmem, ymem);
#elif RU_HPR
  const uint32_t r = ru::row_mode(c, f[56], hp, hp1, xmem, ymem);  // the single dispatch site
#else
  const uint32_t r = ru::row_mode(c, hp, xmem, ymem);  // the single dispatch site
#endif
  return r ? (int)((ctr::ST_MODE_ERROR << 8) | r) : 0;
}
