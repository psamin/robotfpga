// Standalone Vitis HLS top of the hp_reads fusion, csynth only (the host tbs run the same source with g++).
// It has float_top's exact bus interfaces (fpga/hls/float_top.cpp: m_axi hp0..hp3 READ_ONLY 128-bit, io = xmem
// read + ymem write, s_axi_control M/K/N, int return), fetches one 256-byte record over io from K << 4 (as the
// sequencer does in list mode), decodes it, takes field 56 (hpr::FLD_HPR) and calls one of two mode functions,
// each from exactly one call site, so the csynth report shows each as its own instance:
//   default            hpq::row_mode_hpr (QUANT_X / QUANT_W / QUANT_WT / COPY) and hps::softmax_mode_hpr
//   -DHPR_BASELINE     qz::row_mode and smx::softmax_mode: the integrator's current (unfused) units, same top
// The difference of the two builds is what the fusion costs inside float_top.
#ifndef HPR_BASELINE
#include "hpr_quant.h"
#include "hpr_softmax.h"
#else
#include "../../quantize/quant_mode.h"
#include "../../softmax/softmax_core.h"
#include "hpr_contract.h"
#endif

typedef ap_uint<128> HWord;

int hpr_top(const HWord* w0, const HWord* w1, const HWord* w2, const HWord* w3, const HWord* xmem, HWord* ymem, int M,
            int K, int N) {
#pragma HLS INTERFACE mode = m_axi port = w0 offset = slave bundle = hp0 max_read_burst_length = 256 num_read_outstanding = 16 depth = 1048576
#pragma HLS INTERFACE mode = m_axi port = w1 offset = slave bundle = hp1 max_read_burst_length = 256 num_read_outstanding = 16 depth = 1048576
#pragma HLS INTERFACE mode = m_axi port = w2 offset = slave bundle = hp2 max_read_burst_length = 256 num_read_outstanding = 16 depth = 1048576
#pragma HLS INTERFACE mode = m_axi port = w3 offset = slave bundle = hp3 max_read_burst_length = 256 num_read_outstanding = 16 depth = 1048576
#pragma HLS INTERFACE mode = m_axi port = xmem offset = slave bundle = io max_read_burst_length = 256 depth = 1048576
#pragma HLS INTERFACE mode = m_axi port = ymem offset = slave bundle = io max_write_burst_length = 256 depth = 1048576
#pragma HLS INTERFACE mode = s_axilite port = M
#pragma HLS INTERFACE mode = s_axilite port = K
#pragma HLS INTERFACE mode = s_axilite port = N
#pragma HLS INTERFACE mode = s_axilite port = return
  (void)w0;
  (void)w2;
  (void)w3;
  (void)M;
  (void)N;
  uint32_t f[ctr::REC_FIELDS];
#pragma HLS ARRAY_PARTITION variable = f complete
  const uint64_t rw = (uint64_t)(uint32_t)K;  // list base >> 4 (record 0)
fetch:
  for (unsigned w = 0; w < ctr::REC_WORDS; w++) {
#pragma HLS PIPELINE II = 1
    const HWord v = xmem[rw + w];
    for (int j = 0; j < 4; j++) {
#pragma HLS UNROLL
      f[4 * w + j] = (uint32_t)v.range(32 * j + 31, 32 * j);
    }
  }
  ctr::Cmd c;
  const uint32_t st = ctr::decode(f, c);
  if (st != ctr::ST_END) return (int)(0x100 | st);
  const uint32_t hpr = f[hpr::FLD_HPR];
  if (hpr::validate_hpr(c, hpr) != ctr::ME_OK) return 0x200;
  uint32_t r;
#ifndef HPR_BASELINE
  if (c.op == ctr::OP_SOFTMAX) r = hps::softmax_mode_hpr(c, hpr, w1, xmem, ymem);
  else r = hpq::row_mode_hpr(c, hpr, w1, xmem, ymem);
#else
  (void)w1;
  if (c.op == ctr::OP_SOFTMAX) r = smx::softmax_mode(c, xmem, ymem);
  else r = qz::row_mode(c, xmem, ymem);
#endif
  return (int)r;
}
