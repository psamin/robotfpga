// Host DLL of the hp_reads units for the full-policy check (policy_check.py, ctypes): the HLS C++ of
// hpr_quant.h / hpr_softmax.h runs here on a local memory image, exactly as in tb_hpr_*, with hp1 a separate copy
// of the inputs. Also the unfused qz::row_mode / smx::softmax_mode for the same calls (hpr < 0), so the policy
// check can compare the two on every call.
//   g++ -O2 -std=c++14 -ffp-contract=off -shared -static -o build/hpr.dll hpr_dll.cpp -I<Vitis_HLS>/include
#include <stdint.h>
#include <string.h>

#include <vector>

#include "hpr_quant.h"
#include "hpr_softmax.h"

typedef ap_uint<128> W;

namespace {
struct Img {
  std::vector<W> v;
  explicit Img(size_t words) : v(words, 0) {}
  W* p() { return v.data(); }  // byte address 0 = word 0
  void set32(uint64_t a, uint32_t x) { v[a >> 4].range(32 * ((a >> 2) & 3) + 31, 32 * ((a >> 2) & 3)) = x; }
  uint32_t get32(uint64_t a) const { return (uint32_t)v[a >> 4].range(32 * ((a >> 2) & 3) + 31, 32 * ((a >> 2) & 3)); }
  uint16_t get16(uint64_t a) const { return (uint16_t)v[a >> 4].range(16 * ((a >> 1) & 7) + 15, 16 * ((a >> 1) & 7)); }
};
static inline uint64_t up(uint64_t x, uint64_t a) { return (x + a - 1) / a * a; }
}  // namespace

// QUANT_X of rows x (rows, cols FP32, cols % 8 == 0), one scale per row, stored scale s * 2^shift.
// hpr: 1 = field 56 = HPR_A_HP1 (hp_reads), 0 = HPR off, -1 = the unfused qz::row_mode. Returns ME_* (0 ok).
extern "C" __declspec(dllexport) int hpr_quant_x(const float* x, int rows, int cols, int shift, int hpr, int16_t* q,
                                                 float* s) {
  if (rows < 1 || rows > 65535 || cols < 8 || cols % 8 || cols > 16384) return 100;
  const uint64_t A = 4096, Cb = up(A + (uint64_t)rows * cols * 4 + 256, 4096);
  const uint64_t F = up(Cb + (uint64_t)rows * cols * 2 + 256, 256), end = F + 4 * up(rows, 4) + 256;
  Img m(end / 16 + 1), h(end / 16 + 1);
  for (uint64_t i = 0; i < (uint64_t)rows * cols; i++) {
    uint32_t b;
    memcpy(&b, &x[i], 4);
    m.set32(A + 4 * i, b);
    h.set32(A + 4 * i, b);
  }
  ctr::Cmd c;
  memset(&c, 0, sizeof c);
  c.op = ctr::OP_QUANT_X;
  c.flags = ctr::F_QOUT;
  c.K = cols;
  c.N = rows;
  c.B = 1;
  c.s[ctr::SLOT_A] = {A, (uint32_t)(4 * cols), 0};
  c.s[ctr::SLOT_C] = {Cb, (uint32_t)(2 * cols), 0};
  c.s[ctr::SLOT_F] = {F, 0, 0};
  c.p[ctr::P_SHIFT] = (uint32_t)shift;
  uint32_t r = ctr::validate(c);
  if (r) return (int)r;
  if (hpr < 0) {
    r = qz::row_mode(c, m.p(), m.p());
  } else {
    const uint32_t f56 = hpr ? hpr::HPR_A_HP1 : 0;
    r = hpr::validate_hpr(c, f56);
    if (r) return (int)r;
    r = hpq::row_mode_hpr(c, f56, h.p(), m.p(), m.p());
  }
  for (uint64_t i = 0; i < (uint64_t)rows * cols; i++) q[i] = (int16_t)m.get16(Cb + 2 * i);
  for (int n = 0; n < rows; n++) {
    const uint32_t b = m.get32(F + 4 * n);
    memcpy(&s[n], &b, 4);
  }
  return (int)r;
}

// SOFTMAX of B items x N rows x L keys (scores FP32, contiguous), optional rank masks D[N] / E[L] shared by every
// item (stride 0), p0 = score multiplier. q (B, N, L) int16, s (B, N) the 1/sum scales. hpr as above.
extern "C" __declspec(dllexport) int hpr_softmax(const float* x, int B, int N, int L, const int32_t* D,
                                                 const int32_t* E, int mask, float p0, int hpr, int16_t* q,
                                                 float* s) {
  if (B < 1 || N < 1 || L < 8 || L > 256 || L % 8) return 100;
  const uint64_t NP4 = up(N, 4);
  const uint64_t A = 4096, Cb = up(A + (uint64_t)B * N * L * 4 + 256, 4096);
  const uint64_t F = up(Cb + (uint64_t)B * N * L * 2 + 256, 256);
  const uint64_t Dd = up(F + (uint64_t)B * NP4 * 4 + 256, 256), Ee = up(Dd + NP4 * 4 + 256, 256);
  const uint64_t end = Ee + 4 * (uint64_t)L + 256;
  Img m(end / 16 + 1), h(end / 16 + 1);
  for (uint64_t i = 0; i < (uint64_t)B * N * L; i++) {
    uint32_t b;
    memcpy(&b, &x[i], 4);
    m.set32(A + 4 * i, b);
    h.set32(A + 4 * i, b);
  }
  if (mask) {
    for (int n = 0; n < (int)NP4; n++) {
      const uint32_t v = n < N ? (uint32_t)D[n] : 0xFFFFFFFFu;
      m.set32(Dd + 4 * n, v);
      h.set32(Dd + 4 * n, v);
    }
    for (int k = 0; k < L; k++) {
      m.set32(Ee + 4 * k, (uint32_t)E[k]);
      h.set32(Ee + 4 * k, (uint32_t)E[k]);
    }
  }
  ctr::Cmd c;
  memset(&c, 0, sizeof c);
  c.op = ctr::OP_SOFTMAX;
  c.flags = ctr::F_QOUT | (mask ? ctr::F_MASK : 0);
  c.K = L;
  c.N = N;
  c.B = B;
  c.s[ctr::SLOT_A] = {A, (uint32_t)(4 * L), (uint32_t)(4 * L * N)};
  c.s[ctr::SLOT_C] = {Cb, (uint32_t)(2 * L), (uint32_t)(2 * L * N)};
  c.s[ctr::SLOT_F] = {F, 0, (uint32_t)(4 * NP4)};
  if (mask) {
    c.s[ctr::SLOT_D] = {Dd, 0, 0};
    c.s[ctr::SLOT_E] = {Ee, 0, 0};
  }
  memcpy(&c.p[ctr::P_EPS], &p0, 4);
  uint32_t r = ctr::validate(c);
  if (r) return (int)r;
  if (hpr < 0) {
    r = smx::softmax_mode(c, m.p(), m.p());
  } else {
    const uint32_t f56 = hpr ? hpr::HPR_A_HP1 : 0;
    r = hpr::validate_hpr(c, f56);
    if (r) return (int)r;
    r = hps::softmax_mode_hpr(c, f56, h.p(), m.p(), m.p());
  }
  for (uint64_t i = 0; i < (uint64_t)B * N * L; i++) q[i] = (int16_t)m.get16(Cb + 2 * i);
  for (int b = 0; b < B; b++)
    for (int n = 0; n < N; n++) {
      const uint32_t v = m.get32(F + 4 * (b * NP4 + n));
      memcpy(&s[b * N + n], &v, 4);
    }
  return (int)r;
}
