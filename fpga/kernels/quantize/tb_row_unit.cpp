// Host testbench of the merged row unit (row_unit.h, ru::row_mode) against the four mode functions it replaces in
// float_top (qz::row_mode, nr::norm_mode, gs::act_mode, rope::rope_mode), each verified bit-exact against its own
// emulator by its own testbench. For every case one memory image (random FP32 inputs, random garbage in every output
// buffer and in the gaps between buffers) is run through both; the return codes and the WHOLE images must be equal,
// byte for byte, and no stream may hold a token after a call.
//
// Cases: random valid records of every row opcode and flag combination (validate() == ME_OK, shapes around every
// reader / writer path: short rows, shift-back tails, two-pass rows, segments, KW / VW tiling, zero rows, pad lanes,
// gaps, items, two DDR bases), the row-op shapes of the -12392 chunk list (contract_plan.py: K, flags, NP, p1..p5,
// pitches; N cut to keep the run short, plus a few at full size), and malformed records (same code, nothing
// touched).
//   g++ -std=c++14 -O2 -ffp-contract=off -DGS_NSB=10 -I<Vitis_HLS>/include -I. -I.. tb_row_unit.cpp -static
//   tb_row_unit.exe [cases per kind (default 40)] [seed]
// Deadlock model: the same with -DRU_DFSIM -DNR_DFSIM -I../norm_residual/dfsim ahead of the Vitis include: the
// reference runs on unbounded FIFOs, the merged unit with every process a thread on FIFOs bounded at the pragma
// depths (ru_dfsim_depth below); a stall exits with code 3 (DEADLOCK).
#include <stdint.h>
#include <stdio.h>
#include <string.h>

#include <cmath>
#include <cstdlib>
#include <random>
#include <string>
#include <vector>

#include "row_unit.h"

namespace nr {
long g_leftover = 0;
}

#ifdef RU_DFSIM
static bool g_unbounded = false;  // the reference modes run sequentially: their FIFOs must not bound
int nr_dfsim_depth(const std::string& n) {
  if (g_unbounded) return 1 << 30;
  struct D {
    const char* n;
    int d;
  };
  static const D t[] = {
      {"qz_xs", QZ_D_XS},     {"qz_am", QZ_D_AM},     {"qz_d", QZ_D_D},         {"qz_ss", QZ_D_SS},
      {"qz_sf", QZ_D_SF},     {"qz_ow", QZ_D_OW},     {"qz_sq", QZ_D_SQ},       {"qz_hd", QZ_D_HD},
      {"qz_dd", QZ_D_DD},     {"ru_xq", RU_D_SIDE},   {"ru_xn", RU_D_NORM},     {"ru_xa", RU_D_SIDE},
      {"ru_xr", RU_D_SIDE},   {"ru_zn", RU_D_NORM},   {"ru_za", RU_D_SIDE},     {"ru_zr", RU_D_SIDE},
      {"ru_xz", RU_D_SIDE},   {"ru_gbs", RU_D_GBS},   {"ru_cs", RU_D_CS},       {"ru_rs", RU_D_RS},
      {"nr_f2", nr::RFD},     {"nr_fs", 4},           {"nr_fv", 4},             {"nr_fm", 4},
      {"nr_f2s", NR_D_F2S},
#if RU_HPR
      {"hq_xs0", HQ_D_XS},    {"hq_xs1", HQ_D_XS},    {"hq_d0", HQ_D_D0},       {"hq_d1", HQ_D_D1},
      {"hq_ow0", HQ_D_OW},    {"hq_ow1", HQ_D_OW},    {"hq_owm", HQ_D_OM},
      {"anon", HQ_D_RQ},  // ru_df_h's row FIFOs rq[8] (the only unnamed streams)
#endif
  };
  for (const D& e : t)
    if (n == e.n) return e.d;
  fprintf(stderr, "ru_dfsim_depth: unknown stream %s\n", n.c_str());
  std::exit(2);
}
#endif

typedef ap_uint<128> word_t;

// ---------------------------------------------------------------- memory image
struct Img {
  uint64_t base;          // byte address of u[0]
  std::vector<uint32_t> u;
  word_t* ptr() { return reinterpret_cast<word_t*>(u.data()) - (base >> 4); }
  uint32_t& at(uint64_t addr) { return u[(addr - base) >> 2]; }
};

static std::mt19937_64 rng;
static uint32_t r32() { return (uint32_t)rng(); }
static int rint_(int lo, int hi) { return lo + (int)(rng() % (uint64_t)(hi - lo + 1)); }
static bool chance(int pct) { return (int)(rng() % 100) < pct; }

// an FP32 around 2^(e0 - 127): mostly normal, some zeros / denormals, specials when allowed
static uint32_t rf32(int e0, bool special) {
  const int r = (int)(rng() % 1000);
  const uint32_t s = (uint32_t)(rng() & 1) << 31;
  if (r < 15) return s;                                    // +-0
  if (r < 22) return s | (r32() & 0x7FFFFF);               // denormal
  if (special && r < 25) return s | 0x7F800000u;           // inf
  if (special && r < 27) return 0x7FC00000u | (r32() & 0x3FFFFF);  // NaN
  std::normal_distribution<double> nd(0.0, 2.0);
  int e = e0 + (int)std::lround(nd(rng));
  if (e < 1) e = 1;
  if (e > 254) e = 254;
  return s | ((uint32_t)e << 23) | (r32() & 0x7FFFFF);
}

// bump allocator over one image
struct Alloc {
  uint64_t base, off = 0;
  explicit Alloc(uint64_t b) : base(b) {}
  uint64_t get(uint64_t bytes) {
    off += 16 * (uint64_t)rint_(0, 4);  // a gap of garbage before every buffer
    const uint64_t a = base + off;
    off += (bytes + 15) / 16 * 16;
    return a;
  }
};

static ctr::Slot slot(uint64_t addr, uint32_t pitch, uint32_t stride) {
  ctr::Slot s;
  s.addr = addr;
  s.pitch = pitch;
  s.stride = stride;
  return s;
}
static uint32_t padb(uint32_t bytes, int extra_words) { return (bytes + 15) / 16 * 16 + 16 * extra_words; }

// ---------------------------------------------------------------- one case
struct Case {
  ctr::Cmd c;
  uint64_t end;  // image end
  std::string name;
};

static uint64_t g_cases = 0, g_fail = 0, g_words = 0, g_hpr = 0;

static uint32_t run_ref(const ctr::Cmd& c, word_t* m) {
  switch (c.op) {
    case ctr::OP_NORM: return nr::norm_mode(c, m, m, m);
    case ctr::OP_GELU:
    case ctr::OP_SILU_MUL: return gs::act_mode(c, (const word_t*)m, m);
    case ctr::OP_ROPE: return rope::rope_mode(c, m, m, m);
    default: return qz::row_mode(c, m, m);
  }
}

static bool g_verbose = false;
static void check(const Case& k, bool special_data, int e0) {
  if (g_verbose)
    printf("case %llu %s: op 0x%02x flags 0x%x K %u N %u B %u p1 %u p5 %u segc %u segf %u A %llx/%u/%u B %llx C %llx/%u/%u "
           "E %llx/%u F %llx/%u end %llx\n",
           (unsigned long long)g_cases, k.name.c_str(), k.c.op, k.c.flags, k.c.K, k.c.N, k.c.B, k.c.p[ctr::P_SEG],
           k.c.p[ctr::P_NP], k.c.p[ctr::P_SEGC], k.c.p[ctr::P_SEGF], (unsigned long long)k.c.s[0].addr, k.c.s[0].pitch,
           k.c.s[0].stride, (unsigned long long)k.c.s[1].addr, (unsigned long long)k.c.s[2].addr, k.c.s[2].pitch,
           k.c.s[2].stride, (unsigned long long)k.c.s[4].addr, k.c.s[4].pitch, (unsigned long long)k.c.s[5].addr,
           k.c.s[5].stride, (unsigned long long)k.end);
  Img a;
  a.base = k.c.s[ctr::SLOT_A].addr & ~(uint64_t)0xFFFFF;  // images start on a 1 MB boundary below A
  for (int s = 0; s < (int)ctr::NSLOTS; s++)
    if (k.c.s[s].addr && k.c.s[s].addr < a.base) a.base = k.c.s[s].addr & ~(uint64_t)0xFFFFF;
  const uint64_t bytes = (k.end - a.base + 4096 + 15) / 16 * 16;
  a.u.resize(bytes / 4);
  for (auto& x : a.u) x = rf32(e0, special_data);
  // ROPE tables: mostly real (-cos, -sin) * 2^17, sometimes raw words (only bits [17:0] are used)
  if (k.c.op == ctr::OP_ROPE) {
    const ctr::Slot& E = k.c.s[ctr::SLOT_E];
    const bool real = chance(80);
    for (uint32_t b = 0; b < k.c.B; b++)
      for (uint32_t n = 0; n < k.c.N; n++)
        for (int i = 0; i < 32; i++) {
          const double th = std::uniform_real_distribution<double>(0, 6.283185307179586)(rng);
          const uint64_t r = E.addr + (uint64_t)b * E.stride + (uint64_t)n * E.pitch;
          a.at(r + 4 * i) = real ? (uint32_t)(int32_t)std::lround(-std::cos(th) * 131072.0) : r32();
          a.at(r + 128 + 4 * i) = real ? (uint32_t)(int32_t)std::lround(-std::sin(th) * 131072.0) : r32();
        }
  }
  // NORM / act rows: some all-zero, some constant rows
  if (k.c.op == ctr::OP_NORM || k.c.op == ctr::OP_GELU || k.c.op == ctr::OP_SILU_MUL || k.c.op == ctr::OP_QUANT_X) {
    const ctr::Slot& A = k.c.s[ctr::SLOT_A];
    for (uint32_t b = 0; b < k.c.B; b++)
      for (uint32_t n = 0; n < k.c.N; n++) {
        const int r = rint_(0, 99);
        if (r >= 8) continue;
        const uint32_t v = r < 4 ? 0u : rf32(e0, false);
        const uint64_t ra = A.addr + (uint64_t)b * A.stride + (uint64_t)n * A.pitch;
        for (uint32_t j = 0; j < k.c.K; j++)  // (bounded: a malformed record's K can pass the image's end)
          if (ra + 4 * j >= a.base && ((ra + 4 * j - a.base) >> 2) < a.u.size()) a.at(ra + 4 * j) = v;
      }
  }
  Img o = a;
#if RU_HPR
  // FSTREAM_FUSE: the unit runs twice, FLD_HPR = 0 and = HPR_A_HP1 (taken on QUANT_* / COPY with K >= 64, ignored
  // otherwise); hp1 sees a copy of the image that holds only slot A's extent (everything else a NaN magic), so an
  // hp1 read outside slot A changes the output
  Img o2 = a, h1 = a;
  {
    const ctr::Slot& A = k.c.s[ctr::SLOT_A];
    std::vector<char> in(h1.u.size(), 0);
    for (uint32_t b = 0; b < k.c.B; b++)
      for (uint32_t n = 0; n < k.c.N; n++) {
        const uint64_t ra = A.addr + (uint64_t)b * A.stride + (uint64_t)n * A.pitch;
        for (uint32_t j = 0; j < k.c.K; j++) {
          const uint64_t i = (ra - h1.base) / 4 + j;  // malformed records may point anywhere
          if (ra >= h1.base && i < in.size()) in[i] = 1;
        }
      }
    for (size_t i = 0; i < h1.u.size(); i++)
      if (!in[i]) h1.u[i] = 0x7FC0DEADu;
  }
#endif
#ifdef RU_DFSIM
  g_unbounded = true;
#endif
  const long l0 = nr::g_leftover;
  const uint32_t r1 = run_ref(k.c, a.ptr());
  const long l1 = nr::g_leftover;
#ifdef RU_DFSIM
  g_unbounded = false;
#endif
#if RU_HPR
  const uint32_t r2 = ru::row_mode(k.c, 0, o.ptr(), h1.ptr(), o.ptr(), o.ptr());
  {
    qz::RP pp;
    const bool rop = k.c.op == ctr::OP_QUANT_X || k.c.op == ctr::OP_QUANT_W || k.c.op == ctr::OP_QUANT_WT ||
                     k.c.op == ctr::OP_COPY;
    if (rop && qz::row_plan(k.c, pp) == ctr::ME_OK && rh::hx_plan(k.c.op, k.c.K, rh::HPR_A_HP1, pp).on) g_hpr++;
  }
  const uint32_t r3 = ru::row_mode(k.c, rh::HPR_A_HP1, o2.ptr(), h1.ptr(), o2.ptr(), o2.ptr());
#else
  const uint32_t r2 = ru::row_mode(k.c, o.ptr(), o.ptr(), o.ptr());
#endif
  const long l2 = nr::g_leftover;
  g_cases++;
  g_words += a.u.size() / 4;
  size_t bad = 0, first = 0;
  for (size_t i = 0; i < a.u.size(); i++)
    if (a.u[i] != o.u[i]) {
      if (!bad) first = i;
      bad++;
    }
#if RU_HPR
  size_t bad3 = 0, first3 = 0;
  for (size_t i = 0; i < a.u.size(); i++)
    if (a.u[i] != o2.u[i]) {
      if (!bad3) first3 = i;
      bad3++;
    }
  if (r1 != r3 || bad3) {
    g_fail++;
    if (g_fail <= 20)
      printf("FAIL (HPR on) %s: op 0x%02x flags 0x%x K %u N %u B %u p1 %u p5 %u: codes ref %u ru %u, %zu words differ"
             " (first at 0x%llx: ref %08x ru %08x)\n",
             k.name.c_str(), k.c.op, k.c.flags, k.c.K, k.c.N, k.c.B, k.c.p[ctr::P_SEG], k.c.p[ctr::P_NP], r1, r3,
             bad3, (unsigned long long)(a.base + 4 * first3), bad3 ? a.u[first3] : 0u, bad3 ? o2.u[first3] : 0u);
  }
#endif
  if (r1 != r2 || bad || l1 != l0 || l2 != l1) {
    g_fail++;
    if (g_fail <= 20) {
      printf("FAIL %s: op 0x%02x flags 0x%x K %u N %u B %u p1 %u p5 %u: codes ref %u ru %u, %zu words differ",
             k.name.c_str(), k.c.op, k.c.flags, k.c.K, k.c.N, k.c.B, k.c.p[ctr::P_SEG], k.c.p[ctr::P_NP], r1, r2,
             bad);
      if (bad) printf(" (first at 0x%llx: ref %08x ru %08x)", (unsigned long long)(a.base + 4 * first), a.u[first],
                      o.u[first]);
      printf(", leftover ref %ld ru %ld\n", l1 - l0, l2 - l1);
      const ctr::Slot &C = k.c.s[ctr::SLOT_C], &F = k.c.s[ctr::SLOT_F];
      const uint64_t fa = a.base + 4 * first;
      if (bad && F.addr && C.pitch && fa >= C.addr && fa < C.addr + (uint64_t)C.pitch * k.c.N) {
        const uint64_t n = (fa - C.addr) / C.pitch;
        printf("  row %llu: stored scale ref %08x ru %08x\n", (unsigned long long)n, a.at(F.addr + 4 * n),
               o.at(F.addr + 4 * n));
      }
    }
  }
}

// ---------------------------------------------------------------- record builders (all valid: validate() == ME_OK)
static void fill_common(ctr::Cmd& c, uint32_t op, uint32_t flags, uint32_t K, uint32_t N, uint32_t B) {
  memset(&c, 0, sizeof c);
  c.op = op;
  c.flags = flags;
  c.K = K;
  c.N = N;
  c.B = B;
}
static int rN() {
  const int r = rint_(0, 9);
  return r < 3 ? rint_(1, 8) : r < 8 ? rint_(1, 70) : rint_(60, 140);
}
static int rNP(int N, bool q) {
  if (!q || chance(50)) return 0;
  return N + rint_(0, 40);
}

// rows ops: QUANT_X, COPY, NORM, GELU, SILU_MUL. Row K values (FP32 input); output int16 (q) or FP32.
static Case mk_rows(uint64_t base, uint32_t op, uint32_t flags, uint32_t K, int N, int B, uint32_t seg = 0) {
  Case k;
  ctr::Cmd& c = k.c;
  fill_common(c, op, flags, K, N, B);
  const bool q = flags & ctr::F_QOUT || op == ctr::OP_QUANT_X;
  const int NP0 = rNP(N, q);
  const uint32_t NP = NP0 ? NP0 : N;
  c.p[ctr::P_NP] = NP0;
  c.p[ctr::P_SEG] = seg;
  if (q) c.p[ctr::P_SHIFT] = (uint32_t)rint_(-8, 8);
  Alloc al(base);
  const uint32_t pa = padb(4 * K, chance(50) ? 0 : rint_(1, 70));
  const uint32_t sa = pa * N + 16 * rint_(0, 3);
  c.s[ctr::SLOT_A] = slot(al.get((uint64_t)sa * B), pa, sa);
  if (op == ctr::OP_SILU_MUL && !(flags & ctr::F_NOMUL)) {
    if (chance(50)) {  // fused gate | up rows (the -12392 layout): B = A + 4K, same pitch
      const uint32_t pf = padb(8 * K, chance(50) ? 0 : rint_(1, 8));
      const uint32_t sf = pf * N + 16 * rint_(0, 3);
      const uint64_t a0 = al.get((uint64_t)sf * B);
      c.s[ctr::SLOT_A] = slot(a0, pf, sf);
      c.s[ctr::SLOT_B] = slot(a0 + 4 * K, pf, sf);
    } else {
      const uint32_t pb = padb(4 * K, rint_(0, 5));
      const uint32_t sb = pb * N + 16 * rint_(0, 3);
      c.s[ctr::SLOT_B] = slot(al.get((uint64_t)sb * B), pb, sb);
    }
  }
  const uint32_t nseg = seg ? K / 64 : 1;
  const uint32_t eb = q ? 2 : 4, segrow = seg ? 64 * eb : K * eb;
  if (seg && nseg > 1 && chance(50)) {  // head-major segments: segment j at C + j segc, rows inside
    const uint32_t pc = padb(segrow, rint_(0, 2));
    const uint32_t segc = pc * NP + 16 * rint_(0, 3);
    c.p[ctr::P_SEGC] = segc;
    const uint32_t sc = segc * nseg + 16 * rint_(0, 3);
    c.s[ctr::SLOT_C] = slot(al.get((uint64_t)sc * B), pc, sc);
  } else {
    if (seg && nseg > 1) c.p[ctr::P_SEGC] = segrow;  // in-row segments
    const uint32_t pc = padb(K * eb, rint_(0, 3));
    const uint32_t sc = pc * NP + 16 * rint_(0, 3);
    c.s[ctr::SLOT_C] = slot(al.get((uint64_t)sc * B), pc, sc);
  }
  if (q) {
    const uint32_t vec = 4 * ctr::pad4(NP);
    const uint32_t segf = nseg > 1 ? vec + 16 * rint_(0, 2) : 0;
    c.p[ctr::P_SEGF] = segf;
    const uint32_t sf = (nseg > 1 ? segf * nseg : vec) + 16 * rint_(0, 3);
    c.s[ctr::SLOT_F] = slot(al.get((uint64_t)sf * B), 0, sf);
  }
  if (op == ctr::OP_NORM) {
    c.p[ctr::P_EPS] = ctr::f2u(chance(50) ? 1e-6f : 1e-5f);
    c.s[ctr::SLOT_E] = slot(al.get(8ull * K), 0, 0);
  }
  k.end = al.base + al.off;
  return k;
}

// QUANT_W (KW tiling, p1 = 64, NP % 32 == 0) and QUANT_WT (VW tiling)
static Case mk_w(uint64_t base, uint32_t op, uint32_t K, int N, int B) {
  Case k;
  ctr::Cmd& c = k.c;
  fill_common(c, op, 0, K, N, B);
  Alloc al(base);
  const uint32_t pa = padb(4 * K, rint_(0, 4));
  const uint32_t sa = pa * N + 16 * rint_(0, 3);
  c.s[ctr::SLOT_A] = slot(al.get((uint64_t)sa * B), pa, sa);
  uint32_t NP, nseg, port, nsc;
  if (op == ctr::OP_QUANT_W) {
    c.p[ctr::P_SEG] = 64;
    nseg = K / 64;
    NP = (N + 31) / 32 * 32 + 32 * rint_(0, 1);
    port = (NP / 32) * 64 * 16;
    nsc = NP;
  } else {
    const bool sg = K % 64 == 0 && chance(50);
    c.p[ctr::P_SEG] = sg ? 64 : 0;
    nseg = sg ? K / 64 : 1;
    NP = (N + 7) / 8 * 8 + 8 * rint_(0, 2);
    const uint32_t SEG = sg ? 64 : K;
    port = (SEG / 32) * NP * 16;
    nsc = SEG;
  }
  c.p[ctr::P_NP] = NP == (uint32_t)N && chance(30) ? 0 : NP;
  const uint32_t pc = port + 16 * rint_(0, 2);
  const uint32_t segc = nseg > 1 ? 4 * pc + 16 * rint_(0, 2) : 0;
  c.p[ctr::P_SEGC] = segc;
  const uint32_t sc = (nseg > 1 ? segc * nseg : 4 * pc) + 16 * rint_(0, 2);
  c.s[ctr::SLOT_C] = slot(al.get((uint64_t)sc * B), pc, sc);
  const uint32_t vec = 4 * ctr::pad4(nsc);
  const uint32_t segf = nseg > 1 ? vec + 16 * rint_(0, 2) : 0;
  c.p[ctr::P_SEGF] = segf;
  const uint32_t sf = (nseg > 1 ? segf * nseg : vec) + 16 * rint_(0, 2);
  c.s[ctr::SLOT_F] = slot(al.get((uint64_t)sf * B), 0, sf);
  c.p[ctr::P_SHIFT] = (uint32_t)rint_(-8, 8);
  k.end = al.base + al.off;
  return k;
}

// ROPE: K = 64 H; F32 rows (segments in-row or head-major), F_QOUT (KXS layout), F_KW (KW tiling)
static Case mk_rope(uint64_t base, uint32_t flags, uint32_t H, int N, int B) {
  Case k;
  ctr::Cmd& c = k.c;
  const uint32_t K = 64 * H;
  fill_common(c, ctr::OP_ROPE, flags, K, N, B);
  c.p[ctr::P_SEG] = 64;
  const bool kw = flags & ctr::F_KW, q = flags & ctr::F_QOUT;
  uint32_t NP = N;
  if (kw) NP = (N + 31) / 32 * 32 + 32 * rint_(0, 1);
  else if (q && chance(50)) NP = N + rint_(0, 12);
  c.p[ctr::P_NP] = NP == (uint32_t)N && chance(50) ? 0 : NP;
  if (q || kw) c.p[ctr::P_SHIFT] = (uint32_t)rint_(-8, 8);
  Alloc al(base);
  const uint32_t pa = padb(4 * K, rint_(0, 6));
  const uint32_t sa = pa * N + 16 * rint_(0, 3);
  c.s[ctr::SLOT_A] = slot(al.get((uint64_t)sa * B), pa, sa);
  const uint32_t pe = 256 + 16 * rint_(0, 2);
  const uint32_t se = pe * N + 16 * rint_(0, 2);
  c.s[ctr::SLOT_E] = slot(al.get((uint64_t)se * B), pe, se);
  if (kw) {
    const uint32_t port = (NP / 32) * 64 * 16;
    const uint32_t pc = port + 16 * rint_(0, 2);
    const uint32_t segc = H > 1 ? 4 * pc + 16 * rint_(0, 2) : 0;
    c.p[ctr::P_SEGC] = segc;
    const uint32_t sc = (H > 1 ? segc * H : 4 * pc) + 16 * rint_(0, 2);
    c.s[ctr::SLOT_C] = slot(al.get((uint64_t)sc * B), pc, sc);
  } else {
    const uint32_t eb = q ? 2 : 4, segrow = 64 * eb;
    if (H > 1 && chance(50)) {  // head-major
      const uint32_t pc = padb(segrow, rint_(0, 2));
      const uint32_t segc = pc * NP + 16 * rint_(0, 3);
      c.p[ctr::P_SEGC] = segc;
      const uint32_t sc = segc * H + 16 * rint_(0, 3);
      c.s[ctr::SLOT_C] = slot(al.get((uint64_t)sc * B), pc, sc);
    } else {
      if (H > 1) c.p[ctr::P_SEGC] = segrow;
      const uint32_t pc = padb(K * eb, rint_(0, 3));
      const uint32_t sc = pc * NP + 16 * rint_(0, 3);
      c.s[ctr::SLOT_C] = slot(al.get((uint64_t)sc * B), pc, sc);
    }
  }
  if (q || kw) {
    const uint32_t vec = 4 * ctr::pad4(NP);
    const uint32_t segf = H > 1 ? vec + 16 * rint_(0, 2) : 0;
    c.p[ctr::P_SEGF] = segf;
    const uint32_t sf = (H > 1 ? segf * H : vec) + 16 * rint_(0, 2);
    c.s[ctr::SLOT_F] = slot(al.get((uint64_t)sf * B), 0, sf);
  }
  k.end = al.base + al.off;
  return k;
}

static bool valid(Case& k, const char* name) {
  k.name = name;
  const uint32_t v = ctr::validate(k.c);
  if (v != ctr::ME_OK) {
    printf("builder bug: %s op 0x%02x K %u N %u: validate %u\n", name, k.c.op, k.c.K, k.c.N, v);
    g_fail++;
    return false;
  }
  return true;
}

static uint32_t rK8(int lo, int hi) { return 8 * (uint32_t)rint_(lo / 8, hi / 8); }

int main(int argc, char** argv) {
  setvbuf(stdout, nullptr, _IONBF, 0);
  g_verbose = getenv("RU_TB_VERBOSE") != nullptr;
  const int per = argc > 1 ? atoi(argv[1]) : 40;
  rng.seed(argc > 2 ? strtoull(argv[2], nullptr, 0) : 12392);
  const uint64_t bases[2] = {0x40000000ull, 0x800000000ull};
  int nb = 0;
  auto B = [&]() { return bases[(nb++) & 1]; };
  auto Bi = []() { return chance(70) ? 1 : rint_(2, 3); };
  auto run = [&](Case k, const char* name) {
    if (!valid(k, name)) return;
    const bool sp = chance(8);
    check(k, sp, rint_(110, 140));
  };
  // ---- random records of every opcode / flag combination
  for (int i = 0; i < per; i++) {
    // QUANT_X: whole rows (short, tails, two-pass) and 64-value segments
    {
      const int r = rint_(0, 9);
      const uint32_t K = r < 2 ? rK8(8, 64) : r < 8 ? rK8(64, 3072) : rK8(3080, 6000);
      run(mk_rows(B(), ctr::OP_QUANT_X, ctr::F_QOUT, K, rN(), Bi()), "QUANT_X");
      const uint32_t Ks = 64 * (uint32_t)rint_(1, 20);
      run(mk_rows(B(), ctr::OP_QUANT_X, ctr::F_QOUT, Ks, rN(), Bi(), 64), "QUANT_X seg");
    }
    run(mk_w(B(), ctr::OP_QUANT_W, 64 * (uint32_t)rint_(1, 12), rN(), Bi()), "QUANT_W");
    run(mk_w(B(), ctr::OP_QUANT_WT, chance(70) ? 64 * (uint32_t)rint_(1, 12) : 32 * (uint32_t)rint_(1, 24), rN(), Bi()),
        "QUANT_WT");
    {
      const uint32_t K = 4 * (uint32_t)rint_(2, chance(80) ? 768 : 3000);
      run(mk_rows(B(), ctr::OP_COPY, 0, K + (K % 8 ? 4 : 0), rN(), Bi()), "COPY");
    }
    // NORM: RMS / LN, int16 or FP32 out
    for (uint32_t fl : {0u, (uint32_t)ctr::F_QOUT, (uint32_t)ctr::F_LN, (uint32_t)(ctr::F_LN | ctr::F_QOUT)})
      run(mk_rows(B(), ctr::OP_NORM, fl, rK8(8, chance(20) ? 64 : 1024), rN(), Bi()), "NORM");
    // GELU, SILU_MUL, SILU (F_NOMUL), int16 or FP32 out
    for (uint32_t fl : {0u, (uint32_t)ctr::F_QOUT}) {
      auto rKa = []() { const int r = rint_(0, 9); return rK8(8, r < 2 ? 64 : r < 4 ? 256 : r < 9 ? 1024 : 3072); };
      run(mk_rows(B(), ctr::OP_GELU, fl, rKa(), rN(), Bi()), "GELU");
      run(mk_rows(B(), ctr::OP_SILU_MUL, fl, rKa(), rN(), Bi()), "SILU_MUL");
      run(mk_rows(B(), ctr::OP_SILU_MUL, fl | ctr::F_NOMUL, rKa(), rN(), Bi()), "SILU");
    }
    // ROPE: FP32 rows, F_QOUT, F_KW
    for (uint32_t fl : {0u, (uint32_t)ctr::F_QOUT, (uint32_t)ctr::F_KW})
      run(mk_rope(B(), fl, (uint32_t)rint_(1, chance(80) ? 6 : 20), rN(), Bi()), "ROPE");
  }
  printf("random: %llu cases, %llu failures\n", (unsigned long long)g_cases, (unsigned long long)g_fail);
#if RU_HPR
  printf("HPR active (FSTREAM_FUSE) in %llu cases so far\n", (unsigned long long)g_hpr);
#endif
  // ---- the -12392 list's row-op shapes (contract_plan.py), N cut to <= 64 (full size: one each, below)
  struct S {
    uint32_t op, flags, K, N, p1, np, segc, segf, shift, pa, pc, fused;
  };
  const S plan[] = {
      {ctr::OP_COPY, 0, 960, 12, 0, 0, 0, 0, 0, 3840, 3840, 0},
      {ctr::OP_COPY, 0, 3072, 4, 0, 0, 0, 0, 0, 12288, 49152, 0},
      {ctr::OP_GELU, ctr::F_QOUT, 3072, 512, 0, 0, 0, 0, 0, 12288, 6144, 0},
      {ctr::OP_NORM, ctr::F_LN, 768, 512, 0, 0, 0, 0, 0, 3072, 3072, 0},
      {ctr::OP_NORM, ctr::F_LN | ctr::F_QOUT, 768, 512, 0, 0, 0, 0, 0, 3072, 1536, 0},
      {ctr::OP_NORM, ctr::F_QOUT, 720, 50, 0, 0, 0, 0, 0, 2944, 1440, 0},
      {ctr::OP_NORM, ctr::F_QOUT, 960, 45, 0, 0, 0, 0, 0, 3840, 1920, 0},
      {ctr::OP_QUANT_W, 0, 320, 45, 64, 64, 2048, 256, 0, 1280, 10240, 0},
      {ctr::OP_QUANT_W, 0, 768, 512, 64, 512, 16384, 2048, 0, 9216, 196608, 0},
      {ctr::OP_QUANT_WT, 0, 320, 50, 64, 64, 2048, 256, 0, 6400, 10240, 0},
      {ctr::OP_QUANT_WT, 0, 768, 256, 64, 256, 16384, 512, 0, 9216, 196608, 0},
      {ctr::OP_QUANT_X, ctr::F_QOUT, 32, 50, 0, 0, 0, 0, 0, 128, 64, 0},
      {ctr::OP_QUANT_X, ctr::F_QOUT, 320, 45, 0, 0, 0, 0, 0, 6400, 640, 0},
      {ctr::OP_QUANT_X, ctr::F_QOUT, 768, 512, 64, 0, 65536, 2048, (uint32_t)-3, 9216, 128, 0},
      {ctr::OP_QUANT_X, ctr::F_QOUT, 960, 50, 0, 0, 0, 0, 0, 3840, 1920, 0},
      {ctr::OP_QUANT_X, ctr::F_QOUT, 12288, 32, 0, 0, 0, 0, 0, 49152, 24576, 0},
      {ctr::OP_ROPE, 0, 320, 45, 64, 0, 256, 0, 0, 6400, 6400, 0},
      {ctr::OP_ROPE, ctr::F_QOUT, 960, 45, 64, 48, 6144, 192, (uint32_t)-3, 6400, 128, 0},
      {ctr::OP_ROPE, ctr::F_QOUT, 960, 50, 64, 52, 6656, 208, (uint32_t)-3, 6400, 128, 0},
      {ctr::OP_ROPE, ctr::F_KW, 320, 50, 64, 64, 4096, 512, 0, 6400, 20480, 0},
      {ctr::OP_SILU_MUL, ctr::F_QOUT, 2048, 50, 0, 0, 0, 0, 0, 16384, 4096, 1},
      {ctr::OP_SILU_MUL, ctr::F_QOUT, 2560, 45, 0, 0, 0, 0, 0, 20480, 5120, 1},
      {ctr::OP_SILU_MUL, ctr::F_QOUT | ctr::F_NOMUL, 720, 50, 0, 0, 0, 0, 0, 2944, 1440, 0},
  };
  const uint64_t f0 = g_fail;
  int nplan = 0;
  for (int full = 0; full < 2; full++)
    for (const S& s : plan) {
      if (full && s.N <= 64) continue;
      Case k;
      ctr::Cmd& c = k.c;
      // N cut to <= 64 unless full; NP keeps its pad (rounded for the tilings); pitches and segment steps as in
      // the list (still valid: they only grow with NP)
      const uint32_t N = full ? s.N : (s.N > 64 ? 64 : s.N);
      const bool kwl = s.op == ctr::OP_QUANT_W || s.op == ctr::OP_QUANT_WT || (s.flags & ctr::F_KW);
      uint32_t NP = s.np ? N + (s.np - s.N) : 0;
      if (NP && (s.op == ctr::OP_QUANT_W || (s.flags & ctr::F_KW))) NP = (NP + 31) / 32 * 32;
      if (NP && s.op == ctr::OP_QUANT_WT) NP = (NP + 7) / 8 * 8;
      const uint32_t segc = s.segc, segf = s.segf;
      fill_common(c, s.op, s.flags, s.K, N, 1);
      c.p[ctr::P_SEG] = s.p1;
      c.p[ctr::P_NP] = NP;
      c.p[ctr::P_SEGC] = segc;
      c.p[ctr::P_SEGF] = segf;
      c.p[ctr::P_SHIFT] = s.shift;
      const uint32_t NPe = NP ? NP : N, nseg = s.p1 ? s.K / 64 : 1;
      Alloc al(B());
      if (s.fused) {
        const uint64_t a0 = al.get((uint64_t)s.pa * N);
        c.s[ctr::SLOT_A] = slot(a0, s.pa, 0);
        c.s[ctr::SLOT_B] = slot(a0 + 4 * s.K, s.pa, 0);
      } else {
        c.s[ctr::SLOT_A] = slot(al.get((uint64_t)s.pa * N), s.pa, 0);
      }
      uint64_t cbytes = (uint64_t)segc * nseg;
      if (4ull * s.pc > cbytes) cbytes = 4ull * s.pc;
      if ((uint64_t)s.pc * NPe > cbytes) cbytes = (uint64_t)s.pc * NPe;
      c.s[ctr::SLOT_C] = slot(al.get(cbytes + 4096), s.pc, 0);
      const bool sc = (s.flags & ctr::F_QOUT) || kwl;
      if (sc) {
        const uint32_t nsc = s.op == ctr::OP_QUANT_WT ? (s.p1 ? 64 : s.K) : NPe;
        c.s[ctr::SLOT_F] = slot(al.get((nseg > 1 ? (uint64_t)segf * nseg : 0) + 4 * ctr::pad4(nsc) + 64), 0, 0);
      }
      if (s.op == ctr::OP_NORM) {
        c.p[ctr::P_EPS] = ctr::f2u(1e-6f);
        c.s[ctr::SLOT_E] = slot(al.get(8ull * s.K), 0, 0);
      }
      if (s.op == ctr::OP_ROPE) c.s[ctr::SLOT_E] = slot(al.get(256ull * N + 256), 256, 0);
      k.end = al.base + al.off;
      char nm[64];
      snprintf(nm, sizeof nm, "plan%s %s K %u", full ? " (full)" : "", s.op == ctr::OP_ROPE ? "ROPE" : "", s.K);
      if (!valid(k, nm)) continue;
      for (int rep = 0; rep < (full ? 1 : 3); rep++) check(k, false, rint_(118, 132));
      nplan++;
    }
  printf("plan shapes: %d records, %llu failures\n", nplan, (unsigned long long)(g_fail - f0));
  // ---- malformed records: the same code from both, nothing touched (validate_hw rejects all of these first)
  const uint64_t f1 = g_fail;
  int nbad = 0;
  for (int i = 0; i < 4 * per; i++) {
    Case k;
    const int which = rint_(0, 4);  // 4: another unit's opcode only (QUANT_X takes no guard of its own)
    if (which == 0) k = mk_rows(B(), ctr::OP_NORM, ctr::F_QOUT, rK8(8, 1024), rN(), 1);
    else if (which == 1) k = mk_rows(B(), ctr::OP_GELU, ctr::F_QOUT, rK8(8, 1024), rN(), 1);
    else if (which == 2) k = mk_rows(B(), ctr::OP_SILU_MUL, 0, rK8(8, 1024), rN(), 1);
    else if (which == 3) k = mk_rope(B(), ctr::F_QOUT, (uint32_t)rint_(1, 4), rN(), 1);
    else k = mk_rows(B(), ctr::OP_QUANT_X, ctr::F_QOUT, rK8(8, 1024), rN(), 1);
    ctr::Cmd& c = k.c;
    switch (which == 4 ? 5 : rint_(0, 7)) {
      case 0: c.K = which == 0 ? 1032 : 3080; break;          // K past the mode's limit
      case 1: c.p[ctr::P_SEG] = 64; break;                     // NORM / ROPE: segment rule
      case 2: c.p[ctr::P_NP] = c.N - 1 + (c.N == 1); break;    // NP < N (or = N)
      case 3: c.p[ctr::P_SHIFT] = 9; break;                    // |p4| > 8
      case 4: c.flags |= ctr::F_KW | ctr::F_QOUT; break;       // ROPE: both outputs
      case 5: c.op = ctr::OP_SOFTMAX; break;                   // another unit's opcode
      case 6: c.flags |= ctr::F_NOMUL; c.op = ctr::OP_GELU; break;
      default: c.N = 0; break;
    }
    if (c.N == 0 || c.K > 16384) continue;  // the reference loops cannot be sized by these (validate_hw only)
    // only records the replaced mode refuses (one it accepts may name slots this builder did not allocate)
    uint32_t g = ctr::ME_OK;
    if (c.op == ctr::OP_NORM) g = nr::norm_check(c);
    else if (c.op == ctr::OP_GELU || c.op == ctr::OP_SILU_MUL) g = gs::act_check(c);
    else if (c.op == ctr::OP_ROPE) g = rope::rope_check(c);
    else {
      qz::RP p;
      g = qz::row_plan(c, p);
    }
    if (g == ctr::ME_OK) continue;
    k.name = "malformed";
    // the reference for another unit's opcode: qz::row_mode's ME_DIMS
    check(k, false, 127);
    nbad++;
  }
  printf("malformed: %d records, %llu failures\n", nbad, (unsigned long long)(g_fail - f1));
#if RU_HPR
  printf("FSTREAM_FUSE: every case also run with FLD_HPR = HPR_A_HP1; HPR active in %llu\n", (unsigned long long)g_hpr);
#endif
  printf("%s: %llu cases, %llu image words compared, %llu failures\n", g_fail ? "FAIL" : "PASS",
         (unsigned long long)g_cases, (unsigned long long)g_words, (unsigned long long)g_fail);
  return g_fail ? 1 : 0;
}
