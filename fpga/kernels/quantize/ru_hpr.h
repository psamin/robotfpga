// The row unit's hp_reads half (phase B, FSTREAM_FUSE=1 only; fpga/kernels/phaseB/hp_reads/INTEGRATION.md 6.1):
// QUANT_X / QUANT_W / QUANT_WT / COPY records whose field 56 (FLD_HPR) is HPR_A_HP1 read slot A over io AND hp1,
// 8 lanes a clock, inside the one shared row unit (row_unit.h, ru::row_mode). Ported from hp_reads' hpr_quant.h
// (verified there against qz::row_mode) onto the current backbone: the same row plan, the same quantizer bits.
//
// What the FUSE build changes in ru_df (row_unit.h), all of it bit-exact with the LEAN unit:
//   reader   ru_rd: HPR off, qz_rd as in LEAN (the front ends see qz's 16-word token stream unchanged); HPR on,
//            hq_rd8<0>: 8-word units over io, unit 2v of each row pass (v-th slot)
//   (new)    hq_rd1: HPR on only, hq_rd8<1>: unit 2v + 1 over hp1 (a missing odd unit re-reads the even one, not new)
//   route, the NORM / ACT / ROPE front ends, merge: unchanged; idle when HPR is on (sel = SEL_HPR)
//   amx      ru_amx: HPR off, qz_amx (its row buffer entries carry a "new" bit, always 1); HPR on, hq_amx over both
//            groups in lockstep
//   ss, sr, wr: qz's (QZ_SC_ENGINES = 4: a 64-value segment takes 8 clocks at 8 lanes)
//   qt       hq_qt: 8 lanes (0..3: quant_elem_st, the DSP lanes of LEAN; 4..7: the same arithmetic in fabric,
//            quant_elem_st_fab); HPR off it is qz_qt (4 lanes on d0, entries = qz's words)
//   wb       hq_mg + hq_wb: mg puts the two groups' words back in row order (rows modes) or fills the 8 rows of a
//            block into 8 row FIFOs (block modes, HPR on or off); wb is qz_wb with the block fill replaced by the
//            row FIFOs
// HPR is taken only when it is simple: one of the four opcodes, K >= 64 (rows of >= 16 words; below that qz's
// single-word path runs on io). Every other record runs as in LEAN, through the same processes.
// Host deadlock model: the processes run under RU_RUN like the rest of ru_df (tb_row_unit.cpp names the depths).
#pragma once
#include "quant_mode.h"

#ifdef QZ_IMPL_FDIV
#error "ru_hpr.h implements the integer quantizer datapath only"
#endif
static_assert(QZ_SC_ENGINES == 4, "the hp_reads row unit needs QZ_SC_ENGINES = 4 (row_unit.h sets it for RU_HPR)");

// stream depths (named for the deadlock model; hp_reads' values, measured there)
#ifndef HQ_D_XS
#define HQ_D_XS 16    // rd8 -> amx tokens, each group
#endif
#ifndef HQ_D_D0
#define HQ_D_D0 1024  // row buffer of lanes 0..3 (HPR off: qz's d, one row of up to 768 words)
#endif
#ifndef HQ_D_D1
#define HQ_D_D1 512   // row buffer of lanes 4..7: half a row (HPR on)
#endif
#ifndef HQ_D_OW
#define HQ_D_OW 64    // qt -> mg, each group
#endif
#ifndef HQ_D_OM
#define HQ_D_OM 16    // mg -> wb (rows modes)
#endif
#ifndef HQ_D_RQ
#define HQ_D_RQ 16    // mg -> wb, one FIFO per block row: two blocks
#endif
static_assert(HQ_D_D0 >= qz::ROWBUF_W + 8, "row buffer 0 must hold one row read once, with its unit padding");
static_assert(HQ_D_D1 >= (qz::ROWBUF_W / 8 + 1) / 2 * 8, "row buffer 1 must hold half a row");

namespace rh {

using qz::abits_t;
using qz::fbits_t;
using qz::KC;
using qz::KCS;
using qz::KT;
using qz::KW;
using qz::KX;
using qz::KXS;
using qz::q_t;
using qz::RowScale;
using qz::RP;
using qz::wa_t;
using qz::word_t;

constexpr uint32_t HPR_A_HP1 = 2;  // FLD_HPR value: slot A also over hp1 (hpr_contract.h HPR_A_HP1)

// The hp_reads invariants of a command (beside qz::RP; computed once per command in ru_plan).
struct HX {
  bool on;            // HPR active: odd units over hp1, 8 lanes
  ap_uint<10> num1;   // rows modes (KX / KC): 8-word units per row pass - 1
  ap_uint<10> nslm1;  // rows modes: slots per row pass - 1
  ap_uint<13> uoL;    // rows modes: first word of the last unit (W - 8 if shifted back, else 8 num1)
  ap_uint<4> skL;     // rows modes: leading words of the last unit that are not new
  ap_uint<13> sem1;   // qt: row buffer entries per segment / row - 1 (HPR off: qz's SWm1)
  ap_uint<13> cwm1;   // qt copy (KC / KCS): entries per row - 1 (HPR off: W - 1)
  ap_uint<3> lopu;    // mg rows: log2 of output words per input unit (int16: 2 -> 4 words, COPY: 3 -> 8)
};
// hpr: the record's field 56; op: the record's opcode (NORM / ACT / ROPE never take HPR); p: row_plan's
static inline HX hx_plan(uint32_t op, uint32_t K, uint32_t hpr, const RP& p) {
#pragma HLS INLINE
  HX h;
  const bool rop = op == ctr::OP_QUANT_X || op == ctr::OP_QUANT_W || op == ctr::OP_QUANT_WT || op == ctr::OP_COPY;
  h.on = rop && hpr == HPR_A_HP1 && K >= 64 && !p.rsmall;
  const uint32_t W = p.W, nu = (W + 7) >> 3, rem = W & 7;
  h.num1 = nu - 1;
  const uint32_t nsl = h.on ? (nu + 1) >> 1 : nu;
  h.nslm1 = nsl - 1;
  h.uoL = rem ? W - 8 : 8 * (nu - 1);
  h.skL = rem ? 8 - rem : 0;
  const bool rowsk = p.kind == KX || p.kind == KC;
  h.sem1 = !h.on ? (uint32_t)p.SWm1 : rowsk ? (8 * nsl - 1) : 7u;
  h.cwm1 = h.on ? (8 * nsl - 1) : (W - 1);
  h.lopu = p.kind == KC ? 3 : 2;
  return h;
}

// ---------------------------------------------------------------- tokens
struct XT {             // rd8 -> amx (HPR on)
  word_t w;
  ap_uint<1> nw;        // a new word (else: a shifted-back word already read, or a filler slot)
  ap_uint<1> fwd;       // a data pass: the token goes to the row buffer (with nw)
  ap_uint<1> amx;       // an absmax pass (counts when nw)
  ap_uint<1> last;      // last token of a segment's absmax pass / of a QUANT_WT chunk's pass 1
  ap_uint<1> lam;       // with last: the command's last absmax
  ap_uint<1> end;       // last token of the command
  ap_uint<4> col;       // QUANT_WT pass 1: word position inside the 64-column chunk (0..15)
};
typedef ap_uint<129> DE;  // row buffer entry: [127:0] word, [128] new
static inline DE de(const word_t& w, bool v) {
#pragma HLS INLINE
  return (DE(v ? 1 : 0) << 128) | DE(w);
}

// ---------------------------------------------------------------- rd8: one port's 8-word units (HPR on)
// G = 0: io (xmem), G = 1: hp1. One iteration = one slot = one 8-word unit = one 8-beat burst (II = 8: requests stay
// in flight across rows). Loop order (b, j, n, pass, u) as qz_rd: j the KXS / KW segment or the QUANT_WT step, pass
// the QUANT_X re-read, u the slot in a row pass. (hpr_quant.h hq_rd's rd8 loop.)
template <int G>
static void hq_rd8(const word_t* mem, const RP& p, const HX& h, hls::stream<XT>& xs) {
#pragma HLS INLINE
  const bool kt = p.kind == KT, kx = p.kind == KX;
  const bool segmaj = p.kind == KXS || p.kind == KW;
  const ap_uint<9> nl = p.nsegm1;
  ap_uint<17> b = 0, n = 0;
  ap_uint<9> j = 0, c1 = 0, c2 = 0;
  ap_uint<10> u = 0;
  bool pass = false;
  wa_t ib = p.a, rb = p.a;
rd8:
  for (;;) {
#pragma HLS PIPELINE II = 8
#pragma HLS LOOP_TRIPCOUNT min = 1 max = 131072 avg = 3000
    const bool p1 = kt && c1 != p.nseg && ap_uint<9>(c1 - c2) != 2;
    const ap_uint<9> cc = p1 ? c1 : c2;
    const bool khalf = kt && p.half && cc == nl;  // QUANT_WT's 32-column last chunk: one unit
    ap_uint<13> uo;
    ap_uint<4> skip = 0;
    bool fill = false;
    bool lastslot;
    if (segmaj || kt) {
      fill = khalf && G == 1;
      const ap_uint<13> base = segmaj ? ap_uint<13>(ap_uint<13>(j) << 4) : ap_uint<13>(ap_uint<13>(cc) << 4);
      uo = base + ((G == 1 && !fill) ? 8 : 0);
      lastslot = true;
    } else {
      const ap_uint<10> v = (u << 1) | G;
      fill = v > h.num1;
      const bool lu = v >= h.num1;  // the last unit (or a filler slot: re-read the last unit, not new)
      uo = lu ? h.uoL : ap_uint<13>(ap_uint<13>(v) << 3);
      skip = (lu && !fill) ? h.skL : ap_uint<4>(0);
      lastslot = u == h.nslm1;
    }
    const wa_t addr = rb + uo;
    const bool lastrow = n == p.Nm1, lastitem = b == p.Bm1;
    const bool rowfin = lastslot && (!p.twopass || pass);
    const bool lastj = segmaj ? j == nl : kt ? (!p1 && c2 == nl) : true;
    const bool fin = rowfin && lastrow && lastj && lastitem;
    const bool amx = kx ? (!p.twopass || !pass) : kt ? p1 : segmaj;
    const bool last = lastslot && (kx ? amx : kt ? (p1 && lastrow) : segmaj);
    const bool lam = last && lastitem && (kt ? cc == nl : lastrow && (!segmaj || j == nl));
    const bool fwd = kx ? (!p.twopass || pass) : kt ? !p1 : true;
    const ap_uint<4> col0 = (kt && G == 1) ? 8 : 0;
    for (int k = 0; k < 8; k++) {
#pragma HLS UNROLL
      XT t;
      t.w = mem[addr + k];  // unconditional: one 8-beat burst, pipelined across iterations
      t.nw = !fill && ap_uint<4>(k) >= skip;
      t.fwd = fwd;
      t.amx = amx;
      t.last = k == 7 && last;
      t.lam = k == 7 && lam;
      t.col = col0 + k;
      t.end = k == 7 && fin;
      xs.write(t);
    }
    if (fin) break;
    if (!lastslot) {
      u++;
    } else {
      u = 0;
      if (p.twopass && !pass) {
        pass = true;
      } else {
        pass = false;
        if (!lastrow) {
          n++;
          rb += p.ap;
        } else {
          n = 0;
          if (!lastj) {
            if (segmaj) j++;
            else if (p1) c1++;
            else c2++;
          } else {
            j = 0;
            c1 = 0;
            c2 = 0;
            b++;
            ib += p.as;
          }
          rb = ib;
        }
      }
    }
  }
}
// the io reader: qz's (HPR off) or group 0's 8-word units (HPR on). One process (HLS: one io reader per region).
static void ru_rd(const word_t* mem, const RP p, const HX h, hls::stream<qz::XT>& xs, hls::stream<XT>& xh0) {
  if (h.on) {
    QZ_WAIT();  // timing: the first read request comes from this process's own state
    hq_rd8<0>(mem, p, h, xh0);
  } else {
    qz::qz_rd(mem, p, xs);
  }
}
// the hp1 reader (HPR on only)
static void hq_rd1(const word_t* mem, const RP p, const HX h, hls::stream<XT>& xh1) {
  if (!h.on) return;
  QZ_WAIT();
  hq_rd8<1>(mem, p, h, xh1);
}

// ---------------------------------------------------------------- amx
// HPR on: the absmax over both groups (an integer max, order-free) and both row buffers. QUANT_WT's column absmax in
// two 8-word tables (columns 0..31 from group 0's words 0..7, 32..63 from group 1's 8..15). (hpr_quant.h hq_amx.)
static void hq_amx(const RP& p, hls::stream<XT>& xs0, hls::stream<XT>& xs1, hls::stream<qz::AM>& am,
                   hls::stream<DE>& d0, hls::stream<DE>& d1) {
#pragma HLS INLINE
  const bool kt = p.kind == KT;
  abits_t cl[4][8], chi[4][8];
#pragma HLS ARRAY_PARTITION variable = cl dim = 1 complete
#pragma HLS ARRAY_PARTITION variable = chi dim = 1 complete
#pragma HLS BIND_STORAGE variable = cl type = ram_2p impl = lutram
#pragma HLS BIND_STORAGE variable = chi type = ram_2p impl = lutram
#pragma HLS DEPENDENCE variable = cl inter false  // a column word recurs after >= 8 tokens (one slot)
#pragma HLS DEPENDENCE variable = chi inter false
  if (kt) {
  hclr:
    for (int w = 0; w < 8; w++) {
#pragma HLS PIPELINE II = 1
      for (int l = 0; l < 4; l++) {
#pragma HLS UNROLL
        cl[l][w] = 0;
        chi[l][w] = 0;
      }
    }
  }
  abits_t m = 0;
  ap_uint<9> cc = 0;
houter:
  for (;;) {
#pragma HLS LOOP_TRIPCOUNT min = 1 max = 512 avg = 4
    bool pass_end = false, end = false, lam = false;
  hwords:
    for (;;) {
#pragma HLS PIPELINE II = 1
#pragma HLS LOOP_TRIPCOUNT min = 2 max = 1048576 avg = 20000
      const XT t = xs0.read();
      const XT t1 = xs1.read();
      if (t.fwd) {
        d0.write(de(t.w, t.nw));
        d1.write(de(t1.w, t1.nw));
      }
      if (t.amx) {
        if (kt) {
          const ap_uint<3> a = t.col(2, 0);  // the same entry for both tables (col0 = k, col1 = 8 + k)
          const bool wlo = t.nw && !t.col[3];
          const bool whi = t1.nw;
          for (int l = 0; l < 4; l++) {
#pragma HLS UNROLL
            const abits_t x0 = qz::abs_bits(qz::word_f32(t.w, l));
            const abits_t x1 = qz::abs_bits(qz::word_f32(t1.w, l));
            const abits_t ol = cl[l][a], oh = chi[l][a];
            if (wlo) cl[l][a] = qz::amax2(ol, x0);
            if (whi) chi[l][a] = qz::amax2(oh, x1);
          }
        } else {
          const abits_t a0 = t.nw ? qz::word_amax(t.w) : abits_t(0);
          const abits_t a1 = t1.nw ? qz::word_amax(t1.w) : abits_t(0);
          const abits_t mm = qz::amax2(m, qz::amax2(a0, a1));
          if (t.last) {
            qz::AM o;
            o.a = mm;
            o.end = t.lam;
            am.write(o);
            m = 0;
          } else {
            m = mm;
          }
        }
      }
      pass_end = kt && t.amx && t.last;
      lam = t.lam;
      end = t.end;
      if (pass_end || end) break;
    }
    if (pass_end) {  // the chunk's column absmax in column order, cleared for the next chunk
      const ap_uint<7> cw = (p.half && cc == p.nsegm1) ? 32 : 64;
    hemit:
      for (ap_uint<7> c = 0; c < cw; c++) {
#pragma HLS PIPELINE II = 1
        qz::AM o;
        const ap_uint<3> e = c(4, 2);
        o.a = c[5] ? chi[c(1, 0)][e] : cl[c(1, 0)][e];
        o.end = lam && c == cw - 1;
        am.write(o);
        if (c[5]) chi[c(1, 0)][e] = 0;
        else cl[c(1, 0)][e] = 0;
      }
      cc = cc == p.nsegm1 ? ap_uint<9>(0) : ap_uint<9>(cc + 1);
    }
    if (end) break;
  }
}
static void ru_amx(const RP p, const HX h, hls::stream<qz::XT>& xz, hls::stream<XT>& xh0, hls::stream<XT>& xh1,
                   hls::stream<qz::AM>& am, hls::stream<DE>& d0, hls::stream<DE>& d1) {
  if (h.on) hq_amx(p, xh0, xh1, am, d0, d1);
  else qz::qz_amx<DE>(p, xz, am, d0);
}

// ---------------------------------------------------------------- the quantizer lanes
// Lanes 4..7: quant_elem_st's stages and arithmetic with every product in fabric (0 DSP), so the same bits as
// quant_elem_recip (eq. checked on the host against it, tb_row_unit through the unit).
// The fabric products are cut into partial products with a register after each step (HLS does not pipeline a fabric
// multiplier by itself): X R = X R[12:0] + (X R[25:13] << 13); (Qc S) mod 2^25 = Qlo S[8:0] + ((Qlo[15:0] S[16:9])
// mod 2^16 << 9) + (Qc[7:0] S[23:17] mod 2^8 << 17), all mod 2^25 (only those bits are used, as in quant_elem_recip).
static inline q_t quant_elem_st_fab(fbits_t xb, const RowScale& rs) {
#pragma HLS INLINE
  const ap_uint<8> E = xb(30, 23);
  const bool neg = xb[31];
  const ap_uint<24> X = (ap_uint<1>(1), ap_uint<23>(xb(22, 0)));
  const ap_uint<13> Rlo = rs.R(12, 0), Rhi = rs.R(25, 13);
  const ap_uint<37> pa = X * Rlo;
#pragma HLS BIND_OP variable = pa op = mul impl = fabric
  const ap_uint<37> pb = X * Rhi;
#pragma HLS BIND_OP variable = pb op = mul impl = fabric
  // register: pa, pb, S, T, E, neg, B
  const ap_uint<37 + 37 + 24 + 25 + 8 + 1 + 9> g1 =
      qz::qz_reg(ap_uint<141>((pa, pb, rs.S, rs.T, E, ap_uint<1>(neg), rs.B)));
  const ap_uint<37> pa1 = g1(140, 104), pb1 = g1(103, 67);
  const ap_uint<24> S1 = g1(66, 43);
  const ap_uint<50> P = ap_uint<50>(pa1) + (ap_uint<50>(pb1) << 13);
  const ap_uint<26> Qc = P >> 24;
  // register: Qc, S, T, E, neg, B
  const ap_uint<26 + 24 + 25 + 8 + 1 + 9> g2 = qz::qz_reg(ap_uint<93>((Qc, S1, ap_uint<43>(g1(42, 0)))));
  const ap_uint<26> Qc2 = g2(92, 67);
  const ap_uint<24> S2 = g2(66, 43);
  const ap_uint<25> Qlo = Qc2(24, 0);
  const ap_uint<9> Sl9 = S2(8, 0);
  const ap_uint<8> Sh8 = S2(16, 9);
  const ap_uint<7> Shi = S2(23, 17);
  const ap_uint<25> m1 = Qlo * Sl9;  // low 25 bits of a 25 x 9 product
#pragma HLS BIND_OP variable = m1 op = mul impl = fabric
  const ap_uint<16> m2 = ap_uint<16>(Qlo(15, 0)) * Sh8;  // low 16 bits
#pragma HLS BIND_OP variable = m2 op = mul impl = fabric
  const ap_uint<8> qlo = Qc2(7, 0);
  const ap_uint<15> p2 = qlo * Shi;
#pragma HLS BIND_OP variable = p2 op = mul impl = fabric
  // register: m1, m2, p2 (low 8), Qc, T, E, neg, B
  const ap_uint<25 + 16 + 8 + 26 + 25 + 8 + 1 + 9> g3 =
      qz::qz_reg(ap_uint<118>((m1, m2, ap_uint<8>(p2(7, 0)), Qc2, ap_uint<43>(g2(42, 0)))));
  const ap_uint<25> m13 = g3(117, 93);
  const ap_uint<16> m23 = g3(92, 77);
  const ap_uint<8> p23 = g3(76, 69);
  const ap_uint<26> Qc3 = g3(68, 43);
  const ap_uint<25> T3 = g3(42, 18);
  const ap_uint<8> E3 = g3(17, 10);
  const bool neg3a = g3[9];
  const ap_uint<9> B3 = g3(8, 0);
  const ap_uint<25> lo0 = m13 + (ap_uint<25>(m23) << 9) + (ap_uint<25>(p23) << 17);
  const ap_uint<94> r0 = qz::qz_reg(ap_uint<94>((lo0, T3, Qc3, E3, ap_uint<1>(neg3a), B3)));
  const ap_uint<25> lo = r0(93, 69);
  const ap_uint<25> T0 = r0(68, 44);
  const ap_uint<26> Qc0 = r0(43, 18);
  const ap_uint<8> E0 = r0(17, 10);
  const bool neg0 = r0[9];
  const ap_uint<9> B0 = r0(8, 0);
  const bool lz = lo == 0;
  const bool ge = !lz && lo <= T0;
  const bool st0 = ge ? lo != T0 : !lz;
  const ap_uint<46> ra = qz::qz_reg(ap_uint<46>((Qc0, ap_uint<1>(ge), ap_uint<1>(st0), E0, ap_uint<1>(neg0), B0)));
  const ap_uint<26> Qc1 = ra(45, 20);
  const bool ge1 = ra[19], st01 = ra[18];
  const ap_uint<8> E1 = ra(17, 10);
  const bool neg1 = ra[9];
  const ap_uint<9> B1 = ra(8, 0);
  const ap_uint<26> Q = Qc1 + ap_uint<26>(ge1);
  const bool big = Q[25];
  const ap_uint<26> Z = big ? Q : ap_uint<26>(Q << 1);
  ap_uint<25> M = Z >> 2;
  const bool rb0 = Z[1], st00 = Z[0] | st01;
  if (rb0 & (st00 | M[0])) M += 1;
  const ap_int<10> sh = ap_int<10>(B1) - ap_int<10>(E1) + (big ? 0 : 1);
  const ap_uint<37> rb_ = qz::qz_reg(ap_uint<37>((M, ap_uint<10>(sh), ap_uint<1>(neg1), ap_uint<1>(E1 == 0))));
  const ap_uint<25> M2 = rb_(36, 12);
  const ap_int<10> sh2 = ap_int<10>(ap_uint<10>(rb_(11, 2)));
  const bool neg2 = rb_[1], ez2 = rb_[0];
  const ap_uint<5> k = ap_uint<5>(sh2 - 9);
  const ap_uint<17> Y0 = M2 >> 8;
  const bool s0 = M2(7, 0) != 0;
  const ap_uint<17> Y1 = k[0] ? ap_uint<17>(Y0 >> 1) : Y0;
  const bool s1 = s0 | (k[0] & Y0[0]);
  const ap_uint<17> Y2 = k[1] ? ap_uint<17>(Y1 >> 2) : Y1;
  const bool s2 = s1 | (k[1] & (Y1(1, 0) != 0));
  const ap_uint<17> Y3a = k[2] ? ap_uint<17>(Y2 >> 4) : Y2;
  const bool s3a = s2 | (k[2] & (Y2(3, 0) != 0));
  const bool sat_lo = sh2 < 9, sat_hi = sh2 > 25;
  const ap_uint<24> rc = qz::qz_reg(ap_uint<24>((Y3a, ap_uint<1>(s3a), ap_uint<2>(k(4, 3)), ap_uint<1>(sat_lo),
                                                 ap_uint<1>(sat_hi), ap_uint<1>(neg2), ap_uint<1>(ez2))));
  const ap_uint<17> Y3 = rc(23, 7);
  const bool s3 = rc[6];
  const ap_uint<2> k43 = rc(5, 4);
  const bool sat_lo3 = rc[3], sat_hi3 = rc[2], neg3 = rc[1], ez3 = rc[0];
  const ap_uint<17> Y4 = k43[0] ? ap_uint<17>(Y3 >> 8) : Y3;
  const bool s4 = s3 | (k43[0] & (Y3(7, 0) != 0));
  const ap_uint<17> Y = k43[1] ? ap_uint<17>(Y4 >> 16) : Y4;
  const bool st = s4 | (k43[1] & (Y4(15, 0) != 0));
  const bool rb = Y[0];
  const ap_uint<16> ip = Y >> 1;
  const ap_uint<17> v = ap_uint<17>(ip) + ap_uint<17>(rb & (st | ip[0]));
  ap_uint<16> mag = v > qz::QMAX ? ap_uint<17>(qz::QMAX) : v;
  if (sat_lo3) mag = qz::QMAX;
  if (sat_hi3) mag = 0;
  const q_t q = neg3 ? q_t(-ap_int<17>(mag)) : q_t(mag);
  return ez3 ? q_t(0) : q;
}

// ---------------------------------------------------------------- qt: 8 lanes (HPR on), qz_qt's 4 (off)
// Rows modes: entry 0 of both tables; QUANT_WT: column 4 w + l of the chunk (w < 8: lo table, else hi). HPR off is
// qz_qt on d0 (every entry new; QUANT_WT lanes 0..3 on chunk words 8..15 use the hi table). (hpr_quant.h hq_qt, with
// qz_qt's round-2 changes: the staged quantizer, KCS as a copy kind, the lookahead flag of QUANT_WT's row count.)
static void hq_qt(const RP p, const HX h, hls::stream<DE>& d0, hls::stream<DE>& d1, hls::stream<qz::ST>& sf,
                  hls::stream<word_t>& ow0, hls::stream<word_t>& ow1, hls::stream<ap_uint<32>>& sq) {
  const bool on = h.on;
  if (!qz::scl_kind(p.kind)) {  // KC, KCS: FP32 words straight through, each group's new words to its stream
    ap_uint<13> w = 0;
    ap_uint<17> n = 0, b = 0;
  copy:
    for (;;) {
#pragma HLS PIPELINE II = 1
#pragma HLS LOOP_TRIPCOUNT min = 2 max = 100000 avg = 20000
      const DE e0 = d0.read();
      DE e1 = 0;
      if (on) e1 = d1.read();
      if (e0[128]) ow0.write(word_t(e0(127, 0)));
      if (on && e1[128]) ow1.write(word_t(e1(127, 0)));
      if (w != h.cwm1) {
        w++;
      } else {
        w = 0;
        if (n != p.Nm1) {
          n++;
        } else {
          n = 0;
          if (b == p.Bm1) break;
          b++;
        }
      }
    }
    return;
  }
  const bool kt = p.kind == KT;
  ap_uint<24> lS[4][8], hS[4][8];
  ap_uint<26> lR[4][8], hR[4][8];
  ap_uint<25> lT[4][8], hT[4][8];
  ap_uint<9> lB[4][8], hB[4][8];
#pragma HLS ARRAY_PARTITION variable = lS dim = 1 complete
#pragma HLS ARRAY_PARTITION variable = lR dim = 1 complete
#pragma HLS ARRAY_PARTITION variable = lT dim = 1 complete
#pragma HLS ARRAY_PARTITION variable = lB dim = 1 complete
#pragma HLS ARRAY_PARTITION variable = hS dim = 1 complete
#pragma HLS ARRAY_PARTITION variable = hR dim = 1 complete
#pragma HLS ARRAY_PARTITION variable = hT dim = 1 complete
#pragma HLS ARRAY_PARTITION variable = hB dim = 1 complete
#pragma HLS BIND_STORAGE variable = lS type = ram_2p impl = lutram
#pragma HLS BIND_STORAGE variable = lR type = ram_2p impl = lutram
#pragma HLS BIND_STORAGE variable = lT type = ram_2p impl = lutram
#pragma HLS BIND_STORAGE variable = lB type = ram_2p impl = lutram
#pragma HLS BIND_STORAGE variable = hS type = ram_2p impl = lutram
#pragma HLS BIND_STORAGE variable = hR type = ram_2p impl = lutram
#pragma HLS BIND_STORAGE variable = hT type = ram_2p impl = lutram
#pragma HLS BIND_STORAGE variable = hB type = ram_2p impl = lutram
  ap_uint<64> lo0 = 0, lo1 = 0;   // the 4 int16 of the even entry of a pair, per group
  bool ph0 = false, ph1 = false;  // per group: an even entry is held in lo
  word_t pend0 = 0, pend1 = 0;    // the last finished word of each group, written on the next clock
  bool pv0 = false, pv1 = false;
  ap_uint<13> wi = 0;
  ap_uint<17> n = 0, b = 0;
  bool lastn = p.Nm1 == 0;  // KT: n == Nm1, kept one clock ahead
  ap_uint<9> cc = 0;
  ap_uint<7> lc = 0;
  bool endseg = false;
  bool load = kt;
  ap_uint<7> cw = (p.half && p.nseg == 1) ? 32 : 64;
  // the segment's last entry index, kept as state (KT: from cw, updated with it; else sem1): no compare chain on cw
  ap_uint<13> wlast = kt ? ap_uint<13>((cw == 64 && !on) ? 15 : 7) : h.sem1;
quant:
  for (;;) {
#pragma HLS PIPELINE II = 1
#pragma HLS LOOP_TRIPCOUNT min = 2 max = 1048576 avg = 20000
#pragma HLS DEPENDENCE variable = lS inter false
#pragma HLS DEPENDENCE variable = lR inter false
#pragma HLS DEPENDENCE variable = lT inter false
#pragma HLS DEPENDENCE variable = lB inter false
#pragma HLS DEPENDENCE variable = hS inter false
#pragma HLS DEPENDENCE variable = hR inter false
#pragma HLS DEPENDENCE variable = hT inter false
#pragma HLS DEPENDENCE variable = hB inter false
    if (pv0) {
      ow0.write(pend0);
      pv0 = false;
    }
    if (pv1) {
      ow1.write(pend1);
      pv1 = false;
    }
    const bool rd_sf = load || (!kt && wi == 0);
    qz::ST t;
    t.S = 0;
    t.R = 0;
    t.T = 0;
    t.B = 0;
    t.st = 0;
    t.end = 0;
    if (rd_sf) {
      t = sf.read();
      sq.write(t.st);
    }
    // one store site per table: KT load entry lc -> lane lc % 4, word lc / 4 (lo: < 8, hi: >= 8); a new row /
    // segment (not KT): entry 0 of both tables of every lane
    const ap_uint<3> wad = load ? ap_uint<3>(lc(4, 2)) : ap_uint<3>(0);
    for (int l = 0; l < 4; l++) {
#pragma HLS UNROLL
      const bool mine = !load || lc(1, 0) == l;
      if (rd_sf && mine && !(load && lc[5])) {
        lS[l][wad] = t.S;
        lR[l][wad] = t.R;
        lT[l][wad] = t.T;
        lB[l][wad] = t.B;
      }
      if (rd_sf && mine && (!load || lc[5])) {
        hS[l][wad] = t.S;
        hR[l][wad] = t.R;
        hT[l][wad] = t.T;
        hB[l][wad] = t.B;
      }
    }
    if (load) {
      if (lc == cw - 1) {
        lc = 0;
        load = false;
      } else {
        lc++;
      }
    } else {
      if (rd_sf) endseg = t.end;
      const DE e0 = d0.read();
      DE e1 = 0;
      if (on) e1 = d1.read();
      const ap_uint<3> ti = kt ? ap_uint<3>(wi(2, 0)) : ap_uint<3>(0);
      const bool g0hi = kt && !on && wi[3];  // HPR off, QUANT_WT: lanes 0..3 on chunk words 8..15
      ap_uint<64> h0 = 0, h1 = 0;
      for (int l = 0; l < 4; l++) {
#pragma HLS UNROLL
        RowScale rl, rhh;
        rl.S = lS[l][ti];
        rl.R = lR[l][ti];
        rl.T = lT[l][ti];
        rl.B = lB[l][ti];
        rl.s_bits = 0;
        rhh.S = hS[l][ti];
        rhh.R = hR[l][ti];
        rhh.T = hT[l][ti];
        rhh.B = hB[l][ti];
        rhh.s_bits = 0;
        const RowScale r0 = g0hi ? rhh : rl;
        h0(16 * l + 15, 16 * l) = ap_uint<16>(qz::quant_elem_st(qz::word_f32(word_t(e0(127, 0)), l), r0));
        h1(16 * l + 15, 16 * l) = ap_uint<16>(quant_elem_st_fab(qz::word_f32(word_t(e1(127, 0)), l), rhh));
      }
      if (e0[128]) {
        if (ph0) {
          pend0 = (word_t(h0) << 64) | word_t(lo0);
          pv0 = true;
        } else {
          lo0 = h0;
        }
        ph0 = !ph0;
      }
      if (on && e1[128]) {
        if (ph1) {
          pend1 = (word_t(h1) << 64) | word_t(lo1);
          pv1 = true;
        } else {
          lo1 = h1;
        }
        ph1 = !ph1;
      }
      if (wi != wlast) {
        wi++;
      } else {
        wi = 0;
        if (kt) {
          if (!lastn) {
            lastn = ap_uint<17>(n + 1) == p.Nm1;
            n++;
          } else {
            n = 0;
            lastn = p.Nm1 == 0;
            if (cc != p.nsegm1) {
              cc++;
            } else {
              cc = 0;
              if (b == p.Bm1) break;
              b++;
            }
            const bool cw32 = p.half && cc == p.nsegm1;
            cw = cw32 ? 32 : 64;
            wlast = (!cw32 && !on) ? 15 : 7;
            load = true;
          }
        } else if (endseg) {
          break;
        }
      }
    }
  }
  if (pv0) ow0.write(pend0);
  if (pv1) ow1.write(pend1);
}

// ---------------------------------------------------------------- mg: the two groups' words in row order
// Rows modes (KX, KXS, KC, KCS): word o of every real row (rows < N) comes from group (o >> lopu) & 1 (HPR off: group
// 0), in order -> owm. Block modes (KW, KT): block rows r = 0..7 of every (item, segment / chunk, block), RW = 8 (4
// in a 32-column QUANT_WT chunk) words each, word w from group w >> 2 (off: 0); rows >= N are zeros -> row FIFO r.
static void hq_mg(const RP p, const HX h, hls::stream<word_t>& ow0, hls::stream<word_t>& ow1,
                  hls::stream<word_t>& owm, hls::stream<word_t> rq[8]) {
  const bool on = h.on;
  if (!p.blk) {
    ap_uint<13> o = 0;
    ap_uint<17> n = 0, b = 0;
    ap_uint<9> j = 0;
  rows:
    for (;;) {
#pragma HLS PIPELINE II = 1
#pragma HLS LOOP_TRIPCOUNT min = 2 max = 1048576 avg = 10000
      const bool g = on && ((o >> h.lopu) & 1);
      const word_t x = g ? ow1.read() : ow0.read();
      owm.write(x);
      if (o != p.WO - 1) {
        o++;
      } else {
        o = 0;
        if (n != p.Nm1) {
          n++;
        } else {
          n = 0;
          if (j != p.njm1) {
            j++;
          } else {
            j = 0;
            if (b == p.Bm1) break;
            b++;
          }
        }
      }
    }
    return;
  }
  const bool kt = p.kind == KT;
  ap_uint<3> r = 0, w = 0;
  ap_uint<14> g = 0;
  ap_uint<9> j = 0;
  ap_uint<17> b = 0;
blocks:
  for (;;) {
#pragma HLS PIPELINE II = 1
#pragma HLS LOOP_TRIPCOUNT min = 64 max = 1048576 avg = 10000
    const bool khalf = kt && p.half && j == p.nsegm1;
    const ap_uint<17> frow = (ap_uint<17>(g) << 3) | r;
    const bool real = frow < p.N;
    word_t x = 0;
    if (real) x = (on && w[2]) ? ow1.read() : ow0.read();
    for (int q = 0; q < 8; q++) {
#pragma HLS UNROLL
      if (r == q) rq[q].write(x);
    }
    if (w != (khalf ? 3 : 7)) {
      w++;
    } else {
      w = 0;
      if (r != 7) {
        r++;
      } else {
        r = 0;
        if (g != p.ngrm1) {
          g++;
        } else {
          g = 0;
          if (j != p.nsegm1) {
            j++;
          } else {
            j = 0;
            if (b == p.Bm1) break;
            b++;
          }
        }
      }
    }
  }
}

// ---------------------------------------------------------------- wb: words + stored scales -> units for wr
// qz_wb (quant_mode.h) with the block fill replaced by mg's row FIFOs: a drain unit pops word u of the block's 8 rows
// at its first word, and QUANT_W reads the block's 8 row scales from sq during the drain of unit 0 (word k = row k of
// the block; rows >= N store 1.0). Rows modes as qz_wb, reading owm (mg's merge, qz's ow order). (hpr_quant.h hq_wb
// with qz_wb's round-2 changes: KCS as a copy kind, the lastu lookahead flag, the free-running pipeline.)
#ifndef HQ_WB_FRP
#define HQ_WB_FRP 1
#endif
static void hq_wb(const RP p, hls::stream<word_t>& ow, hls::stream<word_t> rq[8], hls::stream<ap_uint<32>>& sq,
                  hls::stream<qz::UH>& hd, hls::stream<word_t>& dd) {
  const bool blk = p.blk, kt = p.kind == KT, scl = qz::scl_kind(p.kind);
  const ap_uint<4> USm = (QZ_SMALL && p.wsmall) ? 0 : 7;
  ap_uint<32> win[4][16];
#pragma HLS ARRAY_PARTITION variable = win dim = 1 complete
#pragma HLS BIND_STORAGE variable = win type = ram_2p impl = lutram
  word_t ring[8];
#pragma HLS BIND_STORAGE variable = ring type = ram_2p impl = lutram
  word_t cur[8];  // block mode: word u of the block's rows 0..7 (popped at the unit's first word)
#pragma HLS ARRAY_PARTITION variable = cur complete
  ap_uint<17> b = 0, n = 0;
  ap_uint<9> j = 0;
  ap_uint<14> g = 0;
  ap_uint<13> u = 0;
  const bool n1z = p.num1 == 0;
  bool lastu = n1z;  // u == p.num1, kept one clock ahead
  ap_uint<4> k = 0;
  ap_uint<7> e = 0;
  ap_uint<15> sw0 = 0;
  bool su = false;
  // phase: 0 data (rows), 1 block drain, 2 scale unit, 3 KT chunk scale load
  ap_uint<2> ph = kt ? 3 : blk ? 1 : 0;
  wa_t cb = p.c, jb = p.c, rowa = p.c;
  wa_t gb = p.c, kb = p.c;
  wa_t fb = p.f, vj = p.f;
hwb:
  for (;;) {
#if HQ_WB_FRP
#pragma HLS PIPELINE II = 1 style = frp
#else
#pragma HLS PIPELINE II = 1
#endif
#pragma HLS LOOP_TRIPCOUNT min = 8 max = 1048576 avg = 20000
    const bool lastb = b == p.Bm1, lastj = j == p.njm1, lastchunk = j == p.nsegm1;
    const bool khalf = kt && p.half && lastchunk;
    const bool p3 = ph == 3, p2 = ph == 2, p0 = ph == 0, p1 = ph == 1;
    const bool rows = !blk && p0;
    const bool shb = rows && lastu && p.nf != 0;
    const bool zrow = n >= p.N;
    const bool kwsc = p1 && !kt && u == 0;  // QUANT_W: row k's scale of this block
    const ap_uint<17> frow = n | ap_uint<17>(k(2, 0));
    const bool freal = frow < p.N;
    const bool resend = shb && k < p.nf;
    const bool rd_ow = rows && !zrow && !resend;
    const bool rd_sq = p3 || (rows && scl && u == 0 && k == 0 && !zrow) || (kwsc && freal);
    const bool emit = !p3;
    word_t x = 0;
    if (rd_ow) x = ow.read();
    ap_uint<32> sv = qz::ONE_BITS;
    if (rd_sq) sv = sq.read();
    if (p1 && k == 0) {
      for (int q = 0; q < 8; q++) {
#pragma HLS UNROLL
        cur[q] = rq[q].read();
      }
    }
    const bool wwin = p3 || (rows && scl && u == 0 && k == 0) || kwsc;
    const ap_uint<6> we = p3 ? e(5, 0) : rows ? ap_uint<6>(n(4, 0)) : ap_uint<6>(frow(4, 0));
    if (wwin) win[we(1, 0)][we(5, 2)] = sv;
    const ap_uint<13> ps = shb ? p.WO8 : (QZ_SMALL && p.wsmall) ? u : ap_uint<13>(u << 3);
    const ap_uint<3> ri = ap_uint<3>(ps(2, 0) + k(2, 0));
    if (rows && rd_ow) ring[ri] = x;
    const ap_uint<4> wi = kt ? ap_uint<4>(sw0(3, 0) + k) : ap_uint<4>(ap_uint<3>(sw0(2, 0) + k(2, 0)));
    const bool lastw = !blk && ap_uint<15>(sw0 + k) == p.Lwm1 && p.npl != 0;
    word_t ws, wk;
    for (int l = 0; l < 4; l++) {
#pragma HLS UNROLL
      ws(32 * l + 31, 32 * l) = (lastw && ap_uint<2>(l) >= p.npl) ? ap_uint<32>(qz::ONE_BITS) : win[l][wi];
    }
    for (int q = 0; q < 8; q++) {
#pragma HLS UNROLL
      wk(16 * q + 15, 16 * q) = qz::lane16(cur[q], k(2, 0));
    }
    const word_t wt = cur[k(2, 0)];
    const word_t o = p2 ? ws : p1 ? (kt ? wt : wk) : zrow ? word_t(0) : resend ? ring[ri] : x;
    const ap_uint<2> pi = kt ? ap_uint<2>(u(1, 0)) : ap_uint<2>(g(1, 0));
    const wa_t po = pi == 0 ? wa_t(0) : pi == 1 ? wa_t(p.cp) : pi == 2 ? wa_t(p.cp2) : wa_t(p.cp3);
    const wa_t in = kt ? (u[2] ? wa_t(p.NP) : wa_t(0)) : wa_t(ap_uint<6>(u(2, 0)) << 3);
    const wa_t ua = p2 ? wa_t(vj + sw0) : p1 ? wa_t(gb + po + in) : wa_t(rowa + ps);
    if (emit) {
      if (k == 0) {
        qz::UH hh;
        hh.addr = ua;
        hh.last = 0;
        hd.write(hh);
      }
      dd.write(o);
    }
    bool adv = false;
    if (p3) {
      if (e == (khalf ? 31 : 63)) {
        e = 0;
        ph = 2;
        sw0 = 0;
        su = false;
      } else {
        e++;
      }
    } else if (k != USm) {
      k++;
    } else {
      k = 0;
      if (p2) {
        if (kt) {
          if (su || khalf) {
            ph = 1;  // the chunk's blocks
          } else {
            su = true;
            sw0 = 8;
          }
        } else {
          ph = blk ? 1 : 0;
          adv = true;
        }
      } else if (rows) {
        if (!lastu) {
          lastu = ap_uint<13>(u + 1) == p.num1;
          u++;
        } else {
          u = 0;
          lastu = n1z;
          const bool vend = n == p.NRm1;
          const bool full = (QZ_SMALL && p.wsmall) ? n(1, 0) == 3 : n(4, 0) == 31;
          if (scl && (full || vend)) {
            ph = 2;
            sw0 = (QZ_SMALL && p.wsmall) ? ap_uint<15>(n >> 2) : full ? ap_uint<15>((n >> 2) - 7) : p.Lw8;
          } else {
            adv = true;
          }
        }
      } else {  // block drain
        if (u != (khalf ? 3 : 7)) {
          lastu = ap_uint<13>(u + 1) == p.num1;
          u++;
        } else {
          u = 0;
          lastu = n1z;
          if (!kt && g(1, 0) == 3) {
            ph = 2;
            sw0 = ap_uint<15>(g >> 2) << 3;
          } else {
            adv = true;
          }
        }
      }
    }
    if (adv) {
      if (!blk) {
        const bool lastn = n == p.NRm1;
        if (lastn && lastj && lastb) break;
        if (!lastn) {
          n++;
          rowa += p.cp;
        } else {
          n = 0;
          if (!lastj) {
            j++;
            jb += p.segc;
            vj += p.segf;
          } else {
            j = 0;
            b++;
            cb += p.cs;
            jb = cb;
            fb += p.fs;
            vj = fb;
          }
          rowa = jb;
        }
      } else {
        const bool lastg = g == p.ngrm1;
        if (lastg && lastchunk && lastb) break;
        if (!lastg) {
          if (kt) gb += 8;
          else if (g(1, 0) == 3) gb += 64;
          g++;
          n += 8;
        } else {
          g = 0;
          n = 0;
          if (!lastchunk) {
            j++;
            vj += p.vstep;
            if (kt && !p.kseg) {
              kb += p.np2;
            } else {
              jb += p.segc;
              kb = jb;
            }
          } else {
            j = 0;
            b++;
            cb += p.cs;
            jb = cb;
            kb = cb;
            fb += p.fs;
            vj = fb;
          }
          gb = kt ? kb : jb;
          if (kt) ph = 3;
        }
      }
    }
  }
  qz::UH hh;
  hh.addr = 0;
  hh.last = 1;
  hd.write(hh);
}

}  // namespace rh
