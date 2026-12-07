// The float_top row unit (fpga/kernels/CONTRACT.md 4.1): ONE DATAFLOW region for every row opcode, QUANT_X,
// QUANT_W, QUANT_WT, COPY, NORM, GELU, SILU_MUL and ROPE, with one reader, one row buffer + absmax, ONE shared
// quantizer (4 lanes) and one writer: the backbone of quant_mode.h, with the kernels' front ends beside it.
//
//   uint32_t ru::row_mode(const ctr::Cmd& c, const word_t* hp, const word_t* xmem, word_t* ymem)   (INLINE off)
//
// For every record it returns the same code and writes the same bytes as the four mode functions it replaces
// (qz::row_mode, nr::norm_mode, gs::act_mode, rope::rope_mode: tb_row_unit.cpp checks whole memory images against
// them). Each opcode is a backbone plan (qz::row_plan) plus one front end:
//
//   opcode               backbone kind (row_plan of)             front end
//   QUANT_X/W/WT, COPY   the record itself                        none (identity)
//   NORM                 QUANT_X (F_QOUT) / COPY rows             nr::norm_front (gamma | beta from hp)
//   GELU, SILU F_NOMUL   QUANT_X (F_QOUT) / COPY rows             act: y = fmul(x, h(x)), gs::h_bits
//   SILU_MUL             the same, reading A (gate) and B (up)    act: gate row -> gbuf, y = fmul(up, gbuf)
//   ROPE                 F_KW: QUANT_W; F_QOUT: QUANT_X p1 = 64   rope rotation (rope_core.h), table from hp
//                        (KXS); else COPY p1 = 64 (KCS)
//
// The layouts the backbone writes for those kinds are the ones the replaced modes wrote (CONTRACT.md 1.1, 3.3: rows,
// segment rows, KW tiling; rows [N, NP) zero with scale 1.0, pad lanes 1.0), and every front end's FP32 values are
// the replaced mode's (the same arithmetic functions), quantized by the same contract quantizer (quant_int16.h).
//
// Processes (one DATAFLOW run per command; tokens = qz::XT, one 128-bit word = 4 FP32 each):
//   qz_rd  xmem -> xs                         (the backbone reader; SILU_MUL: per row the A then the B row)
//   route  xs -> xq | xn | xa | xr            (the command's front end)
//   hp     hp -> gbs (NORM gamma | beta, once) | cs (ROPE: the table row of every segment)   (the one hp reader)
//   norm   xn + gbs -> zn                     (nr::norm_front, a nested region; NORM only)
//   act    xa -> za                           (GELU / SILU_MUL only)
//   rot    xr + cs -> rs, emit  rs -> zr      (ROPE only; the flags of segment token k travel with group k)
//   merge  xq | zn | za | zr -> xz
//   qz_amx .. qz_wr                           (the backbone: absmax + row buffer, scales, dividers, quantizer, writer)
// A front end that is not the command's returns at once; route / merge move one token a clock. io is read only by
// qz_rd and written only by qz_wr, hp read only by hp (HLS: one process per m_axi port and direction in a region).
// Throughput: 1 io word a clock in (SILU_MUL: gate + up words), as the replaced modes; the cost model of
// contract_plan.py (per row max(read words, write words, K / 4) + 4) holds unchanged.
//
// Host builds: -DRU_DFSIM -DNR_DFSIM -I../norm_residual/dfsim runs every process as a thread on FIFOs bounded at
// the pragma depths (the deadlock model); the testbench names the depths (ru_dfsim_depth in tb_row_unit.cpp).
//
// Variants (one source): FSTREAM_FUSE=0 (default, LEAN) is the unit above. FSTREAM_FUSE=1 (FUSED, RU_HPR) adds
// phase-B hp_reads (ru_hpr.h): row_mode(c, hpr, hp, hp1, xmem, ymem) takes the record's field 56 and hp1, and
// QUANT_X / QUANT_W / QUANT_WT / COPY records with K >= 64 and hpr == HPR_A_HP1 read slot A over io and hp1 at 8
// lanes (ru_df_h); every other record runs the LEAN processes' arithmetic, and every byte written equals LEAN's.
//
// Timing round 2 (all bit-exact, identity in C): the plan is computed into a register (ru_plan_reg) before row_mode
// branches on it (R1); qz_rd and ru_hp start with a wait state (R10); row_mode returns from a state of its own
// (E1); and in the processes: fe_stats' squares pipelined and (first, dat, d, E1, w) registered before the lanes
// (R5), a copy stage behind NORM's BRAM row FIFO (R6), qz_wb free-running with lookahead flags (R7, R8), qz_ss's
// scale_bits in 3 register stages (R9), qz_qt's quantizer in 4 (quant_elem_st), qz_sr's result through an output
// register, ru_act's h(x) split by a register.
#pragma once
#include <hls_stream.h>

// FSTREAM_FUSE=1 (the FUSED variant): QUANT_X / QUANT_W / QUANT_WT / COPY records with FLD_HPR = HPR_A_HP1 read slot A
// over io and hp1 at 8 lanes (phase-B hp_reads, ru_hpr.h); row_mode then takes the record's field 56 and hp1. 0 (the
// default, LEAN): this unit exactly as without the switch.
#ifndef RU_HPR
#if defined(FSTREAM_FUSE) && FSTREAM_FUSE
#define RU_HPR 1
#else
#define RU_HPR 0
#endif
#endif
#if RU_HPR && !defined(QZ_SC_ENGINES)
#define QZ_SC_ENGINES 4  // one segment scale per 6.75 clocks: a 64-value segment takes 8 clocks at 8 lanes
#endif

#include "quant_mode.h"
#if RU_HPR
#include "ru_hpr.h"
#endif
#include "../norm_residual/norm_residual.h"
#include "../gelu_silu/gelu_silu.h"
#include "../rope/rope_mode.h"

// FP32 multiplier of the act front end (one per lane): any implementation gives the same IEEE bits
#ifndef RU_FMUL_IMPL
#define RU_FMUL_IMPL meddsp
#endif
// SILU_MUL: clocks between a row's first gate word and its first up word (> the act pipeline's depth; gbuf has no
// dependence check): rows of fewer than RU_GAP words wait RU_GAP - K / 4 clocks (none in SmolVLA: K / 4 >= 180)
#ifndef RU_GAP
#define RU_GAP 32
#endif
// stream depths (named: the deadlock model uses the same numbers)
#ifndef RU_D_SIDE
#define RU_D_SIDE 4  // route -> front end, front end -> merge, merge -> amx
#endif
#ifndef RU_D_NORM
#define RU_D_NORM 16  // route -> norm, norm -> merge (as norm_df's xs / xz)
#endif
#ifndef RU_D_GBS
#define RU_D_GBS 4  // hp -> norm gamma | beta words
#endif
#ifndef RU_D_CS
#define RU_D_CS 32  // hp -> rot table words (two segments' rows)
#endif
#ifndef RU_D_RS
#define RU_D_RS 4  // rot -> emit groups
#endif

#ifdef RU_DFSIM
#define RU_RUN(call) dfsim::run([&] { call; })
#define RU_JOIN() dfsim::join_all()
#else
#define RU_RUN(call) call
#define RU_JOIN()
#endif

namespace ru {

typedef qz::word_t word_t;
typedef qz::XT XT;
typedef qz::wa_t wa_t;
typedef qz::wp_t wp_t;

constexpr uint8_t SEL_Q = 0, SEL_NORM = 1, SEL_ACT = 2, SEL_ROPE = 3;  // the command's front end
constexpr uint8_t SEL_HPR = 4;  // RU_HPR: the hp_reads path (reader -> amx directly; route / merge idle)

struct AP {             // act front end
  bool on, mul, tsilu;  // GELU / SILU_MUL; SILU_MUL without F_NOMUL; SiLU (else GELU)
  ap_uint<10> Wm1;      // words of a row - 1 (K / 4 - 1 <= 767)
};
struct HP {             // hp reader
  bool norm, rope;
  wa_t e;               // slot E (words)
  ap_uint<10> nload;    // NORM: gamma | beta words
  wp_t ep, es;          // ROPE: table pitch / stride (words)
  ap_uint<17> Nm1, Bm1; // ROPE: rows read - 1 (the table rows: n < N), items - 1
  ap_uint<7> Hm1;       // ROPE: heads - 1
};

// ---------------------------------------------------------------- route / merge
static void ru_route(const uint8_t sel, hls::stream<XT>& xs, hls::stream<XT>& xq, hls::stream<XT>& xn,
                     hls::stream<XT>& xa, hls::stream<XT>& xr) {
#if RU_HPR
  if (sel == SEL_HPR) return;
#endif
route:
  for (;;) {
#if FSTREAM_RU_FRP & 16
#pragma HLS PIPELINE II = 1 style = frp
#else
#pragma HLS PIPELINE II = 1
#endif
#pragma HLS LOOP_TRIPCOUNT min = 2 max = 1048576 avg = 20000
    const XT t = xs.read();
    if (sel == SEL_NORM) xn.write(t);
    else if (sel == SEL_ACT) xa.write(t);
    else if (sel == SEL_ROPE) xr.write(t);
    else xq.write(t);
    if (t.end) break;
  }
}
static void ru_merge(const uint8_t sel, hls::stream<XT>& xq, hls::stream<XT>& zn, hls::stream<XT>& za,
                     hls::stream<XT>& zr, hls::stream<XT>& xz) {
#if RU_HPR
  if (sel == SEL_HPR) return;
#endif
merge:
  for (;;) {
#if FSTREAM_RU_FRP & 16
#pragma HLS PIPELINE II = 1 style = frp
#else
#pragma HLS PIPELINE II = 1
#endif
#pragma HLS LOOP_TRIPCOUNT min = 2 max = 1048576 avg = 20000
    XT t;
    if (sel == SEL_NORM) t = zn.read();
    else if (sel == SEL_ACT) t = za.read();
    else if (sel == SEL_ROPE) t = zr.read();
    else t = xq.read();
    xz.write(t);
    if (t.end) break;
  }
}

// ---------------------------------------------------------------- hp reader
// NORM: gamma | beta, one burst of nload words (fe_gbrd's). ROPE: per segment (b, j, n < N), in qz_rd's order, the
// 16-word table row n of item b (rope.rd's table side: one 16-beat burst a segment, pipelined across segments).
static void ru_hp(const word_t* hp, const HP h, hls::stream<word_t>& gbs, hls::stream<word_t>& cs) {
  QZ_WAIT();  // timing: the first hp0 request comes from this process's own state, not from the region's ap_start
  if (h.norm) {
  gb:
    for (ap_uint<10> j = 0; j < h.nload; j++) {
#pragma HLS PIPELINE II = 1
#pragma HLS LOOP_TRIPCOUNT min = 2 max = 512 avg = 200
      gbs.write(hp[h.e + j]);
    }
  } else if (h.rope) {
    ap_uint<17> b = 0, n = 0;
    ap_uint<7> j = 0;
    wa_t eb = h.e, ea = h.e;
  tab:
    for (;;) {
#pragma HLS PIPELINE II = 16
#pragma HLS LOOP_TRIPCOUNT min = 1 max = 1000 avg = 300
      word_t t[rope::WORDS];
#pragma HLS ARRAY_PARTITION variable = t complete
      for (int k = 0; k < rope::WORDS; k++) {
#pragma HLS UNROLL
        t[k] = hp[ea + k];  // unconditional: one 16-beat burst, pipelined across segments
      }
      for (int k = 0; k < rope::WORDS; k++) {
#pragma HLS UNROLL
        cs.write(t[k]);
      }
      const bool lastn = n == h.Nm1, lastj = j == h.Hm1, lastb = b == h.Bm1;
      if (lastn && lastj && lastb) break;
      if (!lastn) {
        n++;
        ea += h.ep;
      } else {
        n = 0;
        if (!lastj) {
          j++;
        } else {
          j = 0;
          b++;
          eb += h.es;
        }
        ea = eb;
      }
    }
  }
}

// ---------------------------------------------------------------- NORM
static void ru_norm(const nr::FC f, hls::stream<word_t>& gbs, hls::stream<XT>& xn, hls::stream<XT>& zn) {
  if (f.on) nr::norm_front(gbs, f, xn, zn);
}

// ---------------------------------------------------------------- GELU / SILU_MUL
static inline ap_uint<32> act_fmul(ap_uint<32> a, ap_uint<32> b) {
#pragma HLS INLINE
#ifdef __SYNTHESIS__
  const float y = gs::bits_f(a) * gs::bits_f(b);
#pragma HLS BIND_OP variable = y op = fmul impl = RU_FMUL_IMPL
  return gs::f_bits(y);
#else
  return gs::fmul_bits(a, b);  // the FP32 core: denormal inputs and result flushed to zero, sign kept
#endif
}

// gs_fe's arithmetic on the token stream: y = fmul(x, h(x)) on every token (GELU, SiLU; amx / qt use only the row
// words), or for SILU_MUL: a gate word (g) is stored as fmul(gate, h(gate)) in gbuf and dropped; an up word (fwd)
// becomes fmul(up, gbuf[w]); every other token (the reader's shift-back overlap, fwd = g = 0) is dropped. The flags
// of the tokens that pass are unchanged.
static void ru_act(const AP a, hls::stream<XT>& xa, hls::stream<XT>& za) {
  if (!a.on) return;
  word_t gbuf[gs::K4MAX];  // SILU_MUL: silu(gate) of the current row
#pragma HLS BIND_STORAGE variable = gbuf type = ram_s2p impl = bram
#pragma HLS DEPENDENCE variable = gbuf type = inter dependent = false  // RU_GAP clocks between write and read
  ap_uint<10> wg = 0, wu = 0;  // gate / up words of the row so far
  bool upph = false;           // the row's gate words are all in: up words next
  ap_uint<7> cnt = 0;          // clocks still to wait before the row's first up word
act:
  for (;;) {
#if FSTREAM_RU_FRP & 1
#pragma HLS PIPELINE II = 1 style = frp
#else
#pragma HLS PIPELINE II = 1
#endif
#pragma HLS LOOP_TRIPCOUNT min = 2 max = 1048576 avg = 20000
    // as gs_fe: the datapath runs on every clock (on an idle clock on an undefined token, unused), only the side
    // effects are conditional
    const bool idle = upph && wu == 0 && cnt != 0;
    XT t;
    if (!idle) t = xa.read();
    const bool gate = !idle && a.mul && t.g;
    const bool up = !idle && a.mul && t.fwd;
    const bool out = !idle && (!a.mul || up);
    const word_t gw = gbuf[wu];
    word_t y0;
    for (int l = 0; l < 4; l++) {
#pragma HLS UNROLL
      const ap_uint<32> xb0 = t.w(32 * l + 31, 32 * l);
      // h(x) = h_norm(h_fix(x)) (gs::h_bits) with a register between the table interpolation and the normalizer
      // (timing round 2), x, the gate word and the up flag beside it
      const ap_uint<gs::VB + 1> H0 = l < 2 ? gs::h_fix<0>(xb0, a.tsilu) : gs::h_fix<1>(xb0, a.tsilu);
      const ap_uint<1 + 32 + 32 + gs::VB + 1> hr =
          nr::nr_reg(ap_uint<1 + 32 + 32 + gs::VB + 1>((ap_uint<1>(up), xb0, ap_uint<32>(gw(32 * l + 31, 32 * l)), H0)));
      const bool up1 = hr[32 + 32 + gs::VB + 1];
      const ap_uint<32> xb = hr(32 + 32 + gs::VB, 32 + gs::VB + 1);
      const ap_uint<32> gl = hr(32 + gs::VB, gs::VB + 1);
      const ap_uint<32> hb = gs::h_norm(ap_uint<gs::VB + 1>(hr(gs::VB, 0)));
      const ap_uint<32> ob = up1 ? gl : hb;
      // one register between the h(x) normalizer / operand mux and the multiplier's first stage (timing)
      const ap_uint<64> op = nr::nr_reg(ap_uint<64>((xb, ob)));
      y0(32 * l + 31, 32 * l) = act_fmul(op(63, 32), op(31, 0));
    }
    const word_t y = nr::nr_reg(y0);  // and one after its last stage, before gbuf / the za FIFO (timing)
    if (gate) gbuf[wg] = y;
    cnt = (gate && wg == 0) ? ap_uint<7>(RU_GAP) : cnt != 0 ? ap_uint<7>(cnt - 1) : cnt;
    if (gate) {
      if (wg == a.Wm1) {
        wg = 0;
        upph = true;
      } else {
        wg++;
      }
    }
    if (up) {
      if (wu == a.Wm1) {
        wu = 0;
        upph = false;
      } else {
        wu++;
      }
    }
    XT o = t;
    o.w = y;
    if (out) za.write(o);
    if (!idle && t.end) break;
  }
}

// ---------------------------------------------------------------- ROPE
typedef ap_uint<9> flags_t;  // fwd, amx, last, lam, end, col (4)
static inline flags_t xt_flags(const XT& t) {
#pragma HLS INLINE
  return (t.fwd, t.amx, t.last, t.lam, t.end, t.col);
}
static inline XT xt_make(const word_t& w, flags_t f) {
#pragma HLS INLINE
  XT t;
  t.w = w;
  t.fwd = f[8];
  t.amx = f[7];
  t.last = f[6];
  t.lam = f[5];
  t.end = f[4];
  t.col = f(3, 0);
  t.g = 0;
  return t;
}
struct RG {  // a rotated group and the flags of its segment's token k (group k)
  rope::Rot r;
  flags_t f;
};

// rope::rot_stage on the token stream: segments of 16 tokens (qz_rd's segment-major units), the table row of each
// from cs; the segment after the one with the end flag is never waited for.
static void ru_rot(const uint8_t sel, hls::stream<XT>& xs, hls::stream<word_t>& cs, hls::stream<RG>& rs) {
  if (sel != SEL_ROPE) return;
  word_t x1b[2 * rope::HALF], x2b[2 * rope::HALF];
  rope::Tab c1b[2 * rope::HALF], c2b[2 * rope::HALF];
  flags_t fb[2 * rope::WORDS];
#pragma HLS BIND_STORAGE variable = x1b type = ram_s2p impl = lutram
#pragma HLS BIND_STORAGE variable = x2b type = ram_s2p impl = lutram
#pragma HLS BIND_STORAGE variable = c1b type = ram_s2p impl = lutram
#pragma HLS BIND_STORAGE variable = c2b type = ram_s2p impl = lutram
#pragma HLS BIND_STORAGE variable = fb type = ram_s2p impl = lutram
#pragma HLS DEPENDENCE variable = x1b inter false
#pragma HLS DEPENDENCE variable = x2b inter false
#pragma HLS DEPENDENCE variable = c1b inter false
#pragma HLS DEPENDENCE variable = c2b inter false
#pragma HLS DEPENDENCE variable = fb inter false
  ap_uint<4> w = 0;
  ap_uint<1> sl = 0;     // slot being loaded (the other one is rotated)
  bool started = false;  // a segment has been loaded: rotate the other slot
  bool more = true;      // segments still to load
  bool fin = false;      // the segment being loaded is the command's last
rot:
  for (;;) {
#pragma HLS PIPELINE II = 1
#pragma HLS LOOP_TRIPCOUNT min = 32 max = 20000
    const ap_uint<3> wl = w.range(2, 0);
    if (more) {  // load word w of the segment and of its table row
      const XT t = xs.read();
      const rope::Tab c = rope::tab_word(cs.read());
      if (w[3]) {
        x2b[sl * rope::HALF + wl] = t.w;
        c2b[sl * rope::HALF + wl] = c;
      } else {
        x1b[sl * rope::HALF + wl] = t.w;
        c1b[sl * rope::HALF + wl] = c;
      }
      fb[sl * rope::WORDS + w] = xt_flags(t);
      fin = t.end;
    }
    if (started) {  // rotate group k = w of the other slot
      const ap_uint<4> a = (ap_uint<4>)((sl ^ 1) * rope::HALF) + w.range(3, 1);
      RG g;
      g.r = rope::rotate_word(x1b[a], x2b[a], c1b[a], c2b[a], w[0]);
      g.f = fb[(sl ^ 1) * rope::WORDS + w];
      rs.write(g);
    }
    // flat, the exit last (a break nested under the segment-end branch: see qz::qz_qt)
    const bool wend = w == rope::WORDS - 1;
    const bool stop = wend && !more;  // the last segment has been rotated
    sl = wend ? ap_uint<1>(~sl) : sl;
    started = started || wend;
    more = wend ? !fin : more;
    w++;
    if (stop) break;
  }
}

// rope::emit_stage: collects the 16 groups of a segment while emitting the previous one in natural order; output
// token k of a segment carries the flags of input token k.
static void ru_emit(const uint8_t sel, hls::stream<RG>& rs, hls::stream<XT>& fe) {
  if (sel != SEL_ROPE) return;
  rope::Ent ev[2 * rope::HALF], od[2 * rope::HALF];  // groups 2j / 2j + 1 of the segment in slot s at s * 8 + j
  flags_t fb[2 * rope::WORDS];
#pragma HLS BIND_STORAGE variable = ev type = ram_s2p impl = lutram
#pragma HLS BIND_STORAGE variable = od type = ram_s2p impl = lutram
#pragma HLS BIND_STORAGE variable = fb type = ram_s2p impl = lutram
#pragma HLS DEPENDENCE variable = ev inter false
#pragma HLS DEPENDENCE variable = od inter false
#pragma HLS DEPENDENCE variable = fb inter false
  ap_uint<4> w = 0;
  ap_uint<1> sl = 0;
  bool started = false, more = true, fin = false;
emit:
  for (;;) {
#pragma HLS PIPELINE II = 1
#pragma HLS LOOP_TRIPCOUNT min = 32 max = 20000
    if (more) {  // collect group w
      const RG g = rs.read();
      const rope::Ent ent = rope::group_ent(g.r);
      if (w[0]) od[sl * rope::HALF + w.range(3, 1)] = ent;
      else ev[sl * rope::HALF + w.range(3, 1)] = ent;
      fb[sl * rope::WORDS + w] = g.f;
      fin = g.f[4];  // group 15 carries the segment's end flag
    }
    if (started) {  // emit output word w of the other slot
      const ap_uint<3> j = w.range(2, 0);
      const word_t o = rope::ent_word(ev[(sl ^ 1) * rope::HALF + j], od[(sl ^ 1) * rope::HALF + j], w[3]);
      fe.write(xt_make(o, fb[(sl ^ 1) * rope::WORDS + w]));
    }
    // flat, the exit last (a break nested under the segment-end branch: see qz::qz_qt)
    const bool wend = w == rope::WORDS - 1;
    const bool stop = wend && !more;  // the last segment has been rotated
    sl = wend ? ap_uint<1>(~sl) : sl;
    started = started || wend;
    more = wend ? !fin : more;
    w++;
    if (stop) break;
  }
}

// ---------------------------------------------------------------- the region
static void ru_df(const word_t* hp, const word_t* xmem, word_t* ymem, const qz::RP p, const uint8_t sel,
                  const nr::FC f, const AP a, const HP h) {
#pragma HLS DATAFLOW
#pragma HLS STABLE variable = p
#pragma HLS STABLE variable = sel
#pragma HLS STABLE variable = f
#pragma HLS STABLE variable = a
#pragma HLS STABLE variable = h
  hls::stream<XT> xs("qz_xs"), xq("ru_xq"), xn("ru_xn"), xa("ru_xa"), xr("ru_xr");
  hls::stream<XT> zn("ru_zn"), za("ru_za"), zr("ru_zr"), xz("ru_xz");
  hls::stream<word_t> gbs("ru_gbs"), cs("ru_cs");
  hls::stream<RG> rs("ru_rs");
  hls::stream<qz::AM> am("qz_am");
  hls::stream<word_t> d("qz_d");
  hls::stream<qz::SS> ss("qz_ss");
  hls::stream<qz::ST> sf("qz_sf");
  hls::stream<word_t> ow("qz_ow");
  hls::stream<ap_uint<32>> sq("qz_sq");
  hls::stream<qz::UH> hd("qz_hd");
  hls::stream<word_t> dd("qz_dd");
#pragma HLS STREAM variable = xs depth = QZ_D_XS
#pragma HLS STREAM variable = xq depth = RU_D_SIDE
#pragma HLS STREAM variable = xn depth = RU_D_NORM
#pragma HLS STREAM variable = xa depth = RU_D_SIDE
#pragma HLS STREAM variable = xr depth = RU_D_SIDE
#pragma HLS STREAM variable = zn depth = RU_D_NORM
#pragma HLS STREAM variable = za depth = RU_D_SIDE
#pragma HLS STREAM variable = zr depth = RU_D_SIDE
#pragma HLS STREAM variable = xz depth = RU_D_SIDE
#pragma HLS STREAM variable = gbs depth = RU_D_GBS
#pragma HLS STREAM variable = cs depth = RU_D_CS
#pragma HLS STREAM variable = rs depth = RU_D_RS
#pragma HLS STREAM variable = am depth = QZ_D_AM
#pragma HLS STREAM variable = d depth = QZ_D_D
#pragma HLS STREAM variable = ss depth = QZ_D_SS
#pragma HLS STREAM variable = sf depth = QZ_D_SF
#pragma HLS STREAM variable = ow depth = QZ_D_OW
#pragma HLS STREAM variable = sq depth = QZ_D_SQ
#pragma HLS STREAM variable = hd depth = QZ_D_HD
#pragma HLS STREAM variable = dd depth = QZ_D_DD
#if defined(FSTREAM_URAM_REBIND) && FSTREAM_URAM_REBIND >= 2
// FSTREAM_URAM_REBIND=2: the 1024 x 128 d FIFO in 2 URAM instead of 4 RAMB36 (same depth: same deadlock model)
#pragma HLS BIND_STORAGE variable = d type = fifo impl = uram
#else
#pragma HLS BIND_STORAGE variable = d type = fifo impl = bram
#endif
#pragma HLS BIND_STORAGE variable = am type = fifo impl = lutram
#pragma HLS BIND_STORAGE variable = sq type = fifo impl = lutram
#pragma HLS BIND_STORAGE variable = ow type = fifo impl = lutram
#pragma HLS BIND_STORAGE variable = xs type = fifo impl = lutram
#pragma HLS BIND_STORAGE variable = xn type = fifo impl = lutram
#pragma HLS BIND_STORAGE variable = zn type = fifo impl = lutram
#pragma HLS BIND_STORAGE variable = cs type = fifo impl = lutram
#pragma HLS BIND_STORAGE variable = dd type = fifo impl = lutram
  RU_RUN(qz::qz_rd(xmem, p, xs));
  RU_RUN(ru_route(sel, xs, xq, xn, xa, xr));
  RU_RUN(ru_hp(hp, h, gbs, cs));
  RU_RUN(ru_norm(f, gbs, xn, zn));
  RU_RUN(ru_act(a, xa, za));
  RU_RUN(ru_rot(sel, xr, cs, rs));
  RU_RUN(ru_emit(sel, rs, zr));
  RU_RUN(ru_merge(sel, xq, zn, za, zr, xz));
  RU_RUN(qz::qz_amx(p, xz, am, d));
  RU_RUN(qz::qz_ss(p, am, ss));
  RU_RUN(qz::qz_sr(p, ss, sf));
  RU_RUN(qz::qz_qt(p, d, sf, ow, sq));
  RU_RUN(qz::qz_wb(p, ow, sq, hd, dd));
  RU_RUN(qz::qz_wr(ymem, p, hd, dd));
  RU_JOIN();
#ifndef __SYNTHESIS__
  nr::g_leftover += !xs.empty() + !xq.empty() + !xn.empty() + !xa.empty() + !xr.empty() + !zn.empty() + !za.empty() +
                !zr.empty() + !xz.empty() + !gbs.empty() + !cs.empty() + !rs.empty() + !am.empty() + !d.empty() +
                !ss.empty() + !sf.empty() + !ow.empty() + !sq.empty() + !hd.empty() + !dd.empty();
#endif
}


#if RU_HPR
// ---------------------------------------------------------------- the region with hp_reads (FSTREAM_FUSE)
// ru_df with the backbone of ru_hpr.h: reader ru_rd (qz_rd, or 8-word units over io), hq_rd1 (hp1), amx ru_amx,
// qt hq_qt (8 lanes), mg + wb (hq_mg, hq_wb). HPR off (x.on = 0): every record as in ru_df, the same bytes.
static void ru_df_h(const word_t* hp, const word_t* hp1, const word_t* xmem, word_t* ymem, const qz::RP p,
                    const uint8_t sel, const nr::FC f, const AP a, const HP h, const rh::HX x) {
#pragma HLS DATAFLOW
#pragma HLS STABLE variable = p
#pragma HLS STABLE variable = sel
#pragma HLS STABLE variable = f
#pragma HLS STABLE variable = a
#pragma HLS STABLE variable = h
#pragma HLS STABLE variable = x
  hls::stream<XT> xs("qz_xs"), xq("ru_xq"), xn("ru_xn"), xa("ru_xa"), xr("ru_xr");
  hls::stream<XT> zn("ru_zn"), za("ru_za"), zr("ru_zr"), xz("ru_xz");
  hls::stream<word_t> gbs("ru_gbs"), cs("ru_cs");
  hls::stream<RG> rs("ru_rs");
  hls::stream<rh::XT> xh0("hq_xs0"), xh1("hq_xs1");
  hls::stream<qz::AM> am("qz_am");
  hls::stream<rh::DE> d0("hq_d0"), d1("hq_d1");
  hls::stream<qz::SS> ss("qz_ss");
  hls::stream<qz::ST> sf("qz_sf");
  hls::stream<word_t> ow0("hq_ow0"), ow1("hq_ow1"), owm("hq_owm");
  hls::stream<word_t> rq[8];
  hls::stream<ap_uint<32>> sq("qz_sq");
  hls::stream<qz::UH> hd("qz_hd");
  hls::stream<word_t> dd("qz_dd");
#pragma HLS STREAM variable = xs depth = QZ_D_XS
#pragma HLS STREAM variable = xq depth = RU_D_SIDE
#pragma HLS STREAM variable = xn depth = RU_D_NORM
#pragma HLS STREAM variable = xa depth = RU_D_SIDE
#pragma HLS STREAM variable = xr depth = RU_D_SIDE
#pragma HLS STREAM variable = zn depth = RU_D_NORM
#pragma HLS STREAM variable = za depth = RU_D_SIDE
#pragma HLS STREAM variable = zr depth = RU_D_SIDE
#pragma HLS STREAM variable = xz depth = RU_D_SIDE
#pragma HLS STREAM variable = gbs depth = RU_D_GBS
#pragma HLS STREAM variable = cs depth = RU_D_CS
#pragma HLS STREAM variable = rs depth = RU_D_RS
#pragma HLS STREAM variable = xh0 depth = HQ_D_XS
#pragma HLS STREAM variable = xh1 depth = HQ_D_XS
#pragma HLS STREAM variable = am depth = QZ_D_AM
#pragma HLS STREAM variable = d0 depth = HQ_D_D0
#pragma HLS STREAM variable = d1 depth = HQ_D_D1
#pragma HLS STREAM variable = ss depth = QZ_D_SS
#pragma HLS STREAM variable = sf depth = QZ_D_SF
#pragma HLS STREAM variable = ow0 depth = HQ_D_OW
#pragma HLS STREAM variable = ow1 depth = HQ_D_OW
#pragma HLS STREAM variable = owm depth = HQ_D_OM
#pragma HLS STREAM variable = rq depth = HQ_D_RQ
#pragma HLS STREAM variable = sq depth = QZ_D_SQ
#pragma HLS STREAM variable = hd depth = QZ_D_HD
#pragma HLS STREAM variable = dd depth = QZ_D_DD
#pragma HLS BIND_STORAGE variable = d0 type = fifo impl = bram
#pragma HLS BIND_STORAGE variable = d1 type = fifo impl = bram
#pragma HLS BIND_STORAGE variable = am type = fifo impl = lutram
#pragma HLS BIND_STORAGE variable = sq type = fifo impl = lutram
#pragma HLS BIND_STORAGE variable = ow0 type = fifo impl = lutram
#pragma HLS BIND_STORAGE variable = ow1 type = fifo impl = lutram
#pragma HLS BIND_STORAGE variable = owm type = fifo impl = srl
#pragma HLS BIND_STORAGE variable = rq type = fifo impl = srl
#pragma HLS BIND_STORAGE variable = xs type = fifo impl = lutram
#pragma HLS BIND_STORAGE variable = xh0 type = fifo impl = lutram
#pragma HLS BIND_STORAGE variable = xh1 type = fifo impl = lutram
#pragma HLS BIND_STORAGE variable = xn type = fifo impl = lutram
#pragma HLS BIND_STORAGE variable = zn type = fifo impl = lutram
#pragma HLS BIND_STORAGE variable = cs type = fifo impl = lutram
#pragma HLS BIND_STORAGE variable = dd type = fifo impl = lutram
  RU_RUN(rh::ru_rd(xmem, p, x, xs, xh0));
  RU_RUN(rh::hq_rd1(hp1, p, x, xh1));
  RU_RUN(ru_route(sel, xs, xq, xn, xa, xr));
  RU_RUN(ru_hp(hp, h, gbs, cs));
  RU_RUN(ru_norm(f, gbs, xn, zn));
  RU_RUN(ru_act(a, xa, za));
  RU_RUN(ru_rot(sel, xr, cs, rs));
  RU_RUN(ru_emit(sel, rs, zr));
  RU_RUN(ru_merge(sel, xq, zn, za, zr, xz));
  RU_RUN(rh::ru_amx(p, x, xz, xh0, xh1, am, d0, d1));
  RU_RUN(qz::qz_ss(p, am, ss));
  RU_RUN(qz::qz_sr(p, ss, sf));
  RU_RUN(rh::hq_qt(p, x, d0, d1, sf, ow0, ow1, sq));
  RU_RUN(rh::hq_mg(p, x, ow0, ow1, owm, rq));
  RU_RUN(rh::hq_wb(p, owm, rq, sq, hd, dd));
  RU_RUN(qz::qz_wr(ymem, p, hd, dd));
  RU_JOIN();
#ifndef __SYNTHESIS__
  bool rqe = true;
  for (int q = 0; q < 8; q++) rqe = rqe && rq[q].empty();
  nr::g_leftover += !xs.empty() + !xq.empty() + !xn.empty() + !xa.empty() + !xr.empty() + !zn.empty() + !za.empty() +
                    !zr.empty() + !xz.empty() + !gbs.empty() + !cs.empty() + !rs.empty() + !xh0.empty() +
                    !xh1.empty() + !am.empty() + !d0.empty() + !d1.empty() + !ss.empty() + !sf.empty() +
                    !ow0.empty() + !ow1.empty() + !owm.empty() + !rqe + !sq.empty() + !hd.empty() + !dd.empty();
#endif
}
#endif

// ---------------------------------------------------------------- the mode function
// The command's checks and plan (every field the region reads), computed from the record in one clock and passed
// through a register (ru_plan_reg) before anything is decided on them: the branch and every register that holds the
// plan then load from registers, not from the walker's command fields through the compare chains (timing round 2,
// R1). r is the code row_mode returns: the replaced mode's check, else row_plan's.
struct Plan {
  uint32_t r;
  qz::RP p;
  uint8_t sel;
  nr::FC f;
  AP a;
  HP h;
#if RU_HPR
  rh::HX x;
#endif
};
#if RU_HPR
static inline Plan ru_plan(const ctr::Cmd& c, uint32_t hpr) {
#else
static inline Plan ru_plan(const ctr::Cmd& c) {
#endif
#pragma HLS INLINE
  const uint32_t op = c.op;
  const bool qout = (c.flags & ctr::F_QOUT) != 0;
  const bool norm = op == ctr::OP_NORM, act = op == ctr::OP_GELU || op == ctr::OP_SILU_MUL, rot = op == ctr::OP_ROPE;
  const bool mul = op == ctr::OP_SILU_MUL && !(c.flags & ctr::F_NOMUL);
  uint32_t r = ctr::ME_OK;
  ctr::Cmd b = c;  // the backbone's command
  if (norm) {
    r = nr::norm_check(c);
    b.op = qout ? ctr::OP_QUANT_X : ctr::OP_COPY;  // nr::norm_backbone_cmd
  } else if (act) {
    r = gs::act_check(c);
    b.op = qout ? ctr::OP_QUANT_X : ctr::OP_COPY;
    b.p[ctr::P_SEG] = 0;  // act_mode has rows (p1 = 64 with K = 64 is the same layout)
  } else if (rot) {
    r = rope::rope_check(c);
    b.op = (c.flags & ctr::F_KW) ? ctr::OP_QUANT_W : qout ? ctr::OP_QUANT_X : ctr::OP_COPY;  // p1 = 64: KW, KXS, KCS
  }
  Plan o;
  // QUANT / COPY: ME_DIMS for an opcode of another unit; the others always pass. Computed unconditionally: for a
  // command that fails its check the plan is never used (row_mode returns before the region).
  const uint32_t r2 = qz::row_plan(b, o.p);
  o.r = r != ctr::ME_OK ? r : r2;
  const ctr::Slot &B = c.s[ctr::SLOT_B], &E = c.s[ctr::SLOT_E];
  o.p.mul = mul;
  o.p.b = mul ? wa_t(B.addr >> 4) : wa_t(0);
  o.p.bp = mul ? wp_t(B.pitch >> 4) : wp_t(0);
  o.p.bs = mul ? wp_t(B.stride >> 4) : wp_t(0);
  o.sel = norm ? SEL_NORM : act ? SEL_ACT : rot ? SEL_ROPE : SEL_Q;
  o.f = nr::front_plan(c);  // f.on = NORM
  o.a.on = act;
  o.a.mul = mul;
  o.a.tsilu = op != ctr::OP_GELU;
  o.a.Wm1 = ap_uint<10>((c.K >> 2) - 1);
  o.h.norm = norm;
  o.h.rope = rot;
  o.h.e = wa_t(E.addr >> 4);
  o.h.nload = nr::gb_words(o.f);
  o.h.ep = wp_t(E.pitch >> 4);
  o.h.es = wp_t(E.stride >> 4);
  o.h.Nm1 = c.N - 1;
  o.h.Bm1 = c.B - 1;
  o.h.Hm1 = ap_uint<7>((c.K >> 6) - 1);
#if RU_HPR
  o.x = rh::hx_plan(op, c.K, hpr, o.p);  // x.on only for QUANT_* / COPY (o.sel == SEL_Q) with K >= 64
  if (o.x.on) o.sel = SEL_HPR;
#endif
  return o;
}
// one clock of latency, identity in C (nr::nr_reg's recipe)
static Plan ru_plan_reg(Plan x) {
#pragma HLS PIPELINE II = 1
#pragma HLS LATENCY min = 1 max = 1
#pragma HLS INLINE off
  return x;
}

// One call site (float_seq.h row_unit), INLINE off: one hardware instance. Returns ME_OK, or (nothing read or
// written) the code the replaced mode returns: nr::norm_check, gs::act_check, rope::rope_check, qz::row_plan.
#if RU_HPR
// FSTREAM_FUSE: hpr = the record's field 56 (FLD_HPR, checked by validate: 0 or HPR_A_HP1 on QUANT_* / COPY), hp1 the
// slot-A view of hp1. HPR is taken for QUANT_* / COPY with K >= 64 and hpr == HPR_A_HP1; every byte written is the
// same as with hpr = 0.
static uint32_t row_mode(const ctr::Cmd& c, uint32_t hpr, const word_t* hp, const word_t* hp1, const word_t* xmem,
                         word_t* ymem) {
#pragma HLS INLINE off
  const Plan q = ru_plan_reg(ru_plan(c, hpr));
  if (q.r != ctr::ME_OK) return q.r;
  ru_df_h(hp, hp1, xmem, ymem, q.p, q.sel, q.f, q.a, q.h, q.x);
#else
static uint32_t row_mode(const ctr::Cmd& c, const word_t* hp, const word_t* xmem, word_t* ymem) {
#pragma HLS INLINE off
  const Plan q = ru_plan_reg(ru_plan(c));
  if (q.r != ctr::ME_OK) return q.r;
  ru_df(hp, xmem, ymem, q.p, q.sel, q.f, q.a, q.h);
#endif
  QZ_WAIT();  // timing: row_mode's done is a state of its own, one clock after the region's
  return ctr::ME_OK;
}

}  // namespace ru
