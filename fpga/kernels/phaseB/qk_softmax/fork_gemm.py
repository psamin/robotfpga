"""gemm_qks.h = the integrator's GEMM unit (snap/hls/gemm_contract.h) with the QK_SOFTMAX path, as anchored edits
that must each match once (a moved base fails loudly; to rebase: refresh snap/, run this, run the tests).

    C:\\kp\\lerobot-venv\\Scripts\\python.exe fpga\\kernels\\phaseB\\qk_softmax\\fork_gemm.py
"""

from __future__ import annotations

import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent


def fork(t: str) -> str:
    def rep(old: str, new: str, what: str) -> None:
        nonlocal t
        n = t.count(old)
        if n != 1:
            raise SystemExit(f"fork_gemm: {what}: anchor found {n} times:\n{old}")
        t = t.replace(old, new)

    # ---- header + includes
    rep("#pragma once\n#include \"int16_linear.h\"\n#include \"../kernels/contract.h\"\n",
        "//\n"
        "// OP_QK_SOFTMAX (phase B, fpga/kernels/phaseB/qk_softmax): the same region runs Q.K^T and the softmax of an\n"
        "// attention item as one command. Slots A, B as the GEMM; G = s_tok, H = s_row (the GEMM's F, E); C, D, E, F as\n"
        "// SOFTMAX (P rows, rank_q, rank_k, P scales). The extra processes (qks_tail.h):\n"
        "//   load_io     + rs: rank_k (once per item) and rank_q (per tile, beside s_tok(t)), F_MASK only\n"
        "//   dequant_ep  writes ss instead of ys (same arithmetic; no bias / D / activation)\n"
        "//   sbuf        ss -> score buffer (2 tiles, URAM) + row max + visibility -> sxs / smx, a tile at a time\n"
        "//   smx::compute, smx::divider   the SOFTMAX unit's own processes (softmax_core.h, unchanged)\n"
        "//   store       eq / rq -> P rows + scale vector (the SOFTMAX writer's pattern) instead of Y\n"
        "// A GEMM command runs the tail processes with zero iterations and a QK_SOFTMAX command never touches ys.\n"
        "#pragma once\n#include \"int16_linear.h\"\n#include \"../kernels/contract.h\"\n#include \"contract_qks.h\"\n",
        "includes")
    rep("#include \"../kernels/phaseB/emit_act/emit_act.h\"\n",
        "#include \"../kernels/phaseB/emit_act/emit_act.h\"\n#include \"qks_tail.h\"\n", "include qks_tail")
    # ---- Item
    rep("  int st_full, st_last;     // store iterations of a tile: groups * valid rows\n};\n",
        "  int st_full, st_last;     // store iterations of a tile: groups * valid rows\n"
        "  bool qks, mask;           // OP_QK_SOFTMAX, F_MASK\n"
        "  uint64_t qa, ka;          // rank_q, rank_k byte addresses (F_MASK)\n};\n", "Item")
    # ---- load_io: the rank stream
    rep("template <class W>\nstatic void load_io(const W* io, const Item it, Fifo16<IoWord>& xr, Fifo16<IoWord>& stok_s, "
        "Fifo16<IoWord>& srow_s,\n                    Fifo16<IoWord>& bias_s, Fifo16<IoWord>& ds) {\n",
        "// OP_QK_SOFTMAX with F_MASK: tile t's rank_q words (the same word range as its s_tok words: pad4(N) int32 per\n"
        "// item), then zeros up to SW words; one burst\n"
        "template <class W>\n"
        "static inline void rq_tile(const W* io, uint64_t qbase, uint64_t fw, uint64_t f_words, Fifo16<IoWord>& rs) {\n"
        "#pragma HLS INLINE\n"
        "  const uint64_t left = f_words - fw;\n"
        "  const int nrd = left < (uint64_t)SW ? (int)left : SW;\n"
        "rq_rd:\n"
        "  for (int w = 0; w < nrd; w++) {\n"
        "#pragma HLS PIPELINE II = 1\n"
        "#pragma HLS LOOP_TRIPCOUNT min = 1 max = 16\n"
        "    rs.write(to_io(io[qbase + fw + w]));\n"
        "  }\n"
        "rq_pad:\n"
        "  for (int w = nrd; w < SW; w++) {\n"
        "#pragma HLS PIPELINE II = 1\n"
        "#pragma HLS LOOP_TRIPCOUNT min = 0 max = 15\n"
        "    rs.write(zero_word());\n"
        "  }\n"
        "}\n"
        "template <class W>\nstatic void load_io(const W* io, const Item it, Fifo16<IoWord>& xr, Fifo16<IoWord>& stok_s, "
        "Fifo16<IoWord>& srow_s,\n                    Fifo16<IoWord>& bias_s, Fifo16<IoWord>& ds, Fifo16<IoWord>& rs) {\n",
        "load_io signature")
    rep("      bias_s.write(to_io(io[(it.ga >> 4) + i]));\n    }\n  }\n",
        "      bias_s.write(to_io(io[(it.ga >> 4) + i]));\n    }\n  }\n"
        "  // QK_SOFTMAX + F_MASK: rank_k (L / 4 words) and rank_q of tile 0 for sbuf (one more consumer; it reads them\n"
        "  // before the first score of the item / of the tile, so the order rule above holds)\n"
        "  if (it.mask) {\n"
        "  load_rk:\n"
        "    for (int i = 0; i < G * (LANES / F4); i++) {\n"
        "#pragma HLS PIPELINE II = 1\n"
        "#pragma HLS LOOP_TRIPCOUNT min = 8 max = 64\n"
        "      rs.write(to_io(io[(it.ka >> 4) + i]));\n"
        "    }\n"
        "    rq_tile(io, it.qa >> 4, 0, f_words, rs);\n"
        "  }\n", "load_io ranks")
    rep("    if (t > 0) stok_tile(io, fbase, fw, f_words, stok_s);\n",
        "    if (t > 0) stok_tile(io, fbase, fw, f_words, stok_s);\n"
        "    if (t > 0 && it.mask) rq_tile(io, it.qa >> 4, fw, f_words, rs);\n", "load_io rank_q(t)")
    # ---- dequant_ep
    rep("                       Fifo16<EWord>& es, Fifo16<IoWord>& ds, Fifo16<IoWord>& ys, const Item it) {\n",
        "                       Fifo16<EWord>& es, Fifo16<IoWord>& ds, Fifo16<IoWord>& ys, Fifo16<IoWord>& ss,\n"
        "                       const Item it) {\n", "dequant_ep signature")
    rep("      if (valid && (!am || (h1 && (!mul || uph)))) ys.write(o);\n",
        "      if (valid && (!am || (h1 && (!mul || uph)))) {\n"
        "        if (it.qks)\n"
        "          ss.write(o);  // QK_SOFTMAX: the scores stay on chip (sbuf); P_ACT is 0 (validate)\n"
        "        else\n"
        "          ys.write(o);\n"
        "      }\n", "dequant_ep ss")
    # ---- store
    rep("template <class W>\nstatic void store(Fifo16<IoWord>& ys, W* io, const Item it) {\n  if (it.yu != YU) {\n",
        "template <class W>\nstatic void store(Fifo16<IoWord>& ys, smx::QStream& eq, smx::RStream& rq, W* io, const Item it,\n"
        "                  const smx::Params sp) {\n"
        "  if (it.qks) {  // QK_SOFTMAX: P rows + scales, the same io write port\n"
        "    qks::store_p(eq, rq, io, sp);\n"
        "  } else if (it.yu != YU) {\n", "store")
    # ---- gemm_item
    rep("static void gemm_item(const WP* w0, const WP* w1, const WP* w2, const WP* w3, const W* xmem, W* ymem, const Item it) {\n"
        "#pragma HLS INLINE off\n#pragma HLS DATAFLOW\n"
        "  Fifo16<WPort> s0, s1, s2, s3;\n  Fifo16<IoWord> xr, xs, srow_s, stok_s, bias_s, ds, ys;\n  Fifo16<EWord> es;\n",
        "static void gemm_item(const WP* w0, const WP* w1, const WP* w2, const WP* w3, const W* xmem, W* ymem, const Item it,\n"
        "                      const qks::Tail tl, const smx::Params sp) {\n"
        "#pragma HLS INLINE off\n#pragma HLS DATAFLOW\n"
        "  Fifo16<WPort> s0, s1, s2, s3;\n  Fifo16<IoWord> xr, xs, srow_s, stok_s, bias_s, ds, ys;\n  Fifo16<EWord> es;\n"
        "  Fifo16<IoWord> ss, rs;  // QK_SOFTMAX: scores dequant_ep -> sbuf, ranks load_io -> sbuf\n"
        "  smx::XStream sxs(\"qks_sxs\");\n  smx::MStream smx_s(\"qks_smx\");\n  smx::QStream eq(\"qks_eq\");\n"
        "  smx::SStream sq(\"qks_sq\");\n  smx::RStream rq(\"qks_rq\");\n"
        "#pragma HLS STREAM variable = ss depth = 32\n#pragma HLS STREAM variable = rs depth = 32\n"
        "#pragma HLS BIND_STORAGE variable = ss type = fifo impl = srl\n"
        "#pragma HLS BIND_STORAGE variable = rs type = fifo impl = srl\n"
        "#pragma HLS STREAM variable = sxs depth = smx::XS_DEPTH\n"
        "#pragma HLS BIND_STORAGE variable = sxs type = fifo impl = lutram\n"
        "#pragma HLS STREAM variable = smx_s depth = smx::MX_DEPTH\n"
        "#pragma HLS STREAM variable = eq depth = smx::EQ_DEPTH\n"
        "#pragma HLS BIND_STORAGE variable = eq type = fifo impl = srl\n"
        "#pragma HLS STREAM variable = sq depth = smx::SQ_DEPTH\n"
        "#pragma HLS STREAM variable = rq depth = smx::RQ_DEPTH\n"
        "#pragma HLS BIND_STORAGE variable = rq type = fifo impl = lutram\n", "gemm_item streams")
    rep("  load_io(xmem, it, xr, stok_s, srow_s, bias_s, ds);\n", "  load_io(xmem, it, xr, stok_s, srow_s, bias_s, ds, rs);\n",
        "gemm_item load_io")
    rep("  dequant_ep(srow_s, bias_s, stok_s, es, ds, ys, it);\n  store(ys, ymem, it);\n",
        "  dequant_ep(srow_s, bias_s, stok_s, es, ds, ys, ss, it);\n"
        "  qks::sbuf(ss, rs, sxs, smx_s, tl);\n"
        "  smx::compute(sxs, smx_s, eq, sq, sp);  // sp.B = 0 for a GEMM command: no iteration\n"
        "  qks::divider_if(sq, rq, tl);\n"
        "  store(ys, eq, rq, ymem, it, sp);\n", "gemm_item processes")
    # ---- plan_item / next_item
    rep("  it.ea = E.addr;\n  it.fa = F.addr;\n  it.ga = G.addr;\n",
        "  const ctr::Slot& H = c.s[ctr::SLOT_H];\n"
        "  it.qks = c.op == ctr::OP_QK_SOFTMAX;\n"
        "  it.ea = it.qks ? H.addr : E.addr;  // s_row: QK_SOFTMAX slot H\n"
        "  it.fa = it.qks ? G.addr : F.addr;  // s_tok: QK_SOFTMAX slot G\n"
        "  it.ga = G.addr;\n"
        "  it.mask = it.qks && (c.flags & ctr::F_MASK) != 0;\n"
        "  it.qa = D.addr;\n"
        "  it.ka = E.addr;\n"
        "  if (it.qks) it.addd = false;  // slot D is rank_q; F_BIAS / F_ACC / F_ADD_D and P_ACT are 0 (validate)\n",
        "plan_item")
    rep("  it.ea += E.stride;\n  it.fa += F.stride;\n  it.ga += G.stride;\n}\n",
        "  const ctr::Slot& H = c.s[ctr::SLOT_H];\n"
        "  it.ea += it.qks ? H.stride : E.stride;\n"
        "  it.fa += it.qks ? G.stride : F.stride;\n"
        "  it.ga += G.stride;\n"
        "  it.qa += D.stride;\n"
        "  it.ka += E.stride;\n"
        "}\n\n"
        "// QK_SOFTMAX: the softmax side of the command (smx::Params as smx::make_params builds it for one item, B = 0 for\n"
        "// a GEMM command so smx::compute runs no iteration); next_smx moves it to the next item (no multiply)\n"
        "static inline qks::Tail plan_tail(const Item& it, const ctr::Cmd& c) {\n"
        "#pragma HLS INLINE\n"
        "  qks::Tail tl;\n  tl.on = it.qks;\n  tl.mask = it.mask;\n  tl.N = it.N;\n  tl.G = it.groups;\n"
        "  tl.ntiles = it.ntiles;\n  tl.W = (int)(c.M >> 2);\n  return tl;\n}\n"
        "static inline smx::Params plan_smx(const ctr::Cmd& c, bool qks_on) {\n"
        "#pragma HLS INLINE\n"
        "  smx::Params p;\n"
        "  const ctr::Slot &Cs = c.s[ctr::SLOT_C], &F = c.s[ctr::SLOT_F];\n"
        "  const uint32_t np = c.p[ctr::P_NP] ? c.p[ctr::P_NP] : c.N;\n"
        "  p.B = qks_on ? 1 : 0;\n  p.N = c.N;\n  p.NP = np;\n  p.NP4 = (np + 3) & ~3u;\n  p.W = c.M >> 2;\n"
        "  p.W2 = c.M >> 3;\n  p.mask = (c.flags & ctr::F_MASK) != 0;\n"
        "  ap_int<10> ec;\n  smx::c_params(c.p[ctr::P_EPS], p.mc, ec);\n"
        "  p.kc = (ap_int<11>)153 - (ap_int<11>)ec;\n"
        "  p.a = 0;\n  p.d = 0;\n  p.e = 0;\n"
        "  p.c = (smx::WAddr)(Cs.addr >> 4);\n  p.f = (smx::WAddr)(F.addr >> 4);\n"
        "  p.ap = 0;\n  p.cp = Cs.pitch >> 4;\n  p.as = 0;\n  p.cs = 0;\n  p.ds = 0;\n  p.es = 0;\n  p.fs = 0;\n"
        "  p.a_contig = false;\n  p.c_contig = p.cp == p.W2;\n  return p;\n}\n"
        "static inline void next_smx(const ctr::Cmd& c, smx::Params& p) {\n"
        "#pragma HLS INLINE\n"
        "  p.c += (smx::WAddr)(c.s[ctr::SLOT_C].stride >> 4);\n"
        "  p.f += (smx::WAddr)(c.s[ctr::SLOT_F].stride >> 4);\n}\n", "next_item + plan_tail / plan_smx")
    # ---- gemm_unit
    rep("  Item it = plan_item(c);\nitems:\n", "  Item it = plan_item(c);\n  const qks::Tail tl = plan_tail(it, c);\n"
        "  smx::Params sp = plan_smx(c, it.qks);\nitems:\n", "gemm_unit plan")
    rep("    gemm_item(hp0, hp1, hp2, hp3, io_rd, io_wr, it);\n    next_item(c, it);\n",
        "    gemm_item(hp0, hp1, hp2, hp3, io_rd, io_wr, it, tl, sp);\n    next_item(c, it);\n    next_smx(c, sp);\n",
        "gemm_unit loop")
    return t


def main() -> int:
    base = (HERE / "snap" / "hls" / "gemm_contract.h").read_text(encoding="utf-8")
    (HERE / "gemm_qks.h").write_text(fork(base), encoding="utf-8", newline="\n")
    print("wrote gemm_qks.h from snap/hls/gemm_contract.h")
    return 0


if __name__ == "__main__":
    sys.exit(main())
