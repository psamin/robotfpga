"""Write patches/hp_reads.patch: the integration of hp_reads as unified diffs against the current files.

Copies fpga/hls/float_seq.h, fpga/hls/run_float_hls.tcl, fpga/kernels/contract.{h,py}, contract_plan.py and
sequencer/seq_core.h into build/patch/{a,b}, edits the b copies (the edits below) and diffs them. The source files
themselves are not touched (they belong to the integrator and the contract). Every edit asserts its anchor, so a
changed upstream file makes this script fail loudly instead of writing a stale patch.

    python make_patch.py
"""

from __future__ import annotations

import shutil
import subprocess
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[3]
FILES = [
    "fpga/hls/float_seq.h",
    "fpga/hls/run_float_hls.tcl",
    "fpga/kernels/contract.h",
    "fpga/kernels/contract.py",
    "fpga/kernels/contract_plan.py",
    "fpga/kernels/sequencer/seq_core.h",
]


def sub(path: Path, old: str, new: str) -> None:
    with open(path, newline="") as f:
        raw = f.read()
    crlf = chr(13) + chr(10)
    nl = crlf if crlf in raw else chr(10)  # keep the file's line ends (Windows checkouts may have CRLF)
    s = raw.replace(crlf, chr(10))
    assert s.count(old) == 1, f"{path}: anchor found {s.count(old)} times: {old[:70]!r}"
    with open(path, "w", newline="") as f:
        f.write(s.replace(old, new).replace(chr(10), nl))


def sub_line_after(path: Path, prefix: str, line: str) -> None:
    """Insert line after the one line that starts with prefix (the rest of that line may change upstream)."""
    with open(path, newline="") as f:
        raw = f.read()
    crlf = chr(13) + chr(10)
    nl = crlf if crlf in raw else chr(10)
    lines = raw.replace(crlf, chr(10)).split(chr(10))
    hits = [i for i, x in enumerate(lines) if x.startswith(prefix)]
    assert len(hits) == 1, f"{path}: {len(hits)} lines start with {prefix!r}"
    lines.insert(hits[0] + 1, line)
    with open(path, "w", newline="") as f:
        f.write(nl.join(lines))


def edit(b: Path, row: bool) -> None:
    h = b / "fpga/kernels/contract.h"
    sub(h, "constexpr uint32_t RSV_BASE = 56;    // fields 56..62: 0\nconstexpr uint32_t NRSV = 7;",
        "constexpr uint32_t FLD_HPR = 56;     // hp_reads: slot A ports besides io (HPR_*); 0 = io only\n"
        "constexpr uint32_t RSV_BASE = 57;    // fields 57..62: 0\nconstexpr uint32_t NRSV = 6;")
    sub(h, "// ---------------------------------------------------------------- registers",
        "// FLD_HPR (phase B, fpga/kernels/phaseB/hp_reads): [3:0] slot A ports read besides io, bit p = hp<p>;\n"
        "// [7:4] slot B ports (reserved, 0); [31:8] 0. This build: 0 or HPR_A_HP1 on QUANT_X / QUANT_W / QUANT_WT /\n"
        "// COPY / SOFTMAX. 8-word units of slot A alternate: unit 2v over io, 2v + 1 over hp1. The bytes written do\n"
        "// not depend on it (a 1.0 bitstream ignores the field: decode never copied it).\n"
        "constexpr uint32_t HPR_PORT = 1;\n"
        "constexpr uint32_t HPR_A_HP1 = 1 << HPR_PORT;\n\n"
        "// ---------------------------------------------------------------- registers")
    sub(h, "  uint32_t p[NPARAMS];\n};", "  uint32_t p[NPARAMS];\n  uint32_t hpr;  // FLD_HPR\n};")
    sub(h, "  for (uint32_t i = 0; i < NPARAMS; i++) f[PARAM_BASE + i] = c.p[i];\n  f[CHECK_FIELD] = rec_check(f);",
        "  for (uint32_t i = 0; i < NPARAMS; i++) f[PARAM_BASE + i] = c.p[i];\n  f[FLD_HPR] = c.hpr;\n"
        "  f[CHECK_FIELD] = rec_check(f);")
    sub(h, "  for (uint32_t i = 0; i < NPARAMS; i++) c.p[i] = f[PARAM_BASE + i];\n  if (!known_op(c.op)) return ST_BAD_OPCODE;",
        "  for (uint32_t i = 0; i < NPARAMS; i++) c.p[i] = f[PARAM_BASE + i];\n  c.hpr = f[FLD_HPR];\n"
        "  if (!known_op(c.op)) return ST_BAD_OPCODE;")
    sub(h, "  if (c.flags & ~allowed) return ME_FLAGS;\n",
        "  if (c.flags & ~allowed) return ME_FLAGS;\n"
        + ("  if (c.hpr != 0 && !(c.hpr == HPR_A_HP1 && (c.op == OP_QUANT_X || c.op == OP_QUANT_W || c.op == OP_QUANT_WT ||\n"
           "                                            c.op == OP_COPY || c.op == OP_SOFTMAX)))\n" if row else
           "  if (c.hpr != 0 && !(c.hpr == HPR_A_HP1 && c.op == OP_SOFTMAX))\n")
        + "    return ME_SLOT;  // hp_reads: only what this build implements (NOP / END: hpr must be 0 too)\n")

    p = b / "fpga/kernels/contract.py"
    sub(p, "    p: dict[int, int] = field(default_factory=dict)  # parameter index -> u32 value; missing = 0\n",
        "    p: dict[int, int] = field(default_factory=dict)  # parameter index -> u32 value; missing = 0\n"
        "    hpr: int = 0  # FLD_HPR (hp_reads): 0 or C.HPR_A_HP1\n")
    sub(p, "    for i, v in c.p.items():\n        f[C.PARAM_BASE + i] = v & U32\n",
        "    for i, v in c.p.items():\n        f[C.PARAM_BASE + i] = v & U32\n    f[C.FLD_HPR] = c.hpr & U32\n")
    sub(p, "        {i: f[C.PARAM_BASE + i] for i in range(C.NPARAMS) if f[C.PARAM_BASE + i]},\n    )",
        "        {i: f[C.PARAM_BASE + i] for i in range(C.NPARAMS) if f[C.PARAM_BASE + i]},\n"
        "        hpr=f[C.FLD_HPR],\n    )")
    sub(p, "    if c.flags & C.F_RETIRED:\n        return C.ME_FLAGS\n",
        "    if c.flags & C.F_RETIRED:\n        return C.ME_FLAGS\n"
        "    if c.hpr and not (\n"
        + ("        c.hpr == C.HPR_A_HP1 and c.op in (C.OP_QUANT_X, C.OP_QUANT_W, C.OP_QUANT_WT, C.OP_COPY, C.OP_SOFTMAX)\n"
           if row else "        c.hpr == C.HPR_A_HP1 and c.op == C.OP_SOFTMAX\n")
        + "    ):\n"
        "        return C.ME_SLOT\n")

    cp = b / "fpga/kernels/contract_plan.py"
    sub(cp, '    def add(self, c: Cmd, note: str) -> None:\n        c.note = f"{self.phase}:{note}"\n',
        '    def add(self, c: Cmd, note: str) -> None:\n        c.note = f"{self.phase}:{note}"\n'
        '        if OPT["hpr"] and (\n'
        + ("            (c.op in (C.OP_QUANT_X, C.OP_QUANT_W, C.OP_QUANT_WT) and c.K >= 64)\n"
           "            or (c.op == C.OP_SOFTMAX and c.K % 64 == 0)\n" if row else
           "            c.op == C.OP_SOFTMAX and c.K % 64 == 0\n")
        + "        ):\n"
        "            c.hpr = C.HPR_A_HP1  # hp_reads: slot A over io + hp1 (fpga/kernels/phaseB/hp_reads)\n")
    sub(cp, '    "item_fixed": None,\n', '    "item_fixed": None,\n    "hpr": False,  # --hpr (hp_reads)\n')
    sub(cp, '    ap.add_argument("--item-overhead", type=int, help="clocks per extra GEMM item (default: a full call)")\n',
        '    ap.add_argument("--item-overhead", type=int, help="clocks per extra GEMM item (default: a full call)")\n'
        '    ap.add_argument("--hpr", action="store_true", help="FLD_HPR (hp_reads) on QUANT_* (K >= 64) and SOFTMAX")\n')
    sub_line_after(cp, '    OPT["nbx"], OPT["item_fixed"]', '    OPT["hpr"] = a.hpr')

    s = b / "fpga/kernels/sequencer/seq_core.h"
    sub(s, "  for (uint32_t i = 0; i < NPARAMS; i++) {\n#pragma HLS UNROLL\n    c.p[i] = fld(rec, PARAM_BASE + i);\n  }\n",
        "  for (uint32_t i = 0; i < NPARAMS; i++) {\n#pragma HLS UNROLL\n    c.p[i] = fld(rec, PARAM_BASE + i);\n  }\n"
        "  c.hpr = fld(rec, FLD_HPR);\n")
    sub(s, "    for (uint32_t i = 0; i < ctr::NPARAMS; i++) ok = ok && r.p[i] == hw.p[i];\n",
        "    for (uint32_t i = 0; i < ctr::NPARAMS; i++) ok = ok && r.p[i] == hw.p[i];\n    ok = ok && r.hpr == hw.hpr;\n")

    q = b / "fpga/hls/float_seq.h"
    if not row:
        # the shared row unit (ru::row_mode, quantize/row_unit.h) replaced qz::row_mode: the softmax part only; the
        # row-unit part is the port of INTEGRATION.md 6.1
        sub(q, '#include "../kernels/softmax/softmax_core.h"\n',
            '#include "../kernels/phaseB/hp_reads/hpr_softmax.h"  // includes softmax_core.h (hp_reads)\n')
        sub(q, "  static uint32_t softmax(const ctr::Cmd& c, const WP*, const WP*, const WP*, const WP*, const WW* io_rd, WW* io_wr) {\n"
            "#pragma HLS INLINE\n    return smx::softmax_mode(c, kw(io_rd), kw(io_wr));",
            "  static uint32_t softmax(const ctr::Cmd& c, const WP*, const WP* hp1, const WP*, const WP*, const WW* io_rd,\n"
            "                          WW* io_wr) {\n#pragma HLS INLINE\n"
            "    return hps::softmax_mode_hpr(c, c.hpr, kw(hp1), kw(io_rd), kw(io_wr));  // hp_reads")
        sub(q, "//   io         xmem = every activation read (records, X, scales, rows), ymem = every write\n",
            "//   io         xmem = every activation read (records, X, scales, rows), ymem = every write\n"
            "//   hp1        also the odd 8-word units of the score rows of SOFTMAX records with FLD_HPR set (hp_reads)\n")
        return
    sub(q, '#include "../kernels/sequencer/seq_core.h"\n#include "../kernels/quantize/quant_mode.h"\n',
        '#include "../kernels/sequencer/seq_core.h"\n'
        '#include "../kernels/phaseB/hp_reads/hpr_quant.h"    // includes quant_mode.h (QZ_SC_ENGINES = 4)\n'
        '#include "../kernels/phaseB/hp_reads/hpr_softmax.h"  // includes softmax_core.h\n')
    sub(q, '#include "../kernels/softmax/softmax_core.h"\n', "")
    sub(q, "static uint32_t row_unit(const ctr::Cmd& c, const WP* hp0, const W* io_rd, W* io_wr) {",
        "static uint32_t row_unit(const ctr::Cmd& c, const WP* hp0, const WP* hp1, const W* io_rd, W* io_wr) {")
    sub(q, "    default:  // QUANT_X, QUANT_W, QUANT_WT, COPY\n      r = qz::row_mode(c, kw(io_rd), kw(io_wr));",
        "    default:  // QUANT_X, QUANT_W, QUANT_WT, COPY: slot A over io + hp1 when c.hpr says so (hp_reads)\n"
        "      r = hpq::row_mode_hpr(c, c.hpr, kw(hp1), kw(io_rd), kw(io_wr));")
    sub(q, "  static uint32_t row(const ctr::Cmd& c, const WP* hp0, const WP*, const WP*, const WP*, const WW* io_rd, WW* io_wr) {\n"
        "#pragma HLS INLINE\n    return row_unit(c, hp0, io_rd, io_wr);",
        "  static uint32_t row(const ctr::Cmd& c, const WP* hp0, const WP* hp1, const WP*, const WP*, const WW* io_rd,\n"
        "                      WW* io_wr) {\n#pragma HLS INLINE\n    return row_unit(c, hp0, hp1, io_rd, io_wr);")
    sub(q, "  static uint32_t softmax(const ctr::Cmd& c, const WP*, const WP*, const WP*, const WP*, const WW* io_rd, WW* io_wr) {\n"
        "#pragma HLS INLINE\n    return smx::softmax_mode(c, kw(io_rd), kw(io_wr));",
        "  static uint32_t softmax(const ctr::Cmd& c, const WP*, const WP* hp1, const WP*, const WP*, const WW* io_rd,\n"
        "                          WW* io_wr) {\n#pragma HLS INLINE\n"
        "    return hps::softmax_mode_hpr(c, c.hpr, kw(hp1), kw(io_rd), kw(io_wr));")
    sub(q, "//   io         xmem = every activation read (records, X, scales, rows), ymem = every write\n",
        "//   io         xmem = every activation read (records, X, scales, rows), ymem = every write\n"
        "//   hp1        also the odd 8-word units of slot A of QUANT_* / COPY / SOFTMAX records with FLD_HPR set\n")

    t = b / "fpga/hls/run_float_hls.tcl"
    sub(t, 'append cflags " -DFSTREAM_SEQ=1 -DGS_NSB=10 -I$here/../kernels -I$here/../kernels/quantize"',
        'append cflags " -DFSTREAM_SEQ=1 -DGS_NSB=10 -DQZ_SC_ENGINES=4 -I$here/../kernels -I$here/../kernels/quantize"')


def main() -> int:
    work = HERE / "build" / "patch"
    shutil.rmtree(work, ignore_errors=True)
    for side in ("a", "b"):
        for f in FILES:
            dst = work / side / f
            dst.parent.mkdir(parents=True, exist_ok=True)
            shutil.copyfile(ROOT / f, dst)
    seq = (ROOT / "fpga/hls/float_seq.h").read_text()
    row = "qz::row_mode(c, kw(io_rd), kw(io_wr))" in seq
    edit(work / "b", row)
    print("float_seq.h:", "qz::row_mode -> row unit + softmax parts" if row else
          "ru::row_mode -> softmax part only (the row unit needs the port of INTEGRATION.md 6.1)")
    out = []
    for f in FILES:
        r = subprocess.run(["diff", "-u", f"a/{f}", f"b/{f}"], cwd=work, capture_output=True, text=True)
        out.append(r.stdout)
    (HERE / "patches").mkdir(exist_ok=True)
    dst = HERE / "patches" / "hp_reads.patch"
    dst.write_text("".join(out), newline="\n")
    print(f"wrote {dst}: {sum(o.count(chr(10) + '@@') for o in out)} hunks in {len(FILES)} files")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
