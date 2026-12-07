"""The l15 X-pitch levers of contract_plan.py (OPT["xpitch"] = {family: bytes}, XP_FAMILIES; off by default) against
the default list, without a board:

  1. off: the default list byte for byte (md5 df2b968d at 0x4000_0000, the value the board checked); on, per family:
     2,701 valid records and exactly the family's records differ (each reader GEMM and the row record that writes
     its X rows), all records at once valid too;
  2. every slot of every record of the lever list (all families + the l9 levers) lies inside the allocation it
     starts in (the GEMM's 128-byte X burst over-read included), and no moved slot of a record overlaps another
     slot of the same record (no read / write overlap inside one record);
  3. a whole-list dataflow proof over consecutive chunks (an arena runs the same list chunk after chunk): every
     16-byte word that any record reads holds the same value in both lists. A moved X read must see exactly the
     words its writer wrote in this chunk (same writer, same logical row / column); any other read must see the
     same value at the same address. So every output and the actions (x_t) are equal, and the moved scratch is
     never read by anything else. The set of differing words reaches a fixed point, so every later chunk is the
     same. Run on the default list, the split-camera list (split_start 3) and with the l9 levers on too;
  4. the golden executor (sequencer/exec_ref.py, fe="kernels") on each family's writer / reader / next record,
     first and last occurrence, one random memory image: every byte equal but the X (or S) scratch;
  5. mutants: broken lever lists (reader not moved, one layer's writer not moved, pitch mismatch, rows on live data,
     rows past the allocation, rows on the record's own input, a pitch not a multiple of 16) are each caught.

    <venv>/python -m pytest fpga/kernels/test_xpitch_levers.py -q
    <venv>/python fpga/kernels/test_xpitch_levers.py            # without pytest
"""

from __future__ import annotations

import hashlib
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
for _p in (HERE, HERE / "sequencer", HERE / "rope"):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))
import build_smolvla as BS  # noqa: E402
import contract_plan as CP  # noqa: E402
import exec_ref as X  # noqa: E402
import test_list_levers as TL  # noqa: E402
from contract import C, Cmd, Slot, encode, encode_list, pad4, validate_list  # noqa: E402

BASE = TL.BASE
DEFAULT_MD5 = "df2b968d30f4edf9903bef358c1ee465"  # contract_plan.build(0x4000_0000) (board_qos_probes.md section 6)
P8 = 8192
ALL = {f: P8 for f in CP.XP_FAMILIES}
L9 = {"pv1_addd": True, "steps_down_xpitch": P8, "lm_down_xpitch": P8}
WORD = 16


def build_rec(**opt):
    """The chunk as the runtime builds it (cmdlist.build_plan: build_smolvla.chunk_plan, which sizes QKV_s for the
    expert's 50 rows) with OPT as given, plus every allocation (lo, hi) in order."""
    allocs = []
    orig = CP.Mem.alloc

    def rec(self, nbytes: int, align: int = 64) -> int:
        a = orig(self, nbytes, align)
        allocs.append((a, a + nbytes))
        return a

    saved = dict(CP.OPT)
    CP.OPT.update(opt)
    CP.Mem.alloc = rec
    try:
        p = BS.chunk_plan(BASE, True)
    finally:
        CP.Mem.alloc = orig
        CP.OPT.clear()
        CP.OPT.update(saved)
    p.allocs = allocs
    return p


def family_records(cmds, fam: str) -> set[int]:
    """Indices of family fam's readers (GEMMs named in XP_FAMILIES) and of the record that writes each one's X rows
    (the closest earlier record of the phase whose name is a writer name)."""
    phase, writers, readers = CP.XP_FAMILIES[fam]
    out = set()
    for i, c in enumerate(cmds):
        ph, _, name = c.note.partition(":")
        if ph == phase and c.op == C.OP_GEMM and name in readers:
            j = next(j for j in range(i - 1, -1, -1) if cmds[j].note.partition(":")[2] in writers)
            out |= {i, j}
    return out


# ---------------------------------------------------------------- 1. off = default, on = only the family's records
def test_off_is_default_and_each_family_changes_only_its_records():
    assert hashlib.md5(encode_list(TL.build().cmds)).hexdigest() == DEFAULT_MD5
    assert hashlib.md5(encode_list(TL.build(xpitch={}).cmds)).hexdigest() == DEFAULT_MD5
    d0 = build_rec()
    base = encode_list(d0.cmds)
    assert encode_list(build_rec(xpitch={}).cmds) == base
    assert encode_list(build_rec(xpitch={f: 0 for f in CP.XP_FAMILIES}).cmds) == base
    for fam in CP.XP_FAMILIES:
        new = build_rec(xpitch={fam: P8})
        assert len(new.cmds) == len(d0.cmds) == 2701 and not validate_list(new.cmds), fam
        assert [(a, b) for a, b in new.allocs] == [(a, b) for a, b in d0.allocs], fam  # same allocations
        diff = {i for i, (o, n) in enumerate(zip(d0.cmds, new.cmds, strict=True)) if encode(o) != encode(n)}
        want = family_records(d0.cmds, fam)
        assert diff == want and diff, (fam, sorted(diff ^ want)[:8])
        for i in diff:  # only addresses / pitches move: op, flags, dims, params as before
            o, n = d0.cmds[i], new.cmds[i]
            assert (o.op, o.flags, o.M, o.K, o.N, o.B, o.p) == (n.op, n.flags, n.M, n.K, n.N, n.B, n.p), (fam, o.note)
    allon = build_rec(xpitch=ALL, **L9)
    assert len(allon.cmds) == 2701 and not validate_list(allon.cmds)
    print(f"off: md5 {DEFAULT_MD5[:8]} byte for byte; on: each of {len(CP.XP_FAMILIES)} families changes exactly its"
          " writer + reader records, same allocations; all families + l9 levers: 2,701 valid records")


# ---------------------------------------------------------------- slot word sets (contract.validate's extents)
def _ar(n: int, s: int) -> np.ndarray:
    return np.arange(n, dtype=np.int64) * s


def _words(addr: int, offs: list[np.ndarray], nbytes: int) -> np.ndarray:
    """16-byte word indices of nbytes at addr + every sum of one offset per dimension, in logical order."""
    assert addr % WORD == 0 and nbytes % WORD == 0, (hex(addr), nbytes)
    a = np.array([addr], np.int64)
    for o in offs:
        assert not (np.asarray(o) % WORD).any()
        a = (a[:, None] + np.asarray(o, np.int64)[None, :]).reshape(-1)
    return ((a[:, None] + np.arange(0, nbytes, WORD, dtype=np.int64)[None, :]) // WORD).reshape(-1)


def roles(c: Cmd, burst: bool = False) -> list[tuple[str, str, str, np.ndarray]]:
    """(role, 'r' | 'w', slot, words) of one LEAN record, reads first, in the contract's logical order (item, segment,
    port / row, word). burst: the GEMM's X rows rounded up to whole 128-byte bursts (what the engine reads)."""
    out: list[tuple[str, str, str, np.ndarray]] = []
    B, N, K, M = c.B, c.N, c.K, c.M

    def r(role, kind, slot, offs, nbytes, items=True):
        sl = c.slot(slot)
        out.append((role, kind, slot, _words(sl.addr, ([_ar(B, sl.stride)] if items else []) + offs, nbytes)))

    if c.op in (C.OP_NOP, C.OP_END):
        return out
    if c.op == C.OP_GEMM:
        R, P1, act = c.par(C.P_SEGC), c.par(C.P_SEGF), c.par(C.P_ACT)
        MO = M // 2 if act == C.EPI_SILU_MUL else M
        xb = -(-2 * K // CP.XP_BURST) * CP.XP_BURST if burst else 2 * K
        r("x", "r", "A", [_ar(N, c.slot("A").pitch)], xb)
        r("w", "r", "B", [_ar(C.ENGINE_PORTS, c.slot("B").pitch)], (M // C.ENGINE_LANES) * K * 16)
        r("srow", "r", "E", [], 4 * M)
        r("stok", "r", "F", [], 4 * pad4(N))
        if c.flags & C.F_BIAS:
            r("bias", "r", "G", [], 4 * M)
        n = np.arange(N, dtype=np.int64)
        yrows = (n // R) * P1 + (n % R) * c.slot("C").pitch if R else _ar(N, c.slot("C").pitch)
        if c.flags & C.F_ACC:  # the addend: Y itself (gemm_contract.h: it.addd = F_ACC or F_ADD_D)
            r("addend", "r", "C", [yrows], 4 * M)
        if c.flags & C.F_ADD_D:
            r("addend", "r", "D", [_ar(N, c.slot("D").pitch)], 4 * M)
        r("y", "w", "C", [yrows], 4 * MO)
        return out
    if c.op == C.OP_SOFTMAX:
        NP = c.par(C.P_NP) or N
        r("a", "r", "A", [_ar(N, c.slot("A").pitch)], 4 * K)
        if c.flags & C.F_MASK:
            r("rank_q", "r", "D", [], 4 * pad4(N))
            r("rank_k", "r", "E", [], 4 * K)
        r("c", "w", "C", [_ar(NP, c.slot("C").pitch)], 2 * K)
        r("f", "w", "F", [], 4 * pad4(NP))
        return out
    assert c.op in (C.OP_NORM, C.OP_QUANT_X, C.OP_QUANT_W, C.OP_QUANT_WT, C.OP_ROPE, C.OP_COPY, C.OP_GELU,
                    C.OP_SILU_MUL), (c.note, c.op)  # fmt: skip
    seg = C.SEG_HEAD if c.par(C.P_SEG) else K
    nseg, NP, segc, segf = K // seg, c.par(C.P_NP) or N, c.par(C.P_SEGC), c.par(C.P_SEGF)
    q = bool(c.flags & C.F_QOUT)
    kw = c.op == C.OP_QUANT_W or (c.op == C.OP_ROPE and c.flags & C.F_KW)
    r("a", "r", "A", [_ar(N, c.slot("A").pitch)], 4 * K)
    if c.op == C.OP_SILU_MUL and not c.flags & C.F_NOMUL:
        r("b", "r", "B", [_ar(N, c.slot("B").pitch)], 4 * K)
    if c.op == C.OP_NORM:
        r("gamma", "r", "E", [], (8 if c.flags & C.F_LN else 4) * K, items=False)
    if c.op == C.OP_ROPE:
        r("tab", "r", "E", [_ar(N, c.slot("E").pitch)], C.ROPE_TAB_BYTES)
    cs = c.slot("C")
    if c.op == C.OP_COPY:
        r("c", "w", "C", [_ar(N, cs.pitch)], 4 * K)
    elif kw or c.op == C.OP_QUANT_WT:
        port = (NP // C.ENGINE_LANES) * seg * 16 if kw else (seg // C.ENGINE_LANES) * NP * 16
        r("c", "w", "C", [_ar(nseg, segc), _ar(C.ENGINE_PORTS, cs.pitch)], port)
    else:
        eb = 2 if q else 4
        r("c", "w", "C", [_ar(nseg, segc), _ar(NP, cs.pitch)], (seg if nseg > 1 else K) * eb)
    if q or kw or c.op == C.OP_QUANT_WT:
        r("f", "w", "F", [_ar(nseg, segf)], 4 * pad4(seg if c.op == C.OP_QUANT_WT else NP))
    return out


# ---------------------------------------------------------------- 2. allocations + no overlap inside a record
def alloc_problems(plan, cmds=None, old_cmds=None) -> list[str]:
    """Every slot of every record inside the allocation its lowest word is in. The records that differ from
    old_cmds (the lever's) are checked with their X reads rounded up to whole 128-byte bursts."""
    cmds = cmds if cmds is not None else plan.cmds
    lo_hi = sorted(plan.allocs)
    starts = np.array([a for a, _ in lo_hi], np.int64)
    bad = []
    for i, c in enumerate(cmds):
        moved = old_cmds is not None and encode(old_cmds[i]) != encode(c)
        for role, kind, slot, w in roles(c, burst=moved):
            a0, a1 = int(w.min()) * WORD, int(w.max() + 1) * WORD
            k = int(np.searchsorted(starts, a0, "right")) - 1
            lo, hi = lo_hi[k] if k >= 0 else (0, 0)
            if not (lo <= a0 < hi and a1 <= -(-hi // WORD) * WORD):
                bad.append(f"{c.note} {slot}/{role}: 0x{a0:x}..0x{a1:x} not inside [0x{lo:x}, 0x{hi:x})")
    return bad


def overlap_problems(old_cmds, new_cmds) -> list[str]:
    bad = []
    for o, n in zip(old_cmds, new_cmds, strict=True):
        if encode(o) == encode(n):
            continue
        ro, rn = roles(o), roles(n)
        for k, (role, kind, slot, w) in enumerate(rn):
            if np.array_equal(w, ro[k][3]):
                continue  # not moved
            for k2, (role2, _, slot2, w2) in enumerate(rn):
                if k2 != k and np.intersect1d(w, w2).size:
                    bad.append(f"{n.note}: moved {slot}/{role} overlaps {slot2}/{role2}")
    return bad


def test_slots_inside_allocations_and_no_overlap():
    old, new = build_rec(), build_rec(xpitch=ALL, **L9)
    assert not alloc_problems(old), alloc_problems(old)[:5]  # the default list passes the same rule
    bad = alloc_problems(new, old_cmds=old.cmds) + overlap_problems(old.cmds, new.cmds)
    assert not bad, bad[:5]
    moved = sum(encode(o) != encode(n) for o, n in zip(old.cmds, new.cmds, strict=True))
    print(f"all families + l9 levers: {moved} changed records; every slot of all 2,701 records inside its allocation"
          " (X reads burst-rounded); no moved slot overlaps another slot of its record")


# ---------------------------------------------------------------- 3. the whole-list dataflow proof
IT_SHIFT, REC_SHIFT = 56, 42  # tag = (chunk << 56) | (record << 42) | (role << 36) | logical word


class DataflowError(AssertionError):
    pass


def dataflow(old_cmds, new_cmds, arena: tuple[int, int], max_chunks: int = 5, outputs=(), host_inputs=None) -> dict:
    """Tag every arena word with (chunk, writer record, role, logical word) in both lists; every read must find equal
    tags (moved reads: written in this chunk). Stops at the fixed point of the set of differing words. host_inputs
    [(lo, hi)]: from the second chunk on, an arena read of a word not written in this chunk must lie in one of them
    (the host's per-chunk inputs): no record consumes another chunk's scratch, whatever list ran before."""
    lo, hi = arena
    w0, n = lo // WORD, -(-(hi - lo) // WORD) + 1
    TD = -np.arange(1, n + 1, dtype=np.int64)  # the same initial memory in both runs
    TL = TD.copy()
    rid = {}
    prev = None
    reads = moved_reads = 0
    for it in range(1, max_chunks + 1):
        for i, (d, l) in enumerate(zip(old_cmds, new_cmds, strict=True)):
            rd, rl = roles(d), roles(l)
            if [(x[0], x[1], len(x[3])) for x in rd] != [(x[0], x[1], len(x[3])) for x in rl]:
                raise DataflowError(f"record {i} {d.note}: different read / write shapes")
            for (role, kind, _, wd), (_, _, _, wl) in zip(rd, rl, strict=True):
                if kind != "r":
                    continue
                ind, inl = (wd >= w0) & (wd < w0 + n), (wl >= w0) & (wl < w0 + n)
                if not (np.array_equal(ind, inl) and np.array_equal(wd[~ind], wl[~inl])):
                    raise DataflowError(f"record {i} {d.note} {role}: a read outside the arena moved")
                td, tl = TD[wd[ind] - w0], TL[wl[inl] - w0]
                if not np.array_equal(td, tl):
                    k = int(np.argmax(td != tl))
                    raise DataflowError(f"chunk {it} record {i} {l.note} reads {role}: word 0x{int(wl[inl][k]) * WORD:x} "
                                        f"differs (tags {int(td[k]):x} / {int(tl[k]):x})")  # fmt: skip
                if host_inputs is not None and it >= 2:
                    stale = (td < 0) | ((td >> IT_SHIFT) < it)
                    if stale.any():
                        a = wd[ind][stale] * WORD
                        ok = np.zeros(a.size, bool)
                        for h0, h1 in host_inputs:
                            ok |= (a >= h0) & (a < h1)
                        if not ok.all():
                            raise DataflowError(f"chunk {it} record {i} {d.note} reads {role}: word "
                                                f"0x{int(a[~ok][0]):x} from an earlier chunk")  # fmt: skip
                reads += td.size
                if not np.array_equal(wd, wl):  # a moved read: only words its writer wrote in this chunk
                    if not ((td >= 0) & ((td >> IT_SHIFT) == it)).all():
                        raise DataflowError(f"chunk {it} record {i} {l.note}: moved {role} reads words not written "
                                            "in this chunk")  # fmt: skip
                    moved_reads += td.size
            for (role, kind, _, wd), (_, _, _, wl) in zip(rd, rl, strict=True):
                if kind != "w":
                    continue
                if not (((wd >= w0) & (wd < w0 + n)).all() and ((wl >= w0) & (wl < w0 + n)).all()):
                    raise DataflowError(f"record {i} {d.note}: a write outside the arena")
                tag = (it << IT_SHIFT) | (i << REC_SHIFT) | (rid.setdefault(role, len(rid) + 1) << 36)
                TD[wd - w0] = tag + np.arange(wd.size, dtype=np.int64)
                TL[wl - w0] = tag + np.arange(wl.size, dtype=np.int64)
        for name, (a, nb) in outputs:  # what the host reads back after END (the actions)
            s = slice(a // WORD - w0, -(-(a + nb) // WORD) - w0)
            if not np.array_equal(TD[s], TL[s]):
                raise DataflowError(f"chunk {it}: output {name} differs")
        eq = TD == TL
        if prev is not None and np.array_equal(eq, prev):
            return {"chunks": it, "reads": reads, "moved_reads": moved_reads, "words_differing": int((~eq).sum())}
        prev = eq
    raise DataflowError(f"no fixed point within {max_chunks} chunks")


def _arena(plan) -> tuple[int, int]:
    lo, hi = plan.layout["regions"]["arena"]
    return lo, hi


def _outputs(plan):
    return [("x_t", (plan.layout["x_t"], CP.TQ_E * CP.A_D * 4))]


def _host_inputs(plan) -> list[tuple[int, int]]:
    """The arena allocations the host writes before every chunk (cmdlist ListRuntime._write_inputs): the patch rows +
    scales, the state row + scale, x_t (noise). The language rows are in the constants region."""
    out = []
    for note in ("vision:patch", "connector:state"):
        c = next(c for c in plan.cmds if c.note.partition("@c")[0] == note and c.op == C.OP_GEMM)
        out += [TL.alloc_of(plan, c.slot("A").addr), TL.alloc_of(plan, c.slot("F").addr)]
    return out + [TL.alloc_of(plan, plan.layout["x_t"])]


def test_dataflow_whole_list():
    old = build_rec()
    for name, opt in (("xp=8192", {"xpitch": {f: P8 for f in CP.XP_DEFAULT}}), ("xpall=8192", {"xpitch": ALL}),
                      ("xpall=8192 + l9 levers", {"xpitch": ALL} | L9)):  # fmt: skip
        new = build_rec(**opt)
        r = dataflow(old.cmds, new.cmds, _arena(old), outputs=_outputs(old), host_inputs=_host_inputs(old))
        print(f"dataflow {name}: fixed point after {r['chunks']} chunks, {r['reads']:,} word reads equal "
              f"({r['moved_reads']:,} moved X reads, all from this chunk's writer), {r['words_differing']:,} "
              "scratch words differ and are never read; nothing but the host's inputs is read across chunks")
    # the l9 levers alone pass the same proof (a cross-check of the method on the board-validated levers)
    r = dataflow(old.cmds, build_rec(**L9).cmds, _arena(old), outputs=_outputs(old))
    print(f"dataflow l9 levers alone (board-validated): fixed point after {r['chunks']} chunks")


def test_dataflow_split_start():
    old = build_rec(split_start=3)
    new = build_rec(split_start=3, xpitch=ALL, **L9)
    assert len(old.cmds) == len(new.cmds) and not validate_list(new.cmds)
    assert [(a, b) for a, b in new.allocs] == [(a, b) for a, b in old.allocs]
    assert not alloc_problems(new, old_cmds=old.cmds) and not overlap_problems(old.cmds, new.cmds)
    r = dataflow(old.cmds, new.cmds, _arena(old), outputs=_outputs(old), host_inputs=_host_inputs(old))
    print(f"dataflow split_start 3, xpall=8192 + l9 levers: {len(new.cmds)} records, fixed point after "
          f"{r['chunks']} chunks, {r['moved_reads']:,} moved X reads")


# ---------------------------------------------------------------- 4. the golden executor on each family's windows
def _compare_light(old, new, i0: int, n: int, scratch: list[tuple[int, int]], seed: int) -> int:
    """TL._compare with one memory region per touched allocation (no gap regions): every byte equal but the
    scratch allocations (the old and the new X rows)."""
    wo, wn = old.cmds[i0 : i0 + n], new.cmds[i0 : i0 + n]
    spans = sorted({TL.alloc_of(new, s.addr) for c in wo + wn for s in c.s.values() if s.addr})
    regs: list[list[int]] = []
    for a, b in spans:
        a, b = (a - 4096) & ~0xFFF, (b + 8191) & ~0xFFF
        if regs and a <= regs[-1][1]:
            regs[-1][1] = max(regs[-1][1], b)
        else:
            regs.append([a, b])
    rng = np.random.default_rng(seed)
    images = [rng.integers(-32767, 32768, (b - a) // 2, dtype=np.int16).tobytes() for a, b in regs]

    def mem():
        m = X.Memory()
        for (a, b), img in zip(regs, images, strict=True):
            m.add_region(a, b - a)
            m.write(a, img)
        return m

    m0 = mem()
    TL._fill_inputs(m0, wo, np.random.default_rng(seed + 1000))
    w = wo[0]  # the writer's FP32 input rows (A, and B of a SILU_MUL): finite values, so X is real data
    frng = np.random.default_rng(seed + 2000)
    for sn in ("A", "B") if w.op == C.OP_SILU_MUL and not w.flags & C.F_NOMUL else ("A",):
        sl = w.slot(sn)
        for b in range(w.B):
            for r in range(w.N):
                TL._f32(m0, sl.addr + b * sl.stride + r * sl.pitch, frng.normal(0, 1, w.K))
    for c in wo:  # GEMM biases and F_ACC addends (TL._fill_inputs leaves them as random bytes)
        if c.op == C.OP_GEMM and c.flags & C.F_BIAS:
            for b in range(c.B):
                TL._f32(m0, c.slot("G").addr + b * c.slot("G").stride, frng.normal(0, 1, c.M))
        if c.op == C.OP_GEMM and c.flags & C.F_ACC and not c.par(C.P_SEGC):
            y = c.slot("C")
            for b in range(c.B):
                for r in range(c.N):
                    TL._f32(m0, y.addr + b * y.stride + r * y.pitch, frng.normal(0, 1, c.M))
    images = [m0.read(a, b - a) for a, b in regs]
    outs = []
    for w in (wo, wn):
        m = mem()
        ex = X.Executor(m, fe="kernels")
        for c in w:
            assert ex.dispatch(c) == C.ME_OK, c.note
        outs.append([np.frombuffer(m.read(a, b - a), np.uint8) for a, b in regs])
        rd = w[n - 1] if w[n - 1].op == C.OP_GEMM else w[n - 2]  # the reader: its output rows are real numbers
        y = rd.slot("C")
        mo = rd.M // 2 if rd.par(C.P_ACT) == C.EPI_SILU_MUL else rd.M
        y0 = np.concatenate([np.frombuffer(m.read(y.addr + r * y.pitch, 4 * mo), np.float32) for r in range(rd.N)])
        assert np.isfinite(y0).all() and np.unique(y0).size > y0.size // 2, (rd.note, np.unique(y0).size)
    kept = changed = 0
    for (a, b), x, y, img in zip(regs, outs[0], outs[1], images, strict=True):
        keep = np.ones(b - a, bool)
        for s0, s1 in scratch:
            keep[max(s0, a) - a : max(min(s1, b) - a, 0)] = False
        assert not np.count_nonzero(x[keep] != y[keep]), (old.cmds[i0].note, hex(a))
        kept += int(keep.sum())
        changed += int(np.count_nonzero(x != np.frombuffer(img, np.uint8)))
    assert changed > 10000, changed  # the window wrote something
    return kept


def test_executor_windows():
    old = build_rec()
    total = 0
    for fam in CP.XP_FAMILIES:
        new = build_rec(xpitch={fam: P8})
        idx = sorted(family_records(old.cmds, fam))
        readers = [i for i in idx if old.cmds[i].op == C.OP_GEMM]
        for k, i in enumerate((readers[0], readers[-1])):
            j = max(x for x in idx if x < i and old.cmds[x].op != C.OP_GEMM)  # its writer
            scratch = TL.alloc_of(new, new.cmds[i].slot("A").addr)  # X, or S for vision
            assert scratch == TL.alloc_of(new, new.cmds[j].slot("C").addr)
            dense = TL.alloc_of(old, old.cmds[i].slot("A").addr)  # X
            # + the next record (it reads the reader's output), unless it needs a valid RoPE table / is END (the
            # reader's output bytes are compared either way)
            nxt = 0 if old.cmds[i + 1].op in (C.OP_ROPE, C.OP_END) else 1
            total += _compare_light(old, new, j, i - j + 1 + nxt, sorted({scratch, dense}), 101 + 7 * k)
        print(f"  {fam}: writer / reader / next, first and last: equal but the X scratch "
              f"({'S' if scratch != dense else 'X'}, {scratch[1] - scratch[0]:,} B)", flush=True)
    print(f"executor windows: {2 * len(CP.XP_FAMILIES)} windows, {total:,} bytes equal")


# ---------------------------------------------------------------- 5. mutants
def _mut(cmds, i: int, **slots) -> list[Cmd]:
    out = list(cmds)
    c = cmds[i]
    s = dict(c.s) | slots
    out[i] = Cmd(c.op, c.flags, c.tag, c.M, c.K, c.N, c.B, s, dict(c.p), c.note, c.hpr)
    return out


def _caught(old, new_plan, cmds) -> list[str]:
    if validate_list(cmds):
        return ["validate (the IP refuses the record: ST_MODE_ERROR)"]
    why = []
    if alloc_problems(new_plan, cmds, old.cmds):
        why.append("allocation")
    if overlap_problems(old.cmds, cmds):
        why.append("overlap")
    try:
        dataflow(old.cmds, cmds, _arena(old), outputs=_outputs(old))
    except DataflowError:
        why.append("dataflow")
    return why


def test_mutants_caught():
    old = build_rec()
    new = build_rec(xpitch=ALL)
    names = [c.note for c in new.cmds]
    gu = [i for i, c in enumerate(new.cmds) if c.note == "steps:gu"]
    fc2 = [i for i, c in enumerate(new.cmds) if c.note == "vision:fc2"]
    lmq = [i for i, c in enumerate(new.cmds) if c.note == "lm:qkv"]
    allocs = dict(new.allocs)
    S = TL.alloc_of(new, new.cmds[fc2[0]].slot("A").addr)
    H1 = TL.alloc_of(new, new.cmds[fc2[0] - 1].slot("A").addr)
    kb0 = TL.alloc_of(new, next(c for c in new.cmds if c.note == "steps:qk").slot("B").addr)  # expert layer 0's K
    a = new.cmds[gu[3]].slot("A")
    muts = {
        "reader not moved (steps.gu, 1 layer)": _mut(new.cmds, gu[3], A=old.cmds[gu[3]].slot("A")),
        "writer not moved (steps:n2, 1 layer)": _mut(new.cmds, gu[5] - 1, C=old.cmds[gu[5] - 1].slot("C")),
        "pitch mismatch (lm.qkv reader at 8192 + 128)": _mut(
            new.cmds, lmq[2], A=Slot(new.cmds[lmq[2]].slot("A").addr, P8 + 128, 0)
        ),
        "rows on live data (steps.gu X in expert layer 0's K blob)": _mut(
            _mut(new.cmds, gu[3] - 1, C=Slot(kb0[0], 1440, 0)), gu[3], A=Slot(kb0[0], 1440, 0)
        ),
        "rows past the allocation (vision.fc2 X at S + 3 MiB)": _mut(
            _mut(new.cmds, fc2[4] - 1, C=Slot(S[0] + (3 << 20), P8, 0)), fc2[4], A=Slot(S[0] + (3 << 20), P8, 0)
        ),
        "rows on the writer's own input (vision.fc2 X in H1)": _mut(
            _mut(new.cmds, fc2[4] - 1, C=Slot(H1[0], P8, 0)), fc2[4], A=Slot(H1[0], P8, 0)
        ),
        "pitch not a multiple of 16 (steps.gu 8200)": _mut(
            _mut(new.cmds, gu[3] - 1, C=Slot(a.addr, 8200, 0)), gu[3], A=Slot(a.addr, 8200, 0)
        ),
    }
    assert names[gu[3] - 1] == "steps:n2" and names[fc2[4] - 1] == "vision:gelu.qx" and allocs
    for name, cmds in muts.items():
        why = _caught(old, new, cmds)
        assert why, f"mutant NOT caught: {name}"
        print(f"  mutant caught: {name}: {', '.join(why)}")
    try:
        build_rec(xpitch={"steps.gu": 8200})
        raise AssertionError("a pitch % 16 != 0 was accepted")
    except AssertionError as e:
        assert "8200" in str(e)
    try:
        build_rec(xpitch={"steps.nope": P8})
        raise AssertionError("an unknown family was accepted")
    except AssertionError as e:
        assert "steps.nope" in str(e)
    print(f"mutants: {len(muts)} broken lever lists caught; contract_plan refuses a pitch % 16 != 0 and an unknown family")


def test_spec_items():
    assert CP.xpitch_item("xp", "8192") == {f: P8 for f in CP.XP_DEFAULT}
    assert CP.xpitch_item("xpall", "8192") == ALL
    assert CP.xpitch_item("xp.vision.fc2", "8192") == {"vision.fc2": P8}
    for k, v in (("xp", "8200"), ("xp", "abc"), ("xp", "0"), ("xp.nope", "8192"), ("xq", "8192"), ("xp", "-16")):
        try:
            CP.xpitch_item(k, v)
            raise AssertionError((k, v))
        except ValueError:
            pass
    print("spec items: xp / xpall / xp.<family> parsed; bad values and names refused")


if __name__ == "__main__":
    test_spec_items()
    test_off_is_default_and_each_family_changes_only_its_records()
    test_slots_inside_allocations_and_no_overlap()
    test_dataflow_whole_list()
    test_dataflow_split_start()
    test_mutants_caught()
    test_executor_windows()
    print("PASS")
