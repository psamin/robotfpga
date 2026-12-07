"""Split-camera start (contract_plan OPT["split_start"] = K, fpga/kernels/split_start.py) against the default list,
without a board:

  1. off: the encoded list is the default one byte for byte;
  2. on (K = 1, 2, 3, 12): every record valid; the records past the split are the default list's (same encoding but
     the renumbered tag, same note); every camera copy's slots stay inside the allocation its source record's
     slot points into (nothing allocated, nothing moved); a NOP + F_YIELD splits camera 0's copies from camera 1's;
     camera 0's part reads none of camera 1's patch input bytes (rows 256..511 and their scales);
  3. the golden executor (sequencer/exec_ref.py, fe="kernels": the kernels' bit-exact emulators + the contract
     quantizer + GEMM epilogue) runs the default list's patch + vision layers 0..K and the split list's
     records up to the same point (camera copies of 0..K-1, then joint layer K) on one random memory image
     (random int16 everywhere, valid FP32 scales / biases / gammas): the whole memory image must be byte-equal
     afterwards (the joint layer K rewrites every vision scratch buffer, so even the scratch is equal), and
     with K = 12 (no joint layer) R_vis / Z after post_ln. The rest of the list is the default list's records
     on that memory, so every later byte (x_t: the actions) is the default list's.

    <venv>/python -m pytest fpga/kernels/test_split_start.py -q
    <venv>/python fpga/kernels/test_split_start.py            # without pytest
"""

from __future__ import annotations

import copy
import sys
import time
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
for _p in (HERE, HERE / "sequencer"):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))
import contract_plan as CP  # noqa: E402
import exec_ref as X  # noqa: E402
import split_start as SS  # noqa: E402
from contract import C, encode, encode_list, pad4, validate_list  # noqa: E402

BASE = 0x4000_0000
KS = (1, 2, 3, 12)


def build_rec(**opt):
    """contract_plan.build(BASE) with OPT overrides, and every allocation [lo, hi) the bump allocator made."""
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
        p = CP.build(BASE)
    finally:
        CP.Mem.alloc = orig
        CP.OPT.clear()
        CP.OPT.update(saved)
    p.allocs = allocs
    return p


def alloc_of(plan, addr: int) -> tuple[int, int]:
    for lo, hi in plan.allocs:
        if lo <= addr < hi:
            return lo, hi
    raise AssertionError(hex(addr))


def _notag(c):
    d = copy.copy(c)
    d.tag = 0
    return encode(d)


def _extent(c, name: str) -> int:
    """Bytes from a slot's address to the end of what the record reads or writes through it (the vision record
    kinds; weights / s_row / bias / gamma: 0, the copies keep those slots unchanged)."""
    s = c.slot(name)
    nb = (c.B - 1) * s.stride
    np_ = c.par(C.P_NP) or c.N
    seg = c.par(C.P_SEG) or c.K
    nseg = c.K // seg if c.op != C.OP_GEMM else 1
    segc, segf = c.par(C.P_SEGC), c.par(C.P_SEGF)
    if name == "B" and c.op == C.OP_GEMM and s.stride:  # a runtime KW / V^T blob per item (attention)
        return nb + 3 * s.pitch + (c.M // 32) * c.K * 16
    if name == "E" and c.op == C.OP_GEMM and s.stride:  # its s_row per item
        return nb + 4 * c.M
    if name in ("B", "E", "G") or (name == "D" and s.pitch == 0):
        return 0
    if name == "A":
        return nb + (c.N - 1) * s.pitch + (2 if c.op == C.OP_GEMM else 4) * c.K
    if name == "D":
        return nb + (c.N - 1) * s.pitch + 4 * c.M
    if name == "F":  # scales: one per row (QUANT_WT: one per channel of the segment)
        cnt = c.N if c.op == C.OP_GEMM else seg if c.op == C.OP_QUANT_WT else np_
        return nb + (nseg - 1) * segf + 4 * pad4(cnt)
    assert name == "C", name
    if c.op == C.OP_GEMM:
        return nb + (c.N - 1) * s.pitch + 4 * c.M
    if c.op == C.OP_QUANT_W:  # 4 port arrays; per segment np_ rows of seg words in 32-row groups
        return nb + 3 * s.pitch + (nseg - 1) * segc + (np_ // 32) * seg * 16
    if c.op == C.OP_QUANT_WT:  # per segment seg channel rows of np_ keys
        return nb + 3 * s.pitch + (nseg - 1) * segc + (seg // 32) * np_ * 16
    if c.op == C.OP_SOFTMAX:
        return nb + (np_ - 1) * s.pitch + 2 * c.K
    if c.flags & C.F_QOUT:
        return nb + (nseg - 1) * segc + (np_ - 1) * s.pitch + 2 * seg
    return nb + (c.N - 1) * s.pitch + 4 * c.K


def test_off_is_default():
    assert encode_list(build_rec().cmds) == encode_list(build_rec(split_start=0).cmds)
    print("off: the default list byte for byte")


def test_on_structure():
    d = build_rec()
    for k in KS:
        new = build_rec(split_start=k)
        cmds = new.cmds
        assert not validate_list(cmds), (k, validate_list(cmds)[:3])
        n = SS.split_range(d.cmds, k)
        assert len(cmds) == len(d.cmds) + 1 + 1 + 13 * k, (k, len(cmds))  # patch + 13 records a layer + the yield
        tail = cmds[len(cmds) - (len(d.cmds) - n) :]
        assert all(_notag(a) == _notag(b) and a.note == b.note for a, b in zip(d.cmds[n:], tail, strict=True))
        assert all(c.tag == i for i, c in enumerate(cmds))
        y = SS.yield_index(cmds)
        assert cmds[y].op == C.OP_NOP and cmds[y].flags == C.F_YIELD
        assert all(SS.camera_of(c.note) == 0 for c in cmds[:y]) and all(
            SS.camera_of(c.note) == 1 for c in cmds[y + 1 : len(cmds) - len(tail)]
        )
        # every camera copy's slot touches a sub-range of what the same slot of its source record touches, and
        # the two cameras' copies of a slot touch disjoint ranges (unless the slot is shared: weights, table)
        src = {}
        for c in d.cmds[:n]:
            src.setdefault(SS.base_name(c.note), []).append(c)
        seen, ranges = {}, {}
        for c in cmds[: len(cmds) - len(tail)]:
            if c.op == C.OP_NOP:
                continue
            name, cam = SS.base_name(c.note), SS.camera_of(c.note)
            i = seen.get((name, cam), 0)
            seen[(name, cam)] = i + 1
            o = src[name][i]
            for sn, sl in c.s.items():
                if sl.zero():
                    continue
                so = o.slot(sn)
                lo, hi = alloc_of(d, so.addr)
                a0, a1 = sl.addr, sl.addr + _extent(c, sn)
                b0, b1 = so.addr, so.addr + _extent(o, sn)
                assert lo <= b0 <= a0 and a1 <= b1 <= hi, (k, c.note, sn, hex(a0), hex(a1), hex(b0), hex(b1))
                tiled = c.op in (C.OP_QUANT_W, C.OP_QUANT_WT) and sn == "C"  # port arrays interleave
                tiled |= sn in ("C", "F") and 0 < c.par(C.P_SEG) < c.K  # per-head segments interleave
                shared = name in SS.ITEM_SPLIT and so.stride == 0  # the position table: both images read it
                if a1 > a0 and not tiled and not shared and (name in SS.ROW_SPLIT or c.B == 1):  # (B > 1: interleaved)
                    ranges.setdefault((name, i, sn), []).append((a0, a1))
        for key, rs in ranges.items():
            if len(rs) == 2:
                (a0, a1), (b0, b1) = rs
                assert a1 <= b0 or b1 <= a0, (k, key, rs)
        # camera 0's part reads none of camera 1's patch bytes
        p0 = cmds[0]
        A, F = p0.slot("A"), p0.slot("F")
        cam1 = [(A.addr + A.stride, A.addr + 2 * A.stride), (F.addr + F.stride, F.addr + 2 * F.stride)]
        for c in cmds[:y]:
            for sn, sl in c.s.items():
                if sl.zero():
                    continue
                a0, a1 = sl.addr, sl.addr + _extent(c, sn)
                assert all(a1 <= lo or a0 >= hi for lo, hi in cam1), (c.note, sn)
        print(f"K={k}: {len(cmds)} valid records, yield at {y}, the {len(tail)} records past the split are the default's")


# ---------------------------------------------------------------- the executor
def _f32(mem, addr: int, vals) -> None:
    mem.write(addr, np.asarray(vals, np.float32).tobytes())


def _regions(plans_cmds, plan, slack: int = 0x20000):
    """Merged [lo, hi) of every allocation any slot of the windows points into (+ slack for the GEMM's pad reads
    and the read units)."""
    spans = sorted({alloc_of(plan, s.addr) for cmds in plans_cmds for c in cmds for s in c.s.values() if s.addr})
    out = []
    for lo, hi in spans:
        lo, hi = lo & ~0xFFF, (hi + slack + 0xFFF) & ~0xFFF
        if out and lo <= out[-1][1]:
            out[-1][1] = max(out[-1][1], hi)
        else:
            out.append([lo, hi])
    return out


def _fill(mem, cmds, rng) -> None:
    """Valid FP32 where the window reads FP32 that no earlier record of it wrote: GEMM s_row (E), s_tok (F), bias
    (G), the F_ADD_D addend (D); NORM gamma | beta (E)."""
    written = set()
    for c in cmds:
        if c.op == C.OP_GEMM:
            e, f = c.slot("E"), c.slot("F")
            for b in range(c.B):
                if e.addr not in written:
                    _f32(mem, e.addr + b * e.stride, rng.uniform(0.5, 2.0, c.M) / 32767)
                if f.addr not in written:
                    _f32(mem, f.addr + b * f.stride, rng.uniform(0.5, 2.0, pad4(c.N)) / 32767)
            if c.flags & C.F_BIAS:
                _f32(mem, c.slot("G").addr, rng.normal(0, 0.1, c.M))
            if c.flags & C.F_ADD_D and c.slot("D").addr not in written:
                d = c.slot("D")
                for n in range(c.N):
                    _f32(mem, d.addr + n * d.pitch, rng.normal(0, 1, c.M))
        elif c.op == C.OP_NORM:
            _f32(mem, c.slot("E").addr, rng.uniform(0.5, 1.5, 2 * c.K))
        for k in ("C", "F"):
            if k in c.s:
                written.add(c.s[k].addr)


def _memory(regions, image=None):
    m = X.Memory()
    for i, (lo, hi) in enumerate(regions):
        m.add_region(lo, hi - lo)
        if image is not None:
            m.write(lo, image[i])
    return m


def _run(cmds, regions, image):
    m = _memory(regions, image)
    ex = X.Executor(m, fe="kernels")
    for c in cmds:
        if c.op == C.OP_NOP:
            continue
        assert ex.dispatch(c) == C.ME_OK, c.note
    return [m.read(lo, hi - lo) for lo, hi in regions]


def compare(k: int, seed: int = 0, verbose: bool = True) -> dict:
    """The default list's patch + vision layers 0..k (k < 12; 0..11 + post_ln for k = 12) and the split list's
    records up to the same record, on one random memory image: (bytes compared, bytes different)."""
    d, s = build_rec(), build_rec(split_start=k)
    n_last = SS.split_range(d.cmds, k + 1) if k < 12 else SS.split_range(d.cmds, 12) + 1  # + post_ln
    wd = d.cmds[:n_last]
    ws = s.cmds[: len(s.cmds) - (len(d.cmds) - n_last)]
    assert [c.note for c in ws[-len(wd) + SS.split_range(d.cmds, k) :]] == [c.note for c in wd[SS.split_range(d.cmds, k) :]]
    regions = _regions([wd, ws], d)
    rng = np.random.default_rng(seed)
    m = _memory(regions)
    for lo, hi in regions:
        m.write(lo, rng.integers(-32767, 32768, (hi - lo) // 2, dtype=np.int16).tobytes())
    _fill(m, wd, rng)
    image = [m.read(lo, hi - lo) for lo, hi in regions]
    t0 = time.perf_counter()
    a = _run(wd, regions, image)
    t1 = time.perf_counter()
    b = _run(ws, regions, image)
    t2 = time.perf_counter()
    # the vision encoder's outputs: R_vis (the residual stream) and Z (post_ln's output, what the connector reads)
    post = next(c for c in d.cmds if c.note == "vision:post_ln")
    outs = [alloc_of(d, post.slot("A").addr), alloc_of(d, post.slot("C").addr)]
    total = diff = changed = out_diff = out_bytes = 0
    for (lo, hi), x, y, im in zip(regions, a, b, image, strict=True):
        xa, ya, ia = (np.frombuffer(v, np.uint8) for v in (x, y, im))
        total += xa.size
        diff += int(np.count_nonzero(xa != ya))
        changed += int(np.count_nonzero(xa != ia))
        for o0, o1 in outs:
            if lo <= o0 and o1 <= hi:
                out_bytes += o1 - o0
                out_diff += int(np.count_nonzero(xa[o0 - lo : o1 - lo] != ya[o0 - lo : o1 - lo]))
    out = {"k": k, "records_default": len(wd), "records_split": len(ws), "bytes": total, "bytes_written": changed,
           "bytes_different": diff, "rvis_z_bytes": out_bytes, "rvis_z_different": out_diff,
           "s_default": round(t1 - t0, 1), "s_split": round(t2 - t1, 1)}  # fmt: skip
    if verbose:
        print(out, flush=True)
    return out


def test_executor_bytes():
    """K = 1, 2, 3: after the first joint layer the whole memory image (weights, constants, inputs, R_vis, every
    scratch buffer) is byte-equal."""
    for k in (1, 2, 3):
        r = compare(k, seed=10 + k)
        assert r["bytes_written"] > 10_000_000 and r["bytes_different"] == 0, r
        assert r["rvis_z_bytes"] > 0 and r["rvis_z_different"] == 0, r


def test_executor_bytes_all_layers():
    """K = 12 (every vision layer per camera, then post_ln on both): R_vis and Z equal. The scratch buffers differ
    (they keep camera 1's layer 11 instead of the joint layer 11's; dead: the connector reads Z only, and the LM
    writes X before reading it)."""
    r = compare(12, seed=30)
    assert r["bytes_written"] > 10_000_000 and r["rvis_z_bytes"] > 0 and r["rvis_z_different"] == 0, r


if __name__ == "__main__":
    test_off_is_default()
    test_on_structure()
    test_executor_bytes()
    test_executor_bytes_all_layers()
    print("PASS")
