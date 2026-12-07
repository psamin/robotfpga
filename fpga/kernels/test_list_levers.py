"""The list-only levers of contract_plan.py (OPT "pv1_addd", "steps_down_xpitch", "lm_down_xpitch"; all off by
default) against the default list, without a board:

  1. off: the encoded list is the default one (no option is read when it is off);
  2. on: the same 2,701 records, all valid, and only the records each lever names differ;
  3. the golden executor (sequencer/exec_ref.py, fe="kernels": the contract's arithmetic) runs the records
     each lever changes, plus the next record that reads their output, on one random memory image for both
     lists: every byte must be equal but the scratch bytes the lever moves (S for pv1_addd, X for the X
     pitch);
  4. those scratch bytes are dead: after each changed record, the next record that touches the scratch
     allocation only writes it (its C slot).

    <venv>/python -m pytest fpga/kernels/test_list_levers.py -q
    <venv>/python fpga/kernels/test_list_levers.py            # without pytest
"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
for _p in (HERE, HERE / "sequencer"):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))
import contract_plan as CP  # noqa: E402
import exec_ref as X  # noqa: E402
from contract import C, encode_list, pad4, validate_list  # noqa: E402

BASE = 0x4000_0000
LEVERS = {"pv1_addd": True, "steps_down_xpitch": 4224, "lm_down_xpitch": 5248}  # 4096 + 128, 5120 + 128
CHANGED = {
    "pv1_addd": {"steps:pv0", "steps:pv1"},
    "steps_down_xpitch": {"steps:silu.qx", "steps:down"},
    "lm_down_xpitch": {"lm:silu.qx", "lm:down"},
}


def build(**opt):
    saved = dict(CP.OPT)
    CP.OPT.update(opt)
    try:
        return CP.build(BASE)
    finally:
        CP.OPT.clear()
        CP.OPT.update(saved)


def alloc_of(plan, addr: int) -> tuple[int, int]:
    """The arena allocation [lo, hi) that holds addr (the bump allocator's, recorded through Mem.alloc)."""
    for lo, hi in plan.allocs:
        if lo <= addr < hi:
            return lo, hi
    raise AssertionError(hex(addr))


def build_rec(**opt):
    allocs = []
    orig = CP.Mem.alloc

    def rec(self, nbytes: int, align: int = 64) -> int:
        a = orig(self, nbytes, align)
        allocs.append((a, a + nbytes))
        return a

    CP.Mem.alloc = rec
    try:
        p = build(**opt)
    finally:
        CP.Mem.alloc = orig
    p.allocs = allocs
    return p


def test_off_is_default_and_on_changes_only_its_records():
    base = encode_list(build().cmds)
    assert encode_list(build(pv1_addd=False, steps_down_xpitch=0, lm_down_xpitch=0).cmds) == base
    d0 = build().cmds
    for key, val in LEVERS.items():
        cmds = build(**{key: val}).cmds
        assert len(cmds) == len(d0) == 2701 and not validate_list(cmds)
        diff = {o.note for o, n in zip(d0, cmds, strict=True) if encode_list([o]) != encode_list([n])}
        assert diff == CHANGED[key], (key, diff)
    print("off: the default list byte for byte; on: 2,701 valid records, only the lever's records differ")


def test_changed_slots_inside_their_allocation():
    """Every slot a lever moves (pv0's C and pv1's D in S; silu.qx's C and down's A at the wider pitch) ends
    inside the allocation it starts in: the levers add no memory."""
    new = build_rec(**LEVERS)
    n = 0
    for c in new.cmds:
        if c.note in ("steps:pv0", "steps:pv1"):
            sl, rows, rb = (
                (c.slot("C"), c.N, 4 * c.M) if c.note.endswith("pv0") else (c.slot("D"), c.N, 4 * c.M)
            )
        elif c.note.endswith(":silu.qx"):
            sl, rows, rb = c.slot("C"), c.N, 2 * c.K
        elif c.note.endswith(":down"):
            sl, rows, rb = c.slot("A"), c.N, 2 * c.K
        else:
            continue
        lo, hi = alloc_of(new, sl.addr)
        assert sl.addr + (c.B - 1) * sl.stride + (rows - 1) * sl.pitch + rb <= hi, c.note
        n += 1
    assert n == 2 * 80 + 2 * 160 + 2 * 15
    print(f"{n} moved slots, each inside its allocation")


# ---------------------------------------------------------------- the executor on a window of records
def _f32(mem, addr: int, vals) -> None:
    mem.write(addr, np.asarray(vals, np.float32).tobytes())


def _fill_inputs(mem, cmds, rng) -> None:
    """Valid FP32 where the window's records read FP32 that no earlier record of the window wrote: GEMM
    s_row (E) and s_tok (F) per item, the F_ADD_D addend (D) unless the window writes it; NORM gamma | beta
    (E)."""
    written = set()
    for c in cmds:
        if c.op == C.OP_GEMM:
            e, f = c.slot("E"), c.slot("F")
            for b in range(c.B):
                if e.addr not in written:
                    _f32(mem, e.addr + b * e.stride, rng.uniform(0.5, 2.0, c.M) / 32767)
                if f.addr not in written:
                    _f32(mem, f.addr + b * f.stride, rng.uniform(0.5, 2.0, pad4(c.N)) / 32767)
            if c.flags & C.F_ADD_D and c.slot("D").addr not in written:
                d = c.slot("D")
                for b in range(c.B):
                    for n in range(c.N):
                        _f32(mem, d.addr + b * d.stride + n * d.pitch, rng.normal(0, 1, c.M))
        elif c.op == C.OP_NORM:
            _f32(mem, c.slot("E").addr, rng.uniform(0.5, 1.5, 2 * c.K))
        for k in ("C", "F"):
            if k in c.s:
                written.add(c.s[k].addr)


def _run(cmds, lo: int, hi: int, image: bytes):
    m = X.Memory()
    m.add_region(lo, hi - lo)
    m.write(lo, image)
    ex = X.Executor(m, fe="kernels")
    for c in cmds:
        assert ex.dispatch(c) == C.ME_OK, c.note
    return m.read(lo, hi - lo)


def _window(cmds, i0: int, n: int):
    return cmds[i0 : i0 + n]


def _compare(old, new, i0: int, n: int, scratch: tuple[int, int], seed: int) -> int:
    wo, wn = _window(old.cmds, i0, n), _window(new.cmds, i0, n)
    # every allocation any slot of the two windows points into, one region around them (64 KB slack for the
    # GEMM's pad-token reads of row 0 and the 8-word read units)
    addrs = [s.addr for c in wo + wn for s in c.s.values() if s.addr]
    spans = [alloc_of(new, a) for a in addrs]
    lo, hi = min(a for a, _ in spans) & ~0xFFFF, (max(b for _, b in spans) + 0x1FFFF) & ~0xFFFF
    rng = np.random.default_rng(seed)
    m = X.Memory()
    m.add_region(lo, hi - lo)
    m.write(lo, rng.integers(-32767, 32768, (hi - lo) // 2, dtype=np.int16).tobytes())
    _fill_inputs(m, wo, rng)
    image = m.read(lo, hi - lo)
    a, b = np.frombuffer(_run(wo, lo, hi, image), np.uint8), np.frombuffer(_run(wn, lo, hi, image), np.uint8)
    keep = np.ones(hi - lo, bool)
    keep[max(scratch[0], lo) - lo : min(scratch[1], hi) - lo] = False
    bad = int(np.count_nonzero(a[keep] != b[keep]))
    changed = int(np.count_nonzero(a != np.frombuffer(image, np.uint8)))
    assert changed > 10000, changed  # the window wrote something
    assert bad == 0, (old.cmds[i0].note, bad)
    return int(keep.sum())


def _dead_after(plan, i: int, scratch: tuple[int, int]) -> None:
    """After record i, the next record with a slot inside the scratch allocation only writes it (slot C)."""
    for c in plan.cmds[i + 1 :]:
        hit = [k for k, s in c.s.items() if s.addr and scratch[0] <= s.addr < scratch[1]]
        if hit:
            assert hit == ["C"] and not c.flags & (C.F_ACC | C.F_ADD_D), (c.note, hit)
            return


def test_pv1_addd_bytes():
    old, new = build_rec(), build_rec(pv1_addd=True)
    S = alloc_of(new, next(c for c in new.cmds if c.note == "steps:pv0").slot("C").addr)
    n = 0
    idx = [i for i, c in enumerate(new.cmds) if c.note == "steps:pv0"]
    for k, i in enumerate((idx[0], idx[-1])):  # the first and the last pair of the chunk
        assert [c.note for c in new.cmds[i : i + 3]] == ["steps:pv0", "steps:pv1", "steps:o.in"]
        n += _compare(old, new, i, 3, S, 11 + k)  # pv0, pv1, then o.in (QUANT_X of Ob, the reader)
    for i in idx:
        _dead_after(new, i + 1, S)
    print(
        f"pv1_addd: pv0 / pv1 / o.in, first and last pair: {n} bytes equal (all but the S scratch); "
        f"S dead after each of the {len(idx)} pairs"
    )


def test_down_xpitch_bytes():
    for key, ph in (("steps_down_xpitch", "steps"), ("lm_down_xpitch", "lm")):
        old, new = build_rec(), build_rec(**{key: LEVERS[key]})
        idx = [i for i, c in enumerate(new.cmds) if c.note == f"{ph}:silu.qx"]
        Xs = alloc_of(new, new.cmds[idx[0]].slot("C").addr)
        n = 0
        for k, i in enumerate((idx[0], idx[-1])):
            notes = [c.note for c in new.cmds[i - 1 : i + 3]]
            assert notes[:3] == [f"{ph}:gu", f"{ph}:silu.qx", f"{ph}:down"], notes
            # gu, silu.qx (X at the new pitch), down (reads it), the next record (reads down's output)
            n += _compare(old, new, i - 1, 4, Xs, 21 + k)
        for i in idx:
            assert new.cmds[i].slot("C").pitch == new.cmds[i + 1].slot("A").pitch == LEVERS[key]
            _dead_after(new, i + 1, Xs)
        print(
            f"{key}={LEVERS[key]}: gu / silu.qx / down / next, first and last layer: {n} bytes equal "
            f"(all but the X scratch); X dead after each of the {len(idx)} downs"
        )


def test_down_xpitch_next_norm_rows():
    """The X scratch is excluded above; the rows the next NORM writes into it must still be equal (they are
    what the next GEMM reads)."""
    key = "steps_down_xpitch"
    old, new = build_rec(), build_rec(**{key: LEVERS[key]})
    i = next(i for i, c in enumerate(new.cmds) if c.note == "steps:silu.qx")
    w = _window(new.cmds, i - 1, 4)
    assert w[3].op == C.OP_NORM
    cs = w[3].slot("C")
    Xs = alloc_of(new, cs.addr)
    spans = [alloc_of(new, s.addr) for c in w for s in c.s.values() if s.addr]
    lo, hi = min(a for a, _ in spans) & ~0xFFFF, (max(b for _, b in spans) + 0x1FFFF) & ~0xFFFF
    rng = np.random.default_rng(31)
    m = X.Memory()
    m.add_region(lo, hi - lo)
    m.write(lo, rng.integers(-32767, 32768, (hi - lo) // 2, dtype=np.int16).tobytes())
    _fill_inputs(m, _window(old.cmds, i - 1, 4), rng)
    image = m.read(lo, hi - lo)
    a = _run(_window(old.cmds, i - 1, 4), lo, hi, image)
    b = _run(w, lo, hi, image)
    rows = [(cs.addr - lo + r * cs.pitch, 2 * w[3].K) for r in range(w[3].N)]
    assert all(a[o : o + n] == b[o : o + n] for o, n in rows) and Xs[0] <= cs.addr
    print(f"steps_down_xpitch: the next NORM's {w[3].N} X rows equal")


if __name__ == "__main__":
    test_off_is_default_and_on_changes_only_its_records()
    test_changed_slots_inside_their_allocation()
    test_pv1_addd_bytes()
    test_down_xpitch_bytes()
    test_down_xpitch_next_norm_rows()
    print("PASS")
