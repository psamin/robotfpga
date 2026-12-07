"""l9 board probes P1-P4 (build/brief/l9/plan.md section 4): list-only step-mode timing on the LOADED
list-mode bitstream (final11 or later). Nothing is rebuilt, the PL clock is never set (read back only), no
arm.

Each synthetic probe copies a record of the -12392 list (contract_plan.build), changes one field, places it
in its own scratch buffer with deterministic inputs and times it one record per start (step mode, the status
block's cycle counter, as diag_list.py locate-check / sweep_chunk.py do), --reps times:

  p1   steps down (M 736, K 2048, N 50, F_ADD_D in place) with the X row pitch 4096 / 4224 / 5120 / 6144 /
       8192: the 4 KiB-pitch hypothesis (pitch padding vs XQ). Every pitch must give the same output bytes.
  p2   steps t_out (M 736, K 720, bias) with N 50 / 33 / 1. Pad tokens read X row 0 on final11 / final12a,
       so N 33 issues as many X bursts as N 50 (2 blocks x 32 tokens x 12 chunks = 768) over 33 rows; N 1 is
       one block (384 bursts, all row 0).
  p3   the same record with M 32 / 64 / 128 / 192 / 736 (N 50): does the X fill grow with the weight
       prefetch? (WDEFER)
  p4   one steps self-attention pv0 / pv1 pair, the default list (pv1 F_ACC into Ob) against
       contract_plan OPT["pv1_addd"] (pv0 -> S, pv1 F_ADD_D): cycles of each record; Ob must be equal bit
       for bit.
  full the whole chunk of the real list (one frame, as diag_list.py locate-chunk), step mode, the default
       list and then the list with the levers (--pv1-addd / --steps-down-xpitch / --lm-down-xpitch /
       --xpitch xp=8192, contract_plan OPT) patched into the same arena: the two chunks must be equal bit for bit; per-note
       cycles of the changed records.

    sudo <py> fpga/board/probe_l9.py all --overlay-loaded [--reps 5] [--json logs/probe_l9.json]  # p1..p4
    sudo <py> fpga/board/probe_l9.py p1 --overlay-loaded
    sudo <venv> fpga/board/probe_l9.py full --overlay-loaded --model <ckpt> --batches <dir>
             --pv1-addd --steps-down-xpitch 4224 [--json logs/probe_l9_full.json]
    <venv> fpga/board/probe_l9.py all --mock --reps 1   # the laptop: the flow on cmdlist's mock IP
                                                         #   (emulators; the cycles are not silicon's)

p1..p4 need only numpy (PYNQ's Python or the LeRobot venv); full and --mock need torch. The rules of
diag_list.py hold: the board guard (FPGA manager operating, a float*.bit in PYNQ's state or --overlay-loaded),
no other process driving float_top, the throwaway list first. A record that does not finish within
--per-record-timeout: the buffer is kept, exit 2, reload the overlay before anything else.
"""

from __future__ import annotations

import argparse
import bisect
import json
import os
import statistics
import sys
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
for _p in (ROOT, ROOT / "fpga" / "kernels"):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))
import contract as K  # noqa: E402
import contract_plan as CP  # noqa: E402
from contract import C  # noqa: E402

from fpga.board import diag_list as D  # noqa: E402

DATA_BYTES = 24 << 20  # one probe's records (p1 at pitch 8192: 3.0 MB of weights, 0.4 MB of X)
P1_PITCHES = (4096, 4224, 5120, 6144, 8192)
P2_N = (50, 33, 1)
P3_M = (32, 64, 128, 192, 736)
EXIT_HANG = 2


# ---------------------------------------------------------------- records
def plan_record(note: str, **opt) -> K.Cmd:
    """The first record with this note of contract_plan's chunk (OPT as given, then restored)."""
    saved = dict(CP.OPT)
    CP.OPT.update(opt)
    try:
        return next(c for c in CP.build(0x4000_0000).cmds if c.note == note)
    finally:
        CP.OPT.clear()
        CP.OPT.update(saved)


def plan_pair(**opt) -> list[K.Cmd]:
    saved = dict(CP.OPT)
    CP.OPT.update(opt)
    try:
        cmds = CP.build(0x4000_0000).cmds
    finally:
        CP.OPT.clear()
        CP.OPT.update(saved)
    i = next(i for i, c in enumerate(cmds) if c.note == "steps:pv0")
    assert cmds[i + 1].note == "steps:pv1"
    return cmds[i : i + 2]


def copy_cmd(c: K.Cmd, **f) -> K.Cmd:
    s = {n: K.Slot(sl.addr, sl.pitch, sl.stride) for n, sl in c.s.items()}
    for n, sl in f.pop("slots", {}).items():
        s[n] = sl
    v = dict(op=c.op, flags=c.flags, tag=c.tag, M=c.M, K=c.K, N=c.N, B=c.B) | f
    return K.Cmd(v["op"], v["flags"], v["tag"], v["M"], v["K"], v["N"], v["B"], s, dict(c.p), c.note, c.hpr)


def with_m(c: K.Cmd, M: int) -> K.Cmd:
    """The GEMM with M output rows: the weight blob's port pitch follows (M / 32 x K x 16 bytes)."""
    b = c.slot("B")
    port = (M // C.ENGINE_LANES) * c.K * 16
    return copy_cmd(c, M=M, slots={"B": K.Slot(b.addr, port, port if c.B > 1 else 0)})


def extents(c: K.Cmd) -> dict[str, int]:
    """Bytes each slot of a GEMM record spans from its address (contract.validate's rules)."""
    M, Kc, N, B = c.M, c.K, c.N, c.B
    s = c.s
    R, P1 = c.par(C.P_SEGC), c.par(C.P_SEGF)
    port = (M // C.ENGINE_LANES) * Kc * 16
    in_grp, ngrp = (min(N, R), (N - 1) // R) if R else (N, 0)
    out = {
        "A": (B - 1) * s["A"].stride + (N - 1) * s["A"].pitch + 2 * Kc,
        "B": (B - 1) * s["B"].stride + (C.ENGINE_PORTS - 1) * s["B"].pitch + port,
        "C": (B - 1) * s["C"].stride + ngrp * P1 + (in_grp - 1) * s["C"].pitch + 4 * M,
        "E": (B - 1) * s["E"].stride + 4 * M,
        "F": (B - 1) * s["F"].stride + 4 * K.pad4(N),
    }
    if "D" in s:
        out["D"] = (B - 1) * s["D"].stride + (N - 1) * s["D"].pitch + 4 * M
    if "G" in s:
        out["G"] = (B - 1) * s["G"].stride + 4 * M
    return out


class Placed:
    """GEMM records re-homed into [base, base + size): every distinct slot address of the set gets one region
    (so records that share an address, e.g. pv0's C and pv1's F_ACC C, still share it), 4 KB aligned."""

    def __init__(self, cmds: list[K.Cmd], base: int, size: int):
        need: dict[int, int] = {}
        kind: dict[int, str] = {}
        for c in cmds:
            assert c.op == C.OP_GEMM, c.note
            for n, e in extents(c).items():
                a = c.slot(n).addr
                need[a] = max(need.get(a, 0), e)
                kind.setdefault(a, n)
        self.region: dict[int, tuple[int, int, str]] = {}
        top = base
        for a in sorted(need):
            n = -(-(need[a] + 4096) // 4096) * 4096  # + one page: the 8-word read units
            self.region[a] = (top, n, kind[a])
            top += n
        if top > base + size:
            raise MemoryError(f"probe needs {top - base} bytes, buffer {size}")
        self.cmds = [
            copy_cmd(
                c, slots={n: K.Slot(self.region[sl.addr][0], sl.pitch, sl.stride) for n, sl in c.s.items()}
            )
            for c in cmds
        ]
        self.end = top

    def inputs(self, seed: int = 1) -> list[tuple[int, bytes]]:
        """Deterministic contents per region: int16 for X (A) and weights (B), valid FP32 scales for E / F,
        N(0, 1) FP32 for bias (G), the addend (D) and outputs (C, overwritten). An A region gets the same row
        values at any pitch (row r = rng row r), so p1's outputs must not depend on the pitch."""
        out = []
        for _, (addr, n, kind) in sorted(self.region.items()):
            rng = np.random.default_rng([seed, n if kind not in "AB" else 0, ord(kind)])
            if kind == "A":
                c = next(c for c in self.cmds if c.slot("A").addr == addr)
                buf = np.zeros(n, np.uint8)
                rows = np.random.default_rng([seed, c.K]).integers(-32767, 32768, (c.B * c.N, c.K), np.int16)
                for b in range(c.B):
                    for r in range(c.N):
                        o = b * c.slot("A").stride + r * c.slot("A").pitch
                        buf[o : o + 2 * c.K] = np.frombuffer(rows[b * c.N + r].tobytes(), np.uint8)
                out.append((addr, buf.tobytes()))
            elif kind == "B":
                out.append(
                    (
                        addr,
                        np.random.default_rng([seed, n]).integers(-32767, 32768, n // 2, np.int16).tobytes(),
                    )
                )
            elif kind in "EF":
                out.append((addr, (rng.uniform(0.5, 2.0, n // 4) / 32767).astype(np.float32).tobytes()))
            else:
                out.append((addr, rng.normal(0.0, 1.0, n // 4).astype(np.float32).tobytes()))
        return out

    def outputs(self, mem) -> bytes:
        blob = b""
        for c in self.cmds:
            sl, e = c.slot("C"), extents(c)["C"]
            mem.invalidate(sl.addr, e)
            blob += mem.read(sl.addr, e)
        return blob


# ---------------------------------------------------------------- one probe run
def run_probe(ip, mem, base: int, cmds: list[K.Cmd], reps: int, timeout: float) -> dict:
    """cmds (+ END) at base: list page, status page, then the records' regions. Inputs written once; each rep
    starts every record once in step mode. Returns per-record cycles and the output bytes after the last
    rep."""
    nlist = -(-(len(cmds) + 1) * C.REC_BYTES // 4096) * 4096
    lst, status = base, base + nlist
    pl = Placed(cmds, status + 4096, DATA_BYTES - nlist - 4096)
    run = pl.cmds + [K.Cmd(C.OP_END, 0, 0x9E0D)]
    bad = K.validate_list(run)
    assert not bad, bad
    mem.write(lst, K.encode_list(run))
    mem.write(status, bytes(C.STATUS_BYTES))
    for a, raw in pl.inputs():
        mem.write(a, raw)
    mem.flush(base, pl.end - base)
    cyc = [[0] * reps for _ in cmds]
    for r in range(reps):
        for i in range(len(cmds)):
            saved, ip.timeout = ip.timeout, timeout
            try:
                ret = ip.run(lst, status, i, True)
            finally:
                ip.timeout = saved
            mem.invalidate(status, C.STATUS_BYTES)
            st = K.parse_status(mem.read(status, C.STATUS_BYTES))
            if ret & 0xFF != C.ST_STEP or st["done"] != 1:
                raise RuntimeError(f"record {i} ({cmds[i].note}): ap_return 0x{ret:x}, status {st}")
            cyc[i][r] = st["cycles"]
    return {
        "records": [
            {
                "note": c.note,
                "M": c.M,
                "K": c.K,
                "N": c.N,
                "B": c.B,
                "flags": c.flags,
                "a_pitch": c.slot("A").pitch,
                "cycles": v,
                "min": min(v),
                "median": statistics.median(v),
            }
            for c, v in zip(cmds, cyc, strict=True)
        ],  # fmt: skip
        "out": pl.outputs(mem),
    }


def p1(ip, mem, base, a) -> dict:
    down = plan_record("steps:down")
    rows, outs = [], set()
    for xp in P1_PITCHES:
        A = down.slot("A")
        r = run_probe(
            ip, mem, base, [copy_cmd(down, slots={"A": K.Slot(A.addr, xp, A.stride)})], a.reps, a.prt
        )
        outs.add(r.pop("out"))
        rows.append({"x_pitch": xp} | r["records"][0])
    return {"probe": "p1 X pitch (steps down)", "rows": rows, "outputs_equal_across_pitches": len(outs) == 1}


def p2(ip, mem, base, a) -> dict:
    t_out = plan_record("steps:t_out")
    rows = []
    for n in P2_N:
        r = run_probe(ip, mem, base, [copy_cmd(t_out, N=n)], a.reps, a.prt)
        rows.append({"N": n, "x_bursts_f11": -(-n // 32) * 32 * -(-t_out.K // 64)} | r["records"][0])
    return {"probe": "p2 N (steps t_out, K 720)", "rows": rows}


def p3(ip, mem, base, a) -> dict:
    t_out = plan_record("steps:t_out")
    rows = []
    for m in P3_M:
        r = run_probe(ip, mem, base, [with_m(t_out, m)], a.reps, a.prt)
        rows.append({"M": m, "weight_bytes": m * t_out.K * 2} | r["records"][0])
    return {"probe": "p3 M (K 720, N 50): fill vs weight prefetch", "rows": rows}


def p4(ip, mem, base, a) -> dict:
    pair0, pair1 = plan_pair(), plan_pair(pv1_addd=True)
    old = run_probe(ip, mem, base, pair0, a.reps, a.prt)
    new = run_probe(ip, mem, base, pair1, a.reps, a.prt)
    # Ob = pv1's C, the last C extent of each run's output blob (the new run's starts with pv0's dense S rows)
    ob_old = old.pop("out")[-extents(pair0[1])["C"] :]
    ob_new = new.pop("out")[-extents(pair1[1])["C"] :]
    return {"probe": "p4 pv0 / pv1 pair: F_ACC vs pv1_addd", "default": old["records"],
            "pv1_addd": new["records"], "ob_equal": ob_old == ob_new}  # fmt: skip


# ---------------------------------------------------------------- the whole chunk, default list vs levers
def xpitch_spec(spec: str) -> dict[str, int]:
    """--xpitch 'xp=8192' / 'xpall=8192' / 'xp.steps.o=8192,...' -> {family: bytes} (contract_plan.xpitch_item)."""
    out: dict[str, int] = {}
    for it in filter(None, (s.strip() for s in (spec or "").split(","))):
        k, _, v = it.partition("=")
        out.update(CP.xpitch_item(k, v))
    return out


def full(a) -> int:
    import torch
    from lerobot.policies.smolvla.modeling_smolvla import SmolVLAPolicy

    from fpga.board import cmdlist as CL

    if not a.mock:
        D._board_guard(a)
        if D.other_engine_procs():
            sys.exit(f"another process drives float_top ({D.other_engine_procs()}): stop it first")
    files = sorted(Path(a.batches).glob("frame_*.pt"))
    if not files:
        sys.exit(f"no frame_*.pt in {a.batches}")
    frame = torch.load(files[0], weights_only=False)
    policy = SmolVLAPolicy.from_pretrained(a.model).to("cpu").eval()
    CL.set_list_levers()  # the runtime places and loads the default list
    rt = CL.ListRuntime(policy, backend="mock" if a.mock else "xrt", arenas=1, arm_fp32=False, clock_mhz=None)
    CL.install(policy, rt)
    sb = rt.cma.allocate(D.SCRATCH_BYTES)
    rt.place.buffers.append(sb)
    rt.mem.add_buffer(sb)
    tw = D.throwaway(rt.ip, rt.mem, sb.paddr)
    if not tw["ok"]:
        print(f"FAIL: throwaway {tw}")
        return 1
    ar = rt.arenas[0]
    # the lever list in the same arena: same allocations, so the default list's placement relocates it
    plan0, allocs0 = CL.build_plan()
    CL.set_list_levers(a.pv1_addd, a.steps_down_xpitch, a.lm_down_xpitch, xpitch_spec(a.xpitch))
    try:
        plan1, allocs1 = CL.build_plan()
    finally:
        CL.set_list_levers()
    assert [(x.addr, x.nbytes) for x in allocs0] == [(x.addr, x.nbytes) for x in allocs1]
    starts = rt.place.starts
    phys: dict[int, int] = {}
    for v, p in zip(plan0.cmds, ar.prog.cmds, strict=True):
        for n, sl in v.s.items():
            if not sl.zero():
                i = bisect.bisect_right(starts, sl.addr) - 1
                phys[i] = p.s[n].addr - (sl.addr - starts[i])
    lever = CL.relocate(plan1.cmds, rt.place.relocator(phys))
    changed = [
        i for i, (x, y) in enumerate(zip(plan0.cmds, plan1.cmds, strict=True)) if K.encode(x) != K.encode(y)
    ]
    assert all(ar.run_cmds[i].op == lever[i].op != C.OP_NOP for i in changed), (
        "a changed record runs on the ARM"
    )
    default_recs = {i: ar.run_cmds[i] for i in changed}

    def chunk(recs: dict[int, K.Cmd]):
        for i, c in recs.items():
            ar.run_cmds[i] = c
            rt.mem.write(ar.list_addr + i * C.REC_BYTES, K.encode(c))
            rt.mem.flush(ar.list_addr + i * C.REC_BYTES, C.REC_BYTES)
        assert not K.validate_list(ar.run_cmds)
        step = D.StepIp(rt.ip, rt.mem, a.prt, ar.run_cmds)
        ip, rt.ip = rt.ip, step
        try:
            row = CL.replay(policy, [frame])[0]
        finally:
            rt.ip = ip
        return row, step.profile

    out: dict = {"levers": {"pv1_addd": a.pv1_addd, "steps_down_xpitch": a.steps_down_xpitch,
                            "lm_down_xpitch": a.lm_down_xpitch, "xpitch": xpitch_spec(a.xpitch)},
           "changed_records": len(changed)}  # fmt: skip
    try:
        r0, prof0 = chunk(default_recs)
        r1, prof1 = chunk({i: lever[i] for i in changed})
    except D.HangLocated as h:
        print(f"HANG LOCATED: {h}\n{json.dumps(h.record, indent=1)}", flush=True)
        os._exit(EXIT_HANG)  # the IP is busy: buffers kept, reload the overlay
    for i, c in default_recs.items():  # back to the default list
        ar.run_cmds[i] = c
        rt.mem.write(ar.list_addr + i * C.REC_BYTES, K.encode(c))
        rt.mem.flush(ar.list_addr + i * C.REC_BYTES, C.REC_BYTES)
    c0 = {i: cy for i, _, _, cy in prof0}
    c1 = {i: cy for i, _, _, cy in prof1}
    by_note: dict[str, list[int]] = {}
    for i in changed:
        v = by_note.setdefault(plan0.cmds[i].note, [0, 0])
        v[0] += c0.get(i, 0)
        v[1] += c1.get(i, 0)
    equal = bool(torch.equal(r0["_chunk"], r1["_chunk"]))
    out["chunk_equal"] = equal
    out["cycles_total"] = [sum(c0.values()), sum(c1.values())]
    out["by_note"] = {k: {"default": v[0], "levers": v[1], "saved": v[0] - v[1]} for k, v in by_note.items()}
    out["pl_clock_mhz"] = rt.clock_mhz
    out["max_abs_diff_normalized"] = [r0["max_abs_diff_normalized"], r1["max_abs_diff_normalized"]]
    rt.close()
    print(json.dumps(out, indent=1, default=str))
    if a.json:
        Path(a.json).write_text(json.dumps(out, indent=1, default=str))
    print(f"{'PASS' if equal else 'FAIL'}: levers chunk == default chunk: {equal}")
    return 0 if equal else 1


# ---------------------------------------------------------------- main
def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("cmd", choices=["p1", "p2", "p3", "p4", "all", "full"])
    ap.add_argument("--reps", type=int, default=5, help="starts of each probe record")
    ap.add_argument("--overlay-loaded", action="store_true", help="I loaded the list-mode overlay this boot")
    ap.add_argument("--timeout", type=float, default=5.0, help="seconds without ap_done = hung")
    ap.add_argument(
        "--per-record-timeout", dest="prt", type=float, default=2.0, help="step mode: s per record"
    )
    ap.add_argument("--json", help="write the results here")
    ap.add_argument("--mock", action="store_true", help="the laptop: cmdlist's mock IP (no silicon cycles)")
    ap.add_argument("--model", help="full: the -12392 checkpoint directory")
    ap.add_argument("--batches", help="full: frame_*.pt directory (the first frame is used)")
    ap.add_argument("--pv1-addd", action="store_true", help="full: contract_plan OPT pv1_addd")
    ap.add_argument("--steps-down-xpitch", type=int, default=0, help="full: OPT steps_down_xpitch (bytes)")
    ap.add_argument("--lm-down-xpitch", type=int, default=0, help="full: OPT lm_down_xpitch (bytes)")
    ap.add_argument("--xpitch", default="", help="full: l15 X-pitch levers, xp=B | xpall=B | xp.<family>=B, comma separated")
    a = ap.parse_args(argv)
    if a.cmd == "full":
        if not (a.model and a.batches):
            ap.error("full needs --model and --batches")
        return full(a)
    keep = False
    if a.mock:
        from fpga.board.cmdlist import Executor, FakeCma, PhysMemory

        mem = PhysMemory()
        buf = FakeCma().allocate(D.SCRATCH_BYTES + DATA_BYTES)
        mem.add_buffer(buf)
        ip = D.RegIp(D.MockFaultMmio(Executor(mem, fe="kernels")), timeout=3600.0, poll_sleep=0)
        base, xb, mhz = buf.paddr, None, None
    else:
        if os.name != "posix" or (hasattr(os, "geteuid") and os.geteuid() != 0):
            sys.exit("run on the board as root (sudo), or use --mock on the laptop")
        from fpga.board.xrtmem import Mmio, XrtDevice

        D._board_guard(a)
        if D.other_engine_procs():
            sys.exit(f"another process drives float_top ({D.other_engine_procs()}): stop it first")
        xb = XrtDevice().allocate(D.SCRATCH_BYTES + DATA_BYTES)
        mem, base = D.BufWindow(xb.physical_address, xb.array, xb), xb.physical_address
        ip = D.RegIp(Mmio(D.IP_BASE, D.IP_SPAN), timeout=a.timeout)
        mhz = D.clock_report()["mhz"]
    out: dict = {"pl_clock_mhz": mhz, "reps": a.reps, "results": []}
    try:
        tw = D.throwaway(ip, mem, base)
        if not tw["ok"]:
            print(f"FAIL: throwaway {tw}")
            return 1
        probes = {"p1": p1, "p2": p2, "p3": p3, "p4": p4}
        for name in ("p1", "p2", "p3", "p4") if a.cmd == "all" else (a.cmd,):
            t0 = time.perf_counter()
            r = probes[name](ip, mem, base + D.SCRATCH_BYTES, a)
            r["seconds"] = round(time.perf_counter() - t0, 2)
            out["results"].append(r)
            print(json.dumps(r, default=str), flush=True)
    except TimeoutError as e:
        keep = True  # the IP may still write the buffer: never free it
        print(f"FAIL: a probe record hung ({e}); buffer kept; reload the overlay (load_overlay.py)")
        return EXIT_HANG
    finally:
        if xb is not None and not keep:
            xb.free()
    if a.json:
        Path(a.json).write_text(json.dumps(out, indent=1, default=str))
    ok = all(r.get("outputs_equal_across_pitches", True) and r.get("ob_equal", True) for r in out["results"])
    print(f"{'PASS' if ok else 'FAIL'}: probes {a.cmd} (cycles above; outputs equal where checked)")
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
