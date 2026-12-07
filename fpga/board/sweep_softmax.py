"""Hang sweep for the list-mode SOFTMAX unit on the board (the -12392 chunk's record 7, "vision:softmax").

Single-record lists [SOFTMAX F_QOUT, END] with record 7's layout (K = 256, A pitch 1024, C pitch 512, F pitch 0,
p0 = 1.0) at growing B, one start each with a short timeout. Prints per case: N, B, strides, finished / HUNG,
ap_return, the status block's cycle counter and wall time. Stops at the first hang and prints RELOAD NEEDED (a
hung float_top stays busy until the overlay is reloaded). The outputs are not checked (inputs are random scores).

Conventions as fpga/board/diag_list.py: the board guard (FPGA manager operating, a float*.bit in PYNQ's state or
--overlay-loaded), no other process driving float_top, and the throwaway list first (after any reset / reload /
timeout, CONTRACT.md 8). A buffer the IP may still write after a timeout is never freed.

    sudo <venv>/bin/python fpga/board/sweep_softmax.py --overlay-loaded [--timeout 3] [--quick]
"""

from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
for _p in (ROOT, ROOT / "fpga" / "kernels"):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))
import contract as K  # noqa: E402
from contract import C  # noqa: E402
from fpga.board import diag_list as D  # noqa: E402

KC = 256  # keys (record 7)
APITCH, CPITCH = 4 * KC, 2 * KC  # 1024, 512: contiguous rows, as record 7
B_MAX = 24
# (N, B, stride multiplier): record 7 is N = 256 with strides = N * pitch (mult 1); mult 2 leaves a gap per item
# a case: (N, B, stride multiplier, K)
CASES = [(256, b, 1, KC) for b in (1, 2, 3, 4, 8, 16, 24)] + [(128, 24, 1, KC), (64, 24, 1, KC), (256, 24, 2, KC),
                                                             (256, 2, 2, KC)]
QUICK = [(256, 1, 1, KC), (256, 2, 1, KC), (256, 24, 1, KC)]


def layout(N: int, B: int, mult: int, Kc: int = KC):
    a_s, c_s, f_s = mult * N * 4 * Kc, mult * N * 2 * Kc, mult * 4 * K.pad4(N)
    return a_s, c_s, f_s


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--overlay-loaded", action="store_true", help="the list-mode overlay is loaded (load_overlay.py)")
    ap.add_argument("--read-ctrl", action="store_true", help="run even if another engine process is listed")
    ap.add_argument("--timeout", type=float, default=3.0, help="seconds per start")
    ap.add_argument("--quick", action="store_true", help="only N=256 at B = 1, 2, 24")
    ap.add_argument("--case", action="append", default=[], metavar="N,B[,K[,MULT]]",
                    help="a custom case (repeatable; replaces the default list): rows N, items B, keys K (default 256),"
                    " stride multiplier MULT (default 1)")
    ap.add_argument("--no-throwaway", action="store_true", help="skip the throwaway list (not recommended)")
    args = ap.parse_args(argv)
    from fpga.board.xrtmem import Mmio, XrtDevice

    D._board_guard(args)
    procs = D.other_engine_procs()
    if procs and not args.read_ctrl:
        sys.exit(f"another process drives float_top ({procs}): stop it first (or --read-ctrl)")
    mmio = Mmio(D.IP_BASE, D.IP_SPAN)
    ctrl = mmio.read(C.REG_AP_CTRL)
    if not ctrl & 0x4:
        print(f"float_top is not idle (AP_CTRL 0x{ctrl:x}): RELOAD NEEDED (load_overlay.py), then rerun")
        return 2
    ip = D.RegIp(mmio, timeout=args.timeout)
    cases = QUICK if args.quick else CASES
    if args.case:
        cases = []
        for c in args.case:
            v = [int(x) for x in c.split(",")]
            n, b = v[0], v[1]
            kk = v[2] if len(v) > 2 else KC
            mm = v[3] if len(v) > 3 else 1
            cases.append((n, b, mm, kk))
    # one buffer for every case: list page, status page, A, C, F (the largest case)
    a_max = max(layout(n, b, m, kk)[0] * b for n, b, m, kk in cases)
    c_max = max(layout(n, b, m, kk)[1] * b for n, b, m, kk in cases)
    f_max = max(layout(n, b, m, kk)[2] * b for n, b, m, kk in cases)
    off_a = 8192
    off_c = off_a + -(-a_max // 4096) * 4096
    off_f = off_c + -(-c_max // 4096) * 4096
    total = off_f + -(-f_max // 4096) * 4096
    dev = XrtDevice()
    keep = False
    tw = None
    xb = dev.allocate(total)
    try:
        if not args.no_throwaway:
            tw, win_tw = D._xrt_scratch()
            try:
                r = D.throwaway(ip, win_tw, tw.physical_address)
            except TimeoutError as e:
                keep = True
                print(f"HUNG: the throwaway list itself ({e}). RELOAD NEEDED")
                return 2
            print(f"throwaway: {'ok' if r['ok'] else 'NOT OK'} ap_return {r['ap_return']} ({r['seconds']} s)", flush=True)
            if not r["ok"]:
                print("throwaway result unexpected: stopping")
                return 1
        base = xb.physical_address
        win = D.BufWindow(base, xb.array, xb)
        rng = np.random.default_rng(0)
        scores = (rng.standard_normal(a_max // 4) * 4).astype(np.float32)
        win.write(base + off_a, scores.tobytes())
        win.flush(base + off_a, a_max)
        print(f"buffer 0x{base:x}, {total / 2**20:.1f} MB; timeout {args.timeout} s per start", flush=True)
        print(f"{'K':>4} {'N':>4} {'B':>3} {'A stride':>9} {'C stride':>9} {'F stride':>8}  result    ap_return  cycles      wall_s")
        for N, B, mult, Kc in cases:
            a_s, c_s, f_s = layout(N, B, mult, Kc)
            cmd = K.Cmd(C.OP_SOFTMAX, C.F_QOUT, 7, 0, Kc, N, B,
                        {"A": K.Slot(base + off_a, 4 * Kc, a_s), "C": K.Slot(base + off_c, 2 * Kc, c_s),
                         "F": K.Slot(base + off_f, 0, f_s)},
                        {C.P_EPS: K.f32bits(1.0)})  # fmt: skip
            lst = [cmd, K.Cmd(C.OP_END, 0, 0xE0D)]
            bad = K.validate_list(lst)
            if bad:
                print(f"{Kc:>4} {N:>4} {B:>3} invalid record: {bad}")
                continue
            win.write(base, bytes(4096))
            win.write(base, K.encode_list(lst))
            win.write(base + 4096, bytes(C.STATUS_BYTES))
            win.flush(base, 4096 + C.STATUS_BYTES)
            t0 = time.perf_counter()
            try:
                r = ip.run(base, base + 4096)
            except TimeoutError:
                keep = True
                print(f"{Kc:>4} {N:>4} {B:>3} {a_s:>9} {c_s:>9} {f_s:>8}  HUNG      -          -           >{args.timeout}")
                print("RELOAD NEEDED (load_overlay.py), then `diag_list.py throwaway` before any other work")
                return 3
            dt = time.perf_counter() - t0
            win.invalidate(base + 4096, C.STATUS_BYTES)
            st = K.parse_status(win.read(base + 4096, C.STATUS_BYTES))
            ok = r == ((1 << 8) | C.ST_END) and st["code"] == "END" and st["magic_ok"]
            res = "finished" if ok else "ODD"
            print(f"{Kc:>4} {N:>4} {B:>3} {a_s:>9} {c_s:>9} {f_s:>8}  {res:9s} 0x{r:<8x} {st['cycles']:<11} {dt:.4f}",
                  flush=True)
            if not ok:
                print(f"   status {st}")
        print("all cases finished (no hang)")
        return 0
    finally:
        if not keep:
            xb.free()
            if tw is not None:
                tw.free()


if __name__ == "__main__":
    sys.exit(main())
