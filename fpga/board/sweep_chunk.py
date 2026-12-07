"""Map every hanging record of the real -12392 chunk on silicon: step mode, one record per start, with skips.

diag_list.py locate-chunk stops at the FIRST record whose one-record start never ends. This replays the same chunk
(the same ListRuntime set-up: the first frame of --batches through the installed list path) one record per start,
but never starts the records named by --skip / --skip-class / --start, so the next hang further in can be found
after a known one. On a hang it prints the record (index, decode, op / flags / K / N / B / M, note, its class and
how many of the chunk's records share that class) and exits with EXIT_HANG (os._exit: the IP is busy, buffers are
kept; reload the overlay before anything else). When every started record finishes it prints the per-record
profile and exits 0 (all records ran, chunk compared with the reference), EXIT_SKIPPED_DONE (some were skipped).

    sudo <venv> fpga/board/sweep_chunk.py --model <ckpt> --batches <dir> --overlay-loaded --skip-class 7
             [--skip 12,40] [--skip-class 7 --skip-class 31] [--start 120] [--per-record-timeout 2]
             [--json logs/sweep_chunk.json]
    <venv> fpga/board/sweep_chunk.py --classes [--skip-class 7]   # the laptop: the chunk's record classes
                                                                    #   (no policy, no IP)

A class is (op, flags, K, N, B) of a record (M, addresses and params are not part of it): --skip-class i skips
every record of the class of record i.

Skipped records do not write their outputs, so every record that reads (directly or through later records) an
output of a skipped record runs on stale inputs: whatever the buffer held before (zeros, the throwaway, or the
previous record's data). That is fine for hang detection: the sequencer's and the units' control flow depends on
the record fields (op, flags, M / K / N / B, pitches, strides), not on the data. What is NOT checked then: the
outputs of every record from the first skipped index on, and the chunk itself (x_t; it may even be NaN / Inf).
With nothing skipped the chunk is compared with the frame's reference (max |chunk - ref|, normalized).

The rules of diag_list.py hold: the board guard (FPGA manager operating, a float*.bit in PYNQ's state or
--overlay-loaded), no other process driving float_top, the throwaway list first. The PL clock is never set
(ListRuntime(clock_mhz=None): read back only).
"""

from __future__ import annotations

import argparse
import json
import os
import struct
import sys
import time
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
for _p in (ROOT, ROOT / "fpga" / "kernels"):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))
import contract as K  # noqa: E402
from contract import C  # noqa: E402
from fpga.board import diag_list as D  # noqa: E402

EXIT_HANG = 2  # a record hung (the IP is busy: reload the overlay)
EXIT_SKIPPED_DONE = 4  # every started record finished, but some were skipped (outputs not checked)
EXIT_FAIL = 1  # set-up failed / the chunk did not end as expected


def rec_class(c: K.Cmd) -> tuple:
    return (C.opnames.get(c.op, hex(c.op)), c.flags, c.K, c.N, c.B)


def class_str(k: tuple) -> str:
    op, fl, Kc, N, B = k
    names = "|".join(n for v, n in sorted(C.flagnames.items()) if fl & v) or "-"
    return f"{op} flags={names}(0x{fl:x}) K={Kc} N={N} B={B}"


def parse_ints(vals: list[str]) -> list[int]:
    out = []
    for v in vals:
        for x in v.replace(" ", "").split(","):
            if x:
                out.append(int(x))
    return out


def skip_set(cmds: list[K.Cmd], skip: list[int], skip_class: list[int], start: int) -> tuple[set[int], list]:
    """Indices never started (never the END record), and the skipped classes."""
    end = len(cmds) - 1
    classes = [rec_class(cmds[i]) for i in skip_class]
    out = {i for i in skip if 0 <= i < end} | set(range(min(start, end)))
    cs = set(classes)
    out |= {i for i, c in enumerate(cmds[:end]) if rec_class(c) in cs}
    return out, classes


class SkipStepIp:
    """cmdlist.ListIp drop-in (as diag_list.StepIp): every free-running start becomes one step-mode start per
    record, except the records in `skip`, which are passed over without a start (their outputs are not
    written). A start that never ends raises diag_list.HangLocated. At the end of the range (END, or a
    YIELD) the status block's done count is rewritten to the records walked (run + skipped), so cmdlist's
    per-chunk check passes."""

    def __init__(self, ip, mem, per_record_timeout: float, cmds: list[K.Cmd], skip: set[int], progress: int = 0):
        self.ip, self.mem, self.per_record_timeout, self.cmds, self.skip = ip, mem, per_record_timeout, cmds, skip
        self.mmio, self.lock, self.timeout = ip.mmio, ip.lock, ip.timeout
        self.profile: list[tuple[int, str, int, int]] = []
        self.starts, self.skipped, self.progress = 0, 0, progress
        self.t0 = time.perf_counter()

    def _status(self, status_addr: int) -> dict:
        self.mem.invalidate(status_addr, C.STATUS_BYTES)
        return K.parse_status(self.mem.read(status_addr, C.STATUS_BYTES))

    def _finish(self, status_addr: int, nxt: int, code: int, done: int) -> int:
        """Make the status block say what a free-running start over the range would have said."""
        raw = bytearray(self.mem.read(status_addr, C.STATUS_BYTES))
        struct.pack_into("<I", raw, 0, code)
        struct.pack_into("<I", raw, 4, nxt)
        struct.pack_into("<I", raw, 12, done)
        self.mem.write(status_addr, bytes(raw))
        self.mem.flush(status_addr, C.STATUS_BYTES)
        return (nxt << 8) | code

    def run(self, list_addr: int, status_addr: int, first: int = 0, step: bool = False) -> int:
        if step:
            return self.ip.run(list_addr, status_addr, first, True)
        idx, done = first, 0
        while True:
            if idx in self.skip:
                self.skipped += 1
                done += 1
                if self.cmds[idx].flags & C.F_YIELD:  # the range ends at a yield: the caller resumes at idx + 1
                    return self._finish(status_addr, idx + 1, C.ST_YIELD, done)
                idx += 1
                continue
            saved, self.ip.timeout = self.ip.timeout, self.per_record_timeout
            try:
                r = self.ip.run(list_addr, status_addr, idx, True)
            except TimeoutError as e:
                exp = self.cmds[idx] if idx < len(self.cmds) else None
                try:
                    self.mem.invalidate(list_addr + idx * C.REC_BYTES, C.REC_BYTES)
                    rec = D.describe_record(self.mem.read(list_addr + idx * C.REC_BYTES, C.REC_BYTES), idx, exp)
                except Exception as e2:  # noqa: BLE001
                    rec = {"index": idx, "error": f"{type(e2).__name__}: {e2}"}
                raise D.HangLocated(idx, rec, self.per_record_timeout) from e
            finally:
                self.ip.timeout = saved
            self.starts += 1
            nxt, code = r >> 8, r & 0xFF
            st = self._status(status_addr)
            done += st["done"]
            if st["done"]:
                self.profile.append((idx, st["last_op"], st["tag"], st["cycles"]))
            if self.progress and self.starts % self.progress == 0:
                print(f"  ... record {idx} done ({self.starts} starts, {self.skipped} skipped,"
                      f" {time.perf_counter() - self.t0:.1f} s)", flush=True)
            if code == C.ST_STEP:
                idx = nxt
                continue
            if code not in (C.ST_END, C.ST_YIELD):  # a fault: hand it to cmdlist as it is
                return r
            return self._finish(status_addr, nxt, code, done)


def cmd_classes(args) -> int:
    from fpga.board.cmdlist import build_plan

    plan, _ = build_plan(variant=args.variant)
    cmds = plan.cmds
    cnt = Counter(rec_class(c) for c in cmds)
    first = {}
    for i, c in enumerate(cmds):
        first.setdefault(rec_class(c), i)
    skip, classes = skip_set(cmds, parse_ints(args.skip), parse_ints(args.skip_class), args.start)
    rows = [{"class": class_str(k), "first": first[k], "count": n, "skipped": k in set(classes),
             "notes": sorted({c.note for c in cmds if rec_class(c) == k})[:6]}
            for k, n in sorted(cnt.items(), key=lambda kv: first[kv[0]])]  # fmt: skip
    for r in rows:
        print(f"{r['first']:>5} x{r['count']:<4} {'SKIP ' if r['skipped'] else '     '}{r['class']}  {r['notes']}")
    print(f"{len(cmds)} records, {len(cnt)} classes; skip set {len(skip)} records")
    if args.json:
        Path(args.json).write_text(json.dumps(rows, indent=1))
    return 0


def cmd_sweep(args) -> int:
    import torch
    from lerobot.policies.smolvla.modeling_smolvla import SmolVLAPolicy

    from fpga.board.cmdlist import ListRuntime, install, replay

    if not args.mock_backend:
        D._board_guard(args)
        if D.other_engine_procs():
            sys.exit(f"another process drives float_top ({D.other_engine_procs()}): stop it first")
    torch.set_num_threads(args.threads)
    files = sorted(Path(args.batches).glob("frame_*.pt"))
    if not files:
        sys.exit(f"no frame_*.pt in {args.batches}")
    frame = torch.load(files[0], weights_only=False)
    policy = SmolVLAPolicy.from_pretrained(args.model).to("cpu").eval()
    backend = "mock" if args.mock_backend else "xrt"
    rt = ListRuntime(policy, backend=backend, arenas=1, arm_fp32=args.arm_fp32, variant=args.variant,
                     clock_mhz=None)  # fmt: skip  (never sets the clock: read back only)
    install(policy, rt)
    cmds = rt.arenas[0].run_cmds
    skip, classes = skip_set(cmds, parse_ints(args.skip), parse_ints(args.skip_class), args.start)
    cnt = Counter(rec_class(c) for c in cmds)
    print(f"PL clock 0 read back: {rt.clock_mhz} MHz; {len(cmds)} records; skipping {len(skip)}"
          f" (classes {[class_str(k) + f' x{cnt[k]}' for k in classes]}, --skip {parse_ints(args.skip)},"
          f" --start {args.start})", flush=True)  # fmt: skip
    if skip:
        print(f"NOT CHECKED: outputs of records >= {min(skip)} (stale inputs after the first skipped record)"
              " and the chunk", flush=True)  # fmt: skip
    sb = rt.cma.allocate(D.SCRATCH_BYTES)
    rt.place.buffers.append(sb)
    rt.mem.add_buffer(sb)
    tw = D.throwaway(rt.ip, rt.mem, sb.paddr)
    print(f"throwaway before the sweep: ok={tw['ok']} ap_return {tw['ap_return']}", flush=True)
    if not tw["ok"]:
        print("FAIL: the throwaway list did not end cleanly")
        return EXIT_FAIL
    step = SkipStepIp(rt.ip, rt.mem, args.per_record_timeout, cmds, skip, args.progress)
    rt.ip = step
    t0 = time.perf_counter()
    result: dict = {"skip_classes": [class_str(k) for k in classes], "skip_count": len(skip),
                    "skip": parse_ints(args.skip), "skip_class_index": parse_ints(args.skip_class),
                    "start": args.start, "pl_clock_mhz": rt.clock_mhz}  # fmt: skip
    err = None
    try:
        rows = replay(policy, [frame], verbose=False)
    except D.HangLocated as h:
        k = rec_class(cmds[h.index])
        same = [i for i, c in enumerate(cmds) if rec_class(c) == k]
        rec = h.record | {"class": class_str(k), "class_count": len(same), "class_indices": same[:40],
                          "starts_before": step.starts, "skipped_before": step.skipped}  # fmt: skip
        print(f"HANG at record {h.index}: {class_str(k)} M={cmds[h.index].M} note {cmds[h.index].note!r};"
              f" class has {len(same)} records (first {same[:12]})", flush=True)  # fmt: skip
        print(json.dumps(rec, indent=1, default=str), flush=True)
        result |= {"result": "HANG", "hang": rec, "seconds": round(time.perf_counter() - t0, 1)}
        if args.json:
            Path(args.json).write_text(json.dumps(result, indent=1, default=str))
        print("The IP is busy: buffers are kept. Reload the overlay (load_overlay.py) before anything else.",
              flush=True)
        os._exit(EXIT_HANG)  # no close(): it would wait for an idle that never comes
    except Exception as e:  # noqa: BLE001 - with skips the chunk may be NaN / fail cmdlist's checks
        err = f"{type(e).__name__}: {e}"
        rows = None
    prof = D.profile_summary(step.profile, rt.clock_mhz, cmds)
    result |= {"result": "ALL STARTED RECORDS FINISHED", "starts": step.starts, "skipped": step.skipped,
               "seconds": round(time.perf_counter() - t0, 1), "profile": prof, "chunk_error": err}  # fmt: skip
    if rows is not None:
        result["max_abs_diff_normalized"] = rows[0]["max_abs_diff_normalized"]
    print(json.dumps({k: v for k, v in result.items() if k != "profile"}, indent=1, default=str))
    print(json.dumps(prof, indent=1, default=str))
    if args.json:
        Path(args.json).write_text(json.dumps(result | {"per_record": step.profile}, indent=1, default=str))
    rt.ip = step.ip
    rt.close()
    if skip:
        print(f"DONE: {step.starts} records started, all finished; {step.skipped} skipped (outputs not checked)")
        return EXIT_SKIPPED_DONE
    ok = err is None and rows is not None and rows[0]["max_abs_diff_normalized"] < 0.05
    print(f"{'PASS' if ok else 'FAIL'}: every record finished; chunk max |diff| "
          f"{rows[0]['max_abs_diff_normalized'] if rows else None} ({err or 'no error'})")  # fmt: skip
    return 0 if ok else EXIT_FAIL


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--classes", action="store_true", help="print the chunk's record classes (laptop; no IP)")
    ap.add_argument("--model", help="the -12392 checkpoint directory")
    ap.add_argument("--batches", help="frame_*.pt directory (the first frame is used)")
    ap.add_argument("--skip", action="append", default=[], help="record indices never started (comma list)")
    ap.add_argument("--skip-class", action="append", default=[],
                    help="skip every record of the class (op, flags, K, N, B) of this index (comma list)")
    ap.add_argument("--start", type=int, default=0, help="skip every record before this index")
    ap.add_argument("--per-record-timeout", type=float, default=2.0)
    ap.add_argument("--progress", type=int, default=500, help="print a line every N starts (0: never)")
    ap.add_argument("--json", help="write the result here")
    ap.add_argument("--overlay-loaded", action="store_true", help="I loaded the list-mode overlay this boot")
    ap.add_argument("--arm-fp32", action="store_true")
    ap.add_argument("--threads", type=int, default=3)
    ap.add_argument("--variant", choices=["lean", "fused"], default="lean")
    ap.add_argument("--mock-backend", action="store_true", help="the laptop (slow: emulators)")
    args = ap.parse_args(argv)
    K.set_variant(args.variant == "fused")
    if args.classes:
        return cmd_classes(args)
    if not (args.model and args.batches):
        ap.error("--model and --batches are needed (or --classes)")
    if not args.mock_backend and os.name == "posix" and os.geteuid() != 0:
        sys.exit("run on the board as root")
    return cmd_sweep(args)


if __name__ == "__main__":
    sys.exit(main())
