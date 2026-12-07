"""Bring-up diagnostics for the command-list float_top on the KR260 (fpga/kernels/CONTRACT.md 3.x).

Run as root on the board with the list-mode overlay loaded (load_overlay.py). show/throwaway/locate-check need
only numpy (PYNQ's Python or the LeRobot venv); recover, locate-chunk and --mock need torch (LeRobot venv).

    sudo <py> fpga/board/diag_list.py show [--expect-mhz 250]  # registers, ap_return, M/K/N, status block,
                                                            #   stop record, PL clock, temperatures
    sudo <py> fpga/board/diag_list.py throwaway             # after any reset / reload / timeout: one small
                                                            #   known list (QUANT_X, GEMM N=1, NORM, END)
    sudo <venv> fpga/board/diag_list.py recover --expect-mhz 250  # throwaway, then the list engine check
    sudo <py> fpga/board/diag_list.py locate-check          # the 4-record list in step mode
    sudo <venv> fpga/board/diag_list.py locate-chunk --model <ckpt> --batches <dir> --clock-mhz 250
                                                            # one chunk in step mode: which record hangs, or
                                                            #   per-record cycles, step == run bit for bit
    <venv> fpga/board/diag_list.py --mock hang              # the laptop: the whole hang / reset / throwaway /
                                                            #   locate flow on cmdlist's mock IP

What each piece is for:
  - AP_CTRL (0x00): bit 0 start, 1 done (CLEAR ON READ), 2 idle, 3 ready (clear on read), 7 auto_restart.
    Reading it steals an ap_done another process is polling for, so `show` does not read it while a policy
    server, selftest or check is running (it says so;
    --read-ctrl overrides, e.g. when that process timed out).
  - AP_RETURN (0x10) = (next index << 8) | status code; M (0x60) = 0xA5 << 24 | step << 23 | first index;
    K (0x68) = list base >> 4; N (0x70) = status block >> 4. They hold the last start's values, so they say
    which list was started where, even from another process.
  - The status block (48 B at N << 4) is written once, when a start ends. While the IP is busy it still holds
    the previous start's result ("starts" tells them apart). A hung list therefore says only where its start
    began (M's first index), not which record it is on: `locate-chunk` replays the chunk one record per start
    (step mode, CONTRACT.md 3.1) and the record whose start never ends is the one.
  - Physical RAM through /dev/mem (another process's status block and list) may be refused by the kernel
    (CONFIG_STRICT_DEVMEM: unknown on this image); then `show` says so and only the registers are decoded.
  - Touching 0xA000_0000 with no float_top behind it (no overlay, or another app loaded) can hang the CPU,
    so the registers are read only when the FPGA manager says "operating" and --overlay-loaded is given or
    PYNQ's state names a float*.bit.

The throwaway list (CONTRACT.md 8 / fpga/hls/int16_linear.h "C16_STATE"): the round-2 GEMM unit keeps its
operand delay lines in static registers and relies on every call ending with zeros shifted through them. An
ap_rst in the middle of a call breaks that, and the next call's first block is wrong. So after ANY reset,
overlay reload or timeout, run one small known list and discard its outputs (throwaway()); only then run work
whose bits matter. A fresh configuration starts from zero, but the throwaway costs ~1 ms, so it is run
anyway. Whether the other units keep such state is unknown; the throwaway also runs QUANT_X and NORM.
"""

from __future__ import annotations

import argparse
import glob
import json
import mmap
import os
import re
import struct
import sys
import threading
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
for _p in (ROOT, ROOT / "fpga" / "kernels"):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))
import contract as K  # noqa: E402
from contract import C  # noqa: E402

IP_BASE, IP_SPAN = 0xA0000000, 0x10000  # = runtime.IP_BASE / IP_SPAN (build_bd.tcl's address map)
SCRATCH_BYTES = 64 << 10  # throwaway / check buffer
# byte offsets in the scratch buffer (the same layout as cmdlist._CK: list, status, then one 4 KB page each)
SC = dict(lst=0, status=4096, x=8192, xq=12288, stok=16384, w=20480, srow=28672, bias=32768, y=36864,
          ln=40960, z=45056, zs=49152)  # fmt: skip
TW_M, TW_K, TW_N = 64, 64, 1  # throwaway GEMM: N = 1 (int16_linear.h: "run one call with N = 1")
# processes that poll AP_CTRL (their ap_done must not be stolen by a read here)
ENGINE_PROCS = ("serve_policy_fpga.py", "run_smolvla.py", "check_engine.py", "engine_server.py",
                "profile_engine.py", "profile_arm.py", "load_overlay.py")  # fmt: skip
CTRL_BITS = {0: "start", 1: "done", 2: "idle", 3: "ready", 7: "auto_restart", 9: "interrupt"}
OVERLAY_MARKER = (
    "/run/float_top_overlay.json"  # written by load_overlay.py (build/brief/board_kit_proposed.diff)
)
PYNQ_STATE_GLOB = "/usr/local/share/pynq-venv/lib/python3*/site-packages/pynq/pl_server/*.json"


# ---------------------------------------------------------------- registers
def read_regs(mmio, read_ctrl: bool = True) -> dict[str, int | None]:
    """Raw register values. AP_CTRL is read only with read_ctrl (it clears ap_done / ap_ready)."""
    r: dict[str, int | None] = {"AP_CTRL": mmio.read(C.REG_AP_CTRL) if read_ctrl else None}
    for name, off in (("GIE", C.REG_GIE), ("IER", C.REG_IER), ("ISR", C.REG_ISR),
                      ("AP_RETURN", C.REG_AP_RETURN),
                      ("M", C.REG_M), ("K", C.REG_K), ("N", C.REG_N)):  # fmt: skip
        r[name] = mmio.read(off)
    for name, off in (("w0", C.REG_W0), ("w1", C.REG_W1), ("w2", C.REG_W2), ("w3", C.REG_W3),
                      ("xmem", C.REG_XMEM), ("ymem", C.REG_YMEM)):  # fmt: skip
        r[name] = mmio.read(off) | (mmio.read(off + 4) << 32)
    return r


def decode_ctrl(v: int | None) -> dict:
    if v is None:
        return {"read": False}
    bits = {name: bool(v >> b & 1) for b, name in CTRL_BITS.items()}
    if bits["idle"]:
        state = "idle"
    elif bits["start"]:
        state = "busy (started, not idle: running or hung)"
    else:
        state = "not idle, not started (unexpected for ap_ctrl_hs)"
    return {"read": True, "raw": hex(v), **bits, "state": state}


def decode_regs(raw: dict) -> dict:
    """The registers as CONTRACT.md 3.1 defines them in list mode."""
    M, ret = raw["M"], raw["AP_RETURN"]
    nxt, code = K.parse_return(ret)
    ptr = {k: hex(raw[k]) for k in ("w0", "w1", "w2", "w3", "xmem", "ymem")}
    out = {
        "ap_ctrl": decode_ctrl(raw["AP_CTRL"]),
        "ap_return": {"raw": hex(ret), "next": nxt, "status": code},
        "mode": {
            "raw": hex(M),
            "magic_ok": M >> 24 == C.MODE_MAGIC,
            "step": bool(M >> C.MODE_STEP_BIT & 1),
            "first": M & C.MAX_INDEX,
        },
        "list_base": hex(raw["K"] << 4),
        "status_addr": hex(raw["N"] << 4) if raw["N"] else "none (N = 0)",
        "pointers_zero": all(raw[k] == 0 for k in ptr),
        "interrupts": {"GIE": raw["GIE"], "IER": raw["IER"], "ISR": raw["ISR"]},
    }
    if not out["pointers_zero"]:
        out["pointers"] = ptr  # list mode needs them all 0 (CONTRACT.md 3.1)
    if not out["mode"]["magic_ok"] and M:
        out["mode"]["note"] = "M without 0xA5: a per-call start (the list IP answers ST_NO_LEGACY)"
    if ret == 1:
        out["ap_return"]["note"] = "1: the shipped per-call float_top refusing a list start (wrong bitstream)"
    return out


# ---------------------------------------------------------------- records and the status block
def describe_record(raw: bytes, index: int | None = None, expected: K.Cmd | None = None) -> dict:
    """One 256-byte record: decode status, fields, flags, slots, params, and the host's validate() verdict."""
    f = struct.unpack("<64I", raw[: C.REC_BYTES])
    st, c = K.decode(raw[: C.REC_BYTES])
    d: dict = {
        "index": index,
        "decode": "OK" if st == C.ST_END else C.stnames.get(st, hex(st)),  # what decode_hw would stop with
        "op_raw": hex(f[C.FLD_OP] & 0xFF),
        "magic_raw": hex((f[C.FLD_OP] >> 8) & 0xFF),
        "tag": f[C.FLD_TAG],
    }
    if st == C.ST_BAD_CHECK:
        x = C.CHECK_SEED
        for v in f[: C.CHECK_FIELD]:
            x ^= v
        d["check"] = {"stored": hex(f[C.CHECK_FIELD]), "computed": hex(x)}
    if st == C.ST_BAD_VERSION:
        d["version"] = hex(f[C.FLD_VERSION])
    if c is not None:
        d |= {
            "op": C.opnames.get(c.op, hex(c.op)),
            "flags": [n for v, n in sorted(C.flagnames.items()) if c.flags & v] or [],
            "flags_raw": hex(c.flags),
            "M": c.M,
            "K": c.K,
            "N": c.N,
            "B": c.B,
            "slots": {
                n: {"addr": hex(s.addr), "pitch": s.pitch, "stride": s.stride}
                for n, s in c.s.items()
                if not s.zero()
            },  # fmt: skip
            "params": {f"p{i}": hex(v) for i, v in sorted(c.p.items())},
        }
        if st == C.ST_END:
            me = K.validate(c)
            d["host_validate"] = C.menames.get(me, hex(me))
    if expected is not None:
        d["note"] = expected.note
        d["equals_built_record"] = raw[: C.REC_BYTES] == K.encode(expected)
    return d


def decode_status(blob: bytes) -> dict:
    st = K.parse_status(blob)
    w = struct.unpack("<12I", blob[: C.STATUS_BYTES])
    st["raw_words"] = [hex(v) for v in w]
    st["blank"] = not any(w)
    return st


def stop_point(regs: dict, status: dict | None, read) -> dict:
    """Where the last start stopped and that record decoded. regs: decode_regs(); status: decode_status() or
    None; read(addr, n) -> bytes for the list (None: memory not readable)."""
    ctrl, ret = regs["ap_ctrl"], regs["ap_return"]
    base = int(regs["list_base"], 16)
    out: dict = {}
    if ctrl.get("read") and not ctrl["idle"]:
        first = regs["mode"]["first"]
        out["state"] = "busy"
        out["why"] = (
            f"the start at record {first} (list 0x{base:x}) has not ended: running or hung. The status block"
            " still holds the previous start's result. Which record it is on is not in any register: reload"
            " the"
            " overlay, run `diag_list.py throwaway`, then `diag_list.py locate-chunk` (step mode)."
        )
        idx = first
    else:
        idx = ret["next"]
        out["state"] = "idle" if ctrl.get("read") else "unknown (AP_CTRL not read)"
        out["ap_return_status"] = ret["status"]
        if ret["status"] in ("END", "YIELD", "STEP"):
            out["why"] = {
                "END": f"the list reached its END record ({idx}): no fault in that start",
                "YIELD": f"stopped at a YIELD; the next start resumes at {idx} (record {idx - 1} yielded)",
                "STEP": f"step mode: one record done, next {idx}",
            }[ret["status"]]
        else:
            out["why"] = f"stopped with {ret['status']} at record {idx} (that record is the failing one)"
    busy = out["state"] == "busy"
    out["start_index" if busy else "index"] = idx
    if status is not None:
        if status["blank"]:
            out["status_note"] = "the status block is all zero: no start has written it"
        elif not busy:
            consistent = status["code"] == ret["status"] and status["next"] == ret["next"]
            out["status_matches_ap_return"] = bool(consistent)
            if not consistent:
                out["status_note"] = "the status block and ap_return disagree: a stale block (not written?)"
        if not busy and status.get("mode_error") not in (None, "OK"):
            out["mode_error"] = status["mode_error"]
    if read is not None:
        try:  # busy: the record the hung start began at (not necessarily the one it hangs in)
            out["start_record" if busy else "record"] = describe_record(
                read(base + idx * C.REC_BYTES, C.REC_BYTES), idx
            )
        except Exception as e:  # noqa: BLE001 - a diagnostic: report and go on
            out["record"] = f"unreadable: {type(e).__name__}: {e}"
    return out


# ---------------------------------------------------------------- memory and the IP
class BufWindow:
    """read / write / flush / invalidate by physical address over one buffer (XRT buffer or mock Buf)."""

    def __init__(self, paddr: int, array: np.ndarray, sync=None):
        self.paddr, self.array, self.sync = paddr, array, sync

    def _off(self, addr: int, n: int) -> int:
        o = addr - self.paddr
        if o < 0 or o + n > len(self.array):
            raise IndexError(f"0x{addr:x} + {n} outside the buffer at 0x{self.paddr:x}")
        return o

    def read(self, addr: int, n: int) -> bytes:
        o = self._off(addr, n)
        return bytes(self.array[o : o + n])

    def write(self, addr: int, raw: bytes) -> None:
        o = self._off(addr, len(raw))
        self.array[o : o + len(raw)] = np.frombuffer(raw, np.uint8)

    def flush(self, addr: int, n: int) -> None:
        if self.sync is not None:
            self.sync.flush(self._off(addr, n), n)

    def invalidate(self, addr: int, n: int) -> None:
        if self.sync is not None:
            self.sync.invalidate(self._off(addr, n), n)


class DevMemReader:
    """Read-only physical RAM through /dev/mem (another process's list / status block). The kernel may refuse
    RAM mappings (CONFIG_STRICT_DEVMEM; unknown on this image): read() then raises PermissionError/OSError."""

    def __init__(self):
        self.fd = os.open("/dev/mem", os.O_RDONLY | os.O_SYNC)

    def read(self, addr: int, n: int) -> bytes:
        base = addr & ~0xFFF
        span = -(-(addr + n - base) // 4096) * 4096
        m = mmap.mmap(self.fd, span, mmap.MAP_SHARED, mmap.PROT_READ, offset=base)
        try:
            return bytes(m[addr - base : addr - base + n])
        finally:
            m.close()

    def close(self) -> None:
        os.close(self.fd)


class RegIp:
    """One list start through the registers (= cmdlist.ListIp, numpy only): start_regs, ap_start, poll
    ap_done, ap_return. TimeoutError after `timeout` seconds without ap_done."""

    def __init__(self, mmio, timeout: float = 5.0, poll_sleep: float = 1e-4):
        self.mmio, self.timeout, self.poll_sleep = mmio, timeout, poll_sleep
        self.lock = threading.Lock()

    def run(self, list_addr: int, status_addr: int, first: int = 0, step: bool = False) -> int:
        with self.lock:
            m = self.mmio
            if not m.read(C.REG_AP_CTRL) & 0x4:
                raise RuntimeError("float_top is not idle (busy or hung): reload the overlay first")
            for off, v in K.start_regs(list_addr, status_addr, first, step).items():
                m.write(off, v)
            m.write(C.REG_AP_CTRL, 1)
            t0 = time.perf_counter()
            while not m.read(C.REG_AP_CTRL) & 0x2:
                if time.perf_counter() - t0 > self.timeout:
                    raise TimeoutError(
                        f"no ap_done after {self.timeout} s (list at 0x{list_addr:x}, first {first})"
                    )
                if self.poll_sleep:
                    time.sleep(self.poll_sleep)
            return m.read(C.REG_AP_RETURN)


# ---------------------------------------------------------------- the throwaway list
def throwaway_list(base: int, M: int = TW_M, Kc: int = TW_K, N: int = TW_N) -> list[K.Cmd]:
    """QUANT_X -> GEMM (bias, N = 1) -> NORM (LayerNorm, int16 out) -> END in SCRATCH_BYTES at base."""
    o = {k: base + v for k, v in SC.items()}
    port = (M // C.ENGINE_LANES) * Kc * 16
    return [
        K.Cmd(C.OP_QUANT_X, C.F_QOUT, 0x7A01, 0, Kc, N, 1,
              {"A": K.Slot(o["x"], 4 * Kc), "C": K.Slot(o["xq"], 2 * Kc), "F": K.Slot(o["stok"])}),
        K.Cmd(C.OP_GEMM, C.F_BIAS, 0x7A02, M, Kc, N, 1,
              {"A": K.Slot(o["xq"], 2 * Kc), "B": K.Slot(o["w"], port), "C": K.Slot(o["y"], 4 * M),
               "E": K.Slot(o["srow"]), "F": K.Slot(o["stok"]), "G": K.Slot(o["bias"])}),
        K.Cmd(C.OP_NORM, C.F_LN | C.F_QOUT, 0x7A03, 0, M, N, 1,
              {"A": K.Slot(o["y"], 4 * M), "C": K.Slot(o["z"], 2 * M), "E": K.Slot(o["ln"]),
               "F": K.Slot(o["zs"])}, {C.P_EPS: K.f32bits(1e-5)}),
        K.Cmd(C.OP_END, 0, 0x7A04),
    ]  # fmt: skip


def throwaway_inputs(M: int = TW_M, Kc: int = TW_K, N: int = TW_N) -> dict[str, bytes]:
    rng = np.random.default_rng(7)
    x = rng.standard_normal((N, Kc)).astype(np.float32)
    wq = rng.integers(-32767, 32768, (M, Kc)).astype(np.int16)
    srow = (rng.uniform(0.5, 2.0, M) / 32767).astype(np.float32)
    bias = rng.standard_normal(M).astype(np.float32)
    ln = np.concatenate([np.ones(M), np.zeros(M)]).astype(np.float32)
    return {"x": x.tobytes(), "w": K.pack_w(wq).tobytes(), "srow": srow.tobytes(), "bias": bias.tobytes(),
            "ln": ln.tobytes()}  # fmt: skip


def throwaway(ip, mem, base: int) -> dict:
    """Run the throwaway list in [base, base + SCRATCH_BYTES) and discard its outputs. ip: .run(list, status,
    first, step) (cmdlist.ListIp or RegIp); mem: .read/.write/.flush/.invalidate by physical address. Call it
    after every reset, overlay reload or timeout, once the IP is idle; raises RuntimeError when it is not
    idle and TimeoutError when the throwaway itself hangs (then reload the overlay). Returns the result
    (ok: ap_return (3 << 8) | END and a status block saying END after 3 commands)."""
    cmds = throwaway_list(base)
    bad = K.validate_list(cmds)
    assert not bad, bad
    lst, status = base + SC["lst"], base + SC["status"]
    mem.write(lst, bytes(4096))
    mem.write(lst, K.encode_list(cmds))
    mem.write(status, bytes(C.STATUS_BYTES))
    for k, v in throwaway_inputs().items():
        mem.write(base + SC[k], v)
    mem.flush(base, SC["zs"] + 4096)
    t0 = time.perf_counter()
    r = ip.run(lst, status)
    dt = time.perf_counter() - t0
    mem.invalidate(status, C.STATUS_BYTES)
    st = K.parse_status(mem.read(status, C.STATUS_BYTES))
    ok = r == ((3 << 8) | C.ST_END) and st["code"] == "END" and st["done"] == 3 and st["magic_ok"]
    return {"ok": bool(ok), "ap_return": hex(r), "status": st, "seconds": round(dt, 6),
            "note": "outputs discarded (the GEMM unit's static state is clean again)"}  # fmt: skip


# ---------------------------------------------------------------- step mode: where a list hangs
class HangLocated(RuntimeError):
    def __init__(self, index: int, record: dict, timeout: float):
        self.index, self.record, self.timeout = index, record, timeout
        super().__init__(
            f"record {index} ({record.get('op', '?')}, tag {record.get('tag')}, {record.get('note', '')})"
            f" did not finish within {timeout} s in step mode: that record hangs. The IP is busy again:"
            " reload the overlay"
        )


class StepIp:
    """Drop-in for cmdlist.ListIp: every free-running start is replayed one record per start (step mode), each
    with its own timeout. A record whose start never ends raises HangLocated (index + decoded record). When
    the range completes it returns what the free-running start would have (the step that ended it) and
    rewrites the status block's done count to the sum over the steps, so cmdlist's per-chunk check passes.
    profile: (index, op, tag, cycles) per record (status word 2's cycle counter of each one-record start)."""

    def __init__(self, ip, mem, per_record_timeout: float = 2.0, cmds: list[K.Cmd] | None = None):
        self.ip, self.mem, self.per_record_timeout, self.cmds = ip, mem, per_record_timeout, cmds
        self.mmio, self.lock, self.timeout = ip.mmio, ip.lock, ip.timeout
        self.profile: list[tuple[int, str, int, int]] = []
        self.starts = 0

    def run(self, list_addr: int, status_addr: int, first: int = 0, step: bool = False) -> int:
        if step:
            return self.ip.run(list_addr, status_addr, first, True)
        idx, done = first, 0
        while True:
            saved, self.ip.timeout = self.ip.timeout, self.per_record_timeout
            try:
                r = self.ip.run(list_addr, status_addr, idx, True)
            except TimeoutError as e:
                exp = self.cmds[idx] if self.cmds is not None and idx < len(self.cmds) else None
                try:
                    self.mem.invalidate(list_addr + idx * C.REC_BYTES, C.REC_BYTES)
                    rec = describe_record(self.mem.read(list_addr + idx * C.REC_BYTES, C.REC_BYTES), idx, exp)
                except Exception as e2:  # noqa: BLE001
                    rec = {"index": idx, "error": f"{type(e2).__name__}: {e2}"}
                raise HangLocated(idx, rec, self.per_record_timeout) from e
            finally:
                self.ip.timeout = saved
            self.starts += 1
            nxt, code = r >> 8, r & 0xFF
            self.mem.invalidate(status_addr, C.STATUS_BYTES)
            st = K.parse_status(self.mem.read(status_addr, C.STATUS_BYTES))
            done += st["done"]
            if st["done"]:
                self.profile.append((idx, st["last_op"], st["tag"], st["cycles"]))
            if code == C.ST_STEP:
                idx = nxt
                continue
            raw = bytearray(self.mem.read(status_addr, C.STATUS_BYTES))
            raw[12:16] = struct.pack("<I", done)  # word 0 lane 3: commands done in this (virtual) start
            self.mem.write(status_addr, bytes(raw))
            self.mem.flush(status_addr, C.STATUS_BYTES)
            return r


def profile_summary(
    profile: list[tuple[int, str, int, int]], mhz: float | None, cmds=None, top: int = 12
) -> dict:
    by_op: dict[str, list[int]] = {}
    for _, op, _, cyc in profile:
        by_op.setdefault(op, []).append(cyc)
    tot = sum(c for *_, c in profile)
    ms = (lambda c: round(c / (mhz * 1e3), 3)) if mhz else (lambda c: None)
    slow = sorted(profile, key=lambda p: -p[3])[:top]
    return {
        "records": len(profile),
        "cycles": tot,
        "ms_at_clock": ms(tot),
        "by_op": {op: {"n": len(v), "cycles": sum(v), "ms": ms(sum(v))} for op, v in sorted(by_op.items())},
        "slowest": [
            {
                "index": i,
                "op": op,
                "tag": tag,
                "cycles": c,
                "ms": ms(c),
                "note": cmds[i].note if cmds is not None and i < len(cmds) else "",
            }
            for i, op, tag, c in slow
        ],  # fmt: skip
    }


# ---------------------------------------------------------------- board facts (clock, temperatures, guards)
def clock_report(rd=None, expect_mhz: float | None = None) -> dict:
    """PL clock 0 from the clock registers (runtime.pl_clock_from_regs), its PLL's divider steps, and whether
    it matches expect_mhz (within runtime.CLOCK_TOL). rd(addr) -> u32 (default /dev/mem)."""
    from fpga.board.runtime import CLOCK_TOL, _DevMem, pl_clock_from_regs

    dm = None
    if rd is None:
        dm = _DevMem()
        rd = dm.read
    try:
        mhz, info = pl_clock_from_regs(rd)
    finally:
        if dm is not None:
            dm.close()
    src = {0: "IOPLL", 2: "RPLL", 3: "DPLL_CLK_TO_LPD"}.get(info["src"], str(info["src"]))
    steps = {d: round(info["pll_mhz"] / (d * info["div1"]), 3) for d in range(4, 10)}
    out = {"mhz": round(mhz, 3), "pll": src, "pll_mhz": round(info["pll_mhz"], 3), "div0": info["div0"],
           "div1": info["div1"], "reg": hex(info["reg"]), "divider_steps": steps}  # fmt: skip
    if expect_mhz:
        out["expected_mhz"] = expect_mhz
        out["ok"] = abs(mhz - expect_mhz) <= CLOCK_TOL * expect_mhz
        if mhz > expect_mhz * (1 + CLOCK_TOL):
            out["warning"] = (
                f"the PL clock is ABOVE the {expect_mhz} MHz expected: the IP runs faster than its timing"
                " closure"
                " (wrong results or hangs). Reload with load_overlay.py --clock-mhz <closed frequency>"
            )
    return out


def ams_temps(root: str = "/sys/bus/iio/devices", dev_glob: str = "iio:device*") -> dict:
    """Temperatures (deg C) from the ZynqMP AMS IIO device (best effort; {} when not found)."""
    out = {}
    for dev in sorted(glob.glob(os.path.join(root, dev_glob))):
        try:
            name = Path(dev, "name").read_text().strip()
        except OSError:
            continue
        if "ams" not in name:
            continue
        for raw in sorted(glob.glob(os.path.join(dev, "in_temp*_raw"))):
            stem = os.path.basename(raw)[: -len("_raw")]

            def val(suffix: str, default: float, stem=stem, dev=dev) -> float:
                for p in (os.path.join(dev, f"{stem}_{suffix}"), os.path.join(dev, f"in_temp_{suffix}")):
                    if os.path.exists(p):
                        return float(Path(p).read_text())
                return default

            try:
                r = float(Path(raw).read_text())
                out[stem[len("in_") :]] = round((r + val("offset", 0.0)) * val("scale", 1.0) / 1000.0, 1)
            except (OSError, ValueError):
                continue
    return out


def other_engine_procs(proc: str = "/proc") -> list[tuple[int, str]]:
    """Other processes that drive float_top (their ap_done polling must not be disturbed)."""
    me, found = os.getpid(), []
    for d in glob.glob(os.path.join(proc, "[0-9]*")):
        try:
            pid = int(os.path.basename(d))
            cmd = Path(d, "cmdline").read_bytes().replace(b"\0", b" ").decode(errors="replace").strip()
        except (OSError, ValueError):
            continue
        if pid != me and any(p in cmd for p in ENGINE_PROCS):
            found.append((pid, cmd[:160]))
    return sorted(found)


def overlay_state(
    fpga_mgr: str = "/sys/class/fpga_manager/fpga0/state",
    pynq_glob: str = PYNQ_STATE_GLOB,
    marker: str = OVERLAY_MARKER,
) -> dict:
    """Is a bitstream loaded, and does PYNQ's state (or load_overlay.py's /run marker, proposed patch) name a
    float*.bit? (Guard before touching 0xA000_0000.)"""
    out: dict = {}
    try:
        out["fpga_manager"] = Path(fpga_mgr).read_text().strip()
    except OSError as e:
        out["fpga_manager"] = f"unknown ({type(e).__name__})"
    bits = []
    try:  # /run is a tmpfs: the marker exists only for this boot
        m = json.loads(Path(marker).read_text())
        out["marker"] = m
        bits.append(str(m.get("bit", "")))
    except (OSError, ValueError):
        pass
    for p in sorted(glob.glob(pynq_glob)):
        try:
            txt = Path(p).read_text(errors="replace")
        except OSError:
            continue
        bits += re.findall(r"[^\s\"',:{}\[\]]+\.bit(?![A-Za-z0-9_])", txt)
    out["pynq_bitfiles"] = sorted(set(bits))
    out["float_top_loaded"] = out["fpga_manager"] == "operating" and any(
        os.path.basename(b).startswith("float") for b in bits
    )
    return out


# ---------------------------------------------------------------- the mock board
class MockFaultMmio:
    """cmdlist.FakeListMmio plus the faults bring-up has to handle:
    hang_at: record indexes whose start never ends (ap_start held, ap_idle 0, no ap_done) until reset();
    reset(): an ap_rst (PL reset). In the middle of a start it leaves the GEMM unit's static state dirty:
      the next start's first GEMM gets a wrong first output word (int16_linear.h C16_STATE), once;
    reload(): a fresh configuration (clean state, starts since configuration back to 0)."""

    def __init__(self, ex, hang_at=()):
        from fpga.board.cmdlist import FakeListMmio

        self.inner, self.ex, self.mem = FakeListMmio(ex), ex, ex.mem
        self.hang_at, self.busy, self.dirty, self.corrupted = set(hang_at), False, False, 0

    @property
    def regs(self):
        return self.inner.regs

    def read(self, off: int) -> int:
        if self.busy:
            return 0x1 if off == C.REG_AP_CTRL else self.inner.regs.get(off, 0)
        return self.inner.read(off)

    def _span(self, lst: int, first: int, step: bool) -> list[tuple[int, K.Cmd]]:
        out, idx = [], first
        while True:
            st, c = K.decode(self.mem.read(lst + idx * C.REC_BYTES, C.REC_BYTES))
            if st != C.ST_END or c.op == C.OP_END:
                return out
            out.append((idx, c))
            if step or c.flags & C.F_YIELD:
                return out
            idx += 1

    def write(self, off: int, value: int) -> None:
        if self.busy:  # a hung IP ignores a second ap_start; registers still take writes
            if off != C.REG_AP_CTRL:
                self.inner.regs[off] = value & 0xFFFFFFFF
            return
        if off == C.REG_AP_CTRL and value & 1:
            M, Kr = self.inner.regs.get(C.REG_M, 0), self.inner.regs.get(C.REG_K, 0)
            span = (
                self._span(Kr << 4, M & C.MAX_INDEX, bool(M >> C.MODE_STEP_BIT & 1))
                if M >> 24 == C.MODE_MAGIC
                else []
            )
            if any(i in self.hang_at for i, _ in span):
                self.inner.regs[C.REG_AP_CTRL] = 1
                self.busy = True
                return
            self.inner.write(off, value)
            if self.dirty:
                gemm = next((c for _, c in span if c.op == C.OP_GEMM), None)
                if gemm is not None:
                    a = gemm.slot("C").addr
                    w = bytearray(self.mem.read(a, 4))
                    w[0] ^= 1
                    self.mem.write(a, bytes(w))
                    self.corrupted += 1
                    self.dirty = False
            return
        self.inner.write(off, value)

    def reset(self) -> None:
        if self.busy:
            self.dirty = True
        self.busy = False
        self.inner.done = False

    def reload(self) -> None:
        self.busy, self.dirty = False, False
        self.inner.done = False
        self.ex.starts = 0


def mock_board(hang_at=()):
    """(mmio, ip, mem, buf): a mock IP over one SCRATCH_BYTES buffer."""
    from fpga.board.cmdlist import Executor, FakeCma, PhysMemory

    mem = PhysMemory()
    buf = FakeCma().allocate(SCRATCH_BYTES)  # = cmdlist.CHECK_BYTES (_mock_check runs the check in it)
    mem.add_buffer(buf)
    mmio = MockFaultMmio(Executor(mem, fe="kernels"), hang_at)
    return mmio, RegIp(mmio, timeout=0.2, poll_sleep=0), mem, buf


def run_mock(scenario: str) -> int:
    """The bring-up flow on the mock IP. ok: throwaway + show. mode-error: a list stopping on a bad record
    (show
    names the record and the ME code). hang: a list hangs -> show says busy -> reset -> step mode names the
    record -> reset -> throwaway -> the list engine check passes. reset: the static-state hazard: after an
    ap_rst mid-call the check fails without the throwaway and passes with it."""
    hang = {1} if scenario == "hang" else set()
    mmio, ip, mem, buf = mock_board()
    base = buf.paddr
    report: dict = {"scenario": scenario}
    if scenario == "ok":
        report["throwaway"] = throwaway(ip, mem, base)
        report["show"] = show(mmio, mem.read, None)
        ok = report["throwaway"]["ok"] and report["show"]["stop"]["ap_return_status"] == "END"
    elif scenario == "mode-error":
        cmds = throwaway_list(base)
        cmds[1].K = 7  # GEMM K % 8 != 0: ME_DIMS at record 1
        mem.write(base, K.encode_list(cmds))
        r = ip.run(base, base + SC["status"])
        report["ap_return"] = hex(r)
        report["show"] = show(mmio, mem.read, None)
        stop = report["show"]["stop"]
        ok = (
            stop["index"] == 1
            and stop["ap_return_status"] == "MODE_ERROR"
            and stop.get("mode_error") == "DIMS"
        )
    elif scenario == "hang":
        cmds = throwaway_list(base)
        mem.write(base, K.encode_list(cmds))
        mmio.hang_at = hang
        try:
            ip.run(base, base + SC["status"])
            raise AssertionError("the mock did not hang")
        except TimeoutError as e:
            report["timeout"] = str(e)
        report["show_while_hung"] = show(mmio, mem.read, None)
        mmio.reset()  # the operator's reset / reload
        step = StepIp(ip, mem, per_record_timeout=0.2, cmds=cmds)
        try:
            step.run(base, base + SC["status"])
            report["locate"] = "no hang reproduced"
        except HangLocated as h:
            report["locate"] = {"index": h.index, "record": h.record}
        mmio.hang_at = set()
        mmio.reset()  # reset again in the middle of the stepped (hung) start: static state dirty
        report["throwaway"] = throwaway(ip, mem, base)
        report["check"] = _mock_check(mmio, buf)
        ok = isinstance(report["locate"], dict) and report["locate"]["index"] == 1 and report["check"]["ok"]
    elif scenario == "reset":
        mem.write(base, K.encode_list(throwaway_list(base)))
        mmio.hang_at = {0}
        try:
            ip.run(base, base + SC["status"])
        except TimeoutError:
            pass
        mmio.hang_at = set()
        mmio.reset()  # ap_rst mid-call
        report["check_without_throwaway"] = _mock_check(mmio, buf)
        mmio.hang_at = {0}
        mem.write(base, K.encode_list(throwaway_list(base)))
        try:
            ip.run(base, base + SC["status"])
        except TimeoutError:
            pass
        mmio.hang_at = set()
        mmio.reset()
        report["throwaway"] = throwaway(ip, mem, base)
        report["check_after_throwaway"] = _mock_check(mmio, buf)
        ok = (not report["check_without_throwaway"]["ok"]) and report["check_after_throwaway"]["ok"]
    else:
        raise SystemExit(f"unknown mock scenario {scenario}")
    report["ok"] = bool(ok)
    print(json.dumps(report, indent=1, default=str))
    print(f"{'PASS' if ok else 'FAIL'}: mock {scenario}")
    return 0 if ok else 1


def _mock_check(mmio, buf) -> dict:
    """cmdlist.list_engine_check on the mock IP in the same buffer (its own allocation is redirected)."""
    from fpga.board import cmdlist as CL

    saved = CL.FakeCma.allocate
    CL.FakeCma.allocate = lambda self, n: buf
    try:
        r = CL.list_engine_check("mock", mmio=mmio, verbose=False)
    finally:
        CL.FakeCma.allocate = saved
    return {
        "ok": r["ok"],
        "why": r.get("why", ""),
        "y_bit_equal": r.get("outputs", {}).get("y", {}).get("bit_equal"),
    }


# ---------------------------------------------------------------- commands
def show(mmio, read, clock: dict | None, read_ctrl: bool = True, temps: dict | None = None) -> dict:
    """Registers, the status block (read(addr, n), None = no memory access) and the stop record."""
    regs = decode_regs(read_regs(mmio, read_ctrl))
    out: dict = {"registers": regs}
    status = None
    if read is not None and regs["status_addr"].startswith("0x"):
        try:
            status = decode_status(read(int(regs["status_addr"], 16), C.STATUS_BYTES))
            out["status_block"] = status
        except Exception as e:  # noqa: BLE001
            out["status_block"] = (
                f"unreadable: {type(e).__name__}: {e} (CONFIG_STRICT_DEVMEM? run it in-process)"
            )
    out["stop"] = stop_point(regs, status, read)
    if status is not None and clock and clock.get("mhz") and isinstance(status.get("cycles"), int):
        out["status_block"]["ms_at_clock"] = round(status["cycles"] / (clock["mhz"] * 1e3), 3)
    if clock is not None:
        out["pl_clock"] = clock
    if temps is not None:
        out["temperatures_c"] = temps or "unknown (no AMS IIO device found)"
    return out


def _board_guard(args) -> None:
    st = overlay_state()
    if st["fpga_manager"] != "operating":
        sys.exit(f"FPGA manager state {st['fpga_manager']!r}: no bitstream loaded; load_overlay.py first")
    if not (st["float_top_loaded"] or args.overlay_loaded):
        sys.exit(
            f"no float*.bit found in PYNQ's state ({st['pynq_bitfiles'] or 'none'}). Touching"
            f" 0x{IP_BASE:X} with another design loaded can hang the CPU. If you loaded the list-mode overlay"
            " with load_overlay.py"
            " this boot, pass --overlay-loaded."
        )


def _xrt_scratch():
    from fpga.board.xrtmem import XrtDevice

    xb = XrtDevice().allocate(SCRATCH_BYTES)
    return xb, BufWindow(xb.physical_address, xb.array, xb)


def cmd_show(args) -> int:
    from fpga.board.xrtmem import Mmio

    _board_guard(args)
    procs = other_engine_procs()
    read_ctrl = args.read_ctrl or not procs
    if procs and not args.read_ctrl:
        print(
            f"NOTE: AP_CTRL not read (clear-on-read ap_done; polled by {procs}); --read-ctrl reads it anyway"
        )
    reader = None
    if not args.no_mem:
        try:
            reader = DevMemReader()
        except OSError as e:
            print(f"NOTE: /dev/mem not readable ({e}): registers only")
    try:
        clock = clock_report(expect_mhz=args.expect_mhz)
    except Exception as e:  # noqa: BLE001
        clock = {"error": f"{type(e).__name__}: {e}"}
    out = show(Mmio(IP_BASE, IP_SPAN), reader.read if reader else None, clock, read_ctrl, ams_temps())
    out["overlay"] = overlay_state()
    out["engine_processes"] = procs
    print(json.dumps(out, indent=1, default=str))
    bad = clock.get("ok") is False or "busy" in out["stop"].get("state", "")
    return 1 if bad else 0


def cmd_throwaway(args) -> int:
    from fpga.board.xrtmem import Mmio

    _board_guard(args)
    if other_engine_procs() and not args.read_ctrl:
        sys.exit(f"another process drives float_top ({other_engine_procs()}): stop it first (or --read-ctrl)")
    xb, win = _xrt_scratch()
    keep = False
    try:
        r = throwaway(RegIp(Mmio(IP_BASE, IP_SPAN), timeout=args.timeout), win, xb.physical_address)
    except TimeoutError as e:
        keep = True  # the IP may still write the buffer: never free it
        print(f"FAIL: throwaway hung ({e}); buffer kept; reload the overlay (load_overlay.py)")
        return 2
    finally:
        if not keep:
            xb.free()
    print(json.dumps(r, default=str))
    print(f"{'PASS' if r['ok'] else 'FAIL'}: throwaway list (outputs discarded)")
    return 0 if r["ok"] else 1


def cmd_recover(args) -> int:
    rc = cmd_throwaway(args)
    if rc:
        return rc
    from fpga.board.cmdlist import list_engine_check

    r = list_engine_check("xrt", expect_mhz=args.expect_mhz)
    return 0 if r["ok"] else 1


def cmd_locate_check(args) -> int:
    """The 4-record throwaway list in step mode: each record's ap_return and cycles (step mode on silicon)."""
    from fpga.board.xrtmem import Mmio

    _board_guard(args)
    if other_engine_procs() and not args.read_ctrl:
        sys.exit(f"another process drives float_top ({other_engine_procs()}): stop it first")
    xb, win = _xrt_scratch()
    base, keep = xb.physical_address, False
    try:
        ip = RegIp(Mmio(IP_BASE, IP_SPAN), timeout=args.timeout)
        throwaway(ip, win, base)  # writes the list and the inputs (and cleans the state)
        step = StepIp(ip, win, args.per_record_timeout, throwaway_list(base))
        r = step.run(base + SC["lst"], base + SC["status"])
        try:
            mhz = clock_report()["mhz"]
        except Exception:  # noqa: BLE001
            mhz = None
        out = {"ap_return": hex(r), "starts": step.starts, "profile": profile_summary(step.profile, mhz)}
        ok = r == ((3 << 8) | C.ST_END) and step.starts == 4
    except HangLocated as h:
        keep = True
        print(f"FAIL: {h}\n{json.dumps(h.record, indent=1)}")
        return 2
    except TimeoutError as e:
        keep = True
        print(f"FAIL: {e}; buffer kept; reload the overlay")
        return 2
    finally:
        if not keep:
            xb.free()
    print(json.dumps(out, indent=1, default=str))
    print(f"{'PASS' if ok else 'FAIL'}: step mode through the 4-record list")
    return 0 if ok else 1


def cmd_locate_chunk(args) -> int:
    """One chunk of the real list in step mode (hang location + per-record cycles), then free-running: the
    two chunks must be equal bit for bit. Loads the policy as serve_policy_fpga.py --path list does."""
    import torch
    from lerobot.policies.smolvla.modeling_smolvla import SmolVLAPolicy

    from fpga.board.cmdlist import ListRuntime, install, replay

    if not args.mock_backend:
        _board_guard(args)
        if other_engine_procs():
            sys.exit(f"another process drives float_top ({other_engine_procs()}): stop it first")
    torch.set_num_threads(args.threads)
    files = sorted(Path(args.batches).glob("frame_*.pt"))
    if not files:
        sys.exit(f"no frame_*.pt in {args.batches}")
    frame = torch.load(files[0], weights_only=False)
    policy = SmolVLAPolicy.from_pretrained(args.model).to("cpu").eval()
    backend = "mock" if args.mock_backend else "xrt"
    import inspect

    extra = {"variant": args.variant} if "variant" in inspect.signature(ListRuntime).parameters else {}
    if args.variant != "lean" and not extra:
        sys.exit("this cmdlist.py has no FUSED variant (ListRuntime(variant=...))")
    rt = ListRuntime(policy, backend=backend, arenas=1, arm_fp32=args.arm_fp32, **extra,
                     clock_mhz=None if backend == "mock" else (args.clock_mhz or None))  # fmt: skip
    install(policy, rt)
    # a scratch buffer beside the runtime's own (freed with them by rt.close()): the throwaway first
    sb = rt.cma.allocate(SCRATCH_BYTES)
    rt.place.buffers.append(sb)
    rt.mem.add_buffer(sb)
    tw = throwaway(rt.ip, rt.mem, sb.paddr)
    print(f"throwaway before the step run: {json.dumps(tw, default=str)}", flush=True)
    if not tw["ok"]:
        print("FAIL: the throwaway list did not end cleanly")
        return 1
    step = StepIp(rt.ip, rt.mem, args.per_record_timeout, rt.arenas[0].run_cmds)
    rt.ip = step
    try:
        rows_step = replay(policy, [frame])
    except HangLocated as h:
        print(f"HANG LOCATED: {h}\n{json.dumps(h.record, indent=1)}", flush=True)
        print("The IP is busy: buffers are kept. Reload the overlay (load_overlay.py) before anything else.")
        os._exit(2)  # no close(): it would wait for an idle that never comes
    rt.ip = step.ip
    rows_run = replay(policy, [frame])
    equal = bool(torch.equal(rows_step[0]["_chunk"], rows_run[0]["_chunk"]))
    prof = profile_summary(step.profile, rt.clock_mhz, rt.arenas[0].run_cmds)
    print(json.dumps({"step_starts": step.starts, "step_equals_run": equal,
                      "max_abs_diff_normalized": rows_run[0]["max_abs_diff_normalized"], "profile": prof},
                     indent=1, default=str))  # fmt: skip
    rt.close()
    ok = equal and rows_run[0]["max_abs_diff_normalized"] < 0.05
    print(f"{'PASS' if ok else 'FAIL'}: step-mode chunk == free-running chunk: {equal}")
    return 0 if ok else 1


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("cmd", nargs="?", default="show",
                    choices=["show", "throwaway", "recover", "locate-check", "locate-chunk"])  # fmt: skip
    ap.add_argument("--mock", choices=["ok", "mode-error", "hang", "reset"], help="the flow on the mock IP")
    ap.add_argument("--expect-mhz", type=float, default=None, help="PL clock the read-back must show")
    ap.add_argument(
        "--read-ctrl", action="store_true", help="read AP_CTRL even if another engine process runs"
    )
    ap.add_argument("--overlay-loaded", action="store_true", help="I loaded the list-mode overlay this boot")
    ap.add_argument("--no-mem", action="store_true", help="registers only (no /dev/mem RAM reads)")
    ap.add_argument("--timeout", type=float, default=5.0, help="seconds without ap_done = hung")
    ap.add_argument("--per-record-timeout", type=float, default=2.0, help="step mode: seconds per record")
    ap.add_argument("--model", help="locate-chunk: the -12392 checkpoint directory")
    ap.add_argument("--batches", help="locate-chunk: frame_*.pt directory (the first frame is used)")
    ap.add_argument("--clock-mhz", type=float, default=None, help="locate-chunk: PL clock to set (board)")
    ap.add_argument("--arm-fp32", action="store_true", help="locate-chunk: the 21 FP32 layers on the ARM")
    ap.add_argument("--threads", type=int, default=3)
    ap.add_argument(
        "--variant", choices=["lean", "fused"], default="lean",
        help="the bitstream's contract variant (fused: -DFSTREAM_FUSE=1 bitstreams)",
    )  # fmt: skip
    ap.add_argument(
        "--mock-backend", action="store_true", help="locate-chunk on the laptop (slow: emulators)"
    )
    args = ap.parse_args(argv)
    K.set_variant(args.variant == "fused")
    if args.mock:
        return run_mock(args.mock)
    if args.cmd == "locate-chunk":
        if not (args.model and args.batches):
            ap.error("locate-chunk needs --model and --batches")
        return cmd_locate_chunk(args)
    if os.name != "posix" or (hasattr(os, "geteuid") and os.geteuid() != 0):
        sys.exit("run on the board as root (sudo), or use --mock on the laptop")
    return {"show": cmd_show, "throwaway": cmd_throwaway, "recover": cmd_recover,
            "locate-check": cmd_locate_check}[args.cmd](args)  # fmt: skip


if __name__ == "__main__":
    sys.exit(main())
