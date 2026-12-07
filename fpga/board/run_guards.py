"""Run guards for the 8 AM arm run (l11 risk fixes, build/brief/l11/risk_register.md). All opt-in, installed by
fpga/board/serve_guarded.py (server) or fast_client.py --gc-freeze (client). None changes a value, an action, an
observation or the schedule: they refuse to START in a state that is known to fail, or move Python's garbage
collector work off the control path.

Server start-up refusals (serve_guarded.py, checked before serve_policy_fpga.main touches anything):
  msys_mangled(argv)        an argument that Git Bash's MSYS path conversion rewrote ("/home/..." ->
                            "C:/Program Files/Git/home/..."; seen in logs/policy_server_f11_250.log). Always on
                            in serve_guarded.py (no such argument can be right on the board).
  check_overlay(want)       --require-overlay SUBSTR: the FPGA manager is "operating" and a loaded-bitstream
                            record (PYNQ's pl_server state, the device-tree firmware-name, load_overlay's /run
                            marker) names a .bit whose name contains SUBSTR (e.g. "float"). The list runtime
                            probes 0xA000_0000 at policy load; with the boot design (k26-starter-kits) behind it,
                            that read can hang the CPU (diag_list.py notes). Unknown evidence = refuse.
  check_pl_clock(want)      --expect-pl-mhz MHZ: PL clock 0 read back from the clock registers is MHZ within
                            0.1 %. After an overlay reload PL0 can sit at 216.76 MHz (RPLL/5) and the server's own
                            --clock-mhz 250 only rewrites DIVISOR0 on that PLL: a silent ~15 % slower F.
  patch_pl_clock_expect     the same check at every policy load (runtime.set_pl_clock / read_pl_clock, which
                            cmdlist.ListRuntime calls): a mismatch fails the load loudly instead of running slow.

Server run-time (wrapped at gRPC registration, i.e. around whatever every other patch installed):
  ClientFence               --single-client: a Ready from a new peer is refused (FAILED_PRECONDITION, the
                            client's start() fails with the reason) while another peer has a GetActions in flight
                            or ended one within idle_s. Without it a second client (a leftover e2e / mock
                            client) resets the jit, its newer-timestep observations win the slot and the replies
                            go to whoever asks first: the real arm could execute chunks made from mock frames.
                            Only Ready is gated: a client whose channel reconnects keeps working (it never sends
                            Ready again); a client that has gone frees the server within ~obs_queue_timeout +
                            idle_s.
  gc freeze                 --gc-freeze: after every policy load, gc.unfreeze(); gc.collect(); gc.freeze(). The
                            hundreds of thousands of import / model objects move to the permanent generation, so a
                            later full collection scans only what was created since. Measured on the laptop
                            (build/brief/l11/risk/gc_freeze_cost.out): full collection 227-256 ms before, 0.8-2.1 ms
                            after; on the A53 the "before" is longer (unknown, likely >0.5 s: one late chunk).

Client (fast_client.py --gc-freeze): the same freeze right after RobotClient.start() succeeded (policy loaded,
before the control loop and the receiver start)."""

from __future__ import annotations

import gc
import glob
import json
import os
import re
import threading
import time
from pathlib import Path

FPGA_MANAGER_STATE = "/sys/class/fpga_manager/fpga0/state"
FIRMWARE_NAME = "/sys/firmware/devicetree/base/fpga-full/firmware-name"
PYNQ_STATE_GLOB = "/usr/local/share/pynq-venv/lib/python3*/site-packages/pynq/pl_server/*.json"
OVERLAY_MARKER = "/run/kr260_overlay.json"  # load_overlay.py marker (proposed in diag_list.py; may not exist)
CLOCK_TOL = 1e-3  # 0.1 %: 250 MHz on IOPLL/4 reads 250.000; the RPLL fallback steps are >= 7 % away


# ---------------------------------------------------------------- start-up refusals
_MANGLED = re.compile(r"^(?:--[\w-]+=)?[A-Za-z]:[/\\]|Program Files[/\\]Git[/\\]")


def msys_mangled(argv: list[str]) -> list[str]:
    """Arguments that look like a Windows path on the board (MSYS rewrote a /home/... argument)."""
    return [a for a in argv if _MANGLED.search(a)]


def _bits_in(text: str) -> list[str]:
    return re.findall(r"[^\s\"',:{}\[\]=]+\.bit(?![A-Za-z0-9_])", text)


def overlay_evidence(fpga_mgr: str = FPGA_MANAGER_STATE, fw_name: str = FIRMWARE_NAME,
                     pynq_glob: str = PYNQ_STATE_GLOB, marker: str = OVERLAY_MARKER) -> dict:  # fmt: skip
    """What the board says is loaded: the FPGA manager state and every .bit name found in the records."""
    out: dict = {"bits": {}}
    try:
        out["fpga_manager"] = Path(fpga_mgr).read_text().strip()
    except OSError as e:
        out["fpga_manager"] = f"unknown ({type(e).__name__})"
    try:
        fw = Path(fw_name).read_bytes().rstrip(b"\0").decode(errors="replace").strip()
        out["firmware_name"] = fw
        if fw:
            out["bits"]["firmware-name"] = [fw]
    except OSError:
        out["firmware_name"] = None
    try:
        m = json.loads(Path(marker).read_text())
        out["bits"]["marker"] = [str(m.get("bit", ""))]
    except (OSError, ValueError, AttributeError):
        pass
    for p in sorted(glob.glob(pynq_glob)):
        try:
            found = _bits_in(Path(p).read_text(errors="replace"))
        except OSError:
            continue
        if found:
            out["bits"][p] = sorted(set(found))
    return out


def check_overlay(want: str = "float", **paths) -> tuple[bool, str]:
    """(ok, reason). ok: the FPGA manager is operating, no record names the boot design, and at least one
    record names a .bit whose basename contains want."""
    ev = overlay_evidence(**paths)
    names = [os.path.basename(b) for bits in ev["bits"].values() for b in bits]
    if ev["fpga_manager"] != "operating":
        return False, f"FPGA manager state is {ev['fpga_manager']!r}, not 'operating' (run load_overlay.py first)"
    boot = [n for n in names if "k26" in n.lower() or "starter" in n.lower()]
    if boot:
        return False, f"the boot design is named as loaded ({', '.join(boot)}): run load_overlay.py first"
    hit = [n for n in names if want in n]
    if not hit:
        seen = "; ".join(f"{k}: {v}" for k, v in ev["bits"].items()) or "no loaded-bitstream record found"
        return False, f"no record names a bitstream containing {want!r} ({seen})"
    return True, f"overlay {', '.join(sorted(set(hit)))} (FPGA manager operating)"


def check_pl_clock(want_mhz: float, got_mhz: float | None = None, tol: float = CLOCK_TOL) -> tuple[bool, str]:
    """(ok, reason) for PL clock 0 (read from the registers when got_mhz is None; root on the board)."""
    if got_mhz is None:
        from fpga.board.runtime import read_pl_clock

        got_mhz = read_pl_clock()
    ok = abs(got_mhz - want_mhz) <= want_mhz * tol
    return ok, f"PL clock 0 reads {got_mhz:.4f} MHz, expected {want_mhz:g} MHz (+-{100 * tol:g} %)"


def patch_pl_clock_expect(rt_module, want_mhz: float, tol: float = CLOCK_TOL, log=print) -> None:
    """runtime.set_pl_clock / read_pl_clock (module attributes; cmdlist imports them at each policy load) raise
    if the frequency they return is not want_mhz (within tol): the load fails with the reason."""
    for name in ("set_pl_clock", "read_pl_clock"):
        real = getattr(rt_module, name)
        if getattr(real, "_fpga_expect", None) is not None:
            real = real._fpga_real

        def checked(*a, _real=real, _name=name, **kw):
            got = _real(*a, **kw)
            ok, why = check_pl_clock(want_mhz, float(got), tol)
            if not ok:
                log(f"--expect-pl-mhz: {why} at the policy load ({_name}): refusing to run slow")
                raise RuntimeError(f"--expect-pl-mhz: {why}")
            return got

        checked._fpga_expect, checked._fpga_real = want_mhz, real
        setattr(rt_module, name, checked)


# ---------------------------------------------------------------- GC
def gc_freeze_now() -> str:
    """unfreeze (an earlier policy's objects become collectable again), full collection, freeze."""
    t0 = time.perf_counter()
    gc.unfreeze()
    n = gc.collect()
    gc.freeze()
    return (f"gc freeze: {n} unreachable collected, {gc.get_freeze_count()} objects frozen in"
            f" {1e3 * (time.perf_counter() - t0):.0f} ms")  # fmt: skip


def patch_client_gc_freeze(rc) -> str:
    """RobotClient.start (LeRobot 0.6.2): after a successful start (Ready + policy loaded), gc_freeze_now()."""
    RC = rc.RobotClient
    if getattr(RC.start, "_fpga_gc_freeze", False):
        return "gc freeze already installed"
    real = RC.start

    def start(self, *a, **kw):
        ok = real(self, *a, **kw)
        if ok:
            try:
                self.logger.info(gc_freeze_now())
            except Exception as e:  # noqa: BLE001 - the freeze is an optimisation only
                self.logger.warning(f"gc freeze failed: {e!r}")
        return ok

    start._fpga_gc_freeze = True
    RC.start = start
    return "gc freeze after start (full collections then scan only new objects)"


# ---------------------------------------------------------------- single client
def _peer(context) -> str:
    try:
        return str(context.peer())
    except Exception:  # noqa: BLE001
        return "unknown"


class ClientFence:
    """Ready from a new peer is refused while another peer is active (a GetActions in flight, or one that
    ended less than idle_s ago)."""

    def __init__(self, idle_s: float = 3.0, log=print, clock=time.monotonic):
        self.idle_s, self.log, self.clock = idle_s, log, clock
        self.lock = threading.Lock()
        self.inflight: dict[str, int] = {}
        self.last_end: dict[str, float] = {}
        self.refused = 0
        self.accepted = 0

    def active_other(self, peer: str) -> tuple[str, str] | None:
        now = self.clock()
        with self.lock:
            for p, n in self.inflight.items():
                if p != peer and n > 0:
                    return p, "has a GetActions in flight"
            for p, t in self.last_end.items():
                if p != peer and now - t <= self.idle_s:
                    return p, f"ended a GetActions {now - t:.1f} s ago"
        return None

    def wrap_get_actions(self, real):
        def GetActions(request, context):  # noqa: N802
            peer = _peer(context)
            with self.lock:
                self.inflight[peer] = self.inflight.get(peer, 0) + 1
            try:
                return real(request, context)
            finally:
                now = self.clock()
                with self.lock:
                    self.inflight[peer] -= 1
                    if self.inflight[peer] <= 0:
                        del self.inflight[peer]
                    self.last_end[peer] = now
                    for p in [p for p, t in self.last_end.items() if now - t > 60 and p not in self.inflight]:
                        del self.last_end[p]

        return GetActions

    def wrap_ready(self, real):
        def Ready(request, context):  # noqa: N802
            peer = _peer(context)
            other = self.active_other(peer)
            if other is not None:
                self.refused += 1
                msg = (f"--single-client: Ready from {peer} REFUSED: client {other[0]} {other[1]}. Stop the other"
                       f" client (a leftover e2e / mock / old arm client?); once it is gone this works again"
                       f" after about {self.idle_s:g} s")  # fmt: skip
                self.log(msg)
                import grpc

                context.abort(grpc.StatusCode.FAILED_PRECONDITION, msg)  # raises
                raise RuntimeError(msg)  # a context whose abort returns (tests)
            self.accepted += 1
            self.log(f"--single-client: Ready from {peer} accepted (no other client active)")
            return real(request, context)

        return Ready


def patch_registration(grpc_mod, *, fence: ClientFence | None = None, gc_freeze: bool = False, log=print) -> None:
    """services_pb2_grpc.add_AsyncInferenceServicer_to_server: the servicer's methods as they are when
    LeRobot's serve() registers them (after every class / __init__ patch), wrapped once, through a proxy (the
    PolicyServer itself is not modified; the observation socket keeps calling its SendObservations)."""
    real = getattr(grpc_mod.add_AsyncInferenceServicer_to_server, "_fpga_real",
                   grpc_mod.add_AsyncInferenceServicer_to_server)  # fmt: skip

    def add(servicer, server):
        get_actions, ready, instructions = servicer.GetActions, servicer.Ready, servicer.SendPolicyInstructions
        if fence is not None:
            get_actions, ready = fence.wrap_get_actions(get_actions), fence.wrap_ready(ready)
        if gc_freeze:
            real_instr = instructions

            def instructions_gc(request, context):
                out = real_instr(request, context)
                try:
                    log(gc_freeze_now() + " (after the policy load)")
                except Exception as e:  # noqa: BLE001 - optimisation only
                    log(f"gc freeze failed: {e!r}")
                return out

            instructions = instructions_gc
        proxy = _Proxy(servicer, GetActions=get_actions, Ready=ready, SendPolicyInstructions=instructions)
        return real(proxy, server)

    add._fpga_real = real
    grpc_mod.add_AsyncInferenceServicer_to_server = add


class _Proxy:
    def __init__(self, target, **over):
        self._target, self._over = target, over

    def __getattr__(self, name):
        over = self.__dict__.get("_over", {})
        if name in over:
            return over[name]
        return getattr(self._target, name)
