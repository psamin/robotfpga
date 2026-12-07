"""serve_policy_fpga.py with two observation-only extras, without editing it (its own arguments follow ours):

    --health-log-s N   one HEALTH line every N s (fpga/board/health.py: RSS and its trend, threads, fds,
                       MemAvailable / CmaFree / swap, temperature, load, GC pauses (a WARNING for any pause
                       >= --gc-warn-ms), the jit / speculator / observation-socket counters)
    --gc-warn-ms MS    (50)
    --async-log        LeRobot's console + file log handlers behind a QueueHandler: the threads that log (jit
                       jobs, the speculator's claim line before the list submit, the receive) only enqueue;
                       one listener thread writes (a slow SD card write never delays a chunk)

Run guards (fpga/board/run_guards.py, l11 risk fixes; all opt-in except the MSYS check):
    --require-overlay SUBSTR  refuse to start unless the FPGA manager is operating and a loaded-bitstream record
                       names a .bit containing SUBSTR (e.g. float, float_r240f13): the list runtime's probe of 0xA000_0000
                       with the boot design behind it can hang the board
    --expect-pl-mhz MHZ  refuse to start unless PL clock 0 reads MHZ (+-0.1 %), and fail any policy load whose
                       PL clock read-back is not MHZ (an overlay reload can leave 216.76 MHz: silently ~15 % slower)
    --single-client    refuse a Ready from a second client while one is active (GetActions in flight or within
                       --single-client-idle-s, 3 s): a leftover e2e / mock client can no longer take over the run
    --gc-freeze        after each policy load: gc.unfreeze(); gc.collect(); gc.freeze() (later full collections
                       scan only new objects: laptop 230-250 ms -> ~1 ms; the A53's full collection is longer)
    --spec-claim-timeout-s S  a jit job waits at most S s for the speculator's pre-processing, then computes it
                       itself (same values; lazy_obs.SpecPre.claim_timeout_s; unset = wait as before)
    always: refuse an argument that MSYS path conversion rewrote ("C:/Program Files/Git/home/...")

List levers (l11 completeness fix: build/brief/l10/serve_levers.py could not be combined with these guards, and
its command line hid the server from every process check):
    --levers SPEC      cmdlist.set_list_levers before the list is built, serve_levers.py's syntax:
                       pv1_addd,sdx=8192,ldx=8192 (sdx / ldx = steps / LM down X pitch in bytes; l15: xp=8192,
                       xpall=8192 or xp.<family>=8192 = the other X handoffs, contract_plan.XP_FAMILIES). Record
                       addresses / flags only; the chunks are the default list's bit for bit
                       (fpga/kernels/test_list_levers.py; board: the --selftest and build/brief/l10/fload.py).
                       Unset = the default list. The PS QoS is separate: fpga/board/axi_qos.py apply --profile io15.

    sudo env ... /home/ubuntu/lerobot-venv/bin/python fpga/board/serve_guarded.py --health-log-s 60 --async-log \\
        --require-overlay float --expect-pl-mhz 250 --single-client --gc-freeze --spec-claim-timeout-s 1 \\
        fpga/board/serve_policy_fpga.py --path list --inflight 2 --schedule jit ... (its exact arguments)

Put fpga/board/serve_policy_fpga.py right before its arguments (it is dropped here): the board's process checks
(preflight.ps1, RUN_ARM.md's kill line, monitor_run.py, hw_board_health.py, client_preflight.py) find the server
by the text "serve_policy_fpga" in its command line.

No value, action, observation or schedule changes. --selftest runs as before (no server: no HEALTH line)."""

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))


def own_args(argv):
    ap = argparse.ArgumentParser(add_help=False, allow_abbrev=False)
    ap.add_argument("--health-log-s", type=float, default=0.0)
    ap.add_argument("--gc-warn-ms", type=float, default=50.0)
    ap.add_argument("--async-log", action="store_true")
    ap.add_argument("--require-overlay", metavar="SUBSTR", default=None)  # e.g. float, or float_r240f13
    ap.add_argument("--expect-pl-mhz", type=float, default=0.0)
    ap.add_argument("--single-client", action="store_true")
    ap.add_argument("--single-client-idle-s", type=float, default=3.0)
    ap.add_argument("--gc-freeze", action="store_true")
    ap.add_argument("--spec-claim-timeout-s", type=float, default=0.0)
    ap.add_argument("--levers", default="")  # e.g. pv1_addd,sdx=8192,ldx=8192 (default: the default list)
    ours, rest = ap.parse_known_args(argv)
    if rest and rest[0].replace("\\", "/").endswith("serve_policy_fpga.py"):
        rest = rest[1:]
    return ours, rest


def parse_levers(spec: str) -> dict:
    """--levers 'pv1_addd,sdx=8192,ldx=8192' -> cmdlist.set_list_levers keywords (build/brief/l10/serve_levers.py's
    syntax, stricter: an unknown item raises ValueError instead of being ignored or KeyError)."""
    lev = {"pv1_addd": False, "steps_down_xpitch": 0, "lm_down_xpitch": 0}
    for it in filter(None, (s.strip() for s in spec.split(","))):
        k, eq, v = it.partition("=")
        if k == "pv1_addd" and not eq:
            lev["pv1_addd"] = True
        elif k in ("sdx", "ldx") and eq and v.isdigit():
            lev[{"sdx": "steps_down_xpitch", "ldx": "lm_down_xpitch"}[k]] = int(v)
        elif (k in ("xp", "xpall") or k.startswith("xp.")) and eq:  # l15 X-pitch levers (contract_plan.xpitch_item)
            from fpga.board import cmdlist as CL

            lev.setdefault("xpitch", {}).update(CL.parse_xpitch_item(k, v))
        else:
            raise ValueError(
                f"unknown --levers item {it!r} (allowed: pv1_addd, sdx=BYTES, ldx=BYTES, xp=BYTES, xpall=BYTES,"
                " xp.<family>=BYTES)"
            )
    return lev


def startup_problems(a, rest, overlay_paths=None, pl_mhz=None) -> list[str]:
    """Reasons to refuse to start (empty: go). overlay_paths / pl_mhz: tests only."""
    from fpga.board import run_guards as RG

    bad = []
    if getattr(a, "levers", ""):
        try:
            lev = parse_levers(a.levers)
            from fpga.board import cmdlist as CL

            CL.set_list_levers(**lev)  # ValueError if the list does not build with them (e.g. xp=4096)
            CL.set_list_levers()  # install_levers sets them for real
        except ValueError as e:
            bad.append(f"--levers: {e}")
    mangled = RG.msys_mangled(rest) if sys.platform != "win32" else []  # (a Windows path is fine on Windows)
    if mangled:
        bad.append(f"argument(s) rewritten by MSYS path conversion: {mangled} (start it with MSYS_NO_PATHCONV=1,"
                   " or from the board's own shell)")  # fmt: skip
    if a.require_overlay is not None:
        ok, why = RG.check_overlay(a.require_overlay, **(overlay_paths or {}))
        if not ok:
            bad.append(f"--require-overlay: {why}")
    if a.expect_pl_mhz > 0:
        try:
            ok, why = RG.check_pl_clock(a.expect_pl_mhz, pl_mhz)
        except Exception as e:  # noqa: BLE001 - no root / no /dev/mem: cannot confirm
            ok, why = False, f"PL clock 0 could not be read ({type(e).__name__}: {e})"
        if not ok:
            bad.append(f"--expect-pl-mhz: {why} (plclock.py set {a.expect_pl_mhz:g} --no-idle-check --apply,"
                       " then verify)")  # fmt: skip
    return bad


def install_guards(a) -> list[str]:
    done = []
    if a.expect_pl_mhz > 0:
        from fpga.board import run_guards as RG
        from fpga.board import runtime

        RG.patch_pl_clock_expect(runtime, a.expect_pl_mhz, log=lambda m: print(m, flush=True))
        done.append(f"PL clock must read {a.expect_pl_mhz:g} MHz at every policy load")
    if a.single_client or a.gc_freeze:
        from lerobot.transport import services_pb2_grpc

        from fpga.board import run_guards as RG

        fence = RG.ClientFence(a.single_client_idle_s, log=lambda m: print(m, flush=True)) if a.single_client else None
        RG.patch_registration(services_pb2_grpc, fence=fence, gc_freeze=a.gc_freeze,
                              log=lambda m: print(m, flush=True))  # fmt: skip
        if fence is not None:
            done.append(f"single client (a second Ready refused while one is active, idle {a.single_client_idle_s:g} s)")
        if a.gc_freeze:
            done.append("gc freeze after each policy load")
    if a.spec_claim_timeout_s > 0:
        from fpga.board import lazy_obs

        if hasattr(lazy_obs.SpecPre, "claim_timeout_s"):
            lazy_obs.SpecPre.claim_timeout_s = a.spec_claim_timeout_s
            done.append(f"speculator claim wait <= {a.spec_claim_timeout_s:g} s")
        else:
            done.append("speculator claim timeout: NO EFFECT (this lazy_obs.py predates it; copy the new one)")
    return done


def install_levers(a) -> list[str]:
    """--levers: contract_plan's list-only levers, process-wide, before serve_policy_fpga.main() builds the list
    (the serve_levers.py pattern, which the l10 board runs validated: selftest PASS, fload chunks bit-equal)."""
    if not getattr(a, "levers", ""):
        return []
    from fpga.board import cmdlist as CL

    lev = parse_levers(a.levers)
    CL.set_list_levers(**lev)
    o = CL.CP.OPT
    return [f"list levers pv1_addd={o['pv1_addd']} steps_down_xpitch={o['steps_down_xpitch']}"
            f" lm_down_xpitch={o['lm_down_xpitch']}"
            + (f" xpitch={o['xpitch']}" if o.get("xpitch") else "")]  # fmt: skip


def install(a) -> list[str]:
    done = install_levers(a) + install_guards(a)
    if a.health_log_s > 0 or a.async_log:
        from lerobot.async_inference import policy_server as ps  # its get_logger runs init_logging now

        if a.health_log_s > 0:  # before serve() wraps __init__ (jit, observation socket): they wrap this one
            from fpga.board.health import patch_server_health

            patch_server_health(ps, a.health_log_s, a.gc_warn_ms)
            done.append(f"health line every {a.health_log_s:g} s")
        if a.async_log:
            from fpga.board.client_guard import async_logging

            done.append(async_logging())
    return done


if __name__ == "__main__":
    ours, rest = own_args(sys.argv[1:])
    problems = startup_problems(ours, rest)
    if problems:
        for p in problems:
            print(f"serve_guarded: REFUSED: {p}", flush=True)
        sys.exit(2)
    sys.argv = [sys.argv[0], *rest]
    done = install(ours)
    print(f"serve_guarded: {', '.join(done) or 'nothing extra'}", flush=True)
    from fpga.board import serve_policy_fpga

    serve_policy_fpga.main()
