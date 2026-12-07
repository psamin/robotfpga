"""Tests of fpga/board/run_guards.py, serve_guarded.py's new start-up checks and lazy_obs.SpecPre's claim timeout
(laptop, no board, no gRPC server, no model).

    C:/kp/lerobot-venv/Scripts/python.exe fpga/board/test_run_guards.py"""

import gc
import json
import sys
import tempfile
import threading
import time
import types
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from fpga.board import run_guards as RG  # noqa: E402


def test_msys():
    bad = RG.msys_mangled(["--model", "C:/Program Files/Git/home/ubuntu/ckpt", "--x=D:\\y", "/home/ubuntu/ok",
                           "0.5", "fpga/board/serve_policy_fpga.py", "--port", "8080"])  # fmt: skip
    assert bad == ["C:/Program Files/Git/home/ubuntu/ckpt", "--x=D:\\y"], bad
    assert RG.msys_mangled(["--obs-socket", "8081", "--host", "127.0.0.1"]) == []


def _tree(d: Path, state="operating", pynq_bits=(), fw=None, marker=None) -> dict:
    (d / "pynq").mkdir(parents=True, exist_ok=True)
    (d / "state").write_text(state + "\n")
    if pynq_bits:
        (d / "pynq" / "global_pl_state.json").write_text(json.dumps({"bitfile_name": list(pynq_bits)}))
    fwp = d / "firmware-name"
    if fw is not None:
        fwp.write_bytes(fw.encode() + b"\0")
    mk = d / "marker.json"
    if marker is not None:
        mk.write_text(json.dumps({"bit": marker}))
    return dict(fpga_mgr=str(d / "state"), fw_name=str(fwp), pynq_glob=str(d / "pynq" / "*.json"), marker=str(mk))


def test_overlay():
    with tempfile.TemporaryDirectory() as t:
        p = _tree(Path(t) / "a", pynq_bits=["/home/ubuntu/smolvla/float_r240f13.bit"])
        assert RG.check_overlay("float", **p)[0]
        assert RG.check_overlay("f13", **p)[0]
        ok, why = RG.check_overlay("f11", **p)
        assert not ok and "f11" in why, why
        p = _tree(Path(t) / "b", state="unknown", pynq_bits=["float_r240f11.bit"])
        assert not RG.check_overlay("float", **p)[0]
        p = _tree(Path(t) / "c", fw="k26-starter-kits.bit.bin", pynq_bits=["float_r240f11.bit"])
        ok, why = RG.check_overlay("float", **p)
        assert not ok and "boot design" in why, why
        p = _tree(Path(t) / "d")  # operating, nothing names a bitstream: cannot confirm = refuse
        ok, why = RG.check_overlay("float", **p)
        assert not ok and "no loaded-bitstream record" in why, why
        p = _tree(Path(t) / "e", marker="float_r240f13.bit")
        assert RG.check_overlay("float", **p)[0]
        p = _tree(Path(t) / "f", state="missing-dir")
        Path(p["fpga_mgr"]).unlink()
        ok, why = RG.check_overlay("float", **p)
        assert not ok and "unknown" in why, why


def test_clock():
    assert RG.check_pl_clock(250, 250.0)[0]
    assert RG.check_pl_clock(250, 249.9975)[0]
    ok, why = RG.check_pl_clock(250, 216.76)
    assert not ok and "216.7600" in why, why
    assert not RG.check_pl_clock(250, 200.0)[0]

    got = {"set": 216.76, "read": 250.0}
    rt = types.SimpleNamespace(set_pl_clock=lambda mhz: got["set"], read_pl_clock=lambda: got["read"])
    logs = []
    RG.patch_pl_clock_expect(rt, 250, log=logs.append)
    RG.patch_pl_clock_expect(rt, 250, log=logs.append)  # twice: still one check around the real function
    assert rt.read_pl_clock() == 250.0
    try:
        rt.set_pl_clock(250)
        raise AssertionError("216.76 accepted")
    except RuntimeError as e:
        assert "216.7600" in str(e)
    got["set"] = 250.0
    assert rt.set_pl_clock(250) == 250.0
    assert rt.set_pl_clock._fpga_real(250) == 250.0 and not hasattr(rt.set_pl_clock._fpga_real, "_fpga_expect")
    assert len(logs) == 1, logs


class _Abort(Exception):
    pass


class _Ctx:
    def __init__(self, peer):
        self._peer, self.aborted = peer, None

    def peer(self):
        return self._peer

    def abort(self, code, msg):
        self.aborted = (code, msg)
        raise _Abort(msg)


def test_fence():
    import grpc

    now = [100.0]
    logs = []
    f = RG.ClientFence(idle_s=3.0, log=logs.append, clock=lambda: now[0])
    calls = []
    ready = f.wrap_ready(lambda req, ctx: calls.append(("ready", ctx.peer())) or "empty")
    gate, entered = threading.Event(), threading.Event()

    def ga_real(req, ctx):
        entered.set()
        gate.wait(5)
        return "actions"

    ga = f.wrap_get_actions(ga_real)
    assert ready(None, _Ctx("ipv4:127.0.0.1:5000")) == "empty"
    th = threading.Thread(target=lambda: ga(None, _Ctx("ipv4:127.0.0.1:5000")))
    th.start()
    assert entered.wait(5)
    c = _Ctx("ipv4:127.0.0.1:6000")
    try:
        ready(None, c)
        raise AssertionError("second client accepted while the first has a GetActions in flight")
    except _Abort:
        pass
    assert c.aborted[0] == grpc.StatusCode.FAILED_PRECONDITION and "in flight" in c.aborted[1], c.aborted
    assert ready(None, _Ctx("ipv4:127.0.0.1:5000")) == "empty"  # the active client itself: allowed
    gate.set()
    th.join(5)
    now[0] += 1.0
    try:
        ready(None, _Ctx("ipv4:127.0.0.1:6000"))
        raise AssertionError("second client accepted 1 s after the first one's last GetActions")
    except _Abort as e:
        assert "ago" in str(e)
    now[0] += 2.5  # 3.5 s idle: the first client has gone
    assert ready(None, _Ctx("ipv4:127.0.0.1:6000")) == "empty"
    assert f.refused == 2 and f.accepted == 3, (f.refused, f.accepted)
    assert [p for k, p in calls] == ["ipv4:127.0.0.1:5000", "ipv4:127.0.0.1:5000", "ipv4:127.0.0.1:6000"]
    # GetActions raising still ends the in-flight count
    def boom(req, ctx):
        raise ValueError("x")

    gb = f.wrap_get_actions(boom)
    try:
        gb(None, _Ctx("ipv4:127.0.0.1:7000"))
    except ValueError:
        pass
    assert "ipv4:127.0.0.1:7000" not in f.inflight and "ipv4:127.0.0.1:7000" in f.last_end


def test_registration_and_server_gc_freeze():
    reg = {}

    def add(servicer, server):
        reg.update(servicer=servicer, server=server)

    mod = types.SimpleNamespace(add_AsyncInferenceServicer_to_server=add)

    class Servicer:
        def __init__(self):
            self.seen = []

        def SendObservations(self, it, ctx):  # noqa: N802
            self.seen.append("obs")
            return "e"

        def GetActions(self, req, ctx):  # noqa: N802
            return "a"

        def Ready(self, req, ctx):  # noqa: N802
            return "r"

        def SendPolicyInstructions(self, req, ctx):  # noqa: N802
            return "p"

    logs = []
    fence = RG.ClientFence(log=logs.append)
    RG.patch_registration(mod, fence=fence, gc_freeze=True, log=logs.append)
    RG.patch_registration(mod, fence=fence, gc_freeze=True, log=logs.append)  # re-patch wraps the real one only
    s = Servicer()
    mod.add_AsyncInferenceServicer_to_server(s, "srv")
    p = reg["servicer"]
    assert reg["server"] == "srv" and p is not s
    assert p.SendObservations(iter(()), _Ctx("x")) == "e" and s.seen == ["obs"]
    assert p.Ready(None, _Ctx("ipv4:a:1")) == "r"
    assert p.GetActions(None, _Ctx("ipv4:a:1")) == "a"
    assert "ipv4:a:1" in fence.last_end
    gc.unfreeze()
    assert p.SendPolicyInstructions(None, _Ctx("ipv4:a:1")) == "p"
    try:
        assert gc.get_freeze_count() > 0
        assert any(m.startswith("gc freeze:") and "after the policy load" in m for m in logs), logs
    finally:
        gc.unfreeze()


def test_client_gc_freeze():
    class RobotClient:
        def __init__(self, ok):
            self.ok = ok
            self.logger = types.SimpleNamespace(info=lambda m: self.lines.append(m), warning=print)
            self.lines = []

        def start(self):
            return self.ok

    rc = types.SimpleNamespace(RobotClient=RobotClient)
    assert "gc freeze after start" in RG.patch_client_gc_freeze(rc)
    assert "already" in RG.patch_client_gc_freeze(rc)
    gc.unfreeze()
    bad = RobotClient(False)
    assert bad.start() is False and gc.get_freeze_count() == 0 and bad.lines == []
    good = RobotClient(True)
    try:
        assert good.start() is True and gc.get_freeze_count() > 0
        assert good.lines and good.lines[0].startswith("gc freeze:")
    finally:
        gc.unfreeze()


class _Obs:
    def __init__(self, ts):
        self.ts, self.claimed = ts, False

    def get_timestep(self):
        return self.ts


def test_spec_claim_timeout():
    from fpga.board.lazy_obs import SpecPre

    assert SpecPre.claim_timeout_s is None  # default: unchanged behaviour
    release = threading.Event()
    started = threading.Event()

    def prepare(obs, cancelled):
        started.set()
        release.wait(10)
        return types.SimpleNamespace(t={"x": 0.001})

    # default (no limit): the claim waits for the slow worker and gets its result
    logs = []
    sp = SpecPre(prepare, mode="eager", log=logs.append)
    o = _Obs(1)
    sp.offer(o)
    assert started.wait(5)
    threading.Timer(0.3, release.set).start()
    t0 = time.monotonic()
    prep = sp.claim(o)
    assert prep is not None and prep.info["kind"] == "waited" and time.monotonic() - t0 >= 0.25
    sp.stop()

    # with a limit: a hung worker -> None after the limit (the job pre-processes it itself), no stale result
    release.clear()
    started.clear()
    logs = []
    SpecPre.claim_timeout_s = 0.2
    try:
        sp = SpecPre(prepare, mode="eager", log=logs.append)
        o = _Obs(2)
        sp.offer(o)
        assert started.wait(5)
        t0 = time.monotonic()
        prep = sp.claim(o)
        dt = time.monotonic() - t0
        assert prep is None and 0.18 <= dt < 1.5, (prep, dt)
        assert sp.n["timeout"] == 1 and sp.n["none"] == 1
        assert any("claim waited 0.2 s" in m for m in logs), logs
        release.set()  # the worker finishes late: its result is never handed to a claim by id
        for _ in range(100):
            with sp.cv:
                if sp.working is None:
                    break
            time.sleep(0.01)
        with sp.cv:
            assert sp.results == {} and sp.urgent == []
            assert sp.done is not None and sp.done[0] is o
        # a fast worker under the limit: still a normal "waited" / "hit"
        o3 = _Obs(3)
        sp.offer(o3)
        prep = sp.claim(o3)
        assert prep is not None and prep.info["kind"] in ("waited", "hit", "cold"), prep
        sp.stop()
    finally:
        SpecPre.claim_timeout_s = None


def test_serve_guarded_args():
    from fpga.board import serve_guarded as SG

    ours, rest = SG.own_args(["--single-client", "--expect-pl-mhz", "250", "--require-overlay", "float",
                              "fpga/board/serve_policy_fpga.py", "--path", "list", "--port", "8080"])  # fmt: skip
    assert ours.single_client and ours.expect_pl_mhz == 250 and ours.require_overlay == "float"
    assert rest == ["--path", "list", "--port", "8080"], rest
    ours, rest = SG.own_args(["--require-overlay", "f13", "--path", "list"])
    assert ours.require_overlay == "f13" and rest == ["--path", "list"]
    ours, rest = SG.own_args(["--path", "list"])  # nothing of ours: nothing checked
    assert SG.startup_problems(ours, rest) == []
    with tempfile.TemporaryDirectory() as t:
        good = _tree(Path(t) / "g", pynq_bits=["float_r240f13.bit"])
        ours, rest = SG.own_args(["--require-overlay", "float", "--expect-pl-mhz", "250", "--model",
                                  "C:/Program Files/Git/x"])  # fmt: skip
        bad = SG.startup_problems(ours, rest, overlay_paths=good, pl_mhz=216.76)
        if sys.platform == "win32":  # a Windows path is legitimate on Windows: only the clock refuses here
            assert len(bad) == 1 and "216.7600" in bad[0], bad
            real = SG.sys.platform
            SG.sys.platform = "linux"
            try:
                bad = SG.startup_problems(ours, rest, overlay_paths=good, pl_mhz=216.76)
            finally:
                SG.sys.platform = real
        assert len(bad) == 2 and "MSYS" in bad[0] and "216.7600" in bad[1], bad
        ours, rest = SG.own_args(["--require-overlay", "float", "--expect-pl-mhz", "250", "--model", "/home/ubuntu/x"])
        assert SG.startup_problems(ours, rest, overlay_paths=good, pl_mhz=250.0) == []
        none = _tree(Path(t) / "n", state="unknown")
        assert len(SG.startup_problems(ours, rest, overlay_paths=none, pl_mhz=250.0)) == 1


if __name__ == "__main__":
    fails = 0
    for name, fn in list(globals().items()):
        if name.startswith("test_") and callable(fn):
            try:
                fn()
                print(f"PASS {name}", flush=True)
            except Exception as e:  # noqa: BLE001
                fails += 1
                import traceback

                traceback.print_exc()
                print(f"FAIL {name}: {e!r}", flush=True)
    print("ALL PASS" if not fails else f"{fails} FAILED", flush=True)
    sys.exit(1 if fails else 0)
