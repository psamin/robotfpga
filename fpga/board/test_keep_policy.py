"""Checks for serve_policy_fpga.py --keep-policy (fpga/board/keep_policy.py), no board.

Fast (stubs, ~5 s; pytest or plain python):
  1. KeepPolicy: SendPolicyInstructions one at a time (three at once: one load, two keeps, never two past the
     lock); the keep decision (same instructions keep, the device normalized; other fields / an extra client
     attribute / changed checkpoint files / a failed load / a replaced policy / a closed runtime reload); a
     waiting client that goes away loads nothing; the wait deadline aborts ABORTED (not retried); "not running" loads
     and changes nothing;
  2. reset_kept: waits for the previous client's chunks, then resets the policy, both pipelines (their
     per-call transition removed), the arena order and the server fields; a drain timeout changes nothing;
  3. serve() wiring with LeRobot's REAL PolicyServer and SendPolicyInstructions (stub policy class,
     processors and list runtime): without --keep-policy every connect reloads (as before); with it the same
     instructions keep, two overlapping connects never load in parallel (the second waits, then keeps), and
     every load or keep logs one "POLICY READY" line; --keep-policy-file saves a load's instructions and
     --preload loads them at the next start (a client connecting meanwhile waits, then keeps).

Real (--real, ~10-20 min on the laptop, ~6 GB): the -12392 checkpoint on the mock list runtime (the kernels'
int16 emulators) through serve() with the board's flags (--path list --inflight 2 --schedule jit --fast-host
--lazy-obs --fast-pre --spec-pre jit --threads 3 --keep-policy) and LeRobot's real PolicyServer, observations
through the real SendObservations (LeRobot's chunked bytes), replies from GetActions (compact reply):
session 1 (fresh load) chunks A, B; session 2 (reconnect, kept) chunks B, A; session 2b (reconnect while the
old client's chunk C is in flight: drained, its reply discarded) chunk A; session 3 (a forced full reload with
a second connect overlapping it: it waits, then keeps) chunk A. Every chunk of the same observation and RNG
seed must be bit-equal (torch.equal of every action, timesteps, timestamps) across the sessions.

    C:/kp/lerobot-venv/Scripts/python.exe fpga/board/test_keep_policy.py            # fast checks
    C:/kp/lerobot-venv/Scripts/python.exe fpga/board/test_keep_policy.py --real [--ckpt DIR] [--batches DIR]
"""

import argparse
import contextlib
import io
import json
import logging
import os
import pickle
import sys
import tempfile
import threading
import time
import types
from pathlib import Path
from queue import Queue

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from fpga.board import keep_policy as KP  # noqa: E402

DEFAULT_CKPT = ROOT / "build/ckpt/smolvla-12392/smolvla-so101_medicine_bottle_pickplace-12392-native"
DEFAULT_BATCHES = ROOT / "build/ckpt/smolvla-12392/batches-12392"
JOINTS = ["shoulder_pan", "shoulder_lift", "elbow_flex", "wrist_flex", "wrist_roll", "gripper"]
CAMS = {"camera1": (480, 640, 3), "camera2": (640, 480, 3)}  # H, W, C (laptop_client.ps1 after rotation)


# ---------------------------------------------------------------- fakes
class _Empty:
    pass


FAKE_PS = types.SimpleNamespace(services_pb2=types.SimpleNamespace(Empty=_Empty))


class _Specs:  # stands for RemotePolicyConfig
    def __init__(self, path="ck", n=50, device="cpu", **extra):
        self.policy_type, self.pretrained_name_or_path, self.actions_per_chunk = "smolvla", path, n
        self.lerobot_features, self.device, self.rename_map = {"observation.state": {"shape": (6,)}}, device, {}
        self.__dict__.update(extra)


class _Ctx:
    def __init__(self, active=True):
        self.active, self.aborted = active, None

    def peer(self):
        return "test:1"

    def is_active(self):
        return self.active() if callable(self.active) else self.active

    def abort(self, code, msg):
        self.aborted = (code, msg)
        raise RuntimeError(f"aborted {code}: {msg}")


class _Step:
    def __init__(self):
        self.resets = 0

    def reset(self):
        self.resets += 1


class _Pipe:
    def __init__(self):
        self.steps, self.resets = [_Step(), _Step()], 0

    def reset(self):
        self.resets += 1
        for s in self.steps:
            s.reset()

    def __call__(self, x):
        for s in self.steps:
            s._current_transition = x  # as ProcessorStep.__call__ paths do
        return x


class _Policy:
    def __init__(self):
        self.resets, self._queues = 0, {"action": ["stale"]}

    def reset(self):
        self.resets += 1
        self._queues = {"action": []}


class _Rt:
    def __init__(self, n=2):
        self.arenas = [types.SimpleNamespace(k=k) for k in range(n)]
        self.free = Queue()
        for a in reversed(self.arenas):  # deliberately out of order (as after some chunks)
            self.free.put(a)
        self._closed, self.close_timeout = False, 5.0


class _Server:
    def __init__(self):
        self.running, self.logger = True, logging.getLogger("test_keep_policy")
        self.policy, self.preprocessor, self.postprocessor = None, _Pipe(), _Pipe()


def _req(specs):
    return types.SimpleNamespace(data=pickle.dumps(specs))


class _Harness:
    """KeepPolicy around a stub load (sleeps, counts parallel loads, builds a new policy + runtime)."""

    def __init__(self, load_s=0.0, wait_s=30.0):
        self.rt, self.fp, self.load_s = None, ("dir", (("model.safetensors", 1, 1),)), load_s
        self.loads, self.resets, self.inside, self.max_inside, self.fail_next = 0, 0, 0, 0, False
        self.lock = threading.Lock()
        self.kp = KP.KeepPolicy(FAKE_PS, lambda: self.rt, wait_s=wait_s, poll_s=0.05, log=lambda m: None,
                                fingerprint=lambda p: self.fp)  # fmt: skip

    def load(self, server, request, context, keep):
        with self.lock:
            self.inside += 1
            self.max_inside = max(self.max_inside, self.inside)
        try:
            specs = pickle.loads(request.data)
            specs.device = "cpu"
            if keep:
                self.resets += 1
                return KP.reset_kept(server, specs, self.rt, FAKE_PS, log=lambda m: None)
            time.sleep(self.load_s)
            if self.fail_next:
                self.fail_next = False
                raise TypeError("Got unsupported ScalarType BFloat16")
            self.loads += 1
            server.policy, self.rt = _Policy(), _Rt()
            server.policy._fpga_list_runtime = self.rt
            return _Empty()
        finally:
            with self.lock:
                self.inside -= 1

    def call(self, server, specs, ctx=None):
        return self.kp.handle(server, _req(specs), ctx or _Ctx(), self.load)


# ---------------------------------------------------------------- 1. KeepPolicy
def test_one_at_a_time():
    h, srv = _Harness(load_s=0.4), _Server()
    out = []
    ts = [threading.Thread(target=lambda: out.append(h.call(srv, _Specs()))) for _ in range(3)]
    for t in ts:
        t.start()
        time.sleep(0.02)
    for t in ts:
        t.join(10)
    assert len(out) == 3 and all(isinstance(o, _Empty) for o in out), out
    assert h.max_inside == 1 and h.kp.max_active == 1, (h.max_inside, h.kp.max_active)
    assert h.loads == 1 and h.resets == 2 and h.kp.n["waited"] == 2, (h.loads, h.resets, h.kp.n)
    print(f"one at a time: 3 overlapping SendPolicyInstructions -> 1 load + 2 keeps, max 1 past the lock ({h.kp.stats()})")


def test_keep_decisions():
    h, srv = _Harness(), _Server()

    def step(specs, expect_keep, what):
        l0, r0 = h.loads, h.resets
        h.call(srv, specs)
        kept = h.resets == r0 + 1 and h.loads == l0
        assert kept == expect_keep, (what, kept, h.kp.n)

    step(_Specs(), False, "first connect")
    step(_Specs(), True, "same instructions")
    step(_Specs(device="cuda"), True, "device differs (the server forces cpu)")
    step(_Specs(n=40), False, "other actions_per_chunk")
    step(_Specs(n=40), True, "same as the new load")
    step(_Specs(n=40, fpga_fast_reply=[1]), False, "a client attribute added (compact reply)")
    step(_Specs(n=40, fpga_fast_reply=[1]), True, "same again")
    step(_Specs(path="other", n=40, fpga_fast_reply=[1]), False, "other checkpoint path")
    h.fp = ("dir", (("model.safetensors", 1, 2),))
    step(_Specs(path="other", n=40, fpga_fast_reply=[1]), False, "checkpoint files changed (mtime)")
    h.fail_next = True
    try:
        h.call(srv, _Specs(n=30))
    except TypeError:
        pass
    else:
        raise AssertionError("the failing load did not raise")
    step(_Specs(n=30), False, "after a failed load")
    step(_Specs(n=30), True, "after it loaded")
    srv.policy = _Policy()
    step(_Specs(n=30), False, "policy object replaced")
    h.rt._closed = True
    step(_Specs(n=30), False, "runtime closed")
    h.fp = None
    step(_Specs(n=30), False, "checkpoint not found locally")
    h.fp = ("dir", (("model.safetensors", 1, 2),))
    step(_Specs(n=30), False, "(load once more)")
    srv.running = False
    l0, r0, last = h.loads, h.resets, h.kp.loaded
    assert isinstance(h.call(srv, _Specs(n=30)), _Empty) and (h.loads, h.resets) == (l0, r0)
    assert h.kp.loaded is last and h.kp.n["not_running"] == 1
    srv.running = True
    step(_Specs(n=30), True, "running again: kept")
    assert h.kp.max_active == 1
    print(f"keep decisions: every case as expected ({h.kp.stats()})")


def test_wait_gone_and_timeout():
    h, srv = _Harness(load_s=1.0, wait_s=0.3), _Server()
    t = threading.Thread(target=lambda: h.call(srv, _Specs()))
    t.start()
    time.sleep(0.05)
    t0 = time.perf_counter()
    gone_at = t0 + 0.15
    out = h.call(srv, _Specs(n=7), _Ctx(active=lambda: time.perf_counter() < gone_at))
    assert isinstance(out, _Empty) and h.kp.n["gone"] == 1 and time.perf_counter() - t0 < 0.9
    ctx = _Ctx()
    try:
        h.call(srv, _Specs(n=8), ctx)
    except RuntimeError:
        pass
    else:
        raise AssertionError("no abort at the wait deadline")
    import grpc

    assert ctx.aborted is not None and ctx.aborted[0] == grpc.StatusCode.ABORTED, ctx.aborted
    t.join(10)
    assert h.loads == 1 and h.kp.n["timeouts"] == 1 and h.kp.max_active == 1, h.kp.n
    print(f"waiting: a client gone while waiting loads nothing; the deadline aborts ABORTED ({h.kp.stats()})")


# ---------------------------------------------------------------- 2. reset_kept
def test_reset_kept():
    srv, rt = _Server(), _Rt()
    srv.policy = _Policy()
    srv.preprocessor({"x": 1})
    srv.postprocessor({"x": 2})
    jit = types.SimpleNamespace(cv=threading.Condition(), core=types.SimpleNamespace(jobs={0: "job of the old client"}))
    srv._jit = jit
    held = rt.free.get()  # one arena out (a chunk reading its x_t)

    def finish():
        time.sleep(0.2)
        with jit.cv:
            jit.core.jobs.clear()
        time.sleep(0.1)
        rt.free.put(held)

    threading.Thread(target=finish).start()
    specs = _Specs(n=33)
    t0 = time.perf_counter()
    out = KP.reset_kept(srv, specs, rt, FAKE_PS, drain_s=5.0, log=lambda m: None)
    dt = time.perf_counter() - t0
    assert isinstance(out, _Empty) and dt >= 0.29, dt
    assert srv.policy.resets == 1 and srv.policy._queues == {"action": []}
    for p in (srv.preprocessor, srv.postprocessor):
        assert p.resets == 1 and all(s.resets == 1 and "_current_transition" not in vars(s) for s in p.steps)
    assert [rt.free.get_nowait().k for _ in range(2)] == [0, 1]
    assert (srv.device, srv.policy_type, srv.actions_per_chunk) == ("cpu", "smolvla", 33)
    assert srv.lerobot_features == specs.lerobot_features
    # drain timeout: nothing changed
    srv2, rt2 = _Server(), _Rt()
    srv2.policy = _Policy()
    srv2._jit = types.SimpleNamespace(cv=threading.Condition(), core=types.SimpleNamespace(jobs={1: "stuck"}))
    try:
        KP.reset_kept(srv2, specs, rt2, FAKE_PS, drain_s=0.2, log=lambda m: None)
    except RuntimeError as e:
        assert "still in flight" in str(e)
    else:
        raise AssertionError("no drain timeout")
    assert srv2.policy.resets == 0 and srv2.preprocessor.resets == 0
    print(f"reset_kept: waited {dt:.2f} s for the old chunks, then policy, pipelines, arenas 0..1, fields; timeout changes nothing")


def test_real_pipeline_transition():
    """LeRobot's own pipeline: a fresh step has no instance _current_transition; after a call it does;
    reset_pipeline removes it (the state of a fresh pipeline again)."""
    try:
        from lerobot.processor import DataProcessorPipeline, ProcessorStep
    except ImportError as e:
        print(f"SKIP test_real_pipeline_transition (lerobot not importable: {e})")
        return

    class Ident(ProcessorStep):
        def __call__(self, transition):
            self._current_transition = transition.copy()
            return transition

        def transform_features(self, features):
            return features

    fresh = Ident()
    assert "_current_transition" not in vars(fresh)
    pipe = DataProcessorPipeline(steps=[Ident()], to_transition=lambda x: x, to_output=lambda x: x)
    pipe({"observation": {"a": 1}})
    assert "_current_transition" in vars(pipe.steps[0])
    KP.reset_pipeline(pipe)
    assert "_current_transition" not in vars(pipe.steps[0]) and pipe.steps[0]._current_transition is None
    print("reset_pipeline on LeRobot's DataProcessorPipeline: the per-call transition removed, as a fresh step")


# ---------------------------------------------------------------- 3. serve() wiring (LeRobot's real server)
@contextlib.contextmanager
def _serve_patched(flags, load_s=0.3):
    """serve_policy_fpga.serve with `flags` on LeRobot's real PolicyServer class (restored afterwards), a
    stub policy class / processors (from_pretrained sleeps load_s and counts parallel loads), a stub list
    runtime, and ps.serve not started. Yields (server instance, stats, captured stdout lines)."""
    from lerobot.async_inference import policy_server as ps
    from lerobot.async_inference.configs import PolicyServerConfig

    from fpga.board import serve_policy_fpga as S

    snap_cls = dict(vars(ps.PolicyServer))
    snap_mod = {k: getattr(ps, k) for k in ("get_policy_class", "make_pre_post_processors", "serve")}
    snap_s = {k: getattr(S, k) for k in ("serve", "to_list", "LIST", "_RT")}
    argv = sys.argv
    st = {"from_pretrained": 0, "inside": 0, "max_inside": 0, "lock": threading.Lock()}

    class StubPolicy(_Policy):
        config = types.SimpleNamespace(image_features={})

        @classmethod
        def from_pretrained(cls, path):
            with st["lock"]:
                st["inside"] += 1
                st["max_inside"] = max(st["max_inside"], st["inside"])
            time.sleep(load_s)
            with st["lock"]:
                st["inside"] -= 1
                st["from_pretrained"] += 1
            return cls()

        def to(self, device):
            return self

    def to_list(policy):
        if S._RT is not None:
            S._RT._closed = True
        S._RT = _Rt()
        policy._fpga_list_runtime = S._RT
        return policy

    out = io.StringIO()
    got = {}
    try:
        ps.get_policy_class = lambda name: StubPolicy
        ps.make_pre_post_processors = lambda *a, **kw: (_Pipe(), _Pipe())
        ps.serve = lambda *a, **kw: None
        S.serve = lambda args, eng: got.update(args=args)
        sys.argv = ["serve_policy_fpga.py", "--path", "list", "--inflight", "2", "--schedule", "jit", *flags]
        S.main()
        S.serve = snap_s["serve"]
        S.LIST.update(backend="mock", clock_mhz=None)
        S.to_list, S._RT = to_list, None
        with contextlib.redirect_stdout(out):
            S.serve(got["args"], None)
            srv = ps.PolicyServer(PolicyServerConfig(host="127.0.0.1", port=8080, fps=30))
            try:
                yield srv, st, out
            finally:
                srv._jit.stop()
    finally:
        sys.argv = argv
        for k in list(vars(ps.PolicyServer)):
            if k not in snap_cls:
                delattr(ps.PolicyServer, k)
        for k, v in snap_cls.items():
            if vars(ps.PolicyServer).get(k) is not v:
                setattr(ps.PolicyServer, k, v)
        for k, v in snap_mod.items():
            setattr(ps, k, v)
        for k, v in snap_s.items():
            setattr(S, k, v)


def _connect(srv, specs, ctx=None):
    from lerobot.transport import services_pb2

    ctx = ctx or _Ctx()
    srv.Ready(services_pb2.Empty(), ctx)
    return srv.SendPolicyInstructions(services_pb2.PolicySetup(data=pickle.dumps(specs)), ctx)


def _lerobot_specs(path, n=50):
    from lerobot.async_inference.helpers import RemotePolicyConfig

    return RemotePolicyConfig("smolvla", str(path), {"observation.state": {"shape": (6,)}}, n, "cpu", {})


def test_serve_wiring():
    try:
        from lerobot.async_inference import policy_server  # noqa: F401
    except ImportError as e:
        print(f"SKIP test_serve_wiring (lerobot not importable: {e})")
        return
    with tempfile.TemporaryDirectory() as d:
        (Path(d) / "model.safetensors").write_bytes(b"0")
        # default: every connect reloads (unchanged)
        with _serve_patched([]) as (srv, st, out):
            for _ in range(2):
                _connect(srv, _lerobot_specs(d))
            ready = [ln for ln in out.getvalue().splitlines() if ln.startswith("POLICY READY")]
            assert st["from_pretrained"] == 2 and len(ready) == 2, (st, ready)
            assert getattr(type(srv), "_fpga_keep_policy", None) is None
        # --keep-policy
        with _serve_patched(["--keep-policy"]) as (srv, st, out):
            kp = type(srv)._fpga_keep_policy
            _connect(srv, _lerobot_specs(d))
            p0, rt0 = srv.policy, srv.policy._fpga_list_runtime
            srv._jit.core.offer("stale observation", 3, 0.0)
            _connect(srv, _lerobot_specs(d))
            assert st["from_pretrained"] == 1 and srv.policy is p0 and srv.policy._fpga_list_runtime is rt0
            assert srv._jit.core.latest is None and srv._jit.core.gen == 2 and rt0.on_event is not None
            assert srv.policy.resets == 1, srv.policy.resets
            # overlapping connects: the first reloads (other instructions), the second (same ones) waits, keeps
            t = threading.Thread(target=lambda: _connect(srv, _lerobot_specs(d, n=40)))
            t.start()
            time.sleep(0.1)
            t1 = time.perf_counter()
            _connect(srv, _lerobot_specs(d, n=40))
            waited = time.perf_counter() - t1
            t.join(10)
            assert st["from_pretrained"] == 2 and st["max_inside"] == 1 and kp.max_active == 1, (st, kp.n)
            assert kp.n["loads"] == 2 and kp.n["kept"] == 2 and kp.n["waited"] == 1 and waited >= 0.15, kp.n
            assert srv.actions_per_chunk == 40
            text = out.getvalue()
        ready = [ln for ln in text.splitlines() if ln.startswith("POLICY READY")]
        assert len(ready) == 4 and sum("kept, no reload" in ln for ln in ready) == 2, ready
    print(
        "serve() wiring on LeRobot's PolicyServer: default reloads every connect; --keep-policy keeps the same"
        f" instructions, serializes overlapping connects (second waited {waited:.2f} s, then kept); 4 POLICY READY"
        f" lines ({kp.stats()})"
    )


def test_preload():
    try:
        from lerobot.async_inference import policy_server  # noqa: F401
    except ImportError as e:
        print(f"SKIP test_preload (lerobot not importable: {e})")
        return
    with tempfile.TemporaryDirectory() as d:
        (Path(d) / "model.safetensors").write_bytes(b"0")
        saved = Path(d) / "instructions.pkl"
        flags = ["--keep-policy", "--keep-policy-file", str(saved)]
        with _serve_patched([*flags, "--preload"]) as (srv, st, out):  # no file yet: nothing preloaded
            time.sleep(0.2)
            assert st["from_pretrained"] == 0 and type(srv)._fpga_keep_policy.loaded is None
        with _serve_patched(flags) as (srv, st, out):
            _connect(srv, _lerobot_specs(d))  # a full load saves its instructions
            assert saved.is_file() and pickle.loads(saved.read_bytes()).actions_per_chunk == 50
        with _serve_patched([*flags, "--preload"], load_s=0.5) as (srv, st, out):  # a server restart
            kp = type(srv)._fpga_keep_policy
            time.sleep(0.1)  # the preload is loading; the client connects meanwhile: waits, then keeps
            _connect(srv, _lerobot_specs(d))
            assert st["from_pretrained"] == 1 and kp.n["loads"] == 1 and kp.n["kept"] == 1, (st, kp.n)
            assert kp.n["waited"] == 1 and kp.max_active == 1
            _connect(srv, _lerobot_specs(d, n=40))  # other instructions: a full load, as always
            assert st["from_pretrained"] == 2 and pickle.loads(saved.read_bytes()).actions_per_chunk == 40
            text = out.getvalue()
        ready = [ln for ln in text.splitlines() if ln.startswith("POLICY READY")]
        assert len(ready) == 3 and "kept, no reload" in ready[1], ready
    print(f"--preload: a restarted server loads the saved instructions; the client connecting meanwhile waited and kept ({kp.stats()})")


# ---------------------------------------------------------------- real: -12392 on the mock list runtime
def _raw_obs(seed: int, task: str):
    import numpy as np

    rng = np.random.default_rng(seed)
    raw = {f"{j}.pos": float(rng.normal() * 30) for j in JOINTS}
    for cam, shape in CAMS.items():
        raw[cam] = rng.integers(0, 256, shape, dtype=np.uint8)
    raw["task"] = task
    return raw


def real(ckpt: Path, batches: Path) -> dict:
    import torch
    from lerobot.async_inference import policy_server as ps
    from lerobot.async_inference.configs import PolicyServerConfig
    from lerobot.async_inference.helpers import TimedObservation
    from lerobot.transport import services_pb2
    from lerobot.transport.utils import send_bytes_in_chunks
    from lerobot.utils.feature_utils import hw_to_dataset_features

    from fpga.board import fast_host as FH
    from fpga.board import serve_policy_fpga as S

    d = torch.load(sorted(batches.glob("frame_*.pt"))[0], weights_only=False)
    task = d["batch"]["task"][0]
    hw = {f"{j}.pos": float for j in JOINTS} | dict(CAMS)
    feats = hw_to_dataset_features(hw, "observation", use_video=False)
    specs = _lerobot_specs(ckpt)
    specs.lerobot_features = feats
    setattr(specs, FH.CLIENT_ATTR, [FH.WIRE_VERSION])  # the compact reply, as the board's fast client asks
    got, serve_fn = {}, S.serve
    S.serve = lambda args, eng: got.update(args=args)
    sys.argv = ["serve_policy_fpga.py", "--path", "list", "--inflight", "2", "--schedule", "jit", "--fast-host",
                "--lazy-obs", "--fast-pre", "--spec-pre", "jit", "--threads", "3", "--keep-policy"]  # fmt: skip
    S.main()  # the board's flag checks and LIST, then the captured args
    S.serve = serve_fn
    S.LIST.update(backend="mock", clock_mhz=None)  # the kernels' emulators instead of the board's IP
    ps.serve = lambda *a, **kw: None  # no gRPC port: the test calls the servicer's methods directly
    serve_fn(got["args"], None)
    srv = ps.PolicyServer(PolicyServerConfig(host="127.0.0.1", port=8080, fps=30))
    srv.config.obs_queue_timeout = 3600.0
    kp = type(srv)._fpga_keep_policy
    ctx = _Ctx()

    def chunk(seed_obs: int, ts: int, seed_rng: int):
        torch.manual_seed(seed_rng)
        obs = TimedObservation(timestamp=1.7e9 + ts, timestep=ts, observation=_raw_obs(seed_obs, task), must_go=True)
        srv.SendObservations(send_bytes_in_chunks(pickle.dumps(obs), services_pb2.Observation, silent=True), ctx)
        r = srv.GetActions(services_pb2.Empty(), ctx)
        assert isinstance(r, services_pb2.Actions), "GetActions returned Empty"
        return FH.decode_reply(pickle.loads(r.data))

    def same(a, b):
        return len(a) == len(b) == 50 and all(
            p.get_timestep() == q.get_timestep() and p.get_timestamp() == q.get_timestamp()
            and torch.equal(p.get_action(), q.get_action())
            for p, q in zip(a, b, strict=True)
        )  # fmt: skip

    res = {"checkpoint": str(ckpt), "task": task}
    t0 = time.perf_counter()
    _connect(srv, specs, ctx)
    res["s1_fresh_load_s"] = round(time.perf_counter() - t0, 1)
    p1, rt1 = srv.policy, S._RT
    A1 = chunk(100, 5, 11)
    B1 = chunk(200, 6, 22)
    res["A_vs_B_differ"] = not same(A1, B1)
    # session 2: reconnect, same instructions: kept
    t0 = time.perf_counter()
    _connect(srv, specs, ctx)
    res["s2_keep_s"] = round(time.perf_counter() - t0, 2)
    res["s2_same_objects"] = srv.policy is p1 and S._RT is rt1 and kp.n["kept"] == 1
    B2 = chunk(200, 6, 22)
    A2 = chunk(100, 5, 11)
    res["s2_kept_equals_fresh"] = {"A": same(A1, A2), "B": same(B1, B2)}
    # session 2b: reconnect while the previous client's chunk is in flight (Ctrl-C of a running client): the
    # keep waits for it, its reply is discarded, the next chunk is the fresh-load one
    torch.manual_seed(44)
    obs = TimedObservation(timestamp=1.7e9 + 9, timestep=9, observation=_raw_obs(300, task), must_go=True)
    srv.SendObservations(send_bytes_in_chunks(pickle.dumps(obs), services_pb2.Observation, silent=True), ctx)
    t_wait = time.perf_counter() + 30
    while not srv._jit.core.jobs and time.perf_counter() < t_wait:
        time.sleep(0.01)
    inflight_before = len(srv._jit.core.jobs)
    t0 = time.perf_counter()
    _connect(srv, specs, ctx)
    res["s2b"] = {"inflight_at_reconnect": inflight_before, "keep_s": round(time.perf_counter() - t0, 1),
                  "inflight_after": len(srv._jit.core.jobs), "outbox_after": srv._jit.core.outbox is not None,
                  "kept": kp.n["kept"] == 2}  # fmt: skip
    A2b = chunk(100, 5, 11)
    res["s2b_after_drain_equals_fresh"] = same(A1, A2b)
    # session 3: a forced full reload, with a second connect overlapping it (waits, then keeps)
    kp.loaded = None  # as after a failed load: the next instructions reload
    out = {}

    def first():
        t = time.perf_counter()
        _connect(srv, specs, _Ctx())
        out["first_s"] = time.perf_counter() - t

    th = threading.Thread(target=first)
    th.start()
    time.sleep(2.0)
    t0 = time.perf_counter()
    _connect(srv, specs, _Ctx())
    out["second_s"] = time.perf_counter() - t0
    th.join()
    res["s3"] = {"reload_s": round(out["first_s"], 1), "overlapping_connect_s": round(out["second_s"], 1),
                 "new_policy": srv.policy is not p1 and S._RT is not rt1, "keep_stats": dict(kp.n),
                 "max_past_lock": kp.max_active}  # fmt: skip
    A3 = chunk(100, 5, 11)
    res["s3_reload_equals_fresh"] = same(A1, A3)
    srv._jit.stop()
    getattr(srv, "_fpga_spec", None) and srv._fpga_spec.stop()
    S._RT.close()
    s2b = res["s2b"]
    res["ok"] = bool(
        res["A_vs_B_differ"] and res["s2_same_objects"] and all(res["s2_kept_equals_fresh"].values())
        and s2b["inflight_at_reconnect"] == 1 and s2b["inflight_after"] == 0 and not s2b["outbox_after"]
        and s2b["kept"] and res["s2b_after_drain_equals_fresh"]
        and res["s3_reload_equals_fresh"] and res["s3"]["new_policy"] and kp.max_active == 1
        and kp.n["loads"] == 2 and kp.n["kept"] == 3 and kp.n["waited"] == 1
    )  # fmt: skip
    return res


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--real", action="store_true", help="the -12392 checkpoint on the mock list runtime")
    ap.add_argument("--ckpt", default=os.environ.get("FPGA_CKPT", str(DEFAULT_CKPT)))
    ap.add_argument("--batches", default=os.environ.get("FPGA_BATCHES", str(DEFAULT_BATCHES)))
    ap.add_argument("--out", help="write the --real result JSON here")
    a = ap.parse_args()
    if a.real:
        res = real(Path(a.ckpt), Path(a.batches))
        print(json.dumps(res, indent=1))
        if a.out:
            Path(a.out).write_text(json.dumps(res, indent=1))
        print("REAL PASS" if res["ok"] else "REAL FAIL")
        sys.exit(0 if res["ok"] else 1)
    for name, fn in list(globals().items()):
        if name.startswith("test_"):
            fn()
            print(f"PASS {name}", flush=True)
    print("ALL PASS")


if __name__ == "__main__":
    main()
