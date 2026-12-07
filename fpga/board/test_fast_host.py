"""Checks for serve_policy_fpga.py --fast-host (fpga/board/fast_host.py), light enough for the laptop: no
model, no board, LeRobot 0.6.2's REAL PolicyServer and RobotClient code in one process (the gRPC stub is
replaced by direct calls; the bytes between them are exactly what gRPC would carry).

  1. fast_host_check(): the torch patch quantizer vs contract.quant_rows, the skipped resize vs LeRobot's
     interpolate, the compact reply vs LeRobot's pickled reply (all bit for bit);
  2. the fast _put_qin writes the same bytes as build_smolvla.Program._put_qin (int16 rows + scales);
  3. client side: the same observations through server + client without the flag (LeRobot as is), with
     --fast-host on both sides, and with only one side patched: the TimedAction lists the client hands to its
     queue / aggregation must be identical (timestamps, timesteps, action bytes, dtype, shape, device). The
     policy is a stub whose normalized chunk depends on every camera pixel and the state (so the resize and
     the preprocessor matter); the preprocessor and postprocessor are the -12392 checkpoint's real ones;
  4. the observation sender (fast_host.patch_obs_sender, no checkpoint needed): ObsMailbox semantics (latest
     only, a must_go observation never replaced by a plain one, order kept; one producer + one consumer
     thread, 20000 puts), ObsPacer on a fake clock against a jit-like server with a one-thread sender model
     (obs age at take, sends/s, period, fallback after the server stops, the unconditional sends), and
     LeRobot's RobotClient stock vs async vs paced on scripted ticks: the same observation bytes and the same
     must_go event after every tick.

    C:/kp/lerobot-venv/Scripts/python.exe fpga/board/test_fast_host.py [--ckpt <-12392 dir>] [--n 3] [--sender-only]
"""

import argparse
import json
import pickle
import sys
import time
import types
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "fpga" / "kernels"))
sys.path.insert(0, str(ROOT / "fpga" / "kernels" / "sequencer"))
sys.path.insert(0, str(ROOT / "fpga" / "kernels" / "rope"))

DEFAULT_CKPT = ROOT / "build/ckpt/smolvla-12392/smolvla-so101_medicine_bottle_pickplace-12392-native"
JOINTS = ["shoulder_pan", "shoulder_lift", "elbow_flex", "wrist_flex", "wrist_roll", "gripper"]
CAMS = {"camera1": (480, 640, 3), "camera2": (640, 480, 3)}  # H, W, C (laptop_client.ps1 after rotation)
TASK = "Pick up the medicine bottle and place it on the plate"


def check_put_qin() -> dict:
    import numpy as np
    import torch

    import build_smolvla as BS
    from exec_ref import Memory

    from fpga.board import fast_host as FH

    fast = FH._put_qin_fast(BS.Program._put_qin)
    g = torch.Generator().manual_seed(3)
    x = torch.rand(2, 256, 768, generator=g) * 2 - 1
    x[1, 7] = 0.0  # a zero row: scale 1.0
    out = []
    for fn in (BS.Program._put_qin, fast):
        mem = Memory()
        mem.add_region(0x1000_0000, 4 << 20)
        A = types.SimpleNamespace(addr=0x1000_0000, stride=1 << 20, pitch=768 * 2 + 64)
        F = types.SimpleNamespace(addr=0x1030_0000, stride=4096)
        c = types.SimpleNamespace(slot=lambda s, A=A, F=F: {"A": A, "F": F}[s])
        prog = types.SimpleNamespace(exact=False, mem=mem)
        fn(prog, c, "A", "F", x)
        out.append(mem.read(0x1000_0000, 4 << 20))
    return {"bit_equal": out[0] == out[1], "nonzero_bytes": int(np.count_nonzero(np.frombuffer(out[0], np.uint8)))}


# ---------------------------------------------------------------- client side, in process
class MockFollower:
    name = "mock_so101"

    def __init__(self, seed):
        import numpy as np

        rng = np.random.default_rng(seed)
        self.frames = {k: rng.integers(0, 256, s, dtype=np.uint8) for k, s in CAMS.items()}
        self.q = {f"{j}.pos": float(v) for j, v in zip(JOINTS, rng.normal(0, 30, 6), strict=True)}

    observation_features = property(lambda self: {f"{j}.pos": float for j in JOINTS} | dict(CAMS))
    action_features = property(lambda self: {f"{j}.pos": float for j in JOINTS})

    def connect(self):
        pass

    def disconnect(self):
        pass

    def get_observation(self):
        return dict(self.q) | dict(self.frames)

    def send_action(self, action):
        return action


class Ctx:
    def peer(self):
        return "in-process"


class DirectStub:
    """services_pb2_grpc.AsyncInferenceStub, calling the server object directly (the same request bytes)."""

    def __init__(self, server, client):
        self.s, self.c, self.replies = server, client, []

    def Ready(self, req):  # noqa: N802
        return self.s.Ready(req, Ctx())

    def SendPolicyInstructions(self, req):  # noqa: N802
        return self.s.SendPolicyInstructions(req, Ctx())

    def SendObservations(self, it):  # noqa: N802
        return self.s.SendObservations(it, Ctx())

    def GetActions(self, req):  # noqa: N802
        r = self.s.GetActions(req, Ctx())
        self.replies.append(bytes(r.data) if hasattr(r, "data") else b"")
        self.c.shutdown_event.set()  # one chunk, then receive_actions' loop ends
        return r


def run_pair(seed: int, ckpt: Path, server_fast: bool, client_fast: bool, stamp: float) -> dict:
    """One observation from a fresh client to a fresh server; the TimedAction list the client aggregates."""
    import threading

    import torch
    from lerobot.async_inference import policy_server as ps
    from lerobot.async_inference import robot_client as rc
    from lerobot.async_inference.configs import PolicyServerConfig, RobotClientConfig
    from lerobot.policies.factory import make_pre_post_processors
    from lerobot.policies.smolvla.configuration_smolvla import SmolVLAConfig
    from lerobot.robots.so_follower.config_so_follower import SOFollowerRobotConfig

    from fpga.board import fast_host as FH

    saved = (ps.PolicyServer.SendPolicyInstructions, ps.PolicyServer._predict_action_chunk,
             rc.RobotClient.__init__, rc.pickle, rc.time, rc.make_robot_from_config)  # fmt: skip
    from lerobot.async_inference import helpers

    saved_resize = helpers.resize_robot_observation_image
    try:
        cfg_pol = SmolVLAConfig.from_pretrained(str(ckpt))
        cfg_pol.load_vlm_weights = False
        pre, post = make_pre_post_processors(
            cfg_pol, pretrained_path=str(ckpt),
            preprocessor_overrides={"device_processor": {"device": "cpu"},
                                    "rename_observations_processor": {"rename_map": {}}},
            postprocessor_overrides={"device_processor": {"device": "cpu"}},
        )  # fmt: skip

        class StubPolicy:
            config = cfg_pol

            def to(self, device):
                return self

            def predict_action_chunk(self, b):
                # a normalized chunk from every pixel and the normalized state (deterministic, float32)
                i1, i2 = b["observation.images.camera1"], b["observation.images.camera2"]
                st = b["observation.state"].float()
                f = torch.cat([i1.reshape(-1)[::4093][:150], i2.reshape(-1)[::4091][:150]])
                f = f * 2.0 - 1.0 + 1e-3 * (i1.sum() - i2.sum()) + 0.01 * st.sum()
                return f.reshape(1, 50, 6) + 0.1 * st.reshape(1, 1, 6)

        def instructions(self, request, context):  # LeRobot's, minus the from_pretrained weight load
            specs = pickle.loads(request.data)  # nosec - our own client
            self.device, self.policy_type = "cpu", specs.policy_type
            self.lerobot_features, self.actions_per_chunk = specs.lerobot_features, specs.actions_per_chunk
            self.policy = StubPolicy()
            self.preprocessor, self.postprocessor = pre, post
            return ps.services_pb2.Empty()

        ps.PolicyServer.SendPolicyInstructions = instructions
        if server_fast:
            FH.patch_server(ps, None)
            ps.PolicyServer._fpga_fast_reply_patched = False  # re-wrap per run (instructions was replaced)
        if client_fast:
            rc._fpga_fast_reply = False
            FH.patch_client(rc)
        robot = MockFollower(seed)
        rc.make_robot_from_config = lambda cfg: robot
        clock = iter([stamp + 0.001 * k for k in range(1000)])
        rc.time = types.SimpleNamespace(time=lambda: next(clock), perf_counter=time.perf_counter, sleep=time.sleep)
        server = ps.PolicyServer(PolicyServerConfig(host="127.0.0.1", port=1, fps=30, inference_latency=0.0))
        cl = rc.RobotClient(RobotClientConfig(
            policy_type="smolvla", pretrained_name_or_path=str(ckpt), robot=SOFollowerRobotConfig(port="mock", id="mock"),
            actions_per_chunk=50, task=TASK, server_address="127.0.0.1:1", policy_device="cpu",
            chunk_size_threshold=0.5, fps=30, aggregate_fn_name="weighted_average"))  # fmt: skip
        cl.channel.close()
        cl.stub = DirectStub(server, cl)
        got = []
        real_agg = cl._aggregate_action_queues
        cl._aggregate_action_queues = lambda acts, fn=None: (got.append(acts), real_agg(acts, fn))[1]
        cl.start_barrier = threading.Barrier(1)
        assert cl.start()
        cl.control_loop_observation(TASK)
        cl.receive_actions()
        assert len(got) == 1, f"{len(got)} chunks received"
        wire = pickle.loads(cl.stub.replies[0])  # nosec - our own server
        return {"actions": got[0], "compact": type(wire) is tuple, "bytes": len(cl.stub.replies[0]),
                "queue": [(a.get_timestep(), a.get_action().numpy().tobytes()) for a in cl.action_queue.queue]}  # fmt: skip
    finally:
        (ps.PolicyServer.SendPolicyInstructions, ps.PolicyServer._predict_action_chunk, rc.RobotClient.__init__,
         rc.pickle, rc.time, rc.make_robot_from_config) = saved  # fmt: skip
        helpers.resize_robot_observation_image = saved_resize
        ps.PolicyServer._fpga_fast_reply = False


# ---------------------------------------------------------------- 4. the observation sender (client)
class _O:
    """A stand-in TimedObservation for the mailbox (only must_go is read)."""

    def __init__(self, i, must_go=False):
        self.i, self.must_go = i, must_go

    def __repr__(self):
        return f"{self.i}{'!' if self.must_go else ''}"


def check_mailbox() -> dict:
    """ObsMailbox: latest-only, a must_go observation is never replaced by a plain one, order kept."""
    import random
    import threading

    from fpga.board.fast_host import ObsMailbox

    def drain(m):
        out = []
        while (o := m.get(timeout=0)) is not None:
            out.append(repr(o))
        return out

    cases = {  # puts -> what the sender gets
        "plain replaces plain": ([_O(1), _O(2), _O(3)], ["3"]),
        "plain waits behind must_go": ([_O(1, True), _O(2), _O(3)], ["1!", "3"]),
        "must_go replaces older plain": ([_O(1), _O(2, True)], ["2!"]),
        "newer must_go replaces must_go": ([_O(1, True), _O(2, True)], ["2!"]),
        "must_go, plain, must_go": ([_O(1, True), _O(2), _O(3, True), _O(4)], ["3!", "4"]),
    }
    ok, got = True, {}
    for name, (puts, want) in cases.items():
        m = ObsMailbox()
        for o in puts:
            m.put(o)
        got[name] = drain(m)
        ok = ok and got[name] == want
    m = ObsMailbox()
    t0 = time.monotonic()
    timeout_none = m.get(timeout=0.05) is None and time.monotonic() - t0 >= 0.045
    m.put(_O(7))
    m.close()
    closed = repr(m.get(timeout=0)) == "7" and m.get(timeout=None) is None  # pending first, then None (no hang)
    ok = ok and timeout_none and closed

    # threads: a fast producer, a slow consumer; every must_go put is delivered or followed by a newer delivered
    # must_go, deliveries are in put order, and the last put is always delivered
    rng = random.Random(0)
    m, recv = ObsMailbox(), []
    seq = [_O(i, rng.random() < 0.05) for i in range(20000)]

    def consumer():
        while (o := m.get(timeout=1.0)) is not None:
            recv.append(o)
            if rng.random() < 0.3:
                time.sleep(0.0002)

    th = threading.Thread(target=consumer)
    th.start()
    for o in seq:
        m.put(o)
        if o.i % 10 == 0:
            time.sleep(0.0002)  # (Windows: ~0.5-1 ms) so that a few thousand get through
    m.close()
    th.join(30)
    ids = [o.i for o in recv]
    musts = [o.i for o in recv if o.must_go]
    lost = [o.i for o in seq if o.must_go and not any(r >= o.i for r in musts)]
    threaded = {
        "puts": len(seq),
        "delivered": len(recv),
        "in_order": ids == sorted(ids) and len(set(ids)) == len(ids),
        "must_go_lost": len(lost),
        "last_delivered": bool(ids) and ids[-1] == seq[-1].i,
        "replaced_count_ok": m.replaced == len(seq) - len(recv),
    }
    ok = ok and threaded["in_order"] and not lost and threaded["last_delivered"] and threaded["replaced_count_ok"]
    ok = ok and 100 < len(recv) < len(seq) and sum(o.must_go for o in recv) > 10  # both paths exercised
    return {"ok": bool(ok), "cases": got, "threaded": threaded}


def sim_pacer(period=0.85, phase=0.31, transit=0.031, reply_after=0.98, secs=60.0, jitter=0.03, stop_at=None,
              seed=0, step_at=None, period2=None, clock_step=None, **kw):  # fmt: skip
    """A fake-clock 30 Hz client + jit-like server: the server takes its newest ARRIVED observation at
    T_n = phase + n * period (+- jitter), the chunk comes back reply_after later carrying the taken capture
    timestamp; the queue never empties (continuous regime). stop_at: the server stops replying then.
    step_at, period2: the server period becomes period2 at step_at s (a step in F). clock_step (at_s, delta_s):
    the client's time.time() steps by delta_s at at_s (the server is unaffected)."""
    import random

    from fpga.board.fast_host import ObsPacer

    rng = random.Random(seed)
    p = ObsPacer(fps=30, **kw)
    dt = 1 / 30
    t0 = 1.7e9
    sent, takes, replies, reasons = [], [], [], []  # sent: (capture, arrival)
    next_take = t0 + phase
    ages, fallback_ticks = [], []
    pending, free = None, 0.0
    late_ages = []  # (take time s, age)

    def _off(t):  # the client's clock offset at true time t
        return clock_step[1] if clock_step and t >= t0 + clock_step[0] else 0.0

    for i in range(int(secs * 30)):
        now = t0 + i * dt
        off = _off(now)
        while replies and replies[0][0] <= now:  # chunks that came back by now
            _, ts = replies.pop(0)
            p.chunk(ts, now + off)
        while next_take <= now:  # takes between the previous tick and this one
            arrived = [c for c, a in sent if a <= next_take]
            if arrived:
                cap = max(arrived)
                ages.append(next_take - cap)
                late_ages.append((next_take - t0, next_take - cap))
                takes.append(next_take)
                if stop_at is None or next_take < t0 + stop_at:
                    replies.append((next_take + reply_after, cap + _off(cap)))  # client-clock ts
            per = period2 if step_at is not None and next_take >= t0 + step_at else period
            next_take += per + rng.uniform(-jitter, jitter)
        r = p.decide(now + off)
        reasons.append(r)
        if r == "fallback":
            fallback_ticks.append(now - t0)
        if r is not None:
            p.sent(now + off, r, now + off)
            pending = now  # the latest-only mailbox (replaces an unsent one); server-side: true time
        # one sender thread: a send takes `transit` (pickle + link + server receive); it starts with the newest
        # pending observation as soon as the previous send is done
        if pending is not None and free <= now:
            sent.append((pending, max(free, pending) + transit))
            free, pending = max(free, pending) + transit, None
        nxt = now + dt
        while pending is not None and free < nxt:  # the sender frees before the next tick
            sent.append((pending, free + transit))
            free, pending = free + transit, None
    warm = 10.0
    steady = [a for a, t in zip(ages, takes, strict=True) if t > t0 + warm and (stop_at is None or t < t0 + stop_at)]
    steady.sort()
    n_send = sum(1 for c, _ in sent if c > t0 + warm and (stop_at is None or c < t0 + stop_at))
    span = (secs if stop_at is None else stop_at) - warm
    return {
        "period_est": round(p.period() or 0, 4),
        "age_ms_p50": round(1e3 * steady[len(steady) // 2], 1),
        "age_ms_p95": round(1e3 * steady[int(0.95 * (len(steady) - 1))], 1),
        "age_ms_max": round(1e3 * steady[-1], 1),
        "sends_per_s": round(n_send / span, 2),
        "first_fallback_s": fallback_ticks[0] if fallback_ticks else None,
        "fallback_ticks": len(fallback_ticks),
        "taken_kind": dict(p.taken_kind),
        "stale_takes_after_10s": [round(t, 1) for t, a in late_ages if t > warm and a > 0.1 + transit],
    }


def check_pacer() -> dict:
    """ObsPacer with a fake clock: obs age at take, send rate, fallback, must_go / empty queue / gate."""
    from fpga.board.fast_host import ObsPacer

    dt = 1 / 30
    out = {"steady": {}, "ok": True}
    for per in (0.76, 0.80, 0.825, 0.87, 1.2):
        for ph in (0.0, 0.013, 0.5):
            r = sim_pacer(period=per, phase=ph)
            out["steady"][f"P{per}_ph{ph}"] = r
            # the taken observation is at most ~2 ticks + transit old (1 tick of capture spacing, the take jitter)
            out["ok"] &= r["age_ms_p95"] <= 1e3 * (2 * dt + 0.031) + 1 and r["sends_per_s"] < 12
            out["ok"] &= abs(r["period_est"] - per) < 0.05 and r["fallback_ticks"] == 0
    # a send slower than a tick (board SSH link at 59 MB/s: ~45 ms per observation): the sender is the limit
    for per in (0.76, 0.87):
        r = sim_pacer(period=per, phase=0.2, transit=0.045)
        out["steady"][f"P{per}_send45ms"] = r
        out["ok"] &= r["age_ms_p95"] <= 1e3 * (3 * dt + 0.045) + 1 and r["fallback_ticks"] == 0
    # the server stops replying at 40 s: full rate from 1.5 periods after the last chunk on
    r = sim_pacer(period=0.85, phase=0.2, stop_at=40.0)
    out["stopped"] = r
    out["ok"] &= r["first_fallback_s"] is not None and 40.0 + 0.98 < r["first_fallback_s"] < 40.0 + 0.98 + 1.5 * 0.85 + 2 * dt
    # a step in F (the server period) and a backward step of the client's time.time(): the pacer re-locks
    # (period from the chunk arrival spacing; a clock step back resets the timing). Anchor-spacing periods
    # took 20-55 s with 0.1-0.5 s stale takes after such an F step, and a -5 s clock step gave ~8 s of stale
    # (up to 1.1 s old) takes.
    out["relock"] = {}
    for name, kw, at in (("F0.87to0.76", dict(period=0.87, step_at=30, period2=0.76), 30),
                         ("F0.87to0.70", dict(period=0.87, step_at=30, period2=0.70), 30),
                         ("F0.76to0.87", dict(period=0.76, step_at=30, period2=0.87), 30),
                         ("clock-5s", dict(period=0.85, clock_step=(30, -5.0)), 30)):  # fmt: skip
        r = sim_pacer(phase=0.2, secs=70, **kw)
        st = r.pop("stale_takes_after_10s")
        r["stale_takes"], r["last_stale_s"] = len(st), max(st, default=None)
        out["relock"][name] = r
        out["ok"] &= all(at <= t < at + 12 for t in st) and len(st) <= 10
    # unconditional sends
    p = ObsPacer(fps=30, background_hz=0)
    for k in range(4):  # learning: 2 anchors -> period 0.85
        p.chunk(1000.0 + 0.85 * k, 1000.0 + 0.85 * k + 0.98)
    now = 1000.0 + 0.85 * 3 + 0.98 + 0.4  # between windows, recent chunk
    forced = {
        "idle": p.decide(now),
        "must_go": p.decide(now, must_go=True),
        "queue_empty": p.decide(now, queue_empty=True),
        "gate_reopened": p.decide(now, gate_reopened=True),
        "window": p.decide(1000.0 + 0.85 * 5 - dt),
        "learning": ObsPacer().decide(5.0),
    }
    out["forced"] = forced
    out["ok"] &= forced == {"idle": None, "must_go": "must_go", "queue_empty": "queue_empty",
                            "gate_reopened": "gate_reopened", "window": "window", "learning": "learning"}  # fmt: skip
    out["ok"] = bool(out["ok"])
    return out


def check_obs_sender_bytes(n: int = 12) -> dict:
    """LeRobot's RobotClient, stock vs patch_obs_sender (async, paced): the same scripted ticks (queue empty /
    not, must_go event set / not, a fake time.time) must send the same observation bytes (pickle of the
    TimedObservation: frames, joints, task, timestamp, timestep, must_go) and leave the must_go event the same
    after each tick. The sender thread is drained after each tick (so nothing is replaced: a byte check)."""
    import threading

    from lerobot.async_inference import robot_client as rc
    from lerobot.async_inference.configs import RobotClientConfig
    from lerobot.robots.so_follower.config_so_follower import SOFollowerRobotConfig

    from fpga.board import fast_host as FH

    script = [(empty, ev, la) for empty, ev, la in [(True, True, -1), (True, False, -1), (False, False, 3),
              (False, True, 4), (True, True, 9), (True, True, 9), (False, False, 10), (True, False, 11),
              (False, True, 12), (True, True, 13), (False, False, 14), (True, True, 15)]][:n]  # fmt: skip
    saved = (rc.RobotClient.control_loop_observation, rc.RobotClient._aggregate_action_queues, rc.RobotClient.stop,
             getattr(rc, "_fpga_obs_sender", None), rc.time, rc.make_robot_from_config)  # fmt: skip
    results = {}
    try:
        for mode in ("stock", "async", "paced"):
            if mode != "stock":
                rc._fpga_obs_sender = None
                FH.patch_obs_sender(rc, paced=mode == "paced", log_every_s=0)
            robot = MockFollower(5)
            rc.make_robot_from_config = lambda cfg, robot=robot: robot
            clock = iter([1.7634e9 + 0.0333 * k for k in range(1000)])
            rc.time = types.SimpleNamespace(time=lambda: next(clock), perf_counter=time.perf_counter, sleep=time.sleep)
            cl = rc.RobotClient(RobotClientConfig(
                policy_type="smolvla", pretrained_name_or_path="stub", robot=SOFollowerRobotConfig(port="mock", id="mock"),
                actions_per_chunk=50, task=TASK, server_address="127.0.0.1:1", policy_device="cpu",
                chunk_size_threshold=0.5, fps=30, aggregate_fn_name="weighted_average"))  # fmt: skip
            cl.channel.close()
            sent, lock = [], threading.Lock()

            class Stub:
                def SendObservations(self, it):  # noqa: N802
                    with lock:
                        sent.append(b"".join(bytes(m.data) for m in it))

            cl.stub = Stub()
            ev_after = []
            from lerobot.async_inference.helpers import TimedAction

            for k, (empty, ev, la) in enumerate(script):
                with cl.action_queue_lock:
                    cl.action_queue.queue.clear()
                    if not empty:
                        cl.action_queue.put(TimedAction(timestamp=0.0, timestep=la + 1, action=None))
                cl.latest_action = la
                (cl.must_go.set if ev else cl.must_go.clear)()
                if mode == "paced":  # the pacer would skip some ticks on its own: keep it in its full-rate state
                    st = getattr(cl, "_fpga_obs_sender", None)
                    if st is not None:
                        st.last_call = None
                cl.control_loop_observation(TASK)
                t_end = time.monotonic() + 5
                while len(sent) < k + 1 and time.monotonic() < t_end:
                    time.sleep(0.001)
                ev_after.append(cl.must_go.is_set())
            cl.stop()
            results[mode] = (sent, ev_after)
    finally:
        (rc.RobotClient.control_loop_observation, rc.RobotClient._aggregate_action_queues, rc.RobotClient.stop,
         rc._fpga_obs_sender, rc.time, rc.make_robot_from_config) = saved  # fmt: skip
    ref = results["stock"]
    musts = [pickle.loads(b).must_go for b in ref[0]]  # nosec - our own bytes
    out = {
        m: {"ticks": len(s), "same_bytes": s == ref[0], "same_must_go_event": e == ref[1]}
        for m, (s, e) in results.items()
    }
    out["stock_must_go"] = musts
    out["ok"] = bool(
        len(ref[0]) == len(script) and all(v["same_bytes"] and v["same_must_go_event"] for k, v in out.items()
                                           if isinstance(v, dict))  # fmt: skip
        and any(musts) and not all(musts)
    )
    return out


def check_sender_survives() -> dict:
    """The sender thread keeps sending after a send raises something other than grpc.RpcError (a closed
    channel's ValueError, a pickle error): LeRobot's inline send is inside the control loop's catch-all, so it
    would log and go on; a dead sender thread would starve the server silently."""
    from lerobot.async_inference import robot_client as rc
    from lerobot.async_inference.configs import RobotClientConfig
    from lerobot.robots.so_follower.config_so_follower import SOFollowerRobotConfig

    from fpga.board import fast_host as FH

    saved = (rc.RobotClient.control_loop_observation, rc.RobotClient._aggregate_action_queues, rc.RobotClient.stop,
             getattr(rc, "_fpga_obs_sender", None), rc.make_robot_from_config)  # fmt: skip
    try:
        rc._fpga_obs_sender = None
        FH.patch_obs_sender(rc, paced=False, log_every_s=0)
        robot = MockFollower(7)
        rc.make_robot_from_config = lambda cfg: robot
        cl = rc.RobotClient(RobotClientConfig(
            policy_type="smolvla", pretrained_name_or_path="stub", robot=SOFollowerRobotConfig(port="mock", id="mock"),
            actions_per_chunk=50, task=TASK, server_address="127.0.0.1:1", policy_device="cpu",
            chunk_size_threshold=0.5, fps=30, aggregate_fn_name="weighted_average"))  # fmt: skip
        cl.channel.close()
        calls = []

        class Stub:
            def SendObservations(self, it):  # noqa: N802
                calls.append(b"".join(bytes(m.data) for m in it))
                if len(calls) == 1:
                    raise ValueError("Cannot invoke RPC on closed channel!")

        cl.stub = Stub()
        for _ in range(3):
            cl.control_loop_observation(TASK)
            t_end = time.monotonic() + 5
            n = len(calls)
            while len(calls) == n and time.monotonic() < t_end:
                time.sleep(0.001)
        st = cl._fpga_obs_sender
        alive = st.thread.is_alive()
        cl.stop()
        out = {"calls": len(calls), "failed": st.failed, "sent": st.sent, "alive_after_error": alive}
    finally:
        (rc.RobotClient.control_loop_observation, rc.RobotClient._aggregate_action_queues, rc.RobotClient.stop,
         rc._fpga_obs_sender, rc.make_robot_from_config) = saved  # fmt: skip
    out["ok"] = out["calls"] == 3 and out["failed"] == 1 and out["sent"] == 2 and alive
    return out


def check_obs_sender() -> dict:
    out = {"mailbox": check_mailbox(), "pacer": check_pacer(), "bytes": check_obs_sender_bytes(),
           "survives": check_sender_survives()}  # fmt: skip
    out["ok"] = all(v["ok"] for v in out.values())
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", default=str(DEFAULT_CKPT))
    ap.add_argument("--n", type=int, default=3, help="observations (random frames, seeds 0..n-1)")
    ap.add_argument("--sender-only", action="store_true", help="only the observation sender checks (no ckpt)")
    a = ap.parse_args()
    import torch

    from fpga.board import fast_host as FH

    torch.set_num_threads(3)
    snd = check_obs_sender()
    print(json.dumps(snd), flush=True)
    if a.sender_only:
        print(f"{'PASS' if snd['ok'] else 'FAIL'}: observation sender (mailbox, pacer, bytes)")
        sys.exit(0 if snd["ok"] else 1)
    res = {"fast_host_check": FH.fast_host_check(), "put_qin": check_put_qin()}
    print(json.dumps(res), flush=True)
    rows = []
    for seed in range(a.n):
        stamp = 1.7634e9 + 12.345678 * seed
        runs = {
            mode: run_pair(seed, Path(a.ckpt), sf, cf, stamp)
            for mode, sf, cf in (("off", False, False), ("on", True, True), ("server_only", True, False),
                                 ("client_only", False, True))  # fmt: skip
        }
        ref = runs["off"]
        row = {"seed": seed, "bytes": {m: r["bytes"] for m, r in runs.items()},
               "compact": {m: r["compact"] for m, r in runs.items()},
               "same_actions_as_off": {m: FH.same_actions(ref["actions"], r["actions"]) for m, r in runs.items()},
               "same_queue_as_off": {m: r["queue"] == ref["queue"] for m, r in runs.items()},
               "first_action": ref["actions"][0].get_action().tolist(),
               "labels": [ref["actions"][0].timestep, ref["actions"][0].timestamp]}  # fmt: skip
        rows.append(row)
        print(json.dumps(row), flush=True)
    ok = (
        snd["ok"]
        and res["fast_host_check"]["ok"]
        and res["put_qin"]["bit_equal"]
        and all(all(r["same_actions_as_off"].values()) and all(r["same_queue_as_off"].values()) for r in rows)
        and all(r["compact"] == {"off": False, "on": True, "server_only": False, "client_only": False} for r in rows)
    )
    print(f"{'PASS' if ok else 'FAIL'}: --fast-host bit-identical on the client side ({len(rows)} observations)")
    sys.exit(0 if ok else 1)


if __name__ == "__main__":
    main()
