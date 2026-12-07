"""fpga/board/jit_schedule.py without a board: the just-in-time decisions on a fake clock (newest
observation, taken when the FPGA is about to free minus the pre-processing time, at most K in flight, outbox
held until GetActions, newest chunk wins, a reset discards in-flight replies), the same decisions against the
client model of build/brief/fallback200/server_pipe_sim.py (duty at link 0), the threaded scheduler on
cmdlist's real engine thread with a sleeping stub FPGA (one list at a time, lists back to back, events
mapped), the PolicyServer patch (LeRobot's filter order, GetActions from the outbox, reset), and the numbers:
the same observation gives the same chunk through LeRobot's stock GetActions and through the jit path
(LeRobot's real PolicyServer and raw_observation_to_observation with a deterministic stub policy; needs
lerobot, else skipped).

With FPGA_CKPT=<checkpoint dir> and FPGA_BATCHES=<dir of frame_*.pt> also the real -12392 policy on the mock
list runtime (the kernels' emulators, int16 arithmetic) with the checkpoint's pre/post processors: one raw
observation through the stock GetActions and through the jit GetActions, chunks bit-equal (~1 min).

    <venv>/python -m pytest fpga/board/test_jit_schedule.py -q
    <venv>/python fpga/board/test_jit_schedule.py            # without pytest
"""

import heapq
import os
import pickle
import sys
import threading
import time
import types
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from fpga.board import jit_schedule as J  # noqa: E402


# ---------------------------------------------------------------- fake clock: the core
def test_core_newest_and_just_in_time():
    c = J.JitCore(k=2, pre_s=0.04, fpga_s=0.7, margin_s=0.0)
    assert c.poll(0.0) == (None, None)  # nothing offered
    c.offer("o0", 0, 0.0)
    j0, _ = c.poll(0.0)
    assert j0.obs == "o0" and j0.t_take == 0.0  # engine idle: taken at once
    c.submitted(j0.jid, 0.04)
    c.started(j0.jid, 0.04)
    # the engine frees at 0.74: the next observation is due at 0.74 - 0.04 = 0.70
    for i, t in enumerate((0.1, 0.2, 0.3)):
        c.offer(f"o{i + 1}", i + 1, t)
    job, wake = c.poll(0.31)
    assert job is None and abs(wake - 0.70) < 1e-12, wake
    assert c.offer("old", 2, 0.4) is False  # never replaced by an older timestep
    c.offer("o4", 4, 0.69)
    j1, _ = c.poll(0.70)
    assert j1.obs == "o4" and j1.ts == 4  # the NEWEST observation, not the oldest
    assert c.dropped_obs == 3
    # K = 2: while two jobs are in flight nothing else is taken
    c.offer("o5", 5, 0.71)
    c.submitted(j1.jid, 0.74)
    assert c.poll(0.75) == (None, None)
    c.ended(j0.jid, 0.74)
    c.started(j1.jid, 0.74)
    assert c.poll(0.76) == (None, None)  # j0 still in post-processing: 2 in flight
    assert c.finished(j0.jid, b"chunk0", 0.78)
    job, wake = c.poll(0.78)  # j1 runs until 1.44: o5 is due at 1.40
    assert job is None and abs(wake - 1.40) < 1e-12, wake
    # learning: F and pre from the events (EMA)
    assert abs(c.fpga_est - 0.70) < 1e-12 and abs(c.pre_est - 0.04) < 1e-12
    # an overrun (the list takes longer than F): the next observation is taken at once, it queues behind
    job, _ = c.poll(1.50)
    assert job.obs == "o5"
    assert abs(c.expected_free(1.50) - (max(1.50, 1.50 + c.pre_est) + c.fpga_est)) < 1e-12
    print("core: newest observation, taken at FPGA-free minus pre, K in flight, overrun handled")


def test_core_outbox_and_reset():
    c = J.JitCore(k=3, pre_s=0.0, fpga_s=0.0, margin_s=0.0)
    jobs = []
    for i in range(3):
        c.offer(i, 10 * i, 0.0)
        jobs.append(c.poll(0.0)[0])
    assert c.take_result() == (None, None)
    assert c.finished(jobs[1].jid, b"c10", 1.0)
    assert not c.finished(jobs[0].jid, b"c0", 1.1)  # older than the waiting chunk: dropped
    p, j = c.take_result()
    assert p == b"c10" and j.ts == 10  # held until asked
    assert c.take_result() == (None, None)
    assert c.finished(jobs[2].jid, b"c20", 1.2)
    c.offer(3, 30, 1.3)
    c.reset()  # a new client: slot and outbox gone, in-flight replies discarded
    assert c.latest is None and c.take_result() == (None, None)
    c.offer(4, 40, 1.4)
    j4 = c.poll(1.4)[0]
    assert not c.finished(j4.jid, None, 1.5)  # a failed job (payload None) never reaches the outbox
    assert c.take_result() == (None, None) and not c.jobs
    print("core: outbox held until GetActions, newest chunk wins, failures and stale replies dropped")


# ---------------------------------------------------------------- fake clock: against server_pipe_sim.py
def des_duty(F, pre=0.036, post=0.0395, link=0.0, margin=0.0, fps=30, chunk=50, sim_s=300.0, warm=60.0):
    """JitCore + a serial stub FPGA + LeRobot's client model (robot_client.py: one tick per 1/fps pops the
    lowest timestep, sends an observation with timestep max(latest, 0) while queue/50 <= 0.5; one receiver
    thread looping GetActions; merge drops timesteps <= latest), as build/brief/fallback200/server_pipe_sim.py
    models it, on a fake clock. Returns the duty (share of ticks with an action after warm)."""
    lu = ld = lr = link / 2
    core = J.JitCore(k=2, pre_s=pre, fpga_s=F, margin_s=margin)
    ev, seq = [], [0]

    def push(t, kind, p=None):
        seq[0] += 1
        heapq.heappush(ev, (t, seq[0], kind, p))

    latest, aq, predicted = -1, {}, set()
    fpga_q, fpga_busy = [], [False]
    moving = stopped = 0
    ga_waiting = [False]
    push(0.0, "tick", 0)
    push(lr, "getactions")
    max_engine = [0]

    def fpga_try(t):
        if not fpga_busy[0] and fpga_q:
            jid = fpga_q.pop(0)
            fpga_busy[0] = True
            core.started(jid, t)
            push(t + F, "fpga_end", jid)

    def deliver(t):
        if ga_waiting[0]:
            p, j = core.take_result()
            if p is not None:
                ga_waiting[0] = False
                push(t + ld, "reply", j)

    while ev:
        t, _, kind, p = heapq.heappop(ev)
        if t > sim_s:
            break
        if kind == "tick":
            if aq:
                ts = min(aq)
                aq.pop(ts)
                latest = ts
                moving += t >= warm
            else:
                stopped += t >= warm
            if len(aq) / chunk <= 0.5:
                push(t + lu, "obs", max(latest, 0))
            push((p + 1) / fps, "tick", p + 1)
        elif kind == "obs":
            if p not in predicted:  # the patch's _obs_sanity_checks (must_go aside)
                core.offer(p, p, t)
        elif kind == "submit":
            core.submitted(p, t)
            fpga_q.append(p)
            fpga_try(t)
        elif kind == "fpga_end":
            fpga_busy[0] = False
            core.ended(p, t)
            push(t + post, "done", p)
            fpga_try(t)
        elif kind == "done":
            core.finished(p, ("chunk", core.jobs[p].ts), t)
            deliver(t)
        elif kind == "getactions":
            ga_waiting[0] = True
            deliver(t)
        elif kind == "reply":
            ts0 = p.ts
            for i in range(chunk):
                if ts0 + i > latest:
                    aq[ts0 + i] = p.jid
            push(t + lr, "getactions")
        # the scheduler thread: poll after every event (and at its wake time)
        job, wake = core.poll(t)
        while job is not None:
            predicted.add(job.ts)
            push(t + pre, "submit", job.jid)
            job, wake = core.poll(t)
        if wake is not None:
            push(wake, "wake")
        max_engine[0] = max(max_engine[0], int(fpga_busy[0]))
    return round(moving / (moving + stopped), 4)


# build/brief/fallback200/server_pipe_sim.json, link 0 (F = 0.7063 x 250 / MHz, pre 0.036, post 0.0395)
PIPE_SIM_LINK0 = {250.0: 1.0, 226.667: 0.9999, 222.222: 0.9864, 213.333: 0.96, 200.0: 0.9213, 166.667: 0.7704}


def test_core_against_pipe_sim():
    rows = []
    for mhz, want in PIPE_SIM_LINK0.items():
        got = des_duty(0.7063 * 250.0 / mhz)
        rows.append((mhz, got, want))
        assert abs(got - want) <= 0.006, (mhz, got, want)
    cells = ", ".join(f"{m:g} MHz {g:.4f}/{w:.4f}" for m, g, w in rows)
    print(f"core vs server_pipe_sim.py duty (link 0), got/expected: {cells}")


# ---------------------------------------------------------------- threads: cmdlist's engine thread, stub FPGA
def _bare_runtime(run):
    from fpga.board.test_cmdlist import _bare_runtime as bare

    return bare(run)


def _job_through_runtime(rt, pre, post, ts):
    """A worker's job as LeRobot + predict_action_chunk run it: pre-processing, an arena, the list submitted
    through ListRuntime._submit (the "submit" event), the engine thread, the arena back, post-processing."""
    time.sleep(pre)
    a = rt._take_arena()
    try:
        from fpga.board import cmdlist as CL

        job = CL.Job(a)
        rt._submit(job)
        job.done.wait()
        if job.error:
            raise job.error
    finally:
        rt.free.put(a)
    time.sleep(post)
    return pickle.dumps(("chunk", ts))


def test_scheduler_on_list_engine():
    F, PRE, POST = 0.12, 0.03, 0.03
    busy, spans = [0], []
    lock = threading.Lock()

    def run_list(job):  # the stub FPGA: one list = F seconds; counts lists on float_top at once
        with lock:
            busy[0] += 1
            n = busy[0]
        t0 = time.perf_counter()
        time.sleep(F)
        with lock:
            busy[0] -= 1
            spans.append((t0, time.perf_counter(), n))

    rt = _bare_runtime(run_list)
    offers = []
    sched = J.JitScheduler(
        lambda obs: _job_through_runtime(rt, PRE, POST, obs.get_timestep()),
        k=2,
        pre_s=PRE,
        fpga_s=F,
        margin_s=0.004,
    )
    rt.on_event = sched.runtime_event

    class Obs:
        def __init__(self, ts):
            self.ts = ts

        def get_timestep(self):
            return self.ts

    stop = threading.Event()

    def client():  # an observation every 1/30 s
        ts = 0
        while not stop.is_set():
            offers.append((time.perf_counter(), ts))
            sched.offer(Obs(ts))
            ts += 1
            time.sleep(1 / 30)

    th = threading.Thread(target=client, daemon=True)
    th.start()
    got = []
    t_end = time.perf_counter() + 2.5
    while time.perf_counter() < t_end:
        p = sched.result(1.0)
        if p is not None:
            got.append(pickle.loads(p)[1])
    stop.set()
    th.join(2)
    time.sleep(F + PRE + POST + 0.1)
    sched.stop()
    rt.close()
    hist = sorted(sched.core.history, key=lambda j: j.jid)
    assert len(hist) >= 12, len(hist)
    assert max(n for *_, n in spans) == 1 and sched.max_engine_jobs == 1  # one list on the engine at a time
    assert all(j.t_submit and j.t_start and j.t_end for j in hist)  # every event mapped to its job
    gaps = [b.t_start - a.t_end for a, b in zip(hist, hist[1:], strict=False)]
    assert max(gaps[1:]) < 0.02, gaps  # lists back to back (pre-processing overlapped), Windows timer slack
    # each job took the newest observation offered before it was taken
    for j in hist[1:]:
        newest = max(ts for t, ts in offers if t <= j.t_take)
        assert newest - j.ts <= 1, (j.ts, newest)  # an offer may land between the take and the log
    assert got == sorted(got) and all(g in {j.ts for j in hist} for g in got)  # labels: the observation's
    eff = sum(b - a for a, b, _ in spans[1:]) / (spans[-1][1] - spans[1][0])
    print(
        f"scheduler on cmdlist's engine thread: {len(hist)} chunks, one list at a time, engine gaps"
        f" max {1e3 * max(gaps[1:]):.1f} ms, engine busy {eff:.3f}, F est {sched.core.fpga_est:.4f} s,"
        f" pre est {sched.core.pre_est:.4f} s"
    )


# ---------------------------------------------------------------- the PolicyServer patch
class _Empty:
    pass


class _Actions:
    def __init__(self, data):
        self.data = data


def _fake_ps():
    from queue import Queue

    class PolicyServer:
        def __init__(self, config):
            self.config = config
            self.observation_queue = Queue(maxsize=1)
            self._predicted_timesteps_lock = threading.Lock()
            self._predicted_timesteps = {7}
            self.lerobot_features = {"observation.state": {}}
            self.last_processed_obs = None
            self.calls = []

        def _reset_server(self):
            self.observation_queue = Queue(maxsize=1)
            with self._predicted_timesteps_lock:
                self._predicted_timesteps = set()

        def _obs_sanity_checks(self, obs, previous_obs):
            return False  # stands for "too similar"

        def _enqueue_observation(self, obs):
            raise AssertionError("stock enqueue called")

        def GetActions(self, request, context):  # noqa: N802
            raise AssertionError("stock GetActions called")

        def _predict_action_chunk(self, obs):
            self.calls.append(obs.get_timestep())
            self.last_processed_obs = obs
            return [("action", obs.get_timestep() + i) for i in range(3)]

    return types.SimpleNamespace(
        PolicyServer=PolicyServer, services_pb2=types.SimpleNamespace(Empty=_Empty, Actions=_Actions)
    )


class _TObs:
    def __init__(self, ts, must_go=False):
        self.ts, self.must_go = ts, must_go

    def get_timestep(self):
        return self.ts


def test_policy_server_patch():
    ps = _fake_ps()
    stock_init = ps.PolicyServer.__init__
    J.patch_policy_server_jit(ps, 2, pre_s=0.0, fpga_s=0.0, margin_s=0.0)
    assert ps.PolicyServer.__init__ is not stock_init and ps.PolicyServer._fpga_schedule == "jit"
    srv = ps.PolicyServer(types.SimpleNamespace(obs_queue_timeout=0.2))
    assert isinstance(srv.GetActions(None, None), _Empty)  # nothing offered: Empty at the timeout
    assert srv._enqueue_observation(_TObs(3)) is True  # no previous observation: in
    r = srv.GetActions(None, None)
    assert isinstance(r, _Actions) and pickle.loads(r.data) == [("action", 3 + i) for i in range(3)]
    assert 3 in srv._predicted_timesteps and srv.calls == [3]
    assert srv._enqueue_observation(_TObs(3)) is False  # already predicted: dropped
    assert srv._enqueue_observation(_TObs(7)) is False  # (the stock set's {7})
    assert srv._enqueue_observation(_TObs(7, must_go=True)) is True  # must_go: in, as in LeRobot
    assert pickle.loads(srv.GetActions(None, None).data)[0] == ("action", 7)
    assert srv._enqueue_observation(_TObs(8)) is True  # similar or not: in (the similarity filter is off)
    assert pickle.loads(srv.GetActions(None, None).data)[0] == ("action", 8)
    srv.lerobot_features = None
    try:
        srv._enqueue_observation(_TObs(9))
    except RuntimeError as e:
        assert "No policy loaded" in str(e)
    else:
        raise AssertionError("lerobot_features None was accepted")
    srv.lerobot_features = {"observation.state": {}}
    srv._jit.core.offer(_TObs(10), 10, 0.0)
    srv._reset_server()
    assert srv._jit.core.latest is None and srv._jit.core.gen == 1 and not srv._predicted_timesteps
    srv._jit.stop()
    print("server patch: newest slot, LeRobot's filter order minus similarity, GetActions from outbox, reset")


# ---------------------------------------------------------------- numbers: stock GetActions vs jit GetActions
def _lerobot_server_pair(policy, pre, post, lerobot_features):
    """LeRobot's real PolicyServer (stock) and a subclass patched for jit, both with the same policy and
    processors."""
    from lerobot.async_inference import policy_server as ps
    from lerobot.async_inference.configs import PolicyServerConfig

    jit_ns = types.SimpleNamespace(
        PolicyServer=type("JitPolicyServer", (ps.PolicyServer,), {}), services_pb2=ps.services_pb2
    )
    J.patch_policy_server_jit(jit_ns, 2)
    cfg = PolicyServerConfig(host="127.0.0.1", port=8080, fps=30)
    servers = []
    for cls in (ps.PolicyServer, jit_ns.PolicyServer):
        s = cls(cfg)
        s.policy, s.device, s.policy_type, s.actions_per_chunk = policy, "cpu", "smolvla", 50
        s.preprocessor, s.postprocessor, s.lerobot_features = pre, post, lerobot_features
        servers.append(s)
    return servers


def _both_paths(servers, raw, ts, stamp=None):
    from lerobot.async_inference.helpers import TimedObservation

    ctx = types.SimpleNamespace(peer=lambda: "test")
    stamp = time.time() if stamp is None else stamp
    out = []
    for s in servers:
        obs = TimedObservation(timestamp=stamp, timestep=ts, observation=dict(raw), must_go=True)
        assert s._enqueue_observation(obs)
        r = s.GetActions(None, ctx)
        out.append(r.data)
    return out


def _same_chunk(a: bytes, b: bytes) -> bool:
    import torch

    x, y = pickle.loads(a), pickle.loads(b)
    return len(x) == len(y) and all(
        p.get_timestep() == q.get_timestep()
        and p.get_timestamp() == q.get_timestamp()
        and torch.equal(p.get_action(), q.get_action())
        for p, q in zip(x, y, strict=True)
    )


def test_stock_and_jit_same_chunk():
    try:
        import torch
        from lerobot.async_inference import policy_server  # noqa: F401
        from lerobot.configs import FeatureType, PolicyFeature
        from lerobot.utils.feature_utils import hw_to_dataset_features
    except ImportError as e:
        print(f"SKIP test_stock_and_jit_same_chunk (lerobot not importable: {e})")
        return
    joints = ["shoulder_pan", "shoulder_lift", "elbow_flex", "wrist_flex", "wrist_roll", "gripper"]
    hw = {f"{j}.pos": float for j in joints} | {"camera1": (24, 32, 3), "camera2": (32, 24, 3)}
    feats = hw_to_dataset_features(hw, "observation", use_video=False)
    W = torch.randn(6 + 2 * 3 * 16 * 16, 50 * 6, generator=torch.Generator().manual_seed(0))

    class StubPolicy:  # a deterministic function of the whole prepared observation
        config = types.SimpleNamespace(
            image_features={
                f"observation.images.camera{i}": PolicyFeature(type=FeatureType.VISUAL, shape=(3, 16, 16))
                for i in (1, 2)
            }
        )

        def predict_action_chunk(self, batch, **kw):
            x = torch.cat(
                [batch["observation.state"].reshape(1, -1)]
                + [batch[f"observation.images.camera{i}"].reshape(1, -1) for i in (1, 2)],
                dim=1,
            )
            return torch.tanh(x @ W).reshape(1, 50, 6)

    def pre(o):
        return {k: (v.float() if hasattr(v, "float") else v) for k, v in o.items()}

    def post(a):
        return a * 2.5 + 0.25  # stands for the unnormalizer (per action, as LeRobot calls it)

    servers = _lerobot_server_pair(StubPolicy(), pre, post, feats)
    g = torch.Generator().manual_seed(1)
    for ts in (0, 17, 400):
        raw = {f"{j}.pos": float(torch.randn(1, generator=g)) * 30 for j in joints}
        raw["camera1"] = torch.randint(0, 256, (24, 32, 3), generator=g, dtype=torch.uint8).numpy()
        raw["camera2"] = torch.randint(0, 256, (32, 24, 3), generator=g, dtype=torch.uint8).numpy()
        raw["task"] = "pick"
        a, b = _both_paths(servers, raw, ts)
        assert _same_chunk(a, b), ts
        assert [t.get_timestep() for t in pickle.loads(b)] == list(range(ts, ts + 50))
    servers[1]._jit.stop()
    # (the reply pickles themselves differ: torch pickles a storage under its memory address as the key)
    print(
        "stock vs jit GetActions, LeRobot's PolicyServer + stub policy: chunks (torch.equal), timesteps and"
        " timestamps equal on 3 observations"
    )


def test_real_policy_stock_and_jit_same_chunk():
    ck, bd = os.environ.get("FPGA_CKPT"), os.environ.get("FPGA_BATCHES")
    if not ck or not bd:
        print("SKIP test_real_policy_stock_and_jit_same_chunk (FPGA_CKPT / FPGA_BATCHES not set)")
        return
    import torch
    from lerobot.policies.factory import make_pre_post_processors
    from lerobot.policies.smolvla.modeling_smolvla import SmolVLAPolicy
    from lerobot.utils.feature_utils import hw_to_dataset_features

    from fpga.board import cmdlist as CL

    d = torch.load(sorted(Path(bd).glob("frame_*.pt"))[0], weights_only=False)
    policy = SmolVLAPolicy.from_pretrained(ck).to("cpu").eval()
    pre, post = make_pre_post_processors(
        policy.config,
        pretrained_path=ck,
        preprocessor_overrides={
            "device_processor": {"device": "cpu"},
            "rename_observations_processor": {"rename_map": {}},
        },
    )
    rt = CL.ListRuntime(policy, backend="mock", verbose=False)  # int16, the kernels' emulators
    CL.install(policy, rt)
    joints = ["shoulder_pan", "shoulder_lift", "elbow_flex", "wrist_flex", "wrist_roll", "gripper"]
    hw = {f"{j}.pos": float for j in joints}
    b = d["batch"]
    for cam in ("camera1", "camera2"):
        c, h, w = b[f"observation.images.{cam}"].shape[1:]
        hw[cam] = (h, w, c)
    feats = hw_to_dataset_features(hw, "observation", use_video=False)
    raw = {f"{j}.pos": float(v) for j, v in zip(joints, b["observation.state"][0].tolist(), strict=True)}
    for cam in ("camera1", "camera2"):
        raw[cam] = (b[f"observation.images.{cam}"][0].permute(1, 2, 0) * 255).round().to(torch.uint8).numpy()
    raw["task"] = b["task"][0]
    servers = _lerobot_server_pair(policy, pre, post, feats)
    J.attach_runtime(servers[1], rt)
    # SmolVLA draws its noise inside predict_action_chunk: the same seed before each path
    for s in servers:
        s.config.obs_queue_timeout = 600.0
    stamp = time.time()
    torch.manual_seed(1234)
    a = _both_paths(servers[:1], raw, 5, stamp)[0]
    torch.manual_seed(1234)
    t0 = time.perf_counter()
    b2 = _both_paths(servers[1:], raw, 5, stamp)[0]
    wall = time.perf_counter() - t0
    hist = servers[1]._jit.core.history
    servers[1]._jit.stop()
    rt.close()
    assert _same_chunk(a, b2)
    assert hist and hist[-1].t_start is not None and hist[-1].t_end is not None  # the real runtime's events
    print(
        f"-12392 on the mock list runtime (int16 emulators) + the checkpoint's processors: stock and jit"
        f" GetActions chunks bit-equal (torch.equal, timesteps, timestamps); jit chunk {wall:.1f} s, engine"
        " events mapped"
    )


if __name__ == "__main__":
    for name, fn in list(globals().items()):
        if name.startswith("test_"):
            fn()
            print(f"PASS {name}", flush=True)
    print("ALL PASS")
