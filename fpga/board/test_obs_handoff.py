"""fpga/board/obs_handoff.py against LeRobot 0.6.2 (laptop or board, no FPGA, real sockets on 127.0.0.1, the
shared segments in a private temporary directory):

  1. scatter pickle: ScatterDumper.dumps(obj) joined == pickle.dumps(obj) for robot_client-style observations
     (two / three cameras, cameras of one size, must_go, timesteps of every BININT width) and for the arrays that
     must NOT be streamed from their memory or need care (small, non-contiguous, Fortran-ordered, read-only, a
     view, an alias under two keys, float32, big-endian); the streamed chunks are the arrays' own memory;
  2. send_all: sendmsg with partial sends (a stand-in socket) and the sendall path on a real socket pair;
  3. LeRobot's REAL RobotClient.send_observation -> LeRobot's REAL PolicyServer (a real grpc.server, the
     observation socket, the shm control port), server SendObservations = LeRobot's and --lazy-obs's, client
     path = socket (today), scatter, shm: the bytes the server keeps / unpickles equal the client's
     pickle.dumps(obs) for every observation, the objects it enqueues are equal field by field AND array by
     array (dtype, shape, strides, flags, base type) to the ones today's path gives, and LeRobot's / --fast-pre's
     raw_observation_to_observation of them gives the same tensors (what the policy pre-processing receives);
     a 4.6 MB observation too (three cameras; the shm slots are sized from the first observation);
  4. fallbacks: no shm listener, a wrong port (the --obs-socket port), another wire version, a segment the server
     cannot open, no free slot (the server keeps every observation), a bigger observation later, the server's
     SendObservations raising, the observation socket down (gRPC), a scatter stream that fails its self-check:
     the same bytes arrive in every case, in order;
  5. the jit scheduler with --lazy-obs taking observations while the client keeps sending through shm (slots
     reused): every chunk equals the stock server's chunk for the observation it was made from;
  6. no leaks: no segment file left, every slot released, the server's mapping closed, no thread left.

    C:/kp/lerobot-venv/Scripts/python.exe fpga/board/test_obs_handoff.py
"""

import gc
import os
import pickle  # nosec - our own bytes
import socket
import sys
import tempfile
import threading
import time
import types
import weakref
from concurrent import futures
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

from fpga.board import fast_host as FH  # noqa: E402
from fpga.board import lazy_obs as LO  # noqa: E402
from fpga.board import obs_handoff as OH  # noqa: E402

JOINTS = ["shoulder_pan", "shoulder_lift", "elbow_flex", "wrist_flex", "wrist_roll", "gripper"]
TASK = "Pick up the medicine bottle and place it on the plate"
RNG = np.random.default_rng(0)


def timed(ts=5, must_go=False, shapes=((480, 640, 3), (640, 480, 3)), extra=None, stamp=None):
    from lerobot.async_inference.helpers import TimedObservation

    raw = {f"{j}.pos": float(RNG.normal() * 30) for j in JOINTS}
    for i, s in enumerate(shapes):
        raw[f"camera{i + 1}"] = RNG.integers(0, 256, s, dtype=np.uint8)
    raw["task"] = TASK
    if extra:
        raw |= extra
    return TimedObservation(timestamp=time.time() if stamp is None else stamp, observation=raw, timestep=ts,
                            must_go=must_go)  # fmt: skip


# ---------------------------------------------------------------- 1. the scatter pickle
def test_scatter_exact():
    d = OH.ScatterDumper()
    big = lambda *s: RNG.integers(0, 256, s, dtype=np.uint8)  # noqa: E731
    alias = big(480, 640, 3)
    ro = big(480, 640, 3)
    ro.flags.writeable = False
    cases = {  # name -> (observation, arrays streamed from their own memory)
        "normal": (timed(5, False), 2),
        "must_go": (timed(300, True), 2),
        "timestep 0": (timed(0, True), 2),
        "timestep 70000": (timed(70000, False), 2),
        "timestep 2**31-1": (timed(2**31 - 1, False), 2),
        "cameras of one size": (timed(1, False, ((480, 640, 3), (480, 640, 3))), 2),
        "three cameras": (timed(1, False, ((480, 640, 3), (640, 480, 3), (720, 1280, 3))), 3),
        "small frames": (timed(1, False, ((24, 32, 3), (32, 24, 3))), 0),
        "just below 64 KiB": (timed(1, False, ((100, 218, 3),)), 0),
        "exactly 64 KiB": (timed(1, False, ((128, 512),)), 1),
        "non-contiguous": (timed(1, extra={"x": big(480, 640, 3)[:, ::2]}), 2),
        "fortran order": (timed(1, extra={"x": np.asfortranarray(big(300, 400, 3))}), 2),
        "float32": (timed(1, extra={"x": RNG.random((480, 640)).astype(np.float32)}), 3),
        "big-endian": (timed(1, extra={"x": RNG.integers(0, 1000, (300, 400)).astype(">i4")}), 3),
        "alias under two keys": (timed(1, extra={"a1": alias, "a2": alias}), 3),
        "read-only": (timed(1, extra={"x": ro}), 3),
        "a view": (timed(1, extra={"x": big(1000, 640, 3)[100:580]}), 3),
        "object array": (timed(1, extra={"x": np.array([{"a": 1}] * 9000, dtype=object)}), 2),
        "plain dict": ({"a": big(480, 640, 3), "b": [1, 2.5, "x"], "c": big(480, 640, 3)}, 2),
    }
    for name, (o, want) in cases.items():
        ref = pickle.dumps(o)
        chunks, total = d.dumps(o)
        arrays = [c for c in chunks if type(c) is not bytes]
        assert b"".join(chunks) == ref and total == len(ref), name
        assert len(arrays) == want, (name, len(arrays), want)
        src = o.get_observation() if hasattr(o, "get_observation") else o
        own = [v for v in src.values() if isinstance(v, np.ndarray)]
        assert all(any(np.shares_memory(c, a) for a in own) for c in arrays), name  # the arrays' memory itself
        assert OH.chunk_layout(chunks) == tuple(c.nbytes for c in arrays)
    # repeated dumps reuse the placeholders and stay exact; a changed frame changes the stream
    o = timed(9, True)
    for _ in range(3):
        o.observation["camera1"][0, 0, 0] ^= 0xFF
        assert b"".join(d.dumps(o)[0]) == pickle.dumps(o)
    assert sum(len(v) for v in d.placeholders.values()) <= 8, d.placeholders.keys()
    print(f"scatter pickle: {len(cases)} cases byte-identical to pickle.dumps; {d.arrays} arrays streamed from their"
          " own memory")  # fmt: skip


# ---------------------------------------------------------------- 2. send_all
def test_send_all():
    class Partial:  # a socket with a timeout: sendmsg sends what fits
        def __init__(self, cap):
            self.cap, self.got, self.calls = cap, bytearray(), 0

        def sendmsg(self, bufs):
            self.calls += 1
            n = 0
            for b in bufs:
                take = min(len(b), self.cap - n)
                self.got += bytes(b[:take])
                n += take
                if n >= self.cap:
                    break
            return n

    o = timed(3)
    chunks, total = OH.ScatterDumper().dumps(o)
    bufs = [b"12345678", *chunks, b""]
    want = b"12345678" + pickle.dumps(o)
    for cap in (1 << 30, 100_000, 921_600, 7, 4097):
        if cap == 7:  # byte-sized passes: a short stream is enough
            p = Partial(cap)
            OH.send_all(p, [b"abc", b"", np.arange(40, dtype=np.uint8), b"defgh"])
            assert bytes(p.got) == b"abc" + bytes(range(40)) + b"defgh"
            continue
        p = Partial(cap)
        OH.send_all(p, bufs)
        assert bytes(p.got) == want, cap
    a, b = socket.socketpair()
    try:
        got = bytearray()

        def reader():
            while len(got) < len(want):
                d = b.recv(1 << 20)
                if not d:
                    return
                got.extend(d)

        th = threading.Thread(target=reader)
        th.start()
        OH.send_all(a, bufs)  # sendmsg on Linux, sendall per buffer on Windows
        th.join(20)
        assert bytes(got) == want
    finally:
        a.close()
        b.close()

    class NoSendmsg:
        def __init__(self):
            self.got, self.calls = bytearray(), 0

        def sendall(self, x):
            self.calls += 1
            self.got += bytes(x)

    s = NoSendmsg()
    OH.send_all(s, bufs)
    assert bytes(s.got) == want and s.calls == 5, s.calls  # header + prefix joined, frame, middle, frame, tail
    print(f"send_all: partial sendmsg passes, a real socket pair ({'sendmsg' if hasattr(a, 'sendmsg') else 'sendall'})"
          f" and the sendall path deliver the {len(want)} bytes in order")  # fmt: skip


# ---------------------------------------------------------------- 3-6. real client, real server
def free_port() -> int:
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        return s.getsockname()[1]


class Server:
    """LeRobot's PolicyServer + a real grpc.server like LeRobot's serve() + the observation socket + the shm
    control port; records what SendObservations keeps / unpickles and what it enqueues."""

    def __init__(self, lazy: bool, shm: bool = True, shm_dir: str | None = None, keep: bool = False,
                 zero_copy: bool | None = None):  # fmt: skip
        import grpc
        from lerobot.async_inference import policy_server as ps
        from lerobot.async_inference.configs import PolicyServerConfig
        from lerobot.transport import services_pb2_grpc

        self.ps = ps
        P = ps.PolicyServer
        self.saved = (P.SendObservations, P.__init__, P._enqueue_observation, ps.pickle)
        self.port, self.obs_port, self.shm_port = free_port(), free_port(), free_port() if shm else None
        if lazy:
            LO.patch_send_observations(ps)
        FH.patch_obs_socket_server(ps, "127.0.0.1", self.obs_port)
        if shm:
            OH.patch_obs_shm_server(ps, "127.0.0.1", self.shm_port, zero_copy=lazy if zero_copy is None else zero_copy,
                                    shm_dir=shm_dir)  # fmt: skip
        rec = self.rec = {"loads": [], "enq": [], "data_types": [], "kept": []}
        real_pickle = ps.pickle

        class RecPickle:  # LeRobot's SendObservations: pickle.loads(received_bytes) -> record the bytes
            dumps = staticmethod(real_pickle.dumps)

            @staticmethod
            def loads(b, *a, **kw):
                rec["loads"].append(bytes(b))
                return real_pickle.loads(b, *a, **kw)

        ps.pickle = RecPickle

        def enq(srv, obs):
            if isinstance(obs, LO.LazyObservation):
                rec["data_types"].append(type(obs.data).__name__)
                rec["loads"].append(bytes(obs.data))
                if keep:  # as the jit's newest slot does: the lazy observation (and its slot) stays referenced
                    rec["kept"].append(obs)
                    return True
                obs = obs.load()
            rec["enq"].append(obs)
            return True

        P._enqueue_observation = enq
        self.obj = P(PolicyServerConfig(host="127.0.0.1", port=self.port))
        self.g = grpc.server(futures.ThreadPoolExecutor(max_workers=4))
        services_pb2_grpc.add_AsyncInferenceServicer_to_server(self.obj, self.g)
        self.g.add_insecure_port(f"127.0.0.1:{self.port}")
        self.g.start()

    def stop(self):
        P = self.ps.PolicyServer
        self.g.stop(0)
        for name in ("_fpga_obs_socket", "_fpga_obs_shm"):
            st = getattr(self.obj, name, None)
            if st:
                st["listener"].close()
        (P.SendObservations, P.__init__, P._enqueue_observation, self.ps.pickle) = self.saved


class MockRobot:
    name = "mock_so101"

    def __init__(self, cams):
        self.cams = cams

    @property
    def observation_features(self):
        return {f"{j}.pos": float for j in JOINTS} | dict(self.cams)

    @property
    def action_features(self):
        return {f"{j}.pos": float for j in JOINTS}

    def connect(self):
        pass

    def disconnect(self):
        pass


class Client:
    """LeRobot's RobotClient with fast_host.patch_obs_socket and (mode != socket) obs_handoff on top, as
    onboard_client.py installs them; close() restores LeRobot's class."""

    def __init__(self, port, obs_port, mode="socket", shm_port=None, shm_dir=None, slots=8, fallback=True,
                 cams=None, retry_s=0.2):  # fmt: skip
        from lerobot.async_inference import robot_client as rc
        from lerobot.async_inference.configs import RobotClientConfig
        from lerobot.robots.so_follower.config_so_follower import SOFollowerRobotConfig

        self.rc = rc
        RC = rc.RobotClient
        self.saved = (RC.send_observation, RC.stop, rc.make_robot_from_config)
        self.saved_opts = {k: getattr(rc, k, None) for k in ("_fpga_obs_socket", "_fpga_obs_handoff")}
        FH.patch_obs_socket(rc, f"127.0.0.1:{obs_port}", fallback=fallback, timeout=10.0, retry_s=retry_s)
        if mode != "socket":
            OH.patch_obs_handoff(rc, mode, shm_address=f"127.0.0.1:{shm_port}", slots=slots, shm_dir=shm_dir,
                                 timeout=10.0, retry_s=retry_s)  # fmt: skip
        robot = MockRobot(cams or {"camera1": (480, 640, 3), "camera2": (640, 480, 3)})
        rc.make_robot_from_config = lambda cfg: robot
        self.cl = RC(RobotClientConfig(
            policy_type="smolvla", pretrained_name_or_path="stub", robot=SOFollowerRobotConfig(port="mock", id="mock"),
            actions_per_chunk=50, task=TASK, server_address=f"127.0.0.1:{port}", policy_device="cpu",
            chunk_size_threshold=0.5, fps=30, aggregate_fn_name="weighted_average"))  # fmt: skip

    def send(self, obs):
        return self.cl.send_observation(obs)

    @property
    def handoff(self):
        return self.cl._fpga_obs_handoff

    def close(self):
        rc, RC = self.rc, self.rc.RobotClient
        st = getattr(self.cl, "_fpga_obs_handoff", None)
        if st is not None and st.shm is not None:
            st.shm.close()
        ch = getattr(self.cl, "_fpga_obs_socket_client", None)
        if ch is not None:
            ch.close()
        self.cl.channel.close()
        (RC.send_observation, RC.stop, rc.make_robot_from_config) = self.saved
        for k, v in self.saved_opts.items():
            if v is None:
                if hasattr(rc, k):
                    delattr(rc, k)
            else:
                setattr(rc, k, v)


def same_obs(a, b) -> bool:
    """Two UNPICKLED observations, field by field, array by array: values, types, dtype, shape, strides, flags
    and the base's type (b is usually pickle.loads of the client's own pickle.dumps: what LeRobot's server builds)."""
    if (a.timestamp, a.timestep, a.must_go) != (b.timestamp, b.timestep, b.must_go):
        return False
    if type(a.timestamp) is not type(b.timestamp) or type(a.timestep) is not type(b.timestep):
        return False
    oa, ob = a.get_observation(), b.get_observation()
    if list(oa) != list(ob):
        return False
    for k in oa:
        x, y = oa[k], ob[k]
        if type(x) is not type(y):
            return False
        if isinstance(x, np.ndarray):
            if (x.dtype, x.shape, x.strides) != (y.dtype, y.shape, y.strides) or x.tobytes() != y.tobytes():
                return False
            fx, fy = x.flags, y.flags
            if any(getattr(fx, f) != getattr(fy, f) for f in ("c_contiguous", "f_contiguous", "owndata", "writeable",
                                                              "aligned")):  # fmt: skip
                return False
            if type(x.base) is not type(y.base):
                return False
        elif x != y:
            return False
    return True


def features():
    from lerobot.configs import FeatureType, PolicyFeature
    from lerobot.utils.feature_utils import hw_to_dataset_features

    hw = {f"{j}.pos": float for j in JOINTS} | {"camera1": (480, 640, 3), "camera2": (640, 480, 3)}
    pif = {"observation.images.camera1": PolicyFeature(type=FeatureType.VISUAL, shape=(3, 480, 640)),
           "observation.images.camera2": PolicyFeature(type=FeatureType.VISUAL, shape=(3, 640, 480))}  # fmt: skip
    return hw_to_dataset_features(hw, "observation", use_video=False), pif


def same_pre(a, b) -> bool:
    """LeRobot's raw_observation_to_observation and --fast-host/--fast-pre's of two TimedObservations: the same
    keys in the same order, tensors with the same dtype, shape and bytes."""
    import torch
    from lerobot.async_inference import helpers as H

    feats, pif = features()
    saved = H.resize_robot_observation_image
    try:
        fns = [H.raw_observation_to_observation]
        H.resize_robot_observation_image = FH._resize_fast(saved)
        fns.append(LO._raw_to_obs_fast(H.raw_observation_to_observation))
        for fn in fns:
            pa, pb = fn(a.get_observation(), feats, pif), fn(b.get_observation(), feats, pif)
            if list(pa) != list(pb):
                return False
            for k in pa:
                x, y = pa[k], pb[k]
                if isinstance(x, torch.Tensor):
                    if (x.dtype, x.shape) != (y.dtype, y.shape) or x.numpy().tobytes() != y.numpy().tobytes():
                        return False
                elif x != y:
                    return False
    finally:
        H.resize_robot_observation_image = saved
    return True


def run_path(lazy, mode, big, tmp, n=6):
    cams = {"camera1": (480, 640, 3), "camera2": (640, 480, 3)} | ({"camera3": (720, 1280, 3)} if big else {})
    shapes = tuple(cams.values())
    srv = Server(lazy, shm_dir=tmp)
    try:
        c = Client(srv.port, srv.obs_port, mode, srv.shm_port, tmp, fallback=False, cams=cams)
        try:
            obs = [timed(100 + i, i % 3 == 0, shapes, stamp=1.7634e9 + i / 30) for i in range(n)]
            sent = [pickle.dumps(o) for o in obs]
            oks = [c.send(o) for o in obs]
            st = getattr(c.cl, "_fpga_obs_handoff", None)
            counts = dict(st.n) if st else {}
            verified = st.n["verified"] if st else 0
            slots_used = st.shm.n["sent"] if st and st.shm else 0
        finally:
            c.close()
        rec = srv.rec
        assert all(oks), (lazy, mode, big, oks)
        assert rec["loads"] == sent, (lazy, mode, big, "bytes")
        refs = [pickle.loads(b) for b in sent]  # what LeRobot's own receive + unpickle builds from the client's bytes
        assert len(rec["enq"]) == n and all(same_obs(a, b) for a, b in zip(rec["enq"], refs, strict=True)), (lazy, mode, big)
        if mode == "shm":
            assert counts["shm"] == n and counts["previous"] == 0 and slots_used == n, counts
            assert srv.obj._fpga_obs_shm["received"] == n and srv.obj._fpga_obs_shm["zero_copy"] == (lazy and OH.ZERO_COPY_OK)
            if lazy and OH.ZERO_COPY_OK:
                assert set(rec["data_types"]) == {"SlotData"}, rec["data_types"]
        elif mode == "scatter":
            assert counts["scatter"] == n and counts["previous"] == 0 and verified == 3, counts
            assert srv.obj._fpga_obs_socket["received"] == n
        return rec["enq"]
    finally:
        srv.stop()


def test_real_client_server(tmp):
    rows = []
    for lazy in (False, True):
        for big in (False, True):
            ref = run_path(lazy, "socket", big, tmp)  # today's path: the reference objects
            for mode in ("scatter", "shm"):
                got = run_path(lazy, mode, big, tmp)
                assert len(got) == len(ref)
                for a, b in zip(got, ref, strict=True):
                    # other random frames per run: compare the structure (types, dtypes, flags, bases) of the
                    # unpickled objects, values were compared with the client's own observations in run_path
                    oa, ob = a.get_observation(), b.get_observation()
                    assert list(oa) == list(ob)
                    for k in oa:
                        x, y = oa[k], ob[k]
                        assert type(x) is type(y)
                        if isinstance(x, np.ndarray):
                            assert (x.dtype, x.shape, x.strides, type(x.base)) == (y.dtype, y.shape, y.strides, type(y.base))
                            assert (x.flags.writeable, x.flags.owndata, x.flags.c_contiguous) == (
                                y.flags.writeable, y.flags.owndata, y.flags.c_contiguous)  # fmt: skip
                if not big:
                    feats, pif = features()
                    assert all(LO.frame_ok(o.get_observation()[k], pif[f"observation.images.{k}"].shape)
                               for o in got for k in ("camera1", "camera2"))  # --fast-pre's P1 takes them  # fmt: skip
                rows.append(f"{'lazy' if lazy else 'lerobot'}/{'big' if big else 'normal'}/{mode}")
    print(f"real RobotClient -> real PolicyServer: bytes == pickle.dumps(obs) and equal objects on {', '.join(rows)}")


def test_pre_equal(tmp):
    """The same observations through today's socket and through shm (zero-copy lazy): the unpickled objects are
    equal array by array and the pre-processing gives the same tensors."""
    obs = [timed(100 + i, i == 0, stamp=1.7634e9 + i / 30) for i in range(3)]
    got = {}
    for mode in ("socket", "scatter", "shm"):
        srv = Server(True, shm_dir=tmp)
        try:
            c = Client(srv.port, srv.obs_port, mode, srv.shm_port, tmp, fallback=False)
            try:
                assert all(c.send(o) for o in obs)
            finally:
                c.close()
            got[mode] = srv.rec["enq"]
        finally:
            srv.stop()
    for mode in ("scatter", "shm"):
        for a, b, o in zip(got[mode], got["socket"], obs, strict=True):
            assert same_obs(a, b) and same_obs(a, pickle.loads(pickle.dumps(o))), mode
            assert same_pre(a, b), mode
    print("pre-processing: raw_observation_to_observation (LeRobot's and --fast-pre's) gives the same tensors for the"
          " socket, scatter and shm paths; unpickled objects equal array by array (flags, strides, base)")  # fmt: skip


def test_fallbacks(tmp):
    out = []
    obs = [timed(10 + i, i == 0, stamp=1.7634e9 + i / 30) for i in range(4)]
    sent = [pickle.dumps(o) for o in obs]

    def run(srv, client_kw, check=None, send=obs, want=sent):
        try:
            c = Client(srv.port, srv.obs_port, **client_kw)
            try:
                oks = [c.send(o) for o in send]
                st = c.handoff
                info = (dict(st.n), dict(st.shm.n) if st.shm else None, st.shm.why if st.shm else "", st.enabled)
                if check:
                    check(c, srv)
            finally:
                c.close()
            assert all(oks), oks
            assert srv.rec["loads"] == want, "bytes"
            return info
        finally:
            srv.stop()

    # a. the server has no shm listener (today's server): refused -> scatter over the observation socket
    n, sn, why, _ = run(Server(True, shm=False), dict(mode="shm", shm_port=free_port(), shm_dir=tmp))
    assert n["shm"] == 0 and n["scatter"] == 4 and sn["failures"] == 1 and sn["down"] == 3, (n, sn)
    assert not os.listdir(tmp), os.listdir(tmp)  # no segment was created for a refused connection
    out.append("no shm listener -> scatter")
    # b. the shm address is the observation socket's port (another protocol answers): fallback
    srv = Server(True, shm=False)
    n, sn, why, _ = run(srv, dict(mode="shm", shm_port=srv.obs_port, shm_dir=tmp))
    assert n["shm"] == 0 and n["scatter"] == 4 and sn["failures"] == 1, (n, sn, why)
    out.append("wrong port -> scatter")
    # c. another wire version: the server refuses with the reason
    saved = OH.SHM_VERSION
    srv = Server(True, shm_dir=tmp)
    real_attach = OH._attach
    OH._attach = lambda info, d: real_attach(info | {"v": info["v"] + 1} if isinstance(info, dict) else info, d)
    try:
        n, sn, why, _ = run(srv, dict(mode="shm", shm_port=srv.shm_port, shm_dir=tmp))
    finally:
        OH._attach, OH.SHM_VERSION = real_attach, saved
    assert n["shm"] == 0 and n["scatter"] == 4 and "wire version" in why, (n, why)
    assert srv.obj._fpga_obs_shm["refused"] == 1
    out.append("wire version mismatch -> scatter")
    # d. the server cannot open the segment (it looks in another directory)
    other = tempfile.mkdtemp(prefix="obs_handoff_other_")
    srv = Server(True, shm_dir=other)
    n, sn, why, _ = run(srv, dict(mode="shm", shm_port=srv.shm_port, shm_dir=tmp))
    os.rmdir(other)
    assert n["shm"] == 0 and n["scatter"] == 4 and "ObsShmRefused" in why, (n, why)
    out.append("segment not openable -> scatter")
    # e. bad names never reach open(): only fpgaobs-* basenames in the server's directory
    for bad in ("../x", "fpgaobs-/../../etc/passwd", "x", "", "fpgaobs-" + "a" * 100, 5):
        try:
            OH._attach({"v": OH.SHM_VERSION, "name": bad, "slots": 2, "slot_size": 4096}, tmp)
            raise AssertionError(f"accepted {bad!r}")
        except ValueError:
            pass
    for geo in ((0, 4096), (65, 4096), (2, 100), (2, 4097), (2, OH.SHM_MAX_SLOT + 4096), ("2", 4096)):
        try:
            OH._attach({"v": OH.SHM_VERSION, "name": "fpgaobs-1-ab", "slots": geo[0], "slot_size": geo[1]}, tmp)
            raise AssertionError(f"accepted {geo}")
        except ValueError:
            pass
    out.append("bad names / geometry refused")
    # f. no free slot: the server keeps every observation (2 slots) -> the 3rd and 4th go by scatter, in order
    srv = Server(True, shm_dir=tmp, keep=True)
    n, sn, why, _ = run(srv, dict(mode="shm", shm_port=srv.shm_port, shm_dir=tmp, slots=2))
    assert n["shm"] == 2 and n["scatter"] == 2 and sn["no_slot"] == 2, (n, sn)
    kept = srv.rec["kept"]
    assert [type(k.data).__name__ for k in kept] == ["SlotData", "SlotData", "bytes", "bytes"] if OH.ZERO_COPY_OK else True
    assert all(same_obs(k.load(), pickle.loads(b)) for k, b in zip(kept, sent, strict=True))  # held slots not overwritten
    out.append("no free slot -> scatter, held slots intact")
    # g. a bigger observation later: new slots (a reconnect), nothing lost
    big = timed(50, False, ((480, 640, 3), (640, 480, 3), (720, 1280, 3)), stamp=1.7634e9 + 9)
    seq = [obs[0], big, obs[1]]
    srv = Server(True, shm_dir=tmp)
    n, sn, why, _ = run(srv, dict(mode="shm", shm_port=srv.shm_port, shm_dir=tmp), send=seq,
                        want=[pickle.dumps(o) for o in seq])  # fmt: skip
    assert n["shm"] == 3 and sn["connects"] == 2, (n, sn)
    out.append("bigger observation -> new slots")
    # h. the server's SendObservations raises: False for that observation, the next one works (shm and scatter)
    for mode in ("shm", "scatter"):
        srv = Server(False, shm_dir=tmp)
        P = srv.ps.PolicyServer
        real, calls = P.SendObservations, {"n": 0}

        def flaky(self, it, ctx, real=real, calls=calls):
            calls["n"] += 1
            if calls["n"] == 2:
                raise RuntimeError("boom")
            return real(self, it, ctx)

        P.SendObservations = flaky
        try:
            c = Client(srv.port, srv.obs_port, mode, srv.shm_port, tmp, fallback=False)
            try:
                r = [c.send(o) for o in obs]
            finally:
                c.close()
            assert r == [True, False, True, True], (mode, r)
            assert srv.rec["loads"] == [sent[0], sent[2], sent[3]], mode
        finally:
            P.SendObservations = real
            srv.stop()
    out.append("server error -> False, then on")
    # i. the observation socket is down too: fast_host's gRPC fallback, the same bytes
    srv = Server(True, shm=False)
    srv.obj._fpga_obs_socket["listener"].close()
    n, sn, why, _ = run(srv, dict(mode="scatter", fallback=True, retry_s=60.0))
    assert n["scatter"] == 0 and n["previous"] == 4, n
    out.append("socket down -> gRPC")
    # j. a scatter stream that is not pickle.dumps(obs): switched off before anything is sent that way
    srv = Server(True, shm_dir=tmp)
    real_dumps = OH.ScatterDumper.dumps

    def wrong(self, obj):
        chunks, total = real_dumps(self, obj)
        return [chunks[0][:-1] + bytes([chunks[0][-1] ^ 1]), *chunks[1:]], total

    OH.ScatterDumper.dumps = wrong
    try:
        n, sn, why, enabled = run(srv, dict(mode="shm", shm_port=srv.shm_port, shm_dir=tmp))
    finally:
        OH.ScatterDumper.dumps = real_dumps
    assert not enabled and n == {"shm": 0, "scatter": 0, "previous": 4, "verified": 0}, n
    out.append("failed self-check -> previous path")
    # k. the dumper raising mid-run (after the self-check passed): that observation and all later ones the old way
    srv = Server(True, shm_dir=tmp)
    state = {"n": 0}

    def breaks(self, obj):
        state["n"] += 1
        if state["n"] == 3:
            raise RuntimeError("no stream")
        return real_dumps(self, obj)

    OH.ScatterDumper.dumps = breaks
    try:
        n, sn, why, enabled = run(srv, dict(mode="shm", shm_port=srv.shm_port, shm_dir=tmp))
    finally:
        OH.ScatterDumper.dumps = real_dumps
    assert not enabled and n["shm"] == 2 and n["previous"] == 2, n
    out.append("dumper error -> previous path")
    # l. scatter needs the observation socket; a bad slot count / address stops the install
    from lerobot.async_inference import robot_client as rc

    saved_send = rc.RobotClient.send_observation
    for kw in (dict(mode="scatter"), dict(mode="shm", slots=0), dict(mode="shm", shm_address="nowhere"), dict(mode="x")):
        try:
            OH.patch_obs_handoff(rc, **kw)
            raise AssertionError(f"installed with {kw}")
        except ValueError:
            pass
    assert rc.RobotClient.send_observation is saved_send
    out.append("bad options refused at install")
    print("fallbacks: " + "; ".join(out))


def test_jit_concurrency(tmp):
    """--lazy-obs + the jit scheduler taking observations while the client sends through shm as fast as it can
    (the slots are reused all the time): every chunk the jit server returns equals the stock server's chunk for
    the observation it names, i.e. what the policy got is that observation, never a slot rewritten under it."""
    import torch
    from lerobot.configs import FeatureType, PolicyFeature
    from lerobot.transport import services_pb2
    from lerobot.utils.feature_utils import hw_to_dataset_features

    try:
        from fpga.board.test_jit_schedule import _lerobot_server_pair
    except ImportError as e:  # e.g. a board without the test files
        print(f"SKIP jit + lazy + shm under load (fpga/board/test_jit_schedule.py not importable: {e})")
        return

    hw = {f"{j}.pos": float for j in JOINTS} | {"camera1": (480, 640, 3), "camera2": (640, 480, 3)}
    feats = hw_to_dataset_features(hw, "observation", use_video=False)
    W = torch.randn(6 + 2 * 3 * 16 * 16, 50 * 6, generator=torch.Generator().manual_seed(0))

    class StubPolicy:  # a deterministic function of the whole prepared observation (every pixel counts)
        config = types.SimpleNamespace(image_features={
            f"observation.images.camera{i}": PolicyFeature(type=FeatureType.VISUAL, shape=(3, 480, 640) if i == 1 else (3, 640, 480))
            for i in (1, 2)})  # fmt: skip

        def predict_action_chunk(self, batch, **kw):
            time.sleep(0.004)  # a little "FPGA time", so observations queue up and get replaced
            parts = [batch["observation.state"].reshape(1, -1)]
            for i in (1, 2):
                img = batch[f"observation.images.camera{i}"]
                parts.append(img[..., :16, :16].reshape(1, -1) + img.mean())
            return torch.tanh(torch.cat(parts, dim=1) @ W).reshape(1, 50, 6)

    def pre(o):
        return {k: (v.float() if hasattr(v, "float") else v) for k, v in o.items()}

    stock, jit = _lerobot_server_pair(StubPolicy(), pre, lambda a: a * 2.5 + 0.25, feats)
    JP = type(jit)
    LO.patch_send_observations(types.SimpleNamespace(PolicyServer=JP))
    end = services_pb2.TransferState.TRANSFER_END
    st = OH.serve_obs_shm(jit, "127.0.0.1", free_port(), end, zero_copy=True, shm_dir=tmp)
    port = st["listener"].getsockname()[1]
    ctx = types.SimpleNamespace(peer=lambda: "test")
    n = 150
    obs = [timed(i, i % 7 == 0, stamp=1.7634e9 + i / 30) for i in range(n)]
    by_stamp = {o.get_timestamp(): o for o in obs}
    replies, stop = [], threading.Event()

    def getter():
        while not stop.is_set():
            r = jit.GetActions(None, ctx)
            if getattr(r, "data", b""):
                replies.append(r.data)

    try:
        jit.config.obs_queue_timeout = 0.05
    except Exception:  # noqa: BLE001 - a frozen config: LeRobot's timeout
        pass
    th = threading.Thread(target=getter)
    th.start()
    cl = OH.ObsShmClient(f"127.0.0.1:{port}", slots=4, timeout=10.0, shm_dir=tmp)
    d = OH.ScatterDumper()
    sent_ok = via_shm = 0
    try:
        for o in obs:
            chunks, total = d.dumps(o)
            r = cl.send(chunks, total)
            time.sleep(0.002)
            via_shm += r is not None
            sent_ok += bool(r)
            if r is None:  # no free slot: the test's "next path" is a direct call with the same bytes
                jit.SendObservations(iter((FH._ObsItem(end, b"".join(chunks)),)), ctx)
        deadline = time.time() + 20
        while time.time() < deadline and (jit._jit.core.latest is not None or jit._jit.core.jobs):
            time.sleep(0.01)
        time.sleep(0.2)
    finally:
        stop.set()
        th.join(5)
        cl.close()
    assert via_shm > n * 0.8 and sent_ok == via_shm, (via_shm, sent_ok, cl.n, cl.why)
    assert len(replies) >= 5, len(replies)
    checked = 0
    for data in replies:
        chunk = pickle.loads(data)
        o = by_stamp[chunk[0].get_timestamp()]  # the observation this chunk says it was made from
        want = stock._predict_action_chunk(pickle.loads(pickle.dumps(o)))
        assert len(chunk) == len(want)
        for p, q in zip(chunk, want, strict=True):
            assert p.get_timestep() == q.get_timestep() and p.get_timestamp() == q.get_timestamp()
            assert torch.equal(p.get_action(), q.get_action()), o.get_timestep()
        checked += 1
    core = jit._jit.core
    assert st["received"] == via_shm and st["failed"] == 0 and st["bad"] == 0, st
    jit._jit.reset()
    jit._jit.stop()
    st["listener"].close()
    print(f"jit + lazy + shm under load: {via_shm}/{n} observations through 4 slots (no free slot {cl.n['no_slot']}),"
          f" {core.dropped_obs} replaced in the jit's slot, {checked} chunks bit-equal to the stock server's for their"
          " observation")  # fmt: skip


def test_no_leaks(tmp):
    threads0 = {t.ident for t in threading.enumerate()}
    srv = Server(True, shm_dir=tmp, keep=True)
    segs = []
    real_seg = OH._ServerSegment

    class Seg(real_seg):
        def __init__(self, *a):
            super().__init__(*a)
            segs.append(weakref.ref(self))

    OH._ServerSegment = Seg
    try:
        c = Client(srv.port, srv.obs_port, "shm", srv.shm_port, tmp, slots=3)
        try:
            obs = [timed(i, False, stamp=1.7634e9 + i / 30) for i in range(3)]
            assert all(c.send(o) for o in obs)
            shm = c.handoff.shm
            path, held = shm.seg.path, shm.held
            if os.name == "posix":
                assert not os.path.exists(path)  # unlinked as soon as the server mapped it
            assert held == 0b111, bin(held)  # the server keeps all three
            kept = srv.rec["kept"]
            seg = segs[0]()
            assert seg.held == [1, 1, 1]
            assert all(same_obs(k.load(), pickle.loads(pickle.dumps(o))) for k, o in zip(kept[:2], obs[:2], strict=True))
            assert seg.held == [0, 0, 1]  # unpickled: the slot is released with the lazy observation's data
            del kept[2]
            gc.collect()
            assert seg.held == [0, 0, 0] and seg.released == 3
            extra = timed(9, False, stamp=1.7634e9 + 9)
            assert c.send(extra) and shm.n["sent"] == 4 and shm.n["no_slot"] == 0  # the freed slots are used again
            del kept[:], seg
        finally:
            c.close()
        srv.rec["kept"].clear()
        gc.collect()
        deadline = time.time() + 5
        while time.time() < deadline and (segs[0]() is not None or os.listdir(tmp)):
            time.sleep(0.05)
            gc.collect()
            OH.retry_unlinks()  # Windows: a file the server still mapped when the client closed
        assert segs[0]() is None, "the server's segment is still referenced"
        assert not os.listdir(tmp), os.listdir(tmp)
        assert srv.obj._fpga_obs_shm["received"] == 4
    finally:
        OH._ServerSegment = real_seg
        srv.stop()
    # stale files: a dead client's file is swept (Linux: by PID; elsewhere: whatever can be removed)
    stale = os.path.join(tmp, "fpgaobs-999999999-deadbeef")
    Path(stale).write_bytes(b"x")
    Path(os.path.join(tmp, "unrelated.bin")).write_bytes(b"x")
    assert OH.sweep_stale(tmp) == 1 and os.listdir(tmp) == ["unrelated.bin"]
    os.unlink(os.path.join(tmp, "unrelated.bin"))
    deadline = time.time() + 5
    while time.time() < deadline:
        left = [t for t in threading.enumerate() if t.ident not in threads0 and t.name.startswith("obs-shm")
                and t.name != "obs-shm-accept"]  # fmt: skip
        if not left:
            break
        time.sleep(0.05)
    assert not left, left
    print("no leaks: segment file gone, slots released with the lazy observation's data, the server's mapping"
          " closed, no connection thread left, stale files swept")  # fmt: skip


def test_hardening(tmp):
    """Review 2026-11-24 (build/brief/l19/review_handoff/): the new paths must get out of the way when THEY are what
    fails. a/b: a scatter send that raises (a non-OSError once; an OSError every time) ends on today's send, with
    the observations delivered; c: an open port that never answers the shm hello costs HELLO_TIMEOUT_S once, not
    the exchange timeout, and is not tried again; d: alternating layouts are compared 3 times each, not on every
    observation; e: the placeholder pool does not grow with the number of array sizes."""
    obs = [timed(10 + i, i == 0, stamp=1.7634e9 + i / 30) for i in range(8)]
    sent = [pickle.dumps(o) for o in obs]
    real_send_all = OH.send_all
    for name, exc, want_r, want_got in (
        ("non-OSError", TypeError("sendmsg() argument 1 must be an iterable"), [True] * 8, sent),
        ("OSError every time", OSError(22, "Invalid argument"), [False] * (OH.SCATTER_GIVE_UP_AFTER - 1)
         + [True] * (9 - OH.SCATTER_GIVE_UP_AFTER), sent[OH.SCATTER_GIVE_UP_AFTER - 1:]),
    ):  # fmt: skip
        srv = Server(True, shm=False)
        calls = {"n": 0}

        def broken(sock, bufs, exc=exc, calls=calls):
            calls["n"] += 1
            raise exc

        OH.send_all = broken
        try:
            c = Client(srv.port, srv.obs_port, "scatter", fallback=False)
            try:
                r = [c.send(o) for o in obs]
                st = c.handoff
                assert r == want_r, (name, r)
                assert st.scatter_off and not st.enabled and st.n["previous"] == len(want_got), (name, st.n)
                assert calls["n"] == (1 if name == "non-OSError" else OH.SCATTER_GIVE_UP_AFTER), (name, calls)
            finally:
                c.close()
            assert srv.rec["loads"] == want_got, name
        finally:
            OH.send_all = real_send_all
            srv.stop()
    # c. a listener that accepts and never answers on the shm port
    lst = socket.create_server(("127.0.0.1", 0))
    conns = []

    def acc():
        while True:
            try:
                conns.append(lst.accept()[0])
            except OSError:
                return

    threading.Thread(target=acc, daemon=True).start()
    srv = Server(True, shm=False)
    try:
        c = Client(srv.port, srv.obs_port, "shm", lst.getsockname()[1], tmp, fallback=False, retry_s=0.05)
        try:
            t0 = time.perf_counter()
            assert c.send(obs[0])
            dt = time.perf_counter() - t0
            assert OH.HELLO_TIMEOUT_S - 0.5 < dt < OH.HELLO_TIMEOUT_S + 2.5, dt
            time.sleep(0.2)  # past retry_s: a refusal is not tried again
            t0 = time.perf_counter()
            assert all(c.send(o) for o in obs[1:4]) and time.perf_counter() - t0 < 1.0
            st = c.handoff
            assert st.n["shm"] == 0 and st.n["scatter"] == 4 and st.shm.n["failures"] == 1, (st.n, st.shm.n)
            assert not os.listdir(tmp), os.listdir(tmp)
        finally:
            c.close()
        assert srv.rec["loads"] == sent[:4]
    finally:
        srv.stop()
        lst.close()
        for x in conns:
            x.close()
    # d. two alternating layouts
    srv = Server(True, shm=False)
    try:
        c = Client(srv.port, srv.obs_port, "scatter", fallback=False)
        try:
            alt = [timed(i, False, ((480, 640, 3), (640, 480, 3)) if i % 2 else ((480, 640, 3),), stamp=1.7634e9 + i / 30)
                   for i in range(20)]  # fmt: skip
            assert all(c.send(o) for o in alt) and c.handoff.n["verified"] == 6, c.handoff.n
        finally:
            c.close()
        assert srv.rec["loads"] == [pickle.dumps(o) for o in alt]
    finally:
        srv.stop()
    # e. many array sizes
    d = OH.ScatterDumper()
    for i in range(40):
        x = {"x": np.zeros(70000 + 4096 * i, dtype=np.uint8)}
        assert b"".join(d.dumps(x)[0]) == pickle.dumps(x)
    assert len(d.placeholders) <= OH.MAX_PLACEHOLDER_SIZES, len(d.placeholders)
    print("hardening: a scatter send that raises -> today's send (observations delivered); a silent shm port costs"
          f" {dt:.1f} s once and is not retried; alternating layouts compared 3 times each; placeholder pool bounded")  # fmt: skip


if __name__ == "__main__":
    test_scatter_exact()
    test_send_all()
    with tempfile.TemporaryDirectory(prefix="obs_handoff_test_") as tmp:
        test_real_client_server(tmp)
        test_pre_equal(tmp)
        test_fallbacks(tmp)
        test_hardening(tmp)
        test_jit_concurrency(tmp)
        test_no_leaks(tmp)
    print("ALL OK")
