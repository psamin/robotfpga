"""fpga/board/lazy_obs.py against LeRobot 0.6.2 (laptop or board, no FPGA):

  1. peek_header == (timestep, timestamp, must_go) of pickle.loads for robot_client-style TimedObservations
     (both cameras, joints, task; must_go both ways; timesteps from 0 to 2**31 - 1; protocols 4 and 5), and
     None for anything else (another class, a plain dict, a truncated pickle);
  2. the patched SendObservations hands _enqueue_observation an object whose load() re-pickles to the same
     bytes as LeRobot's own receive + pickle.loads, for a one-message stream (the fast path) and a 2-message
     stream (> 2 MB: LeRobot's receive_bytes_in_chunks), with the same timestep / timestamp / must_go.

    C:/kp/lerobot-venv/Scripts/python.exe fpga/board/test_lazy_obs.py
"""

import pickle
import sys
import threading
import time
import types
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from lerobot.async_inference import policy_server as ps  # noqa: E402
from lerobot.async_inference.helpers import FPSTracker, TimedObservation  # noqa: E402
from lerobot.transport import services_pb2  # noqa: E402
from lerobot.transport.utils import receive_bytes_in_chunks, send_bytes_in_chunks  # noqa: E402

from fpga.board import lazy_obs as L  # noqa: E402

JOINTS = ["shoulder_pan", "shoulder_lift", "elbow_flex", "wrist_flex", "wrist_roll", "gripper"]


def make(ts: int, must_go: bool, seed: int = 0, big: bool = False) -> TimedObservation:
    rng = np.random.default_rng(seed)
    raw = {f"{j}.pos": float(rng.normal() * 30) for j in JOINTS}
    raw["camera1"] = rng.integers(0, 256, (480, 640, 3), dtype=np.uint8)
    raw["camera2"] = rng.integers(0, 256, (960 if big else 640, 480, 3), dtype=np.uint8)
    raw["task"] = "Pick up the medicine bottle and place it on the plate"
    return TimedObservation(timestamp=time.time() + rng.random(), observation=raw, timestep=ts, must_go=must_go)


def check_peek() -> bool:
    ok = True
    for ts in (0, 1, 255, 256, 65535, 65536, 2**31 - 1):
        for mg in (False, True):
            for proto in (4, 5):
                o = make(ts, mg, seed=ts % 7)
                blob = pickle.dumps(o, protocol=proto)
                got = L.peek_header(blob)
                want = (o.get_timestep(), o.get_timestamp(), o.must_go)
                ok &= got == want and type(got[1]) is float
    ok &= L.peek_header(pickle.dumps({"timestep": 1})) is None
    ok &= L.peek_header(pickle.dumps(types.SimpleNamespace(timestamp=1.0, timestep=2, must_go=False))) is None
    blob = pickle.dumps(make(5, False))
    ok &= L.peek_header(blob[:-1]) is None and L.peek_header(blob[: len(blob) // 2]) is None
    return bool(ok)


class _Srv:
    """The attributes LeRobot's / the patched SendObservations use."""

    def __init__(self):
        self.shutdown_event = threading.Event()
        self.logger = ps.PolicyServer.logger
        self.fps_tracker = FPSTracker(target_fps=30)
        self.got = []

    def _enqueue_observation(self, obs):
        self.got.append(obs)
        return True


def check_server() -> dict:
    srv = _Srv()
    stock = types.SimpleNamespace(**vars(srv))  # LeRobot's receive + unpickle, for the reference bytes
    L.patch_send_observations(types.SimpleNamespace(PolicyServer=_Srv))
    out = {}
    for name, o in (("one_message", make(1234, False, 1)), ("must_go", make(7, True, 2)), ("two_messages", make(99, False, 3, big=True))):
        blob = pickle.dumps(o)
        msgs = list(send_bytes_in_chunks(blob, services_pb2.Observation))
        _Srv.SendObservations(srv, iter(msgs), None)
        lazy = srv.got[-1]
        ref = pickle.loads(receive_bytes_in_chunks(iter(msgs), None, stock.shutdown_event, "ref"))
        hdr = (lazy.get_timestep(), lazy.get_timestamp(), lazy.must_go)
        real = L.materialize(lazy)
        same = pickle.dumps(real) == pickle.dumps(ref) and all(
            np.array_equal(real.get_observation()[k], ref.get_observation()[k]) for k in ("camera1", "camera2")
        )
        out[name] = {
            "messages": len(msgs),
            "lazy": type(lazy).__name__,
            "header_ok": hdr == (ref.get_timestep(), ref.get_timestamp(), ref.must_go),
            "same_observation": bool(same),
        }
    out["ok"] = all(v["header_ok"] and v["same_observation"] for v in out.values() if isinstance(v, dict))
    out["stats"] = _Srv._fpga_lazy_obs_stats
    return out


def check_jit_chunks() -> bool:
    """LeRobot's real PolicyServer (stock SendObservations + GetActions) against the jit-patched one with
    --lazy-obs, fed the same pickled observations over SendObservations: the same chunks (a deterministic stub
    policy of the whole prepared observation, test_jit_schedule's), timesteps and timestamps."""
    import torch
    from lerobot.configs import FeatureType, PolicyFeature
    from lerobot.utils.feature_utils import hw_to_dataset_features

    from fpga.board.test_jit_schedule import _lerobot_server_pair, _same_chunk

    hw = {f"{j}.pos": float for j in JOINTS} | {"camera1": (480, 640, 3), "camera2": (640, 480, 3)}
    feats = hw_to_dataset_features(hw, "observation", use_video=False)
    W = torch.randn(6 + 2 * 3 * 16 * 16, 50 * 6, generator=torch.Generator().manual_seed(0))

    class StubPolicy:
        config = types.SimpleNamespace(
            image_features={
                f"observation.images.camera{i}": PolicyFeature(type=FeatureType.VISUAL, shape=(3, 480, 640))
                for i in (1, 2)
            }
        )

        def predict_action_chunk(self, batch, **kw):
            parts = [batch["observation.state"].reshape(1, -1)]
            parts += [batch[f"observation.images.camera{i}"][..., :16, :16].reshape(1, -1) for i in (1, 2)]
            return torch.tanh(torch.cat(parts, dim=1) @ W).reshape(1, 50, 6)

    def pre(o):
        return {k: (v.float() if hasattr(v, "float") else v) for k, v in o.items()}

    stock, jit = _lerobot_server_pair(StubPolicy(), pre, lambda a: a * 2.5 + 0.25, feats)
    L.patch_send_observations(types.SimpleNamespace(PolicyServer=type(jit)))
    ctx = types.SimpleNamespace(peer=lambda: "test")
    ok = True
    for ts in (0, 17, 400):
        o = make(ts, True, seed=ts)
        msgs = list(send_bytes_in_chunks(pickle.dumps(o), services_pb2.Observation))
        replies = []
        for s in (stock, jit):
            s.SendObservations(iter(msgs), ctx)
            replies.append(s.GetActions(None, ctx).data)
        ok &= _same_chunk(*replies)
    ok &= type(jit.last_processed_obs) is TimedObservation  # the policy got the real one, unpickled when taken
    jit._jit.stop()
    return bool(ok)


if __name__ == "__main__":
    p = check_peek()
    s = check_server()
    c = check_jit_chunks()
    print({"peek_ok": p, "server": s, "stock_vs_jit_lazy_same_chunks": c})
    print("PASS" if p and s["ok"] and c else "FAIL")
    sys.exit(0 if p and s["ok"] and c else 1)
