"""Checks for fpga/board/client_guard.py (fast_client.py --guard), laptop only: no robot, no board, no gRPC
server. LeRobot 0.6.2's real RobotClient methods are compared or driven on bare objects.

  1. aggregate_snapshot_locked == LeRobot's _aggregate_action_queues on random queues and chunks (same
     timesteps, timestamps, action bytes, order), single-threaded;
  2. the race: LeRobot's method raises "deque mutated during iteration" under a popping thread at a 1 us
     switch interval; the guarded one never does (same stress);
  3. the guarded receiver survives a reply that fails to unpickle and still merges the next chunk;
  4. the guarded action tick skips up to N consecutive send_action errors and re-raises the next;
  5. a dead OpenCV read thread of an open camera is restarted from a helper thread (fake camera);
  6. patch_client_guard installs both re-implementations on LeRobot 0.6.2 (source digests) and
     fast_host.patch_obs_sender's aggregate wraps the guarded one;
  7. async_logging: records still reach the original handler, from a listener thread.

    C:/kp/lerobot-venv/Scripts/python.exe fpga/board/test_client_guard.py
"""

import logging
import pickle
import random
import sys
import threading
import time
import types
from pathlib import Path
from queue import Queue

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

import torch  # noqa: E402
from lerobot.async_inference import robot_client as rc  # noqa: E402
from lerobot.async_inference.helpers import TimedAction  # noqa: E402

from fpga.board import client_guard as CG  # noqa: E402

ORIG_AGG = rc.RobotClient._aggregate_action_queues
ORIG_RX = rc.RobotClient.receive_actions
ORIG_ACT = rc.RobotClient.control_loop_action
FN = lambda old, new: 0.3 * old + 0.7 * new  # noqa: E731 - weighted_average


def bare(latest=-1, queue_items=()):
    cl = rc.RobotClient.__new__(rc.RobotClient)
    cl.action_queue = Queue()
    for it in queue_items:
        cl.action_queue.put(it)
    cl.action_queue_lock = threading.Lock()
    cl.latest_action_lock = threading.Lock()
    cl.latest_action = latest
    return cl


def dump(cl):
    return [(a.get_timestep(), a.get_timestamp(), a.get_action().numpy().tobytes()) for a in cl.action_queue.queue]


def test_equivalence(n=400):
    rnd = random.Random(0)
    g = torch.Generator().manual_seed(0)
    for _ in range(n):
        latest = rnd.randint(-1, 60)
        q0 = rnd.randint(0, 60)
        old = [TimedAction(timestamp=1.7e9 + i / 30, timestep=i, action=torch.randn(6, generator=g))
               for i in range(q0, q0 + rnd.randint(0, 40))]  # fmt: skip
        s0 = rnd.randint(0, 90)
        new = [TimedAction(timestamp=1.7e9 + (s0 + i) / 30, timestep=s0 + i, action=torch.randn(6, generator=g))
               for i in range(rnd.choice([0, 1, 50]))]  # fmt: skip
        fn = rnd.choice([None, FN])
        a, b = bare(latest, old), bare(latest, old)
        ORIG_AGG(a, new, fn)
        CG.aggregate_snapshot_locked(b, new, fn)
        assert dump(a) == dump(b), "guarded aggregation differs from LeRobot's"
    return {"cases": n, "equal": True}


def stress(agg, secs=3.0):
    old = sys.getswitchinterval()
    sys.setswitchinterval(1e-6)
    cl = bare()
    stop = time.perf_counter() + secs

    def control():
        while time.perf_counter() < stop:
            with cl.action_queue_lock:
                ta = None if cl.action_queue.empty() else cl.action_queue.get_nowait()
            if ta is not None:
                with cl.latest_action_lock:
                    cl.latest_action = ta.get_timestep()

    t = threading.Thread(target=control, daemon=True)
    t.start()
    errors = calls = 0
    try:
        while time.perf_counter() < stop:
            with cl.latest_action_lock:
                base = max(cl.latest_action, 0)
            chunk = [TimedAction(timestamp=0.0, timestep=base + i, action=torch.zeros(6)) for i in range(50)]
            try:
                agg(cl, chunk, FN)
            except RuntimeError:
                errors += 1
            calls += 1
    finally:
        t.join()
        sys.setswitchinterval(old)
    return calls, errors


def test_race():
    c0, e0 = stress(ORIG_AGG)
    c1, e1 = stress(CG.aggregate_snapshot_locked)
    assert e1 == 0, f"guarded aggregation raised {e1} times"
    return {"lerobot": [c0, e0], "guarded": [c1, e1], "race_reproduced": e0 > 0}


def test_receiver():
    st = CG.GuardStats()
    rx = CG._receive_actions_guarded(rc, ORIG_RX, st)
    good = [TimedAction(timestamp=1.0 + i / 30, timestep=i, action=torch.zeros(6)) for i in range(50)]
    replies = [b"\x80\x04not a pickle", pickle.dumps(good)]
    cl = bare()
    cl.start_barrier = types.SimpleNamespace(wait=lambda: None)
    cl.shutdown_event = threading.Event()
    cl.config = types.SimpleNamespace(client_device="cpu", aggregate_fn=FN)
    cl.action_chunk_size = -1
    cl.must_go = threading.Event()

    def get_actions(_):
        if not replies:
            cl.shutdown_event.set()
            return types.SimpleNamespace(data=b"")
        return types.SimpleNamespace(data=replies.pop(0))

    cl.stub = types.SimpleNamespace(GetActions=get_actions)
    cl._aggregate_action_queues = types.MethodType(CG.aggregate_snapshot_locked, cl)
    rx(cl)
    assert st.receiver_errors == 1 and cl.action_queue.qsize() == 50 and cl.must_go.is_set()
    return {"errors_survived": st.receiver_errors, "merged_after": cl.action_queue.qsize()}


def test_action_tick():
    st = CG.GuardStats()
    fails = {"n": 3}

    def orig(self, verbose=False):
        if fails["n"] > 0:
            fails["n"] -= 1
            raise ConnectionError("Failed to sync read 'Present_Position' [TxRxResult] There is no status packet!")
        return {"ok": 1}

    act = CG._control_loop_action_guarded(orig, st, max_consecutive=15)
    cl = types.SimpleNamespace(logger=logging.getLogger("test_client_guard"))
    out = [act(cl) for _ in range(5)]
    assert out == [None, None, None, {"ok": 1}, {"ok": 1}] and st.action_errors == 3 and st.action_consecutive == 0
    fails["n"] = 100
    raised = False
    try:
        for _ in range(17):
            act(cl)
    except ConnectionError:
        raised = True
    assert raised and st.action_consecutive == 16
    return {"skipped": 3, "reraised_after": 16}


def test_camera_restart():
    from lerobot.cameras.opencv.camera_opencv import OpenCVCamera

    st = CG.GuardStats()
    assert CG.patch_camera_restart(st, log=lambda m: None)
    cam = OpenCVCamera.__new__(OpenCVCamera)
    dead = threading.Thread(target=lambda: None)
    dead.start()
    dead.join()
    cam.thread, cam.stop_event = dead, threading.Event()
    cam.videocapture = None
    cam.index_or_path = 9
    called = threading.Event()
    cam._start_read_thread = called.set
    type(cam).is_connected = property(lambda self: True)  # noqa: the fake camera is "open"
    cam.frame_lock = threading.Lock()
    cam.latest_frame = cam.latest_timestamp = None
    try:
        try:
            cam.read_latest()
        except RuntimeError:
            pass  # LeRobot's own error for this tick (read thread not running)
        assert called.wait(2.0), "dead read thread was not restarted"
        cam.stop_event = None  # LeRobot stopped it itself: never restarted
        called.clear()
        try:
            cam.read_latest()
        except RuntimeError:
            pass
        assert not called.wait(0.3)
    finally:
        del type(cam).is_connected  # back to LeRobot's property (class attribute set above)
    return {"restarted": st.cam_restarts}


def test_install():
    done = CG.patch_client_guard(rc)
    assert rc.RobotClient._aggregate_action_queues is CG.aggregate_snapshot_locked, done
    assert getattr(rc.RobotClient.receive_actions, "_fpga_guard", False), done
    from fpga.board.fast_host import patch_obs_sender

    patch_obs_sender(rc, paced=True)
    cl = bare()
    cl._fpga_obs_sender = None  # no sender state: the wrapper goes straight to the wrapped aggregation
    chunk = [TimedAction(timestamp=1.0, timestep=i, action=torch.zeros(6)) for i in range(5)]
    rc.RobotClient._aggregate_action_queues(cl, chunk, FN)
    assert cl.action_queue.qsize() == 5

    # G3 binds at the control loop's start around the class's control_loop_action AS IT IS THEN (a later patch,
    # e.g. offgrid_capture's, stands in here as a subclass method): 3 bus errors are skipped, the loop goes on
    calls = {"n": 0}

    class Later(rc.RobotClient):
        def control_loop_action(self, verbose=False):
            calls["n"] += 1
            if calls["n"] <= 3:
                raise ConnectionError("Failed to sync read 'Present_Position'")
            if calls["n"] >= 6:
                self.shutdown_event.set()
            return {"ok": calls["n"]}

    c2 = Later.__new__(Later)
    c2.start_barrier = types.SimpleNamespace(wait=lambda: None)
    c2.shutdown_event = threading.Event()
    c2.logger = logging.getLogger("test_client_guard")
    c2.config = types.SimpleNamespace(environment_dt=0.001)
    c2.actions_available = lambda: True
    c2._ready_to_send_observation = lambda: False
    out = Later.control_loop(c2, task="t")
    assert calls["n"] == 6 and out == (None, {"ok": 6}), (calls, out)
    return {"installed": done, "control_loop_ticks": calls["n"]}


def test_async_logging():
    got = []

    class H(logging.Handler):
        def emit(self, record):
            got.append((record.getMessage(), threading.current_thread().name))

    root = logging.getLogger()
    saved = list(root.handlers)
    for h in saved:
        root.removeHandler(h)
    h = H(level=logging.INFO)
    root.addHandler(h)
    try:
        msg = CG.async_logging()
        logging.getLogger("x").info("hello")
        logging.getLogger("x").debug("filtered by the handler's level")
        t = time.time() + 2
        while not got and time.time() < t:
            time.sleep(0.01)
        assert got and got[0][0] == "hello" and got[0][1] != threading.current_thread().name and len(got) == 1
    finally:
        for x in list(root.handlers):
            root.removeHandler(x)
        for x in saved:
            root.addHandler(x)
    return {"msg": msg, "emitted_on": got[0][1]}


if __name__ == "__main__":
    res = {}
    for name, fn in [("equivalence", test_equivalence), ("race", test_race), ("receiver", test_receiver),
                     ("action_tick", test_action_tick), ("camera_restart", test_camera_restart),
                     ("install", test_install), ("async_logging", test_async_logging)]:  # fmt: skip
        res[name] = fn()
        print(f"{name}: {res[name]}", flush=True)
    print("ALL PASS")
