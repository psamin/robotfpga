"""Checks for fpga/board/gated_cam.py (laptop or board; no camera is needed or opened):
  1. GatedCore on a fake V4L2-like device with a frame counter and a fake clock: the newest-frame guarantee
     (on demand, cached, never a frame decoded before a newer one was grabbed), the gate (frames arriving from
     lead before a predicted capture until it are decoded by the thread, the others are not; no prediction /
     an unbound gate / a predictor that raises = every frame decoded), LeRobot's 500 ms max age, the
     "previous frame while the newest is being decoded" rule and its max age, the grab phase (the lock is held
     for about the grab lead only; a slower camera, a faster one and a stalled thread re-synchronise and end up
     holding the newest frame);
  2. LeRobot 0.6.2's OpenCVCamera with a fake cv2.VideoCapture (real threads): the gated read loop delivers
     LeRobot's own pixels (its _postprocess_image: BGR->RGB + rotation) for the newest frame; with no prediction
     it decodes every frame like LeRobot's loop; grab / retrieve are never concurrent and retrieve always
     decodes the last grabbed frame under concurrent readers; async_read / read; a non-V4L2 backend keeps
     LeRobot's loop; shutdown; failed reads are LeRobot's (warn, 11 in a row end the thread) and client_guard's
     camera restart brings the gated thread back;
  3. SenderPredictor on the real fast_host.ObsPacer (simulated chunks, ticks and frames): every paced capture
     finds its frame decoded, well under all frames are decoded; unpredictable states open the gate; on the real
     offgrid_capture.OffGridPlanner: the windows cover its backup / offgrid1 / offgrid captures;
  4. the emulated cameras (EmuDevice / GatedEmulatedCamera, real MJPG / YUYV work): ~30 grabs/s, decodes only
     in the gate or on demand, shapes, the thread restart; onboard_client's --camera-decode option.

    C:/kp/lerobot-venv/Scripts/python.exe fpga/board/test_gated_cam.py
"""

from __future__ import annotations

import logging
import sys
import threading
import time
import types
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from fpga.board import gated_cam as GC  # noqa: E402

REPO = Path(__file__).resolve().parents[2]
P30 = 1.0 / 30.0


# ---------------------------------------------------------------- 1. fake clock, fake V4L2 device
class FakeClock:
    def __init__(self, t: float = 100.0):
        self.t = t

    def __call__(self) -> float:
        return self.t

    def sleep(self, d: float) -> None:
        self.t += max(d, 0.0)


class FakeV4L:
    """Frames 1, 2, ... complete every `period` s (changeable). The driver keeps up to nbuf - 1 completed frames
    (FIFO) while the application holds one; more are dropped. grab(): the held buffer goes back, the OLDEST
    completed frame is dequeued (waiting for the next one = the fake clock jumps to its completion);
    retrieve(): decodes the held frame (decode_s of fake time), then holds nothing (again: the last frame)."""

    def __init__(self, clock: FakeClock, period: float = P30, nbuf: int = 4, decode_s: float = 0.006):
        self.clock, self.period, self.nbuf, self.decode_s = clock, period, nbuf, decode_s
        self.t_next = clock() + period
        self.k = 0  # frames completed so far
        self.queue: list[int] = []
        self.held: int | None = None
        self.last = None
        self.dropped = self.retrieves = self.grabs = 0
        self.fail = 0
        self.arrival: dict[int, float] = {}

    def produce(self) -> None:
        while self.t_next <= self.clock() + 1e-12:
            self.k += 1
            self.arrival[self.k] = self.t_next
            if len(self.queue) < self.nbuf - 1:
                self.queue.append(self.k)
            else:
                self.dropped += 1
            self.t_next += self.period

    def newest(self) -> int:
        self.produce()
        return self.k

    def grab(self) -> bool:
        if self.fail > 0:
            self.fail -= 1
            return False
        self.produce()
        self.held = None
        if not self.queue:
            self.clock.t = max(self.clock.t, self.t_next)
            self.produce()
        self.held = self.queue.pop(0)
        self.grabs += 1
        return True

    def retrieve(self):
        if self.held is None:
            return self.last is not None, self.last
        self.clock.t += self.decode_s
        self.retrieves += 1
        self.last, self.held = self.held, None
        return True, self.last


def make_core(mode="gated", gate=None, period=P30, **kw):
    clk = FakeClock()
    dev = FakeV4L(clk, period)
    core = GC.GatedCore("cam", dev.grab, dev.retrieve, lambda x: ("post", x), gate=gate, mode=mode, fps=30,
                        clock=clk, sleep=clk.sleep, **kw)  # fmt: skip
    return clk, dev, core


def test_newest_frame():
    clk, dev, core = make_core("ondemand")
    try:
        core.read_newest()
        raise AssertionError("no error before the first frame")
    except RuntimeError as e:
        assert "has not captured any frames yet" in str(e), e
    for _ in range(5):
        assert core.step() is False
    assert dev.retrieves == 0 and core.grab_seq == 5 and dev.held == 5
    f = core.read_newest()
    assert f == ("post", 5) and dev.retrieves == 1, (f, dev.retrieves)
    assert core.read_newest() is f and dev.retrieves == 1  # cached: the same decoded frame, no second decode
    core.step()
    assert core.read_newest() == ("post", 6) and dev.retrieves == 2
    for _ in range(30):
        core.step()
    assert core.read_newest() == ("post", 36) and dev.retrieves == 3  # frames 7..35 were never decoded
    s = core.stats()
    assert s["decodes_on_demand"] == 3 and s["decodes_thread"] == 0 and s["served_cached"] == 1, s
    assert s["grabs"] == 36 and s["grabs_unblocked"] == 0 and s["resyncs"] == 0, s
    # the capture lock is held in grab() for about the grab lead only (the first grab waits a whole frame)
    assert 3.0 <= s["grab_lock_held_ms_mean"] <= 6.5, s
    assert dev.dropped == 0 and dev.queue == []
    print(f"ok newest frame on demand: 36 grabs, 3 decodes, lock held in grab {s['grab_lock_held_ms_mean']} ms mean")


def test_gate_windows():
    caps = [100.0 + 0.77 * k + 0.0123 for k in range(1, 40)]  # predicted capture times
    gate = GC.DecodeGate()
    gate.bind(lambda now: [(c, c) for c in caps if c >= now - 0.5][:3])
    clk, dev, core = make_core("gated", gate)
    pending = list(caps)
    surprise = [caps[5] + 0.33, caps[9] + 0.41]  # captures nobody predicted
    events = sorted([(c, "cap") for c in pending] + [(c, "surprise") for c in surprise])
    got = []
    while events:
        # a capture before the next frame's arrival comes first (the thread is asleep or waiting inside grab())
        t_frame = clk.t if core.due is None else max(clk.t, core.due)
        if events[0][0] <= t_frame:
            c, kind = events.pop(0)
            clk.t = max(clk.t, c)
            before, newest = dev.retrieves, dev.newest()  # the newest frame delivered when the capture asks
            f = core.read_newest()
            got.append((kind, f[1], newest, dev.retrieves - before))
        else:
            core.step()
    for kind, fid, newest, extra in got:
        assert fid == newest, (kind, fid, newest)  # always the newest frame the camera delivered
        assert extra == (1 if kind == "surprise" else 0), (kind, extra)  # predicted: already decoded by the thread
    s = core.stats()
    assert s["decodes_on_demand"] == 2 and s["served_cached"] == len(caps), s
    # lead = one frame period + the 12 ms budget: 1-2 frames per predicted capture, none elsewhere
    assert len(caps) <= s["decodes_thread"] <= 2 * len(caps) + 2, s
    assert s["decoded_share"] < 0.1 and s["served_age_ms_max"] <= 1e3 * (P30 + 0.006) + 0.5, s  # + an on-demand decode
    assert gate.n["window"] == s["decodes_thread"] and gate.n["closed"] == s["grabs"] - s["decodes_thread"], gate.n
    print(f"ok gate windows: {s['grabs']} grabs, {s['decodes_thread']} decoded in the gate for {len(caps)} predicted"
          f" captures, 2 unpredicted captures decoded on demand, served age max {s['served_age_ms_max']} ms")  # fmt: skip


def test_gate_open_states():
    def boom(_now):
        raise ValueError("predictor bug")

    for name, bind in (("unbound", None), ("unlocked", lambda now: None), ("error", boom)):
        gate = GC.DecodeGate()
        if bind is not None:
            gate.bind(bind)
        clk, dev, core = make_core("gated", gate)
        for _ in range(20):
            assert core.step() is True
            assert core.read_newest() == ("post", dev.k)
        s = core.stats()
        assert s["decodes_thread"] == 20 == dev.retrieves and s["decodes_on_demand"] == 0, (name, s)
        assert gate.n[name] == 20 and gate.n["closed"] == 0, (name, gate.n)
    assert "predictor bug" in gate.last_error
    # mode always: the same (the gate is not asked); a manual interval opens a closed gate
    clk, dev, core = make_core("always", GC.DecodeGate())
    for _ in range(5):
        assert core.step() is True
    gate = GC.DecodeGate(clock=lambda: 0.0)
    gate.bind(lambda now: [])
    assert gate.why(5.0) is None
    gate.open_between(5.0, 6.0)
    assert gate.why(5.5) == "manual" and gate.why(4.97, lead=0.045) == "manual" and gate.why(6.01) is None
    print("ok no prediction (unbound / unlocked / a predictor error): every frame decoded, as LeRobot's loop")


def test_never_stale():
    open_until = [0.0]
    gate = GC.DecodeGate()
    gate.bind(lambda now: [(0.0, open_until[0])])
    clk, dev, core = make_core("gated", gate)
    open_until[0] = clk.t + 3.5 * P30
    for _ in range(3):
        core.step()
    assert core.dec_seq == 3 and dev.retrieves == 3
    for _ in range(3):
        core.step()  # the gate is closed: frames 4..6 are only dequeued
    assert core.dec_seq == 3 and core.grab_seq == 6 and dev.retrieves == 3
    f = core.read_newest()
    assert f == ("post", 6) and dev.retrieves == 4, f  # not the decoded frame 3 from before the gate closed
    # LeRobot's 500 ms max age, from the frame's arrival
    clk.t += 0.6
    try:
        core.read_newest(500)
        raise AssertionError("no TimeoutError for a 600 ms old frame")
    except TimeoutError as e:
        assert "latest frame is too old" in str(e) and "max allowed: 500 ms" in str(e), e
    assert core.read_newest(None) == ("post", 6)
    assert core.stats()["too_old_errors"] == 1 and core.stats()["served_over_max_age"] == 1
    # a stalled camera with the newest frame NOT decoded: too old at once, no wait for the capture lock
    core.step()
    clk.t += 0.6
    core.cap_lock.acquire()  # the camera thread sits in grab()
    t0 = time.perf_counter()
    try:
        core.read_newest(500)
        raise AssertionError("no TimeoutError for a stalled camera")
    except TimeoutError as e:
        assert "latest frame is too old" in str(e), e
    assert time.perf_counter() - t0 < 0.05 and core.n["demand_timeouts"] == 0
    core.cap_lock.release()
    print("ok a frame decoded before a newer one was grabbed is never served; 500 ms max age kept")


def test_previous_frame_rule():
    """While the camera thread decodes the newest frame N: N-1 (decoded, <= 1.5 frame periods old) is returned
    at once, as LeRobot would; an older N-1 is not: the reader waits for the decode / decodes on demand."""
    clk, dev, core = make_core("always", demand_timeout_s=0.05)
    for _ in range(4):
        core.step()
    f4 = core.read_newest()
    assert f4 == ("post", 4)
    # the thread's state right after it grabbed frame 5 and started decoding it (it holds cap_lock meanwhile)
    core.cap_lock.acquire()
    ok = dev.grab()
    assert ok and dev.held == 5
    with core.lock:  # what step() sets after a grab (held_ok: the device holds frame 5, no retrieve() yet)
        core.grab_seq, core.grab_t, core.decoding, core.held_ok = 5, clk.t, 5, True
    clk.t += 0.004
    assert core.read_newest() is f4 and core.n["served_previous"] == 1  # no waiting: cap_lock is still held
    clk.t += 1.5 * P30  # frame 4 is now older than the max age (the decode of 5 hangs)
    t0 = time.perf_counter()
    try:
        core.read_newest()
        raise AssertionError("served a frame older than the max age instead of waiting for the newest")
    except TimeoutError as e:
        assert "on-demand decode" in str(e), e
    assert 0.04 <= time.perf_counter() - t0 < 1.0 and core.n["demand_timeouts"] == 1
    with core.lock:
        core.decoding = 0  # the thread gave up before its retrieve() (the device still holds frame 5)
    core.cap_lock.release()
    assert core.read_newest(None) == ("post", 5) and core.n["decodes_demand"] == 1
    print("ok previous frame only while the newest is being decoded and within the max age (1.5 frame periods)")


def test_phase():
    clk, dev, core = make_core("ondemand")
    for _ in range(30):
        core.step()
        assert dev.queue == [] and dev.held == dev.newest()
    s0 = core.stats()
    assert s0["grabs_unblocked"] == 0 and abs(s0["frame_period_ms"] - 1e3 * P30) < 0.1, s0
    # the camera slows to 15 fps (exposure): grabs still wait inside grab(), the period estimate follows
    dev.period = 2 * P30
    for _ in range(40):
        core.step()
        assert dev.queue == [] and dev.held == dev.newest()
    s1 = core.stats()
    assert s1["grabs_unblocked"] == 0 and s1["frame_period_ms"] > 60, s1
    # back to 30 fps: the thread comes late once or twice, re-synchronises, and holds the newest frame again
    dev.period = P30
    lag = []
    for _ in range(40):
        core.step()
        lag.append(dev.newest() - core.grab_seq - (dev.k - dev.k))  # frames completed but not dequeued
        lag[-1] = len(dev.queue)
    assert max(lag) <= 1 and lag[-30:] == [0] * 30, lag
    s2 = core.stats()
    assert 1 <= s2["resyncs"] <= 3 and abs(s2["frame_period_ms"] - 1e3 * P30) < 1.0, s2
    assert core.read_newest() == ("post", dev.newest())
    # the thread is stalled for 150 ms (frames queue up in the driver, FIFO): drained without sleeping
    clk.t += 0.150
    n_before = core.grab_seq
    steps = 0
    while True:
        core.step()
        steps += 1
        if not dev.queue and dev.held == dev.newest():
            break
        assert steps < 8, (steps, dev.queue)
    assert core.read_newest() == ("post", dev.newest())
    assert dev.dropped <= 2 and core.grab_seq - n_before == steps
    # grab lead 0: no pacing, the thread waits inside grab() like LeRobot's loop
    clk, dev, core = make_core("ondemand", grab_lead_s=0.0)
    for _ in range(10):
        core.step()
    assert core.stats()["grab_lock_held_ms_mean"] > 30
    print(f"ok grab phase: 15 fps and back ({s2['resyncs']} resync), a 150 ms stall drained in {steps} grabs,"
          " the newest frame held again")  # fmt: skip


def test_device_errors():
    clk, dev, core = make_core("gated")
    core.step()
    dev.fail = 2
    for _ in range(2):
        try:
            core.step()
            raise AssertionError("a failed grab did not raise")
        except RuntimeError as e:
            assert "read failed (status=False)" in str(e), e
    assert core.due is None and core.decoding == 0
    core.step()
    assert core.read_newest() == ("post", dev.newest())

    def bad_retrieve():
        raise OSError("decode exploded")

    core.retrieve = bad_retrieve
    try:
        core.step()
        raise AssertionError("a failed decode did not raise")
    except OSError:
        pass
    assert core.decoding == 0 and not core.cap_lock.locked()  # nothing left locked or marked as decoding
    core.retrieve = dev.retrieve
    core.step()
    assert core.read_newest() == ("post", dev.newest())
    # a frame that was only dequeued is lost by a failed grab (the V4L2 backend gave its buffer back first):
    # no decode of a buffer the driver owns again; the capture fails once, the next frame is fine
    clk, dev, core = make_core("ondemand")
    core.step()
    dev.fail = 1
    try:
        core.step()
        raise AssertionError("a failed grab did not raise")
    except RuntimeError:
        pass
    r0 = dev.retrieves
    try:
        core.read_newest()
        raise AssertionError("decoded a buffer that went back to the driver")
    except RuntimeError as e:
        assert "not decoded before a failed grab" in str(e) and dev.retrieves == r0, e
    core.step()
    assert core.read_newest() == ("post", dev.newest()) and core.stats()["lost_frames"] == 1
    # a decode that fails after the backend took the buffer back (cap_v4l.cpp retrieveFrame: QBUF + index -1 in
    # any case; a retrieve() without a held buffer returns the LAST CONVERTED frame): one attempt per frame, the
    # older converted frame is never served as the newest one (review 2026-11-24)
    clk, dev, core = make_core("ondemand")
    for _ in range(3):
        core.step()
    assert core.read_newest() == ("post", 3)  # the backend's last converted frame is now 3
    for _ in range(3):
        core.step()  # 4..6 are only dequeued
    real = dev.retrieve

    def failed_decode():
        dev.held = None  # the buffer went back, nothing new was converted
        return False, None

    core.retrieve = failed_decode
    try:
        core.read_newest()
        raise AssertionError("a failed decode did not raise")
    except RuntimeError as e:
        assert "read failed (status=False)" in str(e), e
    core.retrieve = real
    r0 = dev.retrieves
    try:
        f = core.read_newest()
        raise AssertionError(f"served {f} (the last converted frame) as the newest frame {core.grab_seq}")
    except RuntimeError as e:
        assert "its one decode failed" in str(e) and dev.retrieves == r0, e
    core.step()
    assert core.read_newest() == ("post", dev.newest()) == ("post", 7)
    print("ok device errors propagate (LeRobot's messages), no lock / decoding state is left behind; a frame lost by a"
          " failed grab is never decoded; after a failed decode the backend's last converted frame is never served")  # fmt: skip


# ---------------------------------------------------------------- 2. LeRobot's OpenCVCamera, fake VideoCapture
def _fake_cap_class():
    import numpy as np

    rng = np.random.default_rng(0)
    base = rng.integers(0, 256, (480, 640, 3), dtype=np.uint8)

    class FakeCap:
        """cv2.VideoCapture's interface with the V4L2 split, a frame counter in the pixels, real time. (Not a
        cv2.VideoCapture subclass: instances of one crashed in the garbage collector; _camera() makes LeRobot's
        is_connected accept it instead.)"""

        fake_capture = True

        def configure(self, period=0.01, backend="V4L2"):
            self.period, self.backend = period, backend
            self.t_next = time.perf_counter() + period
            self.count = 0  # frames dequeued
            self.held = None
            self.last = None
            self.busy = threading.Lock()  # grab / retrieve must never overlap
            self.overlaps = self.retrieves = self.wrong_frame = 0
            self.fail = 0
            self.opened = True
            return self

        def isOpened(self):  # noqa: N802
            return self.opened

        def getBackendName(self):  # noqa: N802
            return self.backend

        @staticmethod
        def raw(k: int):
            return base + np.uint8(k % 256)  # uint8 wrap-around: each frame number has its own pixels

        def grab(self):
            if not self.busy.acquire(blocking=False):
                self.overlaps += 1
                return False
            try:
                if self.fail > 0:
                    self.fail -= 1
                    return False
                dt = self.t_next - time.perf_counter()
                if dt > 0:
                    time.sleep(dt)
                self.count += 1
                self.held = self.count
                self.t_next += self.period
                if time.perf_counter() - self.t_next > self.period:
                    self.t_next = time.perf_counter() + self.period
                return True
            finally:
                self.busy.release()

        def retrieve(self, *a):
            if not self.busy.acquire(blocking=False):
                self.overlaps += 1
                return False, None
            try:
                if self.held is None:
                    return self.last is not None, None if self.last is None else self.last.copy()
                if self.held != self.count:
                    self.wrong_frame += 1
                self.retrieves += 1
                self.last, self.held = self.raw(self.held), None
                time.sleep(0.002)  # the decode
                return True, self.last.copy()
            finally:
                self.busy.release()

        def read(self, *a):
            if not self.grab():
                return False, None
            return self.retrieve()

        def release(self):
            self.opened = False

    return FakeCap


def _camera(fps=100, rotation=180, backend="V4L2"):
    from lerobot.cameras.opencv import OpenCVCameraConfig
    from lerobot.cameras.opencv.camera_opencv import OpenCVCamera

    if not getattr(OpenCVCamera, "_test_is_connected", False):  # LeRobot's wants a real cv2.VideoCapture
        real = OpenCVCamera.is_connected.fget
        OpenCVCamera.is_connected = property(
            lambda self: self.videocapture.isOpened() if getattr(self.videocapture, "fake_capture", False) else real(self))
        OpenCVCamera._test_is_connected = True
    w, h = (640, 480) if rotation in (0, 180) else (480, 640)
    cam = OpenCVCamera(OpenCVCameraConfig(index_or_path=0, fps=fps, width=w, height=h, rotation=rotation))
    cam.videocapture = _fake_cap_class()().configure(1.0 / fps, backend)
    return cam


def _ident(frame, post, cap, lo: int, hi: int):
    """The frame number whose LeRobot-post-processed pixels equal `frame` (None: no frame in lo..hi does)."""
    import numpy as np

    for k in range(hi, lo - 1, -1):
        if np.array_equal(frame, post(cap.raw(k))):
            return k
    return None


def test_lerobot_camera():
    import cv2
    import numpy as np
    from lerobot.cameras.opencv import camera_opencv as CO

    OC = CO.OpenCVCamera
    stock_post = OC._postprocess_image
    # LeRobot's own loop first (nothing installed): the reference for "which pixels"
    ref = _camera(rotation=90)
    ref._start_read_thread()
    time.sleep(0.15)
    f = ref.read_latest()
    k_ref = _ident(f, lambda r: stock_post(ref, r), ref.videocapture, 1, ref.videocapture.count)
    assert k_ref is not None and f.shape == (640, 480, 3), (k_ref, f.shape)
    assert ref.videocapture.retrieves == ref.videocapture.count  # LeRobot decodes every frame
    ref._stop_read_thread()

    gate = GC.DecodeGate()
    opt = GC.install_opencv(gate, "gated", key_of=lambda cam: f"cam{cam.config.rotation.value}")
    assert OC._read_loop._fpga_gated is opt
    try:
        # (a) no prediction: the gated loop decodes every frame; pixels = LeRobot's for the newest frame
        for rot in (180, 90):
            cam = _camera(rotation=rot)
            cap = cam.videocapture
            cam._start_read_thread()
            time.sleep(0.2)
            core = cam._fpga_gated
            assert core is not None and core.mode == "gated"
            for _ in range(20):
                n0 = cap.count
                f = cam.read_latest()
                k = _ident(f, lambda r, cam=cam: stock_post(cam, r), cap, max(1, n0 - 3), cap.count)
                assert k is not None and k >= n0 - 1, (k, n0)  # the newest, or the one before while it decodes
                time.sleep(0.004)
            assert f.shape == ((480, 640, 3) if rot == 180 else (640, 480, 3))
            s = core.stats()
            assert s["decodes_thread"] >= s["grabs"] - 1 and s["decodes_on_demand"] == 0, s
            assert cam.latest_frame is core.dec_frame  # LeRobot's field mirrors the decoded frame
            # async_read / read wait for a new frame and return the newest decoded
            n0 = cap.count
            f = cam.read()
            assert _ident(f, lambda r, cam=cam: stock_post(cam, r), cap, n0, cap.count + 1) is not None
            assert f"cam{rot}" in GC.cores() and GC.snapshot()[f"cam{rot}"]["grabs"] >= s["grabs"]
            cam._stop_read_thread()
            assert cam.thread is None and getattr(cam, "_fpga_gated", None) is None
            assert cap.overlaps == 0 and cap.wrong_frame == 0, (cap.overlaps, cap.wrong_frame)
        # (b) gate closed: nothing is decoded until a reader asks; concurrent readers; the newest frame each time
        gate.bind(lambda now: [])
        cam = _camera(rotation=180)
        cap = cam.videocapture
        cam._start_read_thread()
        time.sleep(0.2)
        core = cam._fpga_gated
        assert cap.retrieves == 0 and cap.count >= 10 and cam.latest_frame is None, (cap.retrieves, cap.count)
        errs: list = []
        seen: list = []

        def reader(n=40):
            last = 0
            try:
                for _ in range(n):
                    n0 = cap.count
                    f = cam.read_latest()
                    k = _ident(f, lambda r: stock_post(cam, r), cap, max(1, n0 - 2), cap.count)
                    if k is None or k < n0 or k < last:
                        errs.append((k, n0, last))
                    last = k or last
                    seen.append(k)
                    time.sleep(0.0037)
            except Exception as e:  # noqa: BLE001
                errs.append(repr(e))

        ths = [threading.Thread(target=reader) for _ in range(3)]
        for t in ths:
            t.start()
        for t in ths:
            t.join()
        assert not errs, errs[:5]
        s = core.stats()
        assert cap.overlaps == 0 and cap.wrong_frame == 0, (cap.overlaps, cap.wrong_frame)
        assert s["decodes_thread"] == 0 and s["decodes_on_demand"] == cap.retrieves <= len(seen), s
        assert s["demand_wait_ms_max"] < 1e3 * 0.01 + 15, s  # never a whole wait for the camera (10 ms period here)
        # (c) the gate opens: the thread decodes again, readers get cached frames
        gate.bind(lambda now: None)
        time.sleep(0.1)
        d0 = core.stats()["decodes_on_demand"]
        for _ in range(10):
            cam.read_latest()
            time.sleep(0.005)
        s = core.stats()
        assert s["decodes_thread"] >= 8 and s["decodes_on_demand"] - d0 <= 1, s
        # shutdown: LeRobot's stop returns quickly; afterwards LeRobot's own errors
        t0 = time.perf_counter()
        cam._stop_read_thread()
        assert time.perf_counter() - t0 < 0.5 and cam.thread is None
        try:
            cam.read_latest()
            raise AssertionError("read_latest worked without a read thread")
        except RuntimeError as e:
            assert "read thread is not running" in str(e), e
        # (d) another backend keeps LeRobot's loop
        cam = _camera(rotation=180, backend="MSMF")
        cam._start_read_thread()
        time.sleep(0.1)
        assert getattr(cam, "_fpga_gated", None) is None and cam.videocapture.retrieves >= cam.videocapture.count - 1
        assert cam.read_latest().shape == (480, 640, 3)
        cam._stop_read_thread()
        # (e) mode always = LeRobot's loop and read_latest
        GC.install_opencv(gate, "always")
        cam = _camera(rotation=180)
        cam._start_read_thread()
        time.sleep(0.1)
        assert getattr(cam, "_fpga_gated", None) is None and cam.read_latest().shape == (480, 640, 3)
        cam._stop_read_thread()
        GC.install_opencv(gate, "ondemand")
        cam = _camera(rotation=180)
        cam._start_read_thread()
        time.sleep(0.1)
        assert cam.videocapture.retrieves == 0
        f = cam.read_latest()
        assert cam.videocapture.retrieves == 1 and isinstance(f, np.ndarray) and f.dtype == np.uint8
        assert np.array_equal(f, cv2.rotate(cv2.cvtColor(cam.videocapture.last, cv2.COLOR_BGR2RGB), cv2.ROTATE_180))
        cam._stop_read_thread()
        print("ok LeRobot OpenCVCamera gated: LeRobot's pixels, every frame decoded without a prediction, on demand"
              f" with a closed gate ({len(seen)} concurrent reads, 0 overlapping grab/retrieve, on-demand wait max"
              f" {core.stats()['demand_wait_ms_max']} ms), shutdown, other backend, always, ondemand")  # fmt: skip
    finally:
        GC.uninstall_opencv()
        assert OC._read_loop is opt["stock"][0]


def test_failures_and_restart():
    from lerobot.cameras.opencv import camera_opencv as CO

    from fpga.board import client_guard as CG

    OC = CO.OpenCVCamera
    gate = GC.DecodeGate()
    opt = GC.install_opencv(gate, "gated")
    guard_orig = OC.read_latest
    hook = threading.excepthook
    died: list = []
    threading.excepthook = lambda a: died.append(a.exc_value)
    lg = logging.getLogger(CO.__name__)
    lvl = lg.level
    lg.setLevel(logging.ERROR)
    try:
        cam = _camera()
        cap = cam.videocapture
        cam._start_read_thread()
        time.sleep(0.1)
        cap.fail = 5  # LeRobot's policy: up to 10 failed reads in a row are logged, the loop goes on
        time.sleep(0.1)
        assert cam.thread.is_alive() and cap.fail == 0
        n0 = cap.count
        time.sleep(0.05)
        assert cap.count > n0 and cam.read_latest() is not None
        cap.fail = 10_000  # 11 in a row: LeRobot's loop raises and the thread ends
        cam.thread.join(2.0)
        assert not cam.thread.is_alive() and died and "exceeded maximum consecutive read failures" in str(died[-1])
        assert getattr(cam, "_fpga_gated", None) is None
        try:
            cam.read_latest()
            raise AssertionError("no error from a dead read thread")
        except RuntimeError as e:
            assert "read thread is not running" in str(e), e
        # client_guard G4 (fast_client --guard) wraps read_latest AFTER gated_cam: it restarts the gated thread
        cap.fail = 0
        st = CG.GuardStats()
        msgs: list = []
        assert CG.patch_camera_restart(st, log=msgs.append)
        try:
            cam.read_latest()
        except RuntimeError:
            pass
        t_end = time.time() + 3
        f = None
        while time.time() < t_end and f is None:
            time.sleep(0.05)
            try:
                f = cam.read_latest()
            except RuntimeError:
                pass
        assert f is not None and st.cam_restarts == 1 and cam.thread.is_alive(), (st.cam_restarts, msgs)
        assert cam._fpga_gated is not None and cam._fpga_gated.stats()["grabs"] > 0  # gated again, a fresh core
        cam._stop_read_thread()
        print("ok failed reads: LeRobot's policy (5 in a row survive, 11 end the thread); client_guard restarts the"
              " gated read thread")  # fmt: skip
    finally:
        threading.excepthook = hook
        lg.setLevel(lvl)
        OC.read_latest = guard_orig
        GC.uninstall_opencv()
        assert OC._read_loop is opt["stock"][0]


# ---------------------------------------------------------------- 3. the sender's prediction
def _fake_client(pacer, offgrid=None, queue=20):
    st = types.SimpleNamespace(pacer=pacer, last_call=None, offgrid=offgrid)
    q = types.SimpleNamespace(n=queue)
    q.qsize = lambda: q.n
    return types.SimpleNamespace(_fpga_obs_sender=st, action_queue=q), st, q


def test_predictor_paced():
    """The real ObsPacer driven by a simulated jit server (take every P, the chunk back P later), 30 Hz ticks and
    a 30 fps camera: each capture's frame (the newest one arrived) must have been decoded by the gate."""
    from fpga.board.fast_host import ObsPacer

    dt, P, WALL = 1 / 30, 0.77, 1.7e9
    pacer = ObsPacer(fps=30)
    cl, st, q = _fake_client(pacer)
    now = [0.0]
    pred = GC.SenderPredictor(cl, clock=lambda: now[0], wall=lambda: now[0] + WALL)
    gate = GC.DecodeGate(clock=lambda: now[0])
    gate.bind(pred)
    lead = dt + 0.012
    events = []  # (time, order, kind, payload)
    for i in range(int(60 / dt)):
        events.append((0.5 + i * 0.03365, 2, "tick", None))  # the client's measured tick (33.65 ms)
        events.append((0.5113 + i * dt, 1, "frame", None))
    takes = [1.0 + k * P for k in range(1, 75)]
    events += [(t, 0, "take", None) for t in takes]
    events.sort()
    sent: list[float] = []  # capture timestamps (wall) in the server's mailbox order
    arrivals: list = []
    frames: list[tuple[float, bool]] = []
    caps: list[tuple[float, str, bool]] = []
    i = 0
    while i < len(events) or arrivals:
        if arrivals and (i >= len(events) or arrivals[0][0] <= events[i][0]):
            t, ts = arrivals.pop(0)
            now[0] = t
            pacer.chunk(ts, t + WALL)
            continue
        t, _, kind, _ = events[i]
        i += 1
        now[0] = t
        if kind == "frame":
            frames.append((t, gate.is_open(t, lead)))
        elif kind == "take":
            if sent:
                arrivals.append((t + P, sent[-1]))  # the newest observation is taken; its chunk comes back P later
        else:
            st.last_call = t + WALL
            r = pacer.decide(t + WALL)
            if r is not None:
                pacer.sent(t + WALL, r, t + WALL)
                sent.append(t + WALL)
                newest = next((f for f in reversed(frames) if f[0] <= t), None)
                caps.append((t, r, newest is not None and newest[1]))
    late = [c for c in caps if 12.0 < c[0] < 55.0]  # locked (the simulated server stops at 58 s)
    kinds = {r for _, r, _ in late}
    assert kinds <= {"window", "background"} and "window" in kinds and "background" in kinds, kinds
    miss = [c for c in late if not c[2]]
    assert not miss, miss[:5]  # every predicted capture found its frame decoded
    fr = [f for f in frames if 12.0 < f[0] < 55.0]
    share = sum(1 for f in fr if f[1]) / len(fr)
    assert 0.25 < share < 0.65, share
    early = [f for f in frames if f[0] < 1.5]
    assert all(f[1] for f in early)  # learning: every frame decoded
    assert pred.reasons.get("learning", 0) > 0 and pred.reasons.get("paced", 0) > 0, pred.reasons
    # unpredictable states open the gate
    t = now[0] = 61.0
    st.last_call = t + WALL
    pacer.t_rx = t + WALL - 0.1
    assert pred(t) is not None
    q.n = 2
    assert pred(t) is None and pred.reasons["queue_low"] == 1  # a nearly empty queue: captures on every tick
    q.n = 20
    st.last_call = t + WALL - 0.2
    assert pred(t) is None and pred.reasons["send_gate"] >= 1  # LeRobot's send gate closed: reopening captures
    # (review) from 1.5 ticks without a call, not the sender's 2.5: after a 2-tick closure the capture comes 3
    # ticks after the last call, and its frame arrived up to a tick before that
    n_gate = pred.reasons["send_gate"]
    st.last_call = t + WALL - 1.6 * dt
    assert pred(t) is None and pred.reasons["send_gate"] == n_gate + 1
    st.last_call = t + WALL - 1.2 * dt
    assert pred(t) is not None and pred.reasons["send_gate"] == n_gate + 1  # a late tick alone does not open it
    st.last_call = t + WALL
    pacer.t_rx = t + WALL - 1.5 * P
    assert pred(t) is None and pred.reasons["fallback"] >= 1
    st.pacer = None
    assert pred(t) is None and pred.reasons["unpaced"] == 1
    cl._fpga_obs_sender = None
    assert pred(t) is None and pred.reasons["no_sender"] == 1
    print(f"ok predictor, paced sender: {len(late)} captures (window + background) all found their frame decoded;"
          f" {100 * share:.0f}% of the frames decoded; learning / fallback / low queue / closed send gate open the gate")  # fmt: skip


def test_predictor_offgrid():
    from fpga.board.fast_host import ObsPacer
    from fpga.board.offgrid_capture import OffGridPlanner

    dt, P = 1 / 30, 0.77
    pacer = ObsPacer(fps=30)
    pl = OffGridPlanner(pacer, fps=30)
    cl, st, q = _fake_client(pacer, offgrid=types.SimpleNamespace(planner=pl))
    now = [50.0]
    WALL = 1.7e9
    pred = GC.SenderPredictor(cl, clock=lambda: now[0], wall=lambda: now[0] + WALL)
    st.last_call = now[0] + WALL
    # not locked: the paced sender's prediction (here: still learning) applies
    assert pred(now[0]) is None and pred.reasons == {"learning": 1}
    # a locked planner (the state its hooks build up on a live client)
    with pl.lock:
        pl.rx = [50.0 - 3 * P, 50.0 - 2 * P, 50.0 - P, 50.0]
        pl.p_ema, pl.theta, pl.t_rx = P, -0.060, 50.0
        pl.s_hist.extend([0.016, 0.017, 0.016, 0.018])
        pl.g_hist.extend([0.002, 0.002, 0.003])
        pl.t_tick, pl.tick_p, pl.t_last_cap = 50.0, dt, 49.95
    now[0] = 50.01
    st.last_call = now[0] + WALL
    assert pl.locked(now[0])
    nxt = pl.next_capture(now[0])
    cur = dict(pl.cur)
    assert nxt is not None and nxt[1] == "offgrid1" and cur["c1"] < cur["c2"] < cur["T"]
    wins = pred(now[0])
    assert wins is not None and pred.reasons.get("offgrid") == 1

    def covered(t):
        return any(a <= t <= b for a, b in wins)

    cut = cur["c1"] - pl._g_med() - pl._s_hi() - pl.tick_eps
    for t in (cur["c1"], cur["c2"], cut, cut - pl.backup_ticks * dt + 1e-4, cur["c2"] + P, cur["c1"] + P):
        assert covered(t), (t - now[0], [(a - now[0], b - now[0]) for a, b in wins])
    assert covered(pl.t_last_cap + 1 / pacer.background_hz)  # the background capture
    assert not covered(cur["c2"] + 0.2) and not covered(cur["c2"] + 0.35)  # the quiet time after the burst
    # the burst is out: the next attempt's captures, one period later
    pl.captured("offgrid1", 1.0, cur["c1"], cur["c1"] + 0.002)
    pl.captured("offgrid", 2.0, cur["c2"], cur["c2"] + 0.002)
    assert pl.cur["stage"] == 2
    now[0] = cur["c2"] + 0.01
    st.last_call = now[0] + WALL
    pl.on_tick(now[0])
    wins = pred(now[0])
    assert wins is not None and covered(cur["c2"] + P) and covered(cur["c1"] + P) and not covered(cur["c2"] + 0.3)
    # the planner unlocks (3 misses): back to the paced sender's prediction
    with pl.lock:
        pl.theta = None
    assert pred(now[0]) is None and pred.reasons["learning"] == 2
    print("ok predictor, off-grid planner: windows cover the backup tick, offgrid1, offgrid, the next period and the"
          " background capture; quiet in between; unlocked -> the paced prediction")  # fmt: skip


def _locked_planner(now):
    """A locked OffGridPlanner + predictor factory (the state of test_predictor_offgrid)."""
    from fpga.board.fast_host import ObsPacer
    from fpga.board.offgrid_capture import OffGridPlanner

    dt, P, WALL = 1 / 30, 0.77, 1.7e9
    pacer = ObsPacer(fps=30, background_hz=1.0)
    pl = OffGridPlanner(pacer, fps=30)
    cl, st, q = _fake_client(pacer, offgrid=types.SimpleNamespace(planner=pl))
    with pl.lock:
        pl.rx = [50.0 - 3 * P, 50.0 - 2 * P, 50.0 - P, 50.0]
        pl.p_ema, pl.theta, pl.t_rx = P, -0.060, 50.0
        pl.s_hist.extend([0.016, 0.017, 0.016, 0.018])
        pl.g_hist.extend([0.002, 0.002, 0.003])
        pl.t_tick, pl.tick_p, pl.t_last_cap = 50.0, dt, 49.95
    now[0] = 50.01
    st.last_call = now[0] + WALL
    assert pl.locked(now[0])
    assert pl.next_capture(now[0])[1] == "offgrid1"

    def predictor(**kw):
        return GC.SenderPredictor(cl, clock=lambda: now[0], wall=lambda: now[0] + WALL, **kw)

    return pl, dict(pl.cur), predictor, q, dt, P, st


def test_predictor_options():
    """The opt-in knobs of 2026-11-24 (build/brief/l19/v2_stall_analysis.md): post_s (onboard_client
    --camera-gate-post-ms: the gate closes at the capture instead of 20 ms after it) and low_queue -1
    (--camera-queue-low -1: a low queue does not open the gate). The defaults give the windows of the deployed
    gated_cam.py, value for value; which frame a capture gets (GatedCore.read_newest) is untouched: only when the
    camera thread decodes changes."""
    from fpga.board import onboard_client as OC

    now = [50.0]
    pl, cur, predictor, q, dt, P, cl_st = _locked_planner(now)
    g, s_hi, eps = pl._g_med(), pl._s_hi(), pl.tick_eps
    cut = cur["c1"] - g - s_hi - eps
    shift = g + eps
    # defaults: unchanged values (the formulas of the deployed gated_cam.py, md5 2c584ada)
    d = predictor()
    w = d(now[0])
    assert d.post == 0.020 and d.pre == 0.005 and d.low_queue == 2
    assert abs(w[0][0] - (cut - pl.backup_ticks * dt - 2 * shift - 0.005)) < 1e-12, w
    assert abs(w[0][1] - (cur["c2"] + g + 0.020)) < 1e-12 and abs(w[1][0] - w[0][0] - P) < 1e-12, w
    # post_s 0: the same start, the window ends at the capture (frames arriving after it stay undecoded)
    w0 = predictor(post_s=0.0)(now[0])
    assert w0[0][0] == w[0][0] and abs(w0[0][1] - (cur["c2"] + g)) < 1e-12, (w0, w)
    assert any(a <= cur["c2"] <= b for a, b in w0) and not any(a <= cur["c2"] + g + 0.003 <= b for a, b in w0)
    gate = GC.DecodeGate(clock=lambda: now[0])
    gate.bind(predictor(post_s=0.0))
    lead = dt + 0.012

    def why(t):  # a frame arriving at t on the live client (its control loop ticked within the last 3 ticks)
        now[0] = t
        cl_st.last_call = t + 1.7e9
        with pl.lock:
            pl.t_tick = t - 0.4 * dt
        return gate.why(t, lead)

    assert why(cur["c1"] - lead) == "window"  # the frame that is the newest one at offgrid1
    assert why(cur["c2"] - 0.010) == "window" and why(cur["c2"] + g + 0.003) is None  # closed right after the capture
    now[0] = 50.01
    cl_st.last_call = now[0] + 1.7e9
    with pl.lock:
        pl.t_tick = 50.0
    # low_queue -1: an (almost) empty queue does not open the gate; the default (2) does
    q.n = 0
    p_never = predictor(low_queue=-1)
    assert p_never(now[0]) is not None and "queue_low" not in p_never.reasons
    assert predictor()(now[0]) is None
    q.n = 20
    # onboard_client: the flags, the defaults, the summary line
    a, _ = OC.own_args(["--mock", "--camera-load", "mjpg", "--camera-decode", "gated"])
    assert a.camera_gate_post_ms == 20.0 and a.camera_queue_low == 2
    assert any("gate open 20 ms after a predicted capture" in ln for ln in OC.summary_lines(a, None, None, None))
    a, _ = OC.own_args(["--mock", "--camera-load", "mjpg", "--camera-decode", "gated", "--camera-gate-post-ms", "3",
                        "--camera-queue-low", "-1"])  # fmt: skip
    assert a.camera_gate_post_ms == 3.0 and a.camera_queue_low == -1
    assert any("gate open 3 ms after a predicted capture" in ln for ln in OC.summary_lines(a, None, None, None))
    w3 = predictor(post_s=0.003)(now[0])
    assert abs(w3[0][1] - (cur["c2"] + g + 0.003)) < 1e-12 and w3[0][0] == w[0][0]
    lens = [round(1e3 * (x[0][1] - x[0][0]), 1) for x in (w, w3, w0)]
    print(f"ok predictor options: window per attempt default {lens[0]} ms, post 3: {lens[1]} ms, post 0: {lens[2]} ms"
          " (+ the camera's lead); low queue -1 keeps the gate shut; defaults unchanged")  # fmt: skip


# ---------------------------------------------------------------- 4. the emulated cameras
def test_emulated():
    import importlib.util

    import cv2

    from fpga.board import onboard_client as OC

    spec = importlib.util.spec_from_file_location("cam_load", REPO / "build/brief/l14/cam_load.py")
    cam_load = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(cam_load)
    for fmt in ("mjpg", "yuyv"):
        inputs = cam_load.make_inputs(str(OC.CAMERA_FRAMES), 4, fmt, "front", 85, 4.0, 0)
        nbytes = int(sum(u.size for u in inputs) / len(inputs))
        open_ = [False]
        gate = GC.DecodeGate()
        gate.bind(lambda now: None if open_[0] else [])
        frames: list = []
        cam = GC.GatedEmulatedCamera("camera1", fmt, inputs, 30, cv2.ROTATE_180, gate_=gate, mode="gated",
                                     on_frame=frames.append)  # fmt: skip
        cam.connect()
        t0 = time.perf_counter()
        time.sleep(1.0)
        s = cam.core.stats()
        dt = time.perf_counter() - t0
        assert 30 * dt * 0.75 <= cam.frames <= 30 * dt + 6, (cam.frames, dt)
        assert s["decodes"] == 0 == cam.dev.decodes, s  # gate closed: the driver copy only
        f = cam.read_latest()
        assert f.shape == (480, 640, 3) and cam.dev.decodes == 1  # on demand
        open_[0] = True
        time.sleep(0.5)
        s2 = cam.core.stats()
        assert s2["decodes_thread"] >= 10 and cam.read_latest().shape == (480, 640, 3), s2
        assert len(frames) == cam.frames
        # the thread ends on errors (LeRobot's 11 failures); read_latest restarts it
        real_grab = cam.core.grab
        cam.core.grab = lambda: False
        cam.thread.join(3.0)
        assert not cam.thread.is_alive()
        cam.core.grab = real_grab
        try:
            cam.read_latest()
            raise AssertionError("no error from the dead emulated read thread")
        except RuntimeError as e:
            assert "restarted 1x" in str(e), e
        time.sleep(0.3)
        assert cam.thread.is_alive() and cam.read_latest().shape == (480, 640, 3) and cam.restarts == 1
        cam.disconnect()
        assert not cam.thread.is_alive()
        print(f"ok emulated {fmt}: {nbytes} B per frame copied at {cam.frames / (dt + 0.8):.0f}+ fps, 0 decodes with the"
              f" gate closed, 1 on demand, decode {s2['decode_ms_mean']} ms mean in the gate; thread restart")  # fmt: skip
    # onboard_client: the option, the gated emulated cameras, the default unchanged
    a, _ = OC.own_args(["--mock", "--camera-load", "mjpg,yuyv", "--camera-decode", "gated"])
    assert a.camera_decode == "gated" and a.camera_grab_lead_ms == 4.0 and a.camera_decode_budget_ms == 12.0
    st = OC.OnboardStats()
    st.decode_snapshot = GC.snapshot
    cams = OC.emulated_cameras(a, st)
    assert all(isinstance(c, GC.GatedEmulatedCamera) for c in cams.values())
    a0 = st.sample()
    for c in cams.values():
        c.connect()
    time.sleep(0.6)
    shapes = {k: c.read_latest().shape for k, c in cams.items()}
    w = OC.OnboardStats.window(a0, st.sample())
    for c in cams.values():
        c.disconnect()
    assert shapes == {"camera1": (480, 640, 3), "camera2": (640, 480, 3)}, shapes
    assert all(w["cameras"][k]["fps"] > 20 and w["cameras"][k]["decodes"] >= 1 for k in cams), w["cameras"]
    line = OC.OnboardStats.line(w, {})
    assert "camera1" in line and "decoded" in line and "fps gap" in line, line
    assert "camera decode gated" in "\n".join(OC.summary_lines(a, None, None, None))
    a, _ = OC.own_args(["--mock", "--camera-load", "mjpg"])
    assert a.camera_decode == "always"
    cams = OC.emulated_cameras(a, None)
    assert all(type(c) is OC.EmulatedCamera for c in cams.values())  # the default: the existing emulation
    print(f"ok onboard_client --camera-decode: gated emulated cameras ({line[:120]}...), default always unchanged")


if __name__ == "__main__":
    test_newest_frame()
    test_gate_windows()
    test_gate_open_states()
    test_never_stale()
    test_previous_frame_rule()
    test_phase()
    test_device_errors()
    test_lerobot_camera()
    test_failures_and_restart()
    test_predictor_paced()
    test_predictor_offgrid()
    test_predictor_options()
    test_emulated()
    print("ALL OK")
