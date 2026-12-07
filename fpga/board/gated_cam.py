"""Decode-gated cameras for the ONBOARD client (opt-in: onboard_client.py --camera-decode gated|ondemand).

Why: LeRobot 0.6.2's OpenCVCamera read thread calls videocapture.read() for EVERY frame (grab + decode + BGR->RGB
+ rotate; 60 frames/s for two cameras, ~0.8-1.0 A53 core for MJPG 640x480 on the KR260), while the paced /
off-grid observation sender captures only a few observations per chunk period. That ARM work (CPU + DDR traffic)
slows the FPGA chunk (build/brief/l14/measure.md: +39-57 ms per chunk, counted twice in D).

What changes (in memory only; nothing in LeRobot's files; default --camera-decode always = LeRobot's own loop):
  - the camera thread still DEQUEUES every frame: videocapture.grab() (OpenCV 4.13 cap_v4l.cpp grabFrame: the
    buffer held and not retrieved goes back to the driver with VIDIOC_QBUF, then VIDIOC_DQBUF of the next one;
    no decode, no copy), so the newest frame is always the one held and its arrival time is known;
  - videocapture.retrieve() (cap_v4l.cpp retrieveFrame: converts the buffer held: MJPG cv::imdecode, YUYV
    cv::cvtColor COLOR_YUV2BGR_YUYV; then VIDIOC_QBUF) + LeRobot's own _postprocess_image (size / channel
    checks, BGR->RGB, rotation) run only
      a. in the camera thread, right after the grab, for frames that arrive while the DecodeGate is open: from
         one frame period + a decode budget before a predicted capture until it (SenderPredictor: the paced
         sender's window / background captures, or the off-grid planner's backup / offgrid1 / offgrid captures),
         and for EVERY frame while no prediction is locked (start-up and warm-up, learning, fallback, an empty
         or nearly empty action queue = must_go / queue_empty captures, LeRobot's send gate closed, a sender
         without a pacer, any error in the predictor): that is LeRobot's own behaviour, frame for frame;
      b. on demand, in the thread that asks (read_latest), when the newest frame held is not decoded yet.
  - grab() + retrieve() of one frame is what videocapture.read() does (cv::VideoCapture::read), and the
    post-processing is LeRobot's method on the same camera object: a delivered frame has the same pixels,
    colour order and rotation as LeRobot's.

Which frame an observation gets (GatedCore.read_newest; LeRobot's read_latest = the newest frame whose decode
finished): the newest frame the camera has delivered, decoded: either already (gate open) or now (on demand).
Only while the camera thread is decoding the newest frame N and N-1 is decoded and not older than max_age (1.5
frame periods), N-1 is returned without waiting: that is LeRobot's own answer at that moment (N's decode has not
finished). A frame decoded before a newer one was grabbed is never returned. LeRobot's 500 ms max age (TimeoutError)
is kept, measured from the frame's arrival (grab) instead of the end of its decode. A frame gets ONE retrieve()
(the backend gives the buffer back in it and a second retrieve() returns its last converted frame, an older one):
if that decode fails, a capture that needs the frame raises once, and the next frame is fine.

One lock per camera (cap_lock) covers grab / retrieve and the decode that follows; the camera thread sleeps
OUTSIDE it until grab_lead (4 ms) before the next frame is due, so an on-demand reader waits for at most about
the grab lead + one decode, not a frame period (a reader that cannot get the lock within demand_timeout, 100 ms:
TimeoutError for that capture, as LeRobot's too-old frame; a stalled camera never blocks a reader for longer). If a grab returns without blocking (the frame was already
waiting: the thread was late), the thread re-synchronises by blocking in the next grab (frames queued in the
driver are drained one per call).

Only OpenCV's V4L2 backend is gated (getBackendName() == "V4L2": the grab / retrieve split above is that
backend's); a camera on another backend keeps LeRobot's loop, with a warning.

Not verified without a camera (2026-11-24): the real uvcvideo timing of grab() (how long VIDIOC_DQBUF blocks,
frame arrival jitter), the real decode times, and that the C920 / wrist camera deliver every frame while only
some are retrieved (the V4L2 API allows it: a dequeued buffer may be queued again unread).
build/brief/l19/gated_cam_vivid.py checks the grab / retrieve semantics on the kernel's vivid driver.

EmuDevice / GatedEmulatedCamera: the same GatedCore on a synthetic V4L2-like device, for onboard_client.py
--mock --camera-load (the driver-side copy of every frame stays; the decode is gated by the same gate).
build/brief/l19/gated_cam.md has the design notes, measurements and board commands."""

from __future__ import annotations

import threading
import time

MODES = ("always", "gated", "ondemand")
GATEABLE_BACKENDS = ("V4L2",)
def _wait_until(t: float, clock, stop_event=None, sleep=time.sleep) -> None:
    """Sleep until clock() >= t (or stop_event is set). More than 50 ms away: an Event wait (interruptible; its
    wake-up is up to a 15.6 ms timer tick late on Windows); the rest: ONE time.sleep (precise on Linux and on
    Windows with Python >= 3.11), so a camera thread wakes up once per wait. A stop is seen within 50 ms."""
    while True:
        left = t - clock()
        if left <= 0 or (stop_event is not None and stop_event.is_set()):
            return
        if stop_event is not None and left > 0.05:
            stop_event.wait(left - 0.04)
        else:
            sleep(left)


# ---------------------------------------------------------------- the gate
class DecodeGate:
    """Should a frame that arrives now be decoded by the camera thread?

    predict(now) -> a list of (t0, t1) intervals (this gate's clock) in which a capture may read the cameras, or
    None when no prediction is locked. The gate is open for a frame arriving at `now` when no predictor is bound,
    the predictor returns None or raises (fail-open: decode every frame, LeRobot's behaviour), or
    t0 - lead <= now <= t1 for an interval (lead: one frame period + the decode budget, from the camera)."""

    def __init__(self, clock=time.perf_counter):
        self.clock = clock
        self.lock = threading.Lock()
        self.predict = None
        self.manual: list[tuple[float, float]] = []
        self.n = {"unbound": 0, "unlocked": 0, "window": 0, "manual": 0, "error": 0, "closed": 0}
        self.last_error: str | None = None

    def bind(self, predict) -> None:
        self.predict = predict

    def unbind(self) -> None:
        self.predict = None

    def open_between(self, t0: float, t1: float) -> None:
        """An explicit capture interval (a sender that knows its next capture pushes it here)."""
        with self.lock:
            now = self.clock()
            self.manual = [w for w in self.manual if w[1] >= now - 1.0][-31:] + [(t0, t1)]

    def why(self, now: float, lead: float = 0.0) -> str | None:
        """The reason the gate is open for a frame arriving at now, or None (closed). No counting."""
        with self.lock:
            if any(a - lead <= now <= b for a, b in self.manual):
                return "manual"
        p = self.predict
        if p is None:
            return "unbound"
        try:
            wins = p(now)
        except Exception as e:  # noqa: BLE001 - a broken prediction must never starve the cameras: decode
            self.last_error = repr(e)
            return "error"
        if wins is None:
            return "unlocked"
        for a, b in wins:
            if a - lead <= now <= b:
                return "window"
        return None

    def is_open(self, now: float, lead: float = 0.0) -> bool:
        r = self.why(now, lead)
        with self.lock:
            self.n[r or "closed"] += 1
        return r is not None

    def stats(self) -> dict:
        with self.lock:
            out = {"frames": dict(self.n)}
        if self.last_error:
            out["last_error"] = self.last_error
        p = self.predict
        if p is not None and hasattr(p, "reasons"):
            out["predictor"] = dict(p.reasons)
        return out


_GATE = DecodeGate()
_CORES: dict[str, GatedCore] = {}


def gate() -> DecodeGate:
    """The process's gate (onboard_client binds the sender's predictor to it once the client exists)."""
    return _GATE


def register(key: str, core: GatedCore) -> None:
    _CORES[key] = core


def cores() -> dict:
    return dict(_CORES)


def snapshot() -> dict:
    """{camera: {grabs, decodes, demand}} counters (OnboardStats turns two of them into rates)."""
    out = {}
    for k, c in list(_CORES.items()):
        with c.lock:
            out[k] = {"grabs": c.n["grabs"], "decodes": c.n["decodes_thread"] + c.n["decodes_demand"],
                      "demand": c.n["decodes_demand"]}  # fmt: skip
    return out


def summary() -> dict:
    return {"gate": _GATE.stats(), "cameras": {k: c.stats() for k, c in list(_CORES.items())}}


# ---------------------------------------------------------------- the sender's prediction
class SenderPredictor:
    """When will the client capture an observation? Read-only view of fast_host's paced sender state
    (client._fpga_obs_sender: ObsPacer, and offgrid_capture.OffGridPlanner when it is locked), for DecodeGate.

    Returns capture intervals on `clock` (perf_counter), or None = not predictable now (the gate then stays
    open and every frame is decoded, as LeRobot does):
      no_sender / unpaced   the stock or async sender (a capture on every tick)
      send_gate             control_loop_observation was not called for gate_ticks (1.5) ticks (LeRobot's send gate
                            closed, the loop not running yet): a call after a 2.5-tick gap captures at once
                            ("gate_reopened"). 1.5, not the sender's 2.5: with 2.5 the frame a capture gets after a
                            2-tick closure (gap 3 ticks) was decoded only if it arrived in the last half tick
                            (review e2e, laptop, stub F 0.62 s, 40 s, a reopened capture per chunk: 23 + 22
                            on-demand decodes on the two cameras with 2.5, 0 + 0 with 1.5)
      queue_low             <= low_queue actions queued: an empty queue means a capture on every tick
                            (queue_empty / must_go)
      learning / fallback   the pacer has no period yet / no chunk for (almost) fallback_periods periods
      no_capture_yet        background captures are on and nothing was captured yet
    Paced (tick captures): every tick in [next take - before, next take + after] (this and the next period) and
    the background capture due 1 / background_hz after the last one. Off-grid, locked: the backup tick capture,
    offgrid1 and offgrid of the planner's current attempt (or the predicted next one), and its background
    capture. pre_s / post_s widen every interval (post covers the bus read that precedes the camera read in
    get_observation; onboard_client --camera-gate-post-ms: with a bus read of ~0 ms (the mock) the 20 ms default
    mostly decodes frames that arrive after the capture, while the server pre-processes that observation).
    low_queue -1 (--camera-queue-low -1): a low queue never opens the gate. Never changes the sender's state; a
    wrong prediction only costs an on-demand decode."""

    def __init__(self, client, clock=time.perf_counter, wall=time.time, low_queue: int = 2, pre_s: float = 0.005,
                 post_s: float = 0.020, gate_ticks: float = 1.5):  # fmt: skip
        self.client, self.clock, self.wall = client, clock, wall
        self.low_queue, self.pre, self.post, self.gate_ticks = low_queue, pre_s, post_s, gate_ticks
        self.reasons: dict[str, int] = {}

    def _note(self, why: str):
        self.reasons[why] = self.reasons.get(why, 0) + 1

    def __call__(self, now: float):
        st = getattr(self.client, "_fpga_obs_sender", None)
        if st is None:
            return self._note("no_sender")
        pacer = st.pacer
        if pacer is None:
            return self._note("unpaced")
        now_w = self.wall()
        dt = pacer.dt
        last = st.last_call
        if last is None or now_w - last > self.gate_ticks * dt:
            return self._note("send_gate")
        if self.client.action_queue.qsize() <= self.low_queue:
            return self._note("queue_low")
        og = getattr(st, "offgrid", None)
        if og is not None:
            wins = self._offgrid(og.planner, pacer, now)
            if wins is not None:
                self._note("offgrid")
                return wins
        return self._paced(pacer, now_w, now - now_w, dt)

    def _paced(self, pacer, now_w: float, off: float, dt: float):
        with pacer.lock:
            p = pacer.period()
            if p is None or p <= 0 or not pacer.anchors:
                return self._note("learning")
            if pacer.t_rx is None or now_w - pacer.t_rx > pacer.fallback_periods * p - (2 * dt + self.post):
                return self._note("fallback")
            nt = pacer.next_take(now_w)
            before, after, bg, t_sent = pacer.before, pacer.after, pacer.background_hz, pacer.t_sent
        wins = [(nt + k * p - before - self.pre, nt + k * p + after + self.post) for k in (0, 1)]
        if bg > 0:
            if t_sent is None:
                return self._note("no_capture_yet")
            due = t_sent + 1.0 / bg
            wins.append((due - self.pre, max(due, now_w) + dt + self.post))
        self._note("paced")
        return [(a + off, b + off) for a, b in wins]

    def _offgrid(self, pl, pacer, now: float):
        """The planner's captures (its own clock = perf_counter), or None when it is not locked (the paced
        sender's tick captures apply then). Mirrors OffGridPlanner._locked / _plan / _tick_reason, read-only."""
        with pl.lock:
            P, theta = pl.period(), pl.theta
            if (theta is None or P is None or P <= 0 or pl.t_rx is None or len(pl.s_hist) < 3 or pl.t_tick is None
                    or now - pl.t_tick > 3 * pl.dt
                    or now - pl.t_rx > pacer.fallback_periods * P - (2 * pl.dt + self.post)):  # fmt: skip
                return None
            s, g, s_hi, eps = pl._s_med(), pl._g_med(), pl._s_hi(), pl.tick_eps
            cur = pl.cur
            if cur is not None and cur["stage"] < 2:
                c1, c2 = cur["c1"], cur["c2"]
            else:
                if cur is not None:  # the burst is out: quiet until T + after, then the next attempt
                    T = cur["T"] + P
                elif pl.rx:
                    T = pl.rx[-1] + P + theta
                    for _ in range(64):
                        if T - pl.guard - s - g >= now - pl.late and (pl.last_T is None or T >= pl.last_T + P / 2):
                            break
                        T += P
                else:
                    return None
                c2 = T - pl.guard - s - g
                c1 = c2 - s_hi - g - eps if pl.burst == 2 else None
            first = c2 if c1 is None else min(c1, c2)
            cut = first - g - s_hi - eps  # the backup tick capture's send must end before `first`
            shift = g + eps  # _avoid may move each capture this much earlier (off the next tick's send_action)
            w0 = cut - pl.backup_ticks * pl.dt - 2 * shift - self.pre
            w1 = c2 + g + self.post
            wins = [(w0, w1), (w0 + P, w1 + P)]
            bg, t_last = pacer.background_hz, pl.t_last_cap
            if bg > 0:
                if t_last is None:
                    return None
                due = t_last + 1.0 / bg
                wins.append((due - self.pre, max(due, now) + pl.dt + self.post))
        return wins


# ---------------------------------------------------------------- one camera
class GatedCore:
    """One camera: grab every frame, decode the gated ones, decode the newest on demand.

    grab() -> bool         blocks until the next frame is dequeued (the one held and not retrieved is dropped)
    retrieve() -> (ok, x)  decodes the frame held by the last grab
    post(x) -> frame       the camera's post-processing (LeRobot's _postprocess_image)
    step() is the camera thread's loop body; read_newest() is read_latest. Device errors propagate out of
    step() (the caller keeps LeRobot's failure policy). mode: "gated" (the gate decides), "ondemand" (the thread
    never decodes), "always" (the thread decodes every frame)."""

    def __init__(self, name: str, grab, retrieve, post, gate: DecodeGate | None = None, mode: str = "gated",
                 fps: float = 30.0, clock=time.perf_counter, sleep=time.sleep, grab_lead_s: float = 0.004,
                 decode_budget_s: float = 0.012, max_age_periods: float = 1.5, min_block_s: float = 0.0003,
                 demand_timeout_s: float = 0.1, on_grab=None, on_decode=None):  # fmt: skip
        if mode not in MODES:
            raise ValueError(f"camera decode mode {mode!r}: one of {MODES}")
        self.name, self.grab, self.retrieve, self.post = name, grab, retrieve, post
        self.gate = gate if gate is not None else DecodeGate(clock)
        self.mode, self.clock, self.sleep = mode, clock, sleep
        self.nominal = 1.0 / float(fps or 30.0)
        self.grab_lead, self.decode_budget, self.min_block = grab_lead_s, decode_budget_s, min_block_s
        self.max_age_periods, self.demand_timeout = max_age_periods, demand_timeout_s
        self.on_grab, self.on_decode = on_grab, on_decode
        self.cap_lock = threading.Lock()  # grab / retrieve on the device + the decode after a retrieve
        self.lock = threading.Lock()  # the fields below
        self.grab_seq = 0  # frames dequeued so far (the newest one's number)
        self.grab_t: float | None = None  # when the newest one was dequeued
        self.dec_seq = 0  # the number of the decoded frame kept
        self.dec_frame = None
        self.dec_t: float | None = None  # when THAT frame was dequeued
        self.decoding = 0  # the frame number the camera thread is decoding (0: none)
        self.held_ok = False  # the device still holds the newest frame's buffer (False after a failed grab and
        # from the frame's one retrieve() on)
        # camera thread only: the phase of the stream
        self.due: float | None = None  # predicted arrival of the next frame (None: block in the next grab)
        self.period_ema: float | None = None
        self.last_arrival: float | None = None
        self.unblocked_run = 0
        self.decode_ema: float | None = None
        self.n = dict(grabs=0, grabs_unblocked=0, resyncs=0, gate_open=0, gate_closed=0, decodes_thread=0,
                      decodes_demand=0, served_cached=0, served_previous=0, served_demand=0, served_over_age=0,
                      too_old=0, demand_timeouts=0, lost_frames=0)  # fmt: skip
        self.acc = dict(decode_s=0.0, decode_max_s=0.0, demand_wait_s=0.0, demand_wait_max_s=0.0, demand_n=0,
                        served_age_s=0.0, served_age_max_s=0.0, grab_held_s=0.0, grab_held_max_s=0.0)  # fmt: skip
        self.t_start = clock()

    # ------------------------------------------------------------ timing
    def frame_period(self) -> float:
        p = self.period_ema or self.nominal
        return min(max(p, self.nominal), 4 * self.nominal)

    def lead(self) -> float:
        """How long before a capture the gate must open: a frame period (a frame arrives) + its decode."""
        return self.frame_period() + max(self.decode_budget, 1.5 * (self.decode_ema or 0.0))

    @property
    def max_age(self) -> float:
        return self.max_age_periods * self.frame_period()

    def _want(self, now: float) -> bool:
        if self.mode == "always":
            return True
        if self.mode == "ondemand":
            return False
        try:
            return self.gate.is_open(now, self.lead())
        except Exception:  # noqa: BLE001 - fail-open
            return True

    def _phase(self, due, t0: float, t1: float) -> None:
        """After a grab that started at t0 and returned at t1: when is the next frame due?"""
        if t1 - t0 >= self.min_block:  # it waited for the frame: t1 is the frame's arrival
            if self.last_arrival is not None:
                d = t1 - self.last_arrival
                if 0.5 * self.nominal < d < 4 * self.nominal:
                    self.period_ema = d if self.period_ema is None else 0.9 * self.period_ema + 0.1 * d
            self.last_arrival, self.unblocked_run = t1, 0
            self.due = t1 + self.frame_period()
            return
        self.n["grabs_unblocked"] += 1
        self.unblocked_run += 1
        self.last_arrival = None
        if (due is not None and self.unblocked_run <= 2 and t0 > due - self.grab_lead + 1e-3
                and t0 - due < self.nominal - 2 * self.grab_lead):  # fmt: skip
            # held up past the frame's arrival (a decode, an on-demand reader): it came about when predicted
            self.due = due + self.frame_period()
            return
        # the frame was waiting although the grab was on time, or more than a frame late (others may be queued):
        # out of phase. Block in the next grab (it drains one queued frame per call), at LeRobot's own timing
        if due is not None:
            self.n["resyncs"] += 1
        self.due = self.period_ema = None

    # ------------------------------------------------------------ the camera thread
    def step(self, stop_event=None) -> bool:
        """One frame: wait (outside the capture lock) until just before it is due, dequeue it, decode it if the
        gate is open. True if it was decoded."""
        due = self.due
        if due is not None and self.grab_lead > 0:
            _wait_until(due - self.grab_lead, self.clock, stop_event, self.sleep)
            if stop_event is not None and stop_event.is_set():
                return False
        with self.cap_lock:
            t0 = self.clock()
            try:
                ok = self.grab()
            except BaseException:
                ok = None
                raise
            finally:
                if not ok:  # cap_v4l.cpp grabFrame gives the held buffer back to the driver BEFORE it dequeues the
                    self.due = None  # next one: after a failed grab the newest frame's buffer is not ours any more
                    with self.lock:
                        self.held_ok = False
            t1 = self.clock()
            if not ok:
                raise RuntimeError(f"{self.name} read failed (status={ok}).")
            self._phase(due, t0, t1)
            want = self._want(t1)
            with self.lock:
                self.grab_seq += 1
                seq = self.grab_seq
                self.grab_t = t1
                self.held_ok = True
                self.decoding = seq if want else 0
                self.n["grabs"] += 1
                self.n["gate_open" if want else "gate_closed"] += 1
                self.acc["grab_held_s"] += t1 - t0
                self.acc["grab_held_max_s"] = max(self.acc["grab_held_max_s"], t1 - t0)
            if want:
                try:
                    self._decode(seq, t1, "decodes_thread")
                finally:
                    with self.lock:
                        self.decoding = 0
        if self.on_grab is not None:
            self.on_grab(t1)
        return want

    def _decode(self, seq: int, t_grab: float, key: str):
        """retrieve + post-process the frame held (cap_lock is held by the caller). ONE attempt per frame:
        retrieve() gives the buffer back whether or not the conversion works (cap_v4l.cpp retrieveFrame: QBUF,
        index -1), and a second retrieve() would return the backend's LAST CONVERTED frame, an older one, as if it
        were this one (review 2026-11-24: a failed decode followed by an on-demand read served a stale frame)."""
        t0 = self.clock()
        with self.lock:
            self.held_ok = False
        ok, raw = self.retrieve()
        if not ok or raw is None:
            raise RuntimeError(f"{self.name} read failed (status={ok}).")
        img = self.post(raw)
        t1 = self.clock()
        d = t1 - t0
        with self.lock:
            self.dec_frame, self.dec_seq, self.dec_t = img, seq, t_grab
            self.n[key] += 1
            self.acc["decode_s"] += d
            self.acc["decode_max_s"] = max(self.acc["decode_max_s"], d)
            self.decode_ema = d if self.decode_ema is None else 0.8 * self.decode_ema + 0.2 * d
        if self.on_decode is not None:
            self.on_decode(img, t1)
        return img

    # ------------------------------------------------------------ readers (any thread)
    def read_newest(self, max_age_ms: float | None = 500):
        """LeRobot's read_latest on the gated camera: the newest frame delivered by the camera, decoded."""
        now = self.clock()
        frame = None
        with self.lock:
            seq = self.grab_seq
            if seq == 0:
                raise RuntimeError(f"{self.name} has not captured any frames yet.")
            if self.dec_seq == seq:
                frame, t, how = self.dec_frame, self.dec_t, "served_cached"
            elif (self.decoding == seq and self.dec_seq == seq - 1 and self.dec_frame is not None
                  and now - self.dec_t <= self.max_age):  # fmt: skip
                frame, t, how = self.dec_frame, self.dec_t, "served_previous"  # LeRobot's answer at this moment
            elif max_age_ms is not None and 1e3 * (now - self.grab_t) > max_age_ms:
                # the camera stalled: the newest frame is too old whether decoded or not (LeRobot raises at once
                # too); never wait for the capture lock here (the thread sits in grab() until the camera returns)
                self.n["too_old"] += 1
                age = now - self.grab_t
                frame = TimeoutError
        if frame is TimeoutError:
            raise TimeoutError(f"{self.name} latest frame is too old: {1e3 * age:.1f} ms (max allowed: {max_age_ms} ms).")
        if frame is None:
            frame, t = self._on_demand(now)
            how = "served_demand"
            now = self.clock()
        age = now - t
        with self.lock:
            if max_age_ms is not None and 1e3 * age > max_age_ms:
                self.n["too_old"] += 1
            else:
                self.n[how] += 1
                self.acc["served_age_s"] += age
                self.acc["served_age_max_s"] = max(self.acc["served_age_max_s"], age)
                if age > self.max_age:
                    self.n["served_over_age"] += 1  # the camera itself was late (no newer frame existed)
        if max_age_ms is not None and 1e3 * age > max_age_ms:
            raise TimeoutError(f"{self.name} latest frame is too old: {1e3 * age:.1f} ms (max allowed: {max_age_ms} ms).")
        return frame

    def _on_demand(self, t_req: float):
        if not self.cap_lock.acquire(timeout=self.demand_timeout):
            with self.lock:
                self.n["demand_timeouts"] += 1
            raise TimeoutError(f"{self.name} on-demand decode: the capture was busy for"
                               f" {1e3 * self.demand_timeout:.0f} ms (no frame arriving?)")  # fmt: skip
        try:
            wait = self.clock() - t_req
            with self.lock:
                seq, t_grab = self.grab_seq, self.grab_t
                self.acc["demand_n"] += 1
                self.acc["demand_wait_s"] += wait
                self.acc["demand_wait_max_s"] = max(self.acc["demand_wait_max_s"], wait)
                if self.dec_seq == seq:  # decoded while this thread waited (the camera thread, another reader)
                    return self.dec_frame, self.dec_t
                if not self.held_ok:
                    self.n["lost_frames"] += 1
                    raise RuntimeError(f"{self.name} read failed: the newest frame was not decoded before a failed grab"
                                       " gave its buffer back to the driver, or its one decode failed")  # fmt: skip
            return self._decode(seq, t_grab, "decodes_demand"), t_grab
        finally:
            self.cap_lock.release()

    # ------------------------------------------------------------ stats
    def stats(self) -> dict:
        with self.lock:
            n, a = dict(self.n), dict(self.acc)
            secs = max(1e-9, self.clock() - self.t_start)
            dec_ema, per = self.decode_ema, self.frame_period()
        dec = n["decodes_thread"] + n["decodes_demand"]
        served = n["served_cached"] + n["served_previous"] + n["served_demand"]
        ms = lambda x: round(1e3 * x, 2)  # noqa: E731
        return {
            "mode": self.mode, "secs": round(secs, 1), "grabs": n["grabs"], "grabs_per_s": round(n["grabs"] / secs, 2),
            "decodes": dec, "decodes_per_s": round(dec / secs, 2),
            "decoded_share": round(dec / n["grabs"], 3) if n["grabs"] else None,
            "decodes_thread": n["decodes_thread"], "decodes_on_demand": n["decodes_demand"],
            "gate_open_frames": n["gate_open"], "gate_closed_frames": n["gate_closed"],
            "served": served, "served_cached": n["served_cached"], "served_previous": n["served_previous"],
            "served_on_demand": n["served_demand"], "served_over_max_age": n["served_over_age"],
            "too_old_errors": n["too_old"], "demand_timeouts": n["demand_timeouts"], "lost_frames": n["lost_frames"],
            "served_age_ms_mean": ms(a["served_age_s"] / served) if served else None,
            "served_age_ms_max": ms(a["served_age_max_s"]), "max_age_ms": ms(self.max_age_periods * per),
            "decode_ms_mean": ms(a["decode_s"] / dec) if dec else None, "decode_ms_max": ms(a["decode_max_s"]),
            "decode_ms_ema": None if dec_ema is None else ms(dec_ema),
            "demand_wait_ms_mean": ms(a["demand_wait_s"] / a["demand_n"]) if a["demand_n"] else None,
            "demand_wait_ms_max": ms(a["demand_wait_max_s"]),
            "grab_lock_held_ms_mean": ms(a["grab_held_s"] / n["grabs"]) if n["grabs"] else None,
            "grab_lock_held_ms_max": ms(a["grab_held_max_s"]),
            "grabs_unblocked": n["grabs_unblocked"], "resyncs": n["resyncs"], "frame_period_ms": ms(per),
        }  # fmt: skip


# ---------------------------------------------------------------- LeRobot's OpenCVCamera
def install_opencv(gate_: DecodeGate | None = None, mode: str = "gated", key_of=None, on_grab=None,
                   backends=GATEABLE_BACKENDS, **core_kw) -> dict:  # fmt: skip
    """LeRobot 0.6.2's OpenCVCamera (in memory only): _read_loop grabs every frame and decodes the gated ones
    (GatedCore.step, with LeRobot's own failure policy and messages), read_latest / async_read return the
    newest frame decoded (GatedCore.read_newest). Cameras whose thread is not gated (mode "always", another
    backend, before the thread started, after it died) go through LeRobot's own methods.
    key_of(cam) -> the camera's name in the stats; on_grab(cam, t) is called per frame dequeued.
    Install BEFORE onboard_client.patch_cameras and client_guard (they wrap these methods). Returns the options
    dict (calling again updates it)."""
    if mode not in MODES:
        raise ValueError(f"camera decode mode {mode!r}: one of {MODES}")
    from lerobot.cameras.opencv import camera_opencv as CO
    from lerobot.utils.errors import DeviceNotConnectedError

    OC = CO.OpenCVCamera
    opt = getattr(OC._read_loop, "_fpga_gated", None)
    new = dict(gate=gate_ if gate_ is not None else _GATE, mode=mode, key_of=key_of or str, on_grab=on_grab,
               backends=tuple(backends or ()), core_kw=dict(core_kw))  # fmt: skip
    if opt is not None:
        opt.update(new)
        return opt
    opt = new
    stock_loop, stock_latest, stock_async = OC._read_loop, OC.read_latest, OC.async_read

    def make_core(cam) -> GatedCore:
        def grab():
            vc = cam.videocapture
            if vc is None:
                raise DeviceNotConnectedError(f"{cam} videocapture is not initialized")
            return vc.grab()

        def retrieve():
            vc = cam.videocapture
            if vc is None:
                raise DeviceNotConnectedError(f"{cam} videocapture is not initialized")
            return vc.retrieve()

        def decoded(img, t):
            with cam.frame_lock:  # LeRobot's fields, for anything that still reads them
                cam.latest_frame = img
                cam.latest_timestamp = t

        def grabbed(t):
            cam.new_frame_event.set()
            f = opt["on_grab"]
            if f is not None:
                try:
                    f(cam, t)
                except Exception:  # noqa: BLE001 - statistics only
                    pass

        return GatedCore(str(cam), grab, retrieve, lambda raw: cam._postprocess_image(raw), gate=opt["gate"],
                         mode=opt["mode"], fps=cam.fps or 30.0, on_grab=grabbed, on_decode=decoded, **opt["core_kw"])  # fmt: skip

    def _read_loop(self):
        if opt["mode"] == "always":
            return stock_loop(self)
        try:
            backend = self.videocapture.getBackendName()
        except Exception as e:  # noqa: BLE001
            backend = f"unknown ({e!r})"
        if opt["backends"] and backend not in opt["backends"]:
            CO.logger.warning(f"{self}: camera decode {opt['mode']} needs OpenCV's {'/'.join(opt['backends'])} backend,"
                              f" this camera uses {backend}: every frame is decoded (LeRobot's own read loop)")  # fmt: skip
            return stock_loop(self)
        stop_event = self.stop_event
        if stop_event is None:
            raise RuntimeError(f"{self}: stop_event is not initialized before starting read loop.")
        core = make_core(self)
        try:
            register(opt["key_of"](self), core)
        except Exception:  # noqa: BLE001
            register(str(self), core)
        self._fpga_gated = core
        failure_count = 0
        try:
            while not stop_event.is_set():  # LeRobot's _read_loop, with core.step() for read + post-process
                try:
                    core.step(stop_event)
                    failure_count = 0
                except DeviceNotConnectedError:
                    break
                except Exception as e:
                    if failure_count <= 10:
                        failure_count += 1
                        CO.logger.warning(f"Error reading frame in background thread for {self}: {e}")
                    else:
                        raise RuntimeError(f"{self} exceeded maximum consecutive read failures.") from e
        finally:
            self._fpga_gated = None  # a dead / stopped thread: LeRobot's own read_latest answers (and errors)

    def read_latest(self, max_age_ms: int = 500):
        core = getattr(self, "_fpga_gated", None)
        if core is None:
            return stock_latest(self, max_age_ms)
        if not self.is_connected:
            raise DeviceNotConnectedError(f"{self.__class__.__name__} is not connected. Run `.connect()` first.")
        if self.thread is None or not self.thread.is_alive():
            raise RuntimeError(f"{self} read thread is not running.")
        return core.read_newest(max_age_ms)

    def async_read(self, timeout_ms: float = 200):
        core = getattr(self, "_fpga_gated", None)
        if core is None:
            return stock_async(self, timeout_ms)
        if not self.is_connected:
            raise DeviceNotConnectedError(f"{self.__class__.__name__} is not connected. Run `.connect()` first.")
        if self.thread is None or not self.thread.is_alive():
            raise RuntimeError(f"{self} read thread is not running.")
        t_end = time.perf_counter() + timeout_ms / 1000.0
        while True:
            if not self.new_frame_event.wait(timeout=max(0.0, t_end - time.perf_counter())):
                raise TimeoutError(
                    f"Timed out waiting for frame from camera {self} after {timeout_ms} ms. "
                    f"Read thread alive: {self.thread.is_alive()}."
                )
            try:
                frame = core.read_newest(None)
            except (RuntimeError, TimeoutError):
                # the newest frame was lost (its one decode failed, or a grab failed) or the capture was busy:
                # LeRobot's own async_read returns the newest frame whose decode finished; one bad frame must not
                # abort connect()'s warm-up loop. Nothing decoded yet (ondemand): wait for the next frame
                with self.frame_lock:
                    frame = self.latest_frame
            self.new_frame_event.clear()
            if frame is not None:
                return frame

    _read_loop._fpga_gated = opt
    opt["stock"] = (stock_loop, stock_latest, stock_async)
    OC._read_loop, OC.read_latest, OC.async_read = _read_loop, read_latest, async_read
    return opt


def uninstall_opencv() -> None:
    """Undo install_opencv (tests). Only when nothing wrapped the methods after it."""
    from lerobot.cameras.opencv import camera_opencv as CO

    OC = CO.OpenCVCamera
    opt = getattr(OC._read_loop, "_fpga_gated", None)
    if opt is not None:
        OC._read_loop, OC.read_latest, OC.async_read = opt["stock"]


# ---------------------------------------------------------------- the emulated cameras (--mock --camera-load)
class EmuDevice:
    """A synthetic capture device with the V4L2 backend's grab / retrieve split (cap_v4l.cpp, OpenCV 4.13):
    grab() waits for the next 1 / fps frame time and "dequeues" it: the driver-side copy of the frame's bytes
    (a ring of real-looking YUYV frames or JPEGs, build/brief/l14/cam_load.make_inputs) into the buffer held:
    the per-frame cost that stays without a decode; retrieve() decodes the buffer held (MJPG: cv2.imdecode,
    YUYV: cv2.cvtColor COLOR_YUV2BGR_YUYV, the backend's own calls) and returns a copy (its frame.copyTo);
    without a new grab it returns the last decoded frame again. A consumer more than a frame late loses frames
    (`late`), as a camera's driver drops them."""

    def __init__(self, fmt: str, inputs: list, fps: float, phase: float = 0.0, width: int = 640, height: int = 480,
                 clock=time.perf_counter, min_copy_bytes: int = 0):  # fmt: skip
        import numpy as np

        self.fmt, self.inputs, self.w, self.h, self.clock = fmt, inputs, width, height, clock
        self.period = 1.0 / fps
        self.vb2 = np.empty(max(u.size for u in inputs), np.uint8)
        # a camera's MJPG frame may be larger than the synthetic JPEG (its size is unknown until measured): the
        # driver-side copy moves at least min_copy_bytes per frame (the rest from a ring of other bytes)
        self.pad = max(0, min_copy_bytes - min(u.size for u in inputs))
        if self.pad:
            self.pad_src = np.random.default_rng(1).integers(0, 256, 4 * self.pad, dtype=np.uint8)
            self.pad_dst = np.empty(self.pad, np.uint8)
        self.copied = 0
        self.held: int | None = None
        self.frame = None
        self.t_next = clock() + phase * self.period
        self.n = self.late = self.decodes = 0
        self.closed = threading.Event()

    def grab(self) -> bool:
        import numpy as np

        _wait_until(self.t_next, self.clock, self.closed)
        if self.closed.is_set():
            return False
        u = self.inputs[self.n % len(self.inputs)]
        np.copyto(self.vb2[:u.size], u)  # the driver's copy into the V4L2 buffer
        self.copied += u.size
        if self.pad:
            k = (self.n % 4) * self.pad
            np.copyto(self.pad_dst, self.pad_src[k:k + self.pad])
            self.copied += self.pad
        self.held = u.size
        self.n += 1
        self.t_next += self.period
        now = self.clock()
        if now - self.t_next > self.period:  # more than a frame behind: re-phase (frames were dropped)
            self.late += 1
            self.t_next = now + self.period
        return True

    def retrieve(self):
        import cv2

        if self.held is None:
            return self.frame is not None, None if self.frame is None else self.frame.copy()
        src = self.vb2[: self.held]
        if self.fmt == "yuyv":
            bgr = cv2.cvtColor(src.reshape(self.h, self.w, 2), cv2.COLOR_YUV2BGR_YUYV)
        else:
            bgr = cv2.imdecode(src, cv2.IMREAD_COLOR)
        self.frame, self.held = bgr, None
        self.decodes += 1
        return True, bgr.copy()  # the backend's frame -> the array retrieve() returns

    def close(self) -> None:
        self.closed.set()


class GatedEmulatedCamera:
    """onboard_client.EmulatedCamera with the gated design: the same GatedCore as the real cameras on an
    EmuDevice. Per frame: the driver-side copy (always); decode + copy + LeRobot's BGR->RGB + rotate only when
    the gate is open (camera thread) or on demand (read_latest). A read thread that ended on errors is
    restarted by read_latest (at most once per 2 s)."""

    RESTART_MIN_S = 2.0

    def __init__(self, key: str, fmt: str, inputs: list, fps: float, rotation_code: int, gate_: DecodeGate | None = None,
                 mode: str = "gated", thread_init=None, on_frame=None, phase: float = 0.0, width: int = 640,
                 height: int = 480, min_copy_bytes: int = 0, **core_kw):  # fmt: skip
        import cv2

        self.key, self.fmt, self.fps = key, fmt, fps
        self.thread_init, self.on_frame = thread_init, on_frame
        self.dev = EmuDevice(fmt, inputs, fps, phase, width, height, min_copy_bytes=min_copy_bytes)

        def post(bgr):  # LeRobot's _postprocess_image (RGB colour mode + rotation)
            return cv2.rotate(cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB), rotation_code)

        self.core = GatedCore(f"emulated {key}", self.dev.grab, self.dev.retrieve, post,
                              gate=gate_ if gate_ is not None else _GATE, mode=mode, fps=fps,
                              on_grab=on_frame, **core_kw)  # fmt: skip
        register(key, self.core)
        self.stop_evt = threading.Event()
        self.thread: threading.Thread | None = None
        self.error: Exception | None = None
        self.restarts = 0
        self.t_restart = float("-inf")

    @property
    def frames(self) -> int:
        return self.core.n["grabs"]

    @property
    def late(self) -> int:
        return self.dev.late

    def _start(self) -> None:
        self.thread = threading.Thread(target=self._loop, name=f"{self.key}_emulated", daemon=True)
        self.thread.start()

    def connect(self, timeout_s: float = 5.0) -> None:
        self._start()
        t_end = time.perf_counter() + timeout_s
        while self.core.grab_seq == 0 and time.perf_counter() < t_end and self.thread.is_alive():
            time.sleep(0.01)
        if self.core.grab_seq == 0:
            raise RuntimeError(f"emulated {self.key} gave no frame within {timeout_s:g} s ({self.error!r})")

    def _loop(self) -> None:
        import cv2

        if self.thread_init is not None:
            self.thread_init()
        cv2.setNumThreads(1)  # as LeRobot's OpenCVCamera.connect
        failures = 0
        while not self.stop_evt.is_set():
            try:
                self.core.step(self.stop_evt)
                failures = 0
            except Exception as e:  # noqa: BLE001 - LeRobot's policy: 11 consecutive failures end the thread
                self.error = e
                failures += 1
                if failures > 10:
                    return

    def read_latest(self, max_age_ms: int = 500):
        th = self.thread
        if th is not None and not th.is_alive() and not self.stop_evt.is_set():
            now = time.monotonic()
            if now - self.t_restart >= self.RESTART_MIN_S:
                self.t_restart = now
                self.restarts += 1
                self._start()
            raise RuntimeError(f"emulated {self.key} read thread is not running ({self.error!r}); restarted"
                               f" {self.restarts}x")  # fmt: skip
        return self.core.read_newest(max_age_ms)

    def disconnect(self) -> None:
        self.stop_evt.set()
        self.dev.close()
        if self.thread is not None:
            self.thread.join(2.0)
