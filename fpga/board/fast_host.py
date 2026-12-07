"""--fast-host: less ARM host time per chunk in serve_policy_fpga.py, with the same action values.

Each change computes the same values bit for bit (build/brief/board/arm_cost.md section 3 has the
measurements; fast_host_check() and fpga/board/test_fast_host.py check them):

  1. postprocessor: one call on the [1, 50, 6] chunk instead of LeRobot's 50 calls on [1, 6] rows. The
     -12392 postprocessor is the MEAN_STD unnormalizer (x * std + mean, two element-wise ops) plus the device
     step, so the shape does not change any value. Board: 0.17 ms instead of 8.3 ms.
  2. patch quantizer: contract.quant_rows (numpy, one thread) as the same IEEE float32 ops in torch
     (intra-op threads) for the 2 x 256 x 768 patch rows: amax|x|, max(a, TINY) / 32767, 1.0 for a zero row,
     round-half-even(x / s), clamp +-32767, int16. Board: 3.7 ms instead of 7.2 ms.
  3. raw_observation_to_observation: LeRobot's bilinear "resize" of a uint8 HWC camera frame to the policy
     feature's own H x W is an exact identity; replaced by the HWC -> CHW uint8 copy it amounts to. Only for
     uint8 frames that already have the feature's size; anything else still goes through LeRobot's
     interpolate. Small: the transpose is most of interpolate's 1.3 ms per camera, so it saves 0.05-0.35 ms
     per camera (board, resize_robot_observation_image + prepare_image), not arm_cost.md's estimated 1.5 ms.
  4. reply wire format (only when the client says it decodes it): LeRobot pickles 50 TimedAction, each with
     its own torch row tensor (22.4 ms on the board, torch's per-tensor reduce). With a client that
     announced WIRE_VERSION (patch_client, fpga/board/laptop_client.ps1 -FastHost), the reply is the plain
     tuple (WIRE_TAG, timestamps, timesteps, [50, 6] tensor): one tensor, Python floats and ints (exact).
     The client rebuilds the same list of TimedAction (timestamp, timestep, a float32 [6] CPU row each)
     before LeRobot's queue / aggregation sees it. A client without the patch gets LeRobot's own format, and
     a patched client against a server without --fast-host gets that too (it passes non-tagged replies
     through), so mixing versions never breaks the link.
  5. client observation sender (patch_obs_sender, fast_client.py --obs-sender async|paced): LeRobot's control
     loop sends a full observation (two camera frames, ~1.84 MB pickled) synchronously on every tick while
     the queue is at or below chunk_size_threshold, ~55 MB/s, which saturates the SSH tunnel and stretches
     the 33 ms tick (56 ms measured on the board link). async: a sender thread behind a latest-only mailbox
     (the control loop never waits for gRPC); paced: also capture + send only around the server's predicted
     next take (learned from the observation timestamps the chunks carry), at a low background rate
     otherwise, at full rate whenever the server may be waiting. Every observation sent is LeRobot's own
     (same fields, must_go semantics, bytes); only which ones are sent changes. Nothing on the server.
     Opt-in on top of paced: fpga/board/offgrid_capture.py (enable_offgrid) lets the sender thread capture
     the observation itself between ticks, just in time for the predicted take (robot bus under one lock).
  T. transport (opt-in, separate flags: serve_policy_fpga.py --obs-socket PORT / --grpc-options PRESET, client
     patch_obs_socket / patch_client_channel, build/brief/ovh/fast_client_ovh.py): the observation bytes over
     a plain TCP stream into the server's own SendObservations (gRPC's per-byte CPU off both ends), and gRPC
     channel / server option presets. Same bytes into the same server code; build/brief/ovh/README.md.

Default (no --fast-host): nothing here is installed and the server runs LeRobot's code as before.

--fast-pre / --spec-pre (serve_policy_fpga.py; the code is in fpga/board/lazy_obs.py, section P / S there):
the pre-processing from the take to the list's submit with the same bytes in the arena (P1 one-pass camera
frame conversion, P2 tokenizer cache, P3 language-row cache, P4 one-copy im2col + in-place quantizer), and
the newest observation pre-processed in a background thread before the jit takes it (S). The only part here:
deliver_prepared / active_prepared below, which _predict_action_chunk uses for the taken observation.

The client side imports only pickle / torch / LeRobot (no FPGA code)."""

from __future__ import annotations

import pickle  # nosec - LeRobot's transport is pickle already (localhost / SSH tunnel only)
import threading
import time
from collections import deque

WIRE_TAG = "fpga-fast-reply"
WIRE_VERSION = 1
CLIENT_ATTR = "fpga_fast_reply"  # set on the client's RemotePolicyConfig: the wire versions it decodes
QUANT_MIN = 4096  # elements: smaller inputs (the 32-value state row) keep contract.quant_rows


# ---------------------------------------------------------------- 4. the reply (server encode, client decode)
class FastReply(list):
    """The server's list of TimedAction (LeRobot's own objects, for its logging and the jit scheduler) whose
    pickle is the compact tuple: pickle.dumps(reply) anywhere (GetActions, jit_schedule) sends it."""

    __slots__ = ("wire",)

    def __reduce_ex__(self, protocol):
        return (tuple, (self.wire,))


def encode_reply(timed_actions: list, actions) -> FastReply:
    """timed_actions: LeRobot's _time_action_chunk list; actions: the [n, 6] tensor its rows are views of."""
    r = FastReply(timed_actions)
    r.wire = (
        WIRE_TAG + f"/v{WIRE_VERSION}",
        [a.timestamp for a in timed_actions],
        [a.timestep for a in timed_actions],
        actions.contiguous(),
    )
    return r


def decode_reply(obj):
    """A tagged compact reply -> LeRobot's list of TimedAction; anything else unchanged."""
    if type(obj) is tuple and len(obj) == 4 and obj[0] == WIRE_TAG + f"/v{WIRE_VERSION}":
        from lerobot.async_inference.helpers import TimedAction

        _, ts, steps, acts = obj
        if acts.ndim != 2 or len(ts) != acts.shape[0] or len(steps) != acts.shape[0]:
            raise ValueError(f"malformed fast reply: {len(ts)} / {len(steps)} labels for {tuple(acts.shape)}")
        return [
            TimedAction(timestamp=t, timestep=s, action=a)
            for t, s, a in zip(ts, steps, acts.unbind(0), strict=True)
        ]
    return obj


class _ClientPickle:
    """robot_client's module-level `pickle`: loads decodes fast replies, everything else is pickle's own."""

    dumps = staticmethod(pickle.dumps)
    HIGHEST_PROTOCOL = pickle.HIGHEST_PROTOCOL

    @staticmethod
    def loads(data, *a, **kw):
        return decode_reply(pickle.loads(data, *a, **kw))  # nosec - same trust as LeRobot's client


def patch_client(rc=None) -> None:
    """LeRobot 0.6.2's robot_client module (in memory only): announce WIRE_VERSION in the policy
    instructions and decode the compact reply in receive_actions."""
    if rc is None:
        from lerobot.async_inference import robot_client as rc
    if getattr(rc, "_fpga_fast_reply", False):
        return
    init = rc.RobotClient.__init__

    def __init__(self, config):  # noqa: N807
        init(self, config)
        setattr(self.policy_config, CLIENT_ATTR, [WIRE_VERSION])

    rc.RobotClient.__init__ = __init__
    rc.pickle = _ClientPickle
    rc._fpga_fast_reply = True


# ---------------------------------------------------------------- 5. the observation sender (client)
class ObsMailbox:
    """Latest-only hand-off from the control loop to the sender thread, with must_go kept.

    Two slots: `must` (the newest must_go observation not sent yet) and `latest` (the newest other one, always
    newer than `must`). put() never blocks. A newer observation replaces an unsent one of its own kind; a
    must_go observation also replaces an unsent older plain one (it is newer and it must go). A plain
    observation never replaces a must_go one: it waits in `latest` and is sent right after it. get() returns
    `must` first, then `latest` (oldest first, so the server sees timestamps in order)."""

    def __init__(self):
        self.cv = threading.Condition()
        self.must = None
        self.latest = None
        self.closed = False
        self.puts = self.gets = self.replaced = 0

    def put(self, obs) -> None:
        with self.cv:
            self.puts += 1
            if obs.must_go:
                self.replaced += (self.must is not None) + (self.latest is not None)
                self.must, self.latest = obs, None
            else:
                self.replaced += self.latest is not None
                self.latest = obs
            self.cv.notify_all()

    def get(self, timeout: float | None = None):
        """The next observation to send, or None (timeout, or closed and empty)."""
        with self.cv:
            end = None if timeout is None else time.monotonic() + timeout
            while self.must is None and self.latest is None:
                if self.closed:
                    return None
                left = None if end is None else end - time.monotonic()
                if left is not None and left <= 0:
                    return None
                self.cv.wait(left)
            if self.must is not None:
                obs, self.must = self.must, None
            else:
                obs, self.latest = self.latest, None
            self.gets += 1
            return obs

    def close(self) -> None:
        with self.cv:
            self.closed = True
            self.cv.notify_all()


class ObsPacer:
    """When to capture + send an observation, learned from the chunks that come back (clock-free: every time is
    passed in, on the client's time.time() clock, the clock of TimedObservation.timestamp).

    Every chunk's first action carries the capture timestamp of the observation the server used (LeRobot's
    _time_action_chunk: t_0 + 0 * dt). Those "taken" timestamps are periodic (the FPGA period, jit schedule),
    so the next take is predicted as anchor + k * period. Observations are sent:
      - always: must_go, an empty action queue, the first call after the send gate (chunk_size_threshold)
        reopened, before two chunks came back (no period yet), and when no chunk came for fallback_periods
        periods (the server may be waiting): LeRobot's full rate;
      - at full rate in the window [next take - before_s, next take + after_s];
      - else at background_hz (0: none).
    The anchor is the taken timestamp, unless that observation was a background one (the take came before the
    window: the window was late); then the capture of the next observation sent after it is used, which moves
    the next window earlier. period = median of the last `history` differences between the arrival times of
    those chunks (robust to a stale take shifting its anchor)."""

    FULL = ("must_go", "queue_empty", "gate_reopened", "learning", "fallback", "window")

    def __init__(
        self,
        fps: float = 30.0,
        before_ticks: float = 4.0,
        after_ticks: float = 3.0,
        background_hz: float = 2.0,
        fallback_periods: float = 1.5,
        history: int = 6,
    ):
        dt = 1.0 / fps
        self.dt = dt
        self.before, self.after = before_ticks * dt, after_ticks * dt
        self.background_hz, self.fallback_periods, self.history = background_hz, fallback_periods, history
        self.lock = threading.Lock()
        self.anchors: list[float] = []
        self.rx: list[float] = []  # arrival times of the chunks of new takes (the period)
        self.sends: list[tuple[float, str]] = []  # (capture timestamp, reason), bounded
        self.t_rx: float | None = None  # last chunk arrival
        self.t_sent: float | None = None  # last capture handed to the sender
        self.reasons: dict[str, int] = {}
        self.taken_kind: dict[str, int] = {}

    def period(self) -> float | None:
        # From the chunk ARRIVAL spacing, not the anchor spacing: a taken observation can be stale (the take
        # came after the window, or a background one was taken), which shifts its anchor but not when the chunk
        # comes back (the server's take / FPGA rhythm). Anchor differences mix those shifts in, and after a step
        # in F the median of them did not re-lock for 20-55 s (review sim); arrival differences re-lock in
        # ~history / 2 chunks while the anchors pull the phase in by before/after ticks per chunk.
        a = self.rx
        if len(a) < 2:
            return None
        d = sorted(y - x for x, y in zip(a, a[1:]))
        return d[len(d) // 2]

    def next_take(self, now: float) -> float | None:
        """The predicted capture time of the next taken observation whose window has not passed yet."""
        p = self.period()
        if p is None or p <= 0:
            return None
        t = self.anchors[-1]
        k = max(1, -int((t + self.after - now) // p))  # smallest k >= 1 with t + k p + after >= now
        return t + k * p

    def decide(self, now: float, queue_empty: bool = False, must_go: bool = False, gate_reopened: bool = False):
        """Reason to send now (a string), or None to skip this tick."""
        with self.lock:
            if self.t_sent is not None and now < self.t_sent - 0.5:
                # time.time() stepped back (NTP / w32time): every anchor is in the "future", new takes would be
                # ignored as older and no window / background send would come until the clock caught up.
                # Forget the timing and learn again (full rate).
                self.anchors.clear()
                self.rx.clear()
                self.sends.clear()
                self.t_rx = self.t_sent = None
                self.reasons["clock_step"] = self.reasons.get("clock_step", 0) + 1
            if must_go:
                r = "must_go"
            elif queue_empty:
                r = "queue_empty"
            elif gate_reopened:
                r = "gate_reopened"
            elif self.period() is None:
                r = "learning"
            elif self.t_rx is None or now - self.t_rx > self.fallback_periods * self.period():
                r = "fallback"
            else:
                nt = self.next_take(now)
                if nt - self.before <= now <= nt + self.after:
                    r = "window"
                elif self.background_hz > 0 and (
                    self.t_sent is None or now - self.t_sent >= 1.0 / self.background_hz - 1e-6
                ):
                    r = "background"
                else:
                    r = None
            self.reasons[r or "skip"] = self.reasons.get(r or "skip", 0) + 1
            return r

    def sent(self, ts: float, reason: str, now: float | None = None) -> None:
        """An observation captured at ts (its TimedObservation timestamp) was handed to the sender."""
        with self.lock:
            self.t_sent = ts if now is None else now
            self.sends.append((ts, reason))
            del self.sends[:-256]

    def chunk(self, obs_ts: float, now: float) -> None:
        """A chunk arrived at now; obs_ts: the capture timestamp of the observation it was computed from."""
        with self.lock:
            self.t_rx = now
            if obs_ts > now:  # captured "after" it came back: from before a backward clock step, not an anchor
                return
            if self.anchors and obs_ts <= self.anchors[-1]:
                return
            self.rx.append(now)
            del self.rx[: -(self.history + 1)]
            kind = next((r for t, r in reversed(self.sends) if t == obs_ts), "unknown")
            self.taken_kind[kind] = self.taken_kind.get(kind, 0) + 1
            anchor = obs_ts
            if kind == "background":
                later = [t for t, _ in self.sends if t > obs_ts]
                if later:
                    anchor = min(later)
            if self.anchors and anchor <= self.anchors[-1]:
                return
            self.anchors.append(anchor)
            del self.anchors[: -(self.history + 1)]


class _SenderState:
    def __init__(self, pacer):
        self.mailbox = ObsMailbox()
        self.pacer = pacer
        self.thread: threading.Thread | None = None
        self.last_call: float | None = None
        self.captured = self.skipped = self.sent = self.failed = 0
        self.send_s = 0.0
        self.t_log = None
        self.offgrid = None  # offgrid_capture.OffGridSender (enable_offgrid; None: tick captures only)
        self.task = None  # the control loop's task string (the off-grid capture adds it as LeRobot does)
        self.caps = deque(maxlen=20000)  # (timestamp, perf_counter at capture end, reason): e2e measurements


def _sender_loop(self, st: _SenderState, log_every_s: float) -> None:
    while True:
        obs = st.mailbox.get(timeout=0.1) if st.offgrid is None else st.offgrid.next_obs()
        if obs is None:
            if st.mailbox.closed or not self.running:
                return
            continue
        t0 = time.perf_counter()
        try:
            ok = self.send_observation(obs)  # LeRobot's own: pickle.dumps(obs) + SendObservations
        except Exception as e:  # noqa: BLE001 - LeRobot's inline send is inside the control loop's catch-all
            if not self.running:  # "Client not running": shutting down
                return
            # anything else (pickle, a non-RpcError from grpc such as a closed channel's ValueError) must not
            # end the thread: the control loop would keep queueing into a mailbox nobody empties and the arm
            # would run dry with no error but a thread traceback. Log it, count it, go on (LeRobot's inline
            # send would also have logged it and gone on to the next tick).
            self.logger.error(f"Error in observation sender thread: {e!r}")
            ok = False
        t1 = time.perf_counter()
        st.send_s += t1 - t0
        st.sent += ok
        st.failed += not ok
        if st.offgrid is not None:
            st.offgrid.on_send(obs.get_timestamp(), t0, t1, ok)
        now = time.perf_counter()
        try:
            if st.t_log is None:
                st.t_log = now
            elif log_every_s and now - st.t_log >= log_every_s:
                self.logger.info("observation sender: " + sender_stats(self))
                st.t_log = now
        except Exception:  # noqa: BLE001 - stats are optional
            pass


def sender_stats(client) -> str:
    st = getattr(client, "_fpga_obs_sender", None)
    if st is None:
        return "off"
    p = st.pacer
    txt = (
        f"captured {st.captured}, skipped {st.skipped}, sent {st.sent}, failed {st.failed}, replaced unsent "
        f"{st.mailbox.replaced}, send {1e3 * st.send_s / max(1, st.sent + st.failed):.1f} ms each"
    )
    if p is not None:
        per = p.period()
        txt += (
            f"; pacer period {'?' if per is None else f'{1e3 * per:.0f} ms'}, reasons {p.reasons},"
            f" taken obs were {p.taken_kind}"
        )
    if st.offgrid is not None:
        txt += "; " + st.offgrid.stats_text()
    return txt


def patch_obs_sender(rc=None, paced: bool = True, log_every_s: float = 10.0, **pacer_kw) -> None:
    """LeRobot 0.6.2's robot_client (in memory only): control_loop_observation hands the observation to a
    background sender thread through an ObsMailbox instead of sending it inline, so the control loop never
    waits for gRPC; paced=True also skips captures the ObsPacer says the server will not use.

    What a sent observation contains is LeRobot's own: the same robot.get_observation() dict with "task",
    TimedObservation(timestamp=time.time() at capture, timestep=max(latest_action, 0)), must_go computed as
    LeRobot does after the capture (must_go event set and action queue empty) and the event cleared when a
    must_go observation is handed over (LeRobot: after its send); the sender calls LeRobot's send_observation.
    The control loop itself (its gate, action execution, sleep) is LeRobot's. Only which observations are
    sent changes: unsent ones are replaced by newer ones, never a must_go one by a plain one.
    pacer_kw: ObsPacer arguments (fps defaults to the client's config)."""
    if rc is None:
        from lerobot.async_inference import robot_client as rc
    if getattr(rc, "_fpga_obs_sender", None) is not None:
        rc._fpga_obs_sender = dict(paced=paced, log_every_s=log_every_s, pacer_kw=pacer_kw)
        return
    rc._fpga_obs_sender = dict(paced=paced, log_every_s=log_every_s, pacer_kw=pacer_kw)
    import time as _time

    RC = rc.RobotClient
    real_agg, real_stop = RC._aggregate_action_queues, RC.stop

    def _state(self) -> _SenderState:
        st = getattr(self, "_fpga_obs_sender", None)
        if st is None:
            opt = rc._fpga_obs_sender
            pacer = None
            if opt["paced"]:
                kw = dict(opt["pacer_kw"])
                kw.setdefault("fps", self.config.fps)
                pacer = ObsPacer(**kw)
            st = self._fpga_obs_sender = _SenderState(pacer)
            if pacer is not None and opt.get("offgrid") is not None:  # offgrid_capture.enable_offgrid
                st.offgrid = opt["offgrid"](self, st)
        if st.thread is None or not (st.thread.is_alive() or st.mailbox.closed):  # start / restart a dead one
            st.thread = threading.Thread(
                target=_sender_loop, args=(self, st, rc._fpga_obs_sender["log_every_s"]), name="obs-sender",
                daemon=True,
            )  # fmt: skip
            st.thread.start()
        return st

    def control_loop_observation(self, task: str, verbose: bool = False):
        try:
            st = _state(self)
            st.task = task
            if st.pacer is not None:
                now = _time.time()
                reopened = st.last_call is None or now - st.last_call > 2.5 * self.config.environment_dt
                st.last_call = now
                with self.action_queue_lock:
                    empty = self.action_queue.empty()
                    must = self.must_go.is_set() and empty
                if st.offgrid is None:
                    reason = st.pacer.decide(now, queue_empty=empty, must_go=must, gate_reopened=reopened)
                else:  # the pacer's own decision unless the off-grid planner is locked
                    reason = st.offgrid.tick_decide(now, empty, must, reopened)
                if reason is None:
                    st.skipped += 1
                    return None

            # ---- LeRobot 0.6.2's control_loop_observation from here, with send_observation -> mailbox.put
            start_time = time.perf_counter()

            raw_observation = self.robot.get_observation()
            raw_observation["task"] = task

            with self.latest_action_lock:
                latest_action = self.latest_action

            observation = rc.TimedObservation(
                timestamp=rc.time.time(),  # need time.time() to compare timestamps across client and server
                observation=raw_observation,
                timestep=max(latest_action, 0),
            )

            obs_capture_time = time.perf_counter() - start_time

            with self.action_queue_lock:
                observation.must_go = self.must_go.is_set() and self.action_queue.empty()
                current_queue_size = self.action_queue.qsize()

            st.captured += 1
            if st.pacer is not None:
                kind = "must_go" if observation.must_go else reason
                st.pacer.sent(observation.get_timestamp(), kind, now)
                st.caps.append((observation.get_timestamp(), start_time + obs_capture_time, kind))
                if st.offgrid is not None:
                    st.offgrid.on_capture(observation.get_timestamp(), kind, start_time, start_time + obs_capture_time)
            st.mailbox.put(observation)

            self.logger.debug(f"QUEUE SIZE: {current_queue_size} (Must go: {observation.must_go})")
            if observation.must_go:
                self.must_go.clear()

            if verbose:
                fps_metrics = self.fps_tracker.calculate_fps_metrics(observation.get_timestamp())
                self.logger.info(
                    f"Obs #{observation.get_timestep()} | "
                    f"Avg FPS: {fps_metrics['avg_fps']:.2f} | "
                    f"Target: {fps_metrics['target_fps']:.2f}"
                )
                self.logger.debug(
                    f"Ts={observation.get_timestamp():.6f} | Capturing observation took {obs_capture_time:.6f}s"
                )
            return raw_observation

        except Exception as e:
            self.logger.error(f"Error in observation sender: {e}")
            return None

    def _aggregate_action_queues(self, incoming_actions, aggregate_fn=None):
        st = getattr(self, "_fpga_obs_sender", None)
        if st is not None and st.pacer is not None and len(incoming_actions) > 0:
            st.pacer.chunk(incoming_actions[0].get_timestamp(), _time.time())
            if st.offgrid is not None:
                st.offgrid.on_chunk(incoming_actions[0].get_timestamp(), time.perf_counter())
        return real_agg(self, incoming_actions, aggregate_fn)

    def stop(self):
        st = getattr(self, "_fpga_obs_sender", None)
        if st is not None:
            st.mailbox.close()
            if st.thread is not None:
                st.thread.join(5)
            self.logger.info("observation sender: " + sender_stats(self))
        return real_stop(self)

    RC.control_loop_observation = control_loop_observation
    RC._aggregate_action_queues = _aggregate_action_queues
    RC.stop = stop


# ---------------------------------------------------------------- 2. the patch quantizer
def quant_rows_torch(x):
    """contract.quant_rows(x) (shift 0) over the last axis, in torch: (q int16, s float32 [..., rows]).
    The same IEEE float32 operations in the same order (see contract.quant_rows)."""
    import torch

    _kernels_path()
    import contract as K

    x = x.float()
    tiny = torch.tensor(float(K.TINY), dtype=torch.float32)
    qmax = torch.tensor(float(K.C.QMAX), dtype=torch.float32)
    a = x.abs().amax(dim=-1, keepdim=True)
    s = torch.maximum(a, tiny) / qmax
    s = torch.where(a == 0, torch.ones_like(s), s)
    q = torch.clamp(torch.round(x / s), -qmax, qmax).to(torch.int16)
    return q, s[..., 0]


def _kernels_path() -> None:
    import sys
    from pathlib import Path

    k = str(Path(__file__).resolve().parents[1] / "kernels")
    if k not in sys.path:
        sys.path.insert(0, k)


def _put_qin_fast(orig):
    import numpy as np
    import torch

    _kernels_path()
    import contract as K

    f32 = np.float32

    def _put_qin(self, c, a_slot, f_slot, x):  # build_smolvla.Program._put_qin, non-exact, big inputs
        if self.exact or x.numel() < QUANT_MIN:
            return orig(self, c, a_slot, f_slot, x)
        A, Fs = c.slot(a_slot), c.slot(f_slot)
        q, s = quant_rows_torch(x)
        for b in range(x.shape[0]):
            self.mem.view(A.addr + b * A.stride, x.shape[1:], (A.pitch, 2), torch.int16).copy_(q[b])
            sb = s[b].numpy()
            self.mem.write(
                Fs.addr + b * Fs.stride, np.concatenate([sb, np.ones(K.pad4(len(sb)) - len(sb), f32)]).tobytes()
            )

    _put_qin._fast_host = True
    return _put_qin


# ---------------------------------------------------------------- 3. the same-size resize
def _resize_fast(orig):
    def resize_robot_observation_image(image, resize_dims):
        import torch

        if (
            isinstance(image, torch.Tensor)
            and image.ndim == 3
            and image.dtype == torch.uint8
            and tuple(image.shape[:2]) == (resize_dims[1], resize_dims[2])
        ):
            # HWC -> CHW as a contiguous uint8 copy, like interpolate's output (a strided view would make
            # prepare_image's float conversion + .contiguous() ~0.5 ms slower per camera on the A53s)
            return image.permute(2, 0, 1).contiguous()
        return orig(image, resize_dims)

    resize_robot_observation_image._fast_host = True
    resize_robot_observation_image._orig = orig
    return resize_robot_observation_image


# ---------------------------------------------------------------- 1. the postprocessor (+ the reply)
# --spec-pre (lazy_obs.SpecPre): the job thread that took an observation gets its pre-processing here
# (deliver_prepared, from LazyObservation.load in the same thread); _predict_action_chunk uses it only for that
# very TimedObservation object, and marks it active while the policy runs (lazy_obs' prepare_images /
# prepare_state / _write_inputs hooks match it by tensor identity).
_TLS = threading.local()


def deliver_prepared(prep) -> None:
    _TLS.pending = prep


def active_prepared():
    return getattr(_TLS, "active", None)


def _take_pending(observation_t):
    p = getattr(_TLS, "pending", None)
    _TLS.pending = None
    return p if p is not None and getattr(p, "obs_t", None) is observation_t else None


def _predict_action_chunk(self, observation_t):
    """LeRobot 0.6.2's PolicyServer._predict_action_chunk with the postprocessor called once on the whole
    chunk (a batch of 1; other batch sizes keep the per-action loop), and the compact reply when the client
    announced it."""
    import torch
    from lerobot.async_inference import policy_server as ps

    if self.lerobot_features is None or self.preprocessor is None or self.postprocessor is None:
        raise RuntimeError(ps._POLICY_NOT_LOADED)

    prep = _take_pending(observation_t)  # --spec-pre: this observation's pre-processing, done before the take
    start_prepare = time.perf_counter()
    if prep is None:
        observation = ps.raw_observation_to_observation(
            observation_t.get_observation(),
            self.lerobot_features,
            self.policy_image_features,
        )
    else:
        observation = prep.observation  # the same two calls, made by the speculator on the same observation
    prepare_time = time.perf_counter() - start_prepare

    start_preprocess = time.perf_counter()
    if prep is None:
        lock = getattr(self, "_fpga_pre_lock", None)  # --spec-pre: its worker runs the same preprocessor object
        if lock is None:
            observation = self.preprocessor(observation)
        else:
            with lock:
                observation = self.preprocessor(observation)
    self.last_processed_obs = observation_t
    preprocessing_time = time.perf_counter() - start_preprocess

    start_inference = time.perf_counter()
    _TLS.active = prep
    try:
        action_tensor = self._get_action_chunk(observation)
    finally:
        _TLS.active = None
    inference_time = time.perf_counter() - start_inference
    self.logger.info(
        f"Preprocessing and inference took {inference_time:.4f}s, action shape: {action_tensor.shape}"
    )

    start_postprocess = time.perf_counter()
    b, chunk_size, _ = action_tensor.shape
    if b == 1:
        action_tensor = self.postprocessor(action_tensor).squeeze(0)
    else:  # LeRobot's loop
        action_tensor = torch.stack(
            [self.postprocessor(action_tensor[:, i, :]) for i in range(chunk_size)], dim=1
        ).squeeze(0)
    self.logger.debug(f"Postprocessed action shape: {action_tensor.shape}")

    action_tensor = action_tensor.detach().cpu().contiguous()

    action_chunk = self._time_action_chunk(
        observation_t.get_timestamp(), list(action_tensor), observation_t.get_timestep()
    )
    if getattr(self, "_fpga_fast_reply", False) and action_tensor.ndim == 2:
        action_chunk = encode_reply(action_chunk, action_tensor)
    postprocess_stops = time.perf_counter()
    postprocessing_time = postprocess_stops - start_postprocess

    self.logger.info(
        f"Observation {observation_t.get_timestep()} | "
        f"Total time: {1000 * (postprocess_stops - start_prepare):.2f}ms"
    )
    self.logger.debug(
        f"Observation {observation_t.get_timestep()} | "
        f"Prepare time: {1000 * prepare_time:.2f}ms | "
        f"Preprocessing time: {1000 * preprocessing_time:.2f}ms | "
        f"Inference time: {1000 * inference_time:.2f}ms | "
        f"Postprocessing time: {1000 * postprocessing_time:.2f}ms | "
        f"Total time: {1000 * (postprocess_stops - start_prepare):.2f}ms"
    )
    return action_chunk


def patch_server(ps=None, cmdlist=None, reply: bool = True) -> list[str]:
    """Install 1-4 on LeRobot's policy server classes (in memory only). cmdlist: the fpga.board.cmdlist
    module for 2 (None: not the list path). reply False: never send the compact reply (1-3 only).
    Returns what was installed."""
    if ps is None:
        from lerobot.async_inference import policy_server as ps
    from lerobot.async_inference import helpers

    done = []
    if not getattr(helpers.resize_robot_observation_image, "_fast_host", False):
        helpers.resize_robot_observation_image = _resize_fast(helpers.resize_robot_observation_image)
    done.append("same-size resize skipped")
    ps.PolicyServer._predict_action_chunk = _predict_action_chunk
    done.append("postprocessor once per chunk")
    if cmdlist is not None:
        if not getattr(cmdlist.ArenaProgram._put_qin, "_fast_host", False):
            cmdlist.ArenaProgram._put_qin = _put_qin_fast(cmdlist.ArenaProgram._put_qin)
        done.append("patch quantizer in torch")
    ps.PolicyServer._fpga_fast_reply = False
    if reply and not getattr(ps.PolicyServer, "_fpga_fast_reply_patched", False):
        orig = ps.PolicyServer.SendPolicyInstructions

        def SendPolicyInstructions(self, request, context):  # noqa: N802
            specs = pickle.loads(request.data)  # nosec (localhost-only server, same trust as LeRobot's)
            want = WIRE_VERSION in (getattr(specs, CLIENT_ATTR, None) or [])
            self._fpga_fast_reply = want
            self.logger.info(
                "reply format: "
                + ("compact (fast host, the client decodes it)" if want else "LeRobot's (the client did not ask)")
            )
            return orig(self, request, context)

        ps.PolicyServer.SendPolicyInstructions = SendPolicyInstructions
        ps.PolicyServer._fpga_fast_reply_patched = True
        done.append("compact reply when the client asks")
    return done


# ---------------------------------------------------------------- T. transport (opt-in, both sides)
# build/brief/ovh/README.md has the measurements. gRPC costs CPU per byte on both ends (laptop loopback:
# 10.8 ms per 1.84 MB observation through LeRobot's SendObservations vs 0.8 ms for the same bytes on a plain
# TCP socket; ~7 ms client + ~8 ms server CPU per observation), and on the board's A53 that cost is
# on the same core as the receive (--cpu-split .../0). Two opt-in levers, neither changes a byte:
#   a. --obs-socket: the observation bytes (LeRobot's own pickle.dumps(TimedObservation)) over a plain TCP
#      stream through the same SSH tunnel, handed on the server to its own SendObservations as a one-message
#      stream (the TRANSFER_END message gRPC would deliver for any observation under LeRobot's 2 MB chunk);
#      everything else (Ready, policy instructions, GetActions) stays on gRPC;
#   b. gRPC options presets (HTTP/2 windows / frame size / TCP read sizes on the server; retries, write
#      buffer on the client): transport settings only. None of them moved the laptop numbers; the board
#      benchmark (build/brief/ovh/grpc_bench.py) says whether any does on the A53.
OBS_SOCKET_MAGIC = b"FPGAOBS1"  # both directions once per connection: a wrong port fails at connect
OBS_SOCKET_MAX = 64 * 1024 * 1024  # bytes per observation (LeRobot's own limit is per 2 MB message)
_ACK, _NAK = b"k", b"e"
_MB = 1024 * 1024
_READ_CHUNK = [
    ("grpc.experimental.tcp_min_read_chunk_size", 256 * 1024),
    ("grpc.experimental.tcp_read_chunk_size", _MB),
    ("grpc.experimental.tcp_max_read_chunk_size", 4 * _MB),
]
GRPC_SERVER_PRESETS = {  # the same names and values as grpc_bench.SERVER_SETS (test_transport.py checks)
    "win4m": [("grpc.http2.lookahead_bytes", 4 * _MB)],
    "win4m_nobdp": [("grpc.http2.lookahead_bytes", 4 * _MB), ("grpc.http2.bdp_probe", 0)],
    "win8m_frame": [("grpc.http2.lookahead_bytes", 8 * _MB), ("grpc.http2.max_frame_size", 4 * _MB)],
    "frame": [("grpc.http2.max_frame_size", 4 * _MB)],
    "readchunk": list(_READ_CHUNK),
    "all": [("grpc.http2.lookahead_bytes", 8 * _MB), ("grpc.http2.max_frame_size", 4 * _MB), *_READ_CHUNK],
}
GRPC_CLIENT_PRESETS = {  # (enable_retries or None = LeRobot's True, extra options); grpc_bench.CLIENT_SETS
    "noretry": (False, []),
    "wbuf": (None, [("grpc.http2.write_buffer_size", 4 * _MB)]),
    "noretry_wbuf": (False, [("grpc.http2.write_buffer_size", 4 * _MB)]),
    "retrybuf": (None, [("grpc.per_rpc_retry_buffer_size", 4 * _MB)]),
    "bdp_off": (None, [("grpc.http2.bdp_probe", 0)]),
}


def grpc_options(spec: str, presets: dict) -> list:
    """A preset name, or a JSON list of [name, value] pairs: the grpc options list."""
    import json

    if spec in presets:
        p = presets[spec]
        return list(p[1] if isinstance(p, tuple) else p)
    try:
        opts = [(str(k), v) for k, v in json.loads(spec)]
    except (ValueError, TypeError) as e:
        raise ValueError(f"gRPC options {spec!r}: not a preset of {sorted(presets)} nor a JSON [[name, value]] list") from e
    if not all(isinstance(v, (int, str)) for _, v in opts):
        raise ValueError(f"gRPC options {spec!r}: values must be int or str")
    return opts


class _GrpcWithServerOptions:
    """policy_server's module-level `grpc`, with server() adding options (LeRobot's serve() passes none)."""

    def __init__(self, mod, options):
        self._mod, self._options = mod, list(options)

    def __getattr__(self, name):
        return getattr(self._mod, name)

    def server(self, *a, options=None, **kw):
        return self._mod.server(*a, options=[*(options or []), *self._options], **kw)


def patch_server_grpc_options(ps, options) -> None:
    """LeRobot 0.6.2's serve(): grpc.server(ThreadPoolExecutor(max_workers=4)) gets these options too."""
    ps.grpc = _GrpcWithServerOptions(getattr(ps.grpc, "_mod", ps.grpc), options)


def patch_client_channel(rc=None, spec: str | None = None) -> list:
    """LeRobot 0.6.2's robot_client channel (grpc_channel_options): a GRPC_CLIENT_PRESETS name (or a JSON
    list of extra options). Returns the extra options."""
    if rc is None:
        from lerobot.async_inference import robot_client as rc
    if spec in GRPC_CLIENT_PRESETS:
        retries, extra = GRPC_CLIENT_PRESETS[spec]
    else:
        retries, extra = None, grpc_options(spec, {})
    real = getattr(rc.grpc_channel_options, "_orig", rc.grpc_channel_options)

    def grpc_channel_options(*a, **kw):
        if retries is not None:
            kw["enable_retries"] = retries
        keys = {k for k, _ in extra}
        return [o for o in real(*a, **kw) if o[0] not in keys] + list(extra)

    grpc_channel_options._orig = real
    rc.grpc_channel_options = grpc_channel_options
    return list(extra) + ([("grpc.enable_retries", int(retries))] if retries is not None else [])


def _recv_exact(sock, n: int) -> bytes:
    """Exactly n bytes as one bytes object (MSG_WAITALL on a blocking socket: one allocation, no join; a
    socket with a timeout is non-blocking underneath, where Windows refuses MSG_WAITALL)."""
    if n == 0:
        return b""
    flags = getattr(_socket(), "MSG_WAITALL", 0) if sock.gettimeout() is None else 0
    data = sock.recv(n, flags)
    if len(data) == n:
        return data
    if not data:
        raise ConnectionError("observation socket closed")
    parts, got = [data], len(data)
    while got < n:
        d = sock.recv(n - got)
        if not d:
            raise ConnectionError("observation socket closed")
        parts.append(d)
        got += len(d)
    return b"".join(parts)


def _socket():
    import socket

    return socket


class ObsSocketUnavailable(ConnectionError):
    """Nothing serves --obs-socket at the address (refused, or the tunnel's far end has no listener)."""


class ObsSocketError(RuntimeError):
    """The server's SendObservations raised on this observation (gRPC would return an error status)."""


class ObsSocketClient:
    """One TCP connection: MAGIC both ways, then per observation [8-byte big-endian length][bytes] and one
    byte back once the server's SendObservations has returned (k) or raised (e), like the RPC's reply."""

    def __init__(self, address: str, timeout: float = 30.0):
        host, _, port = address.rpartition(":")
        self.addr = (host or "127.0.0.1", int(port))
        self.timeout = timeout
        self.sock = None
        self.lock = threading.Lock()
        self.down_until = 0.0
        self.sent = self.fallbacks = 0

    def _connect(self):
        socket = _socket()
        try:
            s = socket.create_connection(self.addr, timeout=min(5.0, self.timeout))
        except OSError as e:
            raise ObsSocketUnavailable(f"{self.addr[0]}:{self.addr[1]}: {e}") from e
        try:
            s.setsockopt(socket.IPPROTO_TCP, socket.TCP_NODELAY, 1)
            s.settimeout(self.timeout)
            s.sendall(OBS_SOCKET_MAGIC)
            if _recv_exact(s, len(OBS_SOCKET_MAGIC)) != OBS_SOCKET_MAGIC:
                raise ConnectionError("not an observation socket")
        except OSError as e:  # an SSH -L forward accepts, then closes when the board end has no listener
            s.close()
            raise ObsSocketUnavailable(f"{self.addr[0]}:{self.addr[1]}: no observation socket ({e})") from e
        self.sock = s

    def send(self, blob: bytes) -> None:
        import struct

        with self.lock:
            if self.sock is None:
                self._connect()
            try:
                self.sock.sendall(struct.pack(">Q", len(blob)))
                self.sock.sendall(blob)
                ack = _recv_exact(self.sock, 1)
            except BaseException:
                self.close()
                raise
            self.sent += 1
            if ack != _ACK:
                raise ObsSocketError("the policy server's SendObservations failed on this observation")

    def close(self) -> None:
        if self.sock is not None:
            try:
                self.sock.close()
            finally:
                self.sock = None


def patch_obs_socket(rc=None, address: str = "127.0.0.1:8081", fallback: bool = True, timeout: float = 30.0,
                     retry_s: float = 5.0):  # fmt: skip
    """LeRobot 0.6.2's RobotClient.send_observation (in memory only): the same checks, the same
    pickle.dumps(obs) bytes, sent over ObsSocketClient to serve_policy_fpga.py --obs-socket instead of
    SendObservations. If nothing serves the address (a server without --obs-socket, or no -L for the port)
    and fallback is on, LeRobot's gRPC send of the same bytes is used, and the socket is tried again after
    retry_s (5 s; build/brief/l15: shorter after a tunnel restart). Any other failure is LeRobot's: logged,
    False returned (the next call reconnects)."""
    if rc is None:
        from lerobot.async_inference import robot_client as rc
    rc._fpga_obs_socket = dict(address=address, fallback=fallback, timeout=timeout, retry_s=retry_s)
    if getattr(rc.RobotClient.send_observation, "_fpga_obs_socket", False):
        return
    from lerobot.transport import services_pb2
    from lerobot.transport.utils import send_bytes_in_chunks

    def _grpc_send(self, obs, observation_bytes) -> bool:  # LeRobot's send_observation after its pickle.dumps
        try:
            observation_iterator = send_bytes_in_chunks(
                observation_bytes, services_pb2.Observation, log_prefix="[CLIENT] Observation", silent=True
            )
            _ = self.stub.SendObservations(observation_iterator)
            self.logger.debug(f"Sent observation #{obs.get_timestep()} | ")
            return True
        except rc.grpc.RpcError as e:
            self.logger.error(f"Error sending observation #{obs.get_timestep()}: {e}")
            return False

    def send_observation(self, obs) -> bool:
        if not self.running:
            raise RuntimeError("Client not running. Run RobotClient.start() before sending observations.")
        if not isinstance(obs, rc.TimedObservation):
            raise ValueError("Input observation needs to be a TimedObservation!")
        opt = rc._fpga_obs_socket
        ch = getattr(self, "_fpga_obs_socket_client", None)
        if ch is None:
            ch = self._fpga_obs_socket_client = ObsSocketClient(opt["address"], opt["timeout"])
        start_time = time.perf_counter()
        observation_bytes = rc.pickle.dumps(obs)
        self.logger.debug(f"Observation serialization time: {time.perf_counter() - start_time:.6f}s")
        if opt["fallback"] and time.monotonic() < ch.down_until:
            ch.fallbacks += 1
            return _grpc_send(self, obs, observation_bytes)
        try:
            ch.send(observation_bytes)
            self.logger.debug(f"Sent observation #{obs.get_timestep()} | (observation socket)")
            return True
        except ObsSocketUnavailable as e:
            if not opt["fallback"]:
                self.logger.error(f"Error sending observation #{obs.get_timestep()}: {e}")
                return False
            if ch.down_until == 0.0 or ch.fallbacks % 100 == 0:
                retry = opt.get("retry_s", 5.0)
                self.logger.warning(f"observation socket unavailable ({e}); sending over gRPC, retry in {retry:g} s")
            ch.down_until = time.monotonic() + opt.get("retry_s", 5.0)
            ch.fallbacks += 1
            return _grpc_send(self, obs, observation_bytes)
        except (OSError, ObsSocketError) as e:
            self.logger.error(f"Error sending observation #{obs.get_timestep()}: {e!r}")
            return False

    send_observation._fpga_obs_socket = True
    rc.RobotClient.send_observation = send_observation


class _ObsItem:
    """What SendObservations reads of a received services_pb2.Observation (no protobuf copy of the data)."""

    __slots__ = ("transfer_state", "data")

    def __init__(self, transfer_state, data: bytes):
        self.transfer_state, self.data = transfer_state, data


class _ObsSocketContext:
    """The grpc.ServicerContext calls SendObservations makes (LeRobot's: peer())."""

    def __init__(self, peer: str):
        self._peer = peer

    def peer(self) -> str:
        return self._peer

    def is_active(self) -> bool:
        return True


def serve_obs_socket(server, host: str, port: int, end_state, max_bytes: int = OBS_SOCKET_MAX):
    """Listen on host:port (the policy server's own --host: localhost); each observation received is passed
    to server.SendObservations (whatever is installed: LeRobot's, --lazy-obs) as a one-message stream of
    TRANSFER_END with exactly the bytes the client sent. Returns the stats dict."""
    socket = _socket()
    import struct

    lst = socket.create_server((host, port))  # fails loudly at start-up if the port is taken
    stats = {"connections": 0, "received": 0, "failed": 0, "bytes": 0, "recv_s": 0.0, "handler_s": 0.0}

    def handle(conn, addr):
        peer = f"obs-socket:ipv4:{addr[0]}:{addr[1]}"
        try:
            conn.setsockopt(socket.IPPROTO_TCP, socket.TCP_NODELAY, 1)
            if _recv_exact(conn, len(OBS_SOCKET_MAGIC)) != OBS_SOCKET_MAGIC:
                return
            conn.sendall(OBS_SOCKET_MAGIC)
            while True:
                try:
                    (n,) = struct.unpack(">Q", _recv_exact(conn, 8))
                except ConnectionError:
                    return
                if not 0 < n <= max_bytes:
                    server.logger.error(f"observation socket {peer}: bad length {n}, closing")
                    return
                t0 = time.perf_counter()
                data = _recv_exact(conn, n)
                t1 = time.perf_counter()
                try:
                    server.SendObservations(iter((_ObsItem(end_state, data),)), _ObsSocketContext(peer))
                    ok = True
                except Exception as e:  # noqa: BLE001 - gRPC would turn it into an error status
                    server.logger.error(f"observation socket: SendObservations raised {e!r}")
                    ok = False
                stats["received"] += ok
                stats["failed"] += not ok
                stats["bytes"] += n
                stats["recv_s"] += t1 - t0
                stats["handler_s"] += time.perf_counter() - t1
                conn.sendall(_ACK if ok else _NAK)
        except OSError:
            return
        finally:
            conn.close()

    def accept():
        while True:
            try:
                conn, addr = lst.accept()
            except OSError as e:
                if lst.fileno() == -1:  # the listener was closed: stop
                    return
                # a transient accept error (ECONNABORTED: the tunnel's connection reset before the accept;
                # EMFILE) must not end the listener for good: every later client would fall back to gRPC
                stats["accept_errors"] = stats.get("accept_errors", 0) + 1
                if stats["accept_errors"] <= 5 or stats["accept_errors"] % 100 == 0:
                    server.logger.error(f"observation socket: accept failed ({e!r}); listening on")
                time.sleep(0.05)
                continue
            stats["connections"] += 1
            threading.Thread(target=handle, args=(conn, addr), name="obs-socket", daemon=True).start()

    threading.Thread(target=accept, name="obs-socket-accept", daemon=True).start()
    stats["listener"] = lst
    return stats


def patch_obs_socket_server(ps, host: str, port: int) -> None:
    """LeRobot 0.6.2's PolicyServer (in memory only): every PolicyServer also serves the observation socket
    (started in __init__, i.e. inside serve(), after --cpu-split's IO affinity is set)."""
    from lerobot.transport import services_pb2

    end = services_pb2.TransferState.TRANSFER_END
    init = getattr(ps.PolicyServer.__init__, "_orig", ps.PolicyServer.__init__)

    def __init__(self, *a, **kw):  # noqa: N807
        init(self, *a, **kw)
        self._fpga_obs_socket = serve_obs_socket(self, host, port, end)
        self.logger.info(f"observation socket on {host}:{port} (same bytes into SendObservations)")

    __init__._orig = init
    ps.PolicyServer.__init__ = __init__


def obs_socket_stats(server) -> str:
    st = getattr(server, "_fpga_obs_socket", None)
    if not st:
        return "off"
    n = max(1, st["received"] + st["failed"])
    return (f"connections {st['connections']}, received {st['received']}, failed {st['failed']},"
            f" recv {1e3 * st['recv_s'] / n:.1f} ms + SendObservations {1e3 * st['handler_s'] / n:.1f} ms each")  # fmt: skip


# ---------------------------------------------------------------- checks (selftest, tests)
def _edge_rows(torch, n=768):
    g = torch.Generator().manual_seed(1)
    rows = [
        torch.zeros(n),
        -torch.zeros(n),
        torch.full((n,), 3.7),
        torch.full((n,), -1e-31),  # below the 1e-30 floor
        torch.full((n,), 1e-30),
        torch.full((n,), 3.4e38),
        torch.randn(n, generator=g) * 1e-20,
        torch.randn(n, generator=g) * 1e20,
    ]
    t = torch.randn(n, generator=g)
    t[0] = 1.0  # rows whose quotients land on .5 ties: x = (k + 0.5) * s
    s = torch.tensor(1.0) / 32767.0
    t[1:] = (torch.randint(-32000, 32000, (n - 1,), generator=g).float() + 0.5) * s
    rows.append(t)
    return torch.stack(rows)


def check_quant(x=None) -> dict:
    """quant_rows_torch against contract.quant_rows, bit for bit (random, edge and tie rows; x if given)."""
    import numpy as np
    import torch

    _kernels_path()
    import contract as K

    g = torch.Generator().manual_seed(0)
    cases = [torch.randn(2, 256, 768, generator=g) * 0.7, torch.rand(2, 256, 768, generator=g) * 2 - 1,
             _edge_rows(torch).reshape(1, -1, 768)]  # fmt: skip
    if x is not None:
        cases.append(x.float())
    ok = True
    for c in cases:
        qt, st = quant_rows_torch(c)
        for b in range(c.shape[0]):
            qn, sn = K.quant_rows(c[b].numpy())
            ok = ok and np.array_equal(qn, qt[b].numpy()) and sn.tobytes() == st[b].numpy().tobytes()
    return {"cases": len(cases), "bit_equal": bool(ok)}


def check_resize() -> dict:
    """The fast resize against LeRobot's at the cameras' sizes (random uint8 frames, 0 and 255 included)."""
    import torch
    from lerobot.async_inference import helpers

    orig = helpers.resize_robot_observation_image
    orig = getattr(orig, "_orig", orig)
    fast = _resize_fast(orig)
    g = torch.Generator().manual_seed(0)
    ok = True
    for h, w in ((480, 640), (640, 480)):
        img = torch.randint(0, 256, (h, w, 3), generator=g, dtype=torch.int64).to(torch.uint8)
        img[0, 0], img[1, 1] = 0, 255
        a, b = orig(img, (3, h, w)), fast(img, (3, h, w))
        pa, pb = helpers.prepare_image(a), helpers.prepare_image(b)
        ok = ok and torch.equal(a, b) and a.dtype == b.dtype and torch.equal(pa, pb) and pa.stride() == pb.stride()
        ok = ok and pa.numpy().tobytes() == pb.numpy().tobytes()
    return {"bit_equal": bool(ok)}


def same_actions(a: list, b: list) -> bool:
    """Two lists of TimedAction: same timestamps, timesteps and action rows (bytes, dtype, shape, device)."""
    if len(a) != len(b):
        return False
    for x, y in zip(a, b, strict=True):
        ax, ay = x.get_action(), y.get_action()
        if (x.timestamp, x.timestep) != (y.timestamp, y.timestep) or type(x.timestamp) is not type(y.timestamp):
            return False
        if (ax.dtype, tuple(ax.shape), ax.device, ax.requires_grad) != (
            ay.dtype,
            tuple(ay.shape),
            ay.device,
            ay.requires_grad,
        ):
            return False
        if ax.numpy().tobytes() != ay.numpy().tobytes():
            return False
    return True


def check_reply() -> dict:
    """LeRobot's pickled reply vs the compact one, both decoded as the patched client does."""
    import torch
    from lerobot.async_inference.helpers import TimedAction

    g = torch.Generator().manual_seed(0)
    acts = torch.randn(50, 6, generator=g) * 40
    t0 = 1.7e9 + 0.123456
    stock = [TimedAction(timestamp=t0 + i * (1 / 30), timestep=777 + i, action=a) for i, a in enumerate(list(acts))]
    a = _ClientPickle.loads(pickle.dumps(stock))
    b = _ClientPickle.loads(pickle.dumps(encode_reply(stock, acts)))
    return {"bit_equal": same_actions(a, b), "bytes": [len(pickle.dumps(stock)), len(pickle.dumps(encode_reply(stock, acts)))]}


def fast_host_check(patches=None) -> dict:
    """All checks (selftest --fast-host): every one must be bit_equal."""
    out = {"quant": check_quant(patches), "resize": check_resize(), "reply": check_reply()}
    out["ok"] = all(v["bit_equal"] for v in out.values())
    return out
