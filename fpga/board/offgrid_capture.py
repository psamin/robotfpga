"""Off-grid observation capture for fast_host's paced observation sender (client side, LeRobot 0.6.2, opt-in).

The paced sender (fast_host.patch_obs_sender, section 5) captures observations on the control loop's 33 ms
ticks only, so the observation the server takes waited for the take after it arrived (board, final11 + all
host fixes: "obs age at take" median 22.7 ms after a 21.6 ms send). enable_offgrid() lets the sender thread
capture the observation itself between ticks, timed so it arrives just before the server's next take:

    capture at  c2 = T - guard - send - capture,    T = rx_last + P + theta

  rx_last  when the last chunk of a new take came back (perf_counter of this process),
  P        the chunk period (median spacing of those arrivals, as fast_host.ObsPacer),
  theta    where the take sits relative to rx_last + P. On the jit schedule (k = 2) the next take comes a
           roughly fixed time before the previous chunk comes back (take = engine free - pre - margin; the
           chunk = engine free + post + reply), so theta is about -(pre + margin + post + reply), ~-60 ms.
           It is learned, never assumed: first from the tick observations the server took (each one arrived
           before its take, the next one sent after it did not: lower / upper bounds of theta; the start is the
           2nd largest lower bound), then by additive increase / decrease on whether the off-grid observation
           was the one taken (hit: theta += up, doubling up to up_max until the first miss or the learned upper
           bound; miss: theta -= down; up/down = 0.5/10 ms aims at ~5% misses: for "every chunk in time" the
           tail counts, not the mean; 3 misses in a row: unlock and learn again from tick captures).

Per take, when locked (burst=2, the default): one tick "backup" capture whose send ends before the burst, an
off-grid capture "offgrid1" one send earlier than the main one, the main off-grid capture "offgrid" at c2,
then no captures until T + after_ticks (only must_go / empty queue / gate reopened still go at once, as
fast_host's pacer), then background_hz. A miss of the main capture costs one send time (offgrid1 is taken),
not a tick. Not locked (no period, too few takes learned, a chunk overdue, no actions executing, too many
misses): the paced sender's own tick capture (fast_host.ObsPacer.decide), unchanged.

What an off-grid observation is: LeRobot's control_loop_observation at that moment, field for field:
robot.get_observation() + "task", TimedObservation(timestamp=time.time() after the capture, timestep =
max(latest_action, 0)), must_go = must_go event set and the action queue empty (under action_queue_lock), the
event cleared when a must_go observation is handed over, and only when LeRobot's gate is open
(_ready_to_send_observation). It goes through the same latest-only mailbox and LeRobot's send_observation.

Thread safety with the real SO-101 follower: so_follower.get_observation is a feetech sync_read on the serial
bus (+ camera read_latest, which has its own lock) and send_action writes the same bus (sync_write, and a
sync_read first when max_relative_target is set, as laptop_client.ps1 does). scservo_sdk is not thread safe:
txPacket checks and sets port.is_using without a lock (two threads -> COMM_PORT_BUSY -> ConnectionError in
sync_read) and clears the port's input before writing (a write during a read wipes the motors' replies). So
the robot's get_observation and send_action are wrapped with one re-entrant lock, and control_loop_action is
LeRobot's with that lock held from send_action to the latest_action update: an observation labelled timestep
t was read after action t was written and before action t + 1 was, exactly as on a tick. The control loop
waits for the lock only if an off-grid read is on the bus at its tick; the planner moves a capture that would
overlap the next tick's send_action to just before it (tick_avoid). The wait is measured (stats: action lock
wait) and is the only added jitter.

Everything is in memory; nothing here runs unless enable_offgrid() is called (e2e.py --obs-capture offgrid,
build/brief/ovh/fast_client_ovh.py --obs-capture offgrid). build/brief/l10/offgrid_capture.md has the
measurements."""

from __future__ import annotations

import math
import threading
import time
from collections import deque


class _NoLock:
    """lock_robot=False (tests only: shows what the lock prevents)."""

    def __enter__(self):
        return self

    def __exit__(self, *a):
        return False


def _median(xs):
    s = sorted(xs)
    return s[len(s) // 2] if s else None


def _hi(xs, q=0.9):
    s = sorted(xs)
    return s[min(len(s) - 1, int(math.ceil(q * (len(s) - 1))))] if s else None


def _ms(x):
    return None if x is None else round(1e3 * x, 2)


class OffGridPlanner:
    """When to capture off grid, and what the tick path may capture meanwhile. Clock-free: every time is a
    perf_counter value passed in (capture timestamps are used only as keys: on Windows time.time() can step
    by 0.3-10 ms, measured, too coarse to schedule with). pacer: the client's fast_host.ObsPacer (its
    background_hz, fallback_periods). Thread safe (one lock)."""

    def __init__(
        self,
        pacer,
        fps: float = 30.0,
        guard_ms: float = 2.0,
        burst: int = 2,
        backup_ticks: int = 1,
        after_ticks: float = 2.0,
        init_n: int = 4,
        up_ms: float = 0.5,
        up_max_ms: float = 4.0,
        down_ms: float = 10.0,
        restart_hits: int = 20,
        max_misses: int = 3,
        history: int = 6,
        tick_avoid: bool = True,
        tick_eps_ms: float = 1.0,
        late_ms: float = 2.0,
        p_alpha: float = 0.3,
    ):
        if burst not in (1, 2):
            raise ValueError("burst must be 1 or 2")
        self.pacer = pacer
        self.p_alpha = p_alpha
        self.p_ema = None
        self.dt = 1.0 / fps
        self.guard = guard_ms / 1e3
        self.burst, self.backup_ticks, self.after = burst, backup_ticks, after_ticks / fps
        # >= 2: _bracket takes the 2nd largest lower bound (an IndexError there, in on_chunk, would end LeRobot's
        # receiver thread, which catches only grpc.RpcError)
        self.init_n, self.history = max(2, init_n), history
        self.up0, self.up_max, self.down = up_ms / 1e3, up_max_ms / 1e3, down_ms / 1e3
        self.restart_hits, self.max_misses = restart_hits, max_misses
        self.tick_avoid, self.tick_eps, self.late = tick_avoid, tick_eps_ms / 1e3, late_ms / 1e3
        self.lock = threading.Lock()
        self.rx: list[float] = []  # arrivals of chunks of new takes
        self.t_rx = None  # last chunk arrival (any)
        self.last_taken = None
        self.recs: deque = deque(maxlen=256)  # captures: dict(ts, kind, c0, c1, t0, t1)
        self.theta = None
        self.hi = None  # upper bound of theta from the tick brackets (slow start stops below it)
        self.init_vals: deque = deque(maxlen=8)  # (lower, upper or None) bounds of theta
        self.ss, self.up, self.hit_run, self.consec_miss = True, self.up0, 0, 0
        self.seq = 0  # attempts made
        self.decrease_seq = 0  # attempts made when theta was last decreased
        self.cur = None  # the attempt being planned / made
        self.pending: list[dict] = []  # made, waiting for the chunk that tells which observation was taken
        self.last_T = None
        self.t_last_cap = None
        self.s_hist: deque = deque(maxlen=16)
        self.g_hist: deque = deque(maxlen=16)
        self.a_hist: deque = deque(maxlen=32)
        self.t_tick = None
        self.tick_p = None
        self.was_locked = False
        self.n = dict(attempts=0, hit=0, early=0, ambiguous=0, miss_og1=0, miss_older=0, miss_timeout=0,
                      stale_misses=0, inits=0, unlocks=0, locks=0, tick_shifts=0, skip_gate=0, skip_other=0,
                      abandoned=0, period_resets=0, wide_brackets=0)  # fmt: skip
        self.reasons: dict[str, int] = {}
        self.log: deque = deque(maxlen=4096)  # (event, perf time, value) for diagnostics / tests

    # ------------------------------------------------------------ measurements in
    def period(self):
        """The chunk period: an EMA (p_alpha) of the arrival spacing once there is one, else the median spacing.
        The jit server times its take with an EMA of the same weight of the measured F (jit_schedule
        DEFAULT_ALPHA = 0.3) and back-to-back lists arrive F apart, so this EMA moves with the server's own
        estimate and its jitter cancels out of rx_last + P + theta (a median of 6 does not: fake-clock sim,
        F +- 10 ms)."""
        if self.p_ema is not None:
            return self.p_ema
        a = self.rx
        if len(a) < 2:
            return None
        return _median([y - x for x, y in zip(a, a[1:])])

    def on_tick(self, t: float) -> None:
        """The control loop's tick started (control_loop_action, just before send_action)."""
        with self.lock:
            if self.t_tick is not None and 0.5 * self.dt < t - self.t_tick < 1.5 * self.dt:
                d = t - self.t_tick
                self.tick_p = d if self.tick_p is None else 0.8 * self.tick_p + 0.2 * d
            self.t_tick = t

    def on_action(self, dur: float) -> None:
        """robot.send_action took dur (the bus write the off-grid read must not overlap)."""
        with self.lock:
            self.a_hist.append(dur)

    def _record(self, ts, kind, c0, c1):
        self.recs.append(dict(ts=ts, kind=kind, c0=c0, c1=c1, t0=None, t1=None))
        self.g_hist.append(c1 - c0)
        self.t_last_cap = c1

    def on_capture(self, ts, kind: str, c0: float, c1: float) -> None:
        """A tick capture (the paced path) was handed to the sender: capture ran c0..c1."""
        with self.lock:
            self._record(ts, kind, c0, c1)

    def on_send(self, ts, t0: float, t1: float, ok: bool) -> None:
        """The sender sent the observation captured at ts (LeRobot timestamp) from t0 to t1."""
        with self.lock:
            for r in reversed(self.recs):
                if r["ts"] == ts and r["t0"] is None:
                    r["t0"], r["t1"] = t0, t1
                    break
            if ok:
                self.s_hist.append(t1 - t0)
            for a in [self.cur, *self.pending[-2:]]:
                if a is None:
                    continue
                if a["ts2"] == ts and a["A2"] is None:
                    a["A2"] = t1
                elif a["ts1"] == ts and a["A1"] is None:
                    a["A1"] = t1

    def on_chunk(self, obs_ts, now: float) -> None:
        """A chunk came back at now; obs_ts: the capture timestamp of the observation it was computed from."""
        with self.lock:
            self.t_rx = now
            if self.last_taken is not None and obs_ts <= self.last_taken:
                return
            self.last_taken = obs_ts
            P = self.period()
            i = next((k for k in range(len(self.recs) - 1, -1, -1) if self.recs[k]["ts"] == obs_ts), None)
            rec = None if i is None else self.recs[i]
            if P is not None:
                self._resolve(obs_ts, rec, now, P)
                if self.theta is None and rec is not None and rec["kind"] in ("window", "backup") and rec["t1"]:
                    self._bracket(i, rec, now, P)
            if self.rx and self.p_alpha > 0:
                # gated by, and re-seeded from, the median of the recent spacings: an EMA gated by itself once
                # latched onto 2 P from a skipped chunk at start-up and rejected every true spacing after it
                # (e2e, 2026-11-23: P 1675 ms for 745 ms)
                d = now - self.rx[-1]
                diffs = [y - x for x, y in zip(self.rx, self.rx[1:])] + [d]
                med = _median(diffs)
                if len(diffs) >= 3 and (self.p_ema is None or abs(self.p_ema - med) > 0.2 * med):
                    if self.p_ema is not None:  # theta and its bounds were relative to the old period: relearn
                        self.n["period_resets"] += 1
                        self.theta = self.hi = None
                        self.init_vals.clear()
                        self.cur = None
                        self.pending.clear()
                    self.p_ema = med
                elif self.p_ema is not None and 0.5 * med < d < 1.5 * med:  # not across a stall / a skipped chunk
                    self.p_ema = (1 - self.p_alpha) * self.p_ema + self.p_alpha * d
            self.rx.append(now)
            del self.rx[: -(self.history + 1)]

    def _bracket(self, i, rec, now, P):
        """A tick observation was taken: its arrival is a lower bound of the take, the arrival of the next
        observation sent after it an upper bound (it came too late). Relative to rx_ref + P, rx_ref = the last
        chunk arrival before it (the one a plan for that take would have used)."""
        refs = [r for r in self.rx if r <= rec["t1"]]
        if not refs:
            return
        ref = refs[-1] + P
        nxt = next((r for r in list(self.recs)[i + 1:] if r["t1"] is not None and r["t1"] > rec["t1"]), None)
        if nxt is None:
            return
        lo, hi = rec["t1"] - ref, nxt["t1"] - ref
        if hi - lo > 2.5 * self.dt + self._s_hi():  # a stale take (the window was misplaced): uninformative
            self.n["wide_brackets"] += 1
            return
        self.init_vals.append((lo, hi))
        if len(self.init_vals) < self.init_n:
            return
        vals = list(self.init_vals)[-6:]
        los = sorted(lo for lo, _ in vals)
        his = sorted(h for _, h in vals if h is not None)
        lo = los[-2]  # 2nd largest lower bound (one outlier allowed)
        hi = his[1] if len(his) >= 2 else None
        if hi is not None and lo > hi:  # inconsistent (jitter wider than a tick): the median lower bound
            lo, hi = los[len(los) // 2], None
        self.theta, self.hi = lo, hi
        self.ss, self.up, self.hit_run, self.consec_miss = True, self.up0, 0, 0
        self.n["inits"] += 1
        self.log.append(("init", now, self.theta))

    # ------------------------------------------------------------ learning
    def _resolve(self, obs_ts, rec, now, P):
        for a in list(self.pending):
            key = a["ts2"]
            if now > a["T"] + 1.5 * P:  # no take near it came back: count it as missed
                self.pending.remove(a)
                self._miss(a, "timeout", now)
                continue
            if obs_ts < key - P / 2:  # the take before the one it aimed at
                continue
            self.pending.remove(a)
            if a["ts1"] is not None and a["ts1"] == key and obs_ts == key:
                self.n["ambiguous"] += 1  # time.time() did not move between the two captures
            elif obs_ts == key:
                self.n["hit"] += 1
                self._hit(a, 0.0, now)
            elif obs_ts > key:  # a newer observation still came before the take: T is later than aimed
                ev = rec["t1"] - a["A2"] if rec is not None and rec["t1"] and a["A2"] else 0.0
                self.n["early"] += 1
                self._hit(a, max(0.0, ev), now)
            elif a["ts1"] is not None and obs_ts == a["ts1"]:
                self._miss(a, "og1", now)
            else:
                self._miss(a, "older", now)
            break

    # The outcome of an attempt is known only when its chunk comes back, about one period later, after the
    # next attempt was already made: every update is relative to the theta the attempt used (a hit: theta at
    # least that + step; a miss: theta at most that - down), and a miss of an attempt made before the last
    # decrease is "stale" (the same information): it does not count towards max_misses.
    def _hit(self, a, ev, now):
        self.consec_miss = 0
        self.hit_run += 1
        if self.theta is None:
            return
        if self.ss:
            step = self.up
            if self.hit_run % 2 == 0:
                self.up = min(2 * self.up, self.up_max)
        else:
            step = self.up0
            if self.restart_hits and self.hit_run >= self.restart_hits:
                self.ss, self.up, self.hit_run = True, self.up0, 0
        new = a["theta"] + max(step, ev)
        if self.ss and self.hi is not None and new > self.hi - self.guard:  # the first slow start stops below
            new, self.ss, self.up = max(a["theta"], self.hi - self.guard), False, self.up0  # the learned bound
            self.hi = None  # used once: later slow starts (restart_hits) probe past it
        self.theta = max(self.theta, new)
        self.log.append(("hit", now, self.theta))

    def _miss(self, a, why, now):
        self.n["miss_" + why] += 1
        stale = a["seq"] < self.decrease_seq
        self.hit_run, self.ss, self.up, self.hi = 0, False, self.up0, None
        if self.theta is not None:
            new = min(self.theta, a["theta"] - self.down)
            if new < self.theta:
                self.decrease_seq = self.seq  # attempts made from now on use the lower theta
            self.theta = new
        self.log.append(("miss_" + why, now, self.theta))
        if stale:
            self.n["stale_misses"] += 1
            return
        self.consec_miss += 1
        if self.consec_miss >= self.max_misses:
            self.theta = self.hi = None
            self.init_vals.clear()
            self.ss, self.consec_miss = True, 0
            self.cur = None
            self.pending.clear()
            self.n["unlocks"] += 1

    # ------------------------------------------------------------ planning
    def _s_med(self):
        return _median(self.s_hist) or 0.0

    def _s_hi(self):
        return _hi(self.s_hist) or 0.0

    def _g_med(self):
        return _median(self.g_hist) or 0.0

    def _locked(self, now):
        P = self.period()
        ok = (
            self.theta is not None
            and P is not None
            and P > 0
            and self.t_rx is not None
            and now - self.t_rx <= self.pacer.fallback_periods * P
            and len(self.s_hist) >= 3
            and self.t_tick is not None
            and now - self.t_tick <= 3 * self.dt
        )
        if ok and not self.was_locked:
            self.n["locks"] += 1
        self.was_locked = ok
        return ok

    def locked(self, now: float) -> bool:
        with self.lock:
            return self._locked(now)

    def _avoid(self, c, g, now):
        """c moved to just before a future tick's send_action if the capture c..c+g would overlap it."""
        if not self.tick_avoid or self.t_tick is None:
            return c, False
        p = self.tick_p or self.dt
        a = _median(self.a_hist) or 0.0
        e = self.tick_eps
        k0 = math.floor((c - self.t_tick) / p)
        for k in (k0, k0 + 1):
            tk = self.t_tick + k * p
            if tk <= now:  # that tick already started: the capture just waits for the lock (no control jitter)
                continue
            if c < tk + a + e and c + g > tk - e:
                return tk - e - g, True
        return c, False

    def _plan(self, now):
        if not self._locked(now):
            if self.cur is not None and self.cur["stage"] == 1:
                self.n["abandoned"] += 1
            self.cur = None
            return None
        P = self.period()
        cur = self.cur
        if cur is not None and cur["stage"] >= 2:
            if now < cur["T"] + self.after:
                return cur
            self.cur = cur = None
        if cur is not None and cur["stage"] == 1:
            return cur  # fixed once the first capture of the burst is made
        T = self.rx[-1] + P + self.theta
        s, g = self._s_med(), self._g_med()
        for _ in range(64):
            c2 = T - self.guard - s - g
            if c2 >= now - self.late and (self.last_T is None or T >= self.last_T + P / 2):
                break
            T += P
        c2, sh2 = self._avoid(c2, g, now)
        c1, sh1 = None, False
        if self.burst == 2:
            c1, sh1 = self._avoid(c2 - self._s_hi() - g - self.tick_eps, g, now)
            if c1 < now - self.late:
                c1, sh1 = None, False
        self.cur = dict(T=T, c1=c1, c2=c2, stage=0 if c1 is not None else 1, shifts=int(sh1) + int(sh2),
                        ts1=None, ts2=None, A1=None, A2=None, theta=self.theta, P=P)  # fmt: skip
        return self.cur

    def next_capture(self, now: float):
        """(perf time, kind) of the next off-grid capture ("offgrid1" / "offgrid"), or None."""
        with self.lock:
            cur = self._plan(now)
            if cur is None or cur["stage"] >= 2:
                return None
            return (cur["c1"], "offgrid1") if cur["stage"] == 0 else (cur["c2"], "offgrid")

    def captured(self, kind: str, ts, c0: float, c1: float) -> None:
        """The off-grid capture `kind` was made (c0..c1), LeRobot timestamp ts."""
        with self.lock:
            self._record(ts, kind, c0, c1)
            cur = self.cur
            if cur is None:
                return
            if kind == "offgrid1" and cur["stage"] == 0:
                cur["ts1"], cur["stage"] = ts, 1
            elif kind == "offgrid" and cur["stage"] <= 1:
                cur["ts2"], cur["stage"], cur["seq"] = ts, 2, self.seq
                self.seq += 1
                self.last_T = cur["T"]
                self.n["attempts"] += 1
                self.n["tick_shifts"] += cur["shifts"]
                self.pending.append(cur)
                del self.pending[:-4]
                self.log.append(("attempt", c1, cur["T"]))

    def skip(self, kind: str, why: str) -> None:
        """The off-grid capture `kind` was not made (LeRobot's gate closed, no task yet, an error)."""
        with self.lock:
            self.n["skip_gate" if why == "gate" else "skip_other"] += 1
            cur = self.cur
            if cur is None:
                return
            if kind == "offgrid1" and cur["stage"] == 0:
                cur["stage"] = 1
            elif cur["stage"] <= 1:
                cur["stage"] = 2
                self.last_T = cur["T"]

    def tick_reason(self, now: float):
        """Locked: what the tick path captures now ("backup", "background" or None); "pacer" if not locked
        (the caller then uses the paced sender's own decision)."""
        with self.lock:
            cur = self._plan(now)
            if cur is None:
                return "pacer"
            r = self._tick_reason(now, cur)
            self.reasons[r or "skip"] = self.reasons.get(r or "skip", 0) + 1
            return r

    def _tick_reason(self, now, cur):
        if cur["stage"] >= 2 or cur["ts1"] is not None:
            # the burst has started (a tick capture now would queue between offgrid1 and offgrid and delay
            # the main one by a send), or the main capture is out: quiet until T + after
            return None
        first = cur["c1"] if cur["stage"] == 0 else cur["c2"]
        cut = first - self._g_med() - self._s_hi() - self.tick_eps  # its send must end before `first`
        if now > cut:
            return None
        if now > cut - self.backup_ticks * self.dt:
            return "backup"
        bg = self.pacer.background_hz
        if bg > 0 and (self.t_last_cap is None or now - self.t_last_cap >= 1.0 / bg - 1e-6):
            return "background"
        return None

    # ------------------------------------------------------------ out
    def stats(self) -> dict:
        with self.lock:
            P = self.period()
            out = dict(self.n)
            out.update(theta_ms=_ms(self.theta), period_ms=_ms(P), send_ms_med=_ms(_median(self.s_hist)),
                       send_ms_p90=_ms(_hi(self.s_hist)), capture_ms_med=_ms(_median(self.g_hist)),
                       action_ms_med=_ms(_median(self.a_hist)), tick_ms=_ms(self.tick_p),
                       tick_reasons=dict(self.reasons))  # fmt: skip
            res = out["hit"] + out["early"] + out["miss_og1"] + out["miss_older"] + out["miss_timeout"]
            out["hit_rate"] = round((out["hit"] + out["early"]) / res, 3) if res else None
            return out


class OffGridSender:
    """The planner on a live RobotClient: the robot lock, LeRobot's capture between ticks (sender thread),
    the tick decision (control loop) and the bookkeeping hooks fast_host calls. One per client."""

    def __init__(self, rc, client, st, planner: OffGridPlanner, lock_robot: bool = True):
        self.rc, self.client, self.st, self.planner = rc, client, st, planner
        self.robot_lock = threading.RLock()
        self.lock_robot = lock_robot
        # tick_wait: control_loop_action waiting for the lock before send_action (the added control jitter);
        # obs_wait: a tick capture's get_observation waiting; og_wait: an off-grid capture waiting; *_dur: bus time
        self.bus = dict(tick_wait=deque(maxlen=20000), obs_wait=deque(maxlen=20000), og_wait=deque(maxlen=4096),
                        act_wait=deque(maxlen=20000), act_dur=deque(maxlen=20000), obs_dur=deque(maxlen=20000))  # fmt: skip
        if lock_robot:
            self._wrap(client.robot, "get_observation", "obs")
            self._wrap(client.robot, "send_action", "act")

    def _wrap(self, robot, name, tag):
        f = getattr(robot, name)
        if getattr(f, "_fpga_offgrid_locked", False):
            f = f._fpga_offgrid_orig
        lock, waits, durs, planner = self.robot_lock, self.bus[tag + "_wait"], self.bus[tag + "_dur"], self.planner

        def locked(*a, **kw):
            t0 = time.perf_counter()
            with lock:
                t1 = time.perf_counter()
                try:
                    return f(*a, **kw)
                finally:
                    d = time.perf_counter() - t1
                    waits.append(t1 - t0)
                    durs.append(d)
                    if tag == "act":
                        planner.on_action(d)

        locked._fpga_offgrid_locked = True
        locked._fpga_offgrid_orig = f
        setattr(robot, name, locked)

    # ------------------------------------------------------------ control loop thread
    def control_loop_action(self, client, verbose: bool = False):
        """LeRobot 0.6.2's control_loop_action, with the robot lock held from send_action to the latest_action
        update (an off-grid capture reads the bus and latest_action under the same lock)."""
        t_tick = time.perf_counter()
        self.planner.on_tick(t_tick)
        get_start = time.perf_counter()
        with client.action_queue_lock:
            client.action_queue_size.append(client.action_queue.qsize())
            timed_action = client.action_queue.get_nowait()
        get_end = time.perf_counter() - get_start
        action = client._action_tensor_to_action_dict(timed_action.get_action())
        t0 = time.perf_counter()
        with self.robot_lock if self.lock_robot else _NoLock():
            self.bus["tick_wait"].append(time.perf_counter() - t0)  # the control loop waited for an off-grid read
            _performed_action = client.robot.send_action(action)
            with client.latest_action_lock:
                client.latest_action = timed_action.get_timestep()
        if verbose:
            with client.action_queue_lock:
                current_queue_size = client.action_queue.qsize()
            client.logger.debug(
                f"Ts={timed_action.get_timestamp()} | "
                f"Action #{timed_action.get_timestep()} performed | "
                f"Queue size: {current_queue_size}"
            )
            client.logger.debug(
                f"Popping action from queue to perform took {get_end:.6f}s | Queue size: {current_queue_size}"
            )
        return _performed_action

    def tick_decide(self, now_wall: float, queue_empty: bool, must_go: bool, gate_reopened: bool):
        """The tick path's reason to capture (control_loop_observation): the paced sender's own decision
        unless locked; must_go / empty queue / gate reopened always go through it (sent at once)."""
        if not (must_go or queue_empty or gate_reopened):
            r = self.planner.tick_reason(time.perf_counter())
            if r != "pacer":
                return r
        return self.st.pacer.decide(now_wall, queue_empty=queue_empty, must_go=must_go, gate_reopened=gate_reopened)

    def on_capture(self, ts, kind, c0, c1):
        self.planner.on_capture(ts, kind, c0, c1)

    # ------------------------------------------------------------ receiver thread
    def on_chunk(self, ts, now):
        self.planner.on_chunk(ts, now)

    # ------------------------------------------------------------ sender thread
    def on_send(self, ts, t0, t1, ok):
        self.planner.on_send(ts, t0, t1, ok)

    def next_obs(self):
        """The sender thread's next observation: the mailbox's, or an off-grid capture when it is time (None:
        nothing within 0.1 s, or closed). Waits on the mailbox (coarse on Windows: a Condition wait wakes up
        to ~16 ms late, measured) until ~20 ms before the capture, then polls it at <= 1 ms (time.sleep is
        precise there) up to the capture time."""
        st, cl, pl = self.st, self.client, self.planner
        while True:
            now = time.perf_counter()
            nxt = pl.next_capture(now)
            if nxt is None:
                return st.mailbox.get(timeout=0.1)
            t, kind = nxt
            left = t - now
            if left > 0.025:
                obs = st.mailbox.get(timeout=min(0.1, left - 0.02))
                if obs is not None or st.mailbox.closed:
                    return obs
                continue
            obs = st.mailbox.get(timeout=0)
            if obs is not None:
                return obs
            if st.mailbox.closed or not cl.running:
                return None
            if left > 0:
                time.sleep(min(left, 0.001))
                continue
            obs = self.capture(kind)
            if obs is not None:
                return obs

    def capture(self, kind: str):
        """LeRobot's control_loop_observation capture, now (sender thread), handed through the mailbox."""
        cl, st, pl, rc = self.client, self.st, self.planner, self.rc
        task = st.task
        if task is None:
            pl.skip(kind, "no_task")
            return None
        try:
            if not cl._ready_to_send_observation():  # LeRobot's gate: it captures only when open
                pl.skip(kind, "gate")
                return None
            t_wait = time.perf_counter()
            with self.robot_lock if self.lock_robot else _NoLock():
                c0 = time.perf_counter()
                self.bus["og_wait"].append(c0 - t_wait)
                raw_observation = cl.robot.get_observation()
                raw_observation["task"] = task
                with cl.latest_action_lock:
                    latest_action = cl.latest_action
                observation = rc.TimedObservation(
                    timestamp=rc.time.time(),  # need time.time() to compare timestamps across client and server
                    observation=raw_observation,
                    timestep=max(latest_action, 0),
                )
                c1 = time.perf_counter()
            with cl.action_queue_lock:
                observation.must_go = cl.must_go.is_set() and cl.action_queue.empty()
        except Exception as e:  # noqa: BLE001 - LeRobot's control_loop_observation logs and goes on
            cl.logger.error(f"Error in off-grid observation capture: {e!r}")
            pl.skip(kind, "error")
            return None
        st.captured += 1
        ts = observation.get_timestamp()
        reason = "must_go" if observation.must_go else kind
        st.pacer.sent(ts, reason, time.time())
        caps = getattr(st, "caps", None)
        if caps is not None:
            caps.append((ts, c1, reason))
        pl.captured(kind, ts, c0, c1)
        st.mailbox.put(observation)
        if observation.must_go:
            cl.must_go.clear()
        return st.mailbox.get(timeout=0)

    # ------------------------------------------------------------ stats
    def bus_stats(self, keys=None, last: int | None = None) -> dict:
        """Summaries of the bus deques (all, or `keys`; the newest `last` samples only if given)."""

        def summ(xs):
            s = list(xs)
            s = sorted(s[-last:] if last else s)
            if not s:
                return None
            return {"n": len(s), "mean_ms": round(1e3 * sum(s) / len(s), 3), "p50_ms": round(1e3 * s[len(s) // 2], 3),
                    "p99_ms": round(1e3 * s[int(0.99 * (len(s) - 1))], 3), "max_ms": round(1e3 * s[-1], 3),
                    "n_over_0.1ms": sum(1 for x in s if x > 1e-4)}  # fmt: skip

        return {k: summ(v) for k, v in self.bus.items() if keys is None or k in keys}

    def stats_text(self) -> str:
        # the sender thread prints this every log_every_s, right before it may have to make a timed capture: the
        # full bus_stats() sorts 6 deques of up to 20000 (15 ms on the laptop, holding the GIL in each C sort;
        # several times that on the board's A53 for the onboard client): only the newest 2000 tick waits here
        s = self.planner.stats()
        b = self.bus_stats(("tick_wait",), last=2000)
        aw = b.get("tick_wait") or {}
        return (
            f"off-grid {'locked' if self.planner.was_locked else 'not locked'}: attempts {s['attempts']}, hit"
            f" {s['hit']} + early {s['early']}, missed (offgrid1 taken {s['miss_og1']}, older {s['miss_older']},"
            f" timeout {s['miss_timeout']}), ambiguous {s['ambiguous']}, locks {s['locks']}, unlocks"
            f" {s['unlocks']}, theta {s['theta_ms']} ms, P {s['period_ms']} ms, send {s['send_ms_med']} ms"
            f" (p90 {s['send_ms_p90']}), capture {s['capture_ms_med']} ms, tick shifts {s['tick_shifts']}, gate"
            f" skips {s['skip_gate']}; action lock wait p99 {aw.get('p99_ms')} ms max {aw.get('max_ms')} ms"
        )


CONTROL_LOOP_ACTION_DIGEST = "ec6d6f64b2f9ae15"  # LeRobot 0.6.2 (laptop venv = the board's psamin fork wheel)


def _src_digest(fn):
    """sha256[:16] of fn's whitespace-normalized source (the same as fpga/board/client_guard._digest)."""
    import hashlib
    import inspect

    try:
        src = inspect.getsource(fn).replace("\r", "")
    except (OSError, TypeError):
        return None
    norm = "\n".join(line.rstrip() for line in src.split("\n")).strip()
    return hashlib.sha256(norm.encode()).hexdigest()[:16]


def enable_offgrid(rc=None, lock_robot: bool = True, check_source: bool = True, **planner_kw) -> None:
    """Turn the off-grid capture on for LeRobot 0.6.2's RobotClient (in memory only). Needs
    fast_host.patch_obs_sender(rc, paced=True) first (the paced sender is the fallback and the transport).
    check_source: refuse unless LeRobot's control_loop_action is 0.6.2's (OffGridSender re-implements it).
    planner_kw: OffGridPlanner arguments (fps defaults to the client's config)."""
    if rc is None:
        from lerobot.async_inference import robot_client as rc
    opt = getattr(rc, "_fpga_obs_sender", None)
    if not opt or not opt.get("paced"):
        raise RuntimeError("enable_offgrid needs fast_host.patch_obs_sender(rc, paced=True) first")

    def factory(client, st):
        kw = dict(planner_kw)
        kw.setdefault("fps", client.config.fps)
        return OffGridSender(rc, client, st, OffGridPlanner(st.pacer, **kw), lock_robot=lock_robot)

    RC = rc.RobotClient
    real = getattr(RC.control_loop_action, "_orig", RC.control_loop_action)
    if check_source and _src_digest(real) != CONTROL_LOOP_ACTION_DIGEST:
        # OffGridSender.control_loop_action is a copy of LeRobot 0.6.2's (plus the robot lock): on another
        # version it would silently replace different code. Fail at start-up instead (the flag is opt-in).
        raise RuntimeError("enable_offgrid: LeRobot's RobotClient.control_loop_action differs from 0.6.2's"
                           " (the off-grid capture re-implements it); not enabled")  # fmt: skip
    opt["offgrid"] = factory
    if not getattr(RC.control_loop_action, "_fpga_offgrid", False):
        orig = RC.control_loop_action

        def control_loop_action(self, verbose: bool = False):
            st = getattr(self, "_fpga_obs_sender", None)
            og = getattr(st, "offgrid", None)
            if og is None:
                return orig(self, verbose)
            return og.control_loop_action(self, verbose)

        control_loop_action._fpga_offgrid = True
        control_loop_action._orig = orig
        RC.control_loop_action = control_loop_action


def disable_offgrid(rc=None) -> None:
    """Undo enable_offgrid (tests): new clients get no off-grid sender; LeRobot's control_loop_action back."""
    if rc is None:
        from lerobot.async_inference import robot_client as rc
    opt = getattr(rc, "_fpga_obs_sender", None)
    if opt:
        opt.pop("offgrid", None)
    f = rc.RobotClient.control_loop_action
    if getattr(f, "_fpga_offgrid", False):
        rc.RobotClient.control_loop_action = f._orig
