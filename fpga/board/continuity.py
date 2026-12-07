"""Live continuity indicator for LeRobot 0.6.2's robot client (in memory only; it changes no value, no action,
no observation, no timing of the control loop beyond a few counter updates per tick).

The question it answers while the arm runs: is the client executing an action on EVERY 33 ms control tick
("100% continuous"), or does the action queue run dry? Same definitions as build/brief/jit/e2e.py's
E2E_RESULT, so a live run, a mock run and the e2e harness give comparable numbers:

  tick        one RobotClient.actions_available() call (LeRobot's control_loop calls it exactly once per
              iteration, before it executes an action)
  duty        share of ticks with an action in the queue (1.0 = continuous)
  stall       a run of consecutive ticks with an empty queue; episodes = number of runs, max = longest run
  tick period time between consecutive ticks (LeRobot sleeps environment_dt minus the tick's work)
  latency     time.time() at the chunk's merge minus the capture timestamp of the observation it was computed
              from (actions[0].timestamp), as e2e.py's latency_capture_to_merge_s
  queue min   fewest actions in the queue at any tick of the window (0 = it ran dry; the slack in ticks)
  D           mean chunk period + mean latency: the continuity math of the handoff note (D < ~50 ticks)

Counting starts at the first tick that has an action (the policy load and the first chunk are start-up).
Every `every_s` seconds a reporter thread (not the control loop: a blocked console must never stall the arm)
logs one line for the last window plus the totals since the first action and since `warm_s` after it:

  CONTINUITY 10s: CONTINUOUS 100.0% | stalls 0 max 0 | tick 33.67ms max 35.1 | queue min 9 | D 1.602s =
  period 0.812 + latency 0.790 || run 4.0min CONTINUOUS 100.00% stalls 0 max 0

  (STALLED n ticks instead of CONTINUOUS when the queue ran dry in the window; SLOW-TICKS when the mean tick is
  more than 2% over 1/fps; "run" = since the warm-up, "start" = since the first action before that)

At RobotClient.stop() it logs the totals and prints one machine-readable line,
CONTINUITY_RESULT {json} (the since-warm-up totals with e2e.py's E2E_RESULT keys, plus "since_start").
stop_after_s > 0 (tests, the -Mock launcher run) sets the client's shutdown event that many seconds after the
warm-up, as e2e.py's client does.

    from fpga.board.continuity import patch_continuity
    patch_continuity(rc, every_s=10, warm_s=15)        # before RobotClient(...) runs its control loop
    # fast_client_ovh.py --continuity-log-s 10 [--continuity-warm-s 15] [--run-secs 0] [--continuity-json F]
"""

from __future__ import annotations

import json
import threading
import time


class _Acc:
    """Counters over a span of ticks, O(1) per tick."""

    __slots__ = ("t0", "t_last", "ticks", "ok", "run", "episodes", "max_stall", "p_sum", "p_n", "p_max",
                 "q_min", "chunks", "c_first", "c_last", "lat_sum", "lat_max")  # fmt: skip

    def __init__(self, t0: float):
        self.t0 = self.t_last = t0
        self.ticks = self.ok = self.run = self.episodes = self.max_stall = self.p_n = self.chunks = 0
        self.p_sum = self.p_max = self.lat_sum = self.lat_max = 0.0
        self.q_min = None
        self.c_first = self.c_last = None

    def tick(self, now: float, ok: bool, qlen: int, period: float | None) -> None:
        self.t_last = now
        self.ticks += 1
        if ok:
            self.ok += 1
            self.run = 0
        else:
            self.run += 1
            if self.run == 1:
                self.episodes += 1
            if self.run > self.max_stall:
                self.max_stall = self.run
        if self.q_min is None or qlen < self.q_min:
            self.q_min = qlen
        if period is not None:
            self.p_sum += period
            self.p_n += 1
            if period > self.p_max:
                self.p_max = period

    def chunk(self, now: float, latency: float) -> None:
        self.chunks += 1
        self.lat_sum += latency
        if latency > self.lat_max:
            self.lat_max = latency
        if self.c_first is None:
            self.c_first = now
        self.c_last = now

    def summary(self) -> dict:
        span = max(1e-9, self.t_last - self.t0)
        per = self.p_sum / self.p_n if self.p_n else None
        lat = self.lat_sum / self.chunks if self.chunks else None
        cper = (self.c_last - self.c_first) / (self.chunks - 1) if self.chunks >= 2 else None
        return {
            "duty": round(self.ok / self.ticks, 5) if self.ticks else None,
            "ticks": self.ticks,
            "stall_episodes": self.episodes,
            "max_stall_ticks": self.max_stall,
            "chunks": self.chunks,
            "chunks_per_s": round(self.chunks / span, 3),
            "latency_capture_to_merge_s": None if lat is None else round(lat, 3),
            "latency_max_s": round(self.lat_max, 3) if self.chunks else None,
            "chunk_period_s": None if cper is None else round(cper, 3),
            "D_s": None if (cper is None or lat is None) else round(cper + lat, 3),
            "tick_period_ms_mean": None if per is None else round(1e3 * per, 2),
            "tick_period_ms_max": round(1e3 * self.p_max, 2),
            "queue_min": self.q_min,
            "secs": round(span, 1),
        }


class ContinuityMeter:
    """The counters (thread-safe: tick() from the control loop, chunk() from the receiver thread, roll() and
    totals() from the reporter). Clock-free: every time is passed in (perf_counter for ticks)."""

    def __init__(self, warm_s: float = 15.0):
        self.warm_s = warm_s
        self.lock = threading.Lock()
        self.t_first = self.t_prev = None
        self.win = self.all = self.warm = None

    def tick(self, now: float, ok: bool, qlen: int) -> None:
        with self.lock:
            if self.t_first is None:
                if not ok:  # start-up: no action yet
                    return
                self.t_first = now
                self.win, self.all = _Acc(now), _Acc(now)
                period = None
            else:
                period = now - self.t_prev
            self.t_prev = now
            if self.warm is None and now >= self.t_first + self.warm_s:
                self.warm = _Acc(now)
                period_w = None  # the warm span starts at this tick
            else:
                period_w = period
            self.win.tick(now, ok, qlen, period)
            self.all.tick(now, ok, qlen, period)
            if self.warm is not None:
                self.warm.tick(now, ok, qlen, period_w)

    def chunk(self, now: float, latency: float) -> None:
        with self.lock:
            for acc in (self.win, self.all, self.warm):
                if acc is not None:
                    acc.chunk(now, latency)

    def roll(self, now: float) -> dict | None:
        """The finished window's summary (None before the first action); a new window starts."""
        with self.lock:
            if self.win is None:
                return None
            w, self.win = self.win, _Acc(now)
            w.t_last = max(w.t_last, now)
            return w.summary()

    def totals(self) -> tuple[dict | None, dict | None]:
        with self.lock:
            return (None if self.all is None else self.all.summary(),
                    None if self.warm is None else self.warm.summary())  # fmt: skip


def verdict(s: dict) -> str:
    if not s or not s["ticks"]:
        return "NO TICKS"
    if s["stall_episodes"] == 0:
        return "CONTINUOUS"
    return f"STALLED {s['ticks'] - round(s['duty'] * s['ticks'])} ticks"


def format_line(win: dict, warm: dict | None, everything: dict | None, window_s: float, dt: float) -> str:
    """One compact line: the window's verdict first, then the run's totals."""
    per = win["tick_period_ms_mean"]
    slow = " SLOW-TICKS" if per and per > 1.02e3 * dt else ""
    d = "?" if win["D_s"] is None else f"{win['D_s']:.3f}s"
    parts = (
        f"CONTINUITY {window_s:.0f}s: {verdict(win)}{slow} {100 * (win['duty'] or 0):.1f}%",
        f"stalls {win['stall_episodes']} max {win['max_stall_ticks']}",
        f"tick {'?' if per is None else f'{per:.2f}'}ms max {win['tick_period_ms_max']:.1f}",
        f"queue min {win['queue_min']}",
        f"D {d} = period {_s(win['chunk_period_s'])} + latency {_s(win['latency_capture_to_merge_s'])}",
    )
    line = " | ".join(parts)
    tot, label = (warm, "run") if warm else (everything, "start")
    if tot:
        line += (f" || {label} {tot['secs'] / 60:.1f}min {verdict(tot)} {100 * tot['duty']:.2f}%"
                 f" stalls {tot['stall_episodes']} max {tot['max_stall_ticks']}")  # fmt: skip
    return line


def _s(x):
    return "?" if x is None else f"{x:.3f}"


def patch_continuity(rc=None, every_s: float = 10.0, warm_s: float = 15.0, stop_after_s: float = 0.0,
                     json_path: str | None = None, out=None) -> None:  # fmt: skip
    """LeRobot 0.6.2's RobotClient (in memory only): actions_available() also counts the tick,
    _aggregate_action_queues() the chunk, stop() logs the totals. every_s: window length of the live line
    (0: no live line, totals at stop only). json_path: also append every window / the result as JSON lines."""
    if rc is None:
        from lerobot.async_inference import robot_client as rc
    if out is None:

        def out(line):
            print(line, flush=True)

    rc._fpga_continuity = dict(every_s=every_s, warm_s=warm_s, stop_after_s=stop_after_s, json_path=json_path,
                               out=out)  # fmt: skip
    RC = rc.RobotClient
    if getattr(RC.actions_available, "_fpga_continuity", False):
        return
    real_avail, real_agg, real_stop = RC.actions_available, RC._aggregate_action_queues, RC.stop
    clock = time.perf_counter

    def _meter(self) -> ContinuityMeter:
        m = getattr(self, "_fpga_continuity", None)
        if m is None:
            opt = rc._fpga_continuity
            m = self._fpga_continuity = ContinuityMeter(opt["warm_s"])
            m.stop_evt = threading.Event()
            m.result = None
            m.thread = threading.Thread(target=_report_loop, args=(self, m, opt), name="continuity", daemon=True)
            m.thread.start()
        return m

    def actions_available(self):
        ok = real_avail(self)
        try:
            _meter(self).tick(clock(), bool(ok), len(self.action_queue.queue))
        except Exception:  # noqa: BLE001 - an indicator must never break the control loop
            pass
        return ok

    def _aggregate_action_queues(self, incoming_actions, aggregate_fn=None):
        try:
            if len(incoming_actions) > 0:
                _meter(self).chunk(clock(), time.time() - incoming_actions[0].get_timestamp())
        except Exception:  # noqa: BLE001
            pass
        return real_agg(self, incoming_actions, aggregate_fn)

    def stop(self):
        m = getattr(self, "_fpga_continuity", None)
        if m is not None:
            m.stop_evt.set()
            m.thread.join(2.0)
            try:
                _finish(self, m, rc._fpga_continuity)
            except Exception as e:  # noqa: BLE001
                self.logger.error(f"continuity summary failed: {e!r}")
        return real_stop(self)

    actions_available._fpga_continuity = True
    RC.actions_available = actions_available
    RC._aggregate_action_queues = _aggregate_action_queues
    RC.stop = stop


def _write_json(path, obj) -> None:
    if path:
        with open(path, "a") as f:
            f.write(json.dumps(obj) + "\n")


def _report_loop(client, m: ContinuityMeter, opt: dict) -> None:
    every, stop_after = opt["every_s"], opt["stop_after_s"]
    dt = getattr(client.config, "environment_dt", 1 / 30)
    t_win = time.perf_counter()
    while not m.stop_evt.wait(0.25):
        now = time.perf_counter()
        try:
            if stop_after > 0 and m.t_first is not None and now >= m.t_first + m.warm_s + stop_after:
                client.shutdown_event.set()  # as e2e.py's stopper: the control loop ends, async_client stops
            if every > 0 and now - t_win >= every:
                w = m.roll(now)
                if w is not None:
                    everything, warm = m.totals()
                    client.logger.info(format_line(w, warm, everything, now - t_win, dt))
                    _write_json(opt["json_path"], {"window": w, "since_warm": warm, "t": time.time()})
                t_win = now
        except Exception as e:  # noqa: BLE001 - stats are optional
            client.logger.error(f"continuity indicator: {e!r}")


def _finish(client, m: ContinuityMeter, opt: dict) -> None:
    everything, warm = m.totals()
    if everything is None:
        client.logger.info("CONTINUITY: no action was executed (no chunk arrived)")
        return
    res = dict(warm if warm else everything)
    res["window"] = "since_warm_up" if warm else "since_first_action (shorter than the warm-up)"
    res["warm_s"] = m.warm_s
    res["since_start"] = everything
    m.result = res
    client.logger.info(
        f"CONTINUITY total: {verdict(res)} duty {100 * res['duty']:.3f}% over {res['ticks']} ticks"
        f" ({res['secs'] / 60:.1f} min after the warm-up), {res['stall_episodes']} stall episodes (max"
        f" {res['max_stall_ticks']} ticks), tick {res['tick_period_ms_mean']} ms mean / {res['tick_period_ms_max']}"
        f" max; since the first action: duty {100 * everything['duty']:.3f}%, {everything['stall_episodes']} stalls"
    )  # fmt: skip
    opt["out"]("CONTINUITY_RESULT " + json.dumps(res))
    _write_json(opt["json_path"], {"result": res, "t": time.time()})
