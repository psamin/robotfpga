"""Checks for fpga/board/continuity.py (laptop, no server, no robot, a few seconds):

  1. ContinuityMeter on a fake clock against build/brief/jit/e2e.py's own E2E_RESULT arithmetic on the same tick
     list (duty, stall episodes, max stall ticks, tick period mean / max), random stall patterns, with and
     without a warm-up;
  2. windows: a stall that crosses a window boundary counts in both windows (each window as e2e.py would see
     only its own ticks), the window totals add up to the whole run;
  3. the patch on LeRobot 0.6.2's REAL RobotClient (mock follower, no gRPC call is made): actions_available()
     returns what LeRobot's returns, _aggregate_action_queues() leaves the same queue as unpatched LeRobot,
     the live line comes from the reporter thread, stop() emits CONTINUITY_RESULT, stop_after_s ends the loop.

    C:/kp/lerobot-venv/Scripts/python.exe fpga/board/test_continuity.py
"""

import json
import random
import sys
import threading
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

from fpga.board import continuity as C  # noqa: E402


def e2e_stats(ticks):
    """build/brief/jit/e2e.py client(): the same arithmetic on [(t, ok)] (already windowed)."""
    oks = [ok for _, ok in ticks]
    stalls, cur = [], 0
    for ok in oks:
        if ok:
            if cur:
                stalls.append(cur)
            cur = 0
        else:
            cur += 1
    if cur:
        stalls.append(cur)
    ts = [t for t, _ in ticks]
    period = [b - x for x, b in zip(ts, ts[1:])]
    return {
        "duty": round(sum(oks) / len(oks), 4),
        "ticks": len(oks),
        "stall_episodes": len(stalls),
        "max_stall_ticks": max(stalls, default=0),
        "tick_period_ms_mean": round(1e3 * sum(period) / max(1, len(period)), 2),
        "tick_period_ms_max": round(1e3 * max(period, default=0), 2),
    }


def script(rng, n, p_stall=0.01):
    t, out, run = 100.0, [], 0
    for _ in range(n):
        t += 1 / 30 + rng.uniform(0, 0.002)
        if run > 0:
            run -= 1
            out.append((t, False))
        elif rng.random() < p_stall:
            run = rng.randint(1, 8) - 1
            out.append((t, False))
        else:
            out.append((t, True))
    return out


def check_meter():
    rng = random.Random(1)
    for trial in range(40):
        warm = [0.0, 3.0, 15.0][trial % 3]
        pre = [(50.0 + i / 30, False) for i in range(40)]  # start-up: no action yet (not counted)
        ticks = script(rng, 3000, p_stall=[0.0, 0.003, 0.02, 0.1][trial % 4])
        if not ticks[0][1]:
            ticks[0] = (ticks[0][0], True)
        m = C.ContinuityMeter(warm_s=warm)
        for t, ok in pre + ticks:
            m.tick(t, ok, 5 if ok else 0)
        everything, w = m.totals()
        ref_all = e2e_stats(ticks)
        t_first = ticks[0][0]
        ref_w = e2e_stats([x for x in ticks if x[0] >= t_first + warm])
        for got, ref in ((everything, ref_all), (w, ref_w)):
            for k, v in ref.items():
                g = got[k]
                assert (abs(g - v) <= 5.01e-5) if k == "duty" else g == v, (trial, k, g, v)  # e2e rounds to 4
        assert everything["queue_min"] == (0 if ref_all["stall_episodes"] else 5)
    return "meter == e2e.py arithmetic on 40 random tick scripts (warm 0 / 3 / 15 s)"


def check_windows():
    ticks = [(i / 30, not (95 <= i < 106)) for i in range(300)]  # one 11-tick stall across the t = 3.3 s edge
    m = C.ContinuityMeter(warm_s=0.0)
    wins, edge = [], 100 / 30 - 1e-6
    for t, ok in ticks:
        if wins == [] and t > edge:
            wins.append(m.roll(edge))
        m.tick(t, ok, 9)
    wins.append(m.roll(ticks[-1][0]))
    a = e2e_stats([x for x in ticks if x[0] < edge])
    b = e2e_stats([x for x in ticks if x[0] >= edge])
    for w, ref in ((wins[0], a), (wins[1], b)):
        assert w["stall_episodes"] == ref["stall_episodes"] == 1, (w, ref)
        assert w["max_stall_ticks"] == ref["max_stall_ticks"], (w, ref)
        assert w["ticks"] == ref["ticks"]
    assert wins[0]["ticks"] + wins[1]["ticks"] == 300
    assert wins[0]["max_stall_ticks"] == 5 and wins[1]["max_stall_ticks"] == 6
    everything, _ = m.totals()
    assert everything["stall_episodes"] == 1 and everything["max_stall_ticks"] == 11
    line = C.format_line(wins[1], None, everything, 6.7, 1 / 30)
    assert "STALLED 6 ticks" in line and "|| start " in line, line
    ok_line = C.format_line(e2e_like_ok(), None, None, 10.0, 1 / 30)
    assert ok_line.startswith("CONTINUITY 10s: CONTINUOUS 100.0% | stalls 0 max 0"), ok_line
    return "a stall across a window edge counts in both windows as e2e.py would see each; totals add up"


def e2e_like_ok():
    m = C.ContinuityMeter(warm_s=0.0)
    for i in range(300):
        m.tick(i / 30, True, 20)
    for i in range(12):
        m.chunk(i * 0.85, 0.95)
    return m.roll(10.0)


def check_patch():
    import torch
    from lerobot.async_inference import robot_client as rc
    from lerobot.async_inference.configs import RobotClientConfig
    from lerobot.async_inference.helpers import TimedAction
    from lerobot.robots.so_follower.config_so_follower import SOFollowerRobotConfig

    sys.path.insert(0, str(ROOT / "build" / "brief" / "jit"))
    from e2e import MockFollower

    rc.make_robot_from_config = lambda cfg: MockFollower()
    cfg = RobotClientConfig(policy_type="smolvla", pretrained_name_or_path="stub",
                            robot=SOFollowerRobotConfig(port="mock", id="mock"), actions_per_chunk=50,
                            task="t", server_address="127.0.0.1:1", policy_device="cpu", chunk_size_threshold=0.5,
                            fps=30, aggregate_fn_name="weighted_average")  # fmt: skip

    def chunk(t0, ts0, n=50):
        return [TimedAction(timestamp=t0 + i / 30, timestep=ts0 + i, action=torch.full((6,), float(ts0 + i)))
                for i in range(n)]  # fmt: skip

    def drive(cl):
        res = [cl.actions_available()]
        cl._aggregate_action_queues(chunk(time.time() - 0.9, 0), cfg.aggregate_fn)  # before any action: start-up, not counted
        res.append(cl.actions_available())
        for _ in range(60):  # drain: 50 ok ticks then empty ones
            if cl.actions_available():
                cl.action_queue.get_nowait()
                res.append(True)
            else:
                res.append(False)
        cl._aggregate_action_queues(chunk(time.time() - 0.9, 10), cfg.aggregate_fn)
        res.append(cl.actions_available())
        return res, [(a.get_timestep(), a.get_action().tolist()) for a in list(cl.action_queue.queue)]

    ref = drive(rc.RobotClient(cfg))
    lines, results = [], []
    C.patch_continuity(rc, every_s=0.3, warm_s=0.0, out=results.append)
    cl = rc.RobotClient(cfg)

    class Log:
        def info(self, s):
            lines.append(s)

        def error(self, s):
            lines.append("ERROR " + s)

        debug = info

    cl.logger = Log()
    got = drive(cl)
    assert got == ref, "the patch changed what LeRobot returns / queues"
    time.sleep(0.8)
    assert any(s.startswith("CONTINUITY ") for s in lines), lines
    m = cl._fpga_continuity
    everything, _ = m.totals()
    assert everything["ticks"] == 62 and everything["stall_episodes"] == 1, everything
    assert everything["chunks"] == 1 and 0.85 < everything["latency_capture_to_merge_s"] < 1.0, everything
    cl.stop()
    assert results and results[0].startswith("CONTINUITY_RESULT "), results
    res = json.loads(results[0].split(" ", 1)[1])
    assert res["ticks"] == 62 and res["max_stall_ticks"] == 10, res

    # stop_after_s: the reporter sets the shutdown event warm + stop_after after the first action
    C.patch_continuity(rc, every_s=0.0, warm_s=0.2, stop_after_s=0.3, out=results.append)
    cl2 = rc.RobotClient(cfg)
    cl2.logger = Log()
    cl2._aggregate_action_queues(chunk(time.time(), 0), cfg.aggregate_fn)
    t0 = time.perf_counter()
    while not cl2.shutdown_event.is_set() and time.perf_counter() - t0 < 3:
        cl2.actions_available()
        time.sleep(1 / 30)
    dt = time.perf_counter() - t0
    assert cl2.shutdown_event.is_set() and 0.45 < dt < 1.2, dt
    cl2.stop()
    return f"patch: same returns / queue as LeRobot, live line + CONTINUITY_RESULT, stop after {dt:.2f} s"


def main():
    for f in (check_meter, check_windows, check_patch):
        t = time.perf_counter()
        print(f"ok  {f.__name__}: {f()} ({time.perf_counter() - t:.1f} s)", flush=True)
    assert threading.active_count() < 10
    print("ALL OK")


if __name__ == "__main__":
    main()
