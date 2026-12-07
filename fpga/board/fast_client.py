"""LeRobot 0.6.2's robot client with the client-side patches of fpga/board/fast_host.py, in memory only (no
LeRobot file is changed). Same command line as `python -m lerobot.async_inference.robot_client`, plus these
options (taken off the command line before LeRobot's parser sees it):

    python fpga/board/fast_client.py [--no-fast-reply] [--obs-sender stock|async|paced] [--obs-before-ticks 4]
        [--obs-after-ticks 3] [--obs-background-hz 2] [--obs-fallback-periods 1.5] [--obs-log-s 10]
        --server_address=127.0.0.1:8080 --robot.type=so101_follower ...

Reply decoder (default on; --no-fast-reply: off): it tells the policy server (in its policy instructions) that
it decodes the compact reply; a server started with serve_policy_fpga.py --fast-host then sends one [50, 6]
tensor plus the labels, and this client turns it back into the same 50 TimedAction (timestamps, timesteps,
float32 CPU rows) before LeRobot's action queue and aggregation see them. Any other reply (a server without
--fast-host) is used as LeRobot's client would use it.

Observation sender (fast_host.patch_obs_sender; default stock = LeRobot's inline send):
  async  the control loop hands each observation to a sender thread (latest-only mailbox, must_go kept) and
         never waits for gRPC;
  paced  async, plus captures only around the server's predicted next take (full rate in
         [take - before, take + after] ticks), --obs-background-hz otherwise, full rate on must_go, an empty
         queue, the gate reopening, before the period is known, and after --obs-fallback-periods periods
         without a chunk.
Every observation that is sent is LeRobot's own (fields, must_go semantics, bytes).
fpga/board/laptop_client.ps1 runs this (-ObsSender, -FastHost).

Failure guards (fpga/board/client_guard.py; all opt-in, none changes a value, an action or an observation):
  --guard                   the receiver thread survives non-gRPC errors, the aggregation snapshots the queue
                            under its lock (LeRobot's deque race), up to --guard-action-errors (15) consecutive
                            failed action ticks (bus errors) are skipped instead of ending the run (torque off),
                            a dead camera read thread is restarted
  --timer-1ms               timeBeginPeriod(1) (1 ms timed waits, e.g. the GIL hand-over, instead of 15.6 ms)
  --async-log               logging I/O on one listener thread (a blocked console never stalls a thread)
  --health-log-s N          a HEALTH line every N s (fpga/board/health.py: memory and its trend, threads,
                            handles, CPU, GC pauses; a WARNING for any GC pause >= 50 ms)
  --gc-freeze               after start() succeeded (policy loaded, before the control loop): gc.collect() +
                            gc.freeze() (fpga/board/run_guards.py): a later full collection scans only new objects
                            (laptop: 227-256 ms -> ~1 ms; a 240 ms pause mid-run is ~7 late ticks)"""

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from lerobot.async_inference import robot_client as rc  # noqa: E402

from fpga.board.fast_host import patch_client, patch_obs_sender  # noqa: E402


def own_args(argv: list[str]):
    """(our options, the rest for LeRobot's draccus parser)."""
    ap = argparse.ArgumentParser(add_help=False, allow_abbrev=False)
    ap.add_argument("--no-fast-reply", action="store_true")
    ap.add_argument("--obs-sender", choices=["stock", "async", "paced"], default="stock")
    ap.add_argument("--obs-before-ticks", type=float, default=4.0)
    ap.add_argument("--obs-after-ticks", type=float, default=3.0)
    ap.add_argument("--obs-background-hz", type=float, default=2.0)
    ap.add_argument("--obs-fallback-periods", type=float, default=1.5)
    ap.add_argument("--obs-log-s", type=float, default=10.0)
    ap.add_argument("--guard", action="store_true")
    ap.add_argument("--guard-action-errors", type=int, default=15)
    ap.add_argument("--timer-1ms", action="store_true")
    ap.add_argument("--async-log", action="store_true")
    ap.add_argument("--health-log-s", type=float, default=0.0)
    ap.add_argument("--gc-freeze", action="store_true")
    return ap.parse_known_args(argv)


def install(a) -> list[str]:
    done = []
    if getattr(a, "guard", False):  # first: the sender / continuity patches wrap its aggregation
        from fpga.board.client_guard import patch_client_guard

        done += patch_client_guard(rc, action_errors=a.guard_action_errors)
    if getattr(a, "timer_1ms", False) or getattr(a, "async_log", False):  # (priority: fast_client_ovh --priority)
        from fpga.board import client_guard as CG

        done += [f() for on, f in ((a.timer_1ms, CG.timer_1ms), (a.async_log, CG.async_logging)) if on]
    if getattr(a, "health_log_s", 0) > 0:
        from fpga.board.health import start_health

        start_health(rc.RobotClient.logger.info, a.health_log_s)
        done.append(f"health line every {a.health_log_s:g} s")
    if getattr(a, "gc_freeze", False):
        from fpga.board.run_guards import patch_client_gc_freeze

        done.append(patch_client_gc_freeze(rc))
    if not a.no_fast_reply:
        patch_client(rc)
        done.append("compact reply decoder")
    if a.obs_sender != "stock":
        patch_obs_sender(
            rc, paced=a.obs_sender == "paced", log_every_s=a.obs_log_s, before_ticks=a.obs_before_ticks,
            after_ticks=a.obs_after_ticks, background_hz=a.obs_background_hz,
            fallback_periods=a.obs_fallback_periods,
        )  # fmt: skip
        done.append(f"{a.obs_sender} observation sender")
    return done


if __name__ == "__main__":
    ours, rest = own_args(sys.argv[1:])
    sys.argv = [sys.argv[0], *rest]
    print(f"fast_client: {', '.join(install(ours)) or 'LeRobot as is'}", flush=True)
    rc.register_third_party_plugins()
    rc.async_client()
