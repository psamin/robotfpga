"""fast_client.py --guard: keep LeRobot 0.6.2's robot client running through the failures that otherwise end
the arm run for good, without changing a value, an action or an observation (in memory only, opt-in).

The 2026-11-23 software pre-mortem (build/brief/l11/sw/) found these in LeRobot's robot_client.py:

  G1. receive_actions catches only grpc.RpcError (robot_client.py:365). Any other exception in its loop body
      (pickle.loads of a reply, the fast-reply decoder, _aggregate_action_queues, the pacer's chunk hook)
      ends the receiver thread silently: the control loop keeps ticking and sending observations, the action
      queue runs dry and the arm holds for the rest of the run. guarded: the same loop body (non-verbose path,
      the one async_client runs), plus `except Exception`: logged, counted, 10 ms pause, next GetActions.
  G2. _aggregate_action_queues takes `self.action_queue.queue` (a deque) under action_queue_lock and then
      iterates it OUTSIDE the lock (robot_client.py:243-246) while the control loop pops from that deque under
      the lock (robot_client.py:382-385): "RuntimeError: deque mutated during iteration", which is G1's
      exception (build/brief/l11/sw/race_aggregate.py reproduces it: ~10 % of aggregations raise at a 0.5 ms
      switch interval, 0 seen at the default 5 ms in a 20 s busy test). guarded: the snapshot is list(deque)
      taken INSIDE the lock; the rest of LeRobot's method is unchanged (same queue contents, same order, same
      aggregate_fn calls: test_client_guard.py compares it against LeRobot's on random queues).
  G3. control_loop has no try around control_loop_action (robot_client.py:480-481): one exception from
      robot.send_action (a Feetech "There is no status packet" / "Incorrect status packet" after the bus's own
      num_read_retries in the max_relative_target sync_read, so_follower.py:248) or a queue.Empty (the receiver
      replaced the queue between actions_available() and get_nowait(): a fully stale chunk) ends the client;
      async_client's finally calls robot.disconnect(), which turns the torque OFF (disable_torque_on_disconnect
      defaults True): the arm drops. guarded: up to --guard-action-errors CONSECUTIVE failures are logged and
      that tick's action is skipped (the arm keeps the previous goal, as on a late tick); one more re-raises
      (LeRobot's behaviour: a dead bus still ends the run).
  G4. LeRobot's OpenCV read thread raises out of its loop after 11 consecutive failed reads
      (camera_opencv.py:487-492); read_latest then raises "read thread is not running" on every call
      (camera_opencv.py:601-602): no observation is ever captured again and the arm stops at the end of the
      queue. guarded: a dead read thread of a still-open camera is restarted from a helper thread (the control
      loop never waits for it), at most once per 2 s and 10 times per camera; meanwhile read_latest raises as
      before (that tick has no observation, as LeRobot handles it).

Also here (value-neutral process settings, separate options; the process priority is fast_client_ovh.py
--priority): timer_1ms() (timeBeginPeriod(1): timed waits
such as the GIL hand-over use 1 ms instead of the 15.6 ms default tick), async_logging() (logging I/O on one
listener thread: a blocked console or a slow disk never stalls the control loop / sender / receiver).

    from fpga.board.client_guard import patch_client_guard
    patch_client_guard(rc, action_errors=15)   # BEFORE fast_host.patch_obs_sender (it wraps the aggregate);
    # G3 binds at RobotClient.control_loop's start, around the control_loop_action the class has then
    # (fpga/board/offgrid_capture.py's too, which is installed later)
"""

from __future__ import annotations

import logging
import threading
import time

# sha256[:16] of the whitespace-normalized source (lazy_obs.source_digest) of the LeRobot 0.6.2 methods these
# guards re-implement; another version is left alone (and reported).
DIGESTS = {
    "RobotClient.receive_actions": "d07131c5581dfdbd",
    "RobotClient._aggregate_action_queues": "14c39d32969535d2",
}
_CAM_RESTART_MIN_S = 2.0
_CAM_RESTART_MAX = 10


def _digest(fn) -> str:
    import hashlib
    import inspect

    src = inspect.getsource(fn).replace("\r", "")
    norm = "\n".join(line.rstrip() for line in src.split("\n")).strip()
    return hashlib.sha256(norm.encode()).hexdigest()[:16]


def _same(name: str, fn) -> bool:
    try:
        return bool(DIGESTS.get(name)) and _digest(fn) == DIGESTS[name]
    except (OSError, TypeError):
        return False


class GuardStats:
    def __init__(self):
        self.lock = threading.Lock()
        self.receiver_errors = 0
        self.action_errors = 0
        self.action_consecutive = 0
        self.cam_restarts = 0
        self.last_error = ""

    def line(self) -> str:
        return (
            f"guard: receiver errors {self.receiver_errors}, action errors {self.action_errors}, camera read"
            f" thread restarts {self.cam_restarts}" + (f"; last: {self.last_error}" if self.last_error else "")
        )


# ---------------------------------------------------------------- G2. the aggregation
def aggregate_snapshot_locked(self, incoming_actions, aggregate_fn=None):
    """LeRobot 0.6.2's RobotClient._aggregate_action_queues (robot_client.py:231-274) with the queue snapshot
    taken as a list inside action_queue_lock (the original iterates the live deque outside it)."""
    from queue import Queue

    from lerobot.async_inference.helpers import TimedAction

    if aggregate_fn is None:

        def aggregate_fn(x1, x2):
            return x2

    future_action_queue = Queue()
    with self.action_queue_lock:
        internal_queue = list(self.action_queue.queue)

    current_action_queue = {action.get_timestep(): action.get_action() for action in internal_queue}

    for new_action in incoming_actions:
        with self.latest_action_lock:
            latest_action = self.latest_action

        if new_action.get_timestep() <= latest_action:
            continue

        elif new_action.get_timestep() not in current_action_queue:
            future_action_queue.put(new_action)
            continue

        future_action_queue.put(
            TimedAction(
                timestamp=new_action.get_timestamp(),
                timestep=new_action.get_timestep(),
                action=aggregate_fn(current_action_queue[new_action.get_timestep()], new_action.get_action()),
            )
        )

    with self.action_queue_lock:
        self.action_queue = future_action_queue


# ---------------------------------------------------------------- G1. the receiver
def _receive_actions_guarded(rc, orig, stats: GuardStats):
    def receive_actions(self, verbose: bool = False) -> None:
        """LeRobot 0.6.2's receive_actions (robot_client.py:276-366), non-verbose path, plus a catch-all."""
        if verbose:  # the verbose logging branch is LeRobot's own (async_client never asks for it)
            return orig(self, verbose)
        self.start_barrier.wait()
        self.logger.info("Action receiving thread starting")

        while self.running:
            try:
                actions_chunk = self.stub.GetActions(rc.services_pb2.Empty())
                if len(actions_chunk.data) == 0:
                    continue

                timed_actions = rc.pickle.loads(actions_chunk.data)  # nosec - fast_host's decoder if patched

                if len(timed_actions) > 0:
                    received_device = timed_actions[0].get_action().device.type
                    self.logger.debug(f"Received actions on device: {received_device}")

                client_device = self.config.client_device
                if client_device != "cpu":
                    for timed_action in timed_actions:
                        if timed_action.get_action().device.type != client_device:
                            timed_action.action = timed_action.get_action().to(client_device)
                    self.logger.debug(f"Converted actions to device: {client_device}")
                else:
                    self.logger.debug(f"Actions kept on device: {client_device}")

                self.action_chunk_size = max(self.action_chunk_size, len(timed_actions))

                self._aggregate_action_queues(timed_actions, self.config.aggregate_fn)

                self.must_go.set()

            except rc.grpc.RpcError as e:
                self.logger.error(f"Error receiving actions: {e}")
            except Exception as e:  # noqa: BLE001 - G1: LeRobot's thread would die here (no more actions)
                with stats.lock:
                    stats.receiver_errors += 1
                    stats.last_error = f"receiver: {e!r}"
                self.logger.error(f"guard: receiver kept alive after {e!r} (chunk dropped)")
                time.sleep(0.01)

    receive_actions._fpga_guard = True
    return receive_actions


# ---------------------------------------------------------------- G3. the action tick
def _control_loop_action_guarded(orig, stats: GuardStats, max_consecutive: int):
    def control_loop_action(self, verbose: bool = False):
        try:
            out = orig(self, verbose)
        except Exception as e:  # noqa: BLE001 - G3: LeRobot's control loop would end (torque off on exit)
            with stats.lock:
                stats.action_errors += 1
                stats.action_consecutive += 1
                n = stats.action_consecutive
                stats.last_error = f"action: {e!r}"
            if n > max_consecutive:
                self.logger.error(f"guard: {n} consecutive action errors, giving up (LeRobot's behaviour)")
                raise
            self.logger.error(f"guard: action tick skipped after {e!r} ({n} in a row, limit {max_consecutive})")
            return None
        if stats.action_consecutive:
            with stats.lock:
                stats.action_consecutive = 0
        return out

    control_loop_action._fpga_guard = True
    return control_loop_action


# ---------------------------------------------------------------- G4. the camera read threads
def patch_camera_restart(stats: GuardStats, log=None) -> bool:
    """OpenCVCamera.read_latest restarts a dead read thread of an open camera from a helper thread."""
    try:
        from lerobot.cameras.opencv.camera_opencv import OpenCVCamera
    except Exception:  # noqa: BLE001 - no OpenCV camera support: nothing to guard
        return False
    if getattr(OpenCVCamera.read_latest, "_fpga_guard", False):
        return True
    orig = OpenCVCamera.read_latest
    state: dict = {}  # id(camera) -> [last restart (monotonic), restarts, restarting]
    lock = threading.Lock()
    log = log or logging.getLogger("robot_client").warning

    def name(cam) -> str:
        try:
            return str(cam)
        except Exception:  # noqa: BLE001
            return type(cam).__name__

    def restart(cam, key):
        try:
            cam._start_read_thread()
        except Exception as e:  # noqa: BLE001
            log(f"guard: {name(cam)} read thread restart failed: {e!r}")
        finally:
            with lock:
                state[key][2] = False

    def read_latest(self, *a, **kw):
        th = getattr(self, "thread", None)
        if (th is None or not th.is_alive()) and getattr(self, "stop_event", None) is not None:
            # stop_event is None once LeRobot stopped the thread itself (disconnect / _stop_read_thread)
            try:
                connected = self.is_connected
            except Exception:  # noqa: BLE001
                connected = False
            if connected:
                key, now = id(self), time.monotonic()
                with lock:
                    s = state.setdefault(key, [float("-inf"), 0, False])
                    go = not s[2] and s[1] < _CAM_RESTART_MAX and now - s[0] >= _CAM_RESTART_MIN_S
                    if go:
                        s[0], s[1], s[2] = now, s[1] + 1, True
                if go:
                    with stats.lock:
                        stats.cam_restarts += 1
                        stats.last_error = f"{name(self)} read thread dead"
                    log(f"guard: {name(self)} read thread died; restarting it ({state[key][1]}/{_CAM_RESTART_MAX})")
                    threading.Thread(target=restart, args=(self, key), name="cam-restart", daemon=True).start()
        return orig(self, *a, **kw)

    read_latest._fpga_guard = True
    read_latest._orig = orig
    OpenCVCamera.read_latest = read_latest
    return True


# ---------------------------------------------------------------- install
def patch_client_guard(rc=None, action_errors: int = 15, cameras: bool = True, force: bool = False) -> list[str]:
    """G1-G4 on LeRobot 0.6.2's robot_client module (in memory only). Call BEFORE fast_host.patch_obs_sender /
    continuity patches (they wrap _aggregate_action_queues and must wrap this one). Re-implemented methods
    are installed only if LeRobot's source is the 0.6.2 version mirrored here (force: anyway)."""
    if rc is None:
        from lerobot.async_inference import robot_client as rc
    RC = rc.RobotClient
    st = getattr(rc, "_fpga_guard_stats", None)
    if st is not None:
        return ["guard already installed"]
    st = rc._fpga_guard_stats = GuardStats()
    done = []
    if force or _same("RobotClient._aggregate_action_queues", RC._aggregate_action_queues):
        RC._aggregate_action_queues = aggregate_snapshot_locked
        done.append("aggregation snapshot under the queue lock")
    else:
        done.append("aggregation NOT patched (LeRobot's source differs from 0.6.2)")
    if force or _same("RobotClient.receive_actions", RC.receive_actions):
        RC.receive_actions = _receive_actions_guarded(rc, RC.receive_actions, st)
        done.append("receiver survives non-gRPC errors")
    else:
        done.append("receiver NOT patched (LeRobot's source differs from 0.6.2)")
    if action_errors > 0:
        # outermost, at the control loop's start: whatever control_loop_action the class has by then (LeRobot's,
        # or offgrid_capture's, installed after this) runs inside the guard, bound to this client
        real_loop = RC.control_loop

        def control_loop(self, task, verbose: bool = False):
            if not getattr(vars(self).get("control_loop_action"), "_fpga_guard", False):
                bound = type(self).control_loop_action.__get__(self)
                g = _control_loop_action_guarded(lambda _self, v=False: bound(v), st, action_errors)
                self.control_loop_action = g.__get__(self)
            return real_loop(self, task, verbose)

        RC.control_loop = control_loop
        done.append(f"up to {action_errors} consecutive action-tick errors skipped")
    if cameras and patch_camera_restart(st):
        done.append("dead camera read threads restarted")
    real_stop = RC.stop

    def stop(self):
        try:
            self.logger.info(st.line())
        except Exception:  # noqa: BLE001 - logging only
            pass
        return real_stop(self)

    RC.stop = stop
    return done


# ---------------------------------------------------------------- process settings (value-neutral)
def timer_1ms() -> str:
    """timeBeginPeriod(1) for this process (Windows): 1 ms timed waits (GIL hand-over, Condition.wait)."""
    import sys

    if sys.platform != "win32":
        return "timer resolution: not Windows, unchanged"
    import atexit
    import ctypes

    winmm = ctypes.WinDLL("winmm")
    if winmm.timeBeginPeriod(1) == 0:
        atexit.register(winmm.timeEndPeriod, 1)
        return "timer resolution 1 ms"
    return "timer resolution unchanged (timeBeginPeriod failed)"


def async_logging() -> str:
    """The root logger's handlers (LeRobot's console + file, init_logging) behind a QueueHandler: callers only
    enqueue the formatted record; one listener thread does the console / file I/O. Call after LeRobot's
    modules are imported (their get_logger runs init_logging at import, which clears the root handlers)."""
    import atexit
    import logging.handlers
    import queue

    root = logging.getLogger()
    if any(isinstance(h, logging.handlers.QueueHandler) for h in root.handlers):
        return "async logging already on"
    handlers = list(root.handlers)
    if not handlers:
        return "async logging: no handlers"
    q: queue.SimpleQueue = queue.SimpleQueue()
    listener = logging.handlers.QueueListener(q, *handlers, respect_handler_level=True)
    for h in handlers:
        root.removeHandler(h)
    root.addHandler(logging.handlers.QueueHandler(q))
    listener.start()
    atexit.register(listener.stop)
    return f"async logging ({len(handlers)} handler(s) on a listener thread)"
