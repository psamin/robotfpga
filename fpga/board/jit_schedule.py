"""Server-side just-in-time pipelining for LeRobot 0.6.2's policy server (serve_policy_fpga.py
--schedule jit).

The stock server runs one inference per GetActions call on Queue.get() (the OLDEST queued observation), and
the arm holds whenever the next chunk is late. This schedule keeps the FPGA busy back to back without changing
the model, the steps or a single action of a chunk (each chunk is still LeRobot's own _predict_action_chunk of
one observation, labelled with that observation's timestep and timestamp):

  1. SendObservations keeps only the NEWEST observation (one slot; LeRobot's already-predicted-timestep and
     policy-loaded checks stay, the joint-similarity filter is off as with --inflight > 1);
  2. the scheduler takes that slot just in time: when the FPGA is expected to free (the running list's
     start + the measured F, plus any job queued behind it) minus the measured ARM pre-processing time, so
     chunk n+1's pre-processing ends as chunk n's list ends and its list starts at once; chunk n's ARM
     post-processing and reply pickle run in their own thread, overlapped with chunk n+1's FPGA run;
  3. finished chunks wait in a one-deep outbox (pickled, newest timestep wins) until the client's GetActions
     takes them; a GetActions that finds the outbox empty waits for the next chunk (obs_queue_timeout, then
     Empty, as LeRobot does when no observation came).

The engine still runs exactly one command list at a time (cmdlist.ListRuntime's single engine thread, FIFO);
at most K jobs (--inflight, <= --arenas) are between "observation taken" and "reply ready". The times come
from ListRuntime.on_event ("submit": inputs written, "start"/"end": the list on the engine); without those
events the initial estimates are used as they are.

JitCore is the clock-free decision logic (unit-tested with a fake clock, fpga/board/test_jit_schedule.py);
JitScheduler runs it with threads and a real clock; patch_policy_server_jit wires it into LeRobot's
PolicyServer class (no LeRobot file is modified)."""

from __future__ import annotations

import pickle  # nosec - same trust model as LeRobot's gRPC transport (localhost only)
import threading
import time
from dataclasses import dataclass, field

DEFAULT_PRE_S = 0.036  # ARM pre-processing per chunk, board (build/brief/board/arm_cost.md, server mode)
DEFAULT_FPGA_S = 0.706  # F at 250 MHz, contract_plan time model (not measured on silicon); learned when run
DEFAULT_MARGIN_S = 0.004  # start the pre-processing this much earlier than strictly needed (pre jitter)
DEFAULT_ALPHA = 0.3  # EMA weight of a new F / pre measurement


@dataclass
class JitJob:
    jid: int
    obs: object
    ts: int
    gen: int
    t_offer: float  # the observation reached the server
    t_take: float  # the scheduler took it (pre-processing starts)
    t_submit: float | None = None  # inputs written, list queued for the engine
    t_start: float | None = None  # the list started on the engine
    t_end: float | None = None  # the list ended
    t_done: float | None = None  # post-processed and pickled (reply ready)
    ok: bool = True
    info: dict = field(default_factory=dict)


class JitCore:
    """The scheduling decisions, with every time passed in (no clock, no threads)."""

    def __init__(
        self,
        k: int = 2,
        pre_s: float = DEFAULT_PRE_S,
        fpga_s: float = DEFAULT_FPGA_S,
        margin_s: float = DEFAULT_MARGIN_S,
        alpha: float = DEFAULT_ALPHA,
        learn: bool = True,
        stale_s: float = 0.0,
        stale_wait_s: float = 0.0,
    ):
        assert k >= 1
        self.k, self.margin, self.alpha, self.learn = k, margin_s, alpha, learn
        # stale guard (opt-in, scheduling only): at the take time, a slot whose observation was offered more than
        # stale_s ago means this period's captures have not arrived yet (board soak 2026-11-24: 1 take of 1585 was
        # 667 ms old, every other one <= 80 ms; that one chunk held the arm 19 ticks). Then wait up to stale_wait_s
        # for a newer offer (it replaces the slot and is taken at once); after that, take what is there. 0 = off.
        self.stale_s, self.stale_wait_s = stale_s, stale_wait_s
        self._stale_since: float | None = None
        self.stale_waits = 0  # takes delayed for a fresher observation
        self.stale_fresh = 0  # ... of which a fresher observation arrived in time
        self.stale_gave_up = 0  # ... of which none arrived: the stale observation was taken
        self.pre_est, self.fpga_est = pre_s, fpga_s
        self.n_pre = self.n_fpga = 0
        self.gen = 0
        self.next_jid = 0
        self.latest: tuple | None = None  # (obs, ts, t_offer)
        self.jobs: dict[int, JitJob] = {}  # taken, reply not ready yet (in flight)
        self.outbox: tuple | None = None  # (ts, payload, job)
        self.dropped_obs = 0  # observations replaced in the slot before being taken
        self.dropped_replies = 0  # finished chunks replaced in the outbox before GetActions took them
        self.history: list[JitJob] = []  # finished jobs (bounded)
        self.last_end: float | None = None  # the engine's last list end (any job)

    # ------------------------------------------------------------ inputs
    def offer(self, obs, ts: int, now: float) -> bool:
        """A new observation: it replaces the slot unless it is older than the one there."""
        if self.latest is not None:
            if ts < self.latest[1]:
                return False
            self.dropped_obs += 1
        self.latest = (obs, ts, now)
        return True

    def reset(self) -> None:
        """A new client (LeRobot's _reset_server): forget the slot and the outbox; jobs in flight finish but
        their replies are discarded (an older generation)."""
        self.gen += 1
        self.latest, self.outbox = None, None
        self._stale_since = None

    # ------------------------------------------------------------ the decision
    def expected_free(self, now: float) -> float:
        """When the engine is expected to have finished every list taken so far (FIFO, one at a time)."""
        e = float("-inf")
        for j in sorted(self.jobs.values(), key=lambda j: j.jid):
            if j.t_end is not None:
                continue
            if j.t_start is not None:
                e = j.t_start + self.fpga_est
            else:
                ready = j.t_submit if j.t_submit is not None else j.t_take + self.pre_est
                e = max(e, ready) + self.fpga_est
        return max(e, now)

    def take_time(self, now: float) -> float:
        """The earliest time the next observation should be taken: its pre-processing then ends when the
        engine frees."""
        return self.expected_free(now) - self.pre_est - self.margin

    def poll(self, now: float) -> tuple[JitJob | None, float | None]:
        """(job to start now, None) or (None, time to poll again; None = wait for the next event)."""
        if self.latest is None or len(self.jobs) >= self.k:
            return None, None
        t_ok = self.take_time(now)
        if t_ok > now:
            return None, t_ok
        obs, ts, t_offer = self.latest
        if self.stale_s > 0 and self.stale_wait_s > 0:
            if now - t_offer > self.stale_s:
                if self._stale_since is None:
                    self._stale_since = now
                    self.stale_waits += 1
                if now - self._stale_since < self.stale_wait_s:
                    return None, self._stale_since + self.stale_wait_s  # a newer offer wakes the loop earlier
                self.stale_gave_up += 1
            elif self._stale_since is not None:
                self.stale_fresh += 1
            self._stale_since = None
        self.latest = None
        j = JitJob(self.next_jid, obs, ts, self.gen, t_offer, now)
        self.next_jid += 1
        self.jobs[j.jid] = j
        return j, None

    # ------------------------------------------------------------ job progress
    def _ema(self, old: float, new: float, n: int) -> float:
        return new if n == 0 else (1 - self.alpha) * old + self.alpha * new

    def submitted(self, jid: int, now: float) -> None:
        j = self.jobs.get(jid)
        if j is None or j.t_submit is not None:
            return
        j.t_submit = now
        if self.learn:
            self.pre_est = self._ema(self.pre_est, now - j.t_take, self.n_pre)
            self.n_pre += 1

    def started(self, jid: int, now: float) -> None:
        j = self.jobs.get(jid)
        if j is not None and j.t_start is None:
            j.t_start = now
            if self.last_end is not None:
                j.info["engine_idle_before_s"] = now - self.last_end

    def ended(self, jid: int, now: float, ok: bool = True) -> None:
        """ok False (the engine failed the chunk): its time is not a chunk's F (a --split-start chunk aborted at
        its yield after ~40 ms, a gate timeout after 5 s, an IP timeout after 30 s), so fpga_est does not learn it."""
        j = self.jobs.get(jid)
        if j is None or j.t_end is not None:
            return
        j.t_end = self.last_end = now
        if self.learn and ok and j.t_start is not None:
            self.fpga_est = self._ema(self.fpga_est, now - j.t_start, self.n_fpga)
            self.n_fpga += 1

    def finished(self, jid: int, payload, now: float) -> bool:
        """The reply of job jid is ready (payload None: it failed). Returns True if it went to the outbox."""
        j = self.jobs.pop(jid, None)
        if j is None:
            return False
        j.t_done = now
        if j.t_end is None:  # no engine events (a backend without on_event): treat the end as now
            j.t_end = now
        j.ok = payload is not None
        j.obs = None  # history keeps timings only: 256 pinned 1.84 MB observations would be ~470 MB on the 4 GB board
        self.history.append(j)
        del self.history[:-256]
        if payload is None or j.gen != self.gen:
            return False
        if self.outbox is not None:
            if self.outbox[0] > j.ts:  # never replace a newer chunk by an older one
                self.dropped_replies += 1
                return False
            self.dropped_replies += 1
        self.outbox = (j.ts, payload, j)
        return True

    def take_result(self):
        """The waiting reply (and its job), or (None, None)."""
        if self.outbox is None:
            return None, None
        _, payload, j = self.outbox
        self.outbox = None
        return payload, j


class JitScheduler:
    """JitCore with a scheduler thread, one worker thread per job, and a real clock.

    run(obs) -> payload runs a whole job (LeRobot's _predict_action_chunk + the reply pickle) in a worker
    thread; inside it, the runtime's on_event callbacks (self.runtime_event) are mapped to the job by thread.
    on_result(job, payload), if given, sees every finished job (selftest), besides the outbox."""

    def __init__(
        self,
        run,
        *,
        k: int = 2,
        pre_s: float = DEFAULT_PRE_S,
        fpga_s: float = DEFAULT_FPGA_S,
        margin_s: float = DEFAULT_MARGIN_S,
        alpha: float = DEFAULT_ALPHA,
        clock=time.perf_counter,
        log=None,
        on_result=None,
        thread_init=None,
        stale_s: float = 0.0,
        stale_wait_s: float = 0.0,
    ):
        """thread_init(): called first in every job thread (serve_policy_fpga.py --cpu-split: the thread's CPU
        affinity, which the OpenMP team torch creates for that thread inherits)."""
        self.run, self.clock, self.log, self.on_result = run, clock, log, on_result
        self.thread_init = thread_init
        self.core = JitCore(k, pre_s, fpga_s, margin_s, alpha, stale_s=stale_s, stale_wait_s=stale_wait_s)
        self.cv = threading.Condition()
        self._tls = threading.local()
        self._ids: dict[int, int] = {}  # id(runtime job) -> jid
        self._stop = False
        self.engine_jobs = 0  # lists on the engine right now (must stay <= 1)
        self.max_engine_jobs = 0
        self._thread = threading.Thread(target=self._loop, name="jit-scheduler", daemon=True)
        self._thread.start()

    # ------------------------------------------------------------ LeRobot side
    def offer(self, obs) -> bool:
        with self.cv:
            ok = self.core.offer(obs, int(obs.get_timestep()), self.clock())
            self.cv.notify_all()
        return ok

    def result(self, timeout: float | None):
        """The next reply payload: the outbox at once, else wait for the next one (None at the timeout)."""
        deadline = None if timeout is None else self.clock() + timeout
        with self.cv:
            while True:
                payload, j = self.core.take_result()
                if payload is not None:
                    if j is not None:
                        j.info["t_taken_by_client"] = self.clock()
                    return payload
                if self._stop:
                    return None
                left = None if deadline is None else deadline - self.clock()
                if left is not None and left <= 0:
                    return None
                self.cv.wait(left)

    def reset(self) -> None:
        with self.cv:
            self.core.reset()
            self.cv.notify_all()

    def stop(self) -> None:
        with self.cv:
            self._stop = True
            self.cv.notify_all()
        self._thread.join(5)

    # ------------------------------------------------------------ runtime side (ListRuntime.on_event)
    def runtime_event(self, kind: str, job) -> None:
        now = self.clock()
        with self.cv:
            if kind == "submit":
                jid = getattr(self._tls, "jid", None)
                if jid is None:  # a call that is not one of ours (selftest replay, ...)
                    return
                self._ids[id(job)] = jid
                self.core.submitted(jid, now)
            else:
                jid = self._ids.get(id(job))
                if jid is None:
                    return
                if kind == "start":
                    self.engine_jobs += 1
                    self.max_engine_jobs = max(self.max_engine_jobs, self.engine_jobs)
                    self.core.started(jid, now)
                elif kind == "end":
                    self.engine_jobs -= 1
                    self._ids.pop(id(job), None)
                    self.core.ended(jid, now, ok=getattr(job, "error", None) is None)
                elif kind in ("gate", "yield", "resume"):  # --split-start (cmdlist.run_split): timing only
                    j = self.core.jobs.get(jid)
                    if j is not None:
                        j.info.setdefault(f"t_{kind}", now)
            self.cv.notify_all()

    # ------------------------------------------------------------ threads
    def _loop(self) -> None:
        with self.cv:
            while not self._stop:
                job, wake = self.core.poll(self.clock())
                if job is not None:
                    name = f"jit-job-{job.jid}"
                    threading.Thread(target=self._work, args=(job,), name=name, daemon=True).start()
                    continue
                self.cv.wait(None if wake is None else max(0.0, wake - self.clock()))

    def _work(self, job: JitJob) -> None:
        self._tls.jid = job.jid
        payload = None
        try:
            if self.thread_init is not None:
                self.thread_init()
            payload = self.run(job.obs)
        except BaseException as e:  # noqa: BLE001 - LeRobot's GetActions logs and returns Empty too
            job.info["error"] = f"{type(e).__name__}: {e}"
            if self.log:
                self.log(f"jit job {job.jid} (observation #{job.ts}) failed: {job.info['error']}")
        finally:
            self._tls.jid = None
        with self.cv:
            queued = self.core.finished(job.jid, payload, self.clock())
            self.cv.notify_all()
        if self.on_result is not None:
            self.on_result(job, payload)
        if self.log and payload is not None:
            self.log(job_line(job, self.core, queued))


def job_line(j: JitJob, core: JitCore, queued: bool) -> str:
    def ms(a, b):
        return "?" if a is None or b is None else f"{1e3 * (b - a):.1f}"

    idle = j.info.get("engine_idle_before_s")
    idle_ms = "?" if idle is None else f"{1e3 * idle:.1f}"
    split = ""
    if "t_gate" in j.info:  # --split-start: camera 2 + rest written (gate), camera 1's records done (yield)
        g, y, r = (j.info.get(f"t_{k}") for k in ("gate", "yield", "resume"))
        stall = "?" if g is None or y is None else f"{1e3 * max(0.0, g - y):.1f}"
        split = (
            f"; split: rest written {ms(j.t_submit, g)} ms after submit, camera 1 part {ms(j.t_start, y)} ms on"
            f" the engine, resumed {ms(y, r)} ms after its yield (stall {stall} ms)"
        )
    return (
        f"jit chunk #{j.ts}: obs age at take {ms(j.t_offer, j.t_take)} ms, pre {ms(j.t_take, j.t_submit)} ms,"
        f" engine wait {ms(j.t_submit, j.t_start)} ms, FPGA {ms(j.t_start, j.t_end)} ms, post"
        f" {ms(j.t_end, j.t_done)} ms, engine idle before it {idle_ms} ms"
        f"{'' if queued else ' (not queued: stale or replaced)'}; F est {1e3 * core.fpga_est:.1f} ms, pre est"
        f" {1e3 * core.pre_est:.1f} ms{split}"
    )


def patch_policy_server_jit(ps, k: int = 2, **sched_kw) -> None:
    """LeRobot 0.6.2's PolicyServer class (async_inference/policy_server.py) on the just-in-time schedule:
    each server gets a JitScheduler (self._jit); SendObservations' _enqueue_observation offers to its
    newest-observation slot (LeRobot's filter order: must_go or no previous, else the predicted-timestep
    check and the policy-loaded error; the similarity filter is off); GetActions returns the outbox (or waits
    for the next chunk up to obs_queue_timeout, then Empty); _reset_server also resets the scheduler. A job is
    LeRobot's own _predict_action_chunk(obs) + pickle.dumps, with the timestep added to the predicted set when
    taken.
    The stock GetActions' inference_latency sleep (a rate limit for fast policies) does not apply: replies
    are paced by the FPGA."""
    not_loaded = getattr(
        ps,
        "_POLICY_NOT_LOADED",
        "No policy loaded: SendPolicyInstructions must be received before running inference",
    )
    init, reset = ps.PolicyServer.__init__, ps.PolicyServer._reset_server
    pb2 = getattr(ps, "services_pb2", None)

    def __init__(self, config):  # noqa: N807
        init(self, config)
        log = getattr(self, "logger", None)

        def run(obs):
            with self._predicted_timesteps_lock:
                self._predicted_timesteps.add(obs.get_timestep())
            if hasattr(obs, "load"):  # lazy_obs.LazyObservation (--lazy-obs): unpickled only now, when taken
                obs = obs.load()
            return pickle.dumps(self._predict_action_chunk(obs))  # nosec

        self._jit = JitScheduler(run, k=k, log=log.info if log else None, **sched_kw)

    def _reset_server(self):
        reset(self)
        jit = getattr(self, "_jit", None)
        if jit is not None:
            jit.reset()

    def _obs_sanity_checks(self, obs, previous_obs):  # LeRobot's checks minus observations_similar
        with self._predicted_timesteps_lock:
            if obs.get_timestep() in self._predicted_timesteps:
                return False
        if self.lerobot_features is None:
            raise RuntimeError(not_loaded)
        return True

    def _enqueue_observation(self, obs):
        prev = self.last_processed_obs
        if obs.must_go or prev is None or self._obs_sanity_checks(obs, prev):
            return self._jit.offer(obs)
        return False

    def GetActions(self, request, context):  # noqa: N802
        payload = self._jit.result(self.config.obs_queue_timeout)
        if payload is None:
            return pb2.Empty()
        return pb2.Actions(data=payload)

    ps.PolicyServer.__init__ = __init__
    ps.PolicyServer._reset_server = _reset_server
    ps.PolicyServer._obs_sanity_checks = _obs_sanity_checks
    ps.PolicyServer._enqueue_observation = _enqueue_observation
    ps.PolicyServer.GetActions = GetActions
    ps.PolicyServer._fpga_schedule = "jit"


def attach_runtime(server, rt) -> None:
    """Route a ListRuntime's engine events to the server's scheduler (after every policy (re)load)."""
    rt.on_event = server._jit.runtime_event


def jit_check(policy, frames: list[dict], expect: list, k: int = 2, timeout: float = 3600.0) -> dict:
    """The replay frames through a JitScheduler on the installed list runtime (selftest): every chunk must
    equal the one-at-a-time chunk bit for bit, at most one list on the engine at a time, and (k > 1) the next
    frame's pre-processing overlapped with the running list (engine gaps reported). Each frame is offered as
    soon as the previous one was taken, so the scheduler always has a newest observation."""
    import torch

    rt = policy._fpga_list_runtime
    got: dict[int, object] = {}
    done = threading.Event()

    class _Obs:
        def __init__(self, i):
            self.i = i

        def get_timestep(self):
            return self.i

    def run(obs):
        d = frames[obs.i]
        return policy.predict_action_chunk(dict(d["batch"]), noise=d["noise"])

    def on_result(job, payload):
        got[job.ts] = payload
        if len(got) == len(frames):
            done.set()

    sched = JitScheduler(run, k=k, on_result=on_result, fpga_s=0.0, pre_s=0.0)
    prev = getattr(rt, "on_event", None)
    rt.on_event = sched.runtime_event
    t0 = time.perf_counter()
    try:
        for i in range(len(frames)):
            sched.offer(_Obs(i))
            while sched.core.latest is not None and not done.is_set():
                time.sleep(0.001)
        done.wait(timeout)
    finally:
        rt.on_event = prev
        sched.stop()
    wall = time.perf_counter() - t0
    hist = sorted(sched.core.history, key=lambda j: j.jid)
    gaps = [
        round(b.t_start - a.t_end, 4)
        for a, b in zip(hist, hist[1:], strict=False)
        if a.t_end is not None and b.t_start is not None
    ]
    equal = [bool(got.get(i) is not None and torch.equal(got[i], e)) for i, e in enumerate(expect)]
    return {
        "k": k,
        "frames": [int(d["frame"]) for d in frames],
        "bit_equal_to_sequential": equal,
        "max_engine_jobs": sched.max_engine_jobs,
        "engine_gaps_s": gaps,
        "fpga_s": [None if j.t_start is None else round(j.t_end - j.t_start, 4) for j in hist],
        "pre_s": [None if j.t_submit is None else round(j.t_submit - j.t_take, 4) for j in hist],
        "wall_s": round(wall, 2),
        "ok": all(equal) and sched.max_engine_jobs == 1,
    }
