"""serve_policy_fpga.py --keep-policy: fast, safe reconnect of the board's policy server.

LeRobot 0.6.2's robot client sends SendPolicyInstructions on every connect (RobotClient.start: Ready, then
the instructions), and the stock server loads the policy again each time: from_pretrained, the processors
and, on the list path, a new ListRuntime that packs every weight again (2.5-4 min on the KR260). Two such
calls at once (a second client while the first one loads) share server.policy and serve_policy_fpga._RT; on
the board that once ran 629 s and failed (TypeError: Got unsupported ScalarType BFloat16 in
build_smolvla._weights), and the server had to be restarted.

KeepPolicy.handle (around serve_policy_fpga's instructions handler, opt-in):
  1. One SendPolicyInstructions at a time (a lock). A second one waits for the first (up to wait_s); if its
     client goes away while it waits (context.is_active() False) it returns without loading anything; at
     the deadline it is aborted with ABORTED (not UNAVAILABLE: LeRobot's client channel retries
     UNAVAILABLE and DEADLINE_EXCEEDED by itself, up to 5 attempts). Never two loads in parallel.
  2. Instructions equal to those of the last SUCCESSFUL load (every RemotePolicyConfig field and extra
     attribute, the device normalized to "cpu" as the server always does), of a checkpoint whose files are
     unchanged (path, size and mtime of every file), keep the loaded policy, processors and ListRuntime;
     reset_kept then puts back the per-episode state a fresh load starts from:
       - the previous client's chunks still in flight finish first (Ready's reset already discards their
         replies: an older jit generation), and the engine is idle;
       - SmolVLAPolicy.reset() (its action queue), the pre/post pipelines' reset() and their steps' per-call
         transition (a fresh step has none);
       - the list runtime's free arenas back in order 0..n-1 (as a new runtime hands them out);
       - the server fields LeRobot's load sets (device, policy_type, lerobot_features, actions_per_chunk)
         and the compact-reply flag (fast_host), from this request;
     and everything serve_policy_fpga runs after a load (the tokenizer cache, the thread-count check, the
     jit's engine events, a new --spec-pre speculator) runs as after a fresh load.
     Anything else (other instructions, changed checkpoint files, no or a failed previous load, a replaced
     policy, a closed runtime) is the full load, exactly as without --keep-policy, under the same lock.

Not reset, as with a fresh load or by design (build/brief/l11/reconnect.md): the jit's learned F / pre
estimates and LeRobot's last_processed_obs (per server: a fresh load keeps them too), the tokenizer and
language-row caches of --fast-pre (keyed by their whole input: same values), the coarse-wait history (timing
only). A fresh load draws from torch's global RNG (module init), a kept policy does not: the noise is a new
random draw either way, and for the same RNG state the chunks are bit-equal (test_keep_policy.py).
"""

from __future__ import annotations

import contextlib
import copy
import os
import pickle  # nosec - same trust model as LeRobot's gRPC transport (localhost only)
import threading
import time
from pathlib import Path

DEFAULT_WAIT_S = 900.0  # a waiting SendPolicyInstructions gives up after this (a full board load: 2.5-4 min)
DEFAULT_DRAIN_S = 60.0  # in-flight chunks of the previous client must finish within this (runtime without
#                          close_timeout); the board's ListRuntime: its IP timeout + 10 s


def instructions_key(specs):
    """The policy instructions as compared for a keep: the type and every attribute (RemotePolicyConfig's
    fields and anything a client added, e.g. fast_host's fpga_fast_reply), device as the server uses it."""
    d = getattr(specs, "__dict__", None)
    if d is None:
        return None
    d = copy.deepcopy(dict(d))
    d["device"] = "cpu"  # serve_policy_fpga forces it before every load: the loaded state does not depend on it
    return (type(specs).__module__, type(specs).__qualname__, d)


def same_key(a, b) -> bool:
    if a is None or b is None:
        return False
    try:
        return bool(a == b)
    except Exception:  # noqa: BLE001 - e.g. an array inside: not provably equal, load
        return False


def key_diff(a, b) -> list[str]:
    """The instruction fields that differ (the log says why a connect reloads)."""
    if a is None or b is None:
        return ["(not comparable)"]
    out = [] if a[:2] == b[:2] else ["(type)"]
    miss = object()
    for k in sorted(set(a[2]) | set(b[2])):
        try:
            eq = bool(a[2].get(k, miss) == b[2].get(k, miss))
        except Exception:  # noqa: BLE001
            eq = False
        if not eq:
            out.append(k)
    return out


def checkpoint_dir(name_or_path: str) -> Path | None:
    """The checkpoint directory: the path itself, or the local Hugging Face snapshot (offline)."""
    p = Path(name_or_path)
    if p.is_dir():
        return p
    try:
        from huggingface_hub import snapshot_download

        return Path(snapshot_download(name_or_path, local_files_only=True))
    except Exception:  # noqa: BLE001 - unknown: never keep
        return None


def checkpoint_fingerprint(name_or_path: str):
    """(resolved dir, ((relative path, size, mtime_ns), ...)) of every file under the checkpoint, or None."""
    p = checkpoint_dir(name_or_path)
    if p is None:
        return None
    try:
        files = []
        for f in sorted(p.rglob("*")):
            if f.is_file():
                st = f.stat()  # follows the HF cache's symlinks to the blobs
                files.append((f.relative_to(p).as_posix(), st.st_size, st.st_mtime_ns))
        return (str(p.resolve()), tuple(files)) if files else None
    except OSError:
        return None


def _peer(context) -> str:
    try:
        return context.peer()
    except Exception:  # noqa: BLE001
        return "?"


def _active(context) -> bool:
    f = getattr(context, "is_active", None)
    if f is None:
        return True
    try:
        return bool(f())
    except Exception:  # noqa: BLE001
        return True


# ---------------------------------------------------------------- the per-episode reset of a kept policy
def inflight(server, rt) -> int:
    """The previous client's chunks still running: jit jobs between "taken" and "reply ready", or arenas out
    of the runtime's free queue, whichever is more (one job holding an arena counts once); 0 = idle."""
    jobs = arenas = 0
    jit = getattr(server, "_jit", None)
    if jit is not None:
        jobs = len(jit.core.jobs)
    if rt is not None and getattr(rt, "arenas", None) is not None:
        arenas = len(rt.arenas) - rt.free.qsize()
    return max(jobs, arenas)


def reset_pipeline(proc) -> None:
    """A processor pipeline as a freshly built one starts: every stateful step's reset() (the pipeline's own
    reset) and no per-call transition left on a step (ProcessorStep._current_transition, a class default)."""
    if proc is None:
        return
    r = getattr(proc, "reset", None)
    if callable(r):
        r()
    for step in getattr(proc, "steps", None) or []:
        d = getattr(step, "__dict__", None)
        if d is not None:
            d.pop("_current_transition", None)


def arenas_in_order(rt) -> bool:
    """The runtime's free arenas back in order 0..n-1 (all must be free). True if reordered."""
    if rt is None or getattr(rt, "arenas", None) is None:
        return False
    got = []
    while True:
        try:
            got.append(rt.free.get_nowait())
        except Exception:  # noqa: BLE001 - queue.Empty
            break
    for a in sorted(got, key=lambda a: a.k):
        rt.free.put(a)
    return len(got) == len(rt.arenas)


def reset_kept(server, specs, rt, ps=None, drain_s: float | None = None, log=None):
    """The kept policy's per-episode state as after a fresh load (module doc, 2). Returns LeRobot's reply
    (services_pb2.Empty()). Raises RuntimeError if the previous client's chunks do not finish in time
    (nothing is changed then; a retry keeps or reloads)."""
    if ps is None:
        from lerobot.async_inference import policy_server as ps
    log = log or (lambda m: print(m, flush=True))
    t0 = time.perf_counter()
    jit = getattr(server, "_jit", None)
    limit = drain_s if drain_s is not None else getattr(rt, "close_timeout", DEFAULT_DRAIN_S)
    deadline = time.monotonic() + limit
    n0 = inflight(server, rt)
    while True:
        with jit.cv if jit is not None else contextlib.nullcontext():
            if inflight(server, rt) == 0:  # under the scheduler's lock: no new take until the reset is done
                server.policy.reset()
                reset_pipeline(getattr(server, "preprocessor", None))
                reset_pipeline(getattr(server, "postprocessor", None))
                ordered = arenas_in_order(rt)
                server.device = specs.device
                server.policy_type = specs.policy_type
                server.lerobot_features = specs.lerobot_features
                server.actions_per_chunk = specs.actions_per_chunk
                fast = _fast_reply(server, specs)
                break
        if time.monotonic() >= deadline:
            raise RuntimeError(
                f"--keep-policy: {inflight(server, rt)} chunk(s) of the previous client still in flight after"
                f" {limit:.0f} s; nothing changed (retry; if it persists, restart the policy server)"
            )
        time.sleep(0.005)
    log(
        f"--keep-policy: kept the loaded policy, processors and command list ({n0} chunk(s) of the previous"
        f" client drained); per-episode state reset (policy queues, pipelines, arenas"
        f" {'in order' if ordered else 'as they were'}) in {time.perf_counter() - t0:.2f} s"
        + ("" if fast is None else f"; reply format: {'compact' if fast else 'LeRobot'}")
    )
    return ps.services_pb2.Empty()


def _fast_reply(server, specs):
    """fast_host's compact-reply decision for this client (its SendPolicyInstructions wrapper is not called
    on a keep), or None when that wrapper is not installed."""
    if not getattr(type(server), "_fpga_fast_reply_patched", False):
        return None
    from fpga.board.fast_host import CLIENT_ATTR, WIRE_VERSION

    server._fpga_fast_reply = WIRE_VERSION in (getattr(specs, CLIENT_ATTR, None) or [])
    return server._fpga_fast_reply


# ---------------------------------------------------------------- one at a time + the keep decision
class KeepPolicy:
    """The lock and the keep decision around a SendPolicyInstructions handler.

    handle(server, request, context, load) calls load(server, request, context, keep) with the lock held;
    keep True: the handler must reset_kept instead of loading (serve_policy_fpga.load_policy). runtime(): the
    current ListRuntime (serve_policy_fpga._RT)."""

    def __init__(self, ps, runtime, wait_s: float = DEFAULT_WAIT_S, poll_s: float = 1.0, log=None,
                 fingerprint=checkpoint_fingerprint):  # fmt: skip
        self.ps, self.runtime, self.wait_s, self.poll_s = ps, runtime, wait_s, poll_s
        self.log = log or (lambda m: print(m, flush=True))
        self.fingerprint = fingerprint
        self.lock = threading.Lock()
        self.loaded = None  # the last successful load: key, fingerprint, policy, runtime
        self.save_to = None  # --keep-policy-file: each successful full load's request bytes are written here
        self.n = dict.fromkeys(("loads", "kept", "waited", "gone", "timeouts", "failed", "not_running"), 0)
        self.active = self.max_active = 0  # handlers past the lock (must stay <= 1)

    def why_not_keep(self, server, key, fp) -> str | None:
        last = self.loaded
        if last is None:
            return "no successful load before (first connect, or the previous load failed)"
        if not same_key(key, last["key"]):
            return f"other policy instructions than the loaded ones: {', '.join(key_diff(key, last['key']))}"
        if fp is None:
            return "the checkpoint's files were not found locally"
        if fp != last["fp"]:
            return "the checkpoint's files changed since the load"
        if getattr(server, "policy", None) is not last["policy"]:
            return "the server's policy object was replaced"
        rt = self.runtime()
        if rt is None or rt is not last["rt"] or getattr(rt, "_closed", False):
            return "the command-list runtime was closed or replaced"
        if getattr(server.policy, "_fpga_list_runtime", None) is not rt:
            return "the policy does not run on the current command list"
        return None

    def _acquire(self, context) -> str:
        if self.lock.acquire(blocking=False):
            return "ok"
        self.n["waited"] += 1
        self.log(
            f"--keep-policy: SendPolicyInstructions from {_peer(context)} waits: another policy load is in"
            f" progress (one at a time, up to {self.wait_s:.0f} s)"
        )
        deadline = time.monotonic() + self.wait_s
        while True:
            if self.lock.acquire(timeout=max(0.0, min(self.poll_s, deadline - time.monotonic()))):
                if _active(context):
                    return "ok"
                self.lock.release()
                return "gone"
            if not _active(context):
                return "gone"
            if time.monotonic() >= deadline:
                return "timeout"

    def handle(self, server, request, context, load):
        got = self._acquire(context)
        if got == "gone":
            self.n["gone"] += 1
            self.log(f"--keep-policy: the client {_peer(context)} went away while waiting: nothing loaded")
            return self.ps.services_pb2.Empty()
        if got == "timeout":
            self.n["timeouts"] += 1
            msg = f"another policy load is still in progress after {self.wait_s:.0f} s: retry later"
            self.log(f"--keep-policy: SendPolicyInstructions from {_peer(context)} rejected: {msg}")
            abort = getattr(context, "abort", None)
            if abort is not None:
                import grpc

                abort(grpc.StatusCode.ABORTED, msg)  # raises: the RPC ends with that status (not retried)
            raise RuntimeError(msg)
        try:
            self.active += 1
            self.max_active = max(self.max_active, self.active)
            if not server.running:  # LeRobot's own first check: it ignores the instructions (loads nothing)
                self.n["not_running"] += 1
                server.logger.warning("Server is not running. Ignoring policy instructions.")
                return self.ps.services_pb2.Empty()
            specs = pickle.loads(request.data)  # nosec (localhost-only server, same trust as LeRobot's)
            key = instructions_key(specs)
            fp = self._fingerprint(specs.pretrained_name_or_path)
            why = self.why_not_keep(server, key, fp)
            keep = why is None
            self.log(
                "--keep-policy: same instructions, same checkpoint files: keeping the loaded policy"
                if keep
                else f"--keep-policy: full load ({why})"
            )
            self.loaded = None  # until this load (or keep) has finished
            try:
                out = load(server, request, context, keep)
            except BaseException:
                self.n["failed"] += 1
                raise
            self.loaded = {"key": key, "fp": fp, "policy": server.policy, "rt": self.runtime()}
            self.n["kept" if keep else "loads"] += 1
            if not keep and self.save_to:
                self._save(request.data)
            return out
        finally:
            self.active -= 1
            self.lock.release()

    def stats(self) -> str:
        return ", ".join(f"{k} {v}" for k, v in self.n.items())

    def _fingerprint(self, name_or_path):
        """The checkpoint's fingerprint without the --keep-policy-file (and its .tmp) if it lies inside the
        checkpoint directory (else each save would look like a changed checkpoint)."""
        fp = self.fingerprint(name_or_path)
        if fp is None or not self.save_to:
            return fp
        try:
            p = Path(self.save_to).resolve()
            skip = {p, p.with_name(p.name + ".tmp")}
            files = tuple(f for f in fp[1] if (Path(fp[0]) / f[0]).resolve() not in skip)
        except (OSError, TypeError, IndexError):
            return fp
        return (fp[0], files) if files else None

    def _save(self, data: bytes) -> None:
        """The instructions of this successful load, for --preload at the next server start (atomic)."""
        try:
            p = Path(self.save_to)
            tmp = p.with_name(p.name + ".tmp")
            tmp.write_bytes(data)
            os.replace(tmp, p)
            self.log(f"--keep-policy: these instructions saved to {p} (--preload loads them at the next start)")
        except OSError as e:
            self.log(f"--keep-policy: could not save the instructions to {self.save_to}: {e}")

    def preload(self, server, path) -> threading.Thread | None:
        """--preload: load the instructions saved in path (by --keep-policy-file) now, in a thread, through the
        server's own SendPolicyInstructions (this lock: a client connecting meanwhile waits, then keeps if its
        instructions are the same). The file is the server's own pickle of a client's RemotePolicyConfig (the
        same trust as LeRobot's gRPC requests: localhost / root only)."""
        p = Path(path)
        if not p.is_file():
            self.log(f"--preload: no saved instructions at {p}: the first client connect loads the policy")
            return None
        req = _Request(p.read_bytes())

        def run():
            try:
                self.log(f"--preload: loading the instructions saved in {p} (a client connecting now waits)")
                server.SendPolicyInstructions(req, PreloadContext())
            except BaseException as e:  # noqa: BLE001 - the first client connect then loads
                self.log(f"--preload: failed ({type(e).__name__}: {e}); the first client connect loads the policy")

        t = threading.Thread(target=run, name="preload", daemon=True)
        t.start()
        return t


class _Request:
    def __init__(self, data: bytes):
        self.data = data


class PreloadContext:
    """The gRPC context of a --preload SendPolicyInstructions (no client)."""

    def peer(self) -> str:
        return "preload"

    def is_active(self) -> bool:
        return True

    def abort(self, code, details):
        raise RuntimeError(f"{code}: {details}")
