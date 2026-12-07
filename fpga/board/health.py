"""A periodic HEALTH line for the policy server (board) or the robot client (laptop): process memory, threads,
file descriptors, system memory (MemAvailable, CmaFree, swap), temperature, load, Python GC pauses, and (on the
server) the jit scheduler's / speculator's / observation socket's counters. Observation only: no value, action,
observation or schedule changes (it reads counters without taking the pipeline's locks).

Why (software pre-mortem 2026-11-23, build/brief/l11/sw/): the long-run failure modes that no 3-minute e2e run
shows are slow memory growth on the 4 GB board (glibc arenas / fragmentation with one new thread per jit job,
caches, logs), a GC pause long enough to make one chunk late (a full collection holds the GIL: the engine
thread's ap_done poll, the jit take and the receive all wait), and thermal throttling. One line a minute in the
server log answers all three during the board soak and the arm run.

    HEALTH 60s: rss 1834 MB (+2 /min), threads 23, fds 41 | MemAvailable 1120 MB, CmaFree 210 MB, swap 0/0 MB |
    temp 48.1 C, load 2.31 | gc 0:118 1:10 2:0 max 3.1 ms total 21 ms | jit inflight 2, dropped obs 301 /
    replies 0, F est 841 ms, pre est 17 ms | predicted 412

    # server (no edit of serve_policy_fpga.py needed; its own arguments after ours):
    sudo ... python fpga/board/serve_guarded.py --health-log-s 60 [--async-log] <serve_policy_fpga.py arguments>
    # client: fast_client.py / fast_client_ovh.py / arm_client.py --health-log-s 60
"""

from __future__ import annotations

import gc
import glob
import os
import threading
import time


class GcWatch:
    """Pause time of every collection (gc.callbacks), per window."""

    def __init__(self, warn_ms: float = 50.0):
        self.warn_s = warn_ms / 1e3
        self.lock = threading.Lock()
        self.t0: dict[int, float] = {}
        self._reset()
        self.total_long = 0
        self.long: list[tuple[float, int, float]] = []  # (wall time, generation, ms) of pauses >= warn, last 32
        gc.callbacks.append(self._cb)

    def _reset(self):
        self.counts = [0, 0, 0]
        self.max_s = 0.0
        self.sum_s = 0.0

    def _cb(self, phase, info):
        tid = threading.get_ident()
        if phase == "start":
            self.t0[tid] = time.perf_counter()
            return
        t0 = self.t0.pop(tid, None)
        if t0 is None:
            return
        d = time.perf_counter() - t0
        g = int(info.get("generation", 0))
        with self.lock:
            if 0 <= g <= 2:
                self.counts[g] += 1
            self.sum_s += d
            self.max_s = max(self.max_s, d)
            if d >= self.warn_s:
                self.total_long += 1
                self.long.append((time.time(), g, 1e3 * d))
                del self.long[:-32]

    def window(self) -> tuple[list[int], float, float]:
        with self.lock:
            out = (list(self.counts), self.max_s, self.sum_s)
            self._reset()
        return out

    def close(self):
        try:
            gc.callbacks.remove(self._cb)
        except ValueError:
            pass


def _read(path: str) -> str | None:
    try:
        with open(path) as f:
            return f.read()
    except OSError:
        return None


def _kb_fields(text: str | None, names) -> dict:
    out = {}
    for line in (text or "").splitlines():
        k, _, v = line.partition(":")
        if k in names:
            try:
                out[k] = int(v.split()[0])
            except (ValueError, IndexError):
                pass
    return out


def proc_stats() -> dict:
    """Process + system numbers (Linux /proc and /sys; elsewhere psutil if it is installed)."""
    d: dict = {}
    st = _read("/proc/self/status")
    if st is not None:
        f = _kb_fields(st, ("VmRSS", "Threads"))
        if "VmRSS" in f:
            d["rss_mb"] = f["VmRSS"] / 1024
        if "Threads" in f:
            d["threads"] = f["Threads"]
        try:
            d["fds"] = len(os.listdir("/proc/self/fd"))
        except OSError:
            pass
        m = _kb_fields(_read("/proc/meminfo"), ("MemAvailable", "CmaFree", "SwapTotal", "SwapFree"))
        for k, v in m.items():
            d[k] = v / 1024
        temps = []
        for p in glob.glob("/sys/class/thermal/thermal_zone*/temp"):
            t = _read(p)
            try:
                temps.append(int(t.strip()) / 1000.0)
            except (AttributeError, ValueError):
                pass
        if temps:
            d["temp_c"] = max(temps)
        try:
            d["load"] = os.getloadavg()[0]
        except (OSError, AttributeError):
            pass
    else:
        try:
            import psutil

            p = psutil.Process()
            mi = p.memory_info()
            d["rss_mb"] = mi.rss / 2**20
            d["private_mb"] = getattr(mi, "private", mi.rss) / 2**20
            d["threads"] = p.num_threads()
            if hasattr(p, "num_handles"):
                d["handles"] = p.num_handles()
            vm = psutil.virtual_memory()
            d["MemAvailable"] = vm.available / 2**20
            d["cpu_pct"] = p.cpu_percent(None)
        except Exception:  # noqa: BLE001 - optional
            pass
    return d


def server_stats(server) -> str:
    """The jit / speculator / observation-socket counters, read without their locks (ints and lens only)."""
    parts = []
    jit = getattr(server, "_jit", None)
    core = getattr(jit, "core", None)
    if core is not None:
        parts.append(
            f"jit inflight {len(core.jobs)}, dropped obs {core.dropped_obs} / replies {core.dropped_replies},"
            f" F est {1e3 * core.fpga_est:.0f} ms, pre est {1e3 * core.pre_est:.0f} ms, engine jobs"
            f" {getattr(jit, 'engine_jobs', '?')}"
        )
    sp = getattr(server, "_fpga_spec", None)
    if sp is not None:
        n = getattr(sp, "n", {})
        parts.append(f"spec hit {n.get('hit', 0)} waited {n.get('waited', 0)} cold {n.get('cold', 0)} none"
                     f" {n.get('none', 0)}{' STOPPED' if getattr(sp, 'stopped', False) else ''}")  # fmt: skip
    so = getattr(server, "_fpga_obs_socket", None)
    if so:
        parts.append(f"obs socket conns {so.get('connections', 0)} rx {so.get('received', 0)} failed"
                     f" {so.get('failed', 0)}")  # fmt: skip
    pt = getattr(server, "_predicted_timesteps", None)
    if pt is not None:
        parts.append(f"predicted {len(pt)}")
    return " | ".join(parts)


def health_line(every_s: float, gcw: GcWatch, prev: dict, server=None) -> str:
    d = proc_stats()
    now = time.monotonic()
    rate = ""
    if "rss_mb" in d and prev.get("rss_mb") is not None and now > prev["t"]:
        rate = f" ({60.0 * (d['rss_mb'] - prev['rss_mb']) / (now - prev['t']):+.1f} /min)"
    prev.update(t=now, rss_mb=d.get("rss_mb"))
    mem = f"rss {d['rss_mb']:.0f} MB{rate}" if "rss_mb" in d else "rss ?"
    for k, label in (("private_mb", "private MB"), ("threads", "threads"), ("fds", "fds"), ("handles", "handles")):
        if k in d:
            mem += f", {label} {d[k]:.0f}" if isinstance(d[k], float) else f", {label} {d[k]}"
    sysm = []
    if "MemAvailable" in d:
        sysm.append(f"MemAvailable {d['MemAvailable']:.0f} MB")
    if "CmaFree" in d:
        sysm.append(f"CmaFree {d['CmaFree']:.0f} MB")
    if "SwapTotal" in d:
        sysm.append(f"swap used {d['SwapTotal'] - d.get('SwapFree', 0):.0f}/{d['SwapTotal']:.0f} MB")
    if "temp_c" in d:
        sysm.append(f"temp {d['temp_c']:.1f} C")
    if "load" in d:
        sysm.append(f"load {d['load']:.2f}")
    if "cpu_pct" in d:
        sysm.append(f"cpu {d['cpu_pct']:.0f}%")
    counts, mx, tot = gcw.window()
    g = f"gc 0:{counts[0]} 1:{counts[1]} 2:{counts[2]} max {1e3 * mx:.1f} ms total {1e3 * tot:.0f} ms"
    if gcw.total_long:
        g += f", {gcw.total_long} pause(s) >= {1e3 * gcw.warn_s:.0f} ms so far"
    line = f"HEALTH {every_s:g}s: {mem} | {', '.join(sysm) or 'system ?'} | {g}"
    if server is not None:
        s = server_stats(server)
        if s:
            line += " | " + s
    return line


def start_health(log, every_s: float = 60.0, server=None, gc_warn_ms: float = 50.0) -> GcWatch:
    """A daemon thread logging health_line every every_s seconds (log: e.g. a logger's info), and a WARNING
    line right after any GC pause >= gc_warn_ms."""
    gcw = GcWatch(gc_warn_ms)
    prev: dict = {"t": time.monotonic(), "rss_mb": None}

    def loop():
        seen = 0
        t_next = time.monotonic() + every_s
        while True:
            time.sleep(min(1.0, max(0.05, t_next - time.monotonic())))
            try:
                if gcw.total_long > seen:
                    with gcw.lock:
                        new = gcw.long[-(gcw.total_long - seen):] if gcw.total_long - seen <= 32 else list(gcw.long)
                    seen = gcw.total_long
                    for _, gen, ms in new:
                        log(f"HEALTH WARNING: GC pause {ms:.0f} ms (generation {gen})")
                if time.monotonic() >= t_next:
                    log(health_line(every_s, gcw, prev, server))
                    t_next += every_s
            except Exception as e:  # noqa: BLE001 - observation only: never take the process down
                try:
                    log(f"HEALTH error: {e!r}")
                except Exception:  # noqa: BLE001
                    pass
                t_next = time.monotonic() + every_s

    threading.Thread(target=loop, name="health", daemon=True).start()
    return gcw


def patch_server_health(ps, every_s: float = 60.0, gc_warn_ms: float = 50.0) -> None:
    """Every LeRobot PolicyServer starts the health thread with itself (wraps __init__ as installed now;
    serve_policy_fpga's own __init__ wrappers installed later wrap this one)."""
    init = ps.PolicyServer.__init__

    def __init__(self, *a, **kw):  # noqa: N807
        init(self, *a, **kw)
        log = getattr(self, "logger", None)
        self._fpga_health = start_health((log.info if log else print), every_s, self, gc_warn_ms)
        (log.info if log else print)(f"health line every {every_s:g} s (GC pauses >= {gc_warn_ms:g} ms flagged)")

    ps.PolicyServer.__init__ = __init__
