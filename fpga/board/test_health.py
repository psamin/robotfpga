"""Checks for fpga/board/health.py and fpga/board/serve_guarded.py (laptop, no board):
  1. GcWatch sees a forced full collection (generation 2) and flags a pause >= warn;
  2. the /proc parsers on sample text; proc_stats() on this platform has the process memory;
  3. health_line with a fake jit server (counters read without locks), and the WARNING for a long GC pause;
  4. patch_server_health wraps a PolicyServer-like class's __init__ and starts the thread;
  5. serve_guarded.own_args takes only its own options.

    C:/kp/lerobot-venv/Scripts/python.exe fpga/board/test_health.py
"""

import gc
import sys
import threading
import time
import types
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from fpga.board import health as H  # noqa: E402


def test_gc():
    w = H.GcWatch(warn_ms=0.0)
    junk = [[i] for i in range(200000)]
    gc.collect()
    counts, mx, tot = w.window()
    w.close()
    del junk
    assert counts[2] >= 1 and mx > 0 and w.total_long >= 1, (counts, mx, w.total_long)
    return {"gen2": counts[2], "max_ms": round(1e3 * mx, 2)}


def test_parsers():
    st = "Name:\tpython\nVmRSS:\t  123456 kB\nThreads:\t17\n"
    f = H._kb_fields(st, ("VmRSS", "Threads"))
    assert f == {"VmRSS": 123456, "Threads": 17}
    mi = "MemTotal: 3000000 kB\nMemAvailable: 1048576 kB\nCmaFree: 204800 kB\nSwapTotal: 0 kB\nSwapFree: 0 kB\n"
    m = H._kb_fields(mi, ("MemAvailable", "CmaFree", "SwapTotal", "SwapFree"))
    assert m["MemAvailable"] == 1048576 and m["CmaFree"] == 204800
    d = H.proc_stats()
    assert "rss_mb" in d, d
    return {"proc_stats_keys": sorted(d)}


def test_line():
    core = types.SimpleNamespace(jobs={1: 0, 2: 0}, dropped_obs=5, dropped_replies=0, fpga_est=0.841, pre_est=0.017)
    srv = types.SimpleNamespace(_jit=types.SimpleNamespace(core=core, engine_jobs=1), _predicted_timesteps={1, 2, 3},
                                _fpga_obs_socket={"connections": 1, "received": 10, "failed": 0})  # fmt: skip
    w = H.GcWatch(warn_ms=1e9)
    line = H.health_line(60, w, {"t": time.monotonic() - 60, "rss_mb": None}, srv)
    w.close()
    assert line.startswith("HEALTH 60s: rss") and "jit inflight 2" in line and "predicted 3" in line, line
    got = []
    w2 = H.start_health(got.append, every_s=0.3, server=srv, gc_warn_ms=0.0)
    gc.collect()
    t = time.time() + 3
    while time.time() < t and not (any("WARNING: GC pause" in x for x in got) and any(x.startswith("HEALTH 0.3s") for x in got)):
        time.sleep(0.05)
    w2.close()
    assert any("WARNING: GC pause" in x for x in got) and any(x.startswith("HEALTH 0.3s") for x in got), got
    return {"line": line}


def test_patch():
    class PS:
        def __init__(self, config):
            self.config = config
            self.logger = types.SimpleNamespace(info=lambda m: None)

    ps = types.SimpleNamespace(PolicyServer=PS)
    H.patch_server_health(ps, every_s=3600)
    s = PS("cfg")
    assert s.config == "cfg" and isinstance(s._fpga_health, H.GcWatch)
    s._fpga_health.close()
    assert any(t.name == "health" for t in threading.enumerate())
    return {"wrapped": True}


def test_serve_guarded_args():
    from fpga.board import serve_guarded as SG

    a, rest = SG.own_args(["--health-log-s", "60", "--async-log", "--path", "list", "--inflight", "2"])
    assert a.health_log_s == 60 and a.async_log and rest == ["--path", "list", "--inflight", "2"]
    return {"rest": rest}


if __name__ == "__main__":
    for name, fn in [("gc", test_gc), ("parsers", test_parsers), ("line", test_line), ("patch", test_patch),
                     ("serve_guarded_args", test_serve_guarded_args)]:  # fmt: skip
        print(f"{name}: {fn()}", flush=True)
    print("ALL PASS")
