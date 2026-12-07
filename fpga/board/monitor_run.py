"""Read-only board monitor for long policy-server runs on the KR260 (run it beside serve_policy_fpga.py).

Every --interval seconds (default 10) it prints ONE line: the policy server's RSS / threads / open files / CPU,
free memory and CMA, the CPU and PL temperatures (ZynqMP AMS over IIO: in_temp*_ps_temp = LPD, *_remote_temp =
FPD/APU, *_pl_temp = PL; plus any hwmon / thermal-zone sensor found), SOM power if a hwmon power sensor exists
(e.g. an INA260; none is assumed), the A53 clock, the PL0 clock read back from the CRL registers (plclock's
own decoder, through a READ-ONLY /dev/mem mapping), and the jit chunks the server logged since the previous
line (count, FPGA / pre / post / engine-idle means, FPGA max, spec-pre claim kinds, errors). WARN / CRIT
lines follow a sample when a threshold is crossed (temperatures, RSS growth and slope, threads / open-file
growth, low MemAvailable or CmaFree, PL0 not at --mhz or its PLL unlocked, no chunk for --stall-s, a chunk's
FPGA time above --warn-fpga-ms, error lines in the log, low disk, CPU clock below its maximum).

It never writes a register, a sysfs file or the server's files, never signals a process, never changes a
clock: everything is open(..., "r") / os.listdir / an mmap with PROT_READ. Root is needed only for the PL0
read-back (/dev/mem) and the server's open-file count (/proc/PID/fd); without it those fields print "-".

    # board (any python3; root for the clock read-back), next to a running server:
    sudo python3 fpga/board/monitor_run.py --mhz 250 --workdir /home/ubuntu/smolvla --jsonl logs/monitor.jsonl
    python3 fpga/board/monitor_run.py --list-sensors          # every sensor file found, with its value
    python3 fpga/board/monitor_run.py --once                  # one sample and exit

Thresholds are defaults chosen here (estimates, not measured limits): the K26 SOM's maximum junction
temperature is 100 C (commercial / industrial grade), so --warn-temp-c 80 / --crit-temp-c 90 leave margin;
--warn-power-w 20 is an arbitrary flag well above an idle SOM. The memory thresholds are relative to the
server's own baseline (taken --baseline-after-s after the monitor starts: start it after the policy load): a
growth of 200 MB, or a slope of 60 MB/h over the last 30 min. The laptop soak's stub server stayed within about
+-40 MB of flat (build/brief/l11/stability.md); the board's real server has not been measured over hours.
"""

from __future__ import annotations

import argparse
import glob
import json
import os
import re
import shutil
import signal
import sys
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
JIT_RE = re.compile(
    r"jit chunk #(\d+): obs age at take ([\d.?]+) ms, pre ([\d.?]+) ms, engine wait ([\d.?]+) ms, FPGA ([\d.?]+) ms,"
    r" post ([\d.?]+) ms, engine idle before it ([\d.?]+) ms"
)
SPEC_RE = re.compile(r"spec-pre #\d+: (hit|waited|not started|none)")
ERR_RE = re.compile(r"Traceback|\bERROR\b|failed: |WARNING: list runtime|list stopped|CRIT|Killed")


# ---------------------------------------------------------------- readers (all read-only; roots injectable)
def _read(path, default=None):
    try:
        with open(path) as f:
            return f.read().strip()
    except (OSError, ValueError):
        return default


def _num(path, default=None):
    s = _read(path)
    try:
        return float(s) if s is not None else default
    except ValueError:
        return default


def find_server_pid(pattern: str = "serve_policy_fpga", proc: str = "/proc") -> int | None:
    """The python process whose command line contains pattern (not a sudo / shell wrapper); several: the
    largest RSS."""
    best = None
    me = os.getpid()
    for d in glob.glob(os.path.join(proc, "[0-9]*")):
        try:
            pid = int(os.path.basename(d))
            with open(os.path.join(d, "cmdline"), "rb") as f:
                argv = f.read().split(b"\0")
        except (OSError, ValueError):
            continue
        if pid == me or not argv or not argv[0]:
            continue
        exe = os.path.basename(argv[0].decode(errors="replace"))
        cmd = b" ".join(argv).decode(errors="replace")
        if pattern not in cmd or not exe.startswith("python") or "monitor_run" in cmd:
            continue
        rss = (proc_stats(pid, proc) or {}).get("rss_mb") or 0
        if best is None or rss > best[1]:
            best = (pid, rss)
    return best[0] if best else None


def proc_stats(pid: int, proc: str = "/proc") -> dict | None:
    d = os.path.join(proc, str(pid))
    st = _read(os.path.join(d, "status"))
    if st is None:
        return None
    out = {}
    keys = {"VmRSS": "rss_mb", "VmHWM": "hwm_mb", "RssAnon": "anon_mb", "RssFile": "file_mb", "VmSwap": "swap_mb"}
    for ln in st.splitlines():
        k, _, v = ln.partition(":")
        if k in keys:
            out[keys[k]] = round(int(v.split()[0]) / 1024, 1)
        elif k == "Threads":
            out["threads"] = int(v)
    s = _read(os.path.join(d, "stat"))
    if s:
        f = s[s.rfind(")") + 2 :].split()  # fields from 3 (state) on
        try:
            hz = os.sysconf("SC_CLK_TCK")
        except (ValueError, OSError, AttributeError):
            hz = 100
        out["cpu_s"] = round((int(f[11]) + int(f[12])) / hz, 2)  # utime, stime (fields 14, 15)
    try:
        out["fds"] = len(os.listdir(os.path.join(d, "fd")))
    except OSError:
        out["fds"] = None  # another user's process: needs root
    return out


def meminfo(path: str = "/proc/meminfo") -> dict:
    out = {}
    for ln in (_read(path) or "").splitlines():
        k, _, v = ln.partition(":")
        if k in ("MemTotal", "MemAvailable", "MemFree", "CmaTotal", "CmaFree", "SwapTotal", "SwapFree", "Shmem"):
            out[k] = round(int(v.split()[0]) / 1024, 1)
    return out


def ams(root: str = "/sys/bus/iio/devices", dev_glob: str = "iio:device*") -> dict:
    """ZynqMP AMS temperatures in deg C, keyed by the channel's label (ps_temp, remote_temp, pl_temp, ...):
    (raw + offset) x scale / 1000, as the xilinx-ams IIO driver documents (milli-deg C)."""
    out = {}
    for dev in sorted(glob.glob(os.path.join(root, dev_glob))):
        if "ams" not in (_read(os.path.join(dev, "name"), "") or ""):
            continue
        for raw in sorted(glob.glob(os.path.join(dev, "in_temp*_raw"))):
            stem = os.path.basename(raw)[: -len("_raw")]  # in_temp0_ps_temp
            r = _num(raw)
            if r is None:
                continue
            off = _num(os.path.join(dev, f"{stem}_offset"), _num(os.path.join(dev, "in_temp_offset"), 0.0))
            sc = _num(os.path.join(dev, f"{stem}_scale"), _num(os.path.join(dev, "in_temp_scale"), 1.0))
            label = re.sub(r"^in_temp\d*_?", "", stem) or stem
            out[label] = round((r + off) * sc / 1000.0, 1)
    return out


def hwmon(root: str = "/sys/class/hwmon") -> dict:
    """Every hwmon sensor: {"<name>/<file>": value} in C, W, A or V."""
    out = {}
    unit = {"temp": 1e3, "power": 1e6, "curr": 1e3, "in": 1e3}
    for d in sorted(glob.glob(os.path.join(root, "hwmon*"))):
        name = _read(os.path.join(d, "name"), os.path.basename(d))
        for f in sorted(glob.glob(os.path.join(d, "*_input"))):
            base = os.path.basename(f)
            kind = re.match(r"(temp|power|curr|in)\d+_input$", base)
            v = _num(f)
            if kind and v is not None:
                out[f"{name}/{base[: -len('_input')]}"] = round(v / unit[kind.group(1)], 3)
    return out


def thermal(root: str = "/sys/class/thermal") -> dict:
    out = {}
    for d in sorted(glob.glob(os.path.join(root, "thermal_zone*"))):
        v = _num(os.path.join(d, "temp"))
        if v is not None:
            out[_read(os.path.join(d, "type"), os.path.basename(d))] = round(v / 1000.0, 1)
    return out


def cpufreq(root: str = "/sys/devices/system/cpu") -> dict:
    cur, mx = [], []
    for d in sorted(glob.glob(os.path.join(root, "cpu[0-9]*", "cpufreq"))):
        c, m = _num(os.path.join(d, "scaling_cur_freq")), _num(os.path.join(d, "cpuinfo_max_freq"))
        if c is not None:
            cur.append(round(c / 1000))
        if m is not None:
            mx.append(round(m / 1000))
    return {"cur_mhz": cur, "max_mhz": max(mx) if mx else None}


class ReadOnlyDevMem:
    """32-bit physical register reads through /dev/mem opened O_RDONLY and mapped PROT_READ (a write is
    impossible through it). plclock.verify / pl0_mhz take its read()."""

    def __init__(self):
        self.fd = os.open("/dev/mem", os.O_RDONLY | getattr(os, "O_SYNC", 0))
        self.views = {}

    def read(self, addr: int) -> int:
        import mmap

        base = addr & ~0xFFF
        if base not in self.views:
            m = mmap.mmap(self.fd, 4096, mmap.MAP_SHARED, mmap.PROT_READ, offset=base)
            self.views[base] = (m, memoryview(m).cast("I"))
        return self.views[base][1][(addr & 0xFFF) >> 2]

    def close(self):
        for m, v in self.views.values():
            v.release()
            m.close()
        os.close(self.fd)


def pl0_clock(mhz: float, dev=None) -> dict:
    """PL0 from the CRL registers (plclock.pl0_mhz) and plclock.verify's check (<= mhz, its PLL locked)."""
    sys.path.insert(0, str(HERE))
    try:
        import plclock
    except ImportError as e:
        return {"error": f"plclock not importable: {e}"}
    own = dev is None
    try:
        dev = dev or ReadOnlyDevMem()
    except OSError as e:
        return {"error": f"/dev/mem: {e.strerror} (needs root)"}
    try:
        got, c = plclock.pl0_mhz(dev.read)
        out = {"mhz": round(got, 4), "src": c.get("src")}
        try:
            plclock.verify(dev.read, mhz)
            out["verify"] = "ok"
        except Exception as e:  # noqa: BLE001 - ClockError: above the ceiling or the PLL not locked
            out["verify"] = f"FAIL: {e}"
        return out
    except Exception as e:  # noqa: BLE001
        return {"error": f"{type(e).__name__}: {e}"}
    finally:
        if own and hasattr(dev, "close"):
            dev.close()


class LogTail:
    """New complete lines of the server log since the last call (restarts from 0 if the file shrank or was
    replaced); jit chunk lines parsed."""

    def __init__(self, path: str | None):
        self.path, self.pos, self.ino = path, 0, None
        self.t_last_chunk = None

    def poll(self, now: float) -> dict:
        out = {"n": 0}
        if not self.path:
            return out
        try:
            st = os.stat(self.path)
        except OSError:
            return {"n": 0, "error": "log not found"}
        if self.ino != st.st_ino or st.st_size < self.pos:
            self.pos, self.ino = 0, st.st_ino
        with open(self.path, "rb") as f:
            f.seek(self.pos)
            data = f.read(64 << 20)
        cut = data.rfind(b"\n") + 1
        self.pos += cut
        rows, spec, errs = [], {}, []
        for ln in data[:cut].decode(errors="replace").splitlines():
            m = JIT_RE.search(ln)
            if m:
                rows.append([None if v == "?" else float(v) for v in m.groups()[1:]])
                continue
            s = SPEC_RE.search(ln)
            if s:
                spec[s.group(1)] = spec.get(s.group(1), 0) + 1
                continue
            if ERR_RE.search(ln):
                errs.append(ln.strip()[:200])
        out["log_mb"] = round(st.st_size / 2**20, 1)
        if rows:
            self.t_last_chunk = now
            cols = list(zip(*rows))
            for k, col in zip(("age", "pre", "wait", "fpga", "post", "idle"), cols):
                v = [c for c in col if c is not None]
                out[k] = round(sum(v) / len(v), 1) if v else None
            f = [c for c in cols[3] if c is not None]
            out["fpga_max"] = max(f) if f else None
            out["n"] = len(rows)
        if spec:
            out["spec"] = spec
        if errs:
            out["errors"] = errs[:5]
            out["n_errors"] = len(errs)
        return out


def watchdog_alive(pidfile: str, proc: str = "/proc") -> bool | None:
    """plclock.py watchdog's pidfile -> its process is alive (None: no pidfile, i.e. not started or stopped)."""
    s = _read(pidfile)
    if not s:
        return None
    try:
        cmd = open(os.path.join(proc, str(int(s)), "cmdline"), "rb").read()
    except (OSError, ValueError):
        return False
    return b"plclock" in cmd and b"watchdog" in cmd


def newest_log(workdir: str) -> str | None:
    c = sorted(glob.glob(os.path.join(workdir, "logs", "policy_server*.log")), key=os.path.getmtime)
    return c[-1] if c else None


# ---------------------------------------------------------------- the monitor
def slope_per_h(pts) -> float | None:
    if len(pts) < 6:
        return None
    n = len(pts)
    mx, my = sum(t for t, _ in pts) / n, sum(v for _, v in pts) / n
    sxx = sum((t - mx) ** 2 for t, _ in pts)
    return None if sxx == 0 else sum((t - mx) * (v - my) for t, v in pts) / sxx * 3600


class Monitor:
    def __init__(self, a, roots=None):
        self.a = a
        self.r = dict(proc="/proc", iio="/sys/bus/iio/devices", hwmon="/sys/class/hwmon", thermal="/sys/class/thermal",
                      cpu="/sys/devices/system/cpu", meminfo="/proc/meminfo", iio_glob="iio:device*") | (roots or {})  # fmt: skip
        self.t0 = time.time()
        self.pid = a.pid or None
        self.tail = LogTail(a.server_log)
        self.base = None  # (rss, threads, fds) after --baseline-after-s
        self.rss_pts: list = []
        self.n = 0
        self.ext = {}  # min / max of the run
        self.dev = None
        self.clock_err = None

    def sample(self) -> tuple[dict, list[str]]:
        a, now = self.a, time.time()
        if self.pid is None or not os.path.exists(os.path.join(self.r["proc"], str(self.pid))):
            self.pid = find_server_pid(a.pattern, self.r["proc"]) if not a.pid else self.pid
        if not self.tail.path and a.workdir:
            self.tail.path = newest_log(a.workdir)
        row = {"t": round(now, 1), "pid": self.pid}
        row["server"] = proc_stats(self.pid, self.r["proc"]) if self.pid else None
        row["mem"] = meminfo(self.r["meminfo"])
        row["ams"] = ams(self.r["iio"], self.r["iio_glob"])
        row["hwmon"] = hwmon(self.r["hwmon"])
        row["thermal"] = thermal(self.r["thermal"])
        row["cpufreq"] = cpufreq(self.r["cpu"])
        row["load"] = (_read(os.path.join(self.r["proc"], "loadavg"), "") or "").split()[:3]
        row["watchdog"] = watchdog_alive(a.watchdog_pidfile, self.r["proc"]) if a.watchdog_pidfile else None
        if a.clock and self.n % max(1, a.clock_every) == 0:
            if self.dev is None:
                try:
                    self.dev = ReadOnlyDevMem()
                except OSError as e:
                    self.dev = False
                    self.clock_err = f"/dev/mem: {e.strerror} (needs root)"
            row["pl0"] = pl0_clock(a.mhz, self.dev) if self.dev else {"error": self.clock_err}
        row["jit"] = self.tail.poll(now)
        if a.workdir:
            try:
                row["disk_free_gb"] = round(shutil.disk_usage(a.workdir).free / 2**30, 2)
            except OSError:
                pass
        self.n += 1
        return row, self.warnings(row, now)

    def warnings(self, row, now) -> list[str]:
        a, w = self.a, []
        s = row["server"]
        if s is None:
            w.append("CRIT policy server process not found" + (f" (pid {self.pid} gone)" if self.pid else ""))
        else:
            if self.base is None and now - self.t0 >= a.baseline_after_s:
                self.base = (s.get("rss_mb"), s.get("threads"), s.get("fds"))
            self.rss_pts.append((now, s["rss_mb"]))
            self.rss_pts = [p for p in self.rss_pts if p[0] >= now - a.slope_window_min * 60]
            if self.base is not None:
                b_rss, b_thr, b_fds = self.base
                if b_rss is not None and s["rss_mb"] - b_rss > a.warn_rss_growth_mb:
                    w.append(f"WARN server RSS {s['rss_mb']} MB is {s['rss_mb'] - b_rss:.0f} MB above its baseline {b_rss}")
                if b_thr is not None and s.get("threads", 0) - b_thr > a.warn_threads_growth:
                    w.append(f"WARN server threads {s['threads']} (baseline {b_thr}): a thread leak?")
                if b_fds is not None and s.get("fds") is not None and s["fds"] - b_fds > a.warn_fds_growth:
                    w.append(f"WARN server open files {s['fds']} (baseline {b_fds}): a file / socket leak?")
                span = self.rss_pts[-1][0] - self.rss_pts[0][0] if self.rss_pts else 0
                sl = slope_per_h(self.rss_pts) if span >= 0.5 * a.slope_window_min * 60 else None
                if sl is not None and sl > a.warn_rss_slope_mb_h:
                    w.append(f"WARN server RSS rising {sl:.0f} MB/h over the last {span / 60:.0f} min")
        m = row["mem"]
        if m.get("MemAvailable") is not None and m["MemAvailable"] < a.warn_avail_mb:
            w.append(f"WARN MemAvailable {m['MemAvailable']} MB < {a.warn_avail_mb}")
        if m.get("CmaFree") is not None and m.get("CmaTotal") and m["CmaFree"] < a.warn_cma_mb:
            w.append(f"WARN CmaFree {m['CmaFree']} MB < {a.warn_cma_mb}")
        if m.get("SwapTotal") and m.get("SwapFree") is not None and m["SwapTotal"] - m["SwapFree"] > 64:
            w.append(f"WARN swap in use {m['SwapTotal'] - m['SwapFree']:.0f} MB")
        temps = {f"ams:{k}": v for k, v in row["ams"].items()} | {f"thermal:{k}": v for k, v in row["thermal"].items()}
        temps |= {f"hwmon:{k}": v for k, v in row["hwmon"].items() if "/temp" in k}
        for k, v in temps.items():
            if v >= a.crit_temp_c:
                w.append(f"CRIT {k} {v} C >= {a.crit_temp_c} C")
            elif v >= a.warn_temp_c:
                w.append(f"WARN {k} {v} C >= {a.warn_temp_c} C")
        for k, v in row["hwmon"].items():
            if "/power" in k and v > a.warn_power_w:
                w.append(f"WARN {k} {v} W > {a.warn_power_w} W")
        cf = row["cpufreq"]
        if cf["cur_mhz"] and cf["max_mhz"] and min(cf["cur_mhz"]) < cf["max_mhz"] * 0.98:
            w.append(f"WARN A53 clock {cf['cur_mhz']} MHz below its maximum {cf['max_mhz']} (throttled / governor)")
        if a.watchdog_pidfile and row.get("watchdog") is not True:
            w.append(f"WARN plclock watchdog {'not started (no pidfile)' if row.get('watchdog') is None else 'NOT RUNNING'}"
                     f" ({a.watchdog_pidfile})")  # fmt: skip
        p = row.get("pl0")
        if p is not None:
            if "error" in p:
                if self.n <= 1:
                    w.append(f"WARN PL0 not read: {p['error']}")
            elif not p.get("verify", "").startswith("ok"):
                w.append(f"CRIT PL0 {p.get('mhz')} MHz: {p.get('verify')}")
            elif abs(p["mhz"] - a.mhz) > 0.001 * a.mhz:
                w.append(f"WARN PL0 {p['mhz']} MHz, expected {a.mhz}")
        j = row["jit"]
        if j.get("fpga_max") is not None and j["fpga_max"] > a.warn_fpga_ms:
            w.append(f"WARN a chunk's FPGA time {j['fpga_max']} ms > {a.warn_fpga_ms} ms")
        if j.get("n_errors"):
            w.append(f"WARN {j['n_errors']} error line(s) in the server log, first: {j['errors'][0]}")
        if s is not None and self.tail.path and now - self.t0 > a.stall_s:
            last = self.tail.t_last_chunk
            if last is None or now - last > a.stall_s:
                w.append(f"WARN no jit chunk logged for {now - (last or self.t0):.0f} s (client idle, or a stall)")
        if row.get("disk_free_gb") is not None and row["disk_free_gb"] < a.warn_disk_gb:
            w.append(f"WARN disk free {row['disk_free_gb']} GB < {a.warn_disk_gb}")
        self._extremes(row, temps)
        return w

    def _extremes(self, row, temps):
        def mm(k, v):
            if v is None:
                return
            lo, hi = self.ext.get(k, (v, v))
            self.ext[k] = (min(lo, v), max(hi, v))

        s = row["server"] or {}
        mm("rss_mb", s.get("rss_mb"))
        mm("threads", s.get("threads"))
        mm("fds", s.get("fds"))
        mm("MemAvailable", row["mem"].get("MemAvailable"))
        mm("CmaFree", row["mem"].get("CmaFree"))
        for k, v in temps.items():
            mm(k, v)
        for k, v in row["hwmon"].items():
            if "/power" in k:
                mm(k, v)
        mm("fpga_max_ms", row["jit"].get("fpga_max"))
        mm("pl0_mhz", (row.get("pl0") or {}).get("mhz"))


def line(row) -> str:
    s, m, j = row["server"] or {}, row["mem"], row["jit"]
    t = time.strftime("%H:%M:%S", time.localtime(row["t"]))
    fds = s.get("fds")
    parts = [f"{t} srv " + (f"rss {s.get('rss_mb')} MB thr {s.get('threads')} fd {'-' if fds is None else fds}"
                            f" cpu {s.get('cpu_s')} s" if s else "NOT RUNNING")]  # fmt: skip
    parts.append(f"mem avail {m.get('MemAvailable')} MB cma {m.get('CmaFree')} MB")
    temps = " ".join(f"{k.replace('_temp', '')} {v}" for k, v in row["ams"].items())
    temps += "".join(f" {k} {v}" for k, v in row["thermal"].items())
    parts.append(f"temp C {temps or '-'}")
    pw = [f"{v} W" for k, v in row["hwmon"].items() if "/power" in k]
    if pw:
        parts.append("power " + " ".join(pw))
    p = row.get("pl0")
    if p is not None:
        parts.append(f"pl0 {p['mhz']} MHz {p.get('verify')}" if "mhz" in p else "pl0 -")
    cf = row["cpufreq"]["cur_mhz"]
    if cf:
        parts.append(f"a53 {min(cf)}-{max(cf)} MHz")
    if j.get("n"):
        jt = (f"jit {j['n']} chunks F {j.get('fpga')}/{j.get('fpga_max')} pre {j.get('pre')} post {j.get('post')}"
              f" idle {j.get('idle')} wait {j.get('wait')} age {j.get('age')}")  # fmt: skip
        if j.get("spec"):
            jt += " spec " + ",".join(f"{k} {v}" for k, v in j["spec"].items())
        parts.append(jt)
    else:
        parts.append("jit 0 chunks" + (f" ({j['error']})" if j.get("error") else ""))
    if row.get("watchdog") is not None:
        parts.append(f"watchdog {'alive' if row['watchdog'] else 'DEAD'}")
    parts.append(f"load {' '.join(row['load'])}")
    if row.get("disk_free_gb") is not None:
        parts.append(f"disk {row['disk_free_gb']} GB free, log {j.get('log_mb', '-')} MB")
    return " | ".join(parts)


def list_sensors(roots=None) -> None:
    r = dict(iio="/sys/bus/iio/devices", hwmon="/sys/class/hwmon", thermal="/sys/class/thermal") | (roots or {})
    for dev in sorted(glob.glob(os.path.join(r["iio"], "iio:device*"))):
        print(f"{dev}: name {_read(os.path.join(dev, 'name'))!r}")
        for f in sorted(glob.glob(os.path.join(dev, "in_*"))):
            if os.path.isfile(f):
                print(f"  {os.path.basename(f)} = {_read(f)}")
    for d in sorted(glob.glob(os.path.join(r["hwmon"], "hwmon*"))):
        print(f"{d}: name {_read(os.path.join(d, 'name'))!r}")
        for f in sorted(glob.glob(os.path.join(d, "*_input")) + glob.glob(os.path.join(d, "*_label"))):
            print(f"  {os.path.basename(f)} = {_read(f)}")
    for d in sorted(glob.glob(os.path.join(r["thermal"], "thermal_zone*"))):
        print(f"{d}: type {_read(os.path.join(d, 'type'))!r} temp {_read(os.path.join(d, 'temp'))}")
    print(f"decoded: ams {ams(r['iio'])}; hwmon {hwmon(r['hwmon'])}; thermal {thermal(r['thermal'])}")


def parse_args(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--interval", type=float, default=10.0, help="seconds between samples")
    ap.add_argument("--count", type=int, default=0, help="samples, then exit (0: until Ctrl-C / SIGTERM)")
    ap.add_argument("--once", action="store_true", help="one sample, then exit")
    ap.add_argument("--list-sensors", action="store_true", help="print every IIO / hwmon / thermal sensor, exit")
    ap.add_argument("--pid", type=int, default=0, help="the policy server's PID (default: found by --pattern)")
    ap.add_argument("--pattern", default="serve_policy_fpga", help="command-line text of the policy server")
    ap.add_argument("--workdir", default="/home/ubuntu/smolvla", help="for the newest logs/policy_server*.log"
                    " and the disk check")  # fmt: skip
    ap.add_argument("--server-log", default=None, help="the server log to follow (default: newest in --workdir)")
    ap.add_argument("--mhz", type=float, default=250.0, help="the PL0 clock the run should have")
    ap.add_argument("--no-clock", dest="clock", action="store_false", help="skip the PL0 register read-back")
    ap.add_argument("--clock-every", type=int, default=1, help="read PL0 every Nth sample")
    ap.add_argument("--watchdog-pidfile", default="/tmp/plclock_watchdog.pid", help="plclock.py watchdog's pidfile"
                    " ('' = do not check)")  # fmt: skip
    ap.add_argument("--jsonl", default=None, help="also append every sample (and its warnings) as JSON here")
    ap.add_argument("--baseline-after-s", type=float, default=120.0, help="RSS / threads / fds baseline taken"
                    " this long after the monitor starts (start it after the policy load)")  # fmt: skip
    ap.add_argument("--slope-window-min", type=float, default=30.0)
    ap.add_argument("--warn-rss-growth-mb", type=float, default=200.0)
    ap.add_argument("--warn-rss-slope-mb-h", type=float, default=60.0)
    ap.add_argument("--warn-threads-growth", type=int, default=16)
    ap.add_argument("--warn-fds-growth", type=int, default=64)
    ap.add_argument("--warn-avail-mb", type=float, default=400.0)
    ap.add_argument("--warn-cma-mb", type=float, default=32.0)
    ap.add_argument("--warn-temp-c", type=float, default=80.0)
    ap.add_argument("--crit-temp-c", type=float, default=90.0)
    ap.add_argument("--warn-power-w", type=float, default=20.0)
    ap.add_argument("--warn-fpga-ms", type=float, default=900.0)
    ap.add_argument("--warn-disk-gb", type=float, default=1.0)
    ap.add_argument("--stall-s", type=float, default=20.0, help="warn when no jit chunk was logged this long")
    ap.add_argument("--repeat-warn-s", type=float, default=60.0, help="print the same WARN again at most this"
                    " often (CRIT always; every warning is in the JSONL)")  # fmt: skip
    return ap.parse_args(argv)


def main(argv=None, roots=None) -> int:
    a = parse_args(argv)
    if a.list_sensors:
        list_sensors(roots)
        return 0
    mon = Monitor(a, roots)
    stop = {"now": False}

    def _term(*_x):
        stop["now"] = True

    try:
        signal.signal(signal.SIGTERM, _term)
    except (ValueError, OSError):
        pass
    out = open(a.jsonl, "a") if a.jsonl else None
    n_warn = 0
    shown: dict = {}  # warning text without its numbers -> when it was last printed
    try:
        while not stop["now"]:
            t = time.time()
            row, warns = mon.sample()
            print(line(row), flush=True)
            for x in warns:  # the same warning again within --repeat-warn-s: counted and in the JSONL, not printed
                key = re.sub(r"[\d.]+", "#", x)
                if x.startswith("CRIT") or t - shown.get(key, -1e18) >= a.repeat_warn_s:
                    shown[key] = t
                    print("  " + x, flush=True)
            n_warn += len(warns)
            if out:
                out.write(json.dumps(row | {"warnings": warns}) + "\n")
                out.flush()
            if a.once or (a.count and mon.n >= a.count):
                break
            while not stop["now"] and time.time() < t + a.interval:
                time.sleep(min(0.5, max(0.0, t + a.interval - time.time())))
    except KeyboardInterrupt:
        pass
    finally:
        if out:
            out.close()
        if mon.dev:
            mon.dev.close()
    ext = " ".join(f"{k} {lo}..{hi}" for k, (lo, hi) in sorted(mon.ext.items()))
    print(f"monitor: {mon.n} samples, {n_warn} warning line(s); ranges: {ext}", flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
