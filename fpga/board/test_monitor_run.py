"""Tests of fpga/board/monitor_run.py on a fake /proc + sysfs tree (host only, no board).

    python -m pytest fpga/board/test_monitor_run.py -q
"""

import json
import os
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from fpga.board import monitor_run as M  # noqa: E402
from fpga.board import plclock  # noqa: E402

STATUS = """Name:\tpython
VmHWM:\t  812000 kB
VmRSS:\t  800000 kB
RssAnon:\t  700000 kB
RssFile:\t  100000 kB
Threads:\t37
"""
JIT = ("INFO 2026-11-23 21:00:00 schedule.py:316 jit chunk #{n}: obs age at take 20.0 ms, pre 16.0 ms, engine wait 3.0"
       " ms, FPGA {f} ms, post 9.0 ms, engine idle before it 2.0 ms; F est 812.0 ms, pre est 16.0 ms\n")  # fmt: skip


def tree(tmp: Path, rss_kb=800000, threads=37):
    proc = tmp / "proc"
    p = proc / "4242"
    (p / "fd").mkdir(parents=True, exist_ok=True)
    for i in range(5):
        (p / "fd" / str(i)).write_text("")
    (p / "cmdline").write_bytes(b"/home/ubuntu/lerobot-venv/bin/python\0fpga/board/serve_policy_fpga.py\0--port\08080\0")
    (p / "status").write_text(STATUS.replace("800000", str(rss_kb)).replace("Threads:\t37", f"Threads:\t{threads}"))
    (p / "stat").write_text("4242 (python) S 1 2 3 4 5 6 7 8 9 10 500 250 0 0 20 0 37 0 100 0 0\n")
    w = proc / "99"  # a sudo wrapper with the same text: not the server
    w.mkdir(exist_ok=True)
    (w / "cmdline").write_bytes(b"sudo\0python\0fpga/board/serve_policy_fpga.py\0")
    (w / "status").write_text(STATUS)
    (proc / "loadavg").write_text("2.10 1.90 1.50 3/200 4242\n")
    (proc / "meminfo").write_text("MemTotal: 4000000 kB\nMemFree: 900000 kB\nMemAvailable: 1800000 kB\n"
                                  "CmaTotal: 1048576 kB\nCmaFree: 900000 kB\nSwapTotal: 0 kB\nSwapFree: 0 kB\n")  # fmt: skip
    iio = tmp / "iio" / "iio_device0"
    iio.mkdir(parents=True, exist_ok=True)
    (iio / "name").write_text("xilinx-ams\n")
    for ch, raw in (("in_temp0_ps_temp", 40000), ("in_temp1_remote_temp", 41000), ("in_temp2_pl_temp", 42000)):
        (iio / f"{ch}_raw").write_text(f"{raw}\n")
        (iio / f"{ch}_offset").write_text("-36058\n")
        (iio / f"{ch}_scale").write_text("7.771514892\n")
    hw = tmp / "hwmon" / "hwmon0"
    hw.mkdir(parents=True, exist_ok=True)
    (hw / "name").write_text("ina260_u14\n")
    (hw / "power1_input").write_text("7250000\n")
    (hw / "curr1_input").write_text("1450\n")
    (hw / "in1_input").write_text("5000\n")
    th = tmp / "thermal" / "thermal_zone0"
    th.mkdir(parents=True, exist_ok=True)
    (th / "type").write_text("cpu-thermal\n")
    (th / "temp").write_text("45500\n")
    for c in (0, 1):
        cf = tmp / "cpu" / f"cpu{c}" / "cpufreq"
        cf.mkdir(parents=True, exist_ok=True)
        (cf / "scaling_cur_freq").write_text("1333333\n")
        (cf / "cpuinfo_max_freq").write_text("1333333\n")
    logs = tmp / "work" / "logs"
    logs.mkdir(parents=True, exist_ok=True)
    return {"proc": str(proc), "iio": str(tmp / "iio"), "iio_glob": "iio_device*", "hwmon": str(tmp / "hwmon"),
            "thermal": str(tmp / "thermal"), "cpu": str(tmp / "cpu"), "meminfo": str(proc / "meminfo")}  # fmt: skip


def args(tmp, *extra):
    return M.parse_args(["--workdir", str(tmp / "work"), "--no-clock", "--baseline-after-s", "0",
                         "--watchdog-pidfile", "", *extra])  # fmt: skip


def test_readers(tmp_path):
    r = tree(tmp_path)
    assert M.find_server_pid("serve_policy_fpga", r["proc"]) == 4242
    s = M.proc_stats(4242, r["proc"])
    assert s["rss_mb"] == 781.2 and s["threads"] == 37 and s["fds"] == 5 and s["anon_mb"] == 683.6
    assert s["cpu_s"] > 0
    m = M.meminfo(r["meminfo"])
    assert m["MemAvailable"] == 1757.8 and m["CmaFree"] == 878.9
    t = M.ams(r["iio"], "iio_device*")
    assert t == {"ps_temp": 30.6, "remote_temp": 38.4, "pl_temp": 46.2}, t
    h = M.hwmon(r["hwmon"])
    assert h == {"ina260_u14/curr1": 1.45, "ina260_u14/in1": 5.0, "ina260_u14/power1": 7.25}, h
    assert M.thermal(r["thermal"]) == {"cpu-thermal": 45.5}
    assert M.cpufreq(r["cpu"]) == {"cur_mhz": [1333, 1333], "max_mhz": 1333}


def test_pl0_clock_readonly_decoder():
    regs = plclock.MockRegs(dict(plclock.PSU_SNAPSHOT))
    p = M.pl0_clock(250.0, dev=regs)
    assert abs(p["mhz"] - 250.0) < 1e-3 and p["verify"] == "ok", p
    p = M.pl0_clock(200.0, dev=regs)  # 250 above a 200 ceiling: verify fails, the value is still reported
    assert p["verify"].startswith("FAIL") and abs(p["mhz"] - 250.0) < 1e-3
    assert not regs.writes


def test_log_tail_and_sample(tmp_path, capsys):
    r = tree(tmp_path)
    log = tmp_path / "work" / "logs" / "policy_server_x.log"
    log.write_text(JIT.format(n=1, f=812.0) + JIT.format(n=2, f=830.0) + "partial line without newline")
    mon = M.Monitor(args(tmp_path), r)
    row, warns = mon.sample()
    assert row["pid"] == 4242 and row["jit"]["n"] == 2 and row["jit"]["fpga"] == 821.0 and row["jit"]["fpga_max"] == 830.0
    assert row["ams"]["pl_temp"] == 46.2 and row["hwmon"]["ina260_u14/power1"] == 7.25
    assert warns == [], warns
    txt = M.line(row)
    assert "rss 781.2 MB thr 37 fd 5" in txt and "jit 2 chunks F 821.0/830.0" in txt and "power 7.25 W" in txt
    with open(log, "a") as f:  # the partial line completes, a slow chunk and an error follow
        f.write("\n" + JIT.format(n=3, f=950.0) + "ERROR 2026 jit job 7 (observation #9) failed: RuntimeError: x\n")
    row, warns = mon.sample()
    assert row["jit"]["n"] == 1 and row["jit"]["n_errors"] == 1
    assert any("FPGA time 950.0 ms" in w for w in warns) and any("error line" in w for w in warns), warns


def test_warnings(tmp_path):
    r = tree(tmp_path)
    (tmp_path / "work" / "logs" / "policy_server_x.log").write_text(JIT.format(n=1, f=812.0))
    mon = M.Monitor(args(tmp_path, "--warn-temp-c", "45", "--crit-temp-c", "46"), r)
    mon.sample()  # baseline
    tree(tmp_path, rss_kb=800000 + 300 * 1024, threads=60)  # +300 MB, +23 threads
    (Path(r["proc"]) / "meminfo").write_text("MemAvailable: 300000 kB\nCmaTotal: 1048576 kB\nCmaFree: 10000 kB\n")
    _, warns = mon.sample()
    txt = "\n".join(warns)
    assert "RSS" in txt and "above its baseline" in txt
    assert "threads 60" in txt and "MemAvailable" in txt and "CmaFree" in txt
    assert "CRIT ams:pl_temp 46.2" in txt and "WARN thermal:cpu-thermal 45.5" in txt
    # the server gone
    import shutil

    shutil.rmtree(Path(r["proc"]) / "4242")
    _, warns = mon.sample()
    assert any(w.startswith("CRIT policy server process not found") for w in warns), warns


def test_stall_warning(tmp_path):
    r = tree(tmp_path)
    (tmp_path / "work" / "logs" / "policy_server_x.log").write_text("no chunks yet\n")
    mon = M.Monitor(args(tmp_path, "--stall-s", "5"), r)
    mon.t0 -= 10
    _, warns = mon.sample()
    assert any("no jit chunk logged" in w for w in warns), warns


def test_main_once_jsonl(tmp_path, capsys):
    r = tree(tmp_path)
    (tmp_path / "work" / "logs" / "policy_server_x.log").write_text(JIT.format(n=1, f=812.0))
    out = tmp_path / "mon.jsonl"
    assert M.main(["--workdir", str(tmp_path / "work"), "--no-clock", "--once", "--jsonl", str(out),
                   "--watchdog-pidfile", ""], r) == 0
    rows = [json.loads(x) for x in out.read_text().splitlines()]
    assert len(rows) == 1 and rows[0]["server"]["threads"] == 37 and "warnings" in rows[0]
    o = capsys.readouterr().out
    assert "monitor: 1 samples" in o and "srv rss" in o


def test_list_sensors(tmp_path, capsys):
    r = tree(tmp_path)
    M.list_sensors({"iio": r["iio"], "hwmon": r["hwmon"], "thermal": r["thermal"]})
    o = capsys.readouterr().out
    assert "ina260_u14" in o and "cpu-thermal" in o


def test_readonly_devmem_never_writes():
    assert not hasattr(M.ReadOnlyDevMem, "write")
    src = Path(M.__file__).read_text()
    assert "O_RDWR" not in src and "PROT_WRITE" not in src and ".write(" not in src.split("def main")[0].replace(
        "out.write(", "")  # fmt: skip
    assert time.time() > 0 and os.sep


def test_watchdog_alive(tmp_path):
    r = tree(tmp_path)
    wd = Path(r["proc"]) / "777"
    wd.mkdir()
    (wd / "cmdline").write_bytes(b"\x00".join([b"python3", b"fpga/board/plclock.py", b"watchdog", b"250", b""]))
    pf = tmp_path / "wd.pid"
    assert M.watchdog_alive(str(pf), r["proc"]) is None
    pf.write_text("777")
    assert M.watchdog_alive(str(pf), r["proc"]) is True
    pf.write_text("4242")  # a pid reused by another process
    assert M.watchdog_alive(str(pf), r["proc"]) is False
    (tmp_path / "work" / "logs" / "policy_server_x.log").write_text(JIT.format(n=1, f=812.0))
    mon = M.Monitor(M.parse_args(["--workdir", str(tmp_path / "work"), "--no-clock", "--watchdog-pidfile", str(pf)]), r)
    row, warns = mon.sample()
    assert row["watchdog"] is False and any("watchdog NOT RUNNING" in w for w in warns), warns
    assert "watchdog DEAD" in M.line(row)
