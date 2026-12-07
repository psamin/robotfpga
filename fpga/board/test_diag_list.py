"""fpga/board/diag_list.py without a board: register / status / record decoding, where a list stopped (mode
error, bad check word), a hung start located by step mode, the throwaway list after an ap_rst mid-call (the
round-2 GEMM unit's static state), step mode == free-running, and the board-fact helpers (PL clock, AMS
temperatures, the engine-process and overlay guards) on fake sysfs/procfs trees. Needs numpy and torch.

    <venv>/python -m pytest fpga/board/test_diag_list.py -q
    <venv>/python fpga/board/test_diag_list.py            # without pytest

With FPGA_CKPT=<-12392 dir>, FPGA_BATCHES=<frame_*.pt dir> and DIAG_SLOW=1 also locate-chunk on the mock
backend (one whole chunk in step mode through the kernels' emulators, then free-running: equal bit for
bit; slow).
"""

import os
import struct
import sys
import tempfile
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from fpga.board import diag_list as D  # noqa: E402

K, C = D.K, D.C


def test_mock_scenarios():
    for s in ("ok", "mode-error", "hang", "reset"):
        assert D.run_mock(s) == 0, s
    assert D.main(["--mock", "ok"]) == 0


def test_registers_and_stop_after_end():
    mmio, ip, mem, buf = D.mock_board()
    r = D.throwaway(ip, mem, buf.paddr)
    assert r["ok"] and r["ap_return"] == hex((3 << 8) | C.ST_END), r
    regs = D.decode_regs(D.read_regs(mmio))
    assert regs["ap_ctrl"]["idle"] and regs["ap_ctrl"]["state"] == "idle"
    assert regs["ap_return"] == {"raw": hex(0x300), "next": 3, "status": "END"}
    assert regs["mode"] == {"raw": hex(0xA5 << 24), "magic_ok": True, "step": False, "first": 0}
    assert regs["list_base"] == hex(buf.paddr) and regs["status_addr"] == hex(buf.paddr + 4096)
    assert regs["pointers_zero"]
    stop = D.stop_point(regs, D.decode_status(mem.read(buf.paddr + 4096, C.STATUS_BYTES)), mem.read)
    assert stop["index"] == 3 and stop["record"]["op"] == "END" and stop["status_matches_ap_return"], stop
    # AP_CTRL is clear-on-read: read_ctrl=False leaves it alone (another process's ap_done survives)
    assert D.read_regs(mmio, read_ctrl=False)["AP_CTRL"] is None
    print("registers after END: idle, ap_return 3/END, M/K/N decoded, pointers 0")


def test_stop_on_bad_check_and_mode_error():
    mmio, ip, mem, buf = D.mock_board()
    base = buf.paddr
    cmds = D.throwaway_list(base)
    blob = bytearray(K.encode_list(cmds))
    blob[2 * 256 + 40] ^= 0x10  # record 2 (NORM): one bit of a slot field, check word not updated
    mem.write(base, bytes(blob))
    for k, v in D.throwaway_inputs().items():
        mem.write(base + D.SC[k], v)
    r = ip.run(base, base + 4096)
    assert r == (2 << 8) | C.ST_BAD_CHECK, hex(r)
    out = D.show(mmio, mem.read, None)
    rec = out["stop"]["record"]
    assert out["stop"]["index"] == 2 and out["stop"]["ap_return_status"] == "BAD_CHECK"
    assert rec["decode"] == "BAD_CHECK" and rec["check"]["stored"] != rec["check"]["computed"], rec
    # a record the host's validate would also refuse: the IP's ME code and the host's agree
    cmds[0].p = {C.P_EPS: 1}  # QUANT_X takes no p0: ME_PARAM
    mem.write(base, K.encode_list(cmds))
    r = ip.run(base, base + 4096)
    out = D.show(mmio, mem.read, None)
    assert r & 0xFF == C.ST_MODE_ERROR and out["stop"]["index"] == 0, hex(r)
    assert out["stop"]["mode_error"] == out["stop"]["record"]["host_validate"] == "PARAM", out["stop"]
    # the record as built: equals_built_record
    d = D.describe_record(K.encode(cmds[1]), 1, cmds[1])
    assert (
        d["equals_built_record"]
        and d["op"] == "GEMM"
        and d["flags"] == ["BIAS"]
        and d["host_validate"] == "OK"
    )
    print("stop point: BAD_CHECK at 2 (check words shown), MODE_ERROR PARAM at 0 (IP and host agree)")


def test_hang_located_by_step_mode():
    mmio, ip, mem, buf = D.mock_board()
    base = buf.paddr
    cmds = D.throwaway_list(base)
    mem.write(base, K.encode_list(cmds))
    mmio.hang_at = {2}
    try:
        ip.run(base, base + 4096)
    except TimeoutError:
        pass
    else:
        raise AssertionError("no timeout")
    out = D.show(mmio, mem.read, None)
    assert out["stop"]["state"] == "busy" and out["stop"]["start_index"] == 0, out["stop"]
    try:
        D.throwaway(ip, mem, base)  # refused while the IP is busy
    except RuntimeError as e:
        assert "not idle" in str(e)
    else:
        raise AssertionError("throwaway ran on a busy IP")
    mmio.reset()
    step = D.StepIp(ip, mem, 0.1, cmds)
    try:
        step.run(base, base + 4096)
    except D.HangLocated as h:
        assert h.index == 2 and h.record["op"] == "NORM" and h.record["equals_built_record"], h.record
    else:
        raise AssertionError("hang not located")
    assert [p[0] for p in step.profile] == [0, 1]  # records 0 and 1 finished, one start each
    print("hang: show says busy from record 0; step mode names record 2 (NORM)")


def test_step_equals_run_and_yield():
    for yield_at in (None, 0):
        outs = []
        for stepped in (False, True):
            mmio, ip, mem, buf = D.mock_board()
            base = buf.paddr
            cmds = D.throwaway_list(base)
            if yield_at is not None:
                cmds[yield_at].flags |= C.F_YIELD
            mem.write(base, K.encode_list(cmds))
            for k, v in D.throwaway_inputs().items():
                mem.write(base + D.SC[k], v)
            run = D.StepIp(ip, mem, 0.5) if stepped else ip
            seq, idx = [], 0
            while True:
                r = run.run(base, base + 4096, idx)
                st = K.parse_status(mem.read(base + 4096, C.STATUS_BYTES))
                seq.append((r, st["done"], st["code"]))
                if r & 0xFF != C.ST_YIELD:
                    break
                idx = r >> 8
            outs.append((seq, mem.read(base + 8192, D.SC["zs"] + 4096 - 8192)))
        assert outs[0] == outs[1], (yield_at, outs[0][0], outs[1][0])
    print(
        "step mode: the same ap_return, done counts and output bytes as free-running (with and without YIELD)"
    )


def test_clock_report():
    def regs(div0, fbdiv=90, div2=1):
        return {0xFF5E00C0: (div0 << 8) | (1 << 16), 0xFF5E0020: (fbdiv << 8) | (div2 << 16)}

    r = D.clock_report(regs(6).get, expect_mhz=250)
    assert (
        r["pll"] == "IOPLL" and abs(r["pll_mhz"] - 1500) < 0.1 and r["ok"] and abs(r["mhz"] - 250) < 0.01
    ), r
    assert abs(r["divider_steps"][7] - 214.286) < 0.01
    r = D.clock_report(regs(5).get, expect_mhz=250)  # 300 MHz: the block design's default, above closure
    assert not r["ok"] and "ABOVE" in r["warning"], r
    r = D.clock_report(regs(7).get, expect_mhz=214.29)
    assert r["ok"], r
    print("clock: IOPLL 1500 / 6 = 250 ok, / 5 = 300 flagged above, / 7 = 214.29 ok")


def test_board_fact_helpers():
    with tempfile.TemporaryDirectory() as t:
        dev = Path(t, "iio", "iio_device0")  # sysfs: iio:device0 (no ":" on Windows)
        dev.mkdir(parents=True)
        (dev / "name").write_text("xilinx-ams\n")
        (dev / "in_temp7_pl_temp_raw").write_text("40000\n")
        (dev / "in_temp7_pl_temp_offset").write_text("-36058\n")
        (dev / "in_temp7_pl_temp_scale").write_text("7.771514892\n")
        other = Path(t, "iio", "iio_device1")
        other.mkdir()
        (other / "name").write_text("something-else\n")
        (other / "in_temp0_raw").write_text("1\n")
        temps = D.ams_temps(str(Path(t, "iio")), "iio_device*")
        assert list(temps) == ["temp7_pl_temp"] and abs(temps["temp7_pl_temp"] - 30.6) < 0.1, temps
        proc = Path(t, "proc")
        for pid, cmd in (
            (101, b"python3\0fpga/board/serve_policy_fpga.py\0--port\x008080\0"),
            (102, b"bash\0"),
        ):
            Path(proc, str(pid)).mkdir(parents=True)
            Path(proc, str(pid), "cmdline").write_bytes(cmd)
        found = D.other_engine_procs(str(proc))
        assert [p for p, _ in found] == [101], found
        mgr = Path(t, "state")
        mgr.write_text("operating\n")
        pq = Path(t, "pynq")
        pq.mkdir()
        (pq / "global_pl_state_.json").write_text('{"bitfile_name": "/home/ubuntu/smolvla/float_list.bit"}')
        st = D.overlay_state(str(mgr), str(pq / "*.json"), str(Path(t, "no_marker.json")))
        assert st["float_top_loaded"] and st["pynq_bitfiles"] == ["/home/ubuntu/smolvla/float_list.bit"], st
        (pq / "global_pl_state_.json").write_text(
            '{"bitfile_name": "/lib/firmware/xilinx/k26-starter-kits.bit"}'
        )
        nomark = str(Path(t, "no_marker.json"))
        assert not D.overlay_state(str(mgr), str(pq / "*.json"), nomark)["float_top_loaded"]
        # load_overlay.py's marker in /run (proposed patch) is enough on its own
        mark = Path(t, "marker.json")
        mark.write_text('{"bit": "float_tp4_list.bit", "clock_mhz": 250.0}')
        assert D.overlay_state(str(mgr), str(pq / "none*.json"), str(mark))["float_top_loaded"]
        mgr.write_text("unknown\n")
        assert not D.overlay_state(str(mgr), str(pq / "*.json"), str(mark))["float_top_loaded"]
    print("AMS temperature, engine-process scan and overlay guard on fake sysfs / procfs")


def test_status_done_patch():
    """StepIp rewrites only word 0 lane 3 (done) of the status block."""
    mmio, ip, mem, buf = D.mock_board()
    base = buf.paddr
    mem.write(base, K.encode_list(D.throwaway_list(base)))
    for k, v in D.throwaway_inputs().items():
        mem.write(base + D.SC[k], v)
    r = D.StepIp(ip, mem, 0.5).run(base, base + 4096)
    w = struct.unpack("<12I", mem.read(base + 4096, C.STATUS_BYTES))
    assert (
        r == (3 << 8) | C.ST_END and w[0] == C.ST_END and w[1] == 3 and w[3] == 3 and w[5] == C.STATUS_MAGIC
    )
    print("step mode: the status block's done count is the sum over the steps (3)")


def test_locate_chunk_mock():
    if not (os.environ.get("FPGA_CKPT") and os.environ.get("FPGA_BATCHES") and os.environ.get("DIAG_SLOW")):
        print("skipped (FPGA_CKPT, FPGA_BATCHES, DIAG_SLOW=1)")
        return
    rc = D.main(["locate-chunk", "--mock-backend", "--model", os.environ["FPGA_CKPT"],
                 "--batches", os.environ["FPGA_BATCHES"], "--per-record-timeout", "600"])  # fmt: skip
    assert rc == 0


if __name__ == "__main__":
    np.set_printoptions(precision=4)
    for name, fn in list(globals().items()):
        if name.startswith("test_"):
            fn()
            print(f"PASS {name}", flush=True)
    print("ALL PASS")
