"""Checks for fpga/board/onboard_client.py (laptop or board; no device is needed or opened):
  1. option parsing: CPU lists, --fourcc, --camera-load, LeRobot overrides (--key=value replaces the default);
  2. device resolution on synthetic onboard_devices listings: auto picks the follower's by-id link and the
     C920 / 1e45:8022 capture nodes, fourcc auto (YUYV on separate buses, MJPG on one), explicit fourcc not
     listed -> error with the camera's formats, missing follower / cameras -> one SetupError naming every
     problem and what is present, front == wrist -> error, leader noted;
  3. the LeRobot arguments = laptop_client.ps1's (camera1 640x480 rotation 180, camera2 480x640 rotation 90,
     30 fps, warmup 3, max_relative_target 10, task, chunk settings) and they parse with LeRobot 0.6.2's own
     RobotClientConfig (draccus), incl. fourcc and a by-path camera with backend V4L2;
  4. --mock: forbid_hardware refuses serial.Serial.open / OpenCVCamera.connect; the mock's observation has the
     laptop shapes; main() --mock --dry-run never calls the device listing;
  5. the emulated cameras (yuyv, mjpg): ~30 fps, shapes (480, 640, 3) / (640, 480, 3), read_latest's max age;
  6. OnboardStats: frame counts / gaps, per-thread CPU on Linux, the ONBOARD line;
  7. StopControl (1st signal ends the loop at the tick, 3rd forces), safe_disconnect of a partly connected robot;
     main() exit codes: setup errors -> 2 with a CONTINUITY_RESULT line; real arm without a terminal -> 2;
  8. (opt-in --e2e) the whole client --mock [--camera-load mjpg] against build/brief/jit/e2e.py's stub server
     (stub FPGA, no board) over gRPC + the observation socket on localhost: CONTINUITY_RESULT duty, ONBOARD_STATS.

    C:/kp/lerobot-venv/Scripts/python.exe fpga/board/test_onboard_client.py [--e2e]
"""

from __future__ import annotations

import contextlib
import io
import json
import os
import socket
import subprocess
import sys
import tempfile
import threading
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from fpga.board import onboard_client as OC  # noqa: E402

REPO = Path(__file__).resolve().parents[2]
FOLLOWER = {"dev": "/dev/ttyACM0", "driver": "cdc_acm", "vidpid": "1a86:55d3", "serial": "5B79081154",
            "by_id": "/dev/serial/by-id/usb-1a86_USB_Single_Serial_5B79081154-if00", "role": "follower"}
LEADER = {"dev": "/dev/ttyACM1", "driver": "cdc_acm", "vidpid": "1a86:55d3", "serial": "5B90103067",
          "by_id": "/dev/serial/by-id/usb-1a86_USB_Single_Serial_5B90103067-if00", "role": "leader"}


def cam(idx, vidpid, bus, role, formats=(("YUYV", 640, 480, 30), ("MJPG", 640, 480, 30)), alts=(2400, 3072)):
    return {"dev": f"/dev/video{idx}", "index": idx, "vidpid": vidpid, "busnum": bus, "role": role, "name": role,
            "capture": True, "formats": [{"fourcc": f, "desc": f, "compressed": f == "MJPG",
                                          "sizes": [{"w": w, "h": h, "fps": [fps]}]} for f, w, h, fps in formats],
            "uvc_streaming": [{"ifnum": 1, "alts": [{"alt": i + 1, "bytes_per_uframe": b} for i, b in enumerate(alts)],
                               "bulk": False, "current_alt": 0}]}  # fmt: skip


FRONT = lambda bus=1, **k: cam(0, "046d:08e5", bus, "front", **k)  # noqa: E731
WRIST = lambda bus=1, **k: cam(2, "1e45:8022", bus, "wrist", **k)  # noqa: E731
META = {"dev": "/dev/video1", "index": 1, "vidpid": "046d:08e5", "busnum": 1, "role": "front", "capture": False,
        "meta": True, "formats": []}


def args(*extra):
    a, rest = OC.own_args(list(extra))
    assert not rest, rest
    return a


@contextlib.contextmanager
def fake_paths(*paths):
    """os.path.exists / os.access / realpath answer for these device paths (nothing exists on the laptop)."""
    real_exists, real_access, real_real = os.path.exists, os.access, os.path.realpath
    links = {FOLLOWER["by_id"]: "/dev/ttyACM0", LEADER["by_id"]: "/dev/ttyACM1"}
    known = set(paths) | {links.get(p, p) for p in paths}
    os.path.exists = lambda p: str(p) in known or real_exists(p)
    os.access = lambda p, m: str(p) in known or real_access(p, m)
    os.path.realpath = lambda p, **k: links.get(str(p), str(p)) if str(p).startswith("/dev") else real_real(p, **k)
    try:
        yield
    finally:
        os.path.exists, os.access, os.path.realpath = real_exists, real_access, real_real


def expect_setup_error(fn, *needles):
    try:
        fn()
    except OC.SetupError as e:
        for n in needles:
            assert n in str(e), (n, str(e))
        return str(e)
    raise AssertionError("no SetupError")


def test_parsing():
    assert OC.parse_cpus("") is None
    if (os.cpu_count() or 1) >= 4:
        assert OC.parse_cpus("0,2-3") == {0, 2, 3}
        assert OC.parse_cpus("1-3") == {1, 2, 3}
    expect_setup_error(lambda: OC.parse_cpus("3-1"), "bad CPU range")
    expect_setup_error(lambda: OC.parse_cpus("x"), "bad CPU list")
    expect_setup_error(lambda: OC.parse_cpus(str(os.cpu_count() or 1)), "names a CPU")
    assert OC.parse_fourcc("auto") == ("auto", "auto")
    assert OC.parse_fourcc("mjpg") == ("MJPG", "MJPG")
    assert OC.parse_fourcc("YUYV,mjpg") == ("YUYV", "MJPG")
    assert OC.parse_fourcc("none,auto") == ("none", "auto")
    expect_setup_error(lambda: OC.parse_fourcc("H264"), "--fourcc")
    assert OC.parse_camera_load("none") is None
    assert OC.parse_camera_load("mjpg") == ("mjpg", "mjpg")
    assert OC.parse_camera_load("yuyv,mjpg") == ("yuyv", "mjpg")
    expect_setup_error(lambda: OC.parse_camera_load("rgb"), "--camera-load")
    base = ["--fps=30", "--task=a b", "--robot.port=/dev/x"]
    assert OC.merge_lerobot(base, ["--fps=25", "--robot.disable_torque_on_disconnect=false"]) == [
        "--fps=25", "--task=a b", "--robot.port=/dev/x", "--robot.disable_torque_on_disconnect=false"]
    expect_setup_error(lambda: OC.merge_lerobot(base, ["--bogus"]), "--key=value")
    a, rest = OC.own_args(["--mock", "--guard", "--chunk_size_threshold=0.6", "--fps=25"])
    assert a.mock and a.fps == 25 and rest == ["--guard", "--chunk_size_threshold=0.6"], rest
    print("ok parsing")


def test_resolve():
    with fake_paths(FOLLOWER["by_id"], "/dev/video0", "/dev/video2"):
        # one bus: MJPG; follower by-id; leader noted
        d = OC.resolve_devices(args(), [FOLLOWER, LEADER], [FRONT(), META, WRIST()])
        assert d["port"] == FOLLOWER["by_id"] and d["port_dev"] == "/dev/ttyACM0", d
        assert d["cameras"]["camera1"]["ref"] == 0 and d["cameras"]["camera2"]["ref"] == 2, d
        assert [d["cameras"][k]["fourcc"] for k in ("camera1", "camera2")] == ["MJPG", "MJPG"], d
        assert d["same_bus"] and any("LEADER" in n for n in d["notes"]), d
        # separate buses: YUYV
        d = OC.resolve_devices(args(), [FOLLOWER], [FRONT(1), WRIST(2)])
        assert [d["cameras"][k]["fourcc"] for k in ("camera1", "camera2")] == ["YUYV", "YUYV"], d
        # explicit YUYV on one bus: allowed, with the bandwidth note
        d = OC.resolve_devices(args("--fourcc", "YUYV"), [FOLLOWER], [FRONT(), WRIST()])
        assert any("No space left on device" in n for n in d["notes"]), d["notes"]
        # a camera without MJPG 640x480@30 gets YUYV under auto; explicit MJPG for it is an error
        nomj = lambda: WRIST(formats=(("YUYV", 640, 480, 30), ("MJPG", 1280, 720, 30)))  # noqa: E731
        d = OC.resolve_devices(args(), [FOLLOWER], [FRONT(), nomj()])
        assert d["cameras"]["camera2"]["fourcc"] == "YUYV", d
        expect_setup_error(lambda: OC.resolve_devices(args("--fourcc", "MJPG"), [FOLLOWER], [FRONT(), nomj()]),
                           "does not list MJPG 640x480@30", "MJPG 1280x720@30")  # fmt: skip
        # none: LeRobot's default format
        d = OC.resolve_devices(args("--fourcc", "none,MJPG"), [FOLLOWER], [FRONT(), WRIST()])
        assert d["cameras"]["camera1"]["fourcc"] is None and d["cameras"]["camera2"]["fourcc"] == "MJPG"
        # explicit indexes, a metadata node is refused, same camera twice is refused
        expect_setup_error(lambda: OC.resolve_devices(args("--front", "1"), [FOLLOWER], [FRONT(), META, WRIST()]),
                           "not a video capture node")  # fmt: skip
        expect_setup_error(lambda: OC.resolve_devices(args("--front", "2", "--wrist", "2"), [FOLLOWER],
                                                      [FRONT(), WRIST()]), "same camera")  # fmt: skip
        # an unknown camera is taken by order, with a note
        unk = cam(2, "1234:5678", 1, "unknown")
        d = OC.resolve_devices(args(), [FOLLOWER], [FRONT(), unk])
        assert d["cameras"]["camera2"]["ref"] == 2 and any("by order" in n for n in d["notes"]), d
        # a by-path camera gets backend V4L2 and a quoted path in the LeRobot string
        bp = "/dev/v4l/by-path/platform-xhci-hcd.1.auto-usb-0:1.2:1.0-video-index0"
        with fake_paths(FOLLOWER["by_id"], "/dev/video0", bp):
            d = OC.resolve_devices(args("--wrist", bp), [FOLLOWER], [FRONT()])
        assert d["cameras"]["camera2"]["backend"] == OC.V4L2_BACKEND and d["cameras"]["camera1"]["backend"] is None
        assert f"index_or_path: '{bp}'" in OC.cameras_arg(d, 30, 3)
    # nothing plugged in: every problem at once, with what is present
    e = expect_setup_error(lambda: OC.resolve_devices(args(), [], []), "follower serial adapter not found",
                           "front camera (camera1) not found", "wrist camera (camera2) not found")  # fmt: skip
    assert "Present serial devices: none" in e
    # only the leader: still not found (never drive the leader)
    expect_setup_error(lambda: OC.resolve_devices(args(), [LEADER], [FRONT(), WRIST()]), "not found")
    # explicit port that does not exist
    expect_setup_error(lambda: OC.resolve_devices(args("--port", "/dev/ttyUSB9"), [FOLLOWER], [FRONT(), WRIST()]),
                       "/dev/ttyUSB9 does not exist")  # fmt: skip
    print("ok device resolution")


def test_lerobot_config():
    with fake_paths(FOLLOWER["by_id"], "/dev/video0", "/dev/video2"):
        d = OC.resolve_devices(args(), [FOLLOWER], [FRONT(), WRIST()])
    lr = OC.lerobot_args(args(), d)
    s = " ".join(lr)
    for want in ("--robot.type=so101_follower", f"--robot.port={FOLLOWER['by_id']}", "--robot.id=my_follower",
                 "--robot.max_relative_target=10", f"--task={OC.TASK}", "--server_address=127.0.0.1:8080",
                 "--policy_type=smolvla", f"--pretrained_name_or_path={OC.POLICY}", "--policy_device=cpu",
                 "--actions_per_chunk=50", "--chunk_size_threshold=0.5", "--aggregate_fn_name=weighted_average",
                 "--fps=30"):  # fmt: skip
        assert want in lr, (want, lr)
    assert ("camera1: {type: opencv, index_or_path: 0, width: 640, height: 480, fps: 30, rotation: 180, warmup_s: 3,"
            " fourcc: MJPG}") in s, s
    assert ("camera2: {type: opencv, index_or_path: 2, width: 480, height: 640, fps: 30, rotation: 90, warmup_s: 3,"
            " fourcc: MJPG}") in s, s
    try:
        cfg = OC.parse_config(lr)
    except ImportError as e:
        print(f"skip LeRobot parse ({e})")
        return
    c1, c2 = cfg.robot.cameras["camera1"], cfg.robot.cameras["camera2"]
    assert (c1.width, c1.height, c1.fps, int(c1.rotation.value), c1.fourcc, c1.warmup_s) == (640, 480, 30, 180, "MJPG", 3)
    assert (c2.width, c2.height, c2.fps, int(c2.rotation.value), c2.fourcc) == (480, 640, 30, 90, "MJPG")
    assert cfg.robot.max_relative_target == 10 and cfg.fps == 30 and cfg.task == OC.TASK and cfg.actions_per_chunk == 50
    bp = "/dev/v4l/by-path/platform-xhci-hcd.1.auto-usb-0:1.2:1.0-video-index0"
    with fake_paths(FOLLOWER["by_id"], "/dev/video0", bp):
        d = OC.resolve_devices(args("--wrist", bp, "--fourcc", "YUYV,MJPG"), [FOLLOWER], [FRONT()])
    cfg = OC.parse_config(OC.lerobot_args(args(), d))
    c1, c2 = cfg.robot.cameras["camera1"], cfg.robot.cameras["camera2"]
    assert c1.fourcc == "YUYV" and c2.fourcc == "MJPG" and int(c2.backend) == OC.V4L2_BACKEND, (c1, c2)
    assert Path(c2.index_or_path).name == Path(bp).name, c2.index_or_path
    # the mock's arguments parse too (the robot config is ignored by the mock)
    cfg = OC.parse_config(OC.lerobot_args(args("--mock"), None))
    assert cfg.robot.port == "mock-no-serial-port" and not cfg.robot.cameras
    print("ok LeRobot config (laptop_client.ps1's settings, parsed by RobotClientConfig)")


def test_mock_guards():
    a = args("--mock", "--mock-read-ms", "1")
    robot = OC.make_mock(a, None)
    robot.connect()
    obs = robot.get_observation()
    assert obs["camera1"].shape == (480, 640, 3) and obs["camera2"].shape == (640, 480, 3), {k: getattr(v, "shape", v) for k, v in obs.items()}
    assert set(robot.observation_features) >= {"camera1", "camera2", "gripper.pos"}
    assert robot.send_action({"gripper.pos": 5.0})["gripper.pos"] == 5.0 and robot.get_observation()["gripper.pos"] == 5.0
    robot.disconnect()
    # forbid_hardware, in a child process (it patches classes for good)
    code = ("import sys; sys.path.insert(0, %r); from fpga.board import onboard_client as OC; print(OC.forbid_hardware())\n"
            "import serial\ntry:\n    serial.Serial('/dev/ttyACM0')\n    print('OPENED')\nexcept RuntimeError as e:\n    print('REFUSED', e)\n"
            "from lerobot.cameras.opencv import OpenCVCamera, OpenCVCameraConfig\n"
            "try:\n    OpenCVCamera(OpenCVCameraConfig(index_or_path=0, width=640, height=480, fps=30)).connect()\n    print('CAM OPENED')\n"
            "except RuntimeError as e:\n    print('CAM REFUSED', e)\n") % str(REPO)  # fmt: skip
    p = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, timeout=180)
    assert "REFUSED" in p.stdout and "OPENED" not in p.stdout.replace("REFUSED", ""), p.stdout + p.stderr
    assert "CAM REFUSED" in p.stdout, p.stdout + p.stderr
    # main --mock --dry-run never lists devices
    real = OC.resolve_devices
    OC.resolve_devices = lambda *a_, **k_: (_ for _ in ()).throw(AssertionError("device listing in --mock"))
    try:
        out = io.StringIO()
        with contextlib.redirect_stdout(out):
            code = OC.main(["--mock", "--dry-run", "--camera-load", "yuyv"])
        assert code == 0 and "DRY RUN" in out.getvalue() and "MOCK follower" in out.getvalue(), out.getvalue()
    finally:
        OC.resolve_devices = real
    print("ok mock (no serial port / camera open; laptop shapes; no device listing)")


def test_emulated_cameras():
    for load in ("yuyv", "mjpg"):
        st = OC.OnboardStats()
        a = args("--mock", "--camera-load", load)
        cams = OC.emulated_cameras(a, st)
        for c in cams.values():
            c.connect()
        t0 = time.perf_counter()
        time.sleep(1.5)
        shapes = {k: c.read_latest().shape for k, c in cams.items()}
        n = {k: c.frames for k, c in cams.items()}
        dt = time.perf_counter() - t0
        for c in cams.values():
            c.disconnect()
        assert shapes == {"camera1": (480, 640, 3), "camera2": (640, 480, 3)}, shapes
        for k, v in n.items():
            assert 30 * dt * 0.8 <= v <= 30 * dt + 8, (load, k, v, dt)  # 30 fps (connect's first frame included)
        assert set(st.cams) == {"camera1", "camera2"} and all(c["n"] >= 30 for c in st.cams.values()), st.cams
        stale = cams["camera1"]
        stale.latest_t = time.perf_counter() - 1.0
        try:
            stale.read_latest()
            raise AssertionError("no TimeoutError for a 1 s old frame")
        except TimeoutError:
            pass
        print(f"ok emulated cameras {load}: {n} frames in {dt:.1f} s, shapes {shapes}")


def test_stats():
    st = OC.OnboardStats()
    base = st.sample()
    for i in range(5):
        st.frame("camera1", 100.0 + i * 0.033)
    st.frame("camera1", 100.0 + 4 * 0.033 + 0.080)  # one 80 ms gap
    x = 0
    for i in range(300000):  # some CPU on this thread
        x += i
    end = st.sample()
    w = st.window(base, end)
    assert w["cameras"]["camera1"]["frames"] == 6 and w["cameras"]["camera1"]["gaps_over_50ms"] == 1, w
    assert abs(w["cameras"]["camera1"]["max_gap_ms"] - 80.0) < 0.5, w
    if sys.platform.startswith("linux"):
        assert w["threads_cpu_pct"], w
        m = OC._mem()
        assert m["client_rss_mb"] > 10 and m["client_peak_mb"] >= m["client_rss_mb"] and m["board_available_mb"] > 0, m
        # a thread that ends before the final sample (the obs sender at shutdown) keeps its CPU in the window
        st2 = OC.OnboardStats()
        a0 = st2.sample()
        go = threading.Event()

        def burn():
            t_end = time.thread_time() + 0.3
            while time.thread_time() < t_end:
                pass
            go.wait(2)

        t = threading.Thread(target=burn, name="obs-sender")
        t.start()
        time.sleep(0.6)
        st2.refresh_threads()  # the stats loop's 2 s refresh
        go.set()
        t.join()
        w2 = st2.window(a0, st2.sample())
        assert w2["threads_cpu_pct"].get("obs-sender", 0) > 1, w2["threads_cpu_pct"]
    line = st.line(w, {"ams:temp1": 40.0})
    assert line.startswith("ONBOARD ") and "camera1" in line and "temps C 40" in line and "RSS" not in line, line
    line = st.line(w, {}, None, {"client_rss_mb": 412.0, "client_peak_mb": 420.0, "board_available_mb": 1500.0})
    assert "client RSS 412 MB (peak 420), board available 1500 MB" in line, line
    print(f"ok stats ({line[:110]}...)")


def test_stop_control():
    import signal

    class C:
        shutdown_event = threading.Event()

    sc = OC.StopControl()
    sc.client = C()
    out = io.StringIO()
    with contextlib.redirect_stdout(out):
        sc.handler(signal.SIGINT, None)  # 1st: end the loop at the end of the tick
        assert C.shutdown_event.is_set()
        sc.handler(signal.SIGTERM, None)  # 2nd: ignored
        try:
            sc.handler(signal.SIGINT, None)  # 3rd: forced
            raise AssertionError("no KeyboardInterrupt at the 3rd signal")
        except KeyboardInterrupt:
            pass
    assert "stopping at the end of this control tick" in out.getvalue() and "still stopping" in out.getvalue()

    class Bus:
        is_connected = True
        calls = []

        def disconnect(self, torque):
            self.calls.append(torque)

    class Cam:
        is_connected, thread, n = True, None, 0

        def disconnect(self):
            Cam.n += 1

    class PartRobot:  # LeRobot refuses to disconnect a partly connected robot
        bus, cameras = Bus(), {"camera1": Cam()}
        config = type("Cfg", (), {"disable_torque_on_disconnect": True})()

        def disconnect(self):
            raise RuntimeError("not connected")

    msgs = []
    OC.safe_disconnect(PartRobot(), msgs.append)
    assert Bus.calls == [True] and Cam.n == 1, (Bus.calls, Cam.n, msgs)
    # before StopControl is installed, SIGTERM / SIGHUP raise KeyboardInterrupt (the connect / load disconnect path)
    saved = {s: signal.getsignal(getattr(signal, s)) for s in ("SIGTERM", "SIGHUP") if hasattr(signal, s)}
    try:
        OC.early_signals()
        for s in saved:
            assert signal.getsignal(getattr(signal, s)) is signal.default_int_handler, s
        try:
            signal.getsignal(signal.SIGTERM)(signal.SIGTERM, None)
            raise AssertionError("no KeyboardInterrupt from SIGTERM's early handler")
        except KeyboardInterrupt:
            pass
    finally:
        for s, h in saved.items():
            signal.signal(getattr(signal, s), h)
    print("ok stop control (1st signal = end of tick, 3rd = forced) and partial disconnect (torque off)")


def test_main_errors():
    out = io.StringIO()
    with contextlib.redirect_stdout(out):
        code = OC.main(["--camera-load", "mjpg"])  # camera load without --mock
    assert code == 2 and "CONTINUITY_RESULT" in out.getvalue() and "--camera-load" in out.getvalue(), out.getvalue()
    out = io.StringIO()
    with contextlib.redirect_stdout(out):
        code = OC.main(["--mock", "--shadow"])
    assert code == 2 and "pick one" in out.getvalue(), out.getvalue()
    real_resolve, real_tty = OC.resolve_devices, sys.stdin
    OC.resolve_devices = lambda a: {"port": "/dev/ttyACM0", "port_dev": "/dev/ttyACM0", "cameras": {
        k: {"ref": i, "dev": f"/dev/video{i}", "fourcc": "MJPG", "backend": None} for k, i in (("camera1", 0), ("camera2", 2))},
        "same_bus": True, "bandwidth": "test", "notes": []}  # fmt: skip
    sys.stdin = io.StringIO("")  # not a terminal
    cal_dir = tempfile.mkdtemp(prefix="onboard_cal_")
    (Path(cal_dir) / "my_follower.json").write_text("{}")
    try:
        out = io.StringIO()
        with contextlib.redirect_stdout(out):
            code = OC.main([f"--robot.calibration_dir={cal_dir}"])
        assert code == 2 and "needs a terminal" in out.getvalue() and out.getvalue().strip().splitlines()[-1].startswith(
            "CONTINUITY_RESULT"), out.getvalue()  # fmt: skip
        assert "calibration " in out.getvalue() and "DIFFERS from the laptop's" in out.getvalue(), out.getvalue()
        # no calibration file: LeRobot would re-calibrate at connect -> stop before anything is opened
        out = io.StringIO()
        with contextlib.redirect_stdout(out):
            code = OC.main([f"--robot.calibration_dir={cal_dir}/missing"])
        assert code == 2 and "NEW calibration" in out.getvalue() and "needs a terminal" not in out.getvalue(), out.getvalue()
    finally:
        OC.resolve_devices, sys.stdin = real_resolve, real_tty
    if not hasattr(os, "sched_setaffinity"):
        out = io.StringIO()
        with contextlib.redirect_stdout(out):
            code = OC.main(["--mock", "--cpus", "0", "--dry-run"])
        assert code == 2 and "need Linux" in out.getvalue(), out.getvalue()
    else:
        before = os.sched_getaffinity(0)
        msgs = OC.apply_thread_sched(before, None)
        assert msgs and "NOT" not in msgs[0], msgs
    print("ok main exit codes (setup errors -> 2 with a CONTINUITY_RESULT line)")


# ---------------------------------------------------------------- opt-in: the whole client against e2e's stub server
def _free_port() -> int:
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        return s.getsockname()[1]


def _wait_port(port: int, timeout: float = 90.0) -> bool:
    t = time.time() + timeout
    while time.time() < t:
        with socket.socket() as s:
            if s.connect_ex(("127.0.0.1", port)) == 0:
                return True
        time.sleep(0.25)
    return False


def e2e(camera_load: str = "mjpg", secs: float = 12.0, fpga_s: float = 0.8, sigint_after: float = 0.0) -> dict:
    """sigint_after > 0: no --run-secs; a real SIGINT (signal.raise_signal, as a Ctrl-C) that long after start."""
    port, obs = _free_port(), _free_port()
    py = sys.executable
    env = dict(os.environ, PYTHONUNBUFFERED="1")
    logs = Path(tempfile.mkdtemp(prefix="onboard_e2e_"))
    slog = open(logs / "server.log", "w")
    srv = subprocess.Popen([py, str(REPO / "build/brief/jit/e2e.py"), "server", "--schedule", "jit", "--inflight", "2",
                            "--fpga-s", str(fpga_s), "--port", str(port), "--fast-host", "--lazy-obs",
                            "--obs-socket-port", str(obs)], stdout=slog, stderr=subprocess.STDOUT, env=env)  # fmt: skip
    try:
        assert _wait_port(port) and _wait_port(obs), "stub server did not open its ports"
        ca = ["--mock", "--camera-load", camera_load, "--server", f"127.0.0.1:{port}", "--obs-socket",
              f"127.0.0.1:{obs}", "--obs-socket-no-fallback", "--policy", "stub", "--continuity-warm-s", "5",
              "--continuity-log-s", "5", "--continuity-json", str(logs / "continuity.jsonl")]  # fmt: skip
        if sigint_after > 0:
            code = ("import signal, sys, threading; sys.path.insert(0, %r); from fpga.board import onboard_client as OC;"
                    " threading.Timer(%r, lambda: signal.raise_signal(signal.SIGINT)).start(); sys.exit(OC.main(%r))"
                    ) % (str(REPO), sigint_after, ca)  # fmt: skip
            cmd = [py, "-c", code]
        else:
            cmd = [py, str(REPO / "fpga/board/onboard_client.py"), *ca, "--run-secs", str(secs)]
        p = subprocess.run(cmd, capture_output=True, text=True, env=env, timeout=secs + sigint_after + 180,
                           cwd=str(logs))  # fmt: skip
        (logs / "client.log").write_text(p.stdout + p.stderr)
        lines = p.stdout.strip().splitlines()
        assert p.returncode == 0, f"client exit {p.returncode}; log {logs / 'client.log'}"
        if sigint_after > 0:
            assert "SIGINT: stopping at the end of this control tick" in p.stdout, p.stdout[-2000:]
        assert lines[-1].startswith("CONTINUITY_RESULT "), lines[-3:]
        res = json.loads(lines[-1].split(" ", 1)[1])
        st = json.loads(next(ln for ln in lines if ln.startswith("ONBOARD_STATS ")).split(" ", 1)[1])
        live = [ln for ln in (p.stdout + p.stderr).splitlines() if "ONBOARD 5s" in ln or "CONTINUITY 5s" in ln]
        return {"result": res, "stats": st, "live_lines": live[-4:], "log_dir": str(logs)}
    finally:
        srv.kill()
        srv.wait()
        slog.close()


def test_e2e():
    for load in ("mjpg", "none"):
        r = e2e(load)
        res, st = r["result"], r["stats"]
        print(f"e2e --camera-load {load}: duty {res['duty']} ticks {res['ticks']} stalls {res['stall_episodes']} tick"
              f" {res['tick_period_ms_mean']} ms, D {res.get('D_s')}; client CPU {st.get('process_cpu_pct_of_one_core')}%"
              f" threads {st.get('threads_cpu_pct')} cameras {st.get('cameras')}; logs {r['log_dir']}")  # fmt: skip
        for ln in r["live_lines"]:
            print("   ", ln[-200:])
        assert res["duty"] is not None and res["ticks"] > 100, res
        assert 31.0 < res["tick_period_ms_mean"] < 36.0, res
        if load != "none":
            for k in ("camera1", "camera2"):
                assert st["cameras"][k]["fps"] > 25, st["cameras"]
    r = e2e("mjpg", sigint_after=25.0)  # Ctrl-C: the loop ends at the tick, stop + result lines still come
    res = r["result"]
    assert res["duty"] is not None and res["ticks"] > 30, res
    print(f"e2e SIGINT after 25 s: clean stop, exit 0, CONTINUITY_RESULT last (duty {res['duty']}, ticks {res['ticks']},"
          f" window {res.get('window')}); logs {r['log_dir']}")  # fmt: skip


if __name__ == "__main__":
    test_parsing()
    test_resolve()
    test_lerobot_config()
    test_mock_guards()
    test_emulated_cameras()
    test_stats()
    test_stop_control()
    test_main_errors()
    if "--e2e" in sys.argv:
        test_e2e()
    print("ALL OK")
