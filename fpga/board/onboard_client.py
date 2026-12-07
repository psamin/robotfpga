"""ONBOARD robot client: LeRobot 0.6.2's robot client running ON THE KR260, with the follower's USB serial adapter
and both USB cameras plugged into the board, against the policy server on the same board (localhost). The laptop
only shows the ssh terminal: it does nothing for the model, the robot I/O or the transport.

    cd /home/ubuntu/smolvla && /home/ubuntu/lerobot-venv/bin/python fpga/board/onboard_client.py [options]
    fpga/board/run_onboard.sh [options]        # the one-command launcher: server check / start, preflight, this

What runs (every patch is in memory only; no LeRobot file changes; values, actions and observations are LeRobot's):
  - LeRobot 0.6.2's RobotClient (control loop at --fps 30, chunk_size_threshold 0.5, weighted_average, one
    receiver thread) with exactly the laptop launcher's robot and policy settings (fpga/board/laptop_client.ps1):
    so101_follower id my_follower, max_relative_target 10, camera1 = front C920 640x480 rotation 180, camera2 =
    wrist 640x480 captured -> 480x640 rotation 90, 30 fps, warmup 3 s, task "Pick up the medicine bottle and
    place it on the plate", psamin's -12392 checkpoint (--policy), actions_per_chunk 50;
  - fpga/board/fast_client.py's patches: compact reply decoder (--no-fast-reply: off) and the paced non-blocking
    observation sender (--obs-sender paced|async|stock); fast_client's other flags (--guard, --health-log-s, ...)
    pass through;
  - observations over the plain TCP socket to the server's --obs-socket (fast_host.patch_obs_socket,
    --obs-socket 127.0.0.1:8081; "off" = LeRobot's gRPC send; gRPC fallback if the socket drops unless
    --obs-socket-no-fallback); --obs-handoff scatter|shm (fpga/board/obs_handoff.py, default socket = unchanged):
    the same pickle bytes with fewer copies on the ARM (scatter: frames straight from numpy memory into the
    socket, client only; shm: written once into shared memory for a server with --obs-shm 8082, else scatter);
  - the live continuity indicator (fpga/board/continuity.py): a CONTINUITY line every --continuity-log-s s,
    JSON lines in --continuity-json, and the final CONTINUITY_RESULT {json} as the LAST line of the output;
  - an ONBOARD line every --stats-s s (this process's CPU by thread: control loop, sender, receiver, each camera
    thread, gRPC; the board's per-core busy %; each camera's delivered fps and largest frame gap; temperatures)
    and a final ONBOARD_STATS {json} (from --continuity-warm-s after the first action to the stop) just before
    CONTINUITY_RESULT. The ARM cost of the client matters here: ARM CPU / DDR activity inflates the FPGA time.

Devices (fpga/board/onboard_devices.py; read-only: nothing is opened to find them):
  --port auto|PATH     auto: the follower's CH343 (1a86:55d3 serial 5B79081154) by its /dev/serial/by-id link
  --front / --wrist auto|INDEX|PATH   auto: the C920 (046d:08e5) / the 1e45:8022 capture nodes; a path (e.g. a
                       /dev/v4l/by-path link) gets OpenCV's V4L2 backend (LeRobot's ANY tries FFMPEG first)
  --fourcc auto|YUYV|MJPG|none or FRONT,WRIST   auto: YUYV when the cameras are on different USB2 buses, MJPG
                       when they share one (two 640x480@30 YUYV streams may not fit; onboard_devices' verdict); an
                       explicit format must be listed by the camera at 640x480@30, or the client stops with the
                       formats it does list. none = LeRobot's default (the driver's current format)
  Missing / unreadable devices stop the client before anything is opened, with what IS present.

CPU placement (Linux; scheduling only, no value changes):
  --cpus LIST          this process's CPU affinity, set before any thread exists (every thread inherits it:
                       control loop, sender, receiver, gRPC, cameras), e.g. 0 (with sshd) when the server runs
                       with --cpu-split 1-3/0, or 0-3 (unchanged)
  --camera-cpus LIST   the camera read threads' own affinity (default: --cpus)
  --nice N / --camera-nice N   nice value of the process / of the camera threads (a negative value needs root;
                       NOT-set lines say so and the client runs on)
  --switch-interval-ms X  sys.setswitchinterval in this process

Camera decode (fpga/board/gated_cam.py; build/brief/l19/gated_cam.md; default always = LeRobot's read loop):
  --camera-decode always|gated|ondemand
                       gated: the camera threads dequeue EVERY frame (videocapture.grab(), no decode) and decode
                       (retrieve() + LeRobot's own post-processing) only the frames that arrive from one frame
                       period + --camera-decode-budget-ms (12) before a capture the paced / off-grid sender
                       predicts, and every frame whenever nothing is predicted (start-up, learning, fallback, an
                       empty action queue, a non-paced sender); a capture that finds the newest frame not decoded
                       decodes it itself (on demand). ondemand: the threads never decode. The frame an
                       observation gets is the newest one the camera delivered, with LeRobot's pixels, colour
                       order and rotation. Real cameras: OpenCV's V4L2 backend only (others keep LeRobot's loop);
                       --mock --camera-load: the emulated cameras do the same per-frame work (driver copy always,
                       decode gated). ONBOARD lines / ONBOARD_STATS then show decodes per second per camera
  --camera-grab-lead-ms X  the camera thread sleeps until X ms (4) before the next frame is due, outside the
                       capture lock (an on-demand decode never waits for a whole frame period)

Without hardware:
  --mock               build/brief/jit/e2e.py's MockFollower (6 joints that follow the commanded action) instead of
                       the SO-101: NO serial port and NO camera is opened (serial.Serial.open, scservo's
                       PortHandler.openPort and OpenCVCamera.connect are refused in this process). Frames: the
                       mock's fixed random frames, or with --camera-load the emulated cameras' frames
  --camera-load none|yuyv|mjpg|FRONT,WRIST   (--mock only) two emulated camera read threads at --fps with the
                       real per-frame work: a driver-side copy of the frame bytes, OpenCV's YUYV->BGR (cvtColor)
                       or MJPG decode (imdecode of q85 4:2:2 JPEGs made from the repo's real frames + sensor-like
                       noise, build/brief/l14/cam_load.py), LeRobot's BGR->RGB + rotate, latest-frame hand-off
                       (read_latest semantics, 500 ms max age); on --camera-cpus. The kernel's USB/uvcvideo work
                       is not modelled
  --mock-read-ms R / --mock-write-ms W   the mock's bus time per get_observation / send_action (the SO-101's
                       real bus time is unknown until measured)
  --shadow             the REAL arm and cameras, but Goal_Position is never written (the arm holds its pose):
                       build/brief/l11/arm_client.py's no-motion rehearsal (same sync_read per action)

Run control: --run-secs T stops T s after the warm-up (0: until Ctrl-C); --yes skips the real-arm prompt;
--dry-run resolves the devices, parses LeRobot's config and prints everything, then exits (nothing is opened,
connected or started). Extra LeRobot arguments (--key=value, e.g. --robot.disable_torque_on_disconnect=false)
override the defaults.

Stopping: Ctrl-C (or SIGTERM, or SIGHUP when the ssh terminal goes away) once = stop at the end of the current
control tick, then LeRobot's stop (robot disconnect: torque OFF unless disable_torque_on_disconnect=false). More
Ctrl-C while it stops are ignored until the 3rd, which forces an immediate exit. A device error at connect or a
policy server that does not answer still disconnects whatever was connected (torque off).
Exit code: 0 = ran and stopped, 2 = device / configuration error, 3 = the policy server did not answer.
"""

from __future__ import annotations

import argparse
import importlib.util
import json
import os
import re
import signal
import sys
import threading
import time
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO))

POLICY = "/home/ubuntu/smolvla/ckpt/smolvla-so101_medicine_bottle_pickplace-12392-native"
TASK = "Pick up the medicine bottle and place it on the plate"
CAMS = {  # LeRobot's output size after the rotation, as laptop_client.ps1 (= onboard_devices.CAMS_LAPTOP)
    "camera1": {"role": "front", "width": 640, "height": 480, "rotation": 180},
    "camera2": {"role": "wrist", "width": 480, "height": 640, "rotation": 90},
}
CAP_W, CAP_H = 640, 480  # both cameras capture 640x480 (the wrist frame is rotated to 480x640 after)
V4L2_BACKEND = 200  # cv2.CAP_V4L2 (LeRobot's Cv2Backends.V4L2)
FORMATS = ("YUYV", "MJPG")
CAMERA_FRAMES = REPO / "build" / "brief" / "l14" / "frames"


class SetupError(Exception):
    """A device / configuration problem found before anything was opened (exit code 2)."""


# ---------------------------------------------------------------- command line
def own_args(argv):
    ap = argparse.ArgumentParser(
        prog="onboard_client.py", allow_abbrev=False, formatter_class=argparse.RawDescriptionHelpFormatter,
        description=__doc__.split("\n\n")[0],
        epilog="Unknown options go to fpga/board/fast_client.py (e.g. --guard) and then to LeRobot (--key=value).",
    )  # fmt: skip
    g = ap.add_argument_group("server")
    g.add_argument("--server", default="127.0.0.1:8080", help="policy server gRPC HOST:PORT")
    g.add_argument("--obs-socket", default="127.0.0.1:8081", help="server --obs-socket HOST:PORT, or off (gRPC)")
    g.add_argument("--obs-socket-no-fallback", action="store_true")
    g.add_argument("--obs-handoff", choices=["socket", "scatter", "shm"], default="socket",
                   help="how the observation's pickle bytes reach the server (fpga/board/obs_handoff.py; the same bytes"
                   " every way): socket = pickle.dumps + --obs-socket as before (default); scatter = the frames go from"
                   " their numpy memory straight into the --obs-socket connection (client only, any server); shm = the"
                   " frames are written once into shared memory for a server started with --obs-shm PORT, else scatter")
    g.add_argument("--obs-shm-address", default="127.0.0.1:8082", help="--obs-handoff shm: the server's --obs-shm HOST:PORT")
    g.add_argument("--obs-shm-slots", type=int, default=4, help="--obs-handoff shm: slots in the shared segment")
    g.add_argument("--policy", default=POLICY, help="pretrained_name_or_path sent to the server")
    g = ap.add_argument_group("robot")
    g.add_argument("--port", default="auto", help="follower serial port: auto or a path")
    g.add_argument("--front", default="auto", help="front camera (camera1): auto, an OpenCV index or a path")
    g.add_argument("--wrist", default="auto", help="wrist camera (camera2): auto, an OpenCV index or a path")
    g.add_argument("--fourcc", default="auto", help="auto, YUYV, MJPG, none, or FRONT,WRIST")
    g.add_argument("--backend", default="auto", choices=["auto", "any", "v4l2"],
                   help="OpenCV backend: auto = V4L2 for a path, LeRobot's default (ANY) for an index")
    g.add_argument("--warmup-s", type=int, default=3)
    g.add_argument("--robot-id", default="my_follower")
    g.add_argument("--max-step", type=float, default=10.0, help="robot.max_relative_target")
    g.add_argument("--task", default=TASK)
    g.add_argument("--fps", type=int, default=30)
    g.add_argument("--dev-root", default="/dev", help=argparse.SUPPRESS)
    g.add_argument("--sys-root", default="/sys", help=argparse.SUPPRESS)
    g = ap.add_argument_group("client pipeline")
    g.add_argument("--obs-sender", choices=["paced", "async", "stock"], default="paced")
    g.add_argument("--no-fast-reply", action="store_true")
    g.add_argument("--obs-capture", choices=["tick", "offgrid"], default="tick")
    g.add_argument("--offgrid-guard-ms", type=float, default=2.0)
    g.add_argument("--offgrid-burst", type=int, choices=[1, 2], default=2)
    g.add_argument("--camera-decode", choices=["always", "gated", "ondemand"], default="always",
                   help="always: LeRobot's read loop (every frame decoded); gated / ondemand: fpga/board/gated_cam.py")
    g.add_argument("--camera-decode-budget-ms", type=float, default=12.0,
                   help="gated: the gate opens one frame period + this long before a predicted capture")
    g.add_argument("--camera-grab-lead-ms", type=float, default=4.0,
                   help="gated / ondemand: the camera thread enters grab() this long before a frame is due (0: it"
                        " waits inside grab(), as LeRobot's loop)")
    g.add_argument("--camera-queue-low", type=int, default=2,
                   help="gated: every frame is decoded while this many actions or fewer are queued (an empty queue"
                        " captures on every tick). Default 2 (l19 review); 1 or 0 keep the gate shut in a run whose"
                        " queue dips to 1-2 every period (a capture at an empty queue then decodes on demand); -1: never")
    g.add_argument("--camera-gate-post-ms", type=float, default=20.0,
                   help="gated: the gate stays open this long after a predicted capture (covers the bus read that"
                        " precedes the camera read; default 20). About the bus read time + 3 ms (3 with the mock's"
                        " 0 ms bus read) keeps frames that arrive after the capture from being decoded while the"
                        " server pre-processes that observation (build/brief/l19/v2_stall_analysis.md)")
    g.add_argument("--switch-interval-ms", type=float, default=0.0)
    g = ap.add_argument_group("CPU placement (Linux)")
    g.add_argument("--cpus", default="", help="process CPU affinity, e.g. 0 or 0-3 (default: unchanged)")
    g.add_argument("--camera-cpus", default="", help="camera threads' affinity (default: --cpus)")
    g.add_argument("--nice", type=int, default=None, help="process nice value (negative needs root)")
    g.add_argument("--camera-nice", type=int, default=None, help="camera threads' nice value")
    g = ap.add_argument_group("without hardware")
    g.add_argument("--mock", action="store_true", help="MockFollower: no serial port, no camera is opened")
    g.add_argument("--camera-load", default="none", help="--mock: none, yuyv, mjpg or FRONT,WRIST")
    g.add_argument("--camera-frames", default=str(CAMERA_FRAMES), help="--camera-load: front.jpg + wrist.jpg")
    g.add_argument("--camera-quality", type=int, default=85, help="--camera-load mjpg: JPEG quality")
    g.add_argument("--camera-ring", type=int, default=4, help="--camera-load: distinct frames per camera")
    g.add_argument("--camera-noise", type=float, default=4.0, help="--camera-load: sensor-like noise sigma")
    g.add_argument("--camera-grab-bytes", type=int, default=80000,
                   help="--camera-load mjpg with --camera-decode gated|ondemand: bytes the driver-side copy moves per"
                        " frame at least (the synthetic q85 JPEGs are ~42 KB; a real camera's size is unknown)")
    g.add_argument("--mock-read-ms", type=float, default=0.0)
    g.add_argument("--mock-write-ms", type=float, default=0.0)
    g.add_argument("--shadow", action="store_true", help="real arm, Goal_Position never written (no motion)")
    g.add_argument("--joint-box-margin", type=float, default=5.0,
                   help="real arm: clip every goal to the training action range + this many degrees (-1 = off)")
    g.add_argument("--no-arm-guard", dest="arm_guard", action="store_false",
                   help="real arm: no per-tick guard (stop on blocked joint / far out of range / bus error)")
    g.add_argument("--guard-lag-deg", type=float, default=8.0)
    g.add_argument("--guard-lag-s", type=float, default=0.5)
    g.add_argument("--guard-excess-deg", type=float, default=15.0)
    g.add_argument("--no-home-on-stop", dest="home_on_stop", action="store_false",
                   help="real arm: at the end turn the torque off where the arm is (default: glide home first)")
    g.add_argument("--home-speed", type=float, default=20.0, help="glide home speed, deg/s")
    g.add_argument("--no-stop-when-done", dest="stop_when_done", action="store_false",
                   help="real arm: keep running after grab, carry and release (default: stop and glide home)")
    g.add_argument("--max-missed-grabs", type=int, default=2,
                   help="real arm: stop and glide home after this many grabs that closed on air or dropped (0 = never)")
    g.add_argument("--dump-obs", default="", metavar="DIR",
                   help="debug: save the camera frames and joint state of every observation sent to the policy server "
                        "(JPEG + obs.csv, written by a background thread; the policy sees exactly the same arrays)")
    g.add_argument("--dump-obs-max", type=int, default=150, help="--dump-obs: stop after this many observations")
    g.add_argument("--wait-go", default="", metavar="FILE",
                   help="real arm, warm start: connect, open the cameras and hand the policy over, then turn the arm's "
                        "torque OFF and wait until FILE exists (stand-alone mode: the button creates it); then fold to "
                        "the training start pose and run. SIGTERM while waiting = exit without moving")
    g.add_argument("--rest-speed", type=float, default=25.0, help="--wait-go: fold-to-start speed, deg/s")
    g = ap.add_argument_group("run")
    g.add_argument("--run-secs", type=float, default=0.0, help="stop this long after the warm-up (0: Ctrl-C)")
    g.add_argument("--continuity-log-s", type=float, default=10.0)
    g.add_argument("--continuity-warm-s", type=float, default=15.0)
    g.add_argument("--continuity-json", default="", help="default logs/onboard_continuity_<time>[_mock].jsonl")
    g.add_argument("--stats-s", type=float, default=None, help="ONBOARD line period (default --continuity-log-s; 0 off)")
    g.add_argument("--stats-json", default="", help="final ONBOARD_STATS also here (default next to the JSONL)")
    g.add_argument("--yes", action="store_true", help="no real-arm prompt")
    g.add_argument("--dry-run", action="store_true", help="resolve + parse + print, open nothing, exit")
    return ap.parse_known_args(argv)


def parse_cpus(spec: str) -> set[int] | None:
    """'0', '1-3', '0,2-3' -> {..}; '' -> None."""
    if not spec:
        return None
    out: set[int] = set()
    for part in spec.split(","):
        m = re.fullmatch(r"\s*(\d+)\s*(?:-\s*(\d+)\s*)?", part)
        if not m:
            raise SetupError(f"bad CPU list {spec!r} (e.g. 0 or 1-3 or 0,2-3)")
        lo, hi = int(m.group(1)), int(m.group(2) or m.group(1))
        if hi < lo:
            raise SetupError(f"bad CPU range {part!r} in {spec!r}")
        out |= set(range(lo, hi + 1))
    n = os.cpu_count() or 1
    if max(out) >= n:
        raise SetupError(f"CPU list {spec!r} names a CPU >= {n} (this machine has CPUs 0-{n - 1})")
    return out


def fmt_cpus(cpus) -> str:
    return ",".join(str(c) for c in sorted(cpus)) if cpus else "unchanged"


def parse_camera_load(spec: str) -> tuple[str, str] | None:
    s = spec.strip().lower()
    if s in ("", "none", "off"):
        return None
    parts = s.split(",")
    if len(parts) == 1:
        parts = parts * 2
    if len(parts) != 2 or any(p not in ("yuyv", "mjpg") for p in parts):
        raise SetupError(f"--camera-load {spec!r}: none, yuyv, mjpg or FRONT,WRIST (each yuyv or mjpg)")
    return parts[0], parts[1]


def parse_fourcc(spec: str) -> tuple[str, str]:
    """-> per camera 'auto', 'none', 'YUYV' or 'MJPG'."""
    parts = [p.strip() for p in spec.split(",")]
    if len(parts) == 1:
        parts = parts * 2
    out = []
    for p in parts:
        u = p.upper()
        if u in FORMATS:
            out.append(u)
        elif p.lower() in ("auto", "none"):
            out.append(p.lower())
        else:
            raise SetupError(f"--fourcc {spec!r}: auto, YUYV, MJPG, none, or FRONT,WRIST")
    if len(out) != 2:
        raise SetupError(f"--fourcc {spec!r}: one value or two (front,wrist)")
    return out[0], out[1]


# ---------------------------------------------------------------- scheduling
def apply_thread_sched(cpus, nice) -> list[str]:
    """Affinity / nice of the CALLING thread (Linux: both are per thread; threads it starts later inherit them)."""
    msgs = []
    if cpus:
        try:
            os.sched_setaffinity(0, cpus)
            msgs.append(f"cpus {fmt_cpus(cpus)}")
        except (AttributeError, OSError) as e:
            msgs.append(f"cpus {fmt_cpus(cpus)} NOT set ({e!r})")
    if nice is not None:
        try:
            os.setpriority(os.PRIO_PROCESS, threading.get_native_id(), nice)
            msgs.append(f"nice {nice}")
        except (AttributeError, OSError) as e:
            msgs.append(f"nice {nice} NOT set ({e!r}; a negative nice needs root / CAP_SYS_NICE)")
    return msgs


def check_sched_supported(a) -> None:
    wants = a.cpus or a.camera_cpus or a.nice is not None or a.camera_nice is not None
    if wants and not hasattr(os, "sched_setaffinity"):
        raise SetupError("--cpus / --camera-cpus / --nice / --camera-nice need Linux (os.sched_setaffinity)")


# ---------------------------------------------------------------- devices (read-only)
def _devices_module():
    from fpga.board import onboard_devices as D

    return D


def _holders(path: str) -> list[str]:
    """PIDs (of processes this user may inspect) that have `path` open. Linux /proc only; never opens it."""
    rp = os.path.realpath(path)
    out = []
    try:
        pids = [p for p in os.listdir("/proc") if p.isdigit()]
    except OSError:
        return out
    me = str(os.getpid())
    for pid in pids:
        if pid == me:
            continue
        try:
            for fd in os.listdir(f"/proc/{pid}/fd"):
                try:
                    if os.readlink(f"/proc/{pid}/fd/{fd}") == rp:
                        cmd = Path(f"/proc/{pid}/cmdline").read_bytes().replace(b"\0", b" ").decode(errors="replace")
                        out.append(f"PID {pid} ({cmd.strip()[:100]})")
                        break
                except OSError:
                    continue
        except OSError:
            continue
    return out


def _cam_lookup(cams: list[dict], spec, dev_root: Path) -> tuple[dict | None, str]:
    """(the camera entry, its /dev path) for an int index or a path."""
    if isinstance(spec, int):
        path = str(dev_root / f"video{spec}")
        for c in cams:
            if c.get("index") == spec:
                return c, c["dev"]
        return None, path
    rp = os.path.realpath(spec)
    for c in cams:
        if os.path.realpath(c["dev"]) == rp:
            return c, spec
    return None, spec


def _formats_text(c: dict | None) -> str:
    if not c or not c.get("formats"):
        return "unknown"
    out = []
    for f in c["formats"]:
        sizes = [f"{s['w']}x{s['h']}@{'/'.join(f'{x:g}' for x in sorted(set(s['fps']), reverse=True)) or '?'}"
                 for s in f["sizes"]]  # fmt: skip
        out.append(f"{f['fourcc']} {', '.join(sizes[:6])}{' ...' if len(sizes) > 6 else ''}")
    return "; ".join(out)


def resolve_devices(a, serials: list[dict] | None = None, cams: list[dict] | None = None) -> dict:
    """The follower's port and the two cameras for LeRobot, from --port / --front / --wrist / --fourcc (auto =
    onboard_devices' identification). Raises SetupError with every problem found. Nothing is opened (sysfs,
    /dev links and V4L2 enumerate ioctls only)."""
    D = _devices_module()
    dev_root, sys_root = Path(a.dev_root), Path(a.sys_root)
    if serials is None:
        serials = D.serial_devices(dev_root, sys_root)
    if cams is None:
        cams = D.cameras(dev_root, sys_root)
    errors, notes = [], []
    present_serial = "; ".join(f"{s['dev']} ({s.get('vidpid')} serial {s.get('serial')}, role {s.get('role')})"
                               for s in serials) or "none"  # fmt: skip
    present_cams = "; ".join(f"{c['dev']} ({c.get('vidpid')} {c.get('name')}, role {c.get('role')})"
                             for c in cams if c.get("capture")) or "none"  # fmt: skip

    # follower serial port
    if a.port == "auto":
        fol = [s for s in serials if s.get("role") == "follower"]
        unk = [s for s in serials if s.get("role") == "unknown"]
        if fol:
            port = fol[0].get("by_id") or fol[0]["dev"]
        elif len(unk) == 1:
            port = unk[0].get("by_id") or unk[0]["dev"]
            notes.append(f"the serial device {unk[0]['dev']} ({unk[0].get('vidpid')} serial {unk[0].get('serial')}) is"
                         " not the known follower adapter (1a86:55d3 serial 5B79081154): check it IS the follower")  # fmt: skip
        else:
            port = None
            why = "several unknown serial devices (unplug all but the follower's)" if unk else "not found"
            errors.append(f"follower serial adapter {why}: plug the follower's USB serial adapter (CH343 1a86:55d3,"
                          f" serial 5B79081154) into the KR260, or pass --port PATH. Present serial devices:"
                          f" {present_serial}")  # fmt: skip
        if any(s.get("role") == "leader" for s in serials):
            notes.append("the LEADER's adapter (serial 5B90103067) is plugged in: it is not used by this run")
    else:
        port = a.port
    if port:
        if not os.path.exists(port):
            errors.append(f"serial port {port} does not exist. Present serial devices: {present_serial}")
        elif not os.access(port, os.R_OK | os.W_OK):
            errors.append(f"no read/write permission on {port} ({os.path.realpath(port)}): is this user in the"
                          " dialout group?")  # fmt: skip
        else:
            held = _holders(port)
            if held:
                errors.append(f"serial port {port} is already open in {', '.join(held)}: stop that process first")

    # cameras
    picked: dict[str, tuple] = {}
    taken: set = set()
    for key, spec in (("camera1", a.front), ("camera2", a.wrist)):
        role = CAMS[key]["role"]
        if spec == "auto":
            c = D.pick(cams, role, taken)
            if c is None:
                errors.append(f"{role} camera ({key}) not found: plug it into the KR260 or pass --{role} INDEX|PATH."
                              f" Present cameras: {present_cams}")  # fmt: skip
                continue
            if c.get("role") != role:
                notes.append(f"{c['dev']} ({c.get('vidpid')} {c.get('name')}) taken as the {role} camera by order:"
                             " check the snapshots")  # fmt: skip
            ref, path = c["index"], c["dev"]
        else:
            ref = int(spec) if str(spec).isdigit() else spec
            c, path = _cam_lookup(cams, ref, dev_root)
            if c is None and not os.path.exists(path):
                errors.append(f"{role} camera {spec}: {path} does not exist. Present cameras: {present_cams}")
                continue
            if c is not None and not c.get("capture"):
                errors.append(f"{role} camera {spec}: {path} is not a video capture node (a UVC camera's second node"
                              f" is metadata). Present cameras: {present_cams}")  # fmt: skip
                continue
        if path in taken or os.path.realpath(path) in {os.path.realpath(t) for t in taken}:
            errors.append(f"front and wrist are the same camera ({path}): pass --front / --wrist")
            continue
        taken.add(c["dev"] if c else path)
        if os.path.exists(path) and not os.access(path, os.R_OK | os.W_OK):
            errors.append(f"no read/write permission on {path}: is this user in the video group?")
        picked[key] = (ref, path, c)

    # formats
    fcc_spec = parse_fourcc(a.fourcc)
    bw = D.bandwidth(*(picked.get(k, (None, None, None))[2] for k in ("camera1", "camera2")))
    fourcc = {}
    for key, (_ref, path, c) in picked.items():
        want = fcc_spec[0] if key == "camera1" else fcc_spec[1]
        if want == "none":
            fourcc[key] = None
        elif want == "auto":
            fourcc[key] = D.choose_fourcc(c, bw.get("fourcc") or "YUYV", None) if c else None
            if c and fourcc[key] and c.get("formats") and not D.has_mode(c, fourcc[key]):
                errors.append(f"{CAMS[key]['role']} camera {path} lists neither YUYV nor MJPG at {CAP_W}x{CAP_H}@{a.fps}:"
                              f" {_formats_text(c)}")  # fmt: skip
        else:
            fourcc[key] = want
            if c and c.get("formats") and not D.has_mode(c, want, CAP_W, CAP_H, a.fps):
                errors.append(f"{CAMS[key]['role']} camera {path} does not list {want} {CAP_W}x{CAP_H}@{a.fps}; it lists:"
                              f" {_formats_text(c)}")  # fmt: skip
    same_bus = bw.get("same_bus")
    if same_bus and all(fourcc.get(k) == "YUYV" for k in ("camera1", "camera2")):
        notes.append("both cameras YUYV on ONE USB2 bus: may not fit (the second fails at VIDIOC_STREAMON with 'No"
                     " space left on device'); --fourcc MJPG, or move one camera to the other controller's ports")  # fmt: skip
    for _ref, path, _c in picked.values():
        held = _holders(path)
        if held:
            notes.append(f"{path} is open in {', '.join(held)} (a camera streams to one process at a time)")
    if errors:
        raise SetupError("\n".join(errors) + "\n(fpga/board/onboard_devices.py lists everything the board sees)")
    return {"port": port, "port_dev": os.path.realpath(port), "cameras": {
        k: {"ref": ref, "dev": path, "fourcc": fourcc.get(k), "vidpid": (c or {}).get("vidpid"),
            "name": (c or {}).get("name"), "busnum": (c or {}).get("busnum"),
            "backend": _backend(a.backend, ref)} for k, (ref, path, c) in picked.items()},
        "same_bus": same_bus, "bandwidth": bw.get("verdict"), "notes": notes}  # fmt: skip


def _backend(choice: str, ref) -> int | None:
    if choice == "v4l2" or (choice == "auto" and not isinstance(ref, int)):
        return V4L2_BACKEND
    return None


def cameras_arg(dev: dict, fps: int, warmup_s: int) -> str:
    """LeRobot's --robot.cameras value: laptop_client.ps1's fields, plus fourcc / backend when set."""
    spec = []
    for key in ("camera1", "camera2"):
        d = dev["cameras"][key]
        o = CAMS[key]
        ref = d["ref"] if isinstance(d["ref"], int) else "'" + str(d["ref"]).replace("'", "''") + "'"
        fields = ["type: opencv", f"index_or_path: {ref}", f"width: {o['width']}", f"height: {o['height']}",
                  f"fps: {fps}", f"rotation: {o['rotation']}", f"warmup_s: {warmup_s}"]  # fmt: skip
        if d.get("fourcc"):
            fields.append(f"fourcc: {d['fourcc']}")
        if d.get("backend") is not None:
            fields.append(f"backend: {d['backend']}")
        spec.append(f"{key}: {{{', '.join(fields)}}}")
    return "{ " + ", ".join(spec) + "}"


def lerobot_args(a, dev: dict | None) -> list[str]:
    """LeRobot RobotClientConfig arguments: laptop_client.ps1's, with the board's devices (or the mock's)."""
    if dev is None:  # --mock: make_robot_from_config is replaced; the robot config is parsed and ignored
        robot = ["--robot.type=so101_follower", "--robot.port=mock-no-serial-port", f"--robot.id={a.robot_id}"]
    else:
        robot = ["--robot.type=so101_follower", f"--robot.port={dev['port']}", f"--robot.id={a.robot_id}",
                 f"--robot.cameras={cameras_arg(dev, a.fps, a.warmup_s)}"]  # fmt: skip
    return robot + [
        f"--robot.max_relative_target={a.max_step:g}", f"--task={a.task}", f"--server_address={a.server}",
        "--policy_type=smolvla", f"--pretrained_name_or_path={a.policy}", "--policy_device=cpu",
        "--actions_per_chunk=50", "--chunk_size_threshold=0.5", "--aggregate_fn_name=weighted_average",
        f"--fps={a.fps}",
    ]  # fmt: skip


def merge_lerobot(base: list[str], extra: list[str]) -> list[str]:
    """base with each --key=value of extra replacing the same key (extra keys appended)."""
    out = {x.split("=", 1)[0]: x for x in base}
    for x in extra:
        if not x.startswith("--") or "=" not in x:
            raise SetupError(f"unknown option {x!r}: LeRobot overrides must be --key=value (see --help)")
        out[x.split("=", 1)[0]] = x
    return list(out.values())


def parse_config(args: list[str]):
    import draccus
    import lerobot.robots.so_follower  # noqa: F401  (registers so101_follower)
    from lerobot.async_inference.configs import RobotClientConfig
    from lerobot.cameras.opencv import OpenCVCameraConfig  # noqa: F401  (registers the opencv camera type)

    return draccus.parse(config_class=RobotClientConfig, args=args)


LAPTOP_CALIBRATION_SHA256 = "42092515ba1e82cface4fcafc8fe55e1662518738c6f9b3ea0135f388ec5537c"  # setup.md §2


def check_calibration(cfg) -> str:
    """The follower calibration file LeRobot will load (Robot.__init__'s path: --robot.calibration_dir, else
    HF_LEROBOT_CALIBRATION / robots / so_follower / <id>.json). Missing -> SetupError: LeRobot's connect()
    would otherwise run a NEW calibration (torque off, prompts, a new file) instead of the laptop's."""
    import hashlib

    from lerobot.robots.so_follower.so_follower import SOFollower
    from lerobot.utils.constants import HF_LEROBOT_CALIBRATION, ROBOTS

    d = Path(cfg.robot.calibration_dir) if cfg.robot.calibration_dir else HF_LEROBOT_CALIBRATION / ROBOTS / SOFollower.name
    p = d / f"{cfg.robot.id}.json"
    if not p.is_file():
        raise SetupError(f"follower calibration {p} is missing: LeRobot's connect() would run a NEW calibration"
                         " (torque off, prompts). Copy the laptop's my_follower.json there (build/brief/l14/setup.md"
                         " §2), or set HF_HOME / --robot.calibration_dir=DIR to where it is")  # fmt: skip
    try:
        sha = hashlib.sha256(p.read_bytes()).hexdigest()
    except OSError as e:
        raise SetupError(f"follower calibration {p} is not readable ({e})") from e
    same = "= the laptop's" if sha == LAPTOP_CALIBRATION_SHA256 else "DIFFERS from the laptop's 42092515ba1e"
    return f"{p} (sha256 {sha[:12]} {same})"


# ---------------------------------------------------------------- stats (this process, the board)
def _clk_tck() -> int:
    try:
        return os.sysconf("SC_CLK_TCK")
    except (AttributeError, ValueError, OSError):
        return 100


def _thread_times() -> dict[int, tuple[str, float]]:
    """tid -> (comm, user + system seconds) of this process's threads (Linux /proc; {} elsewhere)."""
    out = {}
    hz = _clk_tck()
    try:
        tids = os.listdir("/proc/self/task")
    except OSError:
        return out
    for t in tids:
        try:
            s = Path(f"/proc/self/task/{t}/stat").read_text()
        except OSError:
            continue
        comm = s[s.find("(") + 1:s.rfind(")")]
        f = s[s.rfind(")") + 2:].split()
        out[int(t)] = (comm, (int(f[11]) + int(f[12])) / hz)  # utime, stime (fields 14, 15)
    return out


def _core_times() -> dict[str, tuple[float, float]]:
    """cpuN -> (total, idle incl. iowait) jiffies (Linux /proc/stat)."""
    out = {}
    try:
        for ln in Path("/proc/stat").read_text().splitlines():
            if re.match(r"cpu\d+ ", ln):
                v = [float(x) for x in ln.split()[1:]]
                out[ln.split()[0]] = (sum(v), v[3] + (v[4] if len(v) > 4 else 0))
    except OSError:
        pass
    return out


def _temps() -> dict[str, float]:
    out = {}
    for d in sorted(Path("/sys/class/hwmon").glob("hwmon*")) if Path("/sys/class/hwmon").is_dir() else []:
        name = (d / "name").read_text().strip() if (d / "name").is_file() else d.name
        for t in sorted(d.glob("temp*_input")):
            try:
                lab = t.with_name(t.name.replace("_input", "_label"))
                key = f"{name}:{lab.read_text().strip() if lab.is_file() else t.name.split('_')[0]}"
                out[key] = round(int(t.read_text()) / 1000.0, 1)
            except (OSError, ValueError):
                continue
    return out


def _power() -> dict[str, float]:
    """hwmon power sensors in W (the KR260's INA260 on the board's input: ina260_u14 power1)."""
    out = {}
    for d in sorted(Path("/sys/class/hwmon").glob("hwmon*")) if Path("/sys/class/hwmon").is_dir() else []:
        name = (d / "name").read_text().strip() if (d / "name").is_file() else d.name
        for p in sorted(d.glob("power*_input")):
            try:
                out[f"{name}:{p.name.split('_')[0]}"] = round(int(p.read_text()) / 1e6, 2)
            except (OSError, ValueError):
                continue
    return out


def _mem() -> dict[str, float]:
    """MB: this process's resident memory now / peak (VmRSS / VmHWM) and the board's MemAvailable / swap in
    use (Linux /proc; {} elsewhere). The 4 GB board also holds the policy server."""
    out = {}
    try:
        for ln in Path("/proc/self/status").read_text().splitlines():
            if ln.startswith(("VmRSS:", "VmHWM:")):
                out[{"VmRSS": "client_rss_mb", "VmHWM": "client_peak_mb"}[ln.split(":")[0]]] = round(int(ln.split()[1]) / 1024, 1)
        info = {ln.split(":")[0]: int(ln.split()[1]) for ln in Path("/proc/meminfo").read_text().splitlines()
                if ln.startswith(("MemAvailable:", "SwapTotal:", "SwapFree:"))}  # fmt: skip
        if "MemAvailable" in info:
            out["board_available_mb"] = round(info["MemAvailable"] / 1024, 1)
        if "SwapTotal" in info and "SwapFree" in info:
            out["board_swap_used_mb"] = round((info["SwapTotal"] - info["SwapFree"]) / 1024, 1)
    except (OSError, ValueError, IndexError, KeyError):
        pass
    return out


def _label(name: str) -> str:
    m = re.fullmatch(r"Thread-\d+ \((.+)\)", name)
    n = m.group(1) if m else name
    return {"MainThread": "control", "receive_actions": "receiver"}.get(n, n)


class OnboardStats:
    """Per-window CPU (process, its threads, the board's cores), camera frame counts / gaps, temperatures. Each
    sample costs a /proc read per thread (~20 threads); frames cost a perf_counter + a lock per frame."""

    def __init__(self):
        self.lock = threading.Lock()
        self.labels: dict[int, str] = {}  # tid -> label (camera threads, ...)
        self.cams: dict[str, dict] = {}
        self.client = None
        self.t_start = None
        self.base = self.mark = None
        self.stop_evt = threading.Event()
        self.thread = None
        self.sched: dict[str, str] = {}
        self.tids: dict[int, tuple[str, float]] = {}  # tid -> (label, CPU s at its last sample), ended ones kept
        self.decode_snapshot = None  # --camera-decode gated|ondemand: gated_cam.snapshot (decodes per camera)

    def register_thread(self, label: str, sched_msg: str = "") -> None:
        with self.lock:
            self.labels[threading.get_native_id()] = label
            if sched_msg:
                self.sched[label] = sched_msg

    def frame(self, key: str, now: float | None = None) -> None:
        now = time.perf_counter() if now is None else now
        with self.lock:
            c = self.cams.setdefault(key, {"n": 0, "t_last": None, "gap_max": 0.0, "gaps_over_50ms": 0})
            if c["t_last"] is not None:
                g = now - c["t_last"]
                if g > c["gap_max"]:
                    c["gap_max"] = g
                if g > 0.050:
                    c["gaps_over_50ms"] += 1
            c["t_last"] = now
            c["n"] += 1

    def sample(self) -> dict:
        with self.lock:
            cams = {k: dict(v) for k, v in self.cams.items()}
            for v in self.cams.values():  # the gap maximum is per window
                v["gap_max"] = 0.0
        th = {}
        for lab, s in self.refresh_threads():
            th[lab] = th.get(lab, 0.0) + s
        p = os.times()
        dec = {}
        if self.decode_snapshot is not None:
            try:
                dec = self.decode_snapshot()
            except Exception:  # noqa: BLE001 - statistics only
                dec = {}
        return {"t": time.perf_counter(), "proc": p.user + p.system, "threads": th, "cores": _core_times(), "cams": cams,
                "dec": dec}

    def refresh_threads(self) -> list[tuple[str, float]]:
        """(label, CPU s) of every thread seen so far. A thread that ended keeps the CPU of its last refresh (the
        observation sender ends as soon as the shutdown event is set, before the final sample: without this its
        CPU vanished from the final window). The stats loop refreshes every 2 s."""
        names = {t.native_id: _label(t.name) for t in threading.enumerate() if t.native_id is not None}
        live = _thread_times()
        with self.lock:
            for tid, (comm, s) in live.items():
                self.tids[tid] = (self.labels.get(tid) or names.get(tid) or self.tids.get(tid, ("",))[0] or f"[{comm}]", s)
            return list(self.tids.values())

    @staticmethod
    def window(a: dict, b: dict) -> dict:
        dt = max(1e-6, b["t"] - a["t"])
        th = {k: round(100 * (v - a["threads"].get(k, 0.0)) / dt, 1) for k, v in b["threads"].items()}
        cores = {}
        for k, (tot, idle) in b["cores"].items():
            t0, i0 = a["cores"].get(k, (tot, idle))
            cores[k] = round(100 * (1 - (idle - i0) / (tot - t0)), 1) if tot > t0 else None
        cams = {}
        for k, c in b["cams"].items():
            n0 = a["cams"].get(k, {}).get("n", 0)
            cams[k] = {"frames": c["n"] - n0, "fps": round((c["n"] - n0) / dt, 2), "max_gap_ms": round(1e3 * c["gap_max"], 1),
                       "gaps_over_50ms": c["gaps_over_50ms"] - a["cams"].get(k, {}).get("gaps_over_50ms", 0)}
        for k, d in (b.get("dec") or {}).items():  # --camera-decode gated|ondemand: frames decoded (fps = dequeued)
            d0 = (a.get("dec") or {}).get(k, {})
            cams.setdefault(k, {}).update(
                decodes=d["decodes"] - d0.get("decodes", 0),
                decodes_per_s=round((d["decodes"] - d0.get("decodes", 0)) / dt, 2),
                decodes_on_demand=d["demand"] - d0.get("demand", 0))  # fmt: skip
        return {"secs": round(dt, 1), "process_cpu_pct_of_one_core": round(100 * (b["proc"] - a["proc"]) / dt, 1),
                "threads_cpu_pct": dict(sorted(((k, v) for k, v in th.items() if v >= 0.05), key=lambda kv: -kv[1])),
                "cores_busy_pct": cores, "cameras": cams}  # fmt: skip

    @staticmethod
    def line(w: dict, temps: dict, power: dict | None = None, mem: dict | None = None) -> str:
        th = ", ".join(f"{k} {v:g}" for k, v in list(w["threads_cpu_pct"].items())[:8])
        cores = " ".join(f"{k[3:]}:{v:.0f}" for k, v in w["cores_busy_pct"].items() if v is not None)
        cams = " | ".join(f"{k} {c['fps']:.1f}fps gap {c['max_gap_ms']:.0f}ms"
                          + (f" decoded {c['decodes_per_s']:.1f}/s ({c['decodes_on_demand']} on demand)"
                             if "decodes_per_s" in c else "")
                          for k, c in sorted(w["cameras"].items()) if "fps" in c)  # fmt: skip
        t = "/".join(f"{v:.0f}" for v in temps.values())
        pw = "/".join(f"{v:.1f}" for v in (power or {}).values())
        m = mem or {}
        mm = (f" | client RSS {m['client_rss_mb']:.0f} MB (peak {m.get('client_peak_mb', 0):.0f}), board available"
              f" {m.get('board_available_mb', 0):.0f} MB, swap used {m.get('board_swap_used_mb', 0):.0f} MB"
              if "client_rss_mb" in m else "")  # fmt: skip
        return (f"ONBOARD {w['secs']:.0f}s: client CPU {w['process_cpu_pct_of_one_core']:.0f}% of a core ({th})"
                + (f" | cores busy % {cores}" if cores else "") + (f" | {cams}" if cams else "")
                + (f" | temps C {t}" if t else "") + (f" | board power W {pw}" if pw else "") + mm)  # fmt: skip

    def start(self, client, every_s: float, warm_s: float) -> None:
        self.client = client
        self.base = self.sample()
        self.t_start = self.base["t"]
        self.thread = threading.Thread(target=self._loop, args=(every_s, warm_s), name="onboard-stats", daemon=True)
        self.thread.start()

    def _loop(self, every_s: float, warm_s: float) -> None:
        prev = self.base
        t_next = time.perf_counter() + (every_s or 1e9)
        t_refresh = 0.0
        while not self.stop_evt.wait(0.5):
            try:
                now = time.perf_counter()
                if now >= t_refresh:  # keeps the last CPU of threads that end (refresh_threads)
                    self.refresh_threads()
                    t_refresh = now + 2.0
                m = getattr(self.client, "_fpga_continuity", None)
                if self.mark is None and m is not None and m.t_first is not None and now >= m.t_first + warm_s:
                    self.mark = self.sample()
                if every_s and now >= t_next:
                    cur = self.sample()
                    self.client.logger.info(self.line(self.window(prev, cur), _temps(), _power(), _mem()))
                    prev, t_next = cur, now + every_s
            except Exception as e:  # noqa: BLE001 - statistics never stop the client
                try:
                    self.client.logger.error(f"onboard stats: {e!r}")
                except Exception:  # noqa: BLE001
                    pass

    def final(self) -> dict:
        self.stop_evt.set()
        end = self.sample()
        ref = self.mark or self.base
        w = self.window(ref, end) if ref is not None else {}
        w["window"] = "since_warm_up" if self.mark is not None else "since_connect"
        w["temps_c"] = _temps()
        w["power_w"] = _power()
        w["memory_mb"] = _mem()
        try:
            w["loadavg"] = list(os.getloadavg())
        except (AttributeError, OSError):
            pass
        w["sched"] = dict(self.sched)
        return w


# ---------------------------------------------------------------- the mock follower + emulated cameras
def _load_path_module(name: str, path: Path):
    if not path.is_file():
        raise SetupError(f"{path} is missing (copy it to the board: build/brief/l14/onboard.md, 'Files')")
    sys.path.insert(0, str(path.parent))
    spec = importlib.util.spec_from_file_location(name, path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


class EmulatedCamera:
    """One emulated camera read thread (LeRobot's OpenCVCamera._read_loop with a synthetic driver): every 1/fps s
    the next of a ring of real-looking frames (YUYV bytes or a JPEG) is copied (driver-side copy), converted
    (cvtColor YUYV->BGR or imdecode), copied once (the backend's frame hand-off), BGR->RGB + rotated (LeRobot's
    _postprocess_image) and kept as the latest frame. read_latest() is LeRobot's (500 ms max age)."""

    def __init__(self, key: str, fmt: str, inputs: list, fps: float, stats: OnboardStats | None, cpus, nice,
                 phase: float = 0.0):  # fmt: skip
        import cv2

        self.key, self.fmt, self.inputs, self.fps, self.stats = key, fmt, inputs, fps, stats
        self.cpus, self.nice, self.phase = cpus, nice, phase
        self.rot = cv2.ROTATE_180 if CAMS[key]["rotation"] == 180 else cv2.ROTATE_90_CLOCKWISE
        self.lock = threading.Lock()
        self.latest = self.latest_t = None
        self.stop_evt = threading.Event()
        self.thread = None
        self.frames = self.late = 0
        self.error = None

    def connect(self, timeout_s: float = 5.0) -> None:
        self.thread = threading.Thread(target=self._loop, name=f"{self.key}_emulated", daemon=True)
        self.thread.start()
        t_end = time.perf_counter() + timeout_s
        while self.latest is None and time.perf_counter() < t_end and self.thread.is_alive():
            time.sleep(0.01)
        if self.latest is None:
            raise RuntimeError(f"emulated {self.key} gave no frame within {timeout_s:g} s ({self.error!r})")

    def _loop(self) -> None:
        import cv2
        import numpy as np

        msg = apply_thread_sched(self.cpus, self.nice)
        if self.stats is not None:
            self.stats.register_thread(self.key, ", ".join(msg))
        cv2.setNumThreads(1)  # as LeRobot's OpenCVCamera.connect
        vb2 = np.empty(max(u.size for u in self.inputs), np.uint8)
        period = 1.0 / self.fps
        t_next = time.perf_counter() + self.phase * period
        try:
            while not self.stop_evt.is_set():
                dt = t_next - time.perf_counter()
                if dt > 0 and self.stop_evt.wait(dt):
                    break
                u = self.inputs[self.frames % len(self.inputs)]
                np.copyto(vb2[:u.size], u)  # the driver's copy into the V4L2 buffer
                src = vb2[:u.size]
                if self.fmt == "yuyv":
                    bgr = cv2.cvtColor(src.reshape(CAP_H, CAP_W, 2), cv2.COLOR_YUV2BGR_YUYV)
                else:
                    bgr = cv2.imdecode(src, cv2.IMREAD_COLOR)
                bgr = bgr.copy()  # the backend's frame -> the array cap.read() returns (model)
                img = cv2.rotate(cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB), self.rot)
                now = time.perf_counter()
                with self.lock:
                    self.latest, self.latest_t = img, now
                self.frames += 1
                if self.stats is not None:
                    self.stats.frame(self.key, now)
                t_next += period
                if now - t_next > period:  # more than a frame behind: re-phase (a camera drops frames)
                    self.late += 1
                    t_next = now + period
        except Exception as e:  # noqa: BLE001 - read_latest reports the stale frame
            self.error = e

    def read_latest(self, max_age_ms: int = 500):
        with self.lock:
            img, t = self.latest, self.latest_t
        if img is None:
            raise RuntimeError(f"emulated {self.key} has not captured any frames yet")
        age = 1e3 * (time.perf_counter() - t)
        if age > max_age_ms:
            raise TimeoutError(f"emulated {self.key} latest frame is too old: {age:.1f} ms (max {max_age_ms} ms)")
        return img

    def disconnect(self) -> None:
        self.stop_evt.set()
        if self.thread is not None:
            self.thread.join(2.0)


def emulated_cameras(a, stats: OnboardStats | None) -> dict:
    load = parse_camera_load(a.camera_load)
    if load is None:
        return {}
    if not (Path(a.camera_frames) / "front.jpg").is_file() or not (Path(a.camera_frames) / "wrist.jpg").is_file():
        raise SetupError(f"--camera-load needs {a.camera_frames}/front.jpg and wrist.jpg (build/brief/l14/frames)")
    cam_load = _load_path_module("cam_load", REPO / "build" / "brief" / "l14" / "cam_load.py")
    cpus = parse_cpus(a.camera_cpus) or parse_cpus(a.cpus)
    nice = a.camera_nice
    mode = getattr(a, "camera_decode", "always")
    out = {}
    for i, (key, fmt) in enumerate(zip(("camera1", "camera2"), load, strict=True)):
        inputs = cam_load.make_inputs(a.camera_frames, a.camera_ring, fmt, CAMS[key]["role"], a.camera_quality,
                                      a.camera_noise, i)  # fmt: skip
        if mode == "always":
            out[key] = EmulatedCamera(key, fmt, inputs, a.fps, stats, cpus, nice, phase=0.37 * i)
            continue
        # --camera-decode gated|ondemand: the same per-frame work behind gated_cam's gate (driver copy always)
        import cv2

        from fpga.board import gated_cam as GC

        def thread_init(key=key):
            msg = apply_thread_sched(cpus, nice)
            if stats is not None:
                stats.register_thread(key, ", ".join(msg))

        out[key] = GC.GatedEmulatedCamera(
            key, fmt, inputs, a.fps, cv2.ROTATE_180 if CAMS[key]["rotation"] == 180 else cv2.ROTATE_90_CLOCKWISE,
            mode=mode, thread_init=thread_init, on_frame=None if stats is None else (lambda t, key=key: stats.frame(key, t)),
            phase=0.37 * i, width=CAP_W, height=CAP_H, grab_lead_s=getattr(a, "camera_grab_lead_ms", 4.0) / 1e3,
            decode_budget_s=getattr(a, "camera_decode_budget_ms", 12.0) / 1e3,
            min_copy_bytes=getattr(a, "camera_grab_bytes", 80000) if fmt == "mjpg" else 0)  # fmt: skip
    return out


def _mock_base():
    try:
        e2e = _load_path_module("e2e", REPO / "build" / "brief" / "jit" / "e2e.py")
        return e2e.MockFollower
    except SetupError:
        return None


def make_mock(a, stats: OnboardStats | None):
    """e2e.py's MockFollower (joints follow the commanded action), with --mock-read-ms / --mock-write-ms bus
    time and, with --camera-load, the emulated cameras' latest frames instead of its fixed random ones."""
    base = _mock_base()
    if base is None:
        raise SetupError(f"{REPO / 'build/brief/jit/e2e.py'} is missing (its MockFollower is the mock arm)")
    cams = emulated_cameras(a, stats)
    read_s, write_s = a.mock_read_ms / 1e3, a.mock_write_ms / 1e3

    class OnboardMock(base):
        def connect(self, calibrate: bool = True):
            for c in cams.values():
                c.connect()

        def disconnect(self):
            for c in cams.values():
                c.disconnect()

        def get_observation(self):
            if read_s > 0:
                time.sleep(read_s)
            obs = dict(self.q)
            if cams:
                obs |= {k: c.read_latest() for k, c in cams.items()}
            else:
                obs |= self.frames
            return obs

        def send_action(self, action):
            if write_s > 0:
                time.sleep(write_s)
            self.q.update(action)
            self.sent += 1
            return action

    robot = OnboardMock()
    robot.emulated = cams
    return robot


def forbid_hardware() -> list[str]:
    """--mock: refuse every serial-port and camera open in this process (belt and braces: the mock never asks)."""
    done = []

    def refuse(what):
        def f(*_a, **_k):
            raise RuntimeError(f"onboard_client --mock: {what} refused (no hardware is opened in a mock run)")

        return f

    try:
        import serial

        serial.Serial.open = refuse("opening a serial port")
        done.append("serial.Serial.open")
    except ImportError:
        done.append("pyserial not installed")
    try:
        import scservo_sdk

        scservo_sdk.PortHandler.openPort = refuse("scservo PortHandler.openPort")
        done.append("scservo openPort")
    except ImportError:
        pass
    try:
        from lerobot.cameras.opencv import camera_opencv as CO

        CO.OpenCVCamera.connect = refuse("OpenCVCamera.connect")
        done.append("OpenCVCamera.connect")
    except ImportError:
        pass
    return done


# ---------------------------------------------------------------- real robot patches
def patch_cameras(rc, stats: OnboardStats, dev: dict, cpus, nice) -> None:
    """LeRobot's OpenCVCamera read thread: its own affinity / nice (if asked) and per-frame counts for the
    ONBOARD line. The frame itself is untouched."""
    from lerobot.cameras.opencv import camera_opencv as CO

    OC = CO.OpenCVCamera
    if getattr(OC._read_loop, "_onboard", False):
        return
    keys = {str(d["ref"]): k for k, d in dev["cameras"].items()}
    real_loop, real_post = OC._read_loop, OC._postprocess_image

    def key_of(cam) -> str:
        return keys.get(str(cam.index_or_path), str(cam))

    def _read_loop(self):
        msg = apply_thread_sched(cpus, nice)
        stats.register_thread(key_of(self), ", ".join(msg))
        return real_loop(self)

    def _postprocess_image(self, image):
        out = real_post(self, image)
        try:
            if getattr(self, "_fpga_gated", None) is None:  # a gated camera counts its frames at the grab
                stats.frame(key_of(self))
        except Exception:  # noqa: BLE001
            pass
        return out

    _read_loop._onboard = True
    OC._read_loop, OC._postprocess_image = _read_loop, _postprocess_image


# Training-range joint box (2026-12-04): every goal is clipped to the range the policy's training actions covered
# (the checkpoint's action min/max, read from its postprocessor), plus a margin. LeRobot still applies its own
# 10 deg-per-tick limit and the servos their calibrated limits. Fallback when the file cannot be read: -12392's values.
JOINT_ORDER = ["shoulder_pan", "shoulder_lift", "elbow_flex", "wrist_flex", "wrist_roll", "gripper"]
JOINT_BOX_FALLBACK = {"min": [-108.4, -105.2, -10.2, -72.7, -27.6, 0.0], "max": [41.0, 43.3, 97.3, 97.3, 64.0, 91.8]}
JOINT_BOX_STATS: dict = {}


def joint_box(policy_dir: str, margin: float) -> tuple[dict, str]:
    src = "fallback (-12392 values)"
    lo, hi = JOINT_BOX_FALLBACK["min"], JOINT_BOX_FALLBACK["max"]
    try:
        from safetensors.numpy import load_file

        d = load_file(str(Path(policy_dir) / "policy_postprocessor_step_0_unnormalizer_processor.safetensors"))
        lo, hi = [float(x) for x in d["action.min"]], [float(x) for x in d["action.max"]]
        src = "checkpoint action min/max"
    except Exception:  # noqa: BLE001
        pass
    box = {j: (lo[i] - margin, hi[i] + margin) for i, j in enumerate(JOINT_ORDER)}
    g0, g1 = box["gripper"]
    box["gripper"] = (max(0.0, g0), min(100.0, g1))
    return box, src


def install_joint_box(policy_dir: str, margin: float, log=print) -> dict:
    from lerobot.robots.so_follower import so_follower as sof

    box, src = joint_box(policy_dir, margin)
    st = JOINT_BOX_STATS  # one shared dict: the counters below update what _finish reports
    st.clear()
    st.update({"box": box, "source": src, "margin_deg": margin, "actions": 0, "clipped_actions": 0, "max_excess_deg": {}})
    inner = sof.SOFollower.send_action

    def send_action(self, action):
        st["actions"] += 1
        out, hit = dict(action), False
        for j, (lo, hi) in box.items():
            k = f"{j}.pos"
            if k in out:
                v = float(out[k])
                c = min(max(v, lo), hi)
                if c != v:
                    hit = True
                    out[k] = c
                    st["max_excess_deg"][j] = round(max(st["max_excess_deg"].get(j, 0.0), abs(v - c)), 2)
        if hit:
            st["clipped_actions"] += 1
            worst = max(st["max_excess_deg"].values())
            if ARM_GUARD.get("trip") and worst > ARM_GUARD.get("excess_deg", 1e9):
                ARM_GUARD["trip"](f"the policy asked for a joint {worst:.1f} deg outside the training range")
            if st["clipped_actions"] <= 3 or st["clipped_actions"] % 100 == 0:
                log(f"onboard_client: joint box clipped action #{st['actions']} (total {st['clipped_actions']}): "
                    f"{ {j: round(float(action[f'{j}.pos']), 1) for j in st['max_excess_deg']} }")  # fmt: skip
        try:
            return inner(self, out)
        except Exception as e:  # noqa: BLE001
            if ARM_GUARD.get("trip"):
                ARM_GUARD["trip"](f"servo bus error: {e!r}"[:200])
            raise

    sof.SOFollower.send_action = send_action
    log("onboard_client: joint box (" + src + f", +{margin:g} deg): "
        + ", ".join(f"{j} {lo:.0f}..{hi:.0f}" for j, (lo, hi) in box.items()))  # fmt: skip
    return st


# Arm guard (2026-12-04): per-tick watch of the real arm, from the Present_Position read LeRobot's send_action already
# makes (its ensure_safe_goal_position(goal_present_pos, ...) call), so no extra bus traffic. It stops the run
# (SIGTERM = the client's own clean stop) when an arm joint stays more than --guard-lag-deg away from the goal sent on
# the previous tick for --guard-lag-s (blocked / collision; the gripper is excluded, it squeezes the bottle), when the
# policy asks for a joint more than --guard-excess-deg outside the training box, or on a servo bus error. It records
# every tick (goal requested, goal sent, present) to logs/arm_trace_*.csv. On disconnect it first glides the arm back
# to the pose it had at the first tick (the rest pose), in phases, and only then turns the torque off; if a joint
# cannot follow, it stops there and leaves the torque ON (the arm holds) with a loud message.
ARM_GUARD: dict = {}


def install_arm_guard(a, log=print) -> dict:
    import os
    import signal
    import time

    import lerobot.robots.utils as ru
    from lerobot.robots.so_follower import so_follower as sof

    g = ARM_GUARD
    g.clear()
    g.update({"ticks": 0, "tripped": None, "home": None, "last_sent": None, "lag_ticks": {}, "rows": [],
              "lag_deg": a.guard_lag_deg, "lag_s": a.guard_lag_s, "excess_deg": a.guard_excess_deg,
              "max_lag_deg": {}, "home_result": None,
              "task": {"phase": "wait_open", "grab_pan": None, "release_t": None, "events": [], "misses": 0,
                       "max_missed": getattr(a, "max_missed_grabs", 2)}})  # fmt: skip
    t0 = time.monotonic()
    need = max(1, int(round(a.guard_lag_s * a.fps)))
    orig = ru.ensure_safe_goal_position

    def trip(why: str) -> None:
        if g["tripped"] is None:
            g["tripped"] = why
            log(f"onboard_client: ARM GUARD STOP: {why}")
            os.kill(os.getpid(), signal.SIGTERM)

    def watched(goal_present_pos, max_relative_target):
        safe = orig(goal_present_pos, max_relative_target)
        g["ticks"] += 1
        present = {k: float(p) for k, (_, p) in goal_present_pos.items()}
        if g["home"] is None:
            g["home"] = dict(present)
        last = g["last_sent"]
        if last is not None and g["tripped"] is None and not a.shadow:  # shadow: goals are never written
            for j, p in present.items():
                if j == "gripper" or j not in last:
                    continue
                lag = abs(last[j] - p)
                g["max_lag_deg"][j] = round(max(g["max_lag_deg"].get(j, 0.0), lag), 2)
                n = g["lag_ticks"][j] = g["lag_ticks"].get(j, 0) + 1 if lag > a.guard_lag_deg else 0
                if n >= need:
                    trip(f"{j} stayed {lag:.1f} deg from its goal for {n} ticks (blocked or collision?)")
        if a.stop_when_done and not a.shadow and g["tripped"] is None:
            done_check(g["task"], present, time.monotonic() - t0, trip, goal=safe)
        g["last_sent"] = {k: float(v) for k, v in safe.items()}
        if len(g["rows"]) < 200000:
            g["rows"].append((round(time.monotonic() - t0, 4), {k: round(float(v), 2) for k, (v, _) in goal_present_pos.items()},
                              {k: round(float(v), 2) for k, v in safe.items()}, {k: round(v, 2) for k, v in present.items()}))  # fmt: skip
        return safe

    ru.ensure_safe_goal_position = watched  # the shadow send_action imports it from here
    sof.ensure_safe_goal_position = watched  # LeRobot's own send_action uses this module-level name
    g["trip"] = trip

    real_disconnect = sof.SOFollower.disconnect

    def disconnect(self):
        try:
            if a.home_on_stop and getattr(self, "bus", None) is not None and self.bus.is_connected and g["home"]:
                g["home_result"] = glide_home(self, g["home"], a.home_speed, log)
                if g["home_result"] != "home":
                    self.config.disable_torque_on_disconnect = False
                    log("onboard_client: ARM GUARD: the glide home did not finish; TORQUE STAYS ON so the arm holds."
                        " Support the arm, then pull its 12 V.")  # fmt: skip
        except Exception as e:  # noqa: BLE001
            g["home_result"] = f"error {e!r}"
            log(f"onboard_client: ARM GUARD: glide home failed ({e!r}); the normal disconnect follows")
        return real_disconnect(self)

    sof.SOFollower.disconnect = disconnect
    return g


HOLD_MIN_GRIP = 8.0    # a closed gripper with the bottle in its jaws stays above this (real arm: 13.7-18.3)
MISS_MAX_GRIP = 6.0    # closed on air: the gripper shuts to about 2-4
HOLD_BLOCKED = 3.0     # held = told to close at least this much further than it is, but not moving
HOLD_STILL_S = 0.3


def _count_miss(task: dict, trip) -> None:
    task["misses"] = task.get("misses", 0) + 1
    if task.get("max_missed") and task["misses"] >= task["max_missed"]:
        task["phase"] = "gave_up"
        trip(f"gave up after {task['misses']} missed grabs: stopping and gliding home")


def done_check(task: dict, present: dict, t: float, trip, goal: dict | None = None) -> None:
    """Task-done detector from the gripper and the pan joint (degrees; gripper 0..100):
    wait_open: gripper opens above 50 -> wait_grab: it closes below 40 (grab; remember the pan) -> closing: it is held
    when the gripper stops between HOLD_MIN_GRIP and 40 while its goal is further closed (the bottle blocks the jaws)
    for HOLD_STILL_S; it shuts below MISS_MAX_GRIP = missed (closed on air, back to wait_open); it opens above 45 =
    re-grab -> holding: it opens above 45 with the pan at least 30 deg from the grab pan (release at the plate) ->
    released: done 2 s later, or as soon as the gripper closes below 25. Opening near the grab pan resets to wait_grab.
    Only a confirmed hold can end the run, so a missed grab followed by the policy's carry motion does not."""
    gr, pan = present.get("gripper"), present.get("shoulder_pan")
    if gr is None or pan is None:
        return
    goal_gr = (goal or {}).get("gripper")
    ph = task["phase"]
    if ph == "wait_open" and gr > 50:
        task["phase"] = "wait_grab"
    elif ph == "wait_grab" and gr < 40:
        task.update(phase="closing", grab_pan=pan, still_since=None, last_gr=gr)
        task["events"].append((round(t, 2), "grab", round(pan, 1)))
    elif ph == "closing":
        still = abs(gr - task["last_gr"]) < 0.6
        task["last_gr"] = gr
        if gr < MISS_MAX_GRIP:
            task["phase"] = "wait_open"
            task["events"].append((round(t, 2), "missed", round(pan, 1)))
            _count_miss(task, trip)
        elif gr > 45:
            task["phase"] = "wait_grab"
            task["events"].append((round(t, 2), "regrab", round(pan, 1)))
        elif (still and HOLD_MIN_GRIP <= gr <= 40 and goal_gr is not None
              and float(goal_gr) <= gr - HOLD_BLOCKED):
            task["still_since"] = task["still_since"] if task["still_since"] is not None else t
            if t - task["still_since"] >= HOLD_STILL_S:
                task.update(phase="holding", grab_pan=pan)
                task["events"].append((round(t, 2), "held", round(gr, 1)))
        else:
            task["still_since"] = None
    elif ph == "holding" and gr < MISS_MAX_GRIP:
        task["phase"] = "wait_open"  # the jaws shut fully: the bottle slipped out
        task["events"].append((round(t, 2), "dropped", round(pan, 1)))
        _count_miss(task, trip)
    elif ph == "holding" and gr > 45:
        if abs(pan - task["grab_pan"]) >= 30:
            task.update(phase="released", release_t=t)
            task["events"].append((round(t, 2), "release", round(pan, 1)))
        else:
            task["phase"] = "wait_grab"  # opened again near the bottle: a fumble or re-grab
            task["events"].append((round(t, 2), "regrab", round(pan, 1)))
    elif ph == "released" and (gr < 25 or t - task["release_t"] >= 2.0):
        task["phase"] = "done"
        task["events"].append((round(t, 2), "done", round(pan, 1)))
        trip("task done (grab, carry, release): stopping and gliding home")


REST_POSE = {"shoulder_pan": -91.8, "shoulder_lift": -102.7, "elbow_flex": 95.2, "wrist_flex": 55.7,
             "wrist_roll": -3.9, "gripper": 2.5}  # training frame 0 (the dataset's start pose)  # fmt: skip


def wait_for_go(client, path: str, speed: float, log=print, stats=None, cams=(), max_gap_s: float = 2.0) -> str | None:
    """--wait-go: torque off, wait for `path` to exist, then torque on (goal = present, no jump) and fold to
    REST_POSE. Returns None to go on with the run, or why not (stopped while waiting, a camera stopped delivering
    frames for `max_gap_s` while waiting (a USB drop: the device is gone, only a new client opens it again), start
    pose not reached)."""
    bus = client.robot.bus
    go = Path(path)
    go.unlink(missing_ok=True)
    bus.disable_torque()
    log(f"onboard_client: WAITING FOR GO ({path}): cameras open, policy ready, arm torque OFF")
    t_wait = time.perf_counter()
    try:
        while not go.exists():
            time.sleep(0.05)
            if stats is not None:
                now = time.perf_counter()
                with stats.lock:
                    last = {k: (stats.cams.get(k) or {}).get("t_last") for k in cams}
                for k, t in last.items():
                    age = now - (t if t is not None else t_wait)
                    if age > max_gap_s:
                        return f"camera {k} stopped while waiting for go (no frame for {age:.1f} s; USB drop?)"
    except KeyboardInterrupt:
        return "stopped while waiting for go (the arm did not move)"
    t = time.monotonic()
    go.unlink(missing_ok=True)
    bus.sync_write("Goal_Position", bus.sync_read("Present_Position"))
    bus.enable_torque()
    res = glide_home(client.robot, REST_POSE, speed, log)
    log(f"onboard_client: GO: start pose {res} after {time.monotonic() - t:.1f} s")
    return None if res == "home" else f"start pose not reached: {res}"


def glide_home(robot, home: dict, speed: float, log=print) -> str:
    """Move the arm back to `home` (degrees; gripper 0..100) in phases: fold (lift, elbow, wrist flex), turn (pan),
    then wrist roll and gripper. At most `speed` deg/s. Stops (and returns 'blocked: ...') when a joint lags its
    command by more than 12 deg for 0.5 s."""
    import time

    hz = 30.0
    bus = robot.bus
    p = bus.sync_read("Present_Position")
    cmd = {k: float(v) for k, v in p.items()}
    log("onboard_client: gliding home from " + str({k: round(v, 1) for k, v in cmd.items()}))
    for phase in (["shoulder_lift", "elbow_flex", "wrist_flex"], ["shoulder_pan"], ["wrist_roll", "gripper"]):
        phase = [j for j in phase if j in home and j in cmd]
        slow = 0
        while any(abs(cmd[j] - home[j]) > 0.05 for j in phase):
            for j in phase:
                d = home[j] - cmd[j]
                cmd[j] += max(-speed / hz, min(speed / hz, d))
            bus.sync_write("Goal_Position", {j: cmd[j] for j in phase})
            time.sleep(1 / hz)
            p = bus.sync_read("Present_Position")
            lag = max(abs(p[j] - cmd[j]) for j in phase)
            slow = slow + 1 if lag > 12.0 else 0
            if slow >= int(0.5 * hz):
                bus.sync_write("Goal_Position", {j: float(p[j]) for j in phase})
                why = f"blocked in phase {phase} (lag {lag:.1f} deg)"
                log(f"onboard_client: glide home STOPPED: {why}")
                return why
        t_end = time.monotonic() + 1.5  # the arm itself must arrive, not only the commands
        while True:
            p = bus.sync_read("Present_Position")
            off = max(abs(float(p[j]) - home[j]) for j in phase)
            if off <= 5.0:
                break
            if time.monotonic() > t_end:
                bus.sync_write("Goal_Position", {j: float(p[j]) for j in phase})
                why = f"did not arrive in phase {phase} ({off:.1f} deg away)"
                log(f"onboard_client: glide home STOPPED: {why}")
                return why
            time.sleep(1 / hz)
        time.sleep(0.3)
    p = bus.sync_read("Present_Position")
    log("onboard_client: home reached " + str({k: round(float(v), 1) for k, v in p.items()}))
    return "home"


def patch_shadow() -> None:
    """--shadow (build/brief/l11/arm_client.py): send_action computes what LeRobot 0.6.2 would send, with its
    per-action sync_read for max_relative_target, but never writes Goal_Position (the arm holds its pose)."""
    import logging

    from lerobot.robots.so_follower import so_follower as sof
    from lerobot.robots.utils import ensure_safe_goal_position

    # the arm holds its pose, so most targets are > max_relative_target away: LeRobot's multi-line clamp WARNING
    # (that module's only log call) would be written on those ticks, in the control loop, with the robot lock held
    logging.getLogger("lerobot.robots.utils").setLevel(logging.ERROR)

    def send_action(self, action):
        goal_pos = {key.removesuffix(".pos"): val for key, val in action.items() if key.endswith(".pos")}
        if self.config.max_relative_target is not None:
            present_pos = self.bus.sync_read("Present_Position", num_retry=self.config.num_read_retries)
            goal_present_pos = {key: (g_pos, present_pos[key]) for key, g_pos in goal_pos.items()}
            goal_pos = ensure_safe_goal_position(goal_present_pos, self.config.max_relative_target)
        return {f"{motor}.pos": val for motor, val in goal_pos.items()}

    sof.SOFollower.send_action = send_action


def safe_disconnect(robot, log=print) -> None:
    """Disconnect whatever part of the robot is connected (LeRobot's disconnect refuses a partly connected
    robot, e.g. a camera that failed to open, and would leave the bus with torque on)."""
    if robot is None:
        return
    try:
        robot.disconnect()
        return
    except Exception as e:  # noqa: BLE001
        log(f"onboard_client: robot.disconnect() failed ({e!r}); disconnecting the parts that are connected")
    bus = getattr(robot, "bus", None)
    off = getattr(getattr(robot, "config", None), "disable_torque_on_disconnect", True)
    try:
        if bus is not None and bus.is_connected:
            bus.disconnect(off)
            log("onboard_client: motor bus disconnected (torque off unless disable_torque_on_disconnect=false)")
    except Exception as e:  # noqa: BLE001
        log(f"onboard_client: motor bus disconnect FAILED ({e!r}): cut the arm's 12 V if it holds torque")
        if off:  # LeRobot's disable_torque stops at the first motor that fails: write every motor on its own
            bad = []
            ph = getattr(bus, "port_handler", None)
            for m in list(getattr(bus, "motors", None) or ()):
                for reg in ("Torque_Enable", "Lock"):
                    try:
                        if ph is not None:
                            ph.is_using = False  # as LeRobot's disconnect does before its writes
                        bus.write(reg, m, 0, num_retry=2)
                    except Exception as e2:  # noqa: BLE001
                        bad.append(f"{m} {reg}: {e2!r}")
            try:
                bus.disconnect(False)  # torque was handled above: only close the port
            except Exception as e2:  # noqa: BLE001
                bad.append(f"closing the port: {e2!r}")
            log("onboard_client: torque-off written motor by motor; NOT confirmed for: " + ("; ".join(bad) or "none"))
    for cam in (getattr(robot, "cameras", None) or {}).values():
        try:
            if cam.is_connected or getattr(cam, "thread", None) is not None:
                cam.disconnect()
        except Exception:  # noqa: BLE001
            pass


class StopControl:
    """Ctrl-C / SIGTERM / SIGHUP during the control loop: the first one ends the loop at the end of the tick
    (the bus is idle), LeRobot's stop then disconnects; more are ignored until the 3rd, which raises."""

    def __init__(self):
        self.client = None
        self.count = 0
        self.installed = False

    def handler(self, signum, frame):
        self.count += 1
        name = signal.Signals(signum).name
        if self.count == 1:
            _say(f"onboard_client: {name}: stopping at the end of this control tick, then disconnecting (torque off)")
            if self.client is not None:
                self.client.shutdown_event.set()
        elif self.count < 3:
            _say(f"onboard_client: {name}: still stopping (one more Ctrl-C forces an immediate exit)")
        else:
            raise KeyboardInterrupt

    def install(self, client) -> None:
        self.client = client
        if threading.current_thread() is not threading.main_thread():
            return
        for s in ("SIGINT", "SIGTERM", "SIGHUP"):
            if hasattr(signal, s):
                signal.signal(getattr(signal, s), self.handler)
        self.installed = True


def early_signals() -> None:
    """Until StopControl is installed (robot connect, camera warm-up, the 2.5-4 min policy load): SIGTERM and
    SIGHUP (the ssh terminal lost) raise KeyboardInterrupt as Ctrl-C does, so they take the same disconnect
    path. Their default would kill the process with the bus left as it is (torque on)."""
    if threading.current_thread() is not threading.main_thread():
        return
    for s in ("SIGTERM", "SIGHUP"):
        if hasattr(signal, s):
            signal.signal(getattr(signal, s), signal.default_int_handler)


def _say(line: str) -> None:
    try:
        print(line, flush=True)
    except (OSError, ValueError, RuntimeError):  # the terminal went away (SIGHUP), a closed pipe, or a
        pass  # reentrant print (a signal handler's line while the main thread was writing to stdout)


# ---------------------------------------------------------------- main
def default_json(a) -> str:
    logs = Path("logs")
    logs.mkdir(exist_ok=True)
    return str(logs / f"onboard_continuity_{time.strftime('%Y%m%d_%H%M%S')}{'_mock' if a.mock else ''}.jsonl")


def summary_lines(a, dev, cpus, cam_cpus) -> list[str]:
    out = []
    if dev is None:
        load = parse_camera_load(a.camera_load)
        out.append("onboard_client: MOCK follower (no serial port, no camera is opened); cameras "
                   + (f"emulated {load[0].upper()} front + {load[1].upper()} wrist at {a.fps} fps" if load else
                      "fixed random frames (no camera cost)")
                   + f"; bus read {a.mock_read_ms:g} ms, write {a.mock_write_ms:g} ms")  # fmt: skip
    else:
        out.append(f"onboard_client: follower {dev['port']} (-> {dev['port_dev']})" + (" SHADOW: Goal_Position never"
                   " written" if a.shadow else ""))  # fmt: skip
        for k, d in dev["cameras"].items():
            o = CAMS[k]
            out.append(f"onboard_client: {k} {o['role']} {d['dev']} ({d.get('vidpid')} {d.get('name')}, bus"
                       f" {d.get('busnum')}) {d.get('fourcc') or 'driver default format'} {CAP_W}x{CAP_H}@{a.fps}"
                       f" -> {o['width']}x{o['height']} rotation {o['rotation']}"
                       + (" backend V4L2" if d.get("backend") == V4L2_BACKEND else ""))  # fmt: skip
        out.append(f"onboard_client: USB2: {dev['bandwidth']}")
        if dev.get("calibration"):
            out.append(f"onboard_client: calibration {dev['calibration']}")
        out += [f"onboard_client: NOTE {n}" for n in dev["notes"]]
    sock = "off (LeRobot gRPC send)" if a.obs_socket == "off" else a.obs_socket + (
        "" if a.obs_socket_no_fallback else " (gRPC fallback)")
    out.append(f"onboard_client: server {a.server}, observations {sock}, policy {a.policy}, task {a.task!r}")
    if a.camera_decode != "always":
        out.append(f"onboard_client: camera decode {a.camera_decode}: every frame dequeued, "
                   + (f"decoded from one frame period + {a.camera_decode_budget_ms:g} ms before a predicted capture"
                      " (every frame while nothing is predicted), else on demand" if a.camera_decode == "gated" else
                      "decoded only on demand (in the capturing thread)")
                   + f"; grab lead {a.camera_grab_lead_ms:g} ms; every frame while <= {a.camera_queue_low} actions are"
                   f" queued; gate open {getattr(a, 'camera_gate_post_ms', 20.0):g} ms after a predicted capture"
                   " (fpga/board/gated_cam.py)")  # fmt: skip
    out.append(f"onboard_client: CPU: process cpus {fmt_cpus(cpus)} nice {'unchanged' if a.nice is None else a.nice};"
               f" camera threads cpus {fmt_cpus(cam_cpus or cpus)} nice"
               f" {'as process' if a.camera_nice is None else a.camera_nice}")  # fmt: skip
    return out


def main(argv=None) -> int:
    a, rest = own_args(sys.argv[1:] if argv is None else argv)
    try:
        check_sched_supported(a)
        cpus, cam_cpus = parse_cpus(a.cpus), parse_cpus(a.camera_cpus)
        # before any other thread exists (torch / gRPC / cameras inherit the affinity and the nice value)
        proc_sched = apply_thread_sched(cpus, a.nice)
        if parse_camera_load(a.camera_load) is not None and not a.mock:
            raise SetupError("--camera-load emulates the cameras of a --mock run (it never feeds a real arm)")
        if a.mock and a.shadow:
            raise SetupError("--shadow drives the real arm's bus; --mock has no arm: pick one")
        if (a.mock_read_ms or a.mock_write_ms) and not a.mock:
            raise SetupError("--mock-read-ms / --mock-write-ms need --mock")
        dev = None if a.mock else resolve_devices(a)
        fc_argv = ["--obs-sender", a.obs_sender] + (["--no-fast-reply"] if a.no_fast_reply else []) + rest
        from fpga.board import fast_client as FC  # (imports LeRobot's robot_client: its logger opens logs/)

        theirs, extra = FC.own_args(fc_argv)
        lr = merge_lerobot(lerobot_args(a, dev), extra)
        cfg = parse_config(lr)
        if dev is not None:  # before the prompt and the connect (also in --dry-run)
            dev["calibration"] = check_calibration(cfg)
    except SetupError as e:
        _say(f"onboard_client: SETUP ERROR\n{e}")
        _say("CONTINUITY_RESULT " + json.dumps({"duty": None, "error": "setup: " + str(e).splitlines()[0]}))
        return 2
    for ln in summary_lines(a, dev, cpus, cam_cpus):
        _say(ln)
    if proc_sched:
        _say(f"onboard_client: process scheduling: {', '.join(proc_sched)}")
    if a.dry_run:
        _say("onboard_client: LeRobot arguments:\n  " + "\n  ".join(lr))
        _say(f"onboard_client: parsed: robot {type(cfg.robot).__name__} port {cfg.robot.port} cameras"
             f" {sorted(getattr(cfg.robot, 'cameras', {}) or {})} fps {cfg.fps} server {cfg.server_address}")  # fmt: skip
        _say("onboard_client: DRY RUN: nothing was opened, connected or started")
        return 0
    if not a.mock and not a.yes:
        if not sys.stdin.isatty():
            _say("onboard_client: a REAL ARM run needs a terminal for its prompt, or --yes")
            _say("CONTINUITY_RESULT " + json.dumps({"duty": None, "error": "real arm without a terminal or --yes"}))
            return 2
        try:  # drop what was typed before this prompt exists (a stray Enter during the checks / the imports)
            import termios

            termios.tcflush(sys.stdin.fileno(), termios.TCIFLUSH)
        except Exception:  # noqa: BLE001  (no termios, or stdin has no descriptor: the prompt still asks)
            pass
        try:
            input(f"REAL ARM on {dev['port']}{' (SHADOW: torque ON, no motion)' if a.shadow else ''}: arm at rest, bottle + plate"
                  " placed, snapshots checked? Enter connects the arm and starts (Ctrl-C aborts) ")  # fmt: skip
        except (EOFError, KeyboardInterrupt):
            _say("\nonboard_client: aborted before connecting")
            _say("CONTINUITY_RESULT " + json.dumps({"duty": None, "error": "aborted at the prompt"}))
            return 0
    if dev is not None:
        # the devices were identified (by USB id) before the imports and the prompt, but LeRobot opens the cameras by
        # bare number: two cameras replugged in between could have swapped numbers. Identify again; stop on a change
        def ident(d):
            return (d["port"], [(k, c.get("ref"), c.get("dev"), c.get("vidpid")) for k, c in sorted(d["cameras"].items())])

        try:
            now = resolve_devices(a)
            if ident(now) != ident(dev):
                raise SetupError("the arm port or a camera changed since it was identified (replugged?): nothing was"
                                 f" opened, start again\n  then: {ident(dev)}\n  now:  {ident(now)}")  # fmt: skip
        except SetupError as e:
            _say(f"onboard_client: SETUP ERROR\n{e}")
            _say("CONTINUITY_RESULT " + json.dumps({"duty": None, "error": "setup: " + str(e).splitlines()[0]}))
            return 2
    return run(a, cfg, theirs, dev, cpus, cam_cpus)


def install_obs_dump(rc, out_dir: str, max_n: int, log=print) -> str:
    """Debug: wrap RobotClient.send_observation to keep a copy of each observation's arrays (a memcpy in the sender
    thread) and write them from a background thread: <out_dir>/obs_NNNN_<key>.jpg (BGR for cv2, the arrays are RGB)
    and obs.csv (n, wall time, timestamp, timestep, the joint state). The observation itself is not touched."""
    import queue
    import threading

    import cv2
    import numpy as np

    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    q: queue.Queue = queue.Queue(maxsize=max_n)
    seen = [0]
    orig = rc.RobotClient.send_observation

    def writer() -> None:
        with open(out / "obs.csv", "w") as f:
            head = None
            while True:
                item = q.get()
                if item is None:
                    return
                n, wall, ts, step, imgs, scal = item
                if head is None:
                    head = sorted(scal)
                    f.write(",".join(["n", "wall", "timestamp", "timestep"] + head) + chr(10))
                f.write(",".join([str(n), f"{wall:.3f}", f"{ts:.3f}", str(step)] + [f"{scal[k]:.2f}" for k in head]) + chr(10))
                f.flush()
                for k, im in imgs.items():
                    cv2.imwrite(str(out / f"obs_{n:04d}_{k}.jpg"), cv2.cvtColor(im, cv2.COLOR_RGB2BGR))

    threading.Thread(target=writer, name="obs-dump", daemon=True).start()

    def send_observation(self, obs):
        if seen[0] < max_n:
            try:
                o = obs.get_observation()
                imgs = {k: np.array(v) for k, v in o.items() if hasattr(v, "ndim") and v.ndim == 3}
                scal = {k: float(v) for k, v in o.items() if isinstance(v, (int, float)) or getattr(v, "ndim", None) == 0}
                q.put_nowait((seen[0], time.time(), obs.get_timestamp(), obs.get_timestep(), imgs, scal))
                seen[0] += 1
            except Exception as e:  # noqa: BLE001 - debugging must never stop the run
                log(f"onboard_client: obs dump skipped one: {e!r}")
        return orig(self, obs)

    rc.RobotClient.send_observation = send_observation
    return f"observation dump to {out} (first {max_n})"


def run(a, cfg, fc_theirs, dev, cpus, cam_cpus) -> int:
    from lerobot.async_inference import robot_client as rc

    from fpga.board import fast_client as FC
    from fpga.board import fast_host as FH
    from fpga.board.continuity import patch_continuity

    stats = OnboardStats()
    stats.register_thread("control")
    done = []
    GC = None
    if a.camera_decode != "always":  # fpga/board/gated_cam.py: grab every frame, decode the gated ones
        from fpga.board import gated_cam as GC

        stats.decode_snapshot = GC.snapshot
        done.append(f"camera decode {a.camera_decode}")
    if a.mock:
        done.append("hardware opens refused: " + ", ".join(forbid_hardware()))
        try:
            robot = make_mock(a, stats)
        except SetupError as e:
            _say(f"onboard_client: SETUP ERROR\n{e}")
            _say("CONTINUITY_RESULT " + json.dumps({"duty": None, "error": "setup: " + str(e).splitlines()[0]}))
            return 2
        rc.make_robot_from_config = lambda _cfg: robot
        made = {"robot": robot}
    else:
        made = {}
        real_make = rc.make_robot_from_config

        def make(robot_cfg):
            r = made["robot"] = real_make(robot_cfg)
            return r

        rc.make_robot_from_config = make  # RobotClient.__init__ looks it up here
        if GC is not None:  # before patch_cameras / the guard (they wrap the methods it replaces)
            ckeys = {str(d["ref"]): k for k, d in dev["cameras"].items()}

            def cam_key(cam) -> str:
                return ckeys.get(str(cam.index_or_path), str(cam))

            GC.install_opencv(GC.gate(), a.camera_decode, key_of=cam_key,
                              on_grab=lambda cam, t: stats.frame(cam_key(cam), t),
                              grab_lead_s=a.camera_grab_lead_ms / 1e3,
                              decode_budget_s=a.camera_decode_budget_ms / 1e3)  # fmt: skip
        patch_cameras(rc, stats, dev, cam_cpus or cpus, a.camera_nice)
        if a.arm_guard:  # before patch_shadow: it binds ensure_safe_goal_position when it is installed
            install_arm_guard(a, _say)
            done.append(f"arm guard (stop: lag > {a.guard_lag_deg:g} deg for {a.guard_lag_s:g} s, "
                        f"> {a.guard_excess_deg:g} deg outside the box, bus error; "
                        f"{'glide home, then torque off' if a.home_on_stop else 'torque off'} at the end)")  # fmt: skip
        if a.shadow:
            patch_shadow()
            done.append("SHADOW (Goal_Position never written; LeRobot's connect still turns torque ON: the arm holds its pose)")
        if a.joint_box_margin >= 0:  # wraps whatever send_action is now (the shadow one included)
            install_joint_box(a.policy, a.joint_box_margin, _say)
            done.append(f"joint box (training range + {a.joint_box_margin:g} deg)")
    done += FC.install(fc_theirs)
    if a.obs_socket != "off":
        FH.patch_obs_socket(rc, a.obs_socket, fallback=not a.obs_socket_no_fallback)
        done.append(f"observation socket {a.obs_socket}")
    if a.obs_handoff != "socket":  # fpga/board/obs_handoff.py, on top of the socket's send (its fallback)
        from fpga.board import obs_handoff as OH

        try:
            done.append(OH.patch_obs_handoff(rc, a.obs_handoff, shm_address=a.obs_shm_address, slots=a.obs_shm_slots))
        except ValueError as e:
            _say(f"onboard_client: SETUP ERROR\n--obs-handoff {a.obs_handoff}: {e}")
            return 2
    if a.dump_obs:  # outermost send_observation: what the server gets, after every other patch
        done.append(install_obs_dump(rc, a.dump_obs, a.dump_obs_max, _say))
    if a.switch_interval_ms:
        sys.setswitchinterval(a.switch_interval_ms / 1e3)
        done.append(f"switch interval {1e3 * sys.getswitchinterval():.2f} ms")
    if a.obs_capture == "offgrid":
        if not hasattr(FH._SenderState(None), "offgrid"):
            _say("onboard_client: SETUP ERROR\n--obs-capture offgrid needs the newer fpga/board/fast_host.py (with"
                 " offgrid support) on the board")  # fmt: skip
            return 2
        if a.obs_sender != "paced":
            _say("onboard_client: SETUP ERROR\n--obs-capture offgrid needs --obs-sender paced")
            return 2
        from fpga.board.offgrid_capture import enable_offgrid

        enable_offgrid(rc, guard_ms=a.offgrid_guard_ms, burst=a.offgrid_burst)
        done.append("off-grid capture")
    json_path = a.continuity_json or default_json(a)
    result_lines: list[str] = []
    patch_continuity(rc, every_s=a.continuity_log_s, warm_s=a.continuity_warm_s, stop_after_s=a.run_secs,
                     json_path=json_path, out=result_lines.append)  # fmt: skip
    done.append(f"continuity every {a.continuity_log_s:g} s (warm-up {a.continuity_warm_s:g} s)"
                + (f", stop {a.run_secs:g} s after it" if a.run_secs > 0 else ""))  # fmt: skip
    _say(f"onboard_client: {', '.join(done)}")
    _say(f"onboard_client: continuity JSON lines: {json_path}")

    stopper = StopControl()
    final = {}
    RC = rc.RobotClient
    inner_stop = RC.stop

    def stop(self):  # outermost: statistics first, Ctrl-C cannot break the disconnect, partial disconnects
        if final.get("stopped"):
            return
        final["stopped"] = True
        try:
            final["stats"] = stats.final()
            final["stats"]["sender"] = FH.sender_stats(self)
            if a.obs_handoff != "socket":
                from fpga.board.obs_handoff import handoff_stats

                final["stats"]["obs_handoff"] = handoff_stats(self)
            if GC is not None:
                final["stats"]["camera_decode"] = GC.summary()
        except Exception as e:  # noqa: BLE001
            final["stats"] = {"error": repr(e)}
        try:
            inner_stop(self)
        except Exception as e:  # noqa: BLE001
            self.logger.error(f"stop failed ({e!r}): disconnecting what is still connected")
            safe_disconnect(getattr(self, "robot", None), self.logger.error)
            try:
                self.channel.close()
            except Exception:  # noqa: BLE001
                pass

    RC.stop = stop
    rc.register_third_party_plugins()
    early_signals()
    code = 0
    client = None
    try:
        try:
            client = RC(cfg)  # connects the robot (real: serial bus + cameras; mock: the emulated cameras)
        except BaseException as e:
            safe_disconnect(made.get("robot"), _say)
            if isinstance(e, KeyboardInterrupt):
                _say("onboard_client: interrupted while connecting")
                final["error"] = "interrupted while connecting"
                return 0
            hint = ("check the follower's USB cable and 12 V, and --port" if "port" in str(e).lower() else
                    "check the cameras (fpga/board/onboard_devices.py --stream-test 5) and --front/--wrist/--fourcc")
            _say(f"onboard_client: CONNECT ERROR {type(e).__name__}: {e}\n  ({hint})")
            final["error"] = f"connect: {type(e).__name__}: {e}"
            return 2
        if GC is not None:  # from here the gate follows the sender's predicted captures (until then: every frame)
            GC.gate().bind(GC.SenderPredictor(client, low_queue=getattr(a, "camera_queue_low", 2),
                                              post_s=max(0.0, getattr(a, "camera_gate_post_ms", 20.0)) / 1e3))
        stats.start(client, a.continuity_log_s if a.stats_s is None else a.stats_s, a.continuity_warm_s)
        try:
            started = client.start()  # Ready + SendPolicyInstructions: the server loads the policy (2.5-4 min)
        except KeyboardInterrupt:
            _say("onboard_client: interrupted while the server loads the policy; disconnecting the robot. Do not"
                 " start another client before the server log shows the load finished (overlapping loads break"
                 " the server)")  # fmt: skip
            final["error"] = "interrupted during the policy load"
            client.stop()
            return 0
        except Exception as e:  # noqa: BLE001 - LeRobot catches only grpc.RpcError; never leave the arm connected
            _say(f"onboard_client: connecting to the policy server failed: {e!r}; disconnecting the robot")
            final["error"] = f"policy server {a.server}: {e!r}"
            client.stop()
            return 3
        if not started:  # LeRobot's async_client would exit here with the arm still connected
            _say(f"onboard_client: the policy server at {a.server} did not answer (is serve_policy_fpga.py running?"
                 " run_onboard.sh checks it); disconnecting the robot")  # fmt: skip
            final["error"] = f"policy server {a.server} did not answer"
            client.stop()
            return 3
        if getattr(a, "wait_go", "") and not a.shadow:
            why = wait_for_go(client, a.wait_go, a.rest_speed, _say, stats=stats, cams=list(dev.get("cameras", {})))
            if why:
                _say("onboard_client: " + why)
                final["error"] = why
                client.stop()
                return 0
        client.logger.info("Starting action receiver thread...")
        rx = threading.Thread(target=client.receive_actions, name="receive_actions", daemon=True)
        rx.start()
        stopper.install(client)
        try:
            client.control_loop(task=cfg.task)
        finally:
            client.stop()
            rx.join(5)
            client.logger.info("Client stopped")
    except KeyboardInterrupt:
        _say("onboard_client: forced exit")
        if client is not None:
            safe_disconnect(getattr(client, "robot", None), _say)
        code = 130
    finally:
        _finish(a, final, result_lines, json_path)
    return code


def _finish(a, final: dict, result_lines: list[str], json_path: str) -> None:
    st = final.get("stats")
    if JOINT_BOX_STATS:
        _say("JOINT_BOX " + json.dumps({k: v for k, v in JOINT_BOX_STATS.items() if k != "box"}))
    if ARM_GUARD:
        summ = {k: ARM_GUARD.get(k) for k in ("ticks", "tripped", "max_lag_deg", "home_result")}
        summ["task_events"] = (ARM_GUARD.get("task") or {}).get("events")
        try:
            trace = Path(json_path).parent / ("arm_trace_" + time.strftime("%Y%m%d_%H%M%S") + ".csv")
            with open(trace, "w", encoding="utf-8") as f:
                f.write("t_s,joint,goal_requested,goal_sent,present" + chr(10))
                for t, req, sent, pres in ARM_GUARD.get("rows", []):
                    for j in pres:
                        f.write(f"{t},{j},{req.get(j, '')},{sent.get(j, '')},{pres[j]}" + chr(10))
            summ["trace"] = str(trace)
        except Exception as e:  # noqa: BLE001
            summ["trace"] = f"not written: {e!r}"
        _say("ARM_GUARD " + json.dumps(summ))
    if st is not None:
        st["mock"], st["camera_load"] = a.mock, a.camera_load
        if JOINT_BOX_STATS:
            st["joint_box"] = {k: v for k, v in JOINT_BOX_STATS.items() if k != "box"}
        _say("ONBOARD_STATS " + json.dumps(st))
        path = a.stats_json or (str(Path(json_path).with_suffix("")) + "_onboard_stats.json")
        try:
            Path(path).write_text(json.dumps(st, indent=1))
        except OSError:
            pass
    if result_lines:
        for ln in result_lines:
            _say(ln)
    else:
        _say("CONTINUITY_RESULT " + json.dumps({"duty": None, "error": final.get("error") or "no action was executed"}))


if __name__ == "__main__":
    sys.exit(main())
