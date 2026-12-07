"""Preflight for fpga/board/laptop_client.ps1 (laptop side; read-only: it never opens a serial port and never
moves anything). Each check prints one line, "ok", "WARN" or "FAIL"; the exit code is 1 if any check failed.

  --server HOST:PORT   the policy server answers gRPC (an HTTP/2 connection reaches READY; no RPC is called,
                       so nothing changes on the server). Through an SSH -L forward the local port always
                       accepts; READY needs the board's server behind it.
  --obs HOST:PORT      the server's --obs-socket answers its handshake (fast_host.ObsSocketClient: MAGIC both
                       ways, then the connection is closed; the server's handler sees a clean EOF).
  --board-info-file F  laptop_client.ps1's ssh read of the board: the serve_policy_fpga ps lines (checked as
                       --server-args), POLICY_DIR=yes|no (the -Policy directory exists on the board) and
                       CLIENTS=n (established connections to the server's port: another client is connected).
  --server-args TEXT   the board's serve_policy_fpga.py command line (laptop_client.ps1 reads it over ssh):
                       flags the client relies on (FAIL if missing; --board-obs-port P: --obs-socket P too) and
                       the recommended ones (WARN).
  --com PORT           the follower's serial port is present (pyserial's port list: names, descriptions and
                       serial numbers only; no port is opened). Lists every present port, so the human can
                       tell the follower from the leader.
  --cameras SPEC ...   INDEX:WxH:ROT per camera (LeRobot's output size after rotation, as laptop_client.ps1
                       configures them): each index opens with OpenCV's default backend (LeRobot's CAP_ANY),
                       gives a frame of the right size, and one JPEG per camera is written to --snap-dir for
                       the human to check front vs wrist (the indexes move when cameras are replugged, and the
                       laptop's own Integrated Camera takes an index too). Also lists every index that opens.

    C:/kp/lerobot-venv/Scripts/python.exe fpga/board/client_preflight.py --server 127.0.0.1:8080 --obs 127.0.0.1:8081 \
        [--server-args "..."] [--com COM3] [--cameras 0:640x480:180 2:480x640:90 --snap-dir build/brief/l11/preflight]
"""

from __future__ import annotations

import argparse
import shlex
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

# what the client path of laptop_client.ps1 relies on, and what the final board configuration adds
# (handoff 2026-11-23 21:10: --fast-host --lazy-obs --coarse-wait --fast-pre --spec-pre jit --obs-socket 8081
# --switch-interval-ms 0.5 --threads 3, --path list --inflight 2 --schedule jit)
REQUIRED = {"--schedule": "jit"}
RECOMMENDED = ["--fast-host", "--lazy-obs", "--coarse-wait", "--fast-pre", "--spec-pre", "--switch-interval-ms"]
results: list[str] = []


def report(status: str, what: str) -> None:
    results.append(status)
    print(f"preflight {status:4s} {what}", flush=True)


def check_server(addr: str, timeout: float) -> None:
    import grpc

    t0 = time.perf_counter()
    ch = grpc.insecure_channel(addr)
    try:
        grpc.channel_ready_future(ch).result(timeout=timeout)
        report("ok", f"policy server gRPC at {addr} is up ({1e3 * (time.perf_counter() - t0):.0f} ms)")
    except grpc.FutureTimeoutError:
        report("FAIL", f"no policy server answers gRPC at {addr} within {timeout:g} s (server not started, still"
                       " importing, or the tunnel's far end has no listener)")  # fmt: skip
    finally:
        ch.close()


def check_obs(addr: str, timeout: float) -> None:
    from fpga.board.fast_host import ObsSocketClient, ObsSocketUnavailable

    t0 = time.perf_counter()
    end = time.monotonic() + timeout
    last = None
    while time.monotonic() < end:
        c = ObsSocketClient(addr, timeout=5.0)
        try:
            c._connect()
            report("ok", f"observation socket at {addr} answers its handshake ({1e3 * (time.perf_counter() - t0):.0f} ms)")
            return
        except (ObsSocketUnavailable, ConnectionError, OSError) as e:
            last = e
            time.sleep(0.5)
        finally:
            c.close()
    report("FAIL", f"no observation socket at {addr} ({last}); the server needs --obs-socket and the tunnel -L for"
                   " it (laptop_client.ps1 -NoObsSocket runs over gRPC instead: ~57 ms per observation instead of"
                   " ~22 ms on the board link)")  # fmt: skip


def check_server_args(text: str, obs_port: int | None) -> None:
    line = " ".join(text.split())
    if "serve_policy_fpga" not in line:
        report("WARN", f"no serve_policy_fpga.py process found on the board ({line[:120]!r})")
        return
    try:
        argv = shlex.split(line)
    except ValueError:
        argv = line.split()
    flags = {}
    for i, a in enumerate(argv):
        if a.startswith("--"):
            k, eq, v = a.partition("=")
            flags[k] = v if eq else (argv[i + 1] if i + 1 < len(argv) and not argv[i + 1].startswith("--") else "")
    bad = [f"{k} {v}" for k, v in REQUIRED.items() if flags.get(k) != v]
    if obs_port is not None and flags.get("--obs-socket") != str(obs_port):
        bad.append(f"--obs-socket {obs_port}")
    if "--selftest" in flags:
        bad.append("not --selftest (that process is a selftest, not the server)")
    if bad:
        report("FAIL", f"board server flags: missing {', '.join(bad)}  [{line[:300]}]")
    else:
        report("ok", "board server flags have " + ", ".join(f"{k} {v}" for k, v in REQUIRED.items())
               + ("" if obs_port is None else f", --obs-socket {obs_port}"))  # fmt: skip
    miss = [k for k in RECOMMENDED if k not in flags]
    if miss:
        report("WARN", f"board server runs without {' '.join(miss)} (the final configuration has them)")
    if flags.get("--threads", "4") != "3":
        report("WARN", f"board server --threads {flags.get('--threads', '4 (default)')} (the measured runs used 3)")


def check_com(port: str) -> None:
    from serial.tools import list_ports  # pyserial: lists the ports, never opens one

    ports = list(list_ports.comports())
    desc = "; ".join(f"{p.device}: {p.description} (serial {p.serial_number or '?'}, {p.hwid})" for p in ports)
    if any(p.device.upper() == port.upper() for p in ports):
        report("ok", f"follower port {port} is present. Present ports: {desc}")
    else:
        report("FAIL", f"follower port {port} is not present. Present ports: {desc or 'none'} (pass -Port)")
    if len(ports) > 1:
        report("WARN", "more than one serial port: make sure -Port is the FOLLOWER (the leader must not be driven)")


def check_cameras(specs: list[str], snap_dir: str, max_index: int) -> None:
    import cv2

    opens = []
    for i in range(max_index + 1):
        cap = cv2.VideoCapture(i)
        if cap.isOpened():
            opens.append(f"{i} ({cap.getBackendName()} {int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))}x"
                         f"{int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))})")  # fmt: skip
        cap.release()
    report("ok" if len(opens) >= len(specs) else "FAIL",
           f"OpenCV camera indexes that open: {', '.join(opens) or 'none'} (need {len(specs)})")  # fmt: skip
    if len(opens) > len(specs):
        report("WARN", "more cameras than configured (the laptop's Integrated Camera is one): check the snapshots")
    idxs = [sp.split(":")[0] for sp in specs]
    if len(set(idxs)) < len(idxs):
        report("FAIL", f"two cameras configured on the same index ({', '.join(idxs)}): pass -Front / -Wrist")
    rot = {0: None, 90: cv2.ROTATE_90_CLOCKWISE, 180: cv2.ROTATE_180, 270: cv2.ROTATE_90_COUNTERCLOCKWISE}
    out = Path(snap_dir)
    out.mkdir(parents=True, exist_ok=True)
    for n, spec in enumerate(specs, 1):
        idx, wh, r = spec.split(":")
        w, h = (int(x) for x in wh.split("x"))
        r = int(r)
        cw, chh = (h, w) if r in (90, 270) else (w, h)  # LeRobot: the capture size before the rotation
        cap = cv2.VideoCapture(int(idx))
        try:
            if not cap.isOpened():
                report("FAIL", f"camera{n} index {idx} does not open")
                continue
            cap.set(cv2.CAP_PROP_FRAME_WIDTH, cw)
            cap.set(cv2.CAP_PROP_FRAME_HEIGHT, chh)
            cap.set(cv2.CAP_PROP_FPS, 30)
            frame = None
            t_end = time.monotonic() + 5.0
            while time.monotonic() < t_end:  # the first frames can be black while exposure settles
                ok, f = cap.read()
                if ok:
                    frame = f
                    if f.mean() > 8 and time.monotonic() > t_end - 3.5:
                        break
            if frame is None:
                report("FAIL", f"camera{n} index {idx} gives no frame")
                continue
            if rot[r] is not None:
                frame = cv2.rotate(frame, rot[r])
            got = f"{frame.shape[1]}x{frame.shape[0]}"
            path = out / f"camera{n}_index{idx}.jpg"
            cv2.imwrite(str(path), frame)
            fps = cap.get(cv2.CAP_PROP_FPS)
            status = "ok" if got == wh else "FAIL"
            report(status, f"camera{n} index {idx}: {got} after rotation {r} (want {wh}), driver fps {fps:g},"
                           f" mean level {frame.mean():.0f}; LOOK AT {path.resolve()}")  # fmt: skip
        finally:
            cap.release()


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--server", default="")
    ap.add_argument("--obs", default="")
    ap.add_argument("--timeout", type=float, default=20.0)
    ap.add_argument("--server-args", default=None)
    ap.add_argument("--board-info-file", default="", help="laptop_client.ps1: the board's ps lines of"
                    " serve_policy_fpga plus a POLICY_DIR=yes|no line (read over ssh)")  # fmt: skip
    ap.add_argument("--policy", default="", help="the policy path the client will send (for --board-info-file)")
    ap.add_argument("--board-obs-port", type=int, default=0, help="the --obs-socket port the board server must"
                    " have (the far end of the tunnel's -L; 0: not checked)")  # fmt: skip
    ap.add_argument("--com", default="")
    ap.add_argument("--cameras", nargs="*", default=[])
    ap.add_argument("--snap-dir", default=str(Path(__file__).resolve().parents[2] / "build/brief/l11/preflight"))
    ap.add_argument("--max-index", type=int, default=5)
    a = ap.parse_args()
    if a.server:
        check_server(a.server, a.timeout)
    if a.obs:
        check_obs(a.obs, a.timeout)
    if a.board_info_file:
        lines = Path(a.board_info_file).read_text(errors="replace").splitlines()
        marks = [ln.strip() for ln in lines if ln.strip().startswith("POLICY_DIR=")]
        if marks and marks[-1] == "POLICY_DIR=yes":
            report("ok", f"policy directory exists on the board: {a.policy}")
        elif marks:
            report("FAIL", f"policy directory NOT on the board: {a.policy} (pass -Policy)")
        else:
            report("WARN", "could not read the board over ssh (policy directory and server flags not checked)")
        cl = [ln.strip().partition("=")[2] for ln in lines if ln.strip().startswith("CLIENTS=")]
        if cl and cl[-1].isdigit():
            if int(cl[-1]) > 0:
                report("FAIL", f"{cl[-1]} connection(s) already established to the board's policy server port: another"
                               " robot client (an e2e / mock run?) is connected; two clients' policy loads break the"
                               " server (stop it first)")  # fmt: skip
            else:
                report("ok", "no other client is connected to the board's policy server")
        elif marks:
            report("WARN", "could not count the board server's connections (ss missing?)")
        a.server_args = " ".join(ln for ln in lines if "serve_policy_fpga" in ln)
    if a.server_args is not None:
        check_server_args(a.server_args, a.board_obs_port or None)
    if a.com:
        check_com(a.com)
    if a.cameras:
        check_cameras(a.cameras, a.snap_dir, a.max_index)
    failed = results.count("FAIL")
    print(f"PREFLIGHT {'FAILED' if failed else 'OK'}: {results.count('ok')} ok, {results.count('WARN')} warnings,"
          f" {failed} failed", flush=True)  # fmt: skip
    return 1 if failed else 0


if __name__ == "__main__":
    sys.exit(main())
