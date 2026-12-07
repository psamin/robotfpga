#!/usr/bin/env python3
"""Stand-alone mode for the KR260: no laptop, no Ethernet, no USB console.

Run by systemd as root at boot (fpga/board/smolvla-standalone.service). It
  1. loads the FPGA and starts the model server (fpga/board/final_server.sh recover, then board_quiet.sh stop)
     unless a server is already running,
  2. warms the next run up in the background: fpga/board/run_onboard.sh --final ... --wait-go logs/go --detach
     (device check, cameras, arm connected with its torque OFF, the policy handed over; after a boot this waits for
     the server's policy preload) until the client logs WAITING FOR GO,
  3. waits for the FWUEN push button on the carrier board (gpio-keys, /dev/input/event0, key code 256),
  4. on a press: 2 s countdown (press again to cancel: the warm client exits, the arm never moved), then creates
     logs/go: the client turns the torque on, folds to the training start pose and runs (arm guard, stop when done,
     give up after 2 missed grabs, glide home, torque off),
  5. a press during the run stops it cleanly (run_onboard.sh --stop: the arm glides home first),
  6. back to 2 (the next warm-up takes about a minute: put the bottle back meanwhile).

The heartbeat LED shows the state:
  slow blink (1 s on / 1 s off)  starting or warming up (FPGA + model server, then the next client)
  solid on                       ready: press the button; the arm moves about 3-5 s later;
                                 hold it 3 s: clean shutdown (LED off; pull the power ~20 s later)
  fast blink (0.1 s)             countdown (2 s), or ERROR (retries; after 3 failures press the button to retry)
  heartbeat (double blink)       running
While a client is warm it holds the cameras, so the laptop live view (logs/snap/liveview.py) cannot run then.
The arm's 12 V stays the emergency stop. Log: logs/standalone.log (cwd /home/ubuntu/smolvla).
"""

from __future__ import annotations

import os
import select
import signal
import struct
import subprocess
import sys
import time
from pathlib import Path

WD = Path("/home/ubuntu/smolvla")
LOG = WD / "logs" / "standalone.log"
LED = Path("/sys/class/leds/heartbeat")
BUTTON = "/dev/input/event0"
BUTTON_CODE = 256
EV_FMT = "llHHi"
EV_SIZE = struct.calcsize(EV_FMT)
RUN_ARGS = os.environ.get(
    "STANDALONE_RUN_ARGS", "--final --fourcc MJPG --camera-gate-post-ms 8 --run-secs 60 --detach --yes"
).split()
COUNTDOWN_S = 2.0
GO = WD / "logs" / "go"  # the warm client waits for this file (--wait-go)


def log(msg: str) -> None:
    line = time.strftime("%Y-%m-%d %H:%M:%S ") + msg
    print(line, flush=True)
    try:
        with open(LOG, "a") as f:
            f.write(line + chr(10))
    except OSError:
        pass


def _w(name: str, value: str) -> None:
    try:
        (LED / name).write_text(value)
    except OSError:
        pass


def led(mode: str) -> None:
    if mode == "ready":
        _w("trigger", "none")
        _w("brightness", "1")
    elif mode in ("starting", "fast"):
        _w("trigger", "timer")
        on_off = "1000" if mode == "starting" else "100"
        _w("delay_on", on_off)
        _w("delay_off", on_off)
    elif mode == "running":
        _w("trigger", "heartbeat")
    else:
        _w("trigger", "none")
        _w("brightness", "0")


class Button:
    def __init__(self, path: str) -> None:
        while not os.path.exists(path):
            log(f"waiting for {path}")
            time.sleep(2)
        self.f = open(path, "rb", buffering=0)
        self.last = 0.0

    def pressed(self, timeout: float) -> bool:
        """True on a press (key down) within `timeout` s; presses closer than 0.6 s to the last one are ignored."""
        end = time.monotonic() + timeout
        while True:
            left = max(0.0, end - time.monotonic())  # timeout 0 still polls once (queued presses count)
            r, _, _ = select.select([self.f], [], [], left)
            if not r:
                return False
            data = self.f.read(EV_SIZE)
            if len(data) < EV_SIZE:
                continue
            _s, _us, typ, code, val = struct.unpack(EV_FMT, data)
            if typ == 1 and code == BUTTON_CODE and val == 1:
                now = time.monotonic()
                if now - self.last >= 0.6:
                    self.last = now
                    return True

    def wait_release(self, timeout: float) -> bool:
        """After a press: True if the button is released within `timeout` s (a short press), False if still held."""
        end = time.monotonic() + timeout
        while True:
            left = max(0.0, end - time.monotonic())
            r, _, _ = select.select([self.f], [], [], left)
            if not r:
                return False
            data = self.f.read(EV_SIZE)
            if len(data) < EV_SIZE:
                continue
            _s, _us, typ, code, val = struct.unpack(EV_FMT, data)
            if typ == 1 and code == BUTTON_CODE and val == 0:
                return True

    def drain(self) -> None:
        while self.pressed(0.0):
            pass


def sh(cmd: list[str], timeout: float, user: str | None = None) -> tuple[int, str]:
    if user:
        cmd = ["runuser", "-u", user, "--", "env", f"HOME=/home/{user}"] + cmd
    try:
        p = subprocess.run(cmd, cwd=WD, capture_output=True, text=True, timeout=timeout)
        return p.returncode, (p.stdout + p.stderr)
    except subprocess.TimeoutExpired as e:
        return 124, f"timeout after {timeout:g} s: {e}"


def server_running() -> bool:
    r = subprocess.run(["pgrep", "-f", "serve_guarded.py"], capture_output=True, text=True)
    if r.returncode != 0:
        return False
    s = subprocess.run(["ss", "-Hltn", "sport", "=", ":8080"], capture_output=True, text=True)
    return bool(s.stdout.strip())


def start_up() -> bool:
    led("starting")
    if server_running():
        log("model server already running: skip the FPGA load")
        return True
    log("loading the FPGA and starting the model server (final_server.sh recover)")
    t0 = time.monotonic()
    rc, out = sh(["sh", "fpga/board/final_server.sh", "recover"], timeout=600)
    for line in out.strip().splitlines()[-12:]:
        log("  " + line[:200])
    if rc != 0 or not server_running():
        log(f"START-UP FAILED (rc {rc}) after {time.monotonic() - t0:.0f} s")
        return False
    rc, out = sh(["sh", "fpga/board/board_quiet.sh", "stop"], timeout=60)
    log(f"start-up done in {time.monotonic() - t0:.0f} s (board_quiet rc {rc})")
    return True


def client_pid() -> int | None:
    try:
        pid = int((WD / "logs" / "onboard_client.pid").read_text().split()[0])
    except (OSError, ValueError, IndexError):
        return None
    return pid if Path(f"/proc/{pid}").exists() else None


def stop_client(why: str) -> None:
    log(f"stopping the client: {why}")
    rc, out = sh(["fpga/board/run_onboard.sh", "--stop"], timeout=60, user="ubuntu")
    log(f"  stop rc {rc}: " + " ".join(out.strip().splitlines()[-1:])[:200])


HOLD_SHUTDOWN_S = 3.0
WARMED_ONCE = [False]  # the device check passed once since this supervisor started: later warm-ups skip it


def shutdown(pid: int | None) -> None:
    """Long press: the waiting client exits (the arm does not move, torque off), then a clean power-off."""
    log(f"button held {HOLD_SHUTDOWN_S:g} s: SHUTDOWN")
    led("fast")
    if pid is not None:
        stop_client("shutdown")
    GO.unlink(missing_ok=True)
    led("off")
    log("powering off: wait until the board is quiet (about 20 s), then pull the power")
    subprocess.run(["sync"])
    subprocess.run(["systemctl", "poweroff"])
    time.sleep(120)


def warm_up(btn: Button) -> int | None:
    """Start the next client in the background: device check, cameras, arm (torque off), policy hand-off; return
    its PID once it logs WAITING FOR GO, or None if it failed."""
    led("starting")
    GO.unlink(missing_ok=True)
    if subprocess.run(["pkill", "-f", "snap/liveview[.]py"]).returncode == 0:  # it holds the cameras
        log("stopped the live view (it holds the cameras)")
        time.sleep(1.5)
    args = RUN_ARGS + ["--wait-go", str(GO), "--rest-speed", "25"] + (["--skip-preflight"] if WARMED_ONCE[0] else [])
    log("warming up: fpga/board/run_onboard.sh " + " ".join(args))
    t0 = time.monotonic()
    rc, out = sh(["fpga/board/run_onboard.sh", *args], timeout=300, user="ubuntu")
    pid = client_pid()
    if rc != 0 or pid is None:
        for line in out.strip().splitlines()[-8:]:
            log("  " + line[:200])
        log(f"WARM-UP FAILED (rc {rc})")
        return None
    logs = sorted((WD / "logs").glob("onboard_client_*.log"))
    while Path(f"/proc/{pid}").exists():  # the policy hand-off (after a boot: until the server's preload is done)
        if logs and "WAITING FOR GO" in logs[-1].read_text(errors="replace"):
            WARMED_ONCE[0] = True
            log(f"warm in {time.monotonic() - t0:.0f} s (client PID {pid})")
            return pid
        if btn.pressed(1.0):
            log("(button ignored: still warming up)")
    log("WARM-UP FAILED: the client exited before it was ready")
    return None


def run_once(btn: Button, pid: int) -> None:
    led("fast")
    log(f"button: go in {COUNTDOWN_S:g} s (press again to cancel)")
    if btn.pressed(COUNTDOWN_S):
        log("cancelled (the arm did not move)")
        stop_client("cancelled before go")
        return
    led("running")
    GO.touch()
    t0 = time.monotonic()
    log("GO")
    logs = sorted((WD / "logs").glob("onboard_client_*.log"))
    acting = False
    while Path(f"/proc/{pid}").exists():
        if btn.pressed(0.3):
            stop_client("button during the run (the arm glides home first)")
            time.sleep(1)
        if not acting and logs:
            acting = "CONTINUITY 10s" in logs[-1].read_text(errors="replace")  # the first window after actions
            if not acting and time.monotonic() - t0 > 30:
                stop_client("no actions 30 s after go (a camera or the server?)")
                acting = True
    logs = sorted((WD / "logs").glob("onboard_client_*.log"))
    if logs:
        for line in logs[-1].read_text(errors="replace").splitlines():
            if (line.startswith(("CONTINUITY_RESULT", "ARM_GUARD")) or "ARM GUARD STOP" in line
                    or "home reached" in line or "GO: start pose" in line):
                log("  " + line[:240])
    log(f"run ended after {time.monotonic() - t0:.0f} s")


def main() -> int:
    os.chdir(WD)
    signal.signal(signal.SIGTERM, lambda *_: (led("off"), sys.exit(0)))
    log("standalone supervisor up (PID %d)" % os.getpid())
    btn = Button(BUTTON)
    fails = 0
    while True:
        if not server_running() and not start_up():
            led("fast")
            log("press the button to retry the start-up")
            while not btn.pressed(3600):
                pass
            continue
        pid = client_pid() or warm_up(btn)
        if pid is None:
            fails += 1
            WARMED_ONCE[0] = False  # the next try runs the full device check again
            led("fast")
            if fails >= 3:
                log("3 failed warm-ups in a row: press the button to try again")
                while not btn.pressed(3600):
                    pass
                fails = 0
            else:
                time.sleep(15)
            continue
        fails = 0
        led("ready")
        btn.drain()
        log(f"READY: press FWUEN to go (2 s countdown); hold it {HOLD_SHUTDOWN_S:g} s to shut down")
        while Path(f"/proc/{pid}").exists():
            if btn.pressed(1.0):
                if btn.wait_release(HOLD_SHUTDOWN_S):
                    run_once(btn, pid)
                else:
                    shutdown(pid)
                break
        else:
            log("the waiting client exited by itself: warming up again")


if __name__ == "__main__":
    sys.exit(main())
