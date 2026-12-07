#!/usr/bin/env python3
"""Fold the SO-101 follower slowly to the training start pose (frame 0 of the dataset), then torque off.

Same glide as the end of a run (onboard_client.glide_home: lift/elbow/wrist first, then pan, then roll/gripper,
15 deg/s, stops if a joint lags > 12 deg for 0.5 s). Goal_Position is set to the present position before the
torque comes on, so nothing jumps. Run as the ubuntu user from /home/ubuntu/smolvla with the LeRobot venv:
    /home/ubuntu/lerobot-venv/bin/python fpga/board/arm_rest.py
Exit 0 = at rest; 1 = did not get there (the line says why); 2 = no servo answer (12 V off?).
"""

import sys

sys.path.insert(0, ".")

REST = {"shoulder_pan": -91.8, "shoulder_lift": -102.7, "elbow_flex": 95.2, "wrist_flex": 55.7,
        "wrist_roll": -3.9, "gripper": 2.5}  # fmt: skip
PORT = "/dev/serial/by-id/usb-1a86_USB_Single_Serial_5B79081154-if00"


def main() -> int:
    from lerobot.robots.so_follower.config_so_follower import SOFollowerRobotConfig
    from lerobot.robots.so_follower.so_follower import SOFollower

    from fpga.board.onboard_client import glide_home

    r = SOFollower(SOFollowerRobotConfig(port=PORT, id="my_follower"))
    r.bus.connect()
    try:
        try:
            pos = r.bus.sync_read("Present_Position")
        except ConnectionError as e:
            print(f"arm_rest: no servo answer ({e}); is the arm's 12 V on?", flush=True)
            return 2
        r.bus.sync_write("Goal_Position", pos)
        r.configure()
        res = glide_home(r, REST, 15.0, print)
        print(f"arm_rest: {res}", flush=True)
        return 0 if res == "home" else 1
    finally:
        try:
            r.bus.disconnect(disable_torque=True)
        except Exception as e:  # noqa: BLE001
            print(f"arm_rest: disconnect: {e!r}", flush=True)


if __name__ == "__main__":
    sys.exit(main())
