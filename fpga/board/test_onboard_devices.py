"""Checks for fpga/board/onboard_devices.py (laptop or board; no device is needed or opened):
  1. the raw USB descriptor parser on a synthetic UVC camera (VideoStreaming alternate settings, high-bandwidth
     isochronous wMaxPacketSize decoding) and the alternate setting in use from a fake sysfs device;
  2. usb_dev_dir walks up to the USB device; controller_of names the PS controller;
  3. the USB2 bandwidth verdicts (separate buses -> YUYV; one bus -> MJPG, fits / does not fit by the estimate);
  4. per-camera fourcc choice (a camera without YUYV 640x480@30 gets MJPG) and the follower / leader roles;
  5. the suggested --robot.cameras string parses with LeRobot 0.6.2's own client config (skipped without LeRobot);
  6. on a fake /dev + /sys tree with symlinks (skipped where symlinks cannot be made): serial and camera listing,
     main()'s SUGGEST line and exit code.

    C:/kp/lerobot-venv/Scripts/python.exe fpga/board/test_onboard_devices.py
"""

import contextlib
import io
import os
import struct
import sys
import tempfile
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from fpga.board import onboard_devices as D  # noqa: E402

COLON_OK = os.name != "nt"  # sysfs interface directories are named like 1-1.2:1.1 (not a valid Windows file name)


def uvc_blob(alts=((1, 0x0200, 1), (2, 0x320 | (2 << 11), 1), (3, 0x400 | (2 << 11), 1))) -> bytes:
    dev = bytes([18, 1]) + bytes(16)
    cfg = bytes([9, 2, 0, 0, 2, 1, 0, 0x80, 250])
    vc = bytes([9, 4, 0, 0, 1, 0x0E, 1, 0, 0])
    vs0 = bytes([9, 4, 1, 0, 0, 0x0E, 2, 0, 0])
    out = dev + cfg + vc + vs0
    for alt, wmax, interval in alts:
        out += bytes([9, 4, 1, alt, 1, 0x0E, 2, 0, 0]) + bytes([7, 5, 0x81, 0x05]) + struct.pack("<H", wmax) + bytes([interval])
    return out


def fake_usb_dev(root: Path, name: str, vidpid: str, busnum: int, blob: bytes | None = None, cur_alt: int = 0,
                 extra: dict | None = None) -> Path:
    d = root / name
    d.mkdir(parents=True)
    vid, pid = vidpid.split(":")
    for k, v in {"idVendor": vid, "idProduct": pid, "busnum": str(busnum), "speed": "480", "devpath": name.split("-")[-1],
                 "version": " 2.00", "bConfigurationValue": "1", "product": "P", "manufacturer": "M", **(extra or {})}.items():
        (d / k).write_text(v + "\n")
    if blob is not None:
        (d / "descriptors").write_bytes(blob)
        if COLON_OK:
            i = d / f"{d.name}:1.1"
            i.mkdir()
            (i / "bAlternateSetting").write_text(f" {cur_alt}\n")
    return d


def test_descriptors():
    ifs = D.parse_descriptors(uvc_blob())
    vs = [x for x in ifs if x["subcls"] == 2 and x["endpoints"]]
    got = sorted(D.iso_bytes_per_uframe(x["endpoints"][0], "480") for x in vs)
    assert got == [512, 2400, 3072], got
    with tempfile.TemporaryDirectory() as t:
        d = fake_usb_dev(Path(t), "1-1.2", "046d:08e5", 1, uvc_blob(), cur_alt=3)
        s = D.uvc_streaming(d, D.usb_info(d))
        assert len(s) == 1 and s[0]["current_alt"] == (3 if COLON_OK else None) and [a["bytes_per_uframe"] for a in s[0]["alts"]] == [512, 2400, 3072], s
        assert s[0]["alts"][-1]["mb_s"] == 24.58, s
    return {"alts": got}


def test_walk_controller():
    with tempfile.TemporaryDirectory() as t:
        base = Path(t) / "devices" / "platform" / "axi" / "ff9e0000.usb" / "fe300000.usb" / "xhci-hcd.0.auto" / "usb3" / "3-1"
        d = fake_usb_dev(base, "3-1.2", "1e45:8022", 3)
        leaf = d / ("3-1.2:1.0" if COLON_OK else "3-1.2_1.0") / "video4linux" / "video2"
        leaf.mkdir(parents=True)
        assert D.usb_dev_dir(leaf) == Path(os.path.realpath(d)), D.usb_dev_dir(leaf)
        c = D.controller_of(d)
        assert c == "USB1 (ff9e0000)", c
    return {"controller": c}


def cam(dev, idx, vidpid, bus, alts=(2400, 3072), formats=(("YUYV", 640, 480, 30), ("MJPG", 640, 480, 30))):
    role = "front" if vidpid == D.FRONT_VIDPID else ("wrist" if vidpid == D.WRIST_VIDPID else "unknown")
    return {"dev": dev, "index": idx, "vidpid": vidpid, "busnum": bus, "capture": True, "role": role, "name": "x",
            "uvc_streaming": [{"ifnum": 1, "alts": [{"alt": i + 1, "bytes_per_uframe": b} for i, b in enumerate(alts)],
                               "bulk": False, "current_alt": 0}],
            "formats": [{"fourcc": f, "desc": f, "compressed": f == "MJPG", "sizes": [{"w": w, "h": h, "fps": [fps, 15]}]}
                        for f, w, h, fps in formats]}


def test_bandwidth():
    f, w = cam("/dev/video0", 0, D.FRONT_VIDPID, 1), cam("/dev/video2", 2, D.WRIST_VIDPID, 3)
    r = D.bandwidth(f, w)
    assert r["fourcc"] == "YUYV" and not r["same_bus"], r
    w1 = cam("/dev/video2", 2, D.WRIST_VIDPID, 1)
    r = D.bandwidth(f, w1)
    assert r["same_bus"] and r["fourcc"] == "MJPG" and r["lower_bound_sum"] == 4800 and "may fit" in r["verdict"], r
    f3, w3 = cam("/dev/video0", 0, D.FRONT_VIDPID, 1, alts=(1024, 3072)), cam("/dev/video2", 2, D.WRIST_VIDPID, 1, alts=(1024, 3072))
    r = D.bandwidth(f3, w3)
    assert r["lower_bound_sum"] == 6144 and "does NOT fit" in r["verdict"], r
    assert round(D.yuyv_need()) == 2340
    return {"need": round(D.yuyv_need())}


def test_fourcc_roles():
    only_mjpg = cam("/dev/video2", 2, D.WRIST_VIDPID, 3, formats=(("MJPG", 640, 480, 30), ("YUYV", 640, 480, 10)))
    assert D.choose_fourcc(only_mjpg, "YUYV", "auto") == "MJPG"
    assert D.choose_fourcc(only_mjpg, "YUYV", "none") is None
    assert D.choose_fourcc(only_mjpg, "YUYV", "YUYV") == "YUYV"
    serials = [{"dev": "/dev/ttyACM1", "vidpid": "1a86:55d3", "serial": "5B90103067", "by_id": None},
               {"dev": "/dev/ttyACM0", "vidpid": "1a86:55d3", "serial": "5B79081154",
                "by_id": "/dev/serial/by-id/usb-1a86_USB_Single_Serial_5B79081154-if00"}]
    for s in serials:
        s["role"] = D.serial_role(s)
    assert [s["role"] for s in serials] == ["leader", "follower"]
    cams = [cam("/dev/video0", 0, D.FRONT_VIDPID, 1), only_mjpg]
    sug = D.suggest(serials, cams)
    assert sug["port"].endswith("5B79081154-if00") and sug["front"] == 0 and sug["wrist"] == 2, sug
    assert sug["fourcc"] == ["YUYV", "MJPG"] and sug["complete"], sug
    assert any("LEADER" in n for n in sug["notes"]) and any("MJPG instead" in n for n in sug["notes"]), sug["notes"]
    # unknown cameras are taken by order, with a note
    sug2 = D.suggest(serials[1:], [cam("/dev/video4", 4, "abcd:0001", 1), cam("/dev/video6", 6, "abcd:0002", 3)])
    assert sug2["front"] == 4 and sug2["wrist"] == 6 and sum("by order" in n for n in sug2["notes"]) == 2, sug2
    return {"cameras_arg": sug["cameras_arg"]}


def test_lerobot_parse():
    try:
        import draccus

        import lerobot.async_inference.robot_client  # noqa: F401  (registers the camera / robot types)
        from lerobot.async_inference.configs import RobotClientConfig
    except Exception as e:  # noqa: BLE001
        return {"skipped": f"{type(e).__name__}: {e}"}
    arg = D.cameras_arg(0, 2, ("YUYV", "MJPG"))
    args = ["--server_address=127.0.0.1:8080", "--robot.type=so101_follower", "--robot.port=/dev/ttyACM0",
            "--robot.id=my_follower", f"--robot.cameras={arg}", "--robot.max_relative_target=10", "--task=t",
            "--policy_type=smolvla", "--pretrained_name_or_path=/x", "--policy_device=cpu", "--actions_per_chunk=50",
            "--chunk_size_threshold=0.5", "--aggregate_fn_name=weighted_average", "--fps=30"]
    cfg = draccus.parse(RobotClientConfig, args=args)
    c1, c2 = cfg.robot.cameras["camera1"], cfg.robot.cameras["camera2"]
    assert (c1.index_or_path, c1.width, c1.height, int(c1.rotation), c1.fourcc, c1.fps) == (0, 640, 480, 180, "YUYV", 30), c1
    assert (c2.index_or_path, c2.width, c2.height, int(c2.rotation), c2.fourcc) == (2, 480, 640, 90, "MJPG"), c2
    return {"parsed": True}


def test_fake_tree():
    with tempfile.TemporaryDirectory() as t:
        root = Path(t)
        if not COLON_OK:
            return {"skipped": "Windows: no ':' in file names"}
        try:
            os.symlink(root, root / "probe_link", target_is_directory=True)
        except (OSError, NotImplementedError) as e:
            return {"skipped": f"no symlinks here ({type(e).__name__})"}
        sysr, dev = root / "sys", root / "dev"
        base = sysr / "devices" / "platform" / "axi" / "ff9d0000.usb" / "fe200000.usb" / "xhci-hcd.1.auto" / "usb1" / "1-1"
        acm = fake_usb_dev(base, "1-1.2", "1a86:55d3", 1, extra={"serial": "5B79081154"})
        (acm / "1-1.2:1.0" / "tty" / "ttyACM0").mkdir(parents=True)
        drv = sysr / "bus" / "usb" / "drivers" / "cdc_acm"
        drv.mkdir(parents=True)
        os.symlink(drv, acm / "1-1.2:1.0" / "driver", target_is_directory=True)
        (sysr / "class" / "tty" / "ttyACM0").mkdir(parents=True)
        os.symlink(acm / "1-1.2:1.0", sysr / "class" / "tty" / "ttyACM0" / "device", target_is_directory=True)
        dev.mkdir()
        (dev / "ttyACM0").write_text("")
        (dev / "serial" / "by-id").mkdir(parents=True)
        os.symlink(dev / "ttyACM0", dev / "serial" / "by-id" / "usb-1a86_USB_Single_Serial_5B79081154-if00")
        for name, vidpid, bus, idx, ctl in (("1-1.3", D.FRONT_VIDPID, 1, 0, base),
                                            ("3-1.1", D.WRIST_VIDPID, 3, 2,
                                             sysr / "devices" / "platform" / "axi" / "ff9e0000.usb" / "fe300000.usb" /
                                             "xhci-hcd.0.auto" / "usb3" / "3-1")):
            cd = fake_usb_dev(ctl, name, vidpid, bus, uvc_blob())
            intf = cd / f"{name}:1.0"
            intf.mkdir()
            (sysr / "class" / "video4linux" / f"video{idx}").mkdir(parents=True)
            (sysr / "class" / "video4linux" / f"video{idx}" / "name").write_text("cam\n")
            os.symlink(intf, sysr / "class" / "video4linux" / f"video{idx}" / "device", target_is_directory=True)
            (dev / f"video{idx}").write_text("")
        s = D.serial_devices(dev, sysr)
        assert len(s) == 1 and s[0]["role"] == "follower" and s[0]["driver"] == "cdc_acm" and s[0]["by_id"], s
        assert s[0]["controller"] == "USB0 (ff9d0000)", s
        c = D.cameras(dev, sysr)
        assert [x["role"] for x in c] == ["front", "wrist"] and all("query_error" in x for x in c), c
        assert c[0]["busnum"] == 1 and c[1]["busnum"] == 3, c
        # a regular file is no V4L2 node: listed with its USB data but no capture flag, so no camera is suggested
        buf = io.StringIO()
        with contextlib.redirect_stdout(buf):
            rc = D.main(["--dev-root", str(dev), "--sys-root", str(sysr), "--front", "0", "--wrist", "2"])
        out = buf.getvalue()
        assert rc == 0 and "SUGGEST port=" in out and "5B79081154-if00" in out and "front=0 wrist=2" in out, out
        assert "index_or_path: 0" in out and "index_or_path: 2" in out, out
    return {"serial": s[0]["dev"], "cameras": [x["dev"] for x in c]}


if __name__ == "__main__":
    for name, fn in [("descriptors", test_descriptors), ("walk_controller", test_walk_controller),
                     ("bandwidth", test_bandwidth), ("fourcc_roles", test_fourcc_roles),
                     ("lerobot_parse", test_lerobot_parse), ("fake_tree", test_fake_tree)]:  # fmt: skip
        print(f"{name}: {fn()}", flush=True)
    print("ALL PASS")
