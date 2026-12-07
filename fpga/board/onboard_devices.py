"""Device listing for the ONBOARD client (the SO-101 follower's serial adapter and both cameras plugged into the
KR260's USB ports, LeRobot 0.6.2's robot client running on the board against the policy server on localhost).

Read-only by default: it never opens a serial port (sysfs and /dev/serial links only) and never streams a camera
(V4L2 QUERYCAP / ENUM_FMT / ENUM_FRAMESIZES / ENUM_FRAMEINTERVALS ioctls on the capture node; the UVC alternate
settings come from the raw USB descriptors in sysfs). It prints:
  - the USB tree: the KR260 has TWO xHCI controllers (USB0 ff9d0000 and USB1 ff9e0000), each with its own
    480 Mbit/s USB2 bus behind its own Microchip hub; the SD card (the root filesystem) sits on one of them;
  - serial devices (/dev/ttyACM*, /dev/ttyUSB*): driver, USB VID:PID, serial number, bus and port,
    /dev/serial/by-id link. The follower's adapter is the CH343 1a86:55d3 serial 5B79081154
    (robot/toolkit/home.py drives my_follower.json on /dev/tty.usbmodem5B790811541); the laptop also saw a
    second CH343, 5B90103067 (the leader's);
  - cameras (/dev/video*): card name, USB VID:PID, bus and port, capture formats x sizes x fps, the UVC streaming
    interface's isochronous alternate settings (bytes per 125 us microframe) and the one in use right now (run
    it again while the client streams to see what the cameras really reserved);
  - a USB2 bandwidth check for the two cameras (same bus or not; an ESTIMATE from the descriptors, the camera
    picks its alternate setting only when it streams: --stream-test settles it);
  - the suggested LeRobot client flags, with the front C920 (046d:08e5, robot/toolkit/camera_presets.py) as
    camera1 (640x480, rotation 180) and the wrist 1e45:8022 as camera2 (480x640 out, rotation 90), as
    laptop_client.ps1 sets them, and fourcc YUYV when the cameras are on different USB2 buses, MJPG otherwise
    (per camera: the other one if a camera does not list it at 640x480@30); plus one machine-readable
    "SUGGEST port=.. front=.. wrist=.. fourcc1=.. fourcc2=.. same_bus=0|1 complete=0|1" line for a launcher.
Exit code: 0 when the follower's adapter and two cameras were found (and --stream-test passed), 2 otherwise.

Opt-in --stream-test SECS (opens the CAMERAS, never the serial port): both cameras through LeRobot's own
OpenCVCamera with the suggested (or --front/--wrist/--fourcc) settings, for SECS seconds: delivered fps, the
largest gap between frames, the CPU time per frame of each camera thread (OpenCV's V4L2 dequeue + YUYV->BGR or
MJPG decode, then LeRobot's BGR->RGB + rotate; time.thread_time inside the read thread), the client process's CPU
and the whole board's (/proc/stat, includes the kernel's uvcvideo copy work); --snap-dir writes one JPEG per
camera to check front vs wrist. Only while no FPGA test runs: camera load inflates the FPGA time.

    /home/ubuntu/lerobot-venv/bin/python fpga/board/onboard_devices.py [--json out.json] [--raw]
        [--stream-test 10 [--fourcc auto|YUYV|MJPG|none] [--front N] [--wrist N] [--snap-dir DIR]]
"""

from __future__ import annotations

import argparse
import json
import os
import re
import struct
import sys
import time
from pathlib import Path

FOLLOWER = {"vidpid": "1a86:55d3", "serial": "5B79081154"}  # robot/toolkit/home.py (my_follower.json's port)
LEADER_SERIALS = {"5B90103067"}  # the laptop's other CH343 (setupapi log); not the follower
FRONT_VIDPID = "046d:08e5"  # Logitech C920 PRO (robot/toolkit/camera_presets.py "front")
WRIST_VIDPID = "1e45:8022"  # wrist camera (robot/toolkit/camera_presets.py "wrist")
CAP_W, CAP_H, FPS = 640, 480, 30  # both cameras capture 640x480 (the wrist one is rotated to 480x640 after)
CAMS_LAPTOP = {"camera1": dict(width=640, height=480, rotation=180), "camera2": dict(width=480, height=640, rotation=90)}
CONTROLLERS = {"ff9d0000.usb": "USB0", "ff9e0000.usb": "USB1"}  # Zynq UltraScale+ PS USB controllers

# USB 2.0 spec 5.6.4: periodic (isochronous + interrupt) transfers get at most 80% of a 125 us microframe:
# 0.8 * 7500 bytes of bus time = 6000, before per-packet overhead
USB2_PERIODIC_BYTES = 6000
UVC_HEADER_BYTES = 12  # largest UVC payload header (one per packet; up to 3 packets per microframe)

# V4L2 (linux/videodev2.h, 64-bit layouts)
VIDIOC_QUERYCAP = 0x80685600  # _IOR('V', 0, struct v4l2_capability)        104 bytes
VIDIOC_ENUM_FMT = 0xC0405602  # _IOWR('V', 2, struct v4l2_fmtdesc)           64 bytes
VIDIOC_ENUM_FRAMESIZES = 0xC02C564A  # _IOWR('V', 74, struct v4l2_frmsizeenum)  44 bytes
VIDIOC_ENUM_FRAMEINTERVALS = 0xC034564B  # _IOWR('V', 75, struct v4l2_frmivalenum)  52 bytes
V4L2_BUF_TYPE_VIDEO_CAPTURE = 1
V4L2_CAP_VIDEO_CAPTURE = 0x00000001
V4L2_CAP_META_CAPTURE = 0x00800000
V4L2_CAP_DEVICE_CAPS = 0x80000000
V4L2_FMT_FLAG_COMPRESSED = 0x0001


def read(p: Path) -> str | None:
    try:
        return p.read_text(errors="replace").strip()
    except OSError:
        return None


def fourcc_str(v: int) -> str:
    return "".join(chr((v >> (8 * i)) & 0xFF) for i in range(4))


def fourcc_int(s: str) -> int:
    b = s.encode("ascii")
    return b[0] | (b[1] << 8) | (b[2] << 16) | (b[3] << 24)


# ---------------------------------------------------------------- USB (sysfs only, nothing is opened)
def usb_dev_dir(p: Path) -> Path | None:
    """The USB device directory (the first ancestor with idVendor) of a resolved sysfs path."""
    p = Path(os.path.realpath(p))
    for q in (p, *p.parents):
        if (q / "idVendor").is_file() and (q / "busnum").is_file():
            return q
    return None


def controller_of(devdir: Path) -> str:
    parts = Path(os.path.realpath(devdir)).parts
    for part in parts:
        if part in CONTROLLERS:
            return f"{CONTROLLERS[part]} ({part.split('.')[0]})"
    for part in parts:
        if re.fullmatch(r"xhci-hcd\.\d+\.auto", part):
            return part
    return "unknown"


def usb_info(devdir: Path) -> dict:
    g = lambda n: read(devdir / n)  # noqa: E731
    return {"sysname": devdir.name, "vidpid": f"{g('idVendor')}:{g('idProduct')}", "manufacturer": g("manufacturer"),
            "product": g("product"), "serial": g("serial"), "busnum": int(g("busnum") or -1),
            "devpath": g("devpath"), "speed_mbit": g("speed"), "usb_version": g("version"),
            "controller": controller_of(devdir)}


def parse_descriptors(blob: bytes) -> list[dict]:
    """Interfaces (one entry per alternate setting) with their endpoints, from sysfs `descriptors` (the device
    descriptor followed by every configuration's raw descriptors)."""
    out: list[dict] = []
    cfg, cur, i = None, None, 0
    while i + 2 <= len(blob):
        ln, typ = blob[i], blob[i + 1]
        if ln < 2 or i + ln > len(blob):
            break
        d = blob[i:i + ln]
        if typ == 2 and ln >= 6:  # configuration
            cfg = d[5]
        elif typ == 4 and ln >= 9:  # interface
            cur = {"config": cfg, "ifnum": d[2], "alt": d[3], "cls": d[5], "subcls": d[6], "endpoints": []}
            out.append(cur)
        elif typ == 5 and ln >= 7 and cur is not None:  # endpoint
            wmax = d[4] | (d[5] << 8)
            cur["endpoints"].append({"addr": d[2], "xfer": ("control", "iso", "bulk", "interrupt")[d[3] & 3],
                                     "maxp": wmax & 0x7FF, "mult": ((wmax >> 11) & 3) + 1, "interval": d[6],
                                     "ss_bytes": None})
        elif typ == 0x30 and ln >= 6 and cur is not None and cur["endpoints"]:  # SuperSpeed endpoint companion
            cur["endpoints"][-1]["ss_bytes"] = d[4] | (d[5] << 8)
        i += ln
    return out


def iso_bytes_per_uframe(ep: dict, speed_mbit: str | None) -> float:
    """Bytes the endpoint may move per 125 us microframe (high speed) or its equivalent."""
    if speed_mbit in ("5000", "10000", "20000") and ep.get("ss_bytes") is not None:
        per = ep["ss_bytes"]
        return per / (2 ** (max(ep["interval"], 1) - 1))
    if speed_mbit == "12":  # full speed: per 1 ms frame
        return ep["maxp"] / 8.0
    return ep["maxp"] * ep["mult"] / (2 ** (max(ep["interval"], 1) - 1))


def uvc_streaming(devdir: Path, info: dict) -> list[dict]:
    """UVC VideoStreaming interfaces: their iso IN alternate settings (bytes per microframe, MB/s) and the
    alternate setting in use now (0 = not streaming)."""
    try:
        blob = (devdir / "descriptors").read_bytes()
    except OSError:
        return []
    active_cfg = read(devdir / "bConfigurationValue")
    ifs = [x for x in parse_descriptors(blob) if x["cls"] == 0x0E and x["subcls"] == 2
           and (active_cfg is None or str(x["config"]) == active_cfg)]
    res: dict[int, dict] = {}
    for x in ifs:
        e = res.setdefault(x["ifnum"], {"ifnum": x["ifnum"], "alts": [], "bulk": False, "current_alt": None})
        for ep in x["endpoints"]:
            if ep["addr"] & 0x80 and ep["xfer"] == "iso":
                b = iso_bytes_per_uframe(ep, info["speed_mbit"])
                e["alts"].append({"alt": x["alt"], "bytes_per_uframe": b, "mb_s": round(b * 8000 / 1e6, 2)})
            elif ep["addr"] & 0x80 and ep["xfer"] == "bulk":
                e["bulk"] = True
    for e in res.values():  # interface directories are children of the device directory: 1-1.2/1-1.2:1.1
        cur = read(devdir / f"{devdir.name}:{active_cfg}.{e['ifnum']}" / "bAlternateSetting")
        e["current_alt"] = int(cur) if cur and cur.isdigit() else None
        e["alts"].sort(key=lambda a: a["bytes_per_uframe"])
    return list(res.values())


def links(dirpath: Path) -> dict[str, str]:
    """realpath(target) -> link path for every link in dirpath (/dev/serial/by-id, /dev/v4l/by-path, ...)."""
    out = {}
    try:
        for p in sorted(dirpath.iterdir()):
            out.setdefault(os.path.realpath(p), str(p))
    except OSError:
        pass
    return out


def rootfs_usb(sys_root: Path) -> str | None:
    """sysname of the USB device holding the root filesystem (the KR260's SD card reader), if it is on USB."""
    try:
        for line in Path("/proc/mounts").read_text().splitlines():
            dev, mnt = line.split()[:2]
            if mnt == "/" and dev.startswith("/dev/"):
                d = usb_dev_dir(sys_root / "class" / "block" / Path(dev).name)
                return d.name if d else None
    except OSError:
        pass
    return None


def usb_tree(sys_root: Path) -> list[dict]:
    out = []
    base = sys_root / "bus" / "usb" / "devices"
    try:
        names = [p.name for p in base.iterdir() if re.fullmatch(r"usb\d+|\d+-[\d.]+", p.name)]
    except OSError:
        return out
    key = lambda n: (int(re.findall(r"\d+", n)[0]), [] if n.startswith("usb") else [int(x) for x in n.split("-")[1].split(".")])  # noqa: E731
    for n in sorted(names, key=key):
        d = base / n
        info = usb_info(d)
        info["maxchild"] = read(d / "maxchild")
        info["depth"] = 0 if n.startswith("usb") else len(n.split("-")[1].split("."))
        out.append(info)
    return out


# ---------------------------------------------------------------- serial devices (never opened)
def serial_devices(dev_root: Path, sys_root: Path) -> list[dict]:
    by_id, by_path = links(dev_root / "serial" / "by-id"), links(dev_root / "serial" / "by-path")
    out = []
    for dev in sorted(list(dev_root.glob("ttyACM*")) + list(dev_root.glob("ttyUSB*"))):
        cls = sys_root / "class" / "tty" / dev.name
        drv = os.path.basename(os.path.realpath(cls / "device" / "driver")) if (cls / "device" / "driver").exists() else None
        d = usb_dev_dir(cls / "device")
        e = {"dev": str(dev), "driver": drv, "by_id": by_id.get(os.path.realpath(dev)),
             "by_path": by_path.get(os.path.realpath(dev))}
        if d is not None:
            e.update(usb_info(d))
        e["role"] = serial_role(e)
        out.append(e)
    return out


def serial_role(e: dict) -> str:
    if e.get("vidpid") == FOLLOWER["vidpid"] and e.get("serial") == FOLLOWER["serial"]:
        return "follower"
    if e.get("serial") in LEADER_SERIALS:
        return "leader"
    return "unknown"


# ---------------------------------------------------------------- V4L2 cameras (queries, never streamed)
def v4l2_query(path: str) -> dict:
    import fcntl

    fd = os.open(path, os.O_RDWR | os.O_NONBLOCK)
    try:
        buf = bytearray(104)
        fcntl.ioctl(fd, VIDIOC_QUERYCAP, buf, True)
        cstr = lambda b: bytes(b).split(b"\0", 1)[0].decode(errors="replace")  # noqa: E731
        caps, dcaps = struct.unpack_from("<II", buf, 84)
        eff = dcaps if caps & V4L2_CAP_DEVICE_CAPS else caps
        q = {"driver": cstr(buf[0:16]), "card": cstr(buf[16:48]), "bus_info": cstr(buf[48:80]),
             "capture": bool(eff & V4L2_CAP_VIDEO_CAPTURE), "meta": bool(eff & V4L2_CAP_META_CAPTURE), "formats": []}
        if not q["capture"]:
            return q
        for fi in range(64):
            b = bytearray(struct.pack("<III32sII3I", fi, V4L2_BUF_TYPE_VIDEO_CAPTURE, 0, b"", 0, 0, 0, 0, 0))
            try:
                fcntl.ioctl(fd, VIDIOC_ENUM_FMT, b, True)
            except OSError:
                break
            _, _, flags, desc, pix, _ = struct.unpack_from("<III32sII", b)
            f = {"fourcc": fourcc_str(pix), "desc": cstr(desc), "compressed": bool(flags & V4L2_FMT_FLAG_COMPRESSED),
                 "sizes": []}
            for si in range(64):
                s = bytearray(struct.pack("<III6I2I", si, pix, 0, *([0] * 8)))
                try:
                    fcntl.ioctl(fd, VIDIOC_ENUM_FRAMESIZES, s, True)
                except OSError:
                    break
                typ = struct.unpack_from("<I", s, 8)[0]
                if typ != 1:  # continuous / stepwise: report the range once
                    mw, xw, _, mh, xh, _ = struct.unpack_from("<6I", s, 12)
                    f["sizes"].append({"w": xw, "h": xh, "range": [mw, xw, mh, xh], "fps": []})
                    break
                w, h = struct.unpack_from("<II", s, 12)
                fps = []
                for ii in range(32):
                    v = bytearray(struct.pack("<IIIII6I2I", ii, pix, w, h, 0, *([0] * 8)))
                    try:
                        fcntl.ioctl(fd, VIDIOC_ENUM_FRAMEINTERVALS, v, True)
                    except OSError:
                        break
                    if struct.unpack_from("<I", v, 16)[0] != 1:
                        mn, md, xn, xd = struct.unpack_from("<4I", v, 20)
                        fps += [round(md / mn, 2) if mn else 0, round(xd / xn, 2) if xn else 0]
                        break
                    num, den = struct.unpack_from("<II", v, 20)
                    fps.append(round(den / num, 2) if num else 0)
                f["sizes"].append({"w": w, "h": h, "fps": fps})
            q["formats"].append(f)
        return q
    finally:
        os.close(fd)


def has_mode(cam: dict, fourcc: str, w: int = CAP_W, h: int = CAP_H, fps: int = FPS) -> bool:
    for f in cam.get("formats", []):
        if f["fourcc"] != fourcc:
            continue
        for s in f["sizes"]:
            if "range" in s:
                mw, xw, mh, xh = s["range"]
                if mw <= w <= xw and mh <= h <= xh:
                    return True
            elif s["w"] == w and s["h"] == h and any(abs(x - fps) < 0.5 for x in s["fps"]):
                return True
    return False


def cameras(dev_root: Path, sys_root: Path) -> list[dict]:
    by_id, by_path = links(dev_root / "v4l" / "by-id"), links(dev_root / "v4l" / "by-path")
    out = []
    vids = sorted(dev_root.glob("video*"), key=lambda p: int(re.sub(r"\D", "", p.name) or 0))
    for dev in vids:
        cls = sys_root / "class" / "video4linux" / dev.name
        e = {"dev": str(dev), "index": int(re.sub(r"\D", "", dev.name) or 0), "name": read(cls / "name"),
             "by_id": by_id.get(os.path.realpath(dev)), "by_path": by_path.get(os.path.realpath(dev))}
        d = usb_dev_dir(cls / "device")
        if d is not None:
            e.update(usb_info(d))
            e["uvc_streaming"] = uvc_streaming(d, e)
        try:
            e.update(v4l2_query(str(dev)))
        except (OSError, ImportError) as ex:
            e["query_error"] = f"{type(ex).__name__}: {ex}"
        e["role"] = "front" if e.get("vidpid") == FRONT_VIDPID or "C920" in (e.get("name") or "") else (
            "wrist" if e.get("vidpid") == WRIST_VIDPID else "unknown")
        out.append(e)
    return out


# ---------------------------------------------------------------- bandwidth estimate + suggestion
def yuyv_need(w: int = CAP_W, h: int = CAP_H, fps: int = FPS) -> float:
    """Bytes per microframe a YUYV stream needs: image data + one UVC header per packet (3 packets, estimate)."""
    return w * h * 2 * fps / 8000 + 3 * UVC_HEADER_BYTES


def smallest_alt(cam: dict, need: float) -> float | None:
    for s in cam.get("uvc_streaming", []):
        for a in s["alts"]:
            if a["bytes_per_uframe"] >= need:
                return a["bytes_per_uframe"]
    return None


def bandwidth(front: dict | None, wrist: dict | None) -> dict:
    need = yuyv_need()
    r = {"yuyv_need_bytes_per_uframe": round(need), "usb2_periodic_budget": USB2_PERIODIC_BYTES}
    if not (front and wrist):
        r["verdict"] = "unknown: two cameras not found"
        return r
    r["same_bus"] = front.get("busnum") == wrist.get("busnum")
    r["buses"] = [front.get("busnum"), wrist.get("busnum")]
    lo = [smallest_alt(c, need) for c in (front, wrist)]
    r["smallest_yuyv_alt"] = lo
    if not r["same_bus"]:
        r["verdict"] = ("separate USB2 buses: each camera has its own 480 Mbit/s bus (and its own isochronous budget);"
                        " YUYV 640x480@30 needs ~%d B/microframe of %d (estimate)" % (need, USB2_PERIODIC_BYTES))
        r["fourcc"] = "YUYV"
    elif None in lo:
        r["verdict"] = "same USB2 bus; a camera has no isochronous alternate setting >= the YUYV need (bulk or unknown): run --stream-test"
        r["fourcc"] = "MJPG"
    else:
        tot = sum(lo)
        r["lower_bound_sum"] = tot
        r["verdict"] = (("same USB2 bus: YUYV x2 reserves >= %d B/microframe > %d: does NOT fit (estimate); use MJPG"
                         " or move one camera to the other controller's ports") % (tot, USB2_PERIODIC_BYTES)
                        if tot > USB2_PERIODIC_BYTES else
                        ("same USB2 bus: YUYV x2 reserves >= %d of %d B/microframe: may fit, the cameras pick their alt"
                         " settings when they stream (run --stream-test); MJPG suggested") % (tot, USB2_PERIODIC_BYTES))
        r["fourcc"] = "MJPG"
    return r


def pick(cams: list[dict], role: str, taken: set) -> dict | None:
    cap = [c for c in cams if c.get("capture") and c["dev"] not in taken]
    for c in cap:
        if c["role"] == role:
            return c
    unknown = [c for c in cap if c["role"] == "unknown"]
    return unknown[0] if unknown else None


def choose_fourcc(c: dict | None, preferred: str | None, override: str | None) -> str | None:
    """Per camera: --fourcc if given; else the bandwidth check's preference if the camera lists it at
    640x480@30, else the other of YUYV / MJPG if listed, else the preference (a NOTE says it is not listed)."""
    if override == "none":
        return None
    if override in ("YUYV", "MJPG"):
        return override
    if c is None or not c.get("formats") or preferred is None or has_mode(c, preferred):
        return preferred
    other = "MJPG" if preferred == "YUYV" else "YUYV"
    return other if has_mode(c, other) else preferred


def cameras_arg(front: int | None, wrist: int | None, fourccs: tuple) -> str | None:
    spec = []
    for key, idx, fcc in (("camera1", front, fourccs[0]), ("camera2", wrist, fourccs[1])):
        if idx is None:
            continue
        o = CAMS_LAPTOP[key]
        fields = ["type: opencv", f"index_or_path: {idx}", f"width: {o['width']}", f"height: {o['height']}",
                  f"fps: {FPS}", f"rotation: {o['rotation']}", "warmup_s: 3"]
        if fcc:
            fields.append(f"fourcc: {fcc}")
        spec.append(f"{key}: {{{', '.join(fields)}}}")
    return "{ " + ", ".join(spec) + "}" if spec else None


def suggest(serials: list[dict], cams: list[dict], fourcc_override: str | None = None) -> dict:
    fol = [s for s in serials if s["role"] == "follower"]
    unk = [s for s in serials if s["role"] == "unknown"]
    notes = []
    port = None
    if fol:
        port = fol[0]["by_id"] or fol[0]["dev"]
    elif len(unk) == 1:
        port = unk[0]["by_id"] or unk[0]["dev"]
        notes.append(f"the serial device {unk[0]['dev']} ({unk[0].get('vidpid')} serial {unk[0].get('serial')}) is"
                     f" not the known follower adapter ({FOLLOWER['vidpid']} serial {FOLLOWER['serial']}): check it is the follower")
    elif unk:
        notes.append("several unknown serial devices: unplug all but the follower's adapter")
    if any(s["role"] == "leader" for s in serials):
        notes.append("the LEADER's adapter (serial 5B90103067) is plugged in: it is not used by this run")
    front = pick(cams, "front", set())
    wrist = pick(cams, "wrist", {front["dev"]} if front else set())
    for c, r in ((front, "front"), (wrist, "wrist")):
        if c is not None and c["role"] != r:
            notes.append(f"{c['dev']} ({c.get('vidpid')} {c.get('name')}) taken as the {r} camera by order: check with --stream-test --snap-dir")
    bw = bandwidth(front, wrist)
    fourccs = tuple(choose_fourcc(c, bw.get("fourcc"), fourcc_override) for c in (front, wrist))
    for c, fcc in zip((front, wrist), fourccs):
        if c is not None and fcc and c.get("formats") and not has_mode(c, fcc):
            notes.append(f"{c['dev']} does not list {fcc} {CAP_W}x{CAP_H}@{FPS}: see its formats above")
        elif c is not None and fcc and fcc != bw.get("fourcc") and fourcc_override in (None, "auto"):
            notes.append(f"{c['dev']} has no {bw.get('fourcc')} {CAP_W}x{CAP_H}@{FPS}: {fcc} instead")
    fi, wi = (front["index"] if front else None), (wrist["index"] if wrist else None)
    return {"port": port, "front": fi, "wrist": wi,
            "front_by_path": front.get("by_path") if front else None, "wrist_by_path": wrist.get("by_path") if wrist else None,
            "fourcc": list(fourccs), "cameras_arg": cameras_arg(fi, wi, fourccs), "bandwidth": bw,
            "notes": notes, "complete": bool(port and front and wrist)}


# ---------------------------------------------------------------- opt-in stream test (cameras only)
def cpu_stat() -> tuple[float, float]:
    f = Path("/proc/stat").read_text().splitlines()[0].split()[1:]
    v = [float(x) for x in f]
    idle = v[3] + (v[4] if len(v) > 4 else 0)
    return sum(v), idle


def stream_test(sug: dict, secs: float, snap_dir: str | None) -> bool:
    import cv2
    from lerobot.cameras.opencv import OpenCVCamera, OpenCVCameraConfig

    hz = os.sysconf("SC_CLK_TCK")
    ok = True
    cams, stats = {}, {}
    for key, idx, fcc in (("camera1", sug["front"], sug["fourcc"][0]), ("camera2", sug["wrist"], sug["fourcc"][1])):
        if idx is None:
            continue
        o = CAMS_LAPTOP[key]
        cfg = OpenCVCameraConfig(index_or_path=idx, width=o["width"], height=o["height"], fps=FPS,
                                 rotation=o["rotation"], warmup_s=1, fourcc=fcc)
        cam = OpenCVCamera(cfg)
        st = {"n": 0, "hw_cpu": 0.0, "post_cpu": 0.0, "t": [], "measure": False}
        hw, post = cam._read_from_hardware, cam._postprocess_image

        def hw_wrap(hw=hw, st=st):
            t0 = time.thread_time()
            r = hw()
            if st["measure"]:
                st["hw_cpu"] += time.thread_time() - t0
            return r

        def post_wrap(img, post=post, st=st):
            t0 = time.thread_time()
            r = post(img)
            if st["measure"]:
                st["post_cpu"] += time.thread_time() - t0
                st["n"] += 1
                st["t"].append(time.perf_counter())
            return r

        cam._read_from_hardware, cam._postprocess_image = hw_wrap, post_wrap
        try:
            cam.connect()
        except Exception as ex:  # noqa: BLE001
            ok = False
            print(f"stream FAIL {key} /dev/video{idx} fourcc={fcc}: {type(ex).__name__}: {ex}"
                  " (two cameras on one USB2 bus give 'No space left on device' at VIDIOC_STREAMON: try --fourcc MJPG"
                  " or the other controller's ports)", flush=True)
            continue
        cams[key], stats[key] = cam, st
    try:
        if cams:
            for st in stats.values():
                st["measure"] = True
            c0, i0, t0, p0 = *cpu_stat(), time.perf_counter(), os.times()
            time.sleep(secs)
            c1, i1, t1, p1 = *cpu_stat(), time.perf_counter(), os.times()
            for st in stats.values():
                st["measure"] = False
            wall = t1 - t0
            busy = ((c1 - c0) - (i1 - i0)) / hz
            for key, st in stats.items():
                n = max(st["n"], 1)
                gaps = [1e3 * (b - a) for a, b in zip(st["t"], st["t"][1:])]
                fps = st["n"] / wall
                print(f"stream {key}: {st['n']} frames in {wall:.1f} s = {fps:.2f} fps, max gap {max(gaps) if gaps else 0:.1f} ms,"
                      f" CPU/frame: V4L2+convert {1e3 * st['hw_cpu'] / n:.2f} ms, BGR->RGB+rotate {1e3 * st['post_cpu'] / n:.2f} ms"
                      f" -> {100 * (st['hw_cpu'] + st['post_cpu']) / wall:.1f}% of one core", flush=True)
                if fps < FPS - 1.5:
                    ok = False
                    print(f"stream WARN {key}: below {FPS} fps", flush=True)
            proc = (p1.user - p0.user) + (p1.system - p0.system)
            print(f"stream CPU: this process {100 * proc / wall:.1f}% of one core; whole board {100 * busy / wall:.1f}% of one"
                  f" core ({os.cpu_count()} cores; includes the kernel's uvcvideo work and anything else running)", flush=True)
            if snap_dir:
                Path(snap_dir).mkdir(parents=True, exist_ok=True)
                for key, cam in cams.items():
                    img = cam.read_latest()
                    p = Path(snap_dir) / f"{key}.jpg"
                    cv2.imwrite(str(p), cv2.cvtColor(img, cv2.COLOR_RGB2BGR))
                    print(f"stream snapshot {key} -> {p} ({img.shape[1]}x{img.shape[0]})", flush=True)
    finally:
        for cam in cams.values():
            try:
                cam.disconnect()
            except Exception:  # noqa: BLE001
                pass
    return ok and len(cams) == 2


# ---------------------------------------------------------------- printing
def fmt_formats(c: dict) -> list[str]:
    out = []
    for f in c.get("formats", []):
        sizes = []
        for s in f["sizes"]:
            fps = "/".join(f"{x:g}" for x in sorted(set(s["fps"]), reverse=True)) if s["fps"] else "?"
            sizes.append(f"{s['w']}x{s['h']}@{fps}" + (" (range)" if "range" in s else ""))
        out.append(f"      {f['fourcc']} ({f['desc']}{', compressed' if f['compressed'] else ''}): {', '.join(sizes)}")
    return out


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--dev-root", default="/dev")
    ap.add_argument("--sys-root", default="/sys")
    ap.add_argument("--json", help="also write everything as JSON here")
    ap.add_argument("--raw", action="store_true", help="also print v4l2-ctl --list-formats-ext per capture node")
    ap.add_argument("--stream-test", type=float, default=0, metavar="SECS",
                    help="open both cameras (LeRobot OpenCVCamera) for SECS s: fps, CPU per frame (never the serial port)")
    ap.add_argument("--fourcc", default="auto", choices=["auto", "YUYV", "MJPG", "none"])
    ap.add_argument("--front", type=int, help="front camera index (default: the C920 found)")
    ap.add_argument("--wrist", type=int, help="wrist camera index (default: the 1e45:8022 found)")
    ap.add_argument("--snap-dir", help="--stream-test: one JPEG per camera here")
    a = ap.parse_args(argv)
    dev, sysr = Path(a.dev_root), Path(a.sys_root)

    root_usb = rootfs_usb(sysr)
    tree = usb_tree(sysr)
    print("USB tree (bus-port: VID:PID speed product):")
    for u in tree:
        mark = "   <- SD card = root filesystem" if u["sysname"] == root_usb else ""
        kids = f", {u['maxchild']} ports" if u.get("maxchild") not in (None, "0") else ""
        print(f"  {'  ' * u['depth']}{u['sysname']:10s} {u['vidpid']} {u['speed_mbit']}M {u['product']}"
              f" [{u['controller']}{kids}]{mark}")
    print("  (each controller has its own USB2 bus; USB2 devices on different controllers do not share bandwidth)")

    serials = serial_devices(dev, sysr)
    print(f"serial devices ({len(serials)}; listed from sysfs, none opened):")
    for s in serials:
        print(f"  {s['dev']}: {s.get('vidpid')} {s.get('product')} serial {s.get('serial')} driver {s['driver']}"
              f" bus {s.get('busnum')} port {s.get('sysname')} [{s.get('controller')}] role={s['role']}")
        if s["by_id"]:
            print(f"      {s['by_id']}")
    if not serials:
        print("  none (/dev/ttyACM*, /dev/ttyUSB*): the follower's CH343 shows up as /dev/ttyACM0 (cdc_acm)")

    cams = cameras(dev, sysr)
    print(f"V4L2 devices ({len(cams)}; queried, not streamed):")
    for c in cams:
        kind = "capture" if c.get("capture") else ("metadata" if c.get("meta") else "other")
        print(f"  {c['dev']}: {c.get('name')} {c.get('vidpid')} {kind} bus {c.get('busnum')} port {c.get('sysname')}"
              f" [{c.get('controller')}] role={c['role']}")
        if c.get("query_error"):
            print(f"      query error: {c['query_error']}")
        if c.get("capture"):
            print("\n".join(fmt_formats(c)))
            for s in c.get("uvc_streaming", []):
                alts = ", ".join(f"{a['alt']}:{a['bytes_per_uframe']:g}" for a in s["alts"])
                print(f"      UVC streaming interface {s['ifnum']}: iso alt:bytes/microframe {alts or 'none'}"
                      f"{' (bulk endpoint)' if s['bulk'] else ''}; alt in use now {s['current_alt']}")
            if c.get("by_path"):
                print(f"      {c['by_path']}")
        if a.raw and c.get("capture"):
            os.system(f"v4l2-ctl -d {c['dev']} --list-formats-ext 2>&1 | sed 's/^/      | /'")
    if not cams:
        print("  none (/dev/video*): uvcvideo is built into this kernel, cameras appear when plugged in")

    sug = suggest(serials, cams, a.fourcc)
    if a.front is not None:
        sug["front"] = a.front
    if a.wrist is not None:
        sug["wrist"] = a.wrist
    if a.front is not None or a.wrist is not None:
        sug["complete"] = bool(sug["port"] and sug["front"] is not None and sug["wrist"] is not None)
        sug["cameras_arg"] = cameras_arg(sug["front"], sug["wrist"], tuple(sug["fourcc"]))
    bw = sug["bandwidth"]
    print(f"USB2 bandwidth: {bw['verdict']}")
    for n in sug["notes"]:
        print(f"NOTE {n}")
    print("suggested LeRobot client flags (on the board):")
    print(f"  --robot.type=so101_follower --robot.port={sug['port'] or 'UNKNOWN'} --robot.id=my_follower"
          f" --robot.max_relative_target=10 --fps=30")
    if sug["cameras_arg"]:
        print(f'  --robot.cameras="{sug["cameras_arg"]}"')
    if sug["front_by_path"] or sug["wrist_by_path"]:
        print("  (stable names across replugs: index_or_path: <by-path link> with backend: 200 (V4L2); OpenCV tries"
              " FFMPEG first for a path under backend ANY)")
    f1, f2 = (x or "none" for x in sug["fourcc"])
    print(f"SUGGEST port={sug['port'] or ''} front={'' if sug['front'] is None else sug['front']}"
          f" wrist={'' if sug['wrist'] is None else sug['wrist']} fourcc1={f1} fourcc2={f2}"
          f" same_bus={int(bool(bw.get('same_bus')))} complete={int(sug['complete'])}")

    ok = sug["complete"]
    if a.stream_test > 0:
        ok = stream_test(sug, a.stream_test, a.snap_dir) and ok
    if a.json:
        Path(a.json).write_text(json.dumps({"usb_tree": tree, "rootfs_usb": root_usb, "serial": serials,
                                            "cameras": cams, "suggest": sug}, indent=1, default=str))
    return 0 if ok else 2


if __name__ == "__main__":
    sys.exit(main())
