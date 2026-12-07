"""The pick-and-place SmolVLA on the KR260 FPGA, from the laptop, through the board's Jupyter (root kernel).

    # LeRobot venv on the laptop (torch, lerobot[smolvla], websockets); repo root
    python fpga/board/deploy_smolvla.py --setup           # once: Python 3.12 + LeRobot on the board, SSH key
    python fpga/board/deploy_smolvla.py --bit fpga/hls/build/float_tp4.bit --clock-mhz 250 \
        --model build/ckpt/smolvla-9604/smolvla-so101_medicine_bottle_pickplace-9604 \
        --batches build/ckpt/smolvla-9604/batches [--serve]   # push, engine check, selftest, serve
    # int16 engine (bitstream float_tp?_int16.bit from float_top built with -DFSTREAM_ARITH=16):
    python fpga/board/deploy_smolvla.py --arith int16 --bit <dir>/float_tp4_int16.bit --clock-mhz 250
        --model <256-px checkpoint -12392 dir> --batches <its frame_*.pt dir>   (one command line)
    # command-list float_top (fpga/kernels/CONTRACT.md; fpga/board/cmdlist.py), -12392, two in flight:
    python fpga/board/deploy_smolvla.py --path list --bit <dir>/<list-mode>.bit --clock-mhz 250 \
        --model <-12392 dir> --batches <its frame_*.pt dir> [--arm-fp32] [--inflight 2] [--serve]
        [--schedule jit]   # server-side just-in-time pipelining (jit_schedule.py; default pop = LeRobot's)
        [--fast-host]      # less ARM time per chunk, same actions (fast_host.py; laptop_client.ps1 -FastHost)

What it does on the board (docs/run-smolvla-on-kr260.md §1–3). Uploads land in the Jupyter root
(/root/jupyter_notebooks/<remote>/) and are mirrored to /home/<user>/smolvla/, owned by <user>, because the
policy server must run as that user while PYNQ needs root:
  push      fpga/ code, the bitstream (.bit + .hwh), the checkpoint, the replay batches, engine test cases
            (build/stream/float, or build/stream/int16 with --arith int16: make -C fpga/hls test-int16)
  engine    fpga/board/check_engine.py with the bitstream (root): every case PASS + weight bandwidth
  servers   engine_server.py (PYNQ's Python, root) in the background, socket handed to <user>;
            serve_policy_fpga.py --selftest as <user> (3.12 venv): max |chunk - PyTorch|, seconds per chunk
  serve     with --serve: serve_policy_fpga.py --port 8080 as <user> in the background (left running); then
            run fpga/board/laptop_client.ps1 on the laptop (SSH tunnel + robot client, guide §4)
Logs: /home/<user>/smolvla/logs/ on the board; selftest rows in build/deploy/<name>/board_selftest.json.

--path call (default) is the shipped per-call bitstream. --path list is the command-list float_top, which
answers every per-call start with ST_NO_LEGACY, so none of the per-call steps apply:
  push      the same, plus the contract, the list builder and the golden executor with the kernels'
            emulators (no per-call engine cases)
  overlay   load_overlay.py --clock-mhz C (PYNQ, root): C defaults to 250 MHz on this path (if timing did not
            close there, pass the lower divider step the bitstream met, e.g. 214.29 or 187.5 for a 1500 MHz
            PLL; the frequency is read back and logged at every step)
  engine    check_engine.py --list-check --clock-mhz C (LeRobot venv, root): the PL clock read back, the
            probe (refuses the per-call bitstream), one short known list (QUANT_X + GEMM + LayerNorm + END)
            through the IP, every output byte against the golden executor
  selftest  serve_policy_fpga.py --path list --selftest (root, FPGA in-process): each frame against the
            PyTorch reference, then the frames --inflight at a time (bit-equal, arenas overlapping)
  serve     serve_policy_fpga.py --path list --inflight K --port 8080 (--schedule jit: also in the selftest,
            which then replays the frames through the scheduler too: bit-equal, one list at a time)
"""

import argparse
import json
import re
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "fpga" / "board"))
import jb  # noqa: E402

CODE = [
    "fpga/board/runtime.py",
    "fpga/board/engine_server.py",
    "fpga/board/serve_policy_fpga.py",
    "fpga/board/check_engine.py",
    "fpga/board/run_smolvla.py",
    "fpga/board/load_overlay.py",
    "fpga/board/xrtmem.py",
    "fpga/board/profile_engine.py",
    "fpga/board/profile_arm.py",
    "fpga/board/setup_board.sh",
    "fpga/hls/pack_float.py",
    # the command-list path (cmdlist.py: --path list) and what it imports from the contract and the builder
    "fpga/board/cmdlist.py",
    "fpga/board/test_cmdlist.py",
    "fpga/board/jit_schedule.py",  # --schedule jit (serve_policy_fpga.py)
    "fpga/board/test_jit_schedule.py",
    "fpga/board/fast_host.py",  # --fast-host (serve_policy_fpga.py)
    "fpga/board/test_fast_host.py",
    "fpga/kernels/contract.h",
    "fpga/kernels/contract.py",
    "fpga/kernels/contract_plan.py",
    "fpga/kernels/sequencer/build_smolvla.py",
    "fpga/kernels/sequencer/exec_ref.py",
    "fpga/kernels/rope/rope_emu.py",
    # the golden executor's kernel emulators (fe="kernels": check_engine.py --list-check)
    "fpga/kernels/norm_residual/nr_emul.py",
    "fpga/kernels/gelu_silu/gs_emu.py",
    "fpga/kernels/gelu_silu/gs_tables.py",
    "fpga/kernels/softmax/smx_emu.py",
]
LIST_CLOCK_MHZ = 250.0  # --path list default PL clock (the target; a lower divider step if timing misses it)
CKPT = ["config.json", "model.safetensors", "policy_preprocessor.json", "policy_postprocessor.json"]
JUP = "/root/jupyter_notebooks"
HF_HUB = Path.home() / ".cache" / "huggingface" / "hub"
HF_MAX_FILE = 50 << 20  # backbone config/tokenizer files only, never its 2 GB of weights
PYNQ_PY = "/usr/local/share/pynq-venv/bin/python3"
# Ubuntu's automatic updater (the board has internet through the laptop) and snapd run at 100 % of a core
# for long stretches; one extra runnable task stalls torch's spin-waiting OpenMP barriers and doubled the
# ARM part of a chunk (22 -> 41 s measured). Stopped and disabled before every run.
QUIET_BOARD = (
    "systemctl stop unattended-upgrades apt-daily.timer apt-daily-upgrade.timer snapd.socket snapd.service"
    " snapd-desktop-integration 2>/dev/null; systemctl disable apt-daily.timer apt-daily-upgrade.timer"
    " unattended-upgrades snapd.socket snapd.service 2>/dev/null; pkill -f '[u]nattended-upgrade'; true"
)


def shell(folder: str, cmd: str, log: str, timeout: int = 1800, background: bool = False, sink=None) -> bool:
    """Run a shell command on the board from `folder`; stream it here and into <folder>/logs/<log>."""
    code = f"""
import os, subprocess
os.chdir({folder!r}); os.makedirs("logs", exist_ok=True)
log = os.path.join("logs", {log!r})
if {background!r}:
    p = subprocess.Popen({cmd!r}, shell=True, start_new_session=True,
                         stdout=open(log, "w"), stderr=subprocess.STDOUT)
    print("started pid", p.pid, "->", log, flush=True)
else:
    p = subprocess.Popen({cmd!r}, shell=True, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)
    with open(log, "w") as f:
        for line in p.stdout:
            print(line, end="", flush=True)
            f.write(line)
    rc = p.wait()
    print("EXIT", rc, flush=True)
    if rc:
        raise SystemExit(rc)
"""
    return jb.run(code, timeout=timeout, sink=sink)


def wait_for(folder: str, log: str, marker: str, seconds: int) -> bool:
    code = f"""
import time
path = {folder!r} + "/logs/" + {log!r}
text = ""
for _ in range({seconds}):
    try:
        text = open(path).read()
        if {marker!r} in text or "Error" in text or "Traceback" in text:
            break
    except FileNotFoundError:
        pass
    time.sleep(1)
print(text)
if {marker!r} not in text:
    raise SystemExit("no " + {marker!r} + " in " + path)
"""
    return jb.run(code, timeout=seconds + 30)


def push(
    rem: str, bit: Path, hwh: Path, model: Path, name: str, frames: list[Path], cases: str | None
) -> None:
    for rel in CODE:
        jb.put(str(ROOT / rel), f"{rem}/{rel}")
    jb.put(str(bit), f"{rem}/{bit.name}")
    jb.put(str(hwh), f"{rem}/{hwh.name}")
    for p in frames:
        jb.put(str(p), f"{rem}/batches/{p.name}")
    ckpt = [model / c for c in CKPT if c != "config.json"] + sorted(
        model.glob("policy_*processor*.safetensors")
    )
    ckpt += [p for p in [model / "train_config.json"] if p.exists()]
    for p in ckpt:
        jb.put(str(p), f"{rem}/ckpt/{name}/{p.name}")
    cfg_path, vlm = board_config(model)
    jb.put(str(cfg_path), f"{rem}/ckpt/{name}/config.json")
    push_hf_cache(rem, vlm)
    if (model / "tokenizer").is_dir():
        for p in sorted((model / "tokenizer").glob("*")):
            if not p.name.startswith("."):  # skip macOS ._* metadata from tars made on a Mac
                jb.put(str(p), f"{rem}/ckpt/{name}/tokenizer/{p.name}")
    for d in sorted((ROOT / "build" / "stream" / cases).glob("case_*")) if cases else []:
        for p in sorted(d.glob("*")):
            jb.put(str(p), f"{rem}/build/stream/{cases}/{d.name}/{p.name}")


def board_config(model: Path) -> tuple[Path, str]:
    """The checkpoint's config.json with load_vlm_weights off (written next to the deploy outputs).

    The released config has load_vlm_weights=true: SmolVLAPolicy.from_pretrained then downloads and loads the
    SmolVLM2 backbone (2 GB FP32) before the checkpoint overwrites every weight. Measured on the laptop:
    3.19 GB peak RSS vs 2.35 GB with false, identical action chunk (3.6e-7 from the release reference) and no
    network. The KR260 has ~2.9 GB for Linux once 1 GB is reserved as CMA."""
    cfg = json.loads((model / "config.json").read_text())
    cfg["load_vlm_weights"] = False
    out = ROOT / "build" / "deploy" / f"{model.name}_config.json"
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(cfg, indent=4))
    return out, cfg.get("vlm_model_name", "")


def push_hf_cache(rem: str, repo_id: str) -> None:
    """The backbone's config/processor/tokenizer from the laptop's HF cache, so the board stays offline."""
    if not repo_id:
        return
    src = HF_HUB / ("models--" + repo_id.replace("/", "--"))
    if not (src / "refs" / "main").exists():
        sys.exit(f"{repo_id} is not in {HF_HUB}: run the laptop selftest once online to cache its config")
    rev = (src / "refs" / "main").read_text().strip()
    dst = f"{rem}/hfcache/hub/{src.name}"
    jb.put(str(src / "refs" / "main"), f"{dst}/refs/main")
    for p in sorted((src / "snapshots" / rev).glob("*")):
        if p.is_file() and p.stat().st_size <= HF_MAX_FILE:
            jb.put(str(p), f"{dst}/snapshots/{rev}/{p.name}")


def mirror(src: str, home: str, user: str) -> bool:
    """Copy the Jupyter upload folder to the user's home (only newer files) and give it to the user."""
    return jb.run(
        f"""
import subprocess
subprocess.run(["mkdir", "-p", {home!r}], check=True)
subprocess.run(["cp", "-ru", {src!r} + "/.", {home!r} + "/"], check=True)
subprocess.run(["chown", "-R", {user!r} + ":" + {user!r}, {home!r}], check=True)
print("mirrored to", {home!r}, flush=True)
""",
        timeout=1800,
    )


def install_ssh_key(user: str) -> None:
    pub = next(iter(sorted(Path.home().glob(".ssh/id_*.pub"))), None)
    if pub is None:
        print("no ~/.ssh/id_*.pub on the laptop; skipping the SSH key (ssh-keygen -t ed25519)")
        return
    key = pub.read_text().strip()
    jb.run(
        f"""
import os, pwd, subprocess
pw = pwd.getpwnam({user!r}); d = os.path.join(pw.pw_dir, ".ssh"); f = os.path.join(d, "authorized_keys")
os.makedirs(d, mode=0o700, exist_ok=True)
have = open(f).read() if os.path.exists(f) else ""
if {key!r} not in have:
    open(f, "a").write({key!r} + "\\n")
os.chmod(f, 0o600); subprocess.run(["chown", "-R", {user!r} + ":" + {user!r}, d], check=True)
print("ssh key installed for", {user!r}, flush=True)
""",
        timeout=60,
    )


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--bit", help="float_*.bit from build_bd.tcl (.hwh beside it)")
    ap.add_argument("--model", help="checkpoint directory (release smolvla-so101-pickplace-9604.tar)")
    ap.add_argument("--batches", help="frame_*.pt directory (release smolvla-9604-replay-batches.tar.gz)")
    ap.add_argument("--remote", default="smolvla", help="folder under the board's Jupyter root")
    ap.add_argument("--user", default="ubuntu", help="board user that runs the policy server")
    ap.add_argument(
        "--clock-mhz", type=float, default=None,
        help=f"PL clock after loading the overlay (--path list: default {LIST_CLOCK_MHZ:g}; per-call:"
        " unchanged)",
    )  # fmt: skip
    ap.add_argument(
        "--path", choices=["call", "list"], default="call",
        help="call: the shipped per-call bitstream; list: the command-list float_top (cmdlist.py)",
    )  # fmt: skip
    ap.add_argument("--arm-fp32", action="store_true", help="list path: the 21 FP32-stored layers on the ARM")
    ap.add_argument(
        "--inflight", type=int, default=2, help="list path: inferences in flight (server, selftest)"
    )
    ap.add_argument("--arenas", type=int, default=2, help="list path: arenas (>= --inflight)")
    ap.add_argument(
        "--schedule", choices=["pop", "jit"], default="pop",
        help="list path: pop = LeRobot's GetActions; jit = server-side just-in-time pipelining"
        " (--inflight >= 2)",
    )  # fmt: skip
    ap.add_argument(
        "--fast-host", action="store_true",
        help="serve_policy_fpga.py --fast-host: postprocessor once, torch patch quantizer, no same-size resize,"
        " compact reply for a laptop_client.ps1 -FastHost client (same action values; default off)",
    )  # fmt: skip
    ap.add_argument(
        "--setup", action="store_true", help="upload the offline Python 3.12 kit, run setup_board.sh"
    )
    ap.add_argument("--skip-push", action="store_true")
    ap.add_argument("--skip-engine-check", action="store_true")
    ap.add_argument("--skip-selftest", action="store_true")
    ap.add_argument("--serve", action="store_true", help="leave the policy server running on :8080")
    ap.add_argument("--keep-desktop", action="store_true", help="do not stop the board's GNOME desktop")
    ap.add_argument("--keep-noise", action="store_true", help="leave unattended-upgrades and snapd running")
    ap.add_argument(
        "--threads", type=int, default=3, help="ARM threads for the policy (3 leaves a core free)"
    )
    ap.add_argument(
        "--engine", choices=["xrt", "socket"], default="xrt",
        help="xrt: the policy process (root) drives the FPGA itself; socket: engine_server.py + Unix socket",
    )  # fmt: skip
    ap.add_argument(
        "--legacy-y", action="store_true", help="bitstream built from float_linear.h v3 (row-major Y)"
    )
    ap.add_argument(
        "--arith", choices=["fp32", "int16"], default="fp32",
        help="the bitstream's arithmetic: int16 = float_tp?_int16.bit (float_top with -DFSTREAM_ARITH=16)",
    )  # fmt: skip
    ap.add_argument(
        "--no-keep-fp32", action="store_true", help="the checkpoint's FP32 layers on the engine too"
    )
    args = ap.parse_args()

    jb.login()
    rem = args.remote.strip("/")
    jroot = jb.api("GET", "contents/")["path"] or ""
    upload = f"{JUP}/{jroot}{rem}".rstrip("/")
    home = f"/home/{args.user}/smolvla"
    venv_py = f"/home/{args.user}/lerobot-venv/bin/python"

    if args.setup:
        print(
            "== setup: Python 3.12 + LeRobot on the board (offline kit build/board_py312), SSH key",
            flush=True,
        )
        kit = ROOT / "build" / "board_py312"
        jb.put(str(ROOT / "fpga/board/setup_board.sh"), f"{rem}/fpga/board/setup_board.sh")
        for p in sorted(kit.glob("cpython-3.12.*aarch64*.tar.gz")):
            jb.put(str(p), f"{rem}/offline/{p.name}")
        for sub in ("wheels", "lerobot_fork"):
            for p in sorted((kit / sub).glob("*")):
                if p.is_file():
                    jb.put(str(p), f"{rem}/offline/{sub}/{p.name}")
        install_ssh_key(args.user)
        shell(
            upload,
            f"SUDO_USER={args.user} bash fpga/board/setup_board.sh {upload}/offline",
            "setup.log",
            7200,
        )
        return

    if not (args.bit and args.model and args.batches):
        sys.exit("--bit, --model and --batches are required (or --setup)")
    bit, model, batches = Path(args.bit), Path(args.model).expanduser(), Path(args.batches).expanduser()
    lst = args.path == "list"
    if lst:  # the list's arithmetic is int16 by build; the probe on the board refuses a per-call bitstream
        if args.engine != "xrt" or args.legacy_y or args.no_keep_fp32 or args.arith != "fp32":
            sys.exit(
                "--path list: --engine xrt only, no --legacy-y / --no-keep-fp32 / --arith (the list's"
                " arithmetic is int16 by build; --arm-fp32 puts the 21 FP32 layers on the ARM)"
            )
        if args.inflight < 1 or args.arenas < args.inflight:
            sys.exit("--path list: --arenas must be >= --inflight >= 1")
        if args.schedule == "jit" and args.inflight < 2:
            sys.exit("--schedule jit needs --inflight >= 2")
        if args.clock_mhz is None:
            args.clock_mhz = LIST_CLOCK_MHZ
        cases = None
    else:
        if args.arm_fp32:
            sys.exit("--arm-fp32 is a --path list option (the per-call path keeps them on the ARM already)")
        if args.schedule != "pop":
            sys.exit("--schedule jit is a --path list option")
        # the FP32 and the int16 IP have identical registers: the bitstream name says which one this is (the
        # runtime's probe call on the board catches a mismatch too)
        if (args.arith == "int16") != ("int16" in bit.name):
            sys.exit(
                f"--arith {args.arith} with bitstream {bit.name}: int16 bitstreams are named"
                " float_tp?_int16.bit"
            )
        if args.arith == "int16" and (args.engine != "xrt" or args.legacy_y):
            sys.exit("--arith int16 needs --engine xrt (engine_server.py is FP32 only) and no --legacy-y")
        cases = "int16" if args.arith == "int16" else "float"
        if not sorted((ROOT / "build" / "stream" / cases).glob("case_*")):
            target = "test-int16" if cases == "int16" else "test"
            sys.exit(f"no engine test cases in build/stream/{cases}: make -C fpga/hls {target}")
    hwh = bit.with_suffix(".hwh")
    summary = bit.with_suffix(".summary.txt")  # written by build/brief/r240/route240.tcl beside its .bit
    if summary.exists() and re.search(r"^target_mhz = ", summary.read_text(), re.M):
        sys.exit(
            f"{bit.name} was re-timed for a PL0 below 250 MHz ({summary.name}). This script loads the overlay"
            " with PYNQ at --clock-mhz (default 250, and PYNQ picks the CLOSEST step): never use it for this"
            " bitstream. Follow build/brief/r240/README.md instead."
        )
    frames = sorted(batches.glob("frame_*.pt"))
    for f in [bit, hwh] + [model / c for c in CKPT]:
        if not f.exists():
            sys.exit(f"missing {f}")
    if not frames:
        sys.exit(f"no frame_*.pt in {batches}")
    name = re.sub(r"[^A-Za-z0-9_.-]+", "_", model.name)
    out = ROOT / "build" / "deploy" / name
    out.mkdir(parents=True, exist_ok=True)

    if not args.skip_push:
        print(f"== push to {upload}, mirror to {home}", flush=True)
        t0 = time.time()
        push(rem, bit, hwh, model, name, frames, cases)
        if not mirror(upload, home, args.user):
            sys.exit("mirror failed")
        print(f"   {time.time() - t0:.0f} s", flush=True)

    jb.api("POST", f"kernels/{jb.kernel()}/restart")  # releases an overlay or server a previous run left
    time.sleep(3)
    shell(
        home,
        "pkill -f '[e]ngine_server.py'; pkill -f '[s]erve_policy_fpga.py'; sleep 1; true",
        "cleanup.log",
        60,
    )
    clock = f" --clock-mhz {args.clock_mhz}" if args.clock_mhz else ""
    # the policy process: the user's 3.12 venv, Hugging Face fully offline from the pushed cache
    hf = f"HF_HOME={home}/hfcache HF_HUB_OFFLINE=1" + (" FSTREAM_LEGACY_Y=1" if args.legacy_y else "")
    threads = f" --threads {args.threads} --arith {args.arith}" + (
        " --no-keep-fp32" if args.no_keep_fp32 else ""
    )
    if lst:  # the list runtime sets the clock again (idempotent) and logs the read-back
        threads = (
            f" --path list --threads {args.threads} --arenas {args.arenas} --inflight {args.inflight}"
            f"{clock}" + (" --arm-fp32" if args.arm_fp32 else "")
            + (" --schedule jit" if args.schedule == "jit" else "")
        )
    if args.fast_host:  # both paths: the selftest checks it too (list path: replays with it, bit-equal)
        threads += " --fast-host"
    if args.engine == "xrt":  # root: the engine maps CMA buffers and the IP registers in this process
        policy = f"env {hf} {venv_py} fpga/board/serve_policy_fpga.py --engine xrt{threads}"
    else:
        policy = (
            f"sudo -u {args.user} env {hf} {venv_py} fpga/board/serve_policy_fpga.py --engine socket{threads}"
        )
    if not args.keep_noise:  # background services that steal cores from the policy's 4 threads
        shell(home, QUIET_BOARD, "quiet_board.log", 120)
    if not args.keep_desktop:  # GNOME holds several hundred MB the model load needs
        shell(
            home,
            "xmutil desktop_disable || systemctl isolate multi-user.target; free -m | head -2",
            "desktop.log",
            120,
        )

    if lst:
        print(f"== load the list-mode overlay at {args.clock_mhz:g} MHz (PYNQ, root)", flush=True)
        if not shell(
            home, f"{PYNQ_PY} fpga/board/load_overlay.py --bit {bit.name}{clock}", "load_overlay.log", 180
        ):
            sys.exit("load_overlay failed")
        if not args.skip_engine_check:
            print("== list engine check (LeRobot venv, root): clock read-back, probe, known list", flush=True)
            if not shell(
                home,
                f"env {hf} {venv_py} fpga/board/check_engine.py --list-check{clock}",
                "check_engine_list.log",
                600,
            ):
                sys.exit("list engine check failed (a per-call bitstream answers ST_NO_LEGACY / ap_return 1)")
    elif not args.skip_engine_check:
        print("== engine check (PYNQ Python): every case + bandwidth", flush=True)
        legacy = "FSTREAM_LEGACY_Y=1 " if args.legacy_y else ""
        shell(
            home,
            f"{legacy}{PYNQ_PY} fpga/board/check_engine.py --bit {bit.name}{clock} --arith {args.arith}"
            f" build/stream/{cases}",
            "check_engine.log",
        )

    if lst:
        print("== command-list policy selftest (LeRobot venv, root, FPGA in-process)", flush=True)
    elif args.engine == "xrt":
        print(
            "== load the overlay (PYNQ) + policy selftest (LeRobot venv, root, FPGA in-process)", flush=True
        )
        shell(home, f"{PYNQ_PY} fpga/board/load_overlay.py --bit {bit.name}{clock}", "load_overlay.log", 180)
    else:
        print("== engine server (background, root) + policy selftest (LeRobot venv)", flush=True)
        shell(home, f"SUDO_USER={args.user} {PYNQ_PY} fpga/board/engine_server.py --bit {bit.name}{clock}",
              "engine_server.log", 60, background=True)  # fmt: skip
        if not wait_for(home, "engine_server.log", "engine ready", 180):
            sys.exit("engine server failed")
    if not args.skip_selftest:
        cmd = f"{policy} --selftest ckpt/{name} --batches batches"
        sink: list[str] = []
        ok = shell(home, cmd, "selftest.log", 3600, sink=sink)
        log = "".join(sink)
        rows = [json.loads(ln) for ln in log.splitlines() if ln.startswith("{")]
        (out / "board_selftest.json").write_text(json.dumps({"ok": ok, "rows": rows, "log": log}, indent=1))
        print(f"saved {out / 'board_selftest.json'}")
        if not ok:
            sys.exit("selftest failed")

    if args.serve:
        shell(home, f"{policy} --port 8080", "policy_server.log", 60, background=True)
        print(
            f"policy server starting on the board's 127.0.0.1:8080 (checkpoint {home}/ckpt/{name}).\n"
            "Laptop: fpga/board/laptop_client.ps1 opens the tunnel and starts the robot client (guide §4)."
        )


if __name__ == "__main__":
    main()
