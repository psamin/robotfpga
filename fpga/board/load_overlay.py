"""Load the engine bitstream once with PYNQ (root, its Python 3.10) and exit; it stays programmed.

    sudo /usr/local/share/pynq-venv/bin/python3 fpga/board/load_overlay.py --bit float_tp8.bit --clock-mhz 250

Prints the IP base address the in-process engine (runtime.Engine(backend="xrt")) uses.

--max-mhz M (a bitstream timed below 250 MHz, build/brief/r240/README.md): no clock is set; right after
Overlay() PL clock 0 is read from the clock registers themselves (not PYNQ's Clocks) and, if it is above M,
DIVISOR0 is raised at once to the highest step of the same PLL <= M, a line starting "ABORT" is printed and the
exit code is 3. PL0 was then above M for the time between PYNQ's clock write and this check (the PL idle).
Cannot be combined with --clock-mhz (PYNQ's Clocks picks the CLOSEST step, which can be above the request).
"""

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from fpga.board.runtime import IP_BASE, read_pl_clock, set_pl_clock  # noqa: E402


def clamp_pl_clock(max_mhz: float) -> tuple[float, float | None]:
    """(PL0 MHz read from the registers, the MHz after lowering it or None if it was already <= max_mhz)."""
    from fpga.board.runtime import PL0_REF_CTRL, _DevMem, pl_clock_from_regs, pl_divisor0

    m = _DevMem()
    try:
        got, info = pl_clock_from_regs(m.read)
        if got <= max_mhz * (1 + 1e-9):
            return got, None
        new = pl_divisor0(info, max_mhz)
        while new < 63 and info["pll_mhz"] / (new * info["div1"]) > max_mhz * (1 + 1e-9):
            new += 1
        m.write(PL0_REF_CTRL, (info["reg"] & ~(0x3F << 8)) | (new << 8))
        return got, pl_clock_from_regs(m.read)[0]
    finally:
        m.close()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--bit", required=True)
    ap.add_argument("--clock-mhz", type=float, default=None)
    ap.add_argument(
        "--max-mhz", type=float, default=None,
        help="no clock set; abort (lower PL0 at once, exit 3) if PL0 reads above this after loading",
    )  # fmt: skip
    args = ap.parse_args()
    if args.max_mhz is not None and args.clock_mhz:
        ap.error("--max-mhz and --clock-mhz exclude each other")
    from pynq import Overlay

    ol = Overlay(args.bit)
    if args.max_mhz is not None:
        got, low = clamp_pl_clock(args.max_mhz)
        if low is not None:
            print(
                f"ABORT: PL clock 0 read {got:.4f} MHz from the registers after loading {args.bit}, above"
                f" --max-mhz {args.max_mhz:g}; lowered to {low:.4f} MHz. Do not continue: report this.",
                flush=True,
            )
            sys.exit(3)
        mhz = got
    else:
        mhz = set_pl_clock(args.clock_mhz) if args.clock_mhz else read_pl_clock()
    base = ol.ip_dict["float_top_0"]["phys_addr"]
    if base != IP_BASE:
        print(f"WARNING: float_top_0 is at {base:#x}, runtime.IP_BASE says {IP_BASE:#x}", flush=True)
    how = (
        f"set for {args.clock_mhz} MHz"
        if args.clock_mhz
        else f"as loaded, registers, <= {args.max_mhz:g}"
        if args.max_mhz is not None
        else "as the bitstream loaded it"
    )
    print(
        f"overlay loaded: {args.bit}, float_top_0 at {base:#x}, PL clock {mhz:.3f} MHz read back ({how})",
        flush=True,
    )
    print("overlay ready", flush=True)


if __name__ == "__main__":
    main()
