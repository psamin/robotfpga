"""Fine PL clock 0 fallback for the KR260 (ZynqMP xck26): set pl_clk0 to the highest reachable frequency at or
below a request, e.g. 237 MHz when a bitstream closes timing there but not at 250 MHz.

    sudo python3 fpga/board/plclock.py survey                      # read-only: PLLs, who uses them, PL0, checks
    sudo python3 fpga/board/plclock.py plan 237 --allow-rpll-reprogram   # read-only: every route, the choice
    sudo python3 fpga/board/plclock.py set 237                     # DRY RUN: prints every register write
    sudo python3 fpga/board/plclock.py set 237 --allow-rpll --apply          # RPLL as it runs, no PLL write
    sudo python3 fpga/board/plclock.py set 237 --allow-rpll-reprogram [--allow-inferred-cfg]
        --allow-rpll-users dp_audio_ref,dp_stc_ref --apply         # new RPLL FBDIV (one command line)
        # on the KR260 as measured (2026-11-22) this also needs --allow-rpll-fractional (Linux runs RPLL
        # fractional for DP audio; the reprogram then also writes RPLL_FRAC_CFG) and --skip-pmu-check
        # (PMU_GLOBAL SIGBUSes from the APU, so the RPLL lock-error routing cannot be read: an explicit
        # unknown, see PMU_ERR below)
    sudo python3 fpga/board/plclock.py verify 237                  # read back; exit 1 if PL0 > 237 MHz
    sudo python3 fpga/board/plclock.py idle                        # exit 0 only if nothing drives the PL
    sudo python3 fpga/board/plclock.py park 237                    # PL0 -> highest IOPLL step <= 237 (emergency)
    sudo python3 fpga/board/plclock.py watchdog 237 [--interval 1] # verify every interval; on a failure park
                                                                   #   once and exit 3 (stop it before restore)
    sudo python3 fpga/board/plclock.py restore /tmp/plclock_saved.json
    python fpga/board/plclock.py selftest                          # host: register-file mock, no /dev/mem
    python fpga/board/plclock.py table 214 250 [--allow-inferred-cfg]

Clocking facts used (sources: UG1087 register map as generated into psu_init.tcl/.c by Vivado 2022.2 for this
design; the PMU firmware's clock model zynqmp_pmufw/src/pm_clock.c and pm_pll.c, Vitis 2022.2; DS925 "PS PLL
Switching Characteristics", -2 grade):
  * PL0_REF_CTRL (0xFF5E00C0) selects IOPLL (SRCSEL 0), RPLL (2) or DPLL_TO_LPD (3); VPLL and APLL cannot reach
    it. PL0 = PLL / (DIVISOR0 [13:8] x DIVISOR1 [21:16]); CLKACT bit 24.
  * A PLL outputs PS_REF x FBDIV [14:8] / (2 if DIV2 [16]); VCO = PS_REF x FBDIV must be 1500..3000 MHz and the
    output 750..1600 MHz (DS925). BYPASS [3] passes PS_REF (POST_SRC [26:24] = 0); RESET [0] powers it down.
  * The helper data PLL_CFG (CP [8:5], RES [3:0], LFHF [11:10], LOCK_CNT [22:13], LOCK_DLY [31:25]) depends on
    FBDIV. Only values Xilinx's own tools generated are built in (OBSERVED_CFG); FBDIV 65..79 are an INFERENCE
    from the identical entries at 64, 72, 76 and 80 and need --allow-inferred-cfg (check UG1085's PLL helper
    table first). Nothing else is guessed: other FBDIVs are refused.
  * IOPLL feeds UART/Ethernet/USB/SD/QSPI/the LPD switch (consumers vary per boot firmware: `survey` reads
    them), DPLL feeds DDR, APLL the A53 cores, VPLL DisplayPort video. This tool never writes any of them, nor
    any consumer clock other than PL0 and RPLL_TO_FPD's divisor. The only PLL it may reprogram is RPLL, and only
    when every active RPLL consumer is named in allow_rpll_users (survey lists them).
  * Sequence for RPLL (the PMU firmware's own PmPllRestoreContext + PmPllLock order): PL0 is first parked on
    IOPLL at a step <= the request; BYPASS=1; RESET=1; write CFG and FBDIV/DIV2 with both held; RESET=0; poll
    PLL_STATUS.RPLL_LOCK (DS925: lock <= 100 us); BYPASS=0; then PL0 moves to RPLL. Every PL0 write keeps the
    frequency <= max(before, request): the divisor product is raised first, then the source, then the divisor.

Linux owns these clocks through the PMU firmware (EEMI) and the common clock framework. Direct writes, as PYNQ's
Clocks does for PL0's divisors, leave their bookkeeping stale: see build/brief/pl_clock_fallback.md (risks) and
re-check with `verify` before each run. PYNQ's Overlay()/Clocks.fclk0_mhz rewrite PL0 (and pick the CLOSEST
step, which can be above the request), so run this after loading the overlay and do not touch the clock with
PYNQ afterwards.
"""

from __future__ import annotations

import argparse
import json
import math
import os
import sys
import time

PS_REF_MHZ = 100.0 / 3.0  # KR260 PS_REF_CLK (33.333 MHz); ppm tolerance of the oscillator is not modelled
CRL, CRF, PMU_GLOBAL = 0xFF5E0000, 0xFD1A0000, 0xFFD80000

# PLLs: name -> (CTRL, CFG, FRAC_CFG, STATUS register, lock bit)
PLLS = {
    "iopll": (CRL + 0x20, CRL + 0x24, CRL + 0x28, CRL + 0x40, 0),
    "rpll": (CRL + 0x30, CRL + 0x34, CRL + 0x38, CRL + 0x40, 1),
    "apll": (CRF + 0x20, CRF + 0x24, CRF + 0x28, CRF + 0x44, 0),
    "dpll": (CRF + 0x2C, CRF + 0x30, CRF + 0x34, CRF + 0x44, 1),
    "vpll": (CRF + 0x38, CRF + 0x3C, CRF + 0x40, CRF + 0x44, 2),
}
# cross-domain PLL copies: name -> (CTRL with DIVISOR0 [13:8], parent PLL); DS925 max 533 MHz each
XDOM = {
    "iopll_to_fpd": (CRL + 0x44, "iopll"),
    "rpll_to_fpd": (CRL + 0x48, "rpll"),
    "apll_to_lpd": (CRF + 0x48, "apll"),
    "dpll_to_lpd": (CRF + 0x4C, "dpll"),
    "vpll_to_lpd": (CRF + 0x50, "vpll"),
}
XDOM_MAX_MHZ = 1600.0 / 3.0  # DS925 "533 MHz" = 533.33: Xilinx's own configs run RPLL_TO_FPD at 1066.67 / 2
PLL_OUT_MIN, PLL_OUT_MAX, VCO_MIN, VCO_MAX = 750.0, 1600.0, 1500.0, 3000.0  # DS925, -2 / -2LV
PL0_REF_CTRL = CRL + 0xC0
RPLL_TO_FPD_CTRL = XDOM["rpll_to_fpd"][0]
PMU_ERR = {  # PMU_GLOBAL error routing for the RPLL lock-loss error (bit 9 of the *_2 registers)
    "INT_MASK_2": PMU_GLOBAL + 0x544,
    "POR_MASK_2": PMU_GLOBAL + 0x55C,
    "SRST_MASK_2": PMU_GLOBAL + 0x574,
    "SIG_MASK_2": PMU_GLOBAL + 0x58C,
    "EN_2": PMU_GLOBAL + 0x5A4,
}
RPLL_ERR_BIT = 1 << 9  # PMU_GLOBAL_ERROR_SIG_2_RPLL_SHIFT (pmu_global.h: IOPLL 8, RPLL 9, APLL 10, DPLL 11, VPLL 12)
# What the PMU firmware does with a PLL lock loss (zynqmp_pmufw 2022.2 sources; the Kria build is NOT known):
#   * Only a firmware built with ENABLE_EM has an error manager at all. xpfw_config.h's default is
#     ENABLE_EM_VAL 0; whether the Kria K26 PMU firmware sets it is UNKNOWN.
#   * With ENABLE_EM, the table entry EM_ERR_ID_PLL_LOCK (xpfw_error_manager.c) covers all five PLL lock bits
#     as ONE error (PMU_GLOBAL_ERROR_STATUS_2_PLL_LOCK_MASK 0x1F00). Its static action is EM_ACTION_NONE, but
#     CheckFsblCompletion (xpfw_mod_common.c) sets it to EM_ACTION_PSERR once the FSBL finishes, i.e. writes
#     ERROR_SIG_EN_2 for 0x1F00: an RPLL lock loss then drives the PS_ERROR_OUT pin and latches ERROR_STATUS_2
#     bit 9. What PS_ERROR_OUT drives on the K26 SOM / KR260 carrier is UNKNOWN; POR/SRST routing set by other
#     Kria modules is UNKNOWN.
#   * The firmware hides this from ITS OWN RPLL resets only: PmPllBypassAndReset (pm_pll.c) saves and disables
#     the RPLL bit's INT/POR/SRST/SIG/EN routing before the reset, and PmPllLock restores it after the relock.
#     A direct /dev/mem reset (this tool) gets no such masking, and on the KR260 PMU_GLOBAL SIGBUSes from the
#     APU, so the routing can neither be read nor masked from Linux. --skip-pmu-check accepts that unknown.

_IORD = {0: "iopll", 2: "rpll", 3: "dpll_to_lpd"}
_RIOD = {0: "rpll", 2: "iopll", 3: "dpll_to_lpd"}
_IORV = {0: "iopll", 2: "rpll", 3: "vpll_to_lpd"}
_VDR = {0: "vpll", 2: "dpll", 3: "rpll_to_fpd"}
_IORDF = {0: "iopll_to_fpd", 2: "rpll_to_fpd", 3: "dpll"}
_IODA = {0: "iopll_to_fpd", 2: "dpll", 3: "apll"}
_IOVD = {0: "iopll_to_fpd", 2: "vpll", 3: "dpll"}
_IOAD = {0: "iopll_to_fpd", 2: "apll", 3: "dpll"}
_AVD = {0: "apll", 2: "vpll", 3: "dpll"}
_ADV = {0: "apll", 2: "dpll", 3: "vpll"}
_AIOD = {0: "apll", 2: "iopll_to_fpd", 3: "dpll"}
_DV = {0: "dpll", 1: "vpll"}
_IOR = {0: "iopll", 1: "rpll"}
# consumer clocks (pm_clock.c muxes): name -> (register, mux, has DIVISOR1, gate bits; () = no gate, always on)
CLOCKS = {
    "usb3_dual_ref": (CRL + 0x4C, _IORD, True, (25,)),
    "gem0_ref": (CRL + 0x50, _IORD, True, (25, 26)),
    "gem1_ref": (CRL + 0x54, _IORD, True, (25, 26)),
    "gem2_ref": (CRL + 0x58, _IORD, True, (25, 26)),
    "gem3_ref": (CRL + 0x5C, _IORD, True, (25, 26)),
    "usb0_bus_ref": (CRL + 0x60, _IORD, True, (25,)),
    "usb1_bus_ref": (CRL + 0x64, _IORD, True, (25,)),
    "qspi_ref": (CRL + 0x68, _IORD, True, (24,)),
    "sdio0_ref": (CRL + 0x6C, _IORV, True, (24,)),
    "sdio1_ref": (CRL + 0x70, _IORV, True, (24,)),
    "uart0_ref": (CRL + 0x74, _IORD, True, (24,)),
    "uart1_ref": (CRL + 0x78, _IORD, True, (24,)),
    "spi0_ref": (CRL + 0x7C, _IORD, True, (24,)),
    "spi1_ref": (CRL + 0x80, _IORD, True, (24,)),
    "can0_ref": (CRL + 0x84, _IORD, True, (24,)),
    "can1_ref": (CRL + 0x88, _IORD, True, (24,)),
    "cpu_r5": (CRL + 0x90, _IORD, False, (24, 25)),
    "iou_switch": (CRL + 0x9C, _RIOD, False, (24,)),
    "csu_pll": (CRL + 0xA0, _IORD, False, (24,)),
    "pcap": (CRL + 0xA4, _IORD, False, (24,)),
    "lpd_switch": (CRL + 0xA8, _RIOD, False, (24,)),
    "lpd_lsbus": (CRL + 0xAC, _RIOD, False, (24,)),
    "dbg_lpd": (CRL + 0xB0, _RIOD, False, (24,)),
    "nand_ref": (CRL + 0xB4, _IORD, True, (24,)),
    "adma_ref": (CRL + 0xB8, _RIOD, False, (24,)),
    "pl0_ref": (CRL + 0xC0, _IORD, True, (24,)),
    "pl1_ref": (CRL + 0xC4, _IORD, True, (24,)),
    "pl2_ref": (CRL + 0xC8, _IORD, True, (24,)),
    "pl3_ref": (CRL + 0xCC, _IORD, True, (24,)),
    "gem_tsu_ref": (CRL + 0x100, _IORD, True, (24,)),
    "dll_ref": (CRL + 0x104, _IOR, False, ()),
    "ams_ref": (CRL + 0x108, _RIOD, True, (24,)),
    "i2c0_ref": (CRL + 0x120, _IORD, True, (24,)),
    "i2c1_ref": (CRL + 0x124, _IORD, True, (24,)),
    "timestamp_ref": (CRL + 0x128, _IORD, False, (24,)),
    "acpu": (CRF + 0x60, _ADV, False, (24, 25)),
    "dbg_trace": (CRF + 0x64, _IODA, False, (24,)),
    "dbg_fpd": (CRF + 0x68, _IODA, False, (24,)),
    "dp_video_ref": (CRF + 0x70, _VDR, True, (24,)),
    "dp_audio_ref": (CRF + 0x74, _VDR, True, (24,)),
    "dp_stc_ref": (CRF + 0x7C, _VDR, True, (24,)),
    "ddr": (CRF + 0x80, _DV, False, ()),
    "gpu_ref": (CRF + 0x84, _IOVD, False, (24, 25, 26)),
    "sata_ref": (CRF + 0xA0, _IOAD, False, (24,)),
    "pcie_ref": (CRF + 0xB4, _IORDF, False, (24,)),
    "gdma_ref": (CRF + 0xB8, _AVD, False, (24,)),
    "dpdma_ref": (CRF + 0xBC, _AVD, False, (24,)),
    "topsw_main": (CRF + 0xC0, _AVD, False, (24,)),
    "topsw_lsbus": (CRF + 0xC4, _AIOD, False, (24,)),
    "dbg_tstmp": (CRF + 0xF8, _IODA, False, ()),
}

# PLL_CFG helper data per FBDIV: (CP, RES, LFHF, LOCK_DLY, LOCK_CNT). Every entry is a value Vivado/Vitis 2022.2
# generated (psu_init of this design, the K26 SOM FSBL/ImgSel, ZCU102 templates), identical across PLLs.
OBSERVED_CFG = {
    45: (3, 12, 3, 63, 825),  # RPLL: zynqmp_fsbl misc/som, SPM ZCU102
    60: (3, 2, 3, 63, 625),  # IOPLL: imgsel misc/som (the K26 SOM image selector's psu_init.c)
    64: (3, 2, 3, 63, 600),  # RPLL / DPLL: this design's psu_init.tcl (vivado_tp4)
    72: (3, 2, 3, 63, 600),  # APLL: imgsel, SOM FSBL, ZCU102
    76: (3, 2, 3, 63, 600),  # VPLL: zynqmp_fsbl misc/som
    80: (3, 2, 3, 63, 600),  # APLL: this design's psu_init.tcl
    90: (4, 2, 3, 63, 600),  # IOPLL / VPLL: this design's psu_init.tcl, SOM FSBL, ZCU102
}
INFERRED_CFG = {fb: OBSERVED_CFG[64] for fb in range(65, 80) if fb not in OBSERVED_CFG}  # opt-in only
CFG_MASK = 0xFE7FEDEF  # psu_init's mask for *_PLL_CFG

RISK = {0: "divisor only (same PLL)", 1: "PL0 source switch to a running PLL (no PLL change)",
        2: "RPLL reprogram (observed helper data)", 3: "RPLL reprogram (INFERRED helper data)"}
IP_BASE = 0xA0000000  # float_top_0 (runtime.IP_BASE)
ENGINE_SCRIPTS = ("engine_server.py", "serve_policy_fpga.py", "check_engine.py", "run_smolvla.py",
                  "profile_engine.py", "diag_list.py")
# A Jupyter kernel (PYNQ's Jupyter runs it as root) may hold an Overlay or run deploy_smolvla.py's code: it counts
# as a PL user too. Shut it down through the Jupyter REST API (a killed kernel is restarted by the server).
JUPYTER_KERNEL = "ipykernel"
EPS = 1e-9


class ClockError(RuntimeError):
    pass


class Unreadable(ClockError):
    """A register read that faults (SIGBUS from /dev/mem: an XPPU/firmware-protected or unmapped address)."""

    def __init__(self, addr, why="bus error"):
        super().__init__(f"0x{addr:08X} ({reg_name(addr)}) is not readable from /dev/mem: {why}")
        self.addr, self.why = addr, why


# ---------------------------------------------------------------- register access
class DevMem:
    """32-bit physical register access through /dev/mem (root). Every access is one 32-bit load/store."""

    def __init__(self):
        self.fd, self.maps, self.views, self._probed = os.open("/dev/mem", os.O_RDWR | os.O_SYNC), {}, {}, {}

    def _page(self, addr):
        import mmap

        if addr & 3:
            raise ClockError(f"unaligned register address 0x{addr:08X}")
        base = addr & ~0xFFF
        if base not in self.maps:
            self.maps[base] = mmap.mmap(self.fd, 4096, offset=base)
            self.views[base] = memoryview(self.maps[base]).cast("I")
        return self.views[base], (addr & 0xFFF) >> 2

    def read(self, addr):
        v, i = self._page(addr)
        return v[i]

    def write(self, addr, value):
        v, i = self._page(addr)
        v[i] = value & 0xFFFFFFFF

    def probe(self, addr, timeout_s=2.0):
        """Read addr in a forked child so a bus error (SIGBUS) cannot kill this process. Returns the value or
        raises Unreadable. Results are cached per address (a protected register stays protected). A read that
        HANGS the interconnect (an AXI access into a PL without a clock) is not survivable this way: never probe
        PL addresses unless a design of ours is known to be loaded (see pl_idle_problems)."""
        if addr in self._probed:
            r = self._probed[addr]
            if isinstance(r, Unreadable):
                raise r
            return self.read(addr)
        import select
        import signal

        rfd, wfd = os.pipe()
        pid = os.fork()
        if pid == 0:  # child: one read, 4 bytes back, no cleanup handlers
            try:
                os.close(rfd)
                os.write(wfd, self.read(addr).to_bytes(4, "little"))
                os._exit(0)
            except BaseException:
                os._exit(3)
        os.close(wfd)
        try:
            ready, _, _ = select.select([rfd], [], [], timeout_s)
            data = os.read(rfd, 4) if ready else b""
        finally:
            os.close(rfd)
        if not ready:
            os.kill(pid, signal.SIGKILL)
        _, status = os.waitpid(pid, 0)
        if len(data) == 4 and os.WIFEXITED(status) and os.WEXITSTATUS(status) == 0:
            self._probed[addr] = True
            return int.from_bytes(data, "little")
        if not ready:
            why = f"no answer within {timeout_s:g} s"
        elif os.WIFSIGNALED(status):
            sig = os.WTERMSIG(status)
            try:
                why = f"signal {sig} ({signal.Signals(sig).name})"
            except ValueError:
                why = f"signal {sig}"
        else:
            why = f"child exit {os.WEXITSTATUS(status) if os.WIFEXITED(status) else status}"
        e = Unreadable(addr, why)
        self._probed[addr] = e
        raise e

    def close(self):
        for v in self.views.values():
            v.release()
        for m in self.maps.values():
            m.close()
        os.close(self.fd)


def safe_reader(regs):
    """A read function that raises Unreadable instead of dying on a bus error (regs.probe when it has one)."""
    return getattr(regs, "probe", None) or regs.read


def reg_name(addr):
    for n, (c, g, f, s, _) in PLLS.items():
        for a, k in ((c, "CTRL"), (g, "CFG"), (f, "FRAC_CFG"), (s, "PLL_STATUS")):
            if a == addr:
                return f"{n.upper()}_{k}" if k != "PLL_STATUS" else ("CRL" if s < CRF else "CRF") + "_PLL_STATUS"
    for n, (a, _) in XDOM.items():
        if a == addr:
            return n.upper() + "_CTRL"
    for n, (a, *_r) in CLOCKS.items():
        if a == addr:
            return n.upper() + "_CTRL"
    return f"0x{addr:08X}"


class DryRun:
    """Reads go to `regs` (or to the planned value once written); writes are only recorded and printed."""

    def __init__(self, regs, out=None):
        self.regs, self.shadow, self.writes, self.out = regs, {}, [], out or sys.stdout

    def probe(self, addr):
        return self.shadow[addr] if addr in self.shadow else safe_reader(self.regs)(addr)

    def read(self, addr):
        ctrl_a, st_a = PLLS["rpll"][0], PLLS["rpll"][3]
        if addr == st_a and ctrl_a in self.shadow:  # the lock poll: assume RPLL locks once reset is released
            return (self.regs.read(addr) & ~2) | (0 if self.shadow[ctrl_a] & 1 else 2)
        return self.shadow[addr] if addr in self.shadow else self.regs.read(addr)

    def write(self, addr, value):
        self.writes.append((addr, value))
        self.shadow[addr] = value
        print(f"  [dry-run] write 0x{addr:08X} <- 0x{value:08X}   ({reg_name(addr)})", file=self.out)


# ---------------------------------------------------------------- decoding
def pll_state(rd, name):
    ctrl_a, cfg_a, frac_a, st_a, bit = PLLS[name]
    ctrl, cfg, frac = rd(ctrl_a), rd(cfg_a), rd(frac_a)
    fb, div2 = (ctrl >> 8) & 0x7F, (ctrl >> 16) & 1
    s = {
        "ctrl": ctrl, "cfg": cfg, "frac": frac, "fbdiv": fb, "div2": div2,
        "bypass": (ctrl >> 3) & 1, "reset": ctrl & 1, "pre_src": (ctrl >> 20) & 7, "post_src": (ctrl >> 24) & 7,
        "frac_en": (frac >> 31) & 1, "frac_data": frac & 0xFFFF, "locked": (rd(st_a) >> bit) & 1,
        "cp": (cfg >> 5) & 0xF, "res": cfg & 0xF, "lfhf": (cfg >> 10) & 3, "lock_cnt": (cfg >> 13) & 0x3FF,
        "lock_dly": (cfg >> 25) & 0x7F,
    }
    if s["pre_src"] != 0:
        s["mhz"], s["note"] = None, "PRE_SRC is not PS_REF_CLK: unknown reference"
    elif s["bypass"]:
        s["mhz"] = PS_REF_MHZ if s["post_src"] == 0 else None
        s["note"] = "BYPASS"
    elif s["reset"]:
        s["mhz"], s["note"] = 0.0, "RESET (powered down)"
    else:
        f = fb + (s["frac_data"] / 65536.0 if s["frac_en"] else 0.0)
        s["vco"] = PS_REF_MHZ * f
        s["mhz"] = s["vco"] / (2 if div2 else 1)
        s["note"] = "fractional" if s["frac_en"] else ""
    return s


def source_mhz(rd, src, plls=None):
    """Frequency of a mux input (PLL or cross-domain copy), None when unknown."""
    plls = plls or {}
    if src in PLLS:
        return (plls.get(src) or pll_state(rd, src))["mhz"]
    a, parent = XDOM[src]
    p = (plls.get(parent) or pll_state(rd, parent))["mhz"]
    d = (rd(a) >> 8) & 0x3F
    return None if p is None or d == 0 else p / d


def clock_state(rd, name, plls=None):
    a, mux, has_d1, gates = CLOCKS[name]
    v = rd(a)
    sel = v & 7
    src = mux.get(sel)
    d0, d1 = (v >> 8) & 0x3F, ((v >> 16) & 0x3F) if has_d1 else 1
    f = source_mhz(rd, src, plls) if src else None
    mhz = None if f is None or d0 == 0 or d1 == 0 else f / (d0 * d1)
    active = True if not gates else any((v >> g) & 1 for g in gates)
    return {"reg": v, "src": src, "srcsel": sel, "div0": d0, "div1": d1, "mhz": mhz, "active": active}


def pl0_mhz(rd):
    c = clock_state(rd, "pl0_ref")
    if c["src"] is None:
        raise ClockError(f"PL0_REF_CTRL 0x{c['reg']:08X}: SRCSEL {c['srcsel']} is not a PLL")
    if c["mhz"] is None:
        raise ClockError(f"PL0_REF_CTRL 0x{c['reg']:08X}: source {c['src']} frequency unknown or divisor 0")
    return c["mhz"], c


def rpll_consumers(rd, plls=None):
    """Clocks other than PL0 whose mux selects RPLL or RPLL_TO_FPD: [(name, via, active, mhz)]."""
    out = []
    for n in CLOCKS:
        if n == "pl0_ref":
            continue
        c = clock_state(rd, n, plls)
        if c["src"] in ("rpll", "rpll_to_fpd"):
            out.append((n, c["src"], c["active"], c["mhz"]))
    return out


def pmu_rpll_error_routing(rd):
    """Which actions the PMU takes on an RPLL lock-loss error (an RPLL reset drops the lock).
    Returns (routed, raw, unreadable): raw holds None for a register that faults. On the KR260 (Kria boot
    firmware, measured 2026-11-22) all five PMU_GLOBAL error registers SIGBUS from the APU, so the routing is
    UNKNOWN there; pass a reader from safe_reader() so that is reported instead of killing the process."""
    v, bad = {}, []
    for k, a in PMU_ERR.items():
        try:
            v[k] = rd(a)
        except Unreadable as e:
            v[k] = None
            bad.append(f"{k} ({e.why})")
    on = []
    for k in ("INT_MASK_2", "POR_MASK_2", "SRST_MASK_2", "SIG_MASK_2"):
        if v[k] is not None and not v[k] & RPLL_ERR_BIT:  # mask bit 0 = routed
            on.append(k.replace("_MASK_2", ""))
    if v["EN_2"] is not None and v["EN_2"] & RPLL_ERR_BIT:
        on.append("EN")
    return on, v, bad


def survey(rd, clk_summary=None, ccf_rates=None):
    """Read-only: every PLL and consumer clock. A register that faults (Unreadable from a safe reader) is
    reported in "unreadable" and its PLL/clock entry gets mhz None, instead of aborting the survey."""
    bad = {}

    def r(addr):
        try:
            return rd(addr)
        except Unreadable as e:
            bad[addr] = e.why
            raise

    plls, clocks = {}, {}
    for n in PLLS:
        try:
            plls[n] = pll_state(r, n)
        except Unreadable as e:
            plls[n] = {"error": str(e), "mhz": None, "bypass": None, "reset": None, "locked": None}
    for n in CLOCKS:
        try:
            clocks[n] = clock_state(r, n, plls)
        except Unreadable as e:
            clocks[n] = {"error": str(e), "src": None, "mhz": None, "active": None}
    users = {}
    for n, c in clocks.items():
        if c["src"] is not None:
            users.setdefault(c["src"], []).append(n)
    xdom = {}
    for n in XDOM:
        try:
            xdom[n] = source_mhz(r, n, plls)
        except Unreadable:
            xdom[n] = None
    return {"plls": plls, "clocks": clocks, "users": users, "xdom": xdom, "ccf": clk_summary,
            "ccf_rates": ccf_rates or {}, "unreadable": bad}


def print_survey(s, out=sys.stdout):
    p = lambda *a: print(*a, file=out)  # noqa: E731
    p("PLLs (PS_REF 33.333 MHz):")
    for n, st in s["plls"].items():
        if "error" in st:
            p(f"  {n:6s} UNREADABLE: {st['error']}")
            continue
        f = "unknown" if st["mhz"] is None else f"{st['mhz']:.4f} MHz"
        fr = f" (FRAC_EN, DATA 0x{st['frac_data']:04X} = +{st['frac_data'] / 65536:.6f})" if st["frac_en"] else ""
        p(f"  {n:6s} CTRL 0x{st['ctrl']:08X} CFG 0x{st['cfg']:08X} FRAC 0x{st['frac']:08X}  FBDIV {st['fbdiv']:3d}"
          f" DIV2 {st['div2']} lock {st['locked']}  -> {f} {st['note']}{fr}")
    p("cross-domain copies: " + ", ".join(
        f"{n} {'?' if f is None else f'{f:.2f}'}" for n, f in s["xdom"].items()))
    p("consumers by source (* = clock gate open / always on):")
    for src, names in sorted(s["users"].items()):
        p(f"  {src:13s}: " + ", ".join(
            f"{n}{'*' if s['clocks'][n]['active'] else ''}"
            f"={'?' if s['clocks'][n]['mhz'] is None else format(s['clocks'][n]['mhz'], '.2f')}" for n in names))
    c = s["clocks"]["pl0_ref"]
    if "error" in c:
        p(f"PL0: UNREADABLE: {c['error']}")
    else:
        p(f"PL0: {c['src']} / ({c['div0']} x {c['div1']}) = "
          f"{'?' if c['mhz'] is None else format(c['mhz'], '.4f')} MHz (PL0_REF_CTRL 0x{c['reg']:08X})")
    for addr, why in sorted(s.get("unreadable", {}).items()):
        p(f"unreadable register 0x{addr:08X} ({reg_name(addr)}): {why}")
    if s.get("ccf") is not None:
        p("Linux CCF (clk_summary) enabled clocks under rpll: " + (", ".join(s["ccf"]) or "none"))
    reg_mhz = {"rpll": s["plls"]["rpll"].get("mhz"), "iopll": s["plls"]["iopll"].get("mhz"),
               "pl0_ref": c.get("mhz"), "rpll_to_fpd": s["xdom"].get("rpll_to_fpd")}
    for n, f in (s.get("ccf_rates") or {}).items():
        mine = reg_mhz.get(n)
        flag = ""
        if f is not None and mine is not None and abs(f - mine) > max(0.01, mine * 1e-5):
            flag = "  <- DIFFERS from the registers (a direct write the CCF does not know about)"
        p(f"Linux CCF rate {n}: {'?' if f is None else f'{f:.4f}'} MHz"
          + ("" if mine is None else f" (registers {mine:.4f})") + flag)


def read_clk_summary(path="/sys/kernel/debug/clk/clk_summary"):
    """Names of enabled clocks in the Linux clock tree below rpll (None if debugfs is not readable)."""
    try:
        with open(path) as f:
            lines = f.read().splitlines()
    except OSError:
        return None
    out, root_indent = [], None
    for ln in lines:
        parts = ln.split()
        if not parts or not parts[0][0].isalnum() or len(parts) < 2 or not parts[1].isdigit():
            continue
        indent = len(ln) - len(ln.lstrip())
        if parts[0] == "rpll":
            root_indent = indent
            continue
        if root_indent is not None:
            if indent <= root_indent:
                root_indent = None
            elif int(parts[1]) > 0:
                out.append(parts[0])
    return out


CCF_CLOCKS = ("iopll", "rpll", "rpll_to_fpd", "pl0_ref", "dp_audio_ref", "dp_stc_ref")


def read_ccf_rates(names=CCF_CLOCKS, root="/sys/kernel/debug/clk"):
    """{name: MHz or None} from debugfs clk_rate (the CCF's cached view, not the hardware)."""
    out = {}
    for n in names:
        try:
            with open(os.path.join(root, n, "clk_rate")) as f:
                out[n] = int(f.read().strip()) / 1e6
        except (OSError, ValueError):
            out[n] = None
    return out


# ---------------------------------------------------------------- planning
def _best_div(src_mhz, ceil_mhz, has_d1=True):
    """(d0, d1, f) with the highest f = src / (d0 d1) <= ceil, smallest d1 for a product; None if none."""
    if not src_mhz or src_mhz <= 0:
        return None
    best = None
    for d1 in range(1, 64 if has_d1 else 2):
        d0 = max(1, math.ceil(src_mhz / (d1 * ceil_mhz) - 1e-12))
        while d0 <= 63 and src_mhz / (d0 * d1) > ceil_mhz * (1 + EPS):
            d0 += 1
        if d0 > 63:
            continue
        f = src_mhz / (d0 * d1)
        if best is None or f > best[2] * (1 + EPS):
            best = (d0, d1, f)
    return best


def rpll_options(allow_inferred=False):
    """[(fbdiv, out_mhz, cfg_tuple, provenance)] with DIV2 = 1 and the DS925 VCO/output limits."""
    tab = dict(OBSERVED_CFG)
    if allow_inferred:
        tab.update(INFERRED_CFG)
    out = []
    for fb, cfg in sorted(tab.items()):
        vco = PS_REF_MHZ * fb
        o = vco / 2
        if VCO_MIN <= vco <= VCO_MAX and PLL_OUT_MIN <= o <= PLL_OUT_MAX:
            out.append((fb, o, cfg, "observed" if fb in OBSERVED_CFG else "inferred"))
    return out


def candidates(rd, ceil_mhz, use_rpll=False, reprogram_rpll=False, allow_inferred=False):
    """Every route to PL0 <= ceil_mhz: dicts with mhz, risk, src, div0, div1, rpll (None or fbdiv, cfg). RPLL is
    a source only with use_rpll (as it runs) or reprogram_rpll (also with a new FBDIV); IOPLL and DPLL_TO_LPD
    (DDR's PLL, never changed at run time) always."""
    plls = {n: pll_state(rd, n) for n in PLLS}
    cur = clock_state(rd, "pl0_ref", plls)
    out = []
    for src in ("iopll", "rpll", "dpll_to_lpd"):
        if src == "rpll" and not (use_rpll or reprogram_rpll or cur["src"] == "rpll"):
            continue
        st = plls["dpll" if src == "dpll_to_lpd" else src]
        if st["mhz"] is None or st["bypass"] or st["reset"] or not st["locked"]:
            continue  # only a running, locked PLL is a mux target
        f = source_mhz(rd, src, plls)
        b = _best_div(f, ceil_mhz)
        if b:
            out.append({"mhz": b[2], "risk": 0 if src == cur["src"] else 1, "src": src, "div0": b[0],
                        "div1": b[1], "src_mhz": f, "rpll": None})
    if reprogram_rpll:
        for fb, o, cfg, prov in rpll_options(allow_inferred):
            b = _best_div(o, ceil_mhz)
            if b:
                out.append({"mhz": b[2], "risk": 2 if prov == "observed" else 3, "src": "rpll", "div0": b[0],
                            "div1": b[1], "src_mhz": o, "rpll": {"fbdiv": fb, "cfg": cfg, "prov": prov}})
    return out


def choose(cands, min_gain_mhz=0.0):
    """Highest frequency; among equal frequencies (or within min_gain_mhz of a safer route) the lower risk."""
    if not cands:
        return None
    best = None
    for c in sorted(cands, key=lambda c: (c["risk"], -c["mhz"])):
        if best is None or c["mhz"] > best["mhz"] + max(min_gain_mhz, best["mhz"] * 1e-9):
            best = c
    # a reprogram that lands on the PLL's current setting is a plain source switch
    return best


# ---------------------------------------------------------------- preconditions
FW_NAME_PATH = "/sys/firmware/devicetree/base/fpga-full/firmware-name"
# Bitstreams known to have no AXI slave of ours and no PL-side logic Linux talks to: the Kria boot/fan design
# (its dtbo only sets firmware-name and the PL resets; measured 2026-11-22). The AXI ports may be unclocked in
# it, so IP_BASE is never read while it is loaded.
FOREIGN_IDLE_FW = ("k26-starter-kits",)
OUR_FW_HINTS = ("float", "smolvla", "int16")


def loaded_firmware_name(path=FW_NAME_PATH):
    """firmware-name of the last DT overlay applied to fpga-full (xmutil and PYNQ both apply one), or None.
    A bitstream written straight through fpga_manager's sysfs `firmware` attribute does not update it."""
    try:
        with open(path, "rb") as f:
            return f.read().split(b"\0")[0].decode(errors="replace").strip() or None
    except OSError:
        return None


def pl_idle_problems(rd, ip_base=IP_BASE, proc_root="/proc", fpga_state_path="/sys/class/fpga_manager/fpga0/state",
                     fw_name_path=FW_NAME_PATH, log=None):
    """Reasons the PL is not provably idle ([] = idle). The IP is read only when the FPGA manager reports a
    programmed fabric AND the loaded design is one of ours (an AXI read into an unprogrammed PL, or into a design
    whose HPM port has no clock, can hang the bus; a missing slave gives SIGBUS). Pass a safe_reader() so a bus
    error is reported instead of killing the process.
    The processes are checked first: while one of ENGINE_SCRIPTS runs, AP_CTRL is not read at all (its ap_done
    bit is clear-on-read, so reading it would steal the completion that process is polling for)."""
    probs = engine_processes(proc_root)
    note = log or (lambda *_a: None)
    try:
        with open(fpga_state_path) as f:
            state = f.read().strip()
    except OSError:
        state = None
    if state == "operating":
        fw = loaded_firmware_name(fw_name_path)
        if fw and any(k in fw for k in FOREIGN_IDLE_FW):
            note(f"PL holds {fw} (per {fw_name_path}): no float_top, AP_CTRL not read")
        elif probs:
            note("AP_CTRL not read: a PL user process runs (reading it would steal its ap_done)")
        elif fw and any(k in fw.lower() for k in OUR_FW_HINTS):
            try:
                ctrl = rd(ip_base)
            except Unreadable as e:
                ctrl = None
                probs.append(f"PL holds {fw} but float_top AP_CTRL is not readable: {e}")
            if ctrl is not None:
                if ctrl & 1:
                    probs.append(f"float_top AP_CTRL 0x{ctrl:08X}: ap_start is set (a run is in flight)")
                if not ctrl & 4:
                    probs.append(f"float_top AP_CTRL 0x{ctrl:08X}: ap_idle is 0")
        else:
            probs.append(f"PL holds an unrecognised design ({fw or 'firmware-name unreadable'}): AP_CTRL not read "
                         "(use --no-idle-check only if you know it is idle)")
    elif state is None:
        probs.append(f"{fpga_state_path} unreadable: cannot tell whether the PL is programmed (use --no-idle-check"
                     " only if you know it is idle)")
    return probs


def engine_processes(proc_root="/proc"):
    """["pid N runs X: ..."] for every process running one of ENGINE_SCRIPTS or a Jupyter kernel (plclock.py
    itself excluded, so the watchdog does not count)."""
    probs = []
    try:
        pids = [p for p in os.listdir(proc_root) if p.isdigit()]
    except OSError:
        pids = []
    me = str(os.getpid())
    for pid in sorted(pids, key=int):
        if pid == me:
            continue
        try:
            with open(os.path.join(proc_root, pid, "cmdline"), "rb") as f:
                cmd = f.read().replace(b"\0", b" ").decode(errors="replace")
        except OSError:
            continue
        if "plclock.py" in cmd:
            continue
        for s in ENGINE_SCRIPTS:
            if s in cmd:
                probs.append(f"pid {pid} runs {s}: stop it first ({cmd.strip()[:120]})")
        if JUPYTER_KERNEL in cmd:
            probs.append(f"pid {pid} is a Jupyter kernel: shut it down through the Jupyter API first"
                         f" ({cmd.strip()[:120]})")
    return probs


# ---------------------------------------------------------------- the writes
def _pl0_value(old, src_sel, d0, d1, clkact=1):
    v = old & ~(0x7 | (0x3F << 8) | (0x3F << 16) | (1 << 24))
    return v | src_sel | (d0 << 8) | (d1 << 16) | (clkact << 24)


def _sel_of(src):
    return {v: k for k, v in _IORD.items()}[src]


def move_pl0(regs, src, d0, d1, log=print):
    """PL0 -> src / (d0 d1) with no intermediate above max(before, after): raise the divisor product to cover
    both settings, switch the source, then set the final divisors (psu_init: the mux needs 4 cycles of both
    clocks, which hold since both sources run)."""
    old = regs.read(PL0_REF_CTRL)
    o_sel, o0, o1 = old & 7, (old >> 8) & 0x3F, (old >> 16) & 0x3F
    n_sel = _sel_of(src)
    if (o_sel, o0, o1, (old >> 24) & 1) == (n_sel, d0, d1, 1):
        return
    m0, m1 = max(o0, d0), max(o1, d1)
    steps = []
    if (m0, m1) != (o0, o1):
        steps.append(_pl0_value(old, o_sel, m0, m1, (old >> 24) & 1))
    if n_sel != o_sel:
        steps.append(_pl0_value(old, n_sel, m0, m1, (old >> 24) & 1))
    steps.append(_pl0_value(old, n_sel, d0, d1, 1))
    for v in steps:
        if v != regs.read(PL0_REF_CTRL):
            regs.write(PL0_REF_CTRL, v)
    log(f"PL0 -> {src} / ({d0} x {d1})")


def reprogram_rpll(regs, fbdiv, cfg, lock_timeout_s=0.05, log=print):
    """Bypass, reset, program, release, poll lock, un-bypass. Raises ClockError (RPLL left bypassed: its
    consumers run at PS_REF) when it does not lock."""
    ctrl_a, cfg_a, frac_a, st_a, bit = PLLS["rpll"]
    c = regs.read(ctrl_a)
    regs.write(ctrl_a, c | 0x8)  # BYPASS
    regs.write(ctrl_a, regs.read(ctrl_a) | 0x1)  # RESET
    cp, res, lfhf, dly, cnt = cfg
    cv = (regs.read(cfg_a) & ~CFG_MASK) | (dly << 25) | (cnt << 13) | (lfhf << 10) | (cp << 5) | res
    regs.write(cfg_a, cv)
    fr = regs.read(frac_a)
    if fr >> 31 & 1:
        regs.write(frac_a, fr & ~(1 << 31))  # integer mode
    c = regs.read(ctrl_a)
    c = (c & ~((0x7F << 8) | (1 << 16) | (0x7 << 20))) | (fbdiv << 8) | (1 << 16) | 0x9
    regs.write(ctrl_a, c)
    regs.write(ctrl_a, c & ~0x1)  # release RESET: the PLL locks
    t0 = time.monotonic()
    while not (regs.read(st_a) >> bit) & 1:
        if time.monotonic() - t0 > lock_timeout_s:
            raise ClockError(f"RPLL did not lock within {lock_timeout_s * 1e3:.0f} ms (FBDIV {fbdiv}); left bypassed")
    regs.write(ctrl_a, regs.read(ctrl_a) & ~0x8)  # un-BYPASS
    log(f"RPLL -> FBDIV {fbdiv} DIV2 1 = {PS_REF_MHZ * fbdiv / 2:.4f} MHz, locked")


def restore_rpll(regs, saved, lock_timeout_s=0.05, log=print):
    """Write back saved RPLL CTRL/CFG/FRAC with the same bypass/reset/lock order."""
    ctrl_a, cfg_a, frac_a, st_a, bit = PLLS["rpll"]
    regs.write(ctrl_a, regs.read(ctrl_a) | 0x8)
    regs.write(ctrl_a, regs.read(ctrl_a) | 0x1)
    regs.write(cfg_a, saved["rpll_cfg"])
    regs.write(frac_a, saved["rpll_frac"])
    regs.write(ctrl_a, saved["rpll_ctrl"] | 0x9)
    if saved["rpll_ctrl"] & 1:  # it was powered down: leave it so (still bypassed until the final write)
        regs.write(ctrl_a, saved["rpll_ctrl"])
        log("RPLL restored (powered down as before)")
        return
    regs.write(ctrl_a, (saved["rpll_ctrl"] | 0x8) & ~0x1)
    t0 = time.monotonic()
    while not (regs.read(st_a) >> bit) & 1:
        if time.monotonic() - t0 > lock_timeout_s:
            raise ClockError("RPLL did not relock with the saved configuration; left bypassed")
    regs.write(ctrl_a, saved["rpll_ctrl"])
    log("RPLL restored to the saved configuration")


def snapshot(rd):
    r = PLLS["rpll"]
    return {"time": time.strftime("%Y-%m-%d %H:%M:%S"), "pl0_ref_ctrl": rd(PL0_REF_CTRL), "rpll_ctrl": rd(r[0]),
            "rpll_cfg": rd(r[1]), "rpll_frac": rd(r[2]), "rpll_to_fpd_ctrl": rd(RPLL_TO_FPD_CTRL)}


def set_pl0_clock(regs, mhz, *, apply=False, allow_rpll=False, allow_rpll_reprogram=False,
                  allow_inferred_cfg=False, allow_rpll_users=(), allow_rpll_fractional=False,
                  min_gain_mhz=0.0, idle_check=True, pmu_check=True, save_path="/tmp/plclock_saved.json",
                  lock_timeout_s=0.05, idle_fn=None, clk_summary=None, log=print):
    """Set PL clock 0 to the highest reachable frequency <= mhz. Dry run (prints the register writes) unless
    apply. Returns {"mhz": read back, "plan": ..., "writes": [(addr, value)], "saved": path or None}.
    Raises ClockError and writes nothing when a precondition fails; refuses any result above mhz."""
    if not mhz > 0:
        raise ClockError(f"request {mhz!r} MHz")
    rd = regs.read
    f_now, cur = pl0_mhz(rd)
    cands = candidates(rd, mhz, allow_rpll, allow_rpll_reprogram, allow_inferred_cfg)
    plan = choose(cands, min_gain_mhz)
    if plan is None:
        raise ClockError(f"no reachable PL0 frequency <= {mhz} MHz")
    rp = plan["rpll"]
    plls = {n: pll_state(rd, n) for n in PLLS}
    if rp and plls["rpll"]["fbdiv"] == rp["fbdiv"] and plls["rpll"]["div2"] == 1 and not plls["rpll"]["frac_en"] \
            and not plls["rpll"]["bypass"] and not plls["rpll"]["reset"] and plls["rpll"]["locked"]:
        plan = dict(plan, rpll=None, risk=1)  # RPLL already runs there: a source switch only
        rp = None
    log(f"request <= {mhz} MHz; now {f_now:.4f} MHz ({cur['src']} / ({cur['div0']} x {cur['div1']}))")
    log(f"plan: {plan['mhz']:.4f} MHz = {plan['src']} {plan['src_mhz']:.4f} / ({plan['div0']} x {plan['div1']})"
        f"  [{RISK[plan['risk']]}]" + (f", RPLL FBDIV {rp['fbdiv']} ({rp['prov']} CFG {rp['cfg']})" if rp else ""))
    if plan["mhz"] > mhz * (1 + EPS):
        raise ClockError("internal: plan above the request")
    if plan["src"] == "rpll":
        users = [n for n, _, act, _ in rpll_consumers(rd, plls) if act]
        log("note: PL0 will follow RPLL; a driver that re-rates an RPLL consumer (" + (", ".join(users) or "none")
            + ") through Linux would move PL0 too: run `plclock.py verify` before each session")

    # preconditions (all before the first write)
    probs = []
    if idle_check:
        probs += (idle_fn or (lambda: pl_idle_problems(safe_reader(regs), log=log)))()
    new_fpd_div = None
    if rp:
        st = plls["rpll"]
        if st["bypass"] or st["reset"] or not st["locked"] or not st["mhz"]:
            probs.append(f"RPLL is not running locked ({st['note']}, lock {st['locked']}): its owner (the PMU"
                         " firmware) keeps it down; bringing it up behind the PMU is not done here")
        elif st["mhz"] / (plan["div0"] * plan["div1"]) > mhz * (1 + EPS):
            probs.append(f"if the PMU firmware ever restored RPLL's current {st['mhz']:.2f} MHz, PL0 would run at"
                         f" {st['mhz'] / (plan['div0'] * plan['div1']):.2f} MHz > {mhz}: refused")
        if st["frac_en"]:
            msg = (f"RPLL is in fractional mode (FRAC_CFG 0x{st['frac']:08X}, {st['mhz']:.4f} MHz: on the KR260 the"
                   " DisplayPort audio driver sets it for 22.5792 MHz); the reprogram also writes RPLL_FRAC_CFG"
                   f" (FRAC_EN 0, 0x{PLLS['rpll'][2]:08X}) and DP audio loses its exact rate until restore")
            if allow_rpll_fractional:
                log("accepted: " + msg)
            else:
                probs.append(msg + " (--allow-rpll-fractional to accept)")
        if st["pre_src"] != 0 or st["post_src"] != 0:
            probs.append("RPLL PRE_SRC/POST_SRC is not PS_REF_CLK")
        if pmu_check:
            routed, raw, bad = pmu_rpll_error_routing(safe_reader(regs))
            if routed:
                probs.append(f"PMU routes the RPLL lock-loss error to {routed} "
                             f"({ {k: None if v is None else hex(v) for k, v in raw.items()} }); this tool's RPLL"
                             " reset drops the lock without the PMU firmware's own masking (pm_pll.c), so it"
                             " would trigger that action")
            if bad:
                probs.append("PMU_GLOBAL error routing is not readable from the APU (" + ", ".join(bad) + "): what"
                             " the PMU does on the RPLL lock loss this reset causes is unknown (EM_ERR_ID_PLL_LOCK"
                             " is PSERR if the firmware has ENABLE_EM; see PMU_ERR) (--skip-pmu-check to accept)")
        o_new = PS_REF_MHZ * rp["fbdiv"] / 2
        fpd_old = (rd(RPLL_TO_FPD_CTRL) >> 8) & 0x3F
        new_fpd_div = max(fpd_old, math.ceil(o_new / XDOM_MAX_MHZ - 1e-12), 1)
        if new_fpd_div > 63:
            probs.append("RPLL_TO_FPD divisor would exceed 63")
        allowed = {u.strip() for u in allow_rpll_users if u.strip()}
        users = [(n, via, act, f) for n, via, act, f in rpll_consumers(rd, plls) if act]
        if clk_summary:  # Linux's view (its names differ from the register names): reported, not decisive
            log("Linux CCF: enabled clocks under rpll: " + ", ".join(clk_summary))
        for n, via, _, f in users:
            ratio = o_new / st["mhz"] if st["mhz"] else float("nan")
            if via == "rpll_to_fpd":
                ratio *= fpd_old / new_fpd_div
            msg = (f"active RPLL consumer {n} (via {via}): {('?' if f is None else f'{f:.2f}')} -> "
                   f"{('?' if f is None else f'{f * ratio:.2f}')} MHz")
            if n in allowed:
                log("accepted: " + msg)
            else:
                probs.append(msg + " (name it in allow_rpll_users to accept)")
    if probs:
        raise ClockError("refused, nothing written:\n  - " + "\n  - ".join(probs))

    w = regs if apply else DryRun(regs)
    saved = None
    if apply and save_path:
        snap = snapshot(rd)
        with open(save_path, "w") as f:
            json.dump(snap, f, indent=1)
        saved = save_path
        log(f"saved the original registers to {save_path} (undo: plclock.py restore {save_path})")
    if rp:
        if cur["src"] == "rpll":  # park PL0 on IOPLL at a step <= the request before touching RPLL
            io = plls["iopll"]
            b = _best_div(io["mhz"], min(mhz, f_now))
            if b is None:
                raise ClockError("cannot park PL0 on IOPLL")
            move_pl0(w, "iopll", b[0], b[1], log)
        if new_fpd_div != (rd(RPLL_TO_FPD_CTRL) >> 8) & 0x3F:
            v = w.read(RPLL_TO_FPD_CTRL)
            w.write(RPLL_TO_FPD_CTRL, (v & ~(0x3F << 8)) | (new_fpd_div << 8))
            log(f"RPLL_TO_FPD divisor -> {new_fpd_div} (<= {XDOM_MAX_MHZ:g} MHz)")
        try:
            reprogram_rpll(w, rp["fbdiv"], rp["cfg"], lock_timeout_s, log)
        except ClockError:
            if apply and saved:
                try:
                    restore_rpll(w, snapshot_from(saved), lock_timeout_s, log)
                except ClockError as e2:
                    log(f"restore failed too: {e2}")
            raise
    move_pl0(w, plan["src"], plan["div0"], plan["div1"], log)

    got, c = pl0_mhz(w.read)
    if got > mhz * (1 + EPS):
        raise ClockError(f"read back {got:.4f} MHz is above the {mhz} MHz asked for")
    if abs(got - plan["mhz"]) > plan["mhz"] * 1e-9 or c["div0"] != plan["div0"] or c["div1"] != plan["div1"]:
        raise ClockError(f"read back {got:.4f} MHz ({c}) differs from the plan {plan['mhz']:.4f}")
    if rp:
        st = pll_state(w.read, "rpll")
        if not st["locked"] or st["bypass"] or st["fbdiv"] != rp["fbdiv"] or st["frac_en"]:
            raise ClockError(f"RPLL read back {st}")
    log(f"PL0 read back {got:.4f} MHz{'' if apply else ' (dry run: planned state)'}")
    return {"mhz": got, "plan": plan, "writes": getattr(w, "writes", None), "saved": saved}


def snapshot_from(path):
    with open(path) as f:
        return json.load(f)


def restore(regs, saved, lock_timeout_s=0.05, log=print, idle_fn=None, idle_check=True):
    """Undo set_pl0_clock: PL0 first goes to IOPLL (at the saved setting if it was on IOPLL, else the step <=
    its current frequency), then RPLL and RPLL_TO_FPD get their saved values, then PL0 its saved value."""
    if idle_check:
        probs = (idle_fn or (lambda: pl_idle_problems(safe_reader(regs), log=log)))()
        if probs:
            raise ClockError("refused, nothing written:\n  - " + "\n  - ".join(probs))
    rd = regs.read
    f_now, cur = pl0_mhz(rd)
    old = saved["pl0_ref_ctrl"]
    o_src = _IORD.get(old & 7)
    io = pll_state(rd, "iopll")["mhz"]
    if o_src == "iopll":
        park = ((old >> 8) & 0x3F, (old >> 16) & 0x3F)
        if io / (park[0] * park[1]) > f_now * (1 + EPS):  # never faster than now while RPLL changes
            b = _best_div(io, f_now)
            park = (b[0], b[1])
    else:
        b = _best_div(io, f_now)
        park = (b[0], b[1])
    move_pl0(regs, "iopll", park[0], park[1], log)
    r = PLLS["rpll"]
    if (rd(r[0]), rd(r[1]), rd(r[2])) != (saved["rpll_ctrl"], saved["rpll_cfg"], saved["rpll_frac"]):
        restore_rpll(regs, saved, lock_timeout_s, log)
    if rd(RPLL_TO_FPD_CTRL) != saved["rpll_to_fpd_ctrl"]:
        regs.write(RPLL_TO_FPD_CTRL, saved["rpll_to_fpd_ctrl"])
    if o_src:
        move_pl0(regs, o_src, (old >> 8) & 0x3F, (old >> 16) & 0x3F, log)
    if rd(PL0_REF_CTRL) != old:
        regs.write(PL0_REF_CTRL, old)
    got = pl0_mhz(rd)[0]
    log(f"restored: PL0 {got:.4f} MHz")
    return got


def verify(rd, ceil_mhz):
    """PL0 frequency from the registers; raises ClockError above ceil_mhz or when its PLL is not locked."""
    got, c = pl0_mhz(rd)
    pll = "dpll" if c["src"] == "dpll_to_lpd" else c["src"]
    st = pll_state(rd, pll)
    if st["bypass"] or st["reset"] or not st["locked"]:
        raise ClockError(f"PL0's PLL {pll} is not running locked: {st['note']} lock {st['locked']}")
    if got > ceil_mhz * (1 + EPS):
        raise ClockError(f"PL0 is {got:.4f} MHz, above {ceil_mhz} MHz")
    return got


def park(regs, ceil_mhz, log=print):
    """Emergency: PL0 -> the highest IOPLL step <= ceil_mhz (IOPLL 1000 MHz on the KR260: 200 MHz for any ceiling
    in 200..249). No idle check: a lower clock is always inside timing, and the PL0 mux switches glitch-free
    (move_pl0: at most 3 writes, none above max(before, after)). RPLL is left as it is (restore undoes it later,
    with the PL idle). Raises ClockError if IOPLL is not running locked. Returns the new PL0 MHz."""
    rd = regs.read
    io = pll_state(rd, "iopll")
    if io["mhz"] is None or io["bypass"] or io["reset"] or not io["locked"]:
        raise ClockError(f"IOPLL is not running locked ({io['note']}, lock {io['locked']}): cannot park PL0")
    b = _best_div(io["mhz"], ceil_mhz)
    if b is None:
        raise ClockError(f"no IOPLL step <= {ceil_mhz} MHz")
    move_pl0(regs, "iopll", b[0], b[1], log)
    got = verify(rd, ceil_mhz)
    log(f"PL0 parked on IOPLL / ({b[0]} x {b[1]}) = {got:.4f} MHz")
    return got


def watchdog(regs, ceil_mhz, interval_s=1.0, iterations=None, sleep=time.sleep, log=print, heartbeat_s=60.0):
    """Every interval_s: verify(PL0 <= ceil_mhz, its PLL running locked) from the registers. On the first failure
    (or any error reading them) park PL0 once on IOPLL (park) and return "parked"; a human decides what next.
    Returns "stopped" after `iterations` passes (selftest) or on KeyboardInterrupt / SIGTERM. Reads only CRL/CRF
    clock registers, never the PL, so it is safe while the engine runs. Limits: it sees the registers, not the
    clock itself (the list selftest's clock_check measures that); reaction time <= interval_s + a few ms; it dies
    with the board (a PS hang stops it too); it does not see the PMU error routing."""
    n, last_beat = 0, time.monotonic()
    log(f"watchdog: PL0 <= {ceil_mhz} MHz with its PLL locked, every {interval_s:g} s; on failure park on IOPLL"
        " once and exit 3")
    try:
        while iterations is None or n < iterations:
            try:
                got = verify(regs.read, ceil_mhz)
            except Exception as e:  # noqa: BLE001 - any failure to prove the clock parks it
                log(f"watchdog {time.strftime('%H:%M:%S')}: {type(e).__name__}: {e}: parking")
                try:
                    park(regs, ceil_mhz, log)
                except Exception as e2:  # noqa: BLE001
                    log(f"watchdog: PARK FAILED: {type(e2).__name__}: {e2}")
                    return "park-failed"
                return "parked"
            n += 1
            if time.monotonic() - last_beat >= heartbeat_s:
                last_beat = time.monotonic()
                log(f"watchdog {time.strftime('%H:%M:%S')}: PL0 {got:.4f} MHz ok ({n} checks)")
            sleep(interval_s)
    except KeyboardInterrupt:
        pass
    log(f"watchdog stopped after {n} checks")
    return "stopped"


def reachable_table(lo, hi, iopll_mhz=1500.0, rpll_now_mhz=None, dpll_to_lpd_mhz=None, allow_inferred=False):
    """All PL0 frequencies in [lo, hi] per route (for the analysis): [(mhz, route, detail)]."""
    rows = []
    srcs = [("iopll", iopll_mhz, None)]
    if rpll_now_mhz:
        srcs.append(("rpll (as is)", rpll_now_mhz, None))
    if dpll_to_lpd_mhz:
        srcs.append(("dpll_to_lpd", dpll_to_lpd_mhz, None))
    for fb, o, cfg, prov in rpll_options(allow_inferred=True if allow_inferred else False):
        srcs.append((f"rpll FBDIV {fb} ({prov})", o, cfg))
    for name, f, _ in srcs:
        seen = set()
        for d1 in range(1, 64):
            for d0 in range(1, 64):
                v = f / (d0 * d1)
                if lo - EPS <= v <= hi + EPS and round(v, 6) not in seen:
                    seen.add(round(v, 6))
                    rows.append((v, name, f"{f:.4f} / ({d0} x {d1})"))
    rows.sort(key=lambda r: (-r[0], r[1]))
    return rows


# ---------------------------------------------------------------- host self-test (register-file mock)
def replay_psu_init_tcl(text):
    """Final register values written by psu_init.tcl in its execution order (mask_write lines only)."""
    import re

    order = ["psu_mio_init_data", "psu_peripherals_pre_init_data", "psu_pll_init_data", "psu_clock_init_data",
             "psu_ddr_init_data", "psu_peripherals_init_data", "psu_resetin_init_data", "psu_serdes_init_data",
             "psu_resetout_init_data", "psu_peripherals_powerdwn_data"]
    blocks = dict(re.findall(r"^set (\w+) \{(.*?)^\}", text, re.S | re.M))
    regs = {}
    for b in order:
        for a, m, v in re.findall(r"mask_write (0[xX][0-9a-fA-F]+) (0[xX][0-9a-fA-F]+) (0[xX][0-9a-fA-F]+)",
                                  blocks.get(b, "")):
            a, m, v = int(a, 16), int(m, 16), int(v, 16)
            regs[a] = (regs.get(a, 0) & ~m) | (v & m)
    return regs


# The clock registers this design's psu_init.tcl (vivado_tp4, KR260 SOM preset) leaves, replayed by
# replay_psu_init_tcl; used when that file is not on disk. PL0 is set to IOPLL / 6 as the board runs it.
PSU_SNAPSHOT = {
    0xFD1A0020: 0x00015000, 0xFD1A0024: 0x7E4B0C62, 0xFD1A0028: 0x80000033, 0xFD1A002C: 0x00014000,
    0xFD1A0030: 0x7E4B0C62, 0xFD1A0038: 0x00015A00, 0xFD1A003C: 0x7E4B0C82, 0xFD1A0048: 0x00000300,
    0xFD1A004C: 0x00000200, 0xFD1A0050: 0x00000300, 0xFD1A0060: 0x03000100, 0xFD1A0068: 0x01000200,
    0xFD1A0070: 0x01010500, 0xFD1A0074: 0x01011603, 0xFD1A007C: 0x01011403, 0xFD1A0080: 0x00000200,
    0xFD1A0084: 0x07000100, 0xFD1A00B8: 0x01000203, 0xFD1A00BC: 0x01000300, 0xFD1A00C0: 0x01000203,
    0xFD1A00C4: 0x01000502, 0xFD1A00F8: 0x00000200, 0xFF5E0020: 0x00015A00, 0xFF5E0024: 0x7E4B0C82,
    0xFF5E0030: 0x00014000, 0xFF5E0034: 0x7E4B0C62, 0xFF5E0044: 0x00000300, 0xFF5E0048: 0x00000200,
    0xFF5E0068: 0x01010C00, 0xFF5E0080: 0x01010800, 0xFF5E0090: 0x01000200, 0xFF5E009C: 0x01000602,
    0xFF5E00A4: 0x01000800, 0xFF5E00A8: 0x01000302, 0xFF5E00AC: 0x01000F02, 0xFF5E00B0: 0x01000602,
    0xFF5E00B8: 0x01000302, 0xFF5E00C0: 0x01010600, 0xFF5E00C4: 0x01010F00, 0xFF5E0104: 0x00000000,
    0xFF5E0108: 0x01011E02, 0xFF5E0128: 0x01000F00,
}
# The K26 SOM boot configuration as Xilinx ships it (Vivado 2022.2 zynqmp_fsbl/misc/som/psu_init.c, the same PLLs
# as u-boot-xlnx board/xilinx/zynqmp/zynqmp-sm-k26-revA): IOPLL 1000 MHz (FBDIV 60), not the 1500 MHz of this
# design's PS preset. The board's Linux runs on the boot firmware's PS configuration (the bitstream only programs
# the PL), so whichever of the two the KR260 has is UNKNOWN until `survey`. PL0 set to IOPLL / 4 = 250 here.
SOM_SNAPSHOT = {
    0xFD1A0020: 0x00015000, 0xFD1A0024: 0x7E4B0C62, 0xFD1A0028: 0x80000033, 0xFD1A002C: 0x00014000,
    0xFD1A0030: 0x7E4B0C62, 0xFD1A0038: 0x00015A00, 0xFD1A003C: 0x7E4B0C82, 0xFD1A0048: 0x00000300,
    0xFD1A004C: 0x00000200, 0xFD1A0050: 0x00000300, 0xFD1A0060: 0x03000100, 0xFD1A0068: 0x01000200,
    0xFD1A0070: 0x01010500, 0xFD1A0074: 0x01011603, 0xFD1A007C: 0x01011403, 0xFD1A0080: 0x00000200,
    0xFD1A0084: 0x07000100, 0xFD1A00B8: 0x01000203, 0xFD1A00BC: 0x01000300, 0xFD1A00C0: 0x01000203,
    0xFD1A00C4: 0x01000502, 0xFD1A00F8: 0x00000200, 0xFF5E0020: 0x00013C00, 0xFF5E0024: 0x7E4E2C62,
    0xFF5E0030: 0x00014000, 0xFF5E0034: 0x7E4B0C62, 0xFF5E0044: 0x00000200, 0xFF5E0048: 0x00000200,
    0xFF5E0068: 0x01010800, 0xFF5E0078: 0x01010A00, 0xFF5E0080: 0x01010500, 0xFF5E0090: 0x01000200,
    0xFF5E009C: 0x01000402, 0xFF5E00A4: 0x01000500, 0xFF5E00A8: 0x01000202, 0xFF5E00AC: 0x01000A02,
    0xFF5E00B0: 0x01000402, 0xFF5E00B8: 0x01000202, 0xFF5E00C0: 0x01010400, 0xFF5E00C4: 0x01010A00,
    0xFF5E0104: 0x00000000, 0xFF5E0108: 0x01011402, 0xFF5E0124: 0x01010A00, 0xFF5E0128: 0x01000A00,
}
# The KR260 as MEASURED on 2026-11-22 (Kria boot firmware + Ubuntu 22.04 kernel 5.15.0-1027-xilinx-zynqmp, PL
# holding k26-starter-kits, desktop disabled): every register plclock reads, each read alone in a subprocess.
# IOPLL 1000 MHz (FBDIV 60), RPLL FBDIV 65 FRACTIONAL (FRAC_CFG 0x80000731 -> 1083.8015 MHz, set by Linux for
# dp_audio_ref = 22.5792 MHz through RPLL_TO_FPD / 48), VPLL powered down, PL0 IOPLL / 4 = 250 MHz (a PYNQ
# direct write: the CCF still says 100). The five PMU_GLOBAL error registers SIGBUS (BOARD_UNREADABLE).
BOARD_SNAPSHOT = {
    0xFD1A0020: 0x00015000, 0xFD1A0024: 0x7E4B0C62, 0xFD1A0028: 0x80000033, 0xFD1A002C: 0x00014000,
    0xFD1A0030: 0x7E4B0C62, 0xFD1A0034: 0x00000000, 0xFD1A0038: 0x00013609, 0xFD1A003C: 0x7E4B0C82,
    0xFD1A0040: 0x00000000, 0xFD1A0044: 0x0000003B, 0xFD1A0048: 0x00000300, 0xFD1A004C: 0x00000200,
    0xFD1A0050: 0x00000300, 0xFD1A0060: 0x03000100, 0xFD1A0064: 0x00002500, 0xFD1A0068: 0x01000200,
    0xFD1A0070: 0x00010300, 0xFD1A0074: 0x01010103, 0xFD1A007C: 0x01140103, 0xFD1A0080: 0x01000200,
    0xFD1A0084: 0x00000100, 0xFD1A00A0: 0x01000C03, 0xFD1A00B4: 0x01000C03, 0xFD1A00B8: 0x00000203,
    0xFD1A00BC: 0x01000300, 0xFD1A00C0: 0x01000203, 0xFD1A00C4: 0x01000502, 0xFD1A00F8: 0x00000200,
    0xFF5E0020: 0x00013C00, 0xFF5E0024: 0x7E4E2C62, 0xFF5E0028: 0x00000000, 0xFF5E0030: 0x00014100,
    0xFF5E0034: 0x7E4B0C62, 0xFF5E0038: 0x80000731, 0xFF5E0040: 0x0000001B, 0xFF5E0044: 0x00000200,
    0xFF5E0048: 0x00003000, 0xFF5E004C: 0x02190200, 0xFF5E0050: 0x06011800, 0xFF5E0054: 0x06011800,
    0xFF5E0058: 0x02011800, 0xFF5E005C: 0x02011800, 0xFF5E0060: 0x02040100, 0xFF5E0064: 0x02040100,
    0xFF5E0068: 0x01010800, 0xFF5E006C: 0x01000F00, 0xFF5E0070: 0x01000F00, 0xFF5E0074: 0x01001800,
    0xFF5E0078: 0x01010A00, 0xFF5E007C: 0x01001800, 0xFF5E0080: 0x00010500, 0xFF5E0084: 0x01012000,
    0xFF5E0088: 0x01012000, 0xFF5E0090: 0x01000200, 0xFF5E009C: 0x01000402, 0xFF5E00A0: 0x01000800,
    0xFF5E00A4: 0x00000500, 0xFF5E00A8: 0x01000202, 0xFF5E00AC: 0x01000A02, 0xFF5E00B0: 0x01000402,
    0xFF5E00B4: 0x00052000, 0xFF5E00B8: 0x00000202, 0xFF5E00C0: 0x01010400, 0xFF5E00C4: 0x01010F00,
    0xFF5E00C8: 0x01010A00, 0xFF5E00CC: 0x01010A00, 0xFF5E0100: 0x01040100, 0xFF5E0104: 0x00000000,
    0xFF5E0108: 0x01011402, 0xFF5E0120: 0x01000500, 0xFF5E0124: 0x00010A00, 0xFF5E0128: 0x01000A00
}
BOARD_UNREADABLE = tuple(PMU_ERR.values())
PROTECTED = {a for n, (c, g, f, s, _) in PLLS.items() if n != "rpll" for a in (c, g, f)} | \
    {a for n, (a, _) in XDOM.items() if n != "rpll_to_fpd"} | \
    {a for n, (a, *_r) in CLOCKS.items() if n != "pl0_ref"} | set(PMU_ERR.values())


class MockRegs:
    """Register file with a PLL lock model and invariant checks on every write."""

    def __init__(self, init, lock_after=2, ceiling=None, unreadable=()):
        self.unreadable = set(unreadable)
        self.r = dict(init)
        self.r.setdefault(CRL + 0x40, 0)
        self.r.setdefault(CRF + 0x44, 0)
        for k in ("INT_MASK_2", "POR_MASK_2", "SRST_MASK_2", "SIG_MASK_2"):
            self.r.setdefault(PMU_ERR[k], 0xFFFFFFFF)  # masked
        self.r.setdefault(PMU_ERR["EN_2"], 0)
        self.r.setdefault(IP_BASE, 0x4)  # ap_idle
        self.lock_after, self.polls, self.writes = lock_after, None, []
        self.ceiling, self.f0 = ceiling, None
        self._relock()
        for n in ("iopll", "apll", "dpll", "vpll"):
            st_a, bit = PLLS[n][3], PLLS[n][4]
            if not self.r[PLLS[n][0]] & 1:
                self.r[st_a] |= 1 << bit
        self.f0 = pl0_mhz(self.read)[0]

    def _relock(self):
        c = self.r.get(PLLS["rpll"][0], 0)
        if not c & 1:
            self.r[CRL + 0x40] |= 2

    def probe(self, addr):
        return self.read(addr)

    def read(self, addr):
        if addr in self.unreadable:  # what /dev/mem does on the KR260 for PMU_GLOBAL: SIGBUS
            raise Unreadable(addr, "signal 7 (SIGBUS) [mock]")
        if addr == CRL + 0x40 and self.polls is not None:
            self.polls += 1
            if self.lock_after >= 0 and self.polls >= self.lock_after:
                self.r[addr] |= 2
                self.polls = None
        return self.r.get(addr, 0)

    def write(self, addr, value):
        assert addr not in PROTECTED, f"write to protected {reg_name(addr)}"
        ra = PLLS["rpll"]
        before = self.r.get(ra[0], 0)
        if addr in (ra[1], ra[2]) or (addr == ra[0] and (value ^ before) & ((0x7F << 8) | (1 << 16) | (7 << 20))):
            assert before & 0x9 == 0x9, f"RPLL {reg_name(addr)} changed without BYPASS+RESET (ctrl 0x{before:08X})"
        self.writes.append((addr, value))
        self.r[addr] = value & 0xFFFFFFFF
        if addr == ra[0]:
            if value & 1:
                self.r[CRL + 0x40] &= ~2
                self.polls = None
            elif before & 1:
                self.polls = 0
                if self.lock_after == 0:
                    self.r[CRL + 0x40] |= 2
                    self.polls = None
        self._check()

    def _check(self):
        st = pll_state(self.read_raw, "rpll")
        pl0 = self.r[PL0_REF_CTRL]
        if pl0 & 7 == 2:
            assert not st["bypass"] and not st["reset"] and st["locked"], "PL0 on an RPLL that is not running"
        if not st["bypass"] and not st["reset"]:
            assert PLL_OUT_MIN - EPS <= st["mhz"] <= PLL_OUT_MAX + EPS, st
            assert source_mhz(self.read_raw, "rpll_to_fpd") <= XDOM_MAX_MHZ + EPS, "RPLL_TO_FPD above 533"
        f = pl0_mhz(self.read_raw)[0]
        lim = max(self.f0, self.ceiling or 0)
        assert f <= lim * (1 + EPS), f"PL0 transient {f:.3f} MHz above {lim:.3f}"

    def read_raw(self, addr):
        return self.r.get(addr, 0)


def _selftest():
    import io

    quiet = lambda *a, **k: None  # noqa: E731
    here = os.path.dirname(os.path.abspath(__file__))
    psu = os.path.join(here, "..", "hls", "build", "vivado_tp4", "float_kr260.gen", "sources_1", "bd", "float",
                       "ip", "float_zynq_0", "psu_init.tcl")
    base = dict(PSU_SNAPSHOT)
    if os.path.exists(psu):
        with open(psu) as f:
            rep = replay_psu_init_tcl(f.read())
        rep[PL0_REF_CTRL] = (rep[PL0_REF_CTRL] & ~(0x3F << 8)) | (6 << 8)
        for a, v in PSU_SNAPSHOT.items():
            assert rep.get(a) == v, f"snapshot drift at {reg_name(a)}: 0x{rep.get(a, 0):08X} vs 0x{v:08X}"
        print(f"psu_init.tcl replay matches the built-in snapshot ({len(PSU_SNAPSHOT)} clock registers)")
    idle = lambda: []  # noqa: E731
    n_ok = 0

    def mk(**k):
        return MockRegs(base, **k)

    # survey of the design's PS configuration
    m = mk()
    s = survey(m.read)
    assert abs(s["plls"]["iopll"]["mhz"] - 1500) < 1e-6 and abs(s["plls"]["rpll"]["mhz"] - 3200 / 3) < 1e-6
    assert abs(s["plls"]["dpll"]["mhz"] - 3200 / 3) < 1e-6 and abs(s["plls"]["vpll"]["mhz"] - 1500) < 1e-6
    assert s["clocks"]["ddr"]["src"] == "dpll" and s["clocks"]["acpu"]["src"] == "apll"
    assert sorted(n for n, *_ in rpll_consumers(m.read)) == ["dp_audio_ref", "dp_stc_ref"]
    assert abs(pl0_mhz(m.read)[0] - 250) < 1e-6
    print_survey(s, io.StringIO())
    n_ok += 1

    # 250: already there, no write; 237 without RPLL: IOPLL / 7; RPLL as is (1066.67 / 5 = 213.3) loses
    m = mk(ceiling=250)
    r = set_pl0_clock(m, 250, apply=True, idle_fn=idle, save_path=None, log=quiet)
    assert abs(r["mhz"] - 250) < 1e-6 and m.writes == []
    m = mk(ceiling=237)
    r = set_pl0_clock(m, 237, apply=True, idle_fn=idle, save_path=None, log=quiet)
    assert abs(r["mhz"] - 1500 / 7) < 1e-6 and r["plan"]["risk"] == 0 and m.writes
    assert all(a == PL0_REF_CTRL for a, _ in m.writes)
    n_ok += 1

    # RPLL with observed helper data: 222.22 (FBDIV 80 / 6); DP audio/STC are active RPLL users -> refused
    m = mk(ceiling=237)
    try:
        set_pl0_clock(m, 237, apply=True, allow_rpll_reprogram=True, idle_fn=idle, save_path=None, log=quiet)
        raise AssertionError("active RPLL consumers must refuse")
    except ClockError as e:
        assert "dp_audio_ref" in str(e) and m.writes == []
    tmp = os.path.join(os.environ.get("TEMP", "/tmp"), f"plclock_selftest_{os.getpid()}.json")
    m = mk(ceiling=237)
    r = set_pl0_clock(m, 237, apply=True, allow_rpll_reprogram=True, allow_rpll_users=("dp_audio_ref", "dp_stc_ref"),
                      idle_fn=idle, save_path=tmp, log=quiet)
    assert abs(r["mhz"] - 4000 / 18) < 1e-6 and r["plan"]["rpll"]["fbdiv"] == 80
    assert (m.r[RPLL_TO_FPD_CTRL] >> 8) & 0x3F == 3  # 1333 / 3 = 444 <= 533
    assert verify(m.read, 237) < 237
    # undo
    got = restore(m, snapshot_from(tmp), log=quiet, idle_fn=idle)
    assert abs(got - 250) < 1e-6
    for a, v in base.items():
        assert m.r.get(a, 0) == v, f"restore left {reg_name(a)} 0x{m.r.get(a, 0):08X} (was 0x{v:08X})"
    n_ok += 1

    # inferred band: 236.67 (FBDIV 71 / 5); dry run writes nothing and its write list equals the real one
    m = mk(ceiling=237)
    out = io.StringIO()
    old_stdout, sys.stdout = sys.stdout, out
    try:
        dr = set_pl0_clock(m, 237, apply=False, allow_rpll_reprogram=True, allow_inferred_cfg=True,
                           allow_rpll_users=("dp_audio_ref", "dp_stc_ref"), idle_fn=idle, log=quiet)
    finally:
        sys.stdout = old_stdout
    assert m.writes == [] and "[dry-run] write 0xFF5E0030" in out.getvalue()
    assert abs(dr["mhz"] - 1183.3333333 / 5) < 1e-4 and dr["plan"]["rpll"]["fbdiv"] == 71
    m2 = mk(ceiling=237)
    r = set_pl0_clock(m2, 237, apply=True, allow_rpll_reprogram=True, allow_inferred_cfg=True,
                      allow_rpll_users=("dp_audio_ref", "dp_stc_ref"), idle_fn=idle, save_path=None, log=quiet)
    assert r["mhz"] == dr["mhz"] and m2.writes == dr["writes"], (m2.writes, dr["writes"])
    # again from PL0 on RPLL: idempotent (no write); a new request re-parks on IOPLL before the reprogram
    n = len(m2.writes)
    set_pl0_clock(m2, 237, apply=True, allow_rpll_reprogram=True, allow_inferred_cfg=True,
                  allow_rpll_users=("dp_audio_ref", "dp_stc_ref"), idle_fn=idle, save_path=None, log=quiet)
    assert len(m2.writes) == n
    m2.ceiling = 247
    r = set_pl0_clock(m2, 247, apply=True, allow_rpll_reprogram=True, allow_inferred_cfg=True,
                      allow_rpll_users=("dp_audio_ref", "dp_stc_ref"), idle_fn=idle, save_path=None, log=quiet)
    assert abs(r["mhz"] - 1233.3333333 / 5) < 1e-4  # FBDIV 74
    n_ok += 1

    # refusals: busy PL, PMU error routing, fractional RPLL, lock failure (restored, PL0 still <= request)
    m = mk(ceiling=237)
    m.r[IP_BASE] = 0x1
    try:
        set_pl0_clock(m, 237, apply=True, idle_fn=lambda: pl_idle_problems(
            m.probe, proc_root="/nonexistent", fpga_state_path=_tmpfile("operating"),
            fw_name_path=_tmpfile("float_tp4_v4ip.bin\0", "fw0")), log=quiet)
        raise AssertionError("busy PL must refuse")
    except ClockError as e:
        assert "ap_start" in str(e) and m.writes == []
    m = mk(ceiling=237)
    m.r[PMU_ERR["SRST_MASK_2"]] &= ~RPLL_ERR_BIT
    try:
        set_pl0_clock(m, 237, apply=True, allow_rpll_reprogram=True, allow_rpll_users=("dp_audio_ref", "dp_stc_ref"),
                      idle_fn=idle, log=quiet)
        raise AssertionError("PMU routing must refuse")
    except ClockError as e:
        assert "SRST" in str(e) and m.writes == []
    m = mk(ceiling=237)
    m.r[PLLS["rpll"][2]] = 0x80001000
    try:
        set_pl0_clock(m, 237, apply=True, allow_rpll_reprogram=True, allow_rpll_users=("dp_audio_ref", "dp_stc_ref"),
                      idle_fn=idle, log=quiet)
        raise AssertionError("fractional RPLL must refuse")
    except ClockError as e:
        assert "fractional" in str(e) and m.writes == []
    m = mk(ceiling=237, lock_after=-1)
    tmp2 = tmp + ".2"
    try:
        set_pl0_clock(m, 237, apply=True, allow_rpll_reprogram=True, allow_rpll_users=("dp_audio_ref", "dp_stc_ref"),
                      idle_fn=idle, save_path=tmp2, lock_timeout_s=0.002, log=quiet)
        raise AssertionError("no lock must raise")
    except ClockError as e:
        assert "did not" in str(e)
    assert m.r[PL0_REF_CTRL] & 7 == 0 and pl0_mhz(m.read)[0] <= 250 + 1e-9  # PL0 never left IOPLL
    n_ok += 1

    # a register that ignores writes: the read-back check refuses (the clock is not what was planned)
    class Stuck(MockRegs):
        def write(self, addr, value):
            if addr == PL0_REF_CTRL:
                self.writes.append((addr, value))
                return
            super().write(addr, value)

    m = Stuck(base, ceiling=237)
    try:
        set_pl0_clock(m, 237, apply=True, idle_fn=idle, save_path=None, log=quiet)
        raise AssertionError("stuck register must raise")
    except ClockError as e:
        assert "read back" in str(e)
    # verify refuses above the ceiling; an unreachable request refuses
    try:
        verify(mk().read, 249.9)
        raise AssertionError("verify must refuse 250 > 249.9")
    except ClockError:
        pass
    n_ok += 1

    # the K26 SOM boot configuration (IOPLL 1000 MHz): 214.29 does not exist there. Without RPLL: 200 (/5);
    # with RPLL as it runs: 213.33 (1066.67 / 5, a source switch, no PLL write); reprogrammed: 222.22 / 236.67
    som = lambda **k: MockRegs(SOM_SNAPSHOT, **k)  # noqa: E731
    assert abs(pl0_mhz(som().read)[0] - 250) < 1e-6
    m = som(ceiling=237)
    r = set_pl0_clock(m, 237, apply=True, idle_fn=idle, save_path=None, log=quiet)
    assert abs(r["mhz"] - 200) < 1e-6 and r["plan"]["src"] == "iopll"
    m = som(ceiling=214.3)
    r = set_pl0_clock(m, 214.3, apply=True, allow_rpll=True, idle_fn=idle, save_path=None, log=quiet)
    assert abs(r["mhz"] - 3200 / 15) < 1e-6 and r["plan"]["risk"] == 1
    assert all(a == PL0_REF_CTRL for a, _ in m.writes)  # no PLL write
    m = som(ceiling=237)
    r = set_pl0_clock(m, 237, apply=True, allow_rpll_reprogram=True, allow_rpll_users=("dp_audio_ref", "dp_stc_ref"),
                      idle_fn=idle, save_path=None, log=quiet)
    assert abs(r["mhz"] - 4000 / 18) < 1e-6
    m = som(ceiling=237)
    r = set_pl0_clock(m, 237, apply=True, allow_rpll_reprogram=True, allow_inferred_cfg=True,
                      allow_rpll_users=("dp_audio_ref", "dp_stc_ref"), idle_fn=idle, save_path=None, log=quiet)
    assert abs(r["mhz"] - 3550 / 15) < 1e-6
    n_ok += 1

    # the KR260 as measured: PMU_GLOBAL faults (survey must report, not die), RPLL fractional (refused unless
    # accepted), 240 = RPLL FBDIV 72 / 5 with exactly these writes, and restore brings back every register
    users = ("dp_audio_ref", "dp_stc_ref")
    brd = lambda **k: MockRegs(BOARD_SNAPSHOT, unreadable=BOARD_UNREADABLE, **k)  # noqa: E731
    m = brd()
    s = survey(m.probe)
    assert abs(s["plls"]["iopll"]["mhz"] - 1000) < 1e-6 and s["plls"]["iopll"]["locked"]
    assert abs(s["plls"]["rpll"]["mhz"] - PS_REF_MHZ * (65 + 0x731 / 65536) / 2) < 1e-6
    assert s["plls"]["rpll"]["frac_en"] and s["plls"]["rpll"]["locked"] and s["plls"]["vpll"]["reset"]
    assert s["clocks"]["pl0_ref"]["src"] == "iopll" and abs(s["clocks"]["pl0_ref"]["mhz"] - 250) < 1e-6
    assert sorted(n for n, _, act, _ in rpll_consumers(m.read) if act) == list(users)
    assert abs(s["xdom"]["rpll_to_fpd"] - s["plls"]["rpll"]["mhz"] / 48) < 1e-9
    routed, raw, bad = pmu_rpll_error_routing(m.probe)
    assert routed == [] and len(bad) == 5 and all(v is None for v in raw.values())
    out = io.StringIO()
    print_survey(s, out)
    assert "FRAC_EN" in out.getvalue() and "1083.8015" in out.getvalue()
    m2 = MockRegs({**BOARD_SNAPSHOT, PL0_REF_CTRL: 0x01010A00}, unreadable=BOARD_UNREADABLE)
    c = survey(m2.probe)["clocks"]["pl0_ref"]
    assert c["src"] == "iopll" and (c["div0"], c["div1"]) == (10, 1) and abs(c["mhz"] - 100) < 1e-6
    # refusals: PMU unknown, fractional RPLL; nothing written
    for kw, word in (({}, "PMU_GLOBAL"), ({"pmu_check": False}, "fractional")):
        m = brd(ceiling=240)
        try:
            set_pl0_clock(m, 240, apply=True, allow_rpll_reprogram=True, allow_rpll_users=users, idle_fn=idle,
                          save_path=None, log=quiet, **kw)
            raise AssertionError(f"{word} must refuse")
        except ClockError as e:
            assert word in str(e) and m.writes == [], (word, str(e))
    rpll_ctrl, rpll_cfg, rpll_frac = PLLS["rpll"][:3]
    for pl0_start, pl0_writes in ((0x01010400, [0x01010500, 0x01010502]),  # 250 -> 200 -> 240
                                  (0x01010A00, [0x01010A02, 0x01010502])):  # 100 -> 120 -> 240
        init = {**BOARD_SNAPSHOT, PL0_REF_CTRL: pl0_start}
        m = MockRegs(init, unreadable=BOARD_UNREADABLE, ceiling=240)
        old_stdout, sys.stdout = sys.stdout, io.StringIO()
        try:
            dr = set_pl0_clock(m, 240, apply=False, allow_rpll_reprogram=True, allow_rpll_users=users,
                               allow_rpll_fractional=True, pmu_check=False, idle_fn=idle, log=quiet)
        finally:
            sys.stdout = old_stdout
        want = [(rpll_ctrl, 0x00014108), (rpll_ctrl, 0x00014109), (rpll_cfg, 0x7E4B0C62), (rpll_frac, 0x00000731),
                (rpll_ctrl, 0x00014809), (rpll_ctrl, 0x00014808), (rpll_ctrl, 0x00014800)] + \
               [(PL0_REF_CTRL, v) for v in pl0_writes]
        assert m.writes == [] and dr["writes"] == want, [(hex(a), hex(v)) for a, v in dr["writes"]]
        assert abs(dr["mhz"] - 240) < 1e-9 and dr["plan"]["rpll"]["fbdiv"] == 72
        assert dr["plan"]["rpll"]["prov"] == "observed" and (dr["plan"]["div0"], dr["plan"]["div1"]) == (5, 1)
        tmp3 = tmp + ".3"
        r = set_pl0_clock(m, 240, apply=True, allow_rpll_reprogram=True, allow_rpll_users=users,
                          allow_rpll_fractional=True, pmu_check=False, idle_fn=idle, save_path=tmp3, log=quiet)
        assert m.writes == want and abs(verify(m.read, 240) - 240) < 1e-9
        assert m.r[RPLL_TO_FPD_CTRL] == BOARD_SNAPSHOT[RPLL_TO_FPD_CTRL]  # /48: 1200 / 48 = 25 <= 533
        m.ceiling = max(240, 1000 / ((pl0_start >> 8) & 0x3F))
        restore(m, snapshot_from(tmp3), log=quiet, idle_fn=idle)
        for a, v in init.items():
            assert m.r.get(a, 0) == v, f"restore left {reg_name(a)} 0x{m.r.get(a, 0):08X} (was 0x{v:08X})"
        os.remove(tmp3)
    # PL idle check: the starter-kit design is never read; ours is read through the safe reader
    st_op = _tmpfile("operating", "state")

    class NoBus(MockRegs):
        def read(self, addr):
            assert addr != IP_BASE, "IP_BASE read with a foreign design loaded"
            return super().read(addr)

    nb = NoBus(BOARD_SNAPSHOT)
    assert pl_idle_problems(nb.probe, proc_root="/nonexistent", fpga_state_path=st_op,
                            fw_name_path=_tmpfile("k26-starter-kits.bit.bin\0", "fw1")) == []
    p = pl_idle_problems(nb.probe, proc_root="/nonexistent", fpga_state_path=st_op,
                         fw_name_path=_tmpfile("someone_else.bit.bin\0", "fw2"))
    assert len(p) == 1 and "unrecognised" in p[0]
    ours = _tmpfile("float_tp4_v4ip.bin\0", "fw3")
    m = brd()
    assert pl_idle_problems(m.probe, proc_root="/nonexistent", fpga_state_path=st_op, fw_name_path=ours) == []
    m = MockRegs(BOARD_SNAPSHOT, unreadable=(IP_BASE,))
    p = pl_idle_problems(m.probe, proc_root="/nonexistent", fpga_state_path=st_op, fw_name_path=ours)
    assert len(p) == 1 and "not readable" in p[0]
    n_ok += 1

    # park / watchdog on the measured board at 240: a PYNQ-style rewrite to 250 and an RPLL lock loss are each
    # parked once on IOPLL / 5 = 200; a healthy clock is left alone; park refuses an IOPLL that is not locked
    nosleep = lambda _s: None  # noqa: E731

    def at240():
        m = MockRegs({**BOARD_SNAPSHOT, PL0_REF_CTRL: 0x01010500}, unreadable=BOARD_UNREADABLE, ceiling=250)
        set_pl0_clock(m, 240, apply=True, allow_rpll_reprogram=True, allow_rpll_users=users,
                      allow_rpll_fractional=True, pmu_check=False, idle_fn=idle, save_path=None, log=quiet)
        assert abs(verify(m.read, 240) - 240) < 1e-9
        return m

    m = at240()
    n = len(m.writes)
    assert watchdog(m, 240, 1.0, iterations=3, sleep=nosleep, log=quiet) == "stopped" and len(m.writes) == n
    m.r[PL0_REF_CTRL] = 0x01010400  # what PYNQ's Overlay()/Clocks would leave: IOPLL / 4 = 250
    assert watchdog(m, 240, 1.0, iterations=3, sleep=nosleep, log=quiet) == "parked"
    assert m.r[PL0_REF_CTRL] == 0x01010500 and abs(verify(m.read, 240) - 200) < 1e-9
    m = at240()
    m.r[CRL + 0x40] &= ~2  # RPLL lock lost (PL0 still on it)
    assert watchdog(m, 240, 1.0, iterations=3, sleep=nosleep, log=quiet) == "parked"
    assert m.r[PL0_REF_CTRL] & 7 == 0 and abs(pl0_mhz(m.read)[0] - 200) < 1e-9
    m = at240()
    m.r[CRL + 0x40] &= ~1  # IOPLL not locked: nowhere safe to park
    try:
        park(m, 240, log=quiet)
        raise AssertionError("park must refuse an unlocked IOPLL")
    except ClockError as e:
        assert "IOPLL" in str(e)
    # process check: engine scripts and Jupyter kernels count, plclock.py itself does not, and AP_CTRL is not
    # read while one runs (ap_done is clear-on-read)
    proc = os.path.join(os.environ.get("TEMP", "/tmp"), f"plclock_proc_{os.getpid()}")
    for pid, cmd in ((101, "python3 fpga/board/serve_policy_fpga.py --path list"),
                     (102, "/usr/local/share/pynq-venv/bin/python3 -m ipykernel_launcher -f k.json"),
                     (103, "python3 fpga/board/plclock.py watchdog 240"), (104, "bash")):
        os.makedirs(os.path.join(proc, str(pid)), exist_ok=True)
        with open(os.path.join(proc, str(pid), "cmdline"), "wb") as f:
            f.write(cmd.replace(" ", "\0").encode())
    probs = engine_processes(proc)
    assert len(probs) == 2 and "serve_policy_fpga.py" in probs[0] and "Jupyter" in probs[1], probs
    nb = NoBus(BOARD_SNAPSHOT)
    p = pl_idle_problems(nb.probe, proc_root=proc, fpga_state_path=st_op, fw_name_path=ours)
    assert len(p) == 2, p
    import shutil

    shutil.rmtree(proc, ignore_errors=True)
    n_ok += 1

    # planner: every frequency it offers is <= the request; table sanity
    for ask in (214.0, 214.3, 220, 225, 230, 233, 237, 240, 245, 249.99, 250, 251):
        for ar, ai in ((False, False), (True, False), (True, True)):
            p = choose(candidates(mk().read, ask, ar, ar, ai))
            assert p and p["mhz"] <= ask * (1 + EPS), (ask, p)
    rows = reachable_table(214, 250, allow_inferred=True)
    assert rows[0][0] <= 250 + 1e-9 and rows[-1][0] >= 214 - 1e-9
    n_ok += 1
    for p in (tmp, tmp2):
        if os.path.exists(p):
            os.remove(p)
    print(f"plclock selftest: {n_ok} groups PASS")


def _tmpfile(text, tag="state"):
    p = os.path.join(os.environ.get("TEMP", "/tmp"), f"plclock_{tag}_{os.getpid()}")
    with open(p, "w", newline="") as f:
        f.write(text)
    return p


# ---------------------------------------------------------------- CLI
def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    sub = ap.add_subparsers(dest="cmd", required=True)
    sub.add_parser("survey")
    sub.add_parser("selftest")
    for name in ("plan", "set"):
        p = sub.add_parser(name)
        p.add_argument("mhz", type=float)
        p.add_argument("--allow-rpll", action="store_true", help="allow PL0 on RPLL as it runs (no PLL write)")
        p.add_argument("--allow-rpll-reprogram", action="store_true", help="also allow a new RPLL FBDIV")
        p.add_argument("--allow-inferred-cfg", action="store_true", help="also FBDIV 65..79 (inferred helper data)")
        p.add_argument("--allow-rpll-users", default="", help="comma list of active RPLL consumers to accept")
        p.add_argument("--min-gain-mhz", type=float, default=0.0)
        if name == "set":
            p.add_argument("--allow-rpll-fractional", action="store_true",
                           help="accept an RPLL in fractional mode (also writes RPLL_FRAC_CFG; restore puts it back)")
            p.add_argument("--apply", action="store_true", help="really write (default: dry run)")
            p.add_argument("--no-idle-check", action="store_true")
            p.add_argument("--skip-pmu-check", action="store_true")
            p.add_argument("--save", default="/tmp/plclock_saved.json")
    p = sub.add_parser("verify")
    p.add_argument("mhz", type=float)
    sub.add_parser("idle")
    p = sub.add_parser("park")
    p.add_argument("mhz", type=float)
    p = sub.add_parser("watchdog")
    p.add_argument("mhz", type=float)
    p.add_argument("--interval", type=float, default=1.0, help="seconds between checks (default 1)")
    p.add_argument("--pidfile", default="/tmp/plclock_watchdog.pid")
    p = sub.add_parser("restore")
    p.add_argument("saved")
    p.add_argument("--no-idle-check", action="store_true")
    p = sub.add_parser("table")
    p.add_argument("lo", type=float)
    p.add_argument("hi", type=float)
    p.add_argument("--allow-inferred-cfg", action="store_true")
    a = ap.parse_args(argv)

    if a.cmd == "selftest":
        _selftest()
        return 0
    if a.cmd == "table":
        for mhz, route, det in reachable_table(a.lo, a.hi, rpll_now_mhz=3200 / 3, dpll_to_lpd_mhz=1600 / 3,
                                               allow_inferred=a.allow_inferred_cfg):
            print(f"{mhz:9.4f}  {route:28s} {det}")
        return 0
    regs = DevMem()
    try:
        if a.cmd == "survey":
            s = survey(regs.probe, read_clk_summary(), read_ccf_rates())
            print_survey(s)
            routed, raw, bad = pmu_rpll_error_routing(regs.probe)
            print("PMU RPLL lock-error routing: " + ("UNKNOWN (unreadable: " + ", ".join(bad) + "); " if bad else "")
                  + f"routed to {routed or 'none'} of the readable ones "
                  + str({k: None if v is None else hex(v) for k, v in raw.items()}))
            probs = pl_idle_problems(regs.probe, log=print)
            print("PL idle: " + ("yes" if not probs else "; ".join(probs)))
        elif a.cmd == "plan":
            for c in sorted(candidates(regs.read, a.mhz, a.allow_rpll, a.allow_rpll_reprogram, a.allow_inferred_cfg),
                            key=lambda c: (-c["mhz"], c["risk"])):
                rp = c["rpll"]
                print(f"{c['mhz']:9.4f} MHz  {c['src']:12s} {c['src_mhz']:9.4f} / ({c['div0']} x {c['div1']})"
                      f"  {RISK[c['risk']]}" + (f"  FBDIV {rp['fbdiv']}" if rp else ""))
            best = choose(candidates(regs.read, a.mhz, a.allow_rpll, a.allow_rpll_reprogram, a.allow_inferred_cfg),
                          a.min_gain_mhz)
            print("choice: " + ("none" if best is None else f"{best['mhz']:.4f} MHz"))
            if a.allow_rpll or a.allow_rpll_reprogram:
                for n, via, act, f in rpll_consumers(regs.read):
                    print(f"RPLL consumer {n} via {via}: {'ACTIVE' if act else 'gated'} "
                          f"{'?' if f is None else f'{f:.2f}'} MHz")
        elif a.cmd == "set":
            set_pl0_clock(regs, a.mhz, apply=a.apply, allow_rpll=a.allow_rpll,
                          allow_rpll_reprogram=a.allow_rpll_reprogram,
                          allow_inferred_cfg=a.allow_inferred_cfg, allow_rpll_fractional=a.allow_rpll_fractional,
                          allow_rpll_users=a.allow_rpll_users.split(","), min_gain_mhz=a.min_gain_mhz,
                          idle_check=not a.no_idle_check, pmu_check=not a.skip_pmu_check, save_path=a.save,
                          clk_summary=read_clk_summary())
        elif a.cmd == "verify":
            print(f"PL0 {verify(regs.read, a.mhz):.4f} MHz <= {a.mhz} MHz, PLL locked")
        elif a.cmd == "idle":
            probs = pl_idle_problems(regs.probe, log=print)
            print("PL idle: " + ("yes" if not probs else "NO\n  - " + "\n  - ".join(probs)))
            return 0 if not probs else 1
        elif a.cmd == "park":
            park(regs, a.mhz)
        elif a.cmd == "watchdog":
            import signal

            def _term(*_a):
                raise KeyboardInterrupt

            signal.signal(signal.SIGTERM, _term)
            with open(a.pidfile, "w") as f:
                f.write(f"{os.getpid()}\n")
            try:
                res = watchdog(regs, a.mhz, a.interval, log=lambda *m: print(*m, flush=True))
            finally:
                try:
                    os.remove(a.pidfile)
                except OSError:
                    pass
            return {"stopped": 0, "parked": 3}.get(res, 4)
        elif a.cmd == "restore":
            restore(regs, snapshot_from(a.saved), idle_check=not a.no_idle_check)
    except ClockError as e:
        print(f"plclock: {e}", file=sys.stderr)
        return 1
    finally:
        regs.close()
    return 0


if __name__ == "__main__":
    sys.exit(main())
