"""PS-side AXI QoS / read-issuing knobs for the float_top overlay's DDR ports: show, apply, restore.

These registers change only how the PS interconnect and the DDR controller ORDER the overlay's transactions
against the APU's (arbitration and flow control), never a value: every byte that is read or written is the
same. Still run the selftest (bit-exact PASS) with any setting you keep. Run as root, after each overlay load
(a full bitstream load does not reset them, but a reboot does: the FSBL writes the boot values again):

    sudo <py> fpga/board/axi_qos.py show                  # read only: every register below, decoded
    sudo <py> fpga/board/axi_qos.py apply --profile io15  # writes the profile's fields, then reads them back
    sudo <py> fpga/board/axi_qos.py apply --set hpc0.rdqos=15 --set hp.rdqos=8
    sudo <py> fpga/board/axi_qos.py restore               # the boot values (the profile "boot")
    <py> fpga/board/axi_qos.py show --fake                # the laptop: the same flow on a fake register file

Any Python 3 with no extra package (PYNQ's 3.10 or the LeRobot venv's 3.12). apply / restore are idempotent
(they write absolute field values; a second run writes the same). The *ISSUE fields (outstanding commands per
port) are written only with --idle: no float_top run may be in flight (stop the policy server first, or call
apply() between two chunks as build/brief/l10/fload.py does). The QoS fields may be changed at any time.

Ports of the overlay (fpga/hls/build/r240/float_r240f11.hwh; the same in final12/13): m_axi_io (activations,
X fills, Y writes, the list itself) -> S_AXI_HPC0_FPD = AFIFM0, which enters the CCI (slave port 0) and then
DDRC ports 1/2 (the same ports and queues as the APU); m_axi_hp0..3 (weights) -> S_AXI_HP0..3_FPD = AFIFM2..5,
DDRC port 3 (HP0, shared with DisplayPort), 4 (HP1 + HP2), 5 (HP3 + FPD DMA). HPC1 and LPD are unused.

Registers (field, documented reset from the Vivado 2022.2 PS8 register database
data/PS/8series/data/zynqconfig/ps7regs/sw_param.xml, which is UG1087's source; "board" = read on this KR260
after boot on 2026-11-24, FSBL psu_ddr_qos_init):

  AFIFMn: 0xFD360000 HPC0, 0xFD370000 HPC1, 0xFD380000 HP0, 0xFD390000 HP1, 0xFD3A0000 HP2, 0xFD3B0000 HP3,
          0xFF9B0000 LPD (PYNQ's ZU_AXIFM_REG uses the same bases for the fabric width)
    +0x00 RDCTRL  [3] PAUSE, [2] FABRIC_QOS_EN (0: ARQOS = RDQoS; 1: from the PL), [1:0] width (0 = 128 bit);
                  reset 0x3B0, board 0x3B0. Never written here (FABRIC_QOS_EN must stay 0 for RDQoS to apply).
    +0x04 RDISSUE [3:0] max outstanding read commands - 1 (7 = 8, 15 = 16); reset 7, board 7
    +0x08 RDQoS   [3:0] static ARQOS, 0 lowest .. 15 highest; reset 7, board 0
    +0x14 WRCTRL / +0x18 WRISSUE / +0x1C WRQoS: the same for writes; board 0x3B0 / 7 / 0
  APU_ACE_CTRL 0xFD5C0060 [3:0] ARQOS, [19:16] AWQOS of the APU's ACE port; reset 0x000F000F, board 0 (shown;
          writable here only through --set apu.arqos= / apu.awqos=, no profile uses it)
  Shown, never written (the DDR controller's quasi-dynamic registers):
    DDR_QOS_CTRL PORT_TYPE 0xFD090000 (board 0xA845: port 0 LL, 1R LL, 1B BE, 2R LL, 2B BE, 3..5 video)
    DDRC SCHED 0xFD070250 (board 0x01002001: LPR store 33 entries, HPR the rest), PCCFG 0xFD070400,
    PCFGQOS0_n (board: port 1/2 0x02000B03 = ARQOS 0..11 -> LPR (blue), 12..15 -> HPR (red);
    port 3..5 0x00100003 = ARQOS 0..3 -> LPR, 4..15 -> VPR with timeout 0x4F), PCFGWQOS0_n.
  "for PA, arqos values are used directly as port priorities" (DDRC PCFGQOS0_n description): a higher QoS also
  wins the DDRC port arbiter. So at boot the overlay and the APU are all at QoS 0 (all LPR / NPW, equal port
  priority); raising the overlay's ports puts them ahead of the APU. LPR still gets served after 64 starved
  clocks (PERFLPR1 lpr_max_starve 0x40, board).
"""

from __future__ import annotations

import argparse
import json
import os
import sys

AFIFM = {
    "hpc0": 0xFD360000,
    "hpc1": 0xFD370000,
    "hp0": 0xFD380000,
    "hp1": 0xFD390000,
    "hp2": 0xFD3A0000,
    "hp3": 0xFD3B0000,
    "lpd": 0xFF9B0000,
}
USED = ("hpc0", "hp0", "hp1", "hp2", "hp3")  # the overlay's ports (the .hwh)
GROUPS = {"hp": ("hp0", "hp1", "hp2", "hp3"), "fpga": USED}
# field -> (offset, shift, width, documented reset, needs --idle)
AFI_FIELDS = {
    "rdissue": (0x04, 0, 4, 7, True),
    "rdqos": (0x08, 0, 4, 7, False),
    "wrissue": (0x18, 0, 4, 7, True),
    "wrqos": (0x1C, 0, 4, 7, False),
}
APU_ACE_CTRL = 0xFD5C0060
APU_FIELDS = {"arqos": (0, 4, 0xF), "awqos": (16, 4, 0xF)}  # (shift, width, documented reset)
# boot values on this board (read 2026-11-24): every port's QoS 0 and ISSUE 7, the APU's QoS 0
BOOT = {f"{p}.{f}": (0 if f.endswith("qos") else 7) for p in USED for f in AFI_FIELDS} | {
    "apu.arqos": 0,
    "apu.awqos": 0,
}
PROFILES = {
    "boot": {k: v for k, v in BOOT.items() if not k.startswith("apu.")},
    "io15": {"hpc0.rdqos": 15, "hpc0.wrqos": 15},
    "fpga15": {f"{p}.{f}": 15 for p in USED for f in ("rdqos", "wrqos")},
    "hp15": {f"{p}.{f}": 15 for p in GROUPS["hp"] for f in ("rdqos", "wrqos")},
    "fpga8": {f"{p}.{f}": 8 for p in USED for f in ("rdqos", "wrqos")},
    "io15hp8": {"hpc0.rdqos": 15, "hpc0.wrqos": 15} | {f"{p}.{f}": 8 for p in GROUPS["hp"] for f in ("rdqos", "wrqos")},
    "io15hp3": {"hpc0.rdqos": 15, "hpc0.wrqos": 15} | {f"{p}.{f}": 3 for p in GROUPS["hp"] for f in ("rdqos", "wrqos")},
    "io12": {"hpc0.rdqos": 12, "hpc0.wrqos": 12},  # the lowest ARQOS that DDRC ports 1/2 map to HPR
    "io11": {"hpc0.rdqos": 11, "hpc0.wrqos": 11},  # the highest that stays LPR there (port priority only)
    "iord15": {"hpc0.rdqos": 15},
    "iowr15": {"hpc0.wrqos": 15},
    "iss16": {f"{p}.rdissue": 15 for p in USED},  # 16 outstanding reads per port (needs --idle)
    "ioiss16": {"hpc0.rdissue": 15},
}
SHOW_ONLY = {  # name -> address (read only)
    "RDCTRL hpc0": 0xFD360000,
    "WRCTRL hpc0": 0xFD360014,
    "RDCTRL hp0": 0xFD380000,
    "DDR_QOS_CTRL.PORT_TYPE": 0xFD090000,
    "DDR_QOS_CTRL.QOS_CTRL": 0xFD090004,
    "DDRC.SCHED": 0xFD070250,
    "DDRC.PERFHPR1": 0xFD07025C,
    "DDRC.PERFLPR1": 0xFD070264,
    "DDRC.PERFWR1": 0xFD07026C,
    "DDRC.PCCFG": 0xFD070400,
    "DDRC.PCFGQOS0_1": 0xFD070544,
    "DDRC.PCFGQOS0_3": 0xFD0706A4,
    "DDRC.PCFGWQOS0_3": 0xFD0706AC,
    "LPD_SLCR.lpd_cci": 0xFF41A000,
}
RDCTRL_BOARD = 0x3B0  # RDCTRL / WRCTRL as read: FABRIC_QOS_EN 0, 128-bit


class DevMem:
    """32-bit accesses at physical addresses through /dev/mem (root): one aligned load / store each."""

    def __init__(self):
        import mmap

        self._mmap = mmap
        self.fd, self.maps = os.open("/dev/mem", os.O_RDWR | os.O_SYNC), {}

    def _word(self, addr: int):
        import ctypes

        assert addr % 4 == 0, hex(addr)
        base = addr & ~0xFFF
        if base not in self.maps:
            mm = self._mmap
            self.maps[base] = mm.mmap(self.fd, 4096, mm.MAP_SHARED, mm.PROT_READ | mm.PROT_WRITE, offset=base)
        return ctypes.c_uint32.from_buffer(self.maps[base], addr & 0xFFF)

    def read(self, addr: int) -> int:
        w = self._word(addr)
        v = int(w.value)
        del w
        return v

    def write(self, addr: int, value: int) -> None:
        w = self._word(addr)
        w.value = value & 0xFFFFFFFF
        del w

    def close(self) -> None:
        for m in self.maps.values():
            m.close()
        os.close(self.fd)


class FakeMem:
    """The board's boot register values (the laptop tests): reads / writes of a dict."""

    def __init__(self, regs: dict | None = None):
        self.regs = dict(regs) if regs is not None else boot_image()
        self.writes: list[tuple[int, int]] = []

    def read(self, addr: int) -> int:
        return self.regs.get(addr, 0)

    def write(self, addr: int, value: int) -> None:
        self.writes.append((addr, value))
        self.regs[addr] = value & 0xFFFFFFFF

    def close(self) -> None:
        pass


def boot_image() -> dict:
    regs = {}
    for b in AFIFM.values():
        regs[b + 0x00] = regs[b + 0x14] = RDCTRL_BOARD
        regs[b + 0x04] = regs[b + 0x18] = 7
        regs[b + 0x08] = regs[b + 0x1C] = 0
    regs[APU_ACE_CTRL] = 0
    regs.update({0xFD090000: 0xA845, 0xFD090004: 0x00400000, 0xFD070250: 0x01002001, 0xFD070400: 1})
    return regs


def field_loc(key: str) -> tuple[int, int, int, bool]:
    """'hpc0.rdqos' -> (address, shift, width, needs_idle)."""
    port, f = key.split(".")
    if port == "apu":
        sh, w, _ = APU_FIELDS[f]
        return APU_ACE_CTRL, sh, w, False
    off, sh, w, _, idle = AFI_FIELDS[f]
    return AFIFM[port] + off, sh, w, idle


def expand(sets: dict) -> dict:
    """Group names ('hp.rdqos', 'fpga.wrqos') -> one key per port; values checked to fit their field."""
    out = {}
    for k, v in sets.items():
        port, f = k.split(".")
        ports = GROUPS.get(port, (port,))
        for p in ports:
            key = f"{p}.{f}"
            if p != "apu" and (p not in USED or f not in AFI_FIELDS):
                raise ValueError(f"{key}: not a writable field of a used port ({', '.join(USED)})")
            if p == "apu" and f not in APU_FIELDS:
                raise ValueError(f"{key}: not an APU_ACE_CTRL field")
            _, _, w, _ = field_loc(key)
            if not 0 <= int(v) < (1 << w):
                raise ValueError(f"{key}={v}: out of range 0..{(1 << w) - 1}")
            out[key] = int(v)
    return out


def check_safe(mem, keys) -> list[str]:
    """Reasons not to write (empty = safe): an unexpected value anywhere this tool would touch."""
    bad = []
    for p in sorted({k.split(".")[0] for k in keys} - {"apu"}):
        b = AFIFM[p]
        for off, name in ((0x00, "RDCTRL"), (0x14, "WRCTRL")):
            v = mem.read(b + off)
            if v & 0x4:
                bad.append(f"{p} {name} 0x{v:x}: FABRIC_QOS_EN=1 (the static QoS would be ignored)")
            if v & 0x8:
                bad.append(f"{p} {name} 0x{v:x}: PAUSE set")
            if v & ~0x7FF:
                bad.append(f"{p} {name} 0x{v:x}: reserved bits [31:11] set")
        for f, (off, _, w, _, _) in AFI_FIELDS.items():
            v = mem.read(b + off)
            if v >> w:
                bad.append(f"{p} {f} 0x{v:x}: reserved bits set")
    if any(k.startswith("apu.") for k in keys):
        v = mem.read(APU_ACE_CTRL)
        if v & ~0x000F000F:
            bad.append(f"APU_ACE_CTRL 0x{v:x}: bits outside ARQOS/AWQOS set")
    return bad


def read_fields(mem, keys=None) -> dict:
    keys = keys or list(BOOT)
    out = {}
    for k in keys:
        a, sh, w, _ = field_loc(k)
        out[k] = (mem.read(a) >> sh) & ((1 << w) - 1)
    return out


def apply(mem, sets: dict, idle: bool = False) -> dict:
    """Write the fields (read-modify-write of only those bits), read them back. Returns {key: (before, after)}.
    Raises before any write if a register reads an unexpected value or an *ISSUE field is set without idle."""
    sets = expand(sets)
    need_idle = [k for k in sets if field_loc(k)[3]]
    if need_idle and not idle:
        raise RuntimeError(f"{need_idle}: outstanding-command limits change only with --idle (no run in flight)")
    bad = check_safe(mem, sets)
    if bad:
        raise RuntimeError("not writing: " + "; ".join(bad))
    before = read_fields(mem, list(sets))
    for k, v in sets.items():
        a, sh, w, _ = field_loc(k)
        m = ((1 << w) - 1) << sh
        cur = mem.read(a)
        new = (cur & ~m) | (v << sh)
        if new != cur:
            mem.write(a, new)
    after = read_fields(mem, list(sets))
    wrong = {k: (after[k], v) for k, v in sets.items() if after[k] != v}
    if wrong:
        raise RuntimeError(f"read back differs (got, wanted): {wrong}")
    return {k: (before[k], after[k]) for k in sets}


def profile(name: str) -> dict:
    if name not in PROFILES:
        raise KeyError(f"unknown profile {name!r}: {', '.join(PROFILES)}")
    return dict(PROFILES[name])


def current_profile(mem) -> str:
    """The profile name whose fields (others at their boot values) match the registers, or 'custom'."""
    cur = read_fields(mem, [k for k in BOOT if not k.startswith("apu.")])
    for name, p in PROFILES.items():
        want = {k: v for k, v in BOOT.items() if not k.startswith("apu.")} | expand(p)
        if cur == want:
            return name
    return "custom"


def show(mem) -> dict:
    f = read_fields(mem)
    raw = {n: f"0x{mem.read(a):08x}" for n, a in SHOW_ONLY.items()}
    return {"fields": f, "boot": BOOT, "differs_from_boot": {k: v for k, v in f.items() if v != BOOT[k]},
            "profile": current_profile(mem), "raw": raw}


def parse_sets(items) -> dict:
    out = {}
    for it in items or []:
        k, v = it.split("=")
        out[k.strip().lower()] = int(v, 0)
    return out


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("cmd", choices=("show", "apply", "restore"))
    ap.add_argument("--profile", help=f"one of {', '.join(PROFILES)}")
    ap.add_argument("--set", action="append", metavar="PORT.FIELD=V",
                    help="port hpc0/hp0..hp3/hp/fpga/apu, field rdqos/wrqos/rdissue/wrissue (apu: arqos/awqos)")
    ap.add_argument("--idle", action="store_true", help="no float_top run in flight: allows the *ISSUE fields")
    ap.add_argument("--fake", action="store_true", help="a fake register file with the boot values (laptop)")
    a = ap.parse_args(argv)
    mem = FakeMem() if a.fake else DevMem()
    try:
        if a.cmd == "show":
            print(json.dumps(show(mem), indent=1))
            return 0
        if a.cmd == "restore":
            sets = profile("boot")
            if not a.idle:  # the ISSUE fields need --idle too, unless they already hold their boot values
                iss = read_fields(mem, [k for k in sets if field_loc(k)[3]])
                if any(v != sets[k] for k, v in iss.items()):
                    raise RuntimeError("an *ISSUE field differs from boot: restore with --idle (no run in flight)")
                sets = {k: v for k, v in sets.items() if not field_loc(k)[3]}
        else:
            sets = (profile(a.profile) if a.profile else {}) | parse_sets(a.set)
            if not sets:
                ap.error("apply needs --profile and/or --set")
        r = apply(mem, sets, idle=a.idle)
        print(json.dumps({"applied": {k: {"before": b, "after": v} for k, (b, v) in r.items()},
                          "profile_now": current_profile(mem)}))
        return 0
    except (RuntimeError, ValueError, KeyError) as e:
        print(f"axi_qos: {e}", file=sys.stderr)
        return 2
    finally:
        mem.close()


if __name__ == "__main__":
    sys.exit(main())
