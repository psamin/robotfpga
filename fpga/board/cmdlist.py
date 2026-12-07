"""Command-list runtime for SmolVLA -12392 on the KR260 (fpga/kernels/CONTRACT.md 1.0, section 10).

One IP start per 50-action chunk instead of ~1,400 engine calls: at policy load every weight is quantized and
packed (contract.quant_rows, the port tiling, folded constants: sequencer/build_smolvla.Program), the constant
tables are written, and the chunk's 2,701-record list (contract_plan.py through build_smolvla.chunk_plan) is
relocated into real buffers and validated. Per chunk the ARM resizes/pads the images (LeRobot's own
prepare_images), im2cols the patches and quantizes them with the contract quantizer, writes the state, the
12 language rows and the noise into a free arena, flushes them, starts the list, polls done, checks the
status block and reads x_t (50 x 32 FP32).

    from fpga.board.cmdlist import ListRuntime, install
    rt = ListRuntime(policy, backend="xrt", clock_mhz=250)  # list-mode bitstream loaded; root
    install(policy, rt)                              # policy.predict_action_chunk now runs the list
    chunk = policy.predict_action_chunk(batch)       # re-entrant: two callers may be in flight at once
    rt.close()                                       # waits for in-flight work and ap_idle, then frees

Start-up: place + pack, set the PL clock (clock_mhz, default DEFAULT_CLOCK_MHZ = 250; the frequency read back
is logged and kept in rt.clock_mhz), probe the IP, start the engine thread, and only then release the policy's
PyTorch weights (afterwards select_action raises a clear error: predict_action_chunk is the list's). A failure
anywhere frees every CMA buffer placed so far and leaves the policy untouched. The installed
predict_action_chunk refuses LeRobot's real-time-chunking kwargs (the list has none). list_engine_check() is
the deploy's engine check for a list-mode bitstream (check_engine.py --list-check).

Memory (CONTRACT.md 1.3). The plan's bump allocator gives every allocation (weight blob, s_row, bias, constant
table, activation buffer, KV blob) a virtual address; Placement packs the allocations into physically
contiguous buffers (32 MB slabs, each allocation at its own alignment, as runtime.py packs the per-call
weights) and every slot address of every record is relocated into them (64-bit). Shared: the weights and the
constants (0.66 GB). Per arena (one per inference in flight, default 2): the activations, the KV blobs, the
status block, the 12 language rows and the list itself (~40 MB). Nothing assumes low or high DDR: every
address comes from the buffer's physical address; low_ddr=True refuses buffers that end above 0x8000_0000.

Backends:
  "xrt"   the board: XRT buffer objects (fpga/board/xrtmem.py) and the IP's registers over /dev/mem. Needs the
          list-mode float_top (the integrator's build, not shipped yet); a probe list (one END record) at
          start-up refuses the shipped per-call bitstream (it returns 1 for M = 0xA5...).
  "mock"  the same code path on the laptop: host buffers at made-up physical addresses (from 0x4000_0000), a
          register-level fake IP whose ap_start walks the list with the golden executor
          (fpga/kernels/sequencer/exec_ref.py, the sequencer's walk; fe="kernels": the kernels' bit-exact
          emulators nr_emul / gs_emu / smx_emu / rope_emu + contract quantizer + contract GEMM epilogue).
          strict=True (default) gives every allocation its own buffer with a guard gap, so any access that
          leaves its allocation stops with an error. The integrated C shim (fpga/hls built for list mode) does
          not exist yet; when it does it replaces the executor behind the same registers.

arm_fp32=True puts the 21 layers the checkpoint stores in FP32 (state_proj, action_in/out_proj,
action_time_mlp_in/out, the expert's 16 cross-attention k/v projections: 57 records per chunk) back on the
ARM: their GEMM records become NOP + YIELD, and at each such yield the ARM computes the layer in FP32 from the
record's own int16 input (dequantized: q * s_tok), with the layer's FP32 weights, the record's epilogue (+ D,
+= C) and, for action_out_proj, torch's Euler step x_t + dt * v_t; then the list resumes. The default (False)
runs them on the engine (design study section 2.2, CONTRACT.md 6).

Variants (one HLS source, two bitstreams; fpga/kernels/contract.h CTR_FUSE): "lean" (default, contract 1.0, the
2,701-record list) and "fused" (-DFSTREAM_FUSE=1: QK_SOFTMAX records and FLD_HPR, contract_plan.py --fuse, 2,514
records). The register map and the status block are the same in both, so start-up tells them apart with a second
probe after the END probe: one invalid QK_SOFTMAX record (opcode 0x41, no F_QOUT). A LEAN bitstream stops at its
decode with ST_BAD_OPCODE, a FUSED one at its validate with ST_MODE_ERROR / ME_FLAGS; neither touches memory. The
runtime refuses a bitstream of the other variant (ListRuntime(variant=...)); probe_variant() reports it.

Exact levers in the list (always on, built into contract_plan.py): the language prefix is the 12 real tokens
(tokenizer padding "longest": prefix 45 rows, not 81) and LM layer 15's q / attention / o / MLP and the final
norm are skipped (only its K / V reach the expert). A task whose tokenizer gives another count needs a new
list (it is refused per chunk).
"""

from __future__ import annotations

import bisect
import json
import math
import queue
import struct
import sys
import threading
import time
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[2]
KDIR = ROOT / "fpga" / "kernels"
for _p in (KDIR, KDIR / "sequencer", KDIR / "rope"):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))
import build_smolvla as BS  # noqa: E402
import contract as K  # noqa: E402
import contract_plan as CP  # noqa: E402
from contract import C  # noqa: E402
from exec_ref import Executor, Memory, act_hw, epi_act  # noqa: E402

VBASE = 0x40_0000_0000  # the plan's virtual base (2^38): far from any physical address, so a missed
# relocation cannot alias real memory (it falls outside every buffer)
SLAB_BYTES = 32 << 20
BUF_ALIGN = 4096
LOW_DDR_END = 0x8000_0000
MOCK_BASE = 0x4000_0000  # mock physical addresses start in the KR260's low DDR (the contract's test base)
MOCK_GUARD = 64 << 10  # strict mock: unmapped bytes between buffers
# The 21 FP32-stored layers as list records (phase, note name): 1 + 4 x 10 steps + 16 = 57 GEMM records
ARM_FP32 = {
    ("connector", "state"),
    ("steps", "a_in"),
    ("steps", "t_in"),
    ("steps", "t_out"),
    ("steps", "a_out+euler"),
    ("cross_kv", "kproj"),
    ("cross_kv", "vproj"),
}
DT = -1.0 / 10  # euler_integrate's dt for num_steps 10 (checked against the config at load)
# The list-mode bitstream's PL clock: 250 MHz if its timing closes, else a lower divider step of the block
# design's 300 MHz PLL output (runtime.set_pl_clock picks the highest step not above the request and the
# frequency is read back). A deploy parameter (--clock-mhz), not a property of the code.
DEFAULT_CLOCK_MHZ = 250.0
# coarse_wait: after ap_start the engine thread sleeps COARSE_FRACTION x (shortest of the last 8 whole-chunk
# runs) - COARSE_GUARD_S, then polls every 200 us as before (final11 live: 826-885 ms, so ~0.79 s asleep and
# ~150 polls instead of ~3,000 per chunk)
COARSE_FRACTION = 0.97
COARSE_GUARD_S = 0.010


# ---------------------------------------------------------------- plan + allocations
@dataclass
class Alloc:
    addr: int  # virtual
    nbytes: int
    align: int
    region: str  # contract_plan region: weights / consts / arena (or "list", added here)


VARIANTS = ("lean", "fused")


def select_variant(variant: str) -> None:
    """The contract variant of every list this process builds (contract.set_variant + contract_plan --fuse). It is
    process-wide: one runtime variant per process."""
    assert variant in VARIANTS, variant
    K.set_variant(variant == "fused")
    CP.OPT["fuse"] = variant == "fused"


def set_list_levers(
    pv1_addd: bool = False, steps_down_xpitch: int = 0, lm_down_xpitch: int = 0, xpitch: dict | None = None
) -> None:
    """contract_plan's list-only levers (CP.OPT; all off by default, the default list). Process-wide like the
    variant: set them before build_plan / ListRuntime. They change only addresses / flags of the records they
    name (same allocations, same output bytes: fpga/kernels/test_list_levers.py, test_xpitch_levers.py);
    probe_l9.py times them. xpitch: {family: bytes} of CP.XP_FAMILIES (the l15 X-pitch levers; None / {}: off)."""
    xp = {str(k): int(v) for k, v in (xpitch or {}).items() if int(v)}
    bad = sorted(set(xp) - set(CP.XP_FAMILIES))
    if bad:
        raise ValueError(f"unknown X-pitch families {bad} (known: {sorted(CP.XP_FAMILIES)})")
    CP.OPT["pv1_addd"] = bool(pv1_addd)
    CP.OPT["steps_down_xpitch"], CP.OPT["lm_down_xpitch"] = int(steps_down_xpitch), int(lm_down_xpitch)
    CP.OPT["xpitch"] = xp
    # l15 review: a pitch that parses but cannot build (xp=4096 is below vision.fc2's 2 K = 6144, xp=16384 overflows
    # S, sdx=4100 % 16) fails here, at start-up, not at the first client's policy load (contract_plan asserts; 35 ms,
    # nothing kept). Skipped while the variant is half-selected (CONTRACT_FUSE=1 before select_variant).
    if (xp or steps_down_xpitch or lm_down_xpitch) and bool(CP.OPT["fuse"]) == K.C.FUSE:
        try:
            CP.build(VBASE)
        except AssertionError as e:
            set_list_levers()
            raise ValueError(f"list levers do not build: {e} (levers reset to the default list)") from e


def parse_xpitch_item(key: str, value: str) -> dict[str, int]:
    """One --levers item of the X-pitch levers (xp=B | xpall=B | xp.<family>=B) -> {family: bytes} (ValueError)."""
    return CP.xpitch_item(key, value)


def build_plan(vbase: int = VBASE, variant: str | None = None):
    """contract_plan's chunk (through build_smolvla.chunk_plan, which fixes the QKV_s sizing) at vbase, and
    every allocation the bump allocator made, in order. variant: "lean" / "fused" (None: as currently selected)."""
    if variant is not None:
        select_variant(variant)
    allocs: list[Alloc] = []
    orig = CP.Mem.alloc

    def rec(self, nbytes: int, align: int = 64) -> int:
        a = orig(self, nbytes, align)
        allocs.append(Alloc(a, nbytes, align, self.cur))
        return a

    CP.Mem.alloc = rec
    try:
        plan = BS.chunk_plan(vbase, True)
    finally:
        CP.Mem.alloc = orig
    bad = K.validate_list(plan.cmds)
    assert not bad, bad[:5]
    return plan, allocs


def build_split_plan(k: int, allocs: list[Alloc], variant: str | None = None):
    """The split-camera list (contract_plan OPT["split_start"] = k) at the default plan's addresses: its allocations
    must be the default plan's (allocs, the same bump-allocator calls), so the default placement relocates it."""
    saved = CP.OPT.get("split_start", 0)
    CP.OPT["split_start"] = int(k)
    try:
        plan, got = build_plan(variant=variant)
    finally:
        CP.OPT["split_start"] = saved
    assert [(a.addr, a.nbytes, a.align, a.region) for a in got] == [
        (a.addr, a.nbytes, a.align, a.region) for a in allocs
    ], "the split list must use the default list's allocations"
    return plan


# ---------------------------------------------------------------- physical buffers
@dataclass
class Buf:
    paddr: int
    nbytes: int
    array: np.ndarray  # uint8, the CPU view
    sync: object = None  # board: the XRT buffer (flush / invalidate); mock: None

    def flush(self, off: int, n: int) -> None:
        if self.sync is not None:
            self.sync.flush(off, n)

    def invalidate(self, off: int, n: int) -> None:
        if self.sync is not None:
            self.sync.invalidate(off, n)

    def free(self) -> None:
        if self.sync is not None:
            self.sync.free()
            self.sync = None


class FakeCma:
    """Host memory standing in for CMA: 4 KB-aligned buffers at increasing made-up physical addresses, with a
    guard gap between them."""

    def __init__(self, base: int = MOCK_BASE, guard: int = MOCK_GUARD):
        self.next, self.guard = base, guard

    def allocate(self, nbytes: int) -> Buf:
        b = Buf(self.next, nbytes, np.zeros(nbytes, np.uint8))
        self.next += -(-nbytes // BUF_ALIGN) * BUF_ALIGN + self.guard
        return b


class XrtCma:
    """Cacheable CMA buffers through XRT (fpga/board/xrtmem.py; root)."""

    def __init__(self):
        from fpga.board.xrtmem import XrtDevice

        self.dev = XrtDevice()

    def allocate(self, nbytes: int) -> Buf:
        x = self.dev.allocate(nbytes)
        return Buf(x.physical_address, nbytes, x.array, x)


class PhysMemory(Memory):
    """exec_ref.Memory over physical buffers (sorted, bisect lookup); flush / invalidate by address."""

    def __init__(self, shadow: bool = False):
        super().__init__(shadow=shadow)
        self.bases: list[int] = []
        self.bufs: list[Buf] = []

    def add_buffer(self, b: Buf) -> None:
        assert b.nbytes % 16 == 0 and b.paddr % 16 == 0
        i = bisect.bisect_left(self.bases, b.paddr)
        if i > 0:
            assert self.bases[i - 1] + self.bufs[i - 1].nbytes <= b.paddr, "buffers overlap"
        if i < len(self.bases):
            assert b.paddr + b.nbytes <= self.bases[i], "buffers overlap"
        sh = torch.zeros(b.nbytes // 2, dtype=torch.float32) if self.shadow else None
        self.bases.insert(i, b.paddr)
        self.bufs.insert(i, b)
        self.regions.insert(i, (b.paddr, torch.from_numpy(b.array), sh))

    def _index(self, addr: int, extent: int) -> int:
        i = bisect.bisect_right(self.bases, addr) - 1
        if i < 0 or addr + extent > self.bases[i] + self.bufs[i].nbytes:
            raise IndexError(f"access 0x{addr:x} + {extent} outside every buffer")
        return i

    def _find(self, addr: int, extent: int):
        return self.regions[self._index(addr, extent)]

    def flush(self, addr: int, n: int) -> None:
        i = self._index(addr, n)
        self.bufs[i].flush(addr - self.bases[i], n)

    def invalidate(self, addr: int, n: int) -> None:
        i = self._index(addr, n)
        self.bufs[i].invalidate(addr - self.bases[i], n)

    def flush_all(self) -> None:
        for b in self.bufs:
            b.flush(0, b.nbytes)


class Placement:
    """Allocations -> physical addresses. Shared allocations once; arena allocations once per arena."""

    def __init__(self, allocs: list[Alloc], cma, mem: PhysMemory, strict: bool, slab: int = SLAB_BYTES):
        self.allocs, self.cma, self.mem, self.strict, self.slab = allocs, cma, mem, strict, slab
        self.starts = [a.addr for a in allocs]
        assert self.starts == sorted(self.starts)
        for a, b in zip(allocs, allocs[1:], strict=False):
            assert a.addr + a.nbytes <= b.addr, "plan allocations overlap"
        self.buffers: list[Buf] = []

    def place(self, idx: list[int]) -> dict[int, int]:
        """Pack allocations idx (in order) into buffers; returns {alloc index: physical address}."""
        groups: list[list[tuple[int, int]]] = []
        size = 0
        for i in idx:
            a = self.allocs[i]
            n = -(-max(a.nbytes, 16) // 16) * 16
            al = max(a.align, 16)
            off = -(-size // al) * al
            if not groups or self.strict or off + n > self.slab:
                groups.append([])
                off = 0
            groups[-1].append((i, off))
            size = off + n
        phys = {}
        for g in groups:
            i_last, off_last = g[-1]
            n = off_last + -(-max(self.allocs[i_last].nbytes, 16) // 16) * 16
            b = self.cma.allocate(-(-n // BUF_ALIGN) * BUF_ALIGN)
            self.buffers.append(b)  # first: a failed check below still frees it (ListRuntime._free_buffers)
            assert b.paddr % BUF_ALIGN == 0, hex(b.paddr)
            self.mem.add_buffer(b)
            for i, off in g:
                phys[i] = b.paddr + off
        return phys

    def relocator(self, phys: dict[int, int]):
        starts, allocs = self.starts, self.allocs

        def reloc(addr: int) -> int:
            i = bisect.bisect_right(starts, addr) - 1
            if i < 0 or addr >= starts[i] + max(allocs[i].nbytes, 1) or i not in phys:
                raise ValueError(f"slot address 0x{addr:x} is in no placed allocation")
            return phys[i] + (addr - starts[i])

        return reloc


def relocate(cmds: list[K.Cmd], reloc) -> list[K.Cmd]:
    out = []
    for c in cmds:
        s = {n: K.Slot(reloc(sl.addr), sl.pitch, sl.stride) for n, sl in c.s.items() if not sl.zero()}
        out.append(K.Cmd(c.op, c.flags, c.tag, c.M, c.K, c.N, c.B, s, dict(c.p), c.note, c.hpr))
    return out


# ---------------------------------------------------------------- one arena's program
class ArenaProgram(BS.Program):
    """build_smolvla.Program on given (relocated) records, memory and executor; load() (weights + constants,
    once for all arenas) only on the first."""

    def __init__(self, policy, cmds: list[K.Cmd], mem: PhysMemory, ex: Executor, exact: bool):
        self.p, self.exact, self.cmds, self.mem, self.ex = policy, exact, cmds, mem, ex
        m = policy.model
        vwe = m.vlm_with_expert
        self.vlm = vwe.get_vlm_model()
        self.vis, self.text, self.exp = self.vlm.vision_model, self.vlm.text_model, vwe.lm_expert
        assert (
            self.vlm.connector.scale_factor == 4
            and vwe.num_vlm_layers == 16
            and vwe.self_attn_every_n_layers == 2
        )
        self._identify()

    def load(self) -> None:
        with torch.no_grad():
            self._weights()
            self._consts()

    def lang_rows(self, lang_tokens: torch.Tensor, lang_masks: torch.Tensor) -> torch.Tensor:
        """The real language tokens' embeddings x sqrt(960), in FP32 whatever the module's dtype (torch FP32
        policy: embedding lookup, then lang_emb * math.sqrt(dim) in FP32)."""
        ids = lang_tokens[0][lang_masks[0].bool()]
        if ids.numel() != CP.TQ_P - 2 * 16 - 1:
            raise ValueError(
                f"the list is built for {CP.TQ_P - 33} real language tokens, this observation has"
                f" {ids.numel()} (another task string needs another list)"
            )
        w = self.text.get_input_embeddings().weight
        emb = w[ids].float()
        return emb * math.sqrt(emb.shape[-1])


# ---------------------------------------------------------------- the IP at the register level
class FakeListMmio:
    """float_top in list mode at the register level (mock): ap_start runs exec_ref's walk (= seq_core.h
    walk()) with M / K / N from the registers; the pointer registers must be 0 (CONTRACT.md 3.1)."""

    def __init__(self, ex: Executor):
        self.ex, self.regs, self.done, self.starts = ex, {}, False, 0

    def read(self, off: int) -> int:
        if off == C.REG_AP_CTRL:
            v = 0x4 | (0x2 if self.done else 0)  # ap_idle; ap_done is clear-on-read
            self.done = False
            return v
        return self.regs.get(off, 0)

    def write(self, off: int, value: int) -> None:
        self.regs[off] = value & 0xFFFFFFFF
        if off == C.REG_AP_CTRL and value & 1:
            for r in (C.REG_W0, C.REG_W1, C.REG_W2, C.REG_W3, C.REG_XMEM, C.REG_YMEM):
                assert self.regs.get(r, 0) == 0 and self.regs.get(r + 4, 0) == 0, hex(r)
            self.starts += 1
            ret = self.ex.start(
                self.regs.get(C.REG_M, 0), self.regs.get(C.REG_K, 0), self.regs.get(C.REG_N, 0)
            )
            self.regs[C.REG_AP_RETURN] = ret
            self.done = True


class ListIp:
    """One list start: the registers of contract.start_regs, ap_start, poll ap_done, ap_return."""

    def __init__(self, mmio, poll_sleep: float = 200e-6, timeout: float = 30.0):
        self.mmio, self.poll_sleep, self.timeout = mmio, poll_sleep, timeout
        self.lock = threading.Lock()
        self.polls = 0  # ap_done reads of the last run (the engine thread's wake-ups)

    def run(
        self, list_addr: int, status_addr: int, first: int = 0, step: bool = False, coarse_s: float = 0.0
    ) -> int:
        """coarse_s > 0: one sleep of coarse_s right after ap_start, then the poll_sleep polls (the caller passes
        a time safely below the run's duration; ap_done is never seen later than one poll after that)."""
        with self.lock:
            m = self.mmio
            if not m.read(C.REG_AP_CTRL) & 0x4:
                raise RuntimeError("float_top is not idle")
            for off, v in K.start_regs(list_addr, status_addr, first, step).items():
                m.write(off, v)
            m.write(C.REG_AP_CTRL, 1)
            t0 = time.perf_counter()
            self.polls = 1
            if coarse_s > 0:
                time.sleep(min(coarse_s, self.timeout))
            while not m.read(C.REG_AP_CTRL) & 0x2:
                self.polls += 1
                if time.perf_counter() - t0 > self.timeout:
                    raise TimeoutError(f"no ap_done after {self.timeout} s (list at 0x{list_addr:x})")
                time.sleep(self.poll_sleep)
            return m.read(C.REG_AP_RETURN)


def probe_list_ip(ip: ListIp, mem: PhysMemory, list_addr: int, status: int) -> dict:
    """A one-record list (END, tag 0xE0D) at list_addr: a list-mode float_top returns (0 << 8) | END and
    writes the status block (magic, version, tag); the shipped per-call bitstream returns 1 (M = 0xA5...
    is out of its range) and touches nothing. The list buffer's first record is restored and the status
    block zeroed around it. Returns the parsed status block."""
    saved = mem.read(list_addr, C.REC_BYTES)
    mem.write(list_addr, K.encode(K.Cmd(C.OP_END, tag=0xE0D)))
    mem.write(status, bytes(C.STATUS_BYTES))
    mem.flush(list_addr, C.REC_BYTES)
    mem.flush(status, C.STATUS_BYTES)
    try:
        r = ip.run(list_addr, status)
        mem.invalidate(status, C.STATUS_BYTES)
        st = K.parse_status(mem.read(status, C.STATUS_BYTES))
    finally:
        mem.write(list_addr, saved)
        mem.flush(list_addr, C.REC_BYTES)
    if r == 1:
        raise RuntimeError(
            "the loaded float_top is the per-call engine (ap_return 1): load the list-mode build"
        )
    if r != C.ST_END or not st["magic_ok"] or st["version"] != C.CONTRACT_VERSION or st["tag"] != 0xE0D:
        raise RuntimeError(f"list probe: ap_return 0x{r:x}, status {st}")
    return st


# The variant probe: one QK_SOFTMAX record (opcode 0x41, the FUSED variant's; a literal, so the LEAN contract can
# encode it) with flags 0. FUSED: decode passes, validate_hw returns ME_FLAGS (no F_QOUT) -> ST_MODE_ERROR. LEAN:
# 0x41 is no opcode -> ST_BAD_OPCODE. Both stop before any dispatch: only the status block is written.
QKS_OPCODE = 0x41
VARIANT_TAG = 0xF05E


def variant_record() -> bytes:
    return K.encode(K.Cmd(QKS_OPCODE, 0, VARIANT_TAG))


def variant_of_result(r: int, st: dict) -> str:
    """"lean" / "fused" from the variant probe's ap_return and status block (RuntimeError on anything else)."""
    code = r & 0xFF
    if code == C.ST_BAD_OPCODE and st["code"] == "BAD_OPCODE" and st["tag"] == VARIANT_TAG and st["magic_ok"]:
        return "lean"
    if (
        code == C.ST_MODE_ERROR
        and st["code"] == "MODE_ERROR"
        and st["mode_error"] == "FLAGS"
        and st["tag"] == VARIANT_TAG
        and st["magic_ok"]
    ):
        return "fused"
    raise RuntimeError(f"variant probe: ap_return 0x{r:x}, status {st}")


def probe_variant(ip: ListIp, mem: PhysMemory, list_addr: int, status: int) -> str:
    """Which variant the loaded list-mode float_top is ("lean" / "fused"), by the variant probe record at
    list_addr (restored afterwards, as probe_list_ip)."""
    saved = mem.read(list_addr, C.REC_BYTES)
    mem.write(list_addr, variant_record())
    mem.write(status, bytes(C.STATUS_BYTES))
    mem.flush(list_addr, C.REC_BYTES)
    mem.flush(status, C.STATUS_BYTES)
    try:
        r = ip.run(list_addr, status)
        mem.invalidate(status, C.STATUS_BYTES)
        st = K.parse_status(mem.read(status, C.STATUS_BYTES))
    finally:
        mem.write(list_addr, saved)
        mem.flush(list_addr, C.REC_BYTES)
    return variant_of_result(r, st)


# ---------------------------------------------------------------- the list-mode engine check
CHECK_BYTES = 64 << 10
# byte offsets in the check buffer: list, status, then each operand on its own 4 KB page
_CK = dict(lst=0, status=4096, x=8192, xq=12288, stok=16384, w=20480, srow=28672, bias=32768, y=36864,
           ln=40960, z=45056, zs=49152)  # fmt: skip


def check_list(base: int, M: int = 64, Kc: int = 64, N: int = 5) -> list[K.Cmd]:
    """QUANT_X (x FP32 -> int16 rows + s_tok), GEMM (int16 weights in the port tiling, s_row, bias: y FP32),
    NORM (LayerNorm of y, int16 rows + scales), END: the GEMM engine and the row unit, 4 records."""
    o = {k: base + v for k, v in _CK.items()}
    port = (M // C.ENGINE_LANES) * Kc * 16
    return [
        K.Cmd(C.OP_QUANT_X, C.F_QOUT, 1, 0, Kc, N, 1,
              {"A": K.Slot(o["x"], 4 * Kc), "C": K.Slot(o["xq"], 2 * Kc), "F": K.Slot(o["stok"])}),
        K.Cmd(C.OP_GEMM, C.F_BIAS, 2, M, Kc, N, 1,
              {"A": K.Slot(o["xq"], 2 * Kc), "B": K.Slot(o["w"], port), "C": K.Slot(o["y"], 4 * M),
               "E": K.Slot(o["srow"]), "F": K.Slot(o["stok"]), "G": K.Slot(o["bias"])}),
        K.Cmd(C.OP_NORM, C.F_LN | C.F_QOUT, 3, 0, M, N, 1,
              {"A": K.Slot(o["y"], 4 * M), "C": K.Slot(o["z"], 2 * M), "E": K.Slot(o["ln"]),
               "F": K.Slot(o["zs"])}, {C.P_EPS: K.f32bits(1e-5)}),
        K.Cmd(C.OP_END, 0, 4),
    ]  # fmt: skip


def check_inputs(M: int = 64, Kc: int = 64, N: int = 5, seed: int = 0) -> dict[str, bytes]:
    """Known operands: x with a zero row and a large-range row, int16 weights, s_row, bias, gamma / beta."""
    rng = np.random.default_rng(seed)
    x = rng.standard_normal((N, Kc)).astype(np.float32)
    x[1] = 0.0  # a zero row: scale 1.0, q 0
    x[3] *= np.float32(1e3)
    wq = rng.integers(-32767, 32768, (M, Kc)).astype(np.int16)
    srow = (rng.uniform(0.5, 2.0, M) / 32767).astype(np.float32)
    bias = rng.standard_normal(M).astype(np.float32)
    ln = np.concatenate([rng.uniform(0.5, 1.5, M), rng.standard_normal(M) * 0.1]).astype(np.float32)
    return {"x": x.tobytes(), "w": K.pack_w(wq).tobytes(), "srow": srow.tobytes(), "bias": bias.tobytes(),
            "ln": ln.tobytes()}  # fmt: skip


def list_engine_check(
    backend: str = "xrt", *, mmio=None, expect_mhz: float | None = None, verbose: bool = True
) -> dict:
    """The list-mode float_top against the golden executor (exec_ref, fe="kernels": the kernels' bit-exact
    emulators + contract quantizer + contract GEMM epilogue) on one short known list: the probe (one END
    record), then check_list's QUANT_X + GEMM + NORM + END in one CMA buffer, one start. Every output byte
    (int16 rows, scales, FP32 GEMM rows) must equal the executor's run of the same list on a copy of the same
    input bytes at the same addresses, and the status block must say END after 3 commands. Board: backend
    "xrt" (root, the overlay loaded; expect_mhz: the PL clock read back must be within 0.5 % of it). Mock:
    the register-level fake (mmio: another register object at the same memory)."""
    from exec_ref import Memory as HostMemory

    mem = PhysMemory()
    if backend == "xrt":
        from fpga.board.runtime import CLOCK_TOL, IP_BASE, IP_SPAN, read_pl_clock
        from fpga.board.xrtmem import Mmio

        mhz = read_pl_clock()
        ip = ListIp(Mmio(IP_BASE, IP_SPAN), timeout=5.0)
        buf = XrtCma().allocate(CHECK_BYTES)
    else:
        buf, mhz, CLOCK_TOL = FakeCma().allocate(CHECK_BYTES), None, 0.005
    mem.add_buffer(buf)
    if backend != "xrt":
        ip = ListIp(FakeListMmio(Executor(mem, fe="kernels")) if mmio is None else mmio, poll_sleep=0)
    out: dict = {"backend": backend, "paddr": hex(buf.paddr), "clock_mhz": mhz, "ok": False}
    keep = False  # an IP that timed out may still write the buffer: then it is not freed
    try:
        if expect_mhz and backend == "xrt" and abs(mhz - expect_mhz) > CLOCK_TOL * expect_mhz:
            out["why"] = f"PL clock {mhz:.3f} MHz read back, expected {expect_mhz} MHz"
            return out
        base, o = buf.paddr, {k: buf.paddr + v for k, v in _CK.items()}
        try:
            out["probe"] = probe_list_ip(ip, mem, o["lst"], o["status"])
        except RuntimeError as e:
            out["why"] = f"probe: {e}"
            return out
        cmds = check_list(base)
        assert not K.validate_list(cmds), K.validate_list(cmds)
        mem.write(o["lst"], bytes(4096))
        mem.write(o["lst"], K.encode_list(cmds))
        mem.write(o["status"], bytes(C.STATUS_BYTES))
        for k, v in check_inputs().items():
            mem.write(o[k], v)
        for k in ("xq", "stok", "y", "z", "zs"):  # outputs poisoned: a record that does not write shows
            mem.write(o[k], b"\xa5" * 4096)
        snapshot = bytes(buf.array)
        mem.flush(base, CHECK_BYTES)
        r = ip.run(o["lst"], o["status"])
        mem.invalidate(base, CHECK_BYTES)
        got = bytes(buf.array)
        # the golden run: the same bytes at the same physical addresses in host memory
        hm = HostMemory()
        hm.add_region(base, CHECK_BYTES)
        hm.write(base, snapshot)
        gx = Executor(hm, fe="kernels")
        rg = gx.start(*(K.start_regs(o["lst"], o["status"])[reg] for reg in (C.REG_M, C.REG_K, C.REG_N)))
        want = hm.read(base, CHECK_BYTES)
        st = K.parse_status(got[_CK["status"] : _CK["status"] + C.STATUS_BYTES])
        out |= {"ap_return": hex(r), "golden_return": hex(rg), "status": st}
        sizes = {"xq": 2 * 64 * 5, "stok": 4 * 8, "y": 4 * 64 * 5, "z": 2 * 64 * 5, "zs": 4 * 8}
        res = {}
        for k, n in sizes.items():
            a, b = got[_CK[k] : _CK[k] + n], want[_CK[k] : _CK[k] + n]
            dt = np.int16 if k in ("xq", "z") else np.float32
            d = np.abs(np.frombuffer(a, dt).astype(np.float64) - np.frombuffer(b, dt).astype(np.float64))
            res[k] = {"bit_equal": a == b, "max_abs_diff": float(np.nan_to_num(d, nan=np.inf).max())}
        out["outputs"] = res
        status_ok = (
            r == rg == ((3 << 8) | C.ST_END)
            and st["code"] == "END"
            and st["done"] == 3
            and st["magic_ok"]
            and st["version"] == C.CONTRACT_VERSION
            and st["tag"] == 4
        )
        out["ok"] = bool(status_ok and all(v["bit_equal"] for v in res.values()))
        if not out["ok"]:
            out["why"] = "status" if not status_ok else "outputs differ from the golden executor"
        return out
    except TimeoutError as e:
        keep = True
        out["why"] = f"{e}; the 64 KB check buffer is kept, not freed (the IP may still write it)"
        return out
    finally:
        if not keep:
            buf.free()
        if verbose:
            print(f"{'PASS' if out['ok'] else 'FAIL'}: list engine check: {json.dumps(out, default=str)}")


# ---------------------------------------------------------------- jobs
@dataclass
class Arena:
    k: int
    prog: ArenaProgram
    run_cmds: list[K.Cmd]
    list_addr: int
    status: int
    arm_ops: dict[int, tuple] = field(default_factory=dict)  # record index -> (original record, W, b, kind)
    inputs: list[tuple[int, int]] = field(default_factory=list)  # (addr, nbytes) the ARM writes per chunk
    x_t: tuple[int, int] = (0, 0)
    # split-camera start (ListRuntime(split_start=K)): the split list in its own buffer, the index it resumes at
    # after the NOP + F_YIELD (camera 1's patch), and the inputs written before the start (camera 0's patch rows +
    # scales) and after it (the rest)
    split_cmds: list[K.Cmd] | None = None
    split_addr: int = 0
    split_resume: int = 0
    split_inputs: tuple = ((), ())


@dataclass
class Job:
    arena: Arena
    done: threading.Event = field(default_factory=threading.Event)
    error: BaseException | None = None
    t: dict = field(default_factory=dict)
    status: dict = field(default_factory=dict)
    # split-camera start (ListRuntime.run_split): the split list, opened at its yield by `gate` once the caller has
    # written the rest of the inputs; gate_error: the caller failed (the list stops at the yield); redo: the
    # caller rewrote every input, so the engine runs the default list from record 0 instead of resuming
    split: bool = False
    gate: threading.Event = field(default_factory=threading.Event)
    gate_error: BaseException | None = None
    redo: bool = False


@dataclass
class SplitHandle:
    """ListRuntime.split_begin -> split_finish / split_abort: the queued split job, its timings, when its arena
    was taken and when it was submitted."""

    job: Job
    t: dict
    held: float
    t_submit: float
    closed: bool = False


def _extent(s: K.Slot, b: int, rows: int, row_bytes: int) -> int:
    return (b - 1) * s.stride + (rows - 1) * s.pitch + row_bytes


class ListRuntime:
    """Weights, constants, arenas, lists and the engine thread for one policy.

    Start-up order: place and pack everything, set the PL clock (board), probe the IP, start the engine
    thread, and only then release the policy's PyTorch weights; any failure on the way frees every CMA buffer
    placed so far and leaves the policy untouched. close() stops it safely (see there)."""

    # on_event(kind, job): kind "submit" (caller's thread: inputs written, list queued), "start" / "end"
    # (engine thread: the list on float_top); the timing source of serve_policy_fpga.py --schedule jit
    # (jit_schedule.JitScheduler.runtime_event). None (default): no callback, nothing else changes.
    on_event = None
    coarse_wait = False  # (instances built without __init__, e.g. test_cmdlist._bare_runtime: fine polling)
    split_start = 0  # split-camera start: vision layers run per camera before the yield (0: off; run_split)
    split_gate_timeout = 5.0  # s the engine waits at the split yield for the rest of the inputs (IP idle)

    def __init__(
        self,
        policy,
        *,
        backend: str = "mock",
        arenas: int = 2,
        fe: str = "kernels",
        exact: bool = False,
        nsb: int = 10,
        arm_fp32: bool = False,
        strict: bool = True,
        low_ddr: bool = False,
        release_weights: bool = True,
        clock_mhz: float | None = DEFAULT_CLOCK_MHZ,
        mmio=None,
        verbose: bool = True,
        variant: str = "lean",
        coarse_wait: bool = False,
        split_start: int = 0,
    ):
        """clock_mhz (board): PL clock 0 set before the probe and read back (self.clock_mhz); None leaves the
        clock as loaded (still read back and logged). mmio (mock only): the register object behind ListIp,
        default FakeListMmio over the executor. variant: "lean" or "fused", the list this runtime builds; the
        start-up probe refuses a bitstream of the other variant (the mock IP is always the selected variant).
        coarse_wait: sleep through most of a whole-chunk run before polling ap_done (COARSE_FRACTION); timing
        only, the list, its inputs and outputs are the same.
        split_start K > 0: also the split-camera list per arena (fpga/kernels/split_start.py: patch + vision
        layers 0..K-1 per camera, a yield between the cameras; the same buffers), run by run_split; the default
        list and sample_actions are unchanged."""
        from collections import deque

        self.coarse_wait = coarse_wait and backend == "xrt"  # the mock IP walks inside the ap_start write
        self._f_whole: deque[float] = deque(maxlen=8)  # durations of the last whole-chunk (one start) runs
        assert backend in ("mock", "xrt"), backend
        assert variant in VARIANTS, variant
        self.variant = variant
        select_variant(variant)
        assert arenas >= 1
        assert mmio is None or backend == "mock", "mmio replaces the mock's registers only"
        t0 = time.perf_counter()
        cfg = policy.config
        assert cfg.n_obs_steps == 1 and cfg.num_steps == 10 and cfg.chunk_size == CP.TQ_E, (
            "the list is built for n_obs_steps 1, 10 steps, chunk 50"
        )
        self.policy, self.backend, self.exact, self.arm_fp32 = policy, backend, exact, arm_fp32
        self.released, self.clock_mhz, self.thread, self.place = 0, None, None, None
        self._lock = threading.Lock()  # submissions vs close()
        self._closed, self._freed = False, False
        self.free: queue.Queue[Arena] = queue.Queue()
        self.jobs: queue.Queue[Job | None] = queue.Queue()
        if backend == "xrt":
            assert not exact, "exact (FP32 shadow) mode is a mock-only list check"
            self.cma, strict = XrtCma(), False
        else:
            self.cma = FakeCma()
        self.mem = PhysMemory(shadow=exact)
        # the executor: the IP's model (mock) or only its operand helpers (board: weight tiling, ARM layers)
        self.ex = Executor(self.mem, exact=exact, fe=fe if backend == "mock" else "torch", nsb=nsb)
        plan, allocs = build_plan(variant=variant)
        self.n_records = len(plan.cmds)
        self.split_start, self._split_plan = int(split_start), None
        if self.split_start:
            assert not arm_fp32, "split_start: the 21 FP32 layers on the engine only (arm_fp32 False)"
            self._split_plan = build_split_plan(self.split_start, allocs, variant)
        # the language rows are written per chunk: each arena gets its own copy, so two chunks in flight never
        # share a host-written buffer (contract_plan puts them with the constants)
        lang_v = next(c for c in plan.cmds if c.note == "connector:lang").slot("A").addr
        lang_i = bisect.bisect_right([a.addr for a in allocs], lang_v) - 1
        list_bytes = len(plan.cmds) * C.REC_BYTES
        allocs.append(Alloc(allocs[-1].addr + allocs[-1].nbytes + BUF_ALIGN, list_bytes, BUF_ALIGN, "list"))
        allocs[-1].addr = -(-allocs[-1].addr // BUF_ALIGN) * BUF_ALIGN
        self.place = Placement(allocs, self.cma, self.mem, strict)
        try:
            self._start(policy, plan, allocs, lang_i, arenas, low_ddr, clock_mhz, mmio, t0)
        except BaseException:
            # nothing placed stays allocated (unless the IP is still running: a timed-out probe) and the
            # policy keeps its weights
            if self._wait_idle(time.monotonic() + 2.0):
                self._free_buffers()
            else:
                print("WARNING: float_top is not idle after a failed start-up: CMA buffers kept", flush=True)
            raise
        if release_weights:  # last: the runtime works, the PyTorch copy is no longer needed
            self.released = release_policy_weights(policy)
        self.t_init = time.perf_counter() - t0
        if verbose:
            b = self.bytes
            clk = "mock, no PL clock" if backend == "mock" else f"PL clock {self.clock_mhz:.3f} MHz read back"
            print(
                f"list runtime ({backend}{', exact' if exact else ''}, fe {self.ex.fe}"
                f"{'' if backend == 'xrt' else ' ' + '+'.join(sorted(self.ex.kops))}, 21 FP32 layers on the"
                f" {'ARM' if arm_fp32 else 'engine'}): {self.n_records} records x {arenas} arena(s),"
                f" {self.n_blobs} weight blobs, shared {b['shared'] / 2**20:.1f} MB + {arenas} x"
                f" {b['per_arena'] / 2**20:.1f} MB in {b['buffers']} buffers at 0x{b['lowest']:x}.."
                f"0x{b['highest_end']:x}; placed {self.t_place:.1f} s, packed {self.t_load:.1f} s; {clk};"
                f" probe OK ({self.variant.upper()} variant); {self.released:,} PyTorch weights released",
                flush=True,
            )

    def _start(self, policy, plan, allocs, lang_i, arenas, low_ddr, clock_mhz, mmio, t0) -> None:
        shared = [i for i, a in enumerate(allocs) if a.region in ("weights", "consts") and i != lang_i]
        per_arena = [i for i, a in enumerate(allocs) if a.region in ("arena", "list") or i == lang_i]
        phys0 = self.place.place(shared)
        self.arenas: list[Arena] = []
        for k in range(arenas):
            phys = dict(phys0) | self.place.place(per_arena)
            cmds = relocate(plan.cmds, self.place.relocator(phys))
            prog = ArenaProgram(policy, cmds, self.mem, self.ex, self.exact)
            list_addr, status = phys[len(allocs) - 1], self.place.relocator(phys)(plan.layout["status"])
            self.arenas.append(Arena(k, prog, cmds, list_addr, status))
            if getattr(self, "_split_plan", None) is not None:
                self._place_split(self.arenas[-1], phys)
        self.t_place = time.perf_counter() - t0
        hi = max(b.paddr + b.nbytes for b in self.place.buffers)
        if low_ddr and hi > LOW_DDR_END:
            raise MemoryError(f"buffers end at 0x{hi:x}, above low DDR (0x{LOW_DDR_END:x}); low_ddr=True")
        # weights + constants (shared), once
        t1 = time.perf_counter()
        self.arenas[0].prog.load()
        self.t_load = time.perf_counter() - t1
        self.n_blobs = self.arenas[0].prog.n_blobs
        for a in self.arenas:
            self._finish_arena(a)
        self.mem.flush_all()
        self.bytes = {
            "shared": sum(allocs[i].nbytes for i in shared),
            "per_arena": sum(allocs[i].nbytes for i in per_arena),
            "buffers": len(self.place.buffers),
            "buffer_bytes": sum(b.nbytes for b in self.place.buffers),
            "lowest": min(b.paddr for b in self.place.buffers),
            "highest_end": hi,
        }
        # the IP: clock first, then the probe (a list-mode float_top, not the per-call one)
        if self.backend == "xrt":
            from fpga.board.runtime import IP_BASE, IP_SPAN, read_pl_clock, set_pl_clock
            from fpga.board.xrtmem import Mmio

            self.clock_mhz = set_pl_clock(clock_mhz) if clock_mhz else read_pl_clock()
            print(
                f"PL clock 0: {self.clock_mhz:.3f} MHz read back"
                f" ({f'set for {clock_mhz} MHz' if clock_mhz else 'left as loaded'})",
                flush=True,
            )
            self.ip = ListIp(Mmio(IP_BASE, IP_SPAN))
            self.close_timeout = self.ip.timeout + 10.0
        else:
            self.ip = ListIp(FakeListMmio(self.ex) if mmio is None else mmio, poll_sleep=0)
            self.close_timeout = 900.0  # the emulators walk a whole chunk inside one register write
        self.probe()
        for a in self.arenas:
            self.free.put(a)
        self.thread = threading.Thread(target=self._engine, name="float_top", daemon=True)
        self.thread.start()

    # ------------------------------------------------------------ load-time helpers
    def _finish_arena(self, a: Arena) -> None:
        """The arena's run list (with the ARM layers as NOP + YIELD when arm_fp32), validated and written; the
        input and output extents."""
        prog, cmds = a.prog, a.run_cmds
        run = list(cmds)
        if self.arm_fp32:
            for i, (c, (ph, name, li, _)) in enumerate(zip(cmds, prog.roles, strict=True)):
                if c.op == C.OP_GEMM and (ph, name) in ARM_FP32:
                    W, b = prog._module_weight(ph, name, li)
                    a.arm_ops[i] = (
                        c,
                        W.detach().float().clone(),
                        None if b is None else b.detach().float().clone(),
                        name,
                    )
                    run[i] = K.Cmd(C.OP_NOP, C.F_YIELD, c.tag, note=c.note + "@arm")
            assert len(a.arm_ops) == 57, len(a.arm_ops)
        bad = K.validate_list(run)
        assert not bad, bad[:5]
        a.run_cmds = run
        blob = K.encode_list(run)
        self.mem.write(a.list_addr, blob)
        # per-chunk inputs: patches + scales, state + scale, language rows, x_t (noise in, actions out)
        pg = prog.find("vision", "patch", C.OP_GEMM)
        st = prog.find("connector", "state", C.OP_GEMM)
        lg = prog.find("connector", "lang", C.OP_COPY)
        xa = prog.find("steps", "x_t", C.OP_QUANT_X).slot("A")
        A, F = pg.slot("A"), pg.slot("F")
        a.inputs = [
            (A.addr, _extent(A, pg.B, pg.N, 2 * pg.K)),
            (F.addr, _extent(F, pg.B, 1, 4 * K.pad4(pg.N))),
            (st.slot("A").addr, 2 * st.K),
            (st.slot("F").addr, 16),
            (lg.slot("A").addr, lg.N * lg.slot("A").pitch),
            (xa.addr, CP.TQ_E * CP.A_D * 4),
        ]
        a.x_t = (xa.addr, CP.TQ_E * CP.A_D * 4)

    def _place_split(self, a: Arena, phys: dict[int, int]) -> None:
        """The split-camera list of arena a (split_start > 0): relocated with the arena's own placement (the same
        allocations as the default list), validated and written into its own list buffer (freed with the
        others); the input extents written before the start (camera 0's patch rows + scales) and after it."""
        import split_start as SS

        cmds = relocate(self._split_plan.cmds, self.place.relocator(phys))
        bad = K.validate_list(cmds)
        assert not bad, bad[:5]
        blob = K.encode_list(cmds)
        buf = self.cma.allocate(-(-len(blob) // BUF_ALIGN) * BUF_ALIGN)
        self.place.buffers.append(buf)  # first: a failed check below still frees it
        self.mem.add_buffer(buf)
        self.mem.write(buf.paddr, blob)
        a.split_cmds, a.split_addr = cmds, buf.paddr
        a.split_resume = SS.yield_index(cmds) + 1
        pg = a.prog.find("vision", "patch", C.OP_GEMM)  # the default list's record: item b at A / F + b stride
        A, F = pg.slot("A"), pg.slot("F")
        c0, c1 = cmds[0], cmds[a.split_resume]
        assert pg.B == 2 and c0.note == "vision:patch@c0" and c1.note == "vision:patch@c1"
        assert (c0.slot("A").addr, c0.slot("F").addr, c0.B) == (A.addr, F.addr, 1)
        assert (c1.slot("A").addr, c1.slot("F").addr, c1.B) == (A.addr + A.stride, F.addr + F.stride, 1)
        st = a.prog.find("connector", "state", C.OP_GEMM)
        lg = a.prog.find("connector", "lang", C.OP_COPY)
        xa = a.prog.find("steps", "x_t", C.OP_QUANT_X).slot("A")
        rows, scales = _extent(A, 1, pg.N, 2 * pg.K), 4 * K.pad4(pg.N)
        a.split_inputs = (
            ((A.addr, rows), (F.addr, scales)),
            (
                (A.addr + A.stride, rows),
                (F.addr + F.stride, scales),
                (st.slot("A").addr, 2 * st.K),
                (st.slot("F").addr, 16),
                (lg.slot("A").addr, lg.N * lg.slot("A").pitch),
                (xa.addr, CP.TQ_E * CP.A_D * 4),
            ),
        )

    def probe(self) -> None:
        a = self.arenas[0]
        self.probe_status = probe_list_ip(self.ip, self.mem, a.list_addr, a.status)
        loaded = probe_variant(self.ip, self.mem, a.list_addr, a.status)
        if loaded != self.variant:
            raise RuntimeError(
                f"the loaded float_top is the {loaded.upper()} variant but this runtime built the"
                f" {self.variant.upper()} list: load the matching bitstream or pass variant={loaded!r}"
            )
        self.loaded_variant = loaded

    # ------------------------------------------------------------ per chunk
    def sample_actions(self, images, img_masks, lang_tokens, lang_masks, state, noise=None) -> tuple:
        """VLAFlowMatching.sample_actions on the FPGA: (x_t [1][50][32], timings). Thread-safe: each call
        takes a free arena (blocks while all are in flight) and queues its list for the engine thread."""
        t = {}
        t0 = time.perf_counter()
        if len(images) != 2 or not all(bool(mk.all()) for mk in img_masks):
            raise ValueError("the list is built for 2 present cameras")
        if state.shape[0] != 1:
            raise ValueError("batch size 1 only")
        if noise is None:
            noise = self.policy.model.sample_noise(
                (1, CP.TQ_E, self.policy.config.max_action_dim), state.device
            )
        a = self._take_arena()
        held = time.perf_counter()
        t["wait_arena"] = held - t0
        try:
            t1 = time.perf_counter()
            self._write_inputs(a, images, lang_tokens, lang_masks, state, noise)
            t["inputs"] = time.perf_counter() - t1
            job = Job(a)
            self._submit(job)
            job.done.wait()  # always set: run, failed by the engine (IP timeout) or failed by close()
            if job.error is not None:
                raise job.error
            t3 = time.perf_counter()
            self.mem.invalidate(*a.x_t)
            x = self.mem.view(
                a.x_t[0], (1, CP.TQ_E, CP.A_D), (CP.TQ_E * 4 * CP.A_D, 4 * CP.A_D, 4), torch.float32
            ).clone()
            t["read"] = time.perf_counter() - t3
        finally:
            t["arena_span"] = (held, time.perf_counter())  # this call held arena a (check_inflight)
            self.free.put(a)
        if not torch.isfinite(x).all():
            raise FloatingPointError("x_t has NaN/Inf (CONTRACT.md review #27)")
        t |= job.t
        t["arena"] = a.k
        t["status"] = job.status
        return x, t

    def run_split(self, write_first, write_rest) -> tuple:
        """One chunk on the split-camera list (split_start > 0): x_t [1][50][32] and timings, like sample_actions.

        write_first(arena) writes camera 0's patch rows + scales (patch item 0, as the default writers do); they are
        flushed and the list is queued ("submit"): float_top runs camera 0's patch + vision layers 0..K-1 while
        write_rest(arena) writes everything else (camera 1's patch rows + scales, state, language rows, x_t = the
        noise) in the caller's thread. Its return value: True if it rewrote EVERY input instead (the caller found
        camera 0's inputs were not the ones it would write now): the engine then runs the default list from record
        0 once the yield is reached. The rest is flushed, the gate opened ("gate") and the list resumes at camera 1's
        patch (at once, or as soon as camera 0's records reach the yield). A write_rest that raises stops the list
        at the yield (the caller gets the error once float_top is idle again)."""
        return self.split_finish(self.split_begin(write_first), write_rest)

    def split_begin(self, write_first) -> SplitHandle:
        """run_split's first half: a free arena (blocks while all are in flight), write_first(arena), its flush and
        the split list queued. The caller MUST end it with split_finish (or split_abort): the arena stays held."""
        if not self.split_start:
            raise RuntimeError("split_begin needs ListRuntime(split_start=K)")
        t = {}
        t0 = time.perf_counter()
        a = self._take_arena()
        held = time.perf_counter()
        t["wait_arena"] = held - t0
        try:
            write_first(a)
            for addr, n in a.split_inputs[0]:
                self.mem.flush(addr, n)
            t["inputs_first"] = time.perf_counter() - held
            job = Job(a, split=True)
            self._submit(job)
        except BaseException:
            self.free.put(a)
            raise
        return SplitHandle(job, t, held, time.perf_counter())

    def split_finish(self, h: SplitHandle, write_rest) -> tuple:
        """run_split's second half: write_rest(arena) (True: it rewrote every input -> the default list from 0), the
        flush, the gate, the wait for the chunk, x_t. The arena is given back whatever happens."""
        assert not h.closed, "split_finish / split_abort called twice"
        h.closed = True
        job, t = h.job, h.t
        a = job.arena
        try:
            err = None
            try:
                redo = bool(write_rest(a))
                for addr, n in a.split_inputs[1] + (a.split_inputs[0] if redo else ()):
                    self.mem.flush(addr, n)
                job.redo = redo
            except BaseException as e:  # noqa: BLE001 - re-raised below, after float_top stopped
                err = job.gate_error = e
            t["inputs_rest"] = time.perf_counter() - h.t_submit
            job.gate.set()
            self._event("gate", job)
            job.done.wait()  # always set: run, failed by the engine (at the yield too) or by close()
            if err is not None:
                raise err
            if job.error is not None:
                raise job.error
            t3 = time.perf_counter()
            self.mem.invalidate(*a.x_t)
            x = self.mem.view(
                a.x_t[0], (1, CP.TQ_E, CP.A_D), (CP.TQ_E * 4 * CP.A_D, 4 * CP.A_D, 4), torch.float32
            ).clone()
            t["read"] = time.perf_counter() - t3
        finally:
            t["arena_span"] = (h.held, time.perf_counter())
            self.free.put(a)
        if not torch.isfinite(x).all():
            raise FloatingPointError("x_t has NaN/Inf (CONTRACT.md review #27)")
        t |= job.t
        t["inputs"] = t["inputs_first"] + t["inputs_rest"]
        t["arena"] = a.k
        t["status"] = job.status
        return x, t

    def split_abort(self, h: SplitHandle, error: BaseException) -> None:
        """End a split_begin without its chunk: the list stops at the yield, then the arena is given back."""
        if h.closed:
            return

        def fail(_a):
            raise error

        try:
            self.split_finish(h, fail)
        except BaseException:  # noqa: BLE001 - the caller already has its error
            pass

    def _split_gate(self, job: Job) -> None:
        """Engine thread, float_top idle at the split yield: wait for the caller's gate (the stall is
        t["gate_wait"]); raise if the caller failed, the runtime closed or the gate stays shut."""
        t0 = time.perf_counter()
        self._event("yield", job)
        while not job.gate.wait(0.02):
            if self._closed:
                raise RuntimeError("the list runtime was closed at the split yield")
            if time.perf_counter() - t0 > self.split_gate_timeout:
                raise TimeoutError(f"split start: the rest of the inputs not written within {self.split_gate_timeout} s")
        job.t["gate_wait"] = time.perf_counter() - t0
        if job.gate_error is not None:
            e = job.gate_error
            raise RuntimeError(f"split start: writing the rest of the inputs failed ({type(e).__name__}: {e})")
        self._event("resume", job)

    def _split_hist(self, idx: int):
        """Durations of the last split-list segments that start at record idx (coarse_wait)."""
        from collections import deque

        h = getattr(self, "_f_split", None)
        if h is None:
            h = self._f_split = {}
        return h.setdefault(idx, deque(maxlen=8))

    def _submit(self, job: Job) -> None:
        """Queue a job's list for the engine thread (FIFO, one list on float_top at a time)."""
        with self._lock:  # close() fails every job queued before it and accepts none after
            if self._closed:
                raise RuntimeError("the list runtime is closed")
            job.t["submit"] = time.perf_counter()
            self._event("submit", job)  # before the engine thread can see it ("start" always follows)
            self.jobs.put(job)

    def _event(self, kind: str, job: Job) -> None:
        cb = self.on_event
        if cb is None:
            return
        try:
            cb(kind, job)
        except Exception as e:  # noqa: BLE001 - a scheduler's bug must not stop the engine
            print(f"WARNING: list runtime on_event({kind!r}) raised {type(e).__name__}: {e}", flush=True)

    def _take_arena(self) -> Arena:
        """A free arena; waits while all are in flight, raises once the runtime is closed."""
        while True:
            if self._closed:
                raise RuntimeError("the list runtime is closed")
            try:
                a = self.free.get(timeout=0.05)
            except queue.Empty:
                continue
            if self._closed:
                self.free.put(a)
                raise RuntimeError("the list runtime is closed")
            return a

    def _write_inputs(self, a: Arena, images, lang_tokens, lang_masks, state, noise) -> None:
        prog = a.prog
        with torch.no_grad():
            pt = torch.stack(
                [
                    im[0].float().reshape(3, 16, 16, 16, 16).permute(1, 3, 0, 2, 4).reshape(256, 768)
                    for im in images
                ]
            )
            prog._put_qin(prog.find("vision", "patch", C.OP_GEMM), "A", "F", pt)
            prog._put_qin(
                prog.find("connector", "state", C.OP_GEMM), "A", "F", state.float().reshape(1, 1, -1)
            )
            lr = prog.lang_rows(lang_tokens, lang_masks)
            self.mem.write(prog.find("connector", "lang", C.OP_COPY).slot("A").addr, lr.numpy().tobytes())
            self.mem.write(a.x_t[0], noise[0].float().contiguous().numpy().tobytes())
        for addr, n in a.inputs:
            self.mem.flush(addr, n)

    def _engine(self) -> None:
        while True:
            job = self.jobs.get()
            if job is None:
                return
            started = False
            try:
                if self._closed:
                    raise RuntimeError("the list runtime was closed before this chunk started")
                self._event("start", job)
                started = True
                self._run(job)
            except BaseException as e:  # noqa: BLE001 - handed to the caller
                job.error = e
            if started:
                self._event("end", job)
            job.done.set()

    def _run(self, job: Job) -> None:
        a, t = job.arena, job.t
        t["wait_engine"] = time.perf_counter() - t.pop("submit")
        t["fpga"], t["arm_gemm"], starts, idx, done = 0.0, 0.0, 0, 0, 0
        t["polls"] = 0
        # split-camera start (run_split): the split list, resumed at its yield once the caller's gate opens
        split = getattr(job, "split", False)
        if split and job.gate.is_set() and job.gate_error is not None:  # (review) aborted before its list started:
            e = job.gate_error  # camera 1's records would only stop at the yield, delaying the next chunk ~40 ms
            raise RuntimeError(f"split start: the caller failed before the list started ({type(e).__name__}: {e})")
        lst, n_cmds = (a.split_addr, len(a.split_cmds)) if split else (a.list_addr, len(a.run_cmds))
        t_yield = None
        while True:
            # coarse wait (whole-chunk starts only): sleep through most of the list instead of ~3,000 200-us
            # polls, each a wake-up + GIL acquisition on a core pre/post, sshd and the gRPC receive share
            coarse = 0.0
            if self.coarse_wait and idx == 0 and not a.arm_ops and len(self._f_whole) >= 3 and lst == a.list_addr:
                coarse = COARSE_FRACTION * min(self._f_whole) - COARSE_GUARD_S
            elif self.coarse_wait and split and lst == a.split_addr and len(self._split_hist(idx)) >= 3:
                coarse = COARSE_FRACTION * min(self._split_hist(idx)) - COARSE_GUARD_S  # per split segment
            t0 = time.perf_counter()
            if t_yield is not None:  # split: the yield seen -> this restart (the gate wait included)
                t["split_gap"] = t0 - t_yield
                t_yield = None
            if coarse > 0:
                r = self.ip.run(lst, a.status, idx, coarse_s=coarse)
            else:
                r = self.ip.run(lst, a.status, idx)
            dt = time.perf_counter() - t0
            t["fpga"] += dt
            t["polls"] += getattr(self.ip, "polls", 0)
            starts += 1
            nxt, code = r >> 8, r & 0xFF
            if code == C.ST_YIELD:  # the status block's done count is per start: sum it
                self.mem.invalidate(a.status, C.STATUS_BYTES)
                ys = K.parse_status(self.mem.read(a.status, C.STATUS_BYTES))
                done += ys["done"]
            if code == C.ST_YIELD:
                if self._closed:  # the IP is idle at a yield: stop here instead of finishing the chunk
                    raise RuntimeError(f"the list runtime was closed mid-chunk (yield before record {nxt})")
                if split and lst == a.split_addr and nxt == a.split_resume:  # camera 0's part done
                    t["split_first"], t["split_first_cycles"] = dt, ys.get("cycles")
                    if self.coarse_wait:
                        self._split_hist(idx).append(dt)
                    t_yield = time.perf_counter()
                    self._split_gate(job)  # the caller's rest of the inputs (raises: the list stays stopped)
                    if job.redo:  # every input rewritten by the caller: the default list from record 0
                        lst, n_cmds, idx, done = a.list_addr, len(a.run_cmds), 0, 0
                        t["split_redo"] = True
                    else:
                        idx = nxt
                    continue
                if nxt - 1 in a.arm_ops:
                    t1 = time.perf_counter()
                    arm_gemm(self.mem, self.ex, *a.arm_ops[nxt - 1])
                    t["arm_gemm"] += time.perf_counter() - t1
                idx = nxt
                continue
            break
        self.mem.invalidate(a.status, C.STATUS_BYTES)
        st = K.parse_status(self.mem.read(a.status, C.STATUS_BYTES))
        st["list_starts"] = starts
        st["done_all_starts"] = done + st["done"]
        job.status = st
        ok = (
            code == C.ST_END
            and st["done_all_starts"] == n_cmds - 1
            and nxt == n_cmds - 1
            and st["magic_ok"]
            and st["version"] == C.CONTRACT_VERSION
            and st["code"] == "END"
        )
        if not ok:
            raise RuntimeError(f"list stopped: ap_return 0x{r:x} ({K.parse_return(r)}), status {st}")
        if starts == 1 and self.coarse_wait:  # a whole chunk in one start: bounds the next coarse wait
            self._f_whole.append(dt)
        elif split and self.coarse_wait and lst == a.split_addr:  # the split list's second segment
            self._split_hist(idx).append(dt)

    def close(self, timeout: float | None = None) -> bool:
        """Stop the runtime without freeing memory the IP or a caller may still use, and without blocking
        forever:
          1. accept no new chunk (callers waiting for an arena or submitting get RuntimeError);
          2. fail every queued chunk that has not started (its caller gets RuntimeError);
          3. the running chunk finishes, or stops at its next yield (arm_fp32: an ARM layer's yield);
          4. wait for the engine thread, for float_top's ap_idle and for every arena to come back from its
             caller (x_t read), all within one deadline (timeout, default: the IP's poll timeout + 10 s on the
             board, 900 s for the mock's emulators);
          5. free every CMA buffer.
        Returns True when freed. If anything is still running at the deadline the buffers are kept (a leak
        is safe, freeing CMA that the IP may still write is not), a warning says why and False is returned;
        calling close() again retries. Idempotent once freed."""
        if self._freed:
            return True
        with self._lock:
            self._closed = True
            failed = 0
            while True:
                try:
                    job = self.jobs.get_nowait()
                except queue.Empty:
                    break
                if job is not None:
                    job.error = RuntimeError("the list runtime was closed before this chunk started")
                    job.done.set()
                    failed += 1
            self.jobs.put(None)  # the engine thread's stop
        deadline = time.monotonic() + (self.close_timeout if timeout is None else timeout)
        problems = []
        if self.thread is not None:
            self.thread.join(max(0.0, deadline - time.monotonic()))
            if self.thread.is_alive():
                problems.append("the engine thread is still running a chunk")
        if not problems and not self._wait_idle(deadline):
            problems.append("float_top is not idle (ap_idle 0)")
        while self.free.qsize() < len(self.arenas) and time.monotonic() < deadline:
            time.sleep(0.005)
        if self.free.qsize() < len(self.arenas):
            problems.append(f"{len(self.arenas) - self.free.qsize()} arena(s) still held by a caller")
        if problems:
            print(
                f"WARNING: list runtime close: {'; '.join(problems)} at the deadline; the"
                f" {len(self.place.buffers)} CMA buffers are kept, not freed",
                flush=True,
            )
            return False
        self._free_buffers()
        if failed:
            print(f"list runtime closed: {failed} queued chunk(s) failed, not run", flush=True)
        return True

    def _wait_idle(self, deadline: float) -> bool:
        """float_top's ap_idle, polled until the deadline (under the IP lock: no start can race it)."""
        ip = getattr(self, "ip", None)
        if ip is None:
            return True
        if not ip.lock.acquire(timeout=max(0.0, deadline - time.monotonic())):
            return False
        try:
            while not ip.mmio.read(C.REG_AP_CTRL) & 0x4:
                if time.monotonic() >= deadline:
                    return False
                time.sleep(0.001)
            return True
        finally:
            ip.lock.release()

    def _free_buffers(self) -> None:
        """Free every placed buffer and forget them (a later access is an IndexError, not a stale mapping)."""
        if self.place is not None:
            for b in self.place.buffers:
                b.free()
            self.place.buffers.clear()
        self.mem.bases.clear()
        self.mem.bufs.clear()
        self.mem.regions.clear()
        self._closed = self._freed = True


def arm_gemm(
    mem: PhysMemory, ex: Executor, c: K.Cmd, W: torch.Tensor, b: torch.Tensor | None, name: str
) -> None:
    """One GEMM record on the ARM in FP32: x = q * s_tok (its int16 input as the engine sees it), y = x W^T
    + b with the layer's FP32 weights (rows padded to M with zeros); then + D / += C as the record says.
    action_out_proj ("a_out+euler"): x_t += dt * v_t, torch's Euler step (the record's -0.1 fold is the
    engine's)."""
    A, Cy, D, Fs = c.slot("A"), c.slot("C"), c.slot("D"), c.slot("F")
    assert c.B == 1 and c.par(C.P_SEGC) == 0, "the 21 FP32 layers are single-item, no row groups"
    M, Kc, N = c.M, c.K, c.N
    for s, rows, rb in ((A, N, 2 * Kc), (Fs, 1, 4 * K.pad4(N)), (Cy, N, 4 * M)):
        mem.invalidate(s.addr, _extent(s, 1, rows, rb))
    if c.flags & C.F_ADD_D:
        mem.invalidate(D.addr, _extent(D, 1, N, 4 * M))
    with torch.no_grad():
        q = ex.rows_i16(A, 0, N, Kc).float()
        s = ex.vec_f32(Fs, 0, N).clone()
        x = q * s[:, None]
        Wp = torch.zeros(M, Kc)
        Wp[: W.shape[0]] = W
        bp = None
        if b is not None:
            bp = torch.zeros(M)
            bp[: b.shape[0]] = b
        y = torch.nn.functional.linear(x, Wp, bp)
        out = mem.view(Cy.addr, (N, M), (Cy.pitch, 4), torch.float32)
        if name == "a_out+euler":
            y = out + DT * y
        elif c.flags & C.F_ADD_D:
            y = y + mem.view(D.addr, (N, M), (D.pitch, 4), torch.float32)
        elif c.flags & C.F_ACC:
            y = out + y
        # GEMM p6 = P_ACT (emit_act; here action_time_mlp_in's EPI_SILU): the activation the engine applies to
        # its epilogue output, with the engine's own front end (gs_emu, the executor's table size), as the
        # unfused list's SILU_MUL record computed it on the engine; the next record is the QUANT_X of it
        y = torch.from_numpy(epi_act(y.numpy(), c.par(C.P_ACT), act_hw(ex.nsb)))
        mem.wview(Cy.addr, (N, y.shape[1]), (Cy.pitch, 4), torch.float32).copy_(y)
    mem.flush(Cy.addr, _extent(Cy, 1, N, 4 * y.shape[1]))


def release_policy_weights(policy) -> int:
    """Free every parameter the list path no longer needs (the board has 4 GB): all of them but the language
    embedding table (lang_rows). Returns the number of values released. Afterwards the policy's PyTorch
    paths (select_action, which runs the model itself) raise a clear error instead of failing on empty
    parameters; predict_action_chunk must be the list's (install)."""
    import types

    keep = policy.model.vlm_with_expert.get_vlm_model().text_model.get_input_embeddings().weight
    n = 0
    for p in policy.parameters():
        if p is keep or p.numel() == 0:
            continue
        n += p.numel()
        p.data = torch.empty(0, dtype=p.dtype, device=p.device)

    def released(self, *args, **kwargs):
        raise RuntimeError(
            "select_action runs SmolVLA in PyTorch, but its weights were released to the FPGA command list"
            " (ListRuntime(release_weights=True)): call predict_action_chunk, which runs the list (LeRobot's"
            " policy server does), or build the ListRuntime with release_weights=False"
        )

    policy.select_action = types.MethodType(released, policy)
    policy._fpga_weights_released = n
    return n


def predict_action_chunk(policy, rt: ListRuntime, batch: dict, noise=None, timings: dict | None = None):
    """SmolVLAPolicy.predict_action_chunk through the list, without the policy's shared observation queues
    (populate_queues / self._queues): every call keeps its own tensors, so two calls can be in flight at once
    (design study 6, 3). Same numbers as the policy's own for n_obs_steps 1 (the queue holds just this batch:
    prepare_images / prepare_state then take [:, -1] of a 1-step stack, i.e. the tensor itself)."""
    from lerobot.utils.constants import OBS_LANGUAGE_ATTENTION_MASK, OBS_LANGUAGE_TOKENS

    t0 = time.perf_counter()
    with torch.no_grad():
        b = policy._prepare_batch(dict(batch))
        images, img_masks = policy.prepare_images(b)
        state = policy.prepare_state(b)
        lang_tokens, lang_masks = b[OBS_LANGUAGE_TOKENS], b[OBS_LANGUAGE_ATTENTION_MASK]
        t_prep = time.perf_counter() - t0
        actions, t = rt.sample_actions(images, img_masks, lang_tokens, lang_masks, state, noise)
        t1 = time.perf_counter()
        actions = actions[:, :, : policy.config.action_feature.shape[0]]
        if policy.config.adapt_to_pi_aloha:
            actions = policy._pi_aloha_encode_actions(actions)
    t["prep"] = t_prep
    t["post"] = time.perf_counter() - t1
    t["total"] = time.perf_counter() - t0
    # host time outside the FPGA: everything but the IP runs and the waits for another inference (a free
    # arena, the engine busy with another arena's list)
    t["host_outside_fpga"] = t["total"] - t["fpga"] - t["wait_engine"] - t["wait_arena"]
    if timings is not None:
        timings.update(t)
    return actions


def install(policy, rt: ListRuntime) -> None:
    """policy.predict_action_chunk -> the list (what LeRobot's policy server calls); the last call's timings
    in last_timings(policy) (per thread)."""
    import types

    local = threading.local()

    def fwd(self, batch, noise=None, **kw):
        extra = sorted(k for k, v in kw.items() if v is not None)
        if extra:  # LeRobot's real-time chunking (inference_delay, prev_chunk_left_over, execution_horizon)
            raise TypeError(
                f"predict_action_chunk on the FPGA command list takes only batch and noise, not {extra}:"
                " the list has no real-time chunking (RTC); call it without them"
            )
        t = {}
        out = predict_action_chunk(self, rt, batch, noise=noise, timings=t)
        local.t = t
        return out

    policy.predict_action_chunk = types.MethodType(fwd, policy)
    policy._fpga_list_runtime = rt
    policy._fpga_list_local = local


def last_timings(policy) -> dict:
    return getattr(policy._fpga_list_local, "t", {})


def status_words(raw: bytes) -> list[int]:
    return list(struct.unpack("<12I", raw[: C.STATUS_BYTES]))


# ---------------------------------------------------------------- replay and server helpers
def replay(policy, frames: list[dict], verbose: bool = True) -> list[dict]:
    """Each replay frame (fpga/board/run_smolvla.py's frame_*.pt: batch, noise, ref_chunk_raw) through the
    installed list path, one after the other: the chunk, its max |chunk - ref| and the timings."""
    rows = []
    for d in frames:
        t0 = time.perf_counter()
        ch = policy.predict_action_chunk(dict(d["batch"]), noise=d["noise"])
        wall = time.perf_counter() - t0
        t = dict(last_timings(policy))
        st = t.pop("status", {})
        row = {
            "frame": int(d["frame"]),
            "max_abs_diff_normalized": float((ch.float() - d["ref_chunk_raw"].float()).abs().max()),
            "seconds_per_chunk": round(wall, 3),
            "fpga_seconds": round(t["fpga"], 3),
            "host_outside_fpga_ms": round(1e3 * t["host_outside_fpga"], 2),
            "host_ms": {
                k: round(1e3 * t[k], 2) for k in ("prep", "inputs", "read", "post", "arm_gemm") if k in t
            },
            "arena": t.get("arena"),
            "list_starts": st.get("list_starts"),
            "status": st.get("code"),
            "commands_done": st.get("done_all_starts"),
        }
        rows.append(row | {"_chunk": ch})
        if verbose:
            print(json.dumps(row), flush=True)
    return rows


def check_inflight(policy, frames: list[dict], expect: list[torch.Tensor], k: int = 2) -> dict:
    """The same frames with k calls in flight at once (k threads, one frame each, all started together):
    every chunk must equal the one-at-a-time chunk bit for bit (each in-flight inference has its own arena
    and tensors), and with k > 1 two calls must have held different arenas at the same time (the intervals
    from taking the arena to giving it back, sample_actions' arena_span, overlap by > 0 s)."""
    import concurrent.futures as cf

    barrier = threading.Barrier(min(k, len(frames)))
    spans: list[tuple] = [None] * len(frames)

    def one(i):
        d = frames[i]
        if i < k:
            barrier.wait()
        t0 = time.perf_counter()
        ch = policy.predict_action_chunk(dict(d["batch"]), noise=d["noise"])
        t = last_timings(policy)
        spans[i] = (
            t0,
            time.perf_counter(),
            t.get("arena"),
            t.get("wait_arena", 0.0),
            t.get("wait_engine", 0.0),
            t.get("arena_span"),
        )
        return ch

    t0 = time.perf_counter()
    with cf.ThreadPoolExecutor(max_workers=k) as pool:
        chunks = list(pool.map(one, range(len(frames))))
    wall = time.perf_counter() - t0
    equal = [bool(torch.equal(a, b)) for a, b in zip(chunks, expect, strict=True)]
    overlap, pair = 0.0, None  # the largest time two calls held different arenas at once
    for i in range(len(spans)):
        for j in range(i + 1, len(spans)):
            (ai, hi), (aj, hj) = (spans[i][2], spans[i][5]), (spans[j][2], spans[j][5])
            if ai == aj or hi is None or hj is None:
                continue
            ov = min(hi[1], hj[1]) - max(hi[0], hj[0])
            if ov > overlap:
                overlap, pair = ov, (int(frames[i]["frame"]), int(frames[j]["frame"]))
    need = k > 1 and len(frames) > 1
    return {
        "inflight": k,
        "frames": [int(d["frame"]) for d in frames],
        "bit_equal_to_sequential": equal,
        "arenas": [s[2] for s in spans],
        "wait_arena_s": [round(s[3], 3) for s in spans],
        "wait_engine_s": [round(s[4], 3) for s in spans],
        "wall_s": round(wall, 2),
        "arena_overlap_s": round(overlap, 3),
        "overlap_frames": pair,
        "overlap_required": need,
        "ok": all(equal) and (overlap > 0 or not need),
    }


def patch_policy_server(ps, inflight: int) -> None:
    """LeRobot's PolicyServer (async_inference/policy_server.py, 0.6.2) for `inflight` inferences at once
    (design study 6): the observation queue holds `inflight` observations instead of 1, and with inflight > 1
    the "too similar to the last processed observation" filter is skipped (the second observation of a pair is
    nearly identical to the first by design); the already-predicted-timestep check and the "no policy loaded"
    RuntimeError (lerobot_features is None) stay, in LeRobot's order. gRPC already runs 4
    worker threads, so `inflight` <= 4 GetActions can be in predict_action_chunk at once."""
    from queue import Queue

    if inflight <= 1:
        return
    not_loaded = getattr(
        ps,
        "_POLICY_NOT_LOADED",
        "No policy loaded: SendPolicyInstructions must be received before running inference",
    )
    init, reset = ps.PolicyServer.__init__, ps.PolicyServer._reset_server

    def __init__(self, config):  # noqa: N807
        init(self, config)
        self.observation_queue = Queue(maxsize=inflight)

    def _reset_server(self):
        reset(self)
        self.observation_queue = Queue(maxsize=inflight)

    def _obs_sanity_checks(self, obs, previous_obs):  # LeRobot's checks minus observations_similar
        with self._predicted_timesteps_lock:
            if obs.get_timestep() in self._predicted_timesteps:
                return False
        if self.lerobot_features is None:
            raise RuntimeError(not_loaded)
        return True

    ps.PolicyServer.__init__ = __init__
    ps.PolicyServer._reset_server = _reset_server
    ps.PolicyServer._obs_sanity_checks = _obs_sanity_checks
    ps.PolicyServer._fpga_inflight = inflight
