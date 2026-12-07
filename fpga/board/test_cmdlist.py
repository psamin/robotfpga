"""fpga/board/cmdlist.py without a board: the plan's placement into physical buffers and the relocation of
every record (shared weights once, one arena per inference in flight, nothing outside its allocation, both
lists valid), the register-level list start against the golden executor's walk (END, YIELD, step, NO_LEGACY),
the probe that refuses the per-call bitstream, the FP32 ARM GEMM of the 21 FP32-stored layers (epilogue,
padding, Euler step), the LeRobot server patch for two in flight, the language trim and the dead-layer fusion
rule. Needs numpy and torch (no checkpoint).

With FPGA_CKPT=<checkpoint dir> and FPGA_BATCHES=<dir of frame_*.pt> also the whole policy on frame 0 through
the list in exact mode (no quantization: the wiring check, <= 2e-5), with the 21 layers on the engine and on
the ARM, and two calls in flight against one at a time (bit-equal).

    <venv>/python -m pytest fpga/board/test_cmdlist.py -q
    <venv>/python fpga/board/test_cmdlist.py            # without pytest
"""

import os
import sys
import threading
import types
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from fpga.board import cmdlist as CL  # noqa: E402
from fpga.board.runtime import fusion_groups, trim_tokens  # noqa: E402

K, C = CL.K, CL.C


def _placed(strict: bool, arenas: int = 2):
    plan, allocs = CL.build_plan()
    allocs.append(CL.Alloc(-(-(allocs[-1].addr + allocs[-1].nbytes) // 4096) * 4096, 4096, 4096, "list"))
    mem = CL.PhysMemory()
    pl = CL.Placement(allocs, CL.FakeCma(), mem, strict)
    shared = [i for i, a in enumerate(allocs) if a.region in ("weights", "consts")]
    per = [i for i, a in enumerate(allocs) if a.region in ("arena", "list")]
    phys0 = pl.place(shared)
    lists = []
    for _ in range(arenas):
        phys = dict(phys0) | pl.place(per)
        lists.append((phys, CL.relocate(plan.cmds, pl.relocator(phys))))
    return plan, allocs, mem, pl, shared, per, lists


def test_placement_and_relocation():
    for strict in (True, False):
        plan, allocs, mem, pl, shared, per, lists = _placed(strict)
        (p0, c0), (p1, c1) = lists
        assert all(p0[i] == p1[i] for i in shared)  # weights + constants: one copy
        assert all(p0[i] != p1[i] for i in per)  # activations: one copy per arena
        for cmds in (c0, c1):
            assert not K.validate_list(cmds)
            assert len(cmds) == len(plan.cmds) == 2701
        # every relocated slot address lies in a buffer, at the same offset inside its allocation
        n_slots = 0
        for v, r in zip(plan.cmds, c0, strict=True):
            for name, sl in v.s.items():
                if sl.zero():
                    continue
                i = int(np.searchsorted([a.addr for a in allocs], sl.addr, side="right")) - 1
                assert r.s[name].addr - p0[i] == sl.addr - allocs[i].addr
                mem._index(r.s[name].addr, 1)
                n_slots += 1
        assert n_slots > 10000
        # buffers: 4 KB aligned, inside the contract's 40-bit space, non-overlapping (add_buffer asserts)
        assert all(b.paddr % 4096 == 0 and b.paddr + b.nbytes < 1 << 40 for b in pl.buffers)
        if not strict:
            assert all(b.nbytes <= CL.SLAB_BYTES for b in pl.buffers)  # no allocation is larger than a slab
    print("placement: strict and slab-packed, 2 arenas, 2,701 records each valid")


def test_relocation_refuses_unplaced():
    plan, allocs, mem, pl, shared, per, lists = _placed(True, arenas=1)
    reloc = pl.relocator({i: 0x4000_0000 for i in shared})  # arena not placed
    try:
        CL.relocate(plan.cmds, reloc)
    except ValueError:
        return
    raise AssertionError("an arena address relocated without a placement")


def _mini():
    """A tiny memory and list: QUANT_X of 3 rows x 16 -> int16 rows + scales, COPY, END."""
    mem = CL.PhysMemory()
    cma = CL.FakeCma()
    buf = cma.allocate(1 << 16)
    mem.add_buffer(buf)
    a = buf.paddr
    x = np.arange(48, dtype=np.float32).reshape(3, 16) - 20.5
    mem.write(a, x.tobytes())
    cmds = [
        K.Cmd(
            C.OP_QUANT_X,
            C.F_QOUT,
            0,
            0,
            16,
            3,
            1,
            {"A": K.Slot(a, 64), "C": K.Slot(a + 4096, 32), "F": K.Slot(a + 8192)},
        ),
        K.Cmd(C.OP_COPY, C.F_YIELD, 1, 0, 16, 3, 1, {"A": K.Slot(a, 64), "C": K.Slot(a + 12288, 64)}),
        K.Cmd(C.OP_END, 0, 2),
    ]
    assert not K.validate_list(cmds)
    lst, status = a + 32768, a + 40960
    mem.write(lst, K.encode_list(cmds))
    return mem, x, cmds, lst, status, a


def test_fake_ip_walk_and_yield():
    mem, x, cmds, lst, status, a = _mini()
    ex = CL.Executor(mem, fe="torch")
    mmio = CL.FakeListMmio(ex)
    ip = CL.ListIp(mmio, poll_sleep=0)
    r = ip.run(lst, status, 0)
    assert r == (2 << 8) | C.ST_YIELD, hex(r)  # COPY carries F_YIELD: resume at 2
    q, s = K.quant_rows(x)
    got = mem.view(a + 4096, (3, 16), (32, 2), torch.int16).numpy()
    assert np.array_equal(got, q)
    assert np.array_equal(mem.view(a + 8192, (4,), (4,)).numpy(), np.append(s, np.float32(1.0)))
    assert np.array_equal(mem.view(a + 12288, (3, 16), (64, 4)).numpy(), x)
    r = ip.run(lst, status, 2)
    assert r == (2 << 8) | C.ST_END, hex(r)
    st = K.parse_status(mem.read(status, C.STATUS_BYTES))
    assert (
        st["magic_ok"] and st["version"] == C.CONTRACT_VERSION and st["code"] == "END" and st["starts"] == 2
    )
    r = ip.run(lst, status, 0, step=True)
    assert r == (1 << 8) | C.ST_STEP, hex(r)
    mmio.write(C.REG_M, 0x1234)  # no list magic: the IP refuses and touches nothing
    mmio.write(C.REG_AP_CTRL, 1)
    assert mmio.read(C.REG_AP_RETURN) == C.ST_NO_LEGACY
    for off, v in K.start_regs(lst, status, 0).items():
        mmio.write(off, v)
    mmio.write(C.REG_W0, 0x1000)  # list mode needs every pointer register at 0 (CONTRACT.md 3.1)
    try:
        mmio.write(C.REG_AP_CTRL, 1)
    except AssertionError:
        pass
    else:
        raise AssertionError("a non-zero pointer register was accepted")
    print("fake IP: END / YIELD / STEP / NO_LEGACY, data equal to the contract quantizer")


class _PerCallMmio:
    """The shipped per-call float_top: M = 0xA5... is out of its range, ap_return 1, memory untouched."""

    def __init__(self):
        self.regs, self.done = {}, False

    def read(self, off):
        if off == C.REG_AP_CTRL:
            v, self.done = 0x4 | (0x2 if self.done else 0), False
            return v
        return self.regs.get(off, 0)

    def write(self, off, v):
        self.regs[off] = v
        if off == C.REG_AP_CTRL and v & 1:
            self.regs[C.REG_AP_RETURN] = 1 if self.regs.get(C.REG_M, 0) >> 31 else 0
            self.done = True


def test_probe():
    mem, x, cmds, lst, status, a = _mini()
    before = mem.read(lst, len(cmds) * C.REC_BYTES)
    st = CL.probe_list_ip(CL.ListIp(CL.FakeListMmio(CL.Executor(mem)), poll_sleep=0), mem, lst, status)
    assert st["tag"] == 0xE0D and st["code"] == "END"
    assert mem.read(lst, len(cmds) * C.REC_BYTES) == before  # the list buffer is restored
    try:
        CL.probe_list_ip(CL.ListIp(_PerCallMmio(), poll_sleep=0), mem, lst, status)
    except RuntimeError as e:
        assert "per-call" in str(e)
    else:
        raise AssertionError("the per-call bitstream was not refused")
    from fpga.board.check_engine import list_probe  # the board-side probe (numpy only, PYNQ's Python)

    buf = CL.FakeCma().allocate(8192)
    nop = lambda off, n: None  # noqa: E731
    r = list_probe(_PerCallMmio(), buf.array, buf.paddr, nop, nop)
    assert not r["ok"] and "per-call" in r["why"], r
    mem2 = CL.PhysMemory()
    mem2.add_buffer(buf)
    r = list_probe(CL.FakeListMmio(CL.Executor(mem2)), buf.array, buf.paddr, nop, nop)
    assert r["ok"], r
    print("probe: list-mode accepted, per-call refused (cmdlist and check_engine --list-probe)")


class _VariantMmio(CL.FakeListMmio):
    """The fake IP walking the list as the given contract variant (the executor follows contract.C)."""

    def __init__(self, ex, fuse: bool):
        super().__init__(ex)
        self.fuse = fuse

    def write(self, off, value):
        if off == C.REG_AP_CTRL and value & 1:
            keep = C.FUSE
            K.set_variant(self.fuse)
            try:
                return super().write(off, value)
            finally:
                K.set_variant(keep)
        return super().write(off, value)


def test_variant_probe():
    """LEAN / FUSED bitstreams told apart by the variant probe (no register-map change), nothing touched; the
    runtime refuses the other variant; the FUSED plan is valid and keeps FLD_HPR through the relocation."""
    try:
        for fuse, want in ((False, "lean"), (True, "fused")):
            mem, x, cmds, lst, status, a = _mini()
            before = mem.read(a, 1 << 16)
            ip = CL.ListIp(_VariantMmio(CL.Executor(mem), fuse), poll_sleep=0)
            got = CL.probe_variant(ip, mem, lst, status)
            assert got == want, (got, want)
            after = bytearray(mem.read(a, 1 << 16))
            after[status - a : status - a + C.STATUS_BYTES] = before[status - a : status - a + C.STATUS_BYTES]
            assert bytes(after) == before  # only the status block changed (the list record is restored)
            from fpga.board.check_engine import list_probe

            buf = CL.FakeCma().allocate(8192)
            m2 = CL.PhysMemory()
            m2.add_buffer(buf)
            nop = lambda off, n: None  # noqa: E731
            r = list_probe(_VariantMmio(CL.Executor(m2), fuse), buf.array, buf.paddr, nop, nop)
            assert r["ok"] and r["variant"] == want, r
            # a runtime that built the other variant's list refuses this bitstream at its probe
            for built in ("lean", "fused"):
                rt = CL.ListRuntime.__new__(CL.ListRuntime)
                rt.variant, rt.ip, rt.mem = built, ip, mem
                rt.arenas = [types.SimpleNamespace(list_addr=lst, status=status)]
                try:
                    rt.probe()
                except RuntimeError as e:
                    assert built != want and want.upper() in str(e), (built, want, e)
                else:
                    assert built == want, (built, want)
        CL.select_variant("fused")
        plan, allocs = CL.build_plan()
        assert len(plan.cmds) == 2514 and not K.validate_list(plan.cmds)
        ops = {C.opnames[c.op] for c in plan.cmds}
        assert "QK_SOFTMAX" in ops and "SOFTMAX" not in ops, ops
        nh = sum(1 for c in plan.cmds if c.hpr)
        rel = CL.relocate(plan.cmds, lambda v: v)
        assert nh > 0 and sum(1 for c in rel if c.hpr == C.HPR_A_HP1) == nh
        assert K.encode_list(rel) == K.encode_list(plan.cmds)
    finally:
        CL.select_variant("lean")
    plan, _ = CL.build_plan()
    assert len(plan.cmds) == 2701 and not any(c.hpr for c in plan.cmds)
    print(f"variant probe: LEAN / FUSED told apart, nothing touched, the other variant refused; FUSED plan "
          f"2514 records, {nh} with FLD_HPR")


def test_arm_gemm():
    mem = CL.PhysMemory()
    buf = CL.FakeCma().allocate(1 << 16)
    mem.add_buffer(buf)
    a = buf.paddr
    ex = CL.Executor(mem)
    rng = np.random.default_rng(1)
    N, Kc, M, rows = 5, 16, 64, 40  # 40 real output rows padded to 64
    xq = rng.integers(-32767, 32768, (N, Kc)).astype(np.int16)
    s = rng.uniform(1e-4, 1e-3, N).astype(np.float32)
    W = torch.from_numpy(rng.standard_normal((rows, Kc)).astype(np.float32))
    b = torch.from_numpy(rng.standard_normal(rows).astype(np.float32))
    D = rng.standard_normal((1, M)).astype(np.float32)  # pitch 0: one broadcast row (the time MLP)
    C0 = rng.standard_normal((N, M)).astype(np.float32)
    X, F, Y, Dd = a, a + 4096, a + 8192, a + 16384
    mem.write(X, xq.tobytes())
    mem.write(F, np.append(s, np.ones(3, np.float32)).tobytes())
    mem.write(Dd, D.tobytes())
    x = torch.from_numpy(xq).float() * torch.from_numpy(s)[:, None]
    Wp, bp = torch.zeros(M, Kc), torch.zeros(M)
    Wp[:rows], bp[:rows] = W, b
    base = torch.nn.functional.linear(x, Wp, bp)
    sl = {
        "A": K.Slot(X, 2 * Kc),
        "B": K.Slot(a + 32768, 4096),
        "C": K.Slot(Y, 4 * M),
        "E": K.Slot(a),
        "F": K.Slot(F),
    }
    cases = [
        ("plain", 0, None, base),
        ("add_d", C.F_ADD_D, None, base + torch.from_numpy(D)),
        ("acc", C.F_ACC, C0, torch.from_numpy(C0) + base),
        ("a_out+euler", C.F_ACC, C0, torch.from_numpy(C0) + CL.DT * base),
        # action_time_mlp_in fused with its SiLU (emit_act, p6 = EPI_SILU): the engine's front end on y + D
        ("t_in+silu", C.F_ADD_D, None, CL.act_hw(ex.nsb)(base + torch.from_numpy(D), None, 2)),
    ]
    for name, fl, c0, want in cases:
        s2 = dict(sl) | ({"D": K.Slot(Dd, 0)} if fl & C.F_ADD_D else {})
        par = {C.P_ACT: C.EPI_SILU} if name.endswith("+silu") else {}
        c = K.Cmd(C.OP_GEMM, fl, 0, M, Kc, N, 1, s2, par)
        mem.write(Y, (c0 if c0 is not None else np.zeros((N, M), np.float32)).tobytes())
        CL.arm_gemm(mem, ex, c, W, b, name)
        got = mem.view(Y, (N, M), (4 * M, 4)).clone()
        assert torch.equal(got, want), (name, float((got - want).abs().max()))
        assert torch.equal(got[:, rows:], want[:, rows:])
    print("ARM GEMM: plain / + D broadcast / += C / Euler / + D then SiLU (P_ACT), FP32 bit-equal to torch")


def test_server_patch():
    from queue import Queue

    class PolicyServer:
        def __init__(self, config):
            self.observation_queue = Queue(maxsize=1)
            self._predicted_timesteps_lock = threading.Lock()
            self._predicted_timesteps = {7}
            self.lerobot_features = {"observation.state": {}}

        def _reset_server(self):
            self.observation_queue = Queue(maxsize=1)

        def _obs_sanity_checks(self, obs, previous_obs):
            return False  # stands for "too similar"

    ps = types.SimpleNamespace(PolicyServer=PolicyServer)
    CL.patch_policy_server(ps, 2)
    srv = ps.PolicyServer(None)
    assert srv.observation_queue.maxsize == 2
    srv._reset_server()
    assert srv.observation_queue.maxsize == 2

    class Obs:
        def __init__(self, t):
            self.t = t

        def get_timestep(self):
            return self.t

    assert srv._obs_sanity_checks(Obs(8), Obs(8)) is True  # the similarity filter is off
    assert srv._obs_sanity_checks(Obs(7), Obs(6)) is False  # an already predicted timestep still is dropped
    srv.lerobot_features = None  # LeRobot's "no policy loaded" error stays
    try:
        srv._obs_sanity_checks(Obs(9), Obs(8))
    except RuntimeError as e:
        assert "No policy loaded" in str(e), e
    else:
        raise AssertionError("lerobot_features None was accepted")
    assert srv._obs_sanity_checks(Obs(7), Obs(6)) is False  # LeRobot's order: the timestep check first
    print("server patch: queue 2, similarity filter off, predicted-timestep and policy-loaded checks kept")


def test_trim_tokens_and_dead_q_fusion():
    tok = torch.tensor([[5, 6, 7, 0, 0], [5, 6, 0, 0, 0]])
    msk = torch.tensor([[1, 1, 1, 0, 0], [1, 1, 0, 0, 0]], dtype=torch.bool)
    t2, m2 = trim_tokens(tok, msk)
    assert t2.tolist() == [[5, 6, 7], [5, 6, 0]] and m2.tolist() == [[True, True, True], [True, True, False]]
    t3, m3 = trim_tokens(t2[:1], m2[:1])
    assert t3 is t2[:1] or t3.tolist() == [[5, 6, 7]]
    from torch import nn

    from fpga.board.runtime import _ZerosModule

    attn = nn.Module()
    attn.q_proj, attn.k_proj, attn.v_proj = _ZerosModule(8, torch.float32), nn.Linear(4, 2), nn.Linear(4, 2)
    root = nn.Module()
    root.self_attn = attn
    assert fusion_groups(root) == [["self_attn.k_proj", "self_attn.v_proj"]]
    assert attn.q_proj(torch.ones(3, 4)).shape == (3, 8)
    print("language trim: pad columns no row uses are dropped; dead q: k/v fused as a pair")


class _FakeClockRegs:
    """The ZynqMP clock registers runtime.set_pl_clock reads and writes (no /dev/mem): IOPLL at 1500 MHz
    (PS_REF 33.3333 x FBDIV 90 / 2), PL0 from it with DIVISOR0 5, DIVISOR1 1: 300 MHz, as the BD builds."""

    def __init__(self, div0: int = 5):
        from fpga.board import runtime as R

        self.R = R
        self.regs = {
            R.PL0_REF_CTRL: (1 << 24) | (1 << 16) | (div0 << 8) | 0,
            R.PLL_CTRL[0]: (1 << 16) | (90 << 8),
        }
        self.writes = []

    def read(self, addr):
        return self.regs[addr]

    def write(self, addr, value):
        self.writes.append((addr, value))
        self.regs[addr] = value

    def close(self):
        pass


def test_pl_clock():
    from fpga.board import runtime as R

    regs = _FakeClockRegs()
    mhz, info = R.pl_clock_from_regs(regs.read)
    assert abs(mhz - 300.0) < 0.01 and info["div0"] == 5 and info["src"] == 0, (mhz, info)
    # the highest divider step not above the request (0.5 % tolerance), DIVISOR1 kept
    for ask, div0 in ((300, 5), (250, 6), (240, 7), (214, 7), (214.29, 7), (200, 8), (187.5, 8), (150, 10)):
        assert R.pl_divisor0(info, ask) == div0, (ask, R.pl_divisor0(info, ask))
    saved = R._DevMem
    R._DevMem = lambda: regs
    import builtins

    real_import = builtins.__import__

    def no_pynq(name, *a, **k):  # the LeRobot venv: no PYNQ, the register path
        if name.startswith("pynq"):
            raise ImportError(name)
        return real_import(name, *a, **k)

    builtins.__import__ = no_pynq
    try:
        got = R.set_pl_clock(250)
        assert abs(got - 250.0) < 0.01 and (regs.regs[R.PL0_REF_CTRL] >> 8) & 0x3F == 6, got
        assert regs.regs[R.PL0_REF_CTRL] >> 16 & 0x3F == 1 and regs.regs[R.PL0_REF_CTRL] >> 24 & 1
        n = len(regs.writes)
        assert abs(R.set_pl_clock(250) - 250.0) < 0.01 and len(regs.writes) == n  # idempotent: no write
        assert abs(R.read_pl_clock() - 250.0) < 0.01
        assert abs(R.set_pl_clock(214.2857) - 1500 / 7) < 0.01
        assert abs(R.set_pl_clock(250) - 250.0) < 0.01  # back up from another step: absolute, not relative
        regs.regs[R.PL0_REF_CTRL] = (regs.regs[R.PL0_REF_CTRL] & ~7) | 1  # an unknown source: refused
        try:
            R.set_pl_clock(250)
        except RuntimeError as e:
            assert "SRCSEL" in str(e)
        else:
            raise AssertionError("an unknown clock source was accepted")
    finally:
        builtins.__import__ = real_import
        R._DevMem = saved
    print("PL clock: 300 MHz decoded; 250 / 214.29 set from the PLL, idempotent, read back")


class _CorruptMmio(CL.FakeListMmio):
    """A list-mode IP whose GEMM output is off by one ulp in one value."""

    def __init__(self, ex, y_addr):
        super().__init__(ex)
        self.y_addr = y_addr

    def write(self, off, value):
        super().write(off, value)
        if off == C.REG_AP_CTRL and value & 1 and self.regs.get(C.REG_AP_RETURN) == (3 << 8) | C.ST_END:
            v = self.ex.mem.view(self.y_addr + 4 * 7, (1,), (4,), torch.int32)
            v += 1


def test_list_engine_check():
    r = CL.list_engine_check("mock", verbose=False)
    assert r["ok"] and r["status"]["done"] == 3 and r["ap_return"] == hex((3 << 8) | C.ST_END), r
    assert all(v["bit_equal"] for v in r["outputs"].values())
    # the GEMM output is the contract's arithmetic on the known operands (not a trivially equal blank)
    x = np.frombuffer(CL.check_inputs()["x"], np.float32).reshape(5, 64)
    q, s = K.quant_rows(x)
    rng = np.random.default_rng(0)
    rng.standard_normal((5, 64))  # check_inputs draws x first
    wq = rng.integers(-32767, 32768, (64, 64)).astype(np.int16)
    srow = np.frombuffer(CL.check_inputs()["srow"], np.float32)
    bias = np.frombuffer(CL.check_inputs()["bias"], np.float32)
    y = K.gemm_out(q.astype(np.int64) @ wq.astype(np.int64).T, srow, s, bias)
    assert np.abs(y).max() > 1 and np.allclose(y, x @ (wq * srow[:, None]).T + bias, rtol=1e-3, atol=1e-2)
    # a per-call bitstream: refused by the probe; one wrong bit in the GEMM output: refused
    r = CL.list_engine_check("mock", mmio=_PerCallMmio(), verbose=False)
    assert not r["ok"] and "per-call" in r["why"], r
    base = CL.MOCK_BASE
    mem = CL.PhysMemory()
    buf = CL.FakeCma().allocate(CL.CHECK_BYTES)
    mem.add_buffer(buf)
    bad = _CorruptMmio(CL.Executor(mem, fe="kernels"), base + CL._CK["y"])
    saved = CL.FakeCma.allocate
    CL.FakeCma.allocate = lambda self, n: buf  # the check runs in the corrupt IP's memory
    try:
        r = CL.list_engine_check("mock", mmio=bad, verbose=False)
    finally:
        CL.FakeCma.allocate = saved
    assert not r["ok"] and not r["outputs"]["y"]["bit_equal"] and r["outputs"]["xq"]["bit_equal"], r
    print("list engine check: probe + QUANT_X / GEMM / LayerNorm bit-equal; per-call and 1-ulp error refused")


class _SyncCount:
    """Stands for an XRT buffer: counts frees."""

    def __init__(self):
        self.freed = 0

    def flush(self, off, n):
        pass

    def invalidate(self, off, n):
        pass

    def free(self):
        self.freed += 1


class _IdleMmio:
    def __init__(self):
        self.idle = True

    def read(self, off):
        return 0x4 if self.idle else 0


def _bare_runtime(run, close_timeout=5.0):
    """A ListRuntime without a policy: two arenas, two buffers, the engine thread running `run(job)`."""
    import queue

    rt = CL.ListRuntime.__new__(CL.ListRuntime)
    rt._lock, rt._closed, rt._freed = threading.Lock(), False, False
    rt.free, rt.jobs = queue.Queue(), queue.Queue()
    rt.mem = CL.PhysMemory()
    rt.place = types.SimpleNamespace(buffers=[])
    cma = CL.FakeCma()
    for _ in range(2):
        b = cma.allocate(4096)
        b.sync = _SyncCount()
        rt.mem.add_buffer(b)
        rt.place.buffers.append(b)
    rt.syncs = [b.sync for b in rt.place.buffers]
    rt.arenas = [types.SimpleNamespace(k=0), types.SimpleNamespace(k=1)]
    for a in rt.arenas:
        rt.free.put(a)
    rt.ip = CL.ListIp(_IdleMmio(), poll_sleep=0)
    rt.close_timeout = close_timeout
    rt._run = run
    rt.thread = threading.Thread(target=rt._engine, daemon=True)
    rt.thread.start()
    return rt


def _submit(rt, results, i):
    """sample_actions' arena / submit / wait / give back, without the policy."""
    try:
        a = rt._take_arena()
    except RuntimeError as e:
        results[i] = ("no arena", str(e))
        return
    try:
        job = CL.Job(a)
        with rt._lock:
            if rt._closed:
                raise RuntimeError("the list runtime is closed")
            job.t["submit"] = 0.0
            rt.jobs.put(job)
        job.done.wait()
        results[i] = ("error", str(job.error)) if job.error else ("ok", a.k)
    except RuntimeError as e:
        results[i] = ("refused", str(e))
    finally:
        rt.free.put(a)


def test_close_with_work_in_flight():
    import time

    go, started = threading.Event(), threading.Event()

    def run(job):
        started.set()
        assert go.wait(10)

    rt = _bare_runtime(run)
    res = [None] * 4
    th = [threading.Thread(target=_submit, args=(rt, res, i)) for i in range(4)]
    th[0].start()
    assert started.wait(5)  # chunk 0 is on the engine
    th[1].start()  # chunk 1 queued behind it (the second arena)
    while rt.jobs.qsize() < 1:
        time.sleep(0.001)
    th[2].start()  # caller 2 waits for an arena
    time.sleep(0.1)
    closer = threading.Thread(target=lambda: res.__setitem__(3, ("close", rt.close())))
    closer.start()
    time.sleep(0.2)
    assert all(s.freed == 0 for s in rt.syncs)  # nothing freed while chunk 0 runs
    go.set()
    closer.join(10)
    for t in th[:3]:
        t.join(10)
    assert res[0] == ("ok", 0), res  # the running chunk finished
    assert res[1][0] == "error" and "closed before this chunk started" in res[1][1], res
    assert res[2][0] in ("no arena", "refused"), res  # no new chunk after close
    assert res[3] == ("close", True) and all(s.freed == 1 for s in rt.syncs), res
    assert not rt.place.buffers and not rt.mem.bufs and not rt.thread.is_alive()
    assert rt.close() is True and all(s.freed == 1 for s in rt.syncs)  # idempotent
    try:
        rt._take_arena()
    except RuntimeError:
        pass
    else:
        raise AssertionError("an arena was handed out after close")
    # a chunk that does not stop in time: close gives up at its deadline and keeps the buffers
    stuck = threading.Event()
    rt = _bare_runtime(lambda job: stuck.wait(10), close_timeout=0.3)
    res = [None]
    t = threading.Thread(target=_submit, args=(rt, res, 0))
    t.start()
    time.sleep(0.1)
    t0 = time.perf_counter()
    assert rt.close() is False and time.perf_counter() - t0 < 2
    assert all(s.freed == 0 for s in rt.syncs) and len(rt.place.buffers) == 2
    stuck.set()
    t.join(5)
    assert rt.close() is True and all(s.freed == 1 for s in rt.syncs)  # retried once it stopped
    # the IP not idle after the thread stopped: kept as well
    rt = _bare_runtime(lambda job: None, close_timeout=0.3)
    rt.ip.mmio.idle = False
    assert rt.close() is False and all(s.freed == 0 for s in rt.syncs)
    rt.ip.mmio.idle = True
    assert rt.close() is True
    print("close: running chunk drained, queued chunk failed, new chunks refused, never past the deadline")


def test_install_kwargs_and_release():
    from torch import nn

    class Pol(nn.Module):
        def __init__(self):
            super().__init__()
            self.emb, self.lin = nn.Embedding(4, 2), nn.Linear(2, 2)
            emb = self.emb
            text = types.SimpleNamespace(get_input_embeddings=lambda: emb)
            self.model = types.SimpleNamespace(
                vlm_with_expert=types.SimpleNamespace(
                    get_vlm_model=lambda: types.SimpleNamespace(text_model=text)
                )
            )

        def select_action(self, batch):
            return "torch"

    p = Pol()
    CL.install(p, rt=None)
    for kw in ({"inference_delay": 3}, {"prev_chunk_left_over": torch.zeros(1)}):
        try:
            p.predict_action_chunk({}, **kw)
        except TypeError as e:
            assert "real-time chunking" in str(e) and list(kw)[0] in str(e), e
        else:
            raise AssertionError(f"{kw} was accepted")
    assert p.select_action({}) == "torch"
    n = CL.release_policy_weights(p)
    assert n == 6 and p.lin.weight.numel() == 0 and p.emb.weight.numel() == 8  # the embedding stays
    try:
        p.select_action({})
    except RuntimeError as e:
        assert "predict_action_chunk" in str(e) and "released" in str(e)
    else:
        raise AssertionError("select_action ran after the weights were released")
    print("install: RTC kwargs refused; select_action after release: a clear error")


def test_policy_init_failure_frees():
    """A failed start-up (here the probe refusing a per-call bitstream) frees every CMA buffer placed so far
    and leaves the policy's weights and select_action alone (FPGA_CKPT only)."""
    ck = os.environ.get("FPGA_CKPT")
    if not ck:
        print("SKIP test_policy_init_failure_frees (FPGA_CKPT not set)")
        return
    from lerobot.policies.smolvla.modeling_smolvla import SmolVLAPolicy

    p = SmolVLAPolicy.from_pretrained(ck).to("cpu").eval()
    n0 = sum(q.numel() for q in p.parameters())
    syncs = []
    alloc = CL.FakeCma.allocate

    def counted(self, n):
        b = alloc(self, n)
        b.sync = _SyncCount()
        syncs.append(b.sync)
        return b

    CL.FakeCma.allocate = counted
    try:
        CL.ListRuntime(p, backend="mock", fe="torch", mmio=_PerCallMmio(), verbose=False)
    except RuntimeError as e:
        assert "per-call" in str(e), e
    else:
        raise AssertionError("a per-call bitstream passed the start-up probe")
    finally:
        CL.FakeCma.allocate = alloc
    assert len(syncs) > 100 and all(s.freed == 1 for s in syncs), (len(syncs), sum(s.freed for s in syncs))
    assert sum(q.numel() for q in p.parameters()) == n0 and "select_action" not in p.__dict__
    print(f"init failure: {len(syncs)} CMA buffers freed, {n0:,} policy weights kept")


def test_policy_end_to_end():
    ck, bd = os.environ.get("FPGA_CKPT"), os.environ.get("FPGA_BATCHES")
    if not ck or not bd:
        print("SKIP test_policy_end_to_end (FPGA_CKPT / FPGA_BATCHES not set)")
        return
    from lerobot.policies.smolvla.modeling_smolvla import SmolVLAPolicy

    d = torch.load(sorted(Path(bd).glob("frame_*.pt"))[0], weights_only=False)
    for arm in (False, True):
        p = SmolVLAPolicy.from_pretrained(ck).to("cpu").eval()
        rt = CL.ListRuntime(p, backend="mock", exact=True, fe="torch", arm_fp32=arm, verbose=False)
        CL.install(p, rt)
        rows = CL.replay(p, [d, d], verbose=False)
        e = rows[0]["max_abs_diff_normalized"]
        assert e <= 2e-5, e  # wiring check (exact mode); -12392 frame 0: 1.56e-5 engine, 1.65e-5 ARM
        assert torch.equal(rows[0]["_chunk"], rows[1]["_chunk"])  # arena 0 and arena 1 give the same bits
        assert rows[0]["list_starts"] == (58 if arm else 1)
        inf = CL.check_inflight(p, [d, d], [rows[0]["_chunk"]] * 2, 2)
        assert inf["ok"] and sorted(inf["arenas"]) == [0, 1], inf
        rt.close()
        print(
            f"policy frame 0 exact, 21 layers on the {'ARM' if arm else 'engine'}: {e:.3e};"
            " 2 in flight bit-equal"
        )


if __name__ == "__main__":
    for name, fn in list(globals().items()):
        if name.startswith("test_"):
            fn()
            print(f"PASS {name}", flush=True)
    print("ALL PASS")
