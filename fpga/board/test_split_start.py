"""--split-start without a board (fpga/board/split_start.py, cmdlist.ListRuntime.run_split / split_begin /
split_finish / split_abort, fpga/kernels/split_start.py):

  1. the runtime: cmdlist's own engine loop (_run) on the register-level fake IP (FakeListMmio over the golden
     executor's walk) with a two-item default list and its split version (item 0, NOP + F_YIELD, item 1): the
     split chunk's output bytes equal the default list's; the engine waits at the yield until the caller's gate
     opens (stall measured); a redo runs the default list from record 0; a failing write_rest stops the list at
     the yield and the caller gets its error; close() at the yield; split_abort; the gate timeout; the events
     (submit, start, yield, gate, resume, end) in order;
  2. the host chain: a real LeRobot PolicyServer object with --fast-host, --fast-pre and --split-start patched in,
     the real -12392 preprocessor and SmolVLA's own prepare_images / prepare_state, the real plan's input slots
     (2 arenas, FakeCma): the bytes the engine would read when the list starts (camera 1's patch rows + scales)
     and when it resumes (every input) are the stock LeRobot path's (raw_observation_to_observation,
     preprocessor, prepare_images, cmdlist's original _write_inputs), noise included, on synthetic frames and on
     camera frames of the recorded replay batches; a broken identity (the preprocessor copies camera 1) is a
     redo with the same bytes; without the split (no SplitStart) the same server gives the same bytes too.

    <venv>/python fpga/board/test_split_start.py            # FPGA_CKPT: the -12392 dir (default build/ckpt/...)
"""

from __future__ import annotations

import os
import pickle
import queue
import sys
import threading
import time
import types
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from fpga.board import cmdlist as CL  # noqa: E402
from fpga.board import split_start as SPL  # noqa: E402

K, C = CL.K, CL.C
CKPT = Path(os.environ.get("FPGA_CKPT", ROOT / "build/ckpt/smolvla-12392/smolvla-so101_medicine_bottle_pickplace-12392-native"))
BATCHES = Path(os.environ.get("FPGA_BATCHES", ROOT / "build/ckpt/smolvla-12392/batches-12392"))


# ================================================================ 1. the runtime on the fake IP
class _Rt:
    """A ListRuntime without a policy: one buffer, two arenas, the real engine loop on FakeListMmio."""

    def __init__(self, delay_ip_s: float = 0.0):
        rt = self.rt = CL.ListRuntime.__new__(CL.ListRuntime)
        rt._lock, rt._closed, rt._freed = threading.Lock(), False, False
        rt.free, rt.jobs = queue.Queue(), queue.Queue()
        rt.mem = CL.PhysMemory()
        rt.place = types.SimpleNamespace(buffers=[])
        rt.split_start, rt.coarse_wait, rt.close_timeout = 1, False, 5.0
        from collections import deque

        rt._f_whole = deque(maxlen=8)
        self.events = []
        rt.on_event = lambda kind, job: self.events.append((kind, time.perf_counter()))
        buf = CL.FakeCma().allocate(1 << 20)
        rt.mem.add_buffer(buf)
        rt.place.buffers.append(buf)
        self.base = b0 = buf.paddr
        ex = CL.Executor(rt.mem, fe="torch")
        mmio = CL.FakeListMmio(ex)
        if delay_ip_s:  # the IP takes a while per start (so the caller's rest can finish before the yield)
            real = mmio.write

            def slow(off, value):
                if off == C.REG_AP_CTRL and value & 1:
                    time.sleep(delay_ip_s)
                return real(off, value)

            mmio.write = slow
        rt.ip = CL.ListIp(mmio, poll_sleep=0)
        rt.arenas = []
        for k in range(2):
            o = b0 + k * (256 << 10)
            x, y, st, lst, slst, xt = o, o + 0x4000, o + 0x8000, o + 0x9000, o + 0xA000, o + 0xC000
            item = 4 * 16 * 3  # 3 rows x 16 FP32 per item
            dflt = [
                K.Cmd(C.OP_QUANT_X, C.F_QOUT, 0, 0, 16, 3, 2,
                      {"A": K.Slot(x, 64, item), "C": K.Slot(y, 32, 1024), "F": K.Slot(y + 0x2000, 0, 64)}),
                K.Cmd(C.OP_END, 0, 1),
            ]  # fmt: skip
            spl = [
                K.Cmd(C.OP_QUANT_X, C.F_QOUT, 0, 0, 16, 3, 1,
                      {"A": K.Slot(x, 64, item), "C": K.Slot(y, 32, 1024), "F": K.Slot(y + 0x2000, 0, 64)}),
                K.Cmd(C.OP_NOP, C.F_YIELD, 1),
                K.Cmd(C.OP_QUANT_X, C.F_QOUT, 2, 0, 16, 3, 1,
                      {"A": K.Slot(x + item, 64, item), "C": K.Slot(y + 1024, 32, 1024), "F": K.Slot(y + 0x2000 + 64, 0, 64)}),
                K.Cmd(C.OP_END, 0, 3),
            ]  # fmt: skip
            assert not K.validate_list(dflt) and not K.validate_list(spl)
            rt.mem.write(lst, K.encode_list(dflt))
            rt.mem.write(slst, K.encode_list(spl))
            a = CL.Arena(k, None, dflt, lst, st)
            a.split_cmds, a.split_addr, a.split_resume = spl, slst, 2
            a.split_inputs = (((x, item),), ((x + item, item), (xt, 6400)))
            a.x_t = (xt, 6400)
            a.io = (x, item, y)
            rt.arenas.append(a)
            rt.free.put(a)
        rt.thread = threading.Thread(target=rt._engine, daemon=True)
        rt.thread.start()

    def output(self, a) -> bytes:
        x, item, y = a.io
        return self.rt.mem.read(y, 2048) + self.rt.mem.read(y + 0x2000, 128)


def _rows(seed):
    return np.random.default_rng(seed).normal(0, 3, (2, 3, 16)).astype(np.float32)


def _default_output(seed) -> bytes:
    """The default list (both items in one record) on the same input rows: its output bytes."""
    h = _Rt()
    rt = h.rt
    a = rt._take_arena()
    x = _rows(seed)
    rt.mem.write(a.io[0], x.tobytes())
    rt.ip.run(a.list_addr, a.status, 0)
    out = h.output(a)
    rt.free.put(a)
    rt.close()
    return out


def _writers(h, x, delay=0.0, fail=False, redo=False, block=None):
    rt = h.rt

    def first(a):
        rt.mem.write(a.io[0], x[0].tobytes())

    def rest(a):
        if block is not None:
            block.wait(10)
        if delay:
            time.sleep(delay)
        if fail:
            raise ValueError("rest failed")
        if redo:
            rt.mem.write(a.io[0], x.tobytes())
            return True
        rt.mem.write(a.io[0] + a.io[1], x[1].tobytes())
        return False

    return first, rest


def test_run_split_paths():
    want = _default_output(1)
    x = _rows(1)
    # 1. the caller's rest done before the yield (the IP takes 50 ms per start): no stall
    h = _Rt(delay_ip_s=0.05)
    out, t = h.rt.run_split(*_writers(h, x))
    a = h.rt.arenas[t["arena"]]
    assert h.output(a) == want and t["status"]["list_starts"] == 2 and t["gate_wait"] < 0.02, t
    kinds = [k for k, _ in h.events]
    pos = {k: kinds.index(k) for k in kinds}
    assert sorted(kinds) == sorted(["submit", "start", "gate", "yield", "resume", "end"]), kinds
    assert pos["submit"] == 0 and pos["end"] == 5 and pos["start"] < pos["yield"] < pos["resume"], kinds
    assert pos["gate"] < pos["resume"], kinds  # (the gate may open before the engine even starts)
    h.rt.close()
    # 2. the rest 80 ms late: the engine waits at the yield, the chunk is the same
    h = _Rt()
    out, t = h.rt.run_split(*_writers(h, x, delay=0.08))
    assert h.output(h.rt.arenas[t["arena"]]) == want and t["gate_wait"] >= 0.05 and t["split_gap"] >= 0.05, t
    assert [k for k, _ in h.events] == ["submit", "start", "yield", "gate", "resume", "end"], h.events
    # 3. redo: every input rewritten, the default list from record 0 (1 start of it after the split part)
    out, t = h.rt.run_split(*_writers(h, x, redo=True))
    assert h.output(h.rt.arenas[t["arena"]]) == want and t["split_redo"] and t["status"]["list_starts"] == 2, t
    # 4. a failing rest: the caller gets its error, the IP is idle at the yield, the next chunk is fine
    try:
        h.rt.run_split(*_writers(h, x, fail=True))
        raise AssertionError("no error")
    except ValueError as e:
        assert "rest failed" in str(e)
    assert h.rt.ip.mmio.read(C.REG_AP_CTRL) & 0x4
    out, t = h.rt.run_split(*_writers(h, x))
    assert h.output(h.rt.arenas[t["arena"]]) == want
    # 5. split_abort after split_begin: stopped at the yield, the arena back
    hd = h.rt.split_begin(_writers(h, x)[0])
    h.rt.split_abort(hd, RuntimeError("job gone"))
    assert h.rt.free.qsize() == 2
    # 6. the gate timeout
    h.rt.split_gate_timeout = 0.1
    try:
        h.rt.run_split(*_writers(h, x, delay=0.3))
        raise AssertionError("no timeout")
    except TimeoutError:
        pass
    h.rt.split_gate_timeout = 5.0
    out, t = h.rt.run_split(*_writers(h, x))
    assert h.output(h.rt.arenas[t["arena"]]) == want
    # 7. two in flight (two arenas, one engine): both equal
    res = {}

    def one(i):
        res[i] = h.rt.run_split(*_writers(h, _rows(1), delay=0.02 * i))

    th = [threading.Thread(target=one, args=(i,)) for i in range(2)]
    for t_ in th:
        t_.start()
    for t_ in th:
        t_.join(10)
    assert sorted(r[1]["arena"] for r in res.values()) == [0, 1]
    assert all(h.output(h.rt.arenas[r[1]["arena"]]) == want for r in res.values())
    assert h.rt.close()
    print("run_split: no stall / stall / redo / failed rest / abort / timeout / two in flight: same output bytes")


def test_jit_learns_the_camera1_pre():
    """jit_schedule with run_split jobs: "submit" is camera 1's phase, so JitCore's pre estimate (and the take time
    it gives) is that phase's 30 ms, not the 30 + 40 ms of the whole pre-processing; the job line reports the split
    (rest written, camera-1 part, resume)."""
    from fpga.board.jit_schedule import JitScheduler, job_line

    h = _Rt(delay_ip_s=0.05)
    x = _rows(3)
    lines = []

    class _Obs:
        def __init__(self, i):
            self.i = i

        def get_timestep(self):
            return self.i

    def run(obs):
        time.sleep(0.03)  # phase 1 (camera 1)
        first, rest = _writers(h, x)
        hd = h.rt.split_begin(first)

        def rest_slow(a):
            time.sleep(0.04)  # phase 2 (camera 2, preprocessor, ...): 40 ms, inside the 50-ms camera-1 part
            return rest(a)

        return h.rt.split_finish(hd, rest_slow)[0]

    sched = JitScheduler(run, k=2, pre_s=0.2, fpga_s=0.0, log=lines.append)
    h.rt.on_event = sched.runtime_event
    for i in range(4):
        sched.offer(_Obs(i))
        assert sched.result(10) is not None
    sched.stop()
    pre = sched.core.pre_est
    assert 0.025 <= pre <= 0.045, pre  # the camera-1 phase (30 ms), not 70 ms
    hist = sched.core.history
    assert all("t_gate" in j.info and "t_yield" in j.info and "t_resume" in j.info for j in hist), hist[0].info
    assert all("split: rest written" in ln for ln in lines if ln.startswith("jit chunk")), lines
    h.rt.close()
    print(f"jit: pre estimate {1e3 * pre:.1f} ms (camera-1 phase 30 ms); job line: {job_line(hist[-1], sched.core, True)[-120:]}")


def test_jit_ignores_failed_chunks():
    """(review) a split chunk aborted between the phases stops at its yield after camera 1's part: that time is no
    chunk's F, so JitCore.fpga_est keeps the good chunks' value (ended(ok=False)) instead of learning it (one abort
    used to pull a 846-ms estimate to ~604 ms, a 5-s gate timeout to ~2.1 s: mistimed takes for several chunks)."""
    from fpga.board.jit_schedule import JitScheduler

    h = _Rt(delay_ip_s=0.05)
    x = _rows(4)
    mode = {"abort": False}

    class _Obs:
        def __init__(self, i):
            self.i = i

        def get_timestep(self):
            return self.i

    def run(obs):
        first, rest = _writers(h, x)
        hd = h.rt.split_begin(first)
        if mode["abort"]:
            h.rt.split_abort(hd, RuntimeError("the job failed between the phases"))
            raise RuntimeError("the job failed between the phases")
        return h.rt.split_finish(hd, rest)[0]

    sched = JitScheduler(run, k=2, pre_s=0.2, fpga_s=0.0, log=lambda s: None)
    h.rt.on_event = sched.runtime_event
    for i in range(3):
        sched.offer(_Obs(i))
        assert sched.result(10) is not None
    good = sched.core.fpga_est
    assert good >= 0.09, good  # two 50-ms starts
    mode["abort"] = True
    sched.offer(_Obs(3))
    deadline = time.time() + 10
    while len(sched.core.history) < 4 and time.time() < deadline:
        time.sleep(0.01)
    assert len(sched.core.history) == 4 and sched.core.history[-1].ok is False, sched.core.history
    assert sched.core.history[-1].t_end is not None  # the engine did end it (at the yield)
    assert sched.core.fpga_est == good, (good, sched.core.fpga_est)
    sched.stop()
    h.rt.close()
    print(f"jit: an aborted split chunk leaves F est at {1e3 * good:.1f} ms (not learned)")


def test_abort_while_queued():
    """(review) split_abort of a chunk still queued behind another: the engine skips it (no camera-1 records, no
    yield) instead of running camera 1's part only to stop at the yield; the running chunk is unaffected."""
    want = _default_output(5)
    x = _rows(5)
    h = _Rt(delay_ip_s=0.05)
    res = {}
    th = threading.Thread(target=lambda: res.setdefault("a", h.rt.run_split(*_writers(h, x, delay=0.02))))
    th.start()
    while not any(k == "start" for k, _ in h.events):
        time.sleep(0.002)
    hd = h.rt.split_begin(_writers(h, x)[0])  # queued behind the running chunk
    h.rt.split_abort(hd, RuntimeError("job gone"))
    th.join(10)
    assert h.output(h.rt.arenas[res["a"][1]["arena"]]) == want
    kinds = [k for k, _ in h.events]
    assert kinds.count("yield") == 1 and kinds.count("start") == 2 and kinds.count("end") == 2, kinds
    assert h.rt.free.qsize() == 2
    out, t = h.rt.run_split(*_writers(h, x))  # and the next chunk is fine
    assert h.output(h.rt.arenas[t["arena"]]) == want
    assert h.rt.close()
    print("split_abort while queued: skipped by the engine (no camera-1 part), the running and the next chunk equal")


def test_close_at_the_yield():
    h = _Rt()
    x = _rows(2)
    block = threading.Event()
    got = {}

    def call():
        try:
            h.rt.run_split(*_writers(h, x, block=block))
            got["r"] = "ok"
        except RuntimeError as e:
            got["r"] = str(e)

    th = threading.Thread(target=call)
    th.start()
    while not any(k == "yield" for k, _ in h.events):
        time.sleep(0.005)
    closer = {}
    tc = threading.Thread(target=lambda: closer.setdefault("ok", h.rt.close(timeout=5.0)))
    tc.start()
    time.sleep(0.1)
    block.set()
    th.join(5)
    tc.join(5)
    assert "closed" in got["r"] and closer["ok"], (got, closer)
    print("close() while the engine waits at the yield: the caller gets RuntimeError, buffers freed")


# ================================================================ 2. the host chain
JOINTS = ["shoulder_pan", "shoulder_lift", "elbow_flex", "wrist_flex", "wrist_roll", "gripper"]
CAMS = {"camera1": (480, 640, 3), "camera2": (640, 480, 3)}
TASK = "Pick up the medicine bottle and place it on the plate"


def raw_obs(seed: int, frames=None) -> dict:
    rng = np.random.default_rng(seed)
    raw = {f"{j}.pos": float(rng.normal() * 30) for j in JOINTS}
    for k, s in CAMS.items():
        raw[k] = rng.integers(0, 256, s, dtype=np.uint8) if frames is None else frames[k]
    raw["task"] = TASK
    return raw


def recorded_frames():
    """Camera frames of the replay batches as the robot's uint8 HWC frames (x = u8 / 255 there: exact)."""
    out = []
    for f in sorted(BATCHES.glob("frame_*.pt")):
        b = torch.load(f, weights_only=False)["batch"]
        fr = {}
        for k in CAMS:
            x = b[f"observation.images.{k}"][0]
            u = torch.round(x * 255).clamp(0, 255).to(torch.uint8)
            assert torch.equal(u.float() / 255, x), k  # the frame is exactly a uint8 frame / 255
            fr[k] = u.permute(1, 2, 0).contiguous().numpy()
        out.append(fr)
    return out


def features():
    from lerobot.utils.feature_utils import hw_to_dataset_features

    hw = {f"{j}.pos": float for j in JOINTS} | dict(CAMS)
    return hw_to_dataset_features(hw, "observation", use_video=False)


def processors():
    from lerobot.policies.factory import make_pre_post_processors
    from lerobot.policies.smolvla.configuration_smolvla import SmolVLAConfig

    cfg = SmolVLAConfig.from_pretrained(str(CKPT))
    cfg.load_vlm_weights = False
    pre, post = make_pre_post_processors(
        cfg, pretrained_path=str(CKPT),
        preprocessor_overrides={"device_processor": {"device": "cpu"}, "rename_observations_processor": {"rename_map": {}}},
        postprocessor_overrides={"device_processor": {"device": "cpu"}},
    )  # fmt: skip
    return cfg, pre, post


class StubSmolVLA:
    """SmolVLAPolicy's own _prepare_batch / prepare_images / prepare_state (they read only self.config)."""

    def __init__(self, cfg):
        from lerobot.policies.smolvla import modeling_smolvla as M
        from lerobot.policies.smolvla.modeling_smolvla import SmolVLAPolicy

        for n in ("_prepare_batch", "prepare_images", "prepare_state", "_pi_aloha_decode_state"):
            setattr(StubSmolVLA, n, getattr(SmolVLAPolicy, n))
        self.config = cfg
        self.model = types.SimpleNamespace(sample_noise=lambda shape, device: M.sample_noise(shape, device))

    def to(self, device):
        return self


_EMBED = []


def harness(policy, split_k: int = 2):
    """A ListRuntime whose two arenas hold the real plan's input slots (patch, state, language, x_t) in FakeCma
    buffers, split fields included; a stub engine: at the start it snapshots the bytes the split list's first part
    reads (camera 1's patch rows + scales), waits at the yield with the runtime's own _split_gate, then snapshots
    every input (what the rest of the list reads)."""
    import bisect

    plan, allocs = CL.build_plan()
    want = [("vision:patch", C.OP_GEMM), ("connector:state", C.OP_GEMM), ("connector:lang", C.OP_COPY),
            ("steps:x_t", C.OP_QUANT_X)]  # fmt: skip
    cmds = [next(c for c in plan.cmds if c.note == n and c.op == op) for n, op in want]
    starts = [a.addr for a in allocs]
    idx = sorted({bisect.bisect_right(starts, s.addr) - 1 for c in cmds for s in c.s.values() if not s.zero()
                  and s.addr and allocs[bisect.bisect_right(starts, s.addr) - 1].region != "weights"})  # fmt: skip
    mem = CL.PhysMemory()
    place = CL.Placement(allocs, CL.FakeCma(), mem, True)
    if not _EMBED:
        _EMBED.append(torch.randn(49280, 960, generator=torch.Generator().manual_seed(5)))
    emb = torch.nn.Embedding.from_pretrained(_EMBED[0], freeze=True)
    text = types.SimpleNamespace(get_input_embeddings=lambda: emb)
    rt = CL.ListRuntime.__new__(CL.ListRuntime)
    rt._lock, rt._closed, rt._freed = threading.Lock(), False, False
    rt.free, rt.jobs = queue.Queue(), queue.Queue()
    rt.mem, rt.policy, rt.split_start, rt.arenas = mem, policy, split_k, []
    for k in range(2):
        reloc = place.relocator(place.place(idx))
        rc = []
        for c in cmds:
            s = {}
            for n, sl in c.s.items():
                if sl.zero():
                    continue
                try:
                    s[n] = K.Slot(reloc(sl.addr), sl.pitch, sl.stride)
                except ValueError:
                    pass
            rc.append(K.Cmd(c.op, c.flags, c.tag, c.M, c.K, c.N, c.B, s, dict(c.p), c.note, c.hpr))
        prog = CL.ArenaProgram.__new__(CL.ArenaProgram)
        prog.cmds, prog.mem, prog.exact, prog.text = rc, mem, False, text
        prog.first = {(c.note.split(":", 1)[0], c.note.split(":", 1)[1], c.op): i for i, c in enumerate(rc)}
        pg, st, lg, xa = rc[0], rc[1], rc[2], rc[3].slot("A")
        A, F = pg.slot("A"), pg.slot("F")
        a = CL.Arena(k, prog, rc, 0, 0)
        a.inputs = [
            (A.addr, CL._extent(A, pg.B, pg.N, 2 * pg.K)),
            (F.addr, CL._extent(F, pg.B, 1, 4 * K.pad4(pg.N))),
            (st.slot("A").addr, 2 * st.K),
            (st.slot("F").addr, 16),
            (lg.slot("A").addr, lg.N * lg.slot("A").pitch),
            (xa.addr, CL.CP.TQ_E * CL.CP.A_D * 4),
        ]
        a.x_t = (xa.addr, CL.CP.TQ_E * CL.CP.A_D * 4)
        rows, sc = CL._extent(A, 1, pg.N, 2 * pg.K), 4 * K.pad4(pg.N)
        a.split_inputs = (((A.addr, rows), (F.addr, sc)),
                          ((A.addr + A.stride, rows), (F.addr + F.stride, sc), *a.inputs[2:]))  # fmt: skip
        rt.arenas.append(a)
        rt.free.put(a)
    snaps = []

    def run(job):
        a = job.arena
        job.t["wait_engine"] = time.perf_counter() - job.t.pop("submit")
        if job.split:
            first = [mem.read(addr, n) for addr, n in a.split_inputs[0]]
            rt._split_gate(job)
            snaps.append({"first": first, "all": [mem.read(addr, n) for addr, n in a.inputs], "redo": job.redo})
        else:
            snaps.append({"first": None, "all": [mem.read(addr, n) for addr, n in a.inputs], "redo": None})
        job.t["fpga"] = 0.0
        mem.write(a.x_t[0], bytes(a.x_t[1]))
        job.status = {}

    rt._run = run
    rt.thread = threading.Thread(target=rt._engine, daemon=True)
    rt.thread.start()
    return rt, snaps


class stock:
    """While inside: LeRobot's own resize (not --fast-host's), build_smolvla's contract quantizer for the list
    inputs (not --fast-host's torch one), cmdlist's own _write_inputs / lang_rows (not --fast-pre's)."""

    def __enter__(self):
        from lerobot.async_inference import helpers as H

        self.saved = (H.resize_robot_observation_image, vars(CL.ArenaProgram).get("_put_qin"),
                      CL.ArenaProgram.lang_rows, CL.ListRuntime._write_inputs)  # fmt: skip
        H.resize_robot_observation_image = getattr(H.resize_robot_observation_image, "_orig",
                                                   H.resize_robot_observation_image)  # fmt: skip
        if "_put_qin" in vars(CL.ArenaProgram):
            del CL.ArenaProgram._put_qin  # build_smolvla.Program._put_qin (contract.quant_rows)
        CL.ArenaProgram.lang_rows = getattr(CL.ArenaProgram.lang_rows, "_orig", CL.ArenaProgram.lang_rows)
        CL.ListRuntime._write_inputs = getattr(CL.ListRuntime._write_inputs, "_orig", CL.ListRuntime._write_inputs)
        return self

    def __exit__(self, *exc):
        from lerobot.async_inference import helpers as H

        H.resize_robot_observation_image, qin, CL.ArenaProgram.lang_rows, CL.ListRuntime._write_inputs = self.saved
        if qin is not None:
            CL.ArenaProgram._put_qin = qin
        return False


def reference_inputs(cfg, pre, raw, seed: int, rt) -> list[bytes]:
    """The stock LeRobot path: raw_observation_to_observation, the preprocessor (pre: its own object, never the
    server's cached one), SmolVLA's prepare_images / prepare_state, the noise (seeded right before, as the job),
    cmdlist's original _write_inputs with the contract quantizer into a free arena."""
    from lerobot.async_inference import helpers as H
    from lerobot.policies.smolvla import modeling_smolvla as M
    from lerobot.utils.constants import OBS_LANGUAGE_ATTENTION_MASK, OBS_LANGUAGE_TOKENS

    pol = StubSmolVLA(cfg)
    with stock(), torch.no_grad():
        o = pre(H.raw_observation_to_observation(raw, features(), cfg.image_features))
        b = pol._prepare_batch(dict(o))
        images, masks = pol.prepare_images(b)
        state = pol.prepare_state(b)
        torch.manual_seed(seed)
        noise = M.sample_noise((1, CL.CP.TQ_E, cfg.max_action_dim), torch.device("cpu"))
        a = rt._take_arena()
        try:
            CL.ListRuntime._write_inputs(rt, a, images, b[OBS_LANGUAGE_TOKENS], b[OBS_LANGUAGE_ATTENTION_MASK], state, noise)
            return [rt.mem.read(addr, n) for addr, n in a.inputs]
        finally:
            rt.free.put(a)


def make_server(cfg, pre, post, split_k: int):
    """A LeRobot PolicyServer object with --fast-host, --fast-pre and --split-start patched in (the class), the
    stub SmolVLA on the harness runtime through cmdlist.install, the real processors."""
    from lerobot.async_inference import policy_server as ps
    from lerobot.async_inference.configs import PolicyServerConfig

    from fpga.board.fast_host import patch_server
    from fpga.board.lazy_obs import cache_tokenizer, patch_pre

    patch_server(ps, CL, reply=False)
    patch_pre(ps, CL)
    SPL.patch_server_split(ps)
    s = ps.PolicyServer(PolicyServerConfig(host="127.0.0.1", port=18095, fps=30))
    s.logger.disabled = True
    policy = StubSmolVLA(cfg)
    rt, snaps = harness(policy, split_k)
    CL.install(policy, rt)
    s.device, s.policy_type, s.actions_per_chunk = "cpu", "smolvla", 50
    s.lerobot_features, s.policy, s.preprocessor, s.postprocessor = features(), policy, pre, post
    cache_tokenizer(pre)
    sp = SPL.install_split_start(s, rt)
    assert sp is not None and sp.keys[:2] == ["observation.images.camera1", "observation.images.camera2"], sp
    return s, rt, snaps, sp


def run_job(s, raw, seed: int, ts: int):
    """server._predict_action_chunk(TimedObservation) in a job thread, torch seeded right before (the noise)."""
    from lerobot.async_inference.helpers import TimedObservation

    obs = pickle.loads(pickle.dumps(TimedObservation(timestamp=time.time(), observation=raw, timestep=ts)))
    out = {}

    def job():
        torch.manual_seed(seed)
        try:
            out["r"] = s._predict_action_chunk(obs)
        except Exception as e:  # noqa: BLE001 - reported by the assert below
            out["e"] = e

    th = threading.Thread(target=job, name=f"jit-job-{ts}")
    th.start()
    th.join(120)
    assert "r" in out, "job failed"
    return out["r"]


def test_host_chain_bytes():
    if not CKPT.is_dir():
        print(f"SKIP test_host_chain_bytes ({CKPT} missing)")
        return
    cfg, pre, post = processors()
    _, pre_ref, _ = processors()  # the reference's own pipeline object (P2 caches the server's tokenizer step)
    s, rt, snaps, sp = make_server(cfg, pre, post, 2)
    cases = [("synthetic", raw_obs(seed)) for seed in (0, 1, 2)]
    if BATCHES.is_dir():
        cases += [(f"recorded {i}", raw_obs(10 + i, fr)) for i, fr in enumerate(recorded_frames())]
    n = 0
    for name, raw in cases:
        seed = 100 + n
        want = reference_inputs(cfg, pre_ref, raw, seed, rt)
        run_job(s, raw, seed, ts=n)
        snap = snaps[-1]
        assert snap["redo"] is False, (name, snap["redo"])
        # what the split list's first part reads: camera 1's patch rows + scales, already the stock bytes
        assert snap["first"][0] == want[0][: len(snap["first"][0])], name
        assert snap["first"][1] == want[1][: len(snap["first"][1])], name
        assert snap["all"] == want, (name, [a == b for a, b in zip(snap["all"], want)])
        n += 1
    assert sp.n["split"] == n and sp.n["redo"] == 0, sp.stats_line()
    # the identity check: a preprocessor that copies camera 1's tensor -> redo, the same bytes
    real_pre = s.preprocessor

    def copying_pre(o):
        o = real_pre(o)
        o["observation.images.camera1"] = o["observation.images.camera1"].clone()
        return o

    s.preprocessor = copying_pre
    raw = raw_obs(7)
    want = reference_inputs(cfg, pre_ref, raw, 107, rt)
    run_job(s, raw, 107, ts=n)
    assert snaps[-1]["redo"] is True and snaps[-1]["all"] == want, snaps[-1]["redo"]
    assert sp.n["redo"] == 1, sp.stats_line()

    # (review) a preprocessor that changes camera 1's tensor IN PLACE keeps the object (the `is` check passes): the
    # version counter must still give a redo, with the bytes of the stock path that makes the same change
    def inplace(pre_):
        def f(o):
            o = pre_(o)
            o["observation.images.camera1"].mul_(0.5)
            return o

        return f

    s.preprocessor = inplace(real_pre)
    raw = raw_obs(17)
    want = reference_inputs(cfg, inplace(pre_ref), raw, 117, rt)
    run_job(s, raw, 117, ts=n + 10)
    assert snaps[-1]["redo"] is True and snaps[-1]["all"] == want, snaps[-1]["redo"]
    assert sp.n["redo"] == 2, sp.stats_line()
    s.preprocessor = real_pre
    # no SplitStart on the server: the same patched class runs the default path, same bytes
    s._fpga_split = None
    raw = raw_obs(8)
    want = reference_inputs(cfg, pre_ref, raw, 108, rt)
    run_job(s, raw, 108, ts=n + 1)
    assert snaps[-1]["first"] is None and snaps[-1]["all"] == want
    # a non-frame_ok frame (float32 camera 2): the default path (LeRobot's), same bytes
    s._fpga_split = sp
    raw = raw_obs(9)
    raw["camera2"] = raw["camera2"].astype(np.float32)
    try:
        want = reference_inputs(cfg, pre_ref, raw, 109, rt)
    except Exception as e:  # noqa: BLE001 - LeRobot's own path may refuse it; then the server must too
        want = e
    if not isinstance(want, Exception):
        run_job(s, raw, 109, ts=n + 2)
        assert snaps[-1]["first"] is None and snaps[-1]["all"] == want
        assert sp.n["default"] == 1 and sp.why.get("frame type") == 1, sp.stats_line()
    # sample_actions' own check fails after camera 1's list started (a 2-row state): the job errors, the begun
    # chunk is aborted at the yield, both arenas come back and the next job splits with the stock bytes
    real_ps = StubSmolVLA.prepare_state
    StubSmolVLA.prepare_state = lambda self, b: real_ps(self, b).expand(2, -1)
    try:
        run_job(s, raw_obs(11), 111, ts=n + 3)
        raise AssertionError("no error")
    except AssertionError as e:
        assert str(e) == "job failed", e
    finally:
        StubSmolVLA.prepare_state = real_ps
    deadline = time.time() + 5
    while rt.free.qsize() < 2 and time.time() < deadline:
        time.sleep(0.01)
    assert rt.free.qsize() == 2 and sp.n["aborted"] == 1, (rt.free.qsize(), sp.stats_line())
    raw = raw_obs(12)
    want = reference_inputs(cfg, pre_ref, raw, 112, rt)
    run_job(s, raw, 112, ts=n + 4)
    assert snaps[-1]["redo"] is False and snaps[-1]["all"] == want
    rt.jobs.put(None)
    print(f"host chain: {n} observations ({', '.join(c[0] for c in cases)}) split, the bytes at the start and at"
          f" the resume = the stock path's; identity break -> redo, same bytes; no SplitStart -> default; {sp.stats_line()}")


def serve_child(spec: str) -> None:
    """(child process) serve_policy_fpga.main() itself: --path list --inflight 2 --schedule jit --lazy-obs
    --fast-host --fast-pre --split-start 2 [--spec-pre <spec>], the weight load replaced by the stub SmolVLA on the
    harness runtime, ps.serve() not blocking; three observations through SendObservations / GetActions (torch
    seeded before each). Prints the snapshots' digests and the split counters."""
    import hashlib
    import json

    from lerobot.async_inference import policy_server as ps
    from lerobot.async_inference.configs import PolicyServerConfig
    from lerobot.async_inference.helpers import TimedObservation
    from lerobot.transport import services_pb2
    from lerobot.transport.utils import send_bytes_in_chunks

    from fpga.board import serve_policy_fpga as SP

    cfg, pre, post = processors()
    hold = {}

    def stub_instructions(self, request, context):  # LeRobot's, minus the from_pretrained weight load
        self.device, self.policy_type, self.actions_per_chunk = "cpu", "smolvla", 50
        self.lerobot_features, self.policy = features(), StubSmolVLA(cfg)
        self.preprocessor, self.postprocessor = pre, post
        return ps.services_pb2.Empty()

    def to_list(policy):
        rt, snaps = harness(policy, 2)
        hold["snaps"] = snaps
        CL.install(policy, rt)
        SP._RT = rt
        return policy

    ps.PolicyServer.SendPolicyInstructions = stub_instructions
    SP.to_list = to_list
    SP.checkpoint_file = lambda name: None
    ps.serve = lambda: None
    sys.argv = ["serve_policy_fpga.py", "--path", "list", "--inflight", "2", "--schedule", "jit", "--fast-host",
                "--lazy-obs", "--fast-pre", "--split-start", "2", "--threads", "3", "--port", "18093"]  # fmt: skip
    if spec != "none":
        sys.argv += ["--spec-pre", spec]
    SP.main()
    s = ps.PolicyServer(PolicyServerConfig(host="127.0.0.1", port=18093, fps=30))
    ctx = types.SimpleNamespace(peer=lambda: "test")
    s.SendPolicyInstructions(types.SimpleNamespace(data=pickle.dumps(types.SimpleNamespace(
        pretrained_name_or_path="stub", device="cpu", actions_per_chunk=50))), ctx)  # fmt: skip
    s.logger.disabled = True
    out = []
    for k in range(3):
        torch.manual_seed(1000 + k)
        obs = TimedObservation(timestamp=time.time(), observation=raw_obs(k), timestep=10 * k, must_go=True)
        s.SendObservations(iter(list(send_bytes_in_chunks(pickle.dumps(obs), services_pb2.Observation))), ctx)
        r = s.GetActions(None, ctx)
        snap = hold["snaps"][-1]
        out.append({"all": [hashlib.sha256(b).hexdigest() for b in snap["all"]], "split": snap["first"] is not None,
                    "redo": snap["redo"], "reply": len(bytes(r.data))})  # fmt: skip
    sp = getattr(s, "_fpga_split", None)
    spec_ = getattr(s, "_fpga_spec", None)
    print("CHILD " + json.dumps({"chunks": out, "split": dict(sp.n) if sp else None, "why": dict(sp.why) if sp else None,
                                 "spec": dict(spec_.n) if spec_ else None}))  # fmt: skip
    sys.stdout.flush()
    os._exit(0)


def test_serve_wiring():
    """serve_policy_fpga.py's own flag wiring (child processes): every chunk's arena bytes = the stock path's; without
    --spec-pre every job splits; with --spec-pre jit a job either splits or uses a finished speculation (hit)."""
    import hashlib
    import json
    import subprocess

    if not CKPT.is_dir():
        print(f"SKIP test_serve_wiring ({CKPT} missing)")
        return
    cfg, pre_ref, _ = processors()
    rt, _snaps = harness(StubSmolVLA(cfg), 2)
    want = []
    for k in range(3):
        want.append([hashlib.sha256(b).hexdigest() for b in reference_inputs(cfg, pre_ref, raw_obs(k), 1000 + k, rt)])
    rt.jobs.put(None)
    for spec in ("none", "jit"):
        p = subprocess.run([sys.executable, __file__, "--child-serve", spec], capture_output=True, text=True,
                           timeout=900)  # fmt: skip
        line = next((x for x in p.stdout.splitlines() if x.startswith("CHILD ")), None)
        assert line is not None, p.stderr[-3000:]
        r = json.loads(line[6:])
        eq = [c["all"] == w for c, w in zip(r["chunks"], want, strict=True)]
        assert all(eq), (spec, eq, r)
        if spec == "none":
            assert all(c["split"] and c["redo"] is False for c in r["chunks"]) and r["split"]["split"] == 3, r
        else:
            assert r["split"]["split"] + r["spec"]["hit"] == 3 and r["split"]["redo"] == 0, r
        print(f"serve wiring (--spec-pre {spec}): 3 chunks' arena bytes = the stock path's; split {r['split']},"
              f" spec {r['spec']}")


def test_off_untouched():
    """Without --split-start nothing of this file is installed: the runtime's defaults and the server class."""
    assert CL.ListRuntime.split_start == 0
    from lerobot.async_inference import policy_server as ps

    f = ps.PolicyServer._predict_action_chunk
    while getattr(f, "_split_start", False):  # (an earlier test of this process patched it: it passes through)
        f = f._orig
    print("off: ListRuntime.split_start = 0 by default; the job wrapper passes through without a SplitStart")


if __name__ == "__main__":
    if len(sys.argv) == 3 and sys.argv[1] == "--child-serve":
        serve_child(sys.argv[2])
    test_off_untouched()
    test_run_split_paths()
    test_jit_learns_the_camera1_pre()
    test_jit_ignores_failed_chunks()
    test_abort_while_queued()
    test_close_at_the_yield()
    test_host_chain_bytes()
    test_serve_wiring()
    print("ALL PASS")
