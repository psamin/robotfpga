"""Checks for serve_policy_fpga.py --copy-cuts (fpga/board/lean_pre.py), laptop or board, no FPGA, no arm.

Every piece is compared with the function it stands in for (the current path), bit for bit:
  1. the pool rule: a pooled buffer is never handed out while anything uses it (the pooled tensor itself, a view,
     an unsqueeze, a numpy array, a memoryview, a held storage object; a bytearray or a memoryview of it), is
     handed out again once released, a busy pool allocates fresh, every hand-out is a new object;
  2. L2 frames: lazy_obs' unit_float_chw vs the lean one for every uint8 value at every pixel position of both
     camera shapes (256 offsets), dtype / shape / strides; P1's raw_observation_to_observation on pickled
     observations with and without the cut (same keys, tensors equal);
  3. L3 images: SmolVLA's prepare_images vs the lean one on P1's outputs of random and extreme frames, on the
     configured feature shapes (top pad, left pad, no resize), with a missing camera; fallbacks (padding mask,
     float64, non-contiguous) give the policy's own result;
  4. L4 im2col / L5 amax: equal incl. strides; the quantizer on random, edge (zeros, -0, below the floor, huge,
     .5 ties), inf and NaN rows, in place and not: q and s bytes equal;
  5. L6 pack + L4 + L5: write_packed's arena bytes from the lean pack_inputs equal the current one's;
  6. L1 recv: fast_host's real observation socket (serve_obs_socket + ObsSocketClient) into a recording server:
     every payload equal to what was sent, buffers reused, and payloads the server KEEPS stay intact while more
     arrive (their buffers are never reused);
  7. the whole server chain (build/brief/ovh/test_fast_pre.py's harness: LeRobot's real PolicyServer, jit,
     --lazy-obs, --fast-host, --fast-pre, --spec-pre none / eager / jit, sequential and burst): every chunk's arena
     input bytes with --copy-cuts all equal the stock path's (noise included when sequential);
  8. serve_policy_fpga.main() itself with --copy-cuts all (child process, stub loaders): installed, same arena
     inputs; argument checks;
  9. --copy-cuts-toggle: off without the flag file (the current functions, no pool hand-out), on with it, every
     switch logged in jit_stats --toggles format;
 10. --split-start: test_split_start.py's host chain bytes (split job vs stock, noise included) with the cuts on.

    C:/kp/lerobot-venv/Scripts/python.exe fpga/board/test_lean_pre.py [--quick]
    board: env HF_HOME=$PWD/hfcache HF_HUB_OFFLINE=1 /home/ubuntu/lerobot-venv/bin/python fpga/board/test_lean_pre.py
"""

import argparse
import gc
import json
import os
import pickle
import socket
import sys
import threading
import time
import types
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "fpga" / "kernels"))
sys.path.insert(0, str(ROOT / "build" / "brief" / "ovh"))


def T():
    import test_fast_pre

    return test_fast_pre


def eq_t(a, b) -> bool:
    import torch

    return (
        a.dtype == b.dtype
        and tuple(a.shape) == tuple(b.shape)
        and a.stride() == b.stride()
        and bool(torch.equal(a, b))
        and a.contiguous().numpy().tobytes() == b.contiguous().numpy().tobytes()
    )


# ---------------------------------------------------------------- 1. the pool rule
def check_pool() -> dict:
    import torch

    from fpga.board.lean_pre import BytesPool, TensorPool

    out = {}
    p = TensorPool(depth=2)
    a = p.take((4, 5), torch.float32)
    a.fill_(1.0)
    b = p.take((4, 5), torch.float32)  # a is held: a second buffer
    out["held_view_not_reused"] = a.data_ptr() != b.data_ptr()
    pa, pb = a.data_ptr(), b.data_ptr()
    c = p.take((4, 5), torch.float32)  # depth 2 reached, both busy: fresh, not pooled
    out["busy_fresh"] = c.data_ptr() not in (pa, pb) and p.n["busy_fresh"] == 1
    del c
    holders = {
        "unsqueeze": lambda t: t.unsqueeze(0),
        "slice": lambda t: t[1:],
        "numpy": lambda t: t.numpy(),
        "memoryview": lambda t: memoryview(t.numpy()),
        "storage": lambda t: t.untyped_storage(),
        "dtype_view": lambda t: t.view(torch.int32),
        "from_numpy": lambda t: torch.from_numpy(t.numpy()),
        "float_self": lambda t: t.float(),
        "detach": lambda t: t.detach(),
    }
    for name, mk in holders.items():
        del b
        gc.collect()
        b = p.take((4, 5), torch.float32)  # reused (pb free)
        h = mk(b)
        del b
        gc.collect()
        x = p.take((4, 5), torch.float32)
        ok = x.data_ptr() not in (pa, pb)  # both pooled ones are busy (a held, the other by h)
        del x, h
        gc.collect()
        y = p.take((4, 5), torch.float32)  # h gone: the pooled one is free again
        out[f"{name}_blocks_reuse"] = bool(ok and y.data_ptr() == pb)
        b = y
        del y
    del a, b
    gc.collect()
    r1 = p.take((4, 5), torch.float32)
    r2 = p.take((4, 5), torch.float32)
    out["released_reused"] = {r1.data_ptr(), r2.data_ptr()} == {pa, pb}
    out["new_object_each_time"] = r1 is not r2 and r1._base is not None
    q = BytesPool(depth=2)
    x1 = q.take(10)
    x1[:] = b"0123456789"
    x2 = q.take(10)
    out["bytes_held_not_reused"] = x1 is not x2
    i1, i2 = id(x1), id(x2)
    del x2
    m = memoryview(x1)
    x3 = q.take(10)
    out["bytes_released_reused"] = id(x3) == i2
    del x1
    x4 = q.take(10)  # slot 1 only referenced by the memoryview, slot 2 by x3: both busy -> fresh
    out["bytes_memoryview_blocks"] = id(x4) not in (i1, i2) and bytes(m) == b"0123456789"
    del m, x3, x4
    out["ok"] = all(out.values())
    return out


# ---------------------------------------------------------------- 2. L2 frames
def check_frames(offsets) -> dict:
    import numpy as np

    from fpga.board import lean_pre as LP
    from fpga.board import lazy_obs as L

    orig = LP.STATE["orig"].get("unit_float_chw", L.unit_float_chw)
    ok, n = True, 0
    keep = []
    for h, w in ((480, 640), (640, 480)):
        base = np.arange(h * w * 3, dtype=np.int64)
        for o in offsets:
            a = ((base + o) % 256).astype(np.uint8).reshape(h, w, 3)
            x, y = orig(a), LP.unit_float_chw(a)
            ok &= eq_t(x, y)
            if o in (0, 1):
                keep.append((x, y))  # held results must survive later conversions unchanged
            n += 1
    for x, y in keep:
        ok &= eq_t(x, y)
    return {"frames": n, "held_results_intact": True, "bit_equal": bool(ok)}


def check_raw_to_obs(cfg) -> dict:
    from lerobot.async_inference import helpers as H

    from fpga.board import fast_host as FH
    from fpga.board import lean_pre as LP
    from fpga.board import lazy_obs as L

    saved = H.resize_robot_observation_image
    try:
        H.resize_robot_observation_image = FH._resize_fast(saved)
        fast = L._raw_to_obs_fast(H.raw_observation_to_observation)
        feats, pif = T().features(), cfg.image_features
        cur = LP.STATE["orig"].get("unit_float_chw", L.unit_float_chw)  # the current P1 conversion
        installed = L.unit_float_chw
        ok, held = True, []
        for seed in range(4):
            r = pickle.loads(pickle.dumps(T().timed(seed, seed))).get_observation()  # what the server unpickles
            L.unit_float_chw = cur
            a = fast(r, feats, pif)  # P1 as today
            L.unit_float_chw = LP.unit_float_chw
            b = fast(r, feats, pif)  # P1 with L2
            ok &= _same_obs_values(a, b)
            held.append((a, b))
        ok &= all(_same_obs_values(a, b) for a, b in held)  # earlier results unchanged by later conversions
        return {"pickled": 4, "bit_equal": bool(ok)}
    finally:
        H.resize_robot_observation_image = saved
        L.unit_float_chw = installed


def _same_obs_values(x: dict, y: dict) -> bool:
    """test_fast_pre.same_obs minus storage_offset / object identity (the lean tensors are views of pooled
    buffers: offset 0, same strides)."""
    import torch

    if list(x) != list(y):
        return False
    for k in x:
        a, b = x[k], y[k]
        if isinstance(a, torch.Tensor) or isinstance(b, torch.Tensor):
            if not (isinstance(a, torch.Tensor) and isinstance(b, torch.Tensor) and eq_t(a, b)
                    and a.storage_offset() == b.storage_offset()):  # fmt: skip
                return False
        elif a != b or type(a) is not type(b):
            return False
    return True


# ---------------------------------------------------------------- 3. L3 images
def check_images(cfg) -> dict:
    import torch

    from fpga.board import lean_pre as LP

    T()._bind_smolvla()
    pol = T().StubSmolVLA(cfg)
    orig = pol.prepare_images
    lean = LP._prepare_images_lean(pol, orig)
    out = {"self_check": LP.images_self_check(pol, orig, lean, seeds=(0, 1, 2))}
    # the install self-check tests the cut itself while --copy-cuts-toggle has the cuts off (a wrong cut refused)
    real, en = LP.resize_pad_affine, LP.ENABLED[0]
    try:
        LP.resize_pad_affine = lambda img, h, w: real(img, h, w).add_(1e-3)
        LP.ENABLED[0] = False
        out["toggle_off_checks_cut"] = not LP.images_self_check(pol, orig, LP._prepare_images_lean(pol, orig), seeds=(0,))
    finally:
        LP.resize_pad_affine, LP.ENABLED[0] = real, en
    feats = T().features()
    from lerobot.async_inference import helpers as H

    from fpga.board import fast_host as FH
    from fpga.board import lazy_obs as L

    saved = H.resize_robot_observation_image
    H.resize_robot_observation_image = FH._resize_fast(saved)
    try:
        p1 = L._raw_to_obs_fast(H.raw_observation_to_observation)
        ok, held = True, []
        for seed in range(4):
            raw = T().raw_obs(seed)
            if seed == 3:  # extremes: all 0 / all 255 frames
                raw["camera1"][:] = 0
                raw["camera2"][:] = 255
            o = p1(raw, feats, cfg.image_features)
            b = {k: v for k, v in o.items() if isinstance(v, torch.Tensor)}
            with torch.no_grad():
                (ai, am), (bi, bm) = orig(dict(b)), lean(dict(b))
            ok &= len(ai) == len(bi) == 2 and all(eq_t(x, y) for x, y in zip(ai, bi))
            ok &= all(torch.equal(x, y) and x.dtype == y.dtype for x, y in zip(am, bm))
            held.append((ai, bi))
        ok &= all(all(eq_t(x, y) for x, y in zip(ai, bi)) for ai, bi in held)  # held results intact
        out["pipeline_frames"] = bool(ok)
        # fallbacks: the policy's own result
        img = o["observation.images.camera1"]
        cases = {
            "padding_mask": dict(b, **{"observation.images.camera1_padding_mask": torch.ones(1)}),
            "float64": dict(b, **{"observation.images.camera1": img.double()}),
            "non_contiguous": dict(b, **{"observation.images.camera1": img.transpose(2, 3).contiguous().transpose(2, 3)}),
            "five_d": dict(b, **{"observation.images.camera1": img.unsqueeze(1)}),
        }
        fb = True
        for name, bb in cases.items():
            try:
                with torch.no_grad():
                    (ai, am), (bi, bm) = orig(dict(bb)), lean(dict(bb))
                fb &= all(eq_t(x, y) for x, y in zip(ai, bi)) and len(ai) == len(bi)
            except Exception as e:  # noqa: BLE001
                out[f"fallback_{name}"] = f"{type(e).__name__}: {e}"
                fb = False
        out["fallbacks"] = bool(fb)
    finally:
        H.resize_robot_observation_image = saved
    out["bit_equal"] = bool(out["self_check"] and out["toggle_off_checks_cut"] and out["pipeline_frames"] and out["fallbacks"])
    return out


# ---------------------------------------------------------------- 4. L4 im2col, L5 amax
def check_im2col_quant() -> dict:
    import torch

    from fpga.board import fast_host as FH
    from fpga.board import lean_pre as LP
    from fpga.board import lazy_obs as L

    oi = LP.STATE["orig"].get("im2col", L.im2col)
    oq = LP.STATE["orig"].get("quant_rows_f", L.quant_rows_f)
    g = torch.Generator().manual_seed(7)
    ims = [torch.rand(1, 3, 256, 256, generator=g) * 2 - 1 for _ in range(2)]
    ok_i = eq_t(oi(ims), LP.im2col(ims)) and eq_t(oi(ims[:1]), LP.im2col(ims[:1]))
    rows = [
        torch.randn(2, 256, 768, generator=g) * 0.7,
        torch.rand(2, 256, 768, generator=g) * 2 - 1,
        FH._edge_rows(torch).reshape(1, -1, 768),
        torch.zeros(1, 4, 768),
        -torch.zeros(1, 4, 768),
    ]
    special = torch.randn(1, 6, 768, generator=g)
    special[0, 0, 5] = float("inf")
    special[0, 1, 7] = float("-inf")
    special[0, 2, 9] = float("nan")
    special[0, 3, :] = -0.0
    special[0, 3, 3] = 0.0
    special[0, 4, :] = -1e-31
    rows.append(special)
    ok_q = True
    for c in rows:
        for inplace in (False, True):
            (qa, sa), (qb, sb) = oq(c.clone(), inplace), LP.quant_rows_f(c.clone(), inplace)
            ok_q &= qa.numpy().tobytes() == qb.numpy().tobytes() and sa.numpy().tobytes() == sb.numpy().tobytes()
            ok_q &= qa.dtype == qb.dtype and qa.stride() == qb.stride()
    return {"im2col": bool(ok_i), "quant": bool(ok_q), "bit_equal": bool(ok_i and ok_q)}


# ---------------------------------------------------------------- 5. L6 pack (+ L4 / L5) into the arena
def check_pack(ckpt) -> dict:
    import torch

    from fpga.board import cmdlist as CL
    from fpga.board import lean_pre as LP
    from fpga.board import lazy_obs as L

    cfg, pre, _ = T().processors(ckpt)
    feats = T().features()
    lean_pack = L.pack_inputs if getattr(L.pack_inputs, "_lean", False) else LP._pack_inputs_lean(L.pack_inputs)
    cur_pack = getattr(lean_pack, "_orig", L.pack_inputs)
    cur = {a: LP.STATE["orig"].get(a, getattr(L, a)) for a in ("im2col", "quant_rows_f")}
    ok, n = True, 0
    for seed in range(3):
        images, lt, lm, state = T().list_inputs_of(cfg, pre, T().raw_obs(seed), feats)
        res = []
        for lean in (False, True):
            saved = (L.im2col, L.quant_rows_f)
            if not lean:
                L.im2col, L.quant_rows_f = cur["im2col"], cur["quant_rows_f"]
            else:
                L.im2col, L.quant_rows_f = LP.im2col, LP.quant_rows_f
            try:
                h = T().Harness()
                prog = h.arenas[0].prog
                packed = (lean_pack if lean else cur_pack)(prog, images, lt, lm, state)
                L.write_packed(prog, h.mem, packed, CL.C)
                res.append(h.all_bytes())
                h.close()
            finally:
                L.im2col, L.quant_rows_f = saved
        ok &= res[0] == res[1]
        n += 1
    return {"observations": n, "bit_equal": bool(ok)}


# ---------------------------------------------------------------- 6. L1 recv through the real observation socket
def check_recv(n_obs: int = 12) -> dict:
    import numpy as np

    from fpga.board import fast_host as FH
    from fpga.board import lean_pre as LP

    lean_on = getattr(FH._recv_exact, "_lean", False)
    if not lean_on:
        FH._recv_exact = LP._recv_exact_lean(FH._recv_exact)
    kept, seen = [], []

    class Srv:
        logger = types.SimpleNamespace(error=print, info=print)

        def SendObservations(self, it, ctx):  # noqa: N802
            item = next(it)
            data = item.data
            seen.append((type(data).__name__, bytes(data)))
            if len(seen) % 3 == 0:
                kept.append((data, bytes(data)))  # the server keeps some payloads (as a LazyObservation does)

    with socket.socket() as s0:
        s0.bind(("127.0.0.1", 0))
        port = s0.getsockname()[1]
    st = FH.serve_obs_socket(Srv(), "127.0.0.1", port, 3)
    rng = np.random.default_rng(0)
    sent = []
    try:
        cl = FH.ObsSocketClient(f"127.0.0.1:{port}", timeout=10)
        for i in range(n_obs):
            blob = rng.integers(0, 256, 1_843_782, dtype=np.uint8).tobytes()
            sent.append(blob)
            cl.send(blob)
        cl.close()
        t_end = time.time() + 5
        while len(seen) < n_obs and time.time() < t_end:
            time.sleep(0.01)
    finally:
        st["listener"].close()
        if not lean_on:
            FH._recv_exact = FH._recv_exact._orig
    ok = [b for _, b in seen] == sent
    intact = all(bytes(d) == b for d, b in kept)
    types_ = sorted({t for t, _ in seen})
    return {"received": len(seen), "payloads_equal": ok, "kept_payloads_intact": intact, "types": types_,
            "pool": dict(LP.BPOOL.n), "bit_equal": bool(ok and intact and LP.BPOOL.n["reused"] > 0)}  # fmt: skip


# ---------------------------------------------------------------- 7. the whole server chain
def check_server(ckpt, quick: bool) -> dict:
    from fpga.board import lean_pre as LP

    TT = T()
    seq = {10 * k: k for k in range(3)}
    ref = TT.reference_inputs(ckpt, seq, {10 * k: 1000 + k for k in range(3)})  # stock path, no cuts
    burst_ref = TT.reference_inputs(ckpt, {100 + k: 50 + k for k in range(14)}, None)
    init = TT.StubSmolVLA.__init__

    def __init__(self, cfg):  # noqa: N807 - the chain's policy gets L3 as the server's load would install it
        init(self, cfg)
        r = LP.install_policy(self)
        assert "installed" in r and "not" not in r, r

    out = {}
    LP.install_server(LP.parse_pieces("all"), None, lazy_obs_on=True)
    TT.StubSmolVLA.__init__ = __init__
    try:
        for name, mode in (("fast_pre", None), ("spec_eager", "eager"), ("spec_jit", "jit")):
            r = TT.server_chain(ckpt, mode, True, 0.0, burst=False)
            eq = [snap == ref[ts] for ts, snap, _ in r["chunks"]]
            out[f"sequential_{name}"] = {"chunks": len(eq), "inputs_equal_incl_noise": eq, "spec": r["spec"]}
        for name, mode in ([("spec_jit", "jit")] if quick else [("spec_eager", "eager"), ("spec_jit", "jit")]):
            r = TT.server_chain(ckpt, mode, True, 0.12, burst=True)
            eq = [ts in burst_ref and snap[:-1] == burst_ref[ts][:-1] for ts, snap, _ in r["chunks"]]
            out[f"burst_{name}"] = {"taken": [ts for ts, _, _ in r["chunks"]], "inputs_equal_excl_noise": eq,
                                    "spec": r["spec"]}  # fmt: skip
    finally:
        TT.StubSmolVLA.__init__ = init
    out["pools"] = LP.stats_line()
    ok = all(all(v.get("inputs_equal_incl_noise", v.get("inputs_equal_excl_noise", [False])))
             and len(v.get("inputs_equal_incl_noise", v.get("inputs_equal_excl_noise", []))) > 0
             for k, v in out.items() if k != "pools")  # fmt: skip
    ok &= LP.TPOOL.n["reused"] > 0
    out["ok"] = bool(ok)
    return out


# ---------------------------------------------------------------- 8. serve_policy_fpga.main() wiring
def serve_wiring_child(ckpt: str, spec: str) -> None:
    import hashlib

    import torch
    from lerobot.async_inference import policy_server as ps
    from lerobot.async_inference.configs import PolicyServerConfig
    from lerobot.transport import services_pb2
    from lerobot.transport.utils import send_bytes_in_chunks

    from fpga.board import cmdlist as CL
    from fpga.board import lazy_obs as L
    from fpga.board import lean_pre as LP
    from fpga.board import serve_policy_fpga as SP

    TT = T()
    cfg, pre, post = TT.processors(ckpt)
    hold = {}

    def stub_instructions(self, request, context):
        self.device, self.policy_type, self.actions_per_chunk = "cpu", "smolvla", 50
        self.lerobot_features, self.policy = TT.features(), TT.StubSmolVLA(cfg)
        self.preprocessor, self.postprocessor = pre, post
        return ps.services_pb2.Empty()

    def to_list(policy):
        h = hold["h"] = TT.Harness(policy=policy, fpga_s=0.05)
        CL.install(policy, h.rt)
        SP._RT = h.rt
        return policy

    ps.PolicyServer.SendPolicyInstructions = stub_instructions
    SP.to_list = to_list
    SP.checkpoint_file = lambda name: None
    ps.serve = lambda: None
    sys.argv = ["serve_policy_fpga.py", "--path", "list", "--inflight", "2", "--schedule", "jit", "--fast-host",
                "--lazy-obs", "--fast-pre", "--threads", "3", "--port", "18093", "--copy-cuts", "all"]  # fmt: skip
    if spec:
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
        for m in [list(send_bytes_in_chunks(pickle.dumps(TT.timed(10 * k, k, must_go=True)), services_pb2.Observation))]:
            s.SendObservations(iter(m), ctx)
        r = s.GetActions(None, ctx)
        out.append([hashlib.sha256(b).hexdigest() for b in hold["h"].snaps[-1]] + [len(bytes(r.data))])
    pi = vars(s.policy).get("prepare_images")
    while pi is not None and getattr(pi, "_spec_pre", False):
        pi = pi._orig
    inst = {"images": bool(getattr(pi, "_lean", False)), "frames": L.unit_float_chw is LP.unit_float_chw,
            "im2col": L.im2col is LP.im2col, "amax": L.quant_rows_f is LP.quant_rows_f,
            "pack": bool(getattr(L.pack_inputs, "_lean", False))}  # fmt: skip
    print("CHILD " + json.dumps({"chunks": out, "installed": inst, "log": LP.STATE["installed"],
                                 "pools": LP.stats_line()}))  # fmt: skip
    sys.stdout.flush()
    os._exit(0)


def check_serve_wiring(ckpt) -> dict:
    import hashlib
    import subprocess

    ref = T().reference_inputs(ckpt, {10 * k: k for k in range(3)}, {10 * k: 1000 + k for k in range(3)})
    want = [[hashlib.sha256(b).hexdigest() for b in ref[10 * k]] for k in range(3)]
    out = {}
    for spec in ("", "jit"):
        p = subprocess.run([sys.executable, __file__, "--ckpt", str(ckpt), "--child-serve", spec or "none"],
                           capture_output=True, text=True, timeout=900)  # fmt: skip
        line = next((x for x in p.stdout.splitlines() if x.startswith("CHILD ")), None)
        if line is None:
            out[spec or "fast_pre_only"] = {"ok": False, "stderr": p.stderr[-2000:]}
            continue
        r = json.loads(line[6:])
        eq = [c[:-1] == w for c, w in zip(r["chunks"], want, strict=True)]
        out[spec or "fast_pre_only"] = {"inputs_equal_incl_noise": eq, "installed": r["installed"],
                                        "pools": r["pools"], "ok": all(eq) and all(r["installed"].values())}  # fmt: skip
    # argument checks (no server started)
    from fpga.board.lean_pre import parse_pieces

    out["parse"] = {
        "all": parse_pieces("all") == ("recv", "frames", "images", "im2col", "amax", "pack"),
        "all_malloc": parse_pieces("all,malloc")[-1] == "malloc",
        "unknown_rejected": _raises(lambda: parse_pieces("all,bogus")),
    }
    p = subprocess.run([sys.executable, str(ROOT / "fpga/board/serve_policy_fpga.py"), "--path", "list",
                        "--copy-cuts", "all", "--selftest", "x", "--batches", "x", "--mock", "emu"],
                       capture_output=True, text=True, timeout=300)  # fmt: skip
    out["needs_fast_pre"] = p.returncode != 0 and "--copy-cuts needs --fast-host --fast-pre" in p.stderr
    out["ok"] = all(v["ok"] for k, v in out.items() if isinstance(v, dict) and "ok" in v) and all(out["parse"].values()) \
        and out["needs_fast_pre"]
    return out


# ---------------------------------------------------------------- 9. --copy-cuts-toggle
def check_toggle() -> dict:
    import tempfile

    import numpy as np
    import torch

    from fpga.board import lean_pre as LP
    from fpga.board import lazy_obs as L

    d = tempfile.mkdtemp()
    flag, log = os.path.join(d, "cc_on"), os.path.join(d, "cc_on.toggles.log")
    stop = threading.Event()
    out = {}
    try:
        th = LP.start_toggle(flag, log, poll_s=0.02, stop=stop)
        time.sleep(0.1)
        out["off_without_file"] = LP.ENABLED[0] is False
        a = np.random.default_rng(5).integers(0, 256, (480, 640, 3), dtype=np.uint8)
        n0 = dict(LP.TPOOL.n)
        orig = LP.STATE["orig"].get("unit_float_chw", L.unit_float_chw)
        x = LP.unit_float_chw(a)  # off: the current function, no pool hand-out
        out["off_is_current"] = eq_t(x, orig(a)) and LP.TPOOL.n == n0 and x._base is None
        open(flag, "w").close()
        time.sleep(0.15)
        out["on_with_file"] = LP.ENABLED[0] is True
        y = LP.unit_float_chw(a)
        out["on_is_lean"] = eq_t(x, y) and y._base is not None
        os.remove(flag)
        time.sleep(0.15)
        out["off_again"] = LP.ENABLED[0] is False
        lines = open(log, encoding="utf-8").read().splitlines()
        out["log"] = [ln[20:] for ln in lines if ln]
        out["log_ok"] = out["log"] == ["nocuts", "cuts", "nocuts"] and all(len(ln.split()[0]) == 10 for ln in lines if ln)
    finally:
        stop.set()
        th.join(1)
        LP.ENABLED[0] = True
    out["ok"] = all(v for k, v in out.items() if k != "log")
    return out


# ---------------------------------------------------------------- 10. --split-start with the cuts
def check_split() -> dict:
    """fpga/board/test_split_start.py's test_host_chain_bytes (the split job's arena bytes vs the stock path's,
    noise included, synthetic and edge frames, redo / failure paths) with --copy-cuts all installed: the server's
    policy gets L3 before install_split_start takes its base prepare_images; the reference stays stock."""
    from fpga.board import lean_pre as LP
    from fpga.board import test_split_start as TS  # (fpga/kernels has a test_split_start.py too)

    if not TS.CKPT.is_dir():
        return {"ok": True, "skipped": f"no checkpoint at {TS.CKPT}"}
    LP.install_server(LP.parse_pieces("all"), None, lazy_obs_on=True)
    n0 = LP.TPOOL.n["reused"]
    orig_make = TS.make_server
    hooked = []

    def make_server(*a, **k):
        init = TS.StubSmolVLA.__init__

        def __init__(self, cfg):  # noqa: N807
            init(self, cfg)
            hooked.append(LP.install_policy(self))

        TS.StubSmolVLA.__init__ = __init__
        try:
            return orig_make(*a, **k)
        finally:
            TS.StubSmolVLA.__init__ = init

    TS.make_server = make_server
    try:
        TS.test_host_chain_bytes()  # asserts the bytes itself
        ok = True
    except AssertionError as e:
        ok, hooked = False, hooked + [f"AssertionError: {e}"]
    finally:
        TS.make_server = orig_make
    return {"ok": bool(ok and hooked and all("installed" in h and "not" not in h for h in hooked)
                       and LP.TPOOL.n["reused"] > n0), "policy": hooked, "reused": LP.TPOOL.n["reused"] - n0}


def _raises(fn) -> bool:
    try:
        fn()
    except ValueError:
        return True
    return False


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", default=None)
    ap.add_argument("--quick", action="store_true", help="frames on 16 offsets, one burst mode")
    ap.add_argument("--child-serve", default=None, help=argparse.SUPPRESS)
    a = ap.parse_args()
    ckpt = a.ckpt or str(T().DEFAULT_CKPT)
    if a.child_serve is not None:
        return serve_wiring_child(ckpt, "" if a.child_serve == "none" else a.child_serve)
    import torch

    torch.set_num_threads(3)
    from fpga.board import lean_pre as LP

    t0 = time.time()
    res = {"pool": check_pool()}
    res["install"] = LP.install_server(LP.parse_pieces("all"), None, lazy_obs_on=True)
    res["frames"] = check_frames(range(0, 256, 16) if a.quick else range(256))
    cfg, _, _ = T().processors(ckpt)
    res["raw_to_obs"] = check_raw_to_obs(cfg)
    res["images"] = check_images(cfg)
    res["im2col_quant"] = check_im2col_quant()
    res["pack"] = check_pack(ckpt)
    res["recv"] = check_recv()
    res["server"] = check_server(ckpt, a.quick)
    res["toggle"] = check_toggle()
    res["split"] = check_split()
    LP.uninstall()
    res["serve_wiring"] = check_serve_wiring(ckpt)
    ok = (res["pool"]["ok"] and not any("not installed" in x for x in res["install"]) and res["frames"]["bit_equal"]
          and res["raw_to_obs"]["bit_equal"] and res["images"]["bit_equal"] and res["im2col_quant"]["bit_equal"]
          and res["pack"]["bit_equal"] and res["recv"]["bit_equal"] and res["server"]["ok"]
          and res["serve_wiring"]["ok"] and res["toggle"]["ok"] and res["split"]["ok"])  # fmt: skip
    print(json.dumps(res, indent=1, default=str))
    print(f"{'PASS' if ok else 'FAIL'} ({time.time() - t0:.0f} s)")
    sys.exit(0 if ok else 1)


if __name__ == "__main__":
    main()
