"""Full-policy check of the hp_reads fusion on checkpoint -12392's 3 replay frames.

The policy runs under the contract's arithmetic (fpga/kernels/quantize/check_policy.py, mode c_full: every
nn.Linear through the contract GEMM with int16 X from the row unit, every attention through the contract with Q / K
/ V^T from the row unit and P from the softmax unit). Here the row unit's quantizer and the softmax unit are the
hp_reads HLS C++ itself (hpr_quant.h, hpr_softmax.h, built as build/hpr.dll), run with field 56 = HPR_A_HP1:
slot A split over io and hp1, 8 lanes. Modes per frame:
  fp32        untouched policy (sanity: reproduces ref_chunk_raw)
  c_full      the contract recipe with the unfused emulators (qz_emul.quant_kernel, smx_emu.kernel): the "contract's
              unfused sequence"
  c_full_hpr  the same with every quantizer call and every softmax call through hpr.dll (HPR on)
  c_full_ref  the contract recipe with the reference quantizer (contract.quant_rows) and smx_emu
Every DLL call is also compared, value for value, with the emulator it replaces (q and scale bits). The chunks of
c_full and c_full_hpr must be bitwise equal; the error is max |chunk - ref_chunk_raw| (gate 0.05; the contract's
T-P1 targets <= 0.006 on frame 0 and <= 2e-4 on the benign frames). V^T goes through the DLL as QUANT_X rows of
the transposed tensor (the same values as QUANT_WT; the QUANT_WT layout is tb_hpr_quant's).

    HF_HUB_OFFLINE=1 C:\\kp\\lerobot-venv\\Scripts\\python.exe policy_check.py [--modes ...] [--json out.json]
"""

from __future__ import annotations

import argparse
import ctypes
import importlib.util
import json
import os
import sys
import time
from pathlib import Path

os.environ.setdefault("HF_HUB_OFFLINE", "1")
import numpy as np
import torch

HERE = Path(__file__).resolve().parent
KERNELS = HERE.parents[1]
_spec = importlib.util.spec_from_file_location("qz_check_policy", KERNELS / "quantize" / "check_policy.py")
QCP = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(QCP)
QE = QCP.qe  # qz_emul
A = QCP.A  # attn_int16
SMX = A.smx_emu
ORIG_QUANT = QE.quant_kernel
ORIG_SMX = SMX.kernel
C_ONE = SMX.c_from_mult(1.0)

DLL = ctypes.CDLL(str(HERE / "build" / "hpr.dll"))
_f = ctypes.POINTER(ctypes.c_float)
_i16 = ctypes.POINTER(ctypes.c_int16)
_i32 = ctypes.POINTER(ctypes.c_int32)
DLL.hpr_quant_x.argtypes = [_f, ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_int, _i16, _f]
DLL.hpr_quant_x.restype = ctypes.c_int
DLL.hpr_softmax.argtypes = [_f, ctypes.c_int, ctypes.c_int, ctypes.c_int, _i32, _i32, ctypes.c_int, ctypes.c_float,
                            ctypes.c_int, _i16, _f]
DLL.hpr_softmax.restype = ctypes.c_int

STATS = {
    "quant": dict(calls=0, rows=0, values=0, q_mismatch=0, s_mismatch=0, cols=set()),
    "softmax": dict(calls=0, rows=0, values=0, q_mismatch=0, s_mismatch=0, L=set(), masked_calls=0),
}
CFG = {"hpr": 1, "check": True}


def dll_quant(x: torch.Tensor):
    """qz_emul.quant_kernel's interface through hpr.dll: (q int16 (rows, cols), s float32 (rows,))."""
    assert x.dtype == torch.float32 and x.dim() == 2
    rows, cols = x.shape
    colsp = (cols + 7) // 8 * 8  # the contract's rows are K % 8 == 0: zero columns change no absmax and no q
    xs = np.zeros((rows, colsp), np.float32)
    xs[:, :cols] = x.numpy()
    q = np.empty((rows, colsp), np.int16)
    s = np.empty(rows, np.float32)
    off = 0
    while off < rows:  # N <= 65535 rows per command
        n = min(rows - off, 65535)
        r = DLL.hpr_quant_x(
            xs[off:].ctypes.data_as(_f), n, colsp, 0, CFG["hpr"], q[off:].ctypes.data_as(_i16), s[off:].ctypes.data_as(_f)
        )
        assert r == 0, f"hpr_quant_x returned {r} for {rows}x{cols}"
        off += n
    qt, st = torch.from_numpy(q[:, :cols].copy()), torch.from_numpy(s)
    if CFG["check"]:
        qr, sr = ORIG_QUANT(x)
        d = STATS["quant"]
        d["calls"] += 1
        d["rows"] += rows
        d["values"] += rows * cols
        d["q_mismatch"] += int((qr != qt).sum())
        d["s_mismatch"] += int((sr.view(torch.int32) != st.view(torch.int32)).sum())
        d["cols"].add(cols)
    return qt, st


def dll_softmax(x: torch.Tensor, c: float, valid: torch.Tensor | None = None, empty: str = "zero"):
    """smx_emu.kernel's interface through hpr.dll: (q int64 (..., L), scale float32 (..., 1))."""
    assert empty == "zero" and c == C_ONE, "the contract's SOFTMAX records use p0 = 1.0"
    x = x.to(torch.float32).contiguous()
    shp = x.shape
    L = shp[-1]
    if x.dim() == 2:
        B, N = 1, shp[0]
    else:
        B, N = int(np.prod(shp[:-2])), shp[-2]
    mask = 0
    D = np.zeros(1, np.int32)
    E = np.zeros(1, np.int32)
    if valid is not None:
        assert valid.shape == (N, L), f"rank masks are shared by the items: valid {tuple(valid.shape)}"
        rk = SMX.ranks_from_mask(valid)
        assert rk is not None, "nested masks only"
        Et, Dt = rk
        assert torch.equal(SMX.rank_valid(Et, Dt), valid.bool())
        E = Et.to(torch.int32).numpy().copy()
        D = Dt.to(torch.int32).numpy().copy()
        mask = 1
    xs = x.reshape(B, N, L).numpy().copy()
    q = np.empty((B, N, L), np.int16)
    s = np.empty((B, N), np.float32)
    r = DLL.hpr_softmax(
        xs.ctypes.data_as(_f), B, N, L, D.ctypes.data_as(_i32), E.ctypes.data_as(_i32), mask, 1.0, CFG["hpr"],
        q.ctypes.data_as(_i16), s.ctypes.data_as(_f),
    )
    assert r == 0, f"hpr_softmax returned {r} for {tuple(shp)}"
    qt = torch.from_numpy(q).to(torch.int64).reshape(shp)
    st = torch.from_numpy(s).reshape(*shp[:-1], 1)
    if CFG["check"]:
        qr, sr = ORIG_SMX(x, c, valid, empty)
        d = STATS["softmax"]
        d["calls"] += 1
        d["rows"] += B * N
        d["values"] += B * N * L
        d["q_mismatch"] += int((qr != qt).sum())
        d["s_mismatch"] += int((sr.float().view(torch.int32) != st.view(torch.int32)).sum())
        d["L"].add(L)
        d["masked_calls"] += mask
    return qt, st


def use(hpr: bool) -> None:
    QE.quant_kernel = dll_quant if hpr else ORIG_QUANT
    SMX.kernel = dll_softmax if hpr else ORIG_SMX


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", type=Path, default=QCP.CKPT)
    ap.add_argument("--frames", type=Path, default=QCP.FRAMES)
    ap.add_argument("--modes", default="fp32,c_full,c_full_hpr,c_full_ref")
    ap.add_argument("--json", type=Path, default=HERE / "results" / "policy_check.json")
    ap.add_argument("--no-check", action="store_true", help="skip the per-call comparison with the emulators")
    args = ap.parse_args()
    CFG["check"] = not args.no_check
    torch.set_num_threads(max(1, (os.cpu_count() or 4) // 2))
    from lerobot.configs.policies import PreTrainedConfig
    from lerobot.policies.smolvla.modeling_smolvla import SmolVLAPolicy

    t0 = time.perf_counter()
    cfg = PreTrainedConfig.from_pretrained(str(args.ckpt))
    vlm = QCP.local_vlm(cfg.vlm_model_name)
    if vlm:
        cfg.vlm_model_name = vlm
    policy = SmolVLAPolicy.from_pretrained(str(args.ckpt), config=cfg).to("cpu").eval().float()
    n_lin, n_att = QCP.install(policy)
    std = QCP.action_std(args.ckpt)
    print(f"loaded {args.ckpt.name} in {time.perf_counter() - t0:.1f} s ({n_lin} linears, {n_att} attentions)", flush=True)
    frames = [torch.load(f, weights_only=False) for f in sorted(args.frames.glob("frame_*.pt"))]
    out = dict(ckpt=str(args.ckpt), gate=0.05, frames=[])
    for fr in frames:
        ref = fr["ref_chunk_raw"].float()
        res = dict(frame=int(fr["frame"]))
        chunks = {}
        for m in args.modes.split(","):
            hpr = m == "c_full_hpr"
            use(hpr)
            QCP.set_mode("c_full" if hpr else m, check=False)
            t1 = time.perf_counter()
            ch = QCP.run(policy, fr)
            use(False)
            chunks[m] = ch
            err = (ch - ref).abs()
            res[m] = dict(
                max_abs_err=float(err.max()),
                mean_abs_err=float(err.mean()),
                max_abs_err_deg=float((err * std).max()) if std is not None else None,
                seconds=round(time.perf_counter() - t1, 1),
            )
            print(
                f"frame {res['frame']:5d} {m:11s} max|err| {res[m]['max_abs_err']:.6f} "
                f"({res[m]['max_abs_err_deg'] or 0:.4f} deg) mean {res[m]['mean_abs_err']:.2e} [{res[m]['seconds']} s]",
                flush=True,
            )
        if "c_full" in chunks and "c_full_hpr" in chunks:
            eq = bool(torch.equal(chunks["c_full"], chunks["c_full_hpr"]))
            res["c_full_hpr_bitwise_equal_c_full"] = eq
            res["max_abs_c_full_hpr_vs_c_full"] = float((chunks["c_full"] - chunks["c_full_hpr"]).abs().max())
            print(f"frame {res['frame']:5d} c_full_hpr vs c_full: bitwise equal {eq}", flush=True)
        out["frames"].append(res)
    out["dll_vs_emulators"] = {k: dict(v, **{kk: sorted(vv) for kk, vv in v.items() if isinstance(vv, set)})
                               for k, v in STATS.items()}
    for k, v in out["dll_vs_emulators"].items():
        print(f"{k}: {v}", flush=True)
    args.json.parent.mkdir(parents=True, exist_ok=True)
    args.json.write_text(json.dumps(out, indent=1))
    print(f"wrote {args.json}")


if __name__ == "__main__":
    main()
