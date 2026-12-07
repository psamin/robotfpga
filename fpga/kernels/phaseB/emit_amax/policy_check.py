"""Full-policy check of emit_amax on checkpoint -12392's 3 replay frames (build/ckpt/smolvla-12392).

The fusion changes where the per-token absmax of a quantized GEMM input comes from: the producer GEMM's store takes
it per part (a head of 64 columns of P.V's output, a 64-column head of the vision qkv output, a whole row of
x_t / a_emb / the LM's V), and the consumer's loader takes the max of the parts. This script runs the contract
recipe of fpga/kernels/quantize/check_policy.py (used read-only: every nn.Linear through the contract GEMM with the
row unit's quantizer datapath, every attention through attn_int16.attention_contract with the softmax unit's P)
twice per frame:
  c_full         the harness's recipe (QUANT_X: absmax over the whole row)
  c_full_amax    the same, with the absmax of every fused consumer's row taken as the max over its producer's parts,
                 fed to the same quantizer datapath (qz_emul.row_scale / quant_elems, = quant_int16.h)
Fused consumers patched here (CONTRACT plan sites, plan_amax.py):
  vision out_proj (12 parts of 64), LM o_proj (15), expert o_proj (15), action_in_proj (x_t, 1 part), the expert's
  cross-attention v_proj (the LM's V, 1 part), the vision Q quantization of the attention (p4 = -3, 2 parts of 32).
  a_emb -> t_in is not patched: the harness quantizes action_time_mlp_in's 1,440-wide [a_emb | t_emb] input as one
  row, where the contract list (and the fusion) quantizes the 720 a_emb values alone (CONTRACT.md 2.4).
Every patched call is also compared with the harness's own quantizer on the same rows (q and stored scale).
Errors: max |chunk - ref_chunk_raw| (normalized action units; gate 0.05; T-P1 targets 0.006 frame 0, 2e-4 benign).

    HF_HUB_OFFLINE=1 C:\\kp\\lerobot-venv\\Scripts\\python.exe policy_check.py [--json out] [--dump rows.bin]
--dump writes the first call of every fused linear (frame 0, <= 512 rows) for tb_amax --real.
"""

from __future__ import annotations

import argparse
import importlib.util
import json
import os
import struct
import sys
import time
from pathlib import Path

os.environ.setdefault("HF_HUB_OFFLINE", "1")
import torch  # noqa: E402

HERE = Path(__file__).resolve().parent
KERNELS = HERE.parents[1]
ROOT = HERE.parents[3]
sys.path.insert(0, str(KERNELS / "quantize"))

_spec = importlib.util.spec_from_file_location("qz_check_policy", KERNELS / "quantize" / "check_policy.py")
CQ = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(CQ)
qe = CQ.qe  # qz_emul: the quantizer datapath (bit-exact with quant_int16.h)
ACP = CQ.ACP

CUR = dict(lin=None, site=None)
AMX = dict(on=False, dump=None, dumped=set(), rows=512)
STATS: dict = {}


def fused_parts(name: str | None, k: int) -> int | None:
    """Parts of the fused consumer `name` (None: not fused)."""
    if name is None:
        return None
    if "vision_model" in name and name.endswith("self_attn.out_proj"):
        return k // 64
    if name.endswith("self_attn.o_proj") and ("text_model" in name or "lm_expert" in name):
        return k // 64
    if name.endswith("action_in_proj"):
        return 1
    if "lm_expert" in name and name.endswith("self_attn.v_proj") and k == 320:  # cross layers: input = the LM's V
        return 1
    return None


_orig_kq = CQ.kernel_quant


def kernel_quant_amax(x: torch.Tensor, dim: int = -1, shift: int = 0):
    parts = None
    if AMX["on"]:
        if dim == -1 and shift == 0 and CUR["lin"] is not None:
            parts = fused_parts(CUR["lin"], x.shape[-1])
        elif shift == -3 and CUR["site"] == "vision" and x.shape[-1] == 64:
            parts = 2  # the qkv GEMM's two 32-column groups of a head
    if parts is None:
        return _orig_kq(x, dim, shift)
    x = x.to(torch.float32)
    xm = x.movedim(dim, -1)
    shp = xm.shape
    x2 = xm.reshape(-1, shp[-1]).contiguous()
    n, k = x2.shape
    xb = qe.f32_bits(x2)
    a_parts = (xb & 0x7FFFFFFF).view(n, parts, k // parts).amax(-1)  # what the producer's store writes
    a = a_parts.amax(-1)  # what the consumer's loader takes
    sb, big_s, r, t, b = qe.row_scale(a)
    q = qe.quant_elems(xb, big_s, r, t, b).to(torch.int16)
    zero = a == 0
    sbs = sb + (shift << 23)
    stored = torch.where(zero, torch.ones_like(qe.bits_f32(sb)), qe.bits_f32(sbs))
    # against the unfused path on the same rows
    q0, s0, _, _, _ = _orig_kq(x, dim, shift)
    key = (CUR["site"] or "") + " Q" if shift == -3 else CUR["lin"].split(".layers.")[0].split(".")[-1] + " " + CUR[
        "lin"
    ].split(".")[-1]
    st = STATS.setdefault(key, dict(calls=0, rows=0, values=0, parts=parts, q_mismatch=0, s_mismatch=0))
    st["calls"] += 1
    st["rows"] += n
    st["values"] += n * k
    st["q_mismatch"] += int((q != q0).sum())
    st["s_mismatch"] += int((qe.f32_bits(stored) != qe.f32_bits(s0)).sum())
    if AMX["dump"] is not None and CUR["lin"] is not None and shift == 0 and CUR["lin"] not in AMX["dumped"]:
        AMX["dumped"].add(CUR["lin"])
        m = min(n, AMX["rows"])
        nm = CUR["lin"].encode()
        AMX["dump"].write(b"AMX1" + struct.pack("<III", m, k, len(nm)) + nm + x2[:m].numpy().tobytes())
    return q, stored, x2, zero, shp


CQ.kernel_quant = kernel_quant_amax
_orig_call = CQ.Patch.__call__


def patch_call(self, x):
    CUR["lin"] = self.name
    try:
        return _orig_call(self, x)
    finally:
        CUR["lin"] = None


CQ.Patch.__call__ = patch_call
_orig_ra = ACP.run_attention


def run_attention(site, *a, **kw):
    CUR["site"] = site
    try:
        return _orig_ra(site, *a, **kw)
    finally:
        CUR["site"] = None


ACP.run_attention = run_attention


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", type=Path, default=CQ.CKPT)
    ap.add_argument("--frames", type=Path, default=CQ.FRAMES)
    ap.add_argument("--json", type=Path, default=None)
    ap.add_argument("--dump", type=Path, default=None)
    args = ap.parse_args()
    torch.set_num_threads(max(1, (os.cpu_count() or 4) // 2))
    from lerobot.configs.policies import PreTrainedConfig
    from lerobot.policies.smolvla.modeling_smolvla import SmolVLAPolicy

    t0 = time.perf_counter()
    cfg = PreTrainedConfig.from_pretrained(str(args.ckpt))
    vlm = CQ.local_vlm(cfg.vlm_model_name)
    if vlm:
        cfg.vlm_model_name = vlm
    policy = SmolVLAPolicy.from_pretrained(str(args.ckpt), config=cfg).to("cpu").eval().float()
    n_lin, n_att = CQ.install(policy)
    std = CQ.action_std(args.ckpt)
    print(f"loaded {args.ckpt.name} in {time.perf_counter() - t0:.1f} s: {n_lin} nn.Linear patched", flush=True)
    frames = [torch.load(f, weights_only=False) for f in sorted(args.frames.glob("frame_*.pt"))]
    out = dict(ckpt=str(args.ckpt), gate=0.05, frames=[])
    for fi, fr in enumerate(frames):
        ref = fr["ref_chunk_raw"].float()
        res = dict(frame=int(fr["frame"]))
        chunks = {}
        for m in ("fp32", "c_full", "c_full_amax"):
            CQ.set_mode("c_full" if m == "c_full_amax" else m, check=False)
            AMX["on"] = m == "c_full_amax"
            AMX["dump"] = open(args.dump, "ab" if fi else "wb") if (args.dump and m == "c_full_amax" and fi == 0) else None
            t1 = time.perf_counter()
            c = CQ.run(policy, fr)
            if AMX["dump"] is not None:
                AMX["dump"].close()
                AMX["dump"] = None
            chunks[m] = c
            err = (c - ref).abs()
            res[m] = dict(
                max_abs_err=float(err.max()),
                mean_abs_err=float(err.mean()),
                max_abs_err_deg=float((err * std).max()) if std is not None else None,
                seconds=round(time.perf_counter() - t1, 1),
            )
            print(
                f"frame {res['frame']:5d} {m:12s} max|err| {res[m]['max_abs_err']:.6f} "
                f"({res[m]['max_abs_err_deg'] or 0:.4f} deg) mean {res[m]['mean_abs_err']:.2e} [{res[m]['seconds']} s]",
                flush=True,
            )
        res["amax_bitwise_equal_c_full"] = bool(torch.equal(chunks["c_full"], chunks["c_full_amax"]))
        res["amax_max_abs_vs_c_full"] = float((chunks["c_full"] - chunks["c_full_amax"]).abs().max())
        print(
            f"frame {res['frame']:5d} c_full_amax vs c_full: bitwise equal {res['amax_bitwise_equal_c_full']} "
            f"(max |diff| {res['amax_max_abs_vs_c_full']:.3g})",
            flush=True,
        )
        out["frames"].append(res)
    out["fused_calls"] = STATS
    for k, v in STATS.items():
        print(
            f"{k}: {v['calls']} calls, {v['rows']} rows, {v['values']} values, {v['parts']} parts: "
            f"{v['q_mismatch']} q / {v['s_mismatch']} stored-scale mismatches against the unfused quantizer"
        )
    out["dumped"] = sorted(AMX["dumped"])
    if args.json:
        args.json.write_text(json.dumps(out, indent=1))


if __name__ == "__main__":
    main()
