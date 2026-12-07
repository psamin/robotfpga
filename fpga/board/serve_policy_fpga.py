"""LeRobot policy server on the KR260 with the linear layers on the FPGA.

The laptop runs the arm and cameras exactly as with the cluster (robot/toolkit/policy.sh, BOARD=...); this
replaces the cluster's policy server. After LeRobot loads the policy, every nn.Linear is swapped for
runtime.FpgaLinear: its weights go to DDR and each call runs on the FPGA, driven from this process
(--engine xrt, default) or through engine_server.py (--engine socket, FP32 only). --arith int16 drives the
int16 bitstream (float_tp?_int16.bit: int16 weights per output row, activations quantized per token on the
ARM, FP32 results). The rest of SmolVLA (attention, norms, convolution, ...) runs in FP32 on the ARM;
SigLIP's tanh-GELU uses its sigmoid form (same function, 3x faster on this CPU; --no-fast-gelu keeps
torch's kernel). The 21 layers the checkpoint stores in FP32 (state/action projections, action-time MLP,
the expert's cross-attention k/v) stay FP32 on the ARM (--no-keep-fp32: on the engine too, the board's
0.0043). Linear layers that take the same input (q/k/v, gate/up) share one engine call and the expert's
cross-attention k/v projections of the fixed prefix cache are computed once per chunk (runtime.fpga_linears
fuse/memo: same numbers; --no-fuse / --no-memo switch them off).
Listens on 127.0.0.1 only: LeRobot's gRPC transport uses pickle, so reach it through an SSH tunnel.

    # board, once (PYNQ's Python): load the bitstream
    sudo /usr/local/share/pynq-venv/bin/python3 fpga/board/load_overlay.py --bit float.bit --clock-mhz 250
    # board (LeRobot venv, Python 3.12, root: the engine maps CMA buffers and the IP registers itself)
    sudo env HF_HOME=... HF_HUB_OFFLINE=1 <venv>/bin/python fpga/board/serve_policy_fpga.py --port 8080
    # check first, without the arm: load the checkpoint as the server does, replay the release's batches
    python fpga/board/serve_policy_fpga.py --selftest <checkpoint dir> --batches <dir of frame_*.pt>
    # the same without a board (host C core; --mock ip runs the board's buffer/register code path too)
    python fpga/board/serve_policy_fpga.py --mock layout [--arith int16] --selftest <ckpt dir> --batches <dir>

--path list: the whole chunk as one command list (fpga/board/cmdlist.py, fpga/kernels/CONTRACT.md): every
weight packed at load (the 21 FP32-stored layers on the engine too; --arm-fp32 puts them back on the ARM),
one IP start per chunk, the language trim (12 real tokens) and LM layer 15's skip built into the list.
predict_action_chunk becomes re-entrant (each call its own tensors and arena, not the policy's shared
_queues); --inflight 2 lets LeRobot's server hold two observations and run two GetActions at once (two
arenas). Needs the list-mode float_top loaded (load_overlay.py); the list runtime sets the PL clock itself
(--clock-mhz, default 250 MHz on this path, 0 = as loaded) and logs the frequency read back. --selftest with
--mock emu runs the same list
on the laptop with the kernels' bit-exact emulators and checks two-in-flight chunks against one-at-a-time
chunks bit for bit:
    python fpga/board/serve_policy_fpga.py --path list --mock emu --selftest <ckpt dir> --batches <dir>
--lang-trim / --skip-dead-layer: the same two exact levers for the per-call path (off by default).
--schedule jit (list path, --inflight >= 2): server-side just-in-time pipelining (fpga/board/jit_schedule.py):
only the newest observation is kept, it is taken when the FPGA is about to free (its ARM pre-processing then
ends as the running list ends), chunk n's post-processing overlaps chunk n+1's list, and finished chunks wait
for the client's GetActions. Same chunks (LeRobot's _predict_action_chunk of one observation), same labels;
one list on the engine at a time. Default --schedule pop: LeRobot's own GetActions, unchanged.
    python fpga/board/serve_policy_fpga.py --path list --inflight 2 --schedule jit --port 8080
--fast-host (fpga/board/fast_host.py): less ARM host time per chunk with bit-identical actions: the
postprocessor once per chunk, the patch quantizer in torch, the same-size camera "resize" as the plain
transpose it is, and (only for a client started with laptop_client.ps1 -FastHost, which says so in its
policy instructions) a compact reply that the client turns back into LeRobot's 50 TimedAction. With
--selftest it also checks all of that and replays the frames again with the torch quantizer (bit-equal
chunks). Default off: LeRobot's code as is.
--obs-socket PORT / --grpc-options PRESET (fast_host.py section T, build/brief/ovh/README.md): transport only.
The first takes the observations' bytes on a second localhost port (forward it through the tunnel too) and
hands them to the installed SendObservations as gRPC would; the second adds options to LeRobot's grpc.server.
--switch-interval-ms X: sys.setswitchinterval (how soon a GIL waiter such as the receive gets the GIL).
--obs-shm PORT (fpga/board/obs_handoff.py, build/brief/l19/handoff.md): a client on this machine hands its
observations over through a shared-memory file (one copy per observation instead of four), same bytes into the
installed SendObservations; a small localhost control port carries slot numbers. Default off.
--fast-pre (with --fast-host; fpga/board/lazy_obs.py section P): less pre-processing per chunk with the same
bytes in the arena (camera frames copied once + one-pass float conversion, tokenizer and language rows
cached, one-copy im2col, quantizer in place); --selftest checks it and replays the frames again with it.
--spec-pre jit|eager (with --fast-pre --lazy-obs --schedule jit; lazy_obs.py section S): the newest
observation is pre-processed in a background thread before the jit takes it; the take is unchanged and the
job finds its pre-processing ready (or waits for the rest of it). build/brief/ovh/profile_pre.py times it.
--split-start K (list path, with --fast-host --fast-pre; fpga/board/split_start.py, build/brief/l10/split_start.md):
the job writes camera 1's patch rows and starts the split-camera list (patch + vision layers 0..K-1 per camera,
a yield before camera 2's records), then pre-processes camera 2 / runs the preprocessor / writes the rest while
camera 1's records run; the list resumes at the yield. Same arena bytes, same chunks; --selftest checks it.
--keep-policy (list path; fpga/board/keep_policy.py, build/brief/l11/reconnect.md): SendPolicyInstructions one
at a time (a second client's waits, never a second load in parallel), and a reconnect with the same policy
instructions and unchanged checkpoint files keeps the loaded policy and command list (per-episode state reset
as a fresh load would; same chunks) instead of reloading for minutes. Every load or keep ends with one
"POLICY READY: ..." line: the server can serve from then on.
--copy-cuts PIECES (with --fast-host --fast-pre; fpga/board/lean_pre.py): fewer copies and fresh allocations of the
camera frames and their intermediate tensors (pooled buffers, pad + x2-1 in one buffer, row amax without a |x| temporary, the
observation socket's payload into a reused buffer); the same arena bytes. --selftest replays the frames with it.
"""

import argparse
import json
import os
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from fpga.board.runtime import (  # noqa: E402
    Engine,
    RemoteEngine,
    fast_tanh_gelu,
    fpga_linears,
    overlap_image_embedding,
    skip_dead_lm_layer,
    trim_language,
)

FAST_GELU = True
OVERLAP = True
FUSE = True  # q/k/v and gate/up of one input: one engine call (runtime.fusion_groups)
MEMO = True  # expert cross-attention k/v of the prefix cache: computed once per chunk (runtime.memo_modules)
KEEP_FP32 = True  # the checkpoint's FP32 layers stay FP32 on the ARM (runtime.fp32_stored_linears)
LANG_TRIM = False  # per-call path: real language tokens only (runtime.trim_language; exact)
SKIP_DEAD = False  # per-call path: LM layer 15's unread work skipped (runtime.skip_dead_lm_layer; bit-exact)
LIST = None  # --path list: the cmdlist.ListRuntime keyword arguments
_RT = None  # the current ListRuntime (one per loaded policy)


def checkpoint_file(name_or_path: str):
    """The checkpoint directory, or its model.safetensors from the local Hugging Face cache (offline)."""
    if os.path.isdir(name_or_path):
        return Path(name_or_path)
    try:
        from huggingface_hub import hf_hub_download

        return Path(hf_hub_download(name_or_path, "model.safetensors", local_files_only=True))
    except Exception as e:  # noqa: BLE001 - fpga_linears warns and keeps nothing
        print(f"checkpoint {name_or_path!r} not found locally ({type(e).__name__})", flush=True)
        return None


def to_fpga(policy, eng, checkpoint):
    """Swap the linears (packing from the stored BF16, then freeing them), then FP32 for the rest."""
    if LIST is not None:
        return to_list(policy)
    t0 = time.perf_counter()
    skipped = skip_dead_lm_layer(policy) if SKIP_DEAD else []
    if LANG_TRIM:
        trim_language(policy)
    info = {}
    n = fpga_linears(policy, eng, fuse=FUSE, memo=MEMO, keep_fp32=KEEP_FP32, checkpoint=checkpoint, info=info)
    policy.float()
    g = fast_tanh_gelu(policy) if FAST_GELU else 0
    if OVERLAP:
        overlap_image_embedding(policy, eng)
    left = sum(p.numel() for p in policy.parameters())
    print(
        f"{n} linear layers on the FPGA ({eng.arith}, {info['engine_layers']} engine layers) in"
        f" {time.perf_counter() - t0:.1f} s; {len(info['kept_fp32'])} FP32 layers on the ARM; {left:,} params"
        f" left on the ARM; {g} tanh-GELU modules on the sigmoid form; images"
        f" {'overlapped' if OVERLAP else 'sequential'}; fused calls {'on' if FUSE else 'off'}, k/v memo"
        f" {'on' if MEMO else 'off'}; language trim {'on' if LANG_TRIM else 'off'}; layer-15 dead work"
        f" {'skipped' if skipped else 'kept'}",
        flush=True,
    )
    return policy


def to_list(policy):
    """--path list: pack, place and validate the chunk's command list; predict_action_chunk runs it."""
    from fpga.board.cmdlist import ListRuntime, install

    global _RT
    if _RT is not None:  # a client reconnected: LeRobot loaded the policy again; free the old buffers first
        if not _RT.close():  # still running at its deadline: its buffers are kept, do not place a second set
            raise RuntimeError("the previous command list did not stop in time; restart the policy server")
        _RT = None
    t0 = time.perf_counter()
    rt = _RT = ListRuntime(policy, **LIST)
    install(policy, rt)
    print(f"command list ready in {time.perf_counter() - t0:.1f} s", flush=True)
    return policy


CLOCK_FAST_TOL = 0.003  # cycles / wall above the register clock by more than this: the PL runs faster than set
CLOCK_SLOW_TOL = 0.015  # below it by more than this: inconclusive (overhead, or a counter not counting 1/clock)


def clock_check(policy) -> dict:
    """The PL clock measured on ONE list start: the status block's cycle counter of the last replayed chunk's
    start (word 2: clocks from the start of the sequencer's region to the end of its walk, seq_core.h) against
    that same start's wall time (ListIp.run: register writes to ap_done seen, 200 us polls). cycles / wall is a
    lower bound on the true clock; with one ~0.7 s start the wall-time overhead is < 0.3 %. "faster" (above the
    registers' clock by > CLOCK_FAST_TOL) is impossible unless the PL runs faster than its registers say: the
    selftest FAILS. "inconclusive" (below by > CLOCK_SLOW_TOL) proves nothing either way."""
    from fpga.board.cmdlist import last_timings

    t = last_timings(policy)
    st = t.get("status") or {}
    rt = policy._fpga_list_runtime
    reg = rt.clock_mhz
    out = {"mhz_registers": reg, "list_starts": st.get("list_starts"), "cycles": st.get("cycles"),
           "wall_s": t.get("fpga"), "mhz_measured": None, "ok": True}  # fmt: skip
    if reg is None:
        return out | {"verdict": "not measured (mock backend)"}
    if out["list_starts"] != 1 or not out["cycles"] or not out["wall_s"]:
        return out | {"verdict": "not measurable (needs one start per chunk: no --arm-fp32; cycles > 0)"}
    f = out["cycles"] / out["wall_s"] / 1e6
    out["mhz_measured"] = round(f, 3)
    out["ratio"] = round(f / reg, 5)
    if f > reg * (1 + CLOCK_FAST_TOL):
        return out | {"ok": False, "verdict": "FASTER than the clock registers say: stop, park the clock"}
    if f < reg * (1 - CLOCK_SLOW_TOL):
        return out | {"verdict": "inconclusive (measured below the registers by more than 1.5 %)"}
    return out | {"verdict": "consistent"}


def selftest_list(args):
    import torch
    from lerobot.policies.smolvla.modeling_smolvla import SmolVLAPolicy

    from fpga.board.cmdlist import check_inflight, replay

    torch.set_num_threads(args.threads)
    policy = to_fpga(SmolVLAPolicy.from_pretrained(args.selftest).to("cpu").eval(), None, None)
    files = sorted(Path(args.batches).glob("frame_*.pt"))
    if not files:
        sys.exit(f"no frame_*.pt in {args.batches}")
    frames = [torch.load(f, weights_only=False) for f in files]
    rows = replay(policy, frames)
    clk = clock_check(policy)  # right after replay: this thread's timings are the last frame's own start
    print(json.dumps({"clock_check": clk}), flush=True)
    worst = max(r["max_abs_diff_normalized"] for r in rows)
    k = max(2, args.inflight)
    inf = check_inflight(policy, frames, [r["_chunk"] for r in rows], k)
    print(json.dumps({"inflight_check": inf}), flush=True)
    ok = worst < 0.05 and inf["ok"] and clk["ok"]
    jit_msg = ""
    if getattr(args, "fast_host", False):  # the same frames again with --fast-host's patch quantizer
        from fpga.board import cmdlist as CL
        from fpga.board.fast_host import fast_host_check, patch_server

        fc = fast_host_check()
        patch_server(None, CL, reply=False)
        rows2 = replay(policy, frames, verbose=False)
        fc["list_chunks_bit_equal"] = [bool(torch.equal(a["_chunk"], b["_chunk"])) for a, b in zip(rows, rows2)]
        fc["ok"] = fc["ok"] and all(fc["list_chunks_bit_equal"])
        print(json.dumps({"fast_host_check": fc}), flush=True)
        ok = ok and fc["ok"]
        jit_msg += f"; --fast-host bit-equal: {fc['ok']}"
        if getattr(args, "fast_pre", False):  # and again with --fast-pre's list inputs (lazy_obs.py P)
            from fpga.board.lazy_obs import fast_pre_check, patch_pre

            pc = fast_pre_check()
            pc["installed"] = patch_pre(None, CL)
            rows3 = replay(policy, frames, verbose=False)
            pc["list_chunks_bit_equal"] = [bool(torch.equal(a["_chunk"], b["_chunk"])) for a, b in zip(rows, rows3)]
            pc["ok"] = pc["ok"] and all(pc["list_chunks_bit_equal"])
            print(json.dumps({"fast_pre_check": pc}), flush=True)
            ok = ok and pc["ok"]
            jit_msg += f"; --fast-pre bit-equal: {pc['ok']}"
            cuts = getattr(args, "copy_cuts_pieces", ())
            if cuts:  # and again with --copy-cuts (lean_pre.py: pooled buffers, fewer copies; same bytes)
                from fpga.board import lean_pre as LP

                cc = {"installed": LP.install_server(cuts, None, lazy_obs_on=True), "policy": LP.install_policy(policy)}
                if "malloc" in cuts:
                    cc["malloc"] = LP.malloc_mode("serve")
                rows4 = replay(policy, frames, verbose=False)
                rows5 = replay(policy, frames, verbose=False)  # the pools' buffers reused (second pass)
                cc["list_chunks_bit_equal"] = [bool(torch.equal(a["_chunk"], b["_chunk"]) and torch.equal(a["_chunk"], c["_chunk"]))
                                               for a, b, c in zip(rows, rows4, rows5)]  # fmt: skip
                cc["pools"] = LP.stats_line()
                cc["ok"] = all(cc["list_chunks_bit_equal"]) and not any("not installed" in x for x in cc["installed"])
                cc["ok"] = cc["ok"] and "not installed" not in cc["policy"]
                print(json.dumps({"copy_cuts_check": cc}), flush=True)
                ok = ok and cc["ok"]
                jit_msg += f"; --copy-cuts bit-equal: {cc['ok']}"
    if getattr(args, "schedule", "pop") == "jit":
        from fpga.board.jit_schedule import jit_check

        jc = jit_check(policy, frames, [r["_chunk"] for r in rows], args.inflight)
        print(json.dumps({"jit_check": jc}), flush=True)
        ok = ok and jc["ok"]
        jit_msg += f"; jit schedule bit-equal, one list at a time: {jc['ok']}"
    if getattr(args, "split_start", 0):  # split_start.py: the split list's chunks against the default list's
        from fpga.board.split_start import split_check

        sc = split_check(policy, frames, [r["_chunk"] for r in rows])
        print(json.dumps({"split_check": sc}), flush=True)
        ok = ok and sc["ok"]
        jit_msg += f"; --split-start {args.split_start} bit-equal (split / stall / redo / after a failure): {sc['ok']}"
    print(
        f"{'PASS' if ok else 'FAIL'}: max |chunk - PyTorch FP32 reference| = {worst:.4g} (normalized units);"
        f" {k} in flight bit-equal to one at a time: {inf['ok']}{jit_msg}; PL clock on one start:"
        f" {clk['verdict']} ({clk['mhz_measured']} MHz measured, {clk['mhz_registers']} MHz registers)"
    )
    policy._fpga_list_runtime.close()
    sys.exit(0 if ok else 1)


def selftest(args, eng):
    import torch
    from lerobot.policies.smolvla.modeling_smolvla import SmolVLAPolicy

    torch.set_num_threads(args.threads)
    policy = to_fpga(
        SmolVLAPolicy.from_pretrained(args.selftest).to("cpu").eval(), eng, checkpoint_file(args.selftest)
    )
    worst = 0.0
    files = sorted(Path(args.batches).glob("frame_*.pt"))
    if not files:
        sys.exit(f"no frame_*.pt in {args.batches}")
    for f in files:
        d = torch.load(f, weights_only=False)
        policy.reset()
        eng.calls, eng.runs, eng.fpga_s = 0, 0, 0.0
        eng.t = dict.fromkeys(getattr(eng, "t", {}), 0.0)
        t0 = time.perf_counter()
        with torch.no_grad():
            chunk = policy.predict_action_chunk(d["batch"], noise=d["noise"])
        wall = time.perf_counter() - t0
        diff = float((chunk.float() - d["ref_chunk_raw"].float()).abs().max())
        worst = max(worst, diff)
        row = {
            "frame": d["frame"],
            "arith": eng.arith,
            "max_abs_diff_normalized": diff,
            "seconds_per_chunk": round(wall, 2),
            "fpga_and_transfer_s": round(eng.fpga_s, 2),
            "engine_calls": eng.calls,
            "engine_runs": eng.runs,
        }
        if eng.t:
            row["arm_s"] = {k: round(v, 3) for k, v in eng.t.items()}
        print(json.dumps(row), flush=True)
    # FP32 engine, all linears on it: 0.0043 on -9604 frame 0 (the board, job 10083); with the FP32 layers
    # on the ARM 3e-6 (laptop C model); int16 engine: 1.2e-3 on -12392 frame 0 (laptop C model)
    ok = worst < 0.05
    print(
        f"{'PASS' if ok else 'FAIL'}: max |chunk - PyTorch FP32 reference| = {worst:.4f} (normalized units)"
    )
    sys.exit(0 if ok else 1)


def _pre_bytes(server, ps, seed: int = 0) -> list[bytes]:
    """The server's pre-processing (LeRobot's raw_observation_to_observation + preprocessor + the policy's
    prepare_images / prepare_state) of a synthetic observation with the client's feature shapes."""
    import numpy as np
    import torch

    rng = np.random.default_rng(seed)
    raw = {"task": "thread-count check"}
    for key, f in server.lerobot_features.items():
        if f.get("dtype") in ("image", "video"):
            raw[key.split(".")[-1]] = rng.integers(0, 256, tuple(f["shape"]), dtype=np.uint8)
        else:
            for name in f.get("names") or []:
                raw[name] = float(rng.normal() * 30)
    obs = ps.raw_observation_to_observation(raw, server.lerobot_features, server.policy_image_features)
    with torch.no_grad():
        b = server.preprocessor(obs)
        imgs, _ = server.policy.prepare_images(b)
        state = server.policy.prepare_state(b)
    return [t.contiguous().numpy().tobytes() for t in (*imgs, state)]


def pick_threads(server, ps, default: int, want: int) -> tuple[int, str]:
    """want if the pre-processing is byte-identical at want and at torch's default count, else default."""
    import torch

    if want == default:
        return want, "torch's default"
    try:
        out = {}
        for n in (default, want):
            torch.set_num_threads(n)
            out[n] = [_pre_bytes(server, ps, s) for s in (0, 1)]
        if out[default] == out[want]:
            return want, f"--threads; pre-processing byte-identical to torch's default {default}"
        return default, f"torch's default: pre-processing at --threads {want} differs from it, kept"
    except Exception as e:  # noqa: BLE001 - unknown features layout: never risk the values
        return default, f"torch's default: check failed ({type(e).__name__}: {e})"
    finally:
        torch.set_num_threads(default)


def serve(args, eng):
    import torch
    from lerobot.async_inference import policy_server as ps

    # --threads was never applied here (only the selftests call torch.set_num_threads), so the server ran
    # torch's default (one intra-op thread per core: 4 on the A53s) while arm_cost.md's pre of 36 ms was
    # measured at 3, and the 4 OpenMP threads of pre/post share every core with sshd (the tunnel), the gRPC
    # receive and the engine poll thread. NOT value-neutral by itself: torch's bilinear F.interpolate
    # (LeRobot's resize_with_pad in prepare_images) is not bit-identical across thread counts (laptop torch
    # 2.11 x86: 1 thread differs from 2/3/4 by up to 1.8e-7). Stock LeRobot's server runs torch's default
    # count, so the requested count is used only if the policy's own pre-processing gives the same bytes at
    # both counts (checked once per policy load on synthetic frames of the client's camera shapes).
    default_threads = torch.get_num_threads()
    if getattr(args, "fast_host", False):  # before the wrappers below capture LeRobot's methods
        from fpga.board.fast_host import patch_server

        cl = None
        if LIST is not None:
            from fpga.board import cmdlist as cl
        print(f"--fast-host: {', '.join(patch_server(ps, cl))}", flush=True)
    fast_pre, spec_mode = getattr(args, "fast_pre", False), getattr(args, "spec_pre", None)
    if fast_pre:  # lazy_obs.py section P (after --fast-host: it builds on its resize and patch quantizer)
        if not getattr(args, "fast_host", False):
            sys.exit("--fast-pre needs --fast-host")
        from fpga.board.lazy_obs import patch_pre

        cl = None
        if LIST is not None:
            from fpga.board import cmdlist as cl
        print(f"--fast-pre: {', '.join(patch_pre(ps, cl))}", flush=True)
    cuts = getattr(args, "copy_cuts_pieces", ())
    if cuts:  # fpga/board/lean_pre.py, after --fast-pre (it swaps the lazy_obs functions P1 / P4 / --spec-pre call)
        from fpga.board import lean_pre as LP

        print(f"--copy-cuts: {'; '.join(LP.install_server(cuts, ps, lazy_obs_on=getattr(args, 'lazy_obs', False)))}",
              flush=True)  # fmt: skip
        if getattr(args, "copy_cuts_toggle", None):  # in-process A/B: on while the file exists
            LP.start_toggle(args.copy_cuts_toggle, args.copy_cuts_toggle + ".toggles.log")
    if spec_mode and not (fast_pre and getattr(args, "lazy_obs", False) and LIST is not None):
        sys.exit("--spec-pre needs --fast-pre (with --fast-host), --lazy-obs, --schedule jit and --path list")
    split_k = getattr(args, "split_start", 0)
    if split_k:  # fpga/board/split_start.py: after --fast-host / --fast-pre (it wraps their functions)
        if not (fast_pre and LIST is not None):
            sys.exit("--split-start needs --path list, --fast-host and --fast-pre")
        from fpga.board.split_start import patch_server_split

        print(f"--split-start {split_k}: {', '.join(patch_server_split(ps))}", flush=True)
    original = ps.PolicyServer.SendPolicyInstructions
    jit = getattr(args, "schedule", "pop") == "jit"
    split = cpu_split(getattr(args, "cpu_split", None))
    if split and not jit:
        sys.exit("--cpu-split needs --schedule jit (its job threads carry the torch work)")

    keep = None
    if getattr(args, "keep_policy", False):  # one load at a time; the same instructions again: no reload
        from fpga.board.keep_policy import KeepPolicy

        keep = ps.PolicyServer._fpga_keep_policy = KeepPolicy(ps, lambda: _RT, wait_s=args.keep_policy_wait_s)

    def instructions_on_fpga(self, request, context):
        if keep is not None:  # fpga/board/keep_policy.py: the lock, then load_policy (kept or loaded)
            return keep.handle(self, request, context, load_policy)
        return load_policy(self, request, context, False)

    def load_policy(self, request, context, kept):
        import pickle
        import types

        t_load = time.perf_counter()
        specs = pickle.loads(request.data)  # nosec  (localhost-only server, same trust as LeRobot's)
        specs.device = "cpu"  # the board has no GPU, whatever the client asked for
        old_spec = getattr(self, "_fpga_spec", None)
        if old_spec is not None:  # --spec-pre: not on a half-replaced policy / preprocessor during the load
            old_spec.stop()
        if kept:  # --keep-policy, same instructions: the loaded policy, per-episode state as after a load
            from fpga.board.keep_policy import reset_kept

            out = reset_kept(self, specs, _RT, ps)
        else:
            if split:  # the load (and the engine thread it starts) on every core; this gRPC thread back after
                os.sched_setaffinity(0, split["all"])
            if "malloc" in cuts:  # lean_pre L7: a reload with glibc's initial thresholds (its memory goes back)
                print(LP.malloc_mode("load"), flush=True)
            try:
                out = original(self, types.SimpleNamespace(data=pickle.dumps(specs)), context)
                to_fpga(self.policy, eng, checkpoint_file(specs.pretrained_name_or_path))
            finally:
                if split:
                    os.sched_setaffinity(0, split["io"])
        if fast_pre:  # P2 on the preprocessor LeRobot just built (pick_threads below runs it, cached)
            from fpga.board.lazy_obs import cache_tokenizer

            print(f"--fast-pre: tokenizer cached on {cache_tokenizer(self.preprocessor)} step(s)", flush=True)
        if cuts:  # lean_pre L3 on the policy just loaded (before --spec-pre / --split-start hook prepare_images)
            print(f"--copy-cuts: {LP.install_policy(self.policy)}", flush=True)
        n, why = pick_threads(self, ps, default_threads, args.threads)
        torch.set_num_threads(n)  # global: every new thread (each jit job) picks it up at its first op
        print(f"torch intra-op threads: {n} ({why})", flush=True)
        if jit:  # the new list runtime's engine events drive the scheduler
            from fpga.board.jit_schedule import attach_runtime

            attach_runtime(self, _RT)
        if spec_mode:  # lazy_obs.py section S: a new speculator for this policy (the previous one stopped)
            from fpga.board.lazy_obs import install_spec_pre

            install_spec_pre(
                self,
                _RT,
                mode=spec_mode,
                guard_s=args.spec_guard_ms / 1e3,
                thread_init=(lambda: os.sched_setaffinity(0, split["torch"])) if split else None,
                nthreads=n,
            )
            print(f"--spec-pre {spec_mode}: speculator started (guard {args.spec_guard_ms} ms)", flush=True)
        if split_k:  # split_start.py: after --spec-pre's policy hooks (chained in front of them)
            from fpga.board.split_start import install_split_start

            log = getattr(self, "logger", None)
            sp = install_split_start(self, _RT, log=log.info if log else None)
            spec = getattr(self, "_fpga_spec", None)
            if sp is not None and spec is not None:  # only a finished speculation is used; else the job splits
                spec.hits_only = True
        if "malloc" in cuts:  # lean_pre L7: give the load's freed memory back, then keep the chunks' blocks
            print(LP.malloc_mode("serve"), flush=True)
        print(
            f"POLICY READY: {specs.pretrained_name_or_path} ({specs.actions_per_chunk} actions per chunk)"
            f" {'kept, no reload' if kept else 'loaded'} in {time.perf_counter() - t_load:.1f} s; torch"
            f" threads {n}; reply {'compact' if getattr(self, '_fpga_fast_reply', False) else 'LeRobot format'}",
            flush=True,
        )
        return out

    ps.PolicyServer.SendPolicyInstructions = instructions_on_fpga
    if jit:
        if LIST is None or args.inflight < 2:
            sys.exit("--schedule jit needs --path list and --inflight >= 2 (<= --arenas)")
        from fpga.board.jit_schedule import DEFAULT_FPGA_S, patch_policy_server_jit

        clk = (LIST or {}).get("clock_mhz") or 250.0
        patch_policy_server_jit(
            ps,
            args.inflight,
            fpga_s=args.jit_fpga_s if args.jit_fpga_s else DEFAULT_FPGA_S * 250.0 / clk,
            margin_s=args.jit_margin_ms / 1e3,
            stale_s=args.jit_stale_ms / 1e3,
            stale_wait_s=args.jit_stale_wait_ms / 1e3,
            thread_init=(lambda: os.sched_setaffinity(0, split["torch"])) if split else None,
        )
        if args.lazy_obs:  # after the jit patch: its _enqueue_observation reads only must_go and the timestep
            from fpga.board.lazy_obs import patch_send_observations

            patch_send_observations(ps)
    elif args.lazy_obs:
        sys.exit("--lazy-obs needs --schedule jit (LeRobot's own queue unpickles in SendObservations)")
    elif args.inflight > 1:
        if LIST is None:
            sys.exit("--inflight > 1 needs --path list (the per-call path shares the policy's queues)")
        from fpga.board.cmdlist import patch_policy_server

        patch_policy_server(ps, args.inflight)
    transport = []
    if getattr(args, "grpc_options", None):  # transport settings of LeRobot's grpc.server only
        from fpga.board.fast_host import GRPC_SERVER_PRESETS, grpc_options, patch_server_grpc_options

        try:
            opts = grpc_options(args.grpc_options, GRPC_SERVER_PRESETS)
        except ValueError as e:
            sys.exit(f"--grpc-options: {e}")
        patch_server_grpc_options(ps, opts)
        transport.append(f"gRPC server options {opts}")
    if getattr(args, "obs_socket", 0):  # after every SendObservations patch: it calls the installed one
        if args.obs_socket == args.port:
            sys.exit("--obs-socket needs its own port (not --port)")
        from fpga.board.fast_host import patch_obs_socket_server

        patch_obs_socket_server(ps, args.host, args.obs_socket)
        transport.append(f"observation socket on {args.host}:{args.obs_socket} (into SendObservations)")
    if getattr(args, "obs_shm", 0):  # fpga/board/obs_handoff.py: a local client's shared-memory slots, same bytes
        if args.obs_shm in (args.port, getattr(args, "obs_socket", 0)):
            sys.exit("--obs-shm needs its own port (not --port, not --obs-socket)")
        from fpga.board.obs_handoff import ZERO_COPY_OK, patch_obs_shm_server

        zero_copy = bool(getattr(args, "lazy_obs", False)) and ZERO_COPY_OK
        patch_obs_shm_server(ps, args.host, args.obs_shm, zero_copy=zero_copy)
        transport.append(f"observation shm control port {args.host}:{args.obs_shm} (the slot's bytes into"
                         f" SendObservations, {'no copy' if zero_copy else 'one bytes copy'})")  # fmt: skip
    if getattr(args, "switch_interval_ms", 0):  # thread scheduling only (when a GIL waiter gets the GIL)
        sys.setswitchinterval(args.switch_interval_ms / 1e3)
        transport.append(f"Python switch interval {1e3 * sys.getswitchinterval():.2f} ms")
    sys.argv = [sys.argv[0], f"--host={args.host}", f"--port={args.port}", f"--fps={args.fps}"]
    what = (
        f"the command list ({args.inflight} in flight)" if LIST is not None else f"FPGA linears ({eng.arith})"
    )
    if jit:
        what += ", just-in-time schedule" + (", observations unpickled only when taken" if args.lazy_obs else "")
    if fast_pre:
        what += ", fast pre-processing" + (f", speculative pre-processing ({spec_mode})" if spec_mode else "")
    if split_k:
        what += f", split-camera start (vision layers 0..{split_k - 1} per camera, camera 2 pre-processed meanwhile)"
    if cuts:
        what += f", copy cuts ({','.join(cuts)})"
    what += (
        f"; torch's default {default_threads} intra-op threads (--threads {args.threads} from the policy load"
        " on, if the pre-processing is byte-identical at both counts)"
    )
    if split:  # set last: every thread created from here on (gRPC, the scheduler) starts on the io cores
        os.sched_setaffinity(0, split["io"])
        what += f"; CPUs: torch (jit jobs + their OpenMP teams) {sorted(split['torch'])}, gRPC/receive"
        what += f" {sorted(split['io'])}, engine thread all"
    if keep is not None:
        what += "; --keep-policy (one load at a time, same instructions kept)"
        keep.save_to = getattr(args, "keep_policy_file", None)
        if getattr(args, "preload", False):  # last __init__ wrapper: after the jit's (self._jit) and the socket's
            init_before_preload = ps.PolicyServer.__init__

            def __init__(self, config):  # noqa: N807
                init_before_preload(self, config)
                keep.preload(self, args.keep_policy_file)

            ps.PolicyServer.__init__ = __init__
            what += f", preloading {args.keep_policy_file}"
    if transport:
        what += "; " + "; ".join(transport)
    print(f"SERVING with {what} on {args.host}:{args.port} (localhost only)", flush=True)
    ps.serve()


def cpu_split(spec: str | None) -> dict | None:
    """--cpu-split TORCH/IO, e.g. "1-3/0": CPU sets for the jit job threads (pre/post and the OpenMP team torch
    creates per job thread, which inherits the creating thread's affinity) and for everything else the server
    starts (gRPC C-core and worker threads: the observation receive). Linux only (sched_setaffinity(0) is
    per thread). The tunnel's sshd is another process: pin it to the IO set from a shell on the board, e.g.
    `sudo taskset -apc 0 <pid of the tunnel's sshd>`. Placement only: no value changes."""
    if not spec:
        return None
    if not hasattr(os, "sched_setaffinity"):
        sys.exit("--cpu-split needs Linux (os.sched_setaffinity)")

    def cpus(s):
        out = set()
        for part in s.split(","):
            a, _, b = part.partition("-")
            out |= set(range(int(a), int(b or a) + 1))
        return out

    t, _, i = spec.partition("/")
    every = os.sched_getaffinity(0)
    split = {"torch": cpus(t), "io": cpus(i), "all": every}
    if not split["torch"] or not split["io"] or not (split["torch"] | split["io"]) <= every:
        sys.exit(f"--cpu-split {spec!r}: both sets non-empty and within the CPUs {sorted(every)}")
    return split


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument(
        "--engine",
        choices=["xrt", "socket"],
        default="xrt",
        help="xrt: drive the FPGA from this process (root); socket: through engine_server.py (FP32 only)",
    )
    ap.add_argument(
        "--arith",
        choices=["fp32", "int16"],
        default="fp32",
        help="the loaded bitstream's arithmetic (int16: float_tp?_int16.bit); checked by a probe call",
    )
    ap.add_argument("--socket", default="/tmp/fpga-engine.sock", help="engine_server.py socket")
    ap.add_argument("--no-fast-gelu", action="store_true", help="keep torch's F.gelu(tanh) kernel")
    ap.add_argument("--no-overlap", action="store_true", help="encode the camera images one after the other")
    ap.add_argument(
        "--no-fuse", action="store_true", help="one engine call per nn.Linear (no q/k/v, gate/up fusion)"
    )
    ap.add_argument("--no-memo", action="store_true", help="recompute the expert's prefix k/v at every step")
    ap.add_argument(
        "--no-keep-fp32", action="store_true", help="the checkpoint's FP32 layers on the engine too"
    )
    ap.add_argument(
        "--mock",
        choices=["layout", "ip", "emu"],
        help="selftest without the board: per-call host C core (layout, ip) or the list's emulators (emu)",
    )
    ap.add_argument(
        "--path", choices=["call", "list"], default="call", help="per-call engine or command list"
    )
    ap.add_argument("--inflight", type=int, default=1, help="list path: inferences in flight (server queue)")
    ap.add_argument("--arenas", type=int, default=2, help="list path: arenas (>= --inflight)")
    ap.add_argument(
        "--schedule",
        choices=["pop", "jit"],
        default="pop",
        help="pop: LeRobot's GetActions (oldest queued observation, one inference per call); jit: newest"
        " observation taken just before the FPGA frees, replies held for GetActions (list path,"
        " --inflight >= 2)",
    )
    ap.add_argument(
        "--jit-fpga-s",
        type=float,
        default=0.0,
        help="jit: initial F estimate in s (0: 0.706 x 250 / clock MHz); learned from the engine after a"
        " chunk",
    )
    ap.add_argument(
        "--jit-margin-ms",
        type=float,
        default=4.0,
        help="jit: take the observation this much earlier than the measured pre-processing time needs",
    )
    ap.add_argument(
        "--jit-stale-ms",
        type=float,
        default=0.0,
        help="jit stale guard (0: off; scheduling only, no value changes): at the take time, if the newest"
        " observation was offered more than this long ago (this period's captures have not arrived), wait up"
        " to --jit-stale-wait-ms for a newer one before taking",
    )
    ap.add_argument("--jit-stale-wait-ms", type=float, default=0.0, help="jit stale guard: the longest wait")
    ap.add_argument(
        "--fast-host",
        action="store_true",
        help="less ARM time per chunk, same values (fpga/board/fast_host.py): postprocessor once per chunk,"
        " patch quantizer in torch, same-size resize skipped, compact reply for a client started with"
        " laptop_client.ps1 -FastHost (others get LeRobot's format)",
    )
    ap.add_argument(
        "--lazy-obs",
        action="store_true",
        help="jit: a received observation is kept as its bytes (no BytesIO, no unpickle; timestep, timestamp"
        " and must_go read from the pickle's header) and unpickled only if the scheduler takes it"
        " (fpga/board/lazy_obs.py); the policy gets the same TimedObservation",
    )
    ap.add_argument(
        "--fast-pre",
        action="store_true",
        help="with --fast-host: less ARM pre-processing per chunk, same bytes (fpga/board/lazy_obs.py section"
        " P): camera frames copied once and converted to float in one pass, the task's tokens and language"
        " rows cached, the patch im2col in one copy and the quantizer in place. Default off",
    )
    ap.add_argument(
        "--spec-pre",
        choices=["jit", "eager"],
        default=None,
        help="with --fast-pre --lazy-obs --schedule jit: pre-process the newest observation in a background"
        " thread before the scheduler takes it (lazy_obs.py section S; same functions, same bytes; the take"
        " itself is unchanged). jit: start it --spec-guard-ms before it is needed; eager: every newest"
        " observation at once (more ARM work while the FPGA runs). Default off",
    )
    ap.add_argument(
        "--spec-guard-ms",
        type=float,
        default=10.0,
        help="--spec-pre jit: start the speculation this much earlier than its measured duration needs",
    )
    ap.add_argument(
        "--obs-socket",
        type=int,
        default=0,
        metavar="PORT",
        help="also take observations on this plain TCP port on --host (forward it through the tunnel like"
        " --port): the client's pickled TimedObservation bytes go into the server's own SendObservations as"
        " the one-message stream gRPC would deliver (fast_host.patch_obs_socket; client:"
        " build/brief/ovh/fast_client_ovh.py --obs-socket). gRPC stays for everything else. Default off",
    )
    ap.add_argument(
        "--obs-shm",
        type=int,
        default=0,
        metavar="PORT",
        help="also take observations from a client on THIS machine through shared memory (fpga/board/"
        "obs_handoff.py; client: onboard_client.py --obs-handoff shm): the client writes its pickled"
        " TimedObservation bytes once into a slot of a /dev/shm file it creates and announces the slot on this"
        " localhost control port; the installed SendObservations gets those bytes (--lazy-obs: the slot itself,"
        " unpickled only if the jit takes it; else a bytes copy). --obs-socket and gRPC stay as they are (the"
        " client's fallbacks). Default off",
    )
    ap.add_argument(
        "--grpc-options",
        metavar="PRESET|JSON",
        help="extra options for LeRobot's grpc.server (transport only): a fast_host.GRPC_SERVER_PRESETS name"
        " (win4m, win4m_nobdp, win8m_frame, frame, readchunk, all) or a JSON [[name, value], ...] list."
        " Default: none, as LeRobot",
    )
    ap.add_argument(
        "--switch-interval-ms",
        type=float,
        default=0.0,
        help="sys.setswitchinterval for the server process (Python's default 5 ms): how long a thread waiting"
        " for the GIL (the gRPC / observation-socket receive) waits before the holder (jit pre/post Python)"
        " must hand it over; thread scheduling only, no value changes. Default: Python's",
    )
    ap.add_argument("--arm-fp32", action="store_true", help="list path: the 21 FP32-stored layers on the ARM")
    ap.add_argument("--list-fe", choices=["kernels", "torch"], default="kernels", help="list mock front ends")
    ap.add_argument("--low-ddr", action="store_true", help="list path: refuse buffers above 0x8000_0000")
    ap.add_argument(
        "--coarse-wait",
        action="store_true",
        help="list path, board: the engine thread sleeps through ~97 %% of a chunk's list (from the shortest of"
        " the last 8 runs) before polling ap_done every 200 us; timing only",
    )
    ap.add_argument(
        "--copy-cuts",
        metavar="PIECES",
        default=None,
        help="with --fast-host --fast-pre: fewer copies / fresh allocations of the camera frames and their"
        " intermediate tensors on the ARM, same arena bytes (fpga/board/lean_pre.py): all = recv (observation"
        " socket payload into a pooled buffer; needs --lazy-obs), frames (P1 into pooled tensors), images"
        " (prepare_images: resize into a pooled tensor, pad + x2-1 in one buffer), im2col (pooled), amax (row amax"
        " from max / min reads, no |x| temporary), pack (--spec-pre keeps float rows); malloc (glibc keeps freed blocks after the"
        " policy load) only by name, e.g. all,malloc. --selftest checks the chunks bit for bit. Default off",
    )
    ap.add_argument(
        "--copy-cuts-toggle",
        metavar="FLAGFILE",
        default=None,
        help="with --copy-cuts (A/B in one process, no reload): the cuts are on while FLAGFILE exists and off (the"
        " current code) while it does not; each switch goes to the log and to FLAGFILE.toggles.log in"
        " build/brief/l10/jit_stats.py --toggles format (phases cuts / nocuts). Default: always on",
    )
    ap.add_argument(
        "--split-start",
        type=int,
        default=0,
        metavar="K",
        help="list path, with --fast-host --fast-pre: the FPGA starts once camera 1 is pre-processed (fpga/board/"
        "split_start.py): the patch embedding and vision layers 0..K-1 run per camera (camera 1, a yield, camera"
        " 2; then layer K on as one list), camera 2, the state, the language rows and the noise are prepared"
        " while camera 1's records run. Same values, same actions (fpga/kernels/test_split_start.py); --selftest"
        " checks the split list's chunks bit for bit against the default list's. 1..12, default 0 (off)",
    )
    ap.add_argument(
        "--clock-mhz",
        type=float,
        default=None,
        help="list path: PL clock to set (board), default 250 (cmdlist.DEFAULT_CLOCK_MHZ; 0 = leave it"
        " as loaded), read back and logged; the per-call path does not set it (load_overlay.py does)",
    )
    ap.add_argument(
        "--lang-trim", action="store_true", help="per-call path: real language tokens only (exact)"
    )
    ap.add_argument(
        "--skip-dead-layer", action="store_true", help="per-call path: skip LM layer 15's unread work (exact)"
    )
    ap.add_argument("--host", default="127.0.0.1")
    ap.add_argument("--port", type=int, default=8080)
    ap.add_argument("--fps", type=int, default=30)
    ap.add_argument("--selftest", metavar="CHECKPOINT", help="replay --batches instead of serving")
    ap.add_argument("--batches", help="dir of frame_*.pt (release asset smolvla-9604-replay-batches)")
    ap.add_argument("--threads", type=int, default=4, help="ARM threads for the non-linear ops")
    ap.add_argument(
        "--cpu-split",
        metavar="TORCH/IO",
        help="jit, Linux: CPU sets for the jit job threads (pre/post + their OpenMP teams) and for the gRPC"
        " receive, e.g. 1-3/0 (with --threads 3); placement only, no value changes. Default: no affinity",
    )
    ap.add_argument(
        "--keep-policy",
        action="store_true",
        help="list path: one SendPolicyInstructions at a time (a second one waits, never a parallel load), and"
        " a reconnect with the same policy instructions and unchanged checkpoint files keeps the loaded"
        " policy, processors and command list, its per-episode state reset as a fresh load would"
        " (fpga/board/keep_policy.py), instead of a 2.5-4 min reload. Default off: every connect reloads",
    )
    ap.add_argument(
        "--keep-policy-wait-s",
        type=float,
        default=900.0,
        help="--keep-policy: how long a SendPolicyInstructions waits for a load in progress before it is"
        " rejected (gRPC ABORTED, which LeRobot's client does not retry); one whose client goes away while"
        " waiting loads nothing",
    )
    ap.add_argument(
        "--keep-policy-file",
        metavar="PATH",
        help="--keep-policy: write each successful full load's policy instructions (the client's pickled"
        " RemotePolicyConfig) to PATH, for --preload at the next server start",
    )
    ap.add_argument(
        "--preload",
        action="store_true",
        help="with --keep-policy --keep-policy-file: at start, load the instructions saved in that file (as if"
        " that client had connected), so a client with the same instructions connects without a reload (one"
        " connecting during the preload waits for it, then keeps). No file yet: the first connect loads",
    )
    args = ap.parse_args()
    if args.host not in ("127.0.0.1", "localhost"):
        sys.exit(
            "refusing to listen beyond localhost: the gRPC transport unpickles requests; use an SSH tunnel"
        )
    args.copy_cuts_pieces = ()
    if args.copy_cuts:
        from fpga.board.lean_pre import parse_pieces

        try:
            args.copy_cuts_pieces = parse_pieces(args.copy_cuts)
        except ValueError as e:
            sys.exit(str(e))
        if not (args.fast_host and args.fast_pre):
            sys.exit("--copy-cuts needs --fast-host --fast-pre (it stands in for their camera, image and list-input code)")
    if args.copy_cuts_toggle and not args.copy_cuts:
        sys.exit("--copy-cuts-toggle needs --copy-cuts")
    if (args.fast_pre or args.spec_pre) and not args.fast_host:
        sys.exit("--fast-pre / --spec-pre need --fast-host")
    if args.spec_pre and not args.fast_pre:
        sys.exit("--spec-pre needs --fast-pre")
    if args.split_start and not (args.path == "list" and 1 <= args.split_start <= 12 and not args.arm_fp32):
        sys.exit("--split-start K: 1..12, --path list, not with --arm-fp32")
    if args.split_start and not args.selftest and not (args.fast_host and args.fast_pre):
        sys.exit("--split-start needs --fast-host --fast-pre (it mirrors their camera conversion and arena writer)")
    if args.keep_policy and args.path != "list":
        sys.exit("--keep-policy needs --path list (the per-call path's reload is not covered)")
    if (args.keep_policy_file or args.preload) and not args.keep_policy:
        sys.exit("--keep-policy-file / --preload need --keep-policy")
    if args.preload and not args.keep_policy_file:
        sys.exit("--preload needs --keep-policy-file PATH (the saved instructions)")
    global FAST_GELU, OVERLAP, FUSE, MEMO, KEEP_FP32, LANG_TRIM, SKIP_DEAD, LIST
    FAST_GELU = not args.no_fast_gelu
    OVERLAP = not args.no_overlap
    FUSE, MEMO, KEEP_FP32 = not args.no_fuse, not args.no_memo, not args.no_keep_fp32
    LANG_TRIM, SKIP_DEAD = args.lang_trim, args.skip_dead_layer
    if args.path == "list":
        if args.mock not in (None, "emu") or args.engine != "xrt" or args.arith != "fp32":
            sys.exit("--path list: --mock emu or the board (--engine xrt); its arithmetic is int16 by build")
        if args.lang_trim or args.skip_dead_layer:
            sys.exit("--path list: the language trim and the layer-15 skip are built into the list")
        if args.arenas < args.inflight:
            sys.exit("--arenas must be >= --inflight")
        if args.schedule == "jit" and args.inflight < 2:
            sys.exit(
                "--schedule jit needs --inflight >= 2 (chunk n+1's pre-processing overlaps chunk n's list)"
            )
        if args.mock and not args.selftest:
            sys.exit("--mock is for --selftest")
        from fpga.board.cmdlist import DEFAULT_CLOCK_MHZ

        LIST = dict(
            backend="mock" if args.mock else "xrt",
            arenas=args.arenas,
            fe=args.list_fe,
            arm_fp32=args.arm_fp32,
            low_ddr=args.low_ddr,
            clock_mhz=DEFAULT_CLOCK_MHZ if args.clock_mhz is None else args.clock_mhz or None,
            coarse_wait=args.coarse_wait,
        )
        if args.split_start:  # only when on: the runtime's keyword arguments are otherwise exactly as before
            LIST["split_start"] = args.split_start
        return selftest_list(args) if args.selftest else serve(args, None)
    if args.mock == "emu":
        sys.exit("--mock emu is the list path's mock (--path list)")
    if args.schedule == "jit":
        sys.exit("--schedule jit needs --path list (the per-call path shares the policy's queues)")
    if args.inflight > 1:
        sys.exit("--inflight > 1 needs --path list (the per-call path shares the policy's queues)")
    if args.mock:
        if not args.selftest:
            sys.exit("--mock is for --selftest")
        eng = Engine(mock=args.mock, arith=args.arith)
    elif args.engine == "xrt":
        eng = Engine(backend="xrt", arith=args.arith)
    else:
        if args.arith != "fp32":
            sys.exit("--engine socket is FP32 only (engine_server.py); use --engine xrt for --arith int16")
        eng = RemoteEngine(args.socket)
    selftest(args, eng) if args.selftest else serve(args, eng)


if __name__ == "__main__":
    main()
