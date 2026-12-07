"""Soak test of the list-mode engine: replay the recorded frames many times and require every chunk to be
bit-identical to the first round's (catches rare timing errors at a thin timing margin).

Same set-up as serve_policy_fpga.py --selftest (it reuses that module's argument parsing and policy install);
only the replay part differs. Run as root in the LeRobot venv, with the list-mode overlay loaded and the PL
clock already set:

    sudo env HF_HOME=... HF_HUB_OFFLINE=1 <venv>/bin/python fpga/board/soak_list.py --rounds 40 \
        --engine xrt --path list --threads 3 --arenas 2 --inflight 2 --clock-mhz 0 \
        --selftest ckpt/<NAME> --batches batches
"""

import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from fpga.board import serve_policy_fpga as S  # noqa: E402


def _rounds():
    if "--rounds" in sys.argv:
        i = sys.argv.index("--rounds")
        n = int(sys.argv[i + 1])
        del sys.argv[i : i + 2]
        return n
    return 40


ROUNDS = _rounds()


def soak_list(args):
    import torch
    from lerobot.policies.smolvla.modeling_smolvla import SmolVLAPolicy

    from fpga.board.cmdlist import replay

    torch.set_num_threads(args.threads)
    policy = S.to_fpga(SmolVLAPolicy.from_pretrained(args.selftest).to("cpu").eval(), None, None)
    frames = [torch.load(f, weights_only=False) for f in sorted(Path(args.batches).glob("frame_*.pt"))]
    ref = [r["_chunk"].clone() for r in replay(policy, frames, verbose=False)]
    bad, n, t0 = 0, 0, time.time()
    for k in range(ROUNDS):
        rows = replay(policy, frames, verbose=False)
        for j, r in enumerate(rows):
            n += 1
            if not torch.equal(r["_chunk"], ref[j]):
                bad += 1
                d = (r["_chunk"].float() - ref[j].float()).abs().max().item()
                print(f"MISMATCH round {k} frame {j}: max |diff| {d:.4g}", flush=True)
        if k % 5 == 4:
            print(f"round {k + 1}/{ROUNDS}: {n} chunks, {bad} mismatches, {time.time() - t0:.0f} s", flush=True)
    print(f"{'PASS' if bad == 0 else 'FAIL'}: soak {n} chunks over {ROUNDS} rounds, {bad} not bit-identical"
          f" to round 0", flush=True)
    return 0 if bad == 0 else 1


S.selftest_list = soak_list
if __name__ == "__main__":
    sys.exit(S.main())
