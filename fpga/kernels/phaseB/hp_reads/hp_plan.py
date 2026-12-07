"""Per-chunk time of the -12392 list (fpga/kernels/contract_plan.py) with and without the hp_reads fusion.

Implemented units (QUANT_X / QUANT_W / QUANT_WT / COPY, SOFTMAX): the streaming clocks of every record come from the
C model of hpr_quant.h / hpr_softmax.h (results/cycles.csv, written by run_cycles.sh: each distinct shape of the list
run once, HPR off and on, busiest DATAFLOW process). Each record then costs, as in contract_plan.cmd_clocks,
    SEQ_FETCH + C0 + B * ITEM + streaming + rows * GAP
with the contract's estimates C0 / ITEM / GAP (row unit 400 / 64 / 4, softmax 300 / 150 / 1: the C model already
counts the softmax's setup clock per row). HPR off is the 4-lane io-only path, the same structure as the unfused
qz::row_mode / smx::softmax_mode; the contract's own formula (cmd_clocks) is printed next to it as a cross-check.

Not implemented (NORM, ROPE): projected with the contract formula and the same unit split, per row
    max(rd * passes / 2, wr, K / 8) + GAP   instead of   max(rd * passes, wr, K / 4) + GAP,
for records with an int16 output (FP32-output rows are write-bound at 4 FP32 a clock: no gain).

    python hp_plan.py [--mhz 214.2857 250 200] [--json results/hp_plan.json]
"""

from __future__ import annotations

import argparse
import csv
import json
import sys
from collections import defaultdict
from pathlib import Path

HERE = Path(__file__).resolve().parent
KERNELS = HERE.parents[1]
sys.path.insert(0, str(KERNELS))
import contract_plan as CP  # noqa: E402
from contract import C  # noqa: E402

QZ_OPS = {C.OP_QUANT_X, C.OP_QUANT_W, C.OP_QUANT_WT, C.OP_COPY}
SMX_GAP = 1


def key(c) -> str:
    s = c.slot
    return (
        f"{c.op:02x}/{c.flags}/{c.K}/{c.N}/{c.B}/{s('A').pitch}/{s('A').stride}/{s('C').pitch}/{s('C').stride}/"
        f"{s('D').stride}/{s('E').stride}/{s('F').stride}/{c.par(1)}/{c.par(2)}/{c.par(3)}/{c.par(4)}/{c.par(5)}"
    )


def load_cycles(path: Path) -> dict[str, dict]:
    out = {}
    with path.open() as f:
        for r in csv.DictReader(f):
            out[r["key"]] = r
    return out


def q_out(c) -> bool:
    return bool(c.flags & C.F_QOUT or c.op in (C.OP_QUANT_W, C.OP_QUANT_WT) or c.flags & C.F_KW)


def measured(c, cyc: dict, on: bool) -> float:
    r = cyc[key(c)]
    s = float(r["stream_on" if on else "stream_off"])
    if c.op == C.OP_SOFTMAX:
        return CP.SEQ_FETCH + CP.SMX_C0 + c.B * CP.SMX_ITEM + s + c.B * c.N * SMX_GAP
    return CP.SEQ_FETCH + CP.ROW_C0 + c.B * CP.ROW_ITEM + s + c.B * c.N * CP.ROW_GAP


def projected(c) -> float:
    """NORM / ROPE with the unit split (not implemented): contract_plan.cmd_clocks' terms, reads over 2 ports and
    8 lanes for int16-output records."""
    K, N, seg = c.K, c.N, c.par(C.P_SEG) or c.K
    np_ = c.par(C.P_NP) or N
    q = q_out(c)
    rd = K / 4
    passes = 2 if K > C.ROW_BUF else 1
    wr = K / 8 + (K // seg) / 4 if q else K / 4
    if not q:
        return CP.cmd_clocks(c, 0)[0]
    per = max(rd * passes / 2, wr, K / 8) + CP.ROW_GAP
    return CP.SEQ_FETCH + CP.ROW_C0 + c.B * (CP.ROW_ITEM + N * per + (np_ - N) * wr)


def run(P, cyc, mhz: float, ddr_gbs: float, project: bool) -> dict:
    ddr_bpc = ddr_gbs * 1e9 / (mhz * 1e6)
    ms = 1e3 / (mhz * 1e6)
    agg = defaultdict(lambda: defaultdict(float))
    tot_contract = tot_after = 0.0
    for c in P.cmds:
        contract = CP.cmd_clocks(c, ddr_bpc)[0]
        name = C.opnames[c.op]
        after = contract
        if c.op in QZ_OPS or c.op == C.OP_SOFTMAX:
            off, on = measured(c, cyc, False), measured(c, cyc, True)
            agg[name]["cmodel_off"] += off
            agg[name]["cmodel_on"] += on
            after = contract - (off - on)  # the C model's saving applied to the contract's estimate
            agg[name]["fused"] += 1
        elif project and c.op in (C.OP_NORM, C.OP_ROPE):
            after = projected(c)
            agg[name]["fused"] += after < contract
        agg[name]["cmds"] += 1
        agg[name]["contract"] += contract
        agg[name]["after"] += after
        tot_contract += contract
        tot_after += after
    Fc, Fa = tot_contract * ms / 1e3, tot_after * ms / 1e3
    arm_link = 0.060
    by = {}
    for k, v in sorted(agg.items(), key=lambda x: -x[1]["contract"]):
        if k == "GEMM":
            continue
        by[k] = {
            "cmds": int(v["cmds"]),
            "fused_cmds": int(v["fused"]),
            "contract_ms": v["contract"] * ms,
            "after_ms": v["after"] * ms,
            "saved_ms": (v["contract"] - v["after"]) * ms,
            "cmodel_off_ms": v["cmodel_off"] * ms if v["cmodel_off"] else None,
            "cmodel_on_ms": v["cmodel_on"] * ms if v["cmodel_on"] else None,
        }
    return {
        "mhz": mhz,
        "project_norm_rope": project,
        "F_contract_s": Fc,
        "F_after_s": Fa,
        "T_contract_s": Fc + arm_link,
        "T_after_s": Fa + arm_link,
        "saved_ms": (tot_contract - tot_after) * ms,
        "saved_clocks": tot_contract - tot_after,
        "margin_1_in_flight_after_s": 1.6333 - 2 * (Fa + arm_link),
        "margin_2_in_flight_after_s": 1.6333 - (2 * Fa + arm_link),
        "by_op": by,
    }


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--mhz", type=float, nargs="*", default=[300 * 5 / 7, 250.0, 200.0])
    ap.add_argument("--ddr", type=float, default=14.0)
    ap.add_argument("--cycles", type=Path, default=HERE / "results" / "cycles.csv")
    ap.add_argument("--json", type=Path, default=HERE / "results" / "hp_plan.json")
    a = ap.parse_args()
    P = CP.build(0x8_0000_0000)
    assert not CP.validate_list(P.cmds)
    cyc = load_cycles(a.cycles)
    missing = [c for c in P.cmds if (c.op in QZ_OPS or c.op == C.OP_SOFTMAX) and key(c) not in cyc]
    assert not missing, f"{len(missing)} records have no C-model shape (re-run run_cycles.sh)"
    out = []
    for mhz in a.mhz:
        for project in (False, True):
            r = run(P, cyc, mhz, a.ddr, project)
            out.append(r)
            tag = "implemented (QUANT_*, COPY, SOFTMAX)" if not project else "implemented + NORM / ROPE projected"
            print(
                f"\n@ {mhz:.2f} MHz, {tag}: F {r['F_contract_s']:.4f} -> {r['F_after_s']:.4f} s, saved "
                f"{r['saved_ms']:.2f} ms ({r['saved_clocks']:.0f} clocks); T {r['T_contract_s']:.3f} -> "
                f"{r['T_after_s']:.3f} s (1 in flight needs T <= 0.817: margin {r['margin_1_in_flight_after_s']:+.3f}; "
                f"2 in flight F + T <= 1.633: {r['margin_2_in_flight_after_s']:+.3f})"
            )
            print("| opcode | cmds | fused | contract ms | C model off ms | C model on ms | after ms | saved ms |")
            print("|---|---|---|---|---|---|---|---|")
            for k, v in r["by_op"].items():
                f = lambda x: f"{x:.2f}" if x is not None else "-"  # noqa: E731
                print(
                    f"| {k} | {v['cmds']} | {v['fused_cmds']} | {v['contract_ms']:.2f} | {f(v['cmodel_off_ms'])} | "
                    f"{f(v['cmodel_on_ms'])} | {v['after_ms']:.2f} | {v['saved_ms']:.2f} |"
                )
    a.json.parent.mkdir(parents=True, exist_ok=True)
    a.json.write_text(json.dumps(out, indent=1))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
