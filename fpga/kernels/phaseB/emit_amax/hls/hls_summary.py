"""Summarise the emit_amax csynth runs (hls/build/amx_*): totals, the changed processes, every loop's II, and the
fused - baseline difference at each clock.   python hls_summary.py [--json out.json]"""

from __future__ import annotations

import argparse
import json
import re
from pathlib import Path

HERE = Path(__file__).resolve().parent
COLS = ("BRAM_18K", "DSP", "FF", "LUT", "URAM")
MODS = (
    "amx_top",
    "load_io_ap_uint_128_s",
    "load_io_ap_uint_128_Pipeline_xq_x",
    "load_io_ap_uint_128_Pipeline_xq_sc",
    "load_io_ap_uint_128_Pipeline_xq_am",
    "load_io_ap_uint_128_Pipeline_load_xs",
    "store_ap_uint_128_s",
    "store_ap_uint_128_Pipeline_store_y",
)


def rpt(path: Path) -> dict | None:
    if not path.exists():
        return None
    t = path.read_text(errors="replace")
    m = re.search(r"\|ap_clk\s*\|\s*([\d.]+) ns\|\s*([\d.]+) ns\|", t)
    tot = re.search(r"^\|Total\s*\|" + r"\s*([\d-]+)\|" * 5, t, re.M)
    return dict(
        target_ns=float(m.group(1)) if m else None,
        est_ns=float(m.group(2)) if m else None,
        **({c: int(v) if v != "-" else 0 for c, v in zip(COLS, tot.groups())} if tot else {}),
    )


def loops(log: Path) -> list[dict]:
    out = []
    if not log.exists():
        return out
    for m in re.finditer(r"Pipelining result : Target II = (\d+), Final II = (\d+), Depth = (\d+), loop '([^']+)'", log.read_text(errors="replace")):
        out.append(dict(loop=m.group(4), target=int(m.group(1)), II=int(m.group(2)), depth=int(m.group(3))))
    return out


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--json", type=Path)
    a = ap.parse_args()
    res = {}
    for d in sorted((HERE / "build").glob("amx_*")):
        r = dict(mods={})
        for mname in MODS:
            x = rpt(d / "sol1" / "syn" / "report" / f"{mname}_csynth.rpt")
            if x:
                r["mods"][mname] = x
        log = HERE / f"build_{d.name[4:]}.log"
        r["loops"] = loops(log)
        fm = re.search(r"Estimated Fmax: ([\d.]+) MHz", log.read_text(errors="replace")) if log.exists() else None
        r["fmax_mhz"] = float(fm.group(1)) if fm else None
        res[d.name] = r
    for name, r in res.items():
        t = r["mods"].get("amx_top", {})
        print(
            f"{name}: Fmax {r['fmax_mhz']} MHz (est. {t.get('est_ns')} ns at {t.get('target_ns')} ns); "
            + ", ".join(f"{c} {t.get(c)}" for c in COLS)
        )
        for mname, x in r["mods"].items():
            if mname != "amx_top":
                print(f"    {mname:42s} {x['est_ns']} ns  " + "  ".join(f"{c} {x.get(c)}" for c in COLS))
        bad = [l for l in r["loops"] if l["II"] != l["target"]]
        print(f"    loops: {len(r['loops'])}, II != target: {bad if bad else 'none'}")
        xl = [l for l in r["loops"] if l["loop"] in ("xq_x", "xq_sc", "xq_am", "store_y")]
        print("    " + "; ".join(f"{l['loop']} II {l['II']} depth {l['depth']}" for l in xl))
    print("\nfused - baseline (amx_top totals):")
    for p in ("467", "40"):
        b, f = res.get(f"amx_base_p{p}"), res.get(f"amx_fused_p{p}")
        if b and f:
            bt, ft = b["mods"]["amx_top"], f["mods"]["amx_top"]
            print(f"  {p}: " + ", ".join(f"{c} {ft[c] - bt[c]:+d}" for c in COLS) + f"; Fmax {b['fmax_mhz']} -> {f['fmax_mhz']} MHz")
            for mname in ("load_io_ap_uint_128_s", "store_ap_uint_128_s"):
                bm, fm_ = b["mods"][mname], f["mods"][mname]
                print(f"      {mname:28s} " + ", ".join(f"{c} {fm_[c] - bm[c]:+d}" for c in COLS))
        for suf in ("_ql2", "_r1", "_ql2_r2"):
            q = res.get(f"amx_fused_p{p}{suf}")
            if b and q and "amx_top" in q["mods"]:
                bt, qt = b["mods"]["amx_top"], q["mods"]["amx_top"]
                print(f"  {p}{suf}: " + ", ".join(f"{c} {qt[c] - bt[c]:+d}" for c in COLS) + f"; Fmax {q['fmax_mhz']} MHz")
    if a.json:
        a.json.write_text(json.dumps(res, indent=1))


if __name__ == "__main__":
    main()
