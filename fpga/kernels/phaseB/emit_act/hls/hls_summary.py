"""Summary of the emit_act csynth runs (build/hls/ea_<top>_<variant>_p<period>): the instance row of dequant_ep /
store in ea_top's report (the wrapper's own s_axilite / port logic excluded), the estimated clock, and every
pipelined loop's II and depth. Prints a markdown table; --json writes the numbers.

    C:/kp/lerobot-venv/Scripts/python.exe fpga/kernels/phaseB/emit_act/hls/hls_summary.py [--json out.json]
"""

from __future__ import annotations

import argparse
import json
import re
from pathlib import Path

B = Path(__file__).resolve().parents[1] / "build" / "hls"


def parse(proj: Path) -> dict | None:
    rep = proj / "sol1" / "syn" / "report"
    top = rep / "ea_top_csynth.rpt"
    if not top.exists():
        return None
    t = top.read_text()
    est = float(re.search(r"\|ap_clk\s*\|\s*([\d.]+) ns\|\s*([\d.]+) ns\|", t).group(2))
    inst = None
    for line in t.splitlines():
        m = re.match(r"\s*\|(grp_(?:dequant_ep|store)\S*)\s*\|\s*(\S+)\s*\|\s*(\d+|-)\|\s*(\d+|-)\|\s*(\d+|-)\|\s*(\d+|-)\|\s*(\d+|-)\|", line)
        if m:
            v = [0 if x == "-" else int(x) for x in m.groups()[2:]]
            inst = dict(module=m.group(2), BRAM_18K=v[0], DSP=v[1], FF=v[2], LUT=v[3], URAM=v[4])
            break
    tot = re.search(r"\|Total\s*\|\s*(\d+)\|\s*(\d+)\|\s*(\d+)\|\s*(\d+)\|\s*(\d+)\|", t)
    loops = []
    for f in sorted(rep.glob("*_Pipeline_*_csynth.rpt")):
        r = f.read_text()
        m = re.search(r"\|ap_clk\s*\|\s*[\d.]+ ns\|\s*([\d.]+) ns\|", r)
        lm = re.search(r"\|\s*(\d+|\?)\|\s*(\d+|\?)\|\s*[\d.?]+ [mun]?s\|\s*[\d.?]+ [mun]?s\|\s*(\d+|\?)\|\s*(\d+|\?)\|\s*(\w+)\|", r)
        log = (proj.parent / f"{proj.name}.log").read_text(errors="ignore") if (proj.parent / f"{proj.name}.log").exists() else ""
        name = f.stem.replace("_csynth", "").split("_Pipeline_")[1]
        pm = re.search(rf"Final II = (\d+), Depth = (\d+), loop '{re.escape(name)}'", log)
        loops.append(dict(loop=name, est_ns=float(m.group(1)) if m else None, II=int(pm.group(1)) if pm else None,
                          depth=int(pm.group(2)) if pm else None))
    return dict(project=proj.name, est_ns=est, instance=inst,
                top_total=dict(zip(["BRAM_18K", "DSP", "FF", "LUT", "URAM"], map(int, tot.groups()))) if tot else None,
                loops=loops)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--json", type=Path)
    a = ap.parse_args()
    res = [r for p in sorted(B.glob("ea_*")) if p.is_dir() and (r := parse(p))]
    print("| run | est. clock | BRAM18 | DSP | FF | LUT | URAM | loops (II / depth) |")
    print("|---|---|---|---|---|---|---|---|")
    for r in res:
        i = r["instance"] or {}
        lp = ", ".join(f"{x['loop']} {x['II']}/{x['depth']}" for x in r["loops"])
        print(f"| {r['project']} | {r['est_ns']:.3f} ns | {i.get('BRAM_18K')} | {i.get('DSP')} | {i.get('FF')} | "
              f"{i.get('LUT')} | {i.get('URAM')} | {lp} |")
    if a.json:
        a.json.write_text(json.dumps(res, indent=1))


if __name__ == "__main__":
    main()
