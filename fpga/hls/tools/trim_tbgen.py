"""Trim the compute16 static-state pseudo-ports from a Vitis HLS 2022.2 tbgen.tcl before export_design.

Why: the int16 engine keeps its pipeline state in partitioned function-local statics (C16_STATE). HLS lists every
resulting scalar as an "OVld" pseudo-port at every hierarchy level of the testbench metadata (RtlHierarchyInfo) and in
ArgLastReadFirstWriteLatency: ~22k entries. export_design's (encrypted) cosim export step is roughly quadratic in them
(~56 min per pass, 2 passes). These entries are cosim metadata only; the RTL and the IP's HDL do not change
(verified: the trimmed export's ip/hdl is byte-identical to the csynth RTL).

usage: python trim_tbgen.py <sol>/.autopilot/db/float_top.tbgen.tcl [more tbgen.tcl ...]   (writes .orig backups)
"""

import re
import sys

STATIC = re.compile(r"^(p_ZZN9fstream16L9compute16|compute16_stream_stream_stream_stream_stream_stream_int_int_int_int_)")
ENTRY = re.compile(r'\{"Name" : "([^"]+)", "Type" : "OVld"')
ARGLAT = re.compile(r"^(\s+)(\S+) \{Type \S+ LastRead -?\d+ FirstWrite -?\d+\}(\}*)(\s*)$")
WS = " \t\r\n"


def _span(s, i):
    """End index (exclusive) of the balanced {...} starting at s[i] == '{'."""
    depth = 0
    for j in range(i, len(s)):
        c = s[j]
        if c in "{[":
            depth += 1
        elif c in "}]":
            depth -= 1
            if depth == 0:
                return j + 1
    raise ValueError(f"unbalanced entry at {i}")


def trim(text):
    out, pos, removed = [], 0, 0
    for m in ENTRY.finditer(text):
        if m.start() < pos or not STATIC.match(m.group(1)):
            continue
        end = _span(text, m.start())
        # drop the entry and the comma after it; a comma left before a closing bracket is fixed below
        k = end
        while k < len(text) and text[k] in WS:
            k += 1
        cut_end = k + 1 if k < len(text) and text[k] == "," else end
        out.append(text[pos : m.start()])
        pos = cut_end
        removed += 1
    out.append(text[pos:])
    text = "".join(out)
    # inside RtlHierarchyInfo, a removed last element leaves "...,<ws>]": drop that comma
    a = text.find("set RtlHierarchyInfo {[")
    if a >= 0:
        b = text.find("\nset ", a + 1)
        b = len(text) if b < 0 else b
        text = text[:a] + re.sub(r",(\s*)\]", r"\1]", text[a:b]) + text[b:]
    lines, dropped = [], 0
    for line in text.splitlines(keepends=True):
        g = ARGLAT.match(line)
        if g and STATIC.match(g.group(2)):
            dropped += 1
            if g.group(3):  # the entry shared its line with the closing brace(s) of its block: keep those
                lines.append(g.group(1)[:-1] + g.group(3) + g.group(4))
            continue
        lines.append(line)
    return "".join(lines), removed, dropped


def main():
    for p in sys.argv[1:]:
        src = open(p, encoding="utf-8", newline="").read()
        new, removed, dropped = trim(src)
        if removed or dropped:
            open(p + ".orig", "w", encoding="utf-8", newline="").write(src)
            open(p, "w", encoding="utf-8", newline="").write(new)
        print(f"{p}: removed {removed} OVld hierarchy entries, {dropped} latency lines; {len(src)} -> {len(new)} bytes")


if __name__ == "__main__":
    main()
