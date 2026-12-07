#!/usr/bin/env python3
"""V2 fallback (build/brief/timing_r2/plan.md section 4): a 2-cycle setup multicycle on the sequencer walk's
command registers, derived from the generated RTL and checked against its schedule. Written, NOT applied: no tcl
of the build sources the XDC it writes. Apply it only after the check below passes on the exact csynth whose RTL
goes into Vivado (a silent HLS reschedule makes a multicycle a functional bug with no timing error).

    python walker_mcp.py --rtl <csynth>/sol1/syn/verilog --out walker_mcp.xdc [--json report.json] [--strict]

What it does, on the walk module (<top>_walk_*_s.v, not its Pipeline_ children):
  1. FSM: the successors of every state (the ap_NS_fsm case).
  2. Every register assignment (always @(posedge ap_clk)), its guarding if/else-if conditions, and the FSM states
     those conditions allow ("ANY" when a condition term names no state).
  3. S = the one state in which c_op_reg_* loads (the record decode). Candidates = the registers loaded only in S
     (the c_* fields, the u_* narrowed copies, the trunc_ln* decode bits, ...), optionally filtered by --pattern.
  4. Taint: every wire (assign, always @(*), combinational sub-module outputs) that depends on a candidate.
  5. A candidate R is safe iff nothing captures an R-derived value at the end of a successor state of S (the clock
     after R loads):
       - every walk register whose D or enable depends on R loads only in states outside succ(S) (not ANY);
       - every clocked sub-module with an R-derived input is started (its ap_start_reg set, ap_ctrl_hs) only in
         states that follow S within the iteration and never in S itself, so its first active clock is >= S+2;
         or, for a pipelined call (ap_ce), is called only in such states and never in succ(S);
       - no output port of the walk depends on R.
  6. The XDC: set_multicycle_path 2 -setup / 1 -hold from the safe registers' cells, found by name under the walk
     instance (Vivado names a register X as X_reg / X_reg[i]; phys_opt replicas X_reg_replica* match too).
Exit status: 0 = XDC written; 1 = the RTL could not be analysed (no S, no FSM); 2 = --strict and a register
matching --require is not safe (then no XDC is written).
"""
import argparse
import datetime
import glob
import hashlib
import json
import os
import re
import sys

ID = re.compile(r"[A-Za-z_][A-Za-z0-9_$]*")
KEYWORDS = {"begin", "end", "if", "else", "case", "endcase", "always", "posedge", "assign", "default", "or", "and",
            "not"}
STATE_TOK = re.compile(r"\bap_CS_fsm_state(\d+)\b")
ANY = None  # state set "any state"


def strip_outer(s):
    s = s.strip()
    while s.startswith("(") and s.endswith(")"):
        depth = 0
        ok = True
        for i, ch in enumerate(s):
            depth += ch == "("
            depth -= ch == ")"
            if depth == 0 and i != len(s) - 1:
                ok = False
                break
        if not ok:
            break
        s = s[1:-1].strip()
    return s


def split_top(s, op):
    """split s at depth-0 occurrences of the single-character operator op (not op op)"""
    out, depth, cur, i = [], 0, [], 0
    while i < len(s):
        ch = s[i]
        if ch == "(":
            depth += 1
        elif ch == ")":
            depth -= 1
        if depth == 0 and ch == op and not (i + 1 < len(s) and s[i + 1] == op) and not (i > 0 and s[i - 1] == op):
            out.append("".join(cur))
            cur = []
        else:
            cur.append(ch)
        i += 1
    out.append("".join(cur))
    return out


def states_of(cond):
    """the FSM states in which cond can be true: ANY if some OR-term names no ap_CS_fsm_state; within an AND-term
    of several state tokens, their union (conservative)"""
    cond = strip_outer(cond)
    terms = split_top(cond, "|")
    if len(terms) > 1:
        res = set()
        for t in terms:
            st = states_of(t)
            if st is ANY:
                return ANY
            res |= st
        return res
    found = set(int(x) for x in STATE_TOK.findall(cond))
    if not found:
        return ANY
    ands = split_top(cond, "&")
    if len(ands) > 1:
        # an AND: the states of the factors that constrain the state (any one factor restricts it)
        best = ANY
        for a in ands:
            st = states_of(a)
            if st is not ANY and (best is ANY or len(st) < len(best)):
                best = st
        return best
    return found


def and_states(stack):
    res = ANY
    for c in stack:
        st = states_of(c) if c is not None else ANY
        if st is ANY:
            continue
        res = st if res is ANY else (res & st)
    return res


def idents(expr):
    return set(t for t in ID.findall(expr) if t not in KEYWORDS)


class Rtl:
    def __init__(self, text):
        self.lines = text.splitlines()
        self.seq = []  # (lhs, rhs_ids, cond_ids, states, line, rhs_text)
        self.comb = []  # (lhs, ids)
        self.instances = []  # (module, name, {port: expr})
        self.succ = {}
        self.outputs = set()
        self.parse()

    def parse(self):
        L = self.lines
        i = 0
        while i < len(L):
            ln = L[i]
            m = re.match(r"^\s*output\s+(?:wire\s+|reg\s+)?(?:\[[^\]]*\]\s*)?(\w+)\s*;", ln)
            if m:
                self.outputs.add(m.group(1))
            if re.match(r"^\s*always @ \(posedge ap_clk\) begin\s*$", ln):
                i = self.parse_always(i, True)
                continue
            if re.match(r"^\s*always @ \(\*\) begin\s*$", ln):
                i = self.parse_always(i, False)
                continue
            m = re.match(r"^\s*assign\s+(\w+)(?:\s*\[[^\]]*\])?\s*=\s*(.*);\s*$", ln)
            if m:
                self.comb.append((m.group(1), idents(m.group(2))))
                i += 1
                continue
            m = re.match(r"^(\w+)\s+(\w+)\s*\($", ln)
            if m and m.group(1) not in ("module",):
                ports = {}
                j = i + 1
                while j < len(L) and not re.match(r"^\s*\);", L[j]):
                    pm = re.match(r"^\s*\.(\w+)\((.*)\),?\s*$", L[j])
                    if pm:
                        ports[pm.group(1)] = pm.group(2)
                    j += 1
                self.instances.append((m.group(1), m.group(2), ports))
                i = j + 1
                continue
            i += 1

    def parse_always(self, i, seq):
        """one always block from line i: sequential blocks keep the if / else-if condition of every register
        assignment; combinational blocks make every assigned signal depend on every identifier of the block
        (conservative), and the ap_NS_fsm case gives the FSM successors"""
        L = self.lines
        if not seq:
            depth, j, ids, lhss = 0, i, set(), set()
            case_state = None
            while j < len(L):
                ln = L[j].strip()
                depth += len(re.findall(r"\bbegin\b", ln)) - len(re.findall(r"\bend\b", ln))
                m = re.match(r"^ap_ST_fsm_state(\d+)\s*:\s*begin$", ln)
                if m:
                    case_state = int(m.group(1))
                    self.succ.setdefault(case_state, set())
                for t in re.findall(r"ap_NS_fsm\s*=\s*ap_ST_fsm_state(\d+)", ln):
                    if case_state is not None:
                        self.succ[case_state].add(int(t))
                for m in re.finditer(r"(\w+)(?:\s*\[[^\]]*\])?\s*=(?!=)", ln):
                    if not ln[:m.start()].rstrip().endswith(("<", ">", "!", "=")):
                        lhss.add(m.group(1))
                if j > i:
                    ids |= idents(ln)
                j += 1
                if depth == 0:
                    break
            lhss.discard("ap_NS_fsm")
            for lhs in lhss:
                self.comb.append((lhs, ids))
            return j
        depth = 1  # the always's own begin
        stack = []  # condition per open begin (None = unconditional begin / else)
        i += 1
        while i < len(L) and depth > 0:
            ln = L[i].strip()
            m_if = re.match(r"^if \((.*)\) begin$", ln)
            m_elif = re.match(r"^end else if \((.*)\) begin$", ln)
            if m_if:
                stack.append(m_if.group(1))
                depth += 1
            elif m_elif:
                stack.pop()
                stack.append(m_elif.group(1))
            elif ln == "end else begin":
                stack.pop()
                stack.append(None)
            elif ln == "end":
                depth -= 1
                if stack and depth >= 1:
                    stack.pop()
            elif re.search(r"\bbegin$", ln):
                stack.append(None)
                depth += 1
            else:
                m = re.match(r"^(\w+)(?:\s*\[[^\]]*\])?\s*<=\s*(.*);$", ln)
                if m:
                    lhs, rhs = m.group(1), m.group(2)
                    cond_ids = set()
                    for c in stack:
                        if c is not None:
                            cond_ids |= idents(c)
                    self.seq.append((lhs, idents(rhs), cond_ids, and_states(stack), i + 1, rhs))
                elif ln and not ln.startswith("//"):
                    raise SystemExit("walker_mcp: unparsed line %d in a sequential block: %s" % (i + 1, ln))
            i += 1
        return i


def reach_before(succ, starts, stop):
    seen, todo = set(), list(starts)
    while todo:
        s = todo.pop()
        if s in seen or s == stop:
            continue
        seen.add(s)
        todo.extend(succ.get(s, ()))
    return seen


def analyse(path, pattern, strict_outputs=False):
    text = open(path).read()
    r = Rtl(text)
    if not r.succ:
        raise SystemExit("walker_mcp: no FSM case (ap_CS_fsm) in %s" % path)
    loads = {}
    for lhs, rhs, cids, st, ln, rtext in r.seq:
        loads.setdefault(lhs, []).append(st)
    cop = [k for k in loads if re.match(r"^c_op_reg_\d+$", k)]
    if len(cop) != 1:
        raise SystemExit("walker_mcp: expected one c_op_reg_* register, found %s" % cop)
    st_c = loads[cop[0]]
    if any(s is ANY for s in st_c) or len(set().union(*st_c)) != 1:
        raise SystemExit("walker_mcp: c_op loads in %s, not one state" % st_c)
    S = next(iter(set().union(*st_c)))
    succS = r.succ.get(S, set())
    later = reach_before(r.succ, succS, S)  # the states after S within one command
    pat = re.compile(pattern)
    cands = sorted(k for k, sts in loads.items()
                   if all(s is not ANY and s == {S} for s in sts) and pat.match(k))
    # taint: signal -> candidates it depends on (combinational)
    taint = {c: {c} for c in cands}
    comb = list(r.comb)
    for mod, name, ports in r.instances:  # combinational instances: ap_return* outputs depend on every input
        if "ap_clk" in ports:
            continue
        ins = set()
        outs = []
        for p, e in ports.items():
            if p.startswith("ap_return"):
                outs.append(e.strip())
            elif p not in ("ap_ready", "ap_done", "ap_idle"):
                ins |= idents(e)
        for o in outs:
            comb.append((o, ins))
    changed = True
    while changed:
        changed = False
        for lhs, ids in comb:
            t = set()
            for x in ids:
                t |= taint.get(x, set())
            if t and not t <= taint.get(lhs, set()):
                taint.setdefault(lhs, set()).update(t)
                changed = True

    def tset(ids):
        t = set()
        for x in ids:
            t |= taint.get(x, set())
        return t

    bad = {}  # candidate -> reasons
    warns = []  # assumptions the check relies on

    def flag(cs, why):
        for c in cs:
            bad.setdefault(c, []).append(why)

    for lhs, rhs, cids, st, ln, rtext in r.seq:
        t = tset(rhs | cids) - ({lhs} if lhs in taint else set())
        if not t:
            continue
        if lhs in cands and st == {S}:
            t = t - {lhs}
        if not t:
            continue
        if st is ANY:
            flag(t, "line %d: %s loads in any state" % (ln, lhs))
        elif st & succS:
            flag(t, "line %d: %s loads in state %s (the clock after S)" % (ln, lhs, sorted(st & succS)))
    # set / call states of clocked instances
    start_states = {}
    for lhs, rhs, cids, st, ln, rtext in r.seq:
        if lhs.endswith("_ap_start_reg") and rtext.strip() == "1'b1":
            start_states.setdefault(lhs, []).append(st)
    ce_assign = collect_comb_one(r)
    for mod, name, ports in r.instances:
        if "ap_clk" not in ports:
            continue
        ins = set()
        for p, e in ports.items():
            if p in ("ap_clk", "ap_rst", "ap_start", "ap_ce", "ap_continue") or p.startswith("ap_return"):
                continue
            ins |= idents(e)  # (output connections are wires the instance drives: never tainted by the walk)
        t = tset(ins)
        if not t:
            continue
        if "ap_start" in ports:
            sig = ports["ap_start"].strip()
            regs = [sig] if sig.endswith("_ap_start_reg") else [sig + "_reg"]
            sts = []
            for rg in regs:
                sts += start_states.get(rg, [])
            if not sts:
                flag(t, "%s: ap_start %s never set (cannot place its start)" % (name, sig))
                continue
            for st in sts:
                if st is ANY:
                    flag(t, "%s started in any state" % name)
                elif S in st or not st <= later:
                    flag(t, "%s started in state %s (needs states after S = %d)" % (name, sorted(st), S))
        elif "ap_ce" in ports:
            sig = ports["ap_ce"].strip()
            sts = ce_assign.get(sig)
            if sig == "1'b1" or sts is None:
                flag(t, "%s: ap_ce %s always on / unknown" % (name, sig))
                continue
            for st in sts:
                if st is ANY:
                    flag(t, "%s called in any state" % name)
                elif st & succS or not st <= (later | {S}):
                    flag(t, "%s called in state %s" % (name, sorted(st)))
        else:
            flag(t, "%s: clocked instance without ap_start / ap_ce" % name)
        # its outputs, as read by walk registers that load in the clock after S: correct only if the instance drives
        # them from its own registers (true of HLS ap_return_preg / ctr_reg outputs; check the module when listed)
        seeds = {}
        for p, e in ports.items():
            if p.startswith("ap_return") or (p not in ("ap_done", "ap_idle", "ap_ready") and not p.startswith("m_axi")
                                             and e.strip() not in taint and re.match(r"^\w+$", e.strip())
                                             and e.strip().startswith(name)):
                seeds[e.strip()] = name
        if seeds:
            reach = set(seeds)
            grew = True
            while grew:
                grew = False
                for lhs, ids in comb:
                    if lhs not in reach and ids & reach:
                        reach.add(lhs)
                        grew = True
            for lhs, rhs, cids, st, ln, rtext in r.seq:
                if (rhs | cids) & reach and (st is ANY or st & succS):
                    warns.append("%s (inputs from %d candidates): output read by %s at line %d in state %s: "
                                 "assumed registered inside %s (else those candidates are unsafe)"
                                 % (name, len(t), lhs, ln, "any" if st is ANY else sorted(st), mod))
                    if strict_outputs:
                        flag(t, "%s output read in the clock after S (--strict-outputs)" % name)
                    break
    for o in r.outputs:
        t = taint.get(o, set())
        if t:
            flag(t, "output port %s depends on it" % o)
    safe = [c for c in cands if c not in bad]
    return dict(file=path, S=S, succ=sorted(succS), later=sorted(later), candidates=cands, safe=safe,
                unsafe={c: bad[c][:4] for c in cands if c in bad}, assumptions=warns,
                sha256=hashlib.sha256(text.encode()).hexdigest())


def collect_comb_one(r):
    """always @(*) assignments X = 1'b1: the states of their conditions (for ap_ce nets)"""
    out = {}
    L = r.lines
    i = 0
    while i < len(L):
        if re.match(r"^\s*always @ \(\*\) begin\s*$", L[i]):
            stack = []
            depth = 1
            i += 1
            while i < len(L) and depth > 0:
                ln = L[i].strip()
                m_if = re.match(r"^if \((.*)\) begin$", ln)
                m_elif = re.match(r"^end else if \((.*)\) begin$", ln)
                if m_if:
                    stack.append(m_if.group(1))
                    depth += 1
                elif m_elif:
                    stack.pop()
                    stack.append(m_elif.group(1))
                elif ln == "end else begin":
                    stack.pop()
                    stack.append("ELSE")
                elif ln == "end":
                    depth -= 1
                    if stack and depth >= 1:
                        stack.pop()
                elif ln.endswith("begin"):
                    stack.append(None)
                    depth += 1
                else:
                    m = re.match(r"^(\w+)\s*=\s*1'b1;$", ln)
                    if m:
                        if "ELSE" in stack:
                            out.setdefault(m.group(1), []).append(ANY)
                        else:
                            out.setdefault(m.group(1), []).append(and_states([c for c in stack if c]))
                i += 1
            continue
        i += 1
    return out


def find_walk(rtl):
    fs = [f for f in glob.glob(os.path.join(rtl, "*_walk_*_s.v")) if "_Pipeline_" not in f and "_walk_proc_" not in f]
    if len(fs) != 1:
        raise SystemExit("walker_mcp: expected one walk module in %s, found %s" % (rtl, fs))
    return fs[0]


def find_instance(rtl, module):
    names = []
    for f in glob.glob(os.path.join(rtl, "*.v")):
        for ln in open(f):
            m = re.match(r"^%s\s+(\w+)\s*\($" % re.escape(module), ln)
            if m:
                names.append(m.group(1))
    return names


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--rtl", required=True, help="csynth verilog directory (sol1/syn/verilog)")
    ap.add_argument("--out", help="XDC to write (default: print the check only)")
    ap.add_argument("--json", help="write the check as JSON")
    ap.add_argument("--pattern", default=r"^(c_\w+|u_\w+|trunc_ln\w*)_reg_\d+$",
                    help="candidate register names (regex, default: c_*, u_*, trunc_ln* registers)")
    ap.add_argument("--require", default=r"^c_(N|K|M|B|p_\d+|s_pitch_\d+)_reg_\d+$",
                    help="--strict: these candidates must all be safe")
    ap.add_argument("--strict", action="store_true")
    ap.add_argument("--strict-outputs", action="store_true",
                    help="treat a sub-module output read in the clock after S as unsafe (do not assume it registered)")
    a = ap.parse_args()
    walk = find_walk(a.rtl)
    res = analyse(walk, a.pattern, a.strict_outputs)
    module = os.path.basename(walk)[:-2]
    insts = find_instance(a.rtl, module)
    res["module"], res["instances"] = module, insts
    print("walk module %s (instance %s), sha256 %s" % (module, ",".join(insts) or "?", res["sha256"][:16]))
    print("S = state%d (c_op_reg loads), successors %s; %d states follow S in an iteration" %
          (res["S"], res["succ"], len(res["later"])))
    print("candidates (loaded only in S, %s): %d; safe: %d; unsafe: %d" %
          (a.pattern, len(res["candidates"]), len(res["safe"]), len(res["unsafe"])))
    for w in res["assumptions"]:
        print("  assumption: " + w)
    for c, why in sorted(res["unsafe"].items()):
        print("  unsafe %s: %s" % (c, "; ".join(why)))
    req = re.compile(a.require)
    missing = [c for c in res["candidates"] if req.match(c) and c not in res["safe"]]
    if a.json:
        json.dump(res, open(a.json, "w"), indent=1)
    if a.strict and missing:
        print("walker_mcp: --strict: required registers not safe: %s (no XDC written)" % ", ".join(missing))
        return 2
    if a.out:
        if len(insts) != 1:
            print("walker_mcp: the walk module has %d instances (%s): cannot name its cells" % (len(insts), insts))
            return 1
        inst = insts[0]
        with open(a.out, "w", newline="\n") as f:
            f.write("# V2 multicycle on the sequencer walk's command registers. GENERATED by fpga/hls/xdc/walker_mcp.py\n")
            f.write("# from %s (sha256 %s), %s.\n" % (os.path.basename(walk), res["sha256"],
                                                    datetime.date.today().isoformat()))
            f.write("# Valid ONLY for that RTL: these registers load in walk state%d only, and nothing captures a\n"
                    "# value derived from them in the next clock (state%s), so every path from them has >= 2 clocks.\n"
                    % (res["S"], "/".join("%d" % s for s in res["succ"])))
            f.write("# Re-run the script (and its check) after every csynth. %d registers; %d candidates excluded.\n"
                    % (len(res["safe"]), len(res["unsafe"])))
            f.write("set wmcp_inst %s\n" % inst)
            f.write("set wmcp_cells {}\n")
            f.write("foreach r {\n")
            for c in res["safe"]:
                f.write("  %s\n" % c)
            f.write("} {\n")
            f.write("  set c [get_cells -quiet -hier -filter \"NAME =~ */${wmcp_inst}/${r}_reg* && IS_SEQUENTIAL\"]\n")
            f.write("  if {[llength $c] == 0} { puts \"walker_mcp.xdc: no cell for $r (merged or renamed)\" }\n")
            f.write("  set wmcp_cells [concat $wmcp_cells $c]\n")
            f.write("}\n")
            f.write("puts \"walker_mcp.xdc: [llength $wmcp_cells] cells\"\n")
            f.write("if {[llength $wmcp_cells] > 0} {\n")
            f.write("  set_multicycle_path 2 -setup -from $wmcp_cells\n")
            f.write("  set_multicycle_path 1 -hold -from $wmcp_cells\n")
            f.write("}\n")
        print("wrote %s (%d registers)" % (a.out, len(res["safe"])))
    return 0


if __name__ == "__main__":
    sys.exit(main())
