"""The GEMM unit's deadlock model (CONTRACT.md 7, C4): copies the unit's sources into a tree and patches the copies
of int16_linear.h / gemm_contract.h (and softmax_core.h, whose streams the FSTREAM_FUSE=1 qk_softmax tail uses) into
a threaded model: every DATAFLOW process of gemm_item a thread and every FIFO bounded at its HLS depth. tsim_rt.cpp's
watchdog reports a deadlock (no FIFO operation anywhere for WD_MS ms while a process still runs) with every process
and FIFO state. Run by run_tsim.sh, on tb_gemm.cpp, fpga/kernels/phaseB/emit_act/tb_emit_act.cpp (the P_ACT modes)
and, built with -DFSTREAM_FUSE=1, fpga/kernels/phaseB/qk_softmax/tb_qks.cpp (QK_SOFTMAX).

The model is generated from gemm_item itself (timing round 2), so it cannot drift from the pragmas:
  - every `#pragma HLS STREAM variable = X depth = D` of gemm_item gives `X.setup("X", D)` (both #if branches of a
    conditional region are patched the same way, the preprocessor keeps the one that is built);
  - every statement `f(...);` of gemm_item's body after its declarations is one process: `tsim::spawn("f", [&] {..})`,
    and `tsim::join(...)` at the end of the region runs the watchdog;
  - every FIFO variable declared in gemm_item must have a STREAM pragma (asserted).

    python patch.py <fpga dir> <out tree>
"""

import pathlib
import re
import shutil
import sys

src, out = pathlib.Path(sys.argv[1]), pathlib.Path(sys.argv[2])
FILES = ("hls/int16_linear.h", "hls/gemm_contract.h", "hls/float_linear.h", "hls/tb_gemm.cpp", "kernels/contract.h",
         "kernels/phaseB/emit_act/emit_act.h", "kernels/gelu_silu/gelu_silu_tables.h")
OPTIONAL = ("hls/qks_tail.h",)
for f in FILES + OPTIONAL:
    if f in OPTIONAL and not (src / f).exists():
        continue
    (out / f).parent.mkdir(parents=True, exist_ok=True)
    shutil.copyfile(src / f, out / f)
for k in ("gelu_silu", "quantize", "softmax"):  # the unfused act / quantizer modes (tb_emit_act), the softmax core
    (out / "kernels" / k).mkdir(parents=True, exist_ok=True)
    for f in (src / "kernels" / k).glob("*.h"):
        shutil.copyfile(f, out / "kernels" / k / f.name)
d = out / "hls"

# ---------------------------------------------------------------- bounded FIFO classes
RUNTIME = r'''
#include <atomic>
#include <chrono>
#include <condition_variable>
#include <deque>
#include <functional>
#include <mutex>
#include <string>
#include <thread>
namespace tsim {
extern std::atomic<uint64_t> progress;
extern std::atomic<int> aborted;
void reg(void* f, const char* name, size_t (*occ)(void*), size_t cap);
void spawn(const char* name, std::function<void()> f);
bool join(int N, int K, int M, bool bias, bool addd);
// bounded, thread-safe: the HLS FIFO of depth cap (unbounded until setup(), so a sequential caller still runs)
template <class T>
class BFifo {
 public:
  size_t cap = 1u << 30;
  const char* name = "?";
  size_t maxocc = 0;
  BFifo() {}
  explicit BFifo(const char* n) : name(n) {}
  void setup(const char* n, size_t c) {
    name = n;
    cap = c;
    tsim::reg(this, n, &BFifo<T>::occ_of, c);
  }
  static size_t occ_of(void* p) {
    BFifo<T>* f = (BFifo<T>*)p;
    std::lock_guard<std::mutex> l(f->m);
    return f->q.size();
  }
  void write(const T& v) {
    std::unique_lock<std::mutex> l(m);
    while (q.size() >= cap) {
      if (tsim::aborted) throw 1;
      cv.wait_for(l, std::chrono::milliseconds(20));
    }
    q.push_back(v);
    if (q.size() > maxocc) maxocc = q.size();
    tsim::progress++;
    cv.notify_all();
  }
  bool full() {
    std::lock_guard<std::mutex> l(m);
    if (tsim::aborted) throw 1;
    return q.size() >= cap;
  }
  bool write_nb(const T& v) {
    std::lock_guard<std::mutex> l(m);
    if (tsim::aborted) throw 1;
    if (q.size() >= cap) return false;
    q.push_back(v);
    if (q.size() > maxocc) maxocc = q.size();
    tsim::progress++;
    cv.notify_all();
    return true;
  }
  T read() {
    std::unique_lock<std::mutex> l(m);
    while (q.empty()) {
      if (tsim::aborted) throw 1;
      cv.wait_for(l, std::chrono::milliseconds(20));
    }
    T v = q.front();
    q.pop_front();
    tsim::progress++;
    cv.notify_all();
    return v;
  }
  void read(T& v) { v = read(); }
  bool empty() {
    std::lock_guard<std::mutex> l(m);
    if (tsim::aborted) throw 1;
    return q.empty();
  }
  bool read_nb(T& v) {
    std::lock_guard<std::mutex> l(m);
    if (tsim::aborted) throw 1;
    if (q.empty()) return false;
    v = q.front();
    q.pop_front();
    tsim::progress++;
    cv.notify_all();
    return true;
  }

 private:
  std::deque<T> q;
  std::mutex m;
  std::condition_variable cv;
};
}  // namespace tsim
'''
h = (d / "int16_linear.h").read_text()
i0 = h.index("template <class T>\nclass Fifo16 {")
i1 = h.index("};", i0) + 2
h = (h[:i0] + "}  // namespace fstream16\n" + RUNTIME + "namespace fstream16 {\ntemplate <class T>\nusing Fifo16 = "
     "tsim::BFifo<T>;" + h[i1:])
(d / "int16_linear.h").write_text(h)

# the softmax core's streams (used by the fused tail): the same bounded class
sp = out / "kernels" / "softmax" / "softmax_core.h"
s = sp.read_text()
s, n = re.subn(r"typedef hls::stream<(.+), (\w+)> (\w+);", r"typedef tsim::BFifo<\1> \3;", s)
assert n == 6, f"softmax_core.h: expected the 6 hls::stream typedefs (round 3 added WStream), found {n}"
k = s.index("namespace smx {")
s = s[:k] + '#include "../../hls/int16_linear.h"  // tsim::BFifo\n' + s[k:]
sp.write_text(s)

# ---------------------------------------------------------------- gemm_item -> threads
g = (d / "gemm_contract.h").read_text()
m = re.search(r"static void gemm_item\([^)]*\) \{\n", g)
assert m, "gemm_item not found"
b0 = m.end()
b1 = g.index("\n}\n", b0)
body = g[b0:b1].split("\n")
nb, procs, decl_fifos, depths = [], [], set(), {}
pdecl = re.compile(r"^\s+(?:fstream16::)?Fifo16<[^>]+>\s+(.+);$|^\s+smx::\w+Stream\s+(.+);$")
pcall = re.compile(r"^(\s+)((?:[\w:]+)(?:<[^;]*?>)?)\((.*)\);(\s*//.*)?$")
for ln in body:
    md = pdecl.match(ln)
    if md:
        for v in (md.group(1) or md.group(2)).split(","):
            decl_fifos.add(re.match(r"\s*(\w+)", v).group(1))
        nb.append(ln)
        continue
    ms = re.match(r"^#pragma HLS STREAM variable = (\w+) depth = ([\w:]+)", ln)
    if ms:
        depths.setdefault(ms.group(1), set()).add(ms.group(2))
        nb.append(ln)
        nb.append(f'  {ms.group(1)}.setup("{ms.group(1)}", {ms.group(2)});')
        continue
    mc = pcall.match(ln)
    if mc and not ln.strip().startswith(("return", "if", "for", "while")) and "=" not in ln.split("(")[0]:
        ind, fn, args = mc.group(1), mc.group(2), mc.group(3)
        nm = fn.split("::")[-1]
        procs.append(nm)
        nb.append(f'{ind}tsim::spawn("{nm}", [&] {{ {fn}({args}); }});')
        continue
    nb.append(ln)
assert procs, "no process calls found in gemm_item"
missing = decl_fifos - set(depths)
assert not missing, f"FIFOs of gemm_item without a STREAM pragma: {missing}"
nb.append("  tsim::join(it.N, it.K, it.groups * 32, it.bias, it.addd);")
g = g[:b0] + "\n".join(nb) + g[b1:]
(d / "gemm_contract.h").write_text(g)

# the fused tail (qks_tail.h) declares no region of its own; nothing to patch there
print("patched:", len(procs), "process calls", sorted(set(procs)), "| FIFOs", len(depths))
