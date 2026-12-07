// Runtime of the threaded bounded-FIFO model: progress counter, FIFO registry, process runner with a deadlock
// watchdog (no FIFO operation anywhere for WD_MS while some process is still running = deadlock).
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>

#include <atomic>
#include <chrono>
#include <functional>
#include <thread>
#include <vector>

#ifndef WD_MS
#define WD_MS 3000
#endif

namespace tsim {
std::atomic<uint64_t> progress{0};
std::atomic<int> aborted{0};
struct Reg {
  void* f;
  const char* name;
  size_t (*occ)(void*);
  size_t cap;
};
static std::vector<Reg> regs;
void reg(void* f, const char* name, size_t (*occ)(void*), size_t cap) { regs.push_back({f, name, occ, cap}); }
uint64_t items = 0;

bool run_procs_impl(std::vector<std::function<void()>> f, std::vector<const char*> names, int N, int K, int M,
                    bool bias, bool addd) {
  items++;
  const size_t n = f.size();
  std::vector<std::atomic<int>> done(n);
  for (auto& d : done) d = 0;
  std::vector<std::thread> th;
  for (size_t i = 0; i < n; i++)
    th.emplace_back([&, i] {
      try {
        f[i]();
      } catch (int) {
      }
      done[i] = 1;
    });
  uint64_t last = progress.load();
  auto t_last = std::chrono::steady_clock::now();
  bool dead = false;
  while (true) {
    std::this_thread::sleep_for(std::chrono::milliseconds(20));
    bool all = true;
    for (auto& d : done) all = all && d.load();
    if (all) break;
    const uint64_t p = progress.load();
    const auto now = std::chrono::steady_clock::now();
    if (p != last) {
      last = p;
      t_last = now;
    } else if (std::chrono::duration_cast<std::chrono::milliseconds>(now - t_last).count() > WD_MS) {
      dead = true;
      printf("DEADLOCK item %llu: M %d K %d N %d bias %d addd %d\n", (unsigned long long)items, M, K, N, (int)bias,
             (int)addd);
      for (size_t i = 0; i < n; i++) printf("  process %-10s %s\n", names[i], done[i].load() ? "done" : "RUNNING");
      for (auto& r : regs) printf("  fifo %-7s %zu / %zu\n", r.name, r.occ(r.f), r.cap);
      fflush(stdout);
      aborted = 1;
      break;
    }
  }
  for (auto& t : th) t.join();
  regs.clear();
  if (dead) exit(3);
  return true;
}
}  // namespace tsim

namespace tsim {
// patch.py's gemm_item: each process call becomes spawn(name, f); join() runs them (one DATAFLOW region)
static std::vector<std::function<void()>> pend;
static std::vector<const char*> pend_names;
void spawn(const char* name, std::function<void()> f) {
  pend.push_back(f);
  pend_names.push_back(name);
}
bool join(int N, int K, int M, bool bias, bool addd) {
  std::vector<std::function<void()>> f;
  std::vector<const char*> n;
  f.swap(pend);
  n.swap(pend_names);
  return run_procs_impl(f, n, N, K, M, bias, addd);
}
}  // namespace tsim
