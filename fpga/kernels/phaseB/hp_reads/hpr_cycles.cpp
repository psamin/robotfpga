// Streaming clocks of every -12392 row-unit (QUANT_X / QUANT_W / QUANT_WT / COPY) and SOFTMAX record in the C model
// of the hp_reads units, HPR off (4 lanes, io only) and on (8 lanes, io + hp1).
//   built by run_cycles.sh; hpr_cycles <list.bin> > results/cycles.csv
// Each distinct shape of the list (everything but the addresses) runs once through tb_hpr_quant's / tb_hpr_smx's run3
// (so every number comes from a run that was also checked equal to the unfused unit), with HPR_COUNT on: every
// process loop adds II x iterations to its process's counter. A command's streaming clocks are its busiest
// process's count (the processes of one DATAFLOW region overlap); for the row unit also the reciprocal engines'
// bound (27 clocks per scale over QZ_SC_ENGINES = 4, qz_sr is not instrumented). hp_plan.py adds the contract
// model's per-command / per-item / per-row overheads and the multiplicity of each shape.
#include <cfenv>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <map>
#include <random>
#include <string>
#include <vector>

#include "hpr_quant.h"
#include "hpr_softmax.h"

unsigned long long hpr_cnt[16];
#define HPR_NO_MAIN
namespace tbq {
#include "tb_hpr_quant.cpp"
}
namespace tbs {
#include "tb_hpr_smx.cpp"
}

static unsigned long long maxof(const unsigned long long* c, int a, int b) {
  unsigned long long m = 0;
  for (int i = a; i <= b; i++) m = c[i] > m ? c[i] : m;
  return m;
}

int main(int argc, char** argv) {
  fesetround(FE_TONEAREST);
  if (argc < 2) {
    printf("usage: hpr_cycles list.bin\n");
    return 2;
  }
  FILE* fp = fopen(argv[1], "rb");
  if (!fp) return 2;
  std::vector<uint8_t> buf;
  uint8_t tmp[65536];
  size_t got;
  while ((got = fread(tmp, 1, sizeof tmp, fp)) > 0) buf.insert(buf.end(), tmp, tmp + got);
  fclose(fp);
  const size_t nrec = buf.size() / ctr::REC_BYTES;
  struct Row {
    ctr::Cmd c;
    int mult;
    unsigned long long off[16], on[16];
    bool active;
  };
  std::map<std::string, Row> rows;
  std::vector<std::string> order;
  std::mt19937_64 rng(3);
  for (size_t i = 0; i < nrec; i++) {
    uint32_t f[ctr::REC_FIELDS];
    memcpy(f, &buf[i * ctr::REC_BYTES], ctr::REC_BYTES);
    ctr::Cmd c;
    if (ctr::decode(f, c) != ctr::ST_END) continue;
    const bool q = c.op == ctr::OP_QUANT_X || c.op == ctr::OP_QUANT_W || c.op == ctr::OP_QUANT_WT || c.op == ctr::OP_COPY;
    if (!q && c.op != ctr::OP_SOFTMAX) continue;
    char key[256];
    snprintf(key, sizeof key, "%02x/%u/%u/%u/%u/%u/%u/%u/%u/%u/%u/%u/%u/%u/%u/%u/%u", c.op, c.flags, c.K, c.N, c.B,
             c.s[0].pitch, c.s[0].stride, c.s[2].pitch, c.s[2].stride, c.s[3].stride, c.s[4].stride, c.s[5].stride,
             c.p[1], c.p[2], c.p[3], c.p[4], c.p[5]);
    auto it = rows.find(key);
    if (it != rows.end()) {
      it->second.mult++;
      continue;
    }
    Row r;
    r.c = c;
    r.mult = 1;
    if (q) {
      tbq::run3("cyc", c, 0x8ull << 32, rng, 1, false);
      memcpy(r.off, tbq::g_cnt_off, sizeof r.off);
      memcpy(r.on, tbq::g_cnt_on, sizeof r.on);
      hpq::HP hp;
      hpq::plan(tbq::g_last, hpr::HPR_A_HP1, hp);
      r.active = hp.on;
    } else {
      tbs::run3("cyc", c, 0x8ull << 32, rng, false);
      memcpy(r.off, tbs::g_cnt_off, sizeof r.off);
      memcpy(r.on, tbs::g_cnt_on, sizeof r.on);
      r.active = hpr::hpr_active_smx(tbs::g_last, hpr::HPR_A_HP1);
    }
    rows[key] = r;
    order.push_back(key);
  }
  const long fails = tbq::g_fail + tbs::g_fail;
  printf("op,key,mult,B,N,K,NP,seg,active,stream_off,stream_on,proc_off,proc_on\n");
  for (const auto& k : order) {
    const Row& r = rows[k];
    const ctr::Cmd& c = r.c;
    unsigned long long so, sn;
    char po[200], pn[200];
    if (c.op == ctr::OP_SOFTMAX) {
      so = maxof(r.off, 8, 14);
      sn = maxof(r.on, 8, 14);
      snprintf(po, sizeof po, "fetch0 %llu fetch1 %llu vis0 %llu vis1 %llu cmp %llu div %llu wr %llu", r.off[8], r.off[9], r.off[13], r.off[14], r.off[10], r.off[11], r.off[12]);
      snprintf(pn, sizeof pn, "fetch0 %llu fetch1 %llu vis0 %llu vis1 %llu cmp %llu div %llu wr %llu", r.on[8], r.on[9], r.on[13], r.on[14], r.on[10], r.on[11], r.on[12]);
    } else {
      const uint64_t K = c.K, seg = c.p[ctr::P_SEG];
      const uint64_t nsc = c.op == ctr::OP_COPY ? 0 : c.op == ctr::OP_QUANT_WT ? c.B * K : c.B * c.N * (seg ? K / 64 : 1);
      const unsigned long long srb = nsc * 27 / 4;
      so = std::max(maxof(r.off, 0, 5), srb);
      sn = std::max(maxof(r.on, 0, 5), srb);
      snprintf(po, sizeof po, "rd0 %llu rd1 %llu amx %llu qt %llu mg %llu wb %llu sr %llu", r.off[0], r.off[1], r.off[2], r.off[3], r.off[4], r.off[5], srb);
      snprintf(pn, sizeof pn, "rd0 %llu rd1 %llu amx %llu qt %llu mg %llu wb %llu sr %llu", r.on[0], r.on[1], r.on[2], r.on[3], r.on[4], r.on[5], srb);
    }
    printf("%s,%s,%d,%u,%u,%u,%u,%u,%d,%llu,%llu,%s,%s\n",
           c.op == ctr::OP_SOFTMAX ? "SOFTMAX" : c.op == ctr::OP_QUANT_X ? "QUANT_X" : c.op == ctr::OP_QUANT_W ? "QUANT_W" : c.op == ctr::OP_QUANT_WT ? "QUANT_WT" : "COPY",
           k.c_str(), r.mult, c.B, c.N, c.K, c.p[ctr::P_NP] ? c.p[ctr::P_NP] : c.N, c.p[ctr::P_SEG], (int)r.active, so, sn, po, pn);
  }
  fprintf(stderr, "%zu distinct shapes, %ld check failures (every run also compared with the unfused unit)\n",
          rows.size(), fails);
  return fails ? 1 : 0;
}
