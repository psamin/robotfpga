# emit_amax: GEMM absmax output + quantize-on-load X (phase B), integration plan

Status: 2026-11-21, branch `fpga/int16-engine`. Owner of this directory: the emit_amax phase-B agent. Nothing here
ran on the board, and Vivado was not run. Every number is labelled:

- **measured**: a run made today, with its command in section 9;
- **HLS**: a Vitis HLS 2022.2 csynth estimate (xck26-sfvc784-2LV-c);
- **model**: `contract_plan.py`'s cycle model, extended by `plan_amax.py`;
- **est.**: an estimate.

The patch is against the integrator's files as of 20:05 (sha256 in section 8). Re-run `make_patch.py` whenever they
change. It stops and names the anchor if a region it touches has moved.

## 0. Result

**What it does.**

- The producer GEMM's store writes, next to Y, the absmax of every (row, segment) of the bits it writes.
- The consumer GEMM's X loader takes FP32 rows plus those absmax parts. It quantizes the rows to int16 with the
  contract quantizer (CONTRACT.md 2.1) and sends `s_tok = s * 2^p4` itself.
- The QUANT_X command between the two GEMMs is gone.

| item | value |
|---|---|
| exactness | **bit-exact** with the unfused sequence: producer -> QUANT_X (the row unit's `qz::row_mode`) -> int16 GEMM. Measured on random chains, all the -12392 shapes and 53 blocks of real policy rows. Whole-DDR-image compare, 0 differing bytes |
| policy (3 frames of -12392) | fused == unfused **bitwise** on all 3 frames. Error vs `ref_chunk_raw`: 0.001291 / 0.000153 / 0.000158 (T-P1 targets: <= 0.006 and <= 2e-4). Every fused call: 0 q and 0 scale mismatches over 61.4 M values |
| records per chunk | 2,701 -> 2,486: 227 of 236 QUANT_X removed, +12 from splitting the vision Q.K^T per image |
| time saved per chunk, alone (model) | **15.46 ms at 214.3 MHz** (3.313 M clocks); 13.25 ms at 250 MHz; 17.67 ms at 187.5 MHz |
| DDR traffic saved per chunk, alone (model) | **70.5 MB** (4.365 -> 4.295 GB) |
| with phase B emit_act (its 197 QUANT_X(act) go too) | **+32.06 ms more at 214.3 MHz** (27.48 at 250), -149.3 MB more. Total with emit_act: about 47.5 ms |
| HLS cost (probe of the two changed processes, fused - baseline, 4.67 ns) | **DSP -2** (0 added), **LUT +18,503**, FF +12,323, BRAM18 +4, URAM 0. All loops at their target II (II = 1 for every new loop) |
| HLS clock | est. 3.457 ns (**289 MHz**) at both 4.67 and 4.0 ns targets (baseline probe: 3.409 / 2.92 ns). Inside the contract gate of <= 3.6 ns at a 4.0 ns target |

**Reading.**

1. The fusion is exact and adds no DSP. Its price is LUT and FF:
   - +18.5k HLS LUT, about 15.8 % of the device;
   - +12.3k FF.

   The merged-top csynth of 20:05 (`float_hls_i16seq_nbx2_int16seq_v1`) is already at 135 % LUT and 94 % FF. So this
   fusion fits only if area is recovered elsewhere first.
2. Alone it buys 15.5 ms at 214 MHz, about 1.8 % of F. **Most of its value comes with emit_act**: about 47.5 ms in
   total.
3. The LUT goes into the loader's quantizer:

   | block | HLS LUT |
   |---|---|
   | 4 lanes of the contract quantizer, products in fabric | 11.5k (the products alone: 6.1k) |
   | per-row divider and scale | 3.7k |
   | absmax-part reduction | 1.1k |
   | the store's absmax | 2.0k |

   Cheaper variants were synthesized; section 6 has the table. With 12 DSP allowed, the quantizer products move to
   DSP and the cost becomes +12.7k LUT.

## 1. Record fields (contract 1.0 + reserved space; proposed 1.1)

Every new field lives in space that 1.0 requires to be zero:

- a GEMM parameter other than p2 / p3 is ME_PARAM in 1.0;
- slot H is ME_SLOT in 1.0.

So a 1.0 bitstream rejects a fused record with a mode error and never runs it wrong.

| field | op | meaning | rules (validate_hw unless marked host) |
|---|---|---|---|
| **p7 = P_AMX_SG** | GEMM (producer) | 0: no absmax output. Else: groups (32 columns) per absmax segment. P_AMX_SG = M/32 means one segment, the whole row | `sg <= M/32`. With row groups (p2 = R != 0): `sg == M/32` and `R % 4 == 0`. **Host only** (a divider): `(M/32) % sg == 0` and `(M/32)/sg <= AMX_NS_MAX = 64` |
| **slot H** | GEMM with P_AMX_SG | absmax parts out (FP32 bits = the 31 magnitude bits, sign 0): part p of output row t at `H.addr + b*H.stride + p*H.pitch + 4*row`. R = 0: p = segment, row = t. R != 0: p = t / R, row = t % R | aligned. `H.pitch >= 4*pad4(rows of a part)` when there is more than one part. addr < 2^40. Host: extent end <= 2^40. Slot H must be zero without P_AMX_SG (ME_SLOT) |
| **p8 = P_XQ** | GEMM (consumer) | 0: X is int16 rows (1.0). n = 1..64: slot A holds **FP32 rows** (pitch >= 4K). Slot F holds n absmax parts, part j of row n at `F.addr + b*F.stride + j*F.pitch + 4n` (pad4(N) values each) | `P_XQ <= AMX_PARTS_MAX = 64`. A is checked with 4K bytes a row. `F.pitch >= 4*pad4(N)` when n > 1. Host: extent ends <= 2^40 |
| **p4 = P_SHIFT** | GEMM with P_XQ | stored `s_tok = s * 2^p4` (quant_int16.h `stored_scale`: a zero row gives 1.0, a non-finite absmax is stored as itself) | -8..8; must be 0 without P_XQ |

**Coordination of the reserved space with the other phase-B patches** (read from their directories, 20:30):

- emit_act takes GEMM **p6 = P_ACT**. emit_amax takes p7, p8 and p4. They do not overlap.
- qk_softmax uses slot H for its new opcode 0x41 only. Here slot H belongs to OP_GEMM: no clash.
- Flags: no flag bit is free in 1.0 (all 16 are used or retired), so parameters carry the modes.

**Version.**

- Recommended: bump CONTRACT_VERSION to 1.1 (qk_softmax proposes 0x00010100 too). A 1.1 list then fails on a 1.0
  bitstream at its first record (BAD_VERSION), not mid-list at the first fused GEMM.
- The patch itself does not change the version word (`patch_contract.diff` leaves it as is). That decision belongs to
  the integrator and the contract owners.

## 2. The absmax side buffer and the rules that make the fusion exact

**What one part holds.** The store takes the absmax of a part over exactly the FP32 bits it writes:

- after bias, D or F_ACC;
- after any emit_act activation;
- after FTZ.

So the part equals what QUANT_X would compute from DDR for the same columns.

**How rows map to parts.**

- **Across the groups of a tile.** A token's row is spread over the 32-column groups of its tile. The store keeps a
  running absmax per row of the tile (64 entries, LUTRAM) across the groups of the current segment. After the
  segment's last group it packs 4 rows per word and writes the word in an extra clock.
- **Across tiles.** A row never spans tiles: a tile is a range of 64 tokens.
- **Rows >= N.** In the last word of a part, the lanes of rows >= N are 0. A consumer therefore sees `s = 1.0` there,
  the same as QUANT_X's pad lanes.
- **Across items and row groups** (P.V: 5 items x 3 row groups of 64 columns): every (item, row group) writes its own
  part. The consumer takes the max over `P_XQ` parts.
- **Across commands:**
  - Two producer commands may write disjoint row ranges of the same part vectors. Example: vision P.V, one command per
    image, with H offset by 4*256 B.
  - **Only the last writer of a value may carry P_AMX_SG.** Example: the expert self-attention's pv0, then pv1 with
    F_ACC. Only pv1 carries P_AMX_SG, because its output is the final one.

**Builder rules** (`plan_amax.py` follows them; a later list validator should check them):

| # | rule | why |
|---|---|---|
| B1 | The consumer's K columns are exactly the union of the producer parts it reads, or any extra producer columns are exact zeros | a = max over those columns. Example: a_in Mp = 736 -> t_in K = 720. The 16 pad columns are 0 because their W rows, bias and D are 0 (CONTRACT.md 1.1) |
| B2 | Only the last command that writes a value carries P_AMX_SG (F_ACC chains, K-split ACC) | the absmax must be of the final value |
| B3 | Nothing writes the producer's C columns between the producer and the consumer. ROPE in place breaks this, so the cross k.in is not fused | the parts must describe the bits the consumer reads |
| B4 | x_t at step 0: the host writes the absmax of the noise rows (50 values) to the x_t part vector | the producer is the host |
| B5 | The vision Q.K^T becomes one GEMM per image: 12 items, X stride 256 B into the qkv rows, F = the head's part | its X items (2 head + img) are not one linear stride over FP32 rows |

**The -12392 sites** (`plan_amax.py`; the per-site net saving is at 214.3 MHz):

| site | n | producer (P_AMX_SG, H) | consumer (P_XQ, F) | net ms |
|---|---|---|---|---|
| vision Q | 12 | qkv, M = 2304, sg = 2 (36 head segments). H pitch = 4*512 | Q.K^T per image, B = 12, A = QKV + img*256*9216, stride 256. F = H + 4*256*img, stride 2048. p4 = -3 | 4.80 |
| vision o.in | 12 | pv per image, 12 items, R = 0, sg = 2. H = H0 + 1024*img, stride 2048 | o_proj, 12 parts, pitch 2048 | 5.27 |
| LM o.in | 15 | pv, 5 items, R = 48, sg = 2. H pitch 192, stride 576 | o_proj, 15 parts, pitch 192 | 0.39 |
| expert o.in | 160 | cross pv / self pv1 (F_ACC), R = 52, sg = 2. H pitch 208, stride 624 | o_proj, 15 parts, pitch 208 | 4.69 |
| x_t | 10 | a_out + Euler (F_ACC), sg = 1. Step 0: the host | a_in, 1 part | 0.02 |
| a_emb | 10 | a_in, Mp = 736, sg = 23 | t_in K = 720, 1 part | 0.21 |
| cross v.in | 8 | LM odd qkv, M = 1600, sg = 10 (5 parts) | v_proj, F = part 4 (columns 1280..1599) | 0.09 |
| not fused | 9 | conn.in (COPY producer); cross k.in (ROPE in place) | | |

## 3. Hardware changes (all in `fpga/hls/gemm_contract.h`; `dequant_ep`, `xpose`, `load_w` and `compute16` unchanged)

The unified diff is `patch_gemm_contract.diff`: 509 lines, 336 added and 68 removed. The patched file is
`patched/hls/gemm_contract.h`. New file: `fpga/kernels/phaseB/emit_amax/emit_amax.h`. It holds the absmax helpers,
the fabric copy of the quantizer element step, the row-scale bank entry and the absmax word walker. It is included
after contract.h and needs `-I fpga/kernels/quantize`, which the seq build already passes in `run_float_hls.tcl` and
the seq shim makefile.

| function / record | change |
|---|---|
| `Item` | + `asg, ha, hp` (producer), `xq, fpp, shift` (consumer) |
| `XGen` | + `bt` (block of the tile: the scale-bank row is `bt*32 + a`). The walk is factored into `x_next` (unchanged steps) |
| `load_io` | One loop `t = -1 .. ntiles-1`. Iteration t = -1 is the prologue: s_tok(0), X(0) as one credit run of step 1, then s_row and bias. **The int16 path's io read order is unchanged**: s_tok(0), X(0), s_row, bias, then per tile s_tok(t), D(t, g), slice g of X(t+1). The point of the one loop: the quantizer and the divider each have **one call site**. With two sites HLS built two copies of each, so the first csynth was +25k LUT. With P_XQ, iteration t first reads tile t+1's absmax parts and fills its bank (`xq_scales`); X units go through `xq_run`; the s_tok words come from the bank |
| `xq_scales` (new) | `xq_am`: max over P_XQ parts, 16 words a part, II = 1. `xq_sc`: one row a clock through `scale_bits`, the unrolled restoring divider (`recip_unrolled`) and `stored_scale` into a 2 x 64-row bank (BRAM, 84 bits a row) plus the s_tok words (LUTRAM). AMX_RECIP = n uses n iterative engines instead (section 6) |
| `xq_run` (new) | II = 1 and AMX_QL FP32 values a clock: 4 = one io word a clock. **A live unit** reads the chunk's kc/4 words (16 at most, never past the row's K values) and sends 8 int16 words. **A unit of a token n >= N** reads nothing and sends 8 zero words in 8 clocks. Control (live, last, write) sits outside the datapath, and there is **one** `xr` write site: two write sites at different latencies forced II = 12 in csynth v2. The int16 lanes are packed at constant positions: a variable-index `set16` into a 128-bit word cost 8 x 423-LUT barrel shifters in v1 |
| `store` | Word-level loop at II = 1: one io word a clock, as the 1.0 loop of 8-word units at II = 8. It takes the running absmax of every unit (4 lanes, then a 1-clock running compare), keeps a row-absmax RMW in LUTRAM across the groups of a segment (`DEPENDENCE ... inter true distance = 4`) and writes one absmax word per 4 rows. The address walker is 40/18/15-bit (`famx::AWalk`), from the contract limits. One io write site. Extra clocks: `segments * ceil(rows/4)` per tile |
| `plan_item` | + `hoff` argument: `b*H.stride` kept as a running sum by `gemm_unit`, so no new multiplier |
| `gemm_unit` | the items loop keeps `hoff` |

**Contract files.**

- `patch_contract.diff` (contract.h): SLOT_H comment, P_AMX_SG = 7, P_XQ = 8, AMX_NS_MAX, AMX_PARTS_MAX, and the GEMM
  branch of `validate_t` (section 1).
- `patch_contract_py.diff` (contract.py): the same `validate` rules. contract.py parses the new constants from
  contract.h.
- Cross-checked on the fused -12392 list: patched C++ validate and validate_hw, patched contract.py, and
  `plan_amax.validate_amax` agree on all 2,486 records (all valid). The 2,701 unfused 1.0 records all stay valid.

**Composition with emit_act** (its `merge_emit_amax.py` already merges onto these patched files):

- The store's words per unit become `it.yu` (4 for EPI_SILU_MUL) and its column offset `g*it.yu*16`. The absmax is
  then over the activation's output bits, which is what QUANT_X(act) reads. A segment of sg groups covers sg*16
  output columns.
- `amem`'s true dependence distance of 4 covers yu = 4.
- emit_act's base snapshot is the 19:57 version of gemm_contract.h (1bf960e7). This patch is on the 20:05 version
  (ed8711a8). Their merge starts from this patched file, so the merged tree carries the newer integrator code.

**qk_softmax.** It replaces Q.K^T + SOFTMAX with opcode 0x41, which reads int16 Q. If it is integrated, the vision Q
site (4.80 ms) needs either P_XQ in that opcode's loader or stays unfused. The other sites are unaffected.

## 4. Deadlock and ordering

- **FIFO order unchanged.** In every DATAFLOW FIFO, `load_io` writes the same words in the same order as in 1.0, with
  P_XQ or without (a dead unit sends 8 words in both paths). The new work adds io reads: the absmax parts before a
  tile's s_tok words, and the FP32 X words. It adds no FIFO operation, so the token order on every FIFO equals 1.0's.
- **Store.** It reads `ys` in 1.0's order. Its absmax words are extra io writes, with no new FIFO. So no new
  wait-for cycle can form.
- **Host model limits.** The host C model runs the processes one after another with unbounded FIFOs. It does not test
  bounded-FIFO deadlock: that is the argument above (the contract's dfsim-style threaded model was not built for the
  GEMM unit).
- **R-ORD.** The absmax parts are written by the producer's store on io and read by a later command on io: the same
  master, in list order (CONTRACT.md 3.3). The unit returns after its last write response, as 1.0 does.

## 5. Time and DDR per -12392 chunk (model; `plan_amax.py`, DDR 14 GB/s, as `contract_plan.py`)

**Model terms added** to `contract_plan.gemm_item_clocks`; without the new parameters it reproduces
`contract_plan.py` exactly (asserted):

- consumer X load: 16 clocks per live unit (64 values) at QL = 4, 8 per dead unit;
- the absmax parts and the scale bank: `16*parts + 64 + 40` clocks per tile;
- X DDR at 4 B a value;
- producer: `segments*ceil(rows/4)` store clocks and 16 B per absmax word.

| clock | F before | F after | saved | records | DDR GB | T (+60 ms) | 1 in flight (2T <= 1.633 s) |
|---|---|---|---|---|---|---|---|
| 214.3 MHz (300*5/7) | 0.8448 s | 0.8293 s | **15.46 ms** | 2,701 -> 2,486 | 4.365 -> 4.295 | 0.905 -> 0.889 s | -0.176 -> -0.145 s |
| 250 MHz | 0.7243 | 0.7111 | 13.25 | | | 0.784 -> 0.771 | +0.065 -> +0.091 |
| 187.5 MHz | 0.9655 | 0.9478 | 17.67 | | | 1.025 -> 1.008 | -0.418 -> -0.382 |

**By mode at 214.3 MHz** (`results/plan_ql4_r0.txt` has every clock):

- QUANT_X: 236 records, 23.37 ms -> 9 records, 1.08 ms;
- GEMM (linear): +5.86 ms;
- GEMM (attention): +0.97 ms;
- net: -15.46 ms.

**With emit_act** (its 197 QUANT_X(act) after GELU / SILU_MUL in the emit), at 214.3 MHz:

| act site | n | QUANT_X(act) ms | consumer + ms | net ms |
|---|---|---|---|---|
| vision fc1 -> fc2 | 12 | 22.17 | +1.38 | 20.78 |
| LM gu -> down | 15 | 2.07 | +1.02 | 1.05 |
| steps t_in -> t_out | 10 | 0.45 | +0.25 | 0.21 |
| expert gu -> down | 160 | 19.67 | +9.65 | 10.02 |
| **total** | 197 | 44.36 | +12.29 | **32.06** (DDR -149.3 MB) |

The producers' absmax words cost 0.00 ms in the model: the store is not the binding term at these K. Together with
the 15.46 ms of the 1.0 sites: **about 47.5 ms at 214.3 MHz.**

## 6. Resources (HLS) and the cheaper variants

**The probe.** `hls/amx_top.cpp` holds `load_io` + `store` in their DATAFLOW region, behind a DDR record fetch,
`decode`, `plan_item` and the items loop. It is built once from the snapshot (baseline) and once from the patch; the
difference is the patch. DSP: the probe's 16 baseline DSPs are already in the integrator's code:

- `RowWalk::start`'s `(t0 / R) * P1` and `(t0 % R) * pitch` (64-bit products, 3 DSP each, in load_io and store);
- the loop-bound products: load_io's unit count and the store's `groups * nv`.

The patch's -2 DSP is the store's `groups * nv`: the word-level loop has no trip count. HLS turns `plan_item`'s
`b * stride` into a running sum (no DSP).

| variant (4.67 ns unless noted) | dLUT | dFF | dDSP | dBRAM18 | est. clock | saved, alone @ 214 | saved with emit_act @ 214 |
|---|---|---|---|---|---|---|---|
| **default: QL = 4, unrolled divider** | **+18,503** | +12,323 | **-2** | +4 | 3.457 ns | **15.46 ms** | **+32.06 ms** |
| same at 4.0 ns | +18,578 | +12,442 | -2 | +4 | 3.457 ns | | |
| QL = 4, 1 iterative divider (AMX_RECIP = 1) | +16,580 | +10,631 | -2 | +4 | 3.457 ns | 11.78 | +30.62 |
| QL = 4, 2 iterative dividers (model only, not synthesized) | | | | | | 13.73 | +31.38 |
| QL = 2, unrolled divider | +15,456 | +11,934 | -2 | +4 | 3.636 ns | 2.95 (all sites), 7.88 (vision sites only) | +7.73 |
| QL = 2, 2 iterative dividers | +14,959 | +10,750 | -2 | +8 | 3.636 ns | 0.92 (all), 6.56 (vision only) | +7.05 |
| QL = 4, products on DSP (AMX_QDSP = 1; **breaks the no-DSP rule**) | +12,716 | +12,066 | **+10** | +4 | 3.457 ns | 15.46 | +32.06 |

**Which source each row was synthesized from.**

- The default rows (4.67 and 4.0 ns) are the final source: `hls/run_final.bat`, `results/hls_final.{txt,json}`. That
  source declares the true dependence distances on `amem` (4) and `am` (16). With them, HLS's "false inter
  dependency" warnings are gone, and the numbers are identical to the run before that pragma change (v3).
- The QL = 2, AMX_RECIP and AMX_QDSP rows were synthesized from the v3 source (`inter false` on those two arrays).

**Where the default's LUT goes** (fused report):

| block | HLS LUT |
|---|---|
| `xq_x` (4 quantizer lanes, of which the fabric products 4 x (760 + 711 + 62) = 6.1k) | 11,549 |
| `xq_sc` (divider and scale) | 3,702 |
| `xq_am` | 1,084 |
| the store's absmax + word-level loop | +2,032 over its baseline |

**Reading.**

- Two lanes do not pay: the expert / LM sites have 1 tile, so the X load is serial and FP32 X at 2 values a clock
  loses. Only the vision sites stay positive at QL = 2.
- The iterative divider saves 1.9k LUT for 3.7 ms of the standalone saving.
- With 12 DSP to spare, AMX_QDSP = 1 is the cheapest exact form: 5.8k LUT less.

## 7. Verification (measured; commands in section 9)

| check | result |
|---|---|
| Q: `famx::quant_elem_fab` (fabric) vs `qz::quant_elem` vs `ctr::ref::quant_elem`, and the scale path vs `ctr::ref::quant_row` | 200,000 rows / 12.8 M values a seed, 2 seeds (139k saturating, 214k exact ties): **0 / 0 / 0 mismatches** |
| V: the new validate rules | 20 cases: pass |
| R: regression with the new fields at 0. tb_gemm's random 1.0 commands (items, row groups, bias, D, D == C, F_ACC, N % 32, K % 64) on the patched unit vs ctr::ref, whole image, 2 DDR bases | 200 commands a seed: **all bit-exact** |
| C: -12392 shapes (pv -> o_proj Tq 45 / 50, pv0 + pv1 F_ACC, vision pv x 2 -> o_proj, vision qkv -> Q.K^T with p4 = -3, a_in -> t_in 736/720, a_out + Euler -> a_in, LM qkv part 4 -> v_proj), 2 bases. Fused vs unfused (QUANT_X = `qz::row_mode`, the row unit's mode function) vs the contract text (`ref_gemm` with quant_row) | all **bit-exact**; producer image == ref + absmax parts (nothing else written) |
| C: random chains (segments, row groups, items, ACC, ADD_D, shift, N > 64, partial last word) | 120 a seed (1 skipped as invalid in seed 2): all bit-exact. Coverage seed 1: segments > 1: 36, row groups 30, items 22, ACC 21, ADD_D 49, shift 36, N > 64: 17 |
| C: real rows (policy dumps, frame 0: vision out_proj, LM / expert o_proj, action_in_proj, cross v_proj inputs; 53 blocks) | all bit-exact |
| L: the fused list through patched C++ decode / validate / validate_hw | 2,486 records, 0 invalid; 239 GEMMs with P_XQ, 237 with P_AMX_SG |
| builds | default, FSTREAM_CHAOS = 30, NBX = 1, AMX_QL = 2, AMX_RECIP = 1, AMX_QL = 2 + AMX_RECIP = 2: **all PASS**. Full runs: 8 of 8 (4 builds x 2 seeds); final quick runs of all 6 builds |
| mutation (`mutants.sh`) | 11 of 13 mutants killed. The 2 survivors cannot change an output: (a) round-half-even at the first 24-bit rounding of X/S: an exact tie there needs X >= 2^24, impossible; (b) `live = true` for rows n >= N: their sums never leave the dequantizer. That guard only keeps reads inside the item's extent; a host model cannot observe it (checked by inspection) |
| policy (`policy_check.py`) | see section 0 |

## 8. Files and hashes

**Base files of the patch** (sha256): `fpga/hls/gemm_contract.h` ed8711a8..6253; `fpga/kernels/contract.h`
70a114fe..212f; `fpga/kernels/contract.py` 6abf96e0..2246. `make_patch.py` prints them on every run.

| file | what |
|---|---|
| `emit_amax.h` | new header: absmax helpers, the fabric quantizer element step, the scale-bank entry, the absmax word walker; options AMX_QL, AMX_RECIP, AMX_QDSP |
| `make_patch.py` | applies the patch to the integrator's files: `patched/hls/gemm_contract.h`, `patched/kernels/contract.{h,py}`, `patch_*.diff` |
| `patch_gemm_contract.diff`, `patch_contract.diff`, `patch_contract_py.diff` | the unified diffs |
| `tb_amax.cpp`, `tb_rowmode.cpp`, `build.sh`, `mutants.sh` | the host testbench, the row unit's QUANT_X in its own TU, the builds, the mutation check |
| `plan_amax.py` | the fused -12392 list, its validation, the time / DDR model, the emit_act act-site terms |
| `policy_check.py` | the full-policy check (uses `fpga/kernels/quantize/check_policy.py` read-only) |
| `hls/amx_top.cpp`, `hls/run_hls.tcl`, `hls/run_*.bat`, `hls/hls_summary.py` | the csynth probe and its runs |
| `results/` | logs: `tb_full.log`, `mutants.log`, `policy_check.{log,json}`, `plan_*.{txt,json}`, `hls_final.{txt,json}` (and `hls_v3.*`), `fused_list.bin`, `real_rows.bin` |
| `hls/old_v1/` | the reports of the first two fused csynths (v1: unregistered fabric products, 34.8 MHz; v2: II = 12): the history behind section 3's notes |
| `BASELINE.sha256` | the base files' hashes and the final outputs' hashes |

`git apply --check` passes for all three diffs against the working tree (checked only; nothing applied).

## 9. Commands

```
cd fpga/kernels/phaseB/emit_amax
python make_patch.py                         # patched/ + patch_*.diff from the integrator's current files
sh build.sh                                  # Vitis MinGW g++, clean PATH; 6 builds in build/
build/tb_amax.exe --seed 1 --real results/real_rows.bin --list results/fused_list.bin
sh mutants.sh <scratch dir>
C:\kp\lerobot-venv\Scripts\python.exe plan_amax.py --ql 4 --recip 0 --mhz 214.2857 250 187.5 --out results/fused_list.bin
HF_HUB_OFFLINE=1 C:\kp\lerobot-venv\Scripts\python.exe policy_check.py --json results/policy_check.json --dump results/real_rows.bin
cmd /c hls\run_all.bat   (baseline + fused, 4.67 / 4.0 ns), hls\run_final.bat, hls\run_recip.bat, hls\run_qdsp.bat
python hls/hls_summary.py
```

## 10. Not verified / unknown

- **Post-route area and timing.** Vivado was not run. The contract's HLS-to-route factor for integer and fabric logic
  is 1.0 (est.). The fabric multipliers' real LUT count after place and route is unknown.
- **The merged float_top with this patch.** Not synthesized here (the integrator owns that run). In particular,
  whether the merged top can absorb +18.5k LUT / +12.3k FF.
- **Bounded-FIFO deadlock.** Argued in section 4, not simulated.
- **The model's terms.** The consumer's first-tile X load is serial (as contract_plan assumes). The +40-clock scale
  latency is read from the csynth pipeline depths.
- **DDR behaviour.** DDR bandwidth, burst efficiency of the store's single absmax words, and the io port's behaviour
  with both are unmeasured.
- **The board.** Nothing ran on the board.
- **The a_emb site in torch.** The policy check does not patch a_emb -> t_in: the torch harness quantizes the
  1,440-wide [a_emb | t_emb] input of action_time_mlp_in as one row, where the contract list quantizes the 720 a_emb
  values alone. It is bit-exact in the C++ chains (shape a_in -> t_in 736 -> 720).
