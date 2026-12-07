# qk_softmax: Q·K^T and softmax as one command (phase B)

Status 2026-11-21 22:30, branch `fpga/int16-engine`, against contract 1.0 (`fpga/kernels/CONTRACT.md`) and the
integrator's tree as of 22:03 with phase B emit_act merged (`fpga/hls/gemm_contract.h` sha256 `5c537079…`; every
file this builds on is snapshotted in `snap/`, `SHA256SUMS`). The fusion was rebased twice today onto the
integrator's changes (the xpose timing fix, then the emit_act merge) and fully re-tested each time. Host runs and
Vitis HLS csynth only: nothing here ran in Vivado, in co-simulation or on the board.

How sources are labelled: **measured** = a run made today with the command in section 8; **HLS** = a Vitis HLS
2022.2 csynth estimate for xck26-sfvc784-2LV-c; **est.** = an estimate of a model.

## 0. Result

| question | answer | source |
|---|---|---|
| exactness | **Bit-exact** with the contract 1.0 pair (GEMM Q·K^T, then SOFTMAX): the same FP32 scores (the GEMM's own dequantizer) and the same row arithmetic (the SOFTMAX unit's own `compute` and `divider`) | measured, sections 4-5 |
| full policy, -12392, 3 frames (the whole chunk list through the integrated C model) | 2.028e-4 / 2.114e-4 / 1.112e-4 against `ref_chunk_raw`, identical to the unfused list; 2,514 records, 0 differing from the golden executor; x_t bit-equal | measured, `results/e2e_fused.json` |
| saved per chunk at 214.3 MHz | **27.1 ms** (F 0.824 → 0.797 s on the emit_act list); 35.1 ms with engine change E-7 | est., section 6 |
| saved DDR traffic per chunk | **249 MB** (the 374 attention records' 362 MB become 187 records' 113 MB) | est., section 6 |
| records per chunk | 2,701 → 2,514 (187 SOFTMAX records gone) | measured, `contract_plan.py --fuse-qk` |
| continuity at 214.3 MHz | with emit_act: T = 0.857 s, still 0.040 s over 0.817 with 1 in flight. **With E-7 as well: continuous with 2 in flight** (F + T = 1.624 s <= 1.633, +0.009 s). Without this fusion neither holds | est., section 6 |
| DSP | **+0 net**: the tail's 10 are the SOFTMAX unit's 8 + its 2-DSP prologue, moved; retiring the standalone SOFTMAX unit frees 10. The new validate branch uses none (its port-size product is shift-and-add) | HLS, section 3 |
| LUT, BRAM, URAM | about **+5.8k HLS LUT** net (+12.5k in the GEMM unit, +1.8k validate branch, −8.5k SOFTMAX unit); −4 BRAM18; **+4 URAM** (the score buffer; 52 of 64) | HLS, section 3 |
| clock | the fused unit's estimate equals the base unit's (3.681 ns at a 4.67 ns target: the integrator's xpose path); every loop of the fusion II = 1 with slack >= 0 at 4.67 and 4.0 ns | HLS, section 3 |

## 1. What the command does

For one attention item (one KV head with its G = 3 query heads stacked as rows, or one vision head):

```
 load_io --X--> xpose --> compute16 --es--> dequant_ep --ss--> sbuf ==sxs/smx==> smx::compute --eq--> store --> P rows
    |                                       (4 lanes:            |  score buffer    (SOFTMAX unit,  --sq--> divider --rq--^  + scales
    +--rs: rank_k, rank_q(t)------------------------------------>+  2 x 64 rows x    unchanged)
                                            fl(acc) s_row s_tok)    256 keys, URAM
```

- The engine computes the scores of a tile of 64 query rows (the engine's tile, NTT = TB × NBX) group by group of
  32 keys, exactly as for a GEMM. The dequantizer (`dequant_ep`, the GEMM's own, 4 FP32 per clock) applies
  `fmul(fmul(fl(acc), s_row), s_tok)`. The 1/8 rides in Q's scale (p4 = −3), as in contract 1.0.
- Instead of going to the store, the scores go to **sbuf**. It writes each 4-score word with its 4 visibility bits
  (`0 <= rank_k[key] <= rank_q[row]`, int32) into a ping-pong score buffer and keeps each row's running max over the
  visible keys (33-bit total-order keys, as the SOFTMAX reader). When a tile is complete it drains it row by row:
  first the max, then the row's L/4 words. That is the stream format of the SOFTMAX unit's reader.
- `smx::compute` and `smx::divider` (fpga/kernels/softmax/softmax_core.h) are used unchanged: q =
  `((2 e23 >> I) + 257) >> 9`, the scale `RN(1 / Σq)`, a fully masked row q = 0 with scale 1.0, rows [N, NP) zero
  with scale 1.0.
- The store writes the P rows and the scale vector with the SOFTMAX writer's burst pattern.
- Only int16 P and the FP32 scales leave the chip. The fill of tile t + 1 overlaps the drain and softmax of tile t.

GQA, masks and padding are those of contract 1.0 section 5, unchanged: item j = KV head j, row t = g·TqP + i,
rank_q per stacked row, rank_k per key (stride 0 = one vector for all items), Mk = pad32(keys).

## 2. Record: opcode QK_SOFTMAX = 0x41

| field | content |
|---|---|
| op, flags | 0x41; **F_QOUT** (required), F_MASK, F_YIELD. No other flag (F_BIAS, F_ACC, F_ADD_D give ME_FLAGS) |
| M | L keys = Mk = the KW blob's rows: 32..256, M % 32 == 0 (the GEMM's M and the SOFTMAX's K of the pair) |
| K | head dim = the reduction: 8..4096, K % 8 == 0 (the GEMM's K) |
| N, B | query rows per item, items (one per KV head) |
| p0 | score multiplier, FP32 bits (1.0 in the list), as SOFTMAX |
| p5 | NP: P rows written; rows [N, NP) are zero with scale 1.0 (0 = N), as SOFTMAX |
| other params | 0 (ME_PARAM); so the GEMM's p6 `P_ACT` (emit_act) is always off |

| slot | QK_SOFTMAX | the pair's slot it replaces |
|---|---|---|
| A | Q int16 rows, K values | GEMM A |
| B | KW blob, port pitch | GEMM B |
| C | P int16 rows out, L values | SOFTMAX C |
| D | rank_q int32 [pad4(N)] (F_MASK) | SOFTMAX D |
| E | rank_k int32 [L] (F_MASK; stride 0 = shared) | SOFTMAX E |
| F | P scales out, FP32 [pad4(NP)] | SOFTMAX F |
| G | s_tok of Q, FP32 [pad4(N)] | GEMM F |
| H | s_row of K, FP32 [M] | GEMM E |

- Every slot keeps the role it has in SOFTMAX. The GEMM's two scale inputs move to G (GEMM-only in 1.0) and H (the
  slot contract 1.0 keeps unused). No flag bit is needed, and none is free: all 16 are used or retired.
- Validation (`validate_qks_t`, called from `validate_t`): the GEMM rules for A and B, the SOFTMAX rules for C, D,
  E and F, the s_tok rule for G, the s_row rule for H; unused slots zero (ME_SLOT). 19 new vector cases in
  `contract.py` (every ME code of the branch); C++ == Python for validate and validate_hw (`tb_contract`, 71 cases).
- **ME_UNIT = 7** (new): "the opcode's unit is not in this bitstream". A fused build without the SOFTMAX unit
  returns it for OP_SOFTMAX and touches nothing.
- **Contract version: no bump needed for safety.** An old bitstream given a fused list stops at the first
  QK_SOFTMAX with ST_BAD_OPCODE (decode); a fused bitstream given an old list stops at the first SOFTMAX with
  ST_MODE_ERROR / ME_UNIT. Neither touches memory. Bumping to 1.1 is the contract owner's call; the tested patch
  keeps 1.0.
- Sequencer: `unit_of(OP_QK_SOFTMAX) = U_GEMM`. The opcode has one dispatch site, the GEMM unit's.

## 3. Hardware cost and clock

Csynth runs (HLS, `run_qks_hls.tcl`):

- `base`: the integrator's GEMM unit as snapshotted;
- `fused`: the fused unit;
- `tail`: the tail alone, with stream inputs.

`base` and `fused` sit behind the same one-command stand-in for the sequencer (record fetch, decode, validate_hw,
one dispatch site) with float_top's exact ports. Reports: `build/hls/qks_{base,fused}_p467` (emit_act base),
`build/hls/pre_emit_act/` (the earlier base: tail, 4.0 ns).

**The GEMM unit, base → fused, at 4.67 ns (214 MHz), emit_act base:**

| instance | LUT | FF | DSP | BRAM18 | URAM |
|---|---|---|---|---|---|
| gemm_unit, base | 59,545 | 132,155 | 1,064 | 40 | 48 |
| gemm_unit, fused | 72,084 | 142,306 | 1,074 | 44 | 52 |
| **delta** | **+12,539** | +10,151 | **+10** | +4 | **+4** |
| of which sbuf (score buffer, visibility, row max) | 2,875 | 2,218 | 0 | 0 | 4 |
| smx::compute (the SOFTMAX unit's, moved) | 3,139 | 2,032 | 8 | 4 | 0 |
| divider_if (the SOFTMAX unit's divider) | 1,082 | 623 | 0 | 0 | 0 |
| store: + the P / scale writer | +935 | | 0 | | |
| load_io: + rank_k / rank_q | +1,445 | | 0 | | |
| dequant_ep: + the ss output | +49 | | 0 | | |
| the 7 new FIFOs (sxs 64 × 132 LUTRAM, rq 64 × 128 LUTRAM, ss, rs, smx, eq, sq), dataflow entry | about 2,200 | | | | |
| plan_tail / plan_smx (the c prologue, moved from softmax_mode) | about 800 | | 2 | | |
| validate_qks_t (the new validate branch, outside the unit) | 1,811 | 208 | 0 (was 2) | | |

- `validate_qks_t` took 2 DSP for its port-size product `(M/32)·K·16` (run `qks_fused_p467_v3a`). Since M/32 <= 8,
  it is now four shifted adds. The confirming run (`qks_fused_p467`): **0 DSP**, 1,811 LUT. The gemm_unit is
  unchanged (72,084 LUT / 1,074 DSP), and the estimate is unchanged at 3.681 ns.
- The stand-in top's `validate_t` also grows by 2.7k LUT / 5 DSP in the fused run. The base top returns BAD_OPCODE
  for every non-GEMM opcode before validating, so HLS prunes the other branches there. In the merged top
  `validate_t` covers every opcode either way, so that growth is an artifact of the stand-in, not of the fusion.

**Net in the fused merged top (est. from the above and the integrator's merged report of 19:42):**

| | LUT (HLS) | DSP | BRAM18 | URAM |
|---|---|---|---|---|
| + fused GEMM unit delta | +12.5k | +10 | +4 | +4 |
| + validate_qks_t | +1.8k | 0 | 0 | 0 |
| − the standalone SOFTMAX unit (`softmax_mode`, merged report) | −8.5k | −10 | −8 | 0 |
| **net** | **about +5.8k** | **0** | **−4** | **+4 (52 of 64, 81 %)** |

- **DSP: neutral**, the requirement. sbuf, the store's writer and the rank path use none.
- **URAM 4** for the score buffer (8,192 × 132 bits: 2 halves × 64 rows × 64 words). With the engine's 48 that is 52
  of 64. BRAM falls by 4 BRAM18 (the SOFTMAX reader's rank_q BRAM goes; the exp table moves).
- **LUT about +5.8k HLS** (about +4.9k post-route at the contract's 0.85 kernel factor). Beyond the SOFTMAX unit it
  replaces, the extra cost is:
  - sbuf, 0.6k more than the SOFTMAX reader (2.3k);
  - the GEMM unit's new paths: the store's writer +0.9k, the rank path +1.4k, the FIFOs about 2.2k;
  - the validate branch, 1.8k.

  Options, not done: a 4-word `sxs` (needs `smx::compute` templated on its stream type, a softmax_core.h change,
  est. −0.2k); `validate_qks_t` sharing its slot checks with the GEMM and SOFTMAX branches (est. −1k).

**Clock** (HLS estimates; the budget is the target minus the uncertainty):

| run | target | estimated | worst path | the fusion's own loops |
|---|---|---|---|---|
| base | 4.67 ns | 3.681 ns (slack −0.27) | xpose (the integrator's) | — |
| fused | 4.67 ns | 3.681 ns (slack −0.27) | the same xpose path: **unchanged** | sbuf_main +0.02, compute 0.00, divider 0.00, store 0.00 |
| fused, earlier base | 4.0 ns | 3.436 ns (slack −0.52) | the same xpose path | sbuf_main +0.07; sbuf's entry (a dataflow scalar read) 3.18 ns, below the xpose path |
| tail alone | 4.67 ns | 3.409 ns (slack 0.00) | — | sbuf_main +0.02 |

Every loop of the fusion is II = 1:

- sbuf_main: iteration latency 5 clocks. Its row-max read-modify-write is at most 5 clocks apart, below the 8 words
  between two updates of one row, which its `DEPENDENCE inter false` relies on.
- rows_c 13, divide 5, words_p 3.

The first tail run missed by 0.03 ns on sbuf's tile-advance chain (tile counter → compare → select → compare →
select). Two changes closed it and cut sbuf from 3,504 to 2,802 LUT: the chain became one select on registered
flags, and the counters were narrowed to their limit widths.

## 4. Exactness: the host testbench

`tb_qks.cpp` runs each command twice on a DDR image at a 40-bit base:

- the contract 1.0 pair with the units' own HLS code: `fgemm::gemm_unit` (the integrator's unit, snapshot) writes
  FP32 scores to a DDR scratch, then `smx::softmax_mode` (the SOFTMAX unit) reads them and writes P + scales;
- the fused command with `fgemm_qks::gemm_unit` (this fork) on a copy of the same image.

Pass means two things. First, after the reference's score scratch is restored to its initial bytes, the two images
are equal byte for byte: P, the scales, the zero rows [N, NP), the scale pad lanes, and every byte outside the
outputs (the image is filled with random junk first). Second, the fused run never wrote the scratch.

| run (measured, `run_tests.sh 300`, emit_act base) | commands | result |
|---|---|---|
| `tb_qks`, base 0x8_0000_0000: the plan's 4 shapes, 18 tile-boundary cases, 300 random | 322 | **PASS**, 79,528 rows |
| base 0x4000_0000 | 172 | PASS |
| base 0xFF_C000_0000 (the top of the 40-bit space) | 97 | PASS |
| `-DFSTREAM_CHAOS=30` (every non-blocking FIFO operation of the engine and of sbuf fails 30 % of the time) | 172 | PASS |
| `-DFSTREAM_NBX=1` (32-row tiles) | 172 | PASS |
| `tb_qks --vec`: 12 real -12392 items (3 per site, from `policy_check.py --dump-vec`) | 12 | **PASS**: fused == the pair == the torch emulation, 0 P / 0 scale mismatches |
| the integrator's `tb_gemm.cpp` (with its P_ACT cases) built against the fork: GEMM mode unchanged, vs `ctr::ref` | 300 + 100 | PASS |

The random cases cover:

- L 32..256; K ∈ {8, 16, 40, 64, 72, 128, 136}; N 1..300 (every tile boundary); B 1..3; NP > N;
- masks with negative ranks and fully masked rows and items; shared rank_k;
- p0 ∈ {1, 1/8, 0.7, 3, 1e-3}; pitch and stride gaps;
- wide scales: denormal products, saturated scores.

The P of the plan shapes is not trivial: every vision row is spread over all keys, and the padded query rows of the
LM / expert items are all-zero with scale 1.0 (45 / 30 / 30 rows).

**Negative controls** (`run_mutants.sh`): 9 one-line bugs injected into build copies; **all 9 detected**:

- visibility of lane 0;
- the max not folded across key groups;
- the max of the wrong row;
- permuted keys;
- the wrong buffer half;
- rank_q of tile 0 for every tile;
- s_tok from the wrong slot;
- NP ignored;
- wrong rows in the last tile.

**Deadlock and cycles** (`dfsim_qks.py`): a clock-level token model of the whole fused region, with every FIFO
bounded at its pragma depth.

- No deadlock on the plan's shapes and 5 edge shapes.
- None either with the fusion's own FIFOs at depth 1-2 (rs 1; ss, sxs, smx, eq, sq 2).
- Negative control: the scale FIFO below one block of scales (56 < 64 words) deadlocks, as required.
- The model also shows that the engine's own s_tok FIFO must hold one tile (16 words); it has 32.
- Cycles: the closed form of section 6 is 2-10 % optimistic on the plan shapes, and so is the GEMM item's closed form,
  by the same 380-400 clocks. So the saving is fair to about 25 clocks per item.

| shape (L × K × N) | QK_SOFTMAX item, model | closed form | the GEMM item alone, model | closed form |
|---|---|---|---|---|
| vision 256 × 64 × 256 | 21,675 | 21,248 | 17,297 | 16,896 |
| LM 64 × 64 × 144 | 4,383 | 3,984 | 3,456 | 3,072 |
| expert self 128 × 64 × 156 | 8,110 | 7,708 | 6,016 | 5,632 |
| expert cross 64 × 64 × 156 | 4,590 | 4,188 | 3,456 | 3,072 |

A fused vision item costs 4.4k clocks more than the GEMM item alone. The unfused pair instead adds the whole
SOFTMAX item, about 17.0k clocks at 66 clocks per row.

## 5. Exactness: the full policy

**End to end** (`e2e_qks.py`, measured): the integrator's lockstep harness (`fpga/hls/e2e_seq.py`) on a tree with
this patch set applied (`e2e_build.sh`).

- The list builder emits QK_SOFTMAX.
- The golden executor runs it as `exec_ref.op_qk_softmax` (GEMM epilogue + `smx_emu.kernel`).
- The C model is the integrated float_top: `float_seq.h` + the fused GEMM unit, no SOFTMAX unit.

After every command, the C model's image equals the golden memory over every written region.

| frame | records | differing | x_t: C model == golden | chunk vs ref_chunk_raw | the integrator's unfused e2e (19:31) |
|---|---|---|---|---|---|
| 0 | 2,514 | 0 | bit-equal | 2.028346e-4 | 2.028346e-4 |
| 3563 | 2,514 | 0 | bit-equal | 2.114475e-4 | 2.114475e-4 |
| 7489 | 2,514 | 0 | bit-equal | 1.112223e-4 | 1.112223e-4 |

**Control** (`e2e_qks.py --control`, measured). The contract 1.0 list (2,701 records) on the same tree, built with
`-DFSEQ_SOFTMAX_UNIT=1`:

- 0 differing commands, and the same three chunk errors;
- **the fused run's x_t equals the control's bit for bit on all 3 frames** (`results/xt_compare.txt`).

The fused e2e ran four times: twice on the first base, once after the xpose rebase, once on the emit_act base.
All four gave these numbers.

**Attention only** (`policy_check.py`, measured). This is the attention agent's method: attention int16 under the
contract, everything else torch FP32. Results on the 3 frames:

- On every attention call, the fused command's P and scales equal the pair's: 3,504 items, 630,144 rows, 0
  mismatches.
- Each frame's chunk is bit-equal to the contract variant's.
- The chunk errors are 7.09e-5 / 2.53e-5 / 4.46e-5. The gate is 0.05; the T-P1 targets (<= 0.006 frame 0, <= 2e-4
  benign) are met.

## 6. Time and DDR per chunk

Model: `contract_plan.py` (the contract's 6.2 rules) with the QK_SOFTMAX rule added (`qks_item_clocks`):

- per tile, fill = the GEMM tile with the 4-lane dequantizer as the pace: `g · nbt · max(K, 256, 70)`, with no Y in
  the DDR term;
- per tile, drain = its rows at `smx::compute`'s pace: L/4 + 1 clocks per row, at least the divider's 14;
- the fill of tile t + 1 overlaps the drain of tile t;
- per item: the GEMM's L0 + TAIL and first X tile, then the last drain + 128 clocks.

The SOFTMAX record's fetch (80 clocks), per-command 300 and per-item 150 clocks disappear. DDR 14 GB/s,
ARM 30 ms + link 30 ms (all est.; `qks_time.py`). "Live list" = contract 1.0 with emit_act, as `contract_plan.py`
builds it now.

| clock | F, live list | F fused | saved | T fused | margin, 1 in flight (2 × 0.8167 − 2T) | margin, 2 in flight (1.633 − F − T) |
|---|---|---|---|---|---|---|
| 250 MHz | 0.7064 s | 0.6832 s | 23.2 ms | 0.743 s | +0.147 (was +0.101) | +0.207 (was +0.160) |
| 250 MHz, E-7 | 0.7006 | 0.6705 | 30.1 | 0.731 | +0.173 (was +0.112) | +0.232 |
| **214.3 MHz** | **0.8239** | **0.7968** | **27.1** | **0.857** | **−0.080 (was −0.134)** | −0.020 (was −0.075) |
| 214.3 MHz, E-7 | 0.8170 | 0.7819 | 35.1 | 0.842 | −0.051 (was −0.121) | **+0.009** (was −0.061) |
| 200 MHz | 0.8827 | 0.8537 | 29.0 | 0.914 | −0.194 | −0.134 |
| 187.5 MHz | 0.9416 | 0.9106 | 31.0 | 0.971 | −0.308 | −0.248 |

At 214.3 MHz, the records the fusion touches:

| site | live list: records, ms, MB | fused: records, ms, MB |
|---|---|---|
| vision (12 layers, 24 heads) | 24, 46.8, 207.6 | 12, 29.9, 57.5 |
| LM prefix (15 layers) | 30, 2.4, 8.9 | 15, 1.7, 3.5 |
| expert self + cross (10 steps × 16) | 320, 35.5, 145.6 | 160, 25.9, 51.9 |
| **total** | 374, **84.6**, 362.1 | 187, **57.5**, 112.9 |

Reading:

- **Where the saving comes from**: the SOFTMAX pass now hides behind the Q·K^T tile; the score write and read-back
  are gone (8 B per score, 249 MB per chunk); and 187 record fetches are gone.
- **It is paced at 4 scores per clock.** The 4-lane dequantizer and the 4-lane softmax are balanced: 16 L clocks per
  64-row tile.
  - The design study's B250/B200 rows timed this fusion as a GEMM with an int16 store (128 clocks per 32 × 32
    block), which is 8 scores per clock.
  - That rate would save another 19-22 ms at 214 MHz (`qks_time.py`, 8-lane rows).
  - It needs an 8-lane path: the `dequant_ep` loop is 40 DSP for 4 lanes and each softmax lane pair is 4 DSP, so about
    +32 DSP, against 1,228 of 1,248 already used by the merged top of 19:42. **Not feasible in this device budget.**
- **E-7 matters more for the fused command.** Without E-7 each item pays its last tile's drain serially (vision: 288
  items × about 4.2k clocks). E-7 (the contract's engine change that runs items inside one DATAFLOW run) overlaps that
  drain with the next item's tile 0: +8 ms at 214 MHz.

## 7. Patch plan

To apply, from the repo root: `patch -p1 < fpga/kernels/phaseB/qk_softmax/integration/patches/all.diff`.

- Verified at 22:05 to apply to the current files with no offset or fuzz and to reproduce `integration/` exactly
  (`patch` 2.7.6).
- `integration/` holds the patched files. `make_integration.py` regenerates both the files and the diffs from
  `snap/` and this directory's sources.
- `fork_gemm.py` writes the GEMM fork (`gemm_qks.h`) from the snapshot's `gemm_contract.h` as anchored edits.
- Every edit is an anchored replacement that must match exactly once, so a moved base fails loudly.
- To rebase: refresh `snap/`, run both scripts, run the tests (section 8). Done twice today.

| file | change | lines |
|---|---|---|
| `fpga/kernels/contract.h` | OP_QK_SOFTMAX, FLAGS_QKSMX, ME_UNIT, QKS_L_MAX, slot G / H comments, known_op, `validate_qks_t` + its dispatch in `validate_t` | +55 −3 |
| `fpga/kernels/contract.py` | the same validate branch; 19 vector cases + expectations | +91 |
| `fpga/kernels/sequencer/seq_core.h` | `unit_of`: QK_SOFTMAX → U_GEMM | +1 |
| `fpga/hls/gemm_contract.h` | Item, plan_item, next_item, load_io (+ rs, rq_tile), dequant_ep (+ ss), store (+ P writer), gemm_item (+ 7 streams, 3 processes), plan_tail, plan_smx, next_smx, gemm_unit | +152 −14 |
| `fpga/hls/qks_tail.h` | new: `qks::sbuf`, `divider_if`, `store_p`, `Tail`, IoWord ↔ ap_uint<128>, the host watchdog | +361 |
| `fpga/hls/float_seq.h` | `FSEQ_SOFTMAX_UNIT` (default 0): `Units::softmax` returns ME_UNIT instead of instantiating the SOFTMAX unit | +16 −2 |
| `fpga/hls/Makefile` | GEMM_DEPS + qks_tail.h, softmax_core.h (the targets already pass `-I$(HLS_INC)` since emit_act) | +2 −1 |
| `fpga/kernels/contract_plan.py` | `fuse_qk_softmax`, `qks_item_clocks`, `qks_cmd_clocks`, `--fuse-qk`, OPT `fuse_qk` / `qks_lanes` | +83 |
| `fpga/kernels/sequencer/exec_ref.py` | the golden `op_qk_softmax`; `unit_of` | +34 −1 |
| `fpga/kernels/sequencer/build_smolvla.py` | rank vectors also for QK_SOFTMAX records (L = M) | +2 −2 |

Owners and decisions:

- **Owners.** `fpga/hls/*` is the integrator's. `contract.h/.py` and `contract_plan.py` are the contract owner's.
  `seq_core.h`, `exec_ref.py` and `build_smolvla.py` are the sequencer's. This directory changed none of them.
- **Decision for the integrator: retire the standalone SOFTMAX unit** (`FSEQ_SOFTMAX_UNIT 0`, the patch's default).
  - That is what makes the fusion DSP-neutral.
  - All 187 SOFTMAX records of the -12392 list directly follow their Q·K^T GEMM and are replaced;
    `fuse_qk_softmax` asserts it.
  - Bring-up builds may set `-DFSEQ_SOFTMAX_UNIT=1` (+10 DSP).
- **emit_act** (merged at 22:03): the fork is rebased onto it.
  - QK_SOFTMAX keeps `P_ACT` = 0 (validate), so its dequantizer path is the plain epilogue.
  - The two coexist in `dequant_ep`: the fused output select sits after emit_act's output gate.
  - The fused e2e above includes the merged emit_act list.
- **emit_amax** (not merged yet: GEMM p7/p8, and slot H as the GEMM's absmax output). No numeric collision:
  QK_SOFTMAX uses p0 / p5, its validate rejects p6..p8, and slot H is the s_row input only for QK_SOFTMAX. When
  merging, keep emit_amax's slot H reads and writes GEMM-only (`!it.qks`) in `plan_item` / `next_item` / `store`.
  Expect textual conflicts in those functions and in the slot H comment of `contract.h`.
- **The list builder.** `contract_plan.build` with `fuse_qk` is the one to ship; `build_smolvla` follows it.

### 7.1 `fpga/hls/gemm_contract.h`

What each change does:

- **Item**: `qks`, `mask`, `qa` (rank_q), `ka` (rank_k).
- **plan_item / next_item**: for QK_SOFTMAX, s_row comes from slot H and s_tok from slot G, with no addend (slot D is
  rank_q). The items advance by the slots' strides, as for a GEMM (no multiply).
- **load_io** (the region's one io reader): + stream `rs`. With F_MASK it sends rank_k (L/4 words) and tile 0's
  rank_q after the bias, then tile t's rank_q right after its s_tok (`rq_tile`: the same word range as s_tok, one
  burst, zeros past pad4(N)). This is the same no-cycle order rule as for the addend rows: no consumer of an earlier
  word waits on a later one.
- **dequant_ep**: for QK_SOFTMAX, the valid outputs go to `ss` instead of `ys`. The arithmetic is unchanged.
- **store** (the region's one io writer): for QK_SOFTMAX, `qks::store_p`. Per block of 256 rows it writes the P rows
  (one burst when the pitch is 2 L), then the block's scale words.
- **gemm_item** gets 7 new streams and 3 new processes:
  - `ss` (32, SRL), `rs` (32, SRL);
  - `sxs` (64, LUTRAM): the depth `smx::XStream`'s type carries. Csynth rejects a smaller pragma depth on that type
    (HLS 214-160). sbuf sends the row max before the row, so 4 words would do (the token model shows no slowdown at
    depth 2), but that needs `smx::compute` templated on its stream type;
  - `smx` (4), `eq` (16), `sq` (4);
  - `rq` (64): one block of scales; the store reads them after the block's rows;
  - processes `qks::sbuf`, `smx::compute`, `qks::divider_if`.

  A GEMM command runs these processes with zero iterations (`Tail.on = false`, `Params.B = 0`). `smx::divider` reads
  its first sum unconditionally, so it sits behind `divider_if`.
- **plan_tail / plan_smx / next_smx**: the softmax parameters of the command (`smx::make_params` for one item, the
  c prologue of 2 DSP moved here from `softmax_mode`), advanced per item by the C and F strides.
- compute16, load_w, xpose and emit_act's arithmetic: unchanged.

<!-- diff:hls__gemm_contract.h.diff -->
```diff
--- a/fpga/hls/gemm_contract.h
+++ b/fpga/hls/gemm_contract.h
@@ -40,10 +40,21 @@
 // No divider and no address multiplier: every row address is walked one row at a time (RowWalk, carried from tile
 // to tile), every per-tile count is chosen between a full-tile and a last-tile value that plan_item computes once
 // per command with narrow LUT multipliers (mul_fab), and items advance by adding the slots' strides.
+//
+// OP_QK_SOFTMAX (phase B, fpga/kernels/phaseB/qk_softmax): the same region runs Q.K^T and the softmax of an
+// attention item as one command. Slots A, B as the GEMM; G = s_tok, H = s_row (the GEMM's F, E); C, D, E, F as
+// SOFTMAX (P rows, rank_q, rank_k, P scales). The extra processes (qks_tail.h):
+//   load_io     + rs: rank_k (once per item) and rank_q (per tile, beside s_tok(t)), F_MASK only
+//   dequant_ep  writes ss instead of ys (same arithmetic; no bias / D / activation)
+//   sbuf        ss -> score buffer (2 tiles, URAM) + row max + visibility -> sxs / smx, a tile at a time
+//   smx::compute, smx::divider   the SOFTMAX unit's own processes (softmax_core.h, unchanged)
+//   store       eq / rq -> P rows + scale vector (the SOFTMAX writer's pattern) instead of Y
+// A GEMM command runs the tail processes with zero iterations and a QK_SOFTMAX command never touches ys.
 #pragma once
 #include "int16_linear.h"
 #include "../kernels/contract.h"
 #include "../kernels/phaseB/emit_act/emit_act.h"
+#include "qks_tail.h"
 
 namespace fgemm {
 
@@ -171,6 +182,8 @@
   int ux_full, ux_last;     // X units of a tile: blocks * nch * TB
   int dq_full, dq_last;     // dequantizer iterations of a tile: groups * blocks * EROWS * DQS (x 2 with P_ACT)
   int st_full, st_last;     // store iterations of a tile: groups * valid rows
+  bool qks, mask;           // OP_QK_SOFTMAX, F_MASK
+  uint64_t qa, ka;          // rank_q, rank_k byte addresses (F_MASK)
 };
 
 // rows per tile that hold tokens n < N
@@ -288,9 +301,29 @@
     stok_s.write(ones_word());
   }
 }
+// OP_QK_SOFTMAX with F_MASK: tile t's rank_q words (the same word range as its s_tok words: pad4(N) int32 per
+// item), then zeros up to SW words; one burst
+template <class W>
+static inline void rq_tile(const W* io, uint64_t qbase, uint64_t fw, uint64_t f_words, Fifo16<IoWord>& rs) {
+#pragma HLS INLINE
+  const uint64_t left = f_words - fw;
+  const int nrd = left < (uint64_t)SW ? (int)left : SW;
+rq_rd:
+  for (int w = 0; w < nrd; w++) {
+#pragma HLS PIPELINE II = 1
+#pragma HLS LOOP_TRIPCOUNT min = 1 max = 16
+    rs.write(to_io(io[qbase + fw + w]));
+  }
+rq_pad:
+  for (int w = nrd; w < SW; w++) {
+#pragma HLS PIPELINE II = 1
+#pragma HLS LOOP_TRIPCOUNT min = 0 max = 15
+    rs.write(zero_word());
+  }
+}
 template <class W>
 static void load_io(const W* io, const Item it, Fifo16<IoWord>& xr, Fifo16<IoWord>& stok_s, Fifo16<IoWord>& srow_s,
-                    Fifo16<IoWord>& bias_s, Fifo16<IoWord>& ds) {
+                    Fifo16<IoWord>& bias_s, Fifo16<IoWord>& ds, Fifo16<IoWord>& rs) {
   const uint64_t f_words = (uint64_t)ctr::pad4((uint32_t)it.N) / F4;  // s_tok words the slot holds
   const uint64_t fbase = it.fa >> 4;
   XGen x;
@@ -322,12 +355,24 @@
       bias_s.write(to_io(io[(it.ga >> 4) + i]));
     }
   }
+  // QK_SOFTMAX + F_MASK: rank_k (L / 4 words) and rank_q of tile 0 for sbuf (one more consumer; it reads them
+  // before the first score of the item / of the tile, so the order rule above holds)
+  if (it.mask) {
+  load_rk:
+    for (int i = 0; i < G * (LANES / F4); i++) {
+#pragma HLS PIPELINE II = 1
+#pragma HLS LOOP_TRIPCOUNT min = 8 max = 64
+      rs.write(to_io(io[(it.ka >> 4) + i]));
+    }
+    rq_tile(io, it.qa >> 4, 0, f_words, rs);
+  }
   RowWalk rwt;  // the addend walker at row t * NTT
   rwt.zero();
   uint64_t fw = 0;  // s_tok word of tile t: t * SW
 tiles_io:
   for (int t = 0; t < it.ntiles; t++) {
     if (t > 0) stok_tile(io, fbase, fw, f_words, stok_s);
+    if (t > 0 && it.mask) rq_tile(io, it.qa >> 4, fw, f_words, rs);
     fw += SW;
     const int nv = valid_rows(it.N, t);
     const int unext = t + 2 < it.ntiles ? it.ux_full : t + 2 == it.ntiles ? it.ux_last : 0;  // units of X(t + 1)
@@ -499,7 +544,8 @@
 // s_row and bias come in load_io's order: all s_row words, then all bias words (Mp / 4 words each; an interleaved
 // read deadlocks against the 64-deep FIFOs for Mp >= 288).
 static void dequant_ep(Fifo16<IoWord>& srow_s, Fifo16<IoWord>& bias_s, Fifo16<IoWord>& stok_s,
-                       Fifo16<EWord>& es, Fifo16<IoWord>& ds, Fifo16<IoWord>& ys, const Item it) {
+                       Fifo16<EWord>& es, Fifo16<IoWord>& ds, Fifo16<IoWord>& ys, Fifo16<IoWord>& ss,
+                       const Item it) {
   float srow[M_MAX], bsv[M_MAX];
 #pragma HLS ARRAY_PARTITION variable = srow cyclic factor = 4
 #pragma HLS ARRAY_PARTITION variable = bsv cyclic factor = 4
@@ -669,7 +715,12 @@
         ylo[0] = outv[2];
         ylo[1] = outv[3];
       }
-      if (valid && (!am || (h1 && (!mul || uph)))) ys.write(o);
+      if (valid && (!am || (h1 && (!mul || uph)))) {
+        if (it.qks)
+          ss.write(o);  // QK_SOFTMAX: the scores stay on chip (sbuf); P_ACT is 0 (validate)
+        else
+          ys.write(o);
+      }
       const bool qend = !am || h1;  // the quarter is done
       h1 = am && !h1;
       if (qend) {
@@ -737,8 +788,11 @@
   }
 }
 template <class W>
-static void store(Fifo16<IoWord>& ys, W* io, const Item it) {
-  if (it.yu != YU) {
+static void store(Fifo16<IoWord>& ys, smx::QStream& eq, smx::RStream& rq, W* io, const Item it,
+                  const smx::Params sp) {
+  if (it.qks) {  // QK_SOFTMAX: P rows + scales, the same io write port
+    qks::store_p(eq, rq, io, sp);
+  } else if (it.yu != YU) {
     store_rows<YU / 2>(ys, io, it);
   } else {
     store_rows<YU>(ys, io, it);
@@ -747,12 +801,31 @@
 
 // ---------------------------------------------------------------- one item
 template <class WP, class W>
-static void gemm_item(const WP* w0, const WP* w1, const WP* w2, const WP* w3, const W* xmem, W* ymem, const Item it) {
+static void gemm_item(const WP* w0, const WP* w1, const WP* w2, const WP* w3, const W* xmem, W* ymem, const Item it,
+                      const qks::Tail tl, const smx::Params sp) {
 #pragma HLS INLINE off
 #pragma HLS DATAFLOW
   Fifo16<WPort> s0, s1, s2, s3;
   Fifo16<IoWord> xr, xs, srow_s, stok_s, bias_s, ds, ys;
   Fifo16<EWord> es;
+  Fifo16<IoWord> ss, rs;  // QK_SOFTMAX: scores dequant_ep -> sbuf, ranks load_io -> sbuf
+  smx::XStream sxs("qks_sxs");
+  smx::MStream smx_s("qks_smx");
+  smx::QStream eq("qks_eq");
+  smx::SStream sq("qks_sq");
+  smx::RStream rq("qks_rq");
+#pragma HLS STREAM variable = ss depth = 32
+#pragma HLS STREAM variable = rs depth = 32
+#pragma HLS BIND_STORAGE variable = ss type = fifo impl = srl
+#pragma HLS BIND_STORAGE variable = rs type = fifo impl = srl
+#pragma HLS STREAM variable = sxs depth = smx::XS_DEPTH
+#pragma HLS BIND_STORAGE variable = sxs type = fifo impl = lutram
+#pragma HLS STREAM variable = smx_s depth = smx::MX_DEPTH
+#pragma HLS STREAM variable = eq depth = smx::EQ_DEPTH
+#pragma HLS BIND_STORAGE variable = eq type = fifo impl = srl
+#pragma HLS STREAM variable = sq depth = smx::SQ_DEPTH
+#pragma HLS STREAM variable = rq depth = smx::RQ_DEPTH
+#pragma HLS BIND_STORAGE variable = rq type = fifo impl = lutram
 #pragma HLS STREAM variable = s0 depth = fstream16::WFIFO16
 #pragma HLS STREAM variable = s1 depth = fstream16::WFIFO16
 #pragma HLS STREAM variable = s2 depth = fstream16::WFIFO16
@@ -780,11 +853,14 @@
 #pragma HLS BIND_STORAGE variable = ds type = fifo impl = lutram
 #pragma HLS BIND_STORAGE variable = ys type = fifo impl = srl
   load_w(w0, w1, w2, w3, it, s0, s1, s2, s3);
-  load_io(xmem, it, xr, stok_s, srow_s, bias_s, ds);
+  load_io(xmem, it, xr, stok_s, srow_s, bias_s, ds, rs);
   xpose(xr, xs, it);
   fstream16::compute16(s0, s1, s2, s3, xs, es, it.groups, it.K, it.nblk, it.ntiles);
-  dequant_ep(srow_s, bias_s, stok_s, es, ds, ys, it);
-  store(ys, ymem, it);
+  dequant_ep(srow_s, bias_s, stok_s, es, ds, ys, ss, it);
+  qks::sbuf(ss, rs, sxs, smx_s, tl);
+  smx::compute(sxs, smx_s, eq, sq, sp);  // sp.B = 0 for a GEMM command: no iteration
+  qks::divider_if(sq, rq, tl);
+  store(ys, eq, rq, ymem, it, sp);
 }
 
 // item 0 of a command; next_item adds the slots' strides (no b * stride multiply)
@@ -811,9 +887,15 @@
   it.dp = acc ? it.yp : (uint64_t)D.pitch;
   it.dR = acc ? it.yR : 0;
   it.dP1 = acc ? it.yP1 : 0;
-  it.ea = E.addr;
-  it.fa = F.addr;
+  const ctr::Slot& H = c.s[ctr::SLOT_H];
+  it.qks = c.op == ctr::OP_QK_SOFTMAX;
+  it.ea = it.qks ? H.addr : E.addr;  // s_row: QK_SOFTMAX slot H
+  it.fa = it.qks ? G.addr : F.addr;  // s_tok: QK_SOFTMAX slot G
   it.ga = G.addr;
+  it.mask = it.qks && (c.flags & ctr::F_MASK) != 0;
+  it.qa = D.addr;
+  it.ka = E.addr;
+  if (it.qks) it.addd = false;  // slot D is rank_q; F_BIAS / F_ACC / F_ADD_D and P_ACT are 0 (validate)
   it.bias = (c.flags & ctr::F_BIAS) != 0;
   it.act = (int)c.p[ctr::P_ACT];
   it.yu = it.act == ea::ACT_SILU_MUL ? YU / 2 : YU;
@@ -849,9 +931,62 @@
   it.xa += A.stride;
   it.ya += C.stride;
   it.da += acc ? (uint64_t)C.stride : (uint64_t)D.stride;
-  it.ea += E.stride;
-  it.fa += F.stride;
+  const ctr::Slot& H = c.s[ctr::SLOT_H];
+  it.ea += it.qks ? H.stride : E.stride;
+  it.fa += it.qks ? G.stride : F.stride;
   it.ga += G.stride;
+  it.qa += D.stride;
+  it.ka += E.stride;
+}
+
+// QK_SOFTMAX: the softmax side of the command (smx::Params as smx::make_params builds it for one item, B = 0 for
+// a GEMM command so smx::compute runs no iteration); next_smx moves it to the next item (no multiply)
+static inline qks::Tail plan_tail(const Item& it, const ctr::Cmd& c) {
+#pragma HLS INLINE
+  qks::Tail tl;
+  tl.on = it.qks;
+  tl.mask = it.mask;
+  tl.N = it.N;
+  tl.G = it.groups;
+  tl.ntiles = it.ntiles;
+  tl.W = (int)(c.M >> 2);
+  return tl;
+}
+static inline smx::Params plan_smx(const ctr::Cmd& c, bool qks_on) {
+#pragma HLS INLINE
+  smx::Params p;
+  const ctr::Slot &Cs = c.s[ctr::SLOT_C], &F = c.s[ctr::SLOT_F];
+  const uint32_t np = c.p[ctr::P_NP] ? c.p[ctr::P_NP] : c.N;
+  p.B = qks_on ? 1 : 0;
+  p.N = c.N;
+  p.NP = np;
+  p.NP4 = (np + 3) & ~3u;
+  p.W = c.M >> 2;
+  p.W2 = c.M >> 3;
+  p.mask = (c.flags & ctr::F_MASK) != 0;
+  ap_int<10> ec;
+  smx::c_params(c.p[ctr::P_EPS], p.mc, ec);
+  p.kc = (ap_int<11>)153 - (ap_int<11>)ec;
+  p.a = 0;
+  p.d = 0;
+  p.e = 0;
+  p.c = (smx::WAddr)(Cs.addr >> 4);
+  p.f = (smx::WAddr)(F.addr >> 4);
+  p.ap = 0;
+  p.cp = Cs.pitch >> 4;
+  p.as = 0;
+  p.cs = 0;
+  p.ds = 0;
+  p.es = 0;
+  p.fs = 0;
+  p.a_contig = false;
+  p.c_contig = p.cp == p.W2;
+  return p;
+}
+static inline void next_smx(const ctr::Cmd& c, smx::Params& p) {
+#pragma HLS INLINE
+  p.c += (smx::WAddr)(c.s[ctr::SLOT_C].stride >> 4);
+  p.f += (smx::WAddr)(c.s[ctr::SLOT_F].stride >> 4);
 }
 
 // The unit: one command (validate_hw passed: Mp 32..8192 % 32, K 8..4096 % 8, N, B 1..65535, slots aligned,
@@ -862,11 +997,14 @@
                           const W* io_rd, W* io_wr) {
 #pragma HLS INLINE off
   Item it = plan_item(c);
+  const qks::Tail tl = plan_tail(it, c);
+  smx::Params sp = plan_smx(c, it.qks);
 items:
   for (uint32_t b = 0; b < c.B; b++) {
 #pragma HLS LOOP_TRIPCOUNT min = 1 max = 24
-    gemm_item(hp0, hp1, hp2, hp3, io_rd, io_wr, it);
+    gemm_item(hp0, hp1, hp2, hp3, io_rd, io_wr, it, tl, sp);
     next_item(c, it);
+    next_smx(c, sp);
   }
   return ctr::ME_OK;
 }
```
<!-- /diff -->

### 7.2 `fpga/hls/qks_tail.h` (new)

The whole file is `integration/patches/hls__qks_tail.h.diff` (source: `qks_tail.h` here).

- The score buffer `XW sb[2 × 64 × 64]` (132-bit words: 4 scores + 4 visibility bits) is URAM.
- `rmax[2 × 64]` (33-bit keys), `etab[64]` (rank_k) and `rqt[16]` (the fill tile's rank_q) are LUTRAM.
- sbuf's two sides hand the halves over through 2-bit occupancy counters and 8-clock delay lines, the pattern of the
  integrator's xpose fix. So no 32-bit counter difference sits on a decision path.
- The counters have their limit widths.

### 7.3 `fpga/kernels/contract.h`

<!-- diff:kernels__contract.h.diff -->
```diff
--- a/fpga/kernels/contract.h
+++ b/fpga/kernels/contract.h
@@ -45,8 +45,8 @@
 constexpr uint32_t SLOT_D = 3;  // GEMM addend rows / SOFTMAX rank_q
 constexpr uint32_t SLOT_E = 4;  // GEMM s_row / NORM gamma,beta / ROPE table / SOFTMAX rank_k
 constexpr uint32_t SLOT_F = 5;  // scales: GEMM s_tok in, q-out scales out
-constexpr uint32_t SLOT_G = 6;  // GEMM bias
-constexpr uint32_t SLOT_H = 7;  // unused in 1.0 (must be 0)
+constexpr uint32_t SLOT_G = 6;  // GEMM bias / QK_SOFTMAX s_tok of Q
+constexpr uint32_t SLOT_H = 7;  // QK_SOFTMAX s_row of K (unused by every other opcode: must be 0)
 
 // parameter indices (p<i> = field PARAM_BASE + i)
 constexpr uint32_t P_EPS = 0;     // NORM: eps, FP32 bits.  SOFTMAX: score multiplier, FP32 bits
@@ -95,6 +95,8 @@
 constexpr uint32_t OP_QUANT_WT = 0x22;  // row unit: FP32 rows transposed -> VW weight tiling, column scales
 constexpr uint32_t OP_NORM = 0x30;      // row unit: LayerNorm / RMSNorm (-> int16 or FP32)
 constexpr uint32_t OP_SOFTMAX = 0x40;   // softmax unit: masked rows -> int16 P + 1/sum scale
+constexpr uint32_t OP_QK_SOFTMAX = 0x41;  // engine (GEMM unit): Q.K^T + softmax in one command -> int16 P +
+                                        // 1/sum scale; the scores stay on chip (phase B, qk_softmax)
 constexpr uint32_t OP_GELU = 0x50;      // row unit: tanh-GELU -> int16
 constexpr uint32_t OP_SILU_MUL = 0x51;  // row unit: SiLU(A) * B, or SiLU(A) with F_NOMUL -> int16
 constexpr uint32_t OP_ROPE = 0x60;      // row unit: rotate (i, i+32) per 64-segment -> int16 / KW / FP32
@@ -120,6 +122,7 @@
 constexpr uint32_t FLAGS_ACT = F_YIELD | F_QOUT | F_NOMUL;
 constexpr uint32_t FLAGS_ROPE = F_YIELD | F_QOUT | F_KW;
 constexpr uint32_t FLAGS_SOFTMAX = F_YIELD | F_QOUT | F_MASK;
+constexpr uint32_t FLAGS_QKSMX = F_YIELD | F_QOUT | F_MASK;
 constexpr uint32_t FLAGS_COPY = F_YIELD;
 
 // ---------------------------------------------------------------- status codes (ap_return[7:0])
@@ -142,6 +145,8 @@
 constexpr uint32_t ME_FLAGS = 4;  // a flag the opcode does not take, or F_ACC with F_ADD_D
 constexpr uint32_t ME_PARAM = 5;  // a parameter out of range, or non-zero where unused
 constexpr uint32_t ME_SLOT = 6;   // an unused slot or reserved field not zero
+constexpr uint32_t ME_UNIT = 7;   // the opcode's unit is not in this bitstream (a fused build without the
+                                  // SOFTMAX unit returns it for OP_SOFTMAX)
 
 // ---------------------------------------------------------------- limits
 constexpr uint64_t ADDR_LIMIT = 1ull << 40;  // KR260 PS DDR: 0x0_0000_0000-0x0_7FFF_FFFF, 0x8_0000_0000-0x8_7FFF_FFFF
@@ -159,6 +164,7 @@
 constexpr uint32_t ROPE_SEG = 64;            // ROPE: head dim (pairs i, i + 32)
 constexpr uint32_t ROPE_TAB_BYTES = 256;     // ROPE: table row = 32 int32 -cos + 32 int32 -sin, Q1.17
 constexpr uint32_t SMX_L_MAX = 256;          // SOFTMAX keys per row
+constexpr uint32_t QKS_L_MAX = 256;          // QK_SOFTMAX keys per row (M): the score buffer holds 2 x 64 rows
 constexpr uint32_t SHIFT_MAX = 8;            // |p4|
 
 // ---------------------------------------------------------------- arithmetic constants
@@ -209,7 +215,7 @@
 #pragma HLS INLINE
   return op == OP_NOP || op == OP_END || op == OP_GEMM || op == OP_QUANT_X || op == OP_QUANT_W ||
          op == OP_QUANT_WT || op == OP_NORM || op == OP_SOFTMAX || op == OP_GELU || op == OP_SILU_MUL ||
-         op == OP_ROPE || op == OP_COPY;
+         op == OP_ROPE || op == OP_COPY || op == OP_QK_SOFTMAX;
 }
 
 static inline uint32_t rec_check(const uint32_t f[REC_FIELDS]) {
@@ -321,12 +327,58 @@
   return ME_OK;
 }
 
+// OP_QK_SOFTMAX (phase B, fpga/kernels/phaseB/qk_softmax): M = L keys, K = head dim; slots A Q int16 rows, B KW
+// blob, C P int16 rows, D rank_q, E rank_k (F_MASK), F P scales, G s_tok of Q, H s_row of K; p0 score
+// multiplier, p5 NP. The same rules as the GEMM and SOFTMAX branches with these slot roles; FULL adds the
+// extent checks (host).
+template <bool FULL>
+static inline uint32_t validate_qks_t(const Cmd& c) {
+  const uint64_t B = c.B, N = c.N, K = c.K, M = c.M;
+  const uint32_t* p = c.p;
+  if (c.flags & F_RETIRED) return ME_FLAGS;
+  if (c.flags & ~FLAGS_QKSMX) return ME_FLAGS;
+  if (!(c.flags & F_QOUT)) return ME_FLAGS;
+  if (N < 1 || N > N_MAX || B < 1 || B > B_MAX) return ME_DIMS;
+  if (M < ENGINE_LANES || M > QKS_L_MAX || M % ENGINE_LANES) return ME_DIMS;
+  if (K < 8 || K > GEMM_K_MAX || K % 8) return ME_DIMS;
+  const uint64_t NP = p[P_NP] ? p[P_NP] : N;
+  if (NP < N || NP > N_MAX) return ME_PARAM;
+  const float mul = u2f(p[P_EPS]);
+  if (!(mul > 0.0f && mul < 1e30f)) return ME_PARAM;
+  for (uint32_t i = 0; i < NPARAMS; i++)
+    if (i != P_EPS && i != P_NP && p[i]) return ME_PARAM;
+  uint32_t r, used = (1u << SLOT_A) | (1u << SLOT_B) | (1u << SLOT_C) | (1u << SLOT_F) | (1u << SLOT_G) |
+                     (1u << SLOT_H);
+  if ((r = check_slot<FULL>(c.s[SLOT_A], B, N, 2 * K, 2 * K, false))) return r;
+  // (M / 32) K 16 without a multiplier: M / 32 <= 8 (checked above), so at most four shifted adds (csynth: the
+  // product took 2 DSP)
+  const uint64_t g = M / ENGINE_LANES;
+  const uint64_t port_bytes = (((g & 1) ? K : 0) + ((g & 2) ? K << 1 : 0) + ((g & 4) ? K << 2 : 0) +
+                               ((g & 8) ? K << 3 : 0)) << 4;
+  if (!slot_aligned(c.s[SLOT_B])) return ME_ALIGN;
+  if (c.s[SLOT_B].pitch < port_bytes) return ME_ALIGN;
+  if (c.s[SLOT_B].addr >= ADDR_LIMIT || (FULL && slot_end(c.s[SLOT_B], B, ENGINE_PORTS, port_bytes) > ADDR_LIMIT))
+    return ME_ADDR;
+  if ((r = check_slot<FULL>(c.s[SLOT_C], B, NP, 2 * M, 2 * M, false))) return r;
+  if ((r = check_slot<FULL>(c.s[SLOT_F], B, 1, 4 * pad4((uint32_t)NP), 0, true))) return r;
+  if ((r = check_slot<FULL>(c.s[SLOT_G], B, 1, 4 * pad4(c.N), 0, true))) return r;
+  if ((r = check_slot<FULL>(c.s[SLOT_H], B, 1, 4 * M, 0, true))) return r;
+  if (c.flags & F_MASK) {
+    used |= (1u << SLOT_D) | (1u << SLOT_E);
+    if ((r = check_slot<FULL>(c.s[SLOT_D], B, 1, 4 * pad4(c.N), 0, true))) return r;
+    if ((r = check_slot<FULL>(c.s[SLOT_E], B, 1, 4 * M, 0, true))) return r;
+  }
+  for (uint32_t s = 0; s < NSLOTS; s++)
+    if (!(used & (1u << s)) && !slot_zero(c.s[s])) return ME_SLOT;
+  return ME_OK;
+}
 template <bool FULL>
 static inline uint32_t validate_t(const Cmd& c) {
   const uint64_t B = c.B, N = c.N, K = c.K, M = c.M;
   uint32_t allowed = 0, used = 0;  // flags allowed, slots used (bit s)
   const uint32_t* p = c.p;
   if (c.flags & F_RETIRED) return ME_FLAGS;
+  if (c.op == OP_QK_SOFTMAX) return validate_qks_t<FULL>(c);
   if (c.op == OP_NOP || c.op == OP_END) {
     allowed = F_YIELD;
   } else if (c.op == OP_GEMM) {
```
<!-- /diff -->

### 7.4 `fpga/kernels/sequencer/seq_core.h`, `fpga/hls/float_seq.h`, `fpga/hls/Makefile`

<!-- diff:kernels__sequencer__seq_core.h.diff -->
```diff
--- a/fpga/kernels/sequencer/seq_core.h
+++ b/fpga/kernels/sequencer/seq_core.h
@@ -126,6 +126,7 @@
 static inline uint32_t unit_of(uint32_t op) {
 #pragma HLS INLINE
   if (op == ctr::OP_GEMM) return U_GEMM;
+  if (op == ctr::OP_QK_SOFTMAX) return U_GEMM;  // phase B: the GEMM unit runs Q.K^T + softmax
   if (op == ctr::OP_SOFTMAX) return U_SMX;
   if (op == ctr::OP_QUANT_X || op == ctr::OP_QUANT_W || op == ctr::OP_QUANT_WT || op == ctr::OP_NORM ||
       op == ctr::OP_GELU || op == ctr::OP_SILU_MUL || op == ctr::OP_ROPE || op == ctr::OP_COPY)
```
<!-- /diff -->

<!-- diff:hls__float_seq.h.diff -->
```diff
--- a/fpga/hls/float_seq.h
+++ b/fpga/hls/float_seq.h
@@ -1,9 +1,12 @@
 // The integrated float_top (-DFSTREAM_ARITH=16 -DFSTREAM_SEQ=1): the sequencer's command walk as the body
 // (fpga/kernels/sequencer/seq_core.h, CONTRACT.md 3 and E-9), dispatching every record to its unit:
-//   GEMM                          fgemm::gemm_unit (gemm_contract.h: the int16 engine behind the contract record)
+//   GEMM, QK_SOFTMAX              fgemm::gemm_unit (gemm_contract.h: the int16 engine behind the contract record;
+//                                 QK_SOFTMAX adds the score buffer and the softmax arithmetic, qks_tail.h)
 //   QUANT_X / QUANT_W / QUANT_WT / COPY / NORM / GELU / SILU_MUL / ROPE
 //                                 ru::row_mode                     (fpga/kernels/quantize/row_unit.h)
-//   SOFTMAX                       smx::softmax_mode                (fpga/kernels/softmax/softmax_core.h)
+//   SOFTMAX                       smx::softmax_mode                (fpga/kernels/softmax/softmax_core.h), only with
+//                                 -DFSEQ_SOFTMAX_UNIT=1 (bring-up builds); else ME_UNIT: the list builder
+//                                 emits QK_SOFTMAX, whose softmax processes live in the GEMM unit
 // Every mode function has exactly one call site (below) and is INLINE off: one hardware instance each. The row ops
 // are the contract's one shared row unit (CONTRACT.md 4.1): one DATAFLOW region with one reader, one row buffer,
 // one quantizer and one writer, and the NORM / GELU-SiLU / RoPE front ends beside them; for every record it writes
@@ -21,6 +24,10 @@
 #include "../kernels/sequencer/seq_core.h"
 #include "../kernels/quantize/row_unit.h"
 #include "../kernels/softmax/softmax_core.h"
+
+#ifndef FSEQ_SOFTMAX_UNIT
+#define FSEQ_SOFTMAX_UNIT 0  // phase B qk_softmax: the standalone SOFTMAX unit is not built
+#endif
 
 namespace fseq {
 
@@ -61,7 +68,14 @@
   template <class WP, class WW>
   static uint32_t softmax(const ctr::Cmd& c, const WP*, const WP*, const WP*, const WP*, const WW* io_rd, WW* io_wr) {
 #pragma HLS INLINE
+#if FSEQ_SOFTMAX_UNIT
     return smx::softmax_mode(c, kw(io_rd), kw(io_wr));
+#else
+    (void)c;
+    (void)io_rd;
+    (void)io_wr;
+    return ctr::ME_UNIT;  // no SOFTMAX unit in this build (nothing is touched)
+#endif
   }
 };
 
```
<!-- /diff -->

<!-- diff:hls__Makefile.diff -->
```diff
--- a/fpga/hls/Makefile
+++ b/fpga/hls/Makefile
@@ -58,7 +58,8 @@
 # with the stall paths (FSTREAM_CHAOS=30) and without weight re-use (NBX=1). Three DDR bases. emit_act.h (P_ACT)
 # needs the Vitis HLS headers (ap_int.h). test-tsim: the same testbench (and emit_act's) on the threaded,
 # bounded-FIFO model of the DATAFLOW region (tsim/run_tsim.sh: deadlock).
-GEMM_DEPS := tb_gemm.cpp gemm_contract.h int16_linear.h float_linear.h ../kernels/contract.h 	../kernels/phaseB/emit_act/emit_act.h
+GEMM_DEPS := tb_gemm.cpp gemm_contract.h int16_linear.h float_linear.h ../kernels/contract.h 	../kernels/phaseB/emit_act/emit_act.h \
+	qks_tail.h ../kernels/softmax/softmax_core.h
 build/tb_gemm: $(GEMM_DEPS)
 	@mkdir -p build
 	$(CXX) $(CXXFLAGS) $(I16FLAGS) $(SHIM_STATIC) -I$(HLS_INC) -Wno-comment -o $@ tb_gemm.cpp
```
<!-- /diff -->

### 7.5 Python side

The patches are `integration/patches/kernels__contract.py.diff`, `kernels__contract_plan.py.diff`,
`kernels__sequencer__exec_ref.py.diff` and `kernels__sequencer__build_smolvla.py.diff`. The golden op:

<!-- diff:kernels__sequencer__exec_ref.py.diff -->
```diff
--- a/fpga/kernels/sequencer/exec_ref.py
+++ b/fpga/kernels/sequencer/exec_ref.py
@@ -59,7 +59,7 @@
 
 
 def unit_of(op: int) -> int:
-    if op == C.OP_GEMM:
+    if op == C.OP_GEMM or op == getattr(C, "OP_QK_SOFTMAX", -1):
         return U_GEMM
     if op == C.OP_SOFTMAX:
         return U_SMX
@@ -457,6 +457,39 @@
             for t0, t1 in groups:
                 out_rows(t0, t1, True, cols=MO).copy_(torch.from_numpy(np.ascontiguousarray(y[t0:t1])))
 
+    # ------------------------------------------------------------ QK_SOFTMAX (phase B: GEMM unit)
+    def op_qk_softmax(self, c: K.Cmd) -> None:
+        """Q.K^T with the GEMM epilogue (no bias / D), then the SOFTMAX rule on the FP32 scores of each row; the
+        scores never reach memory. = (GEMM, SOFTMAX) of contract 1.0 minus the score buffer."""
+        assert not self.exact, "QK_SOFTMAX: exact mode not supported"
+        L, Kc, N = c.M, c.K, c.N
+        NP = c.par(C.P_NP) or N
+        mul = K.bits_f32(c.par(C.P_EPS))
+        A, Bw, cs, D, E, fs, G, H = (c.slot(n) for n in "ABCDEFGH")
+        for b in range(c.B):
+            x = self.rows_i16(A, b, N, Kc)
+            w = self.weight(Bw, b, L, Kc)
+            acc = torch.matmul(x, w.T).numpy()
+            y = K.gemm_out(np.rint(acc).astype(np.int64), self.vec_f32(H, b, L).numpy(), self.vec_f32(G, b, N).numpy())
+            xs = torch.from_numpy(np.ascontiguousarray(y, dtype=np.float32))
+            if c.flags & C.F_MASK:
+                rq = self.vec_i32(D, b, N).long()
+                rk = self.vec_i32(E, b, L).long()
+                valid = (rk[None, :] >= 0) & (rk[None, :] <= rq[:, None])
+            else:
+                valid = torch.ones(N, L, dtype=torch.bool)
+            if "smx" in self.kops:
+                q, s = self.smx.kernel(xs, self.smx.c_from_mult(mul), valid, empty="zero")
+                s = torch.where(q.sum(-1, keepdim=True) == 0, torch.ones_like(s), s)
+                q, s = q.numpy().astype(np.int16), s.reshape(-1).numpy().astype(np.float32)
+            else:
+                p = torch.softmax(torch.where(valid, xs * mul, torch.tensor(float("-inf"))), -1)
+                q, s, _ = self.quant(torch.nan_to_num(p, nan=0.0), 0)
+            qp = np.zeros((NP, L), np.int16)
+            qp[:N] = q
+            self.mem.view(cs.addr + b * cs.stride, (NP, L), (cs.pitch, 2), torch.int16).copy_(torch.from_numpy(qp))
+            self.put_scales(fs, b, 0, 0, s, NP)
+
     # ------------------------------------------------------------ row unit
     def op_quant_x(self, c: K.Cmd) -> None:
         for b in range(c.B):
```
<!-- /diff -->

## 8. Files and commands

| file | what |
|---|---|
| `contract_qks.h` | the record overlay (opcode, flags, `validate_qks_t`) for this directory's builds; in the patch it moves into contract.h |
| `fork_gemm.py`, `gemm_qks.h` | the fork of the GEMM unit used by this directory's builds (= the integration `gemm_contract.h` + the overlay include) |
| `qks_tail.h` | the tail processes (sbuf, divider_if, store_p) |
| `tb_qks.cpp`, `run_tests.sh`, `run_mutants.sh` | the host testbench, its builds, the negative controls |
| `qks_top.cpp`, `run_qks_hls.tcl`, `hls_run.sh`, `hls_queue.sh` | csynth tops (fused unit, base unit, tail alone) and runners |
| `qks_emu.py`, `policy_check.py` | the torch emulation of the command; the attention-level policy check + `--dump-vec` |
| `e2e_build.sh`, `e2e_qks.py` | the end-to-end tree and run (the integrator's harness on the patched files) |
| `dfsim_qks.py` | the clock-level bounded-FIFO model (deadlock, cycles) |
| `qks_time.py` | per-chunk time and DDR with the contract's plan |
| `make_integration.py`, `integration/`, `run_contract_tests.sh` | the patch set, the patched files, the contract's own tests on them |
| `snap/` | the integrator's, contract owner's and sequencer's files this was built against (`SHA256SUMS`) |
| `results/` | logs and json of every run (`pre_emit_act/`: the same runs on the earlier base) |

```sh
C:\kp\lerobot-venv\Scripts\python.exe fpga\kernels\phaseB\qk_softmax\fork_gemm.py
C:\kp\lerobot-venv\Scripts\python.exe fpga\kernels\phaseB\qk_softmax\make_integration.py
sh fpga/kernels/phaseB/qk_softmax/run_tests.sh 300          # tb_qks (5 builds), tb_gemm on the fork, --vec
sh fpga/kernels/phaseB/qk_softmax/run_mutants.sh             # 9 negative controls
sh fpga/kernels/phaseB/qk_softmax/run_contract_tests.sh      # contract selftest + tb_contract on the patch
C:\kp\lerobot-venv\Scripts\python.exe fpga\kernels\phaseB\qk_softmax\dfsim_qks.py
.venv\Scripts\python.exe fpga\kernels\phaseB\qk_softmax\qks_time.py
# full policy (HF_HUB_OFFLINE=1; HF_HUB_CACHE at a cache whose SmolVLM2 refs/main names 7b375e1..., see section 9)
C:\kp\lerobot-venv\Scripts\python.exe fpga\kernels\phaseB\qk_softmax\policy_check.py --dump-vec fpga\kernels\phaseB\qk_softmax\results\vec
sh fpga/kernels/phaseB/qk_softmax/e2e_build.sh && C:\kp\lerobot-venv\Scripts\python.exe fpga\kernels\phaseB\qk_softmax\e2e_qks.py [--control]
# csynth, one at a time (waits for, and retries after, any other vitis_hls on the machine)
QKS_TOPS="tail base fused" QKS_ALSO_40=1 sh fpga/kernels/phaseB/qk_softmax/hls_queue.sh
```

## 9. Not verified / unknown

- **No Vivado run, no co-simulation, no board.** The post-route LUT and timing of the merged top with this patch are
  unknown. The csynth numbers are HLS estimates of standalone tops (section 3).
- **The time model is an estimate**: the contract's model plus the QK_SOFTMAX rule, checked against a token-level
  model to within 2-10 %. Neither is a cycle-accurate simulation of the RTL.
- **The merged top is not re-synthesized with this patch.** The integrator's last merged csynth (19:42) estimates
  202 MHz and 1,228 DSP. Whether this patch moves its critical path is unknown until that run.
- **The integrator's threaded deadlock model** (`fpga/hls/tsim`) was not run on the fused unit. The deadlock evidence
  here is `dfsim_qks.py`, a token model of the processes, not the HLS code on threads.
- **Shared HF cache.** In the shared `~/.cache/huggingface/hub`, refs/main for SmolVLM2-500M-Video-Instruct names an
  incomplete snapshot (`4cde9d2…`). The policy runs here used `HF_HUB_CACHE` pointed at a hardlinked private copy
  whose refs/main names the complete `7b375e1…`, as norm_residual/README documents. The shared cache was not changed.
- **A frame-0 discrepancy.** The attention-only check's contract-variant error on frame 0 (7.09e-5) differs from
  the attention agent's recorded 4.81e-5 (`attention/results/policy_check.json`) with the same code. Thread counts
  differ (4 here); the cause is not established. It does not affect the fusion's result: fused == contract bit for
  bit within the same run.
