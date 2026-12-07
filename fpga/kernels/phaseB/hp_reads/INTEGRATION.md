# hp_reads: kernel modes read slot A over io + hp1, 8 lanes (phase B)

Status 2026-11-21, branch `fpga/int16-engine`, against the integrator's working tree of that evening
(`fpga/hls/float_seq.h`: four row mode functions + `smx::softmax_mode`, one call site each). Nothing here ran on
the board, and nothing outside `fpga/kernels/phaseB/hp_reads/` was edited. Every number below has a label: measured
(a run today, command given), csynth (Vitis HLS 2022.2, xck26-sfvc784-2LV-c), C model (the HLS C++ on the host),
or est.

## 0. Result

| item | value | source |
|---|---|---|
| implemented | QUANT_X, QUANT_W, QUANT_WT, COPY (`hpr_quant.h`, against `qz::row_mode`), SOFTMAX (`hpr_softmax.h`, against `smx::softmax_mode`) | |
| **integration state at 22:24** | the integrator replaced `qz::row_mode` (and the NORM / ACT / ROPE modes) with the shared row unit `ru::row_mode` (`quantize/row_unit.h`) while this ran. The softmax part applies to the live tree unchanged (`patches/hp_reads.patch`, section 6). The row-unit part is verified against qz (tbs, policy, and e2e through the then-current float_seq.h) and must be ported into `ru`: section 6.1 gives the exact plan | |
| not implemented | NORM, ROPE (projected below), GELU / SILU_MUL (the GEMM-emit fusion takes them) | |
| bit exactness | every output byte equals the unfused unit's | measured: tbs, policy, e2e (section 3) |
| DSP added | **0**: row unit 12 = qz's 12, softmax 10 = smx's 10 | csynth v3 |
| LUT / FF / BRAM18 added (HLS) | row unit +17.1k / +6.7k / +8, softmax +11.2k / +7.6k / +8: **+28.3k LUT** in all | csynth v3, 4.67 ns |
| clock | 3.743 ns est. at the 4.67 ns target (267 MHz; the baseline top: 3.867 ns); 3.498 ns at 4.0 ns; every loop at its target II | csynth v3 |
| time saved per -12392 chunk at 214 MHz, current list (emit_act in: 433 QUANT_X) | **61.3 ms** implemented; **80.0 ms** with NORM / ROPE done the same way | C model + contract terms |
| F / T at 214 MHz, current list (contract model: F 0.824 s, T 0.884 s) | F 0.763 s, T 0.823 s implemented; F 0.744 s, T 0.804 s with NORM / ROPE | same |
| continuous at 214 MHz? | implemented: **yes with 2 inferences in flight** (F + T = 1.585 s <= 1.633 s, +0.048); one in flight misses by 6 ms (T 0.823 against 0.817). With NORM / ROPE: **yes with 1 in flight** (T 0.804 s, 1.633 − 2T = +0.026) | same |
| the same on the list before emit_act (236 QUANT_X, GELU / SILU_MUL commands) | 39.6 ms / 58.3 ms saved; T 0.905 -> 0.865 / 0.847 s: not continuous | same |

The emit_act fusion (another phase-B agent, in the working tree since 21:27) moves GELU / SiLU into the GEMM emit.
The activated FP32 rows then reach the next GEMM through an extra QUANT_X (K up to 3,072), and hp_reads halves
exactly that command. The two fusions add up. Every number above uses the contract model's clock-independent
terms (`contract_plan.py` of the time of the run) and rests on assumptions not yet measured on the board (section 5).

## 1. How a record names an HP-read operand

Field 56 is the first of the reserved fields 56..62 (CONTRACT.md 3.2). It becomes `FLD_HPR`:

| bits | name | meaning |
|---|---|---|
| [3:0] | A_PORTS | HP ports that read slot A besides io (bit p = hp<p>). This build: `HPR_A_HP1` = 0x2 (hp1), or 0 |
| [7:4] | B_PORTS | the same for slot B (SILU_MUL up rows). Reserved, 0 |
| [31:8] | | 0 |

- Allowed opcodes: QUANT_X, QUANT_W, QUANT_WT, COPY, SOFTMAX. Any other non-zero value, or the field on another
  opcode, is `ME_SLOT` (validate and validate_hw).
- hp1 is used because hp0 carries NORM gamma/beta and the RoPE table. A kernel command never overlaps a GEMM
  (R-ORD), so all four HP ports are idle during kernel commands.
- **The bus interfaces do not change** (E-11): hp1 stays READ_ONLY, 128-bit, bursts <= 256, as shipped. Only its
  address and control use is new. The csynth top `hpr_top.cpp` has float_top's pragmas unchanged.
- The unit takes the split only when it pays and is simple. Row unit: K >= 64 (rows of at least 16 words; below
  that qz's single-word path runs, io only). Softmax: L % 64 == 0 (every -12392 softmax: L in {64, 128, 256}). The
  builder sets the field on exactly those records: 752 of the 2,701 on the current list (423 QUANT_X, 187
  SOFTMAX, 115 QUANT_WT, 27 QUANT_W); 555 on the list before emit_act.
- **No version change.** contract.h 1.0 `decode()` never copies fields 7 and 56..62 into `ctr::Cmd`, and
  `validate()` cannot see them. So a 1.0 bitstream ignores `FLD_HPR` and runs the list io-only, with the same bytes.
  - This is a defect in CONTRACT.md 3.3, which says "reserved fields must be 0 (ME_SLOT)". The code does not do
    that.
  - Measured: `tb_hpr_quant` FLD_HPR rules: a record with field 56 set decodes to the same Cmd under 1.0.

## 2. What the hardware does

**Unit split.** Slot A of a row pass (a row, a 64-value segment, or a QUANT_WT chunk row) is cut into 8-word
(128-byte) units:

- the last unit is shifted back to end at the row's end, and its leading words are marked not new: qz's
  shift-back rule, now on an 8-word grid;
- unit 2v goes over io and unit 2v + 1 over hp1, in one "slot";
- a missing odd unit (an odd unit count, e.g. K = 720) re-reads the even unit's words over hp1 (inside the extent)
  as not-new tokens.

Both halves belong to the same row, so:

- the absmax, the norm statistics and the softmax max / sum are reductions over the same values. They are exact
  integer or max reductions, so splitting them is order-free;
- one row scale serves all 8 lanes;
- the output word order is restored by position: int16 word o of a row comes from group (o >> 2) & 1, FP32 word o
  from (o >> 3) & 1.

**Row unit (`hpq::row_mode_hpr`, replaces `qz::row_mode`).** A DATAFLOW region of 9 processes:

| process | what it does |
|---|---|
| rd0 (io), rd1 (hp1) | qz_rd with 8-word slots, II = 8 (one 8-beat burst per slot) |
| amx | reads both token streams in lockstep; absmax over both; QUANT_WT column absmax in two 8-word tables; every data-pass token goes to its row buffer with a "new" bit (d0: 1,024 x 129, d1: 512 x 129, BRAM) |
| ss, sr | qz's, with `QZ_SC_ENGINES = 4` (a 64-value segment takes 8 clocks at 8 lanes) |
| qt | 8 lanes. Lanes 0..3 are qz's `quant_elem_recip` (3 DSP each). Lanes 4..7 are the same arithmetic with every product in fabric (0 DSP) |
| mg (new) | merges the two groups' words into row order for wb (rows modes), or fills them into 8 per-row FIFOs, 2 blocks deep (QUANT_W / QUANT_WT) |
| wb | qz_wb. Rows modes read mg's merged stream. Block modes drain from the row FIFOs while the next block fills: at 8 lanes qt makes a word a clock, and qz's single fill-then-drain buffer would halve that |
| wr | qz's |

**Softmax (`hps::softmax_mode_hpr`, replaces `smx::softmax_mode`).** 7 processes:

| process | what it does |
|---|---|
| fetch0 (io), fetch1 (hp1) | all reads of a group. The rank tables go over the group's own port. The scores: HPR on, the group's units as 8-beat bursts; HPR off, smx's bursts |
| vis0, vis1 | smx's visibility and row-max logic, 4 lanes a clock. They send the half row's max **key**, with the visibility bit kept, so a half with no visible key cannot win |
| compute | 8 lanes of smx's arithmetic. Every lane's u Mc (26 x 17) is on a DSP and its S flo (13 x 13) in fabric, so 8 lanes cost smx's 8 DSP (smx: both products on DSPs, 4 lanes). Two more exp ROMs (1 BRAM36 per lane pair) |
| divider | two of smx's restoring dividers on alternate rows (a 64-key row takes 9 clocks, one divider 14) |
| writer | interleaves the two groups' P words back into rows |

**What changed between the csynth versions** (all bit-exact, each TB-checked):

| version | change |
|---|---|
| v1 | the first build |
| v2 | 16-deep FIFOs in SRL instead of BRAM (88 -> 16 BRAM18); softmax reader split into fetch + vis (two readers 12.4k -> about 7.8k LUT); a DSP-split variant of the quantizer lanes (measured worse, now off: `HPR_QSPLIT=0`) |
| v3 | the softmax fetch's off-path burst loop no longer makes HLS synthesize 2 multipliers (`ra + nb step` closed form, `nb nw` trip count): 2 DSP fewer |

## 3. Correctness (measured)

| check | command | result |
|---|---|---|
| row unit vs `qz::row_mode`, memory image word for word | `sh run_tests.sh quant --quick --plan build/chunk.bin --random 300` | v3, current list: 349 commands (HPR active in 297), every distinct QUANT_X / QUANT_W / QUANT_WT / COPY shape of the -12392 list (11 / 3 / 4 / 2), 29 edge commands (K = 8..16,384, two-pass rows, shift-back tails, NP > N, segments, shifts, items) and 300 random contract-valid commands; 29.9 M input values, 14.0 M words x 3 compared, **0 differ** (qz vs ctr::ref 0, HPR off vs qz 0, HPR on vs qz 0). v1 on the earlier list: 646 commands, 73.0 M values, 0 differ |
| hp1 isolation | same tb | the hp1 pointer sees a copy of memory that holds only slot A's extent (everything else NaN-magic); with HPR off it is a null pointer |
| quantizer lanes | same tb | every lane variant (`quant_elem_lane<0>/<1>`, split, fabric) equals `quant_elem_recip` on 1.21 M elements (ties, double-rounding cases, tiny scales) |
| softmax vs `smx::softmax_mode` | `sh run_tests.sh smx --plan build/chunk.bin --random 300` | v3: 315 commands (HPR active in 179), every -12392 shape (vision B 24 x 256 x L 256; LM 5 x 144 x 64; expert 5 x 156 x 128 and x 64, masked), L 8..256, masks with fully masked rows, NP > N, shared rank tables, strided / contiguous rows; 3.9 M words x 3, **0 differ**. v1: 415 commands, 0 differ |
| deadlock (threaded model, every stream at its pragma depth) | `DFSIM=1 sh run_tests.sh quant|smx ...` | v3, current list: quant 149 commands, softmax 95: both TB PASSED, no DEADLOCK (also v1 and v2) |
| the tbs catch faults (run on v1 / v2 code) | mutations in build/mut, build/muts | 10 of 10 detected: 8 as failures, 2 as hangs. Faults injected: group select in mg, odd-unit index, dropped half absmax, QUANT_WT hi table, max of one half only, writer group select, divider step count, ignoring masks, visibility table offset of group 1, rank-row index |
| **full policy**, 3 frames of -12392 | `HF_HUB_OFFLINE=1 C:\kp\lerobot-venv\Scripts\python.exe policy_check.py` | c_full with every quantizer call and every softmax through `build/hpr.dll` (HPR on) is **bitwise equal** to c_full with the unfused emulators on all 3 frames. max \|chunk − ref_chunk_raw\| = **0.001291** (frame 0, 0.038°), **0.000153** (3563), **0.000158** (7489): T-P1's <= 0.006 / <= 2e-4. 6,297 quantizer calls (415 M values, rows 32..12,288) and 600 softmax calls (95 M values, 528 masked): 0 q and 0 scale mismatches. `results/policy_check.json` |
| **end to end through the patched float_top C model** | `CKPT=<ckpt copy with local VLM path> sh e2e_hpr.sh --frames 0,3563,7489` | `patches/hp_reads.patch` applied to a scratch copy of the current tree (emit_act included); seq_shim.dll built from the patched `float_seq.h`; the integrator's `e2e_seq.py` lockstep with FLD_HPR on 752 records. All 3 frames: **2,701 commands, 0 differing** from the golden executor, byte for byte after every command; x_t bit-equal; 0 decode mismatches; chunk vs ref_chunk_raw 0.000203 / 0.000211 / 0.000111, the same as the integrator's unpatched runs (`fpga/hls/build/integ/e2e_final.json`). `results/e2e_hpr.json` |

Every line of this table was run on the v3 (final) sources. The policy check, e2e frame 0 and the larger tb runs
also passed on v1, before the v2 / v3 area changes.

## 4. Resources and clock (csynth, `run_hpr_hls.tcl`, the same top for every row)

`hpr_top.cpp` fetches a record, decodes it and calls the two mode functions, each from one call site.
`HPR_BASELINE=1` calls the integrator's `qz::row_mode` and `smx::softmax_mode` instead. Instance rows (HLS LUT / FF /
DSP / BRAM18):

| build | period | est. clock | row mode function | softmax mode function |
|---|---|---|---|---|
| baseline (qz, smx) | 4.67 ns | 3.867 ns | 17,032 / 14,815 / 12 / 8 | 8,612 / 6,499 / 10 / 8 |
| v1 | 4.67 ns | 3.743 ns | 33,928 / 21,972 / **12** / 88 | 26,733 / 16,037 / 12 / 16 |
| v1 | 4.00 ns | 3.498 ns | 33,811 / 22,874 / 12 / 88 | 27,032 / 17,537 / 12 / 16 |
| v1, lanes 4..7 on DSPs (`HPR_G1DSP=1`) | 4.67 ns | 3.743 ns | 28,096 / 21,604 / 24 / 88 | 22,681 / 15,684 / 20 / 16 |
| v2 (quantizer split on) | 4.67 ns | 3.743 ns | 36,932 / 22,047 / 12 / 16 | 19,883 / 14,218 / 12 / 16 |
| **v3 (final)** | 4.67 ns | **3.743 ns (267 MHz)** | **34,140 / 21,504 / 12 / 16** | **19,784 / 14,128 / 10 / 16** |
| **v3 (final)** | 4.00 ns | 3.498 ns (286 MHz) | 34,023 / 22,406 / 12 / 16 | 20,027 / 14,756 / 10 / 16 |

- Every loop reaches its target II in v1 and v3 (31 pipelined loops): rd8 / units_f / wr8 at 8, everything else at 1.
- Estimated Fmax at 4.67 ns: 267 MHz; at 4.0 ns: 286 MHz (v1 and v3). The units do not limit the 214 MHz clock.

Where the LUT goes (v3 minus baseline, per process):

| row unit part | LUT | note |
|---|---|---|
| qt, 4 extra lanes | +10.7k (4.8k -> 15.5k) | HLS prices a 26 x 24 fabric product at 760 LUT and a 25 x 17 at 711 |
| rd1 | +3.2k | |
| amx | +1.1k | |
| mg | +0.8k | |
| sr, 4 engines | +0.7k | |
| wb | −0.4k | |
| FIFOs | +0.8k | |
| **row unit** | **+17.1k** | |

| softmax part | LUT | note |
|---|---|---|
| compute, 8 lanes | +4.1k (3.1k -> 7.2k) | 4 more fix shifters and lanes, 8 fabric 13 x 13 products |
| fetch0 + fetch1 + vis0 + vis1 | +5.5k (reader 2.3k -> 7.7k) | |
| divider, 2 engines | +1.1k | |
| FIFOs and the rest | +0.5k | |
| **softmax** | **+11.2k** | |

DSP against LUT, measured:

- Lanes 4..7 on DSPs cost +12 DSP and save 5.8k LUT in the row unit (v1 dsp variant).
- In the softmax (v1) they cost +8 DSP and save 4.1k.
- With DSP at 1,228 of 1,248 in the merged top (98 %, the contract's line is 1,185), the fusion is built at 0 added
  DSP. The `HPR_G1_DSP` switch is there if the engine frees DSPs: E-1 is already in; the epilogue fadds in fabric
  would free 16 DSP for about 3-4k LUT (est.).

Against the merged top: the integrator's merged csynth (float_hls_i16seq_nbx2_int16seq_v1) is already at 144.7k
HLS LUT in its region (123 % of the device) before any phase-B fusion. Adding hp_reads to the current four row mode functions plus softmax
costs the v3 deltas above.

- When the row ops become the contract's one shared row unit (CONTRACT.md 4.1), the row-unit delta applies once,
  to the shared reader / absmax / quantizer / writer.
- The contract caps the shared row unit at 15k HLS LUT and the softmax at 8k. hp_reads does not fit inside those
  caps. That is the trade: 28.3k HLS LUT, 0 DSP, 16 BRAM18 (v3) for 61 ms per chunk at 214 MHz on the current list.
- That LUT does not exist in today's merged top. The merged top needs the contract's shared row unit, or its own
  fallbacks, before any phase-B fusion fits.

## 5. Time per -12392 chunk (`sh run_cycles.sh`, then `python hp_plan.py`)

`hpr_cycles.cpp` runs each of the 24 distinct shapes of the list's QUANT_* / COPY / SOFTMAX records, HPR off and
on (every run also checked equal to the unfused unit).

- Each process loop adds II x iterations to a counter (`HPR_COUNT`); a record's streaming clocks are its busiest
  process's count.
- `hp_plan.py` adds the contract model's per-command, per-item and per-row terms (row unit 480 + 64 B + 4 per row,
  softmax 380 + 150 B + 1 per row) and the shapes' multiplicities.
- HPR off is the 4-lane path. It reproduces the contract formula to within 1 % per opcode (C model off column).

At 214.29 MHz (300 x 5 / 7, the expected run-time step), DDR 14 GB/s, on the current list (24 distinct shapes;
`results/cycles.csv`, `results/hp_plan.txt`):

| opcode | records | contract ms | C model off | C model on | saved ms |
|---|---|---|---|---|---|
| QUANT_X | 433 | 67.73 | 67.75 | 34.94 | **32.81** |
| SOFTMAX | 187 | 39.90 | 39.90 | 21.50 | **18.40** |
| QUANT_WT | 115 | 15.56 | 15.51 | 8.13 | **7.38** |
| QUANT_W | 27 | 6.01 | 5.95 | 3.22 | **2.73** |
| COPY | 5 | 0.50 | 0.50 | 0.50 | 0 (write-bound: FP32 out) |
| NORM (projected) | 386 | 28.44 | | | 13.18 |
| ROPE (projected) | 271 | 12.87 | | | 5.49 |

| total | 214 MHz | 250 MHz | 200 MHz |
|---|---|---|---|
| contract model (no hp_reads) | F 0.824 s, T 0.884 s | F 0.706, T 0.766 | F 0.883, T 0.943 |
| implemented | −61.3 ms: F 0.763, T 0.823 | −52.6 ms: F 0.654, T 0.714 | −65.7 ms: F 0.817, T 0.877 |
| + NORM / ROPE | −80.0 ms: F 0.744, T 0.804 | −68.6 ms: F 0.638, T 0.698 | −85.7 ms: F 0.797, T 0.857 |
| margins, implemented (1 in flight: 1.633 − 2T; 2 in flight: 1.633 − F − T) | −0.012 / **+0.048** | +0.206 / +0.266 | −0.121 / −0.061 |
| margins, + NORM / ROPE | **+0.026** / +0.086 | +0.238 / +0.298 | −0.081 / −0.021 |

T = F + 60 ms (ARM + link, est., never timed). On the list before emit_act (236 QUANT_X, saved in
`results/cycles_pre_emitact.csv`) the savings were 39.6 / 58.3 ms at 214 MHz.

**Per mode at 214 MHz:**

| mode | time per row, HPR off | time per row, HPR on | per chunk |
|---|---|---|---|
| QUANT_X, row of K | K/4 clocks | K/8 (+8 per row for an odd unit count) | 67.7 -> 34.9 ms |
| QUANT_W / QUANT_WT | | half (the 2-block row FIFOs keep wb at a word a clock) | 21.6 -> 11.4 ms |
| SOFTMAX, row of L keys | L/4 + 1 clocks (divider floor 14) | L/8 + 1 (two dividers: floor 7). L = 64: 18 -> 9 | 39.9 -> 21.5 ms |
| NORM (projected) | | | 28.4 -> 15.3 ms |
| ROPE (projected) | | | 12.9 -> 7.4 ms |

**Assumptions in these numbers** (unmeasured, board tests):

- io + hp1 sustain 32 B per clock of reads and io 16 B per clock of writes together: 10.3 GB/s at 214 MHz,
  against 14 GB/s assumed DDR (BT-4).
- 128-byte bursts (8 beats, 16 outstanding per port = 128 beats in flight) hide the DDR latency (BT-2). qz used
  256-byte bursts.
- The per-command and per-row overheads are the contract's estimates. HPR does not change them.

**Overlap with the QK + softmax fusion.** If Q·K^T + softmax are fused into one command (another phase-B agent),
the 18.4 ms softmax saving here does not add to that fusion's saving: the standalone SOFTMAX records disappear.
Then hp_reads keeps 42.9 ms, or 61.6 ms with NORM / ROPE (current list).

## 6. Patch plan (`patches/hp_reads.patch`, written by `make_patch.py`)

Unified diffs against the live files, written by `make_patch.py`. It asserts every anchor, so a changed upstream
file makes it fail instead of writing a stale patch. It also picks the variant from `float_seq.h`:

| variant | hunks | when | verified |
|---|---|---|---|
| row unit + softmax | 21 in 6 files | `float_seq.h` calls `qz::row_mode` (the tree until about 22:20) | applied to the tree of 21:50: contract tests, `--hpr` list (752 records), e2e 3 frames 0 differing (section 3) |
| softmax only (**current**) | 18 in 5 files | `float_seq.h` calls `ru::row_mode` | `patch --dry-run` on the live tree; e2e frame 0: `results/e2e_hpr_ru.json` |

In the softmax-only variant, validate allows FLD_HPR only on SOFTMAX and the builder sets it only there (187
records). The row hunks come back once the port of 6.1 exists.

Checked (row unit + softmax variant, the tree of 21:50):

- it applies with `patch -p1` to a copy of the tree;
- on the copy: `contract.py --selftest` PASS, `tb_contract` ALL PASS (45 record cases, the quantizer, the epilogue,
  and the -12392 list at 2 bases plus the HPR list);
- `contract_plan.py --hpr` builds 2,701 valid records, 752 with FLD_HPR;
- the patched seq_shim builds and passes e2e (section 3).

The hunks (full variant; the softmax-only variant drops the row-unit lines and the tcl flag):

| file | change |
|---|---|
| `fpga/kernels/contract.h` | `FLD_HPR = 56`, `RSV_BASE = 57`, `NRSV = 6`, `HPR_PORT = 1`, `HPR_A_HP1 = 2`; `ctr::Cmd` gains `uint32_t hpr`; `encode` writes and `decode` reads field 56; `validate_t`: hpr != 0 only as HPR_A_HP1 on QUANT_X / W / WT / COPY / SOFTMAX, else ME_SLOT |
| `fpga/kernels/contract.py` | the same: `Cmd.hpr`, encode / decode field 56, the validate rule (contract.py parses the new constexprs) |
| `fpga/kernels/contract_plan.py` | `--hpr`: the builder sets FLD_HPR on QUANT_* with K >= 64 and SOFTMAX with L % 64 == 0 |
| `fpga/kernels/sequencer/seq_core.h` | `decode_hw`: `c.hpr = fld(rec, FLD_HPR)`; `decode_matches` compares it |
| `fpga/hls/float_seq.h` | includes `phaseB/hp_reads/hpr_quant.h` and `hpr_softmax.h` (they include quant_mode.h and softmax_core.h); `row_unit` takes hp1; QUANT_* / COPY call `hpq::row_mode_hpr(c, c.hpr, kw(hp1), ...)`; `Units::softmax` calls `hps::softmax_mode_hpr(c, c.hpr, kw(hp1), ...)`; still one call site each |
| `fpga/hls/run_float_hls.tcl` | `-DQZ_SC_ENGINES=4` with FSTREAM_SEQ (the Makefile's seq_shim rule needs the same flag: e2e_hpr.sh passes it) |

### 6.1 Porting the row-unit part into `ru::row_mode` (not done; the plan)

`ru_df` (`row_unit.h`) is qz's backbone with the front ends between reader and absmax:
`qz_rd -> route -> {identity | norm | act | rot} -> merge -> qz_amx -> qz_ss -> qz_sr -> qz_qt -> qz_wb -> qz_wr`,
plus `ru_hp` (hp0 constants). hp_reads touches only the backbone, and only for the identity front end (QUANT_X /
W / WT, COPY). The NORM / ACT / ROPE front ends stay 4 lanes, io only, HPR off.

| ru process | becomes | note |
|---|---|---|
| `qz_rd` | `hq_rd<0>` with two loops: qz's rd16 / rd1 when HPR is off (the front ends see qz's 16-word token stream exactly as now) and rd8 when on | one io-reading process per region (HLS), so the off path must live in the same process |
| (new) | `hq_rd<1>` on hp1 | only when on; HLS allows it beside `ru_hp` on hp0 |
| `route`, front ends | unchanged | HPR on only with the identity front end, so on-mode tokens go route -> xq -> merge untouched |
| `merge -> qz_amx` | `merge` outputs `hpq::XT` (a qz token converts as nw = 1, fwd / amx as they are); `hq_amx` reads xs1 straight from `hq_rd<1>` when on | |
| `qz_qt` | `hq_qt`, with `sem1` = qz's `SWm1` in off mode (entries = new words, as qz) and 8 x slots - 1 in on mode | the only semantic switch |
| `qz_wb` | `hq_mg` + `hq_wb` | unchanged from `hpr_quant.h` |
| `qz_ss`, `qz_sr`, `qz_wr` | unchanged, `QZ_SC_ENGINES = 4` | |

- The record field, the builder rule and the validate rule are those of the full variant.
- Tests: `tb_row_unit.cpp` (the integrator's: ru against the four old modes), unchanged, plus `tb_hpr_quant.cpp`
  pointed at `ru::row_mode` with field 56 set. Then DFSIM, policy_check and e2e_hpr.
- Cost: the row-unit delta of section 4 (+17.1k HLS LUT, 0 DSP, +8 BRAM18). ru already shares the reader /
  quantizer / writer of the four old modes, so that delta is paid once.
- Effort est.: 1-2 days, mostly re-verification.
- Time: the 42.9 ms of QUANT_* at 214 MHz (section 5) come back with it; until then the softmax alone gives
  18.4 ms.

Not in the patch (owner's call):

- CONTRACT.md text: section 3.2 f56, 3.3 port rule (activations also on hp1 for HPR records), 3.4, 9 (defects 25 /
  31 reopened under BT-1);
- the Makefile flag;
- the runtime: `fpga/board` builds its list through contract.py, so FLD_HPR follows `Cmd.hpr`.

**Board tests this adds:**

- **BT-1 extended:** a row written over io (HPC) by one command and read over hp1 by the next, in a loop, compared
  with the shim. This is the same cross-master read-after-write the runtime K / V^T blobs already rely on; R-ORD
  (BRESP before the next command) is the only ordering.
- **BT-2:** 128-byte bursts on io and hp1 at once.
- **BT-3:** YIELD timing of a QUANT_X / SOFTMAX phase with and without FLD_HPR (the list can be built both ways;
  the bytes are identical).

**NORM and ROPE (not built), what the same change needs:**

- **NORM.** nr::norm_mode's reader takes hp1 units the same way, and its statistics take two words a clock.
  - Their sums are exact integers, so splitting them is order-free.
  - The FP32 affine and its quantizer need 8 lanes. norm_mode is 53 DSP / 25.5k LUT for 4 lanes in the merged top.
  - Lanes 4..7 in fabric: est. +8-12k LUT (FP32 fmul / fadd fabric cores plus the quantizer as above).
  - Or as DSP: about +40 DSP, which the design does not have.
- **ROPE.** The pairs (i, i + 32) of a 64-value head land in the same clock: lane l of group 0 holds value 4t + l,
  lane l of group 1 holds 32 + 4t + l. So the rotation needs no half-head buffer at 8 lanes.
  - est. +5-8k LUT in fabric.
- Both are best done once, in the contract's shared row unit. Then the quantizer and reader cost above is not paid
  again.

## 7. Files

| file | content |
|---|---|
| `hpr_contract.h` | FLD_HPR, validate_hpr, encode_hpr |
| `hpr_quant.h` | the row unit (`hpq::row_mode_hpr`) |
| `hpr_softmax.h` | the softmax unit (`hps::softmax_mode_hpr`) |
| `hpr_top.cpp`, `run_hpr_hls.tcl`, `run_hls_all.sh`, `run_hls_v3.sh` | csynth top (float_top's interfaces) and runs (projects `build/hpr_{base,fused}_p*`, logs `build/hls_*.log`) |
| `tb_hpr_quant.cpp`, `tb_hpr_smx.cpp`, `run_tests.sh` | the tbs (plain and `DFSIM=1`) |
| `hpr_cycles.cpp`, `run_cycles.sh`, `hp_plan.py` | C-model clocks per shape -> `results/cycles.csv`; per-chunk time -> `results/hp_plan.txt`, `results/hp_plan.json` |
| `hpr_dll.cpp`, `policy_check.py` | the full-policy check -> `results/policy_check.json` / `.log` |
| `make_patch.py`, `patches/hp_reads.patch`, `e2e_hpr.sh`, `e2e_hpr.py` | the integration patch and its end-to-end check -> `results/e2e_hpr.json` |

## 8. Unknowns (not guessed)

- Post-route LUT and timing of the fused units: Vivado was not run.
- Whether HP + HPC reads at 32 B per clock and io writes at 16 B per clock sustain together (BT-2, BT-4).
- Cross-master RAW safety of HPC writes followed by HP reads after BRESP (BT-1).
- The run-time clock (the PL0 divisor steps; 214 MHz assumed as instructed).
- The ARM + link time (60 ms est.).
