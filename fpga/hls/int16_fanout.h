// FSTREAM_FANOUT (timing round 5: control fan-out of the int16 engine's MAC array; included by int16_linear.h).
// Needs FSTREAM_CASCADE=1 (the copies live in the column blackboxes); run_float_hls.tcl passes -DFSTREAM_FANOUT=<n>
// from the environment and picks the blackbox. Unset or 0: nothing changes (the preprocessed sources are byte for
// byte those without this option).
//
// What fans out in the cascade engine (Vivado synthesis of compute16_Pipeline_main, build/brief/r10fanout):
//  - clr (c16_first, iteration 0 of a call): one HLS register into the RSTP pins of all 1,024 DSPs (synthesis
//    replicates it on its own into 40 unplaced copies of 16..32 loads; FANOUT=1 makes it one copy per column);
//  - the shadow capture: per token group g one select register into the 1,376 capture muxes of the group (32 x 43
//    bits, a row across all 32 columns) and one clock-enable LUT into the group's 1,376 flip-flops: 64 nets of
//    ~1,376 loads, ~88k load pins, the bulk of the engine's high-fanout pins;
//  - ap_enable_reg_pp0_iter3 (the pipeline's last-stage enable, ~5.3k loads: the operand registers, the X delay
//    line's SRLs, the emit queue).
// Not a fan-out problem: the DSP clock enables. HLS drives ap_ce of the blackboxes with its single-state FSM
// register, which is a constant 1 (Synth 8-3333 removes it), so CEA2/CEB2/CEM/CEP are tied high.
//
// FSTREAM_FANOUT=1: cascade/mac_col32_fo.v. Each column registers clr (clr_q, DONT_TOUCH so that the 32 equal
//    registers are not merged back into one): the clr net has 32 loads, each column's register drives its own 32
//    RSTP pins. The reset acts one (enabled) clock later; col_step models clr_q (ColRegs::clrq). Same outputs: the
//    M registers hold products of zero operands then (the X line is zero at both ends of a call), so in iteration 1
//    the old P <= 0 + M adds 0 where the new P <= 0 resets.
// FSTREAM_FANOUT=2 (needs FSTREAM_SHADOW_SHIFT=1): cascade/mac_pair.v, 16 blackboxes of two columns (lanes j and
//    j + 16, each as in FANOUT=1) with their part of the shadow. The emit order makes the shadow 16 independent
//    chains (emit value j of word w is token w / 2, lane j + 16 (w % 2)), so chain j lives beside its two columns,
//    with the pair's own registered copies of the capture flags (cap_q[a] <- capd[CAPD - 1 + a] after the shift,
//    i.e. the flag of the next clock) and of the shift (sh_q <- ev, the next clock's emit event, what shp / shg
//    take). Every capture enable then drives 2 x 43 flip-flops of one pair, the shift enable the 64 words of one
//    pair; the HLS side keeps the decisions (capd, ev, the queue) and gets the 16 chain heads (one emit word) back.
//    The chain shifts all its words on an event (HLS gated the words whose data had already left): the heads are
//    the same, a word that the HLS shadow held is overwritten by the next capture before it is read.
//    The blackboxes are clocked in every clock (ap_ce = 1), also in the 3 pipeline fill clocks and between calls;
//    their inputs then hold values at which nothing changes (capture flags and event 0, the X line zero), checked
//    with the RTL clocking emulation (build/brief/r10fanout).
#ifndef FSTREAM_INT16_FANOUT_H
#define FSTREAM_INT16_FANOUT_H

#ifndef FSTREAM_FANOUT
#define FSTREAM_FANOUT 0
#endif
#if FSTREAM_FANOUT && !FSTREAM_CASCADE
#error "FSTREAM_FANOUT needs FSTREAM_CASCADE=1 (the per-column registers live in the cascade/ blackboxes)"
#endif
#if FSTREAM_FANOUT < 0 || FSTREAM_FANOUT > 2
#error "FSTREAM_FANOUT: 0, 1 or 2"
#endif
#if defined(FSTREAM_PDRAIN) && FSTREAM_PDRAIN && FSTREAM_FANOUT != 2
#error "FSTREAM_PDRAIN needs FSTREAM_FANOUT=2 (int16_pdrain.h)"
#endif
#endif
