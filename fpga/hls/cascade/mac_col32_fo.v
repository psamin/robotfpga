// FSTREAM_FANOUT=1 variant of mac_col32.v (same module name and ports; run_float_hls.tcl points the blackbox
// description at this file when FSTREAM_FANOUT=1). One lane of the int16 MAC array: 32 DSP48E2, one per token,
// weight on A through the dedicated cascade, X on B (B2), product in M, accumulator in P, exactly as mac_col32.v,
// except that the P reset comes from a register of this column (clr_q) instead of the HLS register shared by all
// 32 columns: the clr net of the array had 1,024 RSTP loads (every DSP of the engine) from one flip-flop; now it has
// 32 loads (one flip-flop per column, kept apart by DONT_TOUCH: equivalent-register merging would fold them back
// into one), and each column's flip-flop drives the 32 RSTP pins of its own column only.
// C model: fstream16::col_step with FSTREAM_FANOUT (int16_linear.h), register for register:
//   clr_q    <= clr                  (the reset is one enabled clock later than in mac_col32.v)
//   A2_a <= a ? A2_{a-1} : w_in      (AREG = ACASCREG = 1; DSP 0 A_INPUT = DIRECT, the others CASCADE)
//   B2_a <= x_in[a]                  (BREG = 1, B_INPUT = DIRECT)
//   M_a  <= A2_a * B2_a              (MREG = 1)
//   P_a  <= clr_q ? 0 : P_a + M_a    (PREG = 1, RSTP = clr_q; OPMODE W=0 Z=P Y=M X=M, ALUMODE 0)
//   ap_return[43a+42:43a] = P_a[42:0]
// Every register (clr_q too) is enabled by ap_ce, so a clock with ap_ce = 0 changes nothing, as in mac_col32.v.
// The one-clock later reset leaves the outputs unchanged: the HLS side raises clr in iteration 0 of a call, when
// every M register holds a product of zero operands (the X line is zero at both ends of a call), so resetting P
// one clock later only drops one more zero product (int16_linear.h, FSTREAM_FANOUT).
`timescale 1 ns / 1 ps
module fstream16_mac_col32 (
    input  wire          ap_clk,
    input  wire          ap_rst,
    input  wire          ap_ce,
    input  wire [15:0]   w_in,
    input  wire [511:0]  x_in,
    input  wire [0:0]    clr,
    output wire [1375:0] ap_return  // P[42:0] of DSP a in bits [43a+42:43a]
);
  localparam integer TB = 32;
  wire [29:0] acas [0:TB];  // acas[a + 1] = ACOUT of DSP a
  wire [47:0] p    [0:TB-1];
  assign acas[0] = 30'd0;
  // the column's own copy of clr (power-up 0, as the DSP registers)
  (* DONT_TOUCH = "yes", shreg_extract = "no" *) reg clr_q = 1'b0;
  always @(posedge ap_clk) begin
    if (ap_ce) clr_q <= clr[0];
  end

  genvar a;
  generate
    for (a = 0; a < TB; a = a + 1) begin : g_dsp
      wire [15:0] xa16 = x_in[16 * a +: 16];
      (* keep_hierarchy = "no" *)
      DSP48E2 #(
          .AMULTSEL("A"),
          .A_INPUT(a == 0 ? "DIRECT" : "CASCADE"),
          .BMULTSEL("B"),
          .B_INPUT("DIRECT"),
          .PREADDINSEL("A"),
          .RND(48'h000000000000),
          .USE_MULT("MULTIPLY"),
          .USE_SIMD("ONE48"),
          .USE_WIDEXOR("FALSE"),
          .XORSIMD("XOR24_48_96"),
          .AUTORESET_PATDET("NO_RESET"),
          .AUTORESET_PRIORITY("RESET"),
          .MASK(48'h3fffffffffff),
          .PATTERN(48'h000000000000),
          .SEL_MASK("MASK"),
          .SEL_PATTERN("PATTERN"),
          .USE_PATTERN_DETECT("NO_PATDET"),
          .IS_ALUMODE_INVERTED(4'b0000),
          .IS_CARRYIN_INVERTED(1'b0),
          .IS_CLK_INVERTED(1'b0),
          .IS_INMODE_INVERTED(5'b00000),
          .IS_OPMODE_INVERTED(9'b000000000),
          .IS_RSTALLCARRYIN_INVERTED(1'b0),
          .IS_RSTALUMODE_INVERTED(1'b0),
          .IS_RSTA_INVERTED(1'b0),
          .IS_RSTB_INVERTED(1'b0),
          .IS_RSTCTRL_INVERTED(1'b0),
          .IS_RSTC_INVERTED(1'b0),
          .IS_RSTD_INVERTED(1'b0),
          .IS_RSTINMODE_INVERTED(1'b0),
          .IS_RSTM_INVERTED(1'b0),
          .IS_RSTP_INVERTED(1'b0),
          .ACASCREG(1),
          .ADREG(0),
          .ALUMODEREG(0),
          .AREG(1),
          .BCASCREG(1),
          .BREG(1),
          .CARRYINREG(0),
          .CARRYINSELREG(0),
          .CREG(0),
          .DREG(0),
          .INMODEREG(0),
          .MREG(1),
          .OPMODEREG(0),
          .PREG(1)
      ) u_dsp (
          .ACOUT(acas[a + 1]),
          .BCOUT(),
          .CARRYCASCOUT(),
          .MULTSIGNOUT(),
          .PCOUT(),
          .OVERFLOW(),
          .PATTERNBDETECT(),
          .PATTERNDETECT(),
          .UNDERFLOW(),
          .CARRYOUT(),
          .P(p[a]),
          .XOROUT(),
          .ACIN(acas[a]),
          .BCIN(18'd0),
          .CARRYCASCIN(1'b0),
          .MULTSIGNIN(1'b0),
          .PCIN(48'd0),
          .ALUMODE(4'b0000),
          .CARRYINSEL(3'b000),
          .CLK(ap_clk),
          .INMODE(5'b00000),       // A2 (AREG = 1), B2 (BREG = 1), no pre-adder
          .OPMODE(9'b00_010_01_01), // W = 0, Z = P, Y:X = M
          .A({{14{w_in[15]}}, w_in}),  // DSP 0 only (A_INPUT = DIRECT); the others take ACIN
          .B({{2{xa16[15]}}, xa16}),
          .C(48'd0),
          .CARRYIN(1'b0),
          .D(27'd0),
          .CEA1(1'b0),
          .CEA2(ap_ce),
          .CEAD(1'b0),
          .CEALUMODE(1'b0),
          .CEB1(1'b0),
          .CEB2(ap_ce),
          .CEC(1'b0),
          .CECARRYIN(1'b0),
          .CECTRL(1'b0),
          .CED(1'b0),
          .CEINMODE(1'b0),
          .CEM(ap_ce),
          .CEP(ap_ce),
          .RSTA(1'b0),
          .RSTALLCARRYIN(1'b0),
          .RSTALUMODE(1'b0),
          .RSTB(1'b0),
          .RSTC(1'b0),
          .RSTCTRL(1'b0),
          .RSTD(1'b0),
          .RSTINMODE(1'b0),
          .RSTM(1'b0),
          .RSTP(clr_q & ap_ce)
      );
      assign ap_return[43 * a +: 43] = p[a][42:0];
    end
  endgenerate
endmodule
