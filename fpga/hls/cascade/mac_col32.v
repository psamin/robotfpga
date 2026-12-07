// One lane of the int16 MAC array (FSTREAM_CASCADE=1, int16_linear.h): 32 DSP48E2, one per token, weight on A
// through the dedicated cascade (DSP a's A2 register loads DSP a-1's over ACOUT -> ACIN), X on B (B2 register),
// product in M, accumulator in P. C model: fstream16::col_step (int16_linear.h), register for register:
//   A2_a <= a ? A2_{a-1} : w_in      (AREG = ACASCREG = 1; DSP 0 A_INPUT = DIRECT, the others CASCADE)
//   B2_a <= x_in[a]                  (BREG = 1, B_INPUT = DIRECT)
//   M_a  <= A2_a * B2_a              (MREG = 1)
//   P_a  <= clr ? 0 : P_a + M_a      (PREG = 1, RSTP = clr; OPMODE W=0 Z=P Y=M X=M, ALUMODE 0)
//   ap_return[43a+42:43a] = P_a[42:0] (the register output: latency 0 in the HLS view; the return value, as HLS
//   accepts an ap_ctrl_none blackbox inside a pipeline only with wire ports, no ap_vld)
// Every register is enabled by ap_ce (the HLS pipeline enable); the DSP registers have no reset other than clr
// (power-up value 0, as the static operand registers they replace).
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
          .RSTP(clr[0] & ap_ce)
      );
      assign ap_return[43 * a +: 43] = p[a][42:0];
    end
  endgenerate
endmodule
