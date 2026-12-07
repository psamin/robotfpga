// FSTREAM_FANOUT=2 (int16_fanout.h): two lanes of the int16 MAC array plus their part of the shadow register file,
// as one RTL blackbox (16 instances: pair j = lanes j and j + 16). The emit order (int16_linear.h,
// FSTREAM_SHADOW_SHIFT) makes the shadow 16 independent chains: emit value j of word w is shadow[w / 2][16 (w % 2)
// + j], so chain j runs token 0 lane j, token 0 lane j + 16, token 1 lane j, ... token 31 lane j + 16 (64 words of
// 43 bits) and touches only lanes j and j + 16. Here each chain sits beside its two columns with its own copies of
// the control: cap_q[a] (the capture of token a's two words) and sh_q (the shift), DONT_TOUCH registers loaded one
// clock ahead (cap_in = the capture flag that HLS's delay line would show one clock later, sh_in = the next clock's
// emit event, the value HLS's shg/shp registers take), so every capture enable drives 2 x 43 flip-flops of one pair
// instead of 32 x 43 across the whole array, and the 44,032 P wires never leave the pairs.
// C model: fstream16::pair_step (int16_linear.h, FSTREAM_FANOUT=2), register for register:
//   ap_return = sh[0]                                   (the chain head: emit value j of this clock's word)
//   sh[w] <= cap_q[w / 2] ? P[w % 2][w / 2] : sh_q ? sh[min(w + 1, 63)] : sh[w]   (P = lane j / j + 16 columns)
//   cap_q <= cap_in, sh_q <= sh_in
//   the two columns as mac_col32_fo.v (clr_q per column)
// Shifting every word on an emit event (HLS's shadow gates words whose data has already left) gives the same heads:
// a word that HLS would hold is never read again before the next capture overwrites it. Every register is enabled
// by ap_ce (a constant 1, see int16_fanout.h); power-up values 0.
`timescale 1 ns / 1 ps
module fstream16_mac_pair (
    input  wire          ap_clk,
    input  wire          ap_rst,
    input  wire          ap_ce,
    input  wire [15:0]   w_lo,     // lane j's weight (DSP 0 of column j)
    input  wire [15:0]   w_hi,     // lane j + 16's weight
    input  wire [511:0]  x_in,     // token a's X in bits [16a+15:16a] (both columns)
    input  wire [0:0]    clr,
    input  wire [31:0]   cap_in,   // bit a: token a's words capture in the next clock
    input  wire [0:0]    sh_in,    // the chain shifts in the next clock
    output wire [42:0]   ap_return // sh[0]
);
  wire [1375:0] p_lo, p_hi;
  fstream16_pair_col32 u_lo (.ap_clk(ap_clk), .ap_ce(ap_ce), .w_in(w_lo), .x_in(x_in), .clr(clr), .p_out(p_lo));
  fstream16_pair_col32 u_hi (.ap_clk(ap_clk), .ap_ce(ap_ce), .w_in(w_hi), .x_in(x_in), .clr(clr), .p_out(p_hi));

  (* DONT_TOUCH = "yes" *) reg [31:0] cap_q = 32'd0;
  (* DONT_TOUCH = "yes" *) reg        sh_q = 1'b0;
  // the chain, word w in bits [43w+42:43w]; pw: the capture source of word w (token w / 2, lane j or j + 16)
  reg  [2751:0] shv = 2752'd0;
  wire [2751:0] pw;
  genvar w;
  generate
    for (w = 0; w < 64; w = w + 1) begin : g_pw
      assign pw[43 * w +: 43] = (w % 2) ? p_hi[43 * (w / 2) +: 43] : p_lo[43 * (w / 2) +: 43];
    end
  endgenerate
  integer i;
  always @(posedge ap_clk) begin
    if (ap_ce) begin
      cap_q <= cap_in;
      sh_q  <= sh_in[0];
      for (i = 0; i < 64; i = i + 1) begin
        if (cap_q[i / 2]) shv[43 * i +: 43] <= pw[43 * i +: 43];
        else if (sh_q && i < 63) shv[43 * i +: 43] <= shv[43 * (i + 1) +: 43];  // word 63 holds
      end
    end
  end
  assign ap_return = shv[42:0];
endmodule

// One column of the pair: the 32 cascaded DSP48E2 of mac_col32_fo.v (with its clr_q), P[42:0] of every DSP out.
module fstream16_pair_col32 (
    input  wire          ap_clk,
    input  wire          ap_ce,
    input  wire [15:0]   w_in,
    input  wire [511:0]  x_in,
    input  wire [0:0]    clr,
    output wire [1375:0] p_out      // P[42:0] of DSP a in bits [43a+42:43a]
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
      assign p_out[43 * a +: 43] = p[a][42:0];
    end
  endgenerate
endmodule
