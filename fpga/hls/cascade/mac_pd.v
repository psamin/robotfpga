// FSTREAM_PDRAIN=1 (int16_pdrain.h): two lanes of the int16 MAC array (pair j = lanes j and j + 16, as mac_pair.v)
// whose block sums leave the DSPs through the P cascade. No shadow: each column is cut into segments of SEG rows
// (DSP a's PCOUT -> DSP a + 1's PCIN inside a segment); after a block the segment shifts its sums up and its top
// row's P (43 bits) goes, registered, into a LUTRAM of 2 SEG words per (column, segment) (two halves: block b in
// half b % 2); the emit reads it in order (token, column) through a counter advanced by the emit event.
// Row a holds token 31 - a (compute16 feeds it so), so a segment's top hands out its tokens in ascending order.
// Per DSP (OPMODEREG = 1: the pin value of a clock is the OPMODE register of the next):
//   ACC   9'h025  P <= P + M   (the block's k > 0 and the idle clocks, M = 0 there: the MAC side issues bubbles)
//   LOAD  9'h005  P <= M       (the block's k = 0: lc[a], i.e. ld_in a + 1 clocks later)
//   SHIFT 9'h010  P <= PCIN    (from cap_q[r - 1] of the segment top r until the row's LOAD; bottom row 9'h000)
// INMODE, ALUMODE constant; CEA2 / CEB2 / CEM / CEP / CECTRL = ap_ce; no RSTP (every block loads its first
// product). Every other register is enabled by ap_ce; ap_rst (synchronous) clears the drain and emit counters.
// clr (a resync, under ap_ce): the edge of a clr clock sets the control state (lc, shs, capm, capt, wen, wh, wix,
// cnt, sh_q) to its power-up values, ignoring that clock's ld_in / cap_in / sh_in; the DSPs, pq, hd and the LUTRAM
// are clocked as usual (every word the emit reads is written after the clr; every row loads its first product).
// compute16 drives clr in its first iteration and in every clock outside the iterations (idle, fill), and gates
// ld_in / cap_in / sh_in to 0 there, so no stale or uninitialised loop register reaches the counters.
// C model: fstream16::pd_step (int16_pdrain.h), register for register; power-up values 0.
`timescale 1 ns / 1 ps
module fstream16_mac_pd #(
    parameter integer SEG = 32
) (
    input  wire          ap_clk,
    input  wire          ap_rst,
    input  wire          ap_ce,
    input  wire [15:0]   w_lo,     // lane j's weight (DSP 0 of column j)
    input  wire [15:0]   w_hi,     // lane j + 16's weight
    input  wire [511:0]  x_in,     // row a's X (token 31 - a) in bits [16a+15:16a] (both columns)
    input  wire [0:0]    ld_in,    // the block's k = 0 operands enter row 0's B2 in this clock
    input  wire [31:0]   cap_in,   // bit a: row a's sum is final in the clock after the next
    input  wire [0:0]    sh_in,    // an emit event: the head of the next clock is the next word
    input  wire [0:0]    clr,      // resync: the control state takes its power-up values at this edge
    output wire [42:0]   ap_return // the emit head
);
  localparam integer NS = 32 / SEG;
  localparam integer LG = SEG == 2 ? 1 : SEG == 4 ? 2 : SEG == 8 ? 3 : SEG == 16 ? 4 : 5;
  localparam [8:0] OPM_ACC = 9'h025, OPM_LOAD = 9'h005, OPM_SHIFT = 9'h010, OPM_ZERO = 9'h000;

  // per-pair copies of the row flags (DONT_TOUCH: the 16 pairs' equal registers stay apart, each drives its pair)
  // of the capture flags only the segment tops' (capt) and their neighbours' (capm) are used: one copy each
  (* DONT_TOUCH = "yes" *) reg [NS-1:0] capm = {NS{1'b0}};  // cap_q[r - 1] of segment top r: shifting starts
  (* DONT_TOUCH = "yes" *) reg [NS-1:0] capt = {NS{1'b0}};  // cap_q[r]: the top's sum is final, the drain starts
  (* DONT_TOUCH = "yes" *) reg [31:0] lc = 32'd0;   // lc[a]: row a's OPMODE register takes LOAD at this edge
  (* DONT_TOUCH = "yes" *) reg [31:0] shs = 32'd0;  // row a was shifting (pin) in the last clock and has not loaded
  (* DONT_TOUCH = "yes" *) reg        sh_q = 1'b0;
  (* DONT_TOUCH = "yes" *) reg [6:0]  cnt = 7'd0;   // emit read counter: [6] half, [5:1] token, [0] column
  reg [42:0] hd = 43'd0;
  wire [31:0]  shp;
  wire [287:0] opm;
  genvar a, g;
  generate
    for (a = 0; a < 32; a = a + 1) begin : g_row
      localparam integer P = a % SEG;
      localparam integer R = a - P + SEG - 1;  // the segment's top row
      assign shp[a] = ~lc[a] & (capm[a / SEG] | shs[a]);
      assign opm[9 * a +: 9] = lc[a] ? OPM_LOAD : shp[a] ? (P == 0 ? OPM_ZERO : OPM_SHIFT) : OPM_ACC;
    end
  endgenerate
  integer s;
  always @(posedge ap_clk) begin
    if (ap_ce) begin
      if (clr[0]) begin
        capm <= {NS{1'b0}};
        capt <= {NS{1'b0}};
        lc   <= 32'd0;
        shs  <= 32'd0;
      end else begin
        for (s = 0; s < NS; s = s + 1) begin
          capm[s] <= cap_in[s * SEG + SEG - 2];
          capt[s] <= cap_in[s * SEG + SEG - 1];
        end
        lc    <= {lc[30:0], ld_in[0]};
        shs   <= shp;
      end
    end
  end

  wire [1375:0] p_lo, p_hi;
  fstream16_pd_col32 #(.SEG(SEG)) u_lo (.ap_clk(ap_clk), .ap_ce(ap_ce), .w_in(w_lo), .x_in(x_in), .opm(opm), .p_out(p_lo));
  fstream16_pd_col32 #(.SEG(SEG)) u_hi (.ap_clk(ap_clk), .ap_ce(ap_ce), .w_in(w_hi), .x_in(x_in), .opm(opm), .p_out(p_hi));

  // emit read address: the word of this clock's event (cnt + sh_q), read asynchronously, registered into hd
  wire [6:0] na = cnt + {6'd0, sh_q};
  wire [42:0] rd_lo [0:NS-1];
  wire [42:0] rd_hi [0:NS-1];
  generate
    for (g = 0; g < NS; g = g + 1) begin : g_seg
      localparam integer R = g * SEG + SEG - 1;
      (* DONT_TOUCH = "yes" *) reg          wen = 1'b0;
      (* DONT_TOUCH = "yes" *) reg          wh = 1'b0;
      (* DONT_TOUCH = "yes" *) reg [LG-1:0] wix = {LG{1'b0}};
      reg [42:0] pq_lo = 43'd0, pq_hi = 43'd0;
      (* ram_style = "distributed" *) reg [42:0] m_lo [0:2*SEG-1];
      (* ram_style = "distributed" *) reg [42:0] m_hi [0:2*SEG-1];
      integer i;
      initial begin
        for (i = 0; i < 2 * SEG; i = i + 1) begin
          m_lo[i] = 43'd0;
          m_hi[i] = 43'd0;
        end
      end
      always @(posedge ap_clk) begin
        if (ap_ce && wen) begin
          m_lo[{wh, wix}] <= pq_lo;
          m_hi[{wh, wix}] <= pq_hi;
        end
      end
      always @(posedge ap_clk) begin
        if (ap_ce) begin
          pq_lo <= p_lo[43 * R +: 43];
          pq_hi <= p_hi[43 * R +: 43];
        end
      end
      always @(posedge ap_clk) begin
        if (ap_rst || (ap_ce && clr[0])) begin
          wen <= 1'b0;
          wh  <= 1'b0;
          wix <= {LG{1'b0}};
        end else if (ap_ce) begin
          if (capt[g]) begin
            wen <= 1'b1;
            wix <= {LG{1'b0}};
          end else if (wen) begin
            wix <= wix + 1'b1;
            if (wix == SEG - 1) begin
              wen <= 1'b0;
              wh  <= ~wh;
            end
          end
        end
      end
      // read: local token na[LG:1] of half na[6]
      wire [LG:0] ra = {na[6], na[LG:1]};
      assign rd_lo[g] = m_lo[ra];
      assign rd_hi[g] = m_hi[ra];
    end
  endgenerate
  // the segment of token na[5:1]: NS - 1 - na[5:LG+1]
  wire [42:0] rsel_lo, rsel_hi;
  generate
    if (NS == 1) begin : g_rs1
      assign rsel_lo = rd_lo[0];
      assign rsel_hi = rd_hi[0];
    end else begin : g_rsn
      wire [4-LG:0] sg = (NS - 1) - na[5:LG+1];
      assign rsel_lo = rd_lo[sg];
      assign rsel_hi = rd_hi[sg];
    end
  endgenerate
  always @(posedge ap_clk) begin
    if (ap_rst || (ap_ce && clr[0])) begin
      cnt  <= 7'd0;
      sh_q <= 1'b0;
    end else if (ap_ce) begin
      cnt  <= na;
      sh_q <= sh_in[0];
    end
  end
  always @(posedge ap_clk) begin
    if (ap_ce) hd <= na[0] ? rsel_hi : rsel_lo;
  end
  assign ap_return = hd;
endmodule

// One column of the drain pair: 32 DSP48E2 (A cascade as mac_col32_fo.v; P cascade inside each segment of SEG rows),
// OPMODE from the pair (registered in the DSP), P[42:0] of every DSP out (the pair uses the segment tops').
module fstream16_pd_col32 #(
    parameter integer SEG = 32
) (
    input  wire          ap_clk,
    input  wire          ap_ce,
    input  wire [15:0]   w_in,
    input  wire [511:0]  x_in,
    input  wire [287:0]  opm,       // OPMODE pin value of row a in bits [9a+8:9a]
    output wire [1375:0] p_out      // P[42:0] of DSP a in bits [43a+42:43a]
);
  localparam integer TB = 32;
  wire [29:0] acas [0:TB];  // acas[a + 1] = ACOUT of DSP a
  wire [47:0] pcas [0:TB];  // pcas[a + 1] = PCOUT of DSP a
  wire [47:0] p    [0:TB-1];
  assign acas[0] = 30'd0;
  assign pcas[0] = 48'd0;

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
          .OPMODEREG(1),
          .PREG(1)
      ) u_dsp (
          .ACOUT(acas[a + 1]),
          .BCOUT(),
          .CARRYCASCOUT(),
          .MULTSIGNOUT(),
          .PCOUT(pcas[a + 1]),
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
          .PCIN((a % SEG) == 0 ? 48'd0 : pcas[a]),  // a segment's bottom row: no cascade in (OPMODE ZERO)
          .ALUMODE(4'b0000),
          .CARRYINSEL(3'b000),
          .CLK(ap_clk),
          .INMODE(5'b00000),        // A2 (AREG = 1), B2 (BREG = 1), no pre-adder
          .OPMODE(opm[9 * a +: 9]), // ACC / LOAD / SHIFT / ZERO, registered (OPMODEREG = 1)
          .A(a == 0 ? {{14{w_in[15]}}, w_in} : 30'd0),  // DSP 0 only (A_INPUT = DIRECT); the others take ACIN
                                                       // (tied off: no fabric pins on the 31 cascaded A ports)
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
          .CECTRL(ap_ce),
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
          .RSTP(1'b0)
      );
      assign p_out[43 * a +: 43] = p[a][42:0];
    end
  endgenerate
endmodule
