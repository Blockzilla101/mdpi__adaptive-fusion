// ---------------------------------------------------------------------------------------------
// acc_mem - single-port memory of NB banks x BD words, 1-cycle read latency.
// Each bank is one SRAM macro (ACC_USE_SRAM) or one flip-flop array. Only the addressed bank is
// enabled, so an idle bank draws no dynamic power (CEB high on a macro, no clock enable on FFs).
// ---------------------------------------------------------------------------------------------
`include "acc_defines.vh"

module acc_mem #(
  parameter integer WIDTH = 8,
  parameter integer NB    = 1,     // banks
  parameter integer BD    = 256,   // words per bank (128..8192, one macro)
  parameter integer AW    = 16     // address width seen by the users
) (
  input  wire             clk,
  input  wire             en,
  input  wire             we,
  input  wire [AW-1:0]    addr,
  input  wire [WIDTH-1:0] wdata,
  output wire [WIDTH-1:0] rdata,
  input  wire             retn,    // SRAM build: 0 = retention (see acc_sram_sp)
  input  wire             pgen     // SRAM build: 1 (with retn = 1) = power-down, contents lost
);
  localparam integer BAW = (BD > 1) ? $clog2(BD) : 1;
  localparam integer SW  = (NB > 1) ? $clog2(NB) : 1;

  reg  [SW-1:0]  bsel;
  reg  [AW-1:0]  boff;
  reg  [SW-1:0]  bsel_q;
  wire [WIDTH-1:0] bq [0:NB-1];
  integer i;

  // bank decode (NB is small; compare chain against constant bank boundaries)
  always @(*) begin
    bsel = {SW{1'b0}};
    boff = addr;
    for (i = 1; i < NB; i = i + 1)
      if (addr >= i * BD) begin
        bsel = i;
        boff = addr - i * BD;
      end
  end

  always @(posedge clk)
    if (en && !we) bsel_q <= bsel;

  assign rdata = bq[bsel_q];

  genvar b;
  generate
    for (b = 0; b < NB; b = b + 1) begin : g_bank
      wire ben = en && (bsel == b);
`ifdef ACC_USE_SRAM
      acc_sram_sp #(.DEPTH(BD), .WIDTH(WIDTH)) u_ram (
        .clk(clk), .en(ben), .we(we), .addr(boff[BAW-1:0]), .wdata(wdata), .rdata(bq[b]),
        .retn(retn), .pgen(pgen));
`else
      acc_ff_ram #(.DEPTH(BD), .WIDTH(WIDTH)) u_ram (
        .clk(clk), .en(ben), .we(we), .addr(boff[BAW-1:0]), .wdata(wdata), .rdata(bq[b]));
`endif
    end
  endgenerate
endmodule


// Flip-flop memory with a registered read port (same timing as a synchronous SRAM).
module acc_ff_ram #(
  parameter integer DEPTH = 256,
  parameter integer WIDTH = 8
) (
  input  wire                     clk,
  input  wire                     en,
  input  wire                     we,
  input  wire [$clog2(DEPTH)-1:0] addr,
  input  wire [WIDTH-1:0]         wdata,
  output reg  [WIDTH-1:0]         rdata
);
  reg [WIDTH-1:0] mem [0:DEPTH-1];
  always @(posedge clk)
    if (en) begin
      if (we) mem[addr] <= wdata;
      else    rdata     <= mem[addr];
    end
endmodule


// Integrated clock gate. Library cell with ACC_ICG_CELL, else latch + AND (Genus maps it).
module acc_icg (
  input  wire clk,
  input  wire en,
  input  wire te,     // scan / test enable
  output wire gclk
);
`ifdef ACC_NO_CG
  assign gclk = clk;
`elsif ACC_ICG_CELL
  `ACC_ICG_CELL u_icg (.CP(clk), .E(en), .TE(te), .Q(gclk));
`else
  reg en_l;
  // verilator lint_off LATCH
  always @(clk or en or te)   // intentional transparent-low latch (glitch-free gate)
    if (!clk) en_l = en | te;
  // verilator lint_on LATCH
  assign gclk = clk & en_l;
`endif
endmodule
