// acc_sram_sp - compile only for ACC_USE_SRAM builds.
`include "acc_defines.vh"
`ifdef ACC_USE_SRAM  // whole module: only exists in the SRAM build

// Single-port SRAM: compiler macro (selected in the generated acc_sram_macros.vh) or, with
// ACC_SRAM_BEHAV, a behavioural model for RTL simulation.
// Low-power pins (Artisan, power_gating=on retention=on), driven by the acc_top power controller:
//   retn=1 pgen=0 normal | retn=0 retention (contents kept, Q=0) | retn=1 pgen=1 power-down
//   (contents lost). en must be low around every change (the controller guarantees it).
module acc_sram_sp #(
  parameter integer DEPTH = 256,
  parameter integer WIDTH = 8
) (
  input  wire                     clk,
  input  wire                     en,
  input  wire                     we,
  input  wire [$clog2(DEPTH)-1:0] addr,
  input  wire [WIDTH-1:0]         wdata,
  output wire [WIDTH-1:0]         rdata,
  input  wire                     retn,
  input  wire                     pgen
);
`ifdef ACC_SRAM_BEHAV
  reg [WIDTH-1:0] mem [0:DEPTH-1];
  reg [WIDTH-1:0] q;
  wire pd = retn && pgen;
  integer i;
  always @(posedge clk)
    if (en) begin
      if (!retn || pd) q <= {WIDTH{1'bx}};   // access while asleep: protocol error
      else if (we) mem[addr] <= wdata;
      else         q         <= mem[addr];
    end
  always @(posedge pd)                        // power-down loses the contents
    for (i = 0; i < DEPTH; i = i + 1) mem[i] <= {WIDTH{1'bx}};
  assign rdata = !retn ? {WIDTH{1'b0}} : pd ? {WIDTH{1'bx}} : q;
`else
  generate
`include "acc_sram_macros.vh"
  endgenerate
`endif
endmodule
`endif
