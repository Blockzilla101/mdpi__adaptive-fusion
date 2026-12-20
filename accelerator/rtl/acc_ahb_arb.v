// ---------------------------------------------------------------------------------------------
// acc_ahb_arb - two-master AHB-Lite arbiter for the Wally SoC: M0 = Wally core (EBU),
// M1 = accelerator DMA. The arbitrated bus drives the uncore (and the external memory port).
//
// The grant moves only on a cycle where the bus is ready and the granted master is presenting
// IDLE, so no transfer (or burst) is ever split and a master never has a data phase in flight
// while it is not granted. A master that is not granted sees HREADY low, which holds its
// address phase until it is granted (standard AHB-Lite behaviour: address held while HREADY is
// low). The bus parks on the core. The DMA inserts an IDLE after every beat, so the core
// regains the bus between DMA beats; the core releases the bus whenever it presents IDLE.
// ---------------------------------------------------------------------------------------------
module acc_ahb_arb #(
  parameter integer AW = 32,
  parameter integer DW = 64
) (
  input  wire            HCLK,
  input  wire            HRESETn,
  // M0: core
  input  wire [AW-1:0]   m0_haddr,
  input  wire [1:0]      m0_htrans,
  input  wire            m0_hwrite,
  input  wire [2:0]      m0_hsize,
  input  wire [2:0]      m0_hburst,
  input  wire [3:0]      m0_hprot,
  input  wire            m0_hmastlock,
  input  wire [DW-1:0]   m0_hwdata,
  input  wire [DW/8-1:0] m0_hwstrb,
  output wire            m0_hready,
  // M1: accelerator DMA
  input  wire [AW-1:0]   m1_haddr,
  input  wire [1:0]      m1_htrans,
  input  wire            m1_hwrite,
  input  wire [2:0]      m1_hsize,
  input  wire [2:0]      m1_hburst,
  input  wire [3:0]      m1_hprot,
  input  wire            m1_hmastlock,
  input  wire [DW-1:0]   m1_hwdata,
  input  wire [DW/8-1:0] m1_hwstrb,
  output wire            m1_hready,
  // to the uncore
  output wire [AW-1:0]   s_haddr,
  output wire [1:0]      s_htrans,
  output wire            s_hwrite,
  output wire [2:0]      s_hsize,
  output wire [2:0]      s_hburst,
  output wire [3:0]      s_hprot,
  output wire            s_hmastlock,
  output wire [DW-1:0]   s_hwdata,
  output wire [DW/8-1:0] s_hwstrb,
  input  wire            s_hready,
  // HRDATA / HRESP go straight from the uncore to both masters (only the data-phase owner looks)
  output wire            grant_m1     // for debug / performance counters
);
  reg g;      // address-phase owner
  reg d;      // data-phase owner

  wire g_idle = (g ? m1_htrans : m0_htrans) == 2'b00;
  wire m0_req = m0_htrans[1];
  wire m1_req = m1_htrans[1];

  always @(posedge HCLK or negedge HRESETn) begin
    if (!HRESETn) begin
      g <= 1'b0;
      d <= 1'b0;
    end else if (s_hready) begin
      d <= g;
      if (g_idle) g <= g ? 1'b0 : m1_req;          // hand over, or park on the core
    end
  end

  assign s_haddr     = g ? m1_haddr     : m0_haddr;
  assign s_htrans    = g ? m1_htrans    : m0_htrans;
  assign s_hwrite    = g ? m1_hwrite    : m0_hwrite;
  assign s_hsize     = g ? m1_hsize     : m0_hsize;
  assign s_hburst    = g ? m1_hburst    : m0_hburst;
  assign s_hprot     = g ? m1_hprot     : m0_hprot;
  assign s_hmastlock = g ? m1_hmastlock : m0_hmastlock;
  assign s_hwdata    = d ? m1_hwdata    : m0_hwdata;
  assign s_hwstrb    = d ? m1_hwstrb    : m0_hwstrb;

  assign m0_hready = s_hready && !g;
  assign m1_hready = s_hready &&  g;
  assign grant_m1  = g;
endmodule
