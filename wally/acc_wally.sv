///////////////////////////////////////////
// acc_wally.sv
//
// Purpose: CORE-V Wally wrapper of the reliability-aware fusion accelerator (acc_top).
//   - APB slave on slot 7 of Wally's AHB->APB bridge (registers, memory window)
//   - AHB-Lite master (DMA of weights / inputs from memory, result record write-back),
//     arbitrated with the core by acc_ahb_arb in wallypipelinedsoc
//   - one PLIC source (PLIC_ACC_ID)
// Registers are 32 bits; on RV64 the 32-bit store data is taken from PWDATA[31:0] and the read
// data is returned on both halves, as gpio_apb and pwm_apb do.
////////////////////////////////////////////////////////////////////////////////////////////////

module acc_wally import cvw::*; #(parameter cvw_t P) (
  input  logic                 PCLK, PRESETn,
  input  logic                 PSEL,
  input  logic [11:0]          PADDR,
  input  logic [P.XLEN-1:0]    PWDATA,
  input  logic [P.XLEN/8-1:0]  PSTRB,
  input  logic                 PWRITE,
  input  logic                 PENABLE,
  output logic [P.XLEN-1:0]    PRDATA,
  output logic                 PREADY,
  output logic                 ACCIntr,
  // AHB-Lite master
  output logic [P.PA_BITS-1:0] HADDR,
  output logic [1:0]           HTRANS,
  output logic                 HWRITE,
  output logic [2:0]           HSIZE, HBURST,
  output logic [3:0]           HPROT,
  output logic                 HMASTLOCK,
  output logic [P.AHBW-1:0]    HWDATA,
  output logic [P.XLEN/8-1:0]  HWSTRB,
  input  logic [P.AHBW-1:0]    HRDATA,
  input  logic                 HREADY,
  input  logic                 HRESP
);
  logic [31:0] Dout;
  logic        pslverr;

  /* verilator lint_off UNUSEDSIGNAL */
  logic [P.XLEN/8-1:0] unused_pstrb;
  assign unused_pstrb = PSTRB;   // registers are written as whole words
  /* verilator lint_on UNUSEDSIGNAL */

  acc_top #(.HDW(P.AHBW), .HAW(P.PA_BITS)) acc (
    .clk(PCLK), .rst_n(PRESETn), .test_en(1'b0),
    .psel(PSEL), .penable(PENABLE), .pwrite(PWRITE), .paddr(PADDR), .pwdata(PWDATA[31:0]),
    .prdata(Dout), .pready(PREADY), .pslverr(pslverr), .irq(ACCIntr),
    .m_haddr(HADDR), .m_htrans(HTRANS), .m_hwrite(HWRITE), .m_hsize(HSIZE), .m_hburst(HBURST),
    .m_hprot(HPROT), .m_hmastlock(HMASTLOCK), .m_hwdata(HWDATA), .m_hwstrb(HWSTRB),
    .m_hrdata(HRDATA), .m_hready(HREADY), .m_hresp(HRESP));

  if (P.XLEN == 64) assign PRDATA = {Dout, Dout};
  else              assign PRDATA = Dout;
endmodule
