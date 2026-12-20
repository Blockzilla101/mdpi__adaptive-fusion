///////////////////////////////////////////
// tb_soc.sv - CORE-V Wally SoC (wallypipelinedsoc) with the fusion accelerator in its uncore,
// running soc_test.elf (main.c) from the uncore RAM. The program reports through the GPIO
// output pins: 0x600D = pass, 0xBADn = failure in step n.
////////////////////////////////////////////////////////////////////////////////////////////////
`timescale 1ns/1ps
module tb_soc;
  import cvw::*;
  `include "config.vh"
  `include "parameter-defs.vh"

  logic        clk = 0, reset_ext = 1;
  logic [31:0] GPIOOUT, GPIOEN;
  logic        HCLK, HRESETn, HSELEXT, HWRITE, HMASTLOCK, HREADY, reset;
  logic [P.PA_BITS-1:0] HADDR;
  logic [P.AHBW-1:0]    HWDATA;
  logic [P.XLEN/8-1:0]  HWSTRB;
  logic [2:0]  HSIZE, HBURST;
  logic [3:0]  HPROT, SPICS, SDCCS, PWMGPIO;
  logic [1:0]  HTRANS;
  logic        UARTSout, SPIOut, SPICLK, SDCCmd, SDCCLK;

  always #5 clk = ~clk;

  wallypipelinedsoc #(P) dut(
    .clk, .reset_ext, .reset, .HRDATAEXT('0), .HREADYEXT(1'b1), .HRESPEXT(1'b0), .HSELEXT,
    .ExternalStall(1'b0), .HCLK, .HRESETn, .HADDR, .HWDATA, .HWSTRB, .HWRITE, .HSIZE, .HBURST,
    .HPROT, .HTRANS, .HMASTLOCK, .HREADY, .GPIOIN(32'b0), .GPIOOUT, .GPIOEN, .UARTSin(1'b1),
    .UARTSout, .SPIIn(1'b0), .SPIOut, .SPICS, .SPICLK, .SDCIn(1'b0), .SDCCmd, .SDCCS, .SDCCLK,
    .PWMGPIO);

  longint cyc = 0, acc_bus = 0, acc_beats = 0;
  always @(posedge clk) begin
    cyc <= cyc + 1;
    if (dut.accarb.arb.g) acc_bus <= acc_bus + 1;
    if (dut.accarb.arb.g && HTRANS[1] && HREADY) acc_beats <= acc_beats + 1;
  end

  logic [31:0] last = 0;
  always @(posedge clk) if (!reset && GPIOOUT != last) begin
    last <= GPIOOUT;
    $display("[%0d] GPIO = %h", cyc, GPIOOUT);
    if (GPIOOUT == 32'h600D) begin
      $display("accelerator owned the AHB bus %0d of %0d cycles, %0d transfers", acc_bus, cyc, acc_beats);
      $display("PASS: Wally ran the accelerator test program");
      $finish;
    end
    if (GPIOOUT[31:4] == 28'hBAD) begin
      $display("FAIL: program reported failure in step %0d", GPIOOUT[3:0]);
      $finish;
    end
  end

  initial begin
    $readmemh("soc_test.memfile", dut.uncoregen.uncore.ram.ram.memory.ram.RAM);
    repeat (10) @(posedge clk);
    reset_ext = 0;
  end
  initial begin
    #200_000_000;
    $display("FAIL: timeout, GPIO = %h", GPIOOUT);
    $finish;
  end
endmodule
