// ---------------------------------------------------------------------------------------------
// tb_acc_ahb - the accelerator as an AHB master on a shared bus, the way it sits in the Wally
// SoC: acc_ahb_arb arbitrates between a random-traffic "core" master (M0, checks its own reads)
// and the accelerator DMA (M1); the slave is a RAM with random wait states.
// Flow per test: DMA-load weights / params / LUTs / power table from RAM, then for every case
// put the input windows in RAM, START with AUTO_IN + RES_WB, wait for the IRQ, and check the
// result record the accelerator wrote to RAM. Also checks a DMA STORE (LUT memory -> RAM).
//   iverilog -g2005 -DTB_HDW=64 -I ../rtl -I ../rtl/gen -I vec -o sim_ahb tb_acc_ahb.v <rtl>
// ---------------------------------------------------------------------------------------------
`timescale 1ns/1ps
`include "tv_params.vh"
`ifndef TB_HDW
`define TB_HDW 64
`endif

module tb_acc_ahb;
  localparam integer DW = `TB_HDW;
  localparam integer NB = DW / 8;
  localparam [31:0] RAM_BASE = 32'h8000_0000;
  localparam integer RAM_BYTES = 1 << 20;
  localparam [31:0] A_W = 32'h8000_0000, A_P = 32'h8002_0000, A_LUT = 32'h8002_4000,
                    A_PLUT = 32'h8002_6000, A_IN = 32'h8003_0000, A_RES = 32'h8006_0000,
                    A_STORE = 32'h8007_0000, A_CORE = 32'h800F_0000;

  reg clk = 0, rst_n = 0;
  always #5 clk = ~clk;

  // ---------------------------------------------------------------- APB driver
  reg         psel = 0, penable = 0, pwrite = 0;
  reg  [11:0] paddr = 0;
  reg  [31:0] pwdata = 0;
  wire [31:0] prdata;
  wire        pready, pslverr, irq;

  task apb_write(input [11:0] a, input [31:0] d);
    begin
      @(posedge clk); #1; psel = 1; penable = 0; pwrite = 1; paddr = a; pwdata = d;
      @(posedge clk); #1; penable = 1;
      @(posedge clk); while (!pready) @(posedge clk);
      #1; psel = 0; penable = 0;
    end
  endtask
  task apb_read(input [11:0] a, output [31:0] d);
    begin
      @(posedge clk); #1; psel = 1; penable = 0; pwrite = 0; paddr = a;
      @(posedge clk); #1; penable = 1;
      @(posedge clk); while (!pready) @(posedge clk);
      d = prdata; #1; psel = 0; penable = 0;
    end
  endtask

  // ---------------------------------------------------------------- bus
  wire [31:0]   m1_haddr, m0_haddr, s_haddr;
  wire [1:0]    m1_htrans, s_htrans;
  wire          m1_hwrite, s_hwrite, m1_hmastlock, s_hmastlock;
  wire [2:0]    m1_hsize, m1_hburst, s_hsize, s_hburst;
  wire [3:0]    m1_hprot, s_hprot;
  wire [DW-1:0] m1_hwdata, s_hwdata, s_hrdata;
  wire [NB-1:0] m1_hwstrb, s_hwstrb;
  wire          s_hready, m0_hready, m1_hready, s_hresp, grant_m1;

  acc_top #(.HDW(DW), .HAW(32)) dut (
    .clk(clk), .rst_n(rst_n), .test_en(1'b0), .psel(psel), .penable(penable), .pwrite(pwrite),
    .paddr(paddr), .pwdata(pwdata), .prdata(prdata), .pready(pready), .pslverr(pslverr), .irq(irq),
    .m_haddr(m1_haddr), .m_htrans(m1_htrans), .m_hwrite(m1_hwrite), .m_hsize(m1_hsize),
    .m_hburst(m1_hburst), .m_hprot(m1_hprot), .m_hmastlock(m1_hmastlock), .m_hwdata(m1_hwdata),
    .m_hwstrb(m1_hwstrb), .m_hrdata(s_hrdata), .m_hready(m1_hready), .m_hresp(s_hresp));

  // random-traffic core master (M0)
  reg          c_en = 0;
  reg          a_v = 0, d_v = 0, a_w = 0, d_w = 0;
  reg  [31:0]  a_a = 0, d_a = 0;
  reg  [DW-1:0] a_d = 0, d_d = 0;
  reg  [DW-1:0] shadow [0:511];
  integer core_ops = 0, core_err = 0, k;
  initial for (k = 0; k < 512; k = k + 1) shadow[k] = 0;
  assign m0_haddr = a_a;
  wire [1:0] m0_htrans = a_v ? 2'b10 : 2'b00;

  function [DW-1:0] rnd_data(input integer s);
    rnd_data = {$random(s), $random(s)};
  endfunction
  integer seed = 11;
  always @(posedge clk) if (rst_n && m0_hready) begin
    if (d_v) begin
      if (d_w) shadow[(d_a - A_CORE) / NB] <= d_d;
      else if (s_hrdata !== shadow[(d_a - A_CORE) / NB]) begin
        core_err = core_err + 1;
        $display("  core read mismatch @%h: %h vs %h", d_a, s_hrdata, shadow[(d_a - A_CORE) / NB]);
      end
      core_ops = core_ops + 1;
    end
    d_v <= a_v; d_w <= a_w; d_a <= a_a; d_d <= a_d;
    a_v <= c_en && ($random(seed) & 1);
    a_w <= $random(seed) & 1;
    a_a <= A_CORE + NB * ({$random(seed)} % 64);
    a_d <= rnd_data(seed);
  end

  acc_ahb_arb #(.AW(32), .DW(DW)) u_arb (
    .HCLK(clk), .HRESETn(rst_n),
    .m0_haddr(m0_haddr), .m0_htrans(m0_htrans), .m0_hwrite(a_w), .m0_hsize(DW == 64 ? 3'd3 : 3'd2),
    .m0_hburst(3'd0), .m0_hprot(4'b0011), .m0_hmastlock(1'b0), .m0_hwdata(d_d),
    .m0_hwstrb({NB{1'b1}}), .m0_hready(m0_hready),
    .m1_haddr(m1_haddr), .m1_htrans(m1_htrans), .m1_hwrite(m1_hwrite), .m1_hsize(m1_hsize),
    .m1_hburst(m1_hburst), .m1_hprot(m1_hprot), .m1_hmastlock(m1_hmastlock),
    .m1_hwdata(m1_hwdata), .m1_hwstrb(m1_hwstrb), .m1_hready(m1_hready),
    .s_haddr(s_haddr), .s_htrans(s_htrans), .s_hwrite(s_hwrite), .s_hsize(s_hsize),
    .s_hburst(s_hburst), .s_hprot(s_hprot), .s_hmastlock(s_hmastlock), .s_hwdata(s_hwdata),
    .s_hwstrb(s_hwstrb), .s_hready(s_hready), .grant_m1(grant_m1));

  // RAM slave with random wait states
  reg  [7:0]  mem [0:RAM_BYTES-1];
  reg         dp_v = 0, dp_w = 0;
  reg  [31:0] dp_a = 0;
  reg  [1:0]  wcnt = 0;
  integer     rseed = 5, b;
  assign s_hready = !dp_v || (wcnt == 0);
  assign s_hresp  = 1'b0;
  wire [31:0] dp_base = (dp_a - RAM_BASE) & ~(NB - 1);
  genvar gb;
  generate for (gb = 0; gb < NB; gb = gb + 1) begin : g_rd
    assign s_hrdata[8*gb +: 8] = mem[dp_base + gb];
  end endgenerate
  always @(posedge clk) begin
    if (dp_v && wcnt != 0) wcnt <= wcnt - 1'b1;
    else begin
      if (dp_v && dp_w)
        for (b = 0; b < NB; b = b + 1) if (s_hwstrb[b]) mem[dp_base + b] <= s_hwdata[8*b +: 8];
      if (s_htrans[1]) begin
        dp_v <= 1'b1; dp_w <= s_hwrite; dp_a <= s_haddr; wcnt <= {$random(rseed)} % 3;
      end else dp_v <= 1'b0;
    end
  end

  // ---------------------------------------------------------------- images
  reg [63:0] wimg   [0:`TV_W_WORDS-1];
  reg [63:0] pimg   [0:`TV_P_WORDS-1];
  reg [7:0]  lutimg [0:`TV_LUT_WORDS-1];
  reg [15:0] plutimg[0:255];
  reg [7:0]  inimg  [0:`TV_IN_WORDS-1];
  integer i, j, errors = 0;

  task put64(input [31:0] a, input [63:0] v);
    for (j = 0; j < 8; j = j + 1) mem[a - RAM_BASE + j] = v[8*j +: 8];
  endtask
  function [31:0] get32(input [31:0] a);
    get32 = {mem[a - RAM_BASE + 3], mem[a - RAM_BASE + 2], mem[a - RAM_BASE + 1], mem[a - RAM_BASE]};
  endfunction
  task check(input [8*24-1:0] what, input [31:0] got, input [31:0] exp);
    if (got !== exp) begin
      $display("  MISMATCH %0s: got %h expected %h", what, got, exp); errors = errors + 1;
    end
  endtask

  task dma_load(input [2:0] sel, input [31:0] sys, input integer n);
    reg [31:0] st;
    begin
      apb_write(12'h030, sel); apb_write(12'h034, 0);
      apb_write(12'h080, sys); apb_write(12'h084, n); apb_write(12'h088, 1);
      st = 32'h2000; while (st & 32'h2000) apb_read(12'h004, st);
      if (st & 32'h4000) begin $display("  DMA error"); errors = errors + 1; end
      apb_write(12'h004, 32'h8000);
    end
  endtask

  integer fd, r, n, qsrc, th, nsqi, w0, w1, w2, byp, cls, c, t0, seqexp;
  reg [31:0] qword, mask, lg [0:7], rd;
  reg [8*256-1:0] line;
  reg [8*64-1:0] fname;

  initial begin
    $readmemh("vec/w.hex", wimg);
    $readmemh("vec/p.hex", pimg);
    $readmemh("vec/lut.hex", lutimg);
    $readmemh("vec/plut.hex", plutimg);
    for (i = 0; i < RAM_BYTES; i = i + 1) mem[i] = 0;
    for (i = 0; i < `TV_W_WORDS; i = i + 1) put64(A_W + 8 * i, wimg[i]);
    for (i = 0; i < `TV_P_WORDS; i = i + 1) put64(A_P + 8 * i, pimg[i]);
    for (i = 0; i < `TV_LUT_WORDS; i = i + 1) mem[A_LUT - RAM_BASE + i] = lutimg[i];
    for (i = 0; i < 256; i = i + 1) begin
      mem[A_PLUT - RAM_BASE + 2 * i] = plutimg[i][7:0]; mem[A_PLUT - RAM_BASE + 2 * i + 1] = plutimg[i][15:8];
    end
    repeat (5) @(posedge clk);
    rst_n = 1;
    c_en = 1;                                         // core traffic on the bus from now on
    $display("AHB data width %0d: DMA-loading the model from RAM ...", DW);
    t0 = $time;
    dma_load(3'd0, A_W, `TV_W_WORDS);
    dma_load(3'd1, A_P, `TV_P_WORDS);
    dma_load(3'd2, A_LUT, `TV_LUT_WORDS);
    dma_load(3'd3, A_PLUT, 256);
    $display("  model loaded in %0d cycles (core issued %0d transfers meanwhile)", ($time - t0) / 10, core_ops);
    apb_write(12'h014, `TV_ZQ);
    // DMA STORE: LUT memory back to RAM
    apb_write(12'h030, 2); apb_write(12'h034, 0);
    apb_write(12'h080, A_STORE); apb_write(12'h084, `TV_LUT_WORDS); apb_write(12'h088, 2);
    rd = 32'h2000; while (rd & 32'h2000) apb_read(12'h004, rd);
    apb_write(12'h004, 32'h8000);
    for (i = 0; i < `TV_LUT_WORDS; i = i + 1)
      if (mem[A_STORE - RAM_BASE + i] !== lutimg[i]) begin
        if (errors < 5) $display("  STORE mismatch at %0d", i); errors = errors + 1;
      end
    apb_write(12'h08C, A_RES);
    apb_write(12'h090, A_IN);

    seqexp = 0;
    fd = $fopen("vec/cases.txt", "r");
    r = 19;
    while (r == 19) begin
      r = $fscanf(fd, "%d %d %d %h %h %d %d %d %d %d %d %h %h %h %h %h %h %h %h",
                  n, qsrc, th, qword, mask, nsqi, w0, w1, w2, byp, cls,
                  lg[0], lg[1], lg[2], lg[3], lg[4], lg[5], lg[6], lg[7]);
      if (r == 19 && qsrc == 0) begin                 // software-quality cases (no SQI stream)
        k = $fgets(line, fd);
        $display("case %0d:%0s", n, line);
        $sformat(fname, "vec/case%0d_in.hex", n);
        $readmemh(fname, inimg);
        for (i = 0; i < `TV_IN_WORDS; i = i + 1) mem[A_IN - RAM_BASE + i] = inimg[i];
        apb_write(12'h00C, th);
        apb_write(12'h008, qword);
        for (i = 0; i < 64; i = i + 1) mem[A_RES - RAM_BASE + i] = 8'hEE;
        // START | IRQ_EN | RES_WB | AUTO_IN
        apb_write(12'h000, 32'h1B);
        wait (irq);
        seqexp = seqexp + 1;
        check("rec class", get32(A_RES + 0), cls);
        check("rec q/bypass", get32(A_RES + 4), {5'd0, byp[2:0], qword[23:0]});
        check("rec w_eeg", get32(A_RES + 8), w0);
        check("rec w_ecg", get32(A_RES + 12), w1);
        check("rec w_ppg", get32(A_RES + 16), w2);
        check("rec seq", get32(A_RES + 28), seqexp);
        for (c = 0; c < `TV_NCLS; c = c + 1) check("rec logit", get32(A_RES + 32 + 4 * c), lg[c]);
        apb_read(12'h018, rd);
        $display("  result record written by the accelerator: class %0d, seq %0d, %0d cycles incl. input DMA",
                 get32(A_RES), get32(A_RES + 28), rd);
        apb_write(12'h004, 32'h2);
      end else if (r == 19) k = $fgets(line, fd);
    end
    $fclose(fd);
    $display("core master: %0d transfers, %0d read mismatches", core_ops, core_err);
    errors = errors + core_err;
    if (errors == 0 && seqexp > 0) $display("PASS: AHB DMA, result write-back and bus sharing");
    else $display("FAIL: %0d mismatches", errors);
    $finish;
  end
  initial begin #3_000_000_000; $display("FAIL: timeout"); $finish; end
endmodule
