// ---------------------------------------------------------------------------------------------
// tb_acc - self-checking testbench. Loads the memory images through the APB memory window
// (the same path the firmware uses), runs every case of vec/cases.txt and compares quality,
// fusion weights, bypass mask, logits and class with the bit-exact Python model.
//   iverilog -g2005 -I ../rtl -I ../rtl/gen -I vec -o sim tb_acc.v ../rtl/*.v ../rtl/gen/*.v
// ---------------------------------------------------------------------------------------------
`timescale 1ns/1ps
`include "tv_params.vh"

module tb_acc;
  reg clk = 0, rst_n = 0;
  always #5 clk = ~clk;   // 100 MHz

  reg         psel = 0, penable = 0, pwrite = 0;
  reg  [11:0] paddr = 0;
  reg  [31:0] pwdata = 0;
  wire [31:0] prdata;
  wire        pready, pslverr, irq;

  acc_top dut (.clk(clk), .rst_n(rst_n), .test_en(1'b0), .psel(psel), .penable(penable),
               .pwrite(pwrite), .paddr(paddr), .pwdata(pwdata), .prdata(prdata), .pready(pready),
               .pslverr(pslverr), .irq(irq));

  integer errors = 0;

  task apb_write(input [11:0] a, input [31:0] d);
    begin
      @(posedge clk); #1;
      psel = 1; penable = 0; pwrite = 1; paddr = a; pwdata = d;
      @(posedge clk); #1;
      penable = 1;
      @(posedge clk);
      while (!pready) @(posedge clk);
      #1; psel = 0; penable = 0;
    end
  endtask

  task apb_read(input [11:0] a, output [31:0] d);
    begin
      @(posedge clk); #1;
      psel = 1; penable = 0; pwrite = 0; paddr = a;
      @(posedge clk); #1;
      penable = 1;
      @(posedge clk);
      while (!pready) @(posedge clk);
      d = prdata;
      #1; psel = 0; penable = 0;
    end
  endtask

  // memory images
  reg [63:0] wimg   [0:`TV_W_WORDS-1];
  reg [63:0] pimg   [0:`TV_P_WORDS-1];
  reg [7:0]  lutimg [0:`TV_LUT_WORDS-1];
  reg [15:0] plutimg[0:255];
  reg [7:0]  inimg  [0:`TV_IN_WORDS-1];
  reg [31:0] sqiimg [0:65535];   // only the first nsqi words are used

  task load_mem64(input [2:0] sel, input integer n, input integer which);
    integer k; reg [63:0] v;
    begin
      apb_write(12'h030, sel); apb_write(12'h034, 0);
      for (k = 0; k < n; k = k + 1) begin
        v = (which == 0) ? wimg[k] : pimg[k];
        apb_write(12'h038, v[31:0]); apb_write(12'h03C, v[63:32]);
      end
    end
  endtask

  task load_mem8(input [2:0] sel, input integer n, input integer which);
    integer k;
    begin
      apb_write(12'h030, sel); apb_write(12'h034, 0);
      for (k = 0; k < n; k = k + 1)
        apb_write(12'h038, (which == 0) ? lutimg[k] : (which == 1) ? plutimg[k] : inimg[k]);
    end
  endtask

  task check(input [8*24-1:0] what, input [31:0] got, input [31:0] exp);
    begin
      if (got !== exp) begin
        $display("  MISMATCH %0s: got %h expected %h", what, got, exp);
        errors = errors + 1;
      end
    end
  endtask

  integer fd, r, n, qsrc, th, nsqi, w0, w1, w2, byp, cls, k, c, t0;
`ifdef SAIF
  // Gate-level power windows (Xcelium): one SAIF per window. act_go 0->1 opens a window, 1->0
  // closes it; flow.sram/gls_saif.tcl (xrun -input) watches act_go and runs
  // dumpsaif -scope tb_acc.dut ... -output act_<act_name>.saif / dumpsaif -end.
  // act_windows.txt lists "window duration_ns cycles bypass case_name" for results.tcl
  integer afd;
  time    t_act;
  reg [8*64-1:0] aname;
  reg [8*64-1:0] act_name;
  reg            act_go = 1'b0;
`ifdef SAIF_VCS
  // VCS (make sim_gls_vcs): the SAIF system tasks write the windows themselves
  // ($toggle_report needs a string; VCS ignores $toggle_reset before the first report)
  string saif_file;
  bit    act_reported = 0;
`endif
  task act_start(input [8*64-1:0] wname);
    begin
      act_name = wname;
      act_go = 1'b1;
`ifdef SAIF_VCS
      if (act_reported) $toggle_reset();
      $toggle_start();
`endif
      t_act = $time;
    end
  endtask
  task act_stop(input [8*64-1:0] wname, input integer ncyc, input integer nbyp,
                input [8*256-1:0] cname);
    begin
      act_go = 1'b0;
`ifdef SAIF_VCS
      $toggle_stop();
      saif_file = $sformatf("act_%0s.saif", wname);
      $toggle_report(saif_file, 1.0e-9, "tb_acc.dut");
      act_reported = 1;
`endif
      #1;   // let the dumpsaif -end of this window run before a new one can start
      $fdisplay(afd, "%0s %0d %0d %0d %0s", wname, $time - 1 - t_act, ncyc, nbyp, cname);
      $fflush(afd);
    end
  endtask
`endif
  reg [31:0] qword, mask, lg [0:7], rd, rd2;
  reg [8*256-1:0] line;
  reg [8*64-1:0] fname;
  // +cases=<hex>: bit n runs case n (default all); the gate-level power run only needs a few
  reg [31:0] case_mask;

  initial begin
    if (!$value$plusargs("cases=%h", case_mask)) case_mask = 32'hffffffff;
    $readmemh("vec/w.hex", wimg);
    $readmemh("vec/p.hex", pimg);
    $readmemh("vec/lut.hex", lutimg);
    $readmemh("vec/plut.hex", plutimg);
    repeat (5) @(posedge clk);
    rst_n = 1;

    $display("loading weights through the APB memory window ...");
    load_mem64(3'd0, `TV_W_WORDS, 0);
    load_mem64(3'd1, `TV_P_WORDS, 1);
    load_mem8(3'd2, `TV_LUT_WORDS, 0);
    load_mem8(3'd3, 256, 1);
    apb_write(12'h014, `TV_ZQ);
    // read back a few words
    apb_write(12'h030, 0); apb_write(12'h034, 5);
    apb_read(12'h038, rd); apb_read(12'h03C, rd2);
    check("W readback", {rd2, rd} >> 0, wimg[5][31:0]); check("W readback hi", rd2, wimg[5][63:32]);
    apb_write(12'h030, 2); apb_write(12'h034, 300);
    apb_read(12'h038, rd); check("LUT readback", rd, lutimg[300]);
    apb_read(12'h04C, rd);
    $display("INFO register %h", rd);
`ifdef SAIF
    afd = $fopen("act_windows.txt", "w");
`ifdef SAIF_VCS
    $set_gate_level_monitoring("on");
    $set_toggle_region(tb_acc.dut);
`endif
    // idle: configured, nothing running (all gated clock domains off)
    act_start("idle");
    repeat (20000) @(posedge clk);
    act_stop("idle", 20000, 0, "# idle");
`endif

    fd = $fopen("vec/cases.txt", "r");
    r = 19;
    while (r == 19) begin
      r = $fscanf(fd, "%d %d %d %h %h %d %d %d %d %d %d %h %h %h %h %h %h %h %h",
                  n, qsrc, th, qword, mask, nsqi, w0, w1, w2, byp, cls,
                  lg[0], lg[1], lg[2], lg[3], lg[4], lg[5], lg[6], lg[7]);
      if (r == 19) k = $fgets(line, fd);   // rest of the line (comment)
      if (r == 19 && case_mask[n]) begin
      $display("case %0d: %0s", n, line);
      $sformat(fname, "vec/case%0d_in.hex", n);
      $readmemh(fname, inimg);
      load_mem8(3'd4, `TV_IN_WORDS, 2);
      apb_write(12'h00C, th);
      apb_write(12'h040, {17'd0, mask[6:0], 8'd0});
      if (qsrc) begin
        $sformat(fname, "vec/case%0d_sqi.hex", n);
        $readmemh(fname, sqiimg);
`ifdef SAIF
        $sformat(aname, "sqi_c%0d", n);
        act_start(aname);
`endif
        apb_write(12'h040, {17'd0, mask[6:0], 8'd1});            // clear filters + energies
        for (k = 0; k < nsqi; k = k + 1) apb_write(12'h044, sqiimg[k]);
        apb_write(12'h040, {17'd0, mask[6:0], 8'd4});            // compute
        rd = 32'h1000;
        while (rd & 32'h1000) apb_read(12'h004, rd);
        apb_read(12'h048, rd);
`ifdef SAIF
        act_stop(aname, ($time - t_act) / 10, 0, line);
`endif
        check("SQI q8", rd, qword);
      end else
        apb_write(12'h008, qword);
`ifdef SAIF
      $sformat(aname, "inf_c%0d", n);
      act_start(aname);
`endif
      apb_write(12'h000, {29'd0, qsrc[0], 1'b1, 1'b1});          // IRQ_EN, Q_SRC, START
      t0 = $time;
      wait (irq);
`ifdef SAIF
      apb_read(12'h018, rd);
      apb_read(12'h004, rd2);
      act_stop(aname, rd, rd2[4:2], line);
`endif
      apb_read(12'h018, rd);
      $display("  done in %0d cycles", rd);
      apb_read(12'h004, rd);
      check("bypass", rd[4:2], byp);
      check("class", rd[11:8], cls);
      apb_read(12'h010, rd);  check("Q_USED", rd, qword);
      apb_read(12'h020, rd);  check("w_eeg", rd, w0);
      apb_read(12'h024, rd);  check("w_ecg", rd, w1);
      apb_read(12'h028, rd);  check("w_ppg", rd, w2);
      for (c = 0; c < `TV_NCLS; c = c + 1) begin
        apb_read(12'h050 + 4 * c, rd);
        check("logit", rd, lg[c]);
      end
      apb_read(12'h01C, rd);
      $display("  class %0d, MAC cycles %0d, bypass %b", cls, rd, byp[2:0]);
      apb_write(12'h004, 32'h2);                                 // clear DONE
      if (irq) begin $display("  IRQ did not clear"); errors = errors + 1; end
      end
    end
    $fclose(fd);
`ifdef SAIF
    $fclose(afd);
`endif
    if (errors == 0) $display("PASS: all cases match the bit-exact model");
    else             $display("FAIL: %0d mismatches", errors);
    $finish;
  end

  initial begin
    #2_000_000_000;
    $display("FAIL: timeout");
    $finish;
  end
endmodule
