// ---------------------------------------------------------------------------------------------
// acc_dma - AHB-Lite bus master of the accelerator (connects to the Wally uncore bus through
// acc_ahb_arb). Three jobs:
//   LOAD   system memory -> one internal memory (weights, params, LUTs, input windows)
//   STORE  one internal memory -> system memory (activations / buffers, debug)
//   RESULT the 16-word result record of an inference -> system memory
// Single transfers (HBURST = SINGLE) with an IDLE cycle between them, so the CPU always gets
// the bus back between beats. Beats are HDW bits wide and aligned (HSIZE = log2(HDW/8));
// result words are 32-bit (HSIZE = 2) with the matching HWSTRB lanes.
// Little endian: byte k of a beat at address A is the byte at A + k, the same layout as the
// C arrays in acc_weights.h.
// ---------------------------------------------------------------------------------------------
module acc_dma #(
  parameter integer HDW = 32,        // AHB data width (Wally: XLEN = 32 or 64)
  parameter integer HAW = 32         // AHB address width
) (
  input  wire              clk,
  input  wire              rst_n,
  // commands (one-cycle pulses, only while idle)
  input  wire              go_load,
  input  wire              go_store,
  input  wire              go_result,
  input  wire [HAW-1:0]    sys_addr,     // byte address in system memory (sampled with go)
  input  wire [2:0]        sel,          // internal memory (0 W, 1 P, 2 LUT, 3 PLUT, 4 IN, 5 A, 6 B)
  input  wire [15:0]       mem_start,    // first internal word
  input  wire [16:0]       len,          // internal words
  input  wire [511:0]      record,       // result record, word i = record[32*i +: 32]
  output reg               busy,
  output reg               done,         // pulse
  output reg               err,          // HRESP error seen (sticky until next command)
  // internal memory port (owned while busy)
  output reg               m_en,
  output reg               m_we,
  output reg  [2:0]        m_sel,
  output reg  [15:0]       m_addr,
  output reg  [63:0]       m_wdata,
  input  wire [63:0]       m_rdata,
  // AHB-Lite master
  output reg  [HAW-1:0]    HADDR,
  output reg  [1:0]        HTRANS,
  output reg               HWRITE,
  output reg  [2:0]        HSIZE,
  output wire [2:0]        HBURST,
  output wire [3:0]        HPROT,
  output wire              HMASTLOCK,
  output reg  [HDW-1:0]    HWDATA,
  output reg  [HDW/8-1:0]  HWSTRB,
  input  wire [HDW-1:0]    HRDATA,
  input  wire              HREADY,
  input  wire              HRESP
);
  localparam integer BPB   = HDW / 8;               // bytes per beat
  localparam [2:0]   BSIZE = (HDW == 64) ? 3'd3 : 3'd2;

  assign HBURST    = 3'b000;     // SINGLE
  assign HPROT     = 4'b0011;    // data, privileged, non-bufferable, non-cacheable
  assign HMASTLOCK = 1'b0;

  // bytes per internal word: W, P = 8; PLUT = 2; LUT, IN, A, B = 1
  function [3:0] bpw_of(input [2:0] s);
    bpw_of = (s == 3'd0 || s == 3'd1) ? 4'd8 : (s == 3'd3) ? 4'd2 : 4'd1;
  endfunction

  localparam S_IDLE = 4'd0, S_RD_A = 4'd1, S_RD_D = 4'd2, S_MWR = 4'd3, S_MRD = 4'd4,
             S_MRD_W = 4'd5, S_WR_A = 4'd6, S_WR_D = 4'd7, S_RES_A = 4'd8, S_RES_D = 4'd9,
             S_DONE = 4'd10;
  reg [3:0]     st;
  reg [HAW-1:0] addr;          // next system address
  reg [HAW-1:0] rbase;         // result record base (sys_addr is only valid with the go pulse)
  reg [16:0]    left;          // internal words still to move
  reg [3:0]     bpw;           // bytes per internal word
  reg [63:0]    buf_q;         // one chunk = max(bpw, BPB) bytes
  reg [3:0]     nb, nbt;       // beat index / beats per chunk
  reg [3:0]     nw, nwt;       // word index / words per chunk
  reg [4:0]     ri;            // result word index (order 0..6, 8..15, 7: sequence word last)
  wire [3:0]    chunk = (bpw > BPB) ? bpw : BPB;

  wire [31:0]   res_word = record[32 * ri[3:0] +: 32];
  wire [63:0]   word_mask = (bpw == 4'd8) ? 64'hffff_ffff_ffff_ffff :
                            (bpw == 4'd2) ? 64'h0000_0000_0000_ffff : 64'h0000_0000_0000_00ff;

  always @(*) begin
    // AHB address phase is presented only in the *_A states
    HTRANS = 2'b00;
    HWRITE = 1'b0;
    HSIZE  = BSIZE;
    HADDR  = addr;
    case (st)
      S_RD_A:  begin HTRANS = 2'b10; end
      S_WR_A:  begin HTRANS = 2'b10; HWRITE = 1'b1; end
      S_RES_A: begin HTRANS = 2'b10; HWRITE = 1'b1; HSIZE = 3'd2; end
      default: ;
    endcase
  end

  always @(*) begin
    m_en    = 1'b0;
    m_we    = 1'b0;
    m_wdata = (buf_q >> (8 * bpw * nw)) & word_mask;
    if (st == S_MWR) begin m_en = 1'b1; m_we = 1'b1; end
    if (st == S_MRD) begin m_en = 1'b1; end
  end

  integer i;
  always @(posedge clk or negedge rst_n) begin
    if (!rst_n) begin
      st <= S_IDLE; busy <= 1'b0; done <= 1'b0; err <= 1'b0; addr <= 0; left <= 0; bpw <= 4'd1;
      buf_q <= 0; rbase <= 0; nb <= 0; nbt <= 0; nw <= 0; nwt <= 0; ri <= 0; m_sel <= 0; m_addr <= 0;
      HWDATA <= 0; HWSTRB <= 0;
    end else begin
      done <= 1'b0;
      case (st)
        S_IDLE: begin
          if (go_load || go_store) begin
            busy <= 1'b1; err <= 1'b0;
            addr <= sys_addr; left <= len; m_sel <= sel; m_addr <= mem_start;
            bpw  <= bpw_of(sel);
            nbt  <= ((bpw_of(sel) > BPB) ? bpw_of(sel) : BPB) / BPB;
            nwt  <= ((bpw_of(sel) > BPB) ? bpw_of(sel) : BPB) / bpw_of(sel);
            nb <= 0; nw <= 0; buf_q <= 0;
            st <= (len == 0) ? S_DONE : go_load ? S_RD_A : S_MRD;
          end else if (go_result) begin
            busy <= 1'b1; err <= 1'b0; addr <= sys_addr; rbase <= sys_addr; ri <= 0;
            st <= S_RES_A;
          end
        end
        // ---------------- LOAD: beats into the chunk buffer, then words out of it
        S_RD_A: if (HREADY) st <= S_RD_D;
        S_RD_D: if (HREADY) begin
          if (HRESP) begin err <= 1'b1; st <= S_DONE; end
          else begin
            for (i = 0; i < 8; i = i + 1)
              if (i >= nb * BPB && i < (nb + 1) * BPB) buf_q[8*i +: 8] <= HRDATA[8*(i - nb*BPB) +: 8];
            addr <= addr + BPB;
            if (nb == nbt - 1) begin nb <= 0; nw <= 0; st <= S_MWR; end
            else begin nb <= nb + 1'b1; st <= S_RD_A; end
          end
        end
        S_MWR: begin
          m_addr <= m_addr + 1'b1;
          left   <= left - 1'b1;
          if (left == 1) st <= S_DONE;
          else if (nw == nwt - 1) begin nw <= 0; st <= S_RD_A; end
          else nw <= nw + 1'b1;
        end
        // ---------------- STORE: words into the chunk buffer, then beats out of it
        S_MRD: begin m_addr <= m_addr + 1'b1; st <= S_MRD_W; end
        S_MRD_W: begin
          for (i = 0; i < 8; i = i + 1)
            if (i >= nw * bpw && i < (nw + 1) * bpw) buf_q[8*i +: 8] <= m_rdata[8*(i - nw*bpw) +: 8];
          left <= left - 1'b1;
          if (nw == nwt - 1 || left == 1) begin nw <= 0; nb <= 0; st <= S_WR_A; end
          else begin nw <= nw + 1'b1; st <= S_MRD; end
        end
        S_WR_A: if (HREADY) begin
          st     <= S_WR_D;
          HWDATA <= buf_q[8 * BPB * nb +: HDW];
          HWSTRB <= {(HDW/8){1'b1}};
        end
        S_WR_D: if (HREADY) begin
          addr <= addr + BPB;
          if (HRESP) begin err <= 1'b1; st <= S_DONE; end
          else if (nb != nbt - 1) begin nb <= nb + 1'b1; st <= S_WR_A; end
          else if (left == 0) st <= S_DONE;
          else begin nb <= 0; buf_q <= 0; st <= S_MRD; end
        end
        // ---------------- RESULT record: 16 words, the sequence word (7) last
        S_RES_A: if (HREADY) begin
          st     <= S_RES_D;
          HWDATA <= {(HDW/32){res_word}};
          HWSTRB <= (HDW == 64) ? (addr[2] ? 8'hf0 : 8'h0f) : {(HDW/8){1'b1}};
        end
        S_RES_D: if (HREADY) begin
          if (HRESP) begin err <= 1'b1; st <= S_DONE; end
          else if (ri == 5'd7) st <= S_DONE;
          else begin
            ri   <= (ri == 5'd6) ? 5'd8 : (ri == 5'd15) ? 5'd7 : ri + 1'b1;
            addr <= rbase + 4 * ((ri == 5'd6) ? 5'd8 : (ri == 5'd15) ? 5'd7 : ri + 1'b1);
            st   <= S_RES_A;
          end
        end
        S_DONE: begin busy <= 1'b0; done <= 1'b1; st <= S_IDLE; end
        default: st <= S_IDLE;
      endcase
    end
  end
endmodule
