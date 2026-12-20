// ---------------------------------------------------------------------------------------------
// acc_top - reliability-aware multimodal fusion accelerator
//          (APB slave for configuration, AHB-Lite master for DMA / results, interrupt).
//
//   SQI estimators -> adaptive fusion weights -> selective computation (bypass of modalities
//   with zero weight) -> per-modality fixed-point CNN encoders (one shared engine, run in turn)
//   -> quality-weighted fusion -> classifier head -> argmax -> IRQ.
//
// The network shape comes from the generated acc_cfg.vh / acc_desc_rom.v (acc_convert.py); the
// weights, requantisation parameters and look-up tables are loaded at run time through the
// memory window (MEM_SEL / MEM_ADDR / MEM_DATA_LO / MEM_DATA_HI), so new weights need no new RTL.
//
// Register map (byte offsets, 32-bit registers) -- see README.md for the full description
//   0x00 CTRL      [0] START (write 1)  [1] IRQ_EN  [2] Q_SRC (0 = Q_SW, 1 = hardware SQI)
//   0x04 STATUS    [0] BUSY  [1] DONE (write 1 to clear)  [4:2] BYPASS  [7:5] PRESENT
//                  [11:8] CLASS  [12] SQI_BUSY
//   0x08 Q_SW      [7:0] EEG  [15:8] ECG  [23:16] PPG   quality 0..255 written by software
//   0x0C Q_THRESH  [7:0]  quality below this -> modality treated as missing (0 = as trained)
//   0x10 Q_USED    quality values used by the last run (RO)
//   0x14 ZQ        [15:0] zM  [21:16] zsh   (from acc_weights.h, ACC_ZQ_CSR)
//   0x18 CYCLES    cycles of the last run (RO)
//   0x1C MACS      cycles with a MAC issued in the last run (RO)
//   0x20/24/28     fusion weight EEG / ECG / PPG of the last run, Q16 (RO)
//   0x2C CLASS     predicted class (RO)
//   0x30 MEM_SEL   0 W, 1 PARAM, 2 LUT, 3 PLUT, 4 IN, 5 A, 6 B
//   0x34 MEM_ADDR  word address, auto-increments
//   0x38 MEM_DATA_LO  0x3C MEM_DATA_HI  (64-bit memories: LO then HI, HI commits / advances;
//                  narrower memories: LO only)
//   0x40 SQI_CTRL  [0] CLR_STATE [1] CLR_ENERGY [2] COMPUTE (write 1)  [14:8] EEG channel mask
//                  (stalls while the SQI unit is busy)
//   0x44 SQI_DATA  [15:0] raw sample  [17:16] modality  [20:18] EEG channel  (stalls if busy)
//   0x48 SQI_Q     hardware quality {PPG, ECG, EEG} (RO)
//   0x4C INFO      [3:0] classes [13:4] emb [17:14] lanes/4 [20:18] present
//   0x50..0x6C     LOGIT0..7, int32 (RO)
//   0x80 DMA_SYS   system byte address for a DMA LOAD / STORE (aligned to the bus width)
//   0x84 DMA_LEN   internal words to move (memory = MEM_SEL, first word = MEM_ADDR)
//   0x88 DMA_CTRL  [0] LOAD go (system -> internal)  [1] STORE go (internal -> system)
//                  RO: [8] DMA busy  [9] bus error
//   0x8C RES_ADDR  result record address (64 bytes, 4-byte aligned), CTRL.RES_WB
//   0x90 IN_ADDR   input windows address (ACC_IN_N bytes, bus aligned), CTRL.AUTO_IN
//   0x94 SEQ       inferences completed (RO); also word 7 of the result record
// CTRL [3] RES_WB: write the result record to RES_ADDR over the AHB bus after every inference
//      [4] AUTO_IN: at START, DMA the input windows from IN_ADDR first
// STATUS [13] DMA_BUSY [14] DMA_ERR [15] DMA_DONE (write 1 to clear, also raises the IRQ)
//   0x98 PWR       [0] RET_EN: weights / params / LUTs / input memory go to retention when idle
//                  [1] PD_EN: activation scratch A / B is powered down when idle (contents lost)
//                  RO: [8] retention active [9] power-down active [10] memories ready
//                  (reset 0x3: both on). A memory-window / DMA_CTRL / START access waits
//                  (PREADY low) while the memories wake up.
// Result record (32-bit words): 0 class, 1 {bypass[2:0], q_used[23:0]}, 2-4 fusion weights
//      EEG/ECG/PPG, 5 cycles, 6 MAC cycles, 7 sequence number (written last), 8-15 logits 0-7
// ---------------------------------------------------------------------------------------------
`include "acc_defines.vh"

module acc_top #(
  parameter integer HDW = 32,       // AHB master data width (Wally AHBW = XLEN)
  parameter integer HAW = 32,       // AHB master address width (Wally PA_BITS)
  // SRAM power management (cycles of clk)
  parameter integer PWR_IDLE = 16,  // idle cycles before the memories go to sleep
  parameter integer PD_WAKE  = 3    // cycles from PGEN fall to the first access >= 22 ns (ss)
) (
  input  wire        clk,
  input  wire        rst_n,
  input  wire        test_en,      // scan mode: clock gates transparent
  // APB3 slave
  input  wire        psel,
  input  wire        penable,
  input  wire        pwrite,
  input  wire [11:0] paddr,
  input  wire [31:0] pwdata,
  output reg  [31:0] prdata,
  output wire        pready,
  output wire        pslverr,
  output wire        irq,
  // AHB-Lite master (DMA and result write-back) to the SoC bus arbiter
  output wire [HAW-1:0]   m_haddr,
  output wire [1:0]       m_htrans,
  output wire             m_hwrite,
  output wire [2:0]       m_hsize,
  output wire [2:0]       m_hburst,
  output wire [3:0]       m_hprot,
  output wire             m_hmastlock,
  output wire [HDW-1:0]   m_hwdata,
  output wire [HDW/8-1:0] m_hwstrb,
  input  wire [HDW-1:0]   m_hrdata,
  input  wire             m_hready,
  input  wire             m_hresp
);
`include "acc_cfg.vh"
  localparam integer LANES = ACC_LANES;
  localparam [16:0]  IN_WORDS = ACC_IN_N;
  localparam integer WAW   = $clog2(ACC_W_NB * ACC_W_BD);
  localparam integer PAW   = $clog2(ACC_P_NB * ACC_P_BD);
  localparam integer LAW   = $clog2(ACC_LUT_NB * ACC_LUT_BD);
  localparam integer IAW   = $clog2(ACC_IN_NB * ACC_IN_BD);
  localparam integer AAW   = $clog2(ACC_A_NB * ACC_A_BD);
  localparam integer BAW   = $clog2(ACC_B_NB * ACC_B_BD);

  // ------------------------------------------------------------------ registers
  reg        irq_en, q_src, done_flag;
  reg [23:0] q_sw, q_used;
  reg [7:0]  q_thresh;
  reg [15:0] zM;
  reg [5:0]  zsh;
  reg [31:0] cycles, macs;
  reg [2:0]  mem_sel;
  reg [15:0] mem_addr;
  reg [31:0] lo_latch, hi_latch;
  reg [6:0]  eeg_mask;
  reg [3:0]  cls;
  reg signed [31:0] logit [0:7];
  reg [2:0]  bypass_q;
  reg        res_wb, auto_in, dma_done_flag;
  reg [31:0] dma_sys, res_addr, in_addr, seq;
  reg [16:0] dma_len;
  reg        ret_en, pd_en;

  // ------------------------------------------------------------------ controller
  localparam C_IDLE = 4'd0, C_FW = 4'd1, C_FWW = 4'd2, C_MOD = 4'd3, C_OP = 4'd4, C_OPW = 4'd5,
             C_FZ = 4'd6, C_FZW = 4'd7, C_HEAD = 4'd8, C_HEADW = 4'd9, C_ARG = 4'd10,
             C_DMAIN = 4'd11, C_DMAINW = 4'd12, C_RES = 4'd13, C_RESW = 4'd14;
  reg [3:0]  cst;
  reg [1:0]  mi;
  reg [5:0]  op;
  reg [2:0]  opcnt;
  reg        eng_start, fus_start_w, fus_start_z;
  reg [3:0]  am_i;
  reg signed [31:0] am_v;
  wire       busy = (cst != C_IDLE);
  // the engine / fusion unit own the memories, except while the DMA moves the inputs / result
  wire       eng_own = busy && !(cst == C_DMAIN || cst == C_DMAINW || cst == C_RES || cst == C_RESW);
  wire       dma_busy, dma_done, dma_err;
  wire       mem_lock = busy || dma_busy;
  reg        dma_go_in, dma_go_res;

  wire       eng_done, fus_done;
  wire [2:0] bypass;
  wire [16:0] fw0, fw1, fw2;

  // APB decode
  wire apb_setup  = psel && !penable;
  wire apb_access = psel && penable;
  wire [9:0] ra   = paddr[11:2];
  wire wr_ctrl    = apb_access && pready && pwrite && (ra == 10'h00);
  wire start_req  = wr_ctrl && pwdata[0] && !busy && !dma_busy;
  wire sqi_busy;
  wire sqi_wr     = apb_access && pwrite && (ra == 10'h11);
  wire sqi_valid  = sqi_wr && !sqi_busy;
  wire sqi_ctl_wr = apb_access && pwrite && (ra == 10'h10) && !sqi_busy;
  wire sqi_ctl_wt = apb_access && pwrite && (ra == 10'h10) && sqi_busy;
  wire mem_wide   = (mem_sel == 3'd0) || (mem_sel == 3'd1);
  wire mem_lo     = (ra == 10'h0E);
  wire mem_hi     = (ra == 10'h0F);
  // accesses that need the SRAMs awake: memory window, DMA_CTRL, CTRL.START
  wire mem_ready;                  // power controller: every memory awake
  wire apb_mem    = mem_lo || mem_hi || (pwrite && ra == 10'h22) ||
                    (pwrite && ra == 10'h00 && pwdata[0]);
  wire pwr_wait   = apb_mem && !mem_ready && !mem_lock;
  // memory port use by the bus: read issued in the setup phase (or, after a wake-up, in the
  // access phase), data returned in the next cycle
  reg  rd_iss;
  wire bus_rd     = psel && !pwrite && mem_lo && !mem_lock && mem_ready && !rd_iss;
  wire rd_wait    = apb_access && !pwrite && mem_lo && !mem_lock && !rd_iss;
  wire bus_wr     = apb_access && pwrite && !mem_lock && mem_ready && (mem_wide ? mem_hi : mem_lo);
  wire bus_en     = bus_rd || bus_wr;
  wire [63:0] bus_wdata = mem_wide ? {pwdata, lo_latch} : {32'd0, pwdata};
  wire mem_err    = apb_access && mem_lock && (mem_lo || mem_hi || (pwrite && ra == 10'h22));

  // SQI writes wait while it works; memory accesses wait for the memories to wake up
  assign pready  = !((sqi_wr || sqi_ctl_wt) && sqi_busy) && !pwr_wait && !rd_wait;
  wire apb_fin    = apb_access && pready;   // last cycle of a transfer: registers update here
  wire dma_ctl_wr = apb_fin && pwrite && (ra == 10'h22) && !mem_lock;

  always @(posedge clk or negedge rst_n)
    if (!rst_n) rd_iss <= 1'b0;
    else        rd_iss <= bus_rd ? 1'b1 : (apb_fin || !psel) ? 1'b0 : rd_iss;
  assign pslverr = mem_err;
  assign irq     = irq_en && (done_flag || dma_done_flag);

  // ------------------------------------------------------------------ clock gating
  wire gclk_core, gclk_sqi, gclk_dma;
  acc_icg u_icg_dma  (.clk(clk), .en(dma_busy || dma_done || dma_ctl_wr || dma_go_in || dma_go_res), .te(test_en),
                      .gclk(gclk_dma));
  acc_icg u_icg_core (.clk(clk), .en(busy || start_req), .te(test_en), .gclk(gclk_core));
  acc_icg u_icg_sqi  (.clk(clk), .en(sqi_busy || sqi_valid || sqi_ctl_wr), .te(test_en),
                      .gclk(gclk_sqi));

  // ------------------------------------------------------------------ SRAM power control
  // KEEP memories (W, PARAM, LUT, PLUT, IN: loaded by software, must survive) go to retention
  // (RETN = 0), the scratch memories (A, B: rewritten by every inference) are powered down
  // (PGEN = 1) once the accelerator has been idle for PWR_IDLE cycles. A run, a DMA, or an APB
  // access that needs the memories wakes them; the access waits (PREADY) until mem_ready.
  // Macro sequencing: CEN is high for >= PWR_IDLE cycles before RETN falls / PGEN rises,
  // RETN rises one cycle before the first access, PGEN falls PD_WAKE cycles before it.
  wire mem_need = busy || dma_busy || (psel && apb_mem) || test_en;
  reg  [$clog2(PWR_IDLE+1)-1:0] idle_cnt;
  reg  [$clog2(PD_WAKE+1)-1:0]  wake_cnt;
  reg  keep_retn, keep_rdy, scr_pgen;
  wire sleep = (idle_cnt == PWR_IDLE[$clog2(PWR_IDLE+1)-1:0]);
  assign mem_ready = keep_rdy && !scr_pgen && (wake_cnt == 0);

  always @(posedge clk or negedge rst_n)
    if (!rst_n) begin
      idle_cnt <= 0; wake_cnt <= 0; keep_retn <= 1'b1; keep_rdy <= 1'b1; scr_pgen <= 1'b0;
    end else begin
      idle_cnt  <= mem_need ? 0 : sleep ? idle_cnt : idle_cnt + 1'b1;
      keep_retn <= !(sleep && ret_en && !mem_need);
      keep_rdy  <= keep_retn && !(sleep && ret_en && !mem_need);
      if (sleep && pd_en && !mem_need) scr_pgen <= 1'b1;
      else if (scr_pgen && (mem_need || !pd_en)) begin
        scr_pgen <= 1'b0;
        wake_cnt <= PD_WAKE[$clog2(PD_WAKE+1)-1:0];
      end
      else if (wake_cnt != 0) wake_cnt <= wake_cnt - 1'b1;
    end

  // ------------------------------------------------------------------ descriptor ROM
  wire        d_type;
  wire [1:0]  d_mode, d_src, d_dst, d_slot;
  wire [15:0] d_src_base, d_dst_base, d_lin, d_lout;
  wire [9:0]  d_cin, d_cout;
  wire [3:0]  d_k, d_pad;
  wire [1:0]  d_stride;
  wire [17:0] d_wbase;
  wire [13:0] d_pbase, d_lutbase;
  wire [23:0] d_pool_r;
  acc_desc_rom u_rom (
    .idx(op), .op_type(d_type), .mode(d_mode), .src(d_src), .dst(d_dst), .src_base(d_src_base),
    .dst_base(d_dst_base), .cin(d_cin), .cout(d_cout), .k(d_k), .stride(d_stride), .pad(d_pad),
    .lin(d_lin), .lout(d_lout), .wbase(d_wbase), .pbase(d_pbase), .lutbase(d_lutbase),
    .slot(d_slot), .pool_r(d_pool_r));

  // ------------------------------------------------------------------ engine
  wire        e_src_en, e_dst_we, e_w_en, e_p_en, e_lut_en, e_emb_we, e_lg_we, e_mac;
  wire [15:0] e_src_addr, e_dst_addr;
  wire [7:0]  e_dst_wdata;
  wire [17:0] e_w_addr;
  wire [13:0] e_p_addr, e_lut_addr;
  wire [9:0]  e_emb_idx;
  wire signed [15:0] e_emb_val;
  wire [3:0]  e_lg_idx;
  wire signed [31:0] e_lg_val;
  wire [8*LANES-1:0] w_rdata;
  wire [63:0] p_rdata;
  wire [7:0]  in_rdata, a_rdata, b_rdata, lut_rdata;
  wire [15:0] plut_rdata;
  reg  [7:0]  e_src_rdata;

  always @(*)
    case (d_src)
      2'd0: e_src_rdata = in_rdata;
      2'd1: e_src_rdata = a_rdata;
      default: e_src_rdata = b_rdata;
    endcase

  acc_engine #(.LANES(LANES)) u_engine (
    .clk(gclk_core), .rst_n(rst_n), .start(eng_start), .done(eng_done),
    .d_type(d_type), .d_mode(d_mode), .d_src_base(d_src_base), .d_dst_base(d_dst_base),
    .d_cin(d_cin), .d_cout(d_cout), .d_k(d_k), .d_stride(d_stride), .d_pad(d_pad),
    .d_lin(d_lin), .d_lout(d_lout), .d_wbase(d_wbase), .d_pbase(d_pbase),
    .d_lutbase(d_lutbase), .d_pool_r(d_pool_r),
    .src_en(e_src_en), .src_addr(e_src_addr), .src_rdata(e_src_rdata),
    .dst_we(e_dst_we), .dst_addr(e_dst_addr), .dst_wdata(e_dst_wdata),
    .w_en(e_w_en), .w_addr(e_w_addr), .w_rdata(w_rdata),
    .p_en(e_p_en), .p_addr(e_p_addr), .p_rdata(p_rdata),
    .lut_en(e_lut_en), .lut_addr(e_lut_addr), .lut_rdata(lut_rdata),
    .emb_we(e_emb_we), .emb_idx(e_emb_idx), .emb_val(e_emb_val),
    .lg_we(e_lg_we), .lg_idx(e_lg_idx), .lg_val(e_lg_val), .mac_cycle(e_mac));

  // ------------------------------------------------------------------ fusion
  wire        f_plut_en, f_b_we;
  wire [7:0]  f_plut_addr, f_b_wdata;
  wire [15:0] f_b_addr;
  acc_fusion #(.EMB(ACC_EMB)) u_fusion (
    .clk(gclk_core), .rst_n(rst_n), .start_w(fus_start_w), .start_z(fus_start_z), .done(fus_done),
    .q8(q_used), .present(ACC_MOD_PRESENT), .thresh(q_thresh), .zM(zM), .zsh(zsh),
    .plut_en(f_plut_en), .plut_addr(f_plut_addr), .plut_rdata(plut_rdata),
    .emb_we(e_emb_we), .emb_slot(d_slot), .emb_idx(e_emb_idx), .emb_val(e_emb_val),
    .b_we(f_b_we), .b_addr(f_b_addr), .b_wdata(f_b_wdata),
    .w0(fw0), .w1(fw1), .w2(fw2), .bypass(bypass));

  // ------------------------------------------------------------------ SQI
  wire [23:0] sqi_q8;
  acc_sqi u_sqi (
    .clk(gclk_sqi), .rst_n(rst_n), .in_valid(sqi_valid), .in_mod(pwdata[17:16]),
    .in_ch(pwdata[20:18]), .in_sample(pwdata[15:0]),
    .clr_state(sqi_ctl_wr && pwdata[0]), .clr_energy(sqi_ctl_wr && pwdata[1]),
    .compute(sqi_ctl_wr && pwdata[2]), .eeg_mask(eeg_mask), .busy(sqi_busy), .q8(sqi_q8));

  // ------------------------------------------------------------------ memories + port muxes
  // Each memory has one port: the bus owns it when idle, the engine / fusion unit when busy.
  // An op never reads and writes the same activation memory (IN->A->B->A->B->A, fusion -> B).
  // bus side of every memory: the APB memory window, or the DMA while it runs
  wire        dm_en, dm_we;
  wire [2:0]  dm_sel;
  wire [15:0] dm_addr;
  wire [63:0] dm_wdata;
  wire        xb_en    = dma_busy ? dm_en    : bus_en;
  wire        xb_we    = dma_busy ? dm_we    : bus_wr;
  wire [2:0]  xb_sel   = dma_busy ? dm_sel   : mem_sel;
  wire [15:0] xb_addr  = dma_busy ? dm_addr  : mem_addr;
  wire [63:0] xb_wdata = dma_busy ? dm_wdata : bus_wdata;

  wire        w_en   = eng_own ? e_w_en : (xb_en && xb_sel == 3'd0);
  wire [WAW-1:0] w_a = eng_own ? e_w_addr[WAW-1:0] : xb_addr[WAW-1:0];
  acc_mem #(.WIDTH(8*LANES), .NB(ACC_W_NB), .BD(ACC_W_BD), .AW(WAW)) u_wmem (
    .clk(clk), .en(w_en), .we(!eng_own && xb_we), .addr(w_a), .wdata(xb_wdata[8*LANES-1:0]),
    .rdata(w_rdata),
    .retn(keep_retn), .pgen(1'b0));

  wire        p_en   = eng_own ? e_p_en : (xb_en && xb_sel == 3'd1);
  wire [PAW-1:0] p_a = eng_own ? e_p_addr[PAW-1:0] : xb_addr[PAW-1:0];
  acc_mem #(.WIDTH(64), .NB(ACC_P_NB), .BD(ACC_P_BD), .AW(PAW)) u_pmem (
    .clk(clk), .en(p_en), .we(!eng_own && xb_we), .addr(p_a), .wdata(xb_wdata), .rdata(p_rdata),
    .retn(keep_retn), .pgen(1'b0));

  wire        l_en   = eng_own ? e_lut_en : (xb_en && xb_sel == 3'd2);
  wire [LAW-1:0] l_a = eng_own ? e_lut_addr[LAW-1:0] : xb_addr[LAW-1:0];
  acc_mem #(.WIDTH(8), .NB(ACC_LUT_NB), .BD(ACC_LUT_BD), .AW(LAW)) u_lutmem (
    .clk(clk), .en(l_en), .we(!eng_own && xb_we), .addr(l_a), .wdata(xb_wdata[7:0]),
    .rdata(lut_rdata),
    .retn(keep_retn), .pgen(1'b0));

  wire        q_en   = eng_own ? f_plut_en : (xb_en && xb_sel == 3'd3);
  wire [7:0]  q_a    = eng_own ? f_plut_addr : xb_addr[7:0];
  acc_mem #(.WIDTH(16), .NB(ACC_PLUT_NB), .BD(ACC_PLUT_BD), .AW(8)) u_plutmem (
    .clk(clk), .en(q_en), .we(!eng_own && xb_we), .addr(q_a), .wdata(xb_wdata[15:0]),
    .rdata(plut_rdata),
    .retn(keep_retn), .pgen(1'b0));

  wire        i_en   = eng_own ? (e_src_en && d_src == 2'd0) : (xb_en && xb_sel == 3'd4);
  wire [IAW-1:0] i_a = eng_own ? e_src_addr[IAW-1:0] : xb_addr[IAW-1:0];
  acc_mem #(.WIDTH(8), .NB(ACC_IN_NB), .BD(ACC_IN_BD), .AW(IAW)) u_inmem (
    .clk(clk), .en(i_en), .we(!eng_own && xb_we), .addr(i_a), .wdata(xb_wdata[7:0]),
    .rdata(in_rdata),
    .retn(keep_retn), .pgen(1'b0));

  wire a_rd = eng_own && e_src_en && d_src == 2'd1;
  wire a_wr = eng_own && e_dst_we && d_dst == 2'd1;
  wire        a_en   = eng_own ? (a_rd || a_wr) : (xb_en && xb_sel == 3'd5);
  wire        a_we   = eng_own ? a_wr : xb_we;
  wire [AAW-1:0] a_a = eng_own ? (a_wr ? e_dst_addr[AAW-1:0] : e_src_addr[AAW-1:0]) : xb_addr[AAW-1:0];
  wire [7:0]  a_d    = eng_own ? e_dst_wdata : xb_wdata[7:0];
  acc_mem #(.WIDTH(8), .NB(ACC_A_NB), .BD(ACC_A_BD), .AW(AAW)) u_amem (
    .clk(clk), .en(a_en), .we(a_we), .addr(a_a), .wdata(a_d), .rdata(a_rdata),
    .retn(1'b1), .pgen(scr_pgen));

  wire b_rd = eng_own && e_src_en && d_src == 2'd2;
  wire b_wr = eng_own && ((e_dst_we && d_dst == 2'd2) || f_b_we);
  wire        b_en   = eng_own ? (b_rd || b_wr) : (xb_en && xb_sel == 3'd6);
  wire        b_we   = eng_own ? b_wr : xb_we;
  wire [BAW-1:0] b_a = eng_own ? (f_b_we ? f_b_addr[BAW-1:0] : b_wr ? e_dst_addr[BAW-1:0] :
                                e_src_addr[BAW-1:0]) : xb_addr[BAW-1:0];
  wire [7:0]  b_d    = eng_own ? (f_b_we ? f_b_wdata : e_dst_wdata) : xb_wdata[7:0];
  acc_mem #(.WIDTH(8), .NB(ACC_B_NB), .BD(ACC_B_BD), .AW(BAW)) u_bmem (
    .clk(clk), .en(b_en), .we(b_we), .addr(b_a), .wdata(b_d), .rdata(b_rdata),
    .retn(1'b1), .pgen(scr_pgen));

  // bus read data of the selected memory (valid in the access phase)
  reg [63:0] bus_rdata;
  always @(*)
    case (xb_sel)
      3'd0: bus_rdata = {{(64-8*LANES){1'b0}}, w_rdata};
      3'd1: bus_rdata = p_rdata;
      3'd2: bus_rdata = {56'd0, lut_rdata};
      3'd3: bus_rdata = {48'd0, plut_rdata};
      3'd4: bus_rdata = {56'd0, in_rdata};
      3'd5: bus_rdata = {56'd0, a_rdata};
      default: bus_rdata = {56'd0, b_rdata};
    endcase

  // ------------------------------------------------------------------ DMA / AHB master
  wire [511:0] record;
  assign record[32*0  +: 32] = {28'd0, cls};
  assign record[32*1  +: 32] = {5'd0, bypass_q, q_used};
  assign record[32*2  +: 32] = {15'd0, fw0};
  assign record[32*3  +: 32] = {15'd0, fw1};
  assign record[32*4  +: 32] = {15'd0, fw2};
  assign record[32*5  +: 32] = cycles;
  assign record[32*6  +: 32] = macs;
  assign record[32*7  +: 32] = seq;
  genvar gi;
  generate for (gi = 0; gi < 8; gi = gi + 1) begin : g_rec
    assign record[32*(8+gi) +: 32] = logit[gi];
  end endgenerate

  acc_dma #(.HDW(HDW), .HAW(HAW)) u_dma (
    .clk(gclk_dma), .rst_n(rst_n),
    .go_load((dma_ctl_wr && pwdata[0]) || dma_go_in), .go_store(dma_ctl_wr && pwdata[1] && !pwdata[0]),
    .go_result(dma_go_res),
    .sys_addr(dma_go_in ? in_addr[HAW-1:0] : dma_go_res ? res_addr[HAW-1:0] : dma_sys[HAW-1:0]),
    .sel(dma_go_in ? 3'd4 : mem_sel), .mem_start(dma_go_in ? 16'd0 : mem_addr),
    .len(dma_go_in ? IN_WORDS : dma_len), .record(record),
    .busy(dma_busy), .done(dma_done), .err(dma_err),
    .m_en(dm_en), .m_we(dm_we), .m_sel(dm_sel), .m_addr(dm_addr), .m_wdata(dm_wdata),
    .m_rdata(bus_rdata),
    .HADDR(m_haddr), .HTRANS(m_htrans), .HWRITE(m_hwrite), .HSIZE(m_hsize), .HBURST(m_hburst),
    .HPROT(m_hprot), .HMASTLOCK(m_hmastlock), .HWDATA(m_hwdata), .HWSTRB(m_hwstrb),
    .HRDATA(m_hrdata), .HREADY(m_hready), .HRESP(m_hresp));

  // ------------------------------------------------------------------ controller FSM
  wire run_m = ACC_MOD_PRESENT[mi] && !bypass[mi];
  wire [5:0] op_start = (mi == 2'd0) ? ACC_OPS_EEG : (mi == 2'd1) ? ACC_OPS_ECG : ACC_OPS_PPG;
  integer j;

  always @(posedge clk or negedge rst_n) begin
    if (!rst_n) begin
      cst <= C_IDLE; mi <= 0; op <= 0; opcnt <= 0;
      eng_start <= 1'b0; fus_start_w <= 1'b0; fus_start_z <= 1'b0;
      dma_go_in <= 1'b0; dma_go_res <= 1'b0; seq <= 0;
      cycles <= 0; macs <= 0; cls <= 0; am_i <= 0; am_v <= 0; bypass_q <= 0;
      for (j = 0; j < 8; j = j + 1) logit[j] <= 0;
    end else begin
      eng_start <= 1'b0; fus_start_w <= 1'b0; fus_start_z <= 1'b0;
      dma_go_in <= 1'b0; dma_go_res <= 1'b0;
      if (busy) cycles <= cycles + 1'b1;
      if (busy && e_mac) macs <= macs + 1'b1;
      if (e_lg_we) logit[e_lg_idx[2:0]] <= e_lg_val;
      case (cst)
        C_IDLE: if (start_req) begin
          cycles <= 0; macs <= 0;
          if (pwdata[4]) begin dma_go_in <= 1'b1; cst <= C_DMAINW; end   // AUTO_IN of this write
          else cst <= C_FW;
        end
        C_DMAINW: if (dma_done) cst <= dma_err ? C_IDLE : C_FW;
        C_FW:  begin fus_start_w <= 1'b1; cst <= C_FWW; end
        C_FWW: if (fus_done) begin mi <= 0; bypass_q <= bypass; cst <= C_MOD; end
        C_MOD: begin
          if (mi == 2'd3) cst <= C_FZ;
          else if (run_m) begin op <= op_start; opcnt <= 0; cst <= C_OP; end
          else mi <= mi + 1'b1;
        end
        C_OP:  begin eng_start <= 1'b1; cst <= C_OPW; end
        C_OPW: if (eng_done) begin
          if (opcnt == 3'd5) begin mi <= mi + 1'b1; cst <= C_MOD; end
          else begin op <= op + 1'b1; opcnt <= opcnt + 1'b1; cst <= C_OP; end
        end
        C_FZ:  begin fus_start_z <= 1'b1; cst <= C_FZW; end
        C_FZW: if (fus_done) begin op <= ACC_HEAD_OP; cst <= C_HEAD; end
        C_HEAD:  begin eng_start <= 1'b1; cst <= C_HEADW; end
        C_HEADW: if (eng_done) begin am_i <= 1; am_v <= logit[0]; cls <= 0; cst <= C_ARG; end
        // argmax, first maximum wins (as numpy / torch)
        C_ARG: begin
          if (am_i == ACC_NCLS) begin
            seq <= seq + 1'b1;
            if (res_wb) begin dma_go_res <= 1'b1; cst <= C_RESW; end
            else cst <= C_IDLE;
          end
          else begin
            if (logit[am_i[2:0]] > am_v) begin am_v <= logit[am_i[2:0]]; cls <= am_i; end
            am_i <= am_i + 1'b1;
          end
        end
        C_RESW: if (dma_done) cst <= C_IDLE;
        default: cst <= C_IDLE;
      endcase
    end
  end

  // ------------------------------------------------------------------ APB registers
  always @(posedge clk or negedge rst_n) begin
    if (!rst_n) begin
      irq_en <= 1'b0; q_src <= 1'b0; done_flag <= 1'b0; q_sw <= 24'hffffff; q_used <= 0;
      q_thresh <= 0; zM <= 16'd32768; zsh <= 6'd8; mem_sel <= 0; mem_addr <= 0;
      lo_latch <= 0; hi_latch <= 0; eeg_mask <= 7'h7f;
      res_wb <= 1'b0; auto_in <= 1'b0; dma_done_flag <= 1'b0; ret_en <= 1'b1; pd_en <= 1'b1;
      dma_sys <= 0; res_addr <= 0; in_addr <= 0; dma_len <= 0;
    end else begin
      if ((cst == C_ARG && am_i == ACC_NCLS && !res_wb) || (cst == C_RESW && dma_done) ||
          (cst == C_DMAINW && dma_done && dma_err)) done_flag <= 1'b1;
      if (dma_done && !busy) dma_done_flag <= 1'b1;
      if (start_req) begin
        q_used <= pwdata[2] ? sqi_q8 : q_sw;   // Q_SRC of this same write
        done_flag <= 1'b0;
      end
      if (apb_fin && pwrite) begin
        case (ra)
          10'h00: begin irq_en <= pwdata[1]; q_src <= pwdata[2]; res_wb <= pwdata[3]; auto_in <= pwdata[4]; end
          10'h01: begin if (pwdata[1]) done_flag <= 1'b0; if (pwdata[15]) dma_done_flag <= 1'b0; end
          10'h20: dma_sys <= pwdata;
          10'h21: dma_len <= pwdata[16:0];
          10'h23: res_addr <= pwdata;
          10'h24: in_addr <= pwdata;
          10'h26: begin ret_en <= pwdata[0]; pd_en <= pwdata[1]; end
          10'h02: q_sw <= pwdata[23:0];
          10'h03: q_thresh <= pwdata[7:0];
          10'h05: begin zM <= pwdata[15:0]; zsh <= pwdata[21:16]; end
          10'h0C: mem_sel <= pwdata[2:0];
          10'h0D: mem_addr <= pwdata[15:0];
          10'h0E: if (!mem_lock) begin
                    lo_latch <= pwdata;
                    if (!mem_wide) mem_addr <= mem_addr + 1'b1;
                  end
          10'h0F: if (!mem_lock && mem_wide) mem_addr <= mem_addr + 1'b1;
          10'h10: if (!sqi_busy) eeg_mask <= pwdata[14:8];
          default: ;
        endcase
      end
      if (apb_fin && !pwrite && !mem_lock) begin
        if (mem_lo) begin
          hi_latch <= bus_rdata[63:32];
          if (!mem_wide) mem_addr <= mem_addr + 1'b1;
        end
        if (mem_hi && mem_wide) mem_addr <= mem_addr + 1'b1;
      end
    end
  end

  always @(*) begin
    prdata = 32'd0;
    case (ra)
      10'h00: prdata = {27'd0, auto_in, res_wb, q_src, irq_en, 1'b0};
      10'h01: prdata = {16'd0, dma_done_flag, dma_err, dma_busy, sqi_busy, cls, ACC_MOD_PRESENT, bypass_q, done_flag, busy};
      10'h02: prdata = {8'd0, q_sw};
      10'h03: prdata = {24'd0, q_thresh};
      10'h04: prdata = {8'd0, q_used};
      10'h05: prdata = {10'd0, zsh, zM};
      10'h06: prdata = cycles;
      10'h07: prdata = macs;
      10'h08: prdata = {15'd0, fw0};
      10'h09: prdata = {15'd0, fw1};
      10'h0A: prdata = {15'd0, fw2};
      10'h0B: prdata = {28'd0, cls};
      10'h0C: prdata = {29'd0, mem_sel};
      10'h0D: prdata = {16'd0, mem_addr};
      10'h0E: prdata = mem_lock ? 32'd0 : bus_rdata[31:0];
      10'h0F: prdata = hi_latch;
      10'h10: prdata = {17'd0, eeg_mask, 8'd0};
      10'h12: prdata = {8'd0, sqi_q8};
      10'h13: prdata = {11'd0, ACC_MOD_PRESENT, ACC_LANES[5:2], ACC_EMB[9:0], ACC_NCLS[3:0]};
      10'h14: prdata = logit[0];
      10'h15: prdata = logit[1];
      10'h16: prdata = logit[2];
      10'h17: prdata = logit[3];
      10'h18: prdata = logit[4];
      10'h19: prdata = logit[5];
      10'h1A: prdata = logit[6];
      10'h1B: prdata = logit[7];
      10'h20: prdata = dma_sys;
      10'h21: prdata = {15'd0, dma_len};
      10'h22: prdata = {22'd0, dma_err, dma_busy, 8'd0};
      10'h23: prdata = res_addr;
      10'h24: prdata = in_addr;
      10'h25: prdata = seq;
      10'h26: prdata = {21'd0, mem_ready, scr_pgen, !keep_retn, 6'd0, pd_en, ret_en};
      default: prdata = 32'd0;
    endcase
  end
endmodule
