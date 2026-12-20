// ---------------------------------------------------------------------------------------------
// acc_engine - fixed-point layer engine. Runs one descriptor from acc_desc_rom:
//
//   CONV  out[co][t] = requant( bias[co] + sum_ci sum_k w[co][ci][k] * x[ci][t*stride+k-pad] )
//         LANES output channels in parallel (one int8 weight word = LANES weights per cycle,
//         one int8 activation per cycle). Zero padding skips the memory reads.
//         mode ACT   : int8 = clamp8(requant), then GELU LUT -> int8 activation in dst memory
//         mode EMB   : int16 = clamp16(requant) -> embedding register (fusion unit)
//         mode LOGIT : int32 requant -> logit register
//   POOL  dst[c] = mean_t x[c][t], dst[C+c] = max_t x[c][t]  (int8, mean by reciprocal multiply)
//
// Pipeline: issue (addresses) -> MAC (LANES multipliers) -> shadow registers -> drain
// (one lane per cycle: param read, bias + multiply, round/shift/clamp, LUT, write). The drain of
// position t overlaps the MAC of position t+1.
// requant(v) = (v * M + 2^(sh-1)) >>> sh, with {sh, M, bias} per output channel from param mem.
// ---------------------------------------------------------------------------------------------
module acc_engine #(
  parameter integer LANES = 8
) (
  input  wire                 clk,
  input  wire                 rst_n,
  input  wire                 start,
  output reg                  done,
  // descriptor (held stable by the controller during the op)
  input  wire                 d_type,
  input  wire [1:0]           d_mode,
  input  wire [15:0]          d_src_base,
  input  wire [15:0]          d_dst_base,
  input  wire [9:0]           d_cin,
  input  wire [9:0]           d_cout,
  input  wire [3:0]           d_k,
  input  wire [1:0]           d_stride,
  input  wire [3:0]           d_pad,
  input  wire [15:0]          d_lin,
  input  wire [15:0]          d_lout,
  input  wire [17:0]          d_wbase,
  input  wire [13:0]          d_pbase,
  input  wire [13:0]          d_lutbase,
  input  wire [23:0]          d_pool_r,
  // source activations (IN / A / B, muxed outside)
  output reg                  src_en,
  output reg  [15:0]          src_addr,
  input  wire [7:0]           src_rdata,
  // destination activations
  output reg                  dst_we,
  output reg  [15:0]          dst_addr,
  output reg  [7:0]           dst_wdata,
  // weights
  output reg                  w_en,
  output reg  [17:0]          w_addr,
  input  wire [8*LANES-1:0]   w_rdata,
  // requant params {sh[53:48], M[47:32], bias[31:0]}
  output reg                  p_en,
  output reg  [13:0]          p_addr,
  input  wire [63:0]          p_rdata,
  // GELU LUT
  output reg                  lut_en,
  output reg  [13:0]          lut_addr,
  input  wire [7:0]           lut_rdata,
  // embedding / logit results
  output reg                  emb_we,
  output reg  [9:0]           emb_idx,
  output reg  signed [15:0]   emb_val,
  output reg                  lg_we,
  output reg  [3:0]           lg_idx,
  output reg  signed [31:0]   lg_val,
  // activity counter (cycles with a MAC issued)
  output reg                  mac_cycle
);
  localparam CONV = 1'b0, POOL = 1'b1;
  localparam M_ACT = 2'd0, M_EMB = 2'd1, M_LOGIT = 2'd2;

  // ------------------------------------------------------------------ issue state
  reg               run;
  reg  [9:0]        g;          // output-channel group
  reg  [15:0]       t;          // output position (pool: position in channel)
  reg  [9:0]        ci;         // input channel (pool: channel)
  reg  [3:0]        kk;
  reg  [17:0]       waddr;
  reg  [17:0]       gbase;
  reg  [15:0]       xrow;       // src_base + ci*lin
  reg  signed [17:0] tpos0;     // t*stride - pad
  reg  signed [17:0] pos;       // tpos0 + kk

  wire [9:0]  ngroups   = (d_cout + LANES - 1) / LANES;
  wire        last_k    = (kk == d_k - 1);
  wire        last_ci   = (ci == d_cin - 1);
  wire        last_t    = (t == d_lout - 1);
  wire        last_g    = (g == ngroups - 1);
  wire        pos_last  = last_k && last_ci;                 // last MAC of an output position
  wire        xv        = (pos >= 0) && (pos < $signed({2'b0, d_lin}));

  // MAC stage (s1)
  reg               s1_v, s1_xv, s1_last, s1_first;
  reg  [9:0]        s1_g;
  reg  [15:0]       s1_t;
  reg  [9:0]        s1_c;

  // shadow + drain
  reg  signed [31:0] acc    [0:LANES-1];
  reg  signed [31:0] shadow [0:LANES-1];
  reg               dr_busy;
  reg  [3:0]        dr_lane;
  reg  [9:0]        dr_g;
  reg  [15:0]       dr_t;
  wire [9:0]        dr_co    = dr_g * LANES + dr_lane;
  wire              dr_lastl = (dr_lane == LANES - 1) || (dr_co == d_cout - 1);

  // conv issue stalls on the last MAC of a position while the shadow registers are still in use
  wire stall = (d_type == CONV) && pos_last && (dr_busy || (s1_v && s1_last));
  // pool: two result writes per channel, the channel is >= 3 samples long, never stalls
  wire issue = run && !stall;

  // drain pipeline
  reg               d1_v, d2_v, d3_v;
  reg  signed [31:0] d1_acc;
  reg  [9:0]        d1_co, d2_co, d3_co;
  reg  [15:0]       d1_t, d2_t, d3_t;
  reg  signed [53:0] d2_prod;
  reg  [5:0]        d2_sh;

  // pool result
  reg  signed [23:0] psum;
  reg  signed [7:0]  pmax;
  reg  signed [23:0] cap_sum;
  reg  signed [7:0]  cap_max;
  reg  [9:0]        cap_c;
  reg  [1:0]        pw;          // pending pool writes: 2 = mean next, 1 = max next

  integer l;

  // ------------------------------------------------------------------ issue
  always @(*) begin
    src_en   = 1'b0;
    src_addr = 16'd0;
    w_en     = 1'b0;
    w_addr   = waddr;
    mac_cycle = 1'b0;
    if (issue) begin
      if (d_type == CONV) begin
        src_en    = xv;
        src_addr  = xrow + pos[15:0];
        w_en      = xv;
        mac_cycle = xv;
      end else begin
        src_en   = 1'b1;
        src_addr = xrow + t;
      end
    end
  end

  always @(posedge clk or negedge rst_n) begin
    if (!rst_n) begin
      run <= 1'b0; g <= 0; t <= 0; ci <= 0; kk <= 0; waddr <= 0; gbase <= 0; xrow <= 0;
      tpos0 <= 0; pos <= 0;
      s1_v <= 1'b0; s1_xv <= 1'b0; s1_last <= 1'b0; s1_first <= 1'b0;
      s1_g <= 0; s1_t <= 0; s1_c <= 0;
    end else begin
      s1_v <= 1'b0;
      if (start) begin
        run   <= 1'b1;
        g     <= 0; t <= 0; ci <= 0; kk <= 0;
        waddr <= d_wbase; gbase <= d_wbase;
        xrow  <= d_src_base;
        tpos0 <= -$signed({14'd0, d_pad});
        pos   <= -$signed({14'd0, d_pad});
      end else if (issue) begin
        s1_v     <= 1'b1;
        s1_g     <= g;
        s1_t     <= t;
        s1_c     <= ci;
        if (d_type == CONV) begin
          s1_xv   <= xv;
          s1_last <= pos_last;
          if (!last_k) begin
            kk <= kk + 1'b1; pos <= pos + 1; waddr <= waddr + 1'b1;
          end else if (!last_ci) begin
            kk <= 0; ci <= ci + 1'b1; xrow <= xrow + d_lin; pos <= tpos0; waddr <= waddr + 1'b1;
          end else begin
            kk <= 0; ci <= 0; xrow <= d_src_base;
            if (!last_t) begin
              t     <= t + 1'b1;
              tpos0 <= tpos0 + d_stride;
              pos   <= tpos0 + d_stride;
              waddr <= gbase;
            end else begin
              t     <= 0;
              tpos0 <= -$signed({14'd0, d_pad});
              pos   <= -$signed({14'd0, d_pad});
              g     <= g + 1'b1;
              gbase <= waddr + 1'b1;
              waddr <= waddr + 1'b1;
              if (last_g) run <= 1'b0;
            end
          end
        end else begin
          // POOL: channel ci, sample t (lin samples per channel, stored contiguously)
          s1_xv    <= 1'b1;
          s1_first <= (t == 0);
          s1_last  <= (t == d_lin - 1);
          if (t != d_lin - 1) t <= t + 1'b1;
          else begin
            t    <= 0;
            xrow <= xrow + d_lin;
            ci   <= ci + 1'b1;
            if (ci == d_cin - 1) run <= 1'b0;
          end
        end
      end
    end
  end

  // ------------------------------------------------------------------ MAC + shadow capture
  wire signed [7:0] xin = s1_xv ? $signed(src_rdata) : 8'sd0;
  reg  signed [31:0] accn [0:LANES-1];
  always @(*)
    for (l = 0; l < LANES; l = l + 1)
      accn[l] = s1_xv ? acc[l] + $signed(w_rdata[8*l +: 8]) * xin : acc[l];

  always @(posedge clk or negedge rst_n) begin
    if (!rst_n) begin
      for (l = 0; l < LANES; l = l + 1) begin acc[l] <= 0; shadow[l] <= 0; end
      dr_busy <= 1'b0; dr_lane <= 0; dr_g <= 0; dr_t <= 0;
      d1_v <= 1'b0; d1_acc <= 0; d1_co <= 0; d1_t <= 0;
    end else begin
      d1_v <= 1'b0;
      if (start)
        for (l = 0; l < LANES; l = l + 1) acc[l] <= 0;
      if (s1_v && d_type == CONV) begin
        if (s1_last) begin
          for (l = 0; l < LANES; l = l + 1) begin shadow[l] <= accn[l]; acc[l] <= 0; end
          dr_busy <= 1'b1; dr_lane <= 0; dr_g <= s1_g; dr_t <= s1_t;
        end else if (s1_xv)
          for (l = 0; l < LANES; l = l + 1) acc[l] <= accn[l];
      end
      // drain stage 0: pick one lane, read its params
      if (dr_busy) begin
        d1_v    <= 1'b1;
        d1_acc  <= shadow[dr_lane];
        d1_co   <= dr_co;
        d1_t    <= dr_t;
        dr_lane <= dr_lane + 1'b1;
        if (dr_lastl) dr_busy <= 1'b0;
      end
    end
  end

  always @(*) begin
    p_en   = dr_busy;
    p_addr = d_pbase + dr_co;
  end

  // drain stage 1: bias add and multiply
  wire signed [35:0] d1_sum = $signed({{4{d1_acc[31]}}, d1_acc}) + $signed({{4{p_rdata[31]}}, p_rdata[31:0]});
  wire signed [17:0] d1_m   = $signed({2'b00, p_rdata[47:32]});
  // drain stage 2: round, shift, clamp
  wire signed [53:0] d2_rnd = (d2_sh == 6'd0) ? 54'sd0 : ($signed(54'sd1) <<< (d2_sh - 1'b1));
  wire signed [53:0] d2_r   = (d2_prod + d2_rnd) >>> d2_sh;
  wire signed [7:0]  d2_q8  = (d2_r > 127) ? 8'sd127 : (d2_r < -128) ? -8'sd128 : d2_r[7:0];
  wire signed [15:0] d2_q16 = (d2_r > 32767) ? 16'sh7fff : (d2_r < -32768) ? -16'sh8000 : d2_r[15:0];
  wire signed [31:0] d2_q32 = (d2_r > 54'sh7fffffff) ? 32'sh7fffffff :
                              (d2_r < -54'sh80000000) ? -32'sh80000000 : d2_r[31:0];

  always @(posedge clk or negedge rst_n) begin
    if (!rst_n) begin
      d2_v <= 1'b0; d2_prod <= 0; d2_sh <= 0; d2_co <= 0; d2_t <= 0;
      d3_v <= 1'b0; d3_co <= 0; d3_t <= 0;
    end else begin
      d2_v    <= d1_v;
      d3_v    <= d2_v && (d_mode == M_ACT);
      if (d1_v) begin
        d2_prod <= d1_sum * d1_m;
        d2_sh   <= p_rdata[53:48];
        d2_co   <= d1_co;
        d2_t    <= d1_t;
      end
      if (d2_v) begin
        d3_co <= d2_co;
        d3_t  <= d2_t;
      end
    end
  end

  always @(*) begin
    lut_en   = d2_v && (d_mode == M_ACT);
    lut_addr = d_lutbase + {6'd0, ~d2_q8[7], d2_q8[6:0]};
    emb_we   = d2_v && (d_mode == M_EMB);
    emb_idx  = d2_co;
    emb_val  = d2_q16;
    lg_we    = d2_v && (d_mode == M_LOGIT);
    lg_idx   = d2_co[3:0];
    lg_val   = d2_q32;
  end

  // ------------------------------------------------------------------ pooling
  wire signed [7:0]  px    = $signed(src_rdata);
  wire signed [23:0] psumn = (s1_first ? 24'sd0 : psum) + px;
  wire signed [7:0]  pmaxn = (s1_first || px > pmax) ? px : pmax;
  wire signed [48:0] pmul  = cap_sum * $signed({1'b0, d_pool_r}) + (49'sd1 <<< 23);
  wire signed [48:0] pmean = pmul >>> 24;
  wire signed [7:0]  pmean8 = (pmean > 127) ? 8'sd127 : (pmean < -128) ? -8'sd128 : pmean[7:0];

  always @(posedge clk or negedge rst_n) begin
    if (!rst_n) begin
      psum <= 0; pmax <= 0; cap_sum <= 0; cap_max <= 0; cap_c <= 0; pw <= 0;
    end else begin
      if (start) pw <= 0;
      if (s1_v && d_type == POOL) begin
        psum <= psumn;
        pmax <= pmaxn;
        if (s1_last) begin
          cap_sum <= psumn; cap_max <= pmaxn; cap_c <= s1_c; pw <= 2'd2;
        end
      end
      if (pw != 0 && !(s1_v && d_type == POOL && s1_last)) pw <= pw - 1'b1;
    end
  end

  // ------------------------------------------------------------------ destination writes
  always @(*) begin
    dst_we    = 1'b0;
    dst_addr  = 16'd0;
    dst_wdata = 8'd0;
    if (d_type == POOL) begin
      if (pw == 2'd2) begin
        dst_we = 1'b1; dst_addr = d_dst_base + cap_c;          dst_wdata = pmean8;
      end else if (pw == 2'd1) begin
        dst_we = 1'b1; dst_addr = d_dst_base + d_cin + cap_c;  dst_wdata = cap_max;
      end
    end else if (d3_v) begin
      dst_we    = 1'b1;
      dst_addr  = d_dst_base + d3_co * d_lout + d3_t;
      dst_wdata = lut_rdata;
    end
  end

  // ------------------------------------------------------------------ done
  wire idle = !run && !s1_v && !dr_busy && !d1_v && !d2_v && !d3_v && (pw == 0);
  reg  busy;
  always @(posedge clk or negedge rst_n) begin
    if (!rst_n) begin busy <= 1'b0; done <= 1'b0; end
    else begin
      done <= 1'b0;
      if (start) busy <= 1'b1;
      else if (busy && idle) begin busy <= 1'b0; done <= 1'b1; end
    end
  end
endmodule
