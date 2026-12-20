// ---------------------------------------------------------------------------------------------
// acc_fusion - adaptive fusion weight unit and fusion datapath.
//
// Phase W (start_w): p_m = PLUT[q_m] (= 65535 * (q_m/255)^gamma, gamma learned in training),
//   w_m = floor(p_m * 2^16 / sum(p)), sum = 0 -> all weights 0. A modality with p_m = 0 is
//   BYPASSED: its encoder is not run at all (selective computation).
// Phase Z (start_z): z_c = (sum_m w_m * emb_m[c] + 2^15) >>> 16           (int16 embedding scale)
//                    z8  = clamp8((z_c * zM + 2^(zsh-1)) >>> zsh)          -> B[c] (head input)
// One shared multiplier and a serial divider: fusion costs ~350 cycles, nothing next to the CNN.
// ---------------------------------------------------------------------------------------------
module acc_fusion #(
  parameter integer EMB = 64
) (
  input  wire               clk,
  input  wire               rst_n,
  input  wire               start_w,
  input  wire               start_z,
  output reg                done,
  input  wire [23:0]        q8,          // {ppg, ecg, eeg}
  input  wire [2:0]         present,
  input  wire [7:0]         thresh,
  input  wire [15:0]        zM,
  input  wire [5:0]         zsh,
  // fusion power table
  output reg                plut_en,
  output reg  [7:0]         plut_addr,
  input  wire [15:0]        plut_rdata,
  // embedding registers (written by the engine)
  input  wire               emb_we,
  input  wire [1:0]         emb_slot,
  input  wire [9:0]         emb_idx,
  input  wire signed [15:0] emb_val,
  // head-input writes into activation memory B
  output reg                b_we,
  output reg  [15:0]        b_addr,
  output reg  [7:0]         b_wdata,
  // results
  output reg  [16:0]        w0, w1, w2,
  output wire [2:0]         bypass
);
  reg signed [15:0] emb [0:3*EMB-1];
  always @(posedge clk)
    if (emb_we) emb[emb_slot * EMB + emb_idx] <= emb_val;

  localparam S_IDLE = 4'd0, S_PRD = 4'd1, S_PWAIT = 4'd2, S_DIV = 4'd3, S_DNEXT = 4'd4,
             S_ZMUL = 4'd5, S_ZOUT = 4'd6, S_DONE = 4'd7;
  reg [3:0]  st;
  reg [1:0]  m;
  reg [15:0] p [0:2];
  reg [17:0] psum;
  reg [31:0] dividend;
  reg [18:0] rem;
  reg [16:0] quo;
  reg [5:0]  bit_i;
  reg [9:0]  c;
  reg signed [39:0] zacc;

  assign bypass = {p[2] == 16'd0, p[1] == 16'd0, p[0] == 16'd0};

  // effective quality: not present or below threshold -> 0
  wire [7:0] qm = (m == 2'd0) ? q8[7:0] : (m == 2'd1) ? q8[15:8] : q8[23:16];
  wire       qok = present[m] && (qm != 8'd0) && (qm >= thresh);

  wire [16:0] wm = (m == 2'd0) ? w0 : (m == 2'd1) ? w1 : w2;
  wire signed [15:0] em = emb[m * EMB + c];
  wire signed [35:0] prod = $signed({1'b0, wm}) * em;
  wire signed [39:0] zacc_n = zacc + (bypass[m] ? 36'sd0 : prod);
  wire signed [39:0] z16 = (zacc + 40'sd32768) >>> 16;
  wire signed [57:0] zp = z16 * $signed({1'b0, zM});
  wire signed [57:0] zrnd = (zsh == 6'd0) ? 58'sd0 : ($signed(58'sd1) <<< (zsh - 1'b1));
  wire signed [57:0] zr = (zp + zrnd) >>> zsh;
  wire signed [7:0]  z8 = (zr > 127) ? 8'sd127 : (zr < -128) ? -8'sd128 : zr[7:0];

  wire [18:0] rem_sh = {rem[17:0], dividend[31]};

  always @(*) begin
    plut_en   = (st == S_PRD) && qok;
    plut_addr = qm;
    b_we      = (st == S_ZOUT);
    b_addr    = {6'd0, c};
    b_wdata   = z8;
  end

  always @(posedge clk or negedge rst_n) begin
    if (!rst_n) begin
      st <= S_IDLE; done <= 1'b0; m <= 0; psum <= 0; dividend <= 0; rem <= 0; quo <= 0;
      bit_i <= 0; c <= 0; zacc <= 0; w0 <= 0; w1 <= 0; w2 <= 0;
      p[0] <= 0; p[1] <= 0; p[2] <= 0;
    end else begin
      done <= 1'b0;
      case (st)
        S_IDLE: begin
          if (start_w) begin m <= 0; psum <= 0; st <= S_PRD; end
          else if (start_z) begin m <= 0; c <= 0; zacc <= 0; st <= S_ZMUL; end
        end
        // read PLUT[q_m] (or 0), one modality per two cycles
        S_PRD: st <= S_PWAIT;
        S_PWAIT: begin
          p[m] <= qok ? plut_rdata : 16'd0;
          psum <= psum + (qok ? plut_rdata : 16'd0);
          if (m == 2'd2) begin
            m <= 0; st <= S_DNEXT;
          end else begin
            m <= m + 1'b1; st <= S_PRD;
          end
        end
        // restoring division (p_m << 16) / psum, 32 steps per modality
        S_DNEXT: begin
          dividend <= {p[m], 16'd0};
          rem <= 0; quo <= 0; bit_i <= 6'd32;
          st <= S_DIV;
        end
        S_DIV: begin
          if (bit_i != 0) begin
            dividend <= dividend << 1;
            if (psum != 0 && rem_sh >= {1'b0, psum}) begin
              rem <= rem_sh - {1'b0, psum}; quo <= {quo[15:0], 1'b1};
            end else begin
              rem <= rem_sh; quo <= {quo[15:0], 1'b0};
            end
            bit_i <= bit_i - 1'b1;
          end else begin
            case (m)
              2'd0: w0 <= (psum == 0) ? 17'd0 : quo;
              2'd1: w1 <= (psum == 0) ? 17'd0 : quo;
              default: w2 <= (psum == 0) ? 17'd0 : quo;
            endcase
            if (m == 2'd2) st <= S_DONE;
            else begin m <= m + 1'b1; st <= S_DNEXT; end
          end
        end
        // fused embedding, one modality per cycle, then write the int8 head input
        S_ZMUL: begin
          zacc <= zacc_n;
          if (m == 2'd2) st <= S_ZOUT;
          else m <= m + 1'b1;
        end
        S_ZOUT: begin
          m <= 0; zacc <= 0;
          if (c == EMB - 1) st <= S_DONE;
          else begin c <= c + 1'b1; st <= S_ZMUL; end
        end
        S_DONE: begin done <= 1'b1; st <= S_IDLE; end
        default: st <= S_IDLE;
      endcase
    end
  end
endmodule
