// ---------------------------------------------------------------------------------------------
// acc_sqi - hardware signal-quality estimators (EEG 7 channels, ECG, PPG).
//
// The training script's SQI is a band-power ratio (Welch PSD): EEG 1-40 / 0.5-60 Hz,
// ECG 5-25 / 0.5-60 Hz, PPG 0.5-4 / 0.3-15 Hz, clipped to [0, 1], mean over EEG channels, and 0
// for a flat / missing sensor. In hardware the same ratio is measured in the time domain: every
// raw sample goes through two 4th-order Butterworth band-pass filters (2 biquads each, DF-I,
// Q2.29 coefficients, signals int16 << 8), and the output energies are accumulated:
//      q = E_band / E_all  (clip 1, 0 if E_all = 0)   -> q8 = round(q * 255)
// Coefficients come from acc_cfg.vh (generated from the sample rates in config.json).
// One shared 32x32 multiplier; 26 cycles per sample. The firmware can also compute the exact
// Welch SQI itself and select it with CTRL.Q_SRC = 0.
//
// Commands: clr_state (filters + energies), clr_energy (energies only: stream a pre-roll first
// to settle the filters, then clear the energies and stream the window), compute (ratios -> q8).
// ---------------------------------------------------------------------------------------------
module acc_sqi (
  input  wire        clk,
  input  wire        rst_n,
  input  wire        in_valid,
  input  wire [1:0]  in_mod,      // 0 EEG, 1 ECG, 2 PPG
  input  wire [2:0]  in_ch,       // EEG channel slot 0..6
  input  wire signed [15:0] in_sample,
  input  wire        clr_state,
  input  wire        clr_energy,
  input  wire        compute,
  input  wire [6:0]  eeg_mask,
  output wire        busy,
  output reg  [23:0] q8           // {ppg, ecg, eeg}
);
`include "acc_cfg.vh"
  localparam integer NCH = 9;     // 7 EEG + ECG + PPG
  localparam integer CF  = 29;

  // state per channel and filter: x1 x2 s1y1 s1y2 s2y1 s2y2
  reg signed [31:0] sx1 [0:2*NCH-1];
  reg signed [31:0] sx2 [0:2*NCH-1];
  reg signed [31:0] a1  [0:2*NCH-1];
  reg signed [31:0] a2  [0:2*NCH-1];
  reg signed [31:0] b1  [0:2*NCH-1];
  reg signed [31:0] b2  [0:2*NCH-1];
  reg        [63:0] en  [0:2*NCH-1];
  reg        [15:0] r16 [0:NCH-1];

  localparam S_IDLE = 3'd0, S_MAC = 3'd1, S_FIN = 3'd2, S_EN = 3'd3,
             S_DIV = 3'd4, S_MEAN = 3'd5, S_Q = 3'd6;
  reg [2:0]  st;
  reg [1:0]  mod;
  reg [3:0]  chi;            // channel index 0..8
  reg        f, sec;
  reg [2:0]  i;
  reg signed [31:0] x0, y1;
  reg signed [67:0] acc;
  // division
  reg [64:0] rem;
  reg [15:0] quo;
  reg [4:0]  nb;
  reg [1:0]  qsel;
  reg [20:0] qsum;

  assign busy = (st != S_IDLE);

  wire [4:0] fi = {chi, 1'b0} + f;   // chi*2 + f
  wire signed [31:0] coef = acc_sqi_coef(mod, f, sec, i);
  reg  signed [31:0] opnd;
  always @(*) begin
    case ({sec, i})
      {1'b0, 3'd0}: opnd = x0;
      {1'b0, 3'd1}: opnd = sx1[fi];
      {1'b0, 3'd2}: opnd = sx2[fi];
      {1'b0, 3'd3}: opnd = a1[fi];
      {1'b0, 3'd4}: opnd = a2[fi];
      {1'b1, 3'd0}: opnd = y1;
      {1'b1, 3'd1}: opnd = a1[fi];
      {1'b1, 3'd2}: opnd = a2[fi];
      {1'b1, 3'd3}: opnd = b1[fi];
      default:      opnd = b2[fi];
    endcase
  end
  // shared multiplier: MAC operands, or energy square, or ratio mean
  wire signed [63:0] prod = coef * opnd;
  wire signed [67:0] accn = (i >= 3) ? acc - prod : acc + prod;
  wire signed [67:0] yr   = (acc + (68'sd1 <<< (CF - 1))) >>> CF;
  wire signed [31:0] ysat = (yr > 68'sh7fffffff) ? 32'sh7fffffff :
                            (yr < -68'sh80000000) ? -32'sh80000000 : yr[31:0];
  wire signed [23:0] e    = b1[fi] >>> 8;          // energy uses the section-2 output
  wire        [47:0] esq  = e * e;
  wire        [64:0] esum = {1'b0, en[fi]} + {17'd0, esq};

  // ratio for channel chi: en[2chi] (band) / en[2chi+1] (all)
  wire [63:0] eb = en[{chi, 1'b0}];
  wire [63:0] ea = en[{chi, 1'b1}];
  wire [64:0] rem_sh = {rem[63:0], 1'b0};

  // mean of the EEG channel ratios
  wire [2:0]  ncnt = eeg_mask[0] + eeg_mask[1] + eeg_mask[2] + eeg_mask[3] + eeg_mask[4] +
                     eeg_mask[5] + eeg_mask[6];
  reg  [16:0] recip;
  always @(*) case (qsel == 2'd0 ? ncnt : 3'd1)
    3'd1: recip = 17'd65536; 3'd2: recip = 17'd32768; 3'd3: recip = 17'd21845;
    3'd4: recip = 17'd16384; 3'd5: recip = 17'd13107; 3'd6: recip = 17'd10923;
    3'd7: recip = 17'd9362;  default: recip = 17'd0;
  endcase
  wire [37:0] qm   = qsum * recip + 38'd32768;
  wire [21:0] q16w = qm[37:16];
  wire [15:0] q16  = (q16w > 22'd65535) ? 16'd65535 : q16w[15:0];
  wire [23:0] q8w  = q16 * 8'd255 + 24'd32768;

  integer k;
  always @(posedge clk or negedge rst_n) begin
    if (!rst_n) begin
      st <= S_IDLE; mod <= 0; chi <= 0; f <= 0; sec <= 0; i <= 0; x0 <= 0; y1 <= 0; acc <= 0;
      rem <= 0; quo <= 0; nb <= 0; qsel <= 0; qsum <= 0; q8 <= 0;
      for (k = 0; k < 2*NCH; k = k + 1) begin
        sx1[k] <= 0; sx2[k] <= 0; a1[k] <= 0; a2[k] <= 0; b1[k] <= 0; b2[k] <= 0; en[k] <= 0;
      end
      for (k = 0; k < NCH; k = k + 1) r16[k] <= 0;
    end else begin
      case (st)
        S_IDLE: begin
          if (clr_state)
            for (k = 0; k < 2*NCH; k = k + 1) begin
              sx1[k] <= 0; sx2[k] <= 0; a1[k] <= 0; a2[k] <= 0; b1[k] <= 0; b2[k] <= 0; en[k] <= 0;
            end
          else if (clr_energy)
            for (k = 0; k < 2*NCH; k = k + 1) en[k] <= 0;
          else if (compute) begin
            chi <= 0; st <= S_DIV; nb <= 5'd17;
          end else if (in_valid) begin
            mod <= in_mod;
            chi <= (in_mod == 2'd0) ? {1'b0, in_ch} : (in_mod == 2'd1) ? 4'd7 : 4'd8;
            x0  <= {{8{in_sample[15]}}, in_sample, 8'd0};
            f <= 0; sec <= 0; i <= 0; acc <= 0;
            st <= S_MAC;
          end
        end
        // five products of one biquad section
        S_MAC: begin
          acc <= accn;
          if (i == 3'd4) st <= S_FIN;
          else i <= i + 1'b1;
        end
        S_FIN: begin
          i <= 0; acc <= 0;
          if (!sec) begin
            y1 <= ysat; sec <= 1'b1; st <= S_MAC;
          end else begin
            // shift the histories (section 2 output now in b1)
            sx2[fi] <= sx1[fi]; sx1[fi] <= x0;
            a2[fi]  <= a1[fi];  a1[fi]  <= y1;
            b2[fi]  <= b1[fi];  b1[fi]  <= ysat;
            sec <= 1'b0;
            st <= S_EN;
          end
        end
        S_EN: begin
          en[fi] <= esum[64] ? 64'hffff_ffff_ffff_ffff : esum[63:0];
          if (!f) begin f <= 1'b1; st <= S_MAC; end
          else st <= S_IDLE;
        end
        // q16 = Eb >= Ea ? 65535 : floor(Eb * 2^16 / Ea); 0 if Ea == 0
        S_DIV: begin
          if (nb == 5'd17) begin
            rem <= {1'b0, eb}; quo <= 0; nb <= 5'd16;
          end else if (nb != 0) begin
            if (rem_sh >= {1'b0, ea}) begin rem <= rem_sh - {1'b0, ea}; quo <= {quo[14:0], 1'b1}; end
            else begin rem <= rem_sh; quo <= {quo[14:0], 1'b0}; end
            nb <= nb - 1'b1;
          end else begin
            r16[chi] <= (ea == 0) ? 16'd0 : (eb >= ea) ? 16'd65535 : quo;
            if (chi == NCH - 1) begin qsel <= 0; st <= S_MEAN; end
            else begin chi <= chi + 1'b1; nb <= 5'd17; end
          end
        end
        S_MEAN: begin
          qsum <= (qsel == 2'd0) ?
                  ((eeg_mask[0] ? r16[0] : 0) + (eeg_mask[1] ? r16[1] : 0) + (eeg_mask[2] ? r16[2] : 0) +
                   (eeg_mask[3] ? r16[3] : 0) + (eeg_mask[4] ? r16[4] : 0) + (eeg_mask[5] ? r16[5] : 0) +
                   (eeg_mask[6] ? r16[6] : 0)) :
                  (qsel == 2'd1) ? r16[7] : r16[8];
          st <= S_Q;
        end
        S_Q: begin
          case (qsel)
            2'd0: q8[7:0]   <= (ncnt == 0) ? 8'd0 : q8w[23:16];
            2'd1: q8[15:8]  <= q8w[23:16];
            default: q8[23:16] <= q8w[23:16];
          endcase
          if (qsel == 2'd2) st <= S_IDLE;
          else begin qsel <= qsel + 1'b1; st <= S_MEAN; end
        end
        default: st <= S_IDLE;
      endcase
    end
  end
endmodule
