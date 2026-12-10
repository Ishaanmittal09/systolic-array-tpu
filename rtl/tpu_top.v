// =============================================================================
// Module: tpu_top
// Description: Mini-TPU Top-Level Controller wrapping an N x N INT8 Systolic
//              Array with automatic triangular input skewing, bias/ReLU/INT8
//              requantization post-processing, and performance counters.
//
// Interface:
//   - Load Matrix A (wr_sel=2'd0), Matrix B (wr_sel=2'd1), or per-column
//     INT32 Bias vector (wr_sel=2'd2) via wr_en/wr_idx/wr_data.
//   - Pulse `start` to execute C = A * B (and optional Bias + ReLU + Shift).
//   - When `done` asserts, read raw INT32 results (`rd_c_raw`) and quantized
//     INT8 results (`rd_c_quant`) via `rd_idx` (0..N*N-1, row-major).
// =============================================================================
`timescale 1ns/1ps

module tpu_top #(
    parameter N          = 4,
    parameter DATA_WIDTH = 8,
    parameter ACC_WIDTH  = 32
) (
    input  wire                         clk,
    input  wire                         rst_n,

    // Control & configuration
    input  wire                         start,
    input  wire                         relu_en,
    input  wire                         double_buf_en,
    input  wire [3:0]                   shift_amt,
    output wire                         busy,
    output reg                          done,
    output reg                          active_bank,
    output reg                          wr_bank,

    // Matrix & bias load interface
    input  wire                         wr_en,
    input  wire [1:0]                   wr_sel,   // 0: A, 1: B, 2: Bias[col]
    input  wire [3:0]                   wr_idx,   // 0..15 for A/B, 0..3 for Bias
    input  wire signed [ACC_WIDTH-1:0]  wr_data,

    // Result readback interface (combinational read)
    input  wire [3:0]                   rd_idx,   // 0..15 row-major
    output wire signed [ACC_WIDTH-1:0]  rd_c_raw,
    output wire signed [DATA_WIDTH-1:0] rd_c_quant,

    // Hardware performance counters
    output reg  [31:0]                  cycle_count,
    output reg  [31:0]                  mac_ops_count
);
    localparam [1:0] S_IDLE    = 2'd0,
                     S_CLEAR   = 2'd1,
                     S_COMPUTE = 2'd2,
                     S_DONE    = 2'd3;

    // Total compute cycles for N x N output-stationary systolic array = 3*N - 2
    localparam integer COMPUTE_CYCLES = 3 * N - 2;

    reg [1:0] state;
    reg [5:0] step_cnt;

    // Ping-Pong double-buffered on-chip scratchpad (Bank 0 & Bank 1)
    // Packed vectors guarantee clean Verilog-2001 @* sensitivity with zero warnings
    reg [N*N*DATA_WIDTH-1:0]   mat_a_bank0;
    reg [N*N*DATA_WIDTH-1:0]   mat_a_bank1;
    reg [N*N*DATA_WIDTH-1:0]   mat_b_bank0;
    reg [N*N*DATA_WIDTH-1:0]   mat_b_bank1;
    reg signed [ACC_WIDTH-1:0] bias_bank0 [0:N-1];
    reg signed [ACC_WIDTH-1:0] bias_bank1 [0:N-1];

    wire [N*N*DATA_WIDTH-1:0]  active_mat_a = active_bank ? mat_a_bank1 : mat_a_bank0;
    wire [N*N*DATA_WIDTH-1:0]  active_mat_b = active_bank ? mat_b_bank1 : mat_b_bank0;
    wire                       eff_wr_bank  = double_buf_en ? wr_bank : 1'b0;

    // Systolic array control & data buses
    wire clear_acc = (state == S_CLEAR);
    wire sa_en     = (state == S_COMPUTE);

    reg  [N*DATA_WIDTH-1:0]  a_feed;
    reg  [N*DATA_WIDTH-1:0]  b_feed;
    wire [N*N*ACC_WIDTH-1:0] c_vec;

    assign busy = (state == S_CLEAR) || (state == S_COMPUTE);

    // =========================================================================
    // Scratchpad Write Logic (Single-Buffer or Ping-Pong Shadow Bank)
    // =========================================================================
    integer k;
    always @(posedge clk or negedge rst_n) begin
        if (!rst_n) begin
            mat_a_bank0 <= {(N*N*DATA_WIDTH){1'b0}};
            mat_a_bank1 <= {(N*N*DATA_WIDTH){1'b0}};
            mat_b_bank0 <= {(N*N*DATA_WIDTH){1'b0}};
            mat_b_bank1 <= {(N*N*DATA_WIDTH){1'b0}};
            for (k = 0; k < N; k = k + 1) begin
                bias_bank0[k] <= {ACC_WIDTH{1'b0}};
                bias_bank1[k] <= {ACC_WIDTH{1'b0}};
            end
        end else if (wr_en && (!busy || double_buf_en)) begin
            if (!eff_wr_bank) begin
                case (wr_sel)
                    2'd0: mat_a_bank0[wr_idx*DATA_WIDTH +: DATA_WIDTH] <= wr_data[DATA_WIDTH-1:0];
                    2'd1: mat_b_bank0[wr_idx*DATA_WIDTH +: DATA_WIDTH] <= wr_data[DATA_WIDTH-1:0];
                    2'd2: bias_bank0[wr_idx[1:0]]                      <= wr_data;
                    default: ;
                endcase
            end else begin
                case (wr_sel)
                    2'd0: mat_a_bank1[wr_idx*DATA_WIDTH +: DATA_WIDTH] <= wr_data[DATA_WIDTH-1:0];
                    2'd1: mat_b_bank1[wr_idx*DATA_WIDTH +: DATA_WIDTH] <= wr_data[DATA_WIDTH-1:0];
                    2'd2: bias_bank1[wr_idx[1:0]]                      <= wr_data;
                    default: ;
                endcase
            end
        end
    end

    // =========================================================================
    // Automatic Triangular Input Skewer (reads from active_bank)
    //   Row i receives A[i][t - i] when 0 <= (t - i) < N, else 0.
    //   Col j receives B[t - j][j] when 0 <= (t - j) < N, else 0.
    // =========================================================================
    integer r, c;
    integer a_col_idx, b_row_idx;
    always @(*) begin
        a_feed = {(N*DATA_WIDTH){1'b0}};
        b_feed = {(N*DATA_WIDTH){1'b0}};

        if (state == S_COMPUTE) begin
            for (r = 0; r < N; r = r + 1) begin
                a_col_idx = $signed({1'b0, step_cnt}) - r;
                if (a_col_idx >= 0 && a_col_idx < N) begin
                    a_feed[r*DATA_WIDTH +: DATA_WIDTH] =
                        active_mat_a[(r*N + a_col_idx)*DATA_WIDTH +: DATA_WIDTH];
                end
            end
            for (c = 0; c < N; c = c + 1) begin
                b_row_idx = $signed({1'b0, step_cnt}) - c;
                if (b_row_idx >= 0 && b_row_idx < N) begin
                    b_feed[c*DATA_WIDTH +: DATA_WIDTH] =
                        active_mat_b[(b_row_idx*N + c)*DATA_WIDTH +: DATA_WIDTH];
                end
            end
        end
    end

    // =========================================================================
    // Systolic Array Core
    // =========================================================================
    systolic_array #(
        .N          (N),
        .DATA_WIDTH (DATA_WIDTH),
        .ACC_WIDTH  (ACC_WIDTH)
    ) u_systolic_array (
        .clk       (clk),
        .rst_n     (rst_n),
        .clear_acc (clear_acc),
        .en        (sa_en),
        .a_vec     (a_feed),
        .b_vec     (b_feed),
        .c_vec     (c_vec)
    );

    // =========================================================================
    // Output Unpacking & Post-Processing (Bias + ReLU + Saturating Requantize)
    // =========================================================================
    wire signed [ACC_WIDTH-1:0]  c_raw_arr   [0:N*N-1];
    wire signed [DATA_WIDTH-1:0] c_quant_arr [0:N*N-1];

    genvar gi, gj;
    generate
        for (gi = 0; gi < N; gi = gi + 1) begin : gen_out_row
            for (gj = 0; gj < N; gj = gj + 1) begin : gen_out_col
                assign c_raw_arr[gi*N + gj] =
                    c_vec[((gi*N + gj)+1)*ACC_WIDTH-1 : (gi*N + gj)*ACC_WIDTH];

                wire signed [ACC_WIDTH-1:0] active_bias_col =
                    active_bank ? bias_bank1[gj] : bias_bank0[gj];

                post_proc #(
                    .ACC_WIDTH  (ACC_WIDTH),
                    .DATA_WIDTH (DATA_WIDTH)
                ) u_post_proc (
                    .acc_in    (c_raw_arr[gi*N + gj]),
                    .bias_in   (active_bias_col),
                    .relu_en   (relu_en),
                    .shift_amt (shift_amt),
                    .quant_out (c_quant_arr[gi*N + gj])
                );
            end
        end
    endgenerate

    assign rd_c_raw   = c_raw_arr[rd_idx];
    assign rd_c_quant = c_quant_arr[rd_idx];

    // =========================================================================
    // Main Control FSM & Performance Counters
    // =========================================================================
    always @(posedge clk or negedge rst_n) begin
        if (!rst_n) begin
            state         <= S_IDLE;
            step_cnt      <= 6'd0;
            done          <= 1'b0;
            active_bank   <= 1'b0;
            wr_bank       <= 1'b0;
            cycle_count   <= 32'd0;
            mac_ops_count <= 32'd0;
        end else begin
            case (state)
                S_IDLE: begin
                    done     <= 1'b0;
                    step_cnt <= 6'd0;
                    if (start) begin
                        if (double_buf_en) begin
                            active_bank <= wr_bank;
                            wr_bank     <= ~wr_bank;
                        end else begin
                            active_bank <= 1'b0;
                            wr_bank     <= 1'b0;
                        end
                        cycle_count <= 32'd0;
                        state       <= S_CLEAR;
                    end
                end

                S_CLEAR: begin
                    step_cnt    <= 6'd0;
                    cycle_count <= cycle_count + 32'd1;
                    state       <= S_COMPUTE;
                end

                S_COMPUTE: begin
                    cycle_count <= cycle_count + 32'd1;
                    if (step_cnt == COMPUTE_CYCLES - 1) begin
                        // N*N*N = 64 MACs completed for a 4x4 GEMM
                        mac_ops_count <= mac_ops_count + (N * N * N);
                        done          <= 1'b1;
                        state         <= S_DONE;
                    end else begin
                        step_cnt <= step_cnt + 6'd1;
                    end
                end

                S_DONE: begin
                    if (start) begin
                        if (double_buf_en) begin
                            active_bank <= wr_bank;
                            wr_bank     <= ~wr_bank;
                        end else begin
                            active_bank <= 1'b0;
                            wr_bank     <= 1'b0;
                        end
                        done        <= 1'b0;
                        cycle_count <= 32'd0;
                        state       <= S_CLEAR;
                    end
                end

                default: begin
                    state <= S_IDLE;
                end
            endcase
        end
    end

endmodule
