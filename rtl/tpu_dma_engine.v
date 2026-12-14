// =============================================================================
// Module: tpu_dma_engine
// Description: Synthesizable Autonomous Burst DMA Engine for the Mini-TPU.
//              Operates in the host/memory clock domain (bus_clk) and connects
//              directly to tpu_cdc_top's Command/Result Async CDC FIFOs.
//
// Operation (Descriptor-Driven):
//   1. Host configures source/destination base addresses & post-processing flags
//      and pulses `dma_start`.
//   2. DMA autonomously bursts Matrix A (16 words), Matrix B (16 words), and
//      Bias (4 words) from external memory into tpu_cdc_top's Command FIFO.
//   3. DMA pushes an in-band START command across the CDC boundary.
//   4. As tpu_cdc_top streams back the 16 completed outputs across the Result
//      CDC FIFO, DMA autonomously bursts INT32 raw results (and optionally
//      sign-extended INT8 quantized results) back to external memory.
//   5. Asserts `dma_done` and pulses `dma_irq` for 1 cycle on completion.
// =============================================================================
`timescale 1ns/1ps

module tpu_dma_engine #(
    parameter N          = 4,
    parameter DATA_WIDTH = 8,
    parameter ACC_WIDTH  = 32,
    parameter ADDR_WIDTH = 16
) (
    input  wire                         bus_clk,
    input  wire                         bus_rst_n,

    // -------------------------------------------------------------------------
    // Descriptor Control Interface (bus_clk domain)
    // -------------------------------------------------------------------------
    input  wire                         dma_start,
    input  wire [ADDR_WIDTH-1:0]        src_a_base,
    input  wire [ADDR_WIDTH-1:0]        src_b_base,
    input  wire [ADDR_WIDTH-1:0]        src_bias_base,
    input  wire [ADDR_WIDTH-1:0]        dst_raw_base,
    input  wire [ADDR_WIDTH-1:0]        dst_quant_base,
    input  wire                         cfg_relu_en,
    input  wire                         cfg_double_buf_en,
    input  wire [3:0]                   cfg_shift_amt,
    input  wire                         cfg_store_quant,

    output wire                         dma_busy,
    output reg                          dma_done,
    output reg                          dma_irq,
    output reg  [31:0]                  dma_beats_cnt,

    // -------------------------------------------------------------------------
    // External Memory Master Interface (bus_clk domain, word-addressed)
    // -------------------------------------------------------------------------
    output wire                         mem_rd_req,
    output reg  [ADDR_WIDTH-1:0]        mem_rd_addr,
    input  wire                         mem_rd_valid,
    input  wire signed [ACC_WIDTH-1:0]  mem_rd_data,

    output wire                         mem_wr_req,
    output wire [ADDR_WIDTH-1:0]        mem_wr_addr,
    output wire signed [ACC_WIDTH-1:0]  mem_wr_data,
    input  wire                         mem_wr_ready,

    // -------------------------------------------------------------------------
    // TPU CDC Stream Interface (connects to tpu_cdc_top)
    // -------------------------------------------------------------------------
    output wire                         cmd_valid,
    input  wire                         cmd_ready,
    output wire                         cmd_is_start,
    output wire                         cmd_double_buf_en,
    output wire                         cmd_relu_en,
    output wire [3:0]                   cmd_shift_amt,
    output wire [1:0]                   cmd_wr_sel,
    output wire [3:0]                   cmd_wr_idx,
    output wire signed [ACC_WIDTH-1:0]  cmd_wr_data,

    input  wire                         res_valid,
    output wire                         res_ready,
    input  wire signed [ACC_WIDTH-1:0]  res_c_raw,
    input  wire signed [DATA_WIDTH-1:0] res_c_quant
);
    localparam [2:0] S_IDLE        = 3'd0,
                     S_LOAD_A      = 3'd1,
                     S_LOAD_B      = 3'd2,
                     S_LOAD_BIAS   = 3'd3,
                     S_ISSUE_START = 3'd4,
                     S_STORE_RAW   = 3'd5,
                     S_STORE_QUANT = 3'd6;

    localparam integer MAT_ELEMS = N * N; // 16

    reg [2:0]            state;
    reg [3:0]            idx;

    // Latched descriptor registers
    reg [ADDR_WIDTH-1:0] r_src_a_base;
    reg [ADDR_WIDTH-1:0] r_src_b_base;
    reg [ADDR_WIDTH-1:0] r_src_bias_base;
    reg [ADDR_WIDTH-1:0] r_dst_raw_base;
    reg [ADDR_WIDTH-1:0] r_dst_quant_base;
    reg                  r_relu_en;
    reg                  r_double_buf_en;
    reg [3:0]            r_shift_amt;
    reg                  r_store_quant;

    // Read-to-command staging buffer (breaks memory-to-FIFO combinational path)
    reg                         rd_buf_valid;
    reg signed [ACC_WIDTH-1:0]  rd_buf_data;

    // Quantized result staging register for optional dual-writeback
    reg signed [ACC_WIDTH-1:0]  quant_buf_data;

    wire is_load_state = (state == S_LOAD_A) || (state == S_LOAD_B) || (state == S_LOAD_BIAS);

    assign dma_busy = (state != S_IDLE);

    // -------------------------------------------------------------------------
    // Memory Read Channel
    // -------------------------------------------------------------------------
    assign mem_rd_req = is_load_state && (!rd_buf_valid);

    always @(*) begin
        case (state)
            S_LOAD_A:    mem_rd_addr = r_src_a_base    + {{(ADDR_WIDTH-4){1'b0}}, idx};
            S_LOAD_B:    mem_rd_addr = r_src_b_base    + {{(ADDR_WIDTH-4){1'b0}}, idx};
            S_LOAD_BIAS: mem_rd_addr = r_src_bias_base + {{(ADDR_WIDTH-4){1'b0}}, idx};
            default:     mem_rd_addr = {ADDR_WIDTH{1'b0}};
        endcase
    end

    // -------------------------------------------------------------------------
    // TPU Command FIFO Channel
    // -------------------------------------------------------------------------
    assign cmd_valid         = (is_load_state && rd_buf_valid) || (state == S_ISSUE_START);
    assign cmd_is_start      = (state == S_ISSUE_START);
    assign cmd_double_buf_en = r_double_buf_en;
    assign cmd_relu_en       = r_relu_en;
    assign cmd_shift_amt     = r_shift_amt;
    assign cmd_wr_sel        = (state == S_LOAD_A) ? 2'd0 :
                               (state == S_LOAD_B) ? 2'd1 : 2'd2;
    assign cmd_wr_idx        = idx;
    assign cmd_wr_data       = rd_buf_data;

    // -------------------------------------------------------------------------
    // TPU Result FIFO & Memory Write Channel
    // -------------------------------------------------------------------------
    assign mem_wr_req  = ((state == S_STORE_RAW) && res_valid) || (state == S_STORE_QUANT);
    assign mem_wr_addr = (state == S_STORE_RAW)
                         ? (r_dst_raw_base   + {{(ADDR_WIDTH-4){1'b0}}, idx})
                         : (r_dst_quant_base + {{(ADDR_WIDTH-4){1'b0}}, idx});
    assign mem_wr_data = (state == S_STORE_RAW) ? res_c_raw : quant_buf_data;

    // Pop result FIFO entry when raw write is accepted by memory
    assign res_ready   = (state == S_STORE_RAW) && mem_wr_ready;

    // -------------------------------------------------------------------------
    // Main DMA Control FSM
    // -------------------------------------------------------------------------
    always @(posedge bus_clk or negedge bus_rst_n) begin
        if (!bus_rst_n) begin
            state            <= S_IDLE;
            idx              <= 4'd0;
            r_src_a_base     <= {ADDR_WIDTH{1'b0}};
            r_src_b_base     <= {ADDR_WIDTH{1'b0}};
            r_src_bias_base  <= {ADDR_WIDTH{1'b0}};
            r_dst_raw_base   <= {ADDR_WIDTH{1'b0}};
            r_dst_quant_base <= {ADDR_WIDTH{1'b0}};
            r_relu_en        <= 1'b0;
            r_double_buf_en  <= 1'b0;
            r_shift_amt      <= 4'd0;
            r_store_quant    <= 1'b0;
            rd_buf_valid     <= 1'b0;
            rd_buf_data      <= {ACC_WIDTH{1'b0}};
            quant_buf_data   <= {ACC_WIDTH{1'b0}};
            dma_done         <= 1'b0;
            dma_irq          <= 1'b0;
            dma_beats_cnt    <= 32'd0;
        end else begin
            // Single-cycle interrupt pulse default
            dma_irq <= 1'b0;

            case (state)
                S_IDLE: begin
                    rd_buf_valid <= 1'b0;
                    idx          <= 4'd0;
                    if (dma_start) begin
                        r_src_a_base     <= src_a_base;
                        r_src_b_base     <= src_b_base;
                        r_src_bias_base  <= src_bias_base;
                        r_dst_raw_base   <= dst_raw_base;
                        r_dst_quant_base <= dst_quant_base;
                        r_relu_en        <= cfg_relu_en;
                        r_double_buf_en  <= cfg_double_buf_en;
                        r_shift_amt      <= cfg_shift_amt;
                        r_store_quant    <= cfg_store_quant;
                        dma_done         <= 1'b0;
                        dma_beats_cnt    <= 32'd0;
                        state            <= S_LOAD_A;
                    end
                end

                S_LOAD_A: begin
                    if (!rd_buf_valid) begin
                        if (mem_rd_valid) begin
                            rd_buf_valid  <= 1'b1;
                            rd_buf_data   <= mem_rd_data;
                            dma_beats_cnt <= dma_beats_cnt + 32'd1;
                        end
                    end else if (cmd_ready) begin
                        rd_buf_valid <= 1'b0;
                        if (idx == MAT_ELEMS - 1) begin
                            idx   <= 4'd0;
                            state <= S_LOAD_B;
                        end else begin
                            idx <= idx + 4'd1;
                        end
                    end
                end

                S_LOAD_B: begin
                    if (!rd_buf_valid) begin
                        if (mem_rd_valid) begin
                            rd_buf_valid  <= 1'b1;
                            rd_buf_data   <= mem_rd_data;
                            dma_beats_cnt <= dma_beats_cnt + 32'd1;
                        end
                    end else if (cmd_ready) begin
                        rd_buf_valid <= 1'b0;
                        if (idx == MAT_ELEMS - 1) begin
                            idx   <= 4'd0;
                            state <= S_LOAD_BIAS;
                        end else begin
                            idx <= idx + 4'd1;
                        end
                    end
                end

                S_LOAD_BIAS: begin
                    if (!rd_buf_valid) begin
                        if (mem_rd_valid) begin
                            rd_buf_valid  <= 1'b1;
                            rd_buf_data   <= mem_rd_data;
                            dma_beats_cnt <= dma_beats_cnt + 32'd1;
                        end
                    end else if (cmd_ready) begin
                        rd_buf_valid <= 1'b0;
                        if (idx == N - 1) begin
                            idx   <= 4'd0;
                            state <= S_ISSUE_START;
                        end else begin
                            idx <= idx + 4'd1;
                        end
                    end
                end

                S_ISSUE_START: begin
                    if (cmd_ready) begin
                        idx   <= 4'd0;
                        state <= S_STORE_RAW;
                    end
                end

                S_STORE_RAW: begin
                    if (res_valid && mem_wr_ready) begin
                        dma_beats_cnt <= dma_beats_cnt + 32'd1;
                        if (r_store_quant) begin
                            quant_buf_data <= {{(ACC_WIDTH-DATA_WIDTH){res_c_quant[DATA_WIDTH-1]}}, res_c_quant};
                            state          <= S_STORE_QUANT;
                        end else if (idx == MAT_ELEMS - 1) begin
                            dma_done <= 1'b1;
                            dma_irq  <= 1'b1;
                            idx      <= 4'd0;
                            state    <= S_IDLE;
                        end else begin
                            idx <= idx + 4'd1;
                        end
                    end
                end

                S_STORE_QUANT: begin
                    if (mem_wr_ready) begin
                        dma_beats_cnt <= dma_beats_cnt + 32'd1;
                        if (idx == MAT_ELEMS - 1) begin
                            dma_done <= 1'b1;
                            dma_irq  <= 1'b1;
                            idx      <= 4'd0;
                            state    <= S_IDLE;
                        end else begin
                            idx   <= idx + 4'd1;
                            state <= S_STORE_RAW;
                        end
                    end
                end

                default: begin
                    state <= S_IDLE;
                end
            endcase
        end
    end

endmodule
