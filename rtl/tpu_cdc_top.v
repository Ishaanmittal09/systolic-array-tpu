// =============================================================================
// Module: tpu_cdc_top
// Description: Dual-Clock Asynchronous CDC Wrapper for the 4x4 INT8 Mini-TPU.
//              Decouples the Host/Bus clock domain (bus_clk) from the Systolic
//              Compute clock domain (tpu_clk) using:
//                - Command Async FIFO (bus_clk -> tpu_clk): carries scratchpad
//                  writes and in-band START commands in strict FIFO order
//                  (prevents start-vs-data CDC ordering races).
//                - Result Async FIFO  (tpu_clk -> bus_clk): autonomously
//                  streams all N*N (16) INT32 raw + INT8 quantized outputs
//                  across the clock boundary when each GEMM completes.
//                - 2-FF Synchronizer  (sync_2ff): safely reports TPU busy
//                  status back to the bus_clk domain.
// =============================================================================
`timescale 1ns/1ps

module tpu_cdc_top #(
    parameter N               = 4,
    parameter DATA_WIDTH      = 8,
    parameter ACC_WIDTH       = 32,
    parameter FIFO_ADDR_WIDTH = 5   // Depth = 32 entries
) (
    // -------------------------------------------------------------------------
    // Bus / Host Clock Domain (bus_clk)
    // -------------------------------------------------------------------------
    input  wire                         bus_clk,
    input  wire                         bus_rst_n,

    // Command channel (valid/ready)
    input  wire                         cmd_valid,
    output wire                         cmd_ready,
    input  wire                         cmd_is_start,
    input  wire                         cmd_double_buf_en,
    input  wire                         cmd_relu_en,
    input  wire [3:0]                   cmd_shift_amt,
    input  wire [1:0]                   cmd_wr_sel,
    input  wire [3:0]                   cmd_wr_idx,
    input  wire signed [ACC_WIDTH-1:0]  cmd_wr_data,

    // Result stream channel (valid/ready)
    output wire                         res_valid,
    input  wire                         res_ready,
    output wire signed [ACC_WIDTH-1:0]  res_c_raw,
    output wire signed [DATA_WIDTH-1:0] res_c_quant,

    // Synchronized TPU status in bus_clk domain
    output wire                         tpu_busy_sync,

    // -------------------------------------------------------------------------
    // TPU Compute Clock Domain (tpu_clk)
    // -------------------------------------------------------------------------
    input  wire                         tpu_clk,
    input  wire                         tpu_rst_n
);
    localparam CMD_WIDTH = 1 + 1 + 1 + 4 + 2 + 4 + ACC_WIDTH; // 45 bits
    localparam RES_WIDTH = DATA_WIDTH + ACC_WIDTH;            // 40 bits

    // =========================================================================
    // 1. Command Async CDC FIFO (bus_clk -> tpu_clk)
    // =========================================================================
    wire [CMD_WIDTH-1:0] cmd_pkt_in = {
        cmd_is_start,
        cmd_double_buf_en,
        cmd_relu_en,
        cmd_shift_amt,
        cmd_wr_sel,
        cmd_wr_idx,
        cmd_wr_data
    };

    wire                 cmd_fifo_full;
    wire                 cmd_fifo_empty;
    wire [CMD_WIDTH-1:0] cmd_pkt_out;
    wire                 cmd_fifo_winc = cmd_valid && cmd_ready;
    wire                 cmd_fifo_rinc;

    assign cmd_ready = !cmd_fifo_full;

    async_fifo #(
        .DATA_WIDTH (CMD_WIDTH),
        .ADDR_WIDTH (FIFO_ADDR_WIDTH)
    ) u_cmd_fifo (
        .wclk   (bus_clk),
        .wrst_n (bus_rst_n),
        .winc   (cmd_fifo_winc),
        .wdata  (cmd_pkt_in),
        .wfull  (cmd_fifo_full),
        .rclk   (tpu_clk),
        .rrst_n (tpu_rst_n),
        .rinc   (cmd_fifo_rinc),
        .rdata  (cmd_pkt_out),
        .rempty (cmd_fifo_empty)
    );

    // Unpack command word in tpu_clk domain (FWFT)
    wire                        rx_is_start  = cmd_pkt_out[44];
    wire                        rx_dbuf_en   = cmd_pkt_out[43];
    wire                        rx_relu_en   = cmd_pkt_out[42];
    wire [3:0]                  rx_shift_amt = cmd_pkt_out[41:38];
    wire [1:0]                  rx_wr_sel    = cmd_pkt_out[37:36];
    wire [3:0]                  rx_wr_idx    = cmd_pkt_out[35:32];
    wire signed [ACC_WIDTH-1:0] rx_wr_data   = cmd_pkt_out[31:0];

    // =========================================================================
    // 2. TPU-Domain Command Dispatcher & Result Streamer (tpu_clk)
    // =========================================================================
    reg        cfg_relu_en;
    reg        cfg_double_buf_en;
    reg [3:0]  cfg_shift_amt;

    reg        tpu_done_d;
    reg        res_draining;
    reg [3:0]  res_idx;

    wire       tpu_busy;
    wire       tpu_done;
    wire       tpu_active_bank;
    wire       tpu_wr_bank;
    wire [31:0] tpu_cycle_count;
    wire [31:0] tpu_mac_ops_count;

    wire signed [ACC_WIDTH-1:0]  tpu_rd_c_raw;
    wire signed [DATA_WIDTH-1:0] tpu_rd_c_quant;

    wire tpu_done_rise = tpu_done && !tpu_done_d;

    // Pop rules:
    //   - Scratchpad write: allowed when idle OR in Ping-Pong double-buffer mode
    //   - Start command:    allowed only when TPU is idle AND previous tile results
    //                       are not draining (prevents clearing accumulators early)
    wire can_pop_write = (!cmd_fifo_empty) && (!rx_is_start) && (!tpu_busy || cfg_double_buf_en);
    wire can_pop_start = (!cmd_fifo_empty) && ( rx_is_start) && (!tpu_busy) && (!res_draining) && (!tpu_done_rise);

    assign cmd_fifo_rinc = can_pop_write || can_pop_start;

    wire       tpu_wr_en         = can_pop_write;
    wire       tpu_start         = can_pop_start;
    wire       tpu_relu_en       = can_pop_start ? rx_relu_en   : cfg_relu_en;
    wire       tpu_double_buf_en = can_pop_start ? rx_dbuf_en   : cfg_double_buf_en;
    wire [3:0] tpu_shift_amt     = can_pop_start ? rx_shift_amt : cfg_shift_amt;

    // Unused observability outputs (kept clean for strict Verilog-2001 lint)
    wire unused_tpu_obs = &{1'b0, tpu_active_bank, tpu_wr_bank, tpu_cycle_count, tpu_mac_ops_count};

    tpu_top #(
        .N          (N),
        .DATA_WIDTH (DATA_WIDTH),
        .ACC_WIDTH  (ACC_WIDTH)
    ) u_tpu_top (
        .clk           (tpu_clk),
        .rst_n         (tpu_rst_n),
        .start         (tpu_start),
        .relu_en       (tpu_relu_en),
        .double_buf_en (tpu_double_buf_en),
        .shift_amt     (tpu_shift_amt),
        .busy          (tpu_busy),
        .done          (tpu_done),
        .active_bank   (tpu_active_bank),
        .wr_bank       (tpu_wr_bank),
        .wr_en         (tpu_wr_en),
        .wr_sel        (rx_wr_sel),
        .wr_idx        (rx_wr_idx),
        .wr_data       (rx_wr_data),
        .rd_idx        (res_idx),
        .rd_c_raw      (tpu_rd_c_raw),
        .rd_c_quant    (tpu_rd_c_quant),
        .cycle_count   (tpu_cycle_count),
        .mac_ops_count (tpu_mac_ops_count)
    );

    // =========================================================================
    // 3. Result Async CDC FIFO (tpu_clk -> bus_clk)
    // =========================================================================
    wire                 res_fifo_full;
    wire                 res_fifo_empty;
    wire [RES_WIDTH-1:0] res_pkt_in  = {tpu_rd_c_quant, tpu_rd_c_raw};
    wire [RES_WIDTH-1:0] res_pkt_out;
    wire                 res_fifo_winc = res_draining && (!res_fifo_full);
    wire                 res_fifo_rinc = res_valid && res_ready;

    always @(posedge tpu_clk or negedge tpu_rst_n) begin
        if (!tpu_rst_n) begin
            cfg_relu_en       <= 1'b0;
            cfg_double_buf_en <= 1'b0;
            cfg_shift_amt     <= 4'd0;
            tpu_done_d        <= 1'b0;
            res_draining      <= 1'b0;
            res_idx           <= 4'd0;
        end else begin
            tpu_done_d <= tpu_done;

            if (can_pop_start) begin
                cfg_relu_en       <= rx_relu_en;
                cfg_double_buf_en <= rx_dbuf_en;
                cfg_shift_amt     <= rx_shift_amt;
            end

            if (tpu_done_rise) begin
                res_draining <= 1'b1;
                res_idx      <= 4'd0;
            end else if (res_draining && !res_fifo_full) begin
                if (res_idx == 4'd15) begin
                    res_draining <= 1'b0;
                    res_idx      <= 4'd0;
                end else begin
                    res_idx <= res_idx + 4'd1;
                end
            end
        end
    end

    async_fifo #(
        .DATA_WIDTH (RES_WIDTH),
        .ADDR_WIDTH (FIFO_ADDR_WIDTH)
    ) u_res_fifo (
        .wclk   (tpu_clk),
        .wrst_n (tpu_rst_n),
        .winc   (res_fifo_winc),
        .wdata  (res_pkt_in),
        .wfull  (res_fifo_full),
        .rclk   (bus_clk),
        .rrst_n (bus_rst_n),
        .rinc   (res_fifo_rinc),
        .rdata  (res_pkt_out),
        .rempty (res_fifo_empty)
    );

    assign res_valid   = !res_fifo_empty;
    assign res_c_raw   = res_pkt_out[31:0];
    assign res_c_quant = res_pkt_out[39:32];

    // =========================================================================
    // 4. Status Synchronizer (tpu_clk -> bus_clk)
    // =========================================================================
    wire tpu_active_raw = tpu_busy || res_draining;

    sync_2ff #(
        .WIDTH (1)
    ) u_sync_busy (
        .dst_clk   (bus_clk),
        .dst_rst_n (bus_rst_n),
        .din       (tpu_active_raw),
        .dout      (tpu_busy_sync)
    );

endmodule
