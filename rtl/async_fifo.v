// =============================================================================
// Module: async_fifo
// Description: Synthesizable Dual-Clock Asynchronous CDC FIFO (Cliff Cummings
//              architecture) for safely streaming data between an AXI host
//              clock domain (wclk) and the TPU compute clock domain (rclk).
//
// Features:
//   - Power-of-2 depth = 2^ADDR_WIDTH (default 16 entries x 32-bit)
//   - Binary-to-Gray pointer encoding (single-bit transitions across CDC)
//   - 2-FF synchronizers (sync_2ff) for write->read and read->write pointers
//   - Registered full (wfull) and empty (rempty) flags in their native domains
// =============================================================================
`timescale 1ns/1ps

module async_fifo #(
    parameter DATA_WIDTH = 32,
    parameter ADDR_WIDTH = 4   // Depth = 2^ADDR_WIDTH (default 16)
) (
    // Write Clock Domain
    input  wire                  wclk,
    input  wire                  wrst_n,
    input  wire                  winc,
    input  wire [DATA_WIDTH-1:0] wdata,
    output reg                   wfull,

    // Read Clock Domain
    input  wire                  rclk,
    input  wire                  rrst_n,
    input  wire                  rinc,
    output wire [DATA_WIDTH-1:0] rdata,
    output reg                   rempty
);
    localparam DEPTH = (1 << ADDR_WIDTH);

    // Dual-port memory array
    reg [DATA_WIDTH-1:0] mem [0:DEPTH-1];

    // Write & Read pointers (extra MSB for wrap-around detection)
    reg  [ADDR_WIDTH:0] wbin;
    reg  [ADDR_WIDTH:0] wptr;       // Gray-coded write pointer
    wire [ADDR_WIDTH:0] wbin_next;
    wire [ADDR_WIDTH:0] wgray_next;
    wire [ADDR_WIDTH:0] rq2_wptr;   // Read pointer synced into wclk domain

    reg  [ADDR_WIDTH:0] rbin;
    reg  [ADDR_WIDTH:0] rptr;       // Gray-coded read pointer
    wire [ADDR_WIDTH:0] rbin_next;
    wire [ADDR_WIDTH:0] rgray_next;
    wire [ADDR_WIDTH:0] wq2_rptr;   // Write pointer synced into rclk domain

    // -------------------------------------------------------------------------
    // Dual-Port RAM Access
    // -------------------------------------------------------------------------
    wire [ADDR_WIDTH-1:0] waddr = wbin[ADDR_WIDTH-1:0];
    wire [ADDR_WIDTH-1:0] raddr = rbin[ADDR_WIDTH-1:0];

    always @(posedge wclk) begin
        if (winc && !wfull) begin
            mem[waddr] <= wdata;
        end
    end

    // First-Word Fall-Through (FWFT) combinational read on current raddr
    assign rdata = mem[raddr];

    // -------------------------------------------------------------------------
    // Cross-Domain Gray Pointer Synchronizers (2-FF)
    // -------------------------------------------------------------------------
    sync_2ff #(.WIDTH(ADDR_WIDTH + 1)) u_sync_r2w (
        .dst_clk   (wclk),
        .dst_rst_n (wrst_n),
        .din       (rptr),
        .dout      (rq2_wptr)
    );

    sync_2ff #(.WIDTH(ADDR_WIDTH + 1)) u_sync_w2r (
        .dst_clk   (rclk),
        .dst_rst_n (rrst_n),
        .din       (wptr),
        .dout      (wq2_rptr)
    );

    // -------------------------------------------------------------------------
    // Write Pointer & Full Flag Logic (wclk domain)
    //   Full when top 2 MSBs of Gray write pointer are inverted vs synced rptr
    //   and all remaining LSBs match.
    // -------------------------------------------------------------------------
    assign wbin_next  = wbin + {{ADDR_WIDTH{1'b0}}, (winc && !wfull)};
    assign wgray_next = (wbin_next >> 1) ^ wbin_next;

    wire wfull_val = (wgray_next == {~rq2_wptr[ADDR_WIDTH:ADDR_WIDTH-1],
                                      rq2_wptr[ADDR_WIDTH-2:0]});

    always @(posedge wclk or negedge wrst_n) begin
        if (!wrst_n) begin
            wbin  <= {(ADDR_WIDTH+1){1'b0}};
            wptr  <= {(ADDR_WIDTH+1){1'b0}};
            wfull <= 1'b0;
        end else begin
            wbin  <= wbin_next;
            wptr  <= wgray_next;
            wfull <= wfull_val;
        end
    end

    // -------------------------------------------------------------------------
    // Read Pointer & Empty Flag Logic (rclk domain)
    //   Empty when next Gray read pointer equals synced Gray write pointer.
    // -------------------------------------------------------------------------
    assign rbin_next  = rbin + {{ADDR_WIDTH{1'b0}}, (rinc && !rempty)};
    assign rgray_next = (rbin_next >> 1) ^ rbin_next;

    wire rempty_val = (rgray_next == wq2_rptr);

    always @(posedge rclk or negedge rrst_n) begin
        if (!rrst_n) begin
            rbin   <= {(ADDR_WIDTH+1){1'b0}};
            rptr   <= {(ADDR_WIDTH+1){1'b0}};
            rempty <= 1'b1;
        end else begin
            rbin   <= rbin_next;
            rptr   <= rgray_next;
            rempty <= rempty_val;
        end
    end

endmodule
