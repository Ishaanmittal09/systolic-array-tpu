// =============================================================================
// Module: tpu_axil_wrapper
// Description: Synthesizable AMBA AXI4-Lite Slave Wrapper for tpu_top.
//              Supports decoupled AW/W write channel arrival, BREADY/RREADY
//              backpressure, and OKAY/SLVERR responses.
//
// Register Map (32-bit word-aligned, byte address [11:0]):
//   0x000  CTRL       [W/R] bit[0]=start (W1P), bit[1]=relu_en, bit[2]=double_buf_en, bits[7:4]=shift_amt
//   0x004  STATUS     [R]   bit[0]=busy, bit[1]=done, bit[2]=active_bank, bit[3]=wr_bank
//   0x008  CYCLE_CNT  [R]   32-bit cycle counter
//   0x00C  MAC_CNT    [R]   32-bit cumulative MAC ops counter
//   0x040..0x07C  MAT_A[0..15]   [W]   INT8 elements (row-major)
//   0x080..0x0BC  MAT_B[0..15]   [W]   INT8 elements (row-major)
//   0x0C0..0x0CC  BIAS[0..3]     [W]   INT32 per-column bias
//   0x100..0x13C  C_RAW[0..15]   [R]   INT32 raw accumulator outputs
//   0x140..0x17C  C_QUANT[0..15] [R]   Sign-extended INT8 post-processed outputs
// =============================================================================
`timescale 1ns/1ps

module tpu_axil_wrapper #(
    parameter N          = 4,
    parameter DATA_WIDTH = 8,
    parameter ACC_WIDTH  = 32,
    parameter ADDR_WIDTH = 12
) (
    input  wire                  aclk,
    input  wire                  aresetn,

    // AXI4-Lite Write Address Channel (AW)
    input  wire [ADDR_WIDTH-1:0] s_axil_awaddr,
    input  wire                  s_axil_awvalid,
    output wire                  s_axil_awready,

    // AXI4-Lite Write Data Channel (W)
    input  wire [31:0]           s_axil_wdata,
    input  wire [3:0]            s_axil_wstrb,
    input  wire                  s_axil_wvalid,
    output wire                  s_axil_wready,

    // AXI4-Lite Write Response Channel (B)
    output reg  [1:0]            s_axil_bresp,
    output reg                   s_axil_bvalid,
    input  wire                  s_axil_bready,

    // AXI4-Lite Read Address Channel (AR)
    input  wire [ADDR_WIDTH-1:0] s_axil_araddr,
    input  wire                  s_axil_arvalid,
    output wire                  s_axil_arready,

    // AXI4-Lite Read Data Channel (R)
    output reg  [31:0]           s_axil_rdata,
    output reg  [1:0]            s_axil_rresp,
    output reg                   s_axil_rvalid,
    input  wire                  s_axil_rready
);
    localparam [1:0] RESP_OKAY   = 2'b00,
                     RESP_SLVERR = 2'b10;

    // -------------------------------------------------------------------------
    // Internal TPU signals
    // -------------------------------------------------------------------------
    reg                         tpu_start;
    reg                         tpu_relu_en;
    reg                         tpu_double_buf_en;
    reg  [3:0]                  tpu_shift_amt;
    wire                        tpu_busy;
    wire                        tpu_done;
    wire                        tpu_active_bank;
    wire                        tpu_wr_bank;

    reg                         tpu_wr_en;
    reg  [1:0]                  tpu_wr_sel;
    reg  [3:0]                  tpu_wr_idx;
    reg  signed [ACC_WIDTH-1:0] tpu_wr_data;

    wire [3:0]                  tpu_rd_idx;
    wire signed [ACC_WIDTH-1:0] tpu_rd_c_raw;
    wire signed [DATA_WIDTH-1:0] tpu_rd_c_quant;
    wire [31:0]                 tpu_cycle_count;
    wire [31:0]                 tpu_mac_ops_count;

    tpu_top #(
        .N          (N),
        .DATA_WIDTH (DATA_WIDTH),
        .ACC_WIDTH  (ACC_WIDTH)
    ) u_tpu_top (
        .clk           (aclk),
        .rst_n         (aresetn),
        .start         (tpu_start),
        .relu_en       (tpu_relu_en),
        .double_buf_en (tpu_double_buf_en),
        .shift_amt     (tpu_shift_amt),
        .busy          (tpu_busy),
        .done          (tpu_done),
        .active_bank   (tpu_active_bank),
        .wr_bank       (tpu_wr_bank),
        .wr_en         (tpu_wr_en),
        .wr_sel        (tpu_wr_sel),
        .wr_idx        (tpu_wr_idx),
        .wr_data       (tpu_wr_data),
        .rd_idx        (tpu_rd_idx),
        .rd_c_raw      (tpu_rd_c_raw),
        .rd_c_quant    (tpu_rd_c_quant),
        .cycle_count   (tpu_cycle_count),
        .mac_ops_count (tpu_mac_ops_count)
    );

    // -------------------------------------------------------------------------
    // Decoupled Write Channel Latching (handles AW before W, W before AW, or both)
    // -------------------------------------------------------------------------
    reg                  aw_captured;
    reg [ADDR_WIDTH-1:0] aw_addr_reg;
    reg                  w_captured;
    reg [31:0]           w_data_reg;
    reg [3:0]            w_strb_reg;

    // Shadow copies of per-column BIAS registers (Bank 0 & Bank 1) for WSTRB merging
    reg [31:0]           bias_shadow0 [0:N-1];
    reg [31:0]           bias_shadow1 [0:N-1];

    assign s_axil_awready = (!aw_captured) && (!s_axil_bvalid);
    assign s_axil_wready  = (!w_captured)  && (!s_axil_bvalid);

    wire aw_fire = s_axil_awvalid && s_axil_awready;
    wire w_fire  = s_axil_wvalid  && s_axil_wready;

    wire                  write_ready = (aw_captured || aw_fire) && (w_captured || w_fire) && (!s_axil_bvalid);
    wire [ADDR_WIDTH-1:0] eff_waddr   = aw_captured ? aw_addr_reg : s_axil_awaddr;
    wire [31:0]           eff_wdata   = w_captured  ? w_data_reg  : s_axil_wdata;
    wire [3:0]            eff_wstrb   = w_captured  ? w_strb_reg  : s_axil_wstrb;

    wire        eff_bias_bank = tpu_double_buf_en ? tpu_wr_bank : 1'b0;
    wire [1:0]  bias_widx     = eff_waddr[3:2];
    wire [31:0] cur_bias_word = eff_bias_bank ? bias_shadow1[bias_widx] : bias_shadow0[bias_widx];
    wire [31:0] bias_merged   = {
        eff_wstrb[3] ? eff_wdata[31:24] : cur_bias_word[31:24],
        eff_wstrb[2] ? eff_wdata[23:16] : cur_bias_word[23:16],
        eff_wstrb[1] ? eff_wdata[15:8]  : cur_bias_word[15:8],
        eff_wstrb[0] ? eff_wdata[7:0]   : cur_bias_word[7:0]
    };

    integer bi;
    always @(posedge aclk or negedge aresetn) begin
        if (!aresetn) begin
            aw_captured       <= 1'b0;
            aw_addr_reg       <= {ADDR_WIDTH{1'b0}};
            w_captured        <= 1'b0;
            w_data_reg        <= 32'd0;
            w_strb_reg        <= 4'h0;
            s_axil_bvalid     <= 1'b0;
            s_axil_bresp      <= RESP_OKAY;
            tpu_start         <= 1'b0;
            tpu_relu_en       <= 1'b0;
            tpu_double_buf_en <= 1'b0;
            tpu_shift_amt     <= 4'd0;
            tpu_wr_en         <= 1'b0;
            tpu_wr_sel        <= 2'd0;
            tpu_wr_idx        <= 4'd0;
            tpu_wr_data       <= {ACC_WIDTH{1'b0}};
            for (bi = 0; bi < N; bi = bi + 1) begin
                bias_shadow0[bi] <= 32'd0;
                bias_shadow1[bi] <= 32'd0;
            end
        end else begin
            // Default single-cycle pulses
            tpu_start <= 1'b0;
            tpu_wr_en <= 1'b0;

            // Clear BVALID once master accepts response
            if (s_axil_bvalid && s_axil_bready) begin
                s_axil_bvalid <= 1'b0;
            end

            // Capture decoupled AW / W if only one side arrives
            if (aw_fire && !write_ready) begin
                aw_captured <= 1'b1;
                aw_addr_reg <= s_axil_awaddr;
            end
            if (w_fire && !write_ready) begin
                w_captured <= 1'b1;
                w_data_reg <= s_axil_wdata;
                w_strb_reg <= s_axil_wstrb;
            end

            // Execute register write when both address and data are available
            if (write_ready) begin
                aw_captured   <= 1'b0;
                w_captured    <= 1'b0;
                s_axil_bvalid <= 1'b1;
                s_axil_bresp  <= RESP_OKAY;

                if (eff_waddr == 12'h000) begin
                    // CTRL register: reject writes while compute is active
                    if (tpu_busy) begin
                        s_axil_bresp <= RESP_SLVERR;
                    end else if (eff_wstrb[0]) begin
                        tpu_start         <= eff_wdata[0];
                        tpu_relu_en       <= eff_wdata[1];
                        tpu_double_buf_en <= eff_wdata[2];
                        tpu_shift_amt     <= eff_wdata[7:4];
                    end
                end else if (eff_waddr >= 12'h040 && eff_waddr <= 12'h07C && eff_waddr[1:0] == 2'b00) begin
                    // Matrix A[0..15] (allowed while busy when Ping-Pong double_buf_en=1)
                    if (tpu_busy && !tpu_double_buf_en) begin
                        s_axil_bresp <= RESP_SLVERR;
                    end else if (eff_wstrb[0]) begin
                        tpu_wr_en   <= 1'b1;
                        tpu_wr_sel  <= 2'd0;
                        tpu_wr_idx  <= eff_waddr[5:2];
                        tpu_wr_data <= eff_wdata;
                    end
                end else if (eff_waddr >= 12'h080 && eff_waddr <= 12'h0BC && eff_waddr[1:0] == 2'b00) begin
                    // Matrix B[0..15] (allowed while busy when Ping-Pong double_buf_en=1)
                    if (tpu_busy && !tpu_double_buf_en) begin
                        s_axil_bresp <= RESP_SLVERR;
                    end else if (eff_wstrb[0]) begin
                        tpu_wr_en   <= 1'b1;
                        tpu_wr_sel  <= 2'd1;
                        tpu_wr_idx  <= eff_waddr[5:2];
                        tpu_wr_data <= eff_wdata;
                    end
                end else if (eff_waddr >= 12'h0C0 && eff_waddr <= 12'h0CC && eff_waddr[1:0] == 2'b00) begin
                    // Bias[0..3] (full 32-bit with per-byte WSTRB masking)
                    if (tpu_busy && !tpu_double_buf_en) begin
                        s_axil_bresp <= RESP_SLVERR;
                    end else if (|eff_wstrb) begin
                        if (!eff_bias_bank) begin
                            bias_shadow0[bias_widx] <= bias_merged;
                        end else begin
                            bias_shadow1[bias_widx] <= bias_merged;
                        end
                        tpu_wr_en   <= 1'b1;
                        tpu_wr_sel  <= 2'd2;
                        tpu_wr_idx  <= {2'b00, bias_widx};
                        tpu_wr_data <= bias_merged;
                    end
                end else begin
                    s_axil_bresp <= RESP_SLVERR;
                end
            end
        end
    end

    // -------------------------------------------------------------------------
    // Read Channel (AR -> R)
    // -------------------------------------------------------------------------
    assign s_axil_arready = (!s_axil_rvalid);
    assign tpu_rd_idx     = s_axil_araddr[5:2];

    wire ar_fire = s_axil_arvalid && s_axil_arready;

    always @(posedge aclk or negedge aresetn) begin
        if (!aresetn) begin
            s_axil_rvalid <= 1'b0;
            s_axil_rdata  <= 32'd0;
            s_axil_rresp  <= RESP_OKAY;
        end else begin
            if (s_axil_rvalid && s_axil_rready) begin
                s_axil_rvalid <= 1'b0;
            end

            if (ar_fire) begin
                s_axil_rvalid <= 1'b1;
                s_axil_rresp  <= RESP_OKAY;

                if (s_axil_araddr == 12'h000) begin
                    s_axil_rdata <= {24'd0, tpu_shift_amt, 1'b0, tpu_double_buf_en, tpu_relu_en, 1'b0};
                end else if (s_axil_araddr == 12'h004) begin
                    s_axil_rdata <= {28'd0, tpu_wr_bank, tpu_active_bank, tpu_done, tpu_busy};
                end else if (s_axil_araddr == 12'h008) begin
                    s_axil_rdata <= tpu_cycle_count;
                end else if (s_axil_araddr == 12'h00C) begin
                    s_axil_rdata <= tpu_mac_ops_count;
                end else if (s_axil_araddr >= 12'h100 && s_axil_araddr <= 12'h13C && s_axil_araddr[1:0] == 2'b00) begin
                    s_axil_rdata <= tpu_rd_c_raw;
                end else if (s_axil_araddr >= 12'h140 && s_axil_araddr <= 12'h17C && s_axil_araddr[1:0] == 2'b00) begin
                    s_axil_rdata <= {{(32-DATA_WIDTH){tpu_rd_c_quant[DATA_WIDTH-1]}}, tpu_rd_c_quant};
                end else begin
                    s_axil_rdata <= 32'hDEAD_BEEF;
                    s_axil_rresp <= RESP_SLVERR;
                end
            end
        end
    end

endmodule
