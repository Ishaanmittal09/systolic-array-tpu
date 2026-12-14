// =============================================================================
// Module: tpu_axil_cdc_top
// Description: Complete Dual-Clock Mini-TPU SoC Top unifying:
//                - AMBA AXI4-Lite Control Plane Slave (aclk domain)
//                - Descriptor-Driven Burst DMA Engine (aclk domain)
//                - Dual-Clock Asynchronous CDC Bridge (aclk <-> tpu_clk)
//                - 4x4 INT8 Ping-Pong Systolic Array TPU (tpu_clk domain)
//
//              The AXI4-Lite wrapper and TPU compute core operate on completely
//              independent clocks (aclk vs tpu_clk).
//
// Register Map (32-bit word-aligned, byte address [11:0]):
//   0x000  DMA_CTRL       [R/W] bit[0]=start (W1P), bit[1]=relu_en,
//                               bit[2]=double_buf_en, bit[3]=store_quant,
//                               bits[7:4]=shift_amt
//   0x004  DMA_STATUS     [R]   bit[0]=dma_busy, bit[1]=dma_done,
//                               bit[2]=tpu_busy_sync
//   0x008  DMA_BEATS      [R]   32-bit DMA beat counter
//   0x010  SRC_A_BASE     [R/W] Matrix A word base address in external memory
//   0x014  SRC_B_BASE     [R/W] Matrix B word base address in external memory
//   0x018  SRC_BIAS_BASE  [R/W] Bias vector word base address in external memory
//   0x01C  DST_RAW_BASE   [R/W] Raw INT32 output destination base address
//   0x020  DST_QUANT_BASE [R/W] Quantized INT8 output destination base address
// =============================================================================
`timescale 1ns/1ps

module tpu_axil_cdc_top #(
    parameter N               = 4,
    parameter DATA_WIDTH      = 8,
    parameter ACC_WIDTH       = 32,
    parameter AXIL_ADDR_WIDTH = 12,
    parameter MEM_ADDR_WIDTH  = 16,
    parameter FIFO_ADDR_WIDTH = 5
) (
    // -------------------------------------------------------------------------
    // Host / Bus Clock Domain (aclk)
    // -------------------------------------------------------------------------
    input  wire                       aclk,
    input  wire                       aresetn,

    // AXI4-Lite Write Address Channel (AW)
    input  wire [AXIL_ADDR_WIDTH-1:0] s_axil_awaddr,
    input  wire                       s_axil_awvalid,
    output wire                       s_axil_awready,

    // AXI4-Lite Write Data Channel (W)
    input  wire [31:0]                s_axil_wdata,
    input  wire [3:0]                 s_axil_wstrb,
    input  wire                       s_axil_wvalid,
    output wire                       s_axil_wready,

    // AXI4-Lite Write Response Channel (B)
    output reg  [1:0]                 s_axil_bresp,
    output reg                        s_axil_bvalid,
    input  wire                       s_axil_bready,

    // AXI4-Lite Read Address Channel (AR)
    input  wire [AXIL_ADDR_WIDTH-1:0] s_axil_araddr,
    input  wire                       s_axil_arvalid,
    output wire                       s_axil_arready,

    // AXI4-Lite Read Data Channel (R)
    output reg  [31:0]                s_axil_rdata,
    output reg  [1:0]                 s_axil_rresp,
    output reg                        s_axil_rvalid,
    input  wire                       s_axil_rready,

    // DMA External Memory Master Interface (aclk domain)
    output wire                       mem_rd_req,
    output wire [MEM_ADDR_WIDTH-1:0]  mem_rd_addr,
    input  wire                       mem_rd_valid,
    input  wire signed [ACC_WIDTH-1:0] mem_rd_data,

    output wire                       mem_wr_req,
    output wire [MEM_ADDR_WIDTH-1:0]  mem_wr_addr,
    output wire signed [ACC_WIDTH-1:0] mem_wr_data,
    input  wire                       mem_wr_ready,

    // Completion interrupt pulse (aclk domain)
    output wire                       dma_irq,

    // -------------------------------------------------------------------------
    // Independent TPU Compute Clock Domain (tpu_clk)
    // -------------------------------------------------------------------------
    input  wire                       tpu_clk,
    input  wire                       tpu_rst_n
);
    localparam [1:0] RESP_OKAY   = 2'b00,
                     RESP_SLVERR = 2'b10;

    // -------------------------------------------------------------------------
    // CSR Registers (aclk domain)
    // -------------------------------------------------------------------------
    reg                      dma_start;
    reg                      cfg_relu_en;
    reg                      cfg_double_buf_en;
    reg                      cfg_store_quant;
    reg [3:0]                cfg_shift_amt;
    reg [MEM_ADDR_WIDTH-1:0] src_a_base;
    reg [MEM_ADDR_WIDTH-1:0] src_b_base;
    reg [MEM_ADDR_WIDTH-1:0] src_bias_base;
    reg [MEM_ADDR_WIDTH-1:0] dst_raw_base;
    reg [MEM_ADDR_WIDTH-1:0] dst_quant_base;

    wire        dma_busy;
    wire        dma_done;
    wire [31:0] dma_beats_cnt;
    wire        tpu_busy_sync;

    // -------------------------------------------------------------------------
    // Internal DMA <-> Dual-Clock CDC TPU Streams
    // -------------------------------------------------------------------------
    wire                         cmd_valid;
    wire                         cmd_ready;
    wire                         cmd_is_start;
    wire                         cmd_double_buf_en;
    wire                         cmd_relu_en;
    wire [3:0]                   cmd_shift_amt;
    wire [1:0]                   cmd_wr_sel;
    wire [3:0]                   cmd_wr_idx;
    wire signed [ACC_WIDTH-1:0]  cmd_wr_data;

    wire                         res_valid;
    wire                         res_ready;
    wire signed [ACC_WIDTH-1:0]  res_c_raw;
    wire signed [DATA_WIDTH-1:0] res_c_quant;

    tpu_dma_engine #(
        .N          (N),
        .DATA_WIDTH (DATA_WIDTH),
        .ACC_WIDTH  (ACC_WIDTH),
        .ADDR_WIDTH (MEM_ADDR_WIDTH)
    ) u_dma_engine (
        .bus_clk           (aclk),
        .bus_rst_n         (aresetn),
        .dma_start         (dma_start),
        .src_a_base        (src_a_base),
        .src_b_base        (src_b_base),
        .src_bias_base     (src_bias_base),
        .dst_raw_base      (dst_raw_base),
        .dst_quant_base    (dst_quant_base),
        .cfg_relu_en       (cfg_relu_en),
        .cfg_double_buf_en (cfg_double_buf_en),
        .cfg_shift_amt     (cfg_shift_amt),
        .cfg_store_quant   (cfg_store_quant),
        .dma_busy          (dma_busy),
        .dma_done          (dma_done),
        .dma_irq           (dma_irq),
        .dma_beats_cnt     (dma_beats_cnt),
        .mem_rd_req        (mem_rd_req),
        .mem_rd_addr       (mem_rd_addr),
        .mem_rd_valid      (mem_rd_valid),
        .mem_rd_data       (mem_rd_data),
        .mem_wr_req        (mem_wr_req),
        .mem_wr_addr       (mem_wr_addr),
        .mem_wr_data       (mem_wr_data),
        .mem_wr_ready      (mem_wr_ready),
        .cmd_valid         (cmd_valid),
        .cmd_ready         (cmd_ready),
        .cmd_is_start      (cmd_is_start),
        .cmd_double_buf_en (cmd_double_buf_en),
        .cmd_relu_en       (cmd_relu_en),
        .cmd_shift_amt     (cmd_shift_amt),
        .cmd_wr_sel        (cmd_wr_sel),
        .cmd_wr_idx        (cmd_wr_idx),
        .cmd_wr_data       (cmd_wr_data),
        .res_valid         (res_valid),
        .res_ready         (res_ready),
        .res_c_raw         (res_c_raw),
        .res_c_quant       (res_c_quant)
    );

    tpu_cdc_top #(
        .N               (N),
        .DATA_WIDTH      (DATA_WIDTH),
        .ACC_WIDTH       (ACC_WIDTH),
        .FIFO_ADDR_WIDTH (FIFO_ADDR_WIDTH)
    ) u_cdc_top (
        .bus_clk           (aclk),
        .bus_rst_n         (aresetn),
        .cmd_valid         (cmd_valid),
        .cmd_ready         (cmd_ready),
        .cmd_is_start      (cmd_is_start),
        .cmd_double_buf_en (cmd_double_buf_en),
        .cmd_relu_en       (cmd_relu_en),
        .cmd_shift_amt     (cmd_shift_amt),
        .cmd_wr_sel        (cmd_wr_sel),
        .cmd_wr_idx        (cmd_wr_idx),
        .cmd_wr_data       (cmd_wr_data),
        .res_valid         (res_valid),
        .res_ready         (res_ready),
        .res_c_raw         (res_c_raw),
        .res_c_quant       (res_c_quant),
        .tpu_busy_sync     (tpu_busy_sync),
        .tpu_clk           (tpu_clk),
        .tpu_rst_n         (tpu_rst_n)
    );

    // -------------------------------------------------------------------------
    // AXI4-Lite Write Channel (decoupled AW/W, WSTRB masking, busy SLVERR)
    // -------------------------------------------------------------------------
    reg                       aw_captured;
    reg [AXIL_ADDR_WIDTH-1:0] aw_addr_reg;
    reg                       w_captured;
    reg [31:0]                w_data_reg;
    reg [3:0]                 w_strb_reg;

    assign s_axil_awready = (!aw_captured) && (!s_axil_bvalid);
    assign s_axil_wready  = (!w_captured)  && (!s_axil_bvalid);

    wire aw_fire     = s_axil_awvalid && s_axil_awready;
    wire w_fire      = s_axil_wvalid  && s_axil_wready;
    wire write_ready = (aw_captured || aw_fire) && (w_captured || w_fire) && (!s_axil_bvalid);

    wire [AXIL_ADDR_WIDTH-1:0] eff_waddr = aw_captured ? aw_addr_reg : s_axil_awaddr;
    wire [31:0]                eff_wdata = w_captured  ? w_data_reg  : s_axil_wdata;
    wire [3:0]                 eff_wstrb = w_captured  ? w_strb_reg  : s_axil_wstrb;

    always @(posedge aclk or negedge aresetn) begin
        if (!aresetn) begin
            aw_captured       <= 1'b0;
            aw_addr_reg       <= {AXIL_ADDR_WIDTH{1'b0}};
            w_captured        <= 1'b0;
            w_data_reg        <= 32'd0;
            w_strb_reg        <= 4'h0;
            s_axil_bvalid     <= 1'b0;
            s_axil_bresp      <= RESP_OKAY;
            dma_start         <= 1'b0;
            cfg_relu_en       <= 1'b0;
            cfg_double_buf_en <= 1'b0;
            cfg_store_quant   <= 1'b0;
            cfg_shift_amt     <= 4'd0;
            src_a_base        <= {MEM_ADDR_WIDTH{1'b0}};
            src_b_base        <= {MEM_ADDR_WIDTH{1'b0}};
            src_bias_base     <= {MEM_ADDR_WIDTH{1'b0}};
            dst_raw_base      <= {MEM_ADDR_WIDTH{1'b0}};
            dst_quant_base    <= {MEM_ADDR_WIDTH{1'b0}};
        end else begin
            dma_start <= 1'b0;

            if (s_axil_bvalid && s_axil_bready) begin
                s_axil_bvalid <= 1'b0;
            end

            if (aw_fire && !write_ready) begin
                aw_captured <= 1'b1;
                aw_addr_reg <= s_axil_awaddr;
            end
            if (w_fire && !write_ready) begin
                w_captured <= 1'b1;
                w_data_reg <= s_axil_wdata;
                w_strb_reg <= s_axil_wstrb;
            end

            if (write_ready) begin
                aw_captured   <= 1'b0;
                w_captured    <= 1'b0;
                s_axil_bvalid <= 1'b1;
                s_axil_bresp  <= RESP_OKAY;

                if (dma_busy) begin
                    // Reject any CSR/descriptor modification while DMA is active
                    s_axil_bresp <= RESP_SLVERR;
                end else begin
                    case (eff_waddr)
                        12'h000: begin
                            if (eff_wstrb[0]) begin
                                dma_start         <= eff_wdata[0];
                                cfg_relu_en       <= eff_wdata[1];
                                cfg_double_buf_en <= eff_wdata[2];
                                cfg_store_quant   <= eff_wdata[3];
                                cfg_shift_amt     <= eff_wdata[7:4];
                            end
                        end
                        12'h010: begin
                            if (eff_wstrb[0]) src_a_base[7:0]   <= eff_wdata[7:0];
                            if (eff_wstrb[1]) src_a_base[15:8]  <= eff_wdata[15:8];
                        end
                        12'h014: begin
                            if (eff_wstrb[0]) src_b_base[7:0]   <= eff_wdata[7:0];
                            if (eff_wstrb[1]) src_b_base[15:8]  <= eff_wdata[15:8];
                        end
                        12'h018: begin
                            if (eff_wstrb[0]) src_bias_base[7:0]  <= eff_wdata[7:0];
                            if (eff_wstrb[1]) src_bias_base[15:8] <= eff_wdata[15:8];
                        end
                        12'h01C: begin
                            if (eff_wstrb[0]) dst_raw_base[7:0]   <= eff_wdata[7:0];
                            if (eff_wstrb[1]) dst_raw_base[15:8]  <= eff_wdata[15:8];
                        end
                        12'h020: begin
                            if (eff_wstrb[0]) dst_quant_base[7:0]  <= eff_wdata[7:0];
                            if (eff_wstrb[1]) dst_quant_base[15:8] <= eff_wdata[15:8];
                        end
                        default: begin
                            s_axil_bresp <= RESP_SLVERR;
                        end
                    endcase
                end
            end
        end
    end

    // -------------------------------------------------------------------------
    // AXI4-Lite Read Channel (AR -> R)
    // -------------------------------------------------------------------------
    assign s_axil_arready = (!s_axil_rvalid);
    wire ar_fire          = s_axil_arvalid && s_axil_arready;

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

                case (s_axil_araddr)
                    12'h000: s_axil_rdata <= {24'd0, cfg_shift_amt, cfg_store_quant, cfg_double_buf_en, cfg_relu_en, 1'b0};
                    12'h004: s_axil_rdata <= {29'd0, tpu_busy_sync, dma_done, dma_busy};
                    12'h008: s_axil_rdata <= dma_beats_cnt;
                    12'h010: s_axil_rdata <= {{(32-MEM_ADDR_WIDTH){1'b0}}, src_a_base};
                    12'h014: s_axil_rdata <= {{(32-MEM_ADDR_WIDTH){1'b0}}, src_b_base};
                    12'h018: s_axil_rdata <= {{(32-MEM_ADDR_WIDTH){1'b0}}, src_bias_base};
                    12'h01C: s_axil_rdata <= {{(32-MEM_ADDR_WIDTH){1'b0}}, dst_raw_base};
                    12'h020: s_axil_rdata <= {{(32-MEM_ADDR_WIDTH){1'b0}}, dst_quant_base};
                    default: begin
                        s_axil_rdata <= 32'hDEAD_BEEF;
                        s_axil_rresp <= RESP_SLVERR;
                    end
                endcase
            end
        end
    end

endmodule
