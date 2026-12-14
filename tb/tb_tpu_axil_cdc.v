// =============================================================================
// Testbench: tb_tpu_axil_cdc
// Description: Full SoC Dual-Clock Verification for tpu_axil_cdc_top.
//              CPU interacts strictly over AMBA AXI4-Lite on aclk (100 MHz),
//              while the systolic array TPU computes on independent tpu_clk
//              (62.5 MHz, 16 ns period).
//              Verifies:
//                1. AXI4-Lite CSR programming + partial WSTRB byte-enable check
//                2. Autonomous DMA GEMM across dual-clock CDC (RAW + QUANT)
//                3. Busy-state SLVERR protection while DMA is active
//                4. DMA_STATUS polling, DMA_BEATS == 68, 1-cycle dma_irq
//                5. Unmapped address SLVERR + 0xDEADBEEF
// =============================================================================
`timescale 1ns/1ps

module tb_tpu_axil_cdc;

    localparam [1:0] RESP_OKAY   = 2'b00,
                     RESP_SLVERR = 2'b10;

    reg         aclk;
    reg         aresetn;
    reg         tpu_clk;
    reg         tpu_rst_n;

    reg  [11:0] awaddr;
    reg         awvalid;
    wire        awready;
    reg  [31:0] wdata;
    reg  [3:0]  wstrb;
    reg         wvalid;
    wire        wready;
    wire [1:0]  bresp;
    wire        bvalid;
    reg         bready;

    reg  [11:0] araddr;
    reg         arvalid;
    wire        arready;
    wire [31:0] rdata;
    wire [1:0]  rresp;
    wire        rvalid;
    reg         rready;

    wire        mem_rd_req;
    wire [15:0] mem_rd_addr;
    reg         mem_rd_valid;
    reg  signed [31:0] mem_rd_data;

    wire        mem_wr_req;
    wire [15:0] mem_wr_addr;
    wire signed [31:0] mem_wr_data;
    wire        dma_irq;

    reg signed [31:0] ext_mem [0:1023];

    integer pass_cnt = 0;
    integer fail_cnt = 0;

    tpu_axil_cdc_top #(
        .N               (4),
        .DATA_WIDTH      (8),
        .ACC_WIDTH       (32),
        .AXIL_ADDR_WIDTH (12),
        .MEM_ADDR_WIDTH  (16),
        .FIFO_ADDR_WIDTH (5)
    ) dut (
        .aclk           (aclk),
        .aresetn        (aresetn),
        .s_axil_awaddr  (awaddr),
        .s_axil_awvalid (awvalid),
        .s_axil_awready (awready),
        .s_axil_wdata   (wdata),
        .s_axil_wstrb   (wstrb),
        .s_axil_wvalid  (wvalid),
        .s_axil_wready  (wready),
        .s_axil_bresp   (bresp),
        .s_axil_bvalid  (bvalid),
        .s_axil_bready  (bready),
        .s_axil_araddr  (araddr),
        .s_axil_arvalid (arvalid),
        .s_axil_arready (arready),
        .s_axil_rdata   (rdata),
        .s_axil_rresp   (rresp),
        .s_axil_rvalid  (rvalid),
        .s_axil_rready  (rready),
        .mem_rd_req     (mem_rd_req),
        .mem_rd_addr    (mem_rd_addr),
        .mem_rd_valid   (mem_rd_valid),
        .mem_rd_data    (mem_rd_data),
        .mem_wr_req     (mem_wr_req),
        .mem_wr_addr    (mem_wr_addr),
        .mem_wr_data    (mem_wr_data),
        .mem_wr_ready   (1'b1),
        .dma_irq        (dma_irq),
        .tpu_clk        (tpu_clk),
        .tpu_rst_n      (tpu_rst_n)
    );

    // Independent non-harmonic clocks: 100 MHz aclk vs 62.5 MHz tpu_clk
    initial aclk = 1'b0;
    always #5 aclk = ~aclk;

    initial tpu_clk = 1'b0;
    always #8 tpu_clk = ~tpu_clk;

    // 1-cycle SRAM responder in aclk domain
    always @(posedge aclk or negedge aresetn) begin
        if (!aresetn) begin
            mem_rd_valid <= 1'b0;
            mem_rd_data  <= 32'sd0;
        end else begin
            mem_rd_valid <= mem_rd_req && !mem_rd_valid;
            if (mem_rd_req && !mem_rd_valid) begin
                mem_rd_data <= ext_mem[mem_rd_addr[9:0]];
            end
            if (mem_wr_req) begin
                ext_mem[mem_wr_addr[9:0]] <= mem_wr_data;
            end
        end
    end

    task check;
        input         cond;
        input [511:0] msg;
        begin
            if (cond) begin
                pass_cnt = pass_cnt + 1;
                $display("  [PASS] %0s", msg);
            end else begin
                fail_cnt = fail_cnt + 1;
                $display("  [FAIL] %0s (time=%0t)", msg, $time);
            end
        end
    endtask

    task axil_write;
        input  [11:0] addr;
        input  [31:0] data;
        input  [3:0]  strb;
        output [1:0]  resp_out;
        begin
            @(negedge aclk);
            awaddr  = addr;
            awvalid = 1'b1;
            wdata   = data;
            wstrb   = strb;
            wvalid  = 1'b1;
            bready  = 1'b1;
            @(posedge aclk);
            while (!(awready && wready)) @(posedge aclk);
            @(negedge aclk);
            awvalid = 1'b0;
            wvalid  = 1'b0;
            @(posedge aclk);
            while (!bvalid) @(posedge aclk);
            resp_out = bresp;
            @(negedge aclk);
            bready  = 1'b0;
        end
    endtask

    task axil_read;
        input  [11:0] addr;
        output [31:0] data_out;
        output [1:0]  resp_out;
        begin
            @(negedge aclk);
            araddr  = addr;
            arvalid = 1'b1;
            rready  = 1'b1;
            @(posedge aclk);
            while (!arready) @(posedge aclk);
            @(negedge aclk);
            arvalid = 1'b0;
            @(posedge aclk);
            while (!rvalid) @(posedge aclk);
            data_out = rdata;
            resp_out = rresp;
            @(negedge aclk);
            rready   = 1'b0;
        end
    endtask

    integer i, poll_cnt, irq_seen;
    reg [1:0]  resp;
    reg [31:0] rd_val;
    reg        all_ok;

    // Track dma_irq pulses asynchronously during AXI polling
    always @(posedge aclk or negedge aresetn) begin
        if (!aresetn) irq_seen <= 0;
        else if (dma_irq) irq_seen <= irq_seen + 1;
    end

    initial begin
        aresetn = 1'b0;
        tpu_rst_n = 1'b0;
        awaddr = 12'd0; awvalid = 1'b0;
        wdata = 32'd0; wstrb = 4'h0; wvalid = 1'b0; bready = 1'b0;
        araddr = 12'd0; arvalid = 1'b0; rready = 1'b0;
        for (i = 0; i < 1024; i = i + 1) ext_mem[i] = 32'sd0;

        repeat (5) @(posedge tpu_clk);
        aresetn   = 1'b1;
        tpu_rst_n = 1'b1;
        repeat (3) @(posedge tpu_clk);

        $display("=== Dual-Clock AXI4-Lite + DMA SoC Top Testbench (100 MHz <-> 62.5 MHz) ===");

        // Prepare external SRAM: A (0x010) = 4*I, B (0x030) = all 5s -> C_raw = 20
        // Bias (0x050) = +4 -> +24; relu_en=1, shift_amt=1 -> C_quant = 12
        for (i = 0; i < 16; i = i + 1) begin
            ext_mem[16'h010 + i] = ((i / 4) == (i % 4)) ? 32'sd4 : 32'sd0;
            ext_mem[16'h030 + i] = 32'sd5;
        end
        for (i = 0; i < 4; i = i + 1) ext_mem[16'h050 + i] = 32'sd4;

        // Program DMA base registers via AXI4-Lite (test partial WSTRB on SRC_A_BASE)
        axil_write(12'h010, 32'h0000_0010, 4'b0011, resp);
        axil_write(12'h010, 32'hDEAD_BEEF, 4'b1100, resp); // upper bytes ignored
        axil_read(12'h010, rd_val, resp);
        check(resp == RESP_OKAY && rd_val == 32'h0000_0010, "SRC_A_BASE honors WSTRB partial writes");

        axil_write(12'h014, 32'h0000_0030, 4'hF, resp);
        axil_write(12'h018, 32'h0000_0050, 4'hF, resp);
        axil_write(12'h01C, 32'h0000_0100, 4'hF, resp);
        axil_write(12'h020, 32'h0000_0120, 4'hF, resp);

        // Launch DMA: shift=1 (0x10), store_quant=1 (0x08), dbuf=1 (0x04), relu=1 (0x02), start=1 (0x01) = 0x1F
        axil_write(12'h000, 32'h0000_001F, 4'hF, resp);
        check(resp == RESP_OKAY, "DMA_CTRL launch write returns OKAY");

        // Immediately attempt descriptor overwrite while DMA is busy -> must return SLVERR
        @(posedge aclk);
        axil_write(12'h010, 32'h0000_03FF, 4'hF, resp);
        check(resp == RESP_SLVERR, "Descriptor write while DMA active returns SLVERR");

        // Poll DMA_STATUS until dma_done (bit 1) asserts
        poll_cnt = 0;
        rd_val   = 32'd0;
        while (!rd_val[1] && poll_cnt < 200) begin
            axil_read(12'h004, rd_val, resp);
            poll_cnt = poll_cnt + 1;
        end
        check(rd_val[1] == 1'b1 && rd_val[0] == 1'b0, "DMA_STATUS reports dma_done=1, dma_busy=0");

        axil_read(12'h008, rd_val, resp);
        check(rd_val == 32'd68 && irq_seen == 1, "DMA_BEATS == 68 and exact 1-cycle dma_irq observed");

        all_ok = 1'b1;
        for (i = 0; i < 16; i = i + 1) begin
            if (ext_mem[16'h100 + i] !== 32'sd20 || ext_mem[16'h120 + i] !== 32'sd12) begin
                $display("  [ERR] idx=%0d: raw=%0d (exp 20), quant=%0d (exp 12)",
                         i, ext_mem[16'h100 + i], ext_mem[16'h120 + i]);
                all_ok = 1'b0;
            end
        end
        check(all_ok, "All 16 RAW (20) + 16 QUANT (12) SRAM results bit-exact across dual clocks");

        // Unmapped register check
        axil_read(12'h3FC, rd_val, resp);
        check(resp == RESP_SLVERR && rd_val == 32'hDEAD_BEEF, "Unmapped read returns SLVERR + 0xDEADBEEF");

        $display("Results: %0d passed, %0d failed.", pass_cnt, fail_cnt);
        if (fail_cnt != 0) begin
            $fatal(1, "Dual-clock AXI4-Lite SoC verification failed!");
        end
        $finish;
    end

endmodule
