// =============================================================================
// Testbench: tb_tpu_dma
// Description: End-to-End Dual-Clock Verification of tpu_dma_engine connected
//              to tpu_cdc_top (4x4 INT8 Systolic Array Mini-TPU).
//              External SRAM model operates in bus_clk (100 MHz) while the
//              systolic compute core runs independently on tpu_clk (38.5 MHz).
//              Verifies:
//                1. Autonomous descriptor-driven GEMM (16 A + 16 B + 4 Bias ->
//                   16 INT32 raw + 16 INT8 quantized writeback)
//                2. 1-cycle dma_irq pulse, dma_done, and exact 68-beat counter
//                3. Multi-cycle memory read wait-states & write backpressure
//                   stalls with raw-only writeback (52-beat counter)
// =============================================================================
`timescale 1ns/1ps

module tb_tpu_dma;

    localparam N          = 4;
    localparam DATA_WIDTH = 8;
    localparam ACC_WIDTH  = 32;
    localparam ADDR_WIDTH = 16;

    reg                         bus_clk;
    reg                         bus_rst_n;
    reg                         tpu_clk;
    reg                         tpu_rst_n;

    // DMA descriptor controls
    reg                         dma_start;
    reg  [ADDR_WIDTH-1:0]       src_a_base;
    reg  [ADDR_WIDTH-1:0]       src_b_base;
    reg  [ADDR_WIDTH-1:0]       src_bias_base;
    reg  [ADDR_WIDTH-1:0]       dst_raw_base;
    reg  [ADDR_WIDTH-1:0]       dst_quant_base;
    reg                         cfg_relu_en;
    reg                         cfg_double_buf_en;
    reg  [3:0]                  cfg_shift_amt;
    reg                         cfg_store_quant;

    wire                        dma_busy;
    wire                        dma_done;
    wire                        dma_irq;
    wire [31:0]                 dma_beats_cnt;

    // External memory master wires
    wire                        mem_rd_req;
    wire [ADDR_WIDTH-1:0]       mem_rd_addr;
    reg                         mem_rd_valid;
    reg  signed [ACC_WIDTH-1:0] mem_rd_data;

    wire                        mem_wr_req;
    wire [ADDR_WIDTH-1:0]       mem_wr_addr;
    wire signed [ACC_WIDTH-1:0] mem_wr_data;
    reg                         mem_wr_ready;

    // DMA <-> tpu_cdc_top stream wires
    wire                        cmd_valid;
    wire                        cmd_ready;
    wire                        cmd_is_start;
    wire                        cmd_double_buf_en;
    wire                        cmd_relu_en;
    wire [3:0]                  cmd_shift_amt;
    wire [1:0]                  cmd_wr_sel;
    wire [3:0]                  cmd_wr_idx;
    wire signed [ACC_WIDTH-1:0] cmd_wr_data;

    wire                        res_valid;
    wire                        res_ready;
    wire signed [ACC_WIDTH-1:0] res_c_raw;
    wire signed [DATA_WIDTH-1:0] res_c_quant;
    wire                        tpu_busy_sync;

    // Behavioral external memory (1024 x 32-bit words) with configurable stalls
    reg signed [ACC_WIDTH-1:0] ext_mem [0:1023];
    integer                    rd_wait_cfg;
    integer                    rd_wait_cnt;
    reg                        wr_stall_en;
    reg [2:0]                  wr_stall_cnt;

    integer pass_cnt = 0;
    integer fail_cnt = 0;

    // -------------------------------------------------------------------------
    // DUT: DMA Engine + Dual-Clock CDC TPU
    // -------------------------------------------------------------------------
    tpu_dma_engine #(
        .N          (N),
        .DATA_WIDTH (DATA_WIDTH),
        .ACC_WIDTH  (ACC_WIDTH),
        .ADDR_WIDTH (ADDR_WIDTH)
    ) u_dma (
        .bus_clk           (bus_clk),
        .bus_rst_n         (bus_rst_n),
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
        .FIFO_ADDR_WIDTH (5)
    ) u_cdc_tpu (
        .bus_clk           (bus_clk),
        .bus_rst_n         (bus_rst_n),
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

    // Non-harmonic dual clocks: 100 MHz bus_clk vs 38.5 MHz tpu_clk
    initial bus_clk = 1'b0;
    always #5 bus_clk = ~bus_clk;

    initial tpu_clk = 1'b0;
    always #13 tpu_clk = ~tpu_clk;

    // -------------------------------------------------------------------------
    // External Memory Read/Write Responder (with optional wait-states & stalls)
    // -------------------------------------------------------------------------
    always @(posedge bus_clk or negedge bus_rst_n) begin
        if (!bus_rst_n) begin
            mem_rd_valid <= 1'b0;
            mem_rd_data  <= 32'sd0;
            rd_wait_cnt  <= 0;
            mem_wr_ready <= 1'b1;
            wr_stall_cnt <= 3'd0;
        end else begin
            // Read responder
            if (mem_rd_req && !mem_rd_valid) begin
                if (rd_wait_cnt >= rd_wait_cfg) begin
                    mem_rd_valid <= 1'b1;
                    mem_rd_data  <= ext_mem[mem_rd_addr[9:0]];
                    rd_wait_cnt  <= 0;
                end else begin
                    mem_rd_valid <= 1'b0;
                    rd_wait_cnt  <= rd_wait_cnt + 1;
                end
            end else begin
                mem_rd_valid <= 1'b0;
                rd_wait_cnt  <= 0;
            end

            // Write responder
            if (wr_stall_en) begin
                wr_stall_cnt <= wr_stall_cnt + 3'd1;
                mem_wr_ready <= (wr_stall_cnt[1:0] == 2'b00);
            end else begin
                mem_wr_ready <= 1'b1;
            end

            if (mem_wr_req && mem_wr_ready) begin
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

    integer i, timeout, irq_count;
    integer exp_raw, exp_quant;
    reg     all_ok;

    initial begin
        bus_rst_n         = 1'b0;
        tpu_rst_n         = 1'b0;
        dma_start         = 1'b0;
        src_a_base        = 16'd0;
        src_b_base        = 16'd0;
        src_bias_base     = 16'd0;
        dst_raw_base      = 16'd0;
        dst_quant_base    = 16'd0;
        cfg_relu_en       = 1'b0;
        cfg_double_buf_en = 1'b0;
        cfg_shift_amt     = 4'd0;
        cfg_store_quant   = 1'b0;
        rd_wait_cfg       = 0;
        wr_stall_en       = 1'b0;

        for (i = 0; i < 1024; i = i + 1) ext_mem[i] = 32'sd0;

        repeat (5) @(posedge tpu_clk);
        bus_rst_n = 1'b1;
        tpu_rst_n = 1'b1;
        repeat (3) @(posedge tpu_clk);

        $display("=== Autonomous Burst DMA + Dual-Clock CDC TPU Testbench ===");

        // ---------------------------------------------------------------------
        // Test 1: Full Dual-Writeback DMA GEMM (RAW + QUANT, 0 wait-states)
        //   A (0x000) = 2*I, B (0x020) = (i - 6) * 5, Bias (0x040) = [10, 0, -10, 20]
        //   relu_en=1, shift_amt=1 -> store RAW at 0x100 and QUANT at 0x120
        // ---------------------------------------------------------------------
        for (i = 0; i < 16; i = i + 1) begin
            ext_mem[16'h000 + i] = ((i / 4) == (i % 4)) ? 32'sd2 : 32'sd0;
            ext_mem[16'h020 + i] = (i - 6) * 5;
        end
        ext_mem[16'h040] =  32'sd10;
        ext_mem[16'h041] =  32'sd0;
        ext_mem[16'h042] = -32'sd10;
        ext_mem[16'h043] =  32'sd20;

        @(negedge bus_clk);
        src_a_base        = 16'h000;
        src_b_base        = 16'h020;
        src_bias_base     = 16'h040;
        dst_raw_base      = 16'h100;
        dst_quant_base    = 16'h120;
        cfg_relu_en       = 1'b1;
        cfg_double_buf_en = 1'b0;
        cfg_shift_amt     = 4'd1;
        cfg_store_quant   = 1'b1;
        dma_start         = 1'b1;
        @(posedge bus_clk);
        @(negedge bus_clk);
        dma_start         = 1'b0;

        irq_count = 0;
        timeout   = 0;
        while (!dma_done && timeout < 600) begin
            @(posedge bus_clk);
            if (dma_irq) irq_count = irq_count + 1;
            timeout = timeout + 1;
        end
        // Check one extra cycle to ensure dma_irq is strictly 1-cycle pulse
        @(posedge bus_clk);
        if (dma_irq) irq_count = irq_count + 1;

        check(dma_done == 1'b1 && dma_busy == 1'b0, "Test 1: DMA completes autonomously (done=1, busy=0)");
        check(irq_count == 1, "Test 1: dma_irq fires exact 1-cycle completion pulse");
        check(dma_beats_cnt == 32'd68, "Test 1: dma_beats_cnt == 68 (36 loads + 32 stores)");

        all_ok = 1'b1;
        for (i = 0; i < 16; i = i + 1) begin
            exp_raw = 2 * ((i - 6) * 5);
            case (i % 4)
                0: exp_quant = exp_raw + 10;
                1: exp_quant = exp_raw + 0;
                2: exp_quant = exp_raw - 10;
                3: exp_quant = exp_raw + 20;
            endcase
            if (exp_quant < 0) exp_quant = 0;
            exp_quant = exp_quant >>> 1;
            if (exp_quant > 127) exp_quant = 127;

            if (ext_mem[16'h100 + i] !== exp_raw || ext_mem[16'h120 + i] !== exp_quant) begin
                $display("  [ERR] T1 idx=%0d: raw=%0d (exp %0d), quant=%0d (exp %0d)",
                         i, ext_mem[16'h100 + i], exp_raw, ext_mem[16'h120 + i], exp_quant);
                all_ok = 1'b0;
            end
        end
        check(all_ok, "Test 1: All 16 RAW + 16 QUANT words in external SRAM bit-exact");

        // ---------------------------------------------------------------------
        // Test 2: Multi-Cycle Read Wait-States (3 cycles) + Write Backpressure
        //         + Raw-Only Writeback (cfg_store_quant=0, 52 beats)
        //   A (0x200) = 3*I, B (0x220) = all -7s -> C_raw = -21 stored at 0x300
        // ---------------------------------------------------------------------
        rd_wait_cfg = 3;
        wr_stall_en = 1'b1;
        for (i = 0; i < 16; i = i + 1) begin
            ext_mem[16'h200 + i] = ((i / 4) == (i % 4)) ? 32'sd3 : 32'sd0;
            ext_mem[16'h220 + i] = -32'sd7;
        end
        for (i = 0; i < 4; i = i + 1) ext_mem[16'h240 + i] = 32'sd0;

        @(negedge bus_clk);
        src_a_base        = 16'h200;
        src_b_base        = 16'h220;
        src_bias_base     = 16'h240;
        dst_raw_base      = 16'h300;
        dst_quant_base    = 16'h320;
        cfg_relu_en       = 1'b0;
        cfg_double_buf_en = 1'b1;
        cfg_shift_amt     = 4'd0;
        cfg_store_quant   = 1'b0;
        dma_start         = 1'b1;
        @(posedge bus_clk);
        @(negedge bus_clk);
        dma_start         = 1'b0;

        irq_count = 0;
        timeout   = 0;
        while (!dma_done && timeout < 1200) begin
            @(posedge bus_clk);
            if (dma_irq) irq_count = irq_count + 1;
            timeout = timeout + 1;
        end
        @(posedge bus_clk);
        if (dma_irq) irq_count = irq_count + 1;

        check(dma_done == 1'b1 && irq_count == 1, "Test 2: Stalled DMA finishes cleanly with 1-cycle IRQ");
        check(dma_beats_cnt == 32'd52, "Test 2: dma_beats_cnt == 52 (36 loads + 16 raw stores)");

        all_ok = 1'b1;
        for (i = 0; i < 16; i = i + 1) begin
            if (ext_mem[16'h300 + i] !== -32'sd21) begin
                $display("  [ERR] T2 idx=%0d: raw=%0d (exp -21)", i, ext_mem[16'h300 + i]);
                all_ok = 1'b0;
            end
        end
        check(all_ok, "Test 2: All 16 RAW results bit-exact under wait-states & backpressure");

        $display("Results: %0d passed, %0d failed.", pass_cnt, fail_cnt);
        if (fail_cnt != 0) begin
            $fatal(1, "DMA + Dual-Clock CDC TPU verification failed!");
        end
        $finish;
    end

endmodule
