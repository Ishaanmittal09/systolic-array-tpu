// =============================================================================
// Testbench: tb_tpu_cdc
// Description: Dual-Clock End-to-End Verification Suite for tpu_cdc_top.
//              Drives independent non-harmonic clocks:
//                - bus_clk = 100.0 MHz (10 ns period)
//                - tpu_clk =  38.5 MHz (26 ns period)
//              Verifies:
//                1. Single signed GEMM + Bias + ReLU + INT8 quantization across
//                   Command & Result Async CDC FIFOs
//                2. Synchronized tpu_busy_sync reporting into bus_clk domain
//                3. Back-to-back Ping-Pong double-buffered tiles streamed
//                   continuously across CDC without waiting between tiles
//                4. Result FIFO backpressure (res_ready=0) without data loss
// =============================================================================
`timescale 1ns/1ps

module tb_tpu_cdc;

    localparam N          = 4;
    localparam DATA_WIDTH = 8;
    localparam ACC_WIDTH  = 32;

    reg                         bus_clk;
    reg                         bus_rst_n;
    reg                         tpu_clk;
    reg                         tpu_rst_n;

    reg                         cmd_valid;
    wire                        cmd_ready;
    reg                         cmd_is_start;
    reg                         cmd_double_buf_en;
    reg                         cmd_relu_en;
    reg  [3:0]                  cmd_shift_amt;
    reg  [1:0]                  cmd_wr_sel;
    reg  [3:0]                  cmd_wr_idx;
    reg  signed [ACC_WIDTH-1:0] cmd_wr_data;

    wire                        res_valid;
    reg                         res_ready;
    wire signed [ACC_WIDTH-1:0] res_c_raw;
    wire signed [DATA_WIDTH-1:0] res_c_quant;
    wire                        tpu_busy_sync;

    integer pass_cnt = 0;
    integer fail_cnt = 0;

    tpu_cdc_top #(
        .N               (N),
        .DATA_WIDTH      (DATA_WIDTH),
        .ACC_WIDTH       (ACC_WIDTH),
        .FIFO_ADDR_WIDTH (5)
    ) dut (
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

    // Push a scratchpad write command in bus_clk domain (honors cmd_ready)
    task send_write;
        input [1:0]                  sel;
        input [3:0]                  idx;
        input signed [ACC_WIDTH-1:0] data;
        begin
            @(negedge bus_clk);
            cmd_valid         = 1'b1;
            cmd_is_start      = 1'b0;
            cmd_double_buf_en = 1'b0;
            cmd_relu_en       = 1'b0;
            cmd_shift_amt     = 4'd0;
            cmd_wr_sel        = sel;
            cmd_wr_idx        = idx;
            cmd_wr_data       = data;
            @(posedge bus_clk);
            while (!cmd_ready) @(posedge bus_clk);
            @(negedge bus_clk);
            cmd_valid         = 1'b0;
        end
    endtask

    // Push an in-band START command in bus_clk domain
    task send_start;
        input       dbuf_en;
        input       relu;
        input [3:0] shift;
        begin
            @(negedge bus_clk);
            cmd_valid         = 1'b1;
            cmd_is_start      = 1'b1;
            cmd_double_buf_en = dbuf_en;
            cmd_relu_en       = relu;
            cmd_shift_amt     = shift;
            cmd_wr_sel        = 2'd0;
            cmd_wr_idx        = 4'd0;
            cmd_wr_data       = 32'sd0;
            @(posedge bus_clk);
            while (!cmd_ready) @(posedge bus_clk);
            @(negedge bus_clk);
            cmd_valid         = 1'b0;
        end
    endtask

    // Pop one result word in bus_clk domain
    task pop_result;
        output signed [ACC_WIDTH-1:0]  raw_out;
        output signed [DATA_WIDTH-1:0] quant_out;
        begin
            @(negedge bus_clk);
            res_ready = 1'b1;
            @(posedge bus_clk);
            while (!res_valid) @(posedge bus_clk);
            raw_out   = res_c_raw;
            quant_out = res_c_quant;
            @(negedge bus_clk);
            res_ready = 1'b0;
        end
    endtask

    integer i;
    reg signed [ACC_WIDTH-1:0]  got_raw;
    reg signed [DATA_WIDTH-1:0] got_quant;
    reg                         all_ok;
    reg                         saw_busy;

    initial begin
        bus_rst_n         = 1'b0;
        tpu_rst_n         = 1'b0;
        cmd_valid         = 1'b0;
        cmd_is_start      = 1'b0;
        cmd_double_buf_en = 1'b0;
        cmd_relu_en       = 1'b0;
        cmd_shift_amt     = 4'd0;
        cmd_wr_sel        = 2'd0;
        cmd_wr_idx        = 4'd0;
        cmd_wr_data       = 32'sd0;
        res_ready         = 1'b0;

        repeat (5) @(posedge tpu_clk);
        bus_rst_n = 1'b1;
        tpu_rst_n = 1'b1;
        repeat (3) @(posedge tpu_clk);

        $display("=== Dual-Clock CDC TPU Integration Testbench (100 MHz <-> 38.5 MHz) ===");

        // ---------------------------------------------------------------------
        // Test 1: End-to-End Signed GEMM Across Dual-Clock CDC FIFOs
        //   A = 2*I, B = all -10s -> C_raw = -20; Bias = +30 -> +10; ReLU=1, shift=0 -> +10
        // ---------------------------------------------------------------------
        for (i = 0; i < 16; i = i + 1) begin
            send_write(2'd0, i[3:0], ((i / 4) == (i % 4)) ? 32'sd2 : 32'sd0);
            send_write(2'd1, i[3:0], -32'sd10);
        end
        for (i = 0; i < 4; i = i + 1) begin
            send_write(2'd2, i[3:0], 32'sd30);
        end
        send_start(1'b0, 1'b1, 4'd0);

        // Observe tpu_busy_sync pulse in bus_clk domain
        saw_busy = 1'b0;
        for (i = 0; i < 60; i = i + 1) begin
            @(posedge bus_clk);
            if (tpu_busy_sync) saw_busy = 1'b1;
        end
        check(saw_busy, "tpu_busy_sync asserts in bus_clk domain during compute");

        all_ok = 1'b1;
        for (i = 0; i < 16; i = i + 1) begin
            pop_result(got_raw, got_quant);
            if (got_raw !== -32'sd20 || got_quant !== 8'sd10) begin
                $display("  [ERR] T1 idx=%0d: raw=%0d (exp -20), quant=%0d (exp 10)",
                         i, got_raw, got_quant);
                all_ok = 1'b0;
            end
        end
        check(all_ok, "Test 1: Dual-clock GEMM (16x INT32 + 16x INT8) bit-exact");

        // ---------------------------------------------------------------------
        // Test 2: Back-to-Back Ping-Pong Double-Buffered Tiles Across CDC
        //   Stream Tile A (3*I * 4 = 12, bias=0) + START(dbuf=1)
        //   IMMEDIATELY followed by Tile B (5*I * 6 = 30, bias=2 -> 32) + START(dbuf=1)
        //   without waiting between tiles!
        // ---------------------------------------------------------------------
        for (i = 0; i < 16; i = i + 1) begin
            send_write(2'd0, i[3:0], ((i / 4) == (i % 4)) ? 32'sd3 : 32'sd0);
            send_write(2'd1, i[3:0], 32'sd4);
        end
        for (i = 0; i < 4; i = i + 1) send_write(2'd2, i[3:0], 32'sd0);
        send_start(1'b1, 1'b0, 4'd0);

        // Blast Tile B immediately into Command FIFO while Tile A runs in tpu_clk!
        for (i = 0; i < 16; i = i + 1) begin
            send_write(2'd0, i[3:0], ((i / 4) == (i % 4)) ? 32'sd5 : 32'sd0);
            send_write(2'd1, i[3:0], 32'sd6);
        end
        for (i = 0; i < 4; i = i + 1) send_write(2'd2, i[3:0], 32'sd2);
        send_start(1'b1, 1'b0, 4'd0);

        // Drain Tile A (16 words) then Tile B (16 words) in strict FIFO order
        all_ok = 1'b1;
        for (i = 0; i < 16; i = i + 1) begin
            pop_result(got_raw, got_quant);
            if (got_raw !== 32'sd12 || got_quant !== 8'sd12) begin
                $display("  [ERR] T2-A idx=%0d: raw=%0d (exp 12), quant=%0d (exp 12)",
                         i, got_raw, got_quant);
                all_ok = 1'b0;
            end
        end
        check(all_ok, "Test 2a: Ping-Pong Tile A bit-exact across CDC (12/12)");

        all_ok = 1'b1;
        for (i = 0; i < 16; i = i + 1) begin
            pop_result(got_raw, got_quant);
            if (got_raw !== 32'sd30 || got_quant !== 8'sd32) begin
                $display("  [ERR] T2-B idx=%0d: raw=%0d (exp 30), quant=%0d (exp 32)",
                         i, got_raw, got_quant);
                all_ok = 1'b0;
            end
        end
        check(all_ok, "Test 2b: Ping-Pong Tile B bit-exact across CDC (30/32)");

        // ---------------------------------------------------------------------
        // Test 3: Result FIFO Backpressure (hold res_ready=0 through full compute)
        //   A = 4*I, B = all 7s -> C_raw = 28; Bias = 4 -> 32; shift=1 -> 16
        // ---------------------------------------------------------------------
        for (i = 0; i < 16; i = i + 1) begin
            send_write(2'd0, i[3:0], ((i / 4) == (i % 4)) ? 32'sd4 : 32'sd0);
            send_write(2'd1, i[3:0], 32'sd7);
        end
        for (i = 0; i < 4; i = i + 1) send_write(2'd2, i[3:0], 32'sd4);
        send_start(1'b0, 1'b1, 4'd1);

        // Stall consumer for 150 bus_clk cycles so Result FIFO holds the entire tile
        repeat (150) @(posedge bus_clk);
        check(res_valid == 1'b1 && tpu_busy_sync == 1'b0,
              "Result FIFO retains full tile under backpressure & busy clears");

        all_ok = 1'b1;
        for (i = 0; i < 16; i = i + 1) begin
            pop_result(got_raw, got_quant);
            if (got_raw !== 32'sd28 || got_quant !== 8'sd16) begin
                $display("  [ERR] T3 idx=%0d: raw=%0d (exp 28), quant=%0d (exp 16)",
                         i, got_raw, got_quant);
                all_ok = 1'b0;
            end
        end
        check(all_ok && !res_valid, "Test 3: All 16 backpressured results drained bit-exact; FIFO empty");

        $display("Results: %0d passed, %0d failed.", pass_cnt, fail_cnt);
        if (fail_cnt != 0) begin
            $fatal(1, "Dual-clock CDC TPU verification failed!");
        end
        $finish;
    end

endmodule
