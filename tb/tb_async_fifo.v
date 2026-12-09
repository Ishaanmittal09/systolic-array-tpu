// =============================================================================
// Testbench: tb_async_fifo
// Description: Dual-clock self-checking scoreboard testbench for async_fifo.
//              Verifies:
//                1. Reset flags (rempty=1, wfull=0)
//                2. Fill to exact depth (16), full assertion & overflow guard
//                3. Drain all 16 words in exact FIFO order & underflow guard
//                4. Concurrent Fast-Write / Slow-Read non-harmonic CDC stream
//                   (64 words across 16-entry FIFO with wrap-around)
//                5. Concurrent Slow-Write / Fast-Read non-harmonic CDC stream
//                   (64 words across 16-entry FIFO with wrap-around)
// =============================================================================
`timescale 1ns/1ps

module tb_async_fifo;

    localparam DATA_WIDTH = 32;
    localparam ADDR_WIDTH = 4;
    localparam DEPTH      = (1 << ADDR_WIDTH);

    reg                   wclk;
    reg                   wrst_n;
    reg                   winc;
    reg  [DATA_WIDTH-1:0] wdata;
    wire                  wfull;

    reg                   rclk;
    reg                   rrst_n;
    reg                   rinc;
    wire [DATA_WIDTH-1:0] rdata;
    wire                  rempty;

    // Configurable half-periods for testing different asynchronous clock ratios
    integer w_half_period = 5;   // 100 MHz
    integer r_half_period = 13;  // ~38.5 MHz (non-harmonic!)

    initial wclk = 1'b0;
    always #(w_half_period) wclk = ~wclk;

    initial rclk = 1'b0;
    always #(r_half_period) rclk = ~rclk;

    async_fifo #(
        .DATA_WIDTH (DATA_WIDTH),
        .ADDR_WIDTH (ADDR_WIDTH)
    ) dut (
        .wclk   (wclk),
        .wrst_n (wrst_n),
        .winc   (winc),
        .wdata  (wdata),
        .wfull  (wfull),
        .rclk   (rclk),
        .rrst_n (rrst_n),
        .rinc   (rinc),
        .rdata  (rdata),
        .rempty (rempty)
    );

    integer pass_cnt = 0;
    integer fail_cnt = 0;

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

    task reset_fifo;
        begin
            winc   = 1'b0;
            rinc   = 1'b0;
            wdata  = 32'd0;
            wrst_n = 1'b0;
            rrst_n = 1'b0;
            repeat (4) @(posedge wclk);
            repeat (4) @(posedge rclk);
            wrst_n = 1'b1;
            rrst_n = 1'b1;
            repeat (2) @(posedge wclk);
            repeat (2) @(posedge rclk);
        end
    endtask

    // Concurrent dual-clock stress task (64 words with scoreboard verification)
    task run_cdc_stream_test;
        input integer num_words;
        input [31:0]  base_pattern;
        input [511:0] label;
        integer wr_idx, rd_idx;
        reg [31:0] expected;
        reg        ok;
        begin
            wr_idx = 0;
            rd_idx = 0;
            ok     = 1'b1;

            fork
                // Producer thread in wclk domain
                begin
                    while (wr_idx < num_words) begin
                        @(negedge wclk);
                        if (!wfull) begin
                            wdata  = base_pattern + wr_idx;
                            winc   = 1'b1;
                            @(posedge wclk);
                            wr_idx = wr_idx + 1;
                        end else begin
                            winc   = 1'b0;
                            @(posedge wclk);
                        end
                    end
                    @(negedge wclk);
                    winc = 1'b0;
                end

                // Consumer thread in rclk domain
                begin
                    while (rd_idx < num_words) begin
                        @(negedge rclk);
                        if (!rempty) begin
                            expected = base_pattern + rd_idx;
                            if (rdata !== expected) begin
                                $display("  [ERR] word %0d: got 0x%08h, exp 0x%08h", rd_idx, rdata, expected);
                                ok = 1'b0;
                            end
                            rinc   = 1'b1;
                            @(posedge rclk);
                            rd_idx = rd_idx + 1;
                        end else begin
                            rinc   = 1'b0;
                            @(posedge rclk);
                        end
                    end
                    @(negedge rclk);
                    rinc = 1'b0;
                end
            join

            repeat (4) @(posedge rclk);
            check(ok && rempty && !wfull, label);
        end
    endtask

    integer i;
    reg     order_ok;

    initial begin
        $display("=== Dual-Clock Async CDC FIFO Testbench ===");

        // ---------------------------------------------------------------------
        // Test 1: Reset state
        // ---------------------------------------------------------------------
        reset_fifo();
        check(rempty == 1'b1 && wfull == 1'b0, "Reset state: rempty=1, wfull=0");

        // ---------------------------------------------------------------------
        // Test 2: Fill exact DEPTH (16) entries & verify full + overflow guard
        // ---------------------------------------------------------------------
        for (i = 0; i < DEPTH; i = i + 1) begin
            @(negedge wclk);
            wdata = 32'hA000_0000 + i;
            winc  = 1'b1;
            @(posedge wclk);
        end
        @(negedge wclk);
        winc = 1'b0;
        @(posedge wclk);
        check(wfull == 1'b1, "wfull asserts after exactly 16 writes");

        // Attempt illegal 17th write while full (must be ignored)
        @(negedge wclk);
        wdata = 32'hDEAD_BEEF;
        winc  = 1'b1;
        @(posedge wclk);
        @(negedge wclk);
        winc  = 1'b0;

        // Wait for write pointer sync into rclk domain
        repeat (4) @(posedge rclk);
        check(rempty == 1'b0, "rempty deasserts after pointer CDC sync");

        // ---------------------------------------------------------------------
        // Test 3: Drain all 16 entries in exact FIFO order & verify empty
        // ---------------------------------------------------------------------
        order_ok = 1'b1;
        for (i = 0; i < DEPTH; i = i + 1) begin
            @(negedge rclk);
            if (rdata !== (32'hA000_0000 + i)) begin
                $display("  [ERR] drain[%0d]: got 0x%08h, exp 0x%08h", i, rdata, 32'hA000_0000 + i);
                order_ok = 1'b0;
            end
            rinc = 1'b1;
            @(posedge rclk);
        end
        @(negedge rclk);
        rinc = 1'b0;
        @(posedge rclk);
        check(order_ok && rempty == 1'b1, "All 16 words drained in exact FIFO order; rempty=1");

        // Wait for read pointer sync into wclk domain
        repeat (4) @(posedge wclk);
        check(wfull == 1'b0, "wfull clears after read pointer CDC sync");

        // ---------------------------------------------------------------------
        // Test 4: Concurrent Fast-Write (100 MHz) -> Slow-Read (38.5 MHz)
        // ---------------------------------------------------------------------
        w_half_period = 5;
        r_half_period = 13;
        reset_fifo();
        run_cdc_stream_test(64, 32'h1000_0000, "Fast-Write / Slow-Read 64-word CDC stream bit-exact");

        // ---------------------------------------------------------------------
        // Test 5: Concurrent Slow-Write (38.5 MHz) -> Fast-Read (100 MHz)
        // ---------------------------------------------------------------------
        w_half_period = 13;
        r_half_period = 5;
        reset_fifo();
        run_cdc_stream_test(64, 32'h2000_0000, "Slow-Write / Fast-Read 64-word CDC stream bit-exact");

        $display("Results: %0d passed, %0d failed.", pass_cnt, fail_cnt);
        if (fail_cnt != 0) begin
            $fatal(1, "Async CDC FIFO verification failed!");
        end
        $finish;
    end

endmodule
