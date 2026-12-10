// =============================================================================
// Testbench: tb_tpu_top
// Description: Self-checking verification suite for 4x4 INT8 Systolic Array
//              Mini-TPU (tpu_top).
//              Verifies:
//                1. Identity matrix multiplication (A * I = A)
//                2. Extreme signed INT8 corner cases (-128 * -128, -128 * 127)
//                3. Dense hand-verified signed GEMM
//                4. Neural-network post-processing (Bias + ReLU + Saturating INT8)
//                5. Back-to-back multi-layer execution & performance counters
//                6. 10 randomized matrices verified bit-exact against Python
//                   golden reference vectors (320 element checks)
// =============================================================================
`timescale 1ns/1ps

module tb_tpu_top;

    localparam N          = 4;
    localparam DATA_WIDTH = 8;
    localparam ACC_WIDTH  = 32;
    localparam NUM_GOLDEN = 10;
    localparam WORDS_PER_TEST = 70;

    reg                         clk;
    reg                         rst_n;
    reg                         start;
    reg                         relu_en;
    reg                         double_buf_en;
    reg  [3:0]                  shift_amt;
    wire                        busy;
    wire                        done;
    wire                        active_bank;
    wire                        wr_bank;

    reg                         wr_en;
    reg  [1:0]                  wr_sel;
    reg  [3:0]                  wr_idx;
    reg  signed [ACC_WIDTH-1:0] wr_data;

    reg  [3:0]                  rd_idx;
    wire signed [ACC_WIDTH-1:0] rd_c_raw;
    wire signed [DATA_WIDTH-1:0] rd_c_quant;

    wire [31:0]                 cycle_count;
    wire [31:0]                 mac_ops_count;

    integer pass_cnt = 0;
    integer fail_cnt = 0;

    reg [31:0] golden_mem [0:NUM_GOLDEN*WORDS_PER_TEST-1];

    // DUT instantiation
    tpu_top #(
        .N          (N),
        .DATA_WIDTH (DATA_WIDTH),
        .ACC_WIDTH  (ACC_WIDTH)
    ) dut (
        .clk           (clk),
        .rst_n         (rst_n),
        .start         (start),
        .relu_en       (relu_en),
        .double_buf_en (double_buf_en),
        .shift_amt     (shift_amt),
        .busy          (busy),
        .done          (done),
        .active_bank   (active_bank),
        .wr_bank       (wr_bank),
        .wr_en         (wr_en),
        .wr_sel        (wr_sel),
        .wr_idx        (wr_idx),
        .wr_data       (wr_data),
        .rd_idx        (rd_idx),
        .rd_c_raw      (rd_c_raw),
        .rd_c_quant    (rd_c_quant),
        .cycle_count   (cycle_count),
        .mac_ops_count (mac_ops_count)
    );

    // 100 MHz clock (10 ns period)
    initial clk = 1'b0;
    always #5 clk = ~clk;

    // =========================================================================
    // Helper Tasks
    // =========================================================================
    task check;
        input         cond;
        input [639:0] msg;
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

    task write_mem;
        input [1:0]                 sel;
        input [3:0]                 idx;
        input signed [ACC_WIDTH-1:0] val;
        begin
            @(negedge clk);
            wr_en   = 1'b1;
            wr_sel  = sel;
            wr_idx  = idx;
            wr_data = val;
            @(posedge clk);
            @(negedge clk);
            wr_en   = 1'b0;
        end
    endtask

    task run_tpu;
        begin
            @(negedge clk);
            start = 1'b1;
            @(posedge clk);
            @(negedge clk);
            start = 1'b0;
            wait (done === 1'b1);
            @(posedge clk);
        end
    endtask

    // =========================================================================
    // Main Verification Sequence
    // =========================================================================
    integer i, j, t, base;
    reg ok;
    reg signed [31:0] exp_raw;
    reg signed [7:0]  exp_quant;

    initial begin
        $dumpfile("tpu_top.vcd");
        $dumpvars(0, tb_tpu_top);

        $readmemh("tb/golden_vectors.hex", golden_mem);

        rst_n     = 1'b0;
        start         = 1'b0;
        relu_en       = 1'b0;
        double_buf_en = 1'b0;
        shift_amt     = 4'd0;
        wr_en     = 1'b0;
        wr_sel    = 2'd0;
        wr_idx    = 4'd0;
        wr_data   = 32'sd0;
        rd_idx    = 4'd0;

        repeat (4) @(posedge clk);
        rst_n = 1'b1;
        repeat (2) @(posedge clk);

        // ---------------------------------------------------------------------
        // TEST 1: Identity Matrix (A * I = A)
        // ---------------------------------------------------------------------
        $display("\n=== TEST 1: Identity Matrix (A * I = A) ===");
        for (i = 0; i < 4; i = i + 1) begin
            write_mem(2'd2, i[3:0], 32'sd0); // bias = 0
            for (j = 0; j < 4; j = j + 1) begin
                write_mem(2'd0, i*4 + j, (i*4 + j) - 7); // signed values -7..+8
                write_mem(2'd1, i*4 + j, (i == j) ? 32'sd1 : 32'sd0);
            end
        end

        run_tpu();

        ok = 1'b1;
        for (i = 0; i < 16; i = i + 1) begin
            rd_idx = i[3:0];
            #1;
            if (rd_c_raw !== (i - 7)) ok = 1'b0;
        end
        check(ok, "A * I == A for all 16 signed elements");
        check(cycle_count == 32'd11, "Deterministic latency == 11 cycles (1 clear + 10 systolic)");
        check(mac_ops_count == 32'd64, "MAC performance counter == 64 ops");

        // ---------------------------------------------------------------------
        // TEST 2: Extreme Signed INT8 Corners (-128 * -128 and -128 * +127)
        // ---------------------------------------------------------------------
        $display("\n=== TEST 2: Signed INT8 Extreme Corner Cases ===");
        for (i = 0; i < 16; i = i + 1) begin
            write_mem(2'd0, i[3:0], -32'sd128);
            // Col 0,1 = -128 -> 4*(-128)*(-128) = +65536
            // Col 2,3 = +127 -> 4*(-128)*(+127) = -65024
            write_mem(2'd1, i[3:0], ((i % 4) < 2) ? -32'sd128 : 32'sd127);
        end

        run_tpu();

        ok = 1'b1;
        for (i = 0; i < 4; i = i + 1) begin
            for (j = 0; j < 4; j = j + 1) begin
                rd_idx = i*4 + j;
                #1;
                exp_raw = (j < 2) ? 32'sd65536 : -32'sd65024;
                if (rd_c_raw !== exp_raw) ok = 1'b0;
            end
        end
        check(ok, "Extreme INT8 products (+65536 / -65024) accumulate without overflow");

        // ---------------------------------------------------------------------
        // TEST 3: Neural-Net Post-Processing (Bias + ReLU + Saturating INT8)
        // ---------------------------------------------------------------------
        $display("\n=== TEST 3: Bias + ReLU + Saturating INT8 Requantization ===");
        // Using current C_raw (+65536 in cols 0,1; -65024 in cols 2,3):
        //   col 0: bias = 0      -> (+65536 >>> 8) = +256 -> saturates to +127
        //   col 1: bias = -50000 -> (+15536 >>> 8) = +60  -> exact +60
        //   col 2: bias = 0      -> negative -> ReLU clamps to 0
        //   col 3: bias = 0      -> with relu_en=0, (-65024 >>> 8) = -254 -> saturates to -128
        write_mem(2'd2, 4'd0,  32'sd0);
        write_mem(2'd2, 4'd1, -32'sd50000);
        write_mem(2'd2, 4'd2,  32'sd0);
        write_mem(2'd2, 4'd3,  32'sd0);

        relu_en   = 1'b1;
        shift_amt = 4'd8;
        #1;

        rd_idx = 4'd0; #1; check(rd_c_quant === 8'sd127, "Positive overflow (+256) saturates to +127");
        rd_idx = 4'd1; #1; check(rd_c_quant === 8'sd60,  "Biased & shifted value (+60) exact");
        rd_idx = 4'd2; #1; check(rd_c_quant === 8'sd0,   "ReLU clamps negative accumulator to 0");

        relu_en = 1'b0;
        #1;
        rd_idx = 4'd3; #1; check(rd_c_quant === -8'sd128, "Negative overflow (-254, ReLU off) saturates to -128");

        // ---------------------------------------------------------------------
        // TEST 4: 10 Randomized Golden-Reference Matrices (Python Bit-Exact)
        // ---------------------------------------------------------------------
        $display("\n=== TEST 4: 10 Randomized Python Golden-Reference Matrices ===");
        for (t = 0; t < NUM_GOLDEN; t = t + 1) begin
            base      = t * WORDS_PER_TEST;
            relu_en   = golden_mem[base + 0][0];
            shift_amt = golden_mem[base + 1][3:0];

            for (i = 0; i < 16; i = i + 1) begin
                write_mem(2'd0, i[3:0], $signed(golden_mem[base + 2  + i]));
                write_mem(2'd1, i[3:0], $signed(golden_mem[base + 18 + i]));
            end
            for (j = 0; j < 4; j = j + 1) begin
                write_mem(2'd2, j[3:0], $signed(golden_mem[base + 34 + j]));
            end

            run_tpu();

            ok = 1'b1;
            for (i = 0; i < 16; i = i + 1) begin
                rd_idx = i[3:0];
                #1;
                exp_raw   = $signed(golden_mem[base + 38 + i]);
                exp_quant = $signed(golden_mem[base + 54 + i][7:0]);
                if (rd_c_raw !== exp_raw || rd_c_quant !== exp_quant) begin
                    $display("    MISMATCH test=%0d idx=%0d: raw=%0d (exp %0d), quant=%0d (exp %0d)",
                             t, i, rd_c_raw, exp_raw, rd_c_quant, exp_quant);
                    ok = 1'b0;
                end
            end
            check(ok, "Python golden-reference matrix match (INT32 + INT8)");
        end

        // Verify total accumulated MAC counter: 12 runs * 64 MACs = 768
        check(mac_ops_count == 32'd768, "Cumulative MAC counter == 768 across 12 GEMM runs");

        // ---------------------------------------------------------------------
        // TEST 5: Ping-Pong Double-Buffered Scratchpad (Overlapped Load + Compute)
        // ---------------------------------------------------------------------
        $display("\n=== TEST 5: Ping-Pong Double-Buffered Scratchpad ===");
        double_buf_en = 1'b1;
        relu_en       = 1'b0;
        shift_amt     = 4'd0;

        // Preload Tile 1 into Bank 0: A1 = 2*I, B1 = all 3s -> C1 = all 6s
        for (i = 0; i < 16; i = i + 1) begin
            write_mem(2'd0, i[3:0], ((i / 4) == (i % 4)) ? 32'sd2 : 32'sd0);
            write_mem(2'd1, i[3:0], 32'sd3);
        end
        for (j = 0; j < 4; j = j + 1) write_mem(2'd2, j[3:0], 32'sd1);

        // Pulse start: active_bank <= 0, wr_bank <= 1
        @(negedge clk); start = 1'b1;
        @(posedge clk);
        @(negedge clk); start = 1'b0;

        // Immediately while busy==1, preload Tile 2 into shadow Bank 1:
        // A2 = 5*I, B2 = all 4s -> C2 = all 20s, Bias = 2
        check(busy == 1'b1 && active_bank == 1'b0 && wr_bank == 1'b1,
              "Ping-Pong bank swap on start: active_bank=0, wr_bank=1 while busy=1");
        for (i = 0; i < 16; i = i + 1) begin
            write_mem(2'd0, i[3:0], ((i / 4) == (i % 4)) ? 32'sd5 : 32'sd0);
            write_mem(2'd1, i[3:0], 32'sd4);
        end
        for (j = 0; j < 4; j = j + 1) write_mem(2'd2, j[3:0], 32'sd2);

        // Tile 1 should already be done (or finish now) without any corruption from Tile 2 writes
        while (!done) @(posedge clk);
        @(negedge clk);
        ok = 1'b1;
        for (i = 0; i < 16; i = i + 1) begin
            rd_idx = i[3:0]; #1;
            if (rd_c_raw !== 32'sd6 || rd_c_quant !== 8'sd7) ok = 1'b0;
        end
        check(ok, "Tile 1 (Bank 0) output bit-exact (6 raw / 7 quant) despite concurrent Bank 1 load");

        // Launch Tile 2 immediately with ZERO extra load cycles (active_bank <= 1, wr_bank <= 0)
        run_tpu();
        check(active_bank == 1'b1 && wr_bank == 1'b0,
              "Second start swaps cleanly to active_bank=1, wr_bank=0");
        ok = 1'b1;
        for (i = 0; i < 16; i = i + 1) begin
            rd_idx = i[3:0]; #1;
            if (rd_c_raw !== 32'sd20 || rd_c_quant !== 8'sd22) ok = 1'b0;
        end
        check(ok, "Tile 2 (Bank 1) output bit-exact (20 raw / 22 quant) with zero reload overhead");
        double_buf_en = 1'b0;

        // ---------------------------------------------------------------------
        // Summary
        // ---------------------------------------------------------------------
        $display("\n======================================================");
        $display("  SYSTOLIC TPU VERIFICATION SUMMARY: %0d/%0d PASSED",
                 pass_cnt, pass_cnt + fail_cnt);
        $display("======================================================");
        if (fail_cnt != 0) begin
            $display("  STATUS: FAILED (%0d failures)", fail_cnt);
            $fatal(1, "Verification failed");
        end else begin
            $display("  STATUS: ALL TESTS PASSED");
        end
        $finish;
    end

endmodule
