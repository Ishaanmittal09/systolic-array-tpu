// =============================================================================
// Testbench: tb_tpu_axil
// Description: Self-checking AMBA AXI4-Lite verification suite for
//              tpu_axil_wrapper.
//              Verifies:
//                1. Simultaneous AW+W writes & BREADY backpressure
//                2. Decoupled AW-before-W and W-before-AW handshakes
//                3. Full 4x4 signed GEMM + Bias + ReLU + INT8 quantization
//                   driven exclusively over AXI4-Lite registers
//                4. RREADY backpressure & hardware perf counters (CYCLE/MAC)
//                5. SLVERR (2'b10) responses on unmapped read/write addresses
// =============================================================================
`timescale 1ns/1ps

module tb_tpu_axil;

    localparam [1:0] RESP_OKAY   = 2'b00,
                     RESP_SLVERR = 2'b10;

    reg         aclk;
    reg         aresetn;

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

    integer pass_cnt = 0;
    integer fail_cnt = 0;

    tpu_axil_wrapper #(
        .N          (4),
        .DATA_WIDTH (8),
        .ACC_WIDTH  (32),
        .ADDR_WIDTH (12)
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
        .s_axil_rready  (rready)
    );

    initial aclk = 1'b0;
    always #5 aclk = ~aclk;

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

    // Standard simultaneous AW+W write with optional BREADY backpressure cycles
    task axil_write;
        input  [11:0] addr;
        input  [31:0] data;
        input  integer b_stall_cycles;
        output [1:0]  resp_out;
        integer k;
        begin
            @(negedge aclk);
            awaddr  = addr;
            awvalid = 1'b1;
            wdata   = data;
            wstrb   = 4'hF;
            wvalid  = 1'b1;
            bready  = (b_stall_cycles == 0);

            @(posedge aclk);
            while (!(awready && wready)) @(posedge aclk);

            @(negedge aclk);
            awvalid = 1'b0;
            wvalid  = 1'b0;

            // Optional BREADY backpressure
            if (b_stall_cycles > 0) begin
                for (k = 0; k < b_stall_cycles; k = k + 1) begin
                    @(posedge aclk);
                end
                @(negedge aclk);
                bready = 1'b1;
            end

            @(posedge aclk);
            while (!bvalid) @(posedge aclk);
            resp_out = bresp;

            @(negedge aclk);
            bready = 1'b0;
        end
    endtask

    // Simultaneous AW+W write with explicit 4-bit WSTRB byte enables
    task axil_write_strb;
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
            bready = 1'b0;
        end
    endtask

    // Decoupled write: AW arrives 2 cycles before W
    task axil_write_aw_first;
        input  [11:0] addr;
        input  [31:0] data;
        output [1:0]  resp_out;
        begin
            @(negedge aclk);
            awaddr  = addr;
            awvalid = 1'b1;
            wvalid  = 1'b0;
            bready  = 1'b1;
            @(posedge aclk);
            while (!awready) @(posedge aclk);
            @(negedge aclk);
            awvalid = 1'b0;

            // Wait 2 cycles before presenting WDATA
            @(posedge aclk);
            @(posedge aclk);

            @(negedge aclk);
            wdata  = data;
            wstrb  = 4'hF;
            wvalid = 1'b1;
            @(posedge aclk);
            while (!wready) @(posedge aclk);
            @(negedge aclk);
            wvalid = 1'b0;

            @(posedge aclk);
            while (!bvalid) @(posedge aclk);
            resp_out = bresp;

            @(negedge aclk);
            bready = 1'b0;
        end
    endtask

    // Decoupled write: W arrives 2 cycles before AW
    task axil_write_w_first;
        input  [11:0] addr;
        input  [31:0] data;
        output [1:0]  resp_out;
        begin
            @(negedge aclk);
            awvalid = 1'b0;
            wdata   = data;
            wstrb   = 4'hF;
            wvalid  = 1'b1;
            bready  = 1'b1;
            @(posedge aclk);
            while (!wready) @(posedge aclk);
            @(negedge aclk);
            wvalid = 1'b0;

            // Wait 2 cycles before presenting AWADDR
            @(posedge aclk);
            @(posedge aclk);

            @(negedge aclk);
            awaddr  = addr;
            awvalid = 1'b1;
            @(posedge aclk);
            while (!awready) @(posedge aclk);
            @(negedge aclk);
            awvalid = 1'b0;

            @(posedge aclk);
            while (!bvalid) @(posedge aclk);
            resp_out = bresp;

            @(negedge aclk);
            bready = 1'b0;
        end
    endtask

    // AXI4-Lite read with optional RREADY backpressure cycles
    task axil_read;
        input  [11:0]  addr;
        input  integer r_stall_cycles;
        output [31:0]  data_out;
        output [1:0]   resp_out;
        integer k;
        begin
            @(negedge aclk);
            araddr  = addr;
            arvalid = 1'b1;
            rready  = (r_stall_cycles == 0);

            @(posedge aclk);
            while (!arready) @(posedge aclk);
            @(negedge aclk);
            arvalid = 1'b0;

            if (r_stall_cycles > 0) begin
                for (k = 0; k < r_stall_cycles; k = k + 1) begin
                    @(posedge aclk);
                end
                @(negedge aclk);
                rready = 1'b1;
            end

            @(posedge aclk);
            while (!rvalid) @(posedge aclk);
            data_out = rdata;
            resp_out = rresp;

            @(negedge aclk);
            rready = 1'b0;
        end
    endtask

    reg [1:0]  resp;
    reg [31:0] rd_val;
    integer    i, poll_cnt;
    reg signed [31:0] exp_raw;
    reg signed [31:0] exp_quant;
    reg        all_match;

    initial begin
        aresetn = 1'b0;
        awaddr  = 12'd0;
        awvalid = 1'b0;
        wdata   = 32'd0;
        wstrb   = 4'h0;
        wvalid  = 1'b0;
        bready  = 1'b0;
        araddr  = 12'd0;
        arvalid = 1'b0;
        rready  = 1'b0;

        repeat (4) @(posedge aclk);
        aresetn = 1'b1;
        repeat (2) @(posedge aclk);

        $display("=== AXI4-Lite TPU Wrapper Testbench ===");

        // ---------------------------------------------------------------------
        // Test 1: Load Matrix A (diag=2, off-diag=0 -> 2*I) using mixed
        //         simultaneous, AW-first, W-first, and BREADY-stalled writes
        // ---------------------------------------------------------------------
        for (i = 0; i < 16; i = i + 1) begin
            if (i == 0) begin
                axil_write_aw_first(12'h040 + (i * 4), 32'sd2, resp);
                check(resp == RESP_OKAY, "Decoupled AW-before-W write returns OKAY");
            end else if (i == 5) begin
                axil_write_w_first(12'h040 + (i * 4), 32'sd2, resp);
                check(resp == RESP_OKAY, "Decoupled W-before-AW write returns OKAY");
            end else if (i == 10 || i == 15) begin
                axil_write(12'h040 + (i * 4), 32'sd2, 2, resp);
                if (i == 10) check(resp == RESP_OKAY, "BREADY backpressure write returns OKAY");
            end else begin
                axil_write(12'h040 + (i * 4), 32'sd0, 0, resp);
            end
        end

        // Load Matrix B with signed values: B[i] = (i - 6) * 10
        // So C_raw = (2*I)*B = 2 * B
        for (i = 0; i < 16; i = i + 1) begin
            axil_write(12'h080 + (i * 4), (i - 6) * 10, 0, resp);
        end

        // Load per-column Bias: [10, 0, -20, 40]
        axil_write(12'h0C0,  32'sd10, 0, resp);
        axil_write(12'h0C4,  32'sd0,  0, resp);
        axil_write(12'h0C8, -32'sd20, 0, resp);
        axil_write(12'h0CC,  32'sd40, 0, resp);

        // Start TPU with relu_en=1 (bit 1), shift_amt=1 (bits[7:4]), start=1 (bit 0)
        // CTRL = (1 << 4) | (1 << 1) | 1 = 0x13
        axil_write(12'h000, 32'h0000_0013, 0, resp);
        check(resp == RESP_OKAY, "CTRL write (start + relu_en + shift=1) returns OKAY");

        // Poll STATUS register until done (bit 1) asserts
        poll_cnt = 0;
        rd_val   = 32'd0;
        while (!rd_val[1] && poll_cnt < 50) begin
            axil_read(12'h004, 0, rd_val, resp);
            poll_cnt = poll_cnt + 1;
        end
        check(rd_val[1] == 1'b1 && rd_val[0] == 1'b0, "STATUS reports done=1, busy=0");

        // ---------------------------------------------------------------------
        // Test 2: Verify all 16 C_RAW and C_QUANT outputs (with RREADY stall)
        // ---------------------------------------------------------------------
        all_match = 1'b1;
        for (i = 0; i < 16; i = i + 1) begin
            exp_raw = 2 * ((i - 6) * 10);
            axil_read(12'h100 + (i * 4), (i == 0) ? 2 : 0, rd_val, resp);
            if ($signed(rd_val) !== exp_raw || resp !== RESP_OKAY) begin
                $display("  [ERR] C_RAW[%0d]: got %0d, exp %0d", i, $signed(rd_val), exp_raw);
                all_match = 1'b0;
            end

            // Compute expected biased + ReLU + shift-by-1 + INT8 saturate
            case (i % 4)
                0: exp_quant = exp_raw + 10;
                1: exp_quant = exp_raw + 0;
                2: exp_quant = exp_raw - 20;
                3: exp_quant = exp_raw + 40;
            endcase
            if (exp_quant < 0) exp_quant = 0;
            exp_quant = exp_quant >>> 1;
            if (exp_quant > 127) exp_quant = 127;

            axil_read(12'h140 + (i * 4), 0, rd_val, resp);
            if ($signed(rd_val) !== exp_quant || resp !== RESP_OKAY) begin
                $display("  [ERR] C_QUANT[%0d]: got %0d, exp %0d", i, $signed(rd_val), exp_quant);
                all_match = 1'b0;
            end
        end
        check(all_match, "All 16 C_RAW and 16 C_QUANT outputs match bit-exact (incl. RREADY stall)");

        // ---------------------------------------------------------------------
        // Test 3: Hardware Performance Counters over AXI4-Lite
        // ---------------------------------------------------------------------
        axil_read(12'h008, 0, rd_val, resp);
        check(rd_val == 32'd11 && resp == RESP_OKAY, "CYCLE_CNT == 11 cycles");

        axil_read(12'h00C, 0, rd_val, resp);
        check(rd_val == 32'd64 && resp == RESP_OKAY, "MAC_CNT == 64 MAC ops");

        // ---------------------------------------------------------------------
        // Test 4: Error Handling (SLVERR on invalid/unmapped addresses)
        // ---------------------------------------------------------------------
        axil_write(12'h3FC, 32'h1234_5678, 0, resp);
        check(resp == RESP_SLVERR, "Unmapped write returns SLVERR (2'b10)");

        axil_read(12'h3FC, 0, rd_val, resp);
        check(resp == RESP_SLVERR && rd_val == 32'hDEAD_BEEF, "Unmapped read returns SLVERR + 0xDEADBEEF");

        // ---------------------------------------------------------------------
        // Test 5: WSTRB Partial Byte-Enable Support on CTRL and 32-bit BIAS
        // ---------------------------------------------------------------------
        // Writing CTRL with wstrb=4'b1110 must NOT overwrite byte 0 (relu_en/shift_amt/start)
        axil_write_strb(12'h000, 32'hFFFF_FF01, 4'b1110, resp);
        axil_read(12'h000, 0, rd_val, resp);
        check(resp == RESP_OKAY && rd_val == 32'h0000_0012, "CTRL wstrb=4'b1110 preserves byte 0 and does not start");

        // Partial byte-enable update to BIAS[0]: currently 10 (0x0000_000A)
        // Update byte 0 to 0x14 (+20) while leaving upper bytes untouched (0x000000)
        axil_write_strb(12'h0C0, 32'hDEAD_BE14, 4'b0001, resp);
        check(resp == RESP_OKAY, "BIAS[0] partial wstrb=4'b0001 write returns OKAY");
        // Now C_RAW[0] = -120, BIAS[0] = +20 -> -100, with relu_en=1 -> 0; test on row 3 col 0:
        // C_RAW[12] = 2*((12-6)*10) = +120, BIAS[0] = +20 -> 140 >>> 1 = 70
        axil_read(12'h170, 0, rd_val, resp);
        check(resp == RESP_OKAY && $signed(rd_val) == 32'sd70, "BIAS[0] partial WSTRB byte-0 merge reflected in C_QUANT[12]");

        // ---------------------------------------------------------------------
        // Test 6: BUSY SLVERR Protection (Single-Buffer Mode)
        // ---------------------------------------------------------------------
        // Trigger a new GEMM and immediately attempt CTRL + MAT_A writes while busy=1
        axil_write(12'h000, 32'h0000_0013, 0, resp);
        // Wait 1 cycle for tpu_top to enter S_CLEAR (busy=1)
        @(posedge aclk);
        axil_write(12'h000, 32'h0000_00F1, 0, resp);
        check(resp == RESP_SLVERR, "CTRL write while TPU busy returns SLVERR");

        axil_write(12'h040, 32'sd99, 0, resp);
        check(resp == RESP_SLVERR, "MAT_A write while TPU busy returns SLVERR (single-buffer mode)");

        // Poll until done and verify matrix A[0] was NOT corrupted by the rejected write
        poll_cnt = 0;
        rd_val   = 32'd0;
        while (!rd_val[1] && poll_cnt < 50) begin
            axil_read(12'h004, 0, rd_val, resp);
            poll_cnt = poll_cnt + 1;
        end
        axil_read(12'h100, 0, rd_val, resp);
        check($signed(rd_val) == -32'sd120, "Active GEMM output uncorrupted after rejected busy writes");

        // ---------------------------------------------------------------------
        // Test 7: Ping-Pong Double-Buffered Mode over AXI4-Lite (CTRL[2]=1)
        // ---------------------------------------------------------------------
        // Start Bank 0 GEMM with double_buf_en=1 (CTRL = 0x15: shift=1, dbuf=1, relu=0, start=1)
        // Wait: first set double_buf_en=1 + start=1 -> Bank 0 runs existing 2*I * B while Bank 1 accepts writes!
        axil_write(12'h000, 32'h0000_0005, 0, resp); // double_buf_en=1, start=1
        check(resp == RESP_OKAY, "CTRL write enabling Ping-Pong (double_buf_en=1) + start returns OKAY");

        // Immediately while busy=1, write Tile 2 (A = 3*I, B = all 5s -> C = all 15s) to shadow Bank 1
        // Every write must return OKAY (NOT SLVERR) in double-buffered mode!
        @(posedge aclk);
        axil_read(12'h004, 0, rd_val, resp);
        check(rd_val[0] == 1'b1 && rd_val[2] == 1'b0 && rd_val[3] == 1'b1,
              "STATUS reports busy=1, active_bank=0, wr_bank=1 during Ping-Pong compute");

        all_match = 1'b1;
        for (i = 0; i < 16; i = i + 1) begin
            axil_write(12'h040 + (i * 4), ((i / 4) == (i % 4)) ? 32'sd3 : 32'sd0, 0, resp);
            if (resp !== RESP_OKAY) all_match = 1'b0;
            axil_write(12'h080 + (i * 4), 32'sd5, 0, resp);
            if (resp !== RESP_OKAY) all_match = 1'b0;
        end
        for (i = 0; i < 4; i = i + 1) begin
            axil_write(12'h0C0 + (i * 4), 32'sd0, 0, resp);
            if (resp !== RESP_OKAY) all_match = 1'b0;
        end
        check(all_match, "Shadow Bank 1 AXI writes return OKAY while Bank 0 computes");

        // Poll until Bank 0 finishes & verify Bank 0 result C_RAW[0] == -120 is untouched
        poll_cnt = 0;
        rd_val   = 32'd0;
        while (!rd_val[1] && poll_cnt < 50) begin
            axil_read(12'h004, 0, rd_val, resp);
            poll_cnt = poll_cnt + 1;
        end
        axil_read(12'h100, 0, rd_val, resp);
        check($signed(rd_val) == -32'sd120, "Bank 0 result untouched after concurrent AXI Bank 1 preload");

        // Trigger Bank 1 immediately (no reload needed!) and verify C_RAW[0..15] == 15
        axil_write(12'h000, 32'h0000_0005, 0, resp);
        poll_cnt = 0;
        rd_val   = 32'd0;
        while (!rd_val[1] && poll_cnt < 50) begin
            axil_read(12'h004, 0, rd_val, resp);
            poll_cnt = poll_cnt + 1;
        end
        all_match = 1'b1;
        for (i = 0; i < 16; i = i + 1) begin
            axil_read(12'h100 + (i * 4), 0, rd_val, resp);
            if ($signed(rd_val) !== 32'sd15) all_match = 1'b0;
        end
        check(all_match, "Bank 1 preloaded tile computes 3*I * 5 == 15 across all 16 outputs");

        $display("Results: %0d passed, %0d failed.", pass_cnt, fail_cnt);
        if (fail_cnt != 0) begin
            $fatal(1, "AXI4-Lite wrapper verification failed!");
        end
        $finish;
    end

endmodule
