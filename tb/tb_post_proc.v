// =============================================================================
// Testbench: tb_post_proc
// Description: Standalone unit testbench for post_proc (Bias + ReLU +
//              Arithmetic Shift + Saturating INT8 Requantization).
// =============================================================================
`timescale 1ns/1ps

module tb_post_proc;

    reg  signed [31:0] acc_in;
    reg  signed [31:0] bias_in;
    reg                relu_en;
    reg  [3:0]         shift_amt;
    wire signed [7:0]  quant_out;

    integer pass_cnt = 0;
    integer fail_cnt = 0;

    post_proc #(
        .ACC_WIDTH  (32),
        .DATA_WIDTH (8)
    ) dut (
        .acc_in    (acc_in),
        .bias_in   (bias_in),
        .relu_en   (relu_en),
        .shift_amt (shift_amt),
        .quant_out (quant_out)
    );

    task check_case;
        input signed [31:0] a;
        input signed [31:0] b;
        input               r_en;
        input [3:0]         sh;
        input signed [7:0]  expected;
        input [511:0]       label;
        begin
            acc_in    = a;
            bias_in   = b;
            relu_en   = r_en;
            shift_amt = sh;
            #5;
            if (quant_out === expected) begin
                pass_cnt = pass_cnt + 1;
                $display("  [PASS] %0s -> %0d", label, quant_out);
            end else begin
                fail_cnt = fail_cnt + 1;
                $display("  [FAIL] %0s: got %0d, expected %0d", label, quant_out, expected);
            end
        end
    endtask

    initial begin
        $display("=== post_proc Unit Testbench ===");

        // 1. Passthrough & exact INT8 boundaries
        check_case(32'sd0,    32'sd0,   1'b0, 4'd0,  8'sd0,    "Zero passthrough");
        check_case(32'sd127,  32'sd0,   1'b0, 4'd0,  8'sd127,  "Max INT8 exact (+127)");
        check_case(-32'sd128, 32'sd0,   1'b0, 4'd0, -8'sd128,  "Min INT8 exact (-128)");

        // 2. Positive & negative saturation
        check_case(32'sd500,   32'sd0,  1'b0, 4'd0,  8'sd127,  "Positive saturation (+500 -> +127)");
        check_case(-32'sd500,  32'sd0,  1'b0, 4'd0, -8'sd128,  "Negative saturation (-500 -> -128)");

        // 3. Bias addition before ReLU
        check_case(-32'sd20,   32'sd50, 1'b1, 4'd0,  8'sd30,   "Negative acc rescued by positive bias");
        check_case(32'sd20,   -32'sd50, 1'b1, 4'd0,  8'sd0,    "Positive acc pushed negative -> ReLU clamps to 0");
        check_case(32'sd20,   -32'sd50, 1'b0, 4'd0, -8'sd30,   "ReLU disabled preserves negative (-30)");

        // 4. Arithmetic right shift (requantization)
        check_case(32'sd1024,  32'sd0,  1'b1, 4'd4,  8'sd64,   "Shift right by 4 (1024 >>> 4 = 64)");
        check_case(-32'sd256,  32'sd0,  1'b0, 4'd2, -8'sd64,   "Signed arithmetic shift (-256 >>> 2 = -64)");
        check_case(32'sd65536, 32'sd0,  1'b1, 4'd8,  8'sd127,  "Shift then saturate (256 -> +127)");
        check_case(32'sd32768, 32'sd0,  1'b1, 4'd15, 8'sd1,    "Max shift_amt=15 (32768 >>> 15 = 1)");

        // 5. Widened 33-bit bias addition: INT32_MAX / INT32_MIN overflow corners
        check_case(32'sh7FFF_FFFF,  32'sd1,        1'b1, 4'd0,  8'sd127, "INT32_MAX + 1 (ReLU on) saturates to +127");
        check_case(32'sh7FFF_FFFF,  32'sd1,        1'b0, 4'd0,  8'sd127, "INT32_MAX + 1 (ReLU off) saturates to +127");
        check_case(32'sh7FFF_FFFF,  32'sh7FFF_FFFF,1'b1, 4'd15, 8'sd127, "INT32_MAX + INT32_MAX >>> 15 saturates to +127");
        check_case(32'sh8000_0000, -32'sd1,        1'b1, 4'd0,  8'sd0,   "INT32_MIN - 1 (ReLU on) clamps to 0");
        check_case(32'sh8000_0000, -32'sd1,        1'b0, 4'd0, -8'sd128, "INT32_MIN - 1 (ReLU off) saturates to -128");
        check_case(32'sh8000_0000,  32'sh8000_0000,1'b0, 4'd15,-8'sd128, "INT32_MIN + INT32_MIN >>> 15 saturates to -128");
        check_case(32'sh7FFF_FFFF,  32'sh8000_0000,1'b0, 4'd0, -8'sd1,   "INT32_MAX + INT32_MIN exact cancellation (-1)");
        check_case(32'sh7FFF_FFFF,  32'sh8000_0000,1'b1, 4'd0,  8'sd0,   "INT32_MAX + INT32_MIN with ReLU clamps to 0");

        $display("Results: %0d passed, %0d failed.", pass_cnt, fail_cnt);
        if (fail_cnt != 0) begin
            $fatal(1, "post_proc unit test failed!");
        end
        $finish;
    end

endmodule
