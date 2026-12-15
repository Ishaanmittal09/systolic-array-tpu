// =============================================================================
// Module: post_proc
// Description: Neural-Network Post-Processing Unit (Bias + ReLU + Requantize).
//
// Exact Arithmetic Semantics (matches Python golden model):
//   1. Sign-extends acc_in and bias_in to (ACC_WIDTH + 1) bits (33 bits) and
//      computes biased = acc_in + bias_in with zero two's-complement overflow
//      across the entire signed INT32 range [-2^31, 2^31 - 1].
//   2. Optional ReLU: if relu_en && (biased < 0), clamps to 0.
//   3. Signed arithmetic right shift (>>> shift_amt, 0..15; floor toward -inf).
//   4. Saturates result to signed INT8 range [-128, +127].
// =============================================================================
`timescale 1ns/1ps

module post_proc #(
    parameter ACC_WIDTH  = 32,
    parameter DATA_WIDTH = 8
) (
    input  wire signed [ACC_WIDTH-1:0]  acc_in,
    input  wire signed [ACC_WIDTH-1:0]  bias_in,
    input  wire                         relu_en,
    input  wire [3:0]                   shift_amt,
    output reg  signed [DATA_WIDTH-1:0] quant_out
);
    // Widened (ACC_WIDTH + 1)-bit signed datapath prevents INT32 + INT32 wraparound
    wire signed [ACC_WIDTH:0] acc_ext  = {acc_in[ACC_WIDTH-1], acc_in};
    wire signed [ACC_WIDTH:0] bias_ext = {bias_in[ACC_WIDTH-1], bias_in};
    wire signed [ACC_WIDTH:0] biased   = acc_ext + bias_ext;
    wire signed [ACC_WIDTH:0] act_val  = (relu_en && biased[ACC_WIDTH]) ? {(ACC_WIDTH+1){1'b0}} : biased;
    wire signed [ACC_WIDTH:0] shifted  = act_val >>> shift_amt;

    localparam signed [ACC_WIDTH:0] MAX_INT8 =  33'sd127;
    localparam signed [ACC_WIDTH:0] MIN_INT8 = -33'sd128;

    always @(*) begin
        if (shifted > MAX_INT8) begin
            quant_out = 8'sd127;
        end else if (shifted < MIN_INT8) begin
            quant_out = -8'sd128;
        end else begin
            quant_out = shifted[DATA_WIDTH-1:0];
        end
    end

endmodule
