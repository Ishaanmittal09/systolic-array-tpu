// =============================================================================
// Module: post_proc
// Description: Neural-Network Post-Processing Unit (Bias + ReLU + Requantize).
//              1. Adds signed INT32 bias to INT32 accumulator.
//              2. Optionally applies ReLU (clamps negative values to 0).
//              3. Applies arithmetic right shift by shift_amt (0..15).
//              4. Saturates result to signed INT8 range [-128, 127].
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
    wire signed [ACC_WIDTH-1:0] biased  = acc_in + bias_in;
    wire signed [ACC_WIDTH-1:0] act_val = (relu_en && biased[ACC_WIDTH-1]) ? {ACC_WIDTH{1'b0}} : biased;
    wire signed [ACC_WIDTH-1:0] shifted = act_val >>> shift_amt;

    localparam signed [ACC_WIDTH-1:0] MAX_INT8 =  32'sd127;
    localparam signed [ACC_WIDTH-1:0] MIN_INT8 = -32'sd128;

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
