// =============================================================================
// Module: sync_2ff
// Description: Parameterized 2-flip-flop Clock Domain Crossing (CDC)
//              synchronizer with asynchronous active-low reset.
//              Intended for single-bit control signals or Gray-coded pointers.
// =============================================================================
`timescale 1ns/1ps

module sync_2ff #(
    parameter WIDTH = 5
) (
    input  wire             dst_clk,
    input  wire             dst_rst_n,
    input  wire [WIDTH-1:0] din,
    output reg  [WIDTH-1:0] dout
);
    reg [WIDTH-1:0] meta_ff;

    always @(posedge dst_clk or negedge dst_rst_n) begin
        if (!dst_rst_n) begin
            meta_ff <= {WIDTH{1'b0}};
            dout    <= {WIDTH{1'b0}};
        end else begin
            meta_ff <= din;
            dout    <= meta_ff;
        end
    end

endmodule
