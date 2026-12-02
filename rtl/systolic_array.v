// =============================================================================
// Module: systolic_array
// Description: Parameterized N x N Output-Stationary Systolic Array.
//              - Left edge accepts N signed INT8 inputs (a_vec) flowing East.
//              - Top edge accepts N signed INT8 inputs (b_vec) flowing South.
//              - Outputs all N*N signed INT32 accumulators (c_vec) in
//                row-major order: index = i*N + j.
// =============================================================================
`timescale 1ns/1ps

module systolic_array #(
    parameter N          = 4,
    parameter DATA_WIDTH = 8,
    parameter ACC_WIDTH  = 32
) (
    input  wire                         clk,
    input  wire                         rst_n,
    input  wire                         clear_acc,
    input  wire                         en,
    input  wire [N*DATA_WIDTH-1:0]      a_vec,  // Row-major left-edge inputs
    input  wire [N*DATA_WIDTH-1:0]      b_vec,  // Col-major top-edge inputs
    output wire [N*N*ACC_WIDTH-1:0]     c_vec   // Flattened N x N INT32 matrix
);
    // Inter-PE horizontal (a_bus) and vertical (b_bus) wires
    wire signed [DATA_WIDTH-1:0] a_bus [0:N-1][0:N];
    wire signed [DATA_WIDTH-1:0] b_bus [0:N][0:N-1];
    wire signed [ACC_WIDTH-1:0]  acc_grid [0:N-1][0:N-1];

    genvar i, j;
    generate
        // Connect left-edge A inputs and top-edge B inputs
        for (i = 0; i < N; i = i + 1) begin : gen_edge_in
            assign a_bus[i][0] = a_vec[(i+1)*DATA_WIDTH-1 : i*DATA_WIDTH];
            assign b_bus[0][i] = b_vec[(i+1)*DATA_WIDTH-1 : i*DATA_WIDTH];
        end

        // Instantiate N x N grid of MAC Processing Elements
        for (i = 0; i < N; i = i + 1) begin : gen_row
            for (j = 0; j < N; j = j + 1) begin : gen_col
                mac_pe #(
                    .DATA_WIDTH (DATA_WIDTH),
                    .ACC_WIDTH  (ACC_WIDTH)
                ) u_pe (
                    .clk       (clk),
                    .rst_n     (rst_n),
                    .clear_acc (clear_acc),
                    .en        (en),
                    .a_in      (a_bus[i][j]),
                    .b_in      (b_bus[i][j]),
                    .a_out     (a_bus[i][j+1]),
                    .b_out     (b_bus[i+1][j]),
                    .acc_out   (acc_grid[i][j])
                );

                assign c_vec[((i*N + j)+1)*ACC_WIDTH-1 : (i*N + j)*ACC_WIDTH] = acc_grid[i][j];
            end
        end
    endgenerate

endmodule
