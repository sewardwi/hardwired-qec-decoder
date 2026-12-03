// Toy counter for the Phase 0 tool smoke tests (Verilator, Icarus, Yosys).
// Synchronous reset; counts up when en is high; wraps at 2^WIDTH.
`timescale 1ns / 1ps
`default_nettype none

module counter #(
    parameter int WIDTH = 8
) (
    input  wire             clk,
    input  wire             rst,
    input  wire             en,
    output reg  [WIDTH-1:0] count
);
    localparam logic [WIDTH-1:0] ONE = 1;

    always @(posedge clk) begin
        if (rst)     count <= '0;
        else if (en) count <= count + ONE;
    end
endmodule

`default_nettype wire
