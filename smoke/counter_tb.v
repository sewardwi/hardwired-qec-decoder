// Icarus testbench for counter.v. Same stimulus and checks as counter_tb.cpp (Verilator):
// reset for 2 cycles, enable on 2 of every 3 cycles, reset again at cycle 400, and run
// long enough to wrap the 8-bit count. Prints PASS or FAIL.
`timescale 1ns / 1ps
`default_nettype none

module counter_tb;
    localparam int CYCLES = 600;

    reg        clk = 1'b0;
    reg        rst = 1'b1;
    reg        en  = 1'b0;
    wire [7:0] count;
    reg  [7:0] expected = 8'd0;
    integer    cycle;
    integer    errors = 0;

    counter #(.WIDTH(8)) dut (.clk(clk), .rst(rst), .en(en), .count(count));

    always #5 clk = ~clk;

    initial begin
        for (cycle = 0; cycle < CYCLES; cycle = cycle + 1) begin
            rst = (cycle < 2) || (cycle == 400);
            en  = (cycle % 3) != 0;
            @(posedge clk);
            #1;
            if (rst)     expected = 8'd0;
            else if (en) expected = expected + 8'd1;
            if (count !== expected) begin
                errors = errors + 1;
                $display("cycle %0d: count=%0d expected=%0d", cycle, count, expected);
            end
        end
        if (errors == 0) $display("PASS: icarus, %0d cycles, final count %0d", CYCLES, count);
        else             $fatal(1, "FAIL: icarus, %0d mismatches", errors);
        $finish;
    end
endmodule

`default_nettype wire
