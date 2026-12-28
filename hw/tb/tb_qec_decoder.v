// Icarus Verilog testbench for the generated qec_decoder: streams the Phase 3 $readmemh
// vectors through the design with random gaps in in_valid, and checks every output's value
// (against expected_flip.hex) and its latency (exactly LATENCY cycles after its input).
//
//   iverilog -g2005 -Wall -P tb_qec_decoder.N_DET=24 -o tb.vvp hw/tb/tb_qec_decoder.v RTL.v
//   vvp -n tb.vvp +inputs=inputs.hex +expected=expected_flip.hex +n=4026 +latency=5
//       [+seed=1] [+vcd=waves.vcd]
//
// Prints "PASS checked=<n> cycles=<c>" or "FAIL ..." lines. qecdec.hwtools.run_icarus runs it.

`timescale 1ns / 1ps
`default_nettype none

module tb_qec_decoder;
    parameter integer N_DET = 24;
    parameter integer MAXN = 1 << 16;

    reg clk = 1'b0;
    reg rst = 1'b1;
    reg in_valid = 1'b0;
    reg [N_DET-1:0] in_dets = {N_DET{1'b0}};
    wire out_valid, out_flip;

    qec_decoder dut (
        .clk(clk), .rst(rst), .in_valid(in_valid), .in_dets(in_dets),
        .out_valid(out_valid), .out_flip(out_flip)
    );

    always #5 clk = ~clk;

    reg [N_DET-1:0] inputs [0:MAXN-1];
    reg expected [0:MAXN-1];
    integer sent_cycle [0:MAXN-1];
    reg [8*1024-1:0] inputs_file, expected_file, vcd_file;
    integer n, latency, seed, sent, checked, cycles, errors;

    task fail_check(input [8*64-1:0] what);
        begin
            errors = errors + 1;
            if (errors <= 10)
                $display("  cycle %0d, vector %0d: %0s", cycles, checked, what);
        end
    endtask

    initial begin
        if (!$value$plusargs("inputs=%s", inputs_file) ||
            !$value$plusargs("expected=%s", expected_file) ||
            !$value$plusargs("n=%d", n) || !$value$plusargs("latency=%d", latency)) begin
            $display("FAIL usage: +inputs=FILE +expected=FILE +n=N +latency=L [+seed=S] [+vcd=FILE]");
            $finish;
        end
        if (!$value$plusargs("seed=%d", seed)) seed = 1;
        if (n > MAXN) begin
            $display("FAIL more than %0d vectors", MAXN);
            $finish;
        end
        $readmemh(inputs_file, inputs, 0, n - 1);
        $readmemh(expected_file, expected, 0, n - 1);
        if ($value$plusargs("vcd=%s", vcd_file)) begin
            $dumpfile(vcd_file);
            $dumpvars(0, tb_qec_decoder);
        end

        // Drive and check on the falling edge, half a cycle away from the sampling edge.
        sent = 0; checked = 0; cycles = 0; errors = 0;
        repeat (3) @(negedge clk);
        rst = 1'b0;
        while (checked < n && cycles < 16 * n + 100) begin
            if (out_valid) begin
                if (checked >= sent) fail_check("out_valid with nothing in flight");
                else begin
                    if (out_flip !== expected[checked]) fail_check("wrong out_flip");
                    if (cycles - sent_cycle[checked] != latency) fail_check("wrong latency");
                end
                checked = checked + 1;
            end
            // Random gaps: usually 3 of 4 cycles carry an input; sometimes a long pause.
            if (sent < n && ((cycles / 500) % 5 == 2 ? ($random(seed) & 7) == 0
                                                     : ($random(seed) & 3) != 0)) begin
                in_valid = 1'b1;
                in_dets = inputs[sent];
                sent_cycle[sent] = cycles;
                sent = sent + 1;
            end else begin
                in_valid = 1'b0;
                in_dets = {N_DET{1'bx}};  // must not matter while in_valid is low
            end
            @(negedge clk);
            cycles = cycles + 1;
        end
        in_valid = 1'b0;
        repeat (latency + 2) begin  // nothing may come out after the last vector
            @(negedge clk);
            cycles = cycles + 1;
            if (out_valid) fail_check("extra out_valid");
        end
        if (checked != n) fail_check("not every vector came out");
        if (errors == 0) $display("PASS checked=%0d cycles=%0d", checked, cycles);
        else $display("FAIL errors=%0d checked=%0d cycles=%0d", errors, checked, cycles);
        $finish;
    end
endmodule

`default_nettype wire
