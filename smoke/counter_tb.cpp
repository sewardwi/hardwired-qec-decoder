// Verilator testbench for counter.v. Same stimulus and checks as counter_tb.v (Icarus):
// reset for 2 cycles, enable on 2 of every 3 cycles, reset again at cycle 400, and run
// long enough to wrap the 8-bit count. Exits nonzero on any mismatch.
#include <cstdint>
#include <cstdio>
#include <memory>

#include "Vcounter.h"
#include "verilated.h"

int main(int argc, char** argv) {
    constexpr int kCycles = 600;

    auto ctx = std::make_unique<VerilatedContext>();
    ctx->commandArgs(argc, argv);
    auto dut = std::make_unique<Vcounter>(ctx.get());

    uint8_t expected = 0;
    int errors = 0;

    dut->clk = 0;
    dut->eval();
    for (int cycle = 0; cycle < kCycles; ++cycle) {
        dut->rst = (cycle < 2) || (cycle == 400);
        dut->en = (cycle % 3) != 0;
        dut->clk = 0;
        dut->eval();
        dut->clk = 1;  // rising edge
        dut->eval();

        if (dut->rst)
            expected = 0;
        else if (dut->en)
            ++expected;
        if (dut->count != expected) {
            ++errors;
            std::printf("cycle %d: count=%u expected=%u\n", cycle, dut->count, expected);
        }
    }
    dut->final();

    if (errors) {
        std::printf("FAIL: verilator, %d mismatches\n", errors);
        return 1;
    }
    std::printf("PASS: verilator, %d cycles, final count %u\n", kCycles, dut->count);
    return 0;
}
