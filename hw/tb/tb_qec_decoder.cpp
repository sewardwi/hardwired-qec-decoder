// Verilator testbench for the generated qec_decoder (hw/rtl/qec_decoder.v).
//
// Every output is checked against the golden model's truth table: bit v of the table
// (byte v >> 3, bit v & 7) is the flip for input word v, whose bit i is detection event i
// (qecdec.golden.GoldenModel.truth_table). The number of inputs comes from the table size.
//
//   tb TABLE LATENCY exhaustive                  every input, back to back
//   tb TABLE LATENCY vectors INPUTS.hex [FLIP.hex]   Phase 3 $readmemh vectors, back to back;
//                                                with FLIP.hex, also check those expected flips
//   tb TABLE LATENCY stream CYCLES SEED          random inputs with gaps in in_valid and
//                                                occasional resets
//
// The testbench models the pipeline as a delay line of LATENCY cycles: an input presented in
// cycle c must appear on out_valid/out_flip in cycle c + LATENCY, a reset clears everything
// in flight (including the input sampled with it), and out_valid must be low otherwise. So
// every cycle checks out_valid exactly, and out_flip whenever out_valid is high.
//
// Prints one line, "PASS <mode> checked=<n> cycles=<c>" or "FAIL <mode> ...", and exits 0
// on PASS, 1 on FAIL.

#include <cinttypes>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <deque>
#include <fstream>
#include <memory>
#include <random>
#include <sstream>
#include <string>
#include <vector>

#include "Vqec_decoder.h"
#include "verilated.h"

namespace {

struct Item {
    bool valid;
    uint32_t word;
};

std::vector<uint8_t> read_file(const std::string& path) {
    std::ifstream f(path, std::ios::binary);
    if (!f) {
        std::fprintf(stderr, "can't open %s\n", path.c_str());
        std::exit(2);
    }
    return std::vector<uint8_t>(std::istreambuf_iterator<char>(f), {});
}

// $readmemh-style file: one hex value per line, "//" comments and blank lines skipped.
std::vector<uint32_t> read_hex(const std::string& path) {
    std::ifstream f(path);
    if (!f) {
        std::fprintf(stderr, "can't open %s\n", path.c_str());
        std::exit(2);
    }
    std::vector<uint32_t> out;
    std::string line;
    while (std::getline(f, line)) {
        auto c = line.find("//");
        if (c != std::string::npos) line.resize(c);
        std::istringstream ss(line);
        std::string tok;
        if (ss >> tok) out.push_back(static_cast<uint32_t>(std::stoul(tok, nullptr, 16)));
    }
    return out;
}

class Bench {
  public:
    Bench(std::vector<uint8_t> table, int latency)
        : table_(std::move(table)), latency_(latency), top_(new Vqec_decoder{&ctx_}) {
        size_t bits = table_.size() * 8;
        n_det_ = 0;
        while ((size_t{1} << n_det_) < bits) ++n_det_;
        if ((size_t{1} << n_det_) != bits || n_det_ > 32) {
            std::fprintf(stderr, "truth table size %zu bytes isn't 2^n bits\n", table_.size());
            std::exit(2);
        }
        pipe_.assign(latency_ - 1, Item{false, 0});
        top_->clk = 0;
        top_->eval();
    }
    ~Bench() { top_->final(); }

    int n_det() const { return n_det_; }
    bool expected(uint32_t word) const { return (table_[word >> 3] >> (word & 7)) & 1; }

    // One clock cycle: present the inputs, clock, then check the outputs of the next cycle.
    // Returns the item that left the pipeline (valid if it was checked).
    Item cycle(bool rst, bool valid, uint32_t word) {
        top_->rst = rst;
        top_->in_valid = valid;
        top_->in_dets = word;
        top_->clk = 0;
        top_->eval();
        top_->clk = 1;
        top_->eval();
        ++cycles_;
        pipe_.push_back(Item{valid, word});
        if (rst)
            for (auto& it : pipe_) it.valid = false;
        Item out = pipe_.front();
        pipe_.pop_front();
        bool got_valid = top_->out_valid;
        if (got_valid != out.valid) fail("out_valid=%d, expected %d", got_valid, out.valid);
        if (out.valid) {
            bool flip = top_->out_flip, want = expected(out.word);
            if (flip != want)
                fail("input %06" PRIx32 ": out_flip=%d, golden %d", out.word, flip, want);
            ++checked_;
        }
        return out;
    }

    void flush() {
        for (int i = 0; i < latency_; ++i) cycle(false, false, 0);
    }

    template <typename... A>
    void fail(const char* fmt, A... args) {
        if (failures_++ < 10) {
            std::printf("  cycle %" PRIu64 ": ", cycles_);
            std::printf(fmt, args...);
            std::printf("\n");
        }
    }

    uint64_t checked_ = 0, cycles_ = 0, failures_ = 0;

  private:
    std::vector<uint8_t> table_;
    int latency_;
    int n_det_;
    VerilatedContext ctx_;
    std::unique_ptr<Vqec_decoder> top_;
    std::deque<Item> pipe_;
};

int usage() {
    std::fprintf(stderr,
                 "usage: tb TABLE LATENCY exhaustive\n"
                 "       tb TABLE LATENCY vectors INPUTS.hex [FLIP.hex]\n"
                 "       tb TABLE LATENCY stream CYCLES SEED\n");
    return 2;
}

}  // namespace

int main(int argc, char** argv) {
    if (argc < 4) return usage();
    const std::string mode = argv[3];
    const int latency = std::atoi(argv[2]);
    if (latency < 2) return usage();
    Bench b(read_file(argv[1]), latency);
    uint64_t expect_checked = 0;

    for (int i = 0; i < 4; ++i) b.cycle(true, false, 0);  // start from reset

    if (mode == "exhaustive") {
        const uint64_t n = uint64_t{1} << b.n_det();
        for (uint64_t w = 0; w < n; ++w) b.cycle(false, true, static_cast<uint32_t>(w));
        b.flush();
        expect_checked = n;
    } else if (mode == "vectors" && argc >= 5) {
        std::vector<uint32_t> words = read_hex(argv[4]);
        for (uint32_t w : words) {
            if (b.n_det() < 32 && (w >> b.n_det())) {
                std::printf("FAIL vectors: input %" PRIx32 " has more than %d bits\n", w,
                            b.n_det());
                return 1;
            }
            b.cycle(false, true, w);
        }
        b.flush();
        expect_checked = words.size();
        if (argc >= 6) {  // the Phase 3 expected flips must agree with the truth table
            std::vector<uint32_t> flips = read_hex(argv[5]);
            if (flips.size() != words.size()) {
                std::printf("FAIL vectors: %zu inputs but %zu expected flips\n", words.size(),
                            flips.size());
                return 1;
            }
            for (size_t i = 0; i < words.size(); ++i)
                if ((flips[i] != 0) != b.expected(words[i]))
                    b.fail("vector %zu: expected_flip.hex says %u, the truth table %d", i,
                           flips[i], b.expected(words[i]));
        }
    } else if (mode == "stream" && argc >= 6) {
        const uint64_t cycles = std::strtoull(argv[4], nullptr, 10);
        std::mt19937_64 rng(std::strtoull(argv[5], nullptr, 10));
        const uint32_t mask =
            b.n_det() == 32 ? 0xffffffffu : (uint32_t{1} << b.n_det()) - 1;
        int reset_left = 0;
        for (uint64_t c = 0; c < cycles; ++c) {
            if (reset_left == 0 && rng() % 2000 == 0) reset_left = 1 + rng() % 4;
            bool rst = reset_left > 0;
            if (reset_left) --reset_left;
            // Gaps in in_valid, sometimes long; inputs half uniform, half sparse like real
            // syndromes (each bit set with probability 1/16).
            bool valid = (c / 1000) % 7 == 3 ? rng() % 8 == 0 : rng() % 4 != 0;
            uint32_t word = static_cast<uint32_t>(rng()) & mask;
            if (rng() & 1) word &= static_cast<uint32_t>(rng()) & static_cast<uint32_t>(rng()) &
                                   static_cast<uint32_t>(rng()) & static_cast<uint32_t>(rng());
            b.cycle(rst, valid, word);
            if (valid && !rst) ++expect_checked;
        }
        b.flush();
        // Inputs lost to a reset aren't checked; count them separately below.
    } else {
        return usage();
    }

    if (mode != "stream" && b.checked_ != expect_checked)
        b.fail("checked %" PRIu64 " outputs, expected %" PRIu64, b.checked_, expect_checked);
    if (b.failures_) {
        std::printf("FAIL %s failures=%" PRIu64 " checked=%" PRIu64 " cycles=%" PRIu64 "\n",
                    mode.c_str(), b.failures_, b.checked_, b.cycles_);
        return 1;
    }
    std::printf("PASS %s checked=%" PRIu64 " cycles=%" PRIu64 " offered=%" PRIu64 "\n",
                mode.c_str(), b.checked_, b.cycles_, expect_checked);
    return 0;
}
