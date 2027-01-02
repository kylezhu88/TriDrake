// What tridrake --check concludes (run/verdict.h): it must not call a computer good whose NPU or GPU did not do its part
#include "run/verdict.h"
#include "test.h"
#include <cmath>
#include <limits>

using namespace tridrake;

namespace {

constexpr int NPU = Findings::NPU, GPU = Findings::GPU, TOKENS = 256;

// the CPU's numbers, moved by as much as another rounding does, and by `more` on average
std::vector<double> numbers(double rounding = 0, double more = 0) {
    std::vector<double> x;
    for (int i = 0; i < TOKENS; ++i) x.push_back(1.2 + std::sin(i) + rounding * std::sin(1.7 * i) + more);
    return x;
}

// the usual start: both read, the GPU writes
Findings usual() {
    Findings f;
    f.reads = f.read_started = f.read_finished = NPU | GPU;
    f.writes = f.write_started = GPU;
    f.passes = f.gpu_passes = 47;
    f.cpu = numbers();
    f.after_reader = numbers(0.4);
    f.on_gpu = numbers(0.3);
    return f;
}

bool says(const Verdict& v, const char* text) {
    return v.lines.find(text) != std::string::npos;
}

// wrong, and for this reason; the report never says that anything works then
bool wrong(const Findings& f, const char* why) {
    const Verdict v = judge(f);
    return v.wrong && says(v, why) && says(v, "Something is WRONG, see above.\n") && !says(v, "works.");
}

} // namespace

TEST(the_check_is_content_if_everything_worked) {
    const Verdict v = judge(usual());
    CHECK(!v.wrong && says(v, "\nEverything works.\n") && !says(v, "WRONG") && !says(v, "Not tested"));
    CHECK(says(v, "Devices for reading: NPU and GPU asked for, NPU and GPU started, NPU and GPU worked to the end: as "
                  "expected\n"));
    CHECK(says(
        v, "Devices for writing: GPU asked for, GPU started, GPU worked to the end (47 of 47 passes): as expected\n"));
}

TEST(the_check_misses_a_gpu_that_does_not_write) {
    Findings f = usual();
    f.write_started = f.passes = f.gpu_passes = 0;
    f.on_gpu.clear();
    CHECK(wrong(f, "Devices for writing: GPU asked for, none started, none worked to the end (0 of 0 passes): WRONG, "
                   "the GPU did not start"));
}

TEST(the_check_sees_a_gpu_that_fails_in_its_first_pass) {
    Findings f = usual();
    f.gpu_passes = 0;
    f.gpu_failures = 2;
    f.on_gpu.clear();
    CHECK(wrong(f, "(0 of 47 passes): WRONG, the GPU did not work to the end"));
    CHECK(wrong(f, "Results of writing: no numbers from the GPU: WRONG"));
    f.on_gpu = numbers(0.3); // even if only the answer failed
    f.gpu_failures = 1;
    CHECK(wrong(f, "the GPU did not work to the end"));
}

TEST(the_check_sees_a_gpu_that_fails_later) {
    Findings f = usual();
    f.gpu_passes = 10;
    f.gpu_failures = 1;
    CHECK(wrong(f, "(10 of 47 passes): WRONG, the GPU did not work to the end"));
    f.gpu_passes = f.passes; // the state did not come back after the last pass
    CHECK(wrong(f, "the GPU did not work to the end"));
    f = usual();
    f.draft_failures = 1;
    CHECK(wrong(f, "The draft model failed on the GPU"));
}

TEST(the_check_misses_one_of_two_readers) {
    Findings f = usual();
    f.read_started = f.read_finished = GPU;
    CHECK(wrong(f, "NPU and GPU asked for, GPU started, GPU worked to the end: WRONG, the NPU did not start"));
    f.read_started = NPU | GPU;
    CHECK(wrong(f, "WRONG, the NPU did not work to the end"));
    f = usual(); // without the GPU's library
    f.read_started = f.read_finished = NPU;
    f.write_started = f.passes = f.gpu_passes = 0;
    f.on_gpu.clear();
    CHECK(wrong(f, "NPU started, NPU worked to the end: WRONG, the GPU did not start"));
    f = usual(); // the read failed
    f.read_finished = 0;
    f.after_reader.clear();
    CHECK(wrong(f, "WRONG, the NPU and GPU did not work to the end"));
}

TEST(the_check_says_what_it_was_told_to_leave_out) {
    auto good = [](const Findings& f, const char* rest) {
        const Verdict v = judge(f);
        return !v.wrong && !says(v, "WRONG") && !says(v, "Everything works.") &&
               says(v, (std::string("\nEverything that was tested works. Not tested: ") + rest + ".\n").c_str());
    };
    Findings f = usual(); // --mode long-context
    f.writes = f.write_started = f.passes = f.gpu_passes = 0;
    f.on_gpu.clear();
    CHECK(good(f, "writing on the GPU"));
    f.reads = f.read_started = f.read_finished = NPU; // --npu
    CHECK(good(f, "the NPU") == false);
    CHECK(good(f, "the GPU"));
    f.reads = f.read_started = f.read_finished = 0; // --cpu
    f.after_reader.clear();
    CHECK(good(f, "the NPU, the GPU"));
    f = usual(); // --gpu
    f.reads = f.read_started = f.read_finished = GPU;
    CHECK(good(f, "the NPU"));
    f.reads = NPU | GPU; // no room for the NPU
    f.left_out = NPU;
    CHECK(good(f, "the NPU (no room)"));
    f.left_out = 0; // but not if it was lost
    CHECK(judge(f).wrong);
}

TEST(the_check_does_not_accept_numbers_that_are_none) {
    for (double bad : {std::numeric_limits<double>::quiet_NaN(), std::numeric_limits<double>::infinity()})
        for (std::vector<double> Findings::* which : {&Findings::cpu, &Findings::after_reader, &Findings::on_gpu}) {
            Findings f = usual();
            (f.*which)[100] = bad;
            CHECK(wrong(f, "WRONG"));
        }
    Findings f = usual();
    f.on_gpu.pop_back();
    CHECK(wrong(f, "Results of writing: no numbers from the GPU"));
    f = usual();
    f.cpu.clear();
    CHECK(wrong(f, "Results of the CPU"));
}

TEST(the_check_knows_rounding_from_errors) {
    for (std::vector<double> Findings::* which : {&Findings::after_reader, &Findings::on_gpu}) {
        Findings f = usual();
        for (double more : {-0.04, 0.04}) { // 4% in 256 tokens is nothing unusual
            f.*which = numbers(0.4, more);
            CHECK(!judge(f).wrong);
        }
        for (double more : {-0.2, 0.2, 3.}) {
            f.*which = numbers(0.4, more);
            CHECK(wrong(f, "WRONG"));
        }
        f.*which = numbers(0.3); // right on average, but some tokens are nonsense
        for (int i = 0; i < TOKENS; i += 32) (f.*which)[i] += i % 64 ? 9 : -9;
        CHECK(wrong(f, "WRONG"));
    }
    Findings f = usual(); // all agree on nonsense
    for (auto* x : {&f.cpu, &f.after_reader, &f.on_gpu})
        for (double& v : *x) v += 5;
    CHECK(wrong(f, "Results of the CPU"));
}

TEST(the_check_reports_a_file_that_cannot_be_read) {
    Findings f = usual();
    f.no_rows = true;
    CHECK(wrong(f, "An answer ended too early"));
}

// with --gpu-attn the GPU computes the sparse layers' attention inside the reader: it counts as tested, and the report says so
TEST(a_gpu_that_computes_the_sparse_attention_counts_as_tested) {
    Findings f;
    f.reads = f.read_started = f.read_finished = NPU;
    f.cpu = numbers();
    f.after_reader = numbers(0.4);
    f.gpu_attention = true;
    const Verdict v = judge(f);
    CHECK(!v.wrong && says(v, "Everything works.\n") && !says(v, "Not tested"));
    CHECK(says(v, "The GPU computed the attention of the sparse layers while the NPU and CPU read\n"));
    f.gpu_attention = false;
    const Verdict w = judge(f);
    CHECK(!w.wrong && says(w, "Not tested: the GPU."));
}
