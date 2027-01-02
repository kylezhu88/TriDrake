#include "run/verdict.h"
#include <algorithm>
#include <cmath>
#include <format>

namespace tridrake {
namespace {

using F = Findings;

const char* names(int set) {
    constexpr const char* TEXT[] = {"none", "NPU", "GPU", "NPU and GPU"};
    return TEXT[set & 3];
}

double mean(const std::vector<double>& x) {
    double sum = 0;
    for (double v : x) sum += v;
    return sum / double(x.size());
}

// These return false if something is wrong.

bool devices(std::string& to, const char* task, int asked, int left_out, int started, int finished,
             const std::string& more) {
    if (!asked) {
        to += std::format("Devices for {}: only the CPU asked for\n", task);
        return true;
    }
    left_out &= asked;
    const int due = asked & ~left_out, missing = due & ~started, stopped = due & started & ~finished;
    to += std::format("Devices for {}: {} asked for", task, names(asked));
    if (left_out) to += std::format(", {} left out at the start for lack of room", names(left_out));
    if (due) {
        to += std::format(", {} started, {} worked to the end{}: ", names(started), names(finished), more);
        if (missing) to += std::format("WRONG, the {} did not start", names(missing));
        if (stopped) to += std::format("{}the {} did not work to the end", missing ? "; " : "WRONG, ", names(stopped));
        if (!missing && !stopped) to += "as expected";
    }
    to += "\n";
    return !missing && !stopped;
}

// Token by token, because the text makes far more difference than the processor. Another rounding moves the score of one token by 0.2 to 0.4, in both
// directions, and the mean of 256 tokens by 1 or 2%. A few scores that are far off hardly move the mean, but they do move the spread.
bool results(std::string& to, const char* task, const std::string& who, const std::vector<double>& mine,
             const std::vector<double>& cpu) {
    constexpr double ALWAYS_FINE = 0.05, MOST_SPREAD = 1;
    const size_t n = cpu.size();
    if (n < 2 || mine.size() != n) {
        to += std::format("Results of {}: no numbers from the {}: WRONG\n", task, who);
        return false;
    }
    const double change = mean(mine) - mean(cpu);
    double squares = 0, largest = 0;
    for (size_t i = 0; i < n; ++i) {
        squares += std::pow(mine[i] - cpu[i] - change, 2);
        largest = std::max(largest, std::fabs(mine[i] - cpu[i]));
    }
    const double spread = std::sqrt(squares / double(n - 1)), bar = spread / std::sqrt(double(n));
    const bool fine = std::isfinite(change) && std::isfinite(spread) && spread <= MOST_SPREAD &&
                      std::fabs(change) <= std::max(ALWAYS_FINE, 4 * bar);
    to +=
        std::format("Results of {}: perplexity {:.3f} with the {}, {:.3f} with the CPU, {:+.1f} +- {:.1f}%, one token "
                    "by {:.2f} at most: {}\n",
                    task, std::exp(mean(mine)), who, std::exp(mean(cpu)), 100 * change, 100 * bar, largest,
                    fine ? "as expected" : "WRONG");
    return fine;
}

// the GPU's attention of the sparse layers, inside the NPU-and-CPU reader, did the work of the read
bool gpu_attention_ran(const Findings& f) {
    return f.gpu_attention && (f.read_finished & F::NPU) && !(f.left_out & F::NPU);
}

// what this start never tries
std::string not_tested(const Findings& f) {
    const int readers = f.reads & ~f.left_out, writers = f.writes & ~f.left_out;
    const bool gpu_attention = gpu_attention_ran(f);
    std::string s;
    auto add = [&](const char* what, int device) {
        s += std::format("{}{}{}", s.empty() ? "" : ", ", what, f.left_out & device ? " (no room)" : "");
    };
    if (!(readers & F::NPU)) add("the NPU", F::NPU);
    if (!((readers | writers) & F::GPU) && !gpu_attention)
        add("the GPU", F::GPU);
    else if (!(writers & F::GPU) && !gpu_attention)
        add("writing on the GPU", 0);
    else if (!(readers & F::GPU) && !gpu_attention)
        add("reading on the GPU", 0);
    return s;
}

} // namespace

Verdict judge(const Findings& f) {
    // The text is an ordinary program, and the model knows such texts well: 2 to 4 is usual. Nonsense has thousands.
    constexpr double MOST_PERPLEXITY = 20;
    Verdict v;
    auto expect = [&](bool good) {
        v.wrong |= !good;
    };
    const bool wrote = f.passes > 0 && f.gpu_passes == f.passes && !f.gpu_failures;
    expect(devices(v.lines, "reading", f.reads, f.left_out, f.read_started, f.read_finished, ""));
    if (gpu_attention_ran(f))
        v.lines += "The GPU computed the attention of the sparse layers while the NPU and CPU read\n";
    expect(devices(v.lines, "writing", f.writes, f.left_out, f.write_started, wrote ? F::GPU : 0,
                   std::format(" ({} of {} passes)", f.gpu_passes, f.passes)));
    if (f.draft_failures) {
        v.lines += "The draft model failed on the GPU, and the CPU went on with it: WRONG\n";
        v.wrong = true;
    }
    if (f.no_rows) {
        v.lines += "An answer ended too early, because the model file could not be read from the SSD: WRONG\n";
        v.wrong = true;
    }
    const double perplexity = std::exp(mean(f.cpu)); // no number at all if there are no tokens
    const bool sensible = perplexity >= 1 && perplexity < MOST_PERPLEXITY;
    v.lines +=
        std::format("Results of the CPU: perplexity {:.3f}: {}\n", perplexity, sensible ? "as expected" : "WRONG");
    expect(sensible);
    if (f.read_started) expect(results(v.lines, "reading", names(f.read_started), f.after_reader, f.cpu));
    if (f.write_started) expect(results(v.lines, "writing", names(f.write_started), f.on_gpu, f.cpu));

    const std::string rest = not_tested(f);
    if (v.wrong)
        v.lines += (rest.empty() ? "" : "Not tested: " + rest + ".\n") + "Something is WRONG, see above.\n";
    else if (rest.empty())
        v.lines += "Everything works.\n";
    else
        v.lines += "Everything that was tested works. Not tested: " + rest + ".\n";
    return v;
}

} // namespace tridrake
