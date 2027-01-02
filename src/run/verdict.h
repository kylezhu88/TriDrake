// What tridrake --check concludes: from what was asked for, what started, who did the work and the numbers to the last lines of its report. There is no
// hardware here, so the unit tests can try every failure.
#pragma once
#include <string>
#include <vector>

namespace tridrake {

struct Findings {
    enum { NPU = 1, GPU = 2 }; // for sets of them

    int reads = 0, writes = 0; // who was to do that beside the CPU, by the user's choice or by default
    int left_out = 0;          // of these, by the start's own rules, because there was no room: that is not an error
    int read_started = 0, write_started = 0;
    int read_finished = 0; // who computed some of the text, if all of it was read

    int passes = 0, gpu_passes = 0; // of the answer that the GPU was to write, and those that it made
    int gpu_failures = 0;           // so often the CPU had to go on in the GPU's place
    int draft_failures = 0;         // the same for the draft model
    bool no_rows = false;           // an answer ended early (Generated::failed)
    bool gpu_attention = false;     // the GPU computed the attention of the sparse layers within the NPU-and-CPU reader

    // How much every token of one text surprises the model, in nats. The CPU has read what comes before it, or the reader has. Then the CPU computes these
    // tokens, or the GPU as if it wrote them.
    std::vector<double> cpu, after_reader, on_gpu;
};

struct Verdict {
    std::string lines; // each with its end
    bool wrong = false;
};

Verdict judge(const Findings& f);

} // namespace tridrake
