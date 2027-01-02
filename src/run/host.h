// Everything one process needs, opened in the right order: weights, reader, warm-up, engine, drafter
#pragma once
#include "accel/reader.h"
#include "base/leave.h"
#include "picture/eyes.h"
#include <atomic>
#include <memory>
#include <mutex>
#include <string>
#include <vector>

namespace tridrake {

struct HostOptions {
    std::string model;      // the first of the two GGUF files
    std::string draft;      // the DFlash2 model; empty = write without drafts
    bool copies = true;     // guesses copied from the text, with or without a draft model
    std::string encoder;    // the picture encoder ("mmproj"); empty = no pictures
    int context = 4096;     // tokens
    std::vector<int> cores; // for the engine's threads
    int qos = 1;            // 1 full speed, 2 efficient clock
    int spin = 400000;      // tries before a waiting thread sleeps: about 1 ms. Waking it takes longer than most waits

    // who reads prompts, apart from the CPU. Both: the NPU the first layers, the GPU the rest, side by side. On NPU and CPU: the CPU computes the routed
    // experts and the NPU everything else, for computers where NPU and GPU cannot use enough memory for the whole model
    enum Read { CPU_ONLY, ON_NPU, ON_GPU, ON_BOTH, ON_NPU_AND_CPU } read = CPU_ONLY;

    // With ON_GPU or ON_BOTH: the GPU writes too, so it holds all layers. The NPU then reads as many as there is room for.
    bool gpu_writes = false;
    bool hybrid = false; // TRIDRAKE_HYBRID=1 with both readers and GPU writing. Experimental 14/26 split.
    int npu_layers = 0;  // with ON_BOTH: how many the NPU reads; 0 = TriDrake decides
    bool free_choice =
        false; // nobody has asked for a mode: on a small computer TriDrake may take another one than `read` and `gpu_writes` say
    // With ON_BOTH and gpu_writes the cache begins with so many tokens and grows when it is full, up to `context`. So the NPU has more layers as long as
    // a conversation is short.
    int first_rows = 32768;
    // With ON_NPU_AND_CPU: the attention of the sparse layers on the GPU, with their cache in its memory. Lets a text be
    // as long as the GPU's memory allows rather than the NPU's window (--gpu-attn).
    bool gpu_attention = false;
    bool gpu_attn_q4 = false; // Q4_0 keys and values in the GPU's cache (--gpu-attn-q4); otherwise when Q8_0 would not fit
    bool own_graph = true; // on the NPU: with our own graph, not llama.cpp's
    bool reader_optional =
        false; // if the reader cannot be used, go on with less: the NPU without the GPU, or the CPU alone

    // TRIDRAKE_MODEL, TRIDRAKE_DRAFT, TRIDRAKE_MMPROJ, TRIDRAKE_CTX, TRIDRAKE_CORES (such as 6-17 or 6-9,12), TRIDRAKE_QOS, TRIDRAKE_SPIN,
    // TRIDRAKE_NPU=own (default) or llama, TRIDRAKE_WRITE=cpu (default) or gpu, TRIDRAKE_SPLIT (npu_layers), TRIDRAKE_ROWS (first_rows),
    // TRIDRAKE_COPY (copies)
    static HostOptions from_env();
};

struct Host {
    ~Host();
    bool open(const HostOptions& o);

    // destroyed in reverse order; the reader must go before the model, whose expert tiles live in the reader's memory
    Model M;
    std::unique_ptr<Reader> reader; // nullptr: only the CPU reads
    std::unique_ptr<Engine> engine;
    std::unique_ptr<Writer> writer; // nullptr: the engine writes
    std::unique_ptr<Drafter> drafter;
    std::unique_ptr<Eyes> eyes;           // nullptr: no pictures
    std::mutex opening;                   // held while the reader opens
    std::atomic<unsigned long> opener{0}; // by this thread
    std::unique_ptr<BeforeLeaving>
        leaving; // as long as there is a reader: it must not be interrupted while it takes or gives back memory
    bool with_reader = false; // its processor was found; it may still be starting
    // who was to read after the rules for the memory, before anything failed
    HostOptions::Read planned = HostOptions::CPU_ONLY;
    bool copies = true; // as in the options, for generate()
    int npu_layers = 0; // if the GPU writes: how many the NPU reads at first, the GPU reads the others
    double warm_ms = 0;

private:
    bool encoder_fits = true; // beside the weights and the cache, in the memory of the reader's processor
    bool open_reader(const HostOptions& o);
};

// while this program runs, ask Windows not to sleep or slow it down when the screen goes off. Changes no setting and ends with the program.
void stay_awake();

} // namespace tridrake
