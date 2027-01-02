// The NPU and the CPU read together (docs/NPU.md): the CPU computes the routed experts and at the end of a text the scores, the NPU everything else in
// all layers. Then the NPU needs only 1.3 GB of weights, and the experts, 92% of the model, lie once in ordinary memory. That is for computers with
// 32 GB: there NPU and GPU can use 15.8 GiB, too little for the whole model. The idea comes from ToRc (github.com/Rendeverance/ToRc).
//
// Nobody waits for long, because a batch goes through the layers in two pieces: while the CPU computes the experts of one, the NPU is at work on the
// other one. The second piece always follows the first, whose keys, values and state it needs.
#pragma once
#include "cpu/expert_batch.h"
#include "gpu/attn.h"
#include "npu/part.h"

namespace tridrake {

class SplitPart : public NpuPart {
public:
    static constexpr int PIECE =
        512; // tokens. More would not be quicker, and a batch has to end before a read can be stopped

    // gpu_attention: the attention of the sparse layers runs on the GPU, with their cache in the GPU's memory; the NPU
    // keeps everything else and its own cache is not allocated (--gpu-attn).
    explicit SplitPart(bool gpu_attention = false, bool gpu_attn_q4 = false)
        : gpu_attention(gpu_attention), gpu_attn_q4(gpu_attn_q4) {
        weights.routed = false;
        state.no_cache = gpu_attention;
    }

    const char* run(LayerGraph::Batch b, const Results& results) override;

    int most() const override { return 2 * piece(); }

    size_t gpu_bytes() const { return gpu ? gpu->bytes : 0; }

    void compute_on(Engine& e) override {
        engine = &e;
        experts = std::make_unique<ExpertBatch>(e, piece());
    }

private:
    static int piece(); // TRIDRAKE_PIECE
    std::unique_ptr<LayerGraph> make_graph() override;
    const char* take_working_memory() override;
    bool before_close() override;

    const char* measure(size_t& size) override { return npu->measure(size, &pieces[0]); }

    int fresh_rows(int rows) override { return gpu_attention ? 0 : NpuPart::fresh_rows(rows); }
    // with --gpu-attn the cache is in the GPU's memory, which the CPU sees too: the writer uses it in place
    bool cache_lendable() const override { return gpu_attention || NpuPart::cache_lendable(); }

    size_t beside() const override { return 2 * LayerGraph::Piece::bytes(piece()); }

    const char* both(int count, const Results& results, int wanted);

    LayerGraph::Piece pieces[2];
    Engine* engine = nullptr;
    std::unique_ptr<ExpertBatch> experts;
    bool gpu_attention = false, gpu_attn_q4 = false;
    std::unique_ptr<GpuAttn> gpu; // nullptr until the first batch
    const char* open_gpu();
    std::string gpu_error; // why the GPU's attention could not be opened
};

} // namespace tridrake
