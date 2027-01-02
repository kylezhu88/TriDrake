// The layers for GenieX's signed NPU library (docs/NPU.md).
//
// Its attention goes over the whole cache, picked or not, and its working memory shares one small address window. So on long texts a batch is
// cut into one graph per sparse layer. Between two graphs the CPU merges the picks of neighbouring queries, and the next graph fetches only
// the blocks that a group of them picked.
#pragma once
#include "accel/graph.h"
#include "npu/picks.h"

namespace tridrake {

class GpuAttn;

class NpuGraph : public LayerGraph {
public:
    // The library wants room for a whole convolution in the NPU's 8 MB of fast memory, even where it then works piece by piece. That ends at
    // about 1,580 tokens, and beyond it the library aborts the program.
    static constexpr int MAX_TOKENS = 1568; // full rows of tiles, which are 32 high

    NpuGraph(ggml_backend_t npu, const DeviceWeights& weights, DeviceState& state, int max_tokens = MAX_TOKENS)
        : LayerGraph(npu, weights, state, max_tokens) {}

    ~NpuGraph() override;

    // Attention of the sparse layers on the GPU (gpu/attn.h): the NPU hands the mixed stream over and takes the result
    // back. nullptr: the NPU computes it.
    GpuAttn* gpu = nullptr;

    // From this many cached tokens on, sparse attention fetches only the blocks that were picked. Before that it is as quick to go over
    // the whole cache with a mask. Fetching needs the CPU in between, which cuts the batch into one graph per sparse layer. A cache outside
    // the address window needs that cut anyway, so there every batch fetches.
    int gather_from = 28672;

    const char* measure(size_t& size, Piece* apart = nullptr) override;

    size_t working_bytes() const override { return LayerGraph::working_bytes() + carry_bytes(); }

    double blocks_per_group = 0; // how many blocks a group of queries fetched in the last run, on average

private:
    const char* prepare() override;
    void begin() override;
    void mask_inputs() override;
    ggml_tensor* choose(ggml_tensor* queries, int l, int first) override;
    void store(int sparse_layer, ggml_tensor* keys, ggml_tensor* values) override;
    bool before_attention(std::initializer_list<ggml_tensor**> live) override;
    ggml_tensor* attend(ggml_tensor* queries, ggml_tensor* mask, int l, int first) override;
    ggml_tensor* elsewhere(Mix& m, ggml_tensor*& streams, int l, int first) override;
    std::vector<int> largest() const override;
    void measured() override;
    void fill_inputs() override;
    void collect() override;

    // ends the graph here and begins the next one, in which these tensors go on
    bool cut(std::initializer_list<ggml_tensor**> live);
    ggml_tensor* placed(size_t at, int64_t a, int64_t b, int64_t d); // a tensor in the memory that outlives a graph
    size_t carry_bytes() const;
    void pick(ggml_tensor* queries, int l, int first);
    ggml_tensor* attend_to_picks(ggml_tensor* queries, int l, int first);

    bool gathers() const { return S.outside() || pos + n > gather_from; }

    bool ever_gathers() const { return S.outside() || S.rows > gather_from; }

    // Consecutive queries that share one fetch. Together they need 7 to 9 times the blocks of one query.
    static constexpr int GROUP = 64, MAX_BLOCKS = 8192;

    struct Group : Picks {
        ggml_tensor* top = nullptr; // where the NPU puts its picks
    };

    std::vector<Group> groups;         // of the graph being built
    std::vector<Picks> merged;         // of the graph before it
    ggml_tensor* store_rows = nullptr; // where the new rows of keys and values go
    int slack = 0;                     // gathering: columns of block_mask beyond the blocks, see mask_inputs
    int fresh = -1;                    // the sparse layer whose new rows this graph leaves for S.store()

    ggml_backend_buffer_t carry = nullptr;
    ggml_tensor* carried = nullptr; // all of `carry`, in the graph being built
};

} // namespace tridrake
