// The attention of the sparse layers on the GPU, for the split reader (npu/split_part.h): the CPU computes the routed
// experts, the NPU everything else, and the GPU the attention of the ten sparse layers, with their cache in its own
// memory. The NPU's address window is too small for a long text's cache, and the GPU's memory is not.
//
// Each sparse layer is one graph on the GPU: the mixed stream of the layer comes in ([tokens][N_EMBD]) and its
// attention output goes out. The weights are the layer's own attn_* and indexer.* tensors, loaded here.
#pragma once
#include "accel/graph.h"
#include "gpu/device.h"

namespace tridrake {

class GpuAttn {
public:
    ~GpuAttn() { close(); }

    // rows: tokens the cache holds now; most: how far it can grow. Loads the attention weights of the sparse layers.
    // cache_type: GGML_TYPE_Q8_0 or GGML_TYPE_Q4_0 for keys and values
    const char* open(const Model& M, int rows, int most, ggml_type cache_type = GGML_TYPE_Q8_0);
    void close();

    // tokens [at, at + tokens) of layer l: the mixed stream in, the attention output out ([tokens][N_EMBD] each)
    const char* run(int l, const float* mixed, int tokens, int at, const std::shared_ptr<const Positions>& where,
                    float* out);

    // the cache can grow to `most` rows: copies what is there, see DeviceState::resize
    const char* resize(int rows);

    size_t bytes = 0; // weights, cache and the graph's working memory
    int rows = 0, most = 0;

    // the cache lives here: keys, values and index in the GPU's memory (accel/state.h), which the CPU sees too
    DeviceState& cache_state() { return state; }

private:
    Device device;
    ggml_backend_t backend = nullptr;
    DeviceWeights weights;
    DeviceState state;
    std::unique_ptr<LayerGraph> graph;
    const char* problem = "no GPU";
};

} // namespace tridrake
