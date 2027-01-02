#include "gpu/attn.h"
#include "npu/graph.h"

namespace tridrake {

const char* GpuAttn::open(const Model& M, int rows_, int most_, ggml_type cache_type) {
    close();
    state.cache_type = cache_type;
    device = gpu_device(problem);
    if (!device.dev) return problem;
    rows = rows_;
    most = std::max(rows_, most_);
    for (int l = 0; l < N_LAYER; ++l) {
        if (!is_sparse(l)) continue;
        if (const char* s = weights.load_attention(M, device, l)) return s;
    }
    if (const char* s = state.allocate(device, rows, 0, 0, N_LAYER, 0, most)) return s;
    backend = ggml_backend_dev_init(device.dev, nullptr);
    if (!backend) return "no GPU backend";
    graph = std::make_unique<LayerGraph>(backend, weights, state, NpuGraph::MAX_TOKENS);
    bytes = weights.bytes + state.bytes + state.bytes_outside;
    return nullptr;
}

void GpuAttn::close() {
    graph.reset();
    state.release();
    weights.release();
    if (backend) ggml_backend_free(backend);
    backend = nullptr;
    bytes = 0;
    rows = most = 0;
}

const char* GpuAttn::resize(int n) {
    if (!graph) return "no GPU graph";
    if (const char* s = state.resize(device, n)) return s;
    rows = n;
    return nullptr;
}

const char* GpuAttn::run(int l, const float* mixed, int tokens, int at, const std::shared_ptr<const Positions>& where,
                         float* out) {
    if (!graph) return "no GPU graph";
    if (at + tokens > state.rows) return "the text does not fit into the GPU's cache";
    const char* s = graph->attention_only(l, mixed, tokens, at, where, out);
    return s;
}

} // namespace tridrake
