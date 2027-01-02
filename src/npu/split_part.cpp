#include "npu/split_part.h"
#include "accel/reader.h"
#include "base/options.h"
#include <algorithm>
#include <cstdio>
#define NOMINMAX
#include <windows.h>
#include <semaphore>
#include <thread>

namespace tridrake {

int SplitPart::piece() {
    static const int most = std::clamp(env_int("TRIDRAKE_PIECE", PIECE), 32, NpuGraph::MAX_TOKENS) / 32 * 32;
    return most;
}

std::unique_ptr<LayerGraph> SplitPart::make_graph() {
    // here and not with the first batch: the engine is handed the cache right after open(), before the first batch
    if (gpu_attention && !gpu)
        if (const char* s = open_gpu()) gpu_error = s;
    auto made = make_npu_graph(piece());
    if (gpu) npu->gpu = gpu.get();
    return made;
}

// The GPU's attention opens with the first batch: its cache is as long as the NPU's state.
const char* SplitPart::open_gpu() {
    if (gpu) return nullptr;
    auto made = std::make_unique<GpuAttn>();
    // Q4_0 keys and values when Q8_0 would not fit in what is free: the cache is in ordinary memory too
    const size_t q8 = size_t(state.rows) * 2 * N_SPARSE * ggml_row_size(GGML_TYPE_Q8_0, N_KV_HEAD * HEAD_DIM);
    MEMORYSTATUSEX mem{sizeof(mem)};
    GlobalMemoryStatusEx(&mem);
    const bool tight = gpu_attn_q4 || q8 + (size_t(3) << 30) > mem.ullAvailPhys; // keep 3 GiB free
    if (const char* s = made->open(*model, state.rows, state.most, tight ? GGML_TYPE_Q4_0 : GGML_TYPE_Q8_0)) return s;
    gpu = std::move(made);
    // The cache lies in the GPU's memory, which the CPU sees too: the reader's state points at those tensors, so the
    // writer and hand_over() find keys, values and index where they expect them (accel/graph_reader.cpp).
    DeviceState& held = gpu->cache_state();
    for (int a = 0; a < N_SPARSE; ++a) {
        state.keys[a] = held.keys[a];
        state.values[a] = held.values[a];
        state.index[a] = held.index[a];
        state.index_raw[a] = held.index_raw[a];
    }
    return nullptr;
}

const char* SplitPart::take_working_memory() {
    if (!gpu_error.empty()) return gpu_error.c_str();
    for (LayerGraph::Piece& p : pieces)
        if (const char* s = p.allocate(backend, piece())) return s;
    return NpuPart::take_working_memory();
}

bool SplitPart::before_close() {
    for (LayerGraph::Piece& p : pieces) p.release();
    gpu.reset();
    return true;
}

const char* SplitPart::run(LayerGraph::Batch b, const Results& r) {
    // so few tokens are not worth cutting: twice the graphs, and each half costs the CPU nearly as much as the whole
    constexpr int ALONE = 128;
    Session::Use use(*session);
    if (!experts && !graph->trial) return "nobody computes the experts";
    if (gpu_attention) {
        if (const char* s = open_gpu()) return s;
        npu->gpu = gpu.get();
    }
    if (b.streams || b.out || b.taps) return "this reader has no separate layers";
    const LayerGraph::Batch whole = b;
    if (whole.logits) r.logits->clear();
    for (int at = 0; at < whole.n;) {
        const int left = std::min(most(), whole.n - at);
        const int first = left <= ALONE ? left : (left / 2 + 31) / 32 * 32; // the NPU's tiles are 32 rows high
        int count = 0;
        for (int from = 0; from < left; from += b.n, ++count) {
            b.pos = whole.pos + at + from;
            b.n = count ? left - first : first;
            if (whole.embedding) b.embedding = whole.embedding + size_t(at + from) * N_EMBD;
            if (whole.ngram) b.ngram = whole.ngram + size_t(at + from) * N_EMBD;
            // the logits may be wanted for more tokens than the last piece has
            const int behind = whole.n - at - from - b.n;
            b.logits = std::clamp(whole.logits - behind, 0, b.n);
            b.features = r.wanted > behind;
            pieces[count].b = b;
            pieces[count].layer = pieces[count].rows = 0;
        }
        if (const char* s = both(count, r, r.wanted - (whole.n - at - left))) return s;
        at += left;
    }
    return nullptr;
}

// The NPU has a thread of its own for this batch, which works for the caller: that one holds the lock of the library meanwhile. The caller leads
// the engine's threads, as it does when the engine computes.
// Step k is layer k / count of piece k % count, for both. The NPU's step k needs the experts of step k - count, the CPU's step k the NPU's.
const char* SplitPart::both(int count, const Results& r, int wanted) {
    std::counting_semaphore<> layers(0), sums(0); // finished steps of the NPU, and of the CPU
    std::atomic<const char*> error{nullptr};
    double npu_ms = 0, build_ms = 0, npu_waits = 0;
    std::thread npu([&] {
        for (int k = 0; k < count * (N_LAYER + 1); ++k) {
            LayerGraph::Piece& p = pieces[k % count];
            const double t = now_ms();
            if (k >= count) sums.acquire();
            npu_waits += now_ms() - t;
            if (error) return;
            if (p.layer == N_LAYER && !p.rows) continue; // nobody wants its logits
            const int layer = p.layer;
            if (const char* s = graph->advance(p)) error = s;
            npu_ms += graph->run_ms;
            build_ms += graph->build_ms + graph->pick_ms;
            layers.release();
            if (error) return;
            for (int f = 0; p.b.features && f < Reader::FEATURES; ++f) {
                if (Reader::feature_layer(f) != layer) continue;
                const int behind = k % count == count - 1 ? 0 : pieces[1].b.n, rows = std::min(wanted - behind, p.b.n);
                const size_t had = r.features[f].size();
                r.features[f].resize(had + size_t(rows) * N_EMBD);
                graph->features(f, p.b.n - rows, rows, &r.features[f][had]);
            }
        }
    });
    double cpu_ms = 0;
    const double begun = now_ms();
    for (int k = 0; k < count * N_LAYER; ++k) {
        layers.acquire();
        if (error) break;
        LayerGraph::Piece& p = pieces[k % count];
        const double t = now_ms();
        if (graph->trial)
            std::fill_n(p.routed(), size_t(p.rows) * N_EMBD, 0.f);
        else if (p.rows && !experts->run(k / count, p.rows, p.mixed(), p.ids.data(), p.share.data(), p.routed()))
            error = "the NPU names experts that do not exist";
        cpu_ms += now_ms() - t;
        sums.release();
        if (error) break;
    }
    npu.join();
    for (int k = 0; k < count && !error; ++k) {
        const LayerGraph::Piece& p = pieces[k];
        if (!p.b.logits) continue;
        const size_t had = r.logits->size();
        r.logits->resize(had + size_t(p.b.logits) * N_VOCAB);
        if (!graph->trial) engine->score(p.streams(), p.b.logits, r.logits->data() + had);
    }
    spent_ms += now_ms() - begun;
    if (getenv("TRIDRAKE_TRACE"))
        fprintf(
            stderr,
            "  at %d: %d pieces in %.0f ms: CPU %.0f ms, NPU %.0f ms and %.0f ms for its graphs; it waited %.0f ms\n",
            pieces[0].b.pos, count, now_ms() - begun, cpu_ms, npu_ms, build_ms, npu_waits);
    return error;
}

} // namespace tridrake
