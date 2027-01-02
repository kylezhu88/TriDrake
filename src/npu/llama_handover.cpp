// The hand-over: the CPU engine takes over a conversation that the NPU has read.
//
// Keys and values need no copy: from the first hand-over on the engine works in llama.cpp's own cache tensors, which lie in ordinary RAM that
// the NPU has mapped. What is copied is the part of fixed size (DeltaNet matrices and convolution histories) and the index keys, 128 values
// per token and layer, which the engine keeps pooled by blocks of four. Every size is checked; an unexpected layout fails the hand-over.
#include "npu/llama_reader.h"
#include <algorithm>
#include <cstring>
#include <functional>

namespace tridrake {
namespace {

// reads the saved state piece by piece; after the first short read everything fails
struct Input {
    const uint8_t *p, *end;
    bool ok = true;

    const uint8_t* take(size_t n) {
        if (size_t(end - p) < n) {
            ok = false;
            p = end;
            return nullptr;
        }
        p += n;
        return p - n;
    }

    template <class T> T get() {
        T v{};
        if (auto q = take(sizeof(T))) memcpy(&v, q, sizeof v);
        return v;
    }
};

constexpr int CONV = 8192;                                              // channels of the short convolutions
constexpr size_t CONV_BYTES = 3 * CONV * 4, NGRAM_BYTES = 9 * CONV * 4; // their histories: 3 and 9 tokens
constexpr size_t DELTA_BYTES = size_t(Engine::STATE_HEADS) * Engine::DIM * Engine::DIM * 4;

// llama.cpp keeps a history as [channel][token], the engine as [position % RING][channel]
void unpack_history(const uint8_t* from, int tokens, int n, float* ring) {
    for (int k = 0; k < tokens; ++k) {
        float* o = ring + size_t((n - tokens + k) & (Engine::RING - 1)) * CONV;
        for (int i = 0; i < CONV; ++i) memcpy(o + i, from + (size_t(i) * tokens + k) * 4, 4);
    }
}

} // namespace

const char* LlamaReader::find_cache() {
    auto tensors = (int (*)(llama_context*, ggml_tensor**, ggml_tensor**, ggml_tensor**, int))(void*) GetProcAddress(
        GetModuleHandleA("llama.dll"), "tridrake_cache_tensors");
    in_order =
        (bool (*)(llama_context*, int))(void*) GetProcAddress(GetModuleHandleA("llama.dll"), "tridrake_cache_in_order");
    if (!tensors || !in_order) return "this llama.dll lacks TriDrake's additions (third_party/patches)";
    ggml_tensor *k[N_SPARSE], *v[N_SPARSE], *index[N_SPARSE];
    if (tensors(c, k, v, index, N_SPARSE) != N_SPARSE) return "the cache has an unexpected number of layers";
    cache.rows = (int) k[0]->ne[1];
    auto fits = [&](const ggml_tensor* t, int64_t width) {
        return t->type == GGML_TYPE_Q8_0 && t->ne[0] == width && t->ne[1] == cache.rows && t->ne[2] == 1 && t->data &&
               t->nb[1] == size_t(width) / 32 * Q80_BYTES;
    };
    for (int a = 0; a < N_SPARSE; ++a) {
        if (!fits(k[a], N_KV_HEAD * HEAD_DIM) || !fits(v[a], N_KV_HEAD * HEAD_DIM) || !fits(index[a], 2 * Engine::DIM))
            return "the cache has an unexpected layout";
        cache.k[a] = (uint8_t*) k[a]->data;
        cache.v[a] = (uint8_t*) v[a]->data;
        cache.index[a] = (const uint8_t*) index[a]->data;
    }
    return nullptr;
}

bool LlamaReader::give(Engine& e, Drafter* d) {
    Session::Use use(session);
    const int n = (int) seen.size();
    double t = now_ms();
    if (n < 1 || n > e.ctx || n > cache.rows) return fail("the text does not fit into the engine's context");
    if (user && user->wrote_from < n) return fail("the engine has overwritten the text");
    if (!in_order(c, n)) return fail("the cache rows are not in the order of the text");

    // the recurrent part alone: llama.cpp leaves out keys, values and index keys with this flag
    constexpr llama_state_seq_flags PART = LLAMA_STATE_SEQ_FLAGS_PARTIAL_ONLY;
    state.resize(llama_state_seq_get_size_ext(c, 0, PART));
    bytes = llama_state_seq_get_data_ext(c, state.data(), state.size(), 0, PART);
    if (!bytes) return fail("no state");
    save_ms = now_ms() - t;

    t = now_ms();
    e.team.idle();
    std::vector<std::function<void()>> work;
    Input s{state.data(), state.data() + bytes};
    s.get<uint32_t>(); // file mark
    s.get<int32_t>();  // sequence
    if (s.get<uint32_t>() != 1 || s.get<int32_t>() != n - 1) return fail("recurrent cell");
    s.take(size_t(s.get<uint32_t>()) * 4);
    if (s.get<uint32_t>() != 0 || s.get<uint32_t>() != N_LAYER) return fail("recurrent header");
    for (int l = 0; l < N_LAYER; ++l) {
        if (is_sparse(l)) continue;
        if (s.get<int32_t>() != GGML_TYPE_F32 || s.get<uint64_t>() != CONV_BYTES) return fail("conv history");
        if (const uint8_t* from = s.take(CONV_BYTES))
            work.push_back([=, &e] { unpack_history(from, 3, n, e.conv_ring + size_t(l) * Engine::RING * CONV); });
        if (l == 1) {
            if (s.get<uint64_t>() != NGRAM_BYTES) return fail("n-gram conv history");
            if (const uint8_t* from = s.take(NGRAM_BYTES))
                work.push_back([=, &e] { unpack_history(from, 9, n, e.ngram_ring.p); });
        }
    }
    for (int l = 0; l < N_LAYER; ++l) {
        if (is_sparse(l)) continue;
        if (s.get<int32_t>() != GGML_TYPE_F32 || s.get<uint64_t>() != DELTA_BYTES) return fail("DeltaNet state");
        if (const uint8_t* from = s.take(DELTA_BYTES))
            work.push_back(
                [=, &e] { memcpy(e.delta_state + size_t(l - l / 4) * (DELTA_BYTES / 4), from, DELTA_BYTES); });
    }
    if (!s.ok || s.p != s.end) return fail("the state has an unexpected size");

    // index keys: rows of 256 values, of which the first 128 are the raw key of the token.
    constexpr int PART_BLOCKS = 1024;
    for (int a = 0; a < N_SPARSE; ++a) {
        auto raw = [this, a](int p, float* o) {
            row8_to_float(cache.index[a] + size_t(p) * (2 * Engine::DIM / 32 * Q80_BYTES), o, Engine::DIM);
        };
        for (int b0 = 0; b0 < n / BLOCK; b0 += PART_BLOCKS)
            work.push_back([=, &e] {
                for (int b = b0; b < std::min(n / BLOCK, b0 + PART_BLOCKS); ++b) {
                    float x[Engine::DIM], sum[Engine::DIM] = {};
                    for (int p = b * BLOCK; p < b * BLOCK + BLOCK; ++p) {
                        raw(p, x);
                        for (int i = 0; i < Engine::DIM; ++i) sum[i] += x[i];
                    }
                    e.pool_key(a, b, sum);
                }
            });
        for (int p = n / BLOCK * BLOCK; p < n; ++p)
            raw(p, e.index_raw + (size_t(a) * Engine::RING + (p & (Engine::RING - 1))) * Engine::DIM);
    }
    std::atomic<size_t> next{0};
    std::vector<std::thread> th;
    for (int k = 0; k < 6; ++k)
        th.emplace_back([&] {
            for (size_t i; (i = next++) < work.size();) work[i]();
        });
    for (auto& x : th) x.join();

    if (!e.cache.uses(cache.k[0])) {
        if (e.cache_moves) e.cache_moves();
        e.cache.attach(cache.k, cache.v, cache.rows, false); // llama.cpp's cache is Q8_0
        e.wrote_from = INT_MAX; // what it wrote before went into its own memory
        user = &e;
    }
    const float* lg = llama_get_logits_ith(c, -1);
    if (!lg) return fail("no logits");
    memcpy(e.logits.p, lg, N_VOCAB * sizeof(float));
    e.next[0] = int(std::max_element(lg, lg + N_VOCAB) - lg);
    e.nextv[0] = lg[e.next[0]];
    e.taken(seen.data(), n);
    fill_ms = now_ms() - t;

    t = now_ms();
    if (d) give_features(*d);
    draft_ms = now_ms() - t;
    return true;
}

} // namespace tridrake
