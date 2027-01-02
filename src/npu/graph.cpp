#include "npu/graph.h"
#include "gpu/attn.h"
#include "base/clock.h"
#include <algorithm>
#include <atomic>
#include <cmath>
#include <cstring>
#include <thread>

namespace tridrake {

constexpr ggml_fp16_t ZERO = 0, NEVER = 0xFC00; // what a mask adds to a score

// The CPU's share of a batch: a few milliseconds at a time, between two graphs.
template <class F> static void on_threads(int count, F&& f) {
    std::atomic<int> next{0};
    auto work = [&] {
        for (int i; (i = next++) < count;) f(i);
    };
    std::vector<std::thread> th;
    for (int k = 1; k < std::min(4, count); ++k) th.emplace_back(work);
    work();
    for (auto& x : th) x.join();
}

NpuGraph::~NpuGraph() {
    if (carry) ggml_backend_buffer_free(carry);
}

void NpuGraph::begin() {
    LayerGraph::begin();
    store_rows = nullptr;
    slack = 0;
    fresh = -1;
    carried = nullptr;
}

const char* NpuGraph::prepare() {
    blocks_per_group = 0;
    groups.clear();
    merged.clear();
    if (!carry && carry_bytes()) {
        carry = ggml_backend_buft_alloc_buffer(ggml_backend_get_default_buffer_type(device), carry_bytes());
        if (!carry) return "no memory between the graphs";
    }
    return nullptr;
}

// ---- sparse-attention layers

void NpuGraph::mask_inputs() {
    store_rows = sp.rows;
    if (S.outside()) {
        std::vector<int> from_zero(n);
        for (int i = 0; i < n; ++i) from_zero[i] = i;
        store_rows = input(GGML_TYPE_I32, n, 1, from_zero);
    }
    if (!gathers()) return LayerGraph::mask_inputs();
    // One table for all groups: from one group to the next, every query sees GROUP / BLOCK blocks more, so a group's mask is the same table
    // seen from another column.
    slack = (n + GROUP - 1) / GROUP * (GROUP / BLOCK);
    const int wide = sp.blocks + slack;
    sp.block_mask = input(GGML_TYPE_F16, wide, GROUP, nullptr);
    inputs.back().write = [wide, slack = slack,
                           at = pos](void* to) { // 17 MB at 512K tokens, for each of the ten graphs
        auto* row = (ggml_fp16_t*) to;
        for (int r = 0; r < GROUP; ++r, row += wide) {
            const int seen = (at + r + 1) / BLOCK + slack;
            std::fill_n(row, seen, ZERO);
            std::fill_n(row + seen, wide - seen, NEVER);
        }
    };
}

ggml_tensor* NpuGraph::choose(ggml_tensor* queries, int l, int first) {
    if (!gathers()) return LayerGraph::choose(queries, l, first);
    pick(add(queries), l, first);
    return nullptr;
}

void NpuGraph::store(int a, ggml_tensor* keys, ggml_tensor* values) {
    if (S.outside()) fresh = a;
    add(ggml_set_rows(c, S.outside() ? S.fresh_keys : S.keys[a], keys, store_rows));
    add(ggml_set_rows(c, S.outside() ? S.fresh_values : S.values[a], values, store_rows));
}

bool NpuGraph::before_attention(std::initializer_list<ggml_tensor**> live) {
    if (!gathers()) return true;
    if (!cut(live)) return false;
    sparse_inputs();
    return true;
}

ggml_tensor* NpuGraph::attend(ggml_tensor* queries, ggml_tensor* mask, int l, int first) {
    return gathers() ? attend_to_picks(queries, l, first) : LayerGraph::attend(queries, mask, l, first);
}

// The sparse layer's attention is computed on the GPU: the graph is cut with the mixed stream copied into the memory
// that outlives it, the GPU reads it there and writes the result behind it, and the next graph goes on with that.
ggml_tensor* NpuGraph::elsewhere(Mix& m, ggml_tensor*& streams, int l, int first) {
    if (!gpu) return nullptr;
    if (!cut({&streams, &m.inject, &m.x})) return nullptr;
    const size_t at = carry_bytes() - size_t(N_EMBD) * max_tokens * sizeof(float);
    if (!carried) {
        carried = ggml_new_tensor_1d(c, GGML_TYPE_F32, carry_bytes() / sizeof(float));
        ggml_backend_tensor_alloc(carry, carried, ggml_backend_buffer_get_base(carry));
    }
    ggml_tensor* y = ggml_view_2d(c, carried, N_EMBD, n, size_t(N_EMBD) * sizeof(float), at);
    if (is_measuring()) return first ? ggml_view_2d(c, y, N_EMBD, n - first, y->nb[1], first * y->nb[1]) : y; // nothing runs yet
    if (const char* s = gpu->run(l, (const float*) m.x->data, n, pos, where, (float*) y->data)) {
        if (err.empty()) err = s;
        return nullptr;
    }
    return first ? ggml_view_2d(c, y, N_EMBD, n - first, y->nb[1], first * y->nb[1]) : y;
}

// Every group of queries scores all finished blocks and picks its best. The score table of the whole batch at once would be large and slow.
void NpuGraph::pick(ggml_tensor* queries, int l, int first) {
    constexpr int DIM = DeviceState::DIM;
    ggml_tensor* index = S.index[l / 4];
    ggml_tensor* keys = ggml_view_3d(c, index, DIM, 1, sp.blocks, index->nb[1], index->nb[1], 0);
    ggml_tensor* one =
        add(ggml_fill(c, ggml_new_tensor_2d(c, GGML_TYPE_F32, INDEX_HEADS, GROUP), 1.f / std::sqrt((float) DIM)));
    // groups keep their places in the batch, because the mask table is made for them
    for (int g = first / GROUP; g * GROUP < n; ++g) {
        const int from = std::max(first, g * GROUP), count = std::min(n, (g + 1) * GROUP) - from, row = from % GROUP;
        ggml_tensor* q =
            ggml_view_3d(c, queries, DIM, INDEX_HEADS, count, queries->nb[1], queries->nb[2], from * queries->nb[2]);
        const size_t column = slack - g * (GROUP / BLOCK);
        ggml_tensor* mask = ggml_view_2d(c, sp.block_mask, sp.blocks, count, sp.block_mask->nb[1],
                                         row * sp.block_mask->nb[1] + column * sizeof(ggml_fp16_t));
        ggml_tensor* score =
            ggml_lightning_indexer(c, q, keys, ggml_view_2d(c, one, INDEX_HEADS, count, one->nb[1], 0), mask);
        Group k;
        k.first = from;
        k.count = count;
        k.each = std::min(sp.blocks, N_PICK);
        k.top = add(ggml_top_k(c, score, k.each));
        ggml_set_output(k.top);
        groups.push_back(std::move(k));
    }
}

// Each group fetches its blocks from the cache and attends to them.
ggml_tensor* NpuGraph::attend_to_picks(ggml_tensor* queries, int l, int first) {
    constexpr int WIDE = N_Q_HEAD * HEAD_DIM;
    // the same bytes under another type
    auto as = [&](ggml_tensor* t, ggml_type type, int64_t x, int64_t y, int64_t z) {
        ggml_tensor* v = ggml_new_tensor_3d(c, type, x, y, z);
        v->op = GGML_OP_VIEW;
        v->src[0] = t;
        v->view_src = t->view_src ? t->view_src : t;
        v->view_offs = t->view_offs;
        if (v->view_src->data) v->data = (char*) v->view_src->data + v->view_offs;
        return v;
    };
    auto fetch = [&](ggml_tensor* cache, ggml_tensor* blocks) { // [HEAD_DIM, rows, heads]
        const int64_t words = BLOCK * cache->nb[1] / sizeof(int32_t), rows = blocks->ne[0] * BLOCK;
        ggml_tensor* t = add(ggml_get_rows(c, as(cache, GGML_TYPE_I32, words, S.rows / BLOCK, 1), blocks));
        return ggml_permute(c, as(t, cache->type, HEAD_DIM, N_KV_HEAD, rows), 0, 2, 1, 3);
    };
    ggml_tensor* out = placed(carry_bytes() - size_t(WIDE) * max_tokens * sizeof(float), WIDE, n - first, 1);
    size_t blocks = 0;
    for (Picks& each : merged) {
        // the mask is written when this graph is complete, so it keeps what it needs
        auto held = std::make_shared<const Picks>(std::move(each));
        const Picks& k = *held;
        blocks += k.blocks.size();
        std::vector<int> ids = k.blocks;
        ids.resize(k.fetched(), ids.back());
        ggml_tensor* rows = input(GGML_TYPE_I32, ids.size(), 1, ids);
        ggml_tensor* mask = input(GGML_TYPE_F16, ids.size() * BLOCK, k.count, nullptr);
        inputs.back().write = [held, at = pos](void* to) {
            held->write_mask(at, (ggml_fp16_t*) to);
        };
        ggml_tensor* q = ggml_view_3d(c, queries, HEAD_DIM, N_Q_HEAD, k.count, queries->nb[1], queries->nb[2],
                                      k.first * queries->nb[2]);
        ggml_tensor *keys = fetch(S.keys[l / 4], rows), *values = fetch(S.values[l / 4], rows);
        ggml_tensor* y = ggml_flash_attn_ext(c, ggml_permute(c, q, 0, 2, 1, 3), keys, values, mask,
                                             1.f / std::sqrt((float) HEAD_DIM), 0, 0);
        ggml_prec_set_acc(y, GGML_PREC_F32);
        add(ggml_cpy(c, ggml_reshape_2d(c, y, WIDE, k.count),
                     ggml_view_2d(c, out, WIDE, k.count, out->nb[1], (k.first - first) * out->nb[1])));
    }
    if (!merged.empty()) blocks_per_group = double(blocks) / merged.size();
    merged.clear();
    return out;
}

// ---- from one graph to the next

// Memory that outlives a graph: the streams, how the layer's output is shared among them, queries with gates, and the attention's result.
size_t NpuGraph::carry_bytes() const {
    const size_t row = N_EMBD * N_STREAM + 32 + 2 * N_Q_HEAD * HEAD_DIM + N_Q_HEAD * HEAD_DIM;
    // the tensors a cut hands on, and with the GPU attention the result it writes behind them
    const size_t live = (ever_gathers() || gpu) ? row * max_tokens * sizeof(float) : 0;
    const size_t y = gpu ? size_t(N_EMBD) * max_tokens * sizeof(float) : 0;
    return live + y;
}

// Always a view: the library sizes a plain tensor of several rows as if it were stored in tiles, and streams four rows high count
// eight times their number of rows. A tensor of one dimension is spared that, and so are views.
ggml_tensor* NpuGraph::placed(size_t at, int64_t a, int64_t b, int64_t d) {
    if (!carried) {
        carried = ggml_new_tensor_1d(c, GGML_TYPE_F32, carry_bytes() / sizeof(float));
        ggml_backend_tensor_alloc(carry, carried, ggml_backend_buffer_get_base(carry));
    }
    const size_t row = a * sizeof(float);
    if (at + row * b * d > carry_bytes()) {
        if (err.empty())
            err = "no room between the graphs for " + std::to_string(a) + " x " + std::to_string(b) + " x " +
                  std::to_string(d) + " at " + std::to_string(at) + " of " + std::to_string(carry_bytes());
        at = 0;
    }
    return ggml_view_3d(c, carried, a, b, d, row, row * b, at);
}

bool NpuGraph::cut(std::initializer_list<ggml_tensor**> live) {
    struct Place {
        int64_t a, b, d;
        size_t at;
    };

    std::vector<Place> places;
    size_t at = 0;
    for (ggml_tensor** t : live) {
        const Place p{(*t)->ne[0], (*t)->ne[1], (*t)->ne[2], at};
        add(ggml_cpy(c, *t, placed(p.at, p.a, p.b, p.d)));
        places.push_back(p);
        at += (size_t(p.a * p.b * p.d) * sizeof(float) + 4095) & ~size_t(4095);
    }
    if (!finish()) return false;
    begin();
    auto p = places.begin();
    for (ggml_tensor** t : live) {
        *t = placed(p->at, p->a, p->b, p->d);
        ++p;
    }
    return true;
}

// what the next graph of the batch has to expect from this one, which does not run
void NpuGraph::measured() {
    // As many blocks as a group can have. A group that needs more is split, and then both halves can have that many.
    const int parts = sp.blocks > MAX_BLOCKS ? 2 : 1;
    for (Group& k : groups)
        for (int i = 0; i < parts; ++i) {
            Picks most;
            most.first = k.first + k.count * i / parts;
            most.count = k.first + k.count * (i + 1) / parts - most.first;
            if (!most.count) continue;
            most.blocks.resize(std::min(sp.blocks, MAX_BLOCKS));
            merged.push_back(std::move(most));
        }
    groups.clear();
}

void NpuGraph::fill_inputs() {
    std::vector<const Filling*> large;
    for (const Filling& f : inputs) {
        if (!f.t->data) continue;
        if (f.write)
            large.push_back(&f);
        else
            ggml_backend_tensor_set(f.t, f.data ? f.data : f.own.data(), 0, ggml_nbytes(f.t));
    }
    if (!large.empty()) on_threads((int) large.size(), [&](int i) { large[i]->write(large[i]->t->data); });
}

// what the CPU does with a graph's results before the next one: new rows into the cache, picks into lists
void NpuGraph::collect() {
    if (fresh >= 0 && !trial) S.store(fresh, pos, n);
    const double t = now_ms();
    std::vector<std::vector<Picks>> done(groups.size());
    on_threads((int) groups.size(), [&](int i) {
        thread_local std::vector<int> where;
        Group& k = groups[i];
        k.best.resize(size_t(k.count) * k.each);
        memcpy(k.best.data(), k.top->data, ggml_nbytes(k.top)); // not through the library: only one thread may be in it
        done[i] = merge(std::move(k), pos, MAX_BLOCKS, where);
    });
    groups.clear();
    for (auto& d : done)
        for (Picks& k : d) merged.push_back(std::move(k));
    pick_ms += now_ms() - t;
}

// two batches can need the most: the last one that fits, and the last one that goes over the whole cache with a mask
std::vector<int> NpuGraph::largest() const {
    std::vector<int> ends{S.rows};
    if (!S.outside() && gather_from > 0 && gather_from < S.rows) ends.push_back(gather_from);
    return ends;
}

const char* NpuGraph::measure(size_t& size, Piece* apart) {
    const char* s = LayerGraph::measure(size, apart);
    size += carry_bytes();
    return s;
}

} // namespace tridrake
