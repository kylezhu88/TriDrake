#include "accel/graph.h"
#include "base/clock.h"
#include <algorithm>
#include <cmath>
#include <cstring>
#include <tuple>

namespace tridrake {

constexpr int MAX_NODES = 8192;
constexpr ggml_fp16_t ZERO = 0, NEVER = 0xFC00; // what a mask adds to a score

LayerGraph::~LayerGraph() {
    if (memory) ggml_gallocr_free(memory);
    if (c) ggml_free(c);
}

// ---- small helpers

void LayerGraph::begin() {
    if (c) ggml_free(c);
    ggml_init_params ip = {ggml_tensor_overhead() * MAX_NODES + ggml_graph_overhead_custom(MAX_NODES, false), nullptr,
                           true};
    c = ggml_init(ip);
    g = ggml_new_graph_custom(c, MAX_NODES, false);
    inputs.clear();
    sp = {};
    out_logits = out_streams = nullptr;
    for (auto& f : out_features) f = nullptr;
}

ggml_tensor* LayerGraph::input(ggml_type type, int64_t a, int64_t b, const void* data) {
    ggml_tensor* t = ggml_new_tensor_2d(c, type, a, b);
    ggml_set_input(t);
    inputs.push_back({t, data, {}, {}});
    return t;
}

ggml_tensor* LayerGraph::add(ggml_tensor* t) {
    ggml_build_forward_expand(g, t);
    return t;
}

ggml_tensor* LayerGraph::keep(ggml_tensor* t, const char* name, int l) {
    if (taps) {
        add(t);
        ggml_set_output(t);
        kept.push_back({t, name, l, {}});
    }
    return t;
}

ggml_tensor* LayerGraph::weight(int l, const char* name) {
    ggml_tensor* t = W.get(l, name);
    if (!t) {
        if (err.empty()) err = std::string("weight not loaded: ") + name + " of layer " + std::to_string(l);
        t = ggml_new_tensor_2d(c, GGML_TYPE_F32, N_EMBD, N_EMBD);
    }
    return t;
}

ggml_tensor* LayerGraph::rms(ggml_tensor* x, ggml_tensor* w) {
    return ggml_mul(c, ggml_rms_norm(c, x, NORM_EPS), w);
}

// the first 64 dimensions of a head, in pairs (i, i + 32), as math/rope.h
ggml_tensor* LayerGraph::rope(ggml_tensor* x, ggml_tensor* positions, bool plain) {
    int turns[4] = {11, 11, 10, 0}; // how many of the 32 pairs follow time, row and column; they alternate
    if (!plain)
        return ggml_rope_multi(c, x, positions, nullptr, 64, turns, GGML_ROPE_TYPE_IMROPE, 1048576, 1e7f, 1, 0, 1, 32,
                               1);
    return ggml_rope_ext(c, x, positions, nullptr, 64, GGML_ROPE_TYPE_NEOX, 1048576, 1e7f, 1, 0, 1, 32, 1);
}

// ---- residual streams

LayerGraph::Mix LayerGraph::mix(ggml_tensor* streams, const char* part, int l) {
    auto w = [&](const char* name) {
        return weight(l, (std::string("hc_") + part + name).c_str());
    };
    ggml_tensor* x = rms(streams, w("_norm.weight")); // [N_EMBD, N_STREAM, n]
    ggml_tensor* low = ggml_scale(
        c, ggml_mul_mat(c, w("_down_inject.weight"), ggml_reshape_2d(c, x, N_EMBD * N_STREAM, n)), 1.f / N_STREAM);
    ggml_tensor* inject = ggml_view_2d(c, low, N_STREAM, n, low->nb[1], N_LOW * sizeof(float));
    ggml_tensor* gate = ggml_mul_mat(c, w("_up.weight"), ggml_silu(c, ggml_view_2d(c, low, N_LOW, n, low->nb[1], 0)));
    ggml_tensor* y = ggml_dsv4_hc_pre_gated(c, x, ggml_reshape_3d(c, gate, N_EMBD, N_STREAM, n), 1.f / N_STREAM);
    return {keep(add(y), "hc_mixed", l), inject};
}

ggml_tensor* LayerGraph::combine(ggml_tensor* streams, ggml_tensor* out, ggml_tensor* inject) {
    return add(ggml_dsv4_hc_post(c, out, streams, ggml_scale(c, ggml_sigmoid(c, inject), 2.f), nullptr));
}

// ---- convolutions

ggml_tensor* LayerGraph::with_history(ggml_tensor* x, ggml_tensor* history) {
    const int64_t tokens = history->ne[0], channels = history->ne[1];
    ggml_tensor* all = add(ggml_concat(c, ggml_reshape_3d(c, history, tokens, channels, 1), ggml_transpose(c, x), 0));
    ggml_tensor* last = ggml_view_3d(c, all, tokens, channels, 1, all->nb[1], all->nb[2], n * sizeof(float));
    add(ggml_cpy(c, last, ggml_reshape_2d(c, history, tokens * channels, 1)));
    return all;
}

// ---- n-gram layer, before layer 1

ggml_tensor* LayerGraph::ngram_layer(ggml_tensor* streams, ggml_tensor* rows) {
    constexpr int WIDE = N_EMBD * N_STREAM, TAPS = 4, STEP = 3;
    auto w = [&](const char* name) {
        return weight(1, name);
    };
    ggml_tensor* key = ggml_mul_mat(c, w("ple_key.weight"), rows);
    ggml_tensor* value = ggml_mul_mat(c, w("ple_value.weight"), rows);
    key = rms(ggml_reshape_3d(c, key, N_EMBD, N_STREAM, n), w("ple_norm_key.weight"));
    ggml_tensor* query = rms(streams, w("ple_norm_query.weight"));

    // one gate per stream: a dot product, its signed square root, a sigmoid
    ggml_tensor* s = ggml_sum_rows(c, ggml_mul(c, key, query));
    s = ggml_scale(c, s, 1.f / std::sqrt((float) N_EMBD));
    ggml_tensor* size = ggml_sqrt(c, ggml_clamp(c, ggml_abs(c, s), 1e-6f, INFINITY));
    ggml_tensor* gate = ggml_sigmoid(c, ggml_mul(c, ggml_sgn(c, s), size));
    value = ggml_repeat_4d(c, ggml_reshape_3d(c, value, N_EMBD, 1, n), N_EMBD, N_STREAM, n, 1);
    ggml_tensor* gated = ggml_mul(c, value, gate);

    // a causal convolution per channel over every third token, as four shifted products; the usual form is slow on the NPU
    ggml_tensor* x = ggml_reshape_3d(c, rms(gated, w("ple_norm_conv.weight")), WIDE, n, 1);
    ggml_tensor* all = with_history(x, S.ngram);
    ggml_tensor* k = w("ple_conv1d.weight"); // [1, WIDE, TAPS]
    ggml_tensor* sum = nullptr;
    for (int i = 0; i < TAPS; ++i) {
        ggml_tensor* shifted = ggml_view_3d(c, all, n, WIDE, 1, all->nb[1], all->nb[2], i * STEP * sizeof(float));
        ggml_tensor* t = ggml_mul(c, shifted, ggml_view_2d(c, k, 1, WIDE, k->nb[1], i * k->nb[2]));
        sum = sum ? ggml_add(c, sum, t) : t;
    }
    ggml_tensor* conv = ggml_silu(c, ggml_cont(c, ggml_permute(c, sum, 1, 0, 2, 3)));
    conv = ggml_reshape_3d(c, conv, N_EMBD, N_STREAM, n);
    return keep(add(ggml_add(c, streams, ggml_add(c, gated, conv))), "after_ple", 1);
}

// ---- DeltaNet layers

ggml_tensor* LayerGraph::deltanet(ggml_tensor* x, int l) {
    constexpr int DIM = DeviceState::DIM, HEADS = DeviceState::HEADS, Q_HEADS = 16, VALUES = DIM * HEADS;
    constexpr int QKV = 2 * DIM * Q_HEADS + VALUES;
    constexpr size_t F = sizeof(float);

    // the three products first: they share their input
    ggml_tensor* qkv = add(ggml_mul_mat(c, weight(l, "attn_qkv.weight"), x));
    ggml_tensor* z = add(ggml_mul_mat(c, weight(l, "attn_gate.weight"), x));
    ggml_tensor* ba = add(ggml_mul_mat(c, weight(l, "ssm_beta_alpha.weight"), x));
    ggml_tensor* beta = ggml_sigmoid(c, ggml_view_4d(c, ba, 1, HEADS, n, 1, F, ba->nb[1], ba->nb[1] * n, 0));
    ggml_tensor* alpha = ggml_view_3d(c, ba, HEADS, n, 1, ba->nb[1], ba->nb[1] * n, HEADS * F);
    ggml_tensor* decay =
        ggml_mul(c, ggml_softplus(c, ggml_add(c, alpha, weight(l, "ssm_dt.bias"))), weight(l, "ssm_a"));
    decay = ggml_reshape_4d(c, decay, 1, HEADS, n, 1);

    ggml_tensor* y = ggml_silu(c, ggml_ssm_conv(c, with_history(qkv, S.conv[l]), weight(l, "ssm_conv1d.weight")));
    const size_t row = QKV * F;
    ggml_tensor* q = ggml_view_4d(c, y, DIM, Q_HEADS, n, 1, DIM * F, row, row * n, 0);
    ggml_tensor* k = ggml_view_4d(c, y, DIM, Q_HEADS, n, 1, DIM * F, row, row * n, DIM * Q_HEADS * F);
    ggml_tensor* v = ggml_view_4d(c, y, DIM, HEADS, n, 1, DIM * F, row, row * n, 2 * DIM * Q_HEADS * F);
    auto unit = [&](ggml_tensor* t) {
        return ggml_scale(c, ggml_rms_norm(c, t, NORM_EPS / DIM), 1.f / std::sqrt((float) DIM));
    };
    q = unit(q);
    k = unit(k);

    ggml_tensor* state = ggml_reshape_4d(c, S.delta[l], DIM, DIM, HEADS, 1);
    ggml_tensor* both =
        ggml_gated_delta_net_ext(c, q, k, v, decay, beta, state, nullptr, nullptr, nullptr, nullptr, false);
    ggml_tensor* out = ggml_view_4d(c, both, DIM, HEADS, n, 1, DIM * F, VALUES * F, VALUES * F * n, 0);
    ggml_tensor* after =
        ggml_view_4d(c, both, DIM, DIM, HEADS, 1, DIM * F, DIM * DIM * F, DIM * DIM * HEADS * F, VALUES * F * n);
    add(ggml_cpy(c, after, ggml_reshape_2d(c, S.delta[l], DIM * DIM * HEADS, 1)));

    out = ggml_mul(c, rms(out, weight(l, "ssm_norm.weight")), ggml_sigmoid(c, ggml_reshape_3d(c, z, DIM, HEADS, n)));
    out = ggml_mul_mat(c, weight(l, "ssm_out.weight"), ggml_reshape_2d(c, out, VALUES, n));
    return keep(out, "linear_attn_out", l);
}

// ---- sparse-attention layers

void LayerGraph::sparse_inputs() {
    sp.cached = std::min(round_context(pos + n), S.rows);
    sp.blocks = sp.cached / BLOCK;
    sp.first_block = pos / BLOCK;
    sp.new_blocks = (pos + n) / BLOCK - sp.first_block;

    std::vector<int> rows(n), block_positions(std::max(1, sp.new_blocks));
    for (int i = 0; i < n; ++i) rows[i] = pos + i;
    for (int b = 0; b < sp.new_blocks; ++b) block_positions[b] = (sp.first_block + b) * BLOCK;
    sp.rows = input(GGML_TYPE_I32, n, 1, rows);
    sp.plain = sp.plain_blocks = true;
    const bool words = !where || where->plain();
    sp.positions = words ? sp.rows : position_input(rows, sp.plain);
    sp.block_positions = words ? input(GGML_TYPE_I32, block_positions.size(), 1, block_positions)
                               : position_input(block_positions, sp.plain_blocks);
    mask_inputs();
}

// the positions of the tokens at these places of the text; plain: all of them are words
ggml_tensor* LayerGraph::position_input(const std::vector<int>& places, bool& plain) {
    const size_t count = places.size();
    std::vector<int> v(4 * count);
    plain = true;
    for (size_t i = 0; i < count; ++i) {
        const Axes a = where->at(places[i]);
        plain = plain && a.plain();
        v[i] = v[3 * count + i] = a.time;
        v[count + i] = a.row;
        v[2 * count + i] = a.column;
    }
    if (plain) v.resize(count);
    return input(GGML_TYPE_I32, v.size(), 1, v);
}

// a token sees the blocks that end with it or before it, and the tokens after the last of them
void LayerGraph::mask_inputs() {
    std::vector<int> block_rows(sp.cached), tail(size_t(BLOCK - 1) * n, sp.cached); // `cached` stands for none
    std::vector<ggml_fp16_t> mask(size_t(sp.blocks) * n, NEVER);
    for (int i = 0; i < sp.cached; ++i) block_rows[i] = i;
    for (int i = 0; i < n; ++i) {
        const int full = (pos + i + 1) / BLOCK;
        std::fill_n(&mask[size_t(i) * sp.blocks], full, ZERO);
        for (int p = full * BLOCK; p <= pos + i; ++p) tail[i * (BLOCK - 1) + p % BLOCK] = p;
    }
    sp.block_rows = input(GGML_TYPE_I32, BLOCK, sp.blocks, block_rows);
    sp.block_mask = input(GGML_TYPE_F16, sp.blocks, n, mask);
    sp.tail_rows = input(GGML_TYPE_I32, BLOCK - 1, n, tail);
}

ggml_tensor* LayerGraph::attention(Mix& m, ggml_tensor*& streams, int l, int first) {
    constexpr int DIM = DeviceState::DIM;
    constexpr size_t F = sizeof(float);
    const int a = l / 4, open = pos % BLOCK; // tokens in the block that the last batch left unfinished
    const bool wanted = first < n;
    ggml_tensor* x = m.x;
    if (!sp.rows) sparse_inputs();

    // the index: the mean of four raw keys per block
    ggml_tensor* raw = add(ggml_mul_mat(c, weight(l, "indexer.k_proj.weight"), x));
    ggml_tensor* iq = add(ggml_mul_mat(c, weight(l, "indexer.q_proj.weight"), x));
    if (open) raw = add(ggml_concat(c, ggml_view_2d(c, S.index_raw[a], DIM, open, DIM * F, 0), raw, 1));
    if (sp.new_blocks) {
        ggml_tensor* mean = nullptr;
        for (int i = 0; i < BLOCK; ++i) {
            ggml_tensor* t = ggml_view_2d(c, raw, DIM, sp.new_blocks, BLOCK * raw->nb[1], i * raw->nb[1]);
            mean = mean ? ggml_add(c, mean, t) : ggml_cont(c, t);
        }
        mean = rms(ggml_scale(c, mean, 1.f / BLOCK), weight(l, "indexer.k_norm.weight"));
        mean = rope(ggml_reshape_3d(c, mean, DIM, 1, sp.new_blocks), sp.block_positions, sp.plain_blocks);
        ggml_tensor* to =
            ggml_view_2d(c, S.index[a], DIM, sp.new_blocks, S.index[a]->nb[1], sp.first_block * S.index[a]->nb[1]);
        add(ggml_cpy(c, ggml_reshape_2d(c, mean, DIM, sp.new_blocks), to));
    }
    const int left = (open + n) % BLOCK;
    if (left)
        add(ggml_cpy(c, ggml_view_2d(c, raw, DIM, left, raw->nb[1], (open + n - left) * raw->nb[1]),
                     ggml_view_2d(c, S.index_raw[a], DIM, left, DIM * F, 0)));

    ggml_tensor* mask = nullptr;
    if (wanted) {
        iq = rope(rms(ggml_reshape_3d(c, iq, DIM, INDEX_HEADS, n), weight(l, "indexer.q_norm.weight")), sp.positions,
                  sp.plain);
        mask = choose(iq, l, first);
    }

    // queries with their gates, keys, values
    ggml_tensor* qg = wanted ? add(ggml_mul_mat(c, weight(l, "attn_q.weight"), x)) : nullptr;
    ggml_tensor* k = add(ggml_mul_mat(c, weight(l, "attn_k.weight"), x));
    ggml_tensor* v = add(ggml_mul_mat(c, weight(l, "attn_v.weight"), x));
    k = rope(rms(ggml_reshape_3d(c, k, HEAD_DIM, N_KV_HEAD, n), weight(l, "attn_k_norm.weight")), sp.positions,
             sp.plain);
    store(a, ggml_reshape_2d(c, k, N_KV_HEAD * HEAD_DIM, n), v);
    if (!wanted) return nullptr;

    if (!before_attention({&streams, &m.inject, &qg})) return nullptr;
    ggml_tensor* q = ggml_view_3d(c, qg, HEAD_DIM, N_Q_HEAD, n, 2 * HEAD_DIM * F, qg->nb[1], 0);
    q = add(rope(rms(q, weight(l, "attn_q_norm.weight")), sp.positions, sp.plain));
    ggml_tensor* y = attend(q, mask, l, first);
    ggml_tensor* gate = ggml_view_3d(c, qg, HEAD_DIM, N_Q_HEAD, n - first, 2 * HEAD_DIM * F, qg->nb[1],
                                     first * qg->nb[1] + HEAD_DIM * F);
    y = ggml_mul(c, y, ggml_sigmoid(c, ggml_cont_2d(c, gate, N_Q_HEAD * HEAD_DIM, n - first)));
    return keep(ggml_mul_mat(c, weight(l, "attn_output.weight"), y), "attn_output", l);
}

// every token's best blocks, as a mask over all cached rows
ggml_tensor* LayerGraph::choose(ggml_tensor* queries, int l, int) {
    constexpr int DIM = DeviceState::DIM;
    ggml_tensor* index = S.index[l / 4];
    ggml_tensor* keys = ggml_view_3d(c, index, DIM, 1, sp.blocks, index->nb[1], index->nb[1], 0);
    ggml_tensor* one = ggml_fill(c, ggml_new_tensor_2d(c, GGML_TYPE_F32, INDEX_HEADS, n), 1.f / std::sqrt((float) DIM));
    ggml_tensor* score = ggml_lightning_indexer(c, queries, keys, one, sp.block_mask);
    ggml_tensor* open_rows = ggml_fill(c, ggml_new_tensor_1d(c, GGML_TYPE_F16, sp.cached), 0.f);
    ggml_tensor* top = ggml_top_k(c, score, std::min(sp.blocks, N_PICK));
    return add(ggml_top_k_mask(c, open_rows, top, score, sp.block_rows, sp.tail_rows));
}

void LayerGraph::store(int a, ggml_tensor* keys, ggml_tensor* values) {
    add(ggml_set_rows(c, S.keys[a], keys, sp.rows));
    add(ggml_set_rows(c, S.values[a], values, sp.rows));
}

// The mask hides most of the cache. n_kv_max tells the library how much a query sees at most, so that it can skip the rest.
ggml_tensor* LayerGraph::attend(ggml_tensor* queries, ggml_tensor* mask, int l, int first) {
    constexpr int WIDE = N_Q_HEAD * HEAD_DIM;
    const int a = l / 4;
    auto cached = [&](ggml_tensor* t) { // [HEAD_DIM, rows, heads]
        t = ggml_view_3d(c, t, HEAD_DIM, N_KV_HEAD, sp.cached, ggml_row_size(t->type, HEAD_DIM), t->nb[1], 0);
        return ggml_permute(c, t, 0, 2, 1, 3);
    };
    ggml_tensor* y =
        ggml_flash_attn_ext(c, ggml_permute(c, queries, 0, 2, 1, 3), cached(S.keys[a]), cached(S.values[a]),
                            ggml_reshape_4d(c, mask, sp.cached, n, 1, 1), 1.f / std::sqrt((float) HEAD_DIM), 0, 0);
    ggml_flash_attn_ext_set_n_kv_max(y, std::min(sp.blocks, N_PICK) * BLOCK + BLOCK - 1);
    ggml_prec_set_acc(y, GGML_PREC_F32);
    y = ggml_reshape_2d(c, y, WIDE, n);
    return first ? ggml_view_2d(c, y, WIDE, n - first, y->nb[1], first * y->nb[1]) : y;
}

// ---- experts

std::pair<ggml_tensor*, ggml_tensor*> LayerGraph::route(ggml_tensor* x, int l) {
    ggml_tensor* p = ggml_soft_max(c, ggml_mul_mat(c, weight(l, "ffn_gate_inp.weight"), x));
    ggml_tensor* ids = ggml_argsort_top_k(c, p, N_ACTIVE);
    ggml_tensor* share = ggml_get_rows(c, ggml_reshape_3d(c, p, 1, N_EXPERT, n), ids); // [1, N_ACTIVE, n]
    share = ggml_reshape_2d(c, share, N_ACTIVE, n);
    share = ggml_div(c, share, ggml_clamp(c, ggml_sum_rows(c, share), 6.103515625e-5f, INFINITY));
    return {ids, add(ggml_reshape_3d(c, share, 1, N_ACTIVE, n))};
}

ggml_tensor* LayerGraph::experts(ggml_tensor* x, int l) {
    const auto [ids, share] = route(x, l);
    ggml_tensor* in = ggml_reshape_3d(c, x, N_EMBD, 1, n);
    ggml_tensor* up = add(ggml_mul_mat_id(c, weight(l, "ffn_up_exps.weight"), in, ids));
    ggml_tensor* gate = add(ggml_mul_mat_id(c, weight(l, "ffn_gate_exps.weight"), in, ids));
    ggml_tensor* y = ggml_mul_mat_id(c, weight(l, "ffn_down_exps.weight"), ggml_swiglu_split(c, gate, up), ids);
    y = add(ggml_mul(c, y, share)); // [N_EMBD, N_ACTIVE, n]
    ggml_tensor* sum = nullptr;
    for (int i = 0; i < N_ACTIVE; ++i) {
        ggml_tensor* t = add(ggml_view_2d(c, y, N_EMBD, n, y->nb[2], i * y->nb[1]));
        sum = sum ? add(ggml_add(c, sum, t)) : t;
    }

    return keep(ggml_add(c, sum, shared_expert(x, l)), "ffn_out", l);
}

ggml_tensor* LayerGraph::shared_expert(ggml_tensor* x, int l) {
    ggml_tensor* up1 = add(ggml_mul_mat(c, weight(l, "ffn_up_shexp.weight"), x));
    ggml_tensor* gate1 = add(ggml_mul_mat(c, weight(l, "ffn_gate_shexp.weight"), x));
    ggml_tensor* one = ggml_mul_mat(c, weight(l, "ffn_down_shexp.weight"), ggml_swiglu_split(c, gate1, up1));
    return ggml_mul(c, one, ggml_sigmoid(c, ggml_mul_mat(c, weight(l, "ffn_gate_inp_shexp.weight"), x)));
}

// ---- a batch

// t: [width, n], or [width, N_STREAM, n] if it holds the streams
ggml_tensor* LayerGraph::last_rows(ggml_tensor* t, ggml_tensor* rows, bool streams) {
    if (!streams) return ggml_get_rows(c, t, rows);
    t = ggml_get_rows(c, ggml_reshape_2d(c, t, N_EMBD * N_STREAM, n), rows);
    return ggml_reshape_3d(c, t, N_EMBD, N_STREAM, rows->ne[0]);
}

ggml_tensor* LayerGraph::head(ggml_tensor* streams) {
    auto w = [&](const char* name) {
        ggml_tensor* t = W.get(std::string("output") + name);
        if (!t && err.empty()) err = "the output head is not loaded";
        return t ? t : ggml_new_tensor_2d(c, GGML_TYPE_F32, N_EMBD, N_EMBD);
    };
    ggml_tensor* x = rms(streams, w("_hc_norm.weight"));
    ggml_tensor* low = ggml_mul_mat(c, w("_hc_down.weight"), ggml_reshape_2d(c, x, N_EMBD * N_STREAM, n));
    ggml_tensor* gate = ggml_mul_mat(c, w("_hc_up.weight"), ggml_silu(c, ggml_scale(c, low, 1.f / N_STREAM)));
    x = ggml_dsv4_hc_pre_gated(c, x, ggml_reshape_3d(c, gate, N_EMBD, N_STREAM, n), 1.f / N_STREAM);
    return ggml_mul_mat(c, w(".weight"), x);
}

bool LayerGraph::finish() {
    if (!err.empty()) return false;
    ++graphs;
    const int count = ggml_graph_n_nodes(g);
    nodes += count;
    for (int i = 0; i < count; ++i)
        if (ggml_tensor* t = ggml_graph_node(g, i); !ggml_backend_supports_op(device, t)) {
            err = std::string("the library does not take this operator: ") + ggml_op_desc(t) + ", node " +
                  std::to_string(i) + ", " + ggml_type_name(t->type) + " " + std::to_string(t->ne[0]) + " x " +
                  std::to_string(t->ne[1]) + " x " + std::to_string(t->ne[2]);
            return false;
        }
    if (!memory) memory = ggml_gallocr_new(ggml_backend_get_default_buffer_type(device));
    if (measuring) {
        size_t size = 0;
        ggml_gallocr_reserve_n_size(memory, g, nullptr, nullptr, &size);
        needed = std::max(needed, size);
        measured();
        return true;
    }
    const size_t had = ggml_gallocr_get_buffer_size(memory, 0);
    if (!ggml_gallocr_reserve(memory, g) || !ggml_gallocr_alloc_graph(memory, g)) {
        err = "no memory for the graph";
        return false;
    }
    if (had && ggml_gallocr_get_buffer_size(memory, 0) > had) ++grown;

    const double t0 = now_ms();
    fill_inputs();
    const double t1 = now_ms();
    pick_ms += t1 - t0;
    if (ggml_backend_graph_compute(device, g) != GGML_STATUS_SUCCESS) {
        err = "the graph was not finished";
        return false;
    }
    run_ms += now_ms() - t1;

    // the next graph uses the same memory
    auto take = [](ggml_tensor* t, std::vector<float>& to) {
        to.resize(ggml_nelements(t));
        ggml_backend_tensor_get(t, to.data(), 0, ggml_nbytes(t));
    };
    if (out_logits) take(out_logits, got_logits);
    if (out_streams) ggml_backend_tensor_get(out_streams, streams_to, 0, ggml_nbytes(out_streams));
    for (int k = 0; k < 5; ++k)
        if (out_features[k]) take(out_features[k], got_features[k]);
    for (Kept& k : kept) {
        if (k.t) take(k.t, k.values);
        k.t = nullptr;
    }
    collect();
    return true;
}

void LayerGraph::fill_inputs() {
    for (const Filling& f : inputs)
        if (f.t->data) ggml_backend_tensor_set(f.t, f.data ? f.data : f.own.data(), 0, ggml_nbytes(f.t));
}

const char* LayerGraph::start(const Batch& b) {
    if (b.n > max_tokens) return "the batch is too large";
    if (b.n < 1 || b.pos + b.n > S.rows) return "the text does not fit into the cache";
    pos = b.pos;
    n = b.n;
    where = b.where;
    taps = b.taps;
    run_ms = pick_ms = 0;
    nodes = graphs = 0;
    err.clear();
    kept.clear();
    if (const char* s = prepare()) return s;
    begin();
    return nullptr;
}

// all four streams begin with the word's vector
ggml_tensor* LayerGraph::spread(const float* embedding) {
    ggml_tensor* x = ggml_reshape_3d(c, input(GGML_TYPE_F32, N_EMBD, n, embedding), N_EMBD, 1, n);
    return add(ggml_repeat_4d(c, x, N_EMBD, N_STREAM, n, 1));
}

bool LayerGraph::mixer(ggml_tensor*& x, const Batch& b, int l, bool last) {
    if (l == 1) x = ngram_layer(x, input(GGML_TYPE_F32, N_EMBD, n, b.ngram));
    Mix m = mix(x, "attn", l);
    if (b.features && l >= 20 && l % 4 == 0) {
        // a copy: with one more reader the library would no longer join the operators that follow
        ggml_tensor* f = add(ggml_dup(c, m.x));
        ggml_set_output(f);
        out_features[(l - 20) / 4] = f;
    }
    // the last layer only has to fill the cache, except for the tokens whose logits are wanted
    const int first = last ? n - b.logits : 0;
    ggml_tensor* y = nullptr;
    if (is_sparse(l)) {
        y = elsewhere(m, x, l, first); // nullptr: this processor computes it below
        if (!y && err.empty()) y = attention(m, x, l, first);
    } else {
        y = deltanet(m.x, l);
    }
    if (!y) return false;
    if (first) {
        std::vector<int> rows(b.logits);
        for (int i = 0; i < b.logits; ++i) rows[i] = first + i;
        ggml_tensor* r = input(GGML_TYPE_I32, b.logits, 1, rows);
        m.inject = last_rows(m.inject, r, false);
        x = last_rows(x, r, true);
        n = b.logits;
    }
    x = combine(x, y, m.inject);
    return true;
}

const char* LayerGraph::run(const Batch& b) {
    const double t0 = now_ms();
    if (const char* s = start(b)) return s;
    ggml_tensor* x = b.from || b.streams ? ggml_reshape_3d(c, input(GGML_TYPE_F32, N_EMBD * N_STREAM, n, b.streams),
                                                           N_EMBD, N_STREAM, n)
                                         : spread(b.embedding);
    const bool whole = b.to == N_LAYER && !taps;
    for (int l = b.from; l < b.to; ++l) {
        const bool last = whole && l == N_LAYER - 1;
        if (!mixer(x, b, l, last)) break;
        const Mix f = mix(x, "ffn", l);
        x = keep(combine(x, experts(f.x, l), f.inject), "l_last", l);
        if (last) {
            out_logits = add(head(x));
            ggml_set_output(out_logits);
        }
    }
    if (!whole) {
        add(x);
        ggml_set_output(x);
        streams_to = b.out;
        out_streams = b.out ? x : nullptr;
    }
    n = b.n;
    finish();
    build_ms = now_ms() - t0 - run_ms - pick_ms;
    return err.empty() ? nullptr : err.c_str();
}

// One sparse layer's attention alone: the mixed stream in, the layer's attention output out.
const char* LayerGraph::attention_only(int l, const float* mixed, int tokens, int at,
                                       const std::shared_ptr<const Positions>& there, float* out) {
    Batch b;
    b.from = l;
    b.to = l + 1;
    b.pos = at;
    b.n = tokens;
    b.where = there;
    if (const char* s = start(b)) return s;
    Mix m{input(GGML_TYPE_F32, N_EMBD, n, mixed), nullptr};
    ggml_tensor* streams = nullptr;
    ggml_tensor* y = attention(m, streams, l, 0);
    if (!y) return err.empty() ? "the attention graph failed" : err.c_str();
    add(y); // keep() does not add it without taps
    ggml_set_output(y);
    out_streams = y;
    streams_to = out;
    finish();
    return err.empty() ? nullptr : err.c_str();
}

// ---- a batch whose routed experts are computed elsewhere

void LayerGraph::Piece::release() {
    if (memory) ggml_backend_buffer_free(memory);
    memory = nullptr;
}

size_t LayerGraph::Piece::offset(int place, int most) {
    size_t at = 0;
    for (int p = 0; p < place; ++p) at += (size_t(most) * WIDTH[p] * sizeof(float) + 4095) & ~size_t(4095);
    return at;
}

size_t LayerGraph::Piece::bytes(int most) {
    return offset(PLACES, most);
}

const char* LayerGraph::Piece::allocate(ggml_backend_t device, int tokens) {
    if (memory) return nullptr;
    most = tokens;
    memory = ggml_backend_buft_alloc_buffer(ggml_backend_get_default_buffer_type(device), bytes(most));
    return memory ? nullptr : "no memory between the layers";
}

float* LayerGraph::Piece::at(Place p) const {
    return (float*) ((char*) ggml_backend_buffer_get_base(memory) + offset(p, most));
}

// always a view, see NpuGraph::placed()
ggml_tensor* LayerGraph::Piece::tensor(ggml_context* c, Place p, int rows) {
    if (!all) {
        all = ggml_new_tensor_1d(c, GGML_TYPE_F32, bytes(most) / sizeof(float));
        ggml_backend_tensor_alloc(memory, all, ggml_backend_buffer_get_base(memory));
    }
    const size_t row = WIDTH[p] * sizeof(float);
    return p == STREAMS ? ggml_view_3d(c, all, N_EMBD, N_STREAM, rows, N_EMBD * sizeof(float), row, offset(p, most))
                        : ggml_view_2d(c, all, WIDTH[p], rows, row, offset(p, most));
}

const char* LayerGraph::advance(Piece& p) {
    const double t0 = now_ms();
    if (p.b.n > p.most) return "the batch is too large";
    if (const char* s = start(p.b)) return s;
    p.all = nullptr;
    const int l = p.layer++;
    ggml_tensor* x;
    if (l) {
        n = p.rows;
        ggml_tensor* y = ggml_add(c, p.tensor(c, Piece::ROUTED, n), p.tensor(c, Piece::SHARED, n));
        x = combine(p.tensor(c, Piece::STREAMS, n), y, p.tensor(c, Piece::INJECT, n));
    } else
        x = spread(p.b.embedding);
    ggml_tensor *ids = nullptr, *share = nullptr;
    p.rows = 0;
    if (l == N_LAYER) {
        add(ggml_cpy(c, x, p.tensor(c, Piece::STREAMS, n))); // the engine makes scores of them
    } else if (mixer(x, p.b, l, l == N_LAYER - 1)) {
        p.rows = n;
        p.all = nullptr; // the graph may have been cut, see NpuGraph::cut()
        const Mix f = mix(x, "ffn", l);
        std::tie(ids, share) = route(f.x, l);
        for (ggml_tensor* t : {add(ids), ids->view_src, share, share->view_src})
            if (t) ggml_set_output(t);
        for (const auto& [t, place] : {std::pair(shared_expert(f.x, l), Piece::SHARED),
                                       {f.x, Piece::MIXED},
                                       {x, Piece::STREAMS},
                                       {f.inject, Piece::INJECT}})
            add(ggml_cpy(c, t, p.tensor(c, place, n)));
    }
    n = p.b.n;
    if (finish() && ids && !measuring) {
        p.ids.resize(size_t(p.rows) * N_ACTIVE);
        p.share.resize(p.ids.size());
        for (int r = 0; r < p.rows; ++r) {
            memcpy(&p.ids[size_t(r) * N_ACTIVE], (const char*) ids->data + r * ids->nb[1], N_ACTIVE * sizeof(int));
            memcpy(&p.share[size_t(r) * N_ACTIVE], (const char*) share->data + r * share->nb[2],
                   N_ACTIVE * sizeof(float));
        }
    }
    build_ms = now_ms() - t0 - run_ms - pick_ms;
    return err.empty() ? nullptr : err.c_str();
}

const char* LayerGraph::measure(size_t& size, Piece* apart) {
    needed = 0;
    for (int end : largest()) {
        Batch b;
        b.from = from;
        b.to = to;
        b.n = std::min(max_tokens, end);
        b.pos = end - b.n;
        b.logits = 1;
        b.features = true;
        measuring = true;
        const char* s = nullptr;
        if (apart) {
            apart->b = b;
            for (apart->layer = 0; !s && apart->layer <= N_LAYER;) s = advance(*apart);
        } else
            s = run(b);
        measuring = false;
        if (s) return s;
    }
    needed += needed / 16;
    size = needed;
    return nullptr;
}

const char* LayerGraph::reserve() {
    begin();
    add(ggml_fill_inplace(c, ggml_new_tensor_1d(c, GGML_TYPE_F32, needed / sizeof(float)), 0.f)); // never runs
    return ggml_gallocr_reserve(memory, g) ? nullptr : "no memory for the graph";
}

void LayerGraph::logits(float* out) const {
    std::copy(got_logits.begin(), got_logits.end(), out);
}

void LayerGraph::features(int k, int first, int rows, float* out) const {
    std::copy_n(got_features[k].begin() + size_t(first) * N_EMBD, size_t(rows) * N_EMBD, out);
}

void LayerGraph::tap(const std::function<void(const char*, int, const std::vector<float>&, int)>& f) const {
    for (const Kept& k : kept) f(k.name, k.layer, k.values, int(k.values.size() / n));
}

} // namespace tridrake
