#include "accel/weights.h"
#include "accel/lend.h"
#include "ggml-alloc.h"
#include "math/tiles.h"
#include "model/formats.h"
#include <algorithm>
#include <atomic>
#include <cstring>
#include <thread>

namespace tridrake {
namespace {

constexpr const char* NGRAM_CONV = "blk.1.ple_conv1d.weight";

// DeltaNet's input product gives queries, keys, values and a gate in one row. The NPU library joins the convolution with its history only if
// its input is a whole tensor, so the gate's rows become a weight of their own.
constexpr const char *QKV_GATE = "attn_qkv_gate.weight", *QKV = "attn_qkv.weight", *GATE = "attn_gate.weight";
constexpr int QKV_ROWS = 8192;

bool ends_with(const std::string& s, const char* end) {
    const size_t n = strlen(end);
    return s.size() >= n && !s.compare(s.size() - n, n, end);
}

// norms of all four streams, stored as one row
bool per_stream(const std::string& name) {
    return ends_with(name, "hc_attn_norm.weight") || ends_with(name, "hc_ffn_norm.weight") ||
           ends_with(name, "hc_norm.weight") || name.find(".ple_norm_") != std::string::npos;
}

// The NPU library would make the tiles one tensor after the other on one thread at their first use, which takes 30 s for the experts.
// Here every expert is converted straight from the file, on many threads.
bool make_tiles(const Model& M, ggml_tensor* t, ggml_type type, const uint8_t* file, bool pairs) {
    const int inputs = (int) t->ne[0], rows = (int) t->ne[1], count = (int) t->ne[2];
    const size_t row = ggml_row_size(type, inputs), strip = tile_bytes(t->type) * (inputs / 32);
    std::atomic<int> next{0};
    std::atomic<bool> good{true};
    std::vector<std::thread> th;
    for (int k = 0; k < 12; ++k)
        th.emplace_back([&] {
            std::vector<uint8_t> from(rows * row);
            for (int x; (x = next++) < count;) {
                if (!M.read(file + x * from.size(), from.size(), from.data())) good = false;
                uint8_t* to = (uint8_t*) t->data + size_t(x) * (rows / 32) * strip;
                for (int r = 0; r < rows; r += 32, to += strip) {
                    pack_strip(type, &from[r * row], row, inputs, to, t->type);
                    if (pairs) pair_up(to, inputs / 32);
                }
            }
        });
    for (auto& x : th) x.join();
    return good;
}

// the 4-bit formats outside the experts (model/formats.h)
bool four_bits(ggml_type t) {
    return t == GGML_TYPE_Q4_0 || t == GGML_TYPE_Q4_1;
}

// Whether a 4-bit matrix has to become Q8_0 because one of its companions is that already. attn_qkv_gate does not follow ssm_beta_alpha, which is 200 times
// smaller: for that one the writer has a program of its own (beta_alpha in writer.cl).
bool must_widen(const Model& M, const std::string& name) {
    static constexpr const char *Q = "attn_q.weight", *K = "attn_k.weight", *V = "attn_v.weight",
                                *UP = "ffn_up_shexp.weight", *SHARED_GATE = "ffn_gate_shexp.weight";
    static const std::pair<const char*, std::vector<const char*>> FOLLOWS[] = {
        {Q, {K, V}},         {K, {Q, V}},         {V, {Q, K}}, {"ssm_beta_alpha.weight", {QKV_GATE}},
        {UP, {SHARED_GATE}}, {SHARED_GATE, {UP}},
    };
    for (const auto& [mine, others] : FOLLOWS)
        if (ends_with(name, mine)) {
            const std::string layer = name.substr(0, name.size() - strlen(mine));
            for (const char* other : others)
                if (!four_bits(M.tensor(layer + other).first->type)) return true;
        }
    return false;
}

void make_tiles(ggml_tensor* t, ggml_type type, const uint8_t* rows, const Device& device, bool pairs) {
    const size_t row = ggml_row_size(type, t->ne[0]), strip = tile_bytes(t->type) * (t->ne[0] / 32);
    for (int64_t r = 0; r < t->ne[1]; r += 32) {
        uint8_t* const to = (uint8_t*) t->data + r / 32 * strip;
        pack_strip(type, rows + r * row, row, (int) t->ne[0], to, t->type);
        if (pairs) pair_up(to, int(t->ne[0] / 32));
    }
    if (device.tiled) device.tiled(t);
}

std::vector<std::string> names_of(const Model& M, int layer) {
    const std::string prefix = "blk." + std::to_string(layer) + ".";
    std::vector<std::string> names;
    for (auto it = M.where.lower_bound(prefix); it != M.where.end() && !it->first.compare(0, prefix.size(), prefix);
         ++it)
        names.push_back(it->first);
    return names;
}

ggml_context* room_for(size_t tensors) {
    ggml_init_params ip = {ggml_tensor_overhead() * tensors, nullptr, true};
    return ggml_init(ip);
}

} // namespace

// tiles: so many of these weights, the first ones, can be borrowed
const char* DeviceWeights::load(const Model& M, const Device& device, const std::vector<std::string>& names, int layer,
                                size_t tiles) {
    if (names.empty()) return nullptr;
    Part part{room_for(names.size() + 2), nullptr, layer};
    size_t done = 0;
    auto widens = [&](const std::string& name) {
        return device.alike && must_widen(M, name);
    };
    for (const std::string& name : names) {
        const bool lent = done++ < tiles;
        const ggml_tensor* t = M.tensor(name).first;
        const ggml_type type = ends_with(name, "_exps.weight") ? M.tiles_of(t, true)
                               : !four_bits(t->type)           ? t->type
                               : widens(name)                  ? GGML_TYPE_Q8_0
                                                               : M.tiles_of(t, false);
        if (ends_with(name, QKV_GATE)) {
            const std::string layer = name.substr(0, name.size() - strlen(QKV_GATE));
            for (bool gate : {false, true}) {
                const std::string part_name = layer + (gate ? GATE : QKV);
                ggml_tensor* x =
                    ggml_new_tensor_2d(part.tensors, type, t->ne[0], gate ? t->ne[1] - QKV_ROWS : QKV_ROWS);
                ggml_set_name(x, part_name.c_str());
                by_name[part_name] = x;
                part.tiles += lent;
            }
            continue;
        }
        ggml_tensor* x = name == NGRAM_CONV ? ggml_new_tensor_3d(part.tensors, GGML_TYPE_F32, 1, t->ne[1], t->ne[0])
                         : per_stream(name) ? ggml_new_tensor_2d(part.tensors, t->type, N_EMBD, N_STREAM)
                                            : ggml_new_tensor(part.tensors, type, ggml_n_dims(t), t->ne);
        if (ggml_nelements(x) != ggml_nelements(t)) {
            ggml_free(part.tensors);
            return "a weight has an unexpected shape";
        }
        ggml_set_name(x, name.c_str());
        by_name[name] = x;
        part.tiles += lent;
    }
    if (tiles) {
        const Lendable made = lendable(part.tensors, part.tiles, device.memory);
        part.buffer = made.buffer;
        part.lent = made.lent;
    } else
        part.buffer = ggml_backend_alloc_ctx_tensors_from_buft(part.tensors, device.memory);
    parts.push_back(part);
    if (!part.buffer) return "no memory for the weights";
    ggml_backend_buffer_set_usage(part.buffer, GGML_BACKEND_BUFFER_USAGE_WEIGHTS);
    bytes += ggml_backend_buffer_get_size(part.buffer);
    done = 0;
    // The NPU does not know pairs. And the writer's programs exist in two forms at most: 8 bits are one already.
    auto pair = [&](ggml_tensor* x, bool expert, bool lent) {
        if (!device.paired || x->type != GGML_TYPE_Q4_0 || lent || (!expert && M.eight_bits)) return false;
        device.paired(x);
        in_pairs.insert(x);
        return true;
    };
    for (const std::string& name : names) {
        const bool lent = done++ < tiles;
        auto [t, file] = M.tensor(name);
        std::vector<uint8_t> wide;
        ggml_type type = t->type;
        size_t row = t->nb[1];
        if (four_bits(type) && widens(name)) {
            type = GGML_TYPE_Q8_0;
            row = ggml_row_size(type, t->ne[0]);
            wide.resize(row * t->ne[1]);
            convert_rows(t->type, file, type, wide.data(), t->ne[1], (int) t->ne[0]);
            file = wide.data();
        }
        if (ends_with(name, QKV_GATE)) {
            const std::string layer = name.substr(0, name.size() - strlen(QKV_GATE));
            ggml_tensor *qkv = by_name[layer + QKV], *gate = by_name[layer + GATE];
            if (four_bits(type)) {
                make_tiles(qkv, type, file, device, pair(qkv, false, lent));
                make_tiles(gate, type, file + QKV_ROWS * row, device, pair(gate, false, lent));
                continue;
            }
            ggml_backend_tensor_set(qkv, file, 0, ggml_nbytes(qkv));
            ggml_backend_tensor_set(gate, file + ggml_nbytes(qkv), 0, ggml_nbytes(gate));
            continue;
        }
        ggml_tensor* x = by_name[name];
        if (ends_with(name, "_exps.weight")) {
            if (!make_tiles(M, x, t->type, file, pair(x, true, lent))) return "the model file cannot be read";
            if (device.tiled) device.tiled(x);
            experts_here.insert(name);
        } else if (four_bits(type)) {
            make_tiles(x, type, file, device, pair(x, false, lent));
        } else if (name == NGRAM_CONV) { // [tap][channel] instead of [channel][tap], so that a tap is one row
            std::vector<float> in(ggml_nelements(t)), out(in.size());
            to_floats(t->type, file, in.data(), in.size());
            for (int64_t c = 0; c < t->ne[1]; ++c)
                for (int64_t k = 0; k < t->ne[0]; ++k) out[k * t->ne[1] + c] = in[c * t->ne[0] + k];
            ggml_backend_tensor_set(x, out.data(), 0, out.size() * sizeof(float));
        } else {
            ggml_backend_tensor_set(x, file, 0, ggml_nbytes(x));
        }
    }
    return nullptr;
}

const char* DeviceWeights::load(const Model& M, const Device& device, int from, int to, bool head, int lent) {
    for (int l = from; l < to; ++l) {
        std::vector<std::string> names = names_of(M, l);
        if (!routed) std::erase_if(names, [](const std::string& name) { return ends_with(name, "_exps.weight"); });
        const auto rest = std::stable_partition(names.begin(), names.end(), [&](const std::string& name) {
            return l < lent && (ends_with(name, "_exps.weight") ||
                                (four_bits(M.tensor(name).first->type) && !(device.alike && must_widen(M, name))));
        });
        if (const char* s = load(M, device, names, l, size_t(rest - names.begin()))) return s;
    }
    if (head && routed)
        return load(M, device,
                    {"output_hc_norm.weight", "output_hc_down.weight", "output_hc_up.weight", "output.weight"});
    return nullptr;
}

const char* DeviceWeights::load_attention(const Model& M, const Device& device, int layer) {
    std::vector<std::string> names = names_of(M, layer);
    std::erase_if(names, [](const std::string& name) {
        const auto first = name.find('.');
        const auto second = name.find('.', first + 1);
        const auto part = name.substr(second + 1); // after "blk.<l>."
        return part.rfind("attn_", 0) != 0 && part.rfind("indexer.", 0) != 0;
    });
    return load(M, device, names, layer, 0);
}

const char* DeviceWeights::borrow(const Model& M, const Device& device, const DeviceWeights& owner, int from, int to) {
    for (int l = from; l < to; ++l) {
        for (const Part& theirs : owner.parts) {
            if (theirs.layer != l || !theirs.tiles) continue;
            Part part{room_for(theirs.tiles), borrowed(device, {theirs.buffer, theirs.lent}), l};
            parts.push_back(part);
            if (!part.buffer) return "it does not take the other processor's memory";
            ggml_backend_buffer_set_usage(part.buffer, GGML_BACKEND_BUFFER_USAGE_WEIGHTS);
            bytes += ggml_backend_buffer_get_size(part.buffer);
            ggml_tensor* t = ggml_get_first_tensor(theirs.tensors);
            for (int k = 0; k < theirs.tiles; ++k, t = ggml_get_next_tensor(theirs.tensors, t)) {
                ggml_tensor* x = by_name[t->name] = twin(part.tensors, t, part.buffer);
                if (device.tiled) device.tiled(x);
            }
        }
        std::vector<std::string> names = names_of(M, l);
        std::erase_if(names, [&](const std::string& name) {
            return by_name.count(ends_with(name, QKV_GATE) ? name.substr(0, name.size() - strlen(QKV_GATE)) + QKV
                                                           : name);
        });
        if (const char* s = load(M, device, names, l)) return s;
    }
    return nullptr;
}

void DeviceWeights::give_back(int from, int to) {
    auto goes = [=](const Part& p) {
        return p.layer >= from && p.layer < to;
    };
    for (Part& p : parts) {
        if (!goes(p)) continue;
        for (ggml_tensor* t = ggml_get_first_tensor(p.tensors); t; t = ggml_get_next_tensor(p.tensors, t)) {
            by_name.erase(t->name);
            experts_here.erase(t->name);
            in_pairs.erase(t);
        }
        bytes -= ggml_backend_buffer_get_size(p.buffer);
        ggml_backend_buffer_free(p.buffer);
        ggml_free(p.tensors);
    }
    std::erase_if(parts, goes);
}

double DeviceWeights::widened_gb(const Model& M) {
    double bytes = 0;
    for (int l = 0; l < N_LAYER; ++l)
        for (const std::string& name : names_of(M, l)) {
            const ggml_tensor* t = M.tensor(name).first;
            if (!four_bits(t->type) || !must_widen(M, name)) continue;
            bytes += double(ggml_nelements(t)) *
                     (ggml_row_size(GGML_TYPE_Q8_0, 32) / 32. - tile_bytes(M.tiles_of(t, false)) / 1024.);
        }
    return bytes / 1e9;
}

std::pair<const uint8_t*, size_t> DeviceWeights::memory(int layer) const {
    for (const Part& p : parts)
        if (p.layer == layer)
            return {(const uint8_t*) ggml_backend_buffer_get_base(p.buffer), ggml_backend_buffer_get_size(p.buffer)};
    return {nullptr, 0};
}

double DeviceWeights::gib(int layer) const {
    size_t sum = 0;
    for (const Part& p : parts)
        if (p.layer == layer) sum += ggml_backend_buffer_get_size(p.buffer);
    return sum / 1073741824.;
}

void DeviceWeights::abandon() {
    parts.clear();
    release();
}

void DeviceWeights::release() {
    for (Part& p : parts) {
        if (p.buffer) ggml_backend_buffer_free(p.buffer);
        ggml_free(p.tensors);
    }
    parts.clear();
    by_name.clear();
    experts_here.clear();
    in_pairs.clear();
    bytes = 0;
}

ggml_tensor* DeviceWeights::get(const std::string& name) const {
    auto it = by_name.find(name);
    return it == by_name.end() ? nullptr : it->second;
}

ggml_tensor* DeviceWeights::get(int layer, const char* name) const {
    return get("blk." + std::to_string(layer) + "." + name);
}

std::map<std::string, Model::TilesAt> DeviceWeights::experts() const {
    std::map<std::string, Model::TilesAt> at;
    for (const std::string& name : experts_here) {
        const ggml_tensor* t = by_name.at(name);
        at[name] = {t->data, pairs(t)};
    }
    return at;
}

} // namespace tridrake
