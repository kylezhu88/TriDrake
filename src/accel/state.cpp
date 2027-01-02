#include "accel/state.h"
#include "accel/lend.h"
#include "base/parallel.h"
#include "ggml-alloc.h"
#include <algorithm>
#include <climits>
#include <cstring>
#include <map>
#include <utility>

namespace tridrake {

static ggml_context* room_for_tensors() {
    ggml_init_params ip = {ggml_tensor_overhead() * 128, nullptr, true};
    return ggml_init(ip);
}

constexpr int WIDE = N_KV_HEAD * HEAD_DIM;

void DeviceState::add_fresh(ggml_context* c, int batch) {
    fresh_keys = ggml_new_tensor_2d(c, GGML_TYPE_Q8_0, WIDE, batch);
    fresh_values = ggml_new_tensor_2d(c, GGML_TYPE_Q8_0, WIDE, batch);
}

const char* DeviceState::allocate(const Device& device, int n, int batch, int first, int end, int lend_before,
                                  int grows_to) {
    release();
    rows = n;
    most = std::max(n, grows_to);
    from = first;
    to = end;
    lent = std::max(first, lend_before);
    if (from < lent)
        if (const char* s = add(device, n, 0, from, lent, true)) return s;
    return add(device, n, batch, lent, to, false);
}

// keys and values of these sparse layers, in one buffer
bool DeviceState::add_cache(const Device& device, const int* sparse, int count, int n, bool lend, bool window,
                            Part& made) {
    ggml_context* c = room_for_tensors();
    for (int k = 0; k < count; ++k) {
        keys[sparse[k]] = ggml_new_tensor_2d(c, cache_type, WIDE, n);
        values[sparse[k]] = ggml_new_tensor_2d(c, cache_type, WIDE, n);
    }
    const Lendable x = lend ? lendable(c, INT_MAX, device.memory)
                            : Lendable{ggml_backend_alloc_ctx_tensors_from_buft(c, device.memory)};
    made = {c, x.buffer, x.lent, true, count == 1 ? sparse[0] : -1};
    if (!x.buffer) return false;
    // the NPU library maps what is marked as weights outside the window and for reading only
    if (!window) ggml_backend_buffer_set_usage(x.buffer, GGML_BACKEND_BUFFER_USAGE_WEIGHTS);
    (window ? bytes : bytes_outside) += ggml_backend_buffer_get_size(x.buffer);
    return true;
}

// layers [first, end)
const char* DeviceState::add(const Device& device, int n, int batch, int first, int end, bool lend) {
    // keys and values have memory of their own if the NPU must see them outside its window, now or as a borrower, and if they can grow
    const bool grows = most > n, apart = batch || lend || grows;
    ggml_context* c = room_for_tensors();
    std::vector<int> sparse; // which of the sparse layers are ours
    for (int l = first; l < end; ++l) {
        if (is_sparse(l)) {
            if (!no_cache) sparse.push_back(l / 4);
            continue;
        }
        delta[l] = ggml_new_tensor_3d(c, GGML_TYPE_F32, DIM, DIM, HEADS);
        conv[l] = ggml_new_tensor_2d(c, GGML_TYPE_F32, 3, CONV);
    }
    if (first <= 1 && end > 1) ngram = ggml_new_tensor_2d(c, GGML_TYPE_F32, 9, CONV);
    for (int a : sparse) {
        index[a] = ggml_new_tensor_2d(c, GGML_TYPE_F16, DIM, most / BLOCK);
        index_raw[a] = ggml_new_tensor_2d(c, GGML_TYPE_F32, DIM, BLOCK);
        if (apart) continue;
        keys[a] = ggml_new_tensor_2d(c, cache_type, WIDE, n);
        values[a] = ggml_new_tensor_2d(c, cache_type, WIDE, n);
    }
    if (batch) add_fresh(c, batch);
    const Lendable made = lend ? lendable(c, INT_MAX, device.memory)
                               : Lendable{ggml_backend_alloc_ctx_tensors_from_buft(c, device.memory)};
    parts.push_back({c, made.buffer, made.lent, false});
    if (!made.buffer) return "no memory for the state";
    ggml_backend_buffer_clear(made.buffer, 0);
    bytes += ggml_backend_buffer_get_size(made.buffer);
    if (!apart) return nullptr;
    // a buffer may have 3.2 GB at most, and the library has room for 64 of them, of which the weights take 41
    const size_t layer = 2 * size_t(n) * ggml_row_size(cache_type, WIDE);
    const int each = grows ? 1 : std::max(1, int((size_t(5) << 29) / layer));
    for (size_t i = 0; i < sparse.size(); i += each) {
        Part x;
        const bool good =
            add_cache(device, &sparse[i], (int) std::min(each, int(sparse.size() - i)), n, lend, lend || !batch, x);
        parts.push_back(x);
        if (!good) return "no memory for the cache";
        ggml_backend_buffer_clear(x.buffer, 0);
    }
    return nullptr;
}

const char* DeviceState::resize(const Device& device, int n) {
    if (n == rows) return nullptr;
    if (n > most) return "the cache cannot grow that far";
    const size_t row = ggml_row_size(cache_type, WIDE), keep = std::min(n, rows) * row, all = n * row;
    if (n < rows) rows = n;
    int layer = 0;
    for (Part& p : parts) { // layer by layer, so that little is there twice
        if (p.sparse < 0) continue;
        if (layer++ == resize_fails_at) return "no memory for a longer cache, for a test";
        const int a = p.sparse;
        ggml_tensor *const old_keys = keys[a], *const old_values = values[a];
        Part x;
        if (!add_cache(device, &a, 1, n, p.lent > 0, true, x)) {
            ggml_free(x.tensors);
            keys[a] = old_keys;
            values[a] = old_values;
            return "no memory for a longer cache";
        }
        constexpr int PIECES = 6;
        std::vector<std::function<void()>> work;
        for (auto [to, from] : {std::pair((char*) keys[a]->data, (const char*) old_keys->data),
                                {(char*) values[a]->data, (const char*) old_values->data}})
            for (size_t i = 0; i < PIECES; ++i) {
                work.push_back([=] {
                    memcpy(to + keep * i / PIECES, from + keep * i / PIECES,
                           keep * (i + 1) / PIECES - keep * i / PIECES);
                });
                const size_t rest = all - keep;
                work.push_back(
                    [=] { memset(to + keep + rest * i / PIECES, 0, rest * (i + 1) / PIECES - rest * i / PIECES); });
            }
        in_parallel(work);
        bytes -= ggml_backend_buffer_get_size(p.buffer);
        ggml_backend_buffer_free(p.buffer);
        ggml_free(p.tensors);
        p = x;
    }
    rows = n;
    return nullptr;
}

const char* DeviceState::borrow(const Device& device, const DeviceState& owner, int batch, int end) {
    release();
    rows = owner.rows;
    most = owner.most;
    from = owner.from;
    to = lent = std::min(owner.lent, end);
    std::map<const ggml_tensor*, ggml_tensor*> twins{{nullptr, nullptr}};
    for (const Part& theirs : owner.parts) {
        if (!theirs.lent || (theirs.sparse >= 0 && theirs.sparse * 4 + 3 >= to)) continue;
        parts.push_back({room_for_tensors(), borrowed(device, {theirs.buffer, theirs.lent}), 0, theirs.cache});
        const Part& ours = parts.back();
        if (!ours.buffer) return "it does not take the other processor's state";
        const bool window = !theirs.cache || !batch;
        if (!window) ggml_backend_buffer_set_usage(ours.buffer, GGML_BACKEND_BUFFER_USAGE_WEIGHTS);
        (window ? bytes : bytes_outside) += ggml_backend_buffer_get_size(ours.buffer);
        for (auto* t = ggml_get_first_tensor(theirs.tensors); t; t = ggml_get_next_tensor(theirs.tensors, t))
            twins[t] = twin(ours.tensors, t, ours.buffer);
    }
    for (int l = from; l < to; ++l) {
        delta[l] = twins.at(owner.delta[l]);
        conv[l] = twins.at(owner.conv[l]);
        if (!is_sparse(l)) continue;
        const int a = l / 4;
        for (auto [ours, theirs] :
             {std::pair(keys, owner.keys), {values, owner.values}, {index, owner.index}, {index_raw, owner.index_raw}})
            ours[a] = twins.at(theirs[a]);
    }
    if (from <= 1 && to > 1) ngram = twins.at(owner.ngram);
    if (!batch) return nullptr;
    ggml_context* c = room_for_tensors();
    add_fresh(c, batch);
    parts.push_back({c, ggml_backend_alloc_ctx_tensors_from_buft(c, device.memory), 0, false});
    if (!parts.back().buffer) return "no memory for new rows of the cache";
    bytes += ggml_backend_buffer_get_size(parts.back().buffer);
    return nullptr;
}

void DeviceState::store(int a, int pos, int n) {
    const size_t row = keys[a]->nb[1];
    memcpy((char*) keys[a]->data + pos * row, fresh_keys->data, n * row);
    memcpy((char*) values[a]->data + pos * row, fresh_values->data, n * row);
}

void DeviceState::clear() {
    auto zero = [](ggml_tensor* t) {
        if (t) memset(t->data, 0, ggml_nbytes(t));
    };
    for (int l = 0; l < N_LAYER; ++l) {
        zero(delta[l]);
        zero(conv[l]);
    }
    zero(ngram);
}

void DeviceState::abandon() {
    parts.clear();
    release();
}

void DeviceState::release() {
    for (Part& p : parts) {
        if (p.buffer) ggml_backend_buffer_free(p.buffer);
        ggml_free(p.tensors);
    }
    parts.clear();
    fresh_keys = fresh_values = ngram = nullptr;
    for (int l = 0; l < N_LAYER; ++l) delta[l] = conv[l] = nullptr;
    for (int a = 0; a < N_SPARSE; ++a) keys[a] = values[a] = index[a] = index_raw[a] = nullptr;
    rows = most = from = to = lent = 0;
    bytes = bytes_outside = 0;
}

} // namespace tridrake
