// Keys and values of the conversation, for the ten sparse-attention layers, in 8 bits (Q8_0).
//
// The layout is that of llama.cpp's own cache: one tensor per layer for keys and one for values, one row per token, in a row the 256 values of
// key/value head 0 and then of head 1. So when the NPU has read a prompt, the engine uses llama.cpp's cache in place and nothing is copied.
//
// Rows are only ever written behind the committed ones. A wrong guess leaves a row that the next pass overwrites.
#pragma once
#include "base/buffer.h"
#include "math/attend4.h"
#include "math/attend8.h"
#include "model/spec.h"
#include <algorithm>
#include <cstring>
#include <utility>

namespace tridrake {

class KvCache {
public:
    static constexpr size_t HEAD_BYTES = ATTEND_BYTES, ROW_BYTES = N_KV_HEAD * HEAD_BYTES; // 272, 544
    static constexpr size_t HEAD4_BYTES = ATTEND4_BYTES, ROW4_BYTES = N_KV_HEAD * HEAD4_BYTES; // 144, 288
    static_assert(HEAD_DIM == ATTEND_DIM);

    bool q4 = false; // Q4_0 keys and values (half the memory, a little less accurate) instead of Q8_0

    size_t head_bytes() const { return q4 ? HEAD4_BYTES : HEAD_BYTES; }
    size_t row_bytes() const { return q4 ? ROW4_BYTES : ROW_BYTES; }

    // memory of its own; pages count only once they are used
    void allocate(int rows) {
        own.alloc(size_t(2) * N_SPARSE * rows * row_bytes());
        for (int a = 0; a < N_SPARSE; ++a) {
            k[a] = own + size_t(2 * a) * rows * row_bytes();
            v[a] = own + size_t(2 * a + 1) * rows * row_bytes();
        }
        capacity = rows;
    }

    // from now on use somebody else's memory of the same layout; the old contents are gone
    void attach(uint8_t* const* keys, uint8_t* const* values, int rows, bool q4_) {
        own.release();
        q4 = q4_;
        for (int a = 0; a < N_SPARSE; ++a) {
            k[a] = keys[a];
            v[a] = values[a];
        }
        capacity = rows;
    }

    // back to memory of its own, for so many rows; what is in the other memory comes along
    void leave(int rows) {
        KvCache old;
        std::copy_n(k, N_SPARSE, old.k);
        std::copy_n(v, N_SPARSE, old.v);
        const size_t bytes = size_t(std::min(rows, capacity)) * row_bytes();
        std::swap(own.p, old.own.p);
        std::swap(own.n, old.own.n);
        allocate(rows);
        for (int a = 0; a < N_SPARSE; ++a) {
            memcpy(k[a], old.k[a], bytes);
            memcpy(v[a], old.v[a], bytes);
        }
    }

    bool uses(const uint8_t* keys_of_first_layer) const { return k[0] == keys_of_first_layer; }

    int rows() const { return capacity; }

    // layer index a (0..9), key/value head g, token position p
    uint8_t* key(int a, int g, int p) const { return k[a] + size_t(p) * row_bytes() + g * head_bytes(); }

    uint8_t* value(int a, int g, int p) const { return v[a] + size_t(p) * row_bytes() + g * head_bytes(); }

    void write(int a, int g, int p, const float* key_values, const float* value_values) {
        if (q4) {
            q40(key_values, key(a, g, p), HEAD_DIM);
            q40(value_values, value(a, g, p), HEAD_DIM);
        } else {
            q80(key_values, key(a, g, p), HEAD_DIM);
            q80(value_values, value(a, g, p), HEAD_DIM);
        }
    }

    // one stored row back to floats
    void read(int a, int g, int p, bool values, float* out) const {
        const uint8_t* row = values ? value(a, g, p) : key(a, g, p);
        if (q4) row4_to_float(row, out);
        else row8_to_float(row, out);
    }

private:
    uint8_t *k[N_SPARSE] = {}, *v[N_SPARSE] = {};
    int capacity = 0;
    Buffer<uint8_t> own;
};

} // namespace tridrake
