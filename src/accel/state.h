// What the layers carry from one batch to the next, in memory that the device (NPU or GPU) and the CPU share.
#pragma once
#include "accel/device.h"
#include "model/spec.h"
#include <vector>

namespace tridrake {

struct DeviceState {
    static constexpr int CONV = 8192; // channels of the short convolutions
    static constexpr int DIM = 128,
                         HEADS = 32; // DeltaNet: matrices of 128 x 128, 32 per layer; index keys have 128 values too

    ~DeviceState() { release(); }

    // Room for `rows` tokens (a multiple of 256) in layers [from, to); the other layers' tensors stay nullptr. Returns an error text, or
    // nullptr.
    // batch = 0: the device writes the cache itself. On the NPU all of it then lies in the address window, which is good for about 200K tokens.
    // batch > 0, for the NPU: keys and values lie outside the window, like the weights. There the NPU can only read. It leaves the rows of a batch in
    // fresh_keys and fresh_values, and store() puts them in their place.
    // The NPU may borrow layers [from, lent).
    // most > rows: the cache can grow up to that with resize().
    const char* allocate(const Device& device, int rows, int batch, int from = 0, int to = N_LAYER, int lent = 0,
                         int most = 0);
    // layers before `to` that `owner` lends, in the same memory; `batch` as above
    const char* borrow(const Device& device, const DeviceState& owner, int batch, int to = N_LAYER);
    // A longer or shorter cache, in other memory; the rows that fit into both stay. Borrowers must have let go of it before. If memory runs out on
    // the way to a longer one, the state is as good as before.
    const char* resize(const Device& device, int rows);
    static inline int resize_fails_at =
        -1; // tests: resize() finds no memory for this one of the sparse layers, counted from 0

    bool outside() const { return fresh_keys; }

    // no_cache: keys, values and index stay nullptr; another processor holds them (gpu/attn.h). Set before allocate().
    bool no_cache = false;

    void store(int sparse_layer, int pos, int n);
    void release();
    void abandon(); // forgets the memory without giving it back
    void clear(); // an empty conversation. Keys and values stay: nothing looks at rows behind the last token.

    int rows = 0, from = 0, to = 0;
    int most = 0;             // rows that it can have
    size_t bytes = 0;         // in the window
    size_t bytes_outside = 0; // and outside it

    ggml_tensor* delta[N_LAYER] = {};                         // DeltaNet matrices [DIM, DIM, HEADS]
    ggml_tensor* conv[N_LAYER] = {};                          // inputs of the convolution, last 3 tokens: [3, CONV]
    ggml_tensor* ngram = nullptr;                             // the same for the n-gram layer: [9, CONV]
    ggml_type cache_type = GGML_TYPE_Q8_0; // Q8_0 or Q4_0: what keys and values are made of
    ggml_tensor *keys[N_SPARSE] = {}, *values[N_SPARSE] = {}; // [heads x 256, rows]; Q8_0 as KvCache wants it
    ggml_tensor *fresh_keys = nullptr,
                *fresh_values = nullptr;   // [heads x 256, batch], used by one layer after the other
    ggml_tensor* index[N_SPARSE] = {};     // index keys of finished blocks, fp16 [DIM, rows / BLOCK]
    ggml_tensor* index_raw[N_SPARSE] = {}; // index keys of the tokens in the unfinished block [DIM, BLOCK]

private:
    struct Part {
        ggml_context* tensors;
        ggml_backend_buffer_t buffer;
        size_t lent;     // bytes that can be borrowed: all, or none
        bool cache;      // nothing but keys and values
        int sparse = -1; // only those of this sparse layer
    };

    const char* add(const Device& device, int rows, int batch, int first, int end, bool lent);
    bool add_cache(const Device& device, const int* sparse, int count, int rows, bool lent, bool window, Part& made);
    void add_fresh(ggml_context* c, int batch);

    std::vector<Part> parts;
    int lent = 0; // layers before this one can be borrowed
};

} // namespace tridrake
