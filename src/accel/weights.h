// The model's weights in the memory of the NPU or GPU, one buffer per layer. The device only reads them. The experts lie there as tiles, which
// the CPU engine reads too (Model::share). Other matrices of 4 bits are tiles as well; for the library they are Q4_K, or Q4_0
// if they have no minimum.
//
// On the NPU they are mapped outside the address window of the working memory.
#pragma once
#include "accel/device.h"
#include "model/weights.h"
#include <map>
#include <set>
#include <string>
#include <vector>

namespace tridrake {

class DeviceWeights {
public:
    ~DeviceWeights() { release(); }

    // These return an error text, or nullptr.
    // load: copies layers [from, to) and, if asked, the output head. The NPU may borrow the tiles of layers before `lent`.
    const char* load(const Model& M, const Device& device, int from, int to, bool head, int lent = 0);
    // load_attention: only what a sparse layer's attention needs (attn_* and indexer.*), for the GPU (gpu/attn.h).
    const char* load_attention(const Model& M, const Device& device, int layer);
    // borrow: layers [from, to), with those tiles from their owner. The device gets copies of the other weights, which it may lay out its own way.
    const char* borrow(const Model& M, const Device& device, const DeviceWeights& owner, int from, int to);
    void give_back(int from, int to = N_LAYER); // layers [from, to); the output head stays
    std::pair<const uint8_t*, size_t>
    memory(int layer) const; // where a layer that was loaded lies; {nullptr, 0} if it is not here
    double gib(int layer) const;
    void release();
    void abandon(); // forgets the memory without giving it back

    // GB that a GPU that writes needs beyond Model::shared_gb(), because some matrices of 4 bits have to get 8 there (Device::alike)
    static double widened_gb(const Model& M);

    ggml_tensor* get(const std::string& name) const; // nullptr if it was not loaded
    ggml_tensor* get(int layer, const char* name) const;
    std::map<std::string, Model::TilesAt> experts() const; // their tiles, by name

    bool pairs(const ggml_tensor* t) const { return in_pairs.count(t); } // how its tiles lie, see math/tiles.h

    size_t bytes = 0;
    // false: load() leaves out what the CPU computes for the NPU, the routed experts, 92% of the model, and the output head. Set it before
    bool routed = true;

private:
    struct Part {
        ggml_context* tensors;
        ggml_backend_buffer_t buffer;
        int layer = -1;  // or -1: the output head
        int tiles = 0;   // so many of the tensors, from the first one on, can be borrowed
        size_t lent = 0; // bytes
    };

    const char* load(const Model& M, const Device& device, const std::vector<std::string>& names, int layer = -1,
                     size_t tiles = 0);

    std::vector<Part> parts;
    std::map<std::string, ggml_tensor*> by_name;
    std::set<std::string> experts_here; // copied, not borrowed
    std::set<const ggml_tensor*> in_pairs;
};

} // namespace tridrake
