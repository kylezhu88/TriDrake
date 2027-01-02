// Reads with our own graph and memory, on the NPU (docs/NPU.md), on the GPU (docs/GPU.md), or on both: then the NPU takes a batch through the
// first layers and goes on with the next one while the GPU takes it through the rest. Each has the weights and the state of its own layers, or the
// GPU has them all, to write too, and the NPU borrows its share (accel/lend.h). Then the cache begins small and grows with the text, and the NPU
// gives back layers when that needs their room.
#pragma once
#include "accel/part.h"
#include "accel/reader.h"
#include "accel/room.h"
#include <deque>
#include <functional>
#include <future>
#include <memory>

namespace tridrake {

class GraphReader : public Reader {
public:
    // The parts follow each other without a gap, from layer 0 to the last.
    // begin_with: rows of the cache at first, if it is to grow; reserve: GiB of graphics memory that must stay free then
    GraphReader(const char* name, Cost cost, std::vector<std::unique_ptr<Part>> parts, int begin_with = 0,
                std::function<double()> reserve = {})
        : Reader(name), reserve(std::move(reserve)), costs(cost), parts(std::move(parts)), begin_with(begin_with),
          npu_most(npu_layers()), full_name(name) {}

    ~GraphReader() override { close(); }

    Cost cost() const override { return costs; }

    static Cost cost_of_both(int npu_layers); // on long texts the GPU is what they wait for

    bool open(const char* path, int ctx, Model& M) override;
    void close() override;
    bool give(Engine& e, Drafter* d) override;
    bool give_unfinished(Engine& e, Drafter* d) override;
    const char* shortage(int tokens, double more = 0) override;

    void compute_on(Engine& e) override {
        for (auto& p : parts) p->compute_on(e);
    }

    bool lends_cache() const override;
    // The reader's cache is Q4_0 for long texts (in the GPU's memory); the engine's own is Q8_0.
    void widen_cache(Engine& e, int n);
    void narrow_cache(Engine& e, int a, int n, const DeviceState& state);
    void lend_cache(Engine& e) override;
    bool make_room(int tokens) override;
    bool can_hold(int tokens) override;
    bool room_to_read(int read, int tokens) override;
    bool spread(int read, int tokens) override;
    bool gather() override;
    int better_size(int tokens) const override;
    void shrink(int rows) override;

    int rows() const { return parts.back()->state.rows; } // of the cache now

    const std::function<double()> reserve;

    const std::vector<std::unique_ptr<Part>>& all_parts() const { return parts; }

    int npu_layers() const { return parts.size() > 1 ? parts[0]->to : 0; }

    double graphics_memory_used() const; // GiB; what Windows says, or what we know of if it does not

    bool takes() const override { return true; }

    bool sees() const override { return true; }

    Spare spare() override; // the GPU, if it takes part

    void halt() override;
    bool take(Engine& e) override;
    // After hybrid generation the GPU suffix is current. Copy only the CPU layers back to the reader.
    bool take_prefix(Engine& e, int layers);

    // for a writer that goes on in the memory of this reader
    bool holds(const Engine& e) const {
        return seen == e.history && shares_cache(e) && e.wrote_from >= e.n;
    } // the engine's state is here too

    bool give_back(Engine& e); // the state is now that of all of the engine's tokens; the engine gets it
    void clear() override;
    bool own(const std::vector<int>& t, int to, const std::function<void(int, const float*)>& each) override;

private:
    // what a batch needs from the CPU: rows of the embedding table and of the n-gram table on the SSD
    struct Inputs {
        int pos = -1, n = 0;
        std::vector<float> embedding, ngram;
    };

    Inputs prepare(const int* text, int pos, int n) const;
    std::shared_ptr<const Positions> positions(const int* text, int n) const; // nullptr: there are only words
    bool step(const std::vector<int>& all, int pos, int n, int features) override;
    bool drain() override;
    void bring_up();
    DeviceState& state_of(int layer) const;

    const DeviceState& cache_of(int sparse) const {
        return state_of(4 * sparse + 3);
    } // keys and values of a sparse layer

    void hand_over(Engine& e);
    void attach(Engine& e); // to the cache where it is now
    int size_for(int tokens) const;
    int layers_at(int rows) const; // that the NPU can have then; -1: there is no room for so many rows
    bool resize(int rows, int npu_layers);
    const char* move(int rows, int npu_layers);
    double cache_gib(int rows) const;
    // bytes of one row of keys (or values) in the reader's cache: 544 in Q8_0, 288 in Q4_0
    size_t cache_row_bytes() const { return ggml_row_size(cache_of(0).keys[0]->type, N_KV_HEAD * HEAD_DIM); }             // keys and values of all layers
    std::vector<Step> steps_from(int rows) const; // the sizes that the cache can have before it is so long
    Layout layout_for(int read, int tokens) const;
    bool finish_behind(); // the second processor's batches
    void set_out();       // who works, in which batches

    Cost costs;
    std::vector<std::unique_ptr<Part>> parts;
    std::vector<Part*> at_work;     // those that have layers
    const int begin_with, npu_most; // layers that the NPU has at first; it never gets more
    const char* const full_name;
    Session second; // the lock of the second part's library; the first one uses Reader::session
    Model* model = nullptr;
    int alone = 0; // the last ones of the NPU's layers, which the GPU does not have at the moment, see spread()
    std::future<Inputs> next; // of the following batch, prepared while the device works
    // Batches that the second part still has to do or is doing, each after the one before it: an error text, or nullptr.
    std::deque<std::shared_future<const char*>> behind;
    std::vector<float> between[3]; // the streams on their way from the first part to the second, 50 MB for a full batch
    int turn = 0;                  // the buffer for the next batch
    std::vector<float> logits;
};

} // namespace tridrake
