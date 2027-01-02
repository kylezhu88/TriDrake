// One processor and the layers it reads: its library, their weights, their state and their graph. A reader has one part or several (GraphReader).
#pragma once
#include "accel/graph.h"
#include "accel/session.h"
#include <memory>
#include <vector>

namespace tridrake {

struct Engine;

class Part {
public:
    // It reads layers [from, to), and with the last one the output head. If it is to write too, it holds the layers from `first` on.
    // With an owner it borrows state and any available tiles. The owner opens first and closes last.
    Part(const char* name, int from, int to, int first, const Part* owner = nullptr)
        : name(name), from(from), to(to), first(first), owner(owner) {}

    virtual ~Part() { close(); }

    Part(const Part&) = delete;
    Part& operator=(const Part&) = delete;

    // These return an error text, or nullptr.
    // open: the library, the weights, and room for `rows` tokens, which can grow to `most`. Whoever uses the library holds `lock`.
    const char* open(const Model& M, int rows, int most, Session& lock);
    // The first batch, in which the driver maps all this to the device. Whatever was in the state is gone afterwards.
    // lent: the engine may be using the cache already, so the batch stays away from the rows it could be in.
    const char* bring_up(bool lent);
    void close();

    // Another size of the cache, or other layers, while the reader is open. A borrower lets go first, then its owner resizes, then the borrower
    // holds again; it may have fewer or more layers then, 0 as well.
    void let_go(int layers);
    const char* hold(int layers);
    const char* resize(int rows, int first_layer); // the owner; it reads from this layer on
    // While a long text is read the borrower can have layers for itself, so that they count only once: own() loads the next one, then the owner can drop
    // it. fetch() and give_up() are the way back, from the last layer on. In between the owner must not write.
    const char* own(int layer);
    void give_up(int layer);
    void drop(int layer);
    const char* fetch(int layer);

    virtual void leaving(int /*from*/, int /*to*/) {} // before the owner drops layers

    virtual const char* returned() { return nullptr; } // after it has fetched them all again

    int lends =
        0; // the owner: layers before this one may be borrowed, or those before `from` if that is more. Set it before open()

    // What a batch leaves for the drafter and the choice of the next token.
    struct Results {
        std::vector<float>* features; // [5], see Reader; appended for the layers of this part
        std::vector<float>* logits;
        int wanted = 0; // features of so many of the last tokens
    };

    // A batch of any size through all layers of this part, cut into graphs that the device takes. b.from and b.to are filled in here.
    virtual const char* run(LayerGraph::Batch b, const Results& results);

    // The engine whose threads compute the experts, if this part leaves those to the CPU. Before the first read
    virtual void compute_on(Engine&) {}

    // Why the device must not be used now: other programs have taken its memory, or it has not recovered from that. nullptr: all is well.
    const char* trouble();

    virtual int most() const { return graph->max_tokens; } // tokens that it takes at once

    // bytes in the device's memory now. What is borrowed counts too, because Windows counts it for both.
    size_t holds() const {
        return weights.bytes + state.bytes + state.bytes_outside + (graph ? graph->working_bytes() : 0) + beside();
    }

    static inline bool hold_fails = false, fetch_fails = false; // tests: hold() or fetch() ends with an error

    const Device& used() const { return device; }

    Session& lock() const { return *session; } // for whoever uses the library, once it is open

    const char* const name;
    int from, to;
    const int first;
    // In hybrid mode only the state spans all layers. The NPU owns the prefix weights.
    int cpu_prefix = 0;

    DeviceWeights weights;
    DeviceState state;
    size_t buffers = 0;  // bytes of cache and working memory, after bring_up()
    double spent_ms = 0; // on all batches since bring_up(), or since somebody set it to zero

    // the cache lies where the engine can use it in place (Q8_0 or Q4_0): the GPU's memory, or outside the NPU's window
    virtual bool cache_lendable() const { return state.outside(); }

protected:
    // ---- what the versions decide

    virtual Device find() = 0;         // loads the library
    virtual const char* missing() = 0; // the error if there is no device

    virtual int fresh_rows(int /*rows*/) { return 0; } // see DeviceState::allocate


    virtual std::unique_ptr<LayerGraph> make_graph() = 0;

    virtual const char* take_working_memory(); // returns an error text, or nullptr

    virtual size_t beside() const { return 0; } // bytes of it that the graph does not know of

    virtual const char* after_first_batch() { return nullptr; } // the same; on the thread that brings the device up

    virtual void moved() {} // the cache lies elsewhere now

    // false: nobody knows whether the device has stopped. Then its memory stays until the process ends
    virtual bool before_close() { return true; }

    const Part* const owner;
    const Model* model = nullptr;
    Device device;
    ggml_backend_t backend = nullptr;
    std::unique_ptr<LayerGraph> graph;
    int tiles_lent = 0; // layers before this one have tiles that can be borrowed
    Session* session = nullptr;
};

} // namespace tridrake
