// The layers of Qwen4-35B-A3B as ggml operators, for a processor with a ggml library of its own.
//
// The operators, their order and their grouping follow llama.cpp's qwen4exp graph, because the libraries run these combinations as one step.
// What differs is around them: a token's row in the cache is its position, all sizes are known beforehand, and state is changed in place.
//
// A batch is one graph here. The NPU has to cut long texts into several, see npu/graph.h.
#pragma once
#include "accel/state.h"
#include "accel/weights.h"
#include "model/pictures.h"
#include "ggml-alloc.h"
#include <functional>
#include <initializer_list>
#include <memory>
#include <string>
#include <vector>

namespace tridrake {

class LayerGraph {
public:
    LayerGraph(ggml_backend_t device, const DeviceWeights& weights, DeviceState& state, int max_tokens)
        : max_tokens(max_tokens), from(state.from), to(state.to), device(device), W(weights), S(state) {}

    virtual ~LayerGraph();
    LayerGraph(const LayerGraph&) = delete;
    LayerGraph& operator=(const LayerGraph&) = delete;

    // tokens pos .. pos + n - 1 through layers [from, to)
    struct Batch {
        int from = 0, to = N_LAYER, pos = 0, n = 0;
        const float* embedding = nullptr;       // [n][N_EMBD], the start of all four streams
        const float* streams = nullptr;         // or the streams themselves, [n][N_STREAM][N_EMBD]
        const float* ngram = nullptr;           // [n][N_EMBD], rows of the n-gram table; needed for layer 1
        std::shared_ptr<const Positions> where; // of the whole text, if there are pictures in it
        int logits = 0;                         // for how many of the last tokens; only with to = N_LAYER
        bool features = false;                  // keep what the drafter reads: the mixed streams that enter five layers
        float* out = nullptr; // where the streams after the last of these layers go; with to < N_LAYER
        bool taps = false;    // keep inner results for tap()
    };

    // Returns an error text, or nullptr. The state is changed even if the last operators fail.
    const char* run(const Batch& b);

    // Tokens on their way through all layers one at a time, for a reader whose routed experts are computed elsewhere (npu/split_part.h). Between two
    // layers they wait in memory that the device and the CPU both see.
    struct Piece {
        ~Piece() { release(); }

        void release();
        const char* allocate(ggml_backend_t device, int most); // tokens; returns an error text, or nullptr
        static size_t bytes(int most);

        // [n][N_EMBD] each: what the experts of the last layer read, and where their weighted sums must be before the next one
        const float* mixed() const { return at(MIXED); }

        float* routed() { return at(ROUTED); }

        // after the last step the streams of the tokens whose scores are wanted, [logits][N_STREAM][N_EMBD]
        const float* streams() const { return at(STREAMS); }

        Batch b;       // from, to, streams, out and taps mean nothing here
        int layer = 0; // the next one. N_LAYER: only the last layer's experts are to be added
        int rows = 0;  // so many tokens need experts of the last layer. 0 after the last one if nobody wants logits
        std::vector<int> ids; // [rows][N_ACTIVE], and their weights
        std::vector<float> share;

    private:
        friend class LayerGraph;

        enum Place { STREAMS, INJECT, SHARED, MIXED, ROUTED, PLACES };

        static constexpr int WIDTH[PLACES] = {N_EMBD * N_STREAM, N_STREAM, N_EMBD, N_EMBD, N_EMBD};
        static size_t offset(int place, int most);
        float* at(Place p) const;
        ggml_tensor* tensor(ggml_context* c, Place p, int rows); // as part of a graph

        int most = 0;
        ggml_backend_buffer_t memory = nullptr;
        ggml_tensor* all = nullptr; // of `memory`, in the graph being built
    };

    // the next layer, up to its routed experts, after those of the layer before. Errors as with run()
    const char* advance(Piece& p);

    // One sparse layer's attention alone, for tokens [at, at + tokens): the mixed stream of the layer comes in
    // ([tokens][N_EMBD]) and its output goes out. For a processor that computes the attention for another one (gpu/attn.h).
    const char* attention_only(int l, const float* mixed, int tokens, int at, const std::shared_ptr<const Positions>& there,
                               float* out);
    // results of the last run: [logits][N_VOCAB]; tokens [first, first + rows) of the k-th set of features
    void logits(float* out) const;
    void features(int k, int first, int rows, float* out) const;
    // the kept inner results of the last run: name, layer, values per token
    void tap(const std::function<void(const char*, int, const std::vector<float>&, int)>& f) const;

    // The most working memory that any batch can need, without giving the device any work: how large it is, and to take it now. It holds a
    // little more than the largest batches ask for, because a smaller batch can fill it less neatly. Memory that has to grow during a read
    // costs the NPU a second, and the GPU 50 ms in almost every batch, because the mask grows with the text.
    // apart: for advance() with this piece, not for run()
    virtual const char* measure(size_t& size, Piece* apart = nullptr);
    const char* reserve();

    virtual size_t working_bytes() const { return memory ? ggml_gallocr_get_buffer_size(memory, 0) : 0; }

    // For the first batch, which only makes the driver map everything: a cache outside the NPU's window keeps its rows, because the CPU may be
    // using them already.
    bool trial = false;

    const int max_tokens; // in a batch
    int from, to;         // the layers of the batches to come, for measure()

    // of the last run: building the graphs, the device, and the CPU's work between the graphs and on their inputs
    double build_ms = 0, run_ms = 0, pick_ms = 0;
    int nodes = 0, graphs = 0;
    int grown = 0; // how often the working memory was too small, ever

protected:
    struct Mix {
        ggml_tensor *x, *inject; // the mixed stream, and how much of the layer's output each stream gets
    };

    static constexpr int INDEX_HEADS = 4; // of the queries that pick blocks

    // ---- what a device may do differently

    virtual const char* prepare() { return nullptr; } // before a batch

    virtual void begin(); // an empty graph
    virtual void mask_inputs();

    // Picks each query's blocks for sparse attention. The result goes to attend().
    virtual ggml_tensor* choose(ggml_tensor* queries, int l, int first);
    virtual void store(int sparse_layer, ggml_tensor* keys, ggml_tensor* values); // the new rows into the cache

    // once the picks are chosen and the rows stored; a graph may end here if these tensors live on
    virtual bool before_attention(std::initializer_list<ggml_tensor**>) { return true; }

    virtual ggml_tensor* attend(ggml_tensor* queries, ggml_tensor* mask, int l, int first); // [heads x 256, n - first]

    // A sparse layer whose attention is computed elsewhere: the graph is cut here, the mixed stream is handed over,
    // and the result is a tensor of the next graph. nullptr: attention() does it in this graph.
    virtual ggml_tensor* elsewhere(Mix& m, ggml_tensor*& streams, int l, int first) {
        (void) m; (void) streams; (void) l; (void) first;
        return nullptr;
    }

    // for measure(): where batches end that can need the most working memory, and what is done instead of collect()
    virtual std::vector<int> largest() const { return {S.rows}; }

    virtual void measured() {}

    virtual void fill_inputs();

    virtual void collect() {} // after each graph

    // ---- for them

    bool finish(); // checks the graph, runs it and keeps the results
    bool is_measuring() const { return measuring; } // the graph only measures, nothing runs
    ggml_tensor* input(ggml_type type, int64_t a, int64_t b, const void* data);

    template <class T> ggml_tensor* input(ggml_type type, int64_t a, int64_t b, const std::vector<T>& data) {
        ggml_tensor* t = input(type, a, b, nullptr);
        const auto* from = (const uint8_t*) data.data();
        inputs.back().own.assign(from, from + data.size() * sizeof(T));
        return t;
    }

    ggml_tensor* add(ggml_tensor* t); // t is computed at this point of the graph
    ggml_tensor* keep(ggml_tensor* t, const char* name, int l);
    ggml_tensor* weight(int l, const char* name);
    ggml_tensor* rms(ggml_tensor* x, ggml_tensor* weight);
    ggml_tensor* rope(ggml_tensor* x, ggml_tensor* positions, bool plain);
    ggml_tensor* position_input(const std::vector<int>& places, bool& plain);
    void sparse_inputs();

    // inputs that all sparse layers share
    struct Sparse {
        ggml_tensor *rows = nullptr, *positions, *block_positions, *block_mask, *block_rows, *tail_rows;
        // For words a position is one number, for pieces of pictures it is three. The libraries take four per token then.
        bool plain, plain_blocks;
        int cached, blocks, first_block, new_blocks;
    } sp;

    struct Filling {
        ggml_tensor* t;
        const void* data;
        std::vector<uint8_t> own;
        std::function<void(void*)> write; // or it is written straight into the device's memory, if the CPU sees that
    };

    std::vector<Filling> inputs;

    ggml_backend_t device;
    const DeviceWeights& W;
    DeviceState& S;
    ggml_gallocr_t memory = nullptr;
    ggml_context* c = nullptr;
    ggml_cgraph* g = nullptr;
    int pos = 0, n = 0;
    std::shared_ptr<const Positions> where;
    std::string err;

private:
    const char* start(const Batch& b); // an empty graph for these tokens
    ggml_tensor* spread(const float* embedding);
    // Layer l up to its experts. x: the streams. last: only the tokens with logits go on, and `n` is their number then. false: none do
    bool mixer(ggml_tensor*& x, const Batch& b, int l, bool last);
    Mix mix(ggml_tensor* streams, const char* part, int l);
    ggml_tensor* combine(ggml_tensor* streams, ggml_tensor* out, ggml_tensor* inject);
    ggml_tensor* ngram_layer(ggml_tensor* streams, ggml_tensor* rows);
    ggml_tensor* deltanet(ggml_tensor* x, int l);
    // for tokens [first, n); all tokens go into the cache. nullptr if there are none or something failed
    ggml_tensor* attention(Mix& m, ggml_tensor*& streams, int l, int first);
    ggml_tensor* head(ggml_tensor* streams);
    ggml_tensor* last_rows(ggml_tensor* t, ggml_tensor* rows, bool streams);
    ggml_tensor* experts(ggml_tensor* x, int l);
    std::pair<ggml_tensor*, ggml_tensor*> route(ggml_tensor* x,
                                                int l); // [N_ACTIVE, n] experts, [1, N_ACTIVE, n] weights
    ggml_tensor* shared_expert(ggml_tensor* x, int l);  // the one that every token uses
    // the last `history` tokens and those of x, tokens first, for a causal convolution; the state moves on
    ggml_tensor* with_history(ggml_tensor* x, ggml_tensor* history);

    bool taps = false;

    struct Kept {
        ggml_tensor* t;
        const char* name;
        int layer;
        std::vector<float> values;
    };

    std::vector<Kept> kept;
    ggml_tensor *out_logits = nullptr, *out_streams = nullptr, *out_features[5] = {};
    float* streams_to = nullptr;
    bool measuring = false; // the graph is not to run
    size_t needed = 0;      // for the largest one, once measured
    std::vector<float> got_logits, got_features[5];
};

} // namespace tridrake
