#include "accel/graph_reader.h"
#include "accel/room.h"
#include "base/leave.h"
#include "base/parallel.h"
#include "model/ngram.h"
#include <algorithm>
#include <cstring>

namespace tridrake {

bool GraphReader::open(const char*, int ctx, Model& M) {
    ggml_log_set(Session::message, nullptr);
    model = &M;
    if (begin_with) parts.back()->lends = 27; // for spread()
    const double t = now_ms();
    const int most = round_context(ctx), rows = begin_with ? std::min(most, round_context(begin_with)) : most;
    std::map<std::string, Model::TilesAt> experts;
    auto failed = [&](const char* s) {
        for (auto& p : parts) p->close();
        return fail(s);
    };
    // The GPU first: ggml.dll, which comes with the NPU, starts the GPU's library too, and that must find its settings.
    for (size_t i = parts.size(); i-- > 0;) {
        Part& p = *parts[i];
        if (const char* s = p.open(M, rows, most, i ? second : session)) return failed(s);
        experts.merge(p.weights.experts());
        leave_if_asked("opening");
    }
    load_ms = now_ms() - t;
    if (experts.empty()) M.tile_here(); // the CPU computes with them alone, see npu/split_part.h
    if (experts.empty() ? !M.L[0].gate_tiles : !M.share(experts))
        return fail("the experts in its memory are not laid out as expected");
    set_out();
    start_up([this] { bring_up(); });
    engine_works(false);
    return true;
}

void GraphReader::set_out() {
    at_work.clear();
    for (auto& p : parts)
        if (p->to > p->from) at_work.push_back(p.get());
    batch = at_work[0]->most();
    if (at_work.size() > 1) batch -= batch % at_work[1]->most();
}

Reader::Cost GraphReader::cost_of_both(int npu_layers) {
    constexpr double GPU = 2.7, BEST = 1.6,
                     SPLIT = 27; // ms per token: the GPU alone, and with so many layers on the NPU
    if (!npu_layers) return {300, GPU};
    return {380, GPU - (GPU - BEST) * std::min(1., npu_layers / SPLIT)};
}

// NPU and GPU stand still meanwhile. The NPU lets go first and the GPU's cache moves layer by layer, so there is never more memory in use than
// before or after.
const char* GraphReader::move(int rows, int npu_layers) {
    Part &gpu = *parts.back(), &npu = *parts[0];
    npu.let_go(npu_layers);
    if (const char* s = gpu.resize(rows, npu_layers)) return s;
    if (const char* s = npu.hold(npu_layers)) return s;
    session.beating = npu_layers > 0;
    name = npu_layers ? full_name : gpu.name;
    costs = cost_of_both(npu_layers);
    set_out();
    return nullptr;
}

bool GraphReader::resize(int rows, int layers) {
    Session::Use use(session), gpu(parts.back()->lock());
    const double t = now_ms(), used = graphics_room().used;
    const int had = npu_layers();
    const bool shared = user && user->cache.uses((const uint8_t*) cache_of(0).keys[0]->data);
    const char* const s = move(rows, layers);
    if (shared) attach(*user);
    if (getenv("TRIDRAKE_TRACE"))
        fprintf(
            stderr,
            "  cache for %d tokens after %.0f ms; the NPU reads %d layers, before %d; %.2f GiB in use, before %.2f\n",
            this->rows(), now_ms() - t, npu_layers(), had, graphics_room().used, used);
    if (!s) return true;
    stage = FAILED;
    return fail(s);
}

// It begins with begin_with rows. A step takes 0.1 to 0.4 s, and rows that nobody needs cost the NPU a layer for every 40,000 or so.
int GraphReader::size_for(int tokens) const {
    constexpr int STEP = 32768;
    const int most = parts.back()->state.most;
    int rows = std::min(most, round_context(begin_with));
    while (rows < tokens && rows < most) rows += std::min(rows, STEP);
    return std::min(rows, most);
}

double GraphReader::graphics_memory_used() const {
    if (const Room room = graphics_room(); room.known) return room.used;
    double bytes = 0;
    for (auto& p : parts) bytes += double(p->holds());
    return bytes / 1073741824. + OTHERS_USE;
}

int GraphReader::layers_at(int rows) const {
    const double limit = graphics_room().limit, used = graphics_memory_used();
    std::vector<double> held;
    for (int l = 0; l < npu_layers(); ++l) held.push_back(parts[0]->weights.gib(l));
    double left = limit - used - graphics_room_taken;
    if (!npu_layers()) left -= 0.5; // the NPU's working memory
    const double more = 2. * N_SPARSE * cache_row_bytes() * (rows - this->rows()) / 1073741824.;
    if (more < 0) // the NPU may take layers back that it had before
        for (int l = npu_layers(); l < npu_most; ++l) {
            held.push_back(parts.back()->weights.gib(l));
            left -= held.back();
        }
    const int keep = layers_to_keep(left, held, more, reserve());
    // The first cpu_prefix layers have no GPU copy. Their experts are also in use by the CPU.
    return keep < parts.back()->cpu_prefix ? -1 : keep;
}

static constexpr const char* NO_ROOM = "other programs use too much graphics memory for a longer cache";

bool GraphReader::make_room(int tokens) {
    if (tokens <= rows()) return true;
    if (!ready() || !gather()) return false;
    if (tokens > parts.back()->state.most) return fail("the text does not fit into the context");
    const int want = size_for(tokens), layers = layers_at(want);
    if (layers < 0) return fail(NO_ROOM);
    return resize(want, layers);
}

bool GraphReader::can_hold(int tokens) {
    if (tokens <= rows()) return true;
    if (!ready()) return false;
    if (tokens > parts.back()->state.most) return fail("the text does not fit into the context");
    if (layers_at(size_for(tokens)) >= 0) return true;
    short_of_memory = true;
    return fail(NO_ROOM);
}

const char* GraphReader::shortage(int tokens, double more) {
    if (const char* s = Reader::shortage(tokens, more)) return s;
    if (const char* s = parts.back()->trouble()) return s;
    const bool grows = tokens > rows() && tokens <= parts.back()->state.most;
    return grows && layers_at(size_for(tokens)) < 0 ? NO_ROOM : nullptr;
}

bool GraphReader::room_to_read(int read, int tokens) {
    const int next = std::min(tokens, read + batch);
    if (next <= rows()) return true;
    return finish_behind() && can_hold(tokens) && make_room(next); // the last batches are in the memory that moves now
}

bool GraphReader::finish_behind() {
    const char* s = nullptr;
    for (auto& f : behind)
        if (const char* e = f.get(); e && !s) s = e;
    behind.clear();
    return s ? fail(s) : true;
}

double GraphReader::cache_gib(int rows) const {
    return 2. * N_SPARSE * cache_row_bytes() * rows / 1073741824.;
}

std::vector<Step> GraphReader::steps_from(int rows) const {
    std::vector<Step> steps;
    for (int size = rows; size < this->rows(); size = size_for(size + 1)) steps.push_back({size, layers_at(size)});
    return steps;
}

Layout GraphReader::layout_for(int read, int tokens) const {
    const Part& owner = *parts.back();
    // only for a GPU that writes and an NPU that borrows
    if (!begin_with || parts.size() < 2 || owner.cpu_prefix || alone || !npu_most ||
        tokens - read < 30000 * change_costs)
        return {};
    const int most = owner.state.most, whole = std::max(rows(), size_for(std::min(tokens + 2048, most)));
    Reading r{.from = read,
              .to = tokens,
              .free = graphics_room().limit - graphics_memory_used() - graphics_room_taken - reserve(),
              .layer = owner.weights.gib(0),
              .cache = cache_gib(whole) / N_LAYER,
              .now = npu_layers()};
    for (int l = 0; l < r.now; ++l) r.free += parts[0]->weights.gib(l) + cache_gib(rows()) / N_LAYER;
    if (!r.now) r.free -= 0.5;                               // the NPU's working memory
    r.free -= 1.28 * (cache_gib(whole) - cache_gib(rows())); // with the working memory, see room.cpp
    std::vector<Step> otherwise;
    for (int size = rows();; size = size_for(size + 1)) {
        otherwise.push_back({size, size == rows() ? r.now : std::max(0, layers_at(size))});
        if (size >= whole) break;
    }
    return best_layout(r, otherwise);
}

// Every layer is loaded at its new place first, then the engine learns where its experts are now, and only then the old place is given back. So whatever
// fails on the way, the engine can go on.
bool GraphReader::spread(int read, int tokens) {
    const Layout to = layout_for(read, tokens);
    if (!to.total) return true;
    Session::Use use(session), gpu(parts.back()->lock());
    Part &owner = *parts.back(), &npu = *parts[0];
    const double t = now_ms(), used = graphics_memory_used();
    const int had = npu_layers(), whole = std::max(rows(), size_for(std::min(tokens + 2048, owner.state.most)));
    const bool shared = user && user->cache.uses((const uint8_t*) cache_of(0).keys[0]->data);
    npu.let_go(to.shared);
    npu.to = to.shared;
    owner.leaving(to.shared, to.total);
    const char* s = nullptr;
    alone = to.total - to.shared;
    for (int l = to.shared; l < to.total && !s; ++l) {
        s = npu.own(l);
        if (!s && model->share_layer(l, npu.weights.experts()))
            s = "the experts in the NPU's memory are not laid out as expected";
        if (!s) owner.drop(l);
    }
    const double loaded = now_ms();
    if (!s) s = owner.resize(whole, to.total);
    if (!s) s = npu.hold(to.total);
    if (shared) attach(*user);
    session.beating = true;
    name = full_name;
    costs = cost_of_both(to.total);
    set_out();
    if (getenv("TRIDRAKE_TRACE"))
        fprintf(stderr,
                "  for %d tokens the NPU reads %d layers, %d of them alone, before %d; cache for %d; %.0f ms, %.0f of "
                "them for the weights; "
                "%.2f GiB in use, before %.2f\n",
                tokens - read, to.total, alone, had, this->rows(), now_ms() - t, loaded - t, graphics_memory_used(),
                used);
    if (!s) return true;
    stage = FAILED;
    return fail(s);
}

bool GraphReader::gather() {
    if (!alone) return true;
    if (!ready() || !finish_behind()) return false;
    Session::Use use(session), gpu(parts.back()->lock());
    Part &owner = *parts.back(), &npu = *parts[0];
    const double t = now_ms();
    const int total = npu.to, rest = total - alone;
    const bool shared = user && user->cache.uses((const uint8_t*) cache_of(0).keys[0]->data);
    const char* s = nullptr;
    for (int l = total - 1; l >= rest && !s; --l) {
        s = owner.fetch(l);
        if (!s && model->share_layer(l, owner.weights.experts()))
            s = "the experts in the GPU's memory are not laid out as expected";
        if (!s) npu.give_up(l);
    }
    if (!s) s = owner.returned();
    if (!s) alone = 0;
    const int keeps = rest < 4 ? 0 : rest; // fewer do not pay, see room.cpp
    if (!s) s = move(rows(), keeps);
    if (shared) attach(*user);
    if (getenv("TRIDRAKE_TRACE"))
        fprintf(stderr, "  the GPU has all layers again after %.0f ms; the NPU keeps %d; %.2f GiB in use\n",
                now_ms() - t, npu_layers(), graphics_memory_used());
    if (!s) return true;
    stage = FAILED;
    return fail(s);
}

int GraphReader::better_size(int tokens) const {
    if (!begin_with || !ready() || alone || layout_for(0, tokens).total) return 0;
    return best_start(tokens, steps_from(size_for(1)), npu_layers(),
                      [](int layers) { return cost_of_both(layers).token; });
}

void GraphReader::shrink(int rows) {
    if (!gather()) return;
    const int layers = layers_at(rows);
    if (rows >= this->rows() || layers <= npu_layers()) return;
    clear();
    resize(rows, layers);
}

void GraphReader::bring_up() {
    const double t = now_ms();
    for (size_t i = parts.size(); i-- > 0;) {
        if (const char* s = parts[i]->bring_up(lends_cache())) return failed_to_start(s);
        buffers += parts[i]->buffers;
        leave_if_asked("mapping");
    }
    map_ms = now_ms() - t;
    if (getenv("TRIDRAKE_TRACE")) {
        for (auto& p : parts)
            fprintf(stderr, "  %s: layers %d to %d, GiB: weights %.2f, state and cache %.2f, working memory %.2f\n",
                    p->name, p->from, p->to - 1, p->weights.bytes / 1073741824.,
                    (p->state.bytes + p->state.bytes_outside) / 1073741824.,
                    (p->buffers - p->state.bytes) / 1073741824.);
        const Room room = graphics_room();
        const double asked = now_ms();
        graphics_room_is_gone(0);
        fprintf(stderr, "  NPU and GPU, all programs: %.2f of %.2f GiB; asking takes %.1f ms\n", room.used, room.limit,
                now_ms() - asked);
    }
    clear();
    ready_at = now_ms();
    stage.store(READY, std::memory_order_release);
}

void GraphReader::clear() {
    Session::Use use(session);
    for (auto& p : parts) p->state.clear();
    seen.clear();
    featn = 0;
}

// If the last part owns the state of all layers, its tensors are always there. The borrower's lie at the same addresses, but it has none any more after
// the cache or the layers could not be moved.
DeviceState& GraphReader::state_of(int layer) const {
    DeviceState& last = parts.back()->state;
    return layer >= last.from ? last : parts[0]->state;
}

GraphReader::Inputs GraphReader::prepare(const int* text, int pos, int n) const {
    Inputs x{pos, n, std::vector<float>(size_t(n) * N_EMBD), std::vector<float>(size_t(n) * N_EMBD)};
    for (int i = 0; i < n; ++i) model->embedding(text[pos + i], &x.embedding[size_t(i) * N_EMBD]);
    ngram_rows(*model, text, pos, n, x.ngram.data());
    return x;
}

std::shared_ptr<const Positions> GraphReader::positions(const int* text, int n) const {
    if (!model->pictures.any()) return nullptr;
    auto p = std::make_shared<const Positions>(model->pictures, text, n);
    return p->plain() ? nullptr : p;
}

bool GraphReader::step(const std::vector<int>& all, int pos, int n, int features) {
    if (const char* s = parts.back()->trouble()) {
        short_of_memory = true;
        return fail(s);
    }
    leave_if_asked("reading");
    Inputs x;
    if (next.valid()) x = next.get();
    if (x.pos != pos || x.n != n) x = prepare(all.data(), pos, n);
    if (model->rows_missing) return fail(Model::NO_ROWS);
    const int left = (int) all.size() - pos - n;
    if (left > 0)
        next = std::async(std::launch::async, [this, text = all.data(), from = pos + n, count = std::min(batch, left)] {
            return prepare(text, from, count);
        });
    auto failed = [&](const char* s) {
        for (auto& f : behind) f.wait(); // their errors would only repeat this one
        behind.clear();
        return fail(s);
    };
    LayerGraph::Batch b;
    b.pos = pos;
    b.n = n;
    b.embedding = x.embedding.data();
    b.ngram = x.ngram.data();
    b.logits = left ? 0 : 1;
    b.where = positions(all.data(), pos + n);
    const Part::Results results{feat, &logits, features};
    if (at_work.size() == 1) {
        const char* s = at_work[0]->run(b, results);
        return s ? failed(s) : true;
    }
    // Each part appends the features of its own layers, so both can do that at once. The second part is at most two batches behind, so
    // nobody uses the third buffer.
    std::vector<float>& streams = between[turn];
    turn = (turn + 1) % 3;
    streams.resize(std::max(streams.size(), size_t(n) * N_STREAM * N_EMBD));
    b.out = streams.data();
    if (const char* s = at_work[0]->run(b, results)) return failed(s);
    while (behind.size() > 1) {
        const char* s = behind.front().get();
        behind.pop_front();
        if (s) return failed(s);
    }
    b.embedding = b.ngram = nullptr;
    b.out = nullptr;
    b.streams = streams.data();
    std::shared_future<const char*> before;
    if (!behind.empty()) before = behind.back();
    auto rest = [this, b, results, before]() mutable -> const char* {
        const char* s = before.valid() ? before.get() : nullptr;
        before = {}; // or every batch would keep the one before it
        return s ? s : at_work[1]->run(b, results);
    };
    behind.push_back(std::async(std::launch::async, std::move(rest)).share());
    return true;
}

bool GraphReader::drain() {
    if (next.valid()) next.get(); // after a stop: it reads the caller's text, and the next read may be of another one
    const char* s = nullptr;
    for (auto& f : behind)
        if (const char* e = f.get(); e && !s) s = e;
    behind.clear();
    if (s) {
        short_of_memory = false; // this is worse
        return fail(s);
    }
    s = parts.back()->trouble(); // then the last batch may be nonsense
    if (!s) return true;
    const bool said = short_of_memory;
    short_of_memory = true;
    return said ? false : fail(s);
}

bool GraphReader::own(const std::vector<int>& t, int to, const std::function<void(int, const float*)>& each) {
    constexpr int ROWS = 32;
    Session::Use use(session);
    if (user && user->wrote_from < (int) seen.size()) return fail("the engine has overwritten the text");
    if (!ready() || !make_room(to)) return false;
    std::vector<float> all, streams[2];
    for (int i = (int) seen.size(); i < to; i += ROWS) {
        const int n = std::min(ROWS, to - i);
        const Inputs x = prepare(t.data(), i, n);
        LayerGraph::Batch b;
        b.pos = i;
        b.n = b.logits = n;
        b.where = positions(t.data(), i + n);
        b.embedding = x.embedding.data();
        b.ngram = x.ngram.data();
        for (Part* p : at_work) {
            streams[1].resize(size_t(n) * N_STREAM * N_EMBD);
            b.out = p->to < N_LAYER ? streams[1].data() : nullptr;
            if (const char* s = p->run(b, {nullptr, &all})) return fail(s);
            streams[0].swap(streams[1]);
            b.streams = streams[0].data();
        }
        for (int k = 0; k < n; ++k) each(i + k, &all[size_t(k) * N_VOCAB]);
    }
    if (user) user->wrote_from = INT_MAX;
    seen.assign(t.begin(), t.begin() + to);
    return true;
}

// the engine keeps a convolution's history as [position % RING][channel], the reader as [channel][token]
static void unpack_history(const ggml_tensor* t, int n, float* ring) {
    const auto* from = (const float*) t->data;
    const int tokens = (int) t->ne[0], channels = (int) t->ne[1];
    for (int k = 0; k < tokens; ++k) {
        float* o = ring + size_t((n - tokens + k) & (Engine::RING - 1)) * channels;
        for (int c = 0; c < channels; ++c) o[c] = from[size_t(c) * tokens + k];
    }
}

static void pack_history(const float* ring, int n, ggml_tensor* t) {
    auto* to = (float*) t->data;
    const int tokens = (int) t->ne[0], channels = (int) t->ne[1];
    for (int k = 0; k < tokens; ++k) {
        const float* from = ring + size_t((n - tokens + k) & (Engine::RING - 1)) * channels;
        for (int c = 0; c < channels; ++c) to[size_t(c) * tokens + k] = from[c];
    }
}

Reader::Spare GraphReader::spare() {
    if (!ready()) return {};
    return {parts.back()->used(), &parts.back()->lock(), parts.back()->name};
}

bool GraphReader::lends_cache() const {
    for (auto& p : parts)
        if (p->cache_lendable()) return true;
    return false;
}

void GraphReader::widen_cache(Engine& e, int n) {
    if (e.cache.rows() < n) e.cache.leave(std::max(n, e.cache.rows()));
    std::vector<std::function<void()>> work;
    for (int a = 0; a < N_SPARSE; ++a) {
        const DeviceState& state = cache_of(a);
        const ggml_tensor* k = state.keys[a];
        const ggml_tensor* v = state.values[a];
        work.push_back([=, &e] {
            const ggml_type_traits* t = ggml_get_type_traits(GGML_TYPE_Q4_0);
            const size_t half = ggml_row_size(GGML_TYPE_Q4_0, HEAD_DIM);
            float kf[HEAD_DIM], vf[HEAD_DIM];
            for (int p = 0; p < n; ++p)
                for (int g = 0; g < N_KV_HEAD; ++g) {
                    t->to_float((const uint8_t*) k->data + size_t(p) * k->nb[1] + g * half, kf, HEAD_DIM);
                    t->to_float((const uint8_t*) v->data + size_t(p) * v->nb[1] + g * half, vf, HEAD_DIM);
                    e.cache.write(a, g, p, kf, vf);
                }
        });
    }
    in_parallel(work);
}

void GraphReader::narrow_cache(Engine& e, int a, int n, const DeviceState& state) {
    const ggml_type_traits* t8 = ggml_get_type_traits(GGML_TYPE_Q8_0);
    const size_t half = ggml_row_size(GGML_TYPE_Q4_0, HEAD_DIM);
    uint8_t* const keys = (uint8_t*) state.keys[a]->data;
    uint8_t* const values = (uint8_t*) state.values[a]->data;
    float row[HEAD_DIM];
    for (int p = 0; p < n; ++p)
        for (int g = 0; g < N_KV_HEAD; ++g) {
            t8->to_float(e.cache.key(a, g, p), row, HEAD_DIM);
            ggml_quantize_chunk(GGML_TYPE_Q4_0, row, keys + size_t(p) * state.keys[a]->nb[1] + g * half, 0, 1,
                                HEAD_DIM, nullptr);
            t8->to_float(e.cache.value(a, g, p), row, HEAD_DIM);
            ggml_quantize_chunk(GGML_TYPE_Q4_0, row, values + size_t(p) * state.values[a]->nb[1] + g * half, 0, 1,
                                HEAD_DIM, nullptr);
        }
}

void GraphReader::attach(Engine& e) {
    uint8_t *k[N_SPARSE], *v[N_SPARSE];
    for (int a = 0; a < N_SPARSE; ++a) {
        k[a] = (uint8_t*) cache_of(a).keys[a]->data;
        v[a] = (uint8_t*) cache_of(a).values[a]->data;
    }
    e.cache.attach(k, v, rows(), cache_of(0).keys[0]->type == GGML_TYPE_Q4_0);
}

void GraphReader::lend_cache(Engine& e) {
    if (e.cache_moves) e.cache_moves();
    attach(e);
    e.wrote_from = INT_MAX; // what it wrote before went into its own memory
    user = &e;
    if (rows() < parts.back()->state.most)
        e.more_rows = [this](int rows) {
            if (make_room(rows)) return true;
            user = nullptr;
            return false;
        };
}

// the state of all tokens in `seen`, into the engine
void GraphReader::hand_over(Engine& e) {
    const int n = (int) seen.size();
    e.team.idle();
    std::vector<std::function<void()>> work;
    bytes = 0;
    for (int l = 0; l < N_LAYER; ++l) {
        const int a = l / 4;
        const DeviceState& state = state_of(l);
        if (!is_sparse(l)) {
            const size_t size = ggml_nbytes(state.delta[l]);
            bytes += size + ggml_nbytes(state.conv[l]);
            work.push_back(
                [=, &e, &state] { memcpy(e.delta_state + (l - a) * (size / 4), state.delta[l]->data, size); });
            work.push_back([=, &e, &state] {
                unpack_history(state.conv[l], n, e.conv_ring + size_t(l) * Engine::RING * DeviceState::CONV);
            });
            continue;
        }
        const size_t finished = size_t(n / BLOCK) * Engine::DIM * sizeof(f16);
        bytes += finished;
        work.push_back([=, &e, &state] {
            memcpy(e.index_pool + size_t(a) * (e.ctx / BLOCK + 1) * Engine::DIM, state.index[a]->data, finished);
            for (int p = n / BLOCK * BLOCK; p < n; ++p)
                memcpy(e.index_raw + (size_t(a) * Engine::RING + (p & (Engine::RING - 1))) * Engine::DIM,
                       (const float*) state.index_raw[a]->data + size_t(p % BLOCK) * Engine::DIM,
                       Engine::DIM * sizeof(float));
        });
    }
    work.push_back([=, this, &e] { unpack_history(state_of(1).ngram, n, e.ngram_ring.p); });
    in_parallel(work);

    if (!e.cache.uses((const uint8_t*) cache_of(0).keys[0]->data)) {
        if (cache_of(0).keys[0]->type == GGML_TYPE_Q4_0) widen_cache(e, n); // Q4_0 that the engine cannot use in place
        else lend_cache(e);
    }
    e.taken(seen.data(), n);
}

bool GraphReader::give_back(Engine& e) {
    Session::Use use(session);
    seen = e.history;
    featn = 0;
    logits.clear();
    hand_over(e);
    e.wrote_from = INT_MAX;
    return true;
}

// This works too if the reader has failed after the read, while it made room for the answer: what it has read is not touched by that.
bool GraphReader::give(Engine& e, Drafter* d) {
    if (logits.empty()) return fail("no logits");
    if (!give_unfinished(e, d)) return false;
    memcpy(e.logits.p, logits.data(), N_VOCAB * sizeof(float));
    e.next[0] = int(std::max_element(logits.begin(), logits.end()) - logits.begin());
    e.nextv[0] = logits[e.next[0]];
    return true;
}

bool GraphReader::give_unfinished(Engine& e, Drafter* d) {
    Session::Use use(session);
    const int n = (int) seen.size();
    if (n < 1 || n > e.ctx || n > rows()) return fail("the text does not fit into the engine's context");
    if (user && user->wrote_from < n) return fail("the engine has overwritten the text");
    double t = now_ms();
    save_ms = 0;
    hand_over(e);
    fill_ms = now_ms() - t;

    t = now_ms();
    if (d) give_features(*d);
    draft_ms = now_ms() - t;
    return true;
}

bool GraphReader::take(Engine& e) {
    return take_prefix(e, N_LAYER);
}

bool GraphReader::take_prefix(Engine& e, int layers) {
    Session::Use use(session);
    const int n = e.n;
    if (n < 1) return fail("there is nothing to take over");
    if (!ready() || !make_room(n)) return false;
    const double t = now_ms();
    e.settle(layers);
    const bool shared = e.cache.uses((const uint8_t*) cache_of(0).keys[0]->data);
    // index keys of the blocks that the reader finished itself are still here
    const int had = shared ? known(seen, e.history, e.wrote_from) / BLOCK : 0;
    std::vector<std::function<void()>> work;
    for (int l = 0; l < layers; ++l) {
        const int a = l / 4;
        const DeviceState& state = state_of(l);
        if (!is_sparse(l)) {
            const size_t size = ggml_nbytes(state.delta[l]);
            work.push_back(
                [=, &e, &state] { memcpy(state.delta[l]->data, e.delta_state + (l - a) * (size / 4), size); });
            work.push_back([=, &e, &state] {
                pack_history(e.conv_ring + size_t(l) * Engine::RING * DeviceState::CONV, n, state.conv[l]);
            });
            continue;
        }
        work.push_back([=, &e, &state] {
            memcpy((f16*) state.index[a]->data + size_t(had) * Engine::DIM,
                   e.index_pool + (size_t(a) * (e.ctx / BLOCK + 1) + had) * Engine::DIM,
                   size_t(n / BLOCK - had) * Engine::DIM * sizeof(f16));
            for (int p = n / BLOCK * BLOCK; p < n; ++p)
                memcpy((float*) state.index_raw[a]->data + size_t(p % BLOCK) * Engine::DIM,
                       e.index_raw + (size_t(a) * Engine::RING + (p & (Engine::RING - 1))) * Engine::DIM,
                       Engine::DIM * sizeof(float));
        });
        if (shared) continue;
        if (state.keys[a]->type == GGML_TYPE_Q4_0) {
            work.push_back([=, &e, &state] { narrow_cache(e, a, n, state); });
            continue;
        }
        work.push_back([=, &e, &state] { memcpy(state.keys[a]->data, e.cache.key(a, 0, 0), n * KvCache::ROW_BYTES); });
        work.push_back(
            [=, &e, &state] { memcpy(state.values[a]->data, e.cache.value(a, 0, 0), n * KvCache::ROW_BYTES); });
    }
    work.push_back([=, this, &e] { pack_history(e.ngram_ring.p, n, state_of(1).ngram); });
    in_parallel(work);
    if (!shared && cache_of(0).keys[0]->type != GGML_TYPE_Q4_0) lend_cache(e);
    e.wrote_from = INT_MAX;
    seen = e.history;
    featn = 0;
    logits.clear(); // they belong to another token
    take_ms = now_ms() - t;
    return true;
}

void GraphReader::halt() {
    Reader::halt();
    second.keep(); // after the first one, as everywhere
}

// never leave while the driver is still mapping: ending the process then can jam the NPU for minutes
void GraphReader::close() {
    wait();
    stage = STARTING;
    if (next.valid()) next.get();
    for (auto& f : behind) f.wait();
    behind.clear();
    session.stop();
    second.stop();
    for (auto& p : parts) p->close();
}

} // namespace tridrake
