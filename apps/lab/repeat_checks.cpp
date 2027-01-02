// Does the reader compute the same every time? The author of ToRc has seen that Qualcomm's NPU library now and then returns 32 neighbouring values of a
// product wrong by a few percent, and right when the same graph runs again. Averages such as the perplexity hide that; reading a text several times shows it.
#include "npu_jobs.h"
#include <cstdlib>

namespace tridrake::lab {

namespace {

constexpr size_t STATE = size_t(Engine::STATE_HEADS) * Engine::DIM * Engine::DIM, WIDE = size_t(N_KV_HEAD) * HEAD_DIM;

// everything that a reader hands over
struct Result {
    std::vector<float> keys, values, state, conv, logits; // [sparse layer][token][WIDE], the same, [DeltaNet layer][STATE], [layer][RING][8192]
    std::vector<f16> index;
};

uint64_t hash(uint64_t h, const void* p, size_t bytes) {
    const uint8_t* b = (const uint8_t*) p;
    for (size_t i = 0; i + 8 <= bytes; i += 8) {
        uint64_t w;
        memcpy(&w, b + i, 8);
        h = (h ^ w) * 0x9E3779B97F4A7C15ull;
        h ^= h >> 29;
    }
    return h;
}

uint64_t hash(const Result& r) {
    uint64_t h = 1;
    for (const auto* v : {&r.keys, &r.values, &r.state, &r.conv, &r.logits}) h = hash(h, v->data(), v->size() * 4);
    return hash(h, r.index.data(), r.index.size() * sizeof(f16));
}

Result result(const Engine& e, int n) {
    Result r;
    r.keys.resize(size_t(N_SPARSE) * n * WIDE);
    r.values.resize(r.keys.size());
    float *k = r.keys.data(), *v = r.values.data();
    for (int a = 0; a < N_SPARSE; ++a)
        for (int p = 0; p < n; ++p)
            for (int g = 0; g < N_KV_HEAD; ++g, k += HEAD_DIM, v += HEAD_DIM) {
                e.cache.read(a, g, p, false, k);
                e.cache.read(a, g, p, true, v);
            }
    r.state.assign(e.delta_state.p, e.delta_state + e.delta_state.n);
    // the reader fills in only the last three tokens of the ring
    for (int l = 0; l < N_LAYER; ++l)
        if (l % 4 != 3)
            for (int j = 1; j <= 3; ++j) {
                const float* row = e.conv_ring + (size_t(l) * Engine::RING + ((n - j) & (Engine::RING - 1))) * 8192;
                r.conv.insert(r.conv.end(), row, row + 8192);
            }
    for (int a = 0; a < N_SPARSE; ++a) {
        const f16* row = e.index_pool + size_t(a) * (e.ctx / 4 + 1) * Engine::DIM;
        r.index.insert(r.index.end(), row, row + size_t(n / 4) * Engine::DIM);
    }
    r.logits.assign(e.logits.p, e.logits + N_VOCAB);
    return r;
}

// the first row that differs, how many do, and which of its values; rows are in the order in which they are computed
void compare(const char* what, const std::vector<float>& x, const std::vector<float>& y, size_t wide, size_t per_layer) {
    size_t rows = 0, first = SIZE_MAX;
    for (size_t r = 0; r * wide < x.size(); ++r)
        if (memcmp(&x[r * wide], &y[r * wide], wide * 4)) {
            ++rows;
            first = std::min(first, r);
        }
    if (!rows) return;
    size_t from = wide, to = 0, count = 0;
    for (size_t i = 0; i < wide; ++i)
        if (x[first * wide + i] != y[first * wide + i]) {
            from = std::min(from, i);
            to = i;
            ++count;
        }
    printf("    %s: %zu of %zu rows differ; first in layer %zu, row %zu: %zu values from %zu to %zu, error %.4f\n", what, rows, x.size() / wide,
           first / per_layer, first % per_layer, count, from, to, relative_error(&x[first * wide], &y[first * wide], wide));
}

} // namespace

// text/times
int npu_repeat(NpuBench b, const std::string& v) {
    const auto p = split(v, '/');
    const auto t = load<int>(b.ref + "/" + p[0] + ".ids");
    const int n = (int) t.size(), times = p.size() > 1 ? atoi(p[1].c_str()) : 10;
    Result first;
    uint64_t want = 0;
    int other = 0;
    double ms = 0;
    for (int k = 0; k < times; ++k) {
        b.r.clear();
        b.e.reset();
        b.d.reset();
        if (!b.r.read(t, 0) || !b.r.give(b.e, nullptr)) return 1;
        ms += b.r.read_ms;
        Result now = result(b.e, n);
        const uint64_t h = hash(now);
        printf("  %2d: %016llx%s\n", k + 1, (unsigned long long) h, k && h != want ? "  DIFFERENT" : "");
        if (!k) {
            first = std::move(now);
            want = h;
        } else if (h != want) {
            ++other;
            compare("keys (sparse layers)", now.keys, first.keys, WIDE, n);
            compare("values (sparse layers)", now.values, first.values, WIDE, n);
            compare("DeltaNet state", now.state, first.state, STATE, 1);
            compare("convolution (DeltaNet layers)", now.conv, first.conv, 8192, 3);
            printf("    logits: error %.4f\n", relative_error(now.logits.data(), first.logits.data(), N_VOCAB));
        }
        fflush(stdout);
    }
    printf("%s, %d tokens read %d times by %s, %.0f tokens/s: %d results differ from the first\n", p[0].c_str(), n, times, b.r.name, n * 1e3 * times / ms,
           other);
    return other ? 1 : 0;
}

} // namespace tridrake::lab
