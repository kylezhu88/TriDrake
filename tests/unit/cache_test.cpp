#include "cache/kv_cache.h"
#include "test.h"
#include <random>

using namespace tridrake;

static std::vector<float> normal(size_t n, uint32_t seed, float size = 1) {
    std::mt19937 g(seed);
    std::normal_distribution<float> d(0, size);
    std::vector<float> v(n);
    for (float& f : v) f = d(g);
    return v;
}

// the product with a 16-bit query is as good as the exact product with the stored row
TEST(sixteen_bit_query_times_stored_row_is_nearly_exact) {
    KvCache c;
    c.allocate(256);
    double worst = 0;
    for (int p = 0; p < 200; ++p) {
        const auto k = normal(HEAD_DIM, p), v = normal(HEAD_DIM, 1000 + p), q = normal(HEAD_DIM, 2000 + p, 3);
        c.write(3, 1, p, k.data(), v.data());
        Query16 query;
        query.set(q.data());
        float stored[HEAD_DIM];
        row8_to_float(c.key(3, 1, p), stored);
        double exact = 0, size = 0;
        for (int i = 0; i < HEAD_DIM; ++i) {
            exact += double(stored[i]) * q[i];
            size += std::fabs(double(stored[i]) * q[i]);
        }
        worst = std::max(worst, std::fabs(dot_row8(c.key(3, 1, p), query) - exact) / size);
    }
    CHECK(worst < 1e-5);
}

TEST(query_survives_extreme_values) {
    std::vector<float> q(HEAD_DIM, -5.f), k(HEAD_DIM, -2.f);
    q[0] = 5;
    uint8_t row[ATTEND_BYTES];
    q80(k.data(), row, HEAD_DIM);
    Query16 query;
    query.set(q.data());
    CHECK(std::fabs(dot_row8(row, query) - (255 * 10.f - 10.f)) < 1.f);
    std::fill(q.begin(), q.end(), 0.f);
    query.set(q.data());
    CHECK(dot_row8(row, query) == 0);
}

TEST(rows_are_added_with_their_weight) {
    const auto v = normal(HEAD_DIM, 5);
    uint8_t row[ATTEND_BYTES];
    q80(v.data(), row, HEAD_DIM);
    float stored[HEAD_DIM], out[HEAD_DIM];
    row8_to_float(row, stored);
    for (float& f : out) f = 1;
    add_row8(row, 0.25f, out);
    double worst = 0;
    for (int i = 0; i < HEAD_DIM; ++i) worst = std::max(worst, (double) std::fabs(out[i] - (1 + 0.25f * stored[i])));
    CHECK(worst < 1e-5);
}

// rows lie as in llama.cpp's cache tensors, and attaching foreign memory of that layout changes nothing else
TEST(cache_layout_is_that_of_llama_cpp) {
    KvCache c;
    c.allocate(256);
    CHECK(c.key(0, 1, 0) - c.key(0, 0, 0) == 272);
    CHECK(c.key(0, 0, 1) - c.key(0, 0, 0) == 544);
    CHECK(c.value(9, 1, 255) + 272 - c.key(0, 0, 0) == ptrdiff_t(2) * N_SPARSE * 256 * 544);
    std::vector<uint8_t> memory(size_t(20) * 512 * 544);
    uint8_t *k[N_SPARSE], *v[N_SPARSE];
    for (int a = 0; a < N_SPARSE; ++a) {
        k[a] = &memory[size_t(a) * 512 * 544];
        v[a] = &memory[size_t(10 + a) * 512 * 544];
    }
    CHECK(!c.uses(k[0]));
    c.attach(k, v, 512, false);
    CHECK(c.uses(k[0]) && c.rows() == 512);
    const auto x = normal(HEAD_DIM, 8), y = normal(HEAD_DIM, 9);
    c.write(4, 1, 300, x.data(), y.data());
    uint8_t want[ATTEND_BYTES];
    q80(y.data(), want, HEAD_DIM);
    CHECK(!memcmp(&memory[size_t(14) * 512 * 544 + 300 * 544 + 272], want, sizeof want));
}

TEST(a_cache_leaves_borrowed_memory_with_its_rows) {
    std::vector<uint8_t> memory(size_t(20) * 256 * 544);
    for (size_t i = 0; i < memory.size(); ++i) memory[i] = uint8_t(i * 7 + i / 544);
    uint8_t *k[N_SPARSE], *v[N_SPARSE];
    for (int a = 0; a < N_SPARSE; ++a) {
        k[a] = &memory[size_t(a) * 256 * 544];
        v[a] = &memory[size_t(10 + a) * 256 * 544];
    }
    KvCache c;
    c.allocate(1024);
    c.attach(k, v, 256, false);
    c.leave(1024);
    CHECK(!c.uses(k[0]) && c.rows() == 1024);
    for (int a = 0; a < N_SPARSE; ++a)
        CHECK(!memcmp(c.key(a, 0, 0), k[a], 256 * 544) && !memcmp(c.value(a, 0, 0), v[a], 256 * 544));
    c.value(9, 1, 1023)[271] = 1; // its own memory reaches this far
    c.leave(2048);                // and from there into a longer one
    CHECK(c.rows() == 2048 && c.value(9, 1, 1023)[271] == 1 && !memcmp(c.key(4, 0, 0), k[4], 256 * 544));
}

// Q4_0 rows: the product with a 16-bit query is nearly exact against the stored floats, and adding rows matches them
TEST(q4_rows_dot_and_add_match_their_floats) {
    uint8_t row[ATTEND4_BYTES];
    double worst_dot = 0, worst_add = 0;
    for (int p = 0; p < 100; ++p) {
        const auto k = normal(HEAD_DIM, p), q = normal(HEAD_DIM, 2000 + p, 3);
        q40(k.data(), row, HEAD_DIM);
        float stored[HEAD_DIM];
        row4_to_float(row, stored);
        Query16 query;
        query.set(q.data());
        double exact = 0, size = 0;
        for (int i = 0; i < HEAD_DIM; ++i) {
            exact += double(stored[i]) * q[i];
            size += std::fabs(double(stored[i]) * q[i]);
        }
        worst_dot = std::max(worst_dot, std::fabs(dot_row4(row, query) - exact) / size);
        float out[HEAD_DIM];
        for (float& f : out) f = 1;
        add_row4(row, 0.25f, out);
        for (int i = 0; i < HEAD_DIM; ++i)
            worst_add = std::max(worst_add, (double) std::fabs(out[i] - (1 + 0.25f * stored[i])));
    }
    CHECK(worst_dot < 1e-5);
    CHECK(worst_add < 1e-5);
}

// a Q4_0 cache: rows of 288 bytes, the engine reads them itself, and it is half the memory of Q8_0
TEST(q4_cache_lies_and_writes_as_q4_0) {
    KvCache c;
    c.q4 = true;
    c.allocate(64);
    CHECK(c.row_bytes() == 288 && c.head_bytes() == 144);
    CHECK(c.key(0, 1, 0) - c.key(0, 0, 0) == 144 && c.key(0, 0, 1) - c.key(0, 0, 0) == 288);
    const auto x = normal(HEAD_DIM, 8), y = normal(HEAD_DIM, 9);
    c.write(2, 1, 5, x.data(), y.data());
    uint8_t want[ATTEND4_BYTES], wantv[ATTEND4_BYTES];
    q40(x.data(), want, HEAD_DIM);
    q40(y.data(), wantv, HEAD_DIM);
    CHECK(!memcmp(c.key(2, 1, 5), want, sizeof want));
    CHECK(!memcmp(c.value(2, 1, 5), wantv, sizeof wantv));
    float k[HEAD_DIM], v[HEAD_DIM], expect[HEAD_DIM];
    c.read(2, 1, 5, false, k);
    c.read(2, 1, 5, true, v);
    row4_to_float(want, expect);
    CHECK(!memcmp(k, expect, sizeof k));
    row4_to_float(wantv, expect);
    CHECK(!memcmp(v, expect, sizeof v));
}
