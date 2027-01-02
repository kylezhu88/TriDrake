// Sparse attention: the other 10 layers. An index of blocks of 4 tokens picks the best 512 blocks, attention runs over those and the unfinished tail.
#include "cpu/engine.h"
#include <algorithm>

namespace tridrake {

void Engine::pool_key(int a, int block, const float* sum) {
    const Layer& y = M.L[a * 4 + 3];
    float o[DIM];
    for (int i = 0; i < DIM; ++i) o[i] = sum[i] * 0.25f;
    const float f = rms_scale(o, DIM, NORM_EPS);
    for (int i = 0; i < DIM; ++i) o[i] *= f * y.index_k_norm[i];
    static thread_local Rope rp;
    rp.set(block * 4); // the only caller reads no pictures
    rp.apply(o);
    to_f16(o, index_pool + (size_t(a) * (ctx / 4 + 1) + block) * DIM, DIM);
}

void Engine::attention(Me& me, int l) {
    const Layer& y = M.L[l];
    const int a = l / 4;
    float* raw = index_raw + size_t(a) * RING * DIM;
    f16* pool = index_pool + size_t(a) * (ctx / 4 + 1) * DIM;
    const uint8_t *x[MAX_ROWS], *xb[MAX_ROWS];
    for (int r = 0; r < R; ++r) {
        x[r] = mixed_q80 + r * 34 * 64;
        xb[r] = (const uint8_t*) (mixed_bf16 + r * N_EMBD);
    }
    team.stage(
        me, T_QKV, 616,
        [&](int u) {
            auto part = [&](const Mat& m, int i, const uint8_t* const* in, float* o, int os) {
                mul(m, m.p + size_t(i) * 16 * m.rb, 16, in, R, o + i * 16, os);
            };
            if (u < 512)
                part(y.q, u, x, sq.p, 8192);
            else if (u < 544)
                part(y.k, u - 512, x, sk.p, 1024);
            else if (u < 576)
                part(y.v, u - 544, x, sk + 512, 1024);
            else if (u < 608)
                part(y.index_q, u - 576, xb, siq.p, 512);
            else
                part(y.index_k, u - 608, xb, sik.p, 128);
        },
        [&] {
            for (int r = 0; r < R; ++r) {
                const int p = pos + r;
                if (a == 0) rope[r].set(where.at(p));
                for (int g = 0; g < 2; ++g) {
                    float* k = sk + r * 1024 + g * HEAD_DIM;
                    const float* v = k + 512;
                    const float f = rms_scale(k, HEAD_DIM, NORM_EPS);
                    for (int i = 0; i < HEAD_DIM; ++i) k[i] *= f * y.k_norm[i];
                    rope[r].apply(k);
                    cache.write(a, g, p, k, v);
                }
                memcpy(raw + size_t(p & (RING - 1)) * DIM, sik + r * 128, DIM * 4);
                if (p % 4 == 3) {
                    float o[DIM];
                    const float* b = raw + size_t((p - 3) & (RING - 1)) * DIM;
                    for (int i = 0; i < DIM; ++i) o[i] = (b[i] + b[DIM + i] + b[2 * DIM + i] + b[3 * DIM + i]) * 0.25f;
                    const float f = rms_scale(o, DIM, NORM_EPS);
                    for (int i = 0; i < DIM; ++i) o[i] *= f * y.index_k_norm[i];
                    Rope first;
                    first.set(where.at(p - 3));
                    first.apply(o);
                    to_f16(o, pool + size_t(p / 4) * DIM, DIM);
                }
                for (int h = 0; h < 4; ++h) {
                    float* q = siq + r * 512 + h * DIM;
                    const float f = rms_scale(q, DIM, NORM_EPS);
                    for (int i = 0; i < DIM; ++i) q[i] *= f * y.index_q_norm[i];
                    rope[r].apply(q);
                    to_f16(q, siq16 + r * 512 + h * DIM, DIM);
                }
            }
        });
    const int most = (pos + R) / 4;
    const bool pickblocks =
        most > 512; // more than 2,048 tokens: attend to the best 512 blocks of 4 and the unfinished tail
    if (pickblocks)
        team.stage(
            me, T_ATT, (most + 127) / 128,
            [&](int u) { // each thread keeps only blocks above a floor taken from the previous token; the result is still the exact best 512
                for (int b = u * 128; b < std::min(most, u * 128 + 128); ++b)
                    for (int r = 0; r < R; ++r) {
                        if (b >= (pos + r + 1) / 4) continue;
                        float s = 0;
                        for (int h = 0; h < 4; ++h)
                            s += std::max(0.f, dot16(siq16 + r * 512 + h * DIM, pool + size_t(b) * DIM + 0, DIM));
                        if (s >= pick_floor[a]) candidates[me.t][r].push_back({s, b});
                    }
            },
            [&] {
                float low = INFINITY;
                for (int r = 0; r < R; ++r) {
                    const int nv = (pos + r + 1) / 4;
                    auto& c = merged;
                    c.clear();
                    for (int t = 0; t < team.T; ++t) {
                        c.insert(c.end(), candidates[t][r].begin(), candidates[t][r].end());
                        candidates[t][r].clear();
                    }
                    if ((int) c.size() < std::min(nv, 512)) {
                        ++rescans;
                        c.clear();
                        for (int b = 0; b < nv; ++b) {
                            float s = 0;
                            for (int h = 0; h < 4; ++h)
                                s += std::max(0.f, dot16(siq16 + r * 512 + h * DIM, pool + size_t(b) * DIM, DIM));
                            c.push_back({s, b});
                        }
                    }
                    auto better = [](const std::pair<float, int>& x, const std::pair<float, int>& y) {
                        return x.first > y.first || (x.first == y.first && x.second < y.second);
                    };
                    if (c.size() > 1536) {
                        std::nth_element(c.begin(), c.begin() + 1536, c.end(), better);
                        low = std::min(low, c[1536].first);
                        c.resize(1536);
                    } else {
                        float m = INFINITY;
                        for (auto& x : c) m = std::min(m, x.first);
                        low = std::min(low, m * 0.95f);
                    }
                    if (c.size() > 512) {
                        std::nth_element(c.begin(), c.begin() + 512, c.end(), better);
                        c.resize(512);
                    }
                    auto& v = picks[r];
                    v.clear();
                    for (auto& x : c) v.push_back(x.second);
                    std::sort(v.begin(), v.end());
                }
                pick_floor[a] = low;
            });
    team.stage(
        me, T_ATT, 16 * R,
        [&](int u) {
            const int r = u / 16, h = u % 16, g = h / 8, p = pos + r;
            float* qf = sq + r * 8192 + h * 512;
            float* gate = qf + HEAD_DIM;
            const float f = rms_scale(qf, HEAD_DIM, NORM_EPS);
            for (int i = 0; i < HEAD_DIM; ++i) qf[i] *= f * y.q_norm[i];
            rope[r].apply(qf);
            Query16 query;
            query.set(qf);
            static thread_local std::vector<int> id;
            static thread_local std::vector<float> w;
            id.clear();
            if (pickblocks) {
                for (int b : picks[r])
                    for (int k = 0; k < 4; ++k) id.push_back(b * 4 + k);
                for (int t = (p + 1) / 4 * 4; t <= p; ++t) id.push_back(t);
            } else
                for (int t = 0; t <= p; ++t) id.push_back(t);
            const int m = (int) id.size();
            w.resize((m + 3) & ~3);
            float mx = -INFINITY;
            const uint8_t *keys = cache.key(a, g, 0), *values = cache.value(a, g, 0);
            const size_t row = cache.row_bytes();
            const bool q4 = cache.q4;
            for (int j = 0; j < m; ++j) {
                w[j] = (q4 ? dot_row4(keys + size_t(id[j]) * row, query) : dot_row8(keys + size_t(id[j]) * row, query)) *
                       (1.f / 16);
                mx = std::max(mx, w[j]);
            }
            for (int j = m; j < (int) w.size(); ++j) w[j] = -INFINITY;
            float32x4_t z = vdupq_n_f32(0);
            for (int j = 0; j < m; j += 4) {
                float32x4_t e = vexp(vsubq_f32(vld1q_f32(&w[j]), vdupq_n_f32(mx)));
                vst1q_f32(&w[j], e);
                z = vaddq_f32(z, e);
            }
            const float iz = 1.f / vaddvq_f32(z);
            float o[HEAD_DIM] = {};
            for (int j = 0; j < m; ++j) {
                if (q4) add_row4(values + size_t(id[j]) * row, w[j] * iz, o);
                else add_row8(values + size_t(id[j]) * row, w[j] * iz, o);
            }
            for (int i = 0; i < HEAD_DIM; i += 4)
                vst1q_f32(o + i, vmulq_f32(vld1q_f32(o + i), vsigmoid(vld1q_f32(gate + i))));
            q80(o, out_q80 + r * 34 * 128 + h * 8 * 34, HEAD_DIM);
        },
        [] {});
}

} // namespace tridrake
