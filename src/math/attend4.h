// Attention arithmetic on keys and values stored in 4 bits (Q4_0: blocks of 32 values, 18 bytes each: a 16-bit scale and 16 bytes of
// nibbles; values 0..15 in the low nibbles, 16..31 in the high ones, less 8), with the query in 16 bits.
//
// The same split of the query as in attend8.h: q = 256 * hi + lo, both exact integers. A nibble is 4 bits, so its product with a
// 16-bit query part still fits an int16 and the dot product instruction takes 16 of them at once.
#pragma once
#include "math/attend8.h"

namespace tridrake {

constexpr int Q40_BYTES = 18;                              // one block of 32 values in Q4_0
constexpr int ATTEND4_BYTES = ATTEND_DIM / 32 * Q40_BYTES; // 144

// a stored row back to floats
static inline void row4_to_float(const uint8_t* row, float* out, int n = ATTEND_DIM) {
    for (int b = 0; b < n / 32; ++b, row += Q40_BYTES) {
        const float d = float(*(const f16*) row);
        const uint8_t* q = row + 2;
        for (int j = 0; j < 16; ++j) {
            out[b * 32 + j] = d * (int(q[j] & 15) - 8);
            out[b * 32 + j + 16] = d * (int(q[j] >> 4) - 8);
        }
    }
}

// query times one stored row
static inline float dot_row4(const uint8_t* row, const Query16& q) {
    float32x4_t s = vdupq_n_f32(0);
    const int32x4_t zero = vdupq_n_s32(0);
    const int8x16_t eight = vdupq_n_s8(8);
    const uint8x16_t fifteen = vdupq_n_u8(15);
    for (int b = 0; b < ATTEND_DIM / 32; b += 4, row += 4 * Q40_BYTES) {
        int32x4_t t[4];
        for (int i = 0; i < 4; ++i) {
            const uint8x16_t qs = vld1q_u8(row + i * Q40_BYTES + 2);
            const int8x16_t lo = vsubq_s8(vreinterpretq_s8_u8(vandq_u8(qs, fifteen)), eight);
            const int8x16_t hi = vsubq_s8(vreinterpretq_s8_u8(vshrq_n_u8(qs, 4)), eight);
            const int8_t *h = q.hi + (b + i) * 32, *l = q.lo + (b + i) * 32;
            const int32x4_t sh = vaddq_s32(vdotq_s32(zero, lo, vld1q_s8(h)), vdotq_s32(zero, hi, vld1q_s8(h + 16))),
                            sl = vaddq_s32(vdotq_s32(zero, lo, vld1q_s8(l)), vdotq_s32(zero, hi, vld1q_s8(l + 16)));
            t[i] = vaddq_s32(vshlq_n_s32(sh, 8), sl);
        }
        float16x4_t d = vld1_dup_f16((const f16*) row);
        d = vld1_lane_f16((const f16*) (row + Q40_BYTES), d, 1);
        d = vld1_lane_f16((const f16*) (row + 2 * Q40_BYTES), d, 2);
        d = vld1_lane_f16((const f16*) (row + 3 * Q40_BYTES), d, 3);
        s = vfmaq_f32(s, vcvtq_f32_s32(vpaddq_s32(vpaddq_s32(t[0], t[1]), vpaddq_s32(t[2], t[3]))), vcvt_f32_f16(d));
    }
    return vaddvq_f32(s) * q.step;
}

// out += w * one stored row
static inline void add_row4(const uint8_t* row, float w, float* out) {
    const int8x16_t eight = vdupq_n_s8(8);
    const uint8x16_t fifteen = vdupq_n_u8(15);
    for (int b = 0; b < ATTEND_DIM / 32; ++b, row += Q40_BYTES) {
        const float32x4_t a = vdupq_n_f32(w * float(*(const f16*) row));
        const uint8x16_t qs = vld1q_u8(row + 2);
        const int8x16_t lo = vsubq_s8(vreinterpretq_s8_u8(vandq_u8(qs, fifteen)), eight);
        const int8x16_t hi = vsubq_s8(vreinterpretq_s8_u8(vshrq_n_u8(qs, 4)), eight);
        const int16x8_t l0 = vmovl_s8(vget_low_s8(lo)), l1 = vmovl_high_s8(lo), h0 = vmovl_s8(vget_low_s8(hi)),
                        h1 = vmovl_high_s8(hi);
        float* o = out + b * 32;
        vst1q_f32(o, vfmaq_f32(vld1q_f32(o), vcvtq_f32_s32(vmovl_s16(vget_low_s16(l0))), a));
        vst1q_f32(o + 4, vfmaq_f32(vld1q_f32(o + 4), vcvtq_f32_s32(vmovl_high_s16(l0)), a));
        vst1q_f32(o + 8, vfmaq_f32(vld1q_f32(o + 8), vcvtq_f32_s32(vmovl_s16(vget_low_s16(l1))), a));
        vst1q_f32(o + 12, vfmaq_f32(vld1q_f32(o + 12), vcvtq_f32_s32(vmovl_high_s16(l1)), a));
        vst1q_f32(o + 16, vfmaq_f32(vld1q_f32(o + 16), vcvtq_f32_s32(vmovl_s16(vget_low_s16(h0))), a));
        vst1q_f32(o + 20, vfmaq_f32(vld1q_f32(o + 20), vcvtq_f32_s32(vmovl_high_s16(h0)), a));
        vst1q_f32(o + 24, vfmaq_f32(vld1q_f32(o + 24), vcvtq_f32_s32(vmovl_s16(vget_low_s16(h1))), a));
        vst1q_f32(o + 28, vfmaq_f32(vld1q_f32(o + 28), vcvtq_f32_s32(vmovl_high_s16(h1)), a));
    }
}

// floats to Q4_0 blocks, ggml's way: the scale is the largest absolute value over 7
static inline void q40(const float* x, uint8_t* y, int n) {
    for (int b = 0; b < n / 32; ++b, x += 32, y += Q40_BYTES) {
        float32x4_t m = vdupq_n_f32(0);
        for (int j = 0; j < 32; j += 4) m = vmaxq_f32(m, vabsq_f32(vld1q_f32(x + j)));
        const float d = vmaxvq_f32(m) / 7.f, id = d ? 1.f / d : 0.f;
        const f16 h = (f16) d;
        memcpy(y, &h, 2);
        int32x4_t v[8];
        for (int j = 0; j < 8; ++j) {
            v[j] = vcvtnq_s32_f32(vmulq_n_f32(vld1q_f32(x + 4 * j), id));
            v[j] = vaddq_s32(vminq_s32(vdupq_n_s32(7), vmaxq_s32(vdupq_n_s32(-8), v[j])), vdupq_n_s32(8));
        }
        const int8x16_t lo = vcombine_s8(vmovn_s16(vcombine_s16(vmovn_s32(v[0]), vmovn_s32(v[1]))),
                                         vmovn_s16(vcombine_s16(vmovn_s32(v[2]), vmovn_s32(v[3]))));
        const int8x16_t hi = vcombine_s8(vmovn_s16(vcombine_s16(vmovn_s32(v[4]), vmovn_s32(v[5]))),
                                         vmovn_s16(vcombine_s16(vmovn_s32(v[6]), vmovn_s32(v[7]))));
        vst1q_u8(y + 2, vorrq_u8(vreinterpretq_u8_s8(lo), vshlq_n_u8(vreinterpretq_u8_s8(hi), 4)));
    }
}

} // namespace tridrake
