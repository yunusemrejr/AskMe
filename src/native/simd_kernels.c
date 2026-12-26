/*
 * AskMe Native SIMD Kernels (C11, zero external dependencies).
 *
 * Uses GCC/Clang function multiversioning via __attribute__((target("avx2,fma")))
 * with runtime __builtin_cpu_supports("avx2") dispatch so the binary remains
 * portable across all x86_64 CPUs while achieving full 256-bit AVX2+FMA speed
 * on modern consumer processors.
 */

#include <stddef.h>
#include <stdint.h>
#include <string.h>

#if (defined(__x86_64__) || defined(_M_X64)) && (defined(__GNUC__) || defined(__clang__))
#include <immintrin.h>
#define ASKME_HAS_X86_SIMD 1
#else
#define ASKME_HAS_X86_SIMD 0
#endif

static int g_has_avx2_fma = -1;

static inline int askme_cpu_avx2_fma(void) {
#if ASKME_HAS_X86_SIMD
    int v = g_has_avx2_fma;
    if (v < 0) {
        __builtin_cpu_init();
        v = (__builtin_cpu_supports("avx2") && __builtin_cpu_supports("fma")) ? 1 : 0;
        g_has_avx2_fma = v;
    }
    return v;
#else
    return 0;
#endif
}

int askme_simd_level(void) {
    return askme_cpu_avx2_fma() ? 2 : 0;
}

static inline float relu6_scalar(float x) {
    if (x < 0.0f) return 0.0f;
    if (x > 6.0f) return 6.0f;
    return x;
}

#if ASKME_HAS_X86_SIMD

__attribute__((target("avx2,fma")))
static inline float hsum256_ps(__m256 v) {
    __m128 hi = _mm256_extractf128_ps(v, 1);
    __m128 lo = _mm256_castps256_ps128(v);
    __m128 s = _mm_add_ps(lo, hi);
    __m128 shuf = _mm_movehdup_ps(s);
    __m128 sums = _mm_add_ps(s, shuf);
    shuf = _mm_movehl_ps(shuf, sums);
    sums = _mm_add_ss(sums, shuf);
    return _mm_cvtss_f32(sums);
}

__attribute__((target("avx2,fma")))
static float dot_f32_avx2(const float *a, const float *b, size_t n) {
    __m256 acc0 = _mm256_setzero_ps();
    __m256 acc1 = _mm256_setzero_ps();
    size_t i = 0;
    for (; i + 16 <= n; i += 16) {
        acc0 = _mm256_fmadd_ps(_mm256_loadu_ps(a + i), _mm256_loadu_ps(b + i), acc0);
        acc1 = _mm256_fmadd_ps(_mm256_loadu_ps(a + i + 8), _mm256_loadu_ps(b + i + 8), acc1);
    }
    acc0 = _mm256_add_ps(acc0, acc1);
    for (; i + 8 <= n; i += 8) {
        acc0 = _mm256_fmadd_ps(_mm256_loadu_ps(a + i), _mm256_loadu_ps(b + i), acc0);
    }
    float sum = hsum256_ps(acc0);
    for (; i < n; ++i) {
        sum += a[i] * b[i];
    }
    return sum;
}

__attribute__((target("avx2,fma")))
static float dot_i8_f32_avx2(const int8_t *q, float scale, const float *b, size_t n) {
    __m256 acc0 = _mm256_setzero_ps();
    __m256 acc1 = _mm256_setzero_ps();
    size_t i = 0;
    for (; i + 16 <= n; i += 16) {
        __m128i q8 = _mm_loadu_si128((const __m128i *)(q + i));
        __m256i i32_0 = _mm256_cvtepi8_epi32(q8);
        __m256i i32_1 = _mm256_cvtepi8_epi32(_mm_srli_si128(q8, 8));
        __m256 f0 = _mm256_cvtepi32_ps(i32_0);
        __m256 f1 = _mm256_cvtepi32_ps(i32_1);
        acc0 = _mm256_fmadd_ps(f0, _mm256_loadu_ps(b + i), acc0);
        acc1 = _mm256_fmadd_ps(f1, _mm256_loadu_ps(b + i + 8), acc1);
    }
    acc0 = _mm256_add_ps(acc0, acc1);
    for (; i + 8 <= n; i += 8) {
        __m128i q8 = _mm_loadl_epi64((const __m128i *)(q + i));
        __m256 f0 = _mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(q8));
        acc0 = _mm256_fmadd_ps(f0, _mm256_loadu_ps(b + i), acc0);
    }
    float sum = hsum256_ps(acc0);
    for (; i < n; ++i) {
        sum += (float)q[i] * b[i];
    }
    return sum * scale;
}

__attribute__((target("avx2,fma")))
static int32_t dot_i8_i8_avx2(const int8_t *a, const int8_t *b, size_t n) {
    __m256i acc = _mm256_setzero_si256();
    size_t i = 0;
    for (; i + 16 <= n; i += 16) {
        __m128i a8 = _mm_loadu_si128((const __m128i *)(a + i));
        __m128i b8 = _mm_loadu_si128((const __m128i *)(b + i));
        __m256i a16 = _mm256_cvtepi8_epi16(a8);
        __m256i b16 = _mm256_cvtepi8_epi16(b8);
        __m256i prod = _mm256_madd_epi16(a16, b16);
        acc = _mm256_add_epi32(acc, prod);
    }
    __m128i hi = _mm256_extracti128_si256(acc, 1);
    __m128i lo = _mm256_castsi256_si128(acc);
    __m128i s = _mm_add_epi32(lo, hi);
    s = _mm_add_epi32(s, _mm_shuffle_epi32(s, 0x4E));
    s = _mm_add_epi32(s, _mm_shuffle_epi32(s, 0xB1));
    int32_t sum = _mm_cvtsi128_si32(s);
    for (; i < n; ++i) {
        sum += (int32_t)a[i] * (int32_t)b[i];
    }
    return sum;
}

__attribute__((target("avx2,fma")))
static void conv1x1_nhwc_avx2(
    const float *in_data,
    const float *weights,
    const float *bias,
    const float *residual,
    float *out_data,
    size_t spatial,
    size_t ic,
    size_t oc,
    int relu6
) {
    const __m256 vzero = _mm256_setzero_ps();
    const __m256 vsix = _mm256_set1_ps(6.0f);
    for (size_t p = 0; p < spatial; ++p) {
        const float *inp = in_data + p * ic;
        float *outp = out_data + p * oc;
        memcpy(outp, bias, oc * sizeof(float));
        for (size_t c = 0; c < ic; ++c) {
            float a = inp[c];
            if (a == 0.0f) continue;
            __m256 va = _mm256_set1_ps(a);
            const float *wp = weights + c * oc;
            size_t o = 0;
            for (; o + 16 <= oc; o += 16) {
                __m256 y0 = _mm256_loadu_ps(outp + o);
                __m256 y1 = _mm256_loadu_ps(outp + o + 8);
                y0 = _mm256_fmadd_ps(va, _mm256_loadu_ps(wp + o), y0);
                y1 = _mm256_fmadd_ps(va, _mm256_loadu_ps(wp + o + 8), y1);
                _mm256_storeu_ps(outp + o, y0);
                _mm256_storeu_ps(outp + o + 8, y1);
            }
            for (; o + 8 <= oc; o += 8) {
                __m256 y0 = _mm256_loadu_ps(outp + o);
                y0 = _mm256_fmadd_ps(va, _mm256_loadu_ps(wp + o), y0);
                _mm256_storeu_ps(outp + o, y0);
            }
            for (; o < oc; ++o) {
                outp[o] += a * wp[o];
            }
        }
        if (residual != NULL) {
            const float *rp = residual + p * oc;
            size_t o = 0;
            for (; o + 8 <= oc; o += 8) {
                __m256 y = _mm256_add_ps(_mm256_loadu_ps(outp + o), _mm256_loadu_ps(rp + o));
                if (relu6) y = _mm256_min_ps(_mm256_max_ps(y, vzero), vsix);
                _mm256_storeu_ps(outp + o, y);
            }
            for (; o < oc; ++o) {
                float y = outp[o] + rp[o];
                outp[o] = relu6 ? relu6_scalar(y) : y;
            }
        } else if (relu6) {
            size_t o = 0;
            for (; o + 8 <= oc; o += 8) {
                __m256 y = _mm256_loadu_ps(outp + o);
                y = _mm256_min_ps(_mm256_max_ps(y, vzero), vsix);
                _mm256_storeu_ps(outp + o, y);
            }
            for (; o < oc; ++o) {
                outp[o] = relu6_scalar(outp[o]);
            }
        }
    }
}

__attribute__((target("avx2,fma")))
static void conv_dw3x3_nhwc_avx2(
    const float *in_data,
    const float *weights,
    const float *bias,
    float *out_data,
    size_t ih,
    size_t iw,
    size_t oc,
    size_t stride,
    int relu6
) {
    const size_t oh = (ih + 2 - 3) / stride + 1;
    const size_t ow = (iw + 2 - 3) / stride + 1;
    const __m256 vzero = _mm256_setzero_ps();
    const __m256 vsix = _mm256_set1_ps(6.0f);

    for (size_t oy = 0; oy < oh; ++oy) {
        for (size_t ox = 0; ox < ow; ++ox) {
            float *outp = out_data + (oy * ow + ox) * oc;
            memcpy(outp, bias, oc * sizeof(float));
            for (size_t ky = 0; ky < 3; ++ky) {
                ptrdiff_t iy = (ptrdiff_t)(oy * stride + ky) - 1;
                if (iy < 0 || (size_t)iy >= ih) continue;
                for (size_t kx = 0; kx < 3; ++kx) {
                    ptrdiff_t ix = (ptrdiff_t)(ox * stride + kx) - 1;
                    if (ix < 0 || (size_t)ix >= iw) continue;
                    const float *inp = in_data + ((size_t)iy * iw + (size_t)ix) * oc;
                    const float *wp = weights + (ky * 3 + kx) * oc;
                    size_t o = 0;
                    for (; o + 8 <= oc; o += 8) {
                        __m256 y = _mm256_loadu_ps(outp + o);
                        y = _mm256_fmadd_ps(_mm256_loadu_ps(inp + o), _mm256_loadu_ps(wp + o), y);
                        _mm256_storeu_ps(outp + o, y);
                    }
                    for (; o < oc; ++o) {
                        outp[o] += inp[o] * wp[o];
                    }
                }
            }
            if (relu6) {
                size_t o = 0;
                for (; o + 8 <= oc; o += 8) {
                    __m256 y = _mm256_loadu_ps(outp + o);
                    y = _mm256_min_ps(_mm256_max_ps(y, vzero), vsix);
                    _mm256_storeu_ps(outp + o, y);
                }
                for (; o < oc; ++o) {
                    outp[o] = relu6_scalar(outp[o]);
                }
            }
        }
    }
}

#endif /* ASKME_HAS_X86_SIMD */

float askme_dot_f32(const float *a, const float *b, size_t n) {
#if ASKME_HAS_X86_SIMD
    if (askme_cpu_avx2_fma()) {
        return dot_f32_avx2(a, b, n);
    }
#endif
    float sum = 0.0f;
    for (size_t i = 0; i < n; ++i) {
        sum += a[i] * b[i];
    }
    return sum;
}

float askme_dot_i8_f32(const int8_t *q, float scale, const float *b, size_t n) {
#if ASKME_HAS_X86_SIMD
    if (askme_cpu_avx2_fma()) {
        return dot_i8_f32_avx2(q, scale, b, n);
    }
#endif
    float sum = 0.0f;
    for (size_t i = 0; i < n; ++i) {
        sum += (float)q[i] * b[i];
    }
    return sum * scale;
}

int32_t askme_dot_i8_i8(const int8_t *a, const int8_t *b, size_t n) {
#if ASKME_HAS_X86_SIMD
    if (askme_cpu_avx2_fma()) {
        return dot_i8_i8_avx2(a, b, n);
    }
#endif
    int32_t sum = 0;
    for (size_t i = 0; i < n; ++i) {
        sum += (int32_t)a[i] * (int32_t)b[i];
    }
    return sum;
}

uint32_t askme_hamming_256(const uint64_t *a, const uint64_t *b) {
    uint32_t d = 0;
    for (int i = 0; i < 4; ++i) {
        d += (uint32_t)__builtin_popcountll(a[i] ^ b[i]);
    }
    return d;
}

void askme_conv1x1_nhwc_f32(
    const float *in_data,
    const float *weights,
    const float *bias,
    const float *residual,
    float *out_data,
    size_t spatial,
    size_t ic,
    size_t oc,
    int relu6
) {
#if ASKME_HAS_X86_SIMD
    if (askme_cpu_avx2_fma()) {
        conv1x1_nhwc_avx2(in_data, weights, bias, residual, out_data, spatial, ic, oc, relu6);
        return;
    }
#endif
    for (size_t p = 0; p < spatial; ++p) {
        const float *inp = in_data + p * ic;
        float *outp = out_data + p * oc;
        memcpy(outp, bias, oc * sizeof(float));
        for (size_t c = 0; c < ic; ++c) {
            float a = inp[c];
            if (a == 0.0f) continue;
            const float *wp = weights + c * oc;
            for (size_t o = 0; o < oc; ++o) {
                outp[o] += a * wp[o];
            }
        }
        if (residual != NULL) {
            const float *rp = residual + p * oc;
            for (size_t o = 0; o < oc; ++o) {
                float y = outp[o] + rp[o];
                outp[o] = relu6 ? relu6_scalar(y) : y;
            }
        } else if (relu6) {
            for (size_t o = 0; o < oc; ++o) {
                outp[o] = relu6_scalar(outp[o]);
            }
        }
    }
}

void askme_conv_dw3x3_nhwc_f32(
    const float *in_data,
    const float *weights,
    const float *bias,
    float *out_data,
    size_t ih,
    size_t iw,
    size_t oc,
    size_t stride,
    int relu6
) {
#if ASKME_HAS_X86_SIMD
    if (askme_cpu_avx2_fma()) {
        conv_dw3x3_nhwc_avx2(in_data, weights, bias, out_data, ih, iw, oc, stride, relu6);
        return;
    }
#endif
    const size_t oh = (ih + 2 - 3) / stride + 1;
    const size_t ow = (iw + 2 - 3) / stride + 1;
    for (size_t oy = 0; oy < oh; ++oy) {
        for (size_t ox = 0; ox < ow; ++ox) {
            float *outp = out_data + (oy * ow + ox) * oc;
            memcpy(outp, bias, oc * sizeof(float));
            for (size_t ky = 0; ky < 3; ++ky) {
                ptrdiff_t iy = (ptrdiff_t)(oy * stride + ky) - 1;
                if (iy < 0 || (size_t)iy >= ih) continue;
                for (size_t kx = 0; kx < 3; ++kx) {
                    ptrdiff_t ix = (ptrdiff_t)(ox * stride + kx) - 1;
                    if (ix < 0 || (size_t)ix >= iw) continue;
                    const float *inp = in_data + ((size_t)iy * iw + (size_t)ix) * oc;
                    const float *wp = weights + (ky * 3 + kx) * oc;
                    for (size_t o = 0; o < oc; ++o) {
                        outp[o] += inp[o] * wp[o];
                    }
                }
            }
            if (relu6) {
                for (size_t o = 0; o < oc; ++o) {
                    outp[o] = relu6_scalar(outp[o]);
                }
            }
        }
    }
}
