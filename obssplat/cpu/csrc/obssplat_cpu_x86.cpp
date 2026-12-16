// SPDX-License-Identifier: Apache-2.0
// x86 CPU inference. Each thread owns whole windows, including shifted boundaries.
#include <ATen/ATen.h>
#include <c10/core/CPUAllocator.h>
#include <c10/core/impl/alloc_cpu.h>
#include <map>
#include <mutex>
#include <unordered_map>
#if defined(__linux__)
#include <sys/mman.h>
#endif
#include <torch/csrc/utils/pybind.h>
#include <immintrin.h>
#include <omp.h>
#include <algorithm>
#include <cmath>
#include <cstring>
#include <optional>
#include <type_traits>
#include <vector>

namespace {
using at::Tensor;
using BF = c10::BFloat16;
using Optional = std::optional<Tensor>;

inline int pair_bits(const BF* x) {
    int v;
    std::memcpy(&v, x, sizeof(v));
    return v;
}

// A is row-major (no rearrangement after LN); B panels are [K/2,32,2].
// The same panel works for both AVX512-BF16 and two explicit FP32 FMAs.
#if defined(__AVX512BF16__)
constexpr int MR = 8;

// Keep the accumulators as independent register pairs. GCC otherwise
// materializes the whole accumulator array on the stack around the K loop.
struct DotRow {
    __m512 left, right;
    void add(const BF* src, __m512bh b0, __m512bh b1) {
        auto x = (__m512bh)_mm512_set1_epi32(pair_bits(src));
        left = _mm512_dpbf16_ps(left, x, b0);
        right = _mm512_dpbf16_ps(right, x, b1);
    }
    void store(float* dst) const {
        _mm512_storeu_ps(dst, left);
        _mm512_storeu_ps(dst + 16, right);
    }
    void store(BF* dst) const {
        _mm512_storeu_si512(dst, (__m512i)_mm512_cvtne2ps_pbh(right, left));
    }
};
#else
constexpr int MR = 4;
#endif

template<class Output>
inline void tile(const BF* a, int lda, const BF* b, Output* c, int ldc, int k, const float* bias) {
#if defined(__AVX512BF16__)
    const DotRow init{bias ? _mm512_loadu_ps(bias) : _mm512_setzero_ps(),
                      bias ? _mm512_loadu_ps(bias + 16) : _mm512_setzero_ps()};
    DotRow r0 = init, r1 = init, r2 = init, r3 = init;
    DotRow r4 = init, r5 = init, r6 = init, r7 = init;
    for (int p = 0; p < k; p += 2, b += 64) {
        auto b0 = (__m512bh)_mm512_loadu_si512(b);
        auto b1 = (__m512bh)_mm512_loadu_si512(b + 32);
        r0.add(a + p,           b0, b1);
        r1.add(a + p + lda,     b0, b1);
        r2.add(a + p + 2 * lda, b0, b1);
        r3.add(a + p + 3 * lda, b0, b1);
        r4.add(a + p + 4 * lda, b0, b1);
        r5.add(a + p + 5 * lda, b0, b1);
        r6.add(a + p + 6 * lda, b0, b1);
        r7.add(a + p + 7 * lda, b0, b1);
    }
    r0.store(c);           r1.store(c + ldc);
    r2.store(c + 2 * ldc); r3.store(c + 3 * ldc);
    r4.store(c + 4 * ldc); r5.store(c + 5 * ldc);
    r6.store(c + 6 * ldc); r7.store(c + 7 * ldc);
#elif defined(__AVX512F__)
    __m512 l[MR], r[MR];
    for (int i = 0; i < MR; ++i) {
        l[i] = bias ? _mm512_loadu_ps(bias) : _mm512_setzero_ps();
        r[i] = bias ? _mm512_loadu_ps(bias + 16) : _mm512_setzero_ps();
    }
    for (int p = 0; p < k; p += 2, b += 64) {
        __m512i b0 = _mm512_loadu_si512(b), b1 = _mm512_loadu_si512(b + 32);
#pragma GCC unroll 8
        for (int i = 0; i < MR; ++i) {
            __m512i x = _mm512_set1_epi32(pair_bits(a + i * lda + p));
            auto hi = [](__m512i v) { return _mm512_castsi512_ps(_mm512_and_si512(v, _mm512_set1_epi32(-65536))); };
            auto lo = [](__m512i v) { return _mm512_castsi512_ps(_mm512_slli_epi32(v, 16)); };
            l[i] = _mm512_fmadd_ps(lo(x), lo(b0), _mm512_fmadd_ps(hi(x), hi(b0), l[i]));
            r[i] = _mm512_fmadd_ps(lo(x), lo(b1), _mm512_fmadd_ps(hi(x), hi(b1), r[i]));
        }
    }
    for (int i = 0; i < MR; ++i) {
        _mm512_storeu_ps(c + i * ldc, l[i]);
        _mm512_storeu_ps(c + i * ldc + 16, r[i]);
    }
#else
    for (int j = 0; j < 32; j += 8) {
        __m256 acc[MR];
        for (auto& v : acc) v = bias ? _mm256_loadu_ps(bias + j) : _mm256_setzero_ps();
        for (int p = 0; p < k; p += 2) {
            __m256i w = _mm256_loadu_si256((const __m256i*)(b + p * 32 + j * 2));
            auto hi = [](__m256i v) { return _mm256_castsi256_ps(_mm256_and_si256(v, _mm256_set1_epi32(-65536))); };
            auto lo = [](__m256i v) { return _mm256_castsi256_ps(_mm256_slli_epi32(v, 16)); };
#pragma GCC unroll 4
            for (int i = 0; i < MR; ++i) {
                __m256i x = _mm256_set1_epi32(pair_bits(a + i * lda + p));
                acc[i] = _mm256_fmadd_ps(lo(x), lo(w), _mm256_fmadd_ps(hi(x), hi(w), acc[i]));
            }
        }
        for (int i = 0; i < MR; ++i) _mm256_storeu_ps(c + i * ldc + j, acc[i]);
    }
#endif
}

// M multiple of MR, N multiple of 32, K even.
void gemm(const BF* a, const BF* b, float* c, int m, int n, int k, int lda, const float* bias = nullptr) {
    for (int j = 0; j < n; j += 32)
        for (int i = 0; i < m; i += MR)
            tile(a + i * lda, lda, b + j * k, c + i * n + j, n, k, bias ? bias + j : nullptr);
}

#if defined(__AVX512F__)
// Reduce to [-ln2/2, ln2/2] with a split ln2 and evaluate through degree seven.
inline __m512 exp16(__m512 x) {
    auto f = _mm512_set1_ps;
    __m512 n = _mm512_roundscale_ps(_mm512_mul_ps(x, f(1.44269504f)), _MM_FROUND_TO_NEAREST_INT);
    __m512 r = _mm512_fnmadd_ps(n, f(1.42860677e-6f), _mm512_fnmadd_ps(n, f(0.693145752f), x));
    __m512 p = _mm512_fmadd_ps(f(1.f / 5040), r, f(1.f / 720));
    p = _mm512_fmadd_ps(p, r, f(1.f / 120));
    p = _mm512_fmadd_ps(p, r, f(1.f / 24));
    p = _mm512_fmadd_ps(p, r, f(1.f / 6));
    p = _mm512_fmadd_ps(p, r, f(.5f));
    p = _mm512_fmadd_ps(p, r, f(1.f));
    return _mm512_scalef_ps(_mm512_fmadd_ps(p, r, f(1.f)), n);
}

inline void store16(BF* dst, __m512 v) {
#if defined(__AVX512BF16__)
    _mm256_storeu_si256((__m256i*)dst, (__m256i)_mm512_cvtneps_pbh(v));
#else
    alignas(64) float tmp[16];
    _mm512_store_ps(tmp, v);
    for (int i = 0; i < 16; ++i) dst[i] = tmp[i];
#endif
}
#endif

void convert(const float* src, BF* dst, int size, bool gelu = false) {
#if defined(__AVX512F__)
    for (int i = 0; i < size; i += 16) {
        __m512 x = _mm512_loadu_ps(src + i);
        if (gelu) {
            __m512 u = _mm512_fmadd_ps(_mm512_set1_ps(0.044715f), _mm512_mul_ps(x, x), _mm512_set1_ps(1));
            __m512 z = _mm512_mul_ps(_mm512_set1_ps(-1.59576912f), _mm512_mul_ps(u, x));
            x = _mm512_div_ps(x, _mm512_add_ps(_mm512_set1_ps(1), exp16(z)));
        }
        store16(dst + i, x);
    }
#else
    for (int i = 0; i < size; ++i) {
        float x = src[i];
        dst[i] = gelu ? x / (1.f + std::exp(-1.59576912f * x * (1.f + .044715f * x * x))) : x;
    }
#endif
}

struct Norm {
    const float *weight, *bias;
    float eps;
#if defined(__AVX512F__)
    // The standard RVRT row fits in eight registers. Keep centered values
    // live for the affine step and use a balanced reduction for statistics.
    template<typename T>
    void row128(const float* x, T* dst, const float* skip = nullptr) const {
        __m512 v[8], t[8];
        auto sum8 = [](const __m512* p) {
            __m512 a = (p[0] + p[1]) + (p[2] + p[3]);
            __m512 b = (p[4] + p[5]) + (p[6] + p[7]);
            return _mm512_reduce_add_ps(a + b);
        };
#pragma GCC unroll 8
        for (int j = 0; j < 8; ++j) v[j] = _mm512_loadu_ps(x + 16 * j);
        __m512 mean = _mm512_set1_ps(sum8(v) / 128.f);
#pragma GCC unroll 8
        for (int j = 0; j < 8; ++j) {
            v[j] -= mean;
            t[j] = v[j] * v[j];
        }
        __m512 inv = _mm512_set1_ps(1.f / std::sqrt(sum8(t) / 128.f + eps));
#pragma GCC unroll 8
        for (int j = 0; j < 8; ++j) {
            int k = 16 * j;
            __m512 y = _mm512_fmadd_ps(v[j] * inv, _mm512_loadu_ps(weight + k), _mm512_loadu_ps(bias + k));
            if constexpr (std::is_same_v<T, BF>) {
                store16(dst + k, y);
            } else {
                if (skip) y += _mm512_loadu_ps(skip + k);
                _mm512_storeu_ps(dst + k, y);
            }
        }
    }
#endif
    void apply(const float* x, BF* dst, int c) const {
#if defined(__AVX512F__)
        if (c == 128) return row128(x, dst);
        __m512 sum = _mm512_setzero_ps();
        for (int j = 0; j < c; j += 16) sum = _mm512_add_ps(sum, _mm512_loadu_ps(x + j));
        __m512 mu = _mm512_set1_ps(_mm512_reduce_add_ps(sum) / c);
        __m512 ss = _mm512_setzero_ps();
        for (int j = 0; j < c; j += 16) {
            __m512 r = _mm512_sub_ps(_mm512_loadu_ps(x + j), mu);
            ss = _mm512_fmadd_ps(r, r, ss);
        }
        __m512 inv = _mm512_set1_ps(1.f / std::sqrt(_mm512_reduce_add_ps(ss) / c + eps));
        for (int j = 0; j < c; j += 16) {
            __m512 z = _mm512_mul_ps(inv, _mm512_sub_ps(_mm512_loadu_ps(x + j), mu));
            store16(dst + j, _mm512_fmadd_ps(z, _mm512_loadu_ps(weight + j), _mm512_loadu_ps(bias + j)));
        }
#else
        float sum = 0, ss = 0;
        for (int j = 0; j < c; ++j) sum += x[j];
        float mu = sum / c;
        for (int j = 0; j < c; ++j) ss += (x[j] - mu) * (x[j] - mu);
        float inv = 1.f / std::sqrt(ss / c + eps);
        for (int j = 0; j < c; ++j) dst[j] = (x[j] - mu) * inv * weight[j] + bias[j];
#endif
    }
};

// Scale and add relative-position bias and optional shift mask in FP32. Only
// after normalizing the softmax do we round its result for the value GEMM.
void probabilities(float* s, const float* bias, const float* mask, BF* out, int n) {
    constexpr float scale = 0.1767766952966369f; // head dimension 32
#if defined(__AVX512F__)
    __m512 mx = _mm512_set1_ps(-INFINITY);
    for (int i = 0; i < n; i += 16) {
        __m512 b = _mm512_loadu_ps(bias + i);
        if (mask) b = _mm512_add_ps(b, _mm512_loadu_ps(mask + i));
        __m512 v = _mm512_fmadd_ps(_mm512_loadu_ps(s + i), _mm512_set1_ps(scale), b);
        _mm512_storeu_ps(s + i, v);
        mx = _mm512_max_ps(mx, v);
    }
    mx = _mm512_set1_ps(_mm512_reduce_max_ps(mx));
    __m512 sum = _mm512_setzero_ps();
    for (int i = 0; i < n; i += 16) {
        __m512 e = exp16(_mm512_sub_ps(_mm512_loadu_ps(s + i), mx));
        _mm512_storeu_ps(s + i, e);
        sum = _mm512_add_ps(sum, e);
    }
    __m512 inv = _mm512_set1_ps(1.f / _mm512_reduce_add_ps(sum));
    for (int i = 0; i < n; i += 16) store16(out + i, _mm512_mul_ps(_mm512_loadu_ps(s + i), inv));
#else
    float mx = -INFINITY, sum = 0;
    for (int i = 0; i < n; ++i) {
        s[i] = s[i] * scale + (bias[i] + (mask ? mask[i] : 0.f));
        mx = std::max(mx, s[i]);
    }
    for (int i = 0; i < n; ++i) sum += (s[i] = std::exp(s[i] - mx));
    for (int i = 0; i < n; ++i) out[i] = s[i] / sum;
#endif
}

#if defined(__AVX512BF16__)
// Normalize one complete row in registers for the RVRT window lengths.
template<int N>
inline void softmax_row(const float* s, const float* bias, const float* mask, BF* dst) {
    __m512 v[N / 16];
    __m512 maximum = _mm512_set1_ps(-INFINITY);
#pragma GCC unroll 8
    for (int j = 0; j < N / 16; ++j) {
        __m512 b = _mm512_loadu_ps(bias + j * 16);
        if (mask) b = _mm512_add_ps(b, _mm512_loadu_ps(mask + j * 16));
        v[j] = _mm512_fmadd_ps(_mm512_loadu_ps(s + j * 16), _mm512_set1_ps(0.1767766952966369f), b);
        maximum = _mm512_max_ps(maximum, v[j]);
    }
    maximum = _mm512_set1_ps(_mm512_reduce_max_ps(maximum));
    __m512 sum = _mm512_setzero_ps();
#pragma GCC unroll 8
    for (int j = 0; j < N / 16; ++j) {
        v[j] = exp16(_mm512_sub_ps(v[j], maximum));
        sum = _mm512_add_ps(sum, v[j]);
    }
    __m512 inv = _mm512_set1_ps(1.f / _mm512_reduce_add_ps(sum));
#pragma GCC unroll 4
    for (int j = 0; j < N / 16; j += 2) {
        __m512bh p = _mm512_cvtne2ps_pbh(_mm512_mul_ps(v[j + 1], inv), _mm512_mul_ps(v[j], inv));
        _mm512_storeu_si512(dst + j * 16, (__m512i)p);
    }
}
#endif

// Keep one block's logits and probabilities local while traversing a head.
constexpr int query_block = 32;

#if defined(__AVX512F__)
// 16 keys by 16 adjacent BF16 pairs. Transpose inside 128-bit lanes
// first, then exchange whole lanes across four groups of four keys.
inline void pack_keys(const BF* key, int stride, BF* packed) {
    __m512i cols[4][4];
#pragma GCC unroll 4
    for (int g = 0; g < 4; ++g) {
        const BF* p = key + 4 * g * stride;
        __m512i a = _mm512_loadu_si512(p), b = _mm512_loadu_si512(p + stride);
        __m512i c = _mm512_loadu_si512(p + 2 * stride), d = _mm512_loadu_si512(p + 3 * stride);
        __m512i l = _mm512_unpacklo_epi32(a,b), r = _mm512_unpackhi_epi32(a,b);
        __m512i u = _mm512_unpacklo_epi32(c,d), v = _mm512_unpackhi_epi32(c,d);
        cols[g][0] = _mm512_unpacklo_epi64(l,u);
        cols[g][1] = _mm512_unpackhi_epi64(l,u);
        cols[g][2] = _mm512_unpacklo_epi64(r,v);
        cols[g][3] = _mm512_unpackhi_epi64(r,v);
    }
#pragma GCC unroll 4
    for (int j = 0; j < 4; ++j) {
        __m512i a = _mm512_shuffle_i32x4(cols[0][j], cols[1][j], 0x44);
        __m512i b = _mm512_shuffle_i32x4(cols[2][j], cols[3][j], 0x44);
        __m512i c = _mm512_shuffle_i32x4(cols[0][j], cols[1][j], 0xee);
        __m512i d = _mm512_shuffle_i32x4(cols[2][j], cols[3][j], 0xee);
        _mm512_storeu_si512(packed + j * 64, _mm512_shuffle_i32x4(a,b,0x88));
        _mm512_storeu_si512(packed + (j + 4) * 64, _mm512_shuffle_i32x4(a,b,0xdd));
        _mm512_storeu_si512(packed + (j + 8) * 64, _mm512_shuffle_i32x4(c,d,0x88));
        _mm512_storeu_si512(packed + (j + 12) * 64, _mm512_shuffle_i32x4(c,d,0xdd));
    }
}
#endif

// A head is exactly one 32-column panel. Where the next operation consumes
// BF16, round the FP32 accumulators in registers and store in its layout.
inline void head_panel(const BF* src, const BF* weights, const float* bias, BF* dst,
                       int rows, int k, int stride, float* tmp) {
#if defined(__AVX512BF16__)
    for (int i = 0; i < rows; i += MR)
        tile(src + i * k, k, weights, dst + i * stride, stride, k, bias);
#else
    gemm(src, weights, tmp, rows, 32, k, k, bias);
    for (int i = 0; i < rows; ++i) convert(tmp + i * 32, dst + i * stride, 32);
#endif
}

// Keep the packed key vectors in registers across the eight queries. Inlining
// this loop alongside the softmax can make GCC reload them for every dot.
#if defined(__AVX512BF16__)
[[gnu::noinline]]
#endif
void query_key_block(const BF* q, const BF* packed, float* scores, int n) {
    gemm(q, packed, scores, query_block, n, 32, 32);
}

void attention(const BF* input, const BF* weights, const float* bias, const float* table,
               const float* mask, BF* output, int n, int c, BF* q, BF* packed, BF* probs, float* tmp) {
    for (int h = 0; h < c; h += 32, table += n * n) {
        // One 32-column panel per head. Project Q, K, V independently so
        // only this head's activations need to be resident during attention.
        for (int p = 0; p < 3; ++p) {
            int start = p * c + h;
            head_panel(input, weights + start * c, bias ? bias + start : nullptr,
                       q + p * n * 32, n, c, 32, tmp);
        }
        // Transpose K in pairs of adjacent channels. V instead pairs adjacent tokens.
#if defined(__AVX512F__)
        for (int j = 0; j < n; j += 32) {
            const BF* key = q + (n + j) * 32;
            pack_keys(key, 32, packed + j * 32);
            pack_keys(key + 16 * 32, 32, packed + j * 32 + 32);
        }
#else
        for (int j = 0; j < n; j += 32)
            for (int i = 0; i < 32; ++i) {
                const BF* key = q + (n + j + i) * 32;
                for (int p = 0; p < 32; p += 2)
                    std::memcpy(packed + j * 32 + p * 32 + 2 * i, key + p, 4);
            }
#endif
        BF* values = packed + n * 32;
        for (int i = 0; i < n; i += 2) {
            const BF* value = q + (2 * n + i) * 32;
#if defined(__AVX512F__)
            const __m512i pairs = _mm512_set_epi16(47,15,46,14,45,13,44,12,43,11,42,10,41,9,40,8,
                                                   39,7,38,6,37,5,36,4,35,3,34,2,33,1,32,0);
            __m512i a = _mm512_loadu_si512(value), b = _mm512_loadu_si512(value + 32);
            _mm512_storeu_si512(values + i * 32, _mm512_permutex2var_epi16(a, pairs, b));
            _mm512_storeu_si512(values + i * 32 + 32,
                _mm512_permutex2var_epi16(a, _mm512_add_epi16(pairs, _mm512_set1_epi16(16)), b));
#else
            for (int j = 0; j < 32; ++j) {
                values[i * 32 + 2 * j] = value[j];
                values[i * 32 + 2 * j + 1] = value[32 + j];
            }
#endif
        }
        for (int start = 0; start < n; start += query_block) {
            query_key_block(q + start * 32, packed, tmp, n);
            for (int i = 0; i < query_block * n; i += n) {
                const float* b = table + start * n + i;
                const float* m = mask ? mask + start * n + i : nullptr;
#if defined(__AVX512BF16__)
                if (n == 128) softmax_row<128>(tmp + i, b, m, probs + i);
                else if (n == 64) softmax_row<64>(tmp + i, b, m, probs + i);
                else
#endif
                    probabilities(tmp + i, b, m, probs + i, n);
            }
            head_panel(probs, values, nullptr, output + start * c + h, query_block, n, c, tmp);
        }
    }
}

const float* fp(const Tensor& x, int64_t size) {
    TORCH_CHECK(x.device().is_cpu() && x.is_contiguous() && x.numel() == size, "invalid FP32 input");
    return x.data_ptr<float>();
}

struct Linear {
    const BF* weight;
    const float* bias;
    int k, n;
    Linear(const Tensor& w, const Optional& b, int k, int n) : k(k), n(n) {
        TORCH_CHECK(w.device().is_cpu() && w.is_contiguous() && w.numel() == int64_t(k) * n,
                    "invalid packed linear");
        weight = w.data_ptr<BF>();
        bias = b ? fp(*b, n) : nullptr;
    }
    void run(const BF* src, float* dst, int m) const {
        gemm(src, weight, dst, m, n, k, k, bias);
    }
};

// Residual projections and MLPs. With an optional first layer, convert
// its GELU output directly to the BF16 operand of the final projection.
// Neither hidden activations nor the result before the skip leave scratch.
Tensor project_rows(Tensor x, Tensor w, Optional b, int n, Optional residual, int act,
                    Optional ln_w, Optional ln_b, double eps, bool out_bf16, const Linear* first) {
    TORCH_CHECK(x.device().is_cpu() && x.dim() == 2 && x.size(1) > 0 && x.size(1) % 16 == 0);
    TORCH_CHECK(n > 0 && n % 32 == 0 && (act == 0 || act == 1));
    TORCH_CHECK(!out_bf16 || (!residual && !act));
    const int k = x.size(1);
    const int64_t m = x.size(0);
    const Linear linear(w, b, first ? first->n : k, n);
    x = x.contiguous();
    bool input_bf = x.scalar_type() == at::kBFloat16;
    const BF* in_bf = input_bf ? x.data_ptr<BF>() : nullptr;
    const float* in = input_bf ? nullptr : x.data_ptr<float>();
    const float* skip = nullptr;
    if (residual) {
        residual = residual->contiguous();
        skip = fp(*residual, m * n);
    }
    TORCH_CHECK(!ln_w || (ln_b && !input_bf));
    const Norm ln{ln_w ? fp(*ln_w, k) : nullptr, ln_b ? fp(*ln_b, k) : nullptr, float(eps)};
    Tensor y = at::empty({m, n}, x.options().dtype(out_bf16 ? at::kBFloat16 : at::kFloat));
    BF* out_bf = out_bf16 ? y.data_ptr<BF>() : nullptr;
    float* out = out_bf16 ? nullptr : y.data_ptr<float>();
    constexpr int chunk = 64;
#pragma omp parallel
    {
        std::vector<BF> a(chunk * std::max(k, linear.k));
        std::vector<float> tmp(chunk * (first ? std::max(n, first->n) : n));
#pragma omp for schedule(static)
        for (int64_t i = 0; i < m; i += chunk) {
            int rows = std::min<int64_t>(m - i, chunk);
            if (ln.weight) {
                for (int r = 0; r < rows; ++r) ln.apply(in + (i + r) * k, a.data() + r * k, k);
            } else if (input_bf) {
                std::copy_n(in_bf + i * k, rows * k, a.data());
            } else {
                convert(in + i * k, a.data(), rows * k);
            }
            int padded = (rows + MR - 1) / MR * MR;
            if (first) {
                first->run(a.data(), tmp.data(), padded);
                convert(tmp.data(), a.data(), rows * first->n, true);
            }
            linear.run(a.data(), tmp.data(), padded);
            if (out_bf16) {
                convert(tmp.data(), out_bf + i * n, rows * n);
                continue;
            }
            if (act) {
                for (int j = 0; j < rows * n; ++j) {
                    float v = tmp[j];
                    tmp[j] = v / (1.f + std::exp(-1.59576912f * v * (1.f + .044715f * v * v)));
                }
            }
            if (skip) {
                for (int j = 0; j < rows * n; ++j) out[i * n + j] = tmp[j] + skip[i * n + j];
            } else {
                std::copy_n(tmp.data(), rows * n, out + i * n);
            }
        }
    }
    return y;
}

Tensor linear_bf16(Tensor x, Tensor w, Optional b, int n, Optional residual, int act,
                   Optional ln_w, Optional ln_b, double eps, bool out_bf16) {
    return project_rows(x, w, b, n, residual, act, ln_w, ln_b, eps, out_bf16, nullptr);
}

Tensor mlp_bf16(Tensor x, Optional ln_w, Optional ln_b, double eps, Tensor w1, Optional b1,
                int hidden, Tensor w2, Optional b2, int n, Optional residual) {
    TORCH_CHECK(x.dim() == 2 && x.scalar_type() == at::kFloat && hidden > 0 && hidden % 32 == 0);
    const Linear first(w1, b1, x.size(1), hidden);
    return project_rows(x, w2, b2, n, residual, 0, ln_w, ln_b, eps, false, &first);
}

// Per-worker scratch can serve a single STL or every layer in a stage.
struct SwinWindow {
    std::vector<int64_t> rows;
    std::vector<float> tmp, skip;
    std::vector<BF> a, q, attended, packed, probs;

    SwinWindow(int n, int c, int hidden)
        : rows(n), tmp(n * std::max(c, hidden)), skip(n * c), a(n * std::max(c, hidden)),
          q(n * 96), attended(n * c), packed(n * 64), probs(query_block * n) {}

    // Input a contains LN1 or zero padding. Return FC2 and its skip
    // separately so their sum can feed either a scatter or a projection.
    void run(const float* src, int n, int c, int hidden, const Linear& qkv,
             const float* table, const float* mask, const Linear& proj,
             const Norm& ln2, const Linear& fc1, const Linear& fc2) {
        attention(a.data(), qkv.weight, qkv.bias, table, mask, attended.data(), n, c,
                  q.data(), packed.data(), probs.data(), tmp.data());
        proj.run(attended.data(), skip.data(), n);
        for (int i = 0; i < n; ++i) {
            if (rows[i] < 0) continue;
            float* row = skip.data() + i * c;
            for (int j = 0; j < c; ++j) row[j] += src[rows[i] + j];
            ln2.apply(row, a.data() + i * c, c);
        }
        fc1.run(a.data(), tmp.data(), n);
        convert(tmp.data(), a.data(), n * hidden, true);
        fc2.run(a.data(), tmp.data(), n);
    }
};

Tensor stl_fused(Tensor x, Tensor w1, Tensor b1, double eps1, Tensor qw, Optional qb,
                 Tensor table, int heads, int wd, int wh, int ww, int sd, int sh, int sw, bool shifted,
                 Tensor pw, Optional pb, Tensor w2, Tensor b2, double eps2,
                 Tensor fw, Optional fb, int hidden, Tensor gw, Optional gb, Optional masks) {
    TORCH_CHECK(x.dim() == 5 && x.device().is_cpu() && heads > 0 && x.size(4) == 32LL * heads);
    TORCH_CHECK(wd > 0 && wh > 0 && ww > 0 && wd <= 128 && wh <= 128 && ww <= 128);
    TORCH_CHECK(sd >= 0 && sd < wd && sh >= 0 && sh < wh && sw >= 0 && sw < ww);
    const int n = wd * wh * ww;
    TORCH_CHECK(n <= 128 && n % 32 == 0 && hidden > 0 && hidden % 32 == 0);
    const int d = x.size(1), height = x.size(2), width = x.size(3), c = x.size(4);
    const int nd = (d + wd - 1) / wd, nh = (height + wh - 1) / wh, nw = (width + ww - 1) / ww;
    const int64_t windows = x.size(0) * nd * nh * nw;
    const Norm ln1{fp(w1, c), fp(b1, c), float(eps1)}, ln2{fp(w2, c), fp(b2, c), float(eps2)};
    const Linear qkv(qw, qb, c, 3 * c), proj(pw, pb, c, c), fc1(fw, fb, c, hidden), fc2(gw, gb, hidden, c);
    const int stride = heads * n * n;
    const float* bias = fp(table, (shifted && !masks ? 8 : 1) * stride);
    const float* mask = masks ? fp(*masks, 8 * n * n) : nullptr;
    x = x.contiguous();
    Tensor y = at::empty(x.sizes(), x.options());
    const float* src = x.data_ptr<float>();
    float* dst = y.data_ptr<float>();
#pragma omp parallel
    {
        SwinWindow block(n, c, hidden);
        auto& rows = block.rows;
        auto& a = block.a;
#pragma omp for schedule(static)
        for (int64_t win = 0; win < windows; ++win) {
            int wx = win % nw, wy = win / nw % nh, wz = win / nw / nh % nd;
            int64_t batch = win / nw / nh / nd;
            int cls = shifted ? 4 * (wz + 1 == nd) + 2 * (wy + 1 == nh) + (wx + 1 == nw) : 0;
            for (int i = 0; i < n; ++i) {
                int px = (wx * ww + i % ww + sw) % (nw * ww);
                int py = (wy * wh + i / ww % wh + sh) % (nh * wh);
                int pz = (wz * wd + i / ww / wh + sd) % (nd * wd);
                if (px >= width || py >= height || pz >= d) {
                    rows[i] = -1;
                    std::fill_n(a.data() + i * c, c, BF(0.f));
                } else {
                    rows[i] = (((batch * d + pz) * height + py) * width + px) * c;
                    ln1.apply(src + rows[i], a.data() + i * c, c);
                }
            }
            block.run(src, n, c, hidden, qkv, mask ? bias : bias + cls * stride,
                      mask ? mask + cls * n * n : nullptr, proj, ln2, fc1, fc2);
            for (int i = 0; i < n; ++i) {
                if (rows[i] < 0) continue;
                for (int j = 0; j < c; ++j) dst[rows[i] + j] = block.tmp[i * c + j] + block.skip[i * c + j];
            }
        }
    }
    return y;
}

// Guided deformable attention. A feature vector is a single head of a pixel.
// Always expand to float before bilinear sampling, including BF16 projections.
#if defined(__AVX512F__)
using Lane = __m512;
constexpr int lanes = 16;
inline Lane broadcast(float v) { return _mm512_set1_ps(v); }
inline Lane load_vec(const float* p) { return _mm512_loadu_ps(p); }
inline Lane load_vec(const BF* p) {
    return _mm512_castsi512_ps(_mm512_slli_epi32(_mm512_cvtepu16_epi32(_mm256_loadu_si256((const __m256i*)p)), 16));
}
inline Lane madd(Lane a, Lane b, Lane c) { return _mm512_fmadd_ps(a, b, c); }
inline float reduce(Lane x) { return _mm512_reduce_add_ps(x); }
inline void save_vec(float* p, Lane x) { _mm512_storeu_ps(p, x); }
#else
using Lane = __m256;
constexpr int lanes = 8;
inline Lane broadcast(float v) { return _mm256_set1_ps(v); }
inline Lane load_vec(const float* p) { return _mm256_loadu_ps(p); }
inline Lane load_vec(const BF* p) {
    return _mm256_castsi256_ps(_mm256_slli_epi32(_mm256_cvtepu16_epi32(_mm_loadu_si128((const __m128i*)p)), 16));
}
inline Lane madd(Lane a, Lane b, Lane c) { return _mm256_fmadd_ps(a, b, c); }
inline float reduce(Lane x) {
    __m128 half = _mm_add_ps(_mm256_castps256_ps128(x), _mm256_extractf128_ps(x, 1));
    half = _mm_add_ps(half, _mm_movehl_ps(half, half));
    return _mm_cvtss_f32(_mm_add_ss(half, _mm_shuffle_ps(half, half, 1)));
}
inline void save_vec(float* p, Lane x) { _mm256_storeu_ps(p, x); }
#endif

template<class T, int D>
struct Head {
    Lane v[D / lanes];
    void load_scaled(const T* p, float scale) {
        for (int i = 0; i < D / lanes; ++i) v[i] = load_vec(p + i * lanes) * broadcast(scale);
    }
    void sample(const T* base, int h, int w, int stride, float px, float py) {
        if (!(px > -1 && px < w && py > -1 && py < h)) {
            for (auto& x : v) x = broadcast(0);
            return;
        }
        const int x = std::floor(px), y = std::floor(py);
        const float dx = px - x, dy = py - y;
        const T *a, *b, *c, *d;
        if (unsigned(x) < unsigned(w - 1) && unsigned(y) < unsigned(h - 1)) {
            a = base + (int64_t(y) * w + x) * stride;
            b = a + stride;
            c = a + int64_t(w) * stride;
            d = c + stride;
        } else {
            alignas(64) static const T zeros[D] = {};
            auto corner = [&](int xx, int yy) {
                return unsigned(xx) < unsigned(w) && unsigned(yy) < unsigned(h)
                    ? base + (int64_t(yy) * w + xx) * stride : zeros;
            };
            a = corner(x, y); b = corner(x + 1, y);
            c = corner(x, y + 1); d = corner(x + 1, y + 1);
        }
        Lane wa = broadcast((1 - dx) * (1 - dy)), wb = broadcast(dx * (1 - dy));
        Lane wc = broadcast((1 - dx) * dy), wd = broadcast(dx * dy);
        for (int i = 0; i < D / lanes; ++i) {
            int j = i * lanes;
            Lane u = madd(load_vec(b + j), wb, load_vec(a + j) * wa);
            v[i] = madd(load_vec(d + j), wd, madd(load_vec(c + j), wc, u));
        }
    }
    float dot(const Head& b) const {
        Lane sum = v[0] * b.v[0];
        for (int i = 1; i < D / lanes; ++i) sum = madd(v[i], b.v[i], sum);
        return reduce(sum);
    }
    void add(const Head& b, float weight) {
        for (int i = 0; i < D / lanes; ++i) v[i] = madd(b.v[i], broadcast(weight), v[i]);
    }
};

// Stable softmax of clip * taps scores. The returned scale folds into the
// value accumulation. The common two-frame 3x3 case needs 16 + 2 exponentials.
inline float softmax_weights(float* s, int size, float mx) {
    int i = 0;
#if defined(__AVX512F__)
    for (; i + 16 <= size; i += 16)
        save_vec(s + i, exp16(load_vec(s + i) - broadcast(mx)));
#endif
    for (; i < size; ++i) s[i] = std::exp(s[i] - mx);
    float sum = 0;
    for (i = 0; i < size; ++i) sum += s[i];
    return 1.f / sum;
}

inline Lane offset_tanh(Lane x);

struct Deform {
    int frames, h, w, head_count, clip_size, kernel_h, kernel_w;
    float residue;
    const float *offset, *flow;
    float *means, *out;
    BF* out_bf;
    const Linear* projection;

    template<class T, int D, bool fixed = false>
    void run(const T* q, const T* k, const T* v) const {
        const int heads = fixed ? 8 : head_count, clip = fixed ? 2 : clip_size;
        const int kh = fixed ? 3 : kernel_h, kw = fixed ? 3 : kernel_w;
        const int channels = heads * D, stride = (fixed || v) ? channels : 2 * channels;
        const int taps = kh * kw, count = taps * clip, groups = 2 * heads;
        const float scale = 1.f / std::sqrt(float(D));
#pragma omp parallel
        {
            // A small rectangle keeps overlapping samples local to each head
            // without materializing the entire 576-channel offset image.
            constexpr int tw = 8, th = 8, block = tw * th;
            const int width = projection ? tw : w, height = projection ? th : 1;
            const int nx = projection ? (w + tw - 1) / tw : 1;
            const int ny = (h + height - 1) / height;
            const int oc = count * groups * 2;
            std::vector<float> score(count), sums(width * height * clip * 2);
            std::vector<BF> features(projection ? block * projection->k : 0);
            std::vector<float> projected(projection ? block * oc : 0);
            std::vector<int> tx(taps), ty(taps);
            for (int t = 0; t < taps; ++t) {
                tx[t] = t % kw - kw / 2;
                ty[t] = t / kw - kh / 2;
            }
#pragma omp for schedule(static)
            for (int task = 0; task < frames * ny * nx; ++task) {
                const int n = task / (ny * nx), x0 = task % nx * width, y0 = task / nx % ny * height;
                const int cols = std::min(width, w - x0), rows = std::min(height, h - y0);
                const int len = rows * cols;
                const int64_t first = (int64_t(n) * h + y0) * w + x0;
                const float* strip;
                if (projection) {
                    for (int r = 0; r < rows; ++r)
                        convert(offset + (first + r * w) * projection->k,
                                features.data() + r * cols * projection->k, cols * projection->k);
                    projection->run(features.data(), projected.data(), (len + MR - 1) / MR * MR);
                    for (int j = 0; j < len * oc; j += lanes)
                        save_vec(projected.data() + j, offset_tanh(load_vec(projected.data() + j)));
                    strip = projected.data();
                } else {
                    strip = offset + first * oc;
                }
                if (means) std::fill(sums.begin(), sums.end(), 0.f);
                // Sweep the tile one head at a time so neighboring queries
                // reuse the same cache lines of the K/V frames.
                for (int head = 0; head < heads; ++head) {
                    for (int local = 0; local < len; ++local) {
                        int x = x0 + local % cols, y = y0 + local / cols;
                        int64_t pixel = first + (y - y0) * w + (x - x0);
                        int64_t pos = pixel * channels + head * D;
                        Head<T,D> query, acc{};
                        query.load_scaled(q + pos, scale);
                        float mx = -INFINITY, inv = 0;
                        for (int pass = 0; pass < 2; ++pass) {
                            // Keys and values have independent offsets. Visit
                            // the key groups first, in clip-relative order.
                            for (int f = 0; f < clip; ++f) {
                                int frame = n / clip * clip + (n + f) % clip;
                                const T* src = pass ? (v ? v : k + channels) : k;
                                src += int64_t(frame) * h * w * stride + head * D;
                                int group = pass * heads + head;
                                const float* off = strip + ((local * clip + f) * groups + group) * taps * 2;
                                float sx = flow ? flow[(pixel * clip + f) * 2] : 0.f;
                                float sy = flow ? flow[(pixel * clip + f) * 2 + 1] : 0.f;
                                float* mean = sums.data() + (local * clip + f) * 2;
                                for (int t = 0; t < taps; ++t) {
                                    float dx = off[2 * t + 1] * residue + sx;
                                    float dy = off[2 * t] * residue + sy;
                                    if (means) {
                                        mean[0] += dx;
                                        mean[1] += dy;
                                    }
                                    Head<T,D> sample;
                                    sample.sample(src, h, w, stride, float(x + tx[t]) + dx, float(y + ty[t]) + dy);
                                    int index = f * taps + t;
                                    if (pass) {
                                        acc.add(sample, score[index] * inv);
                                    } else {
                                        score[index] = query.dot(sample);
                                        mx = std::max(mx, score[index]);
                                    }
                                }
                            }
                            if (!pass) inv = softmax_weights(score.data(), count, mx);
                        }
                        alignas(64) float tmp[D];
                        for (int i = 0; i < D / lanes; ++i)
                            save_vec((out ? out + pos : tmp) + i * lanes, acc.v[i]);
                        if (out_bf) convert(tmp, out_bf + pos, D);
                    }
                }
                if (means) {
                    for (int r = 0; r < rows; ++r) {
                        float* dst = means + (first + r * w) * clip * 2;
                        const float* sum = sums.data() + r * cols * clip * 2;
                        for (int i = 0; i < cols * clip * 2; ++i) dst[i] = sum[i] / float(groups * taps);
                    }
                }
            }
        }
    }

    template<class T>
    void dispatch(const Tensor& q, const Tensor& k, const Optional& v) const {
        const T *qp = q.data_ptr<T>(), *kp = k.data_ptr<T>(), *vp = v ? v->data_ptr<T>() : nullptr;
        // Fix the tap count and frame strides for the projected RVRT case.
        if constexpr (std::is_same_v<T, BF>) {
            if (projection && q.size(3) == 256 && head_count == 8 && clip_size == 2 &&
                kernel_h == 3 && kernel_w == 3)
                return run<T,32,true>(qp, kp, vp);
        }
        switch (q.size(3) / head_count) {
            case 16: return run<T,16>(qp, kp, vp);
            case 32: return run<T,32>(qp, kp, vp);
            case 64: return run<T,64>(qp, kp, vp);
            default: TORCH_CHECK(false, "unsupported head width");
        }
    }
};

std::vector<Tensor> deform_impl(Tensor q, Tensor k, Tensor offsets, Optional flow, double residue,
                                int kh, int kw, int heads, int groups, int clip, bool want_means,
                                Optional v, bool out_bf16, const Linear* projection) {
    TORCH_CHECK(q.device().is_cpu() && q.dim() == 4 && k.device().is_cpu() && k.dim() == 5);
    TORCH_CHECK(kh > 0 && kw > 0 && heads > 0 && groups == 2LL * heads && clip > 0);
    const int n = q.size(0), h = q.size(1), w = q.size(2), c = q.size(3);
    TORCH_CHECK(n % clip == 0 && c % heads == 0);
    TORCH_CHECK(k.sizes() == at::IntArrayRef({n / clip, clip, h, w, v ? c : 2 * c}));
    TORCH_CHECK(!v || (v->device().is_cpu() && v->sizes() == k.sizes()));
    const int64_t oc = int64_t(clip) * groups * kh * kw * 2;
    TORCH_CHECK(!projection || projection->n == oc);
    TORCH_CHECK(offsets.sizes() == at::IntArrayRef({n, h, w, projection ? projection->k : oc}));
    TORCH_CHECK(!flow || flow->sizes() == at::IntArrayRef({n, h, w, clip, 2}));
    q = q.contiguous();
    k = k.contiguous();
    if (v) v = v->contiguous();
    offsets = offsets.contiguous();
    if (flow) flow = flow->contiguous();
    Tensor y = at::empty(q.sizes(), q.options().dtype(out_bf16 ? at::kBFloat16 : at::kFloat));
    auto options = q.options().dtype(at::kFloat);
    Tensor means = want_means ? at::empty({n,h,w,clip,2}, options) : at::empty({0}, options);
    Deform op{n, h, w, heads, clip, kh, kw, float(residue), fp(offsets, offsets.numel()),
              flow ? fp(*flow, flow->numel()) : nullptr, want_means ? means.data_ptr<float>() : nullptr,
              out_bf16 ? nullptr : y.data_ptr<float>(), out_bf16 ? y.data_ptr<BF>() : nullptr, projection};
    if (q.scalar_type() == at::kBFloat16) op.dispatch<BF>(q, k, v);
    else op.dispatch<float>(q, k, v);
    return {y, means};
}

std::vector<Tensor> deform(Tensor q, Tensor k, Tensor offsets, Optional flow, double residue,
                           int kh, int kw, int heads, int groups, int clip, bool want_means,
                           Optional v, bool out_bf16) {
    return deform_impl(q, k, offsets, flow, residue, kh, kw, heads, groups, clip, want_means,
                       v, out_bf16, nullptr);
}

std::vector<Tensor> projected_deform_attn(Tensor q, Tensor k, Tensor v, Tensor features, Tensor weight,
                                           Optional bias, Tensor flow, double residue, int kh, int kw,
                                           int heads, int clip, bool want_means, bool out_bf16) {
    TORCH_CHECK(features.dim() == 4 && features.size(3) == 64);
    TORCH_CHECK(heads > 0 && clip > 0 && kh > 0 && kw > 0);
    const int64_t oc = int64_t(clip) * heads * kh * kw * 4;
    TORCH_CHECK(oc > 0 && oc <= INT_MAX / 64 && oc % 32 == 0);
    const Linear projection(weight, bias, 64, oc);
    return deform_impl(q, k, features, flow, residue, kh, kw, heads, 2 * heads, clip, want_means,
                       v, out_bf16, &projection);
}

Tensor deform_attn_nhwc(Tensor q, Tensor kv, Tensor offsets, int kh, int kw, int heads, int groups, int clip) {
    return deform(q, kv, offsets, {}, 1., kh, kw, heads, groups, clip, false, {}, false)[0];
}

// Gaussian splatting. Use planar scratch so that the two stencil passes and
// normalization all vectorize along x and need no channel transpose on store.
struct Corner {
    int64_t point;
    int cell;
    float fraction;
};

// The kernel visits taps in reference order with separate multiply and add.
// K=0 handles other user-supplied filters, K=7 specializes the Gaussian.
template<int K, bool vertical>
inline void blur_row(const float* src, int stride, float* dst, int width, const float* taps,
                     int length, const float* coverage = nullptr) {
    const int count = K ? K : length;
    int x = 0;
    for (; x + lanes <= width; x += lanes) {
        Lane v = load_vec(src + x) * broadcast(taps[0]);
        for (int i = 1; i < count; ++i)
            v += load_vec(src + x + i * stride) * broadcast(taps[i]);
        if constexpr (vertical) {
            if (coverage) v /= load_vec(coverage + x);
        }
        save_vec(dst + x, v);
    }
    for (; x < width; ++x) {
        float v = src[x] * taps[0];
        for (int i = 1; i < count; ++i) v += src[x + i * stride] * taps[i];
        dst[x] = coverage ? v / coverage[x] : v;
    }
}

// Both dense and indexed splat paths feed the same SetFusion row kernel.
// Its input may be a full image or a local pair of 4x-aligned HR tiles.
struct FusionScratch {
    std::vector<float> tokens, temp, embedding, scores;
};

struct FusionRows {
    static constexpr int chunk = 32;
    const int sources, c, hh, ww, k, e, rgb_start;
    const float lo, hi;
    const float *time, *p0, *p1, *bias0, *bias1;
    std::vector<float> logit_weights;
    alignas(64) float logit_bias[32]{};
    Tensor fused, base;
    float *dst, *rgb;

    FusionRows(int64_t batches, int sources, int channels, int height, int width,
               Tensor dt, Tensor w0, Tensor b0, Tensor w1, Tensor b1, Tensor wl, Tensor bl,
               int rgb_start, double lo, double hi)
        : sources(sources), c(channels), hh(height), ww(width), k((c + 1) * 16 + 4), e(b0.numel()),
          rgb_start(rgb_start), lo(lo), hi(hi) {
        TORCH_CHECK(rgb_start >= 0 && rgb_start <= c - 3 && e > 0 && e % 32 == 0 && lo <= hi);
        time = fp(dt, batches * sources);
        p0 = fp(w0, int64_t(k) * e);
        p1 = fp(w1, int64_t(e) * e);
        bias0 = fp(b0, e);
        bias1 = fp(b1, e);
        // Expand the small final projection from 20 to 32 columns for SIMD.
        const float* pl = fp(wl, int64_t(e) * 20);
        logit_weights.resize(e * 32);
        std::copy_n(fp(bl, 20), 17, logit_bias);
        for (int j = 0; j < e; ++j) std::copy_n(pl + j * 20, 17, logit_weights.data() + j * 32);
        fused = at::empty({batches,hh / 4,ww / 4,4 * e}, dt.options());
        base = at::empty({batches,3,hh,ww}, dt.options());
        dst = fused.data_ptr<float>();
        rgb = base.data_ptr<float>();
    }

    FusionScratch scratch() const {
        return {std::vector<float>(sources * chunk * k), std::vector<float>(chunk * e),
                std::vector<float>(sources * chunk * e), std::vector<float>(sources * chunk * 32)};
    }
    void row(FusionScratch& scratch, const float* features, const float* lc, int64_t src_plane,
             int pitch, int64_t batch, int y, int x, int count) const;
};

struct Splat {
    int64_t batches, points, channels;
    int height, width, length;
    const float *payload, *pos, *weight, *taps;
    float *maps, *logs;
    float eps;
    // Indexed rendering can read the original payload and error planes
    // directly instead of gathering a copy for each interpolated target.
    const float* const* indexed = nullptr;

    template<int K, bool paired = false>
    void run(const FusionRows* fusion = nullptr) const {
        constexpr int band = 24, chunk = FusionRows::chunk * 4;
        constexpr int sources = paired ? 2 : 1;
        const int halo = length - 1, radius = halo / 2;
        const int bands = (height + band - 1) / band, chunks = (width + chunk - 1) / chunk;
        const int64_t plane = int64_t(height) * width;
        const int64_t out_plane = paired ? band * chunk : plane;
        const int pitch = paired ? chunk : width;
#pragma omp parallel
        {
            std::vector<float> grid((band + halo) * (chunk + halo));
            std::vector<float> horizontal((band + halo) * chunk), coverage(band * chunk);
            std::vector<std::vector<Corner>> corners(sources * chunks);
            std::vector<int64_t> selected;
            // In the paired path, only these two source tiles exist at HR.
            std::vector<float> tile(paired ? 2 * (channels + 1) * out_plane : 0);
            FusionScratch scratch = paired ? fusion->scratch() : FusionScratch{};
#pragma omp for schedule(static)
            for (int64_t task = 0; task < (batches / sources) * bands; ++task) {
                const int64_t target = task / bands;
                const int y0 = task % bands * band;
                const int rows = std::min(height - y0, band);
                for (auto& bin : corners) bin.clear();
                for (int source = 0; source < sources; ++source) {
                    const int64_t b = target * sources + source;
                    const float* xy = pos + b * points * 2;
                    // Include points outside the image that can still contribute
                    // to a blur window. Reproduce scatter_add's corner-major order.
                    selected.clear();
                    for (int64_t n = 0; n < points; ++n) {
                        float y = xy[2 * n + 1] + radius;
                        if (y >= y0 - 1 && y < y0 + rows + halo) selected.push_back(n);
                    }
                    for (int dy = 0; dy < 2; ++dy) {
                        for (int dx = 0; dx < 2; ++dx) {
                            for (int64_t n : selected) {
                                float x = xy[2 * n] + radius, y = xy[2 * n + 1] + radius;
                                if (!(x >= -1.f && x < width + halo)) continue;
                                int ix = std::floor(x), iy = std::floor(y);
                                float fx = x - ix, fy = y - iy;
                                ix += dx;
                                iy += dy - y0;
                                if (ix < 0 || ix >= width + halo || iy < 0 || iy >= rows + halo) continue;
                                float fraction = (dx ? fx : 1.f - fx) * (dy ? fy : 1.f - fy);
                                // Adjacent chunks have overlapping halos. Each
                                // scatter cell is owned locally and summed once.
                                int first = std::max(0, ix - halo) / chunk;
                                int last = std::min(chunks - 1, ix / chunk);
                                for (int j = first; j <= last; ++j) {
                                    int cell = iy * (chunk + halo) + ix - j * chunk;
                                    corners[source * chunks + j].push_back({n, cell, fraction});
                                }
                            }
                        }
                    }
                }
                for (int j = 0; j < chunks; ++j) {
                    int x0 = j * chunk, cols = std::min(chunk, width - x0);
                    const int64_t out_offset = paired ? 0 : int64_t(y0) * width + x0;
                    for (int source = 0; source < sources; ++source) {
                        int64_t b = target * sources + source;
                        const auto& bin = corners[source * chunks + j];
                        const float* weights = weight + b * points;
                        float* image = paired ? tile.data() + source * channels * out_plane
                                              : maps + b * channels * plane;
                        float* log_plane = paired ? tile.data() + (2 * channels + source) * out_plane
                                                  : logs + b * plane;
                        // Channel -1 computes coverage. Accumulating one channel
                        // at a time keeps the scatter and blur buffers in cache.
                        for (int64_t c = -1; c < channels; ++c) {
                            std::fill_n(grid.data(), (rows + halo) * (chunk + halo), 0.f);
                            if (c == -1) {
                                for (const auto& p : bin) grid[p.cell] += weights[p.point] * p.fraction;
                            } else {
                                const int64_t index = b * channels + c;
                                const float* values = indexed ? indexed[index] : payload + index * points;
                                for (const auto& p : bin)
                                    grid[p.cell] += (values[p.point] * weights[p.point]) * p.fraction;
                            }
                            for (int y = 0; y < rows + halo; ++y)
                                blur_row<K,false>(grid.data() + y * (chunk + halo), 1,
                                                   horizontal.data() + y * chunk, cols, taps, length);
                            for (int y = 0; y < rows; ++y) {
                                float* cov = coverage.data() + y * chunk;
                                const float* src = horizontal.data() + y * chunk;
                                int64_t row = out_offset + int64_t(y) * pitch;
                                if (c == -1) {
                                    blur_row<K,true>(src, chunk, cov, cols, taps, length);
                                    for (int x = 0; x < cols; ++x) {
                                        cov[x] += eps;
                                        log_plane[row + x] = std::log(cov[x]);
                                    }
                                } else {
                                    float* dst = image + c * out_plane + row;
                                    blur_row<K,true>(src, chunk, dst, cols, taps, length, cov);
                                }
                            }
                        }
                    }
                    if constexpr (paired) {
                        const float* lc = tile.data() + 2 * channels * out_plane;
                        for (int y = 0; y < rows; y += 4)
                            fusion->row(scratch, tile.data() + y * pitch, lc + y * pitch, out_plane,
                                        pitch, target, (y0 + y) / 4, x0 / 4, cols / 4);
                    }
                }
            }
        }
    }
};

std::vector<Tensor> splat_fwd(Tensor payload, Tensor pos, Tensor weight,
                              int h, int w, Tensor taps, double eps) {
    TORCH_CHECK(payload.dim() == 3 && h > 0 && w > 0);
    const int64_t b = payload.size(0), n = payload.size(1), c = payload.size(2);
    TORCH_CHECK(pos.sizes() == at::IntArrayRef({b,n,2}) && weight.sizes() == at::IntArrayRef({b,n}));
    TORCH_CHECK(taps.numel() % 2 == 1 && taps.numel() <= 15);
    payload = payload.transpose(1, 2).contiguous();
    pos = pos.contiguous();
    weight = weight.contiguous();
    taps = taps.contiguous();
    Tensor maps = at::empty({b,c,h,w}, payload.options());
    Tensor logs = at::empty({b,1,h,w}, payload.options());
    Splat s{b, n, c, h, w, int(taps.numel()), fp(payload, payload.numel()), fp(pos, pos.numel()),
            fp(weight, weight.numel()), fp(taps, taps.numel()), maps.data_ptr<float>(),
            logs.data_ptr<float>(), float(eps)};
    if (s.length == 7) s.run<7>();
    else s.run<0>();
    return {maps, logs};
}

// Evaluate the two sources of each target in forward/backward order. The
// direction maps need not be contiguous: visibility and importance can be
// views into a common image, and either axis of the spline may be strided.
std::vector<Tensor> source_fusion(Tensor payload, std::vector<Tensor> maps, Tensor ids, Tensor dt,
                                 Tensor valid, Tensor basis, Tensor vb, double clamp, Tensor taps, double eps,
                                 std::vector<Tensor> params, int rgb_start, double lo, double hi) {
    TORCH_CHECK(payload.dim() == 4 && payload.device().is_cpu() && maps.size() == 12);
    TORCH_CHECK(ids.dim() == 2 && ids.size(1) == 2 && ids.device().is_cpu());
    TORCH_CHECK(dt.sizes() == ids.sizes() && valid.sizes() == ids.sizes());
    TORCH_CHECK(basis.dim() == 3 && vb.dim() == 3 && taps.numel() == 7 && clamp >= 0);
    const int64_t frames = payload.size(0), c = payload.size(1), h = payload.size(2), w = payload.size(3);
    const int64_t m = ids.size(0), points = h * w, knots = basis.size(2), vk = vb.size(2);
    TORCH_CHECK(frames > 0 && c > 0 && h > 0 && w > 0 && knots > 0 && vk > 0);
    TORCH_CHECK(basis.sizes() == at::IntArrayRef({m,2,knots}) && vb.sizes() == at::IntArrayRef({m,2,vk}));
    payload = payload.contiguous();
    ids = ids.contiguous();
    const float* data = fp(payload, payload.numel());
    const int64_t* index = ids.data_ptr<int64_t>();
    const float* tau = fp(dt, 2 * m);
    const float* mask = fp(valid, 2 * m);
    const float* coeff_basis = fp(basis, 2 * m * knots);
    const float* logit_basis = fp(vb, 2 * m * vk);
    const float* gaussian = fp(taps, 7);
    std::vector<const float*> planes(2 * m * (c + 1));
    Tensor positions = at::empty({2 * m, points, 2}, payload.options());
    Tensor weights = at::empty({2 * m, points}, payload.options());
    float* pos = positions.data_ptr<float>();
    float* weight = weights.data_ptr<float>();
    for (int d = 0; d < 2; ++d) {
        Tensor* a = maps.data() + 6 * d;
        for (int i = 0; i < 6; ++i) TORCH_CHECK(a[i].device().is_cpu());
        TORCH_CHECK(a[0].sizes() == at::IntArrayRef({frames,2,h,w}));
        TORCH_CHECK(a[1].sizes() == at::IntArrayRef({frames,2,h,w,knots}));
        TORCH_CHECK(a[2].sizes() == at::IntArrayRef({frames,h,w,vk}));
        TORCH_CHECK(a[3].sizes() == at::IntArrayRef({frames,h,w}) && a[4].sizes() == a[3].sizes());
        TORCH_CHECK(a[5].sizes() == at::IntArrayRef({frames,1,h,w}));
        const auto flow = a[0].accessor<float,4>();
        const auto coeff = a[1].accessor<float,5>();
        const auto vis = a[2].accessor<float,4>();
        const auto z = a[3].accessor<float,3>();
        const auto consistency = a[4].accessor<float,3>();
        a[5] = a[5].contiguous();
        const float* err = fp(a[5], frames * points);
        for (int64_t s = d; s < 2 * m; s += 2) {
            const int64_t f = index[s];
            TORCH_CHECK(f >= 0 && f < frames);
            for (int64_t ch = 0; ch < c; ++ch)
                planes[s * (c + 1) + ch] = data + (f * c + ch) * points;
            planes[s * (c + 1) + c] = err + f * points;
        }
#pragma omp parallel for schedule(static)
        for (int64_t row = 0; row < m * h; ++row) {
            const int64_t s = (row / h) * 2 + d, y = row % h, f = index[s];
            const float* b = coeff_basis + s * knots;
            const float* v = logit_basis + s * vk;
            for (int64_t x = 0; x < w; ++x) {
                const int64_t p = (s * h + y) * w + x;
                // Accumulate in the original knot order, rounding each
                // multiply and add separately as in the FP32 reference.
                float rx = 0, ry = 0, logit = 0;
                for (int64_t j = 0; j < knots; ++j) {
                    rx += b[j] * coeff[f][0][y][x][j];
                    ry += b[j] * coeff[f][1][y][x][j];
                }
                for (int64_t j = 0; j < vk; ++j) logit += v[j] * vis[f][y][x][j];
                const float dx = tau[s] * flow[f][0][y][x] + rx;
                const float dy = tau[s] * flow[f][1][y][x] + ry;
                pos[2 * p] = (float(x) + dx) * 4.f + 1.5f;
                pos[2 * p + 1] = (float(y) + dy) * 4.f + 1.5f;
                const float importance = std::exp(std::clamp(z[f][y][x], -float(clamp), float(clamp)));
                const float visibility = 1.f / (1.f + std::exp(-logit));
                weight[p] = visibility * importance * consistency[f][y][x] * mask[s];
            }
        }
    }
    TORCH_CHECK(params.size() == 6);
    FusionRows fusion(m, 2, c + 1, 4 * h, 4 * w, dt, params[0], params[1], params[2], params[3],
                      params[4], params[5], rgb_start, lo, hi);
    Splat splat{2 * m, points, c + 1, int(4 * h), int(4 * w), 7, nullptr, pos, weight, gaussian,
                nullptr, nullptr, float(eps), planes.data()};
    splat.run<7, true>(&fusion);
    return {fusion.fused, fusion.base};
}

// Winograd F(2x2,3x3). Plane strides include an extra row so that the 16
// transformed coordinates of a tile don't all map to the same L1 sets.
inline void store_bf(BF* dst, Lane v) {
#if defined(__AVX512F__)
    store16(dst, v);
#else
    alignas(32) float x[lanes];
    save_vec(x, v);
    for (int i = 0; i < lanes; ++i) dst[i] = x[i];
#endif
}

inline Lane rectify(Lane x, int act) {
    if (!act) return x;
    Lane neg = act == 2 ? broadcast(0.f) : x * broadcast(0.1f);
#if defined(__AVX512F__)
    return _mm512_max_ps(neg, x);
#else
    return _mm256_max_ps(neg, x);
#endif
}

// d -> B^T d B, in float until the final conversion into GEMM panels.
// The motion trunk's flow/statistics branch has just eight channels, so
// mask the upper half on AVX-512 without padding the image or the GEMM.
template<bool narrow>
void wino_input(const float* src, int h, int w, int c, int y, int x,
                BF* dst, int pitch, const float* zero) {
    auto load = [](const float* p) {
#if defined(__AVX512F__)
        if constexpr (narrow) return _mm512_maskz_loadu_ps(0xff, p);
#endif
        return load_vec(p);
    };
    auto store = [](BF* p, Lane v) {
#if defined(__AVX512F__)
        if constexpr (narrow) {
            alignas(32) BF tmp[16];
            store16(tmp, v);
            std::copy_n(tmp, 8, p);
            return;
        }
#endif
        store_bf(p, v);
    };
    const float* patch[4][4];
    for (int r = 0; r < 4; ++r) {
        int py = y + r - 1;
        for (int j = 0; j < 4; ++j) {
            int px = x + j - 1;
            patch[r][j] = unsigned(py) < unsigned(h) && unsigned(px) < unsigned(w)
                ? src + (int64_t(py) * w + px) * c : zero;
        }
    }
    for (int k = 0; k < c; k += lanes) {
        Lane t[4][4];
#pragma GCC unroll 4
        for (int j = 0; j < 4; ++j) {
            Lane a = load(patch[0][j] + k), b = load(patch[1][j] + k);
            Lane u = load(patch[2][j] + k), v = load(patch[3][j] + k);
            t[0][j] = a - u;
            t[1][j] = b + u;
            t[2][j] = u - b;
            t[3][j] = b - v;
        }
#pragma GCC unroll 4
        for (int r = 0; r < 4; ++r) {
            BF* p = dst + 4 * r * pitch + k;
            store(p, t[r][0] - t[r][2]);
            store(p + pitch, t[r][1] + t[r][2]);
            store(p + 2 * pitch, t[r][2] - t[r][1]);
            store(p + 3 * pitch, t[r][1] - t[r][3]);
        }
    }
}

struct WinoOutput {
    int h, w, channels, act;
    const float *bias, *scale, *shift, *skip;
    float* out;

    // A^T M A followed by the complete block epilogue in the output store.
    void write(const float* m, int pitch, int y, int x, int start, int size) const {
        for (int k = 0; k < size; k += lanes) {
            Lane t[2][4];
#pragma GCC unroll 4
            for (int j = 0; j < 4; ++j) {
                const float* p = m + j * pitch + k;
                Lane a = load_vec(p), b = load_vec(p + 4 * pitch);
                Lane u = load_vec(p + 8 * pitch), v = load_vec(p + 12 * pitch);
                t[0][j] = (a + b) + u;
                t[1][j] = (b - u) - v;
            }
            int ch = start + k;
            Lane bs = bias ? load_vec(bias + ch) : broadcast(0.f);
            Lane sc = scale ? load_vec(scale + ch) : broadcast(1.f);
            Lane sh = scale ? load_vec(shift + ch) : broadcast(0.f);
#pragma GCC unroll 2
            for (int r = 0; r < 2; ++r) {
                if (y + r >= h) continue;
                Lane z[2] = {(t[r][0] + t[r][1]) + t[r][2], (t[r][1] - t[r][2]) - t[r][3]};
#pragma GCC unroll 2
                for (int j = 0; j < 2; ++j) {
                    if (x + j >= w) continue;
                    int64_t pos = (int64_t(y + r) * w + x + j) * channels + ch;
                    Lane value = z[j] + bs;
                    if (scale) value = value * sc + sh;
                    value = rectify(value, act);
                    if (skip) value += load_vec(skip + pos);
                    save_vec(out + pos, value);
                }
            }
        }
    }
};

// Each branch is either a dense NHWC batch or an ordered table of HWC
// frame addresses. The owning tensors stay live in the caller.
struct WinoBranch {
    const float* src;
    int channels, first;
    const float* const* frames = nullptr;
};

Tensor winograd_images(const std::vector<WinoBranch>& branches, int n, int h, int w, int ic,
                       Tensor weight, Optional bias, int oc, Optional scale, Optional shift,
                       Optional residual, int act) {
    TORCH_CHECK(oc > 0 && oc % 32 == 0 && (act == 0 || act == 2 || act == 3));
    TORCH_CHECK(!scale || shift);
    TORCH_CHECK(weight.device().is_cpu() && weight.is_contiguous() && weight.numel() == 16LL * oc * ic);
    const BF* weights = weight.data_ptr<BF>();
    if (scale) {
        scale = scale->contiguous();
        shift = shift->contiguous();
    }
    if (residual) residual = residual->contiguous();
    const float* b = bias ? fp(*bias, oc) : nullptr;
    const float* sc = scale ? fp(*scale, int64_t(n) * oc) : nullptr;
    const float* sh = scale ? fp(*shift, int64_t(n) * oc) : nullptr;
    const int64_t pixels = int64_t(h) * w;
    const float* skip = residual ? fp(*residual, n * pixels * oc) : nullptr;
    Tensor result = at::empty({n,h,w,oc}, weight.options().dtype(at::kFloat));
    float* out = result.data_ptr<float>();
    // For 192 channels: 294 KiB transformed input + 294 KiB product,
    // retaining all input coordinates while sweeping two output panels.
    // RVRT has up to 640 input channels. Shrink the tile count for these
    // wide projections and compute all 128 output channels in one panel.
    const int chunk = ic > 256 ? 32 : 48, panel = oc == 128 ? 128 : 96;
    const int tw = (w + 1) / 2, tiles = ((h + 1) / 2) * tw;
    const int chunks = (tiles + chunk - 1) / chunk;
    const int vp = (chunk + 1) * ic, mp = (chunk + 1) * panel;
#pragma omp parallel
    {
        std::vector<BF> v(16 * vp);
        std::vector<float> m(16 * mp), zero(ic);
#pragma omp for schedule(static)
        for (int task = 0; task < n * chunks; ++task) {
            int img = task / chunks, first = task % chunks * chunk;
            int count = std::min(chunk, tiles - first);
            const WinoOutput ep{h, w, oc, act, b, sc ? sc + img * oc : nullptr, sh ? sh + img * oc : nullptr,
                                skip ? skip + img * pixels * oc : nullptr, out + img * pixels * oc};
            // Concatenate in transform space only. Each part has its own
            // pixel stride, but all parts share a single GEMM reduction.
            for (const auto& branch : branches) {
                const float* image = branch.frames ? branch.frames[img] : branch.src + img * pixels * branch.channels;
                for (int t = 0; t < count; ++t) {
                    int y = (first + t) / tw * 2, x0 = (first + t) % tw * 2;
                    BF* target = v.data() + t * ic + branch.first;
                    if (branch.channels == 8)
                        wino_input<true>(image, h, w, 8, y, x0, target, vp, zero.data());
                    else
                        wino_input<false>(image, h, w, branch.channels, y, x0, target, vp, zero.data());
                }
            }
            int rows = (count + MR - 1) / MR * MR;
            for (int start = 0; start < oc; start += panel) {
                int size = std::min(panel, oc - start);
                for (int p = 0; p < 16; ++p)
                    gemm(v.data() + p * vp, weights + (p * oc + start) * ic,
                         m.data() + p * mp, rows, size, ic, ic);
                for (int t = 0; t < count; ++t) {
                    int y = (first + t) / tw * 2, x0 = (first + t) % tw * 2;
                    ep.write(m.data() + t * size, mp, y, x0, start, size);
                }
            }
        }
    }
    return result;
}

Tensor winograd_conv3x3_multi(std::vector<Tensor> inputs, Tensor weight, Optional bias, int oc,
                              Optional scale, Optional shift, Optional residual, int act) {
    TORCH_CHECK(!inputs.empty() && inputs.front().dim() == 4);
    const int n = inputs.front().size(0), h = inputs.front().size(2), w = inputs.front().size(3);
    std::vector<WinoBranch> branches;
    int ic = 0;
    for (auto& x : inputs) {
        TORCH_CHECK(x.dim() == 4 && x.device().is_cpu() && x.size(1) > 0 &&
                    (x.size(1) % 16 == 0 || x.size(1) == 8));
        TORCH_CHECK(x.size(0) == n && x.size(2) == h && x.size(3) == w);
        int channels = x.size(1);
        x = x.permute({0,2,3,1}).contiguous();
        branches.push_back({fp(x, x.numel()), channels, ic});
        ic += channels;
    }
    return winograd_images(branches, n, h, w, ic, weight, bias, oc, scale, shift, residual, act);
}

// Clip-major list: one [B,D,H,W,C] tensor per branch per clip. D can be
// smaller for partial end clips. Reverse within each clip, never across B.
Tensor rvrt_clip_conv(std::vector<Tensor> xs, int parts, Tensor weight, Optional bias, bool reverse) {
    TORCH_CHECK(!xs.empty() && parts > 0 && xs.size() % parts == 0 && xs.front().dim() == 5);
    const int64_t b = xs.front().size(0), h = xs.front().size(2), w = xs.front().size(3), c = xs.front().size(4);
    TORCH_CHECK(b > 0 && h > 0 && w > 0 && c > 0 && c % 32 == 0);
    int64_t time = 0;
    for (size_t i = 0; i < xs.size(); ++i) {
        auto& x = xs[i];
        TORCH_CHECK(x.device().is_cpu() && x.dim() == 5 && x.size(1) > 0);
        TORCH_CHECK(x.size(0) == b && x.size(2) == h && x.size(3) == w && x.size(4) == c);
        if (i % parts == 0) time += x.size(1);
        else TORCH_CHECK(x.size(1) == xs[i - 1].size(1));
        // Splitting the time dimension leaves a batch stride; only the
        // individual spatial frames need to be dense.
        if (x.stride(4) != 1 || x.stride(3) != c || x.stride(2) != w * c) x = x.contiguous();
    }
    const int64_t n = b * time;
    TORCH_CHECK(n <= INT_MAX && c * parts <= INT_MAX);
    std::vector<const float*> frames(parts * n);
    std::vector<WinoBranch> branches;
    for (int p = 0; p < parts; ++p) {
        auto** table = frames.data() + p * n;
        int64_t start = 0;
        for (size_t i = p; i < xs.size(); i += parts) {
            const auto& x = xs[i];
            const float* data = x.data_ptr<float>();
            const int64_t d = x.size(1);
            for (int64_t batch = 0; batch < b; ++batch)
                for (int64_t j = 0; j < d; ++j)
                    table[batch * time + start + j] = data + batch * x.stride(0) +
                        (reverse ? d - 1 - j : j) * x.stride(1);
            start += d;
        }
        branches.push_back({nullptr, int(c), int(p * c), table});
    }
    return winograd_images(branches, n, h, w, c * parts, weight, bias, c, {}, {}, {}, 0)
        .view({b, time, h, w, c});
}

Tensor winograd_conv3x3(Tensor x, Tensor weight, Optional bias, int oc, Optional scale,
                       Optional shift, Optional residual, int act) {
    return winograd_conv3x3_multi({x}, weight, bias, oc, scale, shift, residual, act);
}

// IART encodes the fractional position in y, x order, but the optical flow
// is stored in x, y order. Neither the fractions nor their arguments are BF16.
Tensor iart_frac_encoding(Tensor flow, Tensor dim_t, double scale) {
    TORCH_CHECK(flow.dim() == 4 && flow.size(3) == 2 && dim_t.dim() == 1 && dim_t.size(0) % 2 == 0);
    const int64_t n = flow.size(0), h = flow.size(1), w = flow.size(2), f = dim_t.size(0);
    flow = flow.contiguous();
    dim_t = dim_t.contiguous();
    const float* xy = fp(flow, flow.numel());
    const float* divisors = fp(dim_t, f);
    Tensor result = at::empty({n,h,w,2*f}, flow.options());
    float* out = result.data_ptr<float>();
#pragma omp parallel for schedule(static)
    for (int64_t row = 0; row < n * h; ++row) {
        for (int64_t x = 0; x < w; ++x) {
            int64_t i = row * w + x;
            for (int axis = 0; axis < 2; ++axis) {
                float position = float(axis ? x : row % h) + xy[2 * i + 1 - axis];
                float frac = (position - std::floor(position)) * float(scale);
                float* dst = out + (2 * i + axis) * f;
                for (int64_t j = 0; j < f; j += 2) {
                    dst[j] = std::sin(frac / divisors[j]);
                    dst[j + 1] = std::cos(frac / divisors[j + 1]);
                }
            }
        }
    }
    return result;
}

// Project [target feature, position encoding] without a full FP32 cat.
Tensor linear_bf16_cat(Tensor x1, Tensor x2, Tensor weight, Optional bias, int n) {
    TORCH_CHECK(x1.dim() == 2 && x2.dim() == 2 && x1.size(0) == x2.size(0));
    const int64_t m = x1.size(0);
    const int k1 = x1.size(1), k2 = x2.size(1), k = k1 + k2;
    TORCH_CHECK(k1 > 0 && k2 > 0 && k1 % 16 == 0 && k2 % 16 == 0 && n > 0 && n % 32 == 0);
    x1 = x1.contiguous();
    x2 = x2.contiguous();
    const float *p1 = fp(x1, m * k1), *p2 = fp(x2, m * k2);
    const Linear linear(weight, bias, k, n);
    Tensor result = at::empty({m,n}, x1.options());
    float* out = result.data_ptr<float>();
    constexpr int block = 64;
#pragma omp parallel
    {
        std::vector<BF> a(block * k);
#pragma omp for schedule(static)
        for (int64_t i = 0; i < m; i += block) {
            int rows = std::min<int64_t>(block, m - i);
            for (int r = 0; r < rows; ++r) {
                convert(p1 + (i + r) * k1, a.data() + r * k, k1);
                convert(p2 + (i + r) * k2, a.data() + r * k + k1, k2);
            }
            int full = rows / MR * MR;
            linear.run(a.data(), out + i * n, full);
            if (full < rows) {
                std::vector<float> tail(MR * n);
                linear.run(a.data() + full * k, tail.data(), MR);
                std::copy_n(tail.data(), (rows - full) * n, out + (i + full) * n);
            }
        }
    }
    return result;
}

// The source projections of K and V have no target dependence. Gather just
// one vector at a time and add the per-tap projected position and bias here.
template<class T>
void warp_attention(const float* q, const T* keys, const T* values, const float* kc, const float* vc,
                    const float* flow, const int64_t* offsets, int64_t n, int h, int w, int c, int heads,
                    int taps, float* out, BF* out_bf) {
    const int d = c / heads;
    const float scale = 1.f / std::sqrt(float(d));
#pragma omp parallel
    {
        std::vector<int64_t> source(taps);
        std::vector<float> logits(taps);
#pragma omp for schedule(static)
        for (int64_t row = 0; row < n * h; ++row) {
            for (int x = 0; x < w; ++x) {
                int64_t i = row * w + x;
                float px = std::floor(float(x) + flow[2 * i]);
                float py = std::floor(float(row % h) + flow[2 * i + 1]);
                for (int t = 0; t < taps; ++t) {
                    // Clamp before integer conversion, with nonfinite displacements
                    // mapped to the first row or column as for floor().long().
                    auto index = [](float p, int64_t delta, int extent) {
                        if (!std::isfinite(p)) return 0;
                        return int(std::clamp(p + float(delta), 0.f, float(extent - 1)));
                    };
                    int sy = index(py, offsets[2 * t], h);
                    int sx = index(px, offsets[2 * t + 1], w);
                    source[t] = (((row / h) * h + sy) * w + sx) * c;
                }
                for (int head = 0; head < c; head += d) {
                    int64_t base = i * c + head;
                    float mx = -INFINITY;
                    for (int t = 0; t < taps; ++t) {
                        Lane dot = broadcast(0);
                        for (int j = 0; j < d; j += lanes) {
                            Lane key = load_vec(keys + source[t] + head + j) + load_vec(kc + t * c + head + j);
                            dot = madd(key, load_vec(q + base + j), dot);
                        }
                        logits[t] = reduce(dot) * scale;
                        mx = std::max(mx, logits[t]);
                    }
                    float inv = softmax_weights(logits.data(), taps, mx);
                    for (int j = 0; j < d; j += lanes) {
                        Lane sum = broadcast(0);
                        for (int t = 0; t < taps; ++t) {
                            Lane val = load_vec(values + source[t] + head + j) + load_vec(vc + t * c + head + j);
                            sum = madd(val, broadcast(logits[t] * inv), sum);
                        }
                        if (out_bf) store_bf(out_bf + base + j, sum);
                        else save_vec(out + base + j, sum);
                    }
                }
            }
        }
    }
}

Tensor implicit_warp_attn(Tensor query, Tensor ky, Tensor vy, Tensor kc, Tensor vc, Tensor flow,
                          Tensor offsets, int heads, bool out_bf16) {
    TORCH_CHECK(flow.dim() == 4 && flow.size(3) == 2 && query.dim() == 2);
    TORCH_CHECK(offsets.device().is_cpu() && offsets.dim() == 2 && offsets.size(1) == 2 && offsets.size(0) > 0);
    int64_t n = flow.size(0), h = flow.size(1), w = flow.size(2), c = query.size(1), taps = offsets.size(0);
    TORCH_CHECK(heads > 0 && c > 0 && c % (heads * lanes) == 0 && query.size(0) == n * h * w);
    TORCH_CHECK(ky.sizes() == query.sizes() && vy.sizes() == ky.sizes());
    TORCH_CHECK(ky.device().is_cpu() && vy.device().is_cpu());
    query = query.contiguous();
    flow = flow.contiguous();
    offsets = offsets.contiguous();
    ky = ky.contiguous();
    vy = vy.contiguous();
    const float *q = fp(query, n * h * w * c), *xy = fp(flow, flow.numel());
    const float *kb = fp(kc, taps * c), *vb = fp(vc, taps * c);
    const int64_t* off = offsets.data_ptr<int64_t>();
    Tensor result = at::empty(query.sizes(), query.options().dtype(out_bf16 ? at::kBFloat16 : at::kFloat));
    float* out = out_bf16 ? nullptr : result.data_ptr<float>();
    BF* bf = out_bf16 ? result.data_ptr<BF>() : nullptr;
    if (ky.scalar_type() == at::kBFloat16)
        warp_attention(q, ky.data_ptr<BF>(), vy.data_ptr<BF>(), kb, vb, xy, off, n, h, w, c, heads, taps, out, bf);
    else
        warp_attention(q, ky.data_ptr<float>(), vy.data_ptr<float>(), kb, vb, xy, off, n, h, w, c, heads, taps, out, bf);
    return result;
}

// Learned scale head. Only the LR feature map, bicubic base and final RGB
// live outside the thread's working set. The hidden MLP has width 64.
Tensor scale_head_mlp_bf16(Tensor feat, Tensor iy, Tensor ix, Tensor dy, Tensor dx, double cell,
                           Tensor pos_w, Tensor pos_b, Tensor packed, Tensor b1,
                           Tensor w2, Tensor b2, Tensor up) {
    TORCH_CHECK(feat.dim() == 4 && feat.size(3) == 64 && up.dim() == 4);
    const int64_t n = feat.size(0), h = feat.size(1), w = feat.size(2);
    const int64_t oh = up.size(2), ow = up.size(3);
    TORCH_CHECK(up.size(0) == n && up.size(1) == 3);
    TORCH_CHECK(iy.device().is_cpu() && ix.device().is_cpu() && iy.numel() == oh && ix.numel() == ow);
    iy = iy.contiguous();
    ix = ix.contiguous();
    const int64_t *ys = iy.data_ptr<int64_t>(), *xs = ix.data_ptr<int64_t>();
    for (int64_t i = 0; i < oh; ++i) TORCH_CHECK(ys[i] >= 0 && ys[i] < h);
    for (int64_t i = 0; i < ow; ++i) TORCH_CHECK(xs[i] >= 0 && xs[i] < w);
    feat = feat.contiguous();
    up = up.contiguous();
    const float *src = fp(feat, feat.numel()), *base = fp(up, up.numel());
    const float *fy = fp(dy, oh), *fx = fp(dx, ow);
    const float *pw = fp(pos_w, 64 * 3), *pb = fp(pos_b, 64);
    const float *rgb = fp(w2, 3 * 64), *bias = fp(b2, 3);
    const Linear hidden(packed, b1, 64, 64);
    Tensor result = at::empty(up.sizes(), up.options());
    float* out = result.data_ptr<float>();
    alignas(64) float wx[64], wy[64], wc[64];
    for (int j = 0; j < 64; ++j) {
        wx[j] = pw[3 * j];
        wy[j] = pw[3 * j + 1];
        wc[j] = pw[3 * j + 2] * float(cell);
    }
    constexpr int block = 32;
#pragma omp parallel
    {
        alignas(64) BF a[block * 64]{};
        alignas(64) float tmp[block * 64];
#pragma omp for schedule(static)
        for (int64_t row = 0; row < n * oh; ++row) {
            int64_t image = row / oh, y = row % oh;
            const float* line = src + (image * h + ys[y]) * w * 64;
            const int64_t first = (image * 3 * oh + y) * ow;
            for (int64_t x = 0; x < ow; x += block) {
                int count = std::min<int64_t>(block, ow - x);
                for (int i = 0; i < count; ++i) {
                    const float* f = line + xs[x + i] * 64;
                    Lane vx = broadcast(fx[x + i]), vy = broadcast(fy[y]);
                    for (int j = 0; j < 64; j += lanes) {
                        Lane position = vx * load_vec(wx + j) + vy * load_vec(wy + j);
                        position += load_vec(wc + j);
                        position += load_vec(pb + j);
                        store_bf(a + i * 64 + j, rectify(load_vec(f + j) + position, 2));
                    }
                }
                hidden.run(a, tmp, (count + MR - 1) / MR * MR);
                for (int i = 0; i < count; ++i) {
                    Lane r = broadcast(0), g = broadcast(0), b = broadcast(0);
                    for (int j = 0; j < 64; j += lanes) {
                        Lane v = rectify(load_vec(tmp + i * 64 + j), 2);
                        r = madd(v, load_vec(rgb + j), r);
                        g = madd(v, load_vec(rgb + 64 + j), g);
                        b = madd(v, load_vec(rgb + 128 + j), b);
                    }
                    int64_t p = first + x + i, plane = oh * ow;
                    out[p] = base[p] + (bias[0] + reduce(r));
                    out[p + plane] = base[p + plane] + (bias[1] + reduce(g));
                    out[p + 2 * plane] = base[p + 2 * plane] + (bias[2] + reduce(b));
                }
            }
        }
    }
    return result;
}

// SetFusion's three pointwise convolutions share a K-major weight layout.
// Each step broadcasts a scalar from each token and loads two adjacent
// vectors of output channels. Bias and LeakyReLU need no extra passes.
void fusion_linear(const float* src, int m, int k, const float* weight, int n,
                   const float* bias, float* dst, bool activate) {
    constexpr int rows = lanes == 16 ? 8 : 4;
    for (int j = 0; j < n; j += 2 * lanes) {
        for (int i = 0; i < m; i += rows) {
            Lane a[rows], b[rows];
            for (int r = 0; r < rows; ++r) {
                a[r] = load_vec(bias + j);
                b[r] = load_vec(bias + j + lanes);
            }
            for (int p = 0; p < k; ++p) {
                Lane u = load_vec(weight + p * n + j);
                Lane v = load_vec(weight + p * n + j + lanes);
#pragma GCC unroll 8
                for (int r = 0; r < rows; ++r) {
                    Lane x = broadcast(src[(i + r) * k + p]);
                    a[r] = madd(u, x, a[r]);
                    b[r] = madd(v, x, b[r]);
                }
            }
            for (int r = 0; r < rows; ++r) {
                float* out = dst + (i + r) * n + j;
                save_vec(out, activate ? rectify(a[r], 3) : a[r]);
                save_vec(out + lanes, activate ? rectify(b[r], 3) : b[r]);
            }
        }
    }
}

// Normalize the token logit and each of the 16 HR logits across sources.
// The temporary logit matrix is no longer needed and holds the weights.
void fusion_softmax(float* l, int stride, int sources) {
    int columns = 17;
#if defined(__AVX512F__)
    if (sources == 2) {
        // Each lane represents one subpixel. With two sources the larger
        // logit contributes exp(0) = 1, so only the other needs evaluation.
        __m512 a = _mm512_loadu_ps(l + 1), b = _mm512_loadu_ps(l + stride + 1);
        __mmask16 a_larger = _mm512_cmp_ps_mask(a, b, _CMP_GE_OQ);
        __m512 delta = _mm512_min_ps(a, b) - _mm512_max_ps(a, b);
        // exp(-104) already rounds to zero in binary32.
        __m512 e = exp16(_mm512_max_ps(_mm512_set1_ps(-104.f), delta));
        __m512 one = _mm512_set1_ps(1.f);
        __m512 high = one / (one + e), low = e * high;
        _mm512_storeu_ps(l + 1, _mm512_mask_blend_ps(a_larger, low, high));
        _mm512_storeu_ps(l + stride + 1, _mm512_mask_blend_ps(a_larger, high, low));
        columns = 1;  // only the LR token logit remains
    }
#endif
    for (int j = 0; j < columns; ++j) {
        float mx = l[j];
        for (int s = 1; s < sources; ++s) mx = std::max(mx, l[s * stride + j]);
        float sum = 0.f;
        for (int s = 0; s < sources; ++s) {
            float& v = l[s * stride + j];
            v = std::exp(v - mx);
            sum += v;
        }
        const float inv = 1.f / sum;
        for (int s = 0; s < sources; ++s) l[s * stride + j] *= inv;
    }
}

void FusionRows::row(FusionScratch& scratch, const float* features, const float* lc, int64_t src_plane,
                     int pitch, int64_t batch, int y, int x, int count) const {
    auto& [tokens, temp, embedding, scores] = scratch;
    const int64_t plane = int64_t(hh) * ww;
    const float inv = 1.f / sources;
    int rows = (count + 7) / 8 * 8;
    int64_t offset = int64_t(y) * 4 * ww + x * 4;
    for (int s = 0; s < sources; ++s) {
        float* a = tokens.data() + s * chunk * k;
        // Gather four successive HR rows per channel directly into
        // [pixel, channel, subpixel]. Padding lanes stay zero.
        for (int ch = 0; ch <= c; ++ch) {
            const float* p = ch == c ? lc + s * src_plane :
                features + (s * c + ch) * src_plane;
            for (int i = 0; i < count; ++i) {
                float* tile = a + i * k + ch * 16;
                const float* in = p + i * 4;
                for (int r = 0; r < 4; ++r)
                    std::memcpy(tile + r * 4, in + r * pitch, 4 * sizeof(float));
                if (ch == c) {
                    for (int j = 0; j < 16; ++j) tile[j] = std::clamp(tile[j], float(lo), float(hi));
                    tile[16] = time[batch * sources + s];
                }
            }
        }
        float* emb = embedding.data() + s * chunk * e;
        fusion_linear(a, rows, k, p0, e, bias0, temp.data(), true);
        fusion_linear(temp.data(), rows, e, p1, e, bias1, emb, false);
        fusion_linear(emb, rows, e, logit_weights.data(), 32, logit_bias,
                      scores.data() + s * chunk * 32, false);
    }
    for (int i = 0; i < count; ++i) {
        float* l = scores.data() + i * 32;
        fusion_softmax(l, chunk * 32, sources);
        float* output = dst + ((batch * hh / 4 + y) * (ww / 4) + x + i) * (4 * e);
        const float* src = embedding.data() + i * e;
        for (int j = 0; j < e; j += lanes) {
            Lane mean = broadcast(0), weighted = broadcast(0), mx = load_vec(src + j);
            for (int s = 0; s < sources; ++s) {
                Lane v = load_vec(src + s * chunk * e + j);
                mean += v;
                weighted += v * broadcast(l[s * chunk * 32]);
#if defined(__AVX512F__)
                mx = _mm512_max_ps(mx, v);
#else
                mx = _mm256_max_ps(mx, v);
#endif
            }
            mean *= broadcast(inv);
            Lane var = broadcast(0);
            for (int s = 0; s < sources; ++s) {
                Lane diff = load_vec(src + s * chunk * e + j) - mean;
                var += diff * diff;
            }
            save_vec(output + j, weighted);
            save_vec(output + e + j, mean);
            save_vec(output + 2 * e + j, var * broadcast(inv));
            save_vec(output + 3 * e + j, mx);
        }
        // The RGB part of each gathered token is still local.
        for (int ch = 0; ch < 3; ++ch) {
            const float* color = tokens.data() + i * k + (rgb_start + ch) * 16;
            alignas(64) float tile[16];
            for (int j = 0; j < 16; j += lanes) {
                Lane value = broadcast(0);
                for (int s = 0; s < sources; ++s)
                    value += load_vec(color + s * chunk * k + j) * load_vec(l + s * chunk * 32 + 1 + j);
                save_vec(tile + j, value);
            }
            float* dest = rgb + (batch * 3 + ch) * plane + offset + i * 4;
            for (int r = 0; r < 4; ++r)
                std::memcpy(dest + r * ww, tile + r * 4, 4 * sizeof(float));
        }
    }
}

std::vector<Tensor> set_fusion(Tensor maps, Tensor logcov, Tensor dt, int sources,
                               Tensor w0, Tensor b0, Tensor w1, Tensor b1, Tensor wl, Tensor bl,
                               int logits, int rgb_start, double lo, double hi) {
    TORCH_CHECK(maps.dim() == 4 && maps.size(2) % 4 == 0 && maps.size(3) % 4 == 0);
    TORCH_CHECK(sources > 0 && sources <= 16 && maps.size(0) % sources == 0);
    const int64_t bn = maps.size(0), batches = bn / sources;
    const int c = maps.size(1), hh = maps.size(2), ww = maps.size(3), h = hh / 4, w = ww / 4;
    TORCH_CHECK(logits == 17);
    const int64_t plane = int64_t(hh) * ww;
    maps = maps.contiguous();
    logcov = logcov.contiguous();
    dt = dt.contiguous();
    const float *features = fp(maps, bn * c * plane), *lc = fp(logcov, bn * plane);
    FusionRows fusion(batches, sources, c, hh, ww, dt, w0, b0, w1, b1, wl, bl, rgb_start, lo, hi);
#pragma omp parallel
    {
        auto scratch = fusion.scratch();
#pragma omp for schedule(static)
        for (int64_t row = 0; row < batches * h; ++row) {
            int64_t batch = row / h, first = batch * sources;
            for (int x = 0; x < w; x += FusionRows::chunk) {
                int64_t offset = (row % h) * 4 * ww + x * 4;
                fusion.row(scratch, features + first * c * plane + offset, lc + first * plane + offset,
                           plane, ww, batch, row % h, x, std::min(w - x, FusionRows::chunk));
            }
        }
    }
    return {fusion.fused, fusion.base};
}

// FP32 tanh for offset projections. Use an odd polynomial near zero to
// avoid subtractive cancellation; outside this interval evaluate tanh via
// exp(-2*abs(x)), restoring the sign after division.
inline Lane offset_tanh(Lane x) {
#if defined(__AVX512F__)
    Lane a = _mm512_min_ps(broadcast(10.f), _mm512_abs_ps(x));
    Lane e = exp16(a * broadcast(-2.f));
    Lane v = (broadcast(1.f) - e) / (broadcast(1.f) + e);
    Lane z = a * a;
    Lane p = broadcast(62.f / 2835.f);
    p = madd(p, z, broadcast(-17.f / 315.f));
    p = madd(p, z, broadcast(2.f / 15.f));
    p = madd(p, z, broadcast(-1.f / 3.f));
    Lane small = madd(p, z * a, a);
    v = _mm512_mask_mov_ps(v, _mm512_cmp_ps_mask(a, broadcast(0.25f), _CMP_LT_OQ), small);
    return _mm512_xor_ps(v, _mm512_and_ps(x, broadcast(-0.f)));
#else
    alignas(32) float buf[lanes];
    save_vec(buf, x);
    for (float& f : buf) f = std::tanh(f);
    return load_vec(buf);
#endif
}

// Bidirectional motion inputs. Keep the encoder features in BTHWC order;
// only the two-channel geometry is planar. Use the same align_corners grid
// normalization as trajectory.sample, then clamp to the border.
struct BorderAxis {
    int lo, hi;
    float frac;
};

inline BorderAxis border_axis(float pos, int size) {
    float normalized = 2.f * pos / float(size - 1) - 1.f;
    float p = (normalized + 1.f) * (0.5f * float(size - 1));
    p = std::min(std::max(0.f, p), float(size - 1));
    int lo = int(p);
    return {lo, std::min(lo + 1, size - 1), p - lo};
}

std::vector<Tensor> motion_neighbors(Tensor features, Tensor fwd, Tensor bwd, int first, int stop) {
    TORCH_CHECK(features.dim() == 5 && features.device().is_cpu());
    const int64_t batch = features.size(0), frames = features.size(1), c = features.size(4);
    const int h = features.size(2), w = features.size(3);
    TORCH_CHECK(frames >= 2 && h >= 2 && w >= 2 && c > 0 && c % lanes == 0);
    TORCH_CHECK(first >= 0 && stop > first && stop <= frames);
    TORCH_CHECK(fwd.sizes() == at::IntArrayRef({batch, frames - 1, 2, h, w}) && bwd.sizes() == fwd.sizes());
    features = features.contiguous();
    fwd = fwd.contiguous();
    bwd = bwd.contiguous();
    const float* feat = fp(features, features.numel());
    const float* flows[2] = {fp(fwd, fwd.numel()), fp(bwd, bwd.numel())};
    const int64_t count = stop - first, plane = int64_t(h) * w;
    const auto options = features.options();
    Tensor aligned = at::empty({2,batch * count,h,w,c}, options);
    Tensor pair = at::empty({2,batch * frames,2,h,w}, options);
    Tensor next = at::empty({2,batch * count,2,h,w}, options);
    Tensor error = at::empty({2,batch * frames,1,h,w}, options);
    float *a = aligned.data_ptr<float>(), *p = pair.data_ptr<float>();
    float *n = next.data_ptr<float>(), *e = error.data_ptr<float>();
#pragma omp parallel for schedule(static)
    for (int64_t row = 0; row < 2 * batch * frames * h; ++row) {
        const int64_t image = row / h, t = image % frames, b = image / frames % batch;
        const int dir = image / (batch * frames), step = dir ? -1 : 1;
        const int y = row % h;
        const int64_t edge = t - dir, after = edge + step;
        const bool valid = edge >= 0 && edge < frames - 1;
        const bool selected = first <= t && t < stop;
        const int64_t src_frame = b * frames + (valid ? t + step : t);
        const int64_t dst_frame = (dir * batch + b) * count + t - first;
        const int64_t start = b * (frames - 1);
        const float* flow = valid ? flows[dir] + (start + edge) * 2 * plane : nullptr;
        const float* back = valid ? flows[1 - dir] + (start + edge) * 2 * plane : nullptr;
        const float* following = after >= 0 && after < frames - 1 ? flows[dir] + (start + after) * 2 * plane : nullptr;
        for (int x = 0; x < w; ++x) {
            const int64_t i = int64_t(y) * w + x;
            float fx = flow ? flow[i] : 0.f, fy = flow ? flow[plane + i] : 0.f;
            p[image * 2 * plane + i] = fx;
            p[image * 2 * plane + plane + i] = fy;
            BorderAxis u = border_axis(float(x) + fx, w), v = border_axis(float(y) + fy, h);
            const int64_t tl = int64_t(v.lo) * w + u.lo, tr = int64_t(v.lo) * w + u.hi;
            const int64_t bl = int64_t(v.hi) * w + u.lo, br = int64_t(v.hi) * w + u.hi;
            float w0 = (1 - u.frac) * (1 - v.frac), w1 = u.frac * (1 - v.frac);
            float w2 = (1 - u.frac) * v.frac, w3 = u.frac * v.frac;
            auto sample = [&](const float* f) {
                return ((f[tl] * w0 + f[tr] * w1) + f[bl] * w2) + f[br] * w3;
            };
            float dx = fx + (back ? sample(back) : 0.f);
            float dy = fy + (back ? sample(back + plane) : 0.f);
            e[image * plane + i] = std::sqrt(dx * dx + dy * dy);
            if (!selected) continue;
            n[dst_frame * 2 * plane + i] = following ? sample(following) : 0.f;
            n[dst_frame * 2 * plane + plane + i] = following ? sample(following + plane) : 0.f;
            const float* src = feat + src_frame * plane * c;
            float* dst = a + (dst_frame * plane + i) * c;
            for (int j = 0; j < c; j += lanes) {
                Lane z = load_vec(src + tl * c + j) * broadcast(w0);
                z += load_vec(src + tr * c + j) * broadcast(w1);
                z += load_vec(src + bl * c + j) * broadcast(w2);
                z += load_vec(src + br * c + j) * broadcast(w3);
                save_vec(dst + j, z);
            }
        }
    }
    return {aligned, pair, next, error};
}

// RAFT correlation lookup. The grid is a Cartesian product: compute each
// coordinate and its two interpolation weights once per axis and level.
struct CorrAxis {
    int lo, hi;
    float a, b;
};

inline CorrAxis corr_axis(float position, int length) {
    if (length == 1) return {0, 0, 1.f, 0.f};
    // Preserve the FP32 align_corners normalization used in grid_sample.
    float grid = 2.f * position / float(length - 1) - 1.f;
    float p = (grid + 1.f) * (0.5f * float(length - 1));
    if (!(p > -1.f && p < length)) return {0, 0, 0.f, 0.f};
    int i = std::floor(p);
    return {std::max(i, 0), std::min(i + 1, length - 1),
            i >= 0 ? float(i + 1) - p : 0.f, i + 1 < length ? p - float(i) : 0.f};
}

Tensor corr_lookup(std::vector<Tensor> pyramid, Tensor coords, int radius) {
    TORCH_CHECK(coords.dim() == 4 && coords.size(1) == 2 && !pyramid.empty());
    TORCH_CHECK(radius >= 0 && radius <= 1024);
    int64_t n = coords.size(0), h = coords.size(2), w = coords.size(3), plane = h * w;
    struct Level { const float* data; int height, width; };
    std::vector<Level> levels;
    for (auto& volume : pyramid) {
        TORCH_CHECK(volume.dim() == 4 && volume.size(0) == n * plane && volume.size(1) == 1);
        TORCH_CHECK(volume.size(2) > 0 && volume.size(3) > 0);
        volume = volume.contiguous();
        levels.push_back({fp(volume, volume.numel()), int(volume.size(2)), int(volume.size(3))});
    }
    coords = coords.contiguous();
    const float* xy = fp(coords, coords.numel());
    int side = radius * 2 + 1;
    int64_t channels = int64_t(levels.size()) * side * side;
    Tensor result = at::empty({n,h,w,channels}, coords.options());
    float* out = result.data_ptr<float>();
#pragma omp parallel
    {
        std::vector<CorrAxis> rows(side);
#pragma omp for schedule(static)
        for (int64_t i = 0; i < n * plane; ++i) {
            const float* p = xy + i + (i / plane) * plane;
            float cx = p[0], cy = p[plane];
            float* dst = out + i * channels;
            for (const auto& level : levels) {
                int width = level.width;
                const float* src = level.data + i * level.height * width;
                for (int y = 0; y < side; ++y)
                    rows[y] = corr_axis(cy + float(y - radius), level.height);
                // torchvision's delta grid is dx-major, not dy-major.
                for (int x = 0; x < side; ++x) {
                    auto col = corr_axis(cx + float(x - radius), width);
                    for (int y = 0; y < side; ++y) {
                        auto row = rows[y];
                        const float* top = src + row.lo * width;
                        const float* bottom = src + row.hi * width;
                        float s = col.a * row.a * top[col.lo] + col.b * row.a * top[col.hi];
                        s += col.a * row.b * bottom[col.lo];
                        s += col.b * row.b * bottom[col.hi];
                        *dst++ = s;
                    }
                }
                cx *= 0.5f;
                cy *= 0.5f;
            }
        }
    }
    return result;
}

// RAFT's 1x5 and 5x1 ConvGRU projections. Pack a whole row (or column)
// once, including two zeros on either end. Consecutive rows of the GEMM's
// left operand overlap by four taps, so no im2col expansion is needed.
Tensor separable_conv(std::vector<Tensor>& inputs, Tensor weight, Optional bias,
                      int kh, int kw, int oc, Optional residual) {
    TORCH_CHECK((kh == 1 && kw == 5) || (kh == 5 && kw == 1));
    TORCH_CHECK(oc > 0 && oc % 32 == 0);
    const int64_t n = inputs.front().size(0), h = inputs.front().size(2), w = inputs.front().size(3);
    const bool vertical = kh == 5;
    const int64_t lines = vertical ? w : h, len = vertical ? h : w, step = vertical ? w : 1;
    struct Part { const float* src; int channels, offset; };
    std::vector<Part> parts;
    int ic = 0;
    for (auto& x : inputs) {
        TORCH_CHECK(x.dim() == 4 && x.size(0) == n && x.size(2) == h && x.size(3) == w);
        int channels = x.size(1);
        x = x.permute({0,2,3,1}).contiguous();
        parts.push_back({fp(x, x.numel()), channels, ic});
        ic += channels;
    }
    TORCH_CHECK(ic > 0 && ic % 2 == 0);
    const Linear linear(weight, bias, 5 * ic, oc);
    if (residual) residual = residual->contiguous();
    const float* ctx = residual ? fp(*residual, n * h * w * oc) : nullptr;
    const int rows = (len + MR - 1) / MR * MR;
    Tensor y = at::empty({n,h,w,oc}, inputs.front().options());
    float* out = y.data_ptr<float>();
#pragma omp parallel
    {
        std::vector<BF> strip((rows + 4) * ic);
        std::vector<float> tmp(rows * oc);
#pragma omp for schedule(static)
        for (int64_t i = 0; i < n * lines; ++i) {
            const int64_t base = i / lines * h * w + i % lines * (vertical ? 1 : w);
            for (const auto& p : parts) {
                const int c = p.channels;
                for (int r = 0; r < len; ++r) {
                    const float* src = p.src + (base + r * step) * c;
                    BF* a = strip.data() + (r + 2) * ic + p.offset;
                    int whole = c / 16 * 16;
                    if (whole) convert(src, a, whole);
                    for (int j = whole; j < c; ++j) a[j] = src[j];
                }
            }
            gemm(strip.data(), linear.weight, tmp.data(), rows, oc, 5 * ic, ic, linear.bias);
            for (int r = 0; r < len; ++r) {
                int64_t offset = (base + r * step) * oc;
                for (int j = 0; j < oc; j += lanes) {
                    Lane v = load_vec(tmp.data() + r * oc + j);
                    if (ctx) v += load_vec(ctx + offset + j);
                    save_vec(out + offset + j, v);
                }
            }
        }
    }
    return y;
}

inline Lane sigmoid_vec(Lane x) {
#if defined(__AVX512F__)
    return broadcast(1.f) / (broadcast(1.f) + exp16(broadcast(0.f) - x));
#else
    alignas(32) float buf[lanes];
    save_vec(buf, x);
    for (float& f : buf) f = 1.f / (1.f + std::exp(-f));
    return load_vec(buf);
#endif
}

// Gates are channels-last [z channels, r channels] for each pixel.
std::vector<Tensor> gru_gates(Tensor zr, Tensor h) {
    TORCH_CHECK(h.dim() == 4 && h.size(1) > 0 && h.size(1) % lanes == 0 && zr.dim() == 4);
    const int c = h.size(1);
    TORCH_CHECK(zr.sizes() == at::IntArrayRef({h.size(0), 2*c, h.size(2), h.size(3)}));
    zr = zr.contiguous(at::MemoryFormat::ChannelsLast);
    h = h.contiguous(at::MemoryFormat::ChannelsLast);
    const float *gate = fp(zr.permute({0,2,3,1}), zr.numel()), *state = fp(h.permute({0,2,3,1}), h.numel());
    Tensor z = at::empty_like(h), rh = at::empty_like(h);
    float *zp = z.data_ptr<float>(), *rp = rh.data_ptr<float>();
    const int64_t m = h.numel() / c;
#pragma omp parallel for schedule(static)
    for (int64_t i = 0; i < m; ++i) {
        for (int j = 0; j < c; j += lanes) {
            int64_t pos = i * c + j;
            save_vec(zp + pos, sigmoid_vec(load_vec(gate + 2 * i * c + j)));
            save_vec(rp + pos, sigmoid_vec(load_vec(gate + 2 * i * c + c + j)) * load_vec(state + pos));
        }
    }
    return {z, rh};
}

Tensor gru_update(Tensor q, Tensor z, Tensor h) {
    TORCH_CHECK(h.dim() == 4 && h.size(1) % lanes == 0 && q.sizes() == h.sizes() && z.sizes() == h.sizes());
    q = q.permute({0,2,3,1}).contiguous();
    z = z.permute({0,2,3,1}).contiguous();
    h = h.permute({0,2,3,1}).contiguous();
    int64_t size = h.numel();
    const float *qp = fp(q, size), *zp = fp(z, size), *state = fp(h, size);
    Tensor y = at::empty(h.sizes(), h.options());
    float* out = y.data_ptr<float>();
#pragma omp parallel for schedule(static)
    for (int64_t j = 0; j < size; j += lanes) {
        Lane weight = load_vec(zp + j);
        save_vec(out + j, (broadcast(1.f) - weight) * load_vec(state + j) + weight * offset_tanh(load_vec(qp + j)));
    }
    return y.permute({0,3,1,2});
}

// GDA's input and output pointwise projections. Assemble the feature,
// aligned feature and two-channel flow operands in the BF16 panel only.
Tensor conv2d_bf16_multi(std::vector<Tensor> inputs, Tensor weight, Optional bias,
                         int kh, int kw, int oc, Optional scale, Optional shift,
                         Optional residual, int act, bool padded) {
    TORCH_CHECK(!inputs.empty() && inputs.front().dim() == 4);
    if (kh == 5 || kw == 5) {
        TORCH_CHECK(!scale && !shift && !act && !padded);
        return separable_conv(inputs, weight, bias, kh, kw, oc, residual);
    }
    TORCH_CHECK(kh == 1 && kw == 1);
    TORCH_CHECK(oc > 0 && oc % 32 == 0 && !padded && !scale && !shift && !residual);
    TORCH_CHECK(act == 0 || act == 2 || act == 3 || act == 4);
    const int64_t n = inputs.front().size(0), h = inputs.front().size(2), w = inputs.front().size(3);
    struct Part {
        const float* f;
        const BF* bf;
        int width, offset;
    };
    std::vector<Part> parts;
    int k = 0;
    for (auto& x : inputs) {
        TORCH_CHECK(x.device().is_cpu() && x.dim() == 4 && x.size(0) == n && x.size(2) == h && x.size(3) == w);
        int c = x.size(1);
        x = x.permute({0,2,3,1}).contiguous();
        bool bf = x.scalar_type() == at::kBFloat16;
        parts.push_back({bf ? nullptr : x.data_ptr<float>(), bf ? x.data_ptr<BF>() : nullptr, c, k});
        k += c;
    }
    TORCH_CHECK(k > 0 && k % 2 == 0);
    const Linear linear(weight, bias, k, oc);
    Tensor y = at::empty({n,h,w,oc}, inputs.front().options().dtype(at::kFloat));
    float* out = y.data_ptr<float>();
    const int64_t pixels = n * h * w;
    constexpr int block = 32;
#pragma omp parallel
    {
        std::vector<BF> a(block * k);
        alignas(64) float tmp[block * 32];
#pragma omp for schedule(static)
        for (int64_t i = 0; i < pixels; i += block) {
            int rows = std::min<int64_t>(block, pixels - i);
            for (const auto& part : parts) {
                int c = part.width;
                for (int r = 0; r < rows; ++r) {
                    BF* dst = a.data() + r * k + part.offset;
                    if (part.bf) {
                        std::copy_n(part.bf + (i + r) * c, c, dst);
                    } else {
                        const float* src = part.f + (i + r) * c;
                        int whole = c / 16 * 16;
                        if (whole) convert(src, dst, whole);
                        for (int j = whole; j < c; ++j) dst[j] = src[j];
                    }
                }
            }
            // A panel of results stays in L1 until the activation store.
            for (int j = 0; j < oc; j += 32) {
                gemm(a.data(), linear.weight + j * k, tmp, (rows + MR - 1) / MR * MR,
                     32, k, k, linear.bias ? linear.bias + j : nullptr);
                for (int r = 0; r < rows; ++r) {
                    for (int l = 0; l < 32; l += lanes) {
                        Lane v = load_vec(tmp + r * 32 + l);
                        save_vec(out + (i + r) * oc + j + l, act == 4 ? offset_tanh(v) : rectify(v, act));
                    }
                }
            }
        }
    }
    return y;
}

Tensor conv2d_bf16(Tensor x, Tensor weight, Optional bias, int kh, int kw, int oc,
                   Optional scale, Optional shift, Optional residual, int act) {
    return conv2d_bf16_multi({x}, weight, bias, kh, kw, oc, scale, shift, residual, act, false);
}

inline void norm_row(const Norm& ln, const float* p, const float* r, float* d, int64_t c) {
#if defined(__AVX512F__)
    if (c == 128) {
        ln.row128(p, d, r);
        return;
    }
#endif
    int64_t j = 0;
    Lane sum = broadcast(0.f);
    for (; j + lanes <= c; j += lanes) sum += load_vec(p + j);
    float mean = reduce(sum);
    for (; j < c; ++j) mean += p[j];
    mean /= c;
    Lane ss = broadcast(0.f);
    for (j = 0; j + lanes <= c; j += lanes) {
        Lane v = load_vec(p + j) - broadcast(mean);
        ss = madd(v, v, ss);
    }
    float variance = reduce(ss);
    for (; j < c; ++j) variance += (p[j] - mean) * (p[j] - mean);
    float inv = 1.f / std::sqrt(variance / c + ln.eps);
    for (j = 0; j + lanes <= c; j += lanes) {
        Lane v = (load_vec(p + j) - broadcast(mean)) * broadcast(inv);
        Lane z = madd(v, load_vec(ln.weight + j), load_vec(ln.bias + j));
        if (r) z += load_vec(r + j);
        save_vec(d + j, z);
    }
    for (; j < c; ++j)
        d[j] = (p[j] - mean) * inv * ln.weight[j] + ln.bias[j] + (r ? r[j] : 0.f);
}

// Released RVRT stages: pairs of unshifted and shifted layers. The group
// skip lives in state throughout each pair. Only the first layer's result
// needs another grid. After the barrier each shifted window owns its skip
// rows exclusively, so the next group can reuse state in place.
Tensor swin_stage(Tensor x, int wd, Tensor masks, const std::vector<Tensor>& params,
                  double eps, Optional post) {
    constexpr int c = 128, hidden = 256;
    TORCH_CHECK(x.dim() == 5 && x.size(4) == c && (wd == 1 || wd == 2));
    TORCH_CHECK(x.size(1) > 0 && (wd == 1 || x.size(1) == wd) && x.size(2) > 8 && x.size(3) > 8);
    TORCH_CHECK(params.size() >= 32 && (params.size() - 4) % 28 == 0);
    const int n = wd * 64;
    const int64_t h = x.size(2), w = x.size(3), nh = (h + 7) / 8, nw = (w + 7) / 8;
    const int64_t windows = x.size(0) * (x.size(1) / wd) * nh * nw;
    const float* mask = fp(masks, 8 * n * n);
    x = x.contiguous();
    if (post) post = post->contiguous();
    const float* input = fp(x, x.numel());
    const float* after = post ? fp(*post, x.numel()) : nullptr;
    auto norm = [&](size_t i) { return Norm{fp(params[i], c), fp(params[i + 1], c), float(eps)}; };
    const Norm first = norm(0), last = norm(2);
    struct Layer {
        Norm ln1, ln2;
        Linear qkv, proj, fc1, fc2;
        const float* table;
    };
    std::vector<Layer> layers;
    std::vector<Linear> projections;
    for (size_t i = 4; i < params.size(); i += 28) {
        for (size_t j : {i, i + 13}) {
            layers.push_back({norm(j), norm(j + 2),
                              Linear(params[j + 4], params[j + 5], c, 3 * c),
                              Linear(params[j + 6], params[j + 7], c, c),
                              Linear(params[j + 8], params[j + 9], c, hidden),
                              Linear(params[j + 10], params[j + 11], hidden, c),
                              fp(params[j + 12], 4 * n * n)});
        }
        projections.emplace_back(params[i + 26], params[i + 27], c, c);
    }
    Tensor output = at::empty(x.sizes(), x.options()), intermediate = at::empty(x.sizes(), x.options());
    float *state = output.data_ptr<float>(), *middle = intermediate.data_ptr<float>();
#pragma omp parallel
    {
        SwinWindow tile(n, c, hidden);
        const int64_t workers = omp_get_num_threads(), tid = omp_get_thread_num();
        const int64_t start = windows * tid / workers, end = windows * (tid + 1) / workers;
        const int64_t stripe = wd == 2 ? 4 : 1;
        for (size_t l = 0; l < layers.size(); ++l) {
            const Layer& layer = layers[l];
            const bool shifted = l % 2;
            const int shift = shifted ? 4 : 0;
            const float* src = shifted ? middle : state;
            // Reverse traversal locally after a shift so the first reads
            // include some windows that were just written by this worker.
            if (l) {
#pragma omp barrier
            }
            for (int64_t k = start; k < end; ++k) {
                const int64_t win = shifted && wd == 2 ? end - 1 - (k - start) : k;
                const int64_t clip = win / (nw * nh), local = win % (nw * nh);
                const int64_t base = local / (nw * stripe) * stripe;
                const int64_t count = std::min(nh - base, stripe);
                const int64_t wx = (local - base * nw) / count, wy = base + (local - base * nw) % count;
                const int cls = 4 * (clip % (x.size(1) / wd) + 1 == x.size(1) / wd)
                              + 2 * (wy + 1 == nh) + (wx + 1 == nw);
                for (int i = 0; i < n; ++i) {
                    int64_t px = wx * 8 + i % 8 + shift, py = wy * 8 + i / 8 % 8 + shift;
                    if (px >= nw * 8) px -= nw * 8;
                    if (py >= nh * 8) py -= nh * 8;
                    BF* row = tile.a.data() + i * c;
                    if (px >= w || py >= h) {
                        tile.rows[i] = -1;
                        std::fill_n(row, c, BF(0.f));
                    } else {
                        const int64_t pos = (((clip * wd + i / 64) * h + py) * w + px) * c;
                        tile.rows[i] = pos;
                        if (!l) norm_row(first, input + pos, nullptr, state + pos, c);
                        layer.ln1.apply(src + pos, row, c);
                    }
                }
                tile.run(src, n, c, hidden, layer.qkv, layer.table,
                         shifted ? mask + cls * n * n : nullptr, layer.proj, layer.ln2, layer.fc1, layer.fc2);
                float* y = tile.tmp.data();
                if (!shifted) {
                    for (int i = 0; i < n; ++i) {
                        if (tile.rows[i] < 0) continue;
                        float* dst = middle + tile.rows[i];
                        for (int j = 0; j < c; ++j) dst[j] = y[i * c + j] + tile.skip[i * c + j];
                    }
                    continue;
                }
                // The second layer's MLP result never leaves the window.
                for (int j = 0; j < n * c; ++j) y[j] += tile.skip[j];
                convert(y, tile.a.data(), n * c);
                projections[l / 2].run(tile.a.data(), y, n);
                for (int i = 0; i < n; ++i) {
                    int64_t pos = tile.rows[i];
                    if (pos < 0) continue;
                    float* row = y + i * c;
                    for (int j = 0; j < c; ++j) row[j] += state[pos + j];
                    if (l + 1 == layers.size()) {
                        norm_row(last, row, after ? after + pos : nullptr, state + pos, c);
                    } else {
                        std::copy_n(row, c, state + pos);
                    }
                }
            }
        }
    }
    return output;
}

// Last RSTB of a stage: the FP32 sum of the group's projection and its
// skip is consumed immediately by the stage's output normalization. The
// separate propagation residual, when present, is added after the norm.
Tensor rstb_output(Tensor x, Tensor packed, Optional bias, Tensor skip,
                   Tensor weight, Tensor shift, double eps, Optional post) {
    TORCH_CHECK(x.dim() == 2 && x.size(1) == 128 && x.sizes() == skip.sizes());
    constexpr int c = 128, block = 32;
    const int64_t m = x.size(0);
    const Linear linear(packed, bias, c, c);
    const Norm ln{fp(weight, c), fp(shift, c), float(eps)};
    x = x.contiguous();
    skip = skip.contiguous();
    if (post) post = post->contiguous();
    const float *src = fp(x, m * c), *res = fp(skip, m * c);
    const float* after = post ? fp(*post, m * c) : nullptr;
    Tensor out = at::empty(x.sizes(), x.options());
    float* dst = out.data_ptr<float>();
#pragma omp parallel
    {
        alignas(64) BF a[block * c]{};
        alignas(64) float y[block * c];
#pragma omp for schedule(static)
        for (int64_t i = 0; i < m; i += block) {
            int count = std::min<int64_t>(block, m - i);
            convert(src + i * c, a, count * c);
            linear.run(a, y, (count + MR - 1) / MR * MR);
            for (int j = 0; j < count * c; ++j) y[j] += res[i * c + j];
            for (int j = 0; j < count; ++j) {
                const int64_t pos = (i + j) * c;
                norm_row(ln, y + j * c, after ? after + pos : nullptr, dst + pos, c);
            }
        }
    }
    return out;
}

// Stage input/output LayerNorm. Each row has independent FP32 statistics;
// add the propagation skip as part of the output store when present.
Tensor layer_norm_f32(Tensor x, Tensor weight, Tensor bias, double eps, Optional residual) {
    TORCH_CHECK(x.dim() == 2 && x.size(1) > 0 && x.size(1) % 4 == 0);
    const int64_t m = x.size(0), c = x.size(1);
    x = x.contiguous();
    if (residual) residual = residual->contiguous();
    const Norm ln{fp(weight, c), fp(bias, c), float(eps)};
    const float* in = fp(x, m * c);
    const float* skip = residual ? fp(*residual, m * c) : nullptr;
    Tensor y = at::empty(x.sizes(), x.options());
    float* dst = y.data_ptr<float>();
#pragma omp parallel for schedule(static)
    for (int64_t i = 0; i < m; ++i) {
        const float* p = in + i * c;
        const float* r = skip ? skip + i * c : nullptr;
        float* d = dst + i * c;
        norm_row(ln, p, r, d, c);
    }
    return y;
}

// PyTorch CPU storage pool for inference. Large activations otherwise fall
// back to mmap/munmap at each layer. As with torch.empty, all returned memory
// is uninitialized. Never retain Tensor objects or depend on previous contents.
class StoragePool final : public c10::Allocator {
    static constexpr size_t minimum = size_t(1) << 20;
    struct Block {
        size_t bytes;
        void* next;
    };
    std::mutex mutex;
    std::unordered_map<void*, Block> blocks;
    std::map<size_t, void*> heads;
    size_t cached = 0, limit = 0;

    // Eight size classes per power of two, as on Grace.
    static size_t rounded(size_t bytes) {
        const size_t step = size_t(1) << (60 - __builtin_clzll(bytes));
        TORCH_CHECK(bytes <= SIZE_MAX - (step - 1), "oversized CPU allocation");
        return (bytes + step - 1) & ~(step - 1);
    }

    // The free lists are linked via metadata, not the memory being recycled.
    // The deleter never needs to allocate, even when called during teardown.
    static void release(void* p) {
        if (!p) return;
        auto& pool = instance();
        {
            std::lock_guard<std::mutex> lock(pool.mutex);
            auto it = pool.blocks.find(p);
            if (it != pool.blocks.end()) {
                auto& block = it->second;
                if (block.bytes <= pool.limit - pool.cached) {
                    void*& head = pool.heads.at(block.bytes);
                    block.next = head;
                    head = p;
                    pool.cached += block.bytes;
                    return;
                }
                pool.blocks.erase(it);
            }
        }
        c10::free_cpu(p);
    }

    void* acquire(size_t bytes) {
        if (bytes < minimum) return c10::alloc_cpu(bytes);
        size_t size = rounded(bytes);
        {
            std::lock_guard<std::mutex> lock(mutex);
            // Best fit across adjacent classes: differently sized windows
            // can share storage, but do not pin huge blocks for tiny requests.
            for (auto it = heads.lower_bound(size); it != heads.end() && it->first / 2 <= size; ++it) {
                if (void* p = it->second) {
                    it->second = blocks.at(p).next;
                    cached -= it->first;
                    return p;
                }
            }
        }
        void* p = c10::alloc_cpu(size);
#if defined(MADV_HUGEPAGE)
        // Hint only for whole 2 MiB regions internal to this allocation.
        constexpr uintptr_t mask = (uintptr_t(2) << 20) - 1;
        const uintptr_t start = reinterpret_cast<uintptr_t>(p);
        const uintptr_t low = (start + mask) & ~mask, high = (start + size) & ~mask;
        if (high > low) madvise(reinterpret_cast<void*>(low), high - low, MADV_HUGEPAGE);
#endif
        try {
            std::lock_guard<std::mutex> lock(mutex);
            heads.try_emplace(size, nullptr);
            blocks.emplace(p, Block{size, nullptr});
        } catch (...) {
            c10::free_cpu(p);
            throw;
        }
        return p;
    }

 public:
    static StoragePool& instance() {
        // Storage may outlive the module. The allocator has process lifetime.
        static auto* pool = new StoragePool;
        return *pool;
    }

    c10::DataPtr allocate(size_t bytes) override {
        void* p = acquire(bytes);
        return {p, p, &release, c10::Device(c10::DeviceType::CPU)};
    }
    c10::DeleterFnPtr raw_deleter() const override { return &release; }
    void copy_data(void* dst, const void* src, size_t bytes) const override {
        default_copy_data(dst, src, bytes);
    }

    std::vector<int64_t> configure(size_t cap) {
        std::lock_guard<std::mutex> lock(mutex);
        limit = cap;
        for (auto& [size, head] : heads) {
            while (cached > limit && head) {
                void* p = head;
                head = blocks.at(p).next;
                blocks.erase(p);
                cached -= size;
                c10::free_cpu(p);
            }
        }
        return {int64_t(cached), int64_t(blocks.size()), int64_t(limit)};
    }
};

std::vector<int64_t> install_caching_allocator(int64_t cap) {
    auto& pool = StoragePool::instance();
    static std::once_flag installed;
    std::call_once(installed, [&] {
        // Respect any custom allocator already selected by the application.
        if (c10::GetCPUAllocator() == c10::GetDefaultCPUAllocator())
            c10::SetCPUAllocator(&pool, 1);
    });
    return pool.configure(std::max<int64_t>(0, cap));
}
} // namespace

PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {
    m.def("corr_lookup", &corr_lookup, pybind11::call_guard<pybind11::gil_scoped_release>());
    m.def("gru_gates", &gru_gates, pybind11::call_guard<pybind11::gil_scoped_release>());
    m.def("gru_update", &gru_update, pybind11::call_guard<pybind11::gil_scoped_release>());
    m.def("conv2d_bf16", &conv2d_bf16, pybind11::call_guard<pybind11::gil_scoped_release>());
    m.def("conv2d_bf16_multi", &conv2d_bf16_multi, pybind11::call_guard<pybind11::gil_scoped_release>());
    m.def("install_caching_allocator", &install_caching_allocator);
    m.def("set_fusion", &set_fusion, pybind11::call_guard<pybind11::gil_scoped_release>());
    m.def("scale_head_mlp_bf16", &scale_head_mlp_bf16, pybind11::call_guard<pybind11::gil_scoped_release>());
    m.def("implicit_warp_attn", &implicit_warp_attn, pybind11::call_guard<pybind11::gil_scoped_release>());
    m.def("iart_frac_encoding", &iart_frac_encoding, pybind11::call_guard<pybind11::gil_scoped_release>());
    m.def("linear_bf16_cat", &linear_bf16_cat, pybind11::call_guard<pybind11::gil_scoped_release>());
    m.def("winograd_conv3x3", &winograd_conv3x3, pybind11::call_guard<pybind11::gil_scoped_release>());
    m.def("motion_neighbors", &motion_neighbors, pybind11::call_guard<pybind11::gil_scoped_release>());
    m.def("rvrt_clip_conv", &rvrt_clip_conv, pybind11::call_guard<pybind11::gil_scoped_release>());
    m.def("winograd_conv3x3_multi", &winograd_conv3x3_multi, pybind11::call_guard<pybind11::gil_scoped_release>());
    m.def("source_fusion", &source_fusion, pybind11::call_guard<pybind11::gil_scoped_release>());
    m.def("splat_fwd", &splat_fwd, pybind11::call_guard<pybind11::gil_scoped_release>());
    m.def("deform_attn_nhwc", &deform_attn_nhwc, pybind11::call_guard<pybind11::gil_scoped_release>());
    m.def("projected_deform_attn", &projected_deform_attn, pybind11::call_guard<pybind11::gil_scoped_release>());
    m.def("deform_attn_flow_nhwc", &deform, pybind11::call_guard<pybind11::gil_scoped_release>());
    m.def("rstb_output", &rstb_output, pybind11::call_guard<pybind11::gil_scoped_release>());
    m.def("layer_norm_f32", &layer_norm_f32, pybind11::call_guard<pybind11::gil_scoped_release>());
    m.def("linear_bf16", &linear_bf16, pybind11::call_guard<pybind11::gil_scoped_release>());
    m.def("mlp_bf16", &mlp_bf16, pybind11::call_guard<pybind11::gil_scoped_release>());
    m.def("swin_stage", &swin_stage, pybind11::call_guard<pybind11::gil_scoped_release>());
    m.def("stl_fused", &stl_fused, pybind11::call_guard<pybind11::gil_scoped_release>());
}
