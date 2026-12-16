// CPU kernels of ObsSplat (FP32, OpenMP via ATen's thread pool, NEON on AArch64).
//
// deform_attn_nhwc: RVRT's guided deformable attention on channels-last tensors; the PyTorch
// reference is obssplat.models.encoders.rvrt.deform_attn.deform_attn_reference.
// gelu_tanh: GELU with the tanh approximation, 0.5·x·(1 + tanh(u)) computed as x / (1 + exp(−2u))
// (the same function); reference torch.nn.functional.gelu(x, approximate="tanh").
// scale_head_mlp: the learned scale head's per-output-pixel MLP fused with its gather and the
// bicubic base; reference obssplat.cpu.ops.scale_head_mlp_reference.
// splat_fwd: normalised Gaussian splat (bilinear scatter, separable blur, normalisation) per
// batch item; reference obssplat.models.splat.reference.splat.
// conv2d_bf16: k × k (k = 1, 3), stride 1, "same" convolution with BF16 operands (round to nearest
// even) and FP32 accumulation (BFMMLA); reference obssplat.cpu.ops.conv2d_bf16_reference.

#include <torch/extension.h>

#include <ATen/Parallel.h>

#include <c10/core/CPUAllocator.h>
#include <c10/core/impl/alloc_cpu.h>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <mutex>
#include <unordered_map>
#include <vector>

#if defined(__ARM_NEON)
#include <arm_neon.h>
#endif
#if defined(__ARM_FEATURE_SVE)
#include <arm_sve.h>
#endif

namespace {

// A D-channel FP32 vector in registers (D a multiple of 4).
template <int D>
struct Vec {
  static constexpr int R = D / 4;
#if defined(__ARM_NEON)
  float32x4_t r[R];
  inline void zero() {
    for (int i = 0; i < R; ++i) r[i] = vdupq_n_f32(0.f);
  }
  inline void load(const float* p) {
    for (int i = 0; i < R; ++i) r[i] = vld1q_f32(p + 4 * i);
  }
  inline void load_scaled(const float* p, float s) {
    for (int i = 0; i < R; ++i) r[i] = vmulq_n_f32(vld1q_f32(p + 4 * i), s);
  }
  inline void fma(const float* p, float w) {  // this += w * p
    for (int i = 0; i < R; ++i) r[i] = vfmaq_n_f32(r[i], vld1q_f32(p + 4 * i), w);
  }
  inline void fma(const Vec& v, float w) {
    for (int i = 0; i < R; ++i) r[i] = vfmaq_n_f32(r[i], v.r[i], w);
  }
  inline float dot(const Vec& v) const {
    float32x4_t acc = vmulq_f32(r[0], v.r[0]);
    for (int i = 1; i < R; ++i) acc = vfmaq_f32(acc, r[i], v.r[i]);
    return vaddvq_f32(acc);
  }
  inline void store(float* p) const {
    for (int i = 0; i < R; ++i) vst1q_f32(p + 4 * i, r[i]);
  }
#if defined(__ARM_FEATURE_BF16_VECTOR_ARITHMETIC)
  // BF16 sources: each value converted exactly to FP32 on load, then the FP32 arithmetic above
  inline void load_scaled(const bfloat16_t* p, float s) {
    for (int i = 0; i < R; ++i) r[i] = vmulq_n_f32(vcvt_f32_bf16(vld1_bf16(p + 4 * i)), s);
  }
  inline void store(bfloat16_t* p) const {  // rounded to BF16 (round to nearest even)
    for (int i = 0; i < R; ++i) vst1_bf16(p + 4 * i, vcvt_bf16_f32(r[i]));
  }
  inline void fma(const bfloat16_t* p, float w) {
    for (int i = 0; i + 1 < R; i += 2) {
      const bfloat16x8_t b = vld1q_bf16(p + 4 * i);
      r[i] = vfmaq_n_f32(r[i], vcvtq_low_f32_bf16(b), w);
      r[i + 1] = vfmaq_n_f32(r[i + 1], vcvtq_high_f32_bf16(b), w);
    }
    if (R % 2) r[R - 1] = vfmaq_n_f32(r[R - 1], vcvt_f32_bf16(vld1_bf16(p + 4 * (R - 1))), w);
  }
#endif
#else
  float r[D];
  inline void zero() {
    for (int i = 0; i < D; ++i) r[i] = 0.f;
  }
  inline void load(const float* p) {
    for (int i = 0; i < D; ++i) r[i] = p[i];
  }
  inline void load_scaled(const float* p, float s) {
    for (int i = 0; i < D; ++i) r[i] = p[i] * s;
  }
  inline void fma(const float* p, float w) {
    for (int i = 0; i < D; ++i) r[i] += w * p[i];
  }
  inline void fma(const Vec& v, float w) {
    for (int i = 0; i < D; ++i) r[i] += w * v.r[i];
  }
  inline float dot(const Vec& v) const {
    float acc = 0.f;
    for (int i = 0; i < D; ++i) acc += r[i] * v.r[i];
    return acc;
  }
  inline void store(float* p) const {
    for (int i = 0; i < D; ++i) p[i] = r[i];
  }
#endif
};

#if defined(__ARM_NEON)
inline float32x4_t exp_f32x4(float32x4_t x);
#endif

alignas(64) constexpr float kZeroRow[64] = {};  // the channels of a sample corner outside the map
alignas(64) constexpr uint16_t kZeroRowU16[64] = {};  // the same in BF16 (all bits zero)
template <typename T>
inline const T* zero_row() {
  return reinterpret_cast<const T*>(sizeof(T) == 4 ? static_cast<const void*>(kZeroRow)
                                                   : static_cast<const void*>(kZeroRowU16));
}

// The four corners of a bilinear sample of the [H, W, stride] map `base` at pixel position (py, px) (zero
// padding, as bilinear): pointers (kZeroRow where outside) and weights; sample = Σ_i w[i] · p[i] in order.
template <typename T>
inline void bilinear_corners(const T* base, int64_t H, int64_t W, int64_t stride, float py, float px,
                             const T** p, float* w) {
  const T* kZero = zero_row<T>();
  if (!(px > -1.f && px < static_cast<float>(W) && py > -1.f && py < static_cast<float>(H))) {
    for (int i = 0; i < 4; ++i) {
      p[i] = kZero;
      w[i] = 0.f;
    }
    return;
  }
  const float x0f = std::floor(px), y0f = std::floor(py);
  const int64_t x0 = static_cast<int64_t>(x0f), y0 = static_cast<int64_t>(y0f);
  const float tx = px - x0f, ty = py - y0f;
  const float ex = 1.f - tx, ey = 1.f - ty;
  const bool xa = x0 >= 0, xb = x0 + 1 < W, ya = y0 >= 0, yb = y0 + 1 < H;
  p[0] = ya && xa ? base + (y0 * W + x0) * stride : kZero;
  p[1] = ya && xb ? base + (y0 * W + x0 + 1) * stride : kZero;
  p[2] = yb && xa ? base + ((y0 + 1) * W + x0) * stride : kZero;
  p[3] = yb && xb ? base + ((y0 + 1) * W + x0 + 1) * stride : kZero;
  w[0] = ey * ex;
  w[1] = ey * tx;
  w[2] = ty * ex;
  w[3] = ty * tx;
}

// `flow` (optional, [N, H, W, clip, 2] (x, y)): the offsets are residue · off + flow of their clip block
// (`off` = tanh of the raw offsets), formed here instead of in memory; `means` (optional, [N, H, W, clip,
// 2] (x, y)) receives the mean offset of every clip block.
// `vsep` (optional): the values in their own tensor (then `kv` holds the keys only, C channels each).
template <int D, typename T = float, typename TO = float>
void deform_attn_impl(const T* q, const T* kv, const float* off, TO* out, int64_t N, int64_t H,
                      int64_t W, int64_t heads, int64_t groups, int64_t clip, int64_t kh, int64_t kw,
                      const float* flow = nullptr, float residue = 1.f, float* means = nullptr,
                      const T* vsep = nullptr) {
  const int64_t C = heads * D;            // query / output channels
  const int64_t C2 = vsep ? C : 2 * C;  // channels per position of the key (and value) frames
  const int64_t K = kh * kw;
  const int64_t OC = clip * groups * K * 2;
  const int64_t S = clip * K;  // samples per head
  const int64_t frame_size = H * W * C2;
  const float scale = 1.f / std::sqrt(static_cast<float>(D));
  const int64_t value_group0 = groups / 2;  // groups [0, G/2) sample keys, [G/2, G) values

  at::parallel_for(0, N * H, 1, [&](int64_t begin, int64_t end) {
    std::vector<float> logits(S);
    std::vector<const T*> cp(S * 4);  // sample corners: pointers and weights
    std::vector<float> cw(S * 4);
    // [rows][W][clip][(dy, dx)] offset sums of the chunk's pixels
    std::vector<float> sums_rows((end - begin) * W * clip * 2, 0.f);
    // head-major over the chunk's rows: the samples of one head (D channels of the clip frames around the
    // rows) stay in L2 from row to row; every pixel's offset sums accumulate in the same (head, tap) order
    for (int64_t h = 0; h < heads; ++h)
    for (int64_t row = begin; row < end; ++row) {
      const int64_t n = row / H, y = row % H;
      const T* k_n[8];
      const T* v_n[8];
      for (int64_t c = 0; c < clip; ++c) {
        // query frame n sees frame (c + n) % clip of its clip, in that order
        const int64_t frame = ((n / clip) * clip + (c + n) % clip) * frame_size;
        k_n[c] = kv + frame;
        v_n[c] = vsep ? vsep + frame : kv + frame + C;
      }
      for (int64_t x = 0; x < W; ++x) {
        const int64_t pix = (n * H + y) * W + x;
        const T* qp = q + pix * C;
        const float* op = off + pix * OC;
        TO* outp = out + pix * C;
        const float* fl = flow ? flow + pix * clip * 2 : nullptr;
        float* sums = sums_rows.data() + ((row - begin) * W + x) * clip * 2;
        // (dy, dx) of clip block c, group g, tap k (same rounding as residue · tanh, then + flow)
        auto offset_of = [&](int64_t c, int64_t g, int64_t k, float& dy, float& dx) {
          const float* o = op + ((c * groups + g) * K + k) * 2;
          if (fl) {
            const float ry = residue * o[0], rx = residue * o[1];
            dy = ry + fl[2 * c + 1];
            dx = rx + fl[2 * c];
            sums[2 * c] += dy;
            sums[2 * c + 1] += dx;
          } else {
            dy = o[0];
            dx = o[1];
          }
        };
        {
          Vec<D> qv, sample, acc;
          qv.load_scaled(qp + h * D, scale);
          const int64_t gk = h, gv = value_group0 + h;
          float mx = -INFINITY;
          // all corners first (scalar work), then the samples (independent loads and FMAs)
          for (int64_t c = 0; c < clip; ++c) {
            for (int64_t k = 0; k < K; ++k) {
              float dy, dx;
              offset_of(c, gk, k, dy, dx);
              const float py = static_cast<float>(y + k / kw - kh / 2) + dy;
              const float px = static_cast<float>(x + k % kw - kw / 2) + dx;
              bilinear_corners(k_n[c] + h * D, H, W, C2, py, px, cp.data() + (c * K + k) * 4,
                               cw.data() + (c * K + k) * 4);
            }
          }
          for (int64_t s = 0; s < S; ++s) {
            sample.zero();
            for (int i = 0; i < 4; ++i) sample.fma(cp[s * 4 + i], cw[s * 4 + i]);
            const float l = qv.dot(sample);
            logits[s] = l;
            mx = l > mx ? l : mx;
          }
          float sum = 0.f;
#if defined(__ARM_NEON)
          {  // exp(l − max), 4 lanes at a time (exp_f32x4, ~1 ulp), summed in order
            const float32x4_t vm = vdupq_n_f32(mx), lo = vdupq_n_f32(-87.f);
            int64_t s = 0;
            for (; s + 4 <= S; s += 4)
              vst1q_f32(logits.data() + s, exp_f32x4(vmaxq_f32(vsubq_f32(vld1q_f32(logits.data() + s), vm), lo)));
            for (; s < S; ++s) logits[s] = std::exp(logits[s] - mx);
            for (s = 0; s < S; ++s) sum += logits[s];
          }
#else
          for (int64_t s = 0; s < S; ++s) {
            logits[s] = std::exp(logits[s] - mx);
            sum += logits[s];
          }
#endif
          const float inv = 1.f / sum;
          acc.zero();
          for (int64_t c = 0; c < clip; ++c) {
            for (int64_t k = 0; k < K; ++k) {
              float dy, dx;
              offset_of(c, gv, k, dy, dx);
              const float py = static_cast<float>(y + k / kw - kh / 2) + dy;
              const float px = static_cast<float>(x + k % kw - kw / 2) + dx;
              bilinear_corners(v_n[c] + h * D, H, W, C2, py, px, cp.data() + (c * K + k) * 4,
                               cw.data() + (c * K + k) * 4);
            }
          }
          for (int64_t c = 0; c < clip; ++c) {
            for (int64_t k = 0; k < K; ++k) {
              const int64_t s = c * K + k;
              sample.zero();
              for (int i = 0; i < 4; ++i) sample.fma(cp[s * 4 + i], cw[s * 4 + i]);
              acc.fma(sample, logits[c * K + k] * inv);
            }
          }
          acc.store(outp + h * D);
        }
      }
    }
    if (means) {  // every (group, tap) of every block was visited once above
      const float count = static_cast<float>(groups * K);
      for (int64_t row = begin; row < end; ++row) {
        const int64_t n = row / H, y = row % H;
        for (int64_t x = 0; x < W; ++x) {
          const int64_t pix = (n * H + y) * W + x;
          const float* sums = sums_rows.data() + ((row - begin) * W + x) * clip * 2;
          for (int64_t c = 0; c < clip; ++c) {
            means[(pix * clip + c) * 2] = sums[2 * c + 1] / count;
            means[(pix * clip + c) * 2 + 1] = sums[2 * c] / count;
          }
        }
      }
    }
  });
}

// q [N,H,W,C], kv [N/clip,clip,H,W,2C] (or the keys [.., C] and v the values [.., C]), t = tanh(raw offsets)
// [N,H,W,clip·G·K·2], flow [N,H,W,clip,2] (x, y) → (out [N,H,W,C], mean offsets [N,H,W,clip,2] (x, y), empty
// unless want_means).
std::vector<torch::Tensor> deform_attn_flow_nhwc(torch::Tensor q, torch::Tensor kv, torch::Tensor t, torch::Tensor flow,
                                                 double residue, int64_t kernel_h, int64_t kernel_w, int64_t heads,
                                                 int64_t groups, int64_t clip, bool want_means,
                                                 c10::optional<torch::Tensor> v, bool out_bf16) {
  // q, keys and values all FP32 or all BF16 (projections rounded to BF16, as under BF16 autocast: each value
  // converted exactly to FP32 on load; the arithmetic FP32 either way)
  const bool bf = q.scalar_type() == at::kBFloat16;
  const auto qkv_type = bf ? at::kBFloat16 : at::kFloat;
  TORCH_CHECK(q.scalar_type() == qkv_type && kv.scalar_type() == qkv_type && t.scalar_type() == at::kFloat &&
                  flow.scalar_type() == at::kFloat,
              "q / kv / v float32 (or all bfloat16), t / flow float32 expected");
  TORCH_CHECK(q.dim() == 4 && kv.dim() == 5 && t.dim() == 4 && flow.dim() == 5, "shapes");
  const int64_t N = q.size(0), H = q.size(1), W = q.size(2), C = q.size(3);
  TORCH_CHECK(clip >= 1 && clip <= 8 && N % clip == 0, "bad clip");
  const bool split = v.has_value() && v->defined();
  torch::Tensor vc;
  if (split) {
    vc = v->contiguous();
    TORCH_CHECK(vc.scalar_type() == qkv_type && vc.sizes() == kv.sizes(), "v: the shape and type of the keys");
  }
  TORCH_CHECK(kv.size(0) == N / clip && kv.size(1) == clip && kv.size(2) == H && kv.size(3) == W &&
                  kv.size(4) == (split ? C : 2 * C),
              "kv shape");
  TORCH_CHECK(groups == 2 * heads && C % heads == 0, "one key and one value group per head expected");
  TORCH_CHECK(t.size(0) == N && t.size(1) == H && t.size(2) == W && t.size(3) == clip * groups * kernel_h * kernel_w * 2,
              "offset shape");
  TORCH_CHECK(flow.size(0) == N && flow.size(1) == H && flow.size(2) == W && flow.size(3) == clip && flow.size(4) == 2,
              "flow shape");
  TORCH_CHECK(H > 1 && W > 1, "H and W must exceed 1");
  q = q.contiguous();
  kv = kv.contiguous();
  t = t.contiguous();
  flow = flow.contiguous();
  // out_bf16 (BF16 q / kv / v only): the output rounded to BF16 (round to nearest even), as a following BF16
  // linear would round it
  TORCH_CHECK(!out_bf16 || bf, "a bfloat16 output needs bfloat16 q / kv / v");
  auto out = torch::empty(q.sizes(), t.options().dtype(out_bf16 ? at::kBFloat16 : at::kFloat));
  auto means = want_means ? torch::empty({N, H, W, clip, 2}, t.options()) : torch::empty({0}, t.options());
  const int64_t D = C / heads;
  const float* tp = t.data_ptr<float>();
  const float* fp = flow.data_ptr<float>();
  float* outp = out_bf16 ? nullptr : out.data_ptr<float>();
  float* mp = want_means ? means.data_ptr<float>() : nullptr;
  const float r = static_cast<float>(residue);
#if defined(__ARM_FEATURE_BF16_VECTOR_ARITHMETIC)
  if (bf && out_bf16) {
    const auto* qb = reinterpret_cast<const bfloat16_t*>(q.data_ptr<at::BFloat16>());
    const auto* kb = reinterpret_cast<const bfloat16_t*>(kv.data_ptr<at::BFloat16>());
    const auto* vb = split ? reinterpret_cast<const bfloat16_t*>(vc.data_ptr<at::BFloat16>()) : nullptr;
    auto* ob = reinterpret_cast<bfloat16_t*>(out.data_ptr<at::BFloat16>());
    switch (D) {
      case 16:
        deform_attn_impl<16>(qb, kb, tp, ob, N, H, W, heads, groups, clip, kernel_h, kernel_w, fp, r, mp, vb);
        break;
      case 32:
        deform_attn_impl<32>(qb, kb, tp, ob, N, H, W, heads, groups, clip, kernel_h, kernel_w, fp, r, mp, vb);
        break;
      case 64:
        deform_attn_impl<64>(qb, kb, tp, ob, N, H, W, heads, groups, clip, kernel_h, kernel_w, fp, r, mp, vb);
        break;
      default:
        TORCH_CHECK(false, "head dim must be 16, 32 or 64, got ", D);
    }
    return {out, means};
  }
  if (bf) {
    const auto* qb = reinterpret_cast<const bfloat16_t*>(q.data_ptr<at::BFloat16>());
    const auto* kb = reinterpret_cast<const bfloat16_t*>(kv.data_ptr<at::BFloat16>());
    const auto* vb = split ? reinterpret_cast<const bfloat16_t*>(vc.data_ptr<at::BFloat16>()) : nullptr;
    switch (D) {
      case 16:
        deform_attn_impl<16>(qb, kb, tp, outp, N, H, W, heads, groups, clip, kernel_h, kernel_w, fp, r, mp, vb);
        break;
      case 32:
        deform_attn_impl<32>(qb, kb, tp, outp, N, H, W, heads, groups, clip, kernel_h, kernel_w, fp, r, mp, vb);
        break;
      case 64:
        deform_attn_impl<64>(qb, kb, tp, outp, N, H, W, heads, groups, clip, kernel_h, kernel_w, fp, r, mp, vb);
        break;
      default:
        TORCH_CHECK(false, "head dim must be 16, 32 or 64, got ", D);
    }
    return {out, means};
  }
#else
  TORCH_CHECK(!bf, "bfloat16 q / kv need BF16 vector arithmetic");
#endif
  const float *qp = q.data_ptr<float>(), *kvp = kv.data_ptr<float>();
  const float* vp = split ? vc.data_ptr<float>() : nullptr;
  switch (D) {
    case 16:
      deform_attn_impl<16>(qp, kvp, tp, outp, N, H, W, heads, groups, clip, kernel_h, kernel_w, fp, r, mp, vp);
      break;
    case 32:
      deform_attn_impl<32>(qp, kvp, tp, outp, N, H, W, heads, groups, clip, kernel_h, kernel_w, fp, r, mp, vp);
      break;
    case 64:
      deform_attn_impl<64>(qp, kvp, tp, outp, N, H, W, heads, groups, clip, kernel_h, kernel_w, fp, r, mp, vp);
      break;
    default:
      TORCH_CHECK(false, "head dim must be 16, 32 or 64, got ", D);
  }
  return {out, means};
}

torch::Tensor deform_attn_nhwc(torch::Tensor q, torch::Tensor kv, torch::Tensor offset, int64_t kernel_h,
                               int64_t kernel_w, int64_t heads, int64_t groups, int64_t clip) {
  TORCH_CHECK(q.device().is_cpu() && kv.device().is_cpu() && offset.device().is_cpu(), "CPU tensors expected");
  TORCH_CHECK(q.scalar_type() == at::kFloat && kv.scalar_type() == at::kFloat &&
                  offset.scalar_type() == at::kFloat,
              "float32 tensors expected");
  TORCH_CHECK(q.dim() == 4 && kv.dim() == 5 && offset.dim() == 4, "q [N,H,W,C], kv [B,clip,H,W,2C], offset [N,H,W,O]");
  const int64_t N = q.size(0), H = q.size(1), W = q.size(2), C = q.size(3);
  TORCH_CHECK(clip >= 1 && clip <= 8 && N % clip == 0, "bad clip");
  TORCH_CHECK(kv.size(0) == N / clip && kv.size(1) == clip && kv.size(2) == H && kv.size(3) == W &&
                  kv.size(4) == 2 * C,
              "kv shape");
  TORCH_CHECK(groups == 2 * heads && C % heads == 0, "one key and one value group per head expected");
  TORCH_CHECK(offset.size(0) == N && offset.size(1) == H && offset.size(2) == W &&
                  offset.size(3) == clip * groups * kernel_h * kernel_w * 2,
              "offset shape");
  TORCH_CHECK(H > 1 && W > 1, "H and W must exceed 1");
  q = q.contiguous();
  kv = kv.contiguous();
  offset = offset.contiguous();
  auto out = torch::empty_like(q);
  const int64_t D = C / heads;
  const float *qp = q.data_ptr<float>(), *kvp = kv.data_ptr<float>(), *op = offset.data_ptr<float>();
  float* outp = out.data_ptr<float>();
  switch (D) {
    case 16:
      deform_attn_impl<16>(qp, kvp, op, outp, N, H, W, heads, groups, clip, kernel_h, kernel_w);
      break;
    case 32:
      deform_attn_impl<32>(qp, kvp, op, outp, N, H, W, heads, groups, clip, kernel_h, kernel_w);
      break;
    case 64:
      deform_attn_impl<64>(qp, kvp, op, outp, N, H, W, heads, groups, clip, kernel_h, kernel_w);
      break;
    default:
      TORCH_CHECK(false, "head dim must be 16, 32 or 64, got ", D);
  }
  return out;
}

// ---------------------------------------------------------------------------------------- GELU

constexpr float kGeluBeta = 0.7978845608028654f;  // sqrt(2 / pi)
constexpr float kGeluKappa = 0.044715f;
// exp argument range kept finite and normal: beyond it 1 + exp(a) is 1 or the quotient ~0 anyway
constexpr float kExpLo = -87.0f, kExpHi = 88.0f;

inline float gelu_tanh_scalar(float x) {
  float a = -2.f * kGeluBeta * (x + kGeluKappa * x * x * x);
  a = a < kExpLo ? kExpLo : (a > kExpHi ? kExpHi : a);
  return x / (1.f + std::exp(a));
}

#if defined(__ARM_NEON)
// exp(x) for x in [kExpLo, kExpHi], Cephes expf polynomial (~1 ulp).
inline float32x4_t exp_f32x4(float32x4_t x) {
  const float32x4_t log2e = vdupq_n_f32(1.44269504088896341f);
  const float32x4_t ln2_hi = vdupq_n_f32(0.693359375f);
  const float32x4_t ln2_lo = vdupq_n_f32(-2.12194440e-4f);
  const float32x4_t n = vrndnq_f32(vmulq_f32(x, log2e));
  float32x4_t r = vfmsq_f32(x, n, ln2_hi);
  r = vfmsq_f32(r, n, ln2_lo);
  float32x4_t p = vdupq_n_f32(1.9875691500e-4f);
  p = vfmaq_f32(vdupq_n_f32(1.3981999507e-3f), p, r);
  p = vfmaq_f32(vdupq_n_f32(8.3334519073e-3f), p, r);
  p = vfmaq_f32(vdupq_n_f32(4.1665795894e-2f), p, r);
  p = vfmaq_f32(vdupq_n_f32(1.6666665459e-1f), p, r);
  p = vfmaq_f32(vdupq_n_f32(5.0000001201e-1f), p, r);
  const float32x4_t r2 = vmulq_f32(r, r);
  float32x4_t y = vfmaq_f32(vaddq_f32(r, vdupq_n_f32(1.f)), p, r2);
  // y · 2^n through the exponent field (n in [-126, 127] for the clamped range)
  const int32x4_t e = vshlq_n_s32(vcvtq_s32_f32(n), 23);
  return vreinterpretq_f32_s32(vaddq_s32(vreinterpretq_s32_f32(y), e));
}

#if defined(__ARM_FEATURE_SVE)
// exp(x) for x in [kExpLo, kExpHi] with FEXPA: 2^(n/64) for n = round(64·x / ln 2) from the instruction's
// table, times exp(r) ≈ 1 + r + r²/2 + r³/6 for r = x − n·ln 2/64, |r| ≤ ln 2/128 (truncation < 4e-11;
// ~1 ulp overall, like exp_f32x4).
inline svfloat32_t exp_fexpa(svbool_t pg, svfloat32_t x) {
  // 1.5·2^23 + 127·64: z's low 14 bits hold n + 127·64, FEXPA's [exponent | table index] input
  const svfloat32_t shift = svdup_f32(12591040.f);
  const svfloat32_t z = svmla_x(pg, shift, x, svdup_f32(92.332482616893657f));  // 64 / ln 2
  const svfloat32_t n = svsub_x(pg, z, shift);
  svfloat32_t r = svmls_x(pg, x, n, svdup_f32(0.693359375f / 64.f));
  r = svmls_x(pg, r, n, svdup_f32(-2.12194440e-4f / 64.f));
  const svfloat32_t s = svexpa_f32(svreinterpret_u32_f32(z));
  const svfloat32_t r2 = svmul_x(pg, r, r);
  const svfloat32_t q = svmla_x(pg, svdup_f32(0.5f), r, svdup_f32(1.f / 6.f));
  const svfloat32_t p = svmla_x(pg, r, r2, q);
  return svmla_x(pg, s, s, p);
}
#endif

// exp_f32x4 on 4 vectors in lockstep: the same per-element arithmetic, 4 independent dependency chains
// (one exp is a ~15-deep chain of 3-4 cycle operations; evaluated one at a time it is latency-bound).
inline void exp_f32x4_x4(float32x4_t* x) {
  const float32x4_t log2e = vdupq_n_f32(1.44269504088896341f);
  const float32x4_t ln2_hi = vdupq_n_f32(0.693359375f);
  const float32x4_t ln2_lo = vdupq_n_f32(-2.12194440e-4f);
  float32x4_t n[4], r[4], p[4];
  for (int i = 0; i < 4; ++i) n[i] = vrndnq_f32(vmulq_f32(x[i], log2e));
  for (int i = 0; i < 4; ++i) r[i] = vfmsq_f32(x[i], n[i], ln2_hi);
  for (int i = 0; i < 4; ++i) r[i] = vfmsq_f32(r[i], n[i], ln2_lo);
  for (int i = 0; i < 4; ++i) p[i] = vfmaq_f32(vdupq_n_f32(1.3981999507e-3f), vdupq_n_f32(1.9875691500e-4f), r[i]);
  for (int i = 0; i < 4; ++i) p[i] = vfmaq_f32(vdupq_n_f32(8.3334519073e-3f), p[i], r[i]);
  for (int i = 0; i < 4; ++i) p[i] = vfmaq_f32(vdupq_n_f32(4.1665795894e-2f), p[i], r[i]);
  for (int i = 0; i < 4; ++i) p[i] = vfmaq_f32(vdupq_n_f32(1.6666665459e-1f), p[i], r[i]);
  for (int i = 0; i < 4; ++i) p[i] = vfmaq_f32(vdupq_n_f32(5.0000001201e-1f), p[i], r[i]);
  for (int i = 0; i < 4; ++i) {
    const float32x4_t r2 = vmulq_f32(r[i], r[i]);
    const float32x4_t y = vfmaq_f32(vaddq_f32(r[i], vdupq_n_f32(1.f)), p[i], r2);
    const int32x4_t e = vshlq_n_s32(vcvtq_s32_f32(n[i]), 23);
    x[i] = vreinterpretq_f32_s32(vaddq_s32(vreinterpretq_s32_f32(y), e));
  }
}

// gelu_tanh_f32x4 on 4 vectors in lockstep (identical results).
inline void gelu_tanh_f32x4_x4(float32x4_t* v) {
  float32x4_t a[4];
  for (int i = 0; i < 4; ++i) {
    const float32x4_t x3 = vmulq_f32(vmulq_f32(v[i], v[i]), v[i]);
    a[i] = vmulq_n_f32(vfmaq_n_f32(v[i], x3, kGeluKappa), -2.f * kGeluBeta);
    a[i] = vminq_f32(vmaxq_f32(a[i], vdupq_n_f32(kExpLo)), vdupq_n_f32(kExpHi));
  }
  exp_f32x4_x4(a);
  for (int i = 0; i < 4; ++i) v[i] = vdivq_f32(v[i], vaddq_f32(vdupq_n_f32(1.f), a[i]));
}

// tanh on 4 vectors in lockstep (Cephes tanhf): |x| < 0.625: x + x³·P(x²); else sign(x)·(1 − 2 / (exp(2|x|) + 1))
// with |x| clamped to 9 (tanh = 1 in FP32 beyond). ~1-2 ulp.
inline void tanh_f32x4_x4(float32x4_t* v) {
  float32x4_t ax[4], e[4];
  for (int i = 0; i < 4; ++i) {
    ax[i] = vminq_f32(vabsq_f32(v[i]), vdupq_n_f32(9.f));
    e[i] = vaddq_f32(ax[i], ax[i]);
  }
  exp_f32x4_x4(e);
  for (int i = 0; i < 4; ++i) {
    const float32x4_t big =
        vsubq_f32(vdupq_n_f32(1.f), vdivq_f32(vdupq_n_f32(2.f), vaddq_f32(e[i], vdupq_n_f32(1.f))));
    const float32x4_t z = vmulq_f32(v[i], v[i]);
    float32x4_t p = vfmaq_f32(vdupq_n_f32(2.06390887954e-2f), vdupq_n_f32(-5.70498872745e-3f), z);
    p = vfmaq_f32(vdupq_n_f32(-5.37397155531e-2f), p, z);
    p = vfmaq_f32(vdupq_n_f32(1.33314422036e-1f), p, z);
    p = vfmaq_f32(vdupq_n_f32(-3.33332819422e-1f), p, z);
    const float32x4_t small = vfmaq_f32(v[i], vmulq_f32(p, z), v[i]);
    const uint32x4_t sign = vandq_u32(vreinterpretq_u32_f32(v[i]), vdupq_n_u32(0x80000000u));
    const float32x4_t bigs = vreinterpretq_f32_u32(vorrq_u32(vreinterpretq_u32_f32(big), sign));
    v[i] = vbslq_f32(vcltq_f32(ax[i], vdupq_n_f32(0.625f)), small, bigs);
  }
}

// p[i] = tanh(p[i]) for n values (a tight pass: 16 per step, scalar-free tail via a padded block).
inline void tanh_inplace(float* p, int64_t n) {
  int64_t i = 0;
  for (; i + 16 <= n; i += 16) {
    float32x4_t v[4] = {vld1q_f32(p + i), vld1q_f32(p + i + 4), vld1q_f32(p + i + 8), vld1q_f32(p + i + 12)};
    tanh_f32x4_x4(v);
    for (int k = 0; k < 4; ++k) vst1q_f32(p + i + 4 * k, v[k]);
  }
  if (i < n) {
    float tmp[16] = {};
    std::memcpy(tmp, p + i, (n - i) * sizeof(float));
    float32x4_t v[4] = {vld1q_f32(tmp), vld1q_f32(tmp + 4), vld1q_f32(tmp + 8), vld1q_f32(tmp + 12)};
    tanh_f32x4_x4(v);
    for (int k = 0; k < 4; ++k) vst1q_f32(tmp + 4 * k, v[k]);
    std::memcpy(p + i, tmp, (n - i) * sizeof(float));
  }
}

inline float32x4_t gelu_tanh_f32x4(float32x4_t x) {
  const float32x4_t x3 = vmulq_f32(vmulq_f32(x, x), x);
  float32x4_t a = vmulq_n_f32(vfmaq_n_f32(x, x3, kGeluKappa), -2.f * kGeluBeta);
  a = vminq_f32(vmaxq_f32(a, vdupq_n_f32(kExpLo)), vdupq_n_f32(kExpHi));
  return vdivq_f32(x, vaddq_f32(vdupq_n_f32(1.f), exp_f32x4(a)));
}

#endif

torch::Tensor gelu_tanh(torch::Tensor x) {
  TORCH_CHECK(x.device().is_cpu() && x.scalar_type() == at::kFloat, "CPU float32 tensor expected");
  x = x.contiguous();
  auto out = torch::empty_like(x);
  const float* xp = x.data_ptr<float>();
  float* op = out.data_ptr<float>();
  at::parallel_for(0, x.numel(), 1 << 14, [&](int64_t begin, int64_t end) {
    int64_t i = begin;
#if defined(__ARM_NEON)
    for (; i + 16 <= end; i += 16) {
      const float32x4_t a = vld1q_f32(xp + i), b = vld1q_f32(xp + i + 4);
      const float32x4_t c = vld1q_f32(xp + i + 8), d = vld1q_f32(xp + i + 12);
      vst1q_f32(op + i, gelu_tanh_f32x4(a));
      vst1q_f32(op + i + 4, gelu_tanh_f32x4(b));
      vst1q_f32(op + i + 8, gelu_tanh_f32x4(c));
      vst1q_f32(op + i + 12, gelu_tanh_f32x4(d));
    }
    for (; i + 4 <= end; i += 4) vst1q_f32(op + i, gelu_tanh_f32x4(vld1q_f32(xp + i)));
#endif
    for (; i < end; ++i) op[i] = gelu_tanh_scalar(xp[i]);
  });
  return out;
}

// ------------------------------------------------------------------------------ scale head MLP

#if defined(__ARM_NEON)
// out[o][p] = bias[o] + Σ_k in[k][p] · w[k][o] for 8 columns p (in [K][8] and out [O][8] k-major, w [K][O]
// row-major), output channels o0 .. o0 + 4·NV: 8·NV accumulators of 4 columns, one FMA each per k (FP32, k order).
template <int NV>
static inline void gemm8t_block(const float* in, int64_t K, const float* w, int64_t O, int64_t o0, const float* bias,
                                float* out) {
  float32x4_t acc[4 * NV][2];
  for (int o = 0; o < 4 * NV; ++o) acc[o][0] = acc[o][1] = vdupq_n_f32(bias[o0 + o]);
  for (int64_t k = 0; k < K; ++k) {
    const float32x4_t t0 = vld1q_f32(in + k * 8), t1 = vld1q_f32(in + k * 8 + 4);
    const float* wr = w + k * O + o0;
    for (int q = 0; q < NV; ++q) {
      const float32x4_t wv = vld1q_f32(wr + 4 * q);
      acc[4 * q][0] = vfmaq_laneq_f32(acc[4 * q][0], t0, wv, 0);
      acc[4 * q][1] = vfmaq_laneq_f32(acc[4 * q][1], t1, wv, 0);
      acc[4 * q + 1][0] = vfmaq_laneq_f32(acc[4 * q + 1][0], t0, wv, 1);
      acc[4 * q + 1][1] = vfmaq_laneq_f32(acc[4 * q + 1][1], t1, wv, 1);
      acc[4 * q + 2][0] = vfmaq_laneq_f32(acc[4 * q + 2][0], t0, wv, 2);
      acc[4 * q + 2][1] = vfmaq_laneq_f32(acc[4 * q + 2][1], t1, wv, 2);
      acc[4 * q + 3][0] = vfmaq_laneq_f32(acc[4 * q + 3][0], t0, wv, 3);
      acc[4 * q + 3][1] = vfmaq_laneq_f32(acc[4 * q + 3][1], t1, wv, 3);
    }
  }
  for (int o = 0; o < 4 * NV; ++o) {
    vst1q_f32(out + (o0 + o) * 8, acc[o][0]);
    vst1q_f32(out + (o0 + o) * 8 + 4, acc[o][1]);
  }
}

// gemm8t_block over all O output channels (a multiple of 4): blocks of 12, then 8 or 4.
static inline void gemm8t(const float* in, int64_t K, const float* w, int64_t O, const float* bias, float* out) {
  int64_t o0 = 0;
  for (; o0 + 12 <= O; o0 += 12) gemm8t_block<3>(in, K, w, O, o0, bias, out);
  if (O - o0 == 8)
    gemm8t_block<2>(in, K, w, O, o0, bias, out);
  else if (O - o0 == 4)
    gemm8t_block<1>(in, K, w, O, o0, bias, out);
}

constexpr int kHid = 64;

// 4 × 4 FP32 transpose: rows r0..r3 → columns c0..c3.
static inline void transpose4x4_rows(float32x4_t r0, float32x4_t r1, float32x4_t r2, float32x4_t r3, float32x4_t& c0,
                                     float32x4_t& c1, float32x4_t& c2, float32x4_t& c3) {
  const float32x4_t t0 = vtrn1q_f32(r0, r1), t1 = vtrn2q_f32(r0, r1);
  const float32x4_t t2 = vtrn1q_f32(r2, r3), t3 = vtrn2q_f32(r2, r3);
  c0 = vreinterpretq_f32_f64(vtrn1q_f64(vreinterpretq_f64_f32(t0), vreinterpretq_f64_f32(t2)));
  c1 = vreinterpretq_f32_f64(vtrn1q_f64(vreinterpretq_f64_f32(t1), vreinterpretq_f64_f32(t3)));
  c2 = vreinterpretq_f32_f64(vtrn2q_f64(vreinterpretq_f64_f32(t0), vreinterpretq_f64_f32(t2)));
  c3 = vreinterpretq_f32_f64(vtrn2q_f64(vreinterpretq_f64_f32(t1), vreinterpretq_f64_f32(t3)));
}
#endif

torch::Tensor scale_head_mlp(torch::Tensor feat, torch::Tensor iy, torch::Tensor ix, torch::Tensor dy,
                             torch::Tensor dx, double cell, torch::Tensor pos_w, torch::Tensor pos_b,
                             torch::Tensor w1, torch::Tensor b1, torch::Tensor w2, torch::Tensor b2,
                             torch::Tensor up) {
#if !defined(__ARM_NEON)
  TORCH_CHECK(false, "scale_head_mlp needs NEON");
#else
  TORCH_CHECK(feat.dim() == 4 && feat.size(3) == kHid && feat.scalar_type() == at::kFloat, "feat [N,H,W,64] float");
  TORCH_CHECK(up.dim() == 4 && up.size(1) == 3 && up.size(0) == feat.size(0) && up.scalar_type() == at::kFloat,
              "up [N,3,OH,OW] float");
  const int64_t N = feat.size(0), H = feat.size(1), W = feat.size(2), OH = up.size(2), OW = up.size(3);
  TORCH_CHECK(iy.numel() == OH && dy.numel() == OH && ix.numel() == OW && dx.numel() == OW, "index sizes");
  TORCH_CHECK(pos_w.size(0) == kHid && pos_w.size(1) == 3 && w1.size(0) == kHid && w1.size(1) == kHid &&
                  w2.size(0) == 3 && w2.size(1) == kHid,
              "weight shapes");
  feat = feat.contiguous();
  up = up.contiguous();
  auto iy64 = iy.to(at::kLong).contiguous(), ix64 = ix.to(at::kLong).contiguous();
  auto dyf = dy.to(at::kFloat).contiguous(), dxf = dx.to(at::kFloat).contiguous();
  auto pwt = pos_w.to(at::kFloat).t().contiguous();  // [3][64]
  auto pb = pos_b.to(at::kFloat).contiguous();
  auto w1t = w1.to(at::kFloat).t().contiguous();  // [in][out]
  auto b1c = b1.to(at::kFloat).contiguous();
  auto w2c = w2.to(at::kFloat).contiguous();
  auto b2c = b2.to(at::kFloat).contiguous();
  auto out = torch::empty_like(up);
  const float* fp = feat.data_ptr<float>();
  const float* upp = up.data_ptr<float>();
  float* op = out.data_ptr<float>();
  const int64_t *iyp = iy64.data_ptr<int64_t>(), *ixp = ix64.data_ptr<int64_t>();
  const float *dyp = dyf.data_ptr<float>(), *dxp = dxf.data_ptr<float>();
  const float *pw = pwt.data_ptr<float>(), *pbp = pb.data_ptr<float>();
  const float *w1p = w1t.data_ptr<float>(), *b1p = b1c.data_ptr<float>();
  const float *w2p = w2c.data_ptr<float>(), *b2p = b2c.data_ptr<float>();
  const float cellf = static_cast<float>(cell);
  const int64_t plane = OH * OW;

  // 8 output pixels of a row per tile, in the vector lanes: hidden layers k-major ([channel][pixel]) for the
  // 24-accumulator gemm8t, the output layer as 4 partial sums per output (independent FMA chains)
  at::parallel_for(0, N * OH, 1, [&](int64_t begin, int64_t end) {
    alignas(16) float h1[kHid * 8];
    alignas(16) float h2[kHid * 8];
    const float32x4_t zero = vdupq_n_f32(0.f);
    for (int64_t row = begin; row < end; ++row) {
      const int64_t n = row / OH, oy = row % OH;
      const float* frow = fp + (n * H + iyp[oy]) * W * kHid;
      const float dyv = dyp[oy];
      for (int64_t ox0 = 0; ox0 < OW; ox0 += 8) {
        const int64_t valid = OW - ox0 < 8 ? OW - ox0 : 8;
        const float* f[8];
        alignas(16) float dxs[8];
        for (int p = 0; p < 8; ++p) {
          const int64_t ox = ox0 + (p < valid ? p : valid - 1);
          f[p] = frow + ixp[ox] * kHid;
          dxs[p] = dxp[ox];
        }
        const float32x4_t dx0 = vld1q_f32(dxs), dx1 = vld1q_f32(dxs + 4);
        for (int c = 0; c < kHid; c += 4) {
          // the token features of channels c..c + 3 → [channel][pixel]
          float32x4_t t0[4], t1[4];
          transpose4x4_rows(vld1q_f32(f[0] + c), vld1q_f32(f[1] + c), vld1q_f32(f[2] + c), vld1q_f32(f[3] + c), t0[0],
                            t0[1], t0[2], t0[3]);
          transpose4x4_rows(vld1q_f32(f[4] + c), vld1q_f32(f[5] + c), vld1q_f32(f[6] + c), vld1q_f32(f[7] + c), t1[0],
                            t1[1], t1[2], t1[3]);
          for (int j = 0; j < 4; ++j) {
            // position linear: b + w·(dx, dy, cell) (fused, in that order); hidden = feature + position; ReLU
            const int cc = c + j;
            const float32x4_t pb = vdupq_n_f32(pbp[cc]);
            float32x4_t p0 = vfmaq_n_f32(pb, dx0, pw[cc]), p1 = vfmaq_n_f32(pb, dx1, pw[cc]);
            p0 = vfmaq_n_f32(p0, vdupq_n_f32(pw[kHid + cc]), dyv);
            p1 = vfmaq_n_f32(p1, vdupq_n_f32(pw[kHid + cc]), dyv);
            p0 = vfmaq_n_f32(p0, vdupq_n_f32(pw[2 * kHid + cc]), cellf);
            p1 = vfmaq_n_f32(p1, vdupq_n_f32(pw[2 * kHid + cc]), cellf);
            vst1q_f32(h1 + cc * 8, vmaxq_f32(vaddq_f32(t0[j], p0), zero));
            vst1q_f32(h1 + cc * 8 + 4, vmaxq_f32(vaddq_f32(t1[j], p1), zero));
          }
        }
        gemm8t(h1, kHid, w1p, kHid, b1p, h2);
        for (int k = 0; k < kHid * 8; k += 4) vst1q_f32(h2 + k, vmaxq_f32(vld1q_f32(h2 + k), zero));
        for (int k = 0; k < 3; ++k) {
          const float* wk = w2p + k * kHid;
          float32x4_t a0[4], a1[4];
          for (int s = 0; s < 4; ++s) {
            a0[s] = vmulq_n_f32(vld1q_f32(h2 + s * 8), wk[s]);
            a1[s] = vmulq_n_f32(vld1q_f32(h2 + s * 8 + 4), wk[s]);
          }
          for (int c = 4; c < kHid; c += 4)
            for (int s = 0; s < 4; ++s) {
              a0[s] = vfmaq_n_f32(a0[s], vld1q_f32(h2 + (c + s) * 8), wk[c + s]);
              a1[s] = vfmaq_n_f32(a1[s], vld1q_f32(h2 + (c + s) * 8 + 4), wk[c + s]);
            }
          const float32x4_t b = vdupq_n_f32(b2p[k]);
          const float32x4_t o0 = vaddq_f32(vaddq_f32(vaddq_f32(a0[0], a0[1]), vaddq_f32(a0[2], a0[3])), b);
          const float32x4_t o1 = vaddq_f32(vaddq_f32(vaddq_f32(a1[0], a1[1]), vaddq_f32(a1[2], a1[3])), b);
          const int64_t idx = (n * 3 + k) * plane + oy * OW + ox0;
          if (valid == 8) {
            vst1q_f32(op + idx, vaddq_f32(vld1q_f32(upp + idx), o0));
            vst1q_f32(op + idx + 4, vaddq_f32(vld1q_f32(upp + idx + 4), o1));
          } else {
            alignas(16) float o[8];
            vst1q_f32(o, o0);
            vst1q_f32(o + 4, o1);
            for (int p = 0; p < valid; ++p) op[idx + p] = upp[idx + p] + o[p];
          }
        }
      }
    }
  });
  return out;
#endif
}

// ------------------------------------------------------------------------------------- splat

// Every task owns a band of output rows of one batch item: it scatters the points whose bilinear
// corners reach the band's grid rows (band + blur halo) into a private channels-last buffer, blurs
// it (horizontal pass, then vertical, as the reference) and normalises. No atomics; FP32 throughout;
// cells whose blur window holds no point stay exactly zero. The band runs in column chunks whose buffers
// stay in L2 (a whole band's are several MB): each chunk scatters, in point order, the points reaching its
// grid columns, so every cell sums the same terms in the same order.
std::vector<torch::Tensor> splat_fwd(torch::Tensor payload, torch::Tensor pos, torch::Tensor weight, int64_t H,
                                     int64_t W, torch::Tensor taps, double eps) {
  TORCH_CHECK(payload.dim() == 3 && pos.dim() == 3 && weight.dim() == 2, "payload [B,N,C], pos [B,N,2], weight [B,N]");
  TORCH_CHECK(payload.scalar_type() == at::kFloat && pos.scalar_type() == at::kFloat &&
                  weight.scalar_type() == at::kFloat && taps.scalar_type() == at::kFloat,
              "float32 tensors expected");
  const int64_t B = payload.size(0), N = payload.size(1), C = payload.size(2);
  TORCH_CHECK(pos.size(0) == B && pos.size(1) == N && pos.size(2) == 2 && weight.size(0) == B && weight.size(1) == N,
              "shapes");
  taps = taps.contiguous();
  const int64_t K = taps.numel(), R = (K - 1) / 2;
  TORCH_CHECK(K % 2 == 1 && K <= 15, "odd tap count <= 15");
  payload = payload.contiguous();
  pos = pos.contiguous();
  weight = weight.contiguous();
  const int64_t Hp = H + 2 * R, Wp = W + 2 * R;
  const int64_t Cv = C + 1;                // payload channels + weight channel
  const int64_t Cp = (Cv + 3) / 4 * 4;     // padded to whole vectors
  auto maps = torch::empty({B, C, H, W}, payload.options());
  auto logc = torch::empty({B, 1, H, W}, payload.options());
  const float* pp = payload.data_ptr<float>();
  const float* posp = pos.data_ptr<float>();
  const float* wp = weight.data_ptr<float>();
  const float* tp = taps.data_ptr<float>();
  float* mp = maps.data_ptr<float>();
  float* lp = logc.data_ptr<float>();
  const float epsf = static_cast<float>(eps);
  const float pad = static_cast<float>(R);
  const int64_t band = 16;
  const int64_t nbands = (H + band - 1) / band;

  // the band's columns in chunks whose grid (chunk + blur halo) and horizontal-blur buffers stay in L2; a chunk takes
  // the band's points (in order) whose bilinear corners reach its grid columns: the same sums as one pass
  const int64_t chunk = 64;
  const int64_t nchunks = (W + chunk - 1) / chunk;

  at::parallel_for(0, B * nbands, 1, [&](int64_t begin, int64_t end) {
    const int64_t rows_max = band + 2 * R;
    const int64_t cwp_max = chunk + 2 * R;  // grid columns of a chunk
    std::vector<float> grid(rows_max * cwp_max * Cp);
    std::vector<float> hblur(rows_max * chunk * Cp);
    std::vector<float> line(chunk * Cp);
    std::vector<float> v(Cp);
    std::vector<std::vector<int32_t>> members(nchunks);
    for (int64_t task = begin; task < end; ++task) {
      const int64_t b = task / nbands, y0 = (task % nbands) * band;
      const int64_t y1 = std::min(H, y0 + band);
      const int64_t g0 = y0, g1 = y1 + 2 * R;  // grid rows [g0, g1) feed output rows [y0, y1)
      const int64_t rows = g1 - g0;
      const float* pb = posp + b * N * 2;
      // the band's points per column chunk (chunk k: grid columns [k·chunk, k·chunk + width + 2R))
      for (auto& m : members) m.clear();
      for (int64_t n = 0; n < N; ++n) {
        const float x = pb[2 * n] + pad, y = pb[2 * n + 1] + pad;
        const float yf = std::floor(y);
        if (!(yf >= static_cast<float>(g0 - 1) && yf < static_cast<float>(g1))) continue;  // also NaN
        const float xf = std::floor(x);
        if (!(xf >= -1.f && xf < static_cast<float>(Wp))) continue;
        const int64_t ix = static_cast<int64_t>(xf);
        const int64_t kmin = std::max<int64_t>(0, (ix - 2 * R + 8 * chunk) / chunk - 8);
        const int64_t kmax = std::min<int64_t>(nchunks - 1, (ix + 1) / chunk);
        for (int64_t k = kmin; k <= kmax; ++k) {
          const int64_t lo = k * chunk, hi = lo + std::min(chunk, W - lo) + 2 * R;
          if (ix + 1 >= lo && ix < hi) members[k].push_back(static_cast<int32_t>(n));
        }
      }
      for (int64_t k = 0; k < nchunks; ++k) {
      const int64_t xc0 = k * chunk, cw = std::min(chunk, W - xc0), cwp = cw + 2 * R;
      std::fill(grid.begin(), grid.begin() + rows * cwp * Cp, 0.f);
      // bilinear scatter of [payload · w, w] (reference: values · (wx · wy · valid))
      for (const int32_t n : members[k]) {
        const float x = pb[2 * n] + pad, y = pb[2 * n + 1] + pad;
        const float yf = std::floor(y), xf = std::floor(x);
        const int64_t iy = static_cast<int64_t>(yf), ix = static_cast<int64_t>(xf);
        const float fy = y - yf, fx = x - xf;
        const float w = wp[b * N + n];
        const float* pay = pp + (b * N + n) * C;
        for (int64_t c = 0; c < C; ++c) v[c] = pay[c] * w;
        v[C] = w;
        for (int64_t c = Cv; c < Cp; ++c) v[c] = 0.f;
        for (int dy = 0; dy < 2; ++dy) {
          const int64_t yi = iy + dy;
          if (yi < g0 || yi >= g1 || yi >= Hp) continue;
          const float wy = dy ? fy : 1.f - fy;
          for (int dx = 0; dx < 2; ++dx) {
            const int64_t xi = ix + dx;
            if (xi < 0 || xi >= Wp || xi < xc0 || xi >= xc0 + cwp) continue;
            const float cwt = (dx ? fx : 1.f - fx) * wy;
            float* cell = grid.data() + ((yi - g0) * cwp + (xi - xc0)) * Cp;
#if defined(__ARM_NEON)
            for (int64_t c = 0; c < Cp; c += 4)
              vst1q_f32(cell + c, vaddq_f32(vld1q_f32(cell + c), vmulq_n_f32(vld1q_f32(v.data() + c), cwt)));
#else
            for (int64_t c = 0; c < Cp; ++c) cell[c] += v[c] * cwt;
#endif
          }
        }
      }
      // horizontal blur of the chunk's grid rows (its output columns)
      for (int64_t r = 0; r < rows; ++r) {
        const float* src = grid.data() + r * cwp * Cp;
        float* dst = hblur.data() + r * cw * Cp;
        for (int64_t x = 0; x < cw; ++x) {
#if defined(__ARM_NEON)
          for (int64_t c = 0; c < Cp; c += 4) {
            float32x4_t acc = vmulq_n_f32(vld1q_f32(src + x * Cp + c), tp[0]);
            for (int64_t i = 1; i < K; ++i) acc = vaddq_f32(acc, vmulq_n_f32(vld1q_f32(src + (x + i) * Cp + c), tp[i]));
            vst1q_f32(dst + x * Cp + c, acc);
          }
#else
          for (int64_t c = 0; c < Cp; ++c) {
            float acc = tp[0] * src[x * Cp + c];
            for (int64_t i = 1; i < K; ++i) acc += tp[i] * src[(x + i) * Cp + c];
            dst[x * Cp + c] = acc;
          }
#endif
        }
      }
      // vertical blur, normalisation, [B, C, H, W] maps and log-coverage of the chunk's columns
      for (int64_t y = y0; y < y1; ++y) {
        const float* hb = hblur.data() + (y - y0) * cw * Cp;
        for (int64_t x = 0; x < cw; ++x) {
#if defined(__ARM_NEON)
          for (int64_t c = 0; c < Cp; c += 4) {
            float32x4_t acc = vmulq_n_f32(vld1q_f32(hb + x * Cp + c), tp[0]);
            for (int64_t i = 1; i < K; ++i)
              acc = vaddq_f32(acc, vmulq_n_f32(vld1q_f32(hb + (i * cw + x) * Cp + c), tp[i]));
            vst1q_f32(line.data() + x * Cp + c, acc);
          }
#else
          for (int64_t c = 0; c < Cp; ++c) {
            float acc = tp[0] * hb[x * Cp + c];
            for (int64_t i = 1; i < K; ++i) acc += tp[i] * hb[(i * cw + x) * Cp + c];
            line[x * Cp + c] = acc;
          }
#endif
        }
        float* lrow = lp + (b * H + y) * W + xc0;
        for (int64_t x = 0; x < cw; ++x) {
          const float cov = line[x * Cp + C] + epsf;
          line[x * Cp + C] = cov;
          lrow[x] = std::log(cov);
        }
        // maps = channel / coverage: 4 pixels × 4 channels at a time ([pixel][channel] → [channel][pixel]), the
        // same divisions
        int64_t x0 = 0;
#if defined(__ARM_NEON)
        for (; x0 + 4 <= cw; x0 += 4) {
          const float* l0 = line.data() + x0 * Cp;
          const float cv[4] = {l0[C], l0[Cp + C], l0[2 * Cp + C], l0[3 * Cp + C]};
          const float32x4_t cov = vld1q_f32(cv);
          int64_t c = 0;
          for (; c + 4 <= C; c += 4) {
            float32x4_t t[4];
            transpose4x4_rows(vld1q_f32(l0 + c), vld1q_f32(l0 + Cp + c), vld1q_f32(l0 + 2 * Cp + c),
                              vld1q_f32(l0 + 3 * Cp + c), t[0], t[1], t[2], t[3]);
            for (int j = 0; j < 4; ++j)
              vst1q_f32(mp + ((b * C + c + j) * H + y) * W + xc0 + x0, vdivq_f32(t[j], cov));
          }
          for (; c < C; ++c)
            for (int64_t x = x0; x < x0 + 4; ++x)
              mp[((b * C + c) * H + y) * W + xc0 + x] = line[x * Cp + c] / line[x * Cp + C];
        }
#endif
        for (int64_t c = 0; c < C; ++c) {
          float* mrow = mp + ((b * C + c) * H + y) * W + xc0;
          for (int64_t x = x0; x < cw; ++x) mrow[x] = line[x * Cp + c] / line[x * Cp + C];
        }
      }
      }  // chunks
    }
  });
  return {maps, logc};
}

// ------------------------------------------------------------------------------- BF16 conv

#if defined(__ARM_FEATURE_BF16_VECTOR_ARITHMETIC)
#define OBSSPLAT_HAVE_BFMMLA 1

// x [N, C, H, W] FP32 (any strides) → the zero-padded input of conv_bf16_row in BF16 (round to nearest
// even): padded image [N, H + 2ph, Wp, C] (pw zero pixels before each row, zeros after it up to Wp: the
// slack lets the GEMM read whole 8-pixel tiles) stored pixel-pair-interleaved, so that a BFMMLA operand (2
// pixels × 4 channels) is one 128-bit load. Every padded row holds `layers` (1 or 2) copies of Wp · C
// values: E, pairs (2p, 2p + 1), layout [Wp/2][C/4][2][4]; with 2 layers also O, pairs (2p + 1, 2p + 2)
// (for odd kernel taps kx; its last half pair, pixel Wp, is zero). Several sources (same N, H, W) are
// concatenated along the channels.
static void pad_to_pairs_bf16(const std::vector<torch::Tensor>& xs, bfloat16_t* dst, int64_t ph, int64_t pw,
                              int64_t Wp, int layers) {
  const torch::Tensor& x = xs[0];
  const int64_t N = x.size(0), H = x.size(2), W = x.size(3);
  int64_t C = 0;
  for (const auto& t : xs) C += t.size(1);
  const int64_t sn = x.stride(0), sc = x.stride(1), sh = x.stride(2), sw = x.stride(3);
  const int64_t Hp = H + 2 * ph, C4 = C / 4, row_size = Wp * C;
  const float* src = x.scalar_type() == at::kFloat ? x.data_ptr<float>() : nullptr;
  bool any_bf16 = false;
  for (const auto& t : xs) any_bf16 = any_bf16 || t.scalar_type() == at::kBFloat16;
  const bool multi = xs.size() > 1 || any_bf16;  // BF16 sources: gathered (converted exactly) as several are
  at::parallel_for(0, N * Hp, 1, [&](int64_t begin, int64_t end) {
    std::vector<float> rowbuf;  // the row channels-last (non channels-last or several sources)
    std::vector<float> zeros(C, 0.f);
    for (int64_t r = begin; r < end; ++r) {
      const int64_t n = r / Hp, yp = r % Hp, y = yp - ph;
      bfloat16_t* even = dst + r * layers * row_size;
      if (y < 0 || y >= H) {
        std::memset(even, 0, layers * row_size * sizeof(bfloat16_t));
        continue;
      }
      const float* s = any_bf16 ? nullptr : src + n * sn + y * sh;
      const float* base = s;  // pixel xx at base + xx * pstride
      int64_t pstride = sw;
      if (multi) {  // each source's channels into their slots of the row [W][C]
        rowbuf.resize(W * C);
        float* d = rowbuf.data();
        int64_t off = 0;
        for (const auto& t : xs) {
          const int64_t ci = t.size(1), tsc = t.stride(1), tsw = t.stride(3);
          if (t.scalar_type() == at::kBFloat16) {  // BF16 → FP32 is exact
            const uint16_t* tb =
                reinterpret_cast<const uint16_t*>(t.data_ptr<at::BFloat16>()) + n * t.stride(0) + y * t.stride(2);
            for (int64_t i = 0; i < W; ++i)
              for (int64_t c = 0; c < ci; ++c) {
                const uint32_t bits = static_cast<uint32_t>(tb[c * tsc + i * tsw]) << 16;
                std::memcpy(d + i * C + off + c, &bits, 4);
              }
            off += ci;
            continue;
          }
          const float* ts = t.data_ptr<float>() + n * t.stride(0) + y * t.stride(2);
          if (tsc == 1)
            for (int64_t i = 0; i < W; ++i) std::memcpy(d + i * C + off, ts + i * tsw, ci * sizeof(float));
          else
            for (int64_t c = 0; c < ci; ++c)
              for (int64_t i = 0; i < W; ++i) d[i * C + off + c] = ts[c * tsc + i * tsw];
          off += ci;
        }
        base = d;
        pstride = C;
      } else if (sc != 1) {  // gather the row into [W][C] (4 × 4 transposes when the rows are contiguous)
        rowbuf.resize(W * C);
        float* d = rowbuf.data();
        int64_t c = 0;
        if (sw == 1) {
          for (; c + 4 <= C; c += 4) {
            const float *s0 = s + c * sc, *s1 = s0 + sc, *s2 = s1 + sc, *s3 = s2 + sc;
            int64_t i = 0;
            for (; i + 4 <= W; i += 4) {
              const float32x4_t r0 = vld1q_f32(s0 + i), r1 = vld1q_f32(s1 + i);
              const float32x4_t r2 = vld1q_f32(s2 + i), r3 = vld1q_f32(s3 + i);
              const float32x4_t t0 = vtrn1q_f32(r0, r1), t1 = vtrn2q_f32(r0, r1);
              const float32x4_t t2 = vtrn1q_f32(r2, r3), t3 = vtrn2q_f32(r2, r3);
              vst1q_f32(d + i * C + c, vreinterpretq_f32_f64(vtrn1q_f64(vreinterpretq_f64_f32(t0), vreinterpretq_f64_f32(t2))));
              vst1q_f32(d + (i + 1) * C + c, vreinterpretq_f32_f64(vtrn1q_f64(vreinterpretq_f64_f32(t1), vreinterpretq_f64_f32(t3))));
              vst1q_f32(d + (i + 2) * C + c, vreinterpretq_f32_f64(vtrn2q_f64(vreinterpretq_f64_f32(t0), vreinterpretq_f64_f32(t2))));
              vst1q_f32(d + (i + 3) * C + c, vreinterpretq_f32_f64(vtrn2q_f64(vreinterpretq_f64_f32(t1), vreinterpretq_f64_f32(t3))));
            }
            for (; i < W; ++i)
              for (int k = 0; k < 4; ++k) d[i * C + c + k] = s[(c + k) * sc + i];
          }
        }
        for (; c < C; ++c)
          for (int64_t i = 0; i < W; ++i) d[i * C + c] = s[c * sc + i * sw];
        base = d;
        pstride = C;
      }
      // padded pixel p → its channels (zeros outside the image)
      auto pixel = [&](int64_t p) -> const float* {
        const int64_t xx = p - pw;
        return xx >= 0 && xx < W ? base + xx * pstride : zeros.data();
      };
      for (int layer = 0; layer < layers; ++layer) {
        bfloat16_t* out = even + layer * row_size;
        for (int64_t q = 0; q < Wp / 2; ++q) {  // pair q: pixels (2q + layer, 2q + 1 + layer)
          const int64_t p0 = 2 * q + layer;
          const float* a = pixel(p0);
          const float* b = p0 + 1 < Wp ? pixel(p0 + 1) : zeros.data();
          bfloat16_t* o = out + q * 2 * C;
          for (int64_t c4 = 0; c4 < C4; ++c4)
            vst1q_bf16(o + 8 * c4, vcvtq_high_bf16_f32(vcvtq_low_bf16_f32(vld1q_f32(a + 4 * c4)), vld1q_f32(b + 4 * c4)));
        }
      }
    }
  });
}

// 8 pixels × 12 output channels: acc[(i·6 + j)·4 ..] (pixel pair i = 0..3, channel pair j = 0..5) = init[..] +
// Σ_taps Σ_kg A_i · B_j (BFMMLA, 24 accumulators: more independent chains than the 16 of an 8 × 8 tile hide
// the instruction's latency). taps[t]: the A operand of pixel pair 0 at tap t (pair i at + i · astride bytes,
// 16 bytes per group of 4 input channels); b: [taps][kgs][6 operands of 2 channels × 4] BF16.
static inline void bfmmla_tile_8x12(const bfloat16_t* const* taps, int64_t ntaps, int64_t kgs, int64_t astride,
                                    const bfloat16_t* b, const float* init, float* acc) {
  asm volatile(
      "ldp q8, q9, [%[init]]\n"
      "ldp q10, q11, [%[init], #32]\n"
      "ldp q12, q13, [%[init], #64]\n"
      "ldp q14, q15, [%[init], #96]\n"
      "ldp q16, q17, [%[init], #128]\n"
      "ldp q18, q19, [%[init], #160]\n"
      "ldp q20, q21, [%[init], #192]\n"
      "ldp q22, q23, [%[init], #224]\n"
      "ldp q24, q25, [%[init], #256]\n"
      "ldp q26, q27, [%[init], #288]\n"
      "ldp q28, q29, [%[init], #320]\n"
      "ldp q30, q31, [%[init], #352]\n"
      "2:\n"
      "ldr x10, [%[taps]], #8\n"
      "add x11, x10, %[as]\n"
      "add x12, x11, %[as]\n"
      "add x13, x12, %[as]\n"
      "mov x14, %[kgs]\n"
      "1:\n"
      "ldr q0, [x10], #16\n"
      "ldr q1, [x11], #16\n"
      "ldp q4, q5, [%[b]], #32\n"
      "ldr q2, [x12], #16\n"
      "ldr q3, [x13], #16\n"
      "bfmmla v8.4s, v0.8h, v4.8h\n"
      "bfmmla v14.4s, v1.8h, v4.8h\n"
      "ldp q6, q7, [%[b]], #32\n"
      "bfmmla v20.4s, v2.8h, v4.8h\n"
      "bfmmla v26.4s, v3.8h, v4.8h\n"
      "bfmmla v9.4s, v0.8h, v5.8h\n"
      "bfmmla v15.4s, v1.8h, v5.8h\n"
      "bfmmla v21.4s, v2.8h, v5.8h\n"
      "bfmmla v27.4s, v3.8h, v5.8h\n"
      "ldp q4, q5, [%[b]], #32\n"
      "bfmmla v10.4s, v0.8h, v6.8h\n"
      "bfmmla v16.4s, v1.8h, v6.8h\n"
      "bfmmla v22.4s, v2.8h, v6.8h\n"
      "bfmmla v28.4s, v3.8h, v6.8h\n"
      "bfmmla v11.4s, v0.8h, v7.8h\n"
      "bfmmla v17.4s, v1.8h, v7.8h\n"
      "bfmmla v23.4s, v2.8h, v7.8h\n"
      "bfmmla v29.4s, v3.8h, v7.8h\n"
      "bfmmla v12.4s, v0.8h, v4.8h\n"
      "bfmmla v18.4s, v1.8h, v4.8h\n"
      "bfmmla v24.4s, v2.8h, v4.8h\n"
      "bfmmla v30.4s, v3.8h, v4.8h\n"
      "bfmmla v13.4s, v0.8h, v5.8h\n"
      "bfmmla v19.4s, v1.8h, v5.8h\n"
      "bfmmla v25.4s, v2.8h, v5.8h\n"
      "bfmmla v31.4s, v3.8h, v5.8h\n"
      "subs x14, x14, #1\n"
      "b.ne 1b\n"
      "subs %[nt], %[nt], #1\n"
      "b.ne 2b\n"
      "stp q8, q9, [%[acc]]\n"
      "stp q10, q11, [%[acc], #32]\n"
      "stp q12, q13, [%[acc], #64]\n"
      "stp q14, q15, [%[acc], #96]\n"
      "stp q16, q17, [%[acc], #128]\n"
      "stp q18, q19, [%[acc], #160]\n"
      "stp q20, q21, [%[acc], #192]\n"
      "stp q22, q23, [%[acc], #224]\n"
      "stp q24, q25, [%[acc], #256]\n"
      "stp q26, q27, [%[acc], #288]\n"
      "stp q28, q29, [%[acc], #320]\n"
      "stp q30, q31, [%[acc], #352]\n"
      : [taps] "+r"(taps), [nt] "+r"(ntaps), [b] "+r"(b)
      : [kgs] "r"(kgs), [as] "r"(astride), [init] "r"(init), [acc] "r"(acc)
      : "x10", "x11", "x12", "x13", "x14", "v0", "v1", "v2", "v3", "v4", "v5", "v6", "v7", "v8", "v9", "v10",
        "v11", "v12", "v13", "v14", "v15", "v16", "v17", "v18", "v19", "v20", "v21", "v22", "v23", "v24", "v25",
        "v26", "v27", "v28", "v29", "v30", "v31", "memory", "cc");
}

// Output-channel blocks of the packed conv weights (obssplat.cpu.ops.pack_conv_bf16): 12 channels each,
// then a last block of 8 (≤ 8 left) or 12 (zero-padded).
struct ConvBlocks {
  int64_t n12, tail;  // tail: 0, 8 or 12
  explicit ConvBlocks(int64_t cout) {
    n12 = cout / 12;
    const int64_t rem = cout - 12 * n12;
    tail = rem == 0 ? 0 : (rem <= 8 ? 8 : 12);
  }
  int64_t width() const { return 12 * n12 + tail; }
};

// One output row: out[x][o] = bias[o] + Σ_{ky,kx,c} x[y + ky][x + kx][c] · w[ky][kx][c][o], tiles of 8
// pixels × 12 (asm, 24 BFMMLA accumulators) or 8 (the last block if 8 wide) output channels. Cout is even;
// only real channels are stored. xrow0: padded row y + 0 of pad_to_pairs_bf16 (layers = KW > 1 ? 2 : 1).
// Epilogue, in order: · scale[o] + shift[o] (if scale), act (1: tanh-GELU as gelu_tanh, 2: ReLU,
// 3: LeakyReLU 0.1), + res (same layout as `out`).
template <int KH, int KW>
static void conv_bf16_row(const bfloat16_t* xrow0, const bfloat16_t* wpk, const float* bias, float* out, int64_t W,
                          int64_t Wp, int64_t Cin, int64_t Cout, const float* res = nullptr, int act = 0,
                          const float* scale = nullptr, const float* shift = nullptr, bfloat16_t* pout = nullptr,
                          int64_t pWp = 0) {
  const int64_t kgroups = Cin / 4;
  const int64_t row_stride = Wp * Cin * (KW > 1 ? 2 : 1);
  const ConvBlocks blocks(Cout);
  const int64_t nblocks = blocks.n12 + (blocks.tail ? 1 : 0);
  // the asm tile pays ~70 extra loads / stores per tile: worth it from 16 k-steps (64 channels of a 1 x 1 conv)
  const bool use_asm = KH * KW * kgroups >= 16;
  // segments of the row whose input neighbourhood (KH padded rows, both pair layouts) stays in L2 while every
  // output-channel block passes over it (wide rows of many channels would otherwise stream it from L3 once per
  // block)
  constexpr int64_t budget = 192 * 1024;
  const int64_t px_bytes = KH * (KW > 1 ? 2 : 1) * Cin * static_cast<int64_t>(sizeof(bfloat16_t));
  const int64_t seg = std::max<int64_t>(8, budget / px_bytes / 8 * 8);
  alignas(16) float init[96], accbuf[96];
  // many input channels: a block's weights (all taps) exceed L1; the full blocks then run one kernel row at a
  // time over the segment (weights of one row in L1), the accumulators kept in memory between rows (the same
  // accumulation order: taps ascending)
  const bool split_rows = use_asm && KH > 1 && 12 * KH * KW * Cin * static_cast<int64_t>(sizeof(bfloat16_t)) > 64 * 1024;
  const int64_t nfull = blocks.n12 + (blocks.tail == 12 ? 1 : 0);
  const int64_t astride = 2 * Cin * static_cast<int64_t>(sizeof(bfloat16_t));
  std::vector<float> part;  // [full block][tile of the segment][24 accumulators]
  for (int64_t xs = 0; xs < W; xs += seg) {
  const int64_t xe = std::min(W, xs + seg), ntiles = (xe - xs + 7) / 8;
  if (split_rows) {
    part.resize(nfull * ntiles * 96);
    for (int ky = 0; ky < KH; ++ky) {
      for (int64_t nb = 0; nb < nfull; ++nb) {
        if (ky == 0)
          for (int j = 0; j < 6; ++j) {
            const int64_t o = nb * 12 + 2 * j;
            const bool real = o < Cout;
            const float b0 = bias && real ? bias[o] : 0.f, b1 = bias && real ? bias[o + 1] : 0.f;
            const float tmp[4] = {b0, b1, b0, b1};
            for (int i = 0; i < 4; ++i) std::memcpy(init + (i * 6 + j) * 4, tmp, sizeof(tmp));
          }
        const bfloat16_t* wky = wpk + (nb * KH * KW + ky * KW) * kgroups * 48;
        for (int64_t ti = 0; ti < ntiles; ++ti) {
          const int64_t xb = xs + 8 * ti;
          const bfloat16_t* taps[KW];
          for (int kx = 0; kx < KW; ++kx)
            taps[kx] = xrow0 + ky * row_stride + ((kx & 1) ? Wp * Cin : 0) + ((xb + kx) / 2) * 2 * Cin;
          float* p = part.data() + (nb * ntiles + ti) * 96;
          bfmmla_tile_8x12(taps, KW, kgroups, astride, wky, ky == 0 ? init : p, p);
        }
      }
    }
  }
  for (int64_t nb = 0; nb < nblocks; ++nb) {
    const bool full = nb < blocks.n12 || blocks.tail == 12;
    const int nj = full ? 6 : 4;  // channel pairs in the block
    const int64_t o0 = nb * 12;
    const bfloat16_t* wnb = wpk + nb * (KH * KW * kgroups) * 48;
    float32x4_t binit[6], sc[6], sh[6];
    for (int j = 0; j < nj; ++j) {
      const int64_t o = o0 + 2 * j;
      const bool real = o < Cout;
      const float b0 = bias && real ? bias[o] : 0.f, b1 = bias && real ? bias[o + 1] : 0.f;
      const float tmp[4] = {b0, b1, b0, b1};
      binit[j] = vld1q_f32(tmp);
      if (scale) {
        const float s0 = real ? scale[o] : 0.f, s1 = real ? scale[o + 1] : 0.f;
        const float t0 = real ? shift[o] : 0.f, t1 = real ? shift[o + 1] : 0.f;
        const float sv[4] = {s0, s1, s0, s1}, tv[4] = {t0, t1, t0, t1};
        sc[j] = vld1q_f32(sv);
        sh[j] = vld1q_f32(tv);
      }
    }
    if (full)
      for (int i = 0; i < 4; ++i)
        for (int j = 0; j < 6; ++j) vst1q_f32(init + (i * 6 + j) * 4, binit[j]);
    for (int64_t xb = xs; xb < std::min(W, xs + seg); xb += 8) {
      // pixel pairs (xb + 2i + kx, xb + 2i + 1 + kx): pair (xb + kx) / 2 + i of E (even kx) or O (odd kx)
      const bfloat16_t* taps[KH * KW];
      for (int ky = 0; ky < KH; ++ky)
        for (int kx = 0; kx < KW; ++kx)
          taps[ky * KW + kx] = xrow0 + ky * row_stride + ((kx & 1) ? Wp * Cin : 0) + ((xb + kx) / 2) * 2 * Cin;
      float32x4_t acc[4][6];
      if (full && split_rows) {
        const float* p = part.data() + (nb * ntiles + (xb - xs) / 8) * 96;
        for (int i = 0; i < 4; ++i)
          for (int j = 0; j < 6; ++j) acc[i][j] = vld1q_f32(p + (i * 6 + j) * 4);
      } else if (full && use_asm) {
        bfmmla_tile_8x12(taps, KH * KW, kgroups, astride, wnb, init, accbuf);
        for (int i = 0; i < 4; ++i)
          for (int j = 0; j < 6; ++j) acc[i][j] = vld1q_f32(accbuf + (i * 6 + j) * 4);
      } else {  // operands 0-3 (and 4-5 of a 12-wide block) with intrinsics: [taps][kg][nj operands]
        const int64_t bstride = full ? 48 : 32;
        for (int i = 0; i < 4; ++i)
          for (int j = 0; j < 4; ++j) acc[i][j] = binit[j];
        for (int t = 0; t < KH * KW; ++t) {
          const bfloat16_t* wt = wnb + t * kgroups * bstride;
          for (int64_t kg = 0; kg < kgroups; ++kg) {
            const bfloat16_t* ak = taps[t] + 8 * kg;
            bfloat16x8_t a[4];
            for (int i = 0; i < 4; ++i) a[i] = vld1q_bf16(ak + i * 2 * Cin);
            const bfloat16_t* wk = wt + kg * bstride;
            const bfloat16x8_t b0 = vld1q_bf16(wk), b1 = vld1q_bf16(wk + 8);
            const bfloat16x8_t b2 = vld1q_bf16(wk + 16), b3 = vld1q_bf16(wk + 24);
            for (int i = 0; i < 4; ++i) {
              acc[i][0] = vbfmmlaq_f32(acc[i][0], a[i], b0);
              acc[i][1] = vbfmmlaq_f32(acc[i][1], a[i], b1);
              acc[i][2] = vbfmmlaq_f32(acc[i][2], a[i], b2);
              acc[i][3] = vbfmmlaq_f32(acc[i][3], a[i], b3);
            }
          }
        }
        if (full) {
          for (int i = 0; i < 4; ++i) {
            acc[i][4] = binit[4];
            acc[i][5] = binit[5];
          }
          for (int t = 0; t < KH * KW; ++t) {
            const bfloat16_t* wt = wnb + t * kgroups * 48 + 32;
            for (int64_t kg = 0; kg < kgroups; ++kg) {
              const bfloat16_t* ak = taps[t] + 8 * kg;
              const bfloat16_t* wk = wt + kg * 48;
              const bfloat16x8_t b4 = vld1q_bf16(wk), b5 = vld1q_bf16(wk + 8);
              for (int i = 0; i < 4; ++i) {
                const bfloat16x8_t a = vld1q_bf16(ak + i * 2 * Cin);
                acc[i][4] = vbfmmlaq_f32(acc[i][4], a, b4);
                acc[i][5] = vbfmmlaq_f32(acc[i][5], a, b5);
              }
            }
          }
        }
      }
      for (int i = 0; i < 4; ++i) {
        const int64_t x0 = xb + 2 * i;
        if (pout) {  // BF16 into the next 3 × 3 conv's padded input (pixel x → padded pixel x + 1): E and O
          float32x4_t v[6];
          for (int j = 0; j < nj; ++j) {
            v[j] = acc[i][j];
            if (scale) v[j] = vaddq_f32(vmulq_f32(v[j], sc[j]), sh[j]);
            if (act == 2)
              v[j] = vmaxq_f32(v[j], vdupq_n_f32(0.f));
            else if (act == 3)
              v[j] = vbslq_f32(vcgtq_f32(v[j], vdupq_n_f32(0.f)), v[j], vmulq_f32(v[j], vdupq_n_f32(0.1f)));
          }
          for (int q = 0; q < nj / 2; ++q) {
            const int64_t o = o0 + 4 * q;
            if (o >= Cout) break;
            const float64x2_t a = vreinterpretq_f64_f32(v[2 * q]), b = vreinterpretq_f64_f32(v[2 * q + 1]);
            const bfloat16x4_t px[2] = {vcvt_bf16_f32(vreinterpretq_f32_f64(vzip1q_f64(a, b))),
                                        vcvt_bf16_f32(vreinterpretq_f32_f64(vzip2q_f64(a, b)))};
            for (int k = 0; k < 2; ++k) {
              const int64_t xx = x0 + k;
              if (xx >= W) break;
              const int64_t p = xx + 1;
              vst1_bf16(pout + ((p >> 1) * (Cout / 4) + o / 4) * 8 + (p & 1) * 4, px[k]);
              vst1_bf16(pout + pWp * Cout + ((xx >> 1) * (Cout / 4) + o / 4) * 8 + (xx & 1) * 4, px[k]);
            }
          }
          continue;
        }
        for (int j = 0; j < nj; ++j) {
          const int64_t o = o0 + 2 * j;
          if (o >= Cout) break;
          float32x4_t v = acc[i][j];
          if (scale) v = vaddq_f32(vmulq_f32(v, sc[j]), sh[j]);
          if (act == 1)
            v = gelu_tanh_f32x4(v);
          else if (act == 2)
            v = vmaxq_f32(v, vdupq_n_f32(0.f));
          else if (act == 3)  // LeakyReLU(0.1): x > 0 ? x : x · 0.1
            v = vbslq_f32(vcgtq_f32(v, vdupq_n_f32(0.f)), v, vmulq_f32(v, vdupq_n_f32(0.1f)));
          float32x2_t lo = vget_low_f32(v), hi = vget_high_f32(v);
          if (x0 < W) {
            if (res) lo = vadd_f32(vld1_f32(res + x0 * Cout + o), lo);
            vst1_f32(out + x0 * Cout + o, lo);
          }
          if (x0 + 1 < W) {
            if (res) hi = vadd_f32(vld1_f32(res + (x0 + 1) * Cout + o), hi);
            vst1_f32(out + (x0 + 1) * Cout + o, hi);
          }
        }
      }
    }
  }
  }
}
#endif

// x [N, Cin, H, W] FP32; wpk: weights packed by obssplat.cpu.ops.pack_conv_bf16; a kernel_h × kernel_w
// (odd) stride-1 convolution with "same" zero padding; returns the FP32 output [N, H, W, Cout]
// (channels-last). xs: one or more sources [N, C_i, H, W] (any strides), concatenated along the channels.
#if defined(OBSSPLAT_HAVE_BFMMLA)
// The rows of a BF16 convolution over the padded pair-layout input xp ([N][Hp][layers][Wp][Cin], pad_to_pairs_bf16).
// FP32 output [N, H, W, Cout]; or, with out_padded, the BF16 padded pair-layout input of a following 3 × 3
// convolution ([N, H + 2, 2, Wp2, Cout], zero borders): the values that convolution's own padding pass would
// produce (round to nearest even of the same FP32 results).
static torch::Tensor conv2d_bf16_rows(const bfloat16_t* xp, int64_t N, int64_t H, int64_t W, int64_t Cin, int64_t Wp,
                                      int layers, int kh, int kw, const torch::Tensor& wpk,
                                      const c10::optional<torch::Tensor>& bias, int64_t cout,
                                      const c10::optional<torch::Tensor>& scale,
                                      const c10::optional<torch::Tensor>& shift,
                                      const c10::optional<torch::Tensor>& residual, int64_t act, bool out_padded,
                                      const torch::TensorOptions& opts) {
  const int64_t Hp = H + 2 * (kh / 2);
  const float* bp = nullptr;
  torch::Tensor bc;
  if (bias.has_value() && bias->defined()) {
    bc = bias->to(at::kFloat).contiguous();
    TORCH_CHECK(bc.numel() == cout, "bias size");
    bp = bc.data_ptr<float>();
  }
  TORCH_CHECK(act >= 0 && act <= 4, "act: 0 (none), 1 (tanh-GELU), 2 (ReLU), 3 (LeakyReLU 0.1), 4 (tanh)");
  TORCH_CHECK(act != 4 || !(residual.has_value() && residual->defined()), "tanh without residual");
  TORCH_CHECK(!out_padded || ((act == 0 || act == 2 || act == 3) && !(residual.has_value() && residual->defined()) &&
                              cout % 4 == 0),
              "padded output: act none / ReLU / LeakyReLU, no residual, Cout % 4 == 0");
  torch::Tensor sc, sh, rc;
  const float *scp = nullptr, *shp = nullptr, *rp = nullptr;
  if (scale.has_value() && scale->defined()) {
    TORCH_CHECK(shift.has_value() && shift->defined(), "scale needs shift");
    sc = scale->to(at::kFloat).contiguous();
    sh = shift->to(at::kFloat).contiguous();
    TORCH_CHECK(sc.numel() == N * cout && sh.numel() == N * cout, "scale / shift [N, Cout]");
    scp = sc.data_ptr<float>();
    shp = sh.data_ptr<float>();
  }
  if (residual.has_value() && residual->defined()) {
    rc = residual->contiguous();  // [N, H, W, Cout]
    TORCH_CHECK(rc.scalar_type() == at::kFloat && rc.numel() == N * H * W * cout, "residual [N, H, W, Cout]");
    rp = rc.data_ptr<float>();
  }
  const int64_t Wp2 = (W + 2 + 8 + 1) / 2 * 2;  // the padded width of a following 3 × 3 convolution
  torch::Tensor out = out_padded ? torch::empty({N, H + 2, 2, Wp2, cout}, opts.dtype(at::kBFloat16))
                                 : torch::empty({N, H, W, cout}, opts);
  float* op = out_padded ? nullptr : out.data_ptr<float>();
  bfloat16_t* pp = out_padded ? reinterpret_cast<bfloat16_t*>(out.data_ptr<at::BFloat16>()) : nullptr;
  const int64_t prow = 2 * Wp2 * cout;  // one padded row (both layouts)
  const auto* wp = reinterpret_cast<const bfloat16_t*>(wpk.data_ptr<at::BFloat16>());
  // tanh: a separate pass over each finished output row (L2-resident) - inside the GEMM's store it is
  // latency-bound
  const bool tanh_rows = act == 4;
  const int a = tanh_rows ? 0 : static_cast<int>(act);
  at::parallel_for(0, N * H, 1, [&](int64_t begin, int64_t end) {
    for (int64_t r = begin; r < end; ++r) {
      const int64_t n = r / H, y = r % H;
      const bfloat16_t* xrow0 = xp + (n * Hp + y) * Wp * Cin * layers;  // padded row y + 0
      float* orow = op ? op + r * W * cout : nullptr;
      bfloat16_t* prow_out = nullptr;
      if (pp) {  // padded row y + 1 of the next convolution's input: zero its border pixels (+ rows 0, H + 1)
        bfloat16_t* base = pp + (n * (H + 2) + y + 1) * prow;
        if (y == 0) std::memset(base - prow, 0, prow * sizeof(bfloat16_t));
        if (y == H - 1) std::memset(base + prow, 0, prow * sizeof(bfloat16_t));
        const bfloat16x4_t zero = vreinterpret_bf16_u16(vdup_n_u16(0));
        for (int64_t c4 = 0; c4 < cout / 4; ++c4) {
          vst1_bf16(base + c4 * 8, zero);  // E: padded pixel 0
          for (int64_t p = W + 1; p < Wp2; ++p) vst1_bf16(base + ((p >> 1) * (cout / 4) + c4) * 8 + (p & 1) * 4, zero);
          for (int64_t i = W; i < Wp2; ++i)  // O: padded pixels W + 1.. (index pixel − 1), and the last slot
            vst1_bf16(base + Wp2 * cout + ((i >> 1) * (cout / 4) + c4) * 8 + (i & 1) * 4, zero);
        }
        prow_out = base;
      }
      const float* rrow = rp ? rp + r * W * cout : nullptr;
      const float* s = scp ? scp + n * cout : nullptr;
      const float* t = shp ? shp + n * cout : nullptr;
      if (kh == 3)
        conv_bf16_row<3, 3>(xrow0, wp, bp, orow, W, Wp, Cin, cout, rrow, a, s, t, prow_out, Wp2);
      else if (kw == 5)
        conv_bf16_row<1, 5>(xrow0, wp, bp, orow, W, Wp, Cin, cout, rrow, a, s, t, prow_out, Wp2);
      else if (kh == 5)
        conv_bf16_row<5, 1>(xrow0, wp, bp, orow, W, Wp, Cin, cout, rrow, a, s, t, prow_out, Wp2);
      else
        conv_bf16_row<1, 1>(xrow0, wp, bp, orow, W, Wp, Cin, cout, rrow, a, s, t, prow_out, Wp2);
      if (tanh_rows) tanh_inplace(orow, W * cout);
    }
  });
  return out;
}
#endif

torch::Tensor conv2d_bf16_multi(std::vector<torch::Tensor> xs, torch::Tensor wpk, c10::optional<torch::Tensor> bias,
                                int64_t kernel_h, int64_t kernel_w, int64_t cout, c10::optional<torch::Tensor> scale,
                                c10::optional<torch::Tensor> shift, c10::optional<torch::Tensor> residual,
                                int64_t act, bool out_padded) {
#if !defined(OBSSPLAT_HAVE_BFMMLA)
  TORCH_CHECK(false, "conv2d_bf16 needs BF16 vector arithmetic (BFMMLA)");
#else
  TORCH_CHECK(!xs.empty(), "at least one input");
  const torch::Tensor& x = xs[0];
  int64_t Cin = 0;
  for (const auto& t : xs) {
    TORCH_CHECK(t.dim() == 4 && (t.scalar_type() == at::kFloat || t.scalar_type() == at::kBFloat16) && t.device().is_cpu(),
                "x [N,C,H,W] float32 or bfloat16 (CPU)");
    TORCH_CHECK(t.size(0) == x.size(0) && t.size(2) == x.size(2) && t.size(3) == x.size(3), "inputs: same N, H, W");
    Cin += t.size(1);
  }
  const int kh = static_cast<int>(kernel_h), kw = static_cast<int>(kernel_w);
  const bool known = (kh == 1 && kw == 1) || (kh == 3 && kw == 3) || (kh == 1 && kw == 5) || (kh == 5 && kw == 1);
  TORCH_CHECK(known, "kernel 1x1, 3x3, 1x5 or 5x1");
  TORCH_CHECK(wpk.scalar_type() == at::kBFloat16 && wpk.is_contiguous(), "packed bf16 weights");
  const int64_t N = x.size(0), H = x.size(2), W = x.size(3);
  TORCH_CHECK(Cin % 4 == 0 && cout % 2 == 0, "Cin % 4 == 0 and even Cout");
  TORCH_CHECK(wpk.numel() == kh * kw * Cin * ConvBlocks(cout).width(), "packed weight size (pack_conv_bf16)");
  const int64_t ph = kh / 2, pw = kw / 2;
  const int64_t Hp = H + 2 * ph;
  const int64_t Wp = (W + 2 * pw + 8 + 1) / 2 * 2;  // + slack for the last 8-pixel tile (even: pixel pairs)
  const int layers = kw > 1 ? 2 : 1;               // pair layouts: even-aligned (+ odd-aligned for odd taps)
  auto xpad = torch::empty({N * Hp * Wp * Cin * layers}, x.options().dtype(at::kBFloat16));
  auto* xp = reinterpret_cast<bfloat16_t*>(xpad.data_ptr<at::BFloat16>());
  pad_to_pairs_bf16(xs, xp, ph, pw, Wp, layers);
  return conv2d_bf16_rows(xp, N, H, W, Cin, Wp, layers, kh, kw, wpk, bias, cout, scale, shift, residual, act,
                          out_padded, x.options());
#endif
}

// A 3 × 3 convolution of a padded BF16 pair-layout input [N, H + 2, 2, Wp, Cin] (conv2d_bf16_multi's
// out_padded output) of width W: conv2d_bf16 without its padding pass.
torch::Tensor conv2d_bf16_padded(torch::Tensor xpad, int64_t W, torch::Tensor wpk, c10::optional<torch::Tensor> bias,
                                 int64_t cout, c10::optional<torch::Tensor> scale, c10::optional<torch::Tensor> shift,
                                 c10::optional<torch::Tensor> residual, int64_t act) {
#if !defined(OBSSPLAT_HAVE_BFMMLA)
  TORCH_CHECK(false, "conv2d_bf16 needs BF16 vector arithmetic (BFMMLA)");
#else
  TORCH_CHECK(xpad.dim() == 5 && xpad.scalar_type() == at::kBFloat16 && xpad.is_contiguous() && xpad.size(2) == 2,
              "padded input [N, H + 2, 2, Wp, C] bfloat16");
  const int64_t N = xpad.size(0), H = xpad.size(1) - 2, Wp = xpad.size(3), Cin = xpad.size(4);
  TORCH_CHECK(Wp == (W + 2 + 8 + 1) / 2 * 2 && Cin % 4 == 0, "padded width");
  TORCH_CHECK(wpk.scalar_type() == at::kBFloat16 && wpk.is_contiguous() && wpk.numel() == 9 * Cin * ConvBlocks(cout).width(),
              "packed 3 x 3 bf16 weights");
  const auto* xp = reinterpret_cast<const bfloat16_t*>(xpad.data_ptr<at::BFloat16>());
  return conv2d_bf16_rows(xp, N, H, W, Cin, Wp, 2, 3, 3, wpk, bias, cout, scale, shift, residual, act, false,
                          xpad.options().dtype(at::kFloat));
#endif
}

// conv2d_bf16_padded (no scale / shift / residual; act none / ReLU / LeakyReLU) delivered as the BF16 padded input
// of a following 3 x 3 convolution (the values that convolution's own padding pass would produce): a chain of
// 3 x 3 convolutions without FP32 intermediates or padding passes.
torch::Tensor conv2d_bf16_padded_to_padded(torch::Tensor xpad, int64_t W, torch::Tensor wpk,
                                           c10::optional<torch::Tensor> bias, int64_t cout, int64_t act) {
#if !defined(OBSSPLAT_HAVE_BFMMLA)
  TORCH_CHECK(false, "conv2d_bf16 needs BF16 vector arithmetic (BFMMLA)");
#else
  TORCH_CHECK(xpad.dim() == 5 && xpad.scalar_type() == at::kBFloat16 && xpad.is_contiguous() && xpad.size(2) == 2,
              "padded input [N, H + 2, 2, Wp, C] bfloat16");
  const int64_t N = xpad.size(0), H = xpad.size(1) - 2, Wp = xpad.size(3), Cin = xpad.size(4);
  TORCH_CHECK(Wp == (W + 2 + 8 + 1) / 2 * 2 && Cin % 4 == 0, "padded width");
  TORCH_CHECK(wpk.scalar_type() == at::kBFloat16 && wpk.is_contiguous() && wpk.numel() == 9 * Cin * ConvBlocks(cout).width(),
              "packed 3 x 3 bf16 weights");
  const auto* xp = reinterpret_cast<const bfloat16_t*>(xpad.data_ptr<at::BFloat16>());
  return conv2d_bf16_rows(xp, N, H, W, Cin, Wp, 2, 3, 3, wpk, bias, cout, c10::nullopt, c10::nullopt, c10::nullopt,
                          act, true, xpad.options().dtype(at::kFloat));
#endif
}

torch::Tensor conv2d_bf16(torch::Tensor x, torch::Tensor wpk, c10::optional<torch::Tensor> bias, int64_t kernel_h,
                          int64_t kernel_w, int64_t cout, c10::optional<torch::Tensor> scale,
                          c10::optional<torch::Tensor> shift, c10::optional<torch::Tensor> residual, int64_t act) {
  return conv2d_bf16_multi({x}, wpk, bias, kernel_h, kernel_w, cout, scale, shift, residual, act, false);
}


// ---------------------------------------------------------------------- bilinear sample (border)

// out[b, c, y, x] = field[b, c] sampled bilinearly at pixel position coords[b, :, y, x] = (px, py), positions
// clamped to the frame (border padding): grid_sample(bilinear, border, align_corners=True) of the normalised
// grid 2·p/(size − 1) − 1, in pixel units directly (no normalisation round trip). FP32. field [B, C, H, W]
// (any strides), coords [B, 2, H, W] → [B, C, H, W].
torch::Tensor bilinear_sample_border(torch::Tensor field, torch::Tensor coords) {
  TORCH_CHECK(field.dim() == 4 && field.scalar_type() == at::kFloat, "field [B,C,H,W] float32");
  TORCH_CHECK(coords.dim() == 4 && coords.size(1) == 2 && coords.scalar_type() == at::kFloat, "coords [B,2,H,W] float32");
  const int64_t B = field.size(0), C = field.size(1), H = field.size(2), W = field.size(3);
  TORCH_CHECK(coords.size(0) == B && coords.size(2) == H && coords.size(3) == W, "coords shape");
  auto f = field.contiguous();
  auto cc = coords.contiguous();
  auto out = torch::empty({B, C, H, W}, field.options());
  const float* fp = f.data_ptr<float>();
  const float* cp = cc.data_ptr<float>();
  float* op = out.data_ptr<float>();
  const float wmax = static_cast<float>(W - 1), hmax = static_cast<float>(H - 1);
  at::parallel_for(0, B * H, 1, [&](int64_t begin, int64_t end) {
    std::vector<int64_t> o00(W), o01(W), o10(W), o11(W);
    std::vector<float> w00(W), w01(W), w10(W), w11(W);
    for (int64_t r = begin; r < end; ++r) {
      const int64_t b = r / H, y = r % H;
      const float* cx = cp + (b * 2 * H + y) * W;
      const float* cy = cx + H * W;
      for (int64_t x = 0; x < W; ++x) {
        // clamped as grid_sample's border padding (std::min / std::max argument order: NaN → the far border)
        const float ix = std::min(wmax, std::max(cx[x], 0.f)), iy = std::min(hmax, std::max(cy[x], 0.f));
        const float fx = std::floor(ix), fy = std::floor(iy);
        const int64_t x0 = std::min<int64_t>(std::max<int64_t>(static_cast<int64_t>(fx), 0), W - 1);
        const int64_t y0 = std::min<int64_t>(std::max<int64_t>(static_cast<int64_t>(fy), 0), H - 1);
        const int64_t x1 = std::min<int64_t>(x0 + 1, W - 1), y1 = std::min<int64_t>(y0 + 1, H - 1);
        // grid_sample's weights: w = x − floor(x), e = 1 − w (n, s likewise); nw = s·e, ne = s·w, sw = n·e, se = n·w
        const float tw = ix - fx, te = 1.f - tw, tn = iy - fy, ts = 1.f - tn;
        w00[x] = ts * te;
        w01[x] = ts * tw;
        w10[x] = tn * te;
        w11[x] = tn * tw;
        o00[x] = y0 * W + x0;
        o01[x] = y0 * W + x1;
        o10[x] = y1 * W + x0;
        o11[x] = y1 * W + x1;
      }
      for (int64_t c = 0; c < C; ++c) {
        const float* plane = fp + (b * C + c) * H * W;
        float* orow = op + ((b * C + c) * H + y) * W;
        for (int64_t x = 0; x < W; ++x)
          orow[x] = w00[x] * plane[o00[x]] + w01[x] * plane[o01[x]] + w10[x] * plane[o10[x]] + w11[x] * plane[o11[x]];
      }
    }
  });
  return out;
}

// ------------------------------------------------------------------------- RAFT correlation lookup

// RAFT's correlation-pyramid lookup: for every pixel m = (b, y, x) and level l, the (2r + 1)² bilinear samples
// (zero outside) of pyramid[l][m] ([Hl, Wl]) at (cx / 2^l + dx, cy / 2^l + dy), dx, dy ∈ [−r, r] (c = coords[b, :, y,
// x], (x, y)); channel l·(2r + 1)² + (dx + r)·(2r + 1) + (dy + r). Output [B, H, W, L·(2r + 1)²] (channels-last).
torch::Tensor corr_lookup(std::vector<torch::Tensor> pyramid, torch::Tensor coords, int64_t radius) {
  TORCH_CHECK(coords.dim() == 4 && coords.size(1) == 2 && coords.scalar_type() == at::kFloat, "coords [B,2,H,W] float");
  const int64_t B = coords.size(0), H = coords.size(2), W = coords.size(3), M = B * H * W;
  const int64_t L = static_cast<int64_t>(pyramid.size()), side = 2 * radius + 1, S = side * side;
  std::vector<torch::Tensor> vols;
  std::vector<const float*> vp;
  std::vector<int64_t> hl, wl;
  for (auto& v : pyramid) {
    TORCH_CHECK(v.scalar_type() == at::kFloat && v.dim() == 4 && v.size(0) == M && v.size(1) == 1, "level [M,1,h,w]");
    vols.push_back(v.contiguous());
    vp.push_back(vols.back().data_ptr<float>());
    hl.push_back(v.size(2));
    wl.push_back(v.size(3));
  }
  auto c = coords.contiguous();
  const float* cp = c.data_ptr<float>();
  auto out = torch::empty({B, H, W, L * S}, coords.options());
  float* op = out.data_ptr<float>();
  at::parallel_for(0, M, 16, [&](int64_t begin, int64_t end) {
    for (int64_t m = begin; m < end; ++m) {
      const int64_t b = m / (H * W), p = m % (H * W);
      float cx = cp[(b * 2) * H * W + p], cy = cp[(b * 2 + 1) * H * W + p];
      float* o = op + m * L * S;
      for (int64_t l = 0; l < L; ++l, o += S) {
        const int64_t h = hl[l], w = wl[l];
        const float* v = vp[l] + m * h * w;
        for (int64_t i = 0; i < side; ++i) {
          const float px = cx + static_cast<float>(i - radius);
          const float fx0 = std::floor(px);
          const int64_t x0 = static_cast<int64_t>(fx0);
          const float wx1 = px - fx0, wx0 = (fx0 + 1.f) - px;
          const bool in0 = x0 >= 0 && x0 < w, in1 = x0 + 1 >= 0 && x0 + 1 < w;
          for (int64_t j = 0; j < side; ++j) {
            const float py = cy + static_cast<float>(j - radius);
            const float fy0 = std::floor(py);
            const int64_t y0 = static_cast<int64_t>(fy0);
            const float wy1 = py - fy0, wy0 = (fy0 + 1.f) - py;
            const bool iny0 = y0 >= 0 && y0 < h, iny1 = y0 + 1 >= 0 && y0 + 1 < h;
            float s = 0.f;
            if (iny0 && in0) s += wx0 * wy0 * v[y0 * w + x0];
            if (iny0 && in1) s += wx1 * wy0 * v[y0 * w + x0 + 1];
            if (iny1 && in0) s += wx0 * wy1 * v[(y0 + 1) * w + x0];
            if (iny1 && in1) s += wx1 * wy1 * v[(y0 + 1) * w + x0 + 1];
            o[i * side + j] = s;
          }
        }
        cx *= 0.5f;
        cy *= 0.5f;
      }
    }
  });
  return out;
}

// ------------------------------------------------------------------------------- FP32 conv

#if defined(__ARM_NEON)
// 4 × 4 FP32 transpose: rows r0..r3 → columns c0..c3.
static inline void transpose4x4(float32x4_t r0, float32x4_t r1, float32x4_t r2, float32x4_t r3, float32x4_t& c0,
                                float32x4_t& c1, float32x4_t& c2, float32x4_t& c3) {
  const float32x4_t t0 = vtrn1q_f32(r0, r1), t1 = vtrn2q_f32(r0, r1);
  const float32x4_t t2 = vtrn1q_f32(r2, r3), t3 = vtrn2q_f32(r2, r3);
  c0 = vreinterpretq_f32_f64(vtrn1q_f64(vreinterpretq_f64_f32(t0), vreinterpretq_f64_f32(t2)));
  c1 = vreinterpretq_f32_f64(vtrn1q_f64(vreinterpretq_f64_f32(t1), vreinterpretq_f64_f32(t3)));
  c2 = vreinterpretq_f32_f64(vtrn2q_f64(vreinterpretq_f64_f32(t0), vreinterpretq_f64_f32(t2)));
  c3 = vreinterpretq_f32_f64(vtrn2q_f64(vreinterpretq_f64_f32(t1), vreinterpretq_f64_f32(t3)));
}
#endif

#if defined(__ARM_NEON)
// One output row of 8 output channels, 8 pixels per register tile (8 × 2 vectors of 4 channels):
// out[co][x] = bias[co] + Σ_{ky, kx, c} w[co][c][ky][kx] · in[c][y + ky − ph][x + kx − pw] (FP32 fused multiply-adds
// in the order ky, kx, c). xp: the zero-padded input at padded row y, channels-last [Hp][Wp][Cp] (Cp = C rounded
// up to 4, zeros); wcb: [KH][KW][Cp][8]; orow[co]: output row of channel co (planar); W % 8 tail handled.
template <int KH, int KW>
static void conv_f32_row(const float* xp, int64_t Cp, int64_t Wp, const float* wcb, const float* b8, float* const* orow,
                         int nco, int64_t W) {
  constexpr int PX = 8;
  const int64_t row = Wp * Cp;
  for (int64_t x0 = 0; x0 < W; x0 += PX) {
    float32x4_t acc[PX][2];
    const float32x4_t bl = vld1q_f32(b8), bh = vld1q_f32(b8 + 4);
    for (int p = 0; p < PX; ++p) {
      acc[p][0] = bl;
      acc[p][1] = bh;
    }
    for (int ky = 0; ky < KH; ++ky) {
      for (int kx = 0; kx < KW; ++kx) {
        const float* xr = xp + ky * row + (x0 + kx) * Cp;
        const float* wk = wcb + (ky * KW + kx) * Cp * 8;
        for (int64_t c = 0; c < Cp; c += 4) {
          float32x4_t xv[PX];
          for (int p = 0; p < PX; ++p) xv[p] = vld1q_f32(xr + p * Cp + c);
#define OBSSPLAT_F32_LANE(l)                                                                   \
  {                                                                                            \
    const float32x4_t w0 = vld1q_f32(wk + (c + l) * 8), w1 = vld1q_f32(wk + (c + l) * 8 + 4); \
    for (int p = 0; p < PX; ++p) {                                                             \
      acc[p][0] = vfmaq_laneq_f32(acc[p][0], w0, xv[p], l);                                    \
      acc[p][1] = vfmaq_laneq_f32(acc[p][1], w1, xv[p], l);                                    \
    }                                                                                          \
  }
          OBSSPLAT_F32_LANE(0)
          OBSSPLAT_F32_LANE(1)
          OBSSPLAT_F32_LANE(2)
          OBSSPLAT_F32_LANE(3)
#undef OBSSPLAT_F32_LANE
        }
      }
    }
    // [pixel][channel] → [channel][pixel]: 4 × 4 transposes
    float t[8][PX];
    for (int pg = 0; pg < PX; pg += 4) {
      for (int h = 0; h < 2; ++h) {
        float32x4_t c0, c1, c2, c3;
        transpose4x4(acc[pg][h], acc[pg + 1][h], acc[pg + 2][h], acc[pg + 3][h], c0, c1, c2, c3);
        vst1q_f32(t[4 * h] + pg, c0);
        vst1q_f32(t[4 * h + 1] + pg, c1);
        vst1q_f32(t[4 * h + 2] + pg, c2);
        vst1q_f32(t[4 * h + 3] + pg, c3);
      }
    }
    const int64_t n = std::min<int64_t>(PX, W - x0);
    for (int co = 0; co < nco; ++co) {
      if (n == PX) {
        vst1q_f32(orow[co] + x0, vld1q_f32(t[co]));
        vst1q_f32(orow[co] + x0 + 4, vld1q_f32(t[co] + 4));
      } else {
        std::memcpy(orow[co] + x0, t[co], n * sizeof(float));
      }
    }
  }
}

// 4 pixels × 24 output channels FP32 tile with 24 FMA accumulators (more independent chains than the 16 of
// an 8 × 8 tile: FMA latency 4 × 4 pipes): acc[(p · 6 + j) · 4 + l] (pixel p, channel 4j + l) = init[..] +
// Σ_taps Σ_c x_p[c] · w[c][4j + l], in the order taps, then c. taps[t]: pixel 0's input at tap t (pixel p at
// + p · pstride bytes, Cp channels, cgs = Cp / 4 groups); w: [taps][Cp][24] floats, contiguous.
static inline void fma_tile_4x24(const float* const* taps, int64_t ntaps, int64_t cgs, int64_t pstride,
                                 const float* w, const float* init, float* acc) {
  asm volatile(
      "ldp q8, q9, [%[init], #0]\n"
      "ldp q10, q11, [%[init], #32]\n"
      "ldp q12, q13, [%[init], #64]\n"
      "ldp q14, q15, [%[init], #96]\n"
      "ldp q16, q17, [%[init], #128]\n"
      "ldp q18, q19, [%[init], #160]\n"
      "ldp q20, q21, [%[init], #192]\n"
      "ldp q22, q23, [%[init], #224]\n"
      "ldp q24, q25, [%[init], #256]\n"
      "ldp q26, q27, [%[init], #288]\n"
      "ldp q28, q29, [%[init], #320]\n"
      "ldp q30, q31, [%[init], #352]\n"
      "2:\n"
      "ldr x10, [%[taps]], #8\n"
      "add x11, x10, %[ps]\n"
      "add x12, x11, %[ps]\n"
      "add x13, x12, %[ps]\n"
      "mov x14, %[cgs]\n"
      "1:\n"
      "ldr q0, [x10], #16\n"
      "ldr q1, [x11], #16\n"
      "ldr q2, [x12], #16\n"
      "ldr q3, [x13], #16\n"
      "ldp q4, q5, [%[w]], #32\n"
      "fmla v8.4s, v4.4s, v0.s[0]\n"
      "fmla v14.4s, v4.4s, v1.s[0]\n"
      "fmla v20.4s, v4.4s, v2.s[0]\n"
      "fmla v26.4s, v4.4s, v3.s[0]\n"
      "fmla v9.4s, v5.4s, v0.s[0]\n"
      "fmla v15.4s, v5.4s, v1.s[0]\n"
      "fmla v21.4s, v5.4s, v2.s[0]\n"
      "fmla v27.4s, v5.4s, v3.s[0]\n"
      "ldp q6, q7, [%[w]], #32\n"
      "fmla v10.4s, v6.4s, v0.s[0]\n"
      "fmla v16.4s, v6.4s, v1.s[0]\n"
      "fmla v22.4s, v6.4s, v2.s[0]\n"
      "fmla v28.4s, v6.4s, v3.s[0]\n"
      "fmla v11.4s, v7.4s, v0.s[0]\n"
      "fmla v17.4s, v7.4s, v1.s[0]\n"
      "fmla v23.4s, v7.4s, v2.s[0]\n"
      "fmla v29.4s, v7.4s, v3.s[0]\n"
      "ldp q4, q5, [%[w]], #32\n"
      "fmla v12.4s, v4.4s, v0.s[0]\n"
      "fmla v18.4s, v4.4s, v1.s[0]\n"
      "fmla v24.4s, v4.4s, v2.s[0]\n"
      "fmla v30.4s, v4.4s, v3.s[0]\n"
      "fmla v13.4s, v5.4s, v0.s[0]\n"
      "fmla v19.4s, v5.4s, v1.s[0]\n"
      "fmla v25.4s, v5.4s, v2.s[0]\n"
      "fmla v31.4s, v5.4s, v3.s[0]\n"
      "ldp q4, q5, [%[w]], #32\n"
      "fmla v8.4s, v4.4s, v0.s[1]\n"
      "fmla v14.4s, v4.4s, v1.s[1]\n"
      "fmla v20.4s, v4.4s, v2.s[1]\n"
      "fmla v26.4s, v4.4s, v3.s[1]\n"
      "fmla v9.4s, v5.4s, v0.s[1]\n"
      "fmla v15.4s, v5.4s, v1.s[1]\n"
      "fmla v21.4s, v5.4s, v2.s[1]\n"
      "fmla v27.4s, v5.4s, v3.s[1]\n"
      "ldp q6, q7, [%[w]], #32\n"
      "fmla v10.4s, v6.4s, v0.s[1]\n"
      "fmla v16.4s, v6.4s, v1.s[1]\n"
      "fmla v22.4s, v6.4s, v2.s[1]\n"
      "fmla v28.4s, v6.4s, v3.s[1]\n"
      "fmla v11.4s, v7.4s, v0.s[1]\n"
      "fmla v17.4s, v7.4s, v1.s[1]\n"
      "fmla v23.4s, v7.4s, v2.s[1]\n"
      "fmla v29.4s, v7.4s, v3.s[1]\n"
      "ldp q4, q5, [%[w]], #32\n"
      "fmla v12.4s, v4.4s, v0.s[1]\n"
      "fmla v18.4s, v4.4s, v1.s[1]\n"
      "fmla v24.4s, v4.4s, v2.s[1]\n"
      "fmla v30.4s, v4.4s, v3.s[1]\n"
      "fmla v13.4s, v5.4s, v0.s[1]\n"
      "fmla v19.4s, v5.4s, v1.s[1]\n"
      "fmla v25.4s, v5.4s, v2.s[1]\n"
      "fmla v31.4s, v5.4s, v3.s[1]\n"
      "ldp q4, q5, [%[w]], #32\n"
      "fmla v8.4s, v4.4s, v0.s[2]\n"
      "fmla v14.4s, v4.4s, v1.s[2]\n"
      "fmla v20.4s, v4.4s, v2.s[2]\n"
      "fmla v26.4s, v4.4s, v3.s[2]\n"
      "fmla v9.4s, v5.4s, v0.s[2]\n"
      "fmla v15.4s, v5.4s, v1.s[2]\n"
      "fmla v21.4s, v5.4s, v2.s[2]\n"
      "fmla v27.4s, v5.4s, v3.s[2]\n"
      "ldp q6, q7, [%[w]], #32\n"
      "fmla v10.4s, v6.4s, v0.s[2]\n"
      "fmla v16.4s, v6.4s, v1.s[2]\n"
      "fmla v22.4s, v6.4s, v2.s[2]\n"
      "fmla v28.4s, v6.4s, v3.s[2]\n"
      "fmla v11.4s, v7.4s, v0.s[2]\n"
      "fmla v17.4s, v7.4s, v1.s[2]\n"
      "fmla v23.4s, v7.4s, v2.s[2]\n"
      "fmla v29.4s, v7.4s, v3.s[2]\n"
      "ldp q4, q5, [%[w]], #32\n"
      "fmla v12.4s, v4.4s, v0.s[2]\n"
      "fmla v18.4s, v4.4s, v1.s[2]\n"
      "fmla v24.4s, v4.4s, v2.s[2]\n"
      "fmla v30.4s, v4.4s, v3.s[2]\n"
      "fmla v13.4s, v5.4s, v0.s[2]\n"
      "fmla v19.4s, v5.4s, v1.s[2]\n"
      "fmla v25.4s, v5.4s, v2.s[2]\n"
      "fmla v31.4s, v5.4s, v3.s[2]\n"
      "ldp q4, q5, [%[w]], #32\n"
      "fmla v8.4s, v4.4s, v0.s[3]\n"
      "fmla v14.4s, v4.4s, v1.s[3]\n"
      "fmla v20.4s, v4.4s, v2.s[3]\n"
      "fmla v26.4s, v4.4s, v3.s[3]\n"
      "fmla v9.4s, v5.4s, v0.s[3]\n"
      "fmla v15.4s, v5.4s, v1.s[3]\n"
      "fmla v21.4s, v5.4s, v2.s[3]\n"
      "fmla v27.4s, v5.4s, v3.s[3]\n"
      "ldp q6, q7, [%[w]], #32\n"
      "fmla v10.4s, v6.4s, v0.s[3]\n"
      "fmla v16.4s, v6.4s, v1.s[3]\n"
      "fmla v22.4s, v6.4s, v2.s[3]\n"
      "fmla v28.4s, v6.4s, v3.s[3]\n"
      "fmla v11.4s, v7.4s, v0.s[3]\n"
      "fmla v17.4s, v7.4s, v1.s[3]\n"
      "fmla v23.4s, v7.4s, v2.s[3]\n"
      "fmla v29.4s, v7.4s, v3.s[3]\n"
      "ldp q4, q5, [%[w]], #32\n"
      "fmla v12.4s, v4.4s, v0.s[3]\n"
      "fmla v18.4s, v4.4s, v1.s[3]\n"
      "fmla v24.4s, v4.4s, v2.s[3]\n"
      "fmla v30.4s, v4.4s, v3.s[3]\n"
      "fmla v13.4s, v5.4s, v0.s[3]\n"
      "fmla v19.4s, v5.4s, v1.s[3]\n"
      "fmla v25.4s, v5.4s, v2.s[3]\n"
      "fmla v31.4s, v5.4s, v3.s[3]\n"
      "subs x14, x14, #1\n"
      "b.ne 1b\n"
      "subs %[nt], %[nt], #1\n"
      "b.ne 2b\n"
      "stp q8, q9, [%[acc], #0]\n"
      "stp q10, q11, [%[acc], #32]\n"
      "stp q12, q13, [%[acc], #64]\n"
      "stp q14, q15, [%[acc], #96]\n"
      "stp q16, q17, [%[acc], #128]\n"
      "stp q18, q19, [%[acc], #160]\n"
      "stp q20, q21, [%[acc], #192]\n"
      "stp q22, q23, [%[acc], #224]\n"
      "stp q24, q25, [%[acc], #256]\n"
      "stp q26, q27, [%[acc], #288]\n"
      "stp q28, q29, [%[acc], #320]\n"
      "stp q30, q31, [%[acc], #352]\n"
      : [taps] "+r"(taps), [nt] "+r"(ntaps), [w] "+r"(w)
      : [cgs] "r"(cgs), [ps] "r"(pstride), [init] "r"(init), [acc] "r"(acc)
      : "x10", "x11", "x12", "x13", "x14", "v0", "v1", "v2", "v3", "v4", "v5", "v6", "v7", "v8", "v9", "v10",
        "v11", "v12", "v13", "v14", "v15", "v16", "v17", "v18", "v19", "v20", "v21", "v22", "v23", "v24", "v25",
        "v26", "v27", "v28", "v29", "v30", "v31", "memory", "cc");
}

// One output row of 24 output channels (pack_conv_f32's 24-channel blocks), 4 pixels per fma_tile_4x24 tile:
// the same function and summation order as conv_f32_row. xp: the zero-padded channels-last input at padded
// row y; wcb: [KH][KW][Cp][24]; orow[co]: output row of channel co (planar).
template <int KH, int KW>
static void conv_f32_row24(const float* xp, int64_t Cp, int64_t Wp, const float* wcb, const float* b24,
                           float* const* orow, int nco, int64_t W) {
  alignas(16) float init[96], acc[96];
  for (int p = 0; p < 4; ++p) std::memcpy(init + p * 24, b24, 24 * sizeof(float));
  const int64_t row = Wp * Cp;
  for (int64_t x0 = 0; x0 < W; x0 += 4) {
    const float* taps[KH * KW];
    for (int ky = 0; ky < KH; ++ky)
      for (int kx = 0; kx < KW; ++kx) taps[ky * KW + kx] = xp + ky * row + (x0 + kx) * Cp;
    fma_tile_4x24(taps, KH * KW, Cp / 4, Cp * static_cast<int64_t>(sizeof(float)), wcb, init, acc);
    const int64_t n = std::min<int64_t>(4, W - x0);
    for (int j = 0; j < 6; ++j) {  // [pixel][channel] → [channel][pixel]
      float32x4_t c[4];
      transpose4x4(vld1q_f32(acc + j * 4), vld1q_f32(acc + 24 + j * 4), vld1q_f32(acc + 48 + j * 4),
                   vld1q_f32(acc + 72 + j * 4), c[0], c[1], c[2], c[3]);
      for (int k = 0; k < 4; ++k) {
        const int co = 4 * j + k;
        if (co >= nco) break;
        if (n == 4) {
          vst1q_f32(orow[co] + x0, c[k]);
        } else {
          float tmp[4];
          vst1q_f32(tmp, c[k]);
          std::memcpy(orow[co] + x0, tmp, n * sizeof(float));
        }
      }
    }
  }
}
#endif

#if defined(__ARM_NEON)
// One tile of conv2d_direct_f32: 4 output pixels × 16 output channels, acc[p][j] (pixel p, channels 4j..4j + 3).
// rows[c · KH + ky]: the padded input row of channel c and tap row ky at the tile's first input pixel.
template <int S>
static inline void direct_tile_4x16(const float* const* rows, int64_t cin, int64_t kh, int64_t kw, const float* w16,
                                    float32x4_t (*acc)[4]) {
  for (int64_t c = 0; c < cin; ++c)
    for (int64_t ky = 0; ky < kh; ++ky) {
      const float* r = rows[c * kh + ky];
      for (int64_t kx = 0; kx < kw; ++kx) {
        // input pixels of the 4 outputs: r[kx + S · p]
        const float32x4_t v = S == 1 ? vld1q_f32(r + kx) : vld2q_f32(r + kx).val[0];
        const float* wk = w16 + ((c * kh + ky) * kw + kx) * 16;
        const float32x4_t w0 = vld1q_f32(wk), w1 = vld1q_f32(wk + 4), w2 = vld1q_f32(wk + 8), w3 = vld1q_f32(wk + 12);
#define OBS_DIRECT_LANE(p)                          \
  acc[p][0] = vfmaq_laneq_f32(acc[p][0], w0, v, p); \
  acc[p][1] = vfmaq_laneq_f32(acc[p][1], w1, v, p); \
  acc[p][2] = vfmaq_laneq_f32(acc[p][2], w2, v, p); \
  acc[p][3] = vfmaq_laneq_f32(acc[p][3], w3, v, p);
        OBS_DIRECT_LANE(0)
        OBS_DIRECT_LANE(1)
        OBS_DIRECT_LANE(2)
        OBS_DIRECT_LANE(3)
#undef OBS_DIRECT_LANE
      }
    }
}
#endif

// Direct FP32 convolution for few input channels, where im2col + GEMM is inefficient: x [N, Cin, H, W] (any
// strides), w [Cout, Cin, KH, KW] (Cout a multiple of 16), stride 1 or 2 (both axes), zero padding (pad_h, pad_w)
// → [N, Cout, OH, OW] with channels-last memory. Every output is bias + Σ_{c, ky, kx} x · w, accumulated in that
// order with FMAs; act: 0 none, 2 ReLU.
torch::Tensor conv2d_direct_f32(torch::Tensor x, torch::Tensor w, c10::optional<torch::Tensor> bias, int64_t stride,
                                int64_t pad_h, int64_t pad_w, int64_t act) {
#if !defined(__ARM_NEON)
  TORCH_CHECK(false, "conv2d_direct_f32 needs NEON");
#else
  TORCH_CHECK(x.dim() == 4 && x.scalar_type() == at::kFloat && x.device().is_cpu(), "x [N,C,H,W] float32 (CPU)");
  TORCH_CHECK(w.dim() == 4 && w.scalar_type() == at::kFloat && w.size(1) == x.size(1), "w [Cout, Cin, KH, KW] float32");
  TORCH_CHECK(stride == 1 || stride == 2, "stride 1 or 2");
  TORCH_CHECK(act == 0 || act == 2, "act: 0 (none) or 2 (ReLU)");
  const int64_t N = x.size(0), Cin = x.size(1), H = x.size(2), W = x.size(3);
  const int64_t Cout = w.size(0), KH = w.size(2), KW = w.size(3);
  TORCH_CHECK(Cout % 16 == 0, "Cout a multiple of 16");
  const int64_t OH = (H + 2 * pad_h - KH) / stride + 1, OW = (W + 2 * pad_w - KW) / stride + 1;
  TORCH_CHECK(OH > 0 && OW > 0, "empty output");
  const int64_t OW4 = (OW + 3) / 4 * 4, Hp = H + 2 * pad_h;
  // padded rows: every tile's reads (4 outputs, all taps; stride 2 loads 8 values) stay inside
  const int64_t Wpp = std::max(W + 2 * pad_w, stride * (OW4 - 1) + KW + 8);
  std::vector<float> xp(N * Cin * Hp * Wpp, 0.f);
  const float* src = x.data_ptr<float>();
  const int64_t sn = x.stride(0), sc = x.stride(1), sh = x.stride(2), sw = x.stride(3);
  at::parallel_for(0, N * Cin * H, 64, [&](int64_t begin, int64_t end) {
    for (int64_t r = begin; r < end; ++r) {
      const int64_t n = r / (Cin * H), c = (r / H) % Cin, y = r % H;
      const float* s = src + n * sn + c * sc + y * sh;
      float* d = xp.data() + ((n * Cin + c) * Hp + y + pad_h) * Wpp + pad_w;
      for (int64_t i = 0; i < W; ++i) d[i] = s[i * sw];
    }
  });
  // weights [Cout / 16][Cin][KH][KW][16]
  auto wc = w.contiguous();
  const float* wsrc = wc.data_ptr<float>();
  const int64_t nb = Cout / 16;
  std::vector<float> wp(Cout * Cin * KH * KW);
  for (int64_t o = 0; o < Cout; ++o)
    for (int64_t k = 0; k < Cin * KH * KW; ++k) wp[((o / 16) * Cin * KH * KW + k) * 16 + o % 16] = wsrc[o * Cin * KH * KW + k];
  torch::Tensor bc;
  const float* bp = nullptr;
  if (bias.has_value() && bias->defined()) {
    bc = bias->to(at::kFloat).contiguous();
    TORCH_CHECK(bc.numel() == Cout, "bias size");
    bp = bc.data_ptr<float>();
  }
  auto out = torch::empty({N, OH, OW, Cout}, x.options());
  float* op = out.data_ptr<float>();
  at::parallel_for(0, N * OH * nb, 1, [&](int64_t begin, int64_t end) {
    std::vector<const float*> rows(Cin * KH);
    for (int64_t item = begin; item < end; ++item) {
      const int64_t row = item / nb, cb = item % nb, n = row / OH, oy = row % OH;
      const float* w16 = wp.data() + cb * Cin * KH * KW * 16;
      float32x4_t binit[4];
      for (int j = 0; j < 4; ++j) binit[j] = bp ? vld1q_f32(bp + cb * 16 + 4 * j) : vdupq_n_f32(0.f);
      for (int64_t ox0 = 0; ox0 < OW; ox0 += 4) {
        for (int64_t c = 0; c < Cin; ++c)
          for (int64_t ky = 0; ky < KH; ++ky)
            rows[c * KH + ky] = xp.data() + ((n * Cin + c) * Hp + oy * stride + ky) * Wpp + ox0 * stride;
        float32x4_t acc[4][4];
        for (int p = 0; p < 4; ++p)
          for (int j = 0; j < 4; ++j) acc[p][j] = binit[j];
        if (stride == 1)
          direct_tile_4x16<1>(rows.data(), Cin, KH, KW, w16, acc);
        else
          direct_tile_4x16<2>(rows.data(), Cin, KH, KW, w16, acc);
        for (int p = 0; p < 4 && ox0 + p < OW; ++p) {
          float* o = op + ((n * OH + oy) * OW + ox0 + p) * Cout + cb * 16;
          for (int j = 0; j < 4; ++j)
            vst1q_f32(o + 4 * j, act == 2 ? vmaxq_f32(acc[p][j], vdupq_n_f32(0.f)) : acc[p][j]);
        }
      }
    }
  });
  return out.permute({0, 3, 1, 2});
#endif
}

// x [N, C, H, W] FP32 (any strides); wpk: pack_conv_f32's output-channel blocks of 24 then of 8 (Cp = C
// rounded up to 4), [kh, kw, Cp, width] each; a kh × kw (1 × 1 or 3 × 3) stride-1 "same" convolution in FP32 → [N, Cout, H, W] (contiguous).
torch::Tensor conv2d_f32(torch::Tensor x, torch::Tensor wpk, c10::optional<torch::Tensor> bias, int64_t kernel_h,
                         int64_t kernel_w, int64_t cout) {
#if !defined(__ARM_NEON)
  TORCH_CHECK(false, "conv2d_f32 needs NEON");
#else
  TORCH_CHECK(x.dim() == 4 && x.scalar_type() == at::kFloat && x.device().is_cpu(), "x [N,C,H,W] float32 (CPU)");
  const int kh = static_cast<int>(kernel_h), kw = static_cast<int>(kernel_w);
  TORCH_CHECK((kh == 1 && kw == 1) || (kh == 3 && kw == 3), "kernel 1x1 or 3x3");
  TORCH_CHECK(wpk.scalar_type() == at::kFloat && wpk.is_contiguous(), "packed float32 weights");
  const int64_t N = x.size(0), C = x.size(1), H = x.size(2), W = x.size(3);
  // blocks of 24 output channels (the last one zero-padded if > 16 channels are left), then of 8
  int64_t n24 = cout / 24, rem = cout - 24 * n24;
  if (rem > 16) ++n24, rem = 0;
  const int64_t n8 = (rem + 7) / 8, Cp = (C + 3) / 4 * 4;
  TORCH_CHECK(wpk.numel() == (24 * n24 + 8 * n8) * kh * kw * Cp, "packed weight size (pack_conv_f32)");
  const int64_t ph = kh / 2, pw = kw / 2, Hp = H + 2 * ph, Wp = (W + 7) / 8 * 8 + 2 * pw;
  auto xpad = torch::empty({N * Hp * Wp * Cp}, x.options());
  float* xp = xpad.data_ptr<float>();
  const float* src = x.data_ptr<float>();
  const int64_t sn = x.stride(0), sc = x.stride(1), sy = x.stride(2), sx = x.stride(3);
  // zero-padded channels-last copy, one padded row per task
  at::parallel_for(0, N * Hp, 1, [&](int64_t begin, int64_t end) {
    for (int64_t r = begin; r < end; ++r) {
      const int64_t n = r / Hp, y = r % Hp - ph;
      float* dst = xp + r * Wp * Cp;
      if (y < 0 || y >= H) {
        std::memset(dst, 0, Wp * Cp * sizeof(float));
        continue;
      }
      std::memset(dst, 0, pw * Cp * sizeof(float));
      std::memset(dst + (pw + W) * Cp, 0, (Wp - pw - W) * Cp * sizeof(float));
      const float* s = src + n * sn + y * sy;
      float* d = dst + pw * Cp;
      if (sc == 1) {  // channels-last source
        for (int64_t i = 0; i < W; ++i) {
          std::memcpy(d + i * Cp, s + i * sx, C * sizeof(float));
          std::fill(d + i * Cp + C, d + (i + 1) * Cp, 0.f);
        }
      } else if (sx == 1) {  // planar rows: 4 × 4 transposes
        int64_t c = 0;
        for (; c + 4 <= C; c += 4) {
          const float *s0 = s + c * sc, *s1 = s0 + sc, *s2 = s1 + sc, *s3 = s2 + sc;
          int64_t i = 0;
          for (; i + 4 <= W; i += 4) {
            float32x4_t a, b, e, f;
            transpose4x4(vld1q_f32(s0 + i), vld1q_f32(s1 + i), vld1q_f32(s2 + i), vld1q_f32(s3 + i), a, b, e, f);
            vst1q_f32(d + i * Cp + c, a);
            vst1q_f32(d + (i + 1) * Cp + c, b);
            vst1q_f32(d + (i + 2) * Cp + c, e);
            vst1q_f32(d + (i + 3) * Cp + c, f);
          }
          for (; i < W; ++i)
            for (int k = 0; k < 4; ++k) d[i * Cp + c + k] = s[(c + k) * sc + i];
        }
        for (int64_t i = 0; i < W; ++i) {
          for (int64_t k = c; k < C; ++k) d[i * Cp + k] = s[k * sc + i];
          for (int64_t k = C; k < Cp; ++k) d[i * Cp + k] = 0.f;
        }
      } else {
        for (int64_t i = 0; i < W; ++i) {
          for (int64_t k = 0; k < C; ++k) d[i * Cp + k] = s[k * sc + i * sx];
          for (int64_t k = C; k < Cp; ++k) d[i * Cp + k] = 0.f;
        }
      }
    }
  });
  std::vector<float> b(24 * n24 + 8 * n8, 0.f);
  if (bias.has_value() && bias->defined()) {
    auto bc = bias->to(at::kFloat).contiguous();
    TORCH_CHECK(bc.numel() == cout, "bias size");
    std::memcpy(b.data(), bc.data_ptr<float>(), cout * sizeof(float));
  }
  auto out = torch::empty({N, cout, H, W}, x.options());
  float* op = out.data_ptr<float>();
  const float* wp = wpk.data_ptr<float>();
  // one output row per task, all output channels: the row's input (kh padded rows) stays in L2 across the
  // channel blocks, each block's weights in L1 across the row
  at::parallel_for(0, N * H, 1, [&](int64_t begin, int64_t end) {
    for (int64_t t = begin; t < end; ++t) {
      const int64_t n = t / H, y = t % H;
      const float* xrow = xp + (n * Hp + y) * Wp * Cp;
      for (int64_t cb = 0; cb < n24; ++cb) {
        const int nco = static_cast<int>(std::min<int64_t>(24, cout - cb * 24));
        float* orow[24];
        for (int co = 0; co < 24; ++co) orow[co] = op + ((n * cout + cb * 24 + std::min(co, nco - 1)) * H + y) * W;
        const float* wcb = wp + cb * kh * kw * Cp * 24;
        if (kh == 3)
          conv_f32_row24<3, 3>(xrow, Cp, Wp, wcb, b.data() + cb * 24, orow, nco, W);
        else
          conv_f32_row24<1, 1>(xrow, Cp, Wp, wcb, b.data() + cb * 24, orow, nco, W);
      }
      for (int64_t cb = 0; cb < n8; ++cb) {
        const int64_t o0 = 24 * n24 + cb * 8;
        const int nco = static_cast<int>(std::min<int64_t>(8, cout - o0));
        float* orow[8];
        for (int co = 0; co < 8; ++co) orow[co] = op + ((n * cout + o0 + std::min(co, nco - 1)) * H + y) * W;
        const float* wcb = wp + (24 * n24 + cb * 8) * kh * kw * Cp;
        if (kh == 3)
          conv_f32_row<3, 3>(xrow, Cp, Wp, wcb, b.data() + o0, orow, nco, W);
        else
          conv_f32_row<1, 1>(xrow, Cp, Wp, wcb, b.data() + o0, orow, nco, W);
      }
    }
  });
  return out;
#endif
}

// --------------------------------------------------------------------------- window attention

#if defined(OBSSPLAT_HAVE_BFMMLA)
// One (window, head): out[i] = Σ_j softmax_j(q_i·k_j·scale + table[i][j]) v_j. Q, K, V and the softmax
// numerators (in [0, 1]) in BF16 for Q·Kᵀ and P·V (BFMMLA, FP32 accumulation); logits, max, exp and the
// normalisation in FP32 (P·V normalised by the sum of the rounded numerators).
// Token i's q, k, v are at rows[i] + hoff, rows[i] + C + hoff, rows[i] + 2C + hoff; its output goes to
// outs[i] + hoff (skipped if null).
// Operands of BFMMLA are pair-interleaved: rows r, r + 1 of a [R, K] matrix as [R/2][K/4][2][4] BF16, so
// each 2 × 4 operand is one 128-bit load.
// 4 × 4 FP32 transpose: rows r0..r3 → columns c0..c3.
static inline void transpose4(float32x4_t r0, float32x4_t r1, float32x4_t r2, float32x4_t r3, float32x4_t& c0,
                              float32x4_t& c1, float32x4_t& c2, float32x4_t& c3) {
  const float32x4_t t0 = vtrn1q_f32(r0, r1), t1 = vtrn2q_f32(r0, r1);
  const float32x4_t t2 = vtrn1q_f32(r2, r3), t3 = vtrn2q_f32(r2, r3);
  c0 = vreinterpretq_f32_f64(vtrn1q_f64(vreinterpretq_f64_f32(t0), vreinterpretq_f64_f32(t2)));
  c1 = vreinterpretq_f32_f64(vtrn1q_f64(vreinterpretq_f64_f32(t1), vreinterpretq_f64_f32(t3)));
  c2 = vreinterpretq_f32_f64(vtrn2q_f64(vreinterpretq_f64_f32(t0), vreinterpretq_f64_f32(t2)));
  c3 = vreinterpretq_f32_f64(vtrn2q_f64(vreinterpretq_f64_f32(t1), vreinterpretq_f64_f32(t3)));
}

static inline bfloat16x8_t bf16_pair(const float* r0, const float* r1) {
  return vcvtq_high_bf16_f32(vcvtq_low_bf16_f32(vld1q_f32(r0)), vld1q_f32(r1));
}

static inline float32x4_t zip_lo(float32x4_t a, float32x4_t b) {
  return vreinterpretq_f32_f64(vzip1q_f64(vreinterpretq_f64_f32(a), vreinterpretq_f64_f32(b)));
}

static inline float32x4_t zip_hi(float32x4_t a, float32x4_t b) {
  return vreinterpretq_f32_f64(vzip2q_f64(vreinterpretq_f64_f32(a), vreinterpretq_f64_f32(b)));
}

// Q / K operand: 4 channels of two tokens.
static inline bfloat16x8_t qk_pair(const float* r0, const float* r1) { return bf16_pair(r0, r1); }
static inline bfloat16x8_t qk_pair(const bfloat16_t* r0, const bfloat16_t* r1) {
  return vcombine_bf16(vld1_bf16(r0), vld1_bf16(r1));
}

// Vᵀ operands of 4 tokens × 4 channels c..c + 3: channels (c, c + 1) and (c + 2, c + 3), [2][4] each.
static inline void v_pairs(const float* r0, const float* r1, const float* r2, const float* r3, bfloat16x8_t& p01,
                           bfloat16x8_t& p23) {
  float32x4_t a, b, c, d;
  transpose4(vld1q_f32(r0), vld1q_f32(r1), vld1q_f32(r2), vld1q_f32(r3), a, b, c, d);
  p01 = vcvtq_high_bf16_f32(vcvtq_low_bf16_f32(a), b);
  p23 = vcvtq_high_bf16_f32(vcvtq_low_bf16_f32(c), d);
}
static inline void v_pairs(const bfloat16_t* r0, const bfloat16_t* r1, const bfloat16_t* r2, const bfloat16_t* r3,
                           bfloat16x8_t& p01, bfloat16x8_t& p23) {
  const uint16x4_t a = vreinterpret_u16_bf16(vld1_bf16(r0)), b = vreinterpret_u16_bf16(vld1_bf16(r1));
  const uint16x4_t c = vreinterpret_u16_bf16(vld1_bf16(r2)), d = vreinterpret_u16_bf16(vld1_bf16(r3));
  const uint32x2_t ab0 = vreinterpret_u32_u16(vzip1_u16(a, b)), ab1 = vreinterpret_u32_u16(vzip2_u16(a, b));
  const uint32x2_t cd0 = vreinterpret_u32_u16(vzip1_u16(c, d)), cd1 = vreinterpret_u32_u16(vzip2_u16(c, d));
  p01 = vreinterpretq_bf16_u32(vcombine_u32(vzip1_u32(ab0, cd0), vzip2_u32(ab0, cd0)));
  p23 = vreinterpretq_bf16_u32(vcombine_u32(vzip1_u32(ab1, cd1), vzip2_u32(ab1, cd1)));
}

static inline void store4(float* o, float32x4_t v) { vst1q_f32(o, v); }
static inline void store4(bfloat16_t* o, float32x4_t v) { vst1_bf16(o, vcvt_bf16_f32(v)); }

#if defined(__ARM_FEATURE_SVE)
// Softmax numerators of 8 logit rows s [8][N] (row maxima from the lane maxima mx): e = BF16(exp(max(s − m,
// kExpLo))) into the pair layout (rows 2q, 2q + 1: [N/4][2][4] at eb + q·N·2), inv[p] = 1 / Σ e of the rounded
// values (4 lanes, lane sums in j order). The numerators are BF16 operands of the PV product (attention in BF16), so
// exp needs BF16 accuracy only: 2^(n/64) from FEXPA times 1 + r for r = x − n·ln 2/64, |r| ≤ ln 2/128 (relative
// error < 1.5e-5, far below BF16's 2^-9 half-ulp; exp_fexpa's cubic is ~1 FP32 ulp but twice the work). The rows
// of a pair go together and the loop is software-pipelined across 4-column blocks (iteration t: stage C of block
// t − 2, B of t − 1, A of t) so that every stage finds its inputs computed. N % 4 == 0, N ≥ 12.
static inline void softmax_pairs_sve(const float* srow, const float32x4_t* mx, int64_t N, bfloat16_t* eb, float* inv) {
  const svbool_t p4 = svwhilelt_b32(0, 4);
  const svfloat32_t lo = svdup_f32(kExpLo);
  const svfloat32_t shift = svdup_f32(12591040.f), c64 = svdup_f32(92.332482616893657f);
  const svfloat32_t l2 = svdup_f32(0.693147180559945f / 64.f);
  for (int p = 0; p < 8; p += 2) {
    const float* s0 = srow + p * N;
    const float* s1 = s0 + N;
    const svfloat32_t m0 = svdup_f32(vmaxvq_f32(mx[p])), m1 = svdup_f32(vmaxvq_f32(mx[p + 1]));
    svfloat32_t sum0 = svdup_f32(0.f), sum1 = svdup_f32(0.f);
    uint16_t* e0 = reinterpret_cast<uint16_t*>(eb + (p / 2) * N * 2);
    svfloat32_t ax0, az0, an0, ax1, az1, an1;  // stage A: x, z, n
    svfloat32_t bs0, br0, bs1, br1;            // stage B: s = 2^(n/64), r
    auto stage_a = [&](int64_t j) {
      ax0 = svmax_x(p4, svsub_x(p4, svld1_f32(p4, s0 + j), m0), lo);
      ax1 = svmax_x(p4, svsub_x(p4, svld1_f32(p4, s1 + j), m1), lo);
      az0 = svmla_x(p4, shift, ax0, c64);
      az1 = svmla_x(p4, shift, ax1, c64);
      an0 = svsub_x(p4, az0, shift);
      an1 = svsub_x(p4, az1, shift);
    };
    auto stage_b = [&]() {
      br0 = svmls_x(p4, ax0, an0, l2);
      br1 = svmls_x(p4, ax1, an1, l2);
      bs0 = svexpa_f32(svreinterpret_u32_f32(az0));
      bs1 = svexpa_f32(svreinterpret_u32_f32(az1));
    };
    auto stage_c = [&](int64_t j) {  // BF16 in the low half of each 32-bit lane
      const svfloat32_t y0 = svmla_x(p4, bs0, bs0, br0);
      const svfloat32_t y1 = svmla_x(p4, bs1, bs1, br1);
      const svuint32_t h0 = svreinterpret_u32_bf16(svcvt_bf16_f32_x(p4, y0));
      const svuint32_t h1 = svreinterpret_u32_bf16(svcvt_bf16_f32_x(p4, y1));
      svst1h_u32(p4, e0 + (j / 4) * 8, h0);
      svst1h_u32(p4, e0 + (j / 4) * 8 + 4, h1);
      sum0 = svadd_x(p4, sum0, svreinterpret_f32_u32(svlsl_n_u32_x(p4, h0, 16)));
      sum1 = svadd_x(p4, sum1, svreinterpret_f32_u32(svlsl_n_u32_x(p4, h1, 16)));
    };
    stage_a(0);
    stage_b();
    stage_a(4);
    for (int64_t j = 8; j < N; j += 4) {
      stage_c(j - 8);
      stage_b();
      stage_a(j);
    }
    stage_c(N - 8);
    stage_b();
    stage_c(N - 4);
    inv[p] = 1.f / svaddv_f32(p4, sum0);
    inv[p + 1] = 1.f / svaddv_f32(p4, sum1);
  }
}
#endif

// Scratch per head: qk 2·N·D BF16 (Q pairs, K pairs), srow 8·N, eb N·N BF16 (pairs), vt D·N BF16 (pairs), inv N.
// TI: the element type of q, k, v (float or BF16); TO: that of the output (BF16: the FP32 result rounded).
template <int D, typename TI, typename TO>
static void window_attention_head(const TI* const* rows, int64_t C, int64_t hoff, const float* tab, TO* const* outs,
                                  int64_t N, float scale, bfloat16_t* qk, float* srow, bfloat16_t* eb, bfloat16_t* vt,
                                  float* inv) {
  bfloat16_t* qp = qk;          // [N/2][D/4][2][4]: pair P at qp + 2·P·D
  bfloat16_t* kp = qk + N * D;  // same layout
  const int64_t NB = N / 4;     // 4-token blocks per row of E / Vᵀ
  for (int64_t j = 0; j < N; j += 4) {
    const TI *r0 = rows[j] + hoff, *r1 = rows[j + 1] + hoff, *r2 = rows[j + 2] + hoff, *r3 = rows[j + 3] + hoff;
    bfloat16_t* q01 = qp + j * D;
    bfloat16_t* q23 = qp + (j + 2) * D;
    bfloat16_t* k01 = kp + j * D;
    bfloat16_t* k23 = kp + (j + 2) * D;
    for (int c = 0; c < D; c += 4) {
      vst1q_bf16(q01 + 2 * c, qk_pair(r0 + c, r1 + c));
      vst1q_bf16(q23 + 2 * c, qk_pair(r2 + c, r3 + c));
      vst1q_bf16(k01 + 2 * c, qk_pair(r0 + C + c, r1 + C + c));
      vst1q_bf16(k23 + 2 * c, qk_pair(r2 + C + c, r3 + C + c));
    }
    // Vᵀ pairs: channels (c, c + 1) × tokens j..j + 3
    for (int c = 0; c < D; c += 4) {
      bfloat16x8_t p01, p23;
      v_pairs(r0 + 2 * C + c, r1 + 2 * C + c, r2 + 2 * C + c, r3 + 2 * C + c, p01, p23);
      vst1q_bf16(vt + ((c / 2) * NB + j / 4) * 8, p01);
      vst1q_bf16(vt + ((c / 2 + 1) * NB + j / 4) * 8, p23);
    }
  }
  const float32x4_t vscale = vdupq_n_f32(scale);
  for (int64_t i0 = 0; i0 < N; i0 += 8) {
    // S[8][N] = Q[i0..i0+7] · Kᵀ · scale + table, 8 × 8 tiles; running row maxima
    float32x4_t mx[8];
    for (int p = 0; p < 8; ++p) mx[p] = vdupq_n_f32(-INFINITY);
    const bfloat16_t* qa = qp + i0 * D;
    for (int64_t j0 = 0; j0 < N; j0 += 8) {
      float32x4_t acc[4][4];
      for (int a = 0; a < 4; ++a)
        for (int b = 0; b < 4; ++b) acc[a][b] = vdupq_n_f32(0.f);
      const bfloat16_t* kb = kp + j0 * D;
      for (int c = 0; c < D; c += 4) {
        bfloat16x8_t av[4];
        for (int a = 0; a < 4; ++a) av[a] = vld1q_bf16(qa + 2 * a * D + 2 * c);
        for (int b = 0; b < 4; ++b) {
          const bfloat16x8_t bv = vld1q_bf16(kb + 2 * b * D + 2 * c);
          for (int a = 0; a < 4; ++a) acc[a][b] = vbfmmlaq_f32(acc[a][b], av[a], bv);
        }
      }
      for (int a = 0; a < 4; ++a) {
        const float* t0 = tab + (i0 + 2 * a) * N + j0;
        float* s0 = srow + (2 * a) * N + j0;
        float32x4_t s;
        s = vfmaq_f32(vld1q_f32(t0), zip_lo(acc[a][0], acc[a][1]), vscale);
        vst1q_f32(s0, s);
        mx[2 * a] = vmaxq_f32(mx[2 * a], s);
        s = vfmaq_f32(vld1q_f32(t0 + 4), zip_lo(acc[a][2], acc[a][3]), vscale);
        vst1q_f32(s0 + 4, s);
        mx[2 * a] = vmaxq_f32(mx[2 * a], s);
        s = vfmaq_f32(vld1q_f32(t0 + N), zip_hi(acc[a][0], acc[a][1]), vscale);
        vst1q_f32(s0 + N, s);
        mx[2 * a + 1] = vmaxq_f32(mx[2 * a + 1], s);
        s = vfmaq_f32(vld1q_f32(t0 + N + 4), zip_hi(acc[a][2], acc[a][3]), vscale);
        vst1q_f32(s0 + N + 4, s);
        mx[2 * a + 1] = vmaxq_f32(mx[2 * a + 1], s);
      }
    }
    // softmax numerators exp(s − max), rounded to BF16 (pair layout); sums of the rounded values
#if defined(__ARM_FEATURE_SVE)
    softmax_pairs_sve(srow, mx, N, eb + (i0 / 2) * NB * 8, inv + i0);
#else
    for (int p = 0; p < 8; ++p) {
      const float* sr = srow + p * N;
      const float32x4_t m = vdupq_n_f32(vmaxvq_f32(mx[p]));
      float32x4_t sum = vdupq_n_f32(0.f);
      bfloat16_t* er = eb + ((i0 + p) / 2) * NB * 8 + (p & 1) * 4;
      for (int64_t j = 0; j < N; j += 8) {
        float32x4_t a = vsubq_f32(vld1q_f32(sr + j), m), b = vsubq_f32(vld1q_f32(sr + j + 4), m);
        a = exp_f32x4(vmaxq_f32(a, vdupq_n_f32(kExpLo)));
        b = exp_f32x4(vmaxq_f32(b, vdupq_n_f32(kExpLo)));
        const bfloat16x4_t ea = vcvt_bf16_f32(a), ebv = vcvt_bf16_f32(b);
        vst1_bf16(er + (j / 4) * 8, ea);
        vst1_bf16(er + (j / 4 + 1) * 8, ebv);
        sum = vaddq_f32(sum, vcvt_f32_bf16(ea));
        sum = vaddq_f32(sum, vcvt_f32_bf16(ebv));
      }
      inv[i0 + p] = 1.f / vaddvq_f32(sum);
    }
#endif
  }
  // out = (E · V) / ΣE, 8 queries × 8 channels per tile
  for (int64_t i0 = 0; i0 < N; i0 += 8) {
    for (int c0 = 0; c0 < D; c0 += 8) {
      float32x4_t acc[4][4];
      for (int a = 0; a < 4; ++a)
        for (int b = 0; b < 4; ++b) acc[a][b] = vdupq_n_f32(0.f);
      const bfloat16_t* ea0 = eb + (i0 / 2) * NB * 8;
      const bfloat16_t* vb0 = vt + (c0 / 2) * NB * 8;
      for (int64_t jb = 0; jb < NB; ++jb) {
        bfloat16x8_t ea[4], vb[4];
        for (int a = 0; a < 4; ++a) ea[a] = vld1q_bf16(ea0 + (a * NB + jb) * 8);
        for (int b = 0; b < 4; ++b) vb[b] = vld1q_bf16(vb0 + (b * NB + jb) * 8);
        for (int a = 0; a < 4; ++a)
          for (int b = 0; b < 4; ++b) acc[a][b] = vbfmmlaq_f32(acc[a][b], ea[a], vb[b]);
      }
      for (int a = 0; a < 4; ++a) {  // rows i, i + 1: channels c0..c0 + 7 each
        const int64_t i = i0 + 2 * a;
        TO* o0 = outs[i] ? outs[i] + hoff + c0 : nullptr;
        TO* o1 = outs[i + 1] ? outs[i + 1] + hoff + c0 : nullptr;
        if (o0) {
          store4(o0, vmulq_n_f32(zip_lo(acc[a][0], acc[a][1]), inv[i]));
          store4(o0 + 4, vmulq_n_f32(zip_lo(acc[a][2], acc[a][3]), inv[i]));
        }
        if (o1) {
          store4(o1, vmulq_n_f32(zip_hi(acc[a][0], acc[a][1]), inv[i + 1]));
          store4(o1 + 4, vmulq_n_f32(zip_hi(acc[a][2], acc[a][3]), inv[i + 1]));
        }
      }
    }
  }
}
#endif

#if defined(OBSSPLAT_HAVE_BFMMLA)
// Per-thread scratch of window_attention_head.
struct WindowAttentionScratch {
  std::vector<bfloat16_t> qk, eb, vt;
  std::vector<float> srow, inv;
  WindowAttentionScratch(int64_t D, int64_t N) : qk(2 * D * N), eb(N * N), vt(D * N), srow(8 * N), inv(N) {}
};

template <typename TI, typename TO>
static void window_attention_dispatch(int64_t D, const TI* const* rows, int64_t C, int64_t hoff, const float* tab,
                                      TO* const* outs, int64_t N, float scale, WindowAttentionScratch& w) {
  switch (D) {
    case 16:
      window_attention_head<16, TI, TO>(rows, C, hoff, tab, outs, N, scale, w.qk.data(), w.srow.data(), w.eb.data(),
                                w.vt.data(), w.inv.data());
      break;
    case 32:
      window_attention_head<32, TI, TO>(rows, C, hoff, tab, outs, N, scale, w.qk.data(), w.srow.data(), w.eb.data(),
                                w.vt.data(), w.inv.data());
      break;
    default:
      window_attention_head<64, TI, TO>(rows, C, hoff, tab, outs, N, scale, w.qk.data(), w.srow.data(), w.eb.data(),
                                w.vt.data(), w.inv.data());
  }
}
#endif

// qkv [BW, N, 3C] (the qkv projection of BW windows of N tokens), table [T, heads, N, N] (relative
// position bias + shift mask per window class), cls [BW] class per window (empty: class 0) → [BW, N, C].
torch::Tensor window_attention(torch::Tensor qkv, torch::Tensor table, torch::Tensor cls, int64_t heads) {
#if !defined(OBSSPLAT_HAVE_BFMMLA)
  TORCH_CHECK(false, "window_attention needs BF16 vector arithmetic (BFMMLA)");
#else
  TORCH_CHECK(qkv.dim() == 3 && qkv.scalar_type() == at::kFloat && qkv.device().is_cpu(), "qkv [BW,N,3C] float32");
  qkv = qkv.contiguous();
  table = table.to(at::kFloat).contiguous();
  const int64_t BW = qkv.size(0), N = qkv.size(1), C3 = qkv.size(2), C = C3 / 3;
  TORCH_CHECK(C3 % 3 == 0 && C % heads == 0, "channels");
  const int64_t D = C / heads;
  TORCH_CHECK(D == 32 || D == 16 || D == 64, "head dim 16, 32 or 64");
  TORCH_CHECK(N % 16 == 0, "tokens per window must be a multiple of 16");
  TORCH_CHECK(table.dim() == 4 && table.size(1) == heads && table.size(2) == N && table.size(3) == N, "table");
  const int64_t T = table.size(0);
  torch::Tensor cls64;
  const int64_t* clsp = nullptr;
  if (cls.defined() && cls.numel() > 0) {
    cls64 = cls.to(at::kLong).contiguous();
    TORCH_CHECK(cls64.numel() == BW, "one class per window");
    clsp = cls64.data_ptr<int64_t>();
  }
  auto out = torch::empty({BW, N, C}, qkv.options());
  const float* qp = qkv.data_ptr<float>();
  const float* tp = table.data_ptr<float>();
  float* op = out.data_ptr<float>();
  const float scale = 1.f / std::sqrt(static_cast<float>(D));
  for (int64_t b = 0; b < (clsp ? BW : 0); ++b) TORCH_CHECK(clsp[b] >= 0 && clsp[b] < T, "window class out of range");
  at::parallel_for(0, BW * heads, 1, [&](int64_t begin, int64_t end) {
    WindowAttentionScratch scratch(D, N);
    std::vector<const float*> rows(N);
    std::vector<float*> outs(N);
    for (int64_t task = begin; task < end; ++task) {
      const int64_t b = task / heads, h = task % heads;
      const int64_t t = clsp ? clsp[b] : 0;
      for (int64_t i = 0; i < N; ++i) {
        rows[i] = qp + (b * N + i) * C3;
        outs[i] = op + (b * N + i) * C;
      }
      const float* tab = tp + (t * heads + h) * N * N;
      window_attention_dispatch(D, rows.data(), C, h * D, tab, outs.data(), N, scale, scratch);
    }
  });
  return out;
#endif
}

// Window attention on the unpartitioned clip: qkv [B, Dd, H, W, 3C] (the qkv projection of every
// position), windows (wd, wh, ww) over the clip zero-padded to whole windows and cyclically shifted by
// (sd, sh, sw) (Swin's pad → roll → partition): padded positions hold the projection of a zero token,
// i.e. `pad_qkv` [3C]. Window class (shifted): 4·last_d + 2·last_h + last_w; table [T, heads, N, N].
// Returns [B, Dd, H, W, C] (each position's output written where it came from). qkv (and pad_qkv) may be
// BF16 (the values the kernel rounds q, k, v to); with out_bf16 the output is returned rounded to BF16.
#if defined(OBSSPLAT_HAVE_BFMMLA)
template <typename TI, typename TO>
static void window_attention_grid_impl(const TI* qp, const TI* padp, const float* tp, TO* op, int64_t B, int64_t Dd,
                                       int64_t H, int64_t W, int64_t C, int64_t heads, int64_t wd, int64_t wh,
                                       int64_t ww, int64_t sd, int64_t sh, int64_t sw, bool shifted) {
  const int64_t C3 = 3 * C, D = C / heads, N = wd * wh * ww;
  const int64_t Dp = (Dd + wd - 1) / wd * wd, Hp = (H + wh - 1) / wh * wh, Wp = (W + ww - 1) / ww * ww;
  const int64_t nd = Dp / wd, nh = Hp / wh, nw = Wp / ww;
  const float scale = 1.f / std::sqrt(static_cast<float>(D));
  const int64_t windows = B * nd * nh * nw;
  at::parallel_for(0, windows * heads, 1, [&](int64_t begin, int64_t end) {
    WindowAttentionScratch scratch(D, N);
    std::vector<const TI*> rows(N);
    std::vector<TO*> outs(N);
    int64_t built = -1;
    for (int64_t task = begin; task < end; ++task) {
      const int64_t win = task / heads, h = task % heads;
      const int64_t b = win / (nd * nh * nw), rem = win % (nd * nh * nw);
      const int64_t id = rem / (nh * nw), ih = (rem / nw) % nh, iw = rem % nw;
      if (win != built) {  // token → source position (rolled back), or the zero token's projection
        int64_t i = 0;
        for (int64_t td = 0; td < wd; ++td)
          for (int64_t th = 0; th < wh; ++th)
            for (int64_t tw = 0; tw < ww; ++tw, ++i) {
              const int64_t pd = (id * wd + td + sd) % Dp, ph = (ih * wh + th + sh) % Hp, pw = (iw * ww + tw + sw) % Wp;
              if (pd < Dd && ph < H && pw < W) {
                const int64_t pos = ((b * Dd + pd) * H + ph) * W + pw;
                rows[i] = qp + pos * C3;
                outs[i] = op + pos * C;
              } else {
                rows[i] = padp;
                outs[i] = nullptr;
              }
            }
        built = win;
      }
      const int64_t cls = shifted ? 4 * (id == nd - 1) + 2 * (ih == nh - 1) + (iw == nw - 1) : 0;
      const float* tab = tp + (cls * heads + h) * N * N;
      window_attention_dispatch(D, rows.data(), C, h * D, tab, outs.data(), N, scale, scratch);
    }
  });
}
#endif

torch::Tensor window_attention_grid(torch::Tensor qkv, torch::Tensor table, torch::Tensor pad_qkv, int64_t heads,
                                    int64_t wd, int64_t wh, int64_t ww, int64_t sd, int64_t sh, int64_t sw,
                                    bool shifted, bool out_bf16) {
#if !defined(OBSSPLAT_HAVE_BFMMLA)
  TORCH_CHECK(false, "window_attention_grid needs BF16 vector arithmetic (BFMMLA)");
#else
  const bool in_bf16 = qkv.scalar_type() == at::kBFloat16;
  TORCH_CHECK(qkv.dim() == 5 && (in_bf16 || qkv.scalar_type() == at::kFloat) && qkv.device().is_cpu(),
              "qkv [B,D,H,W,3C] float32 or bfloat16");
  qkv = qkv.contiguous();
  table = table.to(at::kFloat).contiguous();
  pad_qkv = pad_qkv.to(qkv.scalar_type()).contiguous();
  const int64_t B = qkv.size(0), Dd = qkv.size(1), H = qkv.size(2), W = qkv.size(3), C3 = qkv.size(4), C = C3 / 3;
  TORCH_CHECK(C3 % 3 == 0 && C % heads == 0 && pad_qkv.numel() == C3, "channels");
  const int64_t D = C / heads, N = wd * wh * ww;
  TORCH_CHECK(D == 32 || D == 16 || D == 64, "head dim 16, 32 or 64");
  TORCH_CHECK(N % 16 == 0, "tokens per window must be a multiple of 16");
  TORCH_CHECK(table.dim() == 4 && table.size(1) == heads && table.size(2) == N && table.size(3) == N, "table");
  TORCH_CHECK(!shifted || table.size(0) == 8, "shifted windows need 8 table classes");
  auto out = torch::empty({B, Dd, H, W, C}, qkv.options().dtype(out_bf16 ? at::kBFloat16 : at::kFloat));
  const float* tp = table.data_ptr<float>();
  auto bf = [](torch::Tensor& t) { return reinterpret_cast<bfloat16_t*>(t.data_ptr<at::BFloat16>()); };
  if (in_bf16 && out_bf16)
    window_attention_grid_impl<bfloat16_t, bfloat16_t>(bf(qkv), bf(pad_qkv), tp, bf(out), B, Dd, H, W, C, heads, wd,
                                                       wh, ww, sd, sh, sw, shifted);
  else if (in_bf16)
    window_attention_grid_impl<bfloat16_t, float>(bf(qkv), bf(pad_qkv), tp, out.data_ptr<float>(), B, Dd, H, W, C,
                                                  heads, wd, wh, ww, sd, sh, sw, shifted);
  else if (out_bf16)
    window_attention_grid_impl<float, bfloat16_t>(qkv.data_ptr<float>(), pad_qkv.data_ptr<float>(), tp, bf(out), B, Dd,
                                                  H, W, C, heads, wd, wh, ww, sd, sh, sw, shifted);
  else
    window_attention_grid_impl<float, float>(qkv.data_ptr<float>(), pad_qkv.data_ptr<float>(), tp,
                                             out.data_ptr<float>(), B, Dd, H, W, C, heads, wd, wh, ww, sd, sh, sw,
                                             shifted);
  return out;
#endif
}

// ------------------------------------------------------------------------ output frames

// Float RGB [N, 3, H, W] (any strides; [0, 1]) → uint8 [N, H, W, 3] (contiguous): floor(clamp(x, 0, 1) · 255 + 0.5),
// each step rounded as the separate tensor operations of obssplat.api.quantize (the same values).
torch::Tensor quantize_rgb_nhwc(torch::Tensor x) {
  TORCH_CHECK(x.dim() == 4 && x.size(1) == 3 && x.scalar_type() == at::kFloat && x.device().is_cpu(),
              "x [N, 3, H, W] float32 (CPU)");
  const int64_t N = x.size(0), H = x.size(2), W = x.size(3);
  auto out = torch::empty({N, H, W, 3}, x.options().dtype(at::kByte));
  uint8_t* op = out.data_ptr<uint8_t>();
  const float* xp = x.data_ptr<float>();
  const int64_t sn = x.stride(0), sc = x.stride(1), sh = x.stride(2), sw = x.stride(3);
  auto q = [](float v) -> uint8_t {
    const float c = v < 0.f ? 0.f : (v > 1.f ? 1.f : v);
    const float m = c * 255.f;
    return static_cast<uint8_t>(std::floor(m + 0.5f));
  };
  at::parallel_for(0, N * H, 4, [&](int64_t begin, int64_t end) {
    for (int64_t r = begin; r < end; ++r) {
      const int64_t n = r / H, y = r % H;
      const float* s0 = xp + n * sn + y * sh;
      uint8_t* o = op + r * W * 3;
      int64_t i = 0;
#if defined(__ARM_NEON)
      if (sw == 1) {
        const float32x4_t zero = vdupq_n_f32(0.f), one = vdupq_n_f32(1.f), k255 = vdupq_n_f32(255.f),
                          half = vdupq_n_f32(0.5f);
        auto qv = [&](const float* p) -> uint8x16_t {
          uint16x8_t h[2];
          for (int k = 0; k < 2; ++k) {
            uint32x4_t u[2];
            for (int j = 0; j < 2; ++j) {
              const float32x4_t c = vminq_f32(vmaxq_f32(vld1q_f32(p + 8 * k + 4 * j), zero), one);
              u[j] = vcvtq_u32_f32(vrndmq_f32(vaddq_f32(vmulq_f32(c, k255), half)));
            }
            h[k] = vcombine_u16(vmovn_u32(u[0]), vmovn_u32(u[1]));
          }
          return vcombine_u8(vmovn_u16(h[0]), vmovn_u16(h[1]));
        };
        for (; i + 16 <= W; i += 16) {
          uint8x16x3_t v;
          v.val[0] = qv(s0 + i);
          v.val[1] = qv(s0 + sc + i);
          v.val[2] = qv(s0 + 2 * sc + i);
          vst3q_u8(o + 3 * i, v);
        }
      }
#endif
      for (; i < W; ++i)
        for (int c = 0; c < 3; ++c) o[3 * i + c] = q(s0[c * sc + i * sw]);
    }
  });
  return out;
}

// ------------------------------------------------------------------------ pixel shuffle

// pixel_shuffle of x [N, C·r², H, W] (any strides; channels-last reads r channels at once) → [N, C, H·r, W·r]
// contiguous: out[n, c, y·r + i, x·r + j] = x[n, c·r² + i·r + j, y, x]. A copy (the same values).
torch::Tensor pixel_shuffle_f32(torch::Tensor x, int64_t r) {
  TORCH_CHECK(x.dim() == 4 && x.scalar_type() == at::kFloat && x.device().is_cpu() && r >= 1 &&
                  x.size(1) % (r * r) == 0,
              "x [N, C·r², H, W] float32 (CPU)");
  const int64_t N = x.size(0), C = x.size(1) / (r * r), H = x.size(2), W = x.size(3);
  auto out = torch::empty({N, C, H * r, W * r}, x.options());
  const float* xp = x.data_ptr<float>();
  float* op = out.data_ptr<float>();
  const int64_t sn = x.stride(0), sc = x.stride(1), sh = x.stride(2), sw = x.stride(3);
  const int64_t OW = W * r;
  at::parallel_for(0, N * C * H, 4, [&](int64_t begin, int64_t end) {
    for (int64_t q = begin; q < end; ++q) {
      const int64_t n = q / (C * H), c = (q / H) % C, y = q % H;
      for (int64_t i = 0; i < r; ++i) {
        const float* s = xp + n * sn + (c * r * r + i * r) * sc + y * sh;
        float* d = op + ((n * C + c) * H * r + y * r + i) * OW;
        if (sc == 1 && r == 4) {
#if defined(__ARM_NEON)
          for (int64_t xx = 0; xx < W; ++xx) vst1q_f32(d + xx * 4, vld1q_f32(s + xx * sw));
          continue;
#endif
        }
        for (int64_t xx = 0; xx < W; ++xx)
          for (int64_t j = 0; j < r; ++j) d[xx * r + j] = s[j * sc + xx * sw];
      }
    }
  });
  return out;
}

// ------------------------------------------------------------------------ bicubic resize

// The 4 taps (clamped source indices) and cubic-convolution weights (A = −0.75) of every output index of a
// bicubic resize (align_corners = False) from `in` to `out` samples: source = scale·(o + 0.5) − 0.5 with scale =
// in / out, as ATen's upsample_bicubic2d.
static void cubic_taps(int64_t in, int64_t out, std::vector<int64_t>& idx, std::vector<float>& w) {
  idx.resize(out * 4);
  w.resize(out * 4);
  const float scale = static_cast<float>(in) / static_cast<float>(out);
  const float A = -0.75f;
  // the cubic-convolution polynomials with fused multiply-adds (the contraction of ATen's build)
  auto cc1 = [&](float x) { return std::fma(std::fma(A + 2, x, -(A + 3)) * x, x, 1.f); };
  auto cc2 = [&](float x) { return std::fma(std::fma(std::fma(A, x, -5 * A), x, 8 * A), x, -4 * A); };
  for (int64_t o = 0; o < out; ++o) {
    const float real = std::fma(scale, static_cast<float>(o) + 0.5f, -0.5f);
    const float f = std::floor(real);
    const float t = real - f;
    const int64_t i0 = static_cast<int64_t>(f);
    const float t2 = 1.f - t;
    w[o * 4 + 0] = cc2(t + 1.f);
    w[o * 4 + 1] = cc1(t);
    w[o * 4 + 2] = cc1(t2);
    w[o * 4 + 3] = cc2(t2 + 1.f);
    for (int k = 0; k < 4; ++k) idx[o * 4 + k] = std::min<int64_t>(std::max<int64_t>(i0 - 1 + k, 0), in - 1);
  }
}

// Bicubic resize of x [N, C, H, W] (any strides) to [N, C, OH, OW] (contiguous), align_corners = False, borders
// replicated: each output Σ_k wy_k · (Σ_j wx_j · x[y_k, x_j]) (the horizontal pass once per source row). FP32.
torch::Tensor upsample_bicubic(torch::Tensor x, int64_t out_h, int64_t out_w) {
  TORCH_CHECK(x.dim() == 4 && x.scalar_type() == at::kFloat && x.device().is_cpu(), "x [N, C, H, W] float32 (CPU)");
  const int64_t N = x.size(0), C = x.size(1), H = x.size(2), W = x.size(3);
  std::vector<int64_t> iy, ix;
  std::vector<float> wy, wx;
  cubic_taps(H, out_h, iy, wy);
  cubic_taps(W, out_w, ix, wx);
  auto out = torch::empty({N, C, out_h, out_w}, x.options());
  auto hpass = torch::empty({N, C, H, out_w}, x.options());
  const float* xp = x.data_ptr<float>();
  float* hp = hpass.data_ptr<float>();
  float* op = out.data_ptr<float>();
  const int64_t sn = x.stride(0), sc = x.stride(1), sh = x.stride(2), sw = x.stride(3);
  at::parallel_for(0, N * C * H, 8, [&](int64_t begin, int64_t end) {
    for (int64_t r = begin; r < end; ++r) {
      const int64_t n = r / (C * H), c = (r / H) % C, y = r % H;
      const float* s = xp + n * sn + c * sc + y * sh;
      float* d = hp + r * out_w;
      for (int64_t o = 0; o < out_w; ++o) {
        const int64_t* i = ix.data() + o * 4;
        const float* w = wx.data() + o * 4;
        d[o] = std::fma(s[i[3] * sw], w[3], std::fma(s[i[2] * sw], w[2], std::fma(s[i[1] * sw], w[1], s[i[0] * sw] * w[0])));
      }
    }
  });
  at::parallel_for(0, N * C * out_h, 8, [&](int64_t begin, int64_t end) {
    for (int64_t r = begin; r < end; ++r) {
      const int64_t nc = r / out_h, oy = r % out_h;
      const float* rows[4];
      for (int k = 0; k < 4; ++k) rows[k] = hp + (nc * H + iy[oy * 4 + k]) * out_w;
      const float w0 = wy[oy * 4], w1 = wy[oy * 4 + 1], w2 = wy[oy * 4 + 2], w3 = wy[oy * 4 + 3];
      float* d = op + r * out_w;
      int64_t o = 0;
#if defined(__ARM_NEON)
      for (; o + 4 <= out_w; o += 4) {
        float32x4_t v = vmulq_n_f32(vld1q_f32(rows[0] + o), w0);
        v = vfmaq_n_f32(v, vld1q_f32(rows[1] + o), w1);
        v = vfmaq_n_f32(v, vld1q_f32(rows[2] + o), w2);
        v = vfmaq_n_f32(v, vld1q_f32(rows[3] + o), w3);
        vst1q_f32(d + o, v);
      }
#endif
      for (; o < out_w; ++o) d[o] = std::fma(rows[3][o], w3, std::fma(rows[2][o], w2, std::fma(rows[1][o], w1, rows[0][o] * w0)));
    }
  });
  return out;
}

// ------------------------------------------------------------------------ RAFT ConvGRU gates

// [N, C, H, W] (any strides) → a pointer to its channels-last memory [N, H, W, C] (a copy unless already so).
static torch::Tensor channels_last_f32(const torch::Tensor& t) {
  TORCH_CHECK(t.dim() == 4 && t.scalar_type() == at::kFloat && t.device().is_cpu(), "[N, C, H, W] float32 (CPU)");
  return t.contiguous(at::MemoryFormat::ChannelsLast);
}

#if defined(__ARM_NEON)
// v = 1 / (1 + exp(−v)) for 4 vectors (exp of −v clamped to [kExpLo, kExpHi]; exp_f32x4_x4, ~1 ulp).
static inline void sigmoid_f32x4_x4(float32x4_t* v) {
  float32x4_t e[4];
  for (int i = 0; i < 4; ++i) e[i] = vminq_f32(vmaxq_f32(vnegq_f32(v[i]), vdupq_n_f32(kExpLo)), vdupq_n_f32(kExpHi));
  exp_f32x4_x4(e);
  for (int i = 0; i < 4; ++i) v[i] = vdivq_f32(vdupq_n_f32(1.f), vaddq_f32(vdupq_n_f32(1.f), e[i]));
}
#endif

// RAFT's ConvGRU gates on the fresh convolution output zr [N, 2n, H, W] (the z block, then the r block) and the
// hidden state h [N, n, H, W] (any strides): (z = σ(zr[:, :n]), r · h with r = σ(zr[:, n:])), both with
// channels-last memory. σ(x) = 1 / (1 + exp(−x)) in FP32 (exp to ~1 ulp). n a multiple of 16.
std::vector<torch::Tensor> gru_gates(torch::Tensor zr, torch::Tensor h) {
  const int64_t n = h.size(1);
  TORCH_CHECK(zr.dim() == 4 && zr.size(1) == 2 * n && zr.size(0) == h.size(0) && zr.size(2) == h.size(2) &&
                  zr.size(3) == h.size(3) && n % 16 == 0,
              "zr [N, 2n, H, W], h [N, n, H, W], n a multiple of 16");
  auto zc = channels_last_f32(zr), hc = channels_last_f32(h);
  const int64_t P = h.size(0) * h.size(2) * h.size(3);
  auto z = torch::empty({h.size(0), h.size(2), h.size(3), n}, h.options());
  auto rh = torch::empty_like(z);
  const float *zp = zc.data_ptr<float>(), *hp = hc.data_ptr<float>();
  float *op = z.data_ptr<float>(), *rp = rh.data_ptr<float>();
  at::parallel_for(0, P, 16, [&](int64_t begin, int64_t end) {
    for (int64_t p = begin; p < end; ++p) {
      const float* zi = zp + p * 2 * n;
      const float* hi = hp + p * n;
      for (int64_t c = 0; c < n; c += 16) {
#if defined(__ARM_NEON)
        float32x4_t a[4], b[4];
        for (int k = 0; k < 4; ++k) {
          a[k] = vld1q_f32(zi + c + 4 * k);
          b[k] = vld1q_f32(zi + n + c + 4 * k);
        }
        sigmoid_f32x4_x4(a);
        sigmoid_f32x4_x4(b);
        for (int k = 0; k < 4; ++k) {
          vst1q_f32(op + p * n + c + 4 * k, a[k]);
          vst1q_f32(rp + p * n + c + 4 * k, vmulq_f32(b[k], vld1q_f32(hi + c + 4 * k)));
        }
#else
        for (int64_t k = c; k < c + 16; ++k) {
          op[p * n + k] = 1.f / (1.f + std::exp(-zi[k]));
          rp[p * n + k] = (1.f / (1.f + std::exp(-zi[n + k]))) * hi[k];
        }
#endif
      }
    }
  });
  return {z.permute({0, 3, 1, 2}), rh.permute({0, 3, 1, 2})};
}

// The ConvGRU update (1 − z) · h + tanh(q) · z of q, z, h [N, n, H, W] (any strides; each product rounded, then
// the sum) → channels-last memory. tanh as tanh_f32x4_x4 (~1-2 ulp). n a multiple of 16.
torch::Tensor gru_update(torch::Tensor q, torch::Tensor z, torch::Tensor h) {
  const int64_t n = h.size(1);
  TORCH_CHECK(q.sizes() == h.sizes() && z.sizes() == h.sizes() && n % 16 == 0, "q, z, h [N, n, H, W], n % 16 == 0");
  auto qc = channels_last_f32(q), zc = channels_last_f32(z), hc = channels_last_f32(h);
  const int64_t P = h.size(0) * h.size(2) * h.size(3);
  auto out = torch::empty({h.size(0), h.size(2), h.size(3), n}, h.options());
  const float *qp = qc.data_ptr<float>(), *zp = zc.data_ptr<float>(), *hp = hc.data_ptr<float>();
  float* op = out.data_ptr<float>();
  at::parallel_for(0, P * n / 16, 64, [&](int64_t begin, int64_t end) {
    for (int64_t b = begin; b < end; ++b) {
      const int64_t i = b * 16;
#if defined(__ARM_NEON)
      float32x4_t t[4];
      for (int k = 0; k < 4; ++k) t[k] = vld1q_f32(qp + i + 4 * k);
      tanh_f32x4_x4(t);
      for (int k = 0; k < 4; ++k) {
        const float32x4_t zv = vld1q_f32(zp + i + 4 * k), hv = vld1q_f32(hp + i + 4 * k);
        const float32x4_t keep = vmulq_f32(vsubq_f32(vdupq_n_f32(1.f), zv), hv);
        vst1q_f32(op + i + 4 * k, vaddq_f32(keep, vmulq_f32(t[k], zv)));
      }
#else
      for (int64_t k = i; k < i + 16; ++k) op[k] = (1.f - zp[k]) * hp[k] + std::tanh(qp[k]) * zp[k];
#endif
    }
  });
  return out.permute({0, 3, 1, 2});
}

// ------------------------------------------------------------------------ flow warp

// Backward warp of x [N, H, W, C] (channels-last, FP32) by flow [N, H, W, 2] (x, y): bilinear with zero padding at
// (x + fx, y + fy), formed as grid_sample (align_corners) forms it: g = 2·(p + f)/(size − 1) − 1, unnormalized
// as (g + 1)·((size − 1)/2); corner weights from the floor and the distances; Σ weight · value over (nw, ne, sw,
// se). FP32.
torch::Tensor flow_warp_nhwc(torch::Tensor x, torch::Tensor flow) {
  TORCH_CHECK(x.dim() == 4 && x.scalar_type() == at::kFloat && flow.scalar_type() == at::kFloat && flow.dim() == 4 &&
                  flow.size(3) == 2 && flow.size(0) == x.size(0) && flow.size(1) == x.size(1) &&
                  flow.size(2) == x.size(2),
              "x [N, H, W, C], flow [N, H, W, 2] float32");
  x = x.contiguous();
  flow = flow.contiguous();
  const int64_t N = x.size(0), H = x.size(1), W = x.size(2), C = x.size(3);
  auto out = torch::empty({N, H, W, C}, x.options());
  const float *xp = x.data_ptr<float>(), *fp = flow.data_ptr<float>();
  float* op = out.data_ptr<float>();
  const float dw = static_cast<float>(std::max<int64_t>(W - 1, 1)), dh = static_cast<float>(std::max<int64_t>(H - 1, 1));
  const float sx = static_cast<float>(W - 1) / 2, sy = static_cast<float>(H - 1) / 2;
  at::parallel_for(0, N * H, 4, [&](int64_t begin, int64_t end) {
    for (int64_t row = begin; row < end; ++row) {
      const int64_t n = row / H;
      const float yo = static_cast<float>(row % H);
      const float* img = xp + n * H * W * C;
      for (int64_t xo = 0; xo < W; ++xo) {
        const float* f = fp + (row * W + xo) * 2;
        const float gx = 2.f * (static_cast<float>(xo) + f[0]) / dw - 1.f;
        const float gy = 2.f * (yo + f[1]) / dh - 1.f;
        const float ix = (gx + 1.f) * sx, iy = (gy + 1.f) * sy;
        const float x0f = std::floor(ix), y0f = std::floor(iy);
        const float w = ix - x0f, e = 1.f - w, nn = iy - y0f, s = 1.f - nn;
        const float wt[4] = {s * e, s * w, nn * e, nn * w};  // nw, ne, sw, se
        const int64_t x0 = static_cast<int64_t>(x0f), y0 = static_cast<int64_t>(y0f);
        const float* src[4];
        bool in[4];
        for (int k = 0; k < 4; ++k) {
          const int64_t cx = x0 + (k & 1), cy = y0 + (k >> 1);
          in[k] = cx >= 0 && cx < W && cy >= 0 && cy < H;
          src[k] = in[k] ? img + (cy * W + cx) * C : nullptr;
        }
        float* o = op + (row * W + xo) * C;
        for (int64_t c = 0; c < C; ++c) {
          float v = 0.f;
          for (int k = 0; k < 4; ++k) {
            const float t = (in[k] ? src[k][c] : 0.f) * wt[k];
            v = k == 0 ? t : v + t;
          }
          o[c] = v;
        }
      }
    }
  });
  return out;
}

// ------------------------------------------------------------------------ IART implicit warp

#if defined(__ARM_NEON)
// sin and cos of x (FP32, |x| up to ~8192): Cephes sinf / cosf — j = 4|x|/π rounded up to even, |x| − j·π/4 in
// three parts, the degree-3 sine and degree-4 cosine polynomials on [−π/4, π/4], octant swap and signs (~1 ulp).
inline void sincos_f32x4(float32x4_t x, float32x4_t& s, float32x4_t& c) {
  const uint32x4_t sign_x = vandq_u32(vreinterpretq_u32_f32(x), vdupq_n_u32(0x80000000u));
  const float32x4_t ax = vabsq_f32(x);
  uint32x4_t j = vcvtq_u32_f32(vmulq_f32(ax, vdupq_n_f32(1.27323954473516f)));  // 4 / π
  j = vandq_u32(vaddq_u32(j, vdupq_n_u32(1)), vdupq_n_u32(~1u));
  const float32x4_t y = vcvtq_f32_u32(j);
  float32x4_t r = vsubq_f32(ax, vmulq_f32(y, vdupq_n_f32(0.78515625f)));
  r = vsubq_f32(r, vmulq_f32(y, vdupq_n_f32(2.4187564849853515625e-4f)));
  r = vsubq_f32(r, vmulq_f32(y, vdupq_n_f32(3.77489497744594108e-8f)));
  const float32x4_t z = vmulq_f32(r, r);
  float32x4_t ps = vaddq_f32(vmulq_f32(vdupq_n_f32(-1.9515295891e-4f), z), vdupq_n_f32(8.3321608736e-3f));
  ps = vsubq_f32(vmulq_f32(ps, z), vdupq_n_f32(1.6666654611e-1f));
  ps = vaddq_f32(vmulq_f32(vmulq_f32(ps, z), r), r);
  float32x4_t pc = vsubq_f32(vmulq_f32(vdupq_n_f32(2.443315711809948e-5f), z), vdupq_n_f32(1.388731625493765e-3f));
  pc = vaddq_f32(vmulq_f32(pc, z), vdupq_n_f32(4.166664568298827e-2f));
  pc = vaddq_f32(vsubq_f32(vmulq_f32(vmulq_f32(pc, z), z), vmulq_f32(vdupq_n_f32(0.5f), z)), vdupq_n_f32(1.f));
  const uint32x4_t swap = vtstq_u32(j, vdupq_n_u32(2));
  const uint32x4_t j4 = vshlq_n_u32(vandq_u32(j, vdupq_n_u32(4)), 29);  // octants 4-7: sign bit
  const uint32x4_t j2 = vshlq_n_u32(vandq_u32(j, vdupq_n_u32(2)), 30);
  const float32x4_t sv = vbslq_f32(swap, pc, ps), cv = vbslq_f32(swap, ps, pc);
  s = vreinterpretq_f32_u32(veorq_u32(vreinterpretq_u32_f32(sv), veorq_u32(j4, sign_x)));
  c = vreinterpretq_f32_u32(veorq_u32(vreinterpretq_u32_f32(cv), veorq_u32(j4, j2)));
}
#endif

// IART's encoding of the fractional target positions: for pixel (n, y, x) with flow (fx, fy), the fractional
// parts (py − floor(py), px − floor(px)) of (py, px) = (y + fy, x + fx), each encoded as [sin(v_0), cos(v_1),
// sin(v_2), …] with v_k = (frac · scale) / dim_t[k] (y block, then x block) → [N, H, W, 2F]. FP32; the
// positions, fractions and arguments as sine_encoding computes them (the sine / cosine to ~1 ulp).
torch::Tensor iart_frac_encoding(torch::Tensor flow, torch::Tensor dim_t, double scale) {
  TORCH_CHECK(flow.dim() == 4 && flow.size(3) == 2 && flow.scalar_type() == at::kFloat, "flow [N,H,W,2] float32");
  TORCH_CHECK(dim_t.dim() == 1 && dim_t.scalar_type() == at::kFloat && dim_t.size(0) % 4 == 0 && dim_t.size(0) <= 64,
              "dim_t [F] float32, F a multiple of 4 (<= 64)");
  flow = flow.contiguous();
  dim_t = dim_t.contiguous();
  const int64_t N = flow.size(0), H = flow.size(1), W = flow.size(2), F = dim_t.size(0);
  auto out = torch::empty({N, H, W, 2 * F}, flow.options());
  const float* fp = flow.data_ptr<float>();
  const float* dp = dim_t.data_ptr<float>();
  float* op = out.data_ptr<float>();
  const float sc = static_cast<float>(scale);
  at::parallel_for(0, N * H, 8, [&](int64_t begin, int64_t end) {
    for (int64_t row = begin; row < end; ++row) {
      const float yf = static_cast<float>(row % H);
      for (int64_t x = 0; x < W; ++x) {
        const float* f = fp + (row * W + x) * 2;
        const float py = yf + f[1], px = static_cast<float>(x) + f[0];
        const float frac[2] = {py - std::floor(py), px - std::floor(px)};
        float* o = op + (row * W + x) * 2 * F;
        for (int a = 0; a < 2; ++a) {
          const float p = frac[a] * sc;
#if defined(__ARM_NEON)
          const uint32x4_t even = vreinterpretq_u32_u64(vdupq_n_u64(0xffffffffull));  // lanes 0, 2
          const float32x4_t pv = vdupq_n_f32(p);
          for (int64_t k = 0; k < F; k += 4) {
            float32x4_t s, c;
            sincos_f32x4(vdivq_f32(pv, vld1q_f32(dp + k)), s, c);
            vst1q_f32(o + a * F + k, vbslq_f32(even, s, c));
          }
#else
          for (int64_t k = 0; k < F; ++k) {
            const float v = p / dp[k];
            o[a * F + k] = k % 2 ? std::cos(v) : std::sin(v);
          }
#endif
        }
      }
    }
  });
  return out;
}

// IART's implicit alignment attention with the key / value projections split: for target pixel u the
// taps are the clamped window × window patch at floor(u + flow(u)); key_t = ky[tap_t] + kc[t], value_t =
// vy[tap_t] + vc[t] (ky, vy: the source features projected once; kc, vc: the patch-position encoding
// terms + biases); per head softmax_t(q · key_t / √d) and Σ_t a_t value_t. FP32.
#if defined(__ARM_NEON)
// 4 consecutive values as FP32 (BF16 converted exactly).
static inline float32x4_t load4_f32(const float* p) { return vld1q_f32(p); }
#if defined(__ARM_FEATURE_BF16_VECTOR_ARITHMETIC)
static inline float32x4_t load4_f32(const bfloat16_t* p) { return vcvt_f32_bf16(vld1_bf16(p)); }
#endif
#endif

torch::Tensor implicit_warp_attn(torch::Tensor query, torch::Tensor ky, torch::Tensor vy, torch::Tensor kc,
                                 torch::Tensor vc, torch::Tensor flow, torch::Tensor offsets, int64_t heads,
                                 bool out_bf16) {
  TORCH_CHECK(flow.dim() == 4 && flow.size(3) == 2 && flow.scalar_type() == at::kFloat, "flow [N,H,W,2] float32");
  const int64_t N = flow.size(0), H = flow.size(1), W = flow.size(2), P = N * H * W;
  query = query.contiguous();
  ky = ky.contiguous();
  vy = vy.contiguous();
  kc = kc.to(at::kFloat).contiguous();
  vc = vc.to(at::kFloat).contiguous();
  flow = flow.contiguous();
  auto off = offsets.to(at::kLong).contiguous();
  const int64_t C = query.size(-1), T = kc.size(0);
  TORCH_CHECK(query.numel() == P * C && ky.numel() == P * C && vy.numel() == P * C, "query / ky / vy [N*H*W, C]");
  // ky / vy: both FP32 or both BF16 (projections rounded to BF16, converted exactly to FP32 on load)
  const bool kv_bf16 = ky.scalar_type() == at::kBFloat16;
  TORCH_CHECK(query.scalar_type() == at::kFloat && ky.scalar_type() == vy.scalar_type() &&
                  (ky.scalar_type() == at::kFloat || kv_bf16),
              "float32 query; ky, vy both float32 or both bfloat16");
  TORCH_CHECK(kc.numel() == T * C && vc.numel() == T * C && off.numel() == 2 * T && T <= 16, "taps");
  TORCH_CHECK(C % heads == 0 && (C / heads) % 4 == 0, "head dim multiple of 4");
  const int64_t D = C / heads;
  // out_bf16: the result rounded to BF16 (round to nearest even), as a consumer's BF16 operand conversion rounds it
  auto out = torch::empty({P, C}, query.options().dtype(out_bf16 ? at::kBFloat16 : at::kFloat));
  const float* qp = query.data_ptr<float>();
  const float *kcp = kc.data_ptr<float>(), *vcp = vc.data_ptr<float>(), *fp = flow.data_ptr<float>();
  const int64_t* op = off.data_ptr<int64_t>();
  float* outp = out_bf16 ? nullptr : out.data_ptr<float>();
  uint16_t* outb = out_bf16 ? reinterpret_cast<uint16_t*>(out.data_ptr<at::BFloat16>()) : nullptr;
  const float scale = 1.f / std::sqrt(static_cast<float>(D));
  auto body = [&](auto* kyp, auto* vyp) {
  at::parallel_for(0, N * H, 1, [&](int64_t begin, int64_t end) {
    int64_t src[16];
    float logit[16];
    for (int64_t row = begin; row < end; ++row) {
      const int64_t n = row / H, y = row % H;
      for (int64_t x = 0; x < W; ++x) {
        const int64_t p = row * W + x;
        const float py = static_cast<float>(y) + fp[2 * p + 1];
        const float px = static_cast<float>(x) + fp[2 * p];
        // floor, clamped into a safe integer range (the taps are clamped to the frame anyway)
        const float by = std::fmin(std::fmax(std::floor(py), -1e9f), 1e9f);
        const float bx = std::fmin(std::fmax(std::floor(px), -1e9f), 1e9f);
        const int64_t iy0 = static_cast<int64_t>(by), ix0 = static_cast<int64_t>(bx);
        for (int64_t t = 0; t < T; ++t) {
          int64_t iy = iy0 + op[2 * t], ix = ix0 + op[2 * t + 1];
          iy = iy < 0 ? 0 : (iy > H - 1 ? H - 1 : iy);
          ix = ix < 0 ? 0 : (ix > W - 1 ? W - 1 : ix);
          src[t] = (n * H + iy) * W + ix;
        }
        const float* q = qp + p * C;
        float* o = outp ? outp + p * C : nullptr;
        uint16_t* ob = outb ? outb + p * C : nullptr;
        for (int64_t h = 0; h < heads; ++h) {
          const int64_t c0 = h * D;
          float mx = -INFINITY;
          for (int64_t t = 0; t < T; ++t) {
            const auto* kr = kyp + src[t] * C + c0;
            const float* kt = kcp + t * C + c0;
#if defined(__ARM_NEON)
            float32x4_t acc = vdupq_n_f32(0.f);
            for (int64_t c = 0; c < D; c += 4)
              acc = vfmaq_f32(acc, vld1q_f32(q + c0 + c), vaddq_f32(load4_f32(kr + c), vld1q_f32(kt + c)));
            const float l = vaddvq_f32(acc) * scale;
#else
            float s = 0.f;
            for (int64_t c = 0; c < D; ++c) s += q[c0 + c] * (static_cast<float>(kr[c]) + kt[c]);
            const float l = s * scale;
#endif
            logit[t] = l;
            mx = l > mx ? l : mx;
          }
          float sum = 0.f;
          for (int64_t t = 0; t < T; ++t) {
            logit[t] = std::exp(logit[t] - mx);
            sum += logit[t];
          }
          const float inv = 1.f / sum;
#if defined(__ARM_NEON)
          for (int64_t c = 0; c < D; c += 4) {
            float32x4_t acc = vdupq_n_f32(0.f);
            for (int64_t t = 0; t < T; ++t)
              acc = vfmaq_n_f32(acc, vaddq_f32(load4_f32(vyp + src[t] * C + c0 + c), vld1q_f32(vcp + t * C + c0 + c)),
                                logit[t] * inv);
            if (ob)
              vst1_u16(ob + c0 + c, vreinterpret_u16_bf16(vcvt_bf16_f32(acc)));
            else
              vst1q_f32(o + c0 + c, acc);
          }
#else
          for (int64_t c = 0; c < D; ++c) {
            float acc = 0.f;
            for (int64_t t = 0; t < T; ++t)
              acc += logit[t] * inv * (static_cast<float>(vyp[src[t] * C + c0 + c]) + vcp[t * C + c0 + c]);
            if (ob) {
              const at::BFloat16 b(acc);  // round to nearest even
              std::memcpy(ob + c0 + c, &b, 2);
            } else {
              o[c0 + c] = acc;
            }
          }
#endif
        }
      }
    }
  });
  };
#if defined(__ARM_FEATURE_BF16_VECTOR_ARITHMETIC)
  if (kv_bf16) {
    body(reinterpret_cast<const bfloat16_t*>(ky.data_ptr<at::BFloat16>()),
         reinterpret_cast<const bfloat16_t*>(vy.data_ptr<at::BFloat16>()));
    return out;
  }
#else
  TORCH_CHECK(!kv_bf16, "bfloat16 ky / vy need BF16 vector arithmetic");
#endif
  body(static_cast<const float*>(ky.data_ptr<float>()), static_cast<const float*>(vy.data_ptr<float>()));
  return out;
}

}  // namespace

#if defined(OBSSPLAT_HAVE_BFMMLA)
// GEMM rows of a pair-interleaved BF16 A ([M/2][K/4][2 rows][4]): every BFMMLA A operand is one 128-bit
// load. 8 rows × 8 output channels per register tile; epilogue as conv_bf16_row (act 1: tanh-GELU, then
// + res).
// With `obf` the plain result (no act / res) is stored rounded to BF16 there instead of `out`.
// Row tiles: 12 rows (asm, 24 BFMMLA accumulators: enough independent chains to hide the instruction's
// latency) while a whole number of 8-row tiles remains, then 8 rows (16 accumulators). The tiling does not
// change any value: every output is its own row's reduction, kg ascending.

// 12 rows (6 row pairs) × 8 output channels: acc[(i·4 + j)·4 ..] (pair i, channel pair j) = init[..] +
// Σ_kg A_i · B_j. a: pair 0's operand at kg 0 (pair i at + i · astride bytes, 16 bytes per kg); b: [kgs][4
// operands][8] BF16.
static inline void bfmmla_tile_12x8(const bfloat16_t* a, int64_t astride, const bfloat16_t* b, int64_t kgs,
                                    const float* init, float* acc) {
  asm volatile(
      "ldp q8, q9, [%[init]]\n"
      "ldp q10, q11, [%[init], #32]\n"
      "ldp q12, q13, [%[init], #64]\n"
      "ldp q14, q15, [%[init], #96]\n"
      "ldp q16, q17, [%[init], #128]\n"
      "ldp q18, q19, [%[init], #160]\n"
      "ldp q20, q21, [%[init], #192]\n"
      "ldp q22, q23, [%[init], #224]\n"
      "ldp q24, q25, [%[init], #256]\n"
      "ldp q26, q27, [%[init], #288]\n"
      "ldp q28, q29, [%[init], #320]\n"
      "ldp q30, q31, [%[init], #352]\n"
      "mov x10, %[a]\n"
      "add x11, x10, %[as]\n"
      "add x12, x11, %[as]\n"
      "add x13, x12, %[as]\n"
      "add x14, x13, %[as]\n"
      "add x15, x14, %[as]\n"
      "1:\n"
      "ldp q4, q5, [%[b]], #32\n"
      "ldr q0, [x10], #16\n"
      "ldp q6, q7, [%[b]], #32\n"
      "ldr q1, [x11], #16\n"
      "bfmmla v8.4s, v0.8h, v4.8h\n"
      "bfmmla v9.4s, v0.8h, v5.8h\n"
      "bfmmla v10.4s, v0.8h, v6.8h\n"
      "bfmmla v11.4s, v0.8h, v7.8h\n"
      "ldr q2, [x12], #16\n"
      "bfmmla v12.4s, v1.8h, v4.8h\n"
      "bfmmla v13.4s, v1.8h, v5.8h\n"
      "bfmmla v14.4s, v1.8h, v6.8h\n"
      "bfmmla v15.4s, v1.8h, v7.8h\n"
      "ldr q3, [x13], #16\n"
      "bfmmla v16.4s, v2.8h, v4.8h\n"
      "bfmmla v17.4s, v2.8h, v5.8h\n"
      "bfmmla v18.4s, v2.8h, v6.8h\n"
      "bfmmla v19.4s, v2.8h, v7.8h\n"
      "ldr q0, [x14], #16\n"
      "bfmmla v20.4s, v3.8h, v4.8h\n"
      "bfmmla v21.4s, v3.8h, v5.8h\n"
      "bfmmla v22.4s, v3.8h, v6.8h\n"
      "bfmmla v23.4s, v3.8h, v7.8h\n"
      "ldr q1, [x15], #16\n"
      "bfmmla v24.4s, v0.8h, v4.8h\n"
      "bfmmla v25.4s, v0.8h, v5.8h\n"
      "bfmmla v26.4s, v0.8h, v6.8h\n"
      "bfmmla v27.4s, v0.8h, v7.8h\n"
      "bfmmla v28.4s, v1.8h, v4.8h\n"
      "bfmmla v29.4s, v1.8h, v5.8h\n"
      "bfmmla v30.4s, v1.8h, v6.8h\n"
      "bfmmla v31.4s, v1.8h, v7.8h\n"
      "subs %[k], %[k], #1\n"
      "b.ne 1b\n"
      "stp q8, q9, [%[acc]]\n"
      "stp q10, q11, [%[acc], #32]\n"
      "stp q12, q13, [%[acc], #64]\n"
      "stp q14, q15, [%[acc], #96]\n"
      "stp q16, q17, [%[acc], #128]\n"
      "stp q18, q19, [%[acc], #160]\n"
      "stp q20, q21, [%[acc], #192]\n"
      "stp q22, q23, [%[acc], #224]\n"
      "stp q24, q25, [%[acc], #256]\n"
      "stp q26, q27, [%[acc], #288]\n"
      "stp q28, q29, [%[acc], #320]\n"
      "stp q30, q31, [%[acc], #352]\n"
      : [b] "+r"(b), [k] "+r"(kgs)
      : [a] "r"(a), [as] "r"(astride), [init] "r"(init), [acc] "r"(acc)
      : "x10", "x11", "x12", "x13", "x14", "x15", "v0", "v1", "v2", "v3", "v4", "v5", "v6", "v7", "v8", "v9",
        "v10", "v11", "v12", "v13", "v14", "v15", "v16", "v17", "v18", "v19", "v20", "v21", "v22", "v23", "v24",
        "v25", "v26", "v27", "v28", "v29", "v30", "v31", "memory", "cc");
}

// Row tiles of a GEMM over `rows8` (a multiple of 8) rows: 12-row tiles while the rest stays a multiple of 8.
static inline int64_t rows_in_12_tiles(int64_t rows8) {
  int64_t n12 = rows8 / 12;
  if (n12 % 2) --n12;  // 12 · n12 ≡ 0 (mod 8)
  return 12 * n12;
}

// The 8-row (16-accumulator) register tile: acc[i][j] = binit[j] + Σ_kg A_i · B_j for pairs i = 0..3.
static inline void bfmmla_tile_8x8(const bfloat16_t* a0, int64_t pair_stride, const bfloat16_t* wnb, int64_t kgroups,
                                   const float32x4_t* binit, float32x4_t (*acc)[4]) {
  for (int i = 0; i < 4; ++i)
    for (int j = 0; j < 4; ++j) acc[i][j] = binit[j];
  for (int64_t kg = 0; kg < kgroups; ++kg) {
    bfloat16x8_t a[4];
    for (int i = 0; i < 4; ++i) a[i] = vld1q_bf16(a0 + i * pair_stride + kg * 8);
    const bfloat16_t* wk = wnb + kg * 32;
    const bfloat16x8_t b0 = vld1q_bf16(wk), b1 = vld1q_bf16(wk + 8);
    const bfloat16x8_t b2 = vld1q_bf16(wk + 16), b3 = vld1q_bf16(wk + 24);
    for (int i = 0; i < 4; ++i) {
      acc[i][0] = vbfmmlaq_f32(acc[i][0], a[i], b0);
      acc[i][1] = vbfmmlaq_f32(acc[i][1], a[i], b1);
      acc[i][2] = vbfmmlaq_f32(acc[i][2], a[i], b2);
      acc[i][3] = vbfmmlaq_f32(acc[i][3], a[i], b3);
    }
  }
}

// Runs the register tiles of output-channel block nb (weights wnb) over rows [0, rows8): f(xb, pairs, acc) per
// tile (acc[i][j]: rows xb + 2i, xb + 2i + 1 × channels nb·8 + 2j, + 1, as [2][2]).
template <typename F>
static inline void linear_block_tiles(const bfloat16_t* apk, const bfloat16_t* wnb, int64_t K, int64_t rows8,
                                      const float32x4_t* binit, F&& f) {
  const int64_t kgroups = K / 4;
  const int64_t pair_stride = 2 * K;  // bf16 per row pair
  const int64_t r12 = rows_in_12_tiles(rows8);
  alignas(16) float init[96], accbuf[96];
  for (int i = 0; i < 6; ++i)
    for (int j = 0; j < 4; ++j) vst1q_f32(init + (i * 4 + j) * 4, binit[j]);
  float32x4_t acc[6][4];
  for (int64_t xb = 0; xb < r12; xb += 12) {
    bfmmla_tile_12x8(apk + (xb / 2) * pair_stride, pair_stride * static_cast<int64_t>(sizeof(bfloat16_t)), wnb,
                     kgroups, init, accbuf);
    for (int i = 0; i < 6; ++i)
      for (int j = 0; j < 4; ++j) acc[i][j] = vld1q_f32(accbuf + (i * 4 + j) * 4);
    f(xb, 6, acc);
  }
  for (int64_t xb = r12; xb < rows8; xb += 8) {
    bfmmla_tile_8x8(apk + (xb / 2) * pair_stride, pair_stride, wnb, kgroups, binit, acc);
    f(xb, 4, acc);
  }
}

static void linear_pairs_tile(const bfloat16_t* apk, const bfloat16_t* wpk, const float* bias, float* out,
                              int64_t rows, int64_t K, int64_t N, const float* res, int act,
                              bfloat16_t* obf = nullptr) {
  const int64_t kgroups = K / 4;
  const int64_t rows8 = (rows + 7) / 8 * 8;
  for (int64_t nb = 0; nb < N / 8; ++nb) {
    const bfloat16_t* wnb = wpk + nb * kgroups * 32;
    float32x4_t binit[4];
    for (int j = 0; j < 4; ++j) {
      const int64_t o = nb * 8 + 2 * j;
      const float b0 = bias ? bias[o] : 0.f, b1 = bias ? bias[o + 1] : 0.f;
      const float tmp[4] = {b0, b1, b0, b1};
      binit[j] = vld1q_f32(tmp);
    }
    linear_block_tiles(apk, wnb, K, rows8, binit, [&](int64_t xb, int pairs, float32x4_t (*acc)[4]) {
      if (obf) {  // rows x0, x0 + 1: 8 channels each, one 128-bit store
        for (int i = 0; i < pairs; ++i) {
          const int64_t x0 = xb + 2 * i;
          const float32x4_t l0 = vreinterpretq_f32_f64(
              vzip1q_f64(vreinterpretq_f64_f32(acc[i][0]), vreinterpretq_f64_f32(acc[i][1])));
          const float32x4_t l1 = vreinterpretq_f32_f64(
              vzip1q_f64(vreinterpretq_f64_f32(acc[i][2]), vreinterpretq_f64_f32(acc[i][3])));
          const float32x4_t h0 = vreinterpretq_f32_f64(
              vzip2q_f64(vreinterpretq_f64_f32(acc[i][0]), vreinterpretq_f64_f32(acc[i][1])));
          const float32x4_t h1 = vreinterpretq_f32_f64(
              vzip2q_f64(vreinterpretq_f64_f32(acc[i][2]), vreinterpretq_f64_f32(acc[i][3])));
          if (x0 < rows) vst1q_bf16(obf + x0 * N + nb * 8, vcvtq_high_bf16_f32(vcvtq_low_bf16_f32(l0), l1));
          if (x0 + 1 < rows)
            vst1q_bf16(obf + (x0 + 1) * N + nb * 8, vcvtq_high_bf16_f32(vcvtq_low_bf16_f32(h0), h1));
        }
        return;
      }
      for (int i = 0; i < pairs; ++i) {
        const int64_t x0 = xb + 2 * i;
        for (int j = 0; j < 4; ++j) {
          const int64_t o = nb * 8 + 2 * j;
          const float32x4_t v = act == 1 ? gelu_tanh_f32x4(acc[i][j]) : acc[i][j];
          float32x2_t lo = vget_low_f32(v), hi = vget_high_f32(v);
          if (x0 < rows) {
            if (res) lo = vadd_f32(vld1_f32(res + x0 * N + o), lo);
            vst1_f32(out + x0 * N + o, lo);
          }
          if (x0 + 1 < rows) {
            if (res) hi = vadd_f32(vld1_f32(res + (x0 + 1) * N + o), hi);
            vst1_f32(out + (x0 + 1) * N + o, hi);
          }
        }
      }
    });
  }
}

// Row r of x (FP32, optionally layer-normalised) → BF16 into the pair-interleaved layout.
static inline void pack_row_pairs(const float* row, bfloat16_t* apk, int64_t r, int64_t K, const float* lnw,
                                  const float* lnb, float eps) {
  bfloat16_t* dst = apk + (r / 2) * 2 * K + (r % 2) * 4;
  float32x4_t vr = vdupq_n_f32(1.f), vb = vdupq_n_f32(0.f);
  if (lnw) {
    float32x4_t s = vdupq_n_f32(0.f);
    for (int64_t c = 0; c < K; c += 4) s = vaddq_f32(s, vld1q_f32(row + c));
    const float mean = vaddvq_f32(s) / static_cast<float>(K);
    const float32x4_t vm = vdupq_n_f32(mean);
    float32x4_t q = vdupq_n_f32(0.f);
    for (int64_t c = 0; c < K; c += 4) {
      const float32x4_t d = vsubq_f32(vld1q_f32(row + c), vm);
      q = vfmaq_f32(q, d, d);
    }
    const float rstd = 1.f / std::sqrt(vaddvq_f32(q) / static_cast<float>(K) + eps);
    vr = vdupq_n_f32(rstd);
    vb = vdupq_n_f32(-mean * rstd);
  }
  for (int64_t c = 0; c < K; c += 4) {
    float32x4_t v = vld1q_f32(row + c);
    if (lnw) {
      v = vaddq_f32(vmulq_f32(v, vr), vb);
      v = vaddq_f32(vmulq_f32(v, vld1q_f32(lnw + c)), vld1q_f32(lnb + c));
    }
    vst1_bf16(dst + (c / 4) * 8, vcvt_bf16_f32(v));
  }
}

// Row r of a BF16 x into the pair-interleaved layout.
static inline void pack_row_pairs_bf16(const bfloat16_t* row, bfloat16_t* apk, int64_t r, int64_t K) {
  bfloat16_t* dst = apk + (r / 2) * 2 * K + (r % 2) * 4;
  for (int64_t c = 0; c < K; c += 8) {
    const bfloat16x8_t v = vld1q_bf16(row + c);
    vst1_bf16(dst + (c / 4) * 8, vget_low_bf16(v));
    vst1_bf16(dst + (c / 4) * 8 + 8, vget_high_bf16(v));
  }
}
#endif

// x [M, K] FP32 (optionally layer-normalised per row) @ Wᵀ with the packed BF16 weights of a [N, K] linear
// layer (packed as a 1 × 1 convolution) + bias → [M, N] FP32, then act and + residual. BF16 operands (round to
// nearest even), FP32 accumulation. A is converted into the pair-interleaved layout of linear_pairs_tile.
// x may be BF16 (no norm: its values are the operand). With out_bf16 the result (no act / residual) is
// returned rounded to BF16.
#if defined(__aarch64__)
// DC ZVA zeroes 64-byte blocks here (DCZID_EL0: block size 64 bytes, not prohibited).
static bool zva64() {
  static const bool ok = [] {
    uint64_t v;
    asm volatile("mrs %0, dczid_el0" : "=r"(v));
    return (v & 16) == 0 && (4u << (v & 15)) == 64;
  }();
  return ok;
}
#endif

torch::Tensor linear_bf16(torch::Tensor x, torch::Tensor wpk, c10::optional<torch::Tensor> bias, int64_t n_out,
                                c10::optional<torch::Tensor> residual, int64_t act,
                                c10::optional<torch::Tensor> ln_weight, c10::optional<torch::Tensor> ln_bias,
                                double ln_eps, bool out_bf16) {
#if !defined(OBSSPLAT_HAVE_BFMMLA)
  TORCH_CHECK(false, "linear_bf16 needs BF16 vector arithmetic (BFMMLA)");
#else
  const bool in_bf16 = x.scalar_type() == at::kBFloat16;
  TORCH_CHECK(x.dim() == 2 && (in_bf16 || x.scalar_type() == at::kFloat) && x.device().is_cpu(),
              "x [M,K] float32 or bfloat16 (CPU)");
  TORCH_CHECK(!in_bf16 || !(ln_weight.has_value() && ln_weight->defined()), "no norm on a bfloat16 x");
  TORCH_CHECK(!out_bf16 || (act == 0 && !(residual.has_value() && residual->defined())),
              "bfloat16 output without act / residual");
  x = x.contiguous();
  const int64_t M = x.size(0), K = x.size(1);
  TORCH_CHECK(wpk.scalar_type() == at::kBFloat16 && wpk.is_contiguous(), "packed bf16 weights");
  TORCH_CHECK(K % 8 == 0 && n_out % 8 == 0 && wpk.numel() == K * n_out, "K, N multiples of 8; packed weight size");
  TORCH_CHECK(act == 0 || act == 1, "act: 0 (none) or 1 (tanh-GELU)");
  const float* src = in_bf16 ? nullptr : x.data_ptr<float>();
  const bfloat16_t* srcb = in_bf16 ? reinterpret_cast<const bfloat16_t*>(x.data_ptr<at::BFloat16>()) : nullptr;
  torch::Tensor lw, lb;
  const float *lwp = nullptr, *lbp = nullptr;
  if (ln_weight.has_value() && ln_weight->defined()) {
    lw = ln_weight->to(at::kFloat).contiguous();
    lb = ln_bias.has_value() && ln_bias->defined() ? ln_bias->to(at::kFloat).contiguous() : torch::zeros({K}, x.options());
    lwp = lw.data_ptr<float>();
    lbp = lb.data_ptr<float>();
  }
  const float eps = static_cast<float>(ln_eps);
  const float* bp = nullptr;
  torch::Tensor bc, rc;
  if (bias.has_value() && bias->defined()) {
    bc = bias->to(at::kFloat).contiguous();
    TORCH_CHECK(bc.numel() == n_out, "bias size");
    bp = bc.data_ptr<float>();
  }
  const float* rp = nullptr;
  if (residual.has_value() && residual->defined()) {
    rc = residual->contiguous();
    TORCH_CHECK(rc.scalar_type() == at::kFloat && rc.numel() == M * n_out, "residual [M, N] float32");
    rp = rc.data_ptr<float>();
  }
  auto out = torch::empty({M, n_out}, x.options().dtype(out_bf16 ? at::kBFloat16 : at::kFloat));
  float* op = out_bf16 ? nullptr : out.data_ptr<float>();
  bfloat16_t* obp = out_bf16 ? reinterpret_cast<bfloat16_t*>(out.data_ptr<at::BFloat16>()) : nullptr;
  const auto* wp = reinterpret_cast<const bfloat16_t*>(wpk.data_ptr<at::BFloat16>());
  const int64_t tile = 32;
  at::parallel_for(0, (M + tile - 1) / tile, 1, [&](int64_t begin, int64_t end) {
    // the tile's rows → BF16 pairs in L1 (rows beyond M are zero: whole 8-row register tiles)
    std::vector<bfloat16_t> a(tile * K);
    for (int64_t t = begin; t < end; ++t) {
      const int64_t r0 = t * tile, rows = std::min(tile, M - r0);
      if (in_bf16)
        for (int64_t r = 0; r < rows; ++r) pack_row_pairs_bf16(srcb + (r0 + r) * K, a.data(), r, K);
      else
        for (int64_t r = 0; r < rows; ++r) pack_row_pairs(src + (r0 + r) * K, a.data(), r, K, lwp, lbp, eps);
      if (rows < tile) {
        const int64_t full = (rows / 2) * 2;  // an odd last row's partner
        if (rows % 2)
          for (int64_t kg = 0; kg < K / 4; ++kg) std::memset(a.data() + full * K + kg * 8 + 4, 0, 4 * sizeof(bfloat16_t));
        const int64_t next = (rows + 1) / 2 * 2;
        std::memset(a.data() + next * K, 0, (tile - next) * K * sizeof(bfloat16_t));
      }
      {  // the tile's output lines allocated zeroed (DC ZVA: no read of their old contents), then fully written
        char* base = op ? reinterpret_cast<char*>(op + r0 * n_out) : reinterpret_cast<char*>(obp + r0 * n_out);
        const int64_t bytes = rows * n_out * (op ? 4 : 2);
        if (zva64() && (reinterpret_cast<uintptr_t>(base) & 63) == 0 && bytes % 64 == 0)
          for (int64_t o = 0; o < bytes; o += 64) asm volatile("dc zva, %0" ::"r"(base + o) : "memory");
      }
      linear_pairs_tile(a.data(), wp, bp, op ? op + r0 * n_out : nullptr, rows, K, n_out,
                        rp ? rp + r0 * n_out : nullptr, static_cast<int>(act), obp ? obp + r0 * n_out : nullptr);
    }
  });
  return out;
#endif
}

// linear_bf16 (no norm, act or residual) of the concatenation [x1, x2] of two FP32 inputs [M, K1], [M, K2] along
// the features, without materialising it: each row is gathered into the tile's BF16 operand (the same values).
torch::Tensor linear_bf16_cat(torch::Tensor x1, torch::Tensor x2, torch::Tensor wpk, c10::optional<torch::Tensor> bias,
                              int64_t n_out) {
#if !defined(OBSSPLAT_HAVE_BFMMLA)
  TORCH_CHECK(false, "linear_bf16_cat needs BF16 vector arithmetic (BFMMLA)");
#else
  TORCH_CHECK(x1.dim() == 2 && x2.dim() == 2 && x1.scalar_type() == at::kFloat && x2.scalar_type() == at::kFloat &&
                  x1.size(0) == x2.size(0),
              "x1 [M,K1], x2 [M,K2] float32");
  x1 = x1.contiguous();
  x2 = x2.contiguous();
  const int64_t M = x1.size(0), K1 = x1.size(1), K2 = x2.size(1), K = K1 + K2;
  TORCH_CHECK(K1 % 4 == 0 && K % 8 == 0 && n_out % 8 == 0 && wpk.numel() == K * n_out &&
                  wpk.scalar_type() == at::kBFloat16 && wpk.is_contiguous(),
              "K1 % 4, K and N multiples of 8; packed bf16 weights");
  torch::Tensor bc;
  const float* bp = nullptr;
  if (bias.has_value() && bias->defined()) {
    bc = bias->to(at::kFloat).contiguous();
    TORCH_CHECK(bc.numel() == n_out, "bias size");
    bp = bc.data_ptr<float>();
  }
  auto out = torch::empty({M, n_out}, x1.options());
  float* op = out.data_ptr<float>();
  const float *s1 = x1.data_ptr<float>(), *s2 = x2.data_ptr<float>();
  const auto* wp = reinterpret_cast<const bfloat16_t*>(wpk.data_ptr<at::BFloat16>());
  const int64_t tile = 32;
  at::parallel_for(0, (M + tile - 1) / tile, 1, [&](int64_t begin, int64_t end) {
    std::vector<bfloat16_t> a(tile * K);
    std::vector<float> row(K);
    for (int64_t t = begin; t < end; ++t) {
      const int64_t r0 = t * tile, rows = std::min(tile, M - r0);
      for (int64_t r = 0; r < rows; ++r) {
        std::memcpy(row.data(), s1 + (r0 + r) * K1, K1 * sizeof(float));
        std::memcpy(row.data() + K1, s2 + (r0 + r) * K2, K2 * sizeof(float));
        pack_row_pairs(row.data(), a.data(), r, K, nullptr, nullptr, 0.f);
      }
      if (rows < tile) {
        const int64_t full = (rows / 2) * 2;  // an odd last row's partner
        if (rows % 2)
          for (int64_t kg = 0; kg < K / 4; ++kg) std::memset(a.data() + full * K + kg * 8 + 4, 0, 4 * sizeof(bfloat16_t));
        const int64_t next = (rows + 1) / 2 * 2;
        std::memset(a.data() + next * K, 0, (tile - next) * K * sizeof(bfloat16_t));
      }
      linear_pairs_tile(a.data(), wp, bp, op + r0 * n_out, rows, K, n_out, nullptr, 0);
    }
  });
  return out;
#endif
}

#if defined(__ARM_FEATURE_SVE)
// GELU (tanh approximation) of the active lanes, x / (1 + exp(a)) with a = −2β·x·(1 + κ·x²) clamped to [kExpLo,
// kExpHi]; exp(a) = 2^(n/64) (FEXPA table) · (1 + r + r²/2), |r| ≤ ln 2 / 128 (truncation < 3e-8). The function of
// gelu_tanh_f32x4 to ~1 ulp with half its dependency chain (the pass below is latency-bound).
inline svfloat32_t gelu_tanh_sve(svbool_t pg, svfloat32_t x) {
  const svfloat32_t x2 = svmul_x(pg, x, x);
  svfloat32_t a =
      svmul_x(pg, x, svmla_x(pg, svdup_f32(-2.f * kGeluBeta), x2, svdup_f32(-2.f * kGeluBeta * kGeluKappa)));
  a = svmin_x(pg, svmax_x(pg, a, svdup_f32(kExpLo)), svdup_f32(kExpHi));
  const svfloat32_t shift = svdup_f32(12591040.f);  // as exp_fexpa
  const svfloat32_t z = svmla_x(pg, shift, a, svdup_f32(92.332482616893657f));
  const svfloat32_t nn = svsub_x(pg, z, shift);
  svfloat32_t r = svmls_x(pg, a, nn, svdup_f32(0.693359375f / 64.f));
  r = svmls_x(pg, r, nn, svdup_f32(-2.12194440e-4f / 64.f));
  const svfloat32_t s = svexpa_f32(svreinterpret_u32_f32(z));
  const svfloat32_t p = svmla_x(pg, r, svmul_x(pg, r, r), svdup_f32(0.5f));
  return svdiv_x(pg, x, svadd_x(pg, svmla_x(pg, s, s, p), svdup_f32(1.f)));
}
#endif

// dst[i] = BF16(gelu_tanh(src[i])) for n (a multiple of 16) values: a tight elementwise pass (a GELU inside a
// GEMM's store epilogue is latency-bound: ~3x slower). With SVE gelu_tanh_sve, 4 vectors per step; else the
// arithmetic of gelu_tanh_f32x4, 4 vectors in lockstep.
static void gelu_tanh_to_bf16(const float* src, bfloat16_t* dst, int64_t n) {
#if defined(__ARM_FEATURE_SVE)
  const int64_t vl = static_cast<int64_t>(svcntw());
  const svbool_t all = svptrue_b32();
  auto store = [&](int64_t i, svbool_t pg, svfloat32_t g) {
    svst1h_u32(pg, reinterpret_cast<uint16_t*>(dst + i), svreinterpret_u32_bf16(svcvt_bf16_f32_x(pg, g)));
  };
  int64_t i = 0;
  const int64_t bk = 2 * vl, nblk = n / bk;
  if (nblk >= 3) {
    // gelu_tanh_sve on blocks of 2 vectors, software-pipelined: iteration t runs stage C (divide, round, store)
    // of block t − 2, B (exp → denominator) of t − 1 and A (argument, z, n) of t, so that every stage finds its
    // inputs computed. Per element the operations of gelu_tanh_sve, in its order: the same values.
    const svfloat32_t c1 = svdup_f32(-2.f * kGeluBeta), c3 = svdup_f32(-2.f * kGeluBeta * kGeluKappa);
    const svfloat32_t lo = svdup_f32(kExpLo), hi = svdup_f32(kExpHi);
    const svfloat32_t shift = svdup_f32(12591040.f), c64 = svdup_f32(92.332482616893657f);
    const svfloat32_t l2a = svdup_f32(0.693359375f / 64.f), l2b = svdup_f32(-2.12194440e-4f / 64.f);
    const svfloat32_t half = svdup_f32(0.5f), one = svdup_f32(1.f);
    svfloat32_t ax0, aa0, az0, an0, ax1, aa1, az1, an1;  // stage A: x, a, z, n
    svfloat32_t bx0, bd0, bx1, bd1;                      // stage B: x, 1 + exp(a)
    auto stage_a = [&](int64_t j) {
      ax0 = svld1_f32(all, src + j);
      ax1 = svld1_f32(all, src + j + vl);
      aa0 = svmul_x(all, ax0, svmla_x(all, c1, svmul_x(all, ax0, ax0), c3));
      aa1 = svmul_x(all, ax1, svmla_x(all, c1, svmul_x(all, ax1, ax1), c3));
      aa0 = svmin_x(all, svmax_x(all, aa0, lo), hi);
      aa1 = svmin_x(all, svmax_x(all, aa1, lo), hi);
      az0 = svmla_x(all, shift, aa0, c64);
      az1 = svmla_x(all, shift, aa1, c64);
      an0 = svsub_x(all, az0, shift);
      an1 = svsub_x(all, az1, shift);
    };
    auto stage_b = [&]() {
      svfloat32_t r0 = svmls_x(all, aa0, an0, l2a), r1 = svmls_x(all, aa1, an1, l2a);
      const svfloat32_t s0 = svexpa_f32(svreinterpret_u32_f32(az0));
      const svfloat32_t s1 = svexpa_f32(svreinterpret_u32_f32(az1));
      r0 = svmls_x(all, r0, an0, l2b);
      r1 = svmls_x(all, r1, an1, l2b);
      const svfloat32_t p0 = svmla_x(all, r0, svmul_x(all, r0, r0), half);
      const svfloat32_t p1 = svmla_x(all, r1, svmul_x(all, r1, r1), half);
      bd0 = svadd_x(all, svmla_x(all, s0, s0, p0), one);
      bd1 = svadd_x(all, svmla_x(all, s1, s1, p1), one);
      bx0 = ax0;
      bx1 = ax1;
    };
    auto stage_c = [&](int64_t j) {
      store(j, all, svdiv_x(all, bx0, bd0));
      store(j + vl, all, svdiv_x(all, bx1, bd1));
    };
    stage_a(0);
    stage_b();
    stage_a(bk);
    for (int64_t t = 2; t < nblk; ++t) {
      stage_c((t - 2) * bk);
      stage_b();
      stage_a(t * bk);
    }
    stage_c((nblk - 2) * bk);
    stage_b();
    stage_c((nblk - 1) * bk);
    i = nblk * bk;
  }
  for (; i + 4 * vl <= n; i += 4 * vl) {
    const svfloat32_t g0 = gelu_tanh_sve(all, svld1_f32(all, src + i));
    const svfloat32_t g1 = gelu_tanh_sve(all, svld1_f32(all, src + i + vl));
    const svfloat32_t g2 = gelu_tanh_sve(all, svld1_f32(all, src + i + 2 * vl));
    const svfloat32_t g3 = gelu_tanh_sve(all, svld1_f32(all, src + i + 3 * vl));
    store(i, all, g0);
    store(i + vl, all, g1);
    store(i + 2 * vl, all, g2);
    store(i + 3 * vl, all, g3);
  }
  for (; i < n; i += vl) {
    const svbool_t pg = svwhilelt_b32(i, n);
    store(i, pg, gelu_tanh_sve(pg, svld1_f32(pg, src + i)));
  }
  return;
#endif
  for (int64_t i = 0; i < n; i += 16) {
    float32x4_t v[4] = {vld1q_f32(src + i), vld1q_f32(src + i + 4), vld1q_f32(src + i + 8), vld1q_f32(src + i + 12)};
    gelu_tanh_f32x4_x4(v);
    vst1q_bf16(dst + i, vcvtq_high_bf16_f32(vcvtq_low_bf16_f32(v[0]), v[1]));
    vst1q_bf16(dst + i + 8, vcvtq_high_bf16_f32(vcvtq_low_bf16_f32(v[2]), v[3]));
  }
}

#if defined(OBSSPLAT_HAVE_BFMMLA)
// One row tile of mlp_bf16 (rows ≤ tile): out = res + fc2(gelu_tanh(fc1(LN(src)))) for row-major src / res / out
// (K, n_out values per row). Scratch: a [tile · K], hbuf [tile · hidden] BF16, fbuf [tile · hidden] FP32.
static void mlp_tile(const float* src, int64_t rows, int64_t K, const float* lwp, const float* lbp, float eps,
                     const bfloat16_t* w1p, const float* b1p, int64_t hidden, const bfloat16_t* w2p, const float* b2p,
                     int64_t n_out, const float* rp, float* op, bfloat16_t* a, bfloat16_t* hbuf, float* fbuf,
                     int64_t tile) {
  const int64_t rows8 = (rows + 7) / 8 * 8;
  if (rows8 > rows) std::fill(a, a + tile * K, bfloat16_t());  // zero partner / padding rows
  for (int64_t r = 0; r < rows; ++r) pack_row_pairs(src + r * K, a, r, K, lwp, lbp, eps);
  // fc1 + bias + GELU → BF16 hidden in the pair layout of fc2's A operand
  const int64_t kg1 = K / 4;
  for (int64_t nb = 0; nb < hidden / 8; ++nb) {
    const bfloat16_t* wnb = w1p + nb * kg1 * 32;
    float32x4_t binit[4];
    for (int j = 0; j < 4; ++j) {
      const int64_t o = nb * 8 + 2 * j;
      const float c0 = b1p ? b1p[o] : 0.f, c1 = b1p ? b1p[o + 1] : 0.f;
      const float tmp[4] = {c0, c1, c0, c1};
      binit[j] = vld1q_f32(tmp);
    }
    linear_block_tiles(a, wnb, K, rows8, binit, [&](int64_t xb, int pairs, float32x4_t (*acc)[4]) {
      // pre-activations in the pair layout of fc2's A operand (FP32): rows 2p, 2p + 1 × channels
      // nb·8..nb·8 + 7 are 16 consecutive floats [block][row][4]
      for (int i = 0; i < pairs; ++i) {
        float* f = fbuf + (xb / 2 + i) * 2 * hidden + nb * 16;
        vst1q_f32(f, zip_lo(acc[i][0], acc[i][1]));
        vst1q_f32(f + 4, zip_hi(acc[i][0], acc[i][1]));
        vst1q_f32(f + 8, zip_lo(acc[i][2], acc[i][3]));
        vst1q_f32(f + 12, zip_hi(acc[i][2], acc[i][3]));
      }
    });
  }
  // GELU → BF16 hidden (elementwise over the layout), apart from the GEMM: a tight, pipelined pass
  gelu_tanh_to_bf16(fbuf, hbuf, rows8 * hidden);
  linear_pairs_tile(hbuf, w2p, b2p, op, rows, hidden, n_out, rp, 0);
}
#endif

// The transformer MLP in one pass per row tile: out = residual + fc2(gelu_tanh(fc1(LN(x)))) (LN optional),
// BF16 operands, FP32 accumulation; the hidden activation goes from fc1's store straight into the
// pair-interleaved BF16 operand of fc2 (L1-resident) instead of memory. Same arithmetic as linear_bf16 × 2.
torch::Tensor mlp_bf16(torch::Tensor x, c10::optional<torch::Tensor> ln_weight, c10::optional<torch::Tensor> ln_bias,
                       double ln_eps, torch::Tensor w1, c10::optional<torch::Tensor> b1, int64_t hidden,
                       torch::Tensor w2, c10::optional<torch::Tensor> b2, int64_t n_out,
                       c10::optional<torch::Tensor> residual) {
#if !defined(OBSSPLAT_HAVE_BFMMLA)
  TORCH_CHECK(false, "mlp_bf16 needs BF16 vector arithmetic (BFMMLA)");
#else
  TORCH_CHECK(x.dim() == 2 && x.scalar_type() == at::kFloat && x.device().is_cpu(), "x [M,K] float32 (CPU)");
  x = x.contiguous();
  const int64_t M = x.size(0), K = x.size(1);
  TORCH_CHECK(K % 8 == 0 && hidden % 8 == 0 && n_out % 8 == 0, "K, hidden, N multiples of 8");
  TORCH_CHECK(w1.numel() == K * hidden && w2.numel() == hidden * n_out, "packed weight sizes");
  auto opt = [&](const c10::optional<torch::Tensor>& t, int64_t n) -> torch::Tensor {
    if (!(t.has_value() && t->defined())) return torch::Tensor();
    auto c = t->to(at::kFloat).contiguous();
    TORCH_CHECK(c.numel() == n, "vector size");
    return c;
  };
  auto lw = opt(ln_weight, K), lb = opt(ln_bias, K), b1c = opt(b1, hidden), b2c = opt(b2, n_out);
  if (lw.defined() && !lb.defined()) lb = torch::zeros({K}, x.options());
  torch::Tensor rc;
  const float* rp = nullptr;
  if (residual.has_value() && residual->defined()) {
    rc = residual->contiguous();
    TORCH_CHECK(rc.scalar_type() == at::kFloat && rc.numel() == M * n_out, "residual [M, N] float32");
    rp = rc.data_ptr<float>();
  }
  const float* src = x.data_ptr<float>();
  const float* lwp = lw.defined() ? lw.data_ptr<float>() : nullptr;
  const float* lbp = lb.defined() ? lb.data_ptr<float>() : nullptr;
  const float* b1p = b1c.defined() ? b1c.data_ptr<float>() : nullptr;
  const float* b2p = b2c.defined() ? b2c.data_ptr<float>() : nullptr;
  const auto* w1p = reinterpret_cast<const bfloat16_t*>(w1.data_ptr<at::BFloat16>());
  const auto* w2p = reinterpret_cast<const bfloat16_t*>(w2.data_ptr<at::BFloat16>());
  const float eps = static_cast<float>(ln_eps);
  auto out = torch::empty({M, n_out}, x.options());
  float* op = out.data_ptr<float>();
  const int64_t tile = 32;
  at::parallel_for(0, (M + tile - 1) / tile, 1, [&](int64_t begin, int64_t end) {
    std::vector<bfloat16_t> a(tile * K), hbuf(tile * hidden);
    std::vector<float> fbuf(tile * hidden);
    for (int64_t t = begin; t < end; ++t) {
      const int64_t r0 = t * tile, rows = std::min(tile, M - r0);
      mlp_tile(src + r0 * K, rows, K, lwp, lbp, eps, w1p, b1p, hidden, w2p, b2p, n_out, rp ? rp + r0 * n_out : nullptr,
               op + r0 * n_out, a.data(), hbuf.data(), fbuf.data(), tile);
    }
  });
  return out;
#endif
}

// The Swin transformer layer of RVRT (STL) in one pass per window, CPU inference:
//   x' = x + proj(attn(qkv(LN1(x)))),  y = x' + fc2(gelu_tanh(fc1(LN2(x'))))
// with the windows of window_attention_grid (clip zero-padded to whole windows after LN1, cyclically shifted by
// (sd, sh, sw)). Each window's tokens are gathered, and every step runs on chip with the arithmetic of the op it
// replaces: linear_bf16 (LN1 fused, BF16 out) → window_attention_grid (BF16 in / out) → linear_bf16 (BF16 in, +
// x) → mlp_bf16 (LN2, + x'); a token's values are identical (padded tokens are zero after LN1: their q, k, v are
// the qkv bias rounded to BF16, as window_attention_grid's pad_qkv). x [B, Dd, H, W, C] FP32 → y (same shape).
// Weights packed by pack_linear_bf16; table [T, heads, N, N] as window_attention_grid's.
torch::Tensor stl_fused(torch::Tensor x, torch::Tensor ln1_w, torch::Tensor ln1_b, double ln1_eps, torch::Tensor qkv_w,
                        c10::optional<torch::Tensor> qkv_b, torch::Tensor table, int64_t heads, int64_t wd, int64_t wh,
                        int64_t ww, int64_t sd, int64_t sh, int64_t sw, bool shifted, torch::Tensor proj_w,
                        c10::optional<torch::Tensor> proj_b, torch::Tensor ln2_w, torch::Tensor ln2_b, double ln2_eps,
                        torch::Tensor fc1_w, c10::optional<torch::Tensor> fc1_b, int64_t hidden, torch::Tensor fc2_w,
                        c10::optional<torch::Tensor> fc2_b, c10::optional<torch::Tensor> mask) {
#if !defined(OBSSPLAT_HAVE_BFMMLA)
  TORCH_CHECK(false, "stl_fused needs BF16 vector arithmetic (BFMMLA)");
#else
  TORCH_CHECK(x.dim() == 5 && x.scalar_type() == at::kFloat && x.device().is_cpu(), "x [B,D,H,W,C] float32 (CPU)");
  x = x.contiguous();
  const int64_t B = x.size(0), Dd = x.size(1), H = x.size(2), W = x.size(3), C = x.size(4);
  const int64_t C3 = 3 * C, N = wd * wh * ww;
  TORCH_CHECK(C % heads == 0, "channels");
  const int64_t D = C / heads;
  TORCH_CHECK(D == 32 || D == 16 || D == 64, "head dim 16, 32 or 64");
  TORCH_CHECK(N % 16 == 0, "tokens per window must be a multiple of 16");
  TORCH_CHECK(C % 8 == 0 && hidden % 8 == 0, "C, hidden multiples of 8");
  TORCH_CHECK(qkv_w.numel() == C * C3 && proj_w.numel() == C * C && fc1_w.numel() == C * hidden &&
                  fc2_w.numel() == hidden * C,
              "packed weight sizes");
  for (const auto* w : {&qkv_w, &proj_w, &fc1_w, &fc2_w})
    TORCH_CHECK(w->scalar_type() == at::kBFloat16 && w->is_contiguous(), "packed bf16 weights");
  table = table.to(at::kFloat).contiguous();
  if (mask.has_value() && mask->defined()) {
    // table: the bias [1, heads, N, N]; mask [T, N, N]: the classes' tables bias + mask[t] (FP32 sums), built here
    const auto m = mask->to(at::kFloat).contiguous();
    TORCH_CHECK(table.dim() == 4 && table.size(0) == 1 && m.dim() == 3 && m.size(1) == N && m.size(2) == N,
                "bias [1, heads, N, N] and mask [T, N, N]");
    const int64_t T = m.size(0), NN = N * N;
    auto full = torch::empty({T, heads, N, N}, table.options());
    const float *bp = table.data_ptr<float>(), *mp = m.data_ptr<float>();
    float* fp = full.data_ptr<float>();
    at::parallel_for(0, T * heads, 1, [&](int64_t begin, int64_t end) {
      for (int64_t th = begin; th < end; ++th) {
        const float* b = bp + (th % heads) * NN;
        const float* mm = mp + (th / heads) * NN;
        float* o = fp + th * NN;
        for (int64_t i = 0; i < NN; ++i) o[i] = b[i] + mm[i];
      }
    });
    table = full;
  }
  TORCH_CHECK(table.dim() == 4 && table.size(1) == heads && table.size(2) == N && table.size(3) == N, "table");
  TORCH_CHECK(!shifted || table.size(0) == 8, "shifted windows need 8 table classes");
  auto vec = [&](const c10::optional<torch::Tensor>& t, int64_t n) -> torch::Tensor {
    if (!(t.has_value() && t->defined())) return torch::Tensor();
    auto c = t->to(at::kFloat).contiguous();
    TORCH_CHECK(c.numel() == n, "vector size");
    return c;
  };
  auto ln1w = vec(ln1_w, C), ln1b = vec(ln1_b, C), ln2w = vec(ln2_w, C), ln2b = vec(ln2_b, C);
  TORCH_CHECK(ln1w.defined() && ln1b.defined() && ln2w.defined() && ln2b.defined(), "layer norm weights and biases");
  auto bq = vec(qkv_b, C3), bp = vec(proj_b, C), b1 = vec(fc1_b, hidden), b2 = vec(fc2_b, C);
  auto fp = [](const torch::Tensor& t) -> const float* { return t.defined() ? t.data_ptr<float>() : nullptr; };
  auto bf = [](const torch::Tensor& t) { return reinterpret_cast<const bfloat16_t*>(t.data_ptr<at::BFloat16>()); };
  const float *l1w = fp(ln1w), *l1b = fp(ln1b), *l2w = fp(ln2w), *l2b = fp(ln2b);
  const float *bqp = fp(bq), *bpp = fp(bp), *b1p = fp(b1), *b2p = fp(b2);
  const bfloat16_t *wq = bf(qkv_w), *wp = bf(proj_w), *w1 = bf(fc1_w), *w2 = bf(fc2_w);
  const float e1 = static_cast<float>(ln1_eps), e2 = static_cast<float>(ln2_eps);
  auto out = torch::empty_like(x);
  const float* xp = x.data_ptr<float>();
  float* yp = out.data_ptr<float>();
  const float* tp = table.data_ptr<float>();
  const int64_t Dp = (Dd + wd - 1) / wd * wd, Hp = (H + wh - 1) / wh * wh, Wp = (W + ww - 1) / ww * ww;
  const int64_t nd = Dp / wd, nh = Hp / wh, nw = Wp / ww;
  const float scale = 1.f / std::sqrt(static_cast<float>(D));
  const int64_t windows = B * nd * nh * nw;
  constexpr int64_t mtile = 128;  // the MLP's row tile: a whole window (weights read once per window)
  at::parallel_for(0, windows, 1, [&](int64_t begin, int64_t end) {
    WindowAttentionScratch scratch(D, N);
    std::vector<float> xw(N * C), x1(N * C), fbuf(mtile * hidden);
    std::vector<bfloat16_t> a(N * C), qkv(N * C3), ao(N * C), ma(mtile * C), hbuf(mtile * hidden);
    std::vector<const bfloat16_t*> rows(N);
    std::vector<bfloat16_t*> outs(N);
    std::vector<float*> dst(N);
    for (int64_t i = 0; i < N; ++i) {
      rows[i] = qkv.data() + i * C3;
      outs[i] = ao.data() + i * C;
    }
    for (int64_t win = begin; win < end; ++win) {
      const int64_t b = win / (nd * nh * nw), rem = win % (nd * nh * nw);
      const int64_t id = rem / (nh * nw), ih = (rem / nw) % nh, iw = rem % nw;
      // gather: token → source position (rolled back); LN1 → BF16 pairs (padded tokens: zero rows)
      int64_t i = 0;
      for (int64_t td = 0; td < wd; ++td)
        for (int64_t th = 0; th < wh; ++th)
          for (int64_t tw = 0; tw < ww; ++tw, ++i) {
            const int64_t pd = (id * wd + td + sd) % Dp, ph = (ih * wh + th + sh) % Hp, pw = (iw * ww + tw + sw) % Wp;
            float* xr = xw.data() + i * C;
            if (pd < Dd && ph < H && pw < W) {
              const int64_t pos = ((b * Dd + pd) * H + ph) * W + pw;
              std::memcpy(xr, xp + pos * C, C * sizeof(float));
              pack_row_pairs(xr, a.data(), i, C, l1w, l1b, e1);
              dst[i] = yp + pos * C;
            } else {
              std::memset(xr, 0, C * sizeof(float));
              bfloat16_t* z = a.data() + (i / 2) * 2 * C + (i % 2) * 4;
              for (int64_t c = 0; c < C; c += 4) std::memset(z + (c / 4) * 8, 0, 4 * sizeof(bfloat16_t));
              dst[i] = nullptr;
            }
          }
      // q, k, v of the window's tokens (BF16, [N][3C])
      linear_pairs_tile(a.data(), wq, bqp, nullptr, N, C, C3, nullptr, 0, qkv.data());
      const int64_t cls = shifted ? 4 * (id == nd - 1) + 2 * (ih == nh - 1) + (iw == nw - 1) : 0;
      for (int64_t h = 0; h < heads; ++h)
        window_attention_dispatch<bfloat16_t, bfloat16_t>(D, rows.data(), C, h * D, tp + (cls * heads + h) * N * N,
                                                          outs.data(), N, scale, scratch);
      // x' = x + proj(attention)
      for (int64_t r = 0; r < N; ++r) pack_row_pairs_bf16(ao.data() + r * C, a.data(), r, C);
      linear_pairs_tile(a.data(), wp, bpp, x1.data(), N, C, C, xw.data(), 0);
      // y = x' + MLP(LN2(x')) (into xw), scattered back
      for (int64_t r0 = 0; r0 < N; r0 += mtile) {
        const int64_t rows_t = std::min(mtile, N - r0);
        mlp_tile(x1.data() + r0 * C, rows_t, C, l2w, l2b, e2, w1, b1p, hidden, w2, b2p, C, x1.data() + r0 * C,
                 xw.data() + r0 * C, ma.data(), hbuf.data(), fbuf.data(), mtile);
      }
      for (int64_t r = 0; r < N; ++r)
        if (dst[r]) std::memcpy(dst[r], xw.data() + r * C, C * sizeof(float));
    }
  });
  return out;
#endif
}

// ------------------------------------------------------------------------------------ set fusion

// SetFusion (obssplat.models.fusion) of `n_src` sources per target, CPU inference, FP32: per LR pixel and source
// the token (the source's splat maps and clamped log-coverage pixel-unshuffled ×4, then |Δt|), the 1 × 1 MLP
// e = W1 · leaky_relu(W0 · token + b0, 0.1) + b1 and logits = Wl · e + bl; then over the sources: the token
// weights softmax(logits[0]), [Σ w·e, mean, population variance, max] of e, and the RGB base at HR, Σ softmax(the
// pixel-shuffled logits[1..16]) · RGB. maps [B·N, C, 4H, 4W], log_cov [B·N, 1, 4H, 4W], dt [B·N] → fused [B, H, W,
// 4E] (channels last), base [B, 3, 4H, 4W]. Weights (obssplat.cpu.ops.pack_set_fusion): w0 [K0p][E] (tokens
// zero-padded to K0p, a multiple of 4), w1 [E][E], wl [E][Lp] (logits zero-padded to Lp), k-major.
std::vector<torch::Tensor> set_fusion(torch::Tensor maps, torch::Tensor logcov, torch::Tensor dt, int64_t n_src,
                                      torch::Tensor w0, torch::Tensor b0, torch::Tensor w1, torch::Tensor b1,
                                      torch::Tensor wl, torch::Tensor bl, int64_t n_logits, int64_t rgb_start,
                                      double log_lo, double log_hi) {
#if !defined(__ARM_NEON)
  TORCH_CHECK(false, "set_fusion needs NEON");
#else
  constexpr int64_t S = 4;
  TORCH_CHECK(maps.dim() == 4 && maps.scalar_type() == at::kFloat && maps.device().is_cpu(), "maps [BN,C,HH,WW] float32");
  maps = maps.contiguous();
  logcov = logcov.to(at::kFloat).contiguous();
  dt = dt.to(at::kFloat).contiguous();
  const int64_t BN = maps.size(0), C = maps.size(1), HH = maps.size(2), WW = maps.size(3);
  TORCH_CHECK(n_src >= 1 && n_src <= 16 && BN % n_src == 0 && HH % S == 0 && WW % S == 0, "sources (1..16), size");
  TORCH_CHECK(logcov.numel() == BN * HH * WW && dt.numel() == BN, "log coverage [BN,1,HH,WW], dt [BN]");
  TORCH_CHECK(rgb_start >= 0 && rgb_start + 3 <= C, "rgb channels");
  const int64_t B = BN / n_src, H = HH / S, W = WW / S;
  const int64_t K0 = (C + 1) * S * S + 1, K0p = (K0 + 3) / 4 * 4;
  const int64_t E = b0.numel(), Lp = bl.numel();
  TORCH_CHECK(E % 4 == 0 && Lp % 4 == 0 && n_logits == 1 + S * S && n_logits <= Lp, "embedding / logits");
  for (const auto* t : {&w0, &b0, &w1, &b1, &wl, &bl})
    TORCH_CHECK(t->scalar_type() == at::kFloat && t->is_contiguous(), "packed FP32 weights");
  TORCH_CHECK(w0.numel() == K0p * E && w1.numel() == E * E && wl.numel() == E * Lp && b1.numel() == E, "weight sizes");
  auto fused = torch::empty({B, H, W, 4 * E}, maps.options());
  auto base = torch::empty({B, 3, HH, WW}, maps.options());
  const float *mp = maps.data_ptr<float>(), *lp = logcov.data_ptr<float>(), *dp = dt.data_ptr<float>();
  const float *w0p = w0.data_ptr<float>(), *b0p = b0.data_ptr<float>(), *w1p = w1.data_ptr<float>();
  const float *b1p = b1.data_ptr<float>(), *wlp = wl.data_ptr<float>(), *blp = bl.data_ptr<float>();
  float *fp = fused.data_ptr<float>(), *bp = base.data_ptr<float>();
  const float32x4_t vlo = vdupq_n_f32(static_cast<float>(log_lo)), vhi = vdupq_n_f32(static_cast<float>(log_hi));
  const float inv_n = 1.f / static_cast<float>(n_src);
  constexpr int64_t P = 8;  // LR pixels per tile (the columns of the k-major GEMMs)
  const float32x4_t vinv = vdupq_n_f32(inv_n), vexp_lo = vdupq_n_f32(kExpLo);
  // softmax over the sources of rows `row` of lg ([n][Lp][P]) for the 4 pixels at column offset q → w[n]
  auto softmax_src = [&](const float* lg, int64_t row, int64_t q, float32x4_t* w) {
    float32x4_t m = vdupq_n_f32(-INFINITY), s = vdupq_n_f32(0.f);
    for (int64_t n = 0; n < n_src; ++n) m = vmaxq_f32(m, vld1q_f32(lg + (n * Lp + row) * P + q));
    for (int64_t n = 0; n < n_src; ++n) {
      w[n] = exp_f32x4(vmaxq_f32(vsubq_f32(vld1q_f32(lg + (n * Lp + row) * P + q), m), vexp_lo));
      s = n == 0 ? w[n] : vaddq_f32(s, w[n]);
    }
    for (int64_t n = 0; n < n_src; ++n) w[n] = vdivq_f32(w[n], s);
  };
  at::parallel_for(0, B * H, 1, [&](int64_t begin, int64_t end) {
    // k-major tiles: tokens [K0p][P], hidden [E][P], embeddings [n][E][P], logits [n][Lp][P]
    std::vector<float> tok(K0p * P, 0.f), e1(E * P), e(n_src * E * P), lg(n_src * Lp * P);
    for (int64_t r = begin; r < end; ++r) {
      const int64_t b = r / H, h = r % H;
      for (int64_t x0 = 0; x0 < W; x0 += P) {
        const int64_t np = std::min<int64_t>(P, W - x0);
        for (int64_t n = 0; n < n_src; ++n) {
          const int64_t bn = b * n_src + n;
          // tokens: channel c, sub-row i of LR pixel x0 + p are the 4 floats (j) at HR (S·h + i, S·(x0 + p)) →
          // rows c·16 + 4i + j, column p (4 × 4 transposes)
          for (int64_t c = 0; c <= C; ++c) {
            for (int64_t i = 0; i < S; ++i) {
              const float* src = c < C ? mp + ((bn * C + c) * HH + S * h + i) * WW + S * x0
                                       : lp + (bn * HH + S * h + i) * WW + S * x0;
              float32x4_t v[P];
              for (int64_t p = 0; p < P; ++p) {
                v[p] = p < np ? vld1q_f32(src + 4 * p) : vdupq_n_f32(0.f);
                if (c == C) v[p] = vminq_f32(vmaxq_f32(v[p], vlo), vhi);
              }
              float32x4_t a[4], d[4];
              transpose4(v[0], v[1], v[2], v[3], a[0], a[1], a[2], a[3]);
              transpose4(v[4], v[5], v[6], v[7], d[0], d[1], d[2], d[3]);
              float* t = tok.data() + (c * S * S + i * S) * P;
              for (int j = 0; j < 4; ++j) {
                vst1q_f32(t + j * P, a[j]);
                vst1q_f32(t + j * P + 4, d[j]);
              }
            }
          }
          const float32x4_t vdt = vdupq_n_f32(dp[bn]);
          vst1q_f32(tok.data() + (K0 - 1) * P, vdt);
          vst1q_f32(tok.data() + (K0 - 1) * P + 4, vdt);
          gemm8t(tok.data(), K0, w0p, E, b0p, e1.data());
          for (int64_t k = 0; k < E * P; k += 4) {  // LeakyReLU(0.1): x > 0 ? x : x · 0.1
            const float32x4_t v = vld1q_f32(e1.data() + k);
            vst1q_f32(e1.data() + k, vbslq_f32(vcgtq_f32(v, vdupq_n_f32(0.f)), v, vmulq_f32(v, vdupq_n_f32(0.1f))));
          }
          float* en = e.data() + n * E * P;
          gemm8t(e1.data(), E, w1p, E, b1p, en);
          gemm8t(en, E, wlp, Lp, blp, lg.data() + n * Lp * P);
        }
        for (int64_t q = 0; q < P && x0 + q < W; q += 4) {  // 4 pixels (vector lanes) at a time
          const int64_t nq = std::min<int64_t>(4, W - x0 - q);
          float32x4_t wt[16];
          softmax_src(lg.data(), 0, q, wt);  // token weights: logit 0
          float* fo = fp + ((b * H + h) * W + x0 + q) * 4 * E;
          for (int64_t c = 0; c < E; c += 4) {
            float32x4_t st[4][4];  // [statistic][channel c + cc], lanes: pixels
            for (int cc = 0; cc < 4; ++cc) {
              float32x4_t ws = vdupq_n_f32(0.f), s = ws, mx = vdupq_n_f32(-INFINITY);
              for (int64_t n = 0; n < n_src; ++n) {
                const float32x4_t v = vld1q_f32(e.data() + (n * E + c + cc) * P + q);
                const float32x4_t wv = vmulq_f32(wt[n], v);
                ws = n == 0 ? wv : vaddq_f32(ws, wv);
                s = n == 0 ? v : vaddq_f32(s, v);
                mx = vmaxq_f32(mx, v);
              }
              const float32x4_t mean = vmulq_f32(s, vinv);
              float32x4_t sq = vdupq_n_f32(0.f);
              for (int64_t n = 0; n < n_src; ++n) {
                const float32x4_t dv = vsubq_f32(vld1q_f32(e.data() + (n * E + c + cc) * P + q), mean);
                sq = n == 0 ? vmulq_f32(dv, dv) : vaddq_f32(sq, vmulq_f32(dv, dv));
              }
              st[0][cc] = ws;
              st[1][cc] = mean;
              st[2][cc] = vmulq_f32(sq, vinv);
              st[3][cc] = mx;
            }
            for (int k = 0; k < 4; ++k) {  // [channel][pixel] → [pixel][channel]
              float32x4_t o[4];
              transpose4(st[k][0], st[k][1], st[k][2], st[k][3], o[0], o[1], o[2], o[3]);
              for (int64_t p = 0; p < nq; ++p) vst1q_f32(fo + p * 4 * E + k * E + c, o[p]);
            }
          }
          // RGB base: sub-pixel (i, j) of an LR pixel takes logit 1 + S·i + j; softmax over the sources
          for (int64_t i = 0; i < S; ++i) {
            float32x4_t wj[4][16];  // [j][n], lanes: pixels
            for (int j = 0; j < 4; ++j) softmax_src(lg.data(), 1 + S * i + j, q, wj[j]);
            const int64_t y = S * h + i;
            for (int64_t n = 0; n < n_src; ++n) {  // → [n][pixel], lanes: j
              float32x4_t t[4];
              transpose4(wj[0][n], wj[1][n], wj[2][n], wj[3][n], t[0], t[1], t[2], t[3]);
              for (int j = 0; j < 4; ++j) wj[j][n] = t[j];
            }
            for (int64_t c = 0; c < 3; ++c) {
              float* dst = bp + ((b * 3 + c) * HH + y) * WW + S * (x0 + q);
              for (int64_t p = 0; p < nq; ++p) {
                float32x4_t acc = vdupq_n_f32(0.f);
                for (int64_t n = 0; n < n_src; ++n) {
                  const float* rgb = mp + (((b * n_src + n) * C + rgb_start + c) * HH + y) * WW + S * (x0 + q + p);
                  const float32x4_t pr = vmulq_f32(wj[p][n], vld1q_f32(rgb));
                  acc = n == 0 ? pr : vaddq_f32(acc, pr);
                }
                vst1q_f32(dst + 4 * p, acc);
              }
            }
          }
        }
      }
    }
  });
  return {fused, base};
#endif
}

// A caching CPU allocator for PyTorch tensors. Blocks of 1 MiB or more are rounded up to one of 8 size classes per
// power of two; a freed block is kept on its class's free list (up to `cap` bytes in all) and handed to the next
// allocation of that class instead of going back to the operating system: glibc maps and unmaps such blocks on
// every allocation, so each large tensor of a run would first touch (page fault and zero) fresh memory. Only memory
// is reused, never contents: an allocation is uninitialised storage, as torch.empty specifies. Smaller blocks go to
// c10::alloc_cpu / free_cpu as before.
class CachingCPUAllocator final : public c10::Allocator {
 public:
  static constexpr size_t kMin = size_t(1) << 20;

  static CachingCPUAllocator* instance() {
    static auto* a = new CachingCPUAllocator();  // never destroyed: tensors may outlive everything else
    return a;
  }

  static size_t size_class(size_t n) {
    const int b = 63 - __builtin_clzll(static_cast<unsigned long long>(n));
    const size_t step = size_t(1) << (b - 3);
    return (n + step - 1) & ~(step - 1);
  }

  c10::DataPtr allocate(size_t n) override {
    void* p = nullptr;
    if (n >= kMin) {
      const size_t r = size_class(n);
      {
        std::lock_guard<std::mutex> g(mu_);
        auto it = free_.find(r);
        if (it != free_.end() && !it->second.empty()) {
          p = it->second.back();
          it->second.pop_back();
          cached_ -= r;
        }
      }
      if (p == nullptr) {
        p = c10::alloc_cpu(r);
        std::lock_guard<std::mutex> g(mu_);
        size_[p] = r;
      }
    } else {
      p = c10::alloc_cpu(n);
    }
    return {p, p, &Delete, c10::Device(c10::DeviceType::CPU)};
  }

  c10::DeleterFnPtr raw_deleter() const override { return &Delete; }

  void copy_data(void* dest, const void* src, std::size_t count) const override {
    default_copy_data(dest, src, count);
  }

  void set_cap(size_t cap) {
    std::vector<void*> drop;
    {
      std::lock_guard<std::mutex> g(mu_);
      cap_ = cap;
      for (auto& [r, list] : free_)
        while (cached_ > cap_ && !list.empty()) {
          drop.push_back(list.back());
          list.pop_back();
          size_.erase(drop.back());
          cached_ -= r;
        }
    }
    for (void* p : drop) c10::free_cpu(p);
  }

  std::vector<int64_t> stats() {
    std::lock_guard<std::mutex> g(mu_);
    return {static_cast<int64_t>(cached_), static_cast<int64_t>(size_.size()), static_cast<int64_t>(cap_)};
  }

 private:
  CachingCPUAllocator() = default;

  static void Delete(void* p) { instance()->release(p); }

  void release(void* p) {
    if (p == nullptr) return;
    {
      std::lock_guard<std::mutex> g(mu_);
      auto it = size_.find(p);
      if (it != size_.end()) {
        const size_t r = it->second;
        if (cached_ + r <= cap_) {
          free_[r].push_back(p);
          cached_ += r;
          return;
        }
        size_.erase(it);
      }
    }
    c10::free_cpu(p);
  }

  std::mutex mu_;
  std::unordered_map<void*, size_t> size_;  // every cached-class block, live or free
  std::unordered_map<size_t, std::vector<void*>> free_;
  size_t cached_ = 0, cap_ = 0;
};

// Makes the caching allocator PyTorch's CPU allocator (idempotent) and sets how many bytes of freed blocks it keeps.
std::vector<int64_t> install_caching_allocator(int64_t cap_bytes) {
  auto* a = CachingCPUAllocator::instance();
  a->set_cap(static_cast<size_t>(std::max<int64_t>(cap_bytes, 0)));
  if (c10::GetCPUAllocator() != a) c10::SetCPUAllocator(a, /*priority=*/1);
  return a->stats();
}

// out[n, a, p] = Σ_k basis[n, k] · coeffs[index[n], a, k, p] for coeffs [B, A, K, P] (any strides), index [N]
// int64, basis [N, K]: one spline sample per target from its frame's coefficient maps, summed as
// out = (…((0 + b₀c₀) + b₁c₁) + …) with each product rounded (the loop of ResidualBSpline.per_sample /
// Visibility.at on the gathered maps: the same values). FP32 → out [N, A, P].
torch::Tensor spline_at(torch::Tensor coeffs, torch::Tensor index, torch::Tensor basis) {
  TORCH_CHECK(coeffs.scalar_type() == at::kFloat && basis.scalar_type() == at::kFloat && coeffs.dim() == 4,
              "coeffs [B, A, K, P], basis [N, K] float32");
  basis = basis.contiguous();
  index = index.to(at::kLong).contiguous();
  const int64_t B = coeffs.size(0), A = coeffs.size(1), K = coeffs.size(2), P = coeffs.size(3);
  const int64_t sB = coeffs.stride(0), sA = coeffs.stride(1), sK = coeffs.stride(2), sP = coeffs.stride(3);
  const int64_t N = index.numel();
  TORCH_CHECK(basis.dim() == 2 && basis.size(0) == N && basis.size(1) == K, "basis [N, K]");
  auto out = torch::empty({N, A, P}, coeffs.options());
  const float *cp = coeffs.data_ptr<float>(), *bp = basis.data_ptr<float>();
  const int64_t* ip = index.data_ptr<int64_t>();
  for (int64_t n = 0; n < N; ++n) TORCH_CHECK(ip[n] >= 0 && ip[n] < B, "index out of range");
  float* op = out.data_ptr<float>();
  constexpr int64_t chunk = 2048;
  const int64_t nchunks = (P + chunk - 1) / chunk;
  at::parallel_for(0, N * A * nchunks, 1, [&](int64_t begin, int64_t end) {
    for (int64_t t = begin; t < end; ++t) {
      const int64_t na = t / nchunks, n = na / A, a = na % A;
      const int64_t p0 = (t % nchunks) * chunk, p1 = std::min(P, p0 + chunk);
      const float* b = bp + n * K;
      const float* c = cp + ip[n] * sB + a * sA;
      float* o = op + na * P;
      int64_t p = p0;
#if defined(__ARM_NEON)
      if (sP == 1) {
        for (; p + 8 <= p1; p += 8) {
          float32x4_t acc0 = vdupq_n_f32(0.f), acc1 = vdupq_n_f32(0.f);
          for (int64_t k = 0; k < K; ++k) {
            const float* ck = c + k * sK + p;
            acc0 = vaddq_f32(acc0, vmulq_n_f32(vld1q_f32(ck), b[k]));
            acc1 = vaddq_f32(acc1, vmulq_n_f32(vld1q_f32(ck + 4), b[k]));
          }
          vst1q_f32(o + p, acc0);
          vst1q_f32(o + p + 4, acc1);
        }
      }
#endif
      for (; p < p1; ++p) {
        float acc = 0.f;
        for (int64_t k = 0; k < K; ++k) acc = acc + c[k * sK + p * sP] * b[k];
        o[p] = acc;
      }
    }
  });
  return out;
}

#if defined(OBSSPLAT_HAVE_BFMMLA)
// scale_head_mlp with the 64 → 64 hidden layer in BF16 (its input and weights rounded to BF16, FP32 accumulation;
// w1p: obssplat.cpu.ops.pack_linear_bf16 of w1): the token gather, position terms, ReLUs, the 64 → 3 output layer
// and the bicubic base in FP32, as scale_head_mlp. 8 output pixels of a row per tile: the hidden input in BF16 pixel
// pairs (BFMMLA A operand), 8 × 8 BFMMLA register tiles per block of 8 hidden units.
torch::Tensor scale_head_mlp_bf16(torch::Tensor feat, torch::Tensor iy, torch::Tensor ix, torch::Tensor dy,
                                  torch::Tensor dx, double cell, torch::Tensor pos_w, torch::Tensor pos_b,
                                  torch::Tensor w1p, torch::Tensor b1, torch::Tensor w2, torch::Tensor b2,
                                  torch::Tensor up) {
  TORCH_CHECK(feat.dim() == 4 && feat.size(3) == kHid && feat.scalar_type() == at::kFloat, "feat [N,H,W,64] float");
  TORCH_CHECK(up.dim() == 4 && up.size(1) == 3 && up.size(0) == feat.size(0) && up.scalar_type() == at::kFloat,
              "up [N,3,OH,OW] float");
  const int64_t N = feat.size(0), H = feat.size(1), W = feat.size(2), OH = up.size(2), OW = up.size(3);
  TORCH_CHECK(iy.numel() == OH && dy.numel() == OH && ix.numel() == OW && dx.numel() == OW, "index sizes");
  TORCH_CHECK(pos_w.size(0) == kHid && pos_w.size(1) == 3 && w2.size(0) == 3 && w2.size(1) == kHid, "weight shapes");
  TORCH_CHECK(w1p.scalar_type() == at::kBFloat16 && w1p.is_contiguous() && w1p.numel() == kHid * kHid,
              "w1 packed by pack_linear_bf16");
  feat = feat.contiguous();
  up = up.contiguous();
  auto iy64 = iy.to(at::kLong).contiguous(), ix64 = ix.to(at::kLong).contiguous();
  auto dyf = dy.to(at::kFloat).contiguous(), dxf = dx.to(at::kFloat).contiguous();
  auto pwt = pos_w.to(at::kFloat).t().contiguous();  // [3][64]
  auto pb = pos_b.to(at::kFloat).contiguous();
  auto b1c = b1.to(at::kFloat).contiguous();
  auto w2c = w2.to(at::kFloat).contiguous();
  auto b2c = b2.to(at::kFloat).contiguous();
  auto out = torch::empty_like(up);
  const float* fp = feat.data_ptr<float>();
  const float* upp = up.data_ptr<float>();
  float* op = out.data_ptr<float>();
  const int64_t *iyp = iy64.data_ptr<int64_t>(), *ixp = ix64.data_ptr<int64_t>();
  const float *dyp = dyf.data_ptr<float>(), *dxp = dxf.data_ptr<float>();
  const float *pw = pwt.data_ptr<float>(), *pbp = pb.data_ptr<float>();
  const float *b1p = b1c.data_ptr<float>(), *w2p = w2c.data_ptr<float>(), *b2p = b2c.data_ptr<float>();
  const auto* wpk = reinterpret_cast<const bfloat16_t*>(w1p.data_ptr<at::BFloat16>());
  const float cellf = static_cast<float>(cell);
  const int64_t plane = OH * OW;
  constexpr int64_t kg = kHid / 4;  // k groups of the hidden layer
  float32x4_t binit[kHid / 8][4];
  for (int nb = 0; nb < kHid / 8; ++nb)
    for (int j = 0; j < 4; ++j) {
      const float b0 = b1p[nb * 8 + 2 * j], bb = b1p[nb * 8 + 2 * j + 1];
      const float tmp[4] = {b0, bb, b0, bb};
      binit[nb][j] = vld1q_f32(tmp);
    }
  at::parallel_for(0, N * OH, 1, [&](int64_t begin, int64_t end) {
    alignas(16) bfloat16_t a[4 * kg * 8];  // [pixel pair][k group][2 pixels][4 channels]
    alignas(16) float h2[kHid * 8];         // [channel][pixel]
    const float32x4_t zero = vdupq_n_f32(0.f);
    for (int64_t row = begin; row < end; ++row) {
      const int64_t n = row / OH, oy = row % OH;
      const float* frow = fp + (n * H + iyp[oy]) * W * kHid;
      const float dyv = dyp[oy];
      for (int64_t ox0 = 0; ox0 < OW; ox0 += 8) {
        const int64_t valid = OW - ox0 < 8 ? OW - ox0 : 8;
        for (int p = 0; p < 8; ++p) {
          const int64_t ox = ox0 + (p < valid ? p : valid - 1);
          const float* f = frow + ixp[ox] * kHid;
          const float dxv = dxp[ox];
          bfloat16_t* dst = a + (p / 2) * kg * 8 + (p % 2) * 4;
          for (int c = 0; c < kHid; c += 4) {
            // position linear b + w·(dx, dy, cell) (fused, in that order); hidden = feature + position; ReLU
            float32x4_t v = vfmaq_n_f32(vld1q_f32(pbp + c), vld1q_f32(pw + c), dxv);
            v = vfmaq_n_f32(v, vld1q_f32(pw + kHid + c), dyv);
            v = vfmaq_n_f32(v, vld1q_f32(pw + 2 * kHid + c), cellf);
            vst1_bf16(dst + (c / 4) * 8, vcvt_bf16_f32(vmaxq_f32(vaddq_f32(vld1q_f32(f + c), v), zero)));
          }
        }
        for (int nb = 0; nb < kHid / 8; ++nb) {
          float32x4_t acc[4][4];
          bfmmla_tile_8x8(a, kg * 8, wpk + nb * kg * 32, kg, binit[nb], acc);
          for (int j = 0; j < 4; ++j) {  // channels nb·8 + 2j, + 1 of pixels 0-3 and 4-7, ReLU, [channel][pixel]
            const int c = nb * 8 + 2 * j;
            vst1q_f32(h2 + c * 8, vmaxq_f32(vuzp1q_f32(acc[0][j], acc[1][j]), zero));
            vst1q_f32(h2 + c * 8 + 4, vmaxq_f32(vuzp1q_f32(acc[2][j], acc[3][j]), zero));
            vst1q_f32(h2 + (c + 1) * 8, vmaxq_f32(vuzp2q_f32(acc[0][j], acc[1][j]), zero));
            vst1q_f32(h2 + (c + 1) * 8 + 4, vmaxq_f32(vuzp2q_f32(acc[2][j], acc[3][j]), zero));
          }
        }
        for (int k = 0; k < 3; ++k) {
          const float* wk = w2p + k * kHid;
          float32x4_t a0[4], a1[4];
          for (int s = 0; s < 4; ++s) {
            a0[s] = vmulq_n_f32(vld1q_f32(h2 + s * 8), wk[s]);
            a1[s] = vmulq_n_f32(vld1q_f32(h2 + s * 8 + 4), wk[s]);
          }
          for (int c = 4; c < kHid; c += 4)
            for (int s = 0; s < 4; ++s) {
              a0[s] = vfmaq_n_f32(a0[s], vld1q_f32(h2 + (c + s) * 8), wk[c + s]);
              a1[s] = vfmaq_n_f32(a1[s], vld1q_f32(h2 + (c + s) * 8 + 4), wk[c + s]);
            }
          const float32x4_t b = vdupq_n_f32(b2p[k]);
          const float32x4_t o0 = vaddq_f32(vaddq_f32(vaddq_f32(a0[0], a0[1]), vaddq_f32(a0[2], a0[3])), b);
          const float32x4_t o1 = vaddq_f32(vaddq_f32(vaddq_f32(a1[0], a1[1]), vaddq_f32(a1[2], a1[3])), b);
          const int64_t idx = (n * 3 + k) * plane + oy * OW + ox0;
          if (valid == 8) {
            vst1q_f32(op + idx, vaddq_f32(vld1q_f32(upp + idx), o0));
            vst1q_f32(op + idx + 4, vaddq_f32(vld1q_f32(upp + idx + 4), o1));
          } else {
            alignas(16) float o[8];
            vst1q_f32(o, o0);
            vst1q_f32(o + 4, o1);
            for (int p = 0; p < valid; ++p) op[idx + p] = upp[idx + p] + o[p];
          }
        }
      }
    }
  });
  return out;
}
#endif

// LayerNorm over the last dimension of x [M, C] FP32 (C a multiple of 4): y = (x − mean) · rstd · w + b with the
// population variance, rstd = 1 / sqrt(var + eps), then + residual [M, C] (optional). FP32; the function of
// torch.nn.functional.layer_norm (+ residual) up to the reduction order. Rows in parallel.
torch::Tensor layer_norm_f32(torch::Tensor x, torch::Tensor w, torch::Tensor b, double eps,
                             c10::optional<torch::Tensor> residual) {
  TORCH_CHECK(x.dim() == 2 && x.scalar_type() == at::kFloat, "x [M, C] float32");
  x = x.contiguous();
  const int64_t M = x.size(0), C = x.size(1);
  TORCH_CHECK(C % 4 == 0 && w.numel() == C && b.numel() == C, "C % 4 == 0; weight, bias [C]");
  auto wc = w.to(at::kFloat).contiguous(), bc = b.to(at::kFloat).contiguous();
  torch::Tensor rc;
  const float* rp = nullptr;
  if (residual.has_value() && residual->defined()) {
    rc = residual->contiguous();
    TORCH_CHECK(rc.scalar_type() == at::kFloat && rc.numel() == M * C, "residual [M, C] float32");
    rp = rc.data_ptr<float>();
  }
  auto out = torch::empty({M, C}, x.options());
  const float *xp = x.data_ptr<float>(), *wp = wc.data_ptr<float>(), *bp = bc.data_ptr<float>();
  float* op = out.data_ptr<float>();
  const float inv_c = 1.f / static_cast<float>(C), epsf = static_cast<float>(eps);
  at::parallel_for(0, M, 64, [&](int64_t begin, int64_t end) {
    for (int64_t r = begin; r < end; ++r) {
      const float* row = xp + r * C;
      float32x4_t s0 = vdupq_n_f32(0.f), s1 = s0;
      int64_t c = 0;
      for (; c + 8 <= C; c += 8) {
        s0 = vaddq_f32(s0, vld1q_f32(row + c));
        s1 = vaddq_f32(s1, vld1q_f32(row + c + 4));
      }
      for (; c < C; c += 4) s0 = vaddq_f32(s0, vld1q_f32(row + c));
      const float mean = vaddvq_f32(vaddq_f32(s0, s1)) * inv_c;
      const float32x4_t vm = vdupq_n_f32(mean);
      float32x4_t q0 = vdupq_n_f32(0.f), q1 = q0;
      for (c = 0; c + 8 <= C; c += 8) {
        const float32x4_t d0 = vsubq_f32(vld1q_f32(row + c), vm), d1 = vsubq_f32(vld1q_f32(row + c + 4), vm);
        q0 = vfmaq_f32(q0, d0, d0);
        q1 = vfmaq_f32(q1, d1, d1);
      }
      for (; c < C; c += 4) {
        const float32x4_t d = vsubq_f32(vld1q_f32(row + c), vm);
        q0 = vfmaq_f32(q0, d, d);
      }
      const float rstd = 1.f / std::sqrt(vaddvq_f32(vaddq_f32(q0, q1)) * inv_c + epsf);
      const float32x4_t vr = vdupq_n_f32(rstd);
      float* orow = op + r * C;
      const float* rrow = rp ? rp + r * C : nullptr;
      for (c = 0; c < C; c += 4) {
        float32x4_t y = vmulq_f32(vsubq_f32(vld1q_f32(row + c), vm), vr);
        y = vfmaq_f32(vld1q_f32(bp + c), y, vld1q_f32(wp + c));
        if (rrow) y = vaddq_f32(vld1q_f32(rrow + c), y);
        vst1q_f32(orow + c, y);
      }
    }
  });
  return out;
}


#if defined(OBSSPLAT_HAVE_BFMMLA)
// 3 x 3 "same" convolution by Winograd F(2x2, 3x3): for every 2 x 2 output tile, the 4 x 4 input patch d (zero padding)
// is transformed to V = B^T d B (FP32, then rounded to BF16), the 16 transform positions are 16 GEMMs over the input
// channels against the transformed weights U = G g G^T (BF16, packed per position by pack_linear_bf16; FP32
// accumulation), and Y = A^T M A. Epilogue as conv2d_bf16: (Y + bias) · scale + shift, act (0 none, 2 ReLU, 3 LeakyReLU
// 0.1), + residual. The input is the channel concatenation of the parts xs [N, C_i, H, W] FP32 (any strides, each C_i a
// multiple of 4; not concatenated in memory) → [N, H, W, Cout] FP32. Σ C_i and Cout multiples of 8.
static torch::Tensor winograd_conv3x3_parts(const std::vector<torch::Tensor>& xs, torch::Tensor upk,
                                            c10::optional<torch::Tensor> bias, int64_t cout,
                                            c10::optional<torch::Tensor> scale, c10::optional<torch::Tensor> shift,
                                            c10::optional<torch::Tensor> residual, int64_t act) {
  TORCH_CHECK(!xs.empty(), "at least one input part");
  const torch::Tensor& x = xs[0];
  TORCH_CHECK(x.dim() == 4 && x.scalar_type() == at::kFloat && x.device().is_cpu(), "x [N, C, H, W] float32");
  const int64_t N = x.size(0), H = x.size(2), W = x.size(3);
  struct Part {
    const float* p;
    int64_t sn, scs, shs, sws, C, c0;  // strides, channels, first channel in the concatenation
  };
  std::vector<Part> parts;
  int64_t C = 0;
  for (const auto& xi : xs) {
    TORCH_CHECK(xi.dim() == 4 && xi.scalar_type() == at::kFloat && xi.device().is_cpu() && xi.size(0) == N &&
                    xi.size(2) == H && xi.size(3) == W && xi.size(1) % 4 == 0,
                "parts [N, C_i, H, W] float32, C_i a multiple of 4");
    parts.push_back({xi.data_ptr<float>(), xi.stride(0), xi.stride(1), xi.stride(2), xi.stride(3), xi.size(1), C});
    C += xi.size(1);
  }
  TORCH_CHECK(C % 8 == 0 && cout % 8 == 0, "C and Cout multiples of 8");
  TORCH_CHECK(upk.scalar_type() == at::kBFloat16 && upk.is_contiguous() && upk.numel() == 16 * C * cout,
              "16 packed transformed weight matrices");
  TORCH_CHECK(act == 0 || act == 2 || act == 3, "act: 0, 2 (ReLU) or 3 (LeakyReLU 0.1)");
  torch::Tensor bc, sc, sh, rc;
  const float *bp = nullptr, *scp = nullptr, *shp = nullptr, *rp = nullptr;
  if (bias.has_value() && bias->defined()) {
    bc = bias->to(at::kFloat).contiguous();
    bp = bc.data_ptr<float>();
  }
  if (scale.has_value() && scale->defined()) {
    sc = scale->to(at::kFloat).contiguous();
    sh = shift->to(at::kFloat).contiguous();
    TORCH_CHECK(sc.numel() == N * cout && sh.numel() == N * cout, "scale / shift [N, Cout]");
    scp = sc.data_ptr<float>();
    shp = sh.data_ptr<float>();
  }
  if (residual.has_value() && residual->defined()) {
    rc = residual->contiguous();  // [N, H, W, Cout]
    TORCH_CHECK(rc.scalar_type() == at::kFloat && rc.numel() == N * H * W * cout, "residual [N, H, W, Cout]");
    rp = rc.data_ptr<float>();
  }
  auto out = torch::empty({N, H, W, cout}, x.options());
  float* op = out.data_ptr<float>();
  const auto* wp = reinterpret_cast<const bfloat16_t*>(upk.data_ptr<at::BFloat16>());
  const int64_t TH = (H + 1) / 2, TW = (W + 1) / 2;
  // A tile row is cut into chunks of whole 12-row register tiles (rt_per at most 5, spread evenly): every chunk's
  // 16 GEMMs run as 12 x 8 BFMMLA register tiles whose raw accumulators go to one buffer (no per-row epilogue).
  constexpr int64_t kMaxRowTiles = 5;
  const int64_t row_tiles = (TW + 11) / 12;
  const int64_t nchunks = (row_tiles + kMaxRowTiles - 1) / kMaxRowTiles;
  const int64_t rt_per = (row_tiles + nchunks - 1) / nchunks;  // row tiles per chunk (the last one may have fewer)
  const int64_t TC = rt_per * 12;                                // tiles (GEMM rows) per chunk
  const int64_t NB = cout / 8, kgs = C / 4;
  // per-thread scratch from one tensor (the caching CPU allocator: no fresh pages per call), 64-byte aligned parts:
  // mbuf [16][rt_per][NB][96] FP32 (the raw 12 x 8 register tiles), apk16 [16][TC][C] BF16 (the GEMM operands, pair
  // layout), dpix [24][C] FP32 (gathered patch of a non-channels-last part), zero [C] FP32, zinit [96] FP32 (zeros)
  auto up64 = [](int64_t b) { return (b + 63) / 64 * 64; };
  const int64_t mbuf_b = up64(16 * TC * cout * 4), apk_b = up64(16 * TC * C * 2), dpix_b = up64(24 * C * 4),
                zero_b = up64(C * 4), zinit_b = up64(96 * 4);
  const int64_t per = mbuf_b + apk_b + dpix_b + zero_b + zinit_b;
  const int64_t nthr = at::get_num_threads();
  auto scratch = torch::empty({nthr * per + 64}, x.options().dtype(at::kByte));
  uint8_t* sbase = reinterpret_cast<uint8_t*>((reinterpret_cast<uintptr_t>(scratch.data_ptr<uint8_t>()) + 63) &
                                              ~static_cast<uintptr_t>(63));
  at::parallel_for(0, N * TH, 1, [&](int64_t begin, int64_t end) {
    uint8_t* mine = sbase + std::min<int64_t>(at::get_thread_num(), nthr - 1) * per;
    float* mbuf = reinterpret_cast<float*>(mine);
    bfloat16_t* apk16 = reinterpret_cast<bfloat16_t*>(mine + mbuf_b);
    float* dpix = reinterpret_cast<float*>(mine + mbuf_b + apk_b);
    float* zero = reinterpret_cast<float*>(mine + mbuf_b + apk_b + dpix_b);
    float* zinit = reinterpret_cast<float*>(mine + mbuf_b + apk_b + dpix_b + zero_b);
    std::memset(zero, 0, C * sizeof(float));
    std::memset(zinit, 0, 96 * sizeof(float));
    const int64_t pos_stride = TC * C;              // bf16 per GEMM operand
    const int64_t mpos_stride = rt_per * NB * 96;  // floats per GEMM result
    for (int64_t item = begin; item < end; ++item) {
      const int64_t n = item / TH, ty = item % TH;
      for (int64_t ck = 0; ck < nchunks; ++ck) {
        const int64_t tx0 = ck * TC;
        if (tx0 >= TW) break;
        const int64_t nt = std::min(TC, TW - tx0);
        const int64_t nrt = (nt + 11) / 12;
        const int64_t rows_even = (nt + 1) / 2 * 2;
        // zero the operand rows past the chunk's tile pairs (rows of the last 12-row register tile)
        if (rows_even < nrt * 12)
          for (int pos = 0; pos < 16; ++pos)
            std::memset(apk16 + pos * pos_stride + rows_even * C, 0, (nrt * 12 - rows_even) * C * sizeof(bfloat16_t));
        // input transform V = B^T d B of tiles t, t + 1 (4 x 6 input patch), both rounded to BF16 into one 128-bit
        // store per pair, position and 4 channels (an odd last tile's partner row: zeros); part by part
        for (int64_t t = 0; t < nt; t += 2)
          for (const Part& pt : parts) {
            const bool two = t + 1 < nt;
            const float* xn = pt.p + n * pt.sn;
            const float* p[4][6];
            for (int i = 0; i < 4; ++i) {
              const int64_t yy = 2 * ty - 1 + i;
              for (int j = 0; j < 6; ++j) {
                const int64_t xx = 2 * (tx0 + t) - 1 + j;
                if (yy < 0 || yy >= H || xx < 0 || xx >= W) {
                  p[i][j] = zero;
                } else if (pt.scs == 1) {  // channels-last: the patch straight from the part
                  p[i][j] = xn + yy * pt.shs + xx * pt.sws;
                } else {
                  float* dp = dpix + (i * 6 + j) * C;
                  for (int64_t c = 0; c < pt.C; ++c) dp[c] = xn[c * pt.scs + yy * pt.shs + xx * pt.sws];
                  p[i][j] = dp;
                }
              }
            }
            bfloat16_t* dst0 = apk16 + (t / 2) * 2 * C + (pt.c0 / 4) * 8;
            for (int64_t c = 0; c < pt.C; c += 4) {
              float32x4_t r[4][6];
              for (int j = 0; j < 6; ++j) {  // B^T d (over rows i)
                const float32x4_t d0 = vld1q_f32(p[0][j] + c), d1 = vld1q_f32(p[1][j] + c);
                const float32x4_t d2 = vld1q_f32(p[2][j] + c), d3 = vld1q_f32(p[3][j] + c);
                r[0][j] = vsubq_f32(d0, d2);
                r[1][j] = vaddq_f32(d1, d2);
                r[2][j] = vsubq_f32(d2, d1);
                r[3][j] = vsubq_f32(d1, d3);
              }
              const float32x4_t z = vdupq_n_f32(0.f);
              for (int a = 0; a < 4; ++a) {  // (B^T d) B (over columns): tile t on columns 0-3, tile t + 1 on 2-5
                const float32x4_t v0 = vsubq_f32(r[a][0], r[a][2]), v1 = vaddq_f32(r[a][1], r[a][2]);
                const float32x4_t v2 = vsubq_f32(r[a][2], r[a][1]), v3 = vsubq_f32(r[a][1], r[a][3]);
                const float32x4_t w0 = two ? vsubq_f32(r[a][2], r[a][4]) : z;
                const float32x4_t w1 = two ? vaddq_f32(r[a][3], r[a][4]) : z;
                const float32x4_t w2 = two ? vsubq_f32(r[a][4], r[a][3]) : z;
                const float32x4_t w3 = two ? vsubq_f32(r[a][3], r[a][5]) : z;
                bfloat16_t* dst = dst0 + (a * 4) * pos_stride + (c / 4) * 8;
                vst1q_bf16(dst, vcvtq_high_bf16_f32(vcvtq_low_bf16_f32(v0), w0));
                vst1q_bf16(dst + pos_stride, vcvtq_high_bf16_f32(vcvtq_low_bf16_f32(v1), w1));
                vst1q_bf16(dst + 2 * pos_stride, vcvtq_high_bf16_f32(vcvtq_low_bf16_f32(v2), w2));
                vst1q_bf16(dst + 3 * pos_stride, vcvtq_high_bf16_f32(vcvtq_low_bf16_f32(v3), w3));
              }
            }
          }
        // the 16 GEMMs M[p] = V[p] · U[p]: 12 x 8 register tiles (rows rt · 12 .., channels nb · 8 ..), raw into mbuf.
        // The tile stores its accumulators to the L1-resident accb and they are copied on: Neoverse-V2 was measured to
        // store a stale accumulator now and then when the tile's stores go straight to the (L1-missing) mbuf.
        alignas(64) float accb[96];
        for (int pos = 0; pos < 16; ++pos) {
          const bfloat16_t* apos = apk16 + pos * pos_stride;
          const bfloat16_t* wpos = wp + pos * C * cout;
          float* mpos = mbuf + pos * mpos_stride;
          for (int64_t nb = 0; nb < NB; ++nb)
            for (int64_t rt = 0; rt < nrt; ++rt) {
              bfmmla_tile_12x8(apos + rt * 12 * C, 2 * C * static_cast<int64_t>(sizeof(bfloat16_t)),
                               wpos + nb * kgs * 32, kgs, zinit, accb);
              float* dst = mpos + (rt * NB + nb) * 96;
              for (int e = 0; e < 96; e += 8) {
                vst1q_f32(dst + e, vld1q_f32(accb + e));
                vst1q_f32(dst + e + 4, vld1q_f32(accb + e + 4));
              }
            }
        }
        // output transform Y = A^T M A on the raw 2 x 2 register blocks (rows 2i, 2i + 1 = tiles × channels 2j, 2j +
        // 1), then rows apart (64-bit zips of channel pairs j, j + 1), epilogue, store
        const int64_t oy = 2 * ty;
        for (int64_t rt = 0; rt < nrt; ++rt)
          for (int i = 0; i < 6; ++i) {
            const int64_t t0 = rt * 12 + 2 * i;  // tiles t0, t0 + 1 of the chunk
            if (t0 >= nt) break;
            const int64_t ox0 = 2 * (tx0 + t0);
            for (int64_t nb = 0; nb < NB; ++nb) {
              const float* mb = mbuf + (rt * NB + nb) * 96 + i * 16;
              for (int jp = 0; jp < 2; ++jp) {
                float32x4_t y[2][2][2];  // [j - 2jp][output row][output column]
                for (int jj = 0; jj < 2; ++jj) {
                  const float* mj = mb + (2 * jp + jj) * 4;
                  float32x4_t s0[4], s1[4];
                  for (int b = 0; b < 4; ++b) {
                    const float32x4_t m0 = vld1q_f32(mj + (0 * 4 + b) * mpos_stride);
                    const float32x4_t m1 = vld1q_f32(mj + (1 * 4 + b) * mpos_stride);
                    const float32x4_t m2 = vld1q_f32(mj + (2 * 4 + b) * mpos_stride);
                    const float32x4_t m3 = vld1q_f32(mj + (3 * 4 + b) * mpos_stride);
                    s0[b] = vaddq_f32(vaddq_f32(m0, m1), m2);
                    s1[b] = vsubq_f32(vsubq_f32(m1, m2), m3);
                  }
                  y[jj][0][0] = vaddq_f32(vaddq_f32(s0[0], s0[1]), s0[2]);
                  y[jj][0][1] = vsubq_f32(vsubq_f32(s0[1], s0[2]), s0[3]);
                  y[jj][1][0] = vaddq_f32(vaddq_f32(s1[0], s1[1]), s1[2]);
                  y[jj][1][1] = vsubq_f32(vsubq_f32(s1[1], s1[2]), s1[3]);
                }
                const int64_t o = nb * 8 + jp * 4;
                const float32x4_t bv = bp ? vld1q_f32(bp + o) : vdupq_n_f32(0.f);
                float32x4_t sv = bv, hv = bv;
                if (scp) {
                  sv = vld1q_f32(scp + n * cout + o);
                  hv = vld1q_f32(shp + n * cout + o);
                }
                for (int ti = 0; ti < 2; ++ti) {  // tile t0 + ti: zip1 (row 2i) / zip2 (row 2i + 1)
                  if (t0 + ti >= nt) break;
                  for (int pi = 0; pi < 2; ++pi)
                    for (int qi = 0; qi < 2; ++qi) {
                      const int64_t yy = oy + pi, xx = ox0 + 2 * ti + qi;
                      if (yy >= H || xx >= W) continue;
                      const float64x2_t lo = vreinterpretq_f64_f32(y[0][pi][qi]);
                      const float64x2_t hi = vreinterpretq_f64_f32(y[1][pi][qi]);
                      float32x4_t v = vreinterpretq_f32_f64(ti == 0 ? vzip1q_f64(lo, hi) : vzip2q_f64(lo, hi));
                      v = vaddq_f32(v, bv);
                      if (scp) v = vaddq_f32(vmulq_f32(v, sv), hv);
                      if (act == 2)
                        v = vmaxq_f32(v, vdupq_n_f32(0.f));
                      else if (act == 3)
                        v = vbslq_f32(vcgtq_f32(v, vdupq_n_f32(0.f)), v, vmulq_f32(v, vdupq_n_f32(0.1f)));
                      const int64_t idx = ((n * H + yy) * W + xx) * cout + o;
                      if (rp) v = vaddq_f32(vld1q_f32(rp + idx), v);
                      vst1q_f32(op + idx, v);
                    }
                }
              }
            }
          }
      }
    }
  });
  return out;
}

// winograd_conv3x3_parts of one input x [N, C, H, W].
torch::Tensor winograd_conv3x3(torch::Tensor x, torch::Tensor upk, c10::optional<torch::Tensor> bias, int64_t cout,
                               c10::optional<torch::Tensor> scale, c10::optional<torch::Tensor> shift,
                               c10::optional<torch::Tensor> residual, int64_t act) {
  return winograd_conv3x3_parts({x}, upk, bias, cout, scale, shift, residual, act);
}

// winograd_conv3x3_parts of the channel concatenation of xs (not materialised).
torch::Tensor winograd_conv3x3_multi(std::vector<torch::Tensor> xs, torch::Tensor upk, c10::optional<torch::Tensor> bias,
                                     int64_t cout, c10::optional<torch::Tensor> scale,
                                     c10::optional<torch::Tensor> shift, c10::optional<torch::Tensor> residual,
                                     int64_t act) {
  return winograd_conv3x3_parts(xs, upk, bias, cout, scale, shift, residual, act);
}
#endif

PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {
  m.def("layer_norm_f32", &layer_norm_f32, "LayerNorm over the last dim (+ residual), FP32");
#if defined(OBSSPLAT_HAVE_BFMMLA)
  m.def("winograd_conv3x3", &winograd_conv3x3, "3 x 3 conv by Winograd F(2x2,3x3), BF16 GEMMs (FP32 acc)");
  m.def("winograd_conv3x3_multi", &winograd_conv3x3_multi, "winograd_conv3x3 of a channel concatenation of parts");
#endif
#if defined(OBSSPLAT_HAVE_BFMMLA)
  m.def("scale_head_mlp_bf16", &scale_head_mlp_bf16, "scale_head_mlp with the hidden layer in BF16 (FP32 acc)");
#endif
  m.def("spline_at", &spline_at, "per-target spline sum of coefficients gathered from their frames (FP32)");
  m.def("install_caching_allocator", &install_caching_allocator,
        "cache freed CPU tensor blocks >= 1 MiB (up to cap bytes); returns [cached bytes, blocks, cap]");
  m.def("set_fusion", &set_fusion, "SetFusion: source tokens, 1 x 1 MLP, set reductions and RGB base (FP32)");
  m.def("mlp_bf16", &mlp_bf16, "residual + fc2(gelu_tanh(fc1(LN(x)))) with BF16 operands, FP32 accumulation");
  m.def("stl_fused", &stl_fused, "Swin transformer layer (LN, qkv, window attention, proj, LN, MLP) per window");
  m.def("deform_attn_flow_nhwc", &deform_attn_flow_nhwc, "guided deformable attention, offsets formed in-kernel");
  m.def("window_attention_grid", &window_attention_grid, "window attention on the unpartitioned clip (shift, pad)");
  m.def("implicit_warp_attn", &implicit_warp_attn, "IART implicit alignment attention, split projections (FP32)");
  m.def("iart_frac_encoding", &iart_frac_encoding, "IART sine encoding of the fractional target positions (FP32)");
  m.def("quantize_rgb_nhwc", &quantize_rgb_nhwc, "float RGB [N,3,H,W] -> uint8 [N,H,W,3], round half up");
  m.def("pixel_shuffle_f32", &pixel_shuffle_f32, "pixel_shuffle of any-strided FP32 input, contiguous output");
  m.def("upsample_bicubic", &upsample_bicubic, "bicubic resize (align_corners False, A = -0.75), FP32");
  m.def("gru_gates", &gru_gates, "RAFT ConvGRU: (sigmoid(zr[:, :n]), sigmoid(zr[:, n:]) * h), channels-last (FP32)");
  m.def("gru_update", &gru_update, "RAFT ConvGRU: (1 - z) * h + tanh(q) * z, channels-last (FP32)");
  m.def("flow_warp_nhwc", &flow_warp_nhwc, "bilinear backward warp by a flow, zero padding, channels-last (FP32)");
  m.def("window_attention", &window_attention, "window attention: BF16 QK^T and PV (FP32 acc), FP32 softmax");
  m.def("bilinear_sample_border", &bilinear_sample_border, "bilinear sample, border padding, pixel coords (FP32)");
  m.def("corr_lookup", &corr_lookup, "RAFT correlation pyramid lookup (FP32, channels-last out)");
  m.def("conv2d_f32", &conv2d_f32, "k x k (1, 3) same convolution in FP32 (NCHW out)");
  m.def("conv2d_direct_f32", &conv2d_direct_f32, "direct FP32 convolution for few input channels (NHWC memory)");
  m.def("linear_bf16", &linear_bf16, "x @ W^T + b with BF16 operands, FP32 accumulation");
  m.def("linear_bf16_cat", &linear_bf16_cat, "cat([x1, x2], -1) @ W^T + b with BF16 operands, FP32 accumulation");
  m.def("conv2d_bf16_padded", &conv2d_bf16_padded, "3 x 3 conv2d_bf16 of a padded BF16 pair-layout input");
  m.def("conv2d_bf16_padded_to_padded", &conv2d_bf16_padded_to_padded,
        "3 x 3 conv2d_bf16 of a padded BF16 input, delivered as the padded BF16 input of the next 3 x 3 conv");
  m.def("conv2d_bf16_multi", &conv2d_bf16_multi, "conv2d_bf16 of the channel concatenation of several inputs");
  m.def("conv2d_bf16", &conv2d_bf16, "k x k same convolution, BF16 operands, FP32 accumulation (NHWC out)");
  m.def("splat_fwd", &splat_fwd, "normalised Gaussian splat (FP32)");
  m.def("scale_head_mlp", &scale_head_mlp, "learned scale head per-pixel MLP + bicubic base (FP32)");
  m.def("deform_attn_nhwc", &deform_attn_nhwc, "RVRT guided deformable attention, channels-last (FP32)");
  m.def("gelu_tanh", &gelu_tanh, "GELU, tanh approximation (FP32)");
}
