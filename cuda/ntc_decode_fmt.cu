// Neural texture decoder for every latent format (unpack path).
//
// Same model and frame as decoder v2 (concat4 / bilerp4, output-space STF, 3-layer
// MLP with FP16 MMA), but the latents are read in their stored format and
// dequantized to FP16 in registers before layer 1:
//   FMT_F16     fp16 values                          32 B / texel
//   FMT_MXINT8  int8 * 2^-6, E8M0 scale per 32       16 B / texel + 1 B / 2 texels
//   FMT_MXFP8   E4M3, E8M0 scale per 32              16 B / texel + 1 B / 2 texels
//   FMT_MXFP6   E2M3 (6-bit packed), E8M0 per 32     12 B / texel + 1 B / 2 texels
//   FMT_MXFP4   E2M1, E8M0 per 32                     8 B / texel + 1 B / 2 texels
//   FMT_INT8    int8, fp32 scale per channel         16 B / texel
//   FMT_INT4    int4, fp32 scale per channel          8 B / texel
// (NVFP4 runs in decoder v2, FP4-direct or FP16-unpack.) MX blocks of 32 values
// are two consecutive texels in storage order, so a texel's scale is scales[t >> 1].
//
// bilerp4: each texel's dequantized values are multiplied by its bilinear weight
// (folded into the dequantization multiply, fp32), as model.weight_taps does for
// non-NVFP4 formats.
//
// Layer-1 K-tile kt = grid kt/4, texel kt%4: lane quad tq holds channels tq*2, +1
// (a0/a1) and tq*2 + 8, +9 (a2/a3), the standard FP16 fragment order.

#include <ATen/cuda/CUDAContext.h>
#include <c10/cuda/CUDAException.h>
#include <cuda_fp16.h>
#include <cuda_fp8.h>
#include <torch/extension.h>

#include <cstdint>

namespace {

constexpr int OUT_CH = 9;
constexpr int N1 = 8, K2 = 4, N2 = 8, K3 = 4, N3 = 2;
constexpr int L23_FRAGS = K2 * N2 + K3 * N3;
constexpr int W1_FRAGS = 8 * N1, PE_FRAGS = N1;

constexpr int FMT_F16 = 0, FMT_MXINT8 = 1, FMT_MXFP8 = 2, FMT_MXFP6 = 3, FMT_MXFP4 = 4, FMT_INT8 = 5, FMT_INT4 = 6;

struct Grid {
  const uint8_t* codes;   // texel-major, see the table above
  const uint8_t* scales;  // MX: E8M0 byte per 2 texels
  const float* ch_scale;  // INT8 / INT4: 16 per-channel scales
  int w, h;
};

struct Weights {
  const uint2* w1;   // [8 k][8 n][32] FP16 B fragments (latent inputs)
  const uint2* pe;   // [8 n][32]
  const uint2* w23;
  const float* bias;  // [144]
};

__device__ __forceinline__ uint32_t pcg(uint32_t v) {
  uint32_t s = v * 747796405u + 2891336453u;
  uint32_t w = ((s >> ((s >> 28u) + 4u)) ^ s) * 277803737u;
  return (w >> 22u) ^ w;
}
__device__ __forceinline__ float uniform(uint32_t seed) { return (pcg(seed) >> 8) * (1.0f / 16777216.0f); }
__device__ __forceinline__ int wrap(int i, int n) { return ((i % n) + n) % n; }
__device__ __forceinline__ float texel_coord(float u, int res) { return __fadd_rn(__fmul_rn(u, float(res)), -0.5f); }

struct Taps {
  int t[2][4];
  float f[2][2];
  float u, v;
};

__device__ __forceinline__ Taps make_taps(const Grid* g, float u, float v, int W, int H, uint32_t seed) {
  Taps T;
  float x = texel_coord(u, W), y = texel_coord(v, H);
  float x0 = floorf(x), y0 = floorf(y);
  int tx = wrap((int)x0 + (uniform(seed) < x - x0 ? 1 : 0), W);
  int ty = wrap((int)y0 + (uniform(seed ^ 0x9e3779b9u) < y - y0 ? 1 : 0), H);
  T.u = __fdiv_rn(float(tx) + 0.5f, float(W));
  T.v = __fdiv_rn(float(ty) + 0.5f, float(H));
#pragma unroll
  for (int k = 0; k < 2; ++k) {
    float gx = texel_coord(T.u, g[k].w), gy = texel_coord(T.v, g[k].h);
    float gx0 = floorf(gx), gy0 = floorf(gy);
    T.f[k][0] = gx - gx0;
    T.f[k][1] = gy - gy0;
    int xa = wrap((int)gx0, g[k].w), ya = wrap((int)gy0, g[k].h);
    int xb = (xa + 1) % g[k].w, yb = (ya + 1) % g[k].h;
    T.t[k][0] = ya * g[k].w + xa;
    T.t[k][1] = ya * g[k].w + xb;
    T.t[k][2] = yb * g[k].w + xa;
    T.t[k][3] = yb * g[k].w + xb;
  }
  return T;
}

__device__ __forceinline__ uint32_t h2u(__half2 h) { return *reinterpret_cast<uint32_t*>(&h); }
__device__ __forceinline__ uint32_t relu_pack(float a, float b) { return h2u(__floats2half2_rn(fmaxf(a, 0.f), fmaxf(b, 0.f))); }

__device__ __forceinline__ void mma16816(float* d, const uint32_t* a, uint2 b) {
  asm volatile(
      "mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 "
      "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};\n"
      : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3])
      : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b.x), "r"(b.y));
}

__device__ __forceinline__ float2 cvt_e2m1x2(uint32_t byte) {
  uint32_t out;
  asm("{\n .reg .b8 t;\n cvt.u8.u32 t, %1;\n cvt.rn.f16x2.e2m1x2 %0, t;\n}\n" : "=r"(out) : "r"(byte));
  return __half22float2(*reinterpret_cast<__half2*>(&out));
}
__device__ __forceinline__ float e4m3(uint32_t byte) {
  __nv_fp8_e4m3 s;
  s.__x = uint8_t(byte);
  return float(s);
}
__device__ __forceinline__ float e2m3(uint32_t c) {  // 6-bit: sign, 2 exponent bits (bias 1), 3 mantissa bits
  uint32_t e = (c >> 3) & 3u, m = c & 7u;
  float mag = e ? ldexpf(1.f + m * 0.125f, int(e) - 1) : m * 0.125f;
  return (c & 32u) ? -mag : mag;
}

// channels c, c + 1 (c even) of texel t, dequantized, times weight w
template <int FMT>
__device__ __forceinline__ uint32_t load_pair(const Grid& g, int t, int c, float w) {
  float2 v;
  float s0 = 1.f, s1 = 1.f;
  if constexpr (FMT == FMT_F16) {
    uint32_t x = reinterpret_cast<const uint32_t*>(g.codes)[t * 8 + (c >> 1)];
    v = __half22float2(*reinterpret_cast<__half2*>(&x));
  } else if constexpr (FMT == FMT_MXINT8 || FMT == FMT_MXFP8 || FMT == FMT_INT8) {
    uint32_t x = reinterpret_cast<const uint16_t*>(g.codes)[t * 8 + (c >> 1)];
    if constexpr (FMT == FMT_MXFP8) v = make_float2(e4m3(x & 0xffu), e4m3(x >> 8));
    else v = make_float2(float(int8_t(x & 0xffu)), float(int8_t(x >> 8)));
  } else if constexpr (FMT == FMT_MXFP6) {
    int bit = t * 96 + 6 * c;  // 12 bits for the pair, starting at bit offset 0 or 4 of a byte
    uint32_t x = (uint32_t(g.codes[bit >> 3]) | (uint32_t(g.codes[(bit >> 3) + 1]) << 8)) >> (bit & 7);
    v = make_float2(e2m3(x & 63u), e2m3((x >> 6) & 63u));
  } else {  // 4-bit
    uint32_t x = g.codes[t * 8 + (c >> 1)];
    if constexpr (FMT == FMT_MXFP4) v = cvt_e2m1x2(x);
    else v = make_float2(float(int((x & 0xfu) << 28) >> 28), float(int((x >> 4) << 28) >> 28));
  }
  if constexpr (FMT == FMT_MXINT8 || FMT == FMT_MXFP8 || FMT == FMT_MXFP6 || FMT == FMT_MXFP4) {
    s0 = s1 = exp2f(float(int(g.scales[t >> 1]) - 127)) * (FMT == FMT_MXINT8 ? (1.f / 64.f) : 1.f);
  } else if constexpr (FMT == FMT_INT8 || FMT == FMT_INT4) {
    s0 = g.ch_scale[c];
    s1 = g.ch_scale[c + 1];
  }
  return h2u(__floats2half2_rn(v.x * s0 * w, v.y * s1 * w));
}

template <int N>
__device__ __forceinline__ void to_next(const float (*acc)[4], uint32_t (*a)[4]) {
#pragma unroll
  for (int j = 0; j < N / 2; ++j) {
    a[j][0] = relu_pack(acc[2 * j][0], acc[2 * j][1]);
    a[j][1] = relu_pack(acc[2 * j][2], acc[2 * j][3]);
    a[j][2] = relu_pack(acc[2 * j + 1][0], acc[2 * j + 1][1]);
    a[j][3] = relu_pack(acc[2 * j + 1][2], acc[2 * j + 1][3]);
  }
}

template <int K, int N>
__device__ __forceinline__ void layer(const uint32_t (*a)[4], const uint2* wfrag, const float* bias, float (*acc)[4], int lane) {
  const int tq = lane & 3;
#pragma unroll
  for (int n = 0; n < N; ++n) {
    float b0 = bias[n * 8 + tq * 2], b1 = bias[n * 8 + tq * 2 + 1];
    acc[n][0] = b0; acc[n][1] = b1; acc[n][2] = b0; acc[n][3] = b1;
#pragma unroll
    for (int k = 0; k < K; ++k) mma16816(acc[n], a[k], wfrag[(k * N + n) * 32 + lane]);
  }
}

// decode_range (real-time path, no host sync): as in ntc_decode_v2.cu, the launch decodes pixels [off, off + cnt) of a
// sorted pixel list (off, cnt, frame read from device memory); pixel p reads uv[idx[off + p]], writes out[idx[off + p]]
// and is seeded with p.
struct Range {
  const int* idx;      // nullptr: plain launch
  const int* rng;      // [2] off, cnt
  const int* frame;    // [1]; kernel frame = frame[0] ^ frame_xor
  uint32_t frame_xor;
  int clamp;           // clamp the outputs to [0, 1]
};
__device__ __forceinline__ int pix(const Range& R, int off, int p) { return R.idx ? R.idx[off + p] : p; }

template <int FMT>
__global__ void __launch_bounds__(256) decode_fmt(Grid g0, Grid g1, int W, int H, const float2* __restrict__ uv, int n_pix,
                                                  uint32_t frame, Weights wt, int bilerp, float* __restrict__ out, Range R) {
  int off = 0;
  if (R.rng) {
    off = R.rng[0];
    n_pix = R.rng[1];
    frame = uint32_t(R.frame[0]) ^ R.frame_xor;
  }
  if (int(blockIdx.x * (blockDim.x >> 5)) * 16 >= n_pix) return;  // no pixel for this block: skip the weight load
  __shared__ uint2 s_w1[W1_FRAGS * 32];
  __shared__ uint2 s_pe[PE_FRAGS * 32];
  __shared__ uint2 s_w23[L23_FRAGS * 32];
  __shared__ float s_bias[144];
  for (int i = threadIdx.x; i < W1_FRAGS * 32; i += blockDim.x) s_w1[i] = wt.w1[i];
  for (int i = threadIdx.x; i < PE_FRAGS * 32; i += blockDim.x) s_pe[i] = wt.pe[i];
  for (int i = threadIdx.x; i < L23_FRAGS * 32; i += blockDim.x) s_w23[i] = wt.w23[i];
  for (int i = threadIdx.x; i < 144; i += blockDim.x) s_bias[i] = wt.bias[i];
  __syncthreads();

  const Grid grids[2] = {g0, g1};
  const int lane = threadIdx.x & 31, gq = lane >> 2, tq = lane & 3;
  const int warps = gridDim.x * (blockDim.x >> 5);
  const float two_pi = 6.283185307f;

  for (int base = (blockIdx.x * (blockDim.x >> 5) + (threadIdx.x >> 5)) * 16; base < n_pix; base += warps * 16) {
    Taps T[2];
#pragma unroll
    for (int h = 0; h < 2; ++h) {
      int p = base + gq + 8 * h;
      float2 q = p < n_pix ? uv[pix(R, off, p)] : make_float2(0.f, 0.f);
      T[h] = make_taps(grids, q.x, q.y, W, H, pcg(uint32_t(p) * 2654435761u ^ frame));
    }
    uint32_t ape[4];
#pragma unroll
    for (int h = 0; h < 2; ++h) {
      float px = T[h].u * g0.w * two_pi, py = T[h].v * g0.h * two_pi;
      float f = (tq < 2) ? 1.f : 2.f;
      float e0, e1;
      if ((tq & 1) == 0) { e0 = __sinf(px * f); e1 = __sinf(py * f); }
      else               { e0 = __cosf(px * f); e1 = __cosf(py * f); }
      ape[h] = h2u(__floats2half2_rn(e0, e1));
      ape[h + 2] = tq < 2 ? h2u(__floats2half2_rn(T[h].f[tq][0], T[h].f[tq][1])) : 0u;
    }

    float acc1[N1][4];
#pragma unroll
    for (int n = 0; n < N1; ++n) {
      float b0 = s_bias[n * 8 + tq * 2], b1 = s_bias[n * 8 + tq * 2 + 1];
      acc1[n][0] = b0; acc1[n][1] = b1; acc1[n][2] = b0; acc1[n][3] = b1;
    }
#pragma unroll
    for (int kt = 0; kt < 8; ++kt) {
      const int k = kt >> 2, j = kt & 3;
      uint32_t a[4];
#pragma unroll
      for (int h = 0; h < 2; ++h) {
        float w = 1.f;
        if (bilerp) {
          const float fx = T[h].f[k][0], fy = T[h].f[k][1], gx = __fsub_rn(1.f, fx), gy = __fsub_rn(1.f, fy);
          w = __fmul_rn((j & 1) ? fx : gx, (j & 2) ? fy : gy);
        }
        const int t = T[h].t[k][j];
        a[h] = load_pair<FMT>(grids[k], t, tq * 2, w);
        a[h + 2] = load_pair<FMT>(grids[k], t, tq * 2 + 8, w);
      }
#pragma unroll
      for (int n = 0; n < N1; ++n) mma16816(acc1[n], a, s_w1[(kt * N1 + n) * 32 + lane]);
    }
#pragma unroll
    for (int n = 0; n < N1; ++n) mma16816(acc1[n], ape, s_pe[n * 32 + lane]);

    float acc2[N2][4], acc3[N3][4];
    uint32_t a2[K2][4], a3[K3][4];
    to_next<N1>(acc1, a2);
    layer<K2, N2>(a2, s_w23, s_bias + 64, acc2, lane);
    to_next<N2>(acc2, a3);
    layer<K3, N3>(a3, s_w23 + K2 * N2 * 32, s_bias + 128, acc3, lane);
#pragma unroll
    for (int n = 0; n < N3; ++n)
#pragma unroll
      for (int i = 0; i < 4; ++i) {
        int row = gq + (i >> 1) * 8, col = n * 8 + tq * 2 + (i & 1);
        int p = base + row;
        if (p < n_pix && col < OUT_CH) {
          float v = acc3[n][i];
          if (R.clamp) v = fminf(fmaxf(v, 0.f), 1.f);
          out[pix(R, off, p) * OUT_CH + col] = v;
        }
      }
  }
}

Grid make_grid(const torch::Tensor& codes, const torch::Tensor& scales, const torch::Tensor& ch, int64_t w, int64_t h) {
  TORCH_CHECK(codes.is_cuda() && codes.dtype() == torch::kUInt8, "codes: cuda uint8");
  TORCH_CHECK(reinterpret_cast<uintptr_t>(codes.data_ptr()) % 4 == 0, "codes must be 4-byte aligned");
  return Grid{codes.data_ptr<uint8_t>(), scales.data_ptr<uint8_t>(), ch.data_ptr<float>(), int(w), int(h)};
}

}  // namespace

namespace {

void launch(int64_t fmt, torch::Tensor c0, torch::Tensor s0, torch::Tensor ch0, int64_t w0, int64_t h0,
            torch::Tensor c1, torch::Tensor s1, torch::Tensor ch1, int64_t w1, int64_t h1, int64_t W, int64_t H,
            torch::Tensor uv, int64_t frame, torch::Tensor w1f, torch::Tensor pe, torch::Tensor w23,
            torch::Tensor bias, bool bilerp, int64_t blocks, int n, float* o, Range R) {
  TORCH_CHECK(uv.is_cuda() && uv.dtype() == torch::kFloat32 && uv.dim() == 2 && uv.size(1) == 2, "uv: [N, 2] float32");
  TORCH_CHECK(w1f.numel() * w1f.element_size() == W1_FRAGS * 32 * 8 && pe.numel() * pe.element_size() == PE_FRAGS * 32 * 8 &&
              w23.numel() * w23.element_size() == L23_FRAGS * 32 * 8 && bias.numel() == 144, "weights: wrong size");
  Weights wt{reinterpret_cast<const uint2*>(w1f.data_ptr()), reinterpret_cast<const uint2*>(pe.data_ptr()),
             reinterpret_cast<const uint2*>(w23.data_ptr()), bias.data_ptr<float>()};
  Grid a = make_grid(c0, s0, ch0, w0, h0), b = make_grid(c1, s1, ch1, w1, h1);
  auto q = reinterpret_cast<const float2*>(uv.data_ptr<float>());
  const int bl = int(blocks), bi = int(bilerp);
  auto st = at::cuda::getCurrentCUDAStream();
  switch (fmt) {
#define CASE(F) case F: decode_fmt<F><<<bl, 256, 0, st>>>(a, b, int(W), int(H), q, n, uint32_t(frame), wt, bi, o, R); break;
    CASE(FMT_F16) CASE(FMT_MXINT8) CASE(FMT_MXFP8) CASE(FMT_MXFP6) CASE(FMT_MXFP4) CASE(FMT_INT8) CASE(FMT_INT4)
#undef CASE
    default: TORCH_CHECK(false, "unknown format");
  }
  C10_CUDA_KERNEL_LAUNCH_CHECK();
}

}  // namespace

torch::Tensor decode(int64_t fmt, torch::Tensor c0, torch::Tensor s0, torch::Tensor ch0, int64_t w0, int64_t h0,
                     torch::Tensor c1, torch::Tensor s1, torch::Tensor ch1, int64_t w1, int64_t h1, int64_t W, int64_t H,
                     torch::Tensor uv, int64_t frame, torch::Tensor w1f, torch::Tensor pe, torch::Tensor w23,
                     torch::Tensor bias, bool bilerp, int64_t blocks) {
  TORCH_CHECK(uv.is_cuda() && uv.dtype() == torch::kFloat32 && uv.dim() == 2 && uv.size(1) == 2, "uv: [N, 2] float32");
  const int n = int(uv.size(0));
  auto out = torch::empty({n, OUT_CH}, uv.options());
  launch(fmt, c0, s0, ch0, w0, h0, c1, s1, ch1, w1, h1, W, H, uv, frame, w1f, pe, w23, bias, bilerp, blocks, n, out.data_ptr<float>(),
         Range{nullptr, nullptr, nullptr, 0u, 0});
  return out;
}

// Real-time path: decode the pixels idx[rng[0] : rng[0] + rng[1]] of uv into the same rows of out (no host sync),
// kernel frame = frame_t[0] ^ frame_xor.
void decode_range(int64_t fmt, torch::Tensor c0, torch::Tensor s0, torch::Tensor ch0, int64_t w0, int64_t h0,
                  torch::Tensor c1, torch::Tensor s1, torch::Tensor ch1, int64_t w1, int64_t h1, int64_t W, int64_t H,
                  torch::Tensor uv, torch::Tensor idx, torch::Tensor rng, torch::Tensor frame_t, int64_t frame_xor,
                  torch::Tensor out, bool clamp, torch::Tensor w1f, torch::Tensor pe, torch::Tensor w23,
                  torch::Tensor bias, bool bilerp, int64_t blocks) {
  TORCH_CHECK(uv.is_cuda() && uv.dtype() == torch::kFloat32 && uv.dim() == 2 && uv.size(1) == 2 && uv.is_contiguous(), "uv: [N, 2] float32");
  TORCH_CHECK(idx.is_cuda() && idx.dtype() == torch::kInt32 && idx.is_contiguous() && idx.numel() == uv.size(0), "idx: int32 [N]");
  TORCH_CHECK(rng.is_cuda() && rng.dtype() == torch::kInt32 && rng.numel() >= 2 && rng.is_contiguous(), "rng: int32 [2]");
  TORCH_CHECK(frame_t.is_cuda() && frame_t.dtype() == torch::kInt32 && frame_t.numel() >= 1, "frame_t: int32 [1]");
  TORCH_CHECK(out.is_cuda() && out.dtype() == torch::kFloat32 && out.is_contiguous() && out.numel() == uv.size(0) * OUT_CH, "out: float32 [N, 9]");
  launch(fmt, c0, s0, ch0, w0, h0, c1, s1, ch1, w1, h1, W, H, uv, 0, w1f, pe, w23, bias, bilerp, blocks, int(uv.size(0)),
         out.data_ptr<float>(), Range{idx.data_ptr<int>(), rng.data_ptr<int>(), frame_t.data_ptr<int>(), uint32_t(frame_xor & 0xffffffff), int(clamp)});
}

PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {
  m.def("decode", &decode, "neural texture decode, any latent format (unpack path)");
  m.def("decode_range", &decode_range, "decode of one device-side range of a sorted pixel list, written in place (no host sync)");
}
