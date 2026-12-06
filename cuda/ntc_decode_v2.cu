// Neural texture decoder, v2: 4-neighbour (concat4) model, NVFP4 latents.
//
// Layer 1 has two interchangeable paths (template FP4):
//   FP4 = true  "FP4-direct": per grid, the 4 neighbouring latent texels
//               (4 x 16 channels = K 64, each texel one NVFP4 block) go into
//               mma.m16n8k64.kind::mxf4nvf4.block_scale.scale_vec::4X as the
//               stored E2M1 codes and UE4M3 scales; the weights are NVFP4 too.
//               The four neighbouring latent texels are the four scale blocks
//               of one FP4 MMA.
//   FP4 = false "FP16-unpack": the same values dequantized to FP16 and
//               multiplied with mma.m16n8k16 (8 K-tiles for the latents).
// Positional encoding + fractional positions (12 values, one K-16 tile) and
// layers 2-3 use FP16 MMA in both paths.
//
// Filtering is in output space: each pixel picks one full-resolution texel
// per frame (STF, probability = bilinear weight) and decodes its center.
//
// Register layouts (verified by cuda/probe/mma_nvfp4_layout.cu), lane =
// 4 * gq + tq:
//   A (16 x 64 E2M1): a0 row gq, cols tq*8..+7; a1 row gq+8; a2/a3 cols +32
//   B (64 x 8 E2M1):  b0 k = tq*8..+7, col gq;  b1 k + 32
//   scale A: row r's 4 UE4M3 bytes (one per 16 K) in lane 4*(r%8) + r/8
//   scale B: column gq's 4 bytes in every lane of quad gq
// With 16 channels per texel, cols tq*8..+7 are 8 consecutive channels of
// texel tq/2: one aligned 32-bit load of packed codes.

#include <ATen/cuda/CUDAContext.h>
#include <c10/cuda/CUDAException.h>
#include <cuda_fp16.h>
#include <cuda_fp8.h>
#include <torch/extension.h>

#include <cstdint>

namespace {

constexpr int OUT_CH = 9;
constexpr int N1 = 8;                                   // 64 hidden / 8
constexpr int K2 = 4, N2 = 8, K3 = 4, N3 = 2;           // layers 2-3 as in v1
constexpr int L23_FRAGS = K2 * N2 + K3 * N3;            // uint2 per lane
constexpr int W1_FP16_FRAGS = 8 * N1;                   // 8 latent K-tiles x 8 N-tiles
constexpr int PE_FRAGS = N1;                            // 1 K-tile x 8 N-tiles

struct Grid {
  const uint8_t* codes;   // [h*w*8], two E2M1 codes per byte, low nibble first
  const uint8_t* scales;  // [h*w] UE4M3, one per texel
  float gscale;
  int w, h;
};

struct Weights {
  const uint2* w1_fp4;      // [2 grids][8 n][32 lanes] B registers (FP4 path)
  const uint32_t* w1_sf;    // [2][8][32] B scale registers (FP4 path)
  const uint2* w1_fp16;     // [8 k][8 n][32] FP16 B fragments (unpack path)
  const uint2* w1_pe;       // [8 n][32] FP16 B fragments for PE + fractions
  const uint2* w23;         // layers 2-3, as v1
  const float* bias;        // [64 + 64 + 16]
  const float* k;           // FP4 paths: per-tensor scale per (grid, term), in MMA order
  int bilerp;               // 1: bilerp4 model, each texel's block scale x its bilinear weight (E4M3)
  // INT8 decoder (layers 2-3 as m16n8k32 s8 MMAs): int8 B fragments [layer 2: 2 k x 8 n][layer 3: 2 k x 2 n][32],
  // per-column output scale (activation scale x weight scale) [64 + 16], activation scales of the two inputs
  const uint2* w23_i8;
  const float* i8_cs;
  float inv1, inv2;  // 1 / activation scale of the inputs of layers 2 and 3 (fp32, same value as the model)
};
constexpr int I8_FRAGS = 2 * N2 + 2 * N3;

// decode_range (real-time path, no host sync): the launch decodes pixels [off, off + cnt) of a sorted pixel list, with
// off, cnt and the frame read from device memory; pixel p of the range reads uv[idx[off + p]] and writes
// out[idx[off + p]], and is seeded with p, exactly as a plain launch on the gathered uv[idx[off:off + cnt]].
struct Range {
  const int* idx;      // nullptr: plain launch (uv / out / footprint indexed by p)
  const int* rng;      // [2] off, cnt
  const int* frame;    // [1] frame; the kernel frame is frame[0] ^ frame_xor
  uint32_t frame_xor;
  int clamp;           // clamp the outputs to [0, 1]
};
__device__ __forceinline__ int pix(const Range& R, int off, int p) { return R.idx ? R.idx[off + p] : p; }

// layer-1 modes
constexpr int MODE_F16 = 0;   // FP16-unpack
constexpr int MODE_F4 = 1;    // FP4-direct, NVFP4 weights (one term)
constexpr int MODE_F4X2 = 2;  // FP4-direct, two-term NVFP4 weights (W ~ W1 + W2), two MMAs per grid

__device__ __forceinline__ uint32_t pcg(uint32_t v) {
  uint32_t s = v * 747796405u + 2891336453u;
  uint32_t w = ((s >> ((s >> 28u) + 4u)) ^ s) * 277803737u;
  return (w >> 22u) ^ w;
}
__device__ __forceinline__ float uniform(uint32_t seed) { return (pcg(seed) >> 8) * (1.0f / 16777216.0f); }

__device__ __forceinline__ float e2m1(uint32_t code) {
  const float lut[8] = {0.f, 0.5f, 1.f, 1.5f, 2.f, 3.f, 4.f, 6.f};
  float m = lut[code & 7u];
  return (code & 8u) ? -m : m;
}

__device__ __forceinline__ int wrap(int i, int n) { return ((i % n) + n) % n; }

// position x in texel units (x = u * res - 0.5): floor and fraction, IEEE-rounded to match PyTorch
__device__ __forceinline__ float texel_coord(float u, int res) { return __fadd_rn(__fmul_rn(u, float(res)), -0.5f); }

struct Taps {
  int t[2][4];      // per grid: (x0,y0), (x1,y0), (x0,y1), (x1,y1)
  float f[2][2];    // per grid: fx, fy
  float u, v;       // decoded texel center
};

__device__ __forceinline__ Taps make_taps(const Grid* g, float u, float v, int W, int H, uint32_t seed, float fw = 0.f) {
  Taps T;
  // output-space STF: one full-resolution texel, chosen with its bilinear weight. Per-pixel filtering for
  // minification: with a footprint fw > 1 texel, the sample point is first jittered uniformly over the
  // footprint (box filter of width fw); averaged over frames this converges to the box-filtered texture.
  float x = texel_coord(u, W), y = texel_coord(v, H);
  if (fw > 1.f) {
    x = __fadd_rn(x, __fmul_rn(__fadd_rn(uniform(seed ^ 0x85ebca6bu), -0.5f), fw));
    y = __fadd_rn(y, __fmul_rn(__fadd_rn(uniform(seed ^ 0xc2b2ae35u), -0.5f), fw));
  }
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
__device__ __forceinline__ uint32_t relu_pack(float a, float b) {
  return h2u(__floats2half2_rn(fmaxf(a, 0.f), fmaxf(b, 0.f)));
}

__device__ __forceinline__ void mma16816(float* d, const uint32_t* a, uint2 b) {
  asm volatile(
      "mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 "
      "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};\n"
      : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3])
      : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b.x), "r"(b.y));
}

__device__ __forceinline__ void mma_nvfp4(float* d, const uint32_t* a, uint2 b, uint32_t sa, uint32_t sb) {
  asm volatile(
      "mma.sync.aligned.m16n8k64.row.col.kind::mxf4nvf4.block_scale.scale_vec::4X.f32.e2m1.e2m1.f32.ue4m3 "
      "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3}, %10, {0, 0}, %11, {0, 0};\n"
      : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3])
      : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b.x), "r"(b.y), "r"(sa), "r"(sb));
}

__device__ __forceinline__ __half2 latent_pair(const Grid& g, int texel, int c) {
  uint8_t byte = g.codes[texel * 8 + (c >> 1)];
  __nv_fp8_e4m3 s8;
  s8.__x = g.scales[texel];
  float s = float(s8) * g.gscale;
  return __floats2half2_rn(e2m1(byte & 0xfu) * s, e2m1(byte >> 4) * s);
}

// Fast unpack for the FP16 baseline: one byte (2 E2M1 codes) -> half2 with the
// hardware conversion, then one half2 multiply by the texel's scale.
__device__ __forceinline__ uint32_t cvt_e2m1x2(uint32_t byte) {
  uint32_t out;
  asm("{\n .reg .b8 t;\n cvt.u8.u32 t, %1;\n cvt.rn.f16x2.e2m1x2 %0, t;\n}\n" : "=r"(out) : "r"(byte));
  return out;
}

__device__ __forceinline__ __half2 texel_scale(const Grid& g, int texel) {
  __nv_fp8_e4m3 s8;
  s8.__x = g.scales[texel];
  return __float2half2_rn(float(s8) * g.gscale);
}

__device__ __forceinline__ void mma_s8(int* d, const uint32_t* a, uint2 b) {
  asm volatile(
      "mma.sync.aligned.m16n8k32.row.col.s32.s8.s8.s32 "
      "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};\n"
      : "+r"(d[0]), "+r"(d[1]), "+r"(d[2]), "+r"(d[3])
      : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b.x), "r"(b.y));
}

// ReLU + quantize 4 activations to [0, 127]: x * (1 / scale), round half to even (as torch.round), and pack
__device__ __forceinline__ uint32_t q4(float a, float b, float c, float d, float inv) {
  auto q = [inv](float x) { return uint32_t(min(127, max(0, __float2int_rn(__fmul_rn(x, inv))))); };
  return q(a) | (q(b) << 8) | (q(c) << 16) | (q(d) << 24);
}

// INT8 A fragments (m16n8k32) straight from the previous layer's accumulators, no shuffles: K tile j
// takes N tiles 4j..4j+3; a0 = row gq of tiles 4j, 4j+1 (2 values each), a2 = tiles 4j+2, 4j+3,
// a1/a3 = row gq + 8. The weights' input order is permuted to match (decoder.py, i8_perm).
template <int NT>
__device__ __forceinline__ void to_i8(const float (*acc)[4], uint32_t (*a)[4], float inv) {
#pragma unroll
  for (int j = 0; j < NT / 4; ++j) {
    a[j][0] = q4(acc[4 * j][0], acc[4 * j][1], acc[4 * j + 1][0], acc[4 * j + 1][1], inv);
    a[j][1] = q4(acc[4 * j][2], acc[4 * j][3], acc[4 * j + 1][2], acc[4 * j + 1][3], inv);
    a[j][2] = q4(acc[4 * j + 2][0], acc[4 * j + 2][1], acc[4 * j + 3][0], acc[4 * j + 3][1], inv);
    a[j][3] = q4(acc[4 * j + 2][2], acc[4 * j + 2][3], acc[4 * j + 3][2], acc[4 * j + 3][3], inv);
  }
}

template <int K, int N>
__device__ __forceinline__ void layer_i8(const uint32_t (*a)[4], const uint2* wfrag, const float* cs, const float* bias,
                                         float (*acc)[4], int lane) {
  const int tq = lane & 3;
#pragma unroll
  for (int n = 0; n < N; ++n) {
    int d[4] = {0, 0, 0, 0};
#pragma unroll
    for (int k = 0; k < K; ++k) mma_s8(d, a[k], wfrag[(k * N + n) * 32 + lane]);
    const int c0 = n * 8 + tq * 2, c1 = c0 + 1;
    acc[n][0] = float(d[0]) * cs[c0] + bias[c0]; acc[n][1] = float(d[1]) * cs[c1] + bias[c1];
    acc[n][2] = float(d[2]) * cs[c0] + bias[c0]; acc[n][3] = float(d[3]) * cs[c1] + bias[c1];
  }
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
__device__ __forceinline__ void layer(const uint32_t (*a)[4], const uint2* wfrag, const float* bias, float (*acc)[4],
                                      int lane) {
  const int tq = lane & 3;
#pragma unroll
  for (int n = 0; n < N; ++n) {
    float b0 = bias[n * 8 + tq * 2], b1 = bias[n * 8 + tq * 2 + 1];
    acc[n][0] = b0; acc[n][1] = b1; acc[n][2] = b0; acc[n][3] = b1;
#pragma unroll
    for (int k = 0; k < K; ++k) mma16816(acc[n], a[k], wfrag[(k * N + n) * 32 + lane]);
  }
}

#ifndef MIN_BLOCKS
#define MIN_BLOCKS 1  // blocks per SM the compiler must fit (caps registers; set with -DMIN_BLOCKS=n)
#endif
#ifndef PREFETCH
#define PREFETCH 0    // 1: load the next tile's latents while the current tile's MMAs run
#endif

// Everything one 16-pixel tile needs from global memory, loaded the same way in
// every mode: per grid, the FP4 A registers (lane: texel tq/2 and 2 + tq/2,
// channels (tq&1)*8..+7, rows gq and gq + 8), plus scales and the PE tile.
struct Fetch {
  uint32_t a[2][4];
  uint32_t s[2][2];  // FP4: s[k][0] = UE4M3 scale register; FP16: s[k][h] = scales of texels tq/2, 2+tq/2 (row h)
  uint32_t ape[4];
};

// bilerp4: texel j's scale byte times its bilinear weight, rounded to E4M3 (same ops as model.weight_taps)
__device__ __forceinline__ uint32_t weighted_scale(uint8_t byte, const float* f, int j, bool bilerp) {
  if (!bilerp) return byte;
  const float fx = f[0], fy = f[1], gx = __fsub_rn(1.f, fx), gy = __fsub_rn(1.f, fy);
  const float w = __fmul_rn((j & 1) ? fx : gx, (j & 2) ? fy : gy);
  __nv_fp8_e4m3 s8;
  s8.__x = byte;
  return __nv_cvt_float_to_fp8(__fmul_rn(float(s8), w), __NV_SATFINITE, __NV_E4M3);
}

template <int MODE>
__device__ __forceinline__ Fetch fetch(const Grid* grids, int base, int n_pix, int W, int H, uint32_t frame,
                                       const float2* __restrict__ uv, int lane, bool bilerp, const float* __restrict__ fp,
                                       const Range& R, int off) {
  const int gq = lane >> 2, tq = lane & 3;
  const float two_pi = 6.283185307f;
  Fetch F;
  Taps T[2];  // rows gq and gq + 8
#pragma unroll
  for (int h = 0; h < 2; ++h) {
    int p = base + gq + 8 * h;
    const int s = p < n_pix ? pix(R, off, p) : 0;
    float2 q = p < n_pix ? uv[s] : make_float2(0.f, 0.f);
    T[h] = make_taps(grids, q.x, q.y, W, H, pcg(uint32_t(p) * 2654435761u ^ frame), (fp && p < n_pix) ? fp[s] : 0.f);
  }
#pragma unroll
  for (int k = 0; k < 2; ++k) {
    const Grid& g = grids[k];
    const uint32_t* codes32 = reinterpret_cast<const uint32_t*>(g.codes);
    F.a[k][0] = codes32[T[0].t[k][tq >> 1] * 2 + (tq & 1)];
    F.a[k][1] = codes32[T[1].t[k][tq >> 1] * 2 + (tq & 1)];
    F.a[k][2] = codes32[T[0].t[k][2 + (tq >> 1)] * 2 + (tq & 1)];
    F.a[k][3] = codes32[T[1].t[k][2 + (tq >> 1)] * 2 + (tq & 1)];
    if constexpr (MODE == MODE_F16) {
#pragma unroll
      for (int h = 0; h < 2; ++h)
        F.s[k][h] = weighted_scale(g.scales[T[h].t[k][tq >> 1]], T[h].f[k], tq >> 1, bilerp) |
                    (weighted_scale(g.scales[T[h].t[k][2 + (tq >> 1)]], T[h].f[k], 2 + (tq >> 1), bilerp) << 8);
    } else {
      uint32_t sa = 0;
      if (tq < 2) {  // lane 4*gq + 0 holds row gq, lane 4*gq + 1 holds row gq + 8
#pragma unroll
        for (int j = 0; j < 4; ++j) sa |= weighted_scale(g.scales[T[tq].t[k][j]], T[tq].f[k], j, bilerp) << (8 * j);
      }
      F.s[k][0] = sa;
      F.s[k][1] = 0;
    }
  }
  // PE + fractions tile (K 16): cols 0-7 PE [sin x, sin y, cos x, cos y] x freq 1, 2;
  // cols 8-11 fractions fx0, fy0, fx1, fy1; cols 12-15 zero
#pragma unroll
  for (int h = 0; h < 2; ++h) {
    float px = T[h].u * grids[0].w * two_pi, py = T[h].v * grids[0].h * two_pi;
    float f = (tq < 2) ? 1.f : 2.f;
    float e0, e1;
    if ((tq & 1) == 0) { e0 = __sinf(px * f); e1 = __sinf(py * f); }
    else               { e0 = __cosf(px * f); e1 = __cosf(py * f); }
    F.ape[h] = h2u(__floats2half2_rn(e0, e1));
    F.ape[h + 2] = tq < 2 ? h2u(__floats2half2_rn(T[h].f[tq][0], T[h].f[tq][1])) : 0u;
  }
  return F;
}

__device__ __forceinline__ __half2 scale_h2(uint32_t byte, float gscale) {
  __nv_fp8_e4m3 s8;
  s8.__x = uint8_t(byte);
  return __float2half2_rn(float(s8) * gscale);
}

template <int MODE, bool I8>
__device__ __forceinline__ void compute(const Fetch& F, const Grid* grids, int base, int n_pix, const Weights& wt,
                                        const uint2* s_w1, const uint32_t* s_sf, const uint2* s_pe,
                                        const uint2* s_w23, const float* s_bias, const float* s_cs, float* __restrict__ out,
                                        int lane, const Range& R, int off) {
  constexpr int TERMS = MODE == MODE_F4X2 ? 2 : 1;
  const int gq = lane >> 2, tq = lane & 3;
  float acc1[N1][4];
  if constexpr (MODE != MODE_F16) {
    // ---- FP4-direct: per grid, per weight term, one m16n8k64 per 8 neurons.
    // MMA m = k * TERMS + t has per-tensor scale wt.k[m]; the first starts from zero,
    // each next one continues from the running sum rescaled by k[m-1] / k[m]
#pragma unroll
    for (int k = 0; k < 2; ++k)
#pragma unroll
      for (int t = 0; t < TERMS; ++t) {
        const int m = k * TERMS + t;
        const float carry = (m == 0) ? 0.f : wt.k[m - 1] / wt.k[m];
#pragma unroll
        for (int n = 0; n < N1; ++n) {
#pragma unroll
          for (int i = 0; i < 4; ++i) acc1[n][i] = (m == 0) ? 0.f : acc1[n][i] * carry;
          const int f = m * N1 + n;
          mma_nvfp4(acc1[n], F.a[k], s_w1[f * 32 + lane], F.s[k][0], s_sf[f * 8 + gq]);
        }
      }
    const float klast = wt.k[2 * TERMS - 1];
#pragma unroll
    for (int n = 0; n < N1; ++n) {
      float b0 = s_bias[n * 8 + tq * 2], b1 = s_bias[n * 8 + tq * 2 + 1];
      acc1[n][0] = acc1[n][0] * klast + b0; acc1[n][1] = acc1[n][1] * klast + b1;
      acc1[n][2] = acc1[n][2] * klast + b0; acc1[n][3] = acc1[n][3] * klast + b1;
      mma16816(acc1[n], F.ape, s_pe[n * 32 + lane]);
    }
  } else {
    // ---- FP16-unpack of the same registers: 4 K-16 tiles per grid. Tile j takes
    // byte (j&1)*2 (k tq*2, +1) and (j&1)*2 + 1 (k tq*2 + 8, +9) of register a0/a1
    // (j < 2) or a2/a3 (j >= 2); the weight fragments are permuted to match (decoder.py).
#pragma unroll
    for (int n = 0; n < N1; ++n) {
      float b0 = s_bias[n * 8 + tq * 2], b1 = s_bias[n * 8 + tq * 2 + 1];
      acc1[n][0] = b0; acc1[n][1] = b1; acc1[n][2] = b0; acc1[n][3] = b1;
    }
#pragma unroll
    for (int k = 0; k < 2; ++k) {
      __half2 sc[2][2];  // [row h][texel tq/2 or 2 + tq/2]
#pragma unroll
      for (int h = 0; h < 2; ++h) {
        sc[h][0] = scale_h2(F.s[k][h] & 0xffu, grids[k].gscale);
        sc[h][1] = scale_h2(F.s[k][h] >> 8, grids[k].gscale);
      }
#pragma unroll
      for (int j = 0; j < 4; ++j) {
        uint32_t a[4];
#pragma unroll
        for (int h = 0; h < 2; ++h) {
          uint32_t word = F.a[k][h + (j >= 2 ? 2 : 0)];
          uint32_t lo = cvt_e2m1x2((word >> (16 * (j & 1))) & 0xffu);
          uint32_t hi = cvt_e2m1x2((word >> (16 * (j & 1) + 8)) & 0xffu);
          a[h] = h2u(__hmul2(*reinterpret_cast<__half2*>(&lo), sc[h][j >> 1]));
          a[h + 2] = h2u(__hmul2(*reinterpret_cast<__half2*>(&hi), sc[h][j >> 1]));
        }
#pragma unroll
        for (int n = 0; n < N1; ++n) mma16816(acc1[n], a, s_w1[((k * 4 + j) * N1 + n) * 32 + lane]);
      }
    }
#pragma unroll
    for (int n = 0; n < N1; ++n) mma16816(acc1[n], F.ape, s_pe[n * 32 + lane]);
  }

  float acc2[N2][4], acc3[N3][4];
  if constexpr (I8) {
    uint32_t a2[2][4], a3[2][4];
    to_i8<N1>(acc1, a2, wt.inv1);
    layer_i8<2, N2>(a2, s_w23, s_cs, s_bias + 64, acc2, lane);
    to_i8<N2>(acc2, a3, wt.inv2);
    layer_i8<2, N3>(a3, s_w23 + 2 * N2 * 32, s_cs + 64, s_bias + 128, acc3, lane);
  } else {
    uint32_t a2[K2][4], a3[K3][4];
    to_next<N1>(acc1, a2);
    layer<K2, N2>(a2, s_w23, s_bias + 64, acc2, lane);
    to_next<N2>(acc2, a3);
    layer<K3, N3>(a3, s_w23 + K2 * N2 * 32, s_bias + 128, acc3, lane);
  }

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

template <int MODE, bool I8>
__global__ void __launch_bounds__(256, MIN_BLOCKS) decode_v2(Grid g0, Grid g1, int W, int H, const float2* __restrict__ uv, int n_pix,
                                                 uint32_t frame, Weights wt, float* __restrict__ out,
                                                 const float* __restrict__ fp, Range R) {
  int off = 0;
  if (R.rng) {
    off = R.rng[0];
    n_pix = R.rng[1];
    frame = uint32_t(R.frame[0]) ^ R.frame_xor;
  }
  if (int(blockIdx.x * (blockDim.x >> 5)) * 16 >= n_pix) return;  // no pixel for this block: skip the weight load
  constexpr bool FP4 = MODE != MODE_F16;
  constexpr int TERMS = MODE == MODE_F4X2 ? 2 : 1;
  constexpr int W1_WORDS = FP4 ? (TERMS * 2 * N1 * 32) : (W1_FP16_FRAGS * 32);
  // B scales: all 4 lanes of a quad hold the same word, so keep one per quad (8 per MMA), not 32
  constexpr int SF_WORDS = FP4 ? TERMS * 2 * N1 * 8 : 1;
  __shared__ uint2 s_w1[W1_WORDS];
  __shared__ uint32_t s_sf[SF_WORDS];
  __shared__ uint2 s_pe[PE_FRAGS * 32];
  __shared__ uint2 s_w23[(I8 ? I8_FRAGS : L23_FRAGS) * 32];
  __shared__ float s_bias[144];
  __shared__ float s_cs[I8 ? 80 : 1];
  for (int i = threadIdx.x; i < W1_WORDS; i += blockDim.x) s_w1[i] = FP4 ? wt.w1_fp4[i] : wt.w1_fp16[i];
  if (FP4)
    for (int i = threadIdx.x; i < SF_WORDS; i += blockDim.x) s_sf[i] = wt.w1_sf[(i >> 3) * 32 + (i & 7) * 4];
  for (int i = threadIdx.x; i < PE_FRAGS * 32; i += blockDim.x) s_pe[i] = wt.w1_pe[i];
  for (int i = threadIdx.x; i < (I8 ? I8_FRAGS : L23_FRAGS) * 32; i += blockDim.x) s_w23[i] = I8 ? wt.w23_i8[i] : wt.w23[i];
  if (I8)
    for (int i = threadIdx.x; i < 80; i += blockDim.x) s_cs[i] = wt.i8_cs[i];
  for (int i = threadIdx.x; i < 144; i += blockDim.x) s_bias[i] = wt.bias[i];
  __syncthreads();

  const Grid grids[2] = {g0, g1};
  const int lane = threadIdx.x & 31;
  const int stride = gridDim.x * (blockDim.x >> 5) * 16;
  int base = (blockIdx.x * (blockDim.x >> 5) + (threadIdx.x >> 5)) * 16;
  if (base >= n_pix) return;
#if PREFETCH
  Fetch cur = fetch<MODE>(grids, base, n_pix, W, H, frame, uv, lane, wt.bilerp, fp, R, off);
  for (; base < n_pix; base += stride) {
    Fetch nxt;
    if (base + stride < n_pix) nxt = fetch<MODE>(grids, base + stride, n_pix, W, H, frame, uv, lane, wt.bilerp, fp, R, off);  // warp-uniform
    compute<MODE, I8>(cur, grids, base, n_pix, wt, s_w1, s_sf, s_pe, s_w23, s_bias, s_cs, out, lane, R, off);
    cur = nxt;
  }
#else
  for (; base < n_pix; base += stride)
    compute<MODE, I8>(fetch<MODE>(grids, base, n_pix, W, H, frame, uv, lane, wt.bilerp, fp, R, off), grids, base, n_pix, wt, s_w1, s_sf,
                      s_pe, s_w23, s_bias, s_cs, out, lane, R, off);
#endif
}

Grid make_grid(const torch::Tensor& codes, const torch::Tensor& scales, double gscale, int64_t w, int64_t h) {
  TORCH_CHECK(codes.is_cuda() && codes.dtype() == torch::kUInt8 && codes.numel() == w * h * 8, "bad codes");
  TORCH_CHECK(scales.is_cuda() && scales.dtype() == torch::kUInt8 && scales.numel() == w * h, "bad scales");
  TORCH_CHECK(reinterpret_cast<uintptr_t>(codes.data_ptr()) % 4 == 0, "codes must be 4-byte aligned");
  return Grid{codes.data_ptr<uint8_t>(), scales.data_ptr<uint8_t>(), float(gscale), int(w), int(h)};
}

template <typename T>
const T* ptr(const torch::Tensor& t, int64_t bytes, const char* name) {
  TORCH_CHECK(t.is_cuda() && t.numel() * t.element_size() == bytes, name, ": wrong size");
  return reinterpret_cast<const T*>(t.data_ptr());
}

}  // namespace

namespace {

void launch(torch::Tensor codes0, torch::Tensor scales0, double gscale0, int64_t w0, int64_t h0,
            torch::Tensor codes1, torch::Tensor scales1, double gscale1, int64_t w1, int64_t h1,
            int64_t W, int64_t H, torch::Tensor uv, int64_t frame, torch::Tensor w1_fp4, torch::Tensor w1_sf,
            torch::Tensor w1_fp16, torch::Tensor w1_pe, torch::Tensor w23,
            torch::Tensor bias, torch::Tensor k, int64_t mode, int64_t blocks, bool bilerp,
            torch::Tensor w23_i8, torch::Tensor i8_cs, double sa1, double sa2, bool int8, const float* fp, int n, float* o,
            Range R) {
  const int terms = int(w1_fp4.numel() * w1_fp4.element_size() / (2 * N1 * 32 * 8));  // weight terms packed
  TORCH_CHECK(terms == 1 || terms == 2, "w1_fp4: 1 or 2 terms");
  TORCH_CHECK(mode != MODE_F4 || terms == 1, "mode fp4 needs 1-term weights");
  TORCH_CHECK(mode != MODE_F4X2 || terms == 2, "mode fp4x2 needs 2-term weights");
  TORCH_CHECK(k.is_cuda() && k.dtype() == torch::kFloat32 && k.numel() >= 2 * terms, "k: float32 [2 * terms]");
  TORCH_CHECK(uv.is_cuda() && uv.dtype() == torch::kFloat32 && uv.dim() == 2 && uv.size(1) == 2, "uv: [N, 2] float32");
  Weights wt{ptr<uint2>(w1_fp4, terms * 2 * N1 * 32 * 8, "w1_fp4"), ptr<uint32_t>(w1_sf, terms * 2 * N1 * 32 * 4, "w1_sf"),
             ptr<uint2>(w1_fp16, W1_FP16_FRAGS * 32 * 8, "w1_fp16"), ptr<uint2>(w1_pe, PE_FRAGS * 32 * 8, "w1_pe"),
             ptr<uint2>(w23, L23_FRAGS * 32 * 8, "w23"), ptr<float>(bias, 144 * 4, "bias"),
             k.data_ptr<float>(), int(bilerp),
             int8 ? ptr<uint2>(w23_i8, I8_FRAGS * 32 * 8, "w23_i8") : nullptr, int8 ? ptr<float>(i8_cs, 80 * 4, "i8_cs") : nullptr,
             float(sa1), float(sa2)};
  Grid a = make_grid(codes0, scales0, gscale0, w0, h0), b = make_grid(codes1, scales1, gscale1, w1, h1);
  auto q = reinterpret_cast<const float2*>(uv.data_ptr<float>());
  const int bl = int(blocks);
  auto st = at::cuda::getCurrentCUDAStream();
#define LAUNCH(M) (int8 ? decode_v2<M, true><<<bl, 256, 0, st>>>(a, b, int(W), int(H), q, n, uint32_t(frame), wt, o, fp, R) \
                        : decode_v2<M, false><<<bl, 256, 0, st>>>(a, b, int(W), int(H), q, n, uint32_t(frame), wt, o, fp, R))
  switch (mode) {
    case MODE_F16: LAUNCH(MODE_F16); break;
    case MODE_F4: LAUNCH(MODE_F4); break;
    case MODE_F4X2: LAUNCH(MODE_F4X2); break;
    default: TORCH_CHECK(false, "mode: 0 fp16-unpack, 1 fp4, 2 fp4x2");
  }
#undef LAUNCH
  C10_CUDA_KERNEL_LAUNCH_CHECK();
}

}  // namespace

torch::Tensor decode(torch::Tensor codes0, torch::Tensor scales0, double gscale0, int64_t w0, int64_t h0,
                     torch::Tensor codes1, torch::Tensor scales1, double gscale1, int64_t w1, int64_t h1,
                     int64_t W, int64_t H, torch::Tensor uv, int64_t frame, torch::Tensor w1_fp4, torch::Tensor w1_sf,
                     torch::Tensor w1_fp16, torch::Tensor w1_pe, torch::Tensor w23,
                     torch::Tensor bias, torch::Tensor k, int64_t mode, int64_t blocks, bool bilerp,
                     torch::Tensor w23_i8, torch::Tensor i8_cs, double sa1, double sa2, bool int8, torch::Tensor footprint) {
  // footprint: per-pixel filter width in full-resolution texels (float32 [N]), or an empty tensor (magnification only)
  const float* fp = nullptr;
  if (footprint.numel() > 0) {
    TORCH_CHECK(footprint.is_cuda() && footprint.dtype() == torch::kFloat32 && footprint.numel() == uv.size(0), "footprint: float32 [N]");
    fp = footprint.data_ptr<float>();
  }
  TORCH_CHECK(uv.is_cuda() && uv.dtype() == torch::kFloat32 && uv.dim() == 2 && uv.size(1) == 2, "uv: [N, 2] float32");
  const int n = int(uv.size(0));
  auto out = torch::empty({n, OUT_CH}, uv.options());
  launch(codes0, scales0, gscale0, w0, h0, codes1, scales1, gscale1, w1, h1, W, H, uv, frame, w1_fp4, w1_sf, w1_fp16, w1_pe, w23,
         bias, k, mode, blocks, bilerp, w23_i8, i8_cs, sa1, sa2, int8, fp, n, out.data_ptr<float>(), Range{nullptr, nullptr, nullptr, 0u, 0});
  return out;
}

// Real-time path: decode the pixels idx[rng[0] : rng[0] + rng[1]] of uv into the same rows of out (no host sync),
// kernel frame = frame_t[0] ^ frame_xor.
void decode_range(torch::Tensor codes0, torch::Tensor scales0, double gscale0, int64_t w0, int64_t h0,
                  torch::Tensor codes1, torch::Tensor scales1, double gscale1, int64_t w1, int64_t h1,
                  int64_t W, int64_t H, torch::Tensor uv, torch::Tensor idx, torch::Tensor rng, torch::Tensor frame_t,
                  int64_t frame_xor, torch::Tensor out, bool clamp, torch::Tensor w1_fp4, torch::Tensor w1_sf,
                  torch::Tensor w1_fp16, torch::Tensor w1_pe, torch::Tensor w23,
                  torch::Tensor bias, torch::Tensor k, int64_t mode, int64_t blocks, bool bilerp,
                  torch::Tensor w23_i8, torch::Tensor i8_cs, double sa1, double sa2, bool int8) {
  TORCH_CHECK(uv.is_cuda() && uv.dtype() == torch::kFloat32 && uv.dim() == 2 && uv.size(1) == 2 && uv.is_contiguous(), "uv: [N, 2] float32");
  TORCH_CHECK(idx.is_cuda() && idx.dtype() == torch::kInt32 && idx.is_contiguous() && idx.numel() == uv.size(0), "idx: int32 [N]");
  TORCH_CHECK(rng.is_cuda() && rng.dtype() == torch::kInt32 && rng.numel() >= 2 && rng.is_contiguous(), "rng: int32 [2]");
  TORCH_CHECK(frame_t.is_cuda() && frame_t.dtype() == torch::kInt32 && frame_t.numel() >= 1, "frame_t: int32 [1]");
  TORCH_CHECK(out.is_cuda() && out.dtype() == torch::kFloat32 && out.is_contiguous() && out.numel() == uv.size(0) * OUT_CH, "out: float32 [N, 9]");
  launch(codes0, scales0, gscale0, w0, h0, codes1, scales1, gscale1, w1, h1, W, H, uv, 0, w1_fp4, w1_sf, w1_fp16, w1_pe, w23,
         bias, k, mode, blocks, bilerp, w23_i8, i8_cs, sa1, sa2, int8, nullptr, int(uv.size(0)), out.data_ptr<float>(),
         Range{idx.data_ptr<int>(), rng.data_ptr<int>(), frame_t.data_ptr<int>(), uint32_t(frame_xor & 0xffffffff), int(clamp)});
}

PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {
  m.def("decode", &decode, "concat4 NVFP4 neural texture decode (layer-1 mode: 0 FP16-unpack, 1 FP4, 2 FP4 x2)");
  m.def("decode_range", &decode_range, "decode of one device-side range of a sorted pixel list, written in place (no host sync)");
}
