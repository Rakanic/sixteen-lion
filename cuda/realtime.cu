// Real-time renderer helpers: fused kernels that read their pixel range from device memory (no host sync, CUDA-graph
// capturable). Built without fast math and without FMA contraction, so each kernel reproduces the PyTorch ops it
// replaces bit for bit (see python/sixteen/render/realtime.py).

#include <ATen/cuda/CUDAContext.h>
#include <c10/cuda/CUDAException.h>
#include <cuda_fp16.h>
#include <torch/extension.h>

#include <cstdint>

namespace {

__device__ __forceinline__ uint32_t pcg(uint32_t v) {
  uint32_t s = v * 747796405u + 2891336453u;
  uint32_t w = ((s >> ((s >> 28u) + 4u)) ^ s) * 277803737u;
  return (w >> 22u) ^ w;
}

// sixteen.decoder._uniform: (pcg(seed) >> 8) as float32 times 2^-24
__device__ __forceinline__ float uniform(uint32_t seed) { return float(pcg(seed) >> 8) * (1.0f / 16777216.0f); }

__device__ __forceinline__ int64_t pmod(int64_t a, int64_t n) { return ((a % n) + n) % n; }

struct Map {
  const __half* flat;   // [texels, c]
  const int64_t* desc;  // [n_materials, levels, 3] (offset, w, h); only level 0 is used
  int levels, c;
};

// AtlasSource("stf")._map: stf_texels(uv, w, h, seed) at level 0, then flat[offset + t].float()
__device__ __forceinline__ int64_t stf_texel(const Map& m, int mat, float u, float v, uint32_t seed) {
  const int64_t* d = m.desc + int64_t(mat) * m.levels * 3;
  const int64_t w = d[1], h = d[2];
  const float x = __fsub_rn(__fmul_rn(u, float(w)), 0.5f);
  const float y = __fsub_rn(__fmul_rn(v, float(h)), 0.5f);
  const float x0 = floorf(x), y0 = floorf(y);
  const int64_t xi = int64_t(x0) + (uniform(seed) < __fsub_rn(x, x0) ? 1 : 0);
  const int64_t yi = int64_t(y0) + (uniform(seed ^ 0x9E3779B9u) < __fsub_rn(y, y0) ? 1 : 0);
  return d[0] + pmod(yi, h) * w + pmod(xi, w);
}

// The unfitted pixels of DecoderSource's real-time path through AtlasSource("stf"): pixel idx[off + p] for p < cnt
// (or every pixel q < n if idx is null) gets its 9 channels in tex[q] and its alpha in alpha[q]. uv in scene convention
// (v up); the seed is stf_seed(q, frame) (q = screen pixel index).
__global__ void atlas_stf_kernel(const float2* __restrict__ uv, const int64_t* __restrict__ mat, const int* __restrict__ idx,
                                 const int* __restrict__ rng, const int* __restrict__ frame_t, int n, Map a, Map nm, Map arm,
                                 Map al, float* __restrict__ tex, float* __restrict__ alpha) {
  int off = 0;
  if (rng) {
    off = rng[0];
    n = rng[1];
  }
  const uint32_t frame = uint32_t(frame_t[0]);
  for (int p = blockIdx.x * blockDim.x + threadIdx.x; p < n; p += gridDim.x * blockDim.x) {
    const int q = idx ? idx[off + p] : p;
    const int m = int(mat[q]);
    const float2 t = uv[q];
    const float u = t.x, v = __fsub_rn(1.0f, t.y);  // texture rows run top-down
    const uint32_t seed = pcg(uint32_t(q) * 2654435761u ^ frame);
    float* o = tex + int64_t(q) * 9;
    const Map maps[3] = {a, nm, arm};
#pragma unroll
    for (int k = 0; k < 3; ++k) {
      const int64_t i = stf_texel(maps[k], m, u, v, seed) * maps[k].c;
#pragma unroll
      for (int ch = 0; ch < 3; ++ch) o[k * 3 + ch] = __half2float(maps[k].flat[i + ch]);
    }
    alpha[q] = __half2float(al.flat[stf_texel(al, m, u, v, seed) * al.c]);
  }
}


// Vertex transform for the rasterizer: clip[v] = M @ (pos[v], 1), M row-major [4, 4] in device memory (no matmul).
__global__ void xform4_kernel(const float* __restrict__ pos, const float* __restrict__ M, float4* __restrict__ out, int n) {
  for (int v = blockIdx.x * blockDim.x + threadIdx.x; v < n; v += gridDim.x * blockDim.x) {
    const float x = pos[3 * v], y = pos[3 * v + 1], z = pos[3 * v + 2];
    float r[4];
#pragma unroll
    for (int i = 0; i < 4; ++i) r[i] = M[4 * i] * x + M[4 * i + 1] * y + M[4 * i + 2] * z + M[4 * i + 3];
    out[v] = make_float4(r[0], r[1], r[2], r[3]);
  }
}

// sixteen.shading.tonemap (Reinhard, then sRGB), then the viewer's clamp(0, 1) * 255, round half to even, uint8
__device__ __forceinline__ uint8_t display8(float x) {
  float c = x / (1.0f + x);
  c = fminf(fmaxf(c, 0.0f), 1.0f);
  c = c <= 0.0031308f ? c * 12.92f : 1.055f * powf(c, float(1.0 / 2.4)) - 0.055f;
  c = fminf(fmaxf(c, 0.0f), 1.0f);
  return uint8_t(rintf(c * 255.0f));
}

// TAA (renderer.TAA semantics, fused) + display conversion. Per pixel: the pixel centre at the depth of the hit point is
// reprojected with the previous frame's view-projection (M = prev_vp @ inverse(view), rows 0, 1, 3), the history is
// fetched bilinearly (grid_sample, align_corners=False, zero padding), clamped to the 3x3 neighbourhood of the current
// frame and blended. out: resolved linear radiance (the next history); img: display bytes, rows flipped (top-down).
// fpar (realtime.frame_params): view row 2 [4:8], P00 [8], P11 [9]; tpar: M rows 0, 1, 3 [0:12], has history [12], alpha [13].
__global__ void resolve_kernel(const float* __restrict__ rgb, const float* __restrict__ pos, int pos_stride,
                               const bool* __restrict__ valid, const float* __restrict__ hist, const float* __restrict__ fpar,
                               const float* __restrict__ tpar, int W, int H, int use_taa, float* __restrict__ out,
                               uint8_t* __restrict__ img) {
  const int n = W * H;
  for (int i = blockIdx.x * blockDim.x + threadIdx.x; i < n; i += gridDim.x * blockDim.x) {
    const int x = i % W, y = i / W;
    float o[3] = {rgb[3 * i], rgb[3 * i + 1], rgb[3 * i + 2]};
    if (use_taa && tpar[12] > 0.5f && valid[i]) {
      const float* P = pos + int64_t(i) * pos_stride;
      const float d = -(fpar[4] * P[0] + fpar[5] * P[1] + fpar[6] * P[2] + fpar[7]);
      const float nx = 2.0f * (float(x) + 0.5f) / float(W) - 1.0f, ny = 2.0f * (float(y) + 0.5f) / float(H) - 1.0f;
      const float v[4] = {nx * d / fpar[8], ny * d / fpar[9], -d, 1.0f};
      float p[3];
#pragma unroll
      for (int r = 0; r < 3; ++r) p[r] = tpar[4 * r] * v[0] + tpar[4 * r + 1] * v[1] + tpar[4 * r + 2] * v[2] + tpar[4 * r + 3] * v[3];
      const float w = fmaxf(p[2], 1e-6f), gx = p[0] / w, gy = p[1] / w;
      if (p[2] > 0.0f && fabsf(gx) < 1.0f && fabsf(gy) < 1.0f) {
        const float ix = ((gx + 1.0f) * float(W) - 1.0f) / 2.0f, iy = ((gy + 1.0f) * float(H) - 1.0f) / 2.0f;
        const float fx0 = floorf(ix), fy0 = floorf(iy);
        const int x0 = int(fx0), y0 = int(fy0);
        const float ex = ix - fx0, ey = iy - fy0;
        const float wt[4] = {(1.0f - ex) * (1.0f - ey), ex * (1.0f - ey), (1.0f - ex) * ey, ex * ey};
        float h[3] = {0.0f, 0.0f, 0.0f};
#pragma unroll
        for (int k = 0; k < 4; ++k) {
          const int xx = x0 + (k & 1), yy = y0 + (k >> 1);
          if (xx >= 0 && xx < W && yy >= 0 && yy < H) {
            const float* hp = hist + 3 * (int64_t(yy) * W + xx);
#pragma unroll
            for (int c = 0; c < 3; ++c) h[c] += wt[k] * hp[c];
          }
        }
        float lo[3] = {o[0], o[1], o[2]}, hi[3] = {o[0], o[1], o[2]};
        for (int yy = max(y - 1, 0); yy <= min(y + 1, H - 1); ++yy)
          for (int xx = max(x - 1, 0); xx <= min(x + 1, W - 1); ++xx) {
            const float* q = rgb + 3 * (int64_t(yy) * W + xx);
#pragma unroll
            for (int c = 0; c < 3; ++c) {
              lo[c] = fminf(lo[c], q[c]);
              hi[c] = fmaxf(hi[c], q[c]);
            }
          }
        const float a = tpar[13];
#pragma unroll
        for (int c = 0; c < 3; ++c) o[c] = fminf(fmaxf(h[c], lo[c]), hi[c]) * (1.0f - a) + o[c] * a;
      }
    }
    const int64_t j = 3 * (int64_t(H - 1 - y) * W + x);
#pragma unroll
    for (int c = 0; c < 3; ++c) {
      out[3 * i + c] = o[c];
      img[j + c] = display8(o[c]);
    }
  }
}

// ---------------------------------------------------------------- fused shading (shade.shade_pixels + sky)

struct V3 {
  float x, y, z;
};
__device__ __forceinline__ V3 v3(const float* p) { return V3{p[0], p[1], p[2]}; }
__device__ __forceinline__ V3 operator+(V3 a, V3 b) { return V3{a.x + b.x, a.y + b.y, a.z + b.z}; }
__device__ __forceinline__ V3 operator-(V3 a, V3 b) { return V3{a.x - b.x, a.y - b.y, a.z - b.z}; }
__device__ __forceinline__ V3 operator*(V3 a, float s) { return V3{a.x * s, a.y * s, a.z * s}; }
__device__ __forceinline__ float dot(V3 a, V3 b) { return a.x * b.x + a.y * b.y + a.z * b.z; }
__device__ __forceinline__ V3 cross(V3 a, V3 b) { return V3{a.y * b.z - a.z * b.y, a.z * b.x - a.x * b.z, a.x * b.y - a.y * b.x}; }
__device__ __forceinline__ V3 normalize(V3 a, float eps) {
  const float n = fmaxf(sqrtf(dot(a, a)), eps);
  return V3{a.x / n, a.y / n, a.z / n};
}
__device__ __forceinline__ float clampf(float x, float lo, float hi) { return fminf(fmaxf(x, lo), hi); }
__device__ __forceinline__ float srgb_to_linear(float c) {
  c = clampf(c, 0.0f, 1.0f);
  return c <= 0.04045f ? c / 12.92f : powf((c + 0.055f) / 1.055f, 2.4f);
}

// Same math as shade.shade_pixels (tangent frame, GGX with ambient=False, + ambient * albedo * ao), in fp32 without
// fast math; pixels with valid == 0 get the sky. Attribute pointers have a row stride (G-buffer views).
// spar: eye [0:3], ambient [3]; lpar: unit sun direction [0:3]; sky [3]
__global__ void shade_kernel(const float* __restrict__ tex, const float* __restrict__ pos, const float* __restrict__ nrm,
                             const float* __restrict__ tan, const float* __restrict__ bit, int stride,
                             const bool* __restrict__ valid, const float* __restrict__ spar, const float* __restrict__ lpar,
                             float intensity, int n, float* __restrict__ out) {
  for (int i = blockIdx.x * blockDim.x + threadIdx.x; i < n; i += gridDim.x * blockDim.x) {
    float* o = out + 3 * int64_t(i);
    if (!valid[i]) {
      o[0] = lpar[3]; o[1] = lpar[4]; o[2] = lpar[5];
      continue;
    }
    const int64_t r = int64_t(i) * stride;
    const V3 P = v3(pos + r), Nm = v3(nrm + r), Tg = v3(tan + r), Bt = v3(bit + r);
    const V3 eye = v3(spar), L0 = v3(lpar);
    const V3 v = normalize(eye - P, 1e-12f);
    V3 nn = normalize(Nm, 1e-12f);
    const V3 t = normalize(Tg - nn * dot(nn, Tg), 1e-12f);
    V3 b = cross(nn, t);
    const float sb = dot(b, Bt) + 1e-12f;
    b = b * (sb > 0.0f ? 1.0f : (sb < 0.0f ? -1.0f : 0.0f));
    if (dot(nn, v) < 0.0f) {
      b = b * -1.0f;
      nn = nn * -1.0f;
    }
    const V3 L{dot(L0, t), dot(L0, b), dot(L0, nn)}, V{dot(v, t), dot(v, b), dot(v, nn)};
    const float* tx = tex + 9 * int64_t(i);
    const V3 albedo{srgb_to_linear(tx[0]), srgb_to_linear(tx[1]), srgb_to_linear(tx[2])};
    V3 sn{tx[3] * 2.0f - 1.0f, tx[4] * 2.0f - 1.0f, tx[5] * 2.0f - 1.0f};
    sn = normalize(sn, 1e-6f);
    const float ao = clampf(tx[6], 0.0f, 1.0f), rough = clampf(tx[7], 0.045f, 1.0f), metal = clampf(tx[8], 0.0f, 1.0f);
    const V3 h = normalize(L + V, 1e-6f);
    const float ndl = fmaxf(dot(sn, L), 0.0f), ndv = fmaxf(dot(sn, V), 1e-4f), ndh = fmaxf(dot(sn, h), 0.0f),
                vdh = fmaxf(dot(V, h), 0.0f);
    const float r2 = rough * rough, a2 = r2 * r2;
    const float q = ndh * ndh * (a2 - 1.0f) + 1.0f;
    const float d = a2 / (3.14159265358979323846f * (q * q));
    const float k = (rough + 1.0f) * (rough + 1.0f) / 8.0f;
    const float g = (ndl / (ndl * (1.0f - k) + k)) * (ndv / (ndv * (1.0f - k) + k));
    const float om = 1.0f - vdh, om5 = om * om * om * om * om;
    const float den = 4.0f * fmaxf(ndl, 1e-4f) * ndv;
    const float amb = spar[3];
    const float al[3] = {albedo.x, albedo.y, albedo.z};
#pragma unroll
    for (int c = 0; c < 3; ++c) {
      const float f0 = 0.04f * (1.0f - metal) + al[c] * metal;
      const float f = f0 + (1.0f - f0) * om5;
      const float spec = d * g * f / den;
      const float diff = al[c] * (1.0f - metal) / 3.14159265358979323846f;
      o[c] = (diff + spec) * ndl * intensity + amb * al[c] * ao;
    }
  }
}

Map make_map(const torch::Tensor& flat, const torch::Tensor& desc) {
  TORCH_CHECK(flat.is_cuda() && flat.dtype() == torch::kFloat16 && flat.dim() == 2 && flat.is_contiguous(), "flat: fp16 [T, c]");
  TORCH_CHECK(desc.is_cuda() && desc.dtype() == torch::kInt64 && desc.dim() == 3 && desc.size(2) == 3 && desc.is_contiguous(),
              "desc: int64 [materials, levels, 3]");
  return Map{reinterpret_cast<const __half*>(flat.data_ptr()), desc.data_ptr<int64_t>(), int(desc.size(1)), int(flat.size(1))};
}

}  // namespace

void atlas_stf(torch::Tensor uv, torch::Tensor mat, torch::Tensor idx, torch::Tensor rng, torch::Tensor frame_t,
               torch::Tensor fa, torch::Tensor da, torch::Tensor fn, torch::Tensor dn, torch::Tensor fr, torch::Tensor dr,
               torch::Tensor fl, torch::Tensor dl, torch::Tensor tex, torch::Tensor alpha, int64_t blocks) {
  TORCH_CHECK(uv.is_cuda() && uv.dtype() == torch::kFloat32 && uv.dim() == 2 && uv.size(1) == 2 && uv.is_contiguous(), "uv: float32 [N, 2]");
  const int64_t n = uv.size(0);
  TORCH_CHECK(mat.is_cuda() && mat.dtype() == torch::kInt64 && mat.numel() == n && mat.is_contiguous(), "mat: int64 [N]");
  TORCH_CHECK(tex.is_cuda() && tex.dtype() == torch::kFloat32 && tex.numel() == n * 9 && tex.is_contiguous(), "tex: float32 [N, 9]");
  TORCH_CHECK(alpha.is_cuda() && alpha.dtype() == torch::kFloat32 && alpha.numel() == n && alpha.is_contiguous(), "alpha: float32 [N]");
  TORCH_CHECK(frame_t.is_cuda() && frame_t.dtype() == torch::kInt32 && frame_t.numel() >= 1, "frame_t: int32 [1]");
  const bool ranged = idx.numel() > 0;
  if (ranged) {
    TORCH_CHECK(idx.is_cuda() && idx.dtype() == torch::kInt32 && idx.numel() == n && idx.is_contiguous(), "idx: int32 [N]");
    TORCH_CHECK(rng.is_cuda() && rng.dtype() == torch::kInt32 && rng.numel() >= 2 && rng.is_contiguous(), "rng: int32 [2]");
  }
  if (n == 0) return;
  Map a = make_map(fa, da), nm = make_map(fn, dn), r = make_map(fr, dr), l = make_map(fl, dl);
  TORCH_CHECK(a.c >= 3 && nm.c >= 3 && r.c >= 3 && l.c >= 1, "maps: albedo / normal / arm need 3 channels, alpha 1");
  const int bl = blocks > 0 ? int(blocks) : int(std::min<int64_t>((n + 255) / 256, 65535));
  atlas_stf_kernel<<<bl, 256, 0, at::cuda::getCurrentCUDAStream()>>>(
      reinterpret_cast<const float2*>(uv.data_ptr<float>()), mat.data_ptr<int64_t>(), ranged ? idx.data_ptr<int>() : nullptr,
      ranged ? rng.data_ptr<int>() : nullptr, frame_t.data_ptr<int>(), int(n), a, nm, r, l, tex.data_ptr<float>(),
      alpha.data_ptr<float>());
  C10_CUDA_KERNEL_LAUNCH_CHECK();
}

void xform4(torch::Tensor pos, torch::Tensor M, torch::Tensor out) {
  TORCH_CHECK(pos.is_cuda() && pos.dtype() == torch::kFloat32 && pos.dim() == 2 && pos.size(1) == 3 && pos.is_contiguous(), "pos: float32 [V, 3]");
  TORCH_CHECK(M.is_cuda() && M.dtype() == torch::kFloat32 && M.numel() == 16 && M.is_contiguous(), "M: float32 [4, 4]");
  TORCH_CHECK(out.is_cuda() && out.dtype() == torch::kFloat32 && out.numel() == pos.size(0) * 4 && out.is_contiguous(), "out: float32 [V, 4]");
  const int n = int(pos.size(0));
  if (n == 0) return;
  xform4_kernel<<<int(std::min<int64_t>((n + 255) / 256, 65535)), 256, 0, at::cuda::getCurrentCUDAStream()>>>(
      pos.data_ptr<float>(), M.data_ptr<float>(), reinterpret_cast<float4*>(out.data_ptr<float>()), n);
  C10_CUDA_KERNEL_LAUNCH_CHECK();
}

void resolve(torch::Tensor rgb, torch::Tensor pos, torch::Tensor valid, torch::Tensor hist, torch::Tensor fpar, torch::Tensor tpar,
             bool use_taa, torch::Tensor out, torch::Tensor img) {
  TORCH_CHECK(rgb.is_cuda() && rgb.dtype() == torch::kFloat32 && rgb.dim() == 3 && rgb.size(2) == 3 && rgb.is_contiguous(), "rgb: float32 [H, W, 3]");
  const int H = int(rgb.size(0)), W = int(rgb.size(1));
  TORCH_CHECK(pos.is_cuda() && pos.dtype() == torch::kFloat32 && pos.dim() == 3 && pos.size(0) == H && pos.size(1) == W && pos.size(2) == 3 &&
              pos.stride(2) == 1 && pos.stride(1) * W == pos.stride(0), "pos: float32 [H, W, 3] view with unit channel stride");
  TORCH_CHECK(valid.is_cuda() && valid.dtype() == torch::kBool && valid.numel() == int64_t(H) * W && valid.is_contiguous(), "valid: bool [H, W]");
  TORCH_CHECK(hist.is_cuda() && hist.dtype() == torch::kFloat32 && hist.sizes() == rgb.sizes() && hist.is_contiguous(), "hist: float32 [H, W, 3]");
  TORCH_CHECK(fpar.is_cuda() && fpar.dtype() == torch::kFloat32 && fpar.numel() >= 10 && fpar.is_contiguous(), "fpar: float32 [>= 10]");
  TORCH_CHECK(tpar.is_cuda() && tpar.dtype() == torch::kFloat32 && tpar.numel() >= 14 && tpar.is_contiguous(), "tpar: float32 [>= 14]");
  TORCH_CHECK(out.is_cuda() && out.dtype() == torch::kFloat32 && out.sizes() == rgb.sizes() && out.is_contiguous(), "out: float32 [H, W, 3]");
  TORCH_CHECK(img.is_cuda() && img.dtype() == torch::kUInt8 && img.sizes() == rgb.sizes() && img.is_contiguous(), "img: uint8 [H, W, 3]");
  TORCH_CHECK(out.data_ptr() != hist.data_ptr() && out.data_ptr() != rgb.data_ptr(), "out must not alias rgb or hist");
  const int n = H * W;
  if (n == 0) return;
  resolve_kernel<<<int(std::min<int64_t>((n + 255) / 256, 65535)), 256, 0, at::cuda::getCurrentCUDAStream()>>>(
      rgb.data_ptr<float>(), pos.data_ptr<float>(), int(pos.stride(1)), valid.data_ptr<bool>(), hist.data_ptr<float>(),
      fpar.data_ptr<float>(), tpar.data_ptr<float>(), W, H, int(use_taa), out.data_ptr<float>(), img.data_ptr<uint8_t>());
  C10_CUDA_KERNEL_LAUNCH_CHECK();
}

void shade(torch::Tensor tex, torch::Tensor pos, torch::Tensor nrm, torch::Tensor tan, torch::Tensor bit, torch::Tensor valid,
           torch::Tensor spar, torch::Tensor lpar, double intensity, torch::Tensor out) {
  TORCH_CHECK(tex.is_cuda() && tex.dtype() == torch::kFloat32 && tex.dim() == 2 && tex.size(1) == 9 && tex.is_contiguous(), "tex: float32 [N, 9]");
  const int64_t n = tex.size(0);
  const int64_t stride = pos.stride(0);
  for (const auto* t : {&pos, &nrm, &tan, &bit})
    TORCH_CHECK(t->is_cuda() && t->dtype() == torch::kFloat32 && t->dim() == 2 && t->size(0) == n && t->size(1) == 3 && t->stride(1) == 1 &&
                t->stride(0) == stride, "pos / nrm / tan / bit: float32 [N, 3] views with one row stride");
  TORCH_CHECK(valid.is_cuda() && valid.dtype() == torch::kBool && valid.numel() == n && valid.is_contiguous(), "valid: bool [N]");
  TORCH_CHECK(spar.is_cuda() && spar.dtype() == torch::kFloat32 && spar.numel() >= 4 && spar.is_contiguous(), "spar: float32 [>= 4]");
  TORCH_CHECK(lpar.is_cuda() && lpar.dtype() == torch::kFloat32 && lpar.numel() >= 6 && lpar.is_contiguous(), "lpar: float32 [6]");
  TORCH_CHECK(out.is_cuda() && out.dtype() == torch::kFloat32 && out.numel() == n * 3 && out.is_contiguous(), "out: float32 [N, 3]");
  if (n == 0) return;
  shade_kernel<<<int(std::min<int64_t>((n + 255) / 256, 65535)), 256, 0, at::cuda::getCurrentCUDAStream()>>>(
      tex.data_ptr<float>(), pos.data_ptr<float>(), nrm.data_ptr<float>(), tan.data_ptr<float>(), bit.data_ptr<float>(), int(stride),
      valid.data_ptr<bool>(), spar.data_ptr<float>(), lpar.data_ptr<float>(), float(intensity), int(n), out.data_ptr<float>());
  C10_CUDA_KERNEL_LAUNCH_CHECK();
}

PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {
  m.def("atlas_stf", &atlas_stf, "AtlasSource('stf') lookup of a device-side pixel range (no host sync)");
  m.def("shade", &shade, "fused shade.shade_pixels (+ sky on misses) over every pixel");
  m.def("xform4", &xform4, "clip = M @ (pos, 1) per vertex");
  m.def("resolve", &resolve, "fused TAA (renderer.TAA semantics) + display conversion to uint8, rows flipped");
}
