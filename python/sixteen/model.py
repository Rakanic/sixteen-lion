"""Neural texture: latent grids + a small MLP decoder.

Each grid is a learned [h, w, C] feature table (channels last, so blocks of the
quantizer run along a texel's channels). A query at uv samples every grid, concatenates the features with a positional
encoding of the position inside the finest grid cell, and decodes all material
channels with one MLP call. Two ways to sample a grid (`filter`):

- "bilinear": blend the 4 nearest latent texels (the values are no longer
  representable in the latent format, so a decoder must unpack them first);
- "concat4": pass the 4 nearest latent texels side by side, as stored, plus
  the fractional position inside each grid's cell; the MLP learns the blend.
  With 16 channels, 4 texels = 64 values = 4 NVFP4 blocks = the K dimension
  and the 4 scale blocks of one FP4 block-scaled MMA.
- "bilerp4": like concat4, but each tap is multiplied by its bilinear weight.
  The FP4 MMA does this for free: the weight multiplies the texel's block
  scale (the A scale is per pixel row and per texel), rounded to E4M3. With
  the same layer-1 weights for all 4 taps this is exactly "bilinear".
  "bilerp4_exact" skips the E4M3 rounding (ablation).

Storage cost = latent values * bits/value (format) + MLP weights at fp16.
"""

import math

import torch
import torch.nn as nn

from .quant import BITS_PER_VALUE, E2M1, E4M3, fake_quant, quantize, round_minifloat

RES_NAMES = {"1k": 1024, "2k": 2048, "4k": 4096}


def res_of(cfg):
    """Texture resolution (pixels per side) of a checkpoint cfg dict or a bare res value.

    cfg["res"] is "1k"/"2k"/"4k" for level-0 fits and an int for neural mip levels (sixteen.mips),
    e.g. 1024 for level 1 of a 2k fit.
    """
    r = cfg.get("res", "2k") if isinstance(cfg, dict) else cfg
    return int(r) if isinstance(r, int) or str(r).isdigit() else RES_NAMES[r]


def neighbours4_wrap(grid, uv):
    """The 4 nearest texels of grid [h, w, C] at uv, tiling.

    Returns features [N, 4C] in the order (x0,y0), (x1,y0), (x0,y1), (x1,y1)
    and the fractional position (fx, fy) [N, 2] of uv between them.
    """
    h, w, c = grid.shape
    x = uv[:, 0] * w - 0.5
    y = uv[:, 1] * h - 0.5
    x0, y0 = torch.floor(x), torch.floor(y)
    frac = torch.stack([x - x0, y - y0], dim=-1)
    x0 = x0.long() % w
    y0 = y0.long() % h
    x1 = (x0 + 1) % w
    y1 = (y0 + 1) % h
    flat = grid.reshape(-1, c)
    taps = [flat[y0 * w + x0], flat[y0 * w + x1], flat[y1 * w + x0], flat[y1 * w + x1]]
    return torch.cat(taps, dim=-1), frac


def bilinear_wrap(grid, uv):
    """Sample grid [h, w, C] at uv [N, 2] in [0, 1), tiling. Returns [N, C]."""
    h, w, c = grid.shape
    x = uv[:, 0] * w - 0.5
    y = uv[:, 1] * h - 0.5
    x0, y0 = torch.floor(x), torch.floor(y)
    fx, fy = (x - x0)[:, None], (y - y0)[:, None]
    x0 = x0.long() % w
    y0 = y0.long() % h
    x1 = (x0 + 1) % w
    y1 = (y0 + 1) % h
    flat = grid.reshape(-1, c)
    g = lambda yy, xx: flat[yy * w + xx]
    top = g(y0, x0) * (1 - fx) + g(y0, x1) * fx
    bot = g(y1, x0) * (1 - fx) + g(y1, x1) * fx
    return top * (1 - fy) + bot * fy


class NeuralTexture(nn.Module):
    def __init__(self, res, out_channels, grids=((4, 16), (8, 16)), hidden=64, layers=2, pe_freqs=2, filter="bilinear",
                 w1_fmt=None, mlp_int8=False):
        """`grids` lists (downsample factor, channels) per latent grid; `res` is (H, W).

        `w1_fmt` fake-quantizes the first layer's latent weights (QAT), e.g.
        "nvfp4": the FP4 block-scaled MMA needs both operands in FP4. Blocks of
        16 run along the input dimension, so one weight block meets one latent
        texel. Only with filter="concat4".
        """
        super().__init__()
        assert filter in ("bilinear", "concat4", "bilerp4", "bilerp4_exact")
        assert w1_fmt is None or filter != "bilinear"
        self.filter = filter
        self.w1_fmt = w1_fmt
        H, W = res
        self.grid_shapes = [(H // s, W // s, c) for s, c in grids]
        self.latents = nn.ParameterList(
            [nn.Parameter(torch.empty(h, w, c).uniform_(-0.5, 0.5)) for h, w, c in self.grid_shapes]
        )
        self.fine_res = torch.tensor([self.grid_shapes[0][1], self.grid_shapes[0][0]], dtype=torch.float32)
        self.pe_freqs = pe_freqs
        n_lat = sum(c for *_, c in self.grid_shapes) * (1 if filter == "bilinear" else 4)
        self.n_lat = n_lat
        n_frac = 0 if filter == "bilinear" else 2 * len(self.grid_shapes)
        dims = [n_lat + 4 * pe_freqs + n_frac] + [hidden] * layers + [out_channels]
        mods = []
        for i in range(len(dims) - 1):
            mods.append(nn.Linear(dims[i], dims[i + 1]))
            if i < len(dims) - 2:
                mods.append(nn.ReLU())
        self.mlp = nn.Sequential(*mods)
        # mlp_int8: layers after the first run as INT8 MMAs: weights int8 per output neuron, inputs
        # (post-ReLU activations) uint7-in-int8 with one scale per layer (EMA of the max during
        # training). Active with the latent quantization (QAT phase and evaluation).
        self.mlp_int8 = mlp_int8
        if mlp_int8:
            self.register_buffer("act_scale", torch.zeros(max(layers, 1)))
        self.fmt = None  # latent format used in forward(); None = full precision
        self.scale_choice = [None] * len(self.latents)  # per-block scale choices (None = spec rule)

    def encode_pos(self, uv):
        p = uv * self.fine_res.to(uv.device) * 2 * math.pi
        feats = []
        for k in range(self.pe_freqs):
            feats += [torch.sin(p * 2**k), torch.cos(p * 2**k)]
        return torch.cat(feats, dim=-1)

    def quantized_latents(self, fmt=None, hard=False):
        fmt = self.fmt if fmt is None else fmt
        q = quantize if hard else fake_quant
        choices = self.scale_choice if fmt == self.fmt else [None] * len(self.latents)
        return [q(g, fmt, c) for g, c in zip(self.latents, choices)]

    def forward(self, uv, latents=None):
        latents = self.quantized_latents() if latents is None else latents
        if self.filter == "bilinear":
            feats = [bilinear_wrap(g, uv) for g in latents] + [self.encode_pos(uv)]
        else:
            taps, fracs = zip(*[neighbours4_wrap(g, uv) for g in latents])
            if self.filter.startswith("bilerp4"):
                taps = [self.weight_taps(k, t, f, uv) for k, (t, f) in enumerate(zip(taps, fracs))]
            feats = list(taps) + [self.encode_pos(uv)] + list(fracs)
        x = torch.cat(feats, dim=-1)
        if self.w1_fmt is None and not (self.mlp_int8 and self.fmt is not None):
            return self.mlp(x)
        lin = self.mlp[0]
        w = lin.weight if self.w1_fmt is None else torch.cat(
            [fake_quant(lin.weight[:, : self.n_lat], self.w1_fmt), lin.weight[:, self.n_lat :]], dim=1)
        h = torch.nn.functional.linear(x, w, lin.bias)
        if not (self.mlp_int8 and self.fmt is not None):
            return self.mlp[1:](h)
        lins = [m for m in self.mlp if isinstance(m, nn.Linear)][1:]
        for i, l in enumerate(lins):
            h = torch.relu(h)
            if self.training and torch.is_grad_enabled():  # training steps only, not evaluation
                with torch.no_grad():
                    amax = h.detach().amax() / 127
                    self.act_scale[i] = amax if self.act_scale[i] == 0 else 0.99 * self.act_scale[i] + 0.01 * amax
            s = self.act_scale[i].clamp(min=1e-8)
            inv = 1.0 / s  # multiply by the reciprocal (fp32), as the kernel does (a division per value is slow)
            h = h + (torch.round(h * inv).clamp(0, 127) * s - h).detach()  # STE
            ws = l.weight.abs().amax(1, keepdim=True).clamp(min=1e-12) / 127
            wq = l.weight + (torch.round(l.weight / ws).clamp(-127, 127) * ws - l.weight).detach()
            h = torch.nn.functional.linear(h, wq, l.bias)
        return h

    @torch.no_grad()
    def texel_scales(self, k):
        """NVFP4 block scale of every texel of grid k (16 channels = one block), in units of the tensor scale."""
        g = self.latents[k].detach()
        gs = g.abs().amax().clamp(min=1e-12) / (E2M1.max * E4M3.max)
        s = round_minifloat(g.abs().amax(-1) / E2M1.max / gs, E4M3)
        return torch.where(s > 0, s, torch.ones_like(s))

    def weight_taps(self, k, taps, frac, uv):
        """bilerp4: scale each of the 4 taps by its bilinear weight. With NVFP4 latents the FP4 MMA
        applies the weight through the texel's block scale, so (unless "_exact") the product
        scale x weight is rounded to E4M3 as the kernel does."""
        fx, fy = frac[:, :1], frac[:, 1:]
        w = torch.cat([(1 - fx) * (1 - fy), fx * (1 - fy), (1 - fx) * fy, fx * fy], dim=-1)  # [N, 4]
        if self.filter == "bilerp4" and self.fmt == "nvfp4":
            s4, _ = neighbours4_wrap(self.texel_scales(k)[..., None], uv)
            w = round_minifloat(s4 * w, E4M3) / s4
        n = taps.shape[0]
        return (taps.view(n, 4, -1) * w.detach()[..., None]).view(n, -1)

    @torch.no_grad()
    def decode_image(self, H, W, fmt=None, chunk=1 << 20):
        lat = self.quantized_latents(fmt, hard=True)
        dev = lat[0].device
        ys, xs = torch.meshgrid(torch.arange(H, device=dev), torch.arange(W, device=dev), indexing="ij")
        uv = torch.stack([(xs + 0.5) / W, (ys + 0.5) / H], dim=-1).reshape(-1, 2)
        out = torch.cat([self(uv[i : i + chunk], lat) for i in range(0, uv.shape[0], chunk)])
        return out.view(H, W, -1)

    def storage_bits(self, fmt=None):
        fmt = self.fmt if fmt is None else fmt
        n_lat = sum(g.numel() for g in self.latents)
        n_w = sum(p.numel() for p in self.mlp.parameters())
        # with mlp_int8, layers 2-3 weights are 8-bit (+ one fp32 scale per neuron); the rest fp16
        n_w8 = sum(l.weight.numel() for l in [m for m in self.mlp if isinstance(m, nn.Linear)][1:]) if self.mlp_int8 else 0
        n_s = sum(l.out_features for l in [m for m in self.mlp if isinstance(m, nn.Linear)][1:]) if self.mlp_int8 else 0
        return {"latent_bits": n_lat * BITS_PER_VALUE[fmt or "fp32"], "mlp_bits": (n_w - n_w8) * 16.0 + n_w8 * 8.0 + n_s * 32.0}
