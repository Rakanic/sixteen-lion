"""Texture sources: uv + footprint + material id -> 9 material channels (+ alpha).

`original`      trilinear (isotropic) lookup in the mip pyramids; deterministic.
`original-stf`  stochastic bilinear tap at level 0 (same hash and tap rule as the
                CUDA decoder); one texel per pixel per frame, averaged over
                frames by TAA / accumulation. With a jittered camera this
                converges to the box-filtered pixel footprint.
`original-lod`  per-pixel resolution selection: LOD = log2(rho) (texels per pixel step, exactly as the
                trilinear lookup computes it: `footprint_lod`), level floor(LOD) or floor(LOD) + 1 picked
                stochastically with probability = the fractional part (stochastic trilinear), then the same
                STF tap as `original-stf` inside that pyramid level. One texel per pixel per frame. LOD is
                per map (maps have their own sizes); the level uniform (`level_uniform`) is one per pixel
                and frame, shared by every map and by the neural LOD path (decoders.LodDecoderSource), so a
                pixel picks the same level everywhere. Pixels with rho <= 1 equal `original-stf` bit for bit.
                `max_level` clamps the LOD before the choice (e.g. 3 = only mips 1..3, as the neural path).
"""

import torch

from ..decoder import M32, _pcg, _uniform, stf_texels

LEVEL_SALT = 0x27D4EB2F  # level uniform = _uniform(stf seed ^ LEVEL_SALT); differs from stf_texels' salts


def bilinear_wrap_h(grid, uv):
    """grid [h, w, c] float16, uv [N, 2] (tiling) -> [N, c] float32; only the 4 taps are converted."""
    h, w, c = grid.shape
    x = uv[:, 0] * w - 0.5
    y = uv[:, 1] * h - 0.5
    x0, y0 = torch.floor(x), torch.floor(y)
    fx, fy = (x - x0)[:, None], (y - y0)[:, None]
    x0, y0 = x0.long() % w, y0.long() % h
    x1, y1 = (x0 + 1) % w, (y0 + 1) % h
    flat = grid.reshape(-1, c)
    g = lambda yy, xx: flat[yy * w + xx].float()
    top = g(y0, x0) * (1 - fx) + g(y0, x1) * fx
    bot = g(y1, x0) * (1 - fx) + g(y1, x1) * fx
    return top * (1 - fy) + bot * fy


def texels_per_pixel(duv, w, h):
    """rho: texels per pixel step along the longer screen axis; duv [N, 4] = (du/dx, du/dy, dv/dx, dv/dy); w, h the
    level-0 size (ints or per-pixel tensors)."""
    return torch.maximum(torch.hypot(duv[:, 0] * w, duv[:, 2] * h), torch.hypot(duv[:, 1] * w, duv[:, 3] * h))


def footprint_lod(duv, w, h, top):
    """Isotropic LOD = log2(max(rho, 1)) clamped to `top` (the coarsest level: an int or a per-pixel float tensor).
    The one LOD rule of every source: trilinear, original-lod and the neural LOD path."""
    lod = torch.log2(texels_per_pixel(duv, w, h).clamp(min=1.0))
    return torch.minimum(lod, top) if torch.is_tensor(top) else lod.clamp(0, top)


def level_uniform(pixel_id, frame):
    """Per-pixel uniform in [0, 1) for the stochastic level choice (independent of the STF tap's uniforms)."""
    return _uniform(stf_seed(pixel_id, frame) ^ LEVEL_SALT)


def stochastic_level(lod, u):
    """floor(lod) + 1 with probability frac(lod), else floor(lod) (long). Never exceeds ceil(lod)."""
    l0 = torch.floor(lod)
    return (l0 + (u < (lod - l0)).to(lod.dtype)).long()


def sample_trilinear(levels, uv, duv):
    """levels: pyramid list; uv [N, 2]; duv [N, 4] = (du/dx, du/dy, dv/dx, dv/dy) in uv units per pixel."""
    h, w = levels[0].shape[:2]
    lod = footprint_lod(duv, w, h, len(levels) - 1)
    l0 = torch.floor(lod).long()
    fr = (lod - l0)[:, None]
    l1 = (l0 + 1).clamp(max=len(levels) - 1)
    out = torch.zeros(uv.shape[0], levels[0].shape[-1], device=uv.device)
    for l in torch.unique(torch.cat([l0, l1])).tolist():
        for sel, wgt in (((l0 == l), 1 - fr), ((l1 == l) & (l0 != l), fr)):
            idx = sel.nonzero()[:, 0]
            if idx.numel():
                out[idx] += wgt[idx] * bilinear_wrap_h(levels[l], uv[idx])
    return out


def sample_stf(levels, uv, seed):
    h, w, c = levels[0].shape
    return levels[0].reshape(-1, c)[stf_texels(uv, w, h, seed)].float()


def stf_seed(pixel_id, frame):
    """Per-pixel seed; identical to decoder.pixel_seeds for pixel_id = arange(n)."""
    return _pcg(((pixel_id.long() * 2654435761) & M32) ^ (frame & M32))


class OriginalSource:
    def __init__(self, store, mode="trilinear"):
        assert mode in ("trilinear", "stf")
        self.store, self.mode = store, mode

    def sample(self, uv, duv, mat, pixel_id, frame=0):
        """uv [N, 2] in scene convention (v up); returns tex9 [N, 9] and alpha [N] (1 if opaque)."""
        uv = torch.stack([uv[:, 0], 1.0 - uv[:, 1]], -1)  # texture rows run top-down
        duv = torch.stack([duv[:, 0], duv[:, 1], -duv[:, 2], -duv[:, 3]], -1)
        n = uv.shape[0]
        tex = torch.empty(n, 9, device=uv.device)
        alpha = torch.ones(n, device=uv.device)
        seed = stf_seed(pixel_id, frame) if self.mode == "stf" else None
        order = torch.argsort(mat)
        counts = torch.bincount(mat, minlength=int(mat.max()) + 1).tolist()
        start = 0
        for m, cnt in enumerate(counts):
            if cnt == 0:
                continue
            idx = order[start : start + cnt]
            start += cnt
            ts = self.store.get(m)
            if self.mode == "trilinear":
                s = lambda lv: sample_trilinear(lv, uv[idx], duv[idx])
            else:
                s = lambda lv: sample_stf(lv, uv[idx], seed[idx])
            tex[idx, 0:3] = s(ts.albedo)
            tex[idx, 3:6] = s(ts.normal)
            tex[idx, 6:9] = s(ts.arm)
            if ts.alpha is not None:
                alpha[idx] = s(ts.alpha)[:, 0]
        return tex, alpha


def _bilinear_pp(flat, off, w, h, uv):
    """Bilinear tiling lookup with per-pixel (offset, width, height) into a flat texel buffer."""
    x = uv[:, 0] * w - 0.5
    y = uv[:, 1] * h - 0.5
    x0, y0 = torch.floor(x), torch.floor(y)
    fx, fy = (x - x0)[:, None], (y - y0)[:, None]
    x0, y0 = x0.long(), y0.long()
    xa, xb, ya, yb = x0 % w, (x0 + 1) % w, y0 % h, (y0 + 1) % h
    g = lambda yy, xx: flat[off + yy * w + xx].float()
    top = g(ya, xa) * (1 - fx) + g(ya, xb) * fx
    bot = g(yb, xa) * (1 - fx) + g(yb, xb) * fx
    return top * (1 - fy) + bot * fy


class AtlasSource:
    """OriginalSource semantics (trilinear / stf) and original-lod ("lod") as one vectorized gather over a TextureAtlas.

    max_level ("lod" only): clamp the LOD to this level (None = the whole pyramid).
    """

    def __init__(self, atlas, mode="trilinear", max_level=None):
        assert mode in ("trilinear", "stf", "lod")
        assert max_level is None or mode == "lod"
        self.atlas, self.mode, self.max_level = atlas, mode, max_level

    def _map(self, name, mat, uv, duv, seed, ulev=None):
        a = self.atlas
        flat, desc, nlev = a.flat[name], a.desc[name], a.nlev[name]
        d0 = desc[mat, 0]
        if self.mode == "stf":
            w, h = d0[:, 1], d0[:, 2]
            t = stf_texels(uv, w, h, seed)
            return flat[d0[:, 0] + t].float()
        w0, h0 = d0[:, 1].float(), d0[:, 2].float()
        top = (nlev[mat] - 1)
        if self.mode == "lod":
            if self.max_level is not None:
                top = top.clamp(max=self.max_level)
            lev = stochastic_level(footprint_lod(duv, w0, h0, top.float()), ulev)
            d = desc[mat, lev]
            return flat[d[:, 0] + stf_texels(uv, d[:, 1], d[:, 2], seed)].float()
        lod = footprint_lod(duv, w0, h0, top.float())
        l0 = torch.floor(lod).long()
        fr = (lod - l0)[:, None]
        l1 = torch.minimum(l0 + 1, top)
        d_a, d_b = desc[mat, l0], desc[mat, l1]
        lo = _bilinear_pp(flat, d_a[:, 0], d_a[:, 1], d_a[:, 2], uv)
        hi = _bilinear_pp(flat, d_b[:, 0], d_b[:, 1], d_b[:, 2], uv)
        return lo * (1 - fr) + hi * fr

    def sample(self, uv, duv, mat, pixel_id, frame=0):
        uv = torch.stack([uv[:, 0], 1.0 - uv[:, 1]], -1)
        duv = torch.stack([duv[:, 0], duv[:, 1], -duv[:, 2], -duv[:, 3]], -1)
        seed = stf_seed(pixel_id, frame) if self.mode in ("stf", "lod") else None
        ulev = level_uniform(pixel_id, frame) if self.mode == "lod" else None
        tex = torch.cat([self._map(n, mat, uv, duv, seed, ulev) for n in ("albedo", "normal", "arm")], -1)
        alpha = self._map("alpha", mat, uv, duv, seed, ulev)[:, 0]
        return tex, alpha
