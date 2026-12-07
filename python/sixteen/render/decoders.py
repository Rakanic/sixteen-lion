"""Configurable texture sources for the renderer: one name picks how every material is textured.

    src, info = build_source(renderer, scene, "neural-mxfp8", fit_dir="out/bistro-v2")
    tex, alpha = src.sample(uv, duv, mat, pixel_id, frame)   # [N, 9] in [0, 1], alpha [N] or None
    src.decode_ms                                            # CUDA time of the last sample()'s decoder launches

Kinds (`SOURCE_KINDS`):
  original            trilinear lookup in the original (decoded BC) mip pyramids
  original-stf        stochastic bilinear tap on the original level 0
  neural-ref          PyTorch decode of the fits, through the atlas path (quality reference)
  neural-v1           CUDA decoder v1 (bilinear fits; legacy)
  neural-v2           CUDA decoder v2, NVFP4 latents, FP4-direct layer 1 (concat4 / bilerp4, 1 or 2 weight terms)
  neural-v2-fp16      decoder v2 with its FP16-unpack layer 1
  neural-v2-int8mlp   decoder v2 with INT8 layers 2-3 (needs fits trained with mlp_int8)
  neural-<fmt>        unpack-path decoder (CudaDecoderFmt) for fmt in decoder.FMT_IDS:
                      fp16, mxint8, mxfp8, mxfp6, mxfp4, int8, int4

Fitted materials are served by the chosen decoder; every other material by the original textures.
For neural-<fmt>, a checkpoint trained for that format (<fit>/bistro/<mat>/m/shade4/<fmt>/model.pt) is used
when present; otherwise the NVFP4 fit's latents are requantized to <fmt> (info["requantized"] lists those
materials: a preview, not the per-format-trained model, so no quality numbers from it).

`exact_seeds=True` keeps the original seed-matched path (each material decodes the full frame so the stochastic
taps use the screen pixel index, matching AtlasSource "stf" exactly); the default decodes only each material's
pixels, which is the real-time path.

info: dict(kind, fits=[...], requantized=[stems], bytes=dict(neural=..., bc_top=...), label=str)

Details (beyond the contract):
- info["fits"] is the list of fitted material stems served by the decoder (sorted). info["per_material"] has one
  JSON-able dict per fit (stem, scene indices, checkpoint, format, requantized, neural/bc_top bytes).
- A fit serves every scene material that uses its textures (BistroInterior has duplicates: materials 28 and 64 are
  both MASTER_Wood_Painted3): one decoder per fit, launched once for all of them. neural_source still serves only
  load_all_fits' `index` (the last duplicate), unchanged.
- Unfitted materials use `base_mode` ("stf" by default, as neural_source; "trilinear" also works) on the original
  atlas. The atlas is built once per renderer and cached on it (`renderer._decoders_atlas`).
- Real-time path (default): pixels are binned by material once per sample (one stable argsort + one bincount,
  one host sync); the atlas lookup runs only on unfitted pixels; each fit's decoder runs on its own pixels, in
  raster order. Seeds then come from the index in that batch; `mix_frame(frame, smallest scene index of the fit)`
  (source.kernel_frame) is passed as the kernel's frame so materials stay decorrelated. Fitted pixels get alpha 1 (fits store no alpha; as
  neural-ref). Exact path: the atlas runs on every pixel (fitted pixels keep the original alpha), then each
  material decodes a full frame, exactly as MixedSourceV2.
- sample_dense (v2 and unpack kinds, real-time path): the same values over all H * W pixels without any host sync,
  for sixteen.render.realtime (binning on the device; decoders read their range through decode_range).
- decode_ms sums CUDA events around each decoder launch only (not the gathers / scatters); reading it waits
  for the last launch, sample() itself adds no device sync beyond the binning (real-time path) or the per-material
  nonzero / pixel_id.max() (exact path). An empty pixel set returns empty tensors without launching anything.
- INT8: neural-v2 / -fp16 run the decoder's default (INT8 layers 2-3 iff the fit was trained with mlp_int8, as
  MixedSourceV2); neural-v2-int8mlp forces them and raises if a fit was not trained with mlp_int8. The unpack
  path (neural-<fmt>) has no INT8 layers: on mlp_int8 fits it runs layers 2-3 in FP16 (as its reference()).
- Requantized previews start from the NVFP4 fit's stored latent values (quantized_latents("nvfp4", hard=True)),
  not the float parameters, then quantize those to <fmt>.
- bytes["neural"]: latents + MLP weights of the fitted materials as stored. NVFP4 kinds (neural-ref, -v1, -v2*):
  NeuralTexture.storage_bits(fmt), as tools/bistro_compare.py (latents 4.5 b/value; MLP fp16, int8 layers 2-3 for
  mlp_int8 fits; layer-1 NVFP4 weights are counted as fp16). neural-<fmt>: CudaDecoderFmt.bytes() (codes + MX
  scales) + per-channel fp32 scales for int8/int4 + every MLP parameter as fp16 (what the unpack decoder holds,
  also for mlp_int8 fits). A <fmt> checkpoint whose stored fmt is not <fmt> raises. bytes["bc_top"]: top mip level of the
  shipped BaseColor + Normal + Specular DDS files of the same materials (as bistro_compare). Fp32 per-tensor
  scales and the kernel's padding are not counted.

Per-pixel resolution selection (`LOD_KINDS`, also listed in SOURCE_KINDS):
  original-lod        stochastic trilinear level choice + STF tap in that level (sources.AtlasSource "lod")
  neural-v2-lod       (and neural-v2-fp16-lod, neural-v2-int8mlp-lod) the V2 kind with neural mip levels: every fit
                      has one decoder per level, level 0 = <fit>/.../nvfp4/model.pt, level L = .../nvfp4/mip<L>/model.pt
                      (L = 1..MAX_MIP) when present, with texture size W0 >> L. Unfitted materials use original-lod.
- Level rule = original-lod's (sources.footprint_lod on the level-0 decoder's W x H, sources.level_uniform, sources.
  stochastic_level), so on the same frame a pixel picks the same level in neural-v2-lod and original-lod.
- A desired level without its checkpoint is served by the finest available coarser level (a gap blurs a little more
  than asked); pixels past the coarsest available level clamp to it (level 0 always exists). With only level 0
  every pixel decodes at level 0 and the fitted pixels equal the non-LOD real-time path bit for bit.
  info["per_material"][i]["levels"] lists the available levels, ["level_map"] the served level per desired level.
- Pixels are binned once per sample by (fit, served level): one stable argsort + one bincount, as the real-time path.
  Level 0 keeps the non-LOD kernel frame mix_frame(frame, g[0]); level L > 0 xors in L * LEVEL_MIX. exact_seeds is
  not supported (raises). lod_max (build_source) clamps the LOD of both the neural levels and the original-lod
  lookup (None = original-lod uses the whole pyramid; neural levels stop at the coarsest available).
- bytes["neural"] includes the mip levels; bytes["neural_level0"] is level 0 only. src.last_launches is the number of
  non-empty decoder launches in the last sample(); src.last_counts the pixel count per launch (and unfitted, last).
"""

import pathlib
import struct

import torch

from ..decoder import FMT_IDS

V2_KINDS = ("neural-v2", "neural-v2-fp16", "neural-v2-int8mlp")
FMT_KINDS = tuple(f"neural-{f}" for f in FMT_IDS)
LOD_KINDS = ("original-lod", *(f"{k}-lod" for k in V2_KINDS))
SOURCE_KINDS = ("original", "original-stf", "neural-ref", "neural-v1", *V2_KINDS, *FMT_KINDS, *LOD_KINDS)
MAX_MIP = 3  # neural mip levels looked for: mip1 .. mip<MAX_MIP>
LEVEL_MIX = 0x85EBCA6B

M32 = 0xFFFFFFFF
GOLDEN = 0x9E3779B9


def mix_frame(frame, material):
    """Kernel frame value for `material` in the real-time path (the kernel seeds with pcg(p * 2654435761 ^ frame))."""
    return (int(frame) ^ ((int(material) * GOLDEN) & M32)) & M32


def base_atlas(renderer, device="cuda"):
    """The original-texture atlas, built once per renderer (TextureAtlas reloads every texture and empties the store)."""
    from .textures import TextureAtlas

    a = getattr(renderer, "_decoders_atlas", None)
    if a is None:
        a = renderer._decoders_atlas = TextureAtlas(renderer.store, device)
    return a


class _Timed:
    """Atlas source with decode_ms = 0 (no decoder launches)."""

    decode_ms = 0.0

    def __init__(self, src):
        self.src = src

    def sample(self, uv, duv, mat, pixel_id, frame=0):
        return self.src.sample(uv, duv, mat, pixel_id, frame)

    def sample_dense(self, uv, duv, mat, frame_t):
        """Every screen pixel (see DecoderSource.sample_dense); no host sync, CUDA-graph capturable."""
        from .realtime import atlas_dense

        return atlas_dense(self.src, uv, duv, mat, frame_t)

    def __getattr__(self, name):  # atlas, mode, ... of the wrapped AtlasSource
        return getattr(self.src, name)


class DecoderSource:
    """Fitted materials from per-material CUDA decoders, the rest from `base` (an AtlasSource).

    decoders: {scene material index: decoder object}; several indices may share one decoder object (one fit, several
    scene materials with the same textures): they form one group, decoded in one launch.
    call(decoder, uv [N, 2] top-down, frame) -> [N, 9].
    call_range(decoder, uv, idx, rng, frame_t, frame_xor, out): the decoder's sync-free decode_range (None: the decoder
    has none, and sample_dense is unavailable).
    """

    def __init__(self, base, decoders, call, n_materials, exact_seeds=False, device="cuda", call_range=None):
        self.base, self.decoders, self.call, self.exact_seeds = base, dict(decoders), call, exact_seeds
        self.call_range = call_range
        self.mats = sorted(self.decoders)
        groups = {}
        for m in self.mats:
            groups.setdefault(id(self.decoders[m]), []).append(m)
        self.groups = sorted(groups.values())  # [[material indices]] per decoder, by smallest index
        self.slot = torch.full((n_materials,), len(self.groups), dtype=torch.long, device=device)
        for k, g in enumerate(self.groups):
            self.slot[torch.tensor(g, device=device)] = k
        self._group_t = [torch.tensor(g, device=device) for g in self.groups]
        self._events, self._ms = [], 0.0
        # sample_dense: slot per (material + 1), invalid pixels (material -1) in their own slot after the unfitted one
        k = len(self.groups)
        assert k + 2 <= 256, "uint8 slots"
        self._lut = torch.cat([torch.tensor([k + 1], device=device), self.slot]).to(torch.uint8)
        self._bounds = torch.arange(k + 3, device=device).to(torch.uint8)
        self._xor = [mix_frame(0, g[0]) for g in self.groups]

    @property
    def supports_dense(self):
        return self.call_range is not None and not self.exact_seeds

    def kernel_frame(self, frame, material):
        """Frame value the real-time path passes to the kernel for `material` (mixed with its group's smallest index)."""
        g = next(g for g in self.groups if material in g)
        return mix_frame(frame, g[0])

    @property
    def decode_ms(self):
        if self._events:
            self._events[-1][1].synchronize()
            self._ms = float(sum(a.elapsed_time(b) for a, b in self._events))
            self._events = []
        return self._ms

    def _launch(self, dec, uv, frame):
        e0, e1 = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
        e0.record()
        out = self.call(dec, uv, frame)
        e1.record()
        self._events.append((e0, e1))
        return out

    def sample(self, uv, duv, mat, pixel_id, frame=0):
        self._events, self._ms = [], 0.0
        n = uv.shape[0]
        if n == 0:
            return torch.empty(0, 9, device=uv.device), torch.ones(0, device=uv.device)
        if self.exact_seeds:
            return self._sample_exact(uv, duv, mat, pixel_id, frame)
        k_unfit = len(self.groups)
        slot = self.slot[mat]
        order = torch.argsort(slot, stable=True)  # stable: each group's pixels stay in raster order
        # the one host sync (scatter_add, not bincount: bincount reads the maximum back first)
        counts = torch.zeros(k_unfit + 1, dtype=torch.long, device=uv.device).scatter_add_(0, slot, torch.ones_like(slot)).tolist()
        tex = torch.empty(n, 9, device=uv.device)
        alpha = torch.ones(n, device=uv.device)
        uvt = torch.stack([uv[:, 0], 1.0 - uv[:, 1]], -1)  # texture rows run top-down
        start = 0
        for k, cnt in enumerate(counts):
            idx = order[start : start + cnt]
            start += cnt
            if cnt == 0:
                continue
            if k == k_unfit:
                t, a = self.base.sample(uv[idx], None if duv is None else duv[idx], mat[idx], pixel_id[idx], frame)
                tex[idx] = t
                if a is not None:
                    alpha[idx] = a
            else:
                g = self.groups[k]
                tex[idx] = self._launch(self.decoders[g[0]], uvt[idx], mix_frame(frame, g[0])).clamp(0, 1)
        return tex, alpha

    def bins(self, mat):
        """Device-side binning for sample_dense: slot [N] uint8 (group k; len(groups) = unfitted; len(groups) + 1 = no
        hit), idx int32 [N] (pixels sorted by slot, raster order within a slot), rng int32 [len(groups) + 2, 2]
        (offset, count) of each slot in idx. No host sync."""
        slot = self._lut[mat + 1]
        srt, order = torch.sort(slot, stable=True)  # stable: each group's pixels stay in raster order
        b = torch.searchsorted(srt, self._bounds).int()
        return slot, order.int(), torch.stack([b[:-1], b[1:] - b[:-1]], 1).contiguous()

    def sample_dense(self, uv, duv, mat, frame_t):
        """Every screen pixel, no host sync (CUDA-graph capturable): uv [N, 2] (scene convention), duv [N, 4], mat [N]
        (-1 = no hit), all N = H * W pixels in raster order; frame_t: int32 [1] device tensor holding the frame.
        -> tex [N, 9], alpha [N]; rows of pixels with mat -1 are unspecified.

        Same values as sample() on the valid pixels (real-time path): one stable sort of the per-pixel slot (uint8;
        invalid pixels sort last), device-side group bounds by searchsorted, then every decoder launches over a fixed
        grid and reads its own range (decode_range: seeds = index in the group, frame mixed as kernel_frame), gathering
        uv and scattering its output by the sort permutation; the unfitted range goes through the atlas the same way.
        decode_ms: one event pair around all decoder launches (none while a CUDA graph is being captured)."""
        from .realtime import atlas_dense

        assert self.supports_dense, "sample_dense needs decoders with decode_range and the real-time path"
        self._events, self._ms = [], 0.0
        n = uv.shape[0]
        k_unfit = len(self.groups)
        slot, idx, rng = self.bins(mat)
        tex = torch.empty(n, 9, device=uv.device)
        alpha = torch.ones(n, device=uv.device)
        uvt = torch.stack([uv[:, 0], 1.0 - uv[:, 1]], -1)  # texture rows run top-down
        timed = not torch.cuda.is_current_stream_capturing()
        if timed:
            e0, e1 = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
            e0.record()
        for k, g in enumerate(self.groups):
            self.call_range(self.decoders[g[0]], uvt, idx, rng[k], frame_t, self._xor[k], tex)
        if timed:
            e1.record()
            self._events.append((e0, e1))
        mask = None if self.base.mode == "stf" else slot == k_unfit  # trilinear base: dense lookup, kept on unfitted pixels
        atlas_dense(self.base, uv, duv, mat, frame_t, idx=idx, rng=rng[k_unfit], mask=mask, tex=tex, alpha=alpha)
        return tex, alpha

    def _sample_exact(self, uv, duv, mat, pixel_id, frame):
        """MixedSourceV2, op for op: atlas on every pixel, then a full-frame decode per decoder (screen-index seeds)."""
        tex, alpha = self.base.sample(uv, duv, mat, pixel_id, frame)
        uvt = torch.stack([uv[:, 0], 1.0 - uv[:, 1]], -1)
        n = int(pixel_id.max()) + 1
        for g, gt in zip(self.groups, self._group_t):
            idx = ((mat == g[0]) if len(g) == 1 else torch.isin(mat, gt)).nonzero()[:, 0]
            if idx.numel():
                full = torch.full((n, 2), 0.5, device=uv.device)
                full[pixel_id[idx]] = uvt[idx]
                tex[idx] = self._launch(self.decoders[g[0]], full.contiguous(), int(frame))[pixel_id[idx]].clamp(0, 1)
        return tex, alpha


def level_frame(frame, material, level):
    """Kernel frame for level `level` of the fit whose smallest scene index is `material` (level 0: mix_frame)."""
    return (mix_frame(frame, material) ^ ((int(level) * LEVEL_MIX) & M32)) & M32


def serve_levels(available, top):
    """Served level per desired level 0..top: the finest available level >= desired; past the coarsest available
    level, that level (the LOD clamps there)."""
    avail = sorted(available)
    assert avail and avail[0] == 0, "level 0 must exist"
    return [min([a for a in avail if a >= l] or [avail[-1]]) for l in range(top + 1)]


class LodDecoderSource(DecoderSource):
    """Per-pixel resolution selection over neural mip levels; unfitted pixels from `base` (AtlasSource "lod").

    levels: {scene material index: {level: decoder}} (level 0 required; scene materials of one fit share the dict and
    its decoders). Each decoder's (W, H) is its texture size; level 0's sets the LOD. top: the coarsest desired level
    (None: log2 of the largest level-0 size). See the module docstring.
    """

    def __init__(self, base, levels, call, n_materials, top=None, device="cuda"):
        super().__init__(base, {m: lv[0] for m, lv in levels.items()}, call, n_materials, False, device)
        self.levels = dict(levels)
        if top is None:
            top = max(max(lv[0].W, lv[0].H) for lv in self.levels.values()).bit_length() - 1
        self.top = int(top)
        self.launches, lut, wh = [], [], []  # launches: (group index, level, decoder)
        self.level_map = []
        for k, g in enumerate(self.groups):
            lv = self.levels[g[0]]
            served = serve_levels(lv, self.top)
            self.level_map.append(served)
            first = {}
            for l in sorted(set(served)):
                first[l] = len(self.launches)
                self.launches.append((k, l, lv[l]))
            lut.append([first[l] for l in served])
            wh.append((float(lv[0].W), float(lv[0].H)))
        self.lut = torch.tensor(lut + [[len(self.launches)] * (self.top + 1)], dtype=torch.long, device=device)
        self.wh = torch.tensor(wh + [(1.0, 1.0)], device=device)
        self.last_launches, self.last_counts = 0, []

    @property
    def supports_dense(self):
        # The inherited sample_dense decodes level 0 only; the real-time viewer falls back to sample() for this source.
        return False

    def bins(self, uv, duv, mat, pixel_id, frame=0):
        """-> (key [N] launch index per pixel, len(launches) = unfitted; order: stable argsort of key; counts per key)."""
        from .sources import footprint_lod, level_uniform, stochastic_level

        slot = self.slot[mat]
        wh = self.wh[slot]
        lev = stochastic_level(footprint_lod(duv, wh[:, 0], wh[:, 1], float(self.top)), level_uniform(pixel_id, frame))
        key = self.lut[slot, lev]
        order = torch.argsort(key, stable=True)
        counts = torch.bincount(key, minlength=len(self.launches) + 1).tolist()  # the one host sync
        return key, order, counts

    def sample(self, uv, duv, mat, pixel_id, frame=0):
        self._events, self._ms = [], 0.0
        n = uv.shape[0]
        if n == 0:
            self.last_launches, self.last_counts = 0, []
            return torch.empty(0, 9, device=uv.device), torch.ones(0, device=uv.device)
        _, order, counts = self.bins(uv, duv, mat, pixel_id, frame)
        self.last_counts = counts
        self.last_launches = sum(c > 0 for c in counts[:-1])
        tex = torch.empty(n, 9, device=uv.device)
        alpha = torch.ones(n, device=uv.device)
        uvt = torch.stack([uv[:, 0], 1.0 - uv[:, 1]], -1)
        start = 0
        for j, cnt in enumerate(counts):
            idx = order[start : start + cnt]
            start += cnt
            if cnt == 0:
                continue
            if j == len(self.launches):
                t, a = self.base.sample(uv[idx], duv[idx], mat[idx], pixel_id[idx], frame)
                tex[idx] = t
                if a is not None:
                    alpha[idx] = a
            else:
                k, l, dec = self.launches[j]
                tex[idx] = self._launch(dec, uvt[idx], level_frame(frame, self.groups[k][0], l)).clamp(0, 1)
        return tex, alpha


# ---------------------------------------------------------------- bytes

BC_BPP = {b"DXT1": 4, b"DXT5": 8, b"ATI2": 8}


def bc_top_bytes(stem):
    """Top-level bytes of the shipped BaseColor + Normal + Specular DDS files (0 for a missing file)."""
    from ..bistro_data import set_files

    total = 0
    for p in set_files(stem):
        if not p.exists():
            continue
        with open(p, "rb") as fh:
            head = fh.read(128)
        (h,), (w,) = struct.unpack_from("<I", head, 12), struct.unpack_from("<I", head, 16)
        total += w * h * BC_BPP.get(head[84:88], 8) // 8
    return total


def _mlp_fp16_bytes(model):
    """The unpack decoder holds every MLP weight and bias as fp16 (also on mlp_int8 fits)."""
    return sum(p.numel() for p in model.mlp.parameters()) * 2


def _nvfp4_bytes(model):
    b = model.storage_bits(model.fmt)
    return (b["latent_bits"] + b["mlp_bits"]) / 8


# ---------------------------------------------------------------- builder


def _fit_dicts(fits, **extra):
    return [dict(stem=f["stem"], index=f["index"], indices=list(f["indices"]), ckpt=str(f["ckpt"]), **extra) for f in fits]


def _per_index(fits, decs):
    """{scene index: decoder} with each fit's decoder on every scene material that uses its textures."""
    return {i: decs[f["stem"]] for f in fits for i in f["indices"]}


def _info(kind, per, label, **extra):
    per = sorted(per, key=lambda p: p["stem"])
    for p in per:
        p["bc_top"] = bc_top_bytes(p["stem"])
    return dict(kind=kind, fits=[p["stem"] for p in per], requantized=[p["stem"] for p in per if p.get("requantized")],
                bytes=dict(neural=float(sum(p["neural"] for p in per)), bc_top=int(sum(p["bc_top"] for p in per))),
                label=label, per_material=per, **extra)


def build_source(renderer, scene, kind, fit_dir="out/bistro-v2", *, exact_seeds=False, device="cuda", base_mode="stf",
                 lod_max=None):
    """-> (source, info). See the module docstring. base_mode: lookup for unfitted materials ("stf" or "trilinear");
    LOD kinds always use original-lod for them. lod_max: LOD kinds only, the coarsest level used (None: all)."""
    from .neural_ref import RES, OverrideStore, TensorSet, load_all_fits, load_fit
    from .sources import AtlasSource
    from .textures import TextureAtlas

    if kind in LOD_KINDS:
        return _build_lod(renderer, scene, kind, fit_dir, exact_seeds=exact_seeds, device=device, lod_max=lod_max)
    if kind not in SOURCE_KINDS:
        raise ValueError(f"unknown source kind {kind!r}; one of {', '.join(SOURCE_KINDS)}")
    if kind in ("original", "original-stf"):
        mode = "trilinear" if kind == "original" else "stf"
        atlas = base_atlas(renderer, device)
        return _Timed(AtlasSource(atlas, mode)), dict(
            kind=kind, fits=[], requantized=[], bytes=dict(neural=0.0, bc_top=0, atlas_fp16=atlas.nbytes()), per_material=[],
            label=f"original textures ({'trilinear' if mode == 'trilinear' else 'stochastic bilinear tap'})")

    fit_dir = pathlib.Path(fit_dir)
    where = f"{fit_dir}/bistro/<material>/m/shade4/nvfp4/model.pt"
    seeds = "screen-index seeds" if exact_seeds else "real-time"

    if kind == "neural-ref":
        fits = load_all_fits(scene, fit_dir, device, target=False, decode=True)
        if not fits:
            raise FileNotFoundError(f"no fits: expected {where}")
        over = {i: ts for f in fits for ts in [TensorSet(f["decoded"], device)] for i in f["indices"]}
        atlas = TextureAtlas(OverrideStore(renderer.store, over), device)
        renderer.store.sets.clear()  # OverrideStore loaded the originals into the renderer's cache; the atlas has them
        per = _fit_dicts(fits, fmt="nvfp4", requantized=False)
        for p, f in zip(per, fits):
            p["neural"] = _nvfp4_bytes(f["model"])
        del over, fits
        torch.cuda.empty_cache()
        return _Timed(AtlasSource(atlas, "stf")), _info(kind, per, f"neural-ref: PyTorch decode of {len(per)} fits ({fit_dir}), atlas STF")

    nmat = len(scene.materials)
    base = AtlasSource(base_atlas(renderer, device), base_mode)

    if kind == "neural-v1":
        from ..decoder import CudaDecoder

        fits = load_all_fits(scene, fit_dir, device, target=False, decode=False)
        if not fits:
            raise FileNotFoundError(f"no fits: expected {where}")
        bad = [f["stem"] for f in fits if f["model"].filter != "bilinear" or f["model"].w1_fmt is not None]
        if bad:
            raise ValueError(f"neural-v1 needs bilinear fits (e.g. --fit out/bistro-pilot); {fit_dir} has non-bilinear fits: {', '.join(bad)}")
        decs = _per_index(fits, {f["stem"]: CudaDecoder.from_checkpoint(f["ckpt"], device) for f in fits})
        per = _fit_dicts(fits, fmt="nvfp4", requantized=False)
        for p, f in zip(per, fits):
            p["neural"] = _nvfp4_bytes(f["model"])
        src = DecoderSource(base, decs, lambda d, uv, fr: d(uv, fr), nmat, exact_seeds, device)
        return src, _info(kind, per, f"neural-v1: CUDA decoder v1 (legacy), {len(per)} fits ({fit_dir}), {seeds}")

    if kind in V2_KINDS:
        from ..decoder import CudaDecoderV2

        fits = load_all_fits(scene, fit_dir, device, target=False, decode=False)
        if not fits:
            raise FileNotFoundError(f"no fits: expected {where}")
        bad = [f["stem"] for f in fits if f["model"].filter not in ("concat4", "bilerp4") or f["model"].w1_fmt not in ("nvfp4", "nvfp4x2")]
        if bad:
            raise ValueError(f"{kind} needs concat4/bilerp4 fits with w1_fmt nvfp4 or nvfp4x2 (configs/bistro-v2.yaml); not: {', '.join(bad)}")
        int8 = None
        if kind == "neural-v2-int8mlp":
            bad = [f["stem"] for f in fits if not f["model"].mlp_int8]
            if bad:
                raise ValueError(f"neural-v2-int8mlp needs fits trained with mlp_int8 (configs/final-int8.yaml); {fit_dir} has fits without it: {', '.join(bad)}")
            int8 = True
        fp4 = kind != "neural-v2-fp16"
        # own model per decoder (the constructor mutates model.fmt); one decoder per fit, shared by duplicate materials
        decs = _per_index(fits, {f["stem"]: CudaDecoderV2.from_checkpoint(f["ckpt"], device) for f in fits})
        per = _fit_dicts(fits, fmt="nvfp4", requantized=False)
        for p, f in zip(per, fits):
            p["neural"] = _nvfp4_bytes(f["model"])
            p["filter"], p["w1_fmt"], p["mlp_int8"] = f["model"].filter, f["model"].w1_fmt, bool(f["model"].mlp_int8)
        n_i8 = sum(p["mlp_int8"] for p in per)
        layer1 = "FP4-direct" if fp4 else "FP16-unpack"
        i8 = f", INT8 layers 2-3 on {n_i8}" if n_i8 else ""
        src = DecoderSource(base, decs, lambda d, uv, fr: d(uv, fr, fp4=fp4, int8=int8), nmat, exact_seeds, device,
                            call_range=lambda d, uv, idx, rng, ft, fx, out: d.decode_range(uv, idx, rng, ft, fx, out, fp4=fp4, int8=int8))
        return src, _info(kind, per, f"{kind}: CUDA decoder v2, NVFP4 latents, {layer1} layer 1{i8}; {len(per)} fits ({fit_dir}), {seeds}")

    # neural-<fmt>: unpack path
    from ..decoder import CudaDecoderFmt

    fmt = kind[len("neural-"):]
    nv = {f["stem"]: f for f in load_all_fits(scene, fit_dir, device, target=False, decode=False)}
    own = {f["stem"]: f for f in load_all_fits(scene, fit_dir, device, fmt=fmt, target=False, decode=False)}
    if not nv and not own:
        raise FileNotFoundError(f"no fits: expected {fit_dir}/bistro/<material>/m/shade4/{{{fmt},nvfp4}}/model.pt")
    decs, per = {}, []
    for stem in sorted(set(nv) | set(own)):
        f = own.get(stem) or nv[stem]
        model, meta = load_fit(f["ckpt"], device)  # a fresh model per decoder
        if model.filter not in ("concat4", "bilerp4"):
            raise ValueError(f"{kind} needs concat4/bilerp4 fits; {stem} is {model.filter}")
        requant = stem not in own
        if requant:
            with torch.no_grad():
                stored = model.quantized_latents("nvfp4", hard=True)  # the NVFP4 values the fit ships
                for g, q in zip(model.latents, stored):
                    g.copy_(q)
        elif model.fmt != fmt:
            raise ValueError(f"{stem}: {f['ckpt']} was trained for {model.fmt!r}, not {fmt!r}")
        elif meta.get("scale_mode", "max") != "max":
            raise ValueError(f"{stem}: {fmt} checkpoint uses scale_mode {meta['scale_mode']!r}; the unpack decoder packs with the spec (max) scales")
        model.fmt = fmt
        res = RES[meta.get("cfg", {}).get("res", "2k")]
        dec = CudaDecoderFmt(model, (res, res), fmt, device)
        lat = dec.bytes()["latents"] + (sum(g["ch"].numel() * 4 for g in dec.grids) if fmt in ("int8", "int4") else 0)
        for i in f["indices"]:
            decs[i] = dec
        per.append(dict(stem=stem, index=f["index"], indices=list(f["indices"]), ckpt=str(f["ckpt"]), fmt=fmt, requantized=requant,
                        neural=float(lat + _mlp_fp16_bytes(model)), filter=model.filter, w1_fmt=model.w1_fmt, mlp_int8=bool(model.mlp_int8)))
    n_rq = sum(p["requantized"] for p in per)
    what = (f"requantized preview from NVFP4 fits ({n_rq} of {len(per)})" if n_rq else f"{len(per)} {fmt}-trained fits")
    src = DecoderSource(base, decs, lambda d, uv, fr: d(uv, fr), nmat, exact_seeds, device,
                        call_range=lambda d, uv, idx, rng, ft, fx, out: d.decode_range(uv, idx, rng, ft, fx, out))
    return src, _info(kind, per, f"{kind}: unpack decoder, {fmt} latents, {what} ({fit_dir}), {seeds}")


def _mip_bytes(model):
    """A mip level's checkpoint stores NVFP4 latents (it sits under nvfp4/)."""
    b = model.storage_bits("nvfp4")
    return (b["latent_bits"] + b["mlp_bits"]) / 8


def mip_checkpoint(ckpt, level):
    """<...>/nvfp4/model.pt -> <...>/nvfp4/mip<level>/model.pt"""
    return pathlib.Path(ckpt).parent / f"mip{level}" / "model.pt"


def _build_lod(renderer, scene, kind, fit_dir, *, exact_seeds, device, lod_max):
    from .sources import AtlasSource

    if exact_seeds:
        raise ValueError(f"{kind}: exact_seeds is not supported by the LOD kinds (real-time path only)")
    atlas = base_atlas(renderer, device)
    base = AtlasSource(atlas, "lod", max_level=lod_max)
    clamp = "whole pyramid" if lod_max is None else f"LOD clamped to {lod_max}"
    if kind == "original-lod":
        return _Timed(base), dict(kind=kind, fits=[], requantized=[], bytes=dict(neural=0.0, bc_top=0, atlas_fp16=atlas.nbytes()),
                                  per_material=[], lod_max=lod_max,
                                  label=f"original textures (stochastic level + bilinear tap, {clamp})")
    v2kind = kind[: -len("-lod")]
    src, info = build_source(renderer, scene, v2kind, fit_dir, device=device)
    from ..decoder import CudaDecoderV2

    levels, per = {}, {p["stem"]: p for p in info["per_material"]}
    for stem, p in per.items():
        d0 = src.decoders[p["indices"][0]]
        lv = {0: d0}
        for L in range(1, MAX_MIP + 1):
            ck = mip_checkpoint(p["ckpt"], L)
            if ck.exists():
                d = CudaDecoderV2.from_checkpoint(ck, device)
                want = (max(1, d0.W >> L), max(1, d0.H >> L))
                if (d.W, d.H) != want:
                    raise ValueError(f"{ck}: texture size {d.W}x{d.H}, expected {want[0]}x{want[1]} (level {L} of {d0.W}x{d0.H})")
                lv[L] = d
        p["levels"] = sorted(lv)
        p["mip_ckpts"] = [str(mip_checkpoint(p["ckpt"], L)) for L in p["levels"] if L]
        p["neural_level0"] = p["neural"]
        p["neural"] = p["neural"] + sum(_mip_bytes(lv[L].model) for L in p["levels"] if L)
        for i in p["indices"]:
            levels[i] = lv
    top = lod_max if lod_max is not None else MAX_MIP
    lsrc = LodDecoderSource(base, levels, src.call, len(scene.materials), top=top, device=device)
    for k, g in enumerate(lsrc.groups):
        p = next(p for p in per.values() if g[0] in p["indices"])
        p["level_map"] = lsrc.level_map[k]
    info = dict(info)
    info["kind"], info["lod_max"] = kind, lod_max
    info["bytes"] = dict(info["bytes"], neural=float(sum(p["neural"] for p in per.values())),
                         neural_level0=float(sum(p["neural_level0"] for p in per.values())))
    n_mip = sum(len(p["levels"]) - 1 for p in per.values())
    info["label"] = info["label"].replace(f"{v2kind}:", f"{kind}:", 1) + (
        f"; neural mips: {n_mip} level checkpoints over {len(per)} fits (levels <= {top}, missing -> next coarser, clamped at the coarsest); unfitted: original-lod ({clamp})")
    return lsrc, info
