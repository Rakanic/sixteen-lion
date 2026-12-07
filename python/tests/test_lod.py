"""Per-pixel resolution selection: the LOD rule, original-lod (sources.AtlasSource "lod") and the neural LOD path
(decoders.LodDecoderSource / the *-lod kinds of build_source).

The rule and the binning are tested on synthetic pyramids and duck-typed decoders (GPU only, no Bistro data); the
build_source tests use out/bistro-v2 and skip without it.
"""

import pathlib
from types import SimpleNamespace

import pytest
import torch

from sixteen.render.decoders import DecoderSource, LodDecoderSource, mix_frame, serve_levels
from sixteen.render.sources import (AtlasSource, footprint_lod, level_uniform, sample_trilinear, stochastic_level,
                                    texels_per_pixel)
from sixteen.render.textures import TextureAtlas, pyramid

pytestmark = pytest.mark.skipif(not torch.cuda.is_available(), reason="needs a GPU")

ROOT = pathlib.Path(__file__).resolve().parents[2]
OUT = ROOT / "out"
DEV = "cuda"


def old_trilinear_lod(duv, w, h, nlev):
    """sample_trilinear's LOD before footprint_lod existed (verbatim)."""
    rho = torch.maximum(torch.hypot(duv[:, 0] * w, duv[:, 2] * h), torch.hypot(duv[:, 1] * w, duv[:, 3] * h))
    return torch.log2(rho.clamp(min=1.0)).clamp(0, nlev - 1)


def random_duv(n, scale, seed=0):
    g = torch.Generator(device=DEV).manual_seed(seed)
    return (torch.randn(n, 4, device=DEV, generator=g) * scale).float()


def iso_duv(n, rho, w):
    """duv with exactly rho texels per pixel step (x axis only) on a w-wide texture."""
    d = torch.zeros(n, 4, device=DEV)
    d[:, 0] = rho / w
    return d


def synth_atlas(sizes=((64, 64),), seed=0):
    """TextureAtlas over random pyramids: one material per size, albedo/normal/arm of that size, no alpha."""
    g = torch.Generator().manual_seed(seed)
    sets = [SimpleNamespace(albedo=pyramid(torch.rand(h, w, 3, generator=g)), normal=pyramid(torch.rand(h, w, 3, generator=g)),
                            arm=pyramid(torch.rand(h, w, 3, generator=g)), alpha=None) for h, w in sizes]
    for s in sets:
        for k in ("albedo", "normal", "arm"):
            setattr(s, k, [l.to(DEV) for l in getattr(s, k)])
    store = SimpleNamespace(scene=SimpleNamespace(materials=list(sizes)), sets={}, get=lambda i: sets[i])
    return TextureAtlas(store, DEV), sets


# ---------------------------------------------------------------- the level rule


def test_level_rule_matches_sample_trilinear_lod():
    duv = random_duv(1 << 16, 0.01)
    for w, h, nlev in ((2048, 2048, 12), (512, 128, 10), (16, 16, 5)):
        want = old_trilinear_lod(duv, w, h, nlev)
        assert torch.equal(footprint_lod(duv, w, h, nlev - 1), want)
        wt, ht = torch.full((len(duv),), float(w), device=DEV), torch.full((len(duv),), float(h), device=DEV)
        assert torch.equal(footprint_lod(duv, wt, ht, torch.full_like(wt, nlev - 1)), want)
        assert torch.equal(texels_per_pixel(duv, w, h).clamp(min=1).log2().clamp(0, nlev - 1), want)


def test_original_lod_picks_floor_or_ceil_of_the_trilinear_lod():
    """The level original-lod reads equals stochastic_level(footprint_lod) of the same pixel: check through the texels."""
    atlas, sets = synth_atlas()
    n = 1 << 14
    uv = torch.rand(n, 2, device=DEV)
    for rho in (1.0, 2.0, 3.0, 5.5, 16.0, 40.0):
        duv = iso_duv(n, rho, 64)
        lod = footprint_lod(duv, 64, 64, 6)
        lev = stochastic_level(lod, level_uniform(torch.arange(n, device=DEV), 3))
        assert ((lev == torch.floor(lod)) | (lev == torch.floor(lod) + 1)).all() and lev.max() <= 6
        tex, _ = AtlasSource(atlas, "lod").sample(uv, duv, torch.zeros(n, dtype=torch.long, device=DEV), torch.arange(n, device=DEV), 3)
        # the albedo value must be one of the texels of the chosen level
        levels = sets[0].albedo
        for l in lev.unique().tolist():
            m = lev == l
            vals = levels[l].reshape(-1, 3).float()
            d = torch.cdist(tex[m, 0:3], vals, compute_mode="donot_use_mm_for_euclid_dist").min(1).values
            assert d.max() < 1e-6


def test_stochastic_level_averages_to_fractional_weights():
    n = 1 << 18
    pid = torch.arange(n, device=DEV)
    for lod_v in (0.0, 0.3, 1.5, 2.75, 3.999):
        lod = torch.full((n,), lod_v, device=DEV)
        lev = stochastic_level(lod, level_uniform(pid, 7)).float()
        frac = lod_v - int(lod_v)
        assert set(lev.unique().tolist()) <= {int(lod_v), int(lod_v) + 1}
        assert abs(lev.mean().item() - lod_v) < 4e-3, (lod_v, lev.mean().item())
        assert abs((lev == int(lod_v) + 1).float().mean().item() - frac) < 4e-3
    # one pixel over frames as well
    lod = torch.full((1,), 2.25, device=DEV)
    levs = torch.cat([stochastic_level(lod, level_uniform(torch.zeros(1, dtype=torch.long, device=DEV), f)) for f in range(20000)])
    assert abs(levs.float().mean().item() - 2.25) < 0.015


def test_original_lod_converges_to_trilinear():
    """E[original-lod] = trilinear of the pyramid (= bilinear at a single level when the LOD is integral)."""
    atlas, sets = synth_atlas(((64, 64), (32, 128)))
    n = 4096
    g = torch.Generator(device=DEV).manual_seed(1)
    uv = torch.rand(n, 2, device=DEV, generator=g)
    mat = torch.arange(n, device=DEV) % 2
    pid = torch.arange(n, device=DEV)
    lod_src, tri = AtlasSource(atlas, "lod"), AtlasSource(atlas, "trilinear")
    for rho in (4.0, 8.0, 2.8):  # LOD 2 and 3 (integral, one level), then a fractional LOD
        duv = iso_duv(n, rho, 64) * torch.where(mat == 0, 1.0, 0.5)[:, None]  # material 1 is 128 wide: same rho on u
        frames = 2048
        acc = torch.zeros(n, 9, device=DEV)
        for f in range(frames):
            acc += lod_src.sample(uv, duv, mat, pid, f)[0]
        want = tri.sample(uv, duv, mat, pid)[0]
        err = (acc / frames - want).abs()
        assert err.mean() < 3e-3 and err.max() < 0.06, (rho, err.mean().item(), err.max().item())
        if rho in (4.0, 8.0):  # integral: trilinear is a single bilinear lookup at that level
            L = int(torch.log2(torch.tensor(rho)))
            uvt = torch.stack([uv[:, 0], 1 - uv[:, 1]], -1)
            from sixteen.render.sources import bilinear_wrap_h

            m0 = mat == 0
            assert torch.allclose(want[m0, 0:3], bilinear_wrap_h(sets[0].albedo[L], uvt[m0]), atol=1e-6)


def test_original_lod_equals_stf_without_minification_and_clamps():
    atlas, _ = synth_atlas()
    n = 1 << 14
    uv, pid, mat = torch.rand(n, 2, device=DEV), torch.arange(n, device=DEV), torch.zeros(n, dtype=torch.long, device=DEV)
    duv = iso_duv(n, 0.7, 64)
    a = AtlasSource(atlas, "lod").sample(uv, duv, mat, pid, 5)[0]
    b = AtlasSource(atlas, "stf").sample(uv, duv, mat, pid, 5)[0]
    assert torch.equal(a, b)
    # max_level 0 = original-stf at any footprint
    duv = iso_duv(n, 20.0, 64)
    assert torch.equal(AtlasSource(atlas, "lod", max_level=0).sample(uv, duv, mat, pid, 5)[0], AtlasSource(atlas, "stf").sample(uv, duv, mat, pid, 5)[0])


# ---------------------------------------------------------------- neural LOD binning (duck-typed decoders)


class FakeDecoder:
    """W x H texture; output channel 0 = tag, 1 = batch position, 2 = frame (low bits), 3:5 = uv."""

    def __init__(self, tag, W, H):
        self.tag, self.W, self.H = tag, W, H
        self.calls = []

    def __call__(self, uv, frame):
        self.calls.append(uv.shape[0])
        n = uv.shape[0]
        out = torch.zeros(n, 9, device=uv.device)
        out[:, 0] = self.tag
        out[:, 1] = torch.arange(n, device=uv.device) / 1e6
        out[:, 2] = (frame % 997) / 997
        out[:, 3:5] = uv
        return out


class FakeBase:
    def __init__(self):
        self.calls = []

    def sample(self, uv, duv, mat, pixel_id, frame=0):
        self.calls.append(uv.shape[0])
        t = torch.zeros(uv.shape[0], 9, device=uv.device)
        t[:, 0] = 0.999
        return t, torch.full((uv.shape[0],), 0.5, device=uv.device)


def fake_pixels(n=50000, nmat=6, seed=0):
    g = torch.Generator(device=DEV).manual_seed(seed)
    uv = torch.rand(n, 2, device=DEV, generator=g)
    rho = torch.exp2(torch.rand(n, device=DEV, generator=g) * 6 - 1)  # 0.5 .. 32 texels per pixel
    duv = torch.zeros(n, 4, device=DEV)
    duv[:, 0] = rho / 256
    mat = torch.randint(0, nmat, (n,), device=DEV, generator=g)
    pid = torch.randperm(4 * n, device=DEV, generator=g)[:n].sort().values  # screen ids in raster order
    return uv, duv, mat, pid


def make_lod(levels_avail, top=3):
    """Materials 0, 1 (one fit, duplicate scene materials), 3 (another fit); 2, 4, 5 unfitted."""
    call = lambda d, uv, fr: d(uv, fr)
    fits = {}
    for f, avail in zip(("A", "B"), levels_avail):
        fits[f] = {l: FakeDecoder(0.1 * (1 + (f == "B")) + 0.01 * l, 256 >> l, 256 >> l) for l in avail}
    levels = {0: fits["A"], 1: fits["A"], 3: fits["B"]}
    base = FakeBase()
    return LodDecoderSource(base, levels, call, 6, top=top, device=DEV), base, fits


def test_neural_lod_groups_cover_every_pixel_once():
    uv, duv, mat, pid = fake_pixels()
    src, base, fits = make_lod([(0, 1, 2, 3), (0, 2)])  # B misses levels 1 and 3
    assert src.level_map == [[0, 1, 2, 3], [0, 2, 2, 2]]  # missing -> next coarser; clamped at the coarsest
    assert [(k, l) for k, l, _ in src.launches] == [(0, 0), (0, 1), (0, 2), (0, 3), (1, 0), (1, 2)]
    key, order, counts = src.bins(uv, duv, mat, pid, 4)
    n = len(uv)
    assert sum(counts) == n and torch.equal(order.sort().values, torch.arange(n, device=DEV))
    # expected (material, level) per pixel from the original-lod rule
    lod = footprint_lod(duv, 256.0, 256.0, 3.0)
    lev = stochastic_level(lod, level_uniform(pid, 4))
    for j, (k, l, dec) in enumerate(src.launches):
        mats = src.groups[k]
        served = torch.tensor(src.level_map[k], device=DEV)[lev]
        want = torch.isin(mat, torch.tensor(mats, device=DEV)) & (served == l)
        assert torch.equal(key == j, want), (k, l)
    assert torch.equal(key == len(src.launches), ~torch.isin(mat, torch.tensor([0, 1, 3], device=DEV)))

    tex, alpha = src.sample(uv, duv, mat, pid, 4)
    total = sum(sum(d.calls) for f in fits.values() for d in f.values()) + sum(base.calls)
    assert total == n and src.last_launches == sum(c > 0 for c in counts[:-1])
    for j, (k, l, dec) in enumerate(src.launches):
        m = key == j
        assert torch.allclose(tex[m, 0], torch.full_like(tex[m, 0], dec.tag)) and (alpha[m] == 1).all()
        # each group's pixels in raster order, kernel frame mixed per level (level 0: as the non-LOD path)
        assert torch.equal(tex[m, 1], torch.arange(int(m.sum()), device=DEV) / 1e6)
        want_fr = mix_frame(4, src.groups[k][0]) if l == 0 else (mix_frame(4, src.groups[k][0]) ^ ((l * 0x85EBCA6B) & 0xFFFFFFFF))
        assert torch.allclose(tex[m, 2], torch.full_like(tex[m, 2], (want_fr % 997) / 997))
    unf = key == len(src.launches)
    assert (tex[unf, 0] == 0.999).all() and (alpha[unf] == 0.5).all()


def test_neural_lod_with_level0_only_equals_non_lod_path():
    uv, duv, mat, pid = fake_pixels(seed=3)
    src, base, fits = make_lod([(0,), (0,)])
    old = DecoderSource(base, {m: src.levels[m][0] for m in src.levels}, src.call, 6, device=DEV)
    for frame in (0, 9):
        a, aa = src.sample(uv, duv, mat, pid, frame)
        b, bb = old.sample(uv, duv, mat, pid, frame)
        assert torch.equal(a, b) and torch.equal(aa, bb)
    assert src.last_launches == 2


def test_serve_levels():
    assert serve_levels([0], 3) == [0, 0, 0, 0]
    assert serve_levels([0, 1, 3], 3) == [0, 1, 3, 3]
    assert serve_levels([0, 2], 3) == [0, 2, 2, 2]
    assert serve_levels([0, 1, 2, 3], 5) == [0, 1, 2, 3, 3, 3]
    with pytest.raises(AssertionError):
        serve_levels([1, 2], 3)


# ---------------------------------------------------------------- build_source on real fits

STEM = "MASTER_Bistro_Main_Door"
has_v2 = (OUT / "bistro-v2" / "bistro" / STEM / "m" / "shade4" / "nvfp4" / "model.pt").exists()


@pytest.fixture(scope="module")
def rig():
    pytest.importorskip("nvdiffrast")
    from sixteen.render.scene import BISTRO

    if not (BISTRO / "BistroInterior.cache.npz").exists() and not (BISTRO / "BistroInterior.fbx").exists():
        pytest.skip("Bistro not downloaded")
    from sixteen.render.gbuffer import Camera
    from sixteen.render.renderer import Renderer
    from sixteen.render.scene import load_scene

    scene = load_scene("BistroInterior")
    r = Renderer(scene)
    cam = Camera(eye=(6.5, 1.7, 4.5), target=(4.5, 1.6, -8.0), fovy=70, far=100)
    W, H = 640, 360
    gb = r.rasterize(cam, W, H)
    sel = gb["valid"].reshape(-1).nonzero()[:, 0]
    pick = lambda k: gb[k].reshape(H * W, -1)[sel]
    return dict(scene=scene, r=r, px=dict(uv=pick("uv"), duv=pick("duv"), mat=gb["mat"].reshape(-1)[sel], pid=sel))


def fit_dir_with_mips(tmp, levels, wrong_size=False):
    """out/bistro-v2's Main_Door fit (model.pt symlinked) plus pool-initialized level checkpoints mip<L>/model.pt."""
    from sixteen.mips import level_model, load_checkpoint
    from sixteen.model import res_of

    run = OUT / "bistro-v2" / "bistro" / STEM / "m" / "shade4" / "nvfp4"
    dst = tmp / "fit" / "bistro" / STEM / "m" / "shade4" / "nvfp4"
    dst.mkdir(parents=True)
    for f in ("model.pt", "metrics.json"):
        (dst / f).symlink_to(run / f)
    model0, ck0 = load_checkpoint(run / "model.pt")
    r0 = res_of(ck0["cfg"])
    for L in levels:
        grids = [tuple(g) for g in ck0["grids"]]
        m = level_model(model0, (r0, r0), grids, L, init="pool")
        (dst / f"mip{L}").mkdir()
        f = 2 if wrong_size else 1  # wrong size: twice the texture size, same latents (grid factors doubled)
        torch.save(dict(ck0, cfg=dict(ck0["cfg"], res=(r0 >> L) * f), grids=[(s * f, c) for s, c in grids], state=m.state_dict()),
                   dst / f"mip{L}" / "model.pt")
    return tmp / "fit"


@pytest.mark.skipif(not has_v2, reason="no out/bistro-v2 fit")
def test_build_source_lod_kinds(rig, tmp_path):
    from sixteen.render.decoders import LOD_KINDS, SOURCE_KINDS, build_source

    r, scene, px = rig["r"], rig["scene"], rig["px"]
    assert "original-lod" in LOD_KINDS and "neural-v2-lod" in LOD_KINDS and set(LOD_KINDS) <= set(SOURCE_KINDS)
    d = fit_dir_with_mips(tmp_path, (1, 3))
    lod, info = build_source(r, scene, "neural-v2-lod", d)
    p = info["per_material"][0]
    assert info["kind"] == "neural-v2-lod" and p["levels"] == [0, 1, 3] and p["level_map"] == [0, 1, 3, 3]
    assert info["bytes"]["neural"] > info["bytes"]["neural_level0"] > 0
    lv = lod.levels[lod.mats[0]]
    assert (lv[1].W, lv[3].W) == (lv[0].W >> 1, lv[0].W >> 3)
    from sixteen.render.realtime import supports_dense

    assert not supports_dense(lod)  # level 0 only in the inherited dense path: the viewer must use sample()
    tex, alpha = lod.sample(px["uv"], px["duv"], px["mat"], px["pid"], 2)
    assert torch.isfinite(tex).all() and tex.min() >= 0 and tex.max() <= 1 and lod.decode_ms > 0 and lod.last_launches >= 2
    # unfitted pixels are original-lod
    o, _ = build_source(r, scene, "original-lod")
    t_o, a_o = o.sample(px["uv"], px["duv"], px["mat"], px["pid"], 2)
    fitted = torch.isin(px["mat"], torch.tensor(lod.mats, device=DEV))
    assert torch.equal(tex[~fitted], t_o[~fitted]) and torch.equal(alpha[~fitted], a_o[~fitted])
    with pytest.raises(ValueError, match="exact_seeds"):
        build_source(r, scene, "neural-v2-lod", d, exact_seeds=True)


@pytest.mark.skipif(not has_v2, reason="no out/bistro-v2 fit")
def test_build_source_lod_wrong_mip_size_raises(rig, tmp_path):
    from sixteen.render.decoders import build_source

    with pytest.raises(ValueError, match="texture size"):
        build_source(rig["r"], rig["scene"], "neural-v2-lod", fit_dir_with_mips(tmp_path, (2,), wrong_size=True))


@pytest.mark.skipif(not has_v2, reason="no out/bistro-v2 fit")
def test_build_source_lod_level0_only_equals_neural_v2_on_fitted_pixels(rig):
    from sixteen.render.decoders import build_source

    r, scene, px = rig["r"], rig["scene"], rig["px"]
    a, info = build_source(r, scene, "neural-v2-lod", OUT / "bistro-v2")
    if any(len(p["levels"]) > 1 for p in info["per_material"]):
        pytest.skip("out/bistro-v2 has mip checkpoints")
    b, _ = build_source(r, scene, "neural-v2", OUT / "bistro-v2")
    fitted = torch.isin(px["mat"], torch.tensor(b.mats, device=DEV))
    for frame in (0, 6):
        ta, _ = a.sample(px["uv"], px["duv"], px["mat"], px["pid"], frame)
        tb, _ = b.sample(px["uv"], px["duv"], px["mat"], px["pid"], frame)
        assert torch.equal(ta[fitted], tb[fitted])
