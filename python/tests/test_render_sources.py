"""build_source (sixteen.render.decoders): every kind on real Bistro fits. Skips without the Bistro data or the fits.

Fits used (each test skips if its fits are absent): out/bistro-v2 (concat4, NVFP4 W1), out/bistro-v2x2 (two-term
NVFP4 W1), out/bistro-pilot (bilinear, decoder v1), and the short smoke fits out/smoke-bilerp4 (bilerp4) and
out/smoke-int8mlp (bilerp4 + mlp_int8) of MASTER_Bistro_Main_Door.
"""

import pathlib

import pytest
import torch

pytest.importorskip("nvdiffrast")

from sixteen.decoder import FMT_IDS
from sixteen.render.decoders import FMT_KINDS, SOURCE_KINDS, V2_KINDS, base_atlas, build_source, mix_frame
from sixteen.render.scene import BISTRO

ROOT = pathlib.Path(__file__).resolve().parents[2]
OUT = ROOT / "out"
STEM = "MASTER_Bistro_Main_Door"


def has_fits(d, stem=None):
    return any((OUT / d / "bistro").glob(f"{stem or '*'}/m/shade4/nvfp4/model.pt"))


pytestmark = [
    pytest.mark.skipif(not torch.cuda.is_available(), reason="needs a GPU"),
    pytest.mark.skipif(not (BISTRO / "BistroInterior.cache.npz").exists() and not (BISTRO / "BistroInterior.fbx").exists(),
                       reason="Bistro not downloaded"),
]
needs = lambda d: pytest.mark.skipif(not has_fits(d), reason=f"no fits in out/{d}")


def one_material_dir(tmp, src, stem=STEM, extra_fmt=None):
    """A fit dir with only `stem` from out/<src> (symlinked); extra_fmt also links the NVFP4 run as <extra_fmt>/
    (its checkpoint still says fmt "nvfp4")."""
    d = tmp / src
    run = OUT / src / "bistro" / stem / "m" / "shade4"
    dst = d / "bistro" / stem / "m" / "shade4"
    dst.mkdir(parents=True)
    (dst / "nvfp4").symlink_to(run / "nvfp4")
    if extra_fmt:
        (dst / extra_fmt).symlink_to(run / "nvfp4")
    return d


@pytest.fixture(scope="module")
def rig():
    from sixteen.render.renderer import Renderer
    from sixteen.render.scene import load_scene
    from sixteen.render.gbuffer import Camera

    scene = load_scene("BistroInterior")
    r = Renderer(scene)
    cam = Camera(eye=(6.5, 1.7, 4.5), target=(4.5, 1.6, -8.0), fovy=70, far=100)  # render_bistro "entrance"
    W, H = 640, 360
    gb = r.rasterize(cam, W, H)
    sel = gb["valid"].reshape(-1).nonzero()[:, 0]
    pick = lambda k: gb[k].reshape(H * W, -1)[sel]
    px = dict(uv=pick("uv"), duv=pick("duv"), mat=gb["mat"].reshape(-1)[sel], pid=sel)
    return dict(scene=scene, r=r, cam=cam, W=W, H=H, gb=gb, px=px)


def sample(src, px, frame):
    return src.sample(px["uv"], px["duv"], px["mat"], px["pid"], frame)


def one_material_batch(index, n=1 << 16, seed=0):
    """uv (scene convention) of n random pixels all of material `index`."""
    g = torch.Generator(device="cuda").manual_seed(seed)
    uv = torch.rand(n, 2, device="cuda", generator=g)
    return dict(uv=uv, duv=torch.zeros(n, 4, device="cuda"), mat=torch.full((n,), index, dtype=torch.long, device="cuda"),
                pid=torch.arange(n, device="cuda"))


# ---------------------------------------------------------------- exact path


@needs("bistro-v2")
def test_exact_path_is_bit_identical_to_mixed_source_v2(rig):
    from sixteen.decoder import CudaDecoderV2
    from sixteen.render.neural_ref import MixedSourceV2, load_all_fits
    from sixteen.render.sources import AtlasSource

    r, scene = rig["r"], rig["scene"]
    src, info = build_source(r, scene, "neural-v2", OUT / "bistro-v2", exact_seeds=True)
    fits = load_all_fits(scene, OUT / "bistro-v2", target=False, decode=False)  # what neural_source builds
    decs = {f["stem"]: CudaDecoderV2.from_checkpoint(f["ckpt"]) for f in fits}
    old = MixedSourceV2(AtlasSource(base_atlas(r), "stf"), {i: decs[f["stem"]] for f in fits for i in f["indices"]}, fp4=True)
    assert info["fits"] == sorted(f["stem"] for f in fits) and info["requantized"] == []
    for frame in (0, 5):
        t_new, a_new = sample(src, rig["px"], frame)
        t_old, a_old = sample(old, rig["px"], frame)
        assert torch.equal(t_new, t_old) and torch.equal(a_new, a_old)
    assert src.decode_ms > 0
    kw = dict(frame=3, gb=rig["gb"])
    assert torch.equal(r.render(src, rig["cam"], rig["W"], rig["H"], **kw)["rgb"], r.render(old, rig["cam"], rig["W"], rig["H"], **kw)["rgb"])


# ---------------------------------------------------------------- real-time path


@needs("bistro-v2")
def test_realtime_path_unfitted_pixels_match_atlas_and_average_matches_exact(rig):
    from sixteen.render.sources import AtlasSource

    r, scene, px = rig["r"], rig["scene"], rig["px"]
    rt, info = build_source(r, scene, "neural-v2", OUT / "bistro-v2")
    ex, _ = build_source(r, scene, "neural-v2", OUT / "bistro-v2", exact_seeds=True)
    atlas = AtlasSource(base_atlas(r), "stf")
    fitted = torch.isin(px["mat"], torch.tensor(rt.mats, device="cuda"))
    assert fitted.any() and (~fitted).any()
    acc_rt = acc_ex = 0
    n = 64
    for f in range(n):
        t, a = sample(rt, px, f)
        if f < 3:
            t_at, a_at = sample(atlas, px, f)
            assert torch.equal(t[~fitted], t_at[~fitted]) and torch.equal(a[~fitted], a_at[~fitted])
            assert (a[fitted] == 1).all()
            assert torch.isfinite(t).all() and t[fitted].min() >= 0 and t[fitted].max() <= 1
            assert rt.decode_ms > 0
        acc_rt = acc_rt + t[fitted]
        acc_ex = acc_ex + sample(ex, px, f)[0][fitted]
    one = (t[fitted] - sample(ex, px, n - 1)[0][fitted]).abs().mean().item()
    avg = (acc_rt / n - acc_ex / n).abs().mean().item()
    # same expectation (same decode, independent tap seeds): the averages agree far better than single frames
    assert avg < 0.01 and avg < 0.25 * one, (avg, one)


def test_realtime_seeds_differ_between_materials():
    assert len({mix_frame(7, m) for m in range(200)}) == 200
    assert mix_frame(7, 0) == 7


# ---------------------------------------------------------------- source == decoder on one material's pixels


def check_against_decoder(src, kind, index, frame=5):
    """Real-time path on a batch of one material = the decoder kernel at the mixed frame, and = its reference()."""
    px = one_material_batch(index)
    tex, _ = sample(src, px, frame)
    dec = src.decoders[index]
    uvt = torch.stack([px["uv"][:, 0], 1 - px["uv"][:, 1]], -1)
    fr = src.kernel_frame(frame, index)
    assert torch.equal(tex, src.call(dec, uvt, fr).clamp(0, 1))
    ref = dec.reference(uvt, fr).clamp(0, 1)
    err = (tex - ref).abs()
    if kind == "neural-v2-int8mlp":  # as test_v2_int8_layers_match_reference: rare one-step activation rounding flips
        assert err.max().item() < 2e-2 and err.median().item() < 1e-4, (kind, err.max().item())
    else:  # test_fmt_decoder_matches_reference; test_decoder_v2_source_uses_screen_pixel_seeds (v2 on a full frame)
        assert err.max().item() < 2e-3 and err.mean().item() < 1e-4, (kind, err.max().item(), err.mean().item())


@needs("bistro-v2")
@pytest.mark.parametrize("kind", ["neural-v2", "neural-v2-fp16", *FMT_KINDS])
def test_source_matches_decoder_reference_concat4(rig, tmp_path, kind):
    d = one_material_dir(tmp_path, "bistro-v2")
    src, info = build_source(rig["r"], rig["scene"], kind, d)
    assert info["fits"] == [STEM]
    if kind in FMT_KINDS:
        assert info["requantized"] == [STEM] and "requantized preview" in info["label"]
    check_against_decoder(src, kind, src.mats[0])


@pytest.mark.skipif(not has_fits("bistro-v2x2", STEM), reason="no out/bistro-v2x2 fit")
@pytest.mark.parametrize("kind", ["neural-v2", "neural-v2-fp16", "neural-mxfp8", "neural-int4"])
def test_source_matches_decoder_reference_two_term_w1(rig, tmp_path, kind):
    """nvfp4x2 fits: FP4x2-direct in decoder v2; fake_quant(W1, "nvfp4x2") in the unpack path."""
    src, info = build_source(rig["r"], rig["scene"], kind, one_material_dir(tmp_path, "bistro-v2x2"))
    assert info["per_material"][0]["w1_fmt"] == "nvfp4x2"
    check_against_decoder(src, kind, src.mats[0])


@pytest.mark.skipif(not has_fits("smoke-bilerp4"), reason="no out/smoke-bilerp4 (short bilerp4 fit)")
@pytest.mark.parametrize("kind", ["neural-v2", "neural-v2-fp16", "neural-mxfp4", "neural-fp16"])
def test_source_matches_decoder_reference_bilerp4(rig, kind):
    src, info = build_source(rig["r"], rig["scene"], kind, OUT / "smoke-bilerp4")
    assert info["per_material"][0]["filter"] == "bilerp4"
    check_against_decoder(src, kind, src.mats[0])


@pytest.mark.skipif(not has_fits("smoke-int8mlp"), reason="no out/smoke-int8mlp (short bilerp4 + mlp_int8 fit)")
def test_source_matches_decoder_reference_int8mlp(rig):
    src, info = build_source(rig["r"], rig["scene"], "neural-v2-int8mlp", OUT / "smoke-int8mlp")
    assert info["per_material"][0]["mlp_int8"] and "INT8" in info["label"]
    check_against_decoder(src, "neural-v2-int8mlp", src.mats[0])


@pytest.mark.skipif(not has_fits("smoke-bilerp4"), reason="no out/smoke-bilerp4")
def test_int8mlp_refuses_fits_without_mlp_int8(rig):
    with pytest.raises(ValueError, match="mlp_int8"):
        build_source(rig["r"], rig["scene"], "neural-v2-int8mlp", OUT / "smoke-bilerp4")


@needs("bistro-v2")
def test_requantized_fp16_agrees_with_decoder_v2(rig, tmp_path):
    """The requantized preview starts from the NVFP4 fit's stored values, so fp16 latents decode like decoder v2."""
    d = one_material_dir(tmp_path, "bistro-v2")
    s16, _ = build_source(rig["r"], rig["scene"], "neural-fp16", d)
    s2, _ = build_source(rig["r"], rig["scene"], "neural-v2-fp16", d)
    px = one_material_batch(s16.mats[0])
    assert (sample(s16, px, 3)[0] - sample(s2, px, 3)[0]).abs().max().item() < 2e-3


@needs("bistro-v2")
def test_per_format_checkpoint_is_preferred(rig, tmp_path):
    """A <fmt>/model.pt (here: the NVFP4 run re-saved with fmt "mxfp8") is used as is, not requantized."""
    d = one_material_dir(tmp_path, "bistro-v2")
    run = OUT / "bistro-v2" / "bistro" / STEM / "m" / "shade4" / "nvfp4"
    own = d / "bistro" / STEM / "m" / "shade4" / "mxfp8"
    own.mkdir()
    ck = torch.load(run / "model.pt", weights_only=False, map_location="cpu")
    ck["fmt"] = "mxfp8"
    torch.save(ck, own / "model.pt")
    (own / "metrics.json").write_text((run / "metrics.json").read_text())
    src, info = build_source(rig["r"], rig["scene"], "neural-mxfp8", d)
    assert info["requantized"] == [] and "requantized" not in info["label"]
    assert info["per_material"][0]["ckpt"].endswith("mxfp8/model.pt")
    check_against_decoder(src, "neural-mxfp8", src.mats[0])


@needs("bistro-v2")
def test_per_format_checkpoint_with_wrong_stored_format_raises(rig, tmp_path):
    with pytest.raises(ValueError, match="trained for 'nvfp4'"):
        build_source(rig["r"], rig["scene"], "neural-mxfp8", one_material_dir(tmp_path, "bistro-v2", extra_fmt="mxfp8"))


@needs("bistro-v2")
@pytest.mark.parametrize("exact", [False, True])
def test_empty_pixel_set(rig, exact):
    src, _ = build_source(rig["r"], rig["scene"], "neural-v2", OUT / "bistro-v2", exact_seeds=exact)
    e = torch.empty(0, device="cuda")
    tex, alpha = src.sample(e.view(0, 2), e.view(0, 4), e.long(), e.long(), 3)
    assert tex.shape == (0, 9) and alpha.shape == (0,) and src.decode_ms == 0.0


@pytest.mark.skipif(not has_fits("bistro-v2", "MASTER_Wood_Painted3"), reason="no Wood_Painted3 fit in out/bistro-v2")
@pytest.mark.parametrize("kind", ["neural-v2", "neural-mxfp8"])
def test_duplicate_scene_materials_share_one_decoder(rig, tmp_path, kind):
    """BistroInterior materials 28 and 64 both use MASTER_Wood_Painted3: both are served by its fit, in one launch."""
    stem = "MASTER_Wood_Painted3"
    idx = [i for i, m in enumerate(rig["scene"].materials) if m.base_color and m.base_color.startswith(stem + "_")]
    assert len(idx) >= 2
    for exact in (False, True):
        src, info = build_source(rig["r"], rig["scene"], kind, one_material_dir(tmp_path / str(exact), "bistro-v2", stem), exact_seeds=exact)
        assert src.mats == idx and src.groups == [idx] and info["per_material"][0]["indices"] == idx
        px = one_material_batch(idx[0], n=4096)
        px["mat"][1::2] = idx[1]
        tex, _ = sample(src, px, 2)
        assert len(src._events) == 1  # one decoder launch for both materials
        uvt = torch.stack([px["uv"][:, 0], 1 - px["uv"][:, 1]], -1)
        dec = src.decoders[idx[0]]
        assert src.decoders[idx[1]] is dec
        want = src.call(dec, uvt, 2 if exact else src.kernel_frame(2, idx[1])).clamp(0, 1)
        assert torch.equal(tex, want)


# ---------------------------------------------------------------- every kind builds and samples


def fit_for(kind):
    if kind == "neural-v1":
        return "bistro-pilot"
    if kind in ("neural-v2-int8mlp", "neural-v2-int8mlp-lod"):
        return "smoke-int8mlp"
    return "smoke-bilerp4" if has_fits("smoke-bilerp4") else "bistro-v2"


@pytest.mark.parametrize("kind", SOURCE_KINDS)
def test_every_kind_builds_and_samples(rig, kind):
    fit = fit_for(kind)
    if kind.startswith("neural") and not has_fits(fit):
        pytest.skip(f"no fits in out/{fit}")
    src, info = build_source(rig["r"], rig["scene"], kind, OUT / fit)
    assert info["kind"] == kind and isinstance(info["label"], str) and info["label"]
    assert set(info["bytes"]) >= {"neural", "bc_top"} and isinstance(info["requantized"], list)
    if kind.startswith("neural"):
        assert info["fits"] and info["bytes"]["neural"] > 0 and info["bytes"]["bc_top"] > 0
    else:
        assert info["fits"] == []
    tex, alpha = sample(src, rig["px"], 1)
    assert tex.shape == (len(rig["px"]["uv"]), 9) and torch.isfinite(tex).all() and tex.min() >= 0 and tex.max() <= 1
    assert alpha is None or alpha.shape == (len(tex),)
    ms = src.decode_ms
    assert isinstance(ms, float) and (ms > 0 if kind not in ("original", "original-stf", "original-lod", "neural-ref") else ms == 0.0)


@needs("bistro-v2")
def test_v1_refuses_concat4_fits(rig, tmp_path):
    with pytest.raises(ValueError, match="bilinear"):
        build_source(rig["r"], rig["scene"], "neural-v1", one_material_dir(tmp_path, "bistro-v2"))


def test_kinds_cover_every_unpack_format():
    assert set(FMT_KINDS) == {f"neural-{f}" for f in FMT_IDS} and len(set(SOURCE_KINDS)) == len(SOURCE_KINDS) == 18
