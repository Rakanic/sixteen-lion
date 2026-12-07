"""Real-time frame path (sixteen.render.realtime, DecoderSource.sample_dense, decode_range): sync-free binning covers
every pixel once and matches the real-time sample() on valid pixels, graph replay equals the eager path, the fused TAA
agrees with renderer.TAA. Synthetic-scene tests need only a GPU; the others skip without Bistro or the fits."""

import pathlib

import numpy as np
import pytest
import torch

pytest.importorskip("nvdiffrast")

from sixteen.render.gbuffer import Camera, rasterize_gbuffer
from sixteen.render.renderer import TAA, Renderer, events_ms, jitter_at
from sixteen.render.scene import BISTRO
from sixteen.render.shade import to_display

ROOT = pathlib.Path(__file__).resolve().parents[2]
OUT = ROOT / "out"
cuda = pytest.mark.skipif(not torch.cuda.is_available(), reason="needs a GPU")
bistro = pytest.mark.skipif(not (BISTRO / "BistroInterior.cache.npz").exists() and not (BISTRO / "BistroInterior.fbx").exists(),
                            reason="Bistro not downloaded")


def has_fits(d):
    return any((OUT / d / "bistro").glob("*/m/shade4/nvfp4/model.pt"))


needs = lambda d: pytest.mark.skipif(not has_fits(d), reason=f"no fits in out/{d}")
ENTRANCE = Camera(eye=(6.5, 1.7, 4.5), target=(4.5, 1.6, -8.0), fovy=70, far=100)


def display8(rgb):
    return (to_display(rgb).flip(0).clamp(0, 1) * 255).round().byte()


@pytest.fixture(scope="module")
def rig():
    if not torch.cuda.is_available():
        pytest.skip("needs a GPU")
    if not (BISTRO / "BistroInterior.cache.npz").exists() and not (BISTRO / "BistroInterior.fbx").exists():
        pytest.skip("Bistro not downloaded")
    from sixteen.render.scene import load_scene

    scene = load_scene("BistroInterior")
    r = Renderer(scene)
    W, H = 640, 360
    gb = r.rasterize(ENTRANCE, W, H)
    return dict(scene=scene, r=r, W=W, H=H, gb=gb, srcs={})


def source(rig, kind, fit="bistro-v2", **kw):
    from sixteen.render.decoders import build_source

    key = (kind, fit, tuple(sorted(kw.items())))
    if key not in rig["srcs"]:
        rig["srcs"][key] = build_source(rig["r"], rig["scene"], kind, OUT / fit, **kw)[0]
    return rig["srcs"][key]


def dense_inputs(gb, W, H):
    n = W * H
    return gb["uv"].reshape(n, 2), gb["duv"].reshape(n, 4), gb["mat"].reshape(n)


def frame_t(f):
    from sixteen.render.realtime import frame_bits

    return torch.tensor([frame_bits(f)], dtype=torch.int32, device="cuda")


# ---------------------------------------------------------------- decode_range


def _decoders():
    from sixteen.decoder import CudaDecoderFmt, CudaDecoderV2
    from sixteen.render.neural_ref import RES, load_fit

    fit = next((OUT / d / "bistro").glob("*/m/shade4/nvfp4/model.pt") for d in ("smoke-bilerp4", "bistro-v2") if has_fits(d))
    ck = next(fit)
    v2 = CudaDecoderV2.from_checkpoint(ck)
    model, meta = load_fit(ck, "cuda")
    with torch.no_grad():
        for g, q in zip(model.latents, model.quantized_latents("nvfp4", hard=True)):
            g.copy_(q)
    model.fmt = "mxfp8"
    res = RES[meta.get("cfg", {}).get("res", "2k")]
    return [("v2", v2, lambda uv, fr: v2(uv, fr)), ("fmt", CudaDecoderFmt(model, (res, res), "mxfp8"), None)]


@cuda
@pytest.mark.skipif(not (has_fits("smoke-bilerp4") or has_fits("bistro-v2")), reason="no fits")
def test_decode_range_matches_decode_on_the_gathered_pixels():
    g = torch.Generator(device="cuda").manual_seed(1)
    n = 50_000
    uv = torch.rand(n, 2, device="cuda", generator=g)
    idx = torch.randperm(n, device="cuda", generator=g).int()
    for name, dec, _ in _decoders():
        for off, cnt, frame, xor in ((0, n, 3, 0), (1234, 7777, 9, 0x9E3779B9), (n - 5, 5, 0, 17), (100, 0, 2, 5)):
            out = torch.full((n, 9), -7.0, device="cuda")
            rng = torch.tensor([off, cnt], dtype=torch.int32, device="cuda")
            dec.decode_range(uv, idx, rng, frame_t(frame), xor, out)
            sel = idx[off : off + cnt].long()
            want = dec(uv[sel].contiguous(), frame ^ xor).clamp(0, 1) if cnt else torch.empty(0, 9, device="cuda")
            assert torch.equal(out[sel], want), (name, off, cnt)
            rest = torch.ones(n, dtype=torch.bool, device="cuda")
            rest[sel] = False
            assert (out[rest] == -7).all(), name  # rows outside the range untouched


# ---------------------------------------------------------------- sample_dense


@needs("bistro-v2")
def test_bins_cover_every_pixel_once_in_raster_order(rig):
    src = source(rig, "neural-v2")
    mat = rig["gb"]["mat"].reshape(-1)
    n = mat.numel()
    slot, idx, rng = src.bins(mat)
    k = len(src.groups)
    assert rng.shape == (k + 2, 2) and int(rng[:, 1].sum()) == n
    assert torch.equal(rng[1:, 0], torch.cumsum(rng[:, 1], 0)[:-1].int()) and int(rng[0, 0]) == 0
    assert torch.equal(torch.sort(idx.long())[0], torch.arange(n, device="cuda"))  # a permutation: every pixel once
    for s, (off, cnt) in enumerate(rng.tolist()):
        part = idx[off : off + cnt].long()
        assert (slot[part] == s).all()
        assert (part[1:] > part[:-1]).all()  # raster order within a slot (the real-time path's seeds)
    assert int(rng[k + 1, 1]) == int((mat < 0).sum())  # misses last
    assert int(rng[k, 1]) == int(((mat >= 0) & ~torch.isin(mat, torch.tensor(src.mats, device="cuda"))).sum())


DENSE_KINDS = [("neural-v2", "bistro-v2", {}), ("neural-v2", "bistro-v2", {"base_mode": "trilinear"}),
               ("neural-mxfp8", "bistro-v2", {}), ("neural-v2-int8mlp", "smoke-int8mlp", {}),
               ("original-stf", "bistro-v2", {}), ("original", "bistro-v2", {}), ("original-lod", "bistro-v2", {})]


@pytest.mark.parametrize("kind,fit,kw", DENSE_KINDS, ids=lambda x: str(x) if not isinstance(x, dict) else "-".join(map(str, x.values())))
def test_sample_dense_matches_realtime_sample_on_valid_pixels(rig, kind, fit, kw):
    from sixteen.render.realtime import supports_dense

    if kind.startswith("neural") and not has_fits(fit):
        pytest.skip(f"no fits in out/{fit}")
    src = source(rig, kind, fit, **kw)
    assert supports_dense(src)
    gb, W, H = rig["gb"], rig["W"], rig["H"]
    uv, duv, mat = dense_inputs(gb, W, H)
    sel = gb["valid"].reshape(-1).nonzero()[:, 0]
    for f in (0, 5):
        t_old, a_old = src.sample(uv[sel], duv[sel], mat[sel], sel, f)
        t_new, a_new = src.sample_dense(uv, duv, mat, frame_t(f))
        assert t_new.shape == (W * H, 9) and a_new.shape == (W * H,)
        assert torch.equal(t_new[sel], t_old) and torch.equal(a_new[sel], a_old)
    if kind.startswith("neural"):
        assert src.decode_ms > 0


@needs("bistro-v2")
def test_exact_seeds_source_has_no_dense_path(rig):
    from sixteen.render.realtime import supports_dense

    assert not supports_dense(source(rig, "neural-v2", exact_seeds=True))


# ---------------------------------------------------------------- RealtimeRenderer


@needs("bistro-v2")
@pytest.mark.parametrize("kind", ["neural-v2", "original"])
@pytest.mark.parametrize("fused", [False, True])
def test_realtime_frame_matches_render_on_the_same_gbuffer(rig, kind, fused):
    from sixteen.render.realtime import RealtimeRenderer

    src, r, W, H = source(rig, kind), rig["r"], rig["W"], rig["H"]
    rt = RealtimeRenderer(r, graphs=False, fused_shade=fused)
    rt.begin(ENTRANCE, W, H, frame=3, ambient=0.3)
    img = rt.side(src)
    ref = r.render(src, ENTRANCE, W, H, frame=3, gb=rt.gb(), timing=False, ambient=0.3)["rgb"]
    if fused:  # same math, float rounding only
        assert torch.allclose(rt.last_rgb, ref, rtol=1e-4, atol=1e-5), (rt.last_rgb - ref).abs().max()
    else:
        assert torch.equal(rt.last_rgb, ref)  # texture + shading bit-identical; the sky where nothing was hit
    d = display8(ref)
    assert (d.int() - img.int()).abs().max() <= 1 and (d != img).float().mean() < 1e-3
    gb = rt.gb()  # and the raster agrees with rasterize() up to the host-side matrices
    assert (gb["valid"] == rig["gb"]["valid"]).float().mean() > 0.999


@needs("bistro-v2")
def test_graph_replay_equals_eager(rig):
    from sixteen.render.realtime import RealtimeRenderer, RealtimeTAA

    r, W, H = rig["r"], rig["W"], rig["H"]
    sides = [source(rig, "neural-v2"), source(rig, "original-stf")]
    rts = [RealtimeRenderer(r, graphs=False), RealtimeRenderer(r, graphs=True)]
    taas = [[RealtimeTAA(0.1), RealtimeTAA(0.1)] for _ in rts]
    for f in range(6):
        cam = Camera(eye=(6.5 + 0.03 * f, 1.7, 4.5), target=ENTRANCE.target, fovy=70, far=100)
        outs = []
        for rt, ts in zip(rts, taas):
            rt.begin(cam, W, H, frame=f, jitter=jitter_at(f), ambient=0.3)
            outs.append([(rt.side(s, t).clone(), rt.last_rgb.clone()) for s, t in zip(sides, ts)] + [(rt.side(sides[0]).clone(), rt.last_rgb.clone())])
        for (ie, re), (ig, rg) in zip(*outs):
            assert torch.equal(ie, ig) and torch.equal(re, rg), f
        if f == 3:
            for ts in taas:
                ts[1].reset()
    assert rts[1].captures == 4 and rts[0].captures == 0  # G-buffer + 3 (source, TAA) pairs, then replays only
    ms = rts[1].stage_ms()
    assert ms["raster"] > 0 and len(ms["sides"]) == 3


def _quad():
    import importlib.util

    spec = importlib.util.spec_from_file_location("test_renderer_mod", pathlib.Path(__file__).with_name("test_renderer.py"))
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod.quad_scene()


@needs("bistro-v2")
def test_graph_lifecycle_resolution_change_and_eviction(rig):
    """Resolution change and back (graphs dropped and recaptured, TAA history reset) and max_graphs=1 (each switch of
    source evicts and recaptures): replay output still equals the eager path frame by frame."""
    from sixteen.render.realtime import RealtimeRenderer, RealtimeTAA

    r = rig["r"]
    srcs = [source(rig, "neural-v2"), source(rig, "original-stf")]
    rts = [RealtimeRenderer(r, graphs=False), RealtimeRenderer(r, graphs=True, max_graphs=1)]
    taas = [RealtimeTAA(0.1) for _ in rts]
    plan = [(320, 180, 0), (320, 180, 1), (320, 180, 0), (256, 144, 0), (256, 144, 0), (320, 180, 1), (320, 180, 1)]
    for f, (W, H, k) in enumerate(plan):
        cam = Camera(eye=(6.5 + 0.02 * f, 1.7, 4.5), target=ENTRANCE.target, fovy=70, far=100)
        outs = []
        for rt, t in zip(rts, taas):
            rt.begin(cam, W, H, frame=f, jitter=jitter_at(f), ambient=0.3)
            outs.append((rt.side(srcs[k], t).clone(), rt.last_rgb.clone()))
        assert outs[0][0].shape == (H, W, 3)
        assert torch.equal(outs[0][0], outs[1][0]) and torch.equal(outs[0][1], outs[1][1]), f
    assert len(rts[1].res.sides) == 1
    assert rts[1].captures == 8  # G-buffer x 3 sizes, side graphs at frames 0, 1, 2, 3, 5


@cuda
def test_fused_taa_agrees_with_taa_resolve():
    from sixteen.render.realtime import frame_params, proj_np, resolve, taa_params, view_np

    r = Renderer(_quad())
    W = H = 256
    cams = [Camera(eye=(0.03 * i, 0.02 * i, 2 - 0.02 * i), target=(0.01 * i, 0, 0), fovy=90, near=0.1, far=10) for i in range(5)]
    sig = lambda gb, f: torch.cat([gb["uv"], gb["uv"][..., :1]], -1) * (1 + 0.05 * f)  # smooth signal, changing over time
    taa = TAA(alpha=0.1)
    hist, prev = None, None
    for f, cam in enumerate(cams):
        gb = rasterize_gbuffer(r.ctx, r.sg, cam, W, H, jitter_at(f))
        img = sig(gb, f)
        want = taa.resolve(img, gb, cam, W, H)
        fpar = torch.from_numpy(frame_params(cam, W, H, f)).cuda()
        view = view_np(cam)
        tpar = torch.from_numpy(taa_params(prev, np.linalg.inv(view), 0.1)).cuda()
        got, img8 = resolve(img, gb, fpar, tpar, hist if hist is not None else torch.zeros_like(img))
        if f == 0:
            assert torch.equal(got, want)  # no history yet: the current frame
        err = (got - want).abs().max().item()
        assert err < 2e-4, (f, err)
        d = display8(want)
        assert (d.int() - img8.int()).abs().max() <= 1
        hist, prev = got, proj_np(cam, W, H) @ view


@cuda
def test_xform4_matches_matmul():
    from sixteen.render.realtime import _ext

    g = torch.Generator(device="cuda").manual_seed(0)
    pos = torch.randn(10_000, 3, device="cuda", generator=g)
    M = torch.randn(4, 4, device="cuda", generator=g)
    out = torch.empty(10_000, 4, device="cuda")
    _ext().xform4(pos, M, out)
    want = torch.cat([pos, torch.ones_like(pos[:, :1])], 1).double() @ M.double().T
    assert torch.allclose(out.double(), want, rtol=1e-5, atol=1e-5)


@cuda
def test_frame_to_host_uint8_round_trip():
    from sixteen.render.realtime import frame_to_host_uint8

    img = torch.randint(0, 256, (37, 53, 3), dtype=torch.uint8, device="cuda")
    host, ev = frame_to_host_uint8(img)
    ev.synchronize()
    assert host.is_pinned() and torch.equal(host, img.cpu())
    host2, ev = frame_to_host_uint8(img.flip(0).contiguous(), host)
    ev.synchronize()
    assert host2 is host and torch.equal(host, img.flip(0).cpu())


# ---------------------------------------------------------------- render(timing="events")


@needs("bistro-v2")
def test_render_event_timing_matches_untimed_render(rig):
    src, r, W, H = source(rig, "neural-v2"), rig["r"], rig["W"], rig["H"]
    a = r.render(src, ENTRANCE, W, H, frame=2, timing=False)
    b = r.render(src, ENTRANCE, W, H, frame=2, timing="events")
    assert torch.equal(a["rgb"], b["rgb"]) and b["ms"] == {}
    ms = events_ms(b["events"])
    assert set(ms) == {"raster", "texture", "shade", "total"} and all(v >= 0 for v in ms.values()) and ms["total"] > 0
