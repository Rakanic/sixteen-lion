"""GPU LDR-FLIP (sixteen.flip_torch) against the CPU flip_evaluator, and magma_rgb against matplotlib."""
from pathlib import Path

import numpy as np
import pytest
import torch

flip = pytest.importorskip("flip_evaluator")
pytestmark = pytest.mark.skipif(not torch.cuda.is_available(), reason="needs CUDA")

from sixteen.flip_torch import DEFAULT_PPD, flip_error, magma_rgb  # noqa: E402

ROOT = Path(__file__).resolve().parents[2]
RENDERS = ROOT / "results/renderer/neural-compare-v2"


def _compare(ref: np.ndarray, test: np.ndarray, ppd=None):
    params = {} if ppd is None else {"ppd": ppd}
    e_cpu, mean_cpu, _ = flip.evaluate(ref, test, "LDR", applyMagma=False, parameters=params)
    e_cpu = e_cpu[..., 0]
    e_gpu = flip_error(torch.from_numpy(ref).cuda(), torch.from_numpy(test).cuda(), ppd=ppd)
    assert e_gpu.shape == ref.shape[:2] and e_gpu.dtype == torch.float32 and e_gpu.is_cuda
    mean_gpu = float(e_gpu.mean())
    d = np.abs(e_cpu - e_gpu.cpu().numpy())
    # The mean flip.evaluate returns is accumulated in float32 and is itself off from its own map's exact mean by
    # up to ~1e-4 relative at 1280x720; compare the map means exactly and the returned mean loosely.
    assert abs(mean_gpu - mean_cpu) <= 1e-3 * max(mean_cpu, 1e-3), (mean_cpu, mean_gpu)
    return d, float(e_cpu.astype(np.float64).mean()), mean_gpu


def _assert_parity(d, mean_cpu, mean_gpu, px_max=2e-3, px_mean=3e-5, mean_rel=5e-4):
    """Both implementations run in float32; per-pixel differences are rounding, amplified by the 0.7 / 0.5 powers.
    Worst case is a pixel whose colour difference is a CSF tail of ~1e-6 (just inside/outside the RGB clamp) raised
    to 1 - feature with the feature term near 1: there float64 differs from both float32 versions by ~1e-4."""
    assert abs(mean_gpu - mean_cpu) <= mean_rel * max(mean_cpu, 1e-2), (mean_cpu, mean_gpu)
    assert d.mean() <= px_mean, d.mean()
    assert d.max() <= px_max, d.max()


@pytest.mark.parametrize("sigma", [0.0, 0.005, 0.02, 0.1, 0.3])
def test_noise_pairs(sigma):
    rng = np.random.default_rng(int(sigma * 1000))
    ref = rng.random((123, 171, 3), dtype=np.float32)  # non-square, odd sizes
    test = np.clip(ref + sigma * rng.standard_normal(ref.shape), 0, 1).astype(np.float32)
    _assert_parity(*_compare(ref, test))


def test_constant_colours():
    ref = np.full((40, 70, 3), 0.3, np.float32)
    test = np.full((40, 70, 3), [0.5, 0.2, 0.7], np.float32)
    _assert_parity(*_compare(ref, test))


def _patterns():
    h, w = 96, 160
    yy, xx = np.mgrid[:h, :w]
    vert = np.where(xx < w // 3, 0.1, 0.9)[..., None].repeat(3, -1)  # vertical edge
    horz = np.where(yy < h // 2, 0.2, 0.8)[..., None].repeat(3, -1)  # horizontal edge
    dots = np.full((h, w, 3), 0.5)
    dots[10::17, 7::23] = [1.0, 0.0, 0.2]  # isolated points
    ramp = np.stack([xx / w, yy / h, 0.5 + 0.0 * xx], -1)
    return dict(vert=vert, horz=horz, dots=dots, ramp=ramp)


@pytest.mark.parametrize("a,b", [("vert", "horz"), ("vert", "dots"), ("dots", "ramp"), ("horz", "ramp")])
def test_edge_point_patterns(a, b):
    p = _patterns()
    _assert_parity(*_compare(p[a].astype(np.float32), p[b].astype(np.float32)))


def test_shifted_edge_feature_term():
    # Same colours, one-pixel shift: the error is driven by the edge detector, with the edge near the image border.
    h, w = 80, 120
    xx = np.mgrid[:h, :w][1]
    ref = np.where(xx < 4, 0.0, 1.0)[..., None].repeat(3, -1).astype(np.float32)
    test = np.where(xx < 5, 0.0, 1.0)[..., None].repeat(3, -1).astype(np.float32)
    _assert_parity(*_compare(ref, test))


def _load(name):
    from PIL import Image
    return np.asarray(Image.open(RENDERS / name).convert("RGB"), np.float32) / 255.0


@pytest.mark.skipif(not (RENDERS / "reference.jpg").exists(), reason="renders not present")
@pytest.mark.parametrize("ppd", [None, 30.0, 120.0])
def test_real_render(ppd):
    d, mc, mg = _compare(_load("reference.jpg"), _load("neural.jpg"), ppd=ppd)
    print(f"\nrender ppd={ppd or DEFAULT_PPD:.2f}: mean FLIP cpu {mc:.6f} gpu {mg:.6f} "
          f"(rel {abs(mg - mc) / mc:.1e}); per-pixel |diff| max {d.max():.1e} mean {d.mean():.1e}")
    _assert_parity(d, mc, mg, px_max=2e-4, px_mean=2e-6, mean_rel=1e-5)


def test_half_input_and_range():
    ref = torch.rand(64, 96, 3, device="cuda", generator=torch.Generator("cuda").manual_seed(0))
    test = (ref + 0.1 * torch.randn_like(ref)).clamp(0, 1)
    e = flip_error(ref.half(), test.half())
    assert e.dtype == torch.float32 and e.shape == (64, 96)
    assert float(e.min()) >= 0 and float(e.max()) <= 1


@pytest.mark.parametrize("vmax", [1.0, 0.1])
def test_magma_matches_matplotlib(vmax):
    import matplotlib
    cmap = matplotlib.colormaps["magma"]
    ramp = np.linspace(-0.05, 1.05, 4099, dtype=np.float32) * vmax
    err = torch.from_numpy(ramp.reshape(1, -1)).cuda()
    out = magma_rgb(err, vmax)
    assert out.dtype == torch.uint8 and out.shape == (1, ramp.size, 3) and out.is_cuda
    x = np.clip(ramp, 0, vmax) / np.float32(vmax)
    want = cmap(x, bytes=True)[:, :3]
    np.testing.assert_array_equal(out[0].cpu().numpy(), want)


def test_timing_report():
    """Median GPU time (CUDA events; the GPU is shared, so this is indicative only)."""
    for h, w in [(720, 1280), (1080, 1920)]:
        g = torch.Generator("cuda").manual_seed(0)
        ref = torch.rand(h, w, 3, device="cuda", generator=g)
        test = (ref + 0.05 * torch.randn(h, w, 3, device="cuda", generator=g)).clamp(0, 1)
        for _ in range(5):
            flip_error(ref, test)
        ts = []
        for _ in range(30):
            s, e = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
            s.record()
            magma_rgb(flip_error(ref, test), 0.1)
            e.record()
            torch.cuda.synchronize()
            ts.append(s.elapsed_time(e))
        print(f"\n{w}x{h}: flip_error + magma_rgb median {np.median(ts):.2f} ms")
        assert np.median(ts) < 100.0
