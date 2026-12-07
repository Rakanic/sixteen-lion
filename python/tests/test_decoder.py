"""CUDA decoder vs PyTorch reference on the same STF taps (needs a GPU and a trained NVFP4 checkpoint)."""

import pathlib

import pytest
import torch

ROOT = pathlib.Path(__file__).resolve().parents[2]
CKPTS = sorted(ROOT.glob("out/*/*/m/*/nvfp4*/model.pt")) + sorted(ROOT.glob("out/*/bistro/*/m/*/nvfp4*/model.pt"))

pytestmark = pytest.mark.skipif(not torch.cuda.is_available() or not CKPTS, reason="needs CUDA and an NVFP4 checkpoint")


def first_bilinear(paths):
    """Decoder v1 runs bilinear models only; other fits (concat4, bilerp4) can sort first under out/."""
    for p in paths:
        if torch.load(p, weights_only=False, map_location="cpu")["cfg"].get("filter", "bilinear") == "bilinear":
            return p
    pytest.skip("needs a bilinear NVFP4 checkpoint")


@pytest.fixture(scope="module")
def dec():
    from sixteen.decoder import CudaDecoder

    return CudaDecoder.from_checkpoint(first_bilinear(CKPTS))


def test_packing_matches_quantizer(dec):
    from sixteen.quant import nvfp4_quant

    for g, lat in zip(dec.grids, dec.model.latents):
        assert torch.equal(g["deq"], nvfp4_quant(lat.detach()))


def test_stf_taps_unbiased():
    from sixteen.decoder import stf_texels

    # A point 30 % of the way from texel 0's center to texel 1's: tap 1 should be picked ~30 % of the time.
    n = 200000
    uv = torch.tensor([[(0.5 + 0.3) / 8, 0.5 / 8]]).repeat(n, 1)
    seeds = torch.randint(0, 2**32, (n,), dtype=torch.int64)
    t = stf_texels(uv, 8, 8, seeds)
    assert abs((t == 1).float().mean().item() - 0.3) < 0.01
    assert set(t.unique().tolist()) <= {0, 1}


def test_kernel_matches_reference(dec):
    torch.manual_seed(0)
    uv = torch.rand(1 << 20, 2, device="cuda")
    for frame in (0, 7):
        out = dec(uv, frame)
        ref16 = dec.reference(uv, frame, half=True)
        ref32 = dec.reference(uv, frame)
        assert (out - ref16).abs().max().item() < 2e-2  # same taps, fp16 math in both
        assert (out - ref32).abs().mean().item() < 2e-3


@pytest.mark.skipif(not torch.cuda.is_available(), reason="needs CUDA")
def test_v2_both_paths_match_reference():
    from sixteen.decoder import CudaDecoderV2
    from sixteen.model import NeuralTexture

    torch.manual_seed(0)
    m = NeuralTexture((2048, 2048), 9, filter="concat4", w1_fmt="nvfp4")
    with torch.no_grad():
        for g in m.latents:
            g.normal_(0, 0.7)
    dec = CudaDecoderV2(m, (2048, 2048))
    uv = torch.rand(1 << 18, 2, device="cuda")
    ref = dec.reference(uv, 5)
    for fp4 in (False, True):
        assert (dec(uv, 5, fp4=fp4) - ref).abs().max().item() < 1e-3


@pytest.mark.skipif(not torch.cuda.is_available(), reason="needs CUDA")
def test_v2_two_term_weights_match_reference():
    from sixteen.decoder import CudaDecoderV2
    from sixteen.model import NeuralTexture

    torch.manual_seed(0)
    m = NeuralTexture((2048, 2048), 9, filter="concat4", w1_fmt="nvfp4x2")
    with torch.no_grad():
        for g in m.latents:
            g.normal_(0, 0.7)
    dec = CudaDecoderV2(m, (2048, 2048))
    uv = torch.rand(1 << 18, 2, device="cuda")
    ref = dec.reference(uv, 5)
    for mode in ("fp16", "fp4x2"):
        assert (dec(uv, 5, mode=mode) - ref).abs().max().item() < 1e-3


@pytest.mark.skipif(not torch.cuda.is_available(), reason="needs CUDA")
@pytest.mark.parametrize("w1", ["nvfp4", "nvfp4x2"])
def test_v2_bilerp4_matches_reference(w1):
    """bilerp4: bilinear weights folded into the texel block scales (E4M3) match the PyTorch model."""
    from sixteen.decoder import CudaDecoderV2
    from sixteen.model import NeuralTexture

    torch.manual_seed(0)
    m = NeuralTexture((2048, 2048), 9, filter="bilerp4", w1_fmt=w1)
    with torch.no_grad():
        for g in m.latents:
            g.normal_(0, 0.7)
    dec = CudaDecoderV2(m, (2048, 2048))
    uv = torch.rand(1 << 18, 2, device="cuda")
    ref = dec.reference(uv, 5)
    for mode in ("fp16", "fp4x2" if w1 == "nvfp4x2" else "fp4"):
        assert (dec(uv, 5, mode=mode) - ref).abs().max().item() < 1e-3, mode


@pytest.mark.skipif(not torch.cuda.is_available(), reason="needs CUDA")
@pytest.mark.parametrize("fmt", ["fp16", "mxint8", "mxfp8", "mxfp6", "mxfp4", "int8", "int4"])
@pytest.mark.parametrize("filt", ["bilerp4", "concat4"])
def test_fmt_decoder_matches_reference(fmt, filt):
    from sixteen.decoder import CudaDecoderFmt
    from sixteen.model import NeuralTexture

    torch.manual_seed(0)
    m = NeuralTexture((2048, 2048), 9, filter=filt)
    with torch.no_grad():
        for g in m.latents:
            g.normal_(0, 0.7)
    dec = CudaDecoderFmt(m, (2048, 2048), fmt)
    uv = torch.rand(1 << 18, 2, device="cuda")
    ref = dec.reference(uv, 5)
    assert (dec(uv, 5) - ref).abs().max().item() < 2e-3, fmt


@pytest.mark.skipif(not torch.cuda.is_available(), reason="needs CUDA")
@pytest.mark.parametrize("w1,filt", [("nvfp4", "bilerp4"), ("nvfp4x2", "bilerp4"), ("nvfp4", "concat4")])
def test_v2_int8_layers_match_reference(w1, filt):
    """INT8 decoder: layers 2-3 as int8 MMAs (weights per neuron, activations per layer) match the QAT model."""
    from sixteen.decoder import CudaDecoderV2
    from sixteen.model import NeuralTexture

    torch.manual_seed(0)
    m = NeuralTexture((2048, 2048), 9, filter=filt, w1_fmt=w1, mlp_int8=True).cuda()
    with torch.no_grad():
        for g in m.latents:
            g.normal_(0, 0.7)
    m.fmt = "nvfp4"
    m(torch.rand(1 << 16, 2, device="cuda"))  # sets the activation scales (training mode, grad enabled)
    dec = CudaDecoderV2(m, (2048, 2048))
    uv = torch.rand(1 << 18, 2, device="cuda")
    ref = dec.reference(uv, 5)
    for mode in ("fp16", "fp4x2" if w1 == "nvfp4x2" else "fp4"):
        err = (dec(uv, 5, mode=mode) - ref).abs()
        # an activation exactly at a rounding midpoint can round differently (fp32 order of operations):
        # one int8 step of one activation, so allow rare small outliers but require a tight median
        assert err.max().item() < 2e-2 and err.median().item() < 1e-4, (mode, err.max().item(), err.median().item())


@pytest.mark.skipif(not torch.cuda.is_available(), reason="needs CUDA")
def test_v2_footprint_filtering_matches_reference():
    """Per-pixel footprint (minification): the kernel's jittered texel choice matches PyTorch bit for bit."""
    from sixteen.decoder import CudaDecoderV2
    from sixteen.model import NeuralTexture

    torch.manual_seed(0)
    m = NeuralTexture((2048, 2048), 9, filter="bilerp4", w1_fmt="nvfp4")
    with torch.no_grad():
        for g in m.latents:
            g.normal_(0, 0.7)
    dec = CudaDecoderV2(m, (2048, 2048))
    uv = torch.rand(1 << 18, 2, device="cuda")
    fp = torch.rand(uv.shape[0], device="cuda") * 16  # 0-16 texels, includes magnification (< 1)
    ref = dec.reference(uv, 3, footprint=fp)
    for mode in ("fp16", "fp4"):
        assert (dec(uv, 3, mode=mode, footprint=fp) - ref).abs().max().item() < 1e-3, mode
