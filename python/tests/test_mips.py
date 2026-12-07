"""Neural mip levels (sixteen.mips): loaders, frozen shared MLP, decoder v2 at level sizes.

Fit-dependent tests use every mip checkpoint under out/*/bistro/*/m/*/nvfp4*/mip*/model.pt (tools/fit_mips.py)
and skip when there is none.
"""

import pathlib

import pytest
import torch
import torch.nn.functional as F

ROOT = pathlib.Path(__file__).resolve().parents[2]
MIP_CKPTS = sorted(ROOT.glob("out/*/bistro/*/m/*/nvfp4*/mip*/model.pt"))[:3]  # ~30 s each (shared GPUs)
cuda = pytest.mark.skipif(not torch.cuda.is_available(), reason="needs CUDA")
fits = pytest.mark.skipif(not torch.cuda.is_available() or not MIP_CKPTS, reason="needs CUDA and a mip fit (tools/fit_mips.py)")


def test_res_of():
    from sixteen.model import res_of
    from sixteen.render.neural_ref import RES

    assert [res_of(r) for r in ("1k", "2k", "4k")] == [1024, 2048, 4096]
    assert res_of(512) == 512 and res_of("256") == 256
    assert res_of({"res": "2k"}) == 2048 and res_of({"res": 1024}) == 1024 and res_of({}) == 2048
    assert RES["2k"] == 2048 and RES[512] == 512 and dict(RES) == {"1k": 1024, "2k": 2048, "4k": 4096}


def test_level_inputs_match_level0():
    """PE and latent-cell fractions at texel centres depend only on the position inside a grid cell:
    every level presents the frozen MLP the same input patterns as level 0."""
    from sixteen.model import NeuralTexture, neighbours4_wrap

    def inputs(res):
        m = NeuralTexture((res, res), 9, filter="bilerp4", w1_fmt="nvfp4")
        i = torch.arange(res)
        ys, xs = torch.meshgrid(i, i, indexing="ij")
        uv = torch.stack([(xs + 0.5) / res, (ys + 0.5) / res], -1).reshape(-1, 2)
        x = torch.cat([m.encode_pos(uv)] + [neighbours4_wrap(g.detach(), uv)[1] for g in m.latents], -1)
        return torch.unique(torch.round(x * 100).long(), dim=0)  # float32 sin of large arguments: compare at 1e-2

    u0 = inputs(1024)
    assert u0.shape[0] == 64  # 8 x 8 positions inside a grid-1 cell
    for r in (512, 256, 64):
        assert torch.equal(inputs(r), u0), r


def test_mip_target_is_renderer_pyramid():
    """Box average of the stored values, normals not renormalised, fp16 as the renderer stores it."""
    from sixteen.mips import mip_target

    torch.manual_seed(0)
    t = torch.rand(64, 64, 9)
    for L in (1, 2, 3):
        ref = F.avg_pool2d(t.permute(2, 0, 1)[None], 2**L)[0].permute(1, 2, 0).half().float()
        assert torch.allclose(mip_target(t, L), ref, atol=1e-3)
    n = mip_target(t, 2)[..., 3:6] * 2 - 1
    assert (n.norm(dim=-1) < 0.99).any()  # not renormalised


def test_level_model_shares_frozen_mlp():
    from sixteen.mips import level_model
    from sixteen.model import NeuralTexture

    m0 = NeuralTexture((256, 256), 9, filter="bilerp4", w1_fmt="nvfp4")
    grids = ((4, 16), (8, 16))
    for L in (1, 2):
        m = level_model(m0, (256, 256), grids, L, "pool")
        assert [tuple(g.shape) for g in m.latents] == [(64 >> L, 64 >> L, 16), (32 >> L, 32 >> L, 16)]
        assert all(not p.requires_grad for p in m.mlp.parameters())
        for k, v in m0.mlp.state_dict().items():
            assert torch.equal(m.mlp.state_dict()[k], v), k
        pooled = F.avg_pool2d(m0.latents[1].detach().permute(2, 0, 1)[None], 2**L)[0].permute(1, 2, 0)
        assert torch.allclose(m.latents[1].detach(), pooled)


@cuda
def test_fit_level_trains_latents_only():
    """fit_level's default path: latents move, the MLP stays level 0's bit for bit, NVFP4 fmt set."""
    from sixteen.mips import fit_level
    from sixteen.model import NeuralTexture

    torch.manual_seed(0)
    m0 = NeuralTexture((64, 64), 9, filter="bilerp4", w1_fmt="nvfp4").cuda().eval()
    m0.fmt = "nvfp4"
    ck0 = {"fmt": "nvfp4", "grids": [[4, 16], [8, 16]],
           "cfg": dict(lr_latent=1e-2, lr_mlp=2e-3, batch=1 << 12, w_texel=1.0, w_shading=4.0, scale_mode="max")}
    ref0 = torch.rand(64, 64, 9, device="cuda")
    mlp0 = {k: v.clone() for k, v in m0.mlp.state_dict().items()}
    m, tgt, info = fit_level(m0, ck0, ref0, 1, steps=20, init="pool")
    assert tgt.shape == (32, 32, 9) and m.fmt == "nvfp4" and info["final_loss"] > 0
    for k, v in m.mlp.state_dict().items():
        assert torch.equal(v, mlp0[k]) and torch.equal(m0.mlp.state_dict()[k], mlp0[k]), k
    pooled = F.avg_pool2d(m0.latents[0].detach().permute(2, 0, 1)[None], 2)[0].permute(1, 2, 0)
    assert not torch.allclose(m.latents[0].detach(), pooled)


@cuda
@pytest.mark.parametrize("res", [1024, 512, 256])
def test_v2_level_sizes_match_reference(res):
    """Decoder v2 at level sizes (texture W, H and grids 1/2^L of level 0), random latents."""
    from sixteen.decoder import CudaDecoderV2
    from sixteen.model import NeuralTexture

    torch.manual_seed(0)
    m = NeuralTexture((res, res), 9, filter="bilerp4", w1_fmt="nvfp4")
    with torch.no_grad():
        for g in m.latents:
            g.normal_(0, 0.7)
    dec = CudaDecoderV2(m, (res, res))
    uv = torch.rand(1 << 18, 2, device="cuda")
    ref = dec.reference(uv, 5)
    for mode in ("fp16", "fp4"):
        assert (dec(uv, 5, mode=mode) - ref).abs().max().item() < 1e-3, mode


@fits
@pytest.mark.parametrize("ckpt", MIP_CKPTS, ids=lambda p: "/".join(p.parts[-6:-1]))
def test_mip_checkpoint_decodes(ckpt):
    """A fitted level loads through the level-0 paths, at its own size, with level 0's MLP bit for bit."""
    from sixteen.decoder import CudaDecoderV2
    from sixteen.render.neural_ref import load_fit

    ck = torch.load(ckpt, weights_only=False, map_location="cpu")
    ck0 = torch.load(ckpt.parents[1] / "model.pt", weights_only=False, map_location="cpu")  # <...>/nvfp4/model.pt
    L, res = ck["cfg"]["mip_level"], ck["cfg"]["res"]
    assert isinstance(res, int) and res == {"1k": 1024, "2k": 2048, "4k": 4096}[ck0["cfg"]["res"]] >> L
    for k, v in ck0["state"].items():
        if k.startswith("mlp."):
            assert torch.equal(ck["state"][k], v), k
    dec = CudaDecoderV2.from_checkpoint(ckpt)
    assert (dec.W, dec.H) == (res, res)
    assert [g["w"] for g in dec.grids] == [res // s for s, _ in ck["grids"]]
    torch.manual_seed(0)
    uv = torch.rand(1 << 18, 2, device="cuda")
    for frame in (0, 7):
        ref = dec.reference(uv, frame)
        for mode in ("fp16", "fp4"):
            # Trained fits reach slightly past the 1e-3 of the random-latent tests (test_decoder.py) in fp16
            # activations: the level-0 Main_Door bilerp4 fit itself has max 1.2e-3, mean 5e-5 (its mips:
            # max <= 1.5e-3, mean 5e-5). Bound the mean tightly, the max loosely.
            err = (dec(uv, frame, mode=mode) - ref).abs()
            assert err.mean().item() < 1e-4 and err.max().item() < 3e-3, (mode, frame, err.mean().item(), err.max().item())
    model, meta = load_fit(ckpt)
    assert model.grid_shapes[0][:2] == (res // ck["grids"][0][0],) * 2 and meta["level"] == L
