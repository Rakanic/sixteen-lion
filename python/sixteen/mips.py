"""Neural mip levels: per-level latent grids decoded by the frozen, shared level-0 MLP.

Level L of a fitted texture (H x W) is a new NeuralTexture of size (H >> L, W >> L) with the same grid
configuration (downsample factors relative to its own size, so 1/4^L of the latents) and the level-0
MLP copied in and frozen: only the latents are trained, with the level-0 fit's loss (texel + shading
weights) and NVFP4 QAT. The target is level L of the box pyramid the renderer builds from a material
tensor (sixteen.render.textures.pyramid, as TensorSet does for the neural-ref source): 2x2 averages of
the stored values (albedo sRGB-encoded, normals encoded n*0.5+0.5 and NOT renormalised; shading
renormalises), rounded to fp16.

The positional encoding and the latent-cell fractions depend only on the position inside a grid-0
cell, so at level-L texel centres the frozen MLP sees exactly the inputs it saw at level 0. A level
checkpoint has the level-0 format with cfg["res"] the level size as an int (see sixteen.model.res_of),
so CudaDecoderV2.from_checkpoint / load_fit decode it at that size unchanged.

    from sixteen.mips import fit_mip_levels
    fit_mip_levels("out/bistro-bilerp4/bistro/MASTER_Bistro_Main_Door/m/shade4/nvfp4/model.pt", levels=(1, 2, 3))
    # -> .../nvfp4/mip1/{model.pt, metrics.json}, mip2/, mip3/

CLI: tools/fit_mips.py.
"""

import json
import math
import pathlib
import time

import torch
import torch.nn.functional as F

from .data import load_material
from .model import NeuralTexture, res_of
from .render.textures import pyramid
from .shading import ggx_radiance, random_hemisphere, tonemap
from .train import evaluate, evaluate_decoded

# Chosen on MASTER_Bistro_Main_Door level 1 (results in tools/fit_mips.py's docstring): QAT from the first step
# (the frozen MLP was trained against quantized latents), warm start from pooled level-0 latents, and 1e-2 for
# the latents throughout (lr x 0.3 in the QAT phase, as train()); quality plateaus by ~3000 steps.
MIP_DEFAULTS = dict(
    steps=3000,
    init="pool",  # "pool": 2^L x 2^L average of the level-0 latents (cell centres align); "random": as NeuralTexture
    qat_start=0.0,  # fraction of steps in full precision before NVFP4 QAT (level 0: 0.7)
    lr=1e-2 / 0.3,  # latent learning rate before the QAT-phase x0.3; None = the level-0 cfg's lr_latent
)


def load_checkpoint(ckpt, device="cuda"):
    """Any fit checkpoint (level 0 or a mip level) -> (NeuralTexture in eval mode with the stored fmt, ckpt dict)."""
    ck = torch.load(ckpt, weights_only=False, map_location="cpu")
    cfg = ck["cfg"]
    r = res_of(cfg)
    model = NeuralTexture((r, r), 9, grids=[tuple(g) for g in ck["grids"]], hidden=cfg["hidden"], layers=cfg["layers"],
                          filter=cfg.get("filter", "bilinear"), w1_fmt=cfg.get("w1_fmt"), mlp_int8=cfg.get("mlp_int8", False))
    model.load_state_dict(ck["state"])
    model.fmt = ck["fmt"]
    model.scale_choice = [None] * len(model.latents) if cfg.get("scale_mode", "max") == "max" else ck["scale_choice"]
    return model.to(device).eval(), ck


def mip_target(ref, level):
    """Level `level` of the renderer's box pyramid of a [H, W, 9] material tensor, as float32."""
    return pyramid(ref)[level].float()


def latent_bytes(model):
    """Stored NVFP4 latent bytes: 8 code bytes + 1 E4M3 scale per texel (16 channels), one fp32 scale per grid."""
    return sum(g.shape[0] * g.shape[1] * (g.shape[2] // 2 + g.shape[2] // 16) + 4 for g in model.latents)


def level_model(model0, res0, grids, level, init="pool"):
    """A NeuralTexture for level `level` of a (res0) texture sharing model0's MLP (copied, frozen); latents per `init`."""
    H, W = res0[0] >> level, res0[1] >> level
    for s, _ in grids:
        assert H % s == 0 and W % s == 0 and H // s >= 1, f"level {level}: {H}x{W} not divisible by grid factor {s}"
    m = NeuralTexture((H, W), model0.mlp[-1].out_features, grids=grids, hidden=model0.mlp[0].out_features,
                      layers=sum(isinstance(x, torch.nn.Linear) for x in model0.mlp) - 1, filter=model0.filter,
                      w1_fmt=model0.w1_fmt, mlp_int8=model0.mlp_int8).to(model0.latents[0].device)
    m.mlp.load_state_dict(model0.mlp.state_dict())
    if model0.mlp_int8:
        m.act_scale.copy_(model0.act_scale)
    m.mlp.requires_grad_(False)
    if init == "pool":
        with torch.no_grad():
            for g, g0 in zip(m.latents, model0.latents):
                f = 2**level
                p = F.avg_pool2d(g0.detach().permute(2, 0, 1)[None], f)[0].permute(1, 2, 0)
                assert p.shape == g.shape
                g.copy_(p)
    else:
        assert init == "random", init
    return m.eval()  # eval: the frozen MLP's INT8 activation scales must not move (NeuralTexture.forward EMA)


def fit_level(model0, ck0, ref0, level, steps=MIP_DEFAULTS["steps"], init=MIP_DEFAULTS["init"],
              qat_start=MIP_DEFAULTS["qat_start"], lr=MIP_DEFAULTS["lr"], seed=0, log_every=0, train_mlp=False):
    """Train level `level`'s latents against pyramid(ref0)[level] with model0's MLP frozen.

    train_mlp=True (ablation only, not a shared-MLP mip): also fine-tune the level's copy of the MLP
    (level-0 cfg's lr_mlp, same schedule), to separate the frozen MLP's limit from the latent budget.

    -> (model, target [h, w, 9], info dict with train_s, final_loss, sensitivity).
    """
    cfg, fmt = ck0["cfg"], ck0["fmt"]
    if cfg.get("scale_mode", "max") != "max":
        raise NotImplementedError("mip fitting supports scale_mode 'max' (the bistro fits) only")
    torch.manual_seed(seed)
    dev = model0.latents[0].device
    grids = [tuple(g) for g in ck0["grids"]]
    target = mip_target(ref0, level).to(dev)
    H, W, C = target.shape
    model = level_model(model0, ref0.shape[:2], grids, level, init)
    flat = target.view(-1, C)
    lr0 = cfg["lr_latent"] if lr is None else lr
    groups = [{"params": list(model.latents.parameters()), "lr": lr0}]
    if train_mlp:
        model.mlp.requires_grad_(True)
        groups.append({"params": list(model.mlp.parameters()), "lr": cfg["lr_mlp"]})
    opt = torch.optim.Adam(groups)
    base_lrs = [g["lr"] for g in groups]
    qat_step = int(qat_start * steps)
    model.fmt = fmt if qat_step == 0 else None
    full = H * W <= cfg["batch"]  # small levels: every texel every step instead of sampling with replacement
    sens = [torch.zeros_like(g) for g in model.latents]
    t0 = time.time()
    for step in range(steps):
        if step == qat_step:
            model.fmt = fmt
            for acc in sens:
                acc.zero_()
        s0, s1 = (0, qat_step) if step < qat_step else (qat_step, steps)
        f = 0.5 * (1 + math.cos(math.pi * (step - s0) / max(1, s1 - s0)))
        for g, b in zip(opt.param_groups, base_lrs):
            g["lr"] = b * (0.02 + 0.98 * f) * (0.3 if step >= qat_step else 1.0)
        idx = torch.arange(H * W, device=dev) if full else torch.randint(0, H * W, (cfg["batch"],), device=dev)
        uv = torch.stack([(idx % W + 0.5) / W, (idx // W + 0.5) / H], dim=-1)
        tgt = flat[idx]
        pred = model(uv)
        loss = cfg["w_texel"] * (pred - tgt).pow(2).mean()
        if cfg["w_shading"] > 0:
            l = random_hemisphere(idx.shape[0], dev)
            v = random_hemisphere(idx.shape[0], dev)
            loss = loss + cfg["w_shading"] * (tonemap(ggx_radiance(pred, l, v)) - tonemap(ggx_radiance(tgt, l, v))).pow(2).mean()
        opt.zero_grad(set_to_none=True)
        loss.backward()
        with torch.no_grad():
            for acc, g in zip(sens, model.latents):
                acc += g.grad.detach() ** 2
        opt.step()
        if log_every and (step % log_every == 0 or step == steps - 1):
            print(f"    level {level} step {step}: loss {loss.item():.3e}", flush=True)
    torch.cuda.synchronize()
    model.fmt = fmt
    return model, target, dict(train_s=time.time() - t0, final_loss=loss.item(), sensitivity=sens)


def eval_cfg(cfg, level):
    """cfg with the image crop scaled to level `level` (the same texture region)."""
    y, x, n = cfg.get("crop", (768, 768, 256))
    return {**cfg, "crop": (y >> level, x >> level, max(n >> level, 1))}


@torch.no_grad()
def baselines(model0, ref0, level, cfg, dec0=None):
    """Level-0 model without mip latents, scored against pyramid(ref0)[level] like a fitted level:

    filtered          decode every level-0 texel, clamp, box-pyramid (what neural-ref's TensorSet samples; the ideal)
    point             one level-0 texel per level-L texel (texel (s/2, s/2) of each s x s block, s = 2^L): what the
                      decoder returns at level 0 with no footprint, aliased
    point_offlattice  the model evaluated at the level-L texel centres themselves, which fall between level-0 texel
                      centres (PE phases and cell fractions the level-0 fit never saw)
    """
    H0, W0, _ = ref0.shape
    tgt = mip_target(ref0, level).to(ref0.device)
    if dec0 is None:
        dec0 = model0.decode_image(H0, W0, model0.fmt).clamp(0, 1)
    s = 2**level
    out = {}
    imgs = {
        "filtered": pyramid(dec0)[level].float(),
        "point": dec0[s // 2 :: s, s // 2 :: s],
        "point_offlattice": model0.decode_image(H0 >> level, W0 >> level, model0.fmt).clamp(0, 1),
    }
    for k, img in imgs.items():
        out[k] = evaluate_decoded(img, tgt, cfg)
    return out


def fit_mip_levels(ckpt, levels=(1, 2, 3), out_root=None, skip_existing=True, with_baselines=True, device="cuda",
                   verbose=True, **kw):
    """Fit neural mip levels for one level-0 checkpoint; writes <out_root>/mip<L>/{model.pt, metrics.json, crops}.

    out_root defaults to the checkpoint's directory. Levels whose metrics.json exists are skipped
    (skip_existing). kw: MIP_DEFAULTS (steps, init, qat_start, lr) and seed, log_every. Returns {level: metrics}.
    """
    ckpt = pathlib.Path(ckpt)
    out_root = ckpt.parent if out_root is None else pathlib.Path(out_root)
    opts = {**MIP_DEFAULTS, **kw}
    meta0 = json.loads((ckpt.parent / "metrics.json").read_text())
    model0, ck0 = load_checkpoint(ckpt, device)
    cfg0, fmt = ck0["cfg"], ck0["fmt"]
    material = meta0["material"]
    todo = [L for L in levels if not (skip_existing and (out_root / f"mip{L}" / "metrics.json").exists())]
    results = {}
    if not todo:
        return results
    ref0 = load_material(material, cfg0["res"]).permute(1, 2, 0).contiguous().to(device)
    assert ref0.shape[:2] == (res_of(cfg0), res_of(cfg0)), (ref0.shape, cfg0["res"])
    dec0 = model0.decode_image(ref0.shape[0], ref0.shape[1], fmt).clamp(0, 1) if with_baselines else None
    bytes0 = latent_bytes(model0)
    for L in todo:
        if verbose:
            print(f"  {material} level {L} ({ref0.shape[0] >> L}^2)", flush=True)
        model, target, info = fit_level(model0, ck0, ref0, L, **opts)
        out = out_root / f"mip{L}"
        out.mkdir(parents=True, exist_ok=True)
        cfg = {**cfg0, "res": int(target.shape[0]), "mip_level": L, "mip_of": str(ckpt),
               "mip_steps": opts["steps"], "mip_init": opts["init"], "mip_qat_start": opts["qat_start"],
               "mip_lr": opts["lr"] if opts["lr"] is not None else cfg0["lr_latent"]}
        torch.save({"state": model.state_dict(), "fmt": fmt, "scale_choice": model.scale_choice,
                    "sensitivity": info["sensitivity"], "grids": ck0["grids"], "cfg": cfg}, out / "model.pt")
        ecfg = eval_cfg(cfg, L)
        m = evaluate(model, target, fmt, ecfg, out)
        h, w = target.shape[:2]
        bits = model.storage_bits(fmt)
        nbytes = latent_bytes(model)
        m.update(
            material=material, fmt=fmt, grids=ck0["grids"], level=L, res=[h, w], loss=meta0.get("loss"),
            scale_mode=cfg0.get("scale_mode", "max"),
            bpp_latent=bits["latent_bits"] / (h * w),  # per level-L texel
            bpp_latent_of_level0=bits["latent_bits"] / (ref0.shape[0] * ref0.shape[1]),  # added bits per level-0 texel
            latent_bytes=nbytes, latent_bytes_level0=bytes0, latent_ratio=nbytes / bytes0,
            mlp_bits_added=0.0,  # the MLP is level 0's
            train_s=info["train_s"], final_loss=info["final_loss"],
            cfg={k: v for k, v in cfg.items() if k != "crop"},
        )
        if with_baselines:
            m["baselines"] = baselines(model0, ref0, L, ecfg, dec0)
        (out / "metrics.json").write_text(json.dumps(m, indent=1))
        if verbose:
            line = f"    texel {m['psnr_texel']:.2f} dB  FLIP {m['flip']:.4f}  ({m['train_s']:.0f} s)"
            if with_baselines:
                b = m["baselines"]
                line += "  | filtered {:.2f} dB {:.4f}  point {:.2f} dB {:.4f}".format(
                    b["filtered"]["psnr_texel"], b["filtered"]["flip"], b["point"]["psnr_texel"], b["point"]["flip"])
            print(line, flush=True)
        results[L] = m
    return results
