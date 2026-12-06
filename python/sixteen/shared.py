"""Shared decoder: one MLP for a set of materials, one pair of latent grids per material.

Each step draws a batch from every material and sums their losses, so a material
gets the same number of steps and samples as in a per-material run. A scene then
stores its latents plus one decoder. Every material is evaluated with the shared
MLP, exactly as train.evaluate does for a per-material model, and is saved as its
own checkpoint (the shared MLP repeated) so the CUDA decoder loads it unchanged.

    python -m sixteen.shared configs/shared.yaml
"""

import argparse
import json
import math
import pathlib
import time

import torch
import yaml

from .data import load_material
from .model import NeuralTexture
from .shading import ggx_radiance, random_hemisphere, tonemap
from .train import DEFAULTS, evaluate

ROOT = pathlib.Path(__file__).resolve().parents[2]


def train_shared(materials, fmt, grids, out_dir, device="cuda", **kw):
    cfg = {**DEFAULTS, **kw}
    torch.manual_seed(cfg["seed"])
    refs = [load_material(m, cfg["res"]).permute(1, 2, 0).contiguous().to(device) for m in materials]
    H, W, C = refs[0].shape
    models = [NeuralTexture((H, W), C, grids=grids, hidden=cfg["hidden"], layers=cfg["layers"], filter=cfg["filter"],
                            w1_fmt=cfg["w1_fmt"]).to(device) for _ in materials]
    for m in models[1:]:
        m.mlp = models[0].mlp  # one decoder for all materials
    lat = [p for m in models for p in m.latents.parameters()]
    opt = torch.optim.Adam([{"params": lat, "lr": cfg["lr_latent"]}, {"params": models[0].mlp.parameters(), "lr": cfg["lr_mlp"]}])
    base_lrs = [g["lr"] for g in opt.param_groups]
    steps, qat_step = cfg["steps"], int(cfg["qat_start"] * cfg["steps"])
    t0 = time.time()
    for step in range(steps):
        if step == qat_step:
            for m in models:
                m.fmt = fmt
        s0, s1 = (0, qat_step) if step < qat_step else (qat_step, steps)
        f = 0.5 * (1 + math.cos(math.pi * (step - s0) / max(1, s1 - s0)))
        for g, lr in zip(opt.param_groups, base_lrs):
            g["lr"] = lr * (0.02 + 0.98 * f) * (0.3 if step >= qat_step else 1.0)
        loss = 0.0
        for m, ref in zip(models, refs):
            idx = torch.randint(0, H * W, (cfg["batch"],), device=device)
            uv = torch.stack([(idx % W + 0.5) / W, (idx // W + 0.5) / H], dim=-1)
            target = ref.view(-1, C)[idx]
            pred = m(uv)
            loss = loss + cfg["w_texel"] * (pred - target).pow(2).mean()
            if cfg["w_shading"] > 0:
                l, v = random_hemisphere(idx.shape[0], device), random_hemisphere(idx.shape[0], device)
                loss = loss + cfg["w_shading"] * (tonemap(ggx_radiance(pred, l, v)) - tonemap(ggx_radiance(target, l, v))).pow(2).mean()
        opt.zero_grad(set_to_none=True)
        loss.backward()
        opt.step()
    train_s = time.time() - t0
    out = pathlib.Path(out_dir)
    res = {"materials": materials, "fmt": fmt, "train_s": train_s, "cfg": {k: v for k, v in cfg.items() if k != "crop"}, "per_material": {}}
    mlp_bits = models[0].storage_bits(fmt)["mlp_bits"]
    for name, m, ref in zip(materials, models, refs):
        d = out / name
        d.mkdir(parents=True, exist_ok=True)
        torch.save({"state": m.state_dict(), "fmt": fmt, "scale_choice": m.scale_choice, "sensitivity": None,
                    "grids": [list(g) for g in grids], "cfg": cfg}, d / "model.pt")
        met = evaluate(m, ref, fmt, cfg, d)
        bits = m.storage_bits(fmt)
        met.update(material=name, fmt=fmt, shared=True, bpp_latent=bits["latent_bits"] / (H * W),
                   bpp_total_own_mlp=(bits["latent_bits"] + mlp_bits) / (H * W),
                   bpp_total_shared=(bits["latent_bits"] + mlp_bits / len(materials)) / (H * W))
        (d / "metrics.json").write_text(json.dumps(met, indent=1))
        res["per_material"][name] = {k: v for k, v in met.items() if k.startswith(("flip", "psnr", "bpp"))}
        print(f"{name:16s} FLIP {met['flip']:.4f}  shaded {met['psnr_shaded']:.2f} dB  unseen FLIP {met['flip_unseen']:.4f}", flush=True)
    (out / "results.json").write_text(json.dumps(res, indent=1))
    return res


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("config")
    args = ap.parse_args()
    cfg = yaml.safe_load(open(args.config))
    kw = {**cfg.get("train", {}), **cfg.get("loss", {})}
    train_shared(cfg["materials"], cfg["fmt"], [tuple(g) for g in cfg["grids"]], ROOT / "out" / cfg["name"], **kw)


if __name__ == "__main__":
    main()
