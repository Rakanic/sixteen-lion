"""BC baseline: block-compress a material's textures and evaluate them like a neural model.

Albedo -> BC1 (4 bpp), normal -> BC5 (X, Y as two BC4 channels, 8 bpp; Z rebuilt),
AO/roughness/metalness -> BC1 (4 bpp): 16 bits per texel at full resolution, the usual
game setup. For equal memory with the neural textures, the textures are also compressed
at a lower resolution and bilinearly upsampled (bits per full-resolution texel = 16 * s^2).

The encoder is a straightforward one (principal-axis endpoints, then two least-squares
refinements, as in "cluster/range fit"): production encoders search harder, so this is
a slightly pessimistic BC1 at the stated rate.

    pixi run python tools/bc_baseline.py [--materials ...] [--out results/bc-baseline/results.json]
"""

import argparse
import json
import pathlib

import torch
import torch.nn.functional as F

from sixteen.data import load_material
from sixteen.train import evaluate


def blocks(img):  # [H, W, C] -> [N, 16, C]
    H, W, C = img.shape
    return img.view(H // 4, 4, W // 4, 4, C).permute(0, 2, 1, 3, 4).reshape(-1, 16, C)


def unblocks(b, H, W):
    C = b.shape[-1]
    return b.view(H // 4, W // 4, 4, 4, C).permute(0, 2, 1, 3, 4).reshape(H, W, C)


def q565(c):  # endpoints in [0, 1] -> RGB565 grid
    s = torch.tensor([31.0, 63.0, 31.0], device=c.device)
    return torch.round(c.clamp(0, 1) * s) / s


def bc1(img, iters=2):
    """BC1 4-colour mode for an RGB image in [0, 1]; returns the decoded image."""
    H, W, _ = img.shape
    x = blocks(img)  # [N, 16, 3]
    mean = x.mean(1, keepdim=True)
    d = x - mean
    cov = d.transpose(1, 2) @ d
    axis = torch.ones(x.shape[0], 3, 1, device=img.device)  # principal axis by power iteration [N, 3, 1]
    for _ in range(8):
        axis = cov @ axis
        axis = axis / axis.norm(dim=1, keepdim=True).clamp(min=1e-12)
    t = (d @ axis).squeeze(-1)  # [N, 16]
    e0 = mean.squeeze(1) + t.min(1).values[:, None] * axis.squeeze(-1)
    e1 = mean.squeeze(1) + t.max(1).values[:, None] * axis.squeeze(-1)
    w = torch.tensor([0.0, 1 / 3, 2 / 3, 1.0], device=img.device)
    for it in range(iters + 1):
        a, b = q565(e0), q565(e1)
        pal = a[:, None] * (1 - w[None, :, None]) + b[:, None] * w[None, :, None]  # [N, 4, 3]
        idx = ((x[:, :, None] - pal[:, None]) ** 2).sum(-1).argmin(-1)  # [N, 16]
        if it == iters:
            break
        # least squares for the endpoints given the indices: x ~ (1 - w) a + w b
        wi = w[idx]  # [N, 16]
        A = torch.stack([1 - wi, wi], -1)  # [N, 16, 2]
        AtA = A.transpose(1, 2) @ A + 1e-6 * torch.eye(2, device=img.device)
        sol = torch.linalg.solve(AtA, A.transpose(1, 2) @ x)  # [N, 2, 3]
        e0, e1 = sol[:, 0], sol[:, 1]
    out = torch.gather(pal, 1, idx[..., None].expand(-1, -1, 3))
    return unblocks(out, H, W)


def bc4(ch):
    """BC4 8-level mode for one channel in [0, 1]; returns the decoded channel."""
    H, W = ch.shape
    x = blocks(ch[..., None]).squeeze(-1)  # [N, 16]
    lo = torch.round(x.min(1).values * 255) / 255
    hi = torch.round(x.max(1).values * 255) / 255
    w = torch.arange(8, device=ch.device) / 7
    pal = lo[:, None] + (hi - lo)[:, None] * w[None]  # [N, 8]
    idx = (x[:, :, None] - pal[:, None]).abs().argmin(-1)
    return unblocks(torch.gather(pal, 1, idx)[..., None], H, W).squeeze(-1)


def compress(ref, scale=1.0):
    """ref [H, W, 9] in [0, 1] (albedo sRGB, normal encoded 0-1, ARM) -> BC-decoded [H, W, 9]."""
    H, W, _ = ref.shape
    h = int(round(H * scale / 4)) * 4
    w = int(round(W * scale / 4)) * 4
    small = ref if (h, w) == (H, W) else F.interpolate(ref.permute(2, 0, 1)[None], (h, w), mode="area")[0].permute(1, 2, 0)
    alb = bc1(small[..., 0:3])
    nx, ny = bc4(small[..., 3]), bc4(small[..., 4])
    vx, vy = nx * 2 - 1, ny * 2 - 1
    vz = (1 - vx**2 - vy**2).clamp(min=0).sqrt()
    nrm = torch.stack([nx, ny, (vz + 1) / 2], -1)
    arm = bc1(small[..., 6:9])
    out = torch.cat([alb, nrm, arm], -1)
    if (h, w) != (H, W):
        out = F.interpolate(out.permute(2, 0, 1)[None], (H, W), mode="bilinear", align_corners=False)[0].permute(1, 2, 0)
    return out.clamp(0, 1), 16.0 * (h * w) / (H * W)


class Fixed:
    """Stands in for a model in train.evaluate: decode_image returns a fixed texture."""

    def __init__(self, tex):
        self.tex = tex

    def decode_image(self, H, W, fmt=None):
        return self.tex


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--materials", nargs="+", default=["castle_brick_07", "metal_plate", "rough_wood", "aerial_rocks_02",
                                                       "denim_fabric", "rusty_metal_02"])
    ap.add_argument("--scales", nargs="+", type=float, default=[1.0, 0.596, 0.5])  # 16, ~5.7, 4 bits per texel
    ap.add_argument("--out", default="results/bc-baseline/results.json")
    args = ap.parse_args()
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    res = {"_about": "BC1 albedo + BC5 normal (Z rebuilt) + BC1 ARM; lower resolutions are area-downsampled, compressed, "
                     "bilinearly upsampled; flat-plane evaluation identical to the neural models (train.evaluate)."}
    for m in args.materials:
        ref = load_material(m, "2k").permute(1, 2, 0).contiguous().float().to(dev)
        res[m] = {}
        for s in args.scales:
            dec, bpt = compress(ref, s)
            r = evaluate(Fixed(dec), ref, None, {"crop": (768, 768, 256)}, None)
            res[m][f"scale{s}"] = {"bpt": bpt, **{k: v for k, v in r.items() if k.startswith(("psnr", "flip"))}}
            print(f"{m:16s} scale {s:.3f}  {bpt:5.2f} bpt  FLIP {r['flip']:.4f}  shaded {r['psnr_shaded']:.1f} dB  "
                  f"unseen FLIP {r['flip_unseen']:.4f}", flush=True)
    p = pathlib.Path(args.out)
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text(json.dumps(res, indent=1))


if __name__ == "__main__":
    main()
