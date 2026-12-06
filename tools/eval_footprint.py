"""Per-pixel filtering for minification: does the decoder's footprint jitter converge to the filtered texture?

The texture is drawn minified by a factor fw (one pixel covers fw x fw texels). Each frame the
CUDA decoder (v2) picks one texel per pixel inside the footprint and decodes it; frames are
averaged, as a temporal accumulation would. Compared, after flat-plane shading, against
the box-filtered reference (area downsample of the ground truth by fw):
  - "stf, N frames": our filtering, averaged over N frames
  - "no filter": one decode at the pixel centre, no footprint (aliased)
  - "ideal": the model decoded at every texel, then box-filtered (the limit of our filtering)

    pixi run python tools/eval_footprint.py <model.pt> [--out results/footprint/results.json]
"""

import argparse
import json
import pathlib

import flip_evaluator as flip
import numpy as np
import torch
import torch.nn.functional as F

from sixteen.data import load_material
from sixteen.decoder import CudaDecoderV2
from sixteen.shading import EVAL_SETUPS, shade_image


def area(t, f):  # [H, W, C] -> [H/f, W/f, C]
    return F.avg_pool2d(t.permute(2, 0, 1)[None], f)[0].permute(1, 2, 0)


def flip_shaded(ref, img):
    v = []
    for s in EVAL_SETUPS:
        a, b = shade_image(ref, s), shade_image(img.clamp(0, 1), s)
        v.append(float(flip.evaluate(a.cpu().numpy(), b.cpu().numpy(), "LDR")[1]))
    return float(np.mean(v))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("ckpt")
    ap.add_argument("--footprints", nargs="+", type=int, default=[2, 4, 8])
    ap.add_argument("--frames", nargs="+", type=int, default=[1, 4, 16, 64, 256])
    ap.add_argument("--out", default="results/footprint/results.json")
    args = ap.parse_args()
    ck = torch.load(args.ckpt, map_location="cpu", weights_only=False)
    mat = json.loads((pathlib.Path(args.ckpt).parent / "metrics.json").read_text())["material"]
    dec = CudaDecoderV2.from_checkpoint(args.ckpt)
    ref = load_material(mat, ck["cfg"]["res"]).permute(1, 2, 0).contiguous().float().cuda()
    H, W, C = ref.shape
    with torch.no_grad():
        full = dec.model.decode_image(H, W, dec.model.fmt).clamp(0, 1)  # model at every texel
    res = {"ckpt": args.ckpt, "material": mat, "per_footprint": {}}
    for fw in args.footprints:
        n = H // fw
        ys, xs = torch.meshgrid(torch.arange(n, device="cuda"), torch.arange(n, device="cuda"), indexing="ij")
        uv = torch.stack([(xs + 0.5) / n, (ys + 0.5) / n], -1).view(-1, 2).float().contiguous()
        fp = torch.full((uv.shape[0],), float(fw), device="cuda")
        target = area(ref, fw)
        r = {"ideal": flip_shaded(target, area(full, fw)),
             "no_filter": flip_shaded(target, dec(uv, 0).view(n, n, C))}
        acc, done = torch.zeros(n * n, C, device="cuda"), 0
        for N in sorted(args.frames):
            while done < N:
                acc += dec(uv, done, footprint=fp)
                done += 1
            r[f"stf_{N}"] = flip_shaded(target, (acc / done).view(n, n, C))
        res["per_footprint"][str(fw)] = r
        print(fw, {k: round(v, 4) for k, v in r.items()}, flush=True)
    p = pathlib.Path(args.out)
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text(json.dumps(res, indent=1))


if __name__ == "__main__":
    main()
