"""Near-boundary fraction and sensitivity spread of a trained model's latents (saves a JSON).

    pixi run python tools/profile_boundary.py [run dir] [--out results/profile/boundary.json]

For each latent, t = position between the two neighbouring 4-bit grid points
after block scaling (0 = lower, 1 = upper). "Near a rounding boundary" means
|t - 0.5| < tol * (gap), i.e. within tol of the midpoint as a fraction of the
grid step. Computed for the float model (before QAT) and the QAT model, under
MXFP4 and NVFP4 block scaling. Sensitivity spread uses the per-value loss
sensitivity saved with the QAT checkpoint.
"""

import argparse
import json
import pathlib

import numpy as np
import torch

from sixteen.quant import E2M1, E4M3, round_minifloat

GRID = torch.tensor([0, 0.5, 1, 1.5, 2, 3, 4, 6])


def scaled(x, fmt):
    if fmt == "mxfp4":
        b = x.reshape(-1, 32)
        amax = b.abs().amax(1, keepdim=True).clamp(min=2.0**-127)
        s = torch.exp2(torch.floor(torch.log2(amax)) - E2M1.emax)
    else:
        b = x.reshape(-1, 16)
        g = b.abs().amax().clamp(min=1e-12) / (E2M1.max * E4M3.max)
        s = round_minifloat(b.abs().amax(1, keepdim=True) / E2M1.max / g, E4M3).clamp(min=1e-30) * g
    return (b.abs() / s).clamp(max=6).flatten()


def t_pos(v):
    i = torch.bucketize(v, GRID).clamp(1, len(GRID) - 1)
    lo, hi = GRID[i - 1], GRID[i]
    return ((v - lo) / (hi - lo)).clamp(0, 1)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("run", nargs="?", default="out/profile/castle_brick_07_mxfp4_shade4")
    ap.add_argument("--out", default="results/profile/boundary.json")
    args = ap.parse_args()
    d = pathlib.Path(args.run)
    fl = torch.load(d / "model_float.pt", map_location="cpu", weights_only=False)
    qa = torch.load(d / "model.pt", map_location="cpu", weights_only=False)
    r = {"run": str(d), "definition": "|t - 0.5| < tol, t = position between neighbouring E2M1 points after block scaling"}
    for tag, state in (("before_qat", fl), ("after_qat", qa["state"])):
        x = torch.cat([state[k].flatten() for k in ("latents.0", "latents.1")])
        for fmt in ("mxfp4", "nvfp4"):
            t = t_pos(scaled(x, fmt))
            for tol in (0.01, 0.02, 0.05):
                r[f"near_boundary_{tag}_{fmt}_tol{tol}"] = float(((t - 0.5).abs() < tol).float().mean())
    s = np.concatenate([v.flatten().numpy() for v in qa["sensitivity"]])
    s = s[s > 0]
    p = np.percentile(s, [1, 10, 50, 90, 99])
    r["sensitivity_percentiles_1_10_50_90_99"] = p.tolist()
    r["sensitivity_decades_p1_to_p99"] = float(np.log10(p[4] / p[0]))
    r["sensitivity_decades_p10_to_p90"] = float(np.log10(p[3] / p[1]))
    pathlib.Path(args.out).write_text(json.dumps(r, indent=1))
    print(json.dumps(r, indent=1))


if __name__ == "__main__":
    main()
