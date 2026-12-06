"""Fit neural mip levels (latents only, level-0 MLP frozen and shared) for fitted Bistro materials.

    pixi run python tools/fit_mips.py out/bistro-bilerp4 --materials MASTER_Bistro_Main_Door
    pixi run python tools/fit_mips.py out/bistro-bilerp4 --levels 1 2 3 --steps 3000

Reads <fit_dir>/bistro/<mat>/m/shade4/<fmt>/model.pt (every material with one, unless --materials) and writes
<fit_dir>/bistro/<mat>/m/shade4/<fmt>/mip<L>/{model.pt, metrics.json, crops} in the level-0 checkpoint format
(cfg["res"] = the level size as an int). Levels whose metrics.json exists are skipped. See sixteen.mips.

Step study, MASTER_Bistro_Main_Door (out/bistro-bilerp4) level 1, texel PSNR / mean FLIP of the 3 shaded setups
(level-0 fit: 44.37 dB / 0.0188; out/mip-study/MASTER_Bistro_Main_Door/study*_level*.json):
  pool init, QAT from 0, lr 1/30   1000: 41.21 / 0.0192   3000: 42.65 / 0.0186   6000: 42.96 / 0.0190
  pool init, QAT from 0, lr 0.1    1000: 42.54 / 0.0187   3000: 42.91 / 0.0198   6000: 42.82 / 0.0208
  pool init, QAT from 0, lr 1e-2   1000: 38.37 / 0.0232   3000: 41.01 / 0.0193   6000: 42.12 / 0.0187  12000: 42.79
  pool init, QAT at 70 %, lr 1e-2  1000: 40.78 / 0.0194   3000: 42.49 / 0.0181   6000: 42.98 / 0.0182
  random init, QAT at 70 %, lr 1e-2 (the level-0 recipe)   3000: 41.75   6000: 42.65   20000: 43.10 / 0.0197
Levels 2 / 3 (defaults) plateau the same way: 1000 / 3000 / 6000 steps = 37.3 / 38.5 / 39.1 and 34.7 / 36.2 / 36.7 dB.
"""

import argparse
import pathlib
import traceback

from sixteen.mips import MIP_DEFAULTS, fit_mip_levels


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("fit_dir", type=pathlib.Path)
    ap.add_argument("--materials", nargs="*", help="material stems (default: every fitted material)")
    ap.add_argument("--levels", nargs="+", type=int, default=[1, 2, 3])
    ap.add_argument("--steps", type=int, default=MIP_DEFAULTS["steps"])
    ap.add_argument("--init", choices=("pool", "random"), default=MIP_DEFAULTS["init"])
    ap.add_argument("--qat-start", type=float, default=MIP_DEFAULTS["qat_start"])
    ap.add_argument("--lr", type=float, default=MIP_DEFAULTS["lr"], help="latent lr before the QAT-phase x0.3 (sixteen.mips)")
    ap.add_argument("--fmt", default="nvfp4")
    ap.add_argument("--no-baselines", action="store_true", help="skip the level-0 filtered / point baselines")
    ap.add_argument("--force", action="store_true", help="refit levels whose metrics.json exists")
    a = ap.parse_args()
    if a.materials:
        ckpts = [a.fit_dir / "bistro" / m / "m" / "shade4" / a.fmt / "model.pt" for m in a.materials]
        missing = [str(c) for c in ckpts if not c.exists()]
        assert not missing, f"no level-0 fit: {missing}"
    else:
        ckpts = sorted((a.fit_dir / "bistro").glob(f"*/m/shade4/{a.fmt}/model.pt"))
        ckpts = [c for c in ckpts if (c.parent / "metrics.json").exists()]  # finished fits only
    for i, ck in enumerate(ckpts):
        print(f"[{i + 1}/{len(ckpts)}] {ck.parent}", flush=True)
        try:
            fit_mip_levels(ck, levels=a.levels, skip_existing=not a.force, with_baselines=not a.no_baselines,
                           steps=a.steps, init=a.init, qat_start=a.qat_start, lr=a.lr)
        except Exception:
            traceback.print_exc()


if __name__ == "__main__":
    main()
