"""Quality vs memory for the final study (6 materials): our model in every format, the fp16 bilinear model (A) and BC.

    pixi run python tools/plot_final_formats.py   # -> results/final-formats.{png,pdf}
"""

import json
import pathlib
import statistics

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

from sixteen.figures import INK, MUTED, style_axes

ROOT = pathlib.Path(__file__).resolve().parent.parent
BLUE, ORANGE, GRAY, GREEN = "#2a78d6", "#eb6834", "#8a8984", "#2e9e6a"


def main():
    r = json.loads((ROOT / "results/final-formats.json").read_text())["rows"]
    bc = json.loads((ROOT / "results/bc-baseline/results.json").read_text())
    A = json.loads((ROOT / "results/bilerp4/results.json").read_text())["vs_fp16"]["per_material"]
    mats = list(A)
    fig, ax = plt.subplots(figsize=(5.6, 3.4), facecolor="#fcfcfb")
    style_axes(ax)
    ours = [(k.split()[1], v) for k, v in r.items() if k.startswith("bilerp4 ") and "W1" not in k]
    ours.sort(key=lambda kv: kv[1]["bpp_total"])
    ax.plot([v["bpp_total"] for _, v in ours], [v["mean_flip"] for _, v in ours], "o", color=BLUE, ms=5, label="our model, latent format")
    off = {"int8": (-22, -10), "mxint8": (5, -9), "mxfp8": (5, 4), "nvfp4": (6, -4), "mxfp4": (-14, 6)}
    for name, v in ours:
        ax.annotate(name.upper() if name.startswith("mx") or name.startswith("nv") else name, (v["bpp_total"], v["mean_flip"]),
                    textcoords="offset points", xytext=off.get(name, (5, 3)), fontsize=7, color=INK)
    d = r["bilerp4 nvfp4 + FP4 W1 (D)"]
    ax.plot([d["bpp_total"]], [d["mean_flip"]], "*", color=ORANGE, ms=12, label="D: NVFP4, FP4-direct decode")
    a = statistics.mean(A[m]["fp16_bilinear"] for m in mats)
    ax.plot([20.03], [a], "s", color=GRAY, ms=6, label="A: fp16 bilinear (NTC-style)")
    bcp = [(bc[mats[0]][s]["bpt"], statistics.mean(bc[m][s]["flip"] for m in mats)) for s in ("scale0.5", "scale0.596", "scale1.0")]
    ax.plot([p[0] for p in bcp], [p[1] for p in bcp], "^-", color=GREEN, ms=5, lw=1.2, label="BC1 + BC5 + BC1 (lower res. = less memory)")
    ax.set_xscale("log", base=2)
    ax.set_xticks([4, 5.68, 8, 10, 16, 20], ["4", "5.7", "8", "10", "16", "20"])
    ax.set_xlabel("bits per texel (9 channels), log scale", fontsize=8, color=MUTED)
    ax.set_ylabel("mean FLIP after shading (6 materials)", fontsize=8, color=MUTED)
    ax.legend(frameon=False, fontsize=7, loc="upper right")
    fig.tight_layout()
    for ext in ("png", "pdf"):
        fig.savefig(ROOT / f"results/final-formats.{ext}", dpi=220, bbox_inches="tight")
    print("wrote results/final-formats.{png,pdf}")


if __name__ == "__main__":
    main()
