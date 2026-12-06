"""Per-material decode microbenchmark: every Bistro fit, alone, in every latent format.

For each format the decoders are the renderer's own (build_source: neural-v2 = decoder v2 FP4-direct for NVFP4,
neural-<fmt> = the unpack decoder; a format's own checkpoint when the fit directory has one, else the NVFP4 fit's
latents requantized: same storage layout and kernel, so time and bytes are the same either way). Each material's
decoder decodes one 1920x1080 frame of lookups (2.07 M texel queries, uv tiled 4x over the texture, one output-space
STF tap each) on its own; the time is the CUDA-event mean over --iters launches, median of --reps rounds, formats
interleaved round by round. Bytes: that material's latents + MLP as the format stores them.

    pixi run python tools/bench_formats_materials.py --fit out/bistro-bilerp4 --out results/renderer/formats-live/materials.json
"""

import argparse
import json
import os
import pathlib
import statistics
import subprocess
import sys

import torch

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from bench_formats_live import FORMATS, smi_load  # noqa: E402
from profile_decoder import frame_uv, timed  # noqa: E402
from sixteen.render import decoders  # noqa: E402
from sixteen.render.renderer import Renderer  # noqa: E402
from sixteen.render.scene import load_scene  # noqa: E402

MIB = 2.0 ** 20


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--scene", default="BistroInterior")
    ap.add_argument("--fit", default="out/bistro-bilerp4")
    ap.add_argument("--formats", nargs="+", default=[f for f, _ in FORMATS])
    ap.add_argument("--iters", type=int, default=50)
    ap.add_argument("--reps", type=int, default=5)
    ap.add_argument("--out", default="results/renderer/formats-live/materials.json")
    a = ap.parse_args()
    load_before = smi_load()
    scene = load_scene(a.scene)
    r = Renderer(scene)
    uv = frame_uv(4.0)
    runs, per = {}, {}
    for label, kind in FORMATS:
        if label not in a.formats:
            continue
        src, info = decoders.build_source(r, scene, kind, a.fit)
        for p in info["per_material"]:
            dec = src.decoders[p["indices"][0]]
            runs[(label, p["stem"])] = (lambda s, d: (lambda: s.call(d, uv, 0)))(src, dec)
            per[(label, p["stem"])] = dict(neural_bytes=p.get("neural"), bc_top=p.get("bc_top"), requantized=bool(p.get("requantized")))
        print(f"built {label}: {len(info['per_material'])} materials", flush=True)
    t = {k: [] for k in runs}
    for rep in range(a.reps):
        for k, f in runs.items():
            t[k].append(timed(f, iters=a.iters, warmup=5))
        print(f"rep {rep + 1}/{a.reps}", flush=True)
    mats = sorted({s for _, s in runs})
    table = {}
    for s in mats:
        row = {}
        for label, _ in FORMATS:
            if (label, s) in t:
                ms = statistics.median(t[(label, s)])
                row[label] = dict(ms=ms, gqps=uv.shape[0] / ms / 1e6, **per[(label, s)])
        table[s] = row
    summ = {}
    for label, _ in FORMATS:
        v = [table[s][label]["ms"] for s in mats if label in table[s]]
        b = [table[s][label]["neural_bytes"] or 0 for s in mats if label in table[s]]
        if v:
            summ[label] = dict(ms_median=statistics.median(v), ms_min=min(v), ms_max=max(v), mib_total=sum(b) / MIB, materials=len(v))
    out = dict(gpu=torch.cuda.get_device_name(0), fit=a.fit, queries=int(uv.shape[0]), iters=a.iters, reps=a.reps,
               load_before=load_before, load_after=smi_load(), summary=summ, materials=table)
    p = pathlib.Path(a.out)
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text(json.dumps(out, indent=1))
    base = summ.get("nvfp4", {}).get("ms_median")
    for label, s in summ.items():
        rel = f"{(s['ms_median'] / base - 1) * 100:+.0f}% vs nvfp4" if base else ""
        print(f"{label:7s} median {s['ms_median']:.3f} ms  [{s['ms_min']:.3f}, {s['ms_max']:.3f}]  total {s['mib_total']:.1f} MiB  {rel}")
    print("wrote", p)


if __name__ == "__main__":
    main()
