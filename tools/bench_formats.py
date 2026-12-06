"""Decode time per latent format, one 1080p frame (bilerp4 model, one lookup per pixel).

Formats other than NVFP4 run through the unpack decoder (cuda/ntc_decode_fmt.cu); NVFP4 runs
through decoder v2 (FP16-unpack and FP4-direct), each with FP16 or INT8 layers 2-3. All
variants are timed interleaved in one run; report the GPU load, and prefer an idle GPU.

    pixi run python tools/bench_formats.py [--out results/decoder/formats_time.json]
"""

import argparse
import json
import pathlib
import statistics
import subprocess
import sys

import torch

from sixteen.decoder import CudaDecoderFmt, CudaDecoderV2
from sixteen.model import NeuralTexture

sys.path.insert(0, str(pathlib.Path(__file__).parent))
from profile_decoder import frame_uv, timed  # noqa: E402


def util():
    try:
        return subprocess.run(["nvidia-smi", "--query-gpu=utilization.gpu", "--format=csv,noheader,nounits"],
                              capture_output=True, text=True).stdout.split()
    except OSError:
        return []


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="results/decoder/formats_time.json")
    ap.add_argument("--reps", type=int, default=5)
    args = ap.parse_args()
    torch.manual_seed(0)
    uv = frame_uv(4.0)
    sm = torch.cuda.get_device_properties(0).multi_processor_count

    def model(**kw):
        m = NeuralTexture((2048, 2048), 9, filter="bilerp4", **kw).cuda()
        with torch.no_grad():
            for g in m.latents:
                g.normal_(0, 0.7)
        if kw.get("mlp_int8"):
            m.fmt = "nvfp4"
            m(torch.rand(1 << 14, 2, device="cuda"))
        return m

    base = model()
    runs = {f: (lambda d: (lambda: d(uv, 0, blocks=sm * 4)))(CudaDecoderFmt(base, (2048, 2048), f))
            for f in ("fp16", "int8", "int4", "mxint8", "mxfp8", "mxfp6", "mxfp4")}
    d4, d4i = CudaDecoderV2(model(w1_fmt="nvfp4"), (2048, 2048)), CudaDecoderV2(model(w1_fmt="nvfp4", mlp_int8=True), (2048, 2048))
    for mb in (1, 4):
        runs[f"nvfp4 fp16-unpack mb{mb}"] = (lambda mb: lambda: d4(uv, 0, mode="fp16", min_blocks=mb, blocks=sm * 4))(mb)
        runs[f"nvfp4 fp4-direct mb{mb}"] = (lambda mb: lambda: d4(uv, 0, mode="fp4", min_blocks=mb, blocks=sm * 4))(mb)
        runs[f"nvfp4 fp16-unpack + int8 mlp mb{mb}"] = (lambda mb: lambda: d4i(uv, 0, mode="fp16", min_blocks=mb, blocks=sm * 4))(mb)
        runs[f"nvfp4 fp4-direct + int8 mlp mb{mb}"] = (lambda mb: lambda: d4i(uv, 0, mode="fp4", min_blocks=mb, blocks=sm * 4))(mb)
    u0 = util()
    t = {k: [] for k in runs}
    for _ in range(args.reps):
        for k, f in runs.items():
            t[k].append(timed(f, iters=100, warmup=10))
    med = {k: statistics.median(v) for k, v in t.items()}
    best = {}
    for k, v in med.items():
        key = k.rsplit(" mb", 1)[0]
        best[key] = min(best.get(key, 1e9), v)
    r = {"gpu": torch.cuda.get_device_name(), "gpu_util_before": u0, "gpu_util_after": util(), "frame": "1920x1080, tiles 4",
         "median_ms": med, "best_ms": best, "speedup_over_nvfp4_fp16_unpack": {k: best["nvfp4 fp16-unpack"] / v for k, v in best.items()}}
    p = pathlib.Path(args.out)
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text(json.dumps(r, indent=1))
    for k, v in sorted(best.items(), key=lambda kv: kv[1]):
        print(f"{k:34s} {v:7.3f} ms  {r['speedup_over_nvfp4_fp16_unpack'][k]:5.2f}x")
    print("gpu util before/after", u0, r["gpu_util_after"])


if __name__ == "__main__":
    main()
