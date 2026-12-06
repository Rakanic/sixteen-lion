"""Build the per-format cost page (index.html beside the videos) from bench_formats_live / bench_formats_standalone JSON.

    python tools/formats_page.py results/renderer/formats-live      # writes results/renderer/formats-live/index.html
"""

import json
import pathlib
import sys

d = pathlib.Path(sys.argv[1] if len(sys.argv) > 1 else "results/renderer/formats-live")
live = json.loads((d / "formats_live.json").read_text())
stand = json.loads((d / "standalone.json").read_text()) if (d / "standalone.json").exists() else None
path = next(iter(live["paths"]))
P = live["paths"][path]
order = ["nvfp4", "fp16", "int8", "int4", "mxint8", "mxfp8", "mxfp6", "mxfp4"]
fmts = [f for f in order if f in P["speed"]]
videos = {f: f"{path}_{f}.mp4" for f in fmts if (d / f"{path}_{f}.mp4").exists()}
grid = f"{path}_grid.mp4" if (d / f"{path}_grid.mp4").exists() else None
videos05 = {f: f"{path}_{f}_s05.mp4" for f in fmts if (d / f"{path}_{f}_s05.mp4").exists()}  # same videos, FLIP map on the 0..0.5 scale
grid05 = f"{path}_grid_s05.mp4" if (d / f"{path}_grid_s05.mp4").exists() else None


def series(k):
    return {f: P["series"][f][k] for f in fmts + ["original"] if f in P["series"]}


data = dict(
    gpu=live["gpu"], size=live["size"], frames=live["frames"], fit=live["fit"], torch=live.get("torch"),
    load_before=live.get("load_before"), load_after=live.get("load_after"),
    fmts=fmts, scene={f: P["speed"][f] for f in fmts + ["original"] if f in P["speed"]},
    requant={f: len(live["formats"][f]["requantized"]) for f in fmts}, nfits={f: live["formats"][f]["fits"] for f in fmts},
    tex=series("texture_ms"), gpu_ms=series("gpu_ms"), wall=series("wall_ms"), flip=P.get("flip_series", {}),
    videos=videos, grid=grid, videos05=videos05, grid05=grid05,
    stand=None if stand is None else dict(summary=stand["summary"], materials=stand["materials"], bc_mib_total=stand.get("bc_mib_total"),
                                          load_before=stand.get("load_before"), load_after=stand.get("load_after"), frames=stand.get("frames")),
)
blob = json.dumps(data, separators=(",", ":")).replace("</", "<\\/")
html = (pathlib.Path(__file__).with_name("formats_page.html")).read_text().replace("/*DATA*/null", blob)
(d / "index.html").write_text(html)
print("wrote", d / "index.html", len(html) // 1024, "KiB")
