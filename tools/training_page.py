"""Build the Bistro training-results page from results/renderer/bistro-all (deliverable 3) and the per-format fits.

    python tools/training_page.py [--out results/renderer/bistro-all/page]

Reads summary.json / coverage.json from results/renderer/bistro-all, the per-format fits' metrics.json from
out/bistro-bilerp4/bistro/<mat>/m/shade4/<fmt>/ (the formats sweep; whatever exists so far), copies the comparison
images beside index.html.
"""

import argparse
import json
import pathlib
import shutil

ROOT = pathlib.Path(__file__).resolve().parents[1]
FMTS = ["nvfp4", "fp16", "int8", "int4", "mxint8", "mxfp8", "mxfp6", "mxfp4"]
KEYS = ["psnr_texel", "psnr_shaded", "flip", "bpp_total", "train_s"]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--res", default=str(ROOT / "results/renderer/bistro-all"))
    ap.add_argument("--fit", default=str(ROOT / "out/bistro-bilerp4"))
    ap.add_argument("--out", default=str(ROOT / "results/renderer/bistro-all/page"))
    a = ap.parse_args()
    res, fit, out = pathlib.Path(a.res), pathlib.Path(a.fit), pathlib.Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    summ = json.loads((res / "summary.json").read_text())
    cov = json.loads((res / "coverage.json").read_text())
    imgs = {}
    for view in ("all56-entrance", "all56-bar"):
        imgs[view] = {}
        for k in ("reference", "neural", "flip", "crop"):
            src = res / view / f"{k}.jpg"
            if src.exists():
                shutil.copy(src, out / f"{view}-{k}.jpg")
                imgs[view][k] = f"{view}-{k}.jpg"
        imgs[view]["crop_json"] = json.loads((res / view / "crop.json").read_text()) if (res / view / "crop.json").exists() else None
    # per-format flat-plane metrics (formats sweep; nvfp4 = the headline FP4-direct fit)
    fmt = {}
    for d in sorted((fit / "bistro").iterdir()):
        row = {}
        for f in FMTS:
            m = d / "m" / "shade4" / f / "metrics.json"
            if m.exists():
                j = json.loads(m.read_text())
                row[f] = {k: j.get(k) for k in KEYS}
        if row:
            fmt[d.name] = row
    mats = [m for m in cov["materials"]]
    data = dict(summary={k: summ[k] for k in ("protocol", "scene", "original_ten_entrance", "original_ten_bilerp4_vs_bilinear_per_material", "coverage", "caveats")},
                flat=summ["flat_plane"]["per_material"], cov_materials=mats, identical=cov.get("byte_identical_groups"),
                distinct=cov.get("distinct_texture_sets_of_56"), imgs=imgs, fmt=fmt, fmts=FMTS,
                fmt_done={f: sum(1 for r in fmt.values() if f in r) for f in FMTS}, n_mats=len([m for m in mats if m.get("fitted") and not m.get("duplicate_of_earlier_slot")]))
    blob = json.dumps(data, separators=(",", ":")).replace("</", "<\\/")
    html = pathlib.Path(__file__).with_name("training_page.html").read_text().replace("/*DATA*/null", blob)
    (out / "index.html").write_text(html)
    print("wrote", out / "index.html", len(html) // 1024, "KiB;", {f: data["fmt_done"][f] for f in FMTS})


if __name__ == "__main__":
    main()
