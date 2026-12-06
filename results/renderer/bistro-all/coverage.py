"""Coverage and eligibility of the bilerp4 fits on BistroInterior (deliverable 3). Writes coverage.json next to this file.

Per material slot: every eligibility rule it fails (tools/bistro_pick.py `eligible`), whether it has a fit in
configs/bistro-bilerp4-all.yaml / is one of the original ten, its texture bytes (top level and file size, from the
material's own maps incl. emissive), and its G-buffer pixel count in each camera of tools/render_bistro.py (1920x1080).

    pixi run python results/renderer/bistro-all/coverage.py
"""

import hashlib
import json
import pathlib
import sys

sys.path.insert(0, "tools")
import numpy as np  # noqa: E402
import torch  # noqa: E402
import yaml  # noqa: E402
from PIL import Image  # noqa: E402
from bistro_inventory import dds_info  # noqa: E402
from bistro_pick import eligible, stem_of  # noqa: E402
from render_bistro import CAMERAS  # noqa: E402
from sixteen.render.gbuffer import rasterize_gbuffer  # noqa: E402
from sixteen.render.renderer import Renderer  # noqa: E402
from sixteen.render.scene import load_scene  # noqa: E402

BPP = {"DXT1": 4, "DXT5": 8, "ATI2": 8}
W, H = 1920, 1080
scene = load_scene("BistroInterior")
td = scene.texture_dir
all56 = [m.split("/", 1)[1] for m in yaml.safe_load(open("configs/bistro-bilerp4-all.yaml"))["sweep"]["material"]]
ten = [m.split("/", 1)[1] for m in yaml.safe_load(open("configs/bistro-bilerp4.yaml"))["sweep"]["material"]]
assert all56[:10] == ten


def failed_rules(m):
    f = []
    miss = [k for k in ("base_color", "normal", "specular") if not getattr(m, k)]
    if miss:
        f.append("missing " + "/".join(miss) + " map")
    if m.emissive:
        f.append("emissive map")
    if m.base_color and m.normal:
        b, n = dds_info(td / m.base_color), dds_info(td / m.normal)
        if max(b["w"], n["w"]) < 1024:
            f.append(f"no detail (albedo {b['w']}^2, normal {n['w']}^2)")
    if m.base_color and dds_info(td / m.base_color)["fmt"] == "DXT5" and np.asarray(Image.open(td / m.base_color))[..., 3].min() < 255:
        f.append("real alpha (opacity)")
    return f


def tex_bytes(m):
    top = full = 0
    for k in ("base_color", "normal", "specular", "emissive"):
        if getattr(m, k):
            i = dds_info(td / getattr(m, k))
            top += i["w"] * i["h"] * BPP[i["fmt"]] // 8
            full += i["bytes"]
    return top, full


r = Renderer(scene)
counts, valid = {}, {}
for c, cam in CAMERAS["BistroInterior"].items():
    gb = rasterize_gbuffer(r.ctx, r.sg, cam, W, H)
    counts[c] = torch.bincount(gb["mat"][gb["valid"]], minlength=len(scene.materials)).cpu().tolist()
    valid[c] = int(gb["valid"].sum())

rows, seen = [], set()
for i, m in enumerate(scene.materials):
    st = stem_of(m) if m.base_color else m.name
    fr = failed_rules(m)
    assert (not fr) == bool(eligible(scene, m))
    top, full = tex_bytes(m)
    rows.append(dict(index=i, name=m.name, stem=st, failed_rules=fr, eligible=not fr, fitted=st in all56, original_ten=st in ten,
                     duplicate_of_earlier_slot=st in seen, tex_bytes_top=top, tex_bytes_with_mips=full,
                     pixels={c: counts[c][i] for c in counts}))
    seen.add(st)
assert {x["stem"] for x in rows if x["eligible"]} == set(all56), "eligible set != config"

groups = {}
for x in rows:
    if x["fitted"] and not x["duplicate_of_earlier_slot"]:
        m = scene.materials[x["index"]]
        h = hashlib.sha1(b"".join((td / getattr(m, k)).read_bytes() for k in ("base_color", "normal", "specular"))).hexdigest()
        groups.setdefault(h, []).append(x["stem"])
out = dict(size=[W, H], cameras={c: dict(valid_pixels=valid[c], frame_pixels=W * H) for c in counts}, materials=rows,
           distinct_texture_sets_of_56=len(groups), byte_identical_groups=[g for g in groups.values() if len(g) > 1])
p = pathlib.Path(__file__).with_name("coverage.json")
p.write_text(json.dumps(out, indent=1))
print("wrote", p)
