"""Configurable texture sources for the renderer: one name picks how every material is textured.

    src, info = build_source(renderer, scene, "neural-mxfp8", fit_dir="out/bistro-v2")
    tex, alpha = src.sample(uv, duv, mat, pixel_id, frame)   # [N, 9] in [0, 1], alpha [N] or None
    src.decode_ms                                            # CUDA time of the last sample()'s decoder launches

Kinds (`SOURCE_KINDS`):
  original            trilinear lookup in the original (decoded BC) mip pyramids
  original-stf        stochastic bilinear tap on the original level 0
  neural-ref          PyTorch decode of the fits, through the atlas path (quality reference)
  neural-v1           CUDA decoder v1 (bilinear fits; legacy)
  neural-v2           CUDA decoder v2, NVFP4 latents, FP4-direct layer 1 (concat4 / bilerp4, 1 or 2 weight terms)
  neural-v2-fp16      decoder v2 with its FP16-unpack layer 1
  neural-v2-int8mlp   decoder v2 with INT8 layers 2-3 (needs fits trained with mlp_int8)
  neural-<fmt>        unpack-path decoder (CudaDecoderFmt) for fmt in decoder.FMT_IDS:
                      fp16, mxint8, mxfp8, mxfp6, mxfp4, int8, int4

Fitted materials are served by the chosen decoder; every other material by the original textures.
For neural-<fmt>, a checkpoint trained for that format (<fit>/bistro/<mat>/m/shade4/<fmt>/model.pt) is used
when present; otherwise the NVFP4 fit's latents are requantized to <fmt> (info["requantized"] lists those
materials: a preview, not the per-format-trained model, so no quality numbers from it).

`exact_seeds=True` keeps the original seed-matched path (each material decodes the full frame so the stochastic
taps use the screen pixel index, matching AtlasSource "stf" exactly); the default decodes only each material's
pixels, which is the real-time path.

info: dict(kind, fits=[...], requantized=[stems], bytes=dict(neural=..., bc_top=...), label=str)
"""

from ..decoder import FMT_IDS

V2_KINDS = ("neural-v2", "neural-v2-fp16", "neural-v2-int8mlp")
FMT_KINDS = tuple(f"neural-{f}" for f in FMT_IDS)
SOURCE_KINDS = ("original", "original-stf", "neural-ref", "neural-v1", *V2_KINDS, *FMT_KINDS)


def build_source(renderer, scene, kind, fit_dir="out/bistro-v2", *, exact_seeds=False, device="cuda"):
    """-> (source, info). See the module docstring."""
    raise NotImplementedError
