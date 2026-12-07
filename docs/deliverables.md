# Final deliverables: running list

Status as of 2026-12-05 (updated with the `realtime-viewer` PR). We work through these one at a time.

| # | Deliverable | Status | What's left |
|---|---|---|---|
| 1 | Real-time Bistro render with our textures | **mostly done** (PR `realtime-viewer`) | Browser viewer streamed from the GPU machine (`tools/viewer/`): split-screen, live per-stage ms. Real-time decode path: ~0.5 ms for 14 materials at 1080p. Left: idle-GPU frame time at 1920x1080 (`tools/bench_frame.py`; busy-GPU run only so far); a person to try the controls in a real browser; covers only the fitted materials (see 3). |
| 2 | Decoder for every format, connected to the renderer | **done for the renderer** (PR `realtime-viewer`) | `build_source` serves every kind: v2 FP4-direct / FP16 / INT8 layers 2-3, and `neural-<fmt>` for fp16, mxint8, mxfp8, mxfp6, mxfp4, int8, int4. Other formats are requantized previews of the NVFP4 fits until per-format Bistro fits exist (see 7). |
| 3 | Compress every Bistro material | not done | 14 of 56 eligible materials fitted in `out/bistro-v2` (concat4, one-term) and 10 in `out/bistro-v2x2`; none with bilerp4 (only a 2000-step smoke fit of one material). First: run `configs/bistro-bilerp4.yaml` (10 materials, ~30 min), then all 56. |
| 4 | Per-pixel resolution selection and filtering in the decoder | partly done | Filtering: in the renderer, the jittered camera + one bilinear-weighted texel per pixel + TAA already box-filters over the pixel footprint (`docs/renderer-spec.md` D4), so the decoder's footprint jitter (`results/footprint`, for un-jittered use) should not be added there (it would blur twice). Missing: resolution selection (always full-res texels), i.e. neural mip levels chosen per pixel; first measure how minified Bistro pixels are and what mips would gain. |
| 5 | BC1 baseline | done | BC1 albedo + BC5 normal + BC1 ARM, 6 materials (`results/bc-baseline`). |
| 6 | Data: BC1, 8-bit integer decoder, shared decoder | done | Idle-GPU decode time per format still open (`tools/bench_formats.py`). |
| 7 | Every format on every material | done for 6 study materials | Not on Bistro: needs per-format Bistro fits (bilerp4 model, `configs/final-formats.yaml` formats); the renderer side is ready (2). |
| 8 | Final figures and split-screen demo | partly done | `results/final-formats.*` exists. Live split-screen is in the viewer; the recorded split-screen demo video for the final presentation is not made yet. Bistro figures still show concat4 (redo after the bilerp4 refit). |
