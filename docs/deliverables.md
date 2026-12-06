# Final deliverables: running list

Status as of 2026-12-06. We work through these one at a time.

| # | Deliverable | Status | What's left |
|---|---|---|---|
| 1 | Real-time Bistro render with our textures | **mostly done** (PR `realtime-viewer`) | Browser viewer streamed from the GPU machine (`tools/viewer/`): split-screen, live per-stage ms. Real-time decode path: ~0.5 ms for 14 materials at 1080p. Left: idle-GPU frame time at 1920x1080 (`tools/bench_frame.py`; busy-GPU run only so far); a person to try the controls in a real browser; covers only the fitted materials (see 3). |
| 2 | Decoder for every format, connected to the renderer | **done for the renderer** (PR `realtime-viewer`) | `build_source` serves every kind: v2 FP4-direct / FP16 / INT8 layers 2-3, and `neural-<fmt>` for fp16, mxint8, mxfp8, mxfp6, mxfp4, int8, int4. Other formats are requantized previews of the NVFP4 fits until per-format Bistro fits exist (see 7). |
| 3 | Compress every Bistro material | **in progress** (branch `bistro-all-lod`) | `configs/bistro-bilerp4-all.yaml` training all 56 eligible BistroInterior materials with bilerp4 into `out/bistro-bilerp4` (2 shards, one per GPU). Then: `bistro_compare` on the original 10 (comparable to the earlier +44 % / +27 %), coverage as pixel share, and what eligibility excludes. |
| 4 | Per-pixel resolution selection and filtering in the decoder | **done (option 3)** (branch `bistro-all-lod`; paper ¶ on Overleaf) | Per-pixel resolution selection in the renderer (`original-lod`, `neural-v2-lod`), measured on original textures (single-frame FLIP −22 / −34 %, flicker −33 / −45 %); neural mips prototyped on one material (+33 % latents, 42.6 / 38.6 / 36.2 dB at levels 1-3). Decided: not in the headline numbers; paper paragraph in Bistro section. Mips for all materials only if wanted for the demo. |
| 5 | BC1 baseline | done | BC1 albedo + BC5 normal + BC1 ARM, 6 materials (`results/bc-baseline`). |
| 6 | Data: BC1, 8-bit integer decoder, shared decoder | done | Idle-GPU decode time per format still open (`tools/bench_formats.py`). |
| 7 | Every format on every material | done for 6 study materials | Not on Bistro: needs per-format Bistro fits (bilerp4 model, `configs/final-formats.yaml` formats); the renderer side is ready (2). |
| 8 | Final figures and split-screen demo | partly done | `results/final-formats.*` exists. Live split-screen is in the viewer; the recorded split-screen demo video for the final presentation is not made yet. Bistro figures still show concat4 (redo after the bilerp4 refit). |
