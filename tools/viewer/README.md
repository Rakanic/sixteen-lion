# Real-time viewer

The viewer streams the deferred renderer (`sixteen.render`) from this headless GPU box to a browser. The server
renders the frames and sends them as JPEG over a WebSocket. The browser sends back the camera pose and the settings.

## Start

    pixi run python tools/viewer/server.py --port 8765 --fit out/bistro-v2 --size 1280x720 --scene BistroInterior

At startup the server prints two things:

- the SSH tunnel command to run on your own machine;
- the URL to open, which includes a random access token (`?t=...`).

The server listens on 127.0.0.1 only. Other users of this machine can reach that port, so the WebSocket needs the
token. To pin one, pass `--token SECRET`; `--token ''` turns the check off.

    ssh -N -L 8765:localhost:8765 <user>@<this-host>      # on your machine
    http://localhost:8765/?t=<token>                       # in your browser

Other options:

- `--gpu N` picks the CUDA device. `CUDA_VISIBLE_DEVICES` also works.
- `--quality` sets the JPEG quality. A slider in the page changes it too.
- `--left` / `--right` set the initial sources.
- `--cache` sets how many built sources stay on the GPU (LRU, default 4).

Stop the server with Ctrl-C. It renders only while a browser tab is connected. When nothing changes it renders 64
more frames, enough for TAA to converge, then idles.

## Controls

| input | action |
|---|---|
| W A S D | move (along the view direction / sideways) |
| Q / E | down / up |
| Shift | 4x faster; the *Speed* slider sets the base speed |
| drag on the image | look around |
| *Mouse look* button or L | pointer lock; Esc releases it |
| R / *Reset camera* | jump back to the selected preset |
| *Camera* dropdown | camera presets from `tools/render_bistro.py` `CAMERAS` |
| H | toggle the HUD |
| P | toggle the control panel |

The control panel has these settings:

- **Sources.** *Left* and *Right* list every kind in `sixteen.render.decoders.SOURCE_KINDS`.
- **Split screen.** On, the left source fills the image left of the divider and the right source fills the rest.
  Drag the white handle to move the divider. Off, only the left source is shown.
- **TAA.** Each side keeps its own history. The history resets when that side's source changes, on resize, on a
  camera jump, on split on/off and when TAA is switched back on.
- **Freeze.** Stops the jitter and frame sequence, so TAA stops accumulating and frames are rendered only when
  something changes.
- **Ambient** (default 0.3, as in the demos), **output size** (720p / 1080p) and **JPEG quality**.

Building a source the first time loads checkpoints and texture atlases. That takes seconds, up to about a minute
for the first atlas. Rendering pauses meanwhile and the page shows "loading <kind>...". Built sources are cached.

A kind that cannot be built shows its error at the bottom of the page and its dropdown reverts. Examples are
`neural-v1` on `out/bistro-v2`, which needs bilinear fits, and `neural-v2-int8mlp` without `mlp_int8` fits.

## HUD

The HUD shows these numbers:

- **Frame.** The output resolution and frame index. "settled, idle" means nothing changed for 64 frames and
  rendering has stopped.
- **stream fps.** Frames the browser drew in the last second.
- **input->frame.** Time from sending a camera or setting change to drawing the first frame that includes it. It
  covers the network both ways, any wait for the frame in progress, rendering and encoding.
- **rtt.** WebSocket ping round trip, which is the network and tunnel alone.
- **GPU ms per side.** Wall time of each stage, with a CUDA synchronize around each one:
  - `texture`: the source's `sample()`. It includes the neural decode.
  - `(decode)`: `source.decode_ms`, the CUDA time of the decoder launches inside `texture`.
  - `shade`: GGX shading.
  - `taa`: the reprojection and blend.
  - `raster`: the G-buffer, rasterized once per frame and shared by both sides of a split.
- **CPU ms.** `readback` is the tone map, composite and copy to host; `encode` is the JPEG encode (PIL).
- **frame total.** The sum of the stages above, with the frame-rate bound it implies.
- **Memory.** For neural sources, the neural MiB against the BC MiB (top mip level) of the fitted materials, from
  `info["bytes"]`. When some materials' latents were requantized from the NVFP4 fit instead of trained for that
  format, the HUD says "requantized preview". It is not a quality number for that format.
- **GPU.** The GPU name and utilization from `nvidia-smi`, polled every 5 s while a client is connected.

In split mode both sources texture and shade the full frame, so each side's ms is the cost of that source on the
whole image.

### Busy-GPU caveat

The two GPUs on this machine are shared, and other jobs usually keep them at about 95% utilization. Every ms in the
HUD then includes time spent waiting for those jobs, and the numbers jump from frame to frame. The HUD flags
utilization of 80% or more. The per-stage synchronizes add some overhead of their own. Use the HUD to compare
sources side by side live. For real timings, use the benchmark tools (`tools/bench_*.py`).

## Smoke test

The smoke test needs no browser:

    pixi run python tools/viewer/server.py --port 18765 --token test &
    pixi run python tools/viewer/smoke_client.py --port 18765 --token test --out out/viewer-smoke

The smoke client connects like the browser and runs these steps:

1. With a token set, it connects with a wrong token and sends a state message. The connection must be refused
   before the upgrade and the state must not change.
2. It renders every source kind in single mode while moving the camera.
3. It checks split screen at 0.3 with `original | original-stf` and TAA off. The part left of the divider must
   match a single-source `original` frame, which shows side order and divider position.
4. It renders `original | <neural>` with TAA.
5. It switches to 1080p.
6. It sends invalid values (an unknown kind, NaN, wrong types). They must be rejected with an error message and
   the controls reverted.
7. A second client stops acking while frozen. The frame the server held back for it must arrive after its acks.
8. It renders a view with nothing but sky.

It saves JPEGs and `smoke.json` into `--out` and prints per-source fps and stage ms. A kind that fails to build is
listed as unavailable. The exit code is non-zero on any of these: timeouts, disconnects, unexpected errors, bad
frames, or no source rendering at all.
