# sbs_sidecar — SBS 3D sidecar wrapper for oVDA

A small FastAPI service that turns this depth model into **side-by-side
stereo 3D video**, for the WatchCamp watch-together platform's
"Generate 3D" and live depth-preview features. It lives beside the model
(it imports `onlineVideoDepthAnything` / `VideoPreprocessor` from `src/`)
but is deployment-local today; this directory makes it part of the repo so
deployments fetch the engine and its sidecar from one source.

## Endpoints (auth: `X-Sbs-Token` header on every route except /health)

| route | purpose |
|---|---|
| `GET /health` | liveness + device + queue depth |
| `POST /convert` | full-video conversion: multipart `file` + `input_size`, `max_disp`, `invert` → `{job_id}` |
| `GET /job/{id}` | `{state, stage, pct, frames_done, frames_total, error}` |
| `GET /job/{id}/result` | the SBS MP4 |
| `POST /preview` | **one frame, many depths**: multipart `file` (PNG) + comma-separated semantic `depths` (1920-width reference, scaled by the frame's own width), `invert`, `input_size`, `quality` → `{width, height, images:[{depth_px, jpeg_b64}]}` — one depth inference, many occlusion-aware warps |

`/preview` exists so a UI can let users scrub depth on the frame they are
looking at (seconds) instead of running a full conversion per depth step
(minutes each). `pipeline.preview_frame` reuses the conversion's own
`StereoSplat` code path, so a preview is exactly what `/convert` produces
at that disparity — no second geometry to keep in sync.

## Running

```bash
python -m uvicorn sidecar:app --host 0.0.0.0 --port 8760
# env: SBS_TOKEN_FILE (0600) or SBS_SIDECAR_TOKEN
```

GPU discipline on the reference host: a single cuda device shared with a
production inference server — keep peak residency bounded (the conversion
slices its splat batch to fit ~1.2 GB; previews are one frame), one
concurrent depth job, and verify the neighbour's usage is unchanged
before/after. `preview_smoke.py` checks the `/preview` contract end to end
(N decodable SBS-shaped JPEGs for N requested depths).

## Files

- `sidecar.py` — FastAPI service (jobs queue + routes).
- `pipeline.py` — streaming depth → forward-warp splat → SBS encode, with
  `preview_frame` for the single-frame multi-depth path.
- `forward_warp.py` — vectorized forward splat (StereoCrafter port).
- `preview_smoke.py` — contract smoke test for `/preview`.