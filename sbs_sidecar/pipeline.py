"""SBS pipeline: oVDA depth (streaming, cache carried across chunks) ->
forward-warp splat -> hole-fill -> side-by-side x264 -> audio mux.

Bounded memory, film-length capable. Design (see the SG1 goal file):
- Replicates oVDA infer_video_depth's per-frame forward + cache update
  (video_depth.py:200-250) but yields per-frame depth and carries
  input_cache across chunks, so GPU memory stays flat for long videos
  (whole-video infer_video_depth calls accumulate T*H*W preds -> CPU RAM blowup).
- Depth->disparity normalization stats are FROZEN after a warm-up pass over
  the first WARMUP frames (only when the video is longer), so the mapping is
  consistent across chunks with no pumping at chunk boundaries. Videos at or
  below the warm-up length buffer their depths and use exact global stats.
- Splat math = StereoCrafter ForwardWarpStereo (validated 2026-12-28):
  disp=(norm*2-1)*max_disp; weights_map=1.414**(disp-disp.min());
  flow=stack((-disp,0),-1); right=fw(im*w,flow)/fw(w,flow); occl=1-fw(ones,flow).
- Holes (occlusion) in the right eye are filled from the left eye (cheap v1;
  diffusion inpainting is a later quality step).
"""
import json
import os
import subprocess
import sys

import numpy as np
import torch
import torch.nn.functional as F
import yaml

REPO = "/mnt/high-speed-storage-0/ovda-bench/OnlineVideoDepthAnything"
sys.path.insert(0, REPO)

from src.models.video_depth import onlineVideoDepthAnything
from src.models.utils.preprocessing import VideoPreprocessor
from forward_warp import forward_warp

DEVICE = "cuda:1"
WARMUP = 128
CHUNK = 64
SPLAT_BATCH = int(os.environ.get("SBS_SPLAT_BATCH", "8"))
JOB_ROOT = "/mnt/high-speed-storage-0/ovda-bench/sbs-sidecar/jobs"

_model = None


def get_model():
    global _model
    if _model is None:
        with open(os.path.join(REPO, "configs/oVDA_c16.yaml")) as f:
            config = yaml.safe_load(f)
        m = onlineVideoDepthAnything(**config["net"])
        ckpt_path = config["pretrained_path"]
        if not os.path.isabs(ckpt_path):
            ckpt_path = os.path.join(REPO, ckpt_path)
        m.load_state_dict(torch.load(ckpt_path, map_location="cpu"))
        m.eval()
        m.to(DEVICE)
        m.half()
        _model = m
    return _model


def ffprobe(path):
    out = subprocess.run(
        ["ffprobe", "-v", "error", "-show_entries",
         "stream=codec_type,width,height,r_frame_rate,nb_frames:format=duration",
         "-of", "json", path],
        capture_output=True, text=True, check=True).stdout
    j = json.loads(out)
    v = next(s for s in j["streams"] if s["codec_type"] == "video")
    has_audio = any(s["codec_type"] == "audio" for s in j["streams"])
    dur = float(j["format"].get("duration") or 0)
    num, den = v["r_frame_rate"].split("/")
    fps = float(num) / float(den) if float(den) else float(num)
    frames = int(v.get("nb_frames") or 0) or int(dur * fps)
    return {"width": int(v["width"]), "height": int(v["height"]),
            "fps": v["r_frame_rate"], "frames": frames, "has_audio": has_audio}


class StereoSplat:
    """StereoCrafter ForwardWarpStereo port, device-agnostic."""

    def __init__(self, eps=1e-6):
        self.eps = eps
        self.fw = forward_warp()

    def __call__(self, im, disp):
        """im: BCHW float [0,1]; disp: B1HW pixel disparity -> right, occlusion(B1HW)."""
        im = im.contiguous()
        disp = disp.contiguous()
        weights_map = disp - disp.min()
        weights_map = 1.414 ** weights_map
        flow = -disp.squeeze(1)
        dummy = torch.zeros_like(flow)
        flow = torch.stack((flow, dummy), dim=-1)
        res_accum = self.fw(im * weights_map, flow)
        mask = self.fw(weights_map, flow)
        mask.clamp_(min=self.eps)
        res = res_accum / mask
        ones = torch.ones_like(disp)
        occlu = self.fw(ones, flow)
        occlu.clamp_(0.0, 1.0)
        occlu = 1.0 - occlu
        return res, occlu


class OVDStream:
    """Per-frame oVDA forward with input_cache carried across chunks.

    The forward + cache-update body replicates infer_video_depth verbatim
    (video_depth.py:200-250); the only difference is that predictions are
    yielded per frame instead of stacked at the end.
    """

    def __init__(self, model, pre, ph, pw):
        self.model = model
        self.pre = pre
        self.cs = 0
        self.mask_indices = torch.tensor(list(range(1, model.cache_size))).to(DEVICE)
        self.input_position = torch.tensor([0, 1]).to(DEVICE)
        self.input_cache = model.setup_cache(ph, pw, DEVICE)
        for key in self.input_cache:
            self.input_cache[key] = self.input_cache[key].half()

    @torch.no_grad()
    def push_chunk(self, chunk_u8):
        """chunk_u8: [n,H,W,C] uint8 -> list of n [ph,pw] float32 numpy depths.

        Preprocessing moves the source-scale tensor to GPU before resizing
        (3*H*W*4 bytes per frame), so 4K chunks are sub-batched to keep that
        transient under ~0.6GB beside Strata's reservation.
        """
        out = []
        n = len(chunk_u8)
        src_bytes = max(3 * chunk_u8.shape[1] * chunk_u8.shape[2] * 4, 1)
        sub = max(1, min(16, int(0.6e9 / src_bytes)))
        for s in range(0, n, sub):
            prepared = self.pre.preprocess(chunk_u8[s:s + sub]).half()
            for i in range(prepared.size(1)):
                input_frame = prepared[:, i, :, :, :].unsqueeze(1).to(DEVICE)
                depth_pred, output_cache = self.model.forward(
                    input_frame,
                    input_cache=self.input_cache,
                    mask_indices=self.mask_indices,
                    input_position=self.input_position,
                )
                depth_pred = depth_pred.squeeze(1).unflatten(0, (1, 1))
                depth_pred = depth_pred.squeeze(dim=0)
                d = depth_pred.detach().cpu().float().reshape(-1)
                out.append(d.view(1, -1))  # [1, ph*pw]; caller reshapes
                if self.cs == self.model.cache_size - 1:
                    for key in self.input_cache:
                        self.input_cache[key] = torch.cat([
                            self.input_cache[key][:, :, :, 1:self.cs, :],
                            output_cache[key],
                            torch.zeros_like(output_cache[key])], dim=3)
                else:
                    for key in self.input_cache:
                        self.input_cache[key][:, :, :, self.cs, :] = output_cache[key][:, :, :, 0, :]
                self.cs += 1
                self.cs = min(self.cs, self.model.cache_size - 1)
                remaining = list(range(self.cs, self.model.cache_size))
                padding = [self.model.cache_size - 1] * (self.cs - 1)
                self.mask_indices = torch.tensor(remaining + padding).to(DEVICE)
                self.input_position = torch.tensor([self.cs, self.cs]).to(DEVICE)
        return out


def _decode_pipe(path, W, H):
    return subprocess.Popen(
        ["ffmpeg", "-v", "error", "-i", path, "-f", "rawvideo", "-pix_fmt", "rgb24", "-"],
        stdout=subprocess.PIPE, bufsize=1 << 28)


def _read_chunk(dec, W, H, W2, H2, n):
    """Read up to n frames -> [k,H2,W2,3] uint8 (k<=n), or None at EOF."""
    fb = W * H * 3
    frames = []
    while len(frames) < n:
        buf = dec.stdout.read(fb)
        if not buf or len(buf) < fb:
            break
        f = np.frombuffer(buf, dtype=np.uint8).reshape(H, W, 3)
        frames.append(f[:H2, :W2])
    if not frames:
        return None
    return np.stack(frames)


def run_job(jobdir, params, progress):
    """Full conversion. progress(stage, frames_done, frames_total)."""
    input_path = os.path.join(jobdir, "input.mp4")
    progress("probe", 0, 0)
    info = ffprobe(input_path)
    W, H = info["width"], info["height"]
    H2, W2 = H - H % 2, W - W % 2
    # Splat transients scale with source pixels (~7 full-size fp32 tensors live
    # inside one forward-warp slice: out, src_flat, idx, idx[valid], contrib,
    # im*weights, left). 4K at batch 4 measured ~4.1GB — over the ~4.3GB that
    # Strata's reservation leaves. Budget ~1.2GB of slice residency instead.
    splat_batch = max(1, min(SPLAT_BATCH, int(1.2e9 / (7 * max(3 * H2 * W2 * 4, 1)))))
    total = max(info["frames"], 1)

    input_size = int(params.get("input_size", 518))
    ratio = max(H, W) / min(H, W)
    if ratio > 1.78:
        input_size = int(input_size * 1.777 / ratio)
        input_size = round(input_size / 14) * 14
    # 4K+ sources: preprocess on CPU — oVDA's GPU preprocess holds several
    # source-scale intermediates at once (measured 3.5GB live at 4K, sub=6),
    # which cannot fit beside Strata's reservation. CPU resize only ships the
    # small process-res tensor to the GPU.
    pre_device = "cpu" if max(W2, H2) > 2560 else DEVICE
    pre = VideoPreprocessor(input_size=input_size, device=pre_device,
                            ensure_multiple_of=14, keep_aspect_ratio=True,
                            resize_method="lower_bound")
    probe_frame = np.zeros((1, H2, W2, 3), dtype=np.uint8)
    prepared = pre.preprocess(probe_frame)
    ph, pw = prepared.size(3), prepared.size(4)

    model = get_model()
    splat = StereoSplat()
    max_disp = float(params.get("max_disp", 20))
    invert = bool(params.get("invert", 0))

    # audio extracted once (muxed at the end)
    audio_path = None
    if info["has_audio"]:
        progress("audio", 0, total)
        audio_path = os.path.join(jobdir, "audio.m4a")
        subprocess.run(["ffmpeg", "-v", "error", "-y", "-i", input_path, "-vn",
                        "-c:a", "aac", "-b:a", "192k", audio_path], check=True)

    # warm-up pass: freeze normalization stats for long videos
    frozen = None
    if total > WARMUP:
        progress("warmup", 0, total)
        dec = _decode_pipe(input_path, W, H)
        stream = OVDStream(model, pre, ph, pw)
        mn, mx = None, None
        seen = 0
        while seen < WARMUP:
            chunk = _read_chunk(dec, W, H, W2, H2, CHUNK)
            if chunk is None:
                break
            depths = stream.push_chunk(chunk)
            arr = torch.stack([d.reshape(ph, pw) for d in depths])
            cmin, cmax = float(arr.min()), float(arr.max())
            mn = cmin if mn is None else min(mn, cmin)
            mx = cmax if mx is None else max(mx, cmax)
            seen += len(depths)
        dec.stdout.close()
        dec.wait()
        frozen = (mn, mx)
        del stream
        torch.cuda.empty_cache() if torch.cuda.is_available() else None

    enc = subprocess.Popen(
        ["ffmpeg", "-v", "error", "-y", "-f", "rawvideo", "-pix_fmt", "rgb24",
         "-s", f"{2 * W2}x{H2}", "-r", info["fps"], "-i", "-",
         "-c:v", "libx264", "-crf", "20", "-preset", "fast", "-pix_fmt", "yuv420p",
         os.path.join(jobdir, "video.mp4")],
        stdin=subprocess.PIPE, bufsize=1 << 28)

    dec = _decode_pipe(input_path, W, H)
    stream = OVDStream(model, pre, ph, pw)
    done = 0
    buffered = None if frozen else ([], [])  # (source chunks, depth chunks) for short videos

    def splat_encode_chunk(frames_u8, depths_flat):
        """frames_u8: [n,H2,W2,3] CPU; depths_flat: list of [1, ph*pw] CPU.

        Slice-centric: each SPLAT_BATCH slice is moved to GPU, splatted,
        encoded, and freed — GPU residency stays ~1.5GB even for long chunks
        (whole-chunk fp32 residency OOM'd beside Strata's reservation).
        """
        n = len(depths_flat)
        dmin, dmax = frozen
        span = max(dmax - dmin, 1e-8)
        for s in range(0, n, splat_batch):
            e = min(s + splat_batch, n)
            left = torch.from_numpy(frames_u8[s:e]).permute(0, 3, 1, 2).float().div_(255.0).to(DEVICE)
            dstack = torch.stack([d.reshape(1, ph, pw) for d in depths_flat[s:e]]).to(DEVICE)
            dsrc = F.interpolate(dstack, size=(H2, W2), mode="bilinear",
                                 align_corners=True).squeeze(1)
            dnorm = ((dsrc - dmin) / span).clamp(0.0, 1.0)
            if invert:
                dnorm = 1.0 - dnorm
            disp = (dnorm * 2.0 - 1.0) * max_disp  # [k,H2,W2]
            right, occlu = splat(left, disp.unsqueeze(1))
            # occlu is already [k,1,H,W] (fw of ones_like(disp)) — broadcasts over C
            filled = right * (1.0 - occlu) + left * occlu
            sbs = torch.cat([left, filled], dim=3)
            out = (sbs.permute(0, 2, 3, 1).clamp(0.0, 1.0) * 255.0).to(torch.uint8)
            for f in out.cpu().numpy():
                enc.stdin.write(f.tobytes())
            del left, dstack, dsrc, dnorm, disp, right, occlu, filled, sbs, out

    while True:
        chunk = _read_chunk(dec, W, H, W2, H2, CHUNK)
        if chunk is None:
            break
        depths = stream.push_chunk(chunk)
        flat = [d for d in depths]
        if frozen is None:
            buffered[0].append(chunk)
            buffered[1].append(flat)
        else:
            splat_encode_chunk(chunk, flat)
            torch.cuda.empty_cache()
        done += len(depths)
        progress("convert", done, total)

    if frozen is None:
        src_chunks, d_chunks = buffered
        all_d = torch.stack([d.reshape(ph, pw) for ch in d_chunks for d in ch])
        mn, mx = float(all_d.min()), float(all_d.max())
        frozen = (mn, mx)
        del all_d
        for frames_u8, flats in zip(src_chunks, d_chunks):
            splat_encode_chunk(frames_u8, flats)
            torch.cuda.empty_cache()
        done = sum(len(c) for c in d_chunks)

    dec.stdout.close()
    dec.wait()
    enc.stdin.close()
    if enc.wait() != 0:
        raise RuntimeError("x264 encode failed")

    progress("mux", done, total)
    result_path = os.path.join(jobdir, "result.mp4")
    if audio_path:
        subprocess.run(["ffmpeg", "-v", "error", "-y", "-i",
                        os.path.join(jobdir, "video.mp4"), "-i", audio_path,
                        "-c:v", "copy", "-c:a", "copy", result_path], check=True)
    else:
        os.replace(os.path.join(jobdir, "video.mp4"), result_path)
    progress("done", total, total)
    return result_path
# ---------------------------------------------------------------------------
# Live depth preview: ONE frame, MANY depths
# ---------------------------------------------------------------------------
# SNIPPET: append to the engine bundle's pipeline.py — np, torch, F, DEVICE,
# VideoPreprocessor, OVDStream, StereoSplat and get_model all come from that
# module, hence the isolated-lint suppression below.
# pyright: reportUndefinedVariable=false

def _prep(W, H, input_size):
    """Preprocessor + process dims (ph, pw) for a WxH frame.

    Mirrors run_job's setup block deliberately: keeping run_job byte-identical
    protects the proven conversion path, and unifying the two is offered as a
    follow-up rather than smuggled into this feature.
    """
    ratio = max(H, W) / max(min(H, W), 1)
    if ratio > 1.78:
        input_size = int(input_size * 1.777 / ratio)
        input_size = round(input_size / 14) * 14
    pre_device = "cpu" if max(W, H) > 2560 else DEVICE
    pre = VideoPreprocessor(input_size=input_size, device=pre_device,
                            ensure_multiple_of=14, keep_aspect_ratio=True,
                            resize_method="lower_bound")
    probe = np.zeros((1, H - H % 2, W - W % 2, 3), dtype=np.uint8)
    prepared = pre.preprocess(probe)
    return pre, prepared.size(3), prepared.size(4)


def preview_frame(path, depths_semantic, invert=False, input_size=518,
                  eye_w=480, quality=78):
    """SBS preview JPEGs of a SINGLE frame across many stereo depths.

    depths_semantic: semantic depth values — the 1920-width-reference unit
    the consuming room's slider uses; each is scaled by this frame's own
    width before warping, so one setting means one perceived strength on
    any resolution. Returns ([(depth_px, jpeg_bytes)], W, H).

    A still has no temporal consistency to preserve, so the normalization
    stats are this frame's own min/max (no warm-up pass). GPU footprint is
    one frame of tensors — safe beside a running conversion job: the model
    is inference-read-only and each caller carries its own stream cache;
    the conversion's slice residency is the big resident, not this.

    eye_w: per-eye preview width (the pair downscales to 2*eye_w); the
    conversion path keeps full resolution — this is a UI preview.
    """
    import io as _io

    from PIL import Image

    im = Image.open(path).convert("RGB")
    W, H = im.size
    H2, W2 = H - H % 2, W - W % 2
    if (W2, H2) != (W, H):
        im = im.crop((0, 0, W2, H2))
    arr = np.asarray(im)[None, ...].astype(np.uint8)  # [1,H2,W2,3]

    pre, ph, pw = _prep(W2, H2, input_size)
    model = get_model()
    stream = OVDStream(model, pre, ph, pw)
    depth = stream.push_chunk(arr)[0].reshape(ph, pw)
    dmin, dmax = float(depth.min()), float(depth.max())
    span = max(dmax - dmin, 1e-8)
    splat = StereoSplat()

    left = (torch.from_numpy(arr).permute(0, 3, 1, 2).float()
            .div_(255.0).to(DEVICE))
    dsrc = F.interpolate(depth.reshape(1, 1, ph, pw), size=(H2, W2),
                         mode="bilinear", align_corners=True).squeeze(1)
    # splat's im is on DEVICE — match it (run_job moves the depth stack to
    # DEVICE for the same reason)
    dsrc = dsrc.to(DEVICE)
    dnorm = ((dsrc - dmin) / span).clamp(0.0, 1.0)
    if invert:
        dnorm = 1.0 - dnorm

    out_images = []
    scale = W / 1920.0
    tw = min(2 * W2, eye_w * 2)
    th = max(1, int(round(H2 * tw / (2.0 * W2))))
    for sem in depths_semantic:
        # dnorm is [1,H2,W2] (batch kept) — ONE unsqueeze gives splat's B1HW
        disp = ((dnorm * 2.0 - 1.0) * (float(sem) * scale)).unsqueeze(1)
        right, occlu = splat(left, disp)
        filled = right * (1.0 - occlu) + left * occlu
        sbs = torch.cat([left, filled], dim=3)
        frame = (sbs.permute(0, 2, 3, 1).clamp(0.0, 1.0) * 255.0
                 ).to(torch.uint8)
        img = Image.fromarray(frame[0].cpu().numpy())
        if img.size != (tw, th):
            img = img.resize((tw, th), Image.LANCZOS)
        buf = _io.BytesIO()
        img.save(buf, "JPEG", quality=quality)
        out_images.append((round(float(sem) * scale, 2), buf.getvalue()))
        del right, occlu, filled, sbs, frame
    torch.cuda.empty_cache()
    return out_images, W, H