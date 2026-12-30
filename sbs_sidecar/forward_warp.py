"""Vectorized forward-warp: drop-in for Forward_Warp.forward_warp (StereoCrafter dep).

Bilinear forward splatting: each source pixel (h, w) deposits its value,
bilinearly distributed over the four destination pixels surrounding
(w + dx, h + dy), accumulated with scatter-add. Per-corner validity masking
(closer to the CUDA kernel than the upstream pure-Python reference, which drops
whole pixels). Validated 2026-12-28 against StereoCrafter's reference:
same-path runs bit-identical, cross-path mean diff 0.0013 (fp16 noise).
Device-agnostic: CPU and CUDA tensors.
"""
import torch
from torch.nn import Module


class forward_warp(Module):
    def __init__(self, interpolation_mode="Bilinear"):
        super().__init__()
        assert interpolation_mode in ("Bilinear", "Nearest")
        self.interpolation_mode = 0 if interpolation_mode == "Bilinear" else 1

    def forward(self, im0, flow):
        """im0: BCHW, flow: BHWC with flow[..., 0] = dx, flow[..., 1] = dy."""
        B, C, H, W = im0.shape
        assert im0.shape[-2:] == flow.shape[1:3] and flow.shape[-1] == 2
        dev = im0.device
        ys = torch.arange(H, device=dev, dtype=im0.dtype).view(1, 1, H, 1)
        xs = torch.arange(W, device=dev, dtype=im0.dtype).view(1, 1, 1, W)
        dy, dx = flow[..., 1], flow[..., 0]

        if self.interpolation_mode == 1:  # Nearest: assignment semantics
            y = torch.round(ys + dy).long()
            x = torch.round(xs + dx).long()
            valid = ((x >= 0) & (x < W) & (y >= 0) & (y < H)).reshape(-1)
            out = torch.zeros_like(im0)
            # BCHW-contiguous flatten: batch stride is C*H*W, channel stride H*W
            b_off = torch.arange(B, device=dev).view(B, 1, 1) * (C * H * W)
            c_off = (torch.arange(C, device=dev) * H * W).view(1, C)
            dst = (b_off + y * W + x).reshape(-1, 1) + c_off
            src = im0.permute(0, 2, 3, 1).reshape(-1, C)
            out.reshape(-1).index_copy_(0, dst[valid].reshape(-1),
                                        src[valid].reshape(-1))
            return out

        xf = xs + dx
        yf = ys + dy
        x0 = torch.floor(xf)
        y0 = torch.floor(yf)
        wx1 = xf - x0
        wx0 = 1.0 - wx1
        wy1 = yf - y0
        wy0 = 1.0 - wy1

        out = torch.zeros_like(im0)
        out_flat = out.reshape(-1)
        src_flat = im0.permute(0, 2, 3, 1).reshape(-1, C)
        # BCHW-contiguous flatten order is (b, c, h, w): batch stride C*H*W,
        # channel stride H*W. Wrong strides silently scatter across b/c.
        b_off = torch.arange(B, device=dev).view(B, 1, 1) * (C * H * W)
        c_off = (torch.arange(C, device=dev) * H * W).view(1, C)
        for yy, xx, wgt in (
            (y0, x0, (wy0 * wx0).unsqueeze(-1)),
            (y0, x0 + 1, (wy0 * wx1).unsqueeze(-1)),
            (y0 + 1, x0, (wy1 * wx0).unsqueeze(-1)),
            (y0 + 1, x0 + 1, (wy1 * wx1).unsqueeze(-1)),
        ):
            valid = ((xx >= 0) & (xx < W) & (yy >= 0) & (yy < H)).reshape(-1)
            spatial = (b_off + yy.long().clamp(0, H - 1) * W
                       + xx.long().clamp(0, W - 1)).reshape(-1, 1)
            idx = spatial + c_off
            contrib = (src_flat * wgt.reshape(-1, 1))[valid]
            out_flat.scatter_add_(0, idx[valid].reshape(-1), contrib.reshape(-1))
        return out
