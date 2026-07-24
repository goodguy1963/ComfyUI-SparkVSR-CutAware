"""SparkVSR tensor preprocessing and temporal/spatial tiling helpers.

Adapted from taco-group/SparkVSR commit
93a8b1a1ee9f4458ffc3da02b34bdefde4eb09d8 (Apache-2.0).
"""

from __future__ import annotations

from typing import Optional

import torch
import torch.nn.functional as functional

from .planning import make_temporal_chunks, padded_frame_count


def preprocess_frames(
    frames: torch.Tensor,
    upscale: int = 4,
    target_h: Optional[int] = None,
    target_w: Optional[int] = None,
    upscale_mode: str = "bilinear",
) -> tuple[torch.Tensor, int, int, int, tuple[int, int]]:
    """Convert ComfyUI frames to padded [1,C,F,H,W] SparkVSR input."""
    if frames.ndim != 4 or frames.shape[0] < 1 or frames.shape[-1] not in (3, 4):
        raise ValueError(f"Expected non-empty [F,H,W,C] RGB/RGBA frames, got {tuple(frames.shape)}.")
    frames = frames[..., :3]
    original_frames, original_h, original_w, _ = frames.shape
    video = frames.permute(0, 3, 1, 2).float().mul(255.0)

    target_frames = padded_frame_count(original_frames)
    pad_f = target_frames - original_frames
    if pad_f:
        video = torch.cat([video, video[-1:].expand(pad_f, -1, -1, -1)], dim=0)

    pad_h_s4 = (4 - original_h % 4) % 4
    pad_w_s4 = (4 - original_w % 4) % 4
    if pad_h_s4 or pad_w_s4:
        video = functional.pad(video, (0, pad_w_s4, 0, pad_h_s4))
    padded_h = original_h + pad_h_s4
    padded_w = original_w + pad_w_s4

    explicit_target = target_h is not None and target_w is not None
    if explicit_target:
        output_h, output_w = int(target_h), int(target_w)
    else:
        output_h, output_w = padded_h * int(upscale), padded_w * int(upscale)
    if output_h < 1 or output_w < 1:
        raise ValueError("Target dimensions must be positive.")

    interpolation = {"size": (output_h, output_w), "mode": upscale_mode}
    if upscale_mode in ("bilinear", "bicubic"):
        interpolation["align_corners"] = False
    video_up = functional.interpolate(video, **interpolation)

    pad_h_16 = (16 - output_h % 16) % 16
    pad_w_16 = (16 - output_w % 16) % 16
    if pad_h_16 or pad_w_16:
        video_up = functional.pad(video_up, (0, pad_w_16, 0, pad_h_16))

    if explicit_target:
        remove_pad_h, remove_pad_w = pad_h_16, pad_w_16
    else:
        remove_pad_h = pad_h_s4 * int(upscale) + pad_h_16
        remove_pad_w = pad_w_s4 * int(upscale) + pad_w_16

    video_up = video_up.div(255.0).mul(2.0).sub(1.0)
    video_up = video_up.unsqueeze(0).permute(0, 2, 1, 3, 4).contiguous()
    return video_up, pad_f, remove_pad_h, remove_pad_w, (original_h, original_w)


def remove_padding(video: torch.Tensor, pad_f: int, pad_h: int, pad_w: int) -> torch.Tensor:
    if pad_f:
        video = video[:, :, :-pad_f]
    if pad_h:
        video = video[:, :, :, :-pad_h]
    if pad_w:
        video = video[:, :, :, :, :-pad_w]
    return video


def make_spatial_tiles(
    height: int,
    width: int,
    tile_size_hw: tuple[int, int],
    overlap_hw: tuple[int, int] = (32, 32),
) -> list[tuple[int, int, int, int]]:
    tile_h, tile_w = tile_size_hw
    overlap_h, overlap_w = overlap_hw
    if tile_h == 0 and tile_w == 0:
        return [(0, height, 0, width)]
    if tile_h <= overlap_h or tile_w <= overlap_w:
        raise ValueError("Tile dimensions must be greater than their overlaps.")
    def axis_tiles(size: int, tile: int, overlap: int) -> list[tuple[int, int]]:
        if tile >= size:
            return [(0, size)]
        stride = tile - overlap
        starts = list(range(0, size - overlap, stride))
        if not starts or starts[-1] + tile < size:
            starts.append(size - tile)
        if len(starts) >= 2 and starts[-1] + tile > size:
            starts.pop()
        result = []
        for start in starts:
            end = min(start + tile, size)
            if end + stride > size:
                end = size
            result.append((start, end))
        return result

    return [
        (top, bottom, left, right)
        for top, bottom in axis_tiles(height, tile_h, overlap_h)
        for left, right in axis_tiles(width, tile_w, overlap_w)
    ]


def get_valid_tile_region(
    t_start: int,
    t_end: int,
    h_start: int,
    h_end: int,
    w_start: int,
    w_end: int,
    video_shape: tuple[int, ...],
    overlap_t: int,
    overlap_h: int,
    overlap_w: int,
) -> dict[str, int]:
    _, _, total_f, total_h, total_w = video_shape
    valid_t_start = 0 if t_start == 0 else overlap_t // 2
    valid_t_end = t_end - t_start if t_end == total_f else t_end - t_start - overlap_t // 2
    valid_h_start = 0 if h_start == 0 else overlap_h // 2
    valid_h_end = h_end - h_start if h_end == total_h else h_end - h_start - overlap_h // 2
    valid_w_start = 0 if w_start == 0 else overlap_w // 2
    valid_w_end = w_end - w_start if w_end == total_w else w_end - w_start - overlap_w // 2
    return {
        "valid_t_start": valid_t_start,
        "valid_t_end": valid_t_end,
        "valid_h_start": valid_h_start,
        "valid_h_end": valid_h_end,
        "valid_w_start": valid_w_start,
        "valid_w_end": valid_w_end,
        "out_t_start": t_start + valid_t_start,
        "out_t_end": t_start + valid_t_end,
        "out_h_start": h_start + valid_h_start,
        "out_h_end": h_start + valid_h_end,
        "out_w_start": w_start + valid_w_start,
        "out_w_end": w_start + valid_w_end,
    }


__all__ = [
    "get_valid_tile_region",
    "make_spatial_tiles",
    "make_temporal_chunks",
    "preprocess_frames",
    "remove_padding",
]
