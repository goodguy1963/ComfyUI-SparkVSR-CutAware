"""External reference alignment adapted from SparkVSR (Apache-2.0)."""

from __future__ import annotations

import torch
import torch.nn.functional as functional


def center_crop_to_aspect_ratio(tensor: torch.Tensor, target_h: int, target_w: int) -> torch.Tensor:
    _, source_h, source_w = tensor.shape
    target_ratio = target_w / target_h
    source_ratio = source_w / source_h
    if abs(target_ratio - source_ratio) < 1e-3:
        return tensor
    if source_ratio > target_ratio:
        new_w = max(1, int(round(source_h * target_ratio)))
        start = (source_w - new_w) // 2
        return tensor[:, :, start : start + new_w]
    new_h = max(1, int(round(source_w / target_ratio)))
    start = (source_h - new_h) // 2
    return tensor[:, start : start + new_h, :]


def align_reference(tensor: torch.Tensor, target_h: int, target_w: int) -> torch.Tensor:
    tensor = center_crop_to_aspect_ratio(tensor, target_h, target_w)
    if tensor.shape[-2:] != (target_h, target_w):
        tensor = functional.interpolate(
            tensor.unsqueeze(0),
            size=(target_h, target_w),
            mode="bicubic",
            align_corners=False,
        ).squeeze(0)
    return tensor.clamp(-1.0, 1.0)


def prepare_external_references(
    images: torch.Tensor,
    expected_count: int,
    target_h: int,
    target_w: int,
) -> list[torch.Tensor]:
    if not isinstance(images, torch.Tensor) or images.ndim != 4:
        shape = tuple(images.shape) if isinstance(images, torch.Tensor) else type(images).__name__
        raise ValueError(f"enhanced_reference_frames must be [N,H,W,C], got {shape}.")
    if images.shape[-1] not in (3, 4):
        raise ValueError("enhanced_reference_frames must be RGB or RGBA.")
    if images.shape[0] != expected_count:
        raise ValueError(
            f"Expected {expected_count} enhanced reference frames, received {images.shape[0]}."
        )
    result = []
    for image in images:
        tensor = image[..., :3].permute(2, 0, 1).float().mul(2.0).sub(1.0)
        result.append(align_reference(tensor, target_h, target_w))
    return result
