"""Shot detection and reference planning for cut-aware SparkVSR inference."""

from __future__ import annotations

import math
from collections.abc import Callable
from typing import Any

import numpy as np
import torch

PLAN_SCHEMA = "sparkvsr_cut_plan"
PLAN_VERSION = 1


def validate_image_batch(frames: torch.Tensor, name: str = "frames") -> None:
    if not isinstance(frames, torch.Tensor):
        raise ValueError(f"{name} must be a torch.Tensor.")
    if frames.ndim != 4:
        raise ValueError(f"{name} must have shape [N,H,W,C], got {tuple(frames.shape)}.")
    if frames.shape[0] < 1:
        raise ValueError(f"{name} must contain at least one frame.")
    if frames.shape[-1] not in (3, 4):
        raise ValueError(f"{name} must contain RGB or RGBA frames, got {frames.shape[-1]} channels.")


def resolve_fps(fps_override: float, video_info: dict[str, Any] | None) -> tuple[float, str]:
    override = float(fps_override or 0.0)
    if not math.isfinite(override) or override < 0:
        raise ValueError("fps_override must be finite and non-negative.")
    if override > 0:
        return override, "fps_override"
    loaded_fps = float((video_info or {}).get("loaded_fps") or 0.0)
    if loaded_fps > 0 and math.isfinite(loaded_fps):
        return loaded_fps, "video_info.loaded_fps"
    raise ValueError(
        "No valid FPS available. Connect VHS_VIDEOINFO or set fps_override to a value greater than 0."
    )


def validate_temporal_settings(chunk_len: int, overlap_t: int) -> None:
    if chunk_len < 0:
        raise ValueError("chunk_len must be 0 or a positive 8n+1 value.")
    if chunk_len and ((chunk_len - 1) % 8 != 0 or chunk_len < 9):
        raise ValueError("chunk_len must be 0 or satisfy 8n+1 with a minimum of 9 (for example 49).")
    if overlap_t < 0 or overlap_t % 4 != 0:
        raise ValueError("overlap_t must be non-negative and divisible by 4.")
    if chunk_len and overlap_t >= chunk_len:
        raise ValueError("overlap_t must be smaller than chunk_len.")


def padded_frame_count(frame_count: int) -> int:
    """Return the minimum temporal size that is at least 9 and satisfies 8n+1."""
    if frame_count < 1:
        raise ValueError("frame_count must be positive.")
    target = max(9, int(frame_count))
    remainder = (target - 1) % 8
    return target if remainder == 0 else target + (8 - remainder)


def make_temporal_chunks(total_frames: int, chunk_len: int, overlap_t: int = 8) -> list[tuple[int, int]]:
    """Split a padded shot into full, overlapping SparkVSR windows."""
    if total_frames < 1:
        raise ValueError("total_frames must be positive.")
    validate_temporal_settings(chunk_len, overlap_t)
    if chunk_len == 0 or total_frames <= chunk_len:
        return [(0, total_frames)]

    stride = chunk_len - overlap_t
    starts = list(range(0, total_frames - chunk_len + 1, stride)) or [0]
    final_start = total_frames - chunk_len
    if final_start > starts[-1]:
        starts.append(final_start)
    return [(start, start + chunk_len) for start in dict.fromkeys(starts)]


def detect_cut_frames(
    frames: torch.Tensor,
    fps: float,
    adaptive_threshold: float,
    min_scene_seconds: float,
    window_width: int,
    min_content_value: float,
    progress: Callable[[int], None] | None = None,
) -> list[int]:
    """Run PySceneDetect's AdaptiveDetector directly on a ComfyUI IMAGE batch."""
    validate_image_batch(frames)
    if fps <= 0 or not math.isfinite(fps):
        raise ValueError("fps must be finite and greater than 0.")
    if adaptive_threshold <= 0:
        raise ValueError("adaptive_threshold must be greater than 0.")
    if min_scene_seconds < 0:
        raise ValueError("min_scene_seconds must be non-negative.")
    if window_width < 1:
        raise ValueError("detector_window_width must be at least 1.")

    try:
        from scenedetect import AdaptiveDetector, FrameTimecode
    except ImportError as exc:
        raise RuntimeError(
            "Scene detection requires scenedetect-headless==0.7. Install this node's requirements.txt."
        ) from exc

    detector = AdaptiveDetector(
        adaptive_threshold=float(adaptive_threshold),
        min_scene_len=float(min_scene_seconds),
        window_width=int(window_width),
        min_content_val=float(min_content_value),
    )
    cuts: list[int] = []
    for index in range(frames.shape[0]):
        rgb = (
            frames[index, :, :, :3]
            .detach()
            .float()
            .clamp(0.0, 1.0)
            .mul(255.0)
            .to(torch.uint8)
            .cpu()
            .numpy()
        )
        bgr = np.ascontiguousarray(rgb[:, :, ::-1])
        timecode = FrameTimecode(index, fps=fps)
        for cut in detector.process_frame(timecode, bgr):
            cut_index = int(cut.frame_num)
            if 0 < cut_index < frames.shape[0]:
                cuts.append(cut_index)
        if progress:
            progress(1)
    return sorted(set(cuts))


def _align_reference_index(candidate: int, start: int, end: int) -> int:
    """Choose the nearest multiple-of-four index inside [start, end)."""
    if end <= start:
        raise ValueError("Cannot choose a reference from an empty range.")
    first_aligned = ((start + 3) // 4) * 4
    last_aligned = ((end - 1) // 4) * 4
    if first_aligned > last_aligned:
        return min(max(candidate, start), end - 1)
    nearest = int(round(candidate / 4.0)) * 4
    return min(max(nearest, first_aligned), last_aligned)


def _select_window_reference(
    window: tuple[int, int],
    window_index: int,
    window_count: int,
    actual_frames: int,
    fps: float,
    overlap_t: int,
    reference_offset_seconds: float,
) -> int:
    start, end = window
    valid_start = start if window_index == 0 else start + overlap_t // 2
    valid_end = end if window_index == window_count - 1 else end - overlap_t // 2
    valid_start = min(valid_start, actual_frames - 1)
    valid_end = min(valid_end, actual_frames)
    if valid_end <= valid_start:
        valid_start = min(start, actual_frames - 1)
        valid_end = min(end, actual_frames)
    span = max(1, valid_end - valid_start)
    offset_frames = max(0, int(round(reference_offset_seconds * fps)))
    candidate = valid_start + min(offset_frames, (span - 1) // 2)
    return _align_reference_index(candidate, valid_start, valid_end)


def build_cut_plan(
    frames: torch.Tensor,
    fps: float,
    fps_source: str,
    cut_frames: list[int],
    adaptive_threshold: float,
    min_scene_seconds: float,
    window_width: int,
    min_content_value: float,
    reference_offset_seconds: float,
    chunk_len: int,
    overlap_t: int,
) -> dict[str, Any]:
    validate_image_batch(frames)
    validate_temporal_settings(chunk_len, overlap_t)
    if reference_offset_seconds < 0:
        raise ValueError("reference_offset_seconds must be non-negative.")

    frame_count, height, width, _ = map(int, frames.shape)
    boundaries = [0] + sorted({int(cut) for cut in cut_frames if 0 < cut < frame_count}) + [frame_count]
    shots: list[dict[str, Any]] = []
    all_references: list[dict[str, int]] = []

    for shot_index, (shot_start, shot_end) in enumerate(zip(boundaries, boundaries[1:])):
        shot_frames = shot_end - shot_start
        padded_frames = padded_frame_count(shot_frames)
        effective_chunk_len = chunk_len if chunk_len and padded_frames > chunk_len else 0
        windows = make_temporal_chunks(padded_frames, effective_chunk_len, overlap_t)

        local_indices: list[int] = []
        for window_index, window in enumerate(windows):
            selected = _select_window_reference(
                window,
                window_index,
                len(windows),
                shot_frames,
                fps,
                overlap_t if effective_chunk_len else 0,
                reference_offset_seconds,
            )
            if selected not in local_indices:
                local_indices.append(selected)

        for window in windows:
            if not any(window[0] <= index < window[1] for index in local_indices):
                selected = _select_window_reference(
                    window,
                    windows.index(window),
                    len(windows),
                    shot_frames,
                    fps,
                    overlap_t if effective_chunk_len else 0,
                    reference_offset_seconds,
                )
                local_indices.append(selected)
        local_indices = sorted(set(local_indices))

        shot_references = []
        for local_index in local_indices:
            reference = {
                "batch_index": -1,
                "global_index": shot_start + local_index,
                "local_index": local_index,
            }
            shot_references.append(reference)
            all_references.append(reference)

        shots.append(
            {
                "index": shot_index,
                "start_frame": shot_start,
                "end_frame": shot_end,
                "start_second": shot_start / fps,
                "end_second": shot_end / fps,
                "frame_count": shot_frames,
                "padded_frame_count": padded_frames,
                "effective_chunk_len": effective_chunk_len,
                "windows": [{"start": start, "end": end} for start, end in windows],
                "references": shot_references,
            }
        )

    all_references.sort(key=lambda item: item["global_index"])
    for batch_index, reference in enumerate(all_references):
        reference["batch_index"] = batch_index

    plan: dict[str, Any] = {
        "schema": PLAN_SCHEMA,
        "version": PLAN_VERSION,
        "frame_count": frame_count,
        "height": height,
        "width": width,
        "fps": float(fps),
        "fps_source": fps_source,
        "detector": {
            "name": "AdaptiveDetector",
            "adaptive_threshold": float(adaptive_threshold),
            "min_scene_seconds": float(min_scene_seconds),
            "window_width": int(window_width),
            "min_content_value": float(min_content_value),
        },
        "temporal": {
            "chunk_len": int(chunk_len),
            "overlap_t": int(overlap_t),
            "reference_offset_seconds": float(reference_offset_seconds),
        },
        "reference_count": len(all_references),
        "shots": shots,
    }
    validate_cut_plan(plan, frames)
    return plan


def validate_cut_plan(plan: dict[str, Any], frames: torch.Tensor | None = None) -> None:
    if not isinstance(plan, dict) or plan.get("schema") != PLAN_SCHEMA or plan.get("version") != PLAN_VERSION:
        raise ValueError("cut_plan has an unsupported schema or version.")
    frame_count = int(plan.get("frame_count") or 0)
    if frame_count < 1:
        raise ValueError("cut_plan.frame_count must be positive.")
    fps = float(plan.get("fps") or 0.0)
    if fps <= 0 or not math.isfinite(fps):
        raise ValueError("cut_plan.fps must be finite and positive.")
    validate_temporal_settings(
        int(plan.get("temporal", {}).get("chunk_len", -1)),
        int(plan.get("temporal", {}).get("overlap_t", -1)),
    )

    if frames is not None:
        validate_image_batch(frames)
        if tuple(frames.shape[:3]) != (frame_count, int(plan["height"]), int(plan["width"])):
            raise ValueError(
                "frames do not match cut_plan: "
                f"expected {(frame_count, plan['height'], plan['width'])}, got {tuple(frames.shape[:3])}."
            )

    expected_start = 0
    batch_indices: list[int] = []
    for shot_position, shot in enumerate(plan.get("shots") or []):
        start = int(shot.get("start_frame", -1))
        end = int(shot.get("end_frame", -1))
        if int(shot.get("index", -1)) != shot_position or start != expected_start or end <= start:
            raise ValueError("cut_plan shots must be ordered, contiguous, and non-empty.")
        if int(shot.get("frame_count", -1)) != end - start:
            raise ValueError("cut_plan shot frame_count is inconsistent.")
        if int(shot.get("padded_frame_count", -1)) != padded_frame_count(end - start):
            raise ValueError("cut_plan shot padding is inconsistent.")
        local_refs = []
        for reference in shot.get("references") or []:
            local_index = int(reference.get("local_index", -1))
            global_index = int(reference.get("global_index", -1))
            if not 0 <= local_index < end - start or global_index != start + local_index:
                raise ValueError("cut_plan contains a reference outside its shot.")
            local_refs.append(local_index)
            batch_indices.append(int(reference.get("batch_index", -1)))
        for window in shot.get("windows") or []:
            window_start, window_end = int(window["start"]), int(window["end"])
            if not any(window_start <= index < window_end for index in local_refs):
                raise ValueError(f"Shot {shot_position} contains a SparkVSR window without a reference.")
        expected_start = end
    if expected_start != frame_count:
        raise ValueError("cut_plan shots do not cover the complete video.")
    if batch_indices != list(range(len(batch_indices))) or len(batch_indices) != int(plan.get("reference_count", -1)):
        raise ValueError("cut_plan reference batch indices are inconsistent.")


def reference_global_indices(plan: dict[str, Any]) -> list[int]:
    validate_cut_plan(plan)
    references = [reference for shot in plan["shots"] for reference in shot["references"]]
    return [item["global_index"] for item in sorted(references, key=lambda item: item["batch_index"])]
