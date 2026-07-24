"""ComfyUI node definitions for cut-aware SparkVSR."""

from __future__ import annotations

import json
import math
import time
from typing import Any

import torch

from .core.inference import run_sparkvsr
from .core.model_loader import load_sparkvsr_pipeline
from .core.planning import (
    build_cut_plan,
    detect_cut_frames,
    reference_global_indices,
    resolve_fps,
    validate_cut_plan,
    validate_image_batch,
    validate_temporal_settings,
)
from .core.preprocess import preprocess_frames, remove_padding
from .core.references import prepare_external_references

CATEGORY = "SparkVSR/Cut-Aware"


def _progress_bar(total: int):
    try:
        import comfy.utils

        return comfy.utils.ProgressBar(total)
    except Exception:
        return None


def _update_progress(progress: Any, amount: int = 1) -> None:
    if progress is not None:
        progress.update(amount)


class SparkVSRCutAwarePlanner:
    """Detect shots and emit raw reference frames plus a tensor-free execution plan."""

    DESCRIPTION = (
        "Detects scene cuts directly in an IMAGE batch and selects one stable reference "
        "for every SparkVSR temporal window. Send reference_frames through any image "
        "upscaler, then connect them and cut_plan to SparkVSR Cut-Aware Runner."
    )
    CATEGORY = CATEGORY
    RETURN_TYPES = ("IMAGE", "SPARKVSR_CUT_PLAN", "INT", "STRING")
    RETURN_NAMES = ("reference_frames", "cut_plan", "shot_count", "plan_json")
    FUNCTION = "plan"

    @classmethod
    def INPUT_TYPES(cls):
        return {
            "required": {
                "frames": ("IMAGE", {"tooltip": "Sequential source video frames."}),
                "fps_override": (
                    "FLOAT",
                    {
                        "default": 0.0,
                        "min": 0.0,
                        "max": 240.0,
                        "step": 0.001,
                        "tooltip": "0 uses video_info.loaded_fps. A positive value overrides it.",
                    },
                ),
                "adaptive_threshold": (
                    "FLOAT",
                    {"default": 3.0, "min": 0.1, "max": 255.0, "step": 0.1},
                ),
                "min_scene_seconds": (
                    "FLOAT",
                    {"default": 0.6, "min": 0.0, "max": 30.0, "step": 0.1},
                ),
                "detector_window_width": (
                    "INT",
                    {"default": 2, "min": 1, "max": 10, "step": 1},
                ),
                "min_content_value": (
                    "FLOAT",
                    {"default": 15.0, "min": 0.0, "max": 255.0, "step": 0.5},
                ),
                "reference_offset_seconds": (
                    "FLOAT",
                    {
                        "default": 0.5,
                        "min": 0.0,
                        "max": 10.0,
                        "step": 0.05,
                        "tooltip": "Stable offset from each temporal window's kept region.",
                    },
                ),
                "chunk_len": (
                    "INT",
                    {
                        "default": 49,
                        "min": 0,
                        "max": 4097,
                        "step": 8,
                        "tooltip": "0 uses the complete shot. Otherwise use an 8n+1 value.",
                    },
                ),
                "overlap_t": (
                    "INT",
                    {"default": 8, "min": 0, "max": 512, "step": 4},
                ),
            },
            "optional": {
                "video_info": (
                    "VHS_VIDEOINFO",
                    {"tooltip": "Connect VHS Load Video's video_info output."},
                ),
            },
        }

    def plan(
        self,
        frames: torch.Tensor,
        fps_override: float,
        adaptive_threshold: float,
        min_scene_seconds: float,
        detector_window_width: int,
        min_content_value: float,
        reference_offset_seconds: float,
        chunk_len: int,
        overlap_t: int,
        video_info: dict[str, Any] | None = None,
    ):
        validate_image_batch(frames)
        validate_temporal_settings(int(chunk_len), int(overlap_t))
        fps, fps_source = resolve_fps(fps_override, video_info)
        progress = _progress_bar(int(frames.shape[0]))
        cuts = detect_cut_frames(
            frames=frames,
            fps=fps,
            adaptive_threshold=adaptive_threshold,
            min_scene_seconds=min_scene_seconds,
            window_width=detector_window_width,
            min_content_value=min_content_value,
            progress=lambda amount: _update_progress(progress, amount),
        )
        plan = build_cut_plan(
            frames=frames,
            fps=fps,
            fps_source=fps_source,
            cut_frames=cuts,
            adaptive_threshold=adaptive_threshold,
            min_scene_seconds=min_scene_seconds,
            window_width=detector_window_width,
            min_content_value=min_content_value,
            reference_offset_seconds=reference_offset_seconds,
            chunk_len=int(chunk_len),
            overlap_t=int(overlap_t),
        )
        indices = reference_global_indices(plan)
        references = frames[indices, :, :, :3].detach().float().clamp(0.0, 1.0)
        report = json.dumps(plan, indent=2, ensure_ascii=False)
        return references, plan, len(plan["shots"]), report


class SparkVSRCutAwareRunner:
    """Run a standalone SparkVSR pipeline independently for every planned shot."""

    DESCRIPTION = (
        "Runs SparkVSR once per detected shot, preventing temporal or reference context "
        "from crossing cuts. The enhanced reference batch must preserve Planner order."
    )
    CATEGORY = CATEGORY
    RETURN_TYPES = ("IMAGE", "FLOAT", "STRING")
    RETURN_NAMES = ("frames", "fps", "run_report")
    FUNCTION = "run"

    @classmethod
    def INPUT_TYPES(cls):
        return {
            "required": {
                "frames": ("IMAGE",),
                "enhanced_reference_frames": ("IMAGE",),
                "cut_plan": ("SPARKVSR_CUT_PLAN",),
                "model_path": (
                    "STRING",
                    {
                        "default": "JiongzeYu/SparkVSR",
                        "tooltip": "Hugging Face repo ID or local model directory.",
                    },
                ),
                "dtype": (["bfloat16", "float16", "float32"], {"default": "bfloat16"}),
                "device": ("STRING", {"default": "cuda:0"}),
                "cpu_offload": ("BOOLEAN", {"default": False}),
                "vae_slicing": ("BOOLEAN", {"default": False}),
                "vae_tiling": ("BOOLEAN", {"default": True}),
                "upscale": ("INT", {"default": 4, "min": 1, "max": 8}),
                "target_width": ("INT", {"default": 0, "min": 0, "max": 16384, "step": 8}),
                "target_height": ("INT", {"default": 0, "min": 0, "max": 16384, "step": 8}),
                "upscale_mode": (["bilinear", "bicubic", "nearest"], {"default": "bilinear"}),
                "ref_guidance_scale": (
                    "FLOAT",
                    {"default": 1.0, "min": 0.0, "max": 10.0, "step": 0.1},
                ),
                "tile_size_h": ("INT", {"default": 0, "min": 0, "max": 8192, "step": 16}),
                "tile_size_w": ("INT", {"default": 0, "min": 0, "max": 8192, "step": 16}),
                "overlap_h": ("INT", {"default": 32, "min": 0, "max": 1024, "step": 8}),
                "overlap_w": ("INT", {"default": 32, "min": 0, "max": 1024, "step": 8}),
                "seed": ("INT", {"default": 42, "min": 0, "max": 0xFFFFFFFFFFFFFFFF}),
                "sr_noise_step": ("INT", {"default": 399, "min": 0, "max": 999}),
                "noise_step": ("INT", {"default": 0, "min": 0, "max": 999}),
                "prompt": ("STRING", {"default": "", "multiline": True}),
                "output_fps": (
                    "FLOAT",
                    {"default": 0.0, "min": 0.0, "max": 240.0, "step": 0.001},
                ),
            },
            "optional": {
                "lora_path": ("STRING", {"default": ""}),
            },
        }

    @staticmethod
    def _validate_run_settings(
        target_width: int,
        target_height: int,
        tile_size_h: int,
        tile_size_w: int,
        overlap_h: int,
        overlap_w: int,
        output_fps: float,
    ) -> None:
        if (target_width == 0) != (target_height == 0):
            raise ValueError("target_width and target_height must both be 0 or both be positive.")
        if (tile_size_h == 0) != (tile_size_w == 0):
            raise ValueError("tile_size_h and tile_size_w must both be 0 or both be positive.")
        if tile_size_h and (tile_size_h <= overlap_h or tile_size_w <= overlap_w):
            raise ValueError("Spatial tile dimensions must be greater than their overlaps.")
        if output_fps < 0 or not math.isfinite(output_fps):
            raise ValueError("output_fps must be finite and non-negative.")

    def run(
        self,
        frames: torch.Tensor,
        enhanced_reference_frames: torch.Tensor,
        cut_plan: dict[str, Any],
        model_path: str,
        dtype: str,
        device: str,
        cpu_offload: bool,
        vae_slicing: bool,
        vae_tiling: bool,
        upscale: int,
        target_width: int,
        target_height: int,
        upscale_mode: str,
        ref_guidance_scale: float,
        tile_size_h: int,
        tile_size_w: int,
        overlap_h: int,
        overlap_w: int,
        seed: int,
        sr_noise_step: int,
        noise_step: int,
        prompt: str,
        output_fps: float,
        lora_path: str = "",
    ):
        validate_cut_plan(cut_plan, frames)
        self._validate_run_settings(
            int(target_width),
            int(target_height),
            int(tile_size_h),
            int(tile_size_w),
            int(overlap_h),
            int(overlap_w),
            float(output_fps),
        )
        reference_count = int(cut_plan["reference_count"])
        if not isinstance(enhanced_reference_frames, torch.Tensor):
            raise TypeError("enhanced_reference_frames must be a torch.Tensor IMAGE batch.")
        if enhanced_reference_frames.ndim != 4 or enhanced_reference_frames.shape[0] != reference_count:
            actual = enhanced_reference_frames.shape[0] if enhanced_reference_frames.ndim == 4 else 0
            raise ValueError(f"Expected {reference_count} enhanced references, received {actual}.")

        pipe, empty_embedding, model_report = load_sparkvsr_pipeline(
            model_path=model_path,
            lora_path=lora_path,
            dtype_name=dtype,
            device=device,
            cpu_offload=cpu_offload,
            vae_slicing=vae_slicing,
            vae_tiling=vae_tiling,
        )
        from transformers import set_seed

        set_seed(int(seed))
        temporal = cut_plan["temporal"]
        overlap_t = int(temporal["overlap_t"])
        progress = _progress_bar(len(cut_plan["shots"]))
        outputs: list[torch.Tensor] = []
        shot_reports: list[dict[str, Any]] = []
        started = time.perf_counter()

        for shot in cut_plan["shots"]:
            shot_started = time.perf_counter()
            start, end = int(shot["start_frame"]), int(shot["end_frame"])
            shot_frames = frames[start:end]
            target_h = int(target_height) or None
            target_w = int(target_width) or None
            video_up, pad_f, remove_h, remove_w, _ = preprocess_frames(
                shot_frames,
                upscale=int(upscale),
                target_h=target_h,
                target_w=target_w,
                upscale_mode=upscale_mode,
            )
            actual_target_h, actual_target_w = map(int, video_up.shape[-2:])
            references = sorted(shot["references"], key=lambda item: item["local_index"])
            batch_indices = [int(item["batch_index"]) for item in references]
            local_indices = [int(item["local_index"]) for item in references]
            prepared = prepare_external_references(
                enhanced_reference_frames[batch_indices],
                expected_count=len(batch_indices),
                target_h=actual_target_h,
                target_w=actual_target_w,
            )
            restored = run_sparkvsr(
                pipe=pipe,
                video=video_up,
                ref_frames_list=prepared,
                ref_indices=local_indices,
                chunk_len=int(shot["effective_chunk_len"]),
                overlap_t=overlap_t,
                tile_size_hw=(int(tile_size_h), int(tile_size_w)),
                overlap_hw=(int(overlap_h), int(overlap_w)),
                ref_guidance_scale=float(ref_guidance_scale),
                noise_step=int(noise_step),
                sr_noise_step=int(sr_noise_step),
                prompt=str(prompt or ""),
                empty_prompt_embedding=empty_embedding,
            )
            restored = remove_padding(restored, pad_f, remove_h, remove_w)
            image_batch = restored[0].permute(1, 2, 3, 0).float().clamp(0.0, 1.0).cpu()
            if image_batch.shape[0] != end - start:
                raise RuntimeError(
                    f"Shot {shot['index']} returned {image_batch.shape[0]} frames; expected {end - start}."
                )
            outputs.append(image_batch)
            shot_reports.append(
                {
                    "shot_index": int(shot["index"]),
                    "input_range": [start, end],
                    "references": local_indices,
                    "window_count": len(shot["windows"]),
                    "padding_frames": pad_f,
                    "output_shape": list(image_batch.shape),
                    "seconds": round(time.perf_counter() - shot_started, 3),
                }
            )
            _update_progress(progress)

        final_frames = torch.cat(outputs, dim=0)
        if final_frames.shape[0] != cut_plan["frame_count"]:
            raise RuntimeError("Cut-aware output frame count does not match the input video.")
        fps = float(output_fps) if output_fps > 0 else float(cut_plan["fps"])
        report = {
            "schema": "sparkvsr_cut_run_report",
            "version": 1,
            "model": model_report,
            "seed": int(seed),
            "fps": fps,
            "shot_count": len(shot_reports),
            "reference_count": reference_count,
            "output_shape": list(final_frames.shape),
            "total_seconds": round(time.perf_counter() - started, 3),
            "shots": shot_reports,
        }
        return final_frames, fps, json.dumps(report, indent=2, ensure_ascii=False)


NODE_CLASS_MAPPINGS = {
    "SparkVSRCutAwarePlanner": SparkVSRCutAwarePlanner,
    "SparkVSRCutAwareRunner": SparkVSRCutAwareRunner,
}

NODE_DISPLAY_NAME_MAPPINGS = {
    "SparkVSRCutAwarePlanner": "SparkVSR Cut-Aware Planner",
    "SparkVSRCutAwareRunner": "SparkVSR Cut-Aware Runner",
}
