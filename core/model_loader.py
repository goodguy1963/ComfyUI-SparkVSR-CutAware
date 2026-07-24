"""Single-entry SparkVSR model loader and cache.

Adapted from taco-group/SparkVSR commit
93a8b1a1ee9f4458ffc3da02b34bdefde4eb09d8 (Apache-2.0).
"""

from __future__ import annotations

import gc
import logging
import os
from pathlib import Path
from typing import Any

import torch

logger = logging.getLogger(__name__)

_EMPTY_PROMPT_FILENAME = "e3b0c44298fc1c149afbf4c8996fb92427ae41e4649b934ca495991b7852b855.safetensors"
_cached_key: tuple[Any, ...] | None = None
_cached_value: tuple[Any, torch.Tensor | None] | None = None


def resolve_model_path(model_path: str) -> str:
    value = str(model_path or "").strip()
    if not value:
        raise ValueError("model_path cannot be empty.")
    if os.path.exists(value):
        return os.path.abspath(value)
    try:
        import folder_paths

        for root in folder_paths.get_folder_paths("sparkvsr"):
            candidate = os.path.join(root, value)
            if os.path.exists(candidate):
                return os.path.abspath(candidate)
    except Exception:
        pass
    return value


def _validate_device(device: str) -> str:
    value = str(device or "").strip() or "cuda:0"
    parsed = torch.device(value)
    if parsed.type == "cuda":
        if not torch.cuda.is_available():
            raise RuntimeError(f"CUDA device '{value}' requested, but CUDA is unavailable.")
        index = parsed.index if parsed.index is not None else 0
        if index >= torch.cuda.device_count():
            raise RuntimeError(
                f"CUDA device '{value}' does not exist; available device count is {torch.cuda.device_count()}."
            )
        return f"cuda:{index}"
    return str(parsed)


def _effective_dtype(dtype_name: str, device: str) -> tuple[str, torch.dtype, str | None]:
    mapping = {
        "bfloat16": torch.bfloat16,
        "float16": torch.float16,
        "float32": torch.float32,
    }
    if dtype_name not in mapping:
        raise ValueError(f"Unsupported dtype '{dtype_name}'.")
    warning = None
    if dtype_name == "bfloat16" and device.startswith("cuda:"):
        major, _ = torch.cuda.get_device_capability(torch.device(device))
        if major < 8:
            warning = f"bfloat16 is unsupported on {device}; float16 is used instead."
            dtype_name = "float16"
    return dtype_name, mapping[dtype_name], warning


def _find_empty_prompt_embedding(model_path: str) -> torch.Tensor | None:
    if not os.path.isdir(model_path):
        return None
    from safetensors.torch import load_file

    candidates = [
        Path(model_path) / "pretrained_models" / "prompt_embeddings" / _EMPTY_PROMPT_FILENAME,
        Path(model_path).parent / "pretrained_models" / "prompt_embeddings" / _EMPTY_PROMPT_FILENAME,
    ]
    for candidate in candidates:
        if candidate.exists():
            try:
                return load_file(str(candidate)).get("prompt_embedding")
            except Exception as exc:
                logger.warning("Could not load empty prompt embedding at %s: %s", candidate, exc)
    return None


def clear_model_cache() -> None:
    global _cached_key, _cached_value
    _cached_key = None
    _cached_value = None
    gc.collect()
    try:
        import comfy.model_management as model_management

        model_management.soft_empty_cache()
    except Exception:
        if torch.cuda.is_available():
            torch.cuda.empty_cache()


def load_sparkvsr_pipeline(
    model_path: str,
    lora_path: str,
    dtype_name: str,
    device: str,
    cpu_offload: bool,
    vae_slicing: bool,
    vae_tiling: bool,
) -> tuple[Any, torch.Tensor | None, dict[str, Any]]:
    global _cached_key, _cached_value

    resolved_model = resolve_model_path(model_path)
    resolved_lora = str(lora_path or "").strip()
    if resolved_lora:
        resolved_lora = os.path.abspath(resolved_lora)
        if not os.path.isfile(resolved_lora):
            raise FileNotFoundError(f"LoRA file not found: {resolved_lora}")
    resolved_device = _validate_device(device)
    effective_name, dtype, dtype_warning = _effective_dtype(dtype_name, resolved_device)
    key = (
        resolved_model,
        resolved_lora,
        effective_name,
        resolved_device,
        bool(cpu_offload),
        bool(vae_slicing),
        bool(vae_tiling),
    )
    cache_hit = key == _cached_key and _cached_value is not None
    if cache_hit:
        pipe, embedding = _cached_value
        return pipe, embedding, {
            "cache_hit": True,
            "model_path": resolved_model,
            "dtype": effective_name,
            "device": resolved_device,
            "warning": dtype_warning,
        }

    if _cached_value is not None:
        clear_model_cache()

    from diffusers import CogVideoXDPMScheduler, CogVideoXImageToVideoPipeline

    logger.info("Loading SparkVSR model %s on %s (%s).", resolved_model, resolved_device, effective_name)
    pipe = CogVideoXImageToVideoPipeline.from_pretrained(
        resolved_model,
        torch_dtype=dtype,
        low_cpu_mem_usage=True,
    )
    pipe.scheduler = CogVideoXDPMScheduler.from_config(
        pipe.scheduler.config,
        timestep_spacing="trailing",
    )
    if resolved_lora:
        pipe.load_lora_weights(resolved_lora, adapter_name="sparkvsr_lora")
        pipe.fuse_lora(lora_scale=1.0)
    if cpu_offload:
        pipe.enable_sequential_cpu_offload(device=resolved_device)
    else:
        pipe.to(resolved_device)
    if vae_slicing:
        pipe.vae.enable_slicing()
    if vae_tiling:
        pipe.vae.enable_tiling()

    embedding = _find_empty_prompt_embedding(resolved_model)
    _cached_key = key
    _cached_value = (pipe, embedding)
    return pipe, embedding, {
        "cache_hit": False,
        "model_path": resolved_model,
        "dtype": effective_name,
        "device": resolved_device,
        "warning": dtype_warning,
    }
