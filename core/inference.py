"""SparkVSR forward pass and tiled inference loop.

Adapted from taco-group/SparkVSR commit
93a8b1a1ee9f4458ffc3da02b34bdefde4eb09d8 (Apache-2.0).
"""

from __future__ import annotations

import logging
from typing import Any

import torch

from .planning import make_temporal_chunks
from .preprocess import get_valid_tile_region, make_spatial_tiles

logger = logging.getLogger(__name__)


def get_resize_crop_region_for_grid(
    source: tuple[int, int], target_width: int, target_height: int
) -> tuple[tuple[int, int], tuple[int, int]]:
    height, width = source
    if height / width > target_height / target_width:
        resize_h = target_height
        resize_w = int(round(target_height / height * width))
    else:
        resize_w = target_width
        resize_h = int(round(target_width / width * height))
    crop_top = int(round((target_height - resize_h) / 2.0))
    crop_left = int(round((target_width - resize_w) / 2.0))
    return (crop_top, crop_left), (crop_top + resize_h, crop_left + resize_w)


def prepare_rotary_positional_embeddings(
    height: int,
    width: int,
    num_frames: int,
    transformer_config: Any,
    vae_scale_factor_spatial: int,
    device: torch.device,
) -> tuple[torch.Tensor, torch.Tensor]:
    from diffusers.models.embeddings import get_3d_rotary_pos_embed

    grid_h = height // (vae_scale_factor_spatial * transformer_config.patch_size)
    grid_w = width // (vae_scale_factor_spatial * transformer_config.patch_size)
    patch = transformer_config.patch_size
    patch_t = transformer_config.patch_size_t
    base_w = transformer_config.sample_width // patch
    base_h = transformer_config.sample_height // patch
    if patch_t is None:
        crop = get_resize_crop_region_for_grid((grid_h, grid_w), base_w, base_h)
        return get_3d_rotary_pos_embed(
            embed_dim=transformer_config.attention_head_dim,
            crops_coords=crop,
            grid_size=(grid_h, grid_w),
            temporal_size=num_frames,
            device=device,
        )
    base_frames = (num_frames + patch_t - 1) // patch_t
    return get_3d_rotary_pos_embed(
        embed_dim=transformer_config.attention_head_dim,
        crops_coords=None,
        grid_size=(grid_h, grid_w),
        temporal_size=base_frames,
        grid_type="slice",
        max_size=(max(base_h, grid_h), max(base_w, grid_w)),
        device=device,
    )


@torch.no_grad()
def process_video_ref_i2v(
    pipe: Any,
    video: torch.Tensor,
    prompt: str = "",
    ref_frames: list[torch.Tensor] | None = None,
    ref_indices: list[int] | None = None,
    chunk_start_idx: int = 0,
    noise_step: int = 0,
    sr_noise_step: int = 399,
    empty_prompt_embedding: torch.Tensor | None = None,
    ref_guidance_scale: float = 1.0,
) -> torch.Tensor:
    ref_frames = ref_frames or []
    ref_indices = ref_indices or []
    video = video.to(pipe.device, dtype=pipe.dtype)
    lq_latent = pipe.vae.encode(video).latent_dist.sample() * pipe.vae.config.scaling_factor
    batch_size, _, latent_frames, height, width = lq_latent.shape
    device, dtype = lq_latent.device, lq_latent.dtype

    full_ref_latent = torch.zeros_like(lq_latent)
    for reference, index in zip(ref_frames, ref_indices):
        local_index = index - chunk_start_idx
        target_latent_index = local_index // 4
        if 0 <= target_latent_index < latent_frames:
            repeated = (
                reference.to(device, dtype=dtype)
                .unsqueeze(0)
                .unsqueeze(2)
                .expand(1, -1, 4, -1, -1)
                .clone()
            )
            latent = pipe.vae.encode(repeated).latent_dist.sample() * pipe.vae.config.scaling_factor
            full_ref_latent[:, :, target_latent_index] = latent[0, :, 0]

    use_guidance = abs(ref_guidance_scale - 1.0) > 1e-3
    conditioned = torch.cat([lq_latent, full_ref_latent], dim=1)
    if use_guidance:
        unconditioned = torch.cat([lq_latent, torch.zeros_like(full_ref_latent)], dim=1)
        input_latent = torch.cat([unconditioned, conditioned], dim=0)
    else:
        input_latent = conditioned

    patch_size_t = pipe.transformer.config.patch_size_t
    temporal_prefix = 0
    if patch_size_t is not None:
        temporal_prefix = input_latent.shape[2] % patch_size_t
        if temporal_prefix:
            first = input_latent[:, :, :1]
            input_latent = torch.cat(
                [first.expand(-1, -1, temporal_prefix, -1, -1).clone(), input_latent], dim=2
            )

    if not prompt and empty_prompt_embedding is not None:
        prompt_embedding = empty_prompt_embedding.to(device, dtype=dtype)
        if prompt_embedding.shape[0] != batch_size:
            prompt_embedding = prompt_embedding.expand(batch_size, -1, -1).clone()
    else:
        token_ids = pipe.tokenizer(
            prompt,
            padding="max_length",
            max_length=pipe.transformer.config.max_text_seq_length,
            truncation=True,
            add_special_tokens=True,
            return_tensors="pt",
        ).input_ids
        prompt_embedding = pipe.text_encoder(token_ids.to(device))[0]
        prompt_embedding = prompt_embedding.view(batch_size, prompt_embedding.shape[1], -1).to(dtype=dtype)

    latents = input_latent.permute(0, 2, 1, 3, 4)
    if use_guidance:
        prompt_embedding = torch.cat([prompt_embedding, prompt_embedding], dim=0)
    if noise_step:
        lq_part, reference_part = latents[:, :, :16], latents[:, :, 16:]
        noise = torch.randn_like(lq_part)
        noise_timestep = torch.full(
            (latents.shape[0],), noise_step, dtype=torch.long, device=device
        )
        lq_part = pipe.scheduler.add_noise(
            lq_part.transpose(1, 2), noise.transpose(1, 2), noise_timestep
        ).transpose(1, 2)
        latents = torch.cat([lq_part, reference_part], dim=2)

    timesteps = torch.full(
        (latents.shape[0],), sr_noise_step, dtype=torch.long, device=device
    )
    spatial_scale = 2 ** (len(pipe.vae.config.block_out_channels) - 1)
    rotary = None
    if pipe.transformer.config.use_rotary_positional_embeddings:
        rotary = prepare_rotary_positional_embeddings(
            height * spatial_scale,
            width * spatial_scale,
            latents.shape[1],
            pipe.transformer.config,
            spatial_scale,
            device,
        )
    ofs = None
    if pipe.transformer.config.ofs_embed_dim is not None:
        ofs = torch.full((latents.shape[0],), 2.0, device=device, dtype=dtype)

    prediction = pipe.transformer(
        hidden_states=latents,
        encoder_hidden_states=prompt_embedding,
        timestep=timesteps,
        image_rotary_emb=rotary,
        ofs=ofs,
        return_dict=False,
    )[0]
    prediction = prediction[:, :, :16].transpose(1, 2)
    lq_sample = latents[:, :, :16].transpose(1, 2)
    if use_guidance:
        unconditioned, conditioned = prediction.chunk(2)
        prediction = unconditioned + ref_guidance_scale * (conditioned - unconditioned)
        lq_sample = lq_sample.chunk(2)[1]
        timesteps = timesteps.chunk(2)[0]

    generated = pipe.scheduler.get_velocity(prediction, lq_sample, timesteps)
    if patch_size_t is not None and temporal_prefix:
        generated = generated[:, :, temporal_prefix:]
    decoded = pipe.vae.decode(generated / pipe.vae.config.scaling_factor).sample
    return decoded.mul(0.5).add(0.5).clamp(0.0, 1.0)


def run_sparkvsr(
    pipe: Any,
    video: torch.Tensor,
    ref_frames_list: list[torch.Tensor],
    ref_indices: list[int],
    chunk_len: int,
    overlap_t: int,
    tile_size_hw: tuple[int, int],
    overlap_hw: tuple[int, int],
    ref_guidance_scale: float,
    noise_step: int,
    sr_noise_step: int,
    prompt: str,
    empty_prompt_embedding: torch.Tensor | None,
) -> torch.Tensor:
    _, _, total_f, height, width = video.shape
    effective_overlap_t = overlap_t if chunk_len else 0
    effective_overlap_hw = overlap_hw if tile_size_hw != (0, 0) else (0, 0)
    time_chunks = make_temporal_chunks(total_f, chunk_len, effective_overlap_t)
    spatial_tiles = make_spatial_tiles(height, width, tile_size_hw, effective_overlap_hw)
    output = torch.zeros_like(video)
    pairs = list(zip(ref_indices, ref_frames_list))

    for t_start, t_end in time_chunks:
        active = [(index, frame) for index, frame in pairs if t_start <= index < t_end]
        if not active:
            raise ValueError(f"SparkVSR chunk [{t_start}, {t_end}) has no active reference.")
        logger.info("SparkVSR chunk [%s,%s) refs=%s", t_start, t_end, [item[0] for item in active])
        for h_start, h_end, w_start, w_end in spatial_tiles:
            tile = process_video_ref_i2v(
                pipe=pipe,
                video=video[:, :, t_start:t_end, h_start:h_end, w_start:w_end],
                prompt=prompt,
                ref_frames=[frame[:, h_start:h_end, w_start:w_end] for _, frame in active],
                ref_indices=[index for index, _ in active],
                chunk_start_idx=t_start,
                noise_step=noise_step,
                sr_noise_step=sr_noise_step,
                empty_prompt_embedding=empty_prompt_embedding,
                ref_guidance_scale=ref_guidance_scale,
            )
            region = get_valid_tile_region(
                t_start,
                t_end,
                h_start,
                h_end,
                w_start,
                w_end,
                tuple(video.shape),
                effective_overlap_t,
                effective_overlap_hw[0],
                effective_overlap_hw[1],
            )
            output[
                :,
                :,
                region["out_t_start"] : region["out_t_end"],
                region["out_h_start"] : region["out_h_end"],
                region["out_w_start"] : region["out_w_end"],
            ] = tile[
                :,
                :,
                region["valid_t_start"] : region["valid_t_end"],
                region["valid_h_start"] : region["valid_h_end"],
                region["valid_w_start"] : region["valid_w_end"],
            ].to(output.device)
    return output
