# ComfyUI SparkVSR Cut-Aware

> [!WARNING]
> **Work in progress.** Planning, validation, and per-shot orchestration are
> tested, but full SparkVSR GPU inference still needs broader hardware testing.
> This repository is not yet distributed through ComfyUI Manager.

Two standalone ComfyUI nodes that detect scene cuts, extract sparse reference
frames, and run SparkVSR independently for every shot. No official
`ComfyUI-Spark` installation is required.

![SparkVSR Cut-Aware ComfyUI workflow](docs/images/sparkvsr-cut-aware-workflow.jpg)

## Installation

Clone the repository into `ComfyUI/custom_nodes`:

```powershell
cd ComfyUI\custom_nodes
git clone https://github.com/goodguy1963/ComfyUI-SparkVSR-CutAware.git
cd ..
```

For ComfyUI Portable or Easy Install on Windows, install the dependencies with
the bundled Python from the ComfyUI directory:

```powershell
..\python_embeded\python.exe -m pip install -r custom_nodes\ComfyUI-SparkVSR-CutAware\requirements.txt
```

For a regular Python environment, use:

```bash
python -m pip install -r custom_nodes/ComfyUI-SparkVSR-CutAware/requirements.txt
```

Restart ComfyUI after installation. The nodes appear under
`SparkVSR/Cut-Aware`.

The default model is `JiongzeYu/SparkVSR`; Diffusers downloads it on first use.
Alternatively place a local model below `ComfyUI/models/sparkvsr/` and enter its
folder name in the Runner.

## Workflow

1. Load the video with `VHS Load Video`.
2. Connect `IMAGE` and `video_info` to `SparkVSR Cut-Aware Planner`.
3. Send `reference_frames` through any batch-compatible image upscaler.
4. Connect the improved images, original frames, and `cut_plan` to the Runner.
5. Send Runner `frames` and `fps` to `VHS Video Combine`.
6. Connect the original VHS `audio` directly to `VHS Video Combine`.

The included workflow uses `ImageScaleBy` as a runnable placeholder. Replace it
with the desired restoration or image-super-resolution workflow while preserving
the reference batch order. For example, `UpscaleModelLoader` plus
`ImageUpscaleWithModel` can replace `ImageScaleBy` without changing Planner or
Runner connections.

## Behaviour

- Adaptive PySceneDetect defaults match the Workflow Approval App:
  threshold `3.0`, minimum scene length `0.6 s`.
- References are selected up to `0.5 s` into each kept Spark window.
- Long shots use overlapping 49-frame windows; only detected scene cuts reset
  SparkVSR.
- Every window is validated to contain a reference.
- Shots are padded to at least 9 frames and an `8n+1` temporal size, then cropped
  back to their exact source frame count.
- The model cache keeps one pipeline configuration. Changing model, device,
  dtype, LoRA, or memory settings replaces the cached pipeline.

## Important settings

- `fps_override=0` requires `VHS_VIDEOINFO`. Set a positive override when using a
  different video loader.
- `chunk_len` must be `0` or `8n+1`; `49` is the default.
- `overlap_t` must be divisible by four and smaller than `chunk_len`.
- Both target dimensions must be zero or both positive.
- Both tile dimensions must be zero or both positive and larger than their
  overlaps.

Planner `plan_json` and Runner `run_report` expose cuts, window coverage,
reference indices, padding, output shapes, and timings for troubleshooting.

## Troubleshooting

- `No valid FPS available`: connect the VHS `video_info` output or set a positive
  `fps_override`.
- `Expected ... enhanced references`: keep the Planner batch order and ensure the
  intermediate image workflow returns exactly one image per input reference.
- `CUDA device ... unavailable`: select an installed `cuda:N` device. Older GPUs
  automatically fall back from `bfloat16` to `float16` and record the warning in
  `run_report`.
- Out-of-memory errors: enable `cpu_offload`, keep VAE tiling enabled, or configure
  both spatial tile dimensions. Each tile must be larger than its overlap.
- Model loading errors: use a Hugging Face repository ID, an absolute model
  directory, or a folder name located below `ComfyUI/models/sparkvsr/`.
- Node import errors mentioning PySceneDetect: install `requirements.txt` with the
  same embedded Python executable that starts ComfyUI, then restart ComfyUI.

## Tests

```powershell
..\python_embeded\python.exe -m unittest discover -s custom_nodes\ComfyUI-SparkVSR-CutAware\tests -v
..\python_embeded\python.exe -m compileall custom_nodes\ComfyUI-SparkVSR-CutAware
```

Unit tests do not download or execute the SparkVSR model.

## Attribution

The minimal model-loading, preprocessing, external-reference, and inference core
is adapted from the official
[taco-group/SparkVSR](https://github.com/taco-group/SparkVSR) project at revision
[`93a8b1a1ee9f4458ffc3da02b34bdefde4eb09d8`](https://github.com/taco-group/SparkVSR/tree/93a8b1a1ee9f4458ffc3da02b34bdefde4eb09d8)
under Apache-2.0. This extension is an independent work-in-progress integration
and is not affiliated with or endorsed by the upstream authors. See
[THIRD_PARTY_NOTICES.md](THIRD_PARTY_NOTICES.md) for the copied-file inventory
and license details.
