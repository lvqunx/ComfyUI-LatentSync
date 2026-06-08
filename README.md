# ComfyUI-LatentSync

LatentSync lip-sync plugin for ComfyUI, based on [LatentSync](https://github.com/bytedance/LatentSync) by ByteDance.

## Features

- **LatentSync Loader**: Load the LatentSync pipeline (UNet + VAE + Whisper + DDIMScheduler)
- **LatentSync Sampler**: Run lip-sync inference on video + audio, VHS-compatible input/output

## Installation

1. Clone this repo into your ComfyUI `custom_nodes` directory:
```bash
cd ComfyUI/custom_nodes
git clone https://github.com/lvqunx/ComfyUI-LatentSync.git
```

2. Install dependencies:
```bash
pip install -r requirements.txt
```

3. Download model files:

| Model | Path | Download |
|---|---|---|
| latentsync_unet.pt | `LatentSync/checkpoints/latentsync_unet.pt` | [HuggingFace](https://huggingface.co/bytedance/LatentSync) |
| whisper tiny | `LatentSync/checkpoints/whisper/tiny.pt` | [HuggingFace](https://huggingface.co/bytedance/LatentSync) |
| auxiliary (face detector) | `LatentSync/checkpoints/auxiliary/` | [HuggingFace](https://huggingface.co/bytedance/LatentSync) |

Place them under the `LatentSync` project directory (default: `/workspace/LatentSync`).

## Recommended Parameters

### LatentSync Loader

| Parameter | Recommended | Notes |
|---|---|---|
| unet_config | `stage2_512.yaml` | Best quality, with motion module + 512 resolution |
| checkpoint | `latentsync_unet.pt` | |
| whisper_model | `tiny.pt` | Matches cross_attention_dim=384 |

### LatentSync Sampler

| Parameter | Recommended | Notes |
|---|---|---|
| seed | `1247` | Fixed for reproducibility, -1 for random |
| guidance_scale | `1.5` | 1.0 = no CFG, higher = stronger lip motion but may distort |
| inference_steps | `20` | Lower = faster, higher = marginal improvement |
| resolution | `512` | Must match config: stage2_512->512, stage2->256 |
| enable_deepcache | `False` | Not recommended, may reduce quality |

### Config Selection Guide

| Config | Motion Module | Resolution | Quality | Speed |
|---|---|---|---|---|
| `stage1.yaml` | Off | 256 | Low, frame flickering | Fast |
| `stage2.yaml` | On (full) | 256 | Good | Medium |
| `stage2_efficient.yaml` | On (decoder only) | 256 | Good | Faster |
| **`stage2_512.yaml`** | **On (full)** | **512** | **Best** | **Slower** |

## Bug Fixes

This fork includes fixes for upstream LatentSync issues:

- **White semi-transparent mask on face**: Fixed `fill_value` in `affine_transform.py` - the original `fill_value=127` was designed for `[0,255]` range but `face` values are in `[-1,1]` range, causing white artifacts at mask edges after normalization.
- **Temp directory not found**: Fixed path resolution in `nodes.py` using `os.path.abspath()` and added directory verification in `lipsync_pipeline.py`.

## License

This project is licensed under the Apache License 2.0, following the original LatentSync project.
