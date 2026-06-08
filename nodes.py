"""
ComfyUI-LatentSync Nodes

Provides two nodes:
  LatentSyncLoader  – loads & caches the LipsyncPipeline
  LatentSyncSampler – runs lip-sync inference on video + audio
"""

import os
import sys
import torch
import gc
import subprocess
import shutil
import numpy as np
from pathlib import Path
from typing import Optional

# ---------------------------------------------------------------------------
# 0. Locate the LatentSync source tree
# ---------------------------------------------------------------------------
_LATENTSYNC_DIRS = [
    "/workspace/LatentSync",
    os.path.join(os.path.dirname(__file__), "..", "..", "..", "LatentSync"),
]

LATENTSYNC_ROOT: Optional[str] = None
for _d in _LATENTSYNC_DIRS:
    _d = os.path.abspath(_d)
    if os.path.isdir(os.path.join(_d, "latentsync")):
        LATENTSYNC_ROOT = _d
        break

if LATENTSYNC_ROOT is None:
    raise RuntimeError(
        "Could not locate LatentSync source directory. Please ensure LatentSync is installed."
    )

# Add to sys.path so that `from latentsync.xxx` works
if LATENTSYNC_ROOT not in sys.path:
    sys.path.insert(0, LATENTSYNC_ROOT)

# ---------------------------------------------------------------------------
# 1. Imports (after path setup)
# ---------------------------------------------------------------------------
from omegaconf import OmegaConf
from diffusers import AutoencoderKL, DDIMScheduler
from accelerate.utils import set_seed

from latentsync.models.unet import UNet3DConditionModel
from latentsync.pipelines.lipsync_pipeline import LipsyncPipeline
from latentsync.whisper.audio2feature import Audio2Feature

# ---------------------------------------------------------------------------
# 2. Helpers
# ---------------------------------------------------------------------------

# Global cache for loaded pipeline
_cached_pipeline: Optional[LipsyncPipeline] = None
_cached_config_hash: Optional[str] = None

# Default paths (relative to LATENTSYNC_ROOT)
DEFAULT_UNET_CONFIG = "configs/unet/stage2_512.yaml"
DEFAULT_CKPT = "checkpoints/latentsync_unet.pt"
DEFAULT_WHISPER = "checkpoints/whisper/tiny.pt"
DEFAULT_MASK = "latentsync/utils/mask.png"


def find_model_file(base_name: str, search_dirs=None) -> str:
    """Find a model/config file by trying several locations."""
    if search_dirs is None:
        search_dirs = []

    candidates = [
        os.path.join(LATENTSYNC_ROOT, base_name),
        os.path.join(LATENTSYNC_ROOT, "models", base_name),
        os.path.join("/workspace/ComfyUI/models/latentsync", base_name),
    ] + search_dirs

    for p in candidates:
        p = os.path.abspath(p)
        if os.path.exists(p):
            return p

    # Also try just the filename in common model dirs
    fname = os.path.basename(base_name)
    for d in search_dirs:
        for root, dirs, files in os.walk(d):
            if fname in files:
                return os.path.join(root, fname)

    raise FileNotFoundError(f"Could not find model file: {base_name}. Searched: {candidates}")


def get_scheduler_config_dir() -> str:
    """Return path to scheduler_config.json directory."""
    return os.path.join(LATENTSYNC_ROOT, "configs")


# ---------------------------------------------------------------------------
# 3. ComfyUI Node: LatentSyncLoader
# ---------------------------------------------------------------------------
class LatentSyncLoader:
    """Load the LatentSync lip-sync pipeline.

    This node loads:
      - UNet3DConditionModel from checkpoint
      - AutoencoderKL (sd-vae-ft-mse)
      - Whisper audio encoder
      - DDIMScheduler

    The loaded pipeline is cached globally so subsequent runs skip reloading.
    """

    _pipeline_cache = {}

    @classmethod
    def INPUT_TYPES(cls):
        config_dir = os.path.join(LATENTSYNC_ROOT, "configs", "unet")
        config_files = []
        if os.path.isdir(config_dir):
            config_files = sorted(
                [f for f in os.listdir(config_dir) if f.endswith(".yaml") or f.endswith(".yml")]
            )

        if not config_files:
            config_files = ["stage2_512.yaml", "stage2.yaml", "stage1_512.yaml", "stage1.yaml"]

        ckpt_dir = os.path.join(LATENTSYNC_ROOT, "checkpoints")
        ckpt_files = []
        if os.path.isdir(ckpt_dir):
            ckpt_files = sorted(
                [f for f in os.listdir(ckpt_dir) if f.endswith(".pt") or f.endswith(".pth")]
            )

        if not ckpt_files:
            ckpt_files = ["latentsync_unet.pt"]

        whisper_dir = os.path.join(LATENTSYNC_ROOT, "checkpoints", "whisper")
        whisper_files = []
        if os.path.isdir(whisper_dir):
            whisper_files = sorted(
                [f for f in os.listdir(whisper_dir) if f.endswith(".pt")]
            )
        if not whisper_files:
            whisper_files = ["tiny.pt", "small.pt"]

        return {
            "required": {
                "unet_config": (config_files, {"default": config_files[0] if config_files else "stage2_512.yaml"}),
                "checkpoint": (ckpt_files, {"default": ckpt_files[0] if ckpt_files else "latentsync_unet.pt"}),
                "whisper_model": (whisper_files, {"default": whisper_files[0] if whisper_files else "tiny.pt"}),
            },
        }

    RETURN_TYPES = ("LATENTSYNC_PIPE",)
    RETURN_NAMES = ("pipeline",)
    FUNCTION = "load_model"
    CATEGORY = "LatentSync"

    def load_model(self, unet_config: str, checkpoint: str, whisper_model: str):
        global _cached_pipeline, _cached_config_hash

        config_path = os.path.join(LATENTSYNC_ROOT, "configs", "unet", unet_config)
        if not os.path.isfile(config_path):
            config_path = find_model_file(unet_config, [os.path.join(LATENTSYNC_ROOT, "configs", "unet")])

        ckpt_path = os.path.join(LATENTSYNC_ROOT, "checkpoints", checkpoint)
        if not os.path.isfile(ckpt_path):
            ckpt_path = find_model_file(checkpoint, [
                os.path.join(LATENTSYNC_ROOT, "checkpoints"),
                os.path.join("/workspace/ComfyUI/models/latentsync"),
            ])

        whisper_path = os.path.join(LATENTSYNC_ROOT, "checkpoints", "whisper", whisper_model)
        if not os.path.isfile(whisper_path):
            whisper_path = find_model_file(whisper_model, [
                os.path.join(LATENTSYNC_ROOT, "checkpoints", "whisper"),
            ])

        # Build a simple hash to detect config changes
        config_hash = f"{config_path}|{ckpt_path}|{whisper_path}"

        # Return cached pipeline if same config
        if _cached_pipeline is not None and _cached_config_hash == config_hash:
            print("[LatentSync] Reusing cached pipeline")
            return (_cached_pipeline,)

        # Free old pipeline
        if _cached_pipeline is not None:
            print("[LatentSync] Freeing old pipeline from cache")
            del _cached_pipeline
            gc.collect()
            torch.cuda.empty_cache()

        print(f"[LatentSync] Loading model...")
        print(f"  Config:    {config_path}")
        print(f"  Checkpoint: {ckpt_path}")
        print(f"  Whisper:    {whisper_path}")

        config = OmegaConf.load(config_path)

        # Determine dtype
        is_fp16_supported = torch.cuda.is_available() and torch.cuda.get_device_capability()[0] > 7
        dtype = torch.float16 if is_fp16_supported else torch.float32
        device = "cuda" if torch.cuda.is_available() else "cpu"

        # Load scheduler
        scheduler_config_dir = get_scheduler_config_dir()
        if os.path.isfile(os.path.join(scheduler_config_dir, "scheduler_config.json")):
            scheduler = DDIMScheduler.from_pretrained(scheduler_config_dir)
        else:
            scheduler = DDIMScheduler(
                beta_start=0.00085,
                beta_end=0.012,
                beta_schedule="scaled_linear",
                clip_sample=False,
                set_alpha_to_one=False,
                steps_offset=1,
            )

        # Load whisper audio encoder
        whisper_model_type = config.model.cross_attention_dim
        if whisper_model_type == 768:
            # small model
            if "tiny" in whisper_model:
                print("[LatentSync] WARNING: config expects cross_attention_dim=768 (small) but tiny model selected. Results may be incorrect.")
        elif whisper_model_type == 384:
            # tiny model
            if "small" in whisper_model:
                print("[LatentSync] WARNING: config expects cross_attention_dim=384 (tiny) but small model selected. Results may be incorrect.")

        audio_encoder = Audio2Feature(
            model_path=whisper_path,
            device=device,
            num_frames=config.data.num_frames,
            audio_feat_length=config.data.audio_feat_length,
        )

        # Load VAE
        vae = AutoencoderKL.from_pretrained("stabilityai/sd-vae-ft-mse", torch_dtype=dtype)
        vae.config.scaling_factor = 0.18215
        vae.config.shift_factor = 0

        # Load UNet
        unet, _ = UNet3DConditionModel.from_pretrained(
            OmegaConf.to_container(config.model),
            ckpt_path,
            device="cpu",
        )
        unet = unet.to(dtype=dtype)

        # Build pipeline
        pipeline = LipsyncPipeline(
            vae=vae,
            audio_encoder=audio_encoder,
            unet=unet,
            scheduler=scheduler,
        )

        if torch.cuda.is_available():
            pipeline = pipeline.to("cuda")

        # Cache
        _cached_pipeline = pipeline
        _cached_config_hash = config_hash
        _cached_pipeline._latentsync_config = config  # store for sampler
        _cached_pipeline._latentsync_ckpt_path = ckpt_path
        _cached_pipeline._latentsync_config_path = config_path

        print("[LatentSync] Pipeline loaded successfully.")
        return (_cached_pipeline,)


# ---------------------------------------------------------------------------
# 4. Helpers – bridge between VHS types and file-based pipeline
# ---------------------------------------------------------------------------

def _image_tensor_to_video_file(image_tensor: torch.Tensor, video_path: str, fps: int):
    """Write a ComfyUI IMAGE tensor [B, H, W, C] (float, 0-1) to a temp .mp4 file via ffmpeg."""
    frames_np = (image_tensor * 255).clamp(0, 255).to(torch.uint8)
    frames_list = [f.cpu().numpy() for f in frames_np]

    first = frames_list[0]
    h, w = first.shape[0], first.shape[1]

    ffmpeg_cmd = [
        "ffmpeg", "-y", "-loglevel", "error",
        "-f", "rawvideo", "-vcodec", "rawvideo",
        "-s", f"{w}x{h}", "-pix_fmt", "rgb24", "-r", str(fps),
        "-i", "-",
        "-c:v", "libx264", "-crf", "18", "-pix_fmt", "yuv420p",
        video_path,
    ]

    proc = subprocess.Popen(ffmpeg_cmd, stdin=subprocess.PIPE, stderr=subprocess.PIPE)
    for frame in frames_list:
        # RGB -> BGR for OpenCV compatibility, but we pass rgb24 to ffmpeg above so keep as RGB
        proc.stdin.write(frame.tobytes())
    proc.stdin.close()
    proc.wait()

    if proc.returncode != 0:
        err = proc.stderr.read().decode()
        raise RuntimeError(f"[LatentSync] ffmpeg failed to write temp video:\n{err}")

    print(f"[LatentSync] Saved temp video to: {video_path} ({len(frames_list)} frames, {fps} fps)")


def _audio_dict_to_wav_file(audio: dict, wav_path: str):
    """Write a VHS AUDIO dict {'waveform': tensor, 'sample_rate': int} to a temp .wav file."""
    import soundfile as sf

    waveform = audio["waveform"]
    sample_rate = audio["sample_rate"]

    if waveform.dim() == 3:
        # [1, channels, samples] -> [samples, channels]
        waveform = waveform.squeeze(0).transpose(0, 1)
    elif waveform.dim() == 2:
        # [channels, samples] -> [samples, channels]
        waveform = waveform.transpose(0, 1)
    else:
        # [samples] -> [samples, 1]
        waveform = waveform.unsqueeze(-1)

    audio_np = waveform.cpu().numpy()
    sf.write(wav_path, audio_np, sample_rate)
    print(f"[LatentSync] Saved temp audio to: {wav_path} ({audio_np.shape}, {sample_rate} Hz)")


def _read_video_to_image_tensor(video_path: str) -> torch.Tensor:
    """Read an .mp4 file back into a ComfyUI IMAGE tensor [B, H, W, C] (float, 0-1)."""
    import cv2

    cap = cv2.VideoCapture(video_path)
    frames = []
    while True:
        ret, frame = cap.read()
        if not ret:
            break
        frame_rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        frames.append(frame_rgb)
    cap.release()

    if not frames:
        raise RuntimeError(f"[LatentSync] Failed to read any frames from output video: {video_path}")

    frames_tensor = torch.from_numpy(np.stack(frames)).float() / 255.0
    return frames_tensor


def _read_audio_to_audio_dict(wav_path: str) -> dict:
    """Read a .wav file back into a VHS-compatible AUDIO dict."""
    import soundfile as sf

    audio_np, sample_rate = sf.read(wav_path)
    # Convert to [1, channels, samples] tensor
    if audio_np.ndim == 1:
        audio_np = audio_np[:, None]  # [samples, 1]
    audio_tensor = torch.from_numpy(audio_np).float()
    # [samples, channels] -> [channels, samples] -> [1, channels, samples]
    audio_tensor = audio_tensor.transpose(0, 1).unsqueeze(0)
    return {"waveform": audio_tensor, "sample_rate": sample_rate}


# ---------------------------------------------------------------------------
# 5. ComfyUI Node: LatentSyncSampler
# ---------------------------------------------------------------------------
class LatentSyncSampler:
    """Run LatentSync lip-sync inference.

    Inputs (VHS-compatible):
      - pipeline:        LATENTSYNC_PIPE from LatentSyncLoader
      - images:          IMAGE tensor from VHS Load Video (Upload) [B, H, W, C]
      - frame_count:     INT from VHS Load Video
      - audio:           AUDIO dict from VHS Load Audio (Upload) or from VHS Load Video
      - video_info:      VHS_VIDEOINFO dict (used for fps / dimensions)
      - seed:            Random seed (-1 for random)
      - guidance_scale:  CFG guidance scale (1.0 = no CFG, 1.5 default)
      - inference_steps: Number of denoising steps (20 default)
      - resolution:      Processing resolution (256 or 512)
      - enable_deepcache:Use DeepCache for speedup (requires deepcache package)

    Outputs (VHS-compatible):
      - IMAGE:           Output synced video frames as ComfyUI IMAGE tensor
      - frame_count:     Number of output frames
      - AUDIO:           Output synced audio (for use with Video Combine)
      - VHS_VIDEOINFO:   Video metadata (compatible with VHS downstream nodes)
    """

    @classmethod
    def INPUT_TYPES(cls):
        return {
            "required": {
                "pipeline": ("LATENTSYNC_PIPE",),
                "images": ("IMAGE",),
                "frame_count": ("INT", {"default": 0, "min": 0, "max": 0xFFFFFFFF, "step": 1}),
                "audio": ("AUDIO",),
                "video_info": ("VHS_VIDEOINFO",),
                "seed": ("INT", {"default": 1247, "min": -1, "max": 0xFFFFFFFF}),
                "guidance_scale": ("FLOAT", {"default": 1.5, "min": 1.0, "max": 3.0, "step": 0.05}),
                "inference_steps": ("INT", {"default": 20, "min": 5, "max": 50, "step": 1}),
                "resolution": (["256", "512"], {"default": "512"}),
                "enable_deepcache": ("BOOLEAN", {"default": False}),
            },
        }

    RETURN_TYPES = ("IMAGE", "INT", "AUDIO", "VHS_VIDEOINFO")
    RETURN_NAMES = ("images", "frame_count", "audio", "video_info")
    FUNCTION = "process"
    CATEGORY = "LatentSync"

    def process(
        self,
        pipeline: LipsyncPipeline,
        images: torch.Tensor,
        frame_count: int,
        audio: dict,
        video_info: dict,
        seed: int,
        guidance_scale: float,
        inference_steps: int,
        resolution: str,
        enable_deepcache: bool,
    ):
        # ---------- validate inputs ----------
        if images is None or images.numel() == 0:
            raise ValueError("[LatentSync] images is required (connect VHS Load Video output)")
        if audio is None:
            raise ValueError("[LatentSync] audio is required (connect VHS Load Audio output)")

        resolution_int = int(resolution)

        # Determine fps from video_info
        fps = video_info.get("loaded_fps") or video_info.get("source_fps", 25)
        fps = int(round(fps))
        if fps <= 0:
            fps = 25

        # ---------- create temp directory ----------
        temp_dir = os.path.abspath(os.path.join(
            os.path.dirname(__file__), "..", "..", "temp", "latentsync"
        ))
        os.makedirs(temp_dir, exist_ok=True)

        # ---------- save IMAGE tensor -> temp video file ----------
        temp_video_path = os.path.join(temp_dir, "input_video.mp4")
        _image_tensor_to_video_file(images, temp_video_path, fps=fps)

        # ---------- save AUDIO dict -> temp wav file ----------
        temp_audio_path = os.path.join(temp_dir, "input_audio.wav")
        _audio_dict_to_wav_file(audio, temp_audio_path)

        # ---------- setup output path ----------
        temp_output_path = os.path.join(temp_dir, "output_video.mp4")

        # Get config from pipeline
        config = getattr(pipeline, "_latentsync_config", None)
        if config is None:
            config_path = os.path.join(LATENTSYNC_ROOT, DEFAULT_UNET_CONFIG)
            if not os.path.isfile(config_path):
                raise FileNotFoundError(f"Default config not found: {config_path}")
            config = OmegaConf.load(config_path)

        # ---------- determine dtype ----------
        is_fp16_supported = torch.cuda.is_available() and torch.cuda.get_device_capability()[0] > 7
        dtype = torch.float16 if is_fp16_supported else torch.float32

        # ---------- set seed ----------
        if seed != -1:
            set_seed(seed)
        else:
            torch.seed()

        print(f"[LatentSync] Starting inference...")
        print(f"  Frames in:  {frame_count}")
        print(f"  FPS:        {fps}")
        print(f"  Seed:       {seed}" if seed != -1 else f"  Seed:       random ({torch.initial_seed()})")
        print(f"  Guidance:   {guidance_scale}")
        print(f"  Steps:      {inference_steps}")
        print(f"  Resolution: {resolution_int}")
        print(f"  DeepCache:  {enable_deepcache}")

        # ---------- Optional DeepCache ----------
        if enable_deepcache:
            try:
                from DeepCache import DeepCacheSDHelper
                helper = DeepCacheSDHelper(pipe=pipeline)
                helper.set_params(cache_interval=3, cache_branch_id=0)
                helper.enable()
                print("[LatentSync] DeepCache enabled")
            except ImportError:
                print("[LatentSync] WARNING: DeepCache not installed, proceeding without it.")

        mask_image_path = os.path.join(LATENTSYNC_ROOT, DEFAULT_MASK)
        if not os.path.isfile(mask_image_path):
            mask_image_path = os.path.join(LATENTSYNC_ROOT, "latentsync", "utils", "mask.png")

        # Ensure checkpoints symlink exists in ComfyUI root for face detector
        comfyui_root = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
        ckpt_link = os.path.join(comfyui_root, "checkpoints")
        if not os.path.islink(ckpt_link) and not os.path.exists(ckpt_link):
            try:
                os.symlink(os.path.join(LATENTSYNC_ROOT, "checkpoints"), ckpt_link)
                print(f"[LatentSync] Created symlink: {ckpt_link} -> {LATENTSYNC_ROOT}/checkpoints")
            except OSError:
                pass

        # ---------- run pipeline ----------
        # Ensure pipeline_temp directory exists before calling pipeline
        pipeline_temp_dir = os.path.abspath(os.path.join(temp_dir, "pipeline_temp"))
        os.makedirs(pipeline_temp_dir, exist_ok=True)

        old_cwd = os.getcwd()
        os.chdir(LATENTSYNC_ROOT)
        try:
            pipeline(
                video_path=temp_video_path,
                audio_path=temp_audio_path,
                video_out_path=temp_output_path,
                num_frames=config.data.num_frames,
                num_inference_steps=inference_steps,
                guidance_scale=guidance_scale,
                weight_dtype=dtype,
                width=resolution_int,
                height=resolution_int,
                mask_image_path=mask_image_path,
                temp_dir=pipeline_temp_dir,
            )
        finally:
            os.chdir(old_cwd)

        # ---------- read output back into VHS-compatible types ----------
        out_images = _read_video_to_image_tensor(temp_output_path)
        out_frame_count = out_images.shape[0]

        # Read output audio (pipeline writes pipeline_temp/audio.wav during processing)
        temp_audio_out = os.path.join(pipeline_temp_dir, "audio.wav")
        if os.path.isfile(temp_audio_out):
            out_audio = _read_audio_to_audio_dict(temp_audio_out)
        else:
            # Pipeline didn't produce a separate audio file (rare edge case);
            # fall back to extracting audio from the merged output video
            import subprocess as sp
            temp_audio_fallback = os.path.join(temp_dir, "output_audio.wav")
            sp.run([
                "ffmpeg", "-y", "-loglevel", "error",
                "-i", temp_output_path,
                "-vn", "-acodec", "pcm_f32le",
                temp_audio_fallback,
            ], check=True)
            out_audio = _read_audio_to_audio_dict(temp_audio_fallback)

        # Build output video_info
        h, w = out_images.shape[1], out_images.shape[2]
        out_video_info = {
            "source_fps": fps,
            "source_frame_count": out_frame_count,
            "source_duration": out_frame_count / fps,
            "source_width": w,
            "source_height": h,
            "loaded_fps": fps,
            "loaded_frame_count": out_frame_count,
            "loaded_duration": out_frame_count / fps,
            "loaded_width": w,
            "loaded_height": h,
        }

        # ---------- cleanup ----------
        # Remove temp input files and pipeline temp directory
        try:
            for tmp in [temp_video_path, temp_audio_path, temp_output_path]:
                if os.path.isfile(tmp):
                    os.remove(tmp)
            if os.path.isdir(pipeline_temp_dir):
                shutil.rmtree(pipeline_temp_dir)
        except Exception:
            pass

        print(f"[LatentSync] Done! Output: {out_frame_count} frames, {fps} fps, {w}x{h}")
        return (out_images, out_frame_count, out_audio, out_video_info)


# ---------------------------------------------------------------------------
# 5. Node registration for ComfyUI
# ---------------------------------------------------------------------------
NODE_CLASS_MAPPINGS = {
    "LatentSyncLoader": LatentSyncLoader,
    "LatentSyncSampler": LatentSyncSampler,
}

NODE_DISPLAY_NAME_MAPPINGS = {
    "LatentSyncLoader": "LatentSync Loader",
    "LatentSyncSampler": "LatentSync Sampler",
}
