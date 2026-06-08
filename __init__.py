"""
ComfyUI-LatentSync: Integrate LatentSync lip-sync into ComfyUI.

Nodes:
- LatentSyncLoader: Load the LatentSync model (UNet, VAE, Whisper, Scheduler)
- LatentSyncSampler: Run lipsync inference on video + audio
"""

from .nodes import NODE_CLASS_MAPPINGS, NODE_DISPLAY_NAME_MAPPINGS

__all__ = ["NODE_CLASS_MAPPINGS", "NODE_DISPLAY_NAME_MAPPINGS"]
