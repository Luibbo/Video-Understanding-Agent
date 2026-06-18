"""SAM 2 segmentation: image/video prediction and mask post-processing."""

from .predictor import SAM2Predictor, TrackedMask, resolve_device
from .utils import (
    color_for,
    crop_to_mask,
    mask_to_bbox,
    overlay_mask,
    overlay_masks,
)

__all__ = [
    "SAM2Predictor",
    "TrackedMask",
    "resolve_device",
    "color_for",
    "crop_to_mask",
    "mask_to_bbox",
    "overlay_mask",
    "overlay_masks",
]
