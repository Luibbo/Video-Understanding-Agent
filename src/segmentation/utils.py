"""Helpers that turn SAM 2 masks into things the VLM and UI can use:
a tight bounding box, a cropped object thumbnail, and colour overlays.
"""

from __future__ import annotations

from typing import Iterable, Optional

import numpy as np

# Distinct, reasonably bright RGB colours cycled per object id.
_PALETTE: tuple[tuple[int, int, int], ...] = (
    (255, 56, 56),    # red
    (56, 178, 255),   # blue
    (72, 220, 120),   # green
    (255, 190, 40),   # amber
    (190, 90, 255),   # purple
    (255, 110, 200),  # pink
    (60, 220, 220),   # cyan
)


def color_for(obj_id: int) -> tuple[int, int, int]:
    """Stable colour for a given object id."""
    return _PALETTE[obj_id % len(_PALETTE)]


def mask_to_bbox(mask: np.ndarray) -> Optional[tuple[int, int, int, int]]:
    """Tight XYXY box around the mask's True pixels, or None if the mask is empty."""
    ys, xs = np.where(mask)
    if xs.size == 0:
        return None
    return int(xs.min()), int(ys.min()), int(xs.max()) + 1, int(ys.max()) + 1


def crop_to_mask(
    image: np.ndarray,
    mask: np.ndarray,
    padding: int = 16,
    background: Optional[tuple[int, int, int]] = None,
) -> Optional[np.ndarray]:
    """Crop `image` to the mask's bbox (plus padding).

    If `background` is given, pixels outside the mask within the crop are filled
    with that colour so the VLM sees only the object; otherwise the raw crop is
    returned with surrounding context intact.
    """
    bbox = mask_to_bbox(mask)
    if bbox is None:
        return None

    h, w = mask.shape[:2]
    x0, y0, x1, y1 = bbox
    x0 = max(0, x0 - padding)
    y0 = max(0, y0 - padding)
    x1 = min(w, x1 + padding)
    y1 = min(h, y1 + padding)

    crop = image[y0:y1, x0:x1].copy()
    if background is not None:
        crop_mask = mask[y0:y1, x0:x1]
        crop[~crop_mask] = np.asarray(background, dtype=crop.dtype)
    return crop


def overlay_mask(
    image: np.ndarray,
    mask: np.ndarray,
    color: tuple[int, int, int],
    alpha: float = 0.5,
) -> np.ndarray:
    """Blend a single coloured mask onto a copy of `image` (RGB uint8)."""
    out = image.copy()
    color_arr = np.asarray(color, dtype=np.float32)
    region = out[mask].astype(np.float32)
    out[mask] = (region * (1.0 - alpha) + color_arr * alpha).astype(np.uint8)
    return out


def overlay_masks(
    image: np.ndarray,
    masks: Iterable[tuple[int, np.ndarray]],
    alpha: float = 0.5,
) -> np.ndarray:
    """Blend several `(obj_id, mask)` pairs, each coloured by its id."""
    out = image.copy()
    for obj_id, mask in masks:
        out = overlay_mask(out, mask, color_for(obj_id), alpha=alpha)
    return out
