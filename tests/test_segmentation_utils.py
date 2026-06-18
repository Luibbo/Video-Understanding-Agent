"""Tests for the mask post-processing helpers in src/segmentation/utils.py.

These are pure numpy functions — no model, no GPU — so they exercise the exact
geometry the VLM crops and the UI overlays depend on.
"""

import numpy as np

from src.segmentation.utils import (
    _PALETTE,
    color_for,
    crop_to_mask,
    mask_to_bbox,
    overlay_mask,
    overlay_masks,
)


def _mask(h=5, w=5, region=(slice(1, 3), slice(2, 4))):
    m = np.zeros((h, w), dtype=bool)
    m[region] = True
    return m


# --------------------------------------------------------------------------- #
# mask_to_bbox
# --------------------------------------------------------------------------- #
def test_bbox_is_tight_and_exclusive_on_max():
    # True pixels at rows 1-2, cols 2-3 → XYXY with +1 on the far edge.
    assert mask_to_bbox(_mask()) == (2, 1, 4, 3)


def test_bbox_of_empty_mask_is_none():
    assert mask_to_bbox(np.zeros((4, 4), dtype=bool)) is None


def test_bbox_single_pixel():
    m = np.zeros((3, 3), dtype=bool)
    m[2, 0] = True
    assert mask_to_bbox(m) == (0, 2, 1, 3)


# --------------------------------------------------------------------------- #
# crop_to_mask
# --------------------------------------------------------------------------- #
def test_crop_no_padding_matches_bbox():
    img = np.arange(5 * 5 * 3, dtype=np.uint8).reshape(5, 5, 3)
    crop = crop_to_mask(img, _mask(), padding=0)
    # bbox (2,1,4,3) → image[1:3, 2:4]
    assert crop.shape == (2, 2, 3)
    np.testing.assert_array_equal(crop, img[1:3, 2:4])


def test_crop_padding_is_clamped_to_bounds():
    img = np.zeros((5, 5, 3), dtype=np.uint8)
    # Padding of 10 would overrun the image; result must stay within (5,5).
    crop = crop_to_mask(img, _mask(), padding=10)
    assert crop.shape == (5, 5, 3)


def test_crop_background_fill_blanks_outside_mask():
    img = np.full((5, 5, 3), 200, dtype=np.uint8)
    bg = (0, 0, 0)
    crop = crop_to_mask(img, _mask(), padding=1, background=bg)

    # Rebuild the mask slice the function used: bbox (2,1,4,3) padded by 1 → [0:4, 1:5]
    crop_mask = _mask()[0:4, 1:5]
    assert (crop[crop_mask] == 200).all()        # object pixels untouched
    assert (crop[~crop_mask] == 0).all()         # surroundings filled with bg


def test_crop_of_empty_mask_is_none():
    assert crop_to_mask(np.zeros((5, 5, 3), np.uint8), np.zeros((5, 5), bool)) is None


# --------------------------------------------------------------------------- #
# overlay_mask
# --------------------------------------------------------------------------- #
def test_overlay_blends_only_masked_pixels():
    img = np.full((3, 3, 3), 100, dtype=np.uint8)
    mask = np.zeros((3, 3), dtype=bool)
    mask[0, 0] = True
    out = overlay_mask(img, mask, color=(200, 200, 200), alpha=0.5)

    assert tuple(out[0, 0]) == (150, 150, 150)   # 100*0.5 + 200*0.5
    assert tuple(out[2, 2]) == (100, 100, 100)   # untouched
    assert img[0, 0, 0] == 100                    # original not mutated


def test_overlay_masks_does_not_mutate_input():
    img = np.full((3, 3, 3), 10, dtype=np.uint8)
    overlay_masks(img, [(1, np.ones((3, 3), bool))])
    assert (img == 10).all()


# --------------------------------------------------------------------------- #
# color_for
# --------------------------------------------------------------------------- #
def test_color_for_cycles_palette():
    n = len(_PALETTE)
    for k in (0, 1, n - 1, n, n + 3, 2 * n):
        assert color_for(k) == _PALETTE[k % n]
