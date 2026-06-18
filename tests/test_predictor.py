"""Tests for the model-free parts of src/segmentation/predictor.py.

Building SAM 2 needs the checkpoint and (ideally) a GPU, so we don't exercise
prediction here — only device resolution and the TrackedMask container, which
are pure logic.
"""

import numpy as np
import torch

from src.segmentation.predictor import TrackedMask, resolve_device


def test_resolve_device_honours_explicit_request():
    # An explicit string wins even if that backend isn't present on this box.
    assert resolve_device("cpu").type == "cpu"
    assert resolve_device("cuda").type == "cuda"


def test_resolve_device_auto_returns_a_real_backend():
    for req in (None, "", "auto"):
        dev = resolve_device(req)
        assert isinstance(dev, torch.device)
        assert dev.type in {"cpu", "cuda", "mps"}


def test_tracked_mask_holds_id_and_mask():
    m = np.ones((2, 2), dtype=bool)
    tm = TrackedMask(obj_id=3, mask=m)
    assert tm.obj_id == 3
    np.testing.assert_array_equal(tm.mask, m)
