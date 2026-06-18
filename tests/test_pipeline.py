"""Tests for the video pipeline: frame extraction, overlay export, and the
VideoAgent orchestration.

Frame extraction and export are exercised against real files (the sample clip
and tiny synthetic frames). The agent's track/describe loop is tested with a
fake predictor and fake VLM, so no SAM 2 or Qwen weights are loaded.
"""

from pathlib import Path

import cv2
import numpy as np
import pytest

from src.pipeline import extract_frames, export_overlay_video, get_video_fps
from src.pipeline.video_agent import ObjectDescription, VideoAgent
from src.segmentation.predictor import TrackedMask

SAMPLE = Path("data/videos/15878114_1920_1080_25fps.mp4")


# --------------------------------------------------------------------------- #
# frame_extractor (real video)
# --------------------------------------------------------------------------- #
@pytest.mark.skipif(not SAMPLE.exists(), reason="sample video not present")
def test_get_video_fps_reads_25():
    assert round(get_video_fps(SAMPLE)) == 25


@pytest.mark.skipif(not SAMPLE.exists(), reason="sample video not present")
def test_extract_respects_every_n_and_end_frame(tmp_path):
    # First 20 source frames, keeping 1 in 3 → indices 0,3,6,9,12,15,18 = 7 frames.
    res = extract_frames(SAMPLE, tmp_path, every_n=3, end_frame=20)
    assert res.count == 7
    assert len(list(tmp_path.glob("*.jpg"))) == 7
    assert (tmp_path / "00000.jpg").exists()
    assert (tmp_path / "00006.jpg").exists()           # contiguous saved naming
    # Output fps is the source rate divided by the subsample factor.
    assert res.output_fps == pytest.approx(res.source_fps / 3)


def test_extract_rejects_bad_every_n(tmp_path):
    with pytest.raises(ValueError):
        extract_frames("whatever.mp4", tmp_path, every_n=0)


# --------------------------------------------------------------------------- #
# export_overlay_video (synthetic frames, no model)
# --------------------------------------------------------------------------- #
def _write_frames(directory: Path, n: int, size=(32, 48)):
    h, w = size
    for i in range(n):
        cv2.imwrite(str(directory / f"{i:05d}.jpg"), np.full((h, w, 3), 30, np.uint8))


def test_export_writes_a_readable_video(tmp_path):
    frames_dir = tmp_path / "frames"
    frames_dir.mkdir()
    _write_frames(frames_dir, 5)

    # A mask covering the left half on two of the five frames.
    mask = np.zeros((32, 48), dtype=bool)
    mask[:, :24] = True
    segments = {0: {1: mask}, 2: {1: mask}}

    out = export_overlay_video(frames_dir, segments, tmp_path / "out.mp4", fps=10)
    assert out.exists() and out.stat().st_size > 0

    cap = cv2.VideoCapture(str(out))
    assert cap.isOpened()
    assert int(cap.get(cv2.CAP_PROP_FRAME_COUNT)) == 5    # one written per source frame
    cap.release()


def test_export_raises_on_empty_dir(tmp_path):
    with pytest.raises(RuntimeError):
        export_overlay_video(tmp_path, {}, tmp_path / "out.mp4")


# --------------------------------------------------------------------------- #
# VideoAgent orchestration (fake predictor + fake VLM)
# --------------------------------------------------------------------------- #
class _FakePredictor:
    """Stands in for SAM2Predictor: yields a moving 1-object mask per frame."""

    def __init__(self, n_frames=4, size=(20, 20)):
        self.n_frames = n_frames
        self.h, self.w = size

    def init_video(self, source):
        self.source = source

    def propagate(self):
        for f in range(self.n_frames):
            mask = np.zeros((self.h, self.w), dtype=bool)
            mask[f:f + 3, f:f + 3] = True            # non-empty, shifts each frame
            yield f, [TrackedMask(obj_id=1, mask=mask)]


class _FakeVLM:
    def __init__(self):
        self.calls = []

    def describe(self, query, images):
        self.calls.append((query, images))
        return f"answer {len(self.calls)}"


def _agent_with_frames(tmp_path, n_frames):
    frames_dir = tmp_path / "frames"
    frames_dir.mkdir()
    _write_frames(frames_dir, n_frames)
    agent = VideoAgent(predictor=_FakePredictor(n_frames=n_frames), vlm=_FakeVLM())
    # Bypass real extraction; point the agent at our synthetic frames.
    agent._frames_dir = frames_dir
    return agent


def test_track_builds_segments_for_every_frame(tmp_path):
    agent = _agent_with_frames(tmp_path, n_frames=4)
    result = agent.track(describe_every=0)

    assert sorted(result.segments) == [0, 1, 2, 3]
    assert all(1 in frame_masks for frame_masks in result.segments.values())
    assert result.descriptions == []                 # describing was off


def test_track_describes_only_on_the_interval(tmp_path):
    agent = _agent_with_frames(tmp_path, n_frames=4)
    result = agent.track(describe_every=2)            # frames 0 and 2

    described_frames = sorted(d.frame_idx for d in result.descriptions)
    assert described_frames == [0, 2]
    assert all(isinstance(d, ObjectDescription) for d in result.descriptions)
    # Each call received [full scene, crop] — two images.
    assert all(len(images) == 2 for _, images in agent._vlm.calls)


def test_track_requires_prepare_first():
    agent = VideoAgent(predictor=_FakePredictor(), vlm=_FakeVLM())
    with pytest.raises(RuntimeError):
        agent.track()
