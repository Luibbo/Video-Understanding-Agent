"""Turn a video file into a directory of JPEG frames for SAM 2 to track.

SAM 2's video predictor wants frames as ``00000.jpg``, ``00001.jpg``, … in one
folder. We also subsample (``every_n``) to fit a small GPU's memory and speed up
tracking, and we report the resulting playback fps so an exported overlay video
runs at the right speed (``source_fps / every_n``).
"""

from __future__ import annotations

import logging
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Optional

import cv2

logger = logging.getLogger(__name__)


@dataclass
class ExtractResult:
    """Where the frames went and how to play them back."""

    frames_dir: Path
    count: int          # number of frames written
    source_fps: float   # fps of the original video
    every_n: int        # kept 1 of every `every_n` frames
    output_fps: float   # source_fps / every_n — fps for an overlay video

    @property
    def frame_paths(self) -> list[Path]:
        return sorted(self.frames_dir.glob("*.jpg"))


def get_video_fps(video_path: str | Path) -> float:
    """Read the frame rate of a video without decoding it."""
    cap = cv2.VideoCapture(str(video_path))
    if not cap.isOpened():
        raise RuntimeError(f"Could not open video: {video_path}")
    try:
        return float(cap.get(cv2.CAP_PROP_FPS))
    finally:
        cap.release()


def extract_frames(
    video_path: str | Path,
    output_dir: str | Path,
    every_n: int = 1,
    end_frame: Optional[int] = None,
) -> ExtractResult:
    """Write every `every_n`-th frame of `video_path` to `output_dir` as JPEGs.

    Frames are named by their *saved* index (``00000.jpg`` …) so the directory is
    a contiguous sequence SAM 2 can load. Stops early at `end_frame` (counted in
    source frames, before subsampling) when given.
    """
    if every_n < 1:
        raise ValueError(f"every_n must be >= 1, got {every_n}")

    video_path = Path(video_path)
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    cap = cv2.VideoCapture(str(video_path))
    if not cap.isOpened():
        raise RuntimeError(f"Could not open video: {video_path}")

    source_fps = float(cap.get(cv2.CAP_PROP_FPS))
    logger.info(
        "extract_frames: %s -> %s (every_n=%d, end_frame=%s, source_fps=%.3f)",
        video_path.name, output_dir, every_n, end_frame, source_fps,
    )

    frame_index = 0
    saved_index = 0
    t0 = time.perf_counter()
    try:
        while True:
            if end_frame is not None and frame_index >= end_frame:
                break
            ret, frame = cap.read()
            if not ret:
                break
            if frame_index % every_n == 0:
                out = output_dir / f"{saved_index:05d}.jpg"
                cv2.imwrite(str(out), frame)
                saved_index += 1
            frame_index += 1
    finally:
        cap.release()

    output_fps = source_fps / every_n if every_n else source_fps
    logger.info(
        "extract_frames: wrote %d frames in %.1fs (output_fps=%.3f)",
        saved_index, time.perf_counter() - t0, output_fps,
    )
    return ExtractResult(
        frames_dir=output_dir,
        count=saved_index,
        source_fps=source_fps,
        every_n=every_n,
        output_fps=output_fps,
    )
