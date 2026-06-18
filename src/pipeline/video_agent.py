"""The video pipeline: track objects with SAM 2, then describe them with the VLM.

A :class:`VideoAgent` ties three pieces together:

  1. :func:`extract_frames` — video file → JPEG frames (subsampled),
  2. :class:`SAM2Predictor` — prompt objects on one frame, propagate across the clip,
  3. :class:`VLMClient` — crop each tracked object and ask what it is / what it's doing.

It also renders an overlay video so you can see the tracks. The predictor and
VLM are injected (defaulting to lazily-built real ones) so the orchestration can
be tested without loading any model.
"""

from __future__ import annotations

import logging
from dataclasses import dataclass, field
from pathlib import Path
from typing import Optional, Sequence

import cv2
import numpy as np

from ..segmentation import SAM2Predictor, crop_to_mask, overlay_masks
from ..vlm import VLMClient, prompts
from .frame_extractor import ExtractResult, extract_frames

logger = logging.getLogger(__name__)

# frame_idx -> {obj_id -> bool mask (H, W)}
Segments = dict[int, dict[int, np.ndarray]]


@dataclass
class ObjectDescription:
    """A VLM answer about one tracked object on one frame."""

    frame_idx: int
    obj_id: int
    text: str


@dataclass
class VideoResult:
    """Everything the pipeline produced for one clip."""

    segments: Segments = field(default_factory=dict)
    descriptions: list[ObjectDescription] = field(default_factory=list)
    output_video: Optional[Path] = None
    extract: Optional[ExtractResult] = None


class VideoAgent:
    def __init__(
        self,
        predictor: Optional[SAM2Predictor] = None,
        vlm: Optional[VLMClient] = None,
        device: Optional[str] = None,
    ) -> None:
        self.predictor = predictor or SAM2Predictor(device=device)
        self._vlm = vlm  # built lazily on first describe so tracking-only runs are cheap
        self._device = device
        self._extract: Optional[ExtractResult] = None
        self._frames_dir: Optional[Path] = None

    @property
    def vlm(self) -> VLMClient:
        if self._vlm is None:
            self._vlm = VLMClient(device=self._device)
        return self._vlm

    # ------------------------------------------------------------------ #
    # setup: frames + load clip
    # ------------------------------------------------------------------ #
    def prepare(
        self,
        video_path: str | Path,
        frames_dir: str | Path,
        every_n: int = 1,
        end_frame: Optional[int] = None,
    ) -> ExtractResult:
        """Extract frames from `video_path` and load them into the tracker."""
        self._extract = extract_frames(video_path, frames_dir, every_n, end_frame)
        self._frames_dir = self._extract.frames_dir
        self.predictor.init_video(self._frames_dir)
        return self._extract

    # ------------------------------------------------------------------ #
    # prompting (delegates to the predictor; here for a single entry point)
    # ------------------------------------------------------------------ #
    def add_points(
        self,
        frame_idx: int,
        obj_id: int,
        points: Sequence[Sequence[float]],
        labels: Sequence[int],
    ) -> np.ndarray:
        return self.predictor.add_points(frame_idx, obj_id, points, labels)

    def add_box(self, frame_idx: int, obj_id: int, box: Sequence[float]) -> np.ndarray:
        return self.predictor.add_box(frame_idx, obj_id, box)

    # ------------------------------------------------------------------ #
    # tracking + describing
    # ------------------------------------------------------------------ #
    def _frame_rgb(self, frame_idx: int) -> np.ndarray:
        """Load one extracted frame as RGB (frames on disk are BGR JPEGs)."""
        path = self._frames_dir / f"{frame_idx:05d}.jpg"
        bgr = cv2.imread(str(path))
        if bgr is None:
            raise RuntimeError(f"Could not read frame {frame_idx} at {path}")
        return cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)

    def track(self, describe_every: int = 0) -> VideoResult:
        """Propagate the prompted objects across the clip.

        If `describe_every > 0`, run the VLM on every `describe_every`-th frame:
        for each tracked object, crop it and ask the scene+crop question.
        """
        if self._frames_dir is None:
            raise RuntimeError("Call prepare(...) before track().")

        result = VideoResult(extract=self._extract)
        for frame_idx, masks in self.predictor.propagate():
            result.segments[frame_idx] = {m.obj_id: m.mask for m in masks}

            if describe_every and frame_idx % describe_every == 0:
                self._describe_frame(frame_idx, masks, result)

        logger.info(
            "track: %d frames segmented, %d description(s)",
            len(result.segments), len(result.descriptions),
        )
        return result

    def _describe_frame(self, frame_idx, masks, result: VideoResult) -> None:
        scene = self._frame_rgb(frame_idx)
        for m in masks:
            if not m.mask.any():
                continue
            crop = crop_to_mask(scene, m.mask)
            if crop is None:
                continue
            text = self.vlm.describe(prompts.SCENE_AND_CROP, images=[scene, crop])
            result.descriptions.append(ObjectDescription(frame_idx, m.obj_id, text))
            logger.info("describe: frame %d obj %d -> %s", frame_idx, m.obj_id, text)

    # ------------------------------------------------------------------ #
    # export
    # ------------------------------------------------------------------ #
    def export(
        self,
        result: VideoResult,
        output_path: str | Path,
        fps: Optional[float] = None,
        alpha: float = 0.5,
    ) -> Path:
        """Write an overlay video of the tracked masks to `output_path`."""
        if self._frames_dir is None:
            raise RuntimeError("Call prepare(...) before export().")
        fps = fps or (self._extract.output_fps if self._extract else 30.0)
        out = export_overlay_video(
            self._frames_dir, result.segments, output_path, fps=fps, alpha=alpha
        )
        result.output_video = out
        return out


def export_overlay_video(
    frames_dir: str | Path,
    segments: Segments,
    output_path: str | Path,
    fps: float = 30.0,
    alpha: float = 0.5,
) -> Path:
    """Blend each frame's masks onto it and write an mp4. Colours come from
    :func:`color_for`, so they match the image-tab overlays.
    """
    frames_dir = Path(frames_dir)
    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)

    frame_paths = sorted(frames_dir.glob("*.jpg"))
    if not frame_paths:
        raise RuntimeError(f"No frames found in {frames_dir}")

    first = cv2.imread(str(frame_paths[0]))
    h, w = first.shape[:2]
    # H.264 ("avc1") so browsers can play the result inline in the Gradio player;
    # the older "mp4v" (MPEG-4 Part 2) codec only plays after downloading. Fall
    # back to mp4v if this build can't open an H.264 writer.
    writer = cv2.VideoWriter(str(output_path), cv2.VideoWriter_fourcc(*"avc1"), fps, (w, h))
    if not writer.isOpened():
        logger.warning("export: H.264 (avc1) writer unavailable, falling back to mp4v")
        writer = cv2.VideoWriter(str(output_path), cv2.VideoWriter_fourcc(*"mp4v"), fps, (w, h))
    logger.info(
        "export: %d frames -> %s at %.2f fps (%dx%d)",
        len(frame_paths), output_path, fps, w, h,
    )

    try:
        for frame_idx, path in enumerate(frame_paths):
            bgr = cv2.imread(str(path))
            masks = segments.get(frame_idx)
            if masks:
                # Overlay in RGB so palette colours render correctly, then back to BGR.
                rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
                rgb = overlay_masks(rgb, masks.items(), alpha=alpha)
                bgr = cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR)
            writer.write(bgr)
    finally:
        writer.release()

    logger.info("export: wrote %s", output_path)
    return output_path
