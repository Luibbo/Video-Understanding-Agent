"""SAM 2 wrapper exposing a single class for both image and video segmentation.

The image side answers "what is the mask for this prompt on this frame".
The video side answers "track these objects across the whole clip".

Both share one checkpoint/device so the model is built once per mode and reused.
"""

from __future__ import annotations

import logging
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Iterator, Optional, Sequence

import numpy as np
import torch

from sam2.build_sam import build_sam2, build_sam2_video_predictor
from sam2.sam2_image_predictor import SAM2ImagePredictor

logger = logging.getLogger(__name__)

# repo root: .../Video-Understanding-Agent  (this file is src/segmentation/predictor.py)
PROJECT_ROOT = Path(__file__).resolve().parents[2]

# Hydra resolves this name from the installed `sam2` package, not from our repo.
DEFAULT_MODEL_CFG = "configs/sam2.1/sam2.1_hiera_s.yaml"
DEFAULT_CHECKPOINT = PROJECT_ROOT / "checkpoints" / "sam2.1_hiera_small.pt"


def resolve_device(device: Optional[str] = None) -> torch.device:
    """Pick a torch device, honouring an explicit request or auto-detecting."""
    if device and device not in ("auto", ""):
        return torch.device(device)
    if torch.cuda.is_available():
        return torch.device("cuda")
    if torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")


@dataclass
class TrackedMask:
    """One object's mask on one frame of a propagated video."""

    obj_id: int
    mask: np.ndarray  # bool array, shape (H, W)


class SAM2Predictor:
    """Lazy wrapper over SAM 2's image and video predictors.

    The two underlying models are built on first use so that, on a small GPU,
    we never hold both in memory unless both modes are actually exercised.
    """

    def __init__(
        self,
        checkpoint: str | Path = DEFAULT_CHECKPOINT,
        model_cfg: str = DEFAULT_MODEL_CFG,
        device: Optional[str] = None,
    ) -> None:
        self.checkpoint = str(checkpoint)
        self.model_cfg = model_cfg
        self.device = resolve_device(device)

        self._image_predictor: Optional[SAM2ImagePredictor] = None
        self._video_predictor = None  # SAM2VideoPredictor
        self._video_state = None  # opaque inference_state dict

        logger.info(
            "SAM2Predictor configured: device=%s cfg=%s checkpoint=%s "
            "(models load lazily on first use)",
            self.device, self.model_cfg, self.checkpoint,
        )

    # ------------------------------------------------------------------ #
    # autocast helper
    # ------------------------------------------------------------------ #
    def _autocast(self):
        """bfloat16 autocast on CUDA, no-op elsewhere."""
        if self.device.type == "cuda":
            return torch.autocast(device_type="cuda", dtype=torch.bfloat16)
        return torch.autocast(device_type="cpu", enabled=False)

    # ------------------------------------------------------------------ #
    # image mode
    # ------------------------------------------------------------------ #
    @property
    def image_predictor(self) -> SAM2ImagePredictor:
        if self._image_predictor is None:
            logger.info("Building SAM 2 image model ...")
            t0 = time.perf_counter()
            model = build_sam2(self.model_cfg, self.checkpoint, device=str(self.device))
            self._image_predictor = SAM2ImagePredictor(model)
            logger.info("SAM 2 image model ready in %.1fs", time.perf_counter() - t0)
        return self._image_predictor

    def set_image(self, image: np.ndarray) -> None:
        """Set the current image (RGB, HxWx3 uint8) for subsequent predictions."""
        logger.info("set_image: %s — computing embedding", "x".join(map(str, image.shape)))
        with self._autocast(), torch.inference_mode():
            self.image_predictor.set_image(image)

    def predict_from_points(
        self,
        points: Sequence[Sequence[float]],
        labels: Sequence[int],
        multimask_output: bool = True,
    ) -> np.ndarray:
        """Best mask for the given point prompts. Points are (x, y); label 1=fg, 0=bg."""
        return self._predict(
            point_coords=np.asarray(points, dtype=np.float32),
            point_labels=np.asarray(labels, dtype=np.int32),
            box=None,
            multimask_output=multimask_output,
        )

    def predict_from_box(self, box: Sequence[float]) -> np.ndarray:
        """Best mask for an XYXY box prompt."""
        return self._predict(
            point_coords=None,
            point_labels=None,
            box=np.asarray(box, dtype=np.float32),
            multimask_output=False,
        )

    def _predict(self, point_coords, point_labels, box, multimask_output) -> np.ndarray:
        with self._autocast(), torch.inference_mode():
            masks, scores, _ = self.image_predictor.predict(
                point_coords=point_coords,
                point_labels=point_labels,
                box=box,
                multimask_output=multimask_output,
            )
        # masks: (C, H, W). Return the highest-scoring one as a bool mask.
        best = int(np.argmax(scores))
        mask = masks[best].astype(bool)
        logger.info(
            "predict: chose mask %d/%d (score=%.3f), %d px",
            best, len(scores), float(scores[best]), int(mask.sum()),
        )
        return mask

    # ------------------------------------------------------------------ #
    # video mode
    # ------------------------------------------------------------------ #
    @property
    def video_predictor(self):
        if self._video_predictor is None:
            logger.info("Building SAM 2 video model ...")
            t0 = time.perf_counter()
            self._video_predictor = build_sam2_video_predictor(
                self.model_cfg, self.checkpoint, device=str(self.device)
            )
            logger.info("SAM 2 video model ready in %.1fs", time.perf_counter() - t0)
        return self._video_predictor

    def init_video(self, source: str | Path, offload_to_cpu: bool = True) -> None:
        """Load a clip for tracking. `source` is an .mp4 file or a frames directory.

        Offloading to CPU is on by default since this targets a small (6 GB) GPU.
        """
        logger.info("init_video: loading %s (offload_to_cpu=%s) ...", source, offload_to_cpu)
        t0 = time.perf_counter()
        self._video_state = self.video_predictor.init_state(
            video_path=str(source),
            offload_video_to_cpu=offload_to_cpu,
            offload_state_to_cpu=offload_to_cpu,
        )
        logger.info("init_video: clip loaded in %.1fs", time.perf_counter() - t0)

    def reset_video(self) -> None:
        """Clear all prompts/tracks but keep the loaded frames."""
        if self._video_state is not None:
            logger.info("reset_video: clearing prompts/tracks")
            self.video_predictor.reset_state(self._video_state)

    def add_box(self, frame_idx: int, obj_id: int, box: Sequence[float]) -> np.ndarray:
        """Prompt an object with an XYXY box on a frame. Returns that frame's mask."""
        return self._add_prompt(frame_idx, obj_id, box=np.asarray(box, dtype=np.float32))

    def add_points(
        self,
        frame_idx: int,
        obj_id: int,
        points: Sequence[Sequence[float]],
        labels: Sequence[int],
    ) -> np.ndarray:
        """Prompt an object with points on a frame. Returns that frame's mask."""
        return self._add_prompt(
            frame_idx,
            obj_id,
            points=np.asarray(points, dtype=np.float32),
            labels=np.asarray(labels, dtype=np.int32),
        )

    def _add_prompt(self, frame_idx, obj_id, points=None, labels=None, box=None):
        if self._video_state is None:
            raise RuntimeError("Call init_video(...) before adding prompts.")
        kind = "box" if box is not None else f"{len(points)} point(s)"
        logger.info("add_prompt: obj %d on frame %d via %s", obj_id, frame_idx, kind)
        with self._autocast(), torch.inference_mode():
            _, obj_ids, mask_logits = self.video_predictor.add_new_points_or_box(
                inference_state=self._video_state,
                frame_idx=frame_idx,
                obj_id=obj_id,
                points=points,
                labels=labels,
                box=box,
            )
        idx = list(obj_ids).index(obj_id)
        return (mask_logits[idx] > 0.0).squeeze().cpu().numpy().astype(bool)

    def propagate(self) -> Iterator[tuple[int, list[TrackedMask]]]:
        """Yield (frame_idx, [TrackedMask, ...]) for every frame of the clip."""
        if self._video_state is None:
            raise RuntimeError("Call init_video(...) before propagating.")
        logger.info("propagate: tracking across the clip ...")
        t0 = time.perf_counter()
        n_frames = 0
        with self._autocast(), torch.inference_mode():
            for frame_idx, obj_ids, mask_logits in self.video_predictor.propagate_in_video(
                self._video_state
            ):
                masks = [
                    TrackedMask(
                        obj_id=int(obj_id),
                        mask=(mask_logits[i] > 0.0).squeeze().cpu().numpy().astype(bool),
                    )
                    for i, obj_id in enumerate(obj_ids)
                ]
                n_frames += 1
                # One line per ~30 frames keeps long clips from flooding the log.
                if frame_idx % 30 == 0:
                    logger.info("propagate: frame %d, %d object(s)", frame_idx, len(masks))
                yield int(frame_idx), masks
        logger.info("propagate: done — %d frames in %.1fs", n_frames, time.perf_counter() - t0)
