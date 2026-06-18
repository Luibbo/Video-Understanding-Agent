"""Qwen2.5-VL wrapper exposing one class for image+text question answering.

The model and processor are built lazily on first use and reused for the rest
of the session, so on a small (6 GB) GPU we only pay the load cost — and only
co-reside with SAM 2 — once a VLM question is actually asked.

4-bit quantization (bitsandbytes) only works on CUDA, so it is applied there
and skipped on CPU/MPS, where the model loads in its compute dtype instead.
"""

from __future__ import annotations

import logging
import time
from typing import Optional, Sequence, Union

import numpy as np
import torch
from PIL import Image

from ..segmentation.predictor import resolve_device

logger = logging.getLogger(__name__)

# 3B fits a small GPU once quantized; swap for a larger Instruct variant on more VRAM.
DEFAULT_MODEL_ID = "Qwen/Qwen2.5-VL-3B-Instruct"
DEFAULT_MAX_NEW_TOKENS = 256

ImageLike = Union[np.ndarray, Image.Image]


def _to_pil(img: ImageLike) -> Image.Image:
    """Accept an RGB uint8 numpy array or a PIL image; return a PIL image."""
    if isinstance(img, Image.Image):
        return img
    if isinstance(img, np.ndarray):
        return Image.fromarray(img)
    raise TypeError(f"Expected np.ndarray or PIL.Image, got {type(img)!r}")


class VLMClient:
    """Lazy wrapper over a Qwen2.5-VL image-text-to-text model.

    Build once, then call :meth:`describe` with a question and one or more
    images. Inputs may be RGB uint8 numpy arrays (as produced by SAM 2 crops)
    or PIL images.
    """

    def __init__(
        self,
        model_id: str = DEFAULT_MODEL_ID,
        device: Optional[str] = None,
        quantize: Optional[bool] = None,
        max_new_tokens: int = DEFAULT_MAX_NEW_TOKENS,
    ) -> None:
        self.model_id = model_id
        self.device = resolve_device(device)
        # Default: quantize iff we're on CUDA (bitsandbytes requirement).
        self.quantize = self.device.type == "cuda" if quantize is None else quantize
        self.max_new_tokens = max_new_tokens

        self._processor = None
        self._model = None

        logger.info(
            "VLMClient configured: model=%s device=%s quantize=%s dtype=%s "
            "(model loads lazily on first describe())",
            self.model_id, self.device, self.quantize, self.compute_dtype,
        )

    # ------------------------------------------------------------------ #
    # lazy build
    # ------------------------------------------------------------------ #
    @property
    def compute_dtype(self) -> torch.dtype:
        return torch.bfloat16 if self.device.type == "cuda" else torch.float32

    @property
    def processor(self):
        if self._processor is None:
            from transformers import AutoProcessor

            logger.info("Loading processor for %s ...", self.model_id)
            t0 = time.perf_counter()
            self._processor = AutoProcessor.from_pretrained(self.model_id)
            logger.info("Processor ready in %.1fs", time.perf_counter() - t0)
        return self._processor

    @property
    def model(self):
        if self._model is None:
            from transformers import AutoModelForImageTextToText

            kwargs = {"dtype": self.compute_dtype}
            if self.quantize:
                from transformers import BitsAndBytesConfig

                kwargs["quantization_config"] = BitsAndBytesConfig(
                    load_in_4bit=True,
                    bnb_4bit_use_double_quant=True,
                    bnb_4bit_quant_type="nf4",
                    bnb_4bit_compute_dtype=torch.bfloat16,
                )
                kwargs["device_map"] = "auto"

            logger.info(
                "Loading model %s (quantize=%s) — first call downloads weights if "
                "not cached; this can take a while ...",
                self.model_id, self.quantize,
            )
            t0 = time.perf_counter()
            model = AutoModelForImageTextToText.from_pretrained(self.model_id, **kwargs)
            # device_map="auto" already placed the model; otherwise move it ourselves.
            if "device_map" not in kwargs:
                model = model.to(self.device)
            self._model = model
            logger.info("Model ready in %.1fs", time.perf_counter() - t0)
        return self._model

    # ------------------------------------------------------------------ #
    # inference
    # ------------------------------------------------------------------ #
    def describe(
        self,
        query: str,
        images: Sequence[ImageLike],
        max_new_tokens: Optional[int] = None,
    ) -> str:
        """Answer `query` about one or more `images`. Returns the decoded text.

        Images are sent first, in order, followed by the text — matching the
        "[full scene, cropped object]" convention used by the prompt builders.
        """
        from qwen_vl_utils import process_vision_info

        if not images:
            raise ValueError("describe() needs at least one image.")

        cap = max_new_tokens or self.max_new_tokens
        logger.info(
            "describe(): %d image(s), max_new_tokens=%d, query=%r",
            len(images), cap, (query[:80] + "...") if len(query) > 80 else query,
        )

        content = [{"type": "image", "image": _to_pil(img)} for img in images]
        content.append({"type": "text", "text": query})
        messages = [{"role": "user", "content": content}]

        text = self.processor.apply_chat_template(
            messages, tokenize=False, add_generation_prompt=True
        )
        image_inputs, video_inputs = process_vision_info(messages)
        inputs = self.processor(
            text=[text],
            images=image_inputs,
            videos=video_inputs,
            return_tensors="pt",
        ).to(self.model.device)

        prompt_len = inputs["input_ids"].shape[1]
        logger.debug("Prompt tokens: %d; running generate() ...", prompt_len)

        t0 = time.perf_counter()
        with torch.inference_mode():
            output_ids = self.model.generate(**inputs, max_new_tokens=cap)
        dt = time.perf_counter() - t0

        trimmed = output_ids[:, prompt_len:]
        response = self.processor.batch_decode(trimmed, skip_special_tokens=True)[0].strip()
        logger.info(
            "describe() done in %.2fs: %d new tokens, %d chars",
            dt, trimmed.shape[1], len(response),
        )
        return response
