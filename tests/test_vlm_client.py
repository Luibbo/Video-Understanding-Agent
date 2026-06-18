"""Tests for src/vlm/client.py and src/vlm/prompts.py.

The Qwen weights are large and CUDA-only when quantized, so we never load the
real model. Instead we verify:
  * input coercion (_to_pil),
  * the device/quantize/dtype decisions made at construction time (lazy — no
    model is built),
  * the describe() message contract, with the processor/model faked out.
"""

import sys
import types

import numpy as np
import pytest
import torch
from PIL import Image

from src.vlm import prompts
from src.vlm.client import VLMClient, _to_pil


# --------------------------------------------------------------------------- #
# _to_pil
# --------------------------------------------------------------------------- #
def test_to_pil_from_numpy():
    arr = np.zeros((4, 4, 3), dtype=np.uint8)
    out = _to_pil(arr)
    assert isinstance(out, Image.Image)
    assert out.size == (4, 4)


def test_to_pil_passes_through_pil():
    img = Image.new("RGB", (2, 2))
    assert _to_pil(img) is img


def test_to_pil_rejects_other_types():
    with pytest.raises(TypeError):
        _to_pil("not an image")


# --------------------------------------------------------------------------- #
# construction: lazy, and correct device/quantize/dtype decisions
# --------------------------------------------------------------------------- #
def test_cpu_client_is_unquantized_fp32_and_lazy():
    c = VLMClient(device="cpu")
    assert c.device.type == "cpu"
    assert c.quantize is False                 # bitsandbytes is CUDA-only
    assert c.compute_dtype == torch.float32
    assert c._model is None and c._processor is None   # nothing built yet


def test_cuda_client_defaults_to_quantized_bf16():
    # Constructing for CUDA must not touch the GPU; it only sets flags.
    c = VLMClient(device="cuda")
    assert c.quantize is True
    assert c.compute_dtype == torch.bfloat16


def test_quantize_flag_can_be_forced_off_or_on():
    assert VLMClient(device="cuda", quantize=False).quantize is False
    assert VLMClient(device="cpu", quantize=True).quantize is True


# --------------------------------------------------------------------------- #
# describe(): contract, with model/processor faked
# --------------------------------------------------------------------------- #
class _FakeInputs(dict):
    """dict that survives ``**inputs`` unpacking and ``inputs["input_ids"]``."""

    def to(self, device):
        return self


class _FakeProcessor:
    def __init__(self):
        self.seen_messages = None

    def apply_chat_template(self, messages, **kw):
        self.seen_messages = messages
        return "PROMPT"

    def __call__(self, text, images, videos, return_tensors):
        return _FakeInputs(input_ids=torch.zeros((1, 3), dtype=torch.long))

    def batch_decode(self, ids, skip_special_tokens):
        return ["  an answer  "]   # leading/trailing space → must be stripped


class _FakeModel:
    device = torch.device("cpu")

    def __init__(self):
        self.gen_kwargs = None

    def generate(self, **kwargs):
        self.gen_kwargs = kwargs
        return torch.zeros((1, 6), dtype=torch.long)   # 6 tokens, prompt was 3


@pytest.fixture
def fake_qwen(monkeypatch):
    """Inject a stand-in qwen_vl_utils so describe() needs no real package/model."""
    mod = types.ModuleType("qwen_vl_utils")
    mod.process_vision_info = lambda messages: ([], None)
    monkeypatch.setitem(sys.modules, "qwen_vl_utils", mod)


def _wire(client):
    proc, model = _FakeProcessor(), _FakeModel()
    client._processor = proc
    client._model = model
    return proc, model


def test_describe_requires_at_least_one_image(fake_qwen):
    with pytest.raises(ValueError):
        VLMClient(device="cpu").describe("q", images=[])


def test_describe_puts_images_first_then_text_and_strips_answer(fake_qwen):
    c = VLMClient(device="cpu")
    proc, model = _wire(c)

    scene = np.zeros((4, 4, 3), dtype=np.uint8)
    crop = np.ones((2, 2, 3), dtype=np.uint8)
    answer = c.describe("what is it?", images=[scene, crop], max_new_tokens=42)

    assert answer == "an answer"                       # stripped

    content = proc.seen_messages[0]["content"]
    types_in_order = [part["type"] for part in content]
    assert types_in_order == ["image", "image", "text"]  # images, then the query
    assert content[-1]["text"] == "what is it?"
    assert all(isinstance(p["image"], Image.Image) for p in content[:2])
    assert model.gen_kwargs["max_new_tokens"] == 42      # override forwarded


def test_describe_uses_default_max_new_tokens(fake_qwen):
    c = VLMClient(device="cpu", max_new_tokens=99)
    _, model = _wire(c)
    c.describe("q", images=[np.zeros((2, 2, 3), np.uint8)])
    assert model.gen_kwargs["max_new_tokens"] == 99


# --------------------------------------------------------------------------- #
# prompts
# --------------------------------------------------------------------------- #
def test_object_question_wraps_user_text():
    out = prompts.object_question("  Is it moving?  ")
    assert "Is it moving?" in out
    assert out.startswith("You are shown two images")


def test_default_prompts_are_nonempty_strings():
    assert prompts.SCENE_AND_CROP.strip()
    assert prompts.DESCRIBE_SCENE.strip()
