"""Tests for the glue logic in src/ui/app.py — the handlers, not Gradio itself.

We avoid building SAM 2 or the VLM: the paths exercised here either short-circuit
before any model is needed (guards, clear) or have the VLM faked out.
"""

import numpy as np

from src.ui import app as ui
from src.vlm import prompts


def _img():
    return np.zeros((8, 8, 3), dtype=np.uint8)


# --------------------------------------------------------------------------- #
# on_ask guards (no model touched)
# --------------------------------------------------------------------------- #
def test_ask_without_image_prompts_for_upload():
    assert ui.on_ask(None, _img(), "q") == "Upload an image first."


def test_ask_without_crop_prompts_to_segment():
    assert "Segment" in ui.on_ask(_img(), None, "q")


# --------------------------------------------------------------------------- #
# on_ask happy path with a faked VLM
# --------------------------------------------------------------------------- #
class _FakeVLM:
    def __init__(self):
        self.query = None
        self.images = None

    def describe(self, query, images):
        self.query = query
        self.images = images
        return "fake answer"


def test_ask_blank_question_uses_default_prompt(monkeypatch):
    fake = _FakeVLM()
    monkeypatch.setattr(ui, "get_vlm", lambda: fake)

    image, crop = _img(), _img()
    out = ui.on_ask(image, crop, "   ")          # whitespace counts as blank

    assert out == "fake answer"
    assert fake.query == prompts.SCENE_AND_CROP
    assert fake.images == [image, crop]          # full scene first, crop second


def test_ask_with_question_wraps_it(monkeypatch):
    fake = _FakeVLM()
    monkeypatch.setattr(ui, "get_vlm", lambda: fake)

    ui.on_ask(_img(), _img(), "Is it moving?")
    assert fake.query == prompts.object_question("Is it moving?")
    assert "Is it moving?" in fake.query


# --------------------------------------------------------------------------- #
# return-shape contracts the Gradio wiring depends on
# --------------------------------------------------------------------------- #
def test_on_clear_returns_seven_outputs_clearing_the_crop():
    image = _img()
    out = ui.on_clear(image)
    assert len(out) == 7                 # matches the clear_btn outputs list
    assert out[0] is image               # image kept
    assert out[5] is None                # crop_state cleared
    assert out[1:5] == (None, [], [], [])


def test_on_upload_none_returns_eight_outputs():
    out = ui.on_upload(None)
    assert len(out) == 8                 # matches the upload outputs list
    assert isinstance(out[-1], str)      # status message


# --------------------------------------------------------------------------- #
# Video tab handlers (fake agent — no SAM 2 / VLM)
# --------------------------------------------------------------------------- #
class _Evt:
    def __init__(self, x, y):
        self.index = (x, y)


class _FakeAgent:
    """Records prompts; returns a fixed mask so on_video_select can render."""

    def __init__(self, size=(10, 10)):
        self.h, self.w = size
        self.added = []
        self.reset_called = False
        self.predictor = self  # reset_video lives on predictor in the real one

    def add_points(self, frame_idx, obj_id, points, labels):
        self.added.append((frame_idx, obj_id, list(points), list(labels)))
        mask = np.zeros((self.h, self.w), dtype=bool)
        mask[:3, :3] = True
        return mask

    def reset_video(self):
        self.reset_called = True


def test_video_select_without_agent_asks_to_load():
    out = ui.on_video_select(None, None, 1, ui.MODE_FG, {}, {}, _Evt(1, 1))
    assert out[-1] == "Load a video first."


def test_video_select_accumulates_points_and_segments():
    agent = _FakeAgent()
    frame0 = np.zeros((10, 10, 3), dtype=np.uint8)
    vmasks, vprompts = {}, {}

    disp, vmasks, vprompts, status = ui.on_video_select(
        agent, frame0, 2, ui.MODE_FG, vmasks, vprompts, _Evt(4, 5)
    )
    # The click was routed to object 2 as a foreground point and segmented.
    assert vprompts[2] == {"points": [[4, 5]], "labels": [1]}
    assert 2 in vmasks
    assert agent.added[-1][:2] == (0, 2)          # frame 0, obj 2
    assert isinstance(disp, np.ndarray)


def test_video_reset_clears_state_and_calls_predictor():
    agent = _FakeAgent()
    frame0 = np.zeros((4, 4, 3), dtype=np.uint8)
    out = ui.on_video_reset(agent, frame0)
    assert agent.reset_called is True
    assert out[1] == {} and out[2] == {}          # masks + prompts cleared


def test_track_guards_without_agent_or_prompts():
    assert ui.on_track(None, {}, 0)[-1] == "Load a video first."
    assert "Prompt at least one object" in ui.on_track(_FakeAgent(), {}, 0)[-1]
