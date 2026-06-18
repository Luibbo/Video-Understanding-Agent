"""Prompt strings for the vision-language model.

Kept in one place so the pipeline and the UI ask questions the same way.
Each builder returns a plain string; the VLM client pairs it with the images.
"""

from __future__ import annotations

# Asked with two images: [full scene, cropped object]. Mirrors how the
# video agent crops a tracked object and wants it described in context.
#
# The two-image framing is spelled out explicitly and the model is anchored to
# the object *centred in the second image*, because a small VLM otherwise tends
# to describe the whole scene instead of the one object we cropped out.
_GROUNDING = (
    "You are shown two images of the same scene. "
    "Image 1 is the full scene, for context only. "
    "Image 2 is a close-up cropped from that scene and centred on one specific "
    "object. Your task is about that one object — the subject in the centre of "
    "image 2 — not the background and not any other object."
)

SCENE_AND_CROP = (
    f"{_GROUNDING} In a single short sentence, name the object concretely "
    "(for example 'a red coffee mug', not just 'an object') and say what it is "
    "doing. Do not describe the rest of the scene."
)

# Asked with a single image: a whole frame.
DESCRIBE_SCENE = (
    "In one short sentence, describe the main thing happening in this image."
)


def object_question(question: str) -> str:
    """Wrap a free-form user question about the cropped object (second image)."""
    return (
        f"{_GROUNDING} Answer this question about that object, briefly and "
        f"specifically: {question.strip()}"
    )
