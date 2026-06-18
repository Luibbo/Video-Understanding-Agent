"""Vision-language model: image+text question answering and prompt strings."""

from . import prompts
from .client import DEFAULT_MODEL_ID, VLMClient

__all__ = [
    "VLMClient",
    "DEFAULT_MODEL_ID",
    "prompts",
]
