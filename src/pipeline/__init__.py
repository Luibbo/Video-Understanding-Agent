"""Video pipeline: frame extraction and the track-and-describe agent."""

from .frame_extractor import ExtractResult, extract_frames, get_video_fps
from .video_agent import (
    ObjectDescription,
    VideoAgent,
    VideoResult,
    export_overlay_video,
)

__all__ = [
    "extract_frames",
    "get_video_fps",
    "ExtractResult",
    "VideoAgent",
    "VideoResult",
    "ObjectDescription",
    "export_overlay_video",
]
