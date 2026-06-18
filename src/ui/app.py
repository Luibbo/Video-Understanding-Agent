"""Gradio app for the Video Understanding Agent.

Two tabs:

* **Image** — upload an image, prompt SAM 2 by clicking foreground/background
  points or a box, see the mask + cropped object, and ask the VLM about it.
* **Video** — upload a clip, prompt one or more objects on the first frame,
  track them across the clip, get an overlay video, and optionally have the VLM
  describe each tracked object at an interval.

The SAM 2 predictor and the VLM are built once per session and shared by both
tabs; each underlying model loads lazily on first use.
"""

from __future__ import annotations

import logging
import os
import tempfile
from pathlib import Path
from typing import Optional

import cv2
import gradio as gr
import numpy as np

from ..logging_setup import setup_logging
from ..pipeline import VideoAgent
from ..segmentation import SAM2Predictor, color_for, crop_to_mask, overlay_mask, overlay_masks
from ..vlm import VLMClient, prompts

logger = logging.getLogger(__name__)

MODE_FG = "Foreground point"
MODE_BG = "Background point"
MODE_BOX = "Box (2 clicks)"

# A small colour key shown under each prompting canvas so users know what the
# green / red / yellow markers mean before they click.
LEGEND_IMAGE = (
    "🟢 **Foreground** — part of the object &nbsp;·&nbsp; "
    "🔴 **Background** — not the object &nbsp;·&nbsp; "
    "🟡 **Box** — drag a region (2 clicks)"
)
LEGEND_VIDEO = (
    "🟢 **Foreground** — part of the object &nbsp;·&nbsp; "
    "🔴 **Background** — not the object"
)

# One warm predictor and one warm VLM for the whole session; both models build
# on first use (segmentation on the first prompt, the VLM on the first question).
_predictor: Optional[SAM2Predictor] = None
_vlm: Optional[VLMClient] = None


def get_predictor() -> SAM2Predictor:
    global _predictor
    if _predictor is None:
        _predictor = SAM2Predictor()
    return _predictor


def get_vlm() -> VLMClient:
    global _vlm
    if _vlm is None:
        _vlm = VLMClient()
    return _vlm


def _notify(message: str, *, level: str = "info") -> None:
    """Show a toast, tolerating calls made outside a live Gradio request."""
    try:
        (gr.Warning if level == "warn" else gr.Info)(message)
    except Exception:  # pragma: no cover - depends on Gradio request context
        pass


def _draw_points(disp, points, labels) -> None:
    """Draw foreground (green) / background (red) prompt markers in place."""
    for (x, y), lab in zip(points, labels):
        color = (0, 220, 0) if lab == 1 else (255, 60, 60)
        cv2.circle(disp, (int(x), int(y)), 6, color, -1)
        cv2.circle(disp, (int(x), int(y)), 6, (255, 255, 255), 2)


# =========================================================================== #
# Image tab
# =========================================================================== #
def _render(image, mask, points, labels, box) -> np.ndarray:
    """Original image with the mask overlaid and prompt markers drawn on top."""
    disp = overlay_mask(image, mask, color_for(1)) if mask is not None else image.copy()
    _draw_points(disp, points, labels)
    if box is not None:
        x0, y0, x1, y1 = (int(v) for v in box)
        cv2.rectangle(disp, (x0, y0), (x1, y1), (255, 220, 0), 2)
    return disp


def on_upload(image):
    """Cache the uploaded image and compute its SAM 2 embedding once."""
    if image is None:
        return None, None, None, [], [], [], None, "Upload an image to begin."
    logger.info("UI: image uploaded, shape=%s", getattr(image, "shape", None))
    try:
        get_predictor().set_image(image)
    except Exception as exc:  # model load / embedding failure
        logger.exception("UI: failed to prepare uploaded image")
        _notify(f"Could not prepare the image: {exc}", level="warn")
        return None, None, None, [], [], [], None, f"⚠️ Could not prepare the image: {exc}"
    return image, image, None, [], [], [], None, "Ready — pick a mode and click the image."


def on_select(image, mode, points, labels, box_pts, evt: gr.SelectData):
    """Add a prompt at the clicked location and re-run segmentation."""
    if image is None:
        return None, None, points, labels, box_pts, None, "Upload an image first."

    x, y = int(evt.index[0]), int(evt.index[1])
    logger.info("UI: click at (%d, %d) in mode %r", x, y, mode)
    pred = get_predictor()
    box = None

    try:
        if mode == MODE_BOX:
            box_pts = box_pts + [[x, y]]
            if len(box_pts) < 2:
                disp = _render(image, None, points, labels, None)
                cv2.circle(disp, (x, y), 6, (255, 220, 0), -1)
                return disp, None, points, labels, box_pts, None, "Click the opposite corner."
            (x0, y0), (x1, y1) = box_pts
            box = [min(x0, x1), min(y0, y1), max(x0, x1), max(y0, y1)]
            box_pts, points, labels = [], [], []
            mask = pred.predict_from_box(box)
        else:
            points = points + [[x, y]]
            labels = labels + [1 if mode == MODE_FG else 0]
            box_pts = []
            mask = pred.predict_from_points(points, labels)
    except Exception as exc:  # segmentation failure
        logger.exception("UI: segmentation failed")
        _notify(f"Segmentation failed: {exc}", level="warn")
        disp = _render(image, None, points, labels, None)
        return disp, None, points, labels, box_pts, None, f"⚠️ Segmentation failed: {exc}"

    disp = _render(image, mask, points, labels, box)
    crop = crop_to_mask(image, mask)
    return disp, crop, points, labels, box_pts, crop, f"Mask: {int(mask.sum()):,} px."


def on_clear(image):
    """Drop all prompts; keep the loaded image."""
    return image, None, [], [], [], None, "Cleared — click to start a new prompt."


def on_ask(image, crop, question):
    """Ask the VLM about the segmented object, with the full scene for context."""
    if image is None:
        return "Upload an image first."
    if crop is None:
        return "Segment an object first — then ask about it."

    question = (question or "").strip()
    query = prompts.object_question(question) if question else prompts.SCENE_AND_CROP
    logger.info("UI: ask VLM (custom question=%s)", bool(question))
    try:
        answer = get_vlm().describe(query, images=[image, crop])
    except Exception as exc:  # model load / generation failure (e.g. OOM)
        logger.exception("UI: VLM call failed")
        _notify(f"The VLM could not answer: {exc}", level="warn")
        return f"⚠️ The VLM could not answer: {exc}"
    logger.info("UI: VLM answered (%d chars)", len(answer))
    return answer


# =========================================================================== #
# Video tab
# =========================================================================== #
def _render_video(frame0, vmasks, vprompts) -> np.ndarray:
    """Frame 0 with every prompted object's mask overlaid and its points drawn."""
    disp = overlay_masks(frame0, list(vmasks.items())) if vmasks else frame0.copy()
    for pr in vprompts.values():
        _draw_points(disp, pr["points"], pr["labels"])
    return disp


def on_video_load(video_path, every_n, end_frame):
    """Extract frames, load them into a fresh VideoAgent, and show frame 0."""
    if not video_path:
        return None, None, {}, {}, None, None, None, "Upload a video to begin."

    every_n = max(1, int(every_n))
    end = int(end_frame) if end_frame and end_frame > 0 else None
    frames_dir = Path(tempfile.mkdtemp(prefix="vua_frames_")) / "frames"

    # Reuse the session's warm predictor/VLM so the models build only once.
    try:
        agent = VideoAgent(predictor=get_predictor(), vlm=get_vlm())
        res = agent.prepare(video_path, frames_dir, every_n=every_n, end_frame=end)
        frame0 = agent._frame_rgb(0)
    except Exception as exc:  # extraction / tracker init failure
        logger.exception("UI(video): failed to load video")
        _notify(f"Could not load the video: {exc}", level="warn")
        return None, None, {}, {}, None, None, None, f"⚠️ Could not load the video: {exc}"

    status = (
        f"Loaded {res.count} frames at {res.output_fps:.1f} fps. "
        "Click the first frame to prompt an object, then Track."
    )
    _notify(f"Loaded {res.count} frames — ready to prompt.")
    return agent, frame0, {}, {}, frame0, None, None, status


def on_video_select(agent, frame0, obj_id, mode, vmasks, vprompts, evt: gr.SelectData):
    """Add a point for the current object on frame 0 and re-segment it there."""
    if agent is None or frame0 is None:
        return frame0, vmasks, vprompts, "Load a video first."

    obj_id = int(obj_id)
    x, y = int(evt.index[0]), int(evt.index[1])
    logger.info("UI(video): point (%d, %d) for obj %d, mode %r", x, y, obj_id, mode)

    pr = vprompts.setdefault(obj_id, {"points": [], "labels": []})
    pr["points"].append([x, y])
    pr["labels"].append(1 if mode == MODE_FG else 0)

    try:
        mask = agent.add_points(0, obj_id, pr["points"], pr["labels"])
    except Exception as exc:  # segmentation failure
        logger.exception("UI(video): segmentation failed")
        # Roll back the point we optimistically appended so state stays consistent.
        pr["points"].pop()
        pr["labels"].pop()
        if not pr["points"]:
            vprompts.pop(obj_id, None)
        _notify(f"Segmentation failed: {exc}", level="warn")
        disp = _render_video(frame0, vmasks, vprompts)
        return disp, vmasks, vprompts, f"⚠️ Segmentation failed: {exc}"

    vmasks[obj_id] = mask

    disp = _render_video(frame0, vmasks, vprompts)
    status = f"Object {obj_id}: {int(mask.sum()):,} px on frame 0. {len(vmasks)} object(s) prompted."
    return disp, vmasks, vprompts, status


def on_video_reset(agent, frame0):
    """Clear all object prompts but keep the loaded clip."""
    if agent is not None:
        agent.predictor.reset_video()
    return frame0, {}, {}, "Prompts cleared — click frame 0 to start again."


def on_track(agent, vprompts, describe_every):
    """Propagate the prompts across the clip, export an overlay, and (optionally)
    describe each object every `describe_every` frames.
    """
    if agent is None:
        return None, None, "Load a video first."
    if not vprompts:
        return None, None, "Prompt at least one object on frame 0 first."

    describe_every = int(describe_every)
    logger.info("UI(video): tracking %d object(s), describe_every=%d",
                len(vprompts), describe_every)
    try:
        result = agent.track(describe_every=describe_every)
        out_path = Path(tempfile.mkdtemp(prefix="vua_out_")) / "tracked.mp4"
        agent.export(result, out_path)
    except Exception as exc:  # propagation / export / VLM failure
        logger.exception("UI(video): tracking failed")
        _notify(f"Tracking failed: {exc}", level="warn")
        return None, None, f"⚠️ Tracking failed: {exc}"

    rows = [[d.frame_idx, d.obj_id, d.text] for d in result.descriptions]
    status = (
        f"Tracked {len(result.segments)} frames; "
        f"{len(result.descriptions)} description(s)."
    )
    _notify("Tracking complete.")
    return str(out_path), rows, status


# =========================================================================== #
# layout
# =========================================================================== #
def _build_image_tab() -> None:
    image_state = gr.State(None)   # original RGB image
    points_state = gr.State([])    # list[[x, y]]
    labels_state = gr.State([])    # list[int] (1 fg / 0 bg)
    box_pts_state = gr.State([])   # pending box corner clicks
    crop_state = gr.State(None)    # current cropped object (RGB) for the VLM

    gr.Markdown(
        "### Segment an object, then ask about it\n"
        "**1.** Upload an image &nbsp;·&nbsp; **2.** Pick a prompt mode and click "
        "the object &nbsp;·&nbsp; **3.** Ask the VLM a question (or leave it blank)."
    )

    with gr.Row(equal_height=False):
        with gr.Column(scale=1, min_width=320):
            with gr.Group():
                mode = gr.Radio(
                    [MODE_FG, MODE_BG, MODE_BOX], value=MODE_FG, label="Prompt mode"
                )
                gr.Markdown(LEGEND_IMAGE)
            input_image = gr.Image(
                type="numpy", sources=["upload"], label="Input — click to prompt",
                height=360,
            )
            clear_btn = gr.Button("Clear prompts", variant="secondary")
            status = gr.Markdown("Upload an image to begin.")
        with gr.Column(scale=1, min_width=320):
            with gr.Row():
                output_image = gr.Image(label="Segmentation", interactive=False, height=260)
                crop_image = gr.Image(label="Cropped object", interactive=False, height=260)
            with gr.Group():
                question = gr.Textbox(
                    label="Ask about the object",
                    placeholder="Leave blank for: what is it and what is it doing?",
                )
                ask_btn = gr.Button("Ask VLM", variant="primary")
            gr.Markdown("**Answer**")
            answer = gr.Markdown("*The VLM's answer will appear here.*")

    seg_outputs = [
        output_image, crop_image,
        points_state, labels_state, box_pts_state, crop_state, status,
    ]
    input_image.upload(
        on_upload, inputs=input_image, outputs=[image_state, *seg_outputs]
    )
    input_image.select(
        on_select,
        inputs=[image_state, mode, points_state, labels_state, box_pts_state],
        outputs=seg_outputs,
    )
    clear_btn.click(on_clear, inputs=image_state, outputs=seg_outputs)
    ask_btn.click(on_ask, inputs=[image_state, crop_state, question], outputs=answer)


def _build_video_tab() -> None:
    agent_state = gr.State(None)     # VideoAgent for this clip
    frame0_state = gr.State(None)    # RGB first frame
    vmasks_state = gr.State({})      # obj_id -> mask on frame 0
    vprompts_state = gr.State({})    # obj_id -> {"points": [...], "labels": [...]}

    gr.Markdown(
        "### Track objects through a clip, then describe them\n"
        "**1.** Upload a video and click **Load** &nbsp;·&nbsp; **2.** Click the "
        "first frame to prompt one or more objects &nbsp;·&nbsp; **3.** Click "
        "**Track** to follow them across the clip."
    )

    with gr.Row(equal_height=False):
        with gr.Column(scale=1, min_width=320):
            video_in = gr.Video(sources=["upload"], label="Input video")
            with gr.Accordion("Frame sampling (advanced)", open=False):
                with gr.Row():
                    every_n = gr.Slider(1, 10, value=3, step=1, label="Keep 1 frame in N")
                    end_frame = gr.Number(
                        value=0, precision=0, label="Stop after N src frames (0 = all)"
                    )
            load_btn = gr.Button("Load video", variant="primary")
            with gr.Group():
                vmode = gr.Radio([MODE_FG, MODE_BG], value=MODE_FG, label="Point type")
                obj_id = gr.Number(
                    value=1, precision=0,
                    label="Object id — increase it to prompt a second object",
                )
                gr.Markdown(LEGEND_VIDEO)
            frame0_display = gr.Image(
                label="Frame 0 — click to prompt objects", interactive=False, height=360
            )
            reset_btn = gr.Button("Clear prompts", variant="secondary")
            vstatus = gr.Markdown("Upload a video to begin.")
        with gr.Column(scale=1, min_width=320):
            with gr.Group():
                describe_every = gr.Slider(
                    0, 60, value=0, step=5,
                    label="Describe objects every N frames (0 = tracking only)",
                )
                track_btn = gr.Button("Track", variant="primary")
            out_video = gr.Video(label="Tracked overlay", interactive=False)
            desc_table = gr.Dataframe(
                headers=["Frame", "Object", "Description"],
                datatype=["number", "number", "str"],
                label="VLM descriptions",
                wrap=True,
            )

    load_btn.click(
        on_video_load,
        inputs=[video_in, every_n, end_frame],
        outputs=[
            agent_state, frame0_state, vmasks_state, vprompts_state,
            frame0_display, out_video, desc_table, vstatus,
        ],
    )
    frame0_display.select(
        on_video_select,
        inputs=[agent_state, frame0_state, obj_id, vmode, vmasks_state, vprompts_state],
        outputs=[frame0_display, vmasks_state, vprompts_state, vstatus],
    )
    reset_btn.click(
        on_video_reset,
        inputs=[agent_state, frame0_state],
        outputs=[frame0_display, vmasks_state, vprompts_state, vstatus],
    )
    track_btn.click(
        on_track,
        inputs=[agent_state, vprompts_state, describe_every],
        outputs=[out_video, desc_table, vstatus],
    )


def build_app() -> gr.Blocks:
    with gr.Blocks(title="Video Understanding Agent") as app:
        gr.Markdown(
            "# 🎬 Video Understanding Agent\n"
            "Segment objects with **SAM 2** and describe them with a "
            "**vision-language model**. Models load on first use, so the first "
            "segmentation and the first question take a little longer."
        )
        with gr.Tabs():
            with gr.Tab("🖼️ Image"):
                _build_image_tab()
            with gr.Tab("🎞️ Video"):
                _build_video_tab()
    return app


def launch(**kwargs):
    """Build and launch the Gradio app. Extra kwargs pass through to .launch()."""
    setup_logging()
    logger.info("Launching Video Understanding Agent UI")
    # Keep Gradio's working files in a stable, project-local folder instead of
    # %LOCALAPPDATA%\Temp\gradio (a randomly-named dir that changes every run).
    # On Windows, antivirus on-access scanning can hold a brief exclusive lock on
    # a freshly-uploaded clip exactly when the browser asks for its preview,
    # which surfaces as a PermissionError serving the file and a broken input
    # player. A fixed path can be added to AV exclusions once; see README/notes.
    if not os.environ.get("GRADIO_TEMP_DIR"):
        cache = Path(__file__).resolve().parents[2] / ".gradio_cache"
        cache.mkdir(exist_ok=True)
        os.environ["GRADIO_TEMP_DIR"] = str(cache)
        logger.info("GRADIO_TEMP_DIR set to %s", cache)
    # A soft theme for a cleaner look; queue so long model calls show progress
    # and don't block other users.
    kwargs.setdefault("theme", gr.themes.Soft(primary_hue="indigo"))
    return build_app().queue().launch(**kwargs)
