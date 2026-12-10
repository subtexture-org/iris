"""Iris — an opinionated, on-device, MLX-first perception service.

The seeing eye as a standalone package. Words→image-understanding, image→words,
image→vector, image→regions, text→motion, image→pose — each gaze takes
bytes/paths/text and returns generic, application-agnostic data. Built to be called
over HTTP (FastAPI) so any agent can perceive without running a full application.

    from iris import Eye
    eye = Eye(model="mlx-community/Qwen3.5-9B-MLX-8bit", dummy_image=...)
    eye.see(png)            -> {caption, <model>Caption, sceneObjects?}
    eye.embed(png|text)     -> 2048-d numpy vector
    eye.segment(png, prompts) -> [region, ...]
    eye.move(text, frames)  -> {npz, frames_dir, n_frames, seconds}
    eye.see_pose(png)       -> {skeleton_png_b64, keypoints?}
    eye.generate_text(prompt) -> text

Extracted from CoPIA's copia.iris.Iris (Day 66). The CoPIA "art director" half
(conversation→Scene, copia: EXIF writing) stays in CoPIA as a consumer of this eye.
"""
from __future__ import annotations

# The one place the version is written. pyproject.toml reads it from this file
# (tool.hatch.version) and both FastAPI apps import it.
__version__ = "0.3.0"

from .eye import Eye  # noqa: E402

__all__ = ["Eye", "__version__"]
