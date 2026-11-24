"""delete_file — one extra ComfyUI route: delete one file from the input or output folder.

ComfyUI has no delete of its own, so uploaded start images and finished videos pile up
until the disk fills (goodlux, 2026-11-21). This adds exactly one route and no nodes:

    POST /delete_file   {"filename": str, "subfolder": str (optional), "type": "input" | "output"}

The file is addressed the way GET /view and POST /upload/image address it. Answers:

    200  {"deleted": true, "filename", "subfolder", "type"}
    400  body is not JSON, a field is missing, or type is not "input" or "output"
    403  the path leaves the input or output folder (.., an absolute path, a link out of it)
    404  no such file

Nothing else is ever deleted: no folders, no temp files, nothing outside the two folders.
Install: copy this folder into ComfyUI/custom_nodes/ and restart ComfyUI.
"""
import os

from aiohttp import web

import folder_paths
from server import PromptServer

NODE_CLASS_MAPPINGS = {}

_DIRS = {"input": folder_paths.get_input_directory, "output": folder_paths.get_output_directory}


def _err(status: int, message: str) -> web.Response:
    return web.json_response({"deleted": False, "error": message}, status=status)


@PromptServer.instance.routes.post("/delete_file")
async def delete_file(request: web.Request) -> web.Response:
    try:
        body = await request.json()
    except Exception:
        return _err(400, "body must be JSON")
    if not isinstance(body, dict):
        return _err(400, "body must be a JSON object")
    filename, subfolder, kind = body.get("filename"), body.get("subfolder") or "", body.get("type")
    if not isinstance(filename, str) or not filename or not isinstance(subfolder, str):
        return _err(400, "filename (string) is required; subfolder must be a string")
    if kind not in _DIRS:
        return _err(400, 'type must be "input" or "output"')
    if os.path.basename(filename) != filename or filename in (".", ".."):
        return _err(403, "filename must be a bare file name; put folders in subfolder")

    base = os.path.realpath(_DIRS[kind]())
    path = os.path.join(base, subfolder, filename)
    # realpath of the FOLDER, so a link placed inside the folder cannot point the delete elsewhere
    folder = os.path.realpath(os.path.dirname(path))
    if os.path.commonpath([base, folder]) != base:
        return _err(403, f"path is outside the {kind} folder")
    target = os.path.join(folder, filename)
    if os.path.islink(target) or not os.path.isfile(target):
        return _err(404, "no such file")
    os.remove(target)
    return web.json_response({"deleted": True, "filename": filename, "subfolder": subfolder, "type": kind})
