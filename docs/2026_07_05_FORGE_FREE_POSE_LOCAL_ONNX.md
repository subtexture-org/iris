# Forge-Free Pose — a local ONNX pose model (standalone-completeness)

**Status:** DIRECTIONAL (not scheduled). A standalone-seam gap to close someday, NOT a memory-tier concern.
**Date:** 2026-07-05
**Owner:** m3rc (OpenIris)

---

## The gap

Pose is the ONE gaze in OpenIris that is **not standalone.** Every other gaze —
see / embed / segment / generate_text — runs fully on-device (MLX). Pose alone
reaches OUT to the forge: `see_pose` (eye.py ~1553) POSTs the image to the forge's
`/controlnet/detect` (`dw_openpose_full`) over HTTP and gets back the skeleton PNG +
BODY_133 keypoints. **The pose model (DWPose) lives on the forge box (clxbox), not in
the eye.** A squaddie running just OpenIris with no forge reachable gets pose failures;
every other perception still works.

This is a DELIBERATE trade, documented in the code (eye.py ~1542-1552): DWPose is the
quality choice (whole-body BODY_133 incl. hands, which matter for motion work), already
loaded on the render box, zero new install. Eyes-open, not an oversight — but it leaves
one forge dependency in an otherwise-standalone perception stack.

## Why this is NOT a memory-tier concern (the key distinction)

Pose costs **zero** in the eye's Mac footprint. The measured 24.3 GB resident
(memlog `/meminfo`, 2026-07-05) is VL + embed + SAM3 — pose is not in it, because
pose runs on the forge. So shrinking/swapping a pose model does NOT reduce the eye's
RAM, and it does NOT belong in the `tier:` switch (tiers = RAM sizing; pose uses no
local RAM). Wiring a local pose model is a **standalone-completeness** improvement on a
different axis: it removes the one forge dependency, it doesn't save memory.

(Filed 2026-07-05 alongside the tier work precisely to keep the two concerns from
tangling — a pose model does not go in a RAM-sizing feature.)

## The fix (already sketched in the code)

eye.py ~1547-1552 names the path: for forge-free pose, embed one of —
- **RTMPose / RTMW via onnxruntime** — what DWPose is itself built on. In-process,
  CPU-fine, and LIGHT (the ONNX variants are ~10-50 MB, not GB). Best quality-for-size;
  keeps whole-body coverage. RECOMMENDED default.
- **YOLO-pose** — simplest, body-only (no hands). Smallest, but loses the hand keypoints
  that matter for motion work.

No good MLX-native pose model exists today (2026-07-05), hence ONNX/CPU rather than MLX.
Footprint is negligible either way — this is about REMOVING a dependency, not managing RAM.

## Design shape (when pursued)

- A local pose backend selectable by config (e.g. `pose.backend: forge | rtmpose`),
  DEFAULTING to `forge` so nothing changes for the current rig (clxbox has DWPose).
  A no-forge deployment sets `rtmpose` and pose goes fully on-device.
- `see_pose` branches on the backend: `forge` → the current `/controlnet/detect` POST;
  `rtmpose` → load the ONNX model once (lazy, like the MLX loaders) + run in-process.
- Output contract UNCHANGED: both backends must return the same `{skeleton_png_b64,
  keypoints}` shape so `record_pose` + the downstream PoseDetection stamping don't care
  which produced it. Keypoint format normalizes to BODY_25/BODY_133 as today (see
  `_pack_keypoints`).
- Belongs to the standalone/adapter direction — see
  `2026_07_01_ONTOLOGY_FIRST_STANDALONE_RETROFIT.md`. Pose-backend is one more pluggable
  seam: the generic gaze contract stays; the backend (forge vs local ONNX) is swappable.

## Open questions to settle before building

1. Which RTMPose/RTMW ONNX variant matches DWPose's whole-body coverage closely enough
   that stamped keypoints stay comparable (so back-catalog poses don't split by detector)?
2. Does the keypoint numbering match, or does a local model need a remap to keep
   `poseKeypoints` consistent across forge-produced and local-produced Moments? (Cross-
   detector consistency is a real stamping concern — `poseDetector` already records which
   model produced it, so a mismatch is legible, but a remap keeps queries clean.)
3. onnxruntime as a dependency: acceptable weight for the eye's venv, or opt-in extra?

## Not in scope
- Any change to the current forge-borrowed path (it stays the default; clxbox has DWPose).
- Video/temporal pose tracking (that's parked HY-Motion territory, not this).
- Bundling this into the `tier:` switch (explicitly separate — RAM vs forge-independence).
