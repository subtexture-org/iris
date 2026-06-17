"""OpenIris — the seeing eye, as a standalone class.

Extracted from CoPIA's `copia.iris.Iris` (Day 66). This is the ENGINE layer: the
model lifecycles + the raw gazes that take bytes/paths/text and return generic,
application-agnostic data (captions, vectors, regions, skeleton frames, poses).

What it does NOT contain — by design, the CoPIA "art director" half stays in CoPIA:
  - watch/read  (conversation → 15-element copia Scene + chevron precedence)
  - blink/stamp (writing copia: EXIF fields)
  - the qwen_scene taxonomy + transcript reading
Those are application logic. OpenIris answers "what is in this image / move this
text / where is this pose" generically; the consumer decides what to DO with it.

Config-driven (no env vars), via OpenIris's OWN config (openiris.config), NOT
copia.config.json. The two paths it needs — the HY-Motion spike root and the forge
render url — read from there.

BACKEND POLICY: mlx-FIRST, on-device, Apple-Silicon-opinionated. Qwen3-VL-8B
(mlx-vlm) drives see/watch-class captioning; embed is Qwen3-VL-Embedding-2B (the
embedding-head sibling); SAM3 (mlx) grounds segment; HY-Motion (own venv,
subprocess) drives move; plain Qwen3-8B (mlx_lm) drives generate_text.

The four gazes are the *seeing*. In CoPIA there was a fifth verb (blink) that
*recorded* — that lives in the consumer now, because recording is application-shaped.
"""
from __future__ import annotations

import re as _re
import subprocess
import sys
from pathlib import Path

from . import config


def _is_degenerate(text: str) -> bool:
    """True if a VL output is collapsed garbage, not a real description. The
    resident model occasionally slides into a degenerate state and emits
    repeated-char spew ("!!!!!!!!", "........", "aaaaaa") — NON-empty, so a plain
    truthiness check lets it through and stamps junk. Heuristic: starts with 6+ of
    the same char, or the whole string has <=2 distinct non-space characters."""
    if not text:
        return False  # empty is handled separately (not "degenerate")
    s = text.strip()
    if _re.match(r"^(.)\1{5,}", s):           # 6+ leading identical chars
        return True
    compact = s.replace(" ", "")
    if compact and len(set(compact)) <= 2:    # whole thing is ~1-2 chars
        return True
    return False


# Map a model name → its model-keyed caption field. The model is encoded IN the
# field name so a re-caption by a different model writes its OWN keyed field and
# never overwrites. Generic here (no copia ontology assumption) — the consumer maps
# these to whatever ontology it likes.
_MODEL_CAPTION_FIELD = {
    "Qwen3-VL-8B": "qwenvl8bCaption",
    "Qwen3-VL-8B-Instruct-8bit": "qwenvl8bCaption",
    "Qwen3-VL-8B-Instruct": "qwenvl8bCaption",
}


def _caption_fields(seen: str, model: str) -> dict:
    """The honest-mirror caption as generic fields: `caption` (canonical
    current-best, the embedding source) AND a model-keyed raw field. Unknown models
    fall back to a sanitized slug so a model swap can't silently drop the keyed copy."""
    short = model.split("/")[-1]
    keyed = _MODEL_CAPTION_FIELD.get(short)
    if keyed is None:
        slug = _re.sub(r"[^a-z0-9]", "", short.lower()) or "vl"
        keyed = f"{slug}Caption"
    return {"caption": seen, keyed: seen}


class Eye:
    """OpenIris's perception engine — the seeing eye.

    Owns the model lifecycles in ONE place (mlx_vlm state-creep guard included).
    The gazes: see / embed / segment / move / see_pose / generate_text.

    Parameters mirror the original Iris constructor so the CoPIA art-director (which
    will call this over HTTP) sees no behavior change.

    Parameters
    ----------
    model : str           the mlx-vlm model id (Qwen3-VL-8B-Instruct-8bit)
    dummy_image : Path    1x1 placeholder for text-continuation use of the VL model
    reload_every : int    state-creep guard (mlx_vlm goes empty after ~50 calls); 0 disables
    timeout : int         per-call subprocess timeout (seconds)
    embed_model : str     the resident embedding model (Qwen3-VL-Embedding-2B-8bit)
    text_model : str      the plain-text LLM (Qwen3-8B-8bit) for generate_text
    """

    def __init__(self, model: str, dummy_image: Path,
                 reload_every: int = 40, timeout: int = 180,
                 embed_model: str = "mlx-community/Qwen3-VL-Embedding-2B-8bit",
                 text_model: str = "mlx-community/Qwen3-8B-8bit"):
        self.model = model
        self.dummy_image = Path(dummy_image)
        self.reload_every = reload_every
        self.timeout = timeout
        self._call_count = 0  # since last (re)load — drives the state-creep guard
        self.embed_model = embed_model
        self._embed = None        # (model, processor) tuple once loaded
        self._embed_dim = None    # cached output dimensionality
        self._sam3 = None         # the built SAM3 image model once loaded
        self._spike_root_cached = None  # resolved hy-motion-spike/HY-Motion-1.0 path
        self.text_model = text_model
        self._text_llm = None     # (model, tokenizer) tuple once loaded

    # ── lifecycle ────────────────────────────────────────────────────────────
    def reload(self) -> None:
        """Reset the state-creep counter. (Subprocess gazes get a clean process each
        call; resident gazes drop+reload weights in their own guard.)"""
        self._call_count = 0

    def _maybe_reload(self) -> None:
        if self.reload_every and self._call_count >= self.reload_every:
            print(f"  openiris: state-creep guard — reloading VL "
                  f"after {self._call_count} calls", file=sys.stderr)
            self.reload()

    # ── RESIDENT VL (fast-path: load once, loop in-process) ───────────────────
    _resident = None  # (model, processor) once loaded
    _see_template = None

    def _load_vl(self):
        if self._resident is None:
            from mlx_vlm import load as _vl_load  # lazy: heavy import
            print(f"  openiris: loading RESIDENT VL {self.model} ...", file=sys.stderr)
            self._resident = _vl_load(self.model)
        return self._resident

    def _reload_resident(self):
        """Drop + reload the resident weights to clear in-process state-creep."""
        print(f"  openiris: state-creep guard — reloading RESIDENT VL "
              f"after {self._call_count} calls", file=sys.stderr)
        self._resident = None
        self._call_count = 0
        return self._load_vl()

    # ── the describe prompt (literal, anti-flattery) ──────────────────────────
    _SEE_PROMPT = (
        "Describe ONLY what you actually see in this image — do not guess intent "
        "or backstory. In 2-3 sentences cover: framing, camera angle, lighting, "
        "who/what is depicted, posture, expression, attire, location, mood, and "
        "especially the MEDIUM (photo / oil / charcoal / 3D-render) and visual "
        "STYLE. Be literal. If the figure looks hunched, sad, or distorted, SAY SO."
        "\n\nThen, on a final line by itself, output:\n"
        "OBJECTS: <comma-separated list of ONLY the distinct, physically-"
        "segmentable things visible — concrete nouns a segmentation model could "
        "outline (person, hand, eye, hair, harp, rock, doorway, sky). EXCLUDE "
        "abstract/style words like lighting, mood, medium, composition, style.>"
    )

    @staticmethod
    def _strip_footer(text: str) -> str:
        """Strip mlx_vlm's trailing stats footer ('==========\\nPrompt: ...') if
        present. (In CoPIA this lived in qwen_scene.strip_qwen_footer; inlined here
        to keep OpenIris self-contained.)"""
        if not text:
            return text
        # mlx_vlm prints a line of '=' then stats; cut at the first such divider.
        m = _re.search(r"\n={3,}\n", text)
        return text[:m.start()] if m else text

    @staticmethod
    def _split_seen_and_objects(raw: str) -> tuple[str, list]:
        """Split the see() response into (description, objects). The description is
        everything before the final 'OBJECTS:' line; objects is the comma-split
        tail. If no OBJECTS: line, returns (raw, []) — caption path never breaks."""
        m = _re.search(r"(?im)^\s*OBJECTS:\s*(.+?)\s*$", raw)
        if not m:
            return raw.strip(), []
        desc = raw[:m.start()].strip()
        objs = [o.strip().lower() for o in m.group(1).split(",")]
        seen_set, objects = set(), []
        for o in objs:
            o = _re.sub(r"[^a-z0-9 \-]", "", o).strip()
            if o and o not in seen_set and len(o) <= 40:
                seen_set.add(o)
                objects.append(o)
        return desc, objects

    # ── gaze: SEE (image → honest caption + segmentable objects) ──────────────
    def see(self, image_path: Path | str, max_tokens: int = 320) -> dict:
        """A Qwen-VL pass describing what is ACTUALLY in the image — the honest
        mirror. ONE pass yields TWO things: the anti-flattery DESCRIPTION (the
        embedding source) AND a clean list of segmentable OBJECTS (the segment()
        query list). Subprocess-per-call (clean process, immune to state-creep).

        Returns {"caption": <desc>, "<model>Caption": <desc>, "sceneObjects": [..]}
        (sceneObjects omitted if none parsed); {} on timeout / nonzero exit.
        """
        image_path = Path(image_path)
        if not image_path.exists():
            print(f"openiris.see: no such image {image_path}", file=sys.stderr)
            return {}
        self._maybe_reload()
        cmd = [
            "mlx_vlm.generate",
            "--model", self.model,
            "--image", str(image_path),
            "--prompt", self._SEE_PROMPT,
            "--max-tokens", str(max_tokens),
            "--temperature", "0.3",       # faithful, not inventive
            "--skip-special-tokens",
        ]
        try:
            result = subprocess.run(
                cmd, capture_output=True, text=True, timeout=self.timeout)
        except subprocess.TimeoutExpired:
            print("openiris.see: pass timed out", file=sys.stderr)
            return {}
        finally:
            self._call_count += 1
        if result.returncode != 0:
            print(f"openiris.see: qwen failed:\n{result.stderr[-500:]}",
                  file=sys.stderr)
            return {}
        raw = self._strip_footer(result.stdout).strip()
        if not raw:
            return {}
        seen, objects = self._split_seen_and_objects(raw)
        if _is_degenerate(seen):
            print(f"openiris.see: DEGENERATE output: {seen[:30]!r}", file=sys.stderr)
            return {}
        fields = _caption_fields(seen, self.model)
        if objects:
            fields["sceneObjects"] = objects
        return fields

    def see_resident(self, image_path: "Path | str", max_tokens: int = 320) -> dict:
        """Resident-model twin of see() — same output, but the model stays loaded
        between calls (the backfill / high-volume fast-path). In-process state-creep
        guard drops+reloads weights every reload_every calls; degenerate output
        forces a reload (the model is in a bad state, not just this image)."""
        image_path = Path(image_path)
        if not image_path.exists():
            print(f"openiris.see_resident: no such image {image_path}", file=sys.stderr)
            return {}
        if self.reload_every and self._call_count >= self.reload_every:
            self._reload_resident()
        model, processor = self._load_vl()
        if self._see_template is None:
            from mlx_vlm.prompt_utils import apply_chat_template
            self._see_template = apply_chat_template(
                processor, model.config, self._SEE_PROMPT, num_images=1)
        try:
            from mlx_vlm import generate as _vl_generate
            r = _vl_generate(model, processor, prompt=self._see_template,
                             image=str(image_path), max_tokens=max_tokens,
                             temperature=0.3, verbose=False)
            raw = (r.text if hasattr(r, "text") else str(r))
            raw = self._strip_footer(raw).strip()
        except Exception as e:
            print(f"openiris.see_resident: qwen failed ({type(e).__name__}: "
                  f"{str(e)[:160]})", file=sys.stderr)
            return {}
        finally:
            self._call_count += 1
        seen, objects = self._split_seen_and_objects(raw)
        if _is_degenerate(seen):
            print(f"openiris.see_resident: DEGENERATE (reloading VL): {seen[:30]!r}",
                  file=sys.stderr)
            self._reload_resident()
            return {}
        if not seen:
            return {}
        fields = _caption_fields(seen, self.model)
        if objects:
            fields["sceneObjects"] = objects
        return fields

    # ── gaze: EMBED (image|text → recall vector) ──────────────────────────────
    def _load_embed(self):
        if self._embed is None:
            from mlx_embeddings.utils import load  # lazy: heavy import
            print(f"  openiris: loading embed model {self.embed_model} ...",
                  file=sys.stderr)
            self._embed = load(self.embed_model)
        return self._embed

    def embed(self, item):
        """A retrieval-trained MULTIMODAL embedding — image<->text shared space.
        Model: Qwen3-VL-Embedding-2B-8bit (the embedding-head sibling of the see
        eye). Returns a 1-D, L2-normalized float32 numpy vector (2048-d for this
        model; unit-norm → cosine == dot product).

        `item` : a path (image suffix → {"image": path}; else {"text": s}), or the
        dict form explicitly. Uses the canonical `model.embed([{...}], processor)`.
        """
        import numpy as np
        if isinstance(item, (str, Path)):
            item = {"image": str(item)} if Path(str(item)).suffix.lower() in {
                ".png", ".jpg", ".jpeg", ".webp"} else {"text": str(item)}
        model, processor = self._load_embed()
        out = model.embed([item], processor)
        vec = np.asarray(out, dtype=np.float32).ravel()
        if self._embed_dim is None:
            self._embed_dim = int(vec.shape[0])
        return vec

    # ── gaze: SEGMENT (image + prompts → grounded regions) ────────────────────
    def _load_sam3(self):
        if self._sam3 is None:
            from sam3.model_builder import build_sam3_image_model  # lazy: heavy
            ckpt = getattr(self, "sam3_checkpoint", None)
            print(f"  openiris: loading SAM3 model ({ckpt or 'hub-default'}) ...",
                  file=sys.stderr)
            self._sam3 = build_sam3_image_model(checkpoint_path=ckpt)
        return self._sam3

    @staticmethod
    def _mask_to_polygon(mask_bool, target_verts: int = 16):
        """A SAM3 bool mask (H,W) → a COARSE polygon vertex string 'x0,y0;x1,y1;…'
        (largest external contour, Douglas-Peucker simplified to ~target_verts).
        Returns (poly_str, n_verts) or (None, 0) if the mask is empty."""
        import numpy as np
        import cv2
        m = (np.asarray(mask_bool).astype(np.uint8)) * 255
        contours, _ = cv2.findContours(m, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        if not contours:
            return None, 0
        c = max(contours, key=cv2.contourArea)
        peri = cv2.arcLength(c, True)
        lo, hi, best = 0.001, 0.08, c
        for _ in range(12):
            mid = (lo + hi) / 2
            approx = cv2.approxPolyDP(c, mid * peri, True)
            if len(approx) > target_verts:
                lo = mid
            else:
                hi = mid
                best = approx
        pts = best.reshape(-1, 2)
        return ";".join(f"{int(x)},{int(y)}" for x, y in pts), len(pts)

    def segment(self, image_path, prompts, *, confidence: float = 0.4,
                polygon_verts: int = 16, with_mask: bool = False) -> list:
        """Bind named entities to WHERE they live in the pixels. SAM3 is
        text-promptable, so each prompt is grounded → regions natively. Returns
        plain region dicts; never touches a graph or ontology — the consumer decides
        what the regions mean.

        Returns list[dict], one per detected instance:
            {prompt, score, bbox:[x0,y0,x1,y1], area, polygon:"x,y;…", verts,
             [mask: np.bool array if with_mask]}.  Empty list on failure.
        """
        import numpy as np
        from PIL import Image as _Image
        if isinstance(prompts, str):
            prompts = [prompts]
        try:
            from sam3.model.sam3_image_processor import Sam3Processor  # lazy
            model = self._load_sam3()
            image = _Image.open(str(image_path)).convert("RGB")
            proc = Sam3Processor(model, confidence_threshold=confidence)
            state = proc.set_image(image)
        except Exception as e:
            print(f"openiris.segment: setup failed ({type(e).__name__}: "
                  f"{str(e)[:160]})", file=sys.stderr)
            return []

        regions: list = []
        for prompt in prompts:
            try:
                proc.reset_all_prompts(state)
                state = proc.set_text_prompt(state=state, prompt=prompt)
                masks = np.array(state["masks"])    # (N,1,H,W) bool
                boxes = np.array(state["boxes"])     # (N,4)
                scores = np.array(state["scores"])   # (N,)
            except Exception as e:
                print(f"openiris.segment: prompt {prompt!r} failed "
                      f"({type(e).__name__}: {str(e)[:120]})", file=sys.stderr)
                continue
            for i in range(len(masks)):
                m = masks[i, 0]
                poly, nv = self._mask_to_polygon(m, target_verts=polygon_verts)
                x0, y0, x1, y1 = (float(v) for v in boxes[i])
                reg = {
                    "prompt": prompt,
                    "score": round(float(scores[i]), 4),
                    "bbox": [round(x0), round(y0), round(x1), round(y1)],
                    "area": int(m.sum()),
                    "polygon": poly,
                    "verts": nv,
                }
                if with_mask:
                    reg["mask"] = m
                regions.append(reg)
        return regions

    # ── gaze: MOVE (text → OpenPose skeleton frames) ──────────────────────────
    # HY-Motion pins torch-2.5/py3.12 with its own venv; this package is mlx-first.
    # Cannot co-import, so we drive the DiT via SUBPROCESS into the spike venv. The
    # spike root is config-resolved (openiris.config: paths.hy_motion_spike).
    def _spike_root(self) -> Path:
        if self._spike_root_cached is None:
            root = config.get("paths", "hy_motion_spike")
            if root:
                p = Path(str(root)).expanduser()
            else:
                p = Path("~/repos/repolex-ai/hy-motion-spike/HY-Motion-1.0").expanduser()
            if not (p / "local_infer.py").exists():
                raise FileNotFoundError(
                    f"openiris.move: HY-Motion spike not found at {p}. Set "
                    f"paths.hy_motion_spike in openiris config (point at the "
                    f"HY-Motion-1.0 dir with local_infer.py + .venv + ckpts/).")
            if not (p / ".venv" / "bin" / "python").exists():
                raise FileNotFoundError(
                    f"openiris.move: spike venv missing at {p}/.venv — the DiT needs "
                    f"its own torch-2.5/py3.12 env (see the spike doc's run recipe).")
            self._spike_root_cached = p
        return self._spike_root_cached

    def generate_motion(self, text: str, frames: int = 60, *,
                        rewrite_host: str | None = None,
                        out_dir: "Path | str | None" = None,
                        seed: int = 1) -> Path:
        """TEXT → MOTION (.npz). Runs HY-Motion-1.0-Lite in its own venv; returns
        the SMPL-H .npz path. `frames` @30fps (60=2s, 360=12s, ceiling 540=18s,
        clamped). `rewrite_host` None → --disable_rewrite (proven direct path).
        Raises on failure (motion is explicit, asked-for work — no silent empty)."""
        import json
        import os
        import tempfile
        if frames > 540:
            print(f"  openiris.move: {frames}f exceeds the 540 quality ceiling — "
                  f"clamping to 540 (18s).", file=sys.stderr)
            frames = 540
        root = self._spike_root()
        py = str(root / ".venv" / "bin" / "python")
        out = Path(out_dir) if out_dir else Path(tempfile.mkdtemp(
            prefix="motion_", dir=str(root / "motion_out")))
        out.mkdir(parents=True, exist_ok=True)
        in_dir = out / "in"
        in_dir.mkdir(exist_ok=True)
        prompt = f"{text}#{int(frames)}#001"
        (in_dir / "clip.json").write_text(json.dumps({"clip": [prompt]}))
        cmd = [py, "local_infer.py",
               "--model_path", "ckpts/tencent/HY-Motion-1.0-Lite",
               "--input_text_dir", str(in_dir), "--output_dir", str(out),
               "--num_seeds", "1", "--disable_duration_est"]
        if rewrite_host:
            cmd += ["--prompt_engineering_host", rewrite_host]
        else:
            cmd += ["--disable_rewrite"]
        env = {"HF_HUB_DISABLE_XET": "1", "USE_HF_MODELS": "1",
               "HY_MOTION_DEVICE": "cpu"}
        print(f"  openiris.move: generating {frames}f motion "
              f"({frames/30:.1f}s): {text[:60]!r}", file=sys.stderr)
        r = subprocess.run(cmd, cwd=str(root), capture_output=True, text=True,
                           env={**os.environ, **env})
        npz = out / "clip" / "00000001_000.npz"
        if r.returncode != 0 or not npz.exists():
            raise RuntimeError(
                f"openiris.move: HY-Motion failed (rc={r.returncode}); npz "
                f"{'missing' if not npz.exists() else 'present'}. "
                f"stderr tail: {r.stderr[-400:]}")
        return npz

    def npz_to_openpose(self, npz_path: "Path | str", out_dir: "Path | str", *,
                        fps: int = 30, size: int = 512, json_out: bool = True,
                        preview: bool = True) -> Path:
        """MOTION (.npz) → OpenPose BODY_25 frames. Runs the spike's
        npz_to_openpose.py in the spike venv. Returns the frames dir
        (frame_NNNN.png + _keypoints.json + preview.png). Raises on failure."""
        root = self._spike_root()
        py = str(root / ".venv" / "bin" / "python")
        script = str(root.parent / "npz_to_openpose.py")
        out_dir = Path(out_dir)
        cmd = [py, script, str(npz_path), str(out_dir),
               "--fps", str(fps), "--size", str(size)]
        if json_out:
            cmd.append("--json")
        if preview:
            cmd.append("--preview")
        r = subprocess.run(cmd, cwd=str(root), capture_output=True, text=True)
        n_frames = len(list(out_dir.glob("frame_*.png"))) if out_dir.exists() else 0
        if r.returncode != 0 or n_frames == 0:
            raise RuntimeError(
                f"openiris.move: npz_to_openpose failed (rc={r.returncode}, "
                f"{n_frames} frames). stderr tail: {r.stderr[-400:]}")
        print(f"  openiris.move: {n_frames} OpenPose frames -> {out_dir}",
              file=sys.stderr)
        return out_dir

    def move(self, text: str, frames: int = 60, out_dir: "Path | str | None" = None,
             **kw) -> dict:
        """TEXT → OpenPose skeleton frames in one call (generate_motion +
        npz_to_openpose). Returns {npz, frames_dir, n_frames, seconds}. The skeleton
        frames ARE the deliverable. Raises on failure."""
        import tempfile
        out = Path(out_dir) if out_dir else Path(tempfile.mkdtemp(prefix="move_"))
        out.mkdir(parents=True, exist_ok=True)
        npz = self.generate_motion(text, frames, out_dir=out / "motion", **kw)
        frames_dir = self.npz_to_openpose(npz, out / "openpose")
        n = len(list(frames_dir.glob("frame_*.png")))
        return {"npz": str(npz), "frames_dir": str(frames_dir),
                "n_frames": n, "seconds": round(n / 30, 2)}

    # ── text LLM (plain MLX Qwen3-8B) ─────────────────────────────────────────
    def _load_text_llm(self):
        if self._text_llm is None:
            from mlx_lm import load as _lm_load  # lazy: heavy import
            print(f"  openiris: loading TEXT LLM {self.text_model} ...", file=sys.stderr)
            self._text_llm = _lm_load(self.text_model)
        return self._text_llm

    def generate_text(self, prompt: str, *, max_tokens: int = 256,
                      no_think: bool = True) -> str:
        """Plain text generation via the resident Qwen3-8B. (Qwen3 is a thinking
        model — no_think prepends /no_think so it doesn't spend the budget in
        <think> and return empty.)"""
        from mlx_lm import generate as _lm_generate
        model, tok = self._load_text_llm()
        text = ("/no_think\n" + prompt) if no_think else prompt
        return _lm_generate(model, tok, prompt=text, max_tokens=max_tokens,
                            verbose=False)

    def text_hidden_states(self, text: str):
        """STUB — the 4096-d last-layer hidden states (the conditioning HY-Motion's
        DiT + FLUX.2's TE consume). Plain Qwen3-8B == base encoder; the VL tower
        MUTES motion, so this MUST be the plain text model. Wire model.model(ids)
        → hidden_states[-1] crop when built out."""
        raise NotImplementedError(
            "openiris.text_hidden_states — motion/TE encoder job; loader is ready "
            "(_load_text_llm), wire the model.model(ids)->hidden_states[-1] crop "
            "when built out.")

    # ── gaze: SEE_POSE (image → OpenPose skeleton + BODY_25 keypoints) ─────────
    #
    # KNOWN COUPLING (decided Day 66, eyes-open): unlike the other gazes, see_pose
    # does NOT run a model in-process — it BORROWS forge's DWPose (dw_openpose_full)
    # over HTTP. DWPose is the quality choice (whole-body BODY_133 incl. hands, which
    # matter for motion work), already loaded on the render box, zero new install. The
    # cost: OpenIris's pose gaze depends on a forge server being up — so it is NOT
    # fully standalone for pose yet. When forge-free pose is needed, embed RTMPose/RTMW
    # via onnxruntime (what DWPose is built on; in-process, CPU-fine) or YOLO-pose
    # (simplest, body-only). No good MLX-native pose model exists today. This is a
    # deliberate trade, not an oversight.
    def see_pose(self, image_path: "Path | str", *,
                 detector: str = "dw_openpose_full", res: int = 512,
                 with_keypoints: bool = True, render_url: str | None = None) -> dict:
        """The EXTRACTIVE twin of move(): read the POSE out of an existing image via
        one POST to the forge sdapi /controlnet/detect (dw_openpose_full — already
        loaded on the box). Returns {skeleton_png_b64, keypoints?}; {} on failure.
        'Summon don't store' — pose is reconstructable in ~1s. render_url None →
        openiris config render.url. NOTE: depends on forge (see the coupling note
        above) — the one gaze that isn't standalone yet."""
        import base64
        import json
        import urllib.request
        image_path = Path(image_path)
        if not image_path.exists():
            print(f"openiris.see_pose: no such image {image_path}", file=sys.stderr)
            return {}
        if render_url is None:
            render_url = config.get("render", "url") or "http://127.0.0.1:7860"
        img_b64 = base64.b64encode(image_path.read_bytes()).decode("ascii")
        payload = {"controlnet_module": detector,
                   "controlnet_input_images": [img_b64],
                   "controlnet_processor_res": res}
        try:
            req = urllib.request.Request(
                f"{render_url.rstrip('/')}/controlnet/detect",
                data=json.dumps(payload).encode(),
                headers={"Content-Type": "application/json"})
            with urllib.request.urlopen(req, timeout=self.timeout) as r:
                out = json.loads(r.read())
        except Exception as e:
            print(f"openiris.see_pose: detect failed ({type(e).__name__}: "
                  f"{str(e)[:160]})", file=sys.stderr)
            return {}
        result = {}
        imgs = out.get("images") or []
        if imgs:
            result["skeleton_png_b64"] = imgs[0]
        if with_keypoints and out.get("poses"):
            result["keypoints"] = out["poses"]
        return result
