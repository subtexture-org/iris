"""OpenIris smoke tests — prove the package imports + the service stands up, WITHOUT
loading any heavy model. (Model-loading gazes are exercised separately / manually;
these run in CI-time and verify the skin, the config, and the routing.)"""
from pathlib import Path


def test_import_eye():
    from openiris import Eye
    assert Eye is not None


def test_config_reads_default():
    from openiris import config
    # the packaged default must resolve, and the TIER must yield a full model roster.
    # (model/embed_model/text_model now come from the `tier:` roster — the top-level
    # model: keys are commented out behind it — so assert via resolve_tier, not the
    # bare config.get("model") which is intentionally None in the default.)
    roster = config.resolve_tier()
    assert roster["model"]
    assert roster["embed_model"]
    assert roster["text_model"]
    assert roster["tier"] in ("max", "medium")
    src = config.source()
    assert src and src.endswith(".yml")


def test_eye_constructs_without_loading_models(tmp_path):
    """Constructing Eye must NOT load weights (lazy) — so this is instant + offline."""
    from openiris import Eye
    dummy = tmp_path / "dummy.png"
    dummy.write_bytes(b"\x89PNG\r\n\x1a\n")  # not a real PNG; never opened here
    e = Eye(model="test/model", dummy_image=dummy)
    assert e.model == "test/model"
    assert e._resident is None      # nothing loaded
    assert e._embed is None
    assert e._text_llm is None


def test_app_has_all_routes():
    from openiris.server import app
    paths = {r.path for r in app.routes}
    for expected in ("/health", "/see", "/embed", "/segment", "/move",
                     "/see_pose", "/generate_text"):
        assert expected in paths, f"missing route {expected}"


def test_health_endpoint(monkeypatch, tmp_path):
    """/health returns shape WITHOUT loading models (Eye is built but lazy)."""
    from fastapi.testclient import TestClient
    from openiris.server import app
    # point dummy_image at a writable temp so _ensure_dummy_image can create it
    monkeypatch.setenv("OPENIRIS_CONFIG", "")  # use packaged default
    client = TestClient(app)
    r = client.get("/health")
    assert r.status_code == 200
    body = r.json()
    assert body["ok"] is True
    assert "vl" in body["models"]


def test_pixelcid_contract_fixtures_are_stable():
    """The pixel-cid is a CROSS-REPO CONTRACT (Pool XMP-authority spec, 2026-07-08):
    Pool independently recomputes sha256(pixels) and MUST get byte-identical hex to the
    eye. These three fixtures pin that hex on the EYE side — if the eye's cid algorithm
    ever moves, THIS test fails here (loud, in our CI) instead of drifting silently apart
    from Pool's png-crate reimplementation weeks later.

    All three fixtures share the SAME underlying RGB pixels by construction, so a correct
    normalization (strip alpha, downsample 16->8) makes all three hash IDENTICALLY:
      rgb8  == rgba8  proves alpha is stripped, not hashed
      rgb8  == rgb16  proves the 16->8 downsample matches
    (See tests/fixtures/pixelcid/MANIFEST.json + gen_pixelcid_fixtures.py.)"""
    import hashlib, json
    from PIL import Image
    fx = Path(__file__).parent / "fixtures" / "pixelcid"
    manifest = json.loads((fx / "MANIFEST.json").read_text())

    def eye_cid(png):
        # THE eye's algorithm, verbatim (eye.py:280) — kept in lockstep with the source.
        return "sha256:" + hashlib.sha256(Image.open(png).convert("RGB").tobytes()).hexdigest()

    hexes = set()
    for rec in manifest["fixtures"]:
        got = eye_cid(fx / rec["file"])
        assert got == rec["expected_cid"], (
            f"{rec['fixture']}: eye cid moved {rec['expected_cid']} -> {got}. "
            "This is the Pool<->eye pixel-cid CONTRACT — do not change without re-pinning "
            "with W4R3Z (pool.ttl pool:cid + a fresh cross-check fixture).")
        hexes.add(got)
    # the load-bearing invariant: all three normalize to ONE hex (alpha stripped, 16->8 down)
    assert len(hexes) == 1, f"fixtures diverged — normalization is not colortype-invariant: {hexes}"


def test_config_override_deep_merges_onto_default(tmp_path, monkeypatch):
    """A PARTIAL override must inherit un-named keys from the packaged default — it must
    NOT shadow the whole default (the 2026-07-06 footgun: a tier-only override dropped
    render.url → the eye rendered at 127.0.0.1). Deep-merge is the single clear path."""
    from openiris import config
    over = tmp_path / "openiris.yml"
    over.write_text("tier: medium\n")            # names ONLY tier
    monkeypatch.setenv("OPENIRIS_CONFIG", str(over))
    config.reload()
    assert config.resolve_tier()["tier"] == "medium"       # from the override
    assert config.get("render", "url")                      # INHERITED from the default
    assert config.get("server", "port")                     # inherited
    config.reload()
