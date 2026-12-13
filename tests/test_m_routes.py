"""The model process's route table: what it serves and what it no longer serves."""

KEPT = {"/health", "/meminfo", "/warmup", "/see", "/see_embed", "/vl", "/embed",
        "/segment", "/see_pose", "/move", "/aes", "/generate_text", "/compose",
        "/compose2", "/render", "/upscale", "/neoforge/internal/ping",
        "/neoforge/sdapi/v1/sd-models", "/neoforge/sdapi/v1/loras"}
RETIRED = {"/run", "/blink", "/record_regions", "/record_pose"}


def test_route_table():
    from iris.server import app
    paths = {getattr(r, "path", None) for r in app.routes}
    assert KEPT <= paths, f"missing: {sorted(KEPT - paths)}"
    assert not (RETIRED & paths), f"still served: {sorted(RETIRED & paths)}"


def test_the_stamping_helpers_went_with_their_routes():
    from iris import eye
    for name in ("blink", "record_regions", "record_pose"):
        assert not hasattr(eye.Eye, name)
