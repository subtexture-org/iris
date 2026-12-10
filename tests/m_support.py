"""Shared helpers for the model-process tests (tests/test_m_*.py). No model is loaded."""
import contextlib
import os


@contextlib.contextmanager
def iris_config(tmp_path, text: str = ""):
    """Run with `text` as the only override on top of the packaged default, and a fresh
    Eye singleton. Restores both on exit."""
    from iris import config, server
    path = tmp_path / "iris-test.yml"
    path.write_text(text)
    before = os.environ.get("IRIS_CONFIG")
    os.environ["IRIS_CONFIG"] = str(path)
    config.reload()
    saved_eye, server._EYE = server._EYE, None
    try:
        yield
    finally:
        if before is None:
            os.environ.pop("IRIS_CONFIG", None)
        else:
            os.environ["IRIS_CONFIG"] = before
        config.reload()
        server._EYE = saved_eye
