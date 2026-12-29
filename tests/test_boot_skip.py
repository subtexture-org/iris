"""local_models_skip leaves the named models out of the boot load."""


def test_boot_load_skips_listed_models(monkeypatch):
    from iris import config, server
    loaded = []

    class FakeEye:
        def __getattr__(self, name):
            return lambda: loaded.append(name)

    real_get = config.get
    monkeypatch.setattr(config, "get", lambda *k, default=None: (
        ["vl", "text"] if k == ("local_models_skip",) else
        True if k == ("local_models_load_at_boot",) else real_get(*k, default=default)))
    monkeypatch.setattr(server, "eye", lambda: FakeEye())
    import iris.memlog as memlog
    monkeypatch.setattr(memlog, "start_sampler", lambda: None)
    import iris.neoforge_proxy as nf
    monkeypatch.setattr(nf, "refresh_recipes", lambda force=False: None)
    server._boot_load_models()
    assert loaded == ["_load_embed", "_load_sam3"]


def test_door_does_not_count_skipped_models_as_down(monkeypatch):
    from iris import config, door
    real_get = config.get
    monkeypatch.setattr(config, "get", lambda *k, default=None: (
        ["vl", "text"] if k == ("local_models_skip",) else real_get(*k, default=default)))
    monkeypatch.setattr(door, "_load_at_boot", lambda: True)
    ready = {"vl": False, "embed": True, "sam3": True, "text": False}
    assert "models" not in door._down(True, ready, {})
    assert "models" in door._down(True, dict(ready, embed=False), {})
