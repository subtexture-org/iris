"""The door's port and Arke's address follow `[ports]` in the stack-wide config.toml
unless Iris's own config sets them."""
from pathlib import Path

import pytest


@pytest.fixture
def rig(tmp_path, monkeypatch):
    from iris import config, paths

    def build(stack: str | None, override: str = "{}\n"):
        g = paths.global_config_file()
        g.parent.mkdir(parents=True, exist_ok=True)
        if stack is None:
            g.unlink(missing_ok=True)
        else:
            g.write_text(stack)
        p = tmp_path / "iris.yml"
        p.write_text(override)
        monkeypatch.setenv("IRIS_CONFIG", str(p))
        config.reload()
        return config

    yield build
    paths.global_config_file().unlink(missing_ok=True)
    monkeypatch.undo()
    config.reload()


def test_packaged_defaults_without_a_stack_file(rig):
    c = rig(None)
    assert c.get("server", "port") == 7406
    assert c.get("render", "url") == "http://127.0.0.1:7407/forge-neo"
    assert c.get("mlx", "port") == 7500


def test_stack_ports_set_the_door_port_and_the_arke_address(rig):
    c = rig("[ports]\niris = 7416\narke = 7417\n")
    assert c.get("server", "port") == 7416
    assert c.get("render", "url") == "http://127.0.0.1:7417/forge-neo"


def test_the_iris_override_wins_over_the_stack_file(rig):
    c = rig("[ports]\niris = 7416\narke = 7417\n",
            "server:\n  port: 9001\nrender:\n  url: http://10.0.0.5:9002/forge-neo\n")
    assert c.get("server", "port") == 9001
    assert c.get("render", "url") == "http://10.0.0.5:9002/forge-neo"


def test_an_unreadable_stack_file_leaves_the_defaults(rig, capsys):
    c = rig("[ports\n")
    assert c.get("server", "port") == 7406
    assert "cannot read [ports]" in capsys.readouterr().err
