"""`iris config show` and `iris config check`: what is in effect, which file set it,
and what is wrong with it. Both read files only."""
import json

import pytest

from m_support import iris_config


@pytest.fixture(autouse=True)
def _alone(tmp_path, monkeypatch):
    """No stack file, no stored control values, no credentials from this machine."""
    monkeypatch.setenv("SUBTEXTURE_CONFIG_DIR", str(tmp_path / "cfg"))
    monkeypatch.setenv("SUBTEXTURE_STATE_DIR", str(tmp_path / "state"))
    for name in ("PERCEPT_API_AUTH", "VLM_API_AUTH", "PHALA_API_KEY"):
        monkeypatch.delenv(name, raising=False)


def _problems(tmp_path, text):
    from iris import configcheck
    with iris_config(tmp_path, text):
        return configcheck.check()


def test_the_packaged_defaults_alone_have_no_problems(tmp_path):
    assert _problems(tmp_path, "") == []


def test_show_names_the_files_and_which_keys_the_own_file_set(tmp_path):
    from iris import configcheck
    with iris_config(tmp_path, "tier: small\nface:\n  enabled: true\n  url: http://127.0.0.1:9\n"):
        doc = configcheck.show()
    assert doc["files"]["own"].endswith("iris-test.yml") and doc["files"]["default"].endswith(".yml")
    assert doc["values"]["tier"] == "small" and doc["values"]["face.url"] == "http://127.0.0.1:9"
    assert doc["setBy"] == {"face.enabled": "own file", "face.url": "own file", "tier": "own file"}
    assert not any(k.startswith("__") for k in doc["values"])


def test_a_misspelled_key_is_a_warning(tmp_path):
    found = _problems(tmp_path, "rendr:\n  url: http://127.0.0.1:1\n")
    assert [(p["level"], p["key"]) for p in found] == [("warning", "rendr.url")]
    assert "spelling" in found[0]["text"]


def test_a_value_of_the_wrong_kind_is_an_error(tmp_path):
    found = _problems(tmp_path, "face:\n  timeout_s: soon\n")
    assert [(p["level"], p["key"]) for p in found] == [("error", "face.timeout_s")]
    assert "number" in found[0]["text"]


def test_a_scalar_where_a_section_belongs_is_an_error(tmp_path):
    found = _problems(tmp_path, "render: http://127.0.0.1:1\n")
    assert [(p["level"], p["key"]) for p in found] == [("error", "render")]


def test_an_enabled_relay_with_no_address_is_an_error(tmp_path):
    found = _problems(tmp_path, "gliner:\n  enabled: true\n  url: ''\n")
    assert ("error", "gliner.url") in [(p["level"], p["key"]) for p in found]


def test_the_old_name_for_load_at_boot_is_a_warning_not_unknown(tmp_path):
    found = _problems(tmp_path, "models:\n  load_at_boot: false\n")
    assert [(p["level"], p["key"]) for p in found] == [("warning", "models.load_at_boot")]
    assert "local_models_load_at_boot" in found[0]["text"]


def test_a_service_in_use_with_no_credential_is_a_warning(tmp_path):
    found = _problems(tmp_path, "phala:\n  enabled: true\n  base_url: https://example.invalid/v1\n"
                                "  model: m\n")
    assert [(p["level"], p["key"]) for p in found] == [("warning", "phala.api_key_file")]


def test_the_commands_print_and_set_the_exit_code(tmp_path, capsys):
    from iris import configcheck
    with iris_config(tmp_path, ""):
        assert configcheck.check_command(False) == 0
        assert "fine" in capsys.readouterr().out
        assert configcheck.show_command(True) == 0
        assert json.loads(capsys.readouterr().out)["values"]["tier"]
    with iris_config(tmp_path, "face:\n  timeout_s: soon\nrendr: 1\n"):
        assert configcheck.check_command(False) == 1
        out = capsys.readouterr().out
        assert "error:    face.timeout_s" in out and "1 error(s), 1 warning(s)" in out
        assert configcheck.check_command(True) == 1
        assert json.loads(capsys.readouterr().out)["ok"] is False


def test_the_iris_command_reaches_both(tmp_path, monkeypatch, capsys):
    from iris import door
    with iris_config(tmp_path, ""):
        for argv, code in ((["config", "check"], 0), (["config", "show", "--json"], 0),
                           (["config"], 2), (["config", "bogus"], 2)):
            monkeypatch.setattr("sys.argv", ["iris", *argv])
            with pytest.raises(SystemExit) as e:
                door.main()
            assert e.value.code == code, argv
