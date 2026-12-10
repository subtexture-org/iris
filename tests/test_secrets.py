"""Credentials are files: lookup order, old locations, permissions, and no values in logs."""
import os
from pathlib import Path

import pytest

SECRET = "sk-test-0123456789-do-not-print"


def _put(path: Path, value: str = SECRET, mode: int = 0o600) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(value + "\n")
    path.chmod(mode)
    return path


def test_phala_key_file_then_env_then_old_location(monkeypatch, capsys):
    from iris import paths, phala
    home = Path(os.path.expanduser("~"))
    s = {"enabled": True, "api_key_file": "phala-api-key"}
    assert phala._api_key(s) is None                            # nowhere
    old = _put(home / ".config" / "arke" / "phala-api-key", "old-key")
    assert phala._api_key(s) == "old-key"
    err = capsys.readouterr().err
    assert err.count("\n") == 1 and "old location" in err and str(paths.secret_file("phala-api-key")) in err
    assert "old-key" not in err
    assert phala._api_key(s) == "old-key" and capsys.readouterr().err == ""    # said once
    monkeypatch.setenv("PHALA_API_KEY", "env-key")
    assert phala._api_key(s) == "env-key"                       # the variable beats the old file
    _put(paths.secret_file("phala-api-key"), "file-key")
    assert phala._api_key(s) == "file-key"                      # the secrets file beats both
    assert capsys.readouterr().err == ""
    old.unlink()
    paths.secret_file("phala-api-key").unlink()


def test_names_resolve_in_the_secrets_directory_and_paths_are_used_as_written(tmp_path):
    from iris import paths, secrets
    assert secrets.resolve("phala-api-key") == paths.secrets_dir() / "phala-api-key"
    assert secrets.resolve("sub/key") == paths.secrets_dir() / "sub" / "key"
    assert secrets.resolve(str(tmp_path / "k")) == tmp_path / "k"
    assert secrets.resolve("~/k") == Path(os.path.expanduser("~")) / "k"
    _put(tmp_path / "k", "abs-key")
    assert secrets.read(str(tmp_path / "k"), default_name="x", what="a key") == "abs-key"
    _put(paths.secret_file("x"), "")                            # an empty file is no key
    assert secrets.read(None, default_name="x", what="a key") is None
    paths.secret_file("x").unlink()


def test_a_readable_secret_file_gets_one_warning_and_no_value_is_ever_printed(capsys):
    from iris import paths, secrets
    f = _put(paths.secret_file("loose"), mode=0o644)
    try:
        assert secrets.read("loose", default_name="loose", what="a key") == SECRET
        err = capsys.readouterr().err
        assert "readable by group or other" in err and "chmod 600" in err and str(f) in err
        assert SECRET not in err
        assert secrets.read("loose", default_name="loose", what="a key") == SECRET
        assert capsys.readouterr().err == ""                    # once
        f.chmod(0o600)
        secrets._said.clear()
        assert secrets.read("loose", default_name="loose", what="a key") == SECRET
        assert capsys.readouterr().err == ""                    # private: no warning
    finally:
        f.unlink()


def test_a_missing_phala_key_names_the_places_not_a_value(monkeypatch):
    from iris import paths, phala
    monkeypatch.setattr(phala, "spec", lambda: {"enabled": True})
    with pytest.raises(phala.PhalaError) as e:
        phala.forward(b"{}")
    assert str(paths.secret_file("phala-api-key")) in str(e.value) and "$PHALA_API_KEY" in str(e.value)
    assert phala.health() == {"enabled": True, "model": None, "base_url": None,
                              "key_present": False, "aci_verified": True}


def test_node_password_file_then_env_then_inline_config(monkeypatch, capsys):
    from iris import paths, percept
    assert percept._auth({}) is None
    assert percept._auth({"api_auth": "iris:inline"}) == ("iris", "inline")     # still works
    err = capsys.readouterr().err
    assert "percept.api_auth is written in the config file" in err and "inline" not in err.replace("inline:", "")
    monkeypatch.setenv("VLM_API_AUTH", "iris:from-env")
    assert percept._auth({"api_auth": "iris:inline"}, "vlm") == ("iris", "from-env")
    assert percept._auth({"api_auth": "iris:inline"}) == ("iris", "inline")     # the other roster's variable
    f = _put(paths.secret_file("vlm-api-auth"), "iris:from:file")
    assert percept._auth({"api_auth_file": "vlm-api-auth"}, "vlm") == ("iris", "from:file")
    f.unlink()
    assert percept._auth({"api_auth": "no-colon"}) is None


def test_salad_key_comes_from_the_secrets_reader(monkeypatch, capsys):
    """The reallocation call reads its key through the same reader, and says where it
    looked when there is none."""
    import httpx
    from iris import paths, salad_heal
    h = salad_heal.Healer("t")
    node = "percept-11111111-1111-1111-1111-111111111111"
    salad = {"org": "o", "project": "p", "group": "g", "api_key_file": "salad-api-key"}
    monkeypatch.setattr(httpx, "get", lambda *a, **k: pytest.fail("called Salad without a key"))
    h._reallocate(salad, node, "relayed")
    assert "no Salad API key at" in capsys.readouterr().err
    f = _put(paths.secret_file("salad-api-key"))
    seen = []

    class R:
        status_code = 200

        def raise_for_status(self):
            pass

        def json(self):
            return {"instances": [{"id": "i-1", "machine_id": "11111111-1111-1111-1111-111111111111"}]}
    monkeypatch.setattr(httpx, "get", lambda url, headers, timeout: seen.append(headers) or R())
    monkeypatch.setattr(httpx, "post", lambda url, headers, timeout: seen.append(url) or R())
    h._reallocate(salad, node, "relayed")
    assert seen[0] == {"Salad-Api-Key": SECRET} and seen[1].endswith("/instances/i-1/reallocate")
    assert SECRET not in capsys.readouterr().err
    f.unlink()


def test_shipped_defaults_point_at_the_secrets_directory():
    from iris import config
    assert config.get("phala", "api_key_file") == "phala-api-key"
    assert config.get("percept", "api_auth_file") == "percept-api-auth"
    assert config.get("vlm", "api_auth_file") == "vlm-api-auth"
    assert "api_auth" not in config.get("percept")
