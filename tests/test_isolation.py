"""The suite's own guard rails (tests/conftest.py), checked once."""
import os
import socket

import pytest


def test_config_and_home_are_throwaway():
    from iris import config
    src = config.source()
    assert "empty-iris.yml" in src and "iris.default.yml" in src
    home = os.path.expanduser("~")
    assert "iris-tests-" in home
    assert os.environ["XDG_STATE_HOME"].startswith(home)
    assert os.environ["SUBTEXTURE_CONFIG_DIR"].startswith(home)
    assert not os.path.exists("iris.yml")


def test_an_empty_iris_config_variable_does_not_reach_a_machine_config(monkeypatch):
    """IRIS_CONFIG="" is falsy, so config falls through to the other locations. With
    HOME and the working directory isolated, those hold nothing either."""
    from iris import config
    monkeypatch.setenv("IRIS_CONFIG", "")
    config.reload()
    assert config.source().endswith("iris.default.yml")


@pytest.mark.parametrize("address", [("127.0.0.1", 7406), ("127.0.0.1", 7500),
                                     ("localhost", 7504), ("192.0.2.1", 80)])
def test_sockets_to_service_ports_and_other_hosts_are_refused(address):
    import conftest
    s = socket.socket()
    try:
        with pytest.raises(ConnectionRefusedError):
            s.connect(address)
    finally:
        s.close()
    assert conftest._violations                    # recorded, so a swallowed error still fails
    conftest._violations.clear()                   # this test broke the rule on purpose
