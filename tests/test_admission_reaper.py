"""The admission-slot reaper (neoforge_proxy, 2026-09-04): a slot whose Arke call
never returned must not refuse renders forever. 47 minutes of reason=admission with
an idle fleet is the bug this guards."""
import threading

import pytest


@pytest.fixture
def fresh(monkeypatch):
    from iris import neoforge_proxy as np_
    monkeypatch.setattr(np_, "_RENDER_MAX_IN_FLIGHT", 2)
    monkeypatch.setattr(np_, "_render_in_flight", threading.BoundedSemaphore(2))
    monkeypatch.setattr(np_, "_in_flight_n", 0)
    monkeypatch.setattr(np_, "_slot_claims", {})
    monkeypatch.setattr(np_, "_slot_max_age", lambda: 100.0)
    return np_


def _claim_in_thread(np_):
    """Claim a slot from another thread and never release it — the zombie."""
    done = threading.Event()
    t = threading.Thread(target=lambda: (np_.acquire_gpu_slot("render"), done.set()))
    t.start()
    done.wait(2)
    return t


def test_full_admission_refuses_until_the_claims_go_stale(fresh, monkeypatch):
    from iris.eye import RenderUnavailableError
    import time as _time
    np_ = fresh
    now = [1000.0]
    monkeypatch.setattr(_time, "monotonic", lambda: now[0])
    _claim_in_thread(np_)
    _claim_in_thread(np_)
    assert np_.admission_state() == {"max_in_flight": 2, "current_in_flight": 2}
    with pytest.raises(RenderUnavailableError) as ex:
        np_.acquire_gpu_slot("render")
    assert ex.value.reason == "admission"
    # 101s later the zombies are past the cap: the next arrival reaps them and is admitted
    now[0] += 101
    np_.acquire_gpu_slot("render")
    assert np_.admission_state()["current_in_flight"] == 1
    np_.release_gpu_slot()
    assert np_.admission_state()["current_in_flight"] == 0


def test_a_reaped_claim_released_late_does_not_double_release(fresh, monkeypatch):
    import time as _time
    np_ = fresh
    now = [1000.0]
    monkeypatch.setattr(_time, "monotonic", lambda: now[0])
    np_.acquire_gpu_slot("render")                 # this thread's claim
    now[0] += 101
    assert np_._reap_stale_slots() == 1             # reaped from under us
    np_.release_gpu_slot()                          # late release: a no-op, no ValueError
    assert np_.admission_state()["current_in_flight"] == 0
    # both slots are usable again
    np_.acquire_gpu_slot("render")
    np_.acquire_gpu_slot("render")
    assert np_.admission_state()["current_in_flight"] == 2


def test_fresh_claims_are_not_reaped(fresh, monkeypatch):
    import time as _time
    np_ = fresh
    now = [1000.0]
    monkeypatch.setattr(_time, "monotonic", lambda: now[0])
    _claim_in_thread(np_)
    now[0] += 50
    assert np_._reap_stale_slots() == 0
    assert np_.admission_state()["current_in_flight"] == 1
