"""iris.controls — the things a person can switch, as one list.

Every Subtexture service lists its controls the same way, so a page or a command
line can show and change them without knowing the service:

    GET  /iris/controls          {"service": "iris", "controls": [entry, ...]}
    POST /iris/controls/{id}     {"value": ..., "version": "..."}  or  {"reset": true}

An entry:

    id                  stable name, e.g. "local_models_load_at_boot"
    capability, group   which row and which section of a page it belongs to
    order               stable position in the list
    label, help         fixed text
    kind                "toggle", "select" or "action" (an action has actionLabel)
    value               what is in effect
    target              the value being moved to while state is "changing", else null
    options             for a select: [{value, label, disabled?, reason?, costs?, confirm?}]
    state, detail       "ready", "changing", "failed" or "unavailable", and why
    retryAfterMs        while changing: when to read again; null when the change
                        waits for a person (a restart)
    canChange           whether this caller may change it; cannotChangeReason when not
    costs               {amount, currency, per} for something rented, else null
    confirm             a sentence to show before a disruptive change, else null
    needsRestart        whether a change waits for a restart
    source              "default", "stack file", "own file" or "control"
    changedAt           when a control last set it, else null
    version             send it back with a change; a stale one is refused with 409

A change answers with the updated entry. A refused change answers
{"error": "<code>", "detail": "<plain words>"}.

A control with needsRestart records its value and leaves the running process alone:
until the restart the entry is "changing", `value` is what the process runs with and
`target` is what it will start with.
"""
from __future__ import annotations

import hashlib
import json

from . import config, percept


class Refused(Exception):
    """A change that was not made. `status` is the HTTP status, `error` a short code,
    `detail` plain words."""

    def __init__(self, status: int, error: str, detail: str) -> None:
        super().__init__(detail)
        self.status, self.error, self.detail = status, error, detail

    def body(self) -> dict:
        return {"error": self.error, "detail": self.detail}


def _version(*parts) -> str:
    return hashlib.sha256(json.dumps(parts, sort_keys=True, default=str).encode()).hexdigest()[:12]


def _entry(**fields) -> dict:
    base = {"target": None, "options": None, "retryAfterMs": None, "costs": None,
            "confirm": None, "needsRestart": False, "changedAt": None}
    return base | fields


# ── local_models_load_at_boot ────────────────────────────────────────────────────

_KEY = "local_models_load_at_boot"


def _set_value() -> tuple[bool, str, str | None]:
    """(value, source, changedAt) irisd will start with."""
    by_control = config.control_values().get(_KEY)
    if by_control is not None:
        return by_control["value"] is not False, "control", by_control.get("changedAt")
    value, source = config.file_value(_KEY)
    return value is not False, source, None


def _load_at_boot(irisd: dict) -> dict:
    """`irisd["load_at_boot"]` is what the running irisd reports, or None when it has
    not answered."""
    running = irisd.get("load_at_boot")
    wanted, source, changed_at = _set_value()
    holds = "holds its models" if running else "holds no models, so model routes answer 503"
    if running is None:
        value, target, state = wanted, None, "ready"
        detail = ("the model process is not answering; it will start "
                  + ("with its models loaded" if wanted else "with no models loaded"))
    elif running == wanted:
        value, target, state = running, None, "ready"
        detail = f"the model process {holds}"
    else:
        value, target, state = running, wanted, "changing"
        detail = (f"set to {'on' if wanted else 'off'}; the model process {holds} until "
                  "it is restarted: the models.restart control, or `irisd restart`")
    return _entry(
        id=_KEY, capability="models", group="daemon", order=10,
        label="Load this machine's models",
        help="Whether the model process loads the vision, embed, segment and text "
             "models into this machine's memory when it starts. Off leaves the memory "
             "free; requests that need one of those models are then refused.",
        kind="toggle", value=value, target=target, state=state, detail=detail,
        needsRestart=True, source=source, changedAt=changed_at,
        confirm="Turning this off stops captions, embeds and segments on this machine "
                "at the next restart of the model process." if wanted else None,
        version=_version(_KEY, running, wanted, source, changed_at))


def _set_load_at_boot(body: dict) -> None:
    if body.get("reset") is True:
        config.set_control_value(_KEY, None)
        return
    value = body.get("value")
    if not isinstance(value, bool):
        raise Refused(422, "bad_value", 'send {"value": true}, {"value": false} or {"reset": true}')
    config.set_control_value(_KEY, value)


# ── models.restart ───────────────────────────────────────────────────────────────

def _models_restart(irisd: dict) -> dict:
    """`irisd` is the door's view of the model process: `managed` (the door may start
    it), `up`, `ready` (model → loaded), `load_at_boot`, and `restart`, which is None
    or {"state": "changing" | "failed", "detail": ...} for a restart that was asked."""
    asked = irisd.get("restart")
    loaded = [k for k, v in (irisd.get("ready") or {}).items() if v]
    if not irisd.get("managed"):
        state, detail = "unavailable", ("mlx.managed is false: the model process is started "
                                        "and stopped outside Iris")
    elif asked:
        state, detail = asked["state"], asked["detail"]
    elif not irisd.get("up"):
        state, detail = "failed", "the model process is not answering; restart starts it"
    elif irisd.get("load_at_boot") is False:
        state, detail = "ready", "running with no models loaded, as set"
    else:
        state, detail = "ready", f"running; models loaded: {', '.join(loaded) or 'none yet'}"
    return _entry(
        id="models.restart", capability="models", group="daemon", order=20,
        label="Model process", actionLabel="Restart",
        help="Stops the model process and starts it again, so it reads its settings "
             "and loads its models afresh. The door and the render lane stay up.",
        kind="action", value=None, state=state, detail=detail,
        retryAfterMs=5000 if state == "changing" else None,
        confirm="A call in progress is allowed to finish; then captions, embeds and "
                "segments on this machine are refused for about a minute.",
        source="default", version=_version("models.restart", state, detail))


def _do_models_restart(body: dict, irisd: dict) -> None:
    if body.get("reset") is True or body.get("value") not in (None, True):
        raise Refused(422, "bad_value", "an action takes {} or {\"value\": true}")
    if not irisd.get("managed"):
        raise Refused(409, "unavailable", "mlx.managed is false: Iris does not start this process")
    if (irisd.get("restart") or {}).get("state") == "changing":
        raise Refused(409, "busy", "a restart is under way; read the control again when it is done")
    irisd["begin_restart"]()


# ── capability.<name>.prefer ─────────────────────────────────────────────────────

_PREFER_LABELS = {"nodes": "A perception node first", "local": "This machine first"}
_GAZES = ("segment", "embed", "pose")


def _capability_prefer(gaze: str, irisd: dict) -> dict:
    """Which side takes one capability first. A preference: the other side takes the
    call when the preferred one cannot, and nodes are looked for whatever is chosen."""
    value, source, changed_at = percept.prefer(gaze)
    nodes = percept.snapshot().get("ready") or []
    here = bool(irisd.get("load_at_boot")) and bool(irisd.get("up"))
    first, second = (here, bool(nodes)) if value == "local" else (bool(nodes), here)
    sides = ("this machine", "a node") if value == "local" else ("a node", "this machine")
    if first:
        detail = f"{sides[0]} is taking {gaze}"
    elif second:
        detail = f"{sides[0]} cannot take {gaze} now, so {sides[1]} is"
    else:
        detail = f"nothing can take {gaze} now: no node is up and this machine's model is not loaded"
    return _entry(
        id=f"capability.{gaze}.prefer", capability=f"percept/{gaze}", group="capabilities",
        order=30 + _GAZES.index(gaze), label=f"{gaze}: which side first",
        help="Which side takes this capability first when both can: a perception node or "
             "this machine's own model. The other side takes the call when the preferred "
             "one cannot. Nodes are looked for whatever is chosen.",
        kind="select", value=value,
        options=[{"value": v, "label": _PREFER_LABELS[v]} for v in percept.PREFER],
        state="ready" if first or second else "failed", detail=detail,
        source=source, changedAt=changed_at,
        version=_version("prefer", gaze, value, source, changed_at))


def _set_capability_prefer(gaze: str, body: dict) -> None:
    key = f"percept.prefer.{gaze}"
    if body.get("reset") is True:
        config.set_control_value(key, None)
        return
    value = body.get("value")
    if value not in percept.PREFER:
        raise Refused(422, "unknown_option" if isinstance(value, str) else "bad_value",
                      f'send {{"value": "nodes"}}, {{"value": "local"}} or {{"reset": true}}')
    config.set_control_value(key, value)


_CONTROLS = {_KEY: (_load_at_boot, lambda body, irisd: _set_load_at_boot(body)),
             "models.restart": (_models_restart, _do_models_restart)}
for _gaze in _GAZES:
    _CONTROLS[f"capability.{_gaze}.prefer"] = (
        lambda irisd, g=_gaze: _capability_prefer(g, irisd),
        lambda body, irisd, g=_gaze: _set_capability_prefer(g, body))


# ── the list and a change ────────────────────────────────────────────────────────

def entries(can_change: bool, reason: str | None, irisd: dict) -> list[dict]:
    """Every control, in order, marked with whether this caller may change it.
    `irisd` is the door's view of the model process (see _models_restart)."""
    out = [read(irisd) | {"canChange": can_change,
                            "cannotChangeReason": None if can_change else reason}
           for read, _ in _CONTROLS.values()]
    return sorted(out, key=lambda e: e["order"])


def change(control_id: str, body, irisd) -> dict:
    """Apply one change and return the updated entry. Raises Refused. `irisd` is a
    function giving the door's view of the model process, read before and after."""
    if control_id not in _CONTROLS:
        raise Refused(404, "unknown_control",
                      f"{control_id!r} is not a control; the controls are {sorted(_CONTROLS)}")
    if not isinstance(body, dict):
        raise Refused(422, "bad_body", 'send a JSON object: {"value": ...} or {"reset": true}')
    read, write = _CONTROLS[control_id]
    sent = body.get("version")
    if sent is not None and sent != read(irisd())["version"]:
        raise Refused(409, "stale_version",
                      "this control changed since it was read; read it again and retry")
    write(body, irisd())
    return read(irisd()) | {"canChange": True, "cannotChangeReason": None}
