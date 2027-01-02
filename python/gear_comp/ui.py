"""Scripts menu entries, shortcuts, panels, events and log lines (inside Gear Comp's script host only).

These work in code Gear Comp runs: the Script Editor, run_python, startup scripts (startup.py of each
script folder), menu entries and farm hooks. From a terminal they raise RuntimeError, since the
menus and panels belong to the Gear Comp that runs the script.

Menus:

    @gear_comp.menu("Pipeline/Publish shot", shortcut="Ctrl+Alt+P")
    def publish():
        ...

adds Scripts > Pipeline > Publish shot ("/" makes submenus). The shortcut is refused (and said in
the Script Editor) when Gear Comp already uses it. gear_comp.menu(path, fn) is the same without decorator.
Registering a path again replaces its function. A .py file saved in <scripts>/menu/ is an entry
too, without any code: the Script Editor's "Save as menu entry" writes one.

Panels: declarative, Gear Comp draws them and keeps their values.

    def act(widget, value, values):
        if widget == "go":
            gear_comp.log("version up:", values["comment"])
            shot.update(status="done")

    shot = gear_comp.panel("Shot tools", [
        {"type": "label", "id": "status", "text": "idle"},
        {"type": "text", "id": "comment", "label": "Comment"},
        {"type": "number", "id": "gain", "label": "Gain", "min": 0, "max": 4, "step": 0.1, "value": 1},
        {"type": "checkbox", "id": "burn", "label": "Burn-in"},
        {"type": "combo", "id": "res", "label": "Size", "options": ["full", "half"]},
        {"type": "separator"},
        {"type": "row", "children": [{"type": "button", "id": "go", "label": "Version up"}]},
    ], on_action=act)

Widget types: label (text; with an id its text can be updated), button (id, label), text (id,
label, value, multiline), number (id, label, value, min, max, step), checkbox (id, label, value),
combo (id, label, options, value), separator, row (children). Every widget but label, separator
and row needs an id, unique in the panel. A mistake raises ValueError with every problem listed.
on_action(widget, value, values) runs when a button is clicked or a value is changed by the
user; values holds every widget's value. panel.update(id=value, ...) changes values (a label's
text); panel.values is what Gear Comp last sent. The panel opens from Scripts > Panels as a tab.

Events: handlers run in the script host, one at a time, never holding Gear Comp up.

    @gear_comp.on("node_created")
    def created(event):
        gear_comp.log("new nodes:", event["ids"])

Events and their data (each also has "event": its name): scene_opened {path}, scene_saved
{path}, node_created {ids}, node_deleted {ids}, node_changed {ids} (grouped, after a pause),
selection_changed {ids}, frame_changed {frame} (the latest when several came while a handler
ran), render_started {...}, render_frame_done {frame, path, ...}, render_finished {ok, ...}. In
the window, render events come from Render > Render (write, first, last / frame, path / ok,
message); on the farm from gear-comp (scene, frames / frame, write, path / ok, exit_code).

gear_comp.log(*parts, level="info") writes a line in the Script Editor's output (level "warning" or
"error" shows it in colour; on the farm, a Warning: line).
"""

import json

# the script host (gear_comp.host) while it runs; None elsewhere
_HOST = None

EVENTS = (
    "scene_opened",
    "scene_saved",
    "node_created",
    "node_deleted",
    "node_changed",
    "selection_changed",
    "frame_changed",
    "render_started",
    "render_frame_done",
    "render_finished",
)

WIDGET_TYPES = "label, button, text, number, checkbox, combo, separator, row"


def _host(what):
    if _HOST is None:
        raise RuntimeError(
            "gear_comp.{} only works in Gear Comp's script host (Script Editor, run_python, startup scripts, menu entries, farm hooks); from a terminal, use gear_comp.tools and gear_comp.Scene".format(what)
        )
    return _HOST


def menu(path, fn=None, shortcut=None):
    """Adds Scripts > path (submenus with "/"), running fn; as a decorator without fn."""
    if not isinstance(path, str) or not path.strip("/ "):
        raise ValueError("a menu path is a non-empty string like 'Pipeline/Publish shot'")
    if shortcut is not None and not isinstance(shortcut, str):
        raise ValueError("a shortcut is a string like 'Ctrl+Alt+P'")

    def add(f):
        if not callable(f):
            raise TypeError("gear_comp.menu: {!r} is not a function".format(f))
        _host("menu").add_menu(path.strip("/ "), f, shortcut)
        return f

    if fn is None:
        return add
    return add(fn)


def on(event, fn=None):
    """Calls fn(event_data) on each `event` (see the list in this module's help); a decorator
    without fn."""
    if event not in EVENTS:
        raise ValueError("unknown event {!r}: {}".format(event, ", ".join(EVENTS)))

    def add(f):
        if not callable(f):
            raise TypeError("gear_comp.on: {!r} is not a function".format(f))
        _host("on").add_handler(event, f)
        return f

    if fn is None:
        return add
    return add(fn)


def off(event, fn=None):
    """Removes fn (or every handler) from `event`."""
    _host("off").remove_handler(event, fn)


def log(*parts, level="info"):
    """A line in the Script Editor's output (level: info, warning or error)."""
    text = " ".join(str(p) for p in parts)
    host = _HOST
    if host is None:
        print(text)
        return
    host.log(level, text)


def _check(widgets, at, ids, errors, depth):
    if not isinstance(widgets, (list, tuple)):
        errors.append("“widgets” must be a list of widgets")
        return
    for k, w in enumerate(widgets):
        place = "{}{}".format(at, k + 1)
        if not isinstance(w, dict):
            errors.append("widget {}: must be an object like {{\"type\": \"button\", \"id\": \"go\"}}".format(place))
            continue
        ty = w.get("type", "")
        wid = w.get("id")
        wid = wid.strip() if isinstance(wid, str) and wid.strip() else None
        name = "widget {} ({}{})".format(place, ty, " “{}”".format(wid) if wid else "")

        def need_id():
            if wid is None:
                errors.append("{}: needs an “id” (a non-empty string)".format(name))
            elif wid in ids:
                errors.append("{}: the id is used twice".format(name))
            else:
                ids.append(wid)

        def num(key):
            v = w.get(key)
            if v is None:
                return None
            if isinstance(v, bool) or not isinstance(v, (int, float)) or v != v or v in (float("inf"), float("-inf")):
                errors.append("{}: “{}” must be a number".format(name, key))
                return None
            return float(v)

        if ty == "label":
            if wid is not None:
                need_id()
            if not isinstance(w.get("text", w.get("label")), str):
                errors.append("{}: needs a “text”".format(name))
        elif ty == "button":
            need_id()
        elif ty == "text":
            if w.get("value") is not None and not isinstance(w.get("value"), str):
                errors.append("{}: “value” must be a string".format(name))
            need_id()
        elif ty == "number":
            lo, hi, step, value = num("min"), num("max"), num("step"), num("value")
            need_id()
            if lo is not None and hi is not None and lo > hi:
                errors.append("{}: min {} is above max {}".format(name, _fmt(lo), _fmt(hi)))
            if step is not None and step < 0:
                errors.append("{}: “step” must be 0 (free) or more".format(name))
            if value is not None and ((lo is not None and value < lo) or (hi is not None and value > hi)):
                errors.append("{}: value {} is outside [{}, {}]".format(name, _fmt(value), "-inf" if lo is None else _fmt(lo), "inf" if hi is None else _fmt(hi)))
        elif ty == "checkbox":
            if w.get("value") is not None and not isinstance(w.get("value"), bool):
                errors.append("{}: “value” must be true or false".format(name))
            need_id()
        elif ty == "combo":
            opts = w.get("options")
            good = isinstance(opts, (list, tuple)) and len(opts) > 0 and all(isinstance(o, str) for o in opts)
            if not good:
                errors.append("{}: “options” must be a non-empty list of strings".format(name))
            elif w.get("value") is not None and w.get("value") not in opts:
                errors.append("{}: value {} is not one of the options {}".format(name, json.dumps(w.get("value")), list(opts)))
            need_id()
        elif ty == "separator":
            pass
        elif ty == "row":
            if depth >= 3:
                errors.append("{}: rows nest at most 3 deep".format(name))
            elif not isinstance(w.get("children"), (list, tuple)):
                errors.append("{}: needs “children” (a list of widgets)".format(name))
            else:
                _check(w["children"], place + ".", ids, errors, depth + 1)
        elif ty == "":
            errors.append("widget {}: needs a “type” ({})".format(place, WIDGET_TYPES))
        else:
            errors.append("widget {}: unknown type “{}” ({})".format(place, ty, WIDGET_TYPES))


def _fmt(x):
    return str(int(x)) if float(x).is_integer() else str(x)


def validate_widgets(widgets):
    """Checks a panel's widgets as Gear Comp does; raises ValueError listing every problem."""
    errors = []
    _check(widgets, "", [], errors, 0)
    if errors:
        raise ValueError("panel widgets refused:\n- " + "\n- ".join(errors))


class Panel:
    """A panel registered by panel(): its id, title, widgets and the values Gear Comp last sent."""

    def __init__(self, id, title, widgets, on_action):
        self.id = id
        self.title = title
        self.widgets = widgets
        self.on_action = on_action
        self.values = {}

    def update(self, values=None, **kwargs):
        """Changes widget values in Gear Comp (a label's text, a number…), by widget id."""
        v = dict(values or {})
        v.update(kwargs)
        self.values.update(v)
        _host("panel").panel_update(self.id, v)

    def __repr__(self):
        return "<gear_comp.Panel {!r}>".format(self.title)


def panel(title, widgets, on_action=None, id=None):
    """Registers a panel (see this module's help); returns its Panel. Registering the same title
    (or id) again replaces it."""
    if not isinstance(title, str) or not title.strip():
        raise ValueError("a panel needs a title (a non-empty string)")
    validate_widgets(widgets)
    if on_action is not None and not callable(on_action):
        raise TypeError("on_action must be a function on_action(widget, value, values)")
    host = _host("panel")
    p = Panel(id or title.strip(), title.strip(), [dict(w) for w in widgets], on_action)
    return host.add_panel(p)
