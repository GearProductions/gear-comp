"""Where scripts run: Gear Comp's script host, one Python process per Gear Comp session.

Gear Comp starts it when first needed (a run in the Script Editor, a Scripts menu entry, a startup
script, an agent's run_python) with its own Python (runtime/python; GEAR_COMP_PYTHON for another) and
a private connection, so scripts call the tools with nothing to tick. Scripts never run inside
Gear Comp's process: a crash or an endless loop in Python cannot take Gear Comp down, and Stop (Script
Editor) kills the host, which starts again fresh at the next run.

- Script Editor (Scripts > Script Editor, or the tab): Run (Ctrl+Enter) runs the code, or the
  selection only; print goes to the output pane, the last expression's value is shown, errors
  come with a traceback of your lines (editor line numbers). Runs share one namespace, like a
  console: variables and functions stay until the host stops. A run that changed the scene is
  one undo step (Ctrl+Z).
- run_python {code, timeout_s?} (agent tool): the same, for an agent, answered with {ok, stdout,
  stderr, value, repr, error, traceback, line}. Off until the user ticks Assistant > Let agents run
  Python scripts. `gear-comp --agent scene.gcomp steps.json --allow-python` runs it headless.
- Startup scripts: startup.py of the user's script folder (<config>/scripts: %APPDATA%\\GearComp\\
  scripts, ~/.config/gear-comp/scripts, ~/Library/Application Support/GearComp/scripts) then of each
  folder of GEAR_COMP_SCRIPTS (a list like PATH), run when Gear Comp starts, each in its own namespace
  (`__file__` is set). They register menus, panels and event handlers. Scripts > Reload scripts
  starts the host again and runs them again. A scene file never runs Python.
- Menu files: <scripts folder>/menu/Sub/Name.py is the entry Scripts > Sub > Name, run as a file
  when chosen; a first-lines comment `# shortcut: Ctrl+Alt+P` gives it a shortcut.
- Farm hooks: `gear-comp --scene shot.gcomp --script hooks.py` (repeatable; also farm.py of each
  GEAR_COMP_SCRIPTS folder) runs the scripts before rendering; their gear_comp.on handlers get
  render_started {scene, writes, frames}, render_frame_done {frame, write, path} and
  render_finished {ok, exit_code}. Handlers can use the tools that work without a window (scene,
  settings, measures; not the interface ones, and no node creation on the farm). A failing hook
  is a "Warning:" line (a "warning" event with --json), never a lost frame; at the end the
  render waits for the handlers still running, up to --script-timeout seconds (default 60).

A file run gets its own namespace with `gear_comp`, `__file__` and `args` (what the caller passed).
Handlers (menus, panels, events) run one at a time in the host's main thread, in the order they
come; a long one delays the next ones but never Gear Comp. Output outside a run (a thread's print)
shows as a log line.
"""

import ast
import io
import json
import linecache
import os
import queue
import sys
import threading
import traceback

_PKG_DIR = os.path.dirname(os.path.abspath(__file__))


def _handler_key(fn):
    """What makes a handler the one registered again: its module and name, the script file it
    was defined in (all files run as __main__), and a lambda's line."""
    name = getattr(fn, "__qualname__", None)
    code = getattr(fn, "__code__", None)
    line = code.co_firstlineno if code is not None and name is not None and "<lambda>" in name else None
    return (getattr(fn, "__module__", None), name, (getattr(fn, "__globals__", None) or {}).get("__file__"), line)


class _Capture(io.TextIOBase):
    """sys.stdout / sys.stderr while the host runs: into the current run, else a log line."""

    def __init__(self, host, stream):
        self._host = host
        self._stream = stream
        self._pending = ""

    @property
    def encoding(self):
        return "utf-8"

    def writable(self):
        return True

    def write(self, s):
        if not isinstance(s, str):
            s = str(s)
        if not s:
            return 0
        self._host._wrote(self._stream, s)
        return len(s)

    def flush(self):
        self._host._loose_lines(self._stream, "", flush=True)

    def isatty(self):
        return False


class Host:
    def __init__(self, out):
        self._out = out
        self._out_lock = threading.Lock()
        self._menus = {}
        self._menu_order = []
        self._panels = {}
        self._handlers = {}
        self._sent_registry = None
        self._run = None  # {"id", "stdout": [...], "stderr": [...], "partial": {stream: str}}
        self._loose = {}  # (thread, stream): the start of a line written outside a run
        self._loose_lock = threading.Lock()
        self._session = {"__name__": "__gear_comp_session__"}
        self._count = 0

    # ----------------------------------------------------------------- protocol out --

    def send(self, msg):
        line = json.dumps(msg, default=_jsonable) + "\n"
        with self._out_lock:
            self._out.write(line)
            self._out.flush()

    def log(self, level, text):
        self.send({"type": "log", "level": str(level), "text": str(text)})

    def _wrote(self, stream, s):
        run = self._run
        if run is None or threading.current_thread() is not threading.main_thread():
            # outside a run (or from a thread): whole lines as log lines
            self._loose_lines(stream, s)
            return
        run[stream].append(s)
        # live output, by whole lines (the rest goes with the next write or the end of the run)
        text = run["partial"][stream] + s
        cut = text.rfind("\n") + 1
        if cut:
            self.send({"type": "output", "id": run["id"], "stream": stream, "text": text[:cut]})
        run["partial"][stream] = text[cut:]

    def _loose_lines(self, stream, s, flush=False):
        """Log lines of what is written outside a run or from a thread: each line once it is whole
        (print('a', 5) writes 'a', ' ', '5' and the end of line apart: they were three log lines), the
        rest at a flush or at the end of the run."""
        key = (threading.get_ident(), stream)
        with self._loose_lock:
            text = self._loose.pop(key, "") + s
            cut = len(text) if flush else text.rfind("\n") + 1
            if cut < len(text):
                self._loose[key] = text[cut:]
        for line in text[:cut].splitlines():
            if line.strip():
                self.log("error" if stream == "stderr" else "info", line)

    def _flush_partial(self):
        run = self._run
        if run is None:
            return
        for stream, text in run["partial"].items():
            if text:
                self.send({"type": "output", "id": run["id"], "stream": stream, "text": text})
                run["partial"][stream] = ""

    # ---------------------------------------------------------------- registrations --

    def add_menu(self, path, fn, shortcut):
        if path not in self._menus:
            self._menu_order.append(path)
        self._menus[path] = (fn, shortcut)

    def add_handler(self, event, fn):
        hs = self._handlers.setdefault(event, [])
        # the same function registered again (a script run twice) is kept once; the same name in
        # another script file, or another lambda, is another handler
        key = _handler_key(fn)
        hs[:] = [h for h in hs if _handler_key(h) != key or key[:2] == (None, None)]
        hs.append(fn)

    def remove_handler(self, event, fn):
        if fn is None:
            self._handlers.pop(event, None)
        elif event in self._handlers:
            self._handlers[event] = [h for h in self._handlers[event] if h is not fn]

    def add_panel(self, p):
        old = self._panels.get(p.id)
        if old is not None:
            p.values = old.values
        self._panels[p.id] = p
        return p

    def panel_update(self, panel_id, values):
        self.send({"type": "panel_update", "panel": panel_id, "values": values})

    def registry(self):
        return {
            "type": "register",
            "menus": [{"id": p, "path": p, "shortcut": self._menus[p][1]} for p in self._menu_order if p in self._menus],
            "panels": [{"id": p.id, "title": p.title, "widgets": p.widgets} for p in self._panels.values()],
            "events": sorted(e for e, hs in self._handlers.items() if hs),
        }

    def _send_registry_if_changed(self):
        r = self.registry()
        text = json.dumps(r, sort_keys=True, default=_jsonable)
        if text != self._sent_registry:
            self._sent_registry = text
            self.send(r)

    # ------------------------------------------------------------------- running --

    def _begin(self, mid):
        self._run = {"id": mid, "stdout": [], "stderr": [], "partial": {"stdout": "", "stderr": ""}}

    def _end(self, mid, ok, value=None, err=None):
        self._flush_partial()
        # what threads left without an end of line is not kept past a run
        with self._loose_lock:
            loose, self._loose = self._loose, {}
        for (_, stream), text in loose.items():
            if text.strip():
                self.log("error" if stream == "stderr" else "info", text)
        run = self._run or {"stdout": [], "stderr": []}
        self._run = None
        msg = {"type": "result", "id": mid, "ok": ok, "stdout": _cap("".join(run["stdout"])), "stderr": _cap("".join(run["stderr"]))}
        if ok and value is not None:
            msg["value"] = _json_value(value)
            msg["repr"] = _cap(_safe_repr(value), 20000)
        if err is not None:
            msg.update(err)
        self.send(msg)

    def _call(self, mid, fn, *args):
        """Runs a handler as a message's work: its output and error in the result."""
        self._begin(mid)
        try:
            fn(*args)
        except SystemExit as e:
            if e.code not in (None, 0):
                self._end(mid, False, err=_error_info(e, None))
                return
        except BaseException as e:  # noqa: B902 - a handler's SystemExit is its own failure
            self._end(mid, False, err=_error_info(e, None))
            return
        self._end(mid, True)

    def run(self, msg):
        mid = msg.get("id")
        self._begin(mid)
        try:
            if msg.get("file"):
                path = os.path.abspath(msg["file"])
                with open(path, encoding="utf-8-sig") as f:
                    src = f.read()
                name = path
                glob = {"__name__": "__main__", "__file__": path, "gear_comp": _gear_comp(), "args": msg.get("args")}
            else:
                src = msg.get("code") or ""
                first = max(1, int(msg.get("first_line") or 1))
                src = "\n" * (first - 1) + src
                self._count += 1
                name = "<script {}>".format(self._count)
                glob = self._session
                glob.setdefault("gear_comp", _gear_comp())
                if msg.get("args") is not None:
                    glob["args"] = msg.get("args")
            linecache.cache[name] = (len(src), None, src.splitlines(True), name)
            value = self._exec(src, name, glob)
        except SystemExit as e:
            # sys.exit() / sys.exit(0) ends a script early, not in error
            if e.code in (None, 0):
                self._end(mid, True)
            else:
                self._end(mid, False, err=_error_info(e, name if "name" in locals() else None))
            return
        except BaseException as e:  # noqa: B902 - SystemExit / KeyboardInterrupt in a script end only the script
            self._end(mid, False, err=_error_info(e, name if "name" in locals() else None))
            return
        self._end(mid, True, value=value)

    def _exec(self, src, name, glob):
        tree = ast.parse(src, name, "exec")
        last = None
        if tree.body and isinstance(tree.body[-1], ast.Expr):
            last = ast.Expression(tree.body.pop().value)
        exec(compile(tree, name, "exec"), glob)
        if last is not None:
            return eval(compile(last, name, "eval"), glob)
        return None

    def event(self, msg):
        name = msg.get("name")
        data = dict(msg.get("data") or {})
        data["event"] = name
        handlers = list(self._handlers.get(name, []))

        def all_handlers():
            failed = []
            for h in handlers:
                try:
                    h(dict(data))
                except BaseException as e:  # noqa: B902
                    failed.append(e)
            if failed:
                raise failed[0]

        self._call(msg.get("id"), all_handlers)

    def menu(self, msg):
        entry = self._menus.get(msg.get("menu"))
        if entry is None:
            self._end_unknown(msg.get("id"), "no menu entry {!r} in the script host (Scripts > Reload scripts registers them again)".format(msg.get("menu")))
            return
        self._call(msg.get("id"), entry[0])

    def panel_action(self, msg):
        p = self._panels.get(msg.get("panel"))
        if p is None:
            self._end_unknown(msg.get("id"), "no panel {!r} in the script host (Scripts > Reload scripts registers it again)".format(msg.get("panel")))
            return
        values = msg.get("values")
        if isinstance(values, dict):
            p.values.update(values)
        if p.on_action is None:
            self._begin(msg.get("id"))
            self._end(msg.get("id"), True)
            return
        self._call(msg.get("id"), p.on_action, msg.get("widget"), msg.get("value"), dict(p.values))

    def _end_unknown(self, mid, text):
        self._begin(mid)
        self._end(mid, False, err={"error": text})

    def handle(self, msg):
        kind = msg.get("type")
        if kind == "ping":
            self.send({"type": "pong"})
            return
        if kind == "run":
            self.run(msg)
        elif kind == "event":
            self.event(msg)
        elif kind == "menu":
            self.menu(msg)
        elif kind == "panel_action":
            self.panel_action(msg)
        else:
            self._end_unknown(msg.get("id"), "unknown message type {!r}".format(kind))
        self._send_registry_if_changed()


def _gear_comp():
    import gear_comp

    return gear_comp


def _cap(s, n=1000000):
    return s if len(s) <= n else s[:n] + "\n… ({} characters cut)".format(len(s) - n)


def _safe_repr(v):
    try:
        return repr(v)
    except Exception as e:
        return "<unprintable {}: {}>".format(type(v).__name__, e)


def _jsonable(o):
    if hasattr(o, "_gear_comp_id"):
        return o._gear_comp_id
    if hasattr(o, "tolist"):
        return o.tolist()
    if isinstance(o, (set, tuple)):
        return list(o)
    return repr(o)


def _json_value(v):
    """The value as JSON when it is plain data (else None: its repr carries it)."""
    try:
        json.loads(json.dumps(v, allow_nan=False, default=_strict))
        return json.loads(json.dumps(v, allow_nan=False, default=_strict))
    except (TypeError, ValueError, RecursionError):
        return None


def _strict(o):
    if hasattr(o, "_gear_comp_id"):
        return o._gear_comp_id
    if hasattr(o, "tolist") and hasattr(o, "dtype"):
        return o.tolist()
    if isinstance(o, (tuple, set)):
        return list(o)
    raise TypeError("not plain data")


def _error_info(e, name):
    """error, traceback (the user's frames, not the host's or the package's) and line."""
    tb = traceback.extract_tb(e.__traceback__)
    user = [f for f in tb if not os.path.abspath(f.filename).startswith(_PKG_DIR + os.sep) or f.filename.startswith("<")]
    # what ran before the code itself (compiling it: ast, exec) is not the user's
    first = next((k for k, f in enumerate(user) if name is not None and f.filename == name), None)
    if first is not None:
        user = user[first:]
    elif isinstance(e, SyntaxError) and name is not None and e.filename == name:
        user = []
    line = None
    for f in user:
        if name is not None and f.filename == name:
            line = f.lineno
    if isinstance(e, SyntaxError) and (name is None or e.filename == name):
        line = e.lineno
    text = "".join(traceback.format_exception_only(type(e), e)).strip()
    parts = []
    if user:
        parts.append("Traceback (most recent call last):\n")
        parts.extend(traceback.format_list(user))
    parts.extend(traceback.format_exception_only(type(e), e))
    # the error itself in one line (its last line: « NameError: name 'x' is not defined »)
    return {"error": text.splitlines()[-1] if text else type(e).__name__, "traceback": "".join(parts).rstrip("\n"), "line": line}


def main():
    """Runs the host on this process's stdin / stdout (see adam_engine::script_host)."""
    import gear_comp.ui

    # the protocol keeps the real stdout; anything else written to file 1 (C code, a
    # subprocess) goes to stderr, which Gear Comp reads as the host's log
    out = os.fdopen(os.dup(1), "w", encoding="utf-8", newline="\n")
    try:
        os.dup2(2, 1)
    except OSError:
        pass
    # and the real stdin, moved away from file 0, which reads nothing from now on. A library that
    # looks at file 0 as it loads (NumPy's, on Windows) would otherwise wait for the thread that
    # reads the messages below, for ever; and a script's input() would take a message
    messages = os.fdopen(os.dup(0), "rb")
    nothing = os.open(os.devnull, os.O_RDONLY)
    os.dup2(nothing, 0)
    os.close(nothing)
    host = Host(out)
    gear_comp.ui._HOST = host
    sys.stdout = _Capture(host, "stdout")
    sys.stderr = _Capture(host, "stderr")
    inbox = queue.Queue()

    def read():
        for line in io.TextIOWrapper(messages, encoding="utf-8"):
            line = line.strip()
            if not line:
                continue
            try:
                inbox.put(json.loads(line))
            except ValueError:
                host.log("error", "script host: unreadable message from Gear Comp: {}".format(line[:200]))
        inbox.put(None)

    threading.Thread(target=read, name="gear-comp-host-stdin", daemon=True).start()
    while True:
        msg = inbox.get()
        if msg is None:
            break
        try:
            host.handle(msg)
        except BaseException as e:  # noqa: B902 - the host keeps running whatever a message did
            try:
                host.send({"type": "result", "id": msg.get("id"), "ok": False, "error": "script host: {}".format(e), "stdout": "", "stderr": ""})
            except Exception:
                pass
    os._exit(0)


if __name__ == "__main__":
    main()
