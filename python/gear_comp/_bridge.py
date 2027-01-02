"""The connection to Gear Comp: one tool call per TCP connection on 127.0.0.1.

The protocol is Gear Comp's bridge: a JSON line {"token", "tool", "args"} sent, a JSON line
{"ok": true, "result": ...} or {"ok": false, "error": "..."} back. Which Gear Comp: the one given by
GEAR_COMP_RELAY_PORT / GEAR_COMP_RELAY_TOKEN (scripts run by Gear Comp itself), else the open Gear Comp's live.json
(Assistant > Let external agents drive the scene).
"""

import json
import os
import socket
import sys
import tempfile

# Gear Comp waits up to 900 s for a call's answer (a render can be long): a little more here
DEFAULT_TIMEOUT = 930.0

HOW_TO_CONNECT = "open Gear Comp and tick Assistant > Let external agents drive the scene (scripts run inside Gear Comp need nothing)"


class GearCompError(Exception):
    """Something went wrong talking to Gear Comp."""


class NotConnected(GearCompError):
    """No Gear Comp to talk to: the message says what to do."""


class ToolError(GearCompError):
    """Gear Comp refused a tool call; `message` is Gear Comp's reason (it says what to do next)."""

    def __init__(self, tool, message):
        super().__init__("{}: {}".format(tool, message))
        self.tool = tool
        self.message = message


# shown as gear_comp.ToolError (where scripts catch them), not gear_comp._bridge.ToolError
for _cls in (GearCompError, NotConnected, ToolError):
    _cls.__module__ = "gear_comp"


def session_home():
    """The isolated session's folder (`gear-comp --home <dir>`, GEAR_COMP_HOME), or None.

    Its settings, data and caches are <dir>/config, <dir>/data and <dir>/cache, as in
    adam_core::platform: nothing of the user's own folders is read or written.
    """
    return os.environ.get("GEAR_COMP_HOME") or None


def data_dir():
    """Gear Comp's data folder on this machine (same as adam_core::platform::data_dir)."""
    session = session_home()
    if session:
        return os.path.join(session, "data")
    home = os.path.expanduser("~")
    if sys.platform == "win32":
        base = os.environ.get("LOCALAPPDATA")
        return os.path.join(base, "GearComp") if base else os.path.join(tempfile.gettempdir(), "GearComp")
    if sys.platform == "darwin":
        return os.path.join(home, "Library", "Application Support", "GearComp")
    xdg = os.environ.get("XDG_DATA_HOME", "")
    base = xdg if os.path.isabs(xdg) else os.path.join(home, ".local", "share")
    return os.path.join(base, "gear-comp")


def cache_dir():
    """Gear Comp's disk cache folder (same as adam_core::platform::cache_dir)."""
    env = os.environ.get("GEAR_COMP_CACHE")
    session = session_home()
    if session:
        # an isolated session: its own cache (the one its settings name, which Gear Comp hands its
        # scripts, when it lies in the session), never one the user's environment names
        inside = env and os.path.abspath(env).startswith(os.path.join(os.path.abspath(session), ""))
        return env if inside else os.path.join(session, "cache")
    if env:
        return env
    home = os.path.expanduser("~")
    if sys.platform == "win32":
        base = os.environ.get("LOCALAPPDATA")
        return os.path.join(base, "GearComp", "cache") if base else os.path.join(tempfile.gettempdir(), "gear-comp-cache")
    if sys.platform == "darwin":
        return os.path.join(home, "Library", "Caches", "GearComp")
    xdg = os.environ.get("XDG_CACHE_HOME", "")
    base = xdg if os.path.isabs(xdg) else os.path.join(home, ".cache")
    return os.path.join(base, "gear-comp")


def live_path():
    """The file the open Gear Comp writes while it lets external agents in."""
    return os.path.join(data_dir(), "live.json")


def _pid_alive(pid):
    """Whether process `pid` runs (True when it cannot be told)."""
    try:
        pid = int(pid)
    except (TypeError, ValueError):
        return True
    if pid <= 0:
        return True
    if sys.platform == "win32":
        try:
            import ctypes

            k32 = ctypes.windll.kernel32
            h = k32.OpenProcess(0x1000, False, pid)  # PROCESS_QUERY_LIMITED_INFORMATION
            if not h:
                # access denied means it exists; anything else: gone
                return ctypes.GetLastError() == 5
            try:
                code = ctypes.c_ulong()
                if not k32.GetExitCodeProcess(h, ctypes.byref(code)):
                    return True
                return code.value == 259  # STILL_ACTIVE
            finally:
                k32.CloseHandle(h)
        except Exception:
            return True
    try:
        os.kill(pid, 0)
    except ProcessLookupError:
        return False
    except Exception:
        return True
    return True


def connection():
    """Where the calls go: {"port", "token", "source", "pid"}; NotConnected when nowhere."""
    port = os.environ.get("GEAR_COMP_RELAY_PORT")
    if port:
        try:
            return {"port": int(port), "token": os.environ.get("GEAR_COMP_RELAY_TOKEN", ""), "source": "GEAR_COMP_RELAY_PORT", "pid": None}
        except ValueError:
            raise NotConnected("GEAR_COMP_RELAY_PORT is not a port number ({!r})".format(port))
    path = live_path()
    try:
        with open(path, encoding="utf-8") as f:
            live = json.load(f)
    except FileNotFoundError:
        raise NotConnected("no open Gear Comp lets agents in ({} not found): {}".format(path, HOW_TO_CONNECT))
    except (OSError, ValueError) as e:
        raise NotConnected("cannot read {} ({}): {}".format(path, e, HOW_TO_CONNECT))
    pid = live.get("pid")
    if pid is not None and not _pid_alive(pid):
        raise NotConnected("the Gear Comp that wrote {} (process {}) is no longer running: {}".format(path, pid, HOW_TO_CONNECT))
    if not live.get("port"):
        raise NotConnected("{} names no port: {}".format(path, HOW_TO_CONNECT))
    return {"port": int(live["port"]), "token": str(live.get("token", "")), "source": path, "pid": pid}


def connected():
    """True when there is a Gear Comp to talk to (it is not called)."""
    try:
        connection()
        return True
    except NotConnected:
        return False


def _jsonable(o):
    # Node objects stand for their id; numpy values for their Python values
    if hasattr(o, "_gear_comp_id"):
        return o._gear_comp_id
    if hasattr(o, "tolist"):
        return o.tolist()
    if hasattr(o, "item"):
        return o.item()
    if isinstance(o, (set, tuple)):
        return list(o)
    if isinstance(o, os.PathLike):
        return os.fspath(o)
    raise TypeError("{!r} cannot be sent to Gear Comp (numbers, strings, lists, dicts, nodes)".format(o))


def call(tool, args=None, timeout=None, **kwargs):
    """Runs tool `tool` in Gear Comp with `args` (a dict) and/or keyword arguments; returns its result.

    Raises ToolError when Gear Comp refuses (its message says why), NotConnected when there is no
    Gear Comp, GearCompError when the answer does not come within `timeout` seconds (default 930).
    """
    a = dict(args or {})
    a.update(kwargs)
    c = connection()
    line = json.dumps({"token": c["token"], "tool": tool, "args": a}, default=_jsonable) + "\n"
    try:
        s = socket.create_connection(("127.0.0.1", c["port"]), timeout=10)
    except OSError as e:
        raise NotConnected("Gear Comp unreachable on port {} ({}): {}".format(c["port"], e, HOW_TO_CONNECT))
    try:
        s.settimeout(timeout or DEFAULT_TIMEOUT)
        s.sendall(line.encode("utf-8"))
        buf = bytearray()
        while not buf.endswith(b"\n"):
            chunk = s.recv(1 << 16)
            if not chunk:
                break
            buf += chunk
    except socket.timeout:
        raise GearCompError("{}: no answer from Gear Comp within {:.0f} s".format(tool, timeout or DEFAULT_TIMEOUT))
    except OSError as e:
        raise GearCompError("{}: connection to Gear Comp lost ({})".format(tool, e))
    finally:
        s.close()
    if not buf:
        raise GearCompError("{}: Gear Comp closed the connection without answering".format(tool))
    try:
        reply = json.loads(buf.decode("utf-8"))
    except ValueError:
        raise GearCompError("{}: unreadable answer from Gear Comp".format(tool))
    if reply.get("ok"):
        return reply.get("result")
    raise ToolError(tool, reply.get("error") or "error")
