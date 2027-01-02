"""A fake Gear Comp for the tests: the bridge protocol on 127.0.0.1, tools answered by Python functions."""

import json
import os
import socket
import sys
import threading

HERE = os.path.dirname(os.path.abspath(__file__))
PACKAGE_DIR = os.path.dirname(HERE)
if PACKAGE_DIR not in sys.path:
    sys.path.insert(0, PACKAGE_DIR)


class ToolRefused(Exception):
    pass


class FakeGearComp:
    """Serves {"token","tool","args"} lines; `tools` maps a name to fn(args) -> result (raise
    ToolRefused(msg) to refuse). Every call is kept in `calls` as (tool, args)."""

    def __init__(self, tools=None, token="secret"):
        self.tools = dict(tools or {})
        self.token = token
        self.calls = []
        self._lock = threading.Lock()
        self._sock = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
        self._sock.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
        self._sock.bind(("127.0.0.1", 0))
        self._sock.listen(16)
        self.port = self._sock.getsockname()[1]
        self._stop = False
        self._thread = threading.Thread(target=self._serve, daemon=True)
        self._thread.start()

    def env(self):
        return {"GEAR_COMP_RELAY_PORT": str(self.port), "GEAR_COMP_RELAY_TOKEN": self.token}

    def _serve(self):
        while not self._stop:
            try:
                conn, _ = self._sock.accept()
            except OSError:
                return
            threading.Thread(target=self._one, args=(conn,), daemon=True).start()

    def _one(self, conn):
        with conn:
            buf = b""
            while not buf.endswith(b"\n"):
                chunk = conn.recv(65536)
                if not chunk:
                    return
                buf += chunk
            msg = json.loads(buf.decode("utf-8"))
            if msg.get("token") != self.token:
                reply = {"ok": False, "error": "bad token"}
            else:
                tool, args = msg.get("tool"), msg.get("args") or {}
                with self._lock:
                    self.calls.append((tool, args))
                fn = self.tools.get(tool)
                if fn is None:
                    reply = {"ok": False, "error": "unknown tool: {}".format(tool)}
                else:
                    try:
                        reply = {"ok": True, "result": fn(args)}
                    except ToolRefused as e:
                        reply = {"ok": False, "error": str(e)}
            conn.sendall((json.dumps(reply) + "\n").encode("utf-8"))

    def close(self):
        self._stop = True
        try:
            self._sock.close()
        except OSError:
            pass


class Env:
    """Environment variables set for a test, put back afterwards."""

    def __init__(self, **values):
        self.values = values
        self.saved = {}

    def __enter__(self):
        for k, v in self.values.items():
            self.saved[k] = os.environ.get(k)
            if v is None:
                os.environ.pop(k, None)
            else:
                os.environ[k] = v
        return self

    def __exit__(self, *exc):
        for k, v in self.saved.items():
            if v is None:
                os.environ.pop(k, None)
            else:
                os.environ[k] = v
