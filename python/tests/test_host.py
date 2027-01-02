"""The script host's protocol, with the host started as Gear Comp starts it (a separate Python)."""

import json
import os
import queue
import subprocess
import sys
import tempfile
import threading
import time
import unittest

from fake_gear_comp import PACKAGE_DIR, FakeGearComp

START = "import os, sys; sys.path.insert(0, os.environ['GEAR_COMP_PACKAGE_DIR']); import gear_comp.host; gear_comp.host.main()"


class HostProcess:
    def __init__(self, env):
        e = dict(os.environ)
        e.update(env)
        e["GEAR_COMP_PACKAGE_DIR"] = PACKAGE_DIR
        e["PYTHONIOENCODING"] = "utf-8"
        self.p = subprocess.Popen([sys.executable, "-I", "-u", "-c", START], stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=subprocess.PIPE, env=e)
        self.msgs = queue.Queue()
        self.stderr = []
        self.next = 1
        threading.Thread(target=self._read, daemon=True).start()
        threading.Thread(target=lambda: self.stderr.extend(l.decode("utf-8", "replace") for l in self.p.stderr), daemon=True).start()
        self.seen = []

    def _read(self):
        for line in self.p.stdout:
            line = line.strip()
            if line:
                self.msgs.put(json.loads(line.decode("utf-8")))

    def send(self, kind, **fields):
        mid = self.next
        self.next += 1
        fields.update({"type": kind, "id": mid})
        self.p.stdin.write((json.dumps(fields) + "\n").encode("utf-8"))
        self.p.stdin.flush()
        return mid

    def wait(self, pred, timeout=20):
        t0 = time.time()
        for m in self.seen:
            if pred(m):
                self.seen.remove(m)
                return m
        while time.time() - t0 < timeout:
            try:
                m = self.msgs.get(timeout=0.1)
            except queue.Empty:
                continue
            if pred(m):
                return m
            self.seen.append(m)
        raise AssertionError("no such message within {} s; seen {}; stderr {}".format(timeout, self.seen, "".join(self.stderr)))

    def result(self, mid, timeout=20):
        return self.wait(lambda m: m.get("type") == "result" and m.get("id") == mid, timeout)

    def run(self, code, **kw):
        return self.result(self.send("run", code=code, **kw))

    def close(self):
        try:
            self.p.stdin.close()
        except OSError:
            pass
        try:
            self.p.wait(timeout=5)
        except subprocess.TimeoutExpired:
            self.p.kill()


class Protocol(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        read = {"id": 0, "name": "Read1", "type": "Read"}
        cls.fake = FakeGearComp({"scene_overview": lambda a: {"frame": 12, "nodes": [read]}, "find_nodes": lambda a: [read]})
        cls.host = HostProcess(cls.fake.env())

    @classmethod
    def tearDownClass(cls):
        cls.host.close()
        cls.fake.close()

    def test_run_print_value_namespace(self):
        r = self.host.run("x = 2\nprint('hello', x)\nx * 21")
        self.assertTrue(r["ok"], r)
        self.assertEqual(r["stdout"], "hello 2\n")
        self.assertEqual(r["value"], 42)
        self.assertEqual(r["repr"], "42")
        out = self.host.wait(lambda m: m.get("type") == "output" and m.get("id") == r["id"])
        self.assertEqual(out["text"], "hello 2\n")
        # the namespace stays, gear_comp is imported
        r = self.host.run("x + 1, gear_comp.tools.scene_overview()['frame']")
        self.assertEqual(r["value"], [3, 12])
        r = self.host.run("gear_comp.Scene()['Read1']")
        self.assertTrue(r["ok"], r)
        # a Node's JSON value is its id
        self.assertEqual(r["value"], 0)
        self.assertEqual(r["repr"], "<Node 0 Read1 (Read)>")

    def test_errors_point_at_the_users_lines(self):
        r = self.host.run("a = 1\n\nb = a / 0", first_line=20)
        self.assertFalse(r["ok"])
        self.assertEqual(r["error"], "ZeroDivisionError: division by zero")
        self.assertEqual(r["line"], 22)
        self.assertIn("line 22", r["traceback"])
        self.assertIn("b = a / 0", r["traceback"])
        self.assertNotIn("host.py", r["traceback"])
        # a refused tool: Gear Comp's message, the user's line, not the package's frames
        r = self.host.run("gear_comp.tools.node_details(id=3)")
        self.assertEqual(r["error"], "gear_comp.ToolError: node_details: unknown tool: node_details")
        self.assertEqual(r["line"], 1)
        self.assertNotIn("_bridge.py", r["traceback"])
        r = self.host.run("def f(:\n  pass")
        self.assertFalse(r["ok"])
        self.assertIn("SyntaxError", r["error"])
        self.assertEqual(r["line"], 1)
        # compiling it (ast, exec) is not part of the user's traceback
        self.assertNotIn("ast.py", r["traceback"])
        r = self.host.run("import sys\nsys.exit(0)")
        self.assertTrue(r["ok"], r)

    def test_file_runs_in_its_own_namespace(self):
        with tempfile.NamedTemporaryFile("w", suffix=".py", delete=False, encoding="utf-8") as f:
            f.write("print(__name__, args)\nresult = 5\n")
        try:
            r = self.host.result(self.host.send("run", file=f.name, args={"shot": "sh010"}))
            self.assertTrue(r["ok"], r)
            self.assertEqual(r["stdout"], "__main__ {'shot': 'sh010'}\n")
            self.assertFalse(self.host.run("'result' in globals()")["value"])
        finally:
            os.remove(f.name)

    def test_menus_panels_events(self):
        code = """
calls = []
@gear_comp.menu("Pipeline/Publish shot", shortcut="Ctrl+Alt+P")
def publish():
    print("publishing")
    calls.append("menu")

def act(widget, value, values):
    calls.append((widget, value, values.get("comment")))
    p.update(status="clicked " + widget)

p = gear_comp.panel("Shot tools", [{"type": "label", "id": "status", "text": "idle"}, {"type": "text", "id": "comment"}, {"type": "button", "id": "go"}], on_action=act)

@gear_comp.on("frame_changed")
def frame(e):
    calls.append(("frame", e["frame"], e["event"]))

@gear_comp.on("node_created")
def boom(e):
    raise RuntimeError("handler failed")
"""
        r = self.host.run(code)
        self.assertTrue(r["ok"], r)
        reg = self.host.wait(lambda m: m.get("type") == "register" and m["menus"])
        self.assertEqual(reg["menus"], [{"id": "Pipeline/Publish shot", "path": "Pipeline/Publish shot", "shortcut": "Ctrl+Alt+P"}])
        self.assertEqual(reg["panels"][0]["title"], "Shot tools")
        self.assertEqual(reg["events"], ["frame_changed", "node_created"])
        r = self.host.result(self.host.send("menu", menu="Pipeline/Publish shot"))
        self.assertTrue(r["ok"], r)
        self.assertEqual(r["stdout"], "publishing\n")
        r = self.host.result(self.host.send("panel_action", panel="Shot tools", widget="go", value=None, values={"comment": "v2", "status": "idle"}))
        self.assertTrue(r["ok"], r)
        upd = self.host.wait(lambda m: m.get("type") == "panel_update")
        self.assertEqual(upd, {"type": "panel_update", "panel": "Shot tools", "values": {"status": "clicked go"}})
        r = self.host.result(self.host.send("event", name="frame_changed", data={"frame": 1001}))
        self.assertTrue(r["ok"], r)
        r = self.host.result(self.host.send("event", name="node_created", data={"ids": [3]}))
        self.assertFalse(r["ok"])
        self.assertIn("RuntimeError: handler failed", r["error"])
        self.assertIn('raise RuntimeError("handler failed")', r["traceback"])
        self.assertEqual(self.host.run("calls")["value"], ["menu", ["go", None, "v2"], ["frame", 1001, "frame_changed"]])
        r = self.host.result(self.host.send("menu", menu="Nope"))
        self.assertIn("Reload scripts", r["error"])
        # a bad panel is refused in the script, with every reason
        r = self.host.run("gear_comp.panel('Bad', [{'type': 'button'}])")
        self.assertIn("needs an “id”", r["error"] + r.get("traceback", ""))

    def test_handlers_of_two_scripts_both_run(self):
        # two script files each with a handler of the same name, and two lambdas of one script:
        # every one runs (a file run twice still keeps its handler once)
        files = []
        try:
            for tag in ("A", "B"):
                with tempfile.NamedTemporaryFile("w", suffix=".py", delete=False, encoding="utf-8") as f:
                    f.write("import builtins\ndef done(e):\n    builtins._gear_comp_seen.append(('%s', e['frame']))\ngear_comp.on('render_frame_done', done)\n" % tag)
                files.append(f.name)
            self.assertTrue(self.host.run("import builtins\nbuiltins._gear_comp_seen = []")["ok"])
            for name in files + files[:1]:
                r = self.host.result(self.host.send("run", file=name))
                self.assertTrue(r["ok"], r)
            r = self.host.run("gear_comp.on('render_started', lambda e: builtins._gear_comp_seen.append('one'))\ngear_comp.on('render_started', lambda e: builtins._gear_comp_seen.append('two'))")
            self.assertTrue(r["ok"], r)
            self.assertTrue(self.host.result(self.host.send("event", name="render_frame_done", data={"frame": 7}))["ok"])
            self.assertTrue(self.host.result(self.host.send("event", name="render_started", data={}))["ok"])
            seen = self.host.run("builtins._gear_comp_seen")["value"]
            files_seen, lambdas_seen = sorted(s for s in seen if isinstance(s, list)), [s for s in seen if isinstance(s, str)]
            self.assertEqual((files_seen, lambdas_seen), ([["A", 7], ["B", 7]], ["one", "two"]))
        finally:
            self.host.run("gear_comp.ui.off('render_frame_done')\ngear_comp.ui.off('render_started')")
            for name in files:
                os.remove(name)

    def test_file_0_does_not_wait_for_messages(self):
        """Libraries look at file 0 as they load (NumPy's on Windows): it must answer at once, and hold nothing."""
        look = "import ctypes, sys\nif sys.platform == 'win32':\n    k = ctypes.windll.kernel32\n    k.GetStdHandle.restype = ctypes.c_void_p\n    k.GetFileType(ctypes.c_void_p(k.GetStdHandle(-10)))\n"
        r = self.host.run(look + "import os\n[len(os.read(0, 10)), sys.stdin.read()]")
        self.assertTrue(r["ok"], r)
        self.assertEqual(r["value"], [0, ""])
        # and the messages still come
        self.assertEqual(self.host.run("6 * 7")["value"], 42)

    def test_log_and_ping(self):
        r = self.host.run("gear_comp.log('half done', 3, level='warning')")
        self.assertTrue(r["ok"])
        m = self.host.wait(lambda m: m.get("type") == "log" and "half done" in m.get("text", ""))
        self.assertEqual((m["level"], m["text"]), ("warning", "half done 3"))
        self.host.p.stdin.write(b'{"type": "ping"}\n')
        self.host.p.stdin.flush()
        self.host.wait(lambda m: m.get("type") == "pong")

    def test_thread_print_one_log_line(self):
        # a print from a thread (its output goes to the log) is one log line, not one per write; a
        # write without its end of line comes out at a flush, or when the run ends
        code = "import sys, threading\n" "def work():\n" "    print('thread frame', 12, 'done')\n" "    sys.stdout.write('thread tail')\n" "    sys.stdout.flush()\n" "    sys.stdout.write('thread rest')\n" "t = threading.Thread(target=work)\nt.start(); t.join()"
        self.assertTrue(self.host.run(code)["ok"])
        for want in ("thread frame 12 done", "thread tail", "thread rest"):
            m = self.host.wait(lambda m: m.get("type") == "log" and "thread" in m.get("text", ""))
            self.assertEqual(m["text"], want)


if __name__ == "__main__":
    unittest.main()
