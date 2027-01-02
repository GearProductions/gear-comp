"""The connection: calls through the bridge protocol, errors, finding Gear Comp through live.json."""

import json
import os
import shutil
import subprocess
import sys
import tempfile
import unittest

from fake_gear_comp import Env, FakeGearComp, ToolRefused

import gear_comp
from gear_comp import _bridge


class Calls(unittest.TestCase):
    def setUp(self):
        self.fake = FakeGearComp(
            {
                "scene_overview": lambda a: {"frame": 3, "nodes": []},
                "echo": lambda a: a,
                "refuse": lambda a: (_ for _ in ()).throw(ToolRefused("no node with this id")),
            }
        )
        self.env = Env(**self.fake.env())
        self.env.__enter__()

    def tearDown(self):
        self.env.__exit__()
        self.fake.close()

    def test_call_and_result(self):
        self.assertEqual(gear_comp.call("scene_overview"), {"frame": 3, "nodes": []})
        self.assertEqual(gear_comp.call("echo", {"a": 1}, b=[1, 2]), {"a": 1, "b": [1, 2]})
        self.assertEqual(self.fake.calls[-1], ("echo", {"a": 1, "b": [1, 2]}))

    def test_refusal_is_a_tool_error(self):
        with self.assertRaises(gear_comp.ToolError) as cm:
            gear_comp.call("refuse", {"id": 9})
        self.assertEqual(cm.exception.tool, "refuse")
        self.assertEqual(cm.exception.message, "no node with this id")
        self.assertEqual(str(cm.exception), "refuse: no node with this id")
        self.assertIsInstance(cm.exception, gear_comp.GearCompError)
        with self.assertRaises(gear_comp.ToolError):
            gear_comp.call("nope")

    def test_nodes_and_tuples_are_sent_as_json(self):
        self.assertEqual(gear_comp.call("echo", {"id": gear_comp.Node(4), "rect": (0, 1, 2, 3)}), {"id": 4, "rect": [0, 1, 2, 3]})
        with self.assertRaises(TypeError):
            gear_comp.call("echo", {"x": object()})

    def test_bad_token(self):
        with Env(GEAR_COMP_RELAY_TOKEN="wrong"):
            with self.assertRaises(gear_comp.ToolError) as cm:
                gear_comp.call("scene_overview")
            self.assertIn("bad token", str(cm.exception))

    def test_connected(self):
        self.assertTrue(gear_comp.connected())
        self.assertEqual(gear_comp.connection()["source"], "GEAR_COMP_RELAY_PORT")


class IsolatedSession(unittest.TestCase):
    """`gear-comp --home <dir>` (GEAR_COMP_HOME): the data and cache folders are the session's own."""

    def setUp(self):
        self.dir = tempfile.mkdtemp(prefix="gear_comp_py_home_")
        self.user = os.path.join(self.dir, "user")
        self.home = os.path.join(self.dir, "session")
        # the user's own folders, and a cache their environment names, all outside the session
        self.env = Env(GEAR_COMP_HOME=self.home, GEAR_COMP_CACHE=os.path.join(self.user, "cache"), LOCALAPPDATA=self.user,
                       XDG_DATA_HOME=self.user, XDG_CACHE_HOME=self.user, HOME=self.user)
        self.env.__enter__()

    def tearDown(self):
        self.env.__exit__()
        shutil.rmtree(self.dir, ignore_errors=True)

    def test_data_and_cache_folders_are_the_sessions(self):
        self.assertEqual(_bridge.data_dir(), os.path.join(self.home, "data"))
        self.assertEqual(_bridge.live_path(), os.path.join(self.home, "data", "live.json"))
        self.assertEqual(_bridge.cache_dir(), os.path.join(self.home, "cache"))

    def test_the_sessions_own_cache_setting_is_kept(self):
        mine = os.path.join(self.home, "cache", "elsewhere")
        os.environ["GEAR_COMP_CACHE"] = mine
        self.assertEqual(_bridge.cache_dir(), mine)


class LiveFile(unittest.TestCase):
    """Without GEAR_COMP_RELAY_PORT: the open Gear Comp's live.json in the data folder."""

    def setUp(self):
        self.dir = tempfile.mkdtemp(prefix="gear_comp_py_live_")
        # the data folder of every system pointed at the temporary one
        self.env = Env(GEAR_COMP_RELAY_PORT=None, GEAR_COMP_RELAY_TOKEN=None, GEAR_COMP_HOME=None, LOCALAPPDATA=self.dir, XDG_DATA_HOME=self.dir, HOME=self.dir)
        self.env.__enter__()
        self.live = _bridge.live_path()
        os.makedirs(os.path.dirname(self.live), exist_ok=True)

    def tearDown(self):
        self.env.__exit__()
        shutil.rmtree(self.dir, ignore_errors=True)

    def test_data_folder_matches_gear_comp(self):
        d = _bridge.data_dir()
        if sys.platform == "win32":
            self.assertEqual(d, os.path.join(self.dir, "GearComp"))
        elif sys.platform == "darwin":
            self.assertTrue(d.endswith(os.path.join("Library", "Application Support", "GearComp")))
        else:
            self.assertEqual(d, os.path.join(self.dir, "gear-comp"))

    def test_no_live_file(self):
        with self.assertRaises(gear_comp.NotConnected) as cm:
            gear_comp.call("scene_overview")
        self.assertIn("tick Assistant > Let external agents drive the scene", str(cm.exception))
        self.assertFalse(gear_comp.connected())

    def test_live_file_found(self):
        fake = FakeGearComp({"scene_overview": lambda a: {"frame": 1}}, token="tok")
        try:
            with open(self.live, "w") as f:
                json.dump({"port": fake.port, "token": "tok", "pid": os.getpid()}, f)
            self.assertEqual(gear_comp.call("scene_overview"), {"frame": 1})
            self.assertEqual(gear_comp.connection()["pid"], os.getpid())
        finally:
            fake.close()

    def test_dead_gear_comp(self):
        # a process that has ended
        p = subprocess.Popen([sys.executable, "-c", "pass"])
        p.wait()
        with open(self.live, "w") as f:
            json.dump({"port": 1, "token": "x", "pid": p.pid}, f)
        with self.assertRaises(gear_comp.NotConnected) as cm:
            gear_comp.connection()
        self.assertIn("no longer running", str(cm.exception))

    def test_nobody_listening(self):
        import socket

        s = socket.socket()
        s.bind(("127.0.0.1", 0))
        port = s.getsockname()[1]
        s.close()
        with open(self.live, "w") as f:
            json.dump({"port": port, "token": "x", "pid": os.getpid()}, f)
        with self.assertRaises(gear_comp.NotConnected) as cm:
            gear_comp.call("scene_overview")
        self.assertIn("Gear Comp unreachable", str(cm.exception))


if __name__ == "__main__":
    unittest.main()
