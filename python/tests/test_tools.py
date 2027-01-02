"""The generated tool functions and the Scene / Node objects, against a fake Gear Comp."""

import inspect
import os
import unittest

from fake_gear_comp import Env, FakeGearComp, ToolRefused

import gear_comp


class GeneratedTools(unittest.TestCase):
    def test_signatures_follow_the_schemas(self):
        sig = inspect.signature(gear_comp.tools.node_details)
        self.assertEqual(list(sig.parameters), ["id"])
        self.assertIs(sig.parameters["id"].default, inspect.Parameter.empty)
        # a Python keyword gets a trailing underscore
        self.assertEqual(list(inspect.signature(gear_comp.tools.connect).parameters), ["from_", "to", "input"])
        # optional arguments are keyword-only, None by default
        p = inspect.signature(gear_comp.tools.image_stats).parameters
        self.assertEqual(p["layer"].kind, inspect.Parameter.KEYWORD_ONLY)
        self.assertIsNone(p["layer"].default)
        self.assertIn("in_", inspect.signature(gear_comp.tools.set_in_out).parameters)
        # the description is the docstring
        self.assertIn("Full settings of a node", gear_comp.tools.node_details.__doc__)
        self.assertIn("id (integer, required)", gear_comp.tools.node_details.__doc__)
        # run_python is the host itself: not a function
        self.assertFalse(hasattr(gear_comp.tools, "run_python"))
        self.assertTrue(hasattr(gear_comp.tools, "scripting_reference"))

    def test_stubs_list_the_same_functions(self):
        here = os.path.join(os.path.dirname(gear_comp.__file__))
        with open(os.path.join(here, "tools.pyi"), encoding="utf-8") as f:
            stub = f.read()
        public = [n for n, f in vars(gear_comp.tools).items() if inspect.isfunction(f) and not n.startswith("_")]
        self.assertGreater(len(public), 35)
        for n in public:
            self.assertIn("\ndef {}(".format(n), stub)

    def test_calls_send_the_tool_names_and_drop_missing_arguments(self):
        fake = FakeGearComp({"connect": lambda a: {"ok": True}, "set_in_out": lambda a: a, "image_stats": lambda a: {"r": {"mean": 0.5}}})
        try:
            with Env(**fake.env()):
                gear_comp.tools.connect(1, 2, 0)
                gear_comp.tools.connect(from_=3, to=4, input=1)
                self.assertEqual(gear_comp.tools.set_in_out(in_=10), {"in": 10})
                gear_comp.tools.image_stats(gear_comp.Node(5))
            self.assertEqual(fake.calls[0], ("connect", {"from": 1, "to": 2, "input": 0}))
            self.assertEqual(fake.calls[1], ("connect", {"from": 3, "to": 4, "input": 1}))
            self.assertEqual(fake.calls[3], ("image_stats", {"id": 5}))
        finally:
            fake.close()


def scene_tools(state):
    """A tiny scene: nodes {id: {name, type, value, inputs}}."""

    def overview(a):
        return {"frame": state["frame"], "range": [1, 10], "in_out": None, "viewed": None, "nodes": [{"id": i, "name": n["name"], "type": n["type"], "inputs": n["inputs"]} for i, n in state["nodes"].items()]}

    def find(a):
        out = []
        for i, n in state["nodes"].items():
            if "type" in a and n["type"].lower() != a["type"].lower():
                continue
            if "name" in a and a["name"].lower() not in n["name"].lower():
                continue
            out.append({"id": i, "name": n["name"], "type": n["type"]})
        return out

    def details(a):
        n = state["nodes"].get(a["id"])
        if n is None:
            raise ToolRefused("no node with this id")
        return {"id": a["id"], "name": n["name"], "type": n["type"], "value": n["value"], "inputs": [{"slot": k, "name": "in", "from": f} for k, f in enumerate(n["inputs"])], "disabled": False}

    def set_params(a):
        n = state["nodes"][a["id"]]
        for c in a["changes"]:
            parts = c["path"].strip("/").split("/")
            cur = n["value"]
            for p in parts[:-1]:
                cur = cur[p]
            if parts[-1] not in cur:
                raise ToolRefused("path not found: {} (see node_details)".format(c["path"]))
            cur[parts[-1]] = c["value"]
        return {"ok": True}

    def insert(a):
        i = max(state["nodes"]) + 1
        state["nodes"][i] = {"name": a.get("name", a["type"] + "1"), "type": a["type"], "value": {"kind": {}}, "inputs": [a["after"]]}
        return {"id": i, "name": state["nodes"][i]["name"]}

    def set_frame(a):
        state["frame"] = a["frame"]
        return {"frame": a["frame"]}

    return {"scene_overview": overview, "find_nodes": find, "node_details": details, "set_params": set_params, "insert_node": insert, "set_frame": set_frame}


class SceneObjects(unittest.TestCase):
    def setUp(self):
        self.state = {
            "frame": 1,
            "nodes": {
                0: {"name": "Read1", "type": "Read", "value": {"kind": {"Read": {"path": "a.exr"}}}, "inputs": []},
                1: {"name": "Grade1", "type": "Grade", "value": {"kind": {"ColorGrade": {"exposure": 0.0, "mixer": [[1, 2, 3]]}}}, "inputs": [0]},
            },
        }
        self.fake = FakeGearComp(scene_tools(self.state))
        self.env = Env(**self.fake.env())
        self.env.__enter__()

    def tearDown(self):
        self.env.__exit__()
        self.fake.close()

    def test_nodes_and_lookup(self):
        scene = gear_comp.Scene()
        self.assertEqual([n.name for n in scene.nodes()], ["Read1", "Grade1"])
        self.assertEqual([n.id for n in scene.nodes(type="Read")], [0])
        self.assertEqual(scene["Grade1"].id, 1)
        self.assertEqual(scene[0].name, "Read1")
        self.assertEqual(len(scene), 2)
        self.assertIn("Read1", scene)
        with self.assertRaises(KeyError):
            scene["Nope"]
        self.assertEqual(repr(scene[1]), "<Node 1 Grade1 (Grade)>")

    def test_settings_through_pointers(self):
        g = gear_comp.Scene()["Grade1"]
        g["kind/ColorGrade/exposure"] = 0.5
        self.assertEqual(self.fake.calls[-1], ("set_params", {"id": 1, "changes": [{"path": "/kind/ColorGrade/exposure", "value": 0.5}]}))
        self.assertEqual(g["/kind/ColorGrade/exposure"], 0.5)
        self.assertEqual(g["kind/ColorGrade/mixer/0/2"], 3)
        with self.assertRaises(KeyError):
            g["kind/ColorGrade/nope"]
        with self.assertRaises(gear_comp.ToolError) as cm:
            g["kind/ColorGrade/nope"] = 1
        self.assertIn("path not found", str(cm.exception))
        g.set({"kind/ColorGrade/exposure": 1.0, "kind/ColorGrade/mixer": [[0, 0, 0]]})
        self.assertEqual(len(self.fake.calls[-1][1]["changes"]), 2)

    def test_insert_inputs_frame(self):
        scene = gear_comp.Scene()
        read = scene["Read1"]
        n = scene.insert_node(after=read, type="Blur", name="soft")
        self.assertEqual(self.fake.calls[-1], ("insert_node", {"type": "Blur", "after": 0, "name": "soft"}))
        self.assertEqual(n.name, "soft")
        self.assertEqual(scene.insert_after(n, "Invert").type, "Invert")
        self.assertEqual(scene["Grade1"].inputs, [read])
        scene.frame = 7
        self.assertEqual(scene.frame, 7)
        self.assertEqual(scene.range, (1, 10))


if __name__ == "__main__":
    unittest.main()
