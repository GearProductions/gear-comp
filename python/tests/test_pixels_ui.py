"""gear_comp.pixels / gear_comp.show over export_pixels / import_pixels (needs numpy), and the panel checks."""

import os
import shutil
import tempfile
import unittest

from fake_gear_comp import Env, FakeGearComp

import gear_comp
from gear_comp import ui

try:
    import numpy as np
except ImportError:
    np = None


@unittest.skipIf(np is None, "numpy not installed")
class Pixels(unittest.TestCase):
    def setUp(self):
        self.dir = tempfile.mkdtemp(prefix="gear_comp_py_pixels_")
        self.imported = []

        def export(a):
            # a 3 x 4 RGBA gradient (top row first), or the asked rectangle of it
            h, w = 3, 4
            img = np.zeros((h, w, 4), np.float32)
            img[..., 0] = np.arange(w)[None, :]
            img[..., 1] = np.arange(h)[:, None]
            img[..., 3] = 1
            if "rect" in a:
                x0, y0, x1, y1 = a["rect"]
                img = img[y0:y1, x0:x1]
            p = os.path.join(self.dir, "px_{}.npy".format(len(os.listdir(self.dir))))
            np.save(p, img)
            return {"path": p, "width": img.shape[1], "height": img.shape[0], "channels": 4, "dtype": "float32"}

        def imp(a):
            self.imported.append((a, np.load(a["path"])))
            return {"id": 42, "name": a.get("name", "Array1")}

        self.fake = FakeGearComp({"export_pixels": export, "import_pixels": imp})
        self.env = Env(GEAR_COMP_CACHE=self.dir, GEAR_COMP_HOME=None, **self.fake.env())
        self.env.__enter__()

    def tearDown(self):
        self.env.__exit__()
        self.fake.close()
        shutil.rmtree(self.dir, ignore_errors=True)

    def test_pixels(self):
        a = gear_comp.pixels(gear_comp.Node(3))
        self.assertEqual(a.shape, (3, 4, 4))
        self.assertEqual(a.dtype, np.float32)
        self.assertEqual(a[0, 3, 0], 3.0)  # x = 3 on the top row
        self.assertEqual(a[2, 0, 1], 2.0)  # y = 2, bottom row
        self.assertEqual(self.fake.calls[-1], ("export_pixels", {"id": 3, "layer": "rgba"}))
        # the exchange file is removed once read
        self.assertFalse([f for f in os.listdir(self.dir) if f.startswith("px_")])
        b = gear_comp.pixels(3, rect=[1, 1, 3, 3], frame=5, layer="depth")
        self.assertEqual(b.shape, (2, 2, 4))
        self.assertEqual(self.fake.calls[-1][1], {"id": 3, "rect": [1, 1, 3, 3], "frame": 5, "layer": "depth"})
        with self.assertRaises(ValueError):
            gear_comp.pixels(3, rect=[0, 0, 0, 4])

    def test_show(self):
        n = gear_comp.show(np.ones((5, 6)), name="ones")
        self.assertEqual((n.id, n.name), (42, "ones"))
        args, arr = self.imported[-1]
        self.assertEqual(arr.shape, (5, 6, 1))
        self.assertEqual(arr.dtype, np.float32)
        self.assertTrue(args["path"].startswith(os.path.join(self.dir, "python")))
        with self.assertRaises(ValueError):
            gear_comp.show(np.ones((2, 2, 7)))


class PanelChecks(unittest.TestCase):
    def test_good_panel(self):
        ui.validate_widgets(
            [
                {"type": "label", "text": "Shot"},
                {"type": "button", "id": "go"},
                {"type": "number", "id": "gain", "min": 0, "max": 4, "value": 1},
                {"type": "combo", "id": "res", "options": ["full", "half"], "value": "half"},
                {"type": "row", "children": [{"type": "checkbox", "id": "b"}, {"type": "separator"}]},
            ]
        )

    def test_every_mistake_listed(self):
        with self.assertRaises(ValueError) as cm:
            ui.validate_widgets(
                [
                    {"type": "button"},
                    {"type": "number", "id": "n", "min": 2, "max": 1},
                    {"type": "number", "id": "m", "min": 0, "max": 1, "value": 3},
                    {"type": "button", "id": "dup"},
                    {"type": "row", "children": [{"type": "button", "id": "dup"}]},
                    {"type": "slider", "id": "s"},
                ]
            )
        text = str(cm.exception)
        for part in ("widget 1 (button): needs an “id”", "min 2 is above max 1", "value 3 is outside [0, 1]", "widget 5.1 (button “dup”): the id is used twice", "unknown type “slider”"):
            self.assertIn(part, text)

    def test_outside_the_host(self):
        self.assertIsNone(ui._HOST)
        with self.assertRaises(RuntimeError) as cm:
            gear_comp.menu("Tools/x", lambda: None)
        self.assertIn("script host", str(cm.exception))
        with self.assertRaises(ValueError):
            gear_comp.on("nope", print)
        with self.assertRaises(RuntimeError):
            gear_comp.panel("P", [{"type": "button", "id": "go"}])


if __name__ == "__main__":
    unittest.main()
