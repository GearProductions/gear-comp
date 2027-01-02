"""Pixels as numpy arrays, and arrays back into the scene (numpy needed: Gear Comp's Python has it).

    a = gear_comp.pixels(node)                          # H x W x C float32, scene-linear ACEScg
    a = gear_comp.pixels(node, rect=[0, 0, 256, 128])   # x0, y0, x1, y1 in full-resolution pixels, y down
    a = gear_comp.pixels(node, frame=1010, layer="depth")
    print(a.shape, a[..., :3].mean())
    n = gear_comp.show(a * 0.5, name="half")            # a new node in the scene showing the array

The array's first row is the top of the image (y down, as image_stats and pick_pixel count).
gear_comp.pixels goes through the tool export_pixels, which writes a .npy file into Gear Comp's cache folder;
the file is read, then removed. gear_comp.show writes the array as a .npy file in Gear Comp's cache folder
(<cache>/python) and calls import_pixels, which makes a node of it ({"id"} back, as a Node); the
file stays, the node reads it. Arrays: H x W (one channel) or H x W x C with C from 1 to 4,
any numeric type (converted to float32).

Both are for analysis and small images made in Python. Heavy per-pixel work belongs on the GPU:
an Expression node, or a Kernel node.
"""

import os
import time

from ._bridge import GearCompError, cache_dir, call


def _numpy():
    try:
        import numpy

        return numpy
    except ImportError:
        raise GearCompError("numpy is needed for gear_comp.pixels and gear_comp.show: use Gear Comp's own Python (it has numpy), or pip install numpy")


def _id(node):
    from .scene import Node

    if isinstance(node, Node):
        return node.id
    if isinstance(node, bool) or not isinstance(node, int):
        raise TypeError("a node (Node or integer id) is expected, not {!r}".format(node))
    return node


def pixels(node, rect=None, frame=None, layer="rgba"):
    """The pixels of `node` as a numpy float32 array (height, width, channels), top row first.

    rect: [x0, y0, x1, y1] in full-resolution pixels, y down, x1 and y1 excluded (as image_stats;
    default: the whole image); frame:
    another frame than the current one; layer: a layer of the node (node_details' "layers").
    """
    np = _numpy()
    a = {"id": _id(node)}
    if rect is not None:
        r = [int(v) for v in rect]
        if len(r) != 4 or r[2] <= r[0] or r[3] <= r[1]:
            raise ValueError("rect is [x0, y0, x1, y1] (full-resolution pixels, y down) with x1 > x0 and y1 > y0")
        a["rect"] = r
    if frame is not None:
        a["frame"] = int(frame)
    if layer is not None:
        a["layer"] = layer
    r = call("export_pixels", a)
    path = r["path"]
    try:
        arr = np.load(path)
    finally:
        try:
            os.remove(path)
        except OSError:
            pass
    want = (r.get("height"), r.get("width"), r.get("channels"))
    if None not in want and tuple(arr.shape) != tuple(want):
        raise GearCompError("export_pixels gave an array of shape {} where {} was announced".format(arr.shape, want))
    return arr


def show(array, name=None, x=None, y=None):
    """Makes a node of `array` (H x W or H x W x C, C 1 to 4) and returns it as a Node.

    name: the node's name; x, y: its place in the graph (default: next to the others).
    """
    np = _numpy()
    from .scene import Node

    a = np.asarray(array)
    if a.ndim == 2:
        a = a[:, :, None]
    if a.ndim != 3 or not 1 <= a.shape[2] <= 4 or a.shape[0] < 1 or a.shape[1] < 1:
        raise ValueError("gear_comp.show takes an H x W or H x W x C array with C from 1 to 4, not shape {}".format(a.shape))
    a = np.ascontiguousarray(a, dtype=np.float32)
    folder = os.path.join(cache_dir(), "python")
    os.makedirs(folder, exist_ok=True)
    stem = "".join(c if c.isalnum() or c in "-_" else "_" for c in (name or "array"))[:60]
    path = os.path.join(folder, "{}_{}_{}.npy".format(stem, os.getpid(), int(time.time() * 1000)))
    np.save(path, a)
    args = {"path": path}
    if name is not None:
        args["name"] = name
    if x is not None:
        args["x"] = x
    if y is not None:
        args["y"] = y
    r = call("import_pixels", args)
    return Node(r["id"], r.get("name", name))
