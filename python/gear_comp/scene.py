"""Scene and Node: readable objects over the agent tools (each method is one or two tool calls).

    scene = gear_comp.Scene()
    scene.nodes()                         # every node, as Node objects
    scene.nodes(type="Read")              # by type (node_types names), name="plate" by name part
    read = scene["Read1"]                 # by name or id (KeyError when missing)
    grade = scene.insert_node(after=read, type="Grade", name="warm")   # in the flow after read
    blur = scene.create("Blur", inputs=[grade])                         # placed under its input
    scene.insert_after(grade, "Invert")   # the same as insert_node(after=grade, type="Invert")
    scene.connect(read, blur, input=1)    # read into blur's slot 1; scene.disconnect(blur, 1)
    scene.frame = 1010                    # set_frame; scene.frame reads it
    scene.selected                        # the nodes selected in the graph (Gear Comp's window)
    scene.select([grade]); scene.view(grade)

    grade["kind/ColorGrade/exposure"] = 0.5      # set_params with a JSON pointer (leading / optional)
    grade["kind/ColorGrade/exposure"]            # its current value (from node_details)
    grade.set({"kind/ColorGrade/exposure": 0.5, "kind/ColorGrade/saturation": 1.1})   # one call
    grade.details()                       # node_details: value, inputs, layers, size, help…
    grade.inputs                          # [Node or None per slot]
    grade.rename("warm_grade"); grade.disabled = True; grade.delete()
    grade.stats(); grade.stats(rect=[0, 0, 100, 100]); grade.pick(10, 20); grade.compare(read)
    grade.set_key("kind/ColorGrade/exposure", frame=1001, value=0.0)
    grade.set_expression("kind/ColorGrade/exposure", "sin(time) * 0.5")

A Node stands for its id wherever a tool wants one: gear_comp.tools.node_details(grade) works. Names
and types are those of the listing the Node came from; node.refresh() reads them again.
Nothing here caches the scene: each property asks Gear Comp, so what a script reads is current.
"""

from ._bridge import call


def _pointer(path):
    path = str(path)
    return path if path.startswith("/") else "/" + path


def _resolve(value, pointer):
    # a JSON pointer (RFC 6901) into a JSON value
    cur = value
    for raw in pointer.split("/")[1:]:
        key = raw.replace("~1", "/").replace("~0", "~")
        if isinstance(cur, list):
            try:
                cur = cur[int(key)]
            except (ValueError, IndexError):
                raise KeyError("no {} in this node's value (see node.details()['value'])".format(pointer))
        elif isinstance(cur, dict) and key in cur:
            cur = cur[key]
        else:
            raise KeyError("no {} in this node's value (see node.details()['value'])".format(pointer))
    return cur


def _id(n):
    if isinstance(n, Node):
        return n.id
    if isinstance(n, bool) or not isinstance(n, int):
        raise TypeError("a node (Node or integer id) is expected, not {!r}".format(n))
    return n


class Node:
    """One node of the scene, by id."""

    def __init__(self, id, name=None, type=None):
        self._gear_comp_id = int(id)
        self._name = name
        self._type = type

    @property
    def id(self):
        return self._gear_comp_id

    def _listing(self):
        d = self.details()
        self._name, self._type = d.get("name"), d.get("type")
        return d

    @property
    def name(self):
        if self._name is None:
            self._listing()
        return self._name

    @property
    def type(self):
        if self._type is None:
            self._listing()
        return self._type

    def refresh(self):
        """Reads the name and type again; returns the node."""
        self._listing()
        return self

    def details(self):
        """node_details: the full settings ("value"), inputs, layers, size, help."""
        return call("node_details", {"id": self.id})

    @property
    def value(self):
        """The node's settings as JSON (what set_params' pointers point into)."""
        return self.details()["value"]

    def __getitem__(self, path):
        return _resolve(self.value, _pointer(path))

    def __setitem__(self, path, value):
        self.set({path: value})

    def set(self, changes):
        """Several settings in one call: {pointer: value}."""
        return call("set_params", {"id": self.id, "changes": [{"path": _pointer(p), "value": v} for p, v in dict(changes).items()]})

    @property
    def inputs(self):
        """The node feeding each input slot (None for an empty one)."""
        return [Node(i["from"]) if i.get("from") is not None else None for i in self.details().get("inputs", [])]

    def input_names(self):
        return [i.get("name") for i in self.details().get("inputs", [])]

    def connect_input(self, slot, source):
        """`source` into input slot `slot` of this node."""
        return call("connect", {"from": _id(source), "to": self.id, "input": int(slot)})

    def disconnect(self, slot):
        return call("disconnect", {"to": self.id, "input": int(slot)})

    def rename(self, name):
        call("rename_node", {"id": self.id, "name": name})
        self._name = name
        return self

    @property
    def disabled(self):
        return bool(self.details().get("disabled"))

    @disabled.setter
    def disabled(self, flag):
        call("set_disabled", {"id": self.id, "disabled": bool(flag)})

    def delete(self):
        """Deletes the node (its main input goes on to what it fed)."""
        return call("delete_node", {"id": self.id})

    def stats(self, layer=None, rect=None):
        """image_stats of its image (rect: [x0, y0, x1, y1] full-resolution pixels, y down)."""
        a = {"id": self.id}
        if layer is not None:
            a["layer"] = layer
        if rect is not None:
            a["rect"] = list(rect)
        return call("image_stats", a)

    def compare(self, other, rect=None):
        """compare_images, this node as a and `other` as b."""
        a = {"a": self.id, "b": _id(other)}
        if rect is not None:
            a["rect"] = list(rect)
        return call("compare_images", a)

    def pick(self, x, y, layer=None):
        """The pixel at (x, y): [r, g, b, a]."""
        a = {"id": self.id, "x": int(x), "y": int(y)}
        if layer is not None:
            a["layer"] = layer
        return call("pick_pixel", a)["value"]

    def pixels(self, rect=None, frame=None, layer="rgba"):
        """Its pixels as a numpy array (see gear_comp.pixels)."""
        from .pixels import pixels

        return pixels(self, rect=rect, frame=frame, layer=layer)

    def set_key(self, path, frame, value):
        return call("set_key", {"id": self.id, "path": _pointer(path), "frame": frame, "value": value})

    def set_expression(self, path, expression):
        p = str(path)
        return call("set_expression", {"id": self.id, "path": _pointer(p) if "/" in p else p, "expression": expression})

    def remove_animation(self, path):
        p = str(path)
        return call("remove_animation", {"id": self.id, "path": _pointer(p) if "/" in p else p})

    def view(self):
        return call("view_node", {"id": self.id})

    def __eq__(self, other):
        return isinstance(other, Node) and other.id == self.id

    def __hash__(self):
        return hash(("gear_comp.Node", self.id))

    def __int__(self):
        return self.id

    def __index__(self):
        return self.id

    def __repr__(self):
        if self._name is None:
            return "<Node {}>".format(self.id)
        return "<Node {} {} ({})>".format(self.id, self._name, self._type)


def _node(d):
    return Node(d["id"], d.get("name"), d.get("type"))


class Scene:
    """The scene of the Gear Comp the script talks to (nothing is read until asked)."""

    def overview(self):
        """scene_overview: nodes, frame, viewed node, range, in / out."""
        return call("scene_overview")

    def nodes(self, type=None, name=None):
        """The nodes, optionally of a type and / or whose name contains `name`."""
        if type is None and name is None:
            return [_node(n) for n in self.overview()["nodes"]]
        a = {}
        if type is not None:
            a["type"] = type
        if name is not None:
            a["name"] = name
        return [_node(n) for n in call("find_nodes", a)]

    def node(self, key):
        """A node by id or exact name (KeyError when there is none)."""
        if isinstance(key, Node):
            return key
        if isinstance(key, int) and not isinstance(key, bool):
            for n in self.overview()["nodes"]:
                if n["id"] == key:
                    return _node(n)
            raise KeyError("no node with id {}".format(key))
        found = [n for n in call("find_nodes", {"name": str(key)}) if n.get("name") == key]
        if not found:
            raise KeyError("no node named {!r} (scene.nodes() lists them)".format(key))
        return _node(found[0])

    __getitem__ = node

    def __iter__(self):
        return iter(self.nodes())

    def __len__(self):
        return len(self.overview()["nodes"])

    def __contains__(self, key):
        try:
            self.node(key)
            return True
        except KeyError:
            return False

    def types(self):
        """Node types create / insert_node accept."""
        return call("node_types")

    def create(self, type, name=None, inputs=None, position=None):
        """A new node of `type`; inputs: source nodes by slot (None leaves one empty)."""
        a = {"type": type}
        if name is not None:
            a["name"] = name
        if inputs is not None:
            a["inputs"] = [None if i is None else _id(i) for i in inputs]
        if position is not None:
            a["position"] = list(position)
        r = call("create_node", a)
        return Node(r["id"], r.get("name"), type)

    def insert_node(self, after, type, name=None, only_into=None, inputs=None, changes=None):
        """A node of `type` right after `after`, in its flow (see the insert_node tool);
        changes: {pointer: value} applied to it at once."""
        a = {"type": type, "after": _id(after)}
        if name is not None:
            a["name"] = name
        if only_into is not None:
            a["only_into"] = _id(only_into)
        if inputs is not None:
            a["inputs"] = [None if i is None else _id(i) for i in inputs]
        if changes:
            a["changes"] = [{"path": _pointer(p), "value": v} for p, v in dict(changes).items()]
        r = call("insert_node", a)
        return Node(r["id"], r.get("name"), type)

    def insert_after(self, node, type, **kwargs):
        """insert_node(after=node, type=type, ...)."""
        return self.insert_node(node, type, **kwargs)

    def connect(self, source, target, input=0):
        return call("connect", {"from": _id(source), "to": _id(target), "input": int(input)})

    def disconnect(self, target, input):
        return call("disconnect", {"to": _id(target), "input": int(input)})

    def delete(self, node):
        return call("delete_node", {"id": _id(node)})

    def duplicate_tree(self, node, share_sources=False):
        """Copies the tree ending at `node`; returns the copy's output Node."""
        r = call("duplicate_tree", {"id": _id(node), "share_sources": bool(share_sources)})
        return Node(r["output"]) if r.get("output") is not None else None

    @property
    def frame(self):
        return self.overview()["frame"]

    @frame.setter
    def frame(self, f):
        call("set_frame", {"frame": int(f)})

    @property
    def range(self):
        """The shot's frame range (first, last) or None."""
        r = self.overview().get("range")
        return tuple(r) if r else None

    @property
    def in_out(self):
        r = self.overview().get("in_out")
        return tuple(r) if r else None

    @property
    def viewed(self):
        v = self.overview().get("viewed")
        return Node(v) if v is not None else None

    def view(self, node):
        return call("view_node", {"id": _id(node)})

    @property
    def selected(self):
        """The nodes selected in the graph (Gear Comp's window only)."""
        return [_node(n) for n in call("selected_nodes").get("selected", [])]

    def select(self, nodes):
        return call("select_nodes", {"ids": [_id(n) for n in nodes]})

    def note(self, text, near=None):
        """A lasting note in the graph, next to `near` (nodes)."""
        a = {"text": text}
        if near:
            a["near"] = [_id(n) for n in near]
        return call("add_note", a)

    def __repr__(self):
        return "<gear_comp.Scene>"
