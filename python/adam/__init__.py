"""Python for Gear Comp: the agent tools as Python functions, plus objects, pixels and interface.

Every action goes through Gear Comp's agent tools (the same ones the assistant, MCP clients and
`gear-comp --call` use), so a script does exactly what an agent could, with the same messages.

    import adam
    scene = adam.Scene()
    for read in scene.nodes(type="Read"):
        grade = scene.insert_node(after=read, type="Grade", name=read.name + "_grade")
        grade["kind/ColorGrade/exposure"] = 0.5   # a JSON pointer into node_details' value
    print(adam.tools.image_stats(id=grade.id)["luminance_mean"])

What is there:
- adam.tools.<tool>(...): one function per tool, generated from Gear Comp's tool list (signature and
  description; help(adam.tools.node_details)). Results are the tools' JSON as Python values.
- adam.call(tool, args=None, **kwargs): the generic call.
- adam.Scene(), adam.Node: readable objects over the tools (scripting_reference topic "scene").
- adam.pixels(node, rect=None, frame=None, layer="rgba") -> numpy array (H x W x C float32, top
  row first) and adam.show(array, name=None) -> Node (topic "pixels"; needs numpy).
- adam.menu, adam.panel, adam.on, adam.log: Scripts menu entries, declarative panels, events and
  log lines; only inside Gear Comp's script host (topic "ui").
- Errors: adam.ToolError (Gear Comp refused a call: its message says why and what to do),
  adam.NotConnected (no Gear Comp to talk to), both adam.AdamError.

Where the calls go: inside Gear Comp (Script Editor, run_python, startup scripts, menu entries, farm
hooks) scripts reach their own Gear Comp through a private connection (ADAM_RELAY_PORT /
ADAM_RELAY_TOKEN), with nothing to set up. From a terminal or another program, the open Gear Comp is
found through live.json in Gear Comp's data folder, written while Assistant > Let external agents drive the
scene is ticked. `python -m adam.selftest` checks the connection with a read-only round trip.

The package is pure Python (3.9 or newer, standard library only; numpy for pixels). Gear Comp ships
it in <install>/python: put that folder on sys.path (or PYTHONPATH) to use it from another
Python.
"""

from ._bridge import AdamError, NotConnected, ToolError, call, connected, connection
from . import tools
from .scene import Node, Scene
from .pixels import pixels, show
from .ui import Panel, log, menu, on, panel

__version__ = "1.0"

__all__ = [
    "AdamError",
    "NotConnected",
    "ToolError",
    "call",
    "connected",
    "connection",
    "tools",
    "Node",
    "Scene",
    "pixels",
    "show",
    "Panel",
    "log",
    "menu",
    "on",
    "panel",
]
