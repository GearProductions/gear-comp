"""GearCaustics (Gear Comp) - python environment for the bake engine.

The engine runs in Gear Comp's own python (runtime/python in Gear Comp's folder), in a
subprocess started by Gear Comp: USD (pxr, from Pixar's usd-core) and numpy are
installed there. Nothing else is needed on the workstation.
"""
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
# Gear Comp passes its own choice (GEARCAUSTICS_LOCAL), the same on every system
LOCAL_ROOT = os.environ.get("GEARCAUSTICS_LOCAL") or os.path.join(os.environ.get("LOCALAPPDATA", os.path.expanduser("~")), "GearCaustics")


def setup():
    if HERE not in sys.path:
        sys.path.insert(0, HERE)


def numpy_missing_message():
    return ("numpy is missing from Gear Comp's python (%s): reinstall Gear Comp." % sys.executable)
