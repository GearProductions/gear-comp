"""`python -m gear_comp.selftest`: checks that this Python reaches Gear Comp, with a read-only round trip.

Prints where the calls go (GEAR_COMP_RELAY_PORT, or the open Gear Comp's live.json), the scene's node
count and frame from scene_overview, the round-trip time, and whether numpy is there (needed by
gear_comp.pixels / gear_comp.show). Exit code 0 when Gear Comp answered, 1 otherwise (the message says what to
do).
"""

import sys
import time


def run(out=None):
    out = out or sys.stdout
    import gear_comp
    from gear_comp import _bridge

    def say(*parts):
        print(*parts, file=out)

    say("gear_comp package {} in {} (Python {})".format(gear_comp.__version__, gear_comp.__path__[0], sys.version.split()[0]))
    try:
        c = _bridge.connection()
    except gear_comp.NotConnected as e:
        say("not connected:", e)
        return 1
    where = c["source"] if c["pid"] is None else "{} (Gear Comp process {})".format(c["source"], c["pid"])
    say("connection: port {} through {}".format(c["port"], where))
    t0 = time.perf_counter()
    try:
        ov = gear_comp.tools.scene_overview()
    except gear_comp.GearCompError as e:
        say("scene_overview failed:", e)
        return 1
    ms = (time.perf_counter() - t0) * 1000.0
    say("scene_overview: {} node(s), frame {}, range {}".format(len(ov.get("nodes", [])), ov.get("frame"), ov.get("range")))
    say("round trip: {:.1f} ms".format(ms))
    tools = [n for n in dir(gear_comp.tools) if not n.startswith("_")]
    say("tools: {} functions in gear_comp.tools".format(len(tools)))
    try:
        import numpy

        say("numpy {}: gear_comp.pixels and gear_comp.show available".format(numpy.__version__))
    except ImportError:
        say("numpy missing: gear_comp.pixels and gear_comp.show unavailable (Gear Comp's own Python has numpy)")
    say("ok")
    return 0


if __name__ == "__main__":
    sys.exit(run())
