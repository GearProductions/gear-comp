"""`python -m adam.selftest`: checks that this Python reaches Gear Comp, with a read-only round trip.

Prints where the calls go (ADAM_RELAY_PORT, or the open Gear Comp's live.json), the scene's node
count and frame from scene_overview, the round-trip time, and whether numpy is there (needed by
adam.pixels / adam.show). Exit code 0 when Gear Comp answered, 1 otherwise (the message says what to
do).
"""

import sys
import time


def run(out=None):
    out = out or sys.stdout
    import adam
    from adam import _bridge

    def say(*parts):
        print(*parts, file=out)

    say("adam package {} in {} (Python {})".format(adam.__version__, adam.__path__[0], sys.version.split()[0]))
    try:
        c = _bridge.connection()
    except adam.NotConnected as e:
        say("not connected:", e)
        return 1
    where = c["source"] if c["pid"] is None else "{} (Gear Comp process {})".format(c["source"], c["pid"])
    say("connection: port {} through {}".format(c["port"], where))
    t0 = time.perf_counter()
    try:
        ov = adam.tools.scene_overview()
    except adam.AdamError as e:
        say("scene_overview failed:", e)
        return 1
    ms = (time.perf_counter() - t0) * 1000.0
    say("scene_overview: {} node(s), frame {}, range {}".format(len(ov.get("nodes", [])), ov.get("frame"), ov.get("range")))
    say("round trip: {:.1f} ms".format(ms))
    tools = [n for n in dir(adam.tools) if not n.startswith("_")]
    say("tools: {} functions in adam.tools".format(len(tools)))
    try:
        import numpy

        say("numpy {}: adam.pixels and adam.show available".format(numpy.__version__))
    except ImportError:
        say("numpy missing: adam.pixels and adam.show unavailable (Gear Comp's own Python has numpy)")
    say("ok")
    return 0


if __name__ == "__main__":
    sys.exit(run())
