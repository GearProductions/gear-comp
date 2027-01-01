"""USD camera reading for Gear Comp (Camera node), run with a Python that has USD (pxr).

usage: python usd_camera.py list <scene.usd>
       python usd_camera.py read <scene.usd> <camera prim path>
       python usd_camera.py meshes <scene.usd>

Prints JSON on stdout.
list: {"cameras": [prim paths], "start": s, "end": e, "fps": f, "up": "Y" or "Z"}.
read: {"samples": [{"frame", "world", "focal", "haperture", "vaperture", "hoffset",
"voffset", "near", "far", "fstop", "focus_distance"}]}: one sample per frame of the stage range
when the camera (or one of its parents) is animated, a focus pull included, else one sample. "world": camera to world, 16 values, row
major, column-vector convention (translation in the last column). A Z-up stage is turned
to Y up. Lens values are those of the file (focal length and apertures in the same unit; the
focus distance in scene units; an f-stop of 0, USD's default, means no depth of field).
meshes: {"meshes": [prim paths], "proxy": [bool per mesh], "up": "Y" or "Z"}. A proxy: purpose
"proxy", or "proxy" in its path (any case).
"""
import json
import os
import sys

nd = os.path.dirname(sys.executable)
sys.path.insert(0, os.path.join(nd, "FnUSD", "lib", "python"))
for d in (nd, os.path.join(nd, "FnUSD", "lib")):
    if os.path.isdir(d):
        if os.name == "nt":
            os.add_dll_directory(d)
        os.environ["PATH"] = d + os.pathsep + os.environ.get("PATH", "")

from pxr import Usd, UsdGeom  # noqa: E402


def time_varying(prim):
    """The camera or one of its parents changes over time."""
    cam = UsdGeom.Camera(prim)
    for a in (cam.GetFocalLengthAttr(), cam.GetHorizontalApertureAttr(), cam.GetVerticalApertureAttr(),
              cam.GetHorizontalApertureOffsetAttr(), cam.GetVerticalApertureOffsetAttr(), cam.GetClippingRangeAttr(),
              cam.GetFStopAttr(), cam.GetFocusDistanceAttr()):
        if a and a.ValueMightBeTimeVarying():
            return True
    p = prim
    while p and p.IsValid() and not p.IsPseudoRoot():
        x = UsdGeom.Xformable(p)
        if x and x.TransformMightBeTimeVarying():
            return True
        p = p.GetParent()
    return False


def main():
    mode, path = sys.argv[1], sys.argv[2]
    stage = Usd.Stage.Open(path)
    if stage is None:
        sys.exit("cannot open " + path)
    start, end = stage.GetStartTimeCode(), stage.GetEndTimeCode()
    up = UsdGeom.GetStageUpAxis(stage)
    if mode == "meshes":
        prims = [p for p in stage.Traverse() if p.IsA(UsdGeom.Mesh)]
        meshes = [str(p.GetPath()) for p in prims]
        proxy = [UsdGeom.Imageable(p).ComputePurpose() == "proxy" or "proxy" in m.lower() for p, m in zip(prims, meshes)]
        print(json.dumps({"meshes": meshes, "proxy": proxy, "up": up}))
        return
    if mode == "list":
        cams = [str(p.GetPath()) for p in stage.Traverse() if p.IsA(UsdGeom.Camera)]
        print(json.dumps({"cameras": cams, "start": start, "end": end, "fps": stage.GetTimeCodesPerSecond(), "up": up}))
        return
    prim = stage.GetPrimAtPath(sys.argv[3])
    if not prim or not prim.IsA(UsdGeom.Camera):
        sys.exit("no camera at " + sys.argv[3])
    cam = UsdGeom.Camera(prim)
    if time_varying(prim) and end > start:
        frames = range(int(round(start)), int(round(end)) + 1)
    else:
        frames = [int(round(start)) if stage.HasAuthoredTimeCodeRange() else 1]
    samples = []
    for f in frames:
        t = Usd.TimeCode(f)
        gc = cam.GetCamera(t)
        m = gc.transform  # row-vector convention: transpose
        world = [[m[c][r] for c in range(4)] for r in range(4)]
        if up == "Z":
            # Z up → Y up: (x, y, z) → (x, z, −y), applied after the camera's placement
            world = [world[0], world[2], [-v for v in world[1]], world[3]]
        rng = gc.clippingRange
        samples.append({
            "frame": f,
            "world": [v for row in world for v in row],
            "focal": gc.focalLength,
            "haperture": gc.horizontalAperture,
            "vaperture": gc.verticalAperture,
            "hoffset": gc.horizontalApertureOffset,
            "voffset": gc.verticalApertureOffset,
            "near": rng.min,
            "far": rng.max,
            "fstop": gc.fStop,
            "focus_distance": gc.focusDistance,
        })
    print(json.dumps({"samples": samples}))


main()
