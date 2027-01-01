"""USD mesh reading for Gear Comp (ReadGeo node), one file per mesh, run with a Python that has USD
(pxr) and numpy.

usage: python usd_geo.py <scene.usd> <frame> <uv set> <job file>
       python usd_geo.py <scene.usd> --serve

Job file: one line per mesh, "<mesh prim path>\t<output file>". Each output file, little
endian: u32 triangle count n, then n × 9 float32 (the 3 corners, world coordinates in the
stage's axes), then n × 6 float32 (their UVs; zero without the UV set). Polygons are cut in
fans. Written under a temporary name, then renamed (a reader never sees a partial file).

--serve: the scene stays open and commands are read on stdin, one per line (answers on
stdout): "list" gives {"meshes": [paths], "proxy": [bools], "up": "Y" or "Z"} as one JSON line
(a proxy: purpose "proxy", or "proxy" in its path, any case); "mesh\t<frame>\t<uv set>\t<path>\t
<output file>" writes one mesh and answers "ok <path> <n>" or "err <message>". First line
answered: "ready", or "err <message>".
"""
import json
import os
import struct
import sys

nd = os.path.dirname(sys.executable)
sys.path.insert(0, os.path.join(nd, "FnUSD", "lib", "python"))
for d in (nd, os.path.join(nd, "FnUSD", "lib")):
    if os.path.isdir(d):
        if os.name == "nt":
            os.add_dll_directory(d)
        os.environ["PATH"] = d + os.pathsep + os.environ.get("PATH", "")

import numpy as np  # noqa: E402
from pxr import Usd, UsdGeom  # noqa: E402


def mesh_triangles(prim, time, uv_name):
    mesh = UsdGeom.Mesh(prim)
    pts = mesh.GetPointsAttr().Get(time)
    counts = mesh.GetFaceVertexCountsAttr().Get(time)
    idx = mesh.GetFaceVertexIndicesAttr().Get(time)
    if pts is None or counts is None or idx is None or len(pts) == 0 or len(counts) == 0:
        return np.zeros((0, 3, 3), np.float32), np.zeros((0, 3, 2), np.float32)
    pts = np.asarray(pts, np.float64)
    counts = np.asarray(counts, np.int64)
    idx = np.asarray(idx, np.int64)
    # world placement (row-vector convention)
    xf = np.array(UsdGeom.Xformable(prim).ComputeLocalToWorldTransform(time), np.float64)
    wp = pts @ xf[:3, :3] + xf[3, :3]
    # fans: face f with k corners gives k - 2 triangles (0, t, t + 1)
    k = np.maximum(counts - 2, 0)
    starts = np.cumsum(counts) - counts
    face = np.repeat(np.arange(len(counts)), k)
    first = np.repeat(np.cumsum(k) - k, k)
    t = np.arange(len(face)) - first + 1
    c0 = starts[face]
    corners = np.stack([c0, c0 + t, c0 + t + 1], axis=1)
    ok = corners.max(axis=1) < len(idx) if len(corners) else np.zeros(0, bool)
    corners, face = corners[ok], face[ok]
    verts = idx[corners]
    verts = np.clip(verts, 0, len(wp) - 1)
    p = wp[verts].astype(np.float32)
    uv = np.zeros((len(corners), 3, 2), np.float32)
    pv = UsdGeom.PrimvarsAPI(prim).GetPrimvar(uv_name)
    if pv and pv.HasValue():
        vals = pv.Get(time)
        if vals is not None and len(vals):
            vals = np.asarray(vals, np.float32).reshape(-1, 2)
            interp = pv.GetInterpolation()
            if interp == "faceVarying":
                key = corners
            elif interp in ("vertex", "varying"):
                key = verts
            elif interp == "uniform":
                key = np.repeat(face[:, None], 3, axis=1)
            else:
                key = np.zeros_like(corners)
            if pv.IsIndexed():
                ind = pv.GetIndices(time)
                if ind is not None and len(ind):
                    key = np.asarray(ind, np.int64)[np.clip(key, 0, len(ind) - 1)]
            uv = vals[np.clip(key, 0, len(vals) - 1)]
    return p, uv


def write_mesh(stage, path, time, uv_name, dst):
    prim = stage.GetPrimAtPath(path)
    if prim and prim.IsValid() and prim.IsA(UsdGeom.Mesh):
        p, uv = mesh_triangles(prim, time, uv_name)
    else:
        p, uv = np.zeros((0, 3, 3), np.float32), np.zeros((0, 3, 2), np.float32)
    tmp = "%s.%d.part" % (dst, os.getpid())
    with open(tmp, "wb") as f:
        f.write(struct.pack("<I", len(p)))
        f.write(np.ascontiguousarray(p, "<f4").tobytes())
        f.write(np.ascontiguousarray(uv, "<f4").tobytes())
    os.replace(tmp, dst)
    return len(p)


def serve(usd):
    try:
        stage = Usd.Stage.Open(usd, Usd.Stage.LoadAll)
    except Exception as e:  # noqa: BLE001
        stage = None
        print("err " + str(e).replace("\n", " "), flush=True)
        return
    if stage is None:
        print("err cannot open " + usd, flush=True)
        return
    print("ready", flush=True)
    for line in sys.stdin:
        cmd = line.rstrip("\r\n").split("\t")
        try:
            if cmd[0] == "list":
                prims = [p for p in stage.Traverse() if p.IsA(UsdGeom.Mesh)]
                meshes = [str(p.GetPath()) for p in prims]
                proxy = [UsdGeom.Imageable(p).ComputePurpose() == "proxy" or "proxy" in m.lower() for p, m in zip(prims, meshes)]
                print(json.dumps({"meshes": meshes, "proxy": proxy, "up": UsdGeom.GetStageUpAxis(stage)}), flush=True)
            elif cmd[0] == "mesh" and len(cmd) == 5:
                n = write_mesh(stage, cmd[3], Usd.TimeCode(float(cmd[1])), cmd[2], cmd[4])
                print("ok %s %d" % (cmd[3], n), flush=True)
            else:
                print("err unknown command", flush=True)
        except Exception as e:  # noqa: BLE001
            print("err " + str(e).replace("\n", " "), flush=True)


def main():
    if len(sys.argv) == 3 and sys.argv[2] == "--serve":
        serve(sys.argv[1])
        return
    usd, frame, uv_name, jobs = sys.argv[1], float(sys.argv[2]), sys.argv[3], sys.argv[4]
    stage = Usd.Stage.Open(usd, Usd.Stage.LoadAll)
    if stage is None:
        sys.exit("cannot open " + usd)
    time = Usd.TimeCode(frame)
    for line in open(jobs, encoding="utf-8"):
        line = line.rstrip("\r\n")
        if not line:
            continue
        path, dst = line.split("\t")
        print("ok", path, write_mesh(stage, path, time, uv_name, dst), flush=True)


if __name__ == "__main__":
    main()
