"""USD mesh extraction for Gear Comp (Texture node), run with a Python that has USD (pxr).

usage: python usd_mesh.py <scene.usd> <frame> <output.bin> <uv set> <prim> [<prim>…]

For each name in the Cryptomatte selection: triangles in world coordinates at the requested
frame, with the UVs of each corner. The name can be a mesh, a group (all the
meshes below it) or a material (crypto_mat: all meshes that carry it, only
the faces of its GeomSubsets if it is bound to just part of the mesh). Binary file, little-endian:
  u32 number of prims, then per prim: u32 number of triangles, then per triangle
  9 f32 (3 xyz vertices) and 6 f32 (3 uv corners).
"""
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

from pxr import Gf, Usd, UsdGeom, UsdShade  # noqa: E402


def meshes_of(stage, path, bindings):
    """(mesh, faces or None) for a name in the selection."""
    prim = stage.GetPrimAtPath(path) if path.startswith("/") else None
    if prim is not None and not prim.IsValid():
        prim = None
    if prim and not prim.IsA(UsdShade.Material):
        if prim.IsA(UsdGeom.Mesh):
            return [(prim, None)]
        return [(p, None) for p in Usd.PrimRange(prim) if p.IsA(UsdGeom.Mesh)]
    # material: by its path, or by its name (end of the path)
    name = path.rstrip("/").split("/")[-1]
    out = []
    for mpath, items in bindings.items():
        if mpath == path or mpath.split("/")[-1] == name:
            out.extend(items)
    return out


def material_bindings(stage):
    """material path -> [(mesh, faces or None)], GeomSubsets included."""
    res = {}
    for p in stage.Traverse():
        if not p.IsA(UsdGeom.Mesh):
            continue
        subs = UsdGeom.Subset.GetAllGeomSubsets(UsdGeom.Imageable(p))
        bound_faces = set()
        for sub in subs:
            mat, _ = UsdShade.MaterialBindingAPI(sub.GetPrim()).ComputeBoundMaterial()
            if mat:
                faces = list(sub.GetIndicesAttr().Get() or [])
                res.setdefault(str(mat.GetPath()), []).append((p, set(faces)))
                bound_faces.update(faces)
        mat, _ = UsdShade.MaterialBindingAPI(p).ComputeBoundMaterial()
        if mat:
            # the rest of the mesh (or all of it, without a bound GeomSubset)
            res.setdefault(str(mat.GetPath()), []).append((p, None if not bound_faces else ("sauf", bound_faces)))
    return res


def triangles(prim, time, uv_name, faces=None):
    mesh = UsdGeom.Mesh(prim)
    pts = mesh.GetPointsAttr().Get(time) or []
    counts = mesh.GetFaceVertexCountsAttr().Get(time) or []
    idx = mesh.GetFaceVertexIndicesAttr().Get(time) or []
    xf = UsdGeom.Xformable(prim).ComputeLocalToWorldTransform(time)
    wp = [xf.Transform(Gf.Vec3d(p)) for p in pts]
    pv = UsdGeom.PrimvarsAPI(prim).GetPrimvar(uv_name)
    uvs, interp, uidx = None, None, None
    if pv and pv.HasValue():
        uvs = pv.Get(time)
        interp = pv.GetInterpolation()
        uidx = pv.GetIndices(time) if pv.IsIndexed() else None

    def uv_at(corner, vert, face):
        if uvs is None:
            return (0.0, 0.0)
        if interp == "faceVarying":
            k = corner
        elif interp in ("vertex", "varying"):
            k = vert
        elif interp == "uniform":
            k = face
        else:
            k = 0
        if uidx is not None:
            k = uidx[k]
        u = uvs[k]
        return (float(u[0]), float(u[1]))

    out = bytearray()
    n = 0
    c = 0
    for f, cnt in enumerate(counts):
        keep = True
        if isinstance(faces, set):
            keep = f in faces
        elif isinstance(faces, tuple):
            keep = f not in faces[1]
        if not keep:
            c += cnt
            continue
        vs = [idx[c + i] for i in range(cnt)]
        cs = [c + i for i in range(cnt)]
        for t in range(1, cnt - 1):
            tri = (0, t, t + 1)
            for k in tri:
                p = wp[vs[k]]
                out += struct.pack("<3f", p[0], p[1], p[2])
            for k in tri:
                out += struct.pack("<2f", *uv_at(cs[k], vs[k], f))
            n += 1
        c += cnt
    return n, out


def main():
    usd, frame, dst, uv_name = sys.argv[1], float(sys.argv[2]), sys.argv[3], sys.argv[4]
    prims = sys.argv[5:]
    stage = Usd.Stage.Open(usd, Usd.Stage.LoadAll)
    time = Usd.TimeCode(frame)
    blob = bytearray(struct.pack("<I", len(prims)))
    bindings = None
    for path in prims:
        prim = stage.GetPrimAtPath(path) if path.startswith("/") else None
        # a path absent from the scene (renamed, removed): looked up as a material name, else skipped
        if prim is not None and not prim.IsValid():
            prim = None
        if bindings is None and (prim is None or prim.IsA(UsdShade.Material)):
            bindings = material_bindings(stage)
        items = meshes_of(stage, path, bindings or {})
        if not items:
            blob += struct.pack("<I", 0)
            print("introuvable :", path, flush=True)
            continue
        total, data = 0, bytearray()
        for m, faces in items:
            n, d = triangles(m, time, uv_name, faces)
            total += n
            data += d
        blob += struct.pack("<I", total) + data
        print("prim", path, len(items), "maillage(s)", total, "triangles", flush=True)
    tmp = dst + ".part"
    with open(tmp, "wb") as f:
        f.write(blob)
    os.replace(tmp, dst)


if __name__ == "__main__":
    main()
