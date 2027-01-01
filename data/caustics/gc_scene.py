"""GearCaustics - scene extraction.

Opens a USD stage (robust to a flaky network share), extracts what the
caustic bake needs, and caches it locally as a .npz:

- emitter triangles (world space) with smooth vertex normals and a material
  name per triangle,
- the receiver floor plane (height + extent),
- the RectLights (transform, size, radiance, spread, specular, linking).

Runs in Gear Comp's python (see gc_env).
"""
import os
import re
import sys
import time
import json

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import gc_env  # noqa: E402

# Serialized composition: the share refuses files when USD opens them in
# parallel ("Too many open files" on the SMB server).
os.environ.setdefault("PXR_WORK_THREAD_LIMIT", "1")
gc_env.setup()

import numpy as np  # noqa: E402
from pxr import Usd, UsdGeom, UsdShade, UsdLux, Gf  # noqa: E402

ASSET_RE = re.compile(r"@([^@]+)@")


class NoGeometryError(RuntimeError):
    pass


def _missing_assets(stage):
    """Assets the composition failed to open, split into transient (file
    exists, the share refused it) and permanent (file really missing)."""
    transient, permanent = set(), set()
    for err in stage.GetCompositionErrors():
        if type(err).__name__ != "ErrorInvalidAssetPath":
            continue
        m = ASSET_RE.search(str(err))
        path = m.group(1) if m else str(err)
        (transient if os.path.exists(path) else permanent).add(path)
    return transient, permanent


def open_stage(path, retries=8, wait=4.0, log=print):
    """Open the stage, retrying while some existing file failed to load."""
    stage = None
    for attempt in range(1, retries + 1):
        stage = Usd.Stage.Open(path, Usd.Stage.LoadAll)
        transient, permanent = _missing_assets(stage)
        if not transient:
            for p in sorted(permanent):
                log("  missing asset (ignored): %s" % p)
            return stage
        log("  attempt %d: %d asset(s) refused by the share, retrying"
            % (attempt, len(transient)))
        stage = None
        time.sleep(wait)
    raise RuntimeError("USD composition stays incomplete after %d tries "
                       "(network share saturated?)" % retries)


def _world_matrix(prim):
    m = UsdGeom.Xformable(prim).ComputeLocalToWorldTransform(Usd.TimeCode.Default())
    return np.array(m, dtype=np.float64)  # row-vector convention: p' = p @ M


def _visible_render(prim):
    im = UsdGeom.Imageable(prim)
    return (im.ComputeVisibility() != UsdGeom.Tokens.invisible
            and im.ComputePurpose() not in (UsdGeom.Tokens.proxy, UsdGeom.Tokens.guide))


def _face_materials(mesh, n_faces):
    """Bound materials (direct binding, overridden by GeomSubsets) and the
    index of the material of each face in that list."""
    mat, _ = UsdShade.MaterialBindingAPI(mesh.GetPrim()).ComputeBoundMaterial()
    mats = [mat]
    per_face = np.zeros(n_faces, dtype=np.int32)
    for sub in UsdGeom.Subset.GetAllGeomSubsets(mesh):
        if sub.GetElementTypeAttr().Get() != UsdGeom.Tokens.face:
            continue
        smat, _ = UsdShade.MaterialBindingAPI(sub.GetPrim()).ComputeBoundMaterial()
        if not smat:
            continue
        idx = np.asarray(sub.GetIndicesAttr().Get() or [], dtype=np.int64)
        idx = idx[(idx >= 0) & (idx < n_faces)]
        mats.append(smat)
        per_face[idx] = len(mats) - 1
    return mats, per_face


CONN = object()  # an input driven by a texture / network: value unknown


def _shader_inputs(mat):
    vals = {}
    for c in Usd.PrimRange(mat.GetPrim()):
        sh = UsdShade.Shader(c)
        if not sh:
            continue
        for i in sh.GetInputs():
            v = CONN if i.HasConnectedSource() else i.Get()
            if v is not None:
                vals.setdefault(i.GetBaseName(), v)
    return vals


def material_spec(mat):
    """Specular lobes of a standard_surface-like material, as far as they
    matter for caustics. Unknown (texture-driven) inputs fall back to
    plausible car-shading values."""
    if not mat:
        return dict(lobes=[], transmissive=False)
    v = _shader_inputs(mat)

    def f(name, default, conn=None):
        x = v.get(name)
        if x is None:
            return default
        if x is CONN:
            return default if conn is None else conn
        if hasattr(x, "__len__"):
            return float(sum(x) / len(x))
        return float(x)

    def color(name, default):
        x = v.get(name)
        if x is None or x is CONN:
            return default
        return [float(c) for c in x] if hasattr(x, "__len__") else [float(x)] * 3

    transmission = f("transmission", 0.0, 1.0)
    opacity = f("opacity", 1.0, 1.0)
    coat = f("coat", 0.0, 1.0)
    coat_rough = f("coat_roughness", 0.05, 0.02)
    coat_ior = f("coat_IOR", 1.5, 1.5)
    metal = f("metalness", 0.0, 1.0)
    spec_w = f("specular", 1.0, 1.0)
    spec_rough = f("specular_roughness", 0.2, 0.3)
    spec_ior = f("specular_IOR", 1.5, 1.5)
    base = color("base_color", None)
    transmissive = transmission >= 0.5 or opacity < 0.5
    lobes = []
    if transmissive:
        if coat > 0:
            lobes.append(dict(kind="dielectric", ior=coat_ior, weight=coat, rough=coat_rough, sides=2))
        elif spec_w > 0:
            lobes.append(dict(kind="dielectric", ior=spec_ior, weight=spec_w, rough=spec_rough, sides=2))
    else:
        if coat > 0:
            lobes.append(dict(kind="dielectric", ior=coat_ior, weight=coat, rough=coat_rough, sides=1))
        if metal >= 0.5 and base is not None:
            lobes.append(dict(kind="metal", f0=[c * metal for c in base], weight=1.0 - 0.04 * coat,
                              rough=spec_rough, sides=1))
        elif metal < 0.5 and spec_w > 0:
            lobes.append(dict(kind="dielectric", ior=spec_ior, weight=spec_w, rough=spec_rough, sides=1))
    return dict(lobes=lobes, transmissive=transmissive)


def _triangulate(counts, indices):
    """Fan-triangulate a polygon mesh. Returns (tri vertex indices, face id)."""
    counts = np.asarray(counts, dtype=np.int64)
    indices = np.asarray(indices, dtype=np.int64)
    starts = np.concatenate([[0], np.cumsum(counts)[:-1]])
    ntri = np.maximum(counts - 2, 0)
    face = np.repeat(np.arange(len(counts)), ntri)
    k = np.arange(ntri.sum()) - np.repeat(np.cumsum(ntri) - ntri, ntri)
    s = starts[face]
    tris = np.stack([indices[s], indices[s + k + 1], indices[s + k + 2]], axis=1)
    return tris, face


def _smooth_normals(P, tris):
    """Area-weighted vertex normals (meshes are subdiv cages, no authored N)."""
    fn = np.cross(P[tris[:, 1]] - P[tris[:, 0]], P[tris[:, 2]] - P[tris[:, 0]])
    vn = np.zeros_like(P)
    for i in range(3):
        np.add.at(vn, tris[:, i], fn)
    l = np.linalg.norm(vn, axis=1, keepdims=True)
    return vn / np.maximum(l, 1e-20)


def extract_meshes(stage, root, log=print):
    pred = Usd.TraverseInstanceProxies(Usd.PrimIsActive & Usd.PrimIsDefined
                                       & ~Usd.PrimIsAbstract)
    V, Nn, M, Pt = [], [], [], []
    mat_index, mat_specs, part_index = {}, {}, {}
    n_mesh = 0
    for prim in Usd.PrimRange(stage.GetPrimAtPath(root), pred):
        if not prim.IsA(UsdGeom.Mesh) or not _visible_render(prim):
            continue
        mesh = UsdGeom.Mesh(prim)
        pts = mesh.GetPointsAttr().Get()
        counts = mesh.GetFaceVertexCountsAttr().Get()
        idx = mesh.GetFaceVertexIndicesAttr().Get()
        if not pts or not counts or not idx:
            continue
        P = np.asarray(pts, dtype=np.float64)
        W = _world_matrix(prim)
        P = P @ W[:3, :3] + W[3, :3]
        tris, face = _triangulate(counts, idx)
        if mesh.GetOrientationAttr().Get() == UsdGeom.Tokens.leftHanded:
            tris = tris[:, ::-1]
        if len(tris) == 0:
            continue
        N = _smooth_normals(P, tris)
        mats, per_face = _face_materials(mesh, len(counts))
        names = [m.GetPath().name if m else "-" for m in mats]
        for n, m in zip(names, mats):
            if n not in mat_specs:
                mat_specs[n] = material_spec(m)
        local = np.array([mat_index.setdefault(n, len(mat_index)) for n in names])
        part = str(prim.GetPath())[len(root):].strip("/").rsplit("/", 1)[0]
        V.append(P[tris].astype(np.float32))
        Nn.append(N[tris].astype(np.float32))
        M.append(local[per_face[face]].astype(np.int16))
        Pt.append(np.full(len(tris), part_index.setdefault(part, len(part_index)), dtype=np.int32))
        n_mesh += 1
    if not V:
        raise NoGeometryError("no car geometry under %s in this USD" % root)
    names = sorted(mat_index, key=mat_index.get)
    parts = sorted(part_index, key=part_index.get)
    log("  %d meshes, %d triangles" % (n_mesh, sum(len(v) for v in V)))
    return (np.concatenate(V), np.concatenate(Nn), np.concatenate(M), np.concatenate(Pt),
            names, [mat_specs[n] for n in names], parts)


def _blackbody_rgb(kelvin):
    """Rough linear-sRGB tint of a blackbody, normalized to G=1."""
    t = kelvin / 100.0
    r = 1.0 if t <= 66 else min(1.0, 1.292936 * (t - 60) ** -0.1332047592)
    g = (0.39008157 * np.log(t) - 0.63184144) if t <= 66 else 1.1298909 * (t - 60) ** -0.0755148492
    b = 1.0 if t >= 66 else (0.0 if t <= 19 else 0.54320679 * np.log(t - 10) - 1.19625409)
    rgb = np.clip(np.array([r, g, b]), 0, 1) ** 2.2  # display -> linear
    return rgb / max(rgb[1], 1e-6)


def _get(prim, name, default=None):
    a = prim.GetAttribute(name)
    if a and a.HasValue():
        v = a.Get()
        return default if v is None else v
    return default


def extract_lights(stage, skip_under=("/ROOT/CARS",), log=print):
    lights = []
    for prim in stage.Traverse():
        if not prim.HasAPI(UsdLux.LightAPI):
            continue
        path = str(prim.GetPath())
        if any(path.startswith(s) for s in skip_under):
            continue
        if not _visible_render(prim):
            continue
        if prim.GetTypeName() != "RectLight":
            log("  light %s: type %s not supported yet, skipped"
                % (path, prim.GetTypeName()))
            continue
        color = np.array(_get(prim, "inputs:color", (1, 1, 1)), dtype=np.float64)
        if _get(prim, "inputs:enableColorTemperature", False):
            color = color * _blackbody_rgb(_get(prim, "inputs:colorTemperature", 6500))
        radiance = color * _get(prim, "inputs:intensity", 1.0) * \
            2.0 ** _get(prim, "inputs:exposure", 0.0)
        w, h = _get(prim, "inputs:width", 1.0), _get(prim, "inputs:height", 1.0)
        if _get(prim, "inputs:normalize", False):
            radiance = radiance / max(w * h, 1e-9)
        coll = prim.GetRelationship("collection:lightLink:includes")
        incl = [str(t) for t in coll.GetTargets()] if coll else []
        root_incl = _get(prim, "collection:lightLink:includeRoot", True)
        excl_rel = prim.GetRelationship("collection:lightLink:excludes")
        excl = [str(t) for t in excl_rel.GetTargets()] if excl_rel else []
        lights.append(dict(
            path=path,
            matrix=_world_matrix(prim).tolist(),
            width=float(w), height=float(h),
            radiance=radiance.tolist(),
            specular=float(_get(prim, "inputs:specular", 1.0)),
            spread=float(_get(prim, "inputs:karma:light:spread", 1.0)),
            texture=str(_get(prim, "inputs:texture:file", "") or ""),
            link_includes=incl, link_include_root=bool(root_incl),
            link_excludes=excl,
        ))
    return lights


def extract_floor(stage, path, log=print):
    prim = stage.GetPrimAtPath(path)
    P = np.asarray(UsdGeom.Mesh(prim).GetPointsAttr().Get(), dtype=np.float64)
    W = _world_matrix(prim)
    P = P @ W[:3, :3] + W[3, :3]
    lo, hi = P.min(0), P.max(0)
    # the floor's height from its lowest points: a cyclorama's curved wall stays out of it
    ys = P[:, 1]
    y = float(np.median(ys[ys <= lo[1] + 0.02 * (hi[1] - lo[1])]))
    log("  floor %s at y=%.2f" % (path, y))
    return dict(path=path, y=y,
                xmin=float(lo[0]), xmax=float(hi[0]),
                zmin=float(lo[2]), zmax=float(hi[2]))


FLOOR_NAMES = ("floor", "ground", "sol")
# words in the mesh's name, its parent's or its material's that make it a floor candidate
FLOOR_WORDS = ("floor", "ground", "sol", "cyclo", "sweep", "backdrop", "infinity")


def find_floor(stage, car_root="/ROOT/CARS"):
    """The floor mesh: one named floor / ground / sol, otherwise the widest mesh (outside the
    car) whose name, parent's name or material speaks of a floor or a cyclorama."""
    best, best_area = None, 0.0
    y_up = str(UsdGeom.GetStageUpAxis(stage)) == "Y"
    for prim in stage.Traverse():
        if not prim.IsA(UsdGeom.Mesh) or not _visible_render(prim):
            continue
        if prim.GetName().lower() in FLOOR_NAMES:
            return str(prim.GetPath())
        path = str(prim.GetPath())
        if path.startswith(car_root):
            continue
        words = [prim.GetName().lower(), prim.GetParent().GetName().lower()]
        mat, _ = UsdShade.MaterialBindingAPI(prim).ComputeBoundMaterial()
        if mat:
            words.append(mat.GetPrim().GetName().lower())
        if not any(w in n for n in words for w in FLOOR_WORDS):
            continue
        r = UsdGeom.Boundable(prim).ComputeWorldBound(
            Usd.TimeCode.Default(), UsdGeom.Tokens.default_, UsdGeom.Tokens.render).ComputeAlignedRange()
        if r.IsEmpty():
            continue
        size = r.GetSize()
        area = size[0] * size[2] if y_up else size[0] * size[1]
        if area > best_area:
            best, best_area = path, area
    return best


def extract(usd_path, out_npz, car_root="/ROOT/CARS", floor_path=None, log=print):
    import gc_mirror
    t0 = time.time()
    stage = open_stage(gc_mirror.mirror(usd_path, log=log), log=log)
    log("  stage composed in %.1fs" % (time.time() - t0))
    V, N, M, Pt, names, specs, parts = extract_meshes(stage, car_root, log=log)
    lights = extract_lights(stage, log=log)
    floor_path = floor_path or find_floor(stage, car_root)
    if floor_path is None:
        raise RuntimeError("no floor found in the scene: name the floor mesh floor, ground or sol "
                           "(or give it a floor or cyclo material)")
    floor = extract_floor(stage, floor_path, log=log)
    meta = dict(usd=usd_path, car_root=car_root, materials=names, material_specs=specs, parts=parts,
                lights=lights, floor=floor,
                up=str(UsdGeom.GetStageUpAxis(stage)))
    os.makedirs(os.path.dirname(out_npz), exist_ok=True)
    np.savez(out_npz, V=V, N=N, M=M, Pt=Pt, meta=json.dumps(meta))
    log("  cache written: %s (%.1fs)" % (out_npz, time.time() - t0))
    return meta


if __name__ == "__main__":
    meta = extract(sys.argv[1], sys.argv[2])
    import collections
    data = np.load(sys.argv[2])
    cnt = collections.Counter(data["M"].tolist())
    for i, (n, sp) in enumerate(zip(meta["materials"], meta["material_specs"])):
        print("   mat %-22s %8d tris %s %s" % (n, cnt.get(i, 0), "T" if sp["transmissive"] else " ",
              ["%s r%.2f w%.2f" % (l["kind"][0], l["rough"], l["weight"]) for l in sp["lobes"]]))
    print("   floor", meta["floor"])
    for l in meta["lights"]:
        print("   light %-28s %5.0fx%-5.0f L=%s spec=%.1f spread=%.2f incl=%s excl=%s"
              % (l["path"], l["width"], l["height"],
                 [round(x, 1) for x in l["radiance"]], l["specular"], l["spread"],
                 l["link_includes"], l["link_excludes"]))
