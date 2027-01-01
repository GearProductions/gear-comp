"""GearCaustics - photon bake engine.

Bakes the caustic irradiance that the specular parts of the car (paint
clear coat, glass, mirrors, rims) cast on the floor plane, from the scene
cache written by gc_scene.py.

Per light, surface-driven photon mapping:
  1. stratified samples on the emitter triangles (by area), smooth normal,
  2. incident irradiance from the light centre E = L cos_s cos_l A / d^2,
     visibility tested towards a random point of the light (soft shadows),
  3. mirror reflection per specular lobe (Fresnel per material),
  4. landing point on the floor (+ Focus: scales the travel distance),
  5. ray differential: the triangle's corners land too, the landing area
     gives the local photon spacing -> adaptive splat footprint, combined
     with the physical blur (light size, roughness). Footprints are binned
     into gaussian levels, blurred, then summed into 3 bands.
Units: Karma RectLight radiance = color * intensity * 2^exposure, so the
result is floor irradiance in the render's light units.

Virtual lights: art-directed sources that do not exist in the render
(azimuth, elevation, distance, size, intensity = irradiance at the car).

Output EXR (floor space: X to the right, +Z down the image), half float,
layers "<group>_<band>" (groups rims/glass/paint/mirrors, bands
fine/mid/broad) + a JSON sidecar with the world mapping.

The heavy part runs in a multiprocessing pool (spawn): worker data is
shared through memory-mapped .npy files.
"""
import os
import sys
import json
import time
import shutil
import tempfile
import multiprocessing as mp

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import gc_env  # noqa: E402
gc_env.setup()

import numpy as np  # noqa: E402
import gc_exr  # noqa: E402

GROUPS = ["rims", "glass", "paint", "mirrors"]
LEVELS = [0, 0.5, 1, 2, 4, 8, 16, 32, 64, 128]   # splat sigma, in output pixels
# each level is binned at a reduced resolution where its sigma is ~1 cell
LEVEL_F = [1, 1, 1, 2, 4, 8, 16, 32, 64, 128]
BANDS = {"fine": (0, 1, 2), "mid": (3, 4, 5), "broad": (6, 7, 8, 9)}
INTERIOR = ("/body/cabin", "/body/dashboard", "/body/seats")

QUALITY = {
    "draft": dict(photons=6_000_000, texel=1.0, voxel=2.0),
    "final": dict(photons=60_000_000, texel=0.5, voxel=1.0),
}


# --------------------------------------------------------------- helpers --

def group_of(part, spec):
    if "/wheels/" in "/" + part + "/":
        return "rims"
    if spec["transmissive"]:
        return "glass"
    if any(l["kind"] == "metal" and l["rough"] < 0.05 for l in spec["lobes"]):
        return "mirrors"
    return "paint"


def fresnel(cos_i, lobe):
    cos_i = np.clip(cos_i, 0.0, 1.0)[:, None]
    if lobe["kind"] == "metal":
        f0 = np.asarray(lobe["f0"])[None, :]
        return lobe["weight"] * (f0 + (1.0 - f0) * (1.0 - cos_i) ** 5)
    n = lobe["ior"]
    cos_t = np.sqrt(np.clip(1.0 - (1.0 - cos_i ** 2) / n ** 2, 0.0, 1.0))
    rs = ((cos_i - n * cos_t) / (cos_i + n * cos_t)) ** 2
    rp = ((n * cos_i - cos_t) / (n * cos_i + cos_t)) ** 2
    f = 0.5 * (rs + rp)
    if lobe.get("sides", 1) == 2:  # thin pane: both interfaces
        f = 2.0 * f / (1.0 + f)
    return lobe["weight"] * np.repeat(f, 3, axis=1)


def _sample_tri(T, rng):
    r1, r2 = rng.random(len(T)), rng.random(len(T))
    s = np.sqrt(r1)
    b = np.stack([1.0 - s, s * (1.0 - r2), s * r2], axis=1)
    return (T * b[:, :, None]).sum(1), b


def level_weights(sig):
    """Split each photon between the two blur levels around its sigma
    (linear in log2), so the footprint varies continuously."""
    x = np.where(sig < 0.5, sig / 0.5, np.log2(np.maximum(sig, 0.5) / 0.5) + 1.0)
    x = np.clip(x, 0.0, len(LEVELS) - 1.0)
    lo = np.minimum(np.floor(x).astype(np.int64), len(LEVELS) - 2)
    w_hi = x - lo
    return lo, 1.0 - w_hi, lo + 1, w_hi


def _box(img, r, axis):
    if r <= 0:
        return img
    pad = [(0, 0)] * img.ndim
    pad[axis] = (r + 1, r)
    c = np.cumsum(np.pad(img, pad, mode="edge"), axis=axis, dtype=np.float64)
    n = img.shape[axis]
    hi = np.take(c, np.arange(2 * r + 1, 2 * r + 1 + n), axis=axis)
    lo = np.take(c, np.arange(0, n), axis=axis)
    return ((hi - lo) / (2 * r + 1)).astype(np.float32)


def _conv(img, k, axis):
    r = len(k) // 2
    pad = [(0, 0)] * img.ndim
    pad[axis] = (r, r)
    p = np.pad(img, pad, mode="edge")
    n = img.shape[axis]
    out = np.zeros_like(img)
    for i, w in enumerate(k):
        out += w * np.take(p, np.arange(i, i + n), axis=axis)
    return out


def _upsample(img, f, H, W):
    """Bilinear upsample of the last two axes by an integer factor f, cropped
    to (H, W). Sample centres are aligned with the block-mean downsample."""
    for axis, n in ((-2, H), (-1, W)):
        m = img.shape[axis]
        x = (np.arange(n) + 0.5) / f - 0.5
        i0 = np.clip(np.floor(x).astype(np.int64), 0, m - 1)
        i1 = np.clip(i0 + 1, 0, m - 1)
        w = np.clip(x - np.floor(x), 0.0, 1.0).astype(np.float32)
        shape = [1] * img.ndim
        shape[axis] = n
        w = w.reshape(shape)
        img = np.take(img, i0, axis=axis) * (1 - w) + np.take(img, i1, axis=axis) * w
    return img


try:
    from scipy import ndimage as _ndi
except ImportError:  # numpy fallback below
    _ndi = None


def gaussian(img, sigma):
    """Gaussian blur on the last two axes (scipy when available)."""
    if sigma <= 0:
        return img
    if _ndi is not None:
        sig = (0,) * (img.ndim - 2) + (sigma, sigma)
        return _ndi.gaussian_filter(img, sig, mode="nearest", truncate=3.0)
    return _gaussian_np(img, sigma)


def _gaussian_np(img, sigma):
    """Gaussian blur on the last two axes. Small sigmas: exact separable
    kernel. Large sigmas: block-mean downsample, blur, bilinear upsample
    (the result is smooth at that scale anyway)."""
    if sigma <= 2:
        r = int(np.ceil(3 * sigma))
        k = np.exp(-0.5 * (np.arange(-r, r + 1) / sigma) ** 2)
        k = (k / k.sum()).astype(np.float32)
        return _conv(_conv(img, k, -1), k, -2)
    f = int(2 ** np.floor(np.log2(sigma / 1.5)))
    H, W = img.shape[-2:]
    Hp, Wp = -(-H // f) * f, -(-W // f) * f
    pad = [(0, 0)] * (img.ndim - 2) + [(0, Hp - H), (0, Wp - W)]
    small = np.pad(img, pad, mode="edge").reshape(
        img.shape[:-2] + (Hp // f, f, Wp // f, f)).mean(axis=(-3, -1))
    small = _gaussian_np(small, sigma / f)
    return _upsample(small, f, H, W).astype(np.float32)


# -------------------------------------------------------------- occluder --

class Occluder:
    """Voxelized car (opaque triangles) + 6-connected distance field, for
    sphere-traced visibility."""

    def __init__(self, lo, vs, dim, dist):
        self.lo, self.vs, self.dim, self.dist = lo, vs, dim, dist
        self.hi = lo + vs * dim

    @classmethod
    def build(cls, V, voxel, rng, max_dist=24):
        lo = V.reshape(-1, 3).min(0).astype(np.float64) - 2 * voxel
        hi = V.reshape(-1, 3).max(0).astype(np.float64) + 2 * voxel
        dim = np.ceil((hi - lo) / voxel).astype(np.int64)
        self = cls(lo, float(voxel), dim, None)
        nx, ny, nz = dim
        occ = np.zeros(nx * ny * nz, dtype=bool)
        A = 0.5 * np.linalg.norm(np.cross(V[:, 1] - V[:, 0], V[:, 2] - V[:, 0]), axis=1)
        n_extra = int(A.sum() / (0.25 * voxel * voxel))
        cdf = np.cumsum(A, dtype=np.float64); cdf /= cdf[-1]
        for s in range(0, len(V), 2_000_000):
            occ[self._cell(V[s:s + 2_000_000].reshape(-1, 3))] = True
            occ[self._cell(V[s:s + 2_000_000].mean(1))] = True
        for s in range(0, n_extra, 2_000_000):
            k = min(2_000_000, n_extra - s)
            tri = np.searchsorted(cdf, rng.random(k))
            P, _ = _sample_tri(V[tri].astype(np.float64), rng)
            occ[self._cell(P)] = True
        occ = occ.reshape(nx, ny, nz)
        dist = np.where(occ, 0, max_dist).astype(np.uint8)
        front = occ.copy()
        for d in range(1, max_dist):
            grow = front.copy()
            grow[1:] |= front[:-1]; grow[:-1] |= front[1:]
            grow[:, 1:] |= front[:, :-1]; grow[:, :-1] |= front[:, 1:]
            grow[:, :, 1:] |= front[:, :, :-1]; grow[:, :, :-1] |= front[:, :, 1:]
            dist[grow & ~front] = d
            front = grow
        self.dist = dist.ravel()
        return self

    def _cell(self, P):
        ijk = np.clip(np.floor((P - self.lo) / self.vs).astype(np.int64), 0, self.dim - 1)
        return (ijk[:, 0] * self.dim[1] + ijk[:, 1]) * self.dim[2] + ijk[:, 2]

    def _exit(self, O, D):
        with np.errstate(divide="ignore", invalid="ignore"):
            t1 = (self.lo - O) / D
            t2 = (self.hi - O) / D
        return np.nanmin(np.where(np.isnan(t1), np.inf, np.maximum(t1, t2)), axis=1)

    def visible(self, O, D, tmax, skip):
        """True when the segment O + t D, t in [skip, tmax], hits no voxel."""
        tend = np.minimum(tmax, self._exit(O, D))
        t = np.full(len(O), skip)
        vis = np.ones(len(O), dtype=bool)
        act = np.nonzero(t < tend)[0]
        while len(act):
            P = O[act] + t[act, None] * D[act]
            d = self.dist[self._cell(P)].astype(np.float64)
            hit = d == 0
            vis[act[hit]] = False
            t[act] += np.maximum(d - 1.0, 0.5) * self.vs
            act = act[~hit & (t[act] < tend[act])]
        return vis


# ---------------------------------------------------------------- lights --

def light_frame(L):
    Mx = np.asarray(L["matrix"], dtype=np.float64)
    lx, ly, lz, pos = Mx[0, :3], Mx[1, :3], Mx[2, :3], Mx[3, :3]
    area = L["width"] * L["height"] * np.linalg.norm(lx) * np.linalg.norm(ly)
    return lx, ly, lz, pos, area


def light_angle(L, car_c):
    """Apparent size of the light seen from the car centre, in degrees."""
    _, _, _, pos, area = light_frame(L)
    return float(np.degrees(2 * np.arctan(0.5 * np.sqrt(area) / max(np.linalg.norm(pos - car_c), 1e-6))))


def virtual_light(v, car_c):
    """An art-directed square light aimed at the car centre.
    v: name, azimuth (deg, 0 = +Z, 90 = +X), elevation (deg), distance,
    size, intensity (irradiance it gives at the car centre), color."""
    az, el = np.radians(v["azimuth"]), np.radians(v["elevation"])
    d = np.array([np.cos(el) * np.sin(az), np.sin(el), np.cos(el) * np.cos(az)])
    pos = car_c + v["distance"] * d
    lz = d                                   # emits along -Z, i.e. towards the car
    up = np.array([0.0, 1.0, 0.0]) if abs(lz[1]) < 0.99 else np.array([1.0, 0.0, 0.0])
    lx = np.cross(up, lz); lx /= np.linalg.norm(lx)
    ly = np.cross(lz, lx)
    size = max(v["size"], 1e-3)
    M = np.zeros((4, 4)); M[0, :3], M[1, :3], M[2, :3], M[3, :3], M[3, 3] = lx, ly, lz, pos, 1.0
    radiance = np.asarray(v.get("color", (1, 1, 1)), dtype=np.float64) * \
        v["intensity"] * v["distance"] ** 2 / (size * size)
    return dict(path="/virtual/" + v["name"], matrix=M.tolist(), width=size, height=size,
                radiance=radiance.tolist(), specular=1.0, spread=1.0, texture="",
                link_includes=[], link_include_root=True, link_excludes=[], virtual=True)


def scene_lights(meta, car_c, light_gain=None, max_light_angle=15.0, log=print):
    """Real lights that take part in the bake, with their gain. light_gain
    {name: gain} overrides the automatic choice (small sources only)."""
    out = []
    for L in meta["lights"]:
        name = L["path"].split("/")[-1]
        incl = L["link_includes"]
        if incl and not any(p.startswith(meta["car_root"]) or meta["car_root"].startswith(p) for p in incl):
            log("  light %-16s light-linked away from the car, skipped" % name); continue
        if L["specular"] <= 0 or max(L["radiance"]) <= 0.05:
            log("  light %-16s no specular contribution, skipped" % name); continue
        ang = light_angle(L, car_c)
        if light_gain is not None and name in light_gain:
            gain = float(light_gain[name])
        else:
            gain = 1.0 if ang <= max_light_angle else 0.0
        if gain <= 0:
            log("  light %-16s %5.1f deg, off" % (name, ang)); continue
        L = dict(L); L["gain"] = gain * L["specular"]; L["angle"] = ang
        out.append(L)
    return out


def scan_info(cache):
    """What the node needs to build its light list."""
    data = np.load(cache)
    meta = json.loads(str(data["meta"]))
    car_c = data["V"].reshape(-1, 3).astype(np.float64).mean(0)
    lights = []
    for L in meta["lights"]:
        name = L["path"].split("/")[-1]
        incl = L["link_includes"]
        linked_away = bool(incl) and not any(
            p.startswith(meta["car_root"]) or meta["car_root"].startswith(p) for p in incl)
        usable = (not linked_away) and L["specular"] > 0 and max(L["radiance"]) > 0.05
        ang = light_angle(L, car_c)
        lights.append(dict(name=name, path=L["path"], angle=round(ang, 2), usable=usable,
                           default_on=usable and ang <= 15.0,
                           reason="" if usable else ("light-linked away" if linked_away else "no specular")))
    return dict(usd=meta["usd"], lights=lights, car_center=car_c.tolist(), floor=meta["floor"])


# ---------------------------------------------------------------- camera --

def _project(G, M, W, H):
    """World points -> continuous output pixel coords (u to the right, v down
    from the top row) through the render's worldToNDC (row vectors, NDC in
    [-1, 1], y up). Returns u, v, in_front."""
    h = np.concatenate([G, np.ones((len(G), 1))], axis=1) @ M
    w = h[:, 3]
    ok = w > 1e-6
    ws = np.where(ok, w, 1.0)
    u = (h[:, 0] / ws + 1.0) * 0.5 * W
    v = (1.0 - (h[:, 1] / ws + 1.0) * 0.5) * H
    return u, v, ok


def _camera_scale(G, M, W, H):
    """Pixels per scene unit on the floor around G (sqrt of the floor-to-
    image jacobian determinant) and that determinant (pixels^2 per unit^2)."""
    u0, v0, _ = _project(G, M, W, H)
    ux, vx, _ = _project(G + np.array([1.0, 0.0, 0.0]), M, W, H)
    uz, vz, _ = _project(G + np.array([0.0, 0.0, 1.0]), M, W, H)
    det = np.abs((ux - u0) * (vz - v0) - (uz - u0) * (vx - v0))
    return np.sqrt(det), det


# ---------------------------------------------------------------- worker --

_W = {}


def _worker_init(prep, params_path):
    """Pool initializer: memory-map the prepared arrays, read the params."""
    for name in ("Ve", "Ne", "Me", "G", "A", "cdf", "occ_dist"):
        _W[name] = np.load(os.path.join(prep, name + ".npy"), mmap_mode="r")
    with open(os.path.join(prep, "prep.json")) as f:
        p = json.load(f)
    with open(params_path) as f:
        p.update(json.load(f))
    _W.update(p)
    _W["occ"] = Occluder(np.asarray(p["occ_lo"]), p["occ_vs"], np.asarray(p["occ_dim"], dtype=np.int64),
                         _W["occ_dist"])
    _W["rs"] = np.asarray(p["rough_scale"])
    _W["n_lobes"] = np.array([len(sp["lobes"]) for sp in p["specs"]])
    _W.setdefault("camera", None)


def _worker_chunk(task):
    li, L, s, k = task
    W = _W
    photons, texel, focus = W["photons"], W["texel"], W["focus"]
    x0, z0, Wt, Ht, y0, skip = W["x0"], W["z0"], W["Wt"], W["Ht"], W["y0"], W["skip"]
    specs, occl = W["specs"], W["occ"]
    rng = np.random.default_rng([W["seed"], li, s])
    lx, ly, lz, lo_, A_l = light_frame(L)
    n_l = -lz / np.linalg.norm(lz)
    r_l = np.sqrt(A_l / np.pi)
    cos_spread = np.cos(np.clip(L["spread"], 0.0, 1.0) * np.pi / 2)
    Lrad = np.asarray(L["radiance"]) * L["gain"]
    dA = W["area_total"] / photons

    u = (np.arange(s, s + k) + rng.random(k)) / photons
    t = np.minimum(np.searchsorted(W["cdf"], u), len(W["cdf"]) - 1)
    Tv = W["Ve"][t].astype(np.float64)
    Tn = W["Ne"][t].astype(np.float64)
    P, b = _sample_tri(Tv, rng)
    n = (Tn * b[:, :, None]).sum(1)
    n /= np.linalg.norm(n, axis=1, keepdims=True)
    d = lo_ - P
    dist = np.linalg.norm(d, axis=1)
    wi = d / dist[:, None]
    cos_s = (n * wi).sum(1)
    side = np.where(cos_s < 0, -1.0, 1.0)
    n *= side[:, None]
    cos_s = np.abs(cos_s)
    cos_l = -(wi @ n_l)
    ok = np.nonzero((cos_l > cos_spread) & (cos_s > 1e-4))[0]
    # soft shadows: visibility towards a random point of the light
    q = lo_ + (rng.random(len(ok)) - 0.5)[:, None] * (L["width"] * lx) + \
        (rng.random(len(ok)) - 0.5)[:, None] * (L["height"] * ly)
    dq = q - P[ok]
    lq = np.linalg.norm(dq, axis=1)
    ok = ok[occl.visible(P[ok], dq / lq[:, None], lq, skip)]
    empty = (np.zeros(0, np.int8), np.zeros(0, np.float32), np.zeros(0, np.float32),
             np.zeros(0, np.int8), np.zeros((0, 3), np.float32))
    if not len(ok):
        return empty
    t, side, Tv, Tn = t[ok], side[ok], Tv[ok], Tn[ok] * side[ok][:, None, None]
    P, n, wi, cos_s, dist, cos_l = P[ok], n[ok], wi[ok], cos_s[ok], dist[ok], cos_l[ok]
    mt, gp = np.asarray(W["Me"][t]), np.asarray(W["G"][t]).astype(np.int64)
    E = (cos_s * cos_l * A_l / dist ** 2)[:, None] * Lrad[None, :]
    a_light = 0.5 * r_l / dist

    # ray differential: where the triangle's corners land
    wv = lo_ - Tv
    wv /= np.linalg.norm(wv, axis=2, keepdims=True)
    rv = -wv + 2.0 * (Tn * wv).sum(2, keepdims=True) * Tn
    land_ok = (rv[:, :, 1] < -1e-4).all(1)
    tv = (y0 - Tv[:, :, 1]) / np.where(land_ok[:, None], rv[:, :, 1], -1.0)
    Gv = Tv + (focus * tv)[:, :, None] * rv
    e1, e2 = Gv[:, 1] - Gv[:, 0], Gv[:, 2] - Gv[:, 0]
    A_land = 0.5 * np.abs(e1[:, 0] * e2[:, 2] - e1[:, 2] * e2[:, 0])
    mag = np.where(land_ok, A_land / np.maximum(np.asarray(W["A"][t]), 1e-12), 1e4)
    spacing = np.sqrt(dA * np.clip(mag, 1e-6, 1e4))

    r = -wi + 2.0 * cos_s[:, None] * n
    down = np.nonzero(r[:, 1] < -1e-4)[0]
    th = (y0 - P[down, 1]) / r[down, 1]
    Gp = P[down] + (focus * th)[:, None] * r[down]
    Gp[:, 1] = y0
    if W["camera"]:
        M = np.asarray(W["camera"]["M"], dtype=np.float64).reshape(4, 4)
        u, v, front = _project(Gp, M, Wt, Ht)
        px_per_unit, area_k = _camera_scale(Gp, M, Wt, Ht)
    else:
        u = (Gp[:, 0] - x0) / texel
        v = (Gp[:, 2] - z0) / texel
        front = np.ones(len(Gp), dtype=bool)
        px_per_unit = np.full(len(Gp), 1.0 / texel)
        area_k = np.full(len(Gp), 1.0 / texel ** 2)
    inb = np.nonzero(front & (u >= 0) & (u < Wt) & (v >= 0) & (v < Ht))[0]
    inb = inb[occl.visible(P[down][inb], r[down][inb], th[inb] - skip, skip)]
    sel = down[inb]
    th, u, v, px_per_unit, area_k = th[inb], u[inb], v[inb], px_per_unit[inb], area_k[inb]
    stretch = 1.0 / np.sqrt(np.abs(r[sel, 1]))
    out_l, out_u, out_v, out_g, out_w = [], [], [], [], []
    for slot in range(2):
        has = W["n_lobes"][mt[sel]] > slot
        if not has.any():
            continue
        j = np.nonzero(has)[0]
        F = np.zeros((len(j), 3))
        rough = np.zeros(len(j))
        for mi in np.unique(mt[sel][j]):
            m_ = mt[sel][j] == mi
            lobe = specs[mi]["lobes"][slot]
            F[m_] = fresnel(cos_s[sel][j][m_], lobe)
            rough[m_] = lobe["rough"]
        g = gp[sel][j]
        rough = rough * W["rs"][g]
        sig_dir = np.sqrt(a_light[sel][j] ** 2 + (2.0 * rough ** 2) ** 2)
        sig_phys = focus * th[j] * sig_dir * stretch[j]
        sig_px = np.sqrt(sig_phys ** 2 + (W["density_k"] * spacing[sel][j]) ** 2) * px_per_unit[j]
        # flux per output pixel -> irradiance: x (pixels per unit area)
        flux = (E[sel][j] * F * dA * area_k[j][:, None]).astype(np.float32)
        l0, w0, l1, w1 = level_weights(sig_px)
        for lv, wv in ((l0, w0), (l1, w1)):
            keep = wv > 1e-4
            out_l.append(lv[keep].astype(np.int8))
            out_u.append(u[j][keep].astype(np.float32))
            out_v.append(v[j][keep].astype(np.float32))
            out_g.append(g[keep].astype(np.int8))
            out_w.append(flux[keep] * wv[keep][:, None].astype(np.float32))
    if not out_l:
        return empty
    return (np.concatenate(out_l), np.concatenate(out_u), np.concatenate(out_v),
            np.concatenate(out_g), np.concatenate(out_w))


# --------------------------------------------------------------- prepare --

def load_meta(cache):
    """Scene metadata + car bbox/centre, without reloading the triangles."""
    side = cache + ".meta.json"
    if os.path.exists(side) and os.path.getmtime(side) >= os.path.getmtime(cache):
        with open(side) as f:
            return json.load(f)
    data = np.load(cache)
    meta = json.loads(str(data["meta"]))
    P = data["V"].reshape(-1, 3)
    meta["bbox"] = [P.min(0).tolist(), P.max(0).tolist()]
    meta["car_center"] = P.astype(np.float64).mean(0).tolist()
    with open(side, "w") as f:
        json.dump(meta, f)
    return meta


def prepare(cache, voxel, max_rough, rng, log=print, progress=None):
    """Emitter arrays + voxel occluder, cached on disk next to the scene
    cache (memory-mapped by the workers). Rebuilt when the cache changes."""
    prep = "%s.prep_v%g_r%g" % (os.path.splitext(cache)[0], voxel, max_rough)
    info_path = os.path.join(prep, "prep.json")
    stamp = os.path.getmtime(cache)
    if os.path.exists(info_path):
        with open(info_path) as f:
            info = json.load(f)
        if info.get("cache_mtime") == stamp:
            return prep, info
    t0 = time.time()
    if progress:
        progress(0.02, "preparing the scene (once per scene, minutes for a heavy one): reading")
    data = np.load(cache)
    meta = json.loads(str(data["meta"]))
    V, N, M, Pt = data["V"], data["N"], data["M"], data["Pt"]
    specs, parts = meta["material_specs"], meta["parts"]
    for sp in specs:
        sp["lobes"] = [l for l in sp["lobes"] if l["rough"] <= max_rough]
    opaque = ~np.array([sp["transmissive"] for sp in specs])[M]
    if progress:
        progress(0.03, "preparing the scene (once per scene): the car's shadow volume, %d triangles" % len(V))
    occl = Occluder.build(V[opaque], voxel, rng)
    if progress:
        progress(0.04, "preparing the scene (once per scene): the surfaces that send light")
    part_ok = np.array([not any(k in "/" + p + "/" for k in INTERIOR) for p in parts])
    mat_ok = np.array([len(sp["lobes"]) > 0 for sp in specs])
    emit = part_ok[Pt] & mat_ok[M]
    Ve, Ne, Me, Pe = V[emit], N[emit], M[emit], Pt[emit]
    A = 0.5 * np.linalg.norm(np.cross((Ve[:, 1] - Ve[:, 0]).astype(np.float64),
                                      (Ve[:, 2] - Ve[:, 0]).astype(np.float64)), axis=1)
    cdf = np.cumsum(A); area_total = float(cdf[-1]); cdf /= cdf[-1]
    mp_key = Me.astype(np.int64) * len(parts) + Pe
    uniq, inv = np.unique(mp_key, return_inverse=True)
    G = np.array([GROUPS.index(group_of(parts[u % len(parts)], specs[u // len(parts)]))
                  for u in uniq], dtype=np.int8)[inv]
    os.makedirs(prep, exist_ok=True)
    for name, arr in (("Ve", Ve), ("Ne", Ne), ("Me", Me), ("G", G), ("A", A), ("cdf", cdf),
                      ("occ_dist", occl.dist)):
        np.save(os.path.join(prep, name + ".npy"), arr)
    info = dict(cache_mtime=stamp, specs=specs, area_total=area_total,
                occ_lo=occl.lo.tolist(), occ_vs=occl.vs, occ_dim=occl.dim.tolist(),
                group_area={g: float(A[G == i].sum()) for i, g in enumerate(GROUPS)})
    with open(info_path, "w") as f:
        json.dump(info, f)
    log("  scene prepared: %d emitter triangles, occluder %s (%.1fs)"
        % (len(Ve), "x".join(map(str, occl.dim)), time.time() - t0))
    return prep, info


# ----------------------------------------------------------------- splat --

def splat_bands(dep, H, W, log=print):
    """Deposits (level, u, v, group, rgb flux) -> {group_band: (H, W, 3)}.

    Each level is binned at the resolution where its gaussian is ~1 cell
    (LEVEL_F), blurred there, and the levels of a band are cascaded from
    coarse to fine with x2 upsamples: full resolution is only touched once
    per band. Cheap even for a 10k frame."""
    lv, u, v, g, w = dep
    out = {}
    for gi, gname in enumerate(GROUPS):
        sg = np.nonzero(g == gi)[0] if len(g) else np.zeros(0, np.int64)
        for band, levels in BANDS.items():
            acc_img = None
            prev_f = None
            for li in sorted(levels, key=lambda k: -LEVEL_F[k] * 1000 - LEVELS[k]):
                f = LEVEL_F[li]
                Hl, Wl = -(-H // f), -(-W // f)
                if acc_img is not None and prev_f != f:
                    acc_img = _upsample(acc_img, prev_f // f, Hl, Wl)
                sel = sg[lv[sg] == li] if len(sg) else sg
                if len(sel):
                    cell = (np.minimum((v[sel] / f).astype(np.int64), Hl - 1) * Wl
                            + np.minimum((u[sel] / f).astype(np.int64), Wl - 1))
                    img = np.stack([np.bincount(cell, weights=w[sel, c], minlength=Hl * Wl)
                                    .reshape(Hl, Wl).astype(np.float32) for c in range(3)])
                    img = gaussian(img / float(f * f), LEVELS[li] / f)   # a cell sums f x f pixels
                    acc_img = img if acc_img is None else acc_img + img
                elif acc_img is None:
                    acc_img = np.zeros((3, Hl, Wl), dtype=np.float32)
                prev_f = f
            if prev_f != 1:
                acc_img = _upsample(acc_img, prev_f, H, W)
            out["%s_%s" % (gname, band)] = np.ascontiguousarray(acc_img.transpose(1, 2, 0), dtype=np.float32)
    return out


# ------------------------------------------------------------------ bake --

def bake(cache, out_exr, quality="final", photons=None, texel=None, voxel=None,
         margin=350.0, max_rough=0.35, light_gain=None, max_light_angle=15.0,
         virtual=(), focus=1.0, rough_scale=None, density_k=2.0, workers=None,
         camera=None, seed=7, log=print, progress=None):
    """light_gain: {light name: gain} for the real lights (None = automatic:
    small sources only, big softboxes are already in the render).
    virtual: list of virtual light dicts (see virtual_light).
    rough_scale: {group: multiplier} on the material roughness.
    camera: None = floor map (texels of `texel` units over the car area).
      {"M": worldToNDC (16 floats, row vectors), "width", "height"} = bake
      straight into the render's image space ("match render"): every pixel
      gets the detail it needs, whatever the resolution."""
    t0 = time.time()
    q = dict(QUALITY[quality])
    photons = int(photons or q["photons"]); texel = float(texel or q["texel"]); voxel = float(voxel or q["voxel"])
    progress = progress or (lambda f, m: None)
    meta = load_meta(cache)
    y0 = meta["floor"]["y"]
    floor = meta["floor"]
    rng = np.random.default_rng(seed)
    car_c = np.asarray(meta["car_center"])
    lo, hi = np.asarray(meta["bbox"][0]), np.asarray(meta["bbox"][1])
    if camera:
        x0, x1, z0, z1 = floor["xmin"], floor["xmax"], floor["zmin"], floor["zmax"]
        Wt, Ht = int(camera["width"]), int(camera["height"])
        Mc = np.asarray(camera["M"], dtype=np.float64).reshape(4, 4)
        cg = np.array([[car_c[0], y0, car_c[2]]])
        cu, cv, _ = _project(cg, Mc, Wt, Ht)
        ppu, _ = _camera_scale(cg, Mc, Wt, Ht)
        texel = float(1.0 / max(ppu[0], 1e-9))       # scene units per pixel at the car
        log("  match render: %dx%d pixels, %.3f units per pixel at the car" % (Wt, Ht, texel))
    else:
        x0 = max(floor["xmin"], lo[0] - margin); x1 = min(floor["xmax"], hi[0] + margin)
        z0 = max(floor["zmin"], lo[2] - margin); z1 = min(floor["zmax"], hi[2] + margin)
        Wt = int(np.ceil((x1 - x0) / texel)); Ht = int(np.ceil((z1 - z0) / texel))
        x1, z1 = x0 + Wt * texel, z0 + Ht * texel
        cu, cv = [(car_c[0] - x0) / texel], [(car_c[2] - z0) / texel]
        log("  floor domain x[%.0f,%.0f] z[%.0f,%.0f] -> %dx%d texels of %.2f"
            % (x0, x1, z0, z1, Wt, Ht, texel))

    lights = scene_lights(meta, car_c, light_gain, max_light_angle, log=log)
    for v in virtual:
        if v.get("enabled", True) and v.get("intensity", 0) > 0:
            L = virtual_light(v, car_c); L["gain"] = 1.0; L["angle"] = light_angle(L, car_c)
            lights.append(L)
    if not lights:
        raise RuntimeError("no light to bake: enable a scene light or a virtual light")

    prep, pinfo = prepare(cache, voxel, max_rough, rng, log=log, progress=progress)
    rs = [float((rough_scale or {}).get(g, 1.0)) for g in GROUPS]

    tmpdir = tempfile.mkdtemp(prefix="gearcaustics_")
    try:
        params = dict(photons=photons, texel=texel, focus=float(focus), x0=float(x0), z0=float(z0),
                      Wt=Wt, Ht=Ht, y0=float(y0), skip=2.5 * voxel, seed=seed,
                      density_k=float(density_k), rough_scale=rs, camera=camera)
        params_path = os.path.join(tmpdir, "params.json")
        with open(params_path, "w") as f:
            json.dump(params, f)

        n_workers = workers or max(1, min(32, (os.cpu_count() or 4) - 4))
        chunk = 500_000
        tasks = [(li, L, s, min(chunk, photons - s))
                 for li, L in enumerate(lights) for s in range(0, photons, chunk)]
        log("  %d light(s), %d photons each, %d tasks on %d workers"
            % (len(lights), photons, len(tasks), n_workers))
        progress(0.05, "tracing photons")
        ctx = mp.get_context("spawn")
        parts = []
        with ctx.Pool(n_workers, initializer=_worker_init, initargs=(prep, params_path)) as pool:
            for i, res in enumerate(pool.imap_unordered(_worker_chunk, tasks)):
                if len(res[0]):
                    parts.append(res)
                progress(0.05 + 0.75 * (i + 1) / len(tasks), "tracing photons")
        log("  photons traced (%.1fs)" % (time.time() - t0))
    finally:
        shutil.rmtree(tmpdir, ignore_errors=True)

    progress(0.82, "filtering")
    dep = [np.concatenate([p_[k] for p_ in parts]) if parts else np.zeros(0) for k in range(5)]
    parts = None
    layers = splat_bands(dep, Ht, Wt, log=log)
    total = sum(layers.values()).max(axis=2)
    nz = total[total > 0]
    if len(nz) > 2_000_000:
        nz = nz[:: len(nz) // 2_000_000]
    ref = float(np.percentile(nz, 95.0)) if len(nz) else 1.0

    progress(0.95, "writing")
    os.makedirs(os.path.dirname(os.path.abspath(out_exr)), exist_ok=True)
    # data window = where there is light (most of a 10k frame is empty)
    rows = np.nonzero(total.any(axis=1))[0]
    cols = np.nonzero(total.any(axis=0))[0]
    if len(rows):
        r0, r1 = max(rows[0] - 2, 0), min(rows[-1] + 3, Ht)
        c0, c1 = max(cols[0] - 2, 0), min(cols[-1] + 3, Wt)
    else:
        r0, r1, c0, c1 = 0, 1, 0, 1
    gc_exr.write_exr(out_exr, {k: v_[r0:r1, c0:c1] for k, v_ in layers.items()},
                     display=(Wt, Ht), origin=(c0, r0))
    mapping = dict(mode="camera" if camera else "floor",
                   x0=float(x0), x1=float(x1), z0=float(z0), z1=float(z1), y=float(y0), texel=texel,
                   width=Wt, height=Ht, groups=GROUPS, bands=list(BANDS), usd=meta["usd"],
                   car_px=[float(cu[0]), float(Ht - cv[0])],
                   render_width=int((camera or {}).get("render_width", Wt)),
                   photons=photons, quality=quality, ref_level=ref, car_center=car_c.tolist(),
                   lights=[dict(name=L["path"].split("/")[-1], virtual=bool(L.get("virtual")),
                                gain=L["gain"], angle=L["angle"]) for L in lights],
                   focus=focus, seconds=round(time.time() - t0, 1))
    with open(os.path.splitext(out_exr)[0] + ".json", "w") as f:
        json.dump(mapping, f, indent=2)
    progress(1.0, "done")
    log("  bake done in %.1fs -> %s" % (time.time() - t0, out_exr))
    return mapping
