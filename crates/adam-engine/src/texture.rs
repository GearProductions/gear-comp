//! Texture: a map laid onto a part following its UVs, without a UV pass in the render.
//! The part's meshes (and their UVs) are read from the render's USD scene; for each
//! pixel of the part, the P pass gives the 3D position, the closest point on the
//! mesh is found (bounding volume hierarchy) and its UVs are read. The map is then laid and
//! lit as by Decal (same kernel).

use crate::*;
use std::sync::mpsc;

#[derive(Clone, Debug, PartialEq, serde::Serialize, serde::Deserialize)]
#[serde(default)]
pub struct TextureParams {
    /// USD scene (empty: the render's, from its husk metadata).
    pub usd: String,
    /// UV set (primvar), `st` by default.
    pub uv_set: String,
    pub layer: String,
    pub selection: Vec<String>,
    pub p_layer: String,
    /// Map repetitions over UV space, offset, rotation (degrees).
    pub repeat: [f32; 2],
    pub offset: [f32; 2],
    pub rotate: f32,
    pub flip_v: bool,
    /// 0 lit surface, 1 emissive, 2 over (like Decal).
    pub mode: u32,
    /// Blending of the map with the image under it, the Merge modes (`MERGE_OPS` numbers):
    /// 0 over = the mode's own way (the lit surface replaces the part's diffuse light).
    pub blend: u32,
    pub emission: f32,
    pub opacity: f32,
    pub mix: f32,
    pub mask_invert: bool,
    /// 0 result, 1 texture only, 2 UV (check).
    pub view: u32,
}

impl Default for TextureParams {
    fn default() -> Self {
        TextureParams {
            usd: String::new(),
            uv_set: "st".into(),
            layer: "crypto_obj".into(),
            selection: Vec::new(),
            p_layer: "P".into(),
            repeat: [1.0, 1.0],
            offset: [0.0, 0.0],
            rotate: 0.0,
            flip_v: false,
            mode: 0,
            blend: 0,
            emission: 0.0,
            opacity: 1.0,
            mix: 1.0,
            mask_invert: false,
            view: 0,
        }
    }
}

// ---------------------------------------------------------------- mesh + BVH

#[derive(Clone, Copy)]
pub struct Tri {
    pub p: [[f32; 3]; 3],
    pub uv: [[f32; 2]; 3],
}

struct BvhNode {
    min: [f32; 3],
    max: [f32; 3],
    /// Leaf: `start..start+count` in `order`; otherwise children `left`, `left + 1`.
    left: u32,
    start: u32,
    count: u32,
}

pub struct MeshBvh {
    tris: Vec<Tri>,
    order: Vec<u32>,
    nodes: Vec<BvhNode>,
    /// The prims it was made of: first triangle (in reading order) and prim path, in order.
    parts: Vec<(u32, String)>,
}

fn tri_bounds(t: &Tri) -> ([f32; 3], [f32; 3]) {
    let mut mn = [f32::MAX; 3];
    let mut mx = [f32::MIN; 3];
    for p in &t.p {
        for k in 0..3 {
            mn[k] = mn[k].min(p[k]);
            mx[k] = mx[k].max(p[k]);
        }
    }
    (mn, mx)
}

impl MeshBvh {
    pub fn build(tris: Vec<Tri>) -> MeshBvh {
        let cent: Vec<[f32; 3]> = tris.iter().map(|t| [0, 1, 2].map(|k| (t.p[0][k] + t.p[1][k] + t.p[2][k]) / 3.0)).collect();
        let mut order: Vec<u32> = (0..tris.len() as u32).collect();
        let mut nodes = vec![BvhNode { min: [0.0; 3], max: [0.0; 3], left: 0, start: 0, count: tris.len() as u32 }];
        let mut stack = vec![0usize];
        while let Some(ni) = stack.pop() {
            let (s, c) = (nodes[ni].start as usize, nodes[ni].count as usize);
            let mut mn = [f32::MAX; 3];
            let mut mx = [f32::MIN; 3];
            let mut cmn = [f32::MAX; 3];
            let mut cmx = [f32::MIN; 3];
            for &ti in &order[s..s + c] {
                let (a, b) = tri_bounds(&tris[ti as usize]);
                for k in 0..3 {
                    mn[k] = mn[k].min(a[k]);
                    mx[k] = mx[k].max(b[k]);
                    cmn[k] = cmn[k].min(cent[ti as usize][k]);
                    cmx[k] = cmx[k].max(cent[ti as usize][k]);
                }
            }
            nodes[ni].min = mn;
            nodes[ni].max = mx;
            if c <= 4 {
                continue;
            }
            let axis = (0..3).max_by(|&a, &b| (cmx[a] - cmn[a]).total_cmp(&(cmx[b] - cmn[b]))).unwrap();
            let half = c / 2;
            order[s..s + c].select_nth_unstable_by(half, |a, b| cent[*a as usize][axis].total_cmp(&cent[*b as usize][axis]));
            let l = nodes.len();
            nodes.push(BvhNode { min: [0.0; 3], max: [0.0; 3], left: 0, start: s as u32, count: half as u32 });
            nodes.push(BvhNode { min: [0.0; 3], max: [0.0; 3], left: 0, start: (s + half) as u32, count: (c - half) as u32 });
            nodes[ni].left = l as u32;
            nodes[ni].count = 0;
            stack.push(l);
            stack.push(l + 1);
        }
        MeshBvh { tris, order, nodes, parts: Vec::new() }
    }

    fn box_dist2(n: &BvhNode, p: [f32; 3]) -> f32 {
        let mut d = 0.0;
        for k in 0..3 {
            let v = if p[k] < n.min[k] {
                n.min[k] - p[k]
            } else if p[k] > n.max[k] {
                p[k] - n.max[k]
            } else {
                0.0
            };
            d += v * v;
        }
        d
    }

    pub fn tri_count(&self) -> usize {
        self.tris.len()
    }

    /// Bounds of the whole mesh.
    pub fn bounds(&self) -> ([f32; 3], [f32; 3]) {
        self.nodes.first().map(|n| (n.min, n.max)).unwrap_or(([0.0; 3], [0.0; 3]))
    }

    /// The hierarchy for the GPU: [node count, triangle count, node offset, triangle offset],
    /// then 8 words per node (min xyz, max xyz as f32; leaf: first triangle and count, else
    /// first child and 0), then 15 words per triangle in leaf order (3 points, 3 UVs, f32).
    pub fn gpu_words(&self) -> Vec<u32> {
        let mut v = Vec::with_capacity(4 + self.nodes.len() * 8 + self.tris.len() * 15);
        v.extend_from_slice(&[self.nodes.len() as u32, self.tris.len() as u32, 4, 4 + self.nodes.len() as u32 * 8]);
        for n in &self.nodes {
            v.extend(n.min.iter().chain(n.max.iter()).map(|x| x.to_bits()));
            if n.count > 0 {
                v.extend_from_slice(&[n.start, n.count]);
            } else {
                v.extend_from_slice(&[n.left, 0]);
            }
        }
        for &ti in &self.order {
            let t = &self.tris[ti as usize];
            v.extend(t.p.iter().flatten().chain(t.uv.iter().flatten()).map(|x| x.to_bits()));
        }
        v
    }

    /// Names its prims: the first triangle of each (in reading order) and its path.
    pub fn set_parts(&mut self, parts: Vec<(u32, String)>) {
        self.parts = parts;
    }

    /// The prim of a triangle (reading order).
    pub fn prim_of(&self, tri: u32) -> Option<&str> {
        let i = self.parts.partition_point(|p| p.0 <= tri);
        i.checked_sub(1).map(|i| self.parts[i].1.as_str())
    }

    /// Bounds of the prims at or under `path` (a mesh or a group).
    pub fn prim_bounds(&self, path: &str) -> Option<([f32; 3], [f32; 3])> {
        let under = |p: &str| p == path || p.strip_prefix(path).is_some_and(|r| r.starts_with('/')) || path == "/";
        let (mut mn, mut mx, mut any) = ([f32::MAX; 3], [f32::MIN; 3], false);
        for (k, (start, p)) in self.parts.iter().enumerate() {
            if !under(p) {
                continue;
            }
            let end = self.parts.get(k + 1).map_or(self.tris.len(), |n| n.0 as usize);
            for t in &self.tris[*start as usize..end] {
                let (a, b) = tri_bounds(t);
                for i in 0..3 {
                    mn[i] = mn[i].min(a[i]);
                    mx[i] = mx[i].max(b[i]);
                }
                any = true;
            }
        }
        any.then_some((mn, mx))
    }

    /// The prim of the first mesh point hit by ray (o, d), and its distance.
    pub fn ray_prim(&self, o: [f64; 3], d: [f64; 3]) -> Option<(Option<&str>, f64)> {
        self.ray(o, d).map(|(ti, _, t)| (self.prim_of(ti), t))
    }

    /// UV of the first mesh point hit by ray (o, d), and its distance.
    pub fn ray_uv(&self, o: [f64; 3], d: [f64; 3]) -> Option<([f32; 2], f64)> {
        let (ti, w, t) = self.ray(o, d)?;
        let tr = &self.tris[ti as usize];
        Some(([0, 1].map(|k| w[0] * tr.uv[0][k] + w[1] * tr.uv[1][k] + w[2] * tr.uv[2][k]), t))
    }

    /// First triangle hit by ray (o, d): its index, the barycentric weights of the point, the
    /// distance.
    fn ray(&self, o: [f64; 3], d: [f64; 3]) -> Option<(u32, [f32; 3], f64)> {
        if self.tris.is_empty() {
            return None;
        }
        let inv = d.map(|v| if v.abs() < 1e-30 { 1e30 } else { 1.0 / v });
        let slab = |n: &BvhNode| -> Option<f64> {
            let (mut t0, mut t1) = (0.0f64, f64::MAX);
            for k in 0..3 {
                let a = (n.min[k] as f64 - o[k]) * inv[k];
                let b = (n.max[k] as f64 - o[k]) * inv[k];
                t0 = t0.max(a.min(b));
                t1 = t1.min(a.max(b));
            }
            (t0 <= t1).then_some(t0)
        };
        let mut best: Option<(u32, [f32; 3], f64)> = None;
        let mut stack: Vec<u32> = vec![0];
        while let Some(ni) = stack.pop() {
            let n = &self.nodes[ni as usize];
            let Some(tn) = slab(n) else { continue };
            if best.is_some_and(|b| tn > b.2) {
                continue;
            }
            if n.count > 0 {
                for &ti in &self.order[n.start as usize..(n.start + n.count) as usize] {
                    let t = &self.tris[ti as usize];
                    // Möller–Trumbore, in double
                    let p0 = t.p[0].map(|v| v as f64);
                    let e1 = [0, 1, 2].map(|k| t.p[1][k] as f64 - p0[k]);
                    let e2 = [0, 1, 2].map(|k| t.p[2][k] as f64 - p0[k]);
                    let pv = [d[1] * e2[2] - d[2] * e2[1], d[2] * e2[0] - d[0] * e2[2], d[0] * e2[1] - d[1] * e2[0]];
                    let det = e1[0] * pv[0] + e1[1] * pv[1] + e1[2] * pv[2];
                    if det.abs() < 1e-18 {
                        continue;
                    }
                    let id = 1.0 / det;
                    let tv = [o[0] - p0[0], o[1] - p0[1], o[2] - p0[2]];
                    let u = (tv[0] * pv[0] + tv[1] * pv[1] + tv[2] * pv[2]) * id;
                    if !(0.0..=1.0).contains(&u) {
                        continue;
                    }
                    let qv = [tv[1] * e1[2] - tv[2] * e1[1], tv[2] * e1[0] - tv[0] * e1[2], tv[0] * e1[1] - tv[1] * e1[0]];
                    let v = (d[0] * qv[0] + d[1] * qv[1] + d[2] * qv[2]) * id;
                    if v < 0.0 || u + v > 1.0 {
                        continue;
                    }
                    let tt = (e2[0] * qv[0] + e2[1] * qv[1] + e2[2] * qv[2]) * id;
                    if tt > 1e-6 && best.map_or(true, |b| tt < b.2) {
                        best = Some((ti, [(1.0 - u - v) as f32, u as f32, v as f32], tt));
                    }
                }
            } else {
                stack.push(n.left);
                stack.push(n.left + 1);
            }
        }
        best
    }

    /// UV of the mesh point closest to `p`, and the squared distance.
    pub fn nearest_uv(&self, p: [f32; 3]) -> Option<([f32; 2], f32)> {
        if self.tris.is_empty() {
            return None;
        }
        let mut best = (f32::MAX, [0f32; 2]);
        let mut stack: Vec<u32> = Vec::with_capacity(64);
        stack.push(0);
        while let Some(ni) = stack.pop() {
            let n = &self.nodes[ni as usize];
            if Self::box_dist2(n, p) >= best.0 {
                continue;
            }
            if n.count > 0 {
                for &ti in &self.order[n.start as usize..(n.start + n.count) as usize] {
                    let t = &self.tris[ti as usize];
                    let (q, w) = closest_on_tri(p, t.p);
                    let d = (0..3).map(|k| (q[k] - p[k]) * (q[k] - p[k])).sum::<f32>();
                    if d < best.0 {
                        let uv = [0, 1].map(|k| w[0] * t.uv[0][k] + w[1] * t.uv[1][k] + w[2] * t.uv[2][k]);
                        best = (d, uv);
                    }
                }
            } else {
                let (a, b) = (n.left, n.left + 1);
                let (da, db) = (Self::box_dist2(&self.nodes[a as usize], p), Self::box_dist2(&self.nodes[b as usize], p));
                // closest first (popped first)
                if da < db {
                    stack.push(b);
                    stack.push(a);
                } else {
                    stack.push(a);
                    stack.push(b);
                }
            }
        }
        Some((best.1, best.0))
    }
}

fn sub(a: [f32; 3], b: [f32; 3]) -> [f32; 3] {
    [a[0] - b[0], a[1] - b[1], a[2] - b[2]]
}
fn dot3(a: [f32; 3], b: [f32; 3]) -> f32 {
    a[0] * b[0] + a[1] * b[1] + a[2] * b[2]
}

/// Point of the triangle closest to `p` and its barycentric coordinates (Ericson).
fn closest_on_tri(p: [f32; 3], t: [[f32; 3]; 3]) -> ([f32; 3], [f32; 3]) {
    let (a, b, c) = (t[0], t[1], t[2]);
    let (ab, ac, ap) = (sub(b, a), sub(c, a), sub(p, a));
    let (d1, d2) = (dot3(ab, ap), dot3(ac, ap));
    if d1 <= 0.0 && d2 <= 0.0 {
        return (a, [1.0, 0.0, 0.0]);
    }
    let bp = sub(p, b);
    let (d3, d4) = (dot3(ab, bp), dot3(ac, bp));
    if d3 >= 0.0 && d4 <= d3 {
        return (b, [0.0, 1.0, 0.0]);
    }
    let vc = d1 * d4 - d3 * d2;
    if vc <= 0.0 && d1 >= 0.0 && d3 <= 0.0 {
        let v = d1 / (d1 - d3);
        return ([0, 1, 2].map(|k| a[k] + v * ab[k]), [1.0 - v, v, 0.0]);
    }
    let cp = sub(p, c);
    let (d5, d6) = (dot3(ab, cp), dot3(ac, cp));
    if d6 >= 0.0 && d5 <= d6 {
        return (c, [0.0, 0.0, 1.0]);
    }
    let vb = d5 * d2 - d1 * d6;
    if vb <= 0.0 && d2 >= 0.0 && d6 <= 0.0 {
        let w = d2 / (d2 - d6);
        return ([0, 1, 2].map(|k| a[k] + w * ac[k]), [1.0 - w, 0.0, w]);
    }
    let va = d3 * d6 - d5 * d4;
    if va <= 0.0 && (d4 - d3) >= 0.0 && (d5 - d6) >= 0.0 {
        let w = (d4 - d3) / ((d4 - d3) + (d5 - d6));
        return ([0, 1, 2].map(|k| b[k] + w * (c[k] - b[k])), [0.0, 1.0 - w, w]);
    }
    let denom = 1.0 / (va + vb + vc);
    let (v, w) = (vb * denom, vc * denom);
    ([0, 1, 2].map(|k| a[k] + ab[k] * v + ac[k] * w), [1.0 - v - w, v, w])
}

/// Reads the binary file from `usd_mesh.py`: the triangles of all prims.
pub fn read_mesh_file(path: &Path) -> anyhow::Result<Vec<Tri>> {
    parse_mesh(&std::fs::read(path)?)
}

/// The triangles of a mesh file's bytes: a truncated or damaged file is an error, not a panic.
fn parse_mesh(b: &[u8]) -> anyhow::Result<Vec<Tri>> {
    let cut = || anyhow::anyhow!("mesh file is truncated or damaged");
    let u32_at = |o: usize| -> anyhow::Result<u32> { Ok(u32::from_le_bytes(b.get(o..o.checked_add(4).ok_or_else(cut)?).ok_or_else(cut)?.try_into().unwrap())) };
    let f32_at = |o: usize| -> anyhow::Result<f32> { Ok(f32::from_bits(u32_at(o)?)) };
    let mut o = 0;
    let n_prims = u32_at(o)?;
    o += 4;
    let mut tris = Vec::new();
    for _ in 0..n_prims {
        let n = u32_at(o)? as usize;
        o += 4;
        // a triangle is 15 floats: the whole primitive must fit in what is left of the file
        if n.checked_mul(60).is_none_or(|bytes| bytes > b.len() - o.min(b.len())) {
            return Err(cut());
        }
        for _ in 0..n {
            let mut t = Tri { p: [[0.0; 3]; 3], uv: [[0.0; 2]; 3] };
            for v in 0..3 {
                for k in 0..3 {
                    t.p[v][k] = f32_at(o)?;
                    o += 4;
                }
            }
            for v in 0..3 {
                for k in 0..2 {
                    t.uv[v][k] = f32_at(o)?;
                    o += 4;
                }
            }
            tris.push(t);
        }
    }
    Ok(tris)
}

#[cfg(test)]
mod mesh_file_tests {
    use super::parse_mesh;

    fn file(prims: &[usize]) -> Vec<u8> {
        let mut b = (prims.len() as u32).to_le_bytes().to_vec();
        for &n in prims {
            b.extend((n as u32).to_le_bytes());
            for i in 0..n * 15 {
                b.extend((i as f32).to_le_bytes());
            }
        }
        b
    }

    #[test]
    fn a_whole_file_reads() {
        let t = parse_mesh(&file(&[2, 1])).unwrap();
        assert_eq!(t.len(), 3);
        assert_eq!(t[0].p[1][0], 3.0);
    }

    #[test]
    fn a_truncated_or_damaged_file_is_an_error_not_a_panic() {
        let f = file(&[2]);
        for cut in [0, 2, 4, 6, 8, f.len() - 1] {
            assert!(parse_mesh(&f[..cut]).is_err(), "cut at {cut}");
        }
        // a triangle count far past the bytes there are
        let mut big = file(&[1]);
        big[4..8].copy_from_slice(&u32::MAX.to_le_bytes());
        assert!(parse_mesh(&big).is_err());
    }
}

/// Path written by another system (a farm render's metadata) → this workstation's path,
/// through the share table (`paths::resolve`).
pub fn map_farm_path(p: &str) -> String {
    crate::paths::resolve(p, None)
}

/// The USD scene of a render (`husk:usd_file` metadata), workstation path.
pub fn usd_of_render(exr: &Path) -> Option<String> {
    let info = adam_exr::info(exr).ok()?;
    info.parts.iter().flat_map(|p| p.text_attributes.iter()).find(|(k, _)| k == "husk:usd_file").map(|(_, v)| map_farm_path(v))
}

/// Texture error when the selection has no triangle in the USD scene at this frame.
pub(crate) const NO_PART: &str = "no triangle (part not found in the USD scene?)";

/// Mesh being read or ready.
pub(crate) enum MeshState {
    Pending(mpsc::Receiver<Result<MeshBvh, String>>),
    Ready(Arc<MeshBvh>),
    Failed(String),
}

const USD_MESH_PY: &str = include_str!("usd_mesh.py");

/// Starts reading the meshes (the disk cache's `usd` folder) in a thread.
pub(crate) fn start_mesh_job(usd: String, frame: i32, uv_set: String, prims: Vec<String>) -> mpsc::Receiver<Result<MeshBvh, String>> {
    let (tx, rx) = mpsc::channel();
    std::thread::spawn(move || {
        let run = || -> Result<MeshBvh, String> {
            let meta = std::fs::metadata(&usd).map_err(|e| format!("{usd}: {e}"))?;
            let mtime = meta.modified().ok().and_then(|t| t.duration_since(std::time::UNIX_EPOCH).ok()).map(|d| d.as_secs()).unwrap_or(0);
            let mut h = blake3::Hasher::new();
            h.update(usd.as_bytes());
            h.update(&mtime.to_le_bytes());
            // script version: a cache from a previous version (e.g. materials not found) is reread
            h.update(USD_MESH_PY.as_bytes());
            h.update(&frame.to_le_bytes());
            h.update(uv_set.as_bytes());
            for p in &prims {
                h.update(p.as_bytes());
            }
            let dir = adam_core::platform::cache_dir().join("usd");
            let _ = std::fs::create_dir_all(&dir);
            let bin = dir.join(format!("{}.bin", &h.finalize().to_hex()[..20]));
            if !bin.is_file() {
                let py = crate::install::python().ok_or(crate::install::PYTHON_MISSING)?;
                let script = dir.join("usd_mesh.py");
                std::fs::write(&script, USD_MESH_PY).map_err(|e| e.to_string())?;
                let mut cmd = crate::install::python_command(&py);
                cmd.arg(&script).arg(&usd).arg(frame.to_string()).arg(&bin).arg(&uv_set).args(&prims);
                let out = cmd.output().map_err(|e| e.to_string())?;
                if !bin.is_file() {
                    return Err(format!("USD read: {}", String::from_utf8_lossy(&out.stderr).lines().last().unwrap_or("failed")));
                }
            }
            let tris = read_mesh_file(&bin).map_err(|e| e.to_string())?;
            if tris.is_empty() {
                return Err(NO_PART.into());
            }
            Ok(MeshBvh::build(tris))
        };
        let _ = tx.send(run());
    });
    rx
}

impl Engine {
    /// USD mesh of the Texture node's selection: ready, in progress (None) or failed.
    fn texture_mesh(&mut self, tp: &TextureParams, aov: usize) -> Result<Option<Arc<MeshBvh>>, String> {
        let usd = if tp.usd.is_empty() {
            let file = self.upstream_file(aov).ok_or("no render upstream")?;
            usd_of_render(Path::new(&file)).ok_or("the render does not name its USD scene (husk:usd_file)")?
        } else {
            self.resolve_path(&tp.usd)
        };
        let mut prims = tp.selection.clone();
        prims.sort();
        let frame = self.graph.frame;
        let key = hash_words(&[blake3_u64(&usd), frame as u64, blake3_u64(&tp.uv_set), blake3_u64(&prims.join("|"))]);
        let wait = self.exact;
        let t_mesh = std::time::Instant::now();
        let state = self.tex_meshes.entry(key).or_insert_with(|| MeshState::Pending(start_mesh_job(usd, frame, tp.uv_set.clone(), prims)));
        if let MeshState::Pending(rx) = state {
            let r = if wait { rx.recv().ok() } else { rx.try_recv().ok() };
            if let Some(r) = r {
                *state = match r {
                    Ok(m) => MeshState::Ready(Arc::new(m)),
                    Err(e) => MeshState::Failed(e),
                };
            }
        }
        if std::env::var_os("GEAR_COMP_PROF").is_some() && t_mesh.elapsed().as_millis() > 5 {
            eprintln!("texture: mesh in {:.2} s", t_mesh.elapsed().as_secs_f64());
        }
        match state {
            MeshState::Ready(m) => Ok(Some(m.clone())),
            MeshState::Failed(e) => Err(e.clone()),
            MeshState::Pending(_) => Ok(None),
        }
    }

    /// USD scene of the render connected to a Texture node ("aovs" input, otherwise the image input),
    /// from the file's husk metadata.
    pub fn texture_render_usd(&self, node: usize) -> Option<String> {
        let inputs = &self.graph.get(node)?.inputs;
        let aov = inputs.get(2).copied().flatten().or(inputs.first().copied().flatten())?;
        usd_of_render(Path::new(&self.upstream_file(aov)?))
    }

    /// A USD mesh read is in progress (the display must be relaunched).
    pub fn texture_busy(&self) -> bool {
        self.tex_meshes.values().any(|s| matches!(s, MeshState::Pending(_))) || self.readgeo_busy()
    }

    /// Last USD read error, if any.
    pub fn texture_error(&self) -> Option<String> {
        self.tex_meshes.values().find_map(|s| if let MeshState::Failed(e) = s { Some(e.clone()) } else { None })
    }

    #[allow(clippy::too_many_arguments)]
    pub(crate) fn texture_eval(&mut self, n: usize, inputs: &[Option<usize>], nhash: u64, tp: &TextureParams, inp: usize, level: u32, tiles: &[TileCoord], key_of: &dyn Fn(TileCoord) -> TileKey) -> Vec<TileRef> {
        let aov = inputs.get(2).copied().flatten().unwrap_or(inp);
        let map = inputs.get(1).copied().flatten();
        let read = self.texture_mesh(tp, aov);
        // (nothing selected yet: a node not set up, not a failed read)
        let why = read.as_ref().err().filter(|_| !tp.selection.is_empty()).cloned();
        self.scene_read(n, why);
        let mesh = match read {
            Ok(Some(m)) => m,
            // pending or failed: the image passes through unchanged (nothing is stored under the node's key)
            _ => return self.eval(inp, RGBA, level, tiles),
        };
        let (w, h) = self.graph.size(inp, &self.sources);
        let (lw, lh) = level_size(w, h, level);
        let layers = self.graph.layers(aov, &self.sources);
        let has = |name: &str| layers.iter().any(|l| l.name == name);
        let src = self.eval(inp, RGBA, level, tiles);
        let layer = |e: &mut Engine, name: &str| if has(name) { e.eval(aov, name, level, tiles) } else { vec![NO_TILE; tiles.len()] };
        let dd = layer(self, "diffuse_direct");
        let di = layer(self, "diffuse_indirect");
        let alb = layer(self, "diffuse_albedo");
        let emi = layer(self, "emission");
        let masks = match inputs.get(3).copied().flatten() {
            Some(mk) => self.eval(mk, RGBA, level, tiles),
            None => vec![NO_TILE; tiles.len()],
        };
        // part mask (Cryptomatte kernel, matte only)
        let ranks: Vec<Vec<TileRef>> = (0..3).map(|r| format!("{}{r:02}", tp.layer)).map(|n| layer(self, &n)).collect();
        let ids = self.crypto_ids(aov, &tp.layer, &tp.selection);
        let mut pc = [0.0f32; 16];
        (pc[0], pc[2]) = self.crypto_id_list(&ids);
        pc[1] = 1.0;
        let mhash = hash_words(&[nhash, 0x7E01]);
        let mut matte = vec![NO_TILE; tiles.len()];
        let mut jobs = Vec::new();
        for (k, t) in tiles.iter().enumerate() {
            let key = TileKey { hash: mhash, level, tx: t.tx, ty: t.ty, part: 0 };
            if let Some(r) = self.lookup(key, false) {
                matte[k] = r;
                continue;
            }
            let Some(r) = self.alloc_ref(key, false) else { continue };
            let mut j = Job::new(r[0], level, *t, lw, lh, pc);
            for (rank, refs) in ranks.iter().enumerate() {
                j.b[2 * rank] = refs[k][0];
                j.b[2 * rank + 1] = refs[k][1];
            }
            jobs.push(j);
            matte[k] = r;
        }
        if !jobs.is_empty() {
            self.dispatch(Kernel::Crypto, &jobs);
        }
        // UV per pixel (CPU, closest mesh point), cached float tiles
        let aov_hash = self.graph.get(aov).map_or(0, |n| n.hash);
        let uvh = hash_words(&[aov_hash, blake3_u64(&format!("{:?}{:?}", tp.selection, tp.uv_set)), Arc::as_ptr(&mesh) as u64, 0x7E02]);
        let uv_key = |t: TileCoord| TileKey { hash: uvh, level, tx: t.tx, ty: t.ty, part: 0 };
        let mut uv = vec![NO_TILE; tiles.len()];
        let mut todo: Vec<usize> = Vec::new();
        for (k, t) in tiles.iter().enumerate() {
            match self.lookup(uv_key(*t), true) {
                Some(r) => uv[k] = r,
                None => todo.push(k),
            }
        }
        if !todo.is_empty() && has(&tp.p_layer) {
            let sub: Vec<TileCoord> = todo.iter().map(|&k| tiles[k]).collect();
            let pfloat = self.layer_is_float(aov, &tp.p_layer);
            let p_t = self.eval(aov, &tp.p_layer.clone(), level, &sub);
            // readback mid-image: P and the mask
            let m_slots: Vec<TileRef> = todo.iter().map(|&k| [matte[k][0], NONE]).collect();
            let p0: Vec<TileRef> = p_t.iter().map(|r| [r[0], NONE]).collect();
            let p1: Vec<TileRef> = p_t.iter().map(|r| [r[1], NONE]).collect();
            let md = self.read_tiles_half(&m_slots);
            let pd0 = self.read_tiles_half(&p0);
            let pd1 = if pfloat { self.read_tiles_half(&p1) } else { Vec::new() };
            self.encoder = Some(self.device.create_command_encoder(&wgpu::CommandEncoderDescriptor { label: Some("adam frame") }));
            use rayon::prelude::*;
            let cam = self.render_camera(aov);
            let scale = (1u32 << level) as f64;
            let t_uv = std::time::Instant::now();
            let t = TILE as usize;
            let hf = |b: u32| half::f16::from_bits(b as u16).to_f32();
            let dens: Vec<Vec<f32>> = (0..todo.len()).map(|_| Vec::new()).collect();
            let dens = std::sync::Mutex::new(dens);
            let words: Vec<Vec<u32>> = (0..todo.len())
                .into_par_iter()
                .map(|q| {
                    let tc = tiles[todo[q]];
                    let mut wv = vec![0u32; 2 * SLOT_U32 as usize];
                    if md[q].is_empty() || pd0[q].is_empty() {
                        return wv;
                    }
                    let slot = SLOT_U32 as usize;
                    for i in 0..t * t {
                        let o = i * 2;
                        let a = hf(md[q][o + 1] >> 16);
                        if a <= 0.0 {
                            continue;
                        }
                        let p = if pfloat {
                            [f32::from_bits(pd0[q][o]), f32::from_bits(pd0[q][o + 1]), f32::from_bits(pd1[q][o])]
                        } else {
                            [hf(pd0[q][o]), hf(pd0[q][o] >> 16), hf(pd0[q][o + 1])]
                        };
                        // exact camera ray (the half-float P pass has steps), otherwise the mesh
                        // point closest to P (part edges grazed by the ray)
                        let ray = cam.as_ref().and_then(|c| {
                            let (px, py) = ((tc.tx as usize * t + i % t) as f64 + 0.5, (tc.ty as usize * t + i / t) as f64 + 0.5);
                            let (ro, rd) = c.ray(px * scale, py * scale);
                            mesh.ray_uv(ro, rd).map(|(uv, _)| uv)
                        });
                        if let Some(st) = ray.or_else(|| mesh.nearest_uv(p).map(|x| x.0)) {
                            wv[o] = st[0].to_bits();
                            wv[o + 1] = st[1].to_bits();
                            wv[slot + o] = 1f32.to_bits();
                        }
                    }
                    // UV change from a pixel to its right neighbour (same UV island)
                    let mut d = Vec::new();
                    for i in (0..t * t).step_by(7) {
                        if i % t + 1 >= t {
                            continue;
                        }
                        let (o, o2) = (i * 2, (i + 1) * 2);
                        if f32::from_bits(wv[slot + o]) > 0.5 && f32::from_bits(wv[slot + o2]) > 0.5 {
                            let du = (f32::from_bits(wv[o2]) - f32::from_bits(wv[o])).abs();
                            let dv = (f32::from_bits(wv[o2 + 1]) - f32::from_bits(wv[o + 1])).abs();
                            let m = du.max(dv);
                            if m > 0.0 && m < 0.05 {
                                d.push(m);
                            }
                        }
                    }
                    if let Ok(mut g) = dens.lock() {
                        g[q] = d;
                    }
                    wv
                })
                .collect();
            if std::env::var_os("GEAR_COMP_PROF").is_some() {
                eprintln!("texture: UVs of {} tiles in {:.2} s", todo.len(), t_uv.elapsed().as_secs_f64());
            }
            let mut all: Vec<f32> = dens.into_inner().unwrap_or_default().into_iter().flatten().collect();
            if !all.is_empty() {
                all.sort_by(|a, b| a.total_cmp(b));
                self.tex_density.insert((uvh, level), all[all.len() / 2]);
            }
            let mut items: Vec<(u32, &[u32])> = Vec::new();
            for (q, &k) in todo.iter().enumerate() {
                if let Some(r) = self.alloc_ref(uv_key(tiles[k]), true) {
                    items.push((r[0], &words[q][..SLOT_U32 as usize]));
                    items.push((r[1], &words[q][SLOT_U32 as usize..]));
                    uv[k] = r;
                }
            }
            self.upload_batch(&items);
        }
        // the map (image level)
        let (mut mtab, mut mw, mut mh) = (NONE, 0u32, 0u32);
        if let Some(mn) = map {
            let (mw0, mh0) = self.graph.size(mn, &self.sources);
            if mw0 > 1 && mh0 > 1 {
                // map level from the on-screen UV density, one step sharper (bicubic)
                let lm = match self.tex_density.get(&(uvh, level)) {
                    Some(&d) => {
                        let ratio = mw0.max(mh0) as f32 * d * tp.repeat[0].max(tp.repeat[1]);
                        (ratio.max(1.0).log2().floor() as i32 - 1).max(0) as u32
                    }
                    None => 0,
                }
                .min(level_count(mw0, mh0) - 1);
                (mw, mh) = level_size(mw0, mh0, lm);
                let (gx, gy) = tile_grid(mw, mh);
                let all: Vec<TileCoord> = (0..gy).flat_map(|ty| (0..gx).map(move |tx| TileCoord { tx, ty })).collect();
                let refs = self.eval(mn, RGBA, lm, &all);
                let m: HashMap<TileCoord, TileRef> = all.iter().copied().zip(refs).collect();
                mtab = self.map_table(&m, gx, gy);
            }
        }
        let f = |v: f32| v.to_bits();
        let (cs, sn) = (tp.rotate.to_radians().cos(), tp.rotate.to_radians().sin());
        // flags: repeat (1), mirror v (4), mode (bits 3-4), UV of a tile (32), blend (bits 6-10)
        let flags = 1u32 | (tp.flip_v as u32) << 2 | tp.mode.min(2) << 3 | 32 | tp.blend.min(30) << 6;
        let mut blk = vec![0u32, 0, mtab, mw, mh];
        blk.extend([0u32; 9]);
        blk.extend([
            f(tp.repeat[0].max(1e-4)),
            f(tp.repeat[1].max(1e-4)),
            f(tp.offset[0]),
            f(tp.offset[1]),
            f(cs),
            f(sn),
            f(1.0),
            flags,
            f(tp.opacity),
            f(tp.mix),
            f(tp.mask_invert as u32 as f32),
            tp.view,
            f(2f32.powf(tp.emission)),
        ]);
        let Some(bo) = self.push_aux(&blk) else { return vec![NO_TILE; tiles.len()] };
        let mut out = vec![NO_TILE; tiles.len()];
        let mut jobs = Vec::with_capacity(tiles.len());
        for (k, t) in tiles.iter().enumerate() {
            let Some(r) = self.alloc_ref(key_of(*t), false) else { continue };
            let mut j = Job::new(r[0], level, *t, lw, lh, [0.0; 16]);
            j.a[4] = src[k][0];
            j.b[0] = dd[k][0];
            j.b[1] = di[k][0];
            j.b[2] = alb[k][0];
            j.b[3] = matte[k][0];
            j.b[4] = masks[k][0];
            j.b[5] = emi[k][0];
            j.b[6] = uv[k][0];
            j.b[7] = uv[k][1];
            j.pad2 = bo;
            jobs.push(j);
            out[k] = r;
        }
        self.dispatch(Kernel::Decal, &jobs);
        out
    }
}

pub(crate) fn blake3_u64(s: &str) -> u64 {
    u64::from_le_bytes(blake3::hash(s.as_bytes()).as_bytes()[..8].try_into().unwrap())
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Two prims side by side: a ray finds each one, and each has its own box.
    #[test]
    fn prim_du_rayon() {
        let quad = |x0: f32| {
            let p = [[x0, 0.0, 0.0], [x0 + 1.0, 0.0, 0.0], [x0 + 1.0, 1.0, 0.0], [x0, 1.0, 0.0]];
            let uv = [[0.0; 2]; 3];
            vec![Tri { p: [p[0], p[1], p[2]], uv }, Tri { p: [p[0], p[2], p[3]], uv }]
        };
        let mut tris = quad(0.0);
        tris.extend(quad(2.0));
        let mut b = MeshBvh::build(tris);
        b.set_parts(vec![(0, "/set/a".into()), (2, "/set/b".into())]);
        let at = |x: f64| b.ray_prim([x, 0.5, 5.0], [0.0, 0.0, -1.0]).map(|(p, t)| (p.map(str::to_string), t));
        assert_eq!(at(0.5), Some((Some("/set/a".to_string()), 5.0)));
        assert_eq!(at(2.5).unwrap().0.as_deref(), Some("/set/b"));
        assert_eq!(at(1.5), None);
        assert_eq!(b.prim_bounds("/set/b"), Some(([2.0, 0.0, 0.0], [3.0, 1.0, 0.0])));
        assert_eq!(b.prim_bounds("/set"), Some(([0.0, 0.0, 0.0], [3.0, 1.0, 0.0])));
        assert_eq!(b.prim_bounds("/se"), None);
    }
}
