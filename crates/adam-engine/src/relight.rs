//! Relight: one light added to a CG render from its normal (N) and position (P) passes, as
//! when a light is moved without rendering again. Directional (from an azimuth and an
//! elevation), point (a position, falling off with the square of the distance) or spot (a
//! position, an aim, a cone). Diffuse (the albedo pass, or the image itself, as the surface
//! colour) and a specular highlight seen from the camera input. Picked in the image
//! (Ctrl+click): the light faces the surface clicked.
//!
//! Relief, from the same light and passes: the image multiplied, so its matter stays, brighter
//! where a surface faces the light and darker where it turns away (`shape`), brighter along the
//! edges that turn from the camera (`edges`), darker in the folds and where things touch
//! (`hollows`). Highlights are not pushed further. All at 0, the image is not touched.

use crate::*;

#[derive(Clone, Copy, Debug, PartialEq, Eq, serde::Serialize, serde::Deserialize)]
pub enum LightType {
    Directional,
    Point,
    Spot,
}

#[derive(Clone, Debug, PartialEq, serde::Serialize, serde::Deserialize)]
#[serde(default)]
pub struct RelightParams {
    pub light: LightType,
    pub color: [f32; 3],
    /// Stops (2^exposure).
    pub exposure: f32,
    /// Where the light comes from (directional) or where a spot points to: degrees around the
    /// vertical axis (0: from +z) and above the horizon.
    pub azimuth: f32,
    pub elevation: f32,
    /// Point and spot: position (scene units, those of P).
    pub position: [f32; 3],
    /// Point and spot: distance at which the light has its full strength (inverse square
    /// falloff from there); 0: no falloff.
    pub falloff_ref: f32,
    /// Spot: full cone angle and its soft edge (degrees).
    pub cone: f32,
    pub softness: f32,
    /// Light wrapping around the shadow side (0: plain Lambert).
    pub wrap: f32,
    pub specular: f32,
    pub roughness: f32,
    pub normal_layer: String,
    pub position_layer: String,
    /// Surface colour: this layer (e.g. albedo), else the image itself.
    pub albedo_layer: String,
    /// Picked point: distance of the light from the surface (point, spot).
    pub pick_distance: f32,
    /// Pixel picked (marker in the viewer).
    pub pick: Option<[f32; 2]>,
    /// Output the light alone (to grade or merge it apart).
    pub light_only: bool,
    /// Adds its light; off, only the relief below.
    pub add_light: bool,
    /// Azimuth and elevation seen from the camera (0, 0: from it; 90: from its right) instead of
    /// the scene's axes.
    pub from_camera: bool,
    /// Relief, all 0 for none: the image × 2^(shape × how much a surface faces the light).
    pub shape: f32,
    /// Edges that turn from the camera; their width (higher: thinner).
    pub edges: f32,
    pub edge_width: f32,
    /// 0: the edges brighten the matter; 1: they add light of `edge_color`, as on glass.
    pub edge_light: f32,
    pub edge_color: [f32; 3],
    /// Folds and contacts: how dark, how far around a pixel they are looked for (% of the
    /// image's width), up to what distance in the scene (0: from the camera and that width).
    pub hollows: f32,
    pub hollow_size: f32,
    pub hollow_reach: f32,
}

/// The camera a relief is seen from.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Seen {
    pub eye: [f64; 3],
    pub right: [f64; 3],
    pub up: [f64; 3],
    /// Towards the camera from what it looks at.
    pub back: [f64; 3],
    /// Width of the view at a distance of 1.
    pub width: f64,
}

fn unit(v: [f64; 3]) -> [f64; 3] {
    let l = v.iter().map(|x| x * x).sum::<f64>().sqrt().max(1e-30);
    v.map(|x| x / l)
}

fn less(a: [f64; 3], b: [f64; 3]) -> [f64; 3] {
    [a[0] - b[0], a[1] - b[1], a[2] - b[2]]
}

impl Seen {
    /// From a Camera node.
    pub fn from_cam(c: &geo3d::Cam) -> Seen {
        let eye = geo3d::apply4(&c.world, [0.0; 3]);
        let axis = |v: [f64; 3]| unit(less(geo3d::apply4(&c.world, v), eye));
        Seen { eye, right: axis([1.0, 0.0, 0.0]), up: axis([0.0, 1.0, 0.0]), back: axis([0.0, 0.0, 1.0]), width: c.haperture / c.focal.max(1e-9) }
    }

    /// From the camera a render writes in its EXR, whatever its conventions (exr_camera.rs).
    pub fn from_exr(file: &str) -> Option<Seen> {
        let mut cp = CameraParams::default();
        let camera = exr_camera::camera_from_exr(file, None, 0, &cp).ok()?;
        let frame = *camera.samples.keys().next()?;
        exr_camera::apply(&mut cp, &camera, file);
        Some(Seen::from_cam(&cp.at(frame)))
    }
}

/// Points looked at around a pixel for the hollows.
const HOLLOW_SAMPLES: usize = 48;

/// Their offsets for a radius in pixels: a spiral, turned differently for each pixel of a 4 × 4
/// square (the same at every frame: the grain this leaves does not move by itself).
fn hollow_offsets(radius: f32) -> Vec<u32> {
    const TURN: [u8; 16] = [0, 8, 2, 10, 12, 4, 14, 6, 3, 11, 1, 9, 15, 7, 13, 5];
    let mut v = Vec::with_capacity(16 * HOLLOW_SAMPLES * 2);
    for turn in TURN {
        for i in 0..HOLLOW_SAMPLES {
            let angle = turn as f32 / 16.0 * std::f32::consts::TAU + i as f32 * 2.399_963;
            let r = radius * ((i as f32 + 0.5) / HOLLOW_SAMPLES as f32).sqrt();
            v.extend([angle.cos() * r, angle.sin() * r].map(|o| o.round() as i32 as u32));
        }
    }
    v
}

impl Default for RelightParams {
    fn default() -> Self {
        RelightParams {
            light: LightType::Directional,
            color: [1.0, 1.0, 1.0],
            exposure: 0.0,
            azimuth: 30.0,
            elevation: 40.0,
            position: [0.0, 100.0, 0.0],
            falloff_ref: 100.0,
            cone: 40.0,
            softness: 10.0,
            wrap: 0.0,
            specular: 0.0,
            roughness: 0.4,
            normal_layer: "N".into(),
            position_layer: "P".into(),
            albedo_layer: String::new(),
            pick_distance: 50.0,
            pick: None,
            light_only: false,
            add_light: true,
            from_camera: false,
            shape: 0.0,
            edges: 0.0,
            edge_width: 3.0,
            edge_light: 0.0,
            edge_color: [1.0, 0.92, 0.85],
            hollows: 0.0,
            hollow_size: 1.8,
            hollow_reach: 0.0,
        }
    }
}

impl RelightParams {
    /// Unit vector of an azimuth and an elevation (y up).
    pub fn dir(&self) -> [f32; 3] {
        let (a, e) = (self.azimuth.to_radians(), self.elevation.to_radians());
        [e.cos() * a.sin(), e.sin(), e.cos() * a.cos()]
    }

    /// The direction the light comes from, in the scene.
    pub fn dir_seen(&self, seen: Option<&Seen>) -> [f32; 3] {
        let d = self.dir();
        match seen.filter(|_| self.from_camera) {
            Some(s) => [0, 1, 2].map(|k| (s.right[k] * d[0] as f64 + s.up[k] * d[1] as f64 + s.back[k] * d[2] as f64) as f32),
            None => d,
        }
    }

    /// Sets azimuth and elevation from a direction in the scene.
    pub fn set_dir_seen(&mut self, d: [f32; 3], seen: Option<&Seen>) {
        let along = |a: [f64; 3]| (a[0] * d[0] as f64 + a[1] * d[1] as f64 + a[2] * d[2] as f64) as f32;
        self.set_dir(match seen.filter(|_| self.from_camera) {
            Some(s) => [along(s.right), along(s.up), along(s.back)],
            None => d,
        });
    }

    /// Whether it changes the image besides adding light.
    pub fn has_relief(&self) -> bool {
        self.shape != 0.0 || self.edges != 0.0 || self.hollows != 0.0
    }

    /// Whether what it is set to do needs to know the camera.
    pub fn needs_camera(&self) -> bool {
        self.from_camera || self.edges != 0.0 || (self.hollows != 0.0 && self.hollow_reach <= 0.0)
    }

    /// Sets azimuth and elevation from a direction.
    pub fn set_dir(&mut self, d: [f32; 3]) {
        let n = (d[0] * d[0] + d[1] * d[1] + d[2] * d[2]).sqrt();
        if n < 1e-9 {
            return;
        }
        self.elevation = (d[1] / n).clamp(-1.0, 1.0).asin().to_degrees();
        self.azimuth = d[0].atan2(d[2]).to_degrees();
    }

    /// The light faces the surface at `p` with normal `n` (picked in the image): a
    /// directional light comes along the normal; a point or spot light stands
    /// `pick_distance` away along it, a spot aiming at the point.
    pub fn face(&mut self, p: [f32; 3], n: [f32; 3], seen: Option<&Seen>) {
        let l = (n[0] * n[0] + n[1] * n[1] + n[2] * n[2]).sqrt().max(1e-9);
        let n = n.map(|v| v / l);
        match self.light {
            LightType::Directional => self.set_dir_seen(n, seen),
            LightType::Point | LightType::Spot => {
                self.position = [0, 1, 2].map(|i| p[i] + n[i] * self.pick_distance);
                // a spot points back to the surface
                self.set_dir_seen(n.map(|v| -v), seen);
                if self.light == LightType::Point {
                    self.set_dir_seen(n, seen);
                }
            }
        }
    }
}

impl Engine {
    /// The camera of Relight node `n`: its camera input, else the one its render wrote in the EXR.
    pub fn relight_camera(&mut self, n: usize) -> Option<Seen> {
        let node = self.graph.get(n)?;
        let (inp, cam) = (node.inputs.first().copied().flatten(), node.inputs.get(1).copied().flatten());
        if let Some(c) = cam.and_then(|c| geo3d::camera_of(&self.graph, c)) {
            return Some(Seen::from_cam(&c));
        }
        // (its header read once)
        let file = self.upstream_file(inp?)?;
        if let Some(seen) = self.render_seen.get(&file) {
            return *seen;
        }
        let seen = Seen::from_exr(&file);
        self.render_seen.insert(file, seen);
        seen
    }

    /// `cam`: position of the camera input (specular), if any; `seen`: the camera of the relief.
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn relight_eval(&mut self, rp: &RelightParams, inp: usize, cam: Option<[f64; 3]>, seen: Option<Seen>, level: u32, missing: &[(usize, TileCoord)], key_of: &dyn Fn(TileCoord) -> TileKey, out: &mut [TileRef]) {
        let tiles: Vec<TileCoord> = missing.iter().map(|(_, t)| *t).collect();
        let ins = self.eval(inp, RGBA, level, &tiles);
        // nothing to add nor to shape: the image as it is
        let relief = rp.has_relief() && !rp.light_only;
        if !rp.add_light && !relief {
            for ((i, _), r) in missing.iter().zip(ins) {
                out[*i] = r;
            }
            return;
        }
        let layers = self.graph.layers(inp, &self.sources);
        let has = |name: &str| !name.is_empty() && layers.iter().any(|l| l.name == name);
        // no normals: the image as it is
        if !has(&rp.normal_layer) {
            for ((i, _), r) in missing.iter().zip(ins) {
                out[*i] = r;
            }
            return;
        }
        let pass = |e: &mut Engine, name: &str| -> (Vec<TileRef>, bool) {
            if has(name) {
                (e.eval(inp, name, level, &tiles), e.layer_is_float(inp, name))
            } else {
                (vec![NO_TILE; tiles.len()], false)
            }
        };
        let (ns, nf) = pass(self, &rp.normal_layer.clone());
        let (ps, pf) = pass(self, &rp.position_layer.clone());
        let (als, af) = pass(self, &rp.albedo_layer.clone());
        let (w, h) = self.graph.size(inp, &self.sources);
        let (lw, lh) = level_size(w, h, level);
        let d = rp.dir_seen(seen.as_ref());
        let gain = 2f32.powf(rp.exposure);
        let half = (rp.cone * 0.5).to_radians();
        let soft = rp.softness.to_radians().min(half);
        // block in the aux buffer: colour × gain, position, direction, camera, cone cosines,
        // falloff distance, wrap, specular, shininess
        let shin = (2.0 / rp.roughness.clamp(0.02, 1.0).powi(4) - 2.0).max(1.0);
        let c = cam.or(seen.map(|s| s.eye)).map(|c| c.map(|v| v as f32)).unwrap_or([0.0; 3]);
        let radius = rp.hollow_size.clamp(0.0, 12.0) / 100.0 * lw as f32;
        // how far a fold reaches: fixed, or the width looked at where the surface is
        let (reach, reach_far) = match seen {
            _ if rp.hollow_reach > 0.0 => (rp.hollow_reach, 0.0),
            Some(s) => (0.0, s.width as f32 * rp.hollow_size.clamp(0.0, 12.0) / 100.0),
            None => (1.0, 0.0),
        };
        let mut blk: Vec<u32> = [
            rp.color[0] * gain, rp.color[1] * gain, rp.color[2] * gain,
            rp.position[0], rp.position[1], rp.position[2],
            d[0], d[1], d[2],
            c[0], c[1], c[2],
            half.cos(), (half - soft).cos(),
            rp.falloff_ref, rp.wrap, rp.specular, shin,
            rp.shape, if seen.is_some() { rp.edges } else { 0.0 }, rp.edge_width.max(0.01), rp.edge_light.clamp(0.0, 1.0),
            rp.edge_color[0], rp.edge_color[1], rp.edge_color[2],
            rp.hollows, reach, reach_far,
        ]
        .iter()
        .map(|f| f.to_bits())
        .collect();
        if relief && rp.hollows != 0.0 {
            blk.extend(self.hollow_block(rp, inp, level, &tiles, radius));
        }
        let Some(off) = self.push_aux(&blk) else { return };
        let mut p = [0.0f32; 16];
        p[0] = match rp.light {
            LightType::Directional => 0.0,
            LightType::Point => 1.0,
            LightType::Spot => 2.0,
        };
        p[1] = nf as u32 as f32;
        p[2] = pf as u32 as f32;
        p[3] = af as u32 as f32;
        p[4] = cam.is_some() as u32 as f32;
        p[5] = rp.light_only as u32 as f32;
        p[6] = rp.add_light as u32 as f32;
        p[7] = relief as u32 as f32;
        let mut jobs = Vec::with_capacity(missing.len());
        for (k, (i, t)) in missing.iter().enumerate() {
            let Some(r) = self.alloc_ref(key_of(*t), false) else { continue };
            let mut j = Job::new(r[0], level, *t, lw, lh, p);
            j.a[0] = ins[k][0];
            (j.a[1], j.b[1]) = (ns[k][0], ns[k][1]);
            (j.a[2], j.b[2]) = (ps[k][0], ps[k][1]);
            (j.a[3], j.b[3]) = (als[k][0], als[k][1]);
            j.pad2 = off;
            jobs.push(j);
            out[*i] = r;
        }
        self.dispatch(Kernel::Relight, &jobs);
    }

    /// What the hollows read around `tiles`: the offsets (hollow_offsets), then the tiles of the
    /// normals and the positions within `radius` pixels: first tile, number of tiles each way, and
    /// four slots per tile (N, its second part, P, its second part).
    fn hollow_block(&mut self, rp: &RelightParams, inp: usize, level: u32, tiles: &[TileCoord], radius: f32) -> Vec<u32> {
        let mut blk = hollow_offsets(radius);
        let (w, h) = self.graph.size(inp, &self.sources);
        let (lw, lh) = level_size(w, h, level);
        let (gx, gy) = tile_grid(lw, lh);
        let ring = (radius.ceil() as u32).div_ceil(TILE);
        let around = |v: fn(&TileCoord) -> u32, most: u32| {
            let (a, b) = tiles.iter().map(v).fold((u32::MAX, 0), |(a, b), t| (a.min(t), b.max(t)));
            (a.saturating_sub(ring), (b + ring + 1).min(most))
        };
        let ((x0, x1), (y0, y1)) = (around(|t| t.tx, gx), around(|t| t.ty, gy));
        let need: Vec<TileCoord> = (y0..y1).flat_map(|ty| (x0..x1).map(move |tx| TileCoord { tx, ty })).collect();
        let n = self.eval(inp, &rp.normal_layer, level, &need);
        let has_p = self.graph.layers(inp, &self.sources).iter().any(|l| l.name == rp.position_layer);
        let p = if has_p { self.eval(inp, &rp.position_layer, level, &need) } else { vec![NO_TILE; need.len()] };
        blk.extend([x0, y0, x1 - x0, y1 - y0]);
        for (n, p) in n.iter().zip(&p) {
            blk.extend([n[0], n[1], p[0], p[1]]);
        }
        blk
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn direction_et_choix() {
        let mut r = RelightParams { azimuth: 90.0, elevation: 0.0, ..Default::default() };
        let d = r.dir();
        assert!((d[0] - 1.0).abs() < 1e-6 && d[1].abs() < 1e-6 && d[2].abs() < 1e-6);
        r.set_dir([0.0, 1.0, 0.0]);
        assert!((r.elevation - 90.0).abs() < 1e-4);
        // picked: a point light 50 units off the surface, along its normal
        r.light = LightType::Point;
        r.face([1.0, 2.0, 3.0], [0.0, 0.0, 2.0], None);
        assert_eq!(r.position, [1.0, 2.0, 53.0]);
        // a spot aims back at the point
        r.light = LightType::Spot;
        r.face([0.0, 0.0, 0.0], [1.0, 0.0, 0.0], None);
        let d = r.dir();
        assert!((d[0] + 1.0).abs() < 1e-5, "{d:?}");
    }
}
