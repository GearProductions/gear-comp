//! Position to Points: a render's position pass (P, world space) turned into a 3D point cloud,
//! each point coloured by the image, so the render's geometry is seen in the 3D view and in
//! Render3D, and cards, cameras, lights and the nodes that work on positions are lined up
//! against it.
//!
//! The points are read on the processor: the node's input evaluated at full resolution, its
//! position, normal and colour layers read back one row of tiles at a time, one pixel kept in
//! step × step (the step grows on its own past `max_points`), empty pixels left out (alpha 0,
//! or a position of (0, 0, 0)). The cloud is kept per node hash (its input's included), so a
//! new frame or a new setting reads it again.
//!
//! Drawing: a point is a square facing the camera, `point_size` pixels wide at the output's full
//! resolution (at least one pixel at any level). The points of a scene are splatted on the
//! processor into one tile per output tile, the nearest point of each pixel with its depth
//! (`splat`); the Render3D kernel sorts that fragment with its cards and meshes, so the points
//! hide what is behind them and are hidden by what is in front. The 3D view renders through
//! Render3D, so it draws them the same way. Points are not lit by the scene's lights (their
//! colour is the render's, already lit); points without colour are shaded by their normal
//! facing the camera, as a plain mesh is. With motion blur, they are drawn at the frame's
//! camera on every instant.
//!
//! Scatter Points: points made from nothing, for dust or particles floating around a shot.
//! `count` points spread uniformly in a box (`center`, `size`), each one drawn from a hash of
//! the seed and its number, so the same seed gives the same points on every machine. They
//! move by a velocity shared by all and a drift of their own, and wrap around inside the box,
//! so a long shot keeps its density; their place at a frame is computed, never simulated.
//!
//! Points sized in scene units (Scatter Points, and Position to Points with `size_in_world`)
//! are drawn by the size they would have on screen: `size` × focal / aperture × output width
//! / depth pixels, smaller with distance (`world_width_px`). A point below one pixel is drawn
//! on one pixel, its alpha times the share of the pixel it would cover, so far dust fades
//! instead of flickering; a disc is soft and antialiased, a square covers what it overlaps.
//! These points are composited front to back between themselves and with the pixel-wide
//! points, and the result goes into the Render3D kernel as the same one fragment per pixel,
//! at the nearest point's depth. With motion blur they are drawn at every instant, by that
//! instant's camera and moved by their velocity, and the instants averaged. The data passes
//! (depth, P, N, motion) take the nearest point that covers at least half a pixel.

use crate::geo3d::{apply4, inv4, mul4, Cam, M4};
use crate::*;

/// Settings of a Position to Points node.
#[derive(Clone, Debug, PartialEq, serde::Serialize, serde::Deserialize)]
#[serde(default)]
pub struct PositionToPointsParams {
    /// Position layer (world space). Missing from the image: the first float layer of three
    /// channels or more named like a position (`position_layer`).
    pub position: String,
    /// Normal layer (empty: none); it shades the points drawn without colour.
    pub normal: String,
    /// Colour layer (empty: white points).
    pub colour: String,
    /// One pixel kept in step × step.
    pub step: u32,
    /// Past this count, the step grows until the cloud fits.
    pub max_points: u32,
    /// Width of a point, in pixels of the output at full resolution (in scene units with
    /// `size_in_world`).
    pub point_size: f32,
    /// Empty pixels left out: alpha 0, or a position of (0, 0, 0).
    pub skip_empty: bool,
    /// `point_size` in scene units: the points get smaller with distance (scenes saved before
    /// it: pixels).
    pub size_in_world: bool,
}

impl Default for PositionToPointsParams {
    fn default() -> Self {
        PositionToPointsParams { position: "P".into(), normal: "N".into(), colour: RGBA.into(), step: 4, max_points: 2_000_000, point_size: 2.0, skip_empty: true, size_in_world: false }
    }
}

/// Settings of a Scatter Points node.
#[derive(Clone, Debug, PartialEq, serde::Serialize, serde::Deserialize)]
#[serde(default)]
pub struct ScatterPointsParams {
    /// Number of points (at most `MAX_SCATTER`).
    pub count: u32,
    /// Another seed, other points.
    pub seed: u32,
    /// The box the points fill, in scene units.
    pub center: [f32; 3],
    pub size: [f32; 3],
    /// Width of a point in scene units.
    pub point_size: f32,
    /// 0..1: each point's width × a random factor in [1 − v, 1].
    pub size_variation: f32,
    /// Colour of the points (not lit by the scene).
    pub colour: [f32; 3],
    /// 0..1: each point's colour × a random factor in [1 − v, 1].
    pub brightness_variation: f32,
    pub opacity: f32,
    /// Scene units per frame, the same for every point.
    pub velocity: [f32; 3],
    /// Scene units per frame each point also moves, in a direction of its own.
    pub drift: f32,
    /// The frame the points are at their first places.
    pub start_frame: i32,
    /// "disc" (soft and round) or "square".
    pub shape: String,
}

impl Default for ScatterPointsParams {
    fn default() -> Self {
        ScatterPointsParams {
            count: 2000,
            seed: 1,
            center: [0.0; 3],
            size: [10.0; 3],
            point_size: 0.02,
            size_variation: 0.0,
            colour: [1.0; 3],
            brightness_variation: 0.0,
            opacity: 1.0,
            velocity: [0.0; 3],
            drift: 0.0,
            start_frame: 1,
            shape: "disc".into(),
        }
    }
}

/// Most points a Scatter Points node makes (44 bytes each).
pub const MAX_SCATTER: u32 = 5_000_000;

/// A number in [0, 1) drawn for point `i` of seed `seed`, stream `k`: a hash of the three
/// (integer arithmetic only, so every machine draws the same).
fn draw(seed: u32, i: u32, k: u32) -> f64 {
    let mut z = ((seed as u64) << 32 | i as u64).wrapping_mul(0x9E37_79B9_7F4A_7C15) ^ (k as u64).wrapping_mul(0xD1B5_4A32_D192_ED03);
    z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
    z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
    z ^= z >> 31;
    // 53 bits: exact in a double
    (z >> 11) as f64 / (1u64 << 53) as f64
}

impl ScatterPointsParams {
    /// The points move from frame to frame.
    pub fn moving(&self) -> bool {
        self.velocity.iter().any(|v| *v != 0.0) || self.drift != 0.0
    }

    /// Drawn as discs (otherwise squares).
    pub fn disc(&self) -> bool {
        self.shape != "square"
    }

    /// Direction of point `i`'s drift: a random unit vector, drawn in the cube and kept inside
    /// the sphere (no sine or logarithm, whose last digit can differ between machines).
    fn drift_dir(&self, i: u32) -> [f64; 3] {
        for k in 0..64 {
            let v = [0, 1, 2].map(|a| 2.0 * draw(self.seed, i, 16 + 3 * k + a) - 1.0);
            let l2 = v[0] * v[0] + v[1] * v[1] + v[2] * v[2];
            if l2 > 1e-6 && l2 <= 1.0 {
                let l = l2.sqrt();
                return v.map(|x| x / l);
            }
        }
        [0.0, 0.0, 1.0]
    }

    /// The points at frame `frame`: in the box, moved by their velocity since `start_frame`
    /// and wrapped back inside; each with its colour, its width factor and (when moving) its
    /// velocity, for motion blur within the frame.
    pub fn points_at(&self, frame: f64) -> PointCloud {
        let n = self.count.min(MAX_SCATTER) as usize;
        let moving = self.moving();
        let mut out = PointCloud { coloured: true, step: 1, ..Default::default() };
        out.pos.reserve(n);
        out.col.reserve(n);
        out.scale.reserve(n);
        let t = frame - self.start_frame as f64;
        let sv = self.size_variation.clamp(0.0, 1.0) as f64;
        let bv = self.brightness_variation.clamp(0.0, 1.0) as f64;
        for i in 0..n as u32 {
            let s = self.seed;
            let v = if moving {
                let d = self.drift_dir(i);
                [0, 1, 2].map(|a| self.velocity[a] as f64 + self.drift as f64 * d[a])
            } else {
                [0.0; 3]
            };
            let p = [0, 1, 2].map(|a| {
                let (c, w) = (self.center[a] as f64, self.size[a].abs() as f64);
                let lo = c - w / 2.0;
                let x = lo + draw(s, i, a as u32) * w + v[a] * t;
                // back inside the box (it keeps its density over a long shot)
                if w > 0.0 {
                    lo + (x - lo).rem_euclid(w)
                } else {
                    x
                }
            });
            let b = 1.0 - bv * draw(s, i, 3);
            out.pos.push(p.map(|x| x as f32));
            out.col.push(self.colour.map(|c| (c as f64 * b) as f32));
            out.scale.push((1.0 - sv * draw(s, i, 4)) as f32);
            if moving {
                out.vel.push(v.map(|x| x as f32));
            }
        }
        out
    }

    /// The box's eight corners, in the node's space.
    pub fn corners(&self) -> [[f64; 3]; 8] {
        std::array::from_fn(|k| {
            [0, 1, 2].map(|a| {
                let side = if (k >> a) & 1 == 0 { -0.5 } else { 0.5 };
                self.center[a] as f64 + side * self.size[a].abs() as f64
            })
        })
    }
}

impl PositionToPointsParams {
    /// The position layer read among `layers`: the one chosen when the image has it, else the
    /// first float layer of three channels or more whose name has a "P" or "position" in it.
    pub fn position_layer(&self, layers: &[LayerDesc]) -> Option<String> {
        if layers.iter().any(|l| l.name == self.position) {
            return Some(self.position.clone());
        }
        layers.iter().find(|l| l.float && l.channels.len() >= 3 && (l.name.contains('P') || l.name.to_lowercase().contains("position"))).map(|l| l.name.clone())
    }

    /// The normal layer read, when chosen and in the image.
    pub fn normal_layer(&self, layers: &[LayerDesc]) -> Option<String> {
        (!self.normal.is_empty() && layers.iter().any(|l| l.name == self.normal)).then(|| self.normal.clone())
    }

    /// The colour layer read, when chosen and in the image.
    pub fn colour_layer(&self, layers: &[LayerDesc]) -> Option<String> {
        (!self.colour.is_empty() && layers.iter().any(|l| l.name == self.colour)).then(|| self.colour.clone())
    }
}

/// The step used on a w × h image: the one chosen, grown until at most `max_points` pixels are
/// kept.
pub fn effective_step(w: u32, h: u32, step: u32, max_points: u32) -> u32 {
    let mut s = step.max(1);
    let max = max_points.max(1) as u64;
    while (w.div_ceil(s) as u64) * (h.div_ceil(s) as u64) > max && s < w.max(h).max(1) {
        s += 1;
    }
    s
}

/// The points of a Position to Points node, in its world (P's space).
#[derive(Clone, Debug, Default, PartialEq)]
pub struct PointCloud {
    pub pos: Vec<[f32; 3]>,
    /// Straight colour of each point (white without a colour layer).
    pub col: Vec<[f32; 3]>,
    /// Normal of each point (empty without a normal layer).
    pub nrm: Vec<[f32; 3]>,
    /// The points have the image's colour (otherwise white, shaded by their normal).
    pub coloured: bool,
    /// The step used (see `effective_step`).
    pub step: u32,
    /// Width factor of each point (empty: 1), times the instance's size.
    pub scale: Vec<f32>,
    /// Velocity of each point, units per frame (empty: still): at `dt` frames from the
    /// cloud's, a point is at pos + vel × dt.
    pub vel: Vec<[f32; 3]>,
}

impl PointCloud {
    pub fn len(&self) -> usize {
        self.pos.len()
    }

    pub fn is_empty(&self) -> bool {
        self.pos.is_empty()
    }

    /// Smallest box holding the points (None without points).
    pub fn bounds(&self) -> Option<([f32; 3], [f32; 3])> {
        let mut it = self.pos.iter();
        let first = *it.next()?;
        Some(it.fold((first, first), |(lo, hi), p| ([0, 1, 2].map(|k| lo[k].min(p[k])), [0, 1, 2].map(|k| hi[k].max(p[k])))))
    }
}

/// A pixel of a layer: its four channels at (x, y), full resolution, y down.
pub type PixelAt<'a> = &'a dyn Fn(u32, u32) -> [f32; 4];

/// Adds to `out` the points of rows `rows` of a w × h image (only the rows and columns on the
/// step's grid, from (0, 0)): position, optional normal and colour read by the functions given.
#[allow(clippy::too_many_arguments)]
pub fn extract_rows(pp: &PositionToPointsParams, w: u32, step: u32, rows: std::ops::Range<u32>, pos: PixelAt, nrm: Option<PixelAt>, col: Option<PixelAt>, out: &mut PointCloud) {
    let step = step.max(1);
    out.step = step;
    out.coloured = col.is_some();
    let first = rows.start.div_ceil(step) * step;
    for y in (first..rows.end).step_by(step as usize) {
        for x in (0..w).step_by(step as usize) {
            let p4 = pos(x, y);
            let p = [p4[0], p4[1], p4[2]];
            if !p.iter().all(|v| v.is_finite()) {
                continue;
            }
            let c = col.map(|f| f(x, y));
            if pp.skip_empty && (p == [0.0; 3] || c.is_some_and(|c| c[3] <= 0.0)) {
                continue;
            }
            // straight colour (the image is premultiplied)
            let rgb = match c {
                Some(c) if c[3] > 0.0 && c[3] != 1.0 => [c[0] / c[3], c[1] / c[3], c[2] / c[3]],
                Some(c) => [c[0], c[1], c[2]],
                None => [1.0; 3],
            };
            out.pos.push(p);
            out.col.push(rgb);
            if let Some(f) = nrm {
                let n = f(x, y);
                out.nrm.push(if n[..3].iter().all(|v| v.is_finite()) { [n[0], n[1], n[2]] } else { [0.0; 3] });
            }
        }
    }
}

/// The points of a whole w × h image (see `extract_rows`), the step grown past `max_points`.
pub fn extract_points(pp: &PositionToPointsParams, w: u32, h: u32, pos: PixelAt, nrm: Option<PixelAt>, col: Option<PixelAt>) -> PointCloud {
    let step = effective_step(w, h, pp.step, pp.max_points);
    let mut out = PointCloud { step, coloured: col.is_some(), ..Default::default() };
    extract_rows(pp, w, step, 0..h, pos, nrm, col, &mut out);
    out
}

/// Points of a scene placed in the world: a Position to Points or Scatter Points node's cloud
/// under its axes, with its point size.
#[derive(Clone, Debug, Default)]
pub struct PointsInst {
    pub node: usize,
    pub world: M4,
    pub cloud: Arc<PointCloud>,
    /// Width of a point: full-resolution pixels, or scene units with `world_size`.
    pub size: f32,
    pub world_size: bool,
    /// Sized in scene units: soft round points (otherwise squares), and their opacity.
    pub disc: bool,
    pub opacity: f32,
}

/// Width in full-resolution pixels of a point `size` scene units wide at `depth` in front of
/// `cam`, in an output `out_w` pixels wide: perspective, size × focal / aperture × width /
/// depth (the horizontal scale of the camera's projection, `Cam::k`, which also counts the
/// screen window and a vertical fit).
pub fn world_width_px(size: f64, cam: &Cam, out_size: (u32, u32), depth: f64) -> f64 {
    size * cam.k(out_size.0, out_size.1)[0][0] / depth.max(1e-12)
}

/// Share of a pixel a disc `w` pixels wide covers, its soft edge counted: the integral of
/// `disc_alpha` over the disc, 2π × 0.2875 × (w / 2)² (0.125 inside half the radius, 0.1625 in
/// the smoothstep).
const DISC_AREA: f64 = std::f64::consts::PI * 0.2875 / 2.0;

/// Widest a point is drawn, in pixels (a speck against the lens would fill the frame and cost
/// as much).
const MAX_POINT_PX: f64 = 1024.0;

/// A disc's alpha at `u` = distance / radius: full inside half the radius, then falling
/// smoothly to 0 at the edge.
fn disc_alpha(u: f64) -> f64 {
    let t = ((u - 0.5) / 0.5).clamp(0.0, 1.0);
    1.0 - t * t * (3.0 - 2.0 * t)
}

/// Share of its alpha a point below one pixel gives the pixel it falls on: the area it would
/// cover, over the pixel's.
pub fn subpixel_coverage(width: f64, disc: bool) -> f64 {
    let w = width.clamp(0.0, 1.0);
    if disc {
        DISC_AREA * w * w
    } else {
        w * w
    }
}

/// The pixels of a `lw` × `lh` image a point centred at (px, py), `width` pixels wide, covers,
/// each with its coverage (0..1): one pixel below one pixel wide (`subpixel_coverage`); a
/// square its overlap with each pixel; a disc its alpha at each pixel's centre, or under four
/// pixels wide averaged over 4 × 4 places in the pixel (its soft edge is then narrower than a
/// pixel).
fn footprint(px: f64, py: f64, width: f64, disc: bool, lw: u32, lh: u32, mut f: impl FnMut(i64, i64, f32)) {
    let inside = |x: i64, y: i64| x >= 0 && y >= 0 && x < lw as i64 && y < lh as i64;
    if width < 1.0 {
        let (x, y) = (px.floor() as i64, py.floor() as i64);
        let c = subpixel_coverage(width, disc);
        if inside(x, y) && c > 0.0 {
            f(x, y, c as f32);
        }
        return;
    }
    let r = width.min(MAX_POINT_PX) / 2.0;
    let (x0, x1) = (((px - r).floor() as i64).max(0), ((px + r).floor() as i64).min(lw as i64 - 1));
    let (y0, y1) = (((py - r).floor() as i64).max(0), ((py + r).floor() as i64).min(lh as i64 - 1));
    let over = |a: f64, lo: f64, hi: f64| (hi.min(a + 1.0) - lo.max(a)).max(0.0);
    for y in y0..=y1 {
        for x in x0..=x1 {
            let (xf, yf) = (x as f64, y as f64);
            let c = if !disc {
                over(xf, px - r, px + r) * over(yf, py - r, py + r)
            } else if width < 4.0 {
                let mut s = 0.0;
                for k in 0..16 {
                    let (sx, sy) = (xf + ((k % 4) as f64 + 0.5) / 4.0, yf + ((k / 4) as f64 + 0.5) / 4.0);
                    s += disc_alpha((sx - px).hypot(sy - py) / r);
                }
                s / 16.0
            } else {
                disc_alpha((xf + 0.5 - px).hypot(yf + 0.5 - py) / r)
            };
            if c > 0.0 {
                f(x, y, c as f32);
            }
        }
    }
}

/// A point that covers at least this share of a pixel gives that pixel its depth, position,
/// normal and motion (a faint speck does not take over the depth of what is behind it).
const SOLID: f32 = 0.5;

/// The nearest point of each pixel of an output tile: its depth (0: no point) and its value
/// for the pass rendered (colour, depth, P, N or motion).
#[derive(Clone, Debug)]
pub struct Splat {
    pub depth: Vec<f32>,
    pub value: Vec<[f32; 4]>,
}

/// What the points are splatted for: the pass (Render3D's numbers: 0 rgba, 1 depth, 2 P, 3 N,
/// 4 motion), the depth as its inverse, and for the motion pass the cameras at the next and
/// previous frames.
#[derive(Clone, Copy, Default)]
pub struct SplatPass {
    pub pass: u32,
    pub inverse_depth: bool,
    pub next: Option<Cam>,
    pub prev: Option<Cam>,
}

/// The points of `clouds` seen by `cam` in a w × h output at `level`, on `tiles`: per tile, the
/// nearest point of each pixel (None for a tile no point reaches). A point is a square facing
/// the camera, its size in full-resolution pixels (at least one pixel at any level), between
/// the camera's near and far planes; points sized in scene units are drawn as `splat_over`
/// says, at the camera's instant.
pub fn splat(clouds: &[PointsInst], cam: &Cam, how: SplatPass, out_size: (u32, u32), level: u32, tiles: &[TileCoord]) -> Vec<Option<Splat>> {
    splat_over(clouds, cam, &[], how, out_size, level, tiles)
}

/// Where a point falls and what it shows, for the pass values.
struct Seen<'a> {
    inst: &'a PointsInst,
    /// Inverse transpose of the placement (normals), and the camera's position.
    nm: Option<[[f64; 3]; 3]>,
    eye: [f64; 3],
}

impl Seen<'_> {
    /// Value of point `i` at local position `p` for the pass (straight colour and alpha 1 for
    /// the image), its full-resolution pixel `now` and depth `d`.
    fn value(&self, i: usize, p: [f64; 3], now: [f64; 2], d: f64, how: &SplatPass, out_size: (u32, u32)) -> [f32; 4] {
        let (inst, cl, eye) = (self.inst, &self.inst.cloud, self.eye);
        let pw = || apply4(&inst.world, p);
        let normal = || -> [f64; 3] {
            let (Some(n), Some(nm)) = (cl.nrm.get(i), self.nm) else { return [0.0; 3] };
            let n = [n[0] as f64, n[1] as f64, n[2] as f64];
            let mut v = [0, 1, 2].map(|r| nm[r][0] * n[0] + nm[r][1] * n[1] + nm[r][2] * n[2]);
            let l = (v[0] * v[0] + v[1] * v[1] + v[2] * v[2]).sqrt();
            if l <= 0.0 {
                return [0.0; 3];
            }
            v = v.map(|x| x / l);
            // turned towards the camera
            let q = pw();
            if v[0] * (eye[0] - q[0]) + v[1] * (eye[1] - q[1]) + v[2] * (eye[2] - q[2]) < 0.0 {
                v = v.map(|x| -x);
            }
            v
        };
        match how.pass {
            1 => [if how.inverse_depth { 1.0 / d.max(1e-20) } else { d } as f32, 0.0, 0.0, 1.0],
            2 => {
                let q = pw();
                [q[0] as f32, q[1] as f32, q[2] as f32, 1.0]
            }
            3 => {
                let n = normal();
                [n[0] as f32, n[1] as f32, n[2] as f32, 1.0]
            }
            4 => {
                // full-resolution pixels moved to the next and from the previous frame, y up;
                // a moving point a frame further along its velocity
                let v = cl.vel.get(i).map_or([0.0; 3], |v| [v[0] as f64, v[1] as f64, v[2] as f64]);
                let full = |c: Option<Cam>, p: [f64; 3]| -> Option<[f64; 2]> {
                    let c = c?;
                    let q = apply4(&inv4(&c.world)?, apply4(&inst.world, p));
                    if q[2] >= 0.0 {
                        return None;
                    }
                    let kk = c.k(out_size.0, out_size.1);
                    Some([kk[0][0] * (q[0] / -q[2]) + kk[0][2], kk[1][1] * (q[1] / -q[2]) + kk[1][2]])
                };
                let mv = |c: Option<Cam>, s: f64| full(c, [p[0] + s * v[0], p[1] + s * v[1], p[2] + s * v[2]]).map_or([0.0; 2], |n| [n[0] - now[0], n[1] - now[1]]);
                let (f, b) = (mv(how.next, 1.0), mv(how.prev, -1.0));
                [f[0] as f32, -f[1] as f32, b[0] as f32, -b[1] as f32]
            }
            _ => {
                let col = cl.col.get(i).copied().unwrap_or([1.0; 3]);
                let lit = if !cl.coloured && !cl.nrm.is_empty() {
                    // a white point: lit from the camera, to read its shape
                    let n = normal();
                    let q = pw();
                    let v = [eye[0] - q[0], eye[1] - q[1], eye[2] - q[2]];
                    let l = (v[0] * v[0] + v[1] * v[1] + v[2] * v[2]).sqrt().max(1e-20);
                    (0.25 + 0.75 * ((n[0] * v[0] + n[1] * v[1] + n[2] * v[2]) / l).abs()) as f32
                } else {
                    1.0
                };
                [col[0] * lit, col[1] * lit, col[2] * lit, 1.0]
            }
        }
    }
}

/// [`splat`] with the instants of a motion-blurred image: `instants` holds the camera of each
/// and its time in frames from the clouds' (empty: `cam`, at the clouds' time). The points
/// sized in pixels are drawn once, by `cam`, opaque, the nearest winning. The points sized in
/// scene units are drawn at every instant (moved by their velocity × its time, seen by its
/// camera), nearest first, each over what is behind it in the pixel (hidden by a nearer
/// pixel-sized point); the instants are averaged, over the pixel-sized point when there is
/// one, at the depth of the nearest point. For a data pass (one instant), a point sized in
/// scene units counts where it covers at least half the pixel (`SOLID`), the nearest winning.
#[allow(clippy::too_many_arguments)]
pub fn splat_over(clouds: &[PointsInst], cam: &Cam, instants: &[(Cam, f64)], how: SplatPass, out_size: (u32, u32), level: u32, tiles: &[TileCoord]) -> Vec<Option<Splat>> {
    let (w, h) = out_size;
    let (lw, lh) = level_size(w, h, level);
    let (gx, gy) = tile_grid(lw, lh);
    let t = TILE as i64;
    let n = (TILE * TILE) as usize;
    // tile of the grid → its place in `tiles`
    let mut at = vec![usize::MAX; (gx * gy) as usize];
    for (i, tc) in tiles.iter().enumerate() {
        if tc.tx < gx && tc.ty < gy {
            at[(tc.ty * gx + tc.tx) as usize] = i;
        }
    }
    // pixel → (its tile's place in `tiles`, its place in the tile)
    let cell = |x: i64, y: i64| -> Option<(usize, usize)> {
        let ti = at[((y / t) as u32 * gx + (x / t) as u32) as usize];
        (ti != usize::MAX).then(|| (ti, ((y % t) * t + (x % t)) as usize))
    };
    let mut out: Vec<Option<Splat>> = vec![None; tiles.len()];
    let new_splat = || Splat { depth: vec![0.0; n], value: vec![[0.0; 4]; n] };
    let s = (1u32 << level) as f64;
    fn seen_by<'a>(inst: &'a PointsInst, c: &Cam) -> Seen<'a> {
        // normals: by the inverse transpose of the placement
        let nm = inv4(&inst.world).map(|wi| [[wi[0][0], wi[1][0], wi[2][0]], [wi[0][1], wi[1][1], wi[2][1]], [wi[0][2], wi[1][2], wi[2][2]]]);
        Seen { inst, nm, eye: apply4(&c.world, [0.0; 3]) }
    }
    // the points sized in pixels: opaque squares, the nearest winning
    if let Some(view) = inv4(&cam.world) {
        let k = cam.k(w, h);
        for inst in clouds.iter().filter(|c| !c.world_size) {
            let cl = &inst.cloud;
            let m = mul4(&view, &inst.world);
            let sn = seen_by(inst, cam);
            let half = (inst.size.max(0.0) as f64 / s).max(1.0) / 2.0;
            for (i, p) in cl.pos.iter().enumerate() {
                let p = [p[0] as f64, p[1] as f64, p[2] as f64];
                let c = apply4(&m, p);
                let d = -c[2];
                if d < cam.near.max(1e-9) || d > cam.far {
                    continue;
                }
                // full-resolution pixel (y down), then this level's
                let fx = k[0][0] * (c[0] / d) + k[0][2];
                let fy = k[1][1] * (c[1] / d) + k[1][2];
                let (px, py) = (fx / s, fy / s);
                let x0 = (px - half + 0.5).floor() as i64;
                let x1 = (px + half - 0.5).floor() as i64;
                let y0 = (py - half + 0.5).floor() as i64;
                let y1 = (py + half - 0.5).floor() as i64;
                if x1 < 0 || y1 < 0 || x0 >= lw as i64 || y0 >= lh as i64 {
                    continue;
                }
                let value = sn.value(i, p, [fx, fy], d, &how, out_size);
                let df = d as f32;
                for y in y0.max(0)..=y1.min(lh as i64 - 1) {
                    for x in x0.max(0)..=x1.min(lw as i64 - 1) {
                        let Some((ti, j)) = cell(x, y) else { continue };
                        let sp = out[ti].get_or_insert_with(new_splat);
                        if sp.depth[j] == 0.0 || df < sp.depth[j] {
                            sp.depth[j] = df;
                            sp.value[j] = value;
                        }
                    }
                }
            }
        }
    }
    let world: Vec<&PointsInst> = clouds.iter().filter(|c| c.world_size && c.opacity > 0.0).collect();
    if world.is_empty() {
        return out;
    }
    // where a point sized in scene units falls at one instant: depth, full-resolution pixel,
    // width in this level's pixels, its instance and number
    struct Drop {
        d: f64,
        fx: f64,
        fy: f64,
        width: f64,
        inst: u32,
        i: u32,
    }
    let drops = |c: &Cam, dt: f64| -> Vec<Drop> {
        let mut v = Vec::new();
        let Some(view) = inv4(&c.world) else { return v };
        let k = c.k(w, h);
        for (ii, inst) in world.iter().enumerate() {
            let cl = &inst.cloud;
            let m = mul4(&view, &inst.world);
            for (i, p) in cl.pos.iter().enumerate() {
                let mut p = [p[0] as f64, p[1] as f64, p[2] as f64];
                if let Some(vel) = cl.vel.get(i).filter(|_| dt != 0.0) {
                    p = [p[0] + vel[0] as f64 * dt, p[1] + vel[1] as f64 * dt, p[2] + vel[2] as f64 * dt];
                }
                let q = apply4(&m, p);
                let d = -q[2];
                if d < c.near.max(1e-9) || d > c.far {
                    continue;
                }
                let size = inst.size.max(0.0) as f64 * cl.scale.get(i).map_or(1.0, |f| *f as f64);
                // (pixels of this level: the full-resolution width over 2^level)
                let width = world_width_px(size, c, out_size, d) / s;
                let fx = k[0][0] * (q[0] / d) + k[0][2];
                let fy = k[1][1] * (q[1] / d) + k[1][2];
                let r = width.min(MAX_POINT_PX) / 2.0 + 1.0;
                if fx / s + r < 0.0 || fy / s + r < 0.0 || fx / s - r > lw as f64 || fy / s - r > lh as f64 {
                    continue;
                }
                v.push(Drop { d, fx, fy, width, inst: ii as u32, i: i as u32 });
            }
        }
        v
    };
    let local = |dr: &Drop, dt: f64| -> [f64; 3] {
        let cl = &world[dr.inst as usize].cloud;
        let p = cl.pos[dr.i as usize];
        let v = cl.vel.get(dr.i as usize).filter(|_| dt != 0.0).copied().unwrap_or([0.0; 3]);
        [0, 1, 2].map(|a| p[a] as f64 + v[a] as f64 * dt)
    };
    if how.pass != 0 {
        // data pass: the nearest point covering at least half the pixel
        let sns: Vec<Seen> = world.iter().map(|inst| seen_by(inst, cam)).collect();
        for dr in drops(cam, 0.0) {
            let inst = world[dr.inst as usize];
            let value = sns[dr.inst as usize].value(dr.i as usize, local(&dr, 0.0), [dr.fx, dr.fy], dr.d, &how, out_size);
            let df = dr.d as f32;
            footprint(dr.fx / s, dr.fy / s, dr.width, inst.disc, lw, lh, |x, y, c| {
                if c * inst.opacity.min(1.0) < SOLID {
                    return;
                }
                let Some((ti, j)) = cell(x, y) else { return };
                let sp = out[ti].get_or_insert_with(new_splat);
                if sp.depth[j] == 0.0 || df < sp.depth[j] {
                    sp.depth[j] = df;
                    sp.value[j] = value;
                }
            });
        }
        return out;
    }
    let one = [(*cam, 0.0)];
    let instants = if instants.is_empty() { &one[..] } else { instants };
    // per tile: the instants' colours added up (premultiplied), and the nearest point's depth
    let mut sum: Vec<Option<Splat>> = vec![None; tiles.len()];
    for (c, dt) in instants {
        let mut ds = drops(c, *dt);
        // nearest first: each point goes under what is already in the pixel
        ds.sort_by(|a, b| a.d.total_cmp(&b.d));
        let sns: Vec<Seen> = world.iter().map(|inst| seen_by(inst, c)).collect();
        let mut acc: Vec<Option<Vec<[f32; 4]>>> = vec![None; tiles.len()];
        for dr in &ds {
            let inst = world[dr.inst as usize];
            let col = sns[dr.inst as usize].value(dr.i as usize, local(dr, *dt), [dr.fx, dr.fy], dr.d, &how, out_size);
            let (df, op) = (dr.d as f32, inst.opacity.clamp(0.0, 1.0));
            footprint(dr.fx / s, dr.fy / s, dr.width, inst.disc, lw, lh, |x, y, cv| {
                let Some((ti, j)) = cell(x, y) else { return };
                // hidden by a nearer point sized in pixels
                if let Some(o) = &out[ti] {
                    if o.depth[j] > 0.0 && df >= o.depth[j] {
                        return;
                    }
                }
                let a = &mut acc[ti].get_or_insert_with(|| vec![[0.0; 4]; n])[j];
                let k = (1.0 - a[3]) * op * cv;
                if k <= 0.0 {
                    return;
                }
                *a = [a[0] + k * col[0], a[1] + k * col[1], a[2] + k * col[2], a[3] + k];
                let sp = sum[ti].get_or_insert_with(new_splat);
                if sp.depth[j] == 0.0 || df < sp.depth[j] {
                    sp.depth[j] = df;
                }
            });
        }
        for (ti, a) in acc.into_iter().enumerate() {
            let (Some(a), Some(sp)) = (a, sum[ti].as_mut()) else { continue };
            for j in 0..n {
                for ch in 0..4 {
                    sp.value[j][ch] += a[j][ch];
                }
            }
        }
    }
    // the instants averaged, over the point sized in pixels behind them
    let k = 1.0 / instants.len() as f32;
    for (ti, sp) in sum.into_iter().enumerate() {
        let Some(sp) = sp else { continue };
        for j in 0..n {
            let m = sp.value[j].map(|v| v * k);
            if sp.depth[j] == 0.0 || m[3] <= 0.0 {
                continue;
            }
            let o = out[ti].get_or_insert_with(new_splat);
            let behind = if o.depth[j] > 0.0 { o.value[j] } else { [0.0; 4] };
            o.value[j] = [0, 1, 2, 3].map(|ch| m[ch] + (1.0 - m[3]) * behind[ch]);
            if o.depth[j] == 0.0 || sp.depth[j] < o.depth[j] {
                o.depth[j] = sp.depth[j];
            }
        }
    }
    out
}

/// Keys of the points' tiles: next to the Render3D tile they are drawn into.
const SPLAT_VALUE: u64 = 0x5051_7A3C_0D1E_6B21;
const SPLAT_DEPTH: u64 = 0x2C6F_41A9_E853_17D4;

/// Clouds kept in memory (the last ones read).
const CLOUDS_KEPT: usize = 3;

impl Engine {
    /// The cloud of Position to Points node `node` at the current frame: read from its input
    /// (each layer evaluated at full resolution and read back, one row of tiles at a time),
    /// then kept under the node's hash. None while its input cannot be computed whole (video
    /// memory full): nothing is kept, it is tried again at the next render.
    pub(crate) fn point_cloud(&mut self, node: usize) -> Option<Arc<PointCloud>> {
        let n = self.graph.get(node)?;
        let NodeKind::PositionToPoints(pp) = &n.kind else { return None };
        let (pp, hash) = ((**pp).clone(), n.hash);
        if let Some(i) = self.points_cache.iter().position(|(h, _)| *h == hash) {
            let e = self.points_cache.remove(i);
            let c = e.1.clone();
            self.points_cache.push(e);
            return Some(c);
        }
        let Some(inp) = n.inputs.first().copied().flatten() else { return Some(Arc::new(PointCloud::default())) };
        let layers = self.graph.layers(inp, &self.sources);
        let Some(pos) = pp.position_layer(&layers) else { return Some(Arc::new(PointCloud::default())) };
        let wanted: Vec<Option<String>> = vec![Some(pos), pp.normal_layer(&layers), pp.colour_layer(&layers)];
        let (w, h) = self.graph.size(inp, &self.sources);
        let step = effective_step(w, h, pp.step, pp.max_points);
        let (gx, gy) = tile_grid(w, h);
        let mut cloud = PointCloud { step, coloured: wanted[2].is_some(), ..Default::default() };
        let t = TILE;
        for ty in 0..gy {
            let rows = ty * t..((ty + 1) * t).min(h);
            // a row of tiles without a row on the step's grid: nothing to read
            if rows.start.div_ceil(step) * step >= rows.end {
                continue;
            }
            let tiles: Vec<TileCoord> = (0..gx).map(|tx| TileCoord { tx, ty }).collect();
            // per layer: its tiles' words (first and second slot) and whether it is float
            let mut read: Vec<Option<(bool, Vec<Vec<u32>>, Vec<Vec<u32>>)>> = Vec::new();
            for l in &wanted {
                let Some(l) = l else {
                    read.push(None);
                    continue;
                };
                let float = self.layer_is_float(inp, l);
                let refs = self.eval(inp, l, 0, &tiles);
                if refs.iter().any(|r| r[0] == NONE || (float && r[1] == NONE)) {
                    self.reopen_frame();
                    return None;
                }
                let a = self.read_tiles_half(&refs);
                let b = if float { self.read_tiles_half(&refs.iter().map(|r| [r[1], NONE]).collect::<Vec<_>>()) } else { Vec::new() };
                // the read back submitted the frame: the next work goes in a new one
                self.reopen_frame();
                read.push(Some((float, a, b)));
            }
            let px = |k: usize| {
                let r = read[k].as_ref();
                move |x: u32, y: u32| -> [f32; 4] {
                    let Some((float, a, b)) = r else { return [0.0; 4] };
                    let (tx, lx, ly) = ((x / t) as usize, x % t, y % t);
                    let (Some(d0), d1) = (a.get(tx), b.get(tx)) else { return [0.0; 4] };
                    if d0.is_empty() {
                        return [0.0; 4];
                    }
                    crate::vectorblur::vb_raw(*float, d0, d1.map(|v| v.as_slice()), (ly * t + lx) as usize)
                }
            };
            let (p, nr, c) = (px(0), px(1), px(2));
            let nr_ref: Option<PixelAt> = read[1].is_some().then_some(&nr as PixelAt);
            let c_ref: Option<PixelAt> = read[2].is_some().then_some(&c as PixelAt);
            extract_rows(&pp, w, step, rows, &p, nr_ref, c_ref, &mut cloud);
        }
        let cloud = Arc::new(cloud);
        self.points_cache.push((hash, cloud.clone()));
        while self.points_cache.len() > CLOUDS_KEPT {
            self.points_cache.remove(0);
        }
        Some(cloud)
    }

    /// A Position to Points node's cloud when it has been read (its panel, F in the 3D view):
    /// never reads it.
    pub fn point_cloud_read(&self, node: usize) -> Option<Arc<PointCloud>> {
        let h = self.graph.get(node)?.hash;
        self.points_cache.iter().find(|(k, _)| *k == h).map(|(_, c)| c.clone())
    }

    /// The points of Scatter Points node `node` at the current frame, kept under the node's
    /// hash (which follows the frame when they move).
    pub(crate) fn scatter_cloud(&mut self, node: usize) -> Option<Arc<PointCloud>> {
        let n = self.graph.get(node)?;
        let NodeKind::ScatterPoints(sp) = &n.kind else { return None };
        let hash = n.hash;
        if let Some(i) = self.points_cache.iter().position(|(h, _)| *h == hash) {
            let e = self.points_cache.remove(i);
            let c = e.1.clone();
            self.points_cache.push(e);
            return Some(c);
        }
        let cloud = Arc::new(sp.points_at(self.graph.frame as f64));
        self.points_cache.push((hash, cloud.clone()));
        while self.points_cache.len() > CLOUDS_KEPT {
            self.points_cache.remove(0);
        }
        Some(cloud)
    }

    /// The points of `refs` (a scene's Position to Points and Scatter Points nodes) splatted
    /// for a Render3D pass, uploaded next to the output tiles: per tile, the value tile (float,
    /// two slots) and the depth slot, or None where no point falls. `instants`: the camera and
    /// time from the frame of each instant of a motion-blurred image (`splat_over`). A tile
    /// computed before under the same key is used again.
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn r3_points(&mut self, refs: &[geo3d::PointsRef], cam: Option<&Cam>, instants: &[(Cam, f64)], how: SplatPass, out_size: (u32, u32), level: u32, tiles: &[TileCoord], key_of: &dyn Fn(TileCoord) -> TileKey) -> Vec<Option<[u32; 3]>> {
        let mut out = vec![None; tiles.len()];
        let Some(cam) = cam else { return out };
        if refs.is_empty() {
            return out;
        }
        let mut clouds = Vec::new();
        for r in refs {
            let (inst, cloud) = match self.graph.get(r.node).map(|n| &n.kind) {
                Some(NodeKind::PositionToPoints(pp)) => (PointsInst { node: r.node, world: r.world, size: pp.point_size, world_size: pp.size_in_world, opacity: 1.0, ..Default::default() }, self.point_cloud(r.node)),
                Some(NodeKind::ScatterPoints(sp)) => (PointsInst { node: r.node, world: r.world, size: sp.point_size, world_size: true, disc: sp.disc(), opacity: sp.opacity, ..Default::default() }, self.scatter_cloud(r.node)),
                _ => continue,
            };
            if let Some(cloud) = cloud.filter(|c| !c.is_empty()) {
                clouds.push(PointsInst { cloud, ..inst });
            }
        }
        if clouds.is_empty() {
            return out;
        }
        // the tiles splatted before under the same keys (same scene, camera and pass)
        let keys = |t: TileCoord| {
            let k = key_of(t);
            (TileKey { hash: k.hash ^ SPLAT_VALUE, ..k }, TileKey { hash: k.hash ^ SPLAT_DEPTH, part: 0, ..k })
        };
        let mut todo = Vec::new();
        for (i, t) in tiles.iter().enumerate() {
            let (kv, kd) = keys(*t);
            match (self.lookup(kv, true), self.lookup(kd, false)) {
                (Some(v), Some(d)) => out[i] = Some([v[0], v[1], d[0]]),
                _ => todo.push(i),
            }
        }
        if todo.is_empty() {
            return out;
        }
        let want: Vec<TileCoord> = todo.iter().map(|&i| tiles[i]).collect();
        let splats = splat_over(&clouds, cam, instants, how, out_size, level, &want);
        let n = (TILE * TILE) as usize;
        let mut words: Vec<(u32, Vec<u32>)> = Vec::new();
        for (&i, sp) in todo.iter().zip(splats) {
            let Some(sp) = sp else { continue };
            let (kv, kd) = keys(tiles[i]);
            let Some(v) = self.alloc_ref(kv, true) else { continue };
            let Some(d) = self.alloc(kd) else {
                self.release(v[0]);
                self.release(v[1]);
                continue;
            };
            let (mut rg, mut ba, mut dp) = (vec![0u32; 2 * n], vec![0u32; 2 * n], vec![0u32; 2 * n]);
            for j in 0..n {
                let c = sp.value[j];
                rg[2 * j] = c[0].to_bits();
                rg[2 * j + 1] = c[1].to_bits();
                ba[2 * j] = c[2].to_bits();
                ba[2 * j + 1] = c[3].to_bits();
                dp[2 * j] = sp.depth[j].to_bits();
            }
            words.push((v[0], rg));
            words.push((v[1], ba));
            words.push((d, dp));
            out[i] = Some([v[0], v[1], d]);
        }
        let items: Vec<(u32, &[u32])> = words.iter().map(|(s, w)| (*s, w.as_slice())).collect();
        self.upload_batch(&items);
        out
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::geo3d::{CameraParams, CardInst, IDENT4};

    /// A 4 × 4 position pass whose pixel (x, y) is at (x, y, −1), coloured by its column, the
    /// first column empty (alpha 0) and pixel (3, 3) at the origin.
    fn image() -> (Vec<[f32; 4]>, Vec<[f32; 4]>) {
        let mut p = Vec::new();
        let mut c = Vec::new();
        for y in 0..4 {
            for x in 0..4 {
                p.push(if (x, y) == (3, 3) { [0.0; 4] } else { [x as f32, y as f32, -1.0, 0.0] });
                // premultiplied: column 2 at half alpha
                let a = match x {
                    0 => 0.0,
                    2 => 0.5,
                    _ => 1.0,
                };
                c.push([0.25 * x as f32 * a, 0.0, 0.5 * a, a]);
            }
        }
        (p, c)
    }

    fn at(v: &[[f32; 4]]) -> impl Fn(u32, u32) -> [f32; 4] + '_ {
        move |x, y| v[(y * 4 + x) as usize]
    }

    #[test]
    fn points_of_a_position_pass() {
        let (p, c) = image();
        let (pa, ca) = (at(&p), at(&c));
        // every pixel, empty ones kept: 16 points, colours unpremultiplied
        let keep = PositionToPointsParams { step: 1, skip_empty: false, ..Default::default() };
        let all = extract_points(&keep, 4, 4, &pa, None, Some(&ca));
        assert_eq!(all.len(), 16);
        assert_eq!(all.pos[6], [2.0, 1.0, -1.0]);
        assert_eq!(all.col[6], [0.5, 0.0, 0.5]);
        assert!(all.coloured && all.nrm.is_empty());
        // empty pixels left out: the first column (alpha 0) and the pixel at the origin
        let pp = PositionToPointsParams { step: 1, ..Default::default() };
        let kept = extract_points(&pp, 4, 4, &pa, None, Some(&ca));
        assert_eq!(kept.len(), 11);
        assert!(kept.pos.iter().all(|q| q[0] != 0.0 && *q != [0.0; 3]));
        // step 2: pixels (0, 0), (2, 0), (0, 2), (2, 2); the first column is empty
        let pp = PositionToPointsParams { step: 2, ..Default::default() };
        let s2 = extract_points(&pp, 4, 4, &pa, None, Some(&ca));
        assert_eq!(s2.pos, vec![[2.0, 0.0, -1.0], [2.0, 2.0, -1.0]]);
        assert_eq!(s2.step, 2);
        // no colour layer: white points, nothing left out for its alpha
        let white = extract_points(&PositionToPointsParams { step: 1, ..Default::default() }, 4, 4, &pa, Some(&pa), None);
        assert_eq!(white.len(), 15);
        assert!(!white.coloured && white.col.iter().all(|c| *c == [1.0; 3]) && white.nrm.len() == 15);
    }

    #[test]
    fn the_cap_raises_the_step() {
        assert_eq!(effective_step(4, 4, 1, 16), 1);
        assert_eq!(effective_step(4, 4, 1, 15), 2);
        assert_eq!(effective_step(4, 4, 1, 3), 4);
        assert_eq!(effective_step(4000, 2000, 4, 2_000_000), 4);
        assert_eq!(effective_step(4000, 2000, 1, 2_000_000), 2);
        let (p, _) = image();
        let pa = at(&p);
        let pp = PositionToPointsParams { step: 1, max_points: 4, skip_empty: false, ..Default::default() };
        let c = extract_points(&pp, 4, 4, &pa, None, None);
        assert_eq!((c.step, c.len()), (2, 4));
    }

    #[test]
    fn layers_found() {
        let l = |n: &str, ch: usize, float: bool| LayerDesc { name: n.into(), channels: (0..ch).map(|k| k.to_string()).collect(), float };
        let pp = PositionToPointsParams::default();
        let with_p = [l("rgba", 4, false), l("N", 3, true), l("P", 3, true)];
        assert_eq!(pp.position_layer(&with_p).as_deref(), Some("P"));
        assert_eq!(pp.normal_layer(&with_p).as_deref(), Some("N"));
        assert_eq!(pp.colour_layer(&with_p).as_deref(), Some("rgba"));
        let other = [l("rgba", 4, false), l("Pref", 2, true), l("world_position", 3, true), l("Pworld", 3, true)];
        assert_eq!(pp.position_layer(&other).as_deref(), Some("world_position"));
        assert_eq!(pp.normal_layer(&other), None);
        assert_eq!(PositionToPointsParams { colour: String::new(), ..pp.clone() }.colour_layer(&with_p), None);
        assert_eq!(pp.position_layer(&[l("rgba", 4, false)]), None);
    }

    #[test]
    fn settings_saved_and_read_back() {
        let pp = PositionToPointsParams { position: "Pworld".into(), normal: String::new(), colour: "diffuse".into(), step: 3, max_points: 500_000, point_size: 3.5, skip_empty: false, size_in_world: true };
        let kind = NodeKind::PositionToPoints(Box::new(pp));
        let mut g = Graph::default();
        let id = g.add("PositionToPoints1", kind.clone(), vec![None], [0.0, 0.0]);
        let back = Graph::from_ron_str(&g.to_ron_string()).unwrap();
        assert_eq!(back.get(id).map(|n| &n.kind), Some(&kind));
        // an older scene without some settings: their defaults
        let k: NodeKind = ron::from_str("PositionToPoints((step: 8))").unwrap();
        assert_eq!(k, NodeKind::PositionToPoints(Box::new(PositionToPointsParams { step: 8, ..Default::default() })));
    }

    /// A camera at z = 5 looking down −z, 100 × 100, focal = aperture (the 1-unit card at z = 0
    /// is 20 pixels wide).
    fn cam() -> Cam {
        CameraParams { translate: [0.0, 0.0, 5.0], focal: 24.576, haperture: 24.576, ..Default::default() }.at(1)
    }

    fn one(p: [f32; 3], size: f32, level: u32) -> Vec<Option<Splat>> {
        let cloud = Arc::new(PointCloud { pos: vec![p], col: vec![[1.0, 0.5, 0.25]], coloured: true, step: 1, ..Default::default() });
        splat(&[PointsInst { node: 0, world: IDENT4, cloud, size, ..Default::default() }], &cam(), SplatPass::default(), (100, 100), level, &[TileCoord { tx: 0, ty: 0 }])
    }

    #[test]
    fn a_point_covers_its_square() {
        // at the centre, 2 pixels wide: pixels 49 and 50 on each axis, at depth 5
        let s = one([0.0, 0.0, 0.0], 2.0, 0);
        let sp = s[0].as_ref().unwrap();
        let covered: Vec<(usize, usize)> = (0..100).flat_map(|y| (0..100).map(move |x| (x, y))).filter(|&(x, y)| sp.depth[y * TILE as usize + x] > 0.0).collect();
        assert_eq!(covered, vec![(49, 49), (50, 49), (49, 50), (50, 50)]);
        assert!((sp.depth[49 * TILE as usize + 49] - 5.0).abs() < 1e-5);
        assert_eq!(sp.value[49 * TILE as usize + 49], [1.0, 0.5, 0.25, 1.0]);
        // 3 pixels wide, up and to the right (y up in the world, down in the image): around
        // pixel (54, 46)
        let s = one([0.2, 0.2, 0.0], 3.0, 0);
        let sp = s[0].as_ref().unwrap();
        let n = sp.depth.iter().filter(|d| **d > 0.0).count();
        assert_eq!(n, 9);
        assert!(sp.depth[46 * TILE as usize + 54] > 0.0 && sp.depth[46 * TILE as usize + 50] == 0.0);
        // at level 1 (50 × 50): one pixel at least
        let s = one([0.0, 0.0, 0.0], 1.0, 1);
        assert_eq!(s[0].as_ref().unwrap().depth.iter().filter(|d| **d > 0.0).count(), 1);
        // behind the camera, or off the image: nothing
        assert!(one([0.0, 0.0, 6.0], 2.0, 0)[0].is_none());
        assert!(one([5.0, 0.0, 0.0], 2.0, 0)[0].is_none());
    }

    #[test]
    fn the_nearest_point_wins() {
        let cloud = Arc::new(PointCloud { pos: vec![[0.0, 0.0, -1.0], [0.0, 0.0, 1.0]], col: vec![[1.0, 0.0, 0.0], [0.0, 1.0, 0.0]], coloured: true, step: 1, ..Default::default() });
        let inst = PointsInst { node: 0, world: IDENT4, cloud, size: 1.0, ..Default::default() };
        let s = splat(&[inst], &cam(), SplatPass::default(), (100, 100), 0, &[TileCoord { tx: 0, ty: 0 }]);
        let sp = s[0].as_ref().unwrap();
        let j = 50 * TILE as usize + 50;
        assert!((sp.depth[j] - 4.0).abs() < 1e-5);
        assert_eq!(sp.value[j], [0.0, 1.0, 0.0, 1.0]);
        // the depth and P passes give the point's
        let s = splat(&[PointsInst { node: 0, world: IDENT4, cloud: Arc::new(PointCloud { pos: vec![[0.0, 0.0, 1.0]], col: vec![[1.0; 3]], ..Default::default() }), size: 1.0, ..Default::default() }], &cam(), SplatPass { pass: 2, ..Default::default() }, (100, 100), 0, &[TileCoord { tx: 0, ty: 0 }]);
        assert_eq!(s[0].as_ref().unwrap().value[j], [0.0, 0.0, 1.0, 1.0]);
    }

    /// Render3D sorts a point with the cards by its depth: a point in front of a card has a
    /// smaller depth than the card at its pixel (it is seen), one behind it a larger one (the
    /// card hides it). The card's depth is the one its Render3D record carries (`to_screen`'s
    /// w), the point's the one splatted.
    #[test]
    fn points_in_front_of_and_behind_a_card() {
        let c = cam();
        let card = CardInst { node: 0, world: IDENT4, image: None, size: (1, 1), proj: None };
        let h = card.to_screen(&c, 100, 100).unwrap();
        // the card's depth at output pixel (50.5, 50.5)
        let hi = crate::warp::inv(&h).unwrap();
        let q = crate::warp::apply(&hi, [50.5, 50.5]);
        let card_d = h[2][0] * q[0] + h[2][1] * q[1] + h[2][2];
        assert!((card_d - 5.0).abs() < 1e-9);
        let j = 50 * TILE as usize + 50;
        let front = one([0.0, 0.0, 0.5], 1.0, 0);
        let behind = one([0.0, 0.0, -0.5], 1.0, 0);
        let (df, db) = (front[0].as_ref().unwrap().depth[j] as f64, behind[0].as_ref().unwrap().depth[j] as f64);
        assert!(df > 0.0 && df < card_d && db > card_d, "{df} {card_d} {db}");
    }

    #[test]
    fn scattered_points_are_drawn_from_the_seed() {
        let sp = ScatterPointsParams { count: 500, seed: 7, center: [1.0, -2.0, 3.0], size: [4.0, 2.0, 6.0], ..Default::default() };
        let a = sp.points_at(1.0);
        // the same seed: the same points on every run
        assert_eq!(a, sp.points_at(1.0));
        assert_eq!(a.len(), 500);
        assert!(a.vel.is_empty() && a.scale.iter().all(|f| *f == 1.0) && a.col.iter().all(|c| *c == [1.0; 3]));
        // another seed: other points
        let b = ScatterPointsParams { seed: 8, ..sp.clone() }.points_at(1.0);
        assert_eq!(b.len(), 500);
        assert!(a.pos.iter().zip(&b.pos).all(|(p, q)| p != q));
        // drawn by integer arithmetic: the same numbers on every machine
        assert_eq!(format!("{:?}", ScatterPointsParams::default().points_at(1.0).pos[0]), PINNED_FIRST);
        let inside = |c: &PointCloud, sp: &ScatterPointsParams| {
            c.pos.iter().all(|p| (0..3).all(|k| (p[k] - sp.center[k]).abs() <= sp.size[k] / 2.0 + 1e-5))
        };
        assert!(inside(&a, &sp));
        // spread over the whole box, not one corner of it
        let mean: Vec<f32> = (0..3).map(|k| a.pos.iter().map(|p| p[k]).sum::<f32>() / 500.0).collect();
        assert!((0..3).all(|k| (mean[k] - sp.center[k]).abs() < sp.size[k] * 0.1), "{mean:?}");
        // moving: far out of the box by frame 500, wrapped back inside it
        let mv = ScatterPointsParams { velocity: [0.37, -0.11, 0.05], drift: 0.02, ..sp.clone() };
        let at_start = mv.points_at(1.0);
        assert_eq!(at_start.pos, a.pos);
        let late = mv.points_at(500.0);
        assert_eq!(late.len(), 500);
        assert!(inside(&late, &mv));
        assert_ne!(late.pos, a.pos);
        assert_eq!(late.vel.len(), 500);
        // each its own drift: velocities differ by at most the drift
        assert!(late.vel.iter().all(|v| ((v[0] - 0.37).powi(2) + (v[1] + 0.11).powi(2) + (v[2] - 0.05).powi(2)).sqrt() <= 0.02 + 1e-6));
        // none asked, none made
        assert_eq!(ScatterPointsParams { count: 0, ..sp.clone() }.points_at(1.0).len(), 0);
        // size and brightness variations: factors in [1 − v, 1]
        let var = ScatterPointsParams { size_variation: 0.5, brightness_variation: 0.25, colour: [0.8, 0.4, 0.2], ..sp.clone() }.points_at(1.0);
        assert!(var.scale.iter().all(|f| (0.5..=1.0).contains(f)) && var.scale.iter().any(|f| *f < 0.9));
        assert!(var.col.iter().all(|c| c[0] >= 0.8 * 0.75 - 1e-6 && c[0] <= 0.8 && (c[1] / c[0] - 0.5).abs() < 1e-5));
    }

    /// First point of the default Scatter Points, as drawn the day the generator was written.
    const PINNED_FIRST: &str = "[2.4577951, 3.9470854, -2.189148]";

    #[test]
    fn scatter_settings_saved_and_read_back() {
        let sp = ScatterPointsParams { count: 12, seed: 3, velocity: [0.1, 0.0, 0.0], shape: "square".into(), start_frame: 1001, ..Default::default() };
        let kind = NodeKind::ScatterPoints(Box::new(sp));
        let mut g = Graph::default();
        let id = g.add("ScatterPoints1", kind.clone(), vec![None], [0.0, 0.0]);
        let back = Graph::from_ron_str(&g.to_ron_string()).unwrap();
        assert_eq!(back.get(id).map(|n| &n.kind), Some(&kind));
        assert_eq!(kind.input_names(), &["axis"]);
        let k: NodeKind = ron::from_str("ScatterPoints(())").unwrap();
        assert_eq!(k, NodeKind::ScatterPoints(Box::default()));
    }

    /// A Position to Points node saved before points could be sized in scene units: pixels, the
    /// same squares as before.
    #[test]
    fn an_older_position_to_points_keeps_its_pixel_width() {
        let k: NodeKind = ron::from_str("PositionToPoints((step: 2, point_size: 3.0))").unwrap();
        let NodeKind::PositionToPoints(pp) = k else { panic!() };
        assert!(!pp.size_in_world);
        let cloud = Arc::new(PointCloud { pos: vec![[0.2, 0.2, 0.0], [0.0, 0.0, 2.5]], col: vec![[1.0; 3]; 2], coloured: true, step: 1, ..Default::default() });
        let inst = PointsInst { node: 0, world: IDENT4, cloud, size: pp.point_size, world_size: pp.size_in_world, opacity: 1.0, ..Default::default() };
        let s = splat(&[inst], &cam(), SplatPass::default(), (100, 100), 0, &[TileCoord { tx: 0, ty: 0 }]);
        let sp = s[0].as_ref().unwrap();
        // two 3 × 3 squares whatever their depth, opaque
        assert_eq!(sp.depth.iter().filter(|d| **d > 0.0).count(), 18);
        assert!(sp.value.iter().zip(&sp.depth).filter(|(_, d)| **d > 0.0).all(|(v, _)| v[3] == 1.0));
    }

    /// One point sized in scene units, seen by `cam()`.
    fn world_one(p: [f32; 3], size: f32, disc: bool, opacity: f32, how: SplatPass) -> Splat {
        world_maybe(p, size, disc, opacity, how).expect("the point is drawn")
    }

    fn world_maybe(p: [f32; 3], size: f32, disc: bool, opacity: f32, how: SplatPass) -> Option<Splat> {
        let cloud = Arc::new(PointCloud { pos: vec![p], col: vec![[1.0, 0.5, 0.25]], coloured: true, step: 1, ..Default::default() });
        let inst = PointsInst { node: 0, world: IDENT4, cloud, size, world_size: true, disc, opacity };
        splat(&[inst], &cam(), how, (100, 100), 0, &[TileCoord { tx: 0, ty: 0 }])[0].clone()
    }

    /// Pixels a point covers (a sliver from rounding, f32 widths, left out).
    fn covered(sp: &Splat) -> usize {
        sp.value.iter().filter(|v| v[3] > 1e-4).count()
    }

    #[test]
    fn a_world_sized_point_shrinks_with_distance() {
        let c = cam();
        // s × focal / aperture × width / depth, at two depths
        for (s, d) in [(0.1, 5.0), (0.1, 2.5), (0.37, 13.0)] {
            let want = s * c.focal / c.haperture * 100.0 / d;
            assert!((world_width_px(s, &c, (100, 100), d) - want).abs() < 1e-9, "{s} {d}");
        }
        let other = CameraParams { translate: [0.0, 0.0, 5.0], focal: 35.0, haperture: 36.0, ..Default::default() }.at(1);
        assert!((world_width_px(0.2, &other, (1920, 1080), 4.0) - 0.2 * 35.0 / 36.0 * 1920.0 / 4.0).abs() < 1e-9);
        // a 0.1-unit square at depth 5: 2 pixels wide, on pixels 49 and 50, covering them whole
        let far = world_one([0.0, 0.0, 0.0], 0.1, false, 1.0, SplatPass::default());
        assert_eq!(covered(&far), 4);
        let j = 49 * TILE as usize + 49;
        assert!((far.value[j][3] - 1.0).abs() < 1e-5 && (far.depth[j] - 5.0).abs() < 1e-5);
        assert!((far.value[j][0] - 1.0).abs() < 1e-5 && (far.value[j][1] - 0.5).abs() < 1e-5);
        // twice as near: twice as wide (4 × 4 pixels)
        let near = world_one([0.0, 0.0, 2.5], 0.1, false, 1.0, SplatPass::default());
        assert_eq!(covered(&near), 16);
        // a disc of the same size: round, its alpha falling to the edge
        let disc = world_one([0.0, 0.0, 2.5], 0.4, true, 1.0, SplatPass::default());
        let a = |x: usize, y: usize| disc.value[y * TILE as usize + x][3];
        assert!((a(50, 50) - 1.0).abs() < 1e-5, "{}", a(50, 50));
        assert!(a(50, 50) > a(55, 50) && a(55, 50) > a(57, 50) && a(57, 50) > 0.0 && a(58, 50) == 0.0);
        assert!(a(55, 55) < a(55, 50));
    }

    #[test]
    fn a_point_below_a_pixel_fades_by_its_area() {
        // 0.025 units at depth 5: half a pixel wide, a quarter of a pixel
        for (disc, area) in [(false, 0.25), (true, DISC_AREA * 0.25)] {
            let sp = world_one([0.01, 0.01, 0.0], 0.025, disc, 0.8, SplatPass::default());
            assert_eq!(covered(&sp), 1);
            let v = sp.value[49 * TILE as usize + 50];
            let want = (0.8 * area) as f32;
            assert!((v[3] - want).abs() < 1e-6, "{disc}: {v:?} {want}");
            // premultiplied
            assert!((v[0] - want).abs() < 1e-6 && (v[1] - 0.5 * want).abs() < 1e-6);
        }
        assert_eq!(subpixel_coverage(0.5, false), 0.25);
        assert!((subpixel_coverage(1.0, true) - DISC_AREA).abs() < 1e-12);
        // the disc's area is its alpha integrated (a fine grid over a 64-pixel disc)
        let mut sum = 0.0;
        for y in 0..640 {
            for x in 0..640 {
                let (dx, dy) = ((x as f64 + 0.5) / 10.0 - 32.0, (y as f64 + 0.5) / 10.0 - 32.0);
                sum += disc_alpha(dx.hypot(dy) / 32.0) / 100.0;
            }
        }
        assert!((sum / (64.0 * 64.0) - DISC_AREA).abs() < 1e-3, "{}", sum / 4096.0);
        // the depth pass leaves out a faint speck, keeps a solid one
        let d = SplatPass { pass: 1, ..Default::default() };
        assert!(world_maybe([0.01, 0.01, 0.0], 0.025, true, 1.0, d).is_none_or(|sp| sp.depth.iter().all(|v| *v == 0.0)));
        let solid = world_one([0.0, 0.0, 1.0], 0.2, true, 1.0, d);
        let j = 50 * TILE as usize + 50;
        assert!((solid.depth[j] - 4.0).abs() < 1e-5 && (solid.value[j][0] - 4.0).abs() < 1e-5);
    }

    /// Soft points over pixel-sized ones: composited nearest first, hidden behind a nearer one.
    #[test]
    fn world_points_composite_with_pixel_points() {
        let px = Arc::new(PointCloud { pos: vec![[0.0, 0.0, 0.0]], col: vec![[0.0, 1.0, 0.0]], coloured: true, step: 1, ..Default::default() });
        let wp = |z: f32| Arc::new(PointCloud { pos: vec![[0.0, 0.0, z]], col: vec![[1.0, 0.0, 0.0]], coloured: true, step: 1, ..Default::default() });
        let pi = PointsInst { node: 0, world: IDENT4, cloud: px, size: 4.0, ..Default::default() };
        let wi = |z| PointsInst { node: 1, world: IDENT4, cloud: wp(z), size: 0.5, world_size: true, disc: false, opacity: 0.5 };
        let j = 50 * TILE as usize + 50;
        // half-opaque red in front of the green square: red over green, at the red's depth
        let s = splat(&[pi.clone(), wi(1.0)], &cam(), SplatPass::default(), (100, 100), 0, &[TileCoord { tx: 0, ty: 0 }]);
        let sp = s[0].as_ref().unwrap();
        assert_eq!(sp.value[j], [0.5, 0.5, 0.0, 1.0]);
        assert!((sp.depth[j] - 4.0).abs() < 1e-5);
        // behind it: only the green square
        let s = splat(&[pi, wi(-1.0)], &cam(), SplatPass::default(), (100, 100), 0, &[TileCoord { tx: 0, ty: 0 }]);
        let sp = s[0].as_ref().unwrap();
        assert_eq!(sp.value[j], [0.0, 1.0, 0.0, 1.0]);
        assert!((sp.depth[j] - 5.0).abs() < 1e-5);
        // two soft points: the nearer over the farther
        let two = Arc::new(PointCloud { pos: vec![[0.0, 0.0, -1.0], [0.0, 0.0, 1.0]], col: vec![[0.0, 0.0, 1.0], [1.0, 0.0, 0.0]], coloured: true, step: 1, ..Default::default() });
        let s = splat(&[PointsInst { cloud: two, ..wi(0.0) }], &cam(), SplatPass::default(), (100, 100), 0, &[TileCoord { tx: 0, ty: 0 }]);
        assert_eq!(s[0].as_ref().unwrap().value[j], [0.5, 0.0, 0.25, 0.75]);
    }

    /// Motion blur: a moving point is drawn where it is at each instant, the instants averaged;
    /// its motion pass counts its velocity.
    #[test]
    fn moving_points_blur_and_have_motion() {
        let c = cam();
        let cloud = Arc::new(PointCloud { pos: vec![[0.0, 0.0, 0.0]], col: vec![[1.0; 3]], vel: vec![[0.5, 0.0, 0.0]], coloured: true, step: 1, ..Default::default() });
        let inst = PointsInst { node: 0, world: IDENT4, cloud, size: 0.05, world_size: true, disc: false, opacity: 1.0 };
        // instants a quarter of a frame before and after: 0.125 units each way, 2.5 pixels
        let s = splat_over(std::slice::from_ref(&inst), &c, &[(c, -0.25), (c, 0.25)], SplatPass::default(), (100, 100), 0, &[TileCoord { tx: 0, ty: 0 }]);
        let sp = s[0].as_ref().unwrap();
        let a = |x: usize| sp.value[50 * TILE as usize + x][3];
        // a 1-pixel square centred at x = 47.5 then 52.5 (y = 50: half in row 50): pixel 47
        // at one instant, 52 at the other, each half covered half of the time
        for x in [47, 52] {
            assert!((a(x) - 0.25).abs() < 1e-5, "{x}: {}", a(x));
        }
        for x in [46, 48, 49, 50, 51, 53] {
            assert!(a(x) < 1e-6, "{x}: {}", a(x));
        }
        // still: the same square at x = 50 on both instants, a quarter of pixel (49, 50)
        let still = splat_over(std::slice::from_ref(&inst), &c, &[(c, 0.0), (c, 0.0)], SplatPass::default(), (100, 100), 0, &[TileCoord { tx: 0, ty: 0 }]);
        let ss = still[0].as_ref().unwrap();
        assert!((ss.value[50 * TILE as usize + 49][3] - 0.25).abs() < 1e-5);
        // motion pass: 0.5 units a frame at depth 5 = 10 pixels to the right, from 10 to the left
        let how = SplatPass { pass: 4, next: Some(c), prev: Some(c), ..Default::default() };
        let big = PointsInst { size: 0.2, ..inst };
        let m = splat(&[big], &c, how, (100, 100), 0, &[TileCoord { tx: 0, ty: 0 }]);
        let v = m[0].as_ref().unwrap().value[50 * TILE as usize + 50];
        assert!((v[0] - 10.0).abs() < 1e-4 && v[1].abs() < 1e-4 && (v[2] + 10.0).abs() < 1e-4, "{v:?}");
    }
}
