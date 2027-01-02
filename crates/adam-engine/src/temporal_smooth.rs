//! TemporalSmooth: each frame averaged with its neighbours, brought onto it along the motion
//! (optical flow), to calm what flickers from one frame to the next (render noise in rough glass,
//! frost, volumes) without blurring what moves.
//!
//! For each frame around the current one (`radius` on each side): the flow from the current frame
//! to it, the frame resampled along the flow, then its weight, pixel by pixel. The difference
//! between the resampled frame and the current one is blurred over `softness` pixels, so that the
//! noise itself, which averages out, does not count as a difference: what is left says that the
//! two frames do not show the same thing there (something passed in front, a highlight moved, the
//! flow is wrong). Its weight is exp(−(difference / tolerance)²), so an unlike area keeps the
//! current frame's own pixels.
//!
//! Averages and differences are taken on signed square roots of the scene-linear values: a noisy
//! highlight does not weigh more than the rest, and nothing is clipped (negative values and values
//! above 1 come back as they were). Alpha follows the colour, with the same weights.
//!
//! Computed on the processor, as the flow is, on whole frames: read back from the pool in batches,
//! kept in memory while the timeline moves on (`State`). The image then goes back as tiles, mixed
//! with the input through the mask on the card (`k_dissolve`).

use crate::flow::{flow_checked, Img};
use crate::*;
use half::f16;
use rayon::prelude::*;

/// Most frames on each side of the current one.
pub const MAX_RADIUS: u32 = 6;

#[derive(Clone, Debug, PartialEq, serde::Serialize, serde::Deserialize)]
#[serde(default)]
pub struct TemporalSmoothParams {
    /// Frames averaged on each side of the current one (0: the input as it is).
    pub radius: u32,
    /// Difference (on square roots of the values) from which an area of another frame counts for
    /// little (37 % at the tolerance, 2 % at twice it).
    pub tolerance: f32,
    /// Standard deviation of the blur of that difference, full-resolution pixels.
    pub softness: f32,
    /// The other frames brought onto the current one along the motion (off: taken in place).
    pub follow_motion: bool,
    /// Width of the motion analysis (pixels).
    pub detail: u32,
    /// Shows how many frames each pixel is averaged from, instead of the image (white: all).
    pub show_frames: bool,
    pub mix: f32,
    pub mask_invert: bool,
}

impl Default for TemporalSmoothParams {
    fn default() -> Self {
        TemporalSmoothParams {
            radius: 3,
            tolerance: 0.035,
            softness: 3.0,
            follow_motion: true,
            detail: 960,
            show_frames: false,
            mix: 1.0,
            mask_invert: false,
        }
    }
}

impl TemporalSmoothParams {
    pub fn radius(&self) -> u32 {
        self.radius.min(MAX_RADIUS)
    }

    /// Whether the node shows its input as it is (nothing to average, or none of it mixed in).
    fn shows_input(&self) -> bool {
        !self.show_frames && (self.radius() == 0 || self.mix <= 0.0)
    }

    /// The other frames averaged with frame `f`, those outside `range` (the input's frames; None:
    /// it has no range, a generator) left out: there is no image there.
    pub fn neighbours(&self, f: i32, range: Option<(i32, i32)>) -> Vec<i32> {
        let r = self.radius() as i32;
        (-r..=r).filter(|k| *k != 0).filter_map(|k| f.checked_add(k)).filter(|g| range.is_none_or(|(a, b)| (a..=b).contains(g))).collect()
    }

    /// Frames an unlimited input would give, the current one included: the white of `show_frames`.
    fn window(&self) -> f32 {
        (2 * self.radius() + 1) as f32
    }
}

/// A frame's rgba as the pool holds it (half floats, their bits), rows from the top.
pub struct Picture {
    pub w: usize,
    pub h: usize,
    pub px: Vec<[u16; 4]>,
}

/// Motion from one frame to another at the size it was analysed at: for each pixel, where it went.
pub struct Motion {
    pub w: usize,
    pub h: usize,
    /// In pixels of the analysis.
    pub v: Vec<[f32; 2]>,
}

impl Motion {
    /// The motion of pixel (x, y) of an image of `w` × `h` pixels, in its pixels (bilinear).
    fn at(&self, x: usize, y: usize, w: usize, h: usize) -> [f32; 2] {
        let (sx, sy) = (self.w as f32 / w as f32, self.h as f32 / h as f32);
        let (px, py) = ((x as f32 + 0.5) * sx - 0.5, (y as f32 + 0.5) * sy - 0.5);
        let (x0, y0) = (px.floor(), py.floor());
        let (fx, fy) = (px - x0, py - y0);
        let get = |i: f32, j: f32| self.v[(j.clamp(0.0, self.h as f32 - 1.0) as usize) * self.w + i.clamp(0.0, self.w as f32 - 1.0) as usize];
        let (a, b, c, d) = (get(x0, y0), get(x0 + 1.0, y0), get(x0, y0 + 1.0), get(x0 + 1.0, y0 + 1.0));
        [0, 1].map(|k| {
            let top = a[k] + (b[k] - a[k]) * fx;
            let bottom = c[k] + (d[k] - c[k]) * fx;
            (top + (bottom - top) * fy) / if k == 0 { sx } else { sy }
        })
    }
}

/// The image averaged, and how many frames each pixel was averaged from (1: its own only).
pub struct Smoothed {
    /// Half floats (their bits), as `Picture`.
    pub px: Vec<[u16; 4]>,
    pub used: Vec<f32>,
}

/// Signed square root: the values averages and differences are taken on.
#[inline]
fn code(v: f32) -> f32 {
    v.abs().sqrt().copysign(v)
}

#[inline]
fn half(bits: u16) -> f32 {
    f16::from_bits(bits).to_f32()
}

#[inline]
fn decode(v: f32) -> f32 {
    v * v.abs()
}

fn coded(p: &Picture) -> Vec<[f32; 4]> {
    p.px.par_iter().map(|c| c.map(|v| code(half(v)))).collect()
}

/// Taps of the resampling filter, and its table: Lanczos over 3 pixels on each side, for `PHASES`
/// positions between two pixels (each row sums to 1; the first is the pixel itself).
const TAPS: usize = 6;
const PHASES: usize = 1024;

fn lanczos() -> &'static [[f32; TAPS]] {
    static TABLE: std::sync::OnceLock<Vec<[f32; TAPS]>> = std::sync::OnceLock::new();
    TABLE.get_or_init(|| {
        let sinc = |x: f64| if x.abs() < 1e-9 { 1.0 } else { (std::f64::consts::PI * x).sin() / (std::f64::consts::PI * x) };
        (0..PHASES)
            .map(|p| {
                let t = p as f64 / PHASES as f64;
                let w: [f64; TAPS] = std::array::from_fn(|k| {
                    let d = k as f64 - 2.0 - t;
                    if d.abs() < 3.0 {
                        sinc(d) * sinc(d / 3.0)
                    } else {
                        0.0
                    }
                });
                let sum: f64 = w.iter().sum();
                w.map(|v| (v / sum) as f32)
            })
            .collect()
    })
}

/// `src` read at (x, y) (pixel centres at whole numbers, the borders extended), held between the
/// lowest and highest of the pixels read: a sinc's ripples beside a highlight would otherwise give
/// values the image does not have, below zero among them.
fn resample(src: &[[f32; 4]], w: usize, h: usize, x: f32, y: f32) -> [f32; 4] {
    // (a motion that is not a number: the first pixel, whose difference then decides)
    let hold = |v: f32, n: usize| if v.is_finite() { v.clamp(0.0, n as f32 - 1.0) } else { 0.0 };
    let split = |v: f32| {
        let q = (v * PHASES as f32).round() as usize;
        (q / PHASES, q % PHASES)
    };
    let ((ix, px), (iy, py)) = (split(hold(x, w)), split(hold(y, h)));
    if px == 0 && py == 0 {
        return src[iy * w + ix];
    }
    let table = lanczos();
    let (wx, wy) = (&table[px], &table[py]);
    let mut acc = [0.0f32; 4];
    let (mut lo, mut hi) = ([f32::INFINITY; 4], [f32::NEG_INFINITY; 4]);
    let inside = ix >= 2 && ix + 3 < w;
    for (j, wyj) in wy.iter().enumerate() {
        let row = &src[(iy + j).saturating_sub(2).min(h - 1) * w..][..w];
        let mut edge = [[0.0f32; 4]; TAPS];
        let taps: &[[f32; 4]] = if inside {
            &row[ix - 2..ix + 4]
        } else {
            for (i, e) in edge.iter_mut().enumerate() {
                *e = row[(ix + i).saturating_sub(2).min(w - 1)];
            }
            &edge
        };
        let mut line = [0.0f32; 4];
        for (c, wxi) in taps.iter().zip(wx) {
            for k in 0..4 {
                line[k] += c[k] * wxi;
                lo[k] = if c[k] < lo[k] { c[k] } else { lo[k] };
                hi[k] = if c[k] > hi[k] { c[k] } else { hi[k] };
            }
        }
        for k in 0..4 {
            acc[k] += line[k] * wyj;
        }
    }
    // (max then min, not clamp: a pixel that is not a number stays one, never a panic)
    std::array::from_fn(|k| if acc[k].is_finite() { acc[k].max(lo[k]).min(hi[k]) } else { acc[k] })
}

/// Gaussian blur of standard deviation `sigma` (pixels), the borders extended.
fn blur<const N: usize>(src: Vec<[f32; N]>, w: usize, h: usize, sigma: f32) -> Vec<[f32; N]> {
    if sigma.is_nan() || sigma < 0.2 {
        return src;
    }
    let r = ((sigma * 3.0).ceil() as usize).min(256);
    let mut k: Vec<f32> = (0..=r).map(|i| (-0.5 * (i as f32 / sigma).powi(2)).exp()).collect();
    let sum = k[0] + 2.0 * k[1..].iter().sum::<f32>();
    k.iter_mut().for_each(|v| *v /= sum);
    let mut rows = vec![[0.0f32; N]; w * h];
    rows.par_chunks_mut(w).zip(src.par_chunks(w)).for_each(|(out, row)| {
        // the row with its borders extended: every pixel then reads a plain window
        let mut wide = Vec::with_capacity(w + 2 * r);
        wide.extend(std::iter::repeat_n(row[0], r));
        wide.extend_from_slice(row);
        wide.extend(std::iter::repeat_n(row[w - 1], r));
        for (x, o) in out.iter_mut().enumerate() {
            let mut acc = wide[x + r].map(|v| v * k[0]);
            for i in 1..=r {
                let (a, b, kw) = (wide[x + r - i], wide[x + r + i], k[i]);
                for c in 0..N {
                    acc[c] += (a[c] + b[c]) * kw;
                }
            }
            *o = acc;
        }
    });
    let mut out = vec![[0.0f32; N]; w * h];
    out.par_chunks_mut(w).enumerate().for_each(|(y, o)| {
        let row = |j: usize| &rows[j * w..(j + 1) * w];
        for (o, v) in o.iter_mut().zip(row(y)) {
            *o = v.map(|v| v * k[0]);
        }
        for i in 1..=r {
            let (a, b, kw) = (row(y.saturating_sub(i)), row((y + i).min(h - 1)), k[i]);
            for ((o, a), b) in o.iter_mut().zip(a).zip(b) {
                for c in 0..N {
                    o[c] += (a[c] + b[c]) * kw;
                }
            }
        }
    });
    out
}

/// Below this weight (2.6 times the tolerance) a frame does not count at all: an area unlike every
/// other frame keeps its own pixels to the bit.
const LEAST_WEIGHT: f32 = 1e-3;

/// The average being built, one other frame at a time.
pub struct Smoother<'a> {
    own: &'a Picture,
    centre: Vec<[f32; 4]>,
    sum: Vec<[f32; 4]>,
    weight: Vec<f32>,
    tolerance: f32,
    /// In pixels of the picture.
    sigma: f32,
}

impl<'a> Smoother<'a> {
    pub fn new(own: &'a Picture, tolerance: f32, sigma: f32) -> Self {
        let centre = coded(own);
        Smoother { own, sum: centre.clone(), weight: vec![1.0; centre.len()], centre, tolerance, sigma }
    }

    /// Adds another frame of the same size, along `motion` (from the current frame to it; None:
    /// taken in place).
    pub fn add(&mut self, other: &Picture, motion: Option<&Motion>) {
        let (w, h) = (self.own.w, self.own.h);
        if (other.w, other.h) != (w, h) || w == 0 || h == 0 {
            return;
        }
        let src = coded(other);
        let there: Vec<[f32; 4]> = match motion {
            None => src,
            Some(m) => (0..w * h)
                .into_par_iter()
                .map(|i| {
                    let (x, y) = (i % w, i / w);
                    let d = m.at(x, y, w, h);
                    resample(&src, w, h, x as f32 + d[0], y as f32 + d[1])
                })
                .collect(),
        };
        // what is not a number is as unlike as can be: it must not spread into the blur
        let diff: Vec<[f32; 4]> = there
            .par_iter()
            .zip(&self.centre)
            .map(|(a, b)| {
                std::array::from_fn(|c| {
                    let d = a[c] - b[c];
                    if d.is_finite() {
                        d
                    } else {
                        1.0
                    }
                })
            })
            .collect();
        let diff = blur(diff, w, h, self.sigma);
        let scale = 1.0 / (self.tolerance.max(1e-6) * self.tolerance.max(1e-6));
        self.sum.par_iter_mut().zip(&mut self.weight).zip(&there).zip(&diff).for_each(|(((sum, weight), v), d)| {
            let p = (-(d[0] * d[0] + d[1] * d[1] + d[2] * d[2] + d[3] * d[3]) * scale).exp();
            if p >= LEAST_WEIGHT && v.iter().all(|x| x.is_finite()) {
                for c in 0..4 {
                    sum[c] += v[c] * p;
                }
                *weight += p;
            }
        });
    }

    pub fn finish(self) -> Smoothed {
        let top = f16::MAX.to_f32();
        let px = self
            .sum
            .par_iter()
            .zip(&self.weight)
            .zip(&self.own.px)
            .map(|((s, w), own)| {
                if *w <= 1.0 || own.iter().any(|v| !f16::from_bits(*v).is_finite()) {
                    return *own;
                }
                s.map(|v| f16::from_f32(decode(v / w).clamp(-top, top)).to_bits())
            })
            .collect();
        Smoothed { px, used: self.weight }
    }
}

/// Luminance of a picture at most `detail` pixels wide (halved until it is), for the motion.
pub fn analysis_image(p: &Picture, detail: u32) -> Img {
    let (mut w, mut h) = (p.w, p.h);
    let mut l: Vec<f32> =
        p.px.par_iter()
            .map(|c| {
                let v = 0.272229 * half(c[0]) + 0.674082 * half(c[1]) + 0.0536895 * half(c[2]);
                if v.is_finite() {
                    v
                } else {
                    0.0
                }
            })
            .collect();
    while w > detail.clamp(64, 4096) as usize && h > 1 {
        let (nw, nh) = (w.div_ceil(2), h.div_ceil(2));
        l = (0..nw * nh)
            .into_par_iter()
            .map(|i| {
                let (x, y) = (i % nw * 2, i / nw * 2);
                let (x1, y1) = ((x + 1).min(w - 1), (y + 1).min(h - 1));
                0.25 * (l[y * w + x] + l[y * w + x1] + l[y1 * w + x] + l[y1 * w + x1])
            })
            .collect();
        (w, h) = (nw, nh);
    }
    Img::from_luma(w, h, &l)
}

/// Standard deviation (pixels of the analysis) of the blur of the motion. The flow of a noisy
/// image follows the noise a little, each pixel its own way: the frames brought back along it would
/// carry that jitter into the average. Neighbouring pixels move alike; where they do not (the edge
/// of an object), the comparison leaves the frame out.
const MOTION_BLUR: f32 = 4.0;

/// Motion from picture `a` to picture `b` (their `analysis_image`s).
pub fn motion(a: &Img, b: &Img) -> Motion {
    Motion { w: a.w, h: a.h, v: blur(flow_checked(a, b), a.w, a.h, MOTION_BLUR) }
}

/// The last image computed by a node at a level.
struct Kept {
    uid: u64,
    level: u32,
    /// The node's own fingerprint then (settings and frame): the same one needs no other check.
    node_hash: u64,
    /// What the image depends on (the mix and the mask are applied afterwards).
    key: u64,
    size: (u32, u32),
    image: Arc<Smoothed>,
    /// Frames averaged, the current one included, and how many of them a pixel used on average.
    frames: usize,
    average: f32,
}

/// What TemporalSmooth keeps in memory between two evaluations, the least recently used first.
#[derive(Default)]
pub(crate) struct State {
    pictures: Vec<(u64, Arc<Picture>)>,
    lumas: Vec<(u64, Arc<Img>)>,
    motions: Vec<(u64, Arc<Motion>)>,
    images: Vec<Kept>,
}

/// Bounds of `State`: the frames of the widest window and the next one, as long as they fit.
const KEEP_FRAMES: usize = 2 * MAX_RADIUS as usize + 2;
const KEEP_BYTES: usize = 1 << 30;
const KEEP_IMAGES: usize = 4;

fn kept<T>(list: &mut Vec<(u64, Arc<T>)>, key: u64) -> Option<Arc<T>> {
    let i = list.iter().position(|(k, _)| *k == key)?;
    let e = list.remove(i);
    let r = e.1.clone();
    list.push(e);
    Some(r)
}

fn keep<T>(list: &mut Vec<(u64, Arc<T>)>, key: u64, v: T, most: usize, bytes: impl Fn(&T) -> usize) -> Arc<T> {
    let v = Arc::new(v);
    list.push((key, v.clone()));
    while list.len() > 1 && (list.len() > most || list.iter().map(|(_, v)| bytes(v)).sum::<usize>() > KEEP_BYTES) {
        list.remove(0);
    }
    v
}

impl Engine {
    /// The other frames node `n`'s input `inp` has around frame `f`: inside its range, and no
    /// file of a sequence missing there (a held or black stand-in is not that frame).
    pub(crate) fn ts_neighbours(&mut self, tp: &TemporalSmoothParams, inp: usize, f: i32) -> Vec<i32> {
        let range = self.frame_range_of(inp);
        let mut v = tp.neighbours(f, range);
        v.retain(|&g| !self.reads_at(inp, g).into_iter().any(|(r, at)| self.read_frame(r, at).is_some_and(|rf| rf.missing)));
        v
    }

    /// Rgba of node `n` at a frame and `level`, whole, from memory when it was read before. None:
    /// not enough video memory. Read in batches of tiles, each one's let go of once read (the
    /// frames of a window, with all that is upstream of them, would not fit together).
    fn ts_picture(&mut self, n: usize, frame: i32, key: u64, level: u32) -> Option<Arc<Picture>> {
        if let Some(p) = kept(&mut self.tsmooth.pictures, key) {
            return Some(p);
        }
        let (w, h) = self.graph.size(n, &self.sources);
        let (lw, lh) = level_size(w, h, level);
        let (gx, gy) = tile_grid(lw, lh);
        let tiles: Vec<TileCoord> = (0..gy).flat_map(|ty| (0..gx).map(move |tx| TileCoord { tx, ty })).collect();
        let (lw, lh, t) = (lw as usize, lh as usize, TILE as usize);
        let mut px = vec![[0u16; 4]; lw * lh];
        // the tiles this frame already uses stay: only those read here are let go of
        let used: Vec<bool> = self.slot_last.iter().map(|&l| l == self.frame).collect();
        let refused = self.stats.out_of_memory;
        let (mut next, mut band) = (0, 64);
        while next < tiles.len() {
            let b = &tiles[next..(next + band).min(tiles.len())];
            let (refs, _) = self.eval_at(n, RGBA, level, b, frame);
            let short = self.stats.out_of_memory > refused;
            if !short {
                let words = self.read_tiles_half(&refs);
                self.flush();
                for (tc, wd) in b.iter().zip(&words) {
                    if wd.is_empty() {
                        continue;
                    }
                    let halves: &[[u16; 4]] = bytemuck::cast_slice(wd);
                    let (x0, y0) = (tc.tx as usize * t, tc.ty as usize * t);
                    let len = t.min(lw - x0);
                    for y in y0..(y0 + t).min(lh) {
                        px[y * lw + x0..][..len].copy_from_slice(&halves[(y - y0) * t..][..len]);
                    }
                }
                next += b.len();
            }
            for s in 0..self.slots {
                if self.slot_last[s as usize] == self.frame && !used[s as usize] {
                    if short {
                        // computed with a tile missing, perhaps: not kept
                        self.release(s);
                    } else {
                        self.slot_last[s as usize] = self.frame - 1;
                    }
                }
            }
            // the pool looks again for tiles that can go
            self.evict_queue.clear();
            self.forget_refused();
            self.evict_queue_frame = self.frame - 1;
            if short {
                if band == 1 {
                    return None;
                }
                band = (band.min(b.len()) / 2).max(1);
                self.stats.out_of_memory = refused;
            }
        }
        let p = Picture { w: lw, h: lh, px };
        Some(keep(&mut self.tsmooth.pictures, key, p, KEEP_FRAMES, |p| p.px.len() * 8))
    }

    fn ts_luma(&mut self, key: u64, p: &Picture, detail: u32) -> Arc<Img> {
        let key = hash_words(&[key, detail as u64]);
        match kept(&mut self.tsmooth.lumas, key) {
            Some(l) => l,
            None => keep(&mut self.tsmooth.lumas, key, analysis_image(p, detail), KEEP_FRAMES, |i| i.v.len() * 4),
        }
    }

    /// The whole averaged image of node `n` at the current frame and `level`. None: not enough
    /// video memory to read the frames.
    fn ts_image(&mut self, n: usize, tp: &TemporalSmoothParams, inp: usize, level: u32) -> Option<usize> {
        let f = self.graph.frame;
        let (uid, node_hash) = self.graph.get(n).map_or((0, 0), |x| (x.uid, x.hash));
        let node_hash = hash_words(&[node_hash, self.exact as u64]);
        if let Some(i) = self.tsmooth.images.iter().position(|k| (k.uid, k.level, k.node_hash) == (uid, level, node_hash)) {
            return Some(i);
        }
        let frames = self.ts_neighbours(tp, inp, f);
        let picture_key = |e: &mut Engine, g: i32| {
            let h = e.hash_at(inp, g);
            hash_words(&[h, level as u64, e.exact as u64])
        };
        let own_key = picture_key(self, f);
        let keys: Vec<u64> = frames.iter().map(|&g| picture_key(self, g)).collect();
        let size = level_size(self.graph.size(inp, &self.sources).0, self.graph.size(inp, &self.sources).1, level);
        let mut words = vec![
            own_key,
            tp.radius() as u64,
            tp.tolerance.to_bits() as u64,
            tp.softness.to_bits() as u64,
            tp.follow_motion as u64,
            tp.detail as u64,
            size.0 as u64,
            size.1 as u64,
        ];
        words.extend(&keys);
        let key = hash_words(&words);
        // the same image under another fingerprint (its mix or its mask changed)
        if let Some(i) = self.tsmooth.images.iter().position(|k| (k.uid, k.level, k.key) == (uid, level, key)) {
            self.tsmooth.images[i].node_hash = node_hash;
            return Some(i);
        }
        let t0 = std::time::Instant::now();
        let own = self.ts_picture(inp, f, own_key, level)?;
        let mut sm = Smoother::new(&own, tp.tolerance, tp.softness.max(0.0) / (1u32 << level) as f32);
        let (mut t_read, mut t_flow) = (t0.elapsed(), std::time::Duration::ZERO);
        for (&g, &k) in frames.iter().zip(&keys) {
            let t = std::time::Instant::now();
            let other = self.ts_picture(inp, g, k, level)?;
            t_read += t.elapsed();
            let t = std::time::Instant::now();
            // (the same picture on both frames, a still or a held frame: nothing moved)
            let m = if !tp.follow_motion || k == own_key || (other.w, other.h) != (own.w, own.h) {
                None
            } else {
                let mk = hash_words(&[own_key, k, tp.detail as u64]);
                Some(match kept(&mut self.tsmooth.motions, mk) {
                    Some(m) => m,
                    None => {
                        let (a, b) = (self.ts_luma(own_key, &own, tp.detail), self.ts_luma(k, &other, tp.detail));
                        keep(&mut self.tsmooth.motions, mk, motion(&a, &b), 2 * KEEP_FRAMES, |m| m.v.len() * 8)
                    }
                })
            };
            t_flow += t.elapsed();
            sm.add(&other, m.as_deref());
        }
        let image = sm.finish();
        let average = (image.used.par_iter().map(|v| *v as f64).sum::<f64>() / image.used.len().max(1) as f64) as f32;
        if std::env::var_os("GEAR_COMP_PROF").is_some() {
            eprintln!(
                "temporal smooth, frame {f}, {}x{}: {:.0} ms (frames read {:.0} ms, motion {:.0} ms), {average:.2} frames used of {}",
                own.w,
                own.h,
                t0.elapsed().as_secs_f64() * 1e3,
                t_read.as_secs_f64() * 1e3,
                t_flow.as_secs_f64() * 1e3,
                frames.len() + 1
            );
        }
        let list = &mut self.tsmooth.images;
        list.retain(|k| (k.uid, k.level) != (uid, level));
        list.push(Kept { uid, level, node_hash, key, size, image: Arc::new(image), frames: frames.len() + 1, average });
        if list.len() > KEEP_IMAGES {
            list.remove(0);
        }
        Some(list.len() - 1)
    }

    /// Frames node `n`'s last image was averaged from at the current frame (the current one
    /// included), and how many of them a pixel used on average: those of the most detailed view of it
    /// (its thumbnail is computed too, smaller). None: not computed since the node or the frame changed.
    pub fn temporal_smooth_used(&self, n: usize) -> Option<(usize, f32)> {
        let node = self.graph.get(n)?;
        let here = [false, true].map(|exact| hash_words(&[node.hash, exact as u64]));
        self.tsmooth.images.iter().filter(|k| k.uid == node.uid && here.contains(&k.node_hash)).min_by_key(|k| k.level).map(|k| (k.frames, k.average))
    }

    /// TemporalSmooth (rgba): the missing tiles of node `n`.
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn temporal_smooth_eval(
        &mut self,
        n: usize,
        node: &Node,
        tp: &TemporalSmoothParams,
        inp: usize,
        level: u32,
        missing: &[(usize, TileCoord)],
        key_of: &dyn Fn(TileCoord) -> TileKey,
        out: &mut [TileRef],
    ) {
        let coords: Vec<TileCoord> = missing.iter().map(|m| m.1).collect();
        if tp.shows_input() {
            let refs = self.eval(inp, RGBA, level, &coords);
            for ((i, _), r) in missing.iter().zip(refs) {
                out[*i] = r;
            }
            return;
        }
        let Some(at) = self.ts_image(n, tp, inp, level) else { return };
        let (image, (lw, lh)) = (self.tsmooth.images[at].image.clone(), self.tsmooth.images[at].size);
        let white = tp.window();
        let tiles: Vec<Vec<u32>> =
            coords.par_iter().map(|tc| tile_words(&image, lw as usize, lh as usize, *tc, tp.show_frames.then_some(white))).collect();
        let mask = node.inputs.get(1).copied().flatten();
        let mixed = !tp.show_frames && (tp.mix < 1.0 || mask.is_some());
        let mut items: Vec<(u32, &[u32])> = Vec::with_capacity(missing.len());
        if !mixed {
            for ((i, tc), words) in missing.iter().zip(&tiles) {
                let Some(r) = self.alloc_ref(key_of(*tc), false) else { continue };
                items.push((r[0], words));
                out[*i] = r;
            }
            self.upload_batch(&items);
            return;
        }
        // the averaged image as tiles of its own, then the input towards it through the mask
        let ins = self.eval(inp, RGBA, level, &coords);
        let masks = match mask {
            Some(m) => self.eval_mask(&node.mask_ch, m, level, &coords),
            None => vec![NO_TILE; coords.len()],
        };
        let mut p = [0.0f32; 16];
        p[0] = tp.mix;
        p[1] = tp.mask_invert as u32 as f32;
        let mut jobs = Vec::with_capacity(missing.len());
        for ((((i, tc), words), a), m) in missing.iter().zip(&tiles).zip(ins).zip(masks) {
            let key = key_of(*tc);
            let Some(s) = self.alloc_ref(TileKey { hash: layer_hash(key.hash, "temporal smooth"), ..key }, false) else { continue };
            let Some(r) = self.alloc_ref(key, false) else { continue };
            items.push((s[0], words));
            let mut j = Job::new(r[0], level, *tc, lw, lh, p);
            j.a[4] = a[0];
            j.a[5] = s[0];
            j.b[4] = m[0];
            jobs.push(j);
            out[*i] = r;
        }
        self.upload_batch(&items);
        self.dispatch(Kernel::Dissolve, &jobs);
    }
}

/// A tile of the averaged image as the pool holds it; `white`: the frames used over it instead, in
/// grey.
fn tile_words(image: &Smoothed, w: usize, h: usize, tc: TileCoord, white: Option<f32>) -> Vec<u32> {
    let t = TILE as usize;
    let mut words = vec![0u32; SLOT_U32 as usize];
    let halves: &mut [[u16; 4]] = bytemuck::cast_slice_mut(&mut words);
    let (x0, y0) = (tc.tx as usize * t, tc.ty as usize * t);
    for y in y0..(y0 + t).min(h) {
        for x in x0..(x0 + t).min(w) {
            let i = y * w + x;
            halves[(y - y0) * t + (x - x0)] = match white {
                None => image.px[i],
                Some(white) => {
                    let v = f16::from_f32(image.used[i] / white).to_bits();
                    [v, v, v, f16::ONE.to_bits()]
                }
            };
        }
    }
    words
}

#[cfg(test)]
mod tests {
    use super::*;

    const W: usize = 360;
    const H: usize = 200;
    /// Pixels per frame.
    const SLIDE: [f32; 2] = [3.3, -1.7];
    /// Border left out of the measures: pixels that come into the image from one frame to another.
    const EDGE: usize = 24;

    /// A number in 0..1 of a pixel of a frame, the same at every run.
    fn random(x: usize, y: usize, f: i32, c: u32) -> f32 {
        let mut h = (x as u32).wrapping_mul(0x9E37_79B1)
            ^ (y as u32).wrapping_mul(0x85EB_CA77)
            ^ ((f + 100) as u32).wrapping_mul(0xC2B2_AE3D)
            ^ c.wrapping_mul(0x27D4_EB2F);
        for m in [0x2C1B_3C6Du32, 0x297A_2D39] {
            h = (h ^ (h >> 15)).wrapping_mul(m);
        }
        (h ^ (h >> 16)) as f32 / u32::MAX as f32
    }

    /// A textured surface sliding by SLIDE every frame.
    fn surface(x: f32, y: f32, f: i32) -> [f32; 3] {
        let (x, y) = (x - SLIDE[0] * f as f32, y - SLIDE[1] * f as f32);
        let v = 0.35
            + 0.12 * (x * 0.21).sin() * (y * 0.17).cos()
            + 0.08 * ((x + y) * 0.043).sin()
            + 0.06 * (x * 0.61).sin() * (y * 0.53).sin()
            + 0.05 * (x * 0.071 - y * 0.113).cos();
        [v, v * 0.8, v * 0.5]
    }

    /// Where the bright disc is at a frame: it crosses the image at 40 pixels per frame.
    fn disc(f: i32) -> (f32, f32) {
        (180.0 + 40.0 * f as f32, 100.0)
    }

    fn picture(at: impl Fn(usize, usize) -> [f32; 4] + Sync) -> Picture {
        Picture { w: W, h: H, px: (0..W * H).into_par_iter().map(|i| at(i % W, i / W).map(|v| f16::from_f32(v).to_bits())).collect() }
    }

    fn frame(f: i32, noise: f32, with_disc: bool) -> Picture {
        picture(|x, y| {
            let mut c = surface(x as f32, y as f32, f);
            let (dx, dy) = disc(f);
            if with_disc && (x as f32 - dx).hypot(y as f32 - dy) < 14.0 {
                c = [6.0, 4.0, 1.0];
            }
            let n: [f32; 3] = std::array::from_fn(|k| (random(x, y, f, k as u32) + random(x, y, f, k as u32 + 8) - 1.0) * noise);
            [c[0] + n[0], c[1] + n[1], c[2] + n[2], 1.0]
        })
    }

    fn smooth(frames: &[Picture], centre: usize, tp: &TemporalSmoothParams) -> Smoothed {
        let mut s = Smoother::new(&frames[centre], tp.tolerance, tp.softness);
        for (i, p) in frames.iter().enumerate().filter(|(i, _)| *i != centre && i.abs_diff(centre) <= tp.radius() as usize) {
            let _ = i;
            let m = tp.follow_motion.then(|| motion(&analysis_image(&frames[centre], tp.detail), &analysis_image(p, tp.detail)));
            s.add(p, m.as_ref());
        }
        s.finish()
    }

    /// Root mean square of the difference (rgb) over the pixels chosen, the border left out.
    fn error(a: &[[u16; 4]], b: &[[u16; 4]], of: impl Fn(f32, f32) -> bool) -> f64 {
        let (mut s, mut n) = (0.0, 0.0f64);
        for y in EDGE..H - EDGE {
            for x in EDGE..W - EDGE {
                if of(x as f32, y as f32) {
                    let (p, q) = (a[y * W + x], b[y * W + x]);
                    s += (0..3).map(|c| (half(p[c]) as f64 - half(q[c]) as f64).powi(2)).sum::<f64>();
                    n += 3.0;
                }
            }
        }
        (s / n).sqrt()
    }

    /// Noise drawn again at every frame over a texture that slides: three frames on each side
    /// leave less than half of it, following the motion; averaged in place the texture is not the
    /// same from one frame to the next, and is left alone.
    #[test]
    fn noise_halved_on_a_moving_texture() {
        let frames: Vec<Picture> = (-3..=3).map(|f| frame(f, 0.05, false)).collect();
        let clean = frame(0, 0.0, false);
        let before = error(&frames[3].px, &clean.px, |_, _| true);
        let tp = TemporalSmoothParams::default();
        let out = smooth(&frames, 3, &tp);
        let after = error(&out.px, &clean.px, |_, _| true);
        let used = out.used.iter().sum::<f32>() / out.used.len() as f32;
        println!("noise {before:.4} -> {after:.4} ({:.2} times less), {used:.2} frames used of 7", before / after);
        assert!(after * 2.0 < before, "{before} -> {after}");
        assert!(used > 5.5, "{used}");
        // alpha is as it was
        assert!(out.px.iter().all(|p| p[3] == f16::ONE.to_bits()));
        // two frames do better than one, three better than two
        let with = |radius| error(&smooth(&frames, 3, &TemporalSmoothParams { radius, ..tp.clone() }).px, &clean.px, |_, _| true);
        let (one, two) = (with(1), with(2));
        assert!(before > one && one > two && two > after, "{before} {one} {two} {after}");
    }

    /// A bright disc crossing the image at 40 pixels a frame leaves nothing where it was on the
    /// other frames, and stays as it is where it is now.
    #[test]
    fn nothing_trails_behind_a_fast_object() {
        let frames: Vec<Picture> = (-3..=3).map(|f| frame(f, 0.05, true)).collect();
        let clean = frame(0, 0.0, true);
        let out = smooth(&frames, 3, &TemporalSmoothParams::default());
        let before = error(&frames[3].px, &clean.px, |_, _| true);
        // where the disc was, or will be, on the other frames
        let passed = |x: f32, y: f32| (-3..=3).any(|f| f != 0 && (x - disc(f).0).hypot(y - disc(f).1) < 14.0);
        let there = |x: f32, y: f32| (x - disc(0).0).hypot(y - disc(0).1) < 16.0;
        let (trail, own) = (error(&out.px, &clean.px, passed), error(&out.px, &clean.px, there));
        println!("noise {before:.4}; where the disc passed {trail:.4}; on the disc {own:.4}");
        // the disc is some 6 above the surface: 1 % of it left behind would be 0.06
        assert!(trail <= before * 1.05, "a trail: {trail} (noise {before})");
        assert!(own <= before * 1.2, "the disc changed: {own} (noise {before})");
        // averaged in place without the comparison, it would
        let blind = smooth(&frames, 3, &TemporalSmoothParams { tolerance: 1e3, follow_motion: false, ..Default::default() });
        assert!(error(&blind.px, &clean.px, passed) > 5.0 * before);
    }

    /// The frames averaged stop at the ends of the input's range; a generator has none.
    #[test]
    fn frames_at_the_ends_of_the_range() {
        let tp = TemporalSmoothParams::default();
        let r = Some((150, 156));
        assert_eq!(tp.neighbours(153, r), [150, 151, 152, 154, 155, 156]);
        assert_eq!(tp.neighbours(150, r), [151, 152, 153]);
        assert_eq!(tp.neighbours(155, r), [152, 153, 154, 156]);
        assert_eq!(tp.neighbours(150, Some((150, 150))), [0i32; 0]);
        assert_eq!(tp.neighbours(400, r), [0i32; 0]);
        assert_eq!(tp.neighbours(0, None), [-3, -2, -1, 1, 2, 3]);
        assert_eq!(tp.neighbours(i32::MAX, None), [i32::MAX - 3, i32::MAX - 2, i32::MAX - 1]);
        assert_eq!(TemporalSmoothParams { radius: 40, ..tp }.neighbours(0, None).len(), 2 * MAX_RADIUS as usize);
    }

    /// Frames that have nothing in common leave the image as it was, to the bit; values below zero,
    /// far above one and not finite are neither clipped nor spread.
    #[test]
    fn unlike_frames_and_odd_values() {
        let odd = [-0.25, 1.0, 900.0, 60000.0, f32::NAN, f32::INFINITY];
        let own = picture(|x, y| if x % 40 == 20 && y % 40 == 20 { [odd[(x / 40 + y / 40) % 6]; 4] } else { [0.18, 0.2, 0.22, 1.0] });
        let other = picture(|x, y| [2.0 + (x % 7) as f32, 3.0, 1.0 + (y % 5) as f32, 1.0]);
        for motion in [None, Some(Motion { w: 90, h: 50, v: vec![[0.3, f32::NAN]; 90 * 50] })] {
            let mut s = Smoother::new(&own, 0.035, 3.0);
            s.add(&other, motion.as_ref());
            assert!(s.finish().px == own.px);
        }
        // the same frame twice: the average is the frame, whatever its values
        let mut s = Smoother::new(&own, 0.035, 3.0);
        s.add(&own, None);
        let out = s.finish();
        assert!(out.px == own.px);
        assert!(out.used[5 * W + 5] == 2.0);
        // every half float goes through the square root and back
        for b in 0..=u16::MAX {
            let v = f16::from_bits(b);
            if v.is_finite() {
                assert_eq!(f16::from_f32(decode(code(v.to_f32()))), v);
            }
        }
    }

    /// The resampling: exact on whole pixels, close to the function between them, never past the
    /// pixels it reads.
    #[test]
    fn resampling() {
        let f = |x: f32, y: f32| 0.5 + 0.3 * (x * 0.5).sin() * (y * 0.4).cos();
        let src: Vec<[f32; 4]> = (0..W * H).map(|i| [f((i % W) as f32, (i / W) as f32), if i % W > 100 { 50.0 } else { 0.0 }, 0.0, 1.0]).collect();
        assert_eq!(resample(&src, W, H, 57.0, 33.0), src[33 * W + 57]);
        let mut worst = 0.0f32;
        for i in 0..2000 {
            let (x, y) = (10.0 + random(i, 0, 0, 0) * 330.0, 10.0 + random(i, 1, 0, 0) * 170.0);
            let v = resample(&src, W, H, x, y);
            worst = worst.max((v[0] - f(x, y)).abs());
            assert!((0.0..=50.0).contains(&v[1]) && (v[3] - 1.0).abs() < 1e-5);
        }
        assert!(worst < 0.01, "{worst}");
        // outside the image, and nowhere: its borders
        assert_eq!(resample(&src, W, H, -50.0, -50.0), src[0]);
        assert_eq!(resample(&src, W, H, 1e9, 1e9), src[W * H - 1]);
        assert_eq!(resample(&src, W, H, f32::NAN, 0.0), src[0]);
    }

    /// Saved in a scene and read back with its settings, its mask wire included; settings missing
    /// from a file take their defaults.
    #[test]
    fn scene_round_trip() {
        let mut g = Graph::default();
        let r = g.add("Read1", NodeKind::read(0, String::new()), vec![], [0.0, 0.0]);
        let tp = TemporalSmoothParams {
            radius: 5,
            tolerance: 0.05,
            softness: 4.5,
            follow_motion: false,
            detail: 1920,
            show_frames: true,
            mix: 0.75,
            mask_invert: true,
        };
        let kind = NodeKind::TemporalSmooth(Box::new(tp));
        let id = g.add("TemporalSmooth1", kind.clone(), vec![Some(r), Some(r)], [0.0, 100.0]);
        let text = g.to_ron_string();
        let back = Graph::from_ron_str(&text).unwrap();
        assert_eq!(back.get(id).unwrap().kind, kind);
        assert_eq!(back.get(id).unwrap().inputs, [Some(r), Some(r)]);
        let at = text.find("TemporalSmooth((").unwrap() + "TemporalSmooth((".len();
        let end = at + text[at..].find(')').unwrap();
        let back = Graph::from_ron_str(&format!("{}{}", &text[..at], &text[end..])).unwrap();
        assert_eq!(back.get(id).unwrap().kind, NodeKind::TemporalSmooth(Box::default()));
    }
}
