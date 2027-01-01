//! GearFilm material effects (`effects.py`, `view.py`): light leaks and textures
//! (dust, scratches, paper, stains, glass plate). Same numpy draws, in the same
//! order (identical positions, sizes and colours); the low-definition fields are
//! prepared here and resampled like OpenCV 5's `cv2.remap` (bicubic A = −0.75).
//! Dust and scratches are drawn like OpenCV on a float image (solid pixels:
//! LINE_AA becomes LINE_8 there), see `draw.rs`.

use super::grain::{border_index, cv_gaussian_blur, cv_gaussian_blur_xy, Border};
use super::post::hex_to_work;
use crate::nprand::Pcg64;

/// Low-definition field (h × w × ch, row-major) covering the whole image.
#[derive(Clone, Debug)]
pub struct LowField {
    pub w: usize,
    pub h: usize,
    pub ch: usize,
    pub data: Vec<f32>,
}

/// OpenCV's `interpolateCubic` (A = −0.75), in float.
pub fn cubic_coeffs(x: f32) -> [f32; 4] {
    const A: f32 = -0.75;
    let c0 = ((A * (x + 1.0) - 5.0 * A) * (x + 1.0) + 8.0 * A) * (x + 1.0) - 4.0 * A;
    let c1 = ((A + 2.0) * x - (A + 3.0)) * x * x + 1.0;
    let c2 = ((A + 2.0) * (1.0 - x) - (A + 3.0)) * (1.0 - x) * (1.0 - x) + 1.0;
    [c0, c1, c2, 1.0 - c0 - c1 - c2]
}

impl LowField {
    /// `cv2.remap(…, INTER_CUBIC, borderMode=BORDER_REFLECT)` at point (sx, sy) of the field.
    pub fn sample(&self, sx: f32, sy: f32, out: &mut [f32]) {
        // OpenCV 5: exact position (no more rounding to 1/32 with float maps)
        let (fx, fy) = (sx.floor(), sy.floor());
        let (ix, iy) = (fx as i32 - 1, fy as i32 - 1);
        let cx = cubic_coeffs(sx - fx);
        let cy = cubic_coeffs(sy - fy);
        let mut wt = [0f32; 16];
        for k1 in 0..4 {
            for k2 in 0..4 {
                wt[k1 * 4 + k2] = cy[k1] * cx[k2];
            }
        }
        let (w, h, ch) = (self.w as i32, self.h as i32, self.ch);
        let at = |x: usize, y: usize, c: usize| self.data[(y * self.w + x) * ch + c];
        if (ix as u32) < (w - 3).max(0) as u32 && (iy as u32) < (h - 3).max(0) as u32 {
            let (x0, y0) = (ix as usize, iy as usize);
            for (c, o) in out.iter_mut().enumerate().take(ch) {
                let mut sum = 0f32;
                for r in 0..4 {
                    let y = y0 + r;
                    let row = at(x0, y, c) * wt[r * 4] + at(x0 + 1, y, c) * wt[r * 4 + 1] + at(x0 + 2, y, c) * wt[r * 4 + 2] + at(x0 + 3, y, c) * wt[r * 4 + 3];
                    sum = if r == 0 { row } else { sum + row };
                }
                *o = sum;
            }
        } else {
            let xs: [usize; 4] = [0, 1, 2, 3].map(|i| border_index((ix + i) as isize, w as isize, Border::Reflect));
            let ys: [usize; 4] = [0, 1, 2, 3].map(|i| border_index((iy + i) as isize, h as isize, Border::Reflect));
            for (c, o) in out.iter_mut().enumerate().take(ch) {
                let mut sum = 0f32;
                for r in 0..4 {
                    for k in 0..4 {
                        sum += at(xs[k], ys[r], c) * wt[r * 4 + k];
                    }
                }
                *o = sum;
            }
        }
    }

    /// `sample_full` over a whole `w` × `h` image (on the CPU).
    pub fn resample(&self, w: usize, h: usize) -> LowField {
        let (kx, ky) = ((self.w as f64 / w as f64) as f32, (self.h as f64 / h as f64) as f32);
        let mut data = vec![0f32; w * h * self.ch];
        for y in 0..h {
            let sy = (y as f32 + 0.5) * ky - 0.5;
            for x in 0..w {
                let sx = (x as f32 + 0.5) * kx - 0.5;
                let o = (y * w + x) * self.ch;
                self.sample(sx, sy, &mut data[o..o + self.ch]);
            }
        }
        LowField { w, h, ch: self.ch, data }
    }

    /// Aux words: [w, h, ch, f32 data…].
    pub fn words(&self) -> Vec<u32> {
        let mut v = vec![self.w as u32, self.h as u32, self.ch as u32];
        v.extend(self.data.iter().map(|x| x.to_bits()));
        v
    }
}

/// The `smooth_noise` field before resampling: blurred normal noise, brought to [0, 1].
pub fn smooth_noise_field(full_w: usize, full_h: usize, scale_px: f64, rng: &mut Pcg64) -> LowField {
    let sh = ((full_h as f64 / scale_px) as usize + 3).max(4);
    let sw = ((full_w as f64 / scale_px) as usize + 3).max(4);
    let n: Vec<f32> = (0..sw * sh).map(|_| rng.standard_normal() as f32).collect();
    let n = cv_gaussian_blur(&n, sw, sh, 1.0, Border::Reflect101);
    let mn = n.iter().copied().fold(f32::INFINITY, f32::min);
    let mx = n.iter().copied().fold(f32::NEG_INFINITY, f32::max);
    let d = ((mx - mn) as f64).max(1e-6) as f32;
    LowField { w: sw, h: sh, ch: 1, data: n.iter().map(|v| (v - mn) / d).collect() }
}

const LEAK_COLORS: [(&str, [&str; 3]); 5] = [
    ("warm", ["#ff7a1a", "#ffc04d", "#ff3d14"]),
    ("red", ["#ff2a10", "#ff6a1f", "#c8102e"]),
    ("golden", ["#ffb340", "#ffe08a", "#ff8c1a"]),
    ("magenta", ["#ff2d6f", "#ff7a3d", "#b01aff"]),
    ("cool", ["#4da6ff", "#a0e0ff", "#7a5cff"]),
];

pub const LEAK_STYLES: [&str; 5] = ["warm", "red", "golden", "magenta", "cool"];
pub const LEAK_POSITIONS: [&str; 5] = ["left", "right", "top", "bottom", "random"];

/// Light leak (`light_leak`): the low-definition colour field (≈ 384 px on the long
/// side) to resample over the `full_w` × `full_h` image.
pub fn light_leak(full_w: usize, full_h: usize, position: &str, style: &str, seed: u32) -> LowField {
    let mut rng = Pcg64::default_rng(seed as u64 + 101);
    let s = 384.0 / full_w.max(full_h) as f64;
    let sh = ((full_h as f64 * s) as usize).max(8);
    let sw = ((full_w as f64 * s) as usize).max(8);
    let pos = if position == "random" { ["left", "right", "top", "bottom"][rng.integers(0, 4) as usize] } else { position };
    let reach = rng.uniform(0.18, 0.4) as f32;
    let horiz = pos == "left" || pos == "right";
    let (swf, shf) = (sw as f32, sh as f32);
    let dist_along = |x: usize, y: usize| -> (f32, f32) {
        let (xf, yf) = (x as f32, y as f32);
        match pos {
            "left" => (xf / swf, yf / shf),
            "right" => (1.0 - xf / swf, yf / shf),
            "top" => (yf / shf, xf / swf),
            _ => (1.0 - yf / shf, xf / swf),
        }
    };
    let _ = horiz;
    let mut mask: Vec<f32> = (0..sw * sh).map(|i| (-dist_along(i % sw, i / sw).0 / reach).exp()).collect();
    let mut streaks = vec![0f32; sw * sh];
    for _ in 0..rng.integers(2, 5) {
        let c = rng.uniform(0.05, 0.95) as f32;
        let wd = rng.uniform(0.06, 0.25) as f32;
        let a = rng.uniform(0.5, 1.0) as f32;
        for (i, st) in streaks.iter_mut().enumerate() {
            let z = (dist_along(i % sw, i / sw).1 - c) / wd;
            *st += a * (-0.5 * (z * z)).exp();
        }
    }
    for (m, st) in mask.iter_mut().zip(&streaks) {
        *m *= 0.35 + st;
    }
    let n40 = smooth_noise_field(sw, sh, 40.0, &mut rng).resample(sw, sh);
    for (m, n) in mask.iter_mut().zip(&n40.data) {
        *m *= 0.7 + 0.6 * n;
    }
    let cols = LEAK_COLORS.iter().find(|c| c.0 == style).unwrap_or(&LEAK_COLORS[0]).1.map(hex_to_work);
    let t = smooth_noise_field(sw, sh, 60.0, &mut rng).resample(sw, sh);
    let mut data = vec![0f32; sw * sh * 3];
    for i in 0..sw * sh {
        let tv = t.data[i];
        for c in 0..3 {
            let col = if tv < 0.5 { cols[0][c] + (cols[1][c] - cols[0][c]) * (tv * 2.0) } else { cols[1][c] + (cols[2][c] - cols[1][c]) * ((tv - 0.5) * 2.0) };
            data[i * 3 + c] = mask[i] * col;
        }
    }
    LowField { w: sw, h: sh, ch: 3, data }
}

/// A drawn stroke (filled `cv2.circle` or `cv2.polylines`): channel 0 (light) or 1 (dark).
#[derive(Clone, Debug)]
pub enum Shape {
    Circle { x: f32, y: f32, r: f32, a: f32, ch: u32 },
    Line { pts: Vec<[f32; 2]>, a: f32, thick: f32, ch: u32 },
}

impl Shape {
    pub fn bounds(&self) -> [f32; 4] {
        match self {
            Shape::Circle { x, y, r, .. } => [x - r - 1.0, y - r - 1.0, x + r + 1.0, y + r + 1.0],
            Shape::Line { pts, thick, .. } => {
                let m = thick * 0.5 + 1.0;
                let mut b = [f32::MAX, f32::MAX, f32::MIN, f32::MIN];
                for p in pts {
                    b = [b[0].min(p[0]), b[1].min(p[1]), b[2].max(p[0]), b[3].max(p[1])];
                }
                [b[0] - m, b[1] - m, b[2] + m, b[3] + m]
            }
        }
    }
}

pub const TEXTURE_KINDS: [&str; 5] = ["dust", "scratches", "paper", "stains", "plate"];

/// What the GPU needs for a texture.
pub struct TexturePlan {
    /// 1 dust, 2 scratches, 3 paper, 4 stains, 5 glass plate.
    pub kind: u32,
    /// Drawn strokes (dust, scratches, plate dust).
    pub shapes: Vec<Shape>,
    /// Blur of the strokes or of the stain map (`_blur`, in pixels).
    pub blur: f64,
    /// Low-definition fields: paper [low], stains [n, n2], plate [wob, fog].
    pub fields: Vec<LowField>,
    /// Paper fibres (full definition, standard deviation 1).
    pub fibers: Option<Vec<f32>>,
    /// Plate dust intensity (k × 0.7); otherwise k.
    pub dust_k: f32,
    pub stain: [f32; 3],
}

fn dust_shapes(w: f32, h: f32, l: f32, rng: &mut Pcg64, shapes: &mut Vec<Shape>) {
    for _ in 0..rng.integers(60, 140) {
        let x = rng.uniform(0.0, w as f64);
        let y = rng.uniform(0.0, h as f64);
        let rf = l as f64 * rng.uniform(0.0004, 0.0022);
        let r = (rf.round_ties_even() as i64).max(1) as f64;
        let a = rng.uniform(0.4, 1.0) * (1f64).min((rf / r).powi(2));
        let ch = if rng.next_f64() < 0.75 { 0 } else { 1 };
        shapes.push(Shape::Circle { x: x.round_ties_even() as f32, y: y.round_ties_even() as f32, r: r as f32, a: a as f32, ch });
    }
    let thick_f = l as f64 * 0.0004;
    let thick = (thick_f.round_ties_even() as i64).max(1) as f64;
    let hair_a = (1f64).min(thick_f / thick);
    for _ in 0..rng.integers(2, 6) {
        let mut pts = vec![(rng.uniform(0.0, w as f64), rng.uniform(0.0, h as f64))];
        let mut ang = rng.uniform(0.0, 2.0 * std::f64::consts::PI);
        let seg = l as f64 * rng.uniform(0.004, 0.012);
        for _ in 0..rng.integers(6, 16) {
            ang += rng.normal(0.0, 0.5);
            let (x0, y0) = *pts.last().unwrap();
            pts.push((x0 + seg * ang.cos(), y0 + seg * ang.sin()));
        }
        let a = rng.uniform(0.4, 0.8) * hair_a;
        let pts = pts.iter().map(|(x, y)| [x.round_ties_even() as f32, y.round_ties_even() as f32]).collect();
        shapes.push(Shape::Line { pts, a: a as f32, thick: thick as f32, ch: 0 });
    }
}

/// `texture`: the computation plan of a texture over a `w` × `h` image (opacity k).
pub fn texture(kind: &str, k: f32, seed: u32, w: usize, h: usize) -> Option<TexturePlan> {
    if k <= 0.0 {
        return None;
    }
    let mut rng = Pcg64::default_rng(seed as u64 + 202);
    let (wf, hf) = (w as f32, h as f32);
    let l = w.max(h) as f32;
    let mut plan = TexturePlan { kind: 0, shapes: Vec::new(), blur: 0.0, fields: Vec::new(), fibers: None, dust_k: k, stain: [0.0; 3] };
    match kind {
        "dust" => {
            plan.kind = 1;
            dust_shapes(wf, hf, l, &mut rng, &mut plan.shapes);
            plan.blur = l as f64 * 0.0003;
        }
        "scratches" => {
            plan.kind = 2;
            for _ in 0..rng.integers(4, 12) {
                let mut x = rng.uniform(0.0, w as f64);
                let y0 = rng.uniform(-0.2, 0.6) * h as f64;
                let y1 = y0 + rng.uniform(0.3, 1.2) * h as f64;
                let drift = rng.normal(0.0, w as f64 * 0.002);
                let mut pts = Vec::with_capacity(24);
                for i in 0..24 {
                    // np.linspace(y0, y1, 24)
                    let y = if i == 23 { y1 } else { y0 + (y1 - y0) / 23.0 * i as f64 };
                    x += drift + rng.normal(0.0, w as f64 * 0.0006);
                    pts.push([x.round_ties_even() as f32, y.round_ties_even() as f32]);
                }
                let tf = l as f64 * rng.uniform(0.0002, 0.0006);
                let t = (tf.round_ties_even() as i64).max(1) as f64;
                let a = rng.uniform(0.3, 0.9) * (1f64).min(tf / t);
                plan.shapes.push(Shape::Line { pts, a: a as f32, thick: t as f32, ch: 0 });
            }
            plan.blur = l as f64 * 0.0002;
        }
        "paper" => {
            plan.kind = 3;
            plan.fields.push(smooth_noise_field(w, h, l as f64 * 0.05, &mut rng));
            let mut frng = Pcg64::default_rng(rng.integers(0, 1 << 30) as u64);
            let mut n = vec![0f32; w * h];
            frng.fill_standard_normal_f32(&mut n);
            let sx = (l as f64 * 0.0012).max(0.3);
            let sy = (l as f64 * 0.0004).max(0.3);
            let mut fib = cv_gaussian_blur_xy(&n, w, h, sx, sy, Border::Reflect101);
            let step = ((((w * h) as f64 / 250_000.0).sqrt()) as usize).max(1);
            let vals: Vec<f64> = (0..h).step_by(step).flat_map(|y| (0..w).step_by(step).map(move |x| (y, x))).map(|(y, x)| fib[y * w + x] as f64).collect();
            let mean = vals.iter().sum::<f64>() / vals.len() as f64;
            let sd = ((vals.iter().map(|v| (v - mean) * (v - mean)).sum::<f64>() / vals.len() as f64).sqrt()).max(1e-6) as f32;
            fib.iter_mut().for_each(|v| *v /= sd);
            plan.fibers = Some(fib);
        }
        "stains" => {
            plan.kind = 4;
            plan.fields.push(smooth_noise_field(w, h, l as f64 * 0.08, &mut rng));
            plan.fields.push(smooth_noise_field(w, h, l as f64 * 0.02, &mut rng));
            plan.blur = l as f64 * 0.002;
            let st = hex_to_work("#b08850");
            let m = st[0].max(st[1]).max(st[2]).max(1e-6);
            plan.stain = st.map(|v| v / m);
        }
        "plate" => {
            plan.kind = 5;
            plan.fields.push(smooth_noise_field(w, h, l as f64 * 0.03, &mut rng));
            plan.fields.push(smooth_noise_field(w, h, l as f64 * 0.15, &mut rng));
            dust_shapes(wf, hf, l, &mut rng, &mut plan.shapes);
            plan.blur = l as f64 * 0.0003;
            plan.dust_k = k * 0.7;
        }
        _ => return None,
    }
    Some(plan)
}

/// Drawn strokes (channel 0 → r, channel 1 → g), in `tile` × `tile` half tiles: only the
/// touched tiles exist.
pub fn draw_tiles(shapes: &[Shape], w: usize, h: usize, tile: usize) -> std::collections::HashMap<(u32, u32), Vec<u32>> {
    use super::draw::Canvas;
    let mut cv = [Canvas::new(w, h, tile), Canvas::new(w, h, tile)];
    for s in shapes {
        match s {
            Shape::Circle { x, y, r, a, ch } => cv[*ch as usize].circle_fill(*x as i64, *y as i64, *r as i64, *a),
            Shape::Line { pts, a, thick, ch } => {
                let p: Vec<(i64, i64)> = pts.iter().map(|q| (q[0] as i64, q[1] as i64)).collect();
                cv[*ch as usize].polyline(&p, *thick as i64, *a);
            }
        }
    }
    let keys: std::collections::BTreeSet<(u32, u32)> = cv[0].tiles.keys().chain(cv[1].tiles.keys()).copied().collect();
    let hb = |v: f32| half::f16::from_f32(v).to_bits() as u32;
    let zero = vec![0f32; tile * tile];
    keys.into_iter()
        .map(|k| {
            let a = cv[0].tiles.get(&k).unwrap_or(&zero);
            let b = cv[1].tiles.get(&k).unwrap_or(&zero);
            let mut words = vec![0u32; tile * tile * 2];
            for i in 0..tile * tile {
                words[i * 2] = hb(a[i]) | (hb(b[i]) << 16);
                words[i * 2 + 1] = hb(1.0) << 16;
            }
            (k, words)
        })
        .collect()
}

// ---------------------------------------------------------------- frames

pub const FRAME_KINDS: [&str; 5] = ["35mm", "instant", "darkroom", "white", "rounded"];

/// `frame_borders`: frame thicknesses (top, bottom, left, right) for a w × h image.
pub fn frame_borders(kind: &str, scale: f32, w: u32, h: u32) -> [i64; 4] {
    let l = w.max(h) as f64;
    let s = scale as f64;
    let r = |v: f64| v.round_ties_even() as i64;
    match kind {
        "35mm" => {
            let mm = l / 36.0;
            let (band, side) = (r(5.5 * mm * s), r(1.0 * mm * s));
            if w >= h {
                [band, band, side, side]
            } else {
                [side, side, band, band]
            }
        }
        "instant" => {
            let b = r(0.06 * w as f64 * s);
            [b, r(0.22 * w as f64 * s), b, b]
        }
        "darkroom" => [r(0.035 * l * s); 4],
        "white" => [r(0.05 * l * s); 4],
        _ => [0; 4],
    }
}

/// `output_geometry`: canvas size (frame included) and position of the image inside it.
pub fn frame_geometry(enabled: bool, kind: &str, outside: bool, scale: f32, w: u32, h: u32) -> (u32, u32, u32, u32) {
    if !enabled || !outside || kind == "rounded" || !FRAME_KINDS.contains(&kind) {
        return (w, h, 0, 0);
    }
    // a scale below zero draws no frame, and a canvas past the largest side drawn is held there
    // (the sums wrapped around: a frame below zero gave a canvas smaller than the image, the image
    // placed past its edge)
    let most = crate::warp::MAX_SIDE as i64;
    let [t, b, l, r] = frame_borders(kind, scale, w, h).map(|v| v.clamp(0, most));
    let side = |v: u32, a: i64, c: i64| (v as i64 + a + c).min(most) as u32;
    (side(w, l, r), side(h, t, b), l as u32, t as u32)
}

/// A text laid on the canvas: corner (x, y), size, per-pixel opacity 0..1.
#[derive(Clone, Debug)]
pub struct Stamp {
    pub x: i64,
    pub y: i64,
    pub w: usize,
    pub h: usize,
    pub a: Vec<f32>,
}

/// The frame ready for the GPU.
pub struct FramePlan {
    /// 1 35 mm, 2 instant, 3 filed passe-partout, 4 white border, 5 rounded corners.
    pub kind: u32,
    pub outside: bool,
    /// Canvas size and window rectangle (x0, y0, x1, y1).
    pub canvas: (u32, u32),
    pub win: [f32; 4],
    /// Position and size of the image in the canvas.
    pub at: (u32, u32),
    pub img: (u32, u32),
    pub scale: f32,
    pub stamps: Vec<Stamp>,
    /// Passe-partout: two `smooth_noise` fields over the canvas.
    pub fields: Vec<LowField>,
}

pub fn frame_plan(kind: &str, outside: bool, scale: f32, seed: u32, label: &str, iw: u32, ih: u32) -> Option<FramePlan> {
    // (a scale below zero draws no frame, as in `frame_geometry`)
    let scale = scale.max(0.0);
    let k = match kind {
        "35mm" => 1,
        "instant" => 2,
        "darkroom" => 3,
        "white" => 4,
        "rounded" => 5,
        _ => return None,
    };
    let outside = outside && kind != "rounded";
    let (cw, ch, ix, iy) = frame_geometry(true, kind, outside, scale, iw, ih);
    let [t, b, l, r] = frame_borders(kind, scale, iw, ih);
    let win = if outside {
        [ix as f32, iy as f32, (ix + iw) as f32, (iy + ih) as f32]
    } else {
        [l as f32, t as f32, (cw as i64 - r) as f32, (ch as i64 - b) as f32]
    };
    let mut plan = FramePlan { kind: k, outside, canvas: (cw, ch), win, at: (ix, iy), img: (iw, ih), scale, stamps: Vec::new(), fields: Vec::new() };
    if k == 1 {
        // edge markings (text), like `_frame_35mm`
        let landscape = iw >= ih;
        let mm = iw.max(ih) as f64 / 36.0;
        let s = scale as f64;
        let (big_u, big_v) = if landscape { (cw as f64, ch as f64) } else { (ch as f64, cw as f64) };
        let band = if landscape { win[1] as f64 } else { win[0] as f64 };
        let ph = 2.8 * mm * s;
        let v_top = (band - ph) / 2.0 * 0.55;
        let size = ((1.4 * mm * s) as i64).max(8) as f32;
        let v_text = big_v - v_top - ph - 1.9 * mm * s;
        for (txt, uf) in [(label, 0.08), ("12", 0.62), ("12A", 0.80)] {
            if let Some((tw, th, a)) = text_alpha(txt, size) {
                if landscape {
                    plan.stamps.push(Stamp { x: (big_u * uf) as i64, y: v_text as i64, w: tw, h: th, a });
                } else {
                    // np.rot90(a, -1): quarter turn clockwise
                    let mut rot = vec![0f32; tw * th];
                    for y in 0..tw {
                        for x in 0..th {
                            rot[y * th + x] = a[(th - 1 - x) * tw + y];
                        }
                    }
                    plan.stamps.push(Stamp { x: v_text as i64, y: (big_u * uf) as i64, w: th, h: tw, a: rot });
                }
            }
        }
    }
    if k == 3 {
        let mut rng = Pcg64::default_rng(seed as u64 + 303);
        let lmax = iw.max(ih) as f64;
        plan.fields.push(smooth_noise_field(cw as usize, ch as usize, lmax * 0.01, &mut rng));
        plan.fields.push(smooth_noise_field(cw as usize, ch as usize, lmax * 0.002, &mut rng));
    }
    Some(plan)
}

/// Marking font (Arial Bold, like GearFilm; Liberation Sans Bold has the same metrics on Linux).
fn edge_font() -> Option<&'static [u8]> {
    static F: std::sync::OnceLock<Option<Vec<u8>>> = std::sync::OnceLock::new();
    F.get_or_init(|| {
        adam_core::platform::find_font(&["arialbd.ttf", "Arial Bold.ttf", "LiberationSans-Bold.ttf", "arial.ttf", "Arial.ttf", "DejaVuSans-Bold.ttf"])
            .and_then(|p| std::fs::read(p).ok())
    })
    .as_deref()
}

/// Greyscale text like PIL's `ImageDraw.text((0, 0), …)` in an image the
/// size of `getbbox` + 2: (width, height, opacity). Outlines hinted like FreeType;
/// the fill is an exact area computation, close to FreeType's rasterizer without
/// being bit-identical (glyph drawing shared with the Text node, `crate::text`).
pub fn text_alpha(txt: &str, size: f32) -> Option<(usize, usize, Vec<f32>)> {
    use crate::text::{coverage, Face, GlyphPen};
    let face = Face::new(edge_font()?, size)?;
    let ascent = face.metrics().0.ceil();
    let mut pen = GlyphPen::new(0.0, ascent);
    face.draw_run(txt, &mut pen, 0.0, true);
    if pen.segs.is_empty() {
        return None;
    }
    let right = pen.segs.iter().map(|s| s[0].max(s[2])).fold(0f32, f32::max).ceil() as usize;
    let bottom = pen.segs.iter().map(|s| s[1].max(s[3])).fold(0f32, f32::max).ceil() as usize;
    let (tw, th) = (right + 2, bottom + 2);
    Some((tw, th, coverage(&pen.segs, tw, th, true)))
}
