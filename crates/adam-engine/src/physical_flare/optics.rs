//! Lens optics for the post effects (post.rs), on the CPU:
//!
//! - the optical transfer function of the aperture (bloom: the image
//!   spectrum times the OTF is the image convolved with the diffraction
//!   point spread function, exactly, for incoherent light);
//! - lens prescriptions and their flare ghosts by paraxial ray transfer
//!   matrices (light reflected by two surfaces, Lee & Eisemann 2013);
//! - anti-reflection coatings by thin-film interference (the ghosts' colour).

use super::camera::Coating;
use super::lens::{LensDesign, LensFormat};
use super::spectral;
use rayon::prelude::*;

/// One surface of a lens prescription, front to back. Lengths in mm.
#[derive(Clone, Copy, Debug)]
pub struct Surface {
    /// Radius of curvature (> 0: centre behind the surface), 0: flat.
    pub radius: f32,
    /// Axial distance to the next surface.
    pub thickness: f32,
    /// Medium after the surface: index at the d line (1: air) and Abbe number.
    pub n_d: f32,
    pub abbe: f32,
    /// Clear semi-aperture.
    pub semi_aperture: f32,
    /// The aperture stop (a flat plane in air).
    pub stop: bool,
}

/// Catalogue glasses (Schott, n_d / V_d). The prescriptions give indices
/// only; each element gets the catalogue glass nearest its index (an
/// assumption: crowns and flints of the same index disperse differently).
const GLASSES: [(f32, f32); 18] = [
    (1.5168, 64.17), // N-BK7
    (1.5225, 59.48), // N-K5
    (1.5294, 51.7),  // N-KF9 (approx.)
    (1.5481, 45.75), // LLF1
    (1.5688, 55.98), // N-BAK4
    (1.5725, 57.55), // N-BAK1
    (1.5996, 39.4),  // N-BAF3 (approx.)
    (1.6034, 38.03), // F5
    (1.6127, 58.63), // N-SK4
    (1.6177, 49.83), // N-SSK8
    (1.6200, 36.37), // F2
    (1.6385, 55.38), // N-SK18
    (1.6541, 39.7),  // N-BAF52 (approx.)
    (1.6584, 50.88), // N-SSK5
    (1.6700, 47.11), // N-BAF10
    (1.6727, 32.25), // N-SF5
    (1.6989, 30.07), // SF15
    (1.7174, 29.62), // N-SF1
];
const GLASSES_HIGH: [(f32, f32); 3] = [
    (1.7130, 53.83), // N-LAK8
    (1.7725, 49.62), // N-LAF34
    (1.8052, 25.36), // N-SF6
];

/// Abbe number of the catalogue glass nearest `n_d`.
pub fn abbe_for(n_d: f32) -> f32 {
    GLASSES.iter().chain(GLASSES_HIGH.iter()).min_by(|a, b| (a.0 - n_d).abs().total_cmp(&(b.0 - n_d).abs())).map_or(0.0, |g| g.1)
}

/// Parse a pbrt lens table (radius, thickness, index, 0 for the stop,
/// clear diameter).
pub fn parse_prescription(text: &str) -> Vec<Surface> {
    text.lines()
        .map(str::trim)
        .filter(|l| !l.is_empty() && !l.starts_with('#'))
        .filter_map(|l| {
            let v: Vec<f32> = l.split_whitespace().filter_map(|t| t.parse().ok()).collect();
            (v.len() >= 4).then(|| {
                let (radius, thickness, n, diameter) = (v[0], v[1], v[2], v[3]);
                let stop = n == 0.0 && radius == 0.0;
                let n_d = if n <= 1.0 { 1.0 } else { n };
                Surface { radius, thickness, n_d, abbe: if n_d > 1.0 { abbe_for(n_d) } else { 0.0 }, semi_aperture: diameter * 0.5, stop }
            })
        })
        .collect()
}

/// Double Gauss f/2, 50 mm (US patent 2,673,491, Tronnier).
pub fn double_gauss() -> Vec<Surface> {
    prescription(LensDesign::DoubleGauss)
}

/// Parse a flaresim `.lens` table: radius (or `stop`), thickness, index,
/// Abbe number (0: the catalogue glass nearest the index), clear diameter
/// (the column is named semi_ap; its values are diameters), coating (the
/// renderer's coating setting is used instead). Flat surfaces between two
/// airs (mechanical planes in the patents) reflect nothing: dropped, their
/// thickness carried by the surface before.
pub fn parse_flaresim(text: &str) -> Vec<Surface> {
    let mut out: Vec<Surface> = Vec::new();
    let mut table = false;
    for l in text.lines().map(str::trim) {
        if l.starts_with("surfaces:") {
            table = true;
            continue;
        }
        if !table || l.is_empty() || l.starts_with('#') {
            continue;
        }
        let t: Vec<&str> = l.split_whitespace().collect();
        if t.len() < 5 {
            continue;
        }
        let stop = t[0].eq_ignore_ascii_case("stop");
        let num = |s: &str| s.parse::<f32>().ok();
        let (Some(radius), Some(thickness), Some(n), Some(abbe), Some(diameter)) = (if stop { Some(0.0) } else { num(t[0]) }, num(t[1]), num(t[2]), num(t[3]), num(t[4])) else { continue };
        let n_d = if n <= 1.0 { 1.0 } else { n };
        let before = out.last().map_or(1.0, |s| s.n_d);
        if !stop && radius == 0.0 && n_d == 1.0 && before == 1.0 {
            if let Some(prev) = out.last_mut() {
                prev.thickness += thickness;
                continue;
            }
        }
        let abbe = if n_d > 1.0 { if abbe > 0.0 { abbe } else { abbe_for(n_d) } } else { 0.0 };
        out.push(Surface { radius, thickness, n_d, abbe, semi_aperture: diameter * 0.5, stop });
    }
    out
}

pub fn prescription(lens: LensDesign) -> Vec<Surface> {
    let e = lens.entry();
    match e.format {
        LensFormat::Pbrt => parse_prescription(e.prescription),
        LensFormat::Flaresim => parse_flaresim(e.prescription),
    }
}

// ------------------------------------------------------------- paraxial

/// 2x2 ray transfer matrix acting on (height, angle).
#[derive(Clone, Copy, Debug, PartialEq)]
struct M2([[f64; 2]; 2]);

impl M2 {
    const I: M2 = M2([[1.0, 0.0], [0.0, 1.0]]);
    fn then(self, next: M2) -> M2 {
        let (a, b) = (next.0, self.0);
        M2([
            [a[0][0] * b[0][0] + a[0][1] * b[1][0], a[0][0] * b[0][1] + a[0][1] * b[1][1]],
            [a[1][0] * b[0][0] + a[1][1] * b[1][0], a[1][0] * b[0][1] + a[1][1] * b[1][1]],
        ])
    }
    fn translate(d: f64) -> M2 {
        M2([[1.0, d], [0.0, 1.0]])
    }
    /// Refraction from n1 into n2 at a surface of radius r (0: flat).
    fn refract(r: f64, n1: f64, n2: f64) -> M2 {
        let p = if r == 0.0 { 0.0 } else { -(n2 - n1) / (n2 * r) };
        M2([[1.0, 0.0], [p, n1 / n2]])
    }
    /// Reflection at a surface of radius r (unfolded: the path goes on).
    fn reflect(r: f64) -> M2 {
        M2([[1.0, 0.0], [if r == 0.0 { 0.0 } else { 2.0 / r }, 1.0]])
    }
}

fn index(s: &[Surface], k: isize, lambda: f32) -> f64 {
    if k < 0 {
        return 1.0;
    }
    let sf = &s[k as usize];
    spectral::glass_index(sf.n_d, sf.abbe, lambda) as f64
}

/// A flare ghost: geometry on the sensor for a source at y (from the
/// optical centre), relative to the lens's focal length.
#[derive(Clone, Copy, Debug)]
pub struct GhostPath {
    /// The two reflecting surfaces (front one first).
    pub surfaces: (usize, usize),
    /// Centre of the ghost = m * source position.
    pub m: f32,
    /// Radius of the aperture image, in focal lengths.
    pub radius: f32,
    /// Share of the entrance pupil whose light makes it (the stop clips
    /// the reflected bundle).
    pub pupil_share: f32,
    /// The aperture image is upside down.
    pub inverted: bool,
}

/// Paraxial ghosts of every pair of reflecting surfaces at `f_number`.
pub fn ghost_paths(lens: &[Surface], f_number: f32, lambda: f32) -> Vec<GhostPath> {
    let n = lens.len();
    let idx = |k: isize| index(lens, k, lambda);
    // Main path to the last surface, then the back focal distance.
    let mut m = M2::I;
    let mut stop_c = 1.0;
    for k in 0..n {
        m = m.then(M2::refract(lens[k].radius as f64, idx(k as isize - 1), idx(k as isize)));
        if lens[k].stop {
            stop_c = m.0[0][0];
        }
        if k + 1 < n {
            m = m.then(M2::translate(lens[k].thickness as f64));
        }
    }
    let efl = -1.0 / m.0[1][0];
    let bfd = -m.0[0][0] / m.0[1][0];
    let main = m.then(M2::translate(bfd));
    // Entrance pupil and stop radius for the f-number (the stop opens at
    // most to its clear aperture).
    let stop_semi = lens.iter().find(|s| s.stop).map_or(f32::MAX, |s| s.semi_aperture) as f64;
    let h_ep = (efl / (2.0 * f_number as f64)).min(stop_semi / stop_c.abs().max(1e-9));
    let r_stop = h_ep * stop_c.abs();
    let mut out = Vec::new();
    for i in 0..n {
        for j in i + 1..n {
            if lens[i].stop || lens[j].stop {
                continue;
            }
            let mut m = M2::I;
            let mut stop_heights: Vec<f64> = Vec::new();
            // Forward to j.
            for k in 0..j {
                m = m.then(M2::refract(lens[k].radius as f64, idx(k as isize - 1), idx(k as isize)));
                if lens[k].stop {
                    stop_heights.push(m.0[0][0]);
                }
                m = m.then(M2::translate(lens[k].thickness as f64));
            }
            // Reflected at j, back to i (surfaces crossed backwards: radius
            // and indices mirrored).
            m = m.then(M2::reflect(lens[j].radius as f64));
            m = m.then(M2::translate(lens[j - 1].thickness as f64));
            for k in (i + 1..j).rev() {
                m = m.then(M2::refract(-lens[k].radius as f64, idx(k as isize), idx(k as isize - 1)));
                if lens[k].stop {
                    stop_heights.push(m.0[0][0]);
                }
                m = m.then(M2::translate(lens[k - 1].thickness as f64));
            }
            // Reflected at i, forward to the sensor.
            m = m.then(M2::reflect(-lens[i].radius as f64));
            m = m.then(M2::translate(lens[i].thickness as f64));
            for k in i + 1..n {
                m = m.then(M2::refract(lens[k].radius as f64, idx(k as isize - 1), idx(k as isize)));
                if lens[k].stop {
                    stop_heights.push(m.0[0][0]);
                }
                if k + 1 < n {
                    m = m.then(M2::translate(lens[k].thickness as f64));
                }
            }
            m = m.then(M2::translate(bfd));
            // The stop clips the bundle at each crossing.
            let mut h = h_ep;
            let mut first_c = 1.0;
            for (k, c) in stop_heights.iter().enumerate() {
                if k == 0 {
                    first_c = *c;
                }
                h = h.min(r_stop / c.abs().max(1e-12));
            }
            let a = m.0[0][0];
            out.push(GhostPath {
                surfaces: (i, j),
                m: (m.0[0][1] / main.0[0][1]) as f32,
                radius: (a.abs() * h / efl) as f32,
                pupil_share: ((h / h_ep).powi(2)).min(1.0) as f32,
                inverted: a * first_c < 0.0,
            });
        }
    }
    out
}

/// A prescription laid out for tracing, scaled to a focal length: surface
/// vertices along the axis (front vertex at 0, +z towards the sensor), the
/// sensor at the paraxial focus for infinity, the entrance pupil and the
/// stop opening for an f-number. Paraxial, at the d line.
#[derive(Clone, Debug)]
pub struct LensSystem {
    pub surfaces: Vec<Surface>,
    pub z: Vec<f32>,
    pub z_sensor: f32,
    /// Entrance pupil: axial position and radius.
    pub z_pupil: f32,
    pub pupil_radius: f32,
    /// Radius of the stop opening.
    pub stop_radius: f32,
    pub stop_index: usize,
    pub focal_length: f32,
}

pub fn lens_system(design: LensDesign, focal_mm: f32, f_number: f32) -> LensSystem {
    let mut lens = prescription(design);
    let k = focal_mm / focal_length(&lens);
    for s in lens.iter_mut() {
        s.radius *= k;
        s.thickness *= k;
        s.semi_aperture *= k;
    }
    let n = lens.len();
    let idx = |k: isize| index(&lens, k, spectral::LAMBDA_D);
    let mut z = Vec::with_capacity(n);
    let mut acc = 0.0f32;
    for s in &lens {
        z.push(acc);
        acc += s.thickness;
    }
    // Main path: back focal distance, height at the stop per entrance height.
    let mut m = M2::I;
    let mut stop_c = 1.0;
    for k in 0..n {
        m = m.then(M2::refract(lens[k].radius as f64, idx(k as isize - 1), idx(k as isize)));
        if lens[k].stop {
            stop_c = m.0[0][0];
        }
        if k + 1 < n {
            m = m.then(M2::translate(lens[k].thickness as f64));
        }
    }
    let efl = -1.0 / m.0[1][0];
    let bfd = -m.0[0][0] / m.0[1][0];
    let stop_index = lens.iter().position(|s| s.stop).unwrap_or(0);
    // Entrance pupil: the stop seen through the elements before it (a ray
    // from the stop centre traced backwards, unfolded).
    let mut b = M2::I;
    for k in (0..stop_index).rev() {
        b = b.then(M2::translate(lens[k].thickness as f64));
        b = b.then(M2::refract(-lens[k].radius as f64, idx(k as isize), idx(k as isize - 1)));
    }
    // Start (y = 0, u = 1): y = b01, u = b11 after the front surface.
    let z_pupil = if b.0[1][1].abs() > 1e-12 { (b.0[0][1] / b.0[1][1]) as f32 } else { 0.0 };
    let stop_semi = lens[stop_index].semi_aperture as f64;
    let h_ep = (efl / (2.0 * f_number.max(0.5) as f64)).min(stop_semi / stop_c.abs().max(1e-9));
    LensSystem {
        z_sensor: z[n - 1] + bfd as f32,
        z_pupil,
        pupil_radius: h_ep as f32,
        stop_radius: (h_ep * stop_c.abs()) as f32,
        stop_index,
        focal_length: efl as f32,
        surfaces: lens,
        z,
    }
}

/// Effective focal length of a prescription (mm, at the d line).
pub fn focal_length(lens: &[Surface]) -> f32 {
    let mut m = M2::I;
    for k in 0..lens.len() {
        m = m.then(M2::refract(lens[k].radius as f64, index(lens, k as isize - 1, spectral::LAMBDA_D), index(lens, k as isize, spectral::LAMBDA_D)));
        if k + 1 < lens.len() {
            m = m.then(M2::translate(lens[k].thickness as f64));
        }
    }
    (-1.0 / m.0[1][0]) as f32
}

// ------------------------------------------------------------- coatings

#[derive(Clone, Copy)]
struct C(f64, f64);
impl C {
    fn mul(self, o: C) -> C {
        C(self.0 * o.0 - self.1 * o.1, self.0 * o.1 + self.1 * o.0)
    }
    fn add(self, o: C) -> C {
        C(self.0 + o.0, self.1 + o.1)
    }
    fn sub(self, o: C) -> C {
        C(self.0 - o.0, self.1 - o.1)
    }
    fn norm2(self) -> f64 {
        self.0 * self.0 + self.1 * self.1
    }
}

/// Layers (index, physical thickness nm) of a coating, air side first.
pub fn coating_layers(coating: Coating) -> Vec<(f64, f64)> {
    let q = |n: f64, l0: f64| (n, l0 / (4.0 * n));
    match coating {
        Coating::Uncoated => vec![],
        // Quarter wave of MgF2 at 550 nm.
        Coating::SingleLayer => vec![q(1.38, 550.0)],
        // Quarter-half-quarter broadband AR: MgF2 / ZrO2 / Al2O3 at 510 nm.
        Coating::MultiLayer => {
            let (n2, d2) = q(2.05, 510.0);
            vec![q(1.38, 510.0), (n2, 2.0 * d2), q(1.62, 510.0)]
        }
    }
}

/// Reflectance at normal incidence of a glass surface (index `n_glass`)
/// in air with `coating`, at `lambda` nm (characteristic matrix method).
pub fn coated_reflectance(coating: Coating, n_glass: f32, lambda: f32) -> f32 {
    let mut m = [[C(1.0, 0.0), C(0.0, 0.0)], [C(0.0, 0.0), C(1.0, 0.0)]];
    for (n, d) in coating_layers(coating) {
        let delta = 2.0 * std::f64::consts::PI * n * d / lambda as f64;
        let (s, c) = delta.sin_cos();
        let l = [[C(c, 0.0), C(0.0, s / n)], [C(0.0, s * n), C(c, 0.0)]];
        m = [
            [m[0][0].mul(l[0][0]).add(m[0][1].mul(l[1][0])), m[0][0].mul(l[0][1]).add(m[0][1].mul(l[1][1]))],
            [m[1][0].mul(l[0][0]).add(m[1][1].mul(l[1][0])), m[1][0].mul(l[0][1]).add(m[1][1].mul(l[1][1]))],
        ];
    }
    let ns = C(n_glass as f64, 0.0);
    let b = m[0][0].add(m[0][1].mul(ns));
    let c = m[1][0].add(m[1][1].mul(ns));
    let r_num = b.sub(c);
    let r_den = b.add(c);
    (r_num.norm2() / r_den.norm2()) as f32
}

/// Reflectance of surface k of `lens` at `lambda`: coated where it meets
/// air, bare Fresnel where two glasses are cemented.
pub fn surface_reflectance(lens: &[Surface], k: usize, coating: Coating, lambda: f32) -> f32 {
    let n1 = index(lens, k as isize - 1, lambda) as f32;
    let n2 = index(lens, k as isize, lambda) as f32;
    if n1 > 1.0 && n2 > 1.0 {
        return ((n1 - n2) / (n1 + n2)).powi(2);
    }
    coated_reflectance(coating, n1.max(n2), lambda)
}

// ------------------------------------------------------------- aperture OTF

/// Corners of the aperture polygon (circumradius 1), `blades` >= 3.
pub fn aperture_polygon(blades: u32, rotation: f32) -> Vec<[f64; 2]> {
    (0..blades)
        .map(|i| {
            let a = rotation as f64 + std::f64::consts::TAU * i as f64 / blades as f64;
            [a.cos(), a.sin()]
        })
        .collect()
}

fn polygon_area(p: &[[f64; 2]]) -> f64 {
    let mut a = 0.0;
    for i in 0..p.len() {
        let (u, v) = (p[i], p[(i + 1) % p.len()]);
        a += u[0] * v[1] - v[0] * u[1];
    }
    0.5 * a.abs()
}

/// Convex polygon `subject` clipped by convex polygon `clip` (both CCW).
fn clip_convex(subject: &[[f64; 2]], clip: &[[f64; 2]]) -> Vec<[f64; 2]> {
    let mut out = subject.to_vec();
    for i in 0..clip.len() {
        if out.is_empty() {
            break;
        }
        let (a, b) = (clip[i], clip[(i + 1) % clip.len()]);
        let inside = |p: [f64; 2]| (b[0] - a[0]) * (p[1] - a[1]) - (b[1] - a[1]) * (p[0] - a[0]) >= 0.0;
        let input = std::mem::take(&mut out);
        for k in 0..input.len() {
            let (p, q) = (input[k], input[(k + 1) % input.len()]);
            let (ip, iq) = (inside(p), inside(q));
            if ip {
                out.push(p);
            }
            if ip != iq {
                // Intersection of pq with the line ab.
                let d = [q[0] - p[0], q[1] - p[1]];
                let e = [b[0] - a[0], b[1] - a[1]];
                let den = d[0] * e[1] - d[1] * e[0];
                if den.abs() > 1e-15 {
                    let t = ((a[0] - p[0]) * e[1] - (a[1] - p[1]) * e[0]) / den;
                    out.push([p[0] + t * d[0], p[1] + t * d[1]]);
                }
            }
        }
    }
    out
}

/// Optical transfer function of an aperture: the pupil's normalised
/// autocorrelation, here its overlap with itself shifted by `q` (in
/// aperture radii).
#[derive(Clone)]
pub enum Otf {
    Disc,
    /// Polar table over |q| in [0, 2] and the angle.
    Polygon { radial: usize, angular: usize, table: Vec<f32> },
}

impl Otf {
    pub const RADIAL: usize = 512;
    pub const ANGULAR: usize = 720;

    pub fn new(blades: u32, rotation_deg: f32) -> Otf {
        if blades < 3 {
            return Otf::Disc;
        }
        let poly = aperture_polygon(blades, rotation_deg.to_radians());
        let area = polygon_area(&poly);
        let (nr, na) = (Self::RADIAL, Self::ANGULAR);
        let table: Vec<f32> = (0..na * (nr + 1))
            .into_par_iter()
            .map(|i| {
                let (ia, ir) = (i / (nr + 1), i % (nr + 1));
                let r = 2.0 * ir as f64 / nr as f64;
                let a = std::f64::consts::TAU * ia as f64 / na as f64;
                let q = [r * a.cos(), r * a.sin()];
                let shifted: Vec<[f64; 2]> = poly.iter().map(|p| [p[0] + q[0], p[1] + q[1]]).collect();
                (polygon_area(&clip_convex(&shifted, &poly)) / area) as f32
            })
            .collect();
        Otf::Polygon { radial: nr, angular: na, table }
    }

    pub fn eval(&self, qx: f32, qy: f32) -> f32 {
        let d = (qx * qx + qy * qy).sqrt();
        if d >= 2.0 {
            return 0.0;
        }
        match self {
            Otf::Disc => {
                let h = 0.5 * d;
                (2.0 * h.acos() - d * (1.0 - h * h).max(0.0).sqrt()) / std::f32::consts::PI
            }
            Otf::Polygon { radial, angular, table } => {
                let fr = d / 2.0 * *radial as f32;
                let mut a = qy.atan2(qx) / std::f32::consts::TAU;
                if a < 0.0 {
                    a += 1.0;
                }
                let fa = a * *angular as f32;
                let (ir, ia) = (fr.floor() as usize, fa.floor() as usize);
                let (tr, ta) = (fr - ir as f32, fa - ia as f32);
                let at = |ia: usize, ir: usize| table[(ia % angular) * (radial + 1) + ir.min(*radial)];
                let v0 = at(ia, ir) * (1.0 - tr) + at(ia, ir + 1) * tr;
                let v1 = at(ia + 1, ir) * (1.0 - tr) + at(ia + 1, ir + 1) * tr;
                v0 * (1.0 - ta) + v1 * ta
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn library() {
        for (d, f) in [(LensDesign::DoubleGauss, 50.0), (LensDesign::WideAngle, 22.0), (LensDesign::Telephoto, 250.0), (LensDesign::Fisheye, 10.0)] {
            let efl = focal_length(&prescription(d));
            assert!((efl / f - 1.0).abs() < 0.08, "{d:?}: {efl}");
            let s = lens_system(d, 35.0, 8.0);
            assert!((s.focal_length - 35.0).abs() < 1e-2, "{d:?} scaled");
            assert!(s.z_sensor > *s.z.last().unwrap(), "{d:?}: sensor behind the lens");
            assert!(s.pupil_radius > 0.0 && s.stop_radius > 0.0, "{d:?}: pupil");
        }
    }

    /// Every real lens: its focal length (the file's `focal_length:`) and
    /// its widest aperture (the stop opening seen from the front, against
    /// the f-number in its name) come out of the parsed prescription, and
    /// it fits the flare tracer.
    #[test]
    fn real_lenses() {
        for d in LensDesign::all().filter(|d| d.entry().format == LensFormat::Flaresim) {
            let e = d.entry();
            let lens = prescription(d);
            assert!(lens.len() <= crate::physical_flare::setup::FLARE_MAX_SURFACES, "{}: {} surfaces", e.label, lens.len());
            assert_eq!(lens.iter().filter(|s| s.stop).count(), 1, "{}: one stop", e.label);
            let header: f32 = e.prescription.lines().find_map(|l| l.trim().strip_prefix("focal_length:")).and_then(|v| v.trim().parse().ok()).unwrap();
            let efl = focal_length(&lens);
            assert!((efl / header - 1.0).abs() < 0.03, "{}: focal length {efl} vs {header}", e.label);
            let named: f32 = e.label.split("f/").nth(1).map(|s| s.chars().take_while(|c| c.is_ascii_digit() || *c == '.').collect::<String>()).and_then(|s| s.parse().ok()).unwrap();
            let s = lens_system(d, efl, 0.1);
            let widest = s.focal_length / (2.0 * s.pupil_radius);
            assert!((widest / named - 1.0).abs() < 0.12, "{}: widest f/{widest:.2} vs f/{named}", e.label);
            assert!(s.z_sensor > *s.z.last().unwrap(), "{}: sensor behind the lens", e.label);
        }
    }

    #[test]
    fn double_gauss_is_50mm() {
        let f = focal_length(&double_gauss());
        assert!((f - 50.0).abs() < 2.5, "{f}");
    }

    #[test]
    fn coatings() {
        let bare = coated_reflectance(Coating::Uncoated, 1.5, 550.0);
        assert!((bare - 0.04).abs() < 1e-3, "{bare}");
        let single = coated_reflectance(Coating::SingleLayer, 1.5, 550.0);
        assert!(single > 0.01 && single < 0.016, "{single}");
        let multi = coated_reflectance(Coating::MultiLayer, 1.6, 550.0);
        assert!(multi < 0.005, "{multi}");
        // A quarter-wave coat reflects more at the ends of the spectrum.
        assert!(coated_reflectance(Coating::SingleLayer, 1.5, 420.0) > single);
    }

    #[test]
    fn otf() {
        let disc = Otf::Disc;
        assert!((disc.eval(0.0, 0.0) - 1.0).abs() < 1e-5 && disc.eval(2.0, 0.0) == 0.0);
        let hex = Otf::new(6, 0.0);
        assert!((hex.eval(0.0, 0.0) - 1.0).abs() < 1e-4);
        // Shifted by its inradius along a flat side's normal: half overlap... at least decreasing.
        assert!(hex.eval(0.5, 0.0) < hex.eval(0.2, 0.0) && hex.eval(1.0, 0.3) > 0.0);
    }

    #[test]
    fn ghosts() {
        let g = ghost_paths(&double_gauss(), 2.0, spectral::LAMBDA_D);
        assert_eq!(g.len(), 45);
        assert!(g.iter().all(|g| g.m.is_finite() && g.radius.is_finite() && g.pupil_share >= 0.0 && g.pupil_share <= 1.0));
    }
}

