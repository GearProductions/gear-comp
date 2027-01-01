//! GearFilm colour spaces (`colorspace.py`): linear RGB working space with
//! Rec.2020 primaries and D50 white, OkLab, gamut compression; plus the conversion
//! ACEScg (Gear Comp's working space) ↔ GearFilm working space.

pub type M3 = [[f64; 3]; 3];

pub fn mul(a: &M3, b: &M3) -> M3 {
    let mut r = [[0.0; 3]; 3];
    for i in 0..3 {
        for j in 0..3 {
            r[i][j] = (0..3).map(|k| a[i][k] * b[k][j]).sum();
        }
    }
    r
}

pub fn inv(m: &M3) -> M3 {
    let [[a, b, c], [d, e, f], [g, h, i]] = *m;
    let det = a * (e * i - f * h) - b * (d * i - f * g) + c * (d * h - e * g);
    [
        [(e * i - f * h) / det, (c * h - b * i) / det, (b * f - c * e) / det],
        [(f * g - d * i) / det, (a * i - c * g) / det, (c * d - a * f) / det],
        [(d * h - e * g) / det, (b * g - a * h) / det, (a * e - b * d) / det],
    ]
}

pub fn apply(m: &M3, v: [f64; 3]) -> [f64; 3] {
    [0, 1, 2].map(|i| m[i][0] * v[0] + m[i][1] * v[1] + m[i][2] * v[2])
}

/// Like GearFilm's `apply_matrix` on float32 data: float32 matrix, float32 sum.
pub fn apply_f32(m: &[[f32; 3]; 3], v: [f32; 3]) -> [f32; 3] {
    [0, 1, 2].map(|i| m[i][0] * v[0] + m[i][1] * v[1] + m[i][2] * v[2])
}

pub fn to_f32(m: &M3) -> [[f32; 3]; 3] {
    m.map(|r| r.map(|v| v as f32))
}

const D50: [f64; 3] = [0.9642, 1.0, 0.8249];
const D65: [f64; 3] = [0.95047, 1.0, 1.08883];
const BRADFORD: M3 = [[0.8951, 0.2664, -0.1614], [-0.7502, 1.7135, 0.0367], [0.0389, -0.0685, 1.0296]];

/// Bradford chromatic adaptation (like GearFilm's `adaptation`).
pub fn adaptation(src: [f64; 3], dst: [f64; 3]) -> M3 {
    let s = apply(&BRADFORD, src);
    let d = apply(&BRADFORD, dst);
    let diag = [[d[0] / s[0], 0.0, 0.0], [0.0, d[1] / s[1], 0.0], [0.0, 0.0, d[2] / s[2]]];
    mul(&inv(&BRADFORD), &mul(&diag, &BRADFORD))
}

fn xyz(x: f64, y: f64) -> [f64; 3] {
    [x / y, 1.0, (1.0 - x - y) / y]
}

/// Linear RGB → XYZ from the xy primaries and the white (like `rgb_to_xyz_matrix`).
pub fn rgb_to_xyz(prim: [(f64, f64); 3], white: (f64, f64)) -> M3 {
    let cols = prim.map(|(x, y)| xyz(x, y));
    let p: M3 = [[cols[0][0], cols[1][0], cols[2][0]], [cols[0][1], cols[1][1], cols[2][1]], [cols[0][2], cols[1][2], cols[2][2]]];
    let s = apply(&inv(&p), xyz(white.0, white.1));
    [0, 1, 2].map(|i| [p[i][0] * s[0], p[i][1] * s[1], p[i][2] * s[2]])
}

pub struct Spaces {
    pub work_to_xyz50: M3,
    /// Working-space luminance Y, normalized (sum 1): `_LUMA` / `_LUMA_W`.
    pub luma: [f32; 3],
    pub work_to_lms: [[f32; 3]; 3],
    pub lms_to_work: [[f32; 3]; 3],
    pub m2: [[f32; 3]; 3],
    pub m2_inv: [[f32; 3]; 3],
    /// ACEScg → GearFilm working space, and back.
    pub acescg_to_work: M3,
    pub work_to_acescg: M3,
}

pub fn spaces() -> &'static Spaces {
    static S: std::sync::OnceLock<Spaces> = std::sync::OnceLock::new();
    S.get_or_init(|| {
        let rec2020 = rgb_to_xyz([(0.708, 0.292), (0.170, 0.797), (0.131, 0.046)], (0.3127, 0.3290));
        let work_to_xyz50 = mul(&adaptation(D65, D50), &rec2020);
        let xyz50_to_work = inv(&work_to_xyz50);
        let wl = work_to_xyz50[1];
        let s: f64 = wl.iter().sum();
        let luma = [(wl[0] / s) as f32, (wl[1] / s) as f32, (wl[2] / s) as f32];
        let m1: M3 = [[0.8189330101, 0.3618667424, -0.1288597137], [0.0329845436, 0.9293118715, 0.0361456387], [0.0482003018, 0.2643662691, 0.6338517070]];
        let m2: M3 = [[0.2104542553, 0.7936177850, -0.0040720468], [1.9779984951, -2.4285922050, 0.4505937099], [0.0259040371, 0.7827717662, -0.8086757660]];
        let work_to_lms = mul(&m1, &mul(&adaptation(D50, D65), &work_to_xyz50));
        // ACEScg: AP1 primaries, ACES white (≈ D60)
        let ap1 = rgb_to_xyz([(0.713, 0.293), (0.165, 0.830), (0.128, 0.044)], (0.32168, 0.33767));
        let aces_white = xyz(0.32168, 0.33767);
        let acescg_to_work = mul(&xyz50_to_work, &mul(&adaptation(aces_white, D50), &ap1));
        Spaces {
            work_to_xyz50,
            luma,
            work_to_lms: to_f32(&work_to_lms),
            lms_to_work: to_f32(&inv(&work_to_lms)),
            m2: to_f32(&m2),
            m2_inv: to_f32(&inv(&m2)),
            work_to_acescg: inv(&acescg_to_work),
            acescg_to_work,
        }
    })
}

/// `work_to_oklab` (float32).
pub fn work_to_oklab(w: [f32; 3]) -> [f32; 3] {
    let s = spaces();
    let lms = apply_f32(&s.work_to_lms, w.map(|v| v.max(0.0)));
    apply_f32(&s.m2, lms.map(f32::cbrt))
}

/// `oklab_to_work` (float32).
pub fn oklab_to_work(lab: [f32; 3]) -> [f32; 3] {
    let s = spaces();
    let lms = apply_f32(&s.m2_inv, lab).map(|v| v * v * v);
    apply_f32(&s.lms_to_work, lms)
}

/// `gamut_compress`: desaturates negative values towards grey instead of clipping them.
pub fn gamut_compress(v: [f32; 3]) -> [f32; 3] {
    let lum = (v[0] + v[1] + v[2]) / 3.0;
    let mn = v[0].min(v[1]).min(v[2]);
    if mn >= 0.0 {
        return v;
    }
    let lp = lum.max(1e-6);
    let t = lp / (lp - mn).max(1e-6);
    v.map(|x| lp + (x - lp) * t)
}
