//! Display-referred chain: GearFilm receives the image already rendered for the display.
//! Here: ACEScg → viewer display view (OCIO, e.g. ACES 2.0 SDR) → display linear
//! RGB → GearFilm working space ("rendered image" mode), then on the way back the exact
//! inverse, so that the viewer and Write show exactly the print.

use super::color;
use super::film::{neutral_inv, MID};

pub const LUT_N: usize = 97;
/// log2 shaping of the ACEScg input of the forward table (±12 EV around middle grey).
pub const LOG_LO: f32 = -14.473_931; // log2(0.18) − 12
pub const LOG_HI: f32 = 9.526_069; // log2(0.18) + 12
/// Inverse table: display linear RGB (working space) over [0, INV_HI], 4th root
/// (nodes packed in the blacks, where the inverse view is steepest).
pub const INV_HI: f32 = 2.0;

/// Transfer function and display primaries of an OCIO view.
struct DisplayKind {
    srgb: bool,
    gamma: f32,
    p3: bool,
}

fn display_kind(display: &str) -> Option<DisplayKind> {
    let d = display.to_lowercase();
    if d.contains("2100") || d.contains("hdr") || d.contains("pq") || d.contains("hlg") {
        return None;
    }
    let p3 = d.contains("p3");
    let srgb = d.contains("srgb") || d.contains("display p3");
    let gamma = if d.contains("p3-d65") && !d.contains("display p3") { 2.6 } else { 2.4 };
    Some(DisplayKind { srgb, gamma, p3 })
}

impl DisplayKind {
    fn decode(&self, v: f32) -> f32 {
        let v = v.clamp(0.0, 1.0);
        if self.srgb {
            if v <= 0.04045 {
                v / 12.92
            } else {
                ((v + 0.055) / 1.055).powf(2.4)
            }
        } else {
            v.powf(self.gamma)
        }
    }

    fn encode(&self, v: f32) -> f32 {
        let v = v.clamp(0.0, 1.0);
        if self.srgb {
            if v <= 0.003_130_8 {
                v * 12.92
            } else {
                1.055 * v.powf(1.0 / 2.4) - 0.055
            }
        } else {
            v.powf(1.0 / self.gamma)
        }
    }

    /// Display linear RGB → GearFilm working space.
    fn to_work(&self) -> color::M3 {
        let prim = if self.p3 { [(0.680, 0.320), (0.265, 0.690), (0.150, 0.060)] } else { [(0.64, 0.33), (0.30, 0.60), (0.15, 0.06)] };
        let disp = color::rgb_to_xyz(prim, (0.3127, 0.3290));
        let d65 = [0.3127 / 0.3290, 1.0, (1.0 - 0.3127 - 0.3290) / 0.3290];
        let d50 = [0.9642, 1.0, 0.8249];
        color::mul(&color::inv(&color::spaces().work_to_xyz50), &color::mul(&color::adaptation(d65, d50), &disp))
    }
}

/// Forward (ACEScg → working, 65³ × 3) and inverse (working → ACEScg) tables, laid out [r][g][b][c].
pub struct DisplayLuts {
    pub fwd: Vec<f32>,
    pub inv: Vec<f32>,
}

fn node_log(i: usize) -> f32 {
    (LOG_LO + (LOG_HI - LOG_LO) * i as f32 / (LUT_N - 1) as f32).exp2()
}

fn node_inv(i: usize) -> f32 {
    let u = i as f32 / (LUT_N - 1) as f32;
    u * u * u * u * INV_HI
}

/// `build` kept on disk (`%LOCALAPPDATA%\GearComp\cache`): the first Digital Film of
/// each session reloads the tables instead of recomputing them (~1 s). Key: content of the
/// OCIO config, display, view and table grids; a damaged file is recomputed.
pub fn build_cached(config: &str, display: &str, view: &str) -> anyhow::Result<DisplayLuts> {
    let n3 = LUT_N * LUT_N * LUT_N * 3;
    let mut h = blake3::Hasher::new();
    h.update(b"adam-dfilm-display-v1");
    h.update(&std::fs::read(config).unwrap_or_default());
    for s in [config, display, view] {
        h.update(s.as_bytes());
        h.update(&[0]);
    }
    for v in [LUT_N as f32, LOG_LO, LOG_HI, INV_HI] {
        h.update(&v.to_le_bytes());
    }
    let dir = adam_core::platform::data_dir().join("cache");
    let file = dir.join(format!("dfilm_display_{}.bin", &h.finalize().to_hex()[..32]));
    if let Ok(bytes) = std::fs::read(&file) {
        if bytes.len() == n3 * 2 * 4 {
            let v: Vec<f32> = bytes.chunks_exact(4).map(|c| f32::from_le_bytes([c[0], c[1], c[2], c[3]])).collect();
            let inv = v[n3..].to_vec();
            let mut fwd = v;
            fwd.truncate(n3);
            return Ok(DisplayLuts { fwd, inv });
        }
    }
    let l = build(config, display, view)?;
    let mut bytes = Vec::with_capacity(n3 * 2 * 4);
    for v in l.fwd.iter().chain(&l.inv) {
        bytes.extend_from_slice(&v.to_le_bytes());
    }
    let _ = std::fs::create_dir_all(&dir);
    let tmp = file.with_extension(format!("tmp{}", std::process::id()));
    if std::fs::write(&tmp, &bytes).is_ok() && std::fs::rename(&tmp, &file).is_err() {
        let _ = std::fs::remove_file(&tmp);
    }
    Ok(l)
}

pub fn build(config: &str, display: &str, view: &str) -> anyhow::Result<DisplayLuts> {
    let dk = display_kind(display).ok_or_else(|| anyhow::anyhow!("HDR display not supported by Digital Film: {display}"))?;
    let n = LUT_N;
    let to_work = color::to_f32(&dk.to_work());
    let from_work = color::to_f32(&color::inv(&dk.to_work()));
    // forward: log2 grid in ACEScg → display codes → linear → working
    let mut px = vec![0f32; n * n * n * 4];
    for r in 0..n {
        for g in 0..n {
            for b in 0..n {
                let i = ((r * n + g) * n + b) * 4;
                px[i..i + 4].copy_from_slice(&[node_log(r), node_log(g), node_log(b), 1.0]);
            }
        }
    }
    adam_ocio::transform_display(config, display, view, false, &mut px)?;
    let fwd: Vec<f32> = px
        .chunks_exact(4)
        .flat_map(|p| {
            let lin = [dk.decode(p[0]), dk.decode(p[1]), dk.decode(p[2])];
            color::apply_f32(&to_work, lin)
        })
        .collect();
    // inverse: grid in working (display linear) → display codes → OCIO inverse
    let mut px = vec![0f32; n * n * n * 4];
    for r in 0..n {
        for g in 0..n {
            for b in 0..n {
                let i = ((r * n + g) * n + b) * 4;
                let lin = color::apply_f32(&from_work, [node_inv(r), node_inv(g), node_inv(b)]);
                px[i..i + 4].copy_from_slice(&[dk.encode(lin[0]), dk.encode(lin[1]), dk.encode(lin[2]), 1.0]);
            }
        }
    }
    adam_ocio::transform_display(config, display, view, true, &mut px)?;
    let inv: Vec<f32> = px.chunks_exact(4).flat_map(|p| [p[0], p[1], p[2]]).collect();
    Ok(DisplayLuts { fwd, inv })
}

/// GearFilm's `_NEUTRAL_E_LUT`: exposure of the neutral render for a displayed value
/// (4096 nodes, square-root shaping over [0, 1]).
pub fn neutral_e_lut() -> &'static Vec<f32> {
    static L: std::sync::OnceLock<Vec<f32>> = std::sync::OnceLock::new();
    L.get_or_init(|| {
        let inv = neutral_inv();
        (0..4096)
            .map(|i| {
                let v = (i as f64 / 4095.0).powi(2);
                (MID as f64 * 10f64.powf(inv.at(v) as f64)) as f32
            })
            .collect()
    })
}

/// 3D table on the CPU (same conventions as the kernel): `u` already shaped into [0, 1].
pub fn lut3d(lut: &[f32], u: [f32; 3]) -> [f32; 3] {
    let n = LUT_N;
    // cell index at most n - 2, the fraction reaching 1 on the last sample (`n - 1.000001`
    // rounds to n - 1 in f32, which read one sample past the table at u = 1)
    let s = u.map(|x| (x * (n - 1) as f32).clamp(0.0, (n - 1) as f32));
    let i = s.map(|x| (x as usize).min(n - 2));
    let f = [s[0] - i[0] as f32, s[1] - i[1] as f32, s[2] - i[2] as f32];
    let at = |r: usize, g: usize, b: usize, c: usize| lut[((r * n + g) * n + b) * 3 + c];
    [0, 1, 2].map(|c| {
        let c00 = at(i[0], i[1], i[2], c) * (1.0 - f[0]) + at(i[0] + 1, i[1], i[2], c) * f[0];
        let c10 = at(i[0], i[1] + 1, i[2], c) * (1.0 - f[0]) + at(i[0] + 1, i[1] + 1, i[2], c) * f[0];
        let c01 = at(i[0], i[1], i[2] + 1, c) * (1.0 - f[0]) + at(i[0] + 1, i[1], i[2] + 1, c) * f[0];
        let c11 = at(i[0], i[1] + 1, i[2] + 1, c) * (1.0 - f[0]) + at(i[0] + 1, i[1] + 1, i[2] + 1, c) * f[0];
        let c0 = c00 * (1.0 - f[1]) + c10 * f[1];
        let c1 = c01 * (1.0 - f[1]) + c11 * f[1];
        c0 * (1.0 - f[2]) + c1 * f[2]
    })
}

pub fn shape_log(x: f32) -> f32 {
    ((x.max(LOG_LO.exp2()).log2() - LOG_LO) / (LOG_HI - LOG_LO)).clamp(0.0, 1.0)
}

pub fn shape_inv(x: f32) -> f32 {
    (x.clamp(0.0, INV_HI) / INV_HI).sqrt().sqrt()
}

/// ACEScg → working (display linear) on the CPU.
pub fn to_work(l: &DisplayLuts, c: [f32; 3]) -> [f32; 3] {
    lut3d(&l.fwd, c.map(shape_log))
}

/// Working (display linear) → ACEScg on the CPU.
pub fn to_scene(l: &DisplayLuts, w: [f32; 3]) -> [f32; 3] {
    lut3d(&l.inv, w.map(shape_inv))
}

/// `fastlut.apply_1d` of the exposure (square-root shaping over [0, 1]).
pub fn exposure_of(v: f32) -> f32 {
    let lut = neutral_e_lut();
    let n = lut.len();
    let u = ((v.clamp(0.0, 1.0)).sqrt() * (n - 1) as f32).clamp(0.0, n as f32 - 1.000_001);
    let i = u as usize;
    let f = u - i as f32;
    lut[i] * (1.0 - f) + lut[i + 1] * f
}

#[cfg(test)]
mod lut_edge_tests {
    use super::*;

    /// Inputs at and beyond the top of the table (highlights past the shaper's ceiling) read
    /// the last sample, never past the table.
    #[test]
    fn lut3d_top_edge_stays_in_the_table() {
        let n = LUT_N;
        let lut: Vec<f32> = (0..n * n * n * 3).map(|k| (k % 7) as f32).collect();
        let last = |c: usize| lut[((n - 1) * n * n + (n - 1) * n + (n - 1)) * 3 + c];
        for u in [1.0f32, 1.5, f32::MAX] {
            assert_eq!(lut3d(&lut, [u; 3]), [last(0), last(1), last(2)]);
        }
        assert_eq!(lut3d(&lut, [0.0; 3]), [lut[0], lut[1], lut[2]]);
    }
}
