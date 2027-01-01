//! GearFilm settings acting on exposure (`adjust.py`): B&W colour filters,
//! per-hue B&W mixer, simulated infrared channel; OkLCh hue sectors.

use super::color::work_to_oklab;

/// Transmission (R, G, B) of classic Wratten filters.
pub const BW_FILTERS: [(&str, [f32; 3]); 9] = [
    ("none", [1.0, 1.0, 1.0]),
    ("yellow", [1.0, 0.92, 0.30]),
    ("yellow_green", [0.55, 0.95, 0.30]),
    ("deep_yellow", [1.0, 0.85, 0.15]),
    ("orange", [1.0, 0.65, 0.06]),
    ("red", [1.0, 0.20, 0.02]),
    ("deep_red", [1.0, 0.07, 0.01]),
    ("green", [0.25, 0.95, 0.20]),
    ("blue", [0.06, 0.30, 1.0]),
];

pub fn filter_transmission(name: &str, intensity: f32) -> [f32; 3] {
    let t = BW_FILTERS.iter().find(|f| f.0 == name).map_or([1.0; 3], |f| f.1);
    let k = intensity / 100.0;
    t.map(|v| (1.0 + (v - 1.0) * k).max(0.0))
}

pub fn hue_center(name: &str) -> Option<f32> {
    Some(match name {
        "red" => 25.0,
        "yellow" => 100.0,
        "green" => 145.0,
        "cyan" => 200.0,
        "blue" => 260.0,
        "magenta" => 330.0,
        "orange" => 60.0,
        "purple" => 300.0,
        _ => return None,
    })
}

pub fn hue_weight(h: f32, center: f32, width: f32) -> f32 {
    let d = ((h - center + 180.0).rem_euclid(360.0) - 180.0).abs();
    let t = (1.0 - d / width).clamp(0.0, 1.0);
    t * t * (3.0 - 2.0 * t)
}

/// (chroma, hue in degrees [0, 360)).
pub fn lch(lab: [f32; 3]) -> (f32, f32) {
    (lab[1].hypot(lab[2]), lab[2].atan2(lab[1]).to_degrees().rem_euclid(360.0))
}

/// `bw_mixer`: lightens / darkens a hue (−100..100) before B&W conversion.
pub fn bw_mixer(e: [f32; 3], mixer: &[(String, f32)], norm: f32) -> [f32; 3] {
    if mixer.iter().all(|(_, v)| *v == 0.0) {
        return e;
    }
    let n = norm.max(1.0);
    let (c, h) = lch(work_to_oklab(e.map(|v| v / n)));
    let mut ev = 0f32;
    for (name, v) in mixer {
        if let Some(cen) = hue_center(name) {
            if *v != 0.0 {
                ev += hue_weight(h, cen, 50.0) * v / 100.0 * 1.5;
            }
        }
    }
    ev *= (c / 0.12).clamp(0.0, 1.0);
    crate::color_ops::exposure(e, ev)
}

/// `foliage_mask`: "vegetation" probability (Wood effect).
pub fn foliage_mask(e: [f32; 3], norm: f32) -> f32 {
    let n = norm.max(1e-3);
    let lab = work_to_oklab(e.map(|v| v / n));
    let (c, h) = lch(lab);
    let crel = c / lab[0].max(0.08);
    hue_weight(h, 128.0, 65.0) * (crel / 0.18).clamp(0.0, 1.0)
}

/// `infrared_estimate`: simulated infrared channel.
pub fn infrared_estimate(e: [f32; 3], r: f32, g: f32, foliage: f32, norm: f32) -> f32 {
    let lum = e[0] * 0.4 + e[1] * 0.5 + e[2] * 0.1;
    r * e[0] + g * e[1] + foliage * foliage_mask(e, norm) * lum
}

/// Mixer from a JSON object {colour: value} (zero values removed).
pub fn mixer_of(v: &serde_json::Value) -> Vec<(String, f32)> {
    v.as_object()
        .map(|o| o.iter().filter_map(|(k, x)| x.as_f64().filter(|f| *f != 0.0).map(|f| (k.clone(), f as f32))).collect())
        .unwrap_or_default()
}
