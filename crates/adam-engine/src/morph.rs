//! Erode: the erosions.
//! - "filter" (FilterErode): morphology with a non-flat, separable and
//!   multiplicative structuring element: erosion = 1 − max((1 − a)·wx·wy), dilation = max(a·wx·wy), with
//!   h = size + 0.5 and weights box clamp(h + 0.5 − d), triangle 1 − d/2h,
//!   quadratic B-spline in d/2h, gaussian 2^(−(d/h)²); black outside the image.
//! - "fast" (Dilate / Erode (fast)): min / max over a square of side 2·size + 1.
//!
//! Positive size: the matte shrinks; negative: it grows (like FilterErode).

use crate::*;

#[derive(Clone, Debug, PartialEq, serde::Serialize, serde::Deserialize)]
#[serde(default)]
pub struct ErodeParams {
    /// "filter" or "fast".
    pub mode: String,
    pub size: f32,
    /// box, triangle, quadratic, gaussian.
    pub filter: String,
    /// "alpha", "rgb" or "rgba".
    pub channels: String,
}

impl Default for ErodeParams {
    fn default() -> Self {
        ErodeParams { mode: "filter".into(), size: 1.0, filter: "box".into(), channels: "alpha".into() }
    }
}

pub const ERODE_FILTERS: [&str; 4] = ["box", "triangle", "quadratic", "gaussian"];

impl Engine {
    pub(crate) fn erode_eval(&mut self, ep: &ErodeParams, inp: usize, hash: u64, level: u32, missing: &[(usize, TileCoord)], key_of: &dyn Fn(TileCoord) -> TileKey, out: &mut [TileRef]) {
        let (w, h) = self.graph.size(inp, &self.sources);
        let (lw, lh) = level_size(w, h, level);
        let (gx, gy) = tile_grid(lw, lh);
        let miss: Vec<TileCoord> = missing.iter().map(|(_, t)| *t).collect();
        let mut p = [0.0f32; 16];
        p[0] = (ep.size.abs() / (1u32 << level) as f32).min(80.0);
        p[2] = if ep.mode == "fast" { 4.0 } else { ERODE_FILTERS.iter().position(|f| *f == ep.filter).unwrap_or(0) as f32 };
        p[3] = match ep.channels.as_str() {
            "rgba" => 15.0,
            "rgb" => 7.0,
            _ => 8.0,
        };
        p[4] = if ep.size > 0.0 { 1.0 } else { 0.0 };
        let in_set = Self::dilate(&miss, gx, gy, 1, 1);
        let in_map = self.eval_map(inp, RGBA, level, &in_set);
        if ep.size == 0.0 {
            for (i, t) in missing {
                if let Some(r) = in_map.get(t) {
                    out[*i] = *r;
                }
            }
            return;
        }
        let tmp_hash = hash ^ 0xE0DE_0000_0000_0001;
        let tmp_set = Self::dilate(&miss, gx, gy, 0, 1);
        let mut tmp_map = HashMap::new();
        let mut jobs = Vec::new();
        for t in &tmp_set {
            let key = TileKey { hash: tmp_hash, level, tx: t.tx, ty: t.ty, part: 0 };
            if let Some(r) = self.lookup(key, false) {
                tmp_map.insert(*t, r);
                continue;
            }
            let Some(r) = self.alloc_ref(key, false) else { continue };
            let mut j = Job::new(r[0], level, *t, lw, lh, p);
            j.p[1] = 0.0;
            j.a = Self::neighborhood(&in_map, *t, true, false);
            jobs.push(j);
            tmp_map.insert(*t, r);
        }
        if !jobs.is_empty() {
            self.dispatch(Kernel::Erode, &jobs);
        }
        let mut jobs = Vec::with_capacity(missing.len());
        for (i, t) in missing {
            let Some(r) = self.alloc_ref(key_of(*t), false) else { continue };
            let mut j = Job::new(r[0], level, *t, lw, lh, p);
            j.p[1] = 1.0;
            j.a = Self::neighborhood(&tmp_map, *t, false, true);
            jobs.push(j);
            out[*i] = r;
        }
        self.dispatch(Kernel::Erode, &jobs);
    }
}
