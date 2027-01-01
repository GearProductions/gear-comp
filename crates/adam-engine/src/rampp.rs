//! Ramp_P: ramp in the 3D space of the render's position pass (P), so it locks
//! onto objects and background. Start and end picked in the image (Ctrl+click, Ctrl+Shift+click);
//! linear (plane perpendicular to the axis) or radial (sphere around the start); same profiles,
//! midpoint and colours as Ramp; output over the image or black-and-white mask.

use crate::*;

#[derive(Clone, Debug, PartialEq, serde::Serialize, serde::Deserialize)]
#[serde(default)]
pub struct RampPParams {
    /// Position layer (scene units).
    pub layer: String,
    pub p0: [f32; 3],
    pub p1: [f32; 3],
    /// Pixels clicked for start and end (markers in the viewer).
    pub pick0: Option<[f32; 2]>,
    pub pick1: Option<[f32; 2]>,
    pub shape: RampShape,
    pub interp: RampInterp,
    pub midpoint: f32,
    pub color0: [f32; 4],
    pub color1: [f32; 4],
    /// Black-and-white mask (the ramp value) rather than colours over the image.
    pub matte: bool,
}

impl Default for RampPParams {
    fn default() -> Self {
        RampPParams {
            layer: "P".into(),
            p0: [0.0, 0.0, 0.0],
            p1: [0.0, 100.0, 0.0],
            pick0: None,
            pick1: None,
            shape: RampShape::Linear,
            interp: RampInterp::Linear,
            midpoint: 0.5,
            color0: [0.0, 0.0, 0.0, 0.0],
            color1: [1.0, 1.0, 1.0, 1.0],
            matte: false,
        }
    }
}

impl Engine {
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn rampp_eval(&mut self, rp: &RampPParams, inp: usize, level: u32, missing: &[(usize, TileCoord)], key_of: &dyn Fn(TileCoord) -> TileKey, out: &mut [TileRef]) {
        let tiles: Vec<TileCoord> = missing.iter().map(|(_, t)| *t).collect();
        let ins = self.eval(inp, RGBA, level, &tiles);
        let has_p = self.graph.layers(inp, &self.sources).iter().any(|l| l.name == rp.layer);
        if !has_p {
            for ((i, _), r) in missing.iter().zip(ins) {
                out[*i] = r;
            }
            return;
        }
        let float = self.layer_is_float(inp, &rp.layer);
        let ps = self.eval(inp, &rp.layer.clone(), level, &tiles);
        let (w, h) = self.graph.size(inp, &self.sources);
        let (lw, lh) = level_size(w, h, level);
        // p: start (3), axis (3), shape, profile, midpoint, colours 0 and 1 in the aux buffer
        let d = [rp.p1[0] - rp.p0[0], rp.p1[1] - rp.p0[1], rp.p1[2] - rp.p0[2]];
        let mut p = [0.0f32; 16];
        p[..3].copy_from_slice(&rp.p0);
        p[3..6].copy_from_slice(&d);
        p[6] = match rp.shape {
            RampShape::Radial => 1.0,
            _ => 0.0,
        };
        p[7] = match rp.interp {
            RampInterp::Linear => 0.0,
            RampInterp::Smooth => 1.0,
            RampInterp::Smooth0 => 2.0,
            RampInterp::Smooth1 => 3.0,
        };
        p[8] = rp.midpoint;
        p[9] = if float { 1.0 } else { 0.0 };
        p[10] = if rp.matte { 1.0 } else { 0.0 };
        let cols: Vec<u32> = rp.color0.iter().chain(&rp.color1).map(|f| f.to_bits()).collect();
        let Some(coff) = self.push_aux(&cols) else { return };
        let mut jobs = Vec::with_capacity(missing.len());
        for (((i, t), s), q) in missing.iter().zip(ins).zip(ps) {
            let Some(r) = self.alloc_ref(key_of(*t), false) else { continue };
            let mut j = Job::new(r[0], level, *t, lw, lh, p);
            j.a[0] = s[0];
            j.a[1] = q[0];
            j.b[1] = q[1];
            j.pad2 = coff;
            jobs.push(j);
            out[*i] = r;
        }
        self.dispatch(Kernel::RampP, &jobs);
    }
}
