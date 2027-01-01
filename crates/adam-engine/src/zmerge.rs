//! Z Merge: A and B laid over each other by their depths, pixel by pixel (`k_zmerge`).
//!
//! - Each input reads its depth in the first channel of a layer of its own (`depth_a`,
//!   `depth_b`): Gear Render writes `Z`, other renderers `depth`. A depth that is not a number, an
//!   infinity, a missing layer or (with `zero_is_far`) zero or below is infinitely far: a
//!   render's sky, outside the objects of a card.
//! - The nearer one goes over the farther one, premultiplied: front + back × (1 − front alpha).
//!   Where neither has a depth, A goes over B.
//! - `softness` (scene units): where the two distances are closer than that, the two orders
//!   are mixed along a linear ramp of the difference (half and half at equal depth), which hides
//!   the stair steps of two surfaces crossing each other.
//! - The output keeps B's layers; its `depth_b` layer holds the nearer depth (added from A when
//!   B has none), so a Bokeh or another Z Merge below reads the combined depth.

use crate::*;

#[derive(Clone, Debug, PartialEq, serde::Serialize, serde::Deserialize)]
#[serde(default)]
pub struct ZMergeParams {
    /// A's depth layer (its first channel).
    pub depth_a: String,
    /// B's depth layer (its first channel); the output's depth layer has this name.
    pub depth_b: String,
    /// "real" (distance) or "inverse" (1/z), as the Bokeh reads it.
    pub depth_style: String,
    /// A depth of zero or below is infinitely far (no geometry there).
    pub zero_is_far: bool,
    /// Distance (scene units) over which the two orders are mixed where the depths are close;
    /// 0: a hard edge.
    pub softness: f32,
    pub mix: f32,
    pub mask_invert: bool,
}

impl Default for ZMergeParams {
    fn default() -> Self {
        ZMergeParams {
            depth_a: "depth".into(),
            depth_b: "depth".into(),
            depth_style: "real".into(),
            zero_is_far: true,
            softness: 0.0,
            mix: 1.0,
            mask_invert: false,
        }
    }
}

/// The distance a far pixel is given (finite: the kernel's arithmetic never meets an infinity).
const FAR: f32 = 3.0e38;

impl ZMergeParams {
    /// Depth `z` as a distance to compare (smaller: nearer), FAR where nothing is there; None
    /// stands for a missing depth layer. Same steps as `zm_dist` in kernels.wgsl.
    pub fn distance(&self, z: Option<f32>) -> f32 {
        let Some(z) = z else { return FAR };
        // not a number or an infinity: nothing there, whatever the style
        if (z.to_bits() & 0x7f80_0000) == 0x7f80_0000 || (self.zero_is_far && z <= 0.0) {
            return FAR;
        }
        if self.depth_style == "inverse" {
            // 1/z = 0 is infinitely far
            return if z.abs() > 1e-12 { 1.0 / z } else { FAR };
        }
        z
    }

    /// Weight of "A over B" against "B over A" for the distances `da`, `db` (`k_zmerge`).
    pub fn weight(&self, da: f32, db: f32) -> f32 {
        let (fa, fb) = (da >= FAR, db >= FAR);
        if fa && fb {
            return 1.0;
        }
        if fa || fb || self.softness <= 0.0 {
            return if da <= db { 1.0 } else { 0.0 };
        }
        (0.5 + (db - da) / self.softness).clamp(0.0, 1.0)
    }

    /// One pixel as the kernel computes it: A's and B's premultiplied colours and depths (None:
    /// no depth layer), mask 1. Returns the colour and the depth the output's depth layer holds.
    pub fn apply(&self, a: [f32; 4], za: Option<f32>, b: [f32; 4], zb: Option<f32>) -> ([f32; 4], f32) {
        let (da, db) = (self.distance(za), self.distance(zb));
        let t = self.weight(da, db);
        let m = self.mix.clamp(0.0, 1.0);
        let mut r = [0.0; 4];
        for k in 0..4 {
            let a_over_b = a[k] + b[k] * (1.0 - a[3]);
            let b_over_a = b[k] + a[k] * (1.0 - b[3]);
            let v = t * a_over_b + (1.0 - t) * b_over_a;
            r[k] = b[k] + (v - b[k]) * m;
        }
        let zb0 = zb.unwrap_or(0.0);
        let z = if m > 0.0 && da < db { za.unwrap_or(0.0) } else { zb0 };
        (r, z)
    }
}

impl Engine {
    /// The Z Merge's `layer` (rgba, or its depth layer) on `tiles`: A over B or B over A per
    /// pixel by their depths (`k_zmerge`). Without A, B passes through.
    /// `(lw, lh)`: the node's size at `level`.
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn zmerge_eval(
        &mut self,
        zp: &ZMergeParams,
        node: &Node,
        layer: &str,
        float_out: bool,
        level: u32,
        (lw, lh): (u32, u32),
        tiles: &[TileCoord],
        key_of: &dyn Fn(TileCoord) -> TileKey,
    ) -> Vec<TileRef> {
        let mut out = vec![NO_TILE; tiles.len()];
        let inputs = &node.inputs;
        let b = inputs.get(1).copied().flatten();
        let Some(a) = inputs.first().copied().flatten() else {
            return match b {
                Some(b) => self.eval(b, layer, level, tiles),
                None => out,
            };
        };
        // an input's depth tiles and whether they are float; none (every pixel far) without the layer
        let depth = |e: &mut Self, i: Option<usize>, name: &str| -> (Vec<TileRef>, bool) {
            match i {
                Some(i) if e.graph.layers(i, &e.sources).iter().any(|l| l.name == name) => {
                    let f = e.layer_is_float(i, name);
                    (e.eval(i, name, level, tiles), f)
                }
                _ => (vec![NO_TILE; tiles.len()], false),
            }
        };
        let (za, fa) = depth(self, Some(a), &zp.depth_a);
        let (zb, fb) = depth(self, b, &zp.depth_b);
        let ra = self.eval(a, RGBA, level, tiles);
        // B absent: A over nothing (transparent black, infinitely far)
        let rb = match b {
            Some(b) => self.eval(b, RGBA, level, tiles),
            None => vec![NO_TILE; tiles.len()],
        };
        let masks = match inputs.get(2).copied().flatten() {
            Some(m) => self.eval_mask(&node.mask_ch, m, level, tiles),
            None => vec![NO_TILE; tiles.len()],
        };
        let depth_out = layer != RGBA;
        let mut p = [0.0f32; 16];
        p[0] = zp.mix;
        p[1] = zp.mask_invert as u32 as f32;
        p[2] = zp.softness;
        p[3] = (zp.depth_style == "inverse") as u32 as f32;
        p[4] = zp.zero_is_far as u32 as f32;
        p[5] = fa as u32 as f32;
        p[6] = fb as u32 as f32;
        p[7] = depth_out as u32 as f32;
        p[8] = (depth_out && float_out) as u32 as f32;
        let mut jobs = Vec::with_capacity(tiles.len());
        for (q, t) in tiles.iter().enumerate() {
            let Some(r) = self.alloc_ref(key_of(*t), depth_out && float_out) else { continue };
            let mut j = Job::new(r[0], level, *t, lw, lh, p);
            j.pad2 = r[1];
            j.a[4] = ra[q][0];
            j.b[4] = rb[q][0];
            j.a[0] = za[q][0];
            j.a[1] = za[q][1];
            j.b[0] = zb[q][0];
            j.b[1] = zb[q][1];
            j.a[3] = masks[q][0];
            jobs.push(j);
            out[q] = r;
        }
        self.dispatch(Kernel::ZMerge, &jobs);
        out
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    const A: [f32; 4] = [0.5, 0.25, 0.125, 0.5];
    const B: [f32; 4] = [0.25, 0.5, 0.75, 1.0];

    fn over(f: [f32; 4], b: [f32; 4]) -> [f32; 4] {
        [0, 1, 2, 3].map(|k| f[k] + b[k] * (1.0 - f[3]))
    }

    /// The nearer one goes over the other; where neither has a depth, A over B.
    #[test]
    fn the_nearer_goes_over() {
        let p = ZMergeParams::default();
        assert_eq!(p.apply(A, Some(2.0), B, Some(5.0)), (over(A, B), 2.0));
        assert_eq!(p.apply(A, Some(5.0), B, Some(2.0)), (over(B, A), 2.0));
        assert_eq!(p.apply(A, None, B, None).0, over(A, B));
        assert_eq!(p.apply(A, Some(f32::NAN), B, Some(f32::INFINITY)).0, over(A, B));
        // a missing layer is far: the other one wins
        assert_eq!(p.apply(A, None, B, Some(9.0)), (over(B, A), 9.0));
    }

    /// Zero (a render's sky) is infinitely far, or the nearest without `zero_is_far`.
    #[test]
    fn zero_is_far_or_nearest() {
        let p = ZMergeParams::default();
        assert_eq!(p.apply(A, Some(3.0), B, Some(0.0)), (over(A, B), 3.0));
        assert_eq!(p.apply(A, Some(3.0), B, Some(-1.0)).0, over(A, B));
        let p = ZMergeParams { zero_is_far: false, ..Default::default() };
        assert_eq!(p.apply(A, Some(3.0), B, Some(0.0)), (over(B, A), 0.0));
    }

    /// 1/z: the larger value is the nearer.
    #[test]
    fn inverse_turns_the_comparison_round() {
        let p = ZMergeParams { depth_style: "inverse".into(), ..Default::default() };
        assert_eq!(p.apply(A, Some(0.5), B, Some(0.2)), (over(A, B), 0.5));
        assert_eq!(p.apply(A, Some(0.2), B, Some(0.5)), (over(B, A), 0.5));
        // 1/z = 0: infinitely far
        assert_eq!(p.apply(A, Some(0.0), B, Some(0.2)).0, over(B, A));
    }

    /// Softness: half and half at equal depth, the hard result beyond half the softness.
    #[test]
    fn softness_mixes_the_two_orders() {
        let p = ZMergeParams { softness: 2.0, ..Default::default() };
        let (ab, ba) = (over(A, B), over(B, A));
        let half = p.apply(A, Some(4.0), B, Some(4.0)).0;
        for k in 0..4 {
            assert!((half[k] - (ab[k] + ba[k]) * 0.5).abs() < 1e-6);
        }
        assert_eq!(p.apply(A, Some(4.0), B, Some(5.0)).0, ab);
        assert_eq!(p.apply(A, Some(5.0), B, Some(4.0)).0, ba);
        let quarter = p.apply(A, Some(4.5), B, Some(4.0)).0;
        for k in 0..4 {
            assert!((quarter[k] - (ab[k] * 0.25 + ba[k] * 0.75)).abs() < 1e-6);
        }
        // a far side is never softened
        assert_eq!(p.apply(A, Some(4.0), B, Some(0.0)).0, ab);
    }

    /// Mix 0: B; half: B halfway to the merge.
    #[test]
    fn mix_goes_back_to_b() {
        let p = ZMergeParams { mix: 0.0, ..Default::default() };
        assert_eq!(p.apply(A, Some(1.0), B, Some(5.0)), (B, 5.0));
        let p = ZMergeParams { mix: 0.5, ..Default::default() };
        let r = p.apply(A, Some(1.0), B, Some(5.0)).0;
        let ab = over(A, B);
        for k in 0..4 {
            assert!((r[k] - (B[k] + ab[k]) * 0.5).abs() < 1e-6);
        }
    }

    /// Settings keep their values through a saved scene; a scene written before the softness
    /// (or with no setting at all) reads the defaults.
    #[test]
    fn settings_saved_and_read_back() {
        let p = ZMergeParams {
            depth_a: "Z".into(),
            depth_b: "depth".into(),
            depth_style: "inverse".into(),
            zero_is_far: false,
            softness: 0.5,
            mix: 0.75,
            mask_invert: true,
        };
        let back: ZMergeParams = ron::from_str(&ron::to_string(&p).unwrap()).unwrap();
        assert_eq!(back, p);
        let old: ZMergeParams = ron::from_str("(depth_a: \"Z\")").unwrap();
        assert_eq!(old, ZMergeParams { depth_a: "Z".into(), ..Default::default() });
    }

    /// A scene with a Z Merge saves and opens again unchanged; a scene written before the Z
    /// Merge existed still opens, its nodes as they were.
    #[test]
    fn scene_round_trip() {
        let mut g = Graph::default();
        let r = g.add("Read1", NodeKind::read(0, String::new()), vec![], [0.0, 0.0]);
        let c = g.add("Card", NodeKind::Grade, vec![Some(r)], [100.0, 0.0]);
        let zp = ZMergeParams { depth_a: "Z".into(), softness: 0.25, zero_is_far: false, ..Default::default() };
        let m = g.add("ZMerge1", NodeKind::ZMerge(Box::new(zp)), vec![Some(c), Some(r), None], [0.0, 100.0]);
        let back = Graph::from_ron_str(&g.file_text().unwrap()).unwrap();
        assert_eq!(back.get(m).unwrap().kind, g.get(m).unwrap().kind);
        assert_eq!(back.get(m).unwrap().inputs, vec![Some(c), Some(r), None]);
        // the same scene without it, as an older build wrote it
        let mut old = Graph::default();
        old.add("Read1", NodeKind::read(0, String::new()), vec![], [0.0, 0.0]);
        let mm = old.add("Merge1", NodeKind::Merge, vec![Some(0), None, None], [0.0, 100.0]);
        let text = old.to_ron_string();
        assert!(!text.contains("ZMerge"));
        let back = Graph::from_ron_str(&text).unwrap();
        assert_eq!(back.get(mm).unwrap().kind, NodeKind::Merge);
        assert_eq!(back.ids().count(), 2);
    }

    /// The output: B's layers, its depth layer added from A's when B has none.
    #[test]
    fn output_layers() {
        let mut g = Graph::default();
        // an rgba image with a depth layer `name` (no input: only the layers it writes)
        let with = |g: &mut Graph, name: &str| {
            g.add(name, NodeKind::HardShuffle(Box::new(HardShuffleParams { out2: name.into(), ..Default::default() })), vec![None, None], [0.0, 0.0])
        };
        let a = with(&mut g, "Z");
        let b = with(&mut g, "depth");
        let plain = g.add("plain", NodeKind::HardShuffle(Box::default()), vec![None, None], [0.0, 0.0]);
        let zp = ZMergeParams { depth_a: "Z".into(), ..Default::default() };
        let m = g.add("ZMerge1", NodeKind::ZMerge(Box::new(zp.clone())), vec![Some(a), Some(b), None], [0.0, 100.0]);
        assert_eq!(g.layers(m, &[]), g.layers(b, &[]));
        let m2 = g.add("ZMerge2", NodeKind::ZMerge(Box::new(zp)), vec![Some(a), Some(plain), None], [0.0, 100.0]);
        let names: Vec<String> = g.layers(m2, &[]).into_iter().map(|l| l.name).collect();
        assert_eq!(names, ["rgba", "depth"]);
        g.get_mut(m2).unwrap().disabled = true;
        assert_eq!(g.layers(m2, &[]), g.layers(plain, &[]));
        assert_eq!(NodeKind::ZMerge(Box::default()).passthrough_input(), 1);
        assert_eq!(NodeKind::ZMerge(Box::default()).input_names(), &["A", "B", "mask"]);
    }
}
