//! MaskEdge: the soft edge of a mask, after the image was graded through it.
//!
//! Where an edge is blurred (out of focus, motion blur), its pixels already hold a mix of the object
//! and of what is behind. A grade masked by the object treats that mix as if it were the object
//! alone, and draws a line along the edge. This node takes the colour of each side from the pixels
//! that belong to it alone, spreads both under the edge, and mixes them again by the mask:
//! object × m + behind × (1 − m), which is the mix the lens made.
//!
//! - Each side's colour: a Gaussian average weighted by m¹² (object) or (1 − m)¹² (behind), in two
//!   passes. Between passes: the average, and in alpha the fourth root of its weight (half floats
//!   hold the small weights far from the pure pixels that way).
//! - Only the edge changes: a pixel wholly on one side is left to the bit, and so is a sharp edge,
//!   one that the mask crosses within `sharp` pixels on each side.

use crate::*;

#[derive(Clone, Debug, PartialEq, serde::Serialize, serde::Deserialize)]
#[serde(default)]
pub struct MaskEdgeParams {
    /// How far each side's colour is spread, in pixels (as the Blur node's size): about half the
    /// width of the blurred edge, or more.
    pub size: f32,
    /// An edge the mask crosses within this many pixels on each side is sharp, and left as it is.
    pub sharp: f32,
    pub mix: f32,
}

impl Default for MaskEdgeParams {
    fn default() -> Self {
        MaskEdgeParams { size: 40.0, sharp: 3.0, mix: 1.0 }
    }
}

/// Largest Gaussian reach, in pixels of the level: the tiles around hold 256.
const MAX_SIGMA: f32 = 85.0;

impl MaskEdgeParams {
    /// Kernel parameters (Job.p) at a level: pass and side are set per job.
    pub fn job_params(&self, level: u32) -> [f32; 16] {
        let scale = (1u32 << level) as f32;
        let mut p = [0.0f32; 16];
        p[1] = (self.size.max(0.0) / FWHM_PER_SIGMA / scale).clamp(0.3, MAX_SIGMA);
        p[3] = self.mix.clamp(0.0, 1.0);
        p[4] = (self.sharp / scale).round().clamp(1.0, 64.0);
        p
    }
}

impl Engine {
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn mask_edge_eval(
        &mut self,
        mp: &MaskEdgeParams,
        mask_ch: &MaskChannel,
        inp: usize,
        mask: Option<usize>,
        hash: u64,
        level: u32,
        missing: &[(usize, TileCoord)],
        key_of: &dyn Fn(TileCoord) -> TileKey,
        out: &mut [TileRef],
    ) {
        let (w, h) = self.graph.size(inp, &self.sources);
        let (lw, lh) = level_size(w, h, level);
        let (gx, gy) = tile_grid(lw, lh);
        let miss: Vec<TileCoord> = missing.iter().map(|(_, t)| *t).collect();
        let Some(mask) = mask.filter(|_| mp.mix > 0.0 && mp.size > 0.0) else {
            // nothing to do: the image goes through
            for ((i, _), r) in missing.iter().zip(self.eval(inp, RGBA, level, &miss)) {
                out[*i] = r;
            }
            return;
        };
        let p = mp.job_params(level);
        let set = Self::dilate(&miss, gx, gy, 1, 1);
        let image = self.eval_map(inp, RGBA, level, &set);
        let masks: HashMap<TileCoord, TileRef> = set.iter().copied().zip(self.eval_mask(mask_ch, mask, level, &set)).collect();
        // each side's colour spread: across, then down
        let column = Self::dilate(&miss, gx, gy, 0, 1);
        let mut spread: [HashMap<TileCoord, TileRef>; 2] = Default::default();
        for (side, done) in spread.iter_mut().enumerate() {
            let mut across = HashMap::new();
            for pass in 0..2u64 {
                let pass_hash = layer_hash(hash, "mask edge") ^ (side as u64 * 2 + pass + 1);
                let mut jobs = Vec::new();
                for t in if pass == 0 { &column } else { &miss } {
                    let key = TileKey { hash: pass_hash, level, tx: t.tx, ty: t.ty, part: 0 };
                    let to = if pass == 0 { &mut across } else { &mut *done };
                    if let Some(r) = self.lookup(key, false) {
                        to.insert(*t, r);
                        continue;
                    }
                    let Some(r) = self.alloc_ref(key, false) else { continue };
                    to.insert(*t, r);
                    let mut j = Job::new(r[0], level, *t, lw, lh, p);
                    j.p[0] = pass as f32;
                    j.p[2] = side as f32;
                    if pass == 0 {
                        j.a = Self::neighborhood(&image, *t, true, false);
                        j.b = Self::neighborhood(&masks, *t, true, false);
                    } else {
                        j.a = Self::neighborhood(&across, *t, false, true);
                    }
                    jobs.push(j);
                }
                if !jobs.is_empty() {
                    self.dispatch(Kernel::MaskEdge, &jobs);
                }
            }
        }
        let slot = |m: &HashMap<TileCoord, TileRef>, t: &TileCoord| m.get(t).map_or(NONE, |r| r[0]);
        let mut jobs = Vec::with_capacity(missing.len());
        for (i, t) in missing {
            let Some(r) = self.alloc_ref(key_of(*t), false) else { continue };
            let mut j = Job::new(r[0], level, *t, lw, lh, p);
            j.p[0] = 2.0;
            j.a[4] = slot(&image, t);
            j.a[0] = slot(&spread[0], t);
            j.a[1] = slot(&spread[1], t);
            j.b = Self::neighborhood(&masks, *t, true, true);
            jobs.push(j);
            out[*i] = r;
        }
        self.dispatch(Kernel::MaskEdge, &jobs);
    }
}
