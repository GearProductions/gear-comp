//! Chromatic: port of GearChromatic (studio Gear tool). For each R, G, B channel:
//! a Transform (directional offset + radial scaling around a centre, Cubic filter,
//! black outside the image), an optional blur (fringe softness), then R, G, B recombined (alpha
//! comes from the R branch), Saturation (Rec.709), Enable, and blend with the mask and mix
//! (the gizmo's Merge copy).

use crate::*;

#[derive(Clone, Debug, PartialEq, serde::Serialize, serde::Deserialize)]
#[serde(default)]
pub struct ChromaticParams {
    pub enable: bool,
    /// 0 Free (R/G/B), 1 Red / Cyan, 2 Green / Magenta, 3 Blue / Yellow.
    pub palette: u8,
    pub invert: bool,
    pub amount: f32,
    /// Degrees (0 to the right, 90 up).
    pub angle: f32,
    pub radial: f32,
    /// Radial centre, as a fraction of the image (y up).
    pub center: [f32; 2],
    pub softness: f32,
    pub saturation: f32,
    /// Free mode: per-channel amount and angle offset.
    pub chan_amount: [f32; 3],
    pub chan_angle: [f32; 3],
    pub mix: f32,
    pub mask_invert: bool,
}

impl Default for ChromaticParams {
    fn default() -> Self {
        ChromaticParams {
            enable: true,
            palette: 1,
            invert: false,
            amount: 0.1,
            angle: 90.0,
            radial: 1.0,
            center: [0.5, 0.5],
            softness: 0.0,
            saturation: 1.0,
            chan_amount: [1.0, 0.0, -1.0],
            chan_angle: [0.0; 3],
            mix: 1.0,
            mask_invert: false,
        }
    }
}

impl ChromaticParams {
    /// Share of channel `c` according to the palette (like the gizmo's expressions).
    pub fn base(&self, c: usize) -> f32 {
        match self.palette {
            0 => self.chan_amount[c],
            1 => [1.0, 0.0, -1.0][c],
            2 => [-1.0, 1.0, -1.0][c],
            3 => [1.0, 1.0, -1.0][c],
            _ => 0.0,
        }
    }

    /// Transform of channel `c` for a `w` × `h` image (GearChromatic expressions, y up).
    pub fn transform(&self, c: usize, w: u32, h: u32) -> TransformParams {
        let amt = self.base(c) * if self.invert { -1.0 } else { 1.0 } * self.amount;
        let a = (self.angle + if self.palette == 0 { self.chan_angle[c] } else { 0.0 }) * std::f32::consts::PI / 180.0;
        let d = amt * (1.0 - self.radial) * 10.0;
        let s = 1.0 + amt * self.radial * 0.01;
        TransformParams {
            translate: [a.cos() * d, a.sin() * d],
            scale: [s, s],
            center: Some([w as f32 * self.center[0], h as f32 * self.center[1]]),
            ..Default::default()
        }
    }

    /// Blur size of channel `c` (full width at half maximum, pixels).
    pub fn blur(&self, c: usize) -> f32 {
        self.softness * self.base(c).abs()
    }
}

impl Engine {
    /// Tiles of a Chromatic node (input `inp`, mask `mask` already evaluated).
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn chromatic_eval(
        &mut self,
        cp: &ChromaticParams,
        inp: usize,
        hash: u64,
        level: u32,
        missing: &[(usize, TileCoord)],
        masks: Vec<TileRef>,
        key_of: &dyn Fn(TileCoord) -> TileKey,
        out: &mut [TileRef],
    ) {
        let tiles: Vec<TileCoord> = missing.iter().map(|(_, t)| *t).collect();
        let orig = self.eval(inp, RGBA, level, &tiles);
        let (iw, ih) = self.graph.size(inp, &self.sources);
        let (lw, lh) = level_size(iw, ih, level);
        let (gx, gy) = tile_grid(lw, lh);
        // R, G, B branches: Transform (and blur) of the whole image, the channel is taken at the end
        let mut branch: [Vec<TileRef>; 3] = [orig.clone(), orig.clone(), orig.clone()];
        if cp.enable {
            for c in 0..3 {
                let tp = cp.transform(c, iw, ih);
                let moved = tp.translate != [0.0, 0.0] || tp.scale != [1.0, 1.0];
                let th = hash ^ (0x6368_726f_6d00_0000 | (c as u64 + 1));
                let kind = NodeKind::Transform(Box::new(tp));
                let warp = move |e: &mut Engine, ts: &[TileCoord]| -> Vec<TileRef> {
                    if moved {
                        let key = |t: TileCoord| TileKey { hash: th, level, tx: t.tx, ty: t.ty, part: 0 };
                        e.warp_eval(&kind, inp, (iw, ih), level, ts, &key)
                    } else {
                        e.eval(inp, RGBA, level, ts)
                    }
                };
                let size = cp.blur(c);
                branch[c] = if size > 0.0 {
                    self.blur_tiles(&warp, size, th ^ 0x626c_7572, level, &tiles, gx, gy, lw, lh)
                } else {
                    warp(self, &tiles)
                };
            }
        }
        let mut p = [0.0f32; 16];
        p[0] = cp.enable as u32 as f32;
        p[1] = cp.saturation;
        p[2] = cp.mix;
        p[3] = cp.mask_invert as u32 as f32;
        let mut jobs = Vec::with_capacity(missing.len());
        for (q, (i, t)) in missing.iter().enumerate() {
            let Some(r) = self.alloc_ref(key_of(*t), false) else { continue };
            let mut j = Job::new(r[0], level, *t, lw, lh, p);
            j.a[0] = orig[q][0];
            j.a[1] = branch[0][q][0];
            j.a[2] = branch[1][q][0];
            j.a[3] = branch[2][q][0];
            j.b[0] = masks[q][0];
            jobs.push(j);
            out[*i] = r;
        }
        self.dispatch(Kernel::Chromatic, &jobs);
    }

    /// Gaussian blur (size = full width at half maximum, pixels) on the tiles rendered by `src`.
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn blur_tiles(
        &mut self,
        src: &dyn Fn(&mut Engine, &[TileCoord]) -> Vec<TileRef>,
        size: f32,
        hash: u64,
        level: u32,
        tiles: &[TileCoord],
        gx: u32,
        gy: u32,
        lw: u32,
        lh: u32,
    ) -> Vec<TileRef> {
        let mut p = [0.0f32; 16];
        p[0] = size / FWHM_PER_SIGMA / (1u32 << level) as f32;
        let in_set = Self::dilate(tiles, gx, gy, 1, 1);
        let in_map: HashMap<TileCoord, TileRef> = in_set.iter().copied().zip(src(self, &in_set)).collect();
        let tmp_set = Self::dilate(tiles, gx, gy, 0, 1);
        let mut tmp_map = HashMap::new();
        let mut jobs = Vec::new();
        for t in &tmp_set {
            let key = TileKey { hash, level, tx: t.tx, ty: t.ty, part: 0 };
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
            self.dispatch(Kernel::Blur, &jobs);
        }
        let mut out = Vec::with_capacity(tiles.len());
        let mut jobs = Vec::new();
        let h2 = hash ^ 0x0000_0000_6f75_7432;
        for t in tiles {
            let key = TileKey { hash: h2, level, tx: t.tx, ty: t.ty, part: 0 };
            if let Some(r) = self.lookup(key, false) {
                out.push(r);
                continue;
            }
            let Some(r) = self.alloc_ref(key, false) else {
                out.push(NO_TILE);
                continue;
            };
            let mut j = Job::new(r[0], level, *t, lw, lh, p);
            j.p[1] = 1.0;
            j.a = Self::neighborhood(&tmp_map, *t, false, true);
            jobs.push(j);
            out.push(r);
        }
        if !jobs.is_empty() {
            self.dispatch(Kernel::Blur, &jobs);
        }
        out
    }
}
