//! STMap node: each output pixel reads the input image at the position given by the STMap
//! (two channels s, t from 0 to 1; s = 0 at the left edge, t = 0 at the bottom by default). Positions
//! are those of pixel centres: s = (x + 0.5) / width. The output has the STMap's format
//! (an undistort STMap with overscan is larger than the plate).
//!
//! Precision: an STMap must be read as float (in half, the error reaches 2 pixels in 4K); the
//! rgba of a float EXR is available as float under the `rgba_f32` layer.

use crate::vectorblur::vb_raw;
use crate::*;

#[derive(Clone, Debug, PartialEq, serde::Serialize, serde::Deserialize)]
#[serde(default)]
pub struct STMapParams {
    /// Layer of the "stmap" input; empty = automatic (`rgba_f32`, otherwise `rgba`).
    pub layer: String,
    pub u_index: u32,
    pub v_index: u32,
    /// t counted from the bottom of the image (common STMap convention).
    pub t_up: bool,
    pub filter: String,
    pub mix: f32,
    pub mask_invert: bool,
}

impl Default for STMapParams {
    fn default() -> Self {
        STMapParams { layer: String::new(), u_index: 0, v_index: 1, t_up: true, filter: "Cubic".into(), mix: 1.0, mask_invert: false }
    }
}

impl STMapParams {
    /// Layer read among those of the "stmap" input.
    pub fn resolve_layer(&self, layers: &[LayerDesc]) -> String {
        if !self.layer.is_empty() && layers.iter().any(|l| l.name == self.layer) {
            return self.layer.clone();
        }
        if layers.iter().any(|l| l.name == RGBA_F32) {
            return RGBA_F32.into();
        }
        RGBA.into()
    }

    /// Position read in the input (full-resolution pixels, y down) for the raw
    /// STMap values `raw`; None if they are not numbers.
    pub fn source_pos(&self, raw: [f32; 4], sw: u32, sh: u32) -> Option<[f32; 2]> {
        let u = raw[self.u_index.min(3) as usize];
        let v = raw[self.v_index.min(3) as usize];
        if !u.is_finite() || !v.is_finite() {
            return None;
        }
        let t = if self.t_up { 1.0 - v } else { v };
        Some([u * sw as f32, t * sh as f32])
    }
}

/// Header of the `k_stmap` aux block: 0 STMap connected, 1 float, 2 u, 3 v, 4 t up,
/// 5 filter, 6 invert mask, 7 mix, 8 width, 9 height of the input (full resolution),
/// 10 level scale, 11 start of the table (relative), 12 width, 13 height of the input at the level.
pub const STMAP_HDR: usize = 16;

impl Engine {
    /// Input tiles read for output tiles `tiles`, from the STMap values
    /// when it comes straight out of a Read (otherwise None: the whole image).
    fn stmap_need(&self, p: &STMapParams, map: usize, layer: &str, sw: u32, sh: u32, level: u32, tiles: &[TileCoord], marg: f32) -> Option<Vec<TileCoord>> {
        let n = self.graph.get(map)?;
        let NodeKind::Read { source, exr_space, .. } = &n.kind else { return None };
        let src = self.sources.get(*source)?;
        // (converted: not the values of the file)
        if src.exr_matrix(exr_space, layer).is_some() {
            return None;
        }
        let li = src.layer_index(layer)?;
        let data = src.layer(li);
        let float = data.is_float();
        let slot = SLOT_U32 as usize;
        let (mw, mh) = (src.width, src.height);
        let s = (1u32 << level) as f32;
        let (slw, slh) = level_size(sw, sh, level);
        let (gx, gy) = tile_grid(slw, slh);
        let t = TILE;
        // read step: at most 64 × 64 points per output tile
        let step = ((t << level) / 64).max(1);
        let mut need = std::collections::BTreeSet::new();
        for tc in tiles {
            let (mut x0, mut y0, mut x1, mut y1) = (f32::MAX, f32::MAX, f32::MIN, f32::MIN);
            let (fx0, fy0) = ((tc.tx * t) << level, (tc.ty * t) << level);
            let mut y = fy0;
            while y < (fy0 + (t << level)).min(mh) {
                let mut x = fx0;
                while x < (fx0 + (t << level)).min(mw) {
                    let tile = data.tile(TileCoord { tx: x / t, ty: y / t });
                    let i = ((y % t) * t + (x % t)) as usize;
                    let raw = if float { vb_raw(true, &tile[..slot], Some(&tile[slot..]), i) } else { vb_raw(false, tile, None, i) };
                    if let Some(q) = p.source_pos(raw, sw, sh) {
                        x0 = x0.min(q[0]);
                        x1 = x1.max(q[0]);
                        y0 = y0.min(q[1]);
                        y1 = y1.max(q[1]);
                    }
                    x += step;
                }
                y += step;
            }
            if x0 > x1 {
                continue;
            }
            // between two read points, the position may vary: one-step margin (at the level)
            let mg = marg + 2.0 * step as f32 / s;
            let (x0, x1, y0, y1) = (x0 / s - mg, x1 / s + mg, y0 / s - mg, y1 / s + mg);
            if x1 < 0.0 || y1 < 0.0 || x0 >= slw as f32 || y0 >= slh as f32 {
                continue;
            }
            let cl = |v: f32, m: u32| ((v / t as f32).floor() as i64).clamp(0, m as i64 - 1) as u32;
            for ty in cl(y0, gy)..=cl(y1, gy) {
                for tx in cl(x0, gx)..=cl(x1, gx) {
                    need.insert((tx, ty));
                }
            }
        }
        Some(need.into_iter().map(|(tx, ty)| TileCoord { tx, ty }).collect())
    }

    pub(crate) fn stmap_eval(&mut self, p: &STMapParams, inputs: &[Option<usize>], mask_ch: &MaskChannel, level: u32, tiles: &[TileCoord], key_of: &dyn Fn(TileCoord) -> TileKey) -> Vec<TileRef> {
        let mut out = vec![NO_TILE; tiles.len()];
        let Some(inp) = inputs.first().copied().flatten() else { return out };
        let map = inputs.get(1).copied().flatten();
        let (sw, sh) = self.graph.size(inp, &self.sources);
        let (slw, slh) = level_size(sw, sh, level);
        let (sgx, sgy) = tile_grid(slw, slh);
        let (ow, oh) = map.map(|m| self.graph.size(m, &self.sources)).unwrap_or((sw, sh));
        let (lw, lh) = level_size(ow, oh, level);
        let filter = crate::warp::filter_id(&p.filter);
        let marg = if filter == 0 { 1.0 } else { 4.0 };
        let (layer, float) = match map {
            Some(m) => {
                let l = p.resolve_layer(&self.graph.layers(m, &self.sources));
                let f = self.layer_is_float(m, &l);
                (l, f)
            }
            None => (RGBA.to_string(), false),
        };
        let need: Vec<TileCoord> = match map {
            Some(m) => self.stmap_need(p, m, &layer, sw, sh, level, tiles, marg).unwrap_or_else(|| (0..sgy).flat_map(|ty| (0..sgx).map(move |tx| TileCoord { tx, ty })).collect()),
            None => Vec::new(),
        };
        let table: Vec<u32> = if need.is_empty() {
            vec![0, 0, 0, 0]
        } else {
            let ins = self.eval(inp, RGBA, level, &need);
            let mp: HashMap<TileCoord, TileRef> = need.iter().copied().zip(ins).collect();
            let (ox, oy) = (need.iter().map(|t| t.tx).min().unwrap(), need.iter().map(|t| t.ty).min().unwrap());
            let (ex, ey) = (need.iter().map(|t| t.tx).max().unwrap() + 1, need.iter().map(|t| t.ty).max().unwrap() + 1);
            let mut v = vec![ox, oy, ex - ox, ey - oy];
            for ty in oy..ey {
                for tx in ox..ex {
                    v.push(mp.get(&TileCoord { tx, ty }).map_or(NONE, |r| r[0]));
                }
            }
            v
        };
        let maps = match map {
            Some(m) => self.eval(m, &layer, level, tiles),
            None => vec![NO_TILE; tiles.len()],
        };
        // input at the same place (mix; black outside its format)
        let inside: Vec<TileCoord> = tiles.iter().copied().filter(|t| t.tx < sgx && t.ty < sgy).collect();
        let base_in = self.eval(inp, RGBA, level, &inside);
        let base_of: HashMap<TileCoord, TileRef> = inside.into_iter().zip(base_in).collect();
        let masks = match inputs.get(2).copied().flatten() {
            Some(mk) => self.eval_mask(mask_ch, mk, level, tiles),
            None => vec![NO_TILE; tiles.len()],
        };
        let f = |v: f32| v.to_bits();
        let mut blk = vec![0u32; STMAP_HDR];
        blk[0] = map.is_some() as u32;
        blk[1] = float as u32;
        blk[2] = p.u_index.min(3);
        blk[3] = p.v_index.min(3);
        blk[4] = p.t_up as u32;
        blk[5] = filter;
        blk[6] = p.mask_invert as u32;
        blk[7] = f(p.mix.clamp(0.0, 1.0));
        blk[8] = f(sw as f32);
        blk[9] = f(sh as f32);
        blk[10] = f((1u32 << level) as f32);
        blk[11] = STMAP_HDR as u32;
        blk[12] = slw;
        blk[13] = slh;
        blk.extend(table);
        let Some(off) = self.push_aux(&blk) else { return out };
        let mut jobs = Vec::with_capacity(tiles.len());
        for (i, tc) in tiles.iter().enumerate() {
            let Some(r) = self.alloc_ref(key_of(*tc), false) else { continue };
            let mut j = Job::new(r[0], level, *tc, lw, lh, [0.0; 16]);
            j.a[0] = maps[i][0];
            j.a[1] = maps[i][1];
            j.a[4] = base_of.get(tc).map_or(NONE, |r| r[0]);
            j.b[4] = masks[i][0];
            j.pad2 = off;
            jobs.push(j);
            out[i] = r;
        }
        self.dispatch(Kernel::STMap, &jobs);
        out
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn positions() {
        let p = STMapParams::default();
        // centre of pixel (0, 0) at the top left of a 100 × 50 image: s = 0.005, t = 0.99
        let q = p.source_pos([0.005, 0.99, 0.0, 1.0], 100, 50).unwrap();
        assert!((q[0] - 0.5).abs() < 1e-5 && (q[1] - 0.5).abs() < 1e-4, "{q:?}");
        let q = STMapParams { t_up: false, u_index: 2, v_index: 0, ..p.clone() }.source_pos([0.25, 0.0, 0.5, 0.0], 100, 50).unwrap();
        assert_eq!(q, [50.0, 12.5]);
        assert!(p.source_pos([f32::NAN, 0.0, 0.0, 0.0], 10, 10).is_none());
    }
}
