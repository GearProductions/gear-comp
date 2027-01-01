//! Pixel access shared by the kernels: half tiles, the 3 × 3 neighbourhood, aux words, tile tables
//! (the helpers of kernels.wgsl under the same names).
use super::Cx;
use crate::{Job, NONE};
use adam_core::TILE;
use rayon::prelude::*;

/// Every half's f32 value, by its bits: a lookup instead of a conversion call per value (the
/// same values; 256 KB, kept in the processor's cache by the kernels that read many pixels).
static HALF_F32: std::sync::LazyLock<Box<[f32; 65536]>> = std::sync::LazyLock::new(|| {
    let mut t = Box::new([0f32; 65536]);
    for (b, v) in t.iter_mut().enumerate() {
        *v = half::f16::from_bits(b as u16).to_f32();
    }
    t
});

/// The f32 value of the half in the low 16 bits of `w`.
#[inline]
pub(super) fn half_f32(w: u32) -> f32 {
    HALF_F32[(w & 0xffff) as usize]
}

/// Pixel (x, y) of a half tile (two words per pixel: [R|G] [B|A]).
#[inline]
pub(super) fn load(words: &[u32], x: u32, y: u32) -> [f32; 4] {
    let i = ((y * TILE + x) * 2) as usize;
    let (rg, ba) = (words[i], words[i + 1]);
    [half_f32(rg), half_f32(rg >> 16), half_f32(ba), half_f32(ba >> 16)]
}

/// The largest half: a value past it is stored as it (`half_sat`), not as an infinity.
pub(super) const HALF_MAX: f32 = 65504.0;

/// `half_sat` of kernels.wgsl: held to ±`HALF_MAX` before it becomes a half (a NaN stays one).
#[inline(always)]
pub(super) fn half_sat(c: f32) -> f32 {
    c.clamp(-HALF_MAX, HALF_MAX)
}

#[inline]
pub(super) fn pack(v: [f32; 4]) -> (u32, u32) {
    let h = |c: f32| half::f16::from_f32(half_sat(c)).to_bits() as u32;
    (h(v[0]) | h(v[1]) << 16, h(v[2]) | h(v[3]) << 16)
}

/// `sample_nb` of kernels.wgsl: pixel (gx, gy) of the level, clamped to the image, from the 3 × 3
/// tiles around (tx, ty); black outside them or where a tile is missing.
#[inline]
pub(super) fn sample_nb(nb: &[Option<&[u32]>; 9], tx: u32, ty: u32, w: u32, h: u32, gx: i32, gy: i32) -> [f32; 4] {
    let cx = gx.max(0).min(w as i32 - 1) as u32;
    let cy = gy.max(0).min(h as i32 - 1) as u32;
    let (ttx, tty) = (cx / TILE, cy / TILE);
    let dx = ttx as i32 - tx as i32 + 1;
    let dy = tty as i32 - ty as i32 + 1;
    if !(0..=2).contains(&dx) || !(0..=2).contains(&dy) {
        return [0.0; 4];
    }
    match nb[(dy * 3 + dx) as usize] {
        Some(words) => load(words, cx - ttx * TILE, cy - tty * TILE),
        None => [0.0; 4],
    }
}

pub(super) type V4 = [f32; 4];

#[inline]
pub(super) fn store(out: &mut [u32], x: u32, y: u32, v: V4) {
    let i = ((y * TILE + x) * 2) as usize;
    let (a, b) = pack(v);
    out[i] = a;
    out[i + 1] = b;
}

/// Rows of a tile computed by one task: a dispatch of a few tiles still keeps every core busy
/// (lavapipe spreads its workgroups over them all).
pub(super) const BAND: u32 = 16;

/// Every pixel of the tile through `f(x, y)`, bands of rows in parallel.
#[inline]
pub(super) fn per_pixel(out: &mut [u32], f: impl Fn(u32, u32) -> V4 + Sync) {
    // each row stored with one conversion (several values per instruction)
    per_row(out, |y, row| {
        for (x, p) in row.iter_mut().enumerate() {
            *p = f(x as u32, y);
        }
    });
}

/// `load_or` of kernels.wgsl: pixel (x, y) of a tile, `d` without one.
#[inline]
pub(super) fn load_or(t: Option<&[u32]>, x: u32, y: u32, d: V4) -> V4 {
    t.map_or(d, |w| load(w, x, y))
}

/// An aux word (0 beyond what was written, where the shader would read stale data).
#[inline]
pub(super) fn ax(aux: &[u32], i: u32) -> u32 {
    aux.get(i as usize).copied().unwrap_or(0)
}

#[inline]
pub(super) fn axf(aux: &[u32], i: u32) -> f32 {
    f32::from_bits(ax(aux, i))
}

/// A word of the mesh buffer (`geo[i]` of kernels.wgsl; 0 beyond what was written).
#[inline]
pub(super) fn gx(geo: &[u32], i: u32) -> u32 {
    geo.get(i as usize).copied().unwrap_or(0)
}

/// `g_f`: a float of the mesh buffer.
#[inline]
pub(super) fn gxf(geo: &[u32], i: u32) -> f32 {
    f32::from_bits(gx(geo, i))
}

#[inline]
pub(super) fn mix1(a: f32, b: f32, t: f32) -> f32 {
    a * (1.0 - t) + b * t
}

#[inline]
pub(super) fn mix4(a: V4, b: V4, t: f32) -> V4 {
    std::array::from_fn(|i| mix1(a[i], b[i], t))
}

/// `mask_at`: the mask tile's alpha clamped to 0..1 (inverted when `invert` > 0.5), 1 without one.
#[inline]
pub(super) fn mask_at(t: Option<&[u32]>, x: u32, y: u32, invert: f32) -> f32 {
    let Some(w) = t else { return 1.0 };
    let m = clampf(load(w, x, y)[3], 0.0, 1.0);
    if invert > 0.5 {
        1.0 - m
    } else {
        m
    }
}

/// WGSL `clamp`: min(max(x, lo), hi).
#[inline]
pub(super) fn clampf(x: f32, lo: f32, hi: f32) -> f32 {
    x.max(lo).min(hi)
}

/// A tile table of the aux data (`src_texel` of kernels.wgsl: [first tile x, y, columns, rows,
/// then the slots]) resolved to the tiles, for an image of w × h.
pub(super) struct TileTable<'a> {
    pub(super) x0: i32,
    pub(super) y0: i32,
    pub(super) nx: i32,
    pub(super) ny: i32,
    pub(super) w: u32,
    pub(super) h: u32,
    pub(super) tiles: Vec<Option<&'a [u32]>>,
}

impl<'a> TileTable<'a> {
    pub(super) fn new(cx: &Cx<'a>, tab: u32, w: u32, h: u32) -> Self {
        let aux = cx.aux;
        if tab == NONE {
            return Self { x0: 0, y0: 0, nx: 0, ny: 0, w, h, tiles: Vec::new() };
        }
        let (nx, ny) = (ax(aux, tab + 2).min(4096) as i32, ax(aux, tab + 3).min(4096) as i32);
        // never more slots than the aux data holds (a stray offset must not allocate millions)
        let n = ((nx * ny) as usize).min(aux.len().saturating_sub(tab as usize + 4));
        let tiles = (0..n as u32).map(|k| cx.tile(ax(aux, tab + 4 + k))).collect();
        Self { x0: ax(aux, tab) as i32, y0: ax(aux, tab + 1) as i32, nx, ny, w, h, tiles }
    }

    /// Pixel (x, y) clamped to the image; black outside the table or where a tile is missing.
    #[inline]
    pub(super) fn texel(&self, x: i32, y: i32) -> V4 {
        let cx = x.max(0).min(self.w as i32 - 1) as u32;
        let cy = y.max(0).min(self.h as i32 - 1) as u32;
        let (tx, ty) = (cx / TILE, cy / TILE);
        let (dx, dy) = (tx as i32 - self.x0, ty as i32 - self.y0);
        if dx < 0 || dy < 0 || dx >= self.nx || dy >= self.ny {
            return [0.0; 4];
        }
        load_or(self.tiles.get((dy * self.nx + dx) as usize).copied().flatten(), cx - tx * TILE, cy - ty * TILE, [0.0; 4])
    }

    /// `src_bilinear`: q at the table's level (pixel centres at +0.5).
    #[inline]
    pub(super) fn bilinear(&self, q: [f32; 2]) -> V4 {
        let f = [q[0] - 0.5, q[1] - 0.5];
        let i0 = [f[0].floor(), f[1].floor()];
        let t = [f[0] - i0[0], f[1] - i0[1]];
        let (x, y) = (i0[0] as i32, i0[1] as i32);
        let a = mix4(self.texel(x, y), self.texel(x + 1, y), t[0]);
        let b = mix4(self.texel(x, y + 1), self.texel(x + 1, y + 1), t[0]);
        mix4(a, b, t[1])
    }
}

// ------------------------------------------------- shared by several kernels --

/// `sstep` (smoothstep with any edge order).
#[inline]
pub(super) fn sstep(e0: f32, e1: f32, x: f32) -> f32 {
    let t = clampf((x - e0) / (e1 - e0), 0.0, 1.0);
    t * t * (3.0 - 2.0 * t)
}

/// `rw_load_f`: pixel (x, y) of a float image kept in a slot pair (rg in `a`, ba in `b`, one f32
/// per word); a missing slot reads 0.
#[inline]
pub(super) fn load_f(a: Option<&[u32]>, b: Option<&[u32]>, x: u32, y: u32) -> V4 {
    let i = ((y * TILE + x) * 2) as usize;
    let w = |t: Option<&[u32]>, k: usize| t.map_or(0.0, |t| f32::from_bits(t[i + k]));
    [w(a, 0), w(a, 1), w(b, 0), w(b, 1)]
}

/// `rw_store_f`: pixel (x, y) of a float output, rg in `out` (j.out), ba in `out2` (j.pad2).
#[inline]
pub(super) fn store_f(out: &mut [u32], out2: Option<&mut [u32]>, x: u32, y: u32, v: V4) {
    let i = ((y * TILE + x) * 2) as usize;
    out[i] = v[0].to_bits();
    out[i + 1] = v[1].to_bits();
    if let Some(o) = out2 {
        o[i] = v[2].to_bits();
        o[i + 1] = v[3].to_bits();
    }
}

/// Every pixel through `f(x, y)` into a float output (rg in `out`, ba in `out2`), bands of rows
/// in parallel; `out2` None: only rg is written (the WGSL's writes to a NONE slot go nowhere).
pub(super) fn per_pixel_f(out: &mut [u32], out2: Option<&mut [u32]>, f: impl Fn(u32, u32) -> V4 + Sync) {
    let band = (TILE * BAND * 2) as usize;
    let rows = |b: usize, rg: &mut [u32], mut ba: Option<&mut [u32]>| {
        for r in 0..BAND {
            let y = b as u32 * BAND + r;
            for x in 0..TILE {
                store_f(rg, ba.as_deref_mut(), x, r, f(x, y));
            }
        }
    };
    match out2 {
        Some(o2) => out.par_chunks_mut(band).zip(o2.par_chunks_mut(band)).enumerate().for_each(|(b, (rg, ba))| rows(b, rg, Some(ba))),
        None => out.par_chunks_mut(band).enumerate().for_each(|(b, rg)| rows(b, rg, None)),
    }
}

/// `nb_index`: for pixel (gx, gy) of the level clamped to the image, the index of its tile among
/// the job's 3 × 3 (a[k], b[k]; dy * 3 + dx, outside 0..=8 when beyond them) and its x, y there.
#[inline]
pub(super) fn nb_index(j: &Job, gx: i32, gy: i32) -> (i32, i32, i32) {
    let t = TILE as i32;
    let cx = gx.max(0).min(j.w as i32 - 1);
    let cy = gy.max(0).min(j.h as i32 - 1);
    let dx = cx / t - j.tx as i32 + 1;
    let dy = cy / t - j.ty as i32 + 1;
    (dy * 3 + dx, cx - (cx / t) * t, cy - (cy / t) * t)
}

/// `hs_in`: pixel (x, y) of an input, float (slot pair) when `f` > 0.5, else half; black without one.
#[inline]
pub(super) fn hs_in(cx: &Cx, s0: u32, s1: u32, f: f32, x: u32, y: u32) -> V4 {
    let Some(t0) = cx.tile(s0) else { return [0.0; 4] };
    if f > 0.5 {
        return load_f(Some(t0), cx.tile(s1), x, y);
    }
    load(t0, x, y)
}

/// `ex_layer`: pixel (x, y) of a layer, half, or float when `fl` (rg in s0, ba in s1, 0 without
/// s1); black without s0.
#[inline]
pub(super) fn ex_layer(cx: &Cx, s0: u32, s1: u32, fl: bool, x: u32, y: u32) -> V4 {
    let Some(t0) = cx.tile(s0) else { return [0.0; 4] };
    if !fl {
        return load(t0, x, y);
    }
    let i = ((y * TILE + x) * 2) as usize;
    let mut v = [f32::from_bits(t0[i]), f32::from_bits(t0[i + 1]), 0.0, 0.0];
    if let Some(t1) = cx.tile(s1) {
        v[2] = f32::from_bits(t1[i]);
        v[3] = f32::from_bits(t1[i + 1]);
    }
    v
}

/// `op_exposure`: × 2^ev.
#[inline]
pub(super) fn op_exposure(c: [f32; 3], ev: f32) -> [f32; 3] {
    let k = ev.exp2();
    [c[0] * k, c[1] * k, c[2] * k]
}

/// Every row of the tile through `f(y, row)`, which fills the row's TILE pixels, bands of rows in
/// parallel: for kernels that hoist what a row of pixels shares (a row's y, a list of what can
/// reach it) out of the pixel loop, or run their loops over the row's pixels (which the compiler
/// can then vectorise). Each row is converted to halves at once (`store_row`).
pub(super) fn per_row(out: &mut [u32], f: impl Fn(u32, &mut [V4]) + Sync) {
    out.par_chunks_mut((TILE * BAND * 2) as usize).enumerate().for_each(|(b, rows)| {
        let mut row = vec![[0f32; 4]; TILE as usize];
        for r in 0..BAND {
            f(b as u32 * BAND + r, &mut row);
            store_row(rows, r, &row);
        }
    });
}

/// Row y of a half tile into `row` (TILE pixels), the whole row converted at once (the
/// processor's half conversions, several values per instruction; the same values as `load`).
#[inline]
pub(super) fn load_row(words: &[u32], y: u32, row: &mut [V4]) {
    use half::slice::HalfFloatSliceExt;
    let base = (y * TILE * 2) as usize;
    let mut h = [half::f16::ZERO; (TILE * 4) as usize];
    for (k, w) in words[base..base + (TILE * 2) as usize].iter().enumerate() {
        h[2 * k] = half::f16::from_bits(*w as u16);
        h[2 * k + 1] = half::f16::from_bits((*w >> 16) as u16);
    }
    h.convert_to_f32_slice(row[..TILE as usize].as_flattened_mut());
}

/// `load_row`, or `d` in every pixel without a tile.
#[inline]
pub(super) fn load_row_or(t: Option<&[u32]>, y: u32, row: &mut [V4], d: V4) {
    match t {
        Some(w) => load_row(w, y, row),
        None => row[..TILE as usize].fill(d),
    }
}

/// Row y of a half tile from `row` (TILE pixels), converted at once (as `store` rounds).
#[inline]
pub(super) fn store_row(out: &mut [u32], y: u32, row: &[V4]) {
    use half::slice::HalfFloatSliceExt;
    let mut h = [half::f16::ZERO; (TILE * 4) as usize];
    let mut sat = [0f32; (TILE * 4) as usize];
    for (s, c) in sat.iter_mut().zip(row[..TILE as usize].as_flattened()) {
        *s = half_sat(*c);
    }
    h.convert_from_f32_slice(&sat);
    let base = (y * TILE * 2) as usize;
    for (k, w) in out[base..base + (TILE * 2) as usize].iter_mut().enumerate() {
        *w = h[2 * k].to_bits() as u32 | (h[2 * k + 1].to_bits() as u32) << 16;
    }
}

impl<'a> TileTable<'a> {
    /// The tile at (tx, ty) of the level; None outside the table or where it has none.
    #[inline]
    pub(super) fn tile_at(&self, tx: i32, ty: i32) -> Option<&'a [u32]> {
        let (dx, dy) = (tx - self.x0, ty - self.y0);
        if dx < 0 || dy < 0 || dx >= self.nx || dy >= self.ny {
            return None;
        }
        self.tiles.get((dy * self.nx + dx) as usize).copied().flatten()
    }
}

/// WGSL's built-in `smoothstep`, as lavapipe's compiler expands it: t × (t × (3 − 2t)), not
/// (t × t) × (3 − 2t) (the kernels' own `sstep`); the other order is a half's last bit off here
/// and there.
#[inline]
pub(super) fn smoothstep(e0: f32, e1: f32, x: f32) -> f32 {
    let t = clampf((x - e0) / (e1 - e0), 0.0, 1.0);
    t * (t * (3.0 - 2.0 * t))
}

#[cfg(test)]
mod tests {
    use super::*;

    /// A value past the half range is stored as the largest half, 65504, as the card stores it: it
    /// became an infinity, which a blur or a grade below spread (infinity − infinity is NaN). A NaN
    /// stays a NaN.
    #[test]
    fn values_past_the_half_range_saturate() {
        let mut t = vec![0u32; (TILE * TILE * 2) as usize];
        store(&mut t, 3, 4, [1e5, -1e5, f32::INFINITY, 1.0]);
        assert_eq!(load(&t, 3, 4), [65504.0, -65504.0, 65504.0, 1.0]);
        store(&mut t, 0, 0, [f32::NAN, 0.5, 65504.0, -2.0]);
        let v = load(&t, 0, 0);
        assert!(v[0].is_nan() && v[1..] == [0.5, 65504.0, -2.0], "{v:?}");
        let mut row = vec![[0f32; 4]; TILE as usize];
        row[5] = [1e6, -7e4, f32::NEG_INFINITY, 2.0];
        store_row(&mut t, 2, &row);
        let mut back = vec![[0f32; 4]; TILE as usize];
        load_row(&t, 2, &mut back);
        assert_eq!(back[5], [65504.0, -65504.0, -65504.0, 2.0]);
    }
}
