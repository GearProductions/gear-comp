//! `k_glow`, `k_glow_extract`: the Glow node.
use super::px::*;
use super::Cx;
use crate::Job;
use adam_core::TILE;

fn std_screen(a: f32, b: f32) -> f32 {
    if a <= 1.0 && b <= 1.0 {
        a + b - a * b
    } else {
        a.max(b)
    }
}

/// `k_glow`: the octaves (bilinear in their blurred tiles) weighted and added, blended onto the
/// source, mask and mix.
pub(super) fn glow_tile(j: &Job, cx: &Cx, out: &mut [u32]) {
    let aux = cx.aux;
    let src_t = cx.tile(j.a[4]);
    let mask_t = cx.tile(j.b[4]);
    let pix = (1u32 << j.level) as f32;
    let o = j.pad2;
    let n = ax(aux, o);
    let glow_only = ax(aux, o + 1) != 0;
    let op = ax(aux, o + 2);
    let mix_ = clampf(axf(aux, o + 3), 0.0, 1.0);
    let invert = ax(aux, o + 4) == 1;
    // per octave: its blurred tiles, weights, 2^level
    let oct: Vec<(TileTable, [f32; 3], f32)> = (0..n.min(64))
        .map(|k| {
            let b = o + 5 + 7 * k;
            (
                TileTable::new(cx, ax(aux, b), ax(aux, b + 5), ax(aux, b + 6)),
                [axf(aux, b + 1), axf(aux, b + 2), axf(aux, b + 3)],
                (1u32 << ax(aux, b + 4).min(31)) as f32,
            )
        })
        .collect();
    per_pixel(out, |x, y| {
        let src = load_or(src_t, x, y, [0.0; 4]);
        let px0 = [((j.tx * TILE + x) as f32 + 0.5) * pix, ((j.ty * TILE + y) as f32 + 0.5) * pix];
        let mut g = [0f32; 3];
        for (tab, wgt, lk) in &oct {
            let s = tab.bilinear([px0[0] / lk, px0[1] / lk]);
            for c in 0..3 {
                g[c] += s[c] * wgt[c];
            }
        }
        let a = [g[0], g[1], g[2], 0.0];
        let res: V4 = if glow_only {
            a
        } else if op == 0 {
            std::array::from_fn(|c| src[c] + a[c])
        } else if op == 1 {
            std::array::from_fn(|c| std_screen(a[c], src[c]))
        } else {
            std::array::from_fn(|c| (a[c] * a[c] + src[c] * src[c]).sqrt())
        };
        let mut m = 1.0;
        if let Some(mt) = mask_t {
            m = clampf(load(mt, x, y)[3], 0.0, 1.0);
            if invert {
                m = 1.0 - m;
            }
        }
        mix4(src, res, mix_ * m)
    });
}

/// `k_glow_extract`: brightness max(R, G, B), soft relative threshold keeping the energy, glow
/// saturation around Rec.709 luminance; alpha 0. p[3] > 0.5: the image as is.
pub(super) fn glow_extract_tile(j: &Job, cx: &Cx, out: &mut [u32]) {
    let src_t = cx.tile(j.a[4]);
    let identity = j.p[3] > 0.5;
    let thr = j.p[0].max(0.0);
    let knee = (thr * clampf(j.p[1], 0.0, 1.0)).max(1e-4);
    let sat = j.p[2];
    per_pixel(out, |x, y| {
        let c = load_or(src_t, x, y, [0.0; 4]);
        if identity {
            return c;
        }
        let mut rgb = [c[0].max(0.0), c[1].max(0.0), c[2].max(0.0)];
        let br = rgb[0].max(rgb[1].max(rgb[2]));
        let mut soft = clampf(br - thr + knee, 0.0, 2.0 * knee);
        soft = soft * soft / (4.0 * knee);
        let contrib = clampf(soft.max(br - thr) / br.max(1e-4), 0.0, 1.0);
        for v in &mut rgb {
            *v *= contrib;
        }
        let l = 0.2126 * rgb[0] + 0.7152 * rgb[1] + 0.0722 * rgb[2];
        [(l + (rgb[0] - l) * sat).max(0.0), (l + (rgb[1] - l) * sat).max(0.0), (l + (rgb[2] - l) * sat).max(0.0), 0.0]
    });
}
