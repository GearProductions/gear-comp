//! `k_light_mix` (Light Mix, a second output for a float layer), `k_relight` (Relight),
//! `k_lobe_light` and `k_lobe_rebuild` (the light of a lobe and the lobe rebuilt from it).
use super::color::{dot3, per_px, px_of, wpow, V3};
use super::px::*;
use super::vmath;
use super::Cx;
use crate::{Job, NONE, TILE};

/// The second output of `k_light_mix`: j.pad2 when its output is float (p[0]), none otherwise.
pub(super) fn light_mix_second(j: &Job) -> u32 {
    if j.p[0] > 0.5 {
        j.pad2
    } else {
        NONE
    }
}

/// `k_light_mix`: the sum of the light passes × their gain, the alpha of the layer made (a[4],
/// a[5]; float with p[1]); aux at a[6]: n, then per light gain rgb and float flag; at a[7] the
/// lights' slot pairs for this tile. Float output (p[0]): rg in out, ba in pad2.
pub(super) fn light_mix_tile(j: &Job, cx: &Cx, out: &mut [u32], out2: Option<&mut [u32]>) {
    let aux = cx.aux;
    let base = j.a[6];
    // the lights the aux data holds (the WGSL reads n of them; more would read past the data)
    let room = (aux.len() as u64).saturating_sub(base as u64 + 1) / 4;
    let n = (ax(aux, base) as u64).min(room) as u32;
    // per light: its tiles (resolved once), float, gain
    #[allow(clippy::type_complexity)]
    let lights: Vec<(Option<&[u32]>, Option<&[u32]>, bool, V3)> = (0..n)
        .map(|k| {
            let h = base + 1 + k * 4;
            let gain = [axf(aux, h), axf(aux, h + 1), axf(aux, h + 2)];
            let s = j.a[7].wrapping_add(2 * k);
            (cx.tile(ax(aux, s)), cx.tile(ax(aux, s.wrapping_add(1))), ax(aux, h + 3) as f32 > 0.5, gain)
        })
        .collect();
    let (own0, own1, own_f) = (cx.tile(j.a[4]), cx.tile(j.a[5]), j.p[1] > 0.5);
    // `hs_in` on resolved tiles
    let pass = |t0: Option<&[u32]>, t1: Option<&[u32]>, f: bool, x: u32, y: u32| -> V4 {
        match t0 {
            None => [0.0; 4],
            Some(t) if f => load_f(Some(t), t1, x, y),
            Some(t) => load(t, x, y),
        }
    };
    let px = |x: u32, y: u32| -> V4 {
        let mut s = [0.0f32; 3];
        for &(t0, t1, f, gain) in &lights {
            let v = pass(t0, t1, f, x, y);
            for c in 0..3 {
                s[c] += v[c] * gain[c];
            }
        }
        let a = pass(own0, own1, own_f, x, y)[3];
        [s[0], s[1], s[2], a]
    };
    if j.p[0] > 0.5 {
        per_pixel_f(out, out2, px)
    } else {
        per_pixel(out, px)
    }
}

/// `rl_pass`: a pass, float (slot pair s0, s1) when f and s1 is a slot, half otherwise.
#[inline]
fn rl_pass(t0: Option<&[u32]>, t1: Option<&[u32]>, pair: bool, x: u32, y: u32) -> V4 {
    match t0 {
        None => [0.0; 4],
        Some(t) if pair => load_f(Some(t), t1, x, y),
        Some(t) => load(t, x, y),
    }
}

#[inline]
fn sub3(a: V3, b: V3) -> V3 {
    [a[0] - b[0], a[1] - b[1], a[2] - b[2]]
}

/// WGSL `normalize`: v × inverseSqrt(dot(v, v)).
#[inline]
fn normalize(v: V3) -> V3 {
    let k = 1.0 / dot3(v, v).sqrt();
    [v[0] * k, v[1] * k, v[2] * k]
}

/// `rl_hollow`: the share of the points around (x, y) that stand in front of its position `q` and
/// normal `n`, within `reach`; the offsets and the tiles read in aux at `t`.
#[allow(clippy::too_many_arguments)]
fn hollow(j: &Job, cx: &Cx, t: u32, x: u32, y: u32, q: V3, n: V3, reach: f32) -> f32 {
    const SAMPLES: u32 = 48;
    let aux = cx.aux;
    let turn = t + ((y & 3) * 4 + (x & 3)) * SAMPLES * 2;
    let tab = t + 16 * SAMPLES * 2;
    let [ox, oy, nx, ny] = [0, 1, 2, 3].map(|k| ax(aux, tab + k) as i32);
    let mut o = 0.0f32;
    for i in 0..SAMPLES {
        let sx = x as i32 + ax(aux, turn + i * 2) as i32;
        let sy = y as i32 + ax(aux, turn + i * 2 + 1) as i32;
        if sx < 0 || sy < 0 || sx >= j.w as i32 || sy >= j.h as i32 {
            continue;
        }
        let (sx, sy) = (sx as u32, sy as u32);
        let (dx, dy) = ((sx / TILE) as i32 - ox, (sy / TILE) as i32 - oy);
        if dx < 0 || dy < 0 || dx >= nx || dy >= ny {
            continue;
        }
        let e = tab + 4 + (dy * nx + dx) as u32 * 4;
        let (lx, ly) = (sx % TILE, sy % TILE);
        let pass = |k: u32, float: f32| -> V3 {
            let (a, b) = (ax(aux, e + k), ax(aux, e + k + 1));
            let v = rl_pass(cx.tile(a), cx.tile(b), float > 0.5 && b != NONE, lx, ly);
            [v[0], v[1], v[2]]
        };
        let m = pass(0, j.p[1]);
        if dot3(m, m).sqrt() <= 0.05 {
            continue;
        }
        let v = sub3(pass(2, j.p[2]), q);
        let m = dot3(v, v).sqrt() + 1e-9;
        o += (dot3([v[0] / m, v[1] / m, v[2] / m], n) - 0.12).max(0.0) * (1.0 - sstep(reach * 0.5, reach * 2.0, m));
    }
    (o / SAMPLES as f32 * 2.4).clamp(0.0, 1.0)
}

/// `k_relight`: one light added from the N (a[1], b[1]) and P (a[2], b[2]) passes to the image
/// a[0], the albedo a[3], b[3] (none: the image), each float with p[1], p[2], p[3]; p[0] the
/// light (0 directional, 1 point, 2 spot), p[4] camera known, p[5] the light alone, p[6] the light
/// added, p[7] the relief (the image multiplied); the light's settings in aux at pad2.
pub(super) fn relight_tile(j: &Job, cx: &Cx, out: &mut [u32]) {
    let aux = cx.aux;
    let o = j.pad2;
    let f = |k: u32| axf(aux, o.wrapping_add(k));
    let f3 = |k: u32| -> V3 { [f(k), f(k + 1), f(k + 2)] };
    let (col, lpos, ld, cam) = (f3(0), f3(3), f3(6), f3(9));
    let (cone_out, cone_in, fref, wrap, spec, shin) = (f(12), f(13), f(14), f(15), f(16), f(17));
    let kind = (j.p[0] + 0.5) as u32;
    let tiles = |k: usize, fl: f32| (cx.tile(j.a[k]), cx.tile(j.b[k]), fl > 0.5 && j.b[k] != NONE);
    let (n0, n1, nf) = tiles(1, j.p[1]);
    let (p0, p1, pf) = tiles(2, j.p[2]);
    let (a0, a1, af) = tiles(3, j.p[3]);
    let has_alb = j.a[3] != NONE;
    let st = cx.tile(j.a[0]);
    let specular = j.p[4] > 0.5 && spec > 0.0;
    let light_only = j.p[5] > 0.5;
    let (add_light, relief) = (j.p[6] >= 0.5, j.p[7] > 0.5);
    let (shape, edges, width, glass, edge_col) = (f(18), f(19), f(20), f(21), f3(22));
    let (hollows, reach, reach_far) = (f(25), f(26), f(27));
    per_pixel(out, |x, y| {
        let src = load_or(st, x, y, [0.0; 4]).map(half_sat);
        let nr = rl_pass(n0, n1, nf, x, y);
        let nraw = [nr[0], nr[1], nr[2]];
        let mut lit = [0.0f32; 3];
        let mut base = [src[0], src[1], src[2]];
        let nl = dot3(nraw, nraw).sqrt();
        if nl > 1e-6 {
            let n = [nraw[0] / nl, nraw[1] / nl, nraw[2] / nl];
            let pp = rl_pass(p0, p1, pf, x, y);
            let pos = [pp[0], pp[1], pp[2]];
            let mut l = ld;
            let mut atten = 1.0f32;
            let mut cone = 1.0f32;
            if kind != 0 {
                let v = sub3(lpos, pos);
                let dist = dot3(v, v).sqrt();
                let dm = dist.max(1e-9);
                l = [v[0] / dm, v[1] / dm, v[2] / dm];
                if fref > 0.0 {
                    let dd = dist.max(fref * 0.05);
                    atten = (fref * fref) / (dd * dd);
                }
                if kind == 2 {
                    cone = sstep(cone_out, cone_in, dot3([-l[0], -l[1], -l[2]], ld));
                    atten *= cone;
                }
            }
            let ndl = dot3(n, l);
            let diff = ((ndl + wrap) / (1.0 + wrap)).max(0.0);
            let alb = if has_alb {
                let a = rl_pass(a0, a1, af, x, y);
                [a[0], a[1], a[2]]
            } else {
                [src[0], src[1], src[2]]
            };
            lit = std::array::from_fn(|c| alb[c] * diff * col[c] * atten);
            // specular (normalized Blinn-Phong), seen from the camera
            if specular && ndl > 0.0 {
                let vd = normalize(sub3(cam, pos));
                let hv = normalize([l[0] + vd[0], l[1] + vd[1], l[2] + vd[2]]);
                let pw = wpow(dot3(n, hv).max(0.0), shin);
                for c in 0..3 {
                    lit[c] += col[c] * atten * spec * pw * (shin + 8.0) / 25.1327;
                }
            }
            if !add_light {
                lit = [0.0; 3];
            }
            // relief: the image itself multiplied (relight.rs)
            if relief && nl > 0.05 {
                let there = sstep(0.05, 0.6, nl);
                let room = 1.0 - sstep(0.45, 1.2, src[0].max(src[1].max(src[2])));
                let mut stops = shape * (ndl * 0.9 - 0.25) * cone;
                if stops > 0.0 {
                    stops *= room;
                }
                let away = sub3(cam, pos);
                let dist = dot3(away, away).sqrt();
                if hollows != 0.0 {
                    let reach = (reach + reach_far * dist).max(1e-9);
                    stops -= hollows * 1.6 * hollow(j, cx, o + 28, j.tx * TILE + x, j.ty * TILE + y, pos, n, reach);
                }
                let mut rim = 0.0f32;
                if edges != 0.0 {
                    let dm = dist.max(1e-9);
                    let turned = (1.0 - dot3(n, [away[0] / dm, away[1] / dm, away[2] / dm]).abs()).clamp(0.0, 1.0);
                    rim = edges * wpow(turned, width) * there * room;
                }
                let k = vmath::exp2(stops * there) * (1.0 + rim * (1.0 - glass));
                base = std::array::from_fn(|c| src[c] * k + edge_col[c] * rim * glass * (0.02 + 0.6 * src[c]));
            }
        }
        if light_only {
            [lit[0], lit[1], lit[2], src[3]]
        } else {
            [base[0] + lit[0], base[1] + lit[1], base[2] + lit[2], src[3]]
        }
    });
}

/// Albedo below which the light is taken as it is (the division would be unstable).
const ALBEDO_EPS: f32 = 1e-4;

/// `k_lobe_light`: (direct a[0] + indirect a[1]) ÷ the original albedo a[2] where it is above
/// ALBEDO_EPS; the alpha of the direct.
pub(super) fn lobe_light_tile(j: &Job, cx: &Cx, out: &mut [u32]) {
    per_px(out, [cx.tile(j.a[0]), cx.tile(j.a[1]), cx.tile(j.a[2])], |x, [dt, it, at]| {
        let d = px_of(dt, x, [0.0; 4]);
        let i = px_of(it, x, [0.0; 4]);
        let al = px_of(at, x, [1.0; 4]);
        let l: V3 = std::array::from_fn(|c| {
            let s = d[c] + i[c];
            if al[c] > ALBEDO_EPS {
                s / al[c]
            } else {
                s
            }
        });
        [l[0], l[1], l[2], d[3]]
    });
}

/// `k_lobe_rebuild`: the light a[0] × the retouched albedo a[1]; the light's alpha.
pub(super) fn lobe_rebuild_tile(j: &Job, cx: &Cx, out: &mut [u32]) {
    per_px(out, [cx.tile(j.a[0]), cx.tile(j.a[1])], |x, [lt, at]| {
        let l = px_of(lt, x, [0.0; 4]);
        let ar = px_of(at, x, [1.0; 4]);
        [l[0] * ar[0], l[1] * ar[1], l[2] * ar[2], l[3]]
    });
}
