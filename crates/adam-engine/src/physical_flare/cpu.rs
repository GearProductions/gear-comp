//! The camera's post effects on the CPU: flare and bloom / glare, the
//! GPU passes of `gear_pt::post` (and their shaders) one for one, from the
//! same setup (`gear_pt::post::flare_params`, `bloom_transfer`, `Layout`),
//! so a CPU render gets the same ghosts and glare as a GPU render.
//!
//! Passes: resolve the beauty (camera gain, natural vignetting); flare:
//! image pyramid -> sources (flare_sources.comp) -> each source's light
//! (flare_patch.comp) -> per source, the ray grids of every ghost and band
//! (flare_trace.comp), their bounds and convolution grids (flare_bbox,
//! flare_layout), the kernels drawn from the traced meshes (flare.vert /
//! .frag), the light rasterised at each ghost's scale (flare_pack), an FFT
//! convolution (fft, flare_mul), the result drawn onto the image
//! (flare_ghost); bloom: downsample into the FFT grids, FFT, x the lens's
//! transfer function (post_mul), inverse FFT; composite (post_composite).

use super::camera::Camera;
use super::optics::Otf;
use super::setup::{bloom_transfer, flare_params, FlareParams, Layout, FLARE_BANDS, FLARE_MAX_SOURCES, FLARE_N, FLARE_SCENE_SLOTS};
use glam::{Vec2, Vec3, Vec4};
use rayon::prelude::*;

/// Light patch per image source (flare.glsl PATCH_P).
const PATCH_P: usize = 256;
const SURF_STOP: u32 = 1;
const SURF_COATED: u32 = 2;

type C = [f32; 2];

/// What the post effects produce: the image (linear, camera gain and
/// vignetting applied, alpha), and the bloom and flare AOVs.
pub struct PostOutput {
    pub image: Vec<[f32; 4]>,
    /// What the bloom added (can be negative), when the camera has bloom.
    pub bloom: Option<Vec<[f32; 3]>>,
    /// The ghosts, when the camera has flare.
    pub flare: Option<Vec<[f32; 3]>>,
}

/// The scene's lights as flare sources outside the image: per light,
/// `spp` samples of (irradiance at the lens x visibility, direction
/// tangents) as `CpuTracer::flare_light_samples` takes them.
pub struct LightSamples {
    pub samples: Vec<[Vec4; 2]>,
    pub count: u32,
    pub spp: u32,
}

/// Caches between runs (the transfer function, the aperture's OTF).
pub struct CpuPost {
    /// Largest bloom FFT grid (see `Layout::with_max`).
    pub max_fft: u32,
    otf: Option<((u32, u32), Otf)>,
    kernel: Option<(Vec<u32>, Vec<[f32; 4]>, [f32; 3])>,
}

#[inline]
fn lum(c: Vec3) -> f32 {
    c.dot(Vec3::new(0.2126, 0.7152, 0.0722))
}

#[inline]
fn smoothstep(e0: f32, e1: f32, x: f32) -> f32 {
    let t = ((x - e0) / (e1 - e0)).clamp(0.0, 1.0);
    t * t * (3.0 - 2.0 * t)
}

/// A pyramid level (vec4 texels).
struct Level {
    w: u32,
    h: u32,
    px: Vec<Vec4>,
}

/// A flare source (flare.glsl FlareSource).
#[derive(Clone, Copy, Default, Debug)]
struct Source {
    energy: Vec4,
    pos: Vec4,
}

/// An image source's light (flare_patch.comp): header (window origin px,
/// texel size px, valid), bounds (origin px, extent px), texels.
struct Patch {
    h: Vec4,
    b: Vec4,
    texels: Vec<Vec3>,
    /// The light's total (pixel value x pixels) and centroid (pixels).
    total: Vec3,
    centroid: Vec2,
}

/// A traced grid vertex (flare.glsl FlareVertex, half-float fields kept
/// at half precision as on the GPU).
#[derive(Clone, Copy, Default)]
struct Vertex {
    px: Vec2,
    uv: Vec2,
    rim: f32,
    weight: f32,
    valid: bool,
}

#[inline]
fn half(v: f32) -> f32 {
    half::f16::from_f32(v).to_f32()
}

impl Vertex {
    fn pack(px: Vec2, uv: Vec2, rim: f32, weight: f32, valid: bool) -> Vertex {
        let uv = uv.clamp(Vec2::splat(-60000.0), Vec2::splat(60000.0));
        let lw = half(weight.max(1e-30).log2());
        let r = half(if valid { rim.min(60000.0) } else { -1.0 });
        Vertex { px, uv: Vec2::new(half(uv.x), half(uv.y)), rim: r, weight: lw.exp2(), valid: r >= 0.0 }
    }
}

impl Default for CpuPost {
    fn default() -> Self {
        CpuPost { max_fft: super::setup::MAX_FFT, otf: None, kernel: None }
    }
}

impl CpuPost {
    /// Run the camera's post effects on an accumulation: `beauty` sums
    /// (rgb, alpha), `counts` the per-pixel sample counts (`.w`).
    #[allow(clippy::too_many_arguments)]
    pub fn run(&mut self, cam: &Camera, gain: [f32; 3], vignette: [f32; 2], beauty: &[Vec4], counts: &[Vec4], w: u32, h: u32, lights: Option<&LightSamples>) -> PostOutput {
        let (bloom_on, flare_on) = (cam.post.bloom.enabled, cam.post.flare.enabled);
        let l = Layout::with_max(w, h, self.max_fft);
        let (wu, hu) = (w as usize, h as usize);
        // Resolve (post_prep mode 0).
        let g = Vec3::from(gain);
        let mut img: Vec<Vec4> = (0..wu * hu)
            .into_par_iter()
            .map(|i| {
                let s = beauty[i];
                let n = counts[i].w.max(1.0);
                let (x, y) = ((i % wu) as f32, (i / wu) as f32);
                let ndc = Vec2::new((x + 0.5) / w as f32 * 2.0 - 1.0, (y + 0.5) / h as f32 * 2.0 - 1.0);
                let t = ndc * Vec2::from(vignette);
                let d = 1.0 + t.dot(t);
                let v = 1.0 / (d * d);
                (s.truncate() / n * g * v).extend(s.w / n)
            })
            .collect();

        let mut flare_img = None;
        if flare_on {
            let f = self.flare(cam, &l, &img, gain, lights);
            for (p, f) in img.iter_mut().zip(&f) {
                *p += f.extend(0.0);
            }
            flare_img = Some(f.iter().map(|v| v.to_array()).collect());
        }

        let mut bloom_out = None;
        if bloom_on {
            // The light that blooms: the image above the threshold (the
            // lights' own light is the GPU's: the CPU blooms the image).
            let b = &cam.post.bloom;
            let src: Vec<Vec4> = img.par_iter().map(|c| Vec3::from(super::setup::bloom_bright(c.truncate().to_array(), b.threshold.max(0.0), b.knee.clamp(0.0, 1.0))).extend(0.0)).collect();
            let (spread, ga, gb) = self.bloom(cam, &l, &src);
            let k = cam.post.bloom.intensity.max(0.0);
            let (lw, lh) = (l.low.0 as i32, l.low.1 as i32);
            let gw = l.grid.0 as usize;
            let at = |q: (i32, i32)| -> Vec3 {
                let (x, y) = (q.0.clamp(0, lw - 1) as usize, q.1.clamp(0, lh - 1) as usize);
                let gi = y * gw + x;
                Vec3::new(ga[gi][0], ga[gi][1], gb[gi][0])
            };
            let sp = Vec3::from(spread);
            let added: Vec<[f32; 3]> = img
                .par_iter_mut()
                .enumerate()
                .map(|(i, c)| {
                    let (x, y) = ((i % wu) as f32, (i / wu) as f32);
                    let t = Vec2::new((x + 0.5) * lw as f32 / w as f32 - 0.5, (y + 0.5) * lh as f32 / h as f32 - 0.5);
                    let q = (t.x.floor() as i32, t.y.floor() as i32);
                    let fr = t - Vec2::new(q.0 as f32, q.1 as f32);
                    // the spread light is positive: the FFT's ringing around the lights (below
                    // zero) punched black holes in their cores
                    let b = at(q).lerp(at((q.0 + 1, q.1)), fr.x).lerp(at((q.0, q.1 + 1)).lerp(at((q.0 + 1, q.1 + 1)), fr.x), fr.y).max(Vec3::ZERO);
                    let before = c.truncate();
                    // never more taken from a pixel than the light that blooms there: a
                    // strong intensity (k x spread above 1) emptied the burnt areas to black
                    let taken = (k * sp).min(Vec3::ONE);
                    let rgb = (before - taken * src[i].truncate() + k * b).max(Vec3::ZERO);
                    *c = rgb.extend(c.w);
                    (rgb - before).to_array()
                })
                .collect();
            bloom_out = Some(added);
        } else {
            for c in img.iter_mut() {
                *c = c.truncate().max(Vec3::ZERO).extend(c.w);
            }
        }
        PostOutput { image: img.iter().map(|v| v.to_array()).collect(), bloom: bloom_out, flare: flare_img }
    }

    // ---------------------------------------------------------------- bloom
    /// The bloom grids after the convolution: (spread, R + iG, B).
    fn bloom(&mut self, cam: &Camera, l: &Layout, img: &[Vec4]) -> ([f32; 3], Vec<C>, Vec<C>) {
        let ph = &cam.physical;
        let b = &cam.post.bloom;
        let blades = if ph.blades >= 3 { ph.blades } else { 0 };
        let key: Vec<u32> = [l.grid.0 as f32, l.grid.1 as f32, l.low.0 as f32, cam.horizontal_aperture, cam.f_stop, blades as f32, ph.blade_rotation, b.diffraction_scale, b.scatter, b.streaks as f32, b.streak_angle, b.streak_length, b.streak_intensity]
            .iter()
            .map(|v| v.to_bits())
            .collect();
        if self.kernel.as_ref().is_none_or(|k| k.0 != key) {
            let shape = (blades, ph.blade_rotation.to_bits());
            if self.otf.as_ref().map(|o| o.0) != Some(shape) {
                self.otf = Some((shape, Otf::new(blades, ph.blade_rotation)));
            }
            let (k, spread) = bloom_transfer(cam, l, &self.otf.as_ref().unwrap().1);
            self.kernel = Some((key, k, spread));
        }
        let (_, kernel, spread) = self.kernel.as_ref().unwrap();
        let (nx, ny) = (l.grid.0 as usize, l.grid.1 as usize);
        let low = downsample(img, l.w, l.h, l.scale, l.low.0, l.low.1);
        let (lw, lh) = (l.low.0 as usize, l.low.1 as usize);
        let mut ga = vec![[0.0f32; 2]; nx * ny];
        let mut gb = vec![[0.0f32; 2]; nx * ny];
        for y in 0..lh {
            for x in 0..lw {
                let c = low[y * lw + x];
                ga[y * nx + x] = [c.x, c.y];
                gb[y * nx + x] = [c.z, 0.0];
            }
        }
        fft2d(&mut ga, nx, ny, -1.0);
        fft2d(&mut gb, nx, ny, -1.0);
        // post_mul.comp: R, G split by Hermitian symmetry, each times its
        // channel's transfer function; B times its own; 1 / (nx ny).
        let norm = 1.0 / (nx * ny) as f32;
        let a0 = ga.clone();
        let b0 = gb.clone();
        ga.par_chunks_mut(nx).zip(gb.par_chunks_mut(nx)).enumerate().for_each(|(py, (ra, rb))| {
            for px in 0..nx {
                let (qx, qy) = ((nx - px) % nx, (ny - py) % ny);
                let (i, j) = (py * nx + px, qy * nx + qx);
                let (ai, aj) = (a0[i], a0[j]);
                let ki = kernel[i];
                let r = [0.5 * (ai[0] + aj[0]), 0.5 * (ai[1] - aj[1])];
                let gt = [0.5 * (ai[0] - aj[0]), 0.5 * (ai[1] + aj[1])];
                let gi = [gt[1], -gt[0]];
                // Y = R K_r + i G K_g
                ra[px] = [(r[0] * ki[0] - gi[1] * ki[1]) * norm, (r[1] * ki[0] + gi[0] * ki[1]) * norm];
                rb[px] = [b0[i][0] * ki[2] * norm, b0[i][1] * ki[2] * norm];
            }
        });
        fft2d(&mut ga, nx, ny, 1.0);
        fft2d(&mut gb, nx, ny, 1.0);
        (*spread, ga, gb)
    }

    // ---------------------------------------------------------------- flare
    /// The ghost image (full resolution, rgb).
    fn flare(&mut self, cam: &Camera, l: &Layout, img: &[Vec4], gain: [f32; 3], lights: Option<&LightSamples>) -> Vec<Vec3> {
        let (w, h) = (l.w, l.h);
        let mut out = vec![Vec3::ZERO; (w * h) as usize];
        let fl = &cam.post.flare;
        let image_sources = fl.sources.clamp(1, FLARE_MAX_SOURCES);
        let scene_lights = lights.is_some_and(|s| s.count > 0);
        let sources_n = image_sources + if scene_lights { FLARE_SCENE_SLOTS } else { 0 };
        let p = flare_params(cam, w, h, sources_n);
        if p.ghost_count == 0 {
            return out;
        }
        let natural_vignetting = cam.physical.natural_vignetting;
        // The pyramid, down to the level for the sources (<= 128 texels wide).
        let mut levels = vec![Level { w: l.low.0, h: l.low.1, px: downsample(img, w, h, l.scale, l.low.0, l.low.1) }];
        while levels.last().unwrap().w > 128 {
            let a = levels.last().unwrap();
            let (bw, bh) = (a.w.div_ceil(2), a.h.div_ceil(2));
            let px = downsample_vec4(&a.px, a.w, a.h, 2, bw, bh);
            levels.push(Level { w: bw, h: bh, px });
        }
        let k = levels.len() - 1;
        // Patches from the finest level, as on the GPU (gear_pt::post).
        let kp = 0;
        let mut sources = find_sources(&p, &levels[k], (l.scale << k) as f32, image_sources, gain, natural_vignetting, lights);
        // Each image source's light, then the sources updated from it.
        let patches: Vec<Patch> = (0..image_sources as usize)
            .into_par_iter()
            .map(|s| light_patch(&p, &levels, kp, k, l.scale as f32, &sources, s, image_sources as usize, natural_vignetting))
            .collect();
        for (s, pt) in patches.iter().enumerate() {
            if pt.h.w > 0.0 {
                sources[s].energy = pt.total.extend(1.0);
                let c = pt.centroid;
                let mm = Vec2::new(c.x / p.width as f32 - 0.5, 0.5 - c.y / p.height as f32) * Vec2::new(p.sensor_w, p.sensor_h);
                sources[s].pos = Vec4::new(c.x, c.y, mm.x / p.focal, mm.y / p.focal);
            }
        }
        let ghosts = p.ghost_count as usize;
        let grid = p.grid as usize;
        let per = (grid + 1) * (grid + 1);
        for s in 0..sources_n as usize {
            let src = sources[s];
            if src.energy.w == 0.0 {
                continue;
            }
            // Trace: per ghost and band, the vertex grid.
            let verts: Vec<Vec<Vertex>> = (0..ghosts * FLARE_BANDS)
                .into_par_iter()
                .map(|inst| (0..per).map(|v| trace_vertex(&p, &src, inst / FLARE_BANDS, inst % FLARE_BANDS, v)).collect())
                .collect();
            let patch = patches.get(s).filter(|pt| pt.h.w > 0.0);
            // Per ghost: bounds, layout, kernel, convolution, drawn onto the image.
            let drawn: Vec<(Vec4, Vec<Vec3>)> = (0..ghosts)
                .into_par_iter()
                .filter_map(|gi| {
                    let bb = ghost_bbox(&verts[gi * FLARE_BANDS..(gi + 1) * FLARE_BANDS]);
                    let lay = ghost_layout(&p, bb, &src, patch, gi)?;
                    let kernel = draw_kernel(&p, &src, &verts[gi * FLARE_BANDS..(gi + 1) * FLARE_BANDS], gi, lay);
                    let light = light_field(&p, &src, patch, gi, lay);
                    let conv = convolve(&kernel, &light);
                    Some((lay, conv))
                })
                .collect();
            for (lay, grid_rgb) in &drawn {
                draw_ghost(&mut out, w, h, *lay, grid_rgb);
            }
        }
        out
    }
}

/// Box downsample of a full-resolution image by `k` (post_prep mode 1).
fn downsample(src: &[Vec4], sw: u32, sh: u32, k: u32, dw: u32, dh: u32) -> Vec<Vec4> {
    downsample_vec4(src, sw, sh, k, dw, dh)
}

fn downsample_vec4(src: &[Vec4], sw: u32, sh: u32, k: u32, dw: u32, dh: u32) -> Vec<Vec4> {
    (0..(dw * dh) as usize)
        .into_par_iter()
        .map(|i| {
            let (px, py) = (i as u32 % dw, i as u32 / dw);
            let mut c = Vec4::ZERO;
            let mut n = 0.0;
            for y in 0..k {
                for x in 0..k {
                    let (qx, qy) = (px * k + x, py * k + y);
                    if qx < sw && qy < sh {
                        c += src[(qy * sw + qx) as usize];
                        n += 1.0;
                    }
                }
            }
            c / f32::max(n, 1.0)
        })
        .collect()
}

/// flare_sources.comp: the image's brightest local maxima on the coarse
/// level (nearby peaks merged), then the scene lights outside the image.
fn find_sources(p: &FlareParams, lv: &Level, texel_px: f32, count: u32, gain: [f32; 3], natural_vignetting: bool, lights: Option<&LightSamples>) -> Vec<Source> {
    let (w, h) = (lv.w as i32, lv.h as i32);
    let total = (w * h) as usize;
    let mut taken: Vec<u32> = Vec::new();
    let mut out = vec![Source::default(); (count + FLARE_SCENE_SLOTS) as usize];
    let lumv: Vec<f32> = lv.px.iter().map(|v| lum(v.truncate())).collect();
    let r_merge = w as f32 / 8.0;
    for r in 0..count as usize {
        let is_taken = |i: usize| {
            let (x, y) = ((i as i32 % w) as f32, (i as i32 / w) as f32);
            taken.iter().any(|&t| t != u32::MAX && (t as usize == i || Vec2::new(x, y).distance(Vec2::new((t as i32 % w) as f32, (t as i32 / w) as f32)) < r_merge))
        };
        let mut best = (0u32, u32::MAX);
        for i in 0..total {
            if is_taken(i) {
                continue;
            }
            let l = lumv[i];
            if !(l > 0.0) {
                continue;
            }
            let (x, y) = (i as i32 % w, i as i32 / w);
            let mut peak = true;
            'n: for dy in -1..=1 {
                for dx in -1..=1 {
                    let (qx, qy) = (x + dx, y + dy);
                    if (dx == 0 && dy == 0) || qx < 0 || qy < 0 || qx >= w || qy >= h {
                        continue;
                    }
                    let q = (qy * w + qx) as usize;
                    let lq = lumv[q];
                    if lq > l || (lq == l && q < i) {
                        peak = false;
                        break 'n;
                    }
                }
            }
            let bits = l.to_bits();
            if peak && (bits > best.0 || (bits == best.0 && (i as u32) < best.1)) {
                best = (bits, i as u32);
            }
        }
        taken.push(best.1);
        if best.1 == u32::MAX {
            continue;
        }
        let (x, y) = (best.1 as i32 % w, best.1 as i32 / w);
        let mut e = Vec3::ZERO;
        let mut c = Vec2::ZERO;
        let mut wsum = 0.0;
        for dy in -1..=1 {
            for dx in -1..=1 {
                let (qx, qy) = (x + dx, y + dy);
                if qx < 0 || qy < 0 || qx >= w || qy >= h {
                    continue;
                }
                let v = lv.px[(qy * w + qx) as usize].truncate();
                e += v;
                let wl = lum(v);
                c += wl * (Vec2::new(qx as f32, qy as f32) + 0.5);
                wsum += wl;
            }
        }
        let px = c / f32::max(wsum, 1e-30) * texel_px;
        e *= texel_px * texel_px;
        let mm = Vec2::new(px.x / p.width as f32 - 0.5, 0.5 - px.y / p.height as f32) * Vec2::new(p.sensor_w, p.sensor_h);
        let t = mm / p.focal;
        if !natural_vignetting {
            e /= (1.0 + t.dot(t)).powi(2);
        }
        out[r] = Source { energy: e.extend(1.0), pos: Vec4::new(px.x, px.y, t.x, t.y) };
    }
    let Some(ls) = lights.filter(|l| l.count > 0) else { return out };
    // Scene lights: mean irradiance and energy-weighted direction.
    let nl = ls.count.min(256) as usize;
    let spp = ls.spp.max(1) as usize;
    let mut le: Vec<(Vec4, Vec2)> = (0..nl)
        .map(|l| {
            let (mut e, mut t, mut wsum) = (Vec3::ZERO, Vec2::ZERO, 0.0);
            for k in 0..spp {
                let s = ls.samples[l * spp + k];
                e += s[0].truncate();
                let wl = lum(s[0].truncate());
                t += wl * Vec2::new(s[1].x, s[1].y);
                wsum += wl;
            }
            e /= spp as f32;
            let t = if wsum > 0.0 { t / wsum } else { Vec2::ZERO };
            let k = p.width as f32 * p.focal / p.sensor_w;
            let cos_t = 1.0 / (1.0 + t.dot(t)).sqrt();
            ((e * Vec3::from(gain) * cos_t * k * k).extend(if wsum > 0.0 { 1.0 } else { 0.0 }), t)
        })
        .collect();
    for r in 0..FLARE_SCENE_SLOTS as usize {
        let mut best = (0.0f32, usize::MAX);
        for (l, (e, _)) in le.iter().enumerate() {
            let v = if e.w > 0.0 { lum(e.truncate()) } else { 0.0 };
            if v > best.0 {
                best = (v, l);
            }
        }
        if best.1 == usize::MAX {
            continue;
        }
        let (e, t) = le[best.1];
        let mm = t * p.focal;
        let px = Vec2::new(mm.x / p.sensor_w + 0.5, 0.5 - mm.y / p.sensor_h) * Vec2::new(p.width as f32, p.height as f32);
        out[count as usize + r] = Source { energy: e.truncate().extend(1.0), pos: Vec4::new(px.x, px.y, t.x, t.y) };
        le[best.1].0.w = 0.0;
    }
    out
}

/// flare_patch.comp share_sigma: how far the sources' shares of the light
/// blend, half the mean distance from each image source to its nearest.
fn share_sigma(sources: &[Source], count: usize) -> f32 {
    let valid: Vec<Vec2> = sources.iter().take(count).filter(|o| o.energy.w > 0.0).map(|o| Vec2::new(o.pos.x, o.pos.y)).collect();
    if valid.len() < 2 {
        return 1.0;
    }
    let mean = valid.iter().map(|a| valid.iter().filter(|b| *b != a).map(|b| a.distance(*b)).fold(f32::INFINITY, f32::min)).sum::<f32>() / valid.len() as f32;
    (0.5 * mean).max(1.0)
}

/// flare_patch.comp share: source `s`'s share of the light at `px`. The
/// shares fall off smoothly with the distance (normalised Gaussians, sum 1),
/// so the light is not cut into cells: each source's ghost is a projection
/// valid near it, and hard borders between them showed in a large light's
/// ghosts as a cellular pattern.
fn share(px: Vec2, sources: &[Source], count: usize, s: usize, sigma: f32) -> f32 {
    let d2 = |o: &Source| px.distance_squared(Vec2::new(o.pos.x, o.pos.y));
    let near = sources.iter().take(count).filter(|o| o.energy.w > 0.0).map(d2).fold(f32::INFINITY, f32::min);
    let k = -0.5 / (sigma * sigma);
    let sum: f32 = sources.iter().take(count).filter(|o| o.energy.w > 0.0).map(|o| ((d2(o) - near) * k).exp()).sum();
    ((d2(&sources[s]) - near) * k).exp() / sum
}

/// flare_patch.comp: the light of image source `s` (its share of each
/// pixel, above 1 % of its peak), in a window of PATCH_P² texels that grows
/// a level while the light runs past it.
#[allow(clippy::too_many_arguments)]
fn light_patch(p: &FlareParams, levels: &[Level], first: usize, last: usize, base_scale: f32, sources: &[Source], s: usize, count: usize, natural_vignetting: bool) -> Patch {
    let me = sources[s];
    let valid = me.energy.w > 0.0;
    let mut centre = Vec2::new(me.pos.x, me.pos.y);
    let pp = PATCH_P as i32;
    let sigma = share_sigma(sources, count);
    let mut result = Patch { h: Vec4::ZERO, b: Vec4::ZERO, texels: vec![Vec3::ZERO; PATCH_P * PATCH_P], total: Vec3::ZERO, centroid: Vec2::ZERO };
    let (mut origin, mut scale) = ((0i32, 0i32), base_scale);
    let (mut b0, mut sz, mut lit) = ((0u32, 0u32), (1u32, 1u32), false);
    let (mut sum_pos, mut sum_w, mut sum_rgb) = (Vec2::ZERO, 0.0f32, Vec3::ZERO);
    for lv in first..=last {
        let lvl = &levels[lv];
        scale = base_scale * (1u32 << lv) as f32;
        origin = ((centre.x / scale).floor() as i32 - pp / 2, (centre.y / scale).floor() as i32 - pp / 2);
        // The light reaching the lens at each texel (owned by this source).
        let value = |tx: i32, ty: i32| -> (Vec3, Vec2) {
            let (qx, qy) = (origin.0 + tx, origin.1 + ty);
            let px = (Vec2::new(qx as f32, qy as f32) + 0.5) * scale;
            if !(valid && qx >= 0 && qy >= 0 && qx < lvl.w as i32 && qy < lvl.h as i32) {
                return (Vec3::ZERO, px);
            }
            let mut v = lvl.px[(qy as u32 * lvl.w + qx as u32) as usize].truncate() * share(px, sources, count, s, sigma);
            if !natural_vignetting {
                let mm = Vec2::new(px.x / p.width as f32 - 0.5, 0.5 - px.y / p.height as f32) * Vec2::new(p.sensor_w, p.sensor_h);
                let tn = mm / p.focal;
                let c2 = 1.0 + tn.dot(tn);
                v /= c2 * c2;
            }
            (v, px)
        };
        let mut peak = 0.0f32;
        for ty in 0..pp {
            for tx in 0..pp {
                peak = peak.max(lum(value(tx, ty).0));
            }
        }
        let (mut bmin, mut bmax) = ((u32::MAX, u32::MAX), (0u32, 0u32));
        (sum_pos, sum_w, sum_rgb) = (Vec2::ZERO, 0.0, Vec3::ZERO);
        for ty in 0..pp {
            for tx in 0..pp {
                let (mut v, px) = value(tx, ty);
                v *= smoothstep(0.005, 0.01, lum(v) / peak.max(1e-30));
                let wl = lum(v);
                sum_pos += px * wl;
                sum_w += wl;
                sum_rgb += v;
                result.texels[ty as usize * PATCH_P + tx as usize] = v;
                if wl > 0.0 {
                    bmin = (bmin.0.min(tx as u32), bmin.1.min(ty as u32));
                    bmax = (bmax.0.max(tx as u32), bmax.1.max(ty as u32));
                }
            }
        }
        lit = bmin.0 != u32::MAX && bmax.0 >= bmin.0;
        b0 = if lit { bmin } else { (0, 0) };
        sz = if lit { (bmax.0 - b0.0 + 1, bmax.1 - b0.1 + 1) } else { (1, 1) };
        let lastt = PATCH_P as u32 - 1;
        let grow = lit
            && ((bmin.0 == 0 && origin.0 > 0) || (bmin.1 == 0 && origin.1 > 0) || (bmax.0 == lastt && origin.0 + pp < lvl.w as i32) || (bmax.1 == lastt && origin.1 + pp < lvl.h as i32));
        if !grow || lv == last {
            break;
        }
        if sum_w > 0.0 {
            centre = sum_pos / sum_w;
        }
    }
    let any = valid && lit && sum_w > 0.0;
    result.h = Vec4::new(origin.0 as f32 * scale, origin.1 as f32 * scale, scale, if any { 1.0 } else { 0.0 });
    result.b = Vec4::new((origin.0 as f32 + b0.0 as f32) * scale, (origin.1 as f32 + b0.1 as f32) * scale, sz.0 as f32 * scale, sz.1 as f32 * scale);
    result.total = sum_rgb * scale * scale;
    result.centroid = if sum_w > 0.0 { sum_pos / sum_w } else { centre };
    result
}

// ------------------------------------------------------------------ tracing
#[inline]
fn reflect(i: Vec3, n: Vec3) -> Vec3 {
    i - 2.0 * n.dot(i) * n
}

#[inline]
fn refract(i: Vec3, n: Vec3, eta: f32) -> Vec3 {
    let ni = n.dot(i);
    let k = 1.0 - eta * eta * (1.0 - ni * ni);
    if k < 0.0 { Vec3::ZERO } else { eta * i - (eta * ni + k.sqrt()) * n }
}

#[inline]
fn cmul(a: C, b: C) -> C {
    [a[0] * b[0] - a[1] * b[1], a[0] * b[1] + a[1] * b[0]]
}

/// flare_trace.comp film_reflectance: thin-film coated interface,
/// polarisations averaged.
#[allow(clippy::too_many_arguments)]
fn film_reflectance(p: &FlareParams, n_in: f32, n_out: f32, cos_in: f32, lambda: f32, coated: bool, reversed: bool, scale: f32) -> f32 {
    let sin2 = n_in * n_in * (1.0 - cos_in * cos_in);
    let c_out2 = 1.0 - sin2 / (n_out * n_out);
    if c_out2 <= 0.0 {
        return 1.0;
    }
    let c_out = c_out2.sqrt();
    let mut r_sum = 0.0;
    for pol in 0..2 {
        let e_in = if pol == 0 { n_in * cos_in } else { n_in / cos_in };
        let e_out = if pol == 0 { n_out * c_out } else { n_out / c_out };
        let (mut m00, mut m01, mut m10, mut m11): (C, C, C, C) = ([1.0, 0.0], [0.0, 0.0], [0.0, 0.0], [1.0, 0.0]);
        let count = if coated { p.layer_count } else { 0 };
        for l in 0..count {
            let la = p.layers[if reversed { count - 1 - l } else { l } as usize];
            let c2 = 1.0 - sin2 / (la[0] * la[0]);
            let c = c2.max(1e-6).sqrt();
            let e = if pol == 0 { la[0] * c } else { la[0] / c };
            let delta = std::f32::consts::TAU * la[0] * la[1] * scale * c / lambda;
            let (sd, cd) = delta.sin_cos();
            let (a00, a01, a10, a11): (C, C, C, C) = ([cd, 0.0], [0.0, sd / e], [0.0, e * sd], [cd, 0.0]);
            let add = |a: C, b: C| [a[0] + b[0], a[1] + b[1]];
            let n00 = add(cmul(m00, a00), cmul(m01, a10));
            let n01 = add(cmul(m00, a01), cmul(m01, a11));
            let n10 = add(cmul(m10, a00), cmul(m11, a10));
            let n11 = add(cmul(m10, a01), cmul(m11, a11));
            (m00, m01, m10, m11) = (n00, n01, n10, n11);
        }
        let bb = [m00[0] + m01[0] * e_out, m00[1] + m01[1] * e_out];
        let cc = [m10[0] + m11[0] * e_out, m10[1] + m11[1] * e_out];
        let num = [bb[0] * e_in - cc[0], bb[1] * e_in - cc[1]];
        let den = [bb[0] * e_in + cc[0], bb[1] * e_in + cc[1]];
        let d2 = den[0] * den[0] + den[1] * den[1];
        let r = [(num[0] * den[0] + num[1] * den[1]) / d2, (num[1] * den[0] - num[0] * den[1]) / d2];
        r_sum += r[0] * r[0] + r[1] * r[1];
    }
    0.5 * r_sum
}

/// flare_trace.comp: grid vertex `vtx` of ghost `gi`, band `band`.
fn trace_vertex(p: &FlareParams, src: &Source, gi: usize, band: usize, vtx: usize) -> Vertex {
    let g = p.grid as usize;
    let gh = p.ghosts[gi];
    let (sj, si) = (gh[1] as i32, gh[0] as i32);
    let half_size = f32::from_bits(gh[2]);
    let lambda = p.bands[band][3];
    let n_before = |k: i32| if k <= 0 { 1.0 } else { p.s[k as usize - 1].n[band] };
    let mut d = Vec3::new(-src.pos.z, -src.pos.w, 1.0).normalize();
    let z0 = -1.0;
    let centre = Vec2::new(d.x, d.y) / d.z * (z0 - p.z_pupil);
    let cell = Vec2::new((vtx % (g + 1)) as f32, (vtx / (g + 1)) as f32) / g as f32;
    let oxy = centre + (cell * 2.0 - Vec2::ONE) * half_size;
    let mut o = Vec3::new(oxy.x, oxy.y, z0);
    let (mut weight, mut rim, mut uv) = (1.0f32, 0.0f32, Vec2::ZERO);
    let (mut stop_seen, mut ok) = (false, true);
    let n = p.surface_count as i32;
    let (mut k, mut dir, mut phase) = (0i32, 1i32, 0);
    for _ in 0..3 * super::setup::FLARE_MAX_SURFACES {
        if !ok {
            break;
        }
        let s = &p.s[k as usize];
        let (pt, mut nrm);
        if s.radius == 0.0 {
            if d.z.abs() < 1e-9 {
                ok = false;
                break;
            }
            let t = (s.z - o.z) / d.z;
            if t < 0.0 {
                ok = false;
                break;
            }
            pt = o + t * d;
            nrm = Vec3::new(0.0, 0.0, -1.0);
        } else {
            let c = Vec3::new(0.0, 0.0, s.z + s.radius);
            let oc = o - c;
            let b = oc.dot(d);
            let cc = oc.dot(oc) - s.radius * s.radius;
            let disc = b * b - cc;
            let mut t = -1.0;
            if disc >= 0.0 {
                let sq = disc.sqrt();
                let (t0, t1) = (-b - sq, -b + sq);
                let closer = (d.z > 0.0) != (s.radius < 0.0);
                t = if closer { t0.min(t1) } else { t0.max(t1) };
            }
            if t < 0.0 {
                if d.z.abs() < 1e-9 {
                    ok = false;
                    break;
                }
                let tp = (s.z - o.z) / d.z;
                if tp < 0.0 {
                    ok = false;
                    break;
                }
                pt = o + tp * d;
                nrm = Vec3::new(0.0, 0.0, -1.0);
                rim = rim.max(4.0);
            } else {
                pt = o + t * d;
                nrm = (pt - c).normalize();
            }
        }
        if nrm.dot(d) > 0.0 {
            nrm = -nrm;
        }
        let r = Vec2::new(pt.x, pt.y).length();
        if s.flags & SURF_STOP != 0 {
            let q = Vec2::new(pt.x, pt.y) / p.stop_radius;
            if !stop_seen {
                uv = q;
                stop_seen = true;
            } else {
                rim = rim.max(q.length());
            }
            o = pt;
        } else {
            rim = rim.max(r / s.semi);
            let (n1, n2) = if dir > 0 { (n_before(k), s.n[band]) } else { (s.n[band], n_before(k)) };
            let cos_i = (-nrm.dot(d)).clamp(0.0, 1.0);
            let coated = s.flags & SURF_COATED != 0;
            let refl = film_reflectance(p, n1, n2, cos_i, lambda, coated, n1 > n2, s.coat_scale);
            let reflect_here = (phase == 0 && k == sj) || (phase == 1 && k == si);
            if reflect_here {
                weight *= refl;
                d = reflect(d, nrm);
                dir = -dir;
                phase += 1;
            } else {
                weight *= 1.0 - refl;
                let t = refract(d, nrm, n1 / n2);
                if t.dot(t) == 0.0 {
                    rim = rim.max(4.0);
                } else {
                    d = t.normalize();
                }
            }
            o = pt;
        }
        if phase == 2 && dir > 0 && k == n - 1 {
            break;
        }
        k += dir;
        if k < 0 || k >= n {
            ok = false;
            break;
        }
    }
    if ok && d.z > 1e-6 {
        let t = (p.z_sensor - o.z) / d.z;
        let s = o + t * d;
        let pic = -Vec2::new(s.x, s.y);
        let px = Vec2::new((pic.x / p.sensor_w + 0.5) * p.width as f32, (0.5 - pic.y / p.sensor_h) * p.height as f32);
        return Vertex::pack(px, uv, rim, weight, stop_seen && t > 0.0);
    }
    Vertex::pack(Vec2::ZERO, Vec2::ZERO, 0.0, 0.0, false)
}

/// flare_bbox.comp + flare.glsl flare_bbox: the kernel's image bounds over
/// its bands (vertices through the rims and the aperture), padded.
fn ghost_bbox(bands: &[Vec<Vertex>]) -> Option<Vec4> {
    let (mut lo, mut hi) = (Vec2::splat(f32::INFINITY), Vec2::splat(f32::NEG_INFINITY));
    for vs in bands {
        for v in vs {
            if !v.valid || v.rim > 1.05 || v.uv.dot(v.uv) > 1.1 {
                continue;
            }
            lo = lo.min(v.px);
            hi = hi.max(v.px);
        }
    }
    if !(hi.x >= lo.x && hi.y >= lo.y) {
        return None;
    }
    let pad = 0.02 * (hi - lo) + 2.0;
    Some(Vec4::new(lo.x - pad.x, lo.y - pad.y, hi.x + pad.x, hi.y + pad.y))
}

/// flare_layout.comp: the ghost's convolution grid (origin px, px per texel).
fn ghost_layout(p: &FlareParams, bb: Option<Vec4>, src: &Source, patch: Option<&Patch>, gi: usize) -> Option<Vec4> {
    let bb = bb?;
    if !(bb.z > bb.x && bb.w > bb.y) || src.energy.w == 0.0 {
        return None;
    }
    let m = f32::from_bits(p.ghosts[gi][3]);
    let (mut lo, mut hi) = (Vec2::ZERO, Vec2::ZERO);
    if let Some(pt) = patch {
        let sp = Vec2::new(src.pos.x, src.pos.y);
        let a = m * (Vec2::new(pt.b.x, pt.b.y) - sp);
        let b = m * (Vec2::new(pt.b.x + pt.b.z, pt.b.y + pt.b.w) - sp);
        lo = a.min(b);
        hi = a.max(b);
    }
    let omin = Vec2::new(bb.x, bb.y) + lo;
    let omax = Vec2::new(bb.z, bb.w) + hi;
    let ext = (omax.x - omin.x).max(omax.y - omin.y);
    let sigma = f32::max(1.0, (ext + 8.0) / (FLARE_N - 4) as f32);
    let centre = 0.5 * (omin + omax);
    let o = centre - 0.5 * FLARE_N as f32 * sigma;
    Some(Vec4::new(o.x, o.y, sigma, 1.0))
}

/// flare.glsl aperture_mask.
fn aperture_mask(uv: Vec2, blades: u32, rotation: f32, w: f32) -> f32 {
    let d = if blades < 3 {
        uv.length() - 1.0
    } else {
        let seg = std::f32::consts::TAU / blades as f32;
        let a = uv.y.atan2(uv.x) - rotation;
        let k = (a / seg).floor();
        let mid = (k + 0.5) * seg;
        uv.length() * (a - mid).cos() - (0.5 * seg).cos()
    };
    (0.5 - d / w.max(1e-6)).clamp(0.0, 1.0)
}

/// flare.vert / flare.frag: the traced meshes of a ghost (its bands) drawn
/// into its N x N kernel grid at the layout's scale (additive).
fn draw_kernel(p: &FlareParams, src: &Source, bands: &[Vec<Vertex>], gi: usize, lay: Vec4) -> Vec<Vec3> {
    let n = FLARE_N as usize;
    let mut out = vec![Vec3::ZERO; n * n];
    let g = p.grid as usize;
    let half_size = f32::from_bits(p.ghosts[gi][2]);
    let side = 2.0 * half_size / g as f32;
    for (band, vs) in bands.iter().enumerate() {
        let at = |x: usize, y: usize| &vs[y * (g + 1) + x];
        let light = Vec3::from_slice(&p.bands[band][..3]) * src.energy.truncate() * p.intensity / p.pupil_area;
        // Per vertex: the brightness (entrance area of the cells around it
        // over their image area), then its attributes.
        let vert_rgb = |vx: usize, vy: usize| -> Vec3 {
            let (mut entrance, mut image_area) = (0.0f32, 0.0f32);
            for cy in vy as i32 - 1..=vy as i32 {
                for cx in vx as i32 - 1..=vx as i32 {
                    if cx < 0 || cy < 0 || cx >= g as i32 || cy >= g as i32 {
                        continue;
                    }
                    let (cx, cy) = (cx as usize, cy as usize);
                    let (a, b, c, d) = (at(cx, cy), at(cx + 1, cy), at(cx + 1, cy + 1), at(cx, cy + 1));
                    if !(a.valid && b.valid && c.valid && d.valid) {
                        continue;
                    }
                    let (d1, d2) = (c.px - a.px, d.px - b.px);
                    image_area += 0.5 * (d1.x * d2.y - d1.y * d2.x).abs();
                    entrance += side * side;
                }
            }
            image_area = image_area.max(0.25 * entrance / (side * side));
            if entrance > 0.0 { light * at(vx, vy).weight * entrance / image_area } else { Vec3::ZERO }
        };
        let mut rgb = vec![Vec3::ZERO; (g + 1) * (g + 1)];
        for vy in 0..=g {
            for vx in 0..=g {
                rgb[vy * (g + 1) + vx] = vert_rgb(vx, vy);
            }
        }
        for cy in 0..g {
            for cx in 0..g {
                let corners = [(cx, cy), (cx + 1, cy), (cx + 1, cy + 1), (cx, cy + 1)];
                if !corners.iter().all(|&(x, y)| at(x, y).valid) {
                    continue;
                }
                let vtx = |(x, y): (usize, usize)| {
                    let v = at(x, y);
                    let t = (v.px - Vec2::new(lay.x, lay.y)) / lay.z;
                    (t, v.uv, v.rim, rgb[y * (g + 1) + x])
                };
                let (q0, q1, q2, q3) = (vtx(corners[0]), vtx(corners[1]), vtx(corners[2]), vtx(corners[3]));
                for tri in [[q0, q1, q2], [q0, q2, q3]] {
                    raster_triangle(&mut out, n, tri, p.blades, p.rotation);
                }
            }
        }
    }
    out
}

type TriVertex = (Vec2, Vec2, f32, Vec3);

/// Rasterise one triangle at pixel centres (top-left rule), attributes
/// interpolated linearly, the fragment of flare.frag: the light clipped by
/// the aperture and the rims, antialiased with the screen-space gradients.
fn raster_triangle(out: &mut [Vec3], n: usize, t: [TriVertex; 3], blades: u32, rotation: f32) {
    let (p0, p1, p2) = (t[0].0, t[1].0, t[2].0);
    let area = (p1 - p0).perp_dot(p2 - p0);
    if area == 0.0 || !area.is_finite() {
        return;
    }
    let lo = p0.min(p1).min(p2);
    let hi = p0.max(p1).max(p2);
    let (x0, y0) = ((lo.x - 0.5).ceil().max(0.0) as i64, (lo.y - 0.5).ceil().max(0.0) as i64);
    let (x1, y1) = ((hi.x - 0.5).floor().min(n as f32 - 1.0) as i64, (hi.y - 0.5).floor().min(n as f32 - 1.0) as i64);
    if x1 < x0 || y1 < y0 {
        return;
    }
    // Attribute gradients across the screen (a plane per triangle: what
    // fwidth sees), for the uv and the rim.
    let inv = 1.0 / area;
    let grad = |a0: f32, a1: f32, a2: f32| -> Vec2 {
        let (e1, e2) = (p1 - p0, p2 - p0);
        let (d1, d2) = (a1 - a0, a2 - a0);
        Vec2::new((d1 * e2.y - d2 * e1.y) * inv, (d2 * e1.x - d1 * e2.x) * inv)
    };
    let fw = |gr: Vec2| gr.x.abs() + gr.y.abs();
    let (gu, gv) = (grad(t[0].1.x, t[1].1.x, t[2].1.x), grad(t[0].1.y, t[1].1.y, t[2].1.y));
    let w_uv = Vec2::new(fw(gu), fw(gv)).length().max(1e-4);
    let w_rim = fw(grad(t[0].2, t[1].2, t[2].2)).max(1e-4);
    // Wholly clipped, nothing to draw: past an element's rim everywhere
    // (the rim factor is 0 above 1 + w / 2), or outside the aperture (the
    // mask is 0 beyond 1 + w / 2 from the centre, polygon or disc). Folded
    // cells far outside the pupil make huge triangles: this skips them.
    if t.iter().all(|v| v.2 > 1.0 + 0.5 * w_rim) {
        return;
    }
    if uv_triangle_distance(t[0].1, t[1].1, t[2].1) > 1.0 + 0.5 * w_uv {
        return;
    }
    if t.iter().all(|v| v.3 == Vec3::ZERO) {
        return;
    }
    // Top-left rule: an edge owns the pixel centres on it when it is a top
    // or a left edge (for this winding).
    let s = area.signum();
    let edge = |a: Vec2, b: Vec2, q: Vec2| (b - a).perp_dot(q - a) * s;
    let owns = |a: Vec2, b: Vec2| {
        let e = (b - a) * s;
        (e.y == 0.0 && e.x < 0.0) || e.y > 0.0
    };
    let (o01, o12, o20) = (owns(p0, p1), owns(p1, p2), owns(p2, p0));
    let abs_area = area.abs();
    for y in y0..=y1 {
        // This row's span: where the line through the pixel centres crosses
        // the triangle (a pixel either side for the exact test below).
        let yc = y as f32 + 0.5;
        let (mut xl, mut xr) = (f32::INFINITY, f32::NEG_INFINITY);
        for (a, b) in [(p0, p1), (p1, p2), (p2, p0)] {
            if (a.y <= yc && b.y >= yc) || (b.y <= yc && a.y >= yc) {
                let x = if a.y == b.y { a.x.min(b.x) } else { a.x + (yc - a.y) * (b.x - a.x) / (b.y - a.y) };
                let x2 = if a.y == b.y { a.x.max(b.x) } else { x };
                xl = xl.min(x);
                xr = xr.max(x2);
            }
        }
        if !(xr >= xl) {
            continue;
        }
        let sx0 = ((xl - 0.5).floor() as i64).max(x0);
        let sx1 = ((xr - 0.5).ceil() as i64).min(x1);
        for x in sx0..=sx1 {
            let q = Vec2::new(x as f32 + 0.5, y as f32 + 0.5);
            let (w0, w1, w2) = (edge(p1, p2, q), edge(p2, p0, q), edge(p0, p1, q));
            let inside = (w0 > 0.0 || (w0 == 0.0 && o12)) && (w1 > 0.0 || (w1 == 0.0 && o20)) && (w2 > 0.0 || (w2 == 0.0 && o01));
            if !inside {
                continue;
            }
            let (b0, b1, b2) = (w0 / abs_area, w1 / abs_area, w2 / abs_area);
            let uv = t[0].1 * b0 + t[1].1 * b1 + t[2].1 * b2;
            let rim = t[0].2 * b0 + t[1].2 * b1 + t[2].2 * b2;
            let rgb = t[0].3 * b0 + t[1].3 * b1 + t[2].3 * b2;
            let a = aperture_mask(uv, blades, rotation, w_uv);
            let r = (0.5 - (rim - 1.0) / w_rim).clamp(0.0, 1.0);
            out[y as usize * n + x as usize] += rgb * a * r;
        }
    }
}

/// Distance from the origin to a triangle in the plane (0 inside).
fn uv_triangle_distance(a: Vec2, b: Vec2, c: Vec2) -> f32 {
    let s1 = (b - a).perp_dot(-a);
    let s2 = (c - b).perp_dot(-b);
    let s3 = (a - c).perp_dot(-c);
    if (s1 >= 0.0 && s2 >= 0.0 && s3 >= 0.0) || (s1 <= 0.0 && s2 <= 0.0 && s3 <= 0.0) {
        return 0.0;
    }
    let seg = |p: Vec2, q: Vec2| {
        let d = q - p;
        let l2 = d.dot(d);
        let t = if l2 > 0.0 { (-p).dot(d) / l2 } else { 0.0 }.clamp(0.0, 1.0);
        (p + t * d).length()
    };
    seg(a, b).min(seg(b, c)).min(seg(c, a))
}

/// flare_pack.comp: the source's light as a field of shifts at the ghost's
/// scale (texel u holds the share of the light whose ghost lands sigma u
/// away), or a point source.
fn light_field(p: &FlareParams, src: &Source, patch: Option<&Patch>, gi: usize, lay: Vec4) -> Vec<Vec3> {
    let n = FLARE_N as usize;
    let mut out = vec![Vec3::ZERO; n * n];
    let Some(pt) = patch else {
        out[0] = Vec3::ONE;
        return out;
    };
    let m0 = f32::from_bits(p.ghosts[gi][3]);
    let am = m0.abs().max(1e-4);
    let m = if m0 < 0.0 { -am } else { am };
    let sigma = lay.z;
    let foot = sigma / am;
    let texel = |tx: i32, ty: i32| -> Vec3 {
        if tx < 0 || ty < 0 || tx >= PATCH_P as i32 || ty >= PATCH_P as i32 { Vec3::ZERO } else { pt.texels[ty as usize * PATCH_P + tx as usize] }
    };
    let bilinear = |y: Vec2| -> Vec3 {
        let t = (y - Vec2::new(pt.h.x, pt.h.y)) / pt.h.z - 0.5;
        let (i0x, i0y) = (t.x.floor() as i32, t.y.floor() as i32);
        let f = t - Vec2::new(i0x as f32, i0y as f32);
        texel(i0x, i0y).lerp(texel(i0x + 1, i0y), f.x).lerp(texel(i0x, i0y + 1).lerp(texel(i0x + 1, i0y + 1), f.x), f.y)
    };
    let taps = (foot / pt.h.z).ceil().clamp(1.0, 6.0) as i32;
    let e = src.energy.truncate().max(Vec3::splat(1e-30));
    out.par_chunks_mut(n).enumerate().for_each(|(uy, row)| {
        for (ux, o) in row.iter_mut().enumerate() {
            let su = Vec2::new(if ux >= n / 2 { ux as f32 - n as f32 } else { ux as f32 }, if uy >= n / 2 { uy as f32 - n as f32 } else { uy as f32 });
            let y = Vec2::new(src.pos.x, src.pos.y) + sigma * su / m;
            let mut v = Vec3::ZERO;
            for j in 0..taps {
                for i in 0..taps {
                    v += bilinear(y + foot * ((Vec2::new(i as f32, j as f32) + 0.5) / taps as f32 - 0.5));
                }
            }
            v /= (taps * taps) as f32;
            *o = v * foot * foot / e;
        }
    });
    out
}

/// fft + flare_mul: the kernel convolved with the light (circular, N x N).
fn convolve(kernel: &[Vec3], light: &[Vec3]) -> Vec<Vec3> {
    let n = FLARE_N as usize;
    let mut a: Vec<C> = kernel.iter().map(|k| [k.x, k.y]).collect();
    let mut b: Vec<C> = light.iter().map(|w| [w.x, w.y]).collect();
    let mut c: Vec<C> = kernel.iter().zip(light).map(|(k, w)| [k.z, w.z]).collect();
    fft2d(&mut a, n, n, -1.0);
    fft2d(&mut b, n, n, -1.0);
    fft2d(&mut c, n, n, -1.0);
    let norm = 1.0 / (n * n) as f32;
    let split = |zk: C, zj: C| -> (C, C) {
        let x = [0.5 * (zk[0] + zj[0]), 0.5 * (zk[1] - zj[1])];
        let t = [0.5 * (zk[0] - zj[0]), 0.5 * (zk[1] + zj[1])];
        (x, [t[1], -t[0]])
    };
    let (a0, b0, c0) = (a.clone(), b.clone(), c.clone());
    a.par_chunks_mut(n).zip(c.par_chunks_mut(n)).enumerate().for_each(|(py, (ra, rc))| {
        for px in 0..n {
            let (qx, qy) = ((n - px) % n, (n - py) % n);
            let (i, j) = (py * n + px, qy * n + qx);
            let (kr, kg) = split(a0[i], a0[j]);
            let (lr, lg) = split(b0[i], b0[j]);
            let (kb, lb) = split(c0[i], c0[j]);
            let (r, gg, bb) = (cmul(kr, lr), cmul(kg, lg), cmul(kb, lb));
            // r + i gg; b
            ra[px] = [(r[0] - gg[1]) * norm, (r[1] + gg[0]) * norm];
            rc[px] = [bb[0] * norm, bb[1] * norm];
        }
    });
    fft2d(&mut a, n, n, 1.0);
    fft2d(&mut c, n, n, 1.0);
    a.iter().zip(&c).map(|(ag, cb)| Vec3::new(ag[0], ag[1], cb[0])).collect()
}

/// flare_ghost.vert / .frag: a ghost's convolved grid drawn onto the image
/// (bilinear, the quad of its layout), added.
fn draw_ghost(out: &mut [Vec3], w: u32, h: u32, lay: Vec4, grid: &[Vec3]) {
    let n = FLARE_N as usize;
    let (x0, y0) = (lay.x, lay.y);
    let (x1, y1) = (lay.x + n as f32 * lay.z, lay.y + n as f32 * lay.z);
    let (px0, py0) = ((x0 - 0.5).ceil().max(0.0) as i64, (y0 - 0.5).ceil().max(0.0) as i64);
    let (px1, py1) = (((x1 - 0.5).ceil() as i64 - 1).min(w as i64 - 1), ((y1 - 0.5).ceil() as i64 - 1).min(h as i64 - 1));
    if px1 < px0 || py1 < py0 {
        return;
    }
    let at = |tx: i32, ty: i32| -> Vec3 {
        if tx < 0 || ty < 0 || tx >= n as i32 || ty >= n as i32 { Vec3::ZERO } else { grid[ty as usize * n + tx as usize] }
    };
    let wu = w as usize;
    out.par_chunks_mut(wu).enumerate().skip(py0 as usize).take((py1 - py0 + 1) as usize).for_each(|(y, row)| {
        for x in px0..=px1 {
            let t = (Vec2::new(x as f32 + 0.5, y as f32 + 0.5) - Vec2::new(x0, y0)) / lay.z - 0.5;
            let (ix, iy) = (t.x.floor() as i32, t.y.floor() as i32);
            let f = t - Vec2::new(ix as f32, iy as f32);
            let v = at(ix, iy).lerp(at(ix + 1, iy), f.x).lerp(at(ix, iy + 1).lerp(at(ix + 1, iy + 1), f.x), f.y);
            row[x as usize] += v.max(Vec3::ZERO);
        }
    });
}

// ------------------------------------------------------------------ FFT
/// In-place 2D FFT of an nx x ny complex grid (rows, then columns; radix 2,
/// forward dir = -1, inverse +1 unnormalised, as fft.comp).
pub fn fft2d(data: &mut [C], nx: usize, ny: usize, dir: f32) {
    let tw_x = twiddles(nx, dir);
    data.par_chunks_mut(nx).for_each(|row| fft1d(row, &tw_x));
    let tw_y = twiddles(ny, dir);
    // Columns: in strips, transposed into a scratch line.
    const STRIP: usize = 16;
    let ptr = SharedC(data.as_mut_ptr());
    (0..nx.div_ceil(STRIP)).into_par_iter().for_each(|s| {
        let p = ptr;
        let x0 = s * STRIP;
        let x1 = (x0 + STRIP).min(nx);
        let mut col = vec![[0.0f32; 2]; ny];
        for x in x0..x1 {
            for y in 0..ny {
                col[y] = unsafe { *p.0.add(y * nx + x) };
            }
            fft1d(&mut col, &tw_y);
            for y in 0..ny {
                unsafe { *p.0.add(y * nx + x) = col[y] };
            }
        }
    });
}

#[derive(Clone, Copy)]
struct SharedC(*mut C);
unsafe impl Send for SharedC {}
unsafe impl Sync for SharedC {}

fn twiddles(n: usize, dir: f32) -> Vec<C> {
    (0..n / 2)
        .map(|k| {
            let a = dir as f64 * 2.0 * std::f64::consts::PI * k as f64 / n as f64;
            [a.cos() as f32, a.sin() as f32]
        })
        .collect()
}

/// Iterative radix-2 FFT of one line (length a power of two).
fn fft1d(a: &mut [C], tw: &[C]) {
    let n = a.len();
    if n <= 1 {
        return;
    }
    let bits = n.trailing_zeros();
    for i in 0..n {
        let j = i.reverse_bits() >> (usize::BITS - bits);
        if j > i {
            a.swap(i, j);
        }
    }
    let mut len = 2;
    while len <= n {
        let half = len / 2;
        let step = n / len;
        for start in (0..n).step_by(len) {
            for k in 0..half {
                let w = tw[k * step];
                let (u, v) = (a[start + k], a[start + k + half]);
                let t = cmul(v, w);
                a[start + k] = [u[0] + t[0], u[1] + t[1]];
                a[start + k + half] = [u[0] - t[0], u[1] - t[1]];
            }
        }
        len <<= 1;
    }
}
