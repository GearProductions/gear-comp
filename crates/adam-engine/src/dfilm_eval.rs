//! Evaluation of the Digital Film node (GearFilm) on the GPU: exposure, emulsion
//! blur, film halo, adjustable bloom and halation, film stock table, grain.
//!
//! Blurs work on the whole image of the level, like GearFilm on its image: same
//! OpenCV reductions (INTER_AREA, REFLECT Gaussian blur, INTER_LINEAR). The glows (film halo,
//! bloom, halation) are computed on the image two levels down when that level exists, and added
//! at the level shown over the tiles asked for only (`Glow`). The grain is that of the
//! final render: always computed at full resolution, reduced levels
//! are its reduction (as a full-size render shown smaller), never a grain recomputed smaller.

use crate::dfilm::{adjust, color, effects, film, grain, post, post::Post, DigitalFilmParams};
use crate::*;

/// One glow (the film stock's halo, bloom, halation): its source (DfSrc's p[0..5], the v table for
/// bloom), its two blurs (a fraction of the long side, then a multiple of it), how they are added
/// (DfAdd's six numbers), and the words of its keys (`RADIUS`: the first blur in pixels).
struct Glow {
    src: [f32; 5],
    vlut: bool,
    radius: (f64, f64),
    add: [f32; 6],
    src_key: Vec<u64>,
    add_key: Vec<u64>,
}

/// In `Glow::add_key`: the first blur's radius in pixels at the level computed.
const RADIUS: u64 = u64::MAX;

/// Prepared effects (light leak, texture) of an image, kept from one evaluation to the next.
pub(crate) enum DfFx {
    Leak(Vec<u32>),
    /// Plane, paper fibres and drawn strokes, in half tiles.
    Texture(effects::TexturePlan, Option<Vec<Vec<u32>>>, HashMap<(u32, u32), Vec<u32>>),
    Frame(effects::FramePlan),
}

/// Grain noise of an image in half tiles (r, g, b; mono: the same plane everywhere).
pub(crate) struct DfNoise {
    /// Half tiles per level (0 = full resolution, then 2 × 2 averages): (tiles in x, tiles).
    levels: Vec<(u32, Vec<Vec<u32>>)>,
    /// Amplitude in density for 100 % intensity.
    sigma_d: f32,
    peak: f32,
    width: f32,
    mono: bool,
}

fn mat16(m: &color::M3) -> [f32; 16] {
    let mut p = [0.0f32; 16];
    for i in 0..3 {
        for j in 0..3 {
            p[i * 3 + j] = m[i][j] as f32;
        }
    }
    p
}

pub(crate) fn all_tiles(w: u32, h: u32) -> Vec<TileCoord> {
    let (gx, gy) = tile_grid(w, h);
    (0..gy).flat_map(|ty| (0..gx).map(move |tx| TileCoord { tx, ty })).collect()
}

pub(crate) fn hstr(s: &str) -> u64 {
    u64::from_le_bytes(blake3::hash(s.as_bytes()).as_bytes()[..8].try_into().unwrap())
}

fn fb(v: f32) -> u64 {
    v.to_bits() as u64
}

impl Engine {
    /// A "per-pixel" step on the `tiles` tiles of a map (key `hash`).
    fn df_stage(&mut self, hash: u64, level: u32, w: u32, h: u32, tiles: &[TileCoord], kernel: Kernel, make: &dyn Fn(Job) -> Job) -> HashMap<TileCoord, TileRef> {
        let mut res = HashMap::new();
        let mut jobs = Vec::new();
        for t in tiles {
            let key = TileKey { hash, level, tx: t.tx, ty: t.ty, part: 0 };
            if let Some(r) = self.lookup(key, false) {
                res.insert(*t, r);
                continue;
            }
            let Some(r) = self.alloc_ref(key, false) else { continue };
            jobs.push(make(Job::new(r[0], level, *t, w, h, [0.0; 16])));
            res.insert(*t, r);
        }
        if !jobs.is_empty() {
            self.dispatch(kernel, &jobs);
        }
        res
    }

    /// The `hash` map if all its `tiles` tiles are cached.
    fn df_cached(&mut self, hash: u64, level: u32, tiles: &[TileCoord]) -> Option<HashMap<TileCoord, TileRef>> {
        let mut m = HashMap::new();
        for t in tiles {
            m.insert(*t, self.lookup(TileKey { hash, level, tx: t.tx, ty: t.ty, part: 0 }, false)?);
        }
        Some(m)
    }

    /// GearFilm's `film._blur` on a full `w` × `h` map: returns (map, key).
    fn df_blur(&mut self, src: &HashMap<TileCoord, TileRef>, sh: u64, level: u32, w: u32, h: u32, sigma: f64) -> (HashMap<TileCoord, TileRef>, u64) {
        if sigma < 0.3 {
            return (src.clone(), sh);
        }
        let h0 = hash_words(&[sh, 0xDFB1, sigma.to_bits()]);
        let full = all_tiles(w, h);
        if let Some(m) = self.df_cached(h0, level, &full) {
            return (m, h0);
        }
        let mut f = 1u32;
        while sigma / f as f64 > 12.0 && w.min(h) / (f * 2) > 32 {
            f *= 2;
        }
        let (gx, gy) = tile_grid(w, h);
        let (bw, bh, base) = if f > 1 {
            let (sw, shh) = (w / f, h / f);
            let tab = self.map_table(src, gx, gy);
            let m = self.df_stage(hash_words(&[h0, 1]), level, sw, shh, &all_tiles(sw, shh), Kernel::DfArea, &|mut j: Job| {
                j.pad0 = w;
                j.pad1 = h;
                j.pad2 = tab;
                j
            });
            (sw, shh, m)
        } else {
            (w, h, src.clone())
        };
        let k = grain::cv_gauss_kernel(sigma / f as f64);
        let mut kw = vec![k.len() as u32];
        kw.extend(k.iter().map(|v| v.to_bits()));
        let Some(ko) = self.push_aux(&kw) else { return (src.clone(), sh) };
        let (bgx, bgy) = tile_grid(bw, bh);
        let small = all_tiles(bw, bh);
        let tab = self.map_table(&base, bgx, bgy);
        let hm = self.df_stage(hash_words(&[h0, 2]), level, bw, bh, &small, Kernel::DfGauss, &|mut j: Job| {
            j.pad0 = bw;
            j.pad1 = bh;
            j.pad2 = tab;
            j.pad3 = ko;
            j
        });
        let tab = self.map_table(&hm, bgx, bgy);
        let vh = if f > 1 { hash_words(&[h0, 3]) } else { h0 };
        let vm = self.df_stage(vh, level, bw, bh, &small, Kernel::DfGauss, &|mut j: Job| {
            j.pad0 = bw;
            j.pad1 = bh;
            j.pad2 = tab;
            j.pad3 = ko;
            j.p[0] = 1.0;
            j
        });
        // the horizontal pass is read: its room back (a full map when the blur is not reduced)
        self.df_free(&[&hm], &[&vm, src]);
        if f == 1 {
            return (vm, h0);
        }
        let tab = self.map_table(&vm, bgx, bgy);
        let m = self.df_stage(h0, level, w, h, &full, Kernel::DfLinup, &|mut j: Job| {
            j.pad0 = bw;
            j.pad1 = bh;
            j.pad2 = tab;
            j
        });
        self.df_free(&[&base, &vm], &[&m, src]);
        (m, h0)
    }

    /// Gives the slots of maps no longer read in this frame (`dead`) back to the pool, except
    /// those also in a map still needed (`keep`: a blur too small returns its source, a cached
    /// step can be shared). Without it every whole-image step of the film chain stays in the
    /// pool until the end of the frame: at full resolution, a film stock with halation plus
    /// bloom and halation holds some fifteen maps of the image, 5.4 GB for 45 Mpx, more than
    /// the pool of an 8 GB card, and the view then never completes. Each dispatch is a compute
    /// pass of its own, recorded in order: a slot taken again later in the frame is written
    /// after the passes that read it. These maps are only reused when nothing upstream nor the
    /// film settings changed, and then the film map itself is found in the cache.
    fn df_free(&mut self, dead: &[&HashMap<TileCoord, TileRef>], keep: &[&HashMap<TileCoord, TileRef>]) {
        let kept: HashSet<u32> = keep.iter().flat_map(|m| m.values().map(|r| r[0])).collect();
        let mut gone: HashSet<u32> = HashSet::new();
        for m in dead {
            for r in m.values() {
                let s = r[0];
                if s == NONE || kept.contains(&s) || self.held.contains(&s) || !gone.insert(s) {
                    continue;
                }
                if self.slot_key[s as usize].is_some_and(|k| self.pinned.contains(&k.hash)) {
                    continue;
                }
                self.release(s);
            }
        }
    }

    /// E + wa·A + wb·B (× colour) on a full map.
    #[allow(clippy::too_many_arguments)]
    fn df_add(&mut self, e: &HashMap<TileCoord, TileRef>, a: &HashMap<TileCoord, TileRef>, b: &HashMap<TileCoord, TileRef>, hash: u64, level: u32, w: u32, h: u32, tiles: &[TileCoord], k: [f32; 6]) -> HashMap<TileCoord, TileRef> {
        self.df_stage(hash, level, w, h, tiles, Kernel::DfAdd, &|mut j: Job| {
            let t = TileCoord { tx: j.tx, ty: j.ty };
            j.a[0] = e.get(&t).map_or(NONE, |r| r[0]);
            j.a[1] = a.get(&t).map_or(NONE, |r| r[0]);
            j.a[2] = b.get(&t).map_or(NONE, |r| r[0]);
            j.p[..6].copy_from_slice(&k);
            j
        })
    }

    /// The glows added to `e` (key `eh`) in order at `level` (`w` × `h`, all its tiles `all`), each
    /// from the threshold of the image so far, as GearFilm does; with `sum`, their sum alone too
    /// (from no image) and its key. The maps read are given back to the pool, `keep` excepted.
    #[allow(clippy::too_many_arguments)]
    fn df_glows(
        &mut self,
        glows: &[Glow],
        mut e: HashMap<TileCoord, TileRef>,
        mut eh: u64,
        level: u32,
        w: u32,
        h: u32,
        all: &[TileCoord],
        vl: u32,
        keep: &HashMap<TileCoord, TileRef>,
        sum: bool,
    ) -> (HashMap<TileCoord, TileRef>, u64, Option<(HashMap<TileCoord, TileRef>, u64)>) {
        let long = w.max(h) as f64;
        let mut total: Option<(HashMap<TileCoord, TileRef>, u64)> = sum.then(|| (HashMap::new(), 0xDF_40));
        for g in glows {
            let mut words = vec![eh];
            words.extend(&g.src_key);
            let sh = hash_words(&words);
            let src = self.df_stage(sh, level, w, h, all, Kernel::DfSrc, &|mut j: Job| {
                j.a[0] = e.get(&TileCoord { tx: j.tx, ty: j.ty }).map_or(NONE, |r| r[0]);
                j.p[..5].copy_from_slice(&g.src);
                if g.vlut {
                    j.pad3 = vl;
                }
                j
            });
            let r = g.radius.0 * long;
            let (g1, _) = self.df_blur(&src, sh, level, w, h, r);
            let (g2, _) = self.df_blur(&src, sh, level, w, h, r * g.radius.1);
            let mut words = vec![eh];
            words.extend(g.add_key.iter().map(|&k| if k == RADIUS { r.to_bits() } else { k }));
            eh = hash_words(&words);
            let next = self.df_add(&e, &g1, &g2, eh, level, w, h, all, g.add);
            let mut keep_now = vec![&next, keep];
            let new_total = total.as_ref().map(|(t, th)| {
                let th = hash_words(&[*th, eh]);
                (self.df_add(t, &g1, &g2, th, level, w, h, all, g.add), th)
            });
            if let Some((t, _)) = &new_total {
                keep_now.push(t);
            }
            let old_total = total.take().map(|t| t.0).unwrap_or_default();
            self.df_free(&[&src, &g1, &g2, &e, &old_total], &keep_now);
            total = new_total;
            e = next;
        }
        (e, eh, total)
    }

    /// Cached f32 table (`key`), computed by `make` when first needed.
    fn df_table(&mut self, key: String, make: &dyn Fn() -> Vec<f32>) -> Arc<Vec<u32>> {
        if let Some(wv) = self.df_luts.get(&key) {
            return wv.clone();
        }
        let wv: Arc<Vec<u32>> = Arc::new(make().iter().map(|v| v.to_bits()).collect());
        if self.df_luts.len() > 8 {
            self.df_luts.clear();
        }
        self.df_luts.insert(key, wv.clone());
        wv
    }

    fn df_vlut(&mut self) -> u32 {
        let words: Vec<u32> = film::v_lut().iter().map(|v| v.to_bits()).collect();
        self.push_aux(&words).unwrap_or(NONE)
    }

    /// Tiles `tiles` of Digital Film node `n` at level `level` (key `hash`).
    pub(crate) fn dfilm_eval(&mut self, n: usize, dp: &DigitalFilmParams, inp: usize, level: u32, hash: u64, tiles: &[TileCoord]) -> Vec<TileRef> {
        let (w, h) = self.graph.size(n, &self.sources);
        let stock = if dp.film.enabled { film::stock(&dp.film.stock) } else { None };
        // film stock curve cut: neutral tones and colours, the rest of the film stock kept
        let neutral = if dp.film.curve { None } else { stock.map(|s| s.without_curve()) };
        let stock_look: Option<&film::Stock> = if dp.film.curve { stock } else { neutral.as_ref() };
        let g = &dp.grain;
        let gsrc = if g.source == "film" { stock } else { film::stock(&g.source) };
        let mut prof = grain::profile(gsrc.map(|s| &s.grain), gsrc.map_or("bw", |s| s.category.as_str()));
        prof.model = g.model;
        if stock.is_some() && dp.film.push != 0.0 {
            prof.rms *= film::push_grain_factor(dp.film.push as f64);
        }
        let grain_on = g.enabled && g.intensity > 0.0 && prof.rms > 0.0;
        // colour filter and B&W mixer: sensitivity of a B&W film stock, otherwise conversion
        let filt = if dp.bw_filter.enabled { adjust::filter_transmission(&dp.bw_filter.filter, dp.bw_filter.intensity) } else { [1.0; 3] };
        let m = &dp.bw_mixer;
        let mix: Vec<(String, f32)> = if m.enabled {
            [("red", m.red), ("yellow", m.yellow), ("green", m.green), ("cyan", m.cyan), ("blue", m.blue), ("magenta", m.magenta)]
                .iter()
                .filter(|(_, v)| *v != 0.0)
                .map(|(k, v)| (k.to_string(), *v))
                .collect()
        } else {
            Vec::new()
        };
        let bw_convert = (dp.bw_filter.enabled || dp.bw_mixer.enabled) && !stock.is_some_and(|s| s.monochrome());
        // grain noise (full resolution of the input image)
        let (iw0, ih0) = self.graph.size(inp, &self.sources);
        let mono = g.mono || stock.is_some_and(|s| s.monochrome()) || bw_convert;
        let pitch = grain::pitch_um(iw0.max(ih0), &g.format, g.custom_mm);
        let seed = if dp.animate_grain { g.seed.wrapping_add(self.graph.frame as u32) } else { g.seed };
        let nh = hash_words(&[iw0 as u64, ih0 as u64, hstr(&format!("{prof:?}")), pitch.to_bits(), fb(g.size), mono as u64, seed as u64, 0xDF_0A]);
        let mut hash = hash;
        // grain computed by the GPU, tile by tile (no wait, no provisional image);
        // GEAR_COMP_GRAIN_C1: GearFilm's old grain, bit for bit (computed in one block on the CPU)
        let gpu_grain = if grain_on && std::env::var_os("GEAR_COMP_GRAIN_C1").is_none() { grain::gpu_grain(&prof, pitch, 100.0, g.size as f64, mono, level) } else { None };
        let wanted_grain = grain_on && gpu_grain.is_none();
        let mut grain_on = grain_on;
        if gpu_grain.is_some() {
            self.df_want.remove(&n);
            self.df_mark(n, None);
        }
        if wanted_grain {
            self.df_want.insert(n, nh);
        }
        if wanted_grain && !self.df_noise.contains_key(&nh) {
            if self.exact {
                if let Some(h) = self.df_pending.remove(&nh) {
                    if let Ok(Some(nz)) = h.join() {
                        self.df_noise.insert(nh, nz);
                    }
                }
            } else {
                match self.df_pending.get(&nh) {
                    Some(h) if h.is_finished() => {
                        if let Some(Ok(Some(nz))) = self.df_pending.remove(&nh).map(|h| h.join()) {
                            self.df_store(nh, nz);
                        }
                        self.df_start_next();
                    }
                    Some(_) => {}
                    None => {
                        let (pf, sz) = (prof.clone(), g.size as f64);
                        self.df_next = Some((nh, Box::new(move || grain::noise(iw0 as usize, ih0 as usize, &pf, pitch, 100.0, sz, mono, seed).map(|nz| Arc::new(noise_tiles(&nz, iw0, ih0))))));
                        self.df_start_next();
                    }
                }
                if !self.df_noise.contains_key(&nh) {
                    // provisional: without grain, at the displayed level, under another key
                    grain_on = false;
                    hash ^= 0xDF9E_4D1A_6E00_0001;
                }
            }
        }
        if wanted_grain {
            self.df_mark(n, if grain_on { None } else { Some(nh) });
        }
        let key_of = |t: TileCoord| TileKey { hash, level, tx: t.tx, ty: t.ty, part: 0 };

        // texture and frame: the reduced full resolution; the grain, however, is computed at the
        // displayed level with the noise reduced by averaging (same look, without recomputing the whole comp at
        // full definition); at 100 % and on export, the noise is exactly the full render's
        let tx = &dp.texture;
        let tex_on = tx.enabled && tx.opacity > 0.0 && effects::TEXTURE_KINDS.contains(&tx.kind.as_str());
        let fr = &dp.frame;
        let frame_on = fr.enabled && effects::FRAME_KINDS.contains(&fr.kind.as_str());
        if (tex_on || frame_on) && level > 0 {
            let (cw, ch) = level_size(w, h, level - 1);
            let (cgx, cgy) = tile_grid(cw, ch);
            let mut children: Vec<TileCoord> = tiles
                .iter()
                .flat_map(|t| (0..4u32).map(move |k| TileCoord { tx: t.tx * 2 + k % 2, ty: t.ty * 2 + k / 2 }))
                .filter(|c| c.tx < cgx && c.ty < cgy)
                .collect();
            children.sort();
            children.dedup();
            let cv = self.eval(n, RGBA, level - 1, &children);
            let cmap: HashMap<TileCoord, TileRef> = children.iter().copied().zip(cv).collect();
            let mut out = vec![NO_TILE; tiles.len()];
            let mut jobs = Vec::with_capacity(tiles.len());
            for (i, t) in tiles.iter().enumerate() {
                let Some(r) = self.alloc_ref(key_of(*t), false) else { continue };
                let mut j = Job::new(r[0], level, *t, cw, ch, [0.0; 16]);
                for k in 0..4u32 {
                    let c = TileCoord { tx: t.tx * 2 + k % 2, ty: t.ty * 2 + k / 2 };
                    j.a[k as usize] = cmap.get(&c).map_or(NONE, |r| r[0]);
                }
                jobs.push(j);
                out[i] = r;
            }
            self.dispatch(Kernel::Mip, &jobs);
            return out;
        }

        let (cw, ch) = (w, h);
        let (w, h) = self.graph.size(inp, &self.sources);
        let (lw, lh) = level_size(w, h, level);
        let long = lw.max(lh) as f64;
        // with a frame, the whole image is computed (own keys), then laid onto the canvas
        let img_hash = hash_words(&[hash, 0xDF_30]);
        let img_key = |t: TileCoord| TileKey { hash: img_hash, level, tx: t.tx, ty: t.ty, part: 0 };
        let all_img = all_tiles(lw, lh);
        let (out_tiles, out_key): (&[TileCoord], &dyn Fn(TileCoord) -> TileKey) = if frame_on { (&all_img, &img_key) } else { (tiles, &key_of) };
        let sp = color::spaces();
        let m_in = mat16(&sp.acescg_to_work);
        let stock_hal = stock.and_then(|s| s.halation.as_object()).filter(|o| o.get("strength").and_then(|v| v.as_f64()).unwrap_or(0.0) > 0.0);
        let softness = stock.map_or(0.0, |s| s.softness);
        let bloom_on = dp.bloom.enabled && dp.bloom.amount > 0.0;
        let hal_on = dp.halation.enabled && dp.halation.amount > 0.0;
        // the glows, in their order (each one's source is the image with the glows before it)
        let mut glows: Vec<Glow> = Vec::new();
        // film halo (film stocks without an anti-halation layer)
        if let Some(hal) = stock_hal {
            let num = |k: &str, d: f64| hal.get(k).and_then(|v| v.as_f64()).unwrap_or(d);
            let strength = num("strength", 0.0) as f32;
            let thr = num("threshold", 1.0) as f32;
            let col = hal.get("color").and_then(|v| v.as_array()).map(|a| [0, 1, 2].map(|i| a.get(i).and_then(|v| v.as_f64()).unwrap_or(0.0) as f32)).unwrap_or([1.0, 0.3, 0.05]);
            glows.push(Glow {
                src: [0.0, thr, 0.0, 0.0, 0.0],
                vlut: false,
                radius: (num("radius", 0.006), 3.0),
                add: [0.7 * strength, 0.3 * strength, col[0], col[1], col[2], 1.0],
                src_key: vec![0xDF_02, fb(thr)],
                add_key: vec![0xDF_03, fb(strength), fb(thr), RADIUS, fb(col[0]), fb(col[1]), fb(col[2])],
            });
        }
        if bloom_on {
            let b = &dp.bloom;
            let thr = film::MID * 2f32.powf(-1.0 + 4.0 * b.threshold / 100.0);
            let sat = b.saturation / 100.0;
            let k = 0.8 * (b.amount / 100.0);
            glows.push(Glow {
                src: [2.0, thr, film::E_LOG_LO as f32, film::E_LOG_HI as f32, sat],
                vlut: true,
                radius: (0.002 + 0.02 * b.radius as f64 / 100.0, 3.0),
                add: [0.65 * k, 0.35 * k, 1.0, 1.0, 1.0, 0.0],
                src_key: vec![0xDF_04, fb(thr), fb(sat)],
                add_key: vec![0xDF_05, fb(k), RADIUS],
            });
        }
        if hal_on {
            let p = &dp.halation;
            let amount = p.amount / 100.0;
            let stops = 0.5 + 4.0 * p.threshold / 100.0 - if p.no_remjet { 1.0 } else { 0.0 };
            let thr = film::MID * 2f32.powf(stops);
            let spread = p.spread / 100.0;
            let hue = p.hue / 100.0;
            let col = [1.0, 0.06 + 0.36 * hue, 0.015 + 0.03 * hue];
            let strength = 0.9 * amount * if p.no_remjet { 1.8 } else { 1.0 };
            glows.push(Glow {
                src: [1.0, thr, 0.0, 0.0, 0.0],
                vlut: false,
                radius: (0.0012 + 0.008 * p.radius as f64 / 100.0, 4.0),
                add: [(1.0 - 0.6 * spread) * strength, 0.6 * spread * strength, col[0], col[1], col[2], 1.0],
                src_key: vec![0xDF_06, fb(thr)],
                add_key: vec![0xDF_07, fb(strength), fb(spread), RADIUS, fb(hue)],
            });
        }
        // the glows from the image two levels down (a quarter of the size: their blurs are wide, the
        // halation's narrowest is still 2.5 px there), then added at this level over the tiles asked
        // for: a change of the film computed the whole image at full resolution, 14 passes with bloom
        // and halation (8 images a second at 100 % on a 51 Mpx RAW on an RTX 2070), and its input, the
        // whole development at full resolution, had to be held. The sources are thresholded after the
        // reduction: highlights smaller than 4 pixels glow a little less
        let glow_level = (level + 2).min(adam_core::level_count(w, h).saturating_sub(1));
        let reduced = !glows.is_empty() && glow_level > level;
        // steps that need the whole image: blurs before the film stock, micro-contrast, optical blur
        let c = &dp.contrast;
        let micro_on = c.enabled && c.micro != 0.0;
        let b = &dp.blur;
        let blur_sigma = (b.radius as f64 / 100.0 * 0.012 * (lw as f64).hypot(lh as f64)) as f32;
        let blur_on = b.enabled && blur_sigma >= 0.3 && b.blend != 0.0;
        let spatial = softness > 0.0 || (!glows.is_empty() && !reduced) || micro_on || blur_on || frame_on;
        let full = all_tiles(lw, lh);
        let work: Vec<TileCoord> = if spatial { full.clone() } else { tiles.to_vec() };

        let inp_hash = self.graph.get(inp).map_or(0, |x| x.hash);
        // display-referred chain (otherwise linear scene exposure)
        let disp = if dp.display_mode { self.df_display(&dp.display, &dp.view) } else { None };
        let film_key = format!("{:?}{:?}{:?}{:?}{:?}{:?}{}{:?}", dp.exposure, dp.film, dp.bloom, dp.halation, dp.bw_filter, dp.bw_mixer, disp.is_some(), (&dp.display, &dp.view));
        let gain0 = crate::color_ops::exposure_gain(dp.exposure);
        let hfilm = hash_words(&[inp_hash, 0xDF_F1, hstr(&film_key), reduced as u64]);
        let ins = self.eval(inp, RGBA, level, &work);
        let in_map: HashMap<TileCoord, TileRef> = work.iter().copied().zip(ins).collect();

        let film_map = match self.df_cached(hfilm, level, &work) {
            Some(m) => m,
            None => {
                // exposure
                let gain = crate::color_ops::exposure_gain(dp.exposure);
                let clamp = stock.is_some();
                let mut eh = hash_words(&[inp_hash, 0xDF_01, fb(gain), clamp as u64, hstr(&film_key)]);
                let eh0 = eh;
                // tables of this step (up to ~25 MB) together in the aux buffer
                self.aux_reserve(32 << 20);
                let (mut d_fwd, mut d_elut) = (NONE, NONE);
                if let Some(l) = &disp {
                    d_fwd = self.push_aux_shared(&l.0).unwrap_or(NONE);
                    let el: Vec<u32> = dfilm::display::neutral_e_lut().iter().map(|v| v.to_bits()).collect();
                    d_elut = self.push_aux(&el).unwrap_or(NONE);
                }
                let disp_on = d_fwd != NONE && d_elut != NONE;
                let mut e = self.df_stage(eh, level, lw, lh, &work, Kernel::DfIn, &|mut j: Job| {
                    j.p = m_in;
                    j.p[9] = gain;
                    j.p[10] = clamp as u32 as f32;
                    if disp_on {
                        j.p[11] = 1.0;
                        j.pad3 = d_fwd;
                        j.pad2 = d_elut;
                    }
                    j.a[4] = in_map.get(&TileCoord { tx: j.tx, ty: j.ty }).map_or(NONE, |r| r[0]);
                    j
                });
                // emulsion blur
                if softness > 0.0 {
                    let (b, bh) = self.df_blur(&e, eh, level, lw, lh, softness / 1000.0 * long);
                    self.df_free(&[&e], &[&b, &in_map]);
                    (e, eh) = (b, bh);
                }
                let vl_glow = if bloom_on { self.df_vlut() } else { NONE };
                if reduced {
                    // the image two levels down, its own exposure (and emulsion blur), its glows, and
                    // their sum alone (from no image)
                    let (gw, gh) = level_size(w, h, glow_level);
                    let gall = all_tiles(gw, gh);
                    let gins = self.eval(inp, RGBA, glow_level, &gall);
                    let gin: HashMap<TileCoord, TileRef> = gall.iter().copied().zip(gins).collect();
                    let mut ge = self.df_stage(eh0, glow_level, gw, gh, &gall, Kernel::DfIn, &|mut j: Job| {
                        j.p = m_in;
                        j.p[9] = gain;
                        j.p[10] = clamp as u32 as f32;
                        if disp_on {
                            j.p[11] = 1.0;
                            j.pad3 = d_fwd;
                            j.pad2 = d_elut;
                        }
                        j.a[4] = gin.get(&TileCoord { tx: j.tx, ty: j.ty }).map_or(NONE, |r| r[0]);
                        j
                    });
                    let mut geh = eh0;
                    if softness > 0.0 {
                        let (b, bh) = self.df_blur(&ge, geh, glow_level, gw, gh, softness / 1000.0 * gw.max(gh) as f64);
                        self.df_free(&[&ge], &[&b, &in_map]);
                        (ge, geh) = (b, bh);
                    }
                    let (ge, _, sum) = self.df_glows(&glows, ge, geh, glow_level, gw, gh, &gall, vl_glow, &in_map, true);
                    let (gsum, gsh) = sum.unwrap_or_default();
                    // brought to this level over the tiles asked for, and added
                    let (ggx, ggy) = tile_grid(gw, gh);
                    let tab = self.map_table(&gsum, ggx, ggy);
                    let up = self.df_stage(hash_words(&[gsh, 0xDF_41]), level, lw, lh, &work, Kernel::DfLinup, &|mut j: Job| {
                        j.pad0 = gw;
                        j.pad1 = gh;
                        j.pad2 = tab;
                        j
                    });
                    eh = hash_words(&[eh, gsh, 0xDF_42]);
                    let sum = self.df_add(&e, &up, &HashMap::new(), eh, level, lw, lh, &work, [1.0, 0.0, 1.0, 1.0, 1.0, 0.0]);
                    self.df_free(&[&e, &up, &ge, &gsum], &[&sum, &in_map]);
                    e = sum;
                } else if !glows.is_empty() {
                    let (ge, geh, _) = self.df_glows(&glows, e, eh, level, lw, lh, &full, vl_glow, &in_map, false);
                    (e, eh) = (ge, geh);
                }
                // film stock (3D table on the neutral render), intensity blend
                let mut p = m_in;
                let (mut vl, mut lut) = (NONE, NONE);
                if let Some(s) = stock_look {
                    let push = (dp.film.push as f64 * 100.0).round() / 100.0;
                    let mono = s.monochrome();
                    let (f_filt, f_mix) = if mono { (filt, mix.clone()) } else { ([1.0; 3], Vec::new()) };
                    let needs_norm = s.ir.is_some() || !f_mix.is_empty() || s.bw.as_ref().and_then(|b| b.get("mixer")).is_some();
                    let nk = if needs_norm { (self.df_norm(inp, inp_hash, gain0, disp.clone()).log2() * 10.0).round() / 10.0 } else { 0.0 };
                    let norm = 2f32.powf(nk);
                    let key = format!("film|{}|{push}|{f_filt:?}|{f_mix:?}|{nk}{}", dp.film.stock, if dp.film.curve { "" } else { "|no curve" });
                    let words = self.df_table(key, &|| film::film_lut(s, f_filt, &f_mix, norm, push));
                    vl = self.df_vlut();
                    lut = self.push_aux_shared(&words).unwrap_or(NONE);
                    p[9] = dp.film.intensity / 100.0;
                    p[10] = if vl != NONE && lut != NONE { 1.0 } else { 0.0 };
                    p[11] = film::E_LOG_LO as f32;
                    p[12] = film::E_LOG_HI as f32;
                }
                let mut bw_block = NONE;
                if bw_convert {
                    let wts = [0.30f32, 0.45, 0.25];
                    let wf = [0, 1, 2].map(|i| wts[i] * filt[i]);
                    let sum = (wf[0] + wf[1] + wf[2]).max(1e-6);
                    let mut blk: Vec<u32> = wf.map(|v| (v / sum).to_bits()).to_vec();
                    let mx: Vec<(f32, f32)> = mix.iter().filter_map(|(k, v)| adjust::hue_center(k).map(|c| (c, *v))).collect();
                    blk.push(mx.len() as u32);
                    blk.extend(sp.work_to_lms.iter().flatten().map(|v| v.to_bits()));
                    blk.extend(sp.m2.iter().flatten().map(|v| v.to_bits()));
                    for (c, v) in mx {
                        blk.extend([c.to_bits(), v.to_bits()]);
                    }
                    bw_block = self.push_aux(&blk).unwrap_or(NONE);
                }
                let film = self.df_stage(hfilm, level, lw, lh, &work, Kernel::DfFilm, &|mut j: Job| {
                    let t = TileCoord { tx: j.tx, ty: j.ty };
                    j.b[0] = bw_block;
                    if disp_on {
                        j.b[1] = d_fwd;
                    }
                    j.p = p;
                    j.pad2 = vl;
                    j.pad3 = lut;
                    j.a[0] = e.get(&t).map_or(NONE, |r| r[0]);
                    j.a[4] = in_map.get(&t).map_or(NONE, |r| r[0]);
                    j
                });
                self.df_free(&[&e], &[&film, &in_map]);
                film
            }
        };

        // grain (full resolution), micro-contrast, end of chain, optics, then ACEScg
        let vig_on = dp.vignette.enabled && dp.vignette.amount != 0.0;
        let lk = &dp.light_leak;
        let leak_on = lk.enabled && lk.opacity > 0.0;
        let finish = blur_on || vig_on || leak_on || tex_on;
        let ident = mat16(&[[1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]]);
        let mut po = if finish { ident } else { mat16(&sp.work_to_acescg) };
        // tiles of the output step: the whole image if a blur follows
        let pre_tiles: Vec<TileCoord> = if blur_on { full.clone() } else { out_tiles.to_vec() };
        let grain_tiles: Vec<TileCoord> = if micro_on { full.clone() } else { pre_tiles.clone() };
        let mut noise_map: HashMap<TileCoord, TileRef> = HashMap::new();
        let mut gp = ident;
        if let Some((words, sigma_d, peak, width)) = &gpu_grain {
            let off = self.push_aux(words).unwrap_or(NONE);
            let nterms = (words.len() / 6) as u32;
            let hn = hash_words(&[nh, 0xDF_6B, seed as u64]);
            noise_map = self.df_stage(hn, level, lw, lh, &grain_tiles, Kernel::Grain, &|mut j: Job| {
                j.pad0 = nterms;
                j.pad1 = seed;
                j.pad2 = off;
                j
            });
            for q in [&mut po, &mut gp] {
                q[9] = sigma_d * g.intensity / 100.0;
                q[10] = *peak;
                q[11] = *width;
                q[12] = mono as u32 as f32;
            }
        } else if grain_on {
            let noise = match self.df_noise.get(&nh) {
                Some(nz) => Some(nz.clone()),
                None => {
                    let nz = grain::noise(iw0 as usize, ih0 as usize, &prof, pitch, 100.0, g.size as f64, mono, seed).map(|nz| Arc::new(noise_tiles(&nz, iw0, ih0)));
                    if let Some(nz) = &nz {
                        self.df_store(nh, nz.clone());
                    }
                    nz
                }
            };
            if let Some((ngx, ntiles)) = noise.as_ref().and_then(|nz| nz.levels.get(level as usize)) {
                let nz = noise.as_ref().unwrap();
                let mut items: Vec<(u32, &[u32])> = Vec::new();
                for t in &grain_tiles {
                    let key = TileKey { hash: nh, level, tx: t.tx, ty: t.ty, part: 0 };
                    if let Some(r) = self.lookup(key, false) {
                        noise_map.insert(*t, r);
                    } else if let Some(r) = self.alloc_ref(key, false) {
                        let Some(words) = ntiles.get((t.ty * ngx + t.tx) as usize) else { continue };
                        items.push((r[0], words));
                        noise_map.insert(*t, r);
                    }
                }
                self.upload_batch(&items);
                for q in [&mut po, &mut gp] {
                    q[9] = nz.sigma_d * g.intensity / 100.0;
                    q[10] = nz.peak;
                    q[11] = nz.width;
                    q[12] = nz.mono as u32 as f32;
                }
            }
        }
        // micro-contrast: whole grained image, log2 Y, blur (OpenCV, REFLECT_101 border)
        let mut src_map = film_map;
        let mut micro: Option<(HashMap<TileCoord, TileRef>, HashMap<TileCoord, TileRef>)> = None;
        if micro_on {
            let hg = hash_words(&[hash, 0xDF_10]);
            let gm = self.df_stage(hg, level, lw, lh, &full, Kernel::DfOut, &|mut j: Job| {
                let t = TileCoord { tx: j.tx, ty: j.ty };
                j.p = gp;
                j.pad3 = NONE;
                j.a[0] = src_map.get(&t).map_or(NONE, |r| r[0]);
                j.a[1] = noise_map.get(&t).map_or(NONE, |r| r[0]);
                j
            });
            let luma = sp.work_to_xyz50[1].map(|v| v as f32);
            let hl = hash_words(&[hash, 0xDF_11]);
            let ly = self.df_stage(hl, level, lw, lh, &full, Kernel::DfLogy, &|mut j: Job| {
                j.a[0] = gm.get(&TileCoord { tx: j.tx, ty: j.ty }).map_or(NONE, |r| r[0]);
                j.p[..3].copy_from_slice(&luma);
                j
            });
            let base = self.df_gauss(&ly, hl, level, lw, lh, long * 0.01, true);
            po[13] = c.micro / 100.0 * 0.7;
            src_map = gm;
            noise_map.clear();
            micro = Some((base, ly));
        }
        // end of chain (print, retouch, film stock HSL…): 3D table
        // end-of-chain tables together in the aux buffer
        self.aux_reserve(32 << 20);
        let post = Post::new(dp, stock_look);
        let mut post_off = NONE;
        if !post.is_empty() {
            let words = self.df_table(format!("post|{}", post.key()), &|| post.lut());
            post_off = self.push_aux_shared(&words).unwrap_or(NONE);
        }
        let d_inv = match (&disp, finish) {
            (Some(l), _) => self.push_aux_shared(&l.1).unwrap_or(NONE),
            _ => NONE,
        };
        let out_inv = if finish { NONE } else { d_inv };
        let make_out = |mut j: Job| {
            let t = TileCoord { tx: j.tx, ty: j.ty };
            j.p = po;
            j.pad3 = post_off;
            j.b[0] = out_inv;
            j.a[0] = src_map.get(&t).map_or(NONE, |r| r[0]);
            j.a[1] = noise_map.get(&t).map_or(NONE, |r| r[0]);
            // Grain node: the grain added to the input as it is, instead of the image brought
            // through the display tables and back
            j.a[4] = if dp.grain_only { in_map.get(&t).map_or(NONE, |r| r[0]) } else { NONE };
            if let Some((base, ly)) = &micro {
                j.a[2] = base.get(&t).map_or(NONE, |r| r[0]);
                j.a[3] = ly.get(&t).map_or(NONE, |r| r[0]);
            }
            j
        };
        if !finish {
            let refs = self.df_final(out_tiles, out_key, level, lw, lh, Kernel::DfOut, &make_out);
            return if frame_on { self.df_frame(dp, refs, &all_img, lw, lh, (cw, ch), tiles, &key_of) } else { refs };
        }
        // optics (pipeline.finish): vignetted blur / soft focus, vignetting
        let hp = hash_words(&[hash, 0xDF_12]);
        let pre = self.df_stage(hp, level, lw, lh, &pre_tiles, Kernel::DfOut, &make_out);
        let blurred = if blur_on { Some(self.df_blur(&pre, hp, level, lw, lh, blur_sigma as f64).0) } else { None };
        // light leak: low-definition field, resampled by the GPU
        let mut leak_off = NONE;
        if leak_on {
            let key = hash_words(&[lw as u64, lh as u64, hstr(&lk.position), hstr(&lk.style), lk.seed as u64, 0xDF_21]);
            let fx = self.df_effect(key, &|| {
                let f = effects::light_leak(lw as usize, lh as usize, &lk.position, &lk.style, lk.seed);
                DfFx::Leak(field_words(&f, lw, lh))
            });
            if let DfFx::Leak(words) = &*fx {
                leak_off = self.push_aux(words).unwrap_or(NONE);
            }
        }
        // texture: drawn strokes or stain map (blurred), fields, paper fibres
        let (mut tex_kind, mut f1, mut f2, mut stain, mut dust_k) = (0u32, NONE, NONE, [0f32; 3], 0f32);
        let mut tex_map: Option<HashMap<TileCoord, TileRef>> = None;
        let mut fib_map: HashMap<TileCoord, TileRef> = HashMap::new();
        if tex_on {
            let key = hash_words(&[lw as u64, lh as u64, hstr(&tx.kind), tx.seed as u64, 0xDF_22]);
            let fx = self.df_effect(key, &|| {
                let plan = effects::texture(&tx.kind, 1.0, tx.seed, lw as usize, lh as usize).expect("texture");
                let fib = plan.fibers.as_ref().map(|f| plane_tiles(f, lw, lh));
                let drawn = effects::draw_tiles(&plan.shapes, lw as usize, lh as usize, TILE as usize);
                DfFx::Texture(plan, fib, drawn)
            });
            if let DfFx::Texture(plan, fib, drawn) = &*fx {
                tex_kind = plan.kind;
                stain = plan.stain;
                dust_k = if plan.kind == 5 { tx.opacity / 100.0 * 0.7 } else { tx.opacity / 100.0 };
                let fw: Vec<Vec<u32>> = plan.fields.iter().map(|f| field_words(f, lw, lh)).collect();
                if let Some(w0) = fw.first() {
                    f1 = self.push_aux(w0).unwrap_or(NONE);
                }
                if let Some(w1) = fw.get(1) {
                    f2 = self.push_aux(w1).unwrap_or(NONE);
                }
                let hm = hash_words(&[key, 1]);
                if !plan.shapes.is_empty() {
                    // strokes drawn on the CPU (like OpenCV), sent tile by tile
                    let mut drawn_map: HashMap<TileCoord, TileRef> = HashMap::new();
                    let mut items: Vec<(u32, &[u32])> = Vec::new();
                    for ((tx_, ty), words) in drawn {
                        let t = TileCoord { tx: *tx_, ty: *ty };
                        let k = TileKey { hash: hm, level, tx: t.tx, ty: t.ty, part: 0 };
                        if let Some(r) = self.lookup(k, false) {
                            drawn_map.insert(t, r);
                        } else if let Some(r) = self.alloc_ref(k, false) {
                            items.push((r[0], words));
                            drawn_map.insert(t, r);
                        }
                    }
                    self.upload_batch(&items);
                    let drawn = drawn_map;
                    tex_map = Some(self.df_blur(&drawn, hm, level, lw, lh, plan.blur).0);
                } else if plan.kind == 4 {
                    let m = self.df_stage(hm, level, lw, lh, &full, Kernel::DfStain, &|mut j: Job| {
                        j.pad2 = f1;
                        j.pad3 = f2;
                        j
                    });
                    tex_map = Some(self.df_blur(&m, hm, level, lw, lh, plan.blur).0);
                }
                if let Some(tiles_w) = fib {
                    let fh = hash_words(&[key, 2]);
                    let mut items: Vec<(u32, &[u32])> = Vec::new();
                    let (gx, _) = tile_grid(lw, lh);
                    for t in out_tiles {
                        let k = TileKey { hash: fh, level, tx: t.tx, ty: t.ty, part: 0 };
                        if let Some(r) = self.lookup(k, false) {
                            fib_map.insert(*t, r);
                        } else if let Some(r) = self.alloc_ref(k, false) {
                            items.push((r[0], &tiles_w[(t.ty * gx + t.tx) as usize]));
                            fib_map.insert(*t, r);
                        }
                    }
                    self.upload_batch(&items);
                }
            }
        }
        let v = &dp.vignette;
        let block: Vec<u32> = [
            if b.mode == "softfocus" { 2.0 } else { 1.0 },
            b.blend / 100.0,
            b.roundness,
            b.transition,
            b.size,
            if vig_on { v.amount } else { 0.0 },
            v.midfield,
            v.roundness,
            v.transition,
        ]
        .iter()
        .map(|x| x.to_bits())
        .chain([leak_off, (1.6 * lk.opacity / 100.0).to_bits(), tex_kind, (tx.opacity / 100.0).to_bits(), dust_k.to_bits(), f1, f2])
        .chain(stain.iter().map(|x| x.to_bits()))
        .collect();
        let Some(bo) = self.push_aux(&block) else { return vec![NO_TILE; tiles.len()] };
        let pf = mat16(&sp.work_to_acescg);
        let refs = self.df_final(out_tiles, out_key, level, lw, lh, Kernel::DfFin, &|mut j: Job| {
            let t = TileCoord { tx: j.tx, ty: j.ty };
            j.p = pf;
            j.pad2 = bo;
            j.b[0] = d_inv;
            j.a[0] = pre.get(&t).map_or(NONE, |r| r[0]);
            j.a[1] = blurred.as_ref().and_then(|m| m.get(&t)).map_or(NONE, |r| r[0]);
            j.a[2] = tex_map.as_ref().and_then(|m| m.get(&t)).map_or(NONE, |r| r[0]);
            j.a[3] = fib_map.get(&t).map_or(NONE, |r| r[0]);
            j
        });
        if frame_on {
            self.df_frame(dp, refs, &all_img, lw, lh, (cw, ch), tiles, &key_of)
        } else {
            refs
        }
    }

    /// Frame (`effects.draw_frame`): the whole image (`img`, tiles `all`) laid onto the
    /// `canvas`, frame drawn on the requested tiles.
    #[allow(clippy::too_many_arguments)]
    fn df_frame(&mut self, dp: &DigitalFilmParams, img: Vec<TileRef>, all: &[TileCoord], iw: u32, ih: u32, canvas: (u32, u32), tiles: &[TileCoord], key_of: &dyn Fn(TileCoord) -> TileKey) -> Vec<TileRef> {
        let fr = &dp.frame;
        let key = hash_words(&[iw as u64, ih as u64, hstr(&format!("{fr:?}")), 0xDF_31]);
        let fx = self.df_effect(key, &|| match effects::frame_plan(&fr.kind, fr.outside, fr.scale, fr.seed, &fr.label, iw, ih) {
            Some(p) => DfFx::Frame(p),
            None => DfFx::Leak(Vec::new()),
        });
        let DfFx::Frame(plan) = &*fx else { return vec![NO_TILE; tiles.len()] };
        let map: HashMap<TileCoord, TileRef> = all.iter().copied().zip(img).collect();
        let (gx, gy) = tile_grid(iw, ih);
        let tab = self.map_table(&map, gx, gy);
        let sp = color::spaces();
        let disp = if dp.display_mode { self.df_display(&dp.display, &dp.view) } else { None };
        let to_cg = |hex: &str, k: f32| -> [u32; 3] {
            let w = post::hex_to_work(hex).map(|v| v * k);
            match &disp {
                Some(l) => dfilm::display::to_scene(&l.2, w).map(|v| v.to_bits()),
                None => color::apply(&sp.work_to_acescg, w.map(|v| v as f64)).map(|v| (v as f32).to_bits()),
            }
        };
        let lmax = iw.max(ih) as f64;
        let s = plan.scale as f64;
        let mut blk = vec![0u32; 53];
        blk[0] = plan.kind;
        blk[1] = plan.outside as u32;
        for i in 0..4 {
            blk[2 + i] = plan.win[i].to_bits();
        }
        blk[6] = plan.at.0;
        blk[7] = plan.at.1;
        blk[11] = (lmax as f32).to_bits();
        blk[12] = (iw >= ih) as u32;
        for (o, (hex, k)) in [(17, ("#0c0a09", 1.0)), (20, ("#f4f1ea", 1.0)), (23, ("#f0a030", 0.8)), (26, ("#efece4", 1.0)), (29, ("#080706", 1.0)), (32, ("#f6f4ef", 1.0)), (35, ("#111111", 1.0)), (38, ("#0a0a0a", 1.0))] {
            blk[o..o + 3].copy_from_slice(&to_cg(hex, k));
        }
        // the passe-partout veil is added in display linear: its scene colour, to first order
        let bleed = match &disp {
            Some(l) => {
                let (a, b) = (dfilm::display::to_scene(&l.2, [0.1; 3]), dfilm::display::to_scene(&l.2, [0.0; 3]));
                [0, 1, 2].map(|c| ((a[c] - b[c]) / 0.1).to_bits())
            }
            None => color::apply(&sp.work_to_acescg, [1.0; 3]).map(|v| (v as f32).to_bits()),
        };
        blk[50..53].copy_from_slice(&bleed);
        match plan.kind {
            1 => {
                let mm = lmax / 36.0;
                let (pw, ph, pitch, rad) = (1.98 * mm * s, 2.8 * mm * s, 4.75 * mm * s, 0.4 * mm * s);
                let landscape = iw >= ih;
                let (big_v, band) = if landscape { (plan.canvas.1 as f64, plan.win[1] as f64) } else { (plan.canvas.0 as f64, plan.win[0] as f64) };
                let v_top = (band - ph) / 2.0 * 0.55;
                let f = |v: f64| (v as f32).to_bits();
                blk[41] = f((pitch - pw) / 2.0);
                blk[43] = f(pitch);
                blk[44] = f(rad);
                blk[45] = f(v_top + ph / 2.0);
                blk[46] = f(big_v - v_top - ph / 2.0);
                blk[47] = f(pw / 2.0);
                blk[48] = f(pw / 2.0 - rad);
                blk[49] = f(ph / 2.0 - rad);
                let mut st: Vec<u32> = Vec::new();
                for sm in &plan.stamps {
                    st.extend([sm.x as i32 as u32, sm.y as i32 as u32, sm.w as u32, sm.h as u32]);
                    st.extend(sm.a.iter().map(|v| v.to_bits()));
                }
                blk[13] = plan.stamps.len() as u32;
                blk[14] = if st.is_empty() { NONE } else { self.push_aux(&st).unwrap_or(NONE) };
                if blk[14] == NONE {
                    blk[13] = 0;
                }
            }
            2 => blk[41] = ((iw as f64 * 0.002).max(1.0) as f32).to_bits(),
            3 => {
                blk[41] = ((0.035 * lmax * s) as f32).to_bits();
                let (cw, ch) = plan.canvas;
                let words: Vec<Vec<u32>> = plan.fields.iter().map(|f| field_words(f, cw, ch)).collect();
                blk[15] = self.push_aux(&words[0]).unwrap_or(NONE);
                blk[16] = self.push_aux(&words[1]).unwrap_or(NONE);
            }
            4 => blk[41] = ((((0.0015 * lmax).round_ties_even()) as i64).max(1) as f32).to_bits(),
            _ => blk[41] = ((0.04 * iw.min(ih) as f64 * s) as f32).to_bits(),
        }
        let Some(bo) = self.push_aux(&blk) else { return vec![NO_TILE; tiles.len()] };
        let (cw, ch) = canvas;
        self.df_final(tiles, key_of, 0, cw, ch, Kernel::DfFrame, &|mut j: Job| {
            j.pad0 = iw;
            j.pad1 = ih;
            j.pad2 = tab;
            j.pad3 = bo;
            j
        })
    }

    /// Effect prepared on the CPU (leak, texture), cached.
    fn df_effect(&mut self, key: u64, make: &dyn Fn() -> DfFx) -> Arc<DfFx> {
        if let Some(f) = self.df_fx.get(&key) {
            return f.clone();
        }
        let f = Arc::new(make());
        if self.df_fx.len() >= 6 {
            self.df_fx.clear();
        }
        self.df_fx.insert(key, f.clone());
        f
    }

    /// Last step, on the requested tiles only (node keys).
    #[allow(clippy::too_many_arguments)]
    fn df_final(&mut self, tiles: &[TileCoord], key_of: &dyn Fn(TileCoord) -> TileKey, level: u32, w: u32, h: u32, kernel: Kernel, make: &dyn Fn(Job) -> Job) -> Vec<TileRef> {
        let mut out = vec![NO_TILE; tiles.len()];
        let mut jobs = Vec::with_capacity(tiles.len());
        for (i, t) in tiles.iter().enumerate() {
            if let Some(r) = self.lookup(key_of(*t), false) {
                out[i] = r;
                continue;
            }
            let Some(r) = self.alloc_ref(key_of(*t), false) else { continue };
            jobs.push(make(Job::new(r[0], level, *t, w, h, [0.0; 16])));
            out[i] = r;
        }
        if !jobs.is_empty() {
            self.dispatch(kernel, &jobs);
        }
        out
    }

    /// Direct `cv2.GaussianBlur` (no reduction) of a full map.
    #[allow(clippy::too_many_arguments)]
    fn df_gauss(&mut self, src: &HashMap<TileCoord, TileRef>, sh: u64, level: u32, w: u32, h: u32, sigma: f64, r101: bool) -> HashMap<TileCoord, TileRef> {
        let h0 = hash_words(&[sh, 0xDFB2, sigma.to_bits(), r101 as u64]);
        let full = all_tiles(w, h);
        if let Some(m) = self.df_cached(h0, level, &full) {
            return m;
        }
        let k = grain::cv_gauss_kernel(sigma);
        let mut kw = vec![k.len() as u32];
        kw.extend(k.iter().map(|v| v.to_bits()));
        let Some(ko) = self.push_aux(&kw) else { return src.clone() };
        let (gx, gy) = tile_grid(w, h);
        let rf = r101 as u32 as f32;
        let tab = self.map_table(src, gx, gy);
        let hm = self.df_stage(hash_words(&[h0, 1]), level, w, h, &full, Kernel::DfGauss, &|mut j: Job| {
            j.pad0 = w;
            j.pad1 = h;
            j.pad2 = tab;
            j.pad3 = ko;
            j.p[1] = rf;
            j
        });
        let tab = self.map_table(&hm, gx, gy);
        self.df_stage(h0, level, w, h, &full, Kernel::DfGauss, &|mut j: Job| {
            j.pad0 = w;
            j.pad1 = h;
            j.pad2 = tab;
            j.pad3 = ko;
            j.p[0] = 1.0;
            j.p[1] = rf;
            j
        })
    }

    /// Reference level of the whole image (`film.estimate_norm`): 99.5th percentile of
    /// the exposure over point samples (one pixel every `step`), at full resolution.
    fn df_norm(&mut self, inp: usize, inp_hash: u64, gain: f32, disp: Option<(Arc<Vec<u32>>, Arc<Vec<u32>>, Arc<dfilm::display::DisplayLuts>)>) -> f32 {
        let key = hash_words(&[inp_hash, fb(gain), 0xDF_0C, disp.is_some() as u64]);
        if let Some(v) = self.df_norms.get(&key) {
            return *v;
        }
        let (w, h) = self.graph.size(inp, &self.sources);
        let step = ((w.max(h) as f64 / 512.0) as u32).max(1);
        let (sw, sh) = (w.div_ceil(step), h.div_ceil(step));
        let all = all_tiles(w, h);
        let ins = self.eval(inp, RGBA, 0, &all);
        let (gx, gy) = tile_grid(w, h);
        let in_map: HashMap<TileCoord, TileRef> = all.iter().copied().zip(ins).collect();
        let tab = self.map_table(&in_map, gx, gy);
        let st = all_tiles(sw, sh);
        let m = self.df_stage(hash_words(&[key, 1]), 0, sw, sh, &st, Kernel::DfGather, &|mut j: Job| {
            j.pad0 = w;
            j.pad1 = h;
            j.pad2 = tab;
            j.p[0] = step as f32;
            j
        });
        let refs: Vec<TileRef> = st.iter().map(|t| m.get(t).copied().unwrap_or(NO_TILE)).collect();
        // readback mid-image: submit, read back, then resume the encoder
        let data = self.read_tiles_half(&refs);
        self.encoder = Some(self.device.create_command_encoder(&wgpu::CommandEncoderDescriptor { label: Some("adam frame") }));
        let m_in = color::to_f32(&color::spaces().acescg_to_work);
        let hf = |b: u32| half::f16::from_bits(b as u16).to_f32();
        let mut vals: Vec<f32> = Vec::with_capacity((sw * sh * 3) as usize);
        let t = TILE as usize;
        for (tc, words) in st.iter().zip(&data) {
            if words.is_empty() {
                continue;
            }
            for py in 0..t.min(sh as usize - tc.ty as usize * t) {
                for px in 0..t.min(sw as usize - tc.tx as usize * t) {
                    let i = (py * t + px) * 2;
                    let rgb = [hf(words[i]), hf(words[i] >> 16), hf(words[i + 1])];
                    match &disp {
                        Some(l) => {
                            let wd = dfilm::display::to_work(&l.2, rgb);
                            vals.extend(wd.map(|v| dfilm::display::exposure_of(v) * gain));
                        }
                        None => {
                            let wk = color::apply_f32(&m_in, rgb);
                            vals.extend(wk.map(|v| v.max(0.0) * gain));
                        }
                    }
                }
            }
        }
        let norm = percentile(&mut vals, 99.5).max(1e-3);
        self.df_norms.insert(key, norm);
        norm
    }
}

/// `np.percentile` (linear interpolation).
fn percentile(v: &mut [f32], q: f64) -> f32 {
    if v.is_empty() {
        return 1.0;
    }
    v.sort_by(|a, b| a.total_cmp(b));
    let pos = q / 100.0 * (v.len() - 1) as f64;
    let i = pos.floor() as usize;
    let f = pos - i as f64;
    let a = v[i] as f64;
    let b = v[(i + 1).min(v.len() - 1)] as f64;
    (a + (b - a) * f) as f32
}

impl Engine {
    /// Display chain tables (forward, inverse in aux words, and the f32 version), from
    /// the OCIO config; None if OCIO is missing or the display is not supported (HDR).
    #[allow(clippy::type_complexity)]
    pub(crate) fn df_display(&mut self, display: &str, view: &str) -> Option<(Arc<Vec<u32>>, Arc<Vec<u32>>, Arc<dfilm::display::DisplayLuts>)> {
        let cfg = adam_ocio::find_config(None)?;
        let (d, v) = if display.is_empty() || view.is_empty() { adam_ocio::default_display_view(&cfg)? } else { (display.to_string(), view.to_string()) };
        let key = format!("{cfg}|{d}|{v}");
        if let Some(l) = self.df_disp.get(&key) {
            return l.clone();
        }
        let built = match dfilm::display::build_cached(&cfg, &d, &v) {
            Ok(l) => {
                let f = |x: &Vec<f32>| Arc::new(x.iter().map(|v| v.to_bits()).collect::<Vec<u32>>());
                Some((f(&l.fwd), f(&l.inv), Arc::new(l)))
            }
            Err(e) => {
                eprintln!("Digital Film: display chain unavailable ({e}), linear exposure");
                None
            }
        };
        self.df_disp.insert(key, built.clone());
        built
    }

    /// Stores finished grain noises; true if some are still being computed (the display must be
    /// relaunched until the grain appears).
    pub fn dfilm_poll(&mut self) -> bool {
        let done: Vec<u64> = self.df_pending.iter().filter(|(_, h)| h.is_finished()).map(|(k, _)| *k).collect();
        let landed = !done.is_empty();
        for k in done {
            if let Some(Ok(Some(nz))) = self.df_pending.remove(&k).map(|h| h.join()) {
                self.df_store(k, nz);
            }
        }
        self.df_start_next();
        landed || !self.df_pending.is_empty() || self.df_next.is_some()
    }

    /// Starts the last requested noise, if no computation is running.
    fn df_start_next(&mut self) {
        if !self.df_pending.is_empty() {
            return;
        }
        if let Some((k, job)) = self.df_next.take() {
            if !self.df_noise.contains_key(&k) {
                self.df_pending.insert(k, std::thread::spawn(job));
            }
        }
    }

    /// Stores a ready noise: the cache keeps the noises wanted by nodes (never evicted),
    /// and the nodes waiting for it take a new salt (downstream is recomputed with the grain).
    fn df_store(&mut self, k: u64, nz: Arc<DfNoise>) {
        if self.df_noise.len() >= 2 {
            let want: std::collections::HashSet<u64> = self.df_want.values().copied().collect();
            self.df_noise.retain(|key, _| want.contains(key));
            if self.df_noise.len() >= 4 {
                self.df_noise.clear();
            }
        }
        self.df_noise.insert(k, nz);
        let waiting: Vec<usize> = self.df_prov.iter().filter(|(_, v)| **v == Some(k)).map(|(n, _)| *n).collect();
        for n in waiting {
            self.df_mark(n, None);
        }
    }

    /// Records the grain state of node `n`; on each change, new hash salt.
    fn df_mark(&mut self, n: usize, state: Option<u64>) {
        if self.df_prov.get(&n) != Some(&state) {
            self.df_prov.insert(n, state);
            self.df_salt_gen += 1;
            self.df_salt.insert(n, self.df_salt_gen);
        }
    }
}

/// Noise planes → half tiles (TILE × TILE, rgba).
fn noise_tiles(nz: &grain::Noise, w: u32, h: u32) -> DfNoise {
    use rayon::prelude::*;
    let mono = nz.planes.len() == 1;
    // reduced levels: average of the present pixels of each 2 × 2 block (like the image mips)
    let mut planes: Vec<Vec<f32>> = nz.planes.clone();
    let (mut cw, mut ch) = (w as usize, h as usize);
    let mut levels = Vec::new();
    loop {
        levels.push(plane_tiles_half(&planes, cw as u32, ch as u32, mono));
        if cw <= 1 && ch <= 1 {
            break;
        }
        let (nw, nh) = (cw.div_ceil(2), ch.div_ceil(2));
        planes = planes
            .par_iter()
            .map(|p| {
                let mut o = vec![0f32; nw * nh];
                for y in 0..nh {
                    for x in 0..nw {
                        let (mut s, mut n) = (0f32, 0f32);
                        for (dx, dy) in [(0, 0), (1, 0), (0, 1), (1, 1)] {
                            let (sx, sy) = (2 * x + dx, 2 * y + dy);
                            if sx < cw && sy < ch {
                                s += p[sy * cw + sx];
                                n += 1.0;
                            }
                        }
                        o[y * nw + x] = s / n;
                    }
                }
                o
            })
            .collect();
        (cw, ch) = (nw, nh);
    }
    DfNoise { levels, sigma_d: nz.sigma_d, peak: nz.peak, width: nz.width, mono }
}

/// w × h noise planes → (tiles in x, rgba half tiles).
fn plane_tiles_half(planes: &[Vec<f32>], w: u32, h: u32, mono: bool) -> (u32, Vec<Vec<u32>>) {
    use rayon::prelude::*;
    let (gx, gy) = tile_grid(w, h);
    let t = TILE as usize;
    let tiles = (0..gx * gy)
        .into_par_iter()
        .map(|i| {
            let (tx, ty) = ((i % gx) as usize, (i / gx) as usize);
            let mut words = vec![0u32; t * t * 2];
            let hb = |v: f32| half::f16::from_f32(v).to_bits() as u32;
            for py in 0..t {
                let y = ty * t + py;
                if y >= h as usize {
                    break;
                }
                for px in 0..t {
                    let x = tx * t + px;
                    if x >= w as usize {
                        break;
                    }
                    let k = y * w as usize + x;
                    let r = planes[0][k];
                    let (g, b) = if mono { (r, r) } else { (planes[1][k], planes[2][k]) };
                    let o = (py * t + px) * 2;
                    words[o] = hb(r) | (hb(g) << 16);
                    words[o + 1] = hb(b) | (hb(1.0) << 16);
                }
            }
            words
        })
        .collect();
    (gx, tiles)
}

/// Low-definition field → aux words [w, h, ch, kx, ky, data…] for a w × h image.
fn field_words(f: &effects::LowField, w: u32, h: u32) -> Vec<u32> {
    let mut v = vec![f.w as u32, f.h as u32, f.ch as u32, ((f.w as f64 / w as f64) as f32).to_bits(), ((f.h as f64 / h as f64) as f32).to_bits()];
    v.extend(f.data.iter().map(|x| x.to_bits()));
    v
}

/// A full-definition plane → half tiles (r channel).
fn plane_tiles(p: &[f32], w: u32, h: u32) -> Vec<Vec<u32>> {
    use rayon::prelude::*;
    let (gx, gy) = tile_grid(w, h);
    let t = TILE as usize;
    (0..gx * gy)
        .into_par_iter()
        .map(|i| {
            let (tx, ty) = ((i % gx) as usize, (i / gx) as usize);
            let mut words = vec![0u32; t * t * 2];
            let hb = |v: f32| half::f16::from_f32(v).to_bits() as u32;
            for py in 0..t.min(h as usize - ty * t) {
                for px in 0..t.min(w as usize - tx * t) {
                    let v = p[(ty * t + py) * w as usize + tx * t + px];
                    let o = (py * t + px) * 2;
                    words[o] = hb(v);
                    words[o + 1] = hb(1.0) << 16;
                }
            }
            words
        })
        .collect()
}
