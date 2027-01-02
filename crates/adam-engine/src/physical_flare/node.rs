//! Physical Flare node: Gear Render's camera post effects on the node's input, the whole image
//! at the level asked for: on the card (gpu.rs), or on the processor (cpu.rs) when the card
//! cannot (GEAR_COMP_FLARE_CPU=1 forces it). The result is kept per (node, level) until a setting
//! or the input changes.

use super::camera::{Bloom, Camera, Coating, Flare};
use super::cpu::CpuPost;
use super::gpu::{GpuFlare, Output};
use super::lens::LensDesign;
use crate::{Engine, MaskChannel, TileCoord, TileKey, TileRef, NONE, NO_TILE, RGBA, SLOT_BYTES, SLOT_U32};
use adam_core::{level_size, tile_grid, TILE};
use glam::Vec4;
use std::sync::Arc;

/// What the node outputs.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, serde::Serialize, serde::Deserialize)]
pub enum PhysicalFlareView {
    /// The image with the ghosts and the bloom.
    #[default]
    Result,
    /// The ghosts alone (black elsewhere).
    Ghosts,
    /// What the bloom adds (can be negative in the cores of the lights).
    Bloom,
}

/// Computation size: the preview keeps the bloom grid and the ghosts' sources small (fast,
/// coarse on a large image), the final one nearly at full resolution (always used to export).
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, serde::Serialize, serde::Deserialize)]
pub enum PhysicalFlareQuality {
    #[default]
    Preview,
    Final,
}

impl PhysicalFlareQuality {
    /// Largest bloom FFT grid.
    pub fn max_fft(self) -> u32 {
        match self {
            PhysicalFlareQuality::Preview => super::setup::MAX_FFT,
            PhysicalFlareQuality::Final => 8192,
        }
    }
}

/// Settings: the lens, its aperture and the sensor, then Gear Render's flare and bloom.
#[derive(Clone, Debug, PartialEq, serde::Serialize, serde::Deserialize)]
#[serde(default)]
pub struct PhysicalFlareParams {
    /// Focal length (mm): the lens prescription is scaled to it.
    pub focal_length: f32,
    /// Sensor width (mm): with the image width, the pixel size on the sensor.
    pub sensor_width: f32,
    pub f_stop: f32,
    /// Aperture blades (0: round) and their rotation (degrees).
    pub blades: u32,
    pub blade_rotation: f32,
    pub flare: Flare,
    pub bloom: Bloom,
    pub view: PhysicalFlareView,
    pub quality: PhysicalFlareQuality,
    /// The effect where the mask input is black instead of white.
    pub mask_invert: bool,
    pub mix: f32,
}

impl Default for PhysicalFlareParams {
    fn default() -> Self {
        PhysicalFlareParams {
            focal_length: 50.0,
            sensor_width: 36.0,
            f_stop: 5.6,
            blades: 6,
            blade_rotation: 0.0,
            flare: Flare { enabled: true, intensity: 1.0, lens: LensDesign::DoubleGauss, coating: Coating::SingleLayer, varied_coatings: true, sources: 4 },
            bloom: Bloom::default(),
            view: PhysicalFlareView::Result,
            quality: PhysicalFlareQuality::Preview,
            mask_invert: false,
            mix: 1.0,
        }
    }
}

impl PhysicalFlareParams {
    /// The camera Gear Render's post effects read.
    pub fn camera(&self) -> Camera {
        let mut c = Camera { focal_length: self.focal_length.max(1.0), horizontal_aperture: self.sensor_width.max(1.0), f_stop: self.f_stop.max(0.5), ..Camera::default() };
        c.physical.blades = self.blades;
        c.physical.blade_rotation = self.blade_rotation;
        c.post.flare = self.flare.clone();
        c.post.bloom = self.bloom.clone();
        c
    }
}

/// Packs rgba rows (top first) into the level's tiles (half floats, as the pool keeps them).
fn to_tiles(px: &[[f32; 4]], w: u32, h: u32) -> Vec<Vec<u32>> {
    let (gx, gy) = tile_grid(w, h);
    let t = TILE as usize;
    let mut tiles = Vec::with_capacity((gx * gy) as usize);
    for ty in 0..gy {
        for tx in 0..gx {
            let mut words = vec![0u32; SLOT_U32 as usize];
            for y in 0..t {
                let iy = ty as usize * t + y;
                if iy >= h as usize {
                    break;
                }
                for x in 0..t {
                    let ix = tx as usize * t + x;
                    if ix >= w as usize {
                        break;
                    }
                    let c = px[iy * w as usize + ix];
                    let f = |v: f32| half::f16::from_f32(if v.is_finite() { v } else { 0.0 }).to_bits() as u32;
                    let i = (y * t + x) * 2;
                    words[i] = f(c[0]) | f(c[1]) << 16;
                    words[i + 1] = f(c[2]) | f(c[3]) << 16;
                }
            }
            tiles.push(words);
        }
    }
    tiles
}

impl Engine {
    /// The node's tiles at `level`: the whole input image computed and read back, Gear Render's
    /// flare and bloom on the CPU, the result kept (`physical_flare_cache`).
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn physical_flare_eval(&mut self, lp: &PhysicalFlareParams, inp: usize, mask: Option<(usize, MaskChannel)>, hash: u64, level: u32, missing: &[(usize, TileCoord)], key_of: &dyn Fn(TileCoord) -> TileKey, out: &mut [TileRef]) {
        let (w, h) = self.graph.size(inp, &self.sources);
        let (lw, lh) = level_size(w, h, level);
        // an export (exact) is always computed in final quality
        let quality = if self.exact { PhysicalFlareQuality::Final } else { lp.quality };
        let ck = hash ^ (level as u64).wrapping_mul(0x9E37_79B9_7F4A_7C15) ^ (quality == PhysicalFlareQuality::Final) as u64;
        // on the card: the result stays there, its tiles copied into the pool's slots
        let gpu = match self.physical_flare_gpu_cache.get(&ck).cloned() {
            Some(b) => Some(b),
            None => match self.physical_flare_gpu_compute(lp, inp, mask.as_ref(), level, quality, ck) {
                Err(()) => return,
                Ok(b) => b,
            },
        };
        if let Some(buf) = gpu {
            let (gx, _) = tile_grid(lw, lh);
            for (i, t) in missing {
                let Some(r) = self.alloc_ref(key_of(*t), false) else { continue };
                let (b, local) = ((r[0] / self.slots_per_buffer) as usize, (r[0] % self.slots_per_buffer) as u64);
                let k = (t.ty * gx + t.tx) as u64;
                let enc = self.encoder.as_mut().expect("begin_frame missing");
                enc.copy_buffer_to_buffer(&buf, k * SLOT_BYTES, &self.pools[b], local * SLOT_BYTES, SLOT_BYTES);
                out[*i] = r;
            }
            return;
        }
        let data = match self.physical_flare_cache.get(&ck) {
            Some(d) => d.clone(),
            None => {
                let (gx, gy) = tile_grid(lw, lh);
                let all: Vec<TileCoord> = (0..gy).flat_map(|ty| (0..gx).map(move |tx| TileCoord { tx, ty })).collect();
                let refs = self.eval(inp, RGBA, level, &all);
                if refs.iter().any(|r| r[0] == NO_TILE[0] || r[0] == crate::NONE) {
                    // the input does not fit at once (video memory): nothing this time
                    return;
                }
                let mrefs = match &mask {
                    Some((m, spec)) => Some(self.eval_mask(spec, *m, level, &all)),
                    None => None,
                };
                let words = self.read_tiles_half(&refs);
                let mwords = mrefs.map(|r| self.read_tiles_half(&r));
                // the read back submitted the frame: the next work goes in a new one
                self.reopen_frame();
                let t = TILE as usize;
                let (wu, hu) = (lw as usize, lh as usize);
                let mut beauty = vec![Vec4::ZERO; wu * hu];
                // the mask's value per pixel (1 without mask)
                let mut maskv = vec![1.0f32; if mwords.is_some() { wu * hu } else { 0 }];
                for (k, tc) in all.iter().enumerate() {
                    let wd = &words[k];
                    if wd.len() < t * t * 2 {
                        continue;
                    }
                    for y in 0..t {
                        let iy = tc.ty as usize * t + y;
                        if iy >= hu {
                            break;
                        }
                        for x in 0..t {
                            let ix = tc.tx as usize * t + x;
                            if ix >= wu {
                                break;
                            }
                            let i = (y * t + x) * 2;
                            let g = |v: u32| half::f16::from_bits(v as u16).to_f32();
                            beauty[iy * wu + ix] = Vec4::new(g(wd[i]), g(wd[i] >> 16), g(wd[i + 1]), g(wd[i + 1] >> 16));
                            if let Some(mw) = mwords.as_ref().and_then(|m| m.get(k)).filter(|m| m.len() >= t * t * 2) {
                                let v = g(mw[i + 1] >> 16).clamp(0.0, 1.0);
                                maskv[iy * wu + ix] = if lp.mask_invert { 1.0 - v } else { v };
                            }
                        }
                    }
                }
                let counts = vec![Vec4::W; wu * hu];
                let t0 = std::time::Instant::now();
                let mut post = CpuPost::default();
                post.max_fft = quality.max_fft();
                let res = post.run(&lp.camera(), [1.0; 3], [0.0; 2], &beauty, &counts, lw, lh, None);
                self.note_physical_flare(t0.elapsed().as_secs_f64(), lw, lh);
                let m = lp.mix.clamp(0.0, 1.0);
                let px: Vec<[f32; 4]> = (0..wu * hu)
                    .map(|i| {
                        let src = beauty[i];
                        let a = src.w;
                        let m = m * maskv.get(i).copied().unwrap_or(1.0);
                        let c = match lp.view {
                            PhysicalFlareView::Result => {
                                let r = res.image[i];
                                [src.x + (r[0] - src.x) * m, src.y + (r[1] - src.y) * m, src.z + (r[2] - src.z) * m]
                            }
                            PhysicalFlareView::Ghosts => res.flare.as_ref().map_or([0.0; 3], |f| f[i]).map(|v| v * m),
                            PhysicalFlareView::Bloom => res.bloom.as_ref().map_or([0.0; 3], |b| b[i]).map(|v| v * m),
                        };
                        [c[0], c[1], c[2], a]
                    })
                    .collect();
                let d = Arc::new(to_tiles(&px, lw, lh));
                if self.physical_flare_cache.len() > 6 {
                    self.physical_flare_cache.clear();
                }
                self.physical_flare_cache.insert(ck, d.clone());
                d
            }
        };
        let (gx, _) = tile_grid(lw, lh);
        let mut items: Vec<(u32, &[u32])> = Vec::new();
        for (i, t) in missing {
            let Some(r) = self.alloc_ref(key_of(*t), false) else { continue };
            if let Some(words) = data.get((t.ty * gx + t.tx) as usize) {
                items.push((r[0], &words[..]));
                out[*i] = r;
            }
        }
        self.upload_batch(&items);
    }

    /// The node's result on the card (its tiles, tile-major), kept in `physical_flare_gpu_cache`.
    /// Err: the input is not computed yet (video memory full: nothing this time); Ok(None):
    /// the card could not (or GEAR_COMP_FLARE_CPU), the processor computes it.
    fn physical_flare_gpu_compute(&mut self, lp: &PhysicalFlareParams, inp: usize, mask: Option<&(usize, MaskChannel)>, level: u32, quality: PhysicalFlareQuality, ck: u64) -> Result<Option<Arc<wgpu::Buffer>>, ()> {
        if std::env::var_os("GEAR_COMP_FLARE_CPU").is_some() {
            return Ok(None);
        }
        let (w, h) = self.graph.size(inp, &self.sources);
        let (lw, lh) = level_size(w, h, level);
        let (gx, gy) = tile_grid(lw, lh);
        // the input gathered in one buffer the card must be able to make and bind
        let lim = self.device.limits();
        let bytes = (gx * gy) as u64 * SLOT_BYTES;
        if bytes > lim.max_buffer_size || bytes > lim.max_storage_buffer_binding_size {
            return Ok(None);
        }
        // its pipelines, made once (a card that refuses them: the processor, every time)
        if self.physical_flare_gpu.is_none() {
            let made = GpuFlare::try_new(&self.device).map(Box::new);
            if let Err(e) = &made {
                let msg = format!("Physical Flare: the card cannot make its passes ({e}), the processor computes it");
                eprintln!("{msg}");
                adam_core::session_log::line("gpu", &msg);
            }
            self.physical_flare_gpu = Some(made);
        }
        if !matches!(self.physical_flare_gpu, Some(Ok(_))) {
            return Ok(None);
        }
        let all: Vec<TileCoord> = (0..gy).flat_map(|ty| (0..gx).map(move |tx| TileCoord { tx, ty })).collect();
        let refs = self.eval(inp, RGBA, level, &all);
        let mrefs = match mask {
            Some((m, spec)) => Some(self.eval_mask(spec, *m, level, &all)),
            None => None,
        };
        let missing = |r: &[TileRef]| r.iter().any(|r| r[0] == NO_TILE[0] || r[0] == NONE);
        if missing(&refs) || mrefs.as_deref().is_some_and(missing) {
            return Err(());
        }
        let t0 = std::time::Instant::now();
        // the input's computation sent to the card before the flare reads its tiles
        self.flush();
        // the input's tiles (and the mask's) gathered into one buffer each, tile-major
        let mut enc = self.device.create_command_encoder(&wgpu::CommandEncoderDescriptor { label: Some("flare input") });
        let mut gather = |refs: &[TileRef], name: &str| {
            let buf = self.device.create_buffer(&wgpu::BufferDescriptor {
                label: Some(name),
                size: (gx * gy) as u64 * SLOT_BYTES,
                usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_DST,
                mapped_at_creation: false,
            });
            for (k, r) in refs.iter().enumerate() {
                let (b, local) = ((r[0] / self.slots_per_buffer) as usize, (r[0] % self.slots_per_buffer) as u64);
                enc.copy_buffer_to_buffer(&self.pools[b], local * SLOT_BYTES, &buf, k as u64 * SLOT_BYTES, SLOT_BYTES);
            }
            buf
        };
        let tiles = gather(&refs, "flare input");
        let mask_tiles = mrefs.as_deref().map(|r| gather(r, "flare mask"));
        self.queue.submit(Some(enc.finish()));
        let Some(Ok(gpu)) = self.physical_flare_gpu.as_mut() else { return Ok(None) };
        let view = match lp.view {
            PhysicalFlareView::Result => 0,
            PhysicalFlareView::Ghosts => 1,
            PhysicalFlareView::Bloom => 2,
        };
        match gpu.run(&self.device, &self.queue, &lp.camera(), &tiles, lw, lh, quality.max_fft(), Output { view, mix: lp.mix, mask: mask_tiles.as_ref(), mask_invert: lp.mask_invert }) {
            Ok(buf) => {
                if std::env::var_os("GEAR_COMP_PHYSICAL_FLARE_TRACE").is_some() {
                    let _ = self.wait_gpu();
                }
                self.note_physical_flare(t0.elapsed().as_secs_f64(), lw, lh);
                let buf = Arc::new(buf);
                if self.physical_flare_gpu_cache.len() >= 2 {
                    self.physical_flare_gpu_cache.clear();
                }
                self.physical_flare_gpu_cache.insert(ck, buf.clone());
                Ok(Some(buf))
            }
            Err(e) => {
                let msg = format!("Physical Flare: the card could not compute it ({e}), the processor does");
                eprintln!("{msg}");
                adam_core::session_log::line("gpu", &msg);
                Ok(None)
            }
        }
    }

    /// Time of the last computation, in the trace (GEAR_COMP_PHYSICAL_FLARE_TRACE) for measurements.
    fn note_physical_flare(&self, s: f64, w: u32, h: u32) {
        if std::env::var_os("GEAR_COMP_PHYSICAL_FLARE_TRACE").is_some() {
            eprintln!("flare {w}x{h}: {:.0} ms", s * 1e3);
        }
    }
}
