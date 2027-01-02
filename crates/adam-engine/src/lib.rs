//! adam-engine: lazy tile-based evaluation engine, phase 0.
//!
//! - Pool of 256² tiles in VRAM spread over up to 8 storage buffers
//!   (≤ 2 GB each, the limit of one wgpu binding).
//! - Half tile = 1 slot (RGBA half). Float tile = 2 slots (RG then BA
//!   in f32), for exact data: Cryptomatte IDs, P, depth.
//! - Cache key = (node hash ⊕ layer, level, tile, part); LRU.
//! - Pull: `eval(node, layer, level, tiles)` → one `TileRef` per tile.
//! - Layers: compute-free routing of non-rgba layers, of disabled
//!   nodes and of Shuffles of half layers.
//! - Pyramid: 2×2 average for images, point sampling for float data.
//! - Sources: layers decoded on demand, kept in RAM in the pool
//!   format, and cached on local disk (LZ4) across sessions.

use adam_core::{level_count, level_size, tile_grid, PlaneF32, TileCoord, TILE};

pub mod exr_space;
pub mod caustics;
pub mod decal;
pub mod texture;
pub mod chromatic;
pub mod anim;
pub mod knob_expr;
pub mod knob_copy;
pub mod links;
pub mod groups;
pub use anim::{Curve, Interp, Key};
pub use chromatic::ChromaticParams;
pub use retime::{RetimeParams, VectorGenParams};
pub use temporal_smooth::TemporalSmoothParams;
pub mod install;
pub mod warp;
pub mod gridwarp;
pub mod chromakey;
pub mod grid;
pub mod video_prefetch;
// Format plugins: clips opened by libraries loaded at run time
pub mod format_plugins;
pub mod addon_commands;
pub mod addon_programs;
pub mod addons;
pub mod clamp;
pub use clamp::ClampParams;
pub mod ocio_node;
pub use ocio_node::{OcioInterp, OcioMode, OcioParams};
pub use physical_flare::node::{PhysicalFlareParams, PhysicalFlareQuality, PhysicalFlareView};
pub use grid::{GridParams, GRID_OUTPUTS, GRID_PLANES, GRID_PREMULTS, GRID_RAMPS, GRID_SOURCES};
pub use chromakey::{ChromaKeyParams, CHROMAKEY_INSIDE, CHROMAKEY_REPLACE, CHROMAKEY_VIEWS};
pub use gridwarp::{GridPoint, GridWarpParams, GRIDWARP_BACKGROUNDS, GRIDWARP_OUTPUTS};
pub mod morph;
pub mod raw;
pub mod raw_gear;
pub mod mask;
pub mod mask_edge;
mod photo_bc;
mod photo_vibrance;
pub use photo_vibrance::vibrance_table;
pub mod rampp;
pub mod relight;
pub mod lightmix;
pub use lightmix::{LightEntry, LightMixParams};
pub use relight::{LightType, RelightParams};
pub mod bokeh;
pub mod zmerge;
pub mod measure;
pub mod vectorblur;
pub mod expr;
pub mod kernel;
// Add-on Task node: an add-on's task run over a clip, and its results
pub mod workflow;
// OFX node: an OpenFX plug-in's instance (its rendering comes later)
pub mod ofx_node;
pub use ofx_node::{OfxParams, OfxValue};
// The models' files, fetched over HTTPS
#[cfg(feature = "downloads")]
pub mod downloads;
pub mod issues;
pub mod node_info;
pub use issues::{Issue, Severity};
pub mod lens;
pub mod stmap;
pub mod tracker;
pub mod planar;
pub mod camtrack;
pub mod geo3d;
pub mod exr_camera;
pub mod geo_load;
pub mod points3d;
mod hash_ser;
pub mod agent;
pub mod scene_edit;
pub mod graph_edit;
// Python scripting: the tool bridge, the script host process, the generated Python API
pub mod bridge;
pub mod python_api;
pub mod script_host;
pub mod agent_robust;
pub mod gpu_health;
pub mod soft_gpu;
mod native_cpu;
/// The dispatch-log names of the kernels computed in Rust on a processor device (for the tests).
#[doc(hidden)]
pub use native_cpu::labels as native_kernel_labels;

/// Diagnostics of the kernels' cost, for the farm (gear-comp prints them per frame on stderr):
/// `ADAM_DISPATCH_LOG=1` counts every dispatch's kernel and tiles; `ADAM_DISPATCH_LOG=sync` also
/// submits and waits for each dispatch alone and times it (slower: for finding the costly kernels,
/// e.g. on a processor device; the time of a dispatch includes the uploads queued before it).
pub mod dispatch_log {
    use std::sync::Mutex;
    static LOG: Mutex<Vec<(&'static str, usize)>> = Mutex::new(Vec::new());
    static TIMED: Mutex<Vec<(&'static str, usize, f64)>> = Mutex::new(Vec::new());
    /// `ADAM_DISPATCH_LOG=sync`: every dispatch submitted and waited for alone, and timed.
    pub fn sync() -> bool {
        static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
        *ON.get_or_init(|| std::env::var("ADAM_DISPATCH_LOG").is_ok_and(|v| v == "sync"))
    }
    pub fn note_timed(kernel: &'static str, tiles: usize, secs: f64) {
        TIMED.lock().unwrap().push((kernel, tiles, secs));
    }
    pub fn take_timed() -> Vec<(&'static str, usize, f64)> {
        std::mem::take(&mut *TIMED.lock().unwrap())
    }
    pub fn on() -> bool {
        static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
        *ON.get_or_init(|| std::env::var_os("ADAM_DISPATCH_LOG").is_some())
    }
    pub fn note(kernel: &'static str, tiles: usize) {
        if on() {
            LOG.lock().unwrap().push((kernel, tiles));
        }
    }
    pub fn take() -> Vec<(&'static str, usize)> {
        std::mem::take(&mut *LOG.lock().unwrap())
    }
}
pub mod npy;
pub mod flow;
pub mod node_cache;
pub mod retime;
pub mod temporal_smooth;
pub mod image_io;
pub mod dpx;
pub mod psd;
pub mod color_ops;
pub mod dfilm;
pub mod physical_flare;
mod dfilm_eval;
use dfilm_eval::{DfFx, DfNoise};
pub mod flare;
pub mod nprand;
mod ziggurat_tables;
pub mod seq;
pub mod slices;
pub mod undecoded;
pub mod paths;
pub mod farm_queue;
pub mod versions;
pub mod views;
pub use caustics::{CausticsBake, CausticsParams};
pub use dfilm::DigitalFilmParams;
pub use decal::DecalParams;
pub use texture::TextureParams;
pub use mask_edge::MaskEdgeParams;
pub use morph::ErodeParams;
pub use bokeh::BokehParams;
pub use zmerge::ZMergeParams;
pub use measure::MeasureParams;
pub use vectorblur::{VectorBlurParams, VB_PRESETS};
pub use expr::ExpressionParams;
pub use kernel::KernelParams;
pub use workflow::WorkflowParams;
pub use lens::LensDistortionParams;
pub use stmap::STMapParams;
pub use tracker::{Track, TrackSample, TrackerParams};
pub use planar::{PlanarParams, PlanarSample};
pub use camtrack::CameraTrackerParams;
pub use geo3d::{AxisParams, CamSample, CameraParams, CardParams, ProjectParams, ReadGeoParams, Render3DParams};
pub use points3d::{PositionToPointsParams, ScatterPointsParams};
pub use raw::RawParams;

/// What a Read of `s` gives: the file's size, or for a camera RAW it develops itself, the
/// developed image's (its source keeps the photosites as half-resolution quads).
fn read_size(s: &Source, develops: bool) -> (u32, u32) {
    match &s.raw {
        Some(m) if develops => (m.width, m.height),
        _ => (s.width, s.height),
    }
}
pub use mask::{MaskParams, WandOp};
pub use rampp::RampPParams;
pub use warp::{ConstantParams, CornerPinParams, CropFactorParams, CropParams, ReformatParams, TransformParams};
pub use flare::{FlareParams, FLARE_PRESETS, FLARE_VIEWS};
pub mod utility;
pub use node_cache::DiskCacheParams;
pub use utility::{DissolveParams, FrameHoldParams, FrameRangeParams, KeyerParams, MedianParams, PremultParams, SharpenParams, SwitchParams, KEYER_OPS, KEYER_OUTPUTS, MEDIAN_MAX_RADIUS, SWITCH_INPUTS};
pub mod text;
pub use text::{TextParams, TEXT_ANCHORS, TEXT_JUSTIFY, TEXT_TOKENS};
pub mod matte;
pub mod matte_track;
pub use matte::{EdgeMaps, MatteObject, MatteParams, MatteStroke, MATTE_OUTPUTS};
pub mod aicrypto;
pub use aicrypto::{AiCryptoParams, AICRYPTO_LAYER};
use std::collections::{HashMap, HashSet};
use std::num::NonZeroU64;
use std::path::{Path, PathBuf};
use std::sync::atomic::AtomicBool;
use std::sync::{Arc, Mutex, OnceLock};

pub const NONE: u32 = u32::MAX;
pub const SLOT_U32: u64 = (TILE * TILE * 2) as u64;
pub const SLOT_BYTES: u64 = SLOT_U32 * 4;
pub const RGBA: &str = "rgba";
/// The rgba of an EXR written as float, kept as float (STMap, data); alongside the half rgba.
pub const RGBA_F32: &str = "rgba_f32";
pub const MAX_POOL_BUFFERS: usize = 8;
pub const MAX_SLOTS_PER_BUFFER: u64 = 2000 * 1024 * 1024 / SLOT_BYTES;
/// Objects picked per Cryptomatte node (list passed through the aux buffer).
pub const CRYPTO_MAX_IDS: usize = 4096;
/// Size of an upload buffer (ring of reused buffers).
const STAGING_BYTES: u64 = 64 << 20;

/// Result of a tile: [slot] for half, [RG slot, BA slot] for float.
pub type TileRef = [u32; 2];
pub const NO_TILE: TileRef = [NONE, NONE];

/// One pixel on its way back from the card (`Engine::read_pixel_async`, `Engine::poll_pixel`).
pub struct PixelRead {
    buf: wgpu::Buffer,
    /// 0 waiting, 1 mapped, 2 failed.
    state: Arc<std::sync::atomic::AtomicU8>,
}

// -------------------------------------------------------------- layers --

#[derive(Clone, Debug, PartialEq, Eq, Hash)]
pub struct LayerDesc {
    pub name: String,
    pub channels: Vec<String>,
    /// Stored as float32 (2 slots per tile) rather than half.
    pub float: bool,
}

/// A level-0 layer in RAM, in the pool format.
#[derive(Clone)]
pub struct TiledData {
    pub tiles_x: u32,
    pub tiles_y: u32,
    /// SLOT_U32 (half) or 2 × SLOT_U32 (float).
    pub words_per_tile: usize,
    pub data: Vec<u32>,
}

impl TiledData {
    pub fn tile(&self, t: TileCoord) -> &[u32] {
        let i = (t.ty * self.tiles_x + t.tx) as usize * self.words_per_tile;
        &self.data[i..i + self.words_per_tile]
    }

    pub fn is_float(&self) -> bool {
        self.words_per_tile == 2 * SLOT_U32 as usize
    }

    /// Packs up to 4 f32 planes (missing channel: 0, missing alpha: 1).
    pub fn from_planes(width: u32, height: u32, planes: &[&PlaneF32], float: bool) -> Self {
        Self::from_planes_alpha(width, height, planes, float, 1.0)
    }

    /// `alpha_default`: alpha value when the layer has none.
    pub fn from_planes_alpha(width: u32, height: u32, planes: &[&PlaneF32], float: bool, alpha_default: f32) -> Self {
        use rayon::prelude::*;
        let (tiles_x, tiles_y) = tile_grid(width, height);
        let slot = SLOT_U32 as usize;
        let words_per_tile = if float { 2 * slot } else { slot };
        let mut data = vec![0u32; (tiles_x * tiles_y) as usize * words_per_tile];
        let w = width as usize;
        let h = height as usize;
        let t = TILE as usize;
        data.par_chunks_mut(words_per_tile).enumerate().for_each(|(i, tile)| {
            let tx = i % tiles_x as usize;
            let ty = i / tiles_x as usize;
            let x0 = tx * t;
            let y0 = ty * t;
            let cw = w.saturating_sub(x0).min(t);
            let ch = h.saturating_sub(y0).min(t);
            for py in 0..ch {
                let y = y0 + py;
                let get = |c: usize, px: usize, default: f32| -> f32 {
                    planes.get(c).map(|p| p.row(y)[x0 + px]).unwrap_or(default)
                };
                for px in 0..cw {
                    let o = (py * t + px) * 2;
                    if float {
                        tile[o] = get(0, px, 0.0).to_bits();
                        tile[o + 1] = get(1, px, 0.0).to_bits();
                        tile[slot + o] = get(2, px, 0.0).to_bits();
                        tile[slot + o + 1] = get(3, px, alpha_default).to_bits();
                    } else {
                        let hb = |v: f32| half::f16::from_f32(v).to_bits() as u32;
                        tile[o] = hb(get(0, px, 0.0)) | (hb(get(1, px, 0.0)) << 16);
                        tile[o + 1] = hb(get(2, px, 0.0)) | (hb(get(3, px, alpha_default)) << 16);
                    }
                }
            }
        });
        Self { tiles_x, tiles_y, words_per_tile, data }
    }

    /// Next pyramid level (`w` × `h`: size of this level), computed on the CPU and
    /// bit-identical to the GPU reduction: 2×2 average of the halves (`k_mip`, repeated edges,
    /// off-image margin included) for images, top-left pixel for float data
    /// (zero margin, like the Read's point sampling).
    pub fn half_res(&self, w: u32, h: u32) -> Self {
        use rayon::prelude::*;
        let (lw, lh) = level_size(w, h, 1);
        let (tiles_x, tiles_y) = tile_grid(lw, lh);
        let words_per_tile = self.words_per_tile;
        let mut data = vec![0u32; (tiles_x * tiles_y) as usize * words_per_tile];
        data.par_chunks_mut(words_per_tile).enumerate().for_each(|(i, tile)| self.half_res_tile(w, h, tiles_x, i, tile));
        Self { tiles_x, tiles_y, words_per_tile, data }
    }

    /// Tiles `tiles` (indices) of the next pyramid level `dst` (as `half_res` makes it) computed
    /// again from this level (`w` × `h`): after pixels changed under them.
    pub fn half_res_into(&self, w: u32, h: u32, dst: &mut TiledData, tiles: &[usize]) {
        use rayon::prelude::*;
        let (tx, wpt) = (dst.tiles_x, dst.words_per_tile);
        let want: HashSet<usize> = tiles.iter().copied().collect();
        dst.data.par_chunks_mut(wpt).enumerate().filter(|(i, _)| want.contains(i)).for_each(|(i, tile)| self.half_res_tile(w, h, tx, i, tile));
    }

    /// Tile `i` of the next level (`tiles_x` wide) from this level (`w` × `h`).
    fn half_res_tile(&self, w: u32, h: u32, tiles_x: u32, i: usize, tile: &mut [u32]) {
        let float = self.is_float();
        let slot = SLOT_U32 as usize;
        let words_per_tile = self.words_per_tile;
        let (w, h) = (w as usize, h as usize);
        let t = TILE as usize;
        let src_tx = self.tiles_x as usize;
        let px = |x: usize, y: usize| -> usize { ((y / t) * src_tx + x / t) * words_per_tile + ((y % t) * t + (x % t)) * 2 };
        let hf = |b: u32| half::f16::from_bits(b as u16).to_f32();
        let hb = |v: f32| half::f16::from_f32(v).to_bits() as u32;
        if !float {
            // an image: its rows on all the cores (the same values)
            use rayon::prelude::*;
            let x0 = (i % tiles_x as usize) * t;
            let y0 = (i / tiles_x as usize) * t;
            tile[..t * t * 2].par_chunks_mut(t * 2).enumerate().for_each(|(py, row)| {
                let sy = (y0 + py) * 2;
                let (ya, yb) = (sy.min(h - 1), (sy + 1).min(h - 1));
                for qx in 0..t {
                    let sx = (x0 + qx) * 2;
                    let (xa, xb) = (sx.min(w - 1), (sx + 1).min(w - 1));
                    let mut v = [0f32; 4];
                    for (x, y) in [(xa, ya), (xb, ya), (xa, yb), (xb, yb)] {
                        let k = px(x, y);
                        let (rg, ba) = (self.data[k], self.data[k + 1]);
                        v[0] += hf(rg);
                        v[1] += hf(rg >> 16);
                        v[2] += hf(ba);
                        v[3] += hf(ba >> 16);
                    }
                    row[qx * 2] = hb(v[0] * 0.25) | (hb(v[1] * 0.25) << 16);
                    row[qx * 2 + 1] = hb(v[2] * 0.25) | (hb(v[3] * 0.25) << 16);
                }
            });
            return;
        }
        let x0 = (i % tiles_x as usize) * t;
        let y0 = (i / tiles_x as usize) * t;
        for py in 0..t {
            for qx in 0..t {
                let (sx, sy) = ((x0 + qx) * 2, (y0 + py) * 2);
                if sx < w && sy < h {
                    let k = px(sx, sy);
                    let o = (py * t + qx) * 2;
                    tile[o..o + 2].copy_from_slice(&self.data[k..k + 2]);
                    tile[slot + o..slot + o + 2].copy_from_slice(&self.data[slot + k..slot + k + 2]);
                }
            }
        }
    }

    /// Proxy: level 1 (half resolution) directly from the planes, identical to what
    /// the GPU computes from level 0 — 2×2 average of the half values (`k_mip`, repeated
    /// edges) for images, top-left pixel (`k_mip_point`) for data (Cryptomatte
    /// IDs, P, depth: never averaged).
    pub fn from_planes_half_res(width: u32, height: u32, planes: &[&PlaneF32], float: bool, alpha_default: f32) -> Self {
        use rayon::prelude::*;
        let (lw, lh) = level_size(width, height, 1);
        let (tiles_x, tiles_y) = tile_grid(lw, lh);
        let slot = SLOT_U32 as usize;
        let words_per_tile = if float { 2 * slot } else { slot };
        let mut data = vec![0u32; (tiles_x * tiles_y) as usize * words_per_tile];
        let (w, h) = (width as usize, height as usize);
        let t = TILE as usize;
        let q = |v: f32| half::f16::from_f32(v).to_f32();
        let hb = |v: f32| half::f16::from_f32(v).to_bits() as u32;
        data.par_chunks_mut(words_per_tile).enumerate().for_each(|(i, tile)| {
            let x0 = (i % tiles_x as usize) * t;
            let y0 = (i / tiles_x as usize) * t;
            let defaults = [0.0, 0.0, 0.0, alpha_default];
            // the whole tile, off-image margin included: coordinates clamped to the edge,
            // like the GPU (the proxy is bit-identical to level 1 computed by `k_mip`)
            for py in 0..t {
                let ya = ((y0 + py) * 2).min(h - 1);
                let yb = ((y0 + py) * 2 + 1).min(h - 1);
                for px in 0..t {
                    // data (float): margin left at zero, like point sampling
                    if float && ((x0 + px) * 2 >= w || (y0 + py) * 2 >= h) {
                        continue;
                    }
                    let xa = ((x0 + px) * 2).min(w - 1);
                    let xb = ((x0 + px) * 2 + 1).min(w - 1);
                    let o = (py * t + px) * 2;
                    let mut v = [0f32; 4];
                    for (c, vc) in v.iter_mut().enumerate() {
                        *vc = match planes.get(c) {
                            None => defaults[c],
                            Some(p) if float => p.row(ya)[xa],
                            Some(p) => {
                                let (ra, rb) = (p.row(ya), p.row(yb));
                                (q(ra[xa]) + q(ra[xb]) + q(rb[xa]) + q(rb[xb])) * 0.25
                            }
                        };
                    }
                    if float {
                        tile[o] = v[0].to_bits();
                        tile[o + 1] = v[1].to_bits();
                        tile[slot + o] = v[2].to_bits();
                        tile[slot + o + 1] = v[3].to_bits();
                    } else {
                        tile[o] = hb(v[0]) | (hb(v[1]) << 16);
                        tile[o + 1] = hb(v[2]) | (hb(v[3]) << 16);
                    }
                }
            }
        });
        Self { tiles_x, tiles_y, words_per_tile, data }
    }
}

// ---------------------------------------------------------- disk cache --

/// Disk cache of source layers: one LZ4 file per layer, key =
/// blake3(path, size, date, part, channels, format).
pub struct DiskCache {
    pub dir: PathBuf,
    pub budget_bytes: u64,
    writers: Mutex<Vec<std::thread::JoinHandle<()>>>,
}

const DISK_MAGIC: &[u8; 4] = b"ADL1";

impl DiskCache {
    pub fn new(dir: PathBuf, budget_bytes: u64) -> Self {
        let _ = std::fs::create_dir_all(&dir);
        Self { dir, budget_bytes, writers: Mutex::new(Vec::new()) }
    }

    /// Directory `ADAM_CACHE`, else the platform cache folder (`%LOCALAPPDATA%/GearComp/cache`, `~/.cache/gear-comp`),
    /// budget `ADAM_CACHE_GB` (default 30).
    pub fn from_env() -> Option<Arc<DiskCache>> {
        let dir = std::env::var("ADAM_CACHE").unwrap_or_else(|_| adam_core::platform::cache_root().to_string_lossy().into_owned());
        if dir.is_empty() || dir == "off" {
            return None;
        }
        let gb: u64 = std::env::var("ADAM_CACHE_GB").ok().and_then(|v| v.parse().ok()).unwrap_or(30);
        Some(Arc::new(DiskCache::new(PathBuf::from(dir), gb << 30)))
    }

    fn path(&self, key: &str) -> PathBuf {
        self.dir.join(format!("{key}.adl"))
    }

    pub fn read(&self, key: &str) -> Option<TiledData> {
        use rayon::prelude::*;
        let bytes = std::fs::read(self.path(key)).ok()?;
        if bytes.len() < 16 || &bytes[..4] != DISK_MAGIC {
            return None;
        }
        let u = |o: usize| u32::from_le_bytes(bytes[o..o + 4].try_into().unwrap());
        let tiles_x = u(4);
        let tiles_y = u(8);
        let words_per_tile = u(12) as usize;
        let n = (tiles_x * tiles_y) as usize;
        let mut ranges = Vec::with_capacity(n);
        let mut o = 16;
        for _ in 0..n {
            let len = u(o) as usize;
            ranges.push((o + 4, o + 4 + len));
            o += 4 + len;
            if o > bytes.len() {
                return None;
            }
        }
        let mut data = vec![0u32; n * words_per_tile];
        let ok = data
            .par_chunks_mut(words_per_tile)
            .zip(ranges.par_iter())
            .all(|(dst, &(a, b))| match lz4_flex::decompress_into(&bytes[a..b], bytemuck::cast_slice_mut(dst)) {
                Ok(len) => len == words_per_tile * 4,
                Err(_) => false,
            });
        // touch the file for LRU eviction
        let _ = std::fs::File::options().append(true).open(self.path(key)).and_then(|f| f.set_modified(std::time::SystemTime::now()));
        ok.then_some(TiledData { tiles_x, tiles_y, words_per_tile, data })
    }

    /// Writes in the background (does not block the display).
    pub fn write_async(self: &Arc<Self>, key: String, data: Arc<TiledData>) {
        let me = self.clone();
        let h = std::thread::spawn(move || {
            use rayon::prelude::*;
            let chunks: Vec<Vec<u8>> = data
                .data
                .par_chunks(data.words_per_tile)
                .map(|t| lz4_flex::compress(bytemuck::cast_slice(t)))
                .collect();
            let mut out = Vec::with_capacity(16 + chunks.iter().map(|c| c.len() + 4).sum::<usize>());
            out.extend_from_slice(DISK_MAGIC);
            out.extend_from_slice(&data.tiles_x.to_le_bytes());
            out.extend_from_slice(&data.tiles_y.to_le_bytes());
            out.extend_from_slice(&(data.words_per_tile as u32).to_le_bytes());
            for c in &chunks {
                out.extend_from_slice(&(c.len() as u32).to_le_bytes());
                out.extend_from_slice(c);
            }
            let tmp = me.path(&format!("{key}.tmp"));
            if std::fs::write(&tmp, &out).is_ok() {
                let _ = std::fs::rename(&tmp, me.path(&key));
            }
            me.enforce_budget();
        });
        self.writers.lock().unwrap().push(h);
    }

    /// Waits for pending writes to finish.
    pub fn flush(&self) {
        let hs: Vec<_> = self.writers.lock().unwrap().drain(..).collect();
        for h in hs {
            let _ = h.join();
        }
    }

    /// Bytes used by the cached layers.
    pub fn usage(&self) -> u64 {
        std::fs::read_dir(&self.dir)
            .into_iter()
            .flatten()
            .flatten()
            .filter(|e| e.path().extension().is_some_and(|x| x == "adl"))
            .filter_map(|e| e.metadata().ok().map(|m| m.len()))
            .sum()
    }

    /// Removes the layers nobody read for `age` (a read touches its file).
    pub fn expire(&self, age: std::time::Duration) {
        let Some(limit) = std::time::SystemTime::now().checked_sub(age) else { return };
        for e in std::fs::read_dir(&self.dir).into_iter().flatten().flatten() {
            if e.path().extension().is_some_and(|x| x == "adl") && e.metadata().and_then(|m| m.modified()).is_ok_and(|t| t < limit) {
                let _ = std::fs::remove_file(e.path());
            }
        }
    }

    /// Clears the cache.
    pub fn clear(&self) {
        for e in std::fs::read_dir(&self.dir).into_iter().flatten().flatten() {
            if e.path().extension().is_some_and(|x| x == "adl") {
                let _ = std::fs::remove_file(e.path());
            }
        }
    }

    fn enforce_budget(&self) {
        let Ok(rd) = std::fs::read_dir(&self.dir) else { return };
        let mut files: Vec<(std::time::SystemTime, u64, PathBuf)> = rd
            .flatten()
            .filter(|e| e.path().extension().map(|x| x == "adl").unwrap_or(false))
            .filter_map(|e| {
                let m = e.metadata().ok()?;
                Some((m.modified().ok()?, m.len(), e.path()))
            })
            .collect();
        let mut total: u64 = files.iter().map(|f| f.1).sum();
        let budget = cache_budget(&self.dir, self.budget_bytes, total);
        files.sort();
        for (_, len, p) in files {
            if total <= budget {
                break;
            }
            if std::fs::remove_file(&p).is_ok() {
                total -= len;
            }
        }
    }
}

/// Free space the disk caches always leave on their drive, whatever their maximum size: a cache
/// never fills the system disk.
pub const CACHE_KEEP_FREE: u64 = 20 << 30;

/// Days after which a cached layer or sequence copy nobody used is removed (`tidy_caches`).
pub const CACHE_UNUSED_DAYS: u64 = 30;

/// The bytes a cache in `dir` may hold: `budget`, or less when more would leave under
/// `CACHE_KEEP_FREE` free on the drive (`used`: what the cache holds now, which it can give back).
pub fn cache_budget(dir: &Path, budget: u64, used: u64) -> u64 {
    match adam_core::platform::free_disk(dir) {
        Some(free) => budget.min((used + free).saturating_sub(CACHE_KEEP_FREE)),
        None => budget,
    }
}

/// At startup, in the background: the layers and sequence copies nobody used for
/// `CACHE_UNUSED_DAYS` are removed. Add-on Task results, converted meshes and the images handed
/// to scenes (`exchange`) are kept: scenes name them.
pub fn tidy_caches() {
    let age = std::time::Duration::from_secs(CACHE_UNUSED_DAYS * 86400);
    if let Some(d) = DiskCache::from_env() {
        d.expire(age);
    }
    node_cache::expire(age);
    seq::expire_mirror(age);
}

// ------------------------------------------------------------- sources --

enum SourceKind {
    /// One EXR part per layer, with the channel names in quad order.
    Exr { path: PathBuf, parts: Vec<(usize, Vec<String>)> },
    /// PNG / JPEG / TIFF / PSD: a single rgba layer, converted to ACEScg on read. `vis`: a PSD's
    /// layers shown or hidden by the Read ((layer id, shown); empty: the file's flattened image).
    Image { path: PathBuf, space: image_io::InputSpace, vis: psd::PsdView },
    /// Camera RAW (half-resolution quads, see raw.rs).
    Raw { path: PathBuf },
    /// One frame of a video (FFmpeg, adam-video): an rgba layer converted to ACEScg.
    Video { path: PathBuf, frame: i32, space: image_io::InputSpace },
    Synthetic,
    /// Pixels given by the application (a painted layer): held in memory only, never freed (there
    /// is no file to read them back from).
    Memory,
    /// Missing or unreadable file: transparent black image (the Read stays in the scene).
    Missing,
}

/// Source name of a video frame (unique per file and frame).
pub fn video_frame_name(path: &str, frame: i32) -> String {
    format!("{path}?frame={frame}")
}

/// Read that changes frame with the timeline: numbered sequence or video / RAW clip.
pub fn is_timeline_read(path: &str) -> bool {
    seq::is_pattern(path) || is_video_path(path)
}

/// Space a display-referred file is read in so that the viewer (`display`, `view` of the OCIO
/// config) shows it as a player does: the inverse of an ACES view. None for other views.
pub fn display_referred_space(display: &str, view: &str) -> Option<image_io::InputSpace> {
    if !view.starts_with("ACES") {
        return None;
    }
    if display.starts_with("sRGB") {
        Some(image_io::InputSpace::OutputAcesSrgb)
    } else if display.contains("Rec.709") {
        Some(image_io::InputSpace::OutputAcesRec709)
    } else {
        None
    }
}

/// Space a file just given to a Read is settled in, `viewer` being the inverse of the viewer's ACES
/// view (`display_referred_space`): that one for a video or an sRGB picture. A PNG that says it is
/// Rec.709 gamma 2.4 keeps its own curve, whatever the display: the inverse of the Rec.709 view.
/// None: left as detected.
fn settled_space(viewer: image_io::InputSpace, video: bool, png: bool, detected: Option<image_io::InputSpace>) -> Option<image_io::InputSpace> {
    match detected {
        _ if video => Some(viewer),
        Some(image_io::InputSpace::Srgb) => Some(viewer),
        Some(image_io::InputSpace::Rec709Video) if png => Some(image_io::InputSpace::OutputAcesRec709),
        _ => None,
    }
}

/// Is the file a clip read as a sequence (MOV, MXF, MP4… video, or a camera clip)?
/// Also a file whose extension a format plugin lists, unless Gear Comp reads it as a picture.
pub fn is_video_path(path: &str) -> bool {
    adam_video::is_video_path(Path::new(path)) || addon_clip(Path::new(path)).is_some() || plugin_extension(Path::new(path))
}

/// Does a format plugin list this file's extension, and no reader of pictures come first?
/// (EXR, the image formats and camera RAW photos are read by Gear Comp itself.)
fn plugin_extension(path: &Path) -> bool {
    let own_picture = image_io::is_image_path(path) || raw::is_raw_path(path) || path.extension().is_some_and(|e| e.eq_ignore_ascii_case("exr"));
    !own_picture && format_plugins::claims(path)
}

/// Is the clip read by a format plugin? For an extension that only plugins list, yes without
/// opening the file (the plugin's answer comes when it is read). For one the movie decoders
/// also read, the plugins are asked first: yes when one opens the file or says it is its own
/// but damaged, no when none takes it or the file is missing.
fn is_plugin_clip(path: &Path) -> bool {
    if !plugin_extension(path) {
        return false;
    }
    if !adam_video::is_video_path(path) {
        return true;
    }
    match format_plugins::lookup(path) {
        format_plugins::Lookup::Clip(_) => true,
        // (a missing file is the other reader's to report)
        format_plugins::Lookup::Broken(_) => path.is_file(),
        format_plugins::Lookup::NotMine => false,
    }
}

/// A numbered pattern (`####`, `%04d`...) of files that a format plugin reads names a camera's
/// frame files, one clip. The plugin interface knows no pattern: a clip is opened from one file
/// and has frames, and a plugin for such a format opens the whole numbered series from any of
/// its files. So the pattern stands for the first file there is, written as the pattern was
/// (its folder and variables kept). `None`: not such a pattern. An error: no file matches.
///
/// `resolved` is `pattern` as the files have it (variables and relative folders resolved). A
/// plugin that gives one frame per file shows that first frame only.
pub fn pattern_clip_file(pattern: &str, resolved: &str) -> Option<anyhow::Result<String>> {
    let p = Path::new(pattern);
    if !seq::is_pattern(pattern) || !(plugin_extension(p) || addon_clip(p).is_some()) {
        return None;
    }
    Some(match seq::scan_frames(resolved).first() {
        Some(&first) => Ok(seq::frame_path(pattern, first)),
        None => Err(anyhow::anyhow!("{pattern}: sequence not found")),
    })
}

/// The clip a format plugin opened for `path`; `None` when the file is not a plugin's
/// ([`is_plugin_clip`]).
fn plugin_clip(path: &Path) -> Option<anyhow::Result<Arc<format_plugins::Clip>>> {
    if !is_plugin_clip(path) {
        return None;
    }
    Some(match format_plugins::lookup(path) {
        format_plugins::Lookup::Clip(c) => Ok(c),
        format_plugins::Lookup::Broken(e) => Err(anyhow::anyhow!(e)),
        format_plugins::Lookup::NotMine => Err(anyhow::anyhow!("{}: no format plugin reads this file", path.display())),
    })
}

/// A clip that comes developed in linear ACEScg, with no choice of input space: read by a format
/// plugin (or one that only a plugin could read, [`addon_clip`]).
fn is_kit(path: &Path) -> bool {
    addon_clip(path).is_some() || is_plugin_clip(path)
}

/// See [`is_kit`]: for the window, which reads such clips with [`KitClip`].
pub fn is_kit_clip(path: &str) -> bool {
    is_kit(Path::new(path))
}

/// Camera clip formats that only a format plugin reads (extension, name): Gear Comp carries no
/// reader for them. They stay clips with no plugin installed, so that a scene naming one says
/// what is missing ([`needs_addon`]) and is not tried as a movie or a picture.
const ADDON_CLIPS: &[(&str, &str)] = &[("braw", "Blackmagic RAW"), ("r3d", "RED R3D")];

/// The format's name when `path` is one of [`ADDON_CLIPS`].
fn addon_clip(path: &Path) -> Option<&'static str> {
    let ext = path.extension()?;
    ADDON_CLIPS.iter().find(|(e, _)| ext.eq_ignore_ascii_case(e)).map(|&(_, name)| name)
}

/// What to say of a clip of [`ADDON_CLIPS`] that no loaded plugin reads: what is missing and
/// where it goes, then the libraries that were found but could not be loaded, if any.
fn needs_addon(path: &Path, format: &str) -> anyhow::Error {
    let skipped: Vec<String> = format_plugins::failed().iter().map(|(lib, why)| format!("{} ({why})", lib.display())).collect();
    let file = path.display();
    if skipped.is_empty() {
        anyhow::anyhow!("{file}: {format} is read by a format add-on, and none is installed for it. Put the add-on's plugin library in a “plugins” folder beside the program, or name it in ADAM_PLUGINS")
    } else {
        anyhow::anyhow!("{file}: {format} is read by a format add-on, and no loaded plugin reads it. Found but skipped: {}", skipped.join("; "))
    }
}

/// A numbered pattern of a format plugin's files stands for the clip of its first file
/// ([`pattern_clip_file`]); any other path for itself. An error: such a pattern with no file.
fn series_clip_file(path: &str) -> anyhow::Result<std::borrow::Cow<'_, str>> {
    match pattern_clip_file(path, path) {
        Some(file) => Ok(file?.into()),
        None => Ok(path.into()),
    }
}

/// Why sequence or clip Read frame `rf` has no frame at all: a clip that does not open says why
/// (no format add-on reads it, a damaged file…), a sequence that none of its files was found.
fn no_frame_reason(rf: &ReadFrame) -> String {
    if rf.video {
        if let Err(e) = clip_summary(&rf.pattern) {
            return format!("{e:#}");
        }
    }
    format!("{}: no frame found", rf.pattern)
}

/// Clip header: (format description, frames, frame rate, width, height).
pub fn clip_summary(path: &str) -> anyhow::Result<(String, i32, f64, u32, u32)> {
    let path = &*series_clip_file(path)?;
    let p = Path::new(path);
    if let Some(c) = plugin_clip(p) {
        let c = c?;
        return Ok((c.format.clone(), c.frames.min(i32::MAX as usize) as i32, c.fps, c.width, c.height));
    }
    if let Some(format) = addon_clip(p) {
        return Err(needs_addon(p, format));
    }
    let i = adam_video::probe(p)?;
    let codec = if i.profile.is_empty() { i.codec.clone() } else { format!("{} {}", i.codec, i.profile) };
    Ok((codec, i.frames, i.fps, i.width, i.height))
}

/// All the information of a clip, for display: (label, value), in order.
/// Video: codec, bit depth, chroma, declared color, container, bitrate, duration, timecode,
/// then the file metadata as is.
pub fn clip_details(path: &str) -> Vec<(String, String)> {
    let Ok(path) = series_clip_file(path) else { return Vec::new() };
    let p = Path::new(&*path);
    let mut v: Vec<(String, String)> = Vec::new();
    if let Some(c) = plugin_clip(p) {
        let Ok(c) = c else { return v };
        v.push(("format".into(), c.format.clone()));
        v.push(("size".into(), format!("{} × {}", c.width, c.height)));
        v.push(("frames".into(), c.frames.to_string()));
        v.push(("frame rate".into(), format!("{:.3} fps", c.fps)));
        if let Some(tc) = &c.timecode {
            v.push(("timecode".into(), tc.clone()));
        }
        // (the picture is brought to square pixels: the size above is the one shown)
        if (c.pixel_aspect - 1.0).abs() > 1e-3 {
            let ratio = format!("{:.3}", c.pixel_aspect);
            v.push(("pixel aspect".into(), format!("{} (brought to square pixels)", ratio.trim_end_matches('0').trim_end_matches('.'))));
        }
        let from = if c.colorspace.is_empty() { String::new() } else { format!(" (from {})", c.colorspace) };
        v.push(("output".into(), format!("linear ACEScg{from}, float")));
        v.push(("plugin".into(), format!("{} {}", c.plugin, c.plugin_version)));
        if c.plugin_levels() > 0 {
            v.push(("reduced sizes".into(), format!("{} read by the plugin", c.plugin_levels())));
        }
        if let Ok(m) = std::fs::metadata(p) {
            v.push(("file".into(), format!("{:.2} GB", m.len() as f64 / 1e9)));
        }
        // (a plugin's line that says again what is shown above is not repeated)
        for (k, val) in &c.meta {
            if !v.iter().any(|(k0, v0)| k0 == k && v0 == val) {
                v.push((k.clone(), val.clone()));
            }
        }
        return v;
    }
    if addon_clip(p).is_some() {
        return v;
    }
    let Ok(i) = adam_video::probe(p) else { return v };
    let codec = if i.profile.is_empty() { i.codec.clone() } else { format!("{} {}", i.codec, i.profile) };
    v.push(("codec".into(), codec));
    v.push(("depth".into(), format!("{} bits", i.bit_depth)));
    v.push(("chroma".into(), if i.has_alpha { format!("{} + alpha", i.chroma) } else { i.chroma.clone() }));
    v.push(("pixel format".into(), i.pix_fmt.clone()));
    v.push(("size".into(), format!("{} × {}", i.width, i.height)));
    v.push(("frames".into(), i.frames.to_string()));
    v.push(("frame rate".into(), format!("{:.3} fps", i.fps)));
    v.push(("duration".into(), format!("{:.2} s", i.duration)));
    if let Some(tc) = &i.timecode {
        v.push(("timecode".into(), tc.clone()));
    }
    v.push(("YCbCr matrix".into(), i.matrix.clone()));
    v.push(("range".into(), match i.range.as_str() { "MPEG" => "video (16–235)".into(), "JPEG" => "full (0–255)".into(), r => r.to_string() }));
    v.push(("declared transfer".into(), i.transfer.clone()));
    v.push(("declared primaries".into(), i.primaries.clone()));
    v.push(("container".into(), i.container.clone()));
    if i.bitrate > 0 {
        v.push(("bit rate".into(), format!("{:.0} Mbit/s", i.bitrate as f64 / 1e6)));
    }
    if let Ok(m) = std::fs::metadata(p) {
        v.push(("file".into(), format!("{:.2} GB", m.len() as f64 / 1e9)));
    }
    for (k, val) in &i.metadata {
        v.push((k.clone(), val.clone()));
    }
    v
}

/// Frame `frame` (1..) of a clip as float rgba, and the color space of its values.
/// A format plugin's clip: developed in linear ACEScg, Gear Comp's working space.
fn clip_frame(path: &Path, frame: i32, space: image_io::InputSpace) -> anyhow::Result<(image_io::Decoded, image_io::InputSpace)> {
    if let Some(c) = plugin_clip(path) {
        let (width, height, rgba) = c?.frame(frame)?;
        return Ok((image_io::Decoded { width, height, rgba, has_alpha: false, float: true, icc: None, space: None }, image_io::InputSpace::AcesCg));
    }
    if let Some(format) = addon_clip(path) {
        return Err(needs_addon(path, format));
    }
    let f = adam_video::read_frame(path, frame)?;
    Ok((image_io::Decoded { width: f.width, height: f.height, rgba: f.rgba, has_alpha: true, float: false, icc: None, space: None }, space))
}

/// A Cryptomatte selection pattern (text field): `*` = any
/// sequence of characters, `?` = one character; without wildcards, the exact name.
pub fn crypto_match(pattern: &str, name: &str) -> bool {
    let (p, n): (Vec<char>, Vec<char>) = (pattern.chars().collect(), name.chars().collect());
    // backtrack to the last star (linear in practice)
    let (mut i, mut j, mut star, mut mark) = (0usize, 0usize, None::<usize>, 0usize);
    while j < n.len() {
        if i < p.len() && (p[i] == '?' || p[i] == n[j]) {
            i += 1;
            j += 1;
        } else if i < p.len() && p[i] == '*' {
            star = Some(i);
            i += 1;
            mark = j;
        } else if let Some(si) = star {
            i = si + 1;
            mark += 1;
            j = mark;
        } else {
            return false;
        }
    }
    while i < p.len() && p[i] == '*' {
        i += 1;
    }
    i == p.len()
}

/// Lines of the Cryptomatte selection field: one entry per line (or comma-separated,
/// like a pasted matteList), surrounding spaces and quotes removed.
pub fn crypto_patterns(text: &str) -> Vec<String> {
    text.split(['\n', ',']).map(|l| l.trim().trim_matches('"').trim().to_string()).filter(|l| !l.is_empty()).collect()
}

/// Manifest objects kept by a selection (patterns in order; `-pattern` removes):
/// indices into `entries`, in manifest order.
pub fn crypto_select(entries: &[(String, u32)], selection: &[String]) -> Vec<usize> {
    let mut on = vec![false; entries.len()];
    for pat in selection {
        let (keep, p) = match pat.strip_prefix('-') {
            Some(rest) => (false, rest.trim()),
            None => (true, pat.as_str()),
        };
        if p.contains(['*', '?']) {
            for (k, (name, _)) in entries.iter().enumerate() {
                if crypto_match(p, name) {
                    on[k] = keep;
                }
            }
        } else if let Some(k) = entries.iter().position(|(name, _)| name == p) {
            on[k] = keep;
        }
    }
    on.iter().enumerate().filter(|(_, v)| **v).map(|(k, _)| k).collect()
}

/// Manifest of a Cryptomatte layer: name → ID (bits of the f32).
#[derive(Clone, Debug)]
pub struct CryptoManifest {
    pub layer: String,
    pub entries: Vec<(String, u32)>,
}

/// A decoded layer of a source: filled once like a `OnceLock` (a concurrent `get_or_init` waits
/// for the one decoding), but emptied through `&self`, since a source is shared with the thread
/// that loads it (`Arc<Source>`). Reading never waits for a decode in progress.
#[derive(Default)]
struct Slot {
    data: std::sync::RwLock<Option<Arc<TiledData>>>,
    init: Mutex<()>,
}

impl Slot {
    fn with(d: Option<Arc<TiledData>>) -> Slot {
        Slot { data: std::sync::RwLock::new(d), init: Mutex::new(()) }
    }

    fn get(&self) -> Option<Arc<TiledData>> {
        self.data.read().unwrap_or_else(|e| e.into_inner()).clone()
    }

    fn is_set(&self) -> bool {
        self.data.read().unwrap_or_else(|e| e.into_inner()).is_some()
    }

    /// Keeps what is already there (as `OnceLock::set`).
    fn set(&self, d: Arc<TiledData>) {
        let mut g = self.data.write().unwrap_or_else(|e| e.into_inner());
        if g.is_none() {
            *g = Some(d);
        }
    }

    fn get_or_init(&self, f: impl FnOnce() -> Arc<TiledData>) -> Arc<TiledData> {
        if let Some(d) = self.get() {
            return d;
        }
        // one decode at a time per layer; a panic in `f` leaves the slot empty (tried again)
        let _g = self.init.lock().unwrap_or_else(|e| e.into_inner());
        if let Some(d) = self.get() {
            return d;
        }
        let d = f();
        self.set(d.clone());
        d
    }

    fn clear(&self) {
        *self.data.write().unwrap_or_else(|e| e.into_inner()) = None;
    }
}

/// The engine's sources. Each is shared (`Arc`) so that a thread loading one keeps it alive even
/// when the scene replaces it meanwhile; there is no `&mut` access, and a replaced source is
/// retired so that it writes nothing more into the shared caches.
#[derive(Default)]
pub struct Sources(Vec<Arc<Source>>);

/// A Read's files as last read (`Engine::read_disk_probe`), to compare with the disk.
pub struct ReadDiskProbe {
    /// A sequence's pattern and the frames it had.
    seq: Option<(String, (i32, i32))>,
    /// The file the Read shows.
    source: Option<Arc<Source>>,
}

impl ReadDiskProbe {
    /// Asks the disk (slow on a share): the sequence gained or lost frames, or the file shown is
    /// not the one read any more.
    pub fn changed(&self) -> bool {
        if let Some((path, range)) = &self.seq {
            if seq::scan(path) != Some(*range) {
                return true;
            }
        }
        self.source.as_ref().is_some_and(|s| !s.file_unchanged())
    }

    /// The same files as last read as `other` (the disk not asked): a Read reloaded meanwhile is
    /// not, and an answer about its old files says nothing about it.
    pub fn same_as(&self, other: &ReadDiskProbe) -> bool {
        self.seq == other.seq
            && match (&self.source, &other.source) {
                (Some(a), Some(b)) => Arc::ptr_eq(a, b),
                (None, None) => true,
                _ => false,
            }
    }
}

impl Sources {
    pub fn push(&mut self, s: Source) {
        self.0.push(Arc::new(s));
    }

    /// Puts `s` in place of source `i`; the old one is retired (a thread still loading it
    /// finishes into its own memory, dropped afterwards).
    pub fn replace(&mut self, i: usize, s: Source) {
        let old = std::mem::replace(&mut self.0[i], Arc::new(s));
        old.retire();
    }

    // A loader or undo snapshot may still hold the old pixels.
    fn editable_memory(&mut self, i: usize) -> Option<&mut Source> {
        let s = self.0.get_mut(i)?;
        if !s.is_memory() {
            return None;
        }
        if Arc::get_mut(s).is_none() {
            let mut next = s.memory_copy(&s.name, s.file_stamp())?;
            next.mem_tiles = s.mem_tiles.clone();
            *s = Arc::new(next);
        }
        Arc::get_mut(s)
    }

    /// Paint only the specified tiles and their parents in the pyramid.
    pub fn memory_paint(&mut self, i: usize, tiles: &[(u32, u32)], paint: impl FnMut(u32, u32, &mut [u32])) {
        if let Some(s) = self.editable_memory(i) {
            s.memory_paint(tiles, paint);
        }
    }

    /// Finish a stroke with the revision used by saved caches.
    pub fn memory_commit(&mut self, i: usize, stamp: &str) {
        if let Some(s) = self.editable_memory(i) {
            s.file_stamp = stamp.to_string();
        }
    }
}

impl<'a> IntoIterator for &'a Sources {
    type Item = &'a Arc<Source>;
    type IntoIter = std::slice::Iter<'a, Arc<Source>>;
    fn into_iter(self) -> Self::IntoIter {
        self.0.iter()
    }
}

impl std::ops::Deref for Sources {
    type Target = [Arc<Source>];
    fn deref(&self) -> &[Arc<Source>] {
        &self.0
    }
}

// a source is loaded on other threads through its `Arc`
const _: fn() = || {
    fn shared<T: Send + Sync>() {}
    shared::<Source>();
};

/// The tiles of a source held in memory: its number (unique in the process) and the revision of
/// each full-resolution tile (a counter of the process, raised where painted).
#[derive(Clone)]
struct MemTiles {
    id: u64,
    tiles_x: u32,
    tiles_y: u32,
    rev: Vec<u64>,
}

static MEM_COUNTER: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(1);

fn mem_next() -> u64 {
    MEM_COUNTER.fetch_add(1, std::sync::atomic::Ordering::Relaxed)
}

/// A rectangle of pixels at a level, [x0, y0, x1, y1) (`Engine::eval_need`).
pub type Rect = [u32; 4];
type PixelNeeds = HashMap<usize, Footprint>;

enum Footprint {
    Whole,
    Area(Rect),
    Sparse(HashMap<TileCoord, Rect>),
}

fn tile_bounds([x, y, r, b]: Rect, w: u32, h: u32) -> Rect {
    [x / TILE * TILE, y / TILE * TILE, r.div_ceil(TILE).saturating_mul(TILE).min(w), b.div_ceil(TILE).saturating_mul(TILE).min(h)]
}

fn tiles_in([x, y, r, b]: Rect) -> usize {
    r.div_ceil(TILE).saturating_sub(x / TILE) as usize * b.div_ceil(TILE).saturating_sub(y / TILE) as usize
}

// Tiles a horizontal or vertical move could fill. Corners stay partial on either move.
fn border_tiles([x, y, r, b]: Rect, w: u32, h: u32) -> usize {
    let span = |a: u32, b: u32, size: u32| {
        let end = if b == size { b.div_ceil(TILE) } else { b / TILE };
        let full = end.saturating_sub(a.div_ceil(TILE));
        (full, b.div_ceil(TILE).saturating_sub(a / TILE + full))
    };
    let (cols, sides) = span(x, r, w);
    let (rows, ends) = span(y, b, h);
    (cols * ends + rows * sides) as usize
}

struct PlanEdges {
    reach: (u32, u32),
    inputs: Vec<usize>,
    passes: usize,
}

fn grow_rect([x, y, r, b]: Rect, rx: u32, ry: u32, w: u32, h: u32) -> Rect {
    let span = |a: u32, b: u32, r: u32, size: u32| {
        if r >= TILE {
            ((a / TILE).saturating_sub(1) * TILE, ((b.max(1) - 1) / TILE + 2).saturating_mul(TILE).min(size))
        } else {
            (a.saturating_sub(r), b.saturating_add(r).min(size))
        }
    };
    let (x0, x1) = span(x, r, rx, w);
    let (y0, y1) = span(y, b, ry, h);
    [x0, y0, x1, y1]
}

/// The smallest rectangle holding `a` and `b`.
fn union_rect(a: &Rect, b: &Rect) -> Rect {
    [a[0].min(b[0]), a[1].min(b[1]), a[2].max(b[2]), a[3].max(b[3])]
}

/// The cache key's salt of a tile computed only over the pixels `r` (`Engine::eval_need`).
fn need_salt(r: &Rect) -> u64 {
    hash_words(&[0x7061_7274_6961_6c00, r[0] as u64, r[1] as u64, r[2] as u64, r[3] as u64])
}

/// Source image: layers loaded on demand, in RAM, in the pool format.
pub struct Source {
    pub name: String,
    pub width: u32,
    pub height: u32,
    pub layers: Vec<LayerDesc>,
    pub crypto: Vec<CryptoManifest>,
    kind: SourceKind,
    cache: Vec<Slot>,
    /// Proxies (level 1) of the layers, for sequence frames.
    proxy: Vec<Slot>,
    /// CPU pyramid of each layer: levels 1, 2, … (index = level − 1), filled in
    /// as needed (never further than the requested level).
    pyr: Vec<Mutex<Vec<Arc<TiledData>>>>,
    disk: Option<Arc<DiskCache>>,
    file_stamp: String,
    /// A source held in memory: its own number and each full-resolution tile's revision (a
    /// tile read again only where it was painted, `memory_paint`).
    mem_tiles: Option<MemTiles>,
    pub log: Mutex<Vec<String>>,
    /// Frame of a sequence: its layers go through the shared RAM cache (`seq`).
    seq: AtomicBool,
    /// Replaced in the engine's sources (`Sources::replace`): a load still running stops and
    /// writes nothing more into the RAM / disk caches (its keys may no longer match the file).
    retired: AtomicBool,
    /// Non-EXR image: (space used, space detected from the ICC profile).
    pub image_space: Option<(image_io::InputSpace, image_io::InputSpace)>,
    /// EXR: its layers that are images, the ones a colour space converts, each with what the
    /// header of its part says of its colours (see `exr_space`).
    pub exr_colour: Vec<(String, Option<exr_space::ExrTag>)>,
    /// Camera RAW: what is needed to develop it (Raw node).
    pub raw: Option<Arc<raw::RawMeta>>,
    /// Bit depth of the data in the file, per layer ("half 16 bits", "8 bits"…);
    /// empty if unknown.
    pub layer_bits: Vec<String>,
    /// PSD / PSB: its layers and folders (top to bottom), for the Read's layer list.
    pub psd_layers: Option<Arc<Vec<psd::LayerInfo>>>,
    /// A multi-view EXR: the file's views (its default one first); empty for any other file.
    pub views: Vec<String>,
    /// The view of the file this source shows (one of `views`), its layers named as in a file
    /// without views; None for a file without views.
    pub view: Option<String>,
}

/// A PSD layer (or its mask) as a source cut to its rectangle (`Source::open_psd_layer`).
pub struct PsdLayerSource {
    pub source: Source,
    /// Left, top, right, bottom in document coordinates (may reach outside the document).
    pub rect: [i32; 4],
    /// A mask stored inverted (it was white outside its rectangle): invert it back where it is used.
    pub inverted: bool,
}

/// The name an image's tiles go by in the RAM cache: its path, plus the layers shown when a Read
/// recomposes a PSD (not the same pixels as the file's flattened image).
fn image_cache_path(path: &Path, vis: &psd::PsdView) -> String {
    let p = path.to_string_lossy().to_string();
    if vis.is_empty() {
        return p;
    }
    let v: Vec<String> = vis
        .shown
        .iter()
        .map(|(id, on)| format!("{id}{}", if *on { "+" } else { "-" }))
        .chain(vis.masks.iter().map(|(id, on)| format!("m{id}{}", if *on { "+" } else { "-" })))
        .chain(vis.solo.iter().map(|id| format!("alone{id}")))
        .chain(vis.solo_mask.iter().map(|id| format!("mask{id}")))
        .collect();
    format!("{p}?layers={}", v.join(","))
}

/// The tiles of a PSD with layers shown or hidden (`vis`), composed from its layers, and the
/// names of the layers left out because they do not read (`psd::compose_skipping`).
fn psd_tiles(path: &Path, vis: &psd::PsdView, space: image_io::InputSpace) -> anyhow::Result<(TiledData, Vec<String>)> {
    let b = image_io::read_retry(path)?;
    let (pixels, skipped) = psd::compose_skipping(&b, vis)?;
    let tiles = match pixels {
        psd::Pixels::Packed(p) => packed_tiles(&p, space),
        psd::Pixels::Float(d) => image_tiles(d, space),
    };
    Ok((tiles, skipped))
}

/// How the log of a PSD's source starts the line naming its layers left out (damaged).
const PSD_LEFT_OUT: &str = "damaged PSD layers left out: ";

/// Bit depth of the channels of an EXR layer as written in the file.
fn exr_bits(chans: &[&adam_core::ChannelDesc]) -> String {
    let name = |t: adam_core::SampleType| match t {
        adam_core::SampleType::Half => "half 16 bits",
        adam_core::SampleType::Float => "float 32 bits",
        adam_core::SampleType::UInt => "uint 32 bits",
    };
    let mut v: Vec<&str> = Vec::new();
    for c in chans {
        let n = name(c.sample_type);
        if !v.contains(&n) {
            v.push(n);
        }
    }
    v.join(" + ")
}

fn order_channels(short: &mut [String]) {
    let rank = |s: &str| match s {
        "R" | "r" | "red" | "x" | "X" | "u" => 0,
        "G" | "g" | "green" | "y" | "Y" | "v" => 1,
        "B" | "b" | "blue" | "z" | "Z" => 2,
        "A" | "a" | "alpha" | "w" => 3,
        _ => 4,
    };
    short.sort_by_key(|s| (rank(s), s.clone()));
}

/// Is `name` one of a Cryptomatte's layers (its preview layer `<name>` or a rank `<name>NN`)?
/// From the file's `cryptomatte/<key>/name` attributes first; without them, a name starting
/// with "crypto" (any case), or a rank of a family `<stem>00`, `<stem>01`… of four float
/// channels each, base layer or not (a render's `CryptoObject00…` with no `CryptoObject`).
pub fn is_crypto_layer(name: &str, layers: &[LayerDesc], crypto: &[CryptoManifest]) -> bool {
    let rank_of = |stem: &str| name.strip_prefix(stem).is_some_and(|r| r.len() == 2 && r.bytes().all(|b| b.is_ascii_digit()));
    if crypto.iter().any(|m| name == m.layer || rank_of(&m.layer)) {
        return true;
    }
    if name.to_ascii_lowercase().starts_with("crypto") {
        return true;
    }
    let rank = |l: &LayerDesc| l.float && l.channels.len() == 4;
    let is_family = |stem: &str| ["00", "01"].iter().all(|r| layers.iter().any(|l| l.name == format!("{stem}{r}") && rank(l)));
    match name.len().checked_sub(2).filter(|&k| name.is_char_boundary(k)).map(|k| name.split_at(k)) {
        Some((stem, r)) if !stem.is_empty() && r.bytes().all(|b| b.is_ascii_digit()) && is_family(stem) => true,
        // the preview layer of such a family
        _ => is_family(name),
    }
}

/// The Cryptomattes of every part of a file, each once, by layer name. In a multi-part render
/// each one's attributes are on its own parts (objects on `CryptoObject00…`, materials on
/// `CryptoMaterial00…`): only the first part that had any was read, so a second Cryptomatte had
/// no manifest and could not be picked.
fn manifests_of_parts<'a>(parts: impl Iterator<Item = &'a [(String, String)]>) -> Vec<CryptoManifest> {
    let mut out: Vec<CryptoManifest> = Vec::new();
    for attrs in parts {
        for m in parse_manifests(attrs) {
            if !out.iter().any(|c| c.layer == m.layer) {
                out.push(m);
            }
        }
    }
    out.sort_by(|a, b| a.layer.cmp(&b.layer));
    out
}

fn parse_manifests(attrs: &[(String, String)]) -> Vec<CryptoManifest> {
    let mut names: HashMap<String, String> = HashMap::new();
    let mut manifests: HashMap<String, String> = HashMap::new();
    for (k, v) in attrs {
        let Some(rest) = k.strip_prefix("cryptomatte/") else { continue };
        let Some((key, field)) = rest.split_once('/') else { continue };
        match field {
            "name" => {
                names.insert(key.to_string(), v.clone());
            }
            "manifest" => {
                manifests.insert(key.to_string(), v.clone());
            }
            _ => {}
        }
    }
    let mut out = Vec::new();
    for (key, layer) in names {
        let Some(text) = manifests.get(&key) else { continue };
        let Ok(map) = serde_json::from_str::<HashMap<String, String>>(text) else { continue };
        let mut entries: Vec<(String, u32)> =
            map.into_iter().filter_map(|(n, hex)| u32::from_str_radix(&hex, 16).ok().map(|id| (n, id))).collect();
        entries.sort();
        out.push(CryptoManifest { layer, entries });
    }
    out.sort_by(|a, b| a.layer.cmp(&b.layer));
    out
}

/// The parts of a file read at once (`Source::load_layers`): at most this many...
const PARTS_AT_ONCE: u64 = 3;
/// ... and this weight in memory while it lasts, some 32 bytes a pixel each.
const PARTS_WEIGHT: u64 = 3 << 30;

impl Source {
    /// Opens an EXR: one layer per part (lazy read per part). A multi-view EXR shows its default view.
    pub fn open_exr(path: &Path, disk: Option<Arc<DiskCache>>) -> anyhow::Result<Source> {
        Self::open_exr_view(path, disk, "")
    }

    /// Opens an EXR as `open_exr`; a multi-view EXR (stereo) shows view `want` (its default one
    /// when it has no such view): only that view's parts and channels, named as in a file
    /// without views (`right.diffuse.R` → layer `diffuse`).
    pub fn open_exr_view(path: &Path, disk: Option<Arc<DiskCache>>, want: &str) -> anyhow::Result<Source> {
        // sequence frame copied locally: headers read from the copy, cache keys unchanged
        let (info, len, mtime) = seq::read_frame(path, |p, stamp| -> anyhow::Result<_> {
            let info = adam_exr::info(p)?;
            let (len, mtime) = match stamp {
                Some(stamp) => stamp,
                None => {
                    let meta = std::fs::metadata(p)?;
                    (meta.len(), meta.modified().ok().and_then(|t| t.duration_since(std::time::UNIX_EPOCH).ok()).map(|d| d.as_secs()).unwrap_or(0))
                }
            };
            Ok((info, len, mtime))
        })?;
        let mut file_stamp = format!("{}|{}|{}", path.to_string_lossy(), len, mtime);
        // data placed in the display window: cache keys specific to files whose
        // bbox differs from the format (the others keep their keys)
        if info.parts.iter().any(|p| p.data_window != p.display_window) {
            file_stamp.push_str("|display");
        }
        // a multi-view file: one source per view, its own cache keys (a file without views keeps its keys)
        let file_views = views::exr_views(&info);
        let view = views::pick_view(&file_views, want).map(str::to_string);
        if let Some(v) = &view {
            file_stamp.push_str("|view=");
            file_stamp.push_str(v);
        }
        let mut layers = Vec::new();
        let mut layer_bits = Vec::new();
        let mut parts = Vec::new();
        let crypto = manifests_of_parts(info.parts.iter().map(|p| p.text_attributes.as_slice()));
        let (mut width, mut height) = (0u32, 0u32);
        for p in &info.parts {
            if p.deep || p.channels.is_empty() {
                continue;
            }
            // a multi-view file: the channels of the view shown, under the names they would have
            // in a file without views (`right.R` → `R`); the others are left out
            let renamed: Vec<adam_core::ChannelDesc>;
            let file_name: HashMap<String, String>;
            let p_channels: &[adam_core::ChannelDesc] = match &view {
                Some(v) => {
                    let names: Vec<String> = p.channels.iter().map(|c| c.name.clone()).collect();
                    let kept = views::view_channels(p.view.as_deref(), &names, &file_views, v);
                    renamed = kept.iter().filter_map(|(shown, file)| p.channels.iter().find(|c| c.name == *file).map(|c| adam_core::ChannelDesc { name: shown.clone(), sample_type: c.sample_type })).collect();
                    file_name = kept.into_iter().collect();
                    &renamed
                }
                None => {
                    file_name = HashMap::new();
                    &p.channels
                }
            };
            if p_channels.is_empty() {
                continue;
            }
            // Channels are grouped into layers by prefix (`diffuse_direct.R` → layer
            // `diffuse_direct`): works for a multi-part EXR (one layer per part, Karma render)
            // as well as a single-part EXR containing all the layers.
            // (prefix, channels, layer name when it is not the prefix)
            let mut groups: Vec<(Option<String>, Vec<&adam_core::ChannelDesc>, Option<String>)> = Vec::new();
            for c in p_channels {
                let pre = c.name.rsplit_once('.').map(|(a, _)| a.to_string());
                match groups.iter_mut().find(|(g, _, _)| *g == pre) {
                    Some((_, v, _)) => v.push(c),
                    None => groups.push((pre, vec![c], None)),
                }
            }
            // R, G, B at the root with other channels (Z…): those are layers of their own, as in
            // the usual EXR layout (Z → `depth`); before, a Z sorted with the blue took the alpha's place
            if let Some(gi) = groups.iter().position(|(g, _, _)| g.is_none()) {
                let is_rgba = |c: &&adam_core::ChannelDesc| matches!(c.name.as_str(), "R" | "G" | "B" | "A");
                let root = &groups[gi].1;
                if ["R", "G", "B"].iter().all(|n| root.iter().any(|c| c.name == *n)) && !root.iter().all(is_rgba) {
                    let (keep, rest): (Vec<_>, Vec<_>) = root.iter().copied().partition(is_rgba);
                    groups[gi].1 = keep;
                    for c in rest {
                        let layer = if c.name == "Z" { "depth".to_string() } else { c.name.clone() };
                        groups.push((None, vec![c], Some(layer)));
                    }
                }
            }
            for (pre, chans, layer_name) in groups {
                let short_of = |c: &adam_core::ChannelDesc| c.name.rsplit_once('.').map(|(_, b)| b.to_string()).unwrap_or(c.name.clone());
                let mut short: Vec<String> = chans.iter().map(|c| short_of(c)).collect();
                order_channels(&mut short);
                let is_rgb = pre.is_none() && layer_name.is_none() && short.iter().take(3).map(String::as_str).eq(["R", "G", "B"]);
                let name = match (&pre, &layer_name) {
                    (_, Some(x)) => x.clone(),
                    (Some(x), None) => x.clone(),
                    // the first part's R G B without a prefix is the image; another part's (a multi-part file
                    // whose parts are named, channels not prefixed) is its part's: it was dropped as a second image
                    (None, None) if is_rgb && !layers.iter().any(|l: &LayerDesc| l.name == RGBA) => RGBA.to_string(),
                    (None, None) => p.name.clone().unwrap_or_else(|| format!("part{}", p.index)),
                };
                if layers.iter().any(|l: &LayerDesc| l.name == name) {
                    continue; // same layer in another part: keep the first one
                }
                // channel names in the file, in the layer's order
                let in_file = |c: &adam_core::ChannelDesc| file_name.get(&c.name).cloned().unwrap_or_else(|| c.name.clone());
                let full_ordered: Vec<String> = short.iter().map(|s| chans.iter().find(|c| short_of(c) == *s).map_or_else(|| s.clone(), |c| in_file(c))).take(4).collect();
                // the image (rgba) is always stored as half like the other images; only
                // float data (Cryptomatte, P, depth...) stays exact float
                let float = !is_rgb && chans.iter().any(|c| c.sample_type != adam_core::SampleType::Half);
                layers.push(LayerDesc { name, channels: short.into_iter().take(4).collect(), float });
                layer_bits.push(exr_bits(&chans));
                parts.push((p.index, full_ordered));
            }
            // the image format is the display window (the data is placed in it)
            width = width.max(p.display_window.width() as u32);
            height = height.max(p.display_window.height() as u32);
        }
        if let Some(i) = layers.iter().position(|l| l.name == RGBA) {
            layers.swap(0, i);
            layer_bits.swap(0, i);
            parts.swap(0, i);
            // rgba written as float in the file: also readable as exact float (STMap, data),
            // decoded only on demand
            if layer_bits[0].starts_with("float") || layer_bits[0].starts_with("uint") {
                let d = LayerDesc { name: RGBA_F32.into(), channels: layers[0].channels.clone(), float: true };
                layers.push(d);
                layer_bits.push(layer_bits[0].clone());
                parts.push(parts[0].clone());
            }
        }
        let n = layers.len();
        let tags = exr_space::ExrTag::of_parts(&info.parts);
        let layer_tags: Vec<_> = parts.iter().map(|(p, _)| tags.get(*p).cloned().flatten()).collect();
        let exr_colour = exr_space::colour_layers(&layers, &crypto, &layer_tags);
        Ok(Source {
            name: path.to_string_lossy().into_owned(),
            width,
            height,
            layers,
            crypto,
            kind: SourceKind::Exr { path: path.to_path_buf(), parts },
            cache: (0..n).map(|_| Slot::default()).collect(),
            proxy: (0..n).map(|_| Slot::default()).collect(),
            pyr: (0..n).map(|_| Mutex::new(Vec::new())).collect(),
            disk,
            file_stamp,
            mem_tiles: None,
            log: Mutex::new(Vec::new()),
            seq: AtomicBool::new(false),
            retired: AtomicBool::new(false),
            image_space: None,
            exr_colour,
            raw: None,
            layer_bits,
            psd_layers: None,
            views: file_views,
            view,
        })
    }

    /// PNG / JPEG / TIFF / PSD image; `over`: forced color space (else from the ICC profile).
    pub fn open_image(path: &Path, over: Option<image_io::InputSpace>) -> anyhow::Result<Source> {
        Self::open_image_layers(path, over, &psd::PsdView::default())
    }

    /// `open_image`, with a PSD's layers shown or hidden: `vis` ((layer id, shown), the others as
    /// in the file; empty: the file's flattened image). A recomposed PSD is opened from its header
    /// and composed on first need, outside the UI thread.
    pub fn open_image_layers(path: &Path, over: Option<image_io::InputSpace>, vis: &psd::PsdView) -> anyhow::Result<Source> {
        let bits = image_io::file_bits(path).unwrap_or_default();
        let psd_layers = if image_io::is_psd(path) {
            match psd::layers_of_file(path) {
                Ok(l) => Some(Arc::new(l)),
                Err(e) => {
                    eprintln!("{}: layers not read: {e}", path.display());
                    None
                }
            }
        } else {
            None
        };
        // a sequence frame the prefetch already decoded, as tiles in the RAM cache: not read again
        // (unless the Read forces another colour space than the file's)
        let ps = path.to_string_lossy();
        let ahead = seq::image_meta(path).filter(|_| vis.is_empty()).and_then(|(detected, w, h)| {
            let space = over.unwrap_or(detected);
            let full = seq::ram_get(&seq::image_key(&ps, space, 0));
            (full.is_some() || seq::ram_get(&seq::image_key(&ps, space, 1)).is_some()).then_some((w, h, space, detected, full))
        });
        // colour space forced by the Read: nothing to detect, the header gives the size and the
        // pixels are decoded on first need (a scene with big backplates opens without decoding them)
        // (also a TIFF or a tagged PNG whose space the header gives us)
        let lazy = if ahead.is_none() {
            image_io::header_info(path).and_then(|(w, h, det)| {
                let space = over.or(det)?;
                Some((w, h, space, det.unwrap_or(space), None))
            })
        } else {
            None
        };
        let (w, h, space, detected, data) = match ahead.or(lazy) {
            Some(a) => a,
            None if !vis.is_empty() => anyhow::bail!("{}: unreadable header", path.display()),
            None => match image_io::decode_packed(path)? {
                // PNG: straight from the file's bytes
                Some(p) => {
                    let detected = p.space();
                    let space = over.unwrap_or(detected);
                    (p.width, p.height, space, detected, Some(Arc::new(packed_tiles(&p, space))))
                }
                None => {
                    let d = image_io::decode(path)?;
                    let detected = image_io::detect_space(&d);
                    let space = over.unwrap_or(detected);
                    let (w, h) = (d.width, d.height);
                    (w, h, space, detected, Some(Arc::new(image_tiles(d, space))))
                }
            },
        };
        Self::image_source(path, w, h, space, detected, data, vis, bits, psd_layers)
    }

    /// One layer of a PSD / PSB alone, or its mask (`vis`: `PsdView::alone` / `mask_alone`), cut to its
    /// rectangle and composed now on the calling thread from the file's bytes `b`: an import of every
    /// layer reads the file once. Fails for a layer without pixels (an empty mask: `psd::NoPixels`, with what
    /// the mask is worth everywhere).
    pub fn open_psd_layer(path: &Path, b: &[u8], over: Option<image_io::InputSpace>, vis: &psd::PsdView) -> anyhow::Result<PsdLayerSource> {
        let (id, mask) = match (vis.solo, vis.solo_mask) {
            (Some(id), _) => (id, false),
            (_, Some(id)) => (id, true),
            _ => anyhow::bail!("open_psd_layer: no layer chosen"),
        };
        let (mut pixels, rect, outside) = psd::layer_alone(b, id, mask)?;
        if rect[2] <= rect[0] || rect[3] <= rect[1] {
            // (its own error: not a file that could not be read)
            return Err(psd::NoPixels { id, outside }.into());
        }
        // a mask white outside its rectangle is stored inverted (black outside, as a canvas pads it):
        // whoever uses it inverts it back
        let inverted = mask && outside >= 0.5;
        if inverted {
            match &mut pixels {
                psd::Pixels::Packed(p) if p.sixteen => {
                    for v in p.buf.chunks_exact_mut(2) {
                        let x = 65535 - u16::from_be_bytes([v[0], v[1]]);
                        v.copy_from_slice(&x.to_be_bytes());
                    }
                }
                psd::Pixels::Packed(p) => p.buf.iter_mut().for_each(|v| *v = 255 - *v),
                psd::Pixels::Float(d) => d.rgba.iter_mut().for_each(|v| *v = 1.0 - *v),
            }
        }
        let (w, h, space, detected, data) = match pixels {
            psd::Pixels::Packed(p) => {
                let detected = p.space();
                let space = over.unwrap_or(detected);
                (p.width, p.height, space, detected, Arc::new(packed_tiles(&p, space)))
            }
            psd::Pixels::Float(d) => {
                let detected = image_io::detect_space(&d);
                let space = over.unwrap_or(detected);
                let (w, h) = (d.width, d.height);
                (w, h, space, detected, Arc::new(image_tiles(d, space)))
            }
        };
        let bits = psd::header(b).map(|h| psd::bits_label(&h)).unwrap_or_default();
        let psd_layers = psd::layers(b).ok().map(Arc::new);
        let source = Self::image_source(path, w, h, space, detected, Some(data), vis, bits, psd_layers)?;
        Ok(PsdLayerSource { source, rect, inverted })
    }

    /// An image source of `w` × `h` read in `space`; `data`: its full-resolution tiles if at hand, else
    /// read on first need (zoom 100 %).
    #[allow(clippy::too_many_arguments)]
    fn image_source(
        path: &Path,
        w: u32,
        h: u32,
        space: image_io::InputSpace,
        detected: image_io::InputSpace,
        data: Option<Arc<TiledData>>,
        vis: &psd::PsdView,
        bits: String,
        psd_layers: Option<Arc<Vec<psd::LayerInfo>>>,
    ) -> anyhow::Result<Source> {
        let meta = std::fs::metadata(path)?;
        let mtime = meta.modified().ok().and_then(|t| t.duration_since(std::time::UNIX_EPOCH).ok()).map(|d| d.as_secs()).unwrap_or(0);
        let cache = Slot::with(data);
        Ok(Source {
            name: path.to_string_lossy().to_string(),
            width: w,
            height: h,
            layers: vec![LayerDesc { name: RGBA.into(), channels: vec!["R".into(), "G".into(), "B".into(), "A".into()], float: false }],
            crypto: Vec::new(),
            kind: SourceKind::Image { path: path.to_path_buf(), space, vis: vis.clone() },
            cache: vec![cache],
            proxy: vec![Slot::default()],
            pyr: vec![Mutex::new(Vec::new())],
            disk: None,
            file_stamp: format!("{}|{}|{}|{:?}{}", path.to_string_lossy(), meta.len(), mtime, space, if vis.is_empty() { String::new() } else { format!("|{vis:?}") }),
            mem_tiles: None,
            log: Mutex::new(Vec::new()),
            seq: AtomicBool::new(false),
            retired: AtomicBool::new(false),
            image_space: Some((space, detected)),
            exr_colour: Vec::new(),
            raw: None,
            layer_bits: vec![bits],
            psd_layers,
            views: Vec::new(),
            view: None,
        })
    }

    /// Frame `frame` (1..) of a video; `over`: forced color space (else Rec.709 video).
    /// Only the header is read here: the frame is decoded on first request.
    pub fn open_video(path: &Path, frame: i32, over: Option<image_io::InputSpace>) -> anyhow::Result<Source> {
        let (_, frames, _, width, height) = clip_summary(&path.to_string_lossy())?;
        // a format plugin's clip: always ACEScg (developed on the way in), no space choice
        let braw = is_kit(path);
        let detected = if braw { image_io::InputSpace::AcesCg } else { image_io::InputSpace::Rec709Video };
        let space = if braw { detected } else { over.unwrap_or(detected) };
        let frame = frame.clamp(1, frames);
        let meta = std::fs::metadata(path)?;
        let mtime = meta.modified().ok().and_then(|t| t.duration_since(std::time::UNIX_EPOCH).ok()).map(|d| d.as_secs()).unwrap_or(0);
        Ok(Source {
            name: video_frame_name(&path.to_string_lossy(), frame),
            width,
            height,
            layers: vec![LayerDesc { name: RGBA.into(), channels: vec!["R".into(), "G".into(), "B".into(), "A".into()], float: false }],
            crypto: Vec::new(),
            kind: SourceKind::Video { path: path.to_path_buf(), frame, space },
            cache: vec![Slot::default()],
            proxy: vec![Slot::default()],
            pyr: vec![Mutex::new(Vec::new())],
            disk: None,
            file_stamp: format!("{}|{}|{}|{}|{:?}", path.to_string_lossy(), meta.len(), mtime, frame, space),
            mem_tiles: None,
            log: Mutex::new(Vec::new()),
            seq: AtomicBool::new(false),
            retired: AtomicBool::new(false),
            image_space: if braw { None } else { Some((space, detected)) },
            exr_colour: Vec::new(),
            raw: None,
            // video: bit depth from the clip information (read once, not on every frame)
            layer_bits: vec![String::new()],
            psd_layers: None,
            views: Vec::new(),
            view: None,
        })
    }

    /// Camera RAW: a float rgba layer of half-resolution (R, G1, G2, B) quads (full resolution, one
    /// per pixel, for a linear DNG or an X-Trans sensor).
    pub fn open_raw(path: &Path) -> anyhow::Result<Source> {
        let (meta, quads) = raw::read_raw(path)?;
        let (qw, qh) = meta.quad_size();
        let data = raw_tiles(qw, qh, &quads);
        let fm = std::fs::metadata(path)?;
        let mtime = fm.modified().ok().and_then(|t| t.duration_since(std::time::UNIX_EPOCH).ok()).map(|d| d.as_secs()).unwrap_or(0);
        let cache = Slot::with(Some(Arc::new(data)));
        Ok(Source {
            name: path.to_string_lossy().to_string(),
            width: qw,
            height: qh,
            layers: vec![LayerDesc { name: RGBA.into(), channels: vec!["R".into(), "G".into(), "B".into(), "A".into()], float: true }],
            crypto: Vec::new(),
            kind: SourceKind::Raw { path: path.to_path_buf() },
            cache: vec![cache],
            proxy: vec![Slot::default()],
            pyr: vec![Mutex::new(Vec::new())],
            disk: None,
            file_stamp: format!("{}|{}|{}|raw", path.to_string_lossy(), fm.len(), mtime),
            mem_tiles: None,
            log: Mutex::new(Vec::new()),
            seq: AtomicBool::new(false),
            retired: AtomicBool::new(false),
            image_space: None,
            exr_colour: Vec::new(),
            layer_bits: vec![if meta.bits > 0 { format!("{} bits (sensor)", meta.bits) } else { String::new() }],
            psd_layers: None,
            views: Vec::new(),
            view: None,
            raw: Some(Arc::new(meta)),
        })
    }

    /// Stand-in for a missing file: transparent black, named after the expected file.
    pub fn missing(name: &str) -> Source {
        let mut s = Source::synthetic(256, 256);
        s.name = name.to_string();
        s.layers.truncate(1);
        s.cache.truncate(1);
        s.proxy.truncate(1);
        s.pyr.truncate(1);
        s.layer_bits = vec![String::new()];
        s.kind = SourceKind::Missing;
        s
    }

    /// An image given by the application, held in memory (a painted layer): one rgba layer,
    /// `data` its pixels (scene linear, premultiplied as every layer), `stamp` its revision (a
    /// new one for new pixels: the nodes reading it are computed again). Never freed.
    pub fn from_memory(name: &str, width: u32, height: u32, data: Arc<TiledData>, stamp: &str) -> Source {
        let float = data.is_float();
        let mut s = Source::synthetic(width, height);
        s.name = name.to_string();
        s.layers = vec![LayerDesc { name: RGBA.into(), channels: vec!["R".into(), "G".into(), "B".into(), "A".into()], float }];
        s.cache = vec![Slot::with(Some(data))];
        s.proxy = vec![Slot::default()];
        s.pyr = vec![Mutex::new(Vec::new())];
        s.layer_bits = vec![if float { "float 32 bits" } else { "half 16 bits" }.into()];
        s.file_stamp = stamp.to_string();
        s.kind = SourceKind::Memory;
        let (tiles_x, tiles_y) = tile_grid(width, height);
        s.mem_tiles = Some(MemTiles { id: mem_next(), tiles_x, tiles_y, rev: vec![0; (tiles_x * tiles_y) as usize] });
        s
    }

    /// For a source held in memory: a number for tile `t` of level `level` that changes when
    /// any of its pixels was painted (its own number, the latest revision under it). None for
    /// any other source.
    pub fn memory_tile_key(&self, level: u32, t: TileCoord) -> Option<u64> {
        let m = self.mem_tiles.as_ref()?;
        let k = 1u32 << level.min(20);
        let mut r = 0u64;
        for y in (t.ty * k)..((t.ty + 1) * k).min(m.tiles_y) {
            for x in (t.tx * k)..((t.tx + 1) * k).min(m.tiles_x) {
                r = r.max(m.rev[(y * m.tiles_x + x) as usize]);
            }
        }
        Some(m.id.wrapping_mul(0x9E37_79B9_7F4A_7C15) ^ r.wrapping_mul(0xC2B2_AE3D_27D4_EB4F))
    }

    /// A copy of a source held in memory, its pyramid with it, as a new revision `stamp` (the
    /// pixels painted next go to the copy, the original stays as it was: Undo).
    pub fn memory_copy(&self, name: &str, stamp: &str) -> Option<Source> {
        let d = self.memory_data()?;
        let s = Source::from_memory(name, self.width, self.height, d, stamp);
        *s.pyr[0].lock().unwrap_or_else(|e| e.into_inner()) = self.pyr[0].lock().unwrap_or_else(|e| e.into_inner()).clone();
        Some(s)
    }

    fn memory_paint(&mut self, tiles: &[(u32, u32)], mut paint: impl FnMut(u32, u32, &mut [u32])) {
        if tiles.is_empty() {
            return;
        }
        let slot = &self.cache[0];
        let mut g = slot.data.write().unwrap_or_else(|e| e.into_inner());
        let Some(full) = g.as_mut() else { return };
        let d = Arc::make_mut(full);
        let wpt = d.words_per_tile;
        for &(tx, ty) in tiles {
            if tx < d.tiles_x && ty < d.tiles_y {
                let k = (ty * d.tiles_x + tx) as usize * wpt;
                paint(tx, ty, &mut d.data[k..k + wpt]);
            }
        }
        // the pyramid under them: each level's tiles from the level below
        let full = full.clone();
        drop(g);
        if let Some(p) = self.pyr.first() {
            let mut levels = p.lock().unwrap_or_else(|e| e.into_inner());
            let mut below: Arc<TiledData> = full;
            let (mut w, mut h) = (self.width, self.height);
            let mut at: Vec<(u32, u32)> = tiles.to_vec();
            for l in levels.iter_mut() {
                at = at.iter().map(|&(x, y)| (x / 2, y / 2)).collect();
                at.sort_unstable();
                at.dedup();
                {
                    let ld = Arc::make_mut(l);
                    let idx: Vec<usize> =
                        at.iter().filter(|&&(x, y)| x < ld.tiles_x && y < ld.tiles_y).map(|&(x, y)| (y * ld.tiles_x + x) as usize).collect();
                    below.half_res_into(w, h, ld, &idx);
                }
                below = l.clone();
                (w, h) = level_size(w, h, 1);
            }
        }
        if let Some(m) = self.mem_tiles.as_mut() {
            let r = mem_next();
            for &(tx, ty) in tiles {
                if tx < m.tiles_x && ty < m.tiles_y {
                    m.rev[(ty * m.tiles_x + tx) as usize] = r;
                }
            }
        }
    }

    /// For a source held in memory: a number that changes when any of its pixels was painted.
    pub fn memory_key(&self) -> Option<u64> {
        let m = self.mem_tiles.as_ref()?;
        let r = m.rev.iter().copied().max().unwrap_or(0);
        Some(m.id.wrapping_mul(0x9E37_79B9_7F4A_7C15) ^ r.wrapping_mul(0xC2B2_AE3D_27D4_EB4F))
    }

    /// Held in memory (`from_memory`)?
    pub fn is_memory(&self) -> bool {
        matches!(self.kind, SourceKind::Memory)
    }

    /// The pixels of a source held in memory (`from_memory`).
    pub fn memory_data(&self) -> Option<Arc<TiledData>> {
        if self.is_memory() {
            self.cache.first().and_then(Slot::get)
        } else {
            None
        }
    }

    /// Stand-in for a missing or unreadable file (`missing`)?
    pub fn is_missing(&self) -> bool {
        matches!(self.kind, SourceKind::Missing)
    }

    /// Procedural test image (gradients, checkerboard, rings, HDR dot) + a float P layer.
    pub fn synthetic(w: u32, h: u32) -> Source {
        Source {
            name: format!("synthetic_{w}x{h}"),
            width: w,
            height: h,
            layers: vec![
                LayerDesc { name: RGBA.into(), channels: vec!["R".into(), "G".into(), "B".into(), "A".into()], float: false },
                LayerDesc { name: "P".into(), channels: vec!["x".into(), "y".into(), "z".into()], float: true },
            ],
            crypto: Vec::new(),
            kind: SourceKind::Synthetic,
            cache: (0..2).map(|_| Slot::default()).collect(),
            proxy: (0..2).map(|_| Slot::default()).collect(),
            pyr: (0..2).map(|_| Mutex::new(Vec::new())).collect(),
            disk: None,
            file_stamp: String::new(),
            mem_tiles: None,
            log: Mutex::new(Vec::new()),
            seq: AtomicBool::new(false),
            retired: AtomicBool::new(false),
            image_space: None,
            exr_colour: Vec::new(),
            raw: None,
            layer_bits: vec!["half 16 bits".into(), "float 32 bits".into()],
            psd_layers: None,
            views: Vec::new(),
            view: None,
        }
    }

    pub fn layer_index(&self, name: &str) -> Option<usize> {
        self.layers.iter().position(|l| l.name == name)
    }

    /// Frame of a sequence (its layers go through the shared RAM cache)?
    pub fn is_seq(&self) -> bool {
        self.seq.load(std::sync::atomic::Ordering::Relaxed)
    }

    /// Fingerprint of the file as read (modification time, size), empty when unknown.
    pub fn file_stamp(&self) -> &str {
        &self.file_stamp
    }

    /// Is the file still the one this source was opened from (same size and date as in its
    /// stamp `path|size|date…`)? A source without a stamp (synthetic) or whose file cannot be
    /// looked at counts as unchanged.
    pub fn file_unchanged(&self) -> bool {
        let parts: Vec<&str> = self.file_stamp.split('|').collect();
        if parts.len() < 3 {
            return true;
        }
        let (len, mtime) = (parts[1].parse::<u64>().unwrap_or(0), parts[2].parse::<u64>().unwrap_or(0));
        match std::fs::metadata(&self.name) {
            Ok(m) => {
                let mt = m.modified().ok().and_then(|t| t.duration_since(std::time::UNIX_EPOCH).ok()).map(|d| d.as_secs()).unwrap_or(0);
                m.len() == len && mt == mtime
            }
            Err(_) => true,
        }
    }

    pub fn set_seq(&self, on: bool) {
        self.seq.store(on, std::sync::atomic::Ordering::Relaxed);
    }

    /// No longer in the engine's sources (replaced): loads stop and fill no shared cache.
    pub fn is_retired(&self) -> bool {
        self.retired.load(std::sync::atomic::Ordering::Acquire)
    }

    fn retire(&self) {
        self.retired.store(true, std::sync::atomic::Ordering::Release);
    }

    /// Frees the decoded layers (they stay in the RAM / disk cache for a quick return).
    pub fn unload(&self) {
        if self.is_memory() {
            return;
        }
        for c in self.cache.iter().chain(self.proxy.iter()) {
            c.clear();
        }
        for p in &self.pyr {
            p.lock().unwrap_or_else(|e| e.into_inner()).clear();
        }
    }

    /// RAM held by layer `i`: (full resolution, reduced levels), in bytes.
    /// Counts only what this source alone holds (the sequence cache counts the rest).
    pub fn layer_bytes(&self, i: usize) -> (u64, u64) {
        let own = |d: &Arc<TiledData>| if Arc::strong_count(d) == 1 { (d.data.len() * 4) as u64 } else { 0 };
        // looked at in place: a clone would count as another holder
        let full = self.cache.get(i).and_then(|c| c.data.read().unwrap_or_else(|e| e.into_inner()).as_ref().map(own)).unwrap_or(0);
        let mut reduced = self.proxy.get(i).and_then(|c| c.data.read().unwrap_or_else(|e| e.into_inner()).as_ref().map(own)).unwrap_or(0);
        if let Some(p) = self.pyr.get(i).and_then(|p| p.lock().ok()) {
            reduced += p.iter().map(own).sum::<u64>();
        }
        (full, reduced)
    }

    /// Frees the full resolution (`full`) or the reduced levels of layer `i`; reloaded when
    /// needed (disk cache, else the file). Returns the bytes given back to the system.
    pub fn unload_layer(&self, i: usize, full: bool) -> u64 {
        if self.is_memory() {
            return 0;
        }
        let (f, r) = self.layer_bytes(i);
        if full {
            if let Some(c) = self.cache.get(i) {
                c.clear();
            }
            f
        } else {
            if let Some(c) = self.proxy.get(i) {
                c.clear();
            }
            if let Some(p) = self.pyr.get(i) {
                p.lock().unwrap_or_else(|e| e.into_inner()).clear();
            }
            r
        }
    }

    /// Fills the pyramid `levels` (levels 1, 2, …; level 1 already present) up to
    /// level `level`.
    fn extend_pyramid(&self, levels: &mut Vec<Arc<TiledData>>, level: u32) {
        while !levels.is_empty() && (levels.len() as u32) < level {
            let lvl = levels.len() as u32;
            let (w, h) = level_size(self.width, self.height, lvl);
            let next = Arc::new(levels[lvl as usize - 1].half_res(w, h));
            levels.push(next);
        }
    }

    /// On open: full pyramids of the already decoded layers, all in parallel (otherwise the
    /// first display builds them one by one). Identical to the ones built on first need.
    pub fn build_pyramids(&self, idxs: &[usize]) {
        use rayon::prelude::*;
        if self.is_seq() || self.is_retired() {
            return;
        }
        let max = level_count(self.width, self.height).saturating_sub(1);
        idxs.par_iter().for_each(|&li| {
            if li >= self.pyr.len() || !self.is_loaded(li) {
                return;
            }
            let Ok(mut levels) = self.pyr[li].lock() else { return };
            if levels.is_empty() {
                let base = self.layer(li);
                levels.push(Arc::new(base.half_res(self.width, self.height)));
            }
            self.extend_pyramid(&mut levels, max);
        });
    }

    /// RAM sequence-cache key for level `level` (≥ 2) of the pyramid of layer `i`.
    pub fn pyr_key(&self, i: usize, level: u32) -> Option<String> {
        if let SourceKind::Image { path, space, vis } = &self.kind {
            return (i == 0).then(|| seq::image_key(&image_cache_path(path, vis), *space, level));
        }
        self.disk_key(i).map(|k| format!("{k}-p2-l{level}"))
    }

    /// Background threads: levels 2, 3, … of the layer pyramids, from their proxies, put in the
    /// RAM sequence cache (the display reuses them without computing: Flare veil, Glow,
    /// thumbnails, zoomed-out viewer). Call after `load_proxies`.
    pub fn cache_pyramid(&self, idxs: &[usize]) {
        let max = level_count(self.width, self.height).saturating_sub(1);
        for &i in idxs {
            let Some(mut cur) = self.proxy(i) else { continue };
            for lvl in 2..=max {
                let Some(key) = self.pyr_key(i, lvl) else { break };
                let next = match seq::ram_get(&key) {
                    Some(d) => d,
                    None => {
                        let (w, h) = level_size(self.width, self.height, lvl - 1);
                        let d = Arc::new(cur.half_res(w, h));
                        seq::ram_put(key, d.clone(), &self.name, 1);
                        d
                    }
                };
                cur = next;
            }
        }
    }

    pub fn proxy(&self, i: usize) -> Option<Arc<TiledData>> {
        self.proxy.get(i).and_then(|p| p.get())
    }

    /// Proxies (half resolution) of several layers: RAM cache, else disk cache, else one
    /// pass over the file (local copy) that keeps only level 1.
    pub fn load_proxies(&self, idxs: &[usize]) {
        // PNG / JPEG / TIFF frame: the proxy the prefetch prepared, else half of the full image
        if let SourceKind::Image { path, space, vis } = &self.kind {
            if idxs.contains(&0) && self.proxy.first().is_some_and(|p| !p.is_set()) {
                let p = image_cache_path(path, vis);
                let k = seq::image_key(&p, *space, 1);
                let d = match seq::ram_get(&k) {
                    Some(d) => d,
                    None => {
                        let d = Arc::new(self.layer(0).half_res(self.width, self.height));
                        if self.is_seq() {
                            seq::ram_put(k, d.clone(), &p, 1);
                        }
                        d
                    }
                };
                self.proxy[0].set(d);
            }
            return;
        }
        // video (FFmpeg): level 1 directly from the decoded frame
        if let SourceKind::Video { path, frame, space } = &self.kind {
            if !is_kit(path) && idxs.contains(&0) && self.proxy.first().is_some_and(|p| !p.is_set()) {
                let k = video_prefetch::key(&path.to_string_lossy(), *frame, *space, 1);
                if let Some(d) = seq::ram_get(&k) {
                    self.proxy[0].set(d);
                    return;
                }
                let t0 = std::time::Instant::now();
                match adam_video::read_frame_raw(path, *frame) {
                    Ok(f) => {
                        let t_dec = t0.elapsed();
                        let d = Arc::new(video_tiles_half(&f, *space));
                        seq::ram_put(k, d.clone(), &path.to_string_lossy(), 1);
                        self.proxy[0].set(d);
                        self.note(format!("video, frame {frame} at half resolution: decoding {:.0} ms, conversion {:.0} ms", t_dec.as_secs_f64() * 1e3, (t0.elapsed() - t_dec).as_secs_f64() * 1e3));
                    }
                    Err(e) => self.warn(format!("cannot read the video: {e}")),
                }
            }
            return;
        }
        let SourceKind::Exr { path, parts } = &self.kind else { return };
        let key = |i: usize| self.disk_key(i).map(|k| format!("{k}-p2"));
        let mut todo: Vec<usize> = Vec::new();
        let prof = std::env::var_os("ADAM_PROF").is_some();
        let (mut t_key, mut t_ram, mut n_ram) = (0f64, 0f64, 0);
        for &i in idxs {
            if i >= self.layers.len() || self.proxy[i].is_set() {
                continue;
            }
            let t = std::time::Instant::now();
            let k = key(i);
            t_key += t.elapsed().as_secs_f64();
            let t = std::time::Instant::now();
            let got = k.and_then(|k| seq::ram_get(&k));
            t_ram += t.elapsed().as_secs_f64();
            if let Some(d) = got {
                n_ram += 1;
                self.proxy[i].set(d);
                continue;
            }
            if let (Some(disk), Some(k)) = (&self.disk, key(i)) {
                if let Some(d) = disk.read(&k) {
                    let d = Arc::new(d);
                    seq::ram_put(k, d.clone(), &self.name, 1);
                    self.proxy[i].set(d);
                    continue;
                }
            }
            todo.push(i);
        }
        if prof {
            eprintln!("proxies {}: keys {:.1} ms, RAM {:.1} ms ({} found), to decode {}", self.name, t_key * 1e3, t_ram * 1e3, n_ram, todo.len());
        }
        let mut by_part: Vec<(usize, Vec<usize>)> = Vec::new();
        for i in todo {
            let part = parts[i].0;
            match by_part.iter_mut().find(|(p, _)| *p == part) {
                Some((_, v)) => v.push(i),
                None => by_part.push((part, vec![i])),
            }
        }
        for (part, layer_ids) in by_part {
            let t0 = std::time::Instant::now();
            let names: Vec<&str> = layer_ids.iter().flat_map(|&i| parts[i].1.iter().map(String::as_str)).collect();
            let (planes, _) = match seq::read_frame(path, |p, _| adam_exr::read_part_channels(p, part, &names)) {
                Ok(v) => v,
                Err(e) => {
                    self.warn(format!("cannot read the EXR: {e}"));
                    continue;
                }
            };
            let t_read = t0.elapsed();
            let mut k = 0;
            for &i in &layer_ids {
                let n = parts[i].1.len();
                let refs: Vec<&PlaneF32> = planes[k..k + n].iter().collect();
                k += n;
                let alpha = if self.layers[i].name == RGBA || self.layers[i].name == RGBA_F32 { 1.0 } else { 0.0 };
                let data = Arc::new(TiledData::from_planes_half_res(self.width, self.height, &refs, self.layers[i].float, alpha));
                if let Some(kk) = key(i) {
                    seq::ram_put(kk.clone(), data.clone(), &self.name, 1);
                    if let Some(disk) = &self.disk {
                        disk.write_async(kk, data.clone());
                    }
                }
                self.proxy[i].set(data);
            }
            // the timing goes to the session log; the status line only hears of a slow pass
            let secs = t0.elapsed().as_secs_f64();
            adam_core::session_log::line("read", &format!("{} proxies in one pass: {secs:.1} s (reading {:.1} s)", layer_ids.len(), t_read.as_secs_f64()));
            if secs >= 1.0 {
                self.note(format!("{} proxies built in {:.1} s", layer_ids.len(), secs));
            }
        }
        let loaded = (0..self.layers.len()).filter(|&i| self.proxy[i].is_set()).map(|i| self.layers[i].name.clone());
        seq::mark_ready(&self.name, 1, loaded.collect::<Vec<_>>(), self.layers.iter().map(|l| l.name.clone()));
    }

    pub fn is_loaded(&self, i: usize) -> bool {
        self.cache[i].is_set()
    }

    fn disk_key(&self, i: usize) -> Option<String> {
        let SourceKind::Exr { parts, .. } = &self.kind else { return None };
        let mut h = blake3::Hasher::new();
        h.update(b"adam-layer-v3");
        h.update(self.file_stamp.as_bytes());
        h.update(&(parts[i].0 as u64).to_le_bytes());
        for c in &parts[i].1 {
            h.update(c.as_bytes());
        }
        h.update(&[self.layers[i].float as u8]);
        Some(h.finalize().to_hex()[..32].to_string())
    }

    /// Loads several layers in as few passes over the file as possible: those of the same
    /// part are decoded together (a single-part EXR holds all the layers
    /// in one part: one layer at a time would force decompressing everything each time).
    pub fn load_layers(&self, idxs: &[usize]) {
        self.load_layers_with(idxs, &|_| {})
    }

    /// `load_layers`, telling `progress` how far the decoding is (0..1).
    pub fn load_layers_with(&self, idxs: &[usize], progress: &(dyn Fn(f32) + Sync)) {
        // replaced while this load was queued: nothing more to do for it
        if self.is_retired() {
            return;
        }
        if let SourceKind::Image { .. } = &self.kind {
            // still image opened from its header only: decoded here, outside the UI thread
            for &i in idxs {
                if i < self.layers.len() {
                    let _ = self.layer(i);
                }
            }
            return;
        }
        let SourceKind::Exr { path, parts } = &self.kind else { return };
        // disk cache first, layer by layer
        let mut todo: Vec<usize> = Vec::new();
        for &i in idxs {
            if i >= self.layers.len() || self.is_loaded(i) {
                continue;
            }
            if self.is_seq() {
                if let Some(d) = self.disk_key(i).and_then(|k| seq::ram_get(&k)) {
                    self.cache[i].set(d);
                    continue;
                }
            }
            if let (Some(disk), Some(key)) = (&self.disk, self.disk_key(i)) {
                if let Some(d) = disk.read(&key) {
                    let d = Arc::new(d);
                    if self.is_seq() && !self.is_retired() {
                        seq::ram_put(key, d.clone(), &self.name, 0);
                    }
                    self.cache[i].set(d);
                    continue;
                }
            }
            todo.push(i);
        }
        // then one pass per part for everything else
        let mut by_part: Vec<(usize, Vec<usize>)> = Vec::new();
        for i in todo {
            let part = parts[i].0;
            match by_part.iter_mut().find(|(p, _)| *p == part) {
                Some((_, v)) => v.push(i),
                None => by_part.push((part, vec![i])),
            }
        }
        // how far each part is: the mean is the load's
        let far = Mutex::new(vec![0.0f32; by_part.len()]);
        let read_part = |k: usize, part: usize, layer_ids: &[usize]| {
            let t0 = std::time::Instant::now();
            let names: Vec<&str> = layer_ids.iter().flat_map(|&i| parts[i].1.iter().map(String::as_str)).collect();
            let part_progress = |f: f32| {
                let Ok(mut v) = far.lock() else { return };
                v[k] = v[k].max(f);
                progress(v.iter().sum::<f32>() / v.len() as f32);
            };
            let (planes, _) = match seq::read_frame(path, |p, _| adam_exr::read_part_channels_with(p, part, &names, &part_progress)) {
                Ok(v) => v,
                Err(e) => {
                    self.warn(format!("cannot read the EXR: {e}"));
                    return;
                }
            };
            // replaced during the read: the file may have changed under the old keys
            if self.is_retired() {
                return;
            }
            let mut k = 0;
            for &i in layer_ids {
                let n = parts[i].1.len();
                let refs: Vec<&PlaneF32> = planes[k..k + n].iter().collect();
                k += n;
                let alpha = if self.layers[i].name == RGBA || self.layers[i].name == RGBA_F32 { 1.0 } else { 0.0 };
                let data = Arc::new(TiledData::from_planes_alpha(self.width, self.height, &refs, self.layers[i].float, alpha));
                if let (Some(disk), Some(key), false) = (&self.disk, self.disk_key(i), self.is_retired()) {
                    if self.is_seq() {
                        seq::ram_put(key.clone(), data.clone(), &self.name, 0);
                    }
                    disk.write_async(key, data.clone());
                }
                self.cache[i].set(data);
            }
            let secs = t0.elapsed().as_secs_f64();
            let names: Vec<&str> = layer_ids.iter().take(4).map(|&i| self.layers[i].name.as_str()).collect();
            let more = if layer_ids.len() > 4 { "…" } else { "" };
            adam_core::session_log::line("read", &format!("{} layers decoded in one pass ({}{more}): {secs:.1} s", layer_ids.len(), names.join(", ")));
            if secs >= 1.0 {
                self.note(format!("{} layers decoded in {:.1} s", layer_ids.len(), secs));
            }
        };
        // a render with a part for each pass: several at once, one's blocks coming from the disk or
        // the network while another's are decompressed (8K passes on a network share: 0.24 s each
        // instead of 0.36 to 0.47; more at once bring nothing). One at a time for a sequence (its
        // frames are already read several at once) and inside the shared pool, which must not wait
        // for itself.
        let next = std::sync::atomic::AtomicUsize::new(0);
        let work = || loop {
            let k = next.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
            let Some((part, layer_ids)) = by_part.get(k).filter(|_| !self.is_retired()) else { break };
            read_part(k, *part, layer_ids);
        };
        let alone = self.is_seq() || rayon::current_thread_index().is_some();
        let fit = PARTS_WEIGHT / (self.width as u64 * self.height as u64 * 32).max(1);
        let at_once = if alone { 1 } else { fit.clamp(1, PARTS_AT_ONCE).min(by_part.len() as u64) };
        std::thread::scope(|s| {
            for _ in 1..at_once {
                s.spawn(work);
            }
            work();
        });
        if self.is_retired() {
            return;
        }
        if self.is_seq() && !self.is_retired() {
            let loaded = (0..self.layers.len()).filter(|&i| self.is_loaded(i)).map(|i| self.layers[i].name.clone());
            seq::mark_ready(&self.name, 0, loaded.collect::<Vec<_>>(), self.layers.iter().map(|l| l.name.clone()));
        }
    }

    /// Level-0 data of a layer: RAM, else disk cache, else EXR.
    pub fn layer(&self, i: usize) -> Arc<TiledData> {
        self.cache[i]
            .get_or_init(|| {
                let t0 = std::time::Instant::now();
                let key = self.disk_key(i);
                if let (Some(disk), Some(key)) = (&self.disk, &key) {
                    if let Some(d) = disk.read(key) {
                        self.note(format!(
                            "layer {}: disk cache, {:.2} s ({} MB)",
                            self.layers[i].name,
                            t0.elapsed().as_secs_f64(),
                            d.data.len() * 4 / 1_000_000
                        ));
                        return Arc::new(d);
                    }
                }
                // a frame that cannot be read (network share hiccup, file gone): black, with a
                // note in the Read, instead of taking Gear Comp down
                // (a read that failed: no "decoded" note over its warning, and its black not written to the
                // disk cache)
                let failed = std::cell::Cell::new(false);
                let blank = |float: bool, alpha: f32| {
                    failed.set(true);
                    let win = adam_core::Box2i::from_pos_size(0, 0, self.width as usize, self.height as usize);
                    let planes: Vec<PlaneF32> = (0..4).map(|_| PlaneF32::zeros(win)).collect();
                    let refs: Vec<&PlaneF32> = planes.iter().collect();
                    TiledData::from_planes_alpha(self.width, self.height, &refs, float, alpha)
                };
                let data = match &self.kind {
                    SourceKind::Exr { path, parts } => {
                        let (part, chans) = &parts[i];
                        let names: Vec<&str> = chans.iter().map(String::as_str).collect();
                        let alpha = if self.layers[i].name == RGBA || self.layers[i].name == RGBA_F32 { 1.0 } else { 0.0 };
                        match seq::read_frame(path, |p, _| adam_exr::read_part_channels(p, *part, &names)) {
                            Ok((planes, _)) => {
                                let refs: Vec<&PlaneF32> = planes.iter().collect();
                                TiledData::from_planes_alpha(self.width, self.height, &refs, self.layers[i].float, alpha)
                            }
                            Err(e) => {
                                self.warn(format!("cannot read {}: {e}", path.display()));
                                blank(self.layers[i].float, alpha)
                            }
                        }
                    }
                    SourceKind::Image { path, space, vis } => {
                        let p = image_cache_path(path, vis);
                        // a sequence frame whose full resolution left the cache: from the cache if it
                        // came back meanwhile, else read again and put back (not decoded at each pass)
                        if self.is_seq() {
                            if let Some(d) = seq::ram_get(&seq::image_key(&p, *space, 0)) {
                                return d;
                            }
                        }
                        let t0 = std::time::Instant::now();
                        let read = if vis.is_empty() {
                            image_io::decode_packed(path).and_then(|pk| match pk {
                                Some(pk) => Ok(packed_tiles(&pk, *space)),
                                None => image_io::decode(path).map(|d| image_tiles(d, *space)),
                            })
                        } else {
                            psd_tiles(path, vis, *space).map(|(t, skipped)| {
                                if !skipped.is_empty() {
                                    self.note_left_out(&skipped);
                                }
                                t
                            })
                        };
                        seq::diag(|| format!("display read again {} ({:.0} ms, on the UI thread)", path.display(), t0.elapsed().as_secs_f64() * 1e3));
                        match read {
                            Ok(t) if self.is_seq() && !self.is_retired() => {
                                let d = Arc::new(t);
                                seq::ram_put(seq::image_key(&p, *space, 0), d.clone(), &p, 0);
                                seq::mark_ready(&p, 0, [RGBA.to_string()], [RGBA.to_string()]);
                                return d;
                            }
                            Ok(t) => t,
                            Err(e) => {
                                self.warn(format!("cannot read {}: {e}", path.display()));
                                blank(false, 1.0)
                            }
                        }
                    }
                    SourceKind::Synthetic => synthetic_layer(self.width, self.height, i),
                    // always set when made (`from_memory`): only reached if that was skipped
                    SourceKind::Memory => blank(self.layers[i].float, 0.0),
                    SourceKind::Missing => {
                        let win = adam_core::Box2i::from_pos_size(0, 0, self.width as usize, self.height as usize);
                        let planes: Vec<PlaneF32> = (0..4).map(|_| PlaneF32::zeros(win)).collect();
                        let refs: Vec<&PlaneF32> = planes.iter().collect();
                        TiledData::from_planes_alpha(self.width, self.height, &refs, false, 0.0)
                    }
                    SourceKind::Raw { path } => match raw::read_raw(path) {
                        Ok((m, q)) => {
                            let (qw, qh) = m.quad_size();
                            raw_tiles(qw, qh, &q)
                        }
                        Err(e) => {
                            self.warn(format!("cannot read {}: {e:#}", path.display()));
                            blank(true, 1.0)
                        }
                    },
                    // video (FFmpeg): direct conversion to tiles; a format plugin's clip: ACEScg image
                    SourceKind::Video { path, frame, space } if !is_kit(path) => {
                        let k = video_prefetch::key(&path.to_string_lossy(), *frame, *space, 0);
                        if let Some(d) = seq::ram_get(&k) {
                            return d;
                        }
                        match adam_video::read_frame_raw(path, *frame) {
                            Ok(f) => {
                                let d = Arc::new(video_tiles(&f, *space));
                                seq::ram_put(k, d.clone(), &path.to_string_lossy(), 0);
                                return d;
                            }
                            // (black with a note, as any file that cannot be read: it took the program down)
                            Err(e) => {
                                self.warn(format!("cannot read {} (frame {frame}): {e}", path.display()));
                                blank(false, 1.0)
                            }
                        }
                    }
                    SourceKind::Video { path, frame, .. } if seq::ram_get(&video_prefetch::key(&path.to_string_lossy(), *frame, image_io::InputSpace::AcesCg, 0)).is_some() => {
                        return seq::ram_get(&video_prefetch::key(&path.to_string_lossy(), *frame, image_io::InputSpace::AcesCg, 0)).unwrap();
                    }
                    SourceKind::Video { path, frame, space } => match clip_frame(path, *frame, *space) {
                        Ok((d, s)) => image_tiles(d, s),
                        Err(e) => {
                            self.warn(format!("cannot read {} (frame {frame}): {e}", path.display()));
                            blank(false, 1.0)
                        }
                    },
                };
                let data = Arc::new(data);
                if failed.get() {
                    return data;
                }
                self.note(format!(
                    "layer {}: EXR decoded, {:.2} s ({} MB, {})",
                    self.layers[i].name,
                    t0.elapsed().as_secs_f64(),
                    data.data.len() * 4 / 1_000_000,
                    if data.is_float() { "float" } else { "half" }
                ));
                if let (Some(disk), Some(key), false) = (&self.disk, key, self.is_retired()) {
                    disk.write_async(key, data.clone());
                }
                data
            })
    }

    fn note(&self, msg: String) {
        eprintln!("  source: {msg}");
        self.log.lock().unwrap().push(msg);
    }

    /// A read error: noted like the others, and kept in the session log.
    fn warn(&self, msg: String) {
        adam_core::session_log::line("source", &format!("{}: {msg}", self.name));
        self.note(msg);
    }

    /// Layers of a PSD left out of its composite because they do not read: noted once (a read again
    /// after the cache let the tiles go does not repeat it).
    fn note_left_out(&self, names: &[String]) {
        let msg = format!("{PSD_LEFT_OUT}{}", names.join(", "));
        if !self.log.lock().is_ok_and(|l| l.contains(&msg)) {
            self.warn(msg);
        }
    }

    /// The layers of this PSD left out of its composite (damaged), as a line for the Read's issues.
    pub fn left_out(&self) -> Option<String> {
        self.log.lock().ok()?.iter().rev().find(|l| l.starts_with(PSD_LEFT_OUT)).cloned()
    }

    /// Why this source's pixels could not be read (a file cut short or damaged: it shows black), if they
    /// could not: its last read error (a clip's source is one frame of it).
    pub fn unreadable(&self) -> Option<String> {
        self.log.lock().ok()?.iter().rev().find(|l| l.starts_with("cannot read")).cloned()
    }
}

/// Why file `path`, which did not open as an EXR, is not read: it is there and is no EXR under
/// another name (a TGA, which Writes make, a BMP...). None otherwise: the EXR reader's own error
/// says more (a damaged EXR, a file that is not there). Such a file was reported as an EXR whose
/// header is invalid, and its Read as "not found" or "missing".
fn not_a_read_format(path: &Path) -> Option<anyhow::Error> {
    let ext = path.extension()?.to_string_lossy().to_uppercase();
    let mut magic = [0u8; 4];
    let read = std::fs::File::open(path).and_then(|mut f| std::io::Read::read(&mut f, &mut magic)).ok()?;
    if ext == "EXR" || (read == 4 && magic == [0x76, 0x2f, 0x31, 0x01]) {
        return None;
    }
    Some(anyhow::anyhow!("{ext} files are not read: a Read opens EXR, PNG, JPEG, TIFF, DPX and PSD images, camera RAW files and clips"))
}

/// RAW quads (R, G1, G2, B) → float tiles.
fn raw_tiles(w: u32, h: u32, quads: &[[f32; 4]]) -> TiledData {
    use adam_core::Box2i;
    let win = Box2i::from_pos_size(0, 0, w as usize, h as usize);
    let mut planes: Vec<PlaneF32> = (0..4).map(|_| PlaneF32::zeros(win)).collect();
    for (p, q) in quads.iter().enumerate() {
        for c in 0..4 {
            planes[c].data[p] = q[c];
        }
    }
    let refs: Vec<&PlaneF32> = planes.iter().collect();
    TiledData::from_planes_alpha(w, h, &refs, true, 0.0)
}

/// Decoded video frame → premultiplied linear ACEScg half rgba tiles, in one pass:
/// each tile converts its piece (YCbCr → RGB → input space → ACEScg) on its own
/// thread, with no intermediate image. Same computations, in the same order, as `image_tiles` (bit-
/// identical, see the test).
pub(crate) fn video_tiles(f: &adam_video::RawFrame, space: image_io::InputSpace) -> TiledData {
    use half::slice::HalfFloatSliceExt;
    use rayon::prelude::*;
    let (w, h) = (f.width as usize, f.height as usize);
    let (tiles_x, tiles_y) = tile_grid(f.width, f.height);
    let slot = SLOT_U32 as usize;
    let t = TILE as usize;
    let conv = image_io::SpaceConv::get(space);
    let mut data = vec![0u32; (tiles_x * tiles_y) as usize * slot];
    data.par_chunks_mut(slot).enumerate().for_each(|(i, tile)| {
        let (x0, y0) = ((i % tiles_x as usize) * t, (i / tiles_x as usize) * t);
        let (cw, ch) = (w.saturating_sub(x0).min(t), h.saturating_sub(y0).min(t));
        let mut row = vec![0f32; cw * 4];
        let mut halves = vec![half::f16::ZERO; cw * 4];
        for py in 0..ch {
            f.span(y0 + py, x0, &mut row);
            for p in row.chunks_exact_mut(4) {
                let c = conv.apply([p[0], p[1], p[2]]);
                let a = p[3];
                p[0] = c[0] * a;
                p[1] = c[1] * a;
                p[2] = c[2] * a;
            }
            // batched conversion to half (F16C instructions); consecutive r g b a = two words
            halves.convert_from_f32_slice(&row);
            let o = py * t * 2;
            for (k, w2) in tile[o..o + cw * 2].iter_mut().enumerate() {
                *w2 = halves[2 * k].to_bits() as u32 | ((halves[2 * k + 1].to_bits() as u32) << 16);
            }
        }
    });
    TiledData { tiles_x, tiles_y, words_per_tile: slot, data }
}

/// ACEScg rgba image (a format plugin's frame, already at the level size) → half tiles.
pub(crate) fn acescg_tiles(width: u32, height: u32, mut rgba: Vec<f32>) -> TiledData {
    for px in rgba.chunks_exact_mut(4) {
        px[3] = 1.0;
    }
    image_tiles(image_io::Decoded { width, height, rgba, has_alpha: false, float: true, icc: None, space: None }, image_io::InputSpace::AcesCg)
}

/// Downscale of a float rgba image to any (smaller) size: each output pixel
/// is the average of the source pixels it covers, weighted by the covered area.
pub(crate) fn resample_area(src: &[f32], sw: u32, sh: u32, dw: u32, dh: u32) -> Vec<f32> {
    use rayon::prelude::*;
    if (sw, sh) == (dw, dh) {
        return src.to_vec();
    }
    // weights of one axis: for each output pixel, (first source pixel, normalized weights)
    fn weights(s: u32, d: u32) -> Vec<(usize, Vec<f32>)> {
        let r = s as f64 / d as f64;
        (0..d)
            .map(|o| {
                let (a, b) = (o as f64 * r, ((o + 1) as f64 * r).min(s as f64));
                let i0 = a.floor() as usize;
                let i1 = (b.ceil() as usize).min(s as usize).max(i0 + 1);
                let w: Vec<f32> = (i0..i1).map(|i| ((b.min(i as f64 + 1.0) - a.max(i as f64)).max(0.0) / (b - a)) as f32).collect();
                (i0, w)
            })
            .collect()
    }
    let (wx, wy) = (weights(sw, dw), weights(sh, dh));
    let (sw, dw) = (sw as usize, dw as usize);
    // horizontal: sh rows of dw pixels
    let mut tmp = vec![0f32; dw * sh as usize * 4];
    tmp.par_chunks_mut(dw * 4).enumerate().for_each(|(y, row)| {
        let s = &src[y * sw * 4..(y + 1) * sw * 4];
        for (x, (i0, w)) in wx.iter().enumerate() {
            let mut acc = [0f32; 4];
            for (k, wk) in w.iter().enumerate() {
                let p = &s[(i0 + k) * 4..(i0 + k) * 4 + 4];
                for c in 0..4 {
                    acc[c] += p[c] * wk;
                }
            }
            row[x * 4..x * 4 + 4].copy_from_slice(&acc);
        }
    });
    // vertical
    let mut out = vec![0f32; dw * dh as usize * 4];
    out.par_chunks_mut(dw * 4).enumerate().for_each(|(y, row)| {
        let (i0, w) = &wy[y];
        for (k, wk) in w.iter().enumerate() {
            let s = &tmp[(i0 + k) * dw * 4..(i0 + k + 1) * dw * 4];
            for (o, v) in row.iter_mut().zip(s) {
                *o += v * wk;
            }
        }
    });
    out
}

/// A format plugin's frame (at the size it was made) → tiles at level `level` of the full size.
fn kit_frame_tiles(width: u32, height: u32, rgba: Vec<f32>, full: (u32, u32), level: u32) -> anyhow::Result<TiledData> {
    let want = level_size(full.0, full.1, level);
    if (width, height) == want {
        return Ok(acescg_tiles(width, height, rgba));
    }
    if width < want.0 || height < want.1 {
        anyhow::bail!("reduced image of the plugin too small: {width} × {height} for {} × {}", want.0, want.1);
    }
    Ok(acescg_tiles(want.0, want.1, resample_area(&rgba, width, height, want.0, want.1)))
}

/// Reader of a format plugin's clip for read-ahead decoding. One clip serves all its readers
/// (its reads run side by side).
pub(crate) struct KitReader(Arc<format_plugins::Clip>);

impl KitReader {
    pub(crate) fn open(path: &Path) -> anyhow::Result<KitReader> {
        match plugin_clip(path) {
            Some(c) => Ok(KitReader(c?)),
            None => Err(no_plugin(path)),
        }
    }

    /// Frame `frame` at level `level` (1 to 3) of the full size `full`: at the plugin's own
    /// reduced size when it has one, else reduced from the mosaic.
    pub(crate) fn level_tiles(&mut self, frame: i32, level: u32, full: (u32, u32)) -> anyhow::Result<TiledData> {
        let (w, h, rgba) = self.0.frame_level(frame, level, level_size(full.0, full.1, level))?;
        kit_frame_tiles(w, h, rgba, full, level)
    }
}

/// How many frames of the format plugin's clip `path` the read-ahead may read at once (0: as
/// many as it has readers): the plugin's bound ([`format_plugins::Clip::max_reads`]).
fn reads_at_once(path: &Path) -> usize {
    plugin_clip(path).and_then(|c| c.ok()).map_or(0, |c| c.max_reads())
}

/// Why no plugin's clip could be opened for `path`.
fn no_plugin(path: &Path) -> anyhow::Error {
    match addon_clip(path) {
        Some(format) => needs_addon(path, format),
        None => anyhow::anyhow!("{}: no format plugin reads this file", path.display()),
    }
}

/// Full-resolution frames of a format plugin's clip in linear ACEScg, with its own reader: for
/// background work (AI masks) that must not disturb the displayed frame.
pub struct KitClip(KitReader);

impl KitClip {
    pub fn open(path: &Path) -> anyhow::Result<KitClip> {
        Ok(KitClip(KitReader::open(path)?))
    }

    /// Frame rate of the clip.
    pub fn fps(&self) -> f64 {
        self.0 .0.fps
    }

    /// Frame `frame` (1..) at full resolution: width, height, rgba (linear ACEScg).
    pub fn frame(&mut self, frame: i32) -> anyhow::Result<(u32, u32, Vec<f32>)> {
        self.0 .0.frame(frame)
    }
}

/// A format plugin's frame at level `level` (1 to 3), read at reduced size when the plugin or
/// its mosaic allows (shared clip, for immediate display).
fn kit_level_tiles(path: &Path, frame: i32, level: u32, full: (u32, u32)) -> anyhow::Result<TiledData> {
    let c = plugin_clip(path).unwrap_or_else(|| Err(no_plugin(path)))?;
    let (w, h, rgba) = c.frame_level(frame, level, level_size(full.0, full.1, level))?;
    kit_frame_tiles(w, h, rgba, full, level)
}

/// Level 1 (half resolution) of a video frame, directly from the decoded frame: the same
/// values as `from_planes_half_res` on the full resolution (2 × 2 average of the halves, repeated
/// edges, margin included: bit-identical to `k_mip`), without building the full
/// resolution. Used for playback (the viewer is at half resolution) and for proxies.
pub(crate) fn video_tiles_half(f: &adam_video::RawFrame, space: image_io::InputSpace) -> TiledData {
    use half::slice::HalfFloatSliceExt;
    use rayon::prelude::*;
    let (w, h) = (f.width as usize, f.height as usize);
    let (lw, lh) = level_size(f.width, f.height, 1);
    let (tiles_x, tiles_y) = tile_grid(lw, lh);
    let slot = SLOT_U32 as usize;
    let t = TILE as usize;
    let conv = image_io::SpaceConv::get(space);
    // one converted source row (columns xs.. xs + n), in premultiplied ACEScg, quantized to
    // half (batched: F16C instructions)
    let line = |y: usize, xs: usize, n: usize, out: &mut Vec<f32>, hv: &mut Vec<half::f16>| {
        out.resize(n * 4, 0.0);
        f.span(y, xs, out);
        for p in out.chunks_exact_mut(4) {
            let c = conv.apply([p[0], p[1], p[2]]);
            let a = p[3];
            p[0] = c[0] * a;
            p[1] = c[1] * a;
            p[2] = c[2] * a;
        }
        hv.resize(n * 4, half::f16::ZERO);
        hv.convert_from_f32_slice(out);
        hv.convert_to_f32_slice(out);
    };
    let mut data = vec![0u32; (tiles_x * tiles_y) as usize * slot];
    data.par_chunks_mut(slot).enumerate().for_each(|(i, tile)| {
        let x0 = (i % tiles_x as usize) * t;
        let y0 = (i / tiles_x as usize) * t;
        // source columns of the tile (edge repeated beyond the image)
        let xs = (x0 * 2).min(w - 1);
        let xe = ((x0 + t) * 2).min(w);
        let n = xe.saturating_sub(xs).max(1);
        let col = |x: usize| x.min(w - 1) - xs;
        let (mut ra, mut rb, mut hv) = (Vec::new(), Vec::new(), Vec::new());
        let mut avg = vec![0f32; t * 4];
        let mut out = vec![half::f16::ZERO; t * 4];
        for py in 0..t {
            let ya = ((y0 + py) * 2).min(h - 1);
            let yb = ((y0 + py) * 2 + 1).min(h - 1);
            line(ya, xs, n, &mut ra, &mut hv);
            line(yb, xs, n, &mut rb, &mut hv);
            for px in 0..t {
                let xa = col((x0 + px) * 2) * 4;
                let xb = col((x0 + px) * 2 + 1) * 4;
                for c in 0..4 {
                    avg[px * 4 + c] = (ra[xa + c] + ra[xb + c] + rb[xa + c] + rb[xb + c]) * 0.25;
                }
            }
            out.convert_from_f32_slice(&avg);
            let o = py * t * 2;
            for (k, w2) in tile[o..o + t * 2].iter_mut().enumerate() {
                *w2 = out[2 * k].to_bits() as u32 | ((out[2 * k + 1].to_bits() as u32) << 16);
            }
        }
    });
    TiledData { tiles_x, tiles_y, words_per_tile: slot, data }
}

/// Decoded image → premultiplied linear ACEScg half rgba tiles.
/// PNG as stored → tiles (premultiplied linear ACEScg, half floats), tile by tile in
/// parallel, straight from the file's bytes: no float image, no planes (see `video_tiles`).
pub(crate) fn packed_tiles(p: &image_io::Packed, space: image_io::InputSpace) -> TiledData {
    use half::slice::HalfFloatSliceExt;
    use rayon::prelude::*;
    let (w, h) = (p.width as usize, p.height as usize);
    let (tiles_x, tiles_y) = tile_grid(p.width, p.height);
    let slot = SLOT_U32 as usize;
    let t = TILE as usize;
    let conv = image_io::SpaceConv::get(space);
    let mut data = vec![0u32; (tiles_x * tiles_y) as usize * slot];
    data.par_chunks_mut(slot).enumerate().for_each(|(i, tile)| {
        let (x0, y0) = ((i % tiles_x as usize) * t, (i / tiles_x as usize) * t);
        let (cw, ch) = (w.saturating_sub(x0).min(t), h.saturating_sub(y0).min(t));
        let mut row = vec![0f32; cw * 4];
        let mut halves = vec![half::f16::ZERO; cw * 4];
        for py in 0..ch {
            p.span(y0 + py, x0, &mut row);
            for px in row.chunks_exact_mut(4) {
                let c = conv.apply([px[0], px[1], px[2]]);
                let a = px[3];
                px[0] = c[0] * a;
                px[1] = c[1] * a;
                px[2] = c[2] * a;
            }
            halves.convert_from_f32_slice(&row);
            let o = py * t * 2;
            for (k, w2) in tile[o..o + cw * 2].iter_mut().enumerate() {
                *w2 = halves[2 * k].to_bits() as u32 | ((halves[2 * k + 1].to_bits() as u32) << 16);
            }
        }
    });
    TiledData { tiles_x, tiles_y, words_per_tile: slot, data }
}

/// Decoded image → tiles (premultiplied linear ACEScg, half floats). Also used by the
/// sequence prefetch (`seq::prefetch_image`).
pub(crate) fn image_tiles(mut d: image_io::Decoded, space: image_io::InputSpace) -> TiledData {
    use adam_core::Box2i;
    use rayon::prelude::*;
    image_io::to_acescg(&mut d.rgba, space, !d.float);
    let win = Box2i::from_pos_size(0, 0, d.width as usize, d.height as usize);
    let mut planes: Vec<PlaneF32> = (0..4).map(|_| PlaneF32::zeros(win)).collect();
    // plane split, rows in parallel
    let w = d.width as usize;
    let (r, rest) = planes.split_at_mut(1);
    let (g, rest) = rest.split_at_mut(1);
    let (b, a) = rest.split_at_mut(1);
    r[0].data
        .par_chunks_mut(w)
        .zip(g[0].data.par_chunks_mut(w))
        .zip(b[0].data.par_chunks_mut(w))
        .zip(a[0].data.par_chunks_mut(w))
        .zip(d.rgba.par_chunks(w * 4))
        .for_each(|((((rr, gg), bb), aa), src)| {
            for (x, px) in src.chunks_exact(4).enumerate() {
                rr[x] = px[0];
                gg[x] = px[1];
                bb[x] = px[2];
                aa[x] = px[3];
            }
        });
    let refs: Vec<&PlaneF32> = planes.iter().collect();
    TiledData::from_planes_alpha(d.width, d.height, &refs, false, 1.0)
}

fn synthetic_layer(w: u32, h: u32, layer: usize) -> TiledData {
    use adam_core::Box2i;
    use rayon::prelude::*;
    let win = Box2i::from_pos_size(0, 0, w as usize, h as usize);
    let mut planes: Vec<PlaneF32> = (0..4).map(|_| PlaneF32::zeros(win)).collect();
    let (r, rest) = planes.split_at_mut(1);
    let (g, rest) = rest.split_at_mut(1);
    let (b, a) = rest.split_at_mut(1);
    let ww = w as usize;
    r[0].data
        .par_chunks_mut(ww)
        .zip(g[0].data.par_chunks_mut(ww))
        .zip(b[0].data.par_chunks_mut(ww))
        .zip(a[0].data.par_chunks_mut(ww))
        .enumerate()
        .for_each(|(y, (((rr, gg), bb), aa))| {
            let fy = y as f32 / h as f32;
            for x in 0..ww {
                let fx = x as f32 / w as f32;
                if layer == 1 {
                    rr[x] = fx * 100.0;
                    gg[x] = fy * 100.0;
                    bb[x] = (fx * 6.0).sin() * 10.0;
                    aa[x] = 1.0;
                    continue;
                }
                let checker = (((x / 128) + (y / 128)) % 2) as f32 * 0.15;
                let ring = (((fx - 0.5).powi(2) + (fy - 0.5).powi(2)).sqrt() * 40.0).sin() * 0.5 + 0.5;
                let spot = (-(((x as f32 - 0.3 * w as f32).powi(2) + (y as f32 - 0.4 * h as f32).powi(2)) / 4e5)).exp() * 12.0;
                rr[x] = fx * 0.8 + checker + spot;
                gg[x] = fy * 0.8 + checker * 0.5 + ring * 0.2 + spot * 0.8;
                bb[x] = ring * 0.6 + checker + spot * 0.5;
                aa[x] = 1.0;
            }
        });
    let refs: Vec<&PlaneF32> = planes.iter().collect();
    TiledData::from_planes(w, h, &refs, layer == 1)
}

// ---------------------------------------------------------------- paint --

/// Frames on which a RotoPaint stroke or a Roto shape shows: every frame, one frame, or a
/// range (both ends included). A dust fix painted on one frame must not sit on every frame.
/// Absent from the file when All, so older scenes read as before.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, serde::Serialize, serde::Deserialize)]
pub enum Lifetime {
    #[default]
    All,
    Single(i32),
    Range(i32, i32),
}

impl Lifetime {
    pub fn is_all(&self) -> bool {
        matches!(self, Lifetime::All)
    }

    /// Does it show on `frame`? A range typed backwards is the same range.
    pub fn alive_at(&self, frame: i32) -> bool {
        match *self {
            Lifetime::All => true,
            Lifetime::Single(f) => f == frame,
            Lifetime::Range(a, b) => (a.min(b)..=a.max(b)).contains(&frame),
        }
    }
}

/// Hash input for strokes or shapes with lifetimes: one bit per one that shows on `frame`.
/// Frames that show the same ones share their tiles; when every lifetime is All, nothing is
/// fed and the hash of existing scenes does not move (it stays frame-independent).
fn feed_alive(h: &mut blake3::Hasher, lifetimes: impl Iterator<Item = Lifetime>, frame: i32) {
    let mut any = false;
    let mut bits: Vec<u8> = Vec::new();
    for (i, l) in lifetimes.enumerate() {
        any |= !l.is_all();
        if i % 8 == 0 {
            bits.push(0);
        }
        if l.alive_at(frame) {
            *bits.last_mut().unwrap() |= 1 << (i % 8);
        }
    }
    if any {
        h.update(b"alive");
        h.update(&bits);
    }
}

/// One brush stroke on a mask, in level-0 image coordinates (pixels).
#[derive(Clone, Debug, PartialEq, serde::Serialize, serde::Deserialize)]
pub struct Stroke {
    /// true = add to the mask (white), false = remove (black).
    pub add: bool,
    /// Radius in image pixels.
    pub radius: f32,
    /// 0 = very soft, 1 = hard edge.
    pub hardness: f32,
    pub opacity: f32,
    /// Flow: amount laid down by each dab; the opacity caps the stroke.
    #[serde(default = "one_f32")]
    pub flow: f32,
    /// Dab spacing, as a fraction of the diameter (default: 25 %).
    #[serde(default = "quarter_f32")]
    pub spacing: f32,
    pub points: Vec<[f32; 2]>,
}

fn two_u32() -> u32 {
    2
}

fn one_f32() -> f32 {
    1.0
}
fn quarter_f32() -> f32 {
    0.25
}

/// The level-0 box (x0, y0, x1, y1) of `tiles` at `level`, one tile wider on each side: where a
/// brush's dabs can show in them (`Stroke::dabs_in`).
pub(crate) fn tiles_area(tiles: impl IntoIterator<Item = TileCoord>, level: u32) -> [f32; 4] {
    let mut b = [u32::MAX, u32::MAX, 0, 0];
    for t in tiles {
        b = [b[0].min(t.tx), b[1].min(t.ty), b[2].max(t.tx), b[3].max(t.ty)];
    }
    let side = TILE as f32 * (1u64 << level.min(31)) as f32;
    [(b[0] as f32 - 1.0) * side, (b[1] as f32 - 1.0) * side, (b[2] as f32 + 2.0) * side, (b[3] as f32 + 2.0) * side]
}

/// Profile of a round brush dab: solid up to `hardness × radius`, then
/// a soft falloff (1 - u²)^1.5 that paints up to the edge of the circle. Hardness 0: no plateau,
/// the dab is soft from the center but covers its whole size. `t` = distance to center / radius.
/// The shader has an exact copy of it.
pub fn dab_profile(t: f32, hardness: f32) -> f32 {
    if t >= 1.0 {
        return 0.0;
    }
    let u = ((t - hardness) / (1.0 - hardness).max(1e-4)).clamp(0.0, 1.0);
    (1.0 - u * u).powf(1.5)
}

impl Stroke {
    pub fn bbox(&self) -> [f32; 4] {
        let mut b = [f32::MAX, f32::MAX, f32::MIN, f32::MIN];
        for p in &self.points {
            b[0] = b[0].min(p[0]);
            b[1] = b[1].min(p[1]);
            b[2] = b[2].max(p[0]);
            b[3] = b[3].max(p[1]);
        }
        [b[0] - self.radius, b[1] - self.radius, b[2] + self.radius, b[3] + self.radius]
    }

    /// Actual step between dabs and number of sub-dabs per spacing step. For a smooth stroke
    /// (no jerks every 25 % of the diameter), dabs are placed every 2 % of the diameter and
    /// each lays down the k-th root of the amount: same density as one dab every 25 %.
    pub fn dab_step(&self) -> (f32, f32) {
        let ps = (self.spacing.clamp(0.01, 10.0) * 2.0 * self.radius).max(0.5);
        let fine = (0.02 * 2.0 * self.radius).max(0.5).min(ps);
        (fine, ps / fine)
    }

    /// Serializes this stroke for the kernels' `apply_strokes` if it touches the tile box `tb`
    /// (level-0 pixels; `scale` level-0 pixels per pixel of the level), with only its dabs
    /// (`dabs`, from `dabs()`) that touch it. Returns whether it was written.
    pub(crate) fn pack_for_tile(&self, aux: &mut Vec<u32>, dabs: &[[f32; 2]], tb: [f32; 4], scale: f32) -> bool {
        let b = self.bbox();
        let m = self.radius.max(scale) + scale;
        if b[2] + m < tb[0] || b[0] - m > tb[2] || b[3] + m < tb[1] || b[1] - m > tb[3] || dabs.is_empty() {
            return false;
        }
        let head = aux.len();
        let ik = 1.0 / self.dab_step().1;
        aux.extend_from_slice(&[0, self.add as u32, self.opacity.to_bits(), self.hardness.clamp(0.0, 1.0).to_bits(), self.flow.clamp(0.0, 1.0).to_bits(), self.radius.to_bits(), ik.to_bits()]);
        let mut nd = 0u32;
        for d in dabs {
            if d[0] + m < tb[0] || d[0] - m > tb[2] || d[1] + m < tb[1] || d[1] - m > tb[3] {
                continue;
            }
            aux.extend_from_slice(&[d[0].to_bits(), d[1].to_bits()]);
            nd += 1;
        }
        if nd == 0 {
            aux.truncate(head);
            return false;
        }
        aux[head] = nd;
        true
    }

    /// Dab centers, placed along the path at a fixed step (`dab_step`): the result does not
    /// depend on the mouse speed. Only the dabs within `area` (level-0 pixels x0, y0, x1, y1;
    /// `tiles_area`) widened by the radius, each where the whole path puts it. A point far away
    /// (a scene edited by hand) made millions of dabs off the image, and past 2^24 pixels along
    /// a segment the step no longer moved the walk on (f32): it never ended.
    pub fn dabs_in(&self, area: [f32; 4]) -> Vec<[f32; 2]> {
        let Some(&first) = self.points.first() else { return Vec::new() };
        let step = self.dab_step().0 as f64;
        let m = self.radius.max(0.0) as f64 + 1.0;
        let lo_hi = [(area[0] as f64 - m, area[2] as f64 + m), (area[1] as f64 - m, area[3] as f64 + m)];
        let inside = |p: [f32; 2]| (0..2).all(|c| (lo_hi[c].0..=lo_hi[c].1).contains(&(p[c] as f64)));
        let mut out = Vec::new();
        if inside(first) {
            out.push(first);
        }
        let mut carry = 0.0f64; // distance travelled since the last dab
        for w in self.points.windows(2) {
            let (a, b) = (w[0], w[1]);
            let d = [(b[0] - a[0]) as f64, (b[1] - a[1]) as f64];
            let len = (d[0] * d[0] + d[1] * d[1]).sqrt();
            if len.is_nan() || len <= 0.0 {
                continue;
            }
            // distance from a of this segment's first dab, and of its last
            let s0 = step - carry;
            if s0 > len {
                carry += len;
                continue;
            }
            let last = ((len - s0) / step).floor();
            carry = len - (s0 + last * step);
            // the part of the segment within the area, as distances from a
            let (mut lo, mut hi) = (0.0f64, len);
            for c in 0..2 {
                let p = a[c] as f64;
                if d[c] == 0.0 {
                    if p < lo_hi[c].0 || p > lo_hi[c].1 {
                        hi = -1.0;
                    }
                    continue;
                }
                let (t0, t1) = ((lo_hi[c].0 - p) / d[c] * len, (lo_hi[c].1 - p) / d[c] * len);
                lo = lo.max(t0.min(t1));
                hi = hi.min(t0.max(t1));
            }
            if lo > hi {
                continue;
            }
            let i0 = ((lo - s0) / step).ceil().max(0.0);
            let i1 = ((hi - s0) / step).floor().min(last);
            let mut i = i0;
            while i <= i1 {
                let k = ((s0 + i * step) / len) as f32;
                out.push([a[0] + (b[0] - a[0]) * k, a[1] + (b[1] - a[1]) * k]);
                i += 1.0;
            }
        }
        out
    }
}

// ---------------------------------------------------------------- roto --

/// Point of a Bézier shape: position and tangents (offsets relative to the point),
/// in level-0 image pixels. On a B-spline shape, a control point (tangents unused).
#[derive(Clone, Copy, Debug, Default, PartialEq, serde::Serialize, serde::Deserialize)]
pub struct RotoPoint {
    pub p: [f32; 2],
    #[serde(default)]
    pub tin: [f32; 2],
    #[serde(default)]
    pub tout: [f32; 2],
    /// Feather point: offset from `p`. The feather curve passes through
    /// p + feather with the same tangents; alpha goes from 1 on the inner curve to 0 on
    /// the outer curve.
    #[serde(default)]
    pub feather: [f32; 2],
    /// B-spline tension: how strongly the curve is pulled towards this control point, as a
    /// power of two of its weight (0: the plain B-spline). Absent from the file at 0.
    #[serde(default, skip_serializing_if = "is_zero_f32")]
    pub tension: f32,
}

/// Largest B-spline tension (either way): a weight of 2^8 already passes through the point.
pub const ROTO_TENSION_MAX: f32 = 8.0;

/// Shape of the Roto node (Bézier): closed, filled into the alpha.
#[derive(Clone, Debug, PartialEq, serde::Serialize, serde::Deserialize)]
#[serde(default)]
pub struct RotoShape {
    pub name: String,
    pub points: Vec<RotoPoint>,
    pub closed: bool,
    /// Outward softening, in pixels.
    pub feather: f32,
    pub opacity: f32,
    /// Subtracts from the alpha instead of adding.
    pub subtract: bool,
    pub visible: bool,
    /// Frames the shape shows on (Roto and Mask nodes).
    #[serde(skip_serializing_if = "Lifetime::is_all")]
    pub lifetime: Lifetime,
    /// B-spline: the points are control points the curve passes near (pulled by their
    /// tension), instead of Bézier points it passes through. Absent from the file when false.
    #[serde(skip_serializing_if = "std::ops::Not::not")]
    pub bspline: bool,
}

impl Default for RotoShape {
    fn default() -> Self {
        RotoShape {
            name: String::new(),
            points: Vec::new(),
            closed: false,
            feather: 0.0,
            opacity: 1.0,
            subtract: false,
            visible: true,
            lifetime: Lifetime::All,
            bspline: false,
        }
    }
}

fn bez(c: [[f32; 2]; 4], t: f32) -> [f32; 2] {
    let u = 1.0 - t;
    let (a, b, cc, d) = (u * u * u, 3.0 * u * u * t, 3.0 * u * t * t, t * t * t);
    [a * c[0][0] + b * c[1][0] + cc * c[2][0] + d * c[3][0], a * c[0][1] + b * c[1][1] + cc * c[2][1] + d * c[3][1]]
}

impl RotoShape {
    /// The 4 control points of segment `i` (from point i to the next).
    pub fn segment(&self, i: usize) -> [[f32; 2]; 4] {
        let n = self.points.len();
        let a = self.points[i];
        let b = self.points[(i + 1) % n];
        [a.p, [a.p[0] + a.tout[0], a.p[1] + a.tout[1]], [b.p[0] + b.tin[0], b.p[1] + b.tin[1]], b.p]
    }

    pub fn segment_count(&self) -> usize {
        let n = self.points.len();
        if n < 2 {
            0
        } else if self.closed {
            n
        } else {
            n - 1
        }
    }

    /// Outline flattened into straight segments (image pixels), without repeating the first point.
    pub fn polyline(&self) -> Vec<[f32; 2]> {
        if self.bspline {
            return self.bspline_polyline();
        }
        let mut out = Vec::new();
        for i in 0..self.segment_count() {
            let c = self.segment(i);
            let straight = self.points[i].tout == [0.0, 0.0] && self.points[(i + 1) % self.points.len()].tin == [0.0, 0.0];
            let len: f32 = (0..3).map(|k| ((c[k + 1][0] - c[k][0]).powi(2) + (c[k + 1][1] - c[k][1]).powi(2)).sqrt()).sum();
            let steps = if straight { 1 } else { (len / 4.0).ceil().clamp(4.0, 96.0) as usize };
            for s in 0..steps {
                out.push(bez(c, s as f32 / steps as f32));
            }
        }
        if !self.closed {
            if let Some(l) = self.points.last() {
                out.push(l.p);
            }
        }
        out
    }

    /// The control point `i` of a B-spline, its index wrapped (closed) or clamped (open), and
    /// its weight.
    fn bspline_ctrl(&self, i: isize) -> ([f32; 2], f32) {
        let n = self.points.len() as isize;
        let k = if self.closed { i.rem_euclid(n) } else { i.clamp(0, n - 1) } as usize;
        let pt = &self.points[k];
        (pt.p, 2f32.powf(pt.tension.clamp(-ROTO_TENSION_MAX, ROTO_TENSION_MAX)))
    }

    /// Point at `t` (0..1) of segment `seg`: Bézier, or the rational uniform cubic B-spline
    /// (an open one starts and ends on its end points).
    pub fn curve_point(&self, seg: usize, t: f32) -> [f32; 2] {
        if !self.bspline {
            return bez(self.segment(seg), t);
        }
        let i = seg as isize - if self.closed { 0 } else { 1 };
        let u = 1.0 - t;
        let basis = [u * u * u / 6.0, (3.0 * t * t * t - 6.0 * t * t + 4.0) / 6.0, (-3.0 * t * t * t + 3.0 * t * t + 3.0 * t + 1.0) / 6.0, t * t * t / 6.0];
        let (mut x, mut y, mut w) = (0.0, 0.0, 0.0);
        for (k, b) in basis.iter().enumerate() {
            let (p, wt) = self.bspline_ctrl(i - 1 + k as isize);
            x += b * wt * p[0];
            y += b * wt * p[1];
            w += b * wt;
        }
        [x / w, y / w]
    }

    /// Number of curve segments of a B-spline: one per point when closed; open, the ends are
    /// repeated so that the curve reaches them (n + 1 segments).
    fn bspline_segments(&self) -> usize {
        let n = self.points.len();
        if n < 2 {
            0
        } else if self.closed {
            n
        } else {
            n + 1
        }
    }

    /// Segments of the outline whatever its kind (`curve_point` takes 0..this).
    pub fn curve_segments(&self) -> usize {
        if self.bspline {
            self.bspline_segments()
        } else {
            self.segment_count()
        }
    }

    fn bspline_polyline(&self) -> Vec<[f32; 2]> {
        let mut out = Vec::new();
        let n = self.points.len();
        if n == 1 {
            return vec![self.points[0].p];
        }
        let segs = self.bspline_segments();
        for seg in 0..segs {
            let i = seg as isize - if self.closed { 0 } else { 1 };
            let len: f32 = (0..3)
                .map(|k| {
                    let (a, b) = (self.bspline_ctrl(i - 1 + k).0, self.bspline_ctrl(i + k).0);
                    ((b[0] - a[0]).powi(2) + (b[1] - a[1]).powi(2)).sqrt()
                })
                .sum();
            let steps = (len / 4.0).ceil().clamp(4.0, 96.0) as usize;
            for s in 0..steps {
                out.push(self.curve_point(seg, s as f32 / steps as f32));
            }
        }
        if !self.closed {
            out.push(self.curve_point(segs - 1, 1.0));
        }
        out
    }

    /// Adds a point on segment `seg` at `t` whatever the kind: Bézier, split exactly
    /// (`insert_point`); B-spline, a control point where the curve passes (the curve moves a
    /// little, as it does when a control point is added). Returns the new point's index.
    pub fn add_point_on_curve(&mut self, seg: usize, t: f32) -> usize {
        if !self.bspline {
            self.insert_point(seg, t);
            return seg + 1;
        }
        let n = self.points.len();
        let q = self.curve_point(seg, t);
        // the control points the segment runs between
        let at = if self.closed { (seg + 1).min(n) } else { seg.clamp(1, n) };
        let fa = self.points[at - 1].feather;
        let fb = self.points[at % n].feather;
        let feather = [(fa[0] + fb[0]) * 0.5, (fa[1] + fb[1]) * 0.5];
        self.points.insert(at, RotoPoint { p: q, feather, ..Default::default() });
        at
    }

    /// Flattened feather curve, or None if no point has feather.
    pub fn feather_polyline(&self) -> Option<Vec<[f32; 2]>> {
        if self.points.iter().all(|p| p.feather == [0.0, 0.0]) {
            return None;
        }
        let mut f = self.clone();
        for p in &mut f.points {
            p.p = [p.p[0] + p.feather[0], p.p[1] + p.feather[1]];
        }
        Some(f.polyline())
    }

    /// Outward normal at point `i` (according to the outline direction), unit length.
    pub fn outward_normal(&self, i: usize) -> [f32; 2] {
        let n = self.points.len();
        if n < 3 {
            return [0.0, -1.0];
        }
        let a = self.points[(i + n - 1) % n].p;
        let b = self.points[(i + 1) % n].p;
        let (dx, dy) = (b[0] - a[0], b[1] - a[1]);
        let l = (dx * dx + dy * dy).sqrt().max(1e-6);
        // signed area (image frame, y down): > 0 = clockwise on screen
        let mut area = 0.0;
        for k in 0..n {
            let (p, q) = (self.points[k].p, self.points[(k + 1) % n].p);
            area += p[0] * q[1] - q[0] * p[1];
        }
        let s = if area > 0.0 { -1.0 } else { 1.0 };
        [-dy / l * s, dx / l * s]
    }

    /// Splits segment `i` at parameter `t` (de Casteljau): new point, tangents recomputed.
    pub fn insert_point(&mut self, i: usize, t: f32) {
        let n = self.points.len();
        let c = self.segment(i);
        let lerp = |a: [f32; 2], b: [f32; 2]| [a[0] + (b[0] - a[0]) * t, a[1] + (b[1] - a[1]) * t];
        let (p01, p12, p23) = (lerp(c[0], c[1]), lerp(c[1], c[2]), lerp(c[2], c[3]));
        let (p012, p123) = (lerp(p01, p12), lerp(p12, p23));
        let m = lerp(p012, p123);
        let j = (i + 1) % n;
        self.points[i].tout = [p01[0] - c[0][0], p01[1] - c[0][1]];
        self.points[j].tin = [p23[0] - c[3][0], p23[1] - c[3][1]];
        let (fa, fb) = (self.points[i].feather, self.points[j].feather);
        let feather = [fa[0] + (fb[0] - fa[0]) * t, fa[1] + (fb[1] - fa[1]) * t];
        let np = RotoPoint { p: m, tin: [p012[0] - m[0], p012[1] - m[1]], tout: [p123[0] - m[0], p123[1] - m[1]], feather, tension: 0.0 };
        self.points.insert(i + 1, np);
    }

    /// Closed rectangle (four corner points) from two opposite corners, image pixels.
    pub fn rectangle(a: [f32; 2], b: [f32; 2]) -> RotoShape {
        let (x0, y0, x1, y1) = (a[0].min(b[0]), a[1].min(b[1]), a[0].max(b[0]), a[1].max(b[1]));
        let points = [[x0, y0], [x1, y0], [x1, y1], [x0, y1]].map(|p| RotoPoint { p, ..Default::default() }).to_vec();
        RotoShape { points, closed: true, ..Default::default() }
    }

    /// Closed ellipse in the box of two opposite corners: four Bézier quarters (handles
    /// 0.5523 of the radius, the circle's best fit).
    pub fn ellipse(a: [f32; 2], b: [f32; 2]) -> RotoShape {
        let (x0, y0, x1, y1) = (a[0].min(b[0]), a[1].min(b[1]), a[0].max(b[0]), a[1].max(b[1]));
        let (cx, cy, rx, ry) = ((x0 + x1) / 2.0, (y0 + y1) / 2.0, (x1 - x0) / 2.0, (y1 - y0) / 2.0);
        let k = 0.552_284_8;
        let pt = |p: [f32; 2], tin: [f32; 2], tout: [f32; 2]| RotoPoint { p, tin, tout, ..Default::default() };
        let points = vec![
            pt([cx, y0], [-rx * k, 0.0], [rx * k, 0.0]),
            pt([x1, cy], [0.0, -ry * k], [0.0, ry * k]),
            pt([cx, y1], [rx * k, 0.0], [-rx * k, 0.0]),
            pt([x0, cy], [0.0, ry * k], [0.0, -ry * k]),
        ];
        RotoShape { points, closed: true, ..Default::default() }
    }

    /// A closed Bézier through a drawn path (image pixels): the path thinned to the points
    /// that keep it within `tolerance` pixels (Douglas-Peucker), with smooth tangents through
    /// them (Catmull-Rom). None for fewer than 3 points left.
    pub fn sketch(path: &[[f32; 2]], tolerance: f32) -> Option<RotoShape> {
        fn dp(path: &[[f32; 2]], tol: f32, keep: &mut Vec<bool>, a: usize, b: usize) {
            if b <= a + 1 {
                return;
            }
            let (pa, pb) = (path[a], path[b]);
            let d = [pb[0] - pa[0], pb[1] - pa[1]];
            let l = (d[0] * d[0] + d[1] * d[1]).sqrt();
            let mut best = (0.0f32, a);
            for (k, q) in path.iter().enumerate().take(b).skip(a + 1) {
                let v = [q[0] - pa[0], q[1] - pa[1]];
                let dist = if l > 1e-6 { (v[0] * d[1] - v[1] * d[0]).abs() / l } else { (v[0] * v[0] + v[1] * v[1]).sqrt() };
                if dist > best.0 {
                    best = (dist, k);
                }
            }
            if best.0 > tol {
                keep[best.1] = true;
                dp(path, tol, keep, a, best.1);
                dp(path, tol, keep, best.1, b);
            }
        }
        if path.len() < 3 {
            return None;
        }
        // split the closed loop at the point farthest from the start, so both halves thin well
        let far = (1..path.len())
            .max_by(|&i, &j| {
                let di = (path[i][0] - path[0][0]).powi(2) + (path[i][1] - path[0][1]).powi(2);
                let dj = (path[j][0] - path[0][0]).powi(2) + (path[j][1] - path[0][1]).powi(2);
                di.total_cmp(&dj)
            })
            .unwrap_or(0);
        let mut keep = vec![false; path.len()];
        keep[0] = true;
        keep[far] = true;
        dp(path, tolerance.max(0.1), &mut keep, 0, far);
        let mut closed_path = path.to_vec();
        closed_path.push(path[0]);
        let mut keep2 = keep.clone();
        keep2.push(true);
        dp(&closed_path, tolerance.max(0.1), &mut keep2, far, path.len());
        let pts: Vec<[f32; 2]> = path.iter().zip(&keep2).filter(|(_, k)| **k).map(|(p, _)| *p).collect();
        if pts.len() < 3 {
            return None;
        }
        let n = pts.len();
        let points = (0..n)
            .map(|i| {
                let (a, b) = (pts[(i + n - 1) % n], pts[(i + 1) % n]);
                let t = [(b[0] - a[0]) / 6.0, (b[1] - a[1]) / 6.0];
                RotoPoint { p: pts[i], tin: [-t[0], -t[1]], tout: t, ..Default::default() }
            })
            .collect();
        Some(RotoShape { points, closed: true, ..Default::default() })
    }
}

/// A 2D affine change of selected points (image pixels): x' = m · (x - pivot) + pivot + move.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Affine2 {
    pub m: [[f32; 2]; 2],
    pub pivot: [f32; 2],
    pub translate: [f32; 2],
}

impl Affine2 {
    pub fn identity() -> Self {
        Affine2 { m: [[1.0, 0.0], [0.0, 1.0]], pivot: [0.0; 2], translate: [0.0; 2] }
    }

    /// Rotation by `angle` (radians, clockwise on screen: image y points down) and scale
    /// `sx`, `sy` along the image axes, about `pivot`.
    pub fn about(pivot: [f32; 2], angle: f32, sx: f32, sy: f32) -> Self {
        let (s, c) = angle.sin_cos();
        Affine2 { m: [[c * sx, -s * sy], [s * sx, c * sy]], pivot, translate: [0.0; 2] }
    }

    /// The linear part on a vector (tangents, feather offsets).
    pub fn vector(&self, v: [f32; 2]) -> [f32; 2] {
        [self.m[0][0] * v[0] + self.m[0][1] * v[1], self.m[1][0] * v[0] + self.m[1][1] * v[1]]
    }

    pub fn point(&self, p: [f32; 2]) -> [f32; 2] {
        let v = self.vector([p[0] - self.pivot[0], p[1] - self.pivot[1]]);
        [v[0] + self.pivot[0] + self.translate[0], v[1] + self.pivot[1] + self.translate[1]]
    }

    /// A Roto point changed: position, tangents and feather offset follow.
    pub fn roto_point(&self, pt: &RotoPoint) -> RotoPoint {
        RotoPoint { p: self.point(pt.p), tin: self.vector(pt.tin), tout: self.vector(pt.tout), feather: self.vector(pt.feather), tension: pt.tension }
    }
}

/// Tool of a RotoPaint stroke.
#[derive(Clone, Copy, Debug, PartialEq, Eq, serde::Serialize, serde::Deserialize)]
pub enum PaintTool {
    /// Brush: paints the color (rgba).
    Paint,
    /// Clone stamp: copies the input shifted by `offset`.
    Clone,
    /// Eraser: restores the original image (erases the paint).
    Reveal,
    /// Dodge: brightens the image under the brush (`effect`: stops at full coverage).
    Dodge,
    /// Burn: darkens the image under the brush (`effect`: stops at full coverage).
    Burn,
    /// Blur: softens the image under the brush (`effect`: blur radius, image pixels).
    Blur,
    /// Sharpen: unsharp mask of the image under the brush (`effect`: blur radius of the mask).
    Sharpen,
    /// Smear: drags the image along the stroke (`effect`: how far behind it picks up, pixels).
    Smear,
}

impl PaintTool {
    /// Every tool, in the order the panel lists them.
    pub const ALL: [PaintTool; 8] =
        [PaintTool::Paint, PaintTool::Reveal, PaintTool::Clone, PaintTool::Blur, PaintTool::Sharpen, PaintTool::Smear, PaintTool::Dodge, PaintTool::Burn];

    /// Does the stroke read the image around its pixels (as the strokes before it left it)?
    /// Such a stroke starts a pass of its own (`rpaint_stage`).
    pub fn reads_below(self) -> bool {
        matches!(self, PaintTool::Clone | PaintTool::Blur | PaintTool::Sharpen | PaintTool::Smear)
    }

    /// The tool's number in the kernels (`k_rpaint`).
    pub fn code(self) -> u32 {
        match self {
            PaintTool::Paint => 0,
            PaintTool::Clone => 1,
            PaintTool::Reveal => 2,
            PaintTool::Dodge => 3,
            PaintTool::Burn => 4,
            PaintTool::Blur => 5,
            PaintTool::Sharpen => 6,
            PaintTool::Smear => 7,
        }
    }

    /// The `effect` a stroke of this tool uses when its own is 0 (or below): 1 stop, a blur
    /// radius of 6 px, a smear reach of the brush radius.
    pub fn default_effect(self, radius: f32) -> f32 {
        match self {
            PaintTool::Dodge | PaintTool::Burn => 1.0,
            PaintTool::Blur | PaintTool::Sharpen => 6.0,
            PaintTool::Smear => radius.max(1.0),
            _ => 0.0,
        }
    }
}

/// RotoPaint stroke: the path and brush settings are those of the mask brush.
#[derive(Clone, Debug, PartialEq, serde::Serialize, serde::Deserialize)]
pub struct PaintStroke {
    pub tool: PaintTool,
    pub stroke: Stroke,
    /// Brush color (linear, rgba).
    #[serde(default)]
    pub color: [f32; 4],
    /// Clone: the source is at the painted point + `offset` (image pixels).
    #[serde(default)]
    pub offset: [f32; 2],
    /// Frames the stroke shows on.
    #[serde(default, skip_serializing_if = "Lifetime::is_all")]
    pub lifetime: Lifetime,
    /// Dodge / Burn: stops; Blur / Sharpen: blur radius (image pixels); Smear: reach (image
    /// pixels). 0: the tool's default (`PaintTool::default_effect`). Absent from the file at 0.
    #[serde(default, skip_serializing_if = "is_zero_f32")]
    pub effect: f32,
}

fn is_zero_f32(v: &f32) -> bool {
    *v == 0.0
}

impl PaintStroke {
    /// The stroke's effect setting, its tool's default when it has none.
    pub fn effect_or_default(&self) -> f32 {
        if self.effect > 0.0 {
            self.effect
        } else {
            self.tool.default_effect(self.stroke.radius)
        }
    }

    /// Smear: for each dab of `dabs` (in path order), where it picks the image up from, as an
    /// offset from the dab (image pixels): `reach` back along the local direction of the
    /// stroke, measured over the dabs a few steps behind (the first ones look ahead).
    pub fn smear_offsets(dabs: &[[f32; 2]], reach: f32) -> Vec<[f32; 2]> {
        const BACK: usize = 8;
        (0..dabs.len())
            .map(|k| {
                let (a, b) = if k >= 1 { (dabs[k.saturating_sub(BACK)], dabs[k]) } else { (dabs[0], dabs[(BACK).min(dabs.len() - 1)]) };
                let d = [b[0] - a[0], b[1] - a[1]];
                let l = (d[0] * d[0] + d[1] * d[1]).sqrt();
                if l > 1e-6 {
                    [-d[0] / l * reach, -d[1] / l * reach]
                } else {
                    [0.0, 0.0]
                }
            })
            .collect()
    }
}

// ---------------------------------------------------------------- glow --

/// Ratio between a Blur's "size" and the standard deviation of its Gaussian
/// (size = full width at half maximum): 2.355.
pub const FWHM_PER_SIGMA: f32 = 2.354_82;
/// Flare veil in the viewer: σ (pixels of the displayed level) up to which an octave stays at the
/// displayed level (blur of radius 3.6 σ ≤ one tile).
const VEIL_FINE_SIGMA: f32 = 70.0;

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, serde::Serialize, serde::Deserialize)]
pub enum GlowMerge {
    #[default]
    Plus,
    Screen,
    Hypot,
}

/// Port of GearGlow (v1.1.1): highlight extraction by max(R, G, B) with a
/// relative soft threshold, up to 7 octaves of Gaussian blur (size × 1…64) weighted by the
/// falloff, tint towards the wide octaves (chroma), plus / screen / hypot blend.
#[derive(Clone, Debug, PartialEq, serde::Serialize, serde::Deserialize)]
#[serde(default)]
pub struct GlowParams {
    pub threshold: f32,
    pub knee: f32,
    pub saturation: f32,
    pub size: f32,
    pub falloff: f32,
    pub octaves: u32,
    pub intensity: f32,
    pub tint: [f32; 3],
    pub chroma: f32,
    pub merge: GlowMerge,
    /// "Glow only" view: the glow alone, without the source.
    pub glow_only: bool,
    pub mix: f32,
    pub mask_invert: bool,
}

impl Default for GlowParams {
    fn default() -> Self {
        GlowParams {
            threshold: 0.8,
            knee: 0.6,
            saturation: 1.0,
            size: 3.0,
            falloff: 0.55,
            octaves: 7,
            intensity: 1.0,
            tint: [1.0, 0.85, 0.65],
            chroma: 0.35,
            merge: GlowMerge::Plus,
            glow_only: false,
            mix: 1.0,
            mask_invert: false,
        }
    }
}

/// GearGlow factory presets.
pub const GLOW_PRESETS: [&str; 4] = ["Default", "Soft Bloom", "Tight Halo", "Cool Bloom"];

impl GlowParams {
    pub fn preset(name: &str) -> GlowParams {
        let mut p = GlowParams::default();
        match name {
            "Soft Bloom" => {
                p.threshold = 0.6;
                p.knee = 1.0;
                p.falloff = 0.7;
                p.chroma = 0.2;
            }
            "Tight Halo" => {
                p.size = 1.5;
                p.falloff = 0.35;
                p.octaves = 5;
                p.intensity = 1.2;
                p.chroma = 0.15;
            }
            "Cool Bloom" => {
                p.falloff = 0.6;
                p.chroma = 0.5;
                p.tint = [0.75, 0.85, 1.0];
            }
            _ => {}
        }
        p
    }

    pub fn octave_count(&self) -> u32 {
        self.octaves.clamp(1, 7)
    }

    /// RGB weights of octave k (normalized falloff × drift towards the tint), without the intensity.
    pub fn octave_rgb(&self, k: u32) -> [f32; 3] {
        let n = self.octave_count();
        let f = self.falloff;
        let w = if f > 0.999 { 1.0 / n as f32 } else { f.powi(k as i32) * (1.0 - f) / (1.0 - f.powi(n as i32)) };
        let t = if n > 1 { k as f32 / (n - 1) as f32 } else { 0.0 };
        [0, 1, 2].map(|c| w * (1.0 + (self.tint[c] - 1.0) * self.chroma * t))
    }

    /// Standard deviation (level-0 pixels) of the blur of octave k: Blur of size × 2^k.
    pub fn sigma(&self, k: u32) -> f32 {
        self.size.max(0.0) * (1u32 << k) as f32 / FWHM_PER_SIGMA
    }
}

/// One blur octave (Glow or GearFlare veil): level, σ, extraction and cache keys.
#[derive(Clone, Copy)]
struct OctPlan {
    k: u32,
    lk: u32,
    sx: f32,
    sy: f32,
    ebase: u32,
    ehash: u64,
    bhash: u64,
    ex: [f32; 4],
}

impl OctPlan {
    /// Each reduction includes all the levels below it down to the extraction base.
    /// The caller pins those tiles for the remainder of this Write. Walk only the new
    /// part of the pyramid when another blur octave uses the same extraction.
    fn new_levels(&self, through: &mut HashMap<(u64, u32), u32>) -> std::ops::RangeInclusive<u32> {
        let last = through.entry((self.ehash, self.ebase)).or_insert(self.ebase);
        let first = *last + 1;
        *last = (*last).max(self.lk);
        first..=self.lk
    }
}

#[cfg(test)]
mod exact_reductions {
    use super::{HashMap, OctPlan};

    fn plan(ehash: u64, ebase: u32, lk: u32) -> OctPlan {
        OctPlan { k: 0, lk, sx: 1.0, sy: 1.0, ebase, ehash, bhash: 0, ex: [0.0; 4] }
    }

    #[test]
    fn only_a_shared_pinned_prefix_is_skipped() {
        let mut through = HashMap::new();
        let mut levels = |key, base, end| plan(key, base, end).new_levels(&mut through).collect::<Vec<_>>();
        assert_eq!(levels(10, 0, 3), [1, 2, 3]);
        assert!(levels(10, 0, 3).is_empty());
        assert!(levels(10, 0, 2).is_empty());
        assert_eq!(levels(10, 2, 5), [3, 4, 5]);
        assert_eq!(levels(11, 0, 2), [1, 2]);
        assert_eq!(levels(10, 0, 5), [4, 5]);
        // A new node or frame starts with no assumptions about the cache.
        assert_eq!(plan(10, 0, 3).new_levels(&mut HashMap::new()).collect::<Vec<_>>(), [1, 2, 3]);
    }

    #[test]
    fn two_five_octave_glows_prepare_twelve_levels_instead_of_forty() {
        let mut visits = 0;
        let mut unique = 0;
        for start in [1, 3] {
            let mut through = HashMap::new();
            for level in start..start + 5 {
                visits += level;
                unique += plan(5, 0, level).new_levels(&mut through).count();
            }
        }
        assert_eq!((visits, unique), (40, 12));
    }
}

fn hash_words(words: &[u64]) -> u64 {
    let mut h = blake3::Hasher::new();
    for w in words {
        h.update(&w.to_le_bytes());
    }
    u64::from_le_bytes(h.finalize().as_bytes()[..8].try_into().unwrap())
}

// ------------------------------------------------------------ datamask --

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, serde::Serialize, serde::Deserialize)]
pub enum DataShape {
    #[default]
    Sphere,
    Cube,
    /// Gradient along a 3D axis, from `pos` (0) to `end` (1), Ramp profiles and midpoint
    /// (formerly Ramp_P): anchored to the world, it does not slide when the camera moves.
    Gradient,
}

/// 3D mask from a data pass (P, N…), port of the Gear DataMask gizmo:
/// a sphere or a cube placed (position, size, rotation) in the pass's space.
#[derive(Clone, Debug, PartialEq, serde::Serialize, serde::Deserialize)]
#[serde(default)]
pub struct DataMaskParams {
    /// Layer read from the data input (P by default, N for an orientation mask).
    pub layer: String,
    pub shape: DataShape,
    pub rmin: f32,
    pub rmax: f32,
    /// Mask threshold: above it, the mask is 1 (the gizmo's "maximum" Clamp).
    pub threshold: f32,
    pub pos: [f32; 3],
    pub size: [f32; 3],
    /// Rotation in degrees, ZXY order (matrix Ry·Rx·Rz).
    pub rotate: [f32; 3],
    /// "Alpha to RGB": rgb = alpha; otherwise rgb = local coordinates.
    pub alpha_to_rgb: bool,
    /// Mask edge cleanup (Dilate 1 px where the mask is partial), like the gizmo.
    pub filter: bool,
    pub invert_mask: bool,
    /// Gradient: end (1), profile, midpoint; clicked pixels for the start and end (markers).
    pub end: [f32; 3],
    pub interp: RampInterp,
    pub midpoint: f32,
    pub pick0: Option<[f32; 2]>,
    pub pick1: Option<[f32; 2]>,
}

impl Default for DataMaskParams {
    fn default() -> Self {
        DataMaskParams {
            layer: "P".into(),
            shape: DataShape::Sphere,
            rmin: 0.0,
            rmax: 1.0,
            threshold: 1.0,
            pos: [0.0; 3],
            size: [1.0; 3],
            rotate: [0.0; 3],
            alpha_to_rgb: true,
            filter: true,
            invert_mask: false,
            end: [0.0, 1.0, 0.0],
            interp: RampInterp::Linear,
            midpoint: 0.5,
            pick0: None,
            pick1: None,
        }
    }
}

impl DataMaskParams {
    /// Rotation matrix (rows), identical to an Axis world_matrix in ZXY order.
    pub fn rotation(&self) -> [[f32; 3]; 3] {
        let (rx, ry, rz) = (self.rotate[0].to_radians(), self.rotate[1].to_radians(), self.rotate[2].to_radians());
        let mx = [[1.0, 0.0, 0.0], [0.0, rx.cos(), -rx.sin()], [0.0, rx.sin(), rx.cos()]];
        let my = [[ry.cos(), 0.0, ry.sin()], [0.0, 1.0, 0.0], [-ry.sin(), 0.0, ry.cos()]];
        let mz = [[rz.cos(), -rz.sin(), 0.0], [rz.sin(), rz.cos(), 0.0], [0.0, 0.0, 1.0]];
        let mul = |a: [[f32; 3]; 3], b: [[f32; 3]; 3]| {
            let mut c = [[0.0f32; 3]; 3];
            for i in 0..3 {
                for j in 0..3 {
                    c[i][j] = (0..3).map(|k| a[i][k] * b[k][j]).sum();
                }
            }
            c
        };
        mul(mul(my, mx), mz)
    }

    /// Block read by `k_datamask` from the aux buffer.
    pub fn pack(&self) -> Vec<f32> {
        let mut v = vec![
            match self.shape {
                DataShape::Sphere => 0.0,
                DataShape::Cube => 1.0,
                DataShape::Gradient => 2.0,
            },
            self.rmin,
            self.rmax,
            self.threshold,
            self.invert_mask as u8 as f32,
            self.alpha_to_rgb as u8 as f32,
            self.filter as u8 as f32,
        ];
        v.extend(self.pos);
        v.extend(self.size);
        v.extend(self.rotation().iter().flatten());
        // 22-24 gradient end, 25 profile, 26 midpoint
        v.extend(self.end);
        v.push(match self.interp {
            RampInterp::Linear => 0.0,
            RampInterp::Smooth => 1.0,
            RampInterp::Smooth0 => 2.0,
            RampInterp::Smooth1 => 3.0,
        });
        v.push(self.midpoint);
        v
    }
}

// ---------------------------------------------------------------- ramp --

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, serde::Serialize, serde::Deserialize)]
pub enum RampShape {
    #[default]
    Linear,
    /// Center at p0, radius |p1 - p0|.
    Radial,
    /// Free form ("Free-form", like Illustrator): colored points, each with its own size,
    /// standalone (`FreeMode::Points`) or joined by a line (`FreeMode::Lines`).
    Path,
}

/// Free form: color blobs around the points, or a line through the points.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, serde::Serialize, serde::Deserialize)]
pub enum FreeMode {
    /// Line (straight or curved) through the points: each pixel takes the color of
    /// the nearest spot on the line.
    #[default]
    Lines,
    /// Points only: each pixel takes the color of the nearest point (distance relative
    /// to each point's size).
    Points,
}

/// Default size of a free-form point (image pixels): with all points at this
/// size, the result is the one from before per-point sizes.
pub const RAMP_SPREAD_REF: f32 = 200.0;

/// Point of a path gradient: position (image pixels), color, corner or curve.
#[derive(Clone, Debug, PartialEq, serde::Serialize, serde::Deserialize)]
#[serde(default)]
pub struct RampPoint {
    pub p: [f32; 2],
    pub color: [f32; 4],
    /// Curve (smooth tangent) rather than corner.
    pub smooth: bool,
    /// Size (radius in image pixels): reach of the point's color against its neighbors; with
    /// fade, the color fades out at this distance.
    pub spread: f32,
}

impl Default for RampPoint {
    fn default() -> Self {
        RampPoint { p: [0.0, 0.0], color: [1.0, 1.0, 1.0, 1.0], smooth: false, spread: RAMP_SPREAD_REF }
    }
}

/// Gradient profile (Ramp).
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, serde::Serialize, serde::Deserialize)]
pub enum RampInterp {
    #[default]
    Linear,
    /// Smooth at both ends.
    Smooth,
    /// Smooth at the start.
    Smooth0,
    /// Smooth at the end.
    Smooth1,
}

/// Gradient between p0 (color 0) and p1 (color 1), in level-0 image pixels.
#[derive(Clone, Debug, PartialEq, serde::Serialize, serde::Deserialize)]
#[serde(default)]
pub struct RampParams {
    pub shape: RampShape,
    pub p0: [f32; 2],
    pub p1: [f32; 2],
    pub interp: RampInterp,
    /// Position (0..1 from p0 to p1) where the gradient is at 50 % (its midpoint).
    pub midpoint: f32,
    /// Linear rgba colors (not premultiplied).
    pub color0: [f32; 4],
    pub color1: [f32; 4],
    /// Points of the path gradient (Path shape), in order.
    pub points: Vec<RampPoint>,
    /// Free form: smooth transition (everything weighs, closer = stronger) rather than sharp
    /// (color of the nearest spot).
    pub soft: bool,
    /// Free form: points only or line.
    pub free_mode: FreeMode,
    /// Free form: beyond the point size, the color fades out (otherwise it continues
    /// up to the edge of the image).
    pub fade: bool,
}

impl Default for RampParams {
    fn default() -> Self {
        RampParams {
            shape: RampShape::Linear,
            p0: [0.0, 0.0],
            p1: [0.0, 0.0],
            interp: RampInterp::Linear,
            midpoint: 0.5,
            color0: [0.0, 0.0, 0.0, 0.0],
            color1: [1.0, 1.0, 1.0, 1.0],
            points: Vec::new(),
            soft: false,
            free_mode: FreeMode::Lines,
            fade: false,
        }
    }
}

impl RampParams {
    /// Profile: position t (0 at p0, 1 at p1) → value 0..1. The shader has an exact copy of it.
    pub fn profile(&self, t: f32) -> f32 {
        let mut t = t.clamp(0.0, 1.0);
        let m = self.midpoint.clamp(0.01, 0.99);
        if (m - 0.5).abs() > 1e-4 && t > 0.0 {
            t = t.powf(0.5f32.ln() / m.ln());
        }
        match self.interp {
            RampInterp::Linear => t,
            RampInterp::Smooth => t * t * (3.0 - 2.0 * t),
            RampInterp::Smooth0 => t * t,
            RampInterp::Smooth1 => 1.0 - (1.0 - t) * (1.0 - t),
        }
    }

    /// Parameters of the `k_ramp` kernel (Job.p).
    /// Vertices sent to the kernel (x, y, r, g, b, a, size): the flattened line, or the points alone.
    pub fn free_vertices(&self) -> Vec<[f32; 7]> {
        match self.free_mode {
            FreeMode::Lines => self.path_polyline(),
            FreeMode::Points => self.points.iter().map(|q| [q.p[0], q.p[1], q.color[0], q.color[1], q.color[2], q.color[3], q.spread.max(1.0)]).collect(),
        }
    }

    /// Flattened path (image pixels): vertices (x, y, r, g, b, a, size); between two points,
    /// color interpolated according to the profile (linear, smooth…), size linearly. Corners: straight
    /// segments; curves: Bézier with Catmull-Rom tangents.
    pub fn path_polyline(&self) -> Vec<[f32; 7]> {
        let pts = &self.points;
        let n = pts.len();
        let mut out = Vec::new();
        if n == 0 {
            return out;
        }
        if n == 1 {
            let q = &pts[0];
            return vec![[q.p[0], q.p[1], q.color[0], q.color[1], q.color[2], q.color[3], q.spread.max(1.0)]];
        }
        let tan = |i: usize| -> [f32; 2] {
            if !pts[i].smooth {
                return [0.0, 0.0];
            }
            let a = pts[i.saturating_sub(1)].p;
            let b = pts[(i + 1).min(n - 1)].p;
            [(b[0] - a[0]) * 0.5, (b[1] - a[1]) * 0.5]
        };
        for i in 0..n - 1 {
            let (a, b) = (&pts[i], &pts[i + 1]);
            let (ta, tb) = (tan(i), tan(i + 1));
            let c1 = [a.p[0] + ta[0] / 3.0, a.p[1] + ta[1] / 3.0];
            let c2 = [b.p[0] - tb[0] / 3.0, b.p[1] - tb[1] / 3.0];
            let steps = if a.smooth || b.smooth || self.soft { 48 } else { 1 };
            for s in 0..=steps {
                if s == 0 && i > 0 {
                    continue;
                }
                let u = s as f32 / steps as f32;
                let v = 1.0 - u;
                let x = v * v * v * a.p[0] + 3.0 * v * v * u * c1[0] + 3.0 * v * u * u * c2[0] + u * u * u * b.p[0];
                let y = v * v * v * a.p[1] + 3.0 * v * v * u * c1[1] + 3.0 * v * u * u * c2[1] + u * u * u * b.p[1];
                let k = self.profile(u);
                let c: Vec<f32> = (0..4).map(|ch| a.color[ch] + (b.color[ch] - a.color[ch]) * k).collect();
                let r = a.spread.max(1.0) + (b.spread.max(1.0) - a.spread.max(1.0)) * u;
                out.push([x, y, c[0], c[1], c[2], c[3], r]);
            }
        }
        out
    }

    pub fn job_params(&self) -> [f32; 16] {
        let mut p = [0.0f32; 16];
        p[..4].copy_from_slice(&[self.p0[0], self.p0[1], self.p1[0], self.p1[1]]);
        p[4] = match self.shape {
            RampShape::Linear => 0.0,
            RampShape::Radial => 1.0,
            RampShape::Path => 2.0,
        };
        p[5] = match self.interp {
            RampInterp::Linear => 0.0,
            RampInterp::Smooth => 1.0,
            RampInterp::Smooth0 => 2.0,
            RampInterp::Smooth1 => 3.0,
        };
        p[6] = self.midpoint;
        p[7..11].copy_from_slice(&self.color0);
        p[11..15].copy_from_slice(&self.color1);
        // flags: 1 smooth transition, 2 points only, 4 fade
        p[15] = (self.soft as u32 + 2 * (self.free_mode == FreeMode::Points) as u32 + 4 * self.fade as u32) as f32;
        p
    }
}

// --------------------------------------------------------------- grade --

/// Settings of the in-house Grade, taken from GearGrading:
/// same settings, same ranges, same formulas as the studio's GearGrading tool.
#[derive(Clone, Debug, PartialEq, serde::Serialize, serde::Deserialize)]
#[serde(default)]
pub struct GradeParams {
    // Tone
    pub exposure: f32,
    pub exposure_rgb: [f32; 3],
    pub whites: f32,
    pub midtone: f32,
    pub shadows: f32,
    pub blacks: f32,
    // Contrast
    pub contrast: f32,
    pub contrast_rgb: [f32; 3],
    pub contrast_pivot: f32,
    // White Balance
    pub temperature: f32,
    pub tint: f32,
    // global HSL + Color Mixer (8 ranges × hue / saturation / luminance)
    pub hue: f32,
    pub saturation: f32,
    pub luminosity: f32,
    pub mixer: [[f32; 3]; 8],
    // Color Balance: master, amounts (sha, mid, hig), RGB per zone
    pub cb_master: f32,
    pub cb_amount: [f32; 3],
    pub cb: [[f32; 3]; 3],
    // HDR Balance (zones in log, HDR-safe)
    pub hdrb_master: f32,
    pub hdrb_amount: [f32; 3],
    pub hdrb: [[f32; 3]; 3],
    // Color Grading (wheels): shadows, midtones, highlights, global × (hue °, sat, lum)
    pub wheels: [[f32; 3]; 4],
    pub wheels_balance: f32,
    pub vibrance: f32,
    // ACEScg reference
    pub midgrey: f32,
    pub luma: [f32; 3],
    // Mask & Mix
    pub mix: f32,
    pub mask_invert: bool,
    // Parametric tone curve (GearGrading): shadows, darks, lights, highlights, in stops
    pub curve_pc: [f32; 4],
    // Detail: texture, clarity, dehaze (unsharp mask in log2), and the size of their blur
    // (full width at half maximum, full-resolution pixels, like a Blur's size)
    pub detail: [f32; 3],
    pub detail_size: [f32; 3],
    // Volumes: relief of the light at two scales, small shapes and large ones, the sizes that
    // part them (as a Blur's size), and how much the bright areas are spared
    pub volumes: [f32; 2],
    pub volumes_size: [f32; 2],
    pub volumes_protect: f32,
    // Highlight rolloff: the last step. Above the threshold the light climbs slower and slower
    // towards 1 and never cuts; below it nothing changes. Amount (0: off), threshold, how long it
    // stays close to the input, how much very strong lights go white, how much the hue is kept
    pub rolloff: f32,
    pub rolloff_start: f32,
    pub rolloff_firmness: f32,
    pub rolloff_whiten: f32,
    pub rolloff_hue: f32,
    // Black & White: weighted sum of r, g, b
    pub bw: bool,
    pub bw_weights: [f32; 3],
    // Post-crop vignette: amount, midpoint, roundness, feather, highlight protection, centre
    // (0..1 of the image, from the bottom left)
    pub vig_amount: f32,
    pub vig_midpoint: f32,
    pub vig_roundness: f32,
    pub vig_feather: f32,
    pub vig_highlights: f32,
    pub vig_center: [f32; 2],
    // How the global HSL and the Color Mixer compute (scenes made before the perceptual mode
    // existed keep the classic one, see `migrate`)
    pub mixer_mode: MixerMode,
}

/// How the global HSL and the Color Mixer of a Grade compute.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, serde::Serialize, serde::Deserialize)]
pub enum MixerMode {
    /// GearGrading's formulas: HLS hues of the working space, saturation as a distance from the
    /// luminance × (1 + s), with nothing to hold it back at the edge of the colours.
    Classic,
    /// In OKLCh: ranges centred on the hue of the colour they name, saturation ×2^s that slows
    /// down before the edge of the Rec.709 colours (`op_mixer_ok`, color_ops.wgsl).
    #[default]
    Perceptual,
}

impl MixerMode {
    pub const ALL: [MixerMode; 2] = [MixerMode::Perceptual, MixerMode::Classic];

    pub fn name(self) -> &'static str {
        match self {
            MixerMode::Classic => "Classic",
            MixerMode::Perceptual => "Perceptual",
        }
    }
}

pub const MIXER_COLORS: [&str; 8] = ["Red", "Orange", "Yellow", "Green", "Aqua", "Blue", "Purple", "Magenta"];

impl Default for GradeParams {
    fn default() -> Self {
        GradeParams {
            exposure: 0.0,
            exposure_rgb: [0.0; 3],
            whites: 0.0,
            midtone: 0.0,
            shadows: 0.0,
            blacks: 0.0,
            contrast: 0.0,
            contrast_rgb: [0.0; 3],
            contrast_pivot: 0.18,
            temperature: 6500.0,
            tint: 0.0,
            hue: 0.0,
            saturation: 0.0,
            luminosity: 0.0,
            mixer: [[0.0; 3]; 8],
            cb_master: 1.0,
            cb_amount: [1.0; 3],
            cb: [[0.0; 3]; 3],
            hdrb_master: 1.0,
            hdrb_amount: [1.0; 3],
            hdrb: [[0.0; 3]; 3],
            wheels: [[0.0; 3]; 4],
            wheels_balance: 0.0,
            vibrance: 0.0,
            midgrey: 0.18,
            luma: [0.272229, 0.674082, 0.053690],
            mix: 1.0,
            mask_invert: false,
            curve_pc: [0.0; 4],
            detail: [0.0; 3],
            detail_size: [14.0, 5.0, 8.0],
            volumes: [0.0; 2],
            volumes_size: [14.0, 130.0],
            volumes_protect: 0.85,
            rolloff: 0.0,
            rolloff_start: 0.7,
            rolloff_firmness: 1.7,
            rolloff_whiten: 0.22,
            rolloff_hue: 0.15,
            bw: false,
            bw_weights: [0.272229, 0.674082, 0.053690],
            vig_amount: 0.0,
            vig_midpoint: 0.5,
            vig_roundness: 0.0,
            vig_feather: 0.5,
            vig_highlights: 0.0,
            vig_center: [0.5, 0.5],
            mixer_mode: MixerMode::Perceptual,
        }
    }
}

impl GradeParams {
    /// Order read by `k_cgrade` (kernels.wgsl): do not change one without the other.
    pub fn pack(&self) -> Vec<f32> {
        let mut v = vec![self.exposure];
        v.extend(self.exposure_rgb);
        v.extend([self.whites, self.midtone, self.shadows, self.blacks]); // 4..7
        v.push(self.contrast); // 8
        v.extend(self.contrast_rgb); // 9..11
        v.push(self.contrast_pivot); // 12
        v.extend([self.temperature, self.tint]); // 13, 14
        v.extend(self.curve_pc); // 15..18: parametric tone curve
        v.extend([self.hue, self.saturation, self.luminosity]); // 19..21
        v.extend(self.mixer.iter().flatten()); // 22..45
        v.push(self.cb_master); // 46
        v.extend(self.cb_amount); // 47..49
        v.extend(self.cb.iter().flatten()); // 50..58
        v.push(self.hdrb_master); // 59
        v.extend(self.hdrb_amount); // 60..62
        v.extend(self.hdrb.iter().flatten()); // 63..71
        v.extend(self.wheels.iter().flatten()); // 72..83
        v.extend([self.wheels_balance, self.vibrance, self.midgrey]); // 84..86
        v.extend(self.luma); // 87..89
        v.push(self.bw as u32 as f32); // 90
        v.extend(self.bw_weights); // 91..93
        v.extend([self.vig_amount, self.vig_midpoint, self.vig_roundness, self.vig_feather, self.vig_highlights]); // 94..98
        v.extend(self.vig_center); // 99, 100
        v.extend(self.detail); // 101..103
        v.push((self.mixer_mode == MixerMode::Perceptual) as u32 as f32); // 104
        v.extend(self.volumes); // 105, 106
        v.push(self.volumes_protect); // 107
        v.extend([self.rolloff, self.rolloff_start, self.rolloff_firmness, self.rolloff_whiten, self.rolloff_hue]); // 108..112
        v
    }

    /// Detail (texture, clarity, dehaze) used: the node needs the blurs of its input.
    pub fn has_detail(&self) -> bool {
        self.detail.iter().any(|&d| d != 0.0)
    }
}

/// Reads a RON scene (or a copy of nodes, `T`); an old name of the classic Grade (unknown
/// variant ending in "Grade") is replaced by GradeClassic, a node type this build does not
/// know becomes an `Unknown` node holding its text, then reading resumes.
fn parse_renamed<T: serde::de::DeserializeOwned>(text: &str) -> anyhow::Result<T> {
    let mut text = std::borrow::Cow::Borrowed(text);
    for _ in 0..100_000 {
        match ron::from_str::<T>(&text) {
            Ok(g) => return Ok(g),
            Err(ron::error::SpannedError { code: ron::Error::NoSuchEnumVariant { expected, found, .. }, position }) => {
                if found != "GradeClassic" && found.ends_with("Grade") && expected.contains(&"GradeClassic") {
                    text = std::borrow::Cow::Owned(text.replace(&format!("{found}("), "GradeClassic("));
                } else if expected.contains(&"Read") && expected.contains(&"Unknown") {
                    match wrap_unknown_kind(&text, position, &found) {
                        Some(t) => text = std::borrow::Cow::Owned(t),
                        None => anyhow::bail!("{}:{}: unknown node type {found}", position.line, position.col),
                    }
                } else {
                    anyhow::bail!("{}:{}: unknown value {found}", position.line, position.col);
                }
            }
            Err(e) => return Err(e.into()),
        }
    }
    Ok(ron::from_str(&text)?)
}

/// Brings a scene read from file format `from` to the current one (`FORMAT_VERSION`). Each
/// change of the format that needs one adds its step here, run in order. Format 0 (scenes
/// written before the version was) needs nothing beyond the conversions every scene goes
/// through in `Graph::from_ron_str` (old Grade, missing identifiers). A scene of a newer format
/// is read as it is: its unknown fields are ignored, its unknown node types kept as `Unknown`.
pub fn migrate(g: &mut Graph, from: u32) {
    for n in g.nodes.iter_mut().flatten() {
        migrate_kind(&mut n.kind, from);
    }
}

/// `migrate` for one node (a scene's, or one pasted from a copy or a toolset of format `from`).
fn migrate_kind(kind: &mut NodeKind, from: u32) {
    if from < 1 {
        // 0 → 1: the first OCIO node (scenes without a version) never unpremultiplied around
        // its transform; the option exists since, on by default for new nodes
        if let NodeKind::Ocio(op) = kind {
            op.unpremult = false;
        }
    }
    if from < 2 {
        // 1 → 2: the global HSL and the Color Mixer compute in OKLCh by default; the Grades and
        // Color nodes of older scenes keep the formulas they were set with
        match kind {
            NodeKind::ColorGrade(gp) => gp.mixer_mode = MixerMode::Classic,
            NodeKind::ColorOp(cp) => cp.grade.mixer_mode = MixerMode::Classic,
            _ => {}
        }
    }
}

/// An unknown node whose type this build knows after all (copied from a newer Gear Comp that kept
/// it as unknown, or read again): its real kind; otherwise the unknown node with its input count.
fn known_kind(kind: NodeKind, inputs: usize) -> NodeKind {
    // the GradeWheel of earlier test builds: now the GradeClassic's wheels
    #[derive(serde::Deserialize)]
    enum Former {
        GradeWheel(GradeWheelParams),
    }
    match kind {
        NodeKind::Unknown { kind, ron, .. } if kind == "GradeWheel" => match ron::from_str::<Former>(&ron) {
            Ok(Former::GradeWheel(w)) => NodeKind::GradeClassic(Box::new(w.to_classic())),
            Err(_) => NodeKind::Unknown { kind, ron, inputs },
        },
        NodeKind::Unknown { kind, ron, .. } => match parse_renamed::<NodeKind>(&ron) {
            Ok(k) if !matches!(k, NodeKind::Unknown { .. }) => k,
            _ => NodeKind::Unknown { kind, ron, inputs },
        },
        k => k,
    }
}

/// End (byte index) of the RON value starting at `start`: an identifier with what follows it in
/// brackets, a string, a number…
fn ron_value_end(t: &str, start: usize) -> Option<usize> {
    let b = t.as_bytes();
    let mut i = start;
    while i < b.len() && (b[i].is_ascii_alphanumeric() || b[i] == b'_') {
        i += 1;
    }
    let mut j = i;
    while j < b.len() && b[j].is_ascii_whitespace() {
        j += 1;
    }
    if j >= b.len() || !matches!(b[j], b'(' | b'[' | b'{') {
        return Some(i);
    }
    let mut depth = 0usize;
    while j < b.len() {
        match b[j] {
            b'(' | b'[' | b'{' => depth += 1,
            b')' | b']' | b'}' => {
                depth -= 1;
                if depth == 0 {
                    return Some(j + 1);
                }
            }
            b'"' => {
                j += 1;
                while j < b.len() && b[j] != b'"' {
                    j += if b[j] == b'\\' { 2 } else { 1 };
                }
            }
            // raw string r"…" / r#"…"#
            b'r' if matches!(b.get(j + 1), Some(b'"' | b'#')) && (j == 0 || !(b[j - 1].is_ascii_alphanumeric() || b[j - 1] == b'_')) => {
                let hashes = b[j + 1..].iter().take_while(|c| **c == b'#').count();
                let close = format!("\"{}", "#".repeat(hashes));
                let open = j + 1 + hashes + 1;
                j = open + t.get(open..)?.find(&close)? + close.len() - 1;
            }
            _ => {}
        }
        j += 1;
    }
    None
}

/// The scene text with the node kind `found` (unknown to this build) at `pos` replaced by an
/// `Unknown` node holding its text.
fn wrap_unknown_kind(t: &str, pos: ron::error::Position, found: &str) -> Option<String> {
    // byte index of the error position (line and column count from 1, the column in characters)
    let line_start = if pos.line <= 1 { 0 } else { t.match_indices('\n').nth(pos.line - 2)?.0 + 1 };
    let line = &t[line_start..];
    let col = line.char_indices().nth(pos.col.saturating_sub(1)).map(|(i, _)| line_start + i).unwrap_or(t.len());
    // the last occurrence of the name, as a value of a `kind:` field, starting before the position
    let ident = |c: u8| c.is_ascii_alphanumeric() || c == b'_';
    let b = t.as_bytes();
    let start = t[..col.min(t.len())]
        .match_indices(found)
        .map(|(i, _)| i)
        .filter(|&i| (i == 0 || !ident(b[i - 1])) && b.get(i + found.len()).is_none_or(|c| !ident(*c)))
        .filter(|&i| t[..i].trim_end().ends_with("kind:"))
        .last()
        .or_else(|| {
            // position before the name: the first occurrence after it
            t[col.min(t.len())..].match_indices(found).map(|(i, _)| col + i).find(|&i| t[..i].trim_end().ends_with("kind:"))
        })?;
    let end = ron_value_end(t, start)?;
    let raw = &t[start..end];
    let q = |s: &str| ron::to_string(s).ok();
    Some(format!("{}Unknown(kind:{},ron:{}){}", &t[..start], q(found)?, q(raw)?, &t[end..]))
}

// --------------------------------------------------------------- graph --

/// What a sequence Read shows for a frame missing from its files (a gap in the numbers, or a
/// file that cannot be read).
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, serde::Serialize, serde::Deserialize)]
#[serde(rename_all = "lowercase")]
pub enum MissingFrame {
    /// The frame before it (else the one after), as Gear Comp always did.
    #[default]
    Hold,
    /// The nearest frame present (the earlier one when two are as near).
    Nearest,
    /// Transparent black.
    Black,
    /// Black, and the frame counts as an error (`Engine::frame_errors`): a farm render fails.
    Error,
}

/// What a sequence or clip Read shows before its first frame or after its last one.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, serde::Serialize, serde::Deserialize)]
#[serde(rename_all = "lowercase")]
pub enum OutOfRange {
    /// The first (last) frame, as Gear Comp always did.
    #[default]
    Hold,
    /// The range again from its start.
    Loop,
    /// Back and forth (1 2 3 2 1 2 3…).
    Bounce,
    /// Transparent black.
    Black,
}

fn is_default<T: Default + PartialEq>(v: &T) -> bool {
    *v == T::default()
}

/// What a sequence or clip Read shows at a timeline frame (`Engine::read_frame`).
#[derive(Clone, Debug, PartialEq)]
pub struct ReadFrame {
    /// The Read's path, resolved (a pattern for a sequence; for a numbered pattern of a format
    /// plugin's files, the file its clip opens from, `want` then a frame of that clip).
    pub pattern: String,
    pub video: bool,
    /// Frame of its files wanted there (None: black, outside its range).
    pub want: Option<i32>,
    /// That frame is not among the files found (or the sequence has none).
    pub missing: bool,
    /// Frame shown instead of a missing one (None: black).
    pub substitute: Option<i32>,
    pub rule: MissingFrame,
}

impl ReadFrame {
    /// Frame of the files shown, as far as the folder listing tells (None: black).
    pub fn shown(&self) -> Option<i32> {
        if self.missing {
            self.substitute
        } else {
            self.want
        }
    }

    /// File of frame `f` (the clip itself for a video).
    pub fn file(&self, f: i32) -> String {
        if self.video {
            self.pattern.clone()
        } else {
            seq::frame_path(&self.pattern, f)
        }
    }
}

/// The frame of its files a Read shows at a frame of its range, with the out-of-range rule
/// (`a..=b`: the Read's frames; None: black). `f` in 64 bits: a frame less an offset typed near
/// the 32-bit limits is past them.
pub fn out_of_range_frame(f: impl Into<i64>, a: i32, b: i32, before: OutOfRange, after: OutOfRange) -> Option<i32> {
    // (counted in 64 bits: a range wider than 2^31 frames wrapped around, and a bounce over
    // exactly 2^31 + 1 frames divided by 0)
    let (f, a, b) = (f.into(), a as i64, b as i64);
    if (a..=b).contains(&f) {
        return Some(f as i32);
    }
    let rule = if f < a { before } else { after };
    let len = b - a + 1;
    let shown = match rule {
        OutOfRange::Hold => f.clamp(a, b),
        OutOfRange::Black => return None,
        OutOfRange::Loop => a + (f - a).rem_euclid(len),
        OutOfRange::Bounce if len == 1 => a,
        OutOfRange::Bounce => {
            let k = (f - a).rem_euclid(2 * (len - 1));
            if k < len { a + k } else { b - (k - (len - 1)) }
        }
    };
    Some(shown as i32)
}

/// Frames tried after a substitute that does not read either (`Engine::set_frame`).
const MISSING_TRIES: usize = 16;

/// The frame to show instead of missing frame `f`, among the frames present (sorted), by
/// rule `rule` (None: black).
pub fn missing_frame_substitute(f: i32, present: &[i32], rule: MissingFrame) -> Option<i32> {
    // (f itself excluded: a listed file that cannot be read is missing too)
    let i = present.partition_point(|&x| x < f);
    let j = present.partition_point(|&x| x <= f);
    let (before, after) = (i.checked_sub(1).map(|k| present[k]), present.get(j).copied());
    match rule {
        MissingFrame::Hold => before.or(after),
        MissingFrame::Nearest => match (before, after) {
            (Some(b), Some(a)) => Some(if f - b <= a - f { b } else { a }),
            (b, a) => b.or(a),
        },
        MissingFrame::Black | MissingFrame::Error => None,
    }
}

/// A node seen at another frame with another size there (`Engine::size_changes`): node, frame
/// computed, its size there, the other frame, its size there.
type SizeChange = (usize, i32, (u32, u32), i32, (u32, u32));

#[derive(Clone, Debug, PartialEq, serde::Serialize, serde::Deserialize)]
pub enum NodeKind {
    /// `source`: index into the session's sources; `path`: file (saved in the graph, as
    /// written: `paths::resolve` makes it openable here). Sequences and clips: what shows for a
    /// missing frame, the frame range (None: the frames found), outside it, and the shift
    /// (timeline frame f shows file frame f − frame_offset).
    Read {
        source: usize,
        #[serde(default)]
        path: String,
        #[serde(default, skip_serializing_if = "is_default")]
        on_missing: MissingFrame,
        #[serde(default, skip_serializing_if = "Option::is_none")]
        first: Option<i32>,
        #[serde(default, skip_serializing_if = "Option::is_none")]
        last: Option<i32>,
        #[serde(default, skip_serializing_if = "is_default")]
        before: OutOfRange,
        #[serde(default, skip_serializing_if = "is_default")]
        after: OutOfRange,
        #[serde(default, skip_serializing_if = "is_default")]
        frame_offset: i32,
        /// PSD / PSB: layers and folders shown or hidden unlike in the file ((Photoshop layer
        /// id, shown)); empty: the file's flattened image.
        #[serde(default, skip_serializing_if = "psd::PsdView::is_empty")]
        psd_layers: psd::PsdView,
        /// Camera RAW developed by the Read itself (its RAW section: white balance, exposure,
        /// highlights, demosaicing). None: a RAW gives its undeveloped photosites, for a Raw node
        /// below it (scenes made before the Read developed), and any other file is unaffected.
        #[serde(default, skip_serializing_if = "Option::is_none")]
        raw: Option<Box<RawParams>>,
        /// EXR: the colour space the file is taken in (`exr_space`): `auto` = the one its header
        /// tells, or a space's name. Empty: a scene made before this setting, the pixels as they
        /// are in the file.
        #[serde(default, skip_serializing_if = "String::is_empty")]
        exr_space: String,
    },
    Shuffle { layer: String },
    /// Classic Grade (blackpoint, whitepoint, lift, gain…), kept for compatibility.
    Grade,
    /// The in-house colour correction (GearGrading settings), called "ColorCorrect" in the
    /// interface (it was "Grade" before the classic Grade took that name).
    ColorGrade(Box<GradeParams>),
    /// Bézier shapes filled into the alpha (input rgb unchanged).
    Roto {
        shapes: Vec<RotoShape>,
        /// The shapes' mask turned inside out: everything outside the shapes.
        #[serde(default, skip_serializing_if = "is_default")]
        invert: bool,
    },
    /// Painting on the image: color brush, clone stamp, eraser.
    RotoPaint { strokes: Vec<PaintStroke> },
    /// Full Shuffle: each output channel takes a channel of the input
    /// layers (B or A) or 0 / 1, into any output layer.
    HardShuffle(Box<HardShuffleParams>),
    /// Remove: removes (or keeps only) layers or channels.
    Remove(Box<RemoveParams>),
    /// A single section of the Grade (Exposure, Tone, Contrast…), same computation as in the Grade.
    ColorOp(Box<ColorOpParams>),
    /// Full classic Grade (per-channel values, reverse, clamps, channels, unpremult).
    /// Replaces `Grade` (old Grade with numbered settings, converted when scenes are opened).
    GradeClassic(Box<GradeClassicParams>),
    /// Invert: 1 − value on the chosen channels.
    Invert(Box<InvertParams>),
    /// LayerBlend: a layer (A) blended onto what is below it (B) the way a layer stack does it:
    /// 27 blend modes on straight colour, opacity, mask, linear or perceptual blending.
    LayerBlend(Box<LayerBlendParams>),
    /// PhotoAdjust: a retoucher's adjustment (Exposure, Levels, Curves, Hue / Saturation,
    /// Brightness / Contrast).
    PhotoAdjust(Box<PhotoAdjustParams>),
    /// Saturation: colours pulled towards (or pushed away from) their luminance.
    Saturation(Box<SaturationParams>),
    /// HueShift: saturation, axis, hue rotation and brightness in XYZ space.
    HueShift(Box<HueShiftParams>),
    /// Procedural noise, on the input or alone.
    Noise(Box<NoiseParams>),
    /// GridWarp: deformation by two Bézier grids (source, destination).
    GridWarp(Box<GridWarpParams>),
    /// ChromaKeyer (+ clean plate, inside and exclusion masks, status view).
    ChromaKeyer(Box<ChromaKeyParams>),
    /// Grid (+ grid projected through the P pass).
    Grid(Box<GridParams>),
    /// Clamp (minimum, maximum, replacement values, unpremult).
    Clamp(Box<ClampParams>),
    /// OpenColorIO: colour space conversion, LUT / CDL file, CDL values or display view.
    Ocio(Box<OcioParams>),
    /// Chromatic aberration (port of GearChromatic).
    Chromatic(Box<ChromaticParams>),
    /// Motion vectors of an image sequence (optical flow), "forward" layer.
    VectorGenerator(Box<VectorGenParams>),
    /// Speed change, intermediate frames built along the motion.
    Retime(Box<RetimeParams>),
    /// The input shifted in time: output frame f shows input frame f − offset (every layer).
    TimeOffset {
        #[serde(default)]
        offset: i32,
    },
    /// Linear or radial gradient; without input: the gradient alone, otherwise over the input.
    Ramp(Box<RampParams>),
    /// 3D mask (sphere / cube) in a P or N pass, port of the Gear DataMask gizmo.
    DataMask(Box<DataMaskParams>),
    /// Multi-scale photographic glow, port of GearGlow.
    Glow(Box<GlowParams>),
    /// Physical flare (ghosts, starburst, corona, halo, veil), port of GearFlare.
    Flare(Box<FlareParams>),
    /// Baked ground caustics (GearCaustics texture) laid over the render, port of GearCaustics.
    Caustics(Box<CausticsParams>),
    /// Film emulation (film stock, light, grain…), port of GearFilm.
    DigitalFilm(Box<DigitalFilmParams>),
    /// Decal: a map placed in 3D (P pass) on a piece picked through the Cryptomatte.
    Decal(Box<DecalParams>),
    /// Texture: a map placed along the piece's UVs (read from the render's USD scene).
    Texture(Box<TextureParams>),
    /// Transform (translation, rotation, scale, skew, center, filter) and
    /// free 4-corner transform (Ctrl+T).
    Transform(Box<TransformParams>),
    /// Reformat: new format (size or factor), fit / fill resize…
    Reformat(Box<ReformatParams>),
    /// Crop: box, softening, reformat.
    Crop(Box<CropParams>),
    /// Crop by ratio (16/9, 9/16…), position, rotation, zoom (the studio's Crop_Factor gizmo).
    CropFactor(Box<CropFactorParams>),
    /// Constant color.
    Constant(Box<ConstantParams>),
    /// Erode: "filter" (FilterErode) or "fast" (min / max).
    Erode(Box<ErodeParams>),
    /// MaskEdge: a soft edge mixed again from its two sides, after a grade through its mask.
    MaskEdge(Box<MaskEdgeParams>),
    /// Bokeh: lens blur driven by depth (real lens or multiplier).
    Bokeh(Box<BokehParams>),
    /// Physical flare and bloom (Gear Render's): ghosts traced through a real lens.
    PhysicalFlare(Box<PhysicalFlareParams>),
    /// Vector motion blur (vector pass of a 3D render).
    VectorBlur(Box<VectorBlurParams>),
    /// Per-pixel program (Gear Comp's expression language: C syntax, GLSL functions).
    Expression(Box<ExpressionParams>),
    /// User-written WGSL run on the GPU for every pixel (kernel.rs); inputs declared by its code.
    Kernel(Box<KernelParams>),
    /// Add-on Task: a task of an add-on run over a clip, its frames served
    /// from the cache once computed (workflow/).
    Workflow(Box<WorkflowParams>),
    /// OFX: an instance of an OpenFX image effect plug-in (ofx_node.rs); passes its first input
    /// through until plug-ins render.
    Ofx(Box<OfxParams>),
    /// Lens distortion: undistort or distort (Brown-Conrady, fisheye, division models).
    LensDistortion(Box<LensDistortionParams>),
    /// Deformation read from an STMap (positions s, t from 0 to 1 in two channels).
    STMap(Box<STMapParams>),
    /// 2D point tracks, and the match-move / stabilize transform they give.
    Tracker(Box<TrackerParams>),
    /// Four-point deformation (homography): "from" points moved to the "to" points.
    CornerPin(Box<CornerPinParams>),
    /// Planar surface tracked with a homography; renders as a CornerPin.
    PlanarTracker(Box<PlanarParams>),
    /// Points tracked automatically over the plate and the 3D camera solved from them
    /// (camtrack.rs); passes its input through.
    CameraTracker(Box<CameraTrackerParams>),
    /// 3D camera (settings or imported file); feeds a Render3D.
    Camera(Box<CameraParams>),
    /// Image placed in 3D space.
    Card(Box<CardParams>),
    /// Gathers 3D objects.
    Scene,
    /// Cards of a scene seen by a camera, over the "bg" input.
    Render3D(Box<Render3DParams>),
    /// Moves what arrives at its input (cards, scenes) or parents a camera.
    Axis(Box<AxisParams>),
    /// Image projected from a camera; plugged into a Card's image.
    Project(Box<ProjectParams>),
    /// Meshes of a USD scene, textured by their UVs (or by a projection).
    ReadGeo(Box<ReadGeoParams>),
    /// A render's position pass turned into a point cloud coloured by the image (points3d.rs).
    PositionToPoints(Box<PositionToPointsParams>),
    /// Dust or particles scattered in a box, each point sized in scene units (points3d.rs).
    ScatterPoints(Box<ScatterPointsParams>),
    /// Camera RAW development (white balance, highlights, matrix) from the photosites.
    Raw(Box<RawParams>),
    /// Mask from selections: magic wand (step 1), into the alpha.
    Mask(Box<MaskParams>),
    /// Gradient on the position pass (3D): locks onto the objects and the background.
    RampP(Box<RampPParams>),
    /// One light added to a render from its N / P passes.
    Relight(Box<RelightParams>),
    /// The render relit: its light passes summed back, each with its colour and exposure.
    LightMix(Box<LightMixParams>),
    /// A light of the 3D scene (Scene, Render3D).
    Light(Box<geo3d::LightParams>),
    Blur,
    Merge,
    /// Cryptomatte matte: `layer` = base name (e.g. `crypto_obj`), selection by manifest names.
    /// `preview`: each object in its color, the selection in yellow.
    Cryptomatte {
        layer: String,
        selection: Vec<String>,
        matte_only: bool,
        #[serde(default)]
        preview: bool,
        /// Brush touch-ups of the matte (add / remove), applied in order.
        #[serde(default)]
        strokes: Vec<Stroke>,
        /// The picked objects keep their own colour in their soft edges (hair, leaves) instead
        /// of the plate's mix with what is behind them (from the `<layer>edge0` / `edge1` an AI
        /// Cryptomatte with HD edges writes; without them, the plate's).
        #[serde(default)]
        edge_colours: bool,
    },
    /// Dot: pure routing, used to redirect wires.
    Dot,
    /// Light of a lobe: (direct + indirect) ÷ original albedo (protected division).
    LobeLight,
    /// Rebuild of a lobe: light × retouched albedo.
    LobeRebuild,
    /// File output. `format`: one of adam_render::FORMATS (exr16, exr32, png8, png16, tiff16,
    /// dpx10, tga8, tga8rle, jpeg8; videos mov_prores…, mov_dnxhr…, mxf_dnxhr…, mp4_h264: one
    /// clip for the whole range). Empty `display` = linear (raw).
    /// Write. `path` accepts the tags of the studio's Write: {proj}, {cam} (folders of the
    /// upstream render path after the studio root's last folder, at ranks `proj_id` / `cam_id`), {vers} (version
    /// taken from the scene name), {extra} (an extra "/folder", or nothing).
    Write {
        path: String,
        format: String,
        display: String,
        view: String,
        #[serde(default)]
        extra: String,
        #[serde(default)]
        proj_id: u32,
        #[serde(default = "two_u32")]
        cam_id: u32,
        /// Viewer display / view at render time ("we export what we see").
        #[serde(default)]
        follow_viewer: bool,
        /// 0 auto (like the upstream Read: sequence or still image), 1 sequence, 2 still image,
        /// 3 the Write's own range (`custom_first` to `custom_last`), whatever the in / out points.
        #[serde(default)]
        range: u8,
        /// EXR compression (none, rle, zip1, zip16, piz, pxr24, b44, b44a, dwaa, dwab); empty = zip1.
        #[serde(default)]
        exr_compression: String,
        /// Output colour space (OCIO): the scene-linear image is converted exactly into it when
        /// rendering, instead of the display / view. Empty: display / view as before.
        #[serde(default, skip_serializing_if = "String::is_empty")]
        out_space: String,
        /// First and last frame of the Write's own range (`range` 3); the farm uses them too
        /// when no frame list is given.
        #[serde(default, skip_serializing_if = "is_default")]
        custom_first: i32,
        #[serde(default, skip_serializing_if = "is_default")]
        custom_last: i32,
        /// A frame whose file is already on disk is left as it is (resume after a stop).
        #[serde(default, skip_serializing_if = "std::ops::Not::not")]
        skip_existing: bool,
        /// Where the "mask" input is exactly 0, the file of the Read on the "source" input is
        /// written back with its own integer samples, bit for bit; elsewhere the computed
        /// image. PNG 8 / 16 and TIFF 16 outputs of a source of the same size, bit depth and
        /// channels only. Gives the Write its "source" and "mask" inputs.
        #[serde(default, skip_serializing_if = "std::ops::Not::not")]
        keep_source: bool,
    },
    /// Premult: rgb (or every layer) multiplied by the input's alpha.
    Premult(Box<PremultParams>),
    /// Unpremult: rgb (or every layer) divided by the input's alpha (unchanged where it is 0).
    Unpremult(Box<PremultParams>),
    /// Switch: one of its inputs passed through untouched (routing, nothing computed).
    Switch(Box<SwitchParams>),
    /// Dissolve: cross-fade between two inputs, limited to the mask.
    Dissolve(Box<DissolveParams>),
    /// FrameHold: one input frame shown on every frame (or one every N frames).
    FrameHold(Box<FrameHoldParams>),
    /// FrameRange: the frame range set to first..last, the end frames held (or black) outside.
    FrameRange(Box<FrameRangeParams>),
    /// Keyer: an alpha from luminance, a channel, saturation… through a soft range.
    Keyer(Box<KeyerParams>),
    /// Matte: the matte of an object picked by clicks and followed through the shot (computed
    /// in the window, read back from its file).
    Matte(Box<MatteParams>),
    /// Auto Cryptomatte: the input with a Cryptomatte a model made from the image (`crypto_ai`,
    /// computed in the window, read back from its files).
    AiCryptomatte(Box<AiCryptoParams>),
    /// Sharpen: unsharp mask (value pushed away from its blur).
    Sharpen(Box<SharpenParams>),
    /// Median: each channel replaced by the median of its neighbourhood (noise, dust removed).
    Median(Box<MedianParams>),
    /// A node of a type this build does not know (scene saved by a newer Gear Comp): `kind` is its
    /// type name and `ron` its whole kind as written in the file. Its first input passes
    /// through; saving writes `ron` back as it was, so an older build never destroys newer
    /// nodes. `inputs`: how many inputs the node has in the file.
    Unknown {
        kind: String,
        ron: String,
        #[serde(skip)]
        inputs: usize,
    },
    /// Text: a message with tokens (frame, timecode, scene…) drawn over the input (slates, burn-ins).
    Text(Box<TextParams>),
    /// DiskCache: the image computed at its input kept on disk, frame by frame, and read back
    /// instead of computing what is upstream again (node_cache.rs).
    DiskCache(Box<node_cache::DiskCacheParams>),
    /// AddMix: A and B added, each weighted by a curve of A's alpha (A over B by default).
    AddMix(Box<AddMixParams>),
    /// Z Merge: A and B laid over each other by their depths, pixel by pixel, the nearer one in
    /// front (zmerge.rs).
    ZMerge(Box<ZMergeParams>),
    /// Group: nodes collapsed into one (groups.rs). Its inputs feed the Input nodes inside, by
    /// their number; it shows what its Output node receives (its last, hidden input).
    Group(Box<groups::GroupParams>),
    /// The input of a group, inside it: the group's input of its number (its hidden input).
    GroupInput(Box<groups::GroupInputParams>),
    /// The output of a group, inside it: what the group shows.
    GroupOutput,
    /// JoinViews: one input per view of the scene, each view showing its own input (views.rs).
    JoinViews(Box<views::JoinViewsParams>),
    /// OneView: the chosen view of the input, on every view.
    OneView(Box<views::OneViewParams>),
    /// ShuffleViews: each view shows the input view its route names (left and right swapped…).
    ShuffleViews(Box<views::ShuffleViewsParams>),
    /// One value per frame read from the image at a point or over a region (measure.rs), keyed
    /// by an analysis for expressions to read; passes its input through.
    Measure(Box<MeasureParams>),
    /// TemporalSmooth: each frame averaged with its neighbours brought onto it along the motion,
    /// against flicker (temporal_smooth.rs).
    TemporalSmooth(Box<TemporalSmoothParams>),
    /// A node of an add-on, rendered by the add-on's own program (addon_programs.rs): `plugin` is
    /// the add-on's id, `/`, the node's. It takes the road of the OpenFX nodes (ofx_node.rs).
    /// (Last: the hashes of cached results count the kinds by their place in this list.)
    Addon(Box<OfxParams>),
}

/// Input names of an unknown node (as many as it has in the file, at least one).
static UNKNOWN_INPUTS: [&str; 16] = ["", "2", "3", "4", "5", "6", "7", "8", "9", "10", "11", "12", "13", "14", "15", "16"];

impl NodeKind {
    /// A new Read of `source` / `path` with the default sequence settings: an EXR in the colour
    /// space its header tells.
    pub fn read(source: usize, path: impl Into<String>) -> NodeKind {
        NodeKind::Read { source, path: path.into(), on_missing: MissingFrame::Hold, first: None, last: None, before: OutOfRange::Hold, after: OutOfRange::Hold, frame_offset: 0, psd_layers: psd::PsdView::default(), raw: None, exr_space: exr_space::AUTO.into() }
    }

    /// `read`, the pixels as they are in the file: the app's own files.
    pub fn read_as_is(source: usize, path: impl Into<String>) -> NodeKind {
        let mut k = NodeKind::read(source, path);
        k.set_exr_space("");
        k
    }

    /// The colour space a Read takes its EXR in (empty: as the file is; also for another node).
    pub fn exr_space(&self) -> &str {
        match self {
            NodeKind::Read { exr_space, .. } => exr_space,
            _ => "",
        }
    }

    pub fn set_exr_space(&mut self, to: impl Into<String>) {
        if let NodeKind::Read { exr_space, .. } = self {
            *exr_space = to.into();
        }
    }

    pub fn label(&self) -> &'static str {
        match self {
            NodeKind::Read { .. } => "Read",
            NodeKind::Shuffle { .. } => "Shuffle",
            NodeKind::Grade => "Grade",
            NodeKind::ColorGrade(_) => "ColorCorrect",
            NodeKind::Roto { .. } => "Roto",
            NodeKind::RotoPaint { .. } => "RotoPaint",
            NodeKind::HardShuffle(_) => "HardShuffle",
            NodeKind::Remove(_) => "Remove",
            NodeKind::GradeClassic(_) => "Grade",
            NodeKind::Invert(_) => "Invert",
            NodeKind::LayerBlend(_) => "LayerBlend",
            NodeKind::PhotoAdjust(_) => "PhotoAdjust",
            NodeKind::Saturation(_) => "Saturation",
            NodeKind::HueShift(_) => "HueShift",
            NodeKind::Noise(_) => "Noise",
            NodeKind::GridWarp(_) => "GridWarp",
            NodeKind::ChromaKeyer(_) => "ChromaKeyer",
            NodeKind::Grid(_) => "Grid",
            NodeKind::Clamp(_) => "Clamp",
            NodeKind::Ocio(op) => op.mode.label(),
            NodeKind::ColorOp(cp) => cp.op.name(),
            NodeKind::Chromatic(_) => "Chromatic",
            NodeKind::VectorGenerator(_) => "VectorGenerator",
            NodeKind::Retime(_) => "Retime",
            NodeKind::TemporalSmooth(_) => "TemporalSmooth",
            NodeKind::TimeOffset { .. } => "TimeOffset",
            NodeKind::Ramp(_) => "Ramp",
            NodeKind::DataMask(_) => "DataMask",
            NodeKind::Glow(_) => "Glow",
            NodeKind::Flare(_) => "Flare",
            NodeKind::Caustics(_) => "Caustics",
            NodeKind::DigitalFilm(dp) => {
                if dp.grain_only {
                    "Grain"
                } else {
                    "Digital Film"
                }
            }
            NodeKind::Decal(_) => "Decal",
            NodeKind::Texture(_) => "Texture",
            NodeKind::Transform(_) => "Transform",
            NodeKind::Reformat(_) => "Reformat",
            NodeKind::Crop(_) => "Crop",
            NodeKind::CropFactor(_) => "Crop Factor",
            NodeKind::Constant(_) => "Constant",
            NodeKind::Erode(_) => "Erode",
            NodeKind::MaskEdge(_) => "MaskEdge",
            NodeKind::Bokeh(_) => "Bokeh",
            NodeKind::PhysicalFlare(_) => "Physical Flare",
            NodeKind::VectorBlur(_) => "VectorBlur",
            NodeKind::Expression(_) => "Expression",
            NodeKind::Kernel(_) => "Kernel",
            NodeKind::Workflow(_) => crate::workflow::NO_TASK,
            NodeKind::Ofx(_) => "OFX",
            NodeKind::Addon(_) => "Add-on",
            NodeKind::LensDistortion(_) => "LensDistortion",
            NodeKind::STMap(_) => "STMap",
            NodeKind::Tracker(_) => "Tracker",
            NodeKind::CornerPin(_) => "CornerPin",
            NodeKind::PlanarTracker(_) => "PlanarTracker",
            NodeKind::CameraTracker(_) => "CameraTracker",
            NodeKind::Measure(_) => "Measure",
            NodeKind::Camera(_) => "Camera",
            NodeKind::Card(_) => "Card",
            NodeKind::Scene => "Scene",
            NodeKind::Render3D(_) => "Render3D",
            NodeKind::Axis(_) => "Axis",
            NodeKind::Project(_) => "Project",
            NodeKind::ReadGeo(_) => "ReadGeo",
            NodeKind::PositionToPoints(_) => "PositionToPoints",
            NodeKind::ScatterPoints(_) => "ScatterPoints",
            NodeKind::Raw(_) => "Raw",
            NodeKind::Mask(_) => "Mask",
            NodeKind::RampP(_) => "Ramp_P",
            NodeKind::Relight(_) => "Relight",
            NodeKind::LightMix(_) => "Light Mix",
            NodeKind::Light(_) => "Light",
            NodeKind::Blur => "Blur",
            NodeKind::Merge => "Merge",
            NodeKind::Cryptomatte { .. } => "Cryptomatte",
            NodeKind::Write { .. } => "Write",
            NodeKind::Dot => "Dot",
            NodeKind::LobeLight => "Light",
            NodeKind::LobeRebuild => "Lobe ×",
            NodeKind::Premult(_) => "Premult",
            NodeKind::Unpremult(_) => "Unpremult",
            NodeKind::Switch(_) => "Switch",
            NodeKind::Dissolve(_) => "Dissolve",
            NodeKind::FrameHold(_) => "FrameHold",
            NodeKind::FrameRange(_) => "FrameRange",
            NodeKind::Keyer(_) => "Keyer",
            NodeKind::Matte(_) => "Matte",
            NodeKind::AiCryptomatte(_) => "Auto Cryptomatte",
            NodeKind::Sharpen(_) => "Sharpen",
            NodeKind::Median(_) => "Median",
            NodeKind::Unknown { .. } => "Unknown",
            NodeKind::Text(_) => "Text",
            NodeKind::DiskCache(_) => "DiskCache",
            NodeKind::AddMix(_) => "AddMix",
            NodeKind::ZMerge(_) => "ZMerge",
            NodeKind::Group(_) => "Group",
            NodeKind::GroupInput(_) => "Input",
            NodeKind::GroupOutput => "Output",
            NodeKind::JoinViews(_) => "JoinViews",
            NodeKind::OneView(_) => "OneView",
            NodeKind::ShuffleViews(_) => "ShuffleViews",
        }
    }
    /// Mask nodes: their "mask" input receives an existing mask, combined with their own
    /// (add, subtract, intersect; mode in params[MASK_MODE]).
    pub fn combines_mask(&self) -> bool {
        matches!(self, NodeKind::Cryptomatte { .. } | NodeKind::Roto { .. } | NodeKind::Ramp(_))
    }

    pub fn input_names(&self) -> &'static [&'static str] {
        match self {
            NodeKind::Cryptomatte { .. } | NodeKind::Roto { .. } | NodeKind::Ramp(_) => &["", "mask"],
            NodeKind::Read { .. } | NodeKind::Constant(_) => &[],
            NodeKind::Camera(_) => &["axis"],
            NodeKind::Project(_) => &["img", "cam"],
            NodeKind::Card(_) | NodeKind::ReadGeo(_) | NodeKind::PositionToPoints(_) => &["img"],
            NodeKind::Scene => &["1", "2", "3", "4", "5", "6"],
            NodeKind::Render3D(_) => &["bg", "scene", "cam"],
            NodeKind::Relight(_) => &["", "cam"],
            NodeKind::Light(_) | NodeKind::ScatterPoints(_) => &["axis"],
            NodeKind::Merge | NodeKind::AddMix(_) | NodeKind::ZMerge(_) => &["A", "B", "mask"],
            NodeKind::LayerBlend(_) => &["A", "B", "mask", "cut"],
            NodeKind::GridWarp(_) => &["src", "dst", "bg", "mask"],
            NodeKind::ChromaKeyer(_) => &["", "plate", "inside", "garbage"],
            NodeKind::Grade | NodeKind::GradeClassic(_) | NodeKind::Invert(_) | NodeKind::PhotoAdjust(_) | NodeKind::Saturation(_) | NodeKind::Clamp(_) | NodeKind::HueShift(_) | NodeKind::Noise(_) | NodeKind::Grid(_) | NodeKind::ColorGrade(_) | NodeKind::ColorOp(_) | NodeKind::Glow(_) | NodeKind::Flare(_) => &["", "mask"],
            NodeKind::Ocio(_) | NodeKind::PhysicalFlare(_) => &["", "mask"],
            NodeKind::DataMask(_) => &["data", "mask"],
            NodeKind::Caustics(_) => &["", "texture", "aovs", "mask"],
            NodeKind::Decal(_) | NodeKind::Texture(_) => &["", "map", "aovs", "mask"],
            // camera: in real-lens mode, its focal length, f-stop and focus distance (bokeh.rs)
            NodeKind::Bokeh(_) => &["", "depth", "camera"],
            NodeKind::VectorBlur(_) => &["", "vectors", "mask"],
            NodeKind::Expression(_) | NodeKind::LensDistortion(_) => &["", "mask"],
            NodeKind::Kernel(kp) => kernel::KERNEL_INPUTS[(kp.inputs as usize).min(4)],
            NodeKind::Workflow(wp) => wp.input_names(),
            NodeKind::Ofx(op) | NodeKind::Addon(op) => op.input_names(),
            NodeKind::STMap(_) => &["", "stmap", "mask"],
            NodeKind::LobeLight => &["direct", "indirect", "albedo"],
            NodeKind::LobeRebuild => &["light", "albedo"],
            NodeKind::HardShuffle(_) => &["B", "A"],
            NodeKind::Chromatic(_) => &["", "mask"],
            NodeKind::VectorGenerator(_) | NodeKind::Retime(_) => &[""],
            NodeKind::Switch(_) => &["0", "1", "2", "3", "4", "5"],
            NodeKind::Dissolve(_) => &["0", "1", "mask"],
            NodeKind::Keyer(_) | NodeKind::Sharpen(_) | NodeKind::Median(_) | NodeKind::MaskEdge(_) | NodeKind::TemporalSmooth(_) => &["", "mask"],
            NodeKind::Unknown { inputs, .. } => &UNKNOWN_INPUTS[..(*inputs).clamp(1, UNKNOWN_INPUTS.len())],
            NodeKind::Text(_) => &["", "mask"],
            NodeKind::CameraTracker(_) => &["", "mask"],
            // a group: one input per Input node inside (its hidden last input is not listed)
            NodeKind::Group(gp) => &UNKNOWN_INPUTS[..(gp.inputs as usize).min(UNKNOWN_INPUTS.len())],
            // an Input node's only input is the group's (kept by `sync_groups`), never wired by hand
            NodeKind::GroupInput(_) => &[],
            NodeKind::JoinViews(jp) => jp.input_names(),
            // the original file kept where the mask is 0: only a Write asked to has these inputs
            NodeKind::Write { keep_source: true, .. } => &["", "source", "mask"],
            // the Clone strokes' source (unconnected: the image painted over)
            NodeKind::RotoPaint { .. } => &["", "source"],
            _ => &[""],
        }
    }
    /// Input the node routes to when it is disabled or for
    /// the layers it does not compute (B for Merge, usual convention).
    pub fn passthrough_input(&self) -> usize {
        match self {
            NodeKind::Merge | NodeKind::LayerBlend(_) | NodeKind::AddMix(_) | NodeKind::ZMerge(_) => 1,
            // Switch: the chosen input (format, layers and upstream file follow it)
            NodeKind::Switch(sp) => sp.input(),
            // a Kernel without image input: no main input (slot 0 is its mask)
            NodeKind::Kernel(kp) if kp.inputs == 0 => 1,
            // a group shows its Output node: its hidden input after the listed ones
            NodeKind::Group(gp) => (gp.inputs as usize).min(UNKNOWN_INPUTS.len()),
            // JoinViews: the input of the current view (set with the view, `Graph::apply_views`)
            NodeKind::JoinViews(jp) => jp.current.min(jp.views.len().saturating_sub(1)),
            _ => 0,
        }
    }
    /// The input a wire takes when the node is placed in a stream (inserted on a wire, deleted
    /// with its wires healed, pasted under a node): the passthrough input, except for a group,
    /// whose passthrough is its hidden Output link: its first input.
    pub fn main_input(&self) -> usize {
        match self {
            NodeKind::Group(_) => 0,
            k => k.passthrough_input(),
        }
    }
    /// Group, Input and Output nodes compute nothing: they pass the image of their passthrough
    /// input on, as a Dot does.
    pub fn is_group_route(&self) -> bool {
        matches!(self, NodeKind::Group(_) | NodeKind::GroupInput(_) | NodeKind::GroupOutput)
    }
    pub fn default_params(&self) -> [f32; 16] {
        let mut p = [0.0f32; 16];
        match self {
            // blackpoint, whitepoint, lift, gain, multiply, offset, gamma, mix, invert mask
            NodeKind::Grade => p[..9].copy_from_slice(&[0.0, 1.0, 0.0, 1.0, 1.0, 0.0, 1.0, 1.0, 0.0]),
            NodeKind::Blur => p[0] = 10.0,
            NodeKind::Merge => p[1] = 1.0,
            _ => {}
        }
        p
    }
}

#[derive(Clone, Debug, serde::Serialize, serde::Deserialize)]
pub struct Node {
    pub name: String,
    pub kind: NodeKind,
    pub inputs: Vec<Option<usize>>,
    pub params: [f32; 16],
    pub disabled: bool,
    pub pos: [f32; 2],
    /// Thumbnail shown on this node in the graph.
    #[serde(default = "default_true")]
    pub thumb: bool,
    /// Hidden input wires (Alt+H, "hide input"),
    /// except masks; visible when the node is selected.
    #[serde(default)]
    pub hide_input: bool,
    /// Hidden mask wire (Alt+Shift+H), apart from the other inputs; visible when the node is
    /// selected.
    #[serde(default, skip_serializing_if = "std::ops::Not::not")]
    pub hide_mask: bool,
    /// Dot: thumbnail of the image passing through, under the dot (T key, case by case).
    #[serde(default, skip_serializing_if = "std::ops::Not::not")]
    pub stamp: bool,
    /// Dot: thumbnail title set by hand (empty: upstream Read / Shuffle).
    #[serde(default, skip_serializing_if = "String::is_empty")]
    pub label: String,
    /// Read / Write: the file name shown under the node in the graph (Q). New Reads and Writes
    /// show it; nodes of scenes saved before it existed do not, until Q is pressed.
    #[serde(default, skip_serializing_if = "std::ops::Not::not")]
    pub show_file: bool,
    /// Stable, unique identifier (multi-user work: the same node on every workstation,
    /// whatever its place in the list). No effect on the computation.
    #[serde(default)]
    pub uid: u64,
    /// Channel of the "mask" input used as the mask.
    #[serde(default, skip_serializing_if = "MaskChannel::is_default")]
    pub mask_ch: MaskChannel,
    /// Chosen color (C key in the graph); None: the type's color.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub color: Option<[u8; 3]>,
    /// Bookmarked (Ctrl+Shift+B in the graph): J lists the bookmarked nodes to jump to one. No
    /// effect on the computation.
    #[serde(default, skip_serializing_if = "std::ops::Not::not")]
    pub bookmark: bool,
    /// Animated settings: path (see anim.rs) → key curve.
    #[serde(default, skip_serializing_if = "std::collections::BTreeMap::is_empty")]
    pub anim: anim::Anim,
    /// Linked node: uid of the master node whose settings it uses (links.rs).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub link: Option<u64>,
    /// Settings of a linked node kept locally (paths, see anim.rs).
    #[serde(default, skip_serializing_if = "std::collections::BTreeSet::is_empty")]
    pub overrides: std::collections::BTreeSet<String>,
    /// Clone: a linked node whose own changes go to its master (and so to every clone of it)
    /// instead of becoming overrides: the settings are shared both ways (links.rs).
    #[serde(default, skip_serializing_if = "std::ops::Not::not")]
    pub is_clone: bool,
    /// The group the node belongs to: the uid of its Group node, 0 at the scene's top level
    /// (groups.rs).
    #[serde(default, skip_serializing_if = "is_default")]
    pub group: u64,
    /// Settings split per view: path (see anim.rs) → the value of each view split off and the
    /// shared one (views.rs). Empty in a scene without views.
    #[serde(default, skip_serializing_if = "std::collections::BTreeMap::is_empty")]
    pub split_views: views::Splits,
    #[serde(skip)]
    pub hash: u64,
}

/// HardShuffle settings. Output channel codes: 0-3 channel of
/// `in1`, 4-7 channel of `in2`, -1 black (0), -2 white (1).
#[derive(Clone, Debug, PartialEq, serde::Serialize, serde::Deserialize)]
#[serde(default)]
pub struct HardShuffleParams {
    /// Input layer 1 and its input (0 = B, 1 = A).
    pub in1: String,
    pub in1_src: u8,
    /// Input layer 2 (empty: none) and its input.
    pub in2: String,
    pub in2_src: u8,
    /// Output layers (empty: none for out2).
    pub out1: String,
    pub out2: String,
    pub map1: [i8; 4],
    pub map2: [i8; 4],
}

impl Default for HardShuffleParams {
    fn default() -> Self {
        HardShuffleParams { in1: RGBA.into(), in1_src: 0, in2: String::new(), in2_src: 1, out1: RGBA.into(), out2: String::new(), map1: [0, 1, 2, 3], map2: [4, 5, 6, 7] }
    }
}

impl HardShuffleParams {
    /// Mapping of output layer `layer` (None: layer not written by the node).
    pub fn map_for(&self, layer: &str) -> Option<[i8; 4]> {
        if layer == self.out1 {
            Some(self.map1)
        } else if !self.out2.is_empty() && layer == self.out2 {
            Some(self.map2)
        } else {
            None
        }
    }
}

/// Classic Grade: each setting per channel (r, g, b, a).
#[derive(Clone, Debug, PartialEq, serde::Serialize, serde::Deserialize)]
#[serde(default)]
pub struct GradeClassicParams {
    pub blackpoint: [f32; 4],
    pub whitepoint: [f32; 4],
    /// "black" in the usual convention.
    pub lift: [f32; 4],
    /// "white" in the usual convention.
    pub gain: [f32; 4],
    pub multiply: [f32; 4],
    /// "add" in the usual convention.
    pub offset: [f32; 4],
    pub gamma: [f32; 4],
    pub reverse: bool,
    pub black_clamp: bool,
    pub white_clamp: bool,
    /// Processed channels: false rgb, true rgba.
    pub alpha: bool,
    /// Unpremultiply by alpha before, premultiply again after.
    pub unpremult: bool,
    pub mix: f32,
    pub mask_invert: bool,
}

impl Default for GradeClassicParams {
    fn default() -> Self {
        GradeClassicParams {
            blackpoint: [0.0; 4],
            whitepoint: [1.0; 4],
            lift: [0.0; 4],
            gain: [1.0; 4],
            multiply: [1.0; 4],
            offset: [0.0; 4],
            gamma: [1.0; 4],
            reverse: false,
            black_clamp: true,
            white_clamp: false,
            alpha: false,
            unpremult: false,
            mix: 1.0,
            mask_invert: false,
        }
    }
}

impl GradeClassicParams {
    /// Old Grade (numbered settings): same values, without black clamp (it had
    /// none), for an unchanged result.
    pub fn from_legacy(p: &[f32; 16]) -> Self {
        GradeClassicParams {
            blackpoint: [p[0]; 4],
            whitepoint: [p[1]; 4],
            lift: [p[2]; 4],
            gain: [p[3]; 4],
            multiply: [p[4]; 4],
            offset: [p[5]; 4],
            gamma: [p[6]; 4],
            black_clamp: false,
            mix: p[7],
            mask_invert: p[8] > 0.5,
            ..Default::default()
        }
    }

    /// Settings read by the kernel (aux): 7 × rgba.
    pub fn pack(&self) -> Vec<f32> {
        [self.blackpoint, self.whitepoint, self.lift, self.gain, self.multiply, self.offset, self.gamma].iter().flatten().copied().collect()
    }

    pub fn flags(&self) -> f32 {
        (self.reverse as u32 + 2 * self.black_clamp as u32 + 4 * self.white_clamp as u32 + 8 * self.unpremult as u32 + 16 * self.alpha as u32) as f32
    }
}

/// Invert: each chosen channel becomes 1 − value (exact, unbounded: 2 gives −1).
/// `unpremult`: by alpha before, premultiplied again after.
#[derive(Clone, Debug, PartialEq, serde::Serialize, serde::Deserialize)]
#[serde(default)]
pub struct InvertParams {
    /// r, g, b, a (rgb by default).
    pub channels: [bool; 4],
    pub unpremult: bool,
    pub mix: f32,
    pub mask_invert: bool,
}

impl Default for InvertParams {
    fn default() -> Self {
        InvertParams { channels: [true, true, true, false], unpremult: false, mix: 1.0, mask_invert: false }
    }
}

/// The blend modes of a layer stack, in the usual order of the menu (index = `LayerBlendParams::mode`).
pub const LAYER_BLEND_MODES: [&str; 27] = [
    "Normal", "Dissolve", "Darken", "Multiply", "Color Burn", "Linear Burn", "Darker Color", "Lighten", "Screen", "Color Dodge",
    "Linear Dodge (Add)", "Lighter Color", "Overlay", "Soft Light", "Hard Light", "Vivid Light", "Linear Light", "Pin Light", "Hard Mix",
    "Difference", "Exclusion", "Subtract", "Divide", "Hue", "Saturation", "Color", "Luminosity",
];

/// LayerBlend: A (the layer) onto B (what is below). Colours are taken straight (unpremultiplied) on
/// both sides, the mode `f` is applied per channel (or on the whole colour for Hue / Saturation / Color /
/// Luminosity, luma 0.30 / 0.59 / 0.11, no clipping), then the result is composed with the layer's
/// coverage `a = alpha(A) · opacity · mask` and the backdrop's alpha `b`:
/// `C = (1 − a)·B + a·((1 − b)·A + b·f(B, A))`, `alpha = a + b·(1 − a)`, stored premultiplied.
/// Nothing is clamped: values above 1 and below 0 go through every mode as measured on the
/// reference in 32 bits. `perceptual`: the mode is applied on encoded values (the look of an
/// 8 / 16-bit document): 1 = sRGB curve, 2 = pure gamma `gamma`; 0 = linear.
#[derive(Clone, Debug, PartialEq, serde::Serialize, serde::Deserialize)]
#[serde(default)]
pub struct LayerBlendParams {
    /// Index into `LAYER_BLEND_MODES`.
    pub mode: u32,
    pub opacity: f32,
    pub mask_invert: bool,
    /// 0 linear, 1 sRGB curve, 2 gamma.
    pub perceptual: u32,
    pub gamma: f32,
    /// Dissolve: seed of the per-pixel draw.
    pub seed: u32,
    /// Density of the mask: 1 = the mask as it is, 0 = no mask (`m' = 1 − (1 − m) · density`).
    pub mask_density: f32,
    /// Primaries the blend is computed in (`LAYER_BLEND_PRIMARIES`): 0 the working space (ACEScg),
    /// 1 sRGB / Rec.709, 2 Adobe RGB (1998). Per-channel modes (Multiply, Screen…) depend on the
    /// primaries: a photo document blends in its own RGB.
    pub primaries: u32,
    /// The layer's colour is already multiplied by its mask (render passes and their beauty's
    /// alpha): the mask cuts it out without darkening it a second time.
    pub mask_premultiplied: bool,
}

impl Default for LayerBlendParams {
    fn default() -> Self {
        LayerBlendParams { mode: 0, opacity: 1.0, mask_invert: false, perceptual: 0, gamma: 2.2, seed: 0, mask_density: 1.0, primaries: 0, mask_premultiplied: false }
    }
}

/// AddMix: `A × curve_a(αA) + B × curve_b(αA)` on the four channels, αA being A's alpha. Each
/// curve maps A's alpha (x, 0 to 1) to the weight of its input (y), through its points (a natural
/// cubic spline, straight with two points; prolonged beyond them). The default is A over B: A
/// whole, B weighted by 1 − αA; bending the curves softens or hardens the edges A lays on B.
#[derive(Clone, Debug, PartialEq, serde::Serialize, serde::Deserialize)]
#[serde(default)]
pub struct AddMixParams {
    pub curve_a: Vec<[f32; 2]>,
    pub curve_b: Vec<[f32; 2]>,
    /// A's colour is premultiplied by its alpha; off: A's colour is multiplied by it first.
    pub premultiplied: bool,
    /// The output alpha kept within 0..1.
    pub clamp_alpha: bool,
    pub mix: f32,
    pub mask_invert: bool,
}

impl Default for AddMixParams {
    fn default() -> Self {
        AddMixParams { curve_a: vec![[0.0, 1.0], [1.0, 1.0]], curve_b: vec![[0.0, 1.0], [1.0, 0.0]], premultiplied: true, clamp_alpha: true, mix: 1.0, mask_invert: false }
    }
}

impl AddMixParams {
    /// A pixel computed as the kernel does it (`k_addmix`), the curves read through their tables
    /// (`curve_table`); mask 1.
    pub fn apply(&self, a: [f32; 4], b: [f32; 4]) -> [f32; 4] {
        let ta = curve_table(&self.curve_a);
        let tb = curve_table(&self.curve_b);
        let at = |t: &[f32], x: f32| -> f32 {
            let n = CURVE_SAMPLES;
            if x <= 0.0 {
                return t[0] + t[n] * x;
            }
            if x >= 1.0 {
                return t[n - 1] + t[n + 1] * (x - 1.0);
            }
            let p = x * (n - 1) as f32;
            let i = p.floor() as usize;
            let i2 = (i + 1).min(n - 1);
            t[i] + (t[i2] - t[i]) * (p - i as f32)
        };
        let mut a = a;
        if !self.premultiplied {
            let alpha = a[3];
            for c in &mut a[..3] {
                *c *= alpha;
            }
        }
        let (wa, wb) = (at(&ta, a[3]), at(&tb, a[3]));
        let mut r = [0.0; 4];
        for k in 0..4 {
            r[k] = a[k] * wa + b[k] * wb;
        }
        if self.clamp_alpha {
            r[3] = r[3].clamp(0.0, 1.0);
        }
        let m = self.mix.clamp(0.0, 1.0);
        std::array::from_fn(|k| b[k] + (r[k] - b[k]) * m)
    }
}

/// The primaries a `LayerBlend` can blend in (index = `LayerBlendParams::primaries`).
pub const LAYER_BLEND_PRIMARIES: [&str; 3] = ["Working space", "sRGB / Rec.709", "Adobe RGB (1998)"];

/// Matrices of a `LayerBlend` blending in other primaries than the working space: working → those
/// primaries, then back, rows first, as the kernel reads them from aux. None for the working space.
fn layer_blend_matrices(primaries: u32) -> Option<Vec<u32>> {
    let space = match primaries {
        1 => image_io::InputSpace::LinearRec709,
        2 => image_io::InputSpace::LinearAdobeRgb,
        _ => return None,
    };
    let to_working = space.to_acescg();
    let from_working = crate::dfilm::color::inv(&to_working);
    let mut data = Vec::with_capacity(18);
    for m in [&from_working, &to_working] {
        for row in m {
            data.extend(row.iter().map(|v| (*v as f32).to_bits()));
        }
    }
    Some(data)
}

/// The adjustments of `PhotoAdjust` (index = `PhotoAdjustParams::kind`).
pub const PHOTO_ADJUSTMENTS: [&str; 15] = ["Exposure", "Levels", "Curves", "Hue / Saturation", "Brightness / Contrast", "Invert", "Posterize", "Threshold", "Channel Mixer", "Black & White", "Color Balance", "Photo Filter", "Vibrance", "Selective Color", "Gradient Map"];

/// Hue / Saturation's colour ranges (index into `PhotoAdjustParams::hs_ranges`).
pub const HUE_RANGES: [&str; 6] = ["Reds", "Yellows", "Greens", "Cyans", "Blues", "Magentas"];
/// Their default limits (degrees): begins to act, acts fully, stops acting fully, stops.
pub const HUE_RANGES_DEFAULT: [[f32; 4]; 6] = [[315.0, 345.0, 15.0, 45.0], [15.0, 45.0, 75.0, 105.0], [75.0, 105.0, 135.0, 165.0], [135.0, 165.0, 195.0, 225.0], [195.0, 225.0, 255.0, 285.0], [255.0, 285.0, 315.0, 345.0]];

/// Selective Color's ranges (index into `PhotoAdjustParams::selc`).
pub const SELECTIVE_COLORS: [&str; 9] = ["Reds", "Yellows", "Greens", "Cyans", "Blues", "Magentas", "Whites", "Neutrals", "Blacks"];

/// PhotoAdjust, all on linear values, nothing clamped, `spow(v, e) = sign(v) · |v|^e`:
/// - Exposure: `spow(x · 2^exposure + offset, 1 / gamma)`;
/// - Levels (values in 0..1 of the usual 0..255 scale): `spow((x − in_lo) / (in_hi − in_lo), 1 / levels_gamma) · (out_hi − out_lo) + out_lo`,
///   each channel's own levels (`levels_rgb`) first, then the master ones;
/// - Curves: natural cubic spline through the points (x, y in 0..1) of each channel's curve, then of the
///   master curve (the reference's order), prolonged linearly beyond the end points (a 1024-sample table
///   per curve on the card);
/// - Hue / Saturation: hue rotation around the hexagonal hue (max, min and the middle channel keep
///   their roles, exact at any range), saturation as a move away from or towards L = (max + min) / 2
///   (`+k`: factor 1 / (1 − k), `−k`: factor 1 − k), lightness `+k`: `x + k · max(1 − x, 0)`, `−k`: `x · (1 − k)`;
/// - Brightness / Contrast, by `bc_mode`: 0 `(x · 2^brightness − pivot) · (1 + contrast) + pivot` (stops, pivot
///   0.18, a render). Mode 1 adds brightness / 255, then scales around mid grey by 100 / (100 − c)
///   for positive contrast or (100 + c) / 100 below zero. Modes 2 and 3 apply brightness −150..150
///   to each channel, then contrast −50..100. Mode 2 sets the pivot from the image key (`bc_key`)
///   and keeps the middle channel in proportion between the other two on ProPhoto primaries with
///   the sRGB curve. Mode 3 uses a fixed pivot and adjusts each channel separately.
///
/// `space` / `primaries`: the values the settings apply to. 0 / 0: the working space, linear (a render).
/// A photo document applies Levels, Curves, Hue / Saturation and Brightness / Contrast to its own encoded
/// values: `primaries` 1 sRGB or 2 Adobe RGB (1998) (`LAYER_BLEND_PRIMARIES`) converts the working
/// colours to the document's, `space` 1 (sRGB curve) or 2 (gamma, `gamma_doc`) encodes them, the
/// settings apply, and the result comes back. Exposure works on linear values; on an sRGB document
/// (`space` 1) the reference's own linearisation of the encoded values, a plain gamma 2.2, is used.
#[derive(Clone, Debug, PartialEq, serde::Serialize, serde::Deserialize)]
#[serde(default)]
pub struct PhotoAdjustParams {
    /// Index into `PHOTO_ADJUSTMENTS`.
    pub kind: u32,
    pub mix: f32,
    pub mask_invert: bool,
    /// 0 linear, 1 sRGB curve, 2 gamma `gamma_doc` (see above).
    pub space: u32,
    /// 0 working space, 1 sRGB, 2 Adobe RGB (1998).
    pub primaries: u32,
    pub gamma_doc: f32,
    /// The result kept in 0..1 (the document's values, 8 / 16 bits), as the reference does.
    pub clamp: bool,
    pub exposure: f32,
    pub offset: f32,
    pub gamma: f32,
    pub in_lo: f32,
    pub in_hi: f32,
    pub levels_gamma: f32,
    pub out_lo: f32,
    pub out_hi: f32,
    /// Levels of the red, green and blue channels, each `[in_lo, in_hi, gamma, out_lo, out_hi]`, applied
    /// before the master ones above (the reference's order).
    pub levels_rgb: [[f32; 5]; 3],
    /// Master, red, green, blue: points (x, y) in 0..1, sorted by x; fewer than 2 points = identity.
    pub curves: [Vec<[f32; 2]>; 4],
    /// Degrees.
    pub hue: f32,
    /// −1..1.
    pub saturation: f32,
    /// −1..1.
    pub lightness: f32,
    /// Hue / Saturation in Colorize mode: every pixel takes `colorize_hsl` (hue in degrees, saturation
    /// 0..1, lightness −1..1) and keeps its own HSL lightness (max + min) / 2, lightness applied first.
    pub colorize: bool,
    pub colorize_hsl: [f32; 3],
    /// Hue / Saturation's colour ranges (`HUE_RANGES`): the hues where the range begins to act, acts
    /// fully, stops acting fully, stops (degrees), then its hue (degrees), saturation and lightness
    /// (−100..100, the file's units). Measured: each range weighs the colour by its own hue (linear ramps); the master's hue and
    /// lightness come first, then each range's lightness (towards the largest channel, or the smallest
    /// below 0), the master's saturation (its HSL saturation kept within 1), then each range's hue and
    /// saturation (its factor 1 + weight · (factor − 1)).
    pub hs_ranges: [[f32; 7]; 6],
    /// Stops in mode 0, −100..100 in mode 1, −150..150 in modes 2 and 3.
    pub brightness: f32,
    /// −1..1 in mode 0, −100..100 in mode 1, −50..100 in modes 2 and 3.
    pub contrast: f32,
    pub pivot: f32,
    /// Brightness / Contrast modes are 0 stops and pivot, 1 legacy, 2 image-dependent, 3 per channel.
    pub bc_mode: u32,
    /// Mean of Y^0.2 over the input, with linear Rec. 709 luminance Y. Negative selects mid-grey.
    pub bc_key: f32,
    /// Posterize: the levels per channel (2..255): `min(floor(x · n), n − 1) / (n − 1)` (measured).
    pub posterize: f32,
    /// Threshold: white where the luminance (0.299 R + 0.587 G + 0.114 B) reaches it (0..1), black
    /// elsewhere (measured).
    pub threshold: f32,
    /// Channel Mixer: each output channel's [red, green, blue, constant] (fractions: 1 = 100 %); in
    /// monochrome every channel takes the grey row.
    pub mixer: [[f32; 4]; 3],
    pub mixer_mono: bool,
    pub mixer_gray: [f32; 4],
    /// Black & White: the weights (fractions: 1 = 100 %) of red, yellow, green, cyan, blue, magenta.
    /// Grey = min + (mid - min) * w[the secondary of the two largest channels] + (max - mid) * w[the
    /// largest channel] (measured: exact).
    pub bw_weights: [f32; 6],
    /// Black & White's tint: the colour (document values 0..1) added as its offset from its own Rec.709
    /// luminance, scaled down only as far as needed to stay within 0..1 (measured: exact).
    pub bw_tint: bool,
    pub bw_tint_color: [f32; 3],
    /// Color Balance: the shadows', midtones' and highlights' sliders (cyan-red, magenta-green,
    /// yellow-blue), -100..100 each, and Preserve Luminosity. See `color_balance_channel`.
    pub cb_shadows: [f32; 3],
    pub cb_midtones: [f32; 3],
    pub cb_highlights: [f32; 3],
    pub cb_preserve: bool,
    /// Photo Filter: the filter's colour (document values 0..1), its density (0..1), Preserve
    /// Luminosity. See `photo_filter_matrix`.
    pub pf_color: [f32; 3],
    pub pf_density: f32,
    pub pf_preserve: bool,
    /// Vibrance (-100..100) and Saturation (-100..100). See `vibrance_table`.
    pub vib_amount: f32,
    pub vib_saturation: f32,
    /// Selective Color: for each range (`SELECTIVE_COLORS`), cyan, magenta, yellow, black (fractions:
    /// 1 = 100 %), and Absolute (else Relative). Measured: each range weighs the original colour (the
    /// primaries max - mid, the secondaries mid - min, whites 2 min - 1, blacks 1 - 2 max, neutrals
    /// 1 - |max - 1/2| - |min - 1/2|); a channel v moves by ((-1 - a) k - a), times 1 - v when
    /// relative, kept within -v..1 - v; the ranges' moves add up.
    pub selc: [[f32; 4]; 9],
    pub selc_absolute: bool,
    /// Gradient Map: the stops (location 0..1, red, green, blue in document values 0..1, midpoint
    /// 0..1), the smoothness (0..1) and Reverse. See `gradient_table`.
    pub gm_stops: Vec<[f32; 5]>,
    pub gm_smooth: f32,
    pub gm_reverse: bool,
    /// Gradient Fill (kind 15, a fill layer: the input is not read): the colours are `gm_stops`,
    /// `gm_smooth`, `gm_reverse`; `gf_style` 0 linear, 1 radial, 2 angle, 3 reflected, 4 diamond; the
    /// angle (degrees), scale (1 = 100 %) and offset of the centre (fractions of the image); the
    /// transparency stops (location, opacity, midpoint), smoothed as the colours. Measured: the
    /// gradient spans the chord through the centre along the angle (min(W / |cos|, H / |sin|)), radial,
    /// reflected and diamond reach their end at half of it, angle turns clockwise from the angle.
    pub gf_style: u32,
    pub gf_angle: f32,
    pub gf_scale: f32,
    pub gf_offset: [f32; 2],
    pub gf_trans: Vec<[f32; 3]>,
    /// Colour fill (kind 16): this colour (document values 0..1) wherever the input has alpha, at that
    /// alpha (a layer style's shadow). Kind 17 (no setting): the input's straight colour, opaque.
    pub fill_color: [f32; 3],
}

impl Default for PhotoAdjustParams {
    fn default() -> Self {
        PhotoAdjustParams {
            kind: 0,
            mix: 1.0,
            mask_invert: false,
            space: 0,
            primaries: 0,
            gamma_doc: 2.2,
            clamp: false,
            exposure: 0.0,
            offset: 0.0,
            gamma: 1.0,
            in_lo: 0.0,
            in_hi: 1.0,
            levels_gamma: 1.0,
            out_lo: 0.0,
            out_hi: 1.0,
            levels_rgb: [[0.0, 1.0, 1.0, 0.0, 1.0]; 3],
            curves: [vec![[0.0, 0.0], [1.0, 1.0]], vec![[0.0, 0.0], [1.0, 1.0]], vec![[0.0, 0.0], [1.0, 1.0]], vec![[0.0, 0.0], [1.0, 1.0]]],
            hue: 0.0,
            saturation: 0.0,
            lightness: 0.0,
            colorize: false,
            colorize_hsl: [0.0, 0.25, 0.0],
            hs_ranges: HUE_RANGES_DEFAULT.map(|r| [r[0], r[1], r[2], r[3], 0.0, 0.0, 0.0]),
            brightness: 0.0,
            contrast: 0.0,
            pivot: 0.18,
            bc_mode: 0,
            bc_key: -1.0,
            posterize: 4.0,
            threshold: 0.5,
            mixer: [[1.0, 0.0, 0.0, 0.0], [0.0, 1.0, 0.0, 0.0], [0.0, 0.0, 1.0, 0.0]],
            mixer_mono: false,
            mixer_gray: [0.4, 0.4, 0.2, 0.0],
            bw_weights: [0.4, 0.6, 0.4, 0.6, 0.2, 0.8],
            bw_tint: false,
            bw_tint_color: [225.0 / 255.0, 211.0 / 255.0, 179.0 / 255.0],
            cb_shadows: [0.0; 3],
            cb_midtones: [0.0; 3],
            cb_highlights: [0.0; 3],
            cb_preserve: true,
            // the reference's default Warming Filter (85)
            pf_color: [236.0 / 255.0, 138.0 / 255.0, 0.0],
            pf_density: 0.25,
            pf_preserve: true,
            vib_amount: 0.0,
            vib_saturation: 0.0,
            selc: [[0.0; 4]; 9],
            selc_absolute: false,
            gm_stops: vec![[0.0, 0.0, 0.0, 0.0, 0.5], [1.0, 1.0, 1.0, 1.0, 0.5]],
            gm_smooth: 1.0,
            gm_reverse: false,
            gf_style: 0,
            gf_angle: 90.0,
            gf_scale: 1.0,
            gf_offset: [0.0, 0.0],
            gf_trans: vec![[0.0, 1.0, 0.5], [1.0, 1.0, 0.5]],
            fill_color: [0.0; 3],
        }
    }
}

/// Samples of one curve for the card: `CURVE_SAMPLES` values over 0..1, then the slopes below 0 and above 1.
pub const CURVE_SAMPLES: usize = 1024;

/// Natural cubic spline through `pts` (sorted by x, at least 2), prolonged linearly beyond the end points.
/// Returns the sampled table (`CURVE_SAMPLES` + 2 floats). Fewer than 2 points: identity.
/// Where the reference's toe of a brightening levels gamma `g` joins the pure curve `t^(1/g)` (0..1; 0:
/// no toe). Below it the curve is the cubic starting from black with the slope 2^g that meets the pure
/// curve there with its value and slope (`gamma_curve`). Measured on the reference's Levels ramps; the
/// join point between the gammas measured is interpolated.
pub fn gamma_toe_join(g: f32) -> f32 {
    // (gamma, join in 0..255)
    const T: [(f32, f32); 17] = [
        (1.10, 0.0),
        (1.15, 1.0),
        (1.20, 3.36),
        (1.25, 6.59),
        (1.32, 11.66),
        (1.41, 17.60),
        (1.50, 22.46),
        (1.62, 27.10),
        (1.80, 30.80),
        (2.00, 31.86),
        (2.50, 28.37),
        (3.00, 22.51),
        (3.50, 17.04),
        (4.00, 12.63),
        (5.00, 6.72),
        (7.00, 1.78),
        (9.99, 0.0),
    ];
    let pts = &T;
    if g <= pts[0].0 {
        return 0.0;
    }
    for w in pts.windows(2) {
        if g <= w[1].0 {
            let f = (g - w[0].0) / (w[1].0 - w[0].0);
            return (w[0].1 + (w[1].1 - w[0].1) * f) / 255.0;
        }
    }
    pts[pts.len() - 1].1 / 255.0
}

/// The reference's levels gamma on `t` (0..1): `t^(1/g)`, with its toe near black for a strong
/// brightening gamma (see `gamma_toe_join`).
pub fn gamma_curve(t: f32, g: f32) -> f32 {
    let p = 1.0 / g.max(1e-3);
    let u = gamma_toe_join(g);
    if t <= 0.0 {
        return 0.0;
    }
    if u <= 0.0 || t >= u {
        return t.powf(p);
    }
    let a = 2f32.powf(g);
    let f0 = u.powf(p);
    let d0 = p * u.powf(p - 1.0);
    let b = (3.0 * (f0 - a * u) - u * (d0 - a)) / (u * u);
    let c = (u * (d0 - a) - 2.0 * (f0 - a * u)) / (u * u * u);
    a * t + b * t * t + c * t * t * t
}

/// Levels whose only master setting is its gamma, over channels whose outputs are untouched: each
/// channel's gamma and the master's make one curve (one toe), as the reference applies them (measured).
pub fn levels_merge(ap: &PhotoAdjustParams) -> bool {
    ap.in_lo == 0.0 && ap.in_hi == 1.0 && ap.out_lo == 0.0 && ap.out_hi == 1.0 && ap.levels_rgb.iter().any(|l| *l != [0.0, 1.0, 1.0, 0.0, 1.0]) && ap.levels_rgb.iter().all(|l| l[3] == 0.0 && l[4] == 1.0)
}

/// Color Balance on one channel (measured on the reference's ramps): its three sliders make one levels
/// operation. Shadows: positive, a gamma; negative, an input black point at -s/255 and a gamma.
/// Highlights: positive, an input white point at 1 - h/255 and a gamma; negative, a gamma. The gamma is
/// 2^(s/200 + m/100 + h/200) rounded to two decimals, as the reference's levels field. Exact (within 0.05/255) above a toe near black, where the reference bends a strong gamma
/// (at +-100, up to 3/255 off below 8/255).
pub fn color_balance_channel(x: f32, s: f32, m: f32, h: f32, preserve: bool) -> f32 {
    let r2 = |v: f32| (v * 100.0).round() / 100.0;
    let lo = if s < 0.0 { -s / 255.0 } else { 0.0 };
    let hi = if h > 0.0 { 1.0 - h / 255.0 } else { 1.0 };
    // keeping luminosity, the shadows and highlights only move their end points
    let g = if preserve { r2(2f32.powf(m / 100.0)) } else { r2(2f32.powf(s / 200.0 + m / 100.0 + h / 200.0)) };
    let t = ((x - lo) / (hi - lo).max(1e-6)).clamp(0.0, 1.0);
    gamma_curve(t, g)
}

/// Photo Filter (measured on the reference's files: within 0.15/255): the document's linear values, in
/// XYZ D50 (the ICC connection space), multiplied by 1 - d + d * filter / white, where the filter is its
/// colour in XYZ D50 too; as one matrix on the document's linear RGB. Preserve Luminosity then puts back
/// the encoded values' luma 0.30 / 0.59 / 0.11 with the luminosity blend's ClipColor (in the kernel).
pub fn photo_filter_matrix(ap: &PhotoAdjustParams) -> [[f32; 3]; 3] {
    // the document's linear RGB to XYZ D50 (ICC matrices; the working space: ACEScg's own, D60)
    let t: [[f64; 3]; 3] = match ap.primaries {
        1 => [[0.4360747, 0.3850649, 0.1430804], [0.2225045, 0.7168786, 0.0606169], [0.0139322, 0.0971045, 0.7141733]],
        2 => [[0.6097559, 0.2052401, 0.1492240], [0.3111242, 0.6256560, 0.0632197], [0.0194811, 0.0608902, 0.7448387]],
        _ => [[0.6624542, 0.1340042, 0.1561877], [0.2722287, 0.6740818, 0.0536895], [-0.0055746, 0.0040607, 1.0103391]],
    };
    let decode = |v: f32| -> f64 {
        let v = v.clamp(0.0, 1.0) as f64;
        match ap.space {
            1 => if v <= 0.04045 { v / 12.92 } else { ((v + 0.055) / 1.055).powf(2.4) },
            2 => v.powf(ap.gamma_doc as f64),
            _ => v,
        }
    };
    let f = ap.pf_color.map(decode);
    let mul = |m: &[[f64; 3]; 3], v: [f64; 3]| [0, 1, 2].map(|r| m[r][0] * v[0] + m[r][1] * v[1] + m[r][2] * v[2]);
    let fx = mul(&t, f);
    let w = mul(&t, [1.0; 3]);
    let d = ap.pf_density.clamp(0.0, 1.0) as f64;
    let k = [0, 1, 2].map(|i| 1.0 - d + d * fx[i] / w[i].max(1e-9));
    let ti = crate::dfilm::color::inv(&t);
    // M = T^-1 · diag(k) · T
    let mut m = [[0.0f32; 3]; 3];
    for r in 0..3 {
        for c in 0..3 {
            m[r][c] = (0..3).map(|i| ti[r][i] * k[i] * t[i][c]).sum::<f64>() as f32;
        }
    }
    m
}

/// The image key of the modern Brightness / Contrast (`PhotoAdjustParams::bc_key`) from linear
/// luminances (Rec. 709 weights): the mean of Y^0.2.
pub fn bc_key_of(lum: impl Iterator<Item = f32>) -> f32 {
    let (mut s, mut n) = (0.0f64, 0u64);
    for y in lum {
        s += (y.max(0.0) as f64).powf(0.2);
        n += 1;
    }
    if n == 0 { -1.0 } else { (s / n as f64) as f32 }
}

/// The kernel reads 256 contrast changes, 256 brightness changes, then the matrices from linear
/// document RGB to ProPhoto (D50) and back. It applies brightness first.
pub fn modern_bc_table(ap: &PhotoAdjustParams, bright: &[f32]) -> Vec<f32> {
    let mut out = Vec::with_capacity(530);
    out.extend(photo_bc::contrast(ap.contrast, ap.bc_key, ap.bc_mode == 3));
    out.extend((0..256).map(|j| bright.get(j).copied().unwrap_or(0.0)));
    let doc: [[f64; 3]; 3] = match ap.primaries {
        2 => [[0.6097559, 0.2052401, 0.1492240], [0.3111242, 0.6256560, 0.0632197], [0.0194811, 0.0608902, 0.7448387]],
        _ => [[0.4360747, 0.3850649, 0.1430804], [0.2225045, 0.7168786, 0.0606169], [0.0139322, 0.0971045, 0.7141733]],
    };
    let pro: [[f64; 3]; 3] = [[0.7976749, 0.1351917, 0.0313534], [0.2880402, 0.7118741, 0.0000857], [0.0, 0.0, 0.8252100]];
    let mul = |a: &[[f64; 3]; 3], b: &[[f64; 3]; 3]| -> [[f64; 3]; 3] { std::array::from_fn(|r| std::array::from_fn(|c| (0..3).map(|k| a[r][k] * b[k][c]).sum())) };
    let to_pro = mul(&crate::dfilm::color::inv(&pro), &doc);
    let back = crate::dfilm::color::inv(&to_pro);
    out.extend(to_pro.iter().flatten().map(|v| *v as f32));
    out.extend(back.iter().flatten().map(|v| *v as f32));
    out
}

/// The Gradient Map's colour at `t` (0..1) (measured on the reference's ramps, within 0.1/255): the
/// segment's position bent by its midpoint (two straight pieces), then the colours mixed linearly and,
/// by the smoothness, along a cubic whose slope at each stop (per segment's own position) is the mean
/// of the colour steps on both sides (none beyond the ends), clipped to 0..1. A smoothness between 0
/// and 1 mixes the two linearly (measured at 25, 50 and 75 %).
pub fn gradient_at(stops: &[[f32; 5]], smooth: f32, t: f32) -> [f32; 3] {
    let mut s: Vec<[f32; 5]> = stops.to_vec();
    s.sort_by(|a, b| a[0].total_cmp(&b[0]));
    match s.len() {
        0 => return [t; 3],
        1 => return [s[0][1], s[0][2], s[0][3]],
        _ => {}
    }
    let n = s.len();
    if t <= s[0][0] {
        return [s[0][1], s[0][2], s[0][3]];
    }
    if t >= s[n - 1][0] {
        return [s[n - 1][1], s[n - 1][2], s[n - 1][3]];
    }
    let k = (0..n - 1).find(|&k| t < s[k + 1][0]).unwrap_or(n - 2);
    let h = (s[k + 1][0] - s[k][0]).max(1e-6);
    let mut u = ((t - s[k][0]) / h).clamp(0.0, 1.0);
    let m = s[k + 1][4].clamp(0.05, 0.95);
    u = if u < m { 0.5 * u / m } else { 0.5 + 0.5 * (u - m) / (1.0 - m) };
    let col = |i: usize, c: usize| s[i][1 + c];
    let delta = |i: isize, c: usize| if i < 0 || i as usize >= n - 1 { 0.0 } else { col(i as usize + 1, c) - col(i as usize, c) };
    let (h00, h10, h01, h11) = (2.0 * u * u * u - 3.0 * u * u + 1.0, u * u * u - 2.0 * u * u + u, -2.0 * u * u * u + 3.0 * u * u, u * u * u - u * u);
    std::array::from_fn(|c| {
        let a = col(k, c);
        let b = col(k + 1, c);
        let lin = a + (b - a) * u;
        let t0 = (delta(k as isize - 1, c) + delta(k as isize, c)) / 2.0;
        let t1 = (delta(k as isize, c) + delta(k as isize + 1, c)) / 2.0;
        let cubic = h00 * a + h10 * t0 + h01 * b + h11 * t1;
        // kept within 0..1 (measured: the overshoots are clipped)
        (lin + (cubic - lin) * smooth.clamp(0.0, 1.0)).clamp(0.0, 1.0)
    })
}

/// The Gradient Map as three tables (red, green, blue) over the luma 0.30 / 0.59 / 0.11 (measured).
pub fn gradient_table(ap: &PhotoAdjustParams) -> Vec<f32> {
    let n = CURVE_SAMPLES;
    let cols: Vec<[f32; 3]> = (0..n)
        .map(|i| {
            let t = i as f32 / (n - 1) as f32;
            gradient_at(&ap.gm_stops, ap.gm_smooth, if ap.gm_reverse { 1.0 - t } else { t })
        })
        .collect();
    let mut out = Vec::with_capacity(3 * (n + 2));
    for c in 0..3 {
        out.extend(cols.iter().map(|v| v[c]));
        out.push(0.0);
        out.push(0.0);
    }
    out
}

/// Color Balance as four curve tables (master identity, then red, green, blue), for the Curves kernel.
/// Preserve Luminosity (measured): the shadows' sliders less their largest, the highlights' less their
/// smallest, the midtones' less the middle of their range; the shadows and highlights then make no gamma.
pub fn color_balance_tables(ap: &PhotoAdjustParams) -> Vec<f32> {
    let (mut s, mut m, mut h) = (ap.cb_shadows, ap.cb_midtones, ap.cb_highlights);
    if ap.cb_preserve {
        let max = |z: [f32; 3]| z[0].max(z[1]).max(z[2]);
        let min = |z: [f32; 3]| z[0].min(z[1]).min(z[2]);
        // the middle as an integer division (towards zero), as the reference
        let (sm, hm, mm) = (max(s), min(h), ((max(m) + min(m)) / 2.0).trunc());
        s = s.map(|v| v - sm);
        h = h.map(|v| v - hm);
        m = m.map(|v| v - mm);
    }
    let mut out = curve_table(&[]);
    for k in 0..3 {
        let n = CURVE_SAMPLES;
        let f = |x: f32| color_balance_channel(x, s[k], m[k], h[k], ap.cb_preserve);
        for i in 0..n {
            out.push(f(i as f32 / (n - 1) as f32));
        }
        // slopes beyond the ends (the values stay in 0..1 for 8 / 16-bit documents anyway)
        let d = 1.0 / (n - 1) as f32;
        out.push((f(d) - f(0.0)) / d);
        out.push((f(1.0) - f(1.0 - d)) / d);
    }
    out
}

pub fn curve_table(pts: &[[f32; 2]]) -> Vec<f32> {
    let n = pts.len();
    let mut out = Vec::with_capacity(CURVE_SAMPLES + 2);
    if n < 2 {
        for i in 0..CURVE_SAMPLES {
            out.push(i as f32 / (CURVE_SAMPLES - 1) as f32);
        }
        out.push(1.0);
        out.push(1.0);
        return out;
    }
    let x: Vec<f64> = pts.iter().map(|p| p[0] as f64).collect();
    let y: Vec<f64> = pts.iter().map(|p| p[1] as f64).collect();
    let h: Vec<f64> = (0..n - 1).map(|i| (x[i + 1] - x[i]).max(1e-9)).collect();
    // second derivatives: tridiagonal system, natural ends
    let mut m = vec![0.0f64; n];
    if n > 2 {
        let k = n - 2;
        let mut a = vec![0.0; k];
        let mut b = vec![0.0; k];
        let mut c = vec![0.0; k];
        let mut d = vec![0.0; k];
        for i in 0..k {
            a[i] = h[i];
            b[i] = 2.0 * (h[i] + h[i + 1]);
            c[i] = h[i + 1];
            d[i] = 6.0 * ((y[i + 2] - y[i + 1]) / h[i + 1] - (y[i + 1] - y[i]) / h[i]);
        }
        for i in 1..k {
            let w = a[i] / b[i - 1];
            b[i] -= w * c[i - 1];
            d[i] -= w * d[i - 1];
        }
        let mut sol = vec![0.0; k];
        sol[k - 1] = d[k - 1] / b[k - 1];
        for i in (0..k - 1).rev() {
            sol[i] = (d[i] - c[i] * sol[i + 1]) / b[i];
        }
        m[1..=k].copy_from_slice(&sol);
    }
    let eval = |t: f64| -> f64 {
        let i = match x.iter().position(|&xi| t < xi) {
            Some(0) | None if t < x[0] => 0,
            Some(p) => p - 1,
            None => n - 2,
        };
        let i = i.min(n - 2);
        let dx = h[i];
        let u = t - x[i];
        let v = x[i + 1] - t;
        m[i] * v * v * v / (6.0 * dx) + m[i + 1] * u * u * u / (6.0 * dx) + (y[i] / dx - m[i] * dx / 6.0) * v + (y[i + 1] / dx - m[i + 1] * dx / 6.0) * u
    };
    let slope = |i: usize, at: f64| -> f64 {
        let dx = h[i];
        let u = at - x[i];
        let v = x[i + 1] - at;
        -m[i] * v * v / (2.0 * dx) + m[i + 1] * u * u / (2.0 * dx) - (y[i] / dx - m[i] * dx / 6.0) + (y[i + 1] / dx - m[i + 1] * dx / 6.0)
    };
    let s_lo = slope(0, x[0]);
    let s_hi = slope(n - 2, x[n - 1]);
    for i in 0..CURVE_SAMPLES {
        let t = i as f64 / (CURVE_SAMPLES - 1) as f64;
        let v = if t < x[0] {
            y[0] + s_lo * (t - x[0])
        } else if t > x[n - 1] {
            y[n - 1] + s_hi * (t - x[n - 1])
        } else {
            eval(t)
        };
        out.push(v as f32);
    }
    // slopes used below 0 and above 1: the spline's own if the curve reaches there, else the prolongation
    out.push(if x[0] <= 0.0 { slope(0, 0.0_f64.max(x[0])) } else { s_lo } as f32);
    out.push(if x[n - 1] >= 1.0 { slope(n - 2, 1.0_f64.min(x[n - 1])) } else { s_hi } as f32);
    out
}

/// The luminance a Saturation keeps: that of the working space (ACEScg) or of Rec.709.
#[derive(Clone, Copy, Debug, Default, PartialEq, serde::Serialize, serde::Deserialize)]
pub enum SaturationLuma {
    #[default]
    AcesCg,
    Rec709,
}

impl SaturationLuma {
    pub const ALL: [SaturationLuma; 2] = [SaturationLuma::AcesCg, SaturationLuma::Rec709];

    pub fn name(self) -> &'static str {
        match self {
            SaturationLuma::AcesCg => "ACEScg",
            SaturationLuma::Rec709 => "Rec.709",
        }
    }

    pub fn weights(self) -> [f32; 3] {
        match self {
            SaturationLuma::AcesCg => [0.272_228_7, 0.674_081_8, 0.053_689_5],
            SaturationLuma::Rec709 => [0.2126, 0.7152, 0.0722],
        }
    }
}

/// Saturation: rgb = luminance + (rgb − luminance) × saturation (0 grey, 1 unchanged, above 1
/// more colourful; unbounded). Alpha untouched; the same on premultiplied pixels.
#[derive(Clone, Debug, PartialEq, serde::Serialize, serde::Deserialize)]
#[serde(default)]
pub struct SaturationParams {
    pub saturation: f32,
    pub luma: SaturationLuma,
    pub mix: f32,
    pub mask_invert: bool,
}

impl Default for SaturationParams {
    fn default() -> Self {
        SaturationParams { saturation: 1.0, luma: SaturationLuma::AcesCg, mix: 1.0, mask_invert: false }
    }
}

/// The GradeWheel node of earlier test builds (its wheels are now a tab of the GradeClassic):
/// read back from scenes and turned into a GradeClassic (`to_classic`). It took the black and
/// white points first (they become 0 and 1), then per channel: lift (raises the blacks, white
/// stays), gain (multiplies), gamma (bends the mids), offset (adds), each an amount from 0.
#[derive(Clone, Debug, PartialEq, serde::Serialize, serde::Deserialize)]
#[serde(default)]
pub struct GradeWheelParams {
    /// Per channel (a single number in scenes from before: the same on r, g and b).
    #[serde(deserialize_with = "rgb_or_one")]
    pub blackpoint: [f32; 3],
    #[serde(deserialize_with = "rgb_or_one")]
    pub whitepoint: [f32; 3],
    pub lift: [f32; 3],
    pub gamma: [f32; 3],
    pub gain: [f32; 3],
    pub offset: [f32; 3],
    pub mix: f32,
    pub mask_invert: bool,
}

impl Default for GradeWheelParams {
    fn default() -> Self {
        GradeWheelParams { blackpoint: [0.0; 3], whitepoint: [1.0; 3], lift: [0.0; 3], gamma: [0.0; 3], gain: [0.0; 3], offset: [0.0; 3], mix: 1.0, mask_invert: false }
    }
}

/// An rgb value, or one number for the three (a setting that was a single number before).
fn rgb_or_one<'de, D: serde::Deserializer<'de>>(d: D) -> Result<[f32; 3], D::Error> {
    #[derive(serde::Deserialize)]
    #[serde(untagged)]
    enum V {
        One(f32),
        Rgb([f32; 3]),
    }
    Ok(match <V as serde::Deserialize>::deserialize(d)? {
        V::One(x) => [x; 3],
        V::Rgb(c) => c,
    })
}

impl GradeWheelParams {
    /// The same grade as a GradeClassic: identical, except with both an offset and a gamma (it
    /// added the offset after the gamma, the classic one before) and above the white (its lift
    /// stopped at 1).
    pub fn to_classic(&self) -> GradeClassicParams {
        let four = |v: [f32; 3], a: f32| [v[0], v[1], v[2], a];
        let gain = self.gain.map(|g| 1.0 + g);
        let lift = [0, 1, 2].map(|k| self.lift[k] * gain[k]);
        GradeClassicParams {
            blackpoint: four(self.blackpoint, 0.0),
            whitepoint: four(self.whitepoint, 1.0),
            lift: four(lift, 0.0),
            gain: four(gain, 1.0),
            offset: four(self.offset, 0.0),
            gamma: four(self.gamma.map(|g| 1.0 + g), 1.0),
            black_clamp: false,
            mix: self.mix,
            mask_invert: self.mask_invert,
            ..Default::default()
        }
    }

    /// One channel's value as that node computed it (`k`: channel).
    pub fn apply(&self, x: f32, k: usize) -> f32 {
        let x = (x - self.blackpoint[k]) / (self.whitepoint[k] - self.blackpoint[k]).max(1e-6);
        let mut v = x + self.lift[k] * (1.0 - x).max(0.0);
        v *= 1.0 + self.gain[k];
        v = v.signum() * v.abs().powf(1.0 / (1.0 + self.gamma[k]).max(0.05));
        v + self.offset[k]
    }
}

/// HueShift (checked pixel by pixel against an external reference, error ≤ 1e-5): the image goes to CIE XYZ (sRGB
/// D65 matrix), offset so that `ingray` has X = Z = 0; X and Z multiplied by `saturation`, then by
/// `color_saturation` along the (X, Z) axis of `color`, rotated by `hue_rotation` degrees around
/// Y, all multiplied by `brightness`, then offset towards `outgray`. Linear: one 3 × 3 matrix
/// per setting (`matrix`). Alpha is never touched.
#[derive(Clone, Debug, PartialEq, serde::Serialize, serde::Deserialize)]
#[serde(default)]
pub struct HueShiftParams {
    pub ingray: [f32; 3],
    pub outgray: [f32; 3],
    pub saturation: f32,
    pub color: [f32; 3],
    pub color_saturation: f32,
    pub hue_rotation: f32,
    pub brightness: f32,
    /// r, g, b modified (the others keep the input).
    pub channels: [bool; 3],
    pub unpremult: bool,
    pub mix: f32,
    pub mask_invert: bool,
}

impl Default for HueShiftParams {
    fn default() -> Self {
        HueShiftParams {
            ingray: [0.25; 3],
            outgray: [0.25; 3],
            saturation: 1.0,
            color: [1.0, 0.0, 0.0],
            color_saturation: 1.0,
            hue_rotation: 0.0,
            brightness: 1.0,
            channels: [true; 3],
            unpremult: false,
            mix: 1.0,
            mask_invert: false,
        }
    }
}

impl HueShiftParams {
    /// 3 × 3 matrix (row-major) applied to rgb.
    pub fn matrix(&self) -> [f32; 9] {
        const M: [[f64; 3]; 3] = [[0.412453, 0.357580, 0.180423], [0.212671, 0.715160, 0.072169], [0.019334, 0.119193, 0.950227]];
        let mul = |m: &[[f64; 3]; 3], v: [f64; 3]| [0, 1, 2].map(|r| m[r][0] * v[0] + m[r][1] * v[1] + m[r][2] * v[2]);
        let det = M[0][0] * (M[1][1] * M[2][2] - M[1][2] * M[2][1]) - M[0][1] * (M[1][0] * M[2][2] - M[1][2] * M[2][0])
            + M[0][2] * (M[1][0] * M[2][1] - M[1][1] * M[2][0]);
        // inverse via the (transposed) cofactors
        let mut mi = [[0.0f64; 3]; 3];
        for (r, row) in mi.iter_mut().enumerate() {
            for (c, v) in row.iter_mut().enumerate() {
                let (r1, r2, c1, c2) = ((c + 1) % 3, (c + 2) % 3, (r + 1) % 3, (r + 2) % 3);
                *v = (M[r1][c1] * M[r2][c2] - M[r1][c2] * M[r2][c1]) / det;
            }
        }
        let f = |a: [f32; 3]| a.map(|x| x as f64);
        let (gi, go) = (mul(&M, f(self.ingray)), mul(&M, f(self.outgray)));
        let ca = mul(&M, f(self.color));
        let n = ca[0].hypot(ca[2]);
        let (ux, uz) = if n > 0.0 { (ca[0] / n, ca[2] / n) } else { (1.0, 0.0) };
        let (s, cs, b) = (self.saturation as f64, self.color_saturation as f64, self.brightness as f64);
        // usual rotation direction
        let a = -(self.hue_rotation as f64).to_radians();
        let one = |rgb: [f64; 3]| {
            let [x0, y, z0] = mul(&M, rgb);
            let (mut x, mut z) = ((x0 - y * gi[0] / gi[1]) * s, (z0 - y * gi[2] / gi[1]) * s);
            let p = x * ux + z * uz;
            x += (cs - 1.0) * p * ux;
            z += (cs - 1.0) * p * uz;
            let (x, z) = (x * a.cos() - z * a.sin(), x * a.sin() + z * a.cos());
            let (x, y, z) = (x * b, y * b, z * b);
            mul(&mi, [x + y * go[0] / go[1], y, z + y * go[2] / go[1]])
        };
        // columns: images of the three primaries
        let cols = [one([1.0, 0.0, 0.0]), one([0.0, 1.0, 0.0]), one([0.0, 0.0, 1.0])];
        let mut out = [0.0f32; 9];
        for r in 0..3 {
            for c in 0..3 {
                out[r * 3 + c] = cols[c][r] as f32;
            }
        }
        out
    }
}

/// Noise node types and their recipes (noise_recipes.rs).
mod noise_recipes;
pub use noise_recipes::NOISE_TYPES;
use noise_recipes::NOISE_RECIPES;

/// Noise node: 3D noise evaluated in full-resolution image pixels (identical at all
/// zooms). Octaves too fine for the displayed level are faded out (mean preserved).
#[derive(Clone, Debug, PartialEq, serde::Serialize, serde::Deserialize)]
#[serde(default)]
pub struct NoiseParams {
    /// Index into `NOISE_TYPES`.
    pub kind: u32,
    pub seed: i32,
    pub octaves: f32,
    pub lacunarity: f32,
    pub gain: f32,
    /// Folds the value around its middle.
    pub absolute: bool,
    /// Pattern size (full-resolution image pixels).
    pub scale: f32,
    /// Relative scale x, y, z.
    pub rel_scale: [f32; 3],
    /// Offset (pixels) and rotation (degrees, around the image center).
    pub offset: [f32; 2],
    pub rotate: f32,
    /// Third dimension of the noise (phase).
    pub z: f32,
    /// Animation: z advances by `anim_speed` per second; movement in pixels per second.
    pub anim_speed: f32,
    pub movement: [f32; 2],
    pub low_clip: f32,
    pub high_clip: f32,
    /// −1..1.
    pub brightness: f32,
    pub contrast: f32,
    /// "Detail Attenuation" multiplier (1: default).
    pub detail: f32,
    pub color1: [f32; 4],
    pub color2: [f32; 4],
    pub mix: f32,
    pub mask_invert: bool,
    /// Measurements only: forced recipe (family, frequency, octaves, gain, lacunarity) and
    /// raw output (no distribution curve or output settings).
    #[serde(skip)]
    pub probe: Option<[f32; 5]>,
}

impl Default for NoiseParams {
    fn default() -> Self {
        NoiseParams {
            kind: 1,
            seed: 0,
            octaves: 5.0,
            lacunarity: 2.0,
            gain: 0.5,
            absolute: false,
            scale: 200.0,
            rel_scale: [1.0; 3],
            offset: [0.0; 2],
            rotate: 0.0,
            z: 0.0,
            anim_speed: 0.0,
            movement: [0.0; 2],
            low_clip: 0.0,
            high_clip: 1.0,
            brightness: 0.0,
            contrast: 0.0,
            detail: 1.0,
            color1: [0.0, 0.0, 0.0, 1.0],
            color2: [1.0, 1.0, 1.0, 1.0],
            mix: 1.0,
            mask_invert: false,
            probe: None,
        }
    }
}

impl NoiseParams {
    /// The noise changes from one frame to the next.
    pub fn animated(&self) -> bool {
        self.anim_speed != 0.0 || self.movement != [0.0; 2]
    }

    /// Aux buffer words for the kernel (at time `t`, seconds; `w`, `h`: full-resolution
    /// image).
    pub fn words(&self, t: f32, w: u32, h: u32) -> Vec<u32> {
        let r = self.rotate.to_radians();
        let f = [
            self.octaves.clamp(0.0, 20.0),
            self.lacunarity.max(1.01),
            self.gain,
            self.absolute as u32 as f32,
            self.scale.max(1e-3),
            self.rel_scale[0].max(1e-3),
            self.rel_scale[1].max(1e-3),
            self.rel_scale[2].max(1e-3),
            self.offset[0] + self.movement[0] * t,
            self.offset[1] + self.movement[1] * t,
            r.cos(),
            r.sin(),
            self.z + self.anim_speed * t,
            self.low_clip,
            self.high_clip,
            self.brightness,
            self.contrast,
            self.detail.max(0.0),
            self.color1[0],
            self.color1[1],
            self.color1[2],
            self.color1[3],
            self.color2[0],
            self.color2[1],
            self.color2[2],
            self.color2[3],
            self.mix,
            self.mask_invert as u32 as f32,
            w as f32 * 0.5,
            h as f32 * 0.5,
        ];
        let mut out = vec![0, self.seed as u32];
        out.extend(f.iter().map(|v| v.to_bits()));
        // type recipe
        let r = &NOISE_RECIPES[(self.kind as usize).min(NOISE_RECIPES.len() - 1)];
        let (head, raw) = match self.probe {
            Some(pr) => ([pr[0] as u32, pr[1].to_bits(), pr[2].to_bits(), pr[3].to_bits(), pr[4].to_bits()], 1.0f32),
            // the recipe gives the default values (octaves 5, gain 0.5, lacunarity 2); the
            // knobs always modulate them (before, the recipe forced them: knobs had no effect)
            None => {
                let oct = if r.octaves < 0.0 { self.octaves } else { r.octaves + (self.octaves - 5.0) }.clamp(1.0, 20.0);
                let gain = if r.gain < 0.0 { self.gain } else { (r.gain * self.gain / 0.5).clamp(0.0, 1.0) };
                let lac = if r.lacunarity < 0.0 { self.lacunarity } else { r.lacunarity * self.lacunarity / 2.0 }.max(1.01);
                ([r.family, r.freq.to_bits(), oct.to_bits(), gain.to_bits(), lac.to_bits()], 0.0)
            }
        };
        out.extend(head);
        out.push(raw.to_bits());
        out.extend(r.raw_q.iter().map(|v| v.to_bits()));
        out.extend(r.curve.table().iter().map(|v| v.to_bits()));
        out
    }
}

/// Grade section used alone in a node (same computation as in the Grade).
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, serde::Serialize, serde::Deserialize)]
pub enum ColorOp {
    #[default]
    Exposure,
    Tone,
    Contrast,
    WhiteBalance,
    ColorMixer,
    Vibrance,
    ColorGrading,
    ColorBalance,
    HdrBalance,
    Vignette,
}

impl ColorOp {
    pub const ALL: [ColorOp; 10] = [
        ColorOp::Exposure,
        ColorOp::Tone,
        ColorOp::Contrast,
        ColorOp::WhiteBalance,
        ColorOp::ColorMixer,
        ColorOp::Vibrance,
        ColorOp::ColorGrading,
        ColorOp::ColorBalance,
        ColorOp::HdrBalance,
        ColorOp::Vignette,
    ];

    pub fn name(self) -> &'static str {
        match self {
            ColorOp::Exposure => "Exposure",
            ColorOp::Tone => "Tone",
            ColorOp::Contrast => "Contrast",
            ColorOp::WhiteBalance => "White Balance",
            ColorOp::ColorMixer => "Color Mixer",
            ColorOp::Vibrance => "Vibrance",
            ColorOp::ColorGrading => "Color Grading",
            ColorOp::ColorBalance => "Color Balance",
            ColorOp::HdrBalance => "HDR Balance",
            ColorOp::Vignette => "Vignette",
        }
    }

    /// Section number in `cg_section` (kernels.wgsl).
    pub fn section(self) -> u32 {
        match self {
            ColorOp::Exposure => 0,
            ColorOp::Tone => 1,
            ColorOp::Contrast => 2,
            ColorOp::WhiteBalance => 3,
            ColorOp::ColorMixer => 5,
            ColorOp::ColorBalance => 6,
            ColorOp::HdrBalance => 7,
            ColorOp::ColorGrading => 8,
            ColorOp::Vibrance => 9,
            // not a `cg_section`: the vignette of `cg_finish` alone (k_cop)
            ColorOp::Vignette => 10,
        }
    }
}

/// Settings of a ColorOp node: those of the Grade (only the node's section is used), mix and mask.
#[derive(Clone, Debug, Default, PartialEq, serde::Serialize, serde::Deserialize)]
#[serde(default)]
pub struct ColorOpParams {
    pub op: ColorOp,
    pub grade: GradeParams,
}

/// Remove: `channels` (4 slots): empty = nothing, "all" = all layers,
/// a layer name = the whole layer, "layer.channel" (channel as in the layer: R, G, B, A, Z…)
/// = that channel alone. `keep`: keep only what is chosen (otherwise remove it).
#[derive(Clone, Debug, Default, PartialEq, serde::Serialize, serde::Deserialize)]
#[serde(default)]
pub struct RemoveParams {
    pub keep: bool,
    pub channels: [String; 4],
}

/// What a Remove does to a layer.
#[derive(Clone, Debug, PartialEq)]
pub enum RemoveEffect {
    /// Unchanged.
    Keep,
    /// Removed entirely.
    Drop,
    /// Kept, with only these channels (the others at 0).
    Partial([bool; 4]),
}

impl RemoveParams {
    pub fn effect(&self, layer: &LayerDesc) -> RemoveEffect {
        let mut whole = false;
        let mut picked = [false; 4];
        for c in self.channels.iter().map(|c| c.trim()).filter(|c| !c.is_empty()) {
            if c == "all" || c == layer.name {
                whole = true;
            } else if let Some((l, ch)) = c.rsplit_once('.') {
                if l == layer.name {
                    if let Some(k) = layer.channels.iter().position(|x| x == ch) {
                        if k < 4 {
                            picked[k] = true;
                        }
                    }
                }
            }
        }
        let n = layer.channels.len().min(4);
        let any = picked[..n].iter().any(|&b| b);
        let all = n > 0 && picked[..n].iter().all(|&b| b);
        match (self.keep, whole || all, any) {
            // keep only: chosen fully, partly, or not at all
            (true, true, _) => RemoveEffect::Keep,
            (true, false, true) => RemoveEffect::Partial(picked),
            (true, false, false) => RemoveEffect::Drop,
            // remove
            (false, true, _) => RemoveEffect::Drop,
            (false, false, true) => RemoveEffect::Partial([!picked[0], !picked[1], !picked[2], !picked[3]]),
            (false, false, false) => RemoveEffect::Keep,
        }
    }
}

/// Mask channel: layer of the mask input (empty: rgba) and channel (0-3 in the layer's
/// order, 4: luminance). rgba.alpha by default, as before.
#[derive(Clone, Debug, PartialEq, serde::Serialize, serde::Deserialize)]
#[serde(default)]
pub struct MaskChannel {
    pub layer: String,
    pub channel: u8,
}

impl Default for MaskChannel {
    fn default() -> Self {
        MaskChannel { layer: String::new(), channel: 3 }
    }
}

impl MaskChannel {
    pub fn is_default(&self) -> bool {
        (self.layer.is_empty() || self.layer == RGBA) && self.channel == 3
    }
}

/// After a Write's "keep source" setting changed: its inputs in step with it (the source and
/// mask inputs added, or dropped with their wires; the image input untouched).
pub fn sync_write_inputs(n: &mut Node) {
    if matches!(n.kind, NodeKind::Write { .. }) {
        n.inputs.resize(n.kind.input_names().len(), None);
    }
}

/// New node identifier: unique (time, counter, process), never 0.
pub fn new_uid() -> u64 {
    use std::sync::atomic::{AtomicU64, Ordering};
    static COUNTER: AtomicU64 = AtomicU64::new(0);
    let n = COUNTER.fetch_add(1, Ordering::Relaxed);
    let t = std::time::SystemTime::now().duration_since(std::time::UNIX_EPOCH).map(|d| d.as_nanos()).unwrap_or(0);
    let mut h = blake3::Hasher::new();
    h.update(&t.to_le_bytes());
    h.update(&n.to_le_bytes());
    h.update(&std::process::id().to_le_bytes());
    u64::from_le_bytes(h.finalize().as_bytes()[..8].try_into().unwrap()).max(1)
}

/// Clipboard content for Ctrl+C / Ctrl+V of nodes.
#[derive(serde::Serialize, serde::Deserialize)]
struct Clipboard {
    adam_nodes: u32,
    nodes: Vec<(usize, Node)>,
    /// External sources: (id, name), to reconnect only if it is still the same node.
    ext: Vec<(usize, String)>,
    /// The scene format of the build that copied the nodes (`FORMAT_VERSION`): pasted, they go
    /// through `migrate` as the nodes of a scene of that format do (a toolset saved before the
    /// perceptual Color Mixer kept its classic formulas). Copies made before it said none.
    #[serde(default = "clipboard_format_before")]
    format_version: u32,
    /// Copied as clones (Ctrl+K): each pasted node is a clone of the node it was copied from
    /// (links.rs), not of the pasted copy of its master.
    #[serde(default, skip_serializing_if = "std::ops::Not::not")]
    clones: bool,
}

/// The settings of a node of kind `from` can be pasted onto a node of kind `to`: the same type
/// with the same inputs (a Kernel's come from its code), an OpenFX node or an add-on's only onto the same one.
fn values_fit(from: &NodeKind, to: &NodeKind) -> bool {
    if std::mem::discriminant(from) != std::mem::discriminant(to) {
        return false;
    }
    match (from, to) {
        (NodeKind::Kernel(_), _) => true,
        (NodeKind::Ofx(a), NodeKind::Ofx(b)) | (NodeKind::Addon(a), NodeKind::Addon(b)) => a.plugin == b.plugin,
        // a Write's inputs follow its "keep source" (synced once pasted)
        (NodeKind::Write { .. }, _) => true,
        _ => from.input_names() == to.input_names(),
    }
}

/// Format of the copies (and toolsets) that say none: written by builds of format 1 at most,
/// taken as 1 (those of format 0 cannot be told apart).
fn clipboard_format_before() -> u32 {
    1
}

fn default_true() -> bool {
    true
}

/// Version of the scene file format written by this build (`Graph::format_version`); scenes
/// of an older format go through `migrate` when read.
pub const FORMAT_VERSION: u32 = 2;

fn ser_format_version<S: serde::Serializer>(_: &u32, s: S) -> Result<S::Ok, S::Error> {
    s.serialize_u32(FORMAT_VERSION)
}

#[derive(Default)]
struct Sizes {
    depth: usize,
    known: HashMap<usize, (u32, u32)>,
    visiting: HashSet<usize>,
}

thread_local!(static SIZES: std::cell::RefCell<Sizes> = Default::default());

struct SizeScope;

impl SizeScope {
    fn enter() -> Self {
        SIZES.with_borrow_mut(|s| s.depth += 1);
        Self
    }
}

impl Drop for SizeScope {
    fn drop(&mut self) {
        SIZES.with_borrow_mut(|s| {
            s.depth -= 1;
            if s.depth == 0 {
                s.known.clear();
                s.visiting.clear();
            }
        });
    }
}

#[derive(Default, Clone, serde::Serialize, serde::Deserialize)]
pub struct Graph {
    /// File format version: written as `FORMAT_VERSION`; 0 for a scene written before it
    /// existed. Read back: the version the file had (before `migrate`).
    #[serde(default, serialize_with = "ser_format_version")]
    pub format_version: u32,
    pub nodes: Vec<Option<Node>>,
    /// The current viewer's inputs (keys 1 to 9). Scenes of older builds have four: the others
    /// are read empty.
    #[serde(default, deserialize_with = "de_padded")]
    pub viewer: [Option<usize>; VIEWER_INPUTS],
    #[serde(default)]
    pub viewer_active: usize,
    /// Locked inputs: they keep their node (right-click on the input).
    #[serde(default, deserialize_with = "de_padded")]
    pub viewer_locked: [bool; VIEWER_INPUTS],
    /// Every viewer's inputs once a second viewer was added (New Viewer): the one at
    /// `current_viewer` is a copy of `viewer` / `viewer_active` / `viewer_locked`, which always
    /// hold the current viewer's, so that the keys, the badges, the tools and older builds all
    /// see the viewer in use. Empty: a single viewer, as in the scenes of older builds.
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub viewers: Vec<ViewerInputs>,
    #[serde(default, skip_serializing_if = "is_default")]
    pub current_viewer: usize,
    /// Nodes whose output is kept in memory (node buffer, Ctrl+B), by uid: the tree above them is
    /// not computed again while the work goes on below.
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub buffered: Vec<u64>,
    /// Current timeline frame (not saved: on open, start of the range).
    #[serde(skip)]
    pub frame: i32,
    /// Per-node hash salt (set by the engine): a separately computed result that arrives
    /// (Digital Film grain) changes the hash of the node and of everything downstream.
    #[serde(skip)]
    pub salt: HashMap<usize, u64>,
    /// For pixel-wise nodes, the hash without paint revisions and the sources to check per tile.
    #[serde(skip)]
    pub tile_inputs: HashMap<usize, (u64, Vec<usize>)>,
    /// Matte node shown with its matte as a red overlay on the image (while its clicks are
    /// edited in the viewer; never saved).
    #[serde(skip)]
    pub matte_overlay: Option<usize>,
    /// Exact export under way (set by the engine): nodes computed differently for an export
    /// (Physical Flare in preview quality) change hash, so that the viewer's tiles, computed
    /// between two export batches, are never mixed into the file.
    #[serde(skip)]
    pub exact: bool,
    /// Playback rate (frames / s); 0 = 25.
    #[serde(default)]
    pub fps: f32,
    /// In / out points (I / O), otherwise the range of the sequences.
    #[serde(default)]
    pub in_out: Option<(i32, i32)>,
    /// The viewer's input process: the name of a node the viewed image goes through before it is
    /// displayed (a review LUT or grade; Alt+P over the viewer turns it on). Display only: the
    /// scene's renders never see it. Written only when one is chosen.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub input_process: Option<String>,
    /// Animation frame range when there is no sequence (default 1-100).
    #[serde(default)]
    pub anim_range: Option<(i32, i32)>,
    /// Last value set by the animation: (node uid, path) → (frame, value). A
    /// different value at the same frame was changed by hand (knob, handle…): key.
    #[serde(skip)]
    pub anim_applied: HashMap<(u64, String), (f32, f32)>,
    /// Expressions that failed at the last application (cycle, unknown name…): (node uid,
    /// path) → why. Their settings keep their keyed or static value (knob_expr.rs).
    #[serde(skip)]
    pub expr_errors: HashMap<(u64, String), String>,
    /// Notes placed in the graph (text, drawing): no effect on the computation.
    #[serde(default)]
    pub notes: Vec<StickyNote>,
    /// Annotations drawn on the image in the viewer (review): overlay, never exported.
    #[serde(default)]
    pub annotations: Vec<Annotation>,
    /// Saved graph locations (Ctrl+F7 to Ctrl+F10, back with Shift+F7 to Shift+F10): the graph
    /// point at the centre of the view and the zoom, [x, y, zoom]. No effect on the computation.
    #[serde(default, skip_serializing_if = "no_graph_locations")]
    pub graph_locations: [Option<[f32; 3]>; GRAPH_LOCATIONS],
    /// Linked nodes: last synced state, by node uid (links.rs).
    #[serde(skip)]
    pub link_sync: HashMap<u64, links::LinkSync>,
    /// Add-on Task nodes: their result key and whether it is on disk (set by the engine every
    /// frame, `Engine::workflow_refresh`); such a node is evaluated as a Read of its result.
    #[serde(skip)]
    pub workflow_ready: HashMap<usize, workflow::Served>,
    /// OFX nodes: how many frames came back from their background renders (or the scan of the
    /// plug-ins ended for them), counted in their hash so that the viewer computes them again
    /// (set by the engine, `Engine::ofx_poll`). Never saved.
    #[serde(skip)]
    pub ofx_gen: HashMap<usize, u64>,
    /// Reloads that found frames changed on disk (set by the engine every frame): counted in the
    /// session hash of the nodes that show their input at other frames, whose input's hash holds
    /// the files of the current frame only. Never saved.
    #[serde(skip)]
    pub frames_reloaded: u64,
    /// Inputs emptied when this graph was read because they closed a loop (`cut_loops`): (node,
    /// input). For the window's notice when a scene file is opened, which takes them; the undo
    /// copies and the checkpoints, read the same way, leave them alone. Never saved.
    #[serde(skip)]
    pub loops_cut: Vec<(usize, usize)>,
    /// The group new nodes go into (the uid of the Group node the graph is open on, 0 for the
    /// top level): set by the window from the group it shows. Never saved.
    #[serde(skip)]
    pub open_group: u64,
    /// The scene's views (left, right…), in order; empty: a scene without views, as before
    /// (views.rs). The first is the main view.
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub views: Vec<String>,
    /// The view shown and computed now (`current_view`); never saved, like the frame.
    #[serde(skip)]
    pub view: String,
    /// Last value given to each split setting: (node uid, path) → (view, value); a different
    /// value was changed by hand in that view (`apply_views`).
    #[serde(skip)]
    pub views_applied: HashMap<(u64, String), (String, f32)>,
}

/// Annotation stroke (or text) on the image, in image pixels, on one timeline frame.
#[derive(Clone, Debug, Default, PartialEq, serde::Serialize, serde::Deserialize)]
#[serde(default)]
pub struct Annotation {
    pub frame: i32,
    pub color: [u8; 3],
    /// Thickness in image pixels (text size for a text).
    pub width: f32,
    pub points: Vec<[f32; 2]>,
    /// Non-empty: text placed at the first point.
    pub text: String,
}

/// Graph note, modern sticky-note style: text (font, size), color, freehand drawing.
#[derive(Clone, Debug, PartialEq, serde::Serialize, serde::Deserialize)]
#[serde(default)]
pub struct StickyNote {
    /// Top-left corner and size, in graph units.
    pub pos: [f32; 2],
    pub size: [f32; 2],
    pub text: String,
    pub color: [u8; 3],
    pub font: String,
    pub font_size: f32,
    pub strokes: Vec<NoteStroke>,
    /// Backdrop: translucent frame behind the nodes, title = first
    /// line of the text; moving it carries along the nodes and notes it contains.
    pub backdrop: bool,
    /// The group it is placed in (uid of its Group node, 0: the top level), as a node's.
    #[serde(skip_serializing_if = "is_default")]
    pub group: u64,
}

impl Default for StickyNote {
    fn default() -> Self {
        StickyNote { pos: [0.0, 0.0], size: [260.0, 160.0], text: String::new(), color: [250, 214, 110], font: "Segoe UI".into(), font_size: 16.0, strokes: Vec::new(), backdrop: false, group: 0 }
    }
}

/// Pencil stroke of a note (coordinates relative to the note's corner, graph units).
#[derive(Clone, Debug, PartialEq, serde::Serialize, serde::Deserialize)]
#[serde(default)]
pub struct NoteStroke {
    pub color: [u8; 3],
    pub width: f32,
    pub points: Vec<[f32; 2]>,
}

impl Default for NoteStroke {
    fn default() -> Self {
        NoteStroke { color: [30, 30, 30], width: 2.5, points: Vec::new() }
    }
}

/// Inputs of a viewer (keys 1 to 9).
pub const VIEWER_INPUTS: usize = 9;

/// Viewers a scene holds at most (the first one and those added with New Viewer).
pub const MAX_VIEWERS: usize = 9;

/// One viewer's inputs, as the scene keeps them for each viewer (`Graph::viewers`).
#[derive(Clone, Debug, Default, PartialEq, serde::Serialize, serde::Deserialize)]
#[serde(default)]
pub struct ViewerInputs {
    #[serde(deserialize_with = "de_padded")]
    pub inputs: [Option<usize>; VIEWER_INPUTS],
    pub active: usize,
    #[serde(deserialize_with = "de_padded")]
    pub locked: [bool; VIEWER_INPUTS],
}

/// A fixed list read from a shorter (or longer) one: the scenes of older builds have four viewer
/// inputs; the missing ones are empty, the ones past the end dropped.
fn de_padded<'de, D, T, const N: usize>(d: D) -> Result<[T; N], D::Error>
where
    D: serde::Deserializer<'de>,
    T: serde::Deserialize<'de> + Default + Copy,
{
    struct Padded<T, const N: usize>(std::marker::PhantomData<T>);
    impl<'de, T: serde::Deserialize<'de> + Default + Copy, const N: usize> serde::de::Visitor<'de> for Padded<T, N> {
        type Value = [T; N];
        fn expecting(&self, f: &mut std::fmt::Formatter) -> std::fmt::Result {
            write!(f, "a list of at most {N} values")
        }
        fn visit_seq<A: serde::de::SeqAccess<'de>>(self, mut seq: A) -> Result<[T; N], A::Error> {
            let mut out = [T::default(); N];
            let mut k = 0;
            while let Some(v) = seq.next_element::<T>()? {
                if k < N {
                    out[k] = v;
                }
                k += 1;
            }
            Ok(out)
        }
    }
    d.deserialize_tuple(N, Padded::<T, N>(std::marker::PhantomData))
}

/// Graph locations a scene keeps (F7 to F10).
pub const GRAPH_LOCATIONS: usize = 4;

fn no_graph_locations(l: &[Option<[f32; 3]>; GRAPH_LOCATIONS]) -> bool {
    l.iter().all(Option::is_none)
}

/// A node's size in the graph (graph units, without its thumbnail or label), as the interface
/// draws it: every layout made here (Recompose, the agents' placements) centres on it, so the
/// wires between a node and the Dots under it run straight.
pub const NODE_W: f32 = 160.0;
pub const NODE_H: f32 = 36.0;

impl Graph {
    /// The playback rate, 25 when unset (0), as `fps` says.
    pub fn fps_or_default(&self) -> f32 {
        if self.fps > 0.0 { self.fps } else { 25.0 }
    }

    /// The time of the current frame in seconds (an animated Noise's clock). With `fps` unset it
    /// divided by 1, not 25: a farm render or a script ran the Noise 25 times faster than shown.
    pub fn seconds(&self) -> f32 {
        self.frame as f32 / self.fps_or_default()
    }

    /// A new node; named `name`, or, when another node has that name, a free one ("Grade3" taken:
    /// the first free "Grade1", "Grade2"...). Expressions, `gear-comp --write` and the agent find
    /// nodes by name: a second "Grade3" (the Node menu counts the nodes, and a deleted one frees a
    /// number already given), a plate dropped twice, the agent's "Write" twice made them take the
    /// first node of that name.
    pub fn add(&mut self, name: &str, kind: NodeKind, inputs: Vec<Option<usize>>, pos: [f32; 2]) -> usize {
        let name = if self.nodes.iter().flatten().any(|n| n.name == name) { self.unique_name(name) } else { name.to_string() };
        let n_in = kind.input_names().len();
        let mut inputs = inputs;
        inputs.resize(n_in, None);
        let params = kind.default_params();
        // default thumbnail only on pass nodes (Read, Shuffle)
        let thumb = matches!(kind, NodeKind::Read { .. } | NodeKind::Shuffle { .. });
        // a new Input node of a group takes the number after its group's last one (a new input)
        let mut kind = kind;
        if let NodeKind::GroupInput(ip) = &mut kind {
            ip.number = self.next_input_number(self.open_group);
        }
        // the file name under Reads and Writes
        let show_file = matches!(kind, NodeKind::Read { .. } | NodeKind::Write { .. });
        let node = Node { name, kind, inputs, params, disabled: false, pos, thumb, hide_input: false, hide_mask: false, stamp: false, label: String::new(), show_file, uid: new_uid(), mask_ch: MaskChannel::default(), color: None, bookmark: false, anim: Default::default(), link: None, overrides: Default::default(), is_clone: false, group: self.open_group, split_views: Default::default(), hash: 0 };
        if let Some(i) = self.nodes.iter().position(Option::is_none) {
            self.nodes[i] = Some(node);
            i
        } else {
            self.nodes.push(Some(node));
            self.nodes.len() - 1
        }
    }

    pub fn get(&self, id: usize) -> Option<&Node> {
        self.nodes.get(id).and_then(Option::as_ref)
    }

    pub fn get_mut(&mut self, id: usize) -> Option<&mut Node> {
        self.nodes.get_mut(id).and_then(Option::as_mut)
    }

    pub fn ids(&self) -> impl Iterator<Item = usize> + '_ {
        self.nodes.iter().enumerate().filter_map(|(i, n)| n.as_ref().map(|_| i))
    }

    /// Node shown by the viewer's active input.
    /// Connects a node to a viewer input, unless it is locked.
    pub fn set_viewer(&mut self, k: usize, id: Option<usize>) -> bool {
        if k >= VIEWER_INPUTS || self.viewer_locked[k] {
            return false;
        }
        self.viewer[k] = id;
        true
    }

    /// Connects a node to the active input (no effect if it is locked).
    pub fn set_viewed(&mut self, id: Option<usize>) -> bool {
        self.set_viewer(self.viewer_active, id)
    }

    pub fn viewed(&self) -> Option<usize> {
        self.viewer.get(self.viewer_active).copied().flatten().filter(|&i| self.get(i).is_some())
    }

    /// Viewers in the scene (1 while none was added).
    pub fn viewer_count(&self) -> usize {
        self.viewers.len().max(1)
    }

    /// The current viewer's inputs, as `viewers` keeps them.
    fn live_viewer(&self) -> ViewerInputs {
        ViewerInputs { inputs: self.viewer, active: self.viewer_active, locked: self.viewer_locked }
    }

    /// Viewer `k`'s inputs (the current one's are the live fields); None: no such viewer.
    pub fn viewer_inputs(&self, k: usize) -> Option<ViewerInputs> {
        if k >= self.viewer_count() {
            return None;
        }
        if k == self.current_viewer {
            return Some(self.live_viewer());
        }
        self.viewers.get(k).cloned()
    }

    /// The node viewer `k` shows (its active input), if any.
    pub fn viewed_by(&self, k: usize) -> Option<usize> {
        let v = self.viewer_inputs(k)?;
        v.inputs.get(v.active).copied().flatten().filter(|&i| self.get(i).is_some())
    }

    /// Makes viewer `k` the current one, the one the keys 1 to 9, the graph's badges and every
    /// tool act on. false: there is no such viewer.
    pub fn switch_viewer(&mut self, k: usize) -> bool {
        if k >= self.viewer_count() {
            return false;
        }
        if k == self.current_viewer {
            return true;
        }
        self.sync_viewers();
        let next = self.viewers[k].clone();
        self.viewer = next.inputs;
        self.viewer_active = next.active.min(VIEWER_INPUTS - 1);
        self.viewer_locked = next.locked;
        self.current_viewer = k;
        true
    }

    /// Adds a viewer with no input and returns its index (not made current); None when the scene
    /// already holds `MAX_VIEWERS`.
    pub fn add_viewer(&mut self) -> Option<usize> {
        if self.viewer_count() >= MAX_VIEWERS {
            return None;
        }
        if self.viewers.is_empty() {
            self.viewers.push(self.live_viewer());
            self.current_viewer = 0;
        }
        self.viewers.push(ViewerInputs::default());
        Some(self.viewers.len() - 1)
    }

    /// Removes viewer `k` (never the last one left): the ones after it move down a place, the
    /// current viewer stays the same viewer (the first one, or the second, when it was `k`).
    pub fn remove_viewer(&mut self, k: usize) -> bool {
        if self.viewer_count() <= 1 || k >= self.viewers.len() {
            return false;
        }
        if k == self.current_viewer {
            self.switch_viewer(if k == 0 { 1 } else { 0 });
        }
        self.sync_viewers();
        self.viewers.remove(k);
        if self.current_viewer > k {
            self.current_viewer -= 1;
        }
        if self.viewers.len() <= 1 {
            self.viewers.clear();
            self.current_viewer = 0;
        }
        true
    }

    /// The current viewer's inputs copied into `viewers` (before it is saved or left).
    pub fn sync_viewers(&mut self) {
        let live = self.live_viewer();
        if let Some(v) = self.viewers.get_mut(self.current_viewer) {
            *v = live;
        }
    }

    /// Is node `id`'s output kept in memory (node buffer)?
    pub fn is_buffered(&self, id: usize) -> bool {
        self.get(id).is_some_and(|n| self.buffered.contains(&n.uid))
    }

    /// Node buffer on / off for node `id` (Ctrl+B); returns the new state.
    pub fn toggle_buffer(&mut self, id: usize) -> bool {
        let Some(uid) = self.get(id).map(|n| n.uid) else { return false };
        if let Some(k) = self.buffered.iter().position(|&u| u == uid) {
            self.buffered.remove(k);
            false
        } else {
            self.buffered.push(uid);
            true
        }
    }

    pub fn remove(&mut self, id: usize) {
        // a group's nodes go with it
        if matches!(self.get(id).map(|n| &n.kind), Some(NodeKind::Group(_))) {
            for d in self.descendants(id) {
                self.remove_one(d);
            }
        }
        self.remove_one(id);
    }

    /// `remove` for one node, whatever it holds.
    fn remove_one(&mut self, id: usize) {
        // nodes linked to it keep their current settings and become independent
        if let Some(uid) = self.get(id).map(|n| n.uid) {
            for n in self.nodes.iter_mut().flatten() {
                if n.link == Some(uid) {
                    n.link = None;
                    n.is_clone = false;
                    n.overrides.clear();
                }
            }
        }
        if id < self.nodes.len() {
            self.nodes[id] = None;
        }
        for v in self.viewer.iter_mut().chain(self.viewers.iter_mut().flat_map(|w| w.inputs.iter_mut())) {
            if *v == Some(id) {
                *v = None;
            }
        }
        for n in self.nodes.iter_mut().flatten() {
            for inp in &mut n.inputs {
                if *inp == Some(id) {
                    *inp = None;
                }
            }
        }
    }

    /// Deletes a node while reconnecting the flow: every input it fed (a Merge's A as well as
    /// its B, a mask fed through a Blur) is reconnected to what preceded it. A mask node
    /// (Roto, Cryptomatte…) only rejoins a main input: what precedes it is the base it draws
    /// on, not a mask. (A Merge's A was disconnected, #78.)
    pub fn remove_healing(&mut self, id: usize) {
        let up = self.get(id).and_then(|n| n.inputs.get(n.kind.main_input()).copied().flatten());
        let mask_node = self.get(id).is_some_and(|n| {
            matches!(n.kind, NodeKind::Cryptomatte { .. } | NodeKind::Roto { .. } | NodeKind::Ramp(_) | NodeKind::Mask(_) | NodeKind::RampP(_) | NodeKind::DataMask(_))
        });
        for o in self.ids().collect::<Vec<_>>() {
            if o == id {
                continue;
            }
            if let Some(on) = self.get_mut(o) {
                let main = on.kind.main_input();
                for (k, inp) in on.inputs.iter_mut().enumerate() {
                    if *inp == Some(id) {
                        *inp = if k == main || !mask_node { up } else { None };
                    }
                }
            }
        }
        self.remove(id);
    }

    pub fn depends_on(&self, upstream: usize, node: usize) -> bool {
        let mut stack = vec![upstream];
        let mut seen = HashSet::new();
        while let Some(i) = stack.pop() {
            if i == node {
                return true;
            }
            if !seen.insert(i) {
                continue;
            }
            if let Some(n) = self.get(i) {
                stack.extend(n.inputs.iter().flatten().copied());
            }
        }
        false
    }

    pub fn connect(&mut self, from: usize, to: usize, slot: usize) -> bool {
        if from == to || self.depends_on(from, to) {
            return false;
        }
        if let Some(n) = self.get_mut(to) {
            if slot < n.inputs.len() {
                n.inputs[slot] = Some(from);
                return true;
            }
        }
        false
    }

    /// Builds the per-lobe recomposition tree under a Read, laid out like
    /// the studio's comps: the Read at top right, a horizontal bus of
    /// Dots from which each pass goes down its column, wires only
    /// horizontal or vertical. Per lobe (indirect, direct, albedo columns):
    /// Light under the direct (direct on top, indirect on the left, raw albedo
    /// on the right), then Lobe × (light on top, retouched albedo on the right).
    /// The lobes and additive passes join the main flow in a staircase
    /// (under the diffuse) through the A input of the Merges; beauty alpha
    /// at the end. Lobes: coat, specular, sss, diffuse, each with its three passes.
    ///
    /// A render that also wrote its beauty before denoising (`beauty_noisy`) has its rgba
    /// denoised while the lobes are not: the tree then keeps the denoised beauty and adds only
    /// what was changed, rgba + (the sum − the same sum of the untouched passes). The untouched
    /// sum is the group `denoise_ref` (the same nodes on the same passes, so it is the sum to
    /// the last bit: untouched, the tree gives rgba exactly), and the Switch `keep_denoise`
    /// (1) chooses this, 0 the plain sum of the lobes.
    /// Returns (id of the final node, lobes found, additive passes).
    pub fn build_recompose(&mut self, read: usize, layers: &[LayerDesc]) -> Option<(usize, Vec<String>, Vec<String>)> {
        self.build_recompose_with(read, layers, &[])
    }

    /// `build_recompose`, the Read's Cryptomatte layers known from its file (`Source::crypto`):
    /// they get no Shuffle among the technical passes, whatever their names.
    pub fn build_recompose_with(&mut self, read: usize, layers: &[LayerDesc], crypto: &[CryptoManifest]) -> Option<(usize, Vec<String>, Vec<String>)> {
        const W: f32 = NODE_W;
        const COL: f32 = 440.0; // space between base branches (room for a Grade + Cryptomatte)
        const GROUP_GAP: f32 = 260.0; // extra space between two lobes
        const PIN: f32 = NODE_H * 0.5; // the side inputs, at the middle of the node's height
        let rp = self.get(read)?.pos;
        let has = |n: &str| layers.iter().any(|l| l.name == n);
        let lobes: Vec<&str> = ["coat", "specular", "sss", "diffuse"]
            .into_iter()
            .filter(|l| has(&format!("{l}_direct")) && has(&format!("{l}_indirect")) && has(&format!("{l}_albedo")))
            .collect();
        let extras: Vec<&str> = ["led", "emission"].into_iter().filter(|x| has(x)).collect();
        if lobes.is_empty() {
            return None;
        }
        // columns left of the Read, from left to right: beauty alpha
        // (joins last, at the very bottom), additive passes, then the lobes
        let mut cols: Vec<String> = vec![RGBA.to_string()];
        cols.extend(extras.iter().map(|x| x.to_string()));
        for l in &lobes {
            for p in ["indirect", "direct", "albedo"] {
                cols.push(format!("{l}_{p}"));
            }
        }
        // x positions: one column every COL, plus a gap at each group change
        let group_of = |c: &str| c.split('_').next().unwrap_or(c).to_string();
        let mut xs = vec![0.0f32; cols.len()];
        for k in 1..cols.len() {
            let gap = if group_of(&cols[k]) != group_of(&cols[k - 1]) { GROUP_GAP } else { 0.0 };
            xs[k] = xs[k - 1] + COL + gap;
        }
        let cx_read = rp[0] + W * 0.5;
        let x0 = cx_read - (xs.last().copied().unwrap_or(0.0) + COL + GROUP_GAP);
        let cx_of = |name: &str| x0 + xs[cols.iter().position(|c| c == name).unwrap()];
        let y_bus = rp[1] + 260.0;
        let y_sh = rp[1] + 380.0;
        // room under each pass and under the Light to slip nodes in
        let y_l = rp[1] + 820.0;
        let y_x = rp[1] + 1460.0;
        let y_m = |k: usize| rp[1] + 2000.0 + k as f32 * 260.0;
        let mut n_dot = 0;
        let mut dot = |g: &mut Graph, input: usize, x: f32, y: f32| {
            n_dot += 1;
            g.add(&format!("Dot_r{n_dot}"), NodeKind::Dot, vec![Some(input)], [x, y])
        };

        // the denoised beauty kept (see above): its untouched sum hangs from the bus between
        // the main lobe's albedo column and the Read
        let keep_denoise = has("beauty_noisy");
        let cx_ref = cx_of(&format!("{}_albedo", lobes.last().unwrap())) + (COL + GROUP_GAP) * 0.5;

        // bus: Dot under the Read, then one Dot per column, from right to left
        let mut prev = dot(self, read, cx_read, y_bus);
        let bus_read = prev;
        let mut bus_ref = None;
        if keep_denoise {
            prev = dot(self, prev, cx_ref, y_bus);
            bus_ref = Some(prev);
        }
        let mut shuffles: HashMap<String, usize> = HashMap::new();
        for name in cols.iter().rev() {
            let cx = cx_of(name);
            let d = dot(self, prev, cx, y_bus);
            prev = d;
            // the beauty alpha needs no Shuffle (rgba → rgba does nothing):
            // the wire goes straight down from the bus to the final Merge
            if name == RGBA {
                shuffles.insert(name.clone(), d);
                continue;
            }
            let s = self.add(name, NodeKind::Shuffle { layer: name.clone() }, vec![Some(d)], [cx - W * 0.5, y_sh]);
            shuffles.insert(name.clone(), s);
        }
        // right of the Read: technical passes (N, P, shadow...), free for masks
        let used: Vec<String> = cols.clone();
        let priority = ["N", "P", "alphatransmission", "shadow", "albedo", "depth_extra", "depth"];
        let mut tech: Vec<String> = priority.iter().filter(|p| has(p)).map(|p| p.to_string()).collect();
        for l in layers {
            let n = &l.name;
            if !used.contains(n) && !tech.contains(n) && !is_crypto_layer(n, layers, crypto) {
                tech.push(n.clone());
            }
        }
        let mut prev_r = bus_read;
        for (k, name) in tech.iter().enumerate() {
            let cx = cx_read + GROUP_GAP + (k + 1) as f32 * COL * 0.6;
            let d = dot(self, prev_r, cx, y_bus);
            prev_r = d;
            self.add(name, NodeKind::Shuffle { layer: name.clone() }, vec![Some(d)], [cx - W * 0.5, y_sh]);
        }

        // lobes
        let mut rebuilt: HashMap<&str, usize> = HashMap::new();
        for l in &lobes {
            let (sd, si, sa) = (shuffles[&format!("{l}_direct")], shuffles[&format!("{l}_indirect")], shuffles[&format!("{l}_albedo")]);
            let (cd, ci, ca) = (cx_of(&format!("{l}_direct")), cx_of(&format!("{l}_indirect")), cx_of(&format!("{l}_albedo")));
            let i1 = dot(self, si, ci, y_l + PIN);
            let a1 = dot(self, sa, ca, y_l + PIN);
            let light = self.add(&format!("{l}_light"), NodeKind::LobeLight, vec![Some(sd), Some(i1), Some(a1)], [cd - W * 0.5, y_l]);
            let a2 = dot(self, a1, ca, y_x + PIN);
            let rebuild = self.add(l, NodeKind::LobeRebuild, vec![Some(light), Some(a2)], [cd - W * 0.5, y_x]);
            rebuilt.insert(l, rebuild);
        }

        // main flow under the rightmost lobe, the others in a staircase
        let main = *lobes.last().unwrap();
        let cx_main = cx_of(&format!("{main}_direct"));
        let mut stream = rebuilt[main];
        // what joins the main flow, in order: the other lobes, then the additive passes
        let order: Vec<String> = lobes.iter().rev().skip(1).map(|l| l.to_string()).chain(extras.iter().rev().map(|x| x.to_string())).collect();
        let joining = |name: &str, rebuilt: &HashMap<&str, usize>, passes: &HashMap<String, usize>| rebuilt.get(name).copied().unwrap_or_else(|| passes[name]);
        let column = |name: &str| if lobes.contains(&name) { cx_of(&format!("{name}_direct")) } else { cx_of(name) };
        for (k, name) in order.iter().enumerate() {
            let d = dot(self, joining(name, &rebuilt, &shuffles), column(name), y_m(k) + PIN);
            let m = self.add(&format!("sum{}", k + 1), NodeKind::Merge, vec![Some(d), Some(stream)], [cx_main - W * 0.5, y_m(k)]);
            self.get_mut(m).unwrap().params[0] = 1.0; // plus
            stream = m;
        }
        let kf = order.len();
        let lobe_names = lobes.iter().map(|s| s.to_string()).collect();
        let extra_names = extras.iter().map(|s| s.to_string()).collect();
        let Some(bus_ref) = bus_ref else {
            // beauty alpha: leftmost column, joins last like the others
            let da = dot(self, shuffles[RGBA], cx_of(RGBA), y_m(kf) + PIN);
            let fin = self.add("recompose", NodeKind::Merge, vec![Some(da), Some(stream)], [cx_main - W * 0.5, y_m(kf)]);
            self.get_mut(fin).unwrap().params[0] = 6.0; // rgb from B (sum), alpha from A (beauty)
            return Some((fin, lobe_names, extra_names));
        };

        // the denoised beauty kept. The untouched sum: the same nodes in the same order on the
        // same passes (each Shuffle reading the bus as the tree's do), laid out as the tree
        // above, then folded into the group `denoise_ref`.
        let mut twin: Vec<usize> = Vec::new();
        let mut ref_passes: HashMap<String, usize> = HashMap::new();
        for name in cols.iter().filter(|c| *c != RGBA) {
            let pos = self.get(shuffles[name]).unwrap().pos;
            let s = self.add(&format!("ref_{name}"), NodeKind::Shuffle { layer: name.clone() }, vec![Some(bus_ref)], pos);
            ref_passes.insert(name.clone(), s);
            twin.push(s);
        }
        let mut ref_rebuilt: HashMap<&str, usize> = HashMap::new();
        for l in &lobes {
            let p = |s: &str| ref_passes[&format!("{l}_{s}")];
            let (lp, rp_) = (self.get(self.get(rebuilt[l]).unwrap().inputs[0].unwrap()).unwrap().pos, self.get(rebuilt[l]).unwrap().pos);
            let light = self.add(&format!("ref_{l}_light"), NodeKind::LobeLight, vec![Some(p("direct")), Some(p("indirect")), Some(p("albedo"))], lp);
            let rebuild = self.add(&format!("ref_{l}"), NodeKind::LobeRebuild, vec![Some(light), Some(p("albedo"))], rp_);
            twin.extend([light, rebuild]);
            ref_rebuilt.insert(l, rebuild);
        }
        let mut ref_stream = ref_rebuilt[main];
        for (k, name) in order.iter().enumerate() {
            let m = self.add(&format!("ref_sum{}", k + 1), NodeKind::Merge, vec![Some(joining(name, &ref_rebuilt, &ref_passes)), Some(ref_stream)], [cx_main - W * 0.5, y_m(k)]);
            self.get_mut(m).unwrap().params[0] = 1.0; // plus, as the tree's
            twin.push(m);
            ref_stream = m;
        }
        // the sum, to the Switch (as it is) and to the difference
        let cx_r = cx_main + COL;
        let d_sum = dot(self, stream, cx_main, y_m(kf) + PIN);
        let d_diff = dot(self, d_sum, cx_r, y_m(kf) + PIN);
        // what was changed: B (the sum) − A (the untouched sum), exactly 0 where nothing was
        // (where a pass holds an infinity or a NaN, NaN: as the sum itself would)
        let delta = self.add("denoise_delta", NodeKind::Merge, vec![Some(ref_stream), Some(d_diff)], [cx_r - W * 0.5, y_m(kf + 1)]);
        self.get_mut(delta).unwrap().params[0] = 16.0; // from
        // (only fails without nodes or across groups: never here)
        let group = self.collapse_to_group(&twin).expect("the untouched sum into a group");
        if let Some(gn) = self.get_mut(group) {
            gn.pos = [cx_ref - W * 0.5, y_m(kf + 1)];
        }
        let gname = if self.ids().any(|i| self.get(i).unwrap().name == "denoise_ref") { self.unique_name("denoise_ref") } else { "denoise_ref".to_string() };
        self.get_mut(group).unwrap().name = gname;
        // the denoised beauty + what was changed
        let da = dot(self, shuffles[RGBA], cx_of(RGBA), y_m(kf + 2) + PIN);
        let denoised = self.add("denoised", NodeKind::Merge, vec![Some(da), Some(delta)], [cx_r - W * 0.5, y_m(kf + 2)]);
        self.get_mut(denoised).unwrap().params[0] = 1.0; // plus
        let d_den = dot(self, denoised, cx_r, y_m(kf + 3) + PIN);
        let switch = self.add("keep_denoise", NodeKind::Switch(Box::new(SwitchParams { which: 1.0 })), vec![Some(d_sum), Some(d_den)], [cx_main - W * 0.5, y_m(kf + 3)]);
        // beauty alpha, as without the denoised beauty
        let da2 = dot(self, da, cx_of(RGBA), y_m(kf + 4) + PIN);
        let fin = self.add("recompose", NodeKind::Merge, vec![Some(da2), Some(switch)], [cx_main - W * 0.5, y_m(kf + 4)]);
        self.get_mut(fin).unwrap().params[0] = 6.0; // rgb from B, alpha from A (beauty)
        Some((fin, lobe_names, extra_names))
    }

    /// Writes the scene: into `<file>.tmp-<process>` beside it, then renamed over the file, so a
    /// crash or a full disk never leaves a half-written scene.
    pub fn save(&self, path: &Path) -> anyhow::Result<()> {
        let text = self.file_text()?;
        let name = path.file_name().ok_or_else(|| anyhow::anyhow!("{}: no file name", path.display()))?;
        let tmp = path.with_file_name(format!("{}.tmp-{}", name.to_string_lossy(), std::process::id()));
        let written = std::fs::write(&tmp, text.as_bytes()).and_then(|_| adam_core::platform::rename_replacing(&tmp, path));
        if let Err(e) = written {
            let _ = std::fs::remove_file(&tmp);
            return Err(e.into());
        }
        Ok(())
    }

    /// Publish a complete new version without ever replacing an existing entry.
    /// Two windows can both find the same free version before either finishes.
    pub fn save_new(&self, path: &Path) -> anyhow::Result<()> {
        use std::io::Write;
        let dir = path.parent().ok_or_else(|| anyhow::anyhow!("{}: no parent", path.display()))?;
        let text = self.file_text()?;
        let mut builder = tempfile::Builder::new();
        builder.prefix(".adam-");
        // Like an ordinary scene save, respect the process's umask.
        #[cfg(unix)]
        {
            use std::os::unix::fs::PermissionsExt;
            builder.permissions(std::fs::Permissions::from_mode(0o666));
        }
        let mut temp = builder.tempfile_in(if dir.as_os_str().is_empty() { Path::new(".") } else { dir })?;
        temp.write_all(text.as_bytes())?;
        match temp.into_temp_path().persist_noclobber(path) {
            Ok(()) => Ok(()),
            Err(e) if e.error.kind() == std::io::ErrorKind::AlreadyExists => Err(e.error.into()),
            // Some mounted folders have no rename that refuses an existing file, and Windows
            // refuses it while a virus scan or a sync looks at the file just written.
            Err(_) => self.save_reserved(path),
        }
    }

    /// `save_new` in two steps: the name is taken with an empty file, which only one window can
    /// make, then the scene replaces it as in `save` (which waits for a program holding the file).
    fn save_reserved(&self, path: &Path) -> anyhow::Result<()> {
        drop(std::fs::File::create_new(path)?);
        self.save(path).inspect_err(|_| {
            let _ = std::fs::remove_file(path);
        })
    }

    /// The scene as written in its file (pretty RON); unknown nodes (from a newer Gear Comp) are
    /// written back exactly as they were read.
    pub fn file_text(&self) -> anyhow::Result<String> {
        // every viewer written with the current one's inputs as they are now
        if !self.viewers.is_empty() && self.viewers.get(self.current_viewer) != Some(&self.live_viewer()) {
            let mut g = self.clone();
            g.sync_viewers();
            return g.file_text();
        }
        let pretty = || ron::ser::PrettyConfig::new().compact_structs(true);
        let unknown: Vec<usize> = self.ids().filter(|&i| matches!(self.get(i).map(|n| &n.kind), Some(NodeKind::Unknown { .. }))).collect();
        if unknown.is_empty() {
            return Ok(ron::ser::to_string_pretty(self, pretty())?);
        }
        // each unknown node written with a marker in place of its text, then the marked
        // `Unknown(…)` replaced by that text
        let mut g = self.clone();
        let mut raw = Vec::new();
        for (k, &i) in unknown.iter().enumerate() {
            if let Some(NodeKind::Unknown { kind, ron, .. }) = g.get_mut(i).map(|n| &mut n.kind) {
                raw.push(std::mem::replace(ron, format!("@@adam-raw-{k}@@")));
                kind.clear();
            }
        }
        let mut text = ron::ser::to_string_pretty(&g, pretty())?;
        for (k, r) in raw.iter().enumerate() {
            let marker = format!("\"@@adam-raw-{k}@@\"");
            let m = text.find(&marker).ok_or_else(|| anyhow::anyhow!("unknown node {k} not written"))?;
            let start = text[..m].rfind("Unknown(").ok_or_else(|| anyhow::anyhow!("unknown node {k} not written"))?;
            let after = m + marker.len();
            let rest = text[after..].trim_start();
            let rest = rest.strip_prefix(',').unwrap_or(rest).trim_start();
            if !rest.starts_with(')') {
                anyhow::bail!("unknown node {k} not written");
            }
            let end = text.len() - rest.len() + 1;
            text.replace_range(start..end, r);
        }
        Ok(text)
    }

    /// Compact RON text (undo snapshots).
    /// Ctrl+C: the given nodes, as text (Windows clipboard, pasteable into another Gear Comp).
    /// Inputs to nodes that were not copied keep the id and name of their source.
    pub fn copy_nodes(&self, ids: &[usize]) -> Option<String> {
        ron::to_string(&self.clip_of(ids)?).ok()
    }

    /// The copy of the given nodes (`copy_nodes`): a group copied takes its nodes along.
    fn clip_of(&self, ids: &[usize]) -> Option<Clipboard> {
        let mut ids: Vec<usize> = ids.iter().copied().filter(|&i| self.get(i).is_some()).collect();
        for i in ids.clone() {
            if matches!(self.get(i).map(|n| &n.kind), Some(NodeKind::Group(_))) {
                ids.extend(self.descendants(i));
            }
        }
        let mut seen = HashSet::new();
        ids.retain(|i| seen.insert(*i));
        let nodes: Vec<(usize, Node)> = ids.iter().filter_map(|&i| self.get(i).map(|n| (i, n.clone()))).collect();
        if nodes.is_empty() {
            return None;
        }
        let mut ext = Vec::new();
        for (_, n) in &nodes {
            // (only the listed inputs: an Input node's or a Group's hidden link is made again)
            for s in n.inputs.iter().take(n.kind.input_names().len()).flatten() {
                if !ids.contains(s) {
                    if let Some(sn) = self.get(*s) {
                        ext.push((*s, sn.name.clone()));
                    }
                }
            }
        }
        Some(Clipboard { adam_nodes: 1, nodes, ext, format_version: FORMAT_VERSION, clones: false })
    }

    /// Ctrl+K: the given nodes copied as clones; pasted, each is a clone of the node it was
    /// copied from (of that node's master when it is linked itself). With `force`, the nodes
    /// that are never linked (a Read) are cloned too; groups and their Input / Output nodes
    /// are copied plainly.
    pub fn copy_as_clones(&self, ids: &[usize], force: bool) -> Option<String> {
        let mut clip = self.clip_of(ids)?;
        clip.clones = true;
        for (old, n) in clip.nodes.iter_mut() {
            let can = links::linkable(&n.kind) || (force && links::clonable(&n.kind));
            if !can {
                n.link = None;
                n.is_clone = false;
                n.overrides.clear();
                continue;
            }
            let master = self.master_of(*old).and_then(|m| self.get(m)).map(|m| m.uid).unwrap_or(n.uid);
            n.link = Some(master);
            n.is_clone = true;
            n.overrides.clear();
        }
        ron::to_string(&clip).ok()
    }

    /// Ctrl+V: recreates the copied nodes, the top-left corner of the group at `at` (graph coordinates).
    /// Internal connections recreated; external input kept if its source still exists (same name);
    /// with `attach`, the main input of the head nodes is connected to it.
    /// Returns the created ids, or None if the text is not a copy of Gear Comp nodes.
    pub fn paste_nodes(&mut self, text: &str, at: [f32; 2], attach: Option<usize>) -> Option<Vec<usize>> {
        let clip: Clipboard = parse_renamed(text.trim()).ok()?;
        self.paste_clip(clip, Some(at), attach).map(|(created, _)| created)
    }

    /// `paste_nodes` of a parsed copy: the nodes of the copy's top level (those whose group was
    /// not copied) go into `open_group`, the others stay in their copied group. `at`: None keeps
    /// the copied positions. Returns the created ids and the new uid of each copied uid.
    fn paste_clip(&mut self, mut clip: Clipboard, at: Option<[f32; 2]>, attach: Option<usize>) -> Option<(Vec<usize>, HashMap<u64, u64>)> {
        if clip.nodes.is_empty() {
            return None;
        }
        for (_, n) in clip.nodes.iter_mut() {
            migrate_kind(&mut n.kind, clip.format_version);
            n.kind = known_kind(std::mem::replace(&mut n.kind, NodeKind::Dot), n.inputs.len());
        }
        let copied_uids: HashSet<u64> = clip.nodes.iter().map(|(_, n)| n.uid).collect();
        // the copy's top level: only its positions place it, only its heads attach
        let top = |n: &Node| n.group == 0 || !copied_uids.contains(&n.group);
        let (min_x, min_y) = match at {
            Some(_) => (
                clip.nodes.iter().filter(|(_, n)| top(n)).map(|(_, n)| n.pos[0]).fold(f32::MAX, f32::min),
                clip.nodes.iter().filter(|(_, n)| top(n)).map(|(_, n)| n.pos[1]).fold(f32::MAX, f32::min),
            ),
            None => (0.0, 0.0),
        };
        let at = at.unwrap_or([0.0, 0.0]);
        let mut map = std::collections::HashMap::new();
        let mut created = Vec::new();
        for (old, n) in &clip.nodes {
            let mut node = n.clone();
            if node.kind == NodeKind::Grade {
                node.kind = NodeKind::GradeClassic(Box::new(GradeClassicParams::from_legacy(&node.params)));
            }
            // a group's own nodes keep their places inside it
            if top(n) {
                node.pos = [n.pos[0] - min_x + at[0], n.pos[1] - min_y + at[1]];
            }
            node.name = self.unique_name(&n.name);
            node.inputs = vec![None; n.kind.input_names().len()];
            node.hash = 0;
            node.uid = new_uid();
            let id = if let Some(i) = self.nodes.iter().position(Option::is_none) {
                self.nodes[i] = Some(node);
                i
            } else {
                self.nodes.push(Some(node));
                self.nodes.len() - 1
            };
            map.insert(*old, id);
            created.push(id);
        }
        // expressions naming a node of the copy read that node's copy, as the wires do (renamed
        // copies: Lens2 pasted as Lens4, or into another scene as Lens1, read a node that was not
        // there, or the original)
        let renamed: Vec<(String, String)> =
            clip.nodes.iter().filter_map(|(old, n)| self.get(map[old]).filter(|c| c.name != n.name).map(|c| (n.name.clone(), c.name.clone()))).collect();
        if !renamed.is_empty() {
            let pairs: Vec<(&str, &str)> = renamed.iter().map(|(a, b)| (a.as_str(), b.as_str())).collect();
            for &id in &created {
                if let Some(n) = self.nodes.get_mut(id).and_then(Option::as_mut) {
                    for c in n.anim.values_mut().filter(|c| c.has_expr()) {
                        c.expr = knob_expr::rename_node_refs_all(&c.expr, &pairs);
                    }
                }
            }
        }
        // links: to the pasted copy of the master, else to the master still in the scene (clones:
        // to the node copied, still in the scene)
        let uids: HashMap<u64, u64> = clip.nodes.iter().map(|(old, n)| (n.uid, self.get(map[old]).map(|c| c.uid).unwrap_or(0))).collect();
        // groups: the pasted nodes of a copied group are in its copy, the others in the open group;
        // a group's exposed settings read its copied nodes
        for (old, n) in &clip.nodes {
            let group = if top(n) { self.open_group } else { uids.get(&n.group).copied().unwrap_or(0) };
            // an Input pasted into a group: a new input of it, after its last one
            let number = (top(n) && matches!(n.kind, NodeKind::GroupInput(_))).then(|| self.next_input_number(group));
            if let Some(c) = self.get_mut(map[old]) {
                c.group = group;
                if let (NodeKind::GroupInput(ip), Some(k)) = (&mut c.kind, number) {
                    ip.number = k;
                }
                if let NodeKind::Group(gp) = &mut c.kind {
                    for k in gp.knobs.iter_mut() {
                        if let Some(u) = uids.get(&k.node) {
                            k.node = *u;
                        }
                    }
                }
            }
        }
        for &id in &created {
            let link = self.get(id).and_then(|n| n.link);
            let Some(u) = link else { continue };
            let new = if clip.clones { self.find_uid(u).map(|_| u) } else { uids.get(&u).copied().or_else(|| self.find_uid(u).map(|_| u)) };
            if let Some(n) = self.get_mut(id) {
                n.link = new;
                if new.is_none() {
                    n.overrides.clear();
                    n.is_clone = false;
                }
            }
        }
        // never one of the nodes just made (a node deleted since the copy, or a stale selection to
        // attach to, leaves its number free for them: a copy read itself, a cycle)
        let attach = attach.filter(|a| !created.contains(a));
        for (old, n) in &clip.nodes {
            let id = map[old];
            let main = n.kind.main_input();
            // (the nodes inside a copied group never attach to the node under the paste)
            let attach = attach.filter(|_| top(n));
            let mut inputs = vec![None; n.kind.input_names().len()];
            for (k, inp) in n.inputs.iter().enumerate().take(inputs.len()) {
                inputs[k] = match inp {
                    Some(s) if map.contains_key(s) => Some(map[s]),
                    Some(_) if k == main && attach.is_some() => attach,
                    Some(s) if created.contains(s) => None,
                    Some(_) if !top(n) => None,
                    Some(s) => {
                        let name = clip.ext.iter().find(|(i, _)| i == s).map(|(_, nm)| nm.as_str());
                        self.get(*s).filter(|sn| Some(sn.name.as_str()) == name).map(|_| *s)
                    }
                    None if k == main && attach.is_some() && !n.kind.input_names().is_empty() => attach,
                    None => None,
                };
            }
            if let Some(nn) = self.get_mut(id) {
                nn.inputs = inputs;
            }
        }
        self.sync_groups();
        Some((created, uids))
    }

    /// Ctrl+Alt+V: the settings of a copied node written onto each node of `targets` of its type
    /// (for each target, the first copied node of the same type; an OpenFX plug-in only onto the
    /// same plug-in): its type's settings, numbered settings, mask channel, keys and expressions.
    /// The targets stay where they are, with their name, wires, links and look; a Read keeps the
    /// source it has opened (`Engine::paste_values` opens the pasted file). Returns the nodes
    /// changed, or None when `text` is no copy of nodes.
    pub fn paste_values(&mut self, text: &str, targets: &[usize]) -> Option<Vec<usize>> {
        let mut clip: Clipboard = parse_renamed(text.trim()).ok()?;
        if clip.nodes.is_empty() {
            return None;
        }
        for (_, n) in clip.nodes.iter_mut() {
            migrate_kind(&mut n.kind, clip.format_version);
            n.kind = known_kind(std::mem::replace(&mut n.kind, NodeKind::Dot), n.inputs.len());
            if n.kind == NodeKind::Grade {
                n.kind = NodeKind::GradeClassic(Box::new(GradeClassicParams::from_legacy(&n.params)));
            }
        }
        let mut changed = Vec::new();
        for &t in targets {
            let Some(tn) = self.get(t) else { continue };
            let Some((_, src)) = clip.nodes.iter().find(|(_, s)| values_fit(&s.kind, &tn.kind)) else { continue };
            let n = self.get_mut(t).expect("target");
            let mut kind = src.kind.clone();
            if let (NodeKind::Read { source: kept, .. }, NodeKind::Read { source, .. }) = (&n.kind, &mut kind) {
                *source = *kept;
            }
            n.kind = kind;
            n.params = src.params;
            n.mask_ch = src.mask_ch.clone();
            n.anim = src.anim.clone();
            // a Kernel's code declares its inputs
            kernel::sync_node(n);
            workflow::sync_node(n);
            sync_write_inputs(n);
            changed.push(t);
        }
        Some(changed)
    }

    /// The name node `id` takes when renamed from `old` to `wanted`: empty, it keeps `old`; taken by
    /// another node, a free one ("Blur1" taken: "Blur2"…). Two nodes of one name made expressions
    /// read the first of them, and an empty name broke them.
    pub fn free_name(&self, id: usize, old: &str, wanted: &str) -> String {
        let w = wanted.trim();
        if w.is_empty() {
            return old.to_string();
        }
        if self.nodes.iter().enumerate().any(|(i, n)| i != id && n.as_ref().is_some_and(|n| n.name == w)) {
            return self.unique_name(w);
        }
        w.to_string()
    }

    /// Free name: a pasted "Grade3" becomes "Grade4", "Grade5"… depending on what exists.
    pub fn unique_name(&self, name: &str) -> String {
        let base = name.trim_end_matches(|c: char| c.is_ascii_digit());
        let base = if base.is_empty() { name } else { base };
        let taken = |s: &str| self.nodes.iter().flatten().any(|n| n.name == s);
        (1..).map(|k| format!("{base}{k}")).find(|s| !taken(s)).unwrap()
    }

    pub fn to_ron_string(&self) -> String {
        let timeline = self.nodes.iter().flatten().any(|n| matches!(&n.kind, NodeKind::Read { path, .. } if is_timeline_read(path)));
        let animated = self.nodes.iter().flatten().any(|n| !n.anim.is_empty());
        let viewed = !self.views.is_empty();
        if !timeline && !animated && !viewed && self.viewers.is_empty() {
            return ron::to_string(self).unwrap_or_default();
        }
        let mut g = self.clone();
        // every viewer saved with the current one's inputs as they are now
        g.sync_viewers();
        // a sequence Read changes source on every frame, a Read of a file per view (or of a
        // multi-view file) on every view: not a scene modification
        for n in g.nodes.iter_mut().flatten() {
            if let NodeKind::Read { source, path, .. } = &mut n.kind {
                if is_timeline_read(path) || viewed {
                    *source = 0;
                }
            }
        }
        // nor do the values the curves give at the frame shown, or the split settings in the view shown
        g.settle_anim();
        g.settle_views();
        g.sync_links();
        ron::to_string(&g).unwrap_or_default()
    }

    /// Scenes saved before a node type was renamed: an unknown variant whose name
    /// ends in "Grade" is the classic Grade under an old name, read back as GradeClassic.
    pub fn load(path: &Path) -> anyhow::Result<Graph> {
        Self::from_ron_str(&std::fs::read_to_string(path)?)
    }

    pub fn from_ron_str(text: &str) -> anyhow::Result<Graph> {
        Self::read_graph(text, true)
    }

    /// Undo keeps the task and wires from the snapshot, even if the add-on has changed them since.
    pub fn from_snapshot(text: &str) -> anyhow::Result<Graph> {
        Self::read_graph(text, false)
    }

    fn read_graph(text: &str, sync_tasks: bool) -> anyhow::Result<Graph> {
        let mut g: Graph = parse_renamed(text)?;
        let from = g.format_version;
        migrate(&mut g, from);
        for n in g.nodes.iter_mut().flatten() {
            n.kind = known_kind(std::mem::replace(&mut n.kind, NodeKind::Dot), n.inputs.len());
        }
        // identifiers: old scenes (without any) or duplicates (scene copied by hand)
        let mut seen = std::collections::HashSet::new();
        for n in g.nodes.iter_mut().flatten() {
            if n.uid == 0 || !seen.insert(n.uid) {
                n.uid = new_uid();
                seen.insert(n.uid);
            }
        }
        for n in g.nodes.iter_mut().flatten() {
            // a Kernel's inputs follow its code (a scene edited by hand)
            kernel::sync_node(n);
            // a Workflow's settings and inputs follow its add-on
            if sync_tasks {
                workflow::sync_node(n);
            }
            let want = n.kind.input_names().len();
            n.inputs.resize(want, None);
            if n.kind == NodeKind::Grade && n.params[7] == 0.0 && n.params[8] == 0.0 {
                n.params[7] = 1.0; // mix added afterwards
            }
            // old numbered Grade → full classic Grade (unchanged result)
            if n.kind == NodeKind::Grade {
                n.kind = NodeKind::GradeClassic(Box::new(GradeClassicParams::from_legacy(&n.params)));
            }
        }
        // the groups' hidden links (an Input's, a Group's Output), dropped above with the inputs
        // no node lists
        g.sync_groups();
        // a scene whose wires make a loop (edited by hand, or saved before the graph refused one)
        g.loops_cut = g.cut_loops();
        // an active viewer input past the last one (a scene edited by hand): the viewer showed nothing, the
        // keys 1 to 4 could not show a node on it, and a comparison of the inputs read past the list
        if g.viewer_active >= VIEWER_INPUTS {
            g.viewer_active = 0;
        }
        // the viewers' list (a scene edited by hand): a single one is no list, the current one
        // inside it, each active input in its inputs
        if g.viewers.len() <= 1 {
            g.viewers.clear();
            g.current_viewer = 0;
        } else if g.current_viewer >= g.viewers.len() {
            g.current_viewer = 0;
        }
        g.sync_viewers();
        for v in &mut g.viewers {
            if v.active >= VIEWER_INPUTS {
                v.active = 0;
            }
        }
        Ok(g)
    }

    /// Empties each input that closes a loop (A reads B, which reads A; a node reading itself) and
    /// returns them: (node, input). `connect` refuses to make one, so the walks up the inputs (the layers, the
    /// evaluation) expect none: with one they never end, and the window stops answering.
    pub fn cut_loops(&mut self) -> Vec<(usize, usize)> {
        // 0: not seen, 1: on the path being walked, 2: done (nothing under it leads back)
        let mut state = vec![0u8; self.nodes.len()];
        let mut cut = Vec::new();
        for root in 0..self.nodes.len() {
            if state[root] != 0 || self.nodes[root].is_none() {
                continue;
            }
            state[root] = 1;
            // (node, next input to look at): no recursion, a long chain is walked too
            let mut path = vec![(root, 0usize)];
            while let Some(&(i, k)) = path.last() {
                let Some(input) = self.get(i).and_then(|n| n.inputs.get(k).copied()) else {
                    state[i] = 2;
                    path.pop();
                    continue;
                };
                if let Some(top) = path.last_mut() {
                    top.1 += 1;
                }
                let Some(src) = input.filter(|&s| self.get(s).is_some()) else { continue };
                match state[src] {
                    0 => {
                        state[src] = 1;
                        path.push((src, 0));
                    }
                    1 => {
                        if let Some(n) = self.get_mut(i) {
                            n.inputs[k] = None;
                            cut.push((i, k));
                        }
                    }
                    _ => {}
                }
            }
        }
        cut
    }

    pub fn rehash(&mut self, sources: &[Arc<Source>]) {
        // the groups' hidden links follow their inputs and Output nodes
        self.sync_groups();
        // linked nodes take their master's settings first
        self.sync_links();
        // a scene with views: the settings split per view take the current view's value (a
        // change made by hand kept for the view it was made in)
        if !self.views.is_empty() {
            self.apply_views();
        }
        let mut memo = HashMap::new();
        let mut tiles = std::mem::take(&mut self.tile_inputs);
        tiles.clear();
        for id in self.ids() {
            self.hash_of(id, sources, &mut memo, &mut HashSet::new(), None, &mut tiles);
        }
        self.tile_inputs = tiles;
        for (id, h) in memo {
            if let Some(n) = self.get_mut(id) {
                n.hash = h;
            }
        }
    }

    /// The hash of node `id` as `rehash` computes it, without what only holds in this session:
    /// the Reads' source numbers and paths as written (their files' names and stamps stay), the
    /// counters that only say a background result arrived (Digital Film grain, OpenFX frames).
    /// The same image gives the same value in another session or process (the DiskCache node's
    /// files on disk are named by it). `exact`: the export mode it is computed for.
    pub fn stable_hash(&self, id: usize, sources: &[Arc<Source>], exact: bool) -> u64 {
        self.hash_of(id, sources, &mut HashMap::new(), &mut HashSet::new(), Some(exact), &mut HashMap::new())
    }

    /// `stable`: None for the session's hash (`rehash`), Some(export mode) for `stable_hash`.
    fn hash_of(
        &self,
        id: usize,
        sources: &[Arc<Source>],
        memo: &mut HashMap<usize, u64>,
        visiting: &mut HashSet<usize>,
        stable: Option<bool>,
        tiles: &mut HashMap<usize, (u64, Vec<usize>)>,
    ) -> u64 {
        if let Some(&h) = memo.get(&id) {
            return h;
        }
        if !visiting.insert(id) {
            return 0;
        }
        let Some(node) = self.get(id) else { return 0 };
        let mut h = blake3::Hasher::new();
        // settings as raw bytes (their text form cost ms per frame on big paint strokes)
        match &node.kind {
            // the file itself (name and stamp, below) says which image it is, not where this
            // session put it or how the scene writes its path
            NodeKind::Read { .. } if stable.is_some() => {
                let mut k = node.kind.clone();
                if let NodeKind::Read { source, path, .. } = &mut k {
                    *source = 0;
                    path.clear();
                }
                hash_ser::feed(&mut h, &k);
            }
            // Measure: its image is its input's; its settings and the value it measured change
            // nothing downstream (an expression reading the value changes its own node's hash)
            NodeKind::Measure(_) => {
                h.update(b"Measure");
            }
            kind => hash_ser::feed(&mut h, kind),
        }
        if let NodeKind::Ocio(_) = &node.kind {
            h.update(ocio_node::hash_extra(node).as_bytes());
        }
        if let NodeKind::Noise(np) = &node.kind {
            if let Some(p) = np.probe {
                h.update(bytemuck::bytes_of(&p));
            }
        }
        h.update(&[node.disabled as u8]);
        h.update(bytemuck::bytes_of(&node.params));
        if !node.mask_ch.is_default() {
            h.update(node.mask_ch.layer.as_bytes());
            h.update(&[node.mask_ch.channel]);
        }
        // (a Digital Film's salt only counts its switches between provisional and final grain)
        if let Some(s) = self.salt.get(&id).filter(|_| stable.is_none() || !matches!(node.kind, NodeKind::DigitalFilm(_))) {
            h.update(&s.to_le_bytes());
        }
        if let NodeKind::PhysicalFlare(lp) = &node.kind {
            if stable.unwrap_or(self.exact) && lp.quality != PhysicalFlareQuality::Final {
                h.update(b"exact");
            }
        }
        if let NodeKind::DigitalFilm(dp) = &node.kind {
            // frames kept on disk from before the grain was added to the image as it is
            if dp.grain_only {
                h.update(b"grain added");
            }
            if dp.animate_grain {
                h.update(&self.frame.to_le_bytes());
            }
        }
        if let NodeKind::Tracker(tp) = &node.kind {
            if tp.animated() {
                h.update(&self.frame.to_le_bytes());
            }
        }
        // Auto Cryptomatte: one file per frame analysed (a photo's stands for every frame)
        if let NodeKind::AiCryptomatte(ap) = &node.kind {
            h.update(&ap.file_frame(self.frame).map_or(i64::MIN, i64::from).to_le_bytes());
        }
        // Matte: one matte per frame (its revision is in the settings)
        if let NodeKind::Matte(_) = &node.kind {
            h.update(&self.frame.to_le_bytes());
            h.update(&[(self.matte_overlay == Some(id)) as u8]);
        }
        if let NodeKind::PlanarTracker(pp) = &node.kind {
            if pp.animated() {
                h.update(&self.frame.to_le_bytes());
            }
        }
        // warp nodes: motion blur between frames, concatenation switch
        warp::feed_hash(self, id, &mut h);
        if let NodeKind::Camera(cp) = &node.kind {
            if cp.animated() {
                h.update(&self.frame.to_le_bytes());
            }
        }
        // Scatter Points: moving points are somewhere else on every frame
        if let NodeKind::ScatterPoints(sp) = &node.kind {
            if sp.moving() {
                h.update(&self.frame.to_le_bytes());
            }
        }
        // Bokeh: the lens its linked camera gives at this frame (a focus pull renders each frame
        // anew; a cached frame is not reused once the camera changed)
        if let NodeKind::Bokeh(bp) = &node.kind {
            if bp.real_lens {
                if let Some(l) = bokeh::camera_lens(self, id, self.frame) {
                    h.update(b"camera lens");
                    for v in [l.focal_length, l.fstop.unwrap_or(0.0), l.focus_distance.unwrap_or(0.0)] {
                        h.update(&v.to_le_bytes());
                    }
                }
            }
        }
        // Render3D, VectorGenerator, Retime, TemporalSmooth, TimeOffset: they look at other frames
        if matches!(&node.kind, NodeKind::Render3D(_) | NodeKind::VectorGenerator(_) | NodeKind::Retime(_) | NodeKind::TemporalSmooth(_) | NodeKind::TimeOffset { .. }) {
            h.update(&self.frame.to_le_bytes());
        }
        // the nodes that show their input at other frames: their input's hash is the one at the
        // current frame, which a key only the other frames see leaves alone (the old image stayed),
        // so the key curves upstream count too; and in the session, the frames a Reload found
        // changed on disk (the files upstream are the current frame's)
        let time = matches!(&node.kind, NodeKind::TimeOffset { .. } | NodeKind::FrameHold(_) | NodeKind::FrameRange(_) | NodeKind::Retime(_));
        if time || matches!(&node.kind, NodeKind::Render3D(_) | NodeKind::VectorGenerator(_) | NodeKind::TemporalSmooth(_)) {
            self.feed_upstream_anim(id, &mut h);
            if stable.is_none() {
                h.update(&self.frames_reloaded.to_le_bytes());
            }
        }
        // FrameRange: the input frame shown (the same beyond the ends); FrameHold with an
        // increment: the frame (a plain hold shows the same image on every frame)
        if let NodeKind::FrameRange(rp) = &node.kind {
            h.update(&rp.source_frame(self.frame).map_or(i64::MIN, i64::from).to_le_bytes());
        }
        if let NodeKind::FrameHold(fp) = &node.kind {
            if fp.increment >= 0.5 {
                h.update(&self.frame.to_le_bytes());
            }
        }
        if let NodeKind::ReadGeo(gp) = &node.kind {
            if gp.animated {
                h.update(&self.frame.to_le_bytes());
            }
        }
        if let NodeKind::Expression(ep) = &node.kind {
            if ep.animated() {
                h.update(&self.frame.to_le_bytes());
            }
        }
        if let NodeKind::Kernel(kp) = &node.kind {
            if kp.animated() {
                h.update(&self.frame.to_le_bytes());
            }
            kernel::feed_probes_hash(self, id, kp, sources, &mut h);
        }
        // Add-on Task: its result key, and the result frame shown once the result is on disk
        if let NodeKind::Workflow(_) = &node.kind {
            if let Some(s) = self.workflow_ready.get(&id) {
                h.update(s.key.as_bytes());
                if let Some(info) = &s.info {
                    // the run that made the result too: a run under the same key replaces the frames
                    h.update(b"served");
                    h.update(info.job_id.as_bytes());
                    h.update(&(s.index_at(self.frame) as u32).to_le_bytes());
                }
            }
        }
        if let NodeKind::Noise(np) = &node.kind {
            if np.animated() {
                h.update(&self.frame.to_le_bytes());
                h.update(&self.fps.to_le_bytes());
            }
        }
        // OFX, add-ons: a plug-in is told the time and may use it (its own animation, a seed): one
        // image per frame
        if let NodeKind::Ofx(_) | NodeKind::Addon(_) = &node.kind {
            h.update(&self.frame.to_le_bytes());
            h.update(&self.fps.to_le_bytes());
            // the frames its plug-in rendered in the background since: what it shows changed
            if stable.is_none() {
                h.update(&self.ofx_gen.get(&id).copied().unwrap_or(0).to_le_bytes());
            }
        }
        // RotoPaint, Roto, Mask: strokes and shapes with a lifetime show on some frames only; the
        // hash takes which ones show now (nothing when they all show on every frame)
        if let NodeKind::RotoPaint { strokes } = &node.kind {
            feed_alive(&mut h, strokes.iter().map(|s| s.lifetime), self.frame);
        }
        if let NodeKind::Roto { shapes, .. } = &node.kind {
            feed_alive(&mut h, shapes.iter().map(|s| s.lifetime), self.frame);
        }
        if let NodeKind::Mask(mp) = &node.kind {
            feed_alive(&mut h, mp.shapes.iter().map(|s| s.lifetime), self.frame);
        }
        if let NodeKind::Read { source, .. } = node.kind {
            if let Some(s) = sources.get(source) {
                h.update(s.name.as_bytes());
                h.update(s.file_stamp.as_bytes());
            }
        }
        // views: the input a JoinViews passes, the view a OneView / ShuffleViews shows, every
        // view's value of the split settings (a view shown through a OneView changes with them)
        if let NodeKind::JoinViews(jp) = &node.kind {
            h.update(&(jp.current as u64).to_le_bytes());
        }
        if let Some(v) = views::source_view(&node.kind, self.current_view()) {
            h.update(b"view:");
            h.update(v.as_bytes());
        }
        if !node.split_views.is_empty() {
            hash_ser::feed(&mut h, &node.split_views);
        }
        // Text: the tokens' values the graph knows (the others come through the salt, `text_salts`)
        if let NodeKind::Text(tp) = &node.kind {
            if tp.uses_frame() {
                h.update(&self.frame.to_le_bytes());
            }
            if tp.uses_fps() {
                h.update(&self.fps.to_le_bytes());
            }
            if tp.uses_node() {
                h.update(node.name.as_bytes());
            }
        }
        for &j in node.inputs.iter().flatten() {
            self.hash_of(j, sources, memo, visiting, stable, tiles);
        }
        let finish = |mut h: blake3::Hasher, local: bool| {
            for inp in &node.inputs {
                if let Some(j) = inp {
                    let image = memo.get(j).copied().unwrap_or_default();
                    let key = if local { tiles.get(j).map_or(image, |t| t.0) } else { image };
                    h.update(&key.to_le_bytes());
                } else {
                    h.update(b"none");
                }
            }
            u64::from_le_bytes(h.finalize().as_bytes()[..8].try_into().unwrap())
        };
        // Whole-image caches (including intermediate passes) see every stroke. Only
        // point operations can reuse the unpainted tiles of an input.
        let mut local = Vec::new();
        let mut revision = None;
        if stable.is_none() {
            match node.kind {
                NodeKind::Read { source, .. } => {
                    revision = sources.get(source).and_then(|s| s.memory_key());
                    if revision.is_some() {
                        local.push(source);
                    }
                }
                NodeKind::LayerBlend(_) | NodeKind::PhotoAdjust(_) | NodeKind::Premult(_) | NodeKind::Unpremult(_) | NodeKind::Shuffle { .. } => {
                    for (_, ids) in node.inputs.iter().flatten().filter_map(|j| tiles.get(j)) {
                        local.extend_from_slice(ids);
                    }
                    local.sort_unstable();
                    local.dedup();
                }
                _ => {}
            }
        }
        let tile_hash = (!local.is_empty()).then(|| finish(h.clone(), true));
        if let Some(key) = revision {
            h.update(&key.to_le_bytes());
        }
        let out = finish(h, false);
        if let Some(key) = tile_hash {
            tiles.insert(id, (key, local));
        }
        visiting.remove(&id);
        memo.insert(id, out);
        out
    }

    /// The key curves of every node upstream of `id` (its inputs, theirs…), in a fixed order.
    fn feed_upstream_anim(&self, id: usize, h: &mut blake3::Hasher) {
        let mut seen = HashSet::new();
        let mut stack: Vec<usize> = self.get(id).map_or_else(Vec::new, |n| n.inputs.iter().rev().flatten().copied().collect());
        while let Some(i) = stack.pop() {
            if !seen.insert(i) {
                continue;
            }
            let Some(n) = self.get(i) else { continue };
            // a Measure's keys are the values it measured: they change nothing in its image
            if !n.anim.is_empty() && !matches!(n.kind, NodeKind::Measure(_)) {
                h.update(b"upstream anim");
                hash_ser::feed(h, &n.anim);
            }
            // a linked node (or a clone) takes its values from its master, which may sit on another
            // branch: the master's keys count too (and its own master's)
            let mut master = n.link;
            for _ in 0..64 {
                let Some(m) = master.and_then(|u| self.find_uid(u)).and_then(|m| self.get(m)) else { break };
                if !m.anim.is_empty() {
                    h.update(b"master anim");
                    hash_ser::feed(h, &m.anim);
                }
                master = m.link;
            }
            stack.extend(n.inputs.iter().rev().flatten().copied());
        }
    }

    pub fn passthrough(&self, id: usize) -> Option<usize> {
        let n = self.get(id)?;
        n.inputs.get(n.kind.passthrough_input()).copied().flatten()
    }

    /// The inputs node `i` computes its image from, as the engine renders it: a disabled node
    /// only the one it passes on, a Switch only its choice (all of them when the choice is
    /// animated: each may be shown), the others all.
    pub fn active_inputs(&self, i: usize) -> Vec<usize> {
        let Some(node) = self.get(i) else { return Vec::new() };
        let switch_fixed = matches!(node.kind, NodeKind::Switch(_)) && !node.anim.get("/kind/Switch/which").is_some_and(|c| !c.keys.is_empty() || c.has_expr());
        if node.disabled || switch_fixed {
            return self.passthrough(i).into_iter().collect();
        }
        node.inputs.iter().flatten().copied().collect()
    }

    /// Upstream source (Read), following the passthrough inputs.
    /// Layer designated by the connected node: a Shuffle (possibly through Dots) → its
    /// layer; otherwise nothing. Used by DataMask / Ramp_P to read the connected pass directly.
    pub fn shuffled_layer(&self, id: usize) -> Option<String> {
        let mut cur = id;
        for _ in 0..1000 {
            let n = self.get(cur)?;
            match &n.kind {
                NodeKind::Dot => cur = n.inputs.first().copied().flatten()?,
                k if k.is_group_route() => cur = n.inputs.get(k.passthrough_input()).copied().flatten()?,
                NodeKind::Shuffle { layer } if !layer.is_empty() => return Some(layer.clone()),
                _ => return None,
            }
        }
        None
    }

    /// Why node `id` gives no image at all (no tile, which a render took for a lack of video
    /// memory), as far as the graph tells: through the nodes that pass the image on unchanged
    /// (Dot, Write, Switch, time nodes, a disabled node…), a Shuffle asking for a layer its input
    /// does not have or for none, or a node with nothing connected to its main input (or a wire
    /// from a node the scene does not have). None: not one of these.
    pub fn empty_image_cause(&self, id: usize, sources: &[Arc<Source>]) -> Option<String> {
        let mut cur = id;
        for _ in 0..10_000 {
            let n = self.get(cur)?;
            let input = self.passthrough(cur).filter(|&i| self.get(i).is_some());
            let passes = n.disabled
                || n.kind.is_group_route()
                || matches!(
                    n.kind,
                    NodeKind::Write { .. } | NodeKind::Dot | NodeKind::Card(_) | NodeKind::Scene | NodeKind::Axis(_) | NodeKind::Project(_) | NodeKind::ReadGeo(_) | NodeKind::PositionToPoints(_) | NodeKind::Switch(_) | NodeKind::Unknown { .. } | NodeKind::TimeOffset { .. } | NodeKind::FrameHold(_) | NodeKind::FrameRange(_) | NodeKind::JoinViews(_) | NodeKind::OneView(_) | NodeKind::ShuffleViews(_) | NodeKind::Measure(_)
                );
            if passes || matches!(n.kind, NodeKind::Shuffle { .. }) || !n.kind.input_names().is_empty() {
                let Some(i) = input else { return Some(format!("{}: input not connected", n.name)) };
                if passes {
                    cur = i;
                    continue;
                }
            }
            let NodeKind::Shuffle { layer } = &n.kind else { return None };
            if layer.is_empty() {
                return Some(format!("{}: no layer chosen (none)", n.name));
            }
            let have: Vec<String> = self.layers(input?, sources).into_iter().map(|l| l.name).collect();
            // nothing known of the input (a missing file is reported as such)
            if have.is_empty() || have.contains(layer) {
                return None;
            }
            return Some(format!("{}: no layer {} on its input (it has {})", n.name, layer, have.join(", ")));
        }
        None
    }

    pub fn source_of(&self, id: usize) -> Option<usize> {
        match self.get(self.read_of(id)?)?.kind {
            NodeKind::Read { source, .. } => Some(source),
            _ => None,
        }
    }

    /// The Read upstream of `id`, following the passthrough inputs (itself when it is one).
    pub fn read_of(&self, id: usize) -> Option<usize> {
        let mut cur = id;
        for _ in 0..10_000 {
            if let NodeKind::Read { .. } = self.get(cur)?.kind {
                return Some(cur);
            }
            cur = self.passthrough(cur)?;
        }
        None
    }

    /// The camera RAW upstream of `id` (following the passthrough inputs) that still has to be
    /// developed: None when the source is not a RAW, or when its Read develops it itself.
    pub fn undeveloped_raw<'a>(&self, id: usize, sources: &'a [Arc<Source>]) -> Option<&'a Arc<raw::RawMeta>> {
        let mut cur = id;
        for _ in 0..10_000 {
            let n = self.get(cur)?;
            if let NodeKind::Read { source, raw, .. } = &n.kind {
                return if raw.is_some() { None } else { sources.get(*source)?.raw.as_ref() };
            }
            cur = self.passthrough(cur)?;
        }
        None
    }

    pub fn size(&self, id: usize, sources: &[Arc<Source>]) -> (u32, u32) {
        // The format may depend on the context (a Constant takes the one of what it is merged
        // with, which may itself be a Constant…): within one outer call each node is sized once
        // (memo) and a node met again while it is being sized counts as "no format" (the
        // loop is cut), so the cost stays linear in the graph's size whatever its wiring.
        let known = SIZES.with_borrow_mut(|s| {
            if let Some(&r) = s.known.get(&id) {
                return Some(r);
            }
            (!s.visiting.insert(id)).then_some((1, 1))
        });
        if let Some(r) = known {
            return r;
        }
        let _scope = SizeScope::enter();
        let r = self.size_inner(id, sources);
        SIZES.with_borrow_mut(|s| {
            s.visiting.remove(&id);
            if s.depth > 1 {
                s.known.insert(id, r);
            }
        });
        r
    }

    /// Format taken from the context for a node without input (Constant, Ramp, Roto in the
    /// "project" format): that of the other image of the node it is connected to (a Merge…).
    fn context_size(&self, id: usize, sources: &[Arc<Source>]) -> Option<(u32, u32)> {
        for n in self.nodes.iter().flatten() {
            if n.inputs.len() < 2 || !n.inputs.contains(&Some(id)) {
                continue;
            }
            let main = n.kind.passthrough_input();
            let order = std::iter::once(main).chain(0..n.inputs.len());
            for k in order {
                if let Some(Some(o)) = n.inputs.get(k) {
                    if *o != id {
                        let s = self.size(*o, sources);
                        if s.0 > 1 && s.1 > 1 {
                            return Some(s);
                        }
                    }
                }
            }
        }
        None
    }

    /// Format of the main image of the node `id` is connected to as a secondary input (A of a
    /// Merge, mask…): an image laid over another (the Transform can move
    /// the image box beyond its format).
    fn overlay_size(&self, id: usize, sources: &[Arc<Source>]) -> Option<(u32, u32)> {
        for n in self.nodes.iter().flatten() {
            let main = n.kind.passthrough_input();
            let secondary = n.inputs.iter().enumerate().any(|(k, i)| *i == Some(id) && k != main);
            if !secondary {
                continue;
            }
            if let Some(Some(m)) = n.inputs.get(main) {
                if *m != id {
                    let s = self.size(*m, sources);
                    if s.0 > 1 && s.1 > 1 {
                        return Some(s);
                    }
                }
            }
        }
        None
    }

    /// The format `node` (of `id`) makes for itself, as typed in it and however large: a Constant's
    /// or an inputless Kernel's width and height, a Reformat's, a reformatting Crop's or a Crop
    /// Factor's output. None: the node takes its format from its input or from what it is merged with.
    fn typed_format(&self, id: usize, node: &Node, sources: &[Arc<Source>]) -> Option<(u32, u32)> {
        match node.kind {
            NodeKind::Constant(ref cp) => (cp.width > 0 && cp.height > 0).then_some((cp.width, cp.height)),
            // (a Kernel with an image input is in that image's format)
            NodeKind::Kernel(ref kp) => (kp.width > 0 && kp.height > 0 && node.inputs.iter().take(kp.inputs as usize).flatten().next().is_none()).then_some((kp.width, kp.height)),
            NodeKind::Reformat(_) | NodeKind::Crop(_) | NodeKind::CropFactor(_) => {
                let (w, h) = self.passthrough(id).map(|i| self.size(i, sources)).unwrap_or((1, 1));
                warp::typed_size(&node.kind, w, h)
            }
            _ => None,
        }
    }

    /// The format node `id` is held to when the one typed in it is past the largest side drawn
    /// (`warp::MAX_SIDE`); None when it is not held. The node's issues say it (`Engine::node_issues`).
    pub fn format_held(&self, id: usize, sources: &[Arc<Source>]) -> Option<(u32, u32)> {
        let node = self.get(id)?;
        // (bypassed, the node passes its input's format through)
        if node.disabled && self.passthrough(id).is_some() {
            return None;
        }
        let typed = self.typed_format(id, node, sources)?;
        let held = warp::held(typed);
        (held != typed).then_some(held)
    }

    fn size_inner(&self, id: usize, sources: &[Arc<Source>]) -> (u32, u32) {
        let Some(node) = self.get(id) else { return (1, 1) };
        // bypass: the node passes its input through, format included (Reformat, Crop, Digital Film…)
        if node.disabled && !matches!(node.kind, NodeKind::Read { .. }) {
            if let Some(i) = self.passthrough(id) {
                return self.size(i, sources);
            }
        }
        // a node that makes its own format (Constant, Kernel, Reformat, Crop, Crop Factor): held to the
        // largest side drawn, here for all of them
        if let Some(typed) = self.typed_format(id, node, sources) {
            return warp::held(typed);
        }
        match node.kind {
            NodeKind::Read { source, ref raw, .. } => sources.get(source).map(|s| read_size(s, raw.is_some())).unwrap_or((1, 1)),
            // Roto without input: in the project format (first Read of the graph)
            // (or, if it is merged, in the format of the other image)
            NodeKind::Roto { .. } | NodeKind::Ramp(_) | NodeKind::Noise(_) | NodeKind::Grid(_) if self.passthrough(id).is_none() => {
                self.context_size(id, sources).unwrap_or_else(|| self.project_size(sources))
            }
            // Transform laid over another image (A of a Merge…): in that image's format, so
            // that the moved image is not cropped to its own resolution
            NodeKind::Transform(_) if self.overlay_size(id, sources).is_some() => self.overlay_size(id, sources).unwrap_or((1, 1)),
            // Constant without a format of its own: that of what it is merged with, else the project's
            NodeKind::Constant(_) => self.context_size(id, sources).unwrap_or_else(|| self.project_size(sources)),
            // Raw: the source keeps the quads (half resolution), the node outputs full resolution
            // (a Read that develops its RAW itself already gives full resolution)
            NodeKind::Raw(_) => {
                let inp = self.passthrough(id);
                match inp.and_then(|i| self.undeveloped_raw(i, sources)) {
                    Some(m) => (m.width, m.height),
                    None => inp.map(|i| self.size(i, sources)).unwrap_or((1, 1)),
                }
            }
            // Render3D: in the format of "bg", else the project's
            NodeKind::Render3D(_) => match node.inputs.first().copied().flatten() {
                Some(b) => self.size(b, sources),
                None => self.project_size(sources),
            },
            // STMap: in the STMap's format (it gives an origin point per output pixel)
            NodeKind::STMap(_) if node.inputs.get(1).copied().flatten().is_some() => node.inputs[1].map(|m| self.size(m, sources)).unwrap_or((1, 1)),
            // Digital Film: an "off-image" frame enlarges the canvas
            NodeKind::DigitalFilm(ref dp) => {
                let (w, h) = self.passthrough(id).map(|i| self.size(i, sources)).unwrap_or((1, 1));
                let f = &dp.frame;
                let (cw, ch, _, _) = dfilm::effects::frame_geometry(f.enabled, &f.kind, f.outside, f.scale, w, h);
                (cw, ch)
            }
            // Kernel: in the format of its first connected image input, otherwise its own (0: like a Constant)
            NodeKind::Kernel(ref kp) => match node.inputs.iter().take(kp.inputs as usize).flatten().next() {
                Some(&i) => self.size(i, sources),
                None => self.context_size(id, sources).unwrap_or_else(|| self.project_size(sources)),
            },
            // Add-on Task: its result's frames once on disk (and the node enabled), else its input
            NodeKind::Workflow(_) => match self.workflow_ready.get(&id).and_then(|s| s.info.as_ref()) {
                Some(info) if !node.disabled => (info.width, info.height),
                _ => self.passthrough(id).map(|i| self.size(i, sources)).unwrap_or((1, 1)),
            },
            // Expression without input (an alpha of 1, a ramp written by hand…): in the format of
            // what it is merged with, else the project's, like a Constant
            NodeKind::Expression(_) if self.passthrough(id).is_none() => self.context_size(id, sources).unwrap_or_else(|| self.project_size(sources)),
            // Merge without B: in A's format (A merged onto nothing)
            NodeKind::Merge | NodeKind::LayerBlend(_) | NodeKind::AddMix(_) | NodeKind::ZMerge(_) if self.passthrough(id).is_none() => node.inputs.first().copied().flatten().map(|a| self.size(a, sources)).unwrap_or((1, 1)),
            // Text without input: in the project format (or that of the image it is merged with)
            NodeKind::Text(_) if self.passthrough(id).is_none() => self.context_size(id, sources).unwrap_or_else(|| self.project_size(sources)),
            // OFX plug-in or add-on's node without input (a generator): likewise
            NodeKind::Ofx(_) | NodeKind::Addon(_) if self.passthrough(id).is_none() => self.context_size(id, sources).unwrap_or_else(|| self.project_size(sources)),
            _ => self.passthrough(id).map(|i| self.size(i, sources)).unwrap_or((1, 1)),
        }
    }

    /// Project format: that of the first Read of the graph.
    pub fn project_size(&self, sources: &[Arc<Source>]) -> (u32, u32) {
        self.nodes
            .iter()
            .flatten()
            .find_map(|n| match n.kind {
                NodeKind::Read { source, ref raw, .. } => sources.get(source).map(|s| read_size(s, raw.is_some())),
                _ => None,
            })
            .unwrap_or((1, 1))
    }

    /// Layers available at a node's output.
    pub fn layers(&self, id: usize, sources: &[Arc<Source>]) -> Vec<LayerDesc> {
        let Some(node) = self.get(id) else { return vec![] };
        match &node.kind {
            NodeKind::Read { source, exr_space, .. } => sources
                .get(*source)
                .map(|s| {
                    let mut layers = s.layers.clone();
                    // a colour layer converted to ACEScg is an image: half, as the main one
                    for l in layers.iter_mut().filter(|l| l.float) {
                        l.float = s.exr_matrix(exr_space, &l.name).is_none();
                    }
                    layers
                })
                .unwrap_or_default(),
            // OFX plug-in or add-on's node without input (a generator): its rgba image
            NodeKind::Ofx(_) | NodeKind::Addon(_) if !node.disabled && self.passthrough(id).is_none() => {
                vec![LayerDesc { name: RGBA.into(), channels: vec!["R".into(), "G".into(), "B".into(), "A".into()], float: false }]
            }
            NodeKind::Dot | NodeKind::Write { .. } | NodeKind::Card(_) | NodeKind::Scene | NodeKind::Axis(_) | NodeKind::Project(_) | NodeKind::ReadGeo(_) | NodeKind::PositionToPoints(_) | NodeKind::TimeOffset { .. } | NodeKind::Ofx(_) | NodeKind::Addon(_) | NodeKind::CameraTracker(_) | NodeKind::Measure(_) | NodeKind::Unknown { .. } => {
                self.passthrough(id).map(|i| self.layers(i, sources)).unwrap_or_default()
            }
            // groups: the layers of what their Output (or Input) receives
            NodeKind::Group(_) | NodeKind::GroupInput(_) | NodeKind::GroupOutput => self.passthrough(id).map(|i| self.layers(i, sources)).unwrap_or_default(),
            // routing and time nodes: the layers of the input they pass through
            NodeKind::Switch(_) | NodeKind::FrameHold(_) | NodeKind::FrameRange(_) | NodeKind::JoinViews(_) | NodeKind::OneView(_) | NodeKind::ShuffleViews(_) => self.passthrough(id).map(|i| self.layers(i, sources)).unwrap_or_default(),
            // Auto Cryptomatte: the input's layers and its Cryptomatte's
            NodeKind::AiCryptomatte(_) => {
                let mut v = self.passthrough(id).map(|i| self.layers(i, sources)).unwrap_or_default();
                if !node.disabled {
                    v.retain(|l| !aicrypto::is_aicrypto_layer(&l.name));
                    v.extend(aicrypto::aicrypto_layers());
                }
                v
            }
            // Add-on Task: an rgba result once on disk, else the input's layers
            NodeKind::Workflow(_) => match self.workflow_ready.get(&id).and_then(|s| s.info.as_ref()) {
                Some(_) if !node.disabled => vec![LayerDesc { name: RGBA.into(), channels: vec!["R".into(), "G".into(), "B".into(), "A".into()], float: false }],
                _ => self.passthrough(id).map(|i| self.layers(i, sources)).unwrap_or_default(),
            },
            NodeKind::Remove(rp) => {
                let v = self.passthrough(id).map(|i| self.layers(i, sources)).unwrap_or_default();
                if node.disabled {
                    return v;
                }
                v.into_iter()
                    .filter_map(|l| match rp.effect(&l) {
                        RemoveEffect::Keep => Some(l),
                        RemoveEffect::Drop => None,
                        RemoveEffect::Partial(k) => {
                            let channels = l.channels.iter().enumerate().filter(|(i, _)| *i >= 4 || k[*i]).map(|(_, c)| c.clone()).collect();
                            Some(LayerDesc { channels, ..l })
                        }
                    })
                    .collect()
            }
            NodeKind::Merge if merge_all_layers(&node.params) && !node.disabled => {
                // also merge: B's layers, then those only A has; float if either side is
                let mut v = self.passthrough(id).map(|i| self.layers(i, sources)).unwrap_or_default();
                if let Some(a) = node.inputs.first().copied().flatten() {
                    for la in self.layers(a, sources) {
                        match v.iter_mut().find(|l| l.name == la.name) {
                            Some(l) => l.float |= la.float && l.name != RGBA,
                            None => v.push(la),
                        }
                    }
                }
                v
            }
            NodeKind::ZMerge(zp) if !node.disabled => {
                // B's layers; its depth layer, holding the nearer depth, taken from A's when B
                // has none (a following Bokeh or Z Merge reads the combined depth)
                let mut v = self.passthrough(id).map(|i| self.layers(i, sources)).unwrap_or_default();
                if !v.is_empty() && !v.iter().any(|l| l.name == zp.depth_b) {
                    if let Some(la) = node.inputs.first().copied().flatten().and_then(|a| self.layers(a, sources).into_iter().find(|l| l.name == zp.depth_a)) {
                        v.push(LayerDesc { name: zp.depth_b.clone(), ..la });
                    }
                }
                v
            }
            NodeKind::HardShuffle(hp) => {
                let mut v = self.passthrough(id).map(|i| self.layers(i, sources)).unwrap_or_default();
                if node.disabled {
                    return v;
                }
                let src_layers = |k: u8| node.inputs.get(k as usize).copied().flatten().map(|i| self.layers(i, sources)).unwrap_or_default();
                let (l1, l2) = (src_layers(hp.in1_src), src_layers(hp.in2_src));
                let in_float = |name: &str, ls: &[LayerDesc]| ls.iter().find(|l| l.name == name).map(|l| l.float).unwrap_or(false);
                for (out, map) in [(&hp.out1, hp.map1), (&hp.out2, hp.map2)] {
                    if out.is_empty() {
                        continue;
                    }
                    // rgba stays half (Gear Comp's convention); another layer is float if it already
                    // was or if a routed channel comes from a float layer
                    let existing = v.iter().find(|l| &l.name == out).cloned();
                    let routed_float = map.iter().any(|&c| (0..4).contains(&c) && in_float(&hp.in1, &l1) || (4..8).contains(&c) && in_float(&hp.in2, &l2));
                    let float = out != RGBA && (existing.as_ref().is_some_and(|l| l.float) || routed_float);
                    let channels = existing.map(|l| l.channels).unwrap_or_else(|| vec!["R".into(), "G".into(), "B".into(), "A".into()]);
                    v.retain(|l| &l.name != out);
                    let d = LayerDesc { name: out.clone(), channels, float };
                    if out == RGBA {
                        v.insert(0, d);
                    } else {
                        v.push(d);
                    }
                }
                v
            }
            _ => {
                let mut v = self.passthrough(id).map(|i| self.layers(i, sources)).unwrap_or_default();
                if !node.disabled {
                    // the node produces a half rgba
                    v.retain(|l| l.name != RGBA);
                    v.insert(0, LayerDesc { name: RGBA.into(), channels: vec!["R".into(), "G".into(), "B".into(), "A".into()], float: false });
                    // VectorGenerator: its motion vectors
                    if matches!(node.kind, NodeKind::VectorGenerator(_)) {
                        v.retain(|l| l.name != "forward");
                        v.push(LayerDesc { name: "forward".into(), channels: ["x", "y", "z", "w"].iter().map(|c| c.to_string()).collect(), float: true });
                    }
                    // Render3D: and its data passes (float)
                    if matches!(node.kind, NodeKind::Render3D(_)) {
                        // (rgba, its pass 0, stays: it was just put first)
                        v.retain(|l| l.name == RGBA || geo3d::r3_pass(&l.name).is_none());
                        v.extend(geo3d::R3_PASSES.iter().map(|(name, ch, _)| LayerDesc { name: name.to_string(), channels: ch.iter().map(|c| c.to_string()).collect(), float: true }));
                    }
                }
                v
            }
        }
    }
}

/// The Merge modes (`params[0]`; numbers of the k_merge kernel), in the usual order of the
/// menu. 6, "alpha of A", keeps B's colour and takes A's alpha.
pub const MERGE_OPS: [(u32, &str); 31] = [
    (7, "atop"), (8, "average"), (9, "color-burn"), (10, "color-dodge"), (11, "conjoint-over"), (12, "copy"),
    (13, "difference"), (14, "disjoint-over"), (4, "divide"), (15, "exclusion"), (16, "from"), (17, "geometric"),
    (18, "hard-light"), (19, "hypot"), (20, "in"), (21, "mask"), (22, "matte"), (23, "max"), (24, "min"),
    (5, "minus"), (2, "multiply"), (25, "out"), (0, "over"), (26, "overlay"), (1, "plus"), (3, "screen"),
    (27, "soft-light"), (28, "stencil"), (29, "under"), (30, "xor"), (6, "alpha of A"),
];

/// Name of a Merge mode.
pub fn merge_op_name(v: f32) -> Option<&'static str> {
    MERGE_OPS.iter().find(|o| o.0 as f32 == v).map(|o| o.1)
}

/// An RGBA Merge that missed the cache. Only the missing tiles travel to its inputs.
struct PendingMerge {
    a: usize,
    b: Option<usize>,
    mask: Option<usize>,
    mask_ch: MaskChannel,
    params: [f32; 16],
    size: (u32, u32),
    tiles: Vec<TileCoord>,
    keys: Vec<(usize, TileKey)>,
}

// --------------------------------------------------------------- jobs --

#[repr(C)]
#[derive(Clone, Copy, Debug, bytemuck::Pod, bytemuck::Zeroable)]
struct Job {
    out: u32,
    level: u32,
    tx: u32,
    ty: u32,
    w: u32,
    h: u32,
    pad0: u32,
    pad1: u32,
    a: [u32; 9],
    b: [u32; 9],
    pad2: u32,
    pad3: u32,
    p: [f32; 16],
}

impl Job {
    fn new(out: u32, level: u32, t: TileCoord, w: u32, h: u32, p: [f32; 16]) -> Self {
        Job { out, level, tx: t.tx, ty: t.ty, w, h, pad0: 0, pad1: 0, a: [NONE; 9], b: [NONE; 9], pad2: 0, pad3: 0, p }
    }
}

const JOB_BYTES: u64 = std::mem::size_of::<Job>() as u64;
const BATCH_MAX: usize = 8192;
const JOBS_RING_BYTES: u64 = 96 * 1024 * 1024;

/// Whether a batch of jobs may be written at `off` of the jobs ring: the kernels bind `BATCH_MAX`
/// jobs there whatever the batch's size (`engine_bind_group`), and that whole window must lie in
/// the ring.
fn jobs_window_fits(off: u64) -> bool {
    off + BATCH_MAX as u64 * JOB_BYTES <= JOBS_RING_BYTES
}
const AUX_BYTES: u64 = 128 * 1024 * 1024;

/// `map`: MAP_READ on a processor device whose kernels are computed in Rust (they read it mapped).
fn geo_buffer(device: &wgpu::Device, size: u64, map: wgpu::BufferUsages) -> wgpu::Buffer {
    device.create_buffer(&wgpu::BufferDescriptor { label: Some("adam geo (3D meshes)"), size, usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_DST | map, mapped_at_creation: false })
}

/// The compute pipeline of kernel `entry` (lavapipe compiles it here); a driver that refuses it:
/// its error, never a panic (the error scope is the calling thread's).
fn kernel_pipeline(device: &wgpu::Device, layout: &wgpu::PipelineLayout, module: &wgpu::ShaderModule, entry: &str) -> Result<wgpu::ComputePipeline, String> {
    let scope = device.push_error_scope(wgpu::ErrorFilter::Validation);
    let p = device.create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
        label: Some(entry),
        layout: Some(layout),
        module,
        entry_point: Some(entry),
        compilation_options: Default::default(),
        cache: None,
    });
    match physical_flare::gpu::block_on(scope.pop()) {
        None => Ok(p),
        Some(e) => Err(e.to_string()),
    }
}

/// The engine's bindings: tile pools, jobs (dynamic offset), aux, meshes.
fn engine_bind_group(device: &wgpu::Device, bgl: &wgpu::BindGroupLayout, pools: &[wgpu::Buffer], jobs_buf: &wgpu::Buffer, aux_buf: &wgpu::Buffer, geo_buf: &wgpu::Buffer) -> wgpu::BindGroup {
    let mut bg_entries: Vec<wgpu::BindGroupEntry> = pools.iter().enumerate().map(|(i, b)| wgpu::BindGroupEntry { binding: i as u32, resource: b.as_entire_binding() }).collect();
    bg_entries.push(wgpu::BindGroupEntry {
        binding: MAX_POOL_BUFFERS as u32,
        resource: wgpu::BindingResource::Buffer(wgpu::BufferBinding { buffer: jobs_buf, offset: 0, size: Some(NonZeroU64::new(BATCH_MAX as u64 * JOB_BYTES).unwrap()) }),
    });
    bg_entries.push(wgpu::BindGroupEntry { binding: MAX_POOL_BUFFERS as u32 + 1, resource: aux_buf.as_entire_binding() });
    bg_entries.push(wgpu::BindGroupEntry { binding: MAX_POOL_BUFFERS as u32 + 2, resource: geo_buf.as_entire_binding() });
    device.create_bind_group(&wgpu::BindGroupDescriptor { label: Some("adam engine bg"), layout: bgl, entries: &bg_entries })
}
/// 64 MB upload buffers kept for reuse; beyond that, released (before: never, up to 10 GB).
const STAGING_KEEP: usize = 6;
/// Upload buffers in flight within one frame before submitting the work and recycling them.
const STAGING_INFLIGHT: usize = 8;

/// part: 0 = half tile, 1 = RG half of a float tile, 2 = BA half.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
struct TileKey {
    hash: u64,
    level: u32,
    tx: u32,
    ty: u32,
    part: u8,
}

impl TileKey {
    fn partner(self) -> Option<TileKey> {
        match self.part {
            1 => Some(TileKey { part: 2, ..self }),
            2 => Some(TileKey { part: 1, ..self }),
            _ => None,
        }
    }
}

#[derive(Clone, Copy, Debug, Default)]
pub struct Stats {
    pub dispatches: u32,
    pub jobs: u32,
    pub uploads: u32,
    pub evictions: u32,
    pub cache_hits: u32,
    /// Tiles not computed for lack of room in the pool during the frame.
    pub out_of_memory: u32,
    /// Time spent obtaining source layers (RAM, disk, decoding), µs.
    pub load_us: u64,
    /// Time spent uploading source tiles to the graphics card, µs.
    pub upload_us: u64,
}

impl Stats {
    fn add(&mut self, s: Stats) {
        self.dispatches += s.dispatches;
        self.jobs += s.jobs;
        self.uploads += s.uploads;
        self.evictions += s.evictions;
        self.cache_hits += s.cache_hits;
        self.out_of_memory += s.out_of_memory;
    }
}

#[derive(Clone, Copy, PartialEq, Eq)]
enum Kernel {
    Mip = 0,
    MipPoint = 1,
    ToHalf = 2,
    Grade = 3,
    Merge = 4,
    Blur = 5,
    Crypto = 6,
    LobeLight = 7,
    LobeRebuild = 8,
    ColorGrade = 9,
    Roto = 10,
    RotoPaint = 11,
    Ramp = 12,
    DataMask = 13,
    GlowExtract = 14,
    Glow = 15,
    MaskCombine = 16,
    Flare = 17,
    CausMix = 18,
    CausDisp = 19,
    CausRipple = 20,
    CausXform = 21,
    CausFinal = 22,
    DfGauss = 23,
    DfArea = 24,
    DfLinup = 25,
    DfIn = 26,
    DfSrc = 27,
    DfAdd = 28,
    DfFilm = 29,
    DfOut = 30,
    DfGather = 31,
    DfLogy = 32,
    DfFin = 33,
    DfStain = 34,
    DfFrame = 35,
    Decal = 36,
    Warp = 37,
    Crop = 38,
    Fill = 39,
    Erode = 40,
    Bokeh = 41,
    Raw = 42,
    Mask = 43,
    RampP = 44,
    ChanMask = 45,
    HardShuffle = 46,
    Chromatic = 47,
    ColorOp = 48,
    GradeClassic = 49,
    Invert = 50,
    Grain = 51,
    HueShift = 52,
    Noise = 53,
    GridWarp = 54,
    ChromaKey = 55,
    Grid = 56,
    Clamp = 57,
    VectorBlur = 58,
    Expression = 59,
    Lens = 60,
    STMap = 61,
    Render3D = 62,
    Retime = 63,
    Relight = 64,
    Premult = 65,
    Dissolve = 66,
    Keyer = 67,
    Sharpen = 68,
    Median = 69,
    MergeLayer = 70,
    Ocio = 71,
    LightMix = 72,
    BokehDepth = 73,
    Matte = 74,
    Saturation = 75,
    LayerBlend = 76,
    PhotoAdjust = 77,
    AddMix = 78,
    ZMerge = 79,
    MaskEdge = 80,
}
const KERNELS: [&str; 81] = [
    "k_mip", "k_mip_point", "k_tohalf", "k_grade", "k_merge", "k_blur", "k_crypto", "k_lobe_light", "k_lobe_rebuild", "k_cgrade", "k_roto",
    "k_rpaint", "k_ramp", "k_datamask", "k_glow_extract", "k_glow", "k_mask_combine", "k_flare", "k_caus_mix", "k_caus_disp", "k_caus_ripple",
    "k_caus_xform", "k_caus_final", "k_df_gauss", "k_df_area", "k_df_linup", "k_df_in", "k_df_src", "k_df_add", "k_df_film", "k_df_out",
    "k_df_gather", "k_df_logy", "k_df_fin", "k_df_stain", "k_df_frame", "k_decal", "k_warp", "k_crop", "k_fill", "k_erode", "k_bokeh", "k_raw", "k_mask", "k_rampp",
    "k_chan_mask", "k_hshuffle", "k_chromatic", "k_cop", "k_ngrade", "k_invert", "k_grain", "k_hueshift", "k_noise", "k_gridwarp", "k_chromakey",
    "k_grid", "k_clamp", "k_vectorblur", "k_expr", "k_lens", "k_stmap", "k_render3d", "k_retime", "k_relight",
    "k_premult", "k_dissolve", "k_keyer", "k_sharpen", "k_median", "k_merge_layer", "k_ocio", "k_light_mix", "k_bokeh_depth", "k_matte",
    "k_saturation", "k_layer_blend", "k_photo_adjust", "k_addmix", "k_zmerge", "k_mask_edge",
];

/// Merge: params[3] = 1 merges every layer (A's layers onto B's, same mode), not only rgba.
pub const MERGE_ALL_LAYERS: usize = 3;

pub fn merge_all_layers(p: &[f32; 16]) -> bool {
    p[MERGE_ALL_LAYERS] > 0.5
}

/// Index in Node.params where mask nodes keep their combination mode:
/// 0 add, 1 subtract (connected mask − this node), 2 intersect.
pub const MASK_MODE: usize = 15;

fn layer_hash(node_hash: u64, layer: &str) -> u64 {
    let mut h = blake3::Hasher::new();
    h.update(&node_hash.to_le_bytes());
    h.update(layer.as_bytes());
    u64::from_le_bytes(h.finalize().as_bytes()[..8].try_into().unwrap())
}

pub struct Engine {
    /// Highlights and guided tour shown by the assistant (display only, never saved).
    pub guide: Option<agent::Guide>,
    device: wgpu::Device,
    queue: wgpu::Queue,
    /// Always MAX_POOL_BUFFERS buffers; the unused ones are tiny.
    pools: Vec<wgpu::Buffer>,
    pub pool_buffers_used: usize,
    pub slots_per_buffer: u32,
    /// Slots in use: those of the pool buffers not lent (`lend_pool`).
    pub slots: u32,
    /// Pool buffers lent (the last ones), their memory given back to the card for something
    /// else (an AI model); the others keep the tiles. 0: the whole pool.
    lent: usize,
    /// Changes each time pool buffers are lent or taken back: the viewer binds them again.
    pub pool_generation: u64,
    /// By kernel number, those computed in Rust on a processor device (native_cpu); empty on a
    /// graphics card, and with `ADAM_NATIVE=0`.
    natives: Vec<Option<native_cpu::Native>>,
    slot_key: Vec<Option<TileKey>>,
    slot_last: Vec<u64>,
    /// When the slot was last computed or read, finer than the frame: within one frame, what is
    /// upstream comes before what was computed from it, and goes first.
    slot_tick: Vec<u64>,
    tick: u64,
    /// Frame in which the tile was computed (to discard the work of a failed frame).
    slot_born: Vec<u64>,
    /// Fingerprint of the node that computed the slot's tile (0: unknown). A tile whose node
    /// has changed since (brush stroke, setting) is stale: it goes before the others.
    slot_src: Vec<u64>,
    /// Nodes being evaluated (fingerprints): the last one is the one allocating.
    eval_stack: Vec<u64>,
    /// The same evaluations, each by a number of its own (a node is evaluated several times in a
    /// frame: other tiles, other levels).
    eval_calls: Vec<u64>,
    last_call: u64,
    /// The slots given in this frame, in order, each with the evaluation it was given to.
    frame_allocs: Vec<(u32, u64)>,
    /// At the frame's first refusal: how many slots it had given, and the evaluations under way
    /// (`keep_finished`).
    cut: Option<(usize, Vec<u64>)>,
    /// How many tiles the slice under way may still be given (`eval_slice`): none left, the rest
    /// is refused as by a full pool.
    slice_left: Option<usize>,
    /// Every tile computed whole, from the whole tiles around (as before nodes computed only the
    /// pixels asked of them, `eval_need`): the reference the tests compare against, the same
    /// pixels to the bit, more tiles held.
    pub whole_tiles: bool,
    /// The pixels each node computing in part will be asked for during the evaluation under way
    /// (`plan_needs`): all its readers' needs together at one level.
    plans: Vec<(u32, PixelNeeds)>,
    /// Frame eviction queue: 0 to build, 1 stale tiles, 2 all (by age).
    evict_stage: u8,
    /// The tiles the full pool refused in this frame (`alloc`). Nothing makes room before the
    /// frame ends: asked for again, they are refused at once (`lookup`), without computing again
    /// all that is upstream of them.
    refused: HashSet<TileKey>,
    free: Vec<u32>,
    evict_queue: Vec<u32>,
    evict_queue_frame: u64,
    cache: HashMap<TileKey, u32>,
    jobs_buf: wgpu::Buffer,
    jobs_off: u64,
    /// Tile jobs recorded since the work was last submitted to the card.
    submit_jobs: usize,
    /// The most tile jobs one submission to the card may hold (None: no bound). A slow card given
    /// a whole view's work at once (1612 jobs: a RAW's first view on a GTX 960M) can run past
    /// Windows' 2 s limit for one piece of GPU work (TDR), and the driver then resets the card:
    /// the application sets this from the card's measured pace, and the work goes in parts.
    pub submit_budget: Option<usize>,
    /// The most tile jobs one submission held since the engine started (what the bound is
    /// compared with), and the submissions made.
    pub submit_max_jobs: usize,
    pub submits: u64,
    aux_buf: wgpu::Buffer,
    aux_off: u64,
    /// Nodes evaluated without their connected mask (intermediate step of the combination).
    no_mask: HashSet<usize>,
    /// Reads that develop their RAW, evaluated for their undeveloped photosites (the input of
    /// their own development, `raw_develop`).
    raw_quads: HashSet<usize>,
    /// Reads being evaluated for the pixels of their EXR before its colour conversion.
    exr_file: HashSet<usize>,
    /// RAWs opened by Reads demosaiced on threads of their own (the window), not as they are
    /// asked for (batch renders, tests): `raw::Engine::settle_raw_reads`.
    raw_async: bool,
    /// The RAWs being demosaiced on their own threads, for the Reads that asked for them.
    raw_jobs: Vec<raw_gear::RawJob>,
    /// The demosaicings that failed (file, options): not started again for the session.
    raw_failed: HashSet<(String, raw_gear::GearOptions)>,
    /// Sequences: range of each pattern, and last use of the image sources.
    seq_ranges: HashMap<String, Option<(i32, i32)>>,
    /// Frames present of each pattern (missing-frame rules), read with the range.
    seq_frames: HashMap<String, Arc<Vec<i32>>>,
    seq_used: HashMap<usize, u64>,
    seq_tick: u64,
    /// Reads whose file, or frame at the current frame, is missing: node → message (graph badge).
    pub missing_reads: HashMap<usize, String>,
    /// Errors of the current frame (Reads set to "error" on a missing frame): (node, message).
    /// Filled by `set_frame`; a render of the frame fails when it is not empty.
    pub frame_errors: Vec<(usize, String)>,
    /// Issues only the window can find (a Write's output folder, resolved with the render
    /// crate's rules): node → issues, replaced by the window; read by `node_issues`.
    pub window_issues: HashMap<usize, Vec<Issue>>,
    /// Export mode: Glow and veil extracted at full resolution (exact) instead of
    /// the display shortcut. Enabled by Write rendering (see `prepare_exact`).
    pub exact: bool,
    /// Level displayed by the viewer: sequence frames are prepared (proxies) and
    /// reported ready at this level (0: full resolution, 1 and above: proxies).
    pub view_level: u32,
    /// Playback forced at full resolution: format plugins' clips (camera RAW) are read ahead at
    /// level 0 too (otherwise their proxies are, and every displayed frame is decoded in full
    /// on the spot).
    pub raw_full: bool,
    /// Cache filling while paused: read-ahead decoding covers the whole clip.
    pub fill_all: bool,
    /// CPU pyramid of the sources (can be disabled for tests: GPU-only reduction).
    pub cpu_pyramid: bool,
    /// GearFlare diffraction PSFs already read: (side, half pixels in pairs).
    psf_cache: HashMap<PathBuf, Arc<(u32, Vec<u32>)>>,
    /// Descriptions of the caustics textures (.json next to the EXR), per file.
    caus_meta: HashMap<String, Option<CausticsBake>>,
    /// Digital Film: film tables (f32 words) and grain noises (half tiles), per key.
    df_luts: HashMap<String, Arc<Vec<u32>>>,
    df_noise: HashMap<u64, Arc<DfNoise>>,
    df_norms: HashMap<u64, f32>,
    /// Grain noises being computed (separate thread), outside export.
    df_pending: HashMap<u64, std::thread::JoinHandle<Option<Arc<DfNoise>>>>,
    /// Next noise to compute (one computation at a time; the latest request replaces the
    /// previous ones: a dragged knob does not launch one computation per value).
    df_next: Option<(u64, Box<dyn FnOnce() -> Option<Arc<DfNoise>> + Send>)>,
    /// Noise wanted by each Digital Film node (never evicted from the cache).
    df_want: HashMap<usize, u64>,
    /// Bokeh: kernel normalizations (per shape) and min / max blurs (per image + settings).
    bokeh_norm_cache: HashMap<String, Arc<Vec<f32>>>,
    bokeh_ranges: HashMap<u64, (f64, f64)>,
    /// VectorBlur: longest vector of the pass (full-resolution pixels), per pass and setting.
    vb_ranges: HashMap<u64, f32>,
    /// Computed masks (magic wand): pyramid per input image + settings.
    mask_cache: HashMap<u64, Arc<Vec<TiledData>>>,
    /// Physical Flare results per (node, level): tile words.
    physical_flare_cache: HashMap<u64, Arc<Vec<Vec<u32>>>>,
    /// Position to Points clouds, by node hash (the last ones read, the most recent last).
    points_cache: Vec<(u64, Arc<points3d::PointCloud>)>,
    /// Physical Flare on the card: its pipelines (or why the card refused them: the processor
    /// computes it), and its last results (tiles, on the card).
    physical_flare_gpu: Option<Result<Box<physical_flare::gpu::GpuFlare>, String>>,
    physical_flare_gpu_cache: HashMap<u64, Arc<wgpu::Buffer>>,
    /// Mask node viewed in the viewer (shown with the photo, selection in red).
    pub mask_view: Option<usize>,
    /// RotoPaint shown as "paint only" (Alt + click on its thumbnail):
    /// only what the brush strokes touched, on a black background. Display
    /// only: export is never affected.
    pub paint_only: Option<usize>,
    /// Counters accumulated since startup (measurements).
    pub lifetime: Stats,
    /// Scene name (for the Writes' {vers}) and viewer display / view (Write "like the
    /// viewer"), kept up to date by the application.
    pub scene_name: String,
    /// The scene this graph belongs to in this session: a new number at every New / Open (the
    /// window) and scene load (`new_scene_session`), the same through undo and edits. Two untitled
    /// scenes have the same `scene_name` but not the same session (checkpoints compare it).
    pub scene_session: u64,
    /// The sessions of every scene open in the window, the one of `graph` among them or not: work
    /// that goes on for a scene in another tab is kept, that of a closed scene is dropped.
    pub open_sessions: Vec<u64>,
    pub viewer_ocio: Option<(String, String)>,
    /// Files that could not be opened, per Read, offset branch or DiskCache that served its image.
    /// Read by the farm render (`missing_inputs`), never by the display.
    missing_frames: HashMap<usize, std::collections::BTreeSet<String>>,
    /// What a node reads on its own while computing (a ReadGeo's meshes, a Texture's USD scene, a
    /// Caustics' description) and could not, at the frame it was last computed at: the picture goes
    /// on without it. Kept beside `missing_frames`, as tiles already computed are not computed again.
    scene_errors: HashMap<usize, (i32, String)>,
    /// The lines `scene_read` ever put in `missing_frames` (never cleared: an image computed for one
    /// output is used again for the next without reading anything).
    scene_lines: HashSet<String>,
    /// Nodes looked at at another frame (through a TimeOffset, FrameHold, FrameRange, Retime) whose
    /// size there differs from their size at the frame computed, which the image keeps (the other
    /// frame's picture is cut, or a render stops on its missing tiles): (node, frame computed,
    /// size there, other frame, size there), since `forget_missing_frames`; read by the farm render.
    size_changes: std::collections::BTreeSet<SizeChange>,
    /// Reads that show black at the current frame because it is outside their range and their
    /// rule there is "black": the stand-in they point to is what was asked for, not a missing file.
    black_by_rule: HashSet<usize>,
    /// Grain state seen per Digital Film node: Some(expected noise) = provisional, None = ready.
    df_prov: HashMap<usize, Option<u64>>,
    /// Hash salts of the Digital Film nodes (change on each provisional ↔ ready switch: cached
    /// downstream results are never reused from another state), and their counter.
    df_salt: HashMap<usize, u64>,
    df_salt_gen: u64,
    /// Reloads that found frames changed on disk (`Graph::frames_reloaded`, kept here through undo).
    frames_reloaded: u64,
    df_fx: HashMap<u64, Arc<DfFx>>,
    /// Digital Film: display chain tables, per config + view.
    #[allow(clippy::type_complexity)]
    df_disp: HashMap<String, Option<(Arc<Vec<u32>>, Arc<Vec<u32>>, Arc<dfilm::display::DisplayLuts>)>>,
    /// Texture: USD meshes read (or being read), per scene + selection.
    tex_meshes: HashMap<u64, texture::MeshState>,
    /// ReadGeo meshes in GPU form (bounding volume hierarchy), by mesh key.
    geo_sets: HashMap<u64, geo3d::GeoSet>,
    /// Last selection read of each ReadGeo file (shown while the next one is read).
    geo_last: HashMap<u64, u64>,
    /// Tiles of the last 3D view image: freed when the view moves, so that orbiting does not
    /// push the computed tiles of the comp out of the pool.
    pub(crate) view3d_tiles: (u64, Vec<TileKey>),
    /// Optical flows between two frames of a node (VectorGenerator, Retime).
    flows: HashMap<u64, Arc<retime::FlowPair>>,
    /// TemporalSmooth: the frames read, their motions and the images made (temporal_smooth.rs).
    tsmooth: temporal_smooth::State,
    /// Render cameras (worldToNDC), per file.
    cameras: HashMap<String, Option<decal::RenderCamera>>,
    /// The camera a Relight sees its render from, per file (relight.rs).
    render_seen: HashMap<String, Option<relight::Seen>>,
    /// Texture: median UV variation per pixel, per (UV, level).
    tex_density: HashMap<(u64, u32), f32>,
    bind_group: wgpu::BindGroup,
    first_pool_only: bool,
    bgl: wgpu::BindGroupLayout,
    /// Meshes of the 3D render on the card (kept from one frame to the next): buffer, words
    /// used, and the place of each mesh (by its data).
    geo_buf: wgpu::Buffer,
    geo_off: u64,
    geo_place: HashMap<usize, (u32, Arc<Vec<u32>>)>,
    /// One per KERNELS entry, compiled the first time it is dispatched: a scene uses a few of
    /// them, and compiling all of them takes seconds on a software GPU (CI, render nodes).
    /// A kernel the driver refuses keeps its error (reported at each dispatch, never a panic).
    /// (Shared: `compile_kernels_away` makes some on a thread of their own.)
    pipelines: Arc<Vec<OnceLock<Result<wgpu::ComputePipeline, String>>>>,
    kernels_module: wgpu::ShaderModule,
    kernels_layout: wgpu::PipelineLayout,
    /// Kernel nodes' compiled pipelines (kernel.rs).
    kernels: kernel::KernelCache,
    encoder: Option<wgpu::CommandEncoder>,
    /// Reused upload buffers (ring): ready (mapped), used in the current frame,
    /// waiting for remapping (the GPU is still reading them).
    staging_free: Vec<wgpu::Buffer>,
    /// Shared aux data already written in this frame (Digital Film tables…): the same
    /// table is uploaded only once (key: its address, the kept Arc makes it unique).
    aux_shared: HashMap<usize, (u32, Arc<Vec<u32>>)>,
    /// Matte nodes' files (read when first needed).
    pub mattes: matte::Store,
    /// Matte nodes tracked without a window: the model and what it remembers (matte_track.rs).
    pub(crate) matte_tracking: matte_track::Tracking,
    staging_used: Vec<wgpu::Buffer>,
    staging_pending: Vec<(wgpu::Buffer, Arc<std::sync::atomic::AtomicBool>)>,
    frame: u64,
    /// Last frame in which each layer (source, layer) was used: (full resolution, reduced
    /// levels). Used to free RAM from the least recent first.
    layer_use: HashMap<(usize, usize), (u64, u64)>,
    /// Sources some of whose layers were freed: only the requested layer is reloaded (not
    /// all those of the graph at once, which would immediately take back the freed room).
    trimmed: HashSet<usize>,
    /// RAM the process may still take (bytes), asked before decoding several layers of a
    /// file at once; None (default): no limit, the layers the graph uses decode together.
    pub ram_headroom: Option<fn() -> Option<u64>>,
    /// Interactive viewing: a still image loads only the layers used between its Read and the
    /// displayed node (like sequences), not those of every tree of the scene. false (default,
    /// command-line render): all the layers the graph uses.
    pub view_scoped: bool,
    /// Exact export: tiles prepared in advance (Glow, Flare veil, whole image) that
    /// band computation must not evict — recomputed inside a band, they would not have
    /// room and would be missing (squares without Glow in the image).
    pinned: HashSet<u64>,
    /// Text nodes: rasterised texts and clip timecodes.
    text_cache: text::TextCache,
    pub graph: Graph,
    pub sources: Sources,
    pub stats: Stats,
    /// Slots the viewer shows: not given to another computation before they are drawn (`hold`).
    held: HashSet<u32>,
    /// Slots the other viewers show (`hold_for`), by viewer: kept the same way.
    held_more: HashMap<usize, HashSet<u32>>,
    /// What the viewer held for its previous image (`hold_retire`): still kept, unless a view
    /// does not fit in the pool beside it (that image is drawn already).
    held_old: HashSet<u32>,
    /// The tiles `eval_fit` gave since the frame began: a second `eval_fit` of the same frame (the
    /// coarse image under a view refining, the coarser levels under tiles that did not fit) runs
    /// in frames of its own when it overflows, and neither evicts nor discards them (the view
    /// showed slots given to other tiles meanwhile: squares of something else).
    fit_keep: HashSet<u32>,
    /// `eval_fit` running (its own frames do not end the viewer's frame).
    in_fit: bool,
    /// Last `eval_fit` in bands: (bands computed, tiles left missing, overflows of the last pass).
    pub last_fit: Option<(usize, usize, u32)>,
    /// The device's errors and loss, recorded by its callbacks (see `gpu_health`).
    gpu: Arc<gpu_health::GpuHealth>,
    /// `ADAM_TEST_DEVICE_LOSS`: the device is destroyed at the first frame (tests).
    test_loss_armed: bool,
    /// Graph snapshots of the `checkpoint` tool, oldest first (see `agent_robust`).
    pub(crate) checkpoints: agent_robust::Checkpoints,
    /// Without a window to serve them, runs block until they end (the farm, headless agents).
    pub workflow_blocking: bool,
    /// Add-on Task runs under way, the outcome of the finished ones (by node uid), the log.
    pub(crate) workflow_jobs: Vec<workflow::runs::JobHandle>,
    /// OFX nodes: the last frame each rendered (by node uid and level), the key a render
    /// failed for (not tried again until something changes), why a node passes its input
    /// through (by node id), when deleted nodes' instances were last let go.
    pub(crate) ofx_frames: HashMap<(u64, u32), ofx_node::OfxFrame>,
    pub(crate) ofx_failed: HashMap<(u64, u32), u64>,
    pub(crate) ofx_errors: HashMap<usize, String>,
    pub(crate) ofx_retained: Option<std::time::Instant>,
    /// OFX nodes render on worker threads (the window: the viewer never waits for a plug-in);
    /// off (the default: the command line, the tests), and always for an exact export, a
    /// frame is rendered before the evaluation returns.
    pub ofx_async: bool,
    /// OFX frames rendering on workers (by node uid), the nodes showing their last frame
    /// meanwhile, the nodes waiting for the scan of the plug-ins.
    pub(crate) ofx_jobs: HashMap<u64, ofx_node::OfxJob>,
    pub(crate) ofx_rendering: HashSet<usize>,
    pub(crate) ofx_waiting_scan: HashSet<usize>,
    /// OFX nodes: the buffer their inputs are read back through (kept: allocating ~70 MB per
    /// 4K frame cost more than the copy).
    pub(crate) ofx_staging: Option<wgpu::Buffer>,
    /// How the last run of each Workflow node ended: (scene session, node's uid).
    pub(crate) workflow_done: HashMap<(u64, u64), workflow::WorkflowStatus>,
    /// The result key of each Workflow node (by uid), kept between frames.
    pub(crate) workflow_keys: HashMap<u64, workflow::KeyMemo>,
    pub workflow_log: Vec<String>,
    /// DiskCache nodes: whole frames in RAM, frames being gathered, keys (node_cache.rs).
    pub(crate) node_cache: node_cache::State,
}

/// D3D12's limit on the elements of one buffer view (D3D12_REQ_BUFFER_RESOURCE_TEXEL_COUNT_2_TO_EXP):
/// 2^27, 512 MiB of the 32-bit words a storage buffer is read as.
pub const DX12_VIEW_MAX_BYTES: u64 = 4 << 27;

/// The largest storage buffer a kernel or the viewer may bind whole on this adapter: the device's
/// limit, and on DX12 the 2^27 elements of a view. wgpu gives DX12 views of the whole buffer
/// (NumElements = size / 4) and reports 2 GB: past 512 MiB the view is out of the specification.
/// NVIDIA's driver reads and writes there all the same; an AMD integrated chip (Radeon Graphics,
/// 2 GB) does not: the tiles placed past 512 MiB of a pool buffer came back empty, black squares
/// in the image as soon as editing a Curves layer filled the pool past them, while Vulkan on the
/// same chip was right. On DX12 the buffers stay within 512 MiB; on NVIDIA only while the pool
/// fits in its buffers that way (`bytes`: the pool, or the buffer wanted), beyond that as before (a
/// 14 GB pool would otherwise be cut to 4 GB).
pub fn storage_view_max(info: &wgpu::AdapterInfo, device_max: u64, bytes: u64) -> u64 {
    const NVIDIA: u32 = 0x10de;
    if info.backend != wgpu::Backend::Dx12 || device_max <= DX12_VIEW_MAX_BYTES {
        return device_max;
    }
    if info.vendor == NVIDIA && bytes > DX12_VIEW_MAX_BYTES * MAX_POOL_BUFFERS as u64 {
        return device_max;
    }
    DX12_VIEW_MAX_BYTES
}

/// The adapter's binding limit says how large a buffer may be. On a shared card
/// it says nothing about how many such buffers will fit right now. Discard a
/// failed set before trying a smaller one. Keep the final attempt on the usual
/// error path so an exhausted device is still reported.
fn fit_tile_pool<T>(mut total: u64, max_per: u64, mut allocate: impl FnMut(usize, u32, bool) -> (T, bool)) -> (T, usize, u32) {
    loop {
        let n = (total.div_ceil(max_per) as usize).clamp(1, MAX_POOL_BUFFERS);
        let per = total.div_ceil(n as u64).min(max_per) as u32;
        let retry = total > 64;
        let (buffers, exhausted) = allocate(n, per, retry);
        if !exhausted || !retry {
            return (buffers, n, per);
        }
        drop(buffers);
        total = (total / 2).max(64);
    }
}

#[cfg(test)]
mod tile_pool_tests {
    use super::{fit_tile_pool, MAX_POOL_BUFFERS};
    use std::cell::Cell;

    #[test]
    fn first_fit_keeps_the_requested_capacity_and_rounding() {
        let mut calls = 0;
        let (_, n, per) = fit_tile_pool(1001, 256, |_, _, _| {
            calls += 1;
            ((), false)
        });
        assert_eq!((calls, n, per), (1, 4, 251));
    }

    #[test]
    fn smaller_pool_drops_the_old_set_and_recomputes_the_layout() {
        struct Lease<'a>(&'a Cell<bool>);
        impl Drop for Lease<'_> {
            fn drop(&mut self) {
                self.0.set(false);
            }
        }
        let live = Cell::new(false);
        let mut attempts = vec![];
        let (pool, n, per) = fit_tile_pool(16000, 4095, |n, per, retry| {
            assert!(retry && !live.replace(true));
            attempts.push((n, per));
            (Lease(&live), n * per as usize > 4200)
        });
        assert!(live.get());
        assert_eq!(attempts, [(4, 4000), (2, 4000), (1, 4000)]);
        assert_eq!((n, per), (1, 4000));
        drop(pool);
        assert!(!live.get());
    }

    #[test]
    fn the_minimum_attempt_does_not_swallow_allocation_errors() {
        let mut attempts = vec![];
        fit_tile_pool(189, 32, |n, per, retry| {
            assert!(n <= MAX_POOL_BUFFERS && per <= 32);
            attempts.push((n, per, retry));
            ((), true)
        });
        assert_eq!(attempts, [(6, 32, true), (3, 32, true), (2, 32, false)]);
        let (_, n, per) = fit_tile_pool(32, 4, |_, _, retry| {
            assert!(!retry);
            ((), true)
        });
        assert_eq!((n, per), (8, 4));
    }
}

impl Engine {
    pub fn new(device: wgpu::Device, queue: wgpu::Queue, pool_bytes: u64) -> Self {
        // GPU errors recorded and a lost device marked, instead of wgpu's panic
        let gpu = gpu_health::install(&device);
        // a RAW's Deep Denoise runs on this card (never on the processor's stand-in: far too slow)
        if !soft_gpu::is_cpu(&device.adapter_info()) {
            raw_gear::set_card(device.clone(), queue.clone());
        }
        // on the processor (soft_gpu) the pool is the machine's memory: never more than half of it
        let pool_bytes = match soft_gpu::max_pool_bytes().filter(|_| soft_gpu::is_cpu(&device.adapter_info())) {
            Some(max) if pool_bytes > max => {
                adam_core::session_log::try_line("gpu", &format!("tile pool {} MB instead of {} MB: on the processor it is the machine's memory", max >> 20, pool_bytes >> 20));
                max
            }
            _ => pool_bytes,
        };
        let mut total_slots = (pool_bytes / SLOT_BYTES).max(64);
        // one pool buffer never exceeds what the device binds (2 GB on desktop cards, less on
        // integrated GPUs, Apple and software Vulkan), nor what one view of it reaches on DX12
        let lim = device.limits();
        let info = device.adapter_info();
        let view_max = storage_view_max(&info, lim.max_storage_buffer_binding_size.min(lim.max_buffer_size), total_slots * SLOT_BYTES);
        let max_per = MAX_SLOTS_PER_BUFFER.min(view_max / SLOT_BYTES).max(1);
        if total_slots > max_per * MAX_POOL_BUFFERS as u64 {
            adam_core::session_log::try_line(
                "gpu",
                &format!(
                    "tile pool {} MB instead of {} MB: {} buffers of {} MB at most on {} ({:?})",
                    (max_per * MAX_POOL_BUFFERS as u64 * SLOT_BYTES) >> 20,
                    (total_slots * SLOT_BYTES) >> 20,
                    MAX_POOL_BUFFERS,
                    (max_per * SLOT_BYTES) >> 20,
                    info.name,
                    info.backend
                ),
            );
            total_slots = max_per * MAX_POOL_BUFFERS as u64;
        }
        // on the processor the kernels native_cpu has run in Rust, in the pool's own memory
        let natives = if soft_gpu::rust_kernels(&device.adapter_info(), device.features(), std::env::var("ADAM_NATIVE").ok().as_deref()) {
            let skip = std::env::var("ADAM_NATIVE_SKIP").unwrap_or_default();
            native_cpu::table(&skip.split(',').map(str::trim).filter(|k| !k.is_empty()).collect::<Vec<_>>())
        } else {
            Vec::new()
        };
        let (pool_map, aux_map) = if !natives.is_empty() { (wgpu::BufferUsages::MAP_WRITE, wgpu::BufferUsages::MAP_READ) } else { (wgpu::BufferUsages::empty(), wgpu::BufferUsages::empty()) };
        let (pools, n_buf, slots_per_buffer) = fit_tile_pool(total_slots, max_per, |n, per, retry| {
            let scope = retry.then(|| device.push_error_scope(wgpu::ErrorFilter::OutOfMemory));
            let buffers: Vec<wgpu::Buffer> = (0..MAX_POOL_BUFFERS)
                .map(|i| {
                    let size = if i < n { per as u64 * SLOT_BYTES } else { 256 };
                    device.create_buffer(&wgpu::BufferDescriptor {
                        label: Some(&format!("adam tile pool {i}")),
                        size,
                        usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_DST | wgpu::BufferUsages::COPY_SRC | pool_map,
                        mapped_at_creation: false,
                    })
                })
                .collect();
            // room for the buffers made next (jobs, strokes, transfers), given back at once: a pool
            // that takes all that is left makes them fail, and every image black. In whole blocks of
            // 256 MB: wgpu takes the card's memory by blocks of up to that size
            let room = scope.is_some().then(|| {
                device.create_buffer(&wgpu::BufferDescriptor {
                    label: Some("adam room beside the pool"),
                    size: (JOBS_RING_BYTES + AUX_BYTES + STAGING_BYTES).next_multiple_of(256 << 20).min(lim.max_buffer_size),
                    usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_DST,
                    mapped_at_creation: false,
                })
            });
            let exhausted = scope.is_some_and(|s| physical_flare::gpu::block_on(s.pop()).is_some());
            drop(room);
            (buffers, exhausted)
        });
        let slots = slots_per_buffer * n_buf as u32;
        if u64::from(slots) < total_slots {
            let msg = format!(
                "the requested tile pool would not fit in memory on {} ({:?}): using {} MB instead of {} MB",
                info.name,
                info.backend,
                (u64::from(slots) * SLOT_BYTES) >> 20,
                (total_slots * SLOT_BYTES) >> 20,
            );
            adam_core::session_log::try_line("gpu", &msg);
            eprintln!("warning: {msg}");
        }
        let jobs_buf = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("adam jobs ring"),
            size: JOBS_RING_BYTES,
            usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });
        let aux_buf = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("adam aux (paint strokes)"),
            size: AUX_BYTES,
            usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_DST | aux_map,
            mapped_at_creation: false,
        });
        // shared color operations (color_ops.wgsl) then the kernels
        let src = [include_str!("color_ops.wgsl"), include_str!("kernels.wgsl"), include_str!("lightmix.wgsl")].concat().replace("__SLOTS_PER__", &slots_per_buffer.to_string());
        let scope = device.push_error_scope(wgpu::ErrorFilter::Validation);
        let shader = device.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: Some("adam kernels"),
            source: wgpu::ShaderSource::Wgsl(src.into()),
        });
        if let Some(e) = physical_flare::gpu::block_on(scope.pop()) {
            gpu.record_error(format!("Gear Comp's GPU kernels do not compile on this card: {e}"));
        }
        let mut entries: Vec<wgpu::BindGroupLayoutEntry> = (0..MAX_POOL_BUFFERS as u32)
            .map(|b| wgpu::BindGroupLayoutEntry {
                binding: b,
                visibility: wgpu::ShaderStages::COMPUTE,
                ty: wgpu::BindingType::Buffer {
                    ty: wgpu::BufferBindingType::Storage { read_only: false },
                    has_dynamic_offset: false,
                    min_binding_size: None,
                },
                count: None,
            })
            .collect();
        entries.push(wgpu::BindGroupLayoutEntry {
            binding: MAX_POOL_BUFFERS as u32,
            visibility: wgpu::ShaderStages::COMPUTE,
            ty: wgpu::BindingType::Buffer {
                ty: wgpu::BufferBindingType::Storage { read_only: true },
                has_dynamic_offset: true,
                min_binding_size: None,
            },
            count: None,
        });
        for b in [MAX_POOL_BUFFERS as u32 + 1, MAX_POOL_BUFFERS as u32 + 2] {
            entries.push(wgpu::BindGroupLayoutEntry {
                binding: b,
                visibility: wgpu::ShaderStages::COMPUTE,
                ty: wgpu::BindingType::Buffer {
                    ty: wgpu::BufferBindingType::Storage { read_only: true },
                    has_dynamic_offset: false,
                    min_binding_size: None,
                },
                count: None,
            });
        }
        let bgl = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor { label: Some("adam engine bgl"), entries: &entries });
        let geo_buf = geo_buffer(&device, 256, aux_map);
        let bind_group = engine_bind_group(&device, &bgl, &pools, &jobs_buf, &aux_buf, &geo_buf);
        let layout = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
            label: Some("adam engine layout"),
            bind_group_layouts: &[Some(&bgl)],
            immediate_size: 0,
        });
        let pipelines = Arc::new(KERNELS.iter().map(|_| OnceLock::new()).collect());
        Self {
            guide: None,
            device,
            queue,
            pools,
            pool_buffers_used: n_buf,
            slots_per_buffer,
            natives,
            slots,
            lent: 0,
            pool_generation: 0,
            slot_key: vec![None; slots as usize],
            slot_last: vec![0; slots as usize],
            slot_tick: vec![0; slots as usize],
            tick: 0,
            slot_born: vec![0; slots as usize],
            slot_src: vec![0; slots as usize],
            eval_stack: Vec::new(),
            eval_calls: Vec::new(),
            last_call: 0,
            frame_allocs: Vec::new(),
            cut: None,
            slice_left: None,
            whole_tiles: false,
            plans: Vec::new(),
            evict_stage: 0,
            refused: HashSet::new(),
            free: (0..slots).rev().collect(),
            evict_queue: Vec::new(),
            evict_queue_frame: 0,
            cache: HashMap::new(),
            jobs_buf,
            jobs_off: 0,
            submit_jobs: 0,
            submit_budget: None,
            submit_max_jobs: 0,
            submits: 0,
            aux_buf,
            aux_off: 0,
            no_mask: HashSet::new(),
            raw_quads: HashSet::new(),
            exr_file: HashSet::new(),
            raw_async: false,
            raw_jobs: Vec::new(),
            raw_failed: HashSet::new(),
            exact: false,
            view_level: 1,
            raw_full: false,
            fill_all: false,
            cpu_pyramid: true,
            caus_meta: HashMap::new(),
            df_luts: HashMap::new(),
            df_noise: HashMap::new(),
            df_norms: HashMap::new(),
            df_pending: HashMap::new(),
            df_next: None,
            df_want: HashMap::new(),
            bokeh_norm_cache: HashMap::new(),
            bokeh_ranges: HashMap::new(),
            vb_ranges: HashMap::new(),
            mask_cache: HashMap::new(),
            physical_flare_cache: HashMap::new(),
            points_cache: Vec::new(),
            physical_flare_gpu: None,
            physical_flare_gpu_cache: HashMap::new(),
            mask_view: None,
            paint_only: None,
            lifetime: Stats::default(),
            scene_name: String::new(),
            scene_session: agent_robust::next_session(),
            open_sessions: Vec::new(),
            viewer_ocio: None,
            missing_frames: HashMap::new(),
            scene_errors: HashMap::new(),
            scene_lines: HashSet::new(),
            size_changes: std::collections::BTreeSet::new(),
            black_by_rule: HashSet::new(),
            df_prov: HashMap::new(),
            df_salt: HashMap::new(),
            df_salt_gen: 0,
            frames_reloaded: 0,
            df_fx: HashMap::new(),
            df_disp: HashMap::new(),
            tex_meshes: HashMap::new(),
            geo_sets: HashMap::new(),
            geo_last: HashMap::new(),
            view3d_tiles: (0, Vec::new()),
            flows: HashMap::new(),
            tsmooth: Default::default(),
            cameras: HashMap::new(),
            render_seen: HashMap::new(),
            tex_density: HashMap::new(),
            staging_free: Vec::new(),
            aux_shared: HashMap::new(),
            mattes: matte::Store::default(),
            matte_tracking: Default::default(),
            staging_used: Vec::new(),
            staging_pending: Vec::new(),
            seq_ranges: HashMap::new(),
            seq_frames: HashMap::new(),
            seq_used: HashMap::new(),
            seq_tick: 0,
            missing_reads: HashMap::new(),
            frame_errors: Vec::new(),
            window_issues: HashMap::new(),
            psf_cache: HashMap::new(),
            bind_group,
            first_pool_only: false,
            bgl,
            geo_buf,
            geo_off: 0,
            geo_place: HashMap::new(),
            pipelines,
            kernels_module: shader,
            kernels_layout: layout,
            kernels: Default::default(),
            encoder: None,
            frame: 0,
            layer_use: HashMap::new(),
            trimmed: HashSet::new(),
            ram_headroom: None,
            view_scoped: false,
            pinned: HashSet::new(),
            text_cache: Default::default(),
            graph: Graph::default(),
            sources: Sources::default(),
            stats: Stats::default(),
            held: HashSet::new(),
            held_more: HashMap::new(),
            held_old: HashSet::new(),
            fit_keep: HashSet::new(),
            in_fit: false,
            last_fit: None,
            gpu,
            test_loss_armed: gpu_health::armed_at_start(),
            checkpoints: Default::default(),
            workflow_blocking: false,
            workflow_jobs: Vec::new(),
            ofx_frames: HashMap::new(),
            ofx_failed: HashMap::new(),
            ofx_errors: HashMap::new(),
            ofx_retained: None,
            ofx_async: false,
            ofx_jobs: HashMap::new(),
            ofx_rendering: HashSet::new(),
            ofx_waiting_scan: HashSet::new(),
            ofx_staging: None,
            node_cache: Default::default(),
            workflow_done: HashMap::new(),
            workflow_keys: HashMap::new(),
            workflow_log: Vec::new(),
        }
    }

    /// On a fresh farm engine, defer initializing the later pool buffers until
    /// a tile needs one. Keep the full allocation and the usual slot numbers.
    pub fn prepare_batch_pool(&mut self) {
        // The access counter survives clear_cache. Never narrow a used or lent pool.
        if self.tick != 0 || self.pool_generation != 0 || self.first_pool_only || self.pool_buffers_used < 2 || soft_gpu::is_cpu(&self.device.adapter_info()) {
            return;
        }
        let mut initial = self.pools.clone();
        for b in &mut initial[1..self.pool_buffers_used] {
            *b = self.device.create_buffer(&wgpu::BufferDescriptor {
                label: Some("adam unused tile pool"),
                size: 256,
                usage: wgpu::BufferUsages::STORAGE,
                mapped_at_creation: false,
            });
        }
        self.bind_group = engine_bind_group(&self.device, &self.bgl, &initial, &self.jobs_buf, &self.aux_buf, &self.geo_buf);
        self.first_pool_only = true;
    }

    fn bind_full_pool(&mut self) {
        self.bind_group = engine_bind_group(&self.device, &self.bgl, &self.pools, &self.jobs_buf, &self.aux_buf, &self.geo_buf);
        self.first_pool_only = false;
    }

    /// The 8 pool buffers (for the viewer).
    pub fn pool_buffers(&self) -> &[wgpu::Buffer] {
        &self.pools
    }

    /// Size of one pool buffer: what one more lent buffer gives back to the card.
    pub fn pool_slice_bytes(&self) -> u64 {
        self.slots_per_buffer as u64 * SLOT_BYTES
    }

    /// Pool buffers lent, and those the pool has in all.
    pub fn pool_lent(&self) -> (usize, usize) {
        (self.lent, self.pool_buffers_used)
    }

    /// Lends `n` of the pool's buffers (the last ones; at least one is kept) for something else
    /// on the card, or takes them back (a smaller `n`): their tiles go (computed again when
    /// needed), their memory is freed, and it is allocated again on taking them back. Between
    /// two frames only. Not on the processor (the pool is mapped there). Returns the buffers lent
    /// now; unchanged when tiles that must stay (an export's) are in the ones to lend.
    pub fn lend_pool(&mut self, n: usize) -> usize {
        let n = n.min(self.pool_buffers_used.saturating_sub(1));
        if n == self.lent || !self.natives.is_empty() {
            return self.lent;
        }
        let spb = self.slots_per_buffer;
        let keep = (self.pool_buffers_used - n) as u32 * spb;
        if n > self.lent {
            // the slots of the buffers to lend: emptied (their partners too), none kept by an export
            let range = keep..self.slots;
            if range.clone().any(|s| self.slot_key[s as usize].is_some_and(|k| self.pinned.contains(&k.hash))) {
                return self.lent;
            }
            for s in range {
                self.evict(s);
            }
            self.free.retain(|&s| s < keep);
            self.evict_queue.clear();
            self.held.retain(|&s| s < keep);
            self.held_old.retain(|&s| s < keep);
            self.fit_keep.retain(|&s| s < keep);
            for h in self.held_more.values_mut() {
                h.retain(|&s| s < keep);
            }
            for b in (self.pool_buffers_used - n)..(self.pool_buffers_used - self.lent) {
                let tiny = self.device.create_buffer(&wgpu::BufferDescriptor {
                    label: Some(&format!("adam tile pool {b} (lent)")),
                    size: 256,
                    usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_DST | wgpu::BufferUsages::COPY_SRC,
                    mapped_at_creation: false,
                });
                std::mem::replace(&mut self.pools[b], tiny).destroy();
            }
        } else {
            for b in (self.pool_buffers_used - self.lent)..(self.pool_buffers_used - n) {
                self.pools[b] = self.device.create_buffer(&wgpu::BufferDescriptor {
                    label: Some(&format!("adam tile pool {b}")),
                    size: spb as u64 * SLOT_BYTES,
                    usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_DST | wgpu::BufferUsages::COPY_SRC,
                    mapped_at_creation: false,
                });
            }
            self.free.extend((self.slots..keep).rev());
        }
        adam_core::session_log::try_line("gpu", &format!("tile pool: {} of {} buffers lent ({} MB in use)", n, self.pool_buffers_used, keep as u64 * SLOT_BYTES >> 20));
        self.slots = keep;
        self.lent = n;
        self.pool_generation += 1;
        self.bind_full_pool();
        self.lent
    }

    pub fn used_slots(&self) -> u32 {
        self.slots - self.free.len() as u32
    }

    pub fn clear_cache(&mut self) {
        self.cache.clear();
        self.slot_key.iter_mut().for_each(|k| *k = None);
        self.slot_last.iter_mut().for_each(|t| *t = 0);
        self.free = (0..self.slots).rev().collect();
        self.evict_queue.clear();
    }

    pub fn begin_frame(&mut self) {
        self.test_device_loss_hook();
        self.frame += 1;
        self.forget_refused();
        self.frame_allocs.clear();
        let s = self.stats;
        self.lifetime.add(s);
        self.stats = Stats::default();
        self.jobs_off = 0;
        self.aux_off = 0;
        self.aux_shared.clear();
        self.graph.salt = self.df_salt.clone();
        self.graph.frames_reloaded = self.frames_reloaded;
        self.text_salts();
        self.graph.exact = self.exact;
        // animated settings at the current frame (after an edit, an undo…)
        let f = self.graph.frame as f32;
        self.graph.apply_anim(f);
        // Add-on Task nodes: which results are on disk (their hash and evaluation follow). Not
        // during an exact export (a Write, a run's own frames): the scene cannot change meanwhile
        // and the export's bands would each pay the keys again
        if !self.exact {
            self.workflow_refresh();
        }
        // OFX frames rendered in the background since the last frame
        self.ofx_poll();
        self.graph.rehash(&self.sources);
        if self.encoder.is_none() {
            self.encoder = Some(self.device.create_command_encoder(&wgpu::CommandEncoderDescriptor { label: Some("adam frame") }));
        }
    }

    pub fn end_frame(&mut self) {
        if !self.in_fit && self.eval_stack.is_empty() {
            self.fit_keep.clear();
        }
        if let Some(enc) = self.encoder.take() {
            self.queue.submit(Some(enc.finish()));
            self.submits += 1;
            self.submit_max_jobs = self.submit_max_jobs.max(self.submit_jobs);
        }
        self.submit_jobs = 0;
        // upload buffers of this frame: remapped once the GPU has finished reading them
        for b in self.staging_used.drain(..) {
            let done = Arc::new(std::sync::atomic::AtomicBool::new(false));
            let d = done.clone();
            b.slice(..).map_async(wgpu::MapMode::Write, move |r| d.store(r.is_ok(), std::sync::atomic::Ordering::Release));
            self.staging_pending.push((b, done));
        }
    }

    /// A ready upload buffer (reused if possible, without re-preparing the memory).
    fn staging_buffer(&mut self) -> wgpu::Buffer {
        if self.staging_free.is_empty() && !self.staging_pending.is_empty() {
            self.poll_gpu();
        }
        // too many buffers in this frame: submit the work done and wait for them to
        // come back, rather than creating more (memory climbed up to 10 GB)
        if self.staging_free.is_empty() && self.staging_used.len() + self.staging_pending.len() >= STAGING_INFLIGHT {
            self.flush();
            // a lost device or a timeout is recorded (the frame fails), the upload goes on
            let _ = self.wait_gpu();
        }
        let mut k = 0;
        while k < self.staging_pending.len() {
            if self.staging_pending[k].1.load(std::sync::atomic::Ordering::Acquire) {
                let (b, _) = self.staging_pending.swap_remove(k);
                if self.staging_free.len() < STAGING_KEEP {
                    self.staging_free.push(b);
                }
            } else {
                k += 1;
            }
        }
        self.staging_free.pop().unwrap_or_else(|| {
            self.device.create_buffer(&wgpu::BufferDescriptor {
                label: Some("upload"),
                size: STAGING_BYTES,
                usage: wgpu::BufferUsages::MAP_WRITE | wgpu::BufferUsages::COPY_SRC,
                mapped_at_creation: true,
            })
        })
    }

    /// The queue the engine submits to (the application's own measures on the same card).
    pub fn queue(&self) -> &wgpu::Queue {
        &self.queue
    }

    /// Built-in and user kernels bind a full window even for the last job of a submission.
    fn write_batch<'a>(&mut self, rest: &mut &'a [Job]) -> (&'a [Job], u64) {
        let budget = self.submit_budget.unwrap_or(usize::MAX).max(1);
        let mut off = (self.jobs_off + 255) & !255;
        if self.submit_jobs >= budget || !jobs_window_fits(off) {
            self.flush();
            off = 0;
        }
        let take = rest.len().min(BATCH_MAX).min(budget - self.submit_jobs);
        let (chunk, after) = rest.split_at(take);
        *rest = after;
        let bytes = bytemuck::cast_slice(chunk);
        self.queue.write_buffer(&self.jobs_buf, off, bytes);
        self.jobs_off = off + bytes.len() as u64;
        self.submit_jobs += take;
        (chunk, off)
    }

    /// Submits the recorded work to the card. The aux buffer is NOT reset: tables
    /// already written (Flare veil, Digital Film tables…) may serve a computation
    /// launched after the submit; overwriting them gave crazy values when the pool was full
    /// (tile uploads then trigger submits in the middle of the frame).
    fn flush(&mut self) {
        self.end_frame();
        self.jobs_off = 0;
        self.encoder = Some(self.device.create_command_encoder(&wgpu::CommandEncoderDescriptor { label: Some("adam frame (suite)") }));
    }

    /// A kernel native_cpu has in Rust, computed in the pool's own memory (processor device: the
    /// pool buffers are mappable): the recorded work submitted and finished, the pool buffers, the
    /// aux data and the meshes mapped, the output tiles written in place, all unmapped before the next
    /// dispatch, which finds them as if a kernel had written them. False when a mapping fails or
    /// the outputs overlap: the WGSL kernel runs instead.
    fn native_dispatch(&mut self, native: &native_cpu::Native, jobs: &[Job]) -> bool {
        use std::sync::atomic::{AtomicU8, Ordering};
        let t = std::time::Instant::now();
        self.end_frame();
        // the data of write_buffer still waiting (tile uploads, aux blocks) reaches the buffers first
        self.queue.submit([]);
        let n = self.pool_buffers_used;
        let aux_len = self.aux_off;
        let geo_len = self.geo_off;
        // 0 waiting, 1 mapped, 2 failed: pools, aux, then the meshes
        let state: Arc<Vec<AtomicU8>> = Arc::new((0..n + 2).map(|_| AtomicU8::new(0)).collect());
        let done = |i: usize| {
            let s = state.clone();
            move |r: Result<(), wgpu::BufferAsyncError>| s[i].store(if r.is_ok() { 1 } else { 2 }, Ordering::Release)
        };
        for b in 0..n {
            self.pools[b].slice(..).map_async(wgpu::MapMode::Write, done(b));
        }
        if aux_len > 0 {
            self.aux_buf.slice(..aux_len).map_async(wgpu::MapMode::Read, done(n));
        } else {
            state[n].store(1, Ordering::Release);
        }
        if geo_len > 0 {
            self.geo_buf.slice(..geo_len).map_async(wgpu::MapMode::Read, done(n + 1));
        } else {
            state[n + 1].store(1, Ordering::Release);
        }
        let waited = self.wait_gpu().is_ok();
        let mapped = waited && state.iter().all(|s| s.load(Ordering::Acquire) == 1);
        let (mut ran, mut declined) = (false, false);
        if mapped {
            let mut views: Vec<wgpu::BufferViewMut> = self.pools[..n].iter().filter_map(|p| p.slice(..).get_mapped_range_mut().ok()).collect();
            let aux_view = if aux_len > 0 { self.aux_buf.slice(..aux_len).get_mapped_range().ok() } else { None };
            let geo_view = if geo_len > 0 { self.geo_buf.slice(..geo_len).get_mapped_range().ok() } else { None };
            if views.len() == n && (aux_len == 0 || aux_view.is_some()) && (geo_len == 0 || geo_view.is_some()) {
                let bases: Vec<*mut u32> = views.iter_mut().map(|v| v.slice(..).as_raw_element_ptr().cast::<u32>().as_ptr()).collect();
                let aux: &[u32] = aux_view.as_deref().map_or(&[], bytemuck::cast_slice);
                let geo: &[u32] = geo_view.as_deref().map_or(&[], bytemuck::cast_slice);
                // SAFETY: each base is the start of a mapped pool buffer of slots_per_buffer tiles,
                // mapped until the views drop below
                if !(native.accepts)(jobs, aux) {
                    declined = true;
                } else if let Some(mem) = unsafe { native_cpu::PoolMem::new(bases, self.slots_per_buffer, jobs, native) } {
                    native_cpu::run(native, jobs, &mem, aux, geo);
                    ran = true;
                }
            }
        }
        // mapped or still waiting (the wait failed): unmapped, which also cancels a waiting map
        for (b, s) in state.iter().enumerate().take(n) {
            if s.load(Ordering::Acquire) != 2 {
                self.pools[b].unmap();
            }
        }
        if aux_len > 0 && state[n].load(Ordering::Acquire) != 2 {
            self.aux_buf.unmap();
        }
        if geo_len > 0 && state[n + 1].load(Ordering::Acquire) != 2 {
            self.geo_buf.unmap();
        }
        self.reopen_frame();
        if !ran {
            if !mapped && !declined {
                self.gpu.record_error("the tile pool could not be mapped for the processor's kernels".into());
            }
            return false;
        }
        self.stats.dispatches += 1;
        self.stats.jobs += jobs.len() as u32;
        if dispatch_log::sync() {
            dispatch_log::note_timed(native.label, jobs.len(), t.elapsed().as_secs_f64());
        }
        dispatch_log::note(native.label, jobs.len());
        true
    }

    /// After a read back in the middle of an evaluation (it submits the frame): a new encoder,
    /// as `flush` makes one.
    pub(crate) fn reopen_frame(&mut self) {
        if self.encoder.is_none() {
            self.jobs_off = 0;
            self.encoder = Some(self.device.create_command_encoder(&wgpu::CommandEncoderDescriptor { label: Some("adam frame (suite)") }));
        }
    }

    // ------------------------------------------------------ allocation --

    fn release(&mut self, s: u32) {
        if let Some(k) = self.slot_key[s as usize].take() {
            self.cache.remove(&k);
            self.free.push(s);
        }
    }

    fn evict(&mut self, s: u32) {
        if let Some(k) = self.slot_key[s as usize] {
            if let Some(pk) = k.partner() {
                if let Some(&o) = self.cache.get(&pk) {
                    self.release(o);
                }
            }
            self.release(s);
            self.stats.evictions += 1;
        }
    }

    fn take_slot(&mut self) -> Option<u32> {
        if let Some(s) = self.free.pop() {
            return Some(s);
        }
        loop {
            // every tile that could go has gone in this frame: refused at once (the scan of all
            // the slots, repeated at each refusal, froze the viewer for minutes on a big tree)
            if self.evict_queue.is_empty() && self.evict_queue_frame == self.frame && self.evict_stage == 2 {
                self.stats.out_of_memory += 1;
                return None;
            }
            if self.evict_queue.is_empty() || self.evict_queue_frame != self.frame {
                let frame = self.frame;
                if self.evict_queue_frame != frame {
                    self.evict_stage = 0;
                }
                // stale tiles first, unsorted (their node has changed since: they will only
                // be reused on undo); only if they are not enough, the others,
                // from least recently used to most recent
                let live: HashSet<u64> = self.graph.ids().filter_map(|i| self.graph.get(i).map(|n| n.hash)).collect();
                // the other viewers' tiles and the buffered nodes' outputs stay too
                let mut spared = self.buffer_slots();
                for h in self.held_more.values() {
                    spared.extend(h.iter().copied());
                }
                let used = |s: u32, e: &Self| {
                    e.slot_key[s as usize].is_some_and(|k| !e.pinned.contains(&k.hash))
                        && e.slot_last[s as usize] < frame
                        && !e.held.contains(&s)
                        && !spared.contains(&s)
                        && !e.held_old.contains(&s)
                        && !e.fit_keep.contains(&s)
                };
                let mut q: Vec<u32> = Vec::new();
                if self.evict_stage == 0 {
                    q = (0..self.slots).filter(|&s| used(s, self) && { let h = self.slot_src[s as usize]; h != 0 && !live.contains(&h) }).collect();
                    self.evict_stage = 1;
                }
                if q.is_empty() && self.evict_stage == 1 {
                    q = (0..self.slots).filter(|&s| used(s, self)).collect();
                    q.sort_unstable_by_key(|&s| std::cmp::Reverse(self.slot_tick[s as usize]));
                    self.evict_stage = 2;
                }
                self.evict_queue = q;
                self.evict_queue_frame = frame;
                if self.evict_queue.is_empty() {
                    self.stats.out_of_memory += 1;
                    return None;
                }
            }
            let s = self.evict_queue.pop()?;
            if self.slot_key[s as usize].is_none()
                || self.slot_last[s as usize] >= self.frame
                || self.held_old.contains(&s)
                || self.fit_keep.contains(&s)
            {
                continue; // already freed (partner), reused, or kept since the queue was made
            }
            self.evict(s);
            if let Some(f) = self.free.pop() {
                return Some(f);
            }
        }
    }

    fn alloc(&mut self, key: TileKey) -> Option<u32> {
        let slot = match self.slice_left.as_mut() {
            Some(0) => {
                self.stats.out_of_memory += 1;
                None
            }
            Some(left) => {
                *left -= 1;
                self.take_slot()
            }
            None => self.take_slot(),
        };
        let Some(s) = slot else {
            if self.refused.is_empty() {
                // (one counted before it in this frame, and forgotten since: a TemporalSmooth gave
                // up, and what was computed below it lacks its image. Nothing is known to be right)
                let first = self.stats.out_of_memory == 1;
                self.cut = first.then(|| (self.frame_allocs.len(), self.eval_calls.clone()));
            }
            self.refused.insert(key);
            return None;
        };
        if self.first_pool_only && s >= self.slots_per_buffer {
            self.bind_full_pool();
        }
        self.touch(s);
        self.frame_allocs.push((s, self.eval_calls.last().copied().unwrap_or(0)));
        self.slot_key[s as usize] = Some(key);
        self.slot_last[s as usize] = self.frame;
        self.slot_born[s as usize] = self.frame;
        self.slot_src[s as usize] = self.eval_stack.last().copied().unwrap_or(0);
        self.cache.insert(key, s);
        Some(s)
    }

    fn touch(&mut self, s: u32) {
        self.tick += 1;
        self.slot_tick[s as usize] = self.tick;
    }

    /// The pool may have room again: what it refused can be asked for.
    fn forget_refused(&mut self) {
        self.refused.clear();
        self.cut = None;
    }

    /// After a frame the pool was too small for: its tiles are kept when they are right, the
    /// others discarded. Right are those of the evaluations that had ended when the pool refused
    /// its first tile: all they read was there. An evaluation under way at that moment was still
    /// missing something, and so is all that came after. The keys of the tiles kept are added to
    /// `seen`; returns how many were not in it.
    fn keep_finished(&mut self, seen: &mut HashSet<TileKey>) -> usize {
        let Some((given, under_way)) = self.cut.take() else {
            // (nothing known to be right: `alloc`)
            self.discard_frame();
            return 0;
        };
        // (a slot given twice in the frame: the last time counts)
        let last: HashMap<u32, (usize, u64)> = self.frame_allocs.iter().enumerate().map(|(i, &(s, call))| (s, (i, call))).collect();
        let mut new = 0;
        for s in 0..self.slots {
            if self.slot_born[s as usize] != self.frame || self.fit_keep.contains(&s) {
                continue;
            }
            let Some(key) = self.slot_key[s as usize] else { continue };
            let right = last.get(&s).is_some_and(|(i, call)| *i < given && *call != 0 && !under_way.contains(call));
            if right {
                new += seen.insert(key) as usize;
            } else {
                self.release(s);
            }
        }
        self.refused.clear();
        new
    }

    /// Discards all tiles computed during the current frame: after running out of memory,
    /// a tile computed from a missing input would be wrong and would stay in the cache.
    pub fn discard_frame(&mut self) {
        for s in 0..self.slots {
            if self.slot_born[s as usize] == self.frame && !self.fit_keep.contains(&s) {
                self.release(s);
            }
        }
        self.forget_refused();
    }

    fn alloc_ref(&mut self, key: TileKey, float: bool) -> Option<TileRef> {
        if !float {
            return self.alloc(TileKey { part: 0, ..key }).map(|s| [s, NONE]);
        }
        let a = self.alloc(TileKey { part: 1, ..key })?;
        match self.alloc(TileKey { part: 2, ..key }) {
            Some(b) => Some([a, b]),
            None => {
                self.release(a);
                None
            }
        }
    }

    /// The tile of `key` when it is in the pool. One the full pool refused earlier in this frame is
    /// given as missing (`NO_TILE`), and counted as refused again: computing it once more ends the
    /// same way, and each path of the tree that leads to it did so (4 million evaluations, minutes
    /// with the window frozen, on a recomposed 8K render zoomed to 100 %).
    fn lookup(&mut self, key: TileKey, float: bool) -> Option<TileRef> {
        if !self.refused.is_empty() {
            let parts: &[u8] = if float { &[1, 2] } else { &[0] };
            if parts.iter().any(|&part| self.refused.contains(&TileKey { part, ..key })) {
                self.stats.out_of_memory += 1;
                return Some(NO_TILE);
            }
        }
        let r = if float {
            let a = *self.cache.get(&TileKey { part: 1, ..key })?;
            let b = *self.cache.get(&TileKey { part: 2, ..key })?;
            [a, b]
        } else {
            [*self.cache.get(&TileKey { part: 0, ..key })?, NONE]
        };
        for s in r {
            if s != NONE {
                self.slot_last[s as usize] = self.frame;
                self.touch(s);
            }
        }
        Some(r)
    }

    /// Batched upload of tiles to VRAM: a single staging buffer, filled on all
    /// cores, then one copy per slot in the frame's command order (much faster
    /// than tile-by-tile `write_buffer` calls).
    fn upload_batch(&mut self, items: &[(u32, &[u32])]) {
        use rayon::prelude::*;
        // disjoint chunks of a buffer: each is filled by a single thread
        struct Part<'a>(wgpu::WriteOnly<'a, [u8]>, &'a [u32]);
        unsafe impl Send for Part<'_> {}
        // a few tiles (a brush stroke's): written through the queue, as `write_slot` (a staging
        // buffer of 64 MB taken, or made, for one tile cost tens of milliseconds a frame)
        if items.iter().map(|(_, w)| w.len() * 4).sum::<usize>() <= 4 << 20 {
            // what the queue writes reaches the card before the passes recorded in this frame: a
            // slot given back by a step that wrote it earlier in the frame (Digital Film frees its
            // maps as it goes) got its tile first, then that step's result over it. The work
            // recorded so far is sent first, so the tile lands after it. (Digital Film's grain was
            // missing in the few tiles a pan uncovers: their noise tiles were overwritten.)
            if self.jobs_off > 0 || !self.staging_used.is_empty() {
                self.flush();
            }
            for (s, w) in items {
                self.write_slot(*s, w);
            }
            return;
        }
        let mut k = 0;
        while k < items.len() {
            // as many tiles as the upload buffer holds
            let mut n = 0;
            let mut bytes = 0u64;
            while k + n < items.len() && bytes + (items[k + n].1.len() * 4) as u64 <= STAGING_BYTES {
                bytes += (items[k + n].1.len() * 4) as u64;
                n += 1;
            }
            let batch = &items[k..k + n];
            k += n;
            let staging = self.staging_buffer();
            {
                // a buffer of a lost device is never mapped: the frame fails, nothing panics
                let mut view = match staging.slice(..bytes).get_mapped_range_mut() {
                    Ok(v) => v,
                    Err(e) => {
                        self.gpu.record_error(format!("upload buffer unavailable: {e}"));
                        continue;
                    }
                };
                let mut rest = view.slice(..);
                let mut chunks = Vec::with_capacity(batch.len());
                for (_, w) in batch {
                    let (a, b) = rest.split_at(w.len() * 4);
                    chunks.push(Part(a, w));
                    rest = b;
                }
                chunks.into_par_iter().for_each(|mut p| p.0.copy_from_slice(bytemuck::cast_slice(p.1)));
            }
            staging.unmap();
            let enc = self.encoder.as_mut().expect("begin_frame missing");
            let mut off = 0u64;
            for (s, w) in batch {
                let b = (*s / self.slots_per_buffer) as usize;
                let local = (*s % self.slots_per_buffer) as u64;
                let len = (w.len() * 4) as u64;
                enc.copy_buffer_to_buffer(&staging, off, &self.pools[b], local * SLOT_BYTES, len);
                off += len;
            }
            self.staging_used.push(staging);
        }
    }

    fn write_slot(&self, s: u32, words: &[u32]) {
        let b = (s / self.slots_per_buffer) as usize;
        let local = (s % self.slots_per_buffer) as u64;
        self.queue.write_buffer(&self.pools[b], local * SLOT_BYTES, bytemuck::cast_slice(words));
    }

    /// Reads a tile back from VRAM (blocking). For tests and writing. When the card fails (lost
    /// device, timeout) the tile is black and the failure recorded (`gpu_failure_since`).
    pub fn read_tile(&mut self, r: TileRef) -> Vec<u32> {
        let n = if r[1] == NONE { 1 } else { 2 };
        self.try_read_tile(r).unwrap_or_else(|_| vec![0; n * SLOT_U32 as usize])
    }

    /// Single-tile reads and the disk cache keep the words after the buffer is unmapped.
    fn mapped_words(&self, staging: &wgpu::Buffer) -> Result<Vec<u32>, String> {
        self.with_mapped_words(staging, |words| words.to_vec())
    }

    /// Borrow the words directly from the staging buffer while it is mapped. The view must
    /// be dropped before unmapping, and only the result of the caller's work may outlive it.
    fn with_mapped_words<T>(&self, staging: &wgpu::Buffer, read: impl FnOnce(&[u32]) -> T) -> Result<T, String> {
        let slice = staging.slice(..);
        let state = Arc::new(std::sync::atomic::AtomicU8::new(0));
        let s = state.clone();
        slice.map_async(wgpu::MapMode::Read, move |r| s.store(if r.is_ok() { 1 } else { 2 }, std::sync::atomic::Ordering::Release));
        self.wait_gpu()?;
        if state.load(std::sync::atomic::Ordering::Acquire) != 1 {
            let m = "reading the image back from the graphics card failed".to_string();
            self.gpu.record_error(m.clone());
            return Err(format!("GPU error: {m}"));
        }
        let out = match slice.get_mapped_range() {
            Ok(view) => Ok(read(bytemuck::cast_slice::<u8, u32>(&view))),
            Err(e) => {
                self.gpu.record_error(e.to_string());
                Err(format!("GPU error: {e}"))
            }
        };
        staging.unmap();
        out
    }

    /// Starts reading one pixel of a half tile (`x`, `y` in the tile) back from the card, without
    /// waiting: its two words copied into an 8-byte buffer after the work already sent, mapped when
    /// the card gets there (`poll_pixel`). A readout under the pointer made with `read_tile` (a whole
    /// tile, then a wait for all the card's work) up to 16 times a second, while a zoom went to full
    /// resolution, made the driver drop the device on an RTX 2070 (Vulkan), every time at the same
    /// point of a test; without it, never.
    pub fn read_pixel_async(&mut self, r: TileRef, x: u32, y: u32) -> Option<PixelRead> {
        if r[0] == NONE || x >= TILE || y >= TILE || self.gpu.is_lost() {
            return None;
        }
        self.end_frame();
        let s = r[0];
        let b = (s / self.slots_per_buffer) as usize;
        let local = (s % self.slots_per_buffer) as u64;
        let buf = self.device.create_buffer(&wgpu::BufferDescriptor { label: Some("pixel readback"), size: 8, usage: wgpu::BufferUsages::MAP_READ | wgpu::BufferUsages::COPY_DST, mapped_at_creation: false });
        let mut enc = self.device.create_command_encoder(&wgpu::CommandEncoderDescriptor { label: Some("pixel readback") });
        enc.copy_buffer_to_buffer(self.pools.get(b)?, local * SLOT_BYTES + (y * TILE + x) as u64 * 8, &buf, 0, 8);
        self.queue.submit(Some(enc.finish()));
        let state = Arc::new(std::sync::atomic::AtomicU8::new(0));
        let st = state.clone();
        buf.slice(..).map_async(wgpu::MapMode::Read, move |r| st.store(if r.is_ok() { 1 } else { 2 }, std::sync::atomic::Ordering::Release));
        Some(PixelRead { buf, state })
    }

    /// A pixel read by `read_pixel_async`: None while the card has not got there, then its two words
    /// (RG and BA as halves), or None inside when the read failed.
    pub fn poll_pixel(&self, p: &PixelRead) -> Option<Option<[u32; 2]>> {
        self.poll_gpu();
        match p.state.load(std::sync::atomic::Ordering::Acquire) {
            0 => None,
            1 => {
                let words = p.buf.slice(..).get_mapped_range().ok().map(|v| {
                    let w = bytemuck::cast_slice::<u8, u32>(&v);
                    [w[0], w[1]]
                });
                p.buf.unmap();
                Some(words)
            }
            _ => Some(None),
        }
    }

    /// `read_tile`, the card's failure returned.
    pub fn try_read_tile(&mut self, r: TileRef) -> Result<Vec<u32>, String> {
        self.end_frame();
        let n = if r[1] == NONE { 1 } else { 2 };
        let staging = self.device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("readback"),
            size: SLOT_BYTES * n as u64,
            usage: wgpu::BufferUsages::MAP_READ | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });
        let mut enc = self.device.create_command_encoder(&wgpu::CommandEncoderDescriptor { label: Some("readback") });
        for (i, &s) in r.iter().take(n).enumerate() {
            let b = (s / self.slots_per_buffer) as usize;
            let local = (s % self.slots_per_buffer) as u64;
            enc.copy_buffer_to_buffer(&self.pools[b], local * SLOT_BYTES, &staging, i as u64 * SLOT_BYTES, SLOT_BYTES);
        }
        self.queue.submit(Some(enc.finish()));
        self.mapped_words(&staging)
    }

    /// Reads half tiles back in batches (one copy + one mapping per batch). When the card fails
    /// the tiles are black and the failure recorded (`gpu_failure_since`).
    pub fn read_tiles_half(&mut self, refs: &[TileRef]) -> Vec<Vec<u32>> {
        let mut out = Vec::with_capacity(refs.len());
        self.visit_tiles_half(refs, |_, words| out.push(words.to_vec()));
        out
    }

    /// As `read_tiles_half`, visiting each tile in order while its batch is mapped. Receives the
    /// index in `refs` and the packed RG and BA words (an empty slice for a missing tile).
    /// A Write can unpack straight into its image without copying the batch or collecting tiles.
    pub fn visit_tiles_half(&mut self, refs: &[TileRef], mut visit: impl FnMut(usize, &[u32])) {
        self.end_frame();
        let mut first = 0;
        for chunk in refs.chunks(128) {
            let staging = self.device.create_buffer(&wgpu::BufferDescriptor {
                label: Some("readback batch"),
                size: SLOT_BYTES * chunk.len() as u64,
                usage: wgpu::BufferUsages::MAP_READ | wgpu::BufferUsages::COPY_DST,
                mapped_at_creation: false,
            });
            let mut enc = self.device.create_command_encoder(&wgpu::CommandEncoderDescriptor { label: Some("readback batch") });
            for (i, r) in chunk.iter().enumerate() {
                if r[0] == NONE {
                    continue;
                }
                let b = (r[0] / self.slots_per_buffer) as usize;
                let local = (r[0] % self.slots_per_buffer) as u64;
                enc.copy_buffer_to_buffer(&self.pools[b], local * SLOT_BYTES, &staging, i as u64 * SLOT_BYTES, SLOT_BYTES);
            }
            self.queue.submit(Some(enc.finish()));
            let mut tile = |i: usize, words: &[u32]| visit(first + i, if chunk[i][0] == NONE { &[] } else { words });
            let mapped = self.with_mapped_words(&staging, |words| {
                for (i, w) in words.chunks_exact(SLOT_U32 as usize).enumerate() {
                    tile(i, w);
                }
            });
            if mapped.is_err() {
                // The GPU failure is recorded. Keep the same indices and empty tiles as on success.
                let black = vec![0; SLOT_U32 as usize];
                for i in 0..chunk.len() {
                    tile(i, &black);
                }
            }
            first += chunk.len();
        }
    }

    /// Color picker: computed rgba value of node `n` at pixel (x, y), full resolution.
    pub fn sample_node(&mut self, n: usize, x: u32, y: u32) -> Option<[f32; 4]> {
        self.sample_node_level(n, RGBA, x, y, 0)
    }

    /// Average of node `n` over the rectangle [x0, y0, x1, y1] (full-resolution pixels, bounds
    /// included; one pixel in 1 to 4 in each direction depending on size): area picker.
    pub fn sample_node_rect(&mut self, n: usize, r: [u32; 4]) -> Option<[f32; 4]> {
        let (w, h) = self.graph.size(n, &self.sources);
        if r[0] >= w || r[1] >= h {
            return None;
        }
        let (x1, y1) = (r[2].min(w - 1), r[3].min(h - 1));
        let step = ((((x1 - r[0] + 1) * (y1 - r[1] + 1)) as f32 / 65536.0).sqrt().ceil() as u32).clamp(1, 4);
        let tiles: Vec<TileCoord> = (r[1] / TILE..=y1 / TILE).flat_map(|ty| (r[0] / TILE..=x1 / TILE).map(move |tx| TileCoord { tx, ty })).collect();
        self.begin_frame();
        let refs = self.eval(n, RGBA, 0, &tiles);
        let words = self.read_tiles_half(&refs);
        let hf = |v: u32| half::f16::from_bits(v as u16).to_f32() as f64;
        let (mut acc, mut cnt) = ([0f64; 4], 0u32);
        for (t, wd) in tiles.iter().zip(&words) {
            if wd.is_empty() {
                continue;
            }
            for y in (r[1]..=y1).step_by(step as usize).filter(|y| y / TILE == t.ty) {
                for x in (r[0]..=x1).step_by(step as usize).filter(|x| x / TILE == t.tx) {
                    let o = (((y % TILE) * TILE + (x % TILE)) * 2) as usize;
                    let v = [hf(wd[o]), hf(wd[o] >> 16), hf(wd[o + 1]), hf(wd[o + 1] >> 16)];
                    for k in 0..4 {
                        acc[k] += v[k];
                    }
                    cnt += 1;
                }
            }
        }
        (cnt > 0).then(|| acc.map(|v| (v / cnt as f64) as f32))
    }

    /// Value of a (half) layer of node `n` at pixel (x, y) (full-resolution coordinates), read
    /// at resolution level `level` (the viewer's: its tiles are already computed).
    pub fn sample_node_level(&mut self, n: usize, layer: &str, x: u32, y: u32, level: u32) -> Option<[f32; 4]> {
        let (w, h) = self.graph.size(n, &self.sources);
        if x >= w || y >= h {
            return None;
        }
        let (x, y) = (x >> level, y >> level);
        let t = TileCoord { tx: x / TILE, ty: y / TILE };
        self.begin_frame();
        let r = self.eval(n, layer, level, &[t]);
        let words = self.read_tiles_half(&r);
        let wd = words.first().filter(|v| !v.is_empty())?;
        let o = (((y % TILE) * TILE + (x % TILE)) * 2) as usize;
        let hf = |v: u32| half::f16::from_bits(v as u16).to_f32();
        Some([hf(wd[o]), hf(wd[o] >> 16), hf(wd[o + 1]), hf(wd[o + 1] >> 16)])
    }

    /// Cryptomatte picker: name of the object with the highest coverage at level-0 pixel (x, y).
    /// Value of a layer of the source upstream of a node, at pixel (x, y) (picker).
    pub fn sample_layer(&self, node: usize, layer: &str, x: u32, y: u32) -> Option<[f32; 4]> {
        let v = self.sample_file(node, layer, x, y)?;
        let Some(NodeKind::Read { source, exr_space, .. }) = self.graph.read_of(node).and_then(|r| self.graph.get(r)).map(|n| &n.kind) else { return Some(v) };
        // as the Read gives it: an EXR in another colour space, converted
        Some(match self.sources.get(*source).and_then(|s| s.exr_matrix(exr_space, layer)) {
            Some(m) => {
                let c = m.map(|r| r[0] * v[0] + r[1] * v[1] + r[2] * v[2]);
                [c[0], c[1], c[2], v[3]]
            }
            None => v,
        })
    }

    /// `sample_layer`, the value in the file.
    fn sample_file(&self, node: usize, layer: &str, x: u32, y: u32) -> Option<[f32; 4]> {
        let src = self.sources.get(self.graph.source_of(node)?)?;
        if x >= src.width || y >= src.height {
            return None;
        }
        let i = src.layer_index(layer)?;
        let data = src.layer(i);
        let t = TileCoord { tx: x / TILE, ty: y / TILE };
        let px = (((y % TILE) * TILE + (x % TILE)) * 2) as usize;
        let w = data.tile(t);
        if data.is_float() {
            let slot = SLOT_U32 as usize;
            Some([f32::from_bits(w[px]), f32::from_bits(w[px + 1]), f32::from_bits(w[slot + px]), f32::from_bits(w[slot + px + 1])])
        } else {
            let h = |v: u32| half::f16::from_bits(v as u16).to_f32();
            Some([h(w[px]), h(w[px] >> 16), h(w[px + 1]), h(w[px + 1] >> 16)])
        }
    }

    pub fn crypto_pick(&mut self, node: usize, x: u32, y: u32) -> Option<String> {
        let layer = match self.graph.get(node).map(|n| &n.kind) {
            Some(NodeKind::Cryptomatte { layer, .. }) => layer.clone(),
            Some(NodeKind::Decal(dp)) => dp.layer.clone(),
            Some(NodeKind::Texture(tp)) => tp.layer.clone(),
            _ => return None,
        };
        let si = self.crypto_source(node, &layer)?;
        let src = self.sources.get(si)?;
        if x >= src.width || y >= src.height {
            return None;
        }
        let manifest = src.crypto.iter().find(|m| m.layer == layer)?;
        let t = TileCoord { tx: x / TILE, ty: y / TILE };
        let px = (((y % TILE) * TILE + (x % TILE)) * 2) as usize;
        let slot = SLOT_U32 as usize;
        let mut best: Option<(u32, f32)> = None;
        for r in 0..3 {
            let Some(i) = src.layer_index(&format!("{layer}{r:02}")) else { continue };
            let data = src.layer(i);
            let words = data.tile(t);
            for (id, cov) in [(words[px], f32::from_bits(words[px + 1])), (words[slot + px], f32::from_bits(words[slot + px + 1]))] {
                if cov > 0.0 && best.map(|b| cov > b.1).unwrap_or(true) {
                    best = Some((id, cov));
                }
            }
        }
        let (id, _) = best?;
        manifest.entries.iter().find(|(_, i)| *i == id).map(|(n, _)| n.clone())
    }

    /// Every kernel's pipeline made now, in parallel, instead of one by one at its first use: the
    /// comparison test of the processor's Rust kernels, whose lavapipe run would otherwise spend
    /// most of its time compiling one kernel after another (lavapipe compiles at creation).
    #[doc(hidden)]
    pub fn compile_kernels(&mut self) {
        let (device, layout, module) = (&self.device, &self.kernels_layout, &self.kernels_module);
        let todo: Vec<usize> = (0..KERNELS.len()).filter(|&k| self.pipelines[k].get().is_none()).collect();
        let made: Vec<(usize, Result<wgpu::ComputePipeline, String>)> = std::thread::scope(|s| {
            let hs: Vec<_> = todo.iter().map(|&k| s.spawn(move || (k, kernel_pipeline(device, layout, module, KERNELS[k])))).collect();
            hs.into_iter().filter_map(|h| h.join().ok()).collect()
        });
        for (k, p) in made {
            let _ = self.pipelines[k].set(p);
        }
    }

    /// The pipelines of the kernels `entries` (their names in KERNELS) made on a thread of their
    /// own, one after the other, instead of at their first use in the thread that evaluates: an
    /// application whose evaluations run in its window's thread starts this for the kernels a
    /// common action needs first (a mask: its shader took half a second to compile on DX12, the
    /// window frozen meanwhile). A kernel dispatched while it is being made there waits for it;
    /// one made already is left as it is. Returns at once.
    pub fn compile_kernels_away(&self, entries: &[&str]) {
        let todo: Vec<usize> =
            entries.iter().filter_map(|e| KERNELS.iter().position(|k| k == e)).filter(|&k| self.pipelines[k].get().is_none()).collect();
        if todo.is_empty() {
            return;
        }
        let (device, layout, module, pipelines) =
            (self.device.clone(), self.kernels_layout.clone(), self.kernels_module.clone(), self.pipelines.clone());
        let _ = std::thread::Builder::new().name("adam kernels".into()).spawn(move || {
            for k in todo {
                pipelines[k].get_or_init(|| kernel_pipeline(&device, &layout, &module, KERNELS[k]));
            }
        });
    }

    /// Whether kernel `entry`'s pipeline is made (`compile_kernels_away`).
    pub fn kernel_ready(&self, entry: &str) -> bool {
        KERNELS.iter().position(|k| *k == entry).is_some_and(|k| self.pipelines[k].get().is_some())
    }

    // -------------------------------------------------------- dispatch --

    fn dispatch(&mut self, kernel: Kernel, jobs: &[Job]) {
        // on a processor device, the kernels native_cpu has in Rust
        if let Some(&Some(native)) = self.natives.get(kernel as usize) {
            if !jobs.is_empty() && self.native_dispatch(&native, jobs) {
                return;
            }
        }
        let mut rest = jobs;
        while !rest.is_empty() {
            let (chunk, off) = self.write_batch(&mut rest);
            let entry = KERNELS[kernel as usize];
            // a driver that refuses a kernel: a recorded error (the frame fails), never a panic
            let pipeline = self.pipelines[kernel as usize].get_or_init(|| kernel_pipeline(&self.device, &self.kernels_layout, &self.kernels_module, entry));
            let pipeline = match pipeline {
                Ok(p) => p,
                Err(e) => {
                    self.gpu.record_error(format!("GPU kernel {entry} unavailable: {e}"));
                    continue;
                }
            };
            let enc = self.encoder.as_mut().expect("begin_frame missing");
            let mut pass = enc.begin_compute_pass(&wgpu::ComputePassDescriptor { label: None, timestamp_writes: None });
            pass.set_pipeline(pipeline);
            pass.set_bind_group(0, &self.bind_group, &[off as u32]);
            pass.dispatch_workgroups(TILE / 16, TILE / 16, chunk.len() as u32);
            dispatch_log::note(entry, chunk.len());
            drop(pass);
            self.stats.dispatches += 1;
            if dispatch_log::sync() {
                // diagnostics: each dispatch alone, timed to the end of its work
                self.flush();
                let t = std::time::Instant::now();
                let _ = self.wait_gpu();
                dispatch_log::note_timed(entry, chunk.len(), t.elapsed().as_secs_f64());
            }
            self.stats.jobs += chunk.len() as u32;
        }
    }

    fn neighborhood(map: &HashMap<TileCoord, TileRef>, t: TileCoord, dx_range: bool, dy_range: bool) -> [u32; 9] {
        let mut nb = [NONE; 9];
        for dy in -1i32..=1 {
            for dx in -1i32..=1 {
                if (dx != 0 && !dx_range) || (dy != 0 && !dy_range) {
                    continue;
                }
                let x = t.tx as i32 + dx;
                let y = t.ty as i32 + dy;
                if x < 0 || y < 0 {
                    continue;
                }
                if let Some(s) = map.get(&TileCoord { tx: x as u32, ty: y as u32 }) {
                    nb[((dy + 1) * 3 + (dx + 1)) as usize] = s[0];
                }
            }
        }
        nb
    }

    /// The pixels of tile `t` inside an image of `lw` × `lh` (at its level).
    pub(crate) fn tile_rect(t: TileCoord, lw: u32, lh: u32) -> Rect {
        [t.tx * TILE, t.ty * TILE, ((t.tx + 1) * TILE).min(lw), ((t.ty + 1) * TILE).min(lh)]
    }

    /// The input a node needs to compute the pixels `need` of its tiles `tiles` (the whole tiles
    /// when None) reading `rx`, `ry` pixels around each (its reach): the input's tiles touched and,
    /// for each, the pixels of it needed (the bounding box of what each output tile asks of it),
    /// in an image of `lw` × `lh`. A reach of TILE or more on an axis takes the whole tiles around
    /// on it (as the 3 × 3 neighbourhood always did: a kernel's reads beyond are clamped to those
    /// tiles). So a chain of nodes reading a few pixels around grows its region by those pixels
    /// at each step, not by a tile.
    pub(crate) fn grow_need(tiles: &[TileCoord], need: Option<&[Rect]>, rx: u32, ry: u32, lw: u32, lh: u32) -> (Vec<TileCoord>, Vec<Rect>) {
        let mut map: HashMap<TileCoord, Rect> = HashMap::new();
        for (i, t) in tiles.iter().enumerate() {
            let r = need.and_then(|n| n.get(i)).copied().unwrap_or_else(|| Self::tile_rect(*t, lw, lh));
            if r[0] >= r[2] || r[1] >= r[3] {
                continue;
            }
            let [x0, y0, x1, y1] = grow_rect(r, rx, ry, lw, lh);
            if x0 >= x1 || y0 >= y1 {
                continue;
            }
            for ty in y0 / TILE..=(y1 - 1) / TILE {
                for tx in x0 / TILE..=(x1 - 1) / TILE {
                    let c = TileCoord { tx, ty };
                    let tr = Self::tile_rect(c, lw, lh);
                    let part = [x0.max(tr[0]), y0.max(tr[1]), x1.min(tr[2]), y1.min(tr[3])];
                    map.entry(c).and_modify(|e| *e = [e[0].min(part[0]), e[1].min(part[1]), e[2].max(part[2]), e[3].max(part[3])]).or_insert(part);
                }
            }
        }
        let mut v: Vec<(TileCoord, Rect)> = map.into_iter().collect();
        v.sort_by_key(|(t, _)| *t);
        v.into_iter().unzip()
    }

    /// The reach a Kernel node is evaluated with (`kernel_eval`): its declared one
    /// (`kernel::reach_px`), the tiles around when one of its inputs is not of its size.
    pub(crate) fn kernel_reach(&self, n: usize, kp: &KernelParams, meta: &kernel::Meta, level: u32) -> (u32, u32) {
        if self.whole_tiles {
            return if meta.own_pixel { (0, 0) } else { (TILE, TILE) };
        }
        let (w, h) = self.graph.size(n, &self.sources);
        let Some(node) = self.graph.get(n) else { return (TILE, TILE) };
        let declared = kp.inputs as usize;
        let same_size =
            (0..meta.inputs.min(declared)).filter_map(|k| node.inputs.get(k).copied().flatten()).all(|i| self.graph.size(i, &self.sources) == (w, h));
        if same_size {
            kernel::reach_px(meta, &kp.floats(meta), level, w, h)
        } else {
            (TILE, TILE)
        }
    }

    /// Where a node computing in part sends its needs (`plan_needs`): its reach and the inputs it
    /// reads with it, and how many passes share them. None for a node that computes whole tiles.
    fn plan_edges(&self, n: usize, level: u32) -> Option<PlanEdges> {
        let single = |reach, inputs| Some(PlanEdges { reach, inputs, passes: 1 });
        let node = self.graph.get(n)?;
        let pass = node.inputs.get(node.kind.passthrough_input()).copied().flatten();
        if node.disabled || matches!(node.kind, NodeKind::Dot) {
            return single((0, 0), pass.into_iter().collect());
        }
        match &node.kind {
            NodeKind::PhotoAdjust(_) => single((0, 0), pass.into_iter().collect()),
            NodeKind::LayerBlend(_) => single((0, 0), node.inputs.iter().take(2).flatten().copied().collect()),
            NodeKind::Glow(gp) => {
                let r = pass.map_or(0, |i| self.glow_reach(i, gp, level));
                Some(PlanEdges { reach: (r, r), inputs: pass.into_iter().collect(), passes: 1 + gp.octave_count() as usize })
            }
            NodeKind::Kernel(kp) => {
                let meta = kernel::check_cached(&kp.source).ok()?;
                let declared = kp.inputs as usize;
                let ins = (0..meta.inputs.min(declared)).filter_map(|k| node.inputs.get(k).copied().flatten()).collect();
                single(self.kernel_reach(n, kp, &meta, level), ins)
            }
            _ => None,
        }
    }

    /// The pixels every node computing in part (`region_reach`) under `n` will be asked for, when
    /// `tiles` (`need` of them) of `n` are evaluated: each node's readers' needs gathered (in the
    /// graph's order, readers first) before any is computed. Each node then computes them all at
    /// once (`eval_node`), under one key a tile: two readers asking for different parts (Detail's
    /// colour scales reach 60 pixels around, its blurs a few) share its tiles, instead of each
    /// computing the chain above for its own part.
    fn plan_needs(&self, n: usize, level: u32, tiles: &[TileCoord], need: Option<&[Rect]>) -> PixelNeeds {
        // Keep the size memo for the walk. Otherwise each reach sizes its entire input chain.
        let _scope = SizeScope::enter();
        let mut order = Vec::new();
        let mut needs = PixelNeeds::new();
        let mut seen = HashSet::new();
        let mut stack = vec![(n, None::<PlanEdges>)];
        while let Some((u, done)) = stack.pop() {
            if let Some(edges) = done {
                // Rounding up costs no input tiles all the way to the sources.
                if edges.inputs.is_empty() || (edges.reach == (0, 0) && edges.inputs.iter().all(|i| needs.contains_key(i))) {
                    needs.insert(u, Footprint::Whole);
                } else {
                    order.push((u, edges));
                }
            } else if seen.insert(u) {
                if let Some(edges) = self.plan_edges(u, level) {
                    let at = stack.len();
                    stack.extend(edges.inputs.iter().map(|&i| (i, None)));
                    stack.insert(at, (u, Some(edges)));
                } else {
                    needs.insert(u, Footprint::Whole);
                }
            }
        }
        if order.is_empty() {
            return needs;
        }
        let (w, h) = self.graph.size(n, &self.sources);
        let (lw, lh) = level_size(w, h, level);
        let parts: HashMap<_, _> = tiles
            .iter()
            .enumerate()
            .map(|(i, &t)| (t, need.and_then(|nd| nd.get(i)).copied().unwrap_or_else(|| Self::tile_rect(t, lw, lh))))
            .collect();
        // A rectangular view stays rectangular through a chain of reaches.
        let bounds = parts.values().copied().reduce(|a, b| union_rect(&a, &b)).unwrap_or_default();
        let area = |r: &Rect| r[2].saturating_sub(r[0]) as u64 * r[3].saturating_sub(r[1]) as u64;
        let dense = !parts.is_empty() && parts.values().map(area).sum::<u64>() == area(&bounds);
        needs.insert(n, if dense { Footprint::Area(bounds) } else { Footprint::Sparse(parts) });

        for (u, PlanEdges { reach: (rx, ry), inputs: ins, passes }) in order.into_iter().rev() {
            let (w, h) = self.graph.size(u, &self.sources);
            let (lw, lh) = level_size(w, h, level);
            match needs.get_mut(&u) {
                Some(Footprint::Area(r)) => {
                    let whole = tile_bounds(*r, lw, lh);
                    let mut input = grow_rect(*r, rx, ry, lw, lh);
                    if *r != whole {
                        // Each part costs another job when the view or band crosses it.
                        // Compare that border with the extra input tiles for whole jobs.
                        let extra = grow_rect(whole, rx, ry, lw, lh);
                        let added = tiles_in(extra).saturating_sub(tiles_in(input)) * ins.len();
                        if whole == [0, 0, lw, lh] || ((rx, ry) != (0, 0) && added <= passes * border_tiles(*r, lw, lh)) {
                            *r = whole;
                            input = extra;
                        }
                    }
                    for i in ins {
                        if let Footprint::Area(a) = needs.entry(i).or_insert(Footprint::Area(input)) {
                            *a = union_rect(a, &input);
                        }
                    }
                }
                Some(Footprint::Sparse(mine)) => {
                    let (gx, gy) = tile_grid(lw, lh);
                    if mine.len() == gx as usize * gy as usize && mine.keys().all(|t| t.tx < gx && t.ty < gy) {
                        for (&t, r) in mine.iter_mut() {
                            *r = Self::tile_rect(t, lw, lh);
                        }
                    }
                    let (ts, rs): (Vec<_>, Vec<_>) = mine.iter().map(|(t, r)| (*t, *r)).unzip();
                    let (it, ir) = Self::grow_need(&ts, Some(&rs), rx, ry, lw, lh);
                    for i in ins {
                        if let Footprint::Sparse(m) = needs.entry(i).or_insert_with(|| Footprint::Sparse(HashMap::new())) {
                            for (&t, &r) in it.iter().zip(&ir) {
                                m.entry(t).and_modify(|e| *e = union_rect(e, &r)).or_insert(r);
                            }
                        }
                    }
                }
                _ => {}
            }
        }
        needs
    }

    /// How far around its pixel node `node` reads its rgba inputs at `level` when it computes
    /// only part of a tile (`grow_need`): None for a node that computes its tiles whole, from
    /// whole tiles (all but these: a Kernel that reads within a tile around, a photo adjustment,
    /// a layer's blend, a Glow, the last two reading their inputs at the pixel; a Glow's octaves
    /// are read around the part, `octave_need`).
    fn region_reach(&self, n: usize, node: &Node, level: u32) -> Option<(u32, u32)> {
        if node.disabled || self.whole_tiles {
            return None;
        }
        match &node.kind {
            NodeKind::PhotoAdjust(_) | NodeKind::LayerBlend(_) | NodeKind::Glow(_) => Some((0, 0)),
            NodeKind::Kernel(kp) => {
                let meta = kernel::check_cached(&kp.source).ok()?;
                let r = self.kernel_reach(n, kp, &meta, level);
                (r.0 < TILE || r.1 < TILE).then_some(r)
            }
            _ => None,
        }
    }

    fn dilate(tiles: &[TileCoord], gx: u32, gy: u32, rx: i32, ry: i32) -> Vec<TileCoord> {
        let mut set = HashSet::new();
        for t in tiles {
            for dy in -ry..=ry {
                for dx in -rx..=rx {
                    let x = t.tx as i32 + dx;
                    let y = t.ty as i32 + dy;
                    if x >= 0 && y >= 0 && (x as u32) < gx && (y as u32) < gy {
                        set.insert(TileCoord { tx: x as u32, ty: y as u32 });
                    }
                }
            }
        }
        let mut v: Vec<TileCoord> = set.into_iter().collect();
        v.sort();
        v
    }

    /// "mask" input `m`: the chosen channel (`spec`) passed into all four components
    /// (rgba.alpha by default: the image of `m` as is, with no extra step).
    pub fn eval_mask(&mut self, spec: &MaskChannel, m: usize, level: u32, tiles: &[TileCoord]) -> Vec<TileRef> {
        if spec.is_default() {
            return self.eval(m, RGBA, level, tiles);
        }
        let layer = if spec.layer.is_empty() { RGBA.to_string() } else { spec.layer.clone() };
        let float = self.layer_is_float(m, &layer);
        let src = self.eval(m, &layer, level, tiles);
        let Some(mh) = self.graph.get(m).map(|n| n.hash) else { return vec![NO_TILE; tiles.len()] };
        let hash = layer_hash(mh, &layer) ^ (0x6368_616e_6d73_6b00 | (spec.channel as u64 + 1));
        let (w, h) = self.graph.size(m, &self.sources);
        let (lw, lh) = level_size(w, h, level);
        let mut p = [0.0f32; 16];
        p[0] = spec.channel as f32;
        p[1] = if float { 1.0 } else { 0.0 };
        let mut out = vec![NO_TILE; tiles.len()];
        let mut jobs = Vec::new();
        for (i, (t, s)) in tiles.iter().zip(src).enumerate() {
            let key = TileKey { hash, level, tx: t.tx, ty: t.ty, part: 0 };
            if let Some(r) = self.lookup(key, false) {
                out[i] = r;
                continue;
            }
            if s[0] == NONE {
                continue;
            }
            let Some(r) = self.alloc_ref(key, false) else { continue };
            let mut j = Job::new(r[0], level, *t, lw, lh, p);
            j.a[0] = s[0];
            j.a[1] = s[1];
            jobs.push(j);
            out[i] = r;
        }
        if !jobs.is_empty() {
            self.dispatch(Kernel::ChanMask, &jobs);
        }
        out
    }

    fn eval_map(&mut self, n: usize, layer: &str, level: u32, tiles: &[TileCoord]) -> HashMap<TileCoord, TileRef> {
        let slots = self.eval(n, layer, level, tiles);
        tiles.iter().copied().zip(slots).collect()
    }

    /// Band evaluation for large requests (full-frame render).
    pub fn eval_banded(
        &mut self,
        n: usize,
        layer: &str,
        level: u32,
        tiles: &[TileCoord],
        band: usize,
        mut consume: impl FnMut(&mut Engine, &[TileCoord], &[TileRef]),
    ) -> Stats {
        let mut total = Stats::default();
        for chunk in tiles.chunks(band.max(1)) {
            self.begin_frame();
            let slots = self.eval(n, layer, level, chunk);
            self.end_frame();
            consume(self, chunk, &slots);
            total.add(self.stats);
        }
        total
    }

    /// RAM held by the source layers: (full resolution, reduced levels).
    pub fn source_ram_bytes(&self) -> (u64, u64) {
        let mut t = (0, 0);
        for s in &self.sources {
            for i in 0..s.layers.len() {
                let (f, r) = s.layer_bytes(i);
                t.0 += f;
                t.1 += r;
            }
        }
        t
    }

    /// RAM running short: frees at least `need` bytes of layers, least recently
    /// used first, full resolution before the reduced levels, never those of the current
    /// frame (they are reloaded when needed, identically). Returns the bytes freed.
    /// Working resolution change: the sequence and clip cache keeps only
    /// level `level`, and sequence frames drop what they held (reloaded when needed).
    /// Returns the bytes freed from the cache.
    /// Lets go of everything held in memory: the sequence and clip frames in RAM, the decoded
    /// layers of every source and the tiles on the graphics card (all read again from the files
    /// when needed, identical). Returns the RAM bytes of the sequence cache let go.
    pub fn clear_memory(&mut self) -> u64 {
        let (bytes, _) = seq::ram_usage();
        seq::clear_ram();
        for s in self.sources.iter() {
            s.unload();
        }
        self.tsmooth = Default::default();
        self.clear_cache();
        bytes
    }

    pub fn keep_level(&mut self, level: u32) -> u64 {
        let freed = seq::ram_keep_level(level);
        for s in self.sources.iter().filter(|s| s.is_seq()) {
            s.unload();
        }
        freed
    }

    pub fn trim_ram(&mut self, need: u64) -> u64 {
        let mut freed = 0u64;
        for full in [true, false] {
            let mut cand: Vec<(u64, usize, usize, u64)> = Vec::new();
            for (si, s) in self.sources.iter().enumerate() {
                for li in 0..s.layers.len() {
                    let (f, r) = s.layer_bytes(li);
                    let bytes = if full { f } else { r };
                    let used = self.layer_use.get(&(si, li)).copied().unwrap_or((0, 0));
                    let last = if full { used.0 } else { used.1 };
                    if bytes > 0 && last < self.frame {
                        cand.push((last, si, li, bytes));
                    }
                }
            }
            cand.sort_by_key(|c| (c.0, std::cmp::Reverse(c.3)));
            for (_, si, li, _) in cand {
                if freed >= need {
                    return freed;
                }
                freed += self.sources[si].unload_layer(li, full);
                self.trimmed.insert(si);
            }
        }
        freed
    }


    /// Source layers the graph uses (Shuffle, Cryptomatte, rgba).
    fn wanted_layers(&self, source: usize) -> Vec<usize> {
        self.wanted_layers_scoped(source, self.view_scoped)
    }

    /// `wanted_layers`, limited to the displayed tree or not (`scoped`).
    fn wanted_layers_scoped(&self, source: usize, scoped: bool) -> Vec<usize> {
        let src = &self.sources[source];
        // the Reads that read this source (a frame of a sequence: the pattern's Read)
        let reads: Vec<usize> = self
            .graph
            .ids()
            .filter(|&id| match self.graph.get(id).map(|n| &n.kind) {
                Some(NodeKind::Read { source: s, path, .. }) => *s == source || (seq::is_pattern(path) && seq::matches_pattern(&self.resolve_path(path), &src.name)),
                _ => false,
            })
            .collect();
        let names: HashSet<String> = if reads.is_empty() {
            self.wanted_names()
        } else if src.is_seq() {
            // sequence frame: the layers of what is displayed (the others load on demand)
            let pats: HashSet<String> = reads
                .iter()
                .filter_map(|&r| match self.graph.get(r).map(|n| &n.kind) {
                    Some(NodeKind::Read { path, .. }) if seq::is_pattern(path) => Some(self.resolve_path(path)),
                    _ => None,
                })
                .collect();
            pats.iter().flat_map(|p| self.wanted_names_for_pattern(p)).collect()
        } else if let Some(up) = scoped.then(|| self.upstream_of_viewed()).flatten() {
            if !reads.iter().any(|r| up.contains(r)) {
                return Vec::new();
            }
            reads.iter().flat_map(|&r| self.wanted_names_in(self.downstream(r).into_iter().filter(|n| up.contains(n)))).collect()
        } else {
            reads.iter().flat_map(|&r| self.wanted_names_from(r)).collect()
        };
        src.layers.iter().enumerate().filter(|(_, l)| names.contains(&l.name)).map(|(i, _)| i).collect()
    }

    /// The displayed node and everything upstream of it (None: nothing displayed).
    fn upstream_of_viewed(&self) -> Option<HashSet<usize>> {
        self.graph.viewed().map(|v| self.upstream_of(v))
    }

    /// Node `v` and everything upstream of it.
    fn upstream_of(&self, v: usize) -> HashSet<usize> {
        let mut up: HashSet<usize> = HashSet::new();
        let mut stack = vec![v];
        while let Some(n) = stack.pop() {
            if up.insert(n) {
                if let Some(nd) = self.graph.get(n) {
                    stack.extend(nd.inputs.iter().flatten().copied());
                }
            }
        }
        up
    }

    /// Frees the decoded pixels of the still images no Read shows any more (a PSD's earlier
    /// layer choices, a colour space left): read again if a Read comes back to them. Returns the
    /// bytes given back.
    pub fn release_unused_images(&mut self) -> u64 {
        let used: HashSet<usize> = self.graph.ids().filter_map(|id| match self.graph.get(id).map(|n| &n.kind) {
            Some(NodeKind::Read { source, .. }) => Some(*source),
            _ => None,
        }).collect();
        let mut freed = 0;
        for si in 0..self.sources.len() {
            let s = &self.sources[si];
            if used.contains(&si) || s.is_seq() || !matches!(s.kind, SourceKind::Image { .. }) {
                continue;
            }
            for li in 0..s.layers.len() {
                freed += s.unload_layer(li, true) + s.unload_layer(li, false);
            }
        }
        freed
    }

    /// The displayed node changed (`view_scoped`): the layers of still images it no longer
    /// uses are freed (re-read when needed). Returns the bytes given back.
    pub fn release_unviewed(&mut self) -> u64 {
        if !self.view_scoped {
            return 0;
        }
        let mut freed = 0;
        for si in 0..self.sources.len() {
            if self.sources[si].is_seq() {
                continue;
            }
            let keep: HashSet<usize> = self.wanted_layers(si).into_iter().collect();
            for li in 0..self.sources[si].layers.len() {
                if !keep.contains(&li) {
                    let (f, r) = self.sources[si].layer_bytes(li);
                    if f > 0 {
                        freed += self.sources[si].unload_layer(li, true);
                    }
                    if r > 0 {
                        freed += self.sources[si].unload_layer(li, false);
                    }
                }
            }
        }
        freed
    }

    /// Layers read only by the nodes downstream of Read `read`: a sequence does not load the
    /// layers used only by other trees of the scene (cryptos, P…).
    fn wanted_names_from(&self, read: usize) -> HashSet<String> {
        self.wanted_names_in(self.downstream(read).into_iter())
    }

    /// Nodes downstream of `n` (itself included).
    fn downstream(&self, n0: usize) -> HashSet<usize> {
        let mut children: HashMap<usize, Vec<usize>> = HashMap::new();
        for id in self.graph.ids() {
            if let Some(n) = self.graph.get(id) {
                for i in n.inputs.iter().flatten() {
                    children.entry(*i).or_default().push(id);
                }
            }
        }
        let mut seen: HashSet<usize> = HashSet::new();
        let mut stack = vec![n0];
        while let Some(n) = stack.pop() {
            if seen.insert(n) {
                stack.extend(children.get(&n).into_iter().flatten().copied());
            }
        }
        seen
    }

    /// Layers the sequences `pattern` (resolved) must prepare: those of the nodes between its Read
    /// and the displayed node (a dangling Shuffle, connected to nothing visible, preloads nothing).
    fn wanted_names_for_pattern(&self, pattern: &str) -> Vec<String> {
        let reads: Vec<usize> = self
            .graph
            .ids()
            .filter(|&id| matches!(self.graph.get(id).map(|n| &n.kind), Some(NodeKind::Read { path, .. }) if seq::is_pattern(path) && self.resolve_path(path) == pattern))
            .collect();
        let shown = self.graph.viewed().map(|v| {
            let mut up: HashSet<usize> = HashSet::new();
            let mut stack = vec![v];
            while let Some(n) = stack.pop() {
                if up.insert(n) {
                    if let Some(nd) = self.graph.get(n) {
                        stack.extend(nd.inputs.iter().flatten().copied());
                    }
                }
            }
            up
        });
        let names: HashSet<String> = reads
            .iter()
            .flat_map(|&r| match &shown {
                Some(up) if up.contains(&r) => self.wanted_names_in(self.downstream(r).into_iter().filter(|n| up.contains(n))),
                _ => self.wanted_names_from(r),
            })
            .collect();
        let mut v: Vec<String> = names.into_iter().collect();
        v.sort();
        v
    }

    /// Layers the graph reads from the sources (rgba, Shuffle, Cryptomatte, DataMask).
    fn wanted_names(&self) -> HashSet<String> {
        self.wanted_names_in(self.graph.ids())
    }

    fn wanted_names_in(&self, ids: impl Iterator<Item = usize>) -> HashSet<String> {
        let mut names: HashSet<String> = [RGBA.to_string()].into_iter().collect();
        for id in ids {
            let node = self.graph.get(id);
            if let Some(n) = node.filter(|n| !n.mask_ch.layer.is_empty()) {
                names.insert(n.mask_ch.layer.clone());
            }
            match node.map(|n| &n.kind) {
                Some(NodeKind::Shuffle { layer }) if !layer.is_empty() => {
                    names.insert(layer.clone());
                }
                Some(NodeKind::Cryptomatte { layer, .. }) => {
                    for r in 0..3 {
                        names.insert(format!("{layer}{r:02}"));
                    }
                }
                Some(NodeKind::DataMask(dm)) => {
                    names.insert(dm.layer.clone());
                }
                Some(NodeKind::Texture(tp)) => {
                    for r in 0..3 {
                        names.insert(format!("{}{r:02}", tp.layer));
                    }
                    names.insert(tp.p_layer.clone());
                    for l in ["diffuse_direct", "diffuse_indirect", "diffuse_albedo", "emission"] {
                        names.insert(l.into());
                    }
                }
                Some(NodeKind::Decal(dp)) => {
                    for r in 0..3 {
                        names.insert(format!("{}{r:02}", dp.layer));
                    }
                    for l in [&dp.p_layer, &dp.n_layer] {
                        names.insert(l.clone());
                    }
                    for l in ["diffuse_direct", "diffuse_indirect", "diffuse_albedo", "emission"] {
                        names.insert(l.into());
                    }
                }
                Some(NodeKind::Caustics(cp)) => {
                    for g in 0..4 {
                        for b in 0..3 {
                            names.insert(caustics::band_layer(g, b));
                        }
                    }
                    names.insert(cp.p_layer.clone());
                    names.insert("diffuse_albedo".into());
                    names.insert("specular_albedo".into());
                }
                Some(NodeKind::Bokeh(bp)) => {
                    names.insert(bp.depth_layer.clone());
                }
                Some(NodeKind::ZMerge(zp)) => {
                    names.extend([zp.depth_a.clone(), zp.depth_b.clone()]);
                }
                Some(NodeKind::VectorBlur(vp)) => {
                    names.insert(vp.layer.clone());
                }
                Some(NodeKind::RampP(rp)) => {
                    names.insert(rp.layer.clone());
                }
                Some(NodeKind::Grid(gp)) if gp.source == 1 => {
                    names.insert(gp.layer.clone());
                }
                Some(NodeKind::Relight(rp)) => {
                    names.extend([rp.normal_layer.clone(), rp.position_layer.clone(), rp.albedo_layer.clone()]);
                }
                // (without a layer chosen: the image in float where the file has it)
                Some(NodeKind::STMap(sp)) => {
                    names.insert(if sp.layer.is_empty() { RGBA_F32.into() } else { sp.layer.clone() });
                }
                Some(NodeKind::Expression(ep)) => {
                    let read = node.and_then(|n| n.inputs.first().copied().flatten()).and_then(|i| self.expr_compile(ep, i).ok());
                    names.extend(read.map(|p| p.layers).unwrap_or_default());
                }
                _ => {}
            }
        }
        names
    }

    /// Folder of the open scene (relative paths of the scene are read from there).
    pub fn scene_dir(&self) -> Option<PathBuf> {
        Path::new(&self.scene_name).parent().filter(|d| !d.as_os_str().is_empty()).map(Path::to_path_buf)
    }

    /// Path `p` of the scene as this workstation opens it (`paths::resolve`: variables, share
    /// table, relative to the scene's folder).
    pub fn resolve_path(&self, p: &str) -> String {
        // a file per view (`%V`, `%v`): the current view's
        paths::resolve(&views::substitute(p, self.graph.current_view()), self.scene_dir().as_deref())
    }

    /// Range of a sequence pattern or clip (read once from the folder / the clip; a scene path,
    /// resolved first).
    pub fn seq_range(&mut self, pattern: &str) -> Option<(i32, i32)> {
        let pattern = &self.resolve_path(pattern);
        if let Some(r) = self.seq_ranges.get(pattern) {
            return *r;
        }
        // a format plugin's numbered files: the frames of the clip of the first one, numbered from
        // that file's number (the timeline shows the files' numbers, as for a sequence of pictures)
        let r = if let Some((file, first)) = self.plugin_series(pattern) {
            clip_summary(&file).ok().map(|i| (first, first + i.1 - 1))
        // video: frames 1..N
        } else if is_video_path(pattern) {
            clip_summary(pattern).ok().map(|i| (1, i.1))
        } else {
            let frames = seq::scan_frames(pattern);
            let r = frames.first().zip(frames.last()).map(|(a, b)| (*a, *b));
            self.seq_frames.insert(pattern.clone(), Arc::new(frames));
            r
        };
        self.seq_ranges.insert(pattern.to_string(), r);
        r
    }

    /// Frames present of a sequence pattern (resolved), read once from the folder.
    fn seq_present(&mut self, pattern: &str) -> Arc<Vec<i32>> {
        if let Some(f) = self.seq_frames.get(pattern) {
            return f.clone();
        }
        let f = Arc::new(seq::scan_frames(pattern));
        self.seq_frames.insert(pattern.to_string(), f.clone());
        f
    }

    /// The numbered series a file chosen for a Read stands for, when a format plugin reads it:
    /// a pattern of its files as it is, or one of its files when the clip that file opens has as
    /// many frames as the series has files (the plugin opens the whole series from any of them;
    /// a clip file whose name ends in a number, a .braw take, stays a clip of its own). The
    /// pattern is written as the path was (its folder and variables kept), with the chosen file's
    /// number. None: not a plugin's numbered files; an error: a pattern with no file.
    fn plugin_series_of_file(&mut self, written: &str) -> Option<anyhow::Result<(String, Option<i32>)>> {
        let resolved = self.resolve_path(written);
        if seq::is_pattern(written) {
            return pattern_clip_file(written, &resolved).map(|f| f.map(|_| (written.to_string(), None)));
        }
        let p = Path::new(&resolved);
        if !(plugin_extension(p) || addon_clip(p).is_some()) {
            return None;
        }
        let info = seq::detect(p)?;
        let files = self.seq_present(&info.pattern).len();
        let frames = clip_summary(&seq::frame_path(&info.pattern, info.first)).ok()?.1;
        if files < 2 || frames as usize != files {
            return None;
        }
        let name = info.pattern.rsplit('/').next().unwrap_or_default();
        let pattern = if paths::same(&resolved, written) {
            info.pattern.clone()
        } else {
            match written.rfind('/') {
                Some(k) => format!("{}/{name}", &written[..k]),
                None => name.to_string(),
            }
        };
        Some(Ok((pattern, Some(info.frame))))
    }

    /// A numbered pattern (resolved) of a format plugin's files: the file its clip opens from (the
    /// first one there is; the plugin opens the whole numbered series from it) and that file's
    /// number, which is the clip's frame 1. None for another path, or when no file matches.
    fn plugin_series(&mut self, pattern: &str) -> Option<(String, i32)> {
        let p = Path::new(pattern);
        if !seq::is_pattern(pattern) || !(plugin_extension(p) || addon_clip(p).is_some()) {
            return None;
        }
        let first = *self.seq_present(pattern).first()?;
        Some((seq::frame_path(pattern, first), first))
    }

    /// Frame range of the files of sequence or clip Read `id` (its first / last settings, else
    /// what the folder or the clip has), before its frame offset.
    pub fn read_range(&mut self, id: usize) -> Option<(i32, i32)> {
        let Some(NodeKind::Read { path, first, last, .. }) = self.graph.get(id).map(|n| n.kind.clone()) else { return None };
        if !is_timeline_read(&path) {
            return None;
        }
        let found = self.seq_range(&path);
        match (first.or(found.map(|r| r.0)), last.or(found.map(|r| r.1))) {
            (Some(a), Some(b)) => Some((a.min(b), a.max(b))),
            _ => None,
        }
    }

    /// What sequence or clip Read `id` shows at timeline frame `f` (see `ReadFrame`); None for
    /// another node, or a sequence with no frame at all.
    pub fn read_frame(&mut self, id: usize, f: i32) -> Option<ReadFrame> {
        let Some(NodeKind::Read { path, on_missing, before, after, frame_offset, .. }) = self.graph.get(id).map(|n| n.kind.clone()) else { return None };
        if !is_timeline_read(&path) {
            return None;
        }
        let pattern = self.resolve_path(&path);
        let video = is_video_path(&path);
        let Some((a, b)) = self.read_range(id) else {
            return Some(ReadFrame { pattern, video, want: None, missing: true, substitute: None, rule: on_missing });
        };
        // (in 64 bits: with an offset near the 32-bit limits the difference wrapped around, and a
        // frame far after the range was taken for one before it)
        let want = out_of_range_frame(f as i64 - frame_offset as i64, a, b, before, after);
        let (mut missing, mut substitute) = (false, None);
        if let (Some(w), false) = (want, video) {
            let present = self.seq_present(&pattern);
            if present.binary_search(&w).is_err() {
                missing = true;
                substitute = missing_frame_substitute(w, &present, on_missing);
            }
        }
        // a clip has its frames 1..N only: a first / last frame typed past them asks for frames it
        // lacks, missing as a sequence's are (the clip opened its first or last frame in their
        // place whatever the rule: black and error showed it, and a render never stopped there)
        if let (Some(w), true, Some((c0, c1))) = (want, video, self.seq_range(&path)) {
            if !(c0..=c1).contains(&w) {
                missing = true;
                substitute = matches!(on_missing, MissingFrame::Hold | MissingFrame::Nearest).then_some(w.clamp(c0, c1));
            }
        }
        // a format plugin's numbered files: the clip of the first one, at its own frame number
        let (pattern, want, substitute) = match self.plugin_series(&pattern) {
            Some((file, first)) => (file, want.map(|w| w - first + 1), substitute.map(|w| w - first + 1)),
            None => (pattern, want, substitute),
        };
        Some(ReadFrame { pattern, video, want, missing, substitute, rule: on_missing })
    }

    /// Range of the sequences and clips upstream of node `n` (None: it reads none), as seen
    /// at `n`: a TimeOffset on the way shifts the range of what it reads, a FrameRange sets it,
    /// a Retime stretches it by its speed.
    pub fn frame_range_of(&mut self, n: usize) -> Option<(i32, i32)> {
        let mut seen = HashSet::new();
        let mut stack = vec![(n, 0i32)];
        let mut reads = Vec::new();
        // FrameRange on the way: its own range replaces what it reads (shifted like a Read's)
        let mut set_ranges: Vec<(i32, i32)> = Vec::new();
        while let Some((i, shift)) = stack.pop() {
            if !seen.insert((i, shift)) {
                continue;
            }
            let Some(node) = self.graph.get(i) else { continue };
            if let NodeKind::Read { path, frame_offset, .. } = &node.kind {
                if is_timeline_read(path) {
                    // (shifts held at the 32-bit limits, here and below: wrapped around, a range
                    // past the last frame came back from the first, its first frame after its last)
                    reads.push((i, shift.saturating_add(*frame_offset)));
                }
            }
            if let NodeKind::FrameRange(rp) = &node.kind {
                if !node.disabled {
                    let (a, b) = rp.range();
                    set_ranges.push((a.saturating_add(shift), b.saturating_add(shift)));
                    continue;
                }
            }
            // Add-on Task with its own range: that range replaces what it reads, like a FrameRange
            // (its Auto range passes through: the scene's in / out or the input decide)
            if let NodeKind::Workflow(wp) = &node.kind {
                if let (false, workflow::Range::Custom { first, last }) = (node.disabled, wp.range) {
                    set_ranges.push((first.min(last).saturating_add(shift), first.max(last).saturating_add(shift)));
                    continue;
                }
            }
            // Retime (speed timing, its timing not animated): the frames its input's range is shown
            // on (half speed: twice as many), shifted like a Read's (a slowed plate rendered half its
            // frames, a faster one its last frame held over the rest)
            let animated = |k: &str| node.anim.get(&format!("/kind/Retime/{k}")).is_some_and(|c| !c.keys.is_empty() || c.has_expr());
            let retime = match &node.kind {
                NodeKind::Retime(rp) if !node.disabled && !["timing", "speed", "start"].iter().any(|k| animated(k)) => Some(((**rp).clone(), node.inputs.first().copied().flatten())),
                _ => None,
            };
            if let Some((rp, Some(j))) = retime {
                if let Some((a, b)) = self.frame_range_of(j).and_then(|r| rp.output_range(r)) {
                    set_ranges.push((a.saturating_add(shift), b.saturating_add(shift)));
                    continue;
                }
            }
            let Some(node) = self.graph.get(i) else { continue };
            // Switch (on or off): the range of the input it passes on, as its format and layers;
            // with its choice animated (keys or an expression), every input it may pass on
            if let NodeKind::Switch(sp) = &node.kind {
                if !node.anim.get("/kind/Switch/which").is_some_and(|c| !c.keys.is_empty() || c.has_expr()) {
                    stack.extend(node.inputs.get(sp.input()).copied().flatten().map(|j| (j, shift)));
                    continue;
                }
            }
            let shift = match node.kind {
                NodeKind::TimeOffset { offset } if !node.disabled => shift.saturating_add(offset),
                _ => shift,
            };
            stack.extend(node.inputs.iter().flatten().map(|&j| (j, shift)));
        }
        let mut out: Option<(i32, i32)> = None;
        for (a, b) in set_ranges {
            out = Some(out.map_or((a, b), |(x, y)| (x.min(a), y.max(b))));
        }
        for (id, d) in reads {
            if let Some((a, b)) = self.read_range(id) {
                let (a, b) = (a.saturating_add(d), b.saturating_add(d));
                out = Some(out.map_or((a, b), |(x, y)| (x.min(a), y.max(b))));
            }
        }
        out
    }

    /// Timeline range: union of the graph's sequences (None: no sequence), seen from the
    /// end nodes of the trees (so a TimeOffset shifts what it reads).
    pub fn frame_range(&mut self) -> Option<(i32, i32)> {
        let ids: Vec<usize> = self.graph.ids().collect();
        let fed: HashSet<usize> = ids.iter().filter_map(|&i| self.graph.get(i)).flat_map(|n| n.inputs.iter().flatten().copied()).collect();
        let mut out: Option<(i32, i32)> = None;
        for i in ids.into_iter().filter(|i| !fed.contains(i)) {
            if let Some((a, b)) = self.frame_range_of(i) {
                out = Some(out.map_or((a, b), |(x, y)| (x.min(a), y.max(b))));
            }
        }
        out
    }

    /// Opens frame `w` of sequence or clip Read frame `rf` (colour space `over`: setting 0 of the Read).
    fn open_read_frame(&mut self, rf: &ReadFrame, w: i32, over: Option<image_io::InputSpace>) -> anyhow::Result<usize> {
        let i = if rf.video {
            self.source_for_video(&rf.pattern, w, over)?
        } else {
            let p = rf.file(w);
            // an EXR cut short (a copy or a render stopped before its end) opens, its headers being
            // whole, and its pixels then read black: it is a frame that does not read, which the
            // Read's rule replaces as it does a damaged PNG or TIFF (it showed black whatever the rule)
            // (checked once: a frame opened before is not read again)
            let want = paths::key(&p);
            if p.to_ascii_lowercase().ends_with(".exr") && !self.sources.iter().any(|s| s.is_seq() && !s.is_missing() && paths::key(&s.name) == want) {
                if let Some(why) = adam_exr::cut_short(Path::new(&p)) {
                    anyhow::bail!(why);
                }
            }
            // image sequence: each frame in the Read's colour space (its own source per space)
            let space = over.filter(|_| image_io::is_image_path(Path::new(&p)));
            self.source_for_path_space(Path::new(&p), space)?
        };
        self.sources[i].set_seq(true);
        self.seq_tick += 1;
        self.seq_used.insert(i, self.seq_tick);
        Ok(i)
    }

    /// Black stand-in named after file `name` (one per name).
    fn stand_in(&mut self, name: &str) -> usize {
        self.stand_in_sized(name, (256, 256))
    }

    /// Black stand-in named after file `name`, of format `size` (one per name and format).
    fn stand_in_sized(&mut self, name: &str, (w, h): (u32, u32)) -> usize {
        if let Some(i) = self.sources.iter().position(|s| s.is_missing() && s.name == name && (s.width, s.height) == (w, h)) {
            return i;
        }
        let mut s = Source::missing(name);
        (s.width, s.height) = (w.max(1), h.max(1));
        self.sources.push(s);
        self.sources.len() - 1
    }

    /// The format of the files of sequence or clip Read `id`: that of the frame of its files
    /// nearest to the one asked (opened if needed, header only), the one asked left out (it is
    /// missing or does not read). None: no other frame opens.
    fn files_format(&mut self, id: usize, rf: &ReadFrame, over: Option<image_io::InputSpace>) -> Option<(u32, u32)> {
        let near = if rf.video {
            let (a, b) = self.seq_range(&rf.pattern)?;
            rf.want.unwrap_or(a).clamp(a, b)
        } else {
            let t = rf.want.map_or(i64::MIN, i64::from);
            *self.seq_present(&rf.pattern).iter().filter(|&&x| Some(x) != rf.want).min_by_key(|&&x| (x as i64).abs_diff(t))?
        };
        let i = self.open_read_frame(rf, near, over).ok()?;
        let develops = matches!(self.graph.get(id).map(|n| &n.kind), Some(NodeKind::Read { raw: Some(_), .. }));
        Some(read_size(&self.sources[i], develops))
    }

    /// Moves the timeline to frame `f`: each sequence or clip Read points to its frame (outside
    /// its range and for a missing frame: its rules, see `read_frame`). Old frames free their
    /// layers (they stay in the RAM cache). Missing files and frames are listed in
    /// `missing_reads`; those of Reads set to "error" in `frame_errors`.
    pub fn set_frame(&mut self, f: i32) {
        self.graph.frame = f;
        self.graph.apply_anim(f as f32);
        self.graph.apply_views();
        self.missing_reads.clear();
        self.frame_errors.clear();
        self.black_by_rule.clear();
        let reads: Vec<(usize, Option<image_io::InputSpace>)> = self
            .graph
            .ids()
            .filter_map(|id| {
                let n = self.graph.get(id)?;
                match &n.kind {
                    NodeKind::Read { path, .. } if is_timeline_read(path) => Some((id, image_io::InputSpace::from_code(n.params[0]))),
                    _ => None,
                }
            })
            .collect();
        self.prefetch_videos(f);
        for (id, over) in reads {
            let Some(rf) = self.read_frame(id, f) else { continue };
            let mut shown = None;
            let mut missing = None;
            match rf.want {
                // outside its range, black
                None if !rf.missing => {
                    self.black_by_rule.insert(id);
                }
                None => missing = Some(no_frame_reason(&rf)),
                // (a clip frame past the clip's own: not opened, the clip would give its last)
                Some(w) => match if rf.video && rf.missing { Err(anyhow::anyhow!("not in the clip")) } else { self.open_read_frame(&rf, w, over) } {
                    Ok(i) => shown = Some(i),
                    Err(e) => {
                        missing = Some(if rf.missing { format!("{}: frame {w} missing", rf.file(w)) } else { format!("{}: {e}", rf.file(w)) });
                        // the rule's frame instead (a listed file that cannot be read: the others;
                        // a clip frame past the clip's: its first or last)
                        let sub = if rf.video { rf.substitute } else { missing_frame_substitute(w, &self.seq_present(&rf.pattern), rf.rule) };
                        shown = sub.and_then(|s| self.open_read_frame(&rf, s, over).ok());
                        // a substitute that does not read either (two damaged frames in a row): the
                        // rule's next one (a few at most: every try opens a file); it showed black
                        if let (None, Some(first), false) = (shown, sub, rf.video) {
                            let mut left: Vec<i32> = self.seq_present(&rf.pattern).iter().copied().filter(|&x| x != first).collect();
                            for _ in 0..MISSING_TRIES {
                                let Some(s) = missing_frame_substitute(w, &left, rf.rule) else { break };
                                if let Ok(i) = self.open_read_frame(&rf, s, over) {
                                    shown = Some(i);
                                    break;
                                }
                                left.retain(|&x| x != s);
                            }
                        }
                        // a clip frame that does not decode: the frame shown stays (hold)
                        if shown.is_none() && rf.video && matches!(rf.rule, MissingFrame::Hold | MissingFrame::Nearest) {
                            shown = self.graph.get(id).and_then(|n| match n.kind {
                                NodeKind::Read { source, .. } => Some(source),
                                _ => None,
                            });
                        }
                    }
                },
            }
            // for the farm render (`missing_inputs`): whatever the rule shows instead, the frame
            // asked for was not there
            self.note_missing_frame(id, &rf.file(rf.want.unwrap_or(f)), missing.is_some());
            if let Some(m) = missing {
                if rf.rule == MissingFrame::Error {
                    self.frame_errors.push((id, m.clone()));
                }
                self.missing_reads.insert(id, m);
            }
            let i = match shown {
                Some(i) => i,
                // black (outside its range by its rule, a missing frame shown black): in the format
                // of its files (a stand-in of 256 x 256 changed the render's format there, and a node
                // asking for that frame from another one, a TimeOffset, found no tile past 256 pixels)
                None => {
                    let size = self.files_format(id, &rf, over).unwrap_or((256, 256));
                    self.stand_in_sized(&rf.file(rf.want.unwrap_or(f)), size)
                }
            };
            if let Some(NodeKind::Read { source, .. }) = self.graph.get_mut(id).map(|n| &mut n.kind) {
                *source = i;
            }
        }
        // still images of a file per view (`%V`) or of a multi-view file: the current view's
        self.point_reads_to_view();
        // still images whose file is missing
        for id in self.graph.ids().collect::<Vec<_>>() {
            let Some(NodeKind::Read { source, path, on_missing, .. }) = self.graph.get(id).map(|n| &n.kind) else { continue };
            if path.is_empty() || is_timeline_read(path) || !self.sources.get(*source).is_some_and(|s| s.is_missing()) {
                continue;
            }
            let m = format!("{}: file missing", self.sources[*source].name);
            if *on_missing == MissingFrame::Error {
                self.frame_errors.push((id, m.clone()));
            }
            self.missing_reads.insert(id, m);
        }
        // at most 8 sequence frames keep their layers attached
        if self.seq_used.len() > 8 {
            let mut v: Vec<(usize, u64)> = self.seq_used.iter().map(|(k, t)| (*k, *t)).collect();
            v.sort_by_key(|x| std::cmp::Reverse(x.1));
            for (i, _) in v.into_iter().skip(8) {
                self.sources[i].unload();
                self.seq_used.remove(&i);
            }
        }
    }

    /// Shows view `view` (one of the scene's; a scene without views ignores it): the Reads point
    /// to its files, the split settings and JoinViews take its values. As `set_frame`, the
    /// caller rehashes the graph before evaluating.
    pub fn set_view(&mut self, view: &str) {
        if self.graph.views.is_empty() || self.graph.view == view {
            return;
        }
        self.graph.view = view.to_string();
        let f = self.graph.frame;
        self.set_frame(f);
    }

    /// Still-image Reads whose file depends on the view (a `%V` path, a multi-view EXR) pointed to
    /// the current view's; a file missing for this view: a black stand-in, noted missing by
    /// `set_frame`.
    fn point_reads_to_view(&mut self) {
        if self.graph.views.is_empty() {
            return;
        }
        for id in self.graph.ids().collect::<Vec<_>>() {
            let Some(n) = self.graph.get(id) else { continue };
            let NodeKind::Read { source, path, psd_layers, .. } = &n.kind else { continue };
            if path.is_empty() || is_timeline_read(path) || raw::is_raw_path(Path::new(path)) {
                continue;
            }
            let multi = self.sources.get(*source).is_some_and(|s| !s.views.is_empty());
            if !views::has_view_token(path) && !multi {
                continue;
            }
            let (path, vis) = (path.clone(), psd_layers.clone());
            let over = image_io::InputSpace::from_code(n.params[0]).filter(|_| image_io::is_image_path(Path::new(&path)));
            let i = match self.source_for_path_layers(Path::new(&path), over, &vis) {
                Ok(i) => i,
                Err(_) => {
                    let name = self.resolve_path(&path);
                    self.stand_in(&name)
                }
            };
            if let Some(NodeKind::Read { source, .. }) = self.graph.get_mut(id).map(|n| &mut n.kind) {
                *source = i;
            }
        }
    }

    /// Tiles of node `n` in view `view` (graph set to it, evaluated, set back), as `eval_at` does
    /// for another frame.
    pub(crate) fn eval_in_view(&mut self, n: usize, layer: &str, level: u32, tiles: &[TileCoord], view: &str) -> Vec<TileRef> {
        let before = self.graph.view.clone();
        if views::view_index(&self.graph.views, view).is_none() || self.graph.current_view().eq_ignore_ascii_case(view) {
            return self.eval(n, layer, level, tiles);
        }
        self.set_view(view);
        self.graph.rehash(&self.sources);
        let r = self.eval(n, layer, level, tiles);
        self.set_view(&before);
        self.graph.rehash(&self.sources);
        r
    }

    /// Tiles of node `n` in view `view` for the window (the other eye of a side-by-side or
    /// anaglyph display), the current view left as it is.
    pub fn eval_view(&mut self, n: usize, layer: &str, level: u32, tiles: &[TileCoord], view: &str) -> Vec<TileRef> {
        self.eval_in_view(n, layer, level, tiles, view)
    }

    /// Read-ahead decoding of the clips around frame `f`, at the playback level: the frames that
    /// follow (`fill_all`: the whole clip, cache filling while paused). A new request
    /// replaces the previous one: setting `fill_all` back to false stops the filling.
    pub fn prefetch_videos(&mut self, f: i32) {
        let videos: Vec<(usize, Option<image_io::InputSpace>)> = self
            .graph
            .ids()
            .filter_map(|id| {
                let n = self.graph.get(id)?;
                match &n.kind {
                    NodeKind::Read { path, .. } if is_video_path(path) => Some((id, image_io::InputSpace::from_code(n.params[0]))),
                    _ => None,
                }
            })
            .collect();
        for (id, over) in videos {
            let Some((a, b)) = self.read_range(id) else { continue };
            let Some(rf) = self.read_frame(id, f) else { continue };
            // (a format plugin's numbered files: the range in frames of their clip, as `rf`'s)
            let read_path = match self.graph.get(id).map(|n| &n.kind) {
                Some(NodeKind::Read { path, .. }) => self.resolve_path(path),
                _ => continue,
            };
            let (a, b) = match self.plugin_series(&read_path) {
                Some((_, first)) => (a - first + 1, b - first + 1),
                None => (a, b),
            };
            let Some(fc) = rf.shown() else { continue };
            let path = &rf.pattern;
            // FFmpeg video (level 0 or 1) and format plugins' clips (levels 1 to 3, reduced decoding)
            let kit = is_kit(Path::new(path));
            let dir = video_prefetch::direction(path, fc);
            let (space, level) = if kit {
                (image_io::InputSpace::AcesCg, if self.raw_full { 0 } else { self.view_level.clamp(1, 3) })
            } else {
                (over.unwrap_or(image_io::InputSpace::Rec709Video), self.view_level.min(1))
            };
            let full = clip_summary(path).map(|i| (i.3, i.4)).unwrap_or((0, 0));
            let path = path.clone();
            let mut frames = self.video_frames_in_out(id, f, dir);
            let rest = if self.fill_all { video_prefetch::frames_all(fc, dir, (a, b)) } else { video_prefetch::frames_ahead(fc, dir, (a, b)) };
            // with an In / Out range, only its frames are prepared (paused too): the cache
            // goes to what is played, not to the rest of the clip
            if frames.is_empty() {
                frames = rest;
            }
            seq::ram_keep_video(&path, self.video_in_out_clip_range(id));
            let at_once = if kit { reads_at_once(Path::new(&path)) } else { 0 };
            video_prefetch::request(video_prefetch::Plan { path, frames, space, level, raw: kit, full, at_once, fill: self.fill_all });
        }
    }

    /// Frame `f` of the graph's movies (FFmpeg) asked at full size, in the background: the read-ahead
    /// prepares them at half resolution only, which is all the viewer could show of a paused movie. (A
    /// format plugin's clip asks for its own in `frame_is_ready_at`.)
    pub fn prefetch_full_videos(&mut self, f: i32) {
        let videos: Vec<(usize, image_io::InputSpace)> = self
            .graph
            .ids()
            .filter_map(|id| {
                let n = self.graph.get(id)?;
                match &n.kind {
                    NodeKind::Read { path, .. } if is_video_path(path) => Some((id, image_io::InputSpace::from_code(n.params[0]).unwrap_or(image_io::InputSpace::Rec709Video))),
                    _ => None,
                }
            })
            .collect();
        for (id, space) in videos {
            let Some(rf) = self.read_frame(id, f) else { continue };
            let Some(fc) = rf.shown() else { continue };
            if is_kit(Path::new(&rf.pattern)) || video_prefetch::ready(&rf.pattern, fc, space, 0) || video_prefetch::failed(&rf.pattern, fc).is_some() {
                continue;
            }
            video_prefetch::request(video_prefetch::Plan { path: rf.pattern, frames: vec![fc], space, level: 0, raw: false, full: (0, 0), at_once: 0, fill: false });
        }
    }

    /// The clip frames of video Read `id` that playback shows next from timeline frame `f` when
    /// it loops in the In / Out range: past the Out it starts again at the In, so the read-ahead
    /// prepares the In's frames instead of those after the Out (playback stopped at the Out,
    /// waiting for an In frame nobody decoded). Empty when no range is set or `f` is outside it.
    /// The clip frames of video Read `id` that the In / Out range shows (first to last, in the
    /// clip's own numbers: a clip placed later in the timeline has other numbers); None
    /// without a range.
    fn video_in_out_clip_range(&mut self, id: usize) -> Option<(i32, i32)> {
        let (ia, ib) = self.graph.in_out?;
        let a = self.read_frame(id, ia).and_then(|r| r.shown());
        let b = self.read_frame(id, ib).and_then(|r| r.shown());
        match (a, b) {
            (Some(a), Some(b)) => Some((a.min(b), a.max(b))),
            (Some(c), None) | (None, Some(c)) => Some((c, c)),
            // the clip shows nothing at either end: its frames inside the range
            (None, None) => {
                let v = in_out_clip_frames(ia, (ia, ib), 1, ib - ia + 1, |tf| self.read_frame(id, tf).and_then(|r| r.shown()));
                Some((*v.iter().min()?, *v.iter().max()?))
            }
        }
    }

    fn video_frames_in_out(&mut self, id: usize, f: i32, dir: i32) -> Vec<i32> {
        let Some((ia, ib)) = self.graph.in_out.filter(|&(ia, ib)| ia <= f && f <= ib) else { return Vec::new() };
        let n = if self.fill_all { ib - ia + 1 } else { video_prefetch::AHEAD };
        in_out_clip_frames(f, (ia, ib), dir, n, |tf| self.read_frame(id, tf).and_then(|r| r.shown()))
    }

    /// Nodes whose result depends on a sequence Read (upstream, all inputs included).
    pub fn seq_dependent(&self) -> HashSet<usize> {
        fn visit(g: &Graph, n: usize, memo: &mut HashMap<usize, bool>) -> bool {
            if let Some(&v) = memo.get(&n) {
                return v;
            }
            memo.insert(n, false); // cycles
            let Some(node) = g.get(n) else { return false };
            let mut v = matches!(&node.kind, NodeKind::Read { path, .. } if is_timeline_read(path));
            for i in node.inputs.iter().flatten() {
                v |= visit(g, *i, memo);
            }
            memo.insert(n, v);
            v
        }
        let mut memo = HashMap::new();
        self.graph.ids().filter(|&n| visit(&self.graph, n, &mut memo)).collect()
    }

    /// Forgets what is known of a sequence's frames (its range, its file list, the frames
    /// checked): the next look at it reads the folder again. For a pattern whose frames have
    /// just been written or rewritten (Reload, Read back after a new render).
    pub fn forget_sequence(&mut self, pattern: &str) {
        let pattern = self.resolve_path(pattern);
        self.seq_ranges.remove(&pattern);
        self.seq_frames.remove(&pattern);
        seq::forget(&pattern);
    }

    /// Reloads a Read (Reload): its frame range is re-read and each frame
    /// already opened is rechecked against its file; a re-rendered frame (size or date
    /// changed) is reopened, its local copy and caches rebuilt. Returns the number of changed frames.
    pub fn reload_read(&mut self, id: usize) -> usize {
        let Some(NodeKind::Read { path, .. }) = self.graph.get(id).map(|n| n.kind.clone()) else { return 0 };
        let path = self.resolve_path(&path);
        let pattern = if seq::is_pattern(&path) {
            path.clone()
        } else {
            match self.graph.get(id).map(|n| &n.kind) {
                Some(NodeKind::Read { source, .. }) => self.sources.get(*source).filter(|s| !s.is_missing()).map(|s| s.name.clone()).unwrap_or(path.clone()),
                _ => path.clone(),
            }
        };
        self.forget_sequence(&pattern);
        let mut changed = 0;
        for i in 0..self.sources.len() {
            let name = self.sources[i].name.clone();
            if !seq::matches_pattern(&pattern, &name) || self.sources[i].is_missing() {
                continue;
            }
            let view = self.sources[i].view.clone().unwrap_or_default();
            if let Ok(fresh) = Source::open_exr_view(Path::new(&name), DiskCache::from_env(), &view) {
                if fresh.file_stamp != self.sources[i].file_stamp {
                    fresh.set_seq(self.sources[i].is_seq());
                    self.sources.replace(i, fresh);
                    changed += 1;
                }
            }
        }
        self.caus_meta.clear();
        // the cameras read in the files' headers, which a new render may have moved
        self.cameras.clear();
        self.render_seen.clear();
        // (the frames other frames show through a FrameHold, TimeOffset…: their hash follows)
        if changed > 0 {
            self.frames_reloaded += 1;
            self.graph.frames_reloaded = self.frames_reloaded;
        }
        let f = self.graph.frame;
        self.set_frame(f);
        changed
    }

    /// Has the file read by this Read (the current frame of a sequence) changed on disk
    /// since it was opened, or has the sequence gained / lost frames?
    pub fn read_changed_on_disk(&mut self, id: usize) -> bool {
        self.read_disk_probe(id).is_some_and(|p| p.changed())
    }

    /// What `read_changed_on_disk` looks at for Read `id`, taken out of the engine: the disk can
    /// then be asked on another thread (a share that answers slowly never holds the window). None
    /// for a node that is not a Read.
    pub fn read_disk_probe(&self, id: usize) -> Option<ReadDiskProbe> {
        let Some(NodeKind::Read { source, path, .. }) = self.graph.get(id).map(|n| &n.kind) else { return None };
        let seq = if seq::is_pattern(path) {
            let path = self.resolve_path(path);
            self.seq_ranges.get(&path).copied().flatten().map(|range| (path, range))
        } else {
            None
        };
        let source = self.sources.get(*source).filter(|s| !s.is_missing()).cloned();
        Some(ReadDiskProbe { seq, source })
    }

    /// Is frame `f` of all the graph's sequences already copied locally?
    pub fn frame_is_local(&mut self, f: i32) -> bool {
        let reads = self.seq_reads();
        !reads.is_empty()
            && reads.iter().all(|&id| match self.read_frame(id, f) {
                Some(rf) => rf.shown().is_none_or(|s| seq::is_local(&rf.file(s))),
                None => false,
            })
    }

    /// Image sequence Reads of the graph (not the clips).
    fn seq_reads(&self) -> Vec<usize> {
        self.graph.ids().filter(|&id| matches!(self.graph.get(id).map(|n| &n.kind), Some(NodeKind::Read { path, .. }) if seq::is_pattern(path) && !is_video_path(path))).collect()
    }

    /// Is frame `f` of all the graph's sequences already decoded in RAM?
    pub fn frame_is_ready(&mut self, f: i32) -> bool {
        let level = self.view_level;
        self.frame_is_ready_at(f, level)
    }

    /// Same at level `level` (0: full resolution, 1: proxies).
    pub fn frame_is_ready_at(&mut self, f: i32, level: u32) -> bool {
        let reads = self.seq_reads();
        // videos: ready when the frame is in the RAM cache (read-ahead decoding); a format
        // plugin's clip at full resolution: requested in the background, the UI never waits
        let videos: Vec<(usize, image_io::InputSpace)> = self
            .graph
            .ids()
            .filter_map(|id| {
                let n = self.graph.get(id)?;
                match &n.kind {
                    NodeKind::Read { path, .. } if is_video_path(path) => Some((id, image_io::InputSpace::from_code(n.params[0]).unwrap_or(image_io::InputSpace::Rec709Video))),
                    _ => None,
                }
            })
            .collect();
        for (id, space) in &videos {
            let Some(rf) = self.read_frame(*id, f) else { continue };
            let Some(fc) = rf.shown() else { continue };
            let path = &rf.pattern;
            let p = Path::new(path);
            let kit = is_kit(p);
            let (space, lv) = if kit { (image_io::InputSpace::AcesCg, if level == 0 || self.raw_full { 0 } else { level.min(3) }) } else { (*space, level.min(1)) };
            // a frame that cannot be decoded is ready: it is shown black with its reason, as an unreadable
            // image is (waiting for it, playback stood still on the frame before and nothing said why)
            if !video_prefetch::ready(path, fc, space, lv) && video_prefetch::failed(path, fc).is_none() {
                // (playback at full resolution: the read-ahead already asks for it, a single-frame
                // request would replace the frames that follow)
                if kit && lv == 0 && !self.raw_full {
                    let full = self.sources.iter().find(|s| matches!(&s.kind, SourceKind::Video { path: q, .. } if q.to_string_lossy() == *path)).map(|s| (s.width, s.height)).unwrap_or((0, 0));
                    let at_once = reads_at_once(Path::new(path));
                    video_prefetch::request(video_prefetch::Plan { path: path.clone(), frames: vec![fc], space, level: 0, raw: true, full, at_once, fill: false });
                }
                return false;
            }
        }
        if reads.is_empty() {
            return !videos.is_empty();
        }
        reads.iter().all(|&id| match self.read_frame(id, f) {
            // a frame shown black is ready
            Some(rf) => rf.shown().is_none_or(|s| seq::is_ready(&rf.file(s), level, &self.wanted_names_for_pattern(&rf.pattern))),
            None => false,
        })
    }

    /// Preloading: for each requested frame, the sequence files and the layers
    /// the graph reads from them (to be decoded by a background thread into the RAM cache).
    pub fn prefetch_plan(&mut self, frames: &[i32]) -> Vec<(String, Vec<String>)> {
        let reads = self.seq_reads();
        // each sequence: only the layers of its own branch
        let mut names: HashMap<String, Vec<String>> = HashMap::new();
        let mut out = Vec::new();
        for &f in frames {
            for &id in &reads {
                let Some(rf) = self.read_frame(id, f) else { continue };
                let Some(s) = rf.shown() else { continue };
                if !names.contains_key(&rf.pattern) {
                    names.insert(rf.pattern.clone(), self.wanted_names_for_pattern(&rf.pattern));
                }
                out.push((rf.file(s), names[&rf.pattern].clone()));
            }
        }
        out
    }

    /// Level `level` (≥ 1) of a layer from the CPU pyramid, built on first need
    /// from level 0 (or the proxy of a sequence frame): only the useful resolution is
    /// sent to the GPU, instead of reducing on the GPU from full resolution.
    fn pyramid_level(&self, source: usize, li: usize, level: u32) -> Option<Arc<TiledData>> {
        let src = &self.sources[source];
        if level == 0 || li >= src.pyr.len() || level >= level_count(src.width, src.height) {
            return None;
        }
        // a format plugin's clip: read directly at ½, ¼, ⅛ where it can be (much faster than full resolution)
        if let SourceKind::Video { path, frame, .. } = &src.kind {
            if is_kit(path) && li == 0 {
                let lv = level.min(3);
                let p = path.to_string_lossy().to_string();
                let k = video_prefetch::key(&p, *frame, image_io::InputSpace::AcesCg, lv);
                let base = match seq::ram_get(&k) {
                    Some(d) => d,
                    None => match kit_level_tiles(path, *frame, lv, (src.width, src.height)) {
                        Ok(t) => {
                            let d = Arc::new(t);
                            seq::ram_put(k, d.clone(), &p, lv);
                            d
                        }
                        Err(e) => {
                            src.warn(format!("{e}"));
                            return None;
                        }
                    },
                };
                let mut d = base;
                let (mut w, mut h) = level_size(src.width, src.height, lv);
                for _ in lv..level {
                    let n = Arc::new(d.half_res(w, h));
                    (w, h) = level_size(w, h, 1);
                    d = n;
                }
                return Some(d);
            }
        }
        // sequence frame at half resolution: the proxy as is, no computation
        if src.is_seq() && level == 1 {
            return self.ensure_proxy(source, li);
        }
        // sequence frame: level already prepared by the background threads?
        if src.is_seq() {
            if let Some(d) = src.pyr_key(li, level).and_then(|k| seq::ram_get(&k)) {
                return Some(d);
            }
        }
        let mut levels = src.pyr[li].lock().ok()?;
        if levels.is_empty() {
            if src.is_seq() {
                levels.push(self.ensure_proxy(source, li)?);
            } else {
                self.ensure_layer(source, li);
                let base = src.layer(li);
                levels.push(Arc::new(base.half_res(src.width, src.height)));
            }
        }
        src.extend_pyramid(&mut levels, level);
        levels.get(level as usize - 1).cloned()
    }

    /// Startup: pre-decodes the layers the graph reads from source `i` (still
    /// images; sequences have their proxies prepared in the background).
    /// Layers of a still source that the graph reads (the ones `preload_source` decodes).
    pub fn preload_layers(&self, i: usize) -> Vec<usize> {
        match self.sources.get(i) {
            // (nothing to load for a missing frame: its tiles are filled, its layer never counts as
            // loaded, and the window would show its loading card each time another node is viewed)
            Some(src) if !src.is_seq() && !src.is_missing() => self.wanted_layers(i),
            _ => Vec::new(),
        }
    }

    pub fn preload_source(&self, i: usize) {
        if let Some(src) = self.sources.get(i) {
            src.load_layers(&self.preload_layers(i));
        }
    }

    /// Proxy of the requested layer and, in the same pass, those the graph uses.
    fn ensure_proxy(&self, source: usize, li: usize) -> Option<Arc<TiledData>> {
        let src = &self.sources[source];
        if let Some(d) = src.proxy(li) {
            return Some(d);
        }
        let want = self.layers_to_load(source, li, true);
        src.load_proxies(&want);
        src.proxy(li)
    }

    /// Layers decoded together with `li` (one pass over the file): those the graph uses, or
    /// `li` alone when they would not fit in the RAM left (`ram_headroom`), e.g. dozens of
    /// layers of 10K EXRs.
    fn layers_to_load(&self, source: usize, li: usize, proxy: bool) -> Vec<usize> {
        let src = &self.sources[source];
        let trimmed = self.trimmed.contains(&source);
        let mut want = if trimmed { Vec::new() } else { self.wanted_layers(source) };
        // a layer outside the displayed tree (a thumbnail, another branch: Alt+A's normals,
        // depth…): with it, what the whole graph reads of the file, in the same pass; else
        // each came on its own request, a pass over a multi-part EXR each (1 s), the
        // interface frozen meanwhile
        if !trimmed && !want.contains(&li) {
            want = self.wanted_layers_scoped(source, false);
        }
        if !want.contains(&li) {
            want.push(li);
        }
        if want.len() > 1 {
            if let Some(room) = self.ram_headroom.and_then(|f| f()) {
                let px = src.width as u64 * src.height as u64 / if proxy { 4 } else { 1 };
                let need: u64 = want
                    .iter()
                    .filter(|&&l| if proxy { src.proxy(l).is_none() } else { !src.is_loaded(l) })
                    .filter_map(|&l| src.layers.get(l))
                    .map(|l| px * if l.float { 16 } else { 8 })
                    .sum();
                if need > room {
                    return vec![li];
                }
            }
        }
        want
    }

    /// Loads the requested layer and, in the same pass, those the graph uses.
    fn ensure_layer(&self, source: usize, li: usize) {
        let src = &self.sources[source];
        if src.is_loaded(li) {
            return;
        }
        let want = self.layers_to_load(source, li, false);
        src.load_layers(&want);
    }

    /// File chosen for a Read: a frame of a sequence gives the whole sequence
    /// (`####` pattern, the timeline fits its range); otherwise the single image.
    /// Returns the source index and the path to keep in the Read.
    pub fn read_file(&mut self, path: &Path) -> anyhow::Result<(usize, String)> {
        // a RAW photo is always a still image (a camera body's numbered names do not make
        // a sequence)
        if raw::is_raw_path(path) {
            return Ok((self.source_for_path(path)?, path.to_string_lossy().replace('\\', "/")));
        }
        // a numbered pattern of a format plugin's files, or one of those files when the clip it
        // opens is their whole series: the Read keeps the pattern, the timeline shows the files'
        // numbers (the clip of the first file is read, at its own frames)
        let written = path.to_string_lossy().replace('\\', "/");
        if let Some(series) = self.plugin_series_of_file(&written) {
            let (pattern, at) = series?;
            let resolved = self.resolve_path(&pattern);
            let Some((file, first)) = self.plugin_series(&resolved) else { anyhow::bail!("{pattern}: sequence not found") };
            // (the clip's own error when it does not open: no add-on reads it, a damaged file)
            let frames = clip_summary(&file)?.1;
            let (a, b) = (first, first + frames - 1);
            self.seq_ranges.insert(resolved, Some((a, b)));
            self.graph.frame = at.unwrap_or(self.graph.frame).clamp(a, b);
            let i = self.source_for_video(&file, self.graph.frame - first + 1, None)?;
            self.sources[i].set_seq(true);
            return Ok((i, pattern));
        }
        // a video is read as a sequence: the timeline fits its frames 1..N
        if is_video_path(&path.to_string_lossy()) {
            let p = path.to_string_lossy().replace('\\', "/");
            let i = self.source_for_path(Path::new(&p))?;
            self.sources[i].set_seq(true);
            return Ok((i, p));
        }
        // a pattern itself (`####`, `%04d`, `$F4`, `@@@@`): kept as written, from its first frame
        let p = path.to_string_lossy().replace('\\', "/");
        if seq::is_pattern(&p) {
            let Some((a, b)) = self.seq_range(&p) else { anyhow::bail!("{p}: sequence not found") };
            self.graph.frame = self.graph.frame.clamp(a, b);
            let file = seq::frame_path(&self.resolve_path(&p), self.graph.frame);
            let i = self.source_for_path(Path::new(&file))?;
            self.sources[i].set_seq(true);
            return Ok((i, p));
        }
        // one frame of a sequence (looked for where the path opens here); a path written with
        // variables or relative keeps its folder as written
        let resolved = self.resolve_path(&p);
        if let Some(info) = seq::detect(Path::new(&resolved)) {
            self.seq_ranges.insert(info.pattern.clone(), Some((info.first, info.last)));
            // go to the chosen frame (dragged, opened), not to the first one
            self.graph.frame = info.frame;
            let f = self.graph.frame;
            let i = self.source_for_path(Path::new(&seq::frame_path(&info.pattern, f)))?;
            self.sources[i].set_seq(true);
            let keep = if paths::same(&resolved, &p) {
                info.pattern
            } else {
                let name = info.pattern.rsplit('/').next().unwrap_or_default();
                match p.rfind('/') {
                    Some(k) => format!("{}/{name}", &p[..k]),
                    None => name.to_string(),
                }
            };
            return Ok((i, keep));
        }
        Ok((self.source_for_path(path)?, path.to_string_lossy().to_string()))
    }

    /// Opens a file as a sequence (if the folder contains one) or as a still image.
    pub fn read_file_as(&mut self, path: &Path, sequence: bool) -> anyhow::Result<(usize, String)> {
        if sequence {
            return self.read_file(path);
        }
        let i = self.source_for_path(path)?;
        self.sources[i].set_seq(false);
        Ok((i, path.to_string_lossy().replace('\\', "/")))
    }

    /// Read `id` as a still image or as a sequence ("Sequence" checkbox): still = the current
    /// frame alone; sequence = the numbered series found around the file. Returns the new path.
    pub fn set_read_sequence(&mut self, id: usize, on: bool) -> anyhow::Result<String> {
        let Some(NodeKind::Read { source, path, .. }) = self.graph.get(id).map(|n| n.kind.clone()) else { anyhow::bail!("not a Read") };
        let file = if seq::is_pattern(&path) {
            let f = match self.seq_range(&path) {
                Some((a, b)) => self.graph.frame.clamp(a, b),
                None => self.graph.frame,
            };
            seq::frame_path(&self.resolve_path(&path), f)
        } else {
            self.sources.get(source).filter(|s| !s.is_missing()).map(|s| s.name.clone()).unwrap_or_else(|| self.resolve_path(&path))
        };
        let (src, keep) = if on {
            if seq::detect(Path::new(&file)).is_none() {
                anyhow::bail!("no numbered sequence around {file}");
            }
            self.read_file(Path::new(&file))?
        } else {
            let i = self.source_for_path(Path::new(&file))?;
            self.sources[i].set_seq(false);
            (i, file.clone())
        };
        if let Some(NodeKind::Read { source, path, .. }) = self.graph.get_mut(id).map(|n| &mut n.kind) {
            *source = src;
            *path = keep.clone();
        }
        Ok(keep)
    }

    /// Source index for this file (a scene path: resolved first, see `resolve_path`); opens it
    /// (headers only) if needed. A black stand-in of a missing file is never returned: the file
    /// is looked for again.
    pub fn source_for_path(&mut self, path: &Path) -> anyhow::Result<usize> {
        self.source_for_path_space(path, None)
    }

    /// `source_for_path`, a PNG / JPEG / TIFF opened directly in colour space `over` (forced by
    /// its Read): decoded once, on first need, instead of once at opening and once more for
    /// the forced space.
    pub fn source_for_path_space(&mut self, path: &Path, over: Option<image_io::InputSpace>) -> anyhow::Result<usize> {
        self.source_for_path_layers(path, over, &psd::PsdView::default())
    }

    /// `source_for_path_space` with a PSD's layers shown or hidden (`vis`, see
    /// `Source::open_image_layers`): one source per choice, as per colour space.
    pub fn source_for_path_layers(&mut self, path: &Path, over: Option<image_io::InputSpace>, vis: &psd::PsdView) -> anyhow::Result<usize> {
        let resolved = self.resolve_path(&path.to_string_lossy());
        // a RAW file: demosaiced as a new Read develops it (`settle_raw_read` points the Read
        // elsewhere when it asks for something else)
        if raw::is_raw_path(Path::new(&resolved)) {
            return self.raw_source_now(&resolved, Some(raw_gear::GearOptions::default()));
        }
        let path = Path::new(&resolved);
        let want = paths::key(&resolved);
        // an image is one source per colour space: two Reads of the same file in two spaces
        // never share (or rewrite) one decoding
        let same_space = |s: &Source| match s.image_space {
            Some((used, detected)) => used == over.unwrap_or(detected),
            None => true,
        };
        let same_layers = |s: &Source| match &s.kind {
            SourceKind::Image { vis: v, .. } => v == vis,
            _ => vis.is_empty(),
        };
        // a multi-view EXR: one source per view, the current view's
        let view_now = self.graph.current_view().to_string();
        let same_view = |s: &Source| s.views.is_empty() || s.view.as_deref() == views::pick_view(&s.views, &view_now);
        // a still image saved again since it was opened (a new render or export under the same
        // name) is opened again for the Read asking now: reusing the source showed the old
        // picture in a new Read (#74, #75); the Reads already on it keep theirs until Reload
        if let Some(i) = self
            .sources
            .iter()
            .position(|s| !s.is_missing() && paths::key(&s.name) == want && same_space(s) && same_layers(s) && same_view(s) && (s.is_seq() || s.file_unchanged()))
        {
            return Ok(i);
        }
        if is_video_path(&path.to_string_lossy()) {
            let p = path.to_string_lossy().replace('\\', "/");
            let f = match self.seq_range(&p) {
                Some((a, b)) => self.graph.frame.clamp(a, b),
                None => 1,
            };
            return self.source_for_video(&p, f, None);
        }
        let s = if raw::is_raw_path(path) {
            Source::open_raw(path)?
        } else if image_io::is_image_path(path) {
            Source::open_image_layers(path, over, vis)?
        } else {
            Source::open_exr_view(path, DiskCache::from_env(), &view_now).map_err(|e| not_a_read_format(path).unwrap_or(e))?
        };
        self.sources.push(s);
        Ok(self.sources.len() - 1)
    }

    /// Source of frame `frame` of video `path` (opened if needed, header only).
    pub fn source_for_video(&mut self, path: &str, frame: i32, over: Option<image_io::InputSpace>) -> anyhow::Result<usize> {
        let path = &self.resolve_path(path);
        let name = video_frame_name(path, frame);
        let want = if is_kit(Path::new(path)) { image_io::InputSpace::AcesCg } else { over.unwrap_or(image_io::InputSpace::Rec709Video) };
        if let Some(i) = self.sources.iter().position(|s| s.name == name && matches!(&s.kind, SourceKind::Video { space, .. } if *space == want)) {
            return Ok(i);
        }
        self.sources.push(Source::open_video(Path::new(path), frame, over)?);
        Ok(self.sources.len() - 1)
    }

    /// The colour space of Read `id` (setting 0) changed: the Read points to its file's source in
    /// that space, opened if needed; other Reads of the same file keep theirs. Sequences and clips
    /// open each frame in the Read's space (`set_frame`).
    pub fn reattach_read(&mut self, id: usize) -> anyhow::Result<()> {
        let Some(n) = self.graph.get(id) else { return Ok(()) };
        let NodeKind::Read { path, psd_layers, .. } = &n.kind else { return Ok(()) };
        let (path, over, vis) = (path.clone(), image_io::InputSpace::from_code(n.params[0]), psd_layers.clone());
        if is_timeline_read(&path) {
            self.set_frame(self.graph.frame);
            return Ok(());
        }
        if path.is_empty() || !image_io::is_image_path(Path::new(&path)) {
            return Ok(());
        }
        let i = self.source_for_path_layers(Path::new(&path), over, &vis)?;
        if let Some(NodeKind::Read { source, .. }) = self.graph.get_mut(id).map(|n| &mut n.kind) {
            *source = i;
        }
        Ok(())
    }

    /// The choices of PSD Read `id` (layers shown or hidden, masks on or off): the Read keeps
    /// those that differ from the file and its image is composed again from the layers (the
    /// file's flattened image when none is left). A source no other Read uses is replaced, not
    /// kept next to the new one (a big PSD weighs gigabytes).
    pub fn set_psd_view(&mut self, id: usize, view: psd::PsdView) -> anyhow::Result<()> {
        let Some(NodeKind::Read { source, path, .. }) = self.graph.get(id).map(|n| n.kind.clone()) else { return Ok(()) };
        let list = self.sources.get(source).and_then(|s| s.psd_layers.clone()).unwrap_or_default();
        let vis = view.normalized(&list);
        if let Some(NodeKind::Read { psd_layers, .. }) = self.graph.get_mut(id).map(|n| &mut n.kind) {
            *psd_layers = vis.clone();
        }
        let shared = self.graph.ids().any(|o| o != id && matches!(self.graph.get(o).map(|n| &n.kind), Some(NodeKind::Read { source: s, .. }) if *s == source));
        let space = self.sources.get(source).and_then(|s| match &s.kind {
            SourceKind::Image { .. } => s.image_space,
            _ => None,
        });
        match space {
            Some(_) if !shared => {
                let over = self.graph.get(id).and_then(|n| image_io::InputSpace::from_code(n.params[0]));
                let resolved = self.resolve_path(&path);
                self.sources.replace(source, Source::open_image_layers(Path::new(&resolved), over, &vis)?);
                Ok(())
            }
            _ => self.reattach_read(id),
        }
    }

    /// Space a display-referred file (a video, an sRGB PNG / JPEG / TIFF) is read in so that the
    /// viewer shows it as a player does: the inverse of the viewer's ACES view (its display's
    /// "Output - ACES" space). None when the viewer shows something else (no change then).
    pub fn display_referred_space(&self) -> Option<image_io::InputSpace> {
        let (display, view) = self.viewer_ocio.as_ref()?;
        display_referred_space(display, view)
    }

    /// A Read just given a display-referred file (a video other than camera RAW, an sRGB PNG /
    /// JPEG / TIFF, a PNG that says Rec.709 gamma 2.4) with its space left automatic: read in
    /// `settled_space`, kept in the scene (renders match the viewer). Other files and spaces chosen
    /// by hand are left alone.
    pub fn settle_display_space(&mut self, id: usize) {
        let Some(viewer) = self.display_referred_space() else { return };
        let Some(n) = self.graph.get(id) else { return };
        let NodeKind::Read { path, source, .. } = &n.kind else { return };
        if n.params[0] != 0.0 {
            return;
        }
        // (the path as the files have it: a format plugin is asked whether the clip is its own)
        let resolved = self.resolve_path(path);
        let video = adam_video::is_video_path(Path::new(path)) && !is_kit(Path::new(&resolved));
        let png = Path::new(path).extension().is_some_and(|e| e.eq_ignore_ascii_case("png"));
        let detected = self.sources.get(*source).and_then(|s| s.image_space).map(|s| s.1);
        let Some(space) = settled_space(viewer, video, png, detected) else { return };
        if let Some(n) = self.graph.get_mut(id) {
            n.params[0] = space.code();
        }
        let _ = self.reattach_read(id);
    }

    /// Input color space of a PNG / JPEG / TIFF image (None: from its ICC profile).
    /// The image is re-read and converted; everything depending on it is recomputed (fingerprint changed).
    pub fn set_image_space(&mut self, source: usize, over: Option<image_io::InputSpace>) -> anyhow::Result<()> {
        if let Some(SourceKind::Video { path, frame, .. }) = self.sources.get(source).map(|s| &s.kind) {
            let (path, frame) = (path.clone(), *frame);
            self.sources.replace(source, Source::open_video(&path, frame, over)?);
            return Ok(());
        }
        let Some(SourceKind::Image { path, vis, .. }) = self.sources.get(source).map(|s| &s.kind) else { return Ok(()) };
        let (path, vis) = (path.clone(), vis.clone());
        let s = Source::open_image_layers(&path, over, &vis)?;
        self.sources.replace(source, s);
        Ok(())
    }

    /// Attaches each Read to its file (after loading a graph) and fills in
    /// the path of Reads that have none (before saving). Returns the errors.
    pub fn resolve_reads(&mut self) -> Vec<String> {
        let mut errors = Vec::new();
        for id in self.graph.ids().collect::<Vec<_>>() {
            let Some(NodeKind::Read { source, path, .. }) = self.graph.get(id).map(|n| n.kind.clone()) else { continue };
            if path.is_empty() {
                match self.sources.get(source) {
                    Some(s) => {
                        let p = s.name.clone();
                        if let Some(NodeKind::Read { path, .. }) = self.graph.get_mut(id).map(|n| &mut n.kind) {
                            *path = p;
                        }
                    }
                    // no file and a source number from another session (a scene opened by the
                    // farm): black, not an index past the sources
                    None => {
                        let i = self.stand_in("");
                        if let Some(NodeKind::Read { source, .. }) = self.graph.get_mut(id).map(|n| &mut n.kind) {
                            *source = i;
                        }
                    }
                }
                continue;
            }
            // file not found (another workstation, local disk…): the Read keeps its path but
            // points to a black stand-in, never to a stale source number
            let missing = |e: &mut Engine, id: usize, path: &str| {
                let i = e.stand_in(&e.resolve_path(path));
                if let Some(NodeKind::Read { source, .. }) = e.graph.get_mut(id).map(|n| &mut n.kind) {
                    *source = i;
                }
            };
            // a network machine that is not a trusted share (a scene from outside): never reached
            if let Some(host) = paths::blocked_host(&self.resolve_path(&path)) {
                errors.push(format!("{path}: the network machine {host} is not a trusted share (Settings › Paths), not opened"));
                missing(self, id, &path);
                continue;
            }
            if seq::is_pattern(&path) {
                match self.seq_range(&path) {
                    Some(_) => {
                        if source >= self.sources.len() {
                            missing(self, id, &path);
                        }
                    }
                    None => {
                        // a format plugin's numbered files that are there: why their clip does not open
                        let resolved = self.resolve_path(&path);
                        let why = match self.plugin_series(&resolved).map(|(file, _)| clip_summary(&file)) {
                            Some(Err(e)) => format!("{e:#}"),
                            _ => format!("{path}: sequence not found"),
                        };
                        errors.push(why);
                        missing(self, id, &path);
                    }
                }
                continue;
            }
            // a RAW file: the source its Read's RAW settings ask for
            if raw::is_raw_path(Path::new(&path)) {
                let want = match self.graph.get(id).map(|n| &n.kind) {
                    Some(NodeKind::Read { raw, .. }) => raw_gear::GearOptions::of(raw.as_deref()),
                    _ => None,
                };
                let resolved = self.resolve_path(&path);
                match self.raw_source_now(&resolved, want) {
                    Ok(i) => {
                        if let Some(NodeKind::Read { source, .. }) = self.graph.get_mut(id).map(|n| &mut n.kind) {
                            *source = i;
                        }
                    }
                    Err(e) => {
                        errors.push(format!("{path}: {e}"));
                        missing(self, id, &path);
                    }
                }
                continue;
            }
            let forced = self.graph.get(id).and_then(|n| image_io::InputSpace::from_code(n.params[0]));
            let vis = match self.graph.get(id).map(|n| &n.kind) {
                Some(NodeKind::Read { psd_layers, .. }) => psd_layers.clone(),
                _ => psd::PsdView::default(),
            };
            match self.source_for_path_layers(Path::new(&path), forced.filter(|_| image_io::is_image_path(Path::new(&path))), &vis) {
                Ok(i) => {
                    if let Some(NodeKind::Read { source, .. }) = self.graph.get_mut(id).map(|n| &mut n.kind) {
                        *source = i;
                    }
                }
                Err(e) => {
                    errors.push(format!("{path}: {e}"));
                    missing(self, id, &path);
                }
            }
        }
        // sequences point to the current frame
        let f = self.graph.frame;
        let f = match self.frame_range() {
            Some((a, b)) if f < a || f > b => a,
            _ => f,
        };
        self.set_frame(f);
        errors
    }

    /// Cryptomatte IDs of a selection, resolved through the manifest of the upstream source.
    /// Sorted list of identifiers for the Cryptomatte kernel: (count, start in aux).
    pub(crate) fn crypto_id_list(&mut self, ids: &[u32]) -> (f32, f32) {
        let mut v: Vec<u32> = ids.iter().copied().take(CRYPTO_MAX_IDS).collect();
        v.sort_unstable();
        v.dedup();
        if v.is_empty() {
            return (0.0, 0.0);
        }
        match self.push_aux(&v) {
            Some(o) => (v.len() as f32, f32::from_bits(o)),
            None => (0.0, 0.0),
        }
    }

    pub fn crypto_ids(&mut self, node: usize, layer: &str, selection: &[String]) -> Vec<u32> {
        let Some(si) = self.crypto_source(node, layer) else { return vec![] };
        let Some(src) = self.sources.get(si) else { return vec![] };
        let Some(m) = src.crypto.iter().find(|m| m.layer == layer) else { return vec![] };
        crypto_select(&m.entries, selection).into_iter().map(|k| m.entries[k].1).collect()
    }

    pub fn layer_is_float(&self, n: usize, layer: &str) -> bool {
        self.graph.layers(n, &self.sources).iter().find(|l| l.name == layer).map(|l| l.float).unwrap_or(false)
    }

    /// RotoPaint: the strokes `all[..upto]` over the input `inp`, on `tiles`, under `hash`. A clone
    /// stroke copies the image as the strokes before it left it, its own retouches included:
    /// from the last clone stroke after the first stroke, the strokes run over the
    /// result of those before it (computed first, under a hash of their own), where that clone
    /// also reads its source. Blur, Sharpen and Smear read the image around them the same way.
    /// `paint_only`: the strokes' paint alone, in one pass over the input.
    #[allow(clippy::too_many_arguments)]
    fn rpaint_stage(
        &mut self,
        inputs: (usize, Option<usize>),
        hash: u64,
        all: &[PaintStroke],
        upto: usize,
        level: u32,
        tiles: &[TileCoord],
        paint_only: bool,
    ) -> Vec<TileRef> {
        let (inp, source) = inputs;
        let key_of = |t: TileCoord| TileKey { hash, level, tx: t.tx, ty: t.ty, part: 0 };
        let mut out = vec![NO_TILE; tiles.len()];
        let mut missing: Vec<(usize, TileCoord)> = Vec::new();
        for (i, t) in tiles.iter().enumerate() {
            match self.lookup(key_of(*t), false) {
                Some(r) => out[i] = r,
                None => missing.push((i, *t)),
            }
        }
        let (w, h) = self.graph.size(inp, &self.sources);
        let (lw, lh) = level_size(w, h, level);
        let (gx, gy) = tile_grid(lw, lh);
        missing.retain(|(_, t)| t.tx < gx && t.ty < gy);
        if missing.is_empty() {
            return out;
        }
        let miss_tiles: Vec<TileCoord> = missing.iter().map(|(_, t)| *t).collect();
        // where this pass starts: the last clone stroke after the first one
        let from = if paint_only { 0 } else { (1..upto).rev().find(|&k| all[k].tool.reads_below()).unwrap_or(0) };
        let ins = self.rpaint_below(inputs, hash, all, from, level, &miss_tiles);
        let scale = (1u32 << level) as f32;
        let strokes: Vec<&PaintStroke> = all[from..upto].iter().collect();
        let boxes: Vec<[f32; 4]> = strokes.iter().map(|s| s.stroke.bbox()).collect();
        let area = tiles_area(miss_tiles.iter().copied(), level);
        let dabs: Vec<Vec<[f32; 2]>> = strokes.iter().map(|s| s.stroke.dabs_in(area)).collect();
        // Smear: where each dab picks the image up from
        let smear: Vec<Vec<[f32; 2]>> =
            strokes.iter().zip(&dabs).map(|(s, d)| if s.tool == PaintTool::Smear { PaintStroke::smear_offsets(d, s.effect_or_default()) } else { Vec::new() }).collect();
        // the offsets (level-0 box x0, y0, x1, y1) at which a stroke reads the image below it
        let reach: Vec<Option<[f32; 4]>> = strokes
            .iter()
            .zip(&smear)
            .map(|(s, sm)| match s.tool {
                PaintTool::Clone => Some([s.offset[0], s.offset[1], s.offset[0], s.offset[1]]),
                PaintTool::Blur | PaintTool::Sharpen => {
                    let r = s.effect_or_default();
                    Some([-r, -r, r, r])
                }
                PaintTool::Smear => Some(sm.iter().fold([0.0f32; 4], |b, o| [b[0].min(o[0]), b[1].min(o[1]), b[2].max(o[0]), b[3].max(o[1])])),
                _ => None,
            })
            .collect();
        let touches = |b: &[f32; 4], tb: &[f32; 4], m: f32| !(b[2] + m < tb[0] || b[0] - m > tb[2] || b[3] + m < tb[1] || b[1] - m > tb[3]);
        let tile_box = |t: &TileCoord| [(t.tx * TILE) as f32 * scale, (t.ty * TILE) as f32 * scale, ((t.tx + 1) * TILE) as f32 * scale, ((t.ty + 1) * TILE) as f32 * scale];
        // clone, blur, sharpen, smear: tiles of the image below to read around the (shifted)
        // source area
        let mut needs = [std::collections::BTreeSet::new(), std::collections::BTreeSet::new()];
        for t in &miss_tiles {
            let tb = tile_box(t);
            for ((s, b), rb) in strokes.iter().zip(&boxes).zip(&reach) {
                let Some(o) = rb.filter(|_| touches(b, &tb, s.stroke.radius + scale)) else { continue };
                let need = &mut needs[usize::from(s.tool == PaintTool::Clone && source.is_some())];
                let o = o.map(|v| v / scale);
                let x0 = ((t.tx * TILE) as f32 + o[0] - 2.0).floor().max(0.0) as u32 / TILE;
                let y0 = ((t.ty * TILE) as f32 + o[1] - 2.0).floor().max(0.0) as u32 / TILE;
                let x1 = (((t.tx + 1) * TILE) as f32 + o[2] + 2.0).max(0.0) as u32 / TILE;
                let y1 = (((t.ty + 1) * TILE) as f32 + o[3] + 2.0).max(0.0) as u32 / TILE;
                for ty in y0..=y1.min(gy.saturating_sub(1)) {
                    for tx in x0..=x1.min(gx.saturating_sub(1)) {
                        need.insert((tx, ty));
                    }
                }
            }
        }
        // In paint-only mode a single pass can read both the clone source and the plate.
        let mut tables = [NONE; 2];
        for (k, need) in needs.iter().enumerate() {
            if need.is_empty() {
                continue;
            }
            let list: Vec<TileCoord> = need.iter().map(|&(tx, ty)| TileCoord { tx, ty }).collect();
            let refs = match source {
                Some(src) if k == 1 => self.eval(src, RGBA, level, &list),
                _ => self.rpaint_below(inputs, hash, all, from, level, &list),
            };
            let tx0 = list.iter().map(|t| t.tx).min().unwrap();
            let ty0 = list.iter().map(|t| t.ty).min().unwrap();
            let nx = list.iter().map(|t| t.tx).max().unwrap() - tx0 + 1;
            let ny = list.iter().map(|t| t.ty).max().unwrap() - ty0 + 1;
            let mut table = vec![tx0, ty0, nx, ny];
            table.resize(4 + (nx * ny) as usize, NONE);
            for (t, r) in list.iter().zip(refs) {
                table[4 + ((t.ty - ty0) * nx + (t.tx - tx0)) as usize] = r[0];
            }
            tables[k] = self.push_aux(&table).unwrap_or(NONE);
        }
        let base = (self.aux_off / 4) as u32;
        let mut aux: Vec<u32> = Vec::new();
        let mut jobs = Vec::with_capacity(missing.len());
        let mut pp = [0.0f32; 16];
        pp[0] = if paint_only { 1.0 } else { 0.0 };
        for ((i, t), s) in missing.iter().zip(ins) {
            let Some(r) = self.alloc_ref(key_of(*t), false) else { continue };
            let mut j = Job::new(r[0], level, *t, lw, lh, pp);
            let tb = tile_box(t);
            j.pad2 = base + aux.len() as u32;
            j.pad0 = tables[0];
            j.pad1 = tables[usize::from(source.is_some())];
            let mut n = 0u32;
            for (((ps, b), ds), sm) in strokes.iter().zip(&boxes).zip(&dabs).zip(&smear) {
                let st = &ps.stroke;
                let m = st.radius.max(scale) + scale;
                if !touches(b, &tb, m) || ds.is_empty() {
                    continue;
                }
                let head = aux.len();
                let ik = 1.0 / st.dab_step().1;
                // the tool's setting as the kernel takes it: dodge / burn a gain, blur / sharpen
                // a radius (level-0 pixels)
                let effect = match ps.tool {
                    PaintTool::Dodge => 2f32.powf(ps.effect_or_default().min(20.0)),
                    PaintTool::Burn => 2f32.powf(-ps.effect_or_default().min(20.0)),
                    PaintTool::Blur | PaintTool::Sharpen => ps.effect_or_default(),
                    _ => 0.0,
                };
                aux.extend_from_slice(&[0, ps.tool.code(), st.opacity.to_bits(), st.hardness.clamp(0.0, 1.0).to_bits(), st.flow.clamp(0.0, 1.0).to_bits(), st.radius.to_bits(), ik.to_bits()]);
                aux.extend(ps.color.iter().map(|c| c.to_bits()));
                aux.extend(ps.offset.iter().map(|c| c.to_bits()));
                aux.push(effect.to_bits());
                let mut nd = 0u32;
                for (k, d) in ds.iter().enumerate() {
                    if d[0] + m < tb[0] || d[0] - m > tb[2] || d[1] + m < tb[1] || d[1] - m > tb[3] {
                        continue;
                    }
                    aux.extend_from_slice(&[d[0].to_bits(), d[1].to_bits()]);
                    if let Some(o) = sm.get(k) {
                        aux.extend_from_slice(&[o[0].to_bits(), o[1].to_bits()]);
                    }
                    nd += 1;
                }
                if nd == 0 {
                    aux.truncate(head);
                    continue;
                }
                aux[head] = nd;
                n += 1;
            }
            j.pad3 = n;
            j.a[4] = s[0];
            jobs.push(j);
            out[*i] = r;
        }
        if !aux.is_empty() && self.push_aux(&aux).is_none() {
            for j in &mut jobs {
                j.pad3 = 0;
            }
        }
        self.dispatch(Kernel::RotoPaint, &jobs);
        out
    }

    /// The image under the strokes `all[from..]`: the input, or the strokes before `from` over it.
    fn rpaint_below(
        &mut self,
        inputs: (usize, Option<usize>),
        hash: u64,
        all: &[PaintStroke],
        from: usize,
        level: u32,
        tiles: &[TileCoord],
    ) -> Vec<TileRef> {
        if from == 0 {
            return self.eval(inputs.0, RGBA, level, tiles);
        }
        let below = hash.rotate_left(17) ^ (from as u64 + 1).wrapping_mul(0x9e37_79b9_7f4a_7c15);
        self.rpaint_stage(inputs, below, all, from, level, tiles, false)
    }

    /// GearGlow: highlights extracted at level `base` (the display level; 0 for a
    /// render, hence exact), then 2×2 averages for the more reduced levels. Extracting at level 0
    /// for a reduced view would force computing all of upstream at full resolution. Tiles cached
    /// under `ehash` (input + extraction settings + base).
    /// `ex`: [threshold, knee, saturation, 1 = identity (GearFlare veil: the image as is)].
    /// `need`: the pixels of each tile asked for (`eval_need`; None: whole tiles), only those read
    /// below them (a tile asked in part keeps a key of its own).
    #[allow(clippy::too_many_arguments)]
    fn glow_extract(
        &mut self,
        inp: usize,
        ehash: u64,
        ex: [f32; 4],
        base: u32,
        level: u32,
        tiles: &[TileCoord],
        need: Option<&[Rect]>,
    ) -> Vec<TileRef> {
        let (w, h) = self.graph.size(inp, &self.sources);
        let (lw, lh) = level_size(w, h, level);
        let part = Self::parts_of(tiles, need, lw, lh);
        let full_of = |t: TileCoord| TileKey { hash: ehash, level, tx: t.tx, ty: t.ty, part: 0 };
        let key_of = |t: TileCoord| {
            let k = full_of(t);
            match part.get(&t) {
                Some(r) => TileKey { hash: k.hash ^ need_salt(r), ..k },
                None => k,
            }
        };
        let mut out = vec![NO_TILE; tiles.len()];
        let mut missing = Vec::new();
        for (i, t) in tiles.iter().enumerate() {
            let hit = match self.lookup(full_of(*t), false) {
                Some(r) => Some(r),
                None if part.contains_key(t) => self.lookup(key_of(*t), false),
                None => None,
            };
            match hit {
                Some(r) => out[i] = r,
                None => missing.push((i, *t)),
            }
        }
        if missing.is_empty() {
            return out;
        }
        let miss: Vec<TileCoord> = missing.iter().map(|m| m.1).collect();
        let miss_need: Vec<Rect> = miss.iter().map(|t| part.get(t).copied().unwrap_or_else(|| Self::tile_rect(*t, lw, lh))).collect();
        if level <= base {
            let ins = self.eval_need(inp, RGBA, level, &miss, Some(&miss_need));
            let mut p = [0.0f32; 16];
            p[..4].copy_from_slice(&ex);
            let mut jobs = Vec::with_capacity(missing.len());
            for ((i, t), s) in missing.iter().zip(ins) {
                let Some(r) = self.alloc_ref(key_of(*t), false) else { continue };
                let mut j = Job::new(r[0], level, *t, lw, lh, p);
                j.a[4] = s[0];
                jobs.push(j);
                out[*i] = r;
            }
            self.dispatch(Kernel::GlowExtract, &jobs);
        } else {
            let (cw, ch) = level_size(w, h, level - 1);
            // the children's pixels under the parts asked (2 × 2 each)
            let below: Vec<Rect> = miss_need.iter().map(|r| [2 * r[0], 2 * r[1], (2 * r[2]).min(cw), (2 * r[3]).min(ch)]).collect();
            let (children, cneed) = Self::grow_need(&miss, Some(&below), 0, 0, cw, ch);
            let cv = self.glow_extract(inp, ehash, ex, base, level - 1, &children, Some(&cneed));
            let cmap: HashMap<TileCoord, TileRef> = children.iter().copied().zip(cv).collect();
            let mut jobs = Vec::with_capacity(missing.len());
            for (i, t) in &missing {
                let Some(r) = self.alloc_ref(key_of(*t), false) else { continue };
                let mut j = Job::new(r[0], level, *t, cw, ch, [0.0; 16]);
                for dy in 0..2u32 {
                    for dx in 0..2u32 {
                        let c = TileCoord { tx: t.tx * 2 + dx, ty: t.ty * 2 + dy };
                        j.a[(dy * 2 + dx) as usize] = cmap.get(&c).map(|r| r[0]).unwrap_or(NONE);
                    }
                }
                jobs.push(j);
                out[*i] = r;
            }
            self.dispatch(Kernel::Mip, &jobs);
        }
        out
    }

    /// GearGlow: one blurred octave (separable Gaussian, black outside the image like the Crop
    /// to the GearGlow format) at level `level`, on the requested tiles.
    /// `need`: the pixels of each tile asked for (None: whole tiles), only those blurred and read.
    #[allow(clippy::too_many_arguments)]
    fn glow_blur(
        &mut self,
        inp: usize,
        ehash: u64,
        ex: [f32; 4],
        base: u32,
        bhash: u64,
        level: u32,
        sigma_x: f32,
        sigma_y: f32,
        tiles: &[TileCoord],
        need: Option<&[Rect]>,
    ) -> HashMap<TileCoord, TileRef> {
        let (w, h) = self.graph.size(inp, &self.sources);
        let (lw, lh) = level_size(w, h, level);
        let part = Self::parts_of(tiles, need, lw, lh);
        let salted = |hash: u64, t: &TileCoord, part: &HashMap<TileCoord, Rect>| match part.get(t) {
            Some(r) => hash ^ need_salt(r),
            None => hash,
        };
        let mut res = HashMap::new();
        let mut missing = Vec::new();
        for t in tiles {
            let full = TileKey { hash: bhash, level, tx: t.tx, ty: t.ty, part: 0 };
            let hit = match self.lookup(full, false) {
                Some(r) => Some(r),
                None if part.contains_key(t) => self.lookup(TileKey { hash: salted(bhash, t, &part), ..full }, false),
                None => None,
            };
            match hit {
                Some(r) => {
                    res.insert(*t, r);
                }
                None => missing.push(*t),
            }
        }
        if missing.is_empty() {
            return res;
        }
        // the blur's reach in each direction (`k_blur`: ±3.6 σ), only what the parts read
        let whole = need.is_none();
        let reach = |s: f32| {
            if whole {
                TILE
            } else if s < 0.05 {
                0
            } else {
                (3.6 * s).ceil().min(255.0) as u32 + 1
            }
        };
        let miss_need: Vec<Rect> = missing.iter().map(|t| part.get(t).copied().unwrap_or_else(|| Self::tile_rect(*t, lw, lh))).collect();
        let (tmp_set, tmp_need) = Self::grow_need(&missing, Some(&miss_need), 0, reach(sigma_y), lw, lh);
        let (in_set, in_need) = Self::grow_need(&tmp_set, Some(&tmp_need), reach(sigma_x), 0, lw, lh);
        let tmp_part = Self::parts_of(&tmp_set, Some(&tmp_need), lw, lh);
        let ev = self.glow_extract(inp, ehash, ex, base, level, &in_set, Some(&in_need));
        let in_map: HashMap<TileCoord, TileRef> = in_set.iter().copied().zip(ev).collect();
        let mut p = [0.0f32; 16];
        p[0] = sigma_x;
        p[2] = 1.0; // black outside the image
        let th = bhash ^ 0x9E37_79B9_7F4A_7C15;
        let mut tmp_map = HashMap::new();
        let mut jobs = Vec::new();
        for t in &tmp_set {
            let full = TileKey { hash: th, level, tx: t.tx, ty: t.ty, part: 0 };
            let key = TileKey { hash: salted(th, t, &tmp_part), ..full };
            if let Some(r) = self.lookup(full, false).or_else(|| if key != full { self.lookup(key, false) } else { None }) {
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
        let mut jobs = Vec::with_capacity(missing.len());
        for t in &missing {
            let Some(r) = self.alloc_ref(TileKey { hash: salted(bhash, t, &part), level, tx: t.tx, ty: t.ty, part: 0 }, false) else { continue };
            let mut j = Job::new(r[0], level, *t, lw, lh, p);
            j.p[0] = sigma_y;
            j.p[1] = 1.0;
            j.a = Self::neighborhood(&tmp_map, *t, false, true);
            jobs.push(j);
            res.insert(*t, r);
        }
        self.dispatch(Kernel::Blur, &jobs);
        res
    }

    /// File of the Read upstream of `n` (following the main inputs: Dot, etc.).
    /// Is the upstream Read (through the main inputs) a sequence?
    pub fn upstream_is_seq(&self, n: usize) -> bool {
        let mut cur = n;
        for _ in 0..64 {
            let Some(node) = self.graph.get(cur) else { return false };
            if let NodeKind::Read { path, .. } = &node.kind {
                return is_timeline_read(path);
            }
            // an Add-on Task node over several frames delivers a sequence whatever its input is
            // (a still in, a clip out): its own range decides, else the Read upstream does
            if let NodeKind::Workflow(wp) = &node.kind {
                let span = match wp.range {
                    workflow::Range::Custom { first, last } => Some((first, last)),
                    workflow::Range::Auto => self.graph.in_out,
                };
                if !node.disabled && span.is_some_and(|(a, b)| a != b) {
                    return true;
                }
            }
            match node.inputs.get(node.kind.passthrough_input()).copied().flatten() {
                Some(i) => cur = i,
                None => return false,
            }
        }
        false
    }

    pub fn upstream_file(&self, n: usize) -> Option<String> {
        let mut cur = n;
        for _ in 0..64 {
            let node = self.graph.get(cur)?;
            if let NodeKind::Read { source, path, .. } = &node.kind {
                return Some(if seq::is_pattern(path) { self.sources.get(*source)?.name.clone() } else { self.sources.get(*source).map(|s| s.name.clone()).unwrap_or_else(|| self.resolve_path(path)) });
            }
            cur = node.inputs.get(node.kind.passthrough_input()).copied().flatten()?;
        }
        None
    }

    fn note_missing_frame(&mut self, read: usize, file: &str, missing: bool) {
        if missing {
            self.missing_frames.entry(read).or_default().insert(file.to_string());
        } else if let Some(s) = self.missing_frames.get_mut(&read) {
            s.remove(file);
        }
    }

    /// Node `n` read what it needs on its own (`why`: None), or the image is computed without it.
    pub(crate) fn scene_read(&mut self, n: usize, why: Option<String>) {
        let why = why.filter(|w| !matches!(w.as_str(), geo3d::NO_MESH | geo3d::NO_TRIANGLE | texture::NO_PART));
        let Some(why) = why else {
            self.scene_errors.remove(&n);
            // (the window never forgets its records: a file put right counts no more)
            if !self.exact && !self.scene_lines.is_empty() {
                self.missing_frames.remove(&n);
            }
            return;
        };
        self.scene_errors.insert(n, (self.graph.frame, why));
        if let Some(line) = self.exact.then(|| self.scene_error(n)).flatten() {
            self.note_missing_frame(n, &line, true);
            self.scene_lines.insert(line);
        }
    }

    /// What node `n` could not read on its own at the current frame, named.
    fn scene_error(&self, n: usize) -> Option<String> {
        let node = self.graph.get(n)?;
        let why = match &node.kind {
            // (its state says so for any frame, whichever one was computed last)
            NodeKind::ReadGeo(gp) => self.readgeo_error(gp).filter(|w| !matches!(w.as_str(), geo3d::NO_MESH | geo3d::NO_TRIANGLE)),
            NodeKind::Texture(_) | NodeKind::Caustics(_) => self.scene_errors.get(&n).filter(|(f, _)| *f == self.graph.frame).map(|(_, w)| w.clone()),
            _ => None,
        }?;
        Some(format!("{}: {why}", node.name))
    }

    /// What the image of node `n` was computed without, as its nodes could not read it (at the
    /// frames looked at through a TimeOffset too). Such an image is never kept on disk: its key
    /// does not say so, and it would be served once the file or Python is there.
    pub(crate) fn scene_errors_upstream(&self, n: usize) -> Vec<String> {
        if self.scene_errors.is_empty() && self.scene_lines.is_empty() {
            return Vec::new();
        }
        let mut out: Vec<String> = Vec::new();
        for i in self.reads_for_check(n, true) {
            out.extend(self.scene_error(i));
            out.extend(self.missing_frames.get(&i).into_iter().flatten().filter(|l| self.scene_lines.contains(*l)).cloned());
        }
        out.sort();
        out.dedup();
        out
    }

    /// Whether setting `path` of node `i` can differ at another frame, and in another view: by its
    /// own curve and values per view, or those of the nodes it is linked to.
    fn setting_varies(&self, i: usize, path: &str) -> (bool, bool) {
        let (mut by_frame, mut by_view) = (false, false);
        let mut seen = HashSet::new();
        let mut at = Some(i);
        while let Some(j) = at.filter(|&j| seen.insert(j)) {
            let Some(node) = self.graph.get(j) else { break };
            by_frame |= node.anim.contains_key(path);
            by_view |= node.split_views.contains_key(path);
            at = self.graph.master_of(j);
        }
        (by_frame, by_view)
    }

    // Both checks follow the same routes. A Switch can have unfinished
    // sequences on inputs other than the one the render actually requests.
    fn reads_for_check(&self, n: usize, missing: bool) -> HashSet<usize> {
        let mut reads = HashSet::new();
        let mut seen = HashSet::new();
        let mut stack = vec![(n, false)];
        while let Some((i, other_time)) = stack.pop() {
            // A shared branch may be needed both now and at another time.
            if !seen.insert((i, other_time)) {
                continue;
            }
            let Some(node) = self.graph.get(i) else { continue };
            // An offset has its own record, collected at the frame it shows
            // (in another view too, where it may be 0 here).
            if !node.disabled && (self.missing_frames.contains_key(&i) || self.scene_error(i).is_some()) {
                reads.insert(i);
            }
            if matches!(node.kind, NodeKind::Read { .. }) {
                reads.insert(i);
                continue;
            }
            // At a different frame, or in a different view, a setting can have
            // another value than the one the graph holds now.
            let fixed = |path: &str| {
                let (by_frame, by_view) = self.setting_varies(i, path);
                !by_view && !(other_time && by_frame)
            };
            // An offset evaluates its branch at a different frame: its record
            // says what was missing there, the Reads upstream do not. One that
            // may have been 0 when evaluated left its misses on those Reads.
            let shifted = matches!(node.kind, NodeKind::TimeOffset { offset } if self.graph.frame.saturating_sub(offset) != self.graph.frame);
            if missing && !node.disabled && shifted && fixed("/kind/TimeOffset/offset") {
                continue;
            }
            // A Switch (disabled too) passes the input it selects. Keep checking
            // all possibilities where it can select a different one.
            let one_input = match node.kind {
                NodeKind::Switch(_) => fixed("/kind/Switch/which"),
                _ => node.disabled,
            };
            if one_input {
                if let Some(j) = self.graph.passthrough(i) {
                    stack.push((j, other_time));
                }
            } else {
                let timed = node_cache::reads_other_frames(&node.kind);
                stack.extend(node.inputs.iter().flatten().map(|&j| (j, other_time || timed)));
            }
        }
        reads
    }

    /// Files that node `n` needs and that are missing: the Reads upstream of it (every
    /// input it uses; a disabled node only its main one) whose file was not found, and the
    /// sequence or clip frames they could not open since `forget_missing_frames` (frames
    /// looked at through a TimeOffset or a Retime included), and what a node could not read on its
    /// own while computing (the meshes of a ReadGeo, …: "node: why"). Empty: everything was read.
    pub fn missing_inputs(&self, n: usize) -> Vec<String> {
        let mut out: Vec<String> = Vec::new();
        for i in self.reads_for_check(n, true) {
            let Some(node) = self.graph.get(i) else { continue };
            if let NodeKind::Read { source, path, .. } = &node.kind {
                // (black outside its range by its own rule: nothing is missing; a farm render
                // stopped there on "missing input". A sequence or clip frame shown black by the
                // missing-frame rule: its file, listed below, not the sequence's name as well,
                // which counted one missing frame twice)
                let frames = self.missing_frames.get(&i);
                if self.sources.get(*source).is_some_and(|s| s.is_missing() && !frames.is_some_and(|f| f.contains(&s.name))) && !self.black_by_rule.contains(&i) {
                    out.push(if path.is_empty() { self.sources[*source].name.clone() } else { path.clone() });
                }
            }
            out.extend(self.missing_frames.get(&i).into_iter().flatten().cloned());
            out.extend(self.scene_error(i));
        }
        out.sort();
        out.dedup();
        out
    }

    /// The Reads that node `n` needs (as `missing_inputs` walks them) whose file is there but could not
    /// be read, shown black: (the Read's name, why).
    pub fn unreadable_inputs(&self, n: usize) -> Vec<(String, String)> {
        let mut out = Vec::new();
        for i in self.reads_for_check(n, false) {
            let Some(node) = self.graph.get(i) else { continue };
            if let NodeKind::Read { source, .. } = &node.kind {
                if let Some(why) = self.sources.get(*source).and_then(|s| s.unreadable()) {
                    out.push((node.name.clone(), why));
                }
            }
        }
        out.sort();
        out
    }

    /// Starts a new record of the frames that could not be opened (see `missing_inputs`).
    pub fn forget_missing_frames(&mut self) {
        self.missing_frames.clear();
        self.size_changes.clear();
    }

    /// Nodes seen at another frame whose size there is not their size at the frame computed,
    /// since `forget_missing_frames` (one line each): the image keeps the size of the frame
    /// computed, so the other frame's picture is cut to it, or does not fill it.
    pub fn size_changes(&self) -> Vec<String> {
        self.size_changes
            .iter()
            .map(|&(n, f, (w, h), g, (w2, h2))| {
                let name = self.graph.get(n).map_or("?", |x| x.name.as_str());
                format!("{name} is {w2} x {h2} at frame {g} but {w} x {h} at frame {f}: frame {f} shows frame {g} in {w} x {h} (cut or not filled)")
            })
            .collect()
    }

    /// Description of the caustics texture connected to `tex` (read once).
    pub fn caustics_bake(&mut self, tex: usize) -> Option<CausticsBake> {
        let file = self.upstream_file(tex)?;
        if let Some(m) = self.caus_meta.get(&file) {
            return m.clone();
        }
        let m = CausticsBake::load(Path::new(&file));
        self.caus_meta.insert(file, m.clone());
        m
    }

    /// Full map (all tiles) with random access for the kernels: aux table.
    fn map_table(&mut self, map: &HashMap<TileCoord, TileRef>, gx: u32, gy: u32) -> u32 {
        let mut table = vec![0, 0, gx, gy];
        table.extend((0..gy).flat_map(|ty| (0..gx).map(move |tx| TileCoord { tx, ty })).map(|t| map.get(&t).map(|r| r[0]).unwrap_or(NONE)));
        self.push_aux(&table).unwrap_or(NONE)
    }

    /// Gaussian blur (Blur, black outside the format) of a full map.
    fn caus_blur(&mut self, src: &HashMap<TileCoord, TileRef>, hash: u64, level: u32, w: u32, h: u32, sigma: f32) -> HashMap<TileCoord, TileRef> {
        let (gx, gy) = tile_grid(w, h);
        let all: Vec<TileCoord> = (0..gy).flat_map(|ty| (0..gx).map(move |tx| TileCoord { tx, ty })).collect();
        let mut res = HashMap::new();
        let mut missing = Vec::new();
        for t in &all {
            match self.lookup(TileKey { hash, level, tx: t.tx, ty: t.ty, part: 0 }, false) {
                Some(r) => {
                    res.insert(*t, r);
                }
                None => missing.push(*t),
            }
        }
        if missing.is_empty() {
            return res;
        }
        let mut p = [0.0f32; 16];
        p[0] = sigma;
        p[2] = 1.0;
        let th = hash ^ 0x9E37_79B9_7F4A_7C15;
        let tmp_set = Self::dilate(&missing, gx, gy, 0, 1);
        let mut tmp_map = HashMap::new();
        let mut jobs = Vec::new();
        for t in &tmp_set {
            let key = TileKey { hash: th, level, tx: t.tx, ty: t.ty, part: 0 };
            if let Some(r) = self.lookup(key, false) {
                tmp_map.insert(*t, r);
                continue;
            }
            let Some(r) = self.alloc_ref(key, false) else { continue };
            let mut j = Job::new(r[0], level, *t, w, h, p);
            j.p[1] = 0.0;
            j.a = Self::neighborhood(src, *t, true, false);
            jobs.push(j);
            tmp_map.insert(*t, r);
        }
        if !jobs.is_empty() {
            self.dispatch(Kernel::Blur, &jobs);
        }
        let mut jobs = Vec::with_capacity(missing.len());
        for t in &missing {
            let Some(r) = self.alloc_ref(TileKey { hash, level, tx: t.tx, ty: t.ty, part: 0 }, false) else { continue };
            let mut j = Job::new(r[0], level, *t, w, h, p);
            j.p[1] = 1.0;
            j.a = Self::neighborhood(&tmp_map, *t, false, true);
            jobs.push(j);
            res.insert(*t, r);
        }
        self.dispatch(Kernel::Blur, &jobs);
        res
    }

    /// A per-pixel caustics step on a full map: `make` prepares the job
    /// of each missing tile (key `hash`).
    fn caus_stage(&mut self, hash: u64, level: u32, w: u32, h: u32, kernel: Kernel, make: &dyn Fn(Job) -> Job) -> HashMap<TileCoord, TileRef> {
        let (gx, gy) = tile_grid(w, h);
        let mut res = HashMap::new();
        let mut jobs = Vec::new();
        for ty in 0..gy {
            for tx in 0..gx {
                let t = TileCoord { tx, ty };
                let key = TileKey { hash, level, tx, ty, part: 0 };
                if let Some(r) = self.lookup(key, false) {
                    res.insert(t, r);
                    continue;
                }
                let Some(r) = self.alloc_ref(key, false) else { continue };
                jobs.push(make(Job::new(r[0], level, t, w, h, [0.0; 16])));
                res.insert(t, r);
            }
        }
        if !jobs.is_empty() {
            self.dispatch(kernel, &jobs);
        }
        res
    }

    /// The caustics look in texture space, at level `lt`: (table A, table B, intensity of
    /// B, width, height) — the final texture is A + intensity × B (B: glow not yet added
    /// when there is no ground transform to apply).
    fn caus_look(&mut self, tex: usize, cp: &CausticsParams, bake: &CausticsBake, lt: u32) -> Option<(u32, u32, f32, u32, u32)> {
        let (tw0, th0) = self.graph.size(tex, &self.sources);
        let (tw, th) = level_size(tw0, th0, lt);
        let (gx, gy) = tile_grid(tw, th);
        let sc = (1u32 << lt) as f32;
        let texel = bake.texel() * sc;
        let tex_hash = self.graph.get(tex).map(|n| n.hash).unwrap_or(0);
        let fb = |v: f32| v.to_bits() as u64;
        // band blending
        let (wf, wb) = cp.band_weights();
        let mut mp = [0.0f32; 16];
        for g in 0..4 {
            for c in 0..3 {
                mp[g * 3 + c] = cp.gain[g] * cp.tint[g][c];
            }
        }
        mp[12] = wf;
        mp[13] = wb;
        mp[14] = color_ops::exposure_gain(cp.exposure);
        let hm = hash_words(&[tex_hash, 0x6361_7573_6d69_78, lt as u64, hash_words(&mp.iter().map(|v| fb(*v)).collect::<Vec<_>>())]);
        let all: Vec<TileCoord> = (0..gy).flat_map(|ty| (0..gx).map(move |tx| TileCoord { tx, ty })).collect();
        let miss: Vec<TileCoord> = all.iter().copied().filter(|t| self.lookup(TileKey { hash: hm, level: lt, tx: t.tx, ty: t.ty, part: 0 }, false).is_none()).collect();
        let mut bands: Vec<Vec<TileRef>> = Vec::new();
        if !miss.is_empty() {
            for g in 0..4 {
                for b in 0..3 {
                    bands.push(self.eval(tex, &caustics::band_layer(g, b), lt, &miss));
                }
            }
        }
        let band_of: HashMap<TileCoord, usize> = miss.iter().enumerate().map(|(i, t)| (*t, i)).collect();
        let m_map = self.caus_stage(hm, lt, tw, th, Kernel::CausMix, &|mut j: Job| {
            j.p = mp;
            if let Some(&i) = band_of.get(&TileCoord { tx: j.tx, ty: j.ty }) {
                for k in 0..12 {
                    let slot = bands[k][i][0];
                    if k < 9 {
                        j.a[k] = slot;
                    } else {
                        j.b[k - 9] = slot;
                    }
                }
            }
            j
        });
        // softening
        let mut cur = m_map;
        let mut h = hm;
        if cp.softness > 0.0 {
            h = hash_words(&[h, 0x736f_6674, fb(cp.softness)]);
            let sigma = 2.0 * cp.softness / texel / FWHM_PER_SIGMA;
            cur = self.caus_blur(&cur, h, lt, tw, th, sigma);
        }
        // threshold / contrast, dispersion
        let c_up = bake.car_center_px();
        let (cx, cy) = (c_up[0] / sc, (bake.height as f32 - c_up[1]) / sc);
        let contrast_on = !(cp.threshold == 0.0 && cp.contrast == 1.0);
        let dp = [cp.threshold, cp.contrast, bake.ref_level(), contrast_on as u32 as f32, cp.dispersion, cx, cy];
        if contrast_on || cp.dispersion != 0.0 {
            h = hash_words(&[h, 0x6469_7370, hash_words(&dp.iter().map(|v| fb(*v)).collect::<Vec<_>>())]);
            let tab = self.map_table(&cur, gx, gy);
            cur = self.caus_stage(h, lt, tw, th, Kernel::CausDisp, &|mut j: Job| {
                j.pad0 = tw;
                j.pad1 = th;
                j.pad2 = tab;
                j.p[..7].copy_from_slice(&dp);
                j
            });
        }
        // ripple
        if cp.ripple_amount > 0.0 {
            let rp = [cp.ripple_amount / texel, cp.ripple_size / bake.texel(), cp.ripple_seed, sc];
            h = hash_words(&[h, 0x7269_7070, hash_words(&rp.iter().map(|v| fb(*v)).collect::<Vec<_>>())]);
            let tab = self.map_table(&cur, gx, gy);
            cur = self.caus_stage(h, lt, tw, th, Kernel::CausRipple, &|mut j: Job| {
                j.pad0 = tw;
                j.pad1 = th;
                j.pad2 = tab;
                j.p[..4].copy_from_slice(&rp);
                j
            });
        }
        // glow
        let glow = if cp.glow_amount > 0.0 {
            let gh = hash_words(&[h, 0x676c_6f77, fb(cp.glow_size)]);
            let sigma = 2.0 * cp.glow_size / texel / FWHM_PER_SIGMA;
            Some(self.caus_blur(&cur, gh, lt, tw, th, sigma))
        } else {
            None
        };
        let tab_d = self.map_table(&cur, gx, gy);
        let tab_g = match &glow {
            Some(g) => self.map_table(g, gx, gy),
            None => NONE,
        };
        if cp.xform_identity() {
            return Some((tab_d, tab_g, cp.glow_amount, tw, th));
        }
        // ground transform (Transform around the car), y down:
        // output = c + T + R(−θ)·s·(input − c) → input = c + R(θ)·(output − c − T) / s
        let (tx, ty) = (cp.xf_tx / texel, cp.xf_tz / texel);
        let th_r = cp.xf_rotate.to_radians();
        let s = cp.xf_scale.max(1e-3);
        let (a00, a01, a10, a11) = (th_r.cos() / s, -th_r.sin() / s, th_r.sin() / s, th_r.cos() / s);
        let (ux, uy) = (cx + tx, cy + ty);
        let ox = cx - (a00 * ux + a01 * uy);
        let oy = cy - (a10 * ux + a11 * uy);
        // box of the transformed image (texture corners through the forward transform),
        // rounded to whole pixels (bbox): black beyond
        let (r00, r01, r10, r11) = (th_r.cos() * s, th_r.sin() * s, -th_r.sin() * s, th_r.cos() * s);
        let fwd = |x: f32, y: f32| (ux + r00 * (x - cx) + r01 * (y - cy), uy + r10 * (x - cx) + r11 * (y - cy));
        let corners = [fwd(0.0, 0.0), fwd(tw as f32, 0.0), fwd(0.0, th as f32), fwd(tw as f32, th as f32)];
        let bx0 = corners.iter().map(|c| c.0).fold(f32::MAX, f32::min).floor();
        let by0 = corners.iter().map(|c| c.1).fold(f32::MAX, f32::min).floor();
        let bx1 = corners.iter().map(|c| c.0).fold(f32::MIN, f32::max).ceil();
        let by1 = corners.iter().map(|c| c.1).fold(f32::MIN, f32::max).ceil();
        let xp = [cp.glow_amount, a00, a01, a10, a11, ox, oy, (1.0 / s).max(1.0), bx0, by0, bx1, by1];
        let xh = hash_words(&[h, glow.as_ref().map(|_| fb(cp.glow_size)).unwrap_or(0), 0x7866_6f72, hash_words(&xp.iter().map(|v| fb(*v)).collect::<Vec<_>>())]);
        let x_map = self.caus_stage(xh, lt, tw, th, Kernel::CausXform, &|mut j: Job| {
            j.pad0 = tw;
            j.pad1 = th;
            j.pad2 = tab_d;
            j.pad3 = tab_g;
            j.p[..12].copy_from_slice(&xp);
            j
        });
        let tab_x = self.map_table(&x_map, gx, gy);
        Some((tab_x, NONE, 0.0, tw, th))
    }

    /// GearFlare diffraction PSF (R channel, square), kept as half in pairs.
    fn psf(&mut self, path: &Path) -> Option<Arc<(u32, Vec<u32>)>> {
        if let Some(p) = self.psf_cache.get(path) {
            return Some(p.clone());
        }
        let (planes, _) = adam_exr::read_part_channels(path, 0, &["R"]).ok()?;
        let pl = planes.into_iter().next()?;
        let n = pl.width() as u32;
        let px: Vec<f32> = (0..pl.height()).flat_map(|y| pl.row(y).to_vec()).collect();
        let words: Vec<u32> = px
            .chunks(2)
            .map(|c| {
                let a = half::f16::from_f32(c[0]).to_bits() as u32;
                let b = half::f16::from_f32(*c.get(1).unwrap_or(&0.0)).to_bits() as u32;
                a | (b << 16)
            })
            .collect();
        let arc = Arc::new((n, words));
        self.psf_cache.insert(path.to_path_buf(), arc.clone());
        Some(arc)
    }

    /// Glow octaves at a display level: blur level, σ, base and extraction keys.
    /// Display: extraction at most 2 levels below the blur (otherwise a wide octave pulls all
    /// of upstream at full resolution). Export (`exact`): extraction at the requested level (0).
    fn glow_plan(&self, inp: usize, gp: &GlowParams, level: u32) -> Vec<OctPlan> {
        let (w, h) = self.graph.size(inp, &self.sources);
        let levels = level_count(w, h);
        let inp_hash = self.graph.get(inp).map(|n| n.hash).unwrap_or(0);
        let ehash = hash_words(&[inp_hash, 0x61_6c_6f_77, gp.threshold.to_bits() as u64, gp.knee.to_bits() as u64, gp.saturation.to_bits() as u64, level as u64]);
        (0..gp.octave_count())
            .map(|k| {
                // the blur stays under ~6 px where it is computed; the 2×2 reduction and the bilinear
                // upsampling add ~1/4 px² of variance, removed from the blur
                let s0 = gp.sigma(k);
                let mut lk = level;
                while s0 / (1u32 << lk) as f32 > 6.0 && lk + 1 < levels {
                    lk += 1;
                }
                let mut sl = s0 / (1u32 << lk) as f32;
                if lk > level {
                    sl = (sl * sl - 0.25).max(0.0).sqrt();
                }
                let ebase = if self.exact { level } else { level.max(lk.saturating_sub(2)) };
                let eh = hash_words(&[ehash, ebase as u64]);
                let bh = hash_words(&[hash_words(&[ehash, k as u64, lk as u64, sl.to_bits() as u64]), ebase as u64]);
                OctPlan { k, lk, sx: sl, sy: sl, ebase, ehash: eh, bhash: bh, ex: [gp.threshold, gp.knee, gp.saturation, 0.0] }
            })
            .collect()
    }

    /// GearFlare veil octaves (linear blur of the image, anisotropic in anamorphic).
    /// Display: each octave starts from the input at its own level. Export: from full resolution.
    fn veil_plan(&self, inp: usize, fl: &FlareParams, level: u32) -> Vec<OctPlan> {
        let (w, h) = self.graph.size(inp, &self.sources);
        let levels = level_count(w, h);
        let inp_hash = self.graph.get(inp).map(|nd| nd.hash).unwrap_or(0);
        let vhash = hash_words(&[inp_hash, 0x7665_696c, level as u64]);
        (0..flare::N_VEIL)
            .map(|k| {
                let base = fl.veil_size * 4f32.powi(k as i32) / FWHM_PER_SIGMA;
                let (sx0, sy0) = (base * fl.ana_squeeze.max(1.0), base);
                let mut lk = level;
                // in the viewer, a not-too-wide octave stays at the displayed level: it reuses the
                // already computed input tiles (otherwise the whole upstream chain restarted at another
                // level: half the pool for a 100 % veil) and it is closer
                // to the export (full resolution)
                let fine = !self.exact && sx0.max(sy0) / (1u32 << level) as f32 <= VEIL_FINE_SIGMA;
                while !fine && sx0.max(sy0) / (1u32 << lk) as f32 > 6.0 && lk + 1 < levels {
                    lk += 1;
                }
                let sc = (1u32 << lk) as f32;
                let corr = |s: f32| if lk > level { ((s / sc) * (s / sc) - 0.25).max(0.0).sqrt() } else { s / sc };
                let (slx, sly) = (corr(sx0), corr(sy0));
                let vbase = if self.exact { level } else { lk };
                let eh = hash_words(&[vhash, vbase as u64]);
                let bh = hash_words(&[hash_words(&[vhash, k as u64, lk as u64, slx.to_bits() as u64, sly.to_bits() as u64]), vbase as u64]);
                OctPlan { k, lk, sx: slx, sy: sly, ebase: vbase, ehash: eh, bhash: bh, ex: [0.0, 0.0, 1.0, 1.0] }
            })
            .collect()
    }

    /// The tiles of `tiles` asked for only some of their pixels (`need`), with those pixels.
    fn parts_of(tiles: &[TileCoord], need: Option<&[Rect]>, lw: u32, lh: u32) -> HashMap<TileCoord, Rect> {
        match need {
            Some(nd) => tiles.iter().zip(nd).filter_map(|(t, r)| Self::part_in(*t, r, lw, lh).map(|p| (*t, p))).collect(),
            None => HashMap::new(),
        }
    }

    /// The pixels `r` of tile `t` asked for, within the tile and the image (`lw` × `lh`): None
    /// when that is the whole tile.
    fn part_in(t: TileCoord, r: &Rect, lw: u32, lh: u32) -> Option<Rect> {
        let tr = Self::tile_rect(t, lw, lh);
        let p = [r[0].max(tr[0]), r[1].max(tr[1]), r[2].min(tr[2]), r[3].min(tr[3])];
        (p != tr).then_some(p)
    }

    /// How far around its pixel a Glow node reads its input at `level` (`plan_needs`): its octaves
    /// extracted at that level, each blurred (±3.6 σ) and read bilinearly at its own level.
    fn glow_reach(&self, inp: usize, gp: &GlowParams, level: u32) -> u32 {
        self.glow_plan(inp, gp, level)
            .iter()
            .filter(|p| p.ebase == level)
            .map(|p| (1u32 << (p.lk - level)).saturating_mul(((3.6 * p.sx.max(p.sy)).ceil().min(255.0) as u32) + 4))
            .max()
            .unwrap_or(0)
            .min(TILE)
    }

    /// The tiles of level `lk` the octave's bilinear read of `tiles` (level `level`) touches, and
    /// the pixels of each it reads: 2 pixels of margin at a coarser level; none at the same
    /// (pixel-exact read: neighbours are not used, and asking them made the whole upstream chain
    /// compute a ring of off-screen tiles).
    fn octave_need(tiles: &[TileCoord], need: Option<&[Rect]>, level: u32, lk: u32, w: u32, h: u32) -> (Vec<TileCoord>, Vec<Rect>) {
        let f = 1u32 << (lk - level);
        let m = if lk == level { 0 } else { 2 };
        let (lw, lh) = level_size(w, h, level);
        let (lkw, lkh) = level_size(w, h, lk);
        let rects: Vec<Rect> = tiles
            .iter()
            .enumerate()
            .map(|(i, t)| {
                let r = need.and_then(|n| n.get(i)).copied().unwrap_or_else(|| Self::tile_rect(*t, lw, lh));
                [
                    (r[0] / f).saturating_sub(m),
                    (r[1] / f).saturating_sub(m),
                    ((r[2].max(1) - 1) / f + m + 1).min(lkw),
                    ((r[3].max(1) - 1) / f + m + 1).min(lkh),
                ]
            })
            .collect();
        Self::grow_need(tiles, Some(&rects), 0, 0, lkw, lkh)
    }

    /// Exact export: prepares, for the whole image and in small batches (bounded memory), the
    /// extraction reductions and blurred octaves of the Glows / Flares upstream of `root`,
    /// at full resolution. Band rendering then finds them in the cache.
    /// Error if a tile could not be computed (VRAM): never a silently wrong image.
    pub fn prepare_exact(&mut self, root: usize) -> anyhow::Result<()> {
        self.prepare_exact_roots(&[root])
    }

    /// `prepare_exact` for several images computed together, band by band (a Write's image and
    /// the mask of its "keep source"): what each one needs is prepared and kept together (the
    /// pins of one never dropped by the preparation of the next).
    pub fn prepare_exact_roots(&mut self, roots: &[usize]) -> anyhow::Result<()> {
        let mut order = Vec::new();
        let mut seen = HashSet::new();
        // a DiskCache whose exact frame is on disk: nothing above it is computed, nor prepared
        // (the first ones met going up from the root only)
        let mut served: HashSet<usize> = HashSet::new();
        if self.graph.ids().any(|i| matches!(self.graph.get(i).map(|n| &n.kind), Some(NodeKind::DiskCache(_)))) {
            self.begin_frame(); // rehash (the keys)
            self.end_frame();
            let (mut stack, mut met) = (roots.to_vec(), HashSet::new());
            while let Some(n) = stack.pop() {
                if !met.insert(n) {
                    continue;
                }
                if self.node_cache_serves(n, RGBA, 0) {
                    served.insert(n);
                    continue;
                }
                stack.extend(self.graph.get(n).map(|nd| nd.inputs.iter().flatten().copied().collect::<Vec<_>>()).unwrap_or_default());
            }
        }
        fn visit(g: &Graph, n: usize, seen: &mut HashSet<usize>, out: &mut Vec<usize>, served: &HashSet<usize>) {
            if !seen.insert(n) {
                return;
            }
            if let Some(nd) = g.get(n) {
                if !served.contains(&n) {
                    for i in nd.inputs.iter().flatten() {
                        visit(g, *i, seen, out, served);
                    }
                }
            }
            out.push(n);
        }
        for &root in roots {
            visit(&self.graph, root, &mut seen, &mut order, &served);
        }
        self.pinned.clear();
        for n in order {
            self.begin_frame(); // rehash
            self.end_frame();
            let Some(node) = self.graph.get(n).cloned() else { continue };
            if node.disabled {
                continue;
            }
            let Some(inp) = node.inputs.get(node.kind.passthrough_input()).copied().flatten() else { continue };
            // Digital Film works on the whole image: its input, computed in advance in
            // batches and kept, otherwise the whole upstream chain would have to fit at once in
            // video memory (export impossible, even tile by tile)
            if matches!(node.kind, NodeKind::DigitalFilm(_) | NodeKind::PhysicalFlare(_)) {
                self.prepare_full_input(inp, 0).map_err(|e| anyhow::anyhow!("{}: {e}", node.name))?;
                continue;
            }
            let plans = match &node.kind {
                NodeKind::Glow(gp) => self.glow_plan(inp, gp, 0),
                NodeKind::Flare(fl) if fl.view == 2 || fl.view == 3 || (fl.view == 0 && fl.veil_enable) => self.veil_plan(inp, fl, 0),
                _ => continue,
            };
            let (w, h) = self.graph.size(inp, &self.sources);
            let mut through = HashMap::new();
            for p in plans.into_iter().filter(|p| p.lk > p.ebase) {
                // extraction, horizontal pass and final blur: kept until the end of the export
                self.pinned.extend([p.ehash, p.bhash, p.bhash ^ 0x9E37_79B9_7F4A_7C15]);
                let all = |l: u32| {
                    let (lw, lh) = level_size(w, h, l);
                    let (gx, gy) = tile_grid(lw, lh);
                    (0..gy).flat_map(|ty| (0..gx).map(move |tx| TileCoord { tx, ty })).collect::<Vec<_>>()
                };
                for l in p.new_levels(&mut through) {
                    for chunk in all(l).chunks(16) {
                        self.begin_frame();
                        self.glow_extract(inp, p.ehash, p.ex, p.ebase, l, chunk, None);
                        self.end_frame();
                        if self.stats.out_of_memory > 0 {
                            anyhow::bail!("{}: not enough video memory to prepare the export (level {l})", node.name);
                        }
                    }
                }
                for chunk in all(p.lk).chunks(16) {
                    self.begin_frame();
                    self.glow_blur(inp, p.ehash, p.ex, p.ebase, p.bhash, p.lk, p.sx, p.sy, chunk, None);
                    self.end_frame();
                    if self.stats.out_of_memory > 0 {
                        anyhow::bail!("{}: not enough video memory to prepare the export (octave {})", node.name, p.k);
                    }
                }
            }
        }
        Ok(())
    }

    /// The viewer's tiles of this frame: kept until its next call, so that what is computed
    /// after it in the same frame (histogram, thumbnails…) does not take their slots before the
    /// display has drawn them (with a full pool: tiles of something else shown, flickering).
    pub fn hold(&mut self, refs: &[TileRef]) {
        self.held.clear();
        self.held.extend(refs.iter().flatten().copied().filter(|&s| s != NONE));
        // the previous image (`hold_retire`) is replaced by this one
        self.held_old.clear();
    }

    /// The pool's buffers written once each and the card waited for: a driver that accepted them
    /// without the memory may refuse them only there (an error recorded, `gpu_failure_since`),
    /// at the start rather than in the middle of an image.
    pub fn touch_pool(&self) {
        for b in &self.pools[..self.pool_buffers_used] {
            if b.size() >= 4 {
                self.queue.write_buffer(b, b.size() - 4, &[0u8; 4]);
            }
        }
        self.queue.submit([]);
        let _ = self.wait_gpu();
    }

    /// A new image of the window begins: the tiles held for the previous one stay kept, but a view
    /// that does not fit in the pool beside them takes their room (that image is drawn already;
    /// with a pool that holds one view and not two, every tile of a curve being dragged came out
    /// missing, black squares). The `hold` of this image follows.
    pub fn hold_retire(&mut self) {
        self.held_old = std::mem::take(&mut self.held);
    }

    /// Under the tiles of `tiles` an `eval_fit` left missing (`slots` NONE: the pool could not hold
    /// them, even in bands), the same place at coarser levels: the coarsest first, each covering
    /// the tiles still missing at the level above it. A view draws them under its own tiles and
    /// is never left with holes (black squares); it is refined when the memory comes back. Empty
    /// when nothing is missing.
    pub fn eval_under(
        &mut self,
        n: usize,
        layer: &str,
        level: u32,
        tiles: &[TileCoord],
        slots: &[TileRef],
    ) -> Vec<(u32, Vec<TileCoord>, Vec<TileRef>)> {
        let (w, h) = self.graph.size(n, &self.sources);
        let levels = level_count(w, h);
        let mut missing: Vec<TileCoord> = tiles.iter().zip(slots).filter(|(_, r)| r[0] == NONE).map(|(t, _)| *t).collect();
        let mut out = Vec::new();
        let mut at = level;
        let fit = self.last_fit;
        while !missing.is_empty() && at + 1 < levels {
            at += 1;
            let (lw, lh) = level_size(w, h, at);
            let (gx, gy) = tile_grid(lw, lh);
            let mut up: Vec<TileCoord> = missing.iter().map(|t| TileCoord { tx: (t.tx >> 1).min(gx - 1), ty: (t.ty >> 1).min(gy - 1) }).collect();
            up.sort_unstable_by_key(|t| (t.ty, t.tx));
            up.dedup();
            let r = self.eval_fit(n, layer, at, &up);
            missing = up.iter().zip(&r).filter(|(_, s)| s[0] == NONE).map(|(t, _)| *t).collect();
            out.push((at, up, r));
        }
        self.last_fit = fit;
        out.reverse();
        out
    }

    /// `hold` for another viewer than the main one (`key`: which): its tiles are kept until its
    /// next call, or until `release_hold`, whatever the other viewers compute meanwhile.
    pub fn hold_for(&mut self, key: usize, refs: &[TileRef]) {
        let h = self.held_more.entry(key).or_default();
        h.clear();
        h.extend(refs.iter().flatten().copied().filter(|&s| s != NONE));
    }

    /// The tiles of viewer `key` (`hold_for`) given back: it is no longer shown.
    pub fn release_hold(&mut self, key: usize) {
        self.held_more.remove(&key);
    }

    /// The viewers holding tiles through `hold_for`.
    pub fn holders(&self) -> Vec<usize> {
        self.held_more.keys().copied().collect()
    }

    /// Slots holding the output of the buffered nodes (node buffer, `Graph::buffered`): spared by
    /// the eviction, the most recently used first, up to half the pool so that the rest of the
    /// work still has room.
    fn buffer_slots(&self) -> HashSet<u32> {
        if self.graph.buffered.is_empty() {
            return HashSet::new();
        }
        let hashes: HashSet<u64> = self
            .graph
            .ids()
            .filter(|&i| self.graph.is_buffered(i))
            .filter_map(|i| self.graph.get(self.computing_node(i)).map(|n| n.hash))
            .filter(|&h| h != 0)
            .collect();
        if hashes.is_empty() {
            return HashSet::new();
        }
        let mut v: Vec<u32> = (0..self.slots).filter(|&s| self.slot_key[s as usize].is_some() && hashes.contains(&self.slot_src[s as usize])).collect();
        v.sort_unstable_by_key(|&s| std::cmp::Reverse(self.slot_last[s as usize]));
        v.truncate(self.slots as usize / 2);
        v.into_iter().collect()
    }

    /// The node that actually computes `inp` (a Dot or a disabled node only routes).
    fn computing_node(&self, inp: usize) -> usize {
        let mut src = inp;
        for _ in 0..256 {
            let Some(nd) = self.graph.get(src) else { break };
            let live_cache = matches!(nd.kind, NodeKind::DiskCache(_)) && self.node_cache_live(src);
            if !(nd.disabled || live_cache || nd.kind.is_group_route() || matches!(nd.kind, NodeKind::Dot | NodeKind::Write { .. } | NodeKind::Card(_) | NodeKind::Scene | NodeKind::Axis(_) | NodeKind::Project(_) | NodeKind::ReadGeo(_) | NodeKind::PositionToPoints(_) | NodeKind::Switch(_) | NodeKind::JoinViews(_) | NodeKind::CameraTracker(_) | NodeKind::Measure(_) | NodeKind::Unknown { .. })) {
                break;
            }
            match nd.inputs.get(nd.kind.passthrough_input()).copied().flatten() {
                Some(i) => src = i,
                None => break,
            }
        }
        src
    }

    /// `eval` for the viewer, between its `begin_frame` and `end_frame`: when the tiles asked
    /// for do not fit in video memory together with everything upstream (a big tree zoomed
    /// in), the frame is discarded and they are computed in bands, each band in a frame of
    /// its own, the node's own tiles kept (pinned) while the intermediate ones make room;
    /// halved after each overflow, down to one tile.
    pub fn eval_fit(&mut self, n: usize, layer: &str, level: u32, tiles: &[TileCoord]) -> Vec<TileRef> {
        let was = self.in_fit;
        self.in_fit = true;
        let out = self.eval_fit_inner(n, layer, level, tiles);
        self.in_fit = was;
        self.fit_keep.extend(out.iter().flatten().copied().filter(|&s| s != NONE));
        out
    }

    /// `eval` after the open frame refused some of its tiles, in as many more frames as it takes:
    /// each one starts from the tiles the ones before it finished (`keep_finished`), so what is
    /// upstream of those is not read again and makes room for what comes after. A tree far
    /// bigger than the pool is computed once, a part at a time, whatever its nodes; what it needs
    /// is that a node fits with its inputs. None when a frame finishes nothing new: the open
    /// frame is then empty.
    fn eval_on(&mut self, n: usize, layer: &str, level: u32, tiles: &[TileCoord]) -> Option<Vec<TileRef>> {
        let mut seen = HashSet::new();
        while self.keep_finished(&mut seen) > 0 {
            self.end_frame();
            self.begin_frame();
            let out = self.eval(n, layer, level, tiles);
            if self.stats.out_of_memory == 0 {
                return Some(out);
            }
        }
        self.discard_frame();
        None
    }

    fn eval_fit_inner(&mut self, n: usize, layer: &str, level: u32, tiles: &[TileCoord]) -> Vec<TileRef> {
        let oom_before = self.stats.out_of_memory;
        let out = self.eval(n, layer, level, tiles);
        if self.stats.out_of_memory == oom_before {
            self.last_fit = None;
            return out;
        }
        // the previous image's tiles make room: it is drawn already
        self.held_old.clear();
        let mut refused = self.stats.out_of_memory - oom_before;
        let key = layer_hash(self.graph.get(self.computing_node(n)).map(|x| x.hash).unwrap_or(0), layer);
        let added = self.pinned.insert(key);
        if let Some(out) = self.eval_on(n, layer, level, tiles) {
            if added {
                self.pinned.remove(&key);
            }
            self.last_fit = Some((1, 0, 0));
            return out;
        }
        let (mut bands, mut dropped) = (0, 0);
        let (mut next, mut band) = (0, (tiles.len() / 2).max(1));
        // the refusals of the last failed attempt: when fewer tiles are refused as many times,
        // the memory goes to a step that works on the whole image (Digital Film's halation,
        // bloom...), which smaller bands cannot help (each one computed the whole upstream chain
        // again, 40 times over: 14 s at 100 % on a 51 Mpx RAW, for the same failure at the end)
        // Keep a complete image for eval_under before the fine bands fill the last slots.
        let (w, h) = self.graph.size(n, &self.sources);
        let last = level_count(w, h) - 1;
        if level < last && self.fit_keep.is_empty() {
            self.end_frame();
            self.begin_frame();
            let coarse = self.eval(n, layer, last, &[TileCoord { tx: 0, ty: 0 }]);
            if self.stats.out_of_memory == 0 {
                self.fit_keep.extend(coarse[0].into_iter().filter(|&s| s != NONE));
            } else {
                self.discard_frame();
            }
        }
        let mut whole: Option<Vec<u64>> = None;
        let mut fitted = vec![NO_TILE; tiles.len()];
        while next < tiles.len() {
            let b = &tiles[next..(next + band).min(tiles.len())];
            self.end_frame();
            self.begin_frame();
            let mut r = self.eval(n, layer, level, b);
            let mut short = self.stats.out_of_memory;
            if short > 0 {
                if let Some(whole) = self.eval_on(n, layer, level, b) {
                    (r, short) = (whole, 0);
                }
            }
            if r.iter().any(|x| x[0] == NONE) || short > 0 {
                let again = short >= refused;
                refused = short;
                self.discard_frame();
                if again && whole.is_none() {
                    // the inputs of those steps computed first, in batches, and kept (as the
                    // export does): the upstream chain no longer has to fit all at once
                    self.end_frame();
                    let pins = self.prepare_whole_inputs(n, level);
                    self.begin_frame();
                    if !pins.is_empty() {
                        let r = self.eval(n, layer, level, tiles);
                        if !r.iter().any(|x| x[0] == NONE) && self.stats.out_of_memory == 0 {
                            for k in &pins {
                                self.pinned.remove(k);
                            }
                            if added {
                                self.pinned.remove(&key);
                            }
                            self.last_fit = Some((1, 0, 0));
                            return r;
                        }
                        refused = self.stats.out_of_memory;
                        self.discard_frame();
                    }
                    // the bands go on, those inputs kept (none: no such step, the need is
                    // elsewhere and smaller bands get one more chance)
                    whole = Some(pins);
                    band = (band / 2).max(1);
                    continue;
                }
                // (no step on the whole image: the refusals of a full pool tell little, a band of
                // half as many tiles still needs less; halved down to one tile)
                let whole_steps = whole.as_ref().is_some_and(|p| !p.is_empty());
                if again && whole_steps {
                    // smaller bands no longer lower the need: none would fit
                    dropped += tiles.len() - next;
                    break;
                }
                if band == 1 {
                    // a tile that does not fit even alone: left missing
                    next += 1;
                    dropped += 1;
                    continue;
                }
                band = (band / 2).max(1);
                continue;
            }
            // Per-tile paint revisions and partial tiles have keys of their own.
            self.fit_keep.extend(r.iter().flatten().copied().filter(|&s| s != NONE));
            fitted[next..next + b.len()].copy_from_slice(&r);
            bands += 1;
            next += b.len();
        }
        self.end_frame();
        self.begin_frame();
        // Re-evaluating the missing tiles could cache a result from incomplete inputs.
        self.stats.out_of_memory = dropped as u32;
        self.last_fit = Some((bands, dropped, self.stats.out_of_memory));
        for k in whole.iter().flatten() {
            self.pinned.remove(k);
        }
        if added {
            self.pinned.remove(&key);
        }
        fitted
    }

    /// The viewer's side of `prepare_exact`: the inputs of the steps upstream of `root` that work
    /// on the whole image (Digital Film, Physical Flare), computed at `level` in batches and
    /// pinned. Returns the keys it pinned (empty: no such step, or a batch that does not fit).
    /// Called between frames; leaves none open.
    fn prepare_whole_inputs(&mut self, root: usize, level: u32) -> Vec<u64> {
        let mut order = Vec::new();
        let mut seen = HashSet::new();
        let mut stack = vec![root];
        while let Some(n) = stack.pop() {
            if !seen.insert(n) {
                continue;
            }
            // a DiskCache served from its files: what is above it is not computed
            if n != root && self.node_cache_serves(n, RGBA, level) {
                continue;
            }
            if let Some(nd) = self.graph.get(n) {
                if !nd.disabled && matches!(nd.kind, NodeKind::DigitalFilm(_) | NodeKind::PhysicalFlare(_)) {
                    if let Some(inp) = nd.inputs.get(nd.kind.passthrough_input()).copied().flatten() {
                        order.push(inp);
                    }
                }
                stack.extend(nd.inputs.iter().flatten().copied());
            }
        }
        let mut pins = Vec::new();
        // the furthest upstream first: a film below another is then found in the cache
        for inp in order.into_iter().rev() {
            let key = layer_hash(self.graph.get(self.computing_node(inp)).map(|n| n.hash).unwrap_or(0), RGBA);
            if self.pinned.contains(&key) {
                continue;
            }
            match self.prepare_full_input(inp, level) {
                Ok(()) => pins.push(key),
                Err(_) => {
                    self.pinned.remove(&key);
                    for k in &pins {
                        self.pinned.remove(k);
                    }
                    return Vec::new();
                }
            }
        }
        pins
    }

    /// Exact export: the whole image of `inp` at `level` (0, full resolution, for the export)
    /// computed in batches and kept in video memory until the end of the export (or of the
    /// viewer's frame, `prepare_whole_inputs`).
    fn prepare_full_input(&mut self, inp: usize, level: u32) -> anyhow::Result<()> {
        let src = self.computing_node(inp);
        self.pinned.insert(layer_hash(self.graph.get(src).map(|n| n.hash).unwrap_or(0), RGBA));
        let (w, h) = self.graph.size(inp, &self.sources);
        let (lw, lh) = level_size(w, h, level);
        let (gx, gy) = tile_grid(lw, lh);
        let tiles: Vec<TileCoord> = (0..gy).flat_map(|ty| (0..gx).map(move |tx| TileCoord { tx, ty })).collect();
        let (mut next, mut band) = (0, 64);
        while next < tiles.len() {
            let b = &tiles[next..(next + band).min(tiles.len())];
            self.begin_frame();
            let mut r = self.eval(inp, RGBA, level, b);
            if self.stats.out_of_memory > 0 {
                r = self.eval_on(inp, RGBA, level, b).unwrap_or(r);
            }
            self.end_frame();
            if r.iter().any(|x| x[0] == NONE) || self.stats.out_of_memory > 0 {
                self.discard_frame();
                if band == 1 {
                    anyhow::bail!("not enough video memory to prepare the export");
                }
                band = (band / 2).max(1);
                continue;
            }
            next += b.len();
        }
        Ok(())
    }

    /// End of an exact export: the prepared tiles become ordinary tiles again.
    pub fn unpin_all(&mut self) {
        self.pinned.clear();
    }

    /// The tile keys an exact export keeps until its end (`prepare_exact`), sorted: what is
    /// prepared, for checks.
    pub fn pinned_keys(&self) -> Vec<u64> {
        let mut v: Vec<u64> = self.pinned.iter().copied().collect();
        v.sort_unstable();
        v
    }

    /// Writes data into the aux buffer (read by the kernels); returns the offset in words.
    #[track_caller]
    fn push_aux(&mut self, data: &[u32]) -> Option<u32> {
        let bytes = (data.len() * 4) as u64;
        if std::env::var_os("ADAM_AUX_TRACE").is_some() {
            eprintln!("aux {} KB at {} (filled {} MB)", bytes >> 10, std::panic::Location::caller(), self.aux_off >> 20);
        }
        if self.aux_off + bytes > AUX_BYTES {
            if bytes > AUX_BYTES {
                eprintln!("aux data too big ({} KB) at {}", bytes >> 10, std::panic::Location::caller());
                return None;
            }
            // full: the already recorded work is sent to the card, the buffer restarts from zero
            self.aux_restart();
        }
        let base = (self.aux_off / 4) as u32;
        self.queue.write_buffer(&self.aux_buf, self.aux_off, bytemuck::cast_slice(data));
        self.aux_off += bytes;
        Some(base)
    }

    /// Like `push_aux`, for a shared table: uploaded only once per frame.
    #[track_caller]
    pub(crate) fn push_aux_shared(&mut self, data: &Arc<Vec<u32>>) -> Option<u32> {
        let key = Arc::as_ptr(data) as usize;
        if let Some((off, _)) = self.aux_shared.get(&key) {
            return Some(*off);
        }
        let off = self.push_aux(data)?;
        self.aux_shared.insert(key, (off, data.clone()));
        Some(off)
    }

    /// Places meshes in the geo buffer (they stay there while used): word offset of each. When
    /// they do not fit after those already there, the buffer restarts with just these (grown if
    /// needed, the recorded work submitted first). None beyond what the card accepts.
    pub(crate) fn geo_upload(&mut self, data: &[Arc<Vec<u32>>]) -> Option<Vec<u32>> {
        let key = |d: &Arc<Vec<u32>>| Arc::as_ptr(d) as usize;
        let missing: u64 = data.iter().filter(|d| !self.geo_place.contains_key(&key(d))).map(|d| d.len() as u64 * 4).sum();
        if missing > 0 && self.geo_off + missing > self.geo_buf.size() {
            let need: u64 = data.iter().map(|d| d.len() as u64 * 4).sum();
            let lim = self.device.limits();
            let max = storage_view_max(&self.device.adapter_info(), lim.max_storage_buffer_binding_size.min(lim.max_buffer_size), u64::MAX) & !3;
            if need > max {
                return None;
            }
            self.flush();
            self.geo_place.clear();
            self.geo_off = 0;
            if need > self.geo_buf.size() {
                // room for growth: a piece added next does not reallocate everything
                let size = (need + need / 4).next_multiple_of(1 << 20).min(max);
                let map = if self.natives.is_empty() { wgpu::BufferUsages::empty() } else { wgpu::BufferUsages::MAP_READ };
                self.geo_buf = geo_buffer(&self.device, size, map);
                self.bind_full_pool();
            }
        }
        let mut out = Vec::with_capacity(data.len());
        for d in data {
            if let Some((off, _)) = self.geo_place.get(&key(d)) {
                out.push(*off);
                continue;
            }
            let off = (self.geo_off / 4) as u32;
            self.queue.write_buffer(&self.geo_buf, self.geo_off, bytemuck::cast_slice(d));
            self.geo_off += d.len() as u64 * 4;
            self.geo_place.insert(key(d), (off, d.clone()));
            out.push(off);
        }
        Some(out)
    }

    /// Reserves `bytes` at once in the aux buffer for a node that writes several blocks to it:
    /// if room is short, the work is submitted first (the node's blocks stay together).
    pub(crate) fn aux_reserve(&mut self, bytes: u64) {
        if self.aux_off + bytes > AUX_BYTES {
            self.aux_restart();
        }
    }

    /// Aux buffer full: submit the work, then the buffer restarts from zero.
    fn aux_restart(&mut self) {
        self.flush();
        self.aux_off = 0;
        self.aux_shared.clear();
    }

    /// Gaussian blur of the rgba of node `inp` (`size` = full width at half maximum in
    /// full-resolution pixels, like the Blur node, same two passes), for `tiles` at `level`.
    /// Cached under the input's fingerprint and the size: Grades sharing an input share it.
    fn blur_input(&mut self, inp: usize, size: f32, level: u32, tiles: &[TileCoord]) -> Vec<TileRef> {
        let (w, h) = self.graph.size(inp, &self.sources);
        let (lw, lh) = level_size(w, h, level);
        let (gx, gy) = tile_grid(lw, lh);
        let in_hash = self.graph.get(inp).map(|n| n.hash).unwrap_or(0);
        let hash = hash_words(&[in_hash, 0x626c_7572_5f69_6e70, size.to_bits() as u64]);
        let key_of = |t: TileCoord| TileKey { hash, level, tx: t.tx, ty: t.ty, part: 0 };
        let mut out = vec![NO_TILE; tiles.len()];
        let mut missing = Vec::new();
        for (i, t) in tiles.iter().enumerate() {
            match self.lookup(key_of(*t), false) {
                Some(r) => out[i] = r,
                None if t.tx < gx && t.ty < gy => missing.push((i, *t)),
                None => {}
            }
        }
        if missing.is_empty() {
            return out;
        }
        let miss_tiles: Vec<TileCoord> = missing.iter().map(|(_, t)| *t).collect();
        let mut p = [0.0f32; 16];
        p[0] = size / FWHM_PER_SIGMA / (1u32 << level) as f32;
        let in_set = Self::dilate(&miss_tiles, gx, gy, 1, 1);
        let in_map = self.eval_map(inp, RGBA, level, &in_set);
        let tmp_hash = hash ^ 0x9E37_79B9_7F4A_7C15;
        let tmp_set = Self::dilate(&miss_tiles, gx, gy, 0, 1);
        let mut tmp_map = HashMap::new();
        let mut jobs = Vec::new();
        for t in &tmp_set {
            let key = TileKey { hash: tmp_hash, level, tx: t.tx, ty: t.ty, part: 0 };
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
        let mut jobs = Vec::with_capacity(missing.len());
        for (i, t) in &missing {
            let Some(r) = self.alloc_ref(key_of(*t), false) else { continue };
            let mut j = Job::new(r[0], level, *t, lw, lh, p);
            j.p[1] = 1.0;
            j.a = Self::neighborhood(&tmp_map, *t, false, true);
            jobs.push(j);
            out[*i] = r;
        }
        self.dispatch(Kernel::Blur, &jobs);
        out
    }

    /// Black tiles (transparent) of node `n`'s image at `level`, in its format, computed as a
    /// Constant's are: for a node that shows nothing at this frame.
    fn black_tiles(&mut self, n: usize, level: u32, tiles: &[TileCoord]) -> Vec<TileRef> {
        let hash = layer_hash(self.graph.get(n).map_or(0, |x| x.hash), "black");
        let (w, h) = self.graph.size(n, &self.sources);
        let (lw, lh) = level_size(w, h, level);
        let (gx, gy) = tile_grid(lw, lh);
        let mut out = vec![NO_TILE; tiles.len()];
        let mut jobs = Vec::new();
        for (i, t) in tiles.iter().enumerate() {
            // (outside the format: empty, as any node's)
            if t.tx >= gx || t.ty >= gy {
                continue;
            }
            let key = TileKey { hash, level, tx: t.tx, ty: t.ty, part: 0 };
            if let Some(r) = self.lookup(key, false) {
                out[i] = r;
                continue;
            }
            let Some(r) = self.alloc_ref(key, false) else { continue };
            jobs.push(Job::new(r[0], level, *t, lw, lh, [0.0; 16]));
            out[i] = r;
        }
        if !jobs.is_empty() {
            self.dispatch(Kernel::Fill, &jobs);
        }
        out
    }

    /// The key of the undeveloped photosites of a Read that develops its RAW: the Read's own
    /// key without its development settings, so that changing them develops the same tiles again
    /// rather than reading them again.
    fn read_quads_hash(&self, node: &Node) -> u64 {
        let mut kind = node.kind.clone();
        if let NodeKind::Read { raw, .. } = &mut kind {
            *raw = None;
        }
        let mut h = blake3::Hasher::new();
        h.update(b"raw quads");
        hash_ser::feed(&mut h, &kind);
        h.update(bytemuck::bytes_of(&node.params));
        if let NodeKind::Read { source, .. } = kind {
            if let Some(s) = self.sources.get(source) {
                h.update(s.name.as_bytes());
                h.update(s.file_stamp.as_bytes());
            }
        }
        u64::from_le_bytes(h.finalize().as_bytes()[..8].try_into().unwrap())
    }

    /// The key of the pixels of an EXR as they are in the file: the Read's without its colour
    /// space, so that another choice converts the same tiles again.
    fn read_exr_hash(&self, node: &Node) -> u64 {
        let mut n = node.clone();
        n.kind.set_exr_space("");
        self.read_quads_hash(&n) ^ 0x6578_7220_6669_6c65
    }

    /// The colour layer `layer` of Read `n` through `m` (its EXR's space to ACEScg).
    #[allow(clippy::too_many_arguments)]
    fn exr_convert(&mut self, m: &[[f32; 3]; 3], n: usize, layer: &str, float: bool, level: u32, (lw, lh): (u32, u32), missing: &[(usize, TileCoord)], key_of: &dyn Fn(TileCoord) -> TileKey, out: &mut [TileRef]) {
        let tiles: Vec<TileCoord> = missing.iter().map(|(_, t)| *t).collect();
        self.exr_file.insert(n);
        let mut ins = self.eval(n, layer, level, &tiles);
        self.exr_file.remove(&n);
        if float {
            // 32-bit: to half first, as a Shuffle does
            let mut jobs = Vec::with_capacity(tiles.len());
            for (t, s) in tiles.iter().zip(ins.iter_mut()) {
                let mut key = key_of(*t);
                key.hash ^= 0x6861_6c66;
                let Some(r) = self.alloc_ref(key, false) else {
                    *s = NO_TILE;
                    continue;
                };
                let mut j = Job::new(r[0], level, *t, lw, lh, [0.0; 16]);
                (j.a[0], j.a[1]) = (s[0], s[1]);
                jobs.push(j);
                *s = r;
            }
            self.dispatch(Kernel::ToHalf, &jobs);
        }
        // the matrix kernel, on every channel, without a mask
        let mut p = [0.0f32; 16];
        for (k, v) in m.iter().flatten().enumerate() {
            p[k] = *v;
        }
        p[9] = 1.0;
        p[12..15].fill(1.0);
        let mut jobs = Vec::with_capacity(missing.len());
        for ((i, t), s) in missing.iter().zip(ins) {
            let Some(r) = self.alloc_ref(key_of(*t), false) else { continue };
            let mut j = Job::new(r[0], level, *t, lw, lh, p);
            j.a[4] = s[0];
            jobs.push(j);
            out[*i] = r;
        }
        self.dispatch(Kernel::HueShift, &jobs);
    }

    /// Evaluates `tiles` of layer `layer` of node `n` at level `level`.
    pub fn eval(&mut self, n: usize, layer: &str, level: u32, tiles: &[TileCoord]) -> Vec<TileRef> {
        self.eval_need(n, layer, level, tiles, None)
    }

    /// `eval` of only the pixels `need` of each tile (absolute pixels of the level, one rectangle a
    /// tile; None: the whole tiles). A node that can (`region_reach`) then reads only what those
    /// pixels need of its inputs; its tiles' other pixels are left undefined and the tiles are
    /// kept apart in the cache (a key of their own), never given for a whole tile. A node that
    /// cannot computes its tiles whole, as `eval`.
    pub(crate) fn eval_need(&mut self, n: usize, layer: &str, level: u32, tiles: &[TileCoord], need: Option<&[Rect]>) -> Vec<TileRef> {
        // A layered image can have hundreds of Merges on one path. Return from the
        // large eval_node before visiting each input. Keep the same depth-first order
        // (A, B, mask, blend), tile ownership and plan lifetimes as a recursive call.
        struct Frame {
            merge: PendingMerge,
            depth: usize,
            out: Vec<TileRef>,
            slot: usize,
            inputs: [Vec<TileRef>; 3],
        }
        let mut waiting = Vec::<Frame>::new();
        let mut current = n;
        'visit: loop {
            let mut depth = self.plans.len();
            // the evaluated node signs the tiles it allocates (stale when it changes)
            self.eval_stack.push(self.graph.get(current).map_or(0, |x| x.hash));
            self.last_call += 1;
            self.eval_calls.push(self.last_call);
            let (request, need) = match waiting.last() {
                Some(f) => (f.merge.tiles.as_slice(), None),
                None => (tiles, need),
            };
            let mut pending = None;
            let mut out = self.eval_node(current, layer, level, request, need, &mut pending);
            if let Some(merge) = pending {
                current = merge.a;
                waiting.push(Frame { merge, depth, out, slot: 0, inputs: Default::default() });
                continue;
            }
            loop {
                self.eval_stack.pop();
                self.eval_calls.pop();
                self.plans.truncate(depth);
                let Some(f) = waiting.last_mut() else { return out };
                f.inputs[f.slot] = out;
                if let (0, Some(b)) = (f.slot, f.merge.b) {
                    f.slot = 1;
                    current = b;
                    continue 'visit;
                }
                if let (0 | 1, Some(m)) = (f.slot, f.merge.mask) {
                    if f.merge.mask_ch.is_default() {
                        f.slot = 2;
                        current = m;
                        continue 'visit;
                    }
                    f.inputs[2] = self.eval_mask(&f.merge.mask_ch, m, level, &f.merge.tiles);
                }
                let f = waiting.pop().unwrap();
                depth = f.depth;
                out = f.out;
                self.finish_merge(&f.merge, level, &f.inputs, &mut out);
            }
        }
    }

    fn finish_merge(&mut self, merge: &PendingMerge, level: u32, [a, b, mask]: &[Vec<TileRef>; 3], out: &mut [TileRef]) {
        let (lw, lh) = merge.size;
        let mut jobs = Vec::with_capacity(merge.tiles.len());
        for (q, (&t, &(i, key))) in merge.tiles.iter().zip(&merge.keys).enumerate() {
            let Some(r) = self.alloc_ref(key, false) else { continue };
            let mut j = Job::new(r[0], level, t, lw, lh, merge.params);
            j.a[4] = a[q][0];
            // B absent: merge onto transparent black, still applying the mask and mix.
            j.b[4] = b.get(q).map_or(NONE, |r| r[0]);
            j.a[0] = mask.get(q).map_or(NONE, |r| r[0]);
            jobs.push(j);
            out[i] = r;
        }
        self.dispatch(Kernel::Merge, &jobs);
    }

    fn eval_node(
        &mut self,
        n: usize,
        layer: &str,
        level: u32,
        tiles: &[TileCoord],
        need: Option<&[Rect]>,
        pending: &mut Option<PendingMerge>,
    ) -> Vec<TileRef> {
        let Some(mut node) = self.graph.get(n).cloned() else { return vec![NO_TILE; tiles.len()] };
        let pass_input = node.inputs.get(node.kind.passthrough_input()).copied().flatten();

        // TimeOffset: the input at another frame, every layer (routing, nothing computed)
        if let NodeKind::TimeOffset { offset } = node.kind {
            let Some(i) = pass_input else { return vec![NO_TILE; tiles.len()] };
            if node.disabled || offset == 0 {
                return self.eval(i, layer, level, tiles);
            }
            // (held at the 32-bit limits: wrapped around, a frame before the input's range was
            // taken for one far after it)
            let f = self.graph.frame.saturating_sub(offset);
            return self.eval_at_routed(i, layer, level, tiles, f, Some(n)).0;
        }
        // OneView, ShuffleViews: the input in another view, every layer (routing, like TimeOffset)
        if let Some(v) = views::source_view(&node.kind, self.graph.current_view()) {
            let Some(i) = pass_input else { return vec![NO_TILE; tiles.len()] };
            if node.disabled || self.graph.views.is_empty() || v.eq_ignore_ascii_case(self.graph.current_view()) {
                return self.eval(i, layer, level, tiles);
            }
            return self.eval_in_view(i, layer, level, tiles, &v);
        }
        // FrameHold, FrameRange: the input at another frame, every layer (routing, like TimeOffset)
        if matches!(node.kind, NodeKind::FrameHold(_) | NodeKind::FrameRange(_)) {
            let Some(i) = pass_input else { return vec![NO_TILE; tiles.len()] };
            let f = match &node.kind {
                _ if node.disabled => Some(self.graph.frame),
                NodeKind::FrameHold(fp) => {
                    let first = if fp.first_of_input { self.frame_range_of(i).map(|r| r.0) } else { None };
                    Some(fp.source_frame(self.graph.frame, first))
                }
                NodeKind::FrameRange(rp) => rp.source_frame(self.graph.frame),
                _ => Some(self.graph.frame),
            };
            return match f {
                Some(f) => self.eval_at(i, layer, level, tiles, f).0,
                // black outside a FrameRange's range: computed black tiles for the image (with no
                // tile, a render took the frame for a lack of video memory and stopped)
                None if layer == RGBA => self.black_tiles(n, level, tiles),
                None => vec![NO_TILE; tiles.len()],
            };
        }

        // Auto Cryptomatte: its Cryptomatte layers read from the frame's file like a Read's (black
        // until analysed), every other layer from the input
        if let NodeKind::AiCryptomatte(_) = node.kind {
            if node.disabled || !aicrypto::is_aicrypto_layer(layer) {
                return match pass_input {
                    Some(i) => self.eval(i, layer, level, tiles),
                    None => vec![NO_TILE; tiles.len()],
                };
            }
            match self.aicrypto_source(n) {
                Some(src) => node.kind = NodeKind::read_as_is(src, String::new()),
                None => return vec![NO_TILE; tiles.len()],
            }
        }
        // Add-on Task: its result on disk is read like a Read's frames; until then input A passes
        // through (every layer, nothing computed)
        if let NodeKind::Workflow(_) = node.kind {
            match if node.disabled { None } else { self.workflow_served_source(n) } {
                Some(src) => node.kind = NodeKind::read_as_is(src, String::new()),
                None => {
                    return match pass_input {
                        Some(i) => self.eval(i, layer, level, tiles),
                        None => vec![NO_TILE; tiles.len()],
                    }
                }
            }
        }

        // a Read that develops its camera RAW: its image is the development of its own photosites,
        // which it gives (under their own key, the development settings left out) to `raw_develop`
        let quads = self.raw_quads.contains(&n);
        let develop = match &node.kind {
            NodeKind::Read { source, raw: Some(rp), .. } if !quads && layer == RGBA => self.sources.get(*source).and_then(|s| {
                let mut rp = rp.clone();
                // demosaiced by the Gear demosaicing: its burnt highlights rebuilt above the
                // sensor's white, never cut
                if raw_gear::rebuilt_highlights(s) {
                    rp.highlights = "none".into();
                }
                s.raw.clone().map(|m| (rp, m))
            }),
            _ => None,
        };

        // an EXR in another colour space: its colour layers go through a matrix, from the file's
        // pixels (which the Read gives under a key of their own)
        let exr_file = self.exr_file.contains(&n);
        let convert = match &node.kind {
            NodeKind::Read { source, exr_space, .. } if !exr_file => self.sources.get(*source).and_then(|s| s.exr_matrix(exr_space, layer)),
            _ => None,
        };

        // compute-free routing: unprocessed layers, disabled node
        let is_read = matches!(node.kind, NodeKind::Read { .. });
        // (a Card, Scene, Axis or Project viewed as an image shows its first input)
        // (an unknown node, from a newer Gear Comp, shows its first input)
        let is_route = matches!(node.kind, NodeKind::Write { .. } | NodeKind::Dot | NodeKind::Card(_) | NodeKind::Scene | NodeKind::Axis(_) | NodeKind::Project(_) | NodeKind::ReadGeo(_) | NodeKind::PositionToPoints(_) | NodeKind::Switch(_) | NodeKind::JoinViews(_) | NodeKind::CameraTracker(_) | NodeKind::Measure(_) | NodeKind::Unknown { .. })
            // a group, its Input and Output nodes: what their passthrough input brings
            || node.kind.is_group_route()
            // a DiskCache bypassed (or off): its input, live
            || (matches!(node.kind, NodeKind::DiskCache(_)) && self.node_cache_live(n));
        // Remove: effect on this layer (as it arrives from the input)
        let remove_effect = match (&node.kind, pass_input) {
            (NodeKind::Remove(rp), Some(i)) => self.graph.layers(i, &self.sources).iter().find(|l| l.name == layer).map(|l| rp.effect(l)),
            _ => None,
        };
        let handles = match &node.kind {
            NodeKind::HardShuffle(hp) => hp.map_for(layer).is_some(),
            NodeKind::Remove(_) => remove_effect.as_ref().is_some_and(|e| *e != RemoveEffect::Keep),
            NodeKind::Render3D(_) => geo3d::r3_pass(layer).is_some(),
            NodeKind::VectorGenerator(_) => layer == "forward",
            NodeKind::Premult(pp) | NodeKind::Unpremult(pp) => pp.handles(layer),
            // Light Mix "all passes": its light passes and the passes summing them
            NodeKind::LightMix(lp) => layer == RGBA || lp.layer_gains(layer).is_some(),
            NodeKind::Merge if merge_all_layers(&node.params) && layer != RGBA => {
                node.inputs.first().copied().flatten().is_some_and(|a| self.graph.layers(a, &self.sources).iter().any(|l| l.name == layer))
            }
            // DiskCache: every layer, each in a file of its own
            NodeKind::DiskCache(_) => true,
            // Z Merge: its depth layer holds the nearer depth
            NodeKind::ZMerge(zp) => layer == RGBA || layer == zp.depth_b,
            _ => layer == RGBA,
        };
        if !is_read && (!handles || node.disabled || is_route) {
            return match pass_input {
                Some(i) => self.eval_need(i, layer, level, tiles, need),
                None => vec![NO_TILE; tiles.len()],
            };
        }
        // Remove: layer removed entirely → black (rgba: computed black tiles, the image must exist)
        if remove_effect == Some(RemoveEffect::Drop) && layer != RGBA {
            return vec![NO_TILE; tiles.len()];
        }
        // Shuffle of a half layer: pure routing
        if let NodeKind::Shuffle { layer: src } = &node.kind {
            // none: black
            if src.is_empty() {
                return vec![NO_TILE; tiles.len()];
            }
            let Some(i) = pass_input else { return vec![NO_TILE; tiles.len()] };
            if !self.layer_is_float(i, src) {
                return self.eval(i, src, level, tiles);
            }
        }

        let float_out = match &node.kind {
            _ if develop.is_some() || convert.is_some() => false,
            NodeKind::Read { source, .. } => self.sources[*source].layers.iter().find(|l| l.name == layer).map(|l| l.float).unwrap_or(false),
            NodeKind::HardShuffle(_) | NodeKind::Remove(_) => self.layer_is_float(n, layer),
            // Premult / Unpremult of another layer: in that layer's format
            NodeKind::Premult(_) | NodeKind::Unpremult(_) => layer != RGBA && self.layer_is_float(n, layer),
            NodeKind::Render3D(_) => layer != RGBA,
            NodeKind::VectorGenerator(_) => true,
            NodeKind::Merge | NodeKind::ZMerge(_) => layer != RGBA && self.layer_is_float(n, layer),
            NodeKind::LightMix(_) => layer != RGBA && self.layer_is_float(n, layer),
            NodeKind::DiskCache(_) => self.layer_is_float(n, layer),
            _ => false,
        };
        // mask node with a connected mask: its own result is an intermediate step
        let premask = self.no_mask.contains(&n);
        let paint_only = self.paint_only == Some(n) && !self.exact && matches!(node.kind, NodeKind::RotoPaint { .. });
        // Exact renders pin whole images by their node hash.
        let paint = self.graph.tile_inputs.get(&n).filter(|_| !self.exact);
        let node_hash = if quads {
            self.read_quads_hash(&node)
        } else if exr_file {
            self.read_exr_hash(&node)
        } else {
            paint.map_or(node.hash, |t| t.0)
        };
        let hash = layer_hash(node_hash, layer) ^ if premask { 0x6d61_736b_0000_0001 } else { 0 } ^ if paint_only { 0x7061_696e_745f_6f6e } else { 0 };
        let mem: Vec<_> = paint.into_iter().flat_map(|(_, ids)| ids).filter_map(|&i| self.sources.get(i).cloned()).collect();
        let (w, h) = match &node.kind {
            // the photosites of a Read that develops them: the source's quads
            NodeKind::Read { source, .. } if quads => self.sources.get(*source).map(|s| (s.width, s.height)).unwrap_or((1, 1)),
            _ => self.graph.size(n, &self.sources),
        };
        let (lw, lh) = level_size(w, h, level);
        let (gx, gy) = tile_grid(lw, lh);
        let full_of = |t: TileCoord| {
            let hash = mem.iter().fold(hash, |h, s| hash_words(&[h, s.memory_tile_key(level, t).unwrap_or_default()]));
            TileKey { hash, level, tx: t.tx, ty: t.ty, part: 0 }
        };
        // A whole tile serves any part of it. Plan the inputs only on a miss.
        let mut out = vec![NO_TILE; tiles.len()];
        let mut missing = Vec::new();
        for (i, &t) in tiles.iter().enumerate() {
            if let Some(r) = self.lookup(full_of(t), float_out) {
                out[i] = r;
                self.stats.cache_hits += 1;
            } else if t.tx < gx && t.ty < gy {
                missing.push((i, t));
            }
        }
        if missing.is_empty() {
            return out;
        }

        // A whole-tile node can start another chain of partial reads.
        let planned = self.plans.last().is_some_and(|(l, p)| *l == level && p.contains_key(&n));
        if !planned && layer == RGBA && !self.whole_tiles && self.plan_edges(n, level).is_some() {
            self.plans.push((level, self.plan_needs(n, level, tiles, need)));
        }
        // computed in part (`eval_need`): the tiles asked for only some of their pixels, by a
        // node that can (its other pixels left undefined), under keys of their own
        let mask_combined = !premask && node.kind.combines_mask() && node.inputs.get(1).copied().flatten().is_some();
        let reach = if layer == RGBA && !float_out && !premask && !paint_only && !mask_combined { self.region_reach(n, &node, level) } else { None };
        // (each tile's part as planned for all its readers, `plan_needs`, the part asked included)
        let planned = match self.plans.last() {
            Some((pl, p)) if *pl == level => p.get(&n),
            _ => None,
        };
        let part: HashMap<TileCoord, Rect> = match (reach, need, planned) {
            (_, _, Some(Footprint::Whole)) => HashMap::new(),
            (Some(_), Some(nd), plan) => tiles
                .iter()
                .zip(nd)
                .filter_map(|(t, r)| {
                    let p = match plan {
                        Some(Footprint::Area(q)) => {
                            // A separate read (e.g. a probe) may lie outside the planned tiles.
                            let [x, y, right, bottom] = Self::tile_rect(*t, lw, lh);
                            if q[0] < right && q[1] < bottom && q[2] > x && q[3] > y { union_rect(q, r) } else { *r }
                        }
                        Some(Footprint::Sparse(m)) => m.get(t).map_or(*r, |q| union_rect(q, r)),
                        _ => *r,
                    };
                    Self::part_in(*t, &p, lw, lh).map(|p| (*t, p))
                })
                .collect(),
            _ => HashMap::new(),
        };
        let key_of = |t: TileCoord| {
            let k = full_of(t);
            match part.get(&t) {
                Some(r) => TileKey { hash: k.hash ^ need_salt(r), ..k },
                None => k,
            }
        };
        if !part.is_empty() {
            missing.retain(|&(i, t)| {
                if part.contains_key(&t) {
                    if let Some(r) = self.lookup(key_of(t), float_out) {
                        out[i] = r;
                        self.stats.cache_hits += 1;
                        return false;
                    }
                }
                true
            });
            if missing.is_empty() {
                return out;
            }
        }
        let miss_tiles: Vec<TileCoord> = missing.iter().map(|(_, t)| *t).collect();

        // DiskCache: its frame on disk, else its input (node_cache.rs)
        if let NodeKind::DiskCache(_) = &node.kind {
            self.node_cache_eval(n, &node, layer, level, float_out, &missing, &key_of, &mut out);
            return out;
        }

        // OFX, add-ons: the whole frame, rendered in another process (ofx_node.rs)
        if let NodeKind::Ofx(op) | NodeKind::Addon(op) = &node.kind {
            let op = op.clone();
            self.ofx_eval(n, &node, &op, level, &missing, &key_of, &mut out, pass_input);
            return out;
        }

        // mask connected to a mask node: own result, then combination with the mask
        if !premask && node.kind.combines_mask() {
            if let Some(mk) = node.inputs.get(1).copied().flatten() {
                self.no_mask.insert(n);
                let own = self.eval(n, layer, level, &miss_tiles);
                self.no_mask.remove(&n);
                let masks = self.eval_mask(&node.mask_ch, mk, level, &miss_tiles);
                let mut p = [0.0f32; 16];
                p[0] = node.params[MASK_MODE];
                let mut jobs = Vec::with_capacity(missing.len());
                for (((i, t), s), mm) in missing.iter().zip(own).zip(masks) {
                    let Some(r) = self.alloc_ref(key_of(*t), false) else { continue };
                    let mut j = Job::new(r[0], level, *t, lw, lh, p);
                    j.a[4] = s[0];
                    j.b[4] = mm[0];
                    jobs.push(j);
                    out[*i] = r;
                }
                self.dispatch(Kernel::MaskCombine, &jobs);
                return out;
            }
        }

        if let Some((rp, meta)) = develop {
            self.raw_quads.insert(n);
            self.raw_develop(&rp, &meta, n, level, &missing, &key_of, &mut out);
            self.raw_quads.remove(&n);
            return out;
        }

        if let (Some(m), NodeKind::Read { source, .. }) = (convert, &node.kind) {
            let float = self.sources[*source].layers.iter().any(|l| l.name == layer && l.float);
            self.exr_convert(&m, n, layer, float, level, (lw, lh), &missing, &key_of, &mut out);
            return out;
        }

        let fill = |engine: &mut Self, color: [f32; 4], out: &mut [TileRef]| {
            let mut jobs = Vec::with_capacity(missing.len());
            let mut p = [0.0f32; 16];
            p[..4].copy_from_slice(&color);
            for (i, t) in &missing {
                let Some(r) = engine.alloc_ref(key_of(*t), false) else { continue };
                jobs.push(Job::new(r[0], level, *t, lw, lh, p));
                out[*i] = r;
            }
            engine.dispatch(Kernel::Fill, &jobs);
        };
        match node.kind {
            NodeKind::Read { source, .. } => {
                let Some(li) = self.sources[source].layer_index(layer) else { return out };
                // Each black frame keeps its own name and format. Loading a layer
                // for it would also keep a full image of zeros per frame: these
                // stand-ins are not part of the sequence cache. Fill just the
                // requested tiles, at their own level, with the Read's keys.
                if self.sources[source].is_missing() && !float_out {
                    fill(self, [0.0; 4], &mut out);
                    return out;
                }
                let frame = self.frame;
                let pyr_ok = level >= 1 && !self.exact && self.cpu_pyramid;
                let u = self.layer_use.entry((source, li)).or_insert((0, 0));
                if pyr_ok {
                    u.1 = frame;
                }
                // full resolution: level 0, exact export, or float sampling
                if !pyr_ok || float_out {
                    u.0 = frame;
                }
                // sequence frame viewed at half resolution or less: the proxy (level 1) is uploaded
                // as is, without ever loading full resolution (never for exact export)
                let proxy = if self.sources[source].is_seq() && level >= 1 && !self.exact {
                    let t_load = std::time::Instant::now();
                    let p = self.ensure_proxy(source, li);
                    self.stats.load_us += t_load.elapsed().as_micros() as u64;
                    if std::env::var_os("ADAM_PROF").is_some() && t_load.elapsed().as_millis() > 2 {
                        eprintln!("ensure_proxy {} {}: {:.1} ms", self.sources[source].name, layer, t_load.elapsed().as_secs_f64() * 1e3);
                    }
                    p
                } else {
                    None
                };
                // reduced levels: directly from the CPU pyramid (never for exact export)
                let pyr = if level >= 1 && !self.exact && self.cpu_pyramid {
                    let t_load = std::time::Instant::now();
                    let p = self.pyramid_level(source, li, level);
                    self.stats.load_us += t_load.elapsed().as_micros() as u64;
                    if std::env::var_os("ADAM_PROF").is_some() && t_load.elapsed().as_millis() > 2 {
                        eprintln!("pyramid {} {} level {level}: {:.1} ms", self.sources[source].name, layer, t_load.elapsed().as_secs_f64() * 1e3);
                    }
                    p
                } else {
                    None
                };
                if let Some(data) = pyr.or(if level == 1 { proxy.clone() } else { None }) {
                    let t_up = std::time::Instant::now();
                    let mut items: Vec<(u32, &[u32])> = Vec::with_capacity(missing.len() * 2);
                    for (i, t) in &missing {
                        let Some(r) = self.alloc_ref(key_of(*t), float_out) else { continue };
                        let words = data.tile(*t);
                        items.push((r[0], &words[..SLOT_U32 as usize]));
                        if float_out {
                            items.push((r[1], &words[SLOT_U32 as usize..]));
                        }
                        out[*i] = r;
                        self.stats.uploads += 1;
                    }
                    self.upload_batch(&items);
                    self.stats.upload_us += t_up.elapsed().as_micros() as u64;
                    return out;
                }
                if level > 0 && float_out {
                    // Float data: point sampling directly from RAM
                    // (no need for level 0 in VRAM, the IDs stay exact).
                    // (from the proxy for a sequence frame: same pixel, one level lower)
                    use rayon::prelude::*;
                    let (data, step, bw, bh) = match &proxy {
                        Some(p) => {
                            let (pw, ph) = level_size(w, h, 1);
                            (p.clone(), 1usize << (level - 1), pw as usize, ph as usize)
                        }
                        None => {
                            self.ensure_layer(source, li);
                            (self.sources[source].layer(li), 1usize << level, w as usize, h as usize)
                        }
                    };
                    let t = TILE as usize;
                    let slot = SLOT_U32 as usize;
                    let built: Vec<Vec<u32>> = miss_tiles
                        .par_iter()
                        .map(|tc| {
                            let mut words = vec![0u32; 2 * slot];
                            for py in 0..t {
                                let sy = (tc.ty as usize * t + py) * step;
                                if sy >= bh {
                                    break;
                                }
                                for px in 0..t {
                                    let sx = (tc.tx as usize * t + px) * step;
                                    if sx >= bw {
                                        break;
                                    }
                                    let src = data.tile(TileCoord { tx: (sx / t) as u32, ty: (sy / t) as u32 });
                                    let si = ((sy % t) * t + (sx % t)) * 2;
                                    let di = (py * t + px) * 2;
                                    words[di] = src[si];
                                    words[di + 1] = src[si + 1];
                                    words[slot + di] = src[slot + si];
                                    words[slot + di + 1] = src[slot + si + 1];
                                }
                            }
                            words
                        })
                        .collect();
                    for ((i, t), words) in missing.iter().zip(built) {
                        let Some(r) = self.alloc_ref(key_of(*t), true) else { continue };
                        self.write_slot(r[0], &words[..slot]);
                        self.write_slot(r[1], &words[slot..]);
                        out[*i] = r;
                        self.stats.uploads += 1;
                    }
                    return out;
                }
                if level == 0 {
                    let t_load = std::time::Instant::now();
                    self.ensure_layer(source, li);
                    let data = self.sources[source].layer(li);
                    self.stats.load_us += t_load.elapsed().as_micros() as u64;
                    if std::env::var_os("ADAM_PROF").is_some() && t_load.elapsed().as_millis() > 2 {
                        eprintln!("level 0 {} {}: {:.1} ms, {} tiles", self.sources[source].name, layer, t_load.elapsed().as_secs_f64() * 1e3, missing.len());
                    }
                    let t_up = std::time::Instant::now();
                    let mut items: Vec<(u32, &[u32])> = Vec::with_capacity(missing.len() * 2);
                    for (i, t) in &missing {
                        let Some(r) = self.alloc_ref(key_of(*t), float_out) else { continue };
                        let words = data.tile(*t);
                        items.push((r[0], &words[..SLOT_U32 as usize]));
                        if float_out {
                            items.push((r[1], &words[SLOT_U32 as usize..]));
                        }
                        out[*i] = r;
                        self.stats.uploads += 1;
                    }
                    self.upload_batch(&items);
                    self.stats.upload_us += t_up.elapsed().as_micros() as u64;
                } else {
                    let (cw, ch) = level_size(w, h, level - 1);
                    let (cgx, cgy) = tile_grid(cw, ch);
                    let mut children = HashSet::new();
                    for t in &miss_tiles {
                        for dy in 0..2 {
                            for dx in 0..2 {
                                let c = TileCoord { tx: t.tx * 2 + dx, ty: t.ty * 2 + dy };
                                if c.tx < cgx && c.ty < cgy {
                                    children.insert(c);
                                }
                            }
                        }
                    }
                    let mut children: Vec<TileCoord> = children.into_iter().collect();
                    children.sort();
                    let cmap = self.eval_map(n, layer, level - 1, &children);
                    let mut jobs = Vec::with_capacity(missing.len() * 2);
                    for (i, t) in &missing {
                        let Some(r) = self.alloc_ref(key_of(*t), float_out) else { continue };
                        let parts = if float_out { 2 } else { 1 };
                        for part in 0..parts {
                            let mut j = Job::new(r[part], level, *t, cw, ch, [0.0; 16]);
                            for dy in 0..2u32 {
                                for dx in 0..2u32 {
                                    let c = TileCoord { tx: t.tx * 2 + dx, ty: t.ty * 2 + dy };
                                    j.a[(dy * 2 + dx) as usize] = cmap.get(&c).map(|r| r[part]).unwrap_or(NONE);
                                }
                            }
                            jobs.push(j);
                        }
                        out[*i] = r;
                    }
                    self.dispatch(if float_out { Kernel::MipPoint } else { Kernel::Mip }, &jobs);
                }
            }
            NodeKind::Shuffle { layer: src } => {
                // float layer → half rgba
                let Some(inp) = pass_input else { return out };
                let ins = self.eval(inp, &src, level, &miss_tiles);
                let mut jobs = Vec::with_capacity(missing.len());
                for ((i, t), s) in missing.iter().zip(ins) {
                    let Some(r) = self.alloc_ref(key_of(*t), false) else { continue };
                    let mut j = Job::new(r[0], level, *t, lw, lh, [0.0; 16]);
                    j.a[0] = s[0];
                    j.a[1] = s[1];
                    jobs.push(j);
                    out[*i] = r;
                }
                self.dispatch(Kernel::ToHalf, &jobs);
            }
            NodeKind::Grade => {
                let Some(inp) = pass_input else { return out };
                let ins = self.eval(inp, RGBA, level, &miss_tiles);
                let masks = match node.inputs.get(1).copied().flatten() {
                    Some(m) => self.eval_mask(&node.mask_ch, m, level, &miss_tiles),
                    None => vec![NO_TILE; miss_tiles.len()],
                };
                let mut jobs = Vec::with_capacity(missing.len());
                for (((i, t), s), m) in missing.iter().zip(ins).zip(masks) {
                    let Some(r) = self.alloc_ref(key_of(*t), false) else { continue };
                    let mut j = Job::new(r[0], level, *t, lw, lh, node.params);
                    j.a[4] = s[0];
                    j.b[4] = m[0];
                    jobs.push(j);
                    out[*i] = r;
                }
                self.dispatch(Kernel::Grade, &jobs);
            }
            NodeKind::ColorGrade(gp) => {
                let Some(inp) = pass_input else { return out };
                let ins = self.eval(inp, RGBA, level, &miss_tiles);
                let masks = match node.inputs.get(1).copied().flatten() {
                    Some(m) => self.eval_mask(&node.mask_ch, m, level, &miss_tiles),
                    None => vec![NO_TILE; miss_tiles.len()],
                };
                // detail: the blurs of the input (only those whose amount is not 0)
                let blurs: Vec<Vec<TileRef>> = (0..3)
                    .map(|k| {
                        if gp.detail[k] != 0.0 && gp.detail_size[k] > 0.0 {
                            self.blur_input(inp, gp.detail_size[k], level, &miss_tiles)
                        } else {
                            vec![NO_TILE; miss_tiles.len()]
                        }
                    })
                    .collect();
                // volumes: the blur of the small shapes, for both scales; the large one's
                let [small, large] = gp.volumes.map(|v| v != 0.0);
                let vblurs: [Vec<TileRef>; 2] = [(small || large, gp.volumes_size[0]), (large, gp.volumes_size[1])].map(|(on, size)| {
                    if on && size > 0.0 {
                        self.blur_input(inp, size, level, &miss_tiles)
                    } else {
                        vec![NO_TILE; miss_tiles.len()]
                    }
                });
                // the ~100 settings go through the aux buffer (the Job has only 16 parameters)
                let data: Vec<u32> = gp.pack().iter().map(|f| f.to_bits()).collect();
                let Some(base) = self.push_aux(&data) else { return out };
                let mut p = [0.0f32; 16];
                p[0] = gp.mix;
                p[1] = if gp.mask_invert { 1.0 } else { 0.0 };
                let mut jobs = Vec::with_capacity(missing.len());
                for (q, (((i, t), s), m)) in missing.iter().zip(ins).zip(masks).enumerate() {
                    let Some(r) = self.alloc_ref(key_of(*t), false) else { continue };
                    let mut j = Job::new(r[0], level, *t, lw, lh, p);
                    j.a[4] = s[0];
                    j.b[4] = m[0];
                    for k in 0..3 {
                        j.a[k] = blurs[k][q][0];
                    }
                    (j.a[5], j.a[6]) = (vblurs[0][q][0], vblurs[1][q][0]);
                    j.pad2 = base;
                    jobs.push(j);
                    out[*i] = r;
                }
                self.dispatch(Kernel::ColorGrade, &jobs);
            }
            NodeKind::GradeClassic(np) => {
                let Some(inp) = pass_input else { return out };
                let ins = self.eval(inp, RGBA, level, &miss_tiles);
                let masks = match node.inputs.get(1).copied().flatten() {
                    Some(m) => self.eval_mask(&node.mask_ch, m, level, &miss_tiles),
                    None => vec![NO_TILE; miss_tiles.len()],
                };
                let data: Vec<u32> = np.pack().iter().map(|f| f.to_bits()).collect();
                let Some(base) = self.push_aux(&data) else { return out };
                let mut p = [0.0f32; 16];
                p[0] = np.mix;
                p[1] = if np.mask_invert { 1.0 } else { 0.0 };
                p[2] = np.flags();
                let mut jobs = Vec::with_capacity(missing.len());
                for (((i, t), s), m) in missing.iter().zip(ins).zip(masks) {
                    let Some(r) = self.alloc_ref(key_of(*t), false) else { continue };
                    let mut j = Job::new(r[0], level, *t, lw, lh, p);
                    j.a[4] = s[0];
                    j.b[4] = m[0];
                    j.pad2 = base;
                    jobs.push(j);
                    out[*i] = r;
                }
                self.dispatch(Kernel::GradeClassic, &jobs);
            }
            NodeKind::Invert(ip) => {
                let Some(inp) = pass_input else { return out };
                let ins = self.eval(inp, RGBA, level, &miss_tiles);
                let masks = match node.inputs.get(1).copied().flatten() {
                    Some(m) => self.eval_mask(&node.mask_ch, m, level, &miss_tiles),
                    None => vec![NO_TILE; miss_tiles.len()],
                };
                let mut p = [0.0f32; 16];
                p[0] = ip.mix;
                p[1] = if ip.mask_invert { 1.0 } else { 0.0 };
                p[2] = if ip.unpremult { 1.0 } else { 0.0 };
                for k in 0..4 {
                    p[3 + k] = if ip.channels[k] { 1.0 } else { 0.0 };
                }
                let mut jobs = Vec::with_capacity(missing.len());
                for (((i, t), s), m) in missing.iter().zip(ins).zip(masks) {
                    let Some(r) = self.alloc_ref(key_of(*t), false) else { continue };
                    let mut j = Job::new(r[0], level, *t, lw, lh, p);
                    j.a[4] = s[0];
                    j.b[4] = m[0];
                    jobs.push(j);
                    out[*i] = r;
                }
                self.dispatch(Kernel::Invert, &jobs);
            }
            NodeKind::Saturation(sp) => {
                let Some(inp) = pass_input else { return out };
                let ins = self.eval(inp, RGBA, level, &miss_tiles);
                let masks = match node.inputs.get(1).copied().flatten() {
                    Some(m) => self.eval_mask(&node.mask_ch, m, level, &miss_tiles),
                    None => vec![NO_TILE; miss_tiles.len()],
                };
                let mut p = [0.0f32; 16];
                p[0] = sp.mix;
                p[1] = if sp.mask_invert { 1.0 } else { 0.0 };
                p[2] = sp.saturation;
                p[3..6].copy_from_slice(&sp.luma.weights());
                let mut jobs = Vec::with_capacity(missing.len());
                for (((i, t), s), m) in missing.iter().zip(ins).zip(masks) {
                    let Some(r) = self.alloc_ref(key_of(*t), false) else { continue };
                    let mut j = Job::new(r[0], level, *t, lw, lh, p);
                    j.a[4] = s[0];
                    j.b[4] = m[0];
                    jobs.push(j);
                    out[*i] = r;
                }
                self.dispatch(Kernel::Saturation, &jobs);
            }
            NodeKind::Clamp(cp) => {
                let Some(inp) = pass_input else { return out };
                let ins = self.eval(inp, RGBA, level, &miss_tiles);
                let masks = match node.inputs.get(1).copied().flatten() {
                    Some(m) => self.eval_mask(&node.mask_ch, m, level, &miss_tiles),
                    None => vec![NO_TILE; miss_tiles.len()],
                };
                let Some(off) = self.push_aux(&cp.words()) else { return out };
                let mut jobs = Vec::with_capacity(missing.len());
                for (((i, t), s), m) in missing.iter().zip(ins).zip(masks) {
                    let Some(r) = self.alloc_ref(key_of(*t), false) else { continue };
                    let mut j = Job::new(r[0], level, *t, lw, lh, [0.0; 16]);
                    j.a[4] = s[0];
                    j.b[4] = m[0];
                    j.pad2 = off;
                    jobs.push(j);
                    out[*i] = r;
                }
                self.dispatch(Kernel::Clamp, &jobs);
            }
            NodeKind::Ocio(op) => {
                let Some(inp) = pass_input else { return out };
                // identity, unknown colour space, missing LUT file: the image passes through
                let prep = ocio_node::prepare(&op);
                let Ok(pr) = prep.as_ref() else { return self.eval(inp, layer, level, tiles) };
                if pr.plan.is_identity() {
                    return self.eval(inp, layer, level, tiles);
                }
                let ins = self.eval(inp, RGBA, level, &miss_tiles);
                let masks = match node.inputs.get(1).copied().flatten() {
                    Some(m) => self.eval_mask(&node.mask_ch, m, level, &miss_tiles),
                    None => vec![NO_TILE; miss_tiles.len()],
                };
                let Some(off) = self.ocio_push(pr, &op) else { return out };
                let mut jobs = Vec::with_capacity(missing.len());
                for (((i, t), s), m) in missing.iter().zip(ins).zip(masks) {
                    let Some(r) = self.alloc_ref(key_of(*t), false) else { continue };
                    let mut j = Job::new(r[0], level, *t, lw, lh, [0.0; 16]);
                    j.a[4] = s[0];
                    j.b[4] = m[0];
                    j.pad2 = off;
                    jobs.push(j);
                    out[*i] = r;
                }
                self.dispatch(Kernel::Ocio, &jobs);
            }
            NodeKind::HueShift(hp) => {
                let Some(inp) = pass_input else { return out };
                let ins = self.eval(inp, RGBA, level, &miss_tiles);
                let masks = match node.inputs.get(1).copied().flatten() {
                    Some(m) => self.eval_mask(&node.mask_ch, m, level, &miss_tiles),
                    None => vec![NO_TILE; miss_tiles.len()],
                };
                let mut p = [0.0f32; 16];
                p[..9].copy_from_slice(&hp.matrix());
                p[9] = hp.mix;
                p[10] = if hp.mask_invert { 1.0 } else { 0.0 };
                p[11] = if hp.unpremult { 1.0 } else { 0.0 };
                for k in 0..3 {
                    p[12 + k] = if hp.channels[k] { 1.0 } else { 0.0 };
                }
                let mut jobs = Vec::with_capacity(missing.len());
                for (((i, t), s), m) in missing.iter().zip(ins).zip(masks) {
                    let Some(r) = self.alloc_ref(key_of(*t), false) else { continue };
                    let mut j = Job::new(r[0], level, *t, lw, lh, p);
                    j.a[4] = s[0];
                    j.b[4] = m[0];
                    jobs.push(j);
                    out[*i] = r;
                }
                self.dispatch(Kernel::HueShift, &jobs);
            }
            NodeKind::Noise(np) => {
                let ins = match pass_input {
                    Some(inp) => self.eval(inp, RGBA, level, &miss_tiles),
                    None => vec![NO_TILE; miss_tiles.len()],
                };
                let masks = match node.inputs.get(1).copied().flatten() {
                    Some(m) => self.eval_mask(&node.mask_ch, m, level, &miss_tiles),
                    None => vec![NO_TILE; miss_tiles.len()],
                };
                let t = self.graph.seconds();
                let Some(off) = self.push_aux(&np.words(t, w, h)) else { return out };
                let mut jobs = Vec::with_capacity(missing.len());
                for (((i, tc), s), m) in missing.iter().zip(ins).zip(masks) {
                    let Some(r) = self.alloc_ref(key_of(*tc), false) else { continue };
                    let mut j = Job::new(r[0], level, *tc, lw, lh, [0.0; 16]);
                    j.a[4] = s[0];
                    j.b[4] = m[0];
                    j.pad2 = off;
                    jobs.push(j);
                    out[*i] = r;
                }
                self.dispatch(Kernel::Noise, &jobs);
            }
            NodeKind::ChromaKeyer(cp) => {
                let Some(inp) = pass_input else { return out };
                let ins = self.eval(inp, RGBA, level, &miss_tiles);
                let opt = |e: &mut Self, k: usize| match node.inputs.get(k).copied().flatten() {
                    Some(n) => (true, e.eval(n, RGBA, level, &miss_tiles)),
                    None => (false, vec![NO_TILE; miss_tiles.len()]),
                };
                let (has_plate, plates) = opt(self, 1);
                let (has_in, insides) = opt(self, 2);
                let (has_gb, garbages) = opt(self, 3);
                let Some(off) = self.push_aux(&cp.words(has_plate, has_in, has_gb)) else { return out };
                let mut jobs = Vec::with_capacity(missing.len());
                for (k, (i, tc)) in missing.iter().enumerate() {
                    let Some(r) = self.alloc_ref(key_of(*tc), false) else { continue };
                    let mut j = Job::new(r[0], level, *tc, lw, lh, [0.0; 16]);
                    j.a[4] = ins[k][0];
                    j.a[5] = plates[k][0];
                    j.a[6] = insides[k][0];
                    j.a[7] = garbages[k][0];
                    j.pad2 = off;
                    jobs.push(j);
                    out[*i] = r;
                }
                self.dispatch(Kernel::ChromaKey, &jobs);
            }
            NodeKind::Grid(gp) => {
                let ins = match pass_input {
                    Some(inp) => self.eval(inp, RGBA, level, &miss_tiles),
                    None => vec![NO_TILE; miss_tiles.len()],
                };
                let masks = match node.inputs.get(1).copied().flatten() {
                    Some(m) => self.eval_mask(&node.mask_ch, m, level, &miss_tiles),
                    None => vec![NO_TILE; miss_tiles.len()],
                };
                // P pass (projected grid): read from the input
                let p_inp = pass_input.filter(|&i| gp.source == 1 && self.graph.layers(i, &self.sources).iter().any(|l| l.name == gp.layer));
                let (has_p, p_float, ps) = match p_inp {
                    Some(i) => (true, self.layer_is_float(i, &gp.layer), self.eval(i, &gp.layer.clone(), level, &miss_tiles)),
                    None => (false, false, vec![NO_TILE; miss_tiles.len()]),
                };
                let Some(off) = self.push_aux(&gp.words(w, h, p_float, has_p)) else { return out };
                let mut jobs = Vec::with_capacity(missing.len());
                for (k, (i, tc)) in missing.iter().enumerate() {
                    let Some(r) = self.alloc_ref(key_of(*tc), false) else { continue };
                    let mut j = Job::new(r[0], level, *tc, lw, lh, [0.0; 16]);
                    j.a[4] = ins[k][0];
                    j.b[4] = masks[k][0];
                    j.a[5] = ps[k][0];
                    j.b[5] = ps[k][1];
                    j.pad2 = off;
                    jobs.push(j);
                    out[*i] = r;
                }
                self.dispatch(Kernel::Grid, &jobs);
            }
            NodeKind::GridWarp(gp) => {
                let gp = GridWarpParams::clone(&gp);
                self.gridwarp_eval(&gp, &node.inputs, &node.mask_ch, hash, level, &missing, &key_of, &mut out);
            }
            NodeKind::ColorOp(cp) => {
                let Some(inp) = pass_input else { return out };
                let ins = self.eval(inp, RGBA, level, &miss_tiles);
                let masks = match node.inputs.get(1).copied().flatten() {
                    Some(m) => self.eval_mask(&node.mask_ch, m, level, &miss_tiles),
                    None => vec![NO_TILE; miss_tiles.len()],
                };
                let gp = &cp.grade;
                let data: Vec<u32> = gp.pack().iter().map(|f| f.to_bits()).collect();
                let Some(base) = self.push_aux(&data) else { return out };
                let mut p = [0.0f32; 16];
                p[0] = gp.mix;
                p[1] = if gp.mask_invert { 1.0 } else { 0.0 };
                p[2] = cp.op.section() as f32;
                let mut jobs = Vec::with_capacity(missing.len());
                for (((i, t), s), m) in missing.iter().zip(ins).zip(masks) {
                    let Some(r) = self.alloc_ref(key_of(*t), false) else { continue };
                    let mut j = Job::new(r[0], level, *t, lw, lh, p);
                    j.a[4] = s[0];
                    j.b[4] = m[0];
                    j.pad2 = base;
                    jobs.push(j);
                    out[*i] = r;
                }
                self.dispatch(Kernel::ColorOp, &jobs);
            }
            NodeKind::Roto { shapes, invert } => {
                // without input: black, alpha = the shapes alone
                let ins = match pass_input {
                    Some(inp) => self.eval(inp, RGBA, level, &miss_tiles),
                    None => vec![NO_TILE; miss_tiles.len()],
                };
                let scale = (1u32 << level) as f32;
                // visible closed shapes showing on this frame, flattened; bounding box enlarged by the feather
                let frame = self.graph.frame;
                let polys: Vec<(&RotoShape, Vec<[f32; 2]>, Vec<[f32; 2]>, [f32; 4])> = shapes
                    .iter()
                    .filter(|s| s.closed && s.visible && s.points.len() >= 2 && s.lifetime.alive_at(frame))
                    .map(|s| {
                        let pl = s.polyline();
                        let fl = s.feather_polyline().unwrap_or_default();
                        let m = s.feather.max(0.0) + 2.0 * scale;
                        let mut b = [f32::MAX, f32::MAX, f32::MIN, f32::MIN];
                        for p in pl.iter().chain(&fl) {
                            b = [b[0].min(p[0]), b[1].min(p[1]), b[2].max(p[0]), b[3].max(p[1])];
                        }
                        (s, pl, fl, [b[0] - m, b[1] - m, b[2] + m, b[3] + m])
                    })
                    .collect();
                let base = (self.aux_off / 4) as u32;
                let mut aux: Vec<u32> = Vec::new();
                let mut jobs = Vec::with_capacity(missing.len());
                for ((i, t), s) in missing.iter().zip(ins) {
                    let Some(r) = self.alloc_ref(key_of(*t), false) else { continue };
                    let mut j = Job::new(r[0], level, *t, lw, lh, [0.0; 16]);
                    j.p[0] = if invert { 1.0 } else { 0.0 };
                    let tb = [(t.tx * TILE) as f32 * scale, (t.ty * TILE) as f32 * scale, ((t.tx + 1) * TILE) as f32 * scale, ((t.ty + 1) * TILE) as f32 * scale];
                    j.pad2 = base + aux.len() as u32;
                    let mut n = 0u32;
                    for (sh, pl, fl, b) in &polys {
                        if b[2] < tb[0] || b[0] > tb[2] || b[3] < tb[1] || b[1] > tb[3] {
                            continue;
                        }
                        aux.extend_from_slice(&[pl.len() as u32, sh.subtract as u32, sh.opacity.to_bits(), sh.feather.max(0.0).to_bits(), fl.len() as u32]);
                        for p in pl.iter().chain(fl) {
                            aux.extend_from_slice(&[p[0].to_bits(), p[1].to_bits()]);
                        }
                        n += 1;
                    }
                    j.pad3 = n;
                    j.a[4] = s[0];
                    jobs.push(j);
                    out[*i] = r;
                }
                if !aux.is_empty() && self.push_aux(&aux).is_none() {
                    for j in &mut jobs {
                        j.pad3 = 0;
                    }
                }
                self.dispatch(Kernel::Roto, &jobs);
            }
            NodeKind::Glow(gp) => {
                let Some(inp) = pass_input else { return out };
                // its input read at the pixel, its octaves around the parts asked
                let miss_need: Vec<Rect> = miss_tiles.iter().map(|t| part.get(t).copied().unwrap_or_else(|| Self::tile_rect(*t, lw, lh))).collect();
                let ins = self.eval_need(inp, RGBA, level, &miss_tiles, Some(&miss_need));
                let masks = match node.inputs.get(1).copied().flatten() {
                    Some(mk) => self.eval_mask(&node.mask_ch, mk, level, &miss_tiles),
                    None => vec![NO_TILE; miss_tiles.len()],
                };
                // The octaves share their extraction. Reuse it when the input supplies whole tiles.
                let whole = self.whole_tiles || self.plans.last().is_some_and(|(l, p)| *l == level && matches!(p.get(&inp), Some(Footprint::Whole)));
                let noct = gp.octave_count();
                let mut block: Vec<u32> = vec![noct, gp.glow_only as u32, gp.merge as u32, gp.mix.to_bits(), gp.mask_invert as u32];
                for p in self.glow_plan(inp, &gp, level) {
                    let (k, lk) = (p.k, p.lk);
                    let (list, list_need) = Self::octave_need(&miss_tiles, Some(&miss_need), level, lk, w, h);
                    let (lkw, lkh) = level_size(w, h, lk);
                    let need = (!whole).then_some(list_need.as_slice());
                    let map = self.glow_blur(inp, p.ehash, p.ex, p.ebase, p.bhash, lk, p.sx, p.sy, &list, need);
                    let mut tab = NONE;
                    if let (Some(tx0), Some(ty0)) = (list.iter().map(|t| t.tx).min(), list.iter().map(|t| t.ty).min()) {
                        let nx = list.iter().map(|t| t.tx).max().unwrap() - tx0 + 1;
                        let ny = list.iter().map(|t| t.ty).max().unwrap() - ty0 + 1;
                        let mut table = vec![tx0, ty0, nx, ny];
                        table.resize(4 + (nx * ny) as usize, NONE);
                        for t in &list {
                            if let Some(r) = map.get(t) {
                                table[4 + ((t.ty - ty0) * nx + (t.tx - tx0)) as usize] = r[0];
                            }
                        }
                        // a missing blurred tile: Glow missing in squares; counted as an
                        // out-of-memory (the export redoes the band, the viewer the frame)
                        let lost = list.iter().filter(|t| map.get(t).is_none_or(|r| r[0] == NONE)).count();
                        if lost > 0 {
                            self.stats.out_of_memory += 1;
                            if std::env::var_os("ADAM_GLOW_TRACE").is_some() {
                                eprintln!("GLOW {} octave {k} level {lk}: {lost}/{} blurred tiles missing", node.name, list.len());
                            }
                        }
                        tab = self.push_aux(&table).unwrap_or(NONE);
                    }
                    let wk = gp.octave_rgb(k);
                    block.extend_from_slice(&[tab, (wk[0] * gp.intensity).to_bits(), (wk[1] * gp.intensity).to_bits(), (wk[2] * gp.intensity).to_bits(), lk, lkw, lkh]);
                }
                let Some(base) = self.push_aux(&block) else { return out };
                let mut jobs = Vec::with_capacity(missing.len());
                for (((i, t), s), mk) in missing.iter().zip(ins).zip(masks) {
                    let Some(r) = self.alloc_ref(key_of(*t), false) else { continue };
                    let mut j = Job::new(r[0], level, *t, lw, lh, [0.0; 16]);
                    j.a[4] = s[0];
                    j.b[4] = mk[0];
                    j.pad2 = base;
                    jobs.push(j);
                    out[*i] = r;
                }
                self.dispatch(Kernel::Glow, &jobs);
            }
            NodeKind::Texture(tp) => {
                let Some(inp) = pass_input else { return out };
                let refs = self.texture_eval(n, &node.inputs, node.hash, &tp, inp, level, &miss_tiles, &key_of);
                for ((i, _), r) in missing.iter().zip(refs) {
                    out[*i] = r;
                }
            }
            NodeKind::VectorGenerator(vp) => {
                let Some(inp) = pass_input else { return out };
                let vp = (*vp).clone();
                self.vectorgen_eval(&vp, inp, level, &missing, &key_of, &mut out);
            }
            NodeKind::Retime(rp) => {
                let Some(inp) = pass_input else { return out };
                let rp = (*rp).clone();
                self.retime_eval(&rp, inp, level, &missing, &key_of, &mut out);
            }
            NodeKind::TemporalSmooth(ref tp) => {
                let Some(inp) = pass_input else { return out };
                self.temporal_smooth_eval(n, &node, tp, inp, level, &missing, &key_of, &mut out);
            }
            NodeKind::Render3D(rp) => {
                let refs = self.render3d_eval(&rp, &node.inputs, layer, (w, h), level, &miss_tiles, &key_of);
                for ((i, _), r) in missing.iter().zip(refs) {
                    out[*i] = r;
                }
            }
            // warp nodes: concatenated with the warp nodes above them, motion blur (warp.rs)
            NodeKind::PlanarTracker(_) | NodeKind::Tracker(_) | NodeKind::Transform(_) | NodeKind::Reformat(_) | NodeKind::CornerPin(_) => {
                if pass_input.is_none() {
                    return out;
                }
                let refs = self.warp_node_eval(n, level, &miss_tiles, &key_of);
                for ((i, _), r) in missing.iter().zip(refs) {
                    out[*i] = r;
                }
            }
            NodeKind::CropFactor(_) => {
                let Some(inp) = pass_input else { return out };
                let refs = self.warp_eval(&node.kind, inp, (w, h), level, &miss_tiles, &key_of);
                for ((i, _), r) in missing.iter().zip(refs) {
                    out[*i] = r;
                }
            }
            NodeKind::Crop(cp) => {
                let Some(inp) = pass_input else { return out };
                let refs = self.crop_eval(&cp, inp, level, &miss_tiles, &key_of);
                for ((i, _), r) in missing.iter().zip(refs) {
                    out[*i] = r;
                }
            }
            NodeKind::RampP(rp) => {
                let Some(inp) = pass_input else { return out };
                self.rampp_eval(&rp, inp, level, &missing, &key_of, &mut out);
            }
            NodeKind::LightMix(lp) => {
                let Some(inp) = pass_input else { return out };
                self.lightmix_eval(&lp, inp, layer, float_out, level, &missing, &key_of, &mut out);
            }
            NodeKind::Relight(rp) => {
                let Some(inp) = pass_input else { return out };
                // the camera input: where the specular highlight is seen from
                let cam = node.inputs.get(1).copied().flatten().and_then(|c| geo3d::camera_of(&self.graph, c)).map(|c| geo3d::apply4(&c.world, [0.0; 3]));
                let seen = if rp.needs_camera() { self.relight_camera(n) } else { None };
                self.relight_eval(&rp, inp, cam, seen, level, &missing, &key_of, &mut out);
            }
            NodeKind::PhysicalFlare(lp) => {
                let Some(inp) = pass_input else { return out };
                let lp: PhysicalFlareParams = lp.as_ref().clone();
                let mask = node.inputs.get(1).copied().flatten().map(|m| (m, node.mask_ch.clone()));
                self.physical_flare_eval(&lp, inp, mask, hash, level, &missing, &key_of, &mut out);
            }
            NodeKind::Mask(mp) => {
                let Some(inp) = pass_input else { return out };
                // viewed itself in the viewer: the photo with the selection in red (under another key:
                // downstream and exports always receive the mask)
                let preview = self.mask_view == Some(n) && !self.exact;
                self.mask_eval(&mp, inp, hash, level, &missing, &key_of, &mut out, preview);
            }
            NodeKind::Raw(rp) => {
                let Some(inp) = pass_input else { return out };
                self.raw_eval(&rp, inp, level, &missing, &key_of, &mut out);
            }
            NodeKind::Bokeh(bp) => {
                // a camera on its camera input: that camera's lens at this frame (real-lens mode)
                let bp = bokeh::effective(&self.graph, n, &bp);
                let refs = self.bokeh_eval(&bp, &node.inputs, hash, level, &miss_tiles, &key_of);
                for ((i, _), r) in missing.iter().zip(refs) {
                    out[*i] = r;
                }
            }
            NodeKind::VectorBlur(vp) => {
                let refs = self.vectorblur_eval(&vp, &node.inputs, &node.mask_ch, level, &miss_tiles, &key_of);
                for ((i, _), r) in missing.iter().zip(refs) {
                    out[*i] = r;
                }
            }
            NodeKind::Expression(ep) => {
                let refs = self.expr_eval(n, &ep, &node.inputs, &node.mask_ch, level, &miss_tiles, &key_of);
                for ((i, _), r) in missing.iter().zip(refs) {
                    out[*i] = r;
                }
            }
            NodeKind::Kernel(ref kp) => {
                let miss_need: Vec<Rect> = miss_tiles.iter().map(|t| part.get(t).copied().unwrap_or_else(|| Self::tile_rect(*t, lw, lh))).collect();
                let refs = self.kernel_eval(n, kp, &node, level, &miss_tiles, &miss_need, &key_of);
                for ((i, _), r) in missing.iter().zip(refs) {
                    out[*i] = r;
                }
            }
            // Add-on Task: handled above (served as a Read of its result, or passed through)
            NodeKind::Workflow(_) => {}
            NodeKind::LensDistortion(lp) => {
                let refs = self.lens_eval(&lp, &node.inputs, &node.mask_ch, level, &miss_tiles, &key_of);
                for ((i, _), r) in missing.iter().zip(refs) {
                    out[*i] = r;
                }
            }
            NodeKind::STMap(sp) => {
                let refs = self.stmap_eval(&sp, &node.inputs, &node.mask_ch, level, &miss_tiles, &key_of);
                for ((i, _), r) in missing.iter().zip(refs) {
                    out[*i] = r;
                }
            }
            NodeKind::Erode(ep) => {
                let Some(inp) = pass_input else { return out };
                self.erode_eval(&ep, inp, hash, level, &missing, &key_of, &mut out);
            }
            NodeKind::MaskEdge(mp) => {
                let Some(inp) = pass_input else { return out };
                let mask = node.inputs.get(1).copied().flatten();
                self.mask_edge_eval(&mp, &node.mask_ch, inp, mask, hash, level, &missing, &key_of, &mut out);
            }
            NodeKind::Constant(cp) => fill(self, cp.color, &mut out),
            NodeKind::Decal(dp) => {
                let Some(inp) = pass_input else { return out };
                let refs = self.decal_eval(&node.inputs, node.hash, &dp, inp, level, &miss_tiles, &key_of);
                for ((i, _), r) in missing.iter().zip(refs) {
                    out[*i] = r;
                }
            }
            NodeKind::DigitalFilm(dp) => {
                let Some(inp) = pass_input else { return out };
                // Grain node: only the grain acts, whatever the other settings
                let dp = if dp.grain_only { Box::new(dp.grain_only_params()) } else { dp.clone() };
                let refs = self.dfilm_eval(n, &dp, inp, level, hash, &miss_tiles);
                for ((i, _), r) in missing.iter().zip(refs) {
                    out[*i] = r;
                }
            }
            NodeKind::Caustics(cp) => {
                let Some(inp) = pass_input else { return out };
                let tex = node.inputs.get(1).copied().flatten();
                let bake = tex.and_then(|t| self.caustics_bake(t));
                // (a texture that is not there itself is its Read's to say)
                let alone = tex.filter(|_| bake.is_none()).and_then(|t| self.upstream_file(t)).filter(|f| Path::new(f).is_file());
                self.scene_read(n, alone.map(|f| format!("{} missing", Path::new(&f).with_extension("json").display())));
                let (Some(tex), Some(bake)) = (tex, bake) else {
                    // no texture (or no .json): the image passes through as is
                    return self.eval(inp, layer, level, tiles);
                };
                let camera = bake.camera();
                let cam_up = w as f32 / bake.width.max(1) as f32;
                let (tw0, th0) = self.graph.size(tex, &self.sources);
                let max_lt = level_count(tw0, th0).saturating_sub(1);
                // texture at the level matching the display (full resolution on export)
                let lt = if self.exact {
                    0
                } else if camera {
                    ((level as f32 - cam_up.max(1e-3).log2()).floor().max(0.0) as u32).min(max_lt)
                } else {
                    level.min(max_lt)
                };
                let Some((ta, tb, kb, tw, th)) = self.caus_look(tex, &cp, &bake, lt) else { return self.eval(inp, layer, level, tiles) };
                let aov = node.inputs.get(2).copied().flatten().unwrap_or(inp);
                let src_t = self.eval(inp, RGBA, level, &miss_tiles);
                let pfloat = self.layer_is_float(aov, &cp.p_layer);
                let p_t = self.eval(aov, &cp.p_layer, level, &miss_tiles);
                let diff_t = self.eval(aov, "diffuse_albedo", level, &miss_tiles);
                let spec_t = self.eval(aov, "specular_albedo", level, &miss_tiles);
                let masks = match node.inputs.get(3).copied().flatten() {
                    Some(mk) => self.eval_mask(&node.mask_ch, mk, level, &miss_tiles),
                    None => vec![NO_TILE; miss_tiles.len()],
                };
                let Some(base) = self.push_aux(&[ta, tb, tw, th, pfloat as u32, kb.to_bits()]) else { return out };
                let mut p = [0.0f32; 16];
                p[0] = camera as u32 as f32;
                p[1] = (1u32 << level) as f32 / (cam_up * (1u32 << lt) as f32);
                p[2] = cp.albedo_mode as f32;
                p[3..6].copy_from_slice(&cp.albedo_color);
                p[6] = cp.floor_tol;
                p[7] = bake.y;
                p[8..12].copy_from_slice(&[bake.x0, bake.x1, bake.z0, bake.z1]);
                p[12] = cp.view as f32;
                p[13] = cp.mix;
                p[14] = cp.mask_invert as u32 as f32;
                let mut jobs = Vec::with_capacity(missing.len());
                for (q, (i, t)) in missing.iter().enumerate() {
                    let Some(r) = self.alloc_ref(key_of(*t), false) else { continue };
                    let mut j = Job::new(r[0], level, *t, lw, lh, p);
                    j.a[4] = src_t[q][0];
                    j.a[0] = p_t[q][0];
                    j.a[1] = p_t[q][1];
                    j.a[2] = diff_t[q][0];
                    j.a[3] = spec_t[q][0];
                    j.b[4] = masks[q][0];
                    j.pad2 = base;
                    jobs.push(j);
                    out[*i] = r;
                }
                self.dispatch(Kernel::CausFinal, &jobs);
            }
            NodeKind::Flare(fl) => {
                let Some(inp) = pass_input else { return out };
                let ins = self.eval(inp, RGBA, level, &miss_tiles);
                let masks = match node.inputs.get(1).copied().flatten() {
                    Some(mk) => self.eval_mask(&node.mask_ch, mk, level, &miss_tiles),
                    None => vec![NO_TILE; miss_tiles.len()],
                };
                let (wf, hf) = (w as f32, h as f32);
                let tb = fl.tables(wf);
                let f32s = |v: &[f32]| v.iter().map(|x| x.to_bits()).collect::<Vec<u32>>();
                // diffraction PSF (GearFlare library)
                let (mut psf_off, mut psf_n) = (NONE, 0u32);
                if fl.star_model == 0 && fl.star_int > 0.0 {
                    if let Some(psf) = fl.psf_file().and_then(|p| self.psf(&p)) {
                        if let Some(o) = self.push_aux(&psf.1) {
                            psf_off = o;
                            psf_n = psf.0;
                        }
                    }
                }
                // automatic intensity: tiles around A, at full resolution on export (like
                // GearFlare); on display at the displayed level (otherwise a playing sequence would have to
                // decode each frame at full resolution for 16 samples)
                let mut auto_tab = NONE;
                let auto_lvl = if self.exact { 0 } else { level };
                if fl.auto_amount > 0.001 {
                    let rad = fl.auto_radius.max(1.0) + 2.0;
                    let (alw, alh) = level_size(w, h, auto_lvl);
                    let (gx0, gy0) = tile_grid(alw, alh);
                    let cx = fl.hotspot[0];
                    let cy = fl.hotspot[1];
                    let sc = (1u32 << auto_lvl) as f32;
                    if cx + rad >= 0.0 && cy + rad >= 0.0 && cx - rad < wf && cy - rad < hf {
                        let x0 = (((cx - rad).max(0.0) / sc) as u32) / TILE;
                        let y0 = (((cy - rad).max(0.0) / sc) as u32) / TILE;
                        let x1 = ((((cx + rad).max(0.0) / sc) as u32) / TILE).min(gx0 - 1);
                        let y1 = ((((cy + rad).max(0.0) / sc) as u32) / TILE).min(gy0 - 1);
                        let list: Vec<TileCoord> = (y0..=y1).flat_map(|ty| (x0..=x1).map(move |tx| TileCoord { tx, ty })).collect();
                        let refs = self.eval(inp, RGBA, auto_lvl, &list);
                        let nx = x1 - x0 + 1;
                        let mut table = vec![x0, y0, nx, y1 - y0 + 1];
                        table.resize(4 + list.len(), NONE);
                        for (tc, r) in list.iter().zip(refs) {
                            table[4 + ((tc.ty - y0) * nx + (tc.tx - x0)) as usize] = r[0];
                        }
                        auto_tab = self.push_aux(&table).unwrap_or(NONE);
                    }
                }
                // veil: pyramid of threshold-free blurs over the whole image (size × 4^k, stretched in anamorphic)
                let needs_veil = fl.view == 2 || fl.view == 3 || (fl.view == 0 && fl.veil_enable);
                let mut veil: Vec<u32> = Vec::new();
                if needs_veil {
                    for p in self.veil_plan(inp, &fl, level) {
                        let (k, lk) = (p.k, p.lk);
                        let (list, list_need) = Self::octave_need(&miss_tiles, None, level, lk, w, h);
                        let (lkw, lkh) = level_size(w, h, lk);
                        let used0 = self.used_slots();
                        let need = if self.whole_tiles { None } else { Some(list_need.as_slice()) };
                        let map = self.glow_blur(inp, p.ehash, p.ex, p.ebase, p.bhash, lk, p.sx, p.sy, &list, need);
                        if std::env::var_os("ADAM_VEIL_TRACE").is_some() {
                            eprintln!("veil: octave {k} level {lk} (base {}), σ {:.1}, {} tiles asked, {} tiles allocated", p.ebase, p.sx, list.len(), self.used_slots() - used0);
                        }
                        let mut tab = NONE;
                        if let (Some(tx0), Some(ty0)) = (list.iter().map(|q| q.tx).min(), list.iter().map(|q| q.ty).min()) {
                            let nx = list.iter().map(|q| q.tx).max().unwrap() - tx0 + 1;
                            let ny = list.iter().map(|q| q.ty).max().unwrap() - ty0 + 1;
                            let mut table = vec![tx0, ty0, nx, ny];
                            table.resize(4 + (nx * ny) as usize, NONE);
                            for q in &list {
                                if let Some(r) = map.get(q) {
                                    table[4 + ((q.ty - ty0) * nx + (q.tx - tx0)) as usize] = r[0];
                                }
                            }
                            tab = self.push_aux(&table).unwrap_or(NONE);
                        }
                        let wk = fl.veil_rgb(k);
                        veil.extend_from_slice(&[tab, wk[0].to_bits(), wk[1].to_bits(), wk[2].to_bits(), lk, lkw, lkh]);
                    }
                }
                let n_veil = (veil.len() / 7) as u32;
                let veil_off = if veil.is_empty() { NONE } else { self.push_aux(&veil).unwrap_or(NONE) };
                let ghosts_off = self.push_aux(&f32s(&tb.ghosts)).unwrap_or(NONE);
                let noise_off = self.push_aux(&f32s(&tb.noise)).unwrap_or(NONE);
                let halo_off = self.push_aux(&f32s(&tb.halo_ang)).unwrap_or(NONE);
                let streak_off = self.push_aux(&f32s(&tb.streak_ang)).unwrap_or(NONE);
                let spikes_off = self.push_aux(&f32s(&tb.spikes)).unwrap_or(NONE);
                let corona_off = self.push_aux(&f32s(&tb.corona)).unwrap_or(NONE);
                // frame with y up
                let (hx, hy) = (fl.hotspot[0], hf - fl.hotspot[1]);
                let (ax, ay) = (fl.aim[0], hf - fl.aim[1]);
                let ana = fl.ana_squeeze.max(1.0);
                let ax_ang = (ay - hy).atan2((ax - hx) / ana);
                let mut hdr: Vec<f32> = vec![
                    0.0, hx, hy, ax, ay, fl.brightness, fl.tint[0], fl.tint[1], fl.tint[2], fl.lens_seed as f32, fl.coating_q, fl.fstop, fl.blades as f32,
                    fl.blade_round, fl.iris_rot, fl.ana_squeeze, fl.auto_amount, fl.auto_radius, fl.auto_ref, fl.core_int, fl.core_size, fl.core_halo,
                    fl.star_int, fl.star_length, fl.dirt_int, 0.0, fl.ghost_int, fl.ghost_ring, fl.halo_int, fl.halo_radius, fl.halo_thick,
                    fl.corona_int, fl.corona_length, fl.corona_density.max(16) as f32, fl.streak_int, fl.streak_length, fl.streak_thick,
                    fl.streak_tint[0], fl.streak_tint[1], fl.streak_tint[2], wf, hf, tb.unit, ax_ang, tb.dirt_da, fl.ghost_disp,
                ];
                hdr.resize(70, 0.0);
                hdr[65..68].copy_from_slice(&fl.halo_tint);
                hdr[68] = fl.halo_spectrum;
                let mut hdr: Vec<u32> = f32s(&hdr);
                hdr[0] = fl.star_model;
                hdr[25] = (tb.ghosts.len() / 10) as u32;
                hdr[46] = ghosts_off;
                hdr[47] = noise_off;
                hdr[48] = flare::NOISE_N as u32;
                hdr[49] = halo_off;
                hdr[50] = streak_off;
                hdr[51] = spikes_off;
                hdr[52] = corona_off;
                hdr[53] = psf_off;
                hdr[54] = psf_n;
                hdr[55] = auto_tab;
                hdr[69] = auto_lvl;
                hdr[56] = veil_off;
                hdr[57] = n_veil;
                hdr[58] = fl.flare_enable as u32;
                hdr[59] = fl.veil_enable as u32;
                hdr[60] = fl.view;
                hdr[61] = fl.mix.to_bits();
                hdr[62] = fl.mask_invert as u32;
                let Some(base) = self.push_aux(&hdr) else { return out };
                let mut jobs = Vec::with_capacity(missing.len());
                for (((i, tc), s), mk) in missing.iter().zip(ins).zip(masks) {
                    let Some(r) = self.alloc_ref(key_of(*tc), false) else { continue };
                    let mut j = Job::new(r[0], level, *tc, lw, lh, [0.0; 16]);
                    j.a[4] = s[0];
                    j.b[4] = mk[0];
                    j.pad2 = base;
                    jobs.push(j);
                    out[*i] = r;
                }
                self.dispatch(Kernel::Flare, &jobs);
            }
            NodeKind::DataMask(dm) => {
                let Some(inp) = pass_input else { return out };
                // data (P, N…) of the tiles and their neighbors (the filter reads a 3×3 neighborhood)
                let layer_name = if self.graph.layers(inp, &self.sources).iter().any(|l| l.name == dm.layer) { dm.layer.clone() } else { RGBA.to_string() };
                let in_set = Self::dilate(&miss_tiles, gx, gy, 1, 1);
                let data = self.eval_map(inp, &layer_name, level, &in_set);
                let mask = match node.inputs.get(1).copied().flatten() {
                    Some(mk) => {
                        let slots = self.eval_mask(&node.mask_ch, mk, level, &in_set);
                        Some(in_set.iter().copied().zip(slots).collect::<HashMap<_, _>>())
                    }
                    None => None,
                };
                let pdata: Vec<u32> = dm.pack().iter().map(|f| f.to_bits()).collect();
                let Some(pbase) = self.push_aux(&pdata) else { return out };
                let base = (self.aux_off / 4) as u32;
                let mut aux: Vec<u32> = Vec::new();
                let mut jobs = Vec::with_capacity(missing.len());
                for (i, t) in &missing {
                    let Some(r) = self.alloc_ref(key_of(*t), false) else { continue };
                    let mut j = Job::new(r[0], level, *t, lw, lh, [0.0; 16]);
                    j.pad0 = pbase;
                    for dy in -1i32..=1 {
                        for dx in -1i32..=1 {
                            let k = ((dy + 1) * 3 + (dx + 1)) as usize;
                            let (x, y) = (t.tx as i32 + dx, t.ty as i32 + dy);
                            if x < 0 || y < 0 {
                                continue;
                            }
                            let c = TileCoord { tx: x as u32, ty: y as u32 };
                            if let Some(s) = data.get(&c) {
                                j.a[k] = s[0];
                                j.b[k] = s[1];
                            }
                        }
                    }
                    if let Some(mm) = &mask {
                        j.pad2 = base + aux.len() as u32;
                        j.pad3 = 1;
                        aux.extend_from_slice(&Self::neighborhood(mm, *t, true, true));
                    }
                    jobs.push(j);
                    out[*i] = r;
                }
                if !aux.is_empty() && self.push_aux(&aux).is_none() {
                    return vec![NO_TILE; tiles.len()];
                }
                self.dispatch(Kernel::DataMask, &jobs);
            }
            NodeKind::Ramp(rp) => {
                let ins = match pass_input {
                    Some(inp) => self.eval(inp, RGBA, level, &miss_tiles),
                    None => vec![NO_TILE; miss_tiles.len()],
                };
                let p = rp.job_params();
                // path: flattened vertices in the aux buffer
                let (path_off, path_n) = if rp.shape == RampShape::Path {
                    let poly = rp.free_vertices();
                    let words: Vec<u32> = poly.iter().flat_map(|v| v.iter().map(|f| f.to_bits())).collect();
                    match self.push_aux(&words) {
                        Some(o) if !poly.is_empty() => (o, poly.len() as u32),
                        _ => (0, 0),
                    }
                } else {
                    (0, 0)
                };
                let mut jobs = Vec::with_capacity(missing.len());
                for ((i, t), s) in missing.iter().zip(ins) {
                    let Some(r) = self.alloc_ref(key_of(*t), false) else { continue };
                    let mut j = Job::new(r[0], level, *t, lw, lh, p);
                    j.pad2 = path_off;
                    j.pad3 = path_n;
                    j.a[4] = s[0];
                    jobs.push(j);
                    out[*i] = r;
                }
                self.dispatch(Kernel::Ramp, &jobs);
            }
            NodeKind::Chromatic(cp) => {
                let Some(inp) = pass_input else { return out };
                let masks = match node.inputs.get(1).copied().flatten() {
                    Some(m) => self.eval_mask(&node.mask_ch, m, level, &miss_tiles),
                    None => vec![NO_TILE; miss_tiles.len()],
                };
                let cp = (*cp).clone();
                self.chromatic_eval(&cp, inp, hash, level, &missing, masks, &key_of, &mut out);
            }
            NodeKind::Remove(_) => {
                // rgba removed entirely: black (the usual convention) rather than no tile at all
                let k = match remove_effect.clone() {
                    Some(RemoveEffect::Partial(k)) => k,
                    Some(RemoveEffect::Drop) if layer == RGBA => [false; 4],
                    _ => return out,
                };
                let Some(inp) = pass_input else { return out };
                let f1 = self.layer_is_float(inp, layer);
                let t1 = self.eval(inp, layer, level, &miss_tiles);
                let mut p = [0.0f32; 16];
                p[0] = f1 as u32 as f32;
                p[2] = float_out as u32 as f32;
                for c in 0..4 {
                    p[4 + c] = if k[c] { c as f32 } else { -1.0 };
                }
                let mut jobs = Vec::with_capacity(missing.len());
                for ((i, t), a) in missing.iter().zip(t1) {
                    let Some(r) = self.alloc_ref(key_of(*t), float_out) else { continue };
                    let mut j = Job::new(r[0], level, *t, lw, lh, p);
                    j.pad2 = r[1];
                    j.a[0] = a[0];
                    j.a[1] = a[1];
                    j.b[0] = NONE;
                    j.b[1] = NONE;
                    jobs.push(j);
                    out[*i] = r;
                }
                self.dispatch(Kernel::HardShuffle, &jobs);
            }
            NodeKind::HardShuffle(hp) => {
                let Some(map) = hp.map_for(layer) else { return out };
                // tiles of the input layers used (disconnected input or missing layer: black)
                let mut fetch = |name: &str, src: u8, used: bool| -> (Vec<TileRef>, bool) {
                    let node_in = node.inputs.get(src as usize).copied().flatten();
                    match node_in {
                        Some(i) if used && !name.is_empty() && self.graph.layers(i, &self.sources).iter().any(|l| l.name == name) => {
                            let f = self.layer_is_float(i, name);
                            (self.eval(i, name, level, &miss_tiles), f)
                        }
                        _ => (vec![NO_TILE; miss_tiles.len()], false),
                    }
                };
                let (t1, f1) = fetch(&hp.in1, hp.in1_src, map.iter().any(|c| (0..4).contains(c)));
                let (t2, f2) = fetch(&hp.in2, hp.in2_src, map.iter().any(|c| (4..8).contains(c)));
                let mut p = [0.0f32; 16];
                p[0] = f1 as u32 as f32;
                p[1] = f2 as u32 as f32;
                p[2] = float_out as u32 as f32;
                for k in 0..4 {
                    p[4 + k] = map[k] as f32;
                }
                let mut jobs = Vec::with_capacity(missing.len());
                for (((i, t), a), b) in missing.iter().zip(t1).zip(t2) {
                    let Some(r) = self.alloc_ref(key_of(*t), float_out) else { continue };
                    let mut j = Job::new(r[0], level, *t, lw, lh, p);
                    j.pad2 = r[1];
                    j.a[0] = a[0];
                    j.a[1] = a[1];
                    j.b[0] = b[0];
                    j.b[1] = b[1];
                    jobs.push(j);
                    out[*i] = r;
                }
                self.dispatch(Kernel::HardShuffle, &jobs);
            }
            NodeKind::RotoPaint { strokes } => {
                let Some(inp) = pass_input else { return out };
                // only the strokes that show on this frame
                let frame = self.graph.frame;
                let strokes: Vec<PaintStroke> = strokes.iter().filter(|s| s.lifetime.alive_at(frame)).cloned().collect();
                let refs =
                    self.rpaint_stage((inp, node.inputs.get(1).copied().flatten()), hash, &strokes, strokes.len(), level, &miss_tiles, paint_only);
                for ((i, _), r) in missing.iter().zip(refs) {
                    out[*i] = r;
                }
            }
            NodeKind::Merge if layer != RGBA => {
                // also merge: this layer of A merged onto the same layer of B (absent = 0)
                let a = node.inputs.first().copied().flatten();
                let fetch = |e: &mut Self, i: Option<usize>| -> (Vec<TileRef>, bool) {
                    match i {
                        Some(i) if e.graph.layers(i, &e.sources).iter().any(|l| l.name == layer) => {
                            let f = e.layer_is_float(i, layer);
                            (e.eval(i, layer, level, &miss_tiles), f)
                        }
                        _ => (vec![NO_TILE; miss_tiles.len()], false),
                    }
                };
                let (la, fa) = fetch(self, a);
                let (lb, fb) = fetch(self, pass_input);
                let ra = match a {
                    Some(i) => self.eval(i, RGBA, level, &miss_tiles),
                    None => vec![NO_TILE; miss_tiles.len()],
                };
                let rb = match pass_input {
                    Some(i) => self.eval(i, RGBA, level, &miss_tiles),
                    None => vec![NO_TILE; miss_tiles.len()],
                };
                let masks = match node.inputs.get(2).copied().flatten() {
                    Some(m) => self.eval_mask(&node.mask_ch, m, level, &miss_tiles),
                    None => vec![NO_TILE; miss_tiles.len()],
                };
                let mut p = node.params;
                p[4] = fa as u32 as f32;
                p[5] = fb as u32 as f32;
                p[6] = float_out as u32 as f32;
                let mut jobs = Vec::with_capacity(missing.len());
                for (q, (i, t)) in missing.iter().enumerate() {
                    let Some(r) = self.alloc_ref(key_of(*t), float_out) else { continue };
                    let mut j = Job::new(r[0], level, *t, lw, lh, p);
                    j.pad2 = r[1];
                    j.a[0] = la[q][0];
                    j.a[1] = la[q][1];
                    j.b[0] = lb[q][0];
                    j.b[1] = lb[q][1];
                    j.a[2] = ra[q][0];
                    j.b[2] = rb[q][0];
                    j.a[3] = masks[q][0];
                    jobs.push(j);
                    out[*i] = r;
                }
                self.dispatch(Kernel::MergeLayer, &jobs);
            }
            NodeKind::Merge => {
                let a = node.inputs.first().copied().flatten();
                let Some(a) = a else {
                    return match pass_input {
                        Some(i) => self.eval(i, RGBA, level, tiles),
                        None => out,
                    };
                };
                *pending = Some(PendingMerge {
                    a,
                    b: pass_input,
                    mask: node.inputs.get(2).copied().flatten(),
                    mask_ch: node.mask_ch,
                    params: node.params,
                    size: (lw, lh),
                    tiles: miss_tiles,
                    keys: missing.into_iter().map(|(i, t)| (i, key_of(t))).collect(),
                });
            }
            NodeKind::AddMix(ap) => {
                let a = node.inputs.first().copied().flatten();
                let Some(a) = a else {
                    return match pass_input {
                        Some(i) => self.eval(i, RGBA, level, tiles),
                        None => out,
                    };
                };
                let ia = self.eval(a, RGBA, level, &miss_tiles);
                // B absent: A alone, weighted by its curve
                let ib = match pass_input {
                    Some(b) => self.eval(b, RGBA, level, &miss_tiles),
                    None => vec![NO_TILE; miss_tiles.len()],
                };
                let masks = match node.inputs.get(2).copied().flatten() {
                    Some(m) => self.eval_mask(&node.mask_ch, m, level, &miss_tiles),
                    None => vec![NO_TILE; miss_tiles.len()],
                };
                let mut p = [0.0f32; 16];
                p[0] = ap.mix;
                p[1] = if ap.mask_invert { 1.0 } else { 0.0 };
                p[2] = if ap.clamp_alpha { 1.0 } else { 0.0 };
                p[3] = if ap.premultiplied { 0.0 } else { 1.0 };
                // the two curves' tables, one after the other (as k_photo_adjust reads its own)
                let tables: Vec<u32> = curve_table(&ap.curve_a).into_iter().chain(curve_table(&ap.curve_b)).map(f32::to_bits).collect();
                let Some(base) = self.push_aux(&tables) else { return out };
                let mut jobs = Vec::with_capacity(missing.len());
                for ((((i, t), sa), sb), m) in missing.iter().zip(ia).zip(ib).zip(masks) {
                    let Some(r) = self.alloc_ref(key_of(*t), false) else { continue };
                    let mut j = Job::new(r[0], level, *t, lw, lh, p);
                    j.a[4] = sa[0];
                    j.b[4] = sb[0];
                    j.a[0] = m[0];
                    j.pad2 = base;
                    jobs.push(j);
                    out[*i] = r;
                }
                self.dispatch(Kernel::AddMix, &jobs);
            }
            NodeKind::ZMerge(ref zp) => {
                let refs = self.zmerge_eval(zp, &node, layer, float_out, level, (lw, lh), &miss_tiles, &key_of);
                for ((i, _), r) in missing.iter().zip(refs) {
                    out[*i] = r;
                }
            }
            NodeKind::LayerBlend(lp) => {
                let a = node.inputs.first().copied().flatten();
                let Some(a) = a else {
                    return match pass_input {
                        Some(i) => self.eval(i, RGBA, level, tiles),
                        None => out,
                    };
                };
                // pixel by pixel: both over the same pixels
                let miss_need: Vec<Rect> = miss_tiles.iter().map(|t| part.get(t).copied().unwrap_or_else(|| Self::tile_rect(*t, lw, lh))).collect();
                let ia = self.eval_need(a, RGBA, level, &miss_tiles, Some(&miss_need));
                // B absent: the layer over transparent black (a group composed on its own)
                let ib = match pass_input {
                    Some(b) => self.eval_need(b, RGBA, level, &miss_tiles, Some(&miss_need)),
                    None => vec![NO_TILE; miss_tiles.len()],
                };
                let masks = match node.inputs.get(2).copied().flatten() {
                    Some(m) => self.eval_mask(&node.mask_ch, m, level, &miss_tiles),
                    None => vec![NO_TILE; miss_tiles.len()],
                };
                // the cut (4th input): the alpha the layer's colour already carries (a render's light
                // under its beauty's alpha): the colour is divided by it and the layer cut out by it,
                // the mask staying the user's own
                let cuts = match node.inputs.get(3).copied().flatten() {
                    Some(c) => self.eval_mask(&MaskChannel::default(), c, level, &miss_tiles),
                    None => vec![NO_TILE; miss_tiles.len()],
                };
                let mut p = [0.0f32; 16];
                p[0] = lp.mode as f32;
                p[1] = lp.opacity;
                p[2] = if lp.mask_invert { 1.0 } else { 0.0 };
                p[3] = lp.perceptual as f32;
                p[4] = lp.gamma;
                p[5] = lp.seed as f32;
                p[6] = lp.mask_density;
                p[7] = if lp.mask_premultiplied { 1.0 } else { 0.0 };
                let base = match layer_blend_matrices(lp.primaries) {
                    Some(data) => {
                        let Some(b) = self.push_aux(&data) else { return out };
                        b
                    }
                    None => NONE,
                };
                let mut jobs = Vec::with_capacity(missing.len());
                for (((((i, t), sa), sb), m), c) in missing.iter().zip(ia).zip(ib).zip(masks).zip(cuts) {
                    let Some(r) = self.alloc_ref(key_of(*t), false) else { continue };
                    let mut j = Job::new(r[0], level, *t, lw, lh, p);
                    j.a[4] = sa[0];
                    j.b[4] = sb[0];
                    j.a[0] = m[0];
                    j.a[1] = c[0];
                    j.pad2 = base;
                    jobs.push(j);
                    out[*i] = r;
                }
                self.dispatch(Kernel::LayerBlend, &jobs);
            }
            NodeKind::PhotoAdjust(ap) => {
                let Some(inp) = pass_input else { return out };
                // pixel by pixel: the input over the same pixels
                let miss_need: Vec<Rect> = miss_tiles.iter().map(|t| part.get(t).copied().unwrap_or_else(|| Self::tile_rect(*t, lw, lh))).collect();
                let ins = self.eval_need(inp, RGBA, level, &miss_tiles, Some(&miss_need));
                let masks = match node.inputs.get(1).copied().flatten() {
                    Some(m) => self.eval_mask(&node.mask_ch, m, level, &miss_tiles),
                    None => vec![NO_TILE; miss_tiles.len()],
                };
                let mut p = [0.0f32; 16];
                // Color Balance runs as per-channel curves
                p[0] = if ap.kind == 10 { 2.0 } else { ap.kind as f32 };
                p[1] = ap.mix;
                p[2] = if ap.mask_invert { 1.0 } else { 0.0 };
                // the document's encoding and primaries (Exposure stays linear)
                // Exposure on an sRGB document: the reference linearises its encoded values with a plain
                // gamma 2.2 (measured), not the sRGB curve: the kernel goes through the encoded values
                p[8] = if ap.kind == 0 && ap.space != 1 { 0.0 } else { ap.space as f32 };
                p[9] = ap.gamma_doc;
                p[10] = if ap.clamp { 1.0 } else { 0.0 };
                // Exposure too works in the document's primaries (its clamp happens there)
                let mat_base = match layer_blend_matrices(ap.primaries) {
                    Some(data) => {
                        let Some(b) = self.push_aux(&data) else { return out };
                        b
                    }
                    None => NONE,
                };
                match ap.kind {
                    0 => {
                        p[3] = ap.exposure;
                        p[4] = ap.offset;
                        p[5] = ap.gamma;
                    }
                    1 => {
                        p[3] = ap.in_lo;
                        p[4] = ap.in_hi;
                        p[5] = if levels_merge(&ap) { 1.0 } else { ap.levels_gamma };
                        p[6] = ap.out_lo;
                        p[7] = ap.out_hi;
                        // the toe measured on 8 / 16-bit documents
                        p[11] = if ap.clamp { gamma_toe_join(p[5]) } else { 0.0 };
                    }
                    3 => {
                        p[3] = ap.hue;
                        p[4] = ap.saturation;
                        p[5] = ap.lightness;
                        if ap.colorize {
                            p[6] = 1.0;
                            p[11] = ap.colorize_hsl[0];
                            p[12] = ap.colorize_hsl[1];
                            p[13] = ap.colorize_hsl[2];
                        }
                    }
                    4 => {
                        p[3] = ap.brightness;
                        p[4] = ap.contrast;
                        p[5] = ap.pivot;
                        p[6] = ap.bc_mode as f32;
                        if ap.bc_mode == 1 {
                            // the legacy scale around mid grey
                            p[4] = if ap.contrast >= 0.0 { 100.0 / (100.0 - ap.contrast.min(99.0)) } else { (100.0 + ap.contrast) / 100.0 };
                        }
                    }
                    6 => p[3] = ap.posterize.clamp(2.0, 255.0).round(),
                    16 => p[3..6].copy_from_slice(&ap.fill_color),
                    15 => {
                        p[3] = ap.gf_style as f32;
                        p[4] = ap.gf_angle;
                        p[5] = ap.gf_scale;
                        p[6] = ap.gf_offset[0];
                        p[7] = ap.gf_offset[1];
                    }
                    7 => p[3] = ap.threshold,
                    _ => {}
                }
                // curves: four sampled tables on the card; the modern contrast: its two curves
                let base = if ap.kind == 2 {
                    let mut data: Vec<u32> = Vec::with_capacity(4 * (CURVE_SAMPLES + 2));
                    for c in &ap.curves {
                        data.extend(curve_table(c).iter().map(|v| v.to_bits()));
                    }
                    let Some(b) = self.push_aux(&data) else { return out };
                    b
                } else if ap.kind == 3 && !ap.colorize && ap.hs_ranges.iter().any(|r| r[4] != 0.0 || r[5] != 0.0 || r[6] != 0.0) {
                    let data: Vec<u32> = ap.hs_ranges.iter().flat_map(|r| [r[0], r[1], r[2], r[3], r[4], r[5] / 100.0, r[6] / 100.0]).map(|v| v.to_bits()).collect();
                    let Some(b) = self.push_aux(&data) else { return out };
                    b
                } else if ap.kind == 15 {
                    let mut tab = gradient_table(&ap);
                    let stops: Vec<[f32; 5]> = ap.gf_trans.iter().map(|t| [t[0], t[1], t[1], t[1], t[2]]).collect();
                    let n = CURVE_SAMPLES;
                    tab.extend((0..n).map(|i| {
                        let t = i as f32 / (n - 1) as f32;
                        gradient_at(&stops, ap.gm_smooth, if ap.gm_reverse { 1.0 - t } else { t })[0]
                    }));
                    tab.extend([0.0, 0.0]);
                    let data: Vec<u32> = tab.iter().map(|v| v.to_bits()).collect();
                    let Some(b) = self.push_aux(&data) else { return out };
                    b
                } else if ap.kind == 14 {
                    let data: Vec<u32> = gradient_table(&ap).iter().map(|v| v.to_bits()).collect();
                    let Some(b) = self.push_aux(&data) else { return out };
                    b
                } else if ap.kind == 13 {
                    let mut data: Vec<u32> = ap.selc.iter().flatten().map(|v| v.to_bits()).collect();
                    data.push(if ap.selc_absolute { 1.0f32 } else { 0.0 }.to_bits());
                    let Some(b) = self.push_aux(&data) else { return out };
                    b
                } else if ap.kind == 12 {
                    let mut data: Vec<u32> = vibrance_table(ap.vib_amount).iter().map(|v| v.to_bits()).collect();
                    data.push((1.0 + ap.vib_saturation / 100.0).to_bits());
                    let Some(b) = self.push_aux(&data) else { return out };
                    b
                } else if ap.kind == 11 {
                    let m = photo_filter_matrix(&ap);
                    let mut data: Vec<u32> = m.iter().flatten().map(|v| v.to_bits()).collect();
                    data.push(if ap.pf_preserve { 1.0f32 } else { 0.0 }.to_bits());
                    let Some(b) = self.push_aux(&data) else { return out };
                    b
                } else if ap.kind == 10 {
                    let data: Vec<u32> = color_balance_tables(&ap).iter().map(|v| v.to_bits()).collect();
                    let Some(b) = self.push_aux(&data) else { return out };
                    b
                } else if ap.kind == 9 {
                    // the six weights, then the tint's offset (zero without a tint)
                    let t = ap.bw_tint_color;
                    let l = 0.2126 * t[0] + 0.7152 * t[1] + 0.0722 * t[2];
                    let off = if ap.bw_tint { [t[0] - l, t[1] - l, t[2] - l] } else { [0.0; 3] };
                    let data: Vec<u32> = ap.bw_weights.iter().chain(off.iter()).map(|v| v.to_bits()).collect();
                    let Some(b) = self.push_aux(&data) else { return out };
                    b
                } else if ap.kind == 8 {
                    let rows = if ap.mixer_mono { [ap.mixer_gray; 3] } else { ap.mixer };
                    let data: Vec<u32> = rows.iter().flatten().map(|v| v.to_bits()).collect();
                    let Some(b) = self.push_aux(&data) else { return out };
                    b
                } else if ap.kind == 1 && ap.levels_rgb.iter().any(|l| *l != [0.0, 1.0, 1.0, 0.0, 1.0]) {
                    // the channels' levels, five values each
                    // five values per channel and the join of its gamma's toe
                    // a channel's gamma and the master's merged into one curve when nothing else moves
                    let merge = levels_merge(&ap);
                    let data: Vec<u32> = ap
                        .levels_rgb
                        .iter()
                        .flat_map(|l| {
                            let mut l = *l;
                            if merge {
                                l[2] *= ap.levels_gamma;
                            }
                            l.into_iter().chain([if ap.clamp { gamma_toe_join(l[2]) } else { 0.0 }])
                        })
                        .map(|v| v.to_bits())
                        .collect();
                    let Some(b) = self.push_aux(&data) else { return out };
                    b
                } else if ap.kind == 4 && (ap.bc_mode == 2 || ap.bc_mode == 3) {
                    let bright = photo_bc::brightness(ap.brightness);
                    let data: Vec<u32> = modern_bc_table(&ap, &bright).iter().map(|v| v.to_bits()).collect();
                    let Some(b) = self.push_aux(&data) else { return out };
                    b
                } else {
                    NONE
                };
                let mut jobs = Vec::with_capacity(missing.len());
                for (((i, t), s), m) in missing.iter().zip(ins).zip(masks) {
                    let Some(r) = self.alloc_ref(key_of(*t), false) else { continue };
                    let mut j = Job::new(r[0], level, *t, lw, lh, p);
                    j.a[4] = s[0];
                    j.b[4] = m[0];
                    j.pad2 = base;
                    j.pad3 = mat_base;
                    jobs.push(j);
                    out[*i] = r;
                }
                self.dispatch(Kernel::PhotoAdjust, &jobs);
            }
            NodeKind::Blur => {
                let Some(inp) = pass_input else { return out };
                let mut p = node.params;
                // size = full width at half maximum → standard deviation; params[3] = 1: two boxes of width
                // `size` (a triangle of that half-width, the layer styles' blur); 2: the alpha grown round
                // by `size` (their spread)
                p[0] = if node.params[3] > 0.5 { node.params[0].min(255.0) } else { node.params[0] / FWHM_PER_SIGMA } / (1u32 << level) as f32;
                let in_set = Self::dilate(&miss_tiles, gx, gy, 1, 1);
                let in_map = self.eval_map(inp, RGBA, level, &in_set);
                let tmp_hash = hash ^ 0x9E37_79B9_7F4A_7C15;
                let tmp_set = Self::dilate(&miss_tiles, gx, gy, 0, 1);
                let mut tmp_map = HashMap::new();
                let mut jobs = Vec::new();
                for t in &tmp_set {
                    let key = TileKey { hash: tmp_hash, level, tx: t.tx, ty: t.ty, part: 0 };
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
                let mut jobs = Vec::with_capacity(missing.len());
                for (i, t) in &missing {
                    let Some(r) = self.alloc_ref(key_of(*t), false) else { continue };
                    let mut j = Job::new(r[0], level, *t, lw, lh, p);
                    j.p[1] = 1.0;
                    j.a = Self::neighborhood(&tmp_map, *t, false, true);
                    jobs.push(j);
                    out[*i] = r;
                }
                self.dispatch(Kernel::Blur, &jobs);
            }
            NodeKind::Write { .. } | NodeKind::Dot | NodeKind::Card(_) | NodeKind::Scene | NodeKind::Axis(_) | NodeKind::Project(_) | NodeKind::ReadGeo(_) | NodeKind::PositionToPoints(_) | NodeKind::TimeOffset { .. } | NodeKind::Ofx(_) | NodeKind::Addon(_) | NodeKind::CameraTracker(_) | NodeKind::Measure(_) | NodeKind::Unknown { .. } => unreachable!(),
            NodeKind::Group(_) | NodeKind::GroupInput(_) | NodeKind::GroupOutput => unreachable!(),
            // a camera, a light or scattered points have no image
            NodeKind::Camera(_) | NodeKind::Light(_) | NodeKind::ScatterPoints(_) => {}
            NodeKind::LobeLight | NodeKind::LobeRebuild => {
                let inputs: Vec<Vec<TileRef>> = (0..3)
                    .map(|k| match node.inputs.get(k).copied().flatten() {
                        Some(i) => self.eval(i, RGBA, level, &miss_tiles),
                        None => vec![NO_TILE; miss_tiles.len()],
                    })
                    .collect();
                let mut jobs = Vec::with_capacity(missing.len());
                for (q, (i, t)) in missing.iter().enumerate() {
                    let Some(r) = self.alloc_ref(key_of(*t), false) else { continue };
                    let mut j = Job::new(r[0], level, *t, lw, lh, node.params);
                    for (k, ins) in inputs.iter().enumerate() {
                        j.a[k] = ins[q][0];
                    }
                    jobs.push(j);
                    out[*i] = r;
                }
                let kernel = if node.kind == NodeKind::LobeLight { Kernel::LobeLight } else { Kernel::LobeRebuild };
                self.dispatch(kernel, &jobs);
            }
            NodeKind::Cryptomatte { layer: base, selection, matte_only, preview, strokes, edge_colours } => {
                let Some(inp) = pass_input else { return out };
                let ids = self.crypto_ids(n, &base, &selection);
                let mut p = [0.0f32; 16];
                (p[0], p[2]) = self.crypto_id_list(&ids);
                p[1] = if matte_only { 1.0 } else { 0.0 };
                p[15] = if preview { 1.0 } else { 0.0 };
                let input_layers = self.graph.layers(inp, &self.sources);
                let rgba = self.eval(inp, RGBA, level, &miss_tiles);
                // the edge colours of ranks 0 and 1 (image + alpha only)
                let edges: Vec<Vec<TileRef>> = (0..2)
                    .map(|r| {
                        let name = format!("{base}edge{r}");
                        if edge_colours && !matte_only && !preview && input_layers.iter().any(|l| l.name == name) {
                            self.eval(inp, &name, level, &miss_tiles)
                        } else {
                            vec![NO_TILE; miss_tiles.len()]
                        }
                    })
                    .collect();
                let mut ranks: Vec<Vec<TileRef>> = Vec::new();
                for r in 0..3 {
                    let name = format!("{base}{r:02}");
                    if input_layers.iter().any(|l| l.name == name) {
                        ranks.push(self.eval(inp, &name, level, &miss_tiles));
                    } else {
                        ranks.push(vec![NO_TILE; miss_tiles.len()]);
                    }
                }
                // paint strokes: for each tile, those touching it, serialized into the aux buffer
                let boxes: Vec<[f32; 4]> = strokes.iter().map(|s| s.bbox()).collect();
                let area = tiles_area(miss_tiles.iter().copied(), level);
                let dabs: Vec<Vec<[f32; 2]>> = strokes.iter().map(|s| s.dabs_in(area)).collect();
                let scale = (1u32 << level) as f32;
                let mut aux: Vec<u32> = Vec::new();
                let aux_base = (self.aux_off / 4) as u32;
                let mut jobs = Vec::with_capacity(missing.len());
                for (k, (i, t)) in missing.iter().enumerate() {
                    let Some(r) = self.alloc_ref(key_of(*t), false) else { continue };
                    let mut j = Job::new(r[0], level, *t, lw, lh, p);
                    let tb = [
                        (t.tx * TILE) as f32 * scale,
                        (t.ty * TILE) as f32 * scale,
                        ((t.tx + 1) * TILE) as f32 * scale,
                        ((t.ty + 1) * TILE) as f32 * scale,
                    ];
                    j.pad2 = aux_base + aux.len() as u32;
                    let mut n = 0u32;
                    for ((s, b), ds) in strokes.iter().zip(&boxes).zip(&dabs) {
                        let m = s.radius.max(scale) + scale;
                        if b[2] + m < tb[0] || b[0] - m > tb[2] || b[3] + m < tb[1] || b[1] - m > tb[3] || ds.is_empty() {
                            continue;
                        }
                        // only the dabs that touch the tile
                        let head = aux.len();
                        let ik = 1.0 / s.dab_step().1;
                        aux.extend_from_slice(&[0, s.add as u32, s.opacity.to_bits(), s.hardness.clamp(0.0, 1.0).to_bits(), s.flow.clamp(0.0, 1.0).to_bits(), s.radius.to_bits(), ik.to_bits()]);
                        let mut nd = 0u32;
                        for d in ds {
                            if d[0] + m < tb[0] || d[0] - m > tb[2] || d[1] + m < tb[1] || d[1] - m > tb[3] {
                                continue;
                            }
                            aux.extend_from_slice(&[d[0].to_bits(), d[1].to_bits()]);
                            nd += 1;
                        }
                        if nd == 0 {
                            aux.truncate(head);
                            continue;
                        }
                        aux[head] = nd;
                        n += 1;
                    }
                    j.pad3 = n;
                    j.a[4] = rgba[k][0];
                    j.a[5] = edges[0][k][0];
                    j.a[6] = edges[1][k][0];
                    for (rank, refs) in ranks.iter().enumerate() {
                        j.b[2 * rank] = refs[k][0];
                        j.b[2 * rank + 1] = refs[k][1];
                    }
                    jobs.push(j);
                    out[*i] = r;
                }
                if !aux.is_empty() {
                    let bytes = (aux.len() * 4) as u64;
                    if self.aux_off + bytes > AUX_BYTES {
                        eprintln!("paint: stroke buffer full ({} MB), strokes ignored on this frame", AUX_BYTES >> 20);
                        for j in &mut jobs {
                            j.pad3 = 0;
                        }
                    } else {
                        self.queue.write_buffer(&self.aux_buf, self.aux_off, bytemuck::cast_slice(&aux));
                        self.aux_off += bytes;
                    }
                }
                self.dispatch(Kernel::Crypto, &jobs);
            }
            NodeKind::Premult(ref pp) | NodeKind::Unpremult(ref pp) => {
                let Some(inp) = pass_input else { return out };
                let is_rgba = layer == RGBA;
                // a layer the input does not have: nothing to multiply
                if !is_rgba && !self.graph.layers(inp, &self.sources).iter().any(|l| l.name == layer) {
                    return out;
                }
                let ins = self.eval(inp, layer, level, &miss_tiles);
                let alphas = if is_rgba { ins.clone() } else { self.eval(inp, RGBA, level, &miss_tiles) };
                let mut p = [0.0f32; 16];
                p[0] = matches!(node.kind, NodeKind::Unpremult(_)) as u32 as f32;
                p[1] = float_out as u32 as f32;
                // rgba: the colour only; another layer: all its channels
                p[2] = if is_rgba { 3.0 } else { 4.0 };
                p[3] = pp.invert as u32 as f32;
                let mut jobs = Vec::with_capacity(missing.len());
                for (((i, t), s), al) in missing.iter().zip(ins).zip(alphas) {
                    let Some(r) = self.alloc_ref(key_of(*t), float_out) else { continue };
                    let mut j = Job::new(r[0], level, *t, lw, lh, p);
                    j.pad2 = r[1];
                    j.a[4] = s[0];
                    j.a[5] = s[1];
                    j.b[4] = al[0];
                    jobs.push(j);
                    out[*i] = r;
                }
                self.dispatch(Kernel::Premult, &jobs);
            }
            NodeKind::Dissolve(dp) => {
                let b = node.inputs.get(1).copied().flatten();
                let mask = node.inputs.get(2).copied().flatten();
                let amount = dp.amount();
                // at the ends (without a mask at 1) one input as it is, nothing computed
                if amount <= 0.0 || (amount >= 1.0 && mask.is_none()) {
                    return match if amount <= 0.0 { pass_input } else { b } {
                        Some(i) => self.eval(i, RGBA, level, tiles),
                        None => out,
                    };
                }
                let Some(a) = pass_input else { return out };
                let ia = self.eval(a, RGBA, level, &miss_tiles);
                let ib = match b {
                    Some(b) => self.eval(b, RGBA, level, &miss_tiles),
                    None => vec![NO_TILE; miss_tiles.len()],
                };
                let masks = match mask {
                    Some(m) => self.eval_mask(&node.mask_ch, m, level, &miss_tiles),
                    None => vec![NO_TILE; miss_tiles.len()],
                };
                let mut p = [0.0f32; 16];
                p[0] = amount;
                p[1] = dp.mask_invert as u32 as f32;
                let mut jobs = Vec::with_capacity(missing.len());
                for ((((i, t), sa), sb), m) in missing.iter().zip(ia).zip(ib).zip(masks) {
                    let Some(r) = self.alloc_ref(key_of(*t), false) else { continue };
                    let mut j = Job::new(r[0], level, *t, lw, lh, p);
                    j.a[4] = sa[0];
                    j.a[5] = sb[0];
                    j.b[4] = m[0];
                    jobs.push(j);
                    out[*i] = r;
                }
                self.dispatch(Kernel::Dissolve, &jobs);
            }
            NodeKind::Keyer(kp) => {
                let Some(inp) = pass_input else { return out };
                let ins = self.eval(inp, RGBA, level, &miss_tiles);
                let masks = match node.inputs.get(1).copied().flatten() {
                    Some(m) => self.eval_mask(&node.mask_ch, m, level, &miss_tiles),
                    None => vec![NO_TILE; miss_tiles.len()],
                };
                let p = kp.job_params();
                let mut jobs = Vec::with_capacity(missing.len());
                for (((i, t), s), m) in missing.iter().zip(ins).zip(masks) {
                    let Some(r) = self.alloc_ref(key_of(*t), false) else { continue };
                    let mut j = Job::new(r[0], level, *t, lw, lh, p);
                    j.a[4] = s[0];
                    j.b[4] = m[0];
                    jobs.push(j);
                    out[*i] = r;
                }
                self.dispatch(Kernel::Keyer, &jobs);
            }
            NodeKind::Sharpen(sp) => {
                let Some(inp) = pass_input else { return out };
                // the Blur node's blur (size = full width at half maximum), cached on the input and
                // the size only: changing the amount does not blur again
                let sigma = sp.size.max(0.0) / FWHM_PER_SIGMA / (1u32 << level) as f32;
                let in_hash = self.graph.get(inp).map_or(0, |x| x.hash);
                let bhash = layer_hash(in_hash ^ (sigma.to_bits() as u64).rotate_left(29), "sharpen blur");
                let ins = self.eval(inp, RGBA, level, &miss_tiles);
                let blurred = self.gauss_blur(inp, bhash, sigma, level, &miss_tiles);
                let masks = match node.inputs.get(1).copied().flatten() {
                    Some(m) => self.eval_mask(&node.mask_ch, m, level, &miss_tiles),
                    None => vec![NO_TILE; miss_tiles.len()],
                };
                let p = sp.job_params();
                let mut jobs = Vec::with_capacity(missing.len());
                for ((((i, t), s), bl), m) in missing.iter().zip(ins).zip(blurred).zip(masks) {
                    let Some(r) = self.alloc_ref(key_of(*t), false) else { continue };
                    let mut j = Job::new(r[0], level, *t, lw, lh, p);
                    j.a[4] = s[0];
                    j.a[5] = bl[0];
                    j.b[4] = m[0];
                    jobs.push(j);
                    out[*i] = r;
                }
                self.dispatch(Kernel::Sharpen, &jobs);
            }
            NodeKind::Median(mp) => {
                let Some(inp) = pass_input else { return out };
                // the window reaches into the neighbouring tiles
                let in_set = Self::dilate(&miss_tiles, gx, gy, 1, 1);
                let in_map = self.eval_map(inp, RGBA, level, &in_set);
                let masks = match node.inputs.get(1).copied().flatten() {
                    Some(m) => self.eval_mask(&node.mask_ch, m, level, &miss_tiles),
                    None => vec![NO_TILE; miss_tiles.len()],
                };
                let p = mp.job_params(level);
                let mut jobs = Vec::with_capacity(missing.len());
                for ((i, t), m) in missing.iter().zip(masks) {
                    let Some(r) = self.alloc_ref(key_of(*t), false) else { continue };
                    let mut j = Job::new(r[0], level, *t, lw, lh, p);
                    j.a = Self::neighborhood(&in_map, *t, true, true);
                    j.b[4] = m[0];
                    jobs.push(j);
                    out[*i] = r;
                }
                self.dispatch(Kernel::Median, &jobs);
            }
            // routing and time nodes: handled before the cache (they compute nothing)
            NodeKind::Switch(_) | NodeKind::FrameHold(_) | NodeKind::FrameRange(_) | NodeKind::JoinViews(_) | NodeKind::OneView(_) | NodeKind::ShuffleViews(_) => unreachable!(),
            NodeKind::Text(ref tp) => {
                let tp = TextParams::clone(tp);
                self.text_eval(&tp, &node, n, level, &missing, &key_of, &mut out);
            }
            NodeKind::Matte(ref mp) => {
                let mp = MatteParams::clone(mp);
                self.matte_eval(&mp, &node, n, level, &missing, &key_of, &mut out);
            }
            // read from its files (above, as a Read)
            NodeKind::AiCryptomatte(_) => unreachable!(),
            // from its files or its input (above)
            NodeKind::DiskCache(_) => unreachable!(),
        }
        out
    }

    /// Separable Gaussian blur of the rgba of `inp` on `tiles` (the Blur node's two passes, edges
    /// clamped, reach limited to the neighbouring tiles), cached under `bhash` (the intermediate
    /// horizontal pass under a key derived from it).
    fn gauss_blur(&mut self, inp: usize, bhash: u64, sigma: f32, level: u32, tiles: &[TileCoord]) -> Vec<TileRef> {
        let (w, h) = self.graph.size(inp, &self.sources);
        let (lw, lh) = level_size(w, h, level);
        let (gx, gy) = tile_grid(lw, lh);
        let key_of = |t: TileCoord| TileKey { hash: bhash, level, tx: t.tx, ty: t.ty, part: 0 };
        let mut out = vec![NO_TILE; tiles.len()];
        let mut missing = Vec::new();
        for (i, t) in tiles.iter().enumerate() {
            match self.lookup(key_of(*t), false) {
                Some(r) => out[i] = r,
                None => missing.push((i, *t)),
            }
        }
        if missing.is_empty() {
            return out;
        }
        let miss: Vec<TileCoord> = missing.iter().map(|m| m.1).collect();
        let mut p = [0.0f32; 16];
        p[0] = sigma;
        let in_set = Self::dilate(&miss, gx, gy, 1, 1);
        let in_map = self.eval_map(inp, RGBA, level, &in_set);
        let tmp_hash = bhash ^ 0x9E37_79B9_7F4A_7C15;
        let tmp_set = Self::dilate(&miss, gx, gy, 0, 1);
        let mut tmp_map = HashMap::new();
        let mut jobs = Vec::new();
        for t in &tmp_set {
            let key = TileKey { hash: tmp_hash, level, tx: t.tx, ty: t.ty, part: 0 };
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
        let mut jobs = Vec::with_capacity(missing.len());
        for (i, t) in &missing {
            let Some(r) = self.alloc_ref(key_of(*t), false) else { continue };
            let mut j = Job::new(r[0], level, *t, lw, lh, p);
            j.p[1] = 1.0;
            j.a = Self::neighborhood(&tmp_map, *t, false, true);
            jobs.push(j);
            out[*i] = r;
        }
        self.dispatch(Kernel::Blur, &jobs);
        out
    }
}

#[cfg(test)]
mod read_probe_tests {
    use super::*;

    /// The look at the disk for a Read is taken out of the engine and can go to another thread:
    /// a sequence that gained a frame since it was read is seen changed there, one that did not is
    /// not.
    #[test]
    fn a_sequence_change_is_seen_off_the_engine() {
        fn sendable<T: Send + 'static>(_: &T) {}
        let dir = std::env::temp_dir().join(format!("adam_read_probe_{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(&dir).unwrap();
        for f in 1..=2 {
            std::fs::write(dir.join(format!("plate.{f:04}.exr")), b"x").unwrap();
        }
        let pattern = dir.join("plate.####.exr").to_string_lossy().replace('\\', "/");
        let probe = ReadDiskProbe { seq: Some((pattern.clone(), (1, 2))), source: None };
        sendable(&probe);
        assert!(!std::thread::spawn(move || probe.changed()).join().unwrap());
        std::fs::write(dir.join("plate.0003.exr"), b"x").unwrap();
        let probe = ReadDiskProbe { seq: Some((pattern.clone(), (1, 2))), source: None };
        let reloaded = ReadDiskProbe { seq: Some((pattern.clone(), (1, 3))), source: None };
        assert!(probe.same_as(&ReadDiskProbe { seq: Some((pattern, (1, 2))), source: None }));
        assert!(!probe.same_as(&reloaded), "an answer about the files before a reload is not about the Read now");
        assert!(std::thread::spawn(move || probe.changed()).join().unwrap());
        std::fs::remove_dir_all(&dir).ok();
    }
}

#[cfg(test)]
mod size_tests {
    use super::*;

    /// Constants merged into each other in many ways (what froze the UI): sized quickly, no hang.
    #[test]
    fn context_sizes_stay_fast() {
        let mut g = Graph::default();
        let n = 40;
        let ids: Vec<usize> = (0..n).map(|k| g.add(&format!("C{k}"), NodeKind::Constant(Default::default()), vec![], [0.0, 0.0])).collect();
        // every pair merged both ways
        let mut merges = Vec::new();
        for a in 0..n {
            for b in (a + 1)..n.min(a + 6) {
                merges.push(g.add("M", NodeKind::Merge, vec![Some(ids[a]), Some(ids[b])], [0.0, 0.0]));
                merges.push(g.add("M", NodeKind::Merge, vec![Some(ids[b]), Some(ids[a])], [0.0, 0.0]));
            }
        }
        let t0 = std::time::Instant::now();
        for &m in merges.iter().chain(ids.iter()) {
            let _ = g.size(m, &[]);
        }
        assert!(t0.elapsed().as_secs_f64() < 2.0, "sizes took {:?}", t0.elapsed());
    }
}

#[cfg(test)]
mod tests {
    /// Frame 25 is one second in, the scene's rate set or not (0 = 25).
    #[test]
    fn the_noise_clock_takes_an_unset_rate_as_25() {
        let mut g = Graph { frame: 25, ..Graph::default() };
        assert_eq!(g.seconds(), 1.0);
        g.fps = 50.0;
        assert_eq!(g.seconds(), 0.5);
    }

    /// A node deleted on a Merge's A or B: the wire rejoins what fed it (A was disconnected,
    /// #78). A Roto deleted on a mask: the mask is left empty, not given the Roto's base.
    #[test]
    fn deleting_a_node_into_a_merge_keeps_the_wire() {
        let mut g = Graph::default();
        let plate = g.add("Read1", NodeKind::read(0, "X:/a.exr"), vec![], [0.0, 0.0]);
        let bg = g.add("Read2", NodeKind::read(0, "X:/b.exr"), vec![], [300.0, 0.0]);
        let grade_a = g.add("GradeA", NodeKind::ColorGrade(Box::default()), vec![Some(plate), None], [0.0, 150.0]);
        let grade_b = g.add("GradeB", NodeKind::ColorGrade(Box::default()), vec![Some(bg), None], [300.0, 150.0]);
        let roto = g.add("Roto1", NodeKind::Roto { shapes: vec![], invert: false }, vec![Some(plate), None], [600.0, 150.0]);
        let merge = g.add("Merge1", NodeKind::Merge, vec![Some(grade_a), Some(grade_b), Some(roto)], [150.0, 300.0]);
        g.remove_healing(grade_a);
        g.remove_healing(grade_b);
        assert_eq!(g.get(merge).unwrap().inputs, vec![Some(plate), Some(bg), Some(roto)], "A, B rejoined");
        g.remove_healing(roto);
        assert_eq!(g.get(merge).unwrap().inputs[2], None, "the mask left empty");
    }

    /// The input a part of a tile needs (`grow_need`): its pixels grown by the reach, split on the
    /// input's tiles; a whole tile with a reach of a tile or more: the 3 × 3 tiles whole (as
    /// before reaches were declared), and the image's edges kept.
    #[test]
    fn needs_grow_by_the_reach() {
        let t = |tx, ty| TileCoord { tx, ty };
        let (lw, lh) = (2000, 1000);
        // a whole tile, 5 pixels around: its own whole and a strip of 5 of each neighbour
        let (tiles, need) = Engine::grow_need(&[t(2, 2)], None, 5, 5, lw, lh);
        assert_eq!(tiles.len(), 9);
        let at = |c: TileCoord| need[tiles.iter().position(|x| *x == c).unwrap()];
        assert_eq!(at(t(2, 2)), [512, 512, 768, 768]);
        assert_eq!(at(t(1, 2)), [507, 512, 512, 768]);
        assert_eq!(at(t(3, 3)), [768, 768, 773, 773]);
        // one direction: the tiles beside only
        let (tiles, _) = Engine::grow_need(&[t(2, 2)], None, 5, 0, lw, lh);
        assert_eq!(tiles, vec![t(1, 2), t(2, 2), t(3, 2)]);
        // a reach of a tile: the 3 × 3 whole, as `dilate`
        let (tiles, need) = Engine::grow_need(&[t(2, 2)], None, TILE, TILE, lw, lh);
        assert_eq!(tiles, Engine::dilate(&[t(2, 2)], 8, 4, 1, 1));
        assert!(tiles.iter().zip(&need).all(|(c, r)| *r == Engine::tile_rect(*c, lw, lh)));
        // a part of a tile, inside it: the input's pixels around it only, in one tile
        let (tiles, need) = Engine::grow_need(&[t(2, 2)], Some(&[[600, 600, 610, 620]]), 3, 3, lw, lh);
        assert_eq!((tiles, need), (vec![t(2, 2)], vec![[597, 597, 613, 623]]));
        // the edges: the last tile's pixels end at the image's
        let (tiles, need) = Engine::grow_need(&[t(7, 3)], None, 4, 4, lw, lh);
        assert_eq!(tiles.len(), 4);
        assert_eq!(need[tiles.iter().position(|x| *x == t(7, 3)).unwrap()], [1792, 768, 2000, 1000]);
        // two tiles asking the same input tile: the box of both
        let (tiles, need) = Engine::grow_need(&[t(0, 0), t(2, 0)], None, 2, 0, lw, lh);
        assert_eq!(tiles, vec![t(0, 0), t(1, 0), t(2, 0), t(3, 0)]);
        assert_eq!(need[1], [256, 0, 512, 256]);
    }

    /// Alt+A's tree: every wire to or from a Dot runs straight, vertical (a top input, the
    /// node's centre) or horizontal (a side input, at the middle of the node's height), with
    /// the nodes as the interface draws them (NODE_W x NODE_H).
    #[test]
    fn recompose_wires_are_straight() {
        let mut g = Graph::default();
        let read = g.add("Read1", NodeKind::read(0, "X:/a.exr"), vec![], [0.0, 0.0]);
        let names = ["rgba", "emission", "diffuse_direct", "diffuse_indirect", "diffuse_albedo", "specular_direct", "specular_indirect", "specular_albedo"];
        let layers: Vec<LayerDesc> = names.iter().map(|n| LayerDesc { name: n.to_string(), channels: vec!["r".into(), "g".into(), "b".into()], float: false }).collect();
        g.build_recompose(read, &layers).unwrap();
        // a Dot's position is its centre; a node's, its top-left corner
        let centre = |n: &Node| if n.kind == NodeKind::Dot { n.pos } else { [n.pos[0] + NODE_W * 0.5, n.pos[1] + NODE_H * 0.5] };
        let mut checked = 0;
        for id in g.ids().collect::<Vec<_>>() {
            let n = g.get(id).unwrap();
            for src in n.inputs.iter().flatten() {
                let s = g.get(*src).unwrap();
                if n.kind != NodeKind::Dot && s.kind != NodeKind::Dot {
                    continue;
                }
                let (a, b) = (centre(s), centre(n));
                let straight = (a[0] - b[0]).abs() < 0.01 || (a[1] - b[1]).abs() < 0.01;
                assert!(straight, "{} -> {}: {:?} -> {:?}", s.name, n.name, a, b);
                checked += 1;
            }
        }
        assert!(checked > 10, "{checked} wires");
    }

    /// The passes of a Gear Render EXR: the beauty denoised (rgba) and before (`beauty_noisy`),
    /// four lobes with their combined pass, light groups, optical effects and data passes.
    fn gear_render_layers(sss: bool, noisy: bool) -> Vec<LayerDesc> {
        let mut names = vec!["rgba", "emission", "lightgroup_key", "lightgroup_emission", "lens_flare", "bloom", "shadow_catcher", "N", "P", "Z", "denoise_albedo", "denoise_normal"];
        for l in ["diffuse", "specular", "coat"].into_iter().chain(sss.then_some("sss")) {
            for p in ["", "_direct", "_indirect", "_albedo"] {
                names.push(Box::leak(format!("{l}{p}").into_boxed_str()));
            }
        }
        if noisy {
            names.push("beauty_noisy");
        }
        names.iter().map(|n| LayerDesc { name: n.to_string(), channels: vec!["r".into(), "g".into(), "b".into()], float: false }).collect()
    }

    /// Alt+A sums the sss lobe like the others (its Light and Lobe × on its three passes, into
    /// the staircase); without sss, or without `beauty_noisy`, the tree is the one it was.
    #[test]
    fn recompose_sums_sss() {
        let mut g = Graph::default();
        let read = g.add("Read1", NodeKind::read(0, "X:/a.exr"), vec![], [0.0, 0.0]);
        let (fin, lobes, extras) = g.build_recompose(read, &gear_render_layers(true, false)).unwrap();
        assert_eq!(lobes, ["coat", "specular", "sss", "diffuse"]);
        assert_eq!(extras, ["emission"]);
        let by_name = |g: &Graph, n: &str| g.ids().find(|&i| g.get(i).unwrap().name == n);
        // a node through the Dots: a pass by its layer, a lobe by its Light's direct pass
        let pass = |g: &Graph, mut i: usize| {
            while g.get(i).unwrap().kind == NodeKind::Dot {
                i = g.get(i).unwrap().inputs[0].unwrap();
            }
            i
        };
        let label = |g: &Graph, i: usize| -> String {
            let n = g.get(pass(g, i)).unwrap();
            match &n.kind {
                NodeKind::Shuffle { layer } => layer.clone(),
                NodeKind::LobeRebuild => {
                    let light = g.get(n.inputs[0].unwrap()).unwrap();
                    match &g.get(pass(g, light.inputs[0].unwrap())).unwrap().kind {
                        NodeKind::Shuffle { layer } => layer.trim_end_matches("_direct").to_string(),
                        k => panic!("{k:?}"),
                    }
                }
                k => panic!("{k:?}"),
            }
        };
        let sss = g.ids().find(|&i| g.get(i).unwrap().kind == NodeKind::LobeRebuild && label(&g, i) == "sss").expect("the sss lobe");
        let light = g.get(sss).unwrap().inputs[0].unwrap();
        assert_eq!(g.get(light).unwrap().kind, NodeKind::LobeLight);
        // its direct, indirect and albedo
        let ins: Vec<String> = g.get(light).unwrap().inputs.iter().map(|i| label(&g, i.unwrap())).collect();
        assert_eq!(ins, ["sss_direct", "sss_indirect", "sss_albedo"]);
        // into the sum: every lobe and the emission once each, then the beauty alpha
        let mut joined = Vec::new();
        let mut cur = g.get(fin).unwrap().inputs[1].unwrap();
        while g.get(cur).unwrap().kind == NodeKind::Merge {
            joined.push(label(&g, g.get(cur).unwrap().inputs[0].unwrap()));
            cur = g.get(cur).unwrap().inputs[1].unwrap();
        }
        joined.push(label(&g, cur));
        joined.sort();
        assert_eq!(joined, ["coat", "diffuse", "emission", "specular", "sss"]);
        assert!(by_name(&g, "keep_denoise").is_none() && by_name(&g, "denoise_ref").is_none(), "no beauty_noisy: the plain sum");
        // without sss: the tree of before, node for node
        let mut before = Graph::default();
        let read = before.add("Read1", NodeKind::read(0, "X:/a.exr"), vec![], [0.0, 0.0]);
        let (_, lobes, _) = before.build_recompose(read, &gear_render_layers(false, false)).unwrap();
        assert_eq!(lobes, ["coat", "specular", "diffuse"]);
        assert!(!before.ids().any(|i| before.get(i).unwrap().kind == NodeKind::LobeRebuild && label(&before, i) == "sss"));
        // Light, Lobe ×, 3 Shuffles and their 3 bus Dots, 4 Dots, one more sum, and the
        // combined sss among the technical passes (a Shuffle and its Dot)
        assert_eq!(before.ids().count(), g.ids().count() - 2 - 3 - 3 - 4 - 1 - 2);
    }

    /// With `beauty_noisy`, the tree keeps the denoised beauty: rgba + (sum − untouched sum), the
    /// untouched sum in the group `denoise_ref` fed by one Dot of the bus, the Switch
    /// `keep_denoise` on it (1), and every wire to or from a Dot still straight.
    #[test]
    fn recompose_keeps_the_denoised_beauty() {
        let mut g = Graph::default();
        let read = g.add("Read1", NodeKind::read(0, "X:/a.exr"), vec![], [0.0, 0.0]);
        let (fin, lobes, _) = g.build_recompose(read, &gear_render_layers(true, true)).unwrap();
        assert_eq!(lobes, ["coat", "specular", "sss", "diffuse"]);
        let by_name = |n: &str| g.ids().find(|&i| g.get(i).unwrap().name == n).unwrap_or_else(|| panic!("{n}"));
        let (sw, delta, den, grp) = (by_name("keep_denoise"), by_name("denoise_delta"), by_name("denoised"), by_name("denoise_ref"));
        assert!(matches!(&g.get(sw).unwrap().kind, NodeKind::Switch(p) if p.which == 1.0));
        assert_eq!(g.get(fin).unwrap().inputs[1], Some(sw));
        assert_eq!(g.get(delta).unwrap().params[0], 16.0, "from: B (the sum) − A (untouched)");
        assert_eq!(g.get(delta).unwrap().inputs[0], Some(grp));
        assert_eq!(g.get(den).unwrap().params[0], 1.0, "plus");
        // the group: one input, a Dot of the bus; inside, the twin of every lobe and sum
        assert!(matches!(g.get(grp).unwrap().kind, NodeKind::Group(_)));
        let feeds: Vec<usize> = g.group_inputs(grp);
        assert_eq!(feeds.len(), 1, "{feeds:?}");
        let src = g.get(grp).unwrap().inputs[0].unwrap();
        assert_eq!(g.get(src).unwrap().kind, NodeKind::Dot);
        assert!((g.get(src).unwrap().pos[0] - (g.get(grp).unwrap().pos[0] + NODE_W * 0.5)).abs() < 0.01, "straight down from the bus");
        let guid = g.get(grp).unwrap().uid;
        let inside: Vec<&Node> = g.ids().map(|i| g.get(i).unwrap()).filter(|n| n.group == guid).collect();
        assert_eq!(inside.iter().filter(|n| n.kind == NodeKind::LobeRebuild).count(), 4);
        assert_eq!(inside.iter().filter(|n| matches!(n.kind, NodeKind::Shuffle { .. })).count(), 13, "4 × 3 passes + emission");
        // nothing outside the group reads its nodes but through it (the group reads its
        // Output, its hidden last input)
        for i in g.ids() {
            let n = g.get(i).unwrap();
            if n.group != guid && i != grp {
                for s in n.inputs.iter().flatten() {
                    assert_ne!(g.get(*s).unwrap().group, guid, "{} reads inside the group", n.name);
                }
            }
        }
        // straight wires, as without it
        let centre = |n: &Node| if n.kind == NodeKind::Dot { n.pos } else { [n.pos[0] + NODE_W * 0.5, n.pos[1] + NODE_H * 0.5] };
        for id in g.ids().collect::<Vec<_>>() {
            let n = g.get(id).unwrap();
            for src in n.inputs.iter().take(n.kind.input_names().len()).flatten() {
                let s = g.get(*src).unwrap();
                if n.kind != NodeKind::Dot && s.kind != NodeKind::Dot || n.group != s.group {
                    continue;
                }
                let (a, b) = (centre(s), centre(n));
                assert!((a[0] - b[0]).abs() < 0.01 || (a[1] - b[1]).abs() < 0.01, "{} -> {}: {:?} -> {:?}", s.name, n.name, a, b);
            }
        }
    }

    use super::*;

    #[test]
    fn crypto_jokers() {
        assert!(crypto_match("/ROOT/car/*", "/ROOT/car/body/renderShape"));
        assert!(crypto_match("*wheel?", "/ROOT/car/wheel2"));
        assert!(!crypto_match("*wheel?", "/ROOT/car/wheel12"));
        assert!(crypto_match("body", "body") && !crypto_match("body", "body2"));
        let e: Vec<(String, u32)> = ["/a/body", "/a/wheel1", "/a/wheel2", "/b/glass"].iter().enumerate().map(|(i, n)| (n.to_string(), i as u32)).collect();
        assert_eq!(crypto_select(&e, &crypto_patterns("/a/*\n-/a/wheel2")), vec![0, 1]);
        assert_eq!(crypto_select(&e, &crypto_patterns("\"/b/glass\", /a/body")), vec![0, 3]);
        assert_eq!(crypto_select(&e, &["nothing".into()]), Vec::<usize>::new());
    }

    /// A Render3D offers rgba first, then its passes, with or without a background (its pass
    /// list used to drop rgba, which is its pass 0).
    #[test]
    fn render3d_garde_rgba() {
        let sources = vec![std::sync::Arc::new(Source::synthetic(64, 64))];
        let mut g = Graph::default();
        let rd = g.add("Read1", NodeKind::read(0, String::new()), vec![], [0.0, 0.0]);
        let cam = g.add("Camera1", NodeKind::Camera(Box::default()), vec![None], [0.0, 0.0]);
        let card = g.add("Card1", NodeKind::Card(Box::default()), vec![Some(rd)], [0.0, 0.0]);
        for bg in [None, Some(rd)] {
            let r = g.add("Render3D1", NodeKind::Render3D(Box::default()), vec![bg, Some(card), Some(cam)], [0.0, 0.0]);
            let names: Vec<String> = g.layers(r, &sources).into_iter().map(|l| l.name).collect();
            assert_eq!(names.first().map(String::as_str), Some(RGBA), "{names:?}");
            assert_eq!(names.iter().filter(|n| *n == RGBA).count(), 1);
            for p in ["depth", "P", "N", "forward"] {
                assert!(names.iter().any(|n| n == p), "{p}: {names:?}");
            }
        }
    }

    #[test]
    fn display_referred_files_undo_the_aces_view() {
        let v = "ACES 2.0 - SDR 100 nits (Rec.709)";
        assert_eq!(display_referred_space("sRGB - Display", v), Some(image_io::InputSpace::OutputAcesSrgb));
        assert_eq!(display_referred_space("Rec.1886 Rec.709 - Display", v), Some(image_io::InputSpace::OutputAcesRec709));
        // another view (a plain display, no ACES look): nothing to undo
        assert_eq!(display_referred_space("sRGB - Display", "Un-tone-mapped"), None);
        assert_eq!(display_referred_space("sRGB (texture)", ""), None);
    }

    #[test]
    fn a_tagged_png_undoes_the_rec709_view_whatever_the_display() {
        use image_io::InputSpace::*;
        for viewer in [OutputAcesSrgb, OutputAcesRec709] {
            assert_eq!(settled_space(viewer, false, true, Some(Rec709Video)), Some(OutputAcesRec709));
            // as before: sRGB pictures and videos follow the viewer
            assert_eq!(settled_space(viewer, false, true, Some(Srgb)), Some(viewer));
            assert_eq!(settled_space(viewer, true, false, None), Some(viewer));
            // a DPX that declares Rec.709, and the other spaces, are left as detected
            assert_eq!(settled_space(viewer, false, false, Some(Rec709Video)), None);
            assert_eq!(settled_space(viewer, false, true, Some(LinearRec709)), None);
            assert_eq!(settled_space(viewer, false, true, None), None);
        }
    }

    #[test]
    fn constant_prend_le_format_de_l_image_mergee() {
        let sources = vec![std::sync::Arc::new(Source::synthetic(8000, 8000)), std::sync::Arc::new(Source::synthetic(1000, 750))];
        let mut g = Graph::default();
        let r0 = g.add("Read1", NodeKind::read(0, String::new()), vec![], [0.0, 0.0]);
        let r1 = g.add("Read2", NodeKind::read(1, String::new()), vec![], [0.0, 0.0]);
        let c = g.add("Constant1", NodeKind::Constant(Box::default()), vec![], [0.0, 0.0]);
        let m = g.add("Merge1", NodeKind::Merge, vec![Some(r1), Some(c)], [0.0, 0.0]);
        let _ = r0;
        assert_eq!(g.size(c, &sources), (1000, 750));
        assert_eq!(g.size(m, &sources), (1000, 750));
    }

    /// Every node that makes its own format (Constant, Kernel, Reformat, Crop, Crop Factor) is held
    /// to the same largest side, the one measured (4096 tiles: past it a Crop reads black on the
    /// processor's renderer), and `format_held` says so; a format within it is not held.
    #[test]
    fn a_format_typed_past_the_largest_side_is_held_for_every_node_that_makes_one() {
        let sources: Vec<std::sync::Arc<Source>> = Vec::new();
        let most = warp::MAX_SIDE;
        assert_eq!(most, 1_048_576);
        let mut g = Graph::default();
        let c = g.add("Constant1", NodeKind::Constant(Box::new(ConstantParams { width: 4_000_000, height: 9, ..Default::default() })), vec![], [0.0, 0.0]);
        let k = g.add("Kernel1", NodeKind::Kernel(Box::new(KernelParams { width: 5, height: u32::MAX, ..Default::default() })), vec![], [0.0, 0.0]);
        let small = g.add("Constant2", NodeKind::Constant(Box::new(ConstantParams { width: 64, height: 48, ..Default::default() })), vec![], [0.0, 0.0]);
        let rf = g.add("Reformat1", NodeKind::Reformat(Box::new(ReformatParams { mode: "format".into(), width: most + 1, height: most, ..Default::default() })), vec![Some(small)], [0.0, 0.0]);
        let cr = g.add("Crop1", NodeKind::Crop(Box::new(CropParams { reformat: true, area: Some([-3e9, 0.0, 3e9, 10.0]), ..Default::default() })), vec![Some(small)], [0.0, 0.0]);
        let cf = g.add("CropFactor1", NodeKind::CropFactor(Box::new(CropFactorParams { scale: 1e9, ..Default::default() })), vec![Some(small)], [0.0, 0.0]);
        for (id, held) in [(c, (most, 9)), (k, (5, most)), (rf, (most, most)), (cr, (most, 10)), (cf, (most, most))] {
            assert_eq!(g.size(id, &sources), held, "node {id}");
            assert_eq!(g.format_held(id, &sources), Some(held), "node {id}");
        }
        // within the limit: as typed, and not said held
        let fits = g.add("Reformat2", NodeKind::Reformat(Box::new(ReformatParams { mode: "format".into(), width: most, height: 7, ..Default::default() })), vec![Some(small)], [0.0, 0.0]);
        assert_eq!(g.size(fits, &sources), (most, 7));
        for id in [small, fits] {
            assert_eq!(g.format_held(id, &sources), None, "node {id}");
        }
        // bypassed, a Reformat passes its input's format through: nothing is held
        g.get_mut(rf).unwrap().disabled = true;
        assert_eq!((g.size(rf, &sources), g.format_held(rf, &sources)), ((64, 48), None));
        // a Kernel with an image input is in that image's format, whatever is typed in it
        let ki = g.add("Kernel2", NodeKind::Kernel(Box::new(KernelParams { width: u32::MAX, height: u32::MAX, inputs: 1, ..Default::default() })), vec![Some(small)], [0.0, 0.0]);
        assert_eq!((g.size(ki, &sources), g.format_held(ki, &sources)), ((64, 48), None));
    }

    #[test]
    fn a_scene_with_a_loop_opens_without_it() {
        // two Dots reading each other under a Grade, and a Blur reading itself: wires `connect` refuses
        let mut g = Graph::default();
        let r = g.add("Read1", NodeKind::read(0, String::new()), vec![], [0.0, 0.0]);
        let a = g.add("Dot1", NodeKind::Dot, vec![Some(r)], [0.0, 60.0]);
        let b = g.add("Dot2", NodeKind::Dot, vec![Some(a)], [0.0, 120.0]);
        let top = g.add("Grade1", NodeKind::Grade, vec![Some(b)], [0.0, 180.0]);
        let own = g.add("Blur1", NodeKind::Blur, vec![None], [200.0, 0.0]);
        g.get_mut(a).unwrap().inputs[0] = Some(b);
        g.get_mut(own).unwrap().inputs[0] = Some(own);
        let back = Graph::from_ron_str(&g.to_ron_string()).unwrap();
        // one wire of each loop emptied, the others kept
        assert!(back.ids().all(|i| back.get(i).unwrap().inputs.iter().flatten().all(|&s| !back.depends_on(s, i))));
        assert_eq!(back.get(own).unwrap().inputs[0], None);
        assert_eq!(back.get(top).unwrap().inputs[0], Some(b));
        assert_eq!([a, b].iter().filter(|&&i| back.get(i).unwrap().inputs[0].is_some()).count(), 1);
        // the walk up the inputs ends (the Grade's layers: those of an empty input)
        let _ = back.layers(top, &[]);
        // a scene without a loop keeps every wire
        let mut plain = Graph::default();
        let r = plain.add("Read1", NodeKind::read(0, String::new()), vec![], [0.0, 0.0]);
        let x = plain.add("Dot1", NodeKind::Dot, vec![Some(r)], [0.0, 60.0]);
        let m = plain.add("Merge1", NodeKind::Merge, vec![Some(x), Some(r), Some(x)], [0.0, 120.0]);
        let before = plain.get(m).unwrap().inputs.clone();
        assert!(plain.cut_loops().is_empty());
        assert!(Graph::from_ron_str(&plain.to_ron_string()).unwrap().loops_cut.is_empty());
        // the emptied inputs are kept for the window's notice: the Blur's own, and one of the two Dots'
        let mut cut = back.loops_cut.clone();
        cut.sort();
        assert_eq!(cut.len(), 2);
        assert!(cut.contains(&(own, 0)) && (cut.contains(&(a, 0)) || cut.contains(&(b, 0))), "{cut:?}");
        assert!(cut.iter().all(|&(n, k)| back.get(n).unwrap().inputs[k].is_none()));
        assert_eq!(plain.get(m).unwrap().inputs, before);
    }

    #[test]
    fn graph_roundtrip_ron() {
        let mut g = Graph::default();
        let r = g.add("Read1", NodeKind::read(0, String::new()), vec![], [10.0, 20.0]);
        let gr = g.add("Grade1", NodeKind::Grade, vec![Some(r)], [10.0, 80.0]);
        let s = g.add("Shuffle1", NodeKind::Shuffle { layer: "N".into() }, vec![Some(r)], [200.0, 80.0]);
        let m = g.add("Merge1", NodeKind::Merge, vec![Some(gr), Some(s)], [10.0, 140.0]);
        let c = g.add(
            "Crypto1",
            NodeKind::Cryptomatte { layer: "crypto_obj".into(), selection: vec!["/ROOT/a".into()], matte_only: true, preview: true, strokes: vec![], edge_colours: false },
            vec![Some(r)],
            [300.0, 80.0],
        );
        g.get_mut(gr).unwrap().params[3] = 1.7;
        g.get_mut(m).unwrap().disabled = true;
        assert!(!g.connect(m, r, 0), "loop refused");
        g.viewer[0] = Some(gr);
        g.viewer[2] = Some(c);
        g.viewer_active = 2;
        let path = std::env::temp_dir().join("adam_graph_test.ron");
        g.save(&path).unwrap();
        let back = Graph::load(&path).unwrap();
        assert_eq!(back.ids().count(), 5);
        assert_eq!(back.get(gr).unwrap().params[3], 1.7);
        assert!(back.get(m).unwrap().disabled);
        assert_eq!(back.get(m).unwrap().inputs, vec![Some(gr), Some(s), None]);
        assert_eq!(&back.viewer[..4], &[Some(gr), None, Some(c), None]);
        assert_eq!(back.viewer_active, 2);
        assert_eq!(back.viewed(), Some(c));
        assert_eq!(back.get(s).unwrap().kind, NodeKind::Shuffle { layer: "N".into() });
        assert_eq!(back.get(c).unwrap().kind, g.get(c).unwrap().kind);
        assert_eq!(back.source_of(c), Some(0));
    }

    #[test]
    fn a_scene_with_the_active_viewer_input_past_the_last_opens_on_the_first() {
        let mut g = Graph::default();
        let a = g.add("Dot1", NodeKind::Dot, vec![], [0.0, 0.0]);
        g.viewer[0] = Some(a);
        g.viewer_active = 12;
        let mut back = Graph::from_ron_str(&g.to_ron_string()).unwrap();
        assert_eq!(back.viewer_active, 0);
        assert_eq!(back.viewed(), Some(a));
        assert!(back.set_viewed(None));
        // an input in the list is kept
        g.viewer_active = VIEWER_INPUTS - 1;
        assert_eq!(Graph::from_ron_str(&g.to_ron_string()).unwrap().viewer_active, VIEWER_INPUTS - 1);
    }

    /// A scene of an older build, with its four viewer inputs, opens with the same inputs and
    /// the five new ones empty; a single viewer writes no list of viewers.
    #[test]
    fn a_scene_with_four_viewer_inputs_opens_with_nine() {
        let mut g = Graph::default();
        let a = g.add("Dot1", NodeKind::Dot, vec![], [0.0, 0.0]);
        let b = g.add("Dot2", NodeKind::Dot, vec![], [0.0, 0.0]);
        g.viewer[0] = Some(a);
        g.viewer[3] = Some(b);
        g.viewer_locked[3] = true;
        g.viewer_active = 3;
        let text = g.to_ron_string();
        assert!(!text.contains("viewers") && !text.contains("current_viewer") && !text.contains("buffered"), "{text}");
        // the same scene as an older build wrote it
        let nine = "viewer:(Some(0),None,None,Some(1),None,None,None,None,None)";
        let locks = "viewer_locked:(false,false,false,true,false,false,false,false,false)";
        assert!(text.contains(nine) && text.contains(locks), "{text}");
        let old = text.replace(nine, "viewer:(Some(0),None,None,Some(1))").replace(locks, "viewer_locked:(false,false,false,true)");
        let back = Graph::from_ron_str(&old).unwrap();
        assert_eq!(back.viewer[0], Some(a));
        assert_eq!(back.viewer[3], Some(b));
        assert!(back.viewer[4..].iter().all(Option::is_none));
        assert!(back.viewer_locked[3] && !back.viewer_locked[4]);
        assert_eq!(back.viewed(), Some(b));
        assert_eq!(back.viewer_count(), 1);
        // a list longer than the build knows: the inputs past the last dropped
        let long = text.replace(nine, "viewer:(Some(0),None,None,Some(1),None,None,None,None,None,Some(1),Some(0))");
        assert_eq!(Graph::from_ron_str(&long).unwrap().viewer[3], Some(b));
    }

    /// Several viewers: each keeps its own inputs, the current one's in the live fields (seen by
    /// the keys and the tools), all of them saved and read back; removing one keeps the others.
    #[test]
    fn viewers_keep_their_own_inputs() {
        let mut g = Graph::default();
        let a = g.add("Dot1", NodeKind::Dot, vec![], [0.0, 0.0]);
        let b = g.add("Dot2", NodeKind::Dot, vec![], [0.0, 0.0]);
        let c = g.add("Dot3", NodeKind::Dot, vec![], [0.0, 0.0]);
        g.set_viewed(Some(a));
        assert_eq!(g.viewer_count(), 1);
        let v2 = g.add_viewer().unwrap();
        assert_eq!((v2, g.viewer_count(), g.current_viewer), (1, 2, 0));
        assert!(g.switch_viewer(v2));
        assert_eq!(g.viewed(), None, "a new viewer shows nothing");
        g.set_viewer(4, Some(b));
        g.viewer_active = 4;
        assert_eq!(g.viewed(), Some(b));
        assert_eq!(g.viewed_by(0), Some(a));
        assert_eq!(g.viewed_by(1), Some(b));
        assert!(!g.switch_viewer(5), "no such viewer");
        // saved with viewer 2 current, read back the same
        let back = Graph::from_ron_str(&g.to_ron_string()).unwrap();
        assert_eq!((back.current_viewer, back.viewer_count()), (1, 2));
        assert_eq!(back.viewed(), Some(b));
        assert_eq!(back.viewed_by(0), Some(a));
        // back to viewer 1: its inputs again, viewer 2's kept
        let mut g = back;
        assert!(g.switch_viewer(0));
        assert_eq!(g.viewed(), Some(a));
        assert_eq!(g.viewer_inputs(1).unwrap().inputs[4], Some(b));
        // a third viewer, then the second removed: the third moves down, the current one stays
        let v3 = g.add_viewer().unwrap();
        g.switch_viewer(v3);
        g.set_viewed(Some(c));
        g.remove_viewer(1);
        assert_eq!((g.viewer_count(), g.current_viewer), (2, 1));
        assert_eq!(g.viewed(), Some(c));
        assert_eq!(g.viewed_by(0), Some(a));
        // the current one removed: the first becomes current; one left is no list any more
        g.remove_viewer(1);
        assert_eq!((g.viewer_count(), g.current_viewer), (1, 0));
        assert!(g.viewers.is_empty());
        assert_eq!(g.viewed(), Some(a));
        assert!(!g.remove_viewer(0), "the last viewer stays");
        // a node removed leaves every viewer
        let v = g.add_viewer().unwrap();
        g.switch_viewer(v);
        g.set_viewed(Some(a));
        g.remove(a);
        assert_eq!(g.viewed(), None);
        assert_eq!(g.viewed_by(0), None);
        // no more than MAX_VIEWERS
        while g.add_viewer().is_some() {}
        assert_eq!(g.viewer_count(), MAX_VIEWERS);
    }

    /// The node buffer is saved with the scene (by uid) and follows the node, not its index.
    #[test]
    fn the_node_buffer_is_saved_by_uid() {
        let mut g = Graph::default();
        let a = g.add("Dot1", NodeKind::Dot, vec![], [0.0, 0.0]);
        let b = g.add("Dot2", NodeKind::Dot, vec![], [0.0, 0.0]);
        assert!(g.toggle_buffer(b));
        assert!(g.is_buffered(b) && !g.is_buffered(a));
        let back = Graph::from_ron_str(&g.to_ron_string()).unwrap();
        assert!(back.is_buffered(b) && !back.is_buffered(a));
        assert!(!g.toggle_buffer(b));
        assert!(!g.is_buffered(b));
        assert!(!g.to_ron_string().contains("buffered"));
    }

    #[test]
    fn manifest_parsing() {
        let attrs = vec![
            ("cryptomatte/abc1234/name".to_string(), "crypto_obj".to_string()),
            ("cryptomatte/abc1234/manifest".to_string(), r#"{"/ROOT/car":"3f800000","/ROOT/floor":"ff56ae63"}"#.to_string()),
            ("cryptomatte/abc1234/hash".to_string(), "MurmurHash3_32".to_string()),
        ];
        let m = parse_manifests(&attrs);
        assert_eq!(m.len(), 1);
        assert_eq!(m[0].layer, "crypto_obj");
        assert_eq!(m[0].entries[0], ("/ROOT/car".to_string(), 0x3f800000));
    }

    /// A multi-part render: each Cryptomatte's attributes on its own parts, none on the beauty's.
    /// Both are known, once each.
    #[test]
    fn every_part_gives_its_cryptomatte() {
        let crypto = |key: &str, layer: &str| {
            vec![
                (format!("cryptomatte/{key}/name"), layer.to_string()),
                (format!("cryptomatte/{key}/manifest"), r#"{"/a":"3f800000"}"#.to_string()),
            ]
        };
        let parts = [vec![], crypto("1111111", "CryptoObject"), crypto("1111111", "CryptoObject"), crypto("2222222", "CryptoMaterial"), crypto("2222222", "CryptoMaterial")];
        let m = manifests_of_parts(parts.iter().map(|a| a.as_slice()));
        assert_eq!(m.iter().map(|m| m.layer.as_str()).collect::<Vec<_>>(), ["CryptoMaterial", "CryptoObject"]);
    }

    fn layer(name: &str, n: usize, float: bool) -> LayerDesc {
        LayerDesc { name: name.into(), channels: ["R", "G", "B", "A"][..n].iter().map(|c| c.to_string()).collect(), float }
    }

    /// A render's Cryptomatte ranks are known without base layer, by the file's attributes or
    /// by their `<stem>00`, `<stem>01` family of four float channels; light groups are not.
    #[test]
    fn crypto_layers_without_base_layer() {
        let layers = vec![
            layer("rgba", 4, false),
            layer("objects00", 4, true),
            layer("objects01", 4, true),
            layer("objects02", 4, true),
            layer("light00", 3, false),
            layer("light01", 3, false),
            layer("CryptoMaterial00", 4, true),
        ];
        let none: &[CryptoManifest] = &[];
        for n in ["objects00", "objects01", "objects02", "CryptoMaterial00"] {
            assert!(is_crypto_layer(n, &layers, none), "{n}");
        }
        for n in ["rgba", "light00", "light01"] {
            assert!(!is_crypto_layer(n, &layers, none), "{n}");
        }
        // named by the file: a single rank (depth 2) too
        let m = [CryptoManifest { layer: "ids".into(), entries: vec![] }];
        let one = vec![layer("ids00", 4, true)];
        assert!(is_crypto_layer("ids00", &one, &m));
        assert!(!is_crypto_layer("ids00", &one, none));
        assert!(!is_crypto_layer("é0", &one, none));
    }

    /// Alt+A on a render whose Cryptomattes have no base layer: no Shuffle for their ranks among
    /// the technical passes.
    #[test]
    fn recompose_skips_crypto_ranks() {
        let mut g = Graph::default();
        let read = g.add("Read1", NodeKind::read(0, "a.exr"), vec![], [0.0, 0.0]);
        let mut layers: Vec<LayerDesc> = ["rgba", "diffuse_direct", "diffuse_indirect", "diffuse_albedo", "N"].iter().map(|n| layer(n, 3, false)).collect();
        for n in ["CryptoObject00", "CryptoObject01", "CryptoObject02", "mat00", "mat01", "mat02"] {
            layers.push(layer(n, 4, true));
        }
        let m = [CryptoManifest { layer: "mat".into(), entries: vec![] }];
        g.build_recompose_with(read, &layers, &m).unwrap();
        let shuffled: Vec<String> = g
            .ids()
            .filter_map(|i| match &g.get(i).unwrap().kind {
                NodeKind::Shuffle { layer } => Some(layer.clone()),
                _ => None,
            })
            .collect();
        assert!(shuffled.contains(&"N".to_string()));
        assert!(!shuffled.iter().any(|l| l.starts_with("CryptoObject") || l.starts_with("mat")), "{shuffled:?}");
    }
}

#[cfg(test)]
mod clipboard_tests {
    use super::*;

    #[test]
    fn grade_wheel_single_points_read_as_rgb() {
        // a GradeWheel saved when its black / white points were one number each
        let old: GradeWheelParams = ron::from_str("(blackpoint: 0.1, whitepoint: 0.9, mix: 1.0)").unwrap();
        assert_eq!((old.blackpoint, old.whitepoint), ([0.1; 3], [0.9; 3]));
        let new: GradeWheelParams = ron::from_str("(blackpoint: (0.1, 0.2, 0.3))").unwrap();
        assert_eq!((new.blackpoint, new.whitepoint), ([0.1, 0.2, 0.3], [1.0; 3]));
    }

    #[test]
    fn grade_wheel_scene_opens_as_grade_classic() {
        let mut g = Graph::default();
        g.add("W", NodeKind::GradeClassic(Box::default()), vec![None, None], [0.0, 0.0]);
        let text = g.to_ron_string();
        let start = text.find("GradeClassic((").unwrap();
        let end = start + text[start..].find("))").unwrap() + 2;
        let text = format!("{}GradeWheel((gain: (0.5, 0.0, 0.0), lift: (0.1, 0.1, 0.1))){}", &text[..start], &text[end..]);
        let g2 = Graph::from_ron_str(&text).unwrap();
        let n = g2.ids().find_map(|i| g2.get(i)).unwrap();
        let NodeKind::GradeClassic(p) = &n.kind else { panic!("{:?}", n.kind) };
        assert_eq!(p.gain, [1.5, 1.0, 1.0, 1.0]);
        assert!((p.lift[0] - 0.15).abs() < 1e-6 && (p.lift[1] - 0.1).abs() < 1e-6);
    }

    #[test]
    fn ancien_nom_du_grade_classique() {
        let mut g = Graph::default();
        let p = GradeClassicParams { gain: [1.3, 0.9, 1.1, 1.0], ..Default::default() };
        g.add("G1", NodeKind::GradeClassic(Box::new(p.clone())), vec![], [0.0, 0.0]);
        let old = g.to_ron_string().replace("GradeClassic(", "AncienGrade(");
        let back = Graph::from_ron_str(&old).unwrap();
        let n = back.nodes.iter().flatten().next().unwrap();
        assert_eq!(n.kind, NodeKind::GradeClassic(Box::new(p)));
        // another unknown type (a newer Gear Comp's node) opens as an unknown node holding its text
        let other = Graph::from_ron_str(&old.replace("AncienGrade(", "AncienBlur(")).unwrap();
        assert!(matches!(&other.nodes.iter().flatten().next().unwrap().kind, NodeKind::Unknown { kind, ron, .. } if kind == "AncienBlur" && ron.starts_with("AncienBlur(")));
        // a broken file stays an error
        assert!(Graph::from_ron_str(&old.replace("AncienGrade(", "AncienBlur((")).is_err());
    }

    #[test]
    fn a_rename_keeps_names_unique_and_never_empty() {
        let mut g = Graph::default();
        let a = g.add("BlurA", NodeKind::Blur, vec![], [0.0, 0.0]);
        let b = g.add("BlurB", NodeKind::Blur, vec![], [0.0, 100.0]);
        assert_eq!(g.free_name(b, "BlurB", "BlurA"), "BlurA1");
        assert_eq!(g.free_name(b, "BlurB", "  "), "BlurB");
        assert_eq!(g.free_name(a, "BlurA", "BlurA"), "BlurA");
        assert_eq!(g.free_name(b, "BlurB", " Soft "), "Soft");
    }

    /// A new node never takes a name another node has: the Node menu names it after its type and the
    /// count of nodes ("Grade3" with Read1, Grade2, Grade3, once Grade2 was deleted), a dropped file
    /// after the file, the agent after its type; two nodes of one name made `gear-comp --write`
    /// and the expressions take the first of them.
    #[test]
    fn a_new_node_takes_a_free_name() {
        let mut g = Graph::default();
        g.add("Read1", NodeKind::Blur, vec![], [0.0, 0.0]);
        let g2 = g.add("Grade2", NodeKind::Blur, vec![], [0.0, 100.0]);
        let g3 = g.add("Grade3", NodeKind::Blur, vec![], [0.0, 200.0]);
        g.remove(g2);
        let name = format!("Grade{}", g.ids().count() + 1);
        let g4 = g.add(&name, NodeKind::Blur, vec![], [0.0, 300.0]);
        assert_eq!(g.get(g3).unwrap().name, "Grade3");
        assert_ne!(g.get(g4).unwrap().name, "Grade3");
        // the agent's "Write" twice, a plate dropped twice
        let w1 = g.add("Write", NodeKind::Blur, vec![], [0.0, 400.0]);
        let w2 = g.add("Write", NodeKind::Blur, vec![], [0.0, 500.0]);
        let p1 = g.add("plate", NodeKind::Blur, vec![], [0.0, 600.0]);
        let p2 = g.add("plate", NodeKind::Blur, vec![], [0.0, 700.0]);
        assert_eq!((g.get(w1).unwrap().name.as_str(), g.get(p1).unwrap().name.as_str()), ("Write", "plate"));
        assert_eq!((g.get(w2).unwrap().name.as_str(), g.get(p2).unwrap().name.as_str()), ("Write1", "plate1"));
        let mut names: Vec<&str> = g.ids().map(|i| g.get(i).unwrap().name.as_str()).collect();
        let all = names.len();
        names.sort_unstable();
        names.dedup();
        assert_eq!(names.len(), all, "{names:?}");
    }

    #[test]
    fn copy_paste_keeps_internal_links_and_attaches_head() {
        let mut g = Graph::default();
        let r = g.add("Read1", NodeKind::Dot, vec![], [0.0, 0.0]);
        let a = g.add("Grade1", NodeKind::Grade, vec![Some(r)], [0.0, 100.0]);
        let b = g.add("Blur1", NodeKind::Blur, vec![Some(a)], [0.0, 200.0]);
        let text = g.copy_nodes(&[a, b]).unwrap();
        let new = g.paste_nodes(&text, [500.0, 0.0], None).unwrap();
        assert_eq!(new.len(), 2);
        let (na, nb) = (g.get(new[0]).unwrap(), g.get(new[1]).unwrap());
        assert_eq!(na.name, "Grade2");
        assert_eq!(nb.inputs[0], Some(new[0]), "internal link made again");
        assert_eq!(na.inputs[0], Some(r), "outside source kept");
        assert_eq!(na.pos, [500.0, 0.0]);
        let new2 = g.paste_nodes(&text, [0.0, 0.0], Some(b)).unwrap();
        assert_eq!(g.get(new2[0]).unwrap().inputs[0], Some(b), "head connected to the selection");
        assert!(g.paste_nodes("hello", [0.0, 0.0], None).is_none());
    }

    #[test]
    fn a_pasted_node_never_reads_itself() {
        // Blur1 -> Blur2, Blur2 copied alone, Blur1 deleted: the copy takes Blur1's free number and
        // name, and was linked to itself as its own external input
        let mut g = Graph::default();
        let a = g.add("Blur1", NodeKind::Blur, vec![], [0.0, 0.0]);
        let b = g.add("Blur2", NodeKind::Blur, vec![Some(a)], [0.0, 100.0]);
        let text = g.copy_nodes(&[b]).unwrap();
        g.remove(a);
        let new = g.paste_nodes(&text, [300.0, 0.0], None).unwrap();
        assert_ne!(g.get(new[0]).unwrap().inputs[0], Some(new[0]), "linked to itself");
        // attached to a node deleted since (a stale selection): the copy takes its number
        let gone = g.add("Grade1", NodeKind::Grade, vec![], [0.0, 300.0]);
        let text = g.copy_nodes(&[b]).unwrap();
        g.remove(gone);
        let new = g.paste_nodes(&text, [300.0, 300.0], Some(gone)).unwrap();
        assert_ne!(g.get(new[0]).unwrap().inputs[0], Some(new[0]), "attached to itself");
    }
}

#[cfg(test)]
mod roto_shape_tool_tests {
    use super::*;

    fn square(bspline: bool, closed: bool) -> RotoShape {
        let points = [[0.0, 0.0], [100.0, 0.0], [100.0, 100.0], [0.0, 100.0]].map(|p| RotoPoint { p, ..Default::default() }).to_vec();
        RotoShape { points, closed, bspline, ..Default::default() }
    }

    fn nearest(pl: &[[f32; 2]], q: [f32; 2]) -> f32 {
        pl.iter().map(|p| ((p[0] - q[0]).powi(2) + (p[1] - q[1]).powi(2)).sqrt()).fold(f32::MAX, f32::min)
    }

    #[test]
    fn bspline_stays_inside_its_points_and_tension_pulls_it() {
        let sh = square(true, true);
        let pl = sh.polyline();
        assert!(pl.len() > 16);
        assert!(pl.iter().all(|p| (0.0..=100.0).contains(&p[0]) && (0.0..=100.0).contains(&p[1])), "{pl:?}");
        let loose = nearest(&pl, [100.0, 0.0]);
        assert!(loose > 20.0, "a plain B-spline passes away from its corners: {loose}");
        let mut tight = sh.clone();
        tight.points[1].tension = ROTO_TENSION_MAX;
        let d = nearest(&tight.polyline(), [100.0, 0.0]);
        assert!(d < 2.0, "full tension passes through the point: {d}");
        tight.points[1].tension = -2.0;
        assert!(nearest(&tight.polyline(), [100.0, 0.0]) > loose, "negative tension: farther");
    }

    #[test]
    fn open_bspline_reaches_its_ends_and_points_can_be_added() {
        let mut sh = square(true, false);
        let pl = sh.polyline();
        assert!(nearest(&pl, [0.0, 0.0]) < 1e-3 && nearest(&pl, [0.0, 100.0]) < 1e-3);
        assert_eq!(sh.curve_segments(), 5);
        let i = sh.add_point_on_curve(2, 0.5);
        assert_eq!(sh.points.len(), 5);
        assert!(i > 0 && i < 5);
        let mut closed = square(true, true);
        let i = closed.add_point_on_curve(1, 0.5);
        assert_eq!((closed.points.len(), i), (5, 2));
        // a Bézier shape keeps its exact split
        let mut bez = square(false, true);
        assert_eq!(bez.add_point_on_curve(0, 0.5), 1);
        assert_eq!(bez.points[1].p, [50.0, 0.0]);
    }

    #[test]
    fn shapes_without_the_new_settings_are_written_as_before() {
        let text = ron::to_string(&square(false, true)).unwrap();
        assert!(!text.contains("bspline") && !text.contains("tension"), "{text}");
        let mut b = square(true, true);
        b.points[2].tension = 1.5;
        let back: RotoShape = ron::from_str(&ron::to_string(&b).unwrap()).unwrap();
        assert_eq!(back, b);
        // a shape of an older build reads as a Bézier with no tension
        let old: RotoShape = ron::from_str("(name: \"Bezier1\", points: [(p: (1.0, 2.0))], closed: true)").unwrap();
        assert!(!old.bspline && old.points[0].tension == 0.0);
    }

    #[test]
    fn rectangle_ellipse_and_sketch() {
        let r = RotoShape::rectangle([50.0, 80.0], [10.0, 20.0]);
        assert_eq!(r.points.iter().map(|p| p.p).collect::<Vec<_>>(), vec![[10.0, 20.0], [50.0, 20.0], [50.0, 80.0], [10.0, 80.0]]);
        assert!(r.closed);
        let e = RotoShape::ellipse([-100.0, -100.0], [100.0, 100.0]);
        for p in e.polyline() {
            let d = (p[0] * p[0] + p[1] * p[1]).sqrt();
            assert!((d - 100.0).abs() < 0.1, "{d}");
        }
        // a circle drawn by hand: a few points, the shape close to it
        let path: Vec<[f32; 2]> = (0..360).map(|k| (k as f32).to_radians()).map(|a| [200.0 + 100.0 * a.cos(), 200.0 + 100.0 * a.sin()]).collect();
        let s = RotoShape::sketch(&path, 2.0).unwrap();
        assert!(s.closed && s.points.len() >= 6 && s.points.len() < 60, "{}", s.points.len());
        for p in s.polyline() {
            let d = ((p[0] - 200.0).powi(2) + (p[1] - 200.0).powi(2)).sqrt();
            assert!((d - 100.0).abs() < 4.0, "{d}");
        }
        assert!(RotoShape::sketch(&[[0.0, 0.0], [1.0, 1.0]], 2.0).is_none());
    }

    #[test]
    fn affine_moves_points_and_turns_their_tangents() {
        let a = Affine2::about([10.0, 10.0], std::f32::consts::FRAC_PI_2, 1.0, 1.0);
        let q = a.point([20.0, 10.0]);
        assert!((q[0] - 10.0).abs() < 1e-4 && (q[1] - 20.0).abs() < 1e-4, "{q:?}");
        let pt = a.roto_point(&RotoPoint { p: [20.0, 10.0], tout: [5.0, 0.0], feather: [0.0, 3.0], tension: 2.0, ..Default::default() });
        assert!((pt.tout[0]).abs() < 1e-4 && (pt.tout[1] - 5.0).abs() < 1e-4);
        assert!((pt.feather[0] + 3.0).abs() < 1e-4 && pt.tension == 2.0);
        let s = Affine2 { translate: [1.0, 2.0], ..Affine2::about([0.0; 2], 0.0, 2.0, 3.0) };
        assert_eq!(s.point([1.0, 1.0]), [3.0, 5.0]);
    }
}

#[cfg(test)]
mod paint_tool_tests {
    use super::*;

    fn stroke(tool: PaintTool, effect: f32) -> PaintStroke {
        let st = Stroke { add: true, radius: 20.0, hardness: 0.5, opacity: 1.0, flow: 1.0, spacing: 0.25, points: vec![[0.0, 0.0], [100.0, 0.0]] };
        PaintStroke { tool, stroke: st, color: [1.0; 4], offset: [0.0; 2], lifetime: Lifetime::All, effect }
    }

    #[test]
    fn effect_is_left_out_at_zero_and_defaults_per_tool() {
        let text = ron::to_string(&stroke(PaintTool::Paint, 0.0)).unwrap();
        assert!(!text.contains("effect"), "{text}");
        let b = stroke(PaintTool::Burn, 2.5);
        let back: PaintStroke = ron::from_str(&ron::to_string(&b).unwrap()).unwrap();
        assert_eq!(back, b);
        assert_eq!(stroke(PaintTool::Dodge, 0.0).effect_or_default(), 1.0);
        assert_eq!(stroke(PaintTool::Blur, 0.0).effect_or_default(), 6.0);
        assert_eq!(stroke(PaintTool::Smear, 0.0).effect_or_default(), 20.0);
        assert_eq!(stroke(PaintTool::Sharpen, 3.0).effect_or_default(), 3.0);
    }

    #[test]
    fn the_tools_that_read_the_image_below() {
        let reads: Vec<PaintTool> = PaintTool::ALL.into_iter().filter(|t| t.reads_below()).collect();
        assert_eq!(reads, vec![PaintTool::Clone, PaintTool::Blur, PaintTool::Sharpen, PaintTool::Smear]);
        // every tool has its own kernel number
        let mut codes: Vec<u32> = PaintTool::ALL.iter().map(|t| t.code()).collect();
        codes.sort();
        assert_eq!(codes, (0..8).collect::<Vec<_>>());
    }

    #[test]
    fn smear_picks_up_behind_the_stroke() {
        let dabs = stroke(PaintTool::Smear, 0.0).stroke.dabs_in([-1e4, -1e4, 1e4, 1e4]);
        let offs = PaintStroke::smear_offsets(&dabs, 15.0);
        assert_eq!(offs.len(), dabs.len());
        // a stroke going right picks up 15 px to its left, the first dabs too
        for o in [offs[0], offs[offs.len() / 2], *offs.last().unwrap()] {
            assert!((o[0] + 15.0).abs() < 1e-3 && o[1].abs() < 1e-3, "{o:?}");
        }
        assert_eq!(PaintStroke::smear_offsets(&[[3.0, 3.0]], 15.0), vec![[0.0, 0.0]]);
    }
}

#[cfg(test)]
mod roto_tests {
    use super::*;

    fn circle() -> RotoShape {
        let k = 0.5523 * 100.0;
        let pts = [([0.0, -100.0], [-k, 0.0], [k, 0.0]), ([100.0, 0.0], [0.0, -k], [0.0, k]), ([0.0, 100.0], [k, 0.0], [-k, 0.0]), ([-100.0, 0.0], [0.0, k], [0.0, -k])];
        RotoShape { points: pts.iter().map(|&(p, tin, tout)| RotoPoint { p, tin, tout, ..Default::default() }).collect(), closed: true, ..Default::default() }
    }

    #[test]
    fn polyline_follows_the_circle() {
        let pl = circle().polyline();
        for p in &pl {
            let r = (p[0] * p[0] + p[1] * p[1]).sqrt();
            assert!((r - 100.0).abs() < 0.1, "radius {r}");
        }
    }

    #[test]
    fn outward_normal_points_out_both_ways() {
        let sq = |pts: &[[f32; 2]]| RotoShape { points: pts.iter().map(|&p| RotoPoint { p, ..Default::default() }).collect(), closed: true, ..Default::default() };
        let cw = sq(&[[0.0, 0.0], [10.0, 0.0], [10.0, 10.0], [0.0, 10.0]]);
        let ccw = sq(&[[0.0, 0.0], [0.0, 10.0], [10.0, 10.0], [10.0, 0.0]]);
        // corner (10, 0): outside = x+ and y-
        let n = cw.outward_normal(1);
        assert!(n[0] > 0.0 && n[1] < 0.0, "{n:?}");
        let n = ccw.outward_normal(3);
        assert!(n[0] > 0.0 && n[1] < 0.0, "{n:?}");
    }

    #[test]
    fn inserting_a_point_keeps_the_curve() {
        let mut c = circle();
        c.insert_point(1, 0.37);
        assert_eq!(c.points.len(), 5);
        for p in &c.polyline() {
            let r = (p[0] * p[0] + p[1] * p[1]).sqrt();
            assert!((r - 100.0).abs() < 0.1, "radius {r}");
        }
    }
}

#[cfg(test)]
mod jobs_ring_tests {
    use super::*;

    #[test]
    fn bounded_submissions_restart_the_ring() {
        use physical_flare::gpu::block_on;
        let mut desc = wgpu::InstanceDescriptor::new_without_display_handle();
        desc.backends = wgpu::Backends::from_env().unwrap_or(wgpu::Backends::VULKAN);
        let instance = wgpu::Instance::new(desc);
        let Ok(adapter) = block_on(instance.request_adapter(&wgpu::RequestAdapterOptions { force_fallback_adapter: true, ..Default::default() }))
        else {
            return;
        };
        if !soft_gpu::is_usable_cpu(&adapter.get_info()) {
            return;
        }
        let (device, queue) =
            block_on(adapter.request_device(&wgpu::DeviceDescriptor { required_limits: adapter.limits(), ..Default::default() })).unwrap();
        let mut e = Engine::new(device, queue, 64 << 20);
        e.submit_budget = Some(2);
        let jobs: Vec<_> = (0..5).map(|i| Job::new(i, 0, TileCoord { tx: 0, ty: 0 }, TILE, TILE, [i as f32 + 1.0; 16])).collect();
        e.begin_frame();
        // One job fits here. The next batch must wrap while there is still budget.
        e.jobs_off = JOBS_RING_BYTES - BATCH_MAX as u64 * JOB_BYTES;
        e.dispatch(Kernel::Fill, &jobs[..1]);
        assert!(!jobs_window_fits(e.jobs_off));
        e.dispatch(Kernel::Fill, &jobs[1..]);
        e.end_frame();
        assert_eq!(e.submit_max_jobs, 2);
        assert!(e.submits >= 3);
        for i in 0..5 {
            let b = half::f16::from_f32(i as f32 + 1.0).to_bits() as u32;
            let words = e.read_tile([i, NONE]);
            assert_eq!(words.len(), SLOT_U32 as usize);
            assert!(words.iter().all(|&v| v == b | (b << 16)));
        }
        assert!(e.gpu_errors().is_empty(), "{:?}", e.gpu_errors());
    }

    /// The kernels bind `BATCH_MAX` jobs at the batch's offset whatever its size: a small batch
    /// written near the end of the ring had its window past the end, which the card refuses
    /// (a validation error, the frame lost); the ring starts again before that.
    #[test]
    fn a_batch_near_the_end_of_the_ring_starts_it_again() {
        let window = BATCH_MAX as u64 * JOB_BYTES;
        let near_end = (JOBS_RING_BYTES - 10 * JOB_BYTES) & !255;
        assert!(!jobs_window_fits(near_end));
        assert!(jobs_window_fits(0));
        assert!(jobs_window_fits(JOBS_RING_BYTES - window));
        assert!(!jobs_window_fits(JOBS_RING_BYTES - window + 256));
    }
}

#[cfg(test)]
mod time_node_hash_tests {
    use super::*;

    /// Constant → Grade (multiply keyed at 1, 20 and 100, linear) → `time` node → Grade.
    fn graph(time: NodeKind) -> (Graph, usize, usize, usize) {
        let mut g = Graph::default();
        let c = g.add("Constant1", NodeKind::Constant(Box::default()), vec![], [0.0, 0.0]);
        let grade = g.add("Grade1", NodeKind::Grade, vec![Some(c)], [0.0, 1.0]);
        let mut curve = anim::Curve::default();
        for (f, v) in [(1.0, 1.0), (20.0, 2.0), (100.0, 3.0)] {
            curve.keys.push(anim::Key { frame: f, value: v, interp: anim::Interp::Linear, auto: false, ..Default::default() });
        }
        g.get_mut(grade).unwrap().anim.insert("/params/4".into(), curve);
        let t = g.add("Time1", time, vec![Some(grade)], [0.0, 2.0]);
        let below = g.add("Grade2", NodeKind::Grade, vec![Some(t)], [0.0, 3.0]);
        (g, grade, t, below)
    }

    fn at(g: &mut Graph, f: i32) {
        g.frame = f;
        g.apply_anim(f as f32);
        g.rehash(&[]);
    }

    /// A time node viewed at frame 50 shows its input at another frame: a key edited where only
    /// that other frame sees it (frame 1, the hold at 10) changes its hash and the hashes below it,
    /// in the session and in the stable form the DiskCache files are named by. Before, they held
    /// the input's hash at frame 50 only, which the edit leaves alone, and kept the old image.
    #[test]
    fn a_key_seen_only_through_a_time_node_changes_its_hash() {
        let kinds = [
            NodeKind::FrameHold(Box::new(FrameHoldParams { frame: 10.0, ..Default::default() })),
            NodeKind::TimeOffset { offset: 40 },
            NodeKind::FrameRange(Box::new(FrameRangeParams { first: 1, last: 10, black_outside: false })),
            NodeKind::Retime(Box::new(retime::RetimeParams { speed: 0.2, start: 1, ..Default::default() })),
            NodeKind::VectorGenerator(Box::default()),
            NodeKind::TemporalSmooth(Box::default()),
        ];
        for kind in kinds {
            let name = kind.label();
            let (mut g, grade, t, below) = graph(kind);
            at(&mut g, 50);
            let (grade0, t0, below0) = (g.get(grade).unwrap().hash, g.get(t).unwrap().hash, g.get(below).unwrap().hash);
            let stable0 = g.stable_hash(below, &[], false);
            g.get_mut(grade).unwrap().anim.get_mut("/params/4").unwrap().keys[0].value = 0.5;
            at(&mut g, 50);
            assert_eq!(g.get(grade).unwrap().hash, grade0, "{name}: the Grade at frame 50 does not see the key at frame 1");
            assert_ne!(g.get(t).unwrap().hash, t0, "{name}: the time node shows the input at a frame the key changed");
            assert_ne!(g.get(below).unwrap().hash, below0, "{name}: the node below it too");
            assert_ne!(g.stable_hash(below, &[], false), stable0, "{name}: and the DiskCache key");
            // a Reload that found frames changed on disk: the session hash moves, the stable one
            // (whose DiskCache key holds the other frames' files itself) does not
            let (t1, stable1) = (g.get(t).unwrap().hash, g.stable_hash(below, &[], false));
            g.frames_reloaded += 1;
            at(&mut g, 50);
            assert_ne!(g.get(t).unwrap().hash, t1, "{name}: frames reloaded");
            assert_eq!(g.stable_hash(below, &[], false), stable1, "{name}: the stable hash holds no session counter");
        }
    }

    /// A node with no time node below it keeps its hash when a key it never sees changes elsewhere.
    #[test]
    fn a_plain_node_ignores_the_curves_upstream() {
        let (mut g, grade, _, _) = graph(NodeKind::Dot);
        let plain = g.add("Blur1", NodeKind::Blur, vec![Some(grade)], [1.0, 2.0]);
        at(&mut g, 50);
        let h = g.get(plain).unwrap().hash;
        g.get_mut(grade).unwrap().anim.get_mut("/params/4").unwrap().keys[0].value = 0.5;
        at(&mut g, 50);
        assert_eq!(g.get(plain).unwrap().hash, h);
    }

    /// A linked node takes its values from its master, here on another branch with the keys: a key
    /// of the master that only the hold's frame sees changes the hold's hash too.
    #[test]
    fn a_key_of_a_linked_master_counts_through_a_time_node() {
        let (mut g, grade, t, _) = graph(NodeKind::FrameHold(Box::new(FrameHoldParams { frame: 10.0, ..Default::default() })));
        let curve = g.get_mut(grade).unwrap().anim.remove("/params/4").unwrap();
        let master = g.add("Grade3", NodeKind::Grade, vec![], [5.0, 1.0]);
        g.get_mut(master).unwrap().anim.insert("/params/4".into(), curve);
        let uid = g.get(master).unwrap().uid;
        g.get_mut(grade).unwrap().link = Some(uid);
        at(&mut g, 50);
        let t0 = g.get(t).unwrap().hash;
        g.get_mut(master).unwrap().anim.get_mut("/params/4").unwrap().keys[0].value = 0.5;
        at(&mut g, 50);
        assert_ne!(g.get(t).unwrap().hash, t0);
    }
}

#[cfg(test)]
mod lifetime_tests {
    use super::*;

    #[test]
    fn alive_on_the_right_frames() {
        assert!(Lifetime::All.alive_at(-5) && Lifetime::All.alive_at(1012));
        assert!(Lifetime::Single(1012).alive_at(1012));
        assert!(!Lifetime::Single(1012).alive_at(1011) && !Lifetime::Single(1012).alive_at(1013));
        let r = Lifetime::Range(1001, 1010);
        assert!(r.alive_at(1001) && r.alive_at(1005) && r.alive_at(1010));
        assert!(!r.alive_at(1000) && !r.alive_at(1011));
        // typed backwards: the same range
        assert!(Lifetime::Range(1010, 1001).alive_at(1005) && !Lifetime::Range(1010, 1001).alive_at(1011));
        assert!(Lifetime::All.is_all() && !Lifetime::Single(1).is_all() && !Lifetime::Range(1, 2).is_all());
    }

    /// A stroke or shape saved before lifetimes existed shows on every frame; a lifetime is
    /// written only when it is not All, and comes back as written.
    #[test]
    fn old_scene_text_reads_as_all_frames() {
        let stroke: PaintStroke = ron::from_str(
            "(tool: Paint, stroke: (add: true, radius: 10.0, hardness: 0.5, opacity: 1.0, points: [(1.0, 2.0)]), color: (1.0, 0.0, 0.0, 1.0))",
        )
        .unwrap();
        assert_eq!(stroke.lifetime, Lifetime::All);
        let shape: RotoShape = ron::from_str("(name: \"Bezier1\", closed: true)").unwrap();
        assert_eq!(shape.lifetime, Lifetime::All);
        let text = ron::to_string(&stroke).unwrap();
        assert!(!text.contains("lifetime"), "{text}");
        let mut single = stroke.clone();
        single.lifetime = Lifetime::Single(1012);
        let text = ron::to_string(&single).unwrap();
        assert!(text.contains("Single(1012)"), "{text}");
        assert_eq!(ron::from_str::<PaintStroke>(&text).unwrap().lifetime, Lifetime::Single(1012));
        let mut range = shape.clone();
        range.lifetime = Lifetime::Range(1001, 1010);
        assert_eq!(ron::from_str::<RotoShape>(&ron::to_string(&range).unwrap()).unwrap().lifetime, Lifetime::Range(1001, 1010));
    }

    fn paint_graph(lifetime: Lifetime) -> Graph {
        let mut g = Graph::default();
        let stroke = Stroke { add: true, radius: 10.0, hardness: 0.5, opacity: 1.0, flow: 1.0, spacing: 0.25, points: vec![[1.0, 2.0], [3.0, 4.0]] };
        let strokes = vec![
            PaintStroke { tool: PaintTool::Paint, stroke: stroke.clone(), color: [1.0; 4], offset: [0.0; 2], lifetime: Lifetime::All, effect: 0.0 },
            PaintStroke { tool: PaintTool::Paint, stroke, color: [1.0; 4], offset: [0.0; 2], lifetime, effect: 0.0 },
        ];
        g.add("RotoPaint1", NodeKind::RotoPaint { strokes }, vec![], [0.0, 0.0]);
        g
    }

    fn hash_at(g: &mut Graph, frame: i32) -> u64 {
        g.frame = frame;
        g.rehash(&[]);
        g.get(0).unwrap().hash
    }

    /// Strokes on every frame: the hash does not move with the frame (tiles stay cached as
    /// before). A stroke on one frame: that frame hashes differently from the others, which
    /// still share one hash. The same for a Roto's shapes.
    #[test]
    fn node_hash_follows_the_strokes_that_show() {
        let mut all = paint_graph(Lifetime::All);
        assert_eq!(hash_at(&mut all, 5), hash_at(&mut all, 6));
        let mut single = paint_graph(Lifetime::Single(5));
        let (h5, h6, h7) = (hash_at(&mut single, 5), hash_at(&mut single, 6), hash_at(&mut single, 7));
        assert_ne!(h5, h6);
        assert_eq!(h6, h7);
        assert_ne!(hash_at(&mut all, 5), h5, "a lifetime is part of the settings");
        let mut range = paint_graph(Lifetime::Range(10, 12));
        assert_ne!(hash_at(&mut range, 9), hash_at(&mut range, 10));
        assert_eq!(hash_at(&mut range, 10), hash_at(&mut range, 12));
        let mut roto = Graph::default();
        let shape = RotoShape {
            points: vec![RotoPoint::default(); 3],
            closed: true,
            lifetime: Lifetime::Single(3),
            ..Default::default()
        };
        roto.add("Roto1", NodeKind::Roto { shapes: vec![shape.clone()], invert: false }, vec![], [0.0, 0.0]);
        assert_ne!(hash_at(&mut roto, 3), hash_at(&mut roto, 4));
        assert_eq!(hash_at(&mut roto, 4), hash_at(&mut roto, 5));
        // a Mask's pen shapes follow the same rule
        let mut mask = Graph::default();
        mask.add("Mask1", NodeKind::Mask(Box::new(MaskParams { shapes: vec![shape.clone()], ..Default::default() })), vec![], [0.0, 0.0]);
        assert_ne!(hash_at(&mut mask, 3), hash_at(&mut mask, 4));
        assert_eq!(hash_at(&mut mask, 4), hash_at(&mut mask, 5));
        let mut plain = Graph::default();
        let every_frame = MaskParams { shapes: vec![RotoShape { lifetime: Lifetime::All, ..shape }], ..Default::default() };
        plain.add("Mask2", NodeKind::Mask(Box::new(every_frame)), vec![], [0.0, 0.0]);
        assert_eq!(hash_at(&mut plain, 3), hash_at(&mut plain, 4));
    }
}

/// The clip frames shown from timeline frame `f` on, `n` at most, looping in the timeline range
/// (`ia`, `ib`) in direction `dir`; `clip` maps a timeline frame to the clip's (None: none shown).
/// Each clip frame once, in playback order.
fn in_out_clip_frames(f: i32, (ia, ib): (i32, i32), dir: i32, n: i32, mut clip: impl FnMut(i32) -> Option<i32>) -> Vec<i32> {
    let len = (ib - ia + 1).max(1);
    let dir = if dir < 0 { -1 } else { 1 };
    let mut seen = HashSet::new();
    let mut out = Vec::new();
    for k in 0..n.clamp(0, len) {
        if let Some(c) = clip(ia + (f - ia + k * dir).rem_euclid(len)) {
            if seen.insert(c) {
                out.push(c);
            }
        }
    }
    out
}

#[cfg(test)]
mod in_out_tests {
    use super::*;

    /// Near the Out, a video's read-ahead goes on at the In (playback loops there), in the
    /// clip's own frame numbers: before, it read past the Out and playback waited at the Out
    /// for an In frame never decoded.
    #[test]
    fn read_ahead_loops_in_the_in_out_range() {
        // a clip placed 100 frames later than the timeline (timeline 10 shows clip frame 110)
        let shift = |tf: i32| Some(tf + 100);
        assert_eq!(in_out_clip_frames(18, (10, 20), 1, 6, shift), [118, 119, 120, 110, 111, 112]);
        assert_eq!(in_out_clip_frames(11, (10, 20), -1, 4, shift), [111, 110, 120, 119]);
        assert_eq!(in_out_clip_frames(15, (10, 20), 1, 50, shift).len(), 11, "never more than the range");
        // a clip shorter than the range: its frames once, none for the frames it does not cover
        let short = |tf: i32| (tf <= 12).then_some(tf);
        assert_eq!(in_out_clip_frames(11, (10, 14), 1, 5, short), [11, 12, 10]);
        // a held frame (the clip ended): one entry
        assert_eq!(in_out_clip_frames(10, (10, 13), 1, 4, |tf: i32| Some(tf.min(11))), [10, 11]);
    }
}

#[cfg(test)]
mod video_tiles_tests {
    use super::*;

    /// ADAM_VIDEO_TEST=<video> cargo test --release -p adam-engine video_tiles -- --ignored:
    /// the one-pass conversion gives exactly the tiles of the old path (rgba then
    /// image_tiles), and its timing.
    #[test]
    #[ignore]
    fn video_tiles_identique() {
        let Some(path) = std::env::var_os("ADAM_VIDEO_TEST") else { return };
        let path = std::path::PathBuf::from(path);
        for space in [image_io::InputSpace::AcesCg, image_io::InputSpace::Rec709Video, image_io::InputSpace::ArriLogC4, image_io::InputSpace::SonySLog3Cine] {
            let raw = adam_video::read_frame_raw(&path, 3).unwrap();
            let t0 = std::time::Instant::now();
            let new = video_tiles(&raw, space);
            let t_new = t0.elapsed();
            let rgba = raw.to_rgba();
            let t1 = std::time::Instant::now();
            let old = image_tiles(image_io::Decoded { width: raw.width, height: raw.height, rgba, has_alpha: true, float: false, icc: None, space: None }, space);
            let t_old = t1.elapsed();
            // curve table: at most 1 unit in the last bit of the half, on a tiny fraction of the values
            let (mut diff, mut worst) = (0usize, 0i32);
            for (a, b) in new.data.iter().zip(&old.data) {
                for s in [0, 16] {
                    let d = ((a >> s) & 0xffff) as i32 - ((b >> s) & 0xffff) as i32;
                    if d != 0 {
                        diff += 1;
                        worst = worst.max(d.abs());
                    }
                }
            }
            let total = new.data.len() * 2;
            println!("{space:?}: {} x {}; one pass {:.0} ms, old path {:.0} ms (+ rgba conversion); halfs that differ: {diff} of {total} ({:.4} %), at most {worst} unit(s) of the last bit", raw.width, raw.height, t_new.as_secs_f64() * 1e3, t_old.as_secs_f64() * 1e3, diff as f64 * 100.0 / total as f64);
            assert!(worst <= 1);
            // direct half resolution = sequence proxy (from_planes_half_res) on the full resolution
            let t2 = std::time::Instant::now();
            let half = video_tiles_half(&raw, space);
            let t_half = t2.elapsed();
            let mut rgba = raw.to_rgba();
            image_io::to_acescg(&mut rgba, space, false);
            let win = adam_core::Box2i::from_pos_size(0, 0, raw.width as usize, raw.height as usize);
            let mut planes: Vec<PlaneF32> = (0..4).map(|_| PlaneF32::zeros(win)).collect();
            for (p, px) in rgba.chunks_exact(4).enumerate() {
                for c in 0..4 {
                    planes[c].data[p] = px[c];
                }
            }
            let refs: Vec<&PlaneF32> = planes.iter().collect();
            let want = TiledData::from_planes_half_res(raw.width, raw.height, &refs, false, 1.0);
            let (mut dh, mut wh) = (0usize, 0i32);
            for (a, b) in half.data.iter().zip(&want.data) {
                for s in [0, 16] {
                    let d = ((a >> s) & 0xffff) as i32 - ((b >> s) & 0xffff) as i32;
                    if d != 0 {
                        dh += 1;
                        wh = wh.max(d.abs());
                    }
                }
            }
            println!("    direct half resolution {:.0} ms; halfs that differ from the sequences' proxy: {dh} ({:.4} %), at most {wh}", t_half.as_secs_f64() * 1e3, dh as f64 * 100.0 / (half.data.len() * 2) as f64);
            assert!(wh <= 1);
        }
    }
}

#[cfg(test)]
mod scene_file_tests {
    use super::*;

    /// A scene as a newer Gear Comp could write it: an unknown node type (with inputs and nested
    /// brackets and strings), an unknown field on a known node and on the graph.
    const NEWER: &str = r##"(
    format_version: 7,
    future_setting: [1, 2, 3],
    nodes: [
        Some((name: "Read1", kind: Read(source: 0, path: "X:/a.####.exr", on_missing: error, first: Some(3)), inputs: [], params: (0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0), disabled: false, pos: (0.0, 0.0), uid: 11)),
        Some((
            name: "Premult1",
            kind: FutureMatte(mode: "un(premult)", channels: [true, false], nested: (a: Some(Thing(1, "x)")), b: {"k": 2}), raw: r#"q")"#),
            inputs: [Some(0), None, Some(0)],
            params: (0.5, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0),
            disabled: false,
            pos: (0.0, 100.0),
            uid: 12,
            new_node_field: "ignored",
        )),
        Some((name: "Blur1", kind: Blur, inputs: [Some(1)], params: (1.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0), disabled: false, pos: (0.0, 200.0), uid: 13)),
        Some((name: "Shine1", kind: Shine, inputs: [Some(2)], params: (0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0), disabled: false, pos: (0.0, 300.0), uid: 14)),
    ],
)"##;

    const PREMULT: &str = r##"FutureMatte(mode: "un(premult)", channels: [true, false], nested: (a: Some(Thing(1, "x)")), b: {"k": 2}), raw: r#"q")"#)"##;

    #[test]
    fn newer_scene_opens_and_keeps_its_nodes() {
        let g = Graph::from_ron_str(NEWER).expect("a newer scene opens");
        assert_eq!(g.format_version, 7);
        assert_eq!(g.ids().count(), 4);
        // the known Read with its new settings, the Blur after the unknown node
        assert!(matches!(&g.get(0).unwrap().kind, NodeKind::Read { on_missing: MissingFrame::Error, first: Some(3), .. }));
        assert_eq!(g.get(2).unwrap().kind, NodeKind::Blur);
        let NodeKind::Unknown { kind, ron, inputs } = &g.get(1).unwrap().kind else { panic!("FutureMatte kept as unknown") };
        assert_eq!((kind.as_str(), ron.as_str(), *inputs), ("FutureMatte", PREMULT, 3));
        assert_eq!(g.get(1).unwrap().inputs, vec![Some(0), None, Some(0)]);
        assert!(matches!(&g.get(3).unwrap().kind, NodeKind::Unknown { kind, ron, .. } if kind == "Shine" && ron == "Shine"));
        // passes its first input through (layers of the Read)
        assert_eq!(g.get(1).unwrap().kind.passthrough_input(), 0);
        // saved: the unknown kinds come back exactly as written, the version is the current one
        let saved = g.file_text().unwrap();
        assert!(saved.contains(&format!("kind: {PREMULT}")), "{saved}");
        assert!(saved.contains("kind: Shine,"), "{saved}");
        assert!(saved.contains(&format!("format_version: {FORMAT_VERSION}")));
        let again = Graph::from_ron_str(&saved).unwrap();
        assert_eq!(again.get(1).unwrap().kind, g.get(1).unwrap().kind);
        assert_eq!(again.get(1).unwrap().inputs, g.get(1).unwrap().inputs);
        // undo snapshots and copies keep them too
        let snap = Graph::from_ron_str(&g.to_ron_string()).unwrap();
        assert_eq!(snap.get(1).unwrap().kind, g.get(1).unwrap().kind);
        let mut h = Graph::default();
        let pasted = h.paste_nodes(&g.copy_nodes(&[1]).unwrap(), [0.0, 0.0], None).unwrap();
        assert!(matches!(&h.get(pasted[0]).unwrap().kind, NodeKind::Unknown { kind, inputs: 3, .. } if kind == "FutureMatte"));
    }

    #[test]
    fn unknown_node_this_build_knows_becomes_real() {
        let g = Graph::from_ron_str(r#"(nodes: [Some((name: "B", kind: Unknown(kind: "Blur", ron: "Blur"), inputs: [None], params: (0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0), disabled: false, pos: (0.0, 0.0)))])"#).unwrap();
        assert_eq!(g.get(0).unwrap().kind, NodeKind::Blur);
    }

    #[test]
    fn format_version_written_and_read() {
        let mut g = Graph::default();
        g.add("Read1", NodeKind::read(0, "plates/a.####.exr"), vec![], [0.0, 0.0]);
        let text = g.file_text().unwrap();
        assert!(text.contains(&format!("format_version: {FORMAT_VERSION}")), "{text}");
        assert_eq!(Graph::from_ron_str(&text).unwrap().format_version, FORMAT_VERSION);
        // older scene: no version (0), default Read settings not written
        let old = text.replace(&format!("format_version: {FORMAT_VERSION},"), "");
        let g0 = Graph::from_ron_str(&old).unwrap();
        assert_eq!(g0.format_version, 0);
        assert!(!text.contains("on_missing") && !text.contains("frame_offset"), "{text}");
        assert_eq!(g0.get(0).unwrap().kind, NodeKind::read(0, "plates/a.####.exr"));
    }

    #[test]
    fn bookmarks_and_graph_locations_are_saved_with_the_scene() {
        let mut g = Graph::default();
        let a = g.add("Blur1", NodeKind::Blur, vec![None], [0.0, 0.0]);
        let b = g.add("Blur2", NodeKind::Blur, vec![None], [0.0, 80.0]);
        // nothing set: nothing written, so the file reads the same in older builds
        let plain = g.file_text().unwrap();
        assert!(!plain.contains("bookmark") && !plain.contains("graph_locations"), "{plain}");
        g.get_mut(b).unwrap().bookmark = true;
        g.graph_locations[2] = Some([120.0, -40.0, 0.75]);
        let text = g.file_text().unwrap();
        let back = Graph::from_ron_str(&text).unwrap();
        assert!(!back.get(a).unwrap().bookmark && back.get(b).unwrap().bookmark);
        assert_eq!(back.graph_locations, [None, None, Some([120.0, -40.0, 0.75]), None]);
        // a scene of an older build (no such fields) opens without bookmark or location
        let old = Graph::from_ron_str(&plain).unwrap();
        assert!(old.ids().all(|i| !old.get(i).unwrap().bookmark));
        assert!(old.graph_locations.iter().all(Option::is_none));
        // a copied bookmarked node is pasted bookmarked
        let mut h = Graph::default();
        let pasted = h.paste_nodes(&back.copy_nodes(&[b]).unwrap(), [0.0, 0.0], None).unwrap();
        assert!(h.get(pasted[0]).unwrap().bookmark);
    }

    #[test]
    fn older_scenes_keep_the_classic_color_mixer() {
        let mut g = Graph::default();
        g.add("Grade1", NodeKind::ColorGrade(Box::default()), vec![None, None], [0.0, 0.0]);
        let mixer = ColorOpParams { op: ColorOp::ColorMixer, grade: GradeParams::default() };
        g.add("ColorMixer1", NodeKind::ColorOp(Box::new(mixer)), vec![None, None], [0.0, 100.0]);
        let modes = |g: &Graph| -> Vec<MixerMode> {
            g.nodes
                .iter()
                .flatten()
                .filter_map(|n| match &n.kind {
                    NodeKind::ColorGrade(gp) => Some(gp.mixer_mode),
                    NodeKind::ColorOp(cp) => Some(cp.grade.mixer_mode),
                    _ => None,
                })
                .collect()
        };
        // a new node computes in OKLCh, and stays so once saved
        let text = g.file_text().unwrap();
        assert_eq!(modes(&Graph::from_ron_str(&text).unwrap()), [MixerMode::Perceptual; 2]);
        // the same nodes in a scene of format 1 (or older): the formulas they were set with
        let old = text.replace(&format!("format_version: {FORMAT_VERSION},"), "format_version: 1,");
        assert_ne!(old, text);
        assert_eq!(modes(&Graph::from_ron_str(&old).unwrap()), [MixerMode::Classic; 2]);
        let older = text.replace(&format!("format_version: {FORMAT_VERSION},"), "");
        assert_eq!(modes(&Graph::from_ron_str(&older).unwrap()), [MixerMode::Classic; 2]);
    }

    /// Nodes pasted from a copy or a toolset (`.gcomptoolset`) of a build before the perceptual mode
    /// keep the classic formulas, as the nodes of its scenes do; a copy made now keeps its mode.
    #[test]
    fn pasted_nodes_of_older_builds_keep_the_classic_color_mixer() {
        let mut g = Graph::default();
        let grade = GradeParams { saturation: 0.4, ..Default::default() };
        let a = g.add("Grade1", NodeKind::ColorGrade(Box::new(grade.clone())), vec![None, None], [0.0, 0.0]);
        let mixer = ColorOpParams { op: ColorOp::ColorMixer, grade: grade.clone() };
        let b = g.add("ColorMixer1", NodeKind::ColorOp(Box::new(mixer)), vec![Some(a), None], [0.0, 100.0]);
        let classic = ColorOpParams { op: ColorOp::ColorMixer, grade: GradeParams { mixer_mode: MixerMode::Classic, ..grade } };
        let c = g.add("ColorMixer2", NodeKind::ColorOp(Box::new(classic)), vec![Some(b), None], [0.0, 200.0]);
        let modes = |g: &Graph, ids: &[usize]| -> Vec<MixerMode> {
            ids.iter()
                .filter_map(|&i| match &g.get(i)?.kind {
                    NodeKind::ColorGrade(gp) => Some(gp.mixer_mode),
                    NodeKind::ColorOp(cp) => Some(cp.grade.mixer_mode),
                    _ => None,
                })
                .collect()
        };
        // a copy made now: each node keeps its mode
        let text = g.copy_nodes(&[a, b, c]).unwrap();
        let mut h = Graph::default();
        let p = h.paste_nodes(&text, [0.0, 0.0], None).unwrap();
        assert_eq!(modes(&h, &p), [MixerMode::Perceptual, MixerMode::Perceptual, MixerMode::Classic]);
        // the same nodes as a build before the mode wrote them (no mode, no version): classic
        let older = text.replace(",mixer_mode:Perceptual", "").replace(",mixer_mode:Classic", "");
        let older = older.replace(&format!(",format_version:{FORMAT_VERSION}"), "");
        assert!(!older.contains("mixer_mode") && !older.contains("format_version"), "{older}");
        let mut h = Graph::default();
        let p = h.paste_nodes(&older, [0.0, 0.0], None).unwrap();
        assert_eq!(modes(&h, &p), [MixerMode::Classic; 3]);
    }

    #[test]
    fn save_new_has_one_winner_and_keeps_its_contents() {
        one_winner(Graph::save_new);
    }

    /// The same where the folder cannot refuse an existing file in one step.
    #[test]
    fn a_reserved_name_has_one_winner_and_keeps_its_contents() {
        one_winner(Graph::save_reserved);
    }

    fn one_winner(save: fn(&Graph, &Path) -> anyhow::Result<()>) {
        let dir = tempfile::tempdir().unwrap();
        let path = dir.path().join("shot_v002.adam");
        let barrier = std::sync::Barrier::new(4);
        let winners = std::thread::scope(|s| {
            let jobs: Vec<_> = (0..4).map(|i| {
                let (p, b) = (&path, &barrier);
                s.spawn(move || {
                    let mut g = Graph::default();
                    let name = format!("Blur{i}");
                    g.add(&name, NodeKind::Blur, vec![None], [0.0, 0.0]);
                    b.wait();
                    save(&g, p).is_ok().then_some(name)
                })
            }).collect();
            jobs.into_iter().filter_map(|j| j.join().unwrap()).collect::<Vec<_>>()
        });
        assert_eq!(winners.len(), 1);
        let g = Graph::load(&path).unwrap();
        assert_eq!(g.get(g.ids().next().unwrap()).unwrap().name, winners[0]);
        let prior = std::fs::read(&path).unwrap();
        assert!(save(&Graph::default(), &path).is_err());
        assert_eq!(std::fs::read(&path).unwrap(), prior);
        assert_eq!(std::fs::read_dir(dir.path()).unwrap().count(), 1);
    }

    #[test]
    fn save_is_atomic() {
        let dir = std::env::temp_dir().join(format!("adam_save_{}", std::process::id()));
        std::fs::create_dir_all(&dir).unwrap();
        let path = dir.join("shot_v001.adam");
        std::fs::write(&path, "previous").unwrap();
        let mut g = Graph::default();
        g.add("Blur1", NodeKind::Blur, vec![None], [0.0, 0.0]);
        g.save(&path).unwrap();
        assert_eq!(Graph::load(&path).unwrap().ids().count(), 1);
        let left: Vec<_> = std::fs::read_dir(&dir).unwrap().flatten().map(|e| e.file_name()).collect();
        assert_eq!(left.len(), 1, "no temporary file left: {left:?}");
        // a failed write leaves the scene as it was
        assert!(g.save(&dir.join("missing_folder").join("a.adam")).is_err());
        assert_eq!(Graph::load(&path).unwrap().ids().count(), 1);
        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn read_frame_rules() {
        // out of range: 1..=3
        let r = |f, before, after| out_of_range_frame(f, 1, 3, before, after);
        assert_eq!(r(2, OutOfRange::Black, OutOfRange::Black), Some(2));
        assert_eq!((r(-4, OutOfRange::Hold, OutOfRange::Hold), r(9, OutOfRange::Hold, OutOfRange::Hold)), (Some(1), Some(3)));
        assert_eq!((r(0, OutOfRange::Black, OutOfRange::Hold), r(4, OutOfRange::Hold, OutOfRange::Black)), (None, None));
        let looped: Vec<_> = (-2..=7).map(|f| r(f, OutOfRange::Loop, OutOfRange::Loop).unwrap()).collect();
        assert_eq!(looped, [1, 2, 3, 1, 2, 3, 1, 2, 3, 1]);
        let bounced: Vec<_> = (-2..=8).map(|f| r(f, OutOfRange::Bounce, OutOfRange::Bounce).unwrap()).collect();
        // (mirrored at both ends: 0 shows 2, −1 shows 3)
        assert_eq!(bounced, [2, 3, 2, 1, 2, 3, 2, 1, 2, 3, 2]);
        assert_eq!(out_of_range_frame(5, 1, 1, OutOfRange::Bounce, OutOfRange::Bounce), Some(1));
        // a range wider than 2^31 frames (first and last typed far apart): the count of its frames
        // and the distance to it no longer wrap around, the frame shown stays in the range
        let (a, b) = (i32::MIN, 0);
        for rule in [OutOfRange::Loop, OutOfRange::Bounce] {
            for f in [1, 2, 1000, i32::MAX] {
                let shown = out_of_range_frame(f, a, b, rule, rule).unwrap();
                assert!((a..=b).contains(&shown), "{rule:?} {f}: {shown}");
            }
        }
        assert_eq!(out_of_range_frame(1, a, b, OutOfRange::Loop, OutOfRange::Loop), Some(a));
        assert_eq!(out_of_range_frame(1, a, b, OutOfRange::Bounce, OutOfRange::Bounce), Some(-1));
        assert_eq!(out_of_range_frame(i32::MIN, -5, i32::MAX, OutOfRange::Loop, OutOfRange::Loop), Some(5));
        // missing frames among 1 2 4 5 9
        let present = [1, 2, 4, 5, 9];
        let m = |f, rule| missing_frame_substitute(f, &present, rule);
        assert_eq!((m(3, MissingFrame::Hold), m(3, MissingFrame::Nearest)), (Some(2), Some(2)));
        assert_eq!((m(7, MissingFrame::Hold), m(7, MissingFrame::Nearest), m(8, MissingFrame::Nearest)), (Some(5), Some(5), Some(9)));
        assert_eq!((m(0, MissingFrame::Hold), m(0, MissingFrame::Nearest)), (Some(1), Some(1)));
        assert_eq!((m(3, MissingFrame::Black), m(3, MissingFrame::Error)), (None, None));
        // a listed frame that cannot be read: another one
        assert_eq!((m(4, MissingFrame::Hold), m(4, MissingFrame::Nearest)), (Some(2), Some(5)));
        assert_eq!(missing_frame_substitute(3, &[], MissingFrame::Hold), None);
    }

    #[test]
    fn read_settings_in_json() {
        // the agent tools edit nodes as JSON: the rules read as plain words
        let k = NodeKind::Read { source: 0, path: "a.####.exr".into(), on_missing: MissingFrame::Nearest, first: Some(1), last: None, before: OutOfRange::Loop, after: OutOfRange::Black, frame_offset: -3, psd_layers: psd::PsdView { shown: vec![(7, false)], masks: vec![(3, false)], ..Default::default() }, raw: None, exr_space: String::new() };
        let v = serde_json::to_value(&k).unwrap();
        assert_eq!(v["Read"]["on_missing"], "nearest");
        assert_eq!(v["Read"]["before"], "loop");
        assert_eq!(serde_json::from_value::<NodeKind>(v).unwrap(), k);
    }
}

#[cfg(test)]
mod psd_read_tests {
    use super::*;

    fn png(path: &Path, px: &[[u8; 3]]) {
        let mut e = png::Encoder::new(std::fs::File::create(path).unwrap(), px.len() as u32, 1);
        e.set_color(png::ColorType::Rgb);
        e.write_header().unwrap().write_image_data(&px.concat()).unwrap();
    }

    /// A Read of a PSD: the file's flattened image as is, its layers composed once one is shown
    /// or hidden, each choice its own pixels and cache names.
    #[test]
    fn a_psd_read_shows_the_layers_chosen() {
        let dir = std::env::temp_dir().join(format!("adam_psd_read_{}", std::process::id()));
        std::fs::create_dir_all(&dir).unwrap();
        let f = dir.join("layers.psd");
        std::fs::write(&f, psd::layers::tests::red_green_file()).unwrap();
        let tiles = |s: &Source| s.layer(0).data.clone();
        let reference = |name: &str, px: &[[u8; 3]]| {
            let p = dir.join(name);
            png(&p, px);
            tiles(&Source::open_image(&p, Some(image_io::InputSpace::Srgb)).unwrap())
        };
        let s = Source::open_image(&f, None).unwrap();
        let list = s.psd_layers.clone().unwrap();
        assert_eq!(list.iter().map(|l| (l.name.as_str(), l.id)).collect::<Vec<_>>(), vec![("Green", 2), ("Red", 1)]);
        assert_eq!(s.image_space.map(|v| v.0), Some(image_io::InputSpace::Srgb));
        assert_eq!(tiles(&s), reference("white.png", &[[255; 3], [255; 3]]), "as in the file: the flattened image");
        let both = Source::open_image_layers(&f, None, &psd::PsdView { shown: vec![(2, true)], ..Default::default() }).unwrap();
        assert_eq!(tiles(&both), reference("rg.png", &[[255, 0, 0], [0, 255, 0]]), "composed from the layers");
        let red = Source::open_image_layers(&f, None, &psd::PsdView { shown: vec![(2, false)], ..Default::default() }).unwrap();
        assert_eq!(tiles(&red), reference("rr.png", &[[255, 0, 0], [255, 0, 0]]));
        assert_ne!(red.file_stamp(), s.file_stamp());
        assert_ne!(red.pyr_key(0, 2), both.pyr_key(0, 2));
        assert_eq!(s.pyr_key(0, 2), Some(seq::image_key(&f.to_string_lossy(), image_io::InputSpace::Srgb, 2)));
        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn a_psd_read_with_a_damaged_layer_shows_the_others_and_names_it() {
        let dir = std::env::temp_dir().join(format!("adam_psd_damaged_read_{}", std::process::id()));
        std::fs::create_dir_all(&dir).unwrap();
        let f = dir.join("layers.psd");
        std::fs::write(&f, psd::layers::tests::red_broken_green_file()).unwrap();
        let s = Source::open_image_layers(&f, None, &psd::PsdView { shown: vec![(3, true)], ..Default::default() }).unwrap();
        let p = dir.join("rg.png");
        png(&p, &[[255, 0, 0], [0, 255, 0]]);
        let reference = Source::open_image(&p, Some(image_io::InputSpace::Srgb)).unwrap().layer(0).data.clone();
        // the two good layers, not black; the damaged one named, once
        assert_eq!(s.layer(0).data, reference);
        assert_eq!(s.left_out().as_deref(), Some("damaged PSD layers left out: Broken"));
        assert!(s.unreadable().is_none());
        s.unload();
        let _ = s.layer(0);
        assert_eq!(s.log.lock().unwrap().iter().filter(|l| l.starts_with(PSD_LEFT_OUT)).count(), 1);
        // a PSD without a damaged layer says nothing
        std::fs::write(&f, psd::layers::tests::red_green_file()).unwrap();
        let good = Source::open_image_layers(&f, None, &psd::PsdView { shown: vec![(2, false)], ..Default::default() }).unwrap();
        let _ = good.layer(0);
        assert!(good.left_out().is_none());
        let _ = std::fs::remove_dir_all(&dir);
    }
}

#[cfg(test)]
mod source_share_tests {
    use super::*;

    /// A loading thread holds its source through an `Arc`: pushing sources (the list grows and
    /// moves), replacing the one being loaded and unloading everything meanwhile never pulls
    /// memory from under it.
    #[test]
    fn load_survives_push_replace_and_unload() {
        let mut sources = Sources::default();
        sources.push(Source::synthetic(512, 512));
        let want = Source::synthetic(512, 512).layer(1).data.len();
        let src = sources[0].clone();
        let loader = std::thread::spawn(move || {
            for _ in 0..20 {
                assert_eq!(src.layer(1).data.len(), want);
                src.build_pyramids(&[0, 1]);
                src.unload();
            }
            assert_eq!(src.layer(1).data.len(), want);
            src
        });
        for k in 0..200 {
            sources.push(Source::synthetic(64 + k, 64));
            if k % 50 == 0 {
                sources.replace(0, Source::synthetic(256, 256));
            }
            for s in &sources {
                s.unload();
            }
        }
        let orphan = loader.join().unwrap();
        assert!(orphan.is_retired() && !sources[0].is_retired());
        assert_eq!(sources[0].width, 256);
        // only the loader still held the replaced source: dropped with it
        assert_eq!(Arc::strong_count(&orphan), 1);
    }

    /// A replaced source writes nothing more into the shared RAM cache: its keys may no longer
    /// match the file. The live source still does.
    #[test]
    fn retired_source_fills_no_shared_cache() {
        let dir = std::env::temp_dir().join(format!("adam_retire_{}", std::process::id()));
        std::fs::create_dir_all(&dir).unwrap();
        let path = dir.join("frame.0001.png");
        {
            let f = std::io::BufWriter::new(std::fs::File::create(&path).unwrap());
            let mut enc = png::Encoder::new(f, 32, 16);
            enc.set_color(png::ColorType::Rgba);
            enc.set_depth(png::BitDepth::Eight);
            enc.write_header().unwrap().write_image_data(&vec![200u8; 32 * 16 * 4]).unwrap();
        }
        let space = image_io::InputSpace::Srgb;
        let key = seq::image_key(&path.to_string_lossy(), space, 0);
        let open = || {
            let s = Source::open_image(&path, Some(space)).unwrap();
            s.set_seq(true);
            s
        };
        let mut sources = Sources::default();
        sources.push(open());
        let orphan = sources[0].clone();
        sources.replace(0, open());
        orphan.load_layers(&[0]);
        assert!(!orphan.is_loaded(0));
        // even decoded directly, its pixels stay its own
        assert!(!orphan.layer(0).data.is_empty() && orphan.is_loaded(0));
        assert!(seq::ram_get(&key).is_none(), "a retired source fills no shared cache");
        sources[0].load_layers(&[0]);
        assert!(sources[0].is_loaded(0));
        assert!(seq::ram_get(&key).is_some(), "the live source fills the RAM cache");
        let _ = std::fs::remove_dir_all(&dir);
    }
}

#[cfg(test)]
mod cache_tests {
    use super::*;

    fn temp(tag: &str) -> PathBuf {
        let d = std::env::temp_dir().join(format!("adam_cache_{tag}_{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&d);
        std::fs::create_dir_all(&d).unwrap();
        d
    }

    fn age(p: &Path, days: u64) {
        let f = std::fs::File::options().append(true).open(p).unwrap();
        f.set_modified(std::time::SystemTime::now() - std::time::Duration::from_secs(days * 86400)).unwrap();
    }

    /// The layers nobody read for the given time go, the others and the other files stay.
    #[test]
    fn unused_layers_expire() {
        let d = temp("expire");
        for f in ["old.adl", "new.adl", "old.txt"] {
            std::fs::write(d.join(f), b"x").unwrap();
        }
        age(&d.join("old.adl"), 40);
        age(&d.join("old.txt"), 40);
        DiskCache::new(d.clone(), 1 << 30).expire(std::time::Duration::from_secs(CACHE_UNUSED_DAYS * 86400));
        assert!(!d.join("old.adl").exists() && d.join("new.adl").exists() && d.join("old.txt").exists());
        let _ = std::fs::remove_dir_all(&d);
    }

    /// A cache never takes the drive's last `CACHE_KEEP_FREE`, and gives back what it holds.
    #[test]
    fn budget_leaves_room_on_the_drive() {
        let d = temp("budget");
        // the drive is shared (other programs, other tests): its free space moves by a few blocks
        // between two readings, so compare within 64 MB
        let free = adam_core::platform::free_disk(&d).unwrap();
        let near = |a: u64, b: u64| a.abs_diff(b) <= 64 << 20;
        assert!(near(cache_budget(&d, u64::MAX, 0), free.saturating_sub(CACHE_KEEP_FREE)));
        assert!(near(cache_budget(&d, u64::MAX, 5 << 30), (free + (5 << 30)).saturating_sub(CACHE_KEEP_FREE)));
        assert_eq!(cache_budget(&d, 1, 0), 1.min(free.saturating_sub(CACHE_KEEP_FREE)));
        let _ = std::fs::remove_dir_all(&d);
    }
}
