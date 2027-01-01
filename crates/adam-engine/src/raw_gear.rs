//! A RAW file demosaiced when its Read opens it, by the Gear demosaicing (`gear-demosaic`, or the
//! learnt network of `gear-learnt` on the graphics card when the Read asks for Deep Denoise), and
//! handed to the engine as full-resolution camera RGB held in memory: the same chain as the Gear
//! photo editor's. The Read's development (white balance, exposure, the camera's colours) stays
//! the engine's (`raw_develop`), on one "quad" (R, G, G, B) per pixel.
//!
//! - 2 × 2 mosaic (Bayer): the lens' lateral chromatic aberration taken out of the mosaic first
//!   (measured in the picture, `gear_demosaic::measure_field`), then the demosaicing (the noise of
//!   the mosaic measured and given to it, the burnt photosites rebuilt from the colours that did
//!   not burn), then the purple fringes next to the burnt highlights
//!   (`gear_demosaic::take_out_purple`) and the rims they leave (`gear_demosaic::mend_rim`).
//! - 6 × 6 mosaic (X-Trans): the lateral aberration taken out by the demosaicing itself, from the
//!   curve the camera wrote in its file when there is one ([`raf_lens`]).
//! - Already RGB (a linear DNG; a 6 × 6 mosaic a decoding library too old to hand it demosaiced
//!   itself), or a 6 × 6 pattern that is not the one known: the engine's own source.
//!
//! The picture is not white balanced, and what was rebuilt of the burnt highlights is above the
//! sensor's white: the development must not cut it ([`rebuilt_highlights`]).

use crate::{raw, Source, TiledData};
use adam_core::{Box2i, PlaneF32};
use gear_demosaic::{Bayer, Lateral, Method, XTrans};
use rayon::prelude::*;
use std::path::Path;
use std::sync::atomic::{AtomicBool, AtomicU32, Ordering};
use std::sync::{Arc, Mutex, RwLock};

mod camera_colour;
mod leaf;
mod raf_lens;

/// What a Read asks of the Gear demosaicing (its RAW section).
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub struct GearOptions {
    /// The lens' lateral chromatic aberration taken out (red and blue put back where green is).
    pub lateral: bool,
    /// The purple fringes next to burnt highlights taken out (a 2 × 2 mosaic).
    pub purple: bool,
    /// Deep Denoise: the learnt network demosaics and reduces the noise at once, on the graphics
    /// card (the classical demosaicing when it cannot).
    pub deep: bool,
}

impl Default for GearOptions {
    /// As a RAW opens: the lens corrected, no Deep Denoise (only when the user asks for it).
    fn default() -> Self {
        GearOptions { lateral: true, purple: true, deep: false }
    }
}

/// The last part of the stamp of a source demosaiced here (what follows comes from the options).
const STAMP: &str = "raw gear-demosaic";

impl GearOptions {
    /// The options from a Read's RAW settings: None when the Read does not develop its RAW, or
    /// develops it the fast way, from the engine's own photosites.
    pub fn of(rp: Option<&raw::RawParams>) -> Option<GearOptions> {
        let rp = rp?;
        rp.gear().then_some(GearOptions { lateral: rp.lateral_ca, purple: rp.purple_fringe, deep: rp.deep_denoise })
    }

    /// The words the stamp of a source opened with these options ends with: what was asked
    /// (Deep Denoise asked is `deep`, the network having made the picture `learnt`).
    fn words(&self) -> String {
        format!(
            "{STAMP}{}{}{}",
            if self.lateral { "" } else { " lens-off" },
            if self.purple { "" } else { " purple-off" },
            if self.deep { " deep" } else { "" }
        )
    }

    /// What the source with stamp `stamp` was opened with: None for the engine's own source of a
    /// RAW (or any other file).
    pub fn asked(stamp: &str) -> Option<GearOptions> {
        let last = stamp.rsplit('|').next().unwrap_or("");
        let rest = last.strip_prefix(STAMP)?;
        if !(rest.is_empty() || rest.starts_with(' ')) {
            return None;
        }
        let has = |w: &str| rest.split_whitespace().any(|x| x == w);
        Some(GearOptions { lateral: !has("lens-off"), purple: !has("purple-off"), deep: has("deep") })
    }
}

/// Whether the learnt network made the picture of `src`.
pub fn is_learnt(src: &Source) -> bool {
    src.file_stamp().rsplit('|').next().unwrap_or("").split_whitespace().any(|w| w == "learnt")
}

/// Whether `src` is a RAW demosaiced here: its burnt highlights rebuilt above the sensor's white,
/// which its development must not cut (its highlights "none").
pub fn rebuilt_highlights(src: &Source) -> bool {
    src.is_memory() && src.raw.as_ref().is_some_and(|m| m.linear)
}

/// The graphics card the learnt network runs on: the engine's (set when it starts).
static CARD: RwLock<Option<(wgpu::Device, wgpu::Queue)>> = RwLock::new(None);

/// Hands the engine's graphics card to the learnt network.
pub fn set_card(device: wgpu::Device, queue: wgpu::Queue) {
    if let Ok(mut c) = CARD.write() {
        *c = Some((device, queue));
    }
}

fn card() -> Option<(wgpu::Device, wgpu::Queue)> {
    CARD.read().ok()?.clone()
}

/// A learnt network, read once from the copy built in: the 2 × 2 mosaic's (`bayer`) or the
/// 6 × 6 one's.
fn network(bayer: bool) -> Option<&'static gear_learnt::Net> {
    static XTRANS: std::sync::OnceLock<Option<gear_learnt::Net>> = std::sync::OnceLock::new();
    static BAYER: std::sync::OnceLock<Option<gear_learnt::Net>> = std::sync::OnceLock::new();
    if bayer {
        BAYER.get_or_init(gear_learnt::Net::bayer).as_ref()
    } else {
        XTRANS.get_or_init(gear_learnt::Net::xtrans_xt5).as_ref()
    }
}

/// Whether the 6 × 6 network's own noise model (calibrated on the X-T5) is this camera's; any
/// other sensor's noise is measured in the file itself.
fn learnt_calibrated(meta: &raw::RawMeta) -> bool {
    meta.model.trim().eq_ignore_ascii_case("X-T5")
}

/// What the demosaicing does about the lens' lateral chromatic aberration.
#[allow(clippy::large_enum_variant)] // one per opening
enum Lens {
    /// Nothing: red and blue stay where the lens put them.
    Leave,
    /// It is taken out; with the curve the camera wrote in the file for its lens, when there is
    /// one.
    Correct(Option<Lateral>),
}

/// How far an opening is (0..1, and the step it is at), and whether it was called off: shared
/// between the thread that demosaics and the window that shows it.
#[derive(Default)]
pub struct Progress {
    done: AtomicU32,
    step: Mutex<&'static str>,
    cancel: AtomicBool,
}

impl Progress {
    /// The share done (0..1).
    pub fn fraction(&self) -> f32 {
        f32::from_bits(self.done.load(Ordering::Relaxed))
    }

    /// The step under way (English, a key of the window's translations).
    pub fn step(&self) -> &'static str {
        *self.step.lock().unwrap_or_else(|e| e.into_inner())
    }

    /// Calls the opening off: it stops at its next step, its picture never made.
    pub fn cancel(&self) {
        self.cancel.store(true, Ordering::Relaxed);
    }

    pub fn is_cancelled(&self) -> bool {
        self.cancel.load(Ordering::Relaxed)
    }

    fn set(&self, at: f32) {
        self.done.store(at.clamp(0.0, 1.0).to_bits(), Ordering::Relaxed);
    }

    /// A step begins at `at`: an error when the opening was called off.
    fn begin(&self, at: f32, name: &'static str) -> anyhow::Result<()> {
        if self.is_cancelled() {
            anyhow::bail!("cancelled");
        }
        *self.step.lock().unwrap_or_else(|e| e.into_inner()) = name;
        self.set(at);
        Ok(())
    }
}

/// A RAW being demosaiced on a thread of its own (the window stays live), for the Reads that ask
/// for it: the file (resolved path) and the options.
pub struct RawJob {
    pub path: String,
    pub want: GearOptions,
    pub progress: Arc<Progress>,
    handle: Option<std::thread::JoinHandle<anyhow::Result<Source>>>,
}

impl RawJob {
    pub fn start(path: String, want: GearOptions) -> RawJob {
        let progress = Arc::new(Progress::default());
        let (p, file) = (progress.clone(), path.clone());
        // on a pool of its own (all the cores), below the normal priority: on the shared pool, or
        // at the window's priority, the window's own work waited behind the whole demosaicing (a
        // window not answering for seconds on 64 cores)
        let handle = std::thread::Builder::new()
            .name("raw-demosaic".into())
            .spawn(move || {
                adam_core::platform::lower_thread_priority();
                let pool = rayon::ThreadPoolBuilder::new()
                    .thread_name(|i| format!("raw-demosaic-{i}"))
                    .start_handler(|_| adam_core::platform::lower_thread_priority())
                    .build();
                match pool {
                    Ok(pool) => pool.install(|| open_with(Path::new(&file), want, &p)),
                    Err(_) => open_with(Path::new(&file), want, &p),
                }
            })
            .ok();
        RawJob { path, want, progress, handle }
    }

    /// Done (or could not start): `finish` no longer waits.
    pub fn is_finished(&self) -> bool {
        self.handle.as_ref().is_none_or(|h| h.is_finished())
    }

    /// The picture, waiting for it if needed.
    pub fn finish(mut self) -> anyhow::Result<Source> {
        match self.handle.take() {
            Some(h) => h.join().unwrap_or_else(|_| Err(anyhow::anyhow!("the demosaicing stopped (panic)"))),
            None => Err(anyhow::anyhow!("no thread for the demosaicing")),
        }
    }

    /// Whether it is the demosaicing of the file whose key is `key` with `want`.
    pub fn is(&self, key: &str, want: GearOptions) -> bool {
        self.want == want && crate::paths::key(&self.path) == key
    }
}

/// The source of the RAW at `path`: demosaiced here with `opts`, or the engine's own (None).
pub fn open_as(path: &Path, opts: Option<GearOptions>) -> anyhow::Result<Source> {
    match opts {
        Some(o) => open(path, o),
        None => Source::open_raw(path),
    }
}

/// The source of the RAW at `path`, demosaiced here as `opts` asks. A file that is already RGB (or
/// a pattern not known) gives the engine's own source, its stamp telling what was asked all the
/// same (the Read does not open it again).
pub fn open(path: &Path, opts: GearOptions) -> anyhow::Result<Source> {
    open_with(path, opts, &Progress::default())
}

/// `open`, telling how far it is in `progress` and stopping between its steps when called off
/// there (on a thread of its own: `RawJob`).
pub fn open_with(path: &Path, opts: GearOptions, progress: &Progress) -> anyhow::Result<Source> {
    progress.begin(0.0, "Reading the sensor")?;
    let engine_own = || -> anyhow::Result<Source> {
        let mut s = Source::open_raw(path)?;
        s.file_stamp = format!("{}|{}", s.file_stamp.rsplit_once('|').map_or(s.file_stamp.as_str(), |(a, _)| a), opts.words());
        Ok(s)
    };
    // the backs the decoding library has no matrix for (or whose as-shot balance is off):
    // corrected before anything uses them; a Leaf back's picture stood up as its own metadata says
    let read = match raw::read_raw_or_mosaic(path)? {
        raw::RawRead::Mosaic(meta, mosaic) => raw::RawRead::Mosaic(camera_colour::corrected(meta), mosaic),
        raw::RawRead::Quads(meta, quads) => {
            let (meta, quads) = leaf::upright(meta, quads, path);
            raw::RawRead::Quads(camera_colour::corrected(meta), quads)
        }
    };
    let t0 = std::time::Instant::now();
    // the share of the bar the network's tiles take, a tile at a time
    let tell = |f: f32| progress.set(0.4 + 0.5 * f);
    let (meta, rgb, learnt) = match read {
        raw::RawRead::Mosaic(meta, mosaic) => {
            let pattern = XTrans(mosaic.pattern);
            if !pattern.is_valid() {
                return engine_own();
            }
            let (w, h) = (mosaic.width as usize, mosaic.height as usize);
            let lens = if opts.lateral { Lens::Correct(raf_lens::lateral(path, w, h)) } else { Lens::Leave };
            let learnt = opts.deep.then_some((meta.iso as f32, meta.orientation, learnt_calibrated(&meta)));
            progress.begin(0.4, if opts.deep { "Deep Denoise" } else { "Demosaicing" })?;
            let (rgb, by) = demosaic_xtrans(&mosaic.values, w, h, pattern, meta.wb, lens, learnt, &tell);
            (meta, rgb, by)
        }
        // already RGB: nothing to demosaic here
        raw::RawRead::Quads(meta, _) if meta.linear => return engine_own(),
        // the demosaicing reads 4 x 4 photosites at least
        raw::RawRead::Quads(meta, _) if meta.width < 4 || meta.height < 4 => {
            anyhow::bail!("a picture of {} x {} photosites is too small to demosaic", meta.width, meta.height);
        }
        raw::RawRead::Quads(meta, mut quads) => {
            let (qw, qh) = (meta.width as usize / 2, meta.height as usize / 2);
            // the lens' lateral chromatic aberration taken out of the mosaic first, for both
            // paths below
            if opts.lateral {
                progress.begin(0.3, "Measuring the lens")?;
                take_out_lens(&mut quads, qw, qh, meta.pos);
            }
            // the learnt network when asked for; should the card fail, the classical path
            progress.begin(0.4, if opts.deep { "Deep Denoise" } else { "Demosaicing" })?;
            let by_net = if opts.deep { learnt_bayer(&quads, qw, qh, &meta, &tell) } else { None };
            let learnt = by_net.is_some();
            let mut rgb = by_net.unwrap_or_else(|| demosaic_measured(&quads, qw, qh, meta.pos, meta.wb).0);
            // the axial aberration next to the burnt highlights, on the demosaiced picture
            if opts.purple {
                progress.begin(0.9, "Purple fringing")?;
                take_out_axial(&mut rgb, &quads, qw, qh, &meta);
            }
            (meta, rgb, learnt)
        }
    };
    adam_core::session_log::line(
        "raw",
        &format!(
            "{}: {} x {} demosaiced in {:.1} s{}",
            path.display(),
            meta.width,
            meta.height,
            t0.elapsed().as_secs_f64(),
            if learnt { " (Deep Denoise)" } else { "" }
        ),
    );
    progress.begin(0.95, "Preparing the image")?;
    // one quad (R, G, G, B) per pixel: what the engine expects of a RAW that is already RGB, held
    // as half floats (half the memory of floats; up to 65504, far above any rebuilt highlight)
    let (w, h) = (meta.width as usize, meta.height as usize);
    let win = Box2i::from_pos_size(0, 0, w, h);
    let mut planes: Vec<PlaneF32> = (0..4).map(|_| PlaneF32::zeros(win)).collect();
    for (c, plane) in planes.iter_mut().enumerate() {
        let k = [0, 1, 1, 2][c];
        plane.data.par_iter_mut().zip(rgb.par_iter()).for_each(|(o, px)| *o = px[k]);
    }
    drop(rgb);
    let refs: Vec<&PlaneF32> = planes.iter().collect();
    let data = Arc::new(TiledData::from_planes_alpha(meta.width, meta.height, &refs, false, 0.0));
    let fm = std::fs::metadata(path)?;
    let mtime = fm.modified().ok().and_then(|t| t.duration_since(std::time::UNIX_EPOCH).ok()).map(|d| d.as_secs()).unwrap_or(0);
    let stamp = format!("{}|{}|{}|{}{}", path.to_string_lossy(), fm.len(), mtime, opts.words(), if learnt { " learnt" } else { "" });
    let mut s = Source::from_memory(&path.to_string_lossy(), meta.width, meta.height, data, &stamp);
    s.layer_bits = vec![if meta.bits > 0 { format!("{} bits (sensor)", meta.bits) } else { String::new() }];
    s.raw = Some(Arc::new(raw::RawMeta { linear: true, ..meta }));
    progress.set(1.0);
    Ok(s)
}

/// The quads (`qw × qh`; R, G1, G2, B at `pos` in each 2 × 2) demosaiced: `2 qw × 2 qh` camera RGB,
/// not white balanced (as the quads). The mosaic is balanced by `wb` first, so that a grey is the
/// same value on the three colours where the directions are chosen. Its burnt photosites are then
/// rebuilt from the colours that did not burn (`gear_demosaic::rebuild_highlights`): a bright cloud
/// keeps its relief above the sensor's white, to be brought back by the exposure, and a fully
/// burnt sky is a neutral white next to the branches in front of it. Unbalanced after: what was
/// rebuilt is above the sensor's white, so the development must not cut it.
/// The noise of the mosaic is measured on it first and given to the demosaicing, which then keeps
/// the noise of one colour out of the others.
#[cfg(test)]
fn demosaic(quads: &[[f32; 4]], qw: usize, qh: usize, pos: [[u32; 2]; 4], wb: [f32; 3]) -> Vec<[f32; 3]> {
    demosaic_measured(quads, qw, qh, pos, wb).0
}

/// [`demosaic`], with the mosaic's noise it measured (balanced values) and its pattern.
fn demosaic_measured(
    quads: &[[f32; 4]],
    qw: usize,
    qh: usize,
    pos: [[u32; 2]; 4],
    wb: [f32; 3],
) -> (Vec<[f32; 3]>, [gear_demosaic::Noise; 3], Bayer) {
    let wb = wb.map(|v| if v.is_finite() && v > 0.0 { v } else { 1.0 });
    let (w, h) = (qw * 2, qh * 2);
    // the mosaic as the sensor read it: where each colour's ceiling is
    let (mut cfa, pattern, chan) = mosaic_of(quads, qw, qh, pos);
    let gain = chan.map(|k| wb[[0, 1, 1, 2][k]]);
    let ceiling = gear_demosaic::ceilings(&cfa, w, h, Bayer(pattern));
    let ceiling = [ceiling[0] * wb[0], ceiling[1] * wb[1], ceiling[2] * wb[2]];
    // balanced
    cfa.par_chunks_mut(w).enumerate().for_each(|(y, row)| {
        for (x, v) in row.iter_mut().enumerate() {
            *v *= gain[(y & 1) * 2 + (x & 1)];
        }
    });
    // the noise of the file, measured where the picture is calm (under the lowest ceiling: what
    // is burnt has no noise left)
    let lowest = ceiling.iter().copied().fold(f32::MAX, f32::min) * 0.985;
    let noise = gear_demosaic::measure_noise(&cfa, w, h, Bayer(pattern), lowest);
    gear_demosaic::rebuild_highlights(&mut cfa, w, h, Bayer(pattern), ceiling);
    let mut rgb = gear_demosaic::bayer_with(&cfa, w, h, Bayer(pattern), Method::Residual, Some(noise));
    rgb.par_iter_mut().for_each(|px| {
        for c in 0..3 {
            px[c] /= wb[c];
        }
    });
    (rgb, noise, Bayer(pattern))
}

/// The quads (`qw × qh`; R, G1, G2, B at `pos` in each 2 × 2) as the sensor's mosaic (`2 qw × 2 qh`),
/// with its 2 × 2 pattern and, at each place of the 2 × 2, the quad's channel.
fn mosaic_of(quads: &[[f32; 4]], qw: usize, qh: usize, pos: [[u32; 2]; 4]) -> (Vec<f32>, [u8; 4], [usize; 4]) {
    let w = qw * 2;
    let mut pattern = [1u8; 4];
    let mut chan = [0usize; 4];
    for (k, p) in pos.iter().enumerate() {
        let at = (p[1] as usize & 1) * 2 + (p[0] as usize & 1);
        pattern[at] = [0, 1, 1, 2][k];
        chan[at] = k;
    }
    let mut cfa = vec![0f32; w * qh * 2];
    cfa.par_chunks_mut(w).enumerate().for_each(|(y, row)| {
        let q = &quads[(y / 2) * qw..(y / 2 + 1) * qw];
        for (x, v) in row.iter_mut().enumerate() {
            *v = q[x / 2][chan[(y & 1) * 2 + (x & 1)]];
        }
    });
    (cfa, pattern, chan)
}

/// The lens' axial chromatic aberration next to burnt highlights (purple fringing) taken out of the
/// demosaiced picture `rgb` (camera RGB, not balanced) of the quads: the violet or blue rim a
/// highlight far above white spills over its dark side, its colour brought back to that of its
/// surroundings (`gear_demosaic::take_out_purple`). Sources: the pixels whose green reaches the
/// sensor's white (measured on the mosaic). Then the rim of the same highlights, the 1 to 3 pixels
/// mixing highlight and object, mended where its red or blue stray from that mix
/// (`gear_demosaic::mend_rim`): the thin line the purple pass leaves where the surroundings are
/// themselves tinted.
fn take_out_axial(rgb: &mut [[f32; 3]], quads: &[[f32; 4]], qw: usize, qh: usize, meta: &raw::RawMeta) {
    let (w, h) = (qw * 2, qh * 2);
    let t0 = std::time::Instant::now();
    let (cfa, pattern, _) = mosaic_of(quads, qw, qh, meta.pos);
    let green = gear_demosaic::ceilings(&cfa, w, h, Bayer(pattern))[1];
    drop(cfa);
    let n = gear_demosaic::take_out_purple(rgb, w, h, meta.wb, green);
    let m = gear_demosaic::mend_rim(rgb, w, h, meta.wb, green);
    adam_core::session_log::line(
        "raw",
        &format!("Lens: axial chromatic aberration next to the highlights, {n} pixels, rims {m} pixels, in {:.1} s", t0.elapsed().as_secs_f64()),
    );
}

/// The lens' lateral chromatic aberration taken out of the quads (`qw × qh`; R, G1, G2, B at `pos`
/// in each 2 × 2): red and blue put back where green is, on the mosaic, before any demosaicing
/// (none removes the fringes after the fact). The camera tells nothing of its lens in these files,
/// so the field is measured in the picture itself (`gear_demosaic::measure_field`: the shift of red
/// and of blue against green over the frame, a radial curve and a constant shift per colour);
/// nothing is done when the picture cannot tell it surely, or when it is too small to matter.
/// Returns the field taken out.
fn take_out_lens(quads: &mut [[f32; 4]], qw: usize, qh: usize, pos: [[u32; 2]; 4]) -> Option<gear_demosaic::Field> {
    let (w, h) = (qw * 2, qh * 2);
    let (mut cfa, pattern, chan) = mosaic_of(quads, qw, qh, pos);
    let t0 = std::time::Instant::now();
    let ceiling = gear_demosaic::ceilings(&cfa, w, h, Bayer(pattern));
    let Some(field) = gear_demosaic::measure_field(&cfa, w, h, Bayer(pattern), ceiling) else {
        adam_core::session_log::line("raw", &format!("Lens: no lateral chromatic aberration to take out ({:.1} s)", t0.elapsed().as_secs_f64()));
        return None;
    };
    gear_demosaic::take_out_field(&mut cfa, w, h, Bayer(pattern), &field);
    // only red and blue moved
    quads.par_chunks_mut(qw).enumerate().for_each(|(qy, row)| {
        for (qx, q) in row.iter_mut().enumerate() {
            for (at, &k) in chan.iter().enumerate() {
                if k == 0 || k == 3 {
                    q[k] = cfa[(2 * qy + at / 2) * w + 2 * qx + at % 2];
                }
            }
        }
    });
    adam_core::session_log::line(
        "raw",
        &format!(
            "Lens: lateral chromatic aberration taken out, {:.2} photosite at most, in {:.1} s",
            field.largest(w, h),
            t0.elapsed().as_secs_f64()
        ),
    );
    Some(field)
}

/// The 6 × 6 mosaic `values` (`w × h`, black 0, white 1) demosaiced: `w × h` camera RGB, not white
/// balanced (as the mosaic). Balanced by `wb` first, as the 2 × 2 one, then:
/// - the lens' lateral chromatic aberration is taken out by the demosaicing, unless `lens` says
///   to leave it. It is measured on the mosaic itself (`gear_demosaic::measure_lateral`); the
///   curve the camera wrote in the file for its lens, when there is one ([`raf_lens`]), tells the
///   shape, up to the corners, and the picture what it shows beyond it;
/// - the burnt photosites are rebuilt from the colours that did not burn, as on the 2 × 2 mosaic
///   (`gear_demosaic::rebuild_highlights`).
///
/// With `learnt` (the file's ISO, its EXIF orientation and whether the network's own noise model
/// is this sensor's) the picture is the network's, on the graphics card (`gear-learnt`):
/// demosaiced and its noise reduced at once, a fine grain kept; the burnt photosites taken from
/// the path below (`gear_learnt::protect_highlights`), and the lens' fringes taken out after.
/// Should the card fail, the path below. Returns the picture and whether the network made it.
fn demosaic_xtrans(
    values: &[f32],
    w: usize,
    h: usize,
    pattern: XTrans,
    wb: [f32; 3],
    lens: Lens,
    learnt: Option<(f32, u16, bool)>,
    tell: &dyn Fn(f32),
) -> (Vec<[f32; 3]>, bool) {
    let wb = wb.map(|v| if v.is_finite() && v > 0.0 { v } else { 1.0 });
    let ceiling = gear_demosaic::ceilings(values, w, h, pattern);
    let ceiling = [ceiling[0] * wb[0], ceiling[1] * wb[1], ceiling[2] * wb[2]];
    let mut cfa = vec![0f32; w * h];
    cfa.par_chunks_mut(w).enumerate().for_each(|(y, row)| {
        for (x, v) in row.iter_mut().enumerate() {
            *v = values[y * w + x] * wb[pattern.color(x, y)];
        }
    });
    let lens = match lens {
        Lens::Leave => None,
        Lens::Correct(known) => gear_demosaic::measure_lateral(&cfa, w, h, pattern, ceiling, known.as_ref()),
    };
    if let Some((iso, orientation, calibrated)) = learnt {
        let t0 = std::time::Instant::now();
        // the noise of the photosites: the network's own model on its sensor, else measured here.
        // A floor the fit could not tell from 0 takes the calibrated sensor's floor against its
        // gain at that ISO: the network never saw a sensor without read noise
        let measured = (!calibrated).then(|| gear_demosaic::measure_noise_cells(values, w, h, 6, 0.98)).filter(|n| n.gain > 0.0).map(|mut n| {
            if n.floor <= 0.0 {
                if let Some((a, b)) = network(false).map(|net| net.noise_at(iso)) {
                    n.floor = n.gain * b / a;
                }
            }
            n
        });
        if let Some(mut rgb) = learnt_demosaic(values, w, h, pattern, wb, iso, orientation, measured.map(|n| (n.gain, n.floor)), tell) {
            let taken = gear_learnt::protect_highlights(&mut rgb, values, w, h, pattern, wb);
            if let Some(lens) = lens.as_ref() {
                gear_learnt::realign(&mut rgb, w, h, lens);
            }
            let noise = measured.map_or("the calibrated noise".to_string(), |n| {
                format!("the noise measured in the file (gain {:.3e}, floor {:.3e})", n.gain, n.floor)
            });
            adam_core::session_log::line(
                "raw",
                &format!(
                    "Deep Denoise: {w} x {h} at ISO {iso}, {noise}, in {:.1} s, {taken} pixels from the burnt highlights' path",
                    t0.elapsed().as_secs_f64()
                ),
            );
            return (rgb, true);
        }
        adam_core::session_log::line("raw", "Deep Denoise: the graphics card could not run it, Gear demosaicing instead");
    }
    gear_demosaic::rebuild_highlights(&mut cfa, w, h, pattern, ceiling);
    let mut rgb = gear_demosaic::xtrans(&cfa, w, h, pattern, lens);
    rgb.par_iter_mut().for_each(|px| {
        for c in 0..3 {
            px[c] /= wb[c];
        }
    });
    (rgb, false)
}

/// The learnt network on the card over the whole 6 × 6 mosaic (camera RGB, not balanced); None
/// without a card, a network, or when the card fails (memory).
/// `noise`: the photosites' (gain, floor) measured in the file (None: the network's own model at
/// `iso`).
#[allow(clippy::too_many_arguments)]
fn learnt_demosaic(
    values: &[f32],
    w: usize,
    h: usize,
    pattern: XTrans,
    wb: [f32; 3],
    iso: f32,
    orientation: u16,
    noise: Option<(f32, f32)>,
    tell: &dyn Fn(f32),
) -> Option<Vec<[f32; 3]>> {
    let (device, queue) = card()?;
    let net = network(false)?;
    let (a, b) = noise.unwrap_or_else(|| net.noise_at(iso));
    let inputs = gear_learnt::Inputs { wb, a, b, strength: 1.0, grain: net.default_grain };
    let gpu = gear_learnt::Gpu::new(&device, &queue, net, gear_learnt::TILE, inputs)?;
    let total = gear_learnt::tile_count(net, w, h, &pattern.0, orientation)?.max(1);
    let mut done = 0;
    gear_learnt::run(net, values, w, h, &pattern.0, orientation, inputs, |t| {
        let out = gpu.tile(t);
        done += 1;
        tell(done as f32 / total as f32);
        out
    })
}

/// The 2 × 2 mosaic of `quads` (`qw × qh`; R, G1, G2, B at `meta.pos` in each 2 × 2) through the
/// learnt network on the card: `2 qw × 2 qh` camera RGB, not balanced. None without a card, or
/// when it fails (the classical path then).
/// - The noise of the photosites is measured in the file (one model for the three colours, as the
///   sensor reads them: `gear_demosaic::measure_noise_cells` on the 2 × 2 cell); a floor the fit
///   cannot tell from 0 takes the network's generic sensor's against the gain.
/// - The mosaic is balanced by the one balance the network was trained under
///   ([`BAYER_TRAINED_WB`]), whatever the camera; the network's picture is divided back by it.
/// - Where the noise is strong, the network is told it is up to a quarter stronger
///   ([`bayer_strength`]).
/// - The network's colours are set back on the mosaic's, locally ([`gear_learnt::recalibrate`]).
/// - The burnt photosites are taken from the classical path
///   ([`gear_learnt::protect_highlights_bayer`]).
fn learnt_bayer(quads: &[[f32; 4]], qw: usize, qh: usize, meta: &raw::RawMeta, tell: &dyn Fn(f32)) -> Option<Vec<[f32; 3]>> {
    let (device, queue) = card()?;
    let net = network(true)?;
    let (w, h) = (qw * 2, qh * 2);
    let (values, colours, _) = mosaic_of(quads, qw, qh, meta.pos);
    let pattern = Bayer(colours);
    if !pattern.is_valid() || w < 16 || h < 16 {
        return None;
    }
    let t0 = std::time::Instant::now();
    let iso = meta.iso as f32;
    let ceiling = gear_demosaic::ceilings(&values, w, h, pattern);
    let clip = 0.98 * ceiling.iter().copied().fold(f32::MAX, f32::min);
    let measured = Some(gear_demosaic::measure_noise_cells(&values, w, h, 2, clip)).filter(|n| n.gain > 0.0).map(|mut n| {
        if n.floor <= 0.0 {
            let (a, b) = net.noise_at(iso.max(100.0));
            n.floor = n.gain * b / a;
        }
        n
    });
    let (a, b) = measured.map_or_else(|| net.noise_at(iso.max(100.0)), |n| (n.gain, n.floor));
    let strength = bayer_strength(a);
    let inputs = gear_learnt::Inputs { wb: BAYER_TRAINED_WB, a, b, strength, grain: net.default_grain };
    let Some(gpu) = gear_learnt::Gpu::fitting(&device, &queue, net, inputs) else {
        adam_core::session_log::line("raw", "Deep Denoise: the graphics card could not hold the network, Gear demosaicing instead");
        return None;
    };
    let seen: [u8; 36] = std::array::from_fn(|k| pattern.color(k % 6, k / 6) as u8);
    let total = gear_learnt::tile_count_with(net, w, h, &seen, meta.orientation, gpu.side())?.max(1);
    let mut done = 0usize;
    let Some(mut rgb) = gear_learnt::run_with(net, &values, w, h, &seen, meta.orientation, inputs, gpu.side(), |t| {
        let out = gpu.tile(t);
        done += 1;
        tell(done as f32 / total as f32);
        out
    }) else {
        adam_core::session_log::line("raw", "Deep Denoise: the graphics card could not run it, Gear demosaicing instead");
        return None;
    };
    let t_net = t0.elapsed().as_secs_f64();
    let changed = gear_learnt::recalibrate(&mut rgb, &values, w, h, |x, y| pattern.color(x, y), a, b, clip);
    let wb = meta.wb.map(|v| if v.is_finite() && v > 0.0 { v } else { 1.0 });
    let taken = gear_learnt::protect_highlights_bayer(&mut rgb, &values, w, h, pattern, wb);
    let noise = measured.map_or("the network's generic noise".to_string(), |n| {
        format!("the noise measured in the file (gain {:.3e}, floor {:.3e})", n.gain, n.floor)
    });
    adam_core::session_log::line(
        "raw",
        &format!(
            "Deep Denoise (2 x 2): {w} x {h} at ISO {iso}, {noise}, noise map x {strength:.2}, the network's training balance {:.3} / 1 / {:.3}, tiles of {}, network {t_net:.1} s, colours set back (mean change R {:.2} %, G {:.2} %, B {:.2} %) and highlights in {:.1} s, {taken} pixels from the burnt highlights' path",
            BAYER_TRAINED_WB[0],
            BAYER_TRAINED_WB[2],
            gpu.side(),
            100.0 * changed[0],
            100.0 * changed[1],
            100.0 * changed[2],
            t0.elapsed().as_secs_f64() - t_net
        ),
    );
    Some(rgb)
}

/// The balance (red, green, blue gains) the common 2 × 2 network was trained under: one for every
/// picture it saw. Handed another (each camera's daylight balance: red 1.95 to 3.4, blue 1.1 to
/// 1.65), it bends the colours of the dark, noisy areas, red too low and blue too high: 10 to 25 %
/// on the ratio of the colours of a flat dark patch, against 1 to 8 % under this one. The balance
/// only sets what the network sees: its picture is divided back by the same gains, so the file's
/// colours are not changed.
const BAYER_TRAINED_WB: [f32; 3] = [1.6192, 1.0, 1.8675];

/// How much stronger than measured the 2 × 2 network is told the noise is, from the photosites'
/// gain `a` (variance = a · value + floor, white = 1). Where the noise is strong (a GFX 50S II at
/// ISO 12800, a Z 9 at ISO 6400) the network, which saw few such pictures, takes part of the noise
/// for detail: it keeps it in patches and smooths beside them. Told a quarter more, the patches go
/// and the grain left is even, the edges kept. Where the noise is moderate (a GFX 50S II at ISO
/// 5000, a Z 9 at ISO 2000): as measured. Between, smoothly (in log a).
fn bayer_strength(a: f32) -> f32 {
    const MODERATE: f32 = 0.8e-3;
    const STRONG: f32 = 1.6e-3;
    const MOST: f32 = 1.25;
    if !(a > MODERATE) {
        return 1.0;
    }
    let t = ((a / MODERATE).ln() / (STRONG / MODERATE).ln()).clamp(0.0, 1.0);
    1.0 + (MOST - 1.0) * t * t * (3.0 - 2.0 * t)
}

#[cfg(test)]
mod tests;
