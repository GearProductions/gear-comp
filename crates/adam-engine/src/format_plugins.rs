//! Format plugins: libraries that open clips Gear Comp does not read itself.
//!
//! The interface is the viewer's (`iris-plugin`, copied in `vendor/`): the same library serves
//! both applications, whether it was built for interface 3 or for interface 2 (the loading side
//! is that crate's `host`). Libraries are loaded once, the first time one is needed: every library in
//! the `plugins` folder beside the executable, then the files and folders listed in
//! `GEAR_COMP_PLUGINS` (separated like `PATH`), then the format libraries of the add-ons in use
//! ([`crate::addons`]). The first two are the quick way, for a library someone builds or is
//! handed; an add-on is the packaged way. A library found twice is loaded once, from the
//! first place. A library that cannot be used is skipped and its reason kept ([`failed`]).
//!
//! A plugin declares the extensions it may open. For such a file it answers: not mine (another
//! reader gets the file), mine but broken (an error), or a clip. A clip's frames come as RGB
//! half float, or as a camera mosaic developed here ([`develop`]) with the levels, matrix and
//! filters the plugin gives. Either way the engine gets linear ACEScg float RGBA, converted from
//! the colour space the clip declares: a linear one ([`to_acescg`]) or, for RGB frames, one of
//! the encoded spaces the Read already decodes ([`encoded_space`]). Any other is refused by name.
//!
//! A reduced size (the engine's levels 1 and up, for proxies and playback) comes from the plugin
//! when its clip reads reduced sizes itself (interface 3); otherwise a mosaic is reduced here
//! from its samples, without the demosaic ([`Clip::frame_level`]).
//!
//! What becomes of the rest of what a clip declares:
//! - `max_parallel_reads` bounds the reads in progress ([`Clip::frame`] waits for its turn), and
//!   the read-ahead starts no more frames of the clip than that, so they are read in their order
//!   ([`Clip::max_reads`], `video_prefetch`);
//! - `reads_in_flight` (how many frames the viewer reads at once) is not followed: the
//!   read-ahead keeps its own number of readers. Measured on a 12288 x 8040 clip whose plugin
//!   asks for 3, on the processor: 2.1 frames a second with 3 reads at once against 3.1 with
//!   the engine's 6 at full size, and 20 against 22 at a quarter (most of a frame's time here
//!   is the engine's own conversion to tiles, which more readers spread over more cores);
//! - `pixel_aspect` (pixels that are not square: an anamorphic lens) brings the picture to
//!   square pixels by shrinking one side, as the cameras' own software does: 1.5 on a
//!   12288 x 8040 clip gives 12288 x 5360. No detail is made up, a Read needs no pixel aspect
//!   setting, and a scene made with that software keeps its sizes. The clip's details say so;
//! - the lines a plugin sends while it reads a frame (what belongs to that frame) are dropped:
//!   a Read's details are the clip's, the same on every frame;
//! - camera looks (`look.*` lines, tables from the camera's log to a display) are the viewer's
//!   way of showing a clip: here the picture comes in scene-linear and the viewer's display
//!   transform applies, so the lines are not shown;
//! - the statistics of a read (`file_bytes`, `read_ms`) are not shown: the engine times its own
//!   reads (`GEAR_COMP_PREFETCH_TRACE`).
//!
//! A plugin runs inside this program: a library that crashes takes the program down. Only
//! libraries the user installed are loaded.

mod develop;

use crate::image_io::InputSpace;
use anyhow::{anyhow, bail, Result};
use develop::{Area, Coded, Developed, Job, Kernels, Reduce, Sample};
use iris_plugin::abi::{self, Str};
use iris_plugin::host::Api;
use rayon::prelude::*;
use std::ffi::c_void;
use std::path::{Path, PathBuf};
use std::sync::{Arc, Condvar, Mutex, OnceLock};
use std::time::{Duration, Instant, SystemTime};

/// The files and folders of plugins to load besides the `plugins` folder.
pub const ENV: &str = "GEAR_COMP_PLUGINS";
/// Folder of plugins beside the executable.
pub const FOLDER: &str = "plugins";

/// A loaded plugin.
pub struct Loaded {
    pub name: String,
    pub version: String,
    pub path: PathBuf,
    /// Lowercase, without the dot.
    pub extensions: Vec<String>,
    /// The interface version the library was built for.
    pub interface: u32,
    /// The id of the add-on that gives the library; None for one of the `plugins` folder or
    /// of `GEAR_COMP_PLUGINS`.
    pub addon: Option<String>,
    api: Api,
}

struct Registry {
    plugins: Vec<Loaded>,
    /// Libraries that could not be used, and why.
    failed: Vec<(PathBuf, String)>,
}

static REGISTRY: OnceLock<Registry> = OnceLock::new();

fn registry() -> &'static Registry {
    REGISTRY.get_or_init(|| {
        let mut r = Registry { plugins: Vec::new(), failed: Vec::new() };
        for (p, addon) in candidates() {
            if r.plugins.iter().any(|l| l.path == p) || r.failed.iter().any(|(f, _)| *f == p) {
                continue;
            }
            match load(&p) {
                Ok(l) => r.plugins.push(Loaded { addon, ..l }),
                Err(e) => r.failed.push((p, format!("{e:#}"))),
            }
        }
        for (p, e) in &r.failed {
            eprintln!("format plugin {}: {e}", p.display());
        }
        r
    })
}

/// The plugins that loaded.
pub fn loaded() -> &'static [Loaded] {
    &registry().plugins
}

/// Libraries that were found but not loaded, with the reason.
pub fn failed() -> &'static [(PathBuf, String)] {
    &registry().failed
}

/// What a window shows of the format plugins: where libraries are looked for, the ones in use
/// and the ones that were found but skipped. Libraries given by add-ons are in `loaded` (with
/// their add-on's id) and in `skipped` ([`crate::addons::owner`] says whose a path is), not in
/// `places`.
pub struct Status {
    /// The `plugins` folder beside the executable (there or not), then each file or folder
    /// named in `GEAR_COMP_PLUGINS`, in the order they are searched.
    pub places: Vec<PathBuf>,
    /// Each with its path, name, version, interface version and extensions.
    pub loaded: &'static [Loaded],
    /// Library and reason.
    pub skipped: &'static [(PathBuf, String)],
}

/// See [`Status`]. Loads the plugins if nothing asked for them yet.
pub fn status() -> Status {
    Status { places: places(), loaded: loaded(), skipped: failed() }
}

/// Where plugin libraries are looked for, in order ([`Status::places`]).
pub fn places() -> Vec<PathBuf> {
    let mut out: Vec<PathBuf> = std::env::current_exe().ok().and_then(|e| e.parent().map(|d| d.join(FOLDER))).into_iter().collect();
    if let Some(list) = std::env::var_os(ENV) {
        out.extend(std::env::split_paths(&list).filter(|p| !p.as_os_str().is_empty()));
    }
    out
}

fn is_library(p: &Path) -> bool {
    p.extension().is_some_and(|e| e.eq_ignore_ascii_case(adam_core::platform::library_extension())) && p.is_file()
}

fn libraries_in(dir: &Path, out: &mut Vec<PathBuf>) {
    let Ok(rd) = std::fs::read_dir(dir) else { return };
    let mut v: Vec<PathBuf> = rd.filter_map(|e| e.ok().map(|e| e.path())).filter(|p| is_library(p)).collect();
    v.sort();
    out.extend(v);
}

/// Every library to try, in order, each with the id of the add-on that gives it (None for
/// the `plugins` folder and `GEAR_COMP_PLUGINS`).
fn candidates() -> Vec<(PathBuf, Option<String>)> {
    let mut out = Vec::new();
    for p in places() {
        if p.is_dir() {
            libraries_in(&p, &mut out);
        } else if p.is_file() {
            out.push(p);
        }
    }
    let mut out: Vec<(PathBuf, Option<String>)> = out.into_iter().map(|p| (p, None)).collect();
    out.extend(crate::addons::format_libraries().into_iter().map(|l| (l.path, Some(l.addon))));
    out
}

fn load(path: &Path) -> Result<Loaded> {
    // SAFETY: loading a library runs its initialisers; plugins are code the user installed. The
    // library stays loaded for the life of the process (its clips and tables point into it).
    let api = unsafe { Api::load(path) }.map_err(|e| anyhow!(e))?;
    Ok(loaded_from(api, path))
}

fn loaded_from(api: Api, path: &Path) -> Loaded {
    Loaded {
        name: api.name().to_string(),
        version: api.version().to_string(),
        path: path.to_path_buf(),
        extensions: api.extensions(),
        interface: api.interface(),
        addon: None,
        api,
    }
}

/// Extensions some plugin may open (lowercase, without the dot).
pub fn extensions() -> Vec<String> {
    let mut v: Vec<String> = loaded().iter().flat_map(|l| l.extensions.iter().cloned()).collect();
    v.sort();
    v.dedup();
    v
}

/// The extension of `path` when some plugin lists it.
fn claimed_extension(path: &Path) -> Option<String> {
    let ext = path.extension()?.to_str()?.to_ascii_lowercase();
    loaded().iter().any(|l| l.extensions.contains(&ext)).then_some(ext)
}

/// Does some plugin list this file's extension? (The file is not opened: a plugin may still
/// answer that it is not one of its own.)
pub fn claims(path: &Path) -> bool {
    claimed_extension(path).is_some()
}

// ---------------------------------------------------------------------------------- colour

/// Chromaticities of a set of primaries and its white point.
pub(crate) struct Primaries {
    pub(crate) red: [f64; 2],
    pub(crate) green: [f64; 2],
    pub(crate) blue: [f64; 2],
    pub(crate) white: [f64; 2],
}

const ACES_WHITE: [f64; 2] = [0.32168, 0.33767];
pub(crate) const D65: [f64; 2] = [0.3127, 0.3290];
pub(crate) const AP0: Primaries = Primaries { red: [0.7347, 0.2653], green: [0.0, 1.0], blue: [0.0001, -0.077], white: ACES_WHITE };
pub(crate) const AP1: Primaries = Primaries { red: [0.713, 0.293], green: [0.165, 0.830], blue: [0.128, 0.044], white: ACES_WHITE };
pub(crate) const REC709: Primaries = Primaries { red: [0.64, 0.33], green: [0.30, 0.60], blue: [0.15, 0.06], white: D65 };
pub(crate) const P3_D65: Primaries = Primaries { red: [0.680, 0.320], green: [0.265, 0.690], blue: [0.150, 0.060], white: D65 };
pub(crate) const REC2020: Primaries = Primaries { red: [0.708, 0.292], green: [0.170, 0.797], blue: [0.131, 0.046], white: D65 };
/// The primaries the id `lin_awg4_scene` names (a camera maker's published wide gamut).
pub(crate) const AWG4: Primaries = Primaries { red: [0.7347, 0.2653], green: [0.1424, 0.8576], blue: [0.0991, -0.0308], white: D65 };

type M3 = [[f64; 3]; 3];

fn mul(a: &M3, b: &M3) -> M3 {
    std::array::from_fn(|r| std::array::from_fn(|c| (0..3).map(|k| a[r][k] * b[k][c]).sum()))
}

fn mul_vec(m: &M3, v: [f64; 3]) -> [f64; 3] {
    std::array::from_fn(|r| m[r][0] * v[0] + m[r][1] * v[1] + m[r][2] * v[2])
}

fn inverse(m: &M3) -> M3 {
    let det = m[0][0] * (m[1][1] * m[2][2] - m[1][2] * m[2][1]) - m[0][1] * (m[1][0] * m[2][2] - m[1][2] * m[2][0])
        + m[0][2] * (m[1][0] * m[2][1] - m[1][1] * m[2][0]);
    let d = 1.0 / det;
    [
        [(m[1][1] * m[2][2] - m[1][2] * m[2][1]) * d, (m[0][2] * m[2][1] - m[0][1] * m[2][2]) * d, (m[0][1] * m[1][2] - m[0][2] * m[1][1]) * d],
        [(m[1][2] * m[2][0] - m[1][0] * m[2][2]) * d, (m[0][0] * m[2][2] - m[0][2] * m[2][0]) * d, (m[0][2] * m[1][0] - m[0][0] * m[1][2]) * d],
        [(m[1][0] * m[2][1] - m[1][1] * m[2][0]) * d, (m[0][1] * m[2][0] - m[0][0] * m[2][1]) * d, (m[0][0] * m[1][1] - m[0][1] * m[1][0]) * d],
    ]
}

fn xyz_of(c: [f64; 2]) -> [f64; 3] {
    [c[0] / c[1], 1.0, (1.0 - c[0] - c[1]) / c[1]]
}

impl Primaries {
    /// RGB → XYZ, the white at Y = 1.
    fn rgb_to_xyz(&self) -> M3 {
        let (r, g, b) = (xyz_of(self.red), xyz_of(self.green), xyz_of(self.blue));
        let m: M3 = [[r[0], g[0], b[0]], [r[1], g[1], b[1]], [r[2], g[2], b[2]]];
        let s = mul_vec(&inverse(&m), xyz_of(self.white));
        std::array::from_fn(|i| std::array::from_fn(|j| m[i][j] * s[j]))
    }

    /// These primaries → ACEScg, adapted between the two white points (Bradford), as the viewer
    /// does.
    pub(crate) fn to_acescg(&self) -> [[f32; 3]; 3] {
        const BRADFORD: M3 = [[0.8951, 0.2664, -0.1614], [-0.7502, 1.7135, 0.0367], [0.0389, -0.0685, 1.0296]];
        let (s, d) = (mul_vec(&BRADFORD, xyz_of(self.white)), mul_vec(&BRADFORD, xyz_of(AP1.white)));
        let scale: M3 = [[d[0] / s[0], 0.0, 0.0], [0.0, d[1] / s[1], 0.0], [0.0, 0.0, d[2] / s[2]]];
        let adapt = mul(&mul(&inverse(&BRADFORD), &scale), &BRADFORD);
        let m = mul(&mul(&inverse(&AP1.rgb_to_xyz()), &adapt), &self.rgb_to_xyz());
        m.map(|r| r.map(|v| v as f32))
    }
}

pub(crate) const IDENTITY: [[f32; 3]; 3] = [[1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]];

/// The matrix from the linear colour space a clip declares (the names the viewer reads) to
/// ACEScg; `None` for a space that is not linear, or not known. A clip that declares nothing
/// is taken as ACEScg, as the viewer takes it.
pub fn to_acescg(space: &str) -> Option<[[f32; 3]; 3]> {
    let h = space.trim().to_ascii_lowercase();
    Some(match h.as_str() {
        "" | "lin_ap1_scene" | "acescg" | "lin_ap1" => IDENTITY,
        "lin_ap0_scene" | "aces2065-1" | "aces" | "aces2065_1" => AP0.to_acescg(),
        "lin_rec709_scene" | "lin_srgb" | "linear" | "scene_linear" | "lin_rec709" | "linear rec.709 (srgb)" => REC709.to_acescg(),
        "lin_p3d65_scene" => P3_D65.to_acescg(),
        "lin_rec2020_scene" => REC2020.to_acescg(),
        "lin_awg4_scene" | "lin_awg4" | "lin_arri_wide_gamut_4" | "linear arri wide gamut 4" => AWG4.to_acescg(),
        _ => return None,
    })
}

/// The Read's input space for a colour space a clip declares that is not linear (the names the
/// viewer reads): only the spaces whose curve and primaries the engine already has, with the
/// same definitions as the viewer's. `None` for every other (other log curves, HDR video, XYZ,
/// data): such a clip is refused by name.
pub fn encoded_space(space: &str) -> Option<InputSpace> {
    let h = space.trim().to_ascii_lowercase();
    let slog3 = h.contains("slog3") || h.contains("s-log3");
    Some(match h.as_str() {
        "srgb_rec709_scene" | "srgb_tx" | "srgb" | "srgb_texture" | "srgb_rec709_display" | "srgb - texture" => InputSpace::Srgb,
        "g24_rec709_display" | "rec709" | "bt1886" => InputSpace::Rec709Video,
        _ if slog3 && h.contains("cine") => InputSpace::SonySLog3Cine,
        _ if slog3 => InputSpace::SonySLog3,
        _ if h.contains("logc4") => InputSpace::ArriLogC4,
        _ if h.contains("logc") => InputSpace::ArriLogC3,
        _ => return None,
    })
}

/// The linear value of every half float through the curve of `space` (by the half's 16 bits):
/// the formula itself, once per value, so a frame costs one look-up per sample.
fn decode_table(space: InputSpace) -> Box<[f32; 65536]> {
    let v: Vec<f32> = (0..=u16::MAX).map(|bits| space.decode_value(half::f16::from_bits(bits).to_f32())).collect();
    v.into_boxed_slice().try_into().expect("65536 values")
}

fn mat_mul(a: &[[f32; 3]; 3], b: &[[f32; 3]; 3]) -> [[f32; 3]; 3] {
    std::array::from_fn(|r| std::array::from_fn(|c| (0..3).map(|k| a[r][k] * b[k][c]).sum()))
}

// ------------------------------------------------------------------------------------ calls

/// What a plugin sends back during a call.
#[derive(Default)]
struct Texts {
    error: Option<String>,
    format: String,
    timecode: Option<String>,
    colorspace: String,
    meta: Vec<(String, String)>,
}

unsafe extern "C" fn on_text(ctx: *mut c_void, what: u32, key: Str, value: Str) {
    // SAFETY: `ctx` is the `Texts` of the call in progress; the strings live for this call.
    let t = unsafe { &mut *(ctx as *mut Texts) };
    let (k, v) = unsafe { (key.as_str().to_string(), value.as_str().to_string()) };
    match what {
        abi::text::ERROR => t.error = Some(v),
        abi::text::FORMAT => t.format = v,
        abi::text::TIMECODE => t.timecode = Some(v).filter(|v| !v.is_empty()),
        abi::text::COLORSPACE => t.colorspace = v,
        abi::text::META => t.meta.push((k, v)),
        _ => {}
    }
}

fn host(t: &mut Texts) -> abi::Host {
    abi::Host { ctx: t as *mut Texts as *mut c_void, text: on_text }
}

/// A plugin's clip; closed when dropped.
struct ClipHandle {
    api: Api,
    clip: *mut c_void,
}

// SAFETY: the plugin interface requires a clip to be readable from several threads at once.
unsafe impl Send for ClipHandle {}
unsafe impl Sync for ClipHandle {}

impl Drop for ClipHandle {
    fn drop(&mut self) {
        // SAFETY: opened by this plugin, closed once, no read in progress (we are dropped).
        unsafe { self.api.close(self.clip) };
    }
}

enum Out {
    Mosaic {
        sample: u32,
        width: usize,
        height: usize,
        cfa: [u8; 4],
        active: Area,
        crop: Area,
        /// Coded samples: the table, padded to every 16-bit code.
        lut: Option<Box<[f32; 65536]>>,
        /// The plugin's demosaic filters, by absolute 2x2 site.
        kernels: Option<Box<Kernels>>,
        below_black: f32,
    },
    Rgb {
        width: usize,
        height: usize,
    },
}

/// At most `max` reads of a clip at once (0: no limit): the plugin's own bound.
struct Gate {
    max: usize,
    busy: Mutex<usize>,
    freed: Condvar,
}

struct Pass<'a>(&'a Gate);

impl Gate {
    fn enter(&self) -> Pass<'_> {
        if self.max > 0 {
            let mut busy = self.busy.lock().unwrap();
            while *busy >= self.max {
                busy = self.freed.wait(busy).unwrap();
            }
            *busy += 1;
        }
        Pass(self)
    }
}

impl Drop for Pass<'_> {
    fn drop(&mut self) {
        if self.0.max > 0 {
            *self.0.busy.lock().unwrap() -= 1;
            self.0.freed.notify_one();
        }
    }
}

/// Bytes at an alignment of 256 (what the viewer gives plugins for RGB rows), zeroed.
struct Aligned {
    ptr: *mut u8,
    layout: std::alloc::Layout,
}

/// Alignment of an RGB frame's rows.
const ROW_ALIGN: usize = 256;

impl Aligned {
    fn zeroed(len: usize) -> Aligned {
        let layout = std::alloc::Layout::from_size_align(len.max(ROW_ALIGN), ROW_ALIGN).expect("a frame's size");
        // SAFETY: the layout's size is not zero.
        let ptr = unsafe { std::alloc::alloc_zeroed(layout) };
        if ptr.is_null() {
            std::alloc::handle_alloc_error(layout);
        }
        Aligned { ptr, layout }
    }

    fn bytes(&self) -> &[u8] {
        // SAFETY: allocated with this size, initialised (zeroed), ours alone.
        unsafe { std::slice::from_raw_parts(self.ptr, self.layout.size()) }
    }
}

impl Drop for Aligned {
    fn drop(&mut self) {
        // SAFETY: allocated by `zeroed` with this layout.
        unsafe { std::alloc::dealloc(self.ptr, self.layout) };
    }
}

// SAFETY: plain memory, owned.
unsafe impl Send for Aligned {}
unsafe impl Sync for Aligned {}

/// A clip a plugin opened. Reads may run on several threads at once.
pub struct Clip {
    pub path: PathBuf,
    /// The plugin's name and version.
    pub plugin: String,
    pub plugin_version: String,
    /// One line about the file's format, from the plugin.
    pub format: String,
    pub frames: usize,
    pub fps: f64,
    /// The picture's size, cropped, turned the right way up and brought to square pixels.
    pub width: u32,
    pub height: u32,
    /// The colour space the plugin declares (empty: none declared).
    pub colorspace: String,
    pub timecode: Option<String>,
    pub pixel_aspect: f32,
    /// Lines for the clip's details, from the plugin.
    pub meta: Vec<(String, String)>,
    handle: ClipHandle,
    out: Out,
    /// The reduced sizes the plugin reads itself: level 1 first (empty: full frames only).
    reduced: Vec<abi::Shape>,
    orientation: u16,
    to_acescg: [[f32; 3]; 3],
    /// An RGB clip in an encoded space ([`encoded_space`]): the linear value of each half,
    /// looked up before `to_acescg`.
    curve: Option<Box<[f32; 65536]>>,
    gate: Gate,
}

/// The engine never asks a plugin for more reduced sizes than this.
const MAX_LEVELS: u32 = 6;

fn area(r: abi::Rect) -> Area {
    Area { x: r.x as usize, y: r.y as usize, w: r.w as usize, h: r.h as usize }
}

/// Asks plugin `p` to open `path` (`None`: not its file).
fn open_with(p: &Loaded, path: &Path) -> Result<Option<Clip>> {
    let mut texts = Texts::default();
    let h = host(&mut texts);
    let mut ci = abi::ClipInfo::defaults();
    let p_str = path.to_string_lossy();
    // SAFETY: the arguments are valid for the call.
    let clip = unsafe { p.api.open(&p_str, &mut ci, &h) };
    if clip.is_null() {
        if let Some(e) = texts.error {
            // (most plugins name the file themselves)
            if e.contains(&*p_str) {
                bail!("{e} ({})", p.name);
            }
            bail!("{} ({}): {e}", path.display(), p.name);
        }
        return Ok(None);
    }
    // (closed again if anything below refuses the clip)
    let handle = ClipHandle { api: p.api, clip };
    Clip::new(path, p, handle, &ci, texts).map(Some)
}

impl Clip {
    fn new(path: &Path, p: &Loaded, handle: ClipHandle, ci: &abi::ClipInfo, texts: Texts) -> Result<Clip> {
        let (sw, sh) = (ci.stored_width as usize, ci.stored_height as usize);
        if sw == 0 || sh == 0 || ci.frames == 0 {
            bail!("{}: {} opened it with no frames or no size", path.display(), p.name);
        }
        let out = match ci.output {
            abi::output::MOSAIC => {
                let full = abi::Rect { x: 0, y: 0, w: sw as u32, h: sh as u32 };
                let active = if ci.active.w == 0 { full } else { ci.active };
                let crop = if ci.crop.w == 0 { active } else { ci.crop };
                let inside = |r: abi::Rect, o: abi::Rect| {
                    r.x >= o.x
                        && r.y >= o.y
                        && r.x as u64 + r.w as u64 <= o.x as u64 + o.w as u64
                        && r.y as u64 + r.h as u64 <= o.y as u64 + o.h as u64
                        && r.w > 0
                        && r.h > 0
                };
                if !inside(active, full) || !inside(crop, active) {
                    bail!("{}: {}: picture areas outside the mosaic", path.display(), p.name);
                }
                if ci.cfa.iter().any(|&c| c > 2) {
                    bail!("{}: {}: colour filter planes must be 0, 1 or 2", path.display(), p.name);
                }
                let lut = match ci.sample {
                    abi::sample::U16 | abi::sample::F32 => None,
                    abi::sample::CODED => {
                        if ci.lut.is_null() || ci.lut_len == 0 {
                            bail!("{}: {}: coded samples without a table", path.display(), p.name);
                        }
                        // SAFETY: the plugin's table, `lut_len` entries, alive while the clip is open.
                        let t = unsafe { std::slice::from_raw_parts(ci.lut, ci.lut_len as usize) };
                        let mut full: Box<[f32; 65536]> = vec![0f32; 65536].into_boxed_slice().try_into().expect("65536 values");
                        for (i, v) in full.iter_mut().enumerate() {
                            *v = t[i.min(t.len() - 1)];
                        }
                        Some(full)
                    }
                    s => bail!("{}: {}: unknown sample type {s}", path.display(), p.name),
                };
                let kernels: Option<Box<Kernels>> = match (ci.demosaic.is_null(), ci.demosaic_len) {
                    (true, _) | (false, 0) => None,
                    (false, 300) => {
                        // SAFETY: the plugin's 300 weights, alive while the clip is open.
                        let t = unsafe { std::slice::from_raw_parts(ci.demosaic, 300) };
                        if t.iter().any(|v| !v.is_finite()) {
                            bail!("{}: {}: demosaic filters that are not finite", path.display(), p.name);
                        }
                        Some(Box::new(std::array::from_fn(|s| std::array::from_fn(|c| std::array::from_fn(|i| t[(s * 3 + c) * 25 + i])))))
                    }
                    (false, n) => bail!("{}: {}: demosaic filters of {n} weights (300 expected)", path.display(), p.name),
                };
                Out::Mosaic {
                    sample: ci.sample,
                    width: sw,
                    height: sh,
                    cfa: ci.cfa,
                    active: area(active),
                    crop: area(crop),
                    lut,
                    kernels,
                    below_black: if ci.below_black.is_finite() { ci.below_black } else { 1.0 },
                }
            }
            abi::output::RGB_F16 => Out::Rgb { width: sw, height: sh },
            o => bail!("{}: {}: unknown output kind {o}", path.display(), p.name),
        };
        let (to_acescg, curve) = match (to_acescg(&texts.colorspace), encoded_space(&texts.colorspace)) {
            (Some(m), _) => (m, None),
            // (a mosaic is developed in linear light: an encoded space only suits RGB frames)
            (None, Some(space)) if matches!(out, Out::Rgb { .. }) => (space.to_acescg().map(|r| r.map(|v| v as f32)), Some(decode_table(space))),
            _ => bail!("{}: {} gives it in the colour space “{}”, which Gear Comp does not convert", path.display(), p.name, texts.colorspace),
        };
        let (w, h) = match &out {
            Out::Mosaic { crop, .. } => (crop.w, crop.h),
            Out::Rgb { width, height } => (*width, *height),
        };
        let orientation = (ci.orientation as u16).clamp(1, 8);
        let (w, h) = if orientation >= 5 { (h, w) } else { (w, h) };
        let pixel_aspect = if ci.pixel_aspect > 0.0 { ci.pixel_aspect } else { 1.0 };
        // (a picture turned a quarter has its pixels turned too)
        let (w, h) = square_pixels(w, h, if orientation >= 5 { 1.0 / pixel_aspect } else { pixel_aspect });
        // the reduced sizes the plugin reads itself (a kind this host does not know ends the list)
        let reduced: Vec<abi::Shape> = (1..=ci.levels.min(MAX_LEVELS)).map_while(|l| abi::shape(ci, l)).collect();
        // (camera looks are the viewer's: their lines are not shown here)
        let meta: Vec<(String, String)> = texts.meta.into_iter().filter(|(k, _)| !k.starts_with("look.") && !k.starts_with("looks.")).collect();
        Ok(Clip {
            path: path.to_path_buf(),
            plugin: p.name.clone(),
            plugin_version: p.version.clone(),
            format: if texts.format.is_empty() { p.name.clone() } else { texts.format },
            frames: ci.frames as usize,
            fps: if ci.fps > 0.0 { ci.fps } else { 24.0 },
            width: w as u32,
            height: h as u32,
            colorspace: texts.colorspace,
            timecode: texts.timecode,
            pixel_aspect,
            meta,
            handle,
            out,
            reduced,
            orientation,
            to_acescg,
            curve,
            gate: Gate { max: ci.max_parallel_reads as usize, busy: Mutex::new(0), freed: Condvar::new() },
        })
    }

    /// The plugin's bound on reads of this clip at once (0: none). A read beyond it waits inside
    /// [`Clip::frame`], in no particular order: a read-ahead should not start more.
    pub fn max_reads(&self) -> usize {
        self.gate.max
    }

    /// How many reduced sizes the plugin reads itself for this clip (0: full frames only).
    pub fn plugin_levels(&self) -> u32 {
        self.reduced.len() as u32
    }

    /// Asks the plugin for frame `index` at its `level` (0: full) into `buf` (`len` bytes, rows
    /// `stride` apart).
    fn call(&self, index: usize, level: u32, buf: *mut u8, len: usize, stride: usize) -> Result<abi::FrameOut> {
        let mut texts = Texts::default();
        let mut o = abi::FrameOut { buf, len, stride, develop: abi::Develop::default(), file_bytes: 0, read_ms: 0.0 };
        let h = host(&mut texts);
        // SAFETY: the buffer is ours, `len` bytes long and aligned for the samples; the clip is open.
        let r = unsafe { self.handle.api.read(self.handle.clip, index as u64, level, &mut o, &h) };
        if r != 0 {
            let e = texts.error.take().unwrap_or_else(|| "the plugin could not read it".into());
            bail!("{} frame {}: {e}", self.path.display(), index + 1);
        }
        Ok(o)
    }

    #[allow(clippy::too_many_arguments)]
    fn develop_mosaic<T: Sample>(
        &self,
        data: &[T],
        ctx: &T::Ctx,
        width: usize,
        cfa: [u8; 4],
        active: Area,
        crop: Area,
        d: &abi::Develop,
        kernels: Option<&Kernels>,
        below_black: f32,
        reduce: Option<Reduce>,
    ) -> Developed {
        let job = Job {
            data,
            ctx,
            row_len: width,
            plane: cfa,
            active,
            crop,
            black: d.black,
            scale: d.scale,
            sat: d.sat,
            matrix: mat_mul(&self.to_acescg, &d.matrix),
            kernels,
            below_black,
        };
        match reduce {
            Some(how) => job.run_reduced(how),
            None => job.run(),
        }
    }

    /// Frame `frame` (1..): width, height, linear ACEScg float RGBA (alpha 1), rows from the top,
    /// in square pixels.
    pub fn frame(&self, frame: i32) -> Result<(u32, u32, Vec<f32>)> {
        let (dev, _) = self.read(frame, 0)?;
        let (w, h) = (dev.width as u32, dev.height as u32);
        if (w, h) == (self.width, self.height) {
            return Ok((w, h, dev.rgba));
        }
        Ok((self.width, self.height, crate::resample_area(&dev.rgba, w, h, self.width, self.height)))
    }

    /// Frame `frame` reduced for the engine's `level` (1 and up), whose size is `want`: the
    /// plugin's own reduced size when the clip has one, else a mosaic reduced here from its
    /// samples (no demosaic), else the full frame. The picture is `want` or larger (the caller
    /// reduces what is larger): a grid of blocks can cover one pixel more than `want`, and that
    /// last column or row is dropped here. Pixels that are not square come as stored (larger
    /// than `want` on one side): the caller's reduction brings them to square.
    pub fn frame_level(&self, frame: i32, level: u32, want: (u32, u32)) -> Result<(u32, u32, Vec<f32>)> {
        let (dev, made) = self.read(frame, level)?;
        let (w, h, rgba) = (dev.width as u32, dev.height as u32, dev.rgba);
        // (only a picture made for this very level: one made for a larger size is the caller's to reduce)
        if made == level && (w == want.0 || w == want.0 + 1) && (h == want.1 || h == want.1 + 1) && (w, h) != want {
            let mut out = Vec::with_capacity(want.0 as usize * want.1 as usize * 4);
            for row in rgba.chunks_exact(w as usize * 4).take(want.1 as usize) {
                out.extend_from_slice(&row[..want.0 as usize * 4]);
            }
            return Ok((want.0, want.1, out));
        }
        Ok((w, h, rgba))
    }

    /// The frame for the engine's `level`, and the level the picture was made for (0: the full
    /// frame; less than `level` when neither the plugin nor this host reduces that far).
    fn read(&self, frame: i32, level: u32) -> Result<(Developed, u32)> {
        if frame < 1 || frame as usize > self.frames {
            bail!("{}: frame {frame} out of range (1 to {})", self.path.display(), self.frames);
        }
        let index = frame as usize - 1;
        let _pass = self.gate.enter();
        // the plugin's own reduced size, the nearest one that is not smaller than what is asked
        let own = level.min(self.reduced.len() as u32);
        let shape = (own > 0).then(|| self.reduced[own as usize - 1]);
        let (dev, made) = match (&self.out, shape) {
            (_, Some(s)) if s.output == abi::output::RGB_F16 => (self.read_rgb(index, own, s.width as usize, s.height as usize)?, own),
            (&Out::Rgb { width, height }, _) => (self.read_rgb(index, 0, width, height)?, 0),
            (&Out::Mosaic { sample, width, height, cfa, active, crop, ref lut, ref kernels, below_black }, shape) => {
                // what to ask the plugin for, and what to do with it
                let (asked, n, reduce) = match shape {
                    Some(s) => {
                        let (cw, ch) = (s.width as usize, s.height as usize);
                        (own, cw * ch * 4, Some(Reduce::Sites { width: cw, height: ch, level: own }))
                    }
                    // (binned here up to an eighth: the caller reduces further)
                    None => (0, width * height, (level > 0).then_some(Reduce::Bin { level: level.min(3) })),
                };
                let made = if shape.is_some() { own } else { level.min(3) };
                let dev = if sample == abi::sample::F32 {
                    let mut v = vec![0f32; n];
                    let o = self.call(index, asked, v.as_mut_ptr() as *mut u8, n * 4, width * 4)?;
                    self.develop_mosaic(&v, &(), width, cfa, active, crop, &o.develop, kernels.as_deref(), below_black, reduce)
                } else {
                    let mut v = vec![0u16; n];
                    let o = self.call(index, asked, v.as_mut_ptr() as *mut u8, n * 2, width * 2)?;
                    match lut {
                        Some(t) => {
                            // SAFETY: `Coded` is a transparent u16.
                            let c: &[Coded] = unsafe { std::slice::from_raw_parts(v.as_ptr() as *const Coded, v.len()) };
                            self.develop_mosaic(c, &**t, width, cfa, active, crop, &o.develop, kernels.as_deref(), below_black, reduce)
                        }
                        None => self.develop_mosaic(&v, &(), width, cfa, active, crop, &o.develop, kernels.as_deref(), below_black, reduce),
                    }
                };
                (dev, made)
            }
        };
        let dev = if self.orientation > 1 { develop::orient(&dev, self.orientation).unwrap_or(dev) } else { dev };
        Ok((dev, made))
    }

    /// An RGB frame of `width` x `height` pixels at the plugin's `level`, as ACEScg.
    fn read_rgb(&self, index: usize, level: u32, width: usize, height: usize) -> Result<Developed> {
        let stride = (width * 6).div_ceil(ROW_ALIGN) * ROW_ALIGN;
        let buf = Aligned::zeroed(stride * height);
        self.call(index, level, buf.ptr, stride * height, stride)?;
        Ok(self.rgb_to_acescg(buf.bytes(), stride, width, height))
    }

    /// A plugin's RGB half floats (rows `stride` bytes apart) as ACEScg float RGBA. Rows are
    /// converted in batches (a 12K frame is 300 million halves) straight into memory that is
    /// not cleared first.
    fn rgb_to_acescg(&self, bytes: &[u8], stride: usize, width: usize, height: usize) -> Developed {
        use half::slice::HalfFloatSliceExt;
        let m = self.to_acescg;
        let identity = m == IDENTITY;
        let curve = self.curve.as_deref();
        let mut rgba: Vec<f32> = Vec::with_capacity(width * height * 4);
        if width > 0 && height > 0 {
            rgba.spare_capacity_mut()[..width * height * 4].par_chunks_mut(width * 4).enumerate().for_each_init(
                || vec![0f32; width * 3],
                |rgb, (y, row)| {
                    let src = &bytes[y * stride..y * stride + width * 6];
                    // SAFETY: the rows start on multiples of `ROW_ALIGN` in an `Aligned` buffer, so
                    // the bytes are aligned for 16-bit values, and `width * 3` of them are in `src`.
                    let halves: &[half::f16] = unsafe { std::slice::from_raw_parts(src.as_ptr() as *const half::f16, width * 3) };
                    match curve {
                        Some(table) => rgb.iter_mut().zip(halves).for_each(|(o, h)| *o = table[h.to_bits() as usize]),
                        None => halves.convert_to_f32_slice(rgb),
                    }
                    for (o, p) in row.chunks_exact_mut(4).zip(rgb.chunks_exact(3)) {
                        let (r, g, b) = (p[0], p[1], p[2]);
                        if identity {
                            o[0].write(r);
                            o[1].write(g);
                            o[2].write(b);
                        } else {
                            o[0].write(m[0][0] * r + m[0][1] * g + m[0][2] * b);
                            o[1].write(m[1][0] * r + m[1][1] * g + m[1][2] * b);
                            o[2].write(m[2][0] * r + m[2][1] * g + m[2][2] * b);
                        }
                        o[3].write(1.0);
                    }
                },
            );
            // SAFETY: every value of the `width * height * 4` was written just above (each row
            // whole, by one thread).
            unsafe { rgba.set_len(width * height * 4) };
        }
        Developed { rgba, width, height }
    }
}

// ------------------------------------------------------------------------- the clips in use

/// What the plugins say of a file.
#[derive(Clone)]
pub enum Lookup {
    /// A plugin opened it.
    Clip(Arc<Clip>),
    /// A plugin's file that cannot be read, and why.
    Broken(String),
    /// No plugin takes it.
    NotMine,
}

struct Entry {
    key: String,
    /// The file's size and date when it was opened (`None`: no such file).
    stamp: Option<(u64, SystemTime)>,
    checked: Instant,
    result: Lookup,
}

/// Clips kept open (the most recently used last).
const KEPT: usize = 16;
/// A file is looked at again on disk at most this often.
const RECHECK: Duration = Duration::from_secs(2);

fn clips() -> &'static Mutex<Vec<Entry>> {
    static CLIPS: OnceLock<Mutex<Vec<Entry>>> = OnceLock::new();
    CLIPS.get_or_init(Default::default)
}

fn stamp(path: &Path) -> Option<(u64, SystemTime)> {
    let m = std::fs::metadata(path).ok()?;
    Some((m.len(), m.modified().unwrap_or(SystemTime::UNIX_EPOCH)))
}

/// The entry of `key` if it still stands for the file on disk (moved to the end: last used).
fn cached(key: &str, path: &Path) -> Option<Lookup> {
    let mut clips = clips().lock().unwrap();
    let i = clips.iter().position(|e| e.key == key)?;
    if clips[i].checked.elapsed() >= RECHECK {
        if stamp(path) != clips[i].stamp {
            clips.remove(i);
            return None;
        }
        clips[i].checked = Instant::now();
    }
    let e = clips.remove(i);
    let r = e.result.clone();
    clips.push(e);
    Some(r)
}

/// Asks the plugins that list this file's extension, in order, to open it. The answer is kept
/// while the file does not change, and an open clip is shared by everyone who reads it.
pub fn lookup(path: &Path) -> Lookup {
    let Some(ext) = claimed_extension(path) else { return Lookup::NotMine };
    let key = adam_core::platform::path_key(&path.to_string_lossy());
    if let Some(r) = cached(&key, path) {
        return r;
    }
    // one open at a time: the readers of a clip all ask at once when it first shows
    static OPEN: Mutex<()> = Mutex::new(());
    let _g = OPEN.lock().unwrap();
    if let Some(r) = cached(&key, path) {
        return r;
    }
    let st = stamp(path);
    let mut result = Lookup::NotMine;
    for p in loaded().iter().filter(|p| p.extensions.contains(&ext)) {
        match open_with(p, path) {
            Ok(Some(c)) => {
                result = Lookup::Clip(Arc::new(c));
                break;
            }
            Ok(None) => {}
            Err(e) => {
                result = Lookup::Broken(format!("{e:#}"));
                break;
            }
        }
    }
    let mut clips = clips().lock().unwrap();
    if clips.len() >= KEPT {
        clips.remove(0);
    }
    clips.push(Entry { key, stamp: st, checked: Instant::now(), result: result.clone() });
    result
}

/// The size in square pixels of a `w` x `h` picture whose pixels are `aspect` times as wide as
/// tall: the side that is too long shrinks.
fn square_pixels(w: usize, h: usize, aspect: f32) -> (usize, usize) {
    if (aspect - 1.0).abs() <= 1e-3 || !aspect.is_finite() {
        (w, h)
    } else if aspect > 1.0 {
        (w, ((h as f32 / aspect).round() as usize).max(1))
    } else {
        (((w as f32 * aspect).round() as usize).max(1), h)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use iris_plugin::{Clip as PClip, ClipInfo, Develop, Frame as PFrame, Levels, Output, Pixels, Plugin, Rect, Reduced, Samples};

    const W: u32 = 6;
    const H: u32 = 4;

    /// A plugin for `*.t16` (16-bit mosaic), `*.tcode` (coded through a table, mirrored),
    /// `*.tf32` (float mosaic), `*.trgb` (RGB), `*.tlog` (a space that is not linear), `*.tbad`
    /// (an error) and `*.tnone` (not its file), all flat colours. `*.tsites` is `*.t16` with two
    /// reduced sizes given as sites, `*.trgb2` is `*.trgb` with one reduced size, and `*.tmrgb` a
    /// mosaic whose one reduced size is RGB: a reduced frame's values are those of the full one
    /// times its level plus one, so a test sees who made it.
    struct Test;

    impl Plugin for Test {
        const NAME: &'static str = "test";
        const VERSION: &'static str = "1";
        const EXTENSIONS: &'static str = "t16,tcode,tf32,trgb,tlog,tbad,tnone,tsites,trgb2,tmrgb";
        fn open(path: &Path) -> Result<Option<(ClipInfo, Box<dyn PClip>)>> {
            let ext = path.extension().unwrap().to_str().unwrap().to_string();
            let full = Rect { x: 0, y: 0, w: W, h: H };
            let mosaic =
                |samples| Output::Mosaic { samples, width: W, height: H, cfa: [1, 0, 2, 1], active: full, crop: Rect { x: 1, y: 1, w: 4, h: 2 } };
            let mut info = match ext.as_str() {
                "t16" | "tsites" | "tmrgb" => ClipInfo::new(3, 25.0, mosaic(Samples::U16)),
                // code c is worth 10 c
                "tcode" => ClipInfo::new(3, 25.0, mosaic(Samples::Coded((0..300).map(|c| c as f32 * 10.0).collect()))),
                "tf32" => ClipInfo::new(3, 25.0, mosaic(Samples::F32)),
                "trgb" | "tlog" | "trgb2" => ClipInfo::new(3, 25.0, Output::RgbF16 { width: W, height: H }),
                "tbad" => anyhow::bail!("broken file"),
                _ => return Ok(None),
            };
            if ext == "tcode" {
                info.orientation = 2;
            }
            info.levels = match ext.as_str() {
                "tsites" => Some(Levels { count: 2, output: Reduced::Sites }),
                "trgb2" | "tmrgb" => Some(Levels { count: 1, output: Reduced::RgbF16 }),
                _ => None,
            };
            info.format = format!("test {ext}");
            info.colorspace = if ext == "tlog" { "some_log_curve".into() } else { "lin_ap1_scene".into() };
            info.timecode = Some("01:00:00:00".into());
            info.max_parallel_reads = 2;
            info.meta.push(("lens".into(), "50 mm".into()));
            info.meta.push(("look.a.name".into(), "not shown".into()));
            Ok(Some((info, Box::new(TestClip { coded: ext == "tcode" }))))
        }
    }

    struct TestClip {
        coded: bool,
    }

    impl PClip for TestClip {
        fn read(&self, index: usize, f: &mut PFrame<'_>) -> Result<()> {
            if index == 2 {
                anyhow::bail!("frame three is damaged");
            }
            // green sites 300, red 200, blue 100 (as codes: 30, 20, 10)
            let site = |i: usize| [300u16, 200, 100, 300][(i / W as usize % 2) * 2 + i % 2];
            let gain = f.level as u16 + 1;
            let (fw, fh) = (f.width as usize, f.height as usize);
            match &mut f.pixels {
                // a reduced size: cells of the four sites
                Pixels::U16(m) if f.level > 0 => {
                    assert_eq!(m.len(), fw * fh * 4);
                    for cell in m.chunks_exact_mut(4) {
                        cell.copy_from_slice(&[300 * gain, 200 * gain, 100 * gain, 300 * gain]);
                    }
                }
                Pixels::U16(m) => {
                    for (i, s) in m.iter_mut().enumerate() {
                        *s = if self.coded { site(i) / 10 } else { site(i) };
                    }
                }
                Pixels::F32(m) => {
                    for (i, s) in m.iter_mut().enumerate() {
                        *s = site(i) as f32;
                    }
                }
                Pixels::RgbF16 { data, stride } => {
                    for y in 0..fh {
                        for x in 0..fw {
                            for (c, v) in [0.25f32, 0.5, 0.75].into_iter().enumerate() {
                                let o = y * *stride + (x * 3 + c) * 2;
                                data[o..o + 2].copy_from_slice(&half::f16::from_f32(v * gain as f32).to_ne_bytes());
                            }
                        }
                    }
                }
            }
            f.develop = Develop { black: [0.0; 4], scale: [1.0 / 400.0; 4], ..Develop::default() };
            Ok(())
        }
    }

    fn test_plugin() -> Loaded {
        // SAFETY: the table is leaked, so it lives for the rest of the process.
        loaded_from(Api::from_table(unsafe { &*iris_plugin::glue::table::<Test>() }), Path::new("test"))
    }

    /// The same plugin as a library built for interface 2 presents it.
    fn test_plugin_v2() -> Loaded {
        // SAFETY: the table is leaked, so it lives for the rest of the process.
        loaded_from(Api::from_table_v2(unsafe { &*iris_plugin::glue::table_v2::<Test>() }), Path::new("test"))
    }

    fn rgb(px: &[f32], w: u32, x: usize, y: usize) -> [f32; 3] {
        let o = (y * w as usize + x) * 4;
        assert_eq!(px[o + 3], 1.0);
        [px[o], px[o + 1], px[o + 2]]
    }

    /// The whole path through the C interface: what the clip says of itself, mosaics developed
    /// here (plain, float, through a table, cropped, mirrored), RGB frames, errors.
    #[test]
    fn a_clip_read_through_the_interface_gives_its_pixels() {
        let p = test_plugin();
        let want = [200.0 / 400.0, 300.0 / 400.0, 100.0 / 400.0];
        for ext in ["t16", "tcode", "tf32"] {
            let c = open_with(&p, Path::new(&format!("clip.{ext}"))).unwrap().unwrap();
            assert_eq!((c.frames, c.fps, c.width, c.height), (3, 25.0, 4, 2));
            assert_eq!(c.colorspace, "lin_ap1_scene");
            assert_eq!(c.timecode.as_deref(), Some("01:00:00:00"));
            assert_eq!((c.plugin.as_str(), c.plugin_version.as_str(), c.format.as_str()), ("test", "1", format!("test {ext}").as_str()));
            assert_eq!(c.meta, vec![("lens".to_string(), "50 mm".to_string())]);
            let (w, h, px) = c.frame(2).unwrap();
            assert_eq!((w, h, px.len()), (4, 2, 4 * 2 * 4));
            for (x, y) in [(0, 0), (3, 1), (1, 1)] {
                let v = rgb(&px, w, x, y);
                for k in 0..3 {
                    assert!((v[k] - want[k]).abs() < 1e-3, "{ext} ({x},{y}) {v:?}");
                }
            }
            let e = format!("{:#}", c.frame(3).err().unwrap());
            assert!(e.contains("frame three is damaged") && e.contains("frame 3"), "{e}");
            assert!(c.frame(4).is_err());
            assert!(c.frame(0).is_err());
        }
        let c = open_with(&p, Path::new("clip.trgb")).unwrap().unwrap();
        assert_eq!(c.max_reads(), 2);
        let (w, h, px) = c.frame(1).unwrap();
        assert_eq!((w, h), (W, H));
        assert_eq!(rgb(&px, w, 5, 3), [0.25, 0.5, 0.75]);
        let e = format!("{:#}", open_with(&p, Path::new("clip.tbad")).err().unwrap());
        assert!(e.contains("broken file"), "{e}");
        assert!(open_with(&p, Path::new("clip.tnone")).unwrap().is_none());
        // a space that is not linear is refused by name, and the clip closed
        let e = format!("{:#}", open_with(&p, Path::new("clip.tlog")).err().unwrap());
        assert!(e.contains("some_log_curve"), "{e}");
    }

    /// Pixels that are not square: the side that is too long shrinks (12288 x 8040 at 1.5 gives
    /// 12288 x 5360, as the cameras' own software reads it), the other stays.
    #[test]
    fn pixels_that_are_not_square_shrink_the_long_side() {
        assert_eq!(square_pixels(12288, 8040, 1.5), (12288, 5360));
        assert_eq!(square_pixels(4000, 3000, 2.0), (4000, 1500));
        assert_eq!(square_pixels(4000, 3000, 0.5), (2000, 3000));
        assert_eq!(square_pixels(4000, 3000, 1.0), (4000, 3000));
        assert_eq!(square_pixels(4000, 3000, 1.0005), (4000, 3000));
        assert_eq!(square_pixels(4, 1, 3.0), (4, 1));
    }

    /// Reduced sizes: a mosaic with none of its own is reduced here from its samples; a clip
    /// that reads them itself is asked for them (sites developed here, or RGB); and the picture
    /// has the engine's size for that level.
    #[test]
    fn reduced_sizes_come_from_the_plugin_or_from_the_mosaic() {
        let p = test_plugin();
        let near = |v: [f32; 3], want: [f32; 3], what: &str| {
            for k in 0..3 {
                assert!((v[k] - want[k]).abs() < 1e-3, "{what}: {v:?} for {want:?}");
            }
        };
        let full = [200.0 / 400.0, 300.0 / 400.0, 100.0 / 400.0];
        // the picture is 4 x 2: 2 x 1 at level 1, 1 x 1 at level 2
        for ext in ["t16", "tcode", "tf32"] {
            let c = open_with(&p, Path::new(&format!("clip.{ext}"))).unwrap().unwrap();
            assert_eq!(c.plugin_levels(), 0);
            let (w, h, px) = c.frame_level(1, 1, (2, 1)).unwrap();
            assert_eq!((w, h, px.len()), (2, 1, 8), "{ext}");
            near(rgb(&px, w, 0, 0), full, ext);
            near(rgb(&px, w, 1, 0), full, ext);
            let (w, h, px) = c.frame_level(1, 2, (1, 1)).unwrap();
            assert_eq!((w, h), (1, 1), "{ext}");
            near(rgb(&px, w, 0, 0), full, ext);
        }
        // sites from the plugin: its values (twice, then three times the full frame's)
        let c = open_with(&p, Path::new("clip.tsites")).unwrap().unwrap();
        assert_eq!(c.plugin_levels(), 2);
        let (w, h, px) = c.frame_level(1, 1, (2, 1)).unwrap();
        assert_eq!((w, h), (2, 1));
        near(rgb(&px, w, 1, 0), full.map(|v| v * 2.0), "sites, level 1");
        let (w, h, px) = c.frame_level(1, 2, (1, 1)).unwrap();
        assert_eq!((w, h), (1, 1));
        near(rgb(&px, w, 0, 0), full.map(|v| v * 3.0), "sites, level 2");
        // a level beyond the plugin's: its smallest size, which the caller reduces
        let (w, h, px) = c.frame_level(1, 3, (1, 1)).unwrap();
        assert_eq!((w, h), (2, 1));
        near(rgb(&px, w, 0, 0), full.map(|v| v * 3.0), "sites, level 3");
        near(rgb(&c.frame(1).unwrap().2, 4, 0, 0), full, "sites, full");
        // RGB reduced by the plugin, for an RGB clip (6 x 4: 3 x 2) and for a mosaic (the picture)
        let c = open_with(&p, Path::new("clip.trgb2")).unwrap().unwrap();
        let (w, h, px) = c.frame_level(1, 1, (3, 2)).unwrap();
        assert_eq!((w, h), (3, 2));
        assert_eq!(rgb(&px, w, 2, 1), [0.5, 1.0, 1.5]);
        let (w, h, _) = c.frame_level(1, 2, (2, 1)).unwrap();
        assert_eq!((w, h), (3, 2), "one reduced size only: the caller reduces it");
        let c = open_with(&p, Path::new("clip.tmrgb")).unwrap().unwrap();
        let (w, h, px) = c.frame_level(1, 1, (2, 1)).unwrap();
        assert_eq!((w, h), (2, 1));
        assert_eq!(rgb(&px, w, 1, 0), [0.5, 1.0, 1.5]);
        // an RGB clip with no reduced size gives its full frame
        let c = open_with(&p, Path::new("clip.trgb")).unwrap().unwrap();
        assert_eq!(c.frame_level(1, 1, (3, 2)).unwrap().0, W);
    }

    /// A library built for interface 2 gives the same clips and frames; it has no reduced sizes
    /// of its own, whatever its clips would declare.
    #[test]
    fn a_library_of_interface_2_reads_the_same() {
        let (p3, p2) = (test_plugin(), test_plugin_v2());
        assert_eq!((p3.interface, p2.interface), (3, 2));
        for ext in ["t16", "tcode", "tf32", "trgb", "tsites"] {
            let name = format!("clip.{ext}");
            let (a, b) = (open_with(&p3, Path::new(&name)).unwrap().unwrap(), open_with(&p2, Path::new(&name)).unwrap().unwrap());
            assert_eq!((a.width, a.height, a.frames, &a.format, &a.meta), (b.width, b.height, b.frames, &b.format, &b.meta));
            assert_eq!(a.frame(1).unwrap(), b.frame(1).unwrap(), "{ext}");
            assert_eq!(b.plugin_levels(), 0);
        }
        // reduced here from the mosaic, not by the plugin
        let b = open_with(&p2, Path::new("clip.tsites")).unwrap().unwrap();
        let (w, h, px) = b.frame_level(1, 1, (2, 1)).unwrap();
        assert_eq!((w, h), (2, 1));
        assert!((rgb(&px, w, 0, 0)[0] - 0.5).abs() < 1e-3);
        assert!(open_with(&p2, Path::new("clip.tbad")).is_err());
        assert!(open_with(&p2, Path::new("clip.tnone")).unwrap().is_none());
    }

    /// Reads from many threads at once all give the frame (the clip allows two at a time).
    #[test]
    fn frames_read_from_several_threads_are_the_same() {
        let p = test_plugin();
        let c = open_with(&p, Path::new("clip.t16")).unwrap().unwrap();
        let first = c.frame(1).unwrap();
        std::thread::scope(|s| {
            for _ in 0..8 {
                s.spawn(|| {
                    for f in [1, 2, 1, 2] {
                        assert_eq!(c.frame(f).unwrap(), first);
                    }
                });
            }
        });
        assert_eq!(*c.gate.busy.lock().unwrap(), 0);
    }

    /// The matrices to ACEScg: the published Rec.709 one, white kept white, and the identity
    /// for ACEScg itself and for a clip that declares nothing.
    #[test]
    fn linear_spaces_convert_to_acescg() {
        let m = to_acescg("lin_rec709_scene").unwrap();
        let want = [[0.6131, 0.3395, 0.0474], [0.0702, 0.9164, 0.0134], [0.0206, 0.1096, 0.8698]];
        for r in 0..3 {
            for c in 0..3 {
                assert!((m[r][c] - want[r][c]).abs() < 1e-3, "{m:?}");
            }
        }
        for name in ["lin_ap0_scene", "lin_ap1_scene", "lin_rec709_scene", "lin_p3d65_scene", "lin_rec2020_scene", "lin_awg4_scene", "ACEScg", ""] {
            let m = to_acescg(name).unwrap_or_else(|| panic!("{name}"));
            for row in m {
                assert!((row.iter().sum::<f32>() - 1.0).abs() < 1e-4, "{name}: {m:?}");
            }
        }
        assert_eq!(to_acescg("lin_ap1_scene"), Some(IDENTITY));
        assert_eq!(to_acescg(""), Some(IDENTITY));
        // ACES2065-1 → ACEScg, the published matrix
        let m = to_acescg("lin_ap0_scene").unwrap();
        assert!(
            (m[0][0] - 1.45144).abs() < 1e-4
                && (m[0][1] + 0.23651).abs() < 1e-4
                && (m[1][1] - 1.17623).abs() < 1e-4
                && (m[2][2] - 0.99772).abs() < 1e-4,
            "{m:?}"
        );
        assert!(to_acescg("srgb_rec709_scene").is_none());
        assert!(to_acescg("anything else").is_none());
    }

    /// The encoded spaces a clip may declare: the viewer's names for the spaces the Read decodes.
    #[test]
    fn the_encoded_spaces_are_the_reads() {
        for (name, space) in [
            ("srgb_rec709_scene", InputSpace::Srgb),
            ("sRGB - Texture", InputSpace::Srgb),
            ("g24_rec709_display", InputSpace::Rec709Video),
            ("ARRI LogC4 AWG4", InputSpace::ArriLogC4),
            ("ARRI LogC3 (EI800) AWG3", InputSpace::ArriLogC3),
            ("S-Log3 S-Gamut3.Cine", InputSpace::SonySLog3Cine),
            ("slog3_sgamut3cine", InputSpace::SonySLog3Cine),
            ("S-Log3 S-Gamut3", InputSpace::SonySLog3),
        ] {
            assert_eq!(encoded_space(name), Some(space), "{name}");
        }
        // linear spaces are not encoded ones, and curves the engine does not have stay unknown
        for name in ["lin_ap1_scene", "", "RED Log3G10 REDWideGamutRGB", "Panasonic V-Log V-Gamut", "rec2100_pq", "acescct", "g22_rec709_scene", "raw"] {
            assert_eq!(encoded_space(name), None, "{name}");
        }
        // the table is the formula, half by half
        let t = decode_table(InputSpace::ArriLogC4);
        for v in [0.0f32, 0.278396, 0.5, 1.0, -0.01] {
            let h = half::f16::from_f32(v);
            assert_eq!(t[h.to_bits() as usize], crate::image_io::logc4_to_linear(h.to_f32()));
        }
    }

    /// An RGB clip in an encoded space is decoded, then converted: grey stays grey at the linear
    /// value of its code. A mosaic declared in such a space is refused.
    #[test]
    fn an_rgb_clip_in_an_encoded_space_is_decoded() {
        struct Coded;
        impl Plugin for Coded {
            const NAME: &'static str = "coded";
            const VERSION: &'static str = "1";
            const EXTENSIONS: &'static str = "csrgb,clogc4,cslog3,cmosaic";
            fn open(path: &Path) -> Result<Option<(ClipInfo, Box<dyn PClip>)>> {
                let ext = path.extension().unwrap().to_str().unwrap().to_string();
                let full = Rect { x: 0, y: 0, w: 2, h: 2 };
                let output = match ext.as_str() {
                    "cmosaic" => Output::Mosaic { samples: Samples::U16, width: 2, height: 2, cfa: [0, 1, 1, 2], active: full, crop: full },
                    _ => Output::RgbF16 { width: 2, height: 1 },
                };
                let mut info = ClipInfo::new(1, 24.0, output);
                info.colorspace = match ext.as_str() {
                    "csrgb" => "srgb_rec709_scene",
                    "cslog3" => "S-Log3 S-Gamut3.Cine",
                    _ => "ARRI LogC4 AWG4",
                }
                .into();
                // the code of 18 % grey in each space (the makers' published values; sRGB: 0.5 is 0.21404)
                let grey = match ext.as_str() {
                    "csrgb" => 0.5,
                    "cslog3" => 420.0 / 1023.0,
                    _ => 0.278396,
                };
                Ok(Some((info, Box::new(CodedClip(grey)))))
            }
        }
        struct CodedClip(f32);
        impl PClip for CodedClip {
            fn read(&self, _: usize, f: &mut PFrame<'_>) -> Result<()> {
                let Pixels::RgbF16 { data, .. } = &mut f.pixels else { anyhow::bail!("rgb") };
                // a grey pixel, then black
                for (i, v) in [self.0, self.0, self.0, 0.0, 0.0, 0.0].into_iter().enumerate() {
                    data[i * 2..i * 2 + 2].copy_from_slice(&half::f16::from_f32(v).to_ne_bytes());
                }
                Ok(())
            }
        }
        // SAFETY: the table is leaked, so it lives for the rest of the process.
        let p = loaded_from(Api::from_table(unsafe { &*iris_plugin::glue::table::<Coded>() }), Path::new("coded"));
        for (file, linear) in [("a.csrgb", 0.21404f32), ("a.clogc4", 0.18), ("a.cslog3", 0.18)] {
            let (_, _, px) = open_with(&p, Path::new(file)).unwrap().unwrap().frame(1).unwrap();
            for k in 0..3 {
                assert!((px[k] - linear).abs() < 5e-4, "{file}: {px:?}");
            }
            assert_eq!(px[3], 1.0);
        }
        // sRGB black is black; the log curves put code 0 below black
        let (_, _, px) = open_with(&p, Path::new("a.csrgb")).unwrap().unwrap().frame(1).unwrap();
        assert_eq!(&px[4..7], [0.0, 0.0, 0.0]);
        let e = format!("{:#}", open_with(&p, Path::new("a.cmosaic")).err().unwrap());
        assert!(e.contains("ARRI LogC4 AWG4") && e.contains("does not convert"), "{e}");
    }

    /// An RGB clip in another linear space comes out in ACEScg.
    #[test]
    fn an_rgb_clip_is_converted_from_its_space() {
        struct Grey;
        impl Plugin for Grey {
            const NAME: &'static str = "grey";
            const VERSION: &'static str = "1";
            const EXTENSIONS: &'static str = "grey";
            fn open(_: &Path) -> Result<Option<(ClipInfo, Box<dyn PClip>)>> {
                let mut info = ClipInfo::new(1, 24.0, Output::RgbF16 { width: 2, height: 1 });
                info.colorspace = "lin_rec709_scene".into();
                Ok(Some((info, Box::new(GreyClip))))
            }
        }
        struct GreyClip;
        impl PClip for GreyClip {
            fn read(&self, _: usize, f: &mut PFrame<'_>) -> Result<()> {
                let Pixels::RgbF16 { data, .. } = &mut f.pixels else { anyhow::bail!("rgb") };
                // a grey pixel, then a pure red one
                for (i, v) in [0.5f32, 0.5, 0.5, 1.0, 0.0, 0.0].into_iter().enumerate() {
                    data[i * 2..i * 2 + 2].copy_from_slice(&half::f16::from_f32(v).to_ne_bytes());
                }
                Ok(())
            }
        }
        // SAFETY: the table is leaked, so it lives for the rest of the process.
        // SAFETY: the table is leaked, so it lives for the rest of the process.
        let p = loaded_from(Api::from_table(unsafe { &*iris_plugin::glue::table::<Grey>() }), Path::new("grey"));
        let (_, _, px) = open_with(&p, Path::new("a.grey")).unwrap().unwrap().frame(1).unwrap();
        for k in 0..3 {
            assert!((px[k] - 0.5).abs() < 1e-4, "{px:?}");
        }
        let m = to_acescg("lin_rec709_scene").unwrap();
        for k in 0..3 {
            assert!((px[4 + k] - m[k][0]).abs() < 1e-5, "{px:?}");
        }
    }
}
