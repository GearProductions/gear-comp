//! Format plugins for Gear View and the other Gear applications.
//!
//! A plugin is a dynamic library (`.dll`, `.so`, `.dylib`) that opens clips the application does
//! not read itself. Gear View loads the libraries in the `plugins` folder beside its executable
//! and those named in `GEAR_VIEW_PLUGINS`, and offers them every file whose extension they list,
//! before its own movie decoders. `docs/PLUGINS.md` is the guide. Below, "the viewer" is whichever
//! application loaded the plugin (the host).
//!
//! The boundary is a C ABI ([`abi`]), so a plugin can be written in any language. For a Rust
//! plugin, implement [`Plugin`] and [`Clip`] and call [`export_plugin!`]: this crate writes the
//! C side, catches panics and reports errors.
//!
//! A clip gives the viewer one of two things per frame:
//! - a **camera mosaic** (16-bit or float samples behind a 2x2 colour filter, or 16-bit codes
//!   read through a table) with levels, white balance and a matrix: the viewer develops it
//!   (demosaic, colour, half float) on every core with the pass it uses for camera raw stills;
//! - **RGB half float** pixels the plugin developed itself, written straight into the viewer's
//!   frame buffer.
//!
//! Either way the plugin writes into memory the viewer owns and recycles: no copies.
//!
//! A clip can also give its frames at reduced sizes (half, a quarter...) when its decoder gets
//! there without decoding the whole frame ([`Levels`]): a compositor's proxies and a browser's
//! thumbnails ask for those.
//!
//! An application that loads plugins uses the `host` module (feature `host`): it finds the entry point of
//! either interface version and calls the plugin's functions.

use std::path::Path;

/// The C ABI. Everything here is `#[repr(C)]` and stable within a [`abi::VERSION`].
pub mod abi {
    use std::ffi::c_void;

    /// Bumped on any incompatible change. A host loads the versions it knows ([`v2`] too).
    /// 2: [`ClipInfo::demosaic`] and [`ClipInfo::below_black`].
    /// 3: reduced sizes ([`ClipInfo::levels`], [`ClipInfo::reduced`], the `level` of
    /// [`Plugin::read`]) and an entry point that is not named after one application.
    pub const VERSION: u32 = 3;
    /// The symbol a plugin exports, of type [`Entry`].
    pub const ENTRY: &[u8] = b"gear_format_plugin_v3\0";
    /// Returns the plugin's table, which lives as long as the library is loaded.
    pub type Entry = unsafe extern "C" fn() -> *const Plugin;

    /// UTF-8 text, not NUL-terminated.
    #[repr(C)]
    #[derive(Clone, Copy)]
    pub struct Str {
        pub ptr: *const u8,
        pub len: usize,
    }

    impl Str {
        pub fn new(s: &str) -> Self {
            Str {
                ptr: s.as_ptr(),
                len: s.len(),
            }
        }
        /// # Safety
        /// `ptr` must point to `len` readable bytes for `'a` (or `len` be 0).
        pub unsafe fn as_str<'a>(self) -> &'a str {
            if self.len == 0 || self.ptr.is_null() {
                return "";
            }
            // SAFETY: the caller's guarantee.
            let b = unsafe { std::slice::from_raw_parts(self.ptr, self.len) };
            std::str::from_utf8(b).unwrap_or("")
        }
    }

    #[repr(C)]
    pub struct Plugin {
        /// [`VERSION`].
        pub abi: u32,
        pub name: Str,
        pub version: Str,
        /// Extensions the plugin may open, lowercase without the dot, comma separated
        /// ("mxf,abc").
        pub extensions: Str,
        /// Opens `path`, filling `info`. Returns the clip; or null, with an error sent to `host`
        /// when the file is the plugin's but cannot be read, without one when it is not the
        /// plugin's (another reader is tried).
        pub open: unsafe extern "C" fn(path: Str, info: *mut ClipInfo, host: *const Host) -> *mut c_void,
        /// Reads frame `index` (0-based) into `out`, at full size (`level` 0) or at a reduced
        /// size the clip declared (`level` 1 to [`ClipInfo::levels`]: [`shape`] says what the
        /// buffer holds). Called from several threads at once on the same clip. Returns 0, or
        /// anything else after sending the error to `host`.
        pub read: unsafe extern "C" fn(clip: *mut c_void, index: u64, level: u32, out: *mut FrameOut, host: *const Host) -> i32,
        /// Frees the clip. No read is running or will run.
        pub close: unsafe extern "C" fn(clip: *mut c_void),
    }

    // SAFETY: a plugin's table is immutable and its strings static for the library's life.
    unsafe impl Sync for Plugin {}
    unsafe impl Send for Plugin {}

    /// The viewer's side of one call: `text(ctx, what, key, value)` receives an error, the
    /// clip's or the frame's metadata, and the clip's descriptive strings ([`text`]).
    #[repr(C)]
    pub struct Host {
        pub ctx: *mut c_void,
        pub text: unsafe extern "C" fn(ctx: *mut c_void, what: u32, key: Str, value: Str),
    }

    /// What a [`Host::text`] call carries.
    pub mod text {
        /// An error message (`value`).
        pub const ERROR: u32 = 0;
        /// A metadata line (`key`: `value`) shown in the info panel.
        pub const META: u32 = 1;
        /// The clip's format, one line ("Camera raw 4096x2160").
        pub const FORMAT: u32 = 2;
        /// The clip's start timecode ("01:02:03:04").
        pub const TIMECODE: u32 = 3;
        /// The colour space of the pixels the viewer gets, as Gear View names them
        /// (`lin_ap0_scene`, `lin_ap1_scene`, `lin_awg4_scene`, `lin_rec709_scene`...).
        pub const COLORSPACE: u32 = 4;
    }

    /// [`ClipInfo::output`].
    pub mod output {
        /// A camera mosaic the viewer develops ([`super::Develop`] per frame).
        pub const MOSAIC: u32 = 1;
        /// RGB half float, interleaved, rows `FrameOut::stride` bytes apart.
        pub const RGB_F16: u32 = 2;
        /// Only as [`super::ClipInfo::reduced`], for a mosaic clip: cells of four samples, the
        /// four 2x2 colour filter sites in [`super::ClipInfo::cfa`] order, of the clip's
        /// [`super::sample`] type, rows packed. At level L a cell stands for the 2^L x 2^L
        /// mosaic samples from (x 2^L, y 2^L): each of its samples is the mean (or the decoder's
        /// low-pass) of that site's samples there. The viewer develops a cell without a demosaic:
        /// (sample - black) x scale per site, the sites of a plane averaged, then as a mosaic
        /// ([`super::Develop`]). The picture is the cells that cover [`super::ClipInfo::crop`].
        pub const SITES: u32 = 3;
    }

    /// [`ClipInfo::sample`] (mosaics).
    pub mod sample {
        /// Unsigned 16-bit values.
        pub const U16: u32 = 1;
        /// 32-bit floats.
        pub const F32: u32 = 2;
        /// 16-bit codes whose values are [`super::ClipInfo::lut`]`[code]`.
        pub const CODED: u32 = 3;
    }

    #[repr(C)]
    #[derive(Clone, Copy, Default, Debug, PartialEq, Eq)]
    pub struct Rect {
        pub x: u32,
        pub y: u32,
        pub w: u32,
        pub h: u32,
    }

    /// What a clip is. The viewer fills the defaults before `open`.
    #[repr(C)]
    pub struct ClipInfo {
        pub frames: u64,
        pub fps: f64,
        pub pixel_aspect: f32,
        /// EXIF orientation (1 = as stored ... 8), applied by the viewer after development.
        pub orientation: u32,
        /// Frames worth reading at once on a local disk (0: the viewer's default). A frame that
        /// decodes on every core needs few; one serial step per frame wants more.
        pub reads_in_flight: u32,
        /// Upper bound on reads at once (0: no limit beyond the viewer's).
        pub max_parallel_reads: u32,
        /// [`output`].
        pub output: u32,
        /// [`sample`], for a mosaic.
        pub sample: u32,
        /// Mosaic: samples per row and rows. RGB: the picture's size.
        pub stored_width: u32,
        pub stored_height: u32,
        /// Mosaic: the colour plane (0 red, 1 green, 2 blue) of the 2x2 sites, row by row from
        /// the mosaic's top-left sample.
        pub cfa: [u8; 4],
        /// Mosaic: the samples holding picture (the demosaic reads nothing outside).
        pub active: Rect,
        /// Mosaic: the pixels to show (inside `active`).
        pub crop: Rect,
        /// [`sample::CODED`]: the value of each code, `lut_len` entries (codes beyond read the
        /// last). The viewer copies it during `open`.
        pub lut: *const f32,
        pub lut_len: u32,
        /// Mosaic: the plugin's own demosaic instead of the viewer's (Malvar-He-Cutler), as linear
        /// 5x5 filters: `demosaic_len` = 300 weights, per 2x2 site in [`ClipInfo::cfa`] order, per
        /// output plane (R, G, B), 25 taps row-major over the 5x5 samples centred on the site, applied
        /// to the developed samples ((sample - black) x scale). Null: the viewer's. Copied during
        /// `open`.
        pub demosaic: *const f32,
        pub demosaic_len: u32,
        /// Mosaic: factor on values below zero after the demosaic and the highlight blend, before
        /// the matrix (1 keeps them as they are).
        pub below_black: f32,
        /// Reduced sizes the plugin decodes without decoding the full frame: 0 none, n: levels 1
        /// to n, level L being 1 / 2^L of the size in each direction (rounded up). Declare only
        /// what is cheaper than the full frame: the viewer reduces a full frame itself.
        pub levels: u32,
        /// What a reduced level gives: [`output::RGB_F16`] (developed by the plugin, in the
        /// clip's colour space: for a mosaic clip the picture, [`ClipInfo::crop`], reduced) or,
        /// for a mosaic clip, [`output::SITES`].
        pub reduced: u32,
    }

    impl ClipInfo {
        /// What a host puts in before `open`: one frame rate, square pixels, upright, an RGGB
        /// filter, nothing else.
        pub fn defaults() -> Self {
            ClipInfo {
                frames: 0,
                fps: 24.0,
                pixel_aspect: 1.0,
                orientation: 1,
                reads_in_flight: 0,
                max_parallel_reads: 0,
                output: 0,
                sample: 0,
                stored_width: 0,
                stored_height: 0,
                cfa: [0, 1, 1, 2],
                active: Rect::default(),
                crop: Rect::default(),
                lut: std::ptr::null(),
                lut_len: 0,
                demosaic: std::ptr::null(),
                demosaic_len: 0,
                below_black: 1.0,
                levels: 0,
                reduced: 0,
            }
        }

        /// Mosaic: the samples holding picture (the whole mosaic when the plugin gave none).
        pub fn active_area(&self) -> Rect {
            if self.active.w == 0 || self.active.h == 0 {
                Rect {
                    x: 0,
                    y: 0,
                    w: self.stored_width,
                    h: self.stored_height,
                }
            } else {
                self.active
            }
        }

        /// Mosaic: the pixels to show ([`ClipInfo::active_area`] when the plugin gave none).
        pub fn picture(&self) -> Rect {
            if self.crop.w == 0 || self.crop.h == 0 {
                self.active_area()
            } else {
                self.crop
            }
        }
    }

    /// `n` reduced `level` times: n / 2^level, rounded up, at least 1.
    pub fn level_size(n: u32, level: u32) -> u32 {
        if level >= 32 {
            return 1;
        }
        (((n as u64) + (1u64 << level) - 1) >> level).max(1) as u32
    }

    /// What a frame's buffer holds at a level: `width` x `height` units, a unit being a sample
    /// ([`output::MOSAIC`]), a cell of four samples ([`output::SITES`]) or a pixel of three
    /// halves ([`output::RGB_F16`], rows `FrameOut::stride` bytes apart).
    #[derive(Clone, Copy, Debug, PartialEq, Eq)]
    pub struct Shape {
        pub output: u32,
        pub width: u32,
        pub height: u32,
    }

    /// The buffer of a frame of this clip at `level` (`None`: the clip has no such level, or
    /// declared something this interface does not have).
    pub fn shape(info: &ClipInfo, level: u32) -> Option<Shape> {
        let (w, h) = (info.stored_width, info.stored_height);
        if level == 0 {
            return matches!(info.output, output::MOSAIC | output::RGB_F16).then_some(Shape {
                output: info.output,
                width: w,
                height: h,
            });
        }
        if level > info.levels || level >= 32 {
            return None;
        }
        match (info.output, info.reduced) {
            (output::MOSAIC, output::SITES) => Some(Shape {
                output: output::SITES,
                width: level_size(w, level),
                height: level_size(h, level),
            }),
            (output::MOSAIC, output::RGB_F16) => {
                let p = info.picture();
                Some(Shape {
                    output: output::RGB_F16,
                    width: level_size(p.w, level),
                    height: level_size(p.h, level),
                })
            }
            (output::RGB_F16, output::RGB_F16) => Some(Shape {
                output: output::RGB_F16,
                width: level_size(w, level),
                height: level_size(h, level),
            }),
            _ => None,
        }
    }

    /// How the viewer develops a mosaic frame: value = (sample - `black`) x `scale` per 2x2
    /// site (same order as [`ClipInfo::cfa`]); `sat` is where each plane (R, G, B) clips after
    /// that (highlights near green's clip are blended to neutral); `matrix` takes the planes to
    /// the clip's colour space.
    #[repr(C)]
    #[derive(Clone, Copy, Debug)]
    pub struct Develop {
        pub black: [f32; 4],
        pub scale: [f32; 4],
        pub sat: [f32; 3],
        pub matrix: [[f32; 3]; 3],
    }

    impl Default for Develop {
        fn default() -> Self {
            Develop {
                black: [0.0; 4],
                scale: [1.0; 4],
                sat: [f32::INFINITY; 3],
                matrix: [[1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]],
            }
        }
    }

    /// One frame: the viewer's buffer, and what the plugin says about it.
    #[repr(C)]
    pub struct FrameOut {
        /// Mosaic: `stored_width x stored_height` samples, rows packed. RGB: `stored_height`
        /// rows of `stored_width x 3` halves, `stride` bytes apart. Contents unspecified:
        /// the plugin writes every sample.
        pub buf: *mut u8,
        pub len: usize,
        pub stride: usize,
        /// Filled by the plugin for a mosaic (the viewer puts [`Develop::default`] in first).
        pub develop: Develop,
        /// Statistics for the info panel: bytes read from the file, time spent reading.
        pub file_bytes: u64,
        pub read_ms: f32,
    }

    /// Interface version 2, which hosts still load: the same structures, without the reduced
    /// sizes. A version 2 plugin fills the first fields of a [`ClipInfo`] (the two versions lay
    /// them out alike) and reads full frames only.
    pub mod v2 {
        use super::{FrameOut, Host, Rect, Str};
        use std::ffi::c_void;

        pub const VERSION: u32 = 2;
        pub const ENTRY: &[u8] = b"gear_view_plugin_v2\0";
        pub type Entry = unsafe extern "C" fn() -> *const Plugin;

        #[repr(C)]
        pub struct Plugin {
            pub abi: u32,
            pub name: Str,
            pub version: Str,
            pub extensions: Str,
            pub open: unsafe extern "C" fn(path: Str, info: *mut ClipInfo, host: *const Host) -> *mut c_void,
            pub read: unsafe extern "C" fn(clip: *mut c_void, index: u64, out: *mut FrameOut, host: *const Host) -> i32,
            pub close: unsafe extern "C" fn(clip: *mut c_void),
        }

        // SAFETY: a plugin's table is immutable and its strings static for the library's life.
        unsafe impl Sync for Plugin {}
        unsafe impl Send for Plugin {}

        /// [`super::ClipInfo`] up to `below_black`.
        #[repr(C)]
        pub struct ClipInfo {
            pub frames: u64,
            pub fps: f64,
            pub pixel_aspect: f32,
            pub orientation: u32,
            pub reads_in_flight: u32,
            pub max_parallel_reads: u32,
            pub output: u32,
            pub sample: u32,
            pub stored_width: u32,
            pub stored_height: u32,
            pub cfa: [u8; 4],
            pub active: Rect,
            pub crop: Rect,
            pub lut: *const f32,
            pub lut_len: u32,
            pub demosaic: *const f32,
            pub demosaic_len: u32,
            pub below_black: f32,
        }
    }

    // a version 2 structure is the beginning of a version 3 one
    const _: () = {
        assert!(std::mem::offset_of!(ClipInfo, below_black) == std::mem::offset_of!(v2::ClipInfo, below_black));
        assert!(std::mem::offset_of!(ClipInfo, levels) >= std::mem::offset_of!(v2::ClipInfo, below_black) + 4);
        assert!(std::mem::size_of::<ClipInfo>() >= std::mem::size_of::<v2::ClipInfo>());
    };
}

pub use abi::{Develop, Rect, level_size};

/// How a clip's samples are stored (mosaics).
#[derive(Clone, Debug)]
pub enum Samples {
    U16,
    F32,
    /// 16-bit codes, value = `table[code]`.
    Coded(Vec<f32>),
}

/// What a clip gives per frame.
#[derive(Clone, Debug)]
pub enum Output {
    /// A camera mosaic, `width x height` samples (rows packed), developed by the viewer.
    Mosaic {
        samples: Samples,
        width: u32,
        height: u32,
        /// Colour plane (0 R, 1 G, 2 B) of the 2x2 sites from the top-left sample.
        cfa: [u8; 4],
        active: Rect,
        crop: Rect,
    },
    /// RGB half float pixels, `width x height`.
    RgbF16 { width: u32, height: u32 },
}

/// What a clip gives at its reduced sizes.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Reduced {
    /// RGB half float developed by the plugin, in the clip's colour space. For a mosaic clip:
    /// the picture (`crop`) reduced.
    RgbF16,
    /// Mosaic clips: cells of four samples, the 2x2 colour filter sites in `cfa` order, of the
    /// clip's sample type; the viewer develops them without a demosaic
    /// ([`abi::output::SITES`]).
    Sites,
}

/// The reduced sizes a clip decodes without decoding its full frame: levels 1 to `count`, level
/// L being 1 / 2^L of the size in each direction ([`level_size`]).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Levels {
    pub count: u32,
    pub output: Reduced,
}

/// What a plugin says about a clip it opened.
#[derive(Clone, Debug)]
pub struct ClipInfo {
    pub frames: usize,
    pub fps: f64,
    pub output: Output,
    /// One line ("Camera raw 4096x2160, 12-bit").
    pub format: String,
    /// Colour space of the pixels the viewer gets (see [`abi::text::COLORSPACE`]).
    pub colorspace: String,
    pub timecode: Option<String>,
    pub pixel_aspect: f32,
    /// EXIF orientation, 1 = as stored.
    pub orientation: u32,
    /// See [`abi::ClipInfo::reads_in_flight`] (0: default).
    pub reads_in_flight: usize,
    /// See [`abi::ClipInfo::max_parallel_reads`] (0: default).
    pub max_parallel_reads: usize,
    /// Lines for the info panel.
    pub meta: Vec<(String, String)>,
    /// Mosaics: the plugin's demosaic filters (see [`abi::ClipInfo::demosaic`]); `None`: the
    /// viewer's.
    pub demosaic: Option<Box<Demosaic>>,
    /// Mosaics: see [`abi::ClipInfo::below_black`] (1: keep negative values).
    pub below_black: f32,
    /// Reduced sizes the clip reads directly (`None`: full frames only). [`Clip::read`] then
    /// gets [`Frame::level`] up to `count`.
    pub levels: Option<Levels>,
}

/// Linear 5x5 demosaic filters: per 2x2 site (in [`Output::Mosaic`]'s `cfa` order), per output
/// plane (R, G, B), 25 taps row-major around the site.
pub type Demosaic = [[[f32; 25]; 3]; 4];

impl ClipInfo {
    pub fn new(frames: usize, fps: f64, output: Output) -> Self {
        ClipInfo {
            frames,
            fps,
            output,
            format: String::new(),
            colorspace: String::new(),
            timecode: None,
            pixel_aspect: 1.0,
            orientation: 1,
            reads_in_flight: 0,
            max_parallel_reads: 0,
            meta: Vec::new(),
            demosaic: None,
            below_black: 1.0,
            levels: None,
        }
    }
}

/// Where a frame goes (the viewer's memory).
pub enum Pixels<'a> {
    /// [`Samples::U16`] and [`Samples::Coded`] mosaics: `width x height` samples. At a reduced
    /// level of [`Reduced::Sites`]: `width x height` cells of four samples.
    U16(&'a mut [u16]),
    /// [`Samples::F32`] mosaics, as [`Pixels::U16`].
    F32(&'a mut [f32]),
    /// `height` rows of `width x 3` halves (as `u16` bits), `stride` bytes apart.
    RgbF16 { data: &'a mut [u8], stride: usize },
}

/// One frame being read.
pub struct Frame<'a> {
    /// 0: the full frame. 1 and up: a reduced size the clip declared ([`ClipInfo::levels`]).
    pub level: u32,
    /// What `pixels` holds: samples per row and rows (a mosaic), cells (sites) or pixels (RGB).
    pub width: u32,
    pub height: u32,
    pub pixels: Pixels<'a>,
    /// Mosaics: how to develop this frame.
    pub develop: Develop,
    /// Lines for the info panel that belong to this frame (they replace the clip's lines of
    /// the same name).
    pub meta: Vec<(String, String)>,
    pub file_bytes: u64,
    pub read_ms: f32,
}

/// An open clip. `read` runs on several threads at once.
pub trait Clip: Send + Sync {
    /// Reads frame `index` into `frame.pixels`. A clip that declared [`ClipInfo::levels`] looks
    /// at [`Frame::level`]; any other clip only ever gets level 0.
    fn read(&self, index: usize, frame: &mut Frame<'_>) -> anyhow::Result<()>;
}

/// A plugin: its name and the files it may open.
pub trait Plugin {
    const NAME: &'static str;
    const VERSION: &'static str;
    /// Lowercase extensions without the dot, comma separated.
    const EXTENSIONS: &'static str;
    /// Opens `path` if it is one of the plugin's (`Ok(None)` otherwise: another reader gets
    /// it).
    fn open(path: &Path) -> anyhow::Result<Option<(ClipInfo, Box<dyn Clip>)>>;
}

/// Exports `$t` (a [`Plugin`]) as the library's format plugin: the entry point of this
/// interface, and the one of interface 2 so that an application built before interface 3 still
/// loads the library (it gets full frames only).
#[macro_export]
macro_rules! export_plugin {
    ($t:ty) => {
        #[unsafe(no_mangle)]
        pub extern "C" fn gear_format_plugin_v3() -> *const $crate::abi::Plugin {
            $crate::glue::table::<$t>()
        }
        #[unsafe(no_mangle)]
        pub extern "C" fn gear_view_plugin_v2() -> *const $crate::abi::v2::Plugin {
            $crate::glue::table_v2::<$t>()
        }
    };
}

/// The C side of a Rust plugin ([`export_plugin!`]). Not for direct use.
#[doc(hidden)]
pub mod glue {
    use super::*;
    use abi::Str;
    use std::ffi::c_void;
    use std::panic::{AssertUnwindSafe, catch_unwind};

    struct Handle {
        clip: Box<dyn Clip>,
        /// What the viewer was told (its table and filters live in `_output` and `_demosaic`).
        info: abi::ClipInfo,
        /// Keeps the table [`abi::ClipInfo::lut`] points at.
        _output: Output,
        /// Keeps the filters [`abi::ClipInfo::demosaic`] points at while the viewer copies them.
        _demosaic: Option<Box<Demosaic>>,
    }

    /// The table of `T`, made once per plugin type.
    pub fn table<T: Plugin>() -> *const abi::Plugin {
        Box::leak(Box::new(abi::Plugin {
            abi: abi::VERSION,
            name: Str::new(T::NAME),
            version: Str::new(T::VERSION),
            extensions: Str::new(T::EXTENSIONS),
            open: open::<T>,
            read,
            close,
        }))
    }

    /// The same plugin as interface 2 sees it.
    pub fn table_v2<T: Plugin>() -> *const abi::v2::Plugin {
        Box::leak(Box::new(abi::v2::Plugin {
            abi: abi::v2::VERSION,
            name: Str::new(T::NAME),
            version: Str::new(T::VERSION),
            extensions: Str::new(T::EXTENSIONS),
            open: open_v2::<T>,
            read: read_v2,
            close,
        }))
    }

    unsafe fn send(host: *const abi::Host, what: u32, key: &str, value: &str) {
        // SAFETY: the viewer passes a valid host for the duration of the call.
        let h = unsafe { &*host };
        unsafe { (h.text)(h.ctx, what, Str::new(key), Str::new(value)) };
    }

    fn panic_text(p: Box<dyn std::any::Any + Send>) -> String {
        let s = p
            .downcast_ref::<&str>()
            .map(|s| s.to_string())
            .or_else(|| p.downcast_ref::<String>().cloned());
        format!("plugin panicked: {}", s.unwrap_or_default())
    }

    unsafe extern "C" fn open<T: Plugin>(path: Str, info: *mut abi::ClipInfo, host: *const abi::Host) -> *mut c_void {
        // SAFETY: the viewer's arguments, valid for the call.
        let Some(h) = (unsafe { open_clip::<T>(path, host) }) else {
            return std::ptr::null_mut();
        };
        // SAFETY: the viewer passes a valid ClipInfo of this interface.
        unsafe { info.write(abi::ClipInfo { ..h.info }) };
        Box::into_raw(h) as *mut c_void
    }

    unsafe extern "C" fn open_v2<T: Plugin>(path: Str, info: *mut abi::v2::ClipInfo, host: *const abi::Host) -> *mut c_void {
        // SAFETY: the viewer's arguments, valid for the call.
        let Some(h) = (unsafe { open_clip::<T>(path, host) }) else {
            return std::ptr::null_mut();
        };
        // SAFETY: an interface 2 structure is the beginning of ours (checked where they are
        // declared); only that much of the viewer's memory is written.
        unsafe {
            std::ptr::copy_nonoverlapping(
                &h.info as *const abi::ClipInfo as *const u8,
                info as *mut u8,
                std::mem::size_of::<abi::v2::ClipInfo>(),
            )
        };
        Box::into_raw(h) as *mut c_void
    }

    /// Opens the clip and sends its texts; `None`: not the plugin's file, or an error (sent).
    unsafe fn open_clip<T: Plugin>(path: Str, host: *const abi::Host) -> Option<Box<Handle>> {
        // SAFETY: the viewer passes valid text for the call.
        let p = unsafe { path.as_str() };
        let r = catch_unwind(|| T::open(Path::new(p)));
        let (ci, clip) = match r {
            Ok(Ok(Some(c))) => c,
            Ok(Ok(None)) => return None,
            Ok(Err(e)) => {
                unsafe { send(host, abi::text::ERROR, "", &format!("{e:#}")) };
                return None;
            }
            Err(p) => {
                unsafe { send(host, abi::text::ERROR, "", &panic_text(p)) };
                return None;
            }
        };
        let mut info = abi::ClipInfo::defaults();
        let i = &mut info;
        i.frames = ci.frames as u64;
        i.fps = ci.fps;
        i.pixel_aspect = ci.pixel_aspect;
        i.orientation = ci.orientation;
        i.reads_in_flight = ci.reads_in_flight as u32;
        i.max_parallel_reads = ci.max_parallel_reads as u32;
        i.below_black = ci.below_black;
        if let Some(d) = &ci.demosaic {
            i.demosaic = d.as_ptr() as *const f32;
            i.demosaic_len = 300;
        }
        match &ci.output {
            Output::Mosaic {
                samples,
                width,
                height,
                cfa,
                active,
                crop,
            } => {
                i.output = abi::output::MOSAIC;
                i.stored_width = *width;
                i.stored_height = *height;
                i.cfa = *cfa;
                i.active = *active;
                i.crop = *crop;
                match samples {
                    Samples::U16 => i.sample = abi::sample::U16,
                    Samples::F32 => i.sample = abi::sample::F32,
                    Samples::Coded(t) => {
                        i.sample = abi::sample::CODED;
                        // the table stays where it is while the clip is open (the handle owns it); the viewer copies it
                        i.lut = t.as_ptr();
                        i.lut_len = t.len() as u32;
                    }
                }
            }
            Output::RgbF16 { width, height } => {
                i.output = abi::output::RGB_F16;
                i.stored_width = *width;
                i.stored_height = *height;
            }
        }
        if let Some(l) = ci.levels {
            i.levels = l.count;
            i.reduced = match l.output {
                Reduced::RgbF16 => abi::output::RGB_F16,
                Reduced::Sites => abi::output::SITES,
            };
            if l.count > 0 && abi::shape(i, 1).is_none() {
                unsafe {
                    send(
                        host,
                        abi::text::ERROR,
                        "",
                        "the plugin declared reduced sizes its clip cannot have (sites are for mosaics)",
                    )
                };
                return None;
            }
        }
        unsafe {
            send(host, abi::text::FORMAT, "", &ci.format);
            send(host, abi::text::COLORSPACE, "", &ci.colorspace);
            if let Some(tc) = &ci.timecode {
                send(host, abi::text::TIMECODE, "", tc);
            }
            for (k, v) in &ci.meta {
                send(host, abi::text::META, k, v);
            }
        }
        Some(Box::new(Handle {
            clip,
            info,
            _output: ci.output,
            _demosaic: ci.demosaic,
        }))
    }

    unsafe extern "C" fn read_v2(clip: *mut c_void, index: u64, out: *mut abi::FrameOut, host: *const abi::Host) -> i32 {
        // SAFETY: the viewer's arguments, as for `read`.
        unsafe { read(clip, index, 0, out, host) }
    }

    unsafe extern "C" fn read(clip: *mut c_void, index: u64, level: u32, out: *mut abi::FrameOut, host: *const abi::Host) -> i32 {
        // SAFETY: `clip` came from `open` and is not closed while reads run; `out` is valid.
        let h = unsafe { &*(clip as *const Handle) };
        let o = unsafe { &mut *out };
        let Some(shape) = abi::shape(&h.info, level) else {
            unsafe { send(host, abi::text::ERROR, "", &format!("the clip has no reduced size {level}")) };
            return 1;
        };
        let (width, height) = (shape.width as usize, shape.height as usize);
        let pixels = match shape.output {
            abi::output::RGB_F16 => {
                if o.stride < width * 6 || o.len < o.stride * height {
                    unsafe { send(host, abi::text::ERROR, "", "frame buffer too small") };
                    return 1;
                }
                Pixels::RgbF16 {
                    // SAFETY: the viewer's buffer, `len` bytes, ours for the call.
                    data: unsafe { std::slice::from_raw_parts_mut(o.buf, o.len) },
                    stride: o.stride,
                }
            }
            // a mosaic's samples, or cells of four of them
            kind => {
                let n = width * height * if kind == abi::output::SITES { 4 } else { 1 };
                // SAFETY (both arms): the viewer's buffer holds at least `n` samples (checked), is
                // aligned for them (the interface asks it) and is ours for the call.
                match h.info.sample {
                    abi::sample::F32 if o.len >= n * 4 => Pixels::F32(unsafe { std::slice::from_raw_parts_mut(o.buf as *mut f32, n) }),
                    abi::sample::U16 | abi::sample::CODED if o.len >= n * 2 => {
                        Pixels::U16(unsafe { std::slice::from_raw_parts_mut(o.buf as *mut u16, n) })
                    }
                    _ => {
                        unsafe { send(host, abi::text::ERROR, "", "frame buffer too small") };
                        return 1;
                    }
                }
            }
        };
        let mut f = Frame {
            level,
            width: shape.width,
            height: shape.height,
            pixels,
            develop: o.develop,
            meta: Vec::new(),
            file_bytes: 0,
            read_ms: 0.0,
        };
        match catch_unwind(AssertUnwindSafe(|| h.clip.read(index as usize, &mut f))) {
            Ok(Ok(())) => {
                o.develop = f.develop;
                o.file_bytes = f.file_bytes;
                o.read_ms = f.read_ms;
                for (k, v) in &f.meta {
                    unsafe { send(host, abi::text::META, k, v) };
                }
                0
            }
            Ok(Err(e)) => {
                unsafe { send(host, abi::text::ERROR, "", &format!("{e:#}")) };
                1
            }
            Err(p) => {
                unsafe { send(host, abi::text::ERROR, "", &panic_text(p)) };
                1
            }
        }
    }

    unsafe extern "C" fn close(clip: *mut c_void) {
        if !clip.is_null() {
            // SAFETY: `clip` came from `open` and is closed once.
            drop(unsafe { Box::from_raw(clip as *mut Handle) });
        }
    }
}

/// The application's side: loading a plugin library and calling it, whichever interface version
/// it was built for. Shared by every Gear application that hosts format plugins.
#[cfg(feature = "host")]
pub mod host {
    use super::abi::{self, Str};
    use std::ffi::c_void;
    use std::path::Path;

    #[derive(Clone, Copy)]
    enum Table {
        V3(&'static abi::Plugin),
        V2(&'static abi::v2::Plugin),
    }

    /// A plugin's functions.
    #[derive(Clone, Copy)]
    pub struct Api {
        table: Table,
    }

    impl Api {
        /// Loads the library at `path` and finds its plugin: the entry point of interface 3, or
        /// the one of interface 2. The library is never unloaded (its clips and tables point into
        /// it).
        ///
        /// # Safety
        /// Loading a library runs its initialisers, and its functions are trusted to follow the
        /// interface: only load code the user installed.
        pub unsafe fn load(path: &Path) -> Result<Api, String> {
            // SAFETY: the caller's guarantee.
            let lib = unsafe { libloading::Library::new(path) }.map_err(|e| e.to_string())?;
            // SAFETY: the symbols' types are the interface's entry points; the entries return a
            // table that lives as long as the library.
            let api = unsafe {
                if let Ok(entry) = lib.get::<abi::Entry>(abi::ENTRY) {
                    let t = (*entry)().as_ref().ok_or("the plugin returned no table")?;
                    if t.abi != abi::VERSION {
                        return Err(format!(
                            "plugin interface version {} behind the entry point of version {}",
                            t.abi,
                            abi::VERSION
                        ));
                    }
                    Api::from_table(t)
                } else if let Ok(entry) = lib.get::<abi::v2::Entry>(abi::v2::ENTRY) {
                    let t = (*entry)().as_ref().ok_or("the plugin returned no table")?;
                    if t.abi != abi::v2::VERSION {
                        return Err(format!(
                            "plugin interface version {}, this application speaks {} and {}",
                            t.abi,
                            abi::v2::VERSION,
                            abi::VERSION
                        ));
                    }
                    Api::from_table_v2(t)
                } else {
                    return Err(format!(
                        "not a format plugin (no entry point of interface version {} or {})",
                        abi::v2::VERSION,
                        abi::VERSION
                    ));
                }
            };
            std::mem::forget(lib);
            Ok(api)
        }

        /// A plugin linked into the program (and tests): its interface 3 table.
        pub fn from_table(t: &'static abi::Plugin) -> Api {
            Api { table: Table::V3(t) }
        }

        /// As [`Api::from_table`], for an interface 2 table.
        pub fn from_table_v2(t: &'static abi::v2::Plugin) -> Api {
            Api { table: Table::V2(t) }
        }

        /// The interface version the plugin was built for.
        pub fn interface(&self) -> u32 {
            match self.table {
                Table::V3(_) => abi::VERSION,
                Table::V2(_) => abi::v2::VERSION,
            }
        }

        fn texts(&self) -> [Str; 3] {
            match self.table {
                Table::V3(t) => [t.name, t.version, t.extensions],
                Table::V2(t) => [t.name, t.version, t.extensions],
            }
        }

        pub fn name(&self) -> &'static str {
            // SAFETY: the table's strings live as long as the library, which stays loaded.
            unsafe { self.texts()[0].as_str() }
        }

        pub fn version(&self) -> &'static str {
            // SAFETY: as `name`.
            unsafe { self.texts()[1].as_str() }
        }

        /// The extensions the plugin may open: lowercase, without the dot.
        pub fn extensions(&self) -> Vec<String> {
            // SAFETY: as `name`.
            let all = unsafe { self.texts()[2].as_str() };
            all.split(',')
                .map(|e| e.trim().trim_start_matches('.').to_ascii_lowercase())
                .filter(|e| !e.is_empty())
                .collect()
        }

        /// Asks the plugin to open `path`. `info` should be [`abi::ClipInfo::defaults`]; an
        /// interface 2 plugin leaves the reduced sizes at none. Null: not its file, or an error
        /// (sent to `host`).
        ///
        /// # Safety
        /// `host` must be valid for the call.
        pub unsafe fn open(&self, path: &str, info: &mut abi::ClipInfo, host: &abi::Host) -> *mut c_void {
            // SAFETY: valid arguments for the call; an interface 2 plugin writes the beginning
            // of `info` only (the two structures start alike).
            unsafe {
                match self.table {
                    Table::V3(t) => (t.open)(Str::new(path), info, host),
                    Table::V2(t) => {
                        let clip = (t.open)(Str::new(path), info as *mut abi::ClipInfo as *mut abi::v2::ClipInfo, host);
                        info.levels = 0;
                        info.reduced = 0;
                        clip
                    }
                }
            }
        }

        /// Reads a frame at `level` (see [`abi::shape`] for the buffer). An interface 2 plugin
        /// has level 0 only.
        ///
        /// # Safety
        /// `clip` came from [`Api::open`] of this plugin and is not closed; `out.buf` holds
        /// `out.len` writable bytes, aligned for the clip's samples.
        pub unsafe fn read(&self, clip: *mut c_void, index: u64, level: u32, out: &mut abi::FrameOut, host: &abi::Host) -> i32 {
            // SAFETY: the caller's guarantee.
            unsafe {
                match self.table {
                    Table::V3(t) => (t.read)(clip, index, level, out, host),
                    Table::V2(t) if level == 0 => (t.read)(clip, index, out, host),
                    Table::V2(_) => {
                        (host.text)(host.ctx, abi::text::ERROR, Str::new(""), Str::new("the plugin has no reduced sizes"));
                        1
                    }
                }
            }
        }

        /// Frees a clip.
        ///
        /// # Safety
        /// `clip` came from [`Api::open`] of this plugin, is closed once, and no read is running.
        pub unsafe fn close(&self, clip: *mut c_void) {
            // SAFETY: the caller's guarantee.
            unsafe {
                match self.table {
                    Table::V3(t) => (t.close)(clip),
                    Table::V2(t) => (t.close)(clip),
                }
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use abi::Str;
    use std::ffi::c_void;

    const W: u32 = 9;
    const H: u32 = 6;

    /// `*.sites`: a 16-bit mosaic with two reduced sizes given as sites; `*.rgb`: RGB with one
    /// reduced size; `*.plain`: a mosaic with none; `*.wrong`: RGB that claims sites.
    struct Test;

    impl Plugin for Test {
        const NAME: &'static str = "test";
        const VERSION: &'static str = "1";
        const EXTENSIONS: &'static str = "sites,rgb,plain,wrong";
        fn open(path: &Path) -> anyhow::Result<Option<(ClipInfo, Box<dyn Clip>)>> {
            let full = Rect { x: 0, y: 0, w: W, h: H };
            let mosaic = Output::Mosaic {
                samples: Samples::U16,
                width: W,
                height: H,
                cfa: [0, 1, 1, 2],
                active: full,
                crop: Rect { x: 1, y: 0, w: 8, h: 6 },
            };
            let ext = path.extension().unwrap().to_str().unwrap();
            let mut info = match ext {
                "sites" | "plain" => ClipInfo::new(2, 24.0, mosaic),
                _ => ClipInfo::new(2, 24.0, Output::RgbF16 { width: W, height: H }),
            };
            info.levels = match ext {
                "sites" => Some(Levels {
                    count: 2,
                    output: Reduced::Sites,
                }),
                "rgb" => Some(Levels {
                    count: 1,
                    output: Reduced::RgbF16,
                }),
                "wrong" => Some(Levels {
                    count: 1,
                    output: Reduced::Sites,
                }),
                _ => None,
            };
            Ok(Some((info, Box::new(Test))))
        }
    }

    impl Clip for Test {
        fn read(&self, index: usize, f: &mut Frame<'_>) -> anyhow::Result<()> {
            // every sample says its level, so a test sees which size was asked
            let v = (index as u16 + 1) * 100 + f.level as u16;
            match &mut f.pixels {
                Pixels::U16(s) => {
                    let per = if f.level > 0 { 4 } else { 1 };
                    anyhow::ensure!(
                        s.len() == (f.width * f.height) as usize * per,
                        "{} samples for {} x {}",
                        s.len(),
                        f.width,
                        f.height
                    );
                    s.fill(v);
                }
                Pixels::RgbF16 { data, stride } => {
                    anyhow::ensure!(*stride >= f.width as usize * 6 && data.len() >= *stride * f.height as usize);
                    data.fill(f.level as u8);
                }
                Pixels::F32(_) => anyhow::bail!("unexpected float buffer"),
            }
            Ok(())
        }
    }

    unsafe extern "C" fn text(ctx: *mut c_void, what: u32, _key: Str, value: Str) {
        if what == abi::text::ERROR {
            // SAFETY: `ctx` is the test's String; the text lives for the call.
            unsafe { *(ctx as *mut String) = value.as_str().to_string() };
        }
    }

    fn frame_out(buf: &mut [u16], stride: usize) -> abi::FrameOut {
        abi::FrameOut {
            buf: buf.as_mut_ptr() as *mut u8,
            len: buf.len() * 2,
            stride,
            develop: Develop::default(),
            file_bytes: 0,
            read_ms: 0.0,
        }
    }

    #[test]
    fn sizes_of_the_reduced_levels() {
        assert_eq!(
            [level_size(9, 0), level_size(9, 1), level_size(9, 2), level_size(9, 3), level_size(9, 9)],
            [9, 5, 3, 2, 1]
        );
        assert_eq!(level_size(u32::MAX, 1), 1 << 31);
        assert_eq!(level_size(4096, 40), 1);
    }

    #[test]
    fn a_clip_is_read_at_its_reduced_sizes() {
        // SAFETY (the test's calls): the table is this crate's, the arguments valid for each call.
        let api = unsafe { &*glue::table::<Test>() };
        assert_eq!(api.abi, 3);
        let mut error = String::new();
        let host = abi::Host {
            ctx: &mut error as *mut String as *mut c_void,
            text,
        };
        let mut info = abi::ClipInfo::defaults();
        let clip = unsafe { (api.open)(Str::new("a.sites"), &mut info, &host) };
        assert!(!clip.is_null(), "{error}");
        assert_eq!((info.levels, info.reduced), (2, abi::output::SITES));
        assert_eq!(
            abi::shape(&info, 0),
            Some(abi::Shape {
                output: abi::output::MOSAIC,
                width: 9,
                height: 6
            })
        );
        assert_eq!(
            abi::shape(&info, 1),
            Some(abi::Shape {
                output: abi::output::SITES,
                width: 5,
                height: 3
            })
        );
        assert_eq!(
            abi::shape(&info, 2),
            Some(abi::Shape {
                output: abi::output::SITES,
                width: 3,
                height: 2
            })
        );
        assert_eq!(abi::shape(&info, 3), None);
        for (level, samples) in [(0u32, 54usize), (1, 60), (2, 24)] {
            let mut buf = vec![0u16; samples];
            let mut o = frame_out(&mut buf, 0);
            assert_eq!(unsafe { (api.read)(clip, 1, level, &mut o, &host) }, 0, "{error}");
            assert!(buf.iter().all(|&s| s == 200 + level as u16), "level {level}");
        }
        // a level the clip does not have, and a buffer too small for the one asked
        let mut buf = vec![0u16; 60];
        let mut o = frame_out(&mut buf, 0);
        assert_ne!(unsafe { (api.read)(clip, 0, 3, &mut o, &host) }, 0);
        assert!(error.contains("no reduced size 3"), "{error}");
        let mut o = frame_out(&mut buf[..59], 0);
        assert_ne!(unsafe { (api.read)(clip, 0, 1, &mut o, &host) }, 0);
        assert!(error.contains("too small"), "{error}");
        unsafe { (api.close)(clip) };

        // RGB: one reduced size, of the picture
        let mut info = abi::ClipInfo::defaults();
        let clip = unsafe { (api.open)(Str::new("a.rgb"), &mut info, &host) };
        assert!(!clip.is_null());
        assert_eq!(
            abi::shape(&info, 1),
            Some(abi::Shape {
                output: abi::output::RGB_F16,
                width: 5,
                height: 3
            })
        );
        let mut buf = vec![0u16; 16 * 3];
        let mut o = frame_out(&mut buf, 32);
        assert_eq!(unsafe { (api.read)(clip, 0, 1, &mut o, &host) }, 0, "{error}");
        assert!(buf.iter().all(|&s| s == 0x0101));
        unsafe { (api.close)(clip) };

        // no reduced sizes: level 1 is refused
        let mut info = abi::ClipInfo::defaults();
        let clip = unsafe { (api.open)(Str::new("a.plain"), &mut info, &host) };
        assert_eq!(info.levels, 0);
        let mut buf = vec![0u16; 54];
        let mut o = frame_out(&mut buf, 0);
        assert_ne!(unsafe { (api.read)(clip, 0, 1, &mut o, &host) }, 0);
        unsafe { (api.close)(clip) };

        // sites declared for an RGB clip: refused at open
        let mut info = abi::ClipInfo::defaults();
        assert!(unsafe { (api.open)(Str::new("a.wrong"), &mut info, &host) }.is_null());
        assert!(error.contains("reduced sizes"), "{error}");
    }

    #[test]
    fn the_same_plugin_through_interface_2() {
        // SAFETY (the test's calls): the table is this crate's, the arguments valid for each call.
        let api = unsafe { &*glue::table_v2::<Test>() };
        assert_eq!(api.abi, 2);
        let mut error = String::new();
        let host = abi::Host {
            ctx: &mut error as *mut String as *mut c_void,
            text,
        };
        // an interface 2 application's structure, with a guard after it: nothing past it is written
        #[repr(C)]
        struct Guarded {
            info: abi::v2::ClipInfo,
            guard: [u32; 4],
        }
        // SAFETY: plain numbers and null pointers.
        let mut g: Guarded = unsafe { std::mem::zeroed() };
        g.guard = [0xDEAD_BEEF; 4];
        let clip = unsafe { (api.open)(Str::new("a.sites"), &mut g.info, &host) };
        assert!(!clip.is_null(), "{error}");
        assert_eq!(g.guard, [0xDEAD_BEEF; 4]);
        assert_eq!(
            (g.info.frames, g.info.stored_width, g.info.stored_height, g.info.output),
            (2, 9, 6, abi::output::MOSAIC)
        );
        assert_eq!(g.info.crop, Rect { x: 1, y: 0, w: 8, h: 6 });
        let mut buf = vec![0u16; 54];
        let mut o = frame_out(&mut buf, 0);
        assert_eq!(unsafe { (api.read)(clip, 0, &mut o, &host) }, 0, "{error}");
        assert!(buf.iter().all(|&s| s == 100));
        unsafe { (api.close)(clip) };
    }

    #[cfg(feature = "host")]
    #[test]
    fn a_host_calls_either_version() {
        // SAFETY (the test's calls): tables of this crate, arguments valid for each call.
        let v3 = host::Api::from_table(unsafe { &*glue::table::<Test>() });
        let v2 = host::Api::from_table_v2(unsafe { &*glue::table_v2::<Test>() });
        assert_eq!((v3.interface(), v2.interface()), (3, 2));
        assert_eq!((v3.name(), v3.version()), ("test", "1"));
        assert_eq!(v2.extensions(), ["sites", "rgb", "plain", "wrong"]);
        let mut error = String::new();
        let h = abi::Host {
            ctx: &mut error as *mut String as *mut c_void,
            text,
        };
        for (api, levels) in [(v3, 2), (v2, 0)] {
            let mut info = abi::ClipInfo::defaults();
            let clip = unsafe { api.open("a.sites", &mut info, &h) };
            assert!(!clip.is_null(), "{error}");
            assert_eq!(info.levels, levels);
            let mut buf = vec![0u16; 60];
            let mut o = frame_out(&mut buf, 0);
            assert_eq!(unsafe { api.read(clip, 0, 0, &mut o, &h) }, 0, "{error}");
            let r = unsafe { api.read(clip, 0, 1, &mut o, &h) };
            assert_eq!(r == 0, levels > 0, "{error}");
            unsafe { api.close(clip) };
        }
    }
}
