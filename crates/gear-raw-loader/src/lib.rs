//! Runtime loader for `gear_raw.dll`, the replaceable camera RAW decoding library
//! (crates/gear-raw). This crate only knows the C ABI described in `gear_raw.h`; it never links
//! the decoder itself.
//!
//! Search order for the library: `GEAR_RAW_DLL` (an explicit file, for development), next to the
//! current executable, then its `lib` folder (the Linux package). Debug builds also look through
//! PATH; shipped (release) builds never do, so a `gear_raw.dll` dropped in a PATH folder is never
//! loaded in their place.

use std::ffi::c_void;
use std::path::{Path, PathBuf};
use std::sync::OnceLock;

use anyhow::{anyhow, bail, Context, Result};
use libloading::Library;

/// ABI version this loader was written for (must equal `gear_raw_abi_version()`).
pub const ABI_VERSION: u32 = 1;

const STR_LEN: usize = 64;

/// Mirror of `GearRawImage` (gear_raw.h, ABI version 1).
#[repr(C)]
struct FfiImage {
    struct_size: u32,
    layout: u32,
    sample_type: u32,
    cpp: u32,
    width: u32,
    height: u32,
    buffer_x: u32,
    buffer_y: u32,
    raw_width: u32,
    raw_height: u32,
    raw_cpp: u32,
    bits_per_sample: u32,
    cfa_width: u32,
    cfa_height: u32,
    cfa_colors: [u8; 36],
    white_count: u32,
    white_level: [f32; 4],
    black_width: u32,
    black_height: u32,
    black_cpp: u32,
    black_count: u32,
    black_levels: *const f32,
    crop_area: [i32; 4],
    active_area: [i32; 4],
    fuji_rotation_width: i32,
    wb_coeffs: [f32; 4],
    has_color_matrix: u32,
    color_matrix_illuminant: u32,
    xyz_to_cam: [f32; 9],
    make: [u8; STR_LEN],
    model: [u8; STR_LEN],
    clean_make: [u8; STR_LEN],
    clean_model: [u8; STR_LEN],
    orientation: u32,
    iso: u32,
    exposure_num: u32,
    exposure_den: u32,
    fnumber_num: u32,
    fnumber_den: u32,
    pixels: *const c_void,
    pixel_count: usize,
    owner: *mut c_void,
}

type FnVersion = unsafe extern "C" fn() -> u32;
type FnDecode = unsafe extern "C" fn(*const u8, usize, *mut FfiImage) -> i32;
type FnFree = unsafe extern "C" fn(*mut FfiImage);
type FnLastError = unsafe extern "C" fn(*mut u8, usize) -> usize;

/// Layout of [`RawDecoded::pixels`].
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum RawLayout {
    /// Mosaic as decoded: full sensor, 1 sample per photosite, not normalised
    /// (use `white_level` / `black`).
    Cfa,
    /// Linear camera RGB, 3 interleaved f32 per pixel, normalised to 0..1, demosaiced; the buffer
    /// starts at (`buffer_x`, `buffer_y`) in sensor coordinates.
    LinearRgb,
}

/// Pixel samples, owned.
#[derive(Clone, Debug)]
pub enum RawPixels {
    U16(Vec<u16>),
    F32(Vec<f32>),
}

impl RawPixels {
    pub fn len(&self) -> usize {
        match self {
            RawPixels::U16(v) => v.len(),
            RawPixels::F32(v) => v.len(),
        }
    }

    pub fn is_empty(&self) -> bool {
        self.len() == 0
    }

    /// Sample `i` as f32.
    pub fn get_f32(&self, i: usize) -> f32 {
        match self {
            RawPixels::U16(v) => v[i] as f32,
            RawPixels::F32(v) => v[i],
        }
    }
}

/// Black level table repeating over the sensor (`height` rows x `width` columns x `cpp`).
#[derive(Clone, Debug, Default)]
pub struct BlackLevels {
    pub width: u32,
    pub height: u32,
    pub cpp: u32,
    pub values: Vec<f32>,
}

impl BlackLevels {
    /// Black level at sensor position (x, y), channel `c` (0 when the table is empty).
    pub fn at(&self, x: u32, y: u32, c: u32) -> f32 {
        if self.values.is_empty() {
            return 0.0;
        }
        let (w, h, n) = (self.width.max(1), self.height.max(1), self.cpp.max(1));
        let i = (((y % h) * w + (x % w)) * n + c.min(n - 1)) as usize;
        self.values.get(i).copied().unwrap_or(0.0)
    }
}

/// Rectangle in sensor coordinates.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct RawRect {
    pub x: u32,
    pub y: u32,
    pub w: u32,
    pub h: u32,
}

/// Owned copy of a decoded RAW image (mirror of `GearRawImage`).
#[derive(Clone, Debug)]
pub struct RawDecoded {
    pub layout: RawLayout,
    /// Components per pixel in `pixels` (1 or 3).
    pub cpp: u32,
    pub width: u32,
    pub height: u32,
    pub buffer_x: u32,
    pub buffer_y: u32,
    pub raw_width: u32,
    pub raw_height: u32,
    pub raw_cpp: u32,
    pub bits_per_sample: u32,
    pub cfa_width: u32,
    pub cfa_height: u32,
    /// CFA colours row-major (`cfa_width * cfa_height`): 0 R, 1 G, 2 B, other = extra colour.
    pub cfa: Vec<u8>,
    pub white_level: Vec<f32>,
    pub black: BlackLevels,
    pub crop_area: Option<RawRect>,
    pub active_area: Option<RawRect>,
    pub fuji_rotation_width: Option<u32>,
    pub wb_coeffs: [f32; 4],
    /// True when `xyz_to_cam` comes from the file (otherwise identity).
    pub has_color_matrix: bool,
    /// EXIF illuminant code of the matrix (21 = D65).
    pub color_matrix_illuminant: u32,
    /// XYZ -> camera matrix, row-major.
    pub xyz_to_cam: [[f32; 3]; 3],
    pub make: String,
    pub model: String,
    pub clean_make: String,
    pub clean_model: String,
    pub orientation: u16,
    pub iso: u32,
    /// Exposure time as a rational (num, den).
    pub exposure: Option<(u32, u32)>,
    /// F-number as a rational (num, den).
    pub fnumber: Option<(u32, u32)>,
    pub pixels: RawPixels,
}

impl RawDecoded {
    /// CFA colour at sensor position (x, y).
    pub fn cfa_color_at(&self, x: u32, y: u32) -> u8 {
        if self.cfa.is_empty() {
            return 0;
        }
        self.cfa[((y % self.cfa_height) * self.cfa_width + (x % self.cfa_width)) as usize]
    }
}

/// A loaded `gear_raw.dll`.
pub struct GearRaw {
    path: PathBuf,
    decode: FnDecode,
    /// `gear_raw_decode_mosaic`: absent from a library built before it existed.
    decode_mosaic: Option<FnDecode>,
    free: FnFree,
    last_error: FnLastError,
    _lib: Library,
}

fn cstr(b: &[u8; STR_LEN]) -> String {
    let n = b.iter().position(|&c| c == 0).unwrap_or(STR_LEN);
    String::from_utf8_lossy(&b[..n]).into_owned()
}

fn rect(r: [i32; 4]) -> Option<RawRect> {
    (r.iter().all(|&v| v >= 0)).then(|| RawRect { x: r[0] as u32, y: r[1] as u32, w: r[2] as u32, h: r[3] as u32 })
}

/// File name of the library on this platform (gear_raw.dll on Windows).
pub fn library_file_name() -> std::ffi::OsString {
    libloading::library_filename("gear_raw")
}

/// Candidate paths in search order (see the module).
pub fn candidate_paths() -> Vec<PathBuf> {
    candidates(std::env::var_os("GEAR_RAW_DLL"), std::env::current_exe().ok(), cfg!(debug_assertions).then(|| std::env::var_os("PATH")).flatten())
}

fn candidates(explicit: Option<std::ffi::OsString>, exe: Option<PathBuf>, path: Option<std::ffi::OsString>) -> Vec<PathBuf> {
    let name = library_file_name();
    let mut out: Vec<PathBuf> = explicit.filter(|p| !p.is_empty()).map(PathBuf::from).into_iter().collect();
    if let Some(dir) = exe.and_then(|p| p.parent().map(Path::to_path_buf)) {
        out.push(dir.join(&name));
        out.push(dir.join("lib").join(&name));
    }
    if let Some(path) = path {
        out.extend(std::env::split_paths(&path).filter(|d| !d.as_os_str().is_empty()).map(|d| d.join(&name)));
    }
    out
}

impl GearRaw {
    /// Loads the library from the first existing candidate path.
    pub fn load() -> Result<Self> {
        let candidates = candidate_paths();
        let Some(p) = candidates.iter().find(|p| p.is_file()) else {
            bail!("{} not found next to the program: camera RAW files cannot be read", library_file_name().to_string_lossy());
        };
        Self::load_from(p)
    }

    /// Loads the library from an explicit path and checks its ABI version.
    pub fn load_from(path: &Path) -> Result<Self> {
        // SAFETY: loading a library runs its initialisers; gear_raw has none beyond Rust's runtime.
        let lib = unsafe { Library::new(path) }.with_context(|| format!("loading {}", path.display()))?;
        // SAFETY: symbol types match gear_raw.h; the fn pointers are kept with the Library.
        unsafe {
            let version: FnVersion = *lib.get::<FnVersion>(b"gear_raw_abi_version\0").context("gear_raw_abi_version missing")?;
            let v = version();
            if v != ABI_VERSION {
                bail!("{}: ABI version {v}, expected {ABI_VERSION}", path.display());
            }
            let decode: FnDecode = *lib.get::<FnDecode>(b"gear_raw_decode\0").context("gear_raw_decode missing")?;
            let free: FnFree = *lib.get::<FnFree>(b"gear_raw_free\0").context("gear_raw_free missing")?;
            let last_error: FnLastError = *lib.get::<FnLastError>(b"gear_raw_last_error\0").context("gear_raw_last_error missing")?;
            let decode_mosaic: Option<FnDecode> = lib.get::<FnDecode>(b"gear_raw_decode_mosaic\0").ok().map(|f| *f);
            Ok(Self { path: path.to_path_buf(), decode, decode_mosaic, free, last_error, _lib: lib })
        }
    }

    /// Path the library was loaded from.
    pub fn path(&self) -> &Path {
        &self.path
    }

    fn error_text(&self) -> String {
        // SAFETY: the buffer is valid for its length.
        unsafe {
            let n = (self.last_error)(std::ptr::null_mut(), 0);
            let mut buf = vec![0u8; n + 1];
            (self.last_error)(buf.as_mut_ptr(), buf.len());
            buf.truncate(n);
            String::from_utf8_lossy(&buf).into_owned()
        }
    }

    /// Decodes a RAW file into an owned image.
    pub fn decode(&self, path: &Path) -> Result<RawDecoded> {
        self.decode_with(self.decode, path)
    }

    /// Like `decode`, but a 6 × 6 mosaic (X-Trans) comes as decoded (`RawLayout::Cfa`) instead of
    /// demosaiced by the library. With a library built before it could (`hands_mosaic`), the same
    /// as `decode`.
    pub fn decode_mosaic(&self, path: &Path) -> Result<RawDecoded> {
        self.decode_with(self.decode_mosaic.unwrap_or(self.decode), path)
    }

    /// Whether this library can hand a 6 × 6 mosaic as decoded.
    pub fn hands_mosaic(&self) -> bool {
        self.decode_mosaic.is_some()
    }

    fn decode_with(&self, f: FnDecode, path: &Path) -> Result<RawDecoded> {
        let p = path.to_str().ok_or_else(|| anyhow!("{}: path is not valid UTF-8", path.display()))?;
        // SAFETY: plain C struct, all-zero is a valid value.
        let mut img: FfiImage = unsafe { std::mem::zeroed() };
        // SAFETY: valid path bytes and output struct.
        let code = unsafe { f(p.as_ptr(), p.len(), &mut img) };
        if code != 0 {
            bail!("{} (gear_raw error {code})", self.error_text());
        }
        let result = self.copy_out(&img);
        // SAFETY: img was filled by gear_raw_decode.
        unsafe { (self.free)(&mut img) };
        result
    }

    fn copy_out(&self, img: &FfiImage) -> Result<RawDecoded> {
        if img.struct_size as usize != std::mem::size_of::<FfiImage>() {
            bail!("{}: GearRawImage size {} != {}", self.path.display(), img.struct_size, std::mem::size_of::<FfiImage>());
        }
        check_tables(img)?;
        let layout = match img.layout {
            0 => RawLayout::Cfa,
            1 => RawLayout::LinearRgb,
            l => bail!("unknown layout {l}"),
        };
        let n = img.pixel_count;
        if img.pixels.is_null() || n != img.width as usize * img.height as usize * img.cpp as usize {
            bail!("inconsistent pixel buffer");
        }
        // SAFETY: the library guarantees `pixel_count` elements of `sample_type` at `pixels`.
        let pixels = unsafe {
            match img.sample_type {
                0 => RawPixels::U16(std::slice::from_raw_parts(img.pixels as *const u16, n).to_vec()),
                1 => RawPixels::F32(std::slice::from_raw_parts(img.pixels as *const f32, n).to_vec()),
                t => bail!("unknown sample type {t}"),
            }
        };
        let black_values = if img.black_levels.is_null() || img.black_count == 0 {
            Vec::new()
        } else {
            // SAFETY: `black_count` floats at `black_levels`.
            unsafe { std::slice::from_raw_parts(img.black_levels, img.black_count as usize).to_vec() }
        };
        let cfa_len = (img.cfa_width as usize * img.cfa_height as usize).min(36);
        let m = img.xyz_to_cam;
        Ok(RawDecoded {
            layout,
            cpp: img.cpp,
            width: img.width,
            height: img.height,
            buffer_x: img.buffer_x,
            buffer_y: img.buffer_y,
            raw_width: img.raw_width,
            raw_height: img.raw_height,
            raw_cpp: img.raw_cpp,
            bits_per_sample: img.bits_per_sample,
            cfa_width: img.cfa_width,
            cfa_height: img.cfa_height,
            cfa: img.cfa_colors[..cfa_len].to_vec(),
            white_level: img.white_level[..(img.white_count.min(4) as usize)].to_vec(),
            black: BlackLevels { width: img.black_width, height: img.black_height, cpp: img.black_cpp, values: black_values },
            crop_area: rect(img.crop_area),
            active_area: rect(img.active_area),
            fuji_rotation_width: (img.fuji_rotation_width >= 0).then_some(img.fuji_rotation_width as u32),
            wb_coeffs: img.wb_coeffs,
            has_color_matrix: img.has_color_matrix != 0,
            color_matrix_illuminant: img.color_matrix_illuminant,
            xyz_to_cam: [[m[0], m[1], m[2]], [m[3], m[4], m[5]], [m[6], m[7], m[8]]],
            make: cstr(&img.make),
            model: cstr(&img.model),
            clean_make: cstr(&img.clean_make),
            clean_model: cstr(&img.clean_model),
            orientation: img.orientation as u16,
            iso: img.iso,
            exposure: (img.exposure_den != 0).then_some((img.exposure_num, img.exposure_den)),
            fnumber: (img.fnumber_den != 0).then_some((img.fnumber_num, img.fnumber_den)),
            pixels,
        })
    }
}

/// The sizes the library reports for the colour-filter pattern and the black-level table, checked
/// before anything is sized or indexed by them (a damaged file, or a library that disagrees with
/// this one): a pattern is 1 to 6 photosites a side (no pattern at all: 0 × 0, a linear image),
/// and the table holds at least the `height` × `width` × `cpp` values it is indexed by.
fn check_tables(img: &FfiImage) -> Result<()> {
    let none = img.cfa_width == 0 && img.cfa_height == 0;
    if !none && !((1..=6).contains(&img.cfa_width) && (1..=6).contains(&img.cfa_height)) {
        bail!("colour-filter pattern of {} x {} photosites (1 to 6 a side expected)", img.cfa_width, img.cfa_height);
    }
    if img.black_count > 1 << 20 {
        bail!("{} black levels", img.black_count);
    }
    if img.black_count > 0 && !img.black_levels.is_null() {
        let need = img.black_width.max(1) as u64 * img.black_height.max(1) as u64 * img.black_cpp.max(1) as u64;
        if (img.black_count as u64) < need {
            bail!("{} black levels for a table of {} x {} x {}", img.black_count, img.black_width, img.black_height, img.black_cpp);
        }
    }
    Ok(())
}

static GLOBAL: OnceLock<std::result::Result<GearRaw, String>> = OnceLock::new();

/// Process-wide library, loaded once on first use.
pub fn global() -> Result<&'static GearRaw> {
    GLOBAL.get_or_init(|| GearRaw::load().map_err(|e| format!("{e:#}"))).as_ref().map_err(|e| anyhow!("{e}"))
}

/// Decodes a RAW file through the process-wide library.
pub fn decode(path: &Path) -> Result<RawDecoded> {
    global()?.decode(path)
}

/// `GearRaw::decode_mosaic` through the process-wide library.
pub fn decode_mosaic(path: &Path) -> Result<RawDecoded> {
    global()?.decode_mosaic(path)
}

#[cfg(test)]
mod tests {
    use super::*;

    /// A shipped build looks next to the program and in its lib folder only; PATH only when given
    /// (debug builds), the explicit file first.
    #[test]
    fn search_order() {
        let name = library_file_name();
        let exe = PathBuf::from("/app/bin/gear-comp");
        let c = candidates(None, Some(exe.clone()), None);
        assert_eq!(c, vec![PathBuf::from("/app/bin").join(&name), PathBuf::from("/app/bin/lib").join(&name)]);
        let path = std::env::join_paths(["/somewhere"]).unwrap();
        let c = candidates(Some("/dev/gear_raw.dll".into()), Some(exe), Some(path));
        assert_eq!(c.first(), Some(&PathBuf::from("/dev/gear_raw.dll")));
        assert_eq!(c.last(), Some(&PathBuf::from("/somewhere").join(&name)));
    }

    fn blank() -> FfiImage {
        // SAFETY: plain C struct, all-zero is a valid value.
        unsafe { std::mem::zeroed() }
    }

    /// The pattern and black-level sizes the library reports are checked, not trusted (their
    /// product overflowed 32 bits, and the table was indexed past its end).
    #[test]
    fn a_bad_pattern_or_black_table_is_refused() {
        let mut img = blank();
        assert!(check_tables(&img).is_ok(), "no pattern, no table");
        img.cfa_width = 2;
        img.cfa_height = 2;
        assert!(check_tables(&img).is_ok());
        for (w, h) in [(0, 2), (2, 0), (7, 2), (2, 7), (65536, 65536), (u32::MAX, u32::MAX)] {
            (img.cfa_width, img.cfa_height) = (w, h);
            assert!(check_tables(&img).is_err(), "{w} x {h}");
        }
        img.cfa_width = 6;
        img.cfa_height = 6;
        assert!(check_tables(&img).is_ok());
        let values = [0f32; 4];
        img.black_levels = values.as_ptr();
        (img.black_width, img.black_height, img.black_cpp, img.black_count) = (2, 2, 1, 4);
        assert!(check_tables(&img).is_ok());
        img.black_count = 3;
        assert!(check_tables(&img).is_err(), "a table shorter than width x height x cpp");
        img.black_count = u32::MAX;
        assert!(check_tables(&img).is_err());
    }
}
