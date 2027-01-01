// SPDX-License-Identifier: LGPL-2.1-or-later
//! Camera RAW decoding through `rawler`, exposed as a stable, versioned C ABI.
//!
//! This crate is built as `gear_raw.dll` (cdylib). Applications load it at runtime (see the
//! `gear-raw-loader` crate) so that the LGPL-licensed decoder stays replaceable by the user.
//! The ABI is documented in `gear_raw.h`; any change to [`GearRawImage`] or to the exported
//! functions must bump [`GEAR_RAW_ABI_VERSION`].

use std::cell::RefCell;
use std::ffi::c_void;
use std::panic::{catch_unwind, AssertUnwindSafe};
use std::path::Path;

use rawler::decoders::RawDecodeParams;
use rawler::imgop::sensor::Demosaic;
use rawler::imgop::sensor::xtrans::markesteijn::XTransMarkesteijnDemosaic;
use rawler::imgop::xyz::Illuminant;
use rawler::imgop::{Dim2, Point, Rect};
use rawler::pixarray::PixF32;
use rawler::rawimage::RawPhotometricInterpretation;
use rawler::rawsource::RawSource;
use rawler::{RawImage, RawImageData};

/// Version of the C ABI. Bump on any incompatible change of the struct or the functions.
pub const GEAR_RAW_ABI_VERSION: u32 = 1;

/// Size of the fixed UTF-8 string fields (NUL-terminated, truncated on a char boundary).
pub const GEAR_RAW_STR_LEN: usize = 64;

/// Pixel buffer: mosaic as decoded (uncropped, not normalised).
pub const GEAR_RAW_LAYOUT_CFA: u32 = 0;
/// Pixel buffer: linear camera RGB, interleaved, normalised to 0..1, demosaiced.
pub const GEAR_RAW_LAYOUT_LINEAR_RGB: u32 = 1;

pub const GEAR_RAW_SAMPLE_U16: u32 = 0;
pub const GEAR_RAW_SAMPLE_F32: u32 = 1;

pub const GEAR_RAW_OK: i32 = 0;
pub const GEAR_RAW_ERR_ARGUMENT: i32 = 1;
pub const GEAR_RAW_ERR_DECODE: i32 = 2;
pub const GEAR_RAW_ERR_UNSUPPORTED: i32 = 3;
pub const GEAR_RAW_ERR_PANIC: i32 = 4;

/// Decoded RAW image. Every pointer is owned by the library until `gear_raw_free`.
#[repr(C)]
pub struct GearRawImage {
    /// `sizeof(GearRawImage)` as compiled into the library.
    pub struct_size: u32,
    /// `GEAR_RAW_LAYOUT_*`.
    pub layout: u32,
    /// `GEAR_RAW_SAMPLE_*`: element type of `pixels`.
    pub sample_type: u32,
    /// Components per pixel in `pixels` (1 for a mosaic, 3 for linear RGB).
    pub cpp: u32,
    /// Size of the pixel buffer.
    pub width: u32,
    pub height: u32,
    /// Position of the pixel buffer's top-left corner in sensor coordinates (0,0 unless the
    /// library cropped it, e.g. the X-Trans demosaic over the crop area).
    pub buffer_x: u32,
    pub buffer_y: u32,
    /// Full sensor size as decoded.
    pub raw_width: u32,
    pub raw_height: u32,
    /// Components per pixel as decoded (1 = CFA, 3 = linear DNG).
    pub raw_cpp: u32,
    pub bits_per_sample: u32,
    /// CFA pattern (sensor coordinates, origin at 0,0); colours row-major, 0 = R, 1 = G,
    /// 2 = B, other values = extra colours. 0x0 when there is no CFA.
    pub cfa_width: u32,
    pub cfa_height: u32,
    pub cfa_colors: [u8; 36],
    /// White level per channel (`white_count` valid entries). 1.0 for the linear layout.
    pub white_count: u32,
    pub white_level: [f32; 4],
    /// Black level table: `black_height` rows x `black_width` columns x `black_cpp` values,
    /// repeating over the sensor. All zero for the linear layout.
    pub black_width: u32,
    pub black_height: u32,
    pub black_cpp: u32,
    pub black_count: u32,
    pub black_levels: *const f32,
    /// Recommended crop and active area in sensor coordinates (x, y, w, h); all -1 when absent.
    pub crop_area: [i32; 4],
    pub active_area: [i32; 4],
    /// Fuji rotated sensors (dcraw's fuji_width); -1 when absent.
    pub fuji_rotation_width: i32,
    /// White balance coefficients as stored in the file (R, G, B, E); may be NaN.
    pub wb_coeffs: [f32; 4],
    /// 1 when `xyz_to_cam` comes from the file, 0 when it is the identity fallback.
    pub has_color_matrix: u32,
    /// EXIF illuminant code of the matrix (21 = D65), 0 when absent.
    pub color_matrix_illuminant: u32,
    /// XYZ -> camera RGB matrix, row-major 3x3.
    pub xyz_to_cam: [f32; 9],
    /// Camera identification (UTF-8, NUL-terminated).
    pub make: [u8; GEAR_RAW_STR_LEN],
    pub model: [u8; GEAR_RAW_STR_LEN],
    pub clean_make: [u8; GEAR_RAW_STR_LEN],
    pub clean_model: [u8; GEAR_RAW_STR_LEN],
    /// EXIF orientation (1..8), 1 when absent.
    pub orientation: u32,
    /// EXIF shooting settings, 0 when absent.
    pub iso: u32,
    pub exposure_num: u32,
    pub exposure_den: u32,
    pub fnumber_num: u32,
    pub fnumber_den: u32,
    /// Pixel buffer: `pixel_count` elements of `sample_type` (= width * height * cpp).
    pub pixels: *const c_void,
    pub pixel_count: usize,
    /// Private to the library.
    pub owner: *mut c_void,
}

/// Heap storage behind `GearRawImage::owner`.
struct Owned {
    _pixels: Pixels,
    _black: Vec<f32>,
}

enum Pixels {
    U16(Vec<u16>),
    F32(Vec<f32>),
}

struct Failure(i32, String);

thread_local! {
    static LAST_ERROR: RefCell<String> = const { RefCell::new(String::new()) };
}

fn set_error(msg: &str) {
    LAST_ERROR.with(|e| *e.borrow_mut() = msg.to_owned());
}

impl GearRawImage {
    fn zeroed() -> Self {
        // SAFETY: plain C struct of integers, floats, byte arrays and raw pointers; all-zero is valid.
        unsafe { std::mem::zeroed() }
    }
}

fn put_str(dst: &mut [u8; GEAR_RAW_STR_LEN], s: &str) {
    let mut n = s.len().min(GEAR_RAW_STR_LEN - 1);
    while !s.is_char_boundary(n) {
        n -= 1;
    }
    dst.fill(0);
    dst[..n].copy_from_slice(&s.as_bytes()[..n]);
}

fn rect_to_i32(r: Option<Rect>) -> [i32; 4] {
    match r {
        Some(r) => [r.p.x as i32, r.p.y as i32, r.d.w as i32, r.d.h as i32],
        None => [-1; 4],
    }
}

/// XYZ -> camera matrix: D65 when present, otherwise the lowest illuminant code (deterministic).
fn color_matrix(raw: &RawImage) -> Option<(u32, [f32; 9])> {
    let pick = raw.color_matrix.get_key_value(&Illuminant::D65).or_else(|| raw.color_matrix.iter().filter(|(_, m)| m.len() >= 9).min_by_key(|(k, _)| **k as u32));
    pick.filter(|(_, m)| m.len() >= 9).map(|(k, m)| {
        let mut out = [0f32; 9];
        out.copy_from_slice(&m[..9]);
        (*k as u32, out)
    })
}

/// Crop used by the library itself: rawler's recommended crop, else active area, else full,
/// clamped to the sensor.
fn library_crop(raw: &RawImage) -> Rect {
    let (fw, fh) = (raw.width, raw.height);
    let r = raw.crop_area.or(raw.active_area).unwrap_or(Rect::new(Point::new(0, 0), Dim2::new(fw, fh)));
    let x = r.p.x.min(fw.saturating_sub(1));
    let y = r.p.y.min(fh.saturating_sub(1));
    let w = r.d.w.min(fw - x).max(1);
    let h = r.d.h.min(fh - y).max(1);
    Rect::new(Point::new(x, y), Dim2::new(w, h))
}

/// Model names a camera writes that the library knows under another one: (written, read as, the
/// model shown when the library's name is not the camera's).
/// - A Hasselblad CFV back exposing with its electronic shutter writes "CFV 100C/Electronic
///   Shutter"; the library knows the same back by the name written with a lens' leaf shutter on the
///   907X ("CFV 100C/907X"). The sensor, its colours and its crop are the same whatever the shutter.
/// - A Hasselblad X1D II 50C file written again by the maker's own software (".fff") names the
///   camera "Hasselblad X1DM2-50c" and keeps its picture compressed, whereas the library knows the
///   X1D II only from the camera's own uncompressed files. It is read as the H5D-50c: the same
///   50 megapixel sensor, with the same colours in the library, its picture compressed the same
///   way; the crop comes from the file itself.
const RENAMED: [(&[u8], &[u8], Option<&str>); 2] =
    [(b"/Electronic Shutter\0", b"/907X\0", None), (b"Hasselblad X1DM2-50c\0", b"Hasselblad H5D-50c\0", Some("X1D II 50C"))];

/// Zero bytes added after a renamed file: its picture can end with the file, and the library's bit
/// reader reads a few bytes past the end of the picture.
const TAIL: usize = 16;

/// The file's bytes with every name of [`RENAMED`] renamed, in place (the rest of the string
/// zeroed, so every offset stays), and [`TAIL`] zero bytes after them; with the model to show.
/// None when no name is found.
fn known_names(buf: &[u8]) -> Option<(Vec<u8>, Option<&'static str>)> {
    let mut out: Option<Vec<u8>> = None;
    let mut shown = None;
    for (written, read_as, show) in RENAMED {
        let n = written.len();
        let mut at = 0;
        while let Some(i) = buf[at..].windows(n).position(|w| w == written).map(|i| at + i) {
            let fixed = out.get_or_insert_with(|| buf.to_vec());
            fixed[i..i + n].fill(0);
            fixed[i..i + read_as.len()].copy_from_slice(read_as);
            shown = shown.or(show);
            at = i + n;
        }
    }
    out.map(|mut fixed| {
        fixed.resize(fixed.len() + TAIL, 0);
        (fixed, shown)
    })
}

/// `keep_mosaic`: a 6 × 6 mosaic is handed as decoded, like a 2 × 2 one, instead of demosaiced
/// here (`gear_raw_decode_mosaic`).
fn decode(path: &Path, out: &mut GearRawImage, keep_mosaic: bool) -> Result<(), Failure> {
    let mut src = RawSource::new(path).map_err(|e| Failure(GEAR_RAW_ERR_DECODE, format!("{}: {e}", path.display())))?;
    let params = RawDecodeParams::default();
    let mut shown = None;
    let mut raw = match rawler::decode(&src, &params) {
        Ok(raw) => raw,
        // a camera the library knows under another name: decoded again from the renamed bytes
        Err(e) => match known_names(src.buf()) {
            Some((fixed, show)) => {
                shown = show;
                src = RawSource::new_from_shared_vec(std::sync::Arc::new(fixed)).with_path(path);
                rawler::decode(&src, &params).map_err(|e| Failure(GEAR_RAW_ERR_DECODE, format!("{}: {e}", path.display())))?
            }
            None => return Err(Failure(GEAR_RAW_ERR_DECODE, format!("{}: {e}", path.display()))),
        },
    };
    let md = rawler::get_decoder(&src).and_then(|d| d.raw_metadata(&src, &params)).ok();

    let cfa = match &raw.photometric {
        RawPhotometricInterpretation::Cfa(cfg) => cfg.cfa.clone(),
        _ => raw.camera.cfa.clone(),
    };
    let linear_dng = raw.cpp == 3;
    let xtrans = raw.cpp == 1 && cfa.width == 6 && cfa.height == 6;
    let mosaic = raw.cpp == 1 && cfa.width == 2 && cfa.height == 2 || xtrans && keep_mosaic;
    if !(linear_dng || mosaic || xtrans) {
        return Err(Failure(GEAR_RAW_ERR_UNSUPPORTED, format!("{}: unsupported sensor (cpp {}, CFA {} {}x{})", path.display(), raw.cpp, cfa.name, cfa.width, cfa.height)));
    }

    // Metadata independent of the layout.
    out.raw_width = raw.width as u32;
    out.raw_height = raw.height as u32;
    out.raw_cpp = raw.cpp as u32;
    out.bits_per_sample = raw.bps as u32;
    if raw.cpp == 1 && cfa.width <= 6 && cfa.height <= 6 {
        out.cfa_width = cfa.width as u32;
        out.cfa_height = cfa.height as u32;
        for y in 0..cfa.height {
            for x in 0..cfa.width {
                out.cfa_colors[y * cfa.width + x] = cfa.color_at(y, x) as u8;
            }
        }
    }
    out.crop_area = rect_to_i32(raw.crop_area);
    out.active_area = rect_to_i32(raw.active_area);
    out.fuji_rotation_width = raw.fuji_rotation_width.map(|v| v as i32).unwrap_or(-1);
    out.wb_coeffs = raw.wb_coeffs;
    match color_matrix(&raw) {
        Some((ill, m)) => {
            out.has_color_matrix = 1;
            out.color_matrix_illuminant = ill;
            out.xyz_to_cam = m;
        }
        None => {
            out.has_color_matrix = 0;
            out.color_matrix_illuminant = 0;
            out.xyz_to_cam = [1.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 1.0];
        }
    }
    put_str(&mut out.make, &raw.camera.make);
    put_str(&mut out.model, shown.unwrap_or(&raw.camera.model));
    put_str(&mut out.clean_make, &raw.clean_make);
    put_str(&mut out.clean_model, shown.unwrap_or(&raw.clean_model));
    let exif = md.as_ref().map(|m| &m.exif);
    out.orientation = exif.and_then(|e| e.orientation).unwrap_or(1) as u32;
    out.iso = exif.and_then(|e| e.iso_speed_ratings).unwrap_or(0) as u32;
    if let Some(r) = exif.and_then(|e| e.exposure_time) {
        (out.exposure_num, out.exposure_den) = (r.n, r.d);
    }
    if let Some(r) = exif.and_then(|e| e.fnumber) {
        (out.fnumber_num, out.fnumber_den) = (r.n, r.d);
    }

    let (pixels, black) = if mosaic {
        // Mosaic as decoded, with the levels needed to normalise it.
        out.layout = GEAR_RAW_LAYOUT_CFA;
        out.cpp = 1;
        out.width = raw.width as u32;
        out.height = raw.height as u32;
        let wl = &raw.whitelevel.0;
        out.white_count = wl.len().min(4) as u32;
        for (d, s) in out.white_level.iter_mut().zip(wl.iter()) {
            *d = *s as f32;
        }
        let bl = &raw.blacklevel;
        let black: Vec<f32> = bl.levels.iter().map(|r| r.n as f32 / r.d.max(1) as f32).collect();
        out.black_width = bl.width as u32;
        out.black_height = bl.height as u32;
        out.black_cpp = bl.cpp as u32;
        let pixels = match std::mem::replace(&mut raw.data, RawImageData::Integer(Vec::new())) {
            RawImageData::Integer(v) => Pixels::U16(v),
            RawImageData::Float(v) => Pixels::F32(v),
        };
        (pixels, black)
    } else {
        out.layout = GEAR_RAW_LAYOUT_LINEAR_RGB;
        out.cpp = 3;
        raw.apply_scaling().map_err(|e| Failure(GEAR_RAW_ERR_DECODE, format!("{}: scaling: {e}", path.display())))?;
        let data = match std::mem::replace(&mut raw.data, RawImageData::Integer(Vec::new())) {
            RawImageData::Float(v) => v,
            RawImageData::Integer(v) => v.into_iter().map(|x| x as f32).collect(),
        };
        let rgb = if linear_dng {
            out.width = raw.width as u32;
            out.height = raw.height as u32;
            data
        } else {
            let roi = library_crop(&raw);
            let pix = PixF32::new_with(data, raw.width, raw.height);
            let colors = raw.camera.plane_color.clone();
            let img = XTransMarkesteijnDemosaic::new_pass_1().demosaic(&pix, &cfa, &colors, roi);
            out.width = img.width as u32;
            out.height = img.height as u32;
            out.buffer_x = roi.p.x as u32;
            out.buffer_y = roi.p.y as u32;
            let mut v = Vec::with_capacity(img.data.len() * 3);
            for p in &img.data {
                v.extend_from_slice(p);
            }
            v
        };
        out.white_count = 3;
        out.white_level = [1.0, 1.0, 1.0, 1.0];
        out.black_width = 1;
        out.black_height = 1;
        out.black_cpp = 3;
        (Pixels::F32(rgb), vec![0.0; 3])
    };

    let expected = out.width as usize * out.height as usize * out.cpp as usize;
    let (ptr, len, ty) = match &pixels {
        Pixels::U16(v) => (v.as_ptr() as *const c_void, v.len(), GEAR_RAW_SAMPLE_U16),
        Pixels::F32(v) => (v.as_ptr() as *const c_void, v.len(), GEAR_RAW_SAMPLE_F32),
    };
    if len < expected {
        return Err(Failure(GEAR_RAW_ERR_DECODE, format!("{}: pixel buffer too short ({len} < {expected})", path.display())));
    }
    out.sample_type = ty;
    out.pixels = ptr;
    out.pixel_count = expected;
    out.black_count = black.len() as u32;
    out.black_levels = black.as_ptr();
    // Moving the Vecs into the box keeps their heap buffers (and the pointers above) valid.
    out.owner = Box::into_raw(Box::new(Owned { _pixels: pixels, _black: black })) as *mut c_void;
    Ok(())
}

/// Version of the C ABI implemented by this library.
#[no_mangle]
pub extern "C" fn gear_raw_abi_version() -> u32 {
    GEAR_RAW_ABI_VERSION
}

/// Decodes the RAW file at `path_utf8` (UTF-8, `path_len` bytes, no NUL needed) into `*out`.
/// Returns 0 on success; otherwise `*out` is zeroed and `gear_raw_last_error` has the message.
///
/// # Safety
/// `path_utf8` must point to `path_len` readable bytes and `out` to a writable `GearRawImage`.
#[no_mangle]
pub unsafe extern "C" fn gear_raw_decode(path_utf8: *const u8, path_len: usize, out: *mut GearRawImage) -> i32 {
    decode_into(path_utf8, path_len, out, false)
}

/// Like `gear_raw_decode`, but a 6 × 6 mosaic (X-Trans) is handed as decoded
/// (`GEAR_RAW_LAYOUT_CFA`, with its levels and its 36 colours), for the caller to demosaic.
/// Every other file gives what `gear_raw_decode` gives.
///
/// # Safety
/// As `gear_raw_decode`.
#[no_mangle]
pub unsafe extern "C" fn gear_raw_decode_mosaic(path_utf8: *const u8, path_len: usize, out: *mut GearRawImage) -> i32 {
    decode_into(path_utf8, path_len, out, true)
}

unsafe fn decode_into(path_utf8: *const u8, path_len: usize, out: *mut GearRawImage, keep_mosaic: bool) -> i32 {
    if out.is_null() {
        set_error("null output pointer");
        return GEAR_RAW_ERR_ARGUMENT;
    }
    out.write(GearRawImage::zeroed());
    let out = &mut *out;
    out.struct_size = std::mem::size_of::<GearRawImage>() as u32;
    if path_utf8.is_null() {
        set_error("null path");
        return GEAR_RAW_ERR_ARGUMENT;
    }
    let bytes = std::slice::from_raw_parts(path_utf8, path_len);
    let Ok(path) = std::str::from_utf8(bytes) else {
        set_error("path is not valid UTF-8");
        return GEAR_RAW_ERR_ARGUMENT;
    };
    let result = catch_unwind(AssertUnwindSafe(|| decode(Path::new(path), out, keep_mosaic)));
    let failure = match result {
        Ok(Ok(())) => {
            set_error("");
            return GEAR_RAW_OK;
        }
        Ok(Err(f)) => f,
        Err(p) => {
            let msg = p.downcast_ref::<&str>().map(|s| s.to_string()).or_else(|| p.downcast_ref::<String>().cloned()).unwrap_or_else(|| "unknown panic".into());
            Failure(GEAR_RAW_ERR_PANIC, format!("{path}: decoder panic: {msg}"))
        }
    };
    if !out.owner.is_null() {
        drop(Box::from_raw(out.owner as *mut Owned));
    }
    *out = GearRawImage::zeroed();
    out.struct_size = std::mem::size_of::<GearRawImage>() as u32;
    set_error(&failure.1);
    failure.0
}

/// Releases the buffers of an image filled by `gear_raw_decode` and zeroes it. Safe to call
/// twice or on a zeroed struct.
///
/// # Safety
/// `img` must be null or point to a `GearRawImage` filled by `gear_raw_decode`.
#[no_mangle]
pub unsafe extern "C" fn gear_raw_free(img: *mut GearRawImage) {
    if img.is_null() {
        return;
    }
    let img = &mut *img;
    if !img.owner.is_null() {
        drop(Box::from_raw(img.owner as *mut Owned));
    }
    *img = GearRawImage::zeroed();
}

/// Copies the last error of the calling thread into `buf` (UTF-8, NUL-terminated, truncated
/// to `len - 1` bytes). Returns the full message length in bytes (without NUL).
///
/// # Safety
/// `buf` must be null or point to `len` writable bytes.
#[no_mangle]
pub unsafe extern "C" fn gear_raw_last_error(buf: *mut u8, len: usize) -> usize {
    LAST_ERROR.with(|e| {
        let e = e.borrow();
        if !buf.is_null() && len > 0 {
            let n = e.len().min(len - 1);
            std::ptr::copy_nonoverlapping(e.as_ptr(), buf, n);
            *buf.add(n) = 0;
        }
        e.len()
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    /// The electronic shutter's model names are renamed to the leaf shutter's, every offset kept.
    #[test]
    fn the_electronic_shutter_is_known_by_its_back() {
        let buf = b"ad\0\0CFV 100C/Electronic Shutter\0H\0lad CFV 100C/Electronic Shutter\0\0".to_vec();
        let (fixed, shown) = known_names(&buf).unwrap();
        assert_eq!(fixed.len(), buf.len() + TAIL);
        assert!(fixed[buf.len()..].iter().all(|&c| c == 0));
        let names: Vec<&[u8]> = fixed.split(|&c| c == 0).filter(|s| !s.is_empty()).collect();
        assert_eq!(names, [&b"ad"[..], b"CFV 100C/907X", b"H", b"lad CFV 100C/907X"]);
        assert_eq!(shown, None);
        assert!(known_names(b"CFV 100C/907X\0").is_none());
    }

    /// The X1D II's name in a file written again by the maker's software is read as the H5D-50c's,
    /// and the X1D II is the model shown.
    #[test]
    fn a_rewritten_x1d_ii_is_read_as_its_sensor() {
        let buf = b"MM\0\0Hasselblad X1DM2-50c\0X1D II 50C\0".to_vec();
        let (fixed, shown) = known_names(&buf).unwrap();
        assert_eq!(fixed.len(), buf.len() + TAIL);
        let names: Vec<&[u8]> = fixed.split(|&c| c == 0).filter(|s| !s.is_empty()).collect();
        assert_eq!(names, [&b"MM"[..], b"Hasselblad H5D-50c", b"X1D II 50C"]);
        assert_eq!(shown, Some("X1D II 50C"));
    }

    /// A real X1D II 50C file written again by the maker's software opens, its crop that of the
    /// camera (env GEAR_RAW_TEST_X1D2_FFF: its path).
    #[test]
    #[ignore]
    fn a_rewritten_x1d_ii_opens() {
        let path = std::env::var("GEAR_RAW_TEST_X1D2_FFF").expect("GEAR_RAW_TEST_X1D2_FFF");
        let mut out = GearRawImage::zeroed();
        decode(Path::new(&path), &mut out, false).map_err(|f| f.1).unwrap();
        let model = String::from_utf8_lossy(&out.clean_model).trim_end_matches('\0').to_string();
        println!("{} x {}, crop {:?}, {model}", out.raw_width, out.raw_height, out.crop_area);
        assert_eq!(model, "X1D II 50C");
        assert_eq!((out.raw_width, out.raw_height), (8384, 6304));
    }

    /// A real CFV 100C file taken with the electronic shutter opens (env GEAR_RAW_TEST_CFV: its path).
    #[test]
    #[ignore]
    fn a_cfv_with_its_electronic_shutter_opens() {
        let path = std::env::var("GEAR_RAW_TEST_CFV").expect("GEAR_RAW_TEST_CFV");
        let mut out = GearRawImage::zeroed();
        decode(Path::new(&path), &mut out, false).map_err(|f| f.1).unwrap();
        let model = String::from_utf8_lossy(&out.clean_model).trim_end_matches('\0').to_string();
        println!("{} x {}, {model}", out.raw_width, out.raw_height);
        assert!(out.raw_width > 10_000 && model.contains("CFV 100C"));
    }
}
