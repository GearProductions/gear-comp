//! DPX (SMPTE 268M) in pure Rust: reading of 8, 10, 12 and 16-bit RGB / RGBA / luma images
//! (both byte orders, 10 and 12-bit filled packing method A or B), and writing of 10-bit RGB
//! (method A, big-endian), the format labs and conform tools expect.
//!
//! Colour space of a read DPX, from its transfer characteristic: linear → ACEScg (what a Gear Comp
//! linear Write puts in it) or linear Rec.709 when the colorimetry says Rec.709, video
//! transfers → Rec.709 video, printing density / logarithmic (film scans, Cineon-style log) →
//! Sony S-Log3 / S-Gamut3.Cine, the closest curve Gear Comp has to Cineon log (black at code 95,
//! mid-grey about 0.6 stop lower than Cineon's; the Read's colour space menu overrides it),
//! user-defined → from the element description (sRGB, Adobe RGB, ACEScg), else sRGB.

use crate::image_io::{Decoded, InputSpace};
use anyhow::{anyhow, bail, Result};

/// Size of the standard headers (file, image, orientation, film, television), where the
/// image data of a written DPX starts.
pub const HEADER_SIZE: usize = 2048;

/// Transfer characteristic codes (image element, byte 21).
pub const TRANSFER_USER: u8 = 0;
pub const TRANSFER_PRINTING_DENSITY: u8 = 1;
pub const TRANSFER_LINEAR: u8 = 2;
pub const TRANSFER_LOG: u8 = 3;
pub const TRANSFER_REC709: u8 = 6;

/// Header fields Gear Comp uses.
#[derive(Clone, Debug, PartialEq)]
pub struct Header {
    pub big_endian: bool,
    pub width: u32,
    pub height: u32,
    pub orientation: u16,
    /// Image element descriptor: 50 RGB, 51 RGBA, 52 ABGR, 6 luma, 4 alpha…
    pub descriptor: u8,
    pub transfer: u8,
    pub colorimetric: u8,
    pub bits: u8,
    /// 0 packed, 1 filled method A (padding in the low bits), 2 filled method B (high bits).
    pub packing: u16,
    pub encoding: u16,
    pub data_offset: u32,
    pub eol_padding: u32,
    pub description: String,
    /// SMPTE time code (BCD hh:mm:ss:ff), if set.
    pub timecode: Option<u32>,
    /// Frame rate (television header, else film header), if set.
    pub fps: Option<f32>,
}

const UNDEF32: u32 = 0xFFFF_FFFF;

fn r32(b: &[u8], off: usize, be: bool) -> u32 {
    let a = [b[off], b[off + 1], b[off + 2], b[off + 3]];
    if be {
        u32::from_be_bytes(a)
    } else {
        u32::from_le_bytes(a)
    }
}

fn r16(b: &[u8], off: usize, be: bool) -> u16 {
    let a = [b[off], b[off + 1]];
    if be {
        u16::from_be_bytes(a)
    } else {
        u16::from_le_bytes(a)
    }
}

fn text(b: &[u8]) -> String {
    let end = b.iter().position(|&c| c == 0).unwrap_or(b.len());
    String::from_utf8_lossy(&b[..end]).trim().to_string()
}

fn fps_of(bits: u32) -> Option<f32> {
    let v = f32::from_bits(bits);
    (bits != UNDEF32 && v.is_finite() && v > 0.0 && v < 1000.0).then_some(v)
}

/// The header (the first 2048 bytes are enough).
pub fn header(b: &[u8]) -> Result<Header> {
    if b.len() < 1664 {
        bail!("DPX: file too short");
    }
    let be = match &b[0..4] {
        b"SDPX" => true,
        b"XPDS" => false,
        _ => bail!("not a DPX file (no SDPX signature)"),
    };
    let file_offset = r32(b, 4, be);
    let elem_offset = r32(b, 808, be);
    let data_offset = if elem_offset == 0 || elem_offset == UNDEF32 { file_offset } else { elem_offset };
    let tv = |off: usize| (b.len() >= off + 4).then(|| r32(b, off, be));
    let timecode = tv(1920).filter(|&t| t != UNDEF32);
    let fps = tv(1940).and_then(fps_of).or_else(|| tv(1724).and_then(fps_of));
    let eol = r32(b, 812, be);
    Ok(Header {
        big_endian: be,
        width: r32(b, 772, be),
        height: r32(b, 776, be),
        orientation: r16(b, 768, be),
        descriptor: b[800],
        transfer: b[801],
        colorimetric: b[802],
        bits: b[803],
        packing: r16(b, 804, be),
        encoding: r16(b, 806, be),
        data_offset,
        eol_padding: if eol == UNDEF32 { 0 } else { eol },
        description: text(&b[820..852]),
        timecode,
        fps,
    })
}

/// Input colour space a DPX declares (see the module notes).
pub fn space_of(h: &Header) -> InputSpace {
    let desc = h.description.to_ascii_lowercase();
    match h.transfer {
        TRANSFER_LINEAR if h.colorimetric == TRANSFER_REC709 => InputSpace::LinearRec709,
        TRANSFER_LINEAR => InputSpace::AcesCg,
        TRANSFER_PRINTING_DENSITY | TRANSFER_LOG => InputSpace::SonySLog3Cine,
        4..=10 => InputSpace::Rec709Video,
        _ if desc.contains("adobe rgb") => InputSpace::AdobeRgb,
        _ if desc.contains("acescg") => InputSpace::AcesCg,
        _ => InputSpace::Srgb,
    }
}

/// Components per pixel of a descriptor; None if Gear Comp cannot read it.
fn components(descriptor: u8) -> Option<usize> {
    match descriptor {
        50 => Some(3),
        51 | 52 => Some(4),
        // luma, alpha only, red / green / blue only: one grey component
        1..=4 | 6 => Some(1),
        _ => None,
    }
}

/// Decodes a DPX file's bytes: rgba as stored (0..1), straight alpha.
pub fn decode(b: &[u8]) -> Result<Decoded> {
    let h = header(b)?;
    let nc = components(h.descriptor).ok_or_else(|| anyhow!("DPX: unsupported image descriptor {}", h.descriptor))?;
    if h.encoding != 0 {
        bail!("DPX: run-length encoded data is not supported");
    }
    let (w, ht) = (h.width as usize, h.height as usize);
    if w == 0 || ht == 0 || w > 1 << 16 || ht > 1 << 16 {
        bail!("DPX: invalid size {w}x{ht}");
    }
    let bits = h.bits as u32;
    let be = h.big_endian;
    let per_line = w * nc;
    // bytes of one line, padded to 32 bits, plus the declared end-of-line padding
    let line_bytes = match (bits, h.packing) {
        (8, _) => per_line.div_ceil(4) * 4,
        (10, 1 | 2) => per_line.div_ceil(3) * 4,
        (12, 1 | 2) | (16, _) => (per_line * 2).div_ceil(4) * 4,
        (10 | 12, p) => bail!("DPX: {bits}-bit packing {p} (unfilled) is not supported"),
        (b, _) => bail!("DPX: {b}-bit samples are not supported"),
    } + h.eol_padding as usize;
    let start = h.data_offset as usize;
    // bytes the samples of one line take, without padding
    let needed = match bits {
        8 => per_line,
        10 => per_line.div_ceil(3) * 4,
        _ => per_line * 2,
    };
    // 8 / 16 bits written without line padding by some tools: the unpadded size then
    let line_bytes = if matches!(bits, 8 | 16) && b.len() < start + line_bytes * (ht - 1) + needed && b.len() >= start + needed * ht { needed } else { line_bytes };
    if b.len() < start + line_bytes * (ht - 1) + needed {
        bail!("DPX: truncated image data");
    }
    let max = ((1u32 << bits) - 1) as f32;
    let mut samples = vec![0u16; per_line];
    let mut rgba = vec![1f32; w * ht * 4];
    for y in 0..ht {
        let line = &b[start + y * line_bytes..];
        match bits {
            8 => samples.iter_mut().zip(line).for_each(|(s, v)| *s = *v as u16),
            10 => {
                let shift0 = if h.packing == 1 { 22 } else { 20 };
                for (k, s) in samples.iter_mut().enumerate() {
                    let word = r32(line, (k / 3) * 4, be);
                    *s = ((word >> (shift0 - 10 * (k % 3) as u32)) & 0x3FF) as u16;
                }
            }
            _ => {
                for (k, s) in samples.iter_mut().enumerate() {
                    let v = r16(line, k * 2, be);
                    *s = match (bits, h.packing) {
                        (12, 1) => v >> 4,
                        (12, _) => v & 0x0FFF,
                        _ => v,
                    };
                }
            }
        }
        // orientation 2: lines from the bottom
        let row = if h.orientation == 2 { ht - 1 - y } else { y };
        let out = &mut rgba[row * w * 4..(row + 1) * w * 4];
        for (x, p) in out.chunks_exact_mut(4).enumerate() {
            let s = &samples[x * nc..x * nc + nc];
            let v = |i: usize| s[i] as f32 / max;
            let px = match (nc, h.descriptor) {
                (1, _) => [v(0), v(0), v(0), 1.0],
                (3, _) => [v(0), v(1), v(2), 1.0],
                (_, 52) => [v(3), v(2), v(1), v(0)],
                _ => [v(0), v(1), v(2), v(3)],
            };
            p.copy_from_slice(&px);
        }
    }
    Ok(Decoded { width: w as u32, height: ht as u32, rgba, has_alpha: nc == 4, float: false, icc: None, space: Some(space_of(&h)) })
}

/// What a written DPX says about its image.
#[derive(Clone, Debug, Default)]
pub struct WriteInfo {
    pub transfer: u8,
    pub colorimetric: u8,
    /// Element description (32 bytes at most), e.g. the colour encoding.
    pub description: String,
    /// SMPTE time code, BCD hh:mm:ss:ff.
    pub timecode: Option<u32>,
    pub fps: Option<f32>,
    /// Frame number (film header "frame position").
    pub frame: Option<u32>,
    pub file_name: String,
    pub creator: String,
    pub project: String,
}

fn put(buf: &mut [u8], off: usize, v: &[u8]) {
    buf[off..off + v.len()].copy_from_slice(v);
}

fn put_text(buf: &mut [u8], off: usize, len: usize, s: &str) {
    // cut on a character boundary, always a terminating zero
    let mut end = s.len().min(len - 1);
    while !s.is_char_boundary(end) {
        end -= 1;
    }
    put(buf, off, &s.as_bytes()[..end]);
}

/// SMPTE BCD time code of hours, minutes, seconds, frames.
pub fn bcd_timecode(hours: u8, minutes: u8, seconds: u8, frame: u8) -> u32 {
    let bcd = |v: u8| (((v / 10) as u32) << 4) | (v % 10) as u32;
    (bcd(hours) << 24) | (bcd(minutes) << 16) | (bcd(seconds) << 8) | bcd(frame)
}

/// 10-bit RGB DPX, filled method A, big-endian, of an rgba image (alpha ignored), values
/// 0..1 (clamped). `rgba` has `w × h × 4` values, rows from the top.
pub fn encode_rgb10(w: u32, h: u32, rgba: &[f32], info: &WriteInfo) -> Result<Vec<u8>> {
    let n = w as usize * h as usize;
    if rgba.len() != n * 4 {
        bail!("DPX: {} values for {w}x{h}", rgba.len());
    }
    let size = HEADER_SIZE + n * 4;
    let mut out = vec![0u8; size];
    let be32 = |v: u32| v.to_be_bytes();
    let undef = be32(UNDEF32);
    // --- file header
    put(&mut out, 0, b"SDPX");
    put(&mut out, 4, &be32(HEADER_SIZE as u32));
    put(&mut out, 8, b"V2.0");
    put(&mut out, 16, &be32(size as u32));
    put(&mut out, 20, &be32(1)); // ditto key: new frame
    put(&mut out, 24, &be32(1664)); // generic header: file + image + orientation
    put(&mut out, 28, &be32(384)); // industry header: film + television
    put(&mut out, 32, &be32(0)); // no user data
    put_text(&mut out, 36, 100, &info.file_name);
    put_text(&mut out, 160, 100, &info.creator);
    put_text(&mut out, 260, 200, &info.project);
    put(&mut out, 660, &undef); // not encrypted
    // --- image header
    put(&mut out, 768, &0u16.to_be_bytes()); // left to right, top to bottom
    put(&mut out, 770, &1u16.to_be_bytes());
    put(&mut out, 772, &be32(w));
    put(&mut out, 776, &be32(h));
    put(&mut out, 780, &be32(0)); // unsigned
    put(&mut out, 784, &be32(0)); // reference low code
    put(&mut out, 788, &undef);
    put(&mut out, 792, &be32(1023)); // reference high code
    put(&mut out, 796, &undef);
    out[800] = 50; // RGB
    out[801] = info.transfer;
    out[802] = info.colorimetric;
    out[803] = 10;
    put(&mut out, 804, &1u16.to_be_bytes()); // filled, method A
    put(&mut out, 806, &0u16.to_be_bytes()); // no run-length encoding
    put(&mut out, 808, &be32(HEADER_SIZE as u32));
    put(&mut out, 812, &be32(0));
    put(&mut out, 816, &be32(0));
    put_text(&mut out, 820, 32, &info.description);
    // the 7 unused image elements: undefined
    for b in &mut out[852..1356] {
        *b = 0xFF;
    }
    // --- orientation header: offsets and centres undefined, original size, square pixels
    for b in &mut out[1408..1424] {
        *b = 0xFF;
    }
    put(&mut out, 1424, &be32(w));
    put(&mut out, 1428, &be32(h));
    put(&mut out, 1628, &be32(1));
    put(&mut out, 1632, &be32(1));
    // --- film header: frame position, frame rate
    put(&mut out, 1712, &info.frame.map_or(undef, be32));
    put(&mut out, 1716, &undef);
    put(&mut out, 1720, &undef);
    put(&mut out, 1724, &info.fps.map_or(undef, |f| be32(f.to_bits())));
    put(&mut out, 1728, &undef);
    // --- television header: time code, frame rate
    put(&mut out, 1920, &info.timecode.map_or(undef, be32));
    put(&mut out, 1924, &undef);
    for b in &mut out[1928..1932] {
        *b = 0xFF;
    }
    for off in (1932..1972).step_by(4) {
        put(&mut out, off, &undef);
    }
    put(&mut out, 1940, &info.fps.map_or(undef, |f| be32(f.to_bits())));
    // --- pixels: one 32-bit word per pixel, R in the high bits
    use rayon::prelude::*;
    let q = |v: f32| ((v.clamp(0.0, 1.0) * 1023.0 + 0.5) as u32).min(1023);
    out[HEADER_SIZE..].par_chunks_mut(4).zip(rgba.par_chunks(4)).for_each(|(o, p)| {
        o.copy_from_slice(&((q(p[0]) << 22) | (q(p[1]) << 12) | (q(p[2]) << 2)).to_be_bytes());
    });
    Ok(out)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn gradient(w: u32, h: u32) -> Vec<f32> {
        (0..w * h).flat_map(|i| [(i % w) as f32 / (w - 1) as f32, (i / w) as f32 / (h - 1) as f32, 0.37, 1.0]).collect()
    }

    /// A written DPX is read back within 10-bit precision, with its header fields.
    #[test]
    fn round_trip_10_bits() {
        let (w, h) = (37, 11);
        let img = gradient(w, h);
        let info = WriteInfo {
            transfer: TRANSFER_REC709,
            colorimetric: TRANSFER_REC709,
            description: "Rec.1886 Rec.709 - Display".into(),
            timecode: Some(bcd_timecode(10, 0, 41, 17)),
            fps: Some(25.0),
            frame: Some(1017),
            ..Default::default()
        };
        let bytes = encode_rgb10(w, h, &img, &info).unwrap();
        assert_eq!(bytes.len(), HEADER_SIZE + (w * h * 4) as usize);
        let hd = header(&bytes).unwrap();
        assert!(hd.big_endian);
        assert_eq!((hd.width, hd.height, hd.bits, hd.descriptor, hd.packing), (w, h, 10, 50, 1));
        assert_eq!(hd.timecode, Some(0x1000_4117));
        assert_eq!(hd.fps, Some(25.0));
        assert_eq!(hd.description, "Rec.1886 Rec.709 - Display");
        assert_eq!(space_of(&hd), InputSpace::Rec709Video);
        let d = decode(&bytes).unwrap();
        assert_eq!((d.width, d.height, d.has_alpha), (w, h, false));
        let worst = d.rgba.iter().zip(&img).map(|(a, b)| (a - b).abs()).fold(0f32, f32::max);
        assert!(worst <= 0.5 / 1023.0 + 1e-6, "difference {worst}");
    }

    /// Little-endian, method B, RGBA 10 bits crossing words, 16-bit ABGR, 8-bit luma, bottom-up.
    #[test]
    fn other_layouts() {
        // header of a 2x2 image, given byte order and element fields
        let make = |be: bool, desc: u8, bits: u8, packing: u16, orientation: u16, data: &[u8]| {
            let mut b = vec![0u8; HEADER_SIZE];
            let w32 = |v: u32| if be { v.to_be_bytes() } else { v.to_le_bytes() };
            let w16 = |v: u16| if be { v.to_be_bytes() } else { v.to_le_bytes() };
            put(&mut b, 0, if be { b"SDPX" } else { b"XPDS" });
            put(&mut b, 4, &w32(HEADER_SIZE as u32));
            put(&mut b, 768, &w16(orientation));
            put(&mut b, 772, &w32(2));
            put(&mut b, 776, &w32(2));
            b[800] = desc;
            b[801] = TRANSFER_LOG;
            b[803] = bits;
            put(&mut b, 804, &w16(packing));
            put(&mut b, 808, &w32(HEADER_SIZE as u32));
            b.extend_from_slice(data);
            b
        };
        // RGBA 10 bits method B little-endian: 8 samples per line → 3 words per line
        let vals: [u32; 16] = [0, 1023, 512, 1023, 100, 200, 300, 400, 10, 20, 30, 40, 1023, 0, 0, 1023];
        let mut data = Vec::new();
        for line in vals.chunks(8) {
            for word in line.chunks(3) {
                let mut v = 0u32;
                for (k, s) in word.iter().enumerate() {
                    v |= s << (20 - 10 * k as u32);
                }
                data.extend_from_slice(&v.to_le_bytes());
            }
        }
        let d = decode(&make(false, 51, 10, 2, 0, &data)).unwrap();
        assert!(d.has_alpha);
        assert_eq!(d.space, Some(InputSpace::SonySLog3Cine));
        let got: Vec<u32> = d.rgba.iter().map(|v| (v * 1023.0).round() as u32).collect();
        assert_eq!(got, vals.to_vec());
        // ABGR 16 bits big-endian, bottom-to-top
        let px = |a: u16, b: u16, g: u16, r: u16| [a, b, g, r].iter().flat_map(|v| v.to_be_bytes()).collect::<Vec<u8>>();
        let data: Vec<u8> = [px(65535, 0, 0, 65535), px(0, 65535, 0, 0), px(65535, 0, 65535, 0), px(32768, 1, 2, 3)].concat();
        let d = decode(&make(true, 52, 16, 0, 2, &data)).unwrap();
        // bottom line of the file = first row of the image
        assert_eq!(d.rgba[0..4], [0.0, 1.0, 0.0, 1.0]);
        assert_eq!(d.rgba[8..12], [1.0, 0.0, 0.0, 1.0]);
        assert_eq!(d.rgba[12..16], [0.0, 0.0, 1.0, 0.0]);
        // 8-bit luma, lines padded to 32 bits
        let d = decode(&make(true, 6, 8, 1, 0, &[0, 255, 0, 0, 51, 102, 0, 0])).unwrap();
        assert_eq!(d.rgba[4..8], [1.0, 1.0, 1.0, 1.0]);
        assert!((d.rgba[8] - 0.2).abs() < 1e-6);
        // 12 bits method A: value in the high 12 bits of each 16-bit word
        let data: Vec<u8> = [4095u16 << 4, 0, 2048 << 4, 1 << 4, 2 << 4, 3 << 4, 0, 0, 0, 4095 << 4, 4095 << 4, 4095 << 4].iter().flat_map(|v| v.to_be_bytes()).collect();
        let d = decode(&make(true, 50, 12, 1, 0, &data)).unwrap();
        assert_eq!(d.rgba[0], 1.0);
        assert!((d.rgba[2] - 2048.0 / 4095.0).abs() < 1e-6);
        assert_eq!(d.rgba[12..15], [1.0, 1.0, 1.0]);
        // not readable: packed 10 bits, wrong signature, truncated
        assert!(decode(&make(true, 50, 10, 0, 0, &[0; 16])).is_err());
        assert!(decode(&[0u8; 4096]).is_err());
        assert!(decode(&make(true, 50, 10, 1, 0, &[0; 8])).is_err());
    }
}
