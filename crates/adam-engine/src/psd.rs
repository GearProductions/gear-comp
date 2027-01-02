//! Photoshop PSD / PSB in pure Rust: reading of the flattened image the file stores next to
//! its layers (the "composite"), not of the layers themselves.
//!
//! Photoshop writes a real composite only when "Maximize compatibility" is on (the default);
//! without it the composite is a blank placeholder, and the file is refused with a message that
//! says how to save it again.
//!
//! Colour modes: bitmap, greyscale, duotone (read as its greyscale base, as the format
//! intends), indexed, RGB and CMYK (converted without a profile, as a simple ink model).
//! Depths 1, 8, 16 and 32 bits (32 bits: floating point, linear). Raw, run-length (PackBits),
//! zip and zip-with-prediction data. Transparency: the merged image's own alpha, the first extra
//! channel when the file says the merged image is transparent; the other extra channels are
//! saved selections and are left out. Colour space: from the embedded ICC profile (RGB),
//! else sRGB; float files: linear Rec.709.

use crate::image_io::{Decoded, Packed};
use anyhow::{anyhow, bail, Result};

pub(crate) mod layers;
pub mod adjust;
pub mod descriptor;
pub mod icc;
pub mod paths;
pub mod write;
pub use adjust::{Adjustment, LevelsChannel};
pub use layers::{blend_key, blend_name, compose, compose_skipping, ColorOverlay, DropShadow, layer_alone, layers, layers_of_file, thumbnails, LayerInfo, NoPixels, Pixels, PsdView, Thumb};

/// Header fields Gear Comp uses.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Header {
    /// PSB (large document format): longer lengths in a few places.
    pub big: bool,
    pub channels: usize,
    pub width: u32,
    pub height: u32,
    pub depth: u16,
    pub mode: u16,
}

impl Header {
    /// The most bytes a blank layer channel (no pixel data at all) is allocated at: a few times
    /// the document's own plane, and at least 64 MB. A blank channel past it is not allocated
    /// (it comes back empty, and its layer draws nothing), never an error.
    pub(crate) fn blank_cap(&self) -> usize {
        let plane = (self.width as usize).saturating_mul(self.height as usize).saturating_mul((self.depth as usize / 8).max(1));
        plane.saturating_mul(4).max(1 << 26)
    }
}

const MODE_BITMAP: u16 = 0;
const MODE_GRAY: u16 = 1;
const MODE_INDEXED: u16 = 2;
const MODE_RGB: u16 = 3;
const MODE_CMYK: u16 = 4;
const MODE_MULTICHANNEL: u16 = 7;
const MODE_DUOTONE: u16 = 8;
const MODE_LAB: u16 = 9;

/// Image resource ids.
const RES_ICC: u16 = 1039;
const RES_VERSION: u16 = 1057;
const RES_GLOBAL_ANGLE: u16 = 1037;

struct Reader<'a> {
    b: &'a [u8],
    at: usize,
}

impl<'a> Reader<'a> {
    fn take(&mut self, n: usize) -> Result<&'a [u8]> {
        let end = self.at.checked_add(n).filter(|e| *e <= self.b.len()).ok_or_else(|| anyhow!("PSD: file is truncated"))?;
        let s = &self.b[self.at..end];
        self.at = end;
        Ok(s)
    }
    fn u8(&mut self) -> Result<u8> {
        Ok(self.take(1)?[0])
    }
    fn u16(&mut self) -> Result<u16> {
        let s = self.take(2)?;
        Ok(u16::from_be_bytes([s[0], s[1]]))
    }
    fn u32(&mut self) -> Result<u32> {
        let s = self.take(4)?;
        Ok(u32::from_be_bytes([s[0], s[1], s[2], s[3]]))
    }
    fn u64(&mut self) -> Result<u64> {
        let s = self.take(8)?;
        Ok(u64::from_be_bytes(s.try_into().unwrap()))
    }
    /// A section length: 4 bytes, 8 in a PSB where `wide`.
    fn len(&mut self, wide: bool) -> Result<usize> {
        Ok(if wide { self.u64()? as usize } else { self.u32()? as usize })
    }
}

/// The 26-byte file header.
pub fn header(b: &[u8]) -> Result<Header> {
    let mut r = Reader { b, at: 0 };
    if r.take(4).ok() != Some(b"8BPS".as_slice()) {
        bail!("not a PSD file");
    }
    let big = match r.u16()? {
        1 => false,
        2 => true,
        v => bail!("PSD: unknown version {v}"),
    };
    r.take(6)?;
    let channels = r.u16()? as usize;
    let height = r.u32()?;
    let width = r.u32()?;
    let depth = r.u16()?;
    let mode = r.u16()?;
    if !matches!(depth, 1 | 8 | 16 | 32) {
        bail!("PSD: unsupported bit depth {depth}");
    }
    if width == 0 || height == 0 || channels == 0 {
        bail!("PSD: empty image");
    }
    Ok(Header { big, channels, width, height, depth, mode })
}

/// Per-channel bit depth for the file information ("8 bits", "float 32 bits"…).
pub fn bits_label(h: &Header) -> String {
    match h.depth {
        32 => "float 32 bits".into(),
        1 => "1 bit".into(),
        d => format!("{d} bits"),
    }
}

/// Keys of the tagged blocks whose length takes 8 bytes in a PSB.
fn long_key(key: &[u8]) -> bool {
    matches!(key, b"LMsk" | b"Lr16" | b"Lr32" | b"Layr" | b"Mt16" | b"Mt32" | b"Mtrn" | b"Alph" | b"FMsk" | b"lnk2" | b"FEid" | b"FXid" | b"PxSD")
}

/// Moves `r` to the next tagged block's signature ("8BIM" / "8B64"), past up to 3 padding bytes
/// (writers pad blocks to 2 or 4 bytes, not always counted in the length). False: none.
fn to_signature(r: &mut Reader) -> bool {
    for _ in 0..4 {
        match r.b.get(r.at..r.at + 4) {
            Some(b"8BIM") | Some(b"8B64") => return true,
            Some(_) => r.at += 1,
            None => return false,
        }
    }
    false
}

/// The layer info of the layer section `sec`, from its layer count on: the section's own, or for
/// 16 and 32-bit files the tagged block ("Lr16" / "Lr32") they keep it in. Cut short when `sec`
/// is (the start of a file being read in parts). Empty: no layers.
fn layer_info(sec: &[u8], big: bool) -> &[u8] {
    let mut r = Reader { b: sec, at: 0 };
    let Ok(n) = r.len(big) else { return &[] };
    if n >= 2 {
        return &sec[r.at..r.at.saturating_add(n).min(sec.len())];
    }
    // tagged blocks: after the layer info (empty here) and the global layer mask info
    let Ok(mask) = r.u32() else { return &[] };
    if r.take(mask as usize).is_err() {
        return &[];
    }
    while to_signature(&mut r) {
        r.at += 4;
        let Ok(key) = r.take(4) else { break };
        let Ok(n) = r.len(big && long_key(key)) else { break };
        if matches!(key, b"Lr16" | b"Lr32" | b"Layr") && n >= 2 {
            return &sec[r.at..r.at.saturating_add(n).min(sec.len())];
        }
        if r.take(n).is_err() {
            break;
        }
    }
    &[]
}

/// Number of layers the layer section declares; negative: the merged image's first extra
/// channel is its transparency.
fn layer_count(sec: &[u8], big: bool) -> i16 {
    layer_info(sec, big).get(..2).map(|c| i16::from_be_bytes([c[0], c[1]])).unwrap_or(0)
}

/// The parts of a file before the composite data.
struct Sections<'a> {
    h: Header,
    colour_data: &'a [u8],
    icc: Option<Vec<u8>>,
    /// False: saved without "Maximize compatibility", the composite is a placeholder.
    real_merged: bool,
    /// The document's global light angle (degrees), used by the layer styles that follow it.
    global_angle: f32,
    /// The layer and mask section (cut short if `b` is), and where it starts.
    layers: &'a [u8],
    layers_at: usize,
    /// Where the composite data starts.
    image_at: usize,
}

/// `b`: the file, or its start when `partial` (the layer section is then what `b` holds of it).
fn sections(b: &[u8], partial: bool) -> Result<Sections<'_>> {
    let h = header(b)?;
    let mut r = Reader { b, at: 26 };
    let colour_data_len = r.u32()? as usize;
    let colour_data = r.take(colour_data_len)?;
    // image resources: the ICC profile, and whether the composite is real
    let res_len = r.u32()? as usize;
    let mut res = Reader { b: r.take(res_len)?, at: 0 };
    let (mut icc, mut real_merged, mut global_angle) = (None, true, 120.0);
    while res.at + 12 <= res.b.len() {
        if res.take(4)? != b"8BIM" {
            break;
        }
        let id = res.u16()?;
        // Pascal name, padded to an even size (length byte included)
        let name = res.u8()? as usize;
        res.take(name + (name + 1) % 2)?;
        let n = res.u32()? as usize;
        let data = res.take(n)?;
        res.take(n % 2).ok();
        match id {
            RES_ICC => icc = Some(data.to_vec()),
            // version info: 4-byte version, then "has real merged data"
            RES_VERSION if data.len() >= 5 => real_merged = data[4] != 0,
            RES_GLOBAL_ANGLE if data.len() >= 4 => global_angle = i32::from_be_bytes(data[..4].try_into().unwrap()) as f32,
            _ => {}
        }
    }
    let layer_len = r.len(h.big)?;
    let at = r.at;
    // (A PSB's lengths are 64 bits: a damaged one's overflowed the sums.)
    let end = at.saturating_add(layer_len);
    let layers = if partial { &b[at..end.min(b.len())] } else { r.take(layer_len)? };
    Ok(Sections { h, colour_data, icc, real_merged, global_angle, layers, layers_at: at, image_at: end })
}

/// Each image resource of `b` (a file, or its start): `f(id, name, data)`.
pub(crate) fn each_resource(b: &[u8], mut f: impl FnMut(u16, &[u8], &[u8])) -> Result<()> {
    header(b)?;
    let mut r = Reader { b, at: 26 };
    let colour_data_len = r.u32()? as usize;
    r.take(colour_data_len)?;
    let res_len = r.u32()? as usize;
    let mut res = Reader { b: r.take(res_len)?, at: 0 };
    while res.at + 12 <= res.b.len() {
        if res.take(4)? != b"8BIM" {
            break;
        }
        let id = res.u16()?;
        let nl = res.u8()? as usize;
        let name = &res.take(nl + (nl + 1) % 2)?[..nl];
        let n = res.u32()? as usize;
        let data = res.take(n)?;
        res.take(n % 2).ok();
        f(id, name, data);
    }
    Ok(())
}

/// PackBits run-length decoding of one row into `out` (its exact size).
fn unpack_bits(src: &[u8], out: &mut [u8]) -> Result<()> {
    let (mut i, mut o) = (0, 0);
    while o < out.len() {
        let n = *src.get(i).ok_or_else(|| anyhow!("PSD: run-length data is truncated"))? as i8;
        i += 1;
        if n >= 0 {
            let k = n as usize + 1;
            let s = src.get(i..i + k).ok_or_else(|| anyhow!("PSD: run-length data is truncated"))?;
            out.get_mut(o..o + k).ok_or_else(|| anyhow!("PSD: run-length row is too long"))?.copy_from_slice(s);
            i += k;
            o += k;
        } else if n != -128 {
            let k = 1 - n as isize;
            let v = *src.get(i).ok_or_else(|| anyhow!("PSD: run-length data is truncated"))?;
            out.get_mut(o..o + k as usize).ok_or_else(|| anyhow!("PSD: run-length row is too long"))?.fill(v);
            i += 1;
            o += k as usize;
        }
    }
    Ok(())
}

/// Undoes zip-with-prediction on one channel plane (rows of `row` bytes): deltas per sample for
/// 8 and 16 bits; 32 bits: deltas over the row's bytes, stored one byte plane after another.
fn unpredict(plane: &mut [u8], row: usize, w: usize, depth: u16) {
    for r in plane.chunks_exact_mut(row) {
        match depth {
            16 => {
                let mut prev = 0u16;
                for s in r.chunks_exact_mut(2) {
                    prev = prev.wrapping_add(u16::from_be_bytes([s[0], s[1]]));
                    s.copy_from_slice(&prev.to_be_bytes());
                }
            }
            32 => {
                for i in 1..r.len() {
                    r[i] = r[i].wrapping_add(r[i - 1]);
                }
                let planes = r.to_vec();
                for x in 0..w {
                    for k in 0..4 {
                        r[x * 4 + k] = planes[k * w + x];
                    }
                }
            }
            _ => {
                for i in 1..r.len() {
                    r[i] = r[i].wrapping_add(r[i - 1]);
                }
            }
        }
    }
}

/// `f` of the start of a file, read further while `f` finds it cut short (the parts before the
/// pixels: a few MB of a file of several GB).
fn from_start<T>(path: &std::path::Path, f: impl Fn(&[u8]) -> Result<T>) -> Result<T> {
    use std::io::Read;
    let mut n: u64 = 4 << 20;
    loop {
        let mut b = Vec::new();
        std::fs::File::open(path)?.take(n).read_to_end(&mut b)?;
        match f(&b) {
            Err(e) if b.len() as u64 == n && e.to_string().contains("truncated") => n *= 4,
            r => return r,
        }
    }
}

/// The file without its layers' pixels, for its flattened image: everything before the layer
/// section, a layer section holding only the layer count (its sign tells whether the flattened
/// image has transparency), then the flattened image. A layered PSB of 12 GB is read as the
/// 3.6 GB of its flattened image.
pub fn read_flat(path: &std::path::Path) -> Result<Vec<u8>> {
    use std::io::{Read, Seek, SeekFrom};
    let (head, wide, count, image_at) = from_start(path, |b| {
        let s = sections(b, true)?;
        let wide = if s.h.big { 8 } else { 4 };
        Ok((s.layers_at - wide, wide, layer_count(s.layers, s.h.big), s.image_at))
    })?;
    let mut f = std::fs::File::open(path)?;
    let size = f.metadata()?.len() as usize;
    let mut out = Vec::with_capacity(head + 2 * wide + 2 + size.saturating_sub(image_at));
    (&mut f).take(head as u64).read_to_end(&mut out)?;
    let field = |n: usize| if wide == 8 { (n as u64).to_be_bytes().to_vec() } else { (n as u32).to_be_bytes().to_vec() };
    out.extend(field(wide + 2));
    out.extend(field(2));
    out.extend(count.to_be_bytes());
    f.seek(SeekFrom::Start(image_at as u64))?;
    f.read_to_end(&mut out)?;
    Ok(out)
}

/// Size and colour space of a file (as `decode` finds them), from its header and image
/// resources only.
pub fn info_of_file(path: &std::path::Path) -> Result<(u32, u32, Option<crate::image_io::InputSpace>)> {
    let len = std::fs::metadata(path)?.len() as usize;
    from_start(path, |b| {
        let s = sections(b, true)?;
        // a size its image data cannot make (a damaged file) is not given: a Read opened at it asked
        // a render for the whole image at once
        canvas_from_data(&s.h, len.saturating_sub(s.image_at))?;
        let icc = s.icc.filter(|_| s.h.mode == MODE_RGB);
        Ok((s.h.width, s.h.height, Some(crate::image_io::space_from_icc(icc.as_deref(), s.h.depth == 32))))
    })
}

/// Colour channels of a mode (1, 3 or 4).
fn colour_count(mode: u16) -> Result<usize> {
    Ok(match mode {
        MODE_BITMAP | MODE_GRAY | MODE_DUOTONE | MODE_INDEXED => 1,
        MODE_RGB => 3,
        MODE_CMYK => 4,
        MODE_LAB => bail!("PSD: Lab colour mode is not supported (convert the image to RGB)"),
        MODE_MULTICHANNEL => bail!("PSD: multichannel mode is not supported (convert the image to RGB)"),
        m => bail!("PSD: unsupported colour mode {m}"),
    })
}

/// The composite as stored: one plane per channel.
struct Composite<'a> {
    h: Header,
    data: Vec<u8>,
    row: usize,
    plane_len: usize,
    palette: &'a [u8],
    icc: Option<Vec<u8>>,
    /// Colour channels of the mode (1, 3 or 4), before the extra ones.
    colours: usize,
    has_alpha: bool,
}

/// The bytes of the document's image (every channel) when its image data, `data` bytes, can make
/// them: as for a layer's channel, no more than about a thousand bytes from one of the file's.
/// Every PSD holds a whole image there (a placeholder without "Maximize compatibility", run-length
/// compressed), so a size past that is a damaged file.
fn canvas_from_data(h: &Header, data: usize) -> Result<usize> {
    let (w, ht) = (h.width as usize, h.height as usize);
    let row = match h.depth {
        1 => w.div_ceil(8),
        d => w * d as usize / 8,
    };
    let total = row.checked_mul(ht).and_then(|p| p.checked_mul(h.channels)).ok_or_else(|| anyhow!("PSD: image is too big"))?;
    if total > data.saturating_mul(1100).max(1 << 16) {
        bail!("PSD: a {w} x {ht} image from {data} bytes of data (a damaged file)");
    }
    Ok(total)
}

fn composite(b: &[u8]) -> Result<Composite<'_>> {
    let Sections { h, colour_data, icc, real_merged, layers, image_at, .. } = sections(b, false)?;
    if !real_merged {
        bail!("PSD: this file was saved without \"Maximize compatibility\", so it holds no flattened image (save it again with the option on)");
    }
    let mut r = Reader { b, at: image_at };
    let merged_alpha = layer_count(layers, h.big) < 0;

    // composite data: one plane per channel
    let (w, ht) = (h.width as usize, h.height as usize);
    let row = match h.depth {
        1 => w.div_ceil(8),
        d => w * d as usize / 8,
    };
    let plane_len = row * ht;
    let total = canvas_from_data(&h, b.len().saturating_sub(image_at))?;
    let comp = r.u16()?;
    let mut data = vec![0u8; total];
    match comp {
        0 => data.copy_from_slice(r.take(total)?),
        1 => {
            let rows = ht * h.channels;
            let mut counts = Vec::with_capacity(rows);
            for _ in 0..rows {
                counts.push(if h.big { r.u32()? as usize } else { r.u16()? as usize });
            }
            for (k, out) in data.chunks_exact_mut(row).enumerate() {
                unpack_bits(r.take(counts[k])?, out)?;
            }
        }
        2 | 3 => {
            use std::io::Read;
            let rest = &b[r.at..];
            flate2::read::ZlibDecoder::new(rest).read_exact(&mut data).map_err(|e| anyhow!("PSD: zip data: {e}"))?;
            if comp == 3 {
                for p in data.chunks_exact_mut(plane_len) {
                    unpredict(p, row, w, h.depth);
                }
            }
        }
        c => bail!("PSD: unknown compression {c}"),
    }

    let colours = colour_count(h.mode)?;
    if h.channels < colours {
        bail!("PSD: {} channels for a colour mode that needs {colours}", h.channels);
    }
    if h.mode == MODE_INDEXED && (h.depth != 8 || colour_data.len() < 768) {
        bail!("PSD: indexed image without its palette");
    }
    let has_alpha = merged_alpha && h.channels > colours;
    // a CMYK profile says nothing about the RGB values Gear Comp makes of it
    let icc = icc.filter(|_| h.mode == MODE_RGB);
    Ok(Composite { h, data, row, plane_len, palette: colour_data, icc, colours, has_alpha })
}

/// What `decode_packed` keeps as stored: greyscale or RGB at 8 or 16 bits.
pub fn packable(h: &Header) -> bool {
    matches!(h.depth, 8 | 16) && matches!(h.mode, MODE_GRAY | MODE_DUOTONE | MODE_RGB)
}

/// Greyscale or RGB at 8 or 16 bits as stored (see `Packed`), interleaved from the planes: half
/// or a quarter of the memory of `decode`'s float pixels, which counts with Photoshop's big
/// documents. None for the other modes and depths (use `decode`).
pub fn decode_packed(b: &[u8]) -> Result<Option<Packed>> {
    let h = header(b)?;
    if !packable(&h) {
        return Ok(None);
    }
    let c = composite(b)?;
    let samples = c.colours + c.has_alpha as usize;
    let bps = h.depth as usize / 8;
    let n = h.width as usize * h.height as usize;
    let mut buf = vec![0u8; n * samples * bps];
    for k in 0..samples {
        let plane = &c.data[k * c.plane_len..(k + 1) * c.plane_len];
        for (dst, src) in buf.chunks_exact_mut(samples * bps).zip(plane.chunks_exact(bps)) {
            dst[k * bps..(k + 1) * bps].copy_from_slice(src);
        }
    }
    Ok(Some(Packed { width: h.width, height: h.height, samples, sixteen: bps == 2, buf, icc: c.icc, space: None }))
}

pub fn decode(b: &[u8]) -> Result<Decoded> {
    let Composite { h, data, row, plane_len, palette: colour_data, icc, colours, has_alpha } = composite(b)?;
    let (w, ht) = (h.width as usize, h.height as usize);
    let n = w * ht;
    let plane = |c: usize| &data[c * plane_len..(c + 1) * plane_len];
    // value of pixel i of channel c, 0..1 (float: as stored)
    let get = |c: usize, i: usize| -> f32 {
        let p = plane(c);
        match h.depth {
            1 => {
                let (y, x) = (i / w, i % w);
                // 1: black
                if p[y * row + x / 8] & (0x80 >> (x % 8)) != 0 { 0.0 } else { 1.0 }
            }
            8 => p[i] as f32 / 255.0,
            16 => u16::from_be_bytes([p[i * 2], p[i * 2 + 1]]) as f32 / 65535.0,
            _ => f32::from_be_bytes(p[i * 4..i * 4 + 4].try_into().unwrap()),
        }
    };
    let mut rgba = vec![1f32; n * 4];
    for (i, px) in rgba.chunks_exact_mut(4).enumerate() {
        let (r, g, bl) = match h.mode {
            MODE_RGB => (get(0, i), get(1, i), get(2, i)),
            MODE_INDEXED => {
                let k = plane(0)[i] as usize;
                let pal = |c: usize| colour_data[c * 256 + k] as f32 / 255.0;
                (pal(0), pal(1), pal(2))
            }
            // stored as 1 - ink: white paper is 1
            MODE_CMYK => {
                let k = get(3, i);
                (get(0, i) * k, get(1, i) * k, get(2, i) * k)
            }
            _ => {
                let v = get(0, i);
                (v, v, v)
            }
        };
        let a = if has_alpha { get(colours, i) } else { 1.0 };
        px.copy_from_slice(&[r, g, bl, a]);
    }
    Ok(Decoded { width: h.width, height: h.height, rgba, has_alpha, float: h.depth == 32, icc, space: None })
}

#[cfg(test)]
pub(crate) mod tests {
    use super::*;

    /// A PSD (or PSB with `big`): header, resources, layer section and composite data as given.
    pub(crate) fn psd(big: bool, channels: u16, w: u32, h: u32, depth: u16, mode: u16, resources: &[u8], layers: &[u8], image: &[u8]) -> Vec<u8> {
        let mut b = b"8BPS".to_vec();
        b.extend((if big { 2u16 } else { 1 }).to_be_bytes());
        b.extend([0; 6]);
        b.extend(channels.to_be_bytes());
        b.extend(h.to_be_bytes());
        b.extend(w.to_be_bytes());
        b.extend(depth.to_be_bytes());
        b.extend(mode.to_be_bytes());
        b.extend(0u32.to_be_bytes());
        b.extend((resources.len() as u32).to_be_bytes());
        b.extend(resources);
        if big {
            b.extend((layers.len() as u64).to_be_bytes());
        } else {
            b.extend((layers.len() as u32).to_be_bytes());
        }
        b.extend(layers);
        b.extend(image);
        b
    }

    fn resource(id: u16, data: &[u8]) -> Vec<u8> {
        let mut b = b"8BIM".to_vec();
        b.extend(id.to_be_bytes());
        b.extend([0, 0]);
        b.extend((data.len() as u32).to_be_bytes());
        b.extend(data);
        if data.len() % 2 == 1 {
            b.push(0);
        }
        b
    }

    #[test]
    fn a_damaged_image_size_is_an_error_not_a_crash() {
        // a PSB of 300000 x 300000 with two bytes of image data: refused, not 270 GB asked for
        let b = psd(true, 3, 300_000, 300_000, 8, MODE_RGB, &[], &[0; 8], &[0, 0]);
        let e = decode(&b).err().expect("refused");
        assert!(e.to_string().contains("damaged"), "{e}");
    }

    #[test]
    fn a_flattened_rgb_image_is_read() {
        // 2 × 1, raw, 8 bits: red, then green
        let img = [&0u16.to_be_bytes()[..], &[255, 0], &[0, 255], &[0, 0]].concat();
        let d = decode(&psd(false, 3, 2, 1, 8, MODE_RGB, &[], &[], &img)).unwrap();
        assert_eq!((d.width, d.height, d.has_alpha, d.float), (2, 1, false, false));
        assert_eq!(d.rgba, vec![1.0, 0.0, 0.0, 1.0, 0.0, 1.0, 0.0, 1.0]);
    }

    #[test]
    fn run_length_rows_and_the_merged_alpha_are_read() {
        // 3 × 1 RGBA, PackBits: a run of 3 per channel; the layer count is negative: the 4th
        // channel is the merged transparency
        let mut img = 1u16.to_be_bytes().to_vec();
        for _ in 0..4 {
            img.extend(2u16.to_be_bytes());
        }
        for v in [200u8, 100, 50, 128] {
            img.extend([(-2i8) as u8, v]);
        }
        let mut layers = 2u32.to_be_bytes().to_vec();
        layers.extend((-1i16).to_be_bytes());
        let d = decode(&psd(false, 4, 3, 1, 8, MODE_RGB, &[], &layers, &img)).unwrap();
        assert!(d.has_alpha);
        assert_eq!(&d.rgba[8..12], &[200.0 / 255.0, 100.0 / 255.0, 50.0 / 255.0, 128.0 / 255.0]);

        // same file without the negative count: the 4th channel is a saved selection
        let d = decode(&psd(false, 4, 3, 1, 8, MODE_RGB, &[], &[], &img)).unwrap();
        assert!(!d.has_alpha);
        assert_eq!(d.rgba[3], 1.0);
    }

    #[test]
    fn the_packed_pixels_match_the_decoded_ones() {
        let mut img = 0u16.to_be_bytes().to_vec();
        for v in [1000u16, 2000, 3000, 40000, 50000, 60000, 7, 8] {
            img.extend(v.to_be_bytes());
        }
        let mut layers = 2u32.to_be_bytes().to_vec();
        layers.extend((-1i16).to_be_bytes());
        let f = psd(false, 4, 2, 1, 16, MODE_RGB, &[], &layers, &img);
        let (p, d) = (decode_packed(&f).unwrap().unwrap(), decode(&f).unwrap());
        assert_eq!((p.samples, p.sixteen, p.has_alpha()), (4, true, true));
        let mut out = vec![0f32; 8];
        p.span(0, 0, &mut out);
        assert_eq!(out, d.rgba);
        let f = psd(false, 1, 1, 1, 32, MODE_GRAY, &[], &[], &[0, 0, 0, 0, 0, 0]);
        assert!(decode_packed(&f).unwrap().is_none(), "float: decode");
    }

    /// A real file: GEAR_COMP_TEST_PSD=path cargo test --release -p adam-engine --lib psd::tests::a_real_file -- --ignored --nocapture
    #[test]
    #[ignore]
    fn a_real_file() {
        let path = std::env::var("GEAR_COMP_TEST_PSD").expect("GEAR_COMP_TEST_PSD");
        let t = std::time::Instant::now();
        let b = std::fs::read(&path).unwrap();
        println!("read {:.1} s, {} MB", t.elapsed().as_secs_f32(), b.len() >> 20);
        let h = header(&b).unwrap();
        println!("{h:?}");
        let t = std::time::Instant::now();
        let p = decode_packed(&b).unwrap().expect("packed");
        println!("decoded {:.1} s: {} × {}, {} samples, icc {:?}", t.elapsed().as_secs_f32(), p.width, p.height, p.samples, p.icc.as_ref().map(|i| i.len()));
        let mut px = vec![0f32; 4];
        for (x, y) in [(0, 0), (p.width / 2, p.height / 2), (p.width / 4, p.height / 3)] {
            p.span(y as usize, x as usize, &mut px);
            println!("pixel {x},{y}: {px:?}");
        }
        // a small sRGB preview to look at: GEAR_COMP_TEST_PSD_PNG=out.png
        if let Ok(out) = std::env::var("GEAR_COMP_TEST_PSD_PNG") {
            let (tw, step) = (800usize, p.width as usize / 800);
            let th = p.height as usize / step;
            let mut rgb = Vec::with_capacity(tw * th * 3);
            let mut px = vec![0f32; 4];
            for y in 0..th {
                for x in 0..tw {
                    p.span(y * step, x * step, &mut px);
                    rgb.extend(px[..3].iter().map(|v| (v * 255.0).round() as u8));
                }
            }
            let mut e = png::Encoder::new(std::fs::File::create(out).unwrap(), tw as u32, th as u32);
            e.set_color(png::ColorType::Rgb);
            e.write_header().unwrap().write_image_data(&rgb).unwrap();
        }
    }

    #[test]
    fn the_flattened_image_is_read_without_the_layers_pixels() {
        // RGBA with transparency (count −1), 1 MB of layer data that must not be read
        let img = [&0u16.to_be_bytes()[..], &[10, 20, 30, 40]].concat();
        for big in [false, true] {
            // the layer info's length: 8 bytes in a PSB
            let mut layers = if big { (2u64 + 1_000_000).to_be_bytes().to_vec() } else { (2u32 + 1_000_000).to_be_bytes().to_vec() };
            layers.extend((-1i16).to_be_bytes());
            layers.extend(vec![7u8; 1_000_000]);
            let f = psd(big, 4, 1, 1, 8, MODE_RGB, &[], &layers, &img);
            let p = std::env::temp_dir().join(format!("adam_psd_flat_{}_{big}.psb", std::process::id()));
            std::fs::write(&p, &f).unwrap();
            let flat = read_flat(&p).unwrap();
            assert!(flat.len() < 200, "{} bytes", flat.len());
            let (a, b) = (decode(&flat).unwrap(), decode(&f).unwrap());
            assert_eq!((a.rgba, a.has_alpha), (b.rgba.clone(), true));
            let d = crate::image_io::decode(&p).unwrap();
            assert_eq!(d.rgba, b.rgba);
            let _ = std::fs::remove_file(&p);
        }
    }

    #[test]
    fn grey_16_bits_psb_and_the_icc_profile_are_read() {
        let img = [&0u16.to_be_bytes()[..], &65535u16.to_be_bytes(), &0u16.to_be_bytes()].concat();
        let res = resource(RES_ICC, b"fake profile");
        let d = decode(&psd(true, 1, 2, 1, 16, MODE_GRAY, &res, &[], &img)).unwrap();
        assert_eq!(d.rgba, vec![1.0, 1.0, 1.0, 1.0, 0.0, 0.0, 0.0, 1.0]);
        assert_eq!(d.icc, None, "grey: the profile is not an RGB one");
        let rgb = [&0u16.to_be_bytes()[..], &[1, 2, 3]].concat();
        let d = decode(&psd(false, 3, 1, 1, 8, MODE_RGB, &res, &[], &rgb)).unwrap();
        assert_eq!(d.icc.as_deref(), Some(b"fake profile".as_slice()));
    }

    #[test]
    fn zip_with_prediction_is_undone() {
        use std::io::Write;
        // 8 bits grey, 3 × 1: 10, 30, 25 stored as deltas 10, 20, -5
        let mut z = flate2::write::ZlibEncoder::new(Vec::new(), flate2::Compression::default());
        z.write_all(&[10, 20, (-5i8) as u8]).unwrap();
        let img = [&3u16.to_be_bytes()[..], &z.finish().unwrap()].concat();
        let d = decode(&psd(false, 1, 3, 1, 8, MODE_GRAY, &[], &[], &img)).unwrap();
        let v: Vec<u8> = d.rgba.chunks(4).map(|p| (p[0] * 255.0).round() as u8).collect();
        assert_eq!(v, vec![10, 30, 25]);
    }

    #[test]
    fn a_file_without_a_real_composite_says_how_to_fix_it() {
        let res = resource(RES_VERSION, &[0, 0, 0, 1, 0]);
        let img = [&0u16.to_be_bytes()[..], &[0, 0, 0]].concat();
        let e = decode(&psd(false, 3, 1, 1, 8, MODE_RGB, &res, &[], &img)).err().unwrap().to_string();
        assert!(e.contains("Maximize compatibility"), "{e}");
    }

    #[test]
    fn float_cmyk_and_bitmap_modes() {
        let img = [&0u16.to_be_bytes()[..], &0.5f32.to_be_bytes()].concat();
        let d = decode(&psd(false, 1, 1, 1, 32, MODE_GRAY, &[], &[], &img)).unwrap();
        assert!(d.float);
        assert_eq!(d.rgba[0], 0.5);
        // CMYK, no ink but half black (stored inverted): mid grey
        let img = [&0u16.to_be_bytes()[..], &[255, 255, 255, 128]].concat();
        let d = decode(&psd(false, 4, 1, 1, 8, MODE_CMYK, &[], &[], &img)).unwrap();
        assert!((d.rgba[0] - 128.0 / 255.0).abs() < 1e-6 && !d.has_alpha);
        // bitmap: 1 is black
        let img = [&0u16.to_be_bytes()[..], &[0b0100_0000]].concat();
        let d = decode(&psd(false, 1, 2, 1, 1, MODE_BITMAP, &[], &[], &img)).unwrap();
        assert_eq!((d.rgba[0], d.rgba[4]), (1.0, 0.0));
    }
}
