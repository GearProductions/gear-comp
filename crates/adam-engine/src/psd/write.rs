//! Writing a layered PSD / PSB: RGB, 8, 16 or 32 bits per channel, the layers bottom to top with
//! their transparency, mask, blend mode, opacity, fill, visibility and clipping, folders (open or
//! closed), the layer ids and unicode names, the ICC profile, and the flattened image (so that
//! every reader shows the document without composing it). Channel data is written raw in 8 and 16
//! bits, zip with prediction in 32 bits (what the reference expects of a 32-bit file).

use anyhow::{bail, Result};
use std::io::Write;

/// A layer mask: its rectangle in document coordinates (top, left, bottom, right), its samples (0..1,
/// rectangle sized), the value outside the rectangle (0 or 255), and whether it is switched off
/// (kept in the file, not applied); its density (0..1, 1: as painted) and feather (pixels, 0: none),
/// written as the mask's parameters beside its pixels (not applied to them).
pub struct OutMask {
    pub rect: [i32; 4],
    pub plane: Vec<f32>,
    pub outside: u8,
    pub disabled: bool,
    pub density: f32,
    pub feather: f64,
}

impl OutMask {
    /// A mask switched on, at 100 %, without feather.
    pub fn new(rect: [i32; 4], plane: Vec<f32>, outside: u8) -> OutMask {
        OutMask { rect, plane, outside, disabled: false, density: 1.0, feather: 0.0 }
    }

    /// Its parameters as the file keeps them: none at 100 % without feather; else the density and
    /// the feather both, as the reference writes them.
    fn params(&self) -> Vec<u8> {
        let d = if self.density.is_finite() { self.density.clamp(0.0, 1.0) } else { 1.0 };
        let f = if self.feather.is_finite() { self.feather.max(0.0) } else { 0.0 };
        let d = (d * 255.0).round() as u8;
        if d == 255 && f == 0.0 {
            return Vec::new();
        }
        super::layers::MaskParams { density: Some(d), feather: Some(f), ..Default::default() }.encode()
    }
}

pub enum OutKind {
    /// Straight rgba samples, rectangle sized, in the document's encoding (0..1 for 8 and 16 bits).
    Pixels { rect: [i32; 4], rgba: Vec<f32> },
    /// A folder's own record, above its layers (shown open or closed in the panel).
    Folder { open: bool },
    /// The marker below a folder's layers.
    FolderEnd,
    /// An adjustment layer: its settings, no pixels of its own.
    Adjust(super::Adjustment),
}

pub struct OutLayer {
    pub name: String,
    pub kind: OutKind,
    /// Blend mode key ("norm", "mul ", "pass"…), see `blend_name`.
    pub blend: [u8; 4],
    pub opacity: u8,
    pub fill: u8,
    pub visible: bool,
    pub clipped: bool,
    pub mask: Option<OutMask>,
    /// Layer id kept across saves (None: given by the writer).
    pub id: Option<u32>,
    /// Its layer style's Drop Shadow and Color Overlay.
    pub drop_shadow: Option<super::layers::DropShadow>,
    pub color_overlay: Option<super::layers::ColorOverlay>,
    /// Colour label in the Layers panel (see `LayerInfo::color`).
    pub color: u8,
    /// Its vector mask (a shape layer's path), written as `vmsk`.
    pub vector_mask: Option<super::paths::VectorMask>,
    /// Its locks (`lspf`, see `LayerInfo::lock`); 0: none, no block written.
    pub lock: u32,
}

impl OutLayer {
    pub fn new(name: impl Into<String>, kind: OutKind) -> OutLayer {
        OutLayer {
            name: name.into(),
            kind,
            blend: *b"norm",
            opacity: 255,
            fill: 255,
            visible: true,
            clipped: false,
            mask: None,
            id: None,
            drop_shadow: None,
            color_overlay: None,
            color: 0,
            vector_mask: None,
            lock: 0,
        }
    }
}

pub struct OutDoc<'a> {
    pub width: u32,
    pub height: u32,
    /// 8, 16 or 32.
    pub depth: u16,
    pub icc: Option<&'a [u8]>,
    /// Bottom to top, a folder's end marker below its layers and its record above them.
    pub layers: &'a [OutLayer],
    /// The flattened image: straight rgba, width × height, the document's encoding.
    pub merged: &'a [f32],
}

/// Writes `doc` to `path`; a PSB when the document is larger than the PSD format allows.
pub fn write(path: &std::path::Path, doc: &OutDoc) -> Result<()> {
    write_with_paths(path, doc, &super::paths::DocPaths::default())
}

/// `write` with the document's paths: the saved ones, the Work Path, the clipping path.
pub fn write_with_paths(path: &std::path::Path, doc: &OutDoc, paths: &super::paths::DocPaths) -> Result<()> {
    if !matches!(doc.depth, 8 | 16 | 32) {
        bail!("PSD: bit depth {} cannot be written", doc.depth);
    }
    if doc.merged.len() != (doc.width as usize * doc.height as usize * 4) {
        bail!("PSD: the flattened image is not {} × {}", doc.width, doc.height);
    }
    let bps = doc.depth as usize / 8;
    let layer_bytes: u64 = doc.layers.iter().map(|l| layer_size(l, bps)).sum();
    let big = doc.width > 30000 || doc.height > 30000 || layer_bytes > (1u64 << 31) - (16 << 20);
    let mut f = std::io::BufWriter::new(std::fs::File::create(path)?);
    // header
    f.write_all(b"8BPS")?;
    f.write_all(&(if big { 2u16 } else { 1 }).to_be_bytes())?;
    f.write_all(&[0; 6])?;
    f.write_all(&3u16.to_be_bytes())?;
    f.write_all(&doc.height.to_be_bytes())?;
    f.write_all(&doc.width.to_be_bytes())?;
    f.write_all(&doc.depth.to_be_bytes())?;
    f.write_all(&3u16.to_be_bytes())?;
    // colour mode data: none, except the 32-bit preview options a 32-bit file must carry
    if doc.depth == 32 {
        f.write_all(&(HDR_TONING.len() as u32).to_be_bytes())?;
        f.write_all(HDR_TONING)?;
    } else {
        f.write_all(&0u32.to_be_bytes())?;
    }
    // image resources: resolution, ICC profile, version info (the flattened image is real)
    let mut res = Vec::new();
    let mut resolution = Vec::new();
    for _ in 0..2 {
        resolution.extend((72u32 << 16).to_be_bytes());
        resolution.extend(1u16.to_be_bytes());
        resolution.extend(1u16.to_be_bytes());
    }
    resource(&mut res, 1005, &resolution);
    if let Some(icc) = doc.icc {
        resource(&mut res, 1039, icc);
    }
    let mut version = 1u32.to_be_bytes().to_vec();
    version.push(1);
    for name in ["Gear Photo", "Gear Photo"] {
        let u: Vec<u16> = name.encode_utf16().collect();
        version.extend((u.len() as u32).to_be_bytes());
        for c in u {
            version.extend(c.to_be_bytes());
        }
    }
    version.extend(1u32.to_be_bytes());
    resource(&mut res, 1057, &version);
    super::paths::resources(&mut res, paths, doc.width, doc.height);
    f.write_all(&(res.len() as u32).to_be_bytes())?;
    f.write_all(&res)?;
    // the layer and mask section
    let info = layer_info(doc, big, bps)?;
    let mut section = Vec::with_capacity(info.len() + 64);
    if doc.depth == 8 {
        len_bytes(&mut section, info.len(), big);
        section.extend(&info);
    } else {
        // 16 and 32 bits: the layer info lives in a tagged block
        len_bytes(&mut section, 0, big);
    }
    // global layer mask info: none
    section.extend(0u32.to_be_bytes());
    if doc.depth != 8 {
        section.extend(b"8BIM");
        section.extend(if doc.depth == 16 { b"Lr16" } else { b"Lr32" });
        len_bytes(&mut section, info.len(), big);
        section.extend(&info);
    }
    len_bytes(&mut Vec::new(), 0, big);
    let mut head = Vec::new();
    len_bytes(&mut head, section.len(), big);
    f.write_all(&head)?;
    f.write_all(&section)?;
    // the flattened image: raw, one channel plane after another
    f.write_all(&0u16.to_be_bytes())?;
    let n = doc.width as usize * doc.height as usize;
    let mut plane = Vec::with_capacity(n * bps);
    for c in 0..3 {
        plane.clear();
        for px in doc.merged.chunks_exact(4) {
            sample(&mut plane, px[c], doc.depth);
        }
        f.write_all(&plane)?;
    }
    f.flush()?;
    Ok(())
}

/// 32-bit channel data as the reference writes it: each row's samples split into their four byte
/// planes, deltas between consecutive bytes, the whole channel deflated (compression 3).
fn zip_predict(samples: &[u8], w: usize, h: usize) -> Vec<u8> {
    use std::io::Write;
    let row = w * 4;
    let mut rows = Vec::with_capacity(samples.len());
    for r in samples.chunks_exact(row.max(1)).take(h) {
        let mut planes = vec![0u8; row];
        for x in 0..w {
            for k in 0..4 {
                planes[k * w + x] = r[x * 4 + k];
            }
        }
        for i in (1..planes.len()).rev() {
            planes[i] = planes[i].wrapping_sub(planes[i - 1]);
        }
        rows.extend(planes);
    }
    let mut enc = flate2::write::ZlibEncoder::new(Vec::new(), flate2::Compression::default());
    enc.write_all(&rows).expect("in memory");
    let mut out = 3u16.to_be_bytes().to_vec();
    out.extend(enc.finish().expect("in memory"));
    out
}

/// A channel's data block: compression code then the samples (raw, or zip with prediction in 32 bits).
fn channel_block(samples: Vec<u8>, w: usize, h: usize, depth: u16) -> Vec<u8> {
    if depth == 32 && w > 0 && h > 0 {
        return zip_predict(&samples, w, h);
    }
    let mut d = 0u16.to_be_bytes().to_vec();
    d.extend(samples);
    d
}

/// The colour mode data of a 32-bit file: the default 32-bit preview options (exposure 0, gamma 1,
/// no toning), as the reference writes them; a 32-bit file without them is refused.
const HDR_TONING: &[u8] = &[
    0x68, 0x64, 0x72, 0x74, 0x00, 0x00, 0x00, 0x03, 0x3e, 0x6b, 0x85, 0x1f, 0x00, 0x00, 0x00, 0x02, 0x00, 0x00, 0x00, 0x09, 0x00, 0x4c, 0x00, 0x69, 0x00, 0x6e, 0x00, 0xe9, 0x00, 0x61, 0x00, 0x69,
    0x00, 0x72, 0x00, 0x65, 0x00, 0x00, 0x00, 0x02, 0x00, 0x02, 0x00, 0x00, 0x00, 0x00, 0x00, 0xff, 0x00, 0xff, 0x01, 0x01, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x41, 0x80, 0x00, 0x00,
    0x00, 0x00, 0x00, 0x01, 0x00, 0x00, 0x00, 0x00, 0x3f, 0x80, 0x00, 0x00, 0x68, 0x64, 0x72, 0x61, 0x00, 0x00, 0x00, 0x06, 0x00, 0x00, 0x00, 0x00, 0x41, 0xa0, 0x00, 0x00, 0x41, 0xf0, 0x00, 0x00,
    0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x3f, 0x80, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00,
];

/// Bytes of a layer's channel data.
fn layer_size(l: &OutLayer, bps: usize) -> u64 {
    let px = match &l.kind {
        OutKind::Pixels { rgba, .. } => rgba.len() as u64 * bps as u64,
        _ => 0,
    };
    let m = l.mask.as_ref().map_or(0, |m| m.plane.len() as u64 * bps as u64);
    px + m + 64
}

fn resource(out: &mut Vec<u8>, id: u16, data: &[u8]) {
    resource_named(out, id, &[], data);
}

/// An image resource with a name (a Pascal string padded to an even size).
pub(crate) fn resource_named(out: &mut Vec<u8>, id: u16, name: &[u8], data: &[u8]) {
    let name = &name[..name.len().min(255)];
    out.extend(b"8BIM");
    out.extend(id.to_be_bytes());
    out.push(name.len() as u8);
    out.extend(name);
    if name.len().is_multiple_of(2) {
        out.push(0);
    }
    out.extend((data.len() as u32).to_be_bytes());
    out.extend(data);
    if data.len() % 2 == 1 {
        out.push(0);
    }
}

fn len_bytes(out: &mut Vec<u8>, n: usize, big: bool) {
    if big {
        out.extend((n as u64).to_be_bytes());
    } else {
        out.extend((n as u32).to_be_bytes());
    }
}

/// One sample in the file's depth (big-endian).
fn sample(out: &mut Vec<u8>, v: f32, depth: u16) {
    match depth {
        8 => out.push((v.clamp(0.0, 1.0) * 255.0 + 0.5) as u8),
        16 => out.extend(((v.clamp(0.0, 1.0) * 65535.0 + 0.5) as u16).to_be_bytes()),
        _ => out.extend(v.to_be_bytes()),
    }
}

fn tagged(out: &mut Vec<u8>, key: &[u8; 4], data: &[u8]) {
    out.extend(b"8BIM");
    out.extend(key);
    out.extend((data.len() as u32).to_be_bytes());
    out.extend(data);
    // blocks are padded to even sizes
    if data.len() % 2 == 1 {
        out.push(0);
    }
}

/// The layer info: the count, the records, then every layer's channel data.
fn layer_info(doc: &OutDoc, big: bool, bps: usize) -> Result<Vec<u8>> {
    let mut recs = Vec::new();
    let mut data = Vec::new();
    recs.extend((doc.layers.len() as i16).to_be_bytes());
    for (k, l) in doc.layers.iter().enumerate() {
        let (rect, rgba): ([i32; 4], Option<&[f32]>) = match &l.kind {
            OutKind::Pixels { rect, rgba } => (*rect, Some(rgba)),
            _ => ([0; 4], None),
        };
        let (lw, lh) = ((rect[3] - rect[1]).max(0) as usize, (rect[2] - rect[0]).max(0) as usize);
        if let Some(p) = rgba {
            if p.len() != lw * lh * 4 {
                bail!("PSD: layer {:?}: {} samples for a {lw} × {lh} rectangle", l.name, p.len());
            }
        }
        for v in rect {
            recs.extend(v.to_be_bytes());
        }
        // channels: transparency, red, green, blue, the mask
        let mut chans: Vec<(i16, Vec<u8>)> = Vec::new();
        for (id, c) in [(-1i16, 3usize), (0, 0), (1, 1), (2, 2)] {
            let mut d = Vec::new();
            if let Some(p) = rgba {
                d.reserve(lw * lh * bps);
                for px in p.chunks_exact(4) {
                    sample(&mut d, px[c], doc.depth);
                }
            }
            chans.push((id, channel_block(d, lw, lh, doc.depth)));
        }
        if let Some(m) = &l.mask {
            let (mw, mh) = ((m.rect[3] - m.rect[1]).max(0) as usize, (m.rect[2] - m.rect[0]).max(0) as usize);
            if m.plane.len() != mw * mh {
                bail!("PSD: layer {:?}: the mask has {} samples for a {mw} × {mh} rectangle", l.name, m.plane.len());
            }
            let mut d = Vec::new();
            for &v in &m.plane {
                sample(&mut d, v, doc.depth);
            }
            chans.push((-2, channel_block(d, mw, mh, doc.depth)));
        }
        recs.extend((chans.len() as u16).to_be_bytes());
        for (id, d) in &chans {
            recs.extend(id.to_be_bytes());
            len_bytes(&mut recs, d.len(), big);
        }
        recs.extend(b"8BIM");
        recs.extend(l.blend);
        recs.push(l.opacity);
        recs.push(l.clipped as u8);
        let folder = matches!(l.kind, OutKind::Folder { .. } | OutKind::FolderEnd);
        recs.push((if l.visible { 0 } else { 2 }) | 8 | (if folder { 16 } else { 0 }));
        recs.push(0);
        // extra data: mask, blending ranges, name, tagged blocks
        let mut extra = Vec::new();
        match &l.mask {
            Some(m) => {
                // rectangle, colour outside, flags (bit 1 off, bit 4 parameters follow), the
                // parameters, or 2 bytes of padding without them
                let params = m.params();
                extra.extend((18 + params.len().max(2) as u32).to_be_bytes());
                for v in m.rect {
                    extra.extend(v.to_be_bytes());
                }
                extra.extend([m.outside, (if m.disabled { 2 } else { 0 }) | (if params.is_empty() { 0 } else { 16 })]);
                if params.is_empty() {
                    extra.extend([0, 0]);
                }
                extra.extend(params);
            }
            None => extra.extend(0u32.to_be_bytes()),
        }
        extra.extend(40u32.to_be_bytes());
        for _ in 0..10 {
            extra.extend(0x0000_FFFFu32.to_be_bytes());
        }
        let ascii: Vec<u8> = l.name.chars().map(|c| if c.is_ascii() { c as u8 } else { b'?' }).take(255).collect();
        extra.push(ascii.len() as u8);
        extra.extend(&ascii);
        extra.extend(std::iter::repeat_n(0u8, (4 - (ascii.len() + 1) % 4) % 4));
        let units: Vec<u16> = l.name.encode_utf16().collect();
        let mut luni = (units.len() as u32).to_be_bytes().to_vec();
        for u in units {
            luni.extend(u.to_be_bytes());
        }
        tagged(&mut extra, b"luni", &luni);
        tagged(&mut extra, b"lyid", &l.id.unwrap_or(k as u32 + 1).to_be_bytes());
        match &l.kind {
            OutKind::Folder { open } => {
                // type, blend mode, sub-type (0: a plain folder), as the reference writes it
                let mut d = (if *open { 1u32 } else { 2 }).to_be_bytes().to_vec();
                d.extend(b"8BIM");
                d.extend(l.blend);
                d.extend(0u32.to_be_bytes());
                tagged(&mut extra, b"lsct", &d);
            }
            OutKind::FolderEnd => tagged(&mut extra, b"lsct", &3u32.to_be_bytes()),
            OutKind::Adjust(a) => {
                let (key, d) = super::adjust::encode(a);
                tagged(&mut extra, &key, &d);
                if let Some((k2, d2)) = super::adjust::encode_extra(a) {
                    tagged(&mut extra, &k2, &d2);
                }
            }
            OutKind::Pixels { .. } => {}
        }
        if let Some(v) = &l.vector_mask {
            tagged(&mut extra, b"vmsk", &super::paths::encode_vector_mask(v, doc.width, doc.height));
        }
        if l.fill != 255 {
            tagged(&mut extra, b"iOpa", &[l.fill, 0, 0, 0]);
        }
        if l.color != 0 {
            tagged(&mut extra, b"lclr", &[0, l.color.min(7), 0, 0, 0, 0, 0, 0]);
        }
        if l.lock != 0 {
            tagged(&mut extra, b"lspf", &l.lock.to_be_bytes());
        }
        if l.drop_shadow.is_some() || l.color_overlay.is_some() {
            tagged(&mut extra, b"lfx2", &super::layers::effects_block(l.drop_shadow.as_ref(), l.color_overlay.as_ref()));
        }
        recs.extend((extra.len() as u32).to_be_bytes());
        recs.extend(&extra);
        for (_, d) in chans {
            data.extend(d);
        }
    }
    let mut info = recs;
    info.extend(data);
    while info.len() % 4 != 0 {
        info.push(0);
    }
    Ok(info)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::psd::{blend_name, compose, header, layers, Pixels, PsdView};

    fn rgb(p: &Pixels) -> Vec<[u8; 4]> {
        let Pixels::Packed(p) = p else { panic!("packed") };
        let mut out = vec![0f32; p.width as usize * 4];
        p.span(0, 0, &mut out);
        out.chunks(4).map(|c| c.iter().map(|v| (v * 255.0).round() as u8).collect::<Vec<_>>().try_into().unwrap()).collect()
    }

    /// A 2 × 1 document: a white background, a black layer on the right pixel at 50 % in a closed
    /// folder, masked off… then read back: the list, the composite, the flattened image.
    fn doc(depth: u16) -> (std::path::PathBuf, Vec<OutLayer>) {
        let mut bg = OutLayer::new("Background", OutKind::Pixels { rect: [0, 0, 1, 2], rgba: vec![1.0; 8] });
        bg.id = Some(10);
        let end = OutLayer::new("</Layer group>", OutKind::FolderEnd);
        let mut black = OutLayer::new("Noir é", OutKind::Pixels { rect: [0, 1, 1, 2], rgba: vec![0.0, 0.0, 0.0, 1.0] });
        black.opacity = 128;
        black.blend = *b"mul ";
        black.mask = Some(OutMask::new([0, 1, 1, 2], vec![0.0], 255));
        let mut folder = OutLayer::new("Group", OutKind::Folder { open: false });
        folder.blend = *b"pass";
        let path = std::env::temp_dir().join(format!("adam_psd_write_{}_{depth}.psd", std::process::id()));
        (path, vec![bg, end, black, folder])
    }

    /// A layered document whose size is damaged (two bytes: 2 x 1 became 65538 x 2399141889) is
    /// refused when its layers are composed, as its flattened image already was: composing asked
    /// for the whole canvas and the program stopped ("memory allocation of ... bytes failed").
    #[test]
    fn a_damaged_document_size_is_refused_when_composed() {
        let (path, layers_out) = doc(8);
        let path = path.with_extension("damaged.psd");
        let merged = vec![0.5, 0.25, 1.0, 1.0, 0.0, 0.0, 0.0, 1.0];
        write(&path, &OutDoc { width: 2, height: 1, depth: 8, icc: None, layers: &layers_out, merged: &merged }).unwrap();
        let mut b = std::fs::read(&path).unwrap();
        let _ = std::fs::remove_file(&path);
        assert!(compose(&b, &PsdView::default()).is_ok());
        b[14..18].copy_from_slice(&0x8F00_0001u32.to_be_bytes());
        b[18..22].copy_from_slice(&0x0001_0002u32.to_be_bytes());
        let e = compose(&b, &PsdView::default()).err().expect("refused");
        assert!(e.to_string().contains("damaged"), "{e}");
        // nor is the size given from its header alone (a Read opens a PSD from it)
        std::fs::write(&path, &b).unwrap();
        let e = crate::psd::info_of_file(&path).err().expect("refused");
        let _ = std::fs::remove_file(&path);
        assert!(e.to_string().contains("damaged"), "{e}");
    }

    /// The locks (`lspf`) written and read back as the reference writes them: transparency 1,
    /// pixels 2, position 4, nesting 8, all bit 31 (the partial ones kept beside it); a layer
    /// without locks has no block.
    #[test]
    fn the_locks_read_back() {
        let (path, mut layers_out) = doc(8);
        let path = path.with_extension("locks.psd");
        layers_out[2].lock = 0x8000_0005;
        layers_out[3].lock = 4;
        let merged = vec![0.5, 0.25, 1.0, 1.0, 0.0, 0.0, 0.0, 1.0];
        write(&path, &OutDoc { width: 2, height: 1, depth: 8, icc: None, layers: &layers_out, merged: &merged }).unwrap();
        let b = std::fs::read(&path).unwrap();
        let _ = std::fs::remove_file(&path);
        let list = layers(&b).unwrap();
        // top first: the folder, the black layer, the background
        assert_eq!(list.iter().map(|l| l.lock).collect::<Vec<_>>(), vec![4, 0x8000_0005, 0]);
        assert_eq!(b.windows(8).filter(|w| w == b"8BIMlspf").count(), 2);
    }

    #[test]
    fn a_mask_switched_off_reads_back_off() {
        let (path, mut layers_out) = doc(16);
        let path = path.with_extension("off.psd");
        layers_out[2].mask.as_mut().unwrap().disabled = true;
        let merged = vec![0.5, 0.25, 1.0, 1.0, 0.0, 0.0, 0.0, 1.0];
        write(&path, &OutDoc { width: 2, height: 1, depth: 16, icc: None, layers: &layers_out, merged: &merged }).unwrap();
        let b = std::fs::read(&path).unwrap();
        let _ = std::fs::remove_file(&path);
        let list = layers(&b).unwrap();
        assert_eq!(list[1].mask, Some(false), "the mask is there, switched off");
        // composed as read: the mask off, the black layer shows at 50 %
        let shown = compose(&b, &PsdView::default()).unwrap();
        assert_eq!(rgb(&shown), vec![[255, 255, 255, 255], [127, 127, 127, 255]]);
    }

    /// A mask's density and feather written as its parameters and read back, its pixels as they
    /// were (not lifted): 50 %, 0 %, with a feather, switched off, and at 100 % (no parameters
    /// written, none read); the composite applies the density.
    #[test]
    fn a_mask_keeps_its_density_and_feather_as_parameters() {
        use crate::psd::layer_alone;
        for (density, feather, disabled) in
            [(0.5f32, 0.0f64, false), (0.0, 0.0, false), (0.5, 2.5, false), (0.25, 0.0, true), (1.0, 0.0, false), (1.0, 4.0, false)]
        {
            for depth in [8u16, 16, 32] {
                let (path, mut layers_out) = doc(depth);
                let path = path.with_extension(format!("density{}.psd", (density * 100.0) as u32));
                let m = layers_out[2].mask.as_mut().unwrap();
                (m.density, m.feather, m.disabled) = (density, feather, disabled);
                let merged = vec![0.5, 0.25, 1.0, 1.0, 0.0, 0.0, 0.0, 1.0];
                write(&path, &OutDoc { width: 2, height: 1, depth, icc: None, layers: &layers_out, merged: &merged }).unwrap();
                let b = std::fs::read(&path).unwrap();
                let _ = std::fs::remove_file(&path);
                let list = layers(&b).unwrap();
                let case = format!("density {density}, feather {feather}, off {disabled}, {depth} bits");
                let l = &list[1];
                assert_eq!(l.mask, Some(!disabled), "{case}");
                let plain = density == 1.0 && feather == 0.0;
                assert_eq!(l.mask_density, (!plain).then_some((density * 255.0).round() / 255.0), "{case}");
                assert_eq!(l.mask_feather, (!plain).then_some(feather), "{case}");
                assert_eq!((l.vector_mask_density, l.vector_mask_feather), (None, None), "{case}");
                assert!(list.iter().filter(|l| l.name != "Noir é").all(|l| l.mask_density.is_none()), "{case}");
                // the mask's own pixels: as painted (hidden), its outside as written
                if let (Pixels::Packed(px), _, out) = layer_alone(&b, l.id, true).unwrap() {
                    let mut row = vec![0f32; 4];
                    px.span(0, 0, &mut row);
                    assert!(row[3] < 0.01 && out > 0.99, "{case}: {row:?} {out}");
                } else {
                    assert_ne!(depth, 16, "{case}: 16 bits are packed");
                }
                if depth == 32 {
                    continue;
                }
                // composed from the layers: the black layer at 50 % (multiply) through the mask at its density
                let shown = compose(&b, &PsdView::default()).unwrap();
                let m = if disabled { 1.0 } else { 1.0 - (density * 255.0).round() / 255.0 };
                let want = (255.0 * (1.0 - 128.0 / 255.0 * m)).round() as i32;
                let got = rgb(&shown)[1][0] as i32;
                assert!((got - want).abs() <= 1, "{case}: {got} for {want}");
            }
        }
    }

    #[test]
    fn a_written_file_reads_back() {
        for depth in [8u16, 16, 32] {
            let (path, layers_out) = doc(depth);
            let merged = vec![0.5, 0.25, 1.0, 1.0, 0.0, 0.0, 0.0, 1.0];
            write(&path, &OutDoc { width: 2, height: 1, depth, icc: Some(b"fake icc"), layers: &layers_out, merged: &merged }).unwrap();
            let b = std::fs::read(&path).unwrap();
            let _ = std::fs::remove_file(&path);
            let h = header(&b).unwrap();
            assert_eq!((h.width, h.height, h.depth, h.channels, h.big), (2, 1, depth, 3, false));
            let list = layers(&b).unwrap();
            let got: Vec<(&str, usize, bool, &str, u8, bool, Option<bool>)> = list.iter().map(|l| (l.name.as_str(), l.depth, l.folder, blend_name(&l.blend), l.opacity, l.visible, l.mask)).collect();
            assert_eq!(got, vec![("Group", 0, true, "Pass Through", 255, true, None), ("Noir é", 1, false, "Multiply", 128, true, Some(true)), ("Background", 0, false, "Normal", 255, true, None)]);
            assert_eq!((list[2].id, list[1].id), (10, 3));
            assert!(!list[0].open);
            // the flattened image as written
            let flat = crate::psd::decode(&b).unwrap();
            assert_eq!(flat.rgba.len(), 8);
            let tol = if depth == 8 { 0.003 } else { 1e-4 };
            for (a, b) in flat.rgba.iter().zip(&merged) {
                assert!((a - b).abs() < tol, "{depth} bits: {a} vs {b}");
            }
            if depth != 32 {
                // composed from the layers with the mask off: the black layer at 50 % on the right
                let masked = compose(&b, &PsdView::default().with_shown(3, true)).unwrap();
                assert_eq!(rgb(&masked), vec![[255, 255, 255, 255], [255, 255, 255, 255]], "{depth} bits: the mask hides the black");
                let shown = compose(&b, &PsdView::default().with_mask(3, false)).unwrap();
                assert_eq!(rgb(&shown), vec![[255, 255, 255, 255], [127, 127, 127, 255]], "{depth} bits: half black (128 / 255)");
            }
        }
    }

    /// The paths and a vector mask written, read back (8, 16 and 32 bits, a PSB too): the
    /// saved paths in their order with their names, the Work Path, the clipping path, the layer's
    /// vector mask; the layer with a vector mask is still a pixel layer.
    #[test]
    fn paths_and_vector_masks_read_back() {
        use crate::psd::paths::{paths, DocPaths, Knot, PathData, SubPath, VectorMask, OP_COMBINE, OP_SUBTRACT};
        let k = |x: f64, y: f64| Knot { before: [x - 0.5, y], anchor: [x, y], after: [x + 0.5, y], linked: true };
        let tri =
            |op| PathData { subpaths: vec![SubPath { closed: true, op, knots: vec![k(0.25, 0.0), k(1.75, 0.5), k(0.5, 1.0)] }], fill_all: false };
        let doc_paths = DocPaths {
            work: Some(tri(OP_COMBINE)),
            saved: vec![("Path 2".into(), tri(OP_SUBTRACT)), ("Tracé 1".into(), tri(OP_COMBINE))],
            clipping: Some(("Tracé 1".into(), 1.5)),
        };
        for (depth, w) in [(8u16, 2u32), (16, 2), (32, 2), (8, 30001)] {
            let (path, mut layers_out) = doc(depth);
            let path = path.with_extension(format!("paths{w}.psd"));
            if w > 2 {
                layers_out.truncate(1);
                layers_out[0].kind = OutKind::Pixels { rect: [0, 0, 1, w as i32], rgba: vec![1.0; w as usize * 4] };
            }
            let vm = VectorMask { path: tri(OP_COMBINE), invert: false, unlinked: false, disabled: true };
            layers_out[0].vector_mask = Some(vm.clone());
            let merged = vec![1.0; w as usize * 4];
            write_with_paths(&path, &OutDoc { width: w, height: 1, depth, icc: None, layers: &layers_out, merged: &merged }, &doc_paths).unwrap();
            let b = std::fs::read(&path).unwrap();
            let _ = std::fs::remove_file(&path);
            assert_eq!(header(&b).unwrap().big, w > 30000);
            let back = paths(&b).unwrap();
            assert_eq!(back.saved.iter().map(|s| s.0.as_str()).collect::<Vec<_>>(), ["Path 2", "Tracé 1"]);
            assert_eq!(back.clipping, Some(("Tracé 1".into(), 1.5)));
            let scale = |p: &PathData| p.subpaths[0].knots.iter().map(|k| k.anchor).collect::<Vec<_>>();
            let want: Vec<[f64; 2]> = vec![[0.25, 0.0], [1.75, 0.5], [0.5, 1.0]];
            if w == 2 {
                assert_eq!(scale(&back.saved[0].1), want);
                assert_eq!(back.saved[0].1.subpaths[0].op, OP_SUBTRACT);
                assert_eq!(scale(back.work.as_ref().unwrap()), want);
            }
            let list = layers(&b).unwrap();
            let bg = list.last().unwrap();
            assert_eq!(bg.name, "Background");
            assert!(bg.rendered && bg.adjustment.is_none(), "{depth} bits: still a pixel layer");
            let got = bg.vector_mask.as_ref().expect("its vector mask");
            assert!(got.disabled && !got.invert);
            for (a, b) in scale(&got.path).iter().zip(scale(&vm.path)) {
                assert!((a[0] - b[0]).abs() < 1e-3 && (a[1] - b[1]).abs() < 1e-3, "{a:?} {b:?}");
            }
            if w == 2 {
                assert!(list.iter().filter(|l| l.name != "Background").all(|l| l.vector_mask.is_none()));
            }
        }
        // no paths: no resource of theirs
        let (path, layers_out) = doc(8);
        let path = path.with_extension("nopaths.psd");
        write(&path, &OutDoc { width: 2, height: 1, depth: 8, icc: None, layers: &layers_out, merged: &[1.0; 8] }).unwrap();
        let b = std::fs::read(&path).unwrap();
        let _ = std::fs::remove_file(&path);
        assert!(paths(&b).unwrap().is_empty());
    }
}
