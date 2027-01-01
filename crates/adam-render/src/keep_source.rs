//! "Keep the source where the mask is 0" (`NodeKind::Write::keep_source`): a Write of an integer
//! format puts back the original file's samples, bit for bit, wherever the change mask is
//! exactly 0, instead of the computed image (the engine works in half float: a 16-bit plate
//! read and written again came out a few levels off where nothing was changed).
//!
//! The source is the file of the Read on the Write's "source" input, reached directly or
//! through routing nodes only (Dot, Switch, group routes, disabled nodes): any other node would
//! make "the source" something else than the file. Its frame is the one the Read shows at the
//! frame rendered. It is decoded here at its own depth, with no conversion at all.

use adam_engine::{Engine, MaskChannel, NodeKind};
use anyhow::{anyhow, Context, Result};
use std::path::{Path, PathBuf};

/// The output formats the source can be kept in, with their bit depth.
pub fn keep_depth(format: &str) -> Option<u8> {
    match format {
        "png16" | "tiff16" => Some(16),
        "png8" => Some(8),
        _ => None,
    }
}

/// What a Write keeps of its source for one frame (and view): the file, and where.
#[derive(Clone, Debug, Default)]
pub struct KeepSource {
    pub file: PathBuf,
    /// One per pixel, rows from the top: true where the mask is exactly 0 (the source kept).
    pub keep: Vec<bool>,
}

/// The Write's settings for keeping its source, checked before the render computes anything.
#[derive(Clone, Debug)]
pub struct KeepPlan {
    pub mask: usize,
    pub mask_ch: MaskChannel,
    /// The Read the source input leads to, and its file at the frame rendered.
    pub read: usize,
    pub file: PathBuf,
}

/// Size, bit depth and channel count of an image file, as stored.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Layout {
    pub w: u32,
    pub h: u32,
    pub depth: u8,
    pub channels: u8,
}

/// The samples of a PNG or TIFF file as the file stores them (8-bit ones in the low byte),
/// interleaved, rows from the top.
#[derive(Clone, Debug)]
pub struct Samples {
    pub layout: Layout,
    pub data: Vec<u16>,
}

fn is_png(p: &Path) -> bool {
    p.extension().is_some_and(|e| e.eq_ignore_ascii_case("png"))
}

fn is_tiff(p: &Path) -> bool {
    p.extension().is_some_and(|e| e.eq_ignore_ascii_case("tif") || e.eq_ignore_ascii_case("tiff"))
}

fn png_reader(path: &Path) -> Result<png::Reader<std::io::BufReader<std::fs::File>>> {
    let f = std::fs::File::open(path).with_context(|| format!("opening {}", path.display()))?;
    let mut dec = png::Decoder::new(std::io::BufReader::new(f));
    // the samples as stored: no expansion, no stripping of 16 bits
    dec.set_transformations(png::Transformations::IDENTITY);
    dec.read_info().map_err(|e| anyhow!("reading {}: {e}", path.display()))
}

fn png_layout(info: &png::Info) -> Layout {
    let channels = match info.color_type {
        png::ColorType::Grayscale | png::ColorType::Indexed => 1,
        png::ColorType::GrayscaleAlpha => 2,
        png::ColorType::Rgb => 3,
        png::ColorType::Rgba => 4,
    };
    Layout { w: info.width, h: info.height, depth: info.bit_depth as u8, channels }
}

fn tiff_decoder(path: &Path) -> Result<tiff::decoder::Decoder<std::io::BufReader<std::fs::File>>> {
    let f = std::fs::File::open(path).with_context(|| format!("opening {}", path.display()))?;
    tiff::decoder::Decoder::new(std::io::BufReader::new(f)).map_err(|e| anyhow!("reading {}: {e}", path.display()))
}

/// The TIFF's layout; refused when its samples cannot be copied as they are into the Write's
/// TIFF or PNG (stored plane by plane, turned, premultiplied alpha, not whole numbers).
fn tiff_layout(dec: &mut tiff::decoder::Decoder<std::io::BufReader<std::fs::File>>, path: &Path) -> Result<Layout> {
    use tiff::tags::Tag;
    let err = |e: tiff::TiffError| anyhow!("reading {}: {e}", path.display());
    let (w, h) = dec.dimensions().map_err(err)?;
    let (depth, channels) = match dec.colortype().map_err(err)? {
        tiff::ColorType::Gray(d) => (d, 1),
        tiff::ColorType::GrayA(d) => (d, 2),
        tiff::ColorType::RGB(d) => (d, 3),
        tiff::ColorType::RGBA(d) => (d, 4),
        tiff::ColorType::CMYK(d) => (d, 4),
        other => return Err(anyhow!("{}: a TIFF of {other:?} samples cannot be kept", path.display())),
    };
    let tag = |dec: &mut tiff::decoder::Decoder<_>, t: Tag| dec.find_tag_unsigned::<u32>(t).ok().flatten();
    if !matches!(tag(dec, Tag::PhotometricInterpretation), Some(2)) {
        return Err(anyhow!("{}: not an RGB TIFF: its samples cannot be kept", path.display()));
    }
    if tag(dec, Tag::PlanarConfiguration).is_some_and(|p| p != 1) {
        return Err(anyhow!("{}: a TIFF stored plane by plane cannot be kept (the Write stores its samples pixel by pixel)", path.display()));
    }
    if tag(dec, Tag::Orientation).is_some_and(|o| o != 1) {
        return Err(anyhow!("{}: a TIFF with a rotation or flip in its header cannot be kept", path.display()));
    }
    // one value per sample (a list, which the one-value lookup above does not read)
    if dec.find_tag_unsigned_vec::<u32>(Tag::SampleFormat).ok().flatten().is_some_and(|f| f.iter().any(|&f| f != 1)) {
        return Err(anyhow!("{}: a TIFF of float or signed samples cannot be kept (integer samples only)", path.display()));
    }
    if channels == 4 && tag(dec, Tag::ExtraSamples) == Some(1) {
        return Err(anyhow!("{}: its alpha is premultiplied (associated), the Write's is straight: its samples cannot be kept", path.display()));
    }
    Ok(Layout { w, h, depth, channels })
}

/// Size, bit depth and channels of a PNG or TIFF file, its header only.
pub fn layout(path: &Path) -> Result<Layout> {
    if is_png(path) {
        Ok(png_layout(png_reader(path)?.info()))
    } else if is_tiff(path) {
        tiff_layout(&mut tiff_decoder(path)?, path)
    } else {
        Err(anyhow!("{}: only a PNG or TIFF source can be kept", path.display()))
    }
}

/// Every sample of a PNG or TIFF file, as stored.
pub fn read_samples(path: &Path) -> Result<Samples> {
    if is_png(path) {
        let mut reader = png_reader(path)?;
        let layout = png_layout(reader.info());
        let mut buf = vec![0u8; reader.output_buffer_size().ok_or_else(|| anyhow!("{}: image too large", path.display()))?];
        let out = reader.next_frame(&mut buf).map_err(|e| anyhow!("reading {}: {e}", path.display()))?;
        buf.truncate(out.buffer_size());
        let data = match layout.depth {
            16 => buf.as_chunks::<2>().0.iter().map(|b| u16::from_be_bytes(*b)).collect(),
            8 => buf.iter().map(|&b| b as u16).collect(),
            d => return Err(anyhow!("{}: {d}-bit samples cannot be kept", path.display())),
        };
        return Ok(Samples { layout, data });
    }
    if is_tiff(path) {
        let mut dec = tiff_decoder(path)?;
        let layout = tiff_layout(&mut dec, path)?;
        let data = match dec.read_image().map_err(|e| anyhow!("reading {}: {e}", path.display()))? {
            tiff::decoder::DecodingResult::U16(v) => v,
            tiff::decoder::DecodingResult::U8(v) => v.into_iter().map(u16::from).collect(),
            _ => return Err(anyhow!("{}: only 8- or 16-bit integer samples can be kept", path.display())),
        };
        return Ok(Samples { layout, data });
    }
    Err(anyhow!("{}: only a PNG or TIFF source can be kept", path.display()))
}

/// Fails, saying why, when `l` is not what a `w` x `h` RGBA output of `depth` bits holds.
pub fn check_layout(l: Layout, file: &Path, w: u32, h: u32, depth: u8) -> Result<()> {
    let name = file.display();
    if (l.w, l.h) != (w, h) {
        return Err(anyhow!("the source {name} is {} x {}, the image written {w} x {h}: the source can only be kept at its own size", l.w, l.h));
    }
    if l.depth != depth {
        return Err(anyhow!("the source {name} is {}-bit, the format written {depth}-bit: choose a format of the source's bit depth", l.depth));
    }
    if l.channels != 4 {
        return Err(anyhow!("the source {name} has {} channel(s), the Write writes 4 (RGBA): only an RGBA source can be kept", l.channels));
    }
    Ok(())
}

/// The Read the source input `from` leads to: itself, or through routing nodes only.
fn source_read(engine: &Engine, from: usize) -> Result<usize> {
    let mut cur = from;
    for _ in 0..256 {
        let n = engine.graph.get(cur).ok_or_else(|| anyhow!("the source input leads to a node the scene does not have"))?;
        let routes = n.disabled || n.kind.is_group_route() || matches!(n.kind, NodeKind::Dot | NodeKind::Switch(_));
        match &n.kind {
            NodeKind::Read { .. } if !n.disabled => return Ok(cur),
            _ if routes => {}
            _ => return Err(anyhow!("the source input must be a Read of the original file (directly or through Dots / Switches), not {} ({})", n.name, n.kind.label())),
        }
        cur = n.inputs.get(n.kind.passthrough_input()).copied().flatten().ok_or_else(|| anyhow!("the source input leads to {}, which has nothing connected", n.name))?;
    }
    Err(anyhow!("the source input does not lead to a Read"))
}

/// The file Read `read` shows at timeline frame `frame` (the frame held in place of a missing
/// one, as the image is).
fn read_file(engine: &mut Engine, read: usize, frame: i32) -> Result<PathBuf> {
    let Some(NodeKind::Read { path, .. }) = engine.graph.get(read).map(|n| n.kind.clone()) else { return Err(anyhow!("the source is not a Read")) };
    let name = engine.graph.get(read).map(|n| n.name.clone()).unwrap_or_default();
    if path.is_empty() {
        return Err(anyhow!("the source {name} reads no file (it must be a Read of the original file)"));
    }
    if !adam_engine::is_timeline_read(&path) {
        return Ok(PathBuf::from(engine.resolve_path(&path)));
    }
    let rf = engine.read_frame(read, frame).ok_or_else(|| anyhow!("the source {name} has no frame at all"))?;
    if rf.video {
        return Err(anyhow!("the source {name} is a video clip: only PNG or TIFF files can be kept"));
    }
    let f = rf.shown().ok_or_else(|| anyhow!("the source {name} has no file at frame {frame} (black there)"))?;
    Ok(PathBuf::from(rf.file(f)))
}

/// The keep plan of Write `node` (keep_source on) for `format` at `frame`, its image `w` x `h`
/// and written to `out`: every reason it cannot be done, said before anything is computed.
pub fn plan(engine: &mut Engine, node: usize, format: &str, frame: i32, w: u32, h: u32, out: &Path) -> Result<KeepPlan> {
    let n = engine.graph.get(node).ok_or_else(|| anyhow!("node {node} missing"))?.clone();
    let name = &n.name;
    let depth = keep_depth(format).ok_or_else(|| {
        anyhow!("{name}: “keep source where mask is 0” applies to integer outputs only (PNG 8 / 16-bit, TIFF 16-bit), not {}: choose one of them or turn the option off", crate::format_label(format))
    })?;
    let input = |k: usize| n.inputs.get(k).copied().flatten().filter(|&i| engine.graph.get(i).is_some());
    let source = input(1).ok_or_else(|| anyhow!("{name}: “keep source where mask is 0” is on but its source input is not connected (connect the Read of the original file)"))?;
    let mask = input(2).ok_or_else(|| anyhow!("{name}: “keep source where mask is 0” is on but its mask input is not connected (connect the mask of what changed)"))?;
    let read = source_read(engine, source).map_err(|e| anyhow!("{name}: {e}"))?;
    let file = read_file(engine, read, frame).map_err(|e| anyhow!("{name}: {e}"))?;
    if adam_engine::paths::same(&out.to_string_lossy(), &file.to_string_lossy()) {
        return Err(anyhow!("{name}: {} is its source file: nothing written (give the Write another path)", out.display()));
    }
    let l = layout(&file).map_err(|e| anyhow!("{name}: {e}"))?;
    check_layout(l, &file, w, h, depth).map_err(|e| anyhow!("{name}: {e}"))?;
    Ok(KeepPlan { mask, mask_ch: n.mask_ch.clone(), read, file })
}

/// `computed` (the output's samples, interleaved RGBA) with the source's samples put back where
/// `keep.keep` says, after checking the source still is what the output holds.
pub fn apply(keep: &KeepSource, computed: &mut [u16], w: u32, h: u32, depth: u8) -> Result<()> {
    let src = read_samples(&keep.file)?;
    check_layout(src.layout, &keep.file, w, h, depth)?;
    if keep.keep.len() != w as usize * h as usize || computed.len() != keep.keep.len() * 4 || src.data.len() != computed.len() {
        return Err(anyhow!("the source {} and the image written differ in size", keep.file.display()));
    }
    use rayon::prelude::*;
    computed.par_chunks_mut(4).zip(src.data.par_chunks(4)).zip(keep.keep.par_iter()).for_each(|((c, s), &k)| {
        if k {
            c.copy_from_slice(s);
        }
    });
    Ok(())
}
