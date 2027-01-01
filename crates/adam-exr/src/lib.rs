//! adam-exr: lazy reading of multi-part OpenEXR.
//!
//! Principle: read the headers (a few KB), then only decompress
//! the chunks of the requested parts. In a Karma multi-part EXR, one part
//! = one layer (beauty, diffuse_direct, crypto_obj...), so requesting the
//! beauty never touches the 36 other layers.

use adam_core::{Box2i, ChannelDesc, PlaneF32, SampleType};
use anyhow::{anyhow, Context, Result};
use exr::block::reader::ChunksReader;
use exr::meta::attribute::SampleType as ExrSampleType;
use std::collections::HashMap;
use std::fs::File;
use std::io::BufReader;
use std::path::Path;
use std::time::Instant;

/// One part (one header) of an EXR file.
#[derive(Clone, Debug)]
pub struct PartInfo {
    pub index: usize,
    pub name: Option<String>,
    pub data_window: Box2i,
    pub display_window: Box2i,
    pub compression: String,
    pub blocks: String,
    pub chunk_count: usize,
    pub deep: bool,
    pub channels: Vec<ChannelDesc>,
    /// Text attributes (e.g. `cryptomatte/<key>/manifest`).
    pub text_attributes: Vec<(String, String)>,
    /// 4×4 matrices (e.g. `worldToNDC` of a husk render), in file order (row by row).
    pub matrices: Vec<(String, [f32; 16])>,
    /// Numeric attributes (float, double, int, rational and their 2- and 3-vectors), in no
    /// particular order: a render's lens values (`focalLength`, `fStop`, `near`…) among them.
    pub numbers: Vec<(String, Vec<f64>)>,
    /// Width of a pixel over its height (`pixelAspectRatio`: 2 for an anamorphic ×2 squeeze).
    pub pixel_aspect: f32,
    /// Primaries and white of its colours (`chromaticities`): red, green, blue, white, x y each.
    pub chromaticities: Option<[f32; 8]>,
    /// The view this part belongs to (`view` attribute of a multi-part stereo file).
    pub view: Option<String>,
    /// The views of a single-part multi-view file (`multiView` attribute), the default first.
    pub multi_view: Vec<String>,
}

#[derive(Clone, Debug)]
pub struct ExrInfo {
    pub parts: Vec<PartInfo>,
    pub header_bytes: u64,
}

fn conv_type(t: ExrSampleType) -> SampleType {
    match t {
        ExrSampleType::F16 => SampleType::Half,
        ExrSampleType::F32 => SampleType::Float,
        ExrSampleType::U32 => SampleType::UInt,
    }
}

fn open_reader(path: &Path) -> Result<exr::block::reader::Reader<BufReader<File>>> {
    let file = File::open(path).with_context(|| format!("open {}", path.display()))?;
    let buf = BufReader::with_capacity(1 << 20, file);
    exr::block::read(buf, false).map_err(|e| anyhow!("exr header: {e}"))
}

/// Reads the headers only (a small read buffer: the pixel reader's 1 MiB one read that much of
/// every frame when a whole sequence's headers are looked at).
pub fn info(path: &Path) -> Result<ExrInfo> {
    let file = File::open(path).with_context(|| format!("open {}", path.display()))?;
    let reader = exr::block::read(BufReader::with_capacity(64 << 10, file), false).map_err(|e| anyhow!("exr header: {e}"))?;
    let mut parts = Vec::new();
    for (i, h) in reader.headers().iter().enumerate() {
        let dw = h.data_window();
        let disp = h.shared_attributes.display_window;
        parts.push(PartInfo {
            index: i,
            name: h.own_attributes.layer_name.as_ref().map(|t| t.to_string()),
            data_window: Box2i::from_pos_size(dw.position.x(), dw.position.y(), dw.size.x(), dw.size.y()),
            display_window: Box2i::from_pos_size(
                disp.position.x(),
                disp.position.y(),
                disp.size.x(),
                disp.size.y(),
            ),
            pixel_aspect: h.shared_attributes.pixel_aspect,
            chromaticities: h.shared_attributes.chromaticities.map(|c| [c.red.x(), c.red.y(), c.green.x(), c.green.y(), c.blue.x(), c.blue.y(), c.white.x(), c.white.y()]),
            compression: format!("{:?}", h.compression),
            blocks: format!("{:?}", h.blocks),
            chunk_count: h.chunk_count,
            deep: h.deep,
            text_attributes: h
                .own_attributes
                .other
                .iter()
                .chain(h.shared_attributes.other.iter())
                .filter_map(|(k, v)| match v {
                    exr::meta::attribute::AttributeValue::Text(t) => Some((k.to_string(), t.to_string())),
                    _ => None,
                })
                .collect(),
            // worldToNDC / worldToCamera are standard attributes (dedicated fields in the library)
            matrices: h
                .own_attributes
                .other
                .iter()
                .chain(h.shared_attributes.other.iter())
                .filter_map(|(k, v)| match v {
                    exr::meta::attribute::AttributeValue::Matrix4x4(m) => Some((k.to_string(), *m)),
                    _ => None,
                })
                .chain(h.own_attributes.world_to_normalized_device.map(|m| ("worldToNDC".to_string(), m)))
                .chain(h.own_attributes.world_to_camera.map(|m| ("worldToCamera".to_string(), m)))
                .collect(),
            numbers: numbers_of(h),
            view: h.own_attributes.view_name.as_ref().map(|t| t.to_string()),
            multi_view: h.own_attributes.multi_view_names.as_ref().map(|v| v.iter().map(|t| t.to_string()).collect()).unwrap_or_default(),
            channels: h
                .channels
                .list
                .iter()
                .map(|c| ChannelDesc { name: c.name.to_string(), sample_type: conv_type(c.sample_type) })
                .collect(),
        });
    }
    Ok(ExrInfo { parts, header_bytes: 0 })
}

/// The numeric attributes of a header. The standard lens attributes the library keeps in fields
/// of its own (`focus`, `aperture`, `near`, `far`, `fieldOfViewHorizontal` / `Vertical`) are
/// given back under their names in the file.
fn numbers_of(h: &exr::meta::header::Header) -> Vec<(String, Vec<f64>)> {
    use exr::meta::attribute::AttributeValue as V;
    let a = &h.own_attributes;
    let standard = [
        ("focus", a.focus),
        ("aperture", a.aperture),
        ("near", a.near_clip_plane),
        ("far", a.far_clip_plane),
        ("fieldOfViewHorizontal", a.horizontal_field_of_view),
        ("fieldOfViewVertical", a.vertical_field_of_view),
    ];
    let other = a.other.iter().chain(h.shared_attributes.other.iter()).filter_map(|(k, v)| {
        let n: Vec<f64> = match v {
            V::F32(x) => vec![*x as f64],
            V::F64(x) => vec![*x],
            V::I32(x) => vec![*x as f64],
            V::Rational(r) => vec![r.0 as f64 / (r.1 as f64).max(1.0)],
            V::FloatVec2(v) => vec![v.0 as f64, v.1 as f64],
            V::IntVec2(v) => vec![v.0 as f64, v.1 as f64],
            V::FloatVec3(v) => vec![v.0 as f64, v.1 as f64, v.2 as f64],
            V::IntVec3(v) => vec![v.0 as f64, v.1 as f64, v.2 as f64],
            _ => return None,
        };
        Some((k.to_string(), n))
    });
    standard.into_iter().filter_map(|(k, v)| v.map(|v| (k.to_string(), vec![v as f64]))).chain(other).collect()
}

/// Why this EXR is cut short (a copy or a render stopped before its end), if it is: its table of
/// chunk offsets points past the end of the file, or before the table's own end (a table never
/// filled in), or its last chunk ends past the end of the file. The headers decode, so the file opened, and its pixels then read black. Reads the
/// headers and the table only; None for a whole file or one whose headers do not read (the
/// decoder says why).
pub fn cut_short(path: &Path) -> Option<String> {
    use std::io::{Read, Seek, SeekFrom};
    let reader = open_reader(path).ok()?;
    // (chunk count, tiled) of each part; deep data is left to the decoder
    let parts: Vec<(usize, bool)> = reader.headers().iter().map(|h| (h.chunk_count, matches!(h.blocks, exr::meta::BlockDescription::Tiles(_)))).collect();
    if reader.headers().iter().any(|h| h.deep) {
        return None;
    }
    drop(reader);
    let chunks: usize = parts.iter().map(|p| p.0).sum();
    let mut f = BufReader::new(File::open(path).ok()?);
    let len = f.get_ref().metadata().ok()?.len();
    let mut word = [0u8; 4];
    f.read_exact(&mut word).ok()?; // magic number
    f.read_exact(&mut word).ok()?;
    let multipart = u32::from_le_bytes(word) & 0x1000 != 0;
    // a null-terminated string: its length (0: the end of a header, or of the headers)
    let text = |f: &mut BufReader<File>| -> Option<usize> {
        let mut n = 0;
        let mut c = [0u8; 1];
        loop {
            f.read_exact(&mut c).ok()?;
            if c[0] == 0 {
                return Some(n);
            }
            n += 1;
        }
    };
    // headers: attributes (name, type, size, value) up to an empty name; a multi-part file's end
    // with an empty header
    loop {
        let mut attributes = 0;
        while text(&mut f)? > 0 {
            text(&mut f)?;
            f.read_exact(&mut word).ok()?;
            let size = i32::from_le_bytes(word);
            f.seek(SeekFrom::Current(i64::from(size.max(0)))).ok()?;
            attributes += 1;
        }
        if !multipart || attributes == 0 {
            break;
        }
    }
    let table_end = f.stream_position().ok()? + 8 * chunks as u64;
    let mut offset = [0u8; 8];
    // the chunk that starts last (offset, tiled), whose end is the file's end
    let mut last = (0u64, false);
    for (part, &(count, tiled)) in parts.iter().enumerate() {
        for k in 0..count {
            f.read_exact(&mut offset).ok()?;
            let at = u64::from_le_bytes(offset);
            if at < table_end || at >= len {
                return Some(format!("{}: cut short (part {part}, chunk {} of {count} at byte {at}, the file has {len})", path.display(), k + 1));
            }
            if at >= last.0 {
                last = (at, tiled);
            }
        }
    }
    // its header (part number in a multi-part file, line or tile coordinates) then its size
    let (at, tiled) = last;
    let skip = if multipart { 4 } else { 0 } + if tiled { 16 } else { 4 };
    f.seek(SeekFrom::Start(at + skip)).ok()?;
    let size = f.read_exact(&mut word).ok().map(|_| i32::from_le_bytes(word));
    let end = size.map(|s| at + skip + 4 + u64::from(s.max(0) as u32));
    match end {
        Some(end) if end <= len => None,
        _ => Some(format!("{}: cut short (its last chunk at byte {at} ends past the file's {len} bytes)", path.display())),
    }
}

/// The largest block (the lines decompressed at once: 256 for DWAB) a real image has: 4 GiB is a
/// 16384 pixel wide DWAB block of 256 float channels. A damaged width (822 million pixels) asks
/// for 105 GB.
const MAX_BLOCK_BYTES: usize = 1 << 32;

/// The engine addresses pixel centres as f32(index) + 0.5. Beyond this side length
/// some centres round to whole pixels. Check each axis so large square plates still fit.
const MAX_DISPLAY_SIDE: usize = 1 << (f32::MANTISSA_DIGITS - 1);

/// Can `n` values of `T` be allocated now? (asked of the system, then given back: the planes are
/// then made zeroed, which costs nothing until written)
fn can_allocate<T>(n: usize) -> bool {
    // (a refusal is the answer: not reported as the program running out of memory)
    adam_core::alloc_probe::fallible(|| Vec::<T>::new().try_reserve_exact(n).is_ok())
}

fn channel_list_len(h: &exr::meta::header::Header) -> usize {
    h.channels.list.len()
}

/// Statistics of a read.
#[derive(Clone, Debug, Default)]
pub struct ReadStats {
    pub chunks: usize,
    pub seconds: f64,
    pub decoded_bytes: usize,
}

/// Is each block (layer, level, position) given once? A repeated one is an error. The block is
/// the one the decoder writes: a scan line block by its row's block (y 0 and y 1 of a 16-line
/// compression are the same block), as the EXR library finds it.
fn check_blocks_distinct(meta: &exr::meta::MetaData, chunks: &[exr::block::chunk::Chunk]) -> Result<()> {
    let mut seen = std::collections::HashSet::with_capacity(chunks.len());
    for c in chunks {
        let header = meta.headers.get(c.layer_index).ok_or_else(|| anyhow!("a block of a layer the file does not have"))?;
        let t = header.get_block_data_indices(&c.compressed_block).map_err(|e| anyhow!("a block outside the image: {e}"))?;
        let key = (c.layer_index, t.tile_index.x(), t.tile_index.y(), t.level_index.x(), t.level_index.y());
        if !seen.insert(key) {
            return Err(anyhow!("the same block twice in the offset table (a damaged file)"));
        }
    }
    Ok(())
}

/// Reads channels of a single part. `channels` = exact names as in
/// that part's header. Returns one f32 plane per requested channel, in the
/// requested order, covering the part's display window.
pub fn read_part_channels(path: &Path, part: usize, channels: &[&str]) -> Result<(Vec<PlaneF32>, ReadStats)> {
    read_part_channels_with(path, part, channels, &|_| {})
}

/// `read_part_channels`, telling `progress` how far it is (0..1: the blocks read from the file
/// for the first half, then decompressed).
pub fn read_part_channels_with(path: &Path, part: usize, channels: &[&str], progress: &(dyn Fn(f32) + Sync)) -> Result<(Vec<PlaneF32>, ReadStats)> {
    let t0 = Instant::now();
    let reader = open_reader(path)?;
    let header = reader
        .headers()
        .get(part)
        .ok_or_else(|| anyhow!("part {part} missing"))?;
    if header.deep {
        return Err(anyhow!("deep data not supported"));
    }
    // The planes cover the display window (the image format); the data is placed
    // at its position within it, the rest is zero (smaller bbox) or
    // cropped (bbox larger than the format: overscan).
    let dw = header.data_window();
    let disp = header.shared_attributes.display_window;
    // A virtual reservation can succeed even for a 592 GB display window on a small machine.
    if disp.size.x().max(disp.size.y()) > MAX_DISPLAY_SIDE {
        return Err(anyhow!("part {part}: display window {} x {} exceeds {MAX_DISPLAY_SIDE} pixels per side (a damaged file?)", disp.size.x(), disp.size.y()));
    }
    let window = Box2i::from_pos_size(disp.position.x(), disp.position.y(), disp.size.x(), disp.size.y());
    let (ox, oy) = ((dw.position.x() - disp.position.x()) as i64, (dw.position.y() - disp.position.y()) as i64);
    let (full_w, full_h) = (window.width() as i64, window.height() as i64);

    // channel index in the part -> index in the output; a channel asked for twice (two layers
    // over the same channels, `rgba` and its float copy) is read once, then copied
    let mut wanted: HashMap<usize, usize> = HashMap::new();
    let mut copies: Vec<(usize, usize)> = Vec::new();
    let mut types = Vec::new();
    for (out_i, name) in channels.iter().enumerate() {
        let ci = header
            .channels
            .list
            .iter()
            .position(|c| c.name.to_string() == *name)
            .ok_or_else(|| anyhow!("channel {name} missing from part {part}"))?;
        match wanted.get(&ci) {
            Some(&first) => copies.push((out_i, first)),
            None => {
                wanted.insert(ci, out_i);
            }
        }
        types.push(header.channels.list[ci].sample_type);
    }
    // Check the decompression and plane allocations even for plausible display windows.
    // A block past MAX_BLOCK_BYTES is refused before that: whether the system can give 105 GB
    // depends on what else runs, and when the memory went to another program between the
    // question and the decompression, the program stopped all the same.
    let block = header.max_block_byte_size();
    if block > MAX_BLOCK_BYTES {
        return Err(anyhow!("part {part}: a block of {block} bytes ({} x {} pixels, {} channels) is larger than any image's (a damaged file?)", dw.size.x(), dw.size.y(), channel_list_len(header)));
    }
    if !can_allocate::<u8>(block.saturating_mul(2)) {
        return Err(anyhow!("part {part}: a block of {block} bytes ({} x {} pixels, {} channels) is more memory than there is (a damaged file?)", dw.size.x(), dw.size.y(), channel_list_len(header)));
    }
    if !can_allocate::<f32>(window.area().saturating_mul(channels.len())) {
        return Err(anyhow!("part {part}: an image of {} x {} pixels is more memory than there is (a damaged file?)", window.width(), window.height()));
    }
    let mut planes: Vec<PlaneF32> = channels.iter().map(|_| PlaneF32::zeros(window)).collect();
    let channel_list = header.channels.clone();
    let width = window.width();

    let chunks = reader
        // (The full-size level only. A texture with its smaller copies inside, mip or rip levels, gave every
        // level's blocks, each placed in its own level's coordinates: the smaller copies were written over the
        // top left of the image, in whichever order the cores finished.)
        .filter_chunks(false, |_meta, _tile, block| block.layer == part && block.level == exr::math::Vec2(0, 0))
        .map_err(|e| anyhow!("offset tables: {e}"))?;
    let mut stats = ReadStats::default();
    stats.chunks = chunks.expected_chunk_count();
    let meta = chunks.meta_data().clone();

    // The compressed blocks are read first (sequential file read), then each one is
    // decompressed and copied on a core of Gear Comp's shared pool. No pool of the
    // EXR library's own: its threads spun idle (32 s of CPU per 345 MB image)
    // and several images decoded at once got in each other's way instead of adding up.
    let total = stats.chunks.max(1) as f32;
    let mut read_n = 0usize;
    let raw: Vec<exr::block::chunk::Chunk> = chunks
        .inspect(|_| {
            read_n += 1;
            if read_n % 64 == 0 {
                progress(0.5 * read_n as f32 / total);
            }
        })
        .collect::<std::result::Result<_, _>>()
        .map_err(|e| anyhow!("reading blocks: {e}"))?;
    progress(0.5);
    // The blocks are decompressed on several cores, each writing the rows of its own block into
    // the planes (below): two entries of the offset table for the same block (a damaged file)
    // would have two cores write the same rows at once.
    check_blocks_distinct(&meta, &raw).map_err(|e| anyhow!("part {part}: {e}"))?;
    let done = std::sync::atomic::AtomicUsize::new(0);
    struct Rows(Vec<(*mut f32, usize)>);
    unsafe impl Sync for Rows {}
    unsafe impl Send for Rows {}
    let rows = Rows(planes.iter_mut().map(|p| (p.data.as_mut_ptr(), p.width())).collect());
    let rows = &rows;
    use rayon::prelude::*;
    let sizes: Vec<usize> = raw
        .into_par_iter()
        .map(|chunk| -> Result<usize> {
            let block = exr::block::UncompressedBlock::decompress_chunk(chunk, &meta, false).map_err(|e| anyhow!("decompress: {e}"))?;
            for line in block.lines(&channel_list) {
                let Some(&out_i) = wanted.get(&line.location.channel) else { continue };
                // position in the display window, row cropped to it
                let y = line.location.position.y() as i64 + oy;
                let x = line.location.position.x() as i64 + ox;
                let n = line.location.sample_count as i64;
                if y < 0 || y >= full_h {
                    continue;
                }
                let (a, b) = ((-x).max(0), n.min(full_w - x));
                if a >= b {
                    continue;
                }
                let (base, w) = rows.0[out_i];
                // SAFETY: each (plane, row) is written only by the block that contains that row
                let dst = unsafe { std::slice::from_raw_parts_mut(base.add(y as usize * w + (x + a) as usize), (b - a) as usize) };
                let (a, b) = (a as usize, b as usize);
                match types[out_i] {
                    ExrSampleType::F16 => {
                        for (d, v) in dst.iter_mut().zip(line.value[a * 2..b * 2].chunks_exact(2)) {
                            *d = half::f16::from_le_bytes([v[0], v[1]]).to_f32();
                        }
                    }
                    ExrSampleType::F32 => {
                        for (d, v) in dst.iter_mut().zip(line.value[a * 4..b * 4].chunks_exact(4)) {
                            *d = f32::from_le_bytes([v[0], v[1], v[2], v[3]]);
                        }
                    }
                    ExrSampleType::U32 => {
                        for (d, v) in dst.iter_mut().zip(line.value[a * 4..b * 4].chunks_exact(4)) {
                            *d = u32::from_le_bytes([v[0], v[1], v[2], v[3]]) as f32;
                        }
                    }
                }
            }
            let k = done.fetch_add(1, std::sync::atomic::Ordering::Relaxed) + 1;
            if k % 64 == 0 {
                progress(0.5 + 0.5 * k as f32 / total);
            }
            Ok(block.data.len())
        })
        .collect::<Result<_>>()?;
    progress(1.0);
    stats.decoded_bytes = sizes.iter().sum();
    let _ = width;
    for (to, from) in copies {
        planes[to] = planes[from].clone();
    }

    stats.seconds = t0.elapsed().as_secs_f64();
    Ok((planes, stats))
}

/// Finds the "beauty" part: the one containing R, G, B (no layer prefix).
pub fn find_beauty_part(info: &ExrInfo) -> Option<usize> {
    info.parts
        .iter()
        .find(|p| {
            let names: Vec<&str> = p.channels.iter().map(|c| c.name.as_str()).collect();
            names.contains(&"R") && names.contains(&"G") && names.contains(&"B")
        })
        .map(|p| p.index)
}

/// Writes an RGBA image (`rgba`: w × h pixels of 4 values, top row first) as a single-part
/// scan-line EXR, ZIP compressed, in half or float. Through a temporary file renamed at the end:
/// never a half-written image under the name.
pub fn write_rgba(path: &Path, w: usize, h: usize, rgba: &[f32], half_float: bool) -> Result<()> {
    use exr::prelude::*;
    if rgba.len() != w * h * 4 || w == 0 || h == 0 {
        return Err(anyhow!("{} values for an RGBA image of {w} x {h}", rgba.len()));
    }
    let enc = Encoding { compression: Compression::ZIP16, blocks: Blocks::ScanLines, line_order: LineOrder::Increasing };
    let tmp = path.with_extension(format!("exr.tmp-{}", std::process::id()));
    let px = |x: usize, y: usize| {
        let i = (y * w + x) * 4;
        (rgba[i], rgba[i + 1], rgba[i + 2], rgba[i + 3])
    };
    let res = if half_float {
        let ch = SpecificChannels::rgba(|Vec2(x, y): Vec2<usize>| {
            let (r, g, b, a) = px(x, y);
            (f16::from_f32(r), f16::from_f32(g), f16::from_f32(b), f16::from_f32(a))
        });
        Image::from_layer(Layer::new((w, h), LayerAttributes::default(), enc, ch)).write().to_file(&tmp)
    } else {
        let ch = SpecificChannels::rgba(|Vec2(x, y): Vec2<usize>| px(x, y));
        Image::from_layer(Layer::new((w, h), LayerAttributes::default(), enc, ch)).write().to_file(&tmp)
    };
    if let Err(e) = res.map_err(|e| anyhow!("writing EXR {}: {e}", path.display())).and_then(|_| adam_core::platform::rename_replacing(&tmp, path).context("renaming the EXR")) {
        let _ = std::fs::remove_file(&tmp);
        return Err(e);
    }
    Ok(())
}

/// MurmurHash3 (32 bits, x86) of `data`: the hash Cryptomatte names are identified by.
pub fn murmur3_32(data: &[u8], seed: u32) -> u32 {
    let (c1, c2) = (0xcc9e_2d51u32, 0x1b87_3593u32);
    let mut h = seed;
    let mix = |k: u32| k.wrapping_mul(c1).rotate_left(15).wrapping_mul(c2);
    let mut blocks = data.chunks_exact(4);
    for b in &mut blocks {
        h ^= mix(u32::from_le_bytes([b[0], b[1], b[2], b[3]]));
        h = h.rotate_left(13).wrapping_mul(5).wrapping_add(0xe654_6b64);
    }
    let tail = blocks.remainder();
    if !tail.is_empty() {
        let k = tail.iter().rev().fold(0u32, |k, &b| (k << 8) | b as u32);
        h ^= mix(k);
    }
    h ^= data.len() as u32;
    h ^= h >> 16;
    h = h.wrapping_mul(0x85eb_ca6b);
    h ^= h >> 13;
    h = h.wrapping_mul(0xc2b2_ae35);
    h ^ (h >> 16)
}

/// The Cryptomatte ID of a name: its MurmurHash3, kept a normal float (exponent neither 0 nor
/// 255), as renderers write it.
pub fn crypto_id(name: &str) -> u32 {
    let h = murmur3_32(name.as_bytes(), 0);
    let e = (h >> 23) & 0xff;
    if e == 0 || e == 255 {
        h ^ 1 << 23
    } else {
        h
    }
}

/// A JSON string of `s`, ASCII only (`\uXXXX` beyond, as Python's json writes it): an EXR text
/// attribute holds one byte per character.
fn json_ascii(s: &str) -> String {
    let mut o = String::with_capacity(s.len() + 2);
    o.push('"');
    for c in s.chars() {
        match c {
            '"' => o.push_str("\\\""),
            '\\' => o.push_str("\\\\"),
            ' '..='~' => o.push(c),
            _ => {
                let mut b = [0u16; 2];
                for u in c.encode_utf16(&mut b) {
                    o.push_str(&format!("\\u{u:04x}"));
                }
            }
        }
    }
    o.push('"');
    o
}

/// Writes a Cryptomatte layer as a multi-part EXR laid out like a render's: parts `<layer>00`,
/// `<layer>01`, `<layer>02` of four float channels (ID, coverage, ID, coverage), each carrying the
/// `cryptomatte/<key>/…` attributes and the manifest (name → ID). `planes`: per rank, strongest
/// first, its ID (bits as a float) and its coverage, w × h each, top row first (six ranks,
/// twelve planes), taken as they are. `edges` (six planes: R, G, B of rank 0 then of rank 1):
/// how far the two strongest objects' own colours are from the plate's in their soft edges,
/// written in half as parts `<layer>edge0` and `<layer>edge1` (R, G, B, A = 0), without the
/// Cryptomatte attributes. Through a temporary file renamed at the end.
pub fn write_cryptomatte(
    path: &Path,
    w: usize,
    h: usize,
    layer: &str,
    manifest: &[(String, u32)],
    planes: Vec<Vec<f32>>,
    edges: Option<Vec<Vec<f32>>>,
) -> Result<()> {
    use exr::meta::attribute::{AttributeValue, Text};
    use exr::prelude::*;
    if planes.len() != 12 || planes.iter().any(|p| p.len() != w * h) || w == 0 || h == 0 {
        return Err(anyhow!("a Cryptomatte of {w} x {h} needs twelve planes of as many pixels"));
    }
    if edges.as_ref().is_some_and(|e| e.len() != 6 || e.iter().any(|p| p.len() != w * h)) {
        return Err(anyhow!("the edge colours of a {w} x {h} Cryptomatte need six planes of as many pixels"));
    }
    if !layer.chars().all(|c| c.is_ascii_graphic()) {
        return Err(anyhow!("Cryptomatte layer name « {layer} »: ASCII only"));
    }
    let key = format!("{:08x}", murmur3_32(layer.as_bytes(), 0))[..7].to_string();
    let json = format!("{{{}}}", manifest.iter().map(|(n, id)| format!("{}:\"{id:08x}\"", json_ascii(n))).collect::<Vec<_>>().join(","));
    let mut other = HashMap::new();
    for (field, value) in [("name", layer), ("hash", "MurmurHash3_32"), ("conversion", "uint32_to_float32"), ("manifest", json.as_str())] {
        other.insert(Text::new_or_panic(format!("cryptomatte/{key}/{field}")), AttributeValue::Text(Text::new_or_panic(value)));
    }
    let enc = Encoding { compression: Compression::ZIP16, blocks: Blocks::ScanLines, line_order: LineOrder::Increasing };
    let mut planes = planes.into_iter();
    let mut layers: Vec<_> = (0..3)
        .map(|p| {
            let name = format!("{layer}{p:02}");
            let chans: Vec<_> = ["R", "G", "B", "A"]
                .into_iter()
                .map(|c| AnyChannel { name: Text::new_or_panic(format!("{name}.{c}")), sample_data: FlatSamples::F32(planes.next().expect("twelve")), quantize_linearly: true, sampling: Vec2(1, 1) })
                .collect();
            let mut attrs = LayerAttributes::named(name.as_str());
            attrs.other = other.clone();
            Layer::new((w, h), attrs, enc, AnyChannels::sort(SmallVec::from_vec(chans)))
        })
        .collect();
    if let Some(edges) = edges {
        let mut edges = edges.into_iter();
        for r in 0..2 {
            let name = format!("{layer}edge{r}");
            let chans: Vec<_> = ["R", "G", "B", "A"]
                .into_iter()
                .map(|c| {
                    // half: a colour (Gear Comp reads it as an image layer, not as exact data)
                    let data: Vec<f16> =
                        if c == "A" { vec![f16::ZERO; w * h] } else { edges.next().expect("six").into_iter().map(f16::from_f32).collect() };
                    AnyChannel {
                        name: Text::new_or_panic(format!("{name}.{c}")),
                        sample_data: FlatSamples::F16(data),
                        quantize_linearly: true,
                        sampling: Vec2(1, 1),
                    }
                })
                .collect();
            layers.push(Layer::new((w, h), LayerAttributes::named(name.as_str()), enc, AnyChannels::sort(SmallVec::from_vec(chans))));
        }
    }
    let tmp = path.with_extension(format!("exr.tmp-{}", std::process::id()));
    let res = Image::from_layers(ImageAttributes::new(IntegerBounds::from_dimensions((w, h))), layers).write().to_file(&tmp);
    if let Err(e) = res.map_err(|e| anyhow!("writing EXR {}: {e}", path.display())).and_then(|_| adam_core::platform::rename_replacing(&tmp, path).context("renaming the EXR")) {
        let _ = std::fs::remove_file(&tmp);
        return Err(e);
    }
    Ok(())
}

/// The strings of a JSON object of strings (`{"name":"value",…}`, as a Cryptomatte manifest is
/// written), in order; None when it is not one.
fn json_string_pairs(text: &str) -> Option<Vec<(String, String)>> {
    let mut it = text.trim().chars().peekable();
    let skip = |it: &mut std::iter::Peekable<std::str::Chars>| {
        while it.peek().is_some_and(|c| c.is_whitespace()) {
            it.next();
        }
    };
    let string = |it: &mut std::iter::Peekable<std::str::Chars>| -> Option<String> {
        if it.next()? != '"' {
            return None;
        }
        let mut s = String::new();
        let mut pending: Option<u32> = None;
        loop {
            let c = it.next()?;
            match c {
                '"' => return Some(s),
                '\\' => {
                    let e = it.next()?;
                    let ch = match e {
                        'n' => '\n',
                        't' => '\t',
                        'r' => '\r',
                        'b' => '\u{8}',
                        'f' => '\u{c}',
                        'u' => {
                            let hex: String = (0..4).filter_map(|_| it.next()).collect();
                            let u = u32::from_str_radix(&hex, 16).ok()?;
                            if (0xd800..0xdc00).contains(&u) {
                                pending = Some(u);
                                continue;
                            }
                            let u = match pending.take() {
                                Some(hi) if (0xdc00..0xe000).contains(&u) => 0x10000 + ((hi - 0xd800) << 10) + (u - 0xdc00),
                                _ => u,
                            };
                            char::from_u32(u)?
                        }
                        other => other,
                    };
                    s.push(ch);
                }
                c => s.push(c),
            }
        }
    };
    skip(&mut it);
    if it.next()? != '{' {
        return None;
    }
    let mut out = Vec::new();
    loop {
        skip(&mut it);
        match it.peek()? {
            '}' => return Some(out),
            ',' => {
                it.next();
                continue;
            }
            _ => {}
        }
        let k = string(&mut it)?;
        skip(&mut it);
        if it.next()? != ':' {
            return None;
        }
        skip(&mut it);
        let v = string(&mut it)?;
        out.push((k, v));
    }
}

/// A renderer may keep all the manifests in the first header. Match the requested layer
/// by its advertised name and use only the manifest with the same key.
fn layer_manifest<'a>(parts: &'a [PartInfo], layer: &str) -> Option<&'a str> {
    let tags = || parts.iter().flat_map(|p| &p.text_attributes).filter_map(|(k, v)| {
        let (key, field) = k.strip_prefix("cryptomatte/")?.split_once('/')?;
        Some((key, field, v.as_str()))
    });
    let mut keys = tags().filter_map(|(key, field, value)| (field == "name" && value == layer).then_some(key));
    keys.find_map(|key| tags().find_map(|(id, field, json)| (id == key && field == "manifest").then_some(json)))
}

/// Reads back a Cryptomatte layer written by `write_cryptomatte`: width, height, manifest (name →
/// ID) and the twelve planes (per rank, its ID as float bits and its coverage).
pub fn read_cryptomatte(path: &Path, layer: &str) -> Result<(usize, usize, Vec<(String, u32)>, Vec<Vec<f32>>)> {
    let inf = info(path)?;
    let mut planes = Vec::with_capacity(12);
    let mut manifest = layer_manifest(&inf.parts, layer).and_then(json_string_pairs);
    let mut size = None;
    for p in 0..3 {
        let name = format!("{layer}{p:02}");
        let part =
            inf.parts.iter().find(|q| q.name.as_deref() == Some(name.as_str())).ok_or_else(|| anyhow!("{}: no part {name}", path.display()))?;
        // Preserve the old reading of an unlabelled manifest on the rank itself.
        let named = |k: &str| k.starts_with("cryptomatte/") && k.ends_with("/name");
        if manifest.is_none() && !part.text_attributes.iter().any(|(k, _)| named(k)) {
            manifest = part
                .text_attributes
                .iter()
                .find(|(k, _)| k.starts_with("cryptomatte/") && k.ends_with("/manifest"))
                .and_then(|(_, v)| json_string_pairs(v));
        }
        let chans: Vec<String> = ["R", "G", "B", "A"].iter().map(|c| format!("{name}.{c}")).collect();
        let refs: Vec<&str> = chans.iter().map(String::as_str).collect();
        let (got, _) = read_part_channels(path, part.index, &refs)?;
        let (w, h) = (part.data_window.width(), part.data_window.height());
        if *size.get_or_insert((w, h)) != (w, h) {
            return Err(anyhow!("{}: the Cryptomatte's parts differ in size", path.display()));
        }
        planes.extend(got.into_iter().map(|g| g.data));
    }
    let manifest = manifest.ok_or_else(|| anyhow!("{}: no Cryptomatte manifest", path.display()))?;
    let manifest = manifest.into_iter().filter_map(|(n, hex)| u32::from_str_radix(&hex, 16).ok().map(|id| (n, id))).collect();
    let (w, h) = size.unwrap_or((0, 0));
    Ok((w, h, manifest, planes))
}

#[cfg(test)]
mod read_tests {
    use super::*;

    /// A Cryptomatte written then read back: same manifest (names beyond ASCII too), same planes.
    #[test]
    fn cryptomatte_reads_back() {
        let dir = std::env::temp_dir().join(format!("adam_exr_crypto_{}", std::process::id()));
        std::fs::create_dir_all(&dir).unwrap();
        let path = dir.join("c.exr");
        let (w, h) = (5, 3);
        let manifest = vec![("/arbre_1/feuilles".to_string(), crypto_id("/arbre_1/feuilles")), ("/tête \"x\"".to_string(), crypto_id("/tête \"x\""))];
        let planes: Vec<Vec<f32>> =
            (0..12).map(|k| (0..w * h).map(|i| if k % 2 == 0 { f32::from_bits(manifest[i % 2].1) } else { i as f32 / 20.0 }).collect()).collect();
        write_cryptomatte(&path, w, h, "crypto_ai", &manifest, planes.clone(), None).unwrap();
        let (rw, rh, m, p) = read_cryptomatte(&path, "crypto_ai").unwrap();
        assert_eq!((rw, rh), (w, h));
        let mut want = manifest.clone();
        let mut got = m.clone();
        want.sort();
        got.sort();
        assert_eq!(got, want);
        for k in 0..12 {
            assert_eq!(p[k].iter().map(|v| v.to_bits()).collect::<Vec<_>>(), planes[k].iter().map(|v| v.to_bits()).collect::<Vec<_>>(), "plane {k}");
        }
        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn read_the_requested_manifest_from_the_first_part() {
        use exr::prelude::*;
        let path = std::env::temp_dir().join(format!("adam-exr-headers-{}.exr", std::process::id()));
        let mut layers = Vec::new();
        for name in ["rgba", "CryptoObject00", "CryptoObject01", "CryptoObject02", "CryptoOther00", "CryptoOther01", "CryptoOther02"] {
            let mut attrs = LayerAttributes::named(name);
            if name == "rgba" {
                for (id, layer) in [("a1b2c3d", "CryptoMaterial"), ("321abcd", "CryptoObject")] {
                    for (field, value) in [("name", layer.to_string()), ("manifest", format!("{{\"{layer}\":\"00000042\"}}"))] {
                        attrs.other.insert(Text::new_or_panic(format!("cryptomatte/{id}/{field}")), AttributeValue::Text(Text::new_or_panic(value)));
                    }
                }
            }
            let channels = ["R", "G", "B", "A"].map(|c| {
                let key = if name == "rgba" { c.to_string() } else { format!("{name}.{c}") };
                AnyChannel::new(Text::new_or_panic(key), FlatSamples::F32(vec![0.25]))
            });
            layers.push(Layer::new((1, 1), attrs, Encoding::default(), AnyChannels::sort(SmallVec::from_vec(channels.into()))));
        }
        let attrs = ImageAttributes::new(IntegerBounds::from_dimensions(Vec2(1, 1)));
        Image::from_layers(attrs, layers).write().to_file(&path).unwrap();
        let (_, _, names, planes) = read_cryptomatte(&path, "CryptoObject").unwrap();
        assert_eq!(names, [("CryptoObject".to_owned(), 0x42)]);
        assert_eq!(planes, vec![vec![0.25]; 12]);
        assert!(read_cryptomatte(&path, "CryptoOther").is_err());
        let _ = std::fs::remove_file(path);
    }

    /// Two entries of the offset table for one block: an error, not two cores writing the same
    /// rows (the planes are written through raw pointers, one block per row range).
    #[test]
    fn a_block_listed_twice_is_refused() {
        let dir = std::env::temp_dir().join(format!("adam_exr_twice_{}", std::process::id()));
        std::fs::create_dir_all(&dir).unwrap();
        let path = dir.join("twice.exr");
        let (w, h) = (16, 64);
        let px: Vec<f32> = (0..w * h).flat_map(|i| [0.25, 0.5, i as f32 * 0.001, 1.0]).collect();
        write_rgba(&path, w, h, &px, false).unwrap();
        assert!(read_part_channels(&path, 0, &["R", "G", "B", "A"]).is_ok());
        let mut f = std::fs::read(&path).unwrap();
        // the offset table: 64 rows of 16 lines = 4 u64 offsets, the first one pointing just past the table
        let u64_at = |f: &[u8], p: usize| u64::from_le_bytes(f[p..p + 8].try_into().unwrap());
        let table = (0..f.len() - 40)
            .find(|&p| {
                let v: Vec<u64> = (0..4).map(|k| u64_at(&f, p + 8 * k)).collect();
                v[0] == (p + 32) as u64 && v.windows(2).all(|x| x[0] < x[1]) && v[3] < f.len() as u64
            })
            .expect("offset table");
        let good = f.clone();
        let first = f[table..table + 8].to_vec();
        f[table + 8..table + 16].copy_from_slice(&first);
        std::fs::write(&path, &f).unwrap();
        let e = read_part_channels(&path, 0, &["R", "G", "B", "A"]).err().expect("refused");
        assert!(format!("{e:#}").contains("twice"), "{e:#}");
        // the second block saying it starts at row 1 instead of 16: rows 0 to 15 again
        let mut f = good;
        let second = u64_at(&f, table + 8) as usize;
        f[second..second + 4].copy_from_slice(&1i32.to_le_bytes());
        std::fs::write(&path, &f).unwrap();
        let e = read_part_channels(&path, 0, &["R", "G", "B", "A"]).err().expect("refused");
        assert!(format!("{e:#}").contains("twice"), "{e:#}");
        let _ = std::fs::remove_dir_all(&dir);
    }

    /// A channel asked for twice in one read (two layers over the same channels: `rgba` and
    /// its float copy, in a plain RGBA file) fills both outputs, not only the last one.
    #[test]
    fn a_channel_asked_twice_fills_both() {
        let dir = std::env::temp_dir().join(format!("adam_exr_dup_{}", std::process::id()));
        std::fs::create_dir_all(&dir).unwrap();
        let path = dir.join("plain.exr");
        let (w, h) = (16, 8);
        let px: Vec<f32> = (0..w * h).flat_map(|i| [0.25, 0.5, 0.75 + i as f32 * 0.001, 1.0]).collect();
        write_rgba(&path, w, h, &px, false).unwrap();
        let (planes, _) = read_part_channels(&path, 0, &["R", "G", "B", "A", "R", "G", "B", "A"]).unwrap();
        assert_eq!(planes.len(), 8);
        for c in 0..4 {
            assert_eq!(planes[c].data, planes[c + 4].data, "channel {c}");
            assert!(planes[c].data.iter().all(|&v| v > 0.0), "channel {c} left blank");
        }
        let _ = std::fs::remove_dir_all(&dir);
    }

    /// A damaged size in an EXR's header (no checksum guards it) is an error, not a stop of the
    /// program: a data window 822 million pixels wide asked the decompression for 105 GB, a display
    /// window a billion pixels high asked the planes for 592 GB ("memory allocation of ... bytes failed").
    #[test]
    fn a_damaged_exr_size_is_an_error_not_a_crash() {
        let dir = std::env::temp_dir().join(format!("adam_exr_damaged_{}", std::process::id()));
        std::fs::create_dir_all(&dir).unwrap();
        let path = dir.join("good.exr");
        let (w, h) = (37, 23);
        let px: Vec<f32> = (0..w * h).flat_map(|i| [0.25, 0.5, i as f32 / 1000.0, 1.0]).collect();
        write_rgba(&path, w, h, &px, true).unwrap();
        let good = std::fs::read(&path).unwrap();
        // the box (xmin, ymin, xmax, ymax) of attribute `name`, one value changed
        let damaged = |name: &str, k: usize, v: i32| {
            let mut b = good.clone();
            let key = format!("{name}\0box2i\0");
            let at = b.windows(key.len()).position(|s| s == key.as_bytes()).unwrap() + key.len() + 4 + 4 * k;
            b[at..at + 4].copy_from_slice(&v.to_le_bytes());
            let p = dir.join(format!("{name}.exr"));
            std::fs::write(&p, b).unwrap();
            p
        };
        let wide = damaged("dataWindow", 2, 822_083_620);
        let high = damaged("displayWindow", 3, 999_999_999);
        let r_wide = read_part_channels(&wide, 0, &["R", "G", "B", "A"]).map(|_| ());
        let r_high = read_part_channels(&high, 0, &["R", "G", "B", "A"]).map(|_| ());
        // xmax is inclusive, so this is one pixel over the limit.
        let broad = damaged("displayWindow", 2, MAX_DISPLAY_SIDE as i32);
        let r_broad = read_part_channels(&broad, 0, &["R"]).map(|_| ());
        let r_good = read_part_channels(&path, 0, &["R", "G", "B", "A"]);
        let _ = std::fs::remove_dir_all(&dir);
        // Both checks precede allocation, regardless of how much memory the OS will promise.
        assert!(r_wide.as_ref().is_err_and(|e| e.to_string().contains("larger than any image")), "{r_wide:?}");
        assert!(r_high.as_ref().is_err_and(|e| e.to_string().contains("display window")), "{r_high:?}");
        assert!(r_broad.as_ref().is_err_and(|e| e.to_string().contains("display window")), "{r_broad:?}");
        let (planes, _) = r_good.unwrap();
        assert_eq!((planes[0].width(), planes[0].height(), planes[1].data[5]), (37, 23, 0.5));
    }

    /// A file cut short opens (its headers are whole) but its pixels do not read: told apart from a
    /// whole one, single and multi-part, before any decoding.
    #[test]
    fn a_file_cut_short_is_told() {
        use exr::prelude::*;
        let dir = std::env::temp_dir().join(format!("adam_exr_cut_{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(&dir).unwrap();
        let one = dir.join("one.exr");
        write_rgba_file(&one, 64, 48, |x, y| (x as f32 / 64.0, y as f32 / 48.0, 0.5f32, 1.0f32)).unwrap();
        let two = dir.join("two.exr");
        let layer = |name: &str, v: f32| Layer::new((32, 16), LayerAttributes::named(name), Encoding::FAST_LOSSLESS, AnyChannels::sort(vec![AnyChannel::new("Y", FlatSamples::F32(vec![v; 32 * 16]))].into()));
        let layers: Layers<AnyChannels<FlatSamples>> = vec![layer("a", 0.25), layer("b", 0.75)].into();
        Image::from_layers(ImageAttributes::new(IntegerBounds::from_dimensions((32, 16))), layers).write().to_file(&two).unwrap();
        for p in [&one, &two] {
            assert_eq!(cut_short(p), None, "{}", p.display());
            let bytes = std::fs::read(p).unwrap();
            // two thirds (chunks past the end), one byte short (the last chunk cut)
            for keep in [bytes.len() * 2 / 3, bytes.len() - 1] {
                let cut = dir.join(format!("cut_{keep}_{}", p.file_name().unwrap().to_string_lossy()));
                std::fs::write(&cut, &bytes[..keep]).unwrap();
                assert!(info(&cut).is_ok(), "the headers of {} read", cut.display());
                assert!(cut_short(&cut).is_some_and(|w| w.contains("cut short")), "{}", cut.display());
            }
        }
        // not an EXR at all: the decoder's business
        let junk = dir.join("junk.exr");
        std::fs::write(&junk, b"not an exr").unwrap();
        assert_eq!(cut_short(&junk), None);
        let _ = std::fs::remove_dir_all(&dir);
    }
}

#[cfg(test)]
mod crypto_tests {
    use super::*;

    #[test]
    fn murmur_matches_the_reference() {
        // MurmurHash3_x86_32 test vectors, and an ID of a Karma render's manifest
        assert_eq!(murmur3_32(b"", 0), 0);
        assert_eq!(murmur3_32(b"", 1), 0x514e_28b7);
        assert_eq!(murmur3_32(b"Hello, world!", 0x9747_b28c), 0x2488_4cba);
        assert_eq!(murmur3_32(b"abc", 0), 0xb3dd_93fa);
        // an ID the Python writer of the Crypto IA project gave (05_tests, manifest.json)
        assert_eq!(crypto_id("/bateau_10"), 0x8f72_bf01);
        // the manifest's names in ASCII JSON, as Python's json writes them
        let j = json_ascii("/arbre_1/fenêtre 🌳");
        assert!(j.is_ascii() && j.contains("fen") && j.contains("u00eatre") && j.contains("ud83c") && j.contains("udf33"), "{j}");
        assert_eq!(json_ascii("a\"b\\c"), r#""a\"b\\c""#);
    }

    /// A tiled file with its smaller copies inside (mip levels) reads as its full-size level, whole.
    #[test]
    fn a_mip_mapped_file_reads_its_full_size_level() {
        use exr::prelude::*;
        let dir = std::env::temp_dir().join(format!("adam_exr_mip_{}", std::process::id()));
        std::fs::create_dir_all(&dir).unwrap();
        let path = dir.join("mip.exr");
        // 64 x 64 at 0.25; its six smaller copies at 0.75, to tell them apart
        let level_data = (0..7).map(|l| FlatSamples::F32(vec![if l == 0 { 0.25 } else { 0.75 }; (64usize >> l) * (64usize >> l)])).collect();
        let levels = Levels::Mip { rounding_mode: exr::math::RoundingMode::Down, level_data };
        let encoding = Encoding { compression: Compression::Uncompressed, blocks: Blocks::Tiles(Vec2(32, 32)), line_order: LineOrder::Increasing };
        let layer = Layer::new((64, 64), LayerAttributes::named("a"), encoding, AnyChannels::sort(SmallVec::from_vec(vec![AnyChannel::new("Y", levels)])));
        let written = Image::from_layer(layer).write().to_file(&path);
        let read = read_part_channels(&path, 0, &["Y"]);
        // (the folder goes before any assert, failed or not)
        let _ = std::fs::remove_dir_all(&dir);
        written.unwrap();
        let (planes, _) = read.unwrap();
        assert_eq!((planes[0].width(), planes[0].data.len()), (64, 64 * 64));
        let wrong = planes[0].data.iter().filter(|v| **v != 0.25).count();
        assert_eq!(wrong, 0, "{wrong} pixels of a smaller copy in the image");
    }
}
