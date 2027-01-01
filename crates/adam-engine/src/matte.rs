//! Matte node: the matte of an object picked by clicks in the viewer and followed through the
//! shot. The mattes are computed in Gear Comp's window (segmentation model, adam-matte) and
//! kept in a file beside the scene (`.gcmatte`); this node only reads them back, so a render
//! (farm, other workstation) gives the same image without the model.
//!
//! File: "GCMATTE3", then per frame: frame (i32), width, height (u32), byte count (u32) and the
//! alpha as half floats (row by row, y down), lz4-compressed; then the colour maps of the edge
//! refinement: grid width, height (u32, 0 when none), byte count (u32) and CELL_VALUES half
//! floats per cell, lz4-compressed; then the mixed zone: byte count (u32, 0 when none) and one
//! half float per pixel of the matte, lz4-compressed. Little endian. "GCMATTE1" and "GCMATTE2"
//! files are still read (their mattes only: the colour maps are made again).
//!
//! The clicks each frame's matte was computed from (`Store::set_clicks`: a fingerprint of the
//! object's clicks, model and settings) are kept in one more record of the same shape, so that
//! a reader that does not know it still reads the file: frame `i32::MIN`, 0 × 0, its bytes four
//! zero bytes, "GCCLICK1", then per frame the frame (i32) and the fingerprint (u64), no colour
//! maps, no mixed zone. The zeros come first because such a reader takes a matte's first four
//! bytes for its size once decompressed: it finds 0, so decoding that record costs nothing and
//! fails at once, never asking for memory. A file without the record (written before) has
//! mattes of unknown clicks.
//!
//! Edge refinement: where the shot's colours are mixed (the object's and the rest's found
//! around, as among a tree's branches against the sky) near the model's edge, or within reach
//! inside its object (`zone`), each full-resolution pixel's colour says how much of it is the
//! object's colour around it rather than the rest's (a key learnt from the shot itself);
//! elsewhere the model's matte, firmed up.

use crate::*;
use std::collections::{BTreeMap, BTreeSet, HashMap, VecDeque};
use std::path::{Path, PathBuf};

/// What the node outputs.
pub const MATTE_OUTPUTS: [&str; 3] = ["Alpha", "Premultiplied", "Matte only"];

/// One object of a Matte: its clicks, its mattes and its own edge settings. Each object is
/// followed by the model on its own; the node's matte is the union of its objects'.
#[derive(Clone, Debug, PartialEq, serde::Serialize, serde::Deserialize)]
#[serde(default)]
pub struct MatteObject {
    /// Stable within the node (file name, the model's memory).
    pub id: u32,
    /// Clicks per key frame: full-resolution pixels (y up) and 1 (the object) or 0 (not it).
    pub keys: BTreeMap<i32, Vec<[f32; 3]>>,
    /// Matte file; relative paths are read from the scene's folder.
    pub file: String,
    /// Moves the edge: > 0 grows the matte, < 0 shrinks it (−1..1).
    pub choke: f32,
    /// Width of the edge's transition (0 hard, 1 as computed).
    pub softness: f32,
    /// Edge refinement by colour: 0 the model's edge, 1 the colours' fully (0..1).
    pub edges: f32,
    /// How deep inside the model's object the colours may still open gaps of what is behind it
    /// (sky deep in a tree), as a share of the image's long side; outside it they only follow
    /// its edge (`edge_band`). 0 (the default): along the edge only, on both sides.
    pub reach: f32,
    /// The model's confidence per frame it followed (the quality it predicts for its matte,
    /// 0..1; negative: the object lost): the frames to check first.
    #[serde(skip_serializing_if = "BTreeMap::is_empty")]
    pub confidence: BTreeMap<i32, f32>,
    /// Frames whose matte the AI server drew (its edges and hair, guided by the model's own
    /// matte): kept as they are, the colours do not refine them again.
    #[serde(skip_serializing_if = "BTreeSet::is_empty")]
    pub ai_edges: BTreeSet<i32>,
    /// A tree against the sky: each frame computed is split again by colour between the object
    /// and the sky the model filled in between its branches (adam_matte::sky).
    #[serde(skip_serializing_if = "std::ops::Not::not")]
    pub sky: bool,
    /// Of the model's three answers to a first click: 0 the whole object (the largest), 1 a
    /// part (the middle one), 2 a smaller part (a car's mirror, not the car).
    #[serde(skip_serializing_if = "is_zero")]
    pub part: u32,
}

fn is_zero(v: &u32) -> bool {
    *v == 0
}

impl Default for MatteObject {
    fn default() -> Self {
        MatteObject { id: 0, keys: BTreeMap::new(), file: String::new(), choke: 0.0, softness: 1.0, edges: 1.0, reach: 0.0, confidence: BTreeMap::new(), ai_edges: BTreeSet::new(), sky: false, part: 0 }
    }
}

/// Below this confidence a followed frame is doubtful. On DAVIS 2017 (one click on the first
/// frame) it marks 15 % of the frames, 77 % of them truly wrong, and at least one frame of 32 of
/// the 41 objects the model loses.
pub const MATTE_DOUBT: f32 = 0.85;

impl MatteParams {
    /// Frames the model followed, and whether it doubts any object there (a key frame, clicked
    /// by the artist, is never doubtful). An object gone is doubtful on the frame it goes or comes
    /// back only: one leaving the shot is not a doubt for the rest of it.
    pub fn followed(&self) -> BTreeMap<i32, bool> {
        let mut out = BTreeMap::new();
        for o in &self.objects {
            let present = |f: i32| o.confidence.get(&f).is_some_and(|c| *c >= 0.0);
            for (&f, &c) in &o.confidence {
                let doubt = !o.keys.contains_key(&f) && if c < 0.0 { present(f - 1) || present(f + 1) } else { c < MATTE_DOUBT };
                *out.entry(f).or_insert(false) |= doubt;
            }
        }
        out
    }
}

impl MatteObject {
    /// The alpha range mapped onto 0..1 (choke and softness), for the kernel.
    pub fn levels(&self) -> (f32, f32) {
        let c = 0.5 - 0.5 * self.choke.clamp(-1.0, 1.0);
        let w = self.softness.clamp(0.0, 1.0).max(1e-3);
        (c - 0.5 * w, c + 0.5 * w)
    }

    /// The alpha as the kernel computes it from the stored one `a` (before the edge refinement).
    pub fn apply(&self, a: f32) -> f32 {
        let (lo, hi) = self.levels();
        ((a - lo) / (hi - lo)).clamp(0.0, 1.0)
    }
}

#[derive(Clone, Debug, PartialEq, serde::Serialize, serde::Deserialize)]
#[serde(from = "MatteParamsFile")]
pub struct MatteParams {
    pub objects: Vec<MatteObject>,
    /// Model size: "base_plus" (finer) or "small" (faster).
    pub model: String,
    pub invert: bool,
    /// MATTE_OUTPUTS: rgb unchanged and the matte as alpha, rgb × matte, or the matte in rgba.
    pub output: u32,
    /// Premultiplied: how far the edges' colours lose the rest's part (0..1; a branch's edge no
    /// longer blue from the sky behind it), from the objects' colour maps.
    pub decontaminate: f32,
    /// The same for the Alpha output (0 by default: the image goes on unchanged).
    pub decontaminate_alpha: f32,
    /// Changes whenever the mattes in the files change (the images are computed again).
    pub rev: u64,
    /// Brush strokes per frame, in order (level-0 pixels, y down).
    #[serde(skip_serializing_if = "BTreeMap::is_empty")]
    pub paint: BTreeMap<i32, Vec<MatteStroke>>,
}

/// The settings as read: a scene from before the objects had one object's clicks, file and edge
/// settings on the node itself.
#[derive(serde::Deserialize)]
#[serde(default)]
struct MatteParamsFile {
    objects: Vec<MatteObject>,
    model: String,
    invert: bool,
    output: u32,
    decontaminate: f32,
    decontaminate_alpha: f32,
    rev: u64,
    paint: BTreeMap<i32, Vec<MatteStroke>>,
    keys: BTreeMap<i32, Vec<[f32; 3]>>,
    file: String,
    choke: f32,
    softness: f32,
    edges: f32,
}

impl Default for MatteParamsFile {
    fn default() -> Self {
        let (d, o) = (MatteParams::default(), MatteObject::default());
        MatteParamsFile { objects: Vec::new(), model: d.model, invert: d.invert, output: d.output, decontaminate: d.decontaminate, decontaminate_alpha: d.decontaminate_alpha, rev: d.rev, paint: BTreeMap::new(), keys: o.keys, file: o.file, choke: o.choke, softness: o.softness, edges: o.edges }
    }
}

impl From<MatteParamsFile> for MatteParams {
    fn from(f: MatteParamsFile) -> Self {
        let mut objects = f.objects;
        if objects.is_empty() && (!f.keys.is_empty() || !f.file.is_empty()) {
            objects.push(MatteObject { id: 0, keys: f.keys, file: f.file, choke: f.choke, softness: f.softness, edges: f.edges, ..Default::default() });
        }
        MatteParams { objects, model: f.model, invert: f.invert, output: f.output, decontaminate: f.decontaminate, decontaminate_alpha: f.decontaminate_alpha, rev: f.rev, paint: f.paint }
    }
}

/// A brush stroke on a Matte: added to or removed from the matte (after everything else), or,
/// with `refine`, where the colours decide (as near the model's edge; `add` then ignored).
#[derive(Clone, Debug, PartialEq, serde::Serialize, serde::Deserialize)]
pub struct MatteStroke {
    #[serde(default, skip_serializing_if = "std::ops::Not::not")]
    pub refine: bool,
    pub stroke: Stroke,
}

impl Default for MatteParams {
    fn default() -> Self {
        MatteParams { objects: Vec::new(), model: "base_plus".into(), invert: false, output: 0, decontaminate: 1.0, decontaminate_alpha: 0.0, rev: 0, paint: BTreeMap::new() }
    }
}

impl MatteParams {
    pub fn object(&self, id: u32) -> Option<&MatteObject> {
        self.objects.iter().find(|o| o.id == id)
    }

    pub fn object_mut(&mut self, id: u32) -> Option<&mut MatteObject> {
        self.objects.iter_mut().find(|o| o.id == id)
    }

    /// A new object (its id not used by another), last in the list.
    pub fn add_object(&mut self) -> &mut MatteObject {
        let id = self.objects.iter().map(|o| o.id + 1).max().unwrap_or(0);
        self.objects.push(MatteObject { id, ..Default::default() });
        self.objects.last_mut().expect("just added")
    }

    /// Every frame with clicks, of every object.
    pub fn key_frames(&self) -> std::collections::BTreeSet<i32> {
        self.objects.iter().flat_map(|o| o.keys.keys().copied()).collect()
    }
}

/// Words per object in the kernel's table: data offset, matte width, height, colour grid width,
/// height, alpha range (low, high), refinement amount.
const OBJECT_WORDS: usize = 8;

/// One frame's matte, compressed.
#[derive(Clone)]
struct Packed {
    w: u32,
    h: u32,
    lz: Vec<u8>,
    /// Colour maps: grid width, height and their halves, compressed (0 × 0: none).
    cw: u32,
    ch: u32,
    clz: Vec<u8>,
    /// Mixed zone (matte size), compressed (empty: none).
    mlz: Vec<u8>,
}

/// What the edge refinement needs of a frame besides its matte (adam_matte::image): the colour
/// maps (grid width, height, CELL_VALUES per cell) and the mixed zone (one per matte pixel).
pub struct EdgeMaps<'a> {
    pub cw: u32,
    pub ch: u32,
    pub colours: &'a [f32],
    pub mixed: &'a [f32],
}

/// One frame ready for the refining kernel: matte size, colour grid size (0 × 0: none) and, two
/// halves per word, the matte, the zone where the colours decide (same size) and the colour
/// maps (CELL_VALUES halves per cell).
pub type Refined = (u32, u32, u32, u32, Arc<Vec<u32>>);

/// One matte file in memory.
#[derive(Default)]
struct File {
    frames: BTreeMap<i32, Packed>,
    /// The fingerprint of the clicks each frame's matte was computed from (`set_clicks`).
    clicks: BTreeMap<i32, u64>,
    /// Changed since it was read or written.
    dirty: bool,
    loaded: bool,
}

/// Recently used frames, unpacked (half floats two per word, ready for the card).
const UNPACKED_KEEP: usize = 12;

/// The engine's matte files, read when first needed.
#[derive(Default)]
pub struct Store {
    files: HashMap<PathBuf, File>,
    unpacked: VecDeque<((PathBuf, i32), (u32, u32, Arc<Vec<u32>>))>,
    /// Recently refined frames (path, frame, band radius in matte pixels).
    refined: VecDeque<((PathBuf, i32, u32), Refined)>,
}

const MAGIC: &[u8; 8] = b"GCMATTE3";
const MAGIC2: &[u8; 8] = b"GCMATTE2";
const MAGIC1: &[u8; 8] = b"GCMATTE1";
/// The record of the clicks' fingerprints: its frame and the start of its bytes.
const CLICKS_FRAME: i32 = i32::MIN;
/// The record's first bytes: a size of 0 for a reader that decodes it as a matte, then its tag.
const CLICKS_HEAD: &[u8; 12] = b"\0\0\0\0GCCLICK1";

/// Values per cell of the colour maps: the object's four colours, then the rest's (rgb each; as
/// adam_matte::image::CELL_VALUES).
pub const CELL_VALUES: usize = 24;

fn halves_lz(v: impl Iterator<Item = f32>) -> Vec<u8> {
    let halves: Vec<u16> = v.map(|a| half::f16::from_f32(a.clamp(-65000.0, 65000.0)).to_bits()).collect();
    lz4_flex::compress_prepend_size(bytemuck::cast_slice(&halves))
}

fn pack(w: u32, h: u32, alpha: &[f32], edges: Option<&EdgeMaps>) -> Packed {
    // values within 1/1024 of 0 or 1 stored exactly 0 or 1 (the flat areas then compress well)
    let snap = |a: f32| if a < 1.0 / 1024.0 { 0.0 } else if a > 1.0 - 1.0 / 1024.0 { 1.0 } else { a };
    let (cw, ch, clz, mlz) = match edges {
        Some(e) if e.colours.len() == (e.cw * e.ch) as usize * CELL_VALUES && e.mixed.len() == (w * h) as usize => {
            (e.cw, e.ch, halves_lz(e.colours.iter().copied()), halves_lz(e.mixed.iter().map(|&a| snap(a))))
        }
        _ => (0, 0, Vec::new(), Vec::new()),
    };
    Packed { w, h, lz: halves_lz(alpha.iter().map(|&a| snap(a))), cw, ch, clz, mlz }
}

/// `n` halves, two per word.
fn unpack_halves(lz: &[u8], n: usize) -> Option<Vec<u32>> {
    let raw = lz4_flex::decompress_size_prepended(lz).ok()?;
    if raw.len() != n * 2 {
        return None;
    }
    let mut words = vec![0u32; n.div_ceil(2)];
    for (i, c) in raw.chunks_exact(2).enumerate() {
        words[i / 2] |= (u16::from_le_bytes([c[0], c[1]]) as u32) << (16 * (i % 2));
    }
    Some(words)
}

fn unpack(p: &Packed) -> Option<Vec<u32>> {
    unpack_halves(&p.lz, (p.w * p.h) as usize)
}

fn half_of(words: &[u32], i: usize) -> f32 {
    half::f16::from_bits((words[i / 2] >> (16 * (i % 2))) as u16).to_f32()
}

/// Mean over the (2r + 1)² window around each pixel (clipped at the edges).
fn box_mean(src: &[f32], w: usize, h: usize, r: usize) -> Vec<f32> {
    use rayon::prelude::*;
    let mut tmp = vec![0f32; w * h];
    tmp.par_chunks_mut(w).enumerate().for_each(|(y, row)| {
        let s = &src[y * w..(y + 1) * w];
        let mut acc = 0f64;
        let (mut lo, mut hi) = (0usize, 0usize);
        for (x, o) in row.iter_mut().enumerate() {
            let (a, b) = (x.saturating_sub(r), (x + r + 1).min(w));
            while hi < b {
                acc += s[hi] as f64;
                hi += 1;
            }
            while lo < a {
                acc -= s[lo] as f64;
                lo += 1;
            }
            *o = (acc / (b - a) as f64) as f32;
        }
    });
    // columns: transposed rows of running sums, a strip of columns per thread
    let mut out = vec![0f32; w * h];
    const STRIP: usize = 64;
    let strips: Vec<(usize, Vec<f32>)> = (0..w.div_ceil(STRIP))
        .into_par_iter()
        .map(|si| {
            let x0 = si * STRIP;
            let sw = STRIP.min(w - x0);
            let mut col = vec![0f32; sw * h];
            let mut acc = vec![0f64; sw];
            let (mut lo, mut hi) = (0usize, 0usize);
            for y in 0..h {
                let (a, b) = (y.saturating_sub(r), (y + r + 1).min(h));
                while hi < b {
                    for k in 0..sw {
                        acc[k] += tmp[hi * w + x0 + k] as f64;
                    }
                    hi += 1;
                }
                while lo < a {
                    for k in 0..sw {
                        acc[k] -= tmp[lo * w + x0 + k] as f64;
                    }
                    lo += 1;
                }
                let n = (b - a) as f64;
                for k in 0..sw {
                    col[y * sw + k] = (acc[k] / n) as f32;
                }
            }
            (x0, col)
        })
        .collect();
    for (x0, col) in strips {
        let sw = STRIP.min(w - x0);
        for y in 0..h {
            out[y * w + x0..y * w + x0 + sw].copy_from_slice(&col[y * sw..(y + 1) * sw]);
        }
    }
    out
}

/// Where the colours decide (w × h): the mixed zone inside the object of `matte` up to `r`
/// pixels from its edge (gaps of sky deep in a tree), and outside it only along its edge, as
/// far as the model's own edge may be off: farther out, a colour like the object's is still
/// the rest (dark leaves behind a black swan, grass around a dog). Each fades out over the
/// last twentieth of its width.
pub fn zone(matte: &[f32], mixed: &[f32], w: usize, h: usize, r: usize) -> Vec<f32> {
    let hard: Vec<f32> = matte.iter().map(|&a| (a > 0.5) as u32 as f32).collect();
    let rest: Vec<f32> = hard.iter().map(|v| 1.0 - v).collect();
    let band = edge_band(w, h);
    let deep = box_mean(&rest, w, h, r.max(band));
    let near = box_mean(&hard, w, h, band);
    (0..w * h).map(|i| mixed[i] * (if hard[i] > 0.0 { deep[i] } else { near[i] } * 20.0).clamp(0.0, 1.0)).collect()
}

/// How far outside the model's object the colours may still add to it: about one cell of the
/// model's own matte (256² over the frame), where its edge may be off.
pub fn edge_band(w: usize, h: usize) -> usize {
    (w.max(h) / 128).max(2)
}

impl Store {
    fn file(&mut self, path: &Path) -> &mut File {
        let f = self.files.entry(path.to_path_buf()).or_default();
        if !f.loaded {
            f.loaded = true;
            if let Ok((frames, clicks)) = read_file(path) {
                f.frames = frames;
                f.clicks = clicks;
            }
        }
        f
    }

    /// Stores the matte of `frame` (`alpha`: w × h values, row by row, y down) and what its edge
    /// refinement needs. The fingerprint of its clicks stays (a matte refined from the same
    /// clicks); `set_clicks` gives a new one.
    pub fn set(&mut self, path: &Path, frame: i32, w: u32, h: u32, alpha: &[f32], edges: Option<&EdgeMaps>) {
        let p = pack(w, h, alpha, edges);
        let f = self.file(path);
        f.frames.insert(frame, p);
        f.dirty = true;
        self.unpacked.retain(|(k, _)| !(k.0 == path && k.1 == frame));
        self.refined.retain(|(k, _)| !(k.0 == path && k.1 == frame));
    }

    /// The frame's matte, its zone with a reach of `reach_share` (of the long side) and its
    /// colour maps, for the refining kernel. None without a matte; a grid of 0 × 0 without
    /// colour maps.
    pub fn refined(&mut self, path: &Path, frame: i32, reach_share: f32) -> Option<Refined> {
        let (w, h, words) = self.get(path, frame)?;
        let r = ((reach_share.max(0.0) * w.max(h) as f32).round() as u32).max(1);
        if let Some((_, v)) = self.refined.iter().find(|(k, _)| k.0 == path && k.1 == frame && k.2 == r) {
            return Some(v.clone());
        }
        let p = self.file(path).frames.get(&frame)?.clone();
        let n = (w * h) as usize;
        let colours = if p.cw > 0 { unpack_halves(&p.clz, (p.cw * p.ch) as usize * CELL_VALUES) } else { None };
        let mixed = if p.mlz.is_empty() { None } else { unpack_halves(&p.mlz, n) };
        let (colours, mixed) = match (colours, mixed) {
            (Some(c), Some(m)) => (Some(c), (0..n).map(|i| half_of(&m, i)).collect()),
            _ => (None, vec![0.0; n]),
        };
        let (cw, ch) = if colours.is_some() { (p.cw, p.ch) } else { (0, 0) };
        let alpha: Vec<f32> = (0..n).map(|i| half_of(&words, i)).collect();
        let b = zone(&alpha, &mixed, w as usize, h as usize, r as usize);
        let mut data = Vec::with_capacity(n + colours.as_ref().map_or(0, |c| c.len()));
        data.extend_from_slice(&words);
        let mut bw = vec![0u32; n.div_ceil(2)];
        for (i, v) in b.iter().enumerate() {
            bw[i / 2] |= (half::f16::from_f32(*v).to_bits() as u32) << (16 * (i % 2));
        }
        data.extend_from_slice(&bw);
        if let Some(c) = colours {
            data.extend_from_slice(&c);
        }
        let v = (w, h, cw, ch, Arc::new(data));
        self.refined.push_back(((path.to_path_buf(), frame, r), v.clone()));
        while self.refined.len() > 4 {
            self.refined.pop_front();
        }
        Some(v)
    }

    /// Records that the matte of `frame` was computed from the clicks whose fingerprint is
    /// `clicks` (matte_track::clicks_fingerprint).
    pub fn set_clicks(&mut self, path: &Path, frame: i32, clicks: u64) {
        let f = self.file(path);
        if f.clicks.insert(frame, clicks) != Some(clicks) {
            f.dirty = true;
        }
    }

    /// The fingerprint of the clicks the matte of `frame` was computed from; None when unknown
    /// (no matte, or a file written before they were kept).
    pub fn clicks(&mut self, path: &Path, frame: i32) -> Option<u64> {
        let f = self.file(path);
        f.frames.contains_key(&frame).then(|| f.clicks.get(&frame).copied()).flatten()
    }

    /// Forgets the mattes of the frames in `range` (all with `..`).
    pub fn clear(&mut self, path: &Path, range: impl std::ops::RangeBounds<i32> + Clone) {
        let f = self.file(path);
        let gone: Vec<i32> = f.frames.range(range.clone()).map(|(k, _)| *k).collect();
        for k in &gone {
            f.frames.remove(k);
            f.clicks.remove(k);
        }
        f.dirty |= !gone.is_empty();
        self.unpacked.retain(|(k, _)| !(k.0 == path && range.contains(&k.1)));
        self.refined.retain(|(k, _)| !(k.0 == path && range.contains(&k.1)));
    }

    /// Frames that have a matte.
    pub fn frames(&mut self, path: &Path) -> Vec<i32> {
        self.file(path).frames.keys().copied().collect()
    }

    /// The matte of `frame`: (width, height, half floats two per word).
    pub fn get(&mut self, path: &Path, frame: i32) -> Option<(u32, u32, Arc<Vec<u32>>)> {
        if let Some(i) = self.unpacked.iter().position(|(k, _)| k.0 == path && k.1 == frame) {
            let e = self.unpacked.remove(i)?;
            let v = e.1.clone();
            self.unpacked.push_back(e);
            return Some(v);
        }
        let p = self.file(path).frames.get(&frame)?.clone();
        let v = (p.w, p.h, Arc::new(unpack(&p)?));
        self.unpacked.push_back(((path.to_path_buf(), frame), v.clone()));
        while self.unpacked.len() > UNPACKED_KEEP {
            self.unpacked.pop_front();
        }
        Some(v)
    }

    /// The matte of `frame` as floats (y down), for tests and the interface.
    pub fn alpha(&mut self, path: &Path, frame: i32) -> Option<(u32, u32, Vec<f32>)> {
        let (w, h, words) = self.get(path, frame)?;
        let n = (w * h) as usize;
        Some((w, h, (0..n).map(|i| half_of(&words, i)).collect()))
    }

    /// Whether `frame` has what its edge refinement needs (colour maps and mixed zone).
    pub fn has_edges(&mut self, path: &Path, frame: i32) -> bool {
        self.file(path).frames.get(&frame).is_some_and(|p| p.cw > 0 && !p.mlz.is_empty())
    }

    /// The colour maps of `frame` as floats: grid width, height, CELL_VALUES per cell.
    pub fn colours(&mut self, path: &Path, frame: i32) -> Option<(u32, u32, Vec<f32>)> {
        let p = self.file(path).frames.get(&frame)?.clone();
        let n = (p.cw * p.ch) as usize * CELL_VALUES;
        let words = if p.cw > 0 { unpack_halves(&p.clz, n)? } else { return None };
        Some((p.cw, p.ch, (0..n).map(|i| half_of(&words, i)).collect()))
    }

    /// Writes the file if it changed (the folder is created).
    pub fn save(&mut self, path: &Path) -> std::io::Result<()> {
        let Some(f) = self.files.get_mut(path) else { return Ok(()) };
        if !f.dirty {
            return Ok(());
        }
        if let Some(d) = path.parent() {
            std::fs::create_dir_all(d)?;
        }
        let mut out = Vec::with_capacity(16 + f.frames.values().map(|p| p.lz.len() + 16).sum::<usize>());
        out.extend_from_slice(MAGIC);
        for (k, p) in &f.frames {
            out.extend_from_slice(&k.to_le_bytes());
            out.extend_from_slice(&p.w.to_le_bytes());
            out.extend_from_slice(&p.h.to_le_bytes());
            out.extend_from_slice(&(p.lz.len() as u32).to_le_bytes());
            out.extend_from_slice(&p.lz);
            out.extend_from_slice(&p.cw.to_le_bytes());
            out.extend_from_slice(&p.ch.to_le_bytes());
            out.extend_from_slice(&(p.clz.len() as u32).to_le_bytes());
            out.extend_from_slice(&p.clz);
            out.extend_from_slice(&(p.mlz.len() as u32).to_le_bytes());
            out.extend_from_slice(&p.mlz);
        }
        // the clicks' fingerprints of the frames there, as one more record (see the top)
        let clicks: Vec<(&i32, &u64)> = f.clicks.iter().filter(|(k, _)| f.frames.contains_key(k)).collect();
        if !clicks.is_empty() {
            let mut bytes = CLICKS_HEAD.to_vec();
            for (k, v) in clicks {
                bytes.extend_from_slice(&k.to_le_bytes());
                bytes.extend_from_slice(&v.to_le_bytes());
            }
            out.extend_from_slice(&CLICKS_FRAME.to_le_bytes());
            out.extend_from_slice(&0u32.to_le_bytes());
            out.extend_from_slice(&0u32.to_le_bytes());
            out.extend_from_slice(&(bytes.len() as u32).to_le_bytes());
            out.extend_from_slice(&bytes);
            out.extend_from_slice(&[0u8; 12]);
            out.extend_from_slice(&0u32.to_le_bytes());
        }
        // written beside, then put in place: a crash never leaves half a file, and a reader
        // (another render, the window) sees the old file or the new one, whole. The name is this
        // writer's own (a random part: two programs, on this computer or on two sharing the
        // folder, never write into one temporary file).
        static SAVES: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);
        let n = SAVES.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
        let r = getrandom::u64().unwrap_or_else(|_| std::time::SystemTime::now().duration_since(std::time::UNIX_EPOCH).map_or(0, |d| d.as_nanos() as u64));
        let tmp = path.with_extension(format!("gcmatte.{}-{n}-{r:016x}.tmp", std::process::id()));
        if let Err(e) = std::fs::write(&tmp, &out).and_then(|_| std::fs::rename(&tmp, path)) {
            let _ = std::fs::remove_file(&tmp);
            return Err(e);
        }
        f.dirty = false;
        Ok(())
    }

    /// Files changed since they were read or written.
    pub fn unsaved(&self) -> Vec<PathBuf> {
        self.files.iter().filter(|(_, f)| f.dirty).map(|(p, _)| p.clone()).collect()
    }

    /// Reads `path` again from the disk at its next use (it changed there).
    pub fn reload(&mut self, path: &Path) {
        self.files.remove(path);
        self.unpacked.retain(|(k, _)| k.0 != path);
        self.refined.retain(|(k, _)| k.0 != path);
    }
}

/// The mattes of a file and the fingerprints of their clicks (none in a file written before).
type FileData = (BTreeMap<i32, Packed>, BTreeMap<i32, u64>);

fn read_file(path: &Path) -> std::io::Result<FileData> {
    let data = std::fs::read(path)?;
    let bad = || std::io::Error::new(std::io::ErrorKind::InvalidData, "not a matte file");
    let version = match data.get(..8) {
        Some(m) if m == MAGIC => 3,
        Some(m) if m == MAGIC2 => 2,
        Some(m) if m == MAGIC1 => 1,
        _ => return Err(bad()),
    };
    let mut frames = BTreeMap::new();
    let mut i = 8;
    let word = |i: usize| -> Option<[u8; 4]> { data.get(i..i + 4)?.try_into().ok() };
    while i < data.len() {
        let (Some(k), Some(w), Some(h), Some(n)) = (word(i), word(i + 4), word(i + 8), word(i + 12)) else { return Err(bad()) };
        let n = u32::from_le_bytes(n) as usize;
        let lz = data.get(i + 16..i + 16 + n).ok_or_else(bad)?.to_vec();
        i += 16 + n;
        let (mut cw, mut ch, mut clz, mut mlz) = (0, 0, Vec::new(), Vec::new());
        if version >= 2 {
            let (Some(a), Some(b), Some(m)) = (word(i), word(i + 4), word(i + 8)) else { return Err(bad()) };
            let m = u32::from_le_bytes(m) as usize;
            (cw, ch) = (u32::from_le_bytes(a), u32::from_le_bytes(b));
            clz = data.get(i + 12..i + 12 + m).ok_or_else(bad)?.to_vec();
            i += 12 + m;
        }
        if version >= 3 {
            let Some(m) = word(i) else { return Err(bad()) };
            let m = u32::from_le_bytes(m) as usize;
            mlz = data.get(i + 4..i + 4 + m).ok_or_else(bad)?.to_vec();
            i += 4 + m;
        } else {
            // colour maps of an earlier layout: made again
            (cw, ch, clz) = (0, 0, Vec::new());
        }
        frames.insert(i32::from_le_bytes(k), Packed { w: u32::from_le_bytes(w), h: u32::from_le_bytes(h), lz, cw, ch, clz, mlz });
    }
    // the clicks' record (see the top): taken out of the frames
    let mut clicks = BTreeMap::new();
    if frames.get(&CLICKS_FRAME).is_some_and(|p| p.w == 0 && p.h == 0 && p.lz.starts_with(CLICKS_HEAD)) {
        if let Some(p) = frames.remove(&CLICKS_FRAME) {
            for e in p.lz[CLICKS_HEAD.len()..].as_chunks::<12>().0 {
                let (k, v) = e.split_at(4);
                clicks.insert(i32::from_le_bytes(k.try_into().expect("4 bytes")), u64::from_le_bytes(v.try_into().expect("8 bytes")));
            }
        }
    }
    Ok((frames, clicks))
}

/// Pyramid level at which an image of w × h is read for the model: the smallest image whose
/// long side is still at least `long` pixels (each level halves the size).
pub fn read_level_for(w: u32, h: u32, long: u32) -> u32 {
    let mut level = 0;
    while (w.max(h) >> (level + 1)) >= long {
        level += 1;
    }
    level
}

impl Engine {
    /// The rgba of node `node` at the current frame, whole image at pyramid level `level`:
    /// (width, height, pixels row by row, y down).
    pub fn read_level(&mut self, node: usize, level: u32) -> (u32, u32, Vec<[f32; 4]>) {
        let (w, h) = self.graph.size(node, &self.sources);
        let (lw, lh) = level_size(w, h, level);
        let (gx, gy) = tile_grid(lw, lh);
        let tiles: Vec<TileCoord> = (0..gy).flat_map(|ty| (0..gx).map(move |tx| TileCoord { tx, ty })).collect();
        let float = self.layer_is_float(node, RGBA);
        self.begin_frame();
        let refs = self.eval(node, RGBA, level, &tiles);
        self.end_frame();
        let mut data = vec![[0f32; 4]; (lw * lh) as usize];
        let t = TILE;
        for (tc, r) in tiles.iter().zip(refs) {
            if r[0] == NONE {
                continue;
            }
            let words = self.read_tile(r);
            let n = SLOT_U32 as usize;
            let (d0, d1) = (&words[..n], words.get(n..2 * n));
            let (x0, y0) = (tc.tx * t, tc.ty * t);
            for y in y0..(y0 + t).min(lh) {
                for x in x0..(x0 + t).min(lw) {
                    data[(y * lw + x) as usize] = crate::vectorblur::vb_raw(float && d1.is_some(), d0, d1, ((y - y0) * t + (x - x0)) as usize);
                }
            }
        }
        (lw, lh, data)
    }

    /// The matte file of a Matte node's setting (relative: from the scene's folder).
    pub fn matte_path(&self, file: &str) -> PathBuf {
        PathBuf::from(self.resolve_path(file))
    }

    pub(crate) fn matte_eval(&mut self, mp: &MatteParams, node: &Node, n: usize, level: u32, missing: &[(usize, TileCoord)], key_of: &dyn Fn(TileCoord) -> TileKey, out: &mut [TileRef]) {
        let tiles: Vec<TileCoord> = missing.iter().map(|(_, t)| *t).collect();
        let (w, h) = self.graph.size(n, &self.sources);
        let (lw, lh) = level_size(w, h, level);
        let ins = match node.inputs.first().copied().flatten() {
            Some(i) => self.eval(i, RGBA, level, &tiles),
            None => vec![NO_TILE; tiles.len()],
        };
        let frame = self.graph.frame;
        // each object's matte, band and colour maps, and its line in the table
        let mut table: Vec<u32> = Vec::new();
        for ob in mp.objects.iter().filter(|o| !o.file.is_empty()) {
            let Some((mw, mh, cw, ch, data)) = self.mattes.refined(&self.matte_path(&ob.file), frame, ob.reach) else { continue };
            let Some(base) = self.push_aux_shared(&data) else { continue };
            let (lo, hi) = ob.levels();
            table.extend_from_slice(&[base, mw, mh, cw, ch, lo.to_bits(), hi.to_bits(), ob.edges.clamp(0.0, 1.0).to_bits()]);
        }
        let mut p = [0.0f32; 16];
        // the overlay (clicks being edited) replaces the output
        p[0] = if self.graph.matte_overlay == Some(n) { 3.0 } else { mp.output.min(2) as f32 };
        p[1] = mp.invert as u32 as f32;
        p[2] = match mp.output {
            0 => mp.decontaminate_alpha,
            1 => mp.decontaminate,
            _ => 0.0,
        }
        .clamp(0.0, 1.0);
        // brush strokes of the frame: where the colours decide, then added / removed
        let strokes = mp.paint.get(&frame).map(Vec::as_slice).unwrap_or(&[]);
        let area = tiles_area(missing.iter().map(|(_, t)| *t), level);
        let dabs: Vec<Vec<[f32; 2]>> = strokes.iter().map(|s| s.stroke.dabs_in(area)).collect();
        let scale = (1u32 << level) as f32;
        let aux_base = (self.aux_off / 4) as u32;
        let objects = (table.len() / OBJECT_WORDS) as u32;
        let mut aux: Vec<u32> = table;
        let mut jobs = Vec::with_capacity(missing.len());
        for ((i, t), s) in missing.iter().zip(ins) {
            let Some(r) = self.alloc_ref(key_of(*t), false) else { continue };
            let mut j = Job::new(r[0], level, *t, lw, lh, p);
            j.a[4] = s[0];
            (j.pad2, j.pad3) = (aux_base, objects);
            let tb = [(t.tx * TILE) as f32 * scale, (t.ty * TILE) as f32 * scale, ((t.tx + 1) * TILE) as f32 * scale, ((t.ty + 1) * TILE) as f32 * scale];
            for (k, refine) in [(0usize, true), (2, false)] {
                j.b[k] = aux_base + aux.len() as u32;
                let mut n = 0u32;
                for (st, ds) in strokes.iter().zip(&dabs).filter(|(st, _)| st.refine == refine) {
                    // a refining stroke paints where the colours decide (add)
                    let mut s = st.stroke.clone();
                    s.add |= refine;
                    n += s.pack_for_tile(&mut aux, ds, tb, scale) as u32;
                }
                j.b[k + 1] = n;
            }
            jobs.push(j);
            out[*i] = r;
        }
        if !aux.is_empty() && self.push_aux(&aux).is_none() {
            for j in &mut jobs {
                (j.pad3, j.b[1], j.b[3]) = (0, 0, 0);
            }
        }
        self.dispatch(Kernel::Matte, &jobs);
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn matte_file_round_trip() {
        let dir = std::env::temp_dir().join(format!("gc_matte_{}", std::process::id()));
        let path = dir.join("a.gcmatte");
        let mut s = Store::default();
        let (w, h) = (37u32, 21u32);
        let alpha: Vec<f32> = (0..w * h).map(|i| (i % 7) as f32 / 6.0).collect();
        let colours: Vec<f32> = (0..2 * CELL_VALUES).map(|i| i as f32 / 4.0).collect();
        let mixed: Vec<f32> = (0..w * h).map(|i| (i % 3) as f32 / 2.0).collect();
        s.set(&path, 12, w, h, &alpha, Some(&EdgeMaps { cw: 2, ch: 1, colours: &colours, mixed: &mixed }));
        s.set(&path, 3, 2, 1, &[1.0, 0.0], None);
        assert_eq!(s.unsaved(), vec![path.clone()]);
        s.save(&path).unwrap();
        assert!(s.unsaved().is_empty());
        let mut back = Store::default();
        assert_eq!(back.frames(&path), vec![3, 12]);
        let (bw, bh, a) = back.alpha(&path, 12).unwrap();
        assert_eq!((bw, bh), (w, h));
        for (x, y) in a.iter().zip(&alpha) {
            assert!((x - y).abs() < 1e-3);
        }
        assert_eq!(back.colours(&path, 12), Some((2, 1, colours)));
        assert_eq!(back.colours(&path, 3), None);
        assert!(back.has_edges(&path, 12) && !back.has_edges(&path, 3));
        // the kernel's data: matte, band, colour maps one after the other
        let (rw, rh, cw, ch, data) = back.refined(&path, 12, 0.1).unwrap();
        assert_eq!((rw, rh, cw, ch, data.len()), (w, h, 2, 1, 2 * ((w * h) as usize).div_ceil(2) + CELL_VALUES));
        back.clear(&path, 10..);
        assert_eq!(back.frames(&path), vec![3]);
        std::fs::remove_dir_all(&dir).ok();
    }

    /// The clicks' fingerprints go into the file as one more record of the usual shape (a reader
    /// that does not know them reads the file all the same: the record is a frame of 0 × 0 at
    /// i32::MIN), come back with it, stay when a matte is set again from the same clicks, and go
    /// with the frames cleared; a file without them has mattes of unknown clicks.
    #[test]
    fn the_clicks_of_each_matte_are_kept_in_its_file() {
        let dir = std::env::temp_dir().join(format!("gc_matte_clicks_{}", std::process::id()));
        let path = dir.join("a.gcmatte");
        let mut s = Store::default();
        for f in [3, 4, 5] {
            s.set(&path, f, 2, 1, &[1.0, 0.0], None);
        }
        s.set_clicks(&path, 3, 7);
        s.set_clicks(&path, 4, u64::MAX);
        s.save(&path).unwrap();
        // the file as any reader of version 3 walks it: four records, the last one 0 × 0 at i32::MIN
        let data = std::fs::read(&path).unwrap();
        let mut i = 8;
        let mut seen = Vec::new();
        let word = |i: usize| u32::from_le_bytes(data[i..i + 4].try_into().unwrap());
        while i < data.len() {
            let (k, w, h, n) = (word(i) as i32, word(i + 4), word(i + 8), word(i + 12) as usize);
            i += 16 + n;
            let m = word(i + 8) as usize;
            i += 12 + m;
            let m = word(i) as usize;
            i += 4 + m;
            seen.push((k, w, h));
        }
        assert_eq!(i, data.len());
        assert_eq!(seen, vec![(3, 2, 1), (4, 2, 1), (5, 2, 1), (i32::MIN, 0, 0)]);
        // read back: three frames, their clicks
        let mut back = Store::default();
        assert_eq!(back.frames(&path), vec![3, 4, 5]);
        assert_eq!((back.clicks(&path, 3), back.clicks(&path, 4), back.clicks(&path, 5)), (Some(7), Some(u64::MAX), None));
        // a matte refined from the same clicks keeps them; cleared, they go
        back.set(&path, 3, 2, 1, &[0.5, 0.0], None);
        assert_eq!(back.clicks(&path, 3), Some(7));
        back.clear(&path, 3..=3);
        assert_eq!(back.clicks(&path, 3), None);
        // a file written before (no record): its mattes, clicks unknown
        let mut old = MAGIC.to_vec();
        let p = pack(2, 1, &[1.0, 0.0], None);
        old.extend_from_slice(&9i32.to_le_bytes());
        old.extend_from_slice(&2u32.to_le_bytes());
        old.extend_from_slice(&1u32.to_le_bytes());
        old.extend_from_slice(&(p.lz.len() as u32).to_le_bytes());
        old.extend_from_slice(&p.lz);
        old.extend_from_slice(&[0u8; 16]);
        let path_old = dir.join("old.gcmatte");
        std::fs::write(&path_old, old).unwrap();
        let mut s = Store::default();
        assert_eq!((s.frames(&path_old), s.clicks(&path_old, 9)), (vec![9], None));
        // no temporary file left beside them
        let names: Vec<String> = std::fs::read_dir(&dir).unwrap().flatten().map(|e| e.file_name().to_string_lossy().to_string()).collect();
        assert!(names.iter().all(|n| !n.ends_with(".tmp")), "{names:?}");
        std::fs::remove_dir_all(&dir).ok();
    }

    /// A reader written before the clicks' record (the read loop and the matte decoding of
    /// version 3, copied here as they were) reads a new file: the real frames decode as before,
    /// and the record, a 0 × 0 frame at i32::MIN, says a size of 0 to the decompression: it
    /// fails or gives nothing at once, never a size taken from the tag's letters (which would
    /// ask for about a gigabyte).
    #[test]
    fn a_reader_of_before_reads_the_new_file_cheaply() {
        type Old = BTreeMap<i32, (u32, u32, Vec<u8>)>;
        // the read loop of version 3 before the record, as it was
        fn old_read(data: &[u8]) -> Option<Old> {
            if data.get(..8)? != MAGIC {
                return None;
            }
            let mut frames = BTreeMap::new();
            let mut i = 8;
            let word = |i: usize| -> Option<[u8; 4]> { data.get(i..i + 4)?.try_into().ok() };
            while i < data.len() {
                let (k, w, h, n) = (word(i)?, word(i + 4)?, word(i + 8)?, word(i + 12)?);
                let n = u32::from_le_bytes(n) as usize;
                let lz = data.get(i + 16..i + 16 + n)?.to_vec();
                i += 16 + n;
                let m = u32::from_le_bytes(word(i + 8)?) as usize;
                data.get(i + 12..i + 12 + m)?;
                i += 12 + m;
                let m = u32::from_le_bytes(word(i)?) as usize;
                data.get(i + 4..i + 4 + m)?;
                i += 4 + m;
                frames.insert(i32::from_le_bytes(k), (u32::from_le_bytes(w), u32::from_le_bytes(h), lz));
            }
            Some(frames)
        }
        // its matte decoding (unpack_halves), as it was
        #[allow(clippy::chunks_exact_to_as_chunks)]
        fn old_unpack(lz: &[u8], n: usize) -> Option<Vec<u32>> {
            let raw = lz4_flex::decompress_size_prepended(lz).ok()?;
            if raw.len() != n * 2 {
                return None;
            }
            let mut words = vec![0u32; n.div_ceil(2)];
            for (i, c) in raw.chunks_exact(2).enumerate() {
                words[i / 2] |= (u16::from_le_bytes([c[0], c[1]]) as u32) << (16 * (i % 2));
            }
            Some(words)
        }
        let dir = std::env::temp_dir().join(format!("gc_matte_old_reader_{}", std::process::id()));
        let path = dir.join("a.gcmatte");
        let mut s = Store::default();
        for f in [1, 2] {
            s.set(&path, f, 3, 2, &[1.0, 0.5, 0.0, 0.0, 0.25, 1.0], None);
            s.set_clicks(&path, f, 0x4743_4c49_434b_3131);
        }
        s.save(&path).unwrap();
        let old = old_read(&std::fs::read(&path).unwrap()).expect("the file reads as before");
        assert_eq!(old.keys().copied().collect::<Vec<_>>(), vec![i32::MIN, 1, 2]);
        for f in [1, 2] {
            let (w, h, lz) = &old[&f];
            assert_eq!(old_unpack(lz, (w * h) as usize).map(|v| v.len()), Some(3), "frame {f} decodes as before");
        }
        let (w, h, lz) = &old[&i32::MIN];
        assert_eq!((*w, *h), (0, 0));
        assert_eq!(lz[..4], [0, 0, 0, 0], "the size the decompression reads first");
        if let Ok(raw) = lz4_flex::decompress_size_prepended(lz) {
            assert!(raw.is_empty());
        }
        assert!(old_unpack(lz, 0).is_none_or(|v| v.is_empty()), "nothing decoded but the real frames");
        std::fs::remove_dir_all(&dir).ok();
    }

    #[test]
    fn zone_is_the_mixed_places_within_reach() {
        // object on the left (x < 60 of 200), mixed everywhere but x = 40..45: the zone is the
        // mixed places inside the object up to 30 pixels from its edge, and outside only along
        // it (edge_band: 2 pixels here)
        let (w, h) = (200usize, 20usize);
        let m: Vec<f32> = (0..w * h).map(|i| (i % w < 60) as u32 as f32).collect();
        let mixed: Vec<f32> = (0..w * h).map(|i| !(40..45).contains(&(i % w)) as u32 as f32).collect();
        let z = zone(&m, &mixed, w, h, 30);
        let row = &z[10 * w..11 * w];
        assert_eq!(edge_band(w, h), 2);
        assert!(row[35] == 1.0 && row[59] == 1.0 && row[60] == 1.0 && row[42] == 0.0, "{:?}", &row[30..65]);
        // too deep inside, or past the band outside
        assert!(row[10] == 0.0 && row[64] == 0.0 && row[90] == 0.0, "{:?}", &row[..100]);
    }

    /// A file of the earlier layout: its mattes read, its colour maps made again.
    #[test]
    fn version_2_files_keep_their_mattes() {
        let dir = std::env::temp_dir().join(format!("gc_matte_v2_{}", std::process::id()));
        std::fs::create_dir_all(&dir).unwrap();
        let path = dir.join("old.gcmatte");
        let mut data = b"GCMATTE2".to_vec();
        let lz = halves_lz([1.0f32, 0.0].into_iter());
        let clz = halves_lz((0..12).map(|i| i as f32));
        for v in [5u32, 2, 1, lz.len() as u32] {
            data.extend_from_slice(&v.to_le_bytes());
        }
        data.extend_from_slice(&lz);
        for v in [1u32, 1, clz.len() as u32] {
            data.extend_from_slice(&v.to_le_bytes());
        }
        data.extend_from_slice(&clz);
        std::fs::write(&path, &data).unwrap();
        let mut s = Store::default();
        assert_eq!(s.alpha(&path, 5), Some((2, 1, vec![1.0, 0.0])));
        assert!(s.colours(&path, 5).is_none() && !s.has_edges(&path, 5));
        std::fs::remove_dir_all(&dir).ok();
    }

    #[test]
    fn read_level_keeps_enough_pixels() {
        assert_eq!(read_level_for(1920, 1080, 2048), 0);
        assert_eq!(read_level_for(4096, 2160, 2048), 1);
        assert_eq!(read_level_for(12288, 8040, 2048), 2);
    }

    #[test]
    fn matte_levels() {
        let d = MatteObject::default();
        assert!((d.apply(0.3) - 0.3).abs() < 1e-6 && d.apply(0.0) == 0.0 && d.apply(1.0) == 1.0);
        let hard = MatteObject { softness: 0.0, ..Default::default() };
        assert_eq!((hard.apply(0.49), hard.apply(0.51)), (0.0, 1.0));
        let grown = MatteObject { choke: 0.5, softness: 0.0, ..Default::default() };
        assert_eq!(grown.apply(0.3), 1.0);
    }

    /// A scene from before the objects: its clicks, file and edge settings become one object;
    /// written again, it keeps the objects.
    /// Doubtful frames: low confidence, the frame an object is lost or found again (not the
    /// frames it stays gone), never a key; one object doubtful is enough.
    #[test]
    fn doubtful_frames() {
        let mut mp = MatteParams::default();
        let a = mp.add_object();
        a.confidence = [(1, 0.95), (2, 0.5), (3, -1.0), (4, -1.0), (5, -1.0), (6, 0.86), (7, 0.3)].into_iter().collect();
        a.keys.insert(7, vec![[1.0, 1.0, 1.0]]);
        let b = mp.add_object();
        b.confidence = [(1, 0.6), (6, 0.99)].into_iter().collect();
        let d: Vec<(i32, bool)> = mp.followed().into_iter().collect();
        assert_eq!(d, vec![(1, true), (2, true), (3, true), (4, false), (5, true), (6, false), (7, false)]);
        // kept in the scene only when there is some
        let json = serde_json::to_string(&MatteObject::default()).unwrap();
        assert!(!json.contains("confidence"));
    }

    #[test]
    fn old_settings_become_one_object() {
        let old = r#"(keys: {3: [(10.0, 20.0, 1.0)]}, file: "mattes/M.gcmatte", model: "small", choke: 0.2, softness: 0.5, invert: true, output: 2, rev: 7)"#;
        let mp: MatteParams = ron::from_str(old).unwrap();
        assert_eq!((mp.model.as_str(), mp.invert, mp.output, mp.rev), ("small", true, 2, 7));
        assert_eq!(mp.objects.len(), 1);
        let o = &mp.objects[0];
        assert_eq!((o.id, o.file.as_str(), o.choke, o.softness, o.edges, o.reach), (0, "mattes/M.gcmatte", 0.2, 0.5, 1.0, 0.0));
        assert_eq!(o.keys.get(&3), Some(&vec![[10.0, 20.0, 1.0]]));
        let back: MatteParams = ron::from_str(&ron::to_string(&mp).unwrap()).unwrap();
        assert_eq!(back, mp);
        let empty: MatteParams = ron::from_str("()").unwrap();
        assert!(empty.objects.is_empty());
        let mut two = empty.clone();
        two.add_object();
        two.add_object();
        two.objects.remove(0);
        assert_eq!(two.add_object().id, 2);
    }
}
