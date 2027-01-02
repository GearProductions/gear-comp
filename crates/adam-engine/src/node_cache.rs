//! DiskCache node: the image computed at its input kept on disk, frame by frame, and read back by
//! everything below it instead of computing what is upstream again (a denoise, an AI matte, a
//! defocus, a deep tree).
//!
//! Each file holds one whole image (a layer at a level) exactly as the tile pool holds it (half
//! or 32-bit float words, nothing rounded again), its tiles compressed with LZ4, and is named by
//! a key: the input's `Graph::stable_hash` (every setting, file and frame-dependent value the
//! engine's own hashing covers, without what only holds in this session), the layer, the level,
//! the export mode and the size. Anything changed upstream gives another key, so a stale image
//! is never read and nothing has to be purged by hand (a program that computes a node otherwise
//! than before says so in `LOOK`). The same image seen at several frames (a
//! still upstream) is one file.
//!
//! Files are written beside their final name then renamed (never half written under it), end
//! with a blake3 checksum of everything before it, and say their key: a file cut short, damaged
//! or of another key is a miss, never an image. Writers in several sessions never share a
//! temporary name; two writing the same key write the same bytes. The folder keeps under its
//! size limit by removing the least recently read files first (a read touches its file).
//!
//! A frame is cached once all its tiles have been seen (the viewer showing it whole, a render,
//! a Precache in `gear-comp --precache`). Per node, an index (`index/<uid>.txt`) lists the
//! frames it cached under which upstream signature: the panel's status line and the node's
//! Clear read it.

use crate::{level_size, tile_grid, Engine, NodeKind, TileCoord, TileKey, TileRef, TiledData, NONE, RGBA, SLOT_BYTES, SLOT_U32};
use std::collections::{HashMap, HashSet};
use std::io::{Read, Write};
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicU64, AtomicUsize, Ordering};
use std::sync::{Arc, Mutex};
use std::time::{Duration, Instant, SystemTime};

/// DiskCache settings.
#[derive(Clone, Debug, Default, PartialEq, serde::Serialize, serde::Deserialize)]
#[serde(default)]
pub struct DiskCacheParams {
    /// Reads the input live, as if the node were not there: nothing read from or written to disk.
    pub bypass: bool,
    /// Precache every layer of the input, not only rgba (the others are cached as they are seen).
    pub all_layers: bool,
}

/// Extension of the cache files.
pub const EXT: &str = "gcache";
const MAGIC: &[u8; 4] = b"GNC1";
const VERSION: u32 = 1;
/// In every key: raise its number when a node gives other pixels for the same settings. The
/// frames cached before are then computed again, never mixed with new ones in one sequence.
/// 2: Noise, Brightness / Contrast, Vibrance and the Chroma Keyer on formulas.
const LOOK: &[u8] = b"gear node cache 2";
/// Default size limit of the folder (GB).
pub const DEFAULT_GB: u64 = 50;
/// Whole frames kept in RAM besides the files (most recently used), and their bytes at most.
const RAM_FRAMES: usize = 6;
const RAM_BYTES: u64 = 1 << 30;
/// Frames being gathered tile by tile at once (a zoomed view never completes one).
const PARTIALS: usize = 3;
/// Writes running on their own threads in the window; more frames than that are not cached.
const WRITES_IN_FLIGHT: usize = 3;
/// How long a key looked for and not found is not looked for again.
const ABSENT_TTL: Duration = Duration::from_millis(1500);

// --------------------------------------------------------------------------------- folder --

/// Default folder: `nodes` in the platform's cache folder (`%LOCALAPPDATA%\GearComp\cache\nodes`).
pub fn default_dir() -> PathBuf {
    adam_core::platform::cache_root().join("nodes")
}

/// The folder (`GEAR_COMP_NODE_CACHE`, set from the Settings; "off": no cache), else the default.
pub fn dir() -> Option<PathBuf> {
    match std::env::var("GEAR_COMP_NODE_CACHE") {
        Ok(d) if d.trim().is_empty() || d.trim() == "off" => None,
        Ok(d) => Some(PathBuf::from(d.trim())),
        Err(_) => Some(default_dir()),
    }
}

/// Size limit (`GEAR_COMP_NODE_CACHE_GB`, default `DEFAULT_GB`).
pub fn budget_bytes() -> u64 {
    std::env::var("GEAR_COMP_NODE_CACHE_GB").ok().and_then(|v| v.trim().parse::<u64>().ok()).unwrap_or(DEFAULT_GB) << 30
}

fn hex(b: &[u8]) -> String {
    b.iter().map(|x| format!("{x:02x}")).collect()
}

fn file_of(dir: &Path, key: &[u8; 32]) -> PathBuf {
    // 128 bits of the key name the file; the whole key is checked inside
    dir.join(format!("{}.{EXT}", hex(&key[..16])))
}

fn index_of(dir: &Path, uid: u64) -> PathBuf {
    dir.join("index").join(format!("{uid:016x}.txt"))
}

fn is_entry(p: &Path) -> bool {
    p.extension().is_some_and(|x| x == EXT)
}

/// A temporary file of [`write_entry`] (`<32 hexadecimal digits>.<process>-<n>.tmp`). The folder is
/// the user's to choose: another program's `.tmp` there is not ours to remove.
fn is_tmp(p: &Path) -> bool {
    p.extension().is_some_and(|x| x == "tmp")
        && p.file_name().and_then(|n| n.to_str()).and_then(|n| n.split_once('.')).is_some_and(|(k, _)| is_hex(k, 32))
}

/// Whether `s` is `n` hexadecimal digits as [`hex`] writes them.
fn is_hex(s: &str, n: usize) -> bool {
    s.len() == n && s.bytes().all(|b| matches!(b, b'0'..=b'9' | b'a'..=b'f'))
}

/// A temporary file older than an hour: the left-over of a session that stopped while writing.
fn is_stale_tmp(p: &Path, m: &std::fs::Metadata) -> bool {
    is_tmp(p) && m.modified().ok().and_then(|t| t.elapsed().ok()).is_some_and(|a| a > Duration::from_secs(3600))
}

/// Bytes the folder's cache files take.
pub fn usage(dir: &Path) -> u64 {
    std::fs::read_dir(dir).into_iter().flatten().flatten().filter(|e| is_entry(&e.path())).filter_map(|e| e.metadata().ok().map(|m| m.len())).sum()
}

/// Bytes the folder holds by this process's count (scanned once, then kept up to date by its
/// own writes and removals; other sessions' writes are found at the next scan).
static USED: Mutex<Option<(PathBuf, u64)>> = Mutex::new(None);

fn add_used(dir: &Path, bytes: i64) -> u64 {
    let mut u = USED.lock().unwrap_or_else(|p| p.into_inner());
    if u.as_ref().is_none_or(|(d, _)| d != dir) {
        *u = Some((dir.to_path_buf(), usage(dir)));
    } else if let Some((_, v)) = u.as_mut() {
        *v = (*v as i64 + bytes).max(0) as u64;
    }
    u.as_ref().map_or(0, |x| x.1)
}

fn set_used(dir: &Path, bytes: u64) {
    *USED.lock().unwrap_or_else(|p| p.into_inner()) = Some((dir.to_path_buf(), bytes));
}

/// Removes the least recently read files until the folder is under its limit (and leaves
/// `CACHE_KEEP_FREE` on its drive); old temporary files go too.
pub fn enforce_budget(dir: &Path, budget: u64) {
    enforce_limit(dir, |total| crate::cache_budget(dir, budget, total))
}

/// See [`enforce_budget`]: `limit` gives the bytes the folder may hold from what it holds now
/// (the drive's free space taken into account; a test gives a fixed one).
fn enforce_limit(dir: &Path, limit: impl FnOnce(u64) -> u64) {
    let Ok(rd) = std::fs::read_dir(dir) else { return };
    let mut files: Vec<(SystemTime, u64, PathBuf)> = Vec::new();
    for e in rd.flatten() {
        let p = e.path();
        let Ok(m) = e.metadata() else { continue };
        if is_stale_tmp(&p, &m) {
            let _ = std::fs::remove_file(&p);
        } else if is_entry(&p) {
            files.push((m.modified().unwrap_or(SystemTime::UNIX_EPOCH), m.len(), p));
        }
    }
    let mut total: u64 = files.iter().map(|f| f.1).sum();
    let limit = limit(total);
    if total > limit {
        // a tenth below the limit: not one scan per frame written once full
        let target = limit / 10 * 9;
        files.sort();
        for (_, len, p) in files {
            if total <= target {
                break;
            }
            if std::fs::remove_file(&p).is_ok() {
                total -= len;
            }
        }
    }
    set_used(dir, total);
}

/// Removes every cache file and the nodes' indexes.
pub fn clear(dir: &Path) {
    for e in std::fs::read_dir(dir).into_iter().flatten().flatten() {
        let p = e.path();
        if is_entry(&p) || is_tmp(&p) {
            let _ = std::fs::remove_file(&p);
        }
    }
    // the indexes by their names, then the folder if nothing else is in it: an `index` folder of
    // the user's may be there
    let index = dir.join("index");
    for e in std::fs::read_dir(&index).into_iter().flatten().flatten() {
        let p = e.path();
        if p.extension().is_some_and(|x| x == "txt") && p.file_stem().and_then(|s| s.to_str()).is_some_and(|s| is_hex(s, 16)) {
            let _ = std::fs::remove_file(&p);
        }
    }
    let _ = std::fs::remove_dir(&index);
    set_used(dir, usage(dir));
}

/// Removes the files nobody read for `age` (a read touches its file); at startup.
pub fn expire(age: Duration) {
    let Some(dir) = dir() else { return };
    let Some(limit) = SystemTime::now().checked_sub(age) else { return };
    for e in std::fs::read_dir(&dir).into_iter().flatten().flatten() {
        if is_entry(&e.path()) && e.metadata().and_then(|m| m.modified()).is_ok_and(|t| t < limit) {
            let _ = std::fs::remove_file(e.path());
        }
    }
}

// ----------------------------------------------------------------------------------- files --

/// What a file says about its image.
#[derive(Clone, Debug, PartialEq)]
pub struct Entry {
    pub level: u32,
    pub exact: bool,
    pub layer: String,
    /// Size of the image at its level.
    pub width: u32,
    pub height: u32,
}

/// The bytes of a file: magic, version, key, entry, grid, the compressed length of each tile,
/// the tiles (LZ4), then the blake3 hash of everything before it.
pub fn encode(key: &[u8; 32], e: &Entry, data: &TiledData) -> Vec<u8> {
    use rayon::prelude::*;
    let chunks: Vec<Vec<u8>> = data.data.par_chunks(data.words_per_tile.max(1)).map(|t| lz4_flex::compress(bytemuck::cast_slice(t))).collect();
    let layer = e.layer.as_bytes();
    let mut out = Vec::with_capacity(128 + layer.len() + chunks.iter().map(|c| c.len() + 4).sum::<usize>());
    out.extend_from_slice(MAGIC);
    out.extend_from_slice(&VERSION.to_le_bytes());
    out.extend_from_slice(key);
    out.extend_from_slice(&e.level.to_le_bytes());
    out.push(e.exact as u8);
    out.extend_from_slice(&e.width.to_le_bytes());
    out.extend_from_slice(&e.height.to_le_bytes());
    out.extend_from_slice(&(layer.len() as u32).to_le_bytes());
    out.extend_from_slice(layer);
    out.extend_from_slice(&data.tiles_x.to_le_bytes());
    out.extend_from_slice(&data.tiles_y.to_le_bytes());
    out.extend_from_slice(&(data.words_per_tile as u32).to_le_bytes());
    for c in &chunks {
        out.extend_from_slice(&(c.len() as u32).to_le_bytes());
    }
    for c in &chunks {
        out.extend_from_slice(c);
    }
    let sum = checksum(&out);
    out.extend_from_slice(&sum);
    out
}

/// blake3 of each MB of `b` (on every core), then of those hashes in order.
fn checksum(b: &[u8]) -> [u8; 32] {
    use rayon::prelude::*;
    let parts: Vec<[u8; 32]> = b.par_chunks(1 << 20).map(|c| *blake3::hash(c).as_bytes()).collect();
    let mut h = blake3::Hasher::new();
    h.update(&(b.len() as u64).to_le_bytes());
    for p in &parts {
        h.update(p);
    }
    *h.finalize().as_bytes()
}

/// Reads little-endian fields one after the other; None past the end.
struct Cursor<'a>(&'a [u8], usize);

impl<'a> Cursor<'a> {
    fn take(&mut self, n: usize) -> Option<&'a [u8]> {
        let s = self.0.get(self.1..self.1.checked_add(n)?)?;
        self.1 += n;
        Some(s)
    }
    fn u32(&mut self) -> Option<u32> {
        Some(u32::from_le_bytes(self.take(4)?.try_into().ok()?))
    }
}

/// The image of a file's bytes, when they are whole, unharmed and of key `key`.
pub fn decode(bytes: &[u8], key: &[u8; 32]) -> Option<(Entry, TiledData)> {
    use rayon::prelude::*;
    if bytes.len() < 4 + 4 + 32 + 32 {
        return None;
    }
    let (body, sum) = bytes.split_at(bytes.len() - 32);
    let mut c = Cursor(body, 0);
    if c.take(4)? != MAGIC || c.u32()? != VERSION || c.take(32)? != key {
        return None;
    }
    let level = c.u32()?;
    let exact = c.take(1)?[0] != 0;
    let width = c.u32()?;
    let height = c.u32()?;
    let ll = c.u32()? as usize;
    let layer = std::str::from_utf8(c.take(ll)?).ok()?.to_string();
    let tiles_x = c.u32()?;
    let tiles_y = c.u32()?;
    let words_per_tile = c.u32()? as usize;
    // the grid the size gives, one or two slots a tile: anything else is not one of these files
    if (tiles_x, tiles_y) != tile_grid(width, height) || !(words_per_tile == SLOT_U32 as usize || words_per_tile == 2 * SLOT_U32 as usize) {
        return None;
    }
    // (the checksum is only worth computing once the header holds together)
    if checksum(body) != sum {
        return None;
    }
    let n = (tiles_x as usize).checked_mul(tiles_y as usize)?;
    let mut ranges = Vec::with_capacity(n);
    let mut at = c.1.checked_add(n.checked_mul(4)?)?;
    for _ in 0..n {
        let len = c.u32()? as usize;
        ranges.push((at, at.checked_add(len)?));
        at += len;
    }
    if at != body.len() {
        return None;
    }
    let mut data = vec![0u32; n * words_per_tile];
    let ok = data
        .par_chunks_mut(words_per_tile)
        .zip(ranges.par_iter())
        .all(|(dst, &(a, b))| matches!(lz4_flex::decompress_into(&body[a..b], bytemuck::cast_slice_mut(dst)), Ok(len) if len == words_per_tile * 4));
    ok.then_some((Entry { level, exact, layer, width, height }, TiledData { tiles_x, tiles_y, words_per_tile, data }))
}

/// Reads the image of `key` from the folder (None: absent, unreadable, damaged), touching the
/// file for the least-recently-used order.
pub fn read_entry(dir: &Path, key: &[u8; 32]) -> Option<(Entry, TiledData)> {
    let p = file_of(dir, key);
    let bytes = std::fs::read(&p).ok()?;
    let got = decode(&bytes, key);
    if got.is_some() {
        let _ = std::fs::File::options().write(true).open(&p).and_then(|f| f.set_modified(SystemTime::now()));
    }
    got
}

/// Whether the folder has a file for `key` (not read: a quick look).
pub fn has_entry(dir: &Path, key: &[u8; 32]) -> bool {
    std::fs::metadata(file_of(dir, key)).is_ok_and(|m| m.len() > 0)
}

/// Writes the image under `key`: into a temporary file of this process and thread, then renamed
/// onto its name (never seen half written). Then the folder kept under its limit.
pub fn write_entry(dir: &Path, key: &[u8; 32], e: &Entry, data: &TiledData, budget: u64) -> std::io::Result<u64> {
    static SEQ: AtomicU64 = AtomicU64::new(0);
    std::fs::create_dir_all(dir)?;
    let bytes = encode(key, e, data);
    let fin = file_of(dir, key);
    let tmp = dir.join(format!("{}.{}-{}.tmp", hex(&key[..16]), std::process::id(), SEQ.fetch_add(1, Ordering::Relaxed)));
    let written = (|| {
        let mut f = std::fs::File::create(&tmp)?;
        f.write_all(&bytes)?;
        f.flush()
    })();
    if let Err(err) = written {
        let _ = std::fs::remove_file(&tmp);
        return Err(err);
    }
    let had = std::fs::metadata(&fin).map(|m| m.len()).unwrap_or(0);
    if let Err(err) = std::fs::rename(&tmp, &fin) {
        let _ = std::fs::remove_file(&tmp);
        // another session wrote the same key meanwhile (the same image): it is there
        if has_entry(dir, key) {
            return Ok(0);
        }
        return Err(err);
    }
    let used = add_used(dir, bytes.len() as i64 - had as i64);
    if used > budget {
        enforce_budget(dir, budget);
    }
    Ok(bytes.len() as u64)
}

// ---------------------------------------------------------------------------------- index --

/// One line of a node's index: under upstream signature `sig`, frame `frame` (layer, level,
/// export mode) is the file of `key`.
#[derive(Clone, Debug, PartialEq)]
struct IndexLine {
    sig: String,
    frame: i32,
    level: u32,
    exact: bool,
    key: String,
    layer: String,
}

fn parse_index(text: &str) -> Vec<IndexLine> {
    text.lines()
        .filter_map(|l| {
            let mut it = l.splitn(6, ' ');
            let sig = it.next()?.to_string();
            let frame = it.next()?.parse().ok()?;
            let level = it.next()?.parse().ok()?;
            let exact = it.next()? == "1";
            let key = it.next()?.to_string();
            let layer = it.next()?.to_string();
            (sig.len() == 32 && key.len() == 32).then_some(IndexLine { sig, frame, level, exact, key, layer })
        })
        .collect()
}

/// Adds a line to node `uid`'s index (appended: a line cut by another session's append is
/// skipped when read). A large index keeps the lines of its latest signature only.
fn index_add(dir: &Path, uid: u64, line: &IndexLine) {
    let p = index_of(dir, uid);
    let _ = std::fs::create_dir_all(p.parent().unwrap_or(dir));
    let text = format!("{} {} {} {} {} {}\n", line.sig, line.frame, line.level, line.exact as u8, line.key, line.layer);
    if std::fs::metadata(&p).is_ok_and(|m| m.len() > 4 << 20) {
        let keep: String = std::fs::read_to_string(&p)
            .map(|t| {
                parse_index(&t)
                    .into_iter()
                    .filter(|l| l.sig == line.sig)
                    .map(|l| format!("{} {} {} {} {} {}\n", l.sig, l.frame, l.level, l.exact as u8, l.key, l.layer))
                    .collect()
            })
            .unwrap_or_default();
        let _ = std::fs::write(&p, keep);
    }
    if let Ok(mut f) = std::fs::OpenOptions::new().create(true).append(true).open(&p) {
        let _ = f.write_all(text.as_bytes());
    }
}

fn index_read(dir: &Path, uid: u64) -> Vec<IndexLine> {
    let mut s = String::new();
    match std::fs::File::open(index_of(dir, uid)) {
        Ok(mut f) => {
            let _ = f.read_to_string(&mut s);
            parse_index(&s)
        }
        Err(_) => Vec::new(),
    }
}

/// Removes every file node `uid` cached (whatever the upstream state then) and its index.
/// Returns the bytes freed.
pub fn clear_node(dir: &Path, uid: u64) -> u64 {
    let mut freed = 0;
    let mut done = HashSet::new();
    for l in index_read(dir, uid) {
        if !done.insert(l.key.clone()) {
            continue;
        }
        let p = dir.join(format!("{}.{EXT}", l.key));
        if let Ok(m) = std::fs::metadata(&p) {
            if std::fs::remove_file(&p).is_ok() {
                freed += m.len();
            }
        }
    }
    let _ = std::fs::remove_file(index_of(dir, uid));
    add_used(dir, -(freed as i64));
    freed
}

// --------------------------------------------------------------------------------- engine --

type Key = [u8; 32];

/// A frame being gathered: the tiles seen so far.
struct Partial {
    entry: Entry,
    frame: i32,
    sig: [u8; 16],
    uid: u64,
    data: TiledData,
    have: Vec<bool>,
    left: usize,
    used: u64,
}

/// What the node shows on its panel: frames of the range cached for the current upstream state.
#[derive(Clone, Debug, Default, PartialEq)]
pub struct Status {
    /// Frames of the range with an rgba file (any level), of which at full resolution.
    pub cached: usize,
    pub full: usize,
    pub total: usize,
    /// Bytes of this node's files in the range.
    pub bytes: u64,
    /// Bytes of the whole folder.
    pub store_bytes: u64,
}

/// Counters since the start (measurements, tests).
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct Counters {
    /// Frames read from a file, found whole in RAM, written.
    pub disk_reads: u64,
    pub ram_hits: u64,
    pub writes: u64,
}

/// The engine's DiskCache state.
#[derive(Default)]
pub struct State {
    frames: Vec<(Key, Arc<TiledData>)>,
    partial: HashMap<Key, Partial>,
    absent: HashMap<Key, Instant>,
    /// Keys already worked out: (session hash, layer, level, export mode, digest of the files read
    /// at other frames, which the session hash does not see).
    keys: HashMap<(u64, String, u32, bool, u64), Key>,
    /// Session hash → may the node read its input at other frames (an enabled TimeOffset,
    /// FrameHold, FrameRange, Retime, TemporalSmooth or VectorGenerator upstream)? When not, the walk
    /// for those files is skipped.
    other_frames: HashMap<u64, bool>,
    sigs: HashMap<u64, [u8; 16]>,
    /// Keys computed once in the window (an image is read back only from its second evaluation:
    /// a knob dragged upstream gives a new image at every repaint, none worth a read back).
    seen: HashMap<Key, u64>,
    /// Each node's last image computed (node, layer, level) → (timeline frame, key).
    last: HashMap<(usize, String, u32), (i32, Key)>,
    /// Frames already in the nodes' indexes (uid, signature, frame, level, exact, key).
    indexed: HashSet<(u64, [u8; 16], i32, u32, bool, Key)>,
    status: HashMap<usize, (Instant, [u8; 16], (i32, i32), Status)>,
    writing: Arc<AtomicUsize>,
    pub counters: Counters,
}

impl State {
    fn ram(&mut self, key: &Key) -> Option<Arc<TiledData>> {
        let i = self.frames.iter().position(|(k, _)| k == key)?;
        let f = self.frames.remove(i);
        let d = f.1.clone();
        self.frames.push(f);
        Some(d)
    }

    fn keep(&mut self, key: Key, d: Arc<TiledData>) {
        self.frames.retain(|(k, _)| *k != key);
        self.frames.push((key, d));
        let bytes = |v: &[(Key, Arc<TiledData>)]| v.iter().map(|(_, d)| d.data.len() as u64 * 4).sum::<u64>();
        while self.frames.len() > 1 && (self.frames.len() > RAM_FRAMES || bytes(&self.frames) > RAM_BYTES) {
            self.frames.remove(0);
        }
    }
}

/// Nodes that read their input at other frames than the one computed.
pub(crate) fn reads_other_frames(kind: &NodeKind) -> bool {
    matches!(
        kind,
        NodeKind::TimeOffset { .. }
            | NodeKind::FrameHold(_)
            | NodeKind::FrameRange(_)
            | NodeKind::Retime(_)
            | NodeKind::TemporalSmooth(_)
            | NodeKind::VectorGenerator(_)
    )
}

/// The DiskCache node's input (its only one).
fn input_of(node: &crate::Node) -> Option<usize> {
    node.inputs.first().copied().flatten()
}

impl Engine {
    /// Whether DiskCache node `n` reads its input live now: bypassed, disabled, no folder, or a
    /// display-only view (paint alone, a mask's red) that the files must never hold.
    pub(crate) fn node_cache_live(&self, n: usize) -> bool {
        let Some(node) = self.graph.get(n) else { return true };
        let NodeKind::DiskCache(dp) = &node.kind else { return true };
        node.disabled || dp.bypass || self.paint_only.is_some() || self.mask_view.is_some() || dir().is_none()
    }

    /// Key of the image of `inp` at `layer` / `level` in export mode `exact`.
    fn nc_key(&mut self, inp: usize, layer: &str, level: u32, exact: bool) -> Key {
        let h = self.graph.get(inp).map_or(0, |n| n.hash);
        // the sequence frames read at other frames, through time nodes (`stable_hash` holds the
        // files of the frame shown only: a plate frame rendered again kept its old image below a
        // TimeOffset, FrameHold, FrameRange, Retime, TemporalSmooth or VectorGenerator); looked at every time, the
        // session hash not seeing them either
        let stamps = if self.nc_reads_other_frames(inp, h) { self.nc_time_stamps(inp) } else { Vec::new() };
        let mut sd = blake3::Hasher::new();
        for s in &stamps {
            sd.update(&(s.len() as u32).to_le_bytes());
            sd.update(s.as_bytes());
        }
        let digest = u64::from_le_bytes(sd.finalize().as_bytes()[..8].try_into().unwrap());
        let mk = (h, layer.to_string(), level, exact, digest);
        if let Some(k) = self.node_cache.keys.get(&mk) {
            return *k;
        }
        let stable = self.graph.stable_hash(inp, &self.sources, exact);
        let (w, hh) = self.graph.size(inp, &self.sources);
        let (lw, lh) = level_size(w, hh, level);
        let mut b = blake3::Hasher::new();
        b.update(LOOK);
        b.update(&stable.to_le_bytes());
        b.update(&(layer.len() as u32).to_le_bytes());
        b.update(layer.as_bytes());
        b.update(&level.to_le_bytes());
        b.update(&[exact as u8]);
        b.update(&lw.to_le_bytes());
        b.update(&lh.to_le_bytes());
        for s in stamps {
            b.update(&(s.len() as u32).to_le_bytes());
            b.update(s.as_bytes());
        }
        let k = *b.finalize().as_bytes();
        if self.node_cache.keys.len() > 4096 {
            self.node_cache.keys.clear();
        }
        self.node_cache.keys.insert(mk, k);
        k
    }

    /// The sequence files `inp` reads at frames other than the current one (through a TimeOffset,
    /// FrameHold, FrameRange, Retime, TemporalSmooth or VectorGenerator, nested ones included), each with its size
    /// and time, as a Read's own file is stamped (as this session opened it, else as it is on
    /// disk): what its key must change with besides `Graph::stable_hash`, which sees the Reads at
    /// the current frame only. Sorted, each once.
    pub(crate) fn nc_time_stamps(&mut self, inp: usize) -> Vec<String> {
        let f0 = self.graph.frame;
        let mut out: Vec<String> = Vec::new();
        // the open sequence frames' stamps by path key, made once, at the first file looked up
        let mut open: Option<HashMap<String, Option<String>>> = None;
        for (i, f) in self.reads_at(inp, f0) {
            if f == f0 {
                continue;
            }
            let Some(rf) = self.read_frame(i, f).filter(|rf| !rf.video) else { continue };
            let open = open.get_or_insert_with(|| self.nc_open_seq_stamps());
            for w in [rf.want, rf.substitute].into_iter().flatten() {
                let p = rf.file(w);
                // a frame this session has open: the file as it was opened, the picture the
                // session computes until the Read is reloaded (the file on disk named a key
                // under which the old picture was then kept, and served to other sessions)
                let opened = open.get(&crate::paths::key(&p)).cloned().flatten();
                let stamp = opened.map(Ok).unwrap_or_else(|| {
                    std::fs::metadata(&p).map(|m| {
                        let t = m.modified().ok().and_then(|t| t.duration_since(std::time::UNIX_EPOCH).ok()).map_or(0, |d| d.as_secs());
                        format!("{}|{}", m.len(), t)
                    })
                });
                out.push(format!("{p}|{}", stamp.unwrap_or_else(|_| "missing".into())));
            }
        }
        out.sort();
        out.dedup();
        out
    }

    /// The Reads that `inp` shows at frame `f0`, each with the frame it is read at (another one
    /// through a time node, several through a Retime, a TemporalSmooth or a VectorGenerator).
    pub(crate) fn reads_at(&mut self, inp: usize, f0: i32) -> Vec<(usize, i32)> {
        let mut out = Vec::new();
        let mut seen: HashSet<(usize, i32)> = HashSet::new();
        let mut stack = vec![(inp, f0)];
        while let Some((i, f)) = stack.pop() {
            // (a deep tree of retimes over long holds: bounded)
            if seen.len() > 4096 || !seen.insert((i, f)) {
                continue;
            }
            let Some(node) = self.graph.get(i) else { continue };
            if let NodeKind::Read { .. } = node.kind {
                out.push((i, f));
                continue;
            }
            // a FrameHold on its input's first frame: that range is looked up below, the graph
            // borrowed here (its frames left empty meanwhile)
            let mut hold_first: Option<Option<usize>> = None;
            let frames: Vec<i32> = match &node.kind {
                _ if node.disabled => vec![f],
                NodeKind::TimeOffset { offset } => vec![f.saturating_sub(*offset)],
                NodeKind::FrameHold(fp) if fp.first_of_input => {
                    hold_first = Some(node.inputs.first().copied().flatten());
                    Vec::new()
                }
                NodeKind::FrameHold(fp) => vec![fp.source_frame(f, None)],
                NodeKind::FrameRange(rp) => rp.source_frame(f).into_iter().collect(),
                // the two frames its input time falls between (nearest, blend and motion read no other)
                NodeKind::Retime(rp) => {
                    let t = rp.source_time(f);
                    let held = |x: f64| if x.is_finite() { x.clamp(i32::MIN as f64, i32::MAX as f64) as i32 } else { f };
                    vec![held(t.floor()), held(t.ceil())]
                }
                // the motion to the frames before and after (`vectorgen_eval`)
                NodeKind::VectorGenerator(_) => vec![f.saturating_sub(1), f, f.saturating_add(1)],
                // every frame averaged; those outside the input's range are not (the files counted
                // for them, held first or last frames, are read inside it anyway)
                NodeKind::TemporalSmooth(tp) => std::iter::once(f).chain(tp.neighbours(f, None)).collect(),
                _ => vec![f],
            };
            for j in node.inputs.iter().flatten() {
                for &g in &frames {
                    stack.push((*j, g));
                }
            }
            if let Some(j) = hold_first {
                let first = j.and_then(|j| self.frame_range_of(j)).map(|r| r.0);
                let Some(node) = self.graph.get(i) else { continue };
                if let NodeKind::FrameHold(fp) = &node.kind {
                    let g = fp.source_frame(f, first);
                    stack.extend(node.inputs.iter().flatten().map(|j| (*j, g)));
                }
            }
        }
        out
    }

    /// The open sequence frames' stamps (`size|time`, None when unknown) by path key, the first
    /// source of each path kept: the files `nc_time_stamps` takes as this session opened them.
    fn nc_open_seq_stamps(&self) -> HashMap<String, Option<String>> {
        let mut m: HashMap<String, Option<String>> = HashMap::new();
        for s in self.sources.iter().filter(|s| s.is_seq() && !s.is_missing()) {
            m.entry(crate::paths::key(&s.name)).or_insert_with(|| {
                let parts: Vec<&str> = s.file_stamp().split('|').collect();
                (parts.len() >= 3).then(|| format!("{}|{}", parts[1], parts[2]))
            });
        }
        m
    }

    /// Can `inp` read its input at frames other than the current one (an enabled TimeOffset,
    /// FrameHold, FrameRange, Retime, TemporalSmooth or VectorGenerator above a Read)? Kept by session hash `h`, which covers the
    /// nodes upstream and their switches: when not, `nc_time_stamps` has nothing to find.
    fn nc_reads_other_frames(&mut self, inp: usize, h: u64) -> bool {
        if let Some(&b) = self.node_cache.other_frames.get(&h) {
            return b;
        }
        let mut seen: HashSet<usize> = HashSet::new();
        let mut stack = vec![inp];
        let mut any = false;
        while let Some(i) = stack.pop() {
            if !seen.insert(i) {
                continue;
            }
            let Some(n) = self.graph.get(i) else { continue };
            if let NodeKind::Read { .. } = n.kind {
                continue;
            }
            if !n.disabled && reads_other_frames(&n.kind) {
                any = true;
                break;
            }
            stack.extend(n.inputs.iter().flatten().copied());
        }
        if self.node_cache.other_frames.len() > 4096 {
            self.node_cache.other_frames.clear();
        }
        self.node_cache.other_frames.insert(h, any);
        any
    }

    /// The image of `inp` comes from the folder: nothing upstream is computed, so nothing notes the
    /// files missing at the other frames it shows, and a strict render wrote an image kept with a
    /// hole. Noted here for DiskCache node `n` (`missing_inputs`). Where a Switch upstream changes
    /// its choice over time, every input it can pass on counts.
    fn nc_note_missing(&mut self, n: usize, inp: usize) {
        let h = self.graph.get(inp).map_or(0, |x| x.hash);
        if !self.exact || !self.nc_reads_other_frames(inp, h) {
            return;
        }
        let shown = self.reads_for_check(inp, false);
        for (i, f) in self.reads_at(inp, self.graph.frame) {
            if !shown.contains(&i) {
                continue;
            }
            let file = match self.read_frame(i, f) {
                Some(rf) => rf.missing.then(|| rf.file(rf.want.unwrap_or(f))),
                // a still image, the same at every frame
                None => match self.graph.get(i).map(|r| &r.kind) {
                    Some(NodeKind::Read { source, path, .. }) => {
                        self.sources.get(*source).filter(|s| s.is_missing()).map(|s| if path.is_empty() { s.name.clone() } else { path.clone() })
                    }
                    _ => None,
                },
            };
            if let Some(file) = file {
                self.note_missing_frame(n, &file, true);
            }
        }
    }

    /// Signature of what feeds `inp` whatever the frame (its settings and curves, its stills'
    /// files, its sequences' names): the index's frames count for the status while it holds.
    fn nc_sig(&mut self, inp: usize) -> [u8; 16] {
        let h = self.graph.get(inp).map_or(0, |n| n.hash);
        if let Some(s) = self.node_cache.sigs.get(&h) {
            return *s;
        }
        let full = crate::workflow::clip_hash(&self.graph, inp, &self.sources, None, &|p| p.to_string());
        // (with `LOOK`: frames cached under an older look do not count as cached)
        let mut b = blake3::Hasher::new();
        b.update(LOOK).update(&full);
        let s: [u8; 16] = b.finalize().as_bytes()[..16].try_into().unwrap_or([0; 16]);
        if self.node_cache.sigs.len() > 4096 {
            self.node_cache.sigs.clear();
        }
        self.node_cache.sigs.insert(h, s);
        s
    }

    /// The image of `key` from RAM, else from its file (None: not cached).
    fn nc_load(&mut self, key: &Key, dir: &Path) -> Option<Arc<TiledData>> {
        if let Some(d) = self.node_cache.ram(key) {
            self.node_cache.counters.ram_hits += 1;
            return Some(d);
        }
        if self.node_cache.absent.get(key).is_some_and(|t| t.elapsed() < ABSENT_TTL) {
            return None;
        }
        match read_entry(dir, key) {
            Some((_, d)) => {
                self.node_cache.absent.remove(key);
                self.node_cache.counters.disk_reads += 1;
                let d = Arc::new(d);
                self.node_cache.keep(*key, d.clone());
                Some(d)
            }
            None => {
                if self.node_cache.absent.len() > 4096 {
                    self.node_cache.absent.clear();
                }
                self.node_cache.absent.insert(*key, Instant::now());
                None
            }
        }
    }

    /// The cached image of `inp` at `layer` / `level` as the evaluation now wants it: in an
    /// export, the exact one at that level only; in the window, the level's own (as viewed, or
    /// exact), else the full-resolution one reduced to the level (as the card reduces images).
    /// Also says which file it comes from: (level, export mode, key).
    fn nc_image(&mut self, inp: usize, layer: &str, level: u32) -> Option<(Arc<TiledData>, Key, (u32, bool, Key))> {
        let dir = dir()?;
        let (w, h) = self.graph.size(inp, &self.sources);
        let want = tile_grid(level_size(w, h, level).0, level_size(w, h, level).1);
        let float = self.layer_is_float(inp, layer);
        let fits = |d: &TiledData| (d.tiles_x, d.tiles_y) == want && d.is_float() == float;
        let candidates: Vec<(u32, bool)> = if self.exact { vec![(level, true)] } else { vec![(level, false), (level, true)] };
        for (l, ex) in candidates {
            let key = self.nc_key(inp, layer, l, ex);
            if let Some(d) = self.nc_load(&key, &dir) {
                if fits(&d) {
                    return Some((d, key, (l, ex, key)));
                }
            }
        }
        if self.exact || level == 0 {
            return None;
        }
        for ex in [true, false] {
            let key0 = self.nc_key(inp, layer, 0, ex);
            // the reduction kept in RAM under a key of its own (never written)
            let mut b = blake3::Hasher::new();
            b.update(&key0);
            b.update(b"reduced");
            b.update(&level.to_le_bytes());
            let rkey = *b.finalize().as_bytes();
            if let Some(d) = self.node_cache.ram(&rkey) {
                return fits(&d).then_some((d, rkey, (0, ex, key0)));
            }
            let Some(d0) = self.nc_load(&key0, &dir) else { continue };
            let mut d = d0.half_res(w, h);
            for k in 1..level {
                let (lw, lh) = level_size(w, h, k);
                d = d.half_res(lw, lh);
            }
            if !fits(&d) {
                continue;
            }
            let d = Arc::new(d);
            self.node_cache.keep(rkey, d.clone());
            return Some((d, rkey, (0, ex, key0)));
        }
        None
    }

    /// Whether DiskCache node `n` will serve `layer` at `level` from its files (the steps above
    /// it then need no preparation: `prepare_exact`, `prepare_whole_inputs`).
    pub(crate) fn node_cache_serves(&mut self, n: usize, layer: &str, level: u32) -> bool {
        if !matches!(self.graph.get(n).map(|x| &x.kind), Some(NodeKind::DiskCache(_))) || self.node_cache_live(n) {
            return false;
        }
        let Some(inp) = self.graph.get(n).and_then(input_of) else { return false };
        self.nc_image(inp, layer, level).is_some()
    }

    /// The missing tiles of DiskCache node `n`: from its image on disk (or in RAM) when there is
    /// one, else from its input, whose tiles are then read back and kept until the frame is
    /// whole and written.
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn node_cache_eval(
        &mut self,
        n: usize,
        node: &crate::Node,
        layer: &str,
        level: u32,
        float: bool,
        missing: &[(usize, TileCoord)],
        key_of: &dyn Fn(TileCoord) -> TileKey,
        out: &mut [TileRef],
    ) {
        let Some(inp) = input_of(node) else { return };
        // 1. the whole image cached
        if let Some((data, _, (l, ex, file))) = self.nc_image(inp, layer, level) {
            self.nc_upload(&data, float, missing, key_of, out);
            // the frame in the node's index (a file another session or a render wrote)
            if let Some(dir) = dir() {
                let sig = self.nc_sig(inp);
                self.nc_index_hit(&dir, node.uid, sig, l, ex, layer, file);
            }
            self.nc_note_missing(n, inp);
            return;
        }
        let exact = self.exact;
        let key = self.nc_key(inp, layer, level, exact);
        // 2. tiles of a frame being gathered, already read back (the frame taken out of the map
        // while they are uploaded)
        let mut rest: Vec<(usize, TileCoord)> = Vec::with_capacity(missing.len());
        if let Some(p) = self.node_cache.partial.remove(&key) {
            let mut items: Vec<(usize, TileCoord)> = Vec::new();
            for &(i, t) in missing {
                let k = (t.ty * p.data.tiles_x + t.tx) as usize;
                if p.have.get(k).copied().unwrap_or(false) {
                    items.push((i, t));
                } else {
                    rest.push((i, t));
                }
            }
            if !items.is_empty() {
                self.nc_upload(&p.data, float, &items, key_of, out);
            }
            self.node_cache.partial.insert(key, p);
        } else {
            rest.extend_from_slice(missing);
        }
        if rest.is_empty() {
            return;
        }
        // 3. computed upstream
        let tiles: Vec<TileCoord> = rest.iter().map(|m| m.1).collect();
        let refs = self.eval(inp, layer, level, &tiles);
        for ((i, _), r) in rest.iter().zip(&refs) {
            out[*i] = *r;
        }
        if !self.nc_may_keep(&key, n, layer, level) || refs.iter().any(|r| r[0] == NONE || (r[1] == NONE) == float) || self.stats.out_of_memory > 0 {
            return;
        }
        let Some(words) = self.nc_read_back(&refs) else { return };
        let (w, h) = self.graph.size(inp, &self.sources);
        let (lw, lh) = level_size(w, h, level);
        let frame = self.graph.frame;
        let (sig, uid) = (self.nc_sig(inp), node.uid);
        let used = self.frame;
        let p = self.node_cache.partial.entry(key).or_insert_with(|| {
            let (tx, ty) = tile_grid(lw, lh);
            let wpt = if float { 2 * SLOT_U32 as usize } else { SLOT_U32 as usize };
            let n = (tx * ty) as usize;
            Partial {
                entry: Entry { level, exact, layer: layer.to_string(), width: lw, height: lh },
                frame,
                sig,
                uid,
                data: TiledData { tiles_x: tx, tiles_y: ty, words_per_tile: wpt, data: vec![0; n * wpt] },
                have: vec![false; n],
                left: n,
                used,
            }
        });
        p.used = used;
        let wpt = p.data.words_per_tile;
        for (k, t) in tiles.iter().enumerate() {
            let i = (t.ty * p.data.tiles_x + t.tx) as usize;
            if i >= p.have.len() || p.have[i] {
                continue;
            }
            p.data.data[i * wpt..(i + 1) * wpt].copy_from_slice(&words[k * wpt..(k + 1) * wpt]);
            p.have[i] = true;
            p.left -= 1;
        }
        if p.left == 0 {
            if let Some(p) = self.node_cache.partial.remove(&key) {
                self.nc_finish(key, p);
            }
        } else if self.node_cache.partial.len() > PARTIALS {
            // the frame gathered longest ago gives way
            if let Some(old) = self.node_cache.partial.iter().filter(|(k, _)| **k != key).min_by_key(|(_, p)| p.used).map(|(k, _)| *k) {
                self.node_cache.partial.remove(&old);
            }
        }
    }

    /// Whether the image computed now under `key` (node `n`'s `layer` at `level`) may be kept: in
    /// an export always (it is final); in the window when the node shows another frame than at its
    /// last evaluation (playback, scrubbing) or from the image's second evaluation on (a knob dragged
    /// upstream gives a new image at every repaint, none worth a read back), and only while nothing
    /// upstream shows a provisional image under its final key (an OpenFX frame rendering, a film
    /// grain still computing, a RAW still developing). Never when an OpenFX plug-in upstream failed
    /// or is missing: the key does not say so, and the image without its effect would be served
    /// once the plug-in is there. Nor when a node upstream could not read its models: the same.
    fn nc_may_keep(&mut self, key: &Key, n: usize, layer: &str, level: u32) -> bool {
        if !self.ofx_errors_upstream(n).is_empty() || !self.scene_errors_upstream(n).is_empty() {
            return false;
        }
        if self.exact {
            return true;
        }
        if !self.ofx_rendering.is_empty() || !self.raw_jobs.is_empty() || self.df_prov.values().any(|v| v.is_some()) {
            return false;
        }
        let frame = self.graph.frame;
        let moved = match self.node_cache.last.insert((n, layer.to_string(), level), (frame, *key)) {
            Some((f, k)) => f != frame || k == *key,
            None => false,
        };
        if self.node_cache.last.len() > 256 {
            self.node_cache.last.clear();
        }
        let now = self.frame;
        match self.node_cache.seen.get(key) {
            _ if moved => true,
            Some(&f) => f < now,
            None => {
                if self.node_cache.seen.len() > 4096 {
                    self.node_cache.seen.clear();
                }
                self.node_cache.seen.insert(*key, now);
                false
            }
        }
    }

    /// A whole frame gathered: kept in RAM, written to its file (on a thread of its own in the
    /// window; at once in an export, which must leave it on disk), its frame indexed.
    fn nc_finish(&mut self, key: Key, p: Partial) {
        let Some(dir) = dir() else { return };
        let data = Arc::new(p.data);
        self.node_cache.keep(key, data.clone());
        self.node_cache.absent.remove(&key);
        let line = IndexLine {
            sig: hex(&p.sig),
            frame: p.frame,
            level: p.entry.level,
            exact: p.entry.exact,
            key: hex(&key[..16]),
            layer: p.entry.layer.clone(),
        };
        self.node_cache.indexed.insert((p.uid, p.sig, p.frame, p.entry.level, p.entry.exact, key));
        let budget = budget_bytes();
        if self.exact {
            if write_entry(&dir, &key, &p.entry, &data, budget).is_ok() {
                self.node_cache.counters.writes += 1;
                index_add(&dir, p.uid, &line);
            }
            return;
        }
        let writing = self.node_cache.writing.clone();
        if writing.load(Ordering::Acquire) >= WRITES_IN_FLIGHT {
            return;
        }
        writing.fetch_add(1, Ordering::AcqRel);
        self.node_cache.counters.writes += 1;
        let (entry, uid) = (p.entry, p.uid);
        let spawned = std::thread::Builder::new().name("disk-cache-write".into()).spawn(move || {
            if write_entry(&dir, &key, &entry, &data, budget).is_ok() {
                index_add(&dir, uid, &line);
            }
            writing.fetch_sub(1, Ordering::AcqRel);
        });
        if spawned.is_err() {
            self.node_cache.writing.fetch_sub(1, Ordering::AcqRel);
        }
    }

    /// Waits for the frames being written (the end of a render, the tests).
    pub fn node_cache_flush(&self) {
        while self.node_cache.writing.load(Ordering::Acquire) > 0 {
            std::thread::sleep(Duration::from_millis(5));
        }
    }

    /// Counters since the start.
    pub fn node_cache_counters(&self) -> Counters {
        self.node_cache.counters
    }

    /// Lets go of the images held in RAM and of what was learnt about the folder (another
    /// session cleared it, the tests).
    pub fn node_cache_forget(&mut self) {
        let c = self.node_cache.counters;
        self.node_cache = State { counters: c, ..Default::default() };
    }

    fn nc_upload(
        &mut self,
        data: &TiledData,
        float: bool,
        missing: &[(usize, TileCoord)],
        key_of: &dyn Fn(TileCoord) -> TileKey,
        out: &mut [TileRef],
    ) {
        let slot = SLOT_U32 as usize;
        let mut items: Vec<(u32, &[u32])> = Vec::with_capacity(missing.len() * 2);
        for &(i, t) in missing {
            if t.tx >= data.tiles_x || t.ty >= data.tiles_y {
                continue;
            }
            let Some(r) = self.alloc_ref(key_of(t), float) else { continue };
            let words = data.tile(t);
            items.push((r[0], &words[..slot]));
            if float {
                items.push((r[1], &words[slot..]));
            }
            out[i] = r;
            self.stats.uploads += 1;
        }
        self.upload_batch(&items);
    }

    /// The words of `refs` (one or two slots each, in order) read back from the card; the
    /// frame's command list goes on in a new one.
    fn nc_read_back(&mut self, refs: &[TileRef]) -> Option<Vec<u32>> {
        let slots: Vec<u32> = refs.iter().flat_map(|r| r.iter().copied().filter(|s| *s != NONE)).collect();
        if slots.is_empty() {
            return None;
        }
        self.end_frame();
        let need = SLOT_BYTES * slots.len() as u64;
        let staging = self.device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("disk cache readback"),
            size: need,
            usage: wgpu::BufferUsages::MAP_READ | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });
        let mut enc = self.device.create_command_encoder(&wgpu::CommandEncoderDescriptor { label: Some("disk cache readback") });
        for (k, &s) in slots.iter().enumerate() {
            let b = (s / self.slots_per_buffer) as usize;
            let local = (s % self.slots_per_buffer) as u64;
            enc.copy_buffer_to_buffer(&self.pools[b], local * SLOT_BYTES, &staging, k as u64 * SLOT_BYTES, SLOT_BYTES);
        }
        self.queue.submit(Some(enc.finish()));
        let words = self.mapped_words(&staging).ok();
        self.flush();
        words
    }

    /// Precache: frame `self.graph.frame` of DiskCache node `id` computed exactly at full
    /// resolution (as a render does) and written, rgba (or every layer with "all layers").
    /// Ok(false): every layer was already on disk. The caller sets the frame.
    pub fn node_cache_fill(&mut self, id: usize) -> Result<bool, String> {
        let node = self.graph.get(id).cloned().ok_or("no node with this id")?;
        let NodeKind::DiskCache(dp) = &node.kind else { return Err(format!("{} is not a DiskCache node", node.name)) };
        let inp = input_of(&node).ok_or_else(|| format!("{}: input not connected", node.name))?;
        let dir = dir().ok_or("the DiskCache folder is off (Settings)")?;
        if node.disabled || dp.bypass {
            return Err(format!("{}: the node is disabled or bypassed", node.name));
        }
        let keep_exact = self.exact;
        self.exact = true;
        self.begin_frame();
        self.end_frame();
        let layers: Vec<String> =
            if dp.all_layers { self.graph.layers(inp, &self.sources).into_iter().map(|l| l.name).collect() } else { vec![RGBA.to_string()] };
        let r = (|| {
            let mut computed = false;
            for layer in &layers {
                let key = self.nc_key(inp, layer, 0, true);
                if has_entry(&dir, &key) && read_entry(&dir, &key).is_some() {
                    let sig = self.nc_sig(inp);
                    self.nc_index_hit(&dir, node.uid, sig, 0, true, layer, key);
                    self.nc_note_missing(id, inp);
                    continue;
                }
                if !computed {
                    self.prepare_exact(id).map_err(|e| e.to_string())?;
                }
                computed = true;
                let (w, h) = self.graph.size(inp, &self.sources);
                let (gx, gy) = tile_grid(w, h);
                let tiles: Vec<TileCoord> = (0..gy).flat_map(|ty| (0..gx).map(move |tx| TileCoord { tx, ty })).collect();
                let (mut next, mut band) = (0usize, 64usize);
                let mark = self.gpu_mark();
                while next < tiles.len() {
                    let b = &tiles[next..(next + band).min(tiles.len())];
                    self.begin_frame();
                    let refs = self.eval(id, layer, 0, b);
                    self.end_frame();
                    if refs.iter().any(|r| r[0] == NONE) || self.stats.out_of_memory > 0 {
                        self.discard_frame();
                        if band == 1 {
                            return Err(format!("{}: tile {:?} does not fit in video memory even alone", node.name, b[0]));
                        }
                        band = (band / 2).max(1);
                        continue;
                    }
                    next += b.len();
                }
                if let Some(f) = self.gpu_failure_since(mark) {
                    return Err(f);
                }
                if let Some((i, why)) = self.ofx_errors_upstream(id).into_iter().next() {
                    let name = self.graph.get(i).map(|n| n.name.clone()).unwrap_or_default();
                    return Err(format!("{}: not cached, as {name} has no effect ({why})", node.name));
                }
                if let Some(why) = self.scene_errors_upstream(id).into_iter().next() {
                    return Err(format!("{}: not cached, as it was computed without what a node could not read ({why})", node.name));
                }
                if !has_entry(&dir, &key) {
                    return Err(format!(
                        "{}: frame {} computed but not written to {} (folder full or not writable?)",
                        node.name,
                        self.graph.frame,
                        dir.display()
                    ));
                }
            }
            Ok(computed)
        })();
        self.unpin_all();
        self.exact = keep_exact;
        r
    }

    /// A frame found on disk for node `uid`: in its index (once).
    #[allow(clippy::too_many_arguments)]
    fn nc_index_hit(&mut self, dir: &Path, uid: u64, sig: [u8; 16], level: u32, exact: bool, layer: &str, key: Key) {
        let frame = self.graph.frame;
        if self.node_cache.indexed.insert((uid, sig, frame, level, exact, key)) {
            index_add(dir, uid, &IndexLine { sig: hex(&sig), frame, level, exact, key: hex(&key[..16]), layer: layer.to_string() });
        }
    }

    /// The status line of DiskCache node `id` over frames `range`: frames whose rgba image is
    /// on disk for the current upstream state, by its index (looked at every few seconds).
    pub fn node_cache_status(&mut self, id: usize, range: (i32, i32)) -> Option<Status> {
        let node = self.graph.get(id).cloned()?;
        let inp = input_of(&node)?;
        let dir = dir()?;
        let sig = self.nc_sig(inp);
        if let Some((at, s, r, st)) = self.node_cache.status.get(&id) {
            if *s == sig && *r == range && at.elapsed() < Duration::from_secs(3) {
                return Some(st.clone());
            }
        }
        let sig_hex = hex(&sig);
        let (a, b) = (range.0.min(range.1), range.0.max(range.1));
        let mut frames: HashMap<i32, (bool, u64)> = HashMap::new();
        let mut sizes: HashMap<String, Option<u64>> = HashMap::new();
        for l in index_read(&dir, node.uid) {
            if l.sig != sig_hex || l.layer != RGBA || l.frame < a || l.frame > b {
                continue;
            }
            let size = *sizes.entry(l.key.clone()).or_insert_with(|| std::fs::metadata(dir.join(format!("{}.{EXT}", l.key))).ok().map(|m| m.len()));
            let Some(size) = size else { continue };
            let e = frames.entry(l.frame).or_insert((false, 0));
            e.0 |= l.level == 0;
            e.1 = e.1.max(size);
        }
        let st = Status {
            cached: frames.len(),
            full: frames.values().filter(|f| f.0).count(),
            total: (b as i64 - a as i64 + 1).max(0) as usize,
            bytes: sizes.values().flatten().sum(),
            store_bytes: add_used(&dir, 0),
        };
        self.node_cache.status.insert(id, (Instant::now(), sig, range, st.clone()));
        Some(st)
    }

    /// Removes DiskCache node `id`'s files (every upstream state it cached) and forgets them here.
    pub fn node_cache_clear_node(&mut self, id: usize) -> u64 {
        let Some(uid) = self.graph.get(id).map(|n| n.uid) else { return 0 };
        let Some(dir) = dir() else { return 0 };
        self.node_cache_flush();
        let freed = clear_node(&dir, uid);
        self.node_cache_forget();
        freed
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn sample(float: bool) -> (Entry, TiledData) {
        let (w, h) = (300, 200);
        let (tx, ty) = tile_grid(w, h);
        let wpt = if float { 2 * SLOT_U32 as usize } else { SLOT_U32 as usize };
        let data: Vec<u32> = (0..(tx * ty) as usize * wpt).map(|i| (i as u32).wrapping_mul(2654435761) >> (i % 7)).collect();
        (
            Entry { level: 1, exact: false, layer: "depth".into(), width: w, height: h },
            TiledData { tiles_x: tx, tiles_y: ty, words_per_tile: wpt, data },
        )
    }

    #[test]
    fn files_round_trip_bit_exact() {
        for float in [false, true] {
            let (e, d) = sample(float);
            let key = [7u8; 32];
            let b = encode(&key, &e, &d);
            let (e2, d2) = decode(&b, &key).expect("decoded");
            assert_eq!(e2, e);
            assert_eq!((d2.tiles_x, d2.tiles_y, d2.words_per_tile), (d.tiles_x, d.tiles_y, d.words_per_tile));
            assert_eq!(d2.data, d.data);
        }
    }

    #[test]
    fn damaged_cut_or_foreign_files_are_misses() {
        let (e, d) = sample(false);
        let key = [3u8; 32];
        let b = encode(&key, &e, &d);
        // another key
        assert!(decode(&b, &[4u8; 32]).is_none());
        // cut anywhere
        for cut in [0, 10, 60, b.len() / 2, b.len() - 33, b.len() - 1] {
            assert!(decode(&b[..cut], &key).is_none(), "cut at {cut}");
        }
        // one bit flipped anywhere
        for at in [5, 45, 70, b.len() / 3, b.len() - 40, b.len() - 2] {
            let mut x = b.clone();
            x[at] ^= 0x10;
            assert!(decode(&x, &key).is_none(), "flip at {at}");
        }
        // garbage
        assert!(decode(&vec![0u8; 5000], &key).is_none());
    }

    #[test]
    fn folder_writes_reads_evicts_and_clears() {
        let dir = std::env::temp_dir().join(format!("gear-node-cache-test-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        let (e, d) = sample(true);
        let keys: Vec<Key> = (0..4u8).map(|i| [i + 1; 32]).collect();
        let one = write_entry(&dir, &keys[0], &e, &d, u64::MAX).unwrap();
        assert!(one > 0);
        assert!(has_entry(&dir, &keys[0]));
        assert_eq!(read_entry(&dir, &keys[0]).unwrap().1.data, d.data);
        assert!(read_entry(&dir, &keys[1]).is_none());
        // no temporary file left behind
        assert!(std::fs::read_dir(&dir).unwrap().flatten().all(|e| is_entry(&e.path()) || e.path().is_dir()));
        // a truncated file is a miss
        let p = file_of(&dir, &keys[0]);
        let full = std::fs::read(&p).unwrap();
        std::fs::write(&p, &full[..full.len() / 2]).unwrap();
        assert!(read_entry(&dir, &keys[0]).is_none());
        std::fs::write(&p, &full).unwrap();
        // the oldest-read files go first once over the limit
        for (k, key) in keys.iter().enumerate().skip(1) {
            let f = std::fs::File::options().write(true).open(&p).unwrap();
            f.set_modified(SystemTime::now() - Duration::from_secs(1000 - k as u64)).unwrap();
            write_entry(&dir, key, &e, &d, u64::MAX).unwrap();
        }
        let old = SystemTime::now() - Duration::from_secs(5000);
        std::fs::File::options().write(true).open(&p).unwrap().set_modified(old).unwrap();
        // (whatever the drive's free space: a machine with under 20 GB free took everything)
        enforce_limit(&dir, |_| one * 3);
        assert!(!has_entry(&dir, &keys[0]), "least recently read removed");
        assert!(has_entry(&dir, &keys[3]));
        assert!(usage(&dir) <= one * 3);
        // a node's own files
        index_add(&dir, 42, &IndexLine { sig: "a".repeat(32), frame: 5, level: 0, exact: true, key: hex(&keys[3][..16]), layer: RGBA.into() });
        assert_eq!(index_read(&dir, 42).len(), 1);
        assert!(clear_node(&dir, 42) > 0);
        assert!(!has_entry(&dir, &keys[3]));
        assert!(index_read(&dir, 42).is_empty());
        // what is not the cache's stays: the folder is the user's to choose
        let theirs = ["download.tmp", "index/page.html", "index/notes.txt"];
        theirs.iter().for_each(|f| std::fs::write(dir.join(f), b"theirs").unwrap());
        let left_over = dir.join(format!("{}.1-0.tmp", "0".repeat(32)));
        std::fs::write(&left_over, b"").unwrap();
        index_add(&dir, 43, &IndexLine { sig: "a".repeat(32), frame: 5, level: 0, exact: true, key: hex(&keys[3][..16]), layer: RGBA.into() });
        clear(&dir);
        assert_eq!(usage(&dir), 0);
        assert!(!left_over.exists() && !index_of(&dir, 43).exists());
        assert!(theirs.iter().all(|f| dir.join(f).is_file()), "a file of the user's was removed");
        theirs.iter().for_each(|f| std::fs::remove_file(dir.join(f)).unwrap());
        clear(&dir);
        assert!(!dir.join("index").exists());
        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn index_lines_skip_cut_ones() {
        let k = "0".repeat(32);
        let text = format!("{k} 3 0 1 {k} rgba\n{k} 4 1 0 {k} depth.Z\n{k} 5 0\nbroken\n");
        let v = parse_index(&text);
        assert_eq!(v.len(), 2);
        assert_eq!(v[1].layer, "depth.Z");
        assert!(!v[1].exact && v[1].level == 1);
    }
}
