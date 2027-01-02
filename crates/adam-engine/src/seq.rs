//! Image sequences: detecting a sequence from one image (`name.0001.exr` →
//! `name.####.exr`, range read from the folder), path of a frame, and shared RAM cache of
//! decoded layers (the prefetch thread drops upcoming frames there, the display takes
//! them back without rereading them).

use crate::{image_io, TiledData};
use std::collections::{HashMap, HashSet};
use std::path::{Path, PathBuf};
use std::sync::{Arc, Mutex, OnceLock};

/// A sequence: pattern with `#` (as many as digits), first and last frame.
#[derive(Clone, Debug, PartialEq)]
pub struct SeqInfo {
    pub pattern: String,
    pub first: i32,
    pub last: i32,
    /// Frame number of the given file.
    pub frame: i32,
}

/// The frame number of a sequence path: byte range of its token and zero padding. Tokens:
/// `#` runs (`####` = 4 digits, a single `#` = no padding), `@` runs (one `@` per digit),
/// `%04d` / `%d` (printf) and `$F4` / `$F`. The last token of the path counts.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct FrameToken {
    pub start: usize,
    pub end: usize,
    pub pad: usize,
}

/// The widest frame number a token may ask for: a frame is 32 bits, ten digits and a sign. A wider one is not a
/// frame token but part of a name: `my%20draft.png` (a space, as a browser saves it) read as a number of twenty
/// digits, the file then looked for as a sequence and not found; and `%70000d` or `$F999999999` asked the
/// formatting for a width it refuses (a panic) or for a name of that length for every frame.
pub const MAX_PAD: usize = 12;

/// The last frame-number token of `p`'s file name, if any (see `FrameToken`). Folders are not
/// looked at: a `#` or `%d` in a folder's name (`take#2/plate.exr`) is part of the name.
pub fn frame_token(p: &str) -> Option<FrameToken> {
    let b = p.as_bytes();
    let word = |k: usize| b.get(k).is_some_and(|c| c.is_ascii_alphanumeric() || *c == b'_');
    let mut found = None;
    let mut i = p.rfind(['/', '\\']).map_or(0, |k| k + 1);
    while i < b.len() {
        let tok = match b[i] {
            c @ (b'#' | b'@') => {
                let n = b[i..].iter().take_while(|x| **x == c).count();
                // @ only between separators (name.@@@@.exr), not in a name (logo@2x.png, user@host)
                let sep = |k: usize| matches!(b.get(k), Some(b'.' | b'_' | b'-' | b'/' | b'\\'));
                let free = c == b'#' || ((i == 0 || sep(i - 1)) && (i + n == b.len() || sep(i + n)));
                if n > MAX_PAD {
                    // (the whole run is part of the name, not its last twelve)
                    i += n;
                    continue;
                }
                free.then_some((i + n, n))
            }
            b'%' => {
                let digits = b[i + 1..].iter().take_while(|x| x.is_ascii_digit()).count();
                let pad: usize = p[i + 1..i + 1 + digits].parse().unwrap_or(if digits == 0 { 1 } else { usize::MAX }).max(1);
                (b.get(i + 1 + digits) == Some(&b'd') && pad <= MAX_PAD).then_some((i + 2 + digits, pad))
            }
            // (lower case too: path keys are lower case on Windows)
            b'$' if matches!(b.get(i + 1), Some(b'F' | b'f')) => {
                let digits = b[i + 2..].iter().take_while(|x| x.is_ascii_digit()).count();
                let end = i + 2 + digits;
                // $FOO is a variable, not a frame number
                let pad: usize = p[i + 2..end].parse().unwrap_or(if digits == 0 { 1 } else { usize::MAX }).max(1);
                (!word(end) && pad <= MAX_PAD).then_some((end, pad))
            }
            _ => None,
        };
        match tok {
            Some((end, pad)) => {
                found = Some(FrameToken { start: i, end, pad });
                i = end;
            }
            None => i += 1,
        }
    }
    found
}

pub fn is_pattern(p: &str) -> bool {
    frame_token(p).is_some()
}

/// The frame number as written in a file name: zero-padded to `pad` characters, sign
/// included, like printf (`-5` with 4 digits: `-005`).
pub fn frame_number(frame: i32, pad: usize) -> String {
    format!("{frame:0pad$}")
}

/// Path of frame `frame`: the frame token is replaced by the number, zero-padded.
pub fn frame_path(pattern: &str, frame: i32) -> String {
    let Some(t) = frame_token(pattern) else { return pattern.to_string() };
    format!("{}{}{}", &pattern[..t.start], frame_number(frame, t.pad), &pattern[t.end..])
}

/// The pattern written with `#` (as many as the padding).
pub fn to_hashes(pattern: &str) -> String {
    let Some(t) = frame_token(pattern) else { return pattern.to_string() };
    format!("{}{}{}", &pattern[..t.start], "#".repeat(t.pad), &pattern[t.end..])
}

/// Frame number of `mid` if it is exactly how `frame_path` writes some frame with padding `pad`.
fn parse_frame(mid: &str, pad: usize) -> Option<i32> {
    let digits = mid.strip_prefix('-').unwrap_or(mid);
    if digits.is_empty() || !digits.bytes().all(|c| c.is_ascii_digit()) {
        return None;
    }
    let f: i32 = mid.parse().ok()?;
    (frame_number(f, pad) == mid).then_some(f)
}

/// Splits a file name around its last run of digits: (prefix, digits, suffix). A `-` just
/// before the digits, itself after `.` or `_` (or at the start), is the sign of the frame
/// number (`shot.-005.exr`).
fn split_digits(name: &str) -> Option<(String, String, String)> {
    let b = name.as_bytes();
    let end = (0..b.len()).rev().find(|&k| b[k].is_ascii_digit())? + 1;
    let mut start = end;
    while start > 0 && b[start - 1].is_ascii_digit() {
        start -= 1;
    }
    if start > 0 && b[start - 1] == b'-' && (start == 1 || matches!(b[start - 2], b'.' | b'_')) {
        start -= 1;
    }
    Some((name[..start].to_string(), name[start..end].to_string(), name[end..].to_string()))
}

/// If `path` is part of a sequence (at least 2 frames with the same name in the folder),
/// returns its pattern and range.
pub fn detect(path: &Path) -> Option<SeqInfo> {
    let name = path.file_name()?.to_string_lossy().to_string();
    let (pre, digits, suf) = split_digits(&name)?;
    let mut pad = digits.len();
    let dir = path.parent()?;
    let mut mids: Vec<String> = Vec::new();
    for e in std::fs::read_dir(dir).ok()?.flatten() {
        let n = e.file_name().to_string_lossy().to_string();
        if n.len() >= pre.len() + suf.len() && n.starts_with(&pre) && n.ends_with(&suf) {
            mids.push(n[pre.len()..n.len() - suf.len()].to_string());
        }
    }
    // any length: frame 10000 of a #### sequence has five digits (parse_frame keeps only the
    // numbers written with this padding; the range stopped at 9999)
    let frames_of = |pad: usize| -> Vec<i32> { mids.iter().filter_map(|m| parse_frame(m, pad)).collect() };
    let mut frames = frames_of(pad);
    // a number without a leading zero may be a frame of an unpadded sequence (shot9, shot10): it is
    // one when more frames read so (shot10 picked gave 10-12 of shot1..shot12, with a padding of 2)
    if pad > 1 && !digits.trim_start_matches('-').starts_with('0') {
        let unpadded = frames_of(1);
        if unpadded.len() > frames.len() {
            (pad, frames) = (1, unpadded);
        }
    }
    if frames.len() < 2 {
        return None;
    }
    let pattern = dir.join(format!("{pre}{}{suf}", "#".repeat(pad))).to_string_lossy().replace('\\', "/");
    Some(SeqInfo { pattern, first: *frames.iter().min()?, last: *frames.iter().max()?, frame: digits.parse().ok()? })
}

/// Frames of a pattern present in its folder, in order (the frame token must be in the file
/// name; names compared without case on Windows only).
pub fn scan_frames(pattern: &str) -> Vec<i32> {
    let pattern = pattern.replace('\\', "/");
    let (dir, name) = match pattern.rfind('/') {
        Some(i) => (&pattern[..i.max(1)], &pattern[i + 1..]),
        None => (".", pattern.as_str()),
    };
    let dir = if dir.ends_with(':') { format!("{dir}/") } else { dir.to_string() };
    let Some(t) = frame_token(name) else { return Vec::new() };
    let (pre, suf) = (crate::paths::key(&name[..t.start]), crate::paths::key(&name[t.end..]));
    let mut frames: Vec<i32> = std::fs::read_dir(&dir)
        .into_iter()
        .flatten()
        .flatten()
        .filter_map(|e| {
            let n = crate::paths::key(&e.file_name().to_string_lossy());
            if n.len() < pre.len() + suf.len() || !n.starts_with(&pre) || !n.ends_with(&suf) {
                return None;
            }
            parse_frame(&n[pre.len()..n.len() - suf.len()], t.pad)
        })
        .collect();
    frames.sort_unstable();
    frames.dedup();
    frames
}

/// Range of a pattern (frames present in the folder).
pub fn scan(pattern: &str) -> Option<(i32, i32)> {
    let f = scan_frames(pattern);
    Some((*f.first()?, *f.last()?))
}

// ------------------------------------------------------------- RAM cache --

struct RamCache {
    /// key → (data, last use, "ready" key, pyramid level)
    map: HashMap<String, (Arc<TiledData>, u64, String, u32)>,
    bytes: u64,
    budget: u64,
    tick: u64,
    /// Sequence frames in RAM: normalized path → (decoded layers, file layers).
    ready: HashMap<String, (HashSet<String>, HashSet<String>)>,
    /// Frames of the In / Out range, evicted only once all the others are gone: normalized
    /// paths of the sequence frames, and the range itself for video frames.
    keep: HashSet<String>,
    keep_range: Option<(i32, i32)>,
    /// Per video (its path as in the cache keys): the clip frames of the In / Out range.
    keep_video: HashMap<String, (i32, i32)>,
}

impl RamCache {
    /// Does the entry (`key`, its "ready" key) belong to the In / Out range?
    fn kept(&self, key: &str, ready: &str) -> bool {
        if let Some(rest) = key.strip_prefix("video|") {
            // video|path|frame|space|level
            let mut parts = rest.rsplitn(4, '|');
            let f = parts.nth(2).and_then(|f| f.parse::<i32>().ok());
            let range = parts.next().and_then(|p| self.keep_video.get(p)).copied().or(self.keep_range);
            return self.keep_range.is_some() && matches!((range, f), (Some((a, b)), Some(f)) if f >= a && f <= b);
        }
        !self.keep.is_empty() && ready.rsplit_once('@').is_some_and(|(p, _)| self.keep.contains(p))
    }

    /// Next entry to evict: the least recently used outside the In / Out range, and only
    /// when none is left, the least recently used of the range.
    fn victim(&self) -> Option<String> {
        self.map.iter().min_by_key(|(k, v)| (self.kept(k, &v.2), v.1)).map(|(k, _)| k.clone())
    }
}

fn ram() -> &'static Mutex<RamCache> {
    static RAM: OnceLock<Mutex<RamCache>> = OnceLock::new();
    RAM.get_or_init(|| {
        let gb: u64 = std::env::var("GEAR_COMP_RAM_CACHE_GB").ok().and_then(|v| v.parse().ok()).unwrap_or(48);
        Mutex::new(RamCache { map: HashMap::new(), bytes: 0, budget: gb << 30, tick: 0, ready: HashMap::new(), keep: HashSet::new(), keep_range: None, keep_video: HashMap::new() })
    })
}

/// Cache key of a path (see `paths::key`: without case on Windows only).
pub fn norm(p: &str) -> String {
    crate::paths::key(p)
}

pub fn ram_get(key: &str) -> Option<Arc<TiledData>> {
    let mut r = ram().lock().ok()?;
    r.tick += 1;
    let t = r.tick;
    let e = r.map.get_mut(key)?;
    e.1 = t;
    Some(e.0.clone())
}

/// Key of a frame's "ready" state: path and level (0: full resolution, 1: proxy).
fn ready_key(path: &str, level: u32) -> String {
    format!("{}@{}", norm(path), level.min(1))
}

pub fn ram_put(key: String, data: Arc<TiledData>, path: &str, level: u32) {
    let Ok(mut r) = ram().lock() else { return };
    r.tick += 1;
    let t = r.tick;
    let sz = (data.data.len() * 4) as u64;
    if let Some(old) = r.map.insert(key, (data, t, ready_key(path, level), level)) {
        r.bytes -= (old.0.data.len() * 4) as u64;
    }
    r.bytes += sz;
    // a frame outside the In / Out range never pushes out one of the range: once only those
    // remain, it is the one that goes
    while r.bytes > r.budget && r.map.len() > 1 {
        let Some(k) = r.victim() else { break };
        if let Some((d, _, p, _)) = r.map.remove(&k) {
            r.bytes -= (d.data.len() * 4) as u64;
            r.ready.remove(&p);
        }
    }
}

/// Working resolution change (proxy, playback): keeps only the frames of level
/// `level`; the other levels go instead of adding up. Returns the freed bytes.
pub fn ram_keep_level(level: u32) -> u64 {
    let Ok(mut r) = ram().lock() else { return 0 };
    // image sequence frames (PNG / JPEG / TIFF) keep all their levels: the full resolution comes
    // with the decoding and the smaller ones are derived from it; dropping it meant decoding the
    // file again on the UI thread as soon as the viewer zoomed in (the cache budget still applies)
    let gone: Vec<String> = r.map.iter().filter(|(k, v)| v.3 != level && !k.starts_with("image|")).map(|(k, _)| k.clone()).collect();
    let mut freed = 0;
    for k in gone {
        if let Some((d, _, p, _)) = r.map.remove(&k) {
            let b = (d.data.len() * 4) as u64;
            r.bytes -= b;
            freed += b;
            r.ready.remove(&p);
        }
    }
    freed
}

/// Running short of RAM: frees at least `need` bytes from the cache, least recent first,
/// the frames of the In / Out range last.
pub fn ram_trim(need: u64) -> u64 {
    let Ok(mut r) = ram().lock() else { return 0 };
    let mut freed = 0;
    while freed < need && !r.map.is_empty() {
        let Some(k) = r.victim() else { break };
        if let Some((d, _, p, _)) = r.map.remove(&k) {
            let b = (d.data.len() * 4) as u64;
            r.bytes -= b;
            freed += b;
            r.ready.remove(&p);
        }
    }
    freed
}

/// Frames of the In / Out range (`paths`: sequence frames, `range`: video frames; `None`:
/// no range), kept in RAM before all the others.
pub fn ram_keep(paths: &[String], range: Option<(i32, i32)>) {
    if let Ok(mut r) = ram().lock() {
        r.keep = if range.is_some() { paths.iter().map(|p| norm(p)).collect() } else { HashSet::new() };
        r.keep_range = range;
    }
}

/// The clip frames of video `path` that the In / Out range shows (None: no range), kept in
/// RAM before the others (a video's frames are numbered in the clip, not on the timeline).
pub fn ram_keep_video(path: &str, range: Option<(i32, i32)>) {
    if let Ok(mut r) = ram().lock() {
        match range {
            Some(x) => {
                r.keep_video.insert(path.to_string(), x);
            }
            None => {
                r.keep_video.remove(path);
            }
        }
    }
}

/// Is this sequence frame one of the In / Out range (always true without a range)?
pub fn ram_is_kept(path: &str) -> bool {
    ram().lock().map(|r| r.keep_range.is_none() || r.keep.contains(&norm(path))).unwrap_or(true)
}

/// Is there still room in the RAM cache (at least 15 % free) to decode frames
/// ahead without evicting those already ready?
pub fn ram_room() -> bool {
    ram().lock().map(|r| r.bytes < r.budget / 100 * 85).unwrap_or(false)
}

// ------------------------------------------------------- decoded images --
//
// Frames of PNG / JPEG / TIFF sequences, decoded ahead like the EXR ones, several at once in
// the decoding pool (a PNG inflates on one thread only: parallelism comes from decoding many
// frames at the same time). Each frame goes straight into tiles of the sequence RAM cache
// (`ram_put`, same budget as EXR frames: 8 bytes per pixel instead of the 16 of a float image),
// in the colour space read from the file; only that space and the size are kept aside, so the
// frame's source finds its tiles without decoding again. Without this the frames were never
// "ready" and playback waited for ever.

struct ImageMeta {
    /// Colour space read from the file (ICC profile, else sRGB), size.
    map: HashMap<String, (image_io::InputSpace, u32, u32)>,
    /// Frames being decoded (not to be decoded twice).
    pending: HashSet<String>,
}

fn images() -> &'static Mutex<ImageMeta> {
    static IMG: OnceLock<Mutex<ImageMeta>> = OnceLock::new();
    IMG.get_or_init(|| Mutex::new(ImageMeta { map: HashMap::new(), pending: HashSet::new() }))
}

/// RAM cache key of a decoded image frame, as tiles, in colour space `space`.
pub fn image_key(path: &str, space: image_io::InputSpace, level: u32) -> String {
    format!("image|{}|{space:?}|{level}", norm(path))
}

/// Colour space read from the file and size of image `path`, if the prefetch decoded it.
pub fn image_meta(path: &Path) -> Option<(image_io::InputSpace, u32, u32)> {
    images().lock().ok()?.map.get(&norm(&path.to_string_lossy())).copied()
}

/// Claims the decoding of `path` for the caller: false if it is already decoded (tiles in
/// RAM) or being decoded by someone else.
pub fn image_claim(path: &Path) -> bool {
    let key = norm(&path.to_string_lossy());
    let Ok(mut c) = images().lock() else { return false };
    if c.pending.contains(&key) {
        return false;
    }
    if let Some((space, _, _)) = c.map.get(&key).copied() {
        if ram_get(&image_key(&key, space, 1)).is_some() {
            // already there, but its "ready" mark may have gone with one of its small levels
            // (they share it): marked again, or playback would wait for it for ever
            drop(c);
            let p = path.to_string_lossy();
            mark_ready(&p, 1, [crate::RGBA.to_string()], [crate::RGBA.to_string()]);
            if ram_get(&image_key(&key, space, 0)).is_some() {
                mark_ready(&p, 0, [crate::RGBA.to_string()], [crate::RGBA.to_string()]);
            }
            return false;
        }
    }
    c.pending.insert(key);
    true
}

/// Image frames being decoded right now.
pub fn images_in_flight() -> usize {
    images().lock().map(|c| c.pending.len()).unwrap_or(0)
}

/// Decodes image `path` (its local copy if there is one) into tiles of the RAM cache and marks
/// the frame ready. A file that cannot be read is marked ready too: the display then shows the
/// error instead of playback waiting for it.
pub fn prefetch_image(path: &Path) {
    let key = norm(&path.to_string_lossy());
    let p = path.to_string_lossy().to_string();
    let ready = |p: &str| {
        for level in [0, 1] {
            mark_ready(p, level, [crate::RGBA.to_string()], [crate::RGBA.to_string()]);
        }
    };
    let done = || {
        if let Ok(mut c) = images().lock() {
            c.pending.remove(&key);
        }
    };
    if let Some((space, _, _)) = image_meta(path) {
        if ram_get(&image_key(&p, space, 1)).is_some() {
            ready(&p);
            done();
            return;
        }
    }
    let t0 = std::time::Instant::now();
    let Ok(bytes) = read_frame(path, |p, _| read_gated(p)) else {
        ready(&p);
        done();
        return;
    };
    let t_read = t0.elapsed();
    let ext = path.extension().map(|e| e.to_string_lossy().to_lowercase()).unwrap_or_default();
    // PNG / JPEG straight from their bytes; TIFF through the float image
    let (w, h, detected, tiles, t_dec) = match image_io::decode_packed_bytes(&ext, &bytes) {
        Ok(Some(pk)) => {
            let t_dec = t0.elapsed();
            let detected = pk.space();
            (pk.width, pk.height, detected, crate::packed_tiles(&pk, detected), t_dec)
        }
        Ok(None) => match image_io::decode_bytes(&ext, &bytes) {
            Ok(d) => {
                let t_dec = t0.elapsed();
                let detected = image_io::detect_space(&d);
                let (w, h) = (d.width, d.height);
                (w, h, detected, crate::image_tiles(d, detected), t_dec)
            }
            Err(_) => {
                ready(&p);
                done();
                return;
            }
        },
        Err(_) => {
            ready(&p);
            done();
            return;
        }
    };
    drop(bytes);
    // proxy (half resolution) and the smaller levels, as for EXR frames: the viewer shows a
    // sequence at its working level without sending the full frame to the GPU
    let t_pyr = std::time::Instant::now();
    let tiles = Arc::new(tiles);
    let proxy = Arc::new(tiles.half_res(w, h));
    let mut levels = Vec::new();
    let mut cur = proxy.clone();
    for lvl in 2..adam_core::level_count(w, h) {
        let (lw, lh) = adam_core::level_size(w, h, lvl - 1);
        let d = Arc::new(cur.half_res(lw, lh));
        levels.push((lvl, d.clone()));
        cur = d;
    }
    let t_pyr = t_pyr.elapsed();
    if let Ok(mut c) = images().lock() {
        c.map.insert(key.clone(), (detected, w, h));
    }
    ram_put(image_key(&p, detected, 0), tiles, &p, 0);
    for (lvl, d) in levels {
        ram_put(image_key(&p, detected, lvl), d, &p, 1);
    }
    ram_put(image_key(&p, detected, 1), proxy, &p, 1);
    diag(|| {
        let name = path.file_name().map(|n| n.to_string_lossy().to_string()).unwrap_or_default();
        format!("image {name} {w}x{h}: read {:.0} ms, decode {:.0} ms, tiles {:.0} ms (pyramid {:.0} ms), {} decoding", t_read.as_secs_f64() * 1e3, (t_dec - t_read).as_secs_f64() * 1e3, (t0.elapsed() - t_dec).as_secs_f64() * 1e3, t_pyr.as_secs_f64() * 1e3, images_in_flight())
    });
    ready(&p);
    done();
}

/// At most this many frame files read at once: a network share drops reads ("cannot open the
/// file") when dozens are open together, while decoding may go on in parallel.
const READ_SLOTS: usize = 6;

fn read_gate() -> &'static (Mutex<usize>, std::sync::Condvar) {
    static G: OnceLock<(Mutex<usize>, std::sync::Condvar)> = OnceLock::new();
    G.get_or_init(|| (Mutex::new(0), std::sync::Condvar::new()))
}

/// The whole file, at most `READ_SLOTS` reads in flight, each retried on a passing error.
pub fn read_gated(path: &Path) -> std::io::Result<Vec<u8>> {
    let (m, cv) = read_gate();
    {
        let mut n = m.lock().unwrap_or_else(|e| e.into_inner());
        while *n >= READ_SLOTS {
            n = cv.wait(n).unwrap_or_else(|e| e.into_inner());
        }
        *n += 1;
    }
    let r = image_io::read_retry(path);
    {
        let mut n = m.lock().unwrap_or_else(|e| e.into_inner());
        *n -= 1;
        cv.notify_one();
    }
    r
}

/// Playback diagnostics: `GEAR_COMP_VIDEO_DIAG=<file>` appends one line per decoded video or image
/// frame (decoding, conversion, waits). Nothing is formatted when the variable is not set.
pub fn diag(line: impl FnOnce() -> String) {
    use std::io::Write;
    static FILE: OnceLock<Option<Mutex<std::fs::File>>> = OnceLock::new();
    let f = FILE.get_or_init(|| {
        let p = std::env::var_os("GEAR_COMP_VIDEO_DIAG")?;
        std::fs::OpenOptions::new().create(true).append(true).open(p).ok().map(Mutex::new)
    });
    if let Some(f) = f {
        if let Ok(mut f) = f.lock() {
            let _ = writeln!(f, "{}", line());
        }
    }
}

/// Records the layers of `path` present in RAM at level `level` (`file`: all the file's layers).
pub fn mark_ready(path: &str, level: u32, loaded: impl IntoIterator<Item = String>, file: impl IntoIterator<Item = String>) {
    if let Ok(mut r) = ram().lock() {
        let e = r.ready.entry(ready_key(path, level)).or_default();
        e.0.extend(loaded);
        if e.1.is_empty() {
            e.1.extend(file);
        }
    }
}

/// Are the layers `names` of `path` (those the file contains) all in RAM at level `level`?
pub fn is_ready(path: &str, level: u32, names: &[String]) -> bool {
    ram().lock()
        .map(|r| match r.ready.get(&ready_key(path, level)) {
            Some((loaded, file)) => names.iter().all(|n| loaded.contains(n) || !file.contains(n)),
            None => false,
        })
        .unwrap_or(false)
}

// ------------------------------------------------------------ local copy --
//
// X: is limited by the network (~100 MB/s): each sequence frame is copied as is
// to the local disk, then always reread from there (decoding, headers). Folder `GEAR_COMP_SEQ_CACHE`
// (default `seq` in the platform's cache folder), budget `GEAR_COMP_SEQ_CACHE_GB` (default 80, less
// when the drive would keep under `CACHE_KEEP_FREE`): beyond it, the copies used longest ago are
// removed, and a copy nobody used for `CACHE_UNUSED_DAYS` is removed at startup.

/// The file that says where a folder of copies comes from, written there before its first copy.
const ORIGIN: &str = "source.txt";

/// Whether `d` is a folder of copies: named as [`mirror_path`] does (16 hexadecimal digits), with
/// its [`ORIGIN`]. The folder the copies go to is the user's to choose and may hold anything
/// else: only these folders are counted, listed or emptied.
fn is_copy_folder(d: &Path) -> bool {
    let named = d.file_name().and_then(|n| n.to_str()).is_some_and(|n| n.len() == 16 && n.bytes().all(|b| matches!(b, b'0'..=b'9' | b'a'..=b'f')));
    named && d.join(ORIGIN).is_file()
}

/// The folders of copies in `dir` (see [`is_copy_folder`]).
fn copy_folders(dir: &Path) -> impl Iterator<Item = PathBuf> {
    std::fs::read_dir(dir).into_iter().flatten().flatten().map(|e| e.path()).filter(|d| is_copy_folder(d))
}

/// The files of a folder of copies, its [`ORIGIN`] left out.
fn files_of(folder: &Path) -> impl Iterator<Item = std::fs::DirEntry> {
    std::fs::read_dir(folder).into_iter().flatten().flatten().filter(|f| f.file_name() != ORIGIN)
}

/// A copy being written.
fn is_part(p: &Path) -> bool {
    p.extension().is_some_and(|e| e == "part")
}

struct Mirror {
    dir: PathBuf,
    budget: u64,
    /// normalized source path → (local copy, size, source date)
    local: HashMap<String, (PathBuf, u64, u64)>,
    busy: HashSet<String>,
}

static MIRROR: OnceLock<(Mutex<Mirror>, std::sync::Condvar)> = OnceLock::new();

fn mirror_gb() -> u64 {
    std::env::var("GEAR_COMP_SEQ_CACHE_GB").ok().and_then(|v| v.parse().ok()).unwrap_or(80)
}

/// Can the read-ahead workers make local copies? Consult the live setting,
/// without starting the mirror's directory scan on the UI thread.
pub fn mirror_enabled() -> bool {
    match MIRROR.get() {
        Some((m, _)) => m.lock().is_ok_and(|g| g.budget > 0),
        None => mirror_gb() > 0,
    }
}

fn mirror() -> &'static (Mutex<Mirror>, std::sync::Condvar) {
    MIRROR.get_or_init(|| {
        let dir = std::env::var_os("GEAR_COMP_SEQ_CACHE").map(PathBuf::from).unwrap_or_else(|| adam_core::platform::cache_root().join("seq"));
        let gb = mirror_gb();
        // interrupted copies from a previous session
        for f in copy_folders(&dir).flat_map(|d| files_of(&d)).filter(|f| is_part(&f.path())) {
            let _ = std::fs::remove_file(f.path());
        }
        (Mutex::new(Mirror { dir, budget: gb << 30, local: HashMap::new(), busy: HashSet::new() }), std::sync::Condvar::new())
    })
}

fn mtime_of(m: &std::fs::Metadata) -> u64 {
    m.modified().ok().and_then(|t| t.duration_since(std::time::UNIX_EPOCH).ok()).map(|d| d.as_secs()).unwrap_or(0)
}

/// Marks a copy as used now, for `make_room` and `expire_mirror`. A copy keeps its source's date
/// on Windows, so a new copy is marked too.
fn touch(p: &Path) {
    let _ = std::fs::File::options().append(true).open(p).and_then(|f| f.set_modified(std::time::SystemTime::now()));
}

/// Removes the copies nobody used for `age` (all of them when none are wanted: a size of 0), and
/// the folders left without any.
pub fn expire_mirror(age: std::time::Duration) {
    let Ok((dir, budget)) = mirror().0.lock().map(|m| (m.dir.clone(), m.budget)) else { return };
    let age = if budget == 0 { std::time::Duration::ZERO } else { age };
    let Some(limit) = std::time::SystemTime::now().checked_sub(age) else { return };
    expire_in(&dir, limit);
    if let Ok(mut m) = mirror().0.lock() {
        m.local.retain(|_, v| v.0.exists());
    }
}

/// See [`expire_mirror`]: the copies of `dir` last used before `limit`.
fn expire_in(dir: &Path, limit: std::time::SystemTime) {
    for d in copy_folders(dir) {
        let mut left = 0;
        for f in files_of(&d) {
            let unused = f.metadata().and_then(|m| m.modified()).is_ok_and(|t| t < limit);
            if !(unused && std::fs::remove_file(f.path()).is_ok()) {
                left += 1;
            }
        }
        if left == 0 {
            let _ = std::fs::remove_dir_all(&d);
        }
    }
}

fn mirror_path(dir: &Path, src: &Path) -> PathBuf {
    let parent = src.parent().map(|p| norm(&p.to_string_lossy())).unwrap_or_default();
    let h = blake3::hash(parent.as_bytes()).to_hex()[..16].to_string();
    dir.join(h).join(src.file_name().unwrap_or_default())
}

/// Existing local copy of `src`: (path, size, source date). A copy from a
/// previous session is recognized (and checked against the source) on the first call.
pub fn local_file(src: &Path) -> Option<(PathBuf, u64, u64)> {
    let key = norm(&src.to_string_lossy());
    let dir = {
        let m = mirror().0.lock().ok()?;
        if let Some(v) = m.local.get(&key) {
            return Some(v.clone());
        }
        m.dir.clone()
    };
    let dst = mirror_path(&dir, src);
    let lm = std::fs::metadata(&dst).ok()?;
    let meta = std::fs::metadata(src).ok()?;
    let (len, mt) = (meta.len(), mtime_of(&meta));
    if lm.len() != len || mtime_of(&lm) < mt {
        return None;
    }
    touch(&dst);
    let v = (dst, len, mt);
    mirror().0.lock().ok()?.local.insert(key, v.clone());
    Some(v)
}

/// A prefetch may evict a copy between looking it up and opening it. Try the
/// source once on failure, including when another process removed the copy.
/// Only a successful local read can reuse the recorded source length and date.
pub(super) fn read_frame<T, E>(src: &Path, mut read: impl FnMut(&Path, Option<(u64, u64)>) -> Result<T, E>) -> Result<T, E> {
    if let Some((local, len, mt)) = local_file(src) {
        if let Ok(value) = read(&local, Some((len, mt))) {
            return Ok(value);
        }
        if !local.exists() {
            if let Ok(mut m) = mirror().0.lock() {
                let key = norm(&src.to_string_lossy());
                if m.local.get(&key).is_some_and(|v| v.0 == local && v.1 == len && v.2 == mt) {
                    m.local.remove(&key);
                }
            }
        }
    }
    read(src, None)
}

pub fn is_local(src: &str) -> bool {
    mirror().0.lock().map(|m| m.local.contains_key(&norm(src))).unwrap_or(false)
}

/// Makes room for `need` bytes by deleting the oldest copies (never a folder's `source.txt`: it
/// is the oldest file there, and without it the folder's copies never expired and the Settings
/// list lost where they come from).
fn make_room(dir: &Path, budget: u64, need: u64) -> bool {
    make_room_within(dir, need, |total| crate::cache_budget(dir, budget, total))
}

/// See [`make_room`]: `budget` gives the bytes the copies may hold from what they hold now
/// (the drive's free space taken into account; a test gives a fixed one).
fn make_room_within(dir: &Path, need: u64, budget: impl FnOnce(u64) -> u64) -> bool {
    let mut files: Vec<(std::time::SystemTime, u64, PathBuf)> = Vec::new();
    for f in copy_folders(dir).flat_map(|d| files_of(&d)) {
        if let Some(m) = f.metadata().ok().filter(|m| m.is_file()) {
            files.push((m.modified().unwrap_or(std::time::UNIX_EPOCH), m.len(), f.path()));
        }
    }
    let mut total: u64 = files.iter().map(|f| f.1).sum();
    let budget = budget(total);
    // An oversized frame cannot be cached even in an empty mirror.
    // Trim any existing excess but keep the copies that still fit.
    let keep = budget.checked_sub(need).unwrap_or(budget);
    files.sort_by_key(|f| f.0);
    for (_, len, p) in files {
        if total <= keep {
            break;
        }
        // Another worker is still writing this file. Count its bytes but leave it alone.
        if is_part(&p) {
            continue;
        }
        if std::fs::remove_file(&p).is_ok() {
            total -= len;
            if let Ok(mut m) = mirror().0.lock() {
                m.local.retain(|_, v| v.0 != p);
            }
        }
    }
    need <= budget && total <= keep
}

/// Copies `src` locally if not already done (only one copy at a time per file);
/// returns the copy, or None if copying is impossible (the source will then be reread).
pub fn ensure_local(src: &Path) -> Option<(PathBuf, u64, u64)> {
    let key = norm(&src.to_string_lossy());
    let (m, cv) = mirror();
    let (dir, budget) = {
        let mut g = m.lock().ok()?;
        loop {
            if let Some(v) = g.local.get(&key) {
                return Some(v.clone());
            }
            // With copies disabled even checking every source and scanning the
            // mirror for room can take seconds on a network sequence.
            if g.budget == 0 {
                return None;
            }
            if !g.busy.contains(&key) {
                break;
            }
            g = cv.wait(g).ok()?;
        }
        g.busy.insert(key.clone());
        (g.dir.clone(), g.budget)
    };
    let done = (|| -> Option<(PathBuf, u64, u64)> {
        let meta = std::fs::metadata(src).ok()?;
        let (len, mt) = (meta.len(), mtime_of(&meta));
        let dst = mirror_path(&dir, src);
        // copy from a previous session still valid?
        if let Ok(lm) = std::fs::metadata(&dst) {
            if lm.len() == len && mtime_of(&lm) >= mt {
                touch(&dst);
                return Some((dst, len, mt));
            }
        }
        std::fs::create_dir_all(dst.parent()?).ok()?;
        // where this folder comes from, for the Settings list of copied sequences and to know the
        // folder as one of copies (without it nothing would ever be removed there: no copy)
        let origin = dst.parent()?.join(ORIGIN);
        if !origin.exists() {
            std::fs::write(&origin, src.parent().map(|p| p.to_string_lossy().replace('\\', "/")).unwrap_or_default()).ok()?;
        }
        if !make_room(&dir, budget, len) {
            return None;
        }
        let tmp = dst.with_extension("part");
        std::fs::copy(src, &tmp).ok()?;
        std::fs::rename(&tmp, &dst).ok()?;
        touch(&dst);
        Some((dst, len, mt))
    })();
    let mut g = m.lock().ok()?;
    g.busy.remove(&key);
    if let Some(v) = &done {
        g.local.insert(key, v.clone());
    }
    cv.notify_all();
    done
}

// ------------------------------------------------------------ reload --

/// Is `name` a frame of sequence pattern `pattern` (same folder, same name around the frame number)?
pub fn matches_pattern(pattern: &str, name: &str) -> bool {
    let (p, n) = (norm(pattern), norm(name));
    let Some(t) = frame_token(&p) else { return p == n };
    let (pre, suf) = (&p[..t.start], &p[t.end..]);
    n.len() >= pre.len() + suf.len() && n.starts_with(pre) && n.ends_with(suf) && parse_frame(&n[pre.len()..n.len() - suf.len()], t.pad).is_some()
}

/// Forgets what was checked for the pattern's files (local copy, ready frames): they
/// will be rechecked against the source on next access (Reload).
pub fn forget(pattern: &str) {
    if let Ok(mut m) = mirror().0.lock() {
        m.local.retain(|k, _| !matches_pattern(pattern, k));
    }
    if let Ok(mut r) = ram().lock() {
        r.ready.retain(|k, _| {
            let path = k.rsplit_once('@').map(|(p, _)| p).unwrap_or(k);
            !matches_pattern(pattern, path)
        });
    }
}

/// A sequence copied locally: folder (key), original folder, bytes, frames, last copy.
#[derive(Clone, Debug)]
pub struct MirrorEntry {
    pub key: String,
    pub source: String,
    pub bytes: u64,
    pub files: usize,
    pub newest: std::time::SystemTime,
}

/// Sequences copied locally, most recently copied first.
pub fn mirror_listing() -> Vec<MirrorEntry> {
    let dir = mirror().0.lock().map(|m| m.dir.clone()).unwrap_or_default();
    listing_in(&dir)
}

/// The sequences copied in folder `dir` (see `mirror_listing`).
fn listing_in(dir: &Path) -> Vec<MirrorEntry> {
    let mut out = Vec::new();
    for d in copy_folders(dir) {
        let mut e = MirrorEntry {
            key: d.file_name().unwrap_or_default().to_string_lossy().to_string(),
            source: std::fs::read_to_string(d.join(ORIGIN)).unwrap_or_default(),
            bytes: 0,
            files: 0,
            newest: std::time::UNIX_EPOCH,
        };
        // every copied frame, whatever its format (PNG, DPX, TIFF and JPEG sequences are copied
        // too; only EXR frames were counted, and an image sequence was not listed)
        for m in files_of(&d).filter(|f| !is_part(&f.path())).filter_map(|f| f.metadata().ok()).filter(|m| m.is_file()) {
            e.bytes += m.len();
            e.files += 1;
            e.newest = e.newest.max(m.modified().unwrap_or(std::time::UNIX_EPOCH));
        }
        if e.files > 0 {
            out.push(e);
        }
    }
    out.sort_by(|a, b| b.newest.cmp(&a.newest));
    out
}

/// Deletes the local copy of a sequence (folder `key` from the list).
pub fn remove_mirror(key: &str) {
    let Ok(mut m) = mirror().0.lock() else { return };
    let d = m.dir.join(key);
    if !is_copy_folder(&d) {
        return;
    }
    m.local.retain(|_, v| !v.0.starts_with(&d));
    let _ = std::fs::remove_dir_all(&d);
}

// ---------------------------------------------------------------- settings --

/// Budget of the sequence RAM cache (GB), changeable on the fly (Preferences).
pub fn set_ram_budget_gb(gb: u64) {
    if let Ok(mut r) = ram().lock() {
        r.budget = gb << 30;
    }
}

/// (bytes used, budget) of the sequence RAM cache.
pub fn ram_usage() -> (u64, u64) {
    ram().lock().map(|r| (r.bytes, r.budget)).unwrap_or((0, 0))
}

/// Folder and budget (GB) of the sequences' local copy.
pub fn set_mirror(dir: &str, gb: u64) {
    if let Ok(mut m) = mirror().0.lock() {
        let dir = PathBuf::from(dir);
        if dir != m.dir {
            m.local.clear();
            m.dir = dir;
        }
        m.budget = gb << 30;
    }
}

/// Bytes taken by the copies in folder `dir`.
pub fn copies_size(dir: &Path) -> u64 {
    copy_folders(dir).flat_map(|d| files_of(&d)).filter_map(|f| f.metadata().ok()).filter(|m| m.is_file()).map(|m| m.len()).sum()
}

/// Empties the local copy (files being copied are left).
pub fn clear_mirror() {
    let Ok(mut m) = mirror().0.lock() else { return };
    m.local.clear();
    clear_in(&m.dir);
}

/// See [`clear_mirror`]: the copies of `dir`.
fn clear_in(dir: &Path) {
    for f in copy_folders(dir).flat_map(|d| files_of(&d)).filter(|f| !is_part(&f.path())) {
        let _ = std::fs::remove_file(f.path());
    }
}

/// Empties the sequence RAM cache.
pub fn clear_ram() {
    if let Ok(mut r) = ram().lock() {
        r.map.clear();
        r.ready.clear();
        r.bytes = 0;
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_frame_evicted_just_before_open_is_read_from_its_source() {
        let dir = std::env::temp_dir().join(format!("adam_read_evicted_{}", std::process::id()));
        std::fs::create_dir(&dir).unwrap();
        let src = dir.join("plate.0012.exr");
        let copy = dir.join("local.0012.exr");
        std::fs::write(&src, b"source").unwrap();
        std::fs::copy(&src, &copy).unwrap();
        let key = norm(&src.to_string_lossy());
        mirror().0.lock().unwrap().local.insert(key, (copy.clone(), 6, 42));
        // A hit needs no second lookup at the source.
        let mut calls = Vec::new();
        let bytes = read_frame(&src, |p, stamp| {
            calls.push((p.to_owned(), stamp));
            std::fs::read(p)
        }).unwrap();
        assert_eq!(calls, [(copy.clone(), Some((6, 42)))]);
        assert_eq!(bytes, b"source");
        calls.clear();
        let bytes = read_frame(&src, |p, stamp| {
            calls.push((p.to_owned(), stamp));
            if p == copy {
                std::fs::remove_file(p).unwrap();
            }
            std::fs::read(p)
        }).unwrap();
        assert_eq!(calls, [(copy, Some((6, 42))), (src.clone(), None)]);
        assert_eq!(bytes, b"source");
        assert!(!is_local(&src.to_string_lossy()));
        std::fs::remove_file(&src).unwrap();
        let error = read_frame(&src, |p, _| std::fs::read(p)).unwrap_err();
        assert_eq!(error.kind(), std::io::ErrorKind::NotFound);
        std::fs::remove_dir(dir).unwrap();
    }

    #[test]
    fn a_full_mirror_refuses_the_copy_and_keeps_writes_in_flight() {
        let dir = std::env::temp_dir().join(format!("adam_mirror_limit_{}", std::process::id()));
        let sub = dir.join("0123456789abcdef");
        std::fs::create_dir_all(&sub).unwrap();
        std::fs::write(sub.join(ORIGIN), b"").unwrap();
        assert!(!make_room_within(&dir, 1, |_| 0));
        let pending = sub.join("plate.0002.part");
        std::fs::write(&pending, [0; 8]).unwrap();
        assert!(!make_room_within(&dir, 4, |_| 11));
        assert_eq!(std::fs::read(&pending).unwrap(), [0; 8]);
        assert!(make_room_within(&dir, 4, |_| 12));
        let valid = sub.join("plate.0001.exr");
        std::fs::write(&valid, [1; 4]).unwrap();
        assert!(!make_room_within(&dir, 13, |_| 12));
        assert_eq!(std::fs::read(&valid).unwrap(), [1; 4]);
        std::fs::remove_file(valid).unwrap();
        std::fs::remove_file(pending).unwrap();
        std::fs::remove_file(sub.join(ORIGIN)).unwrap();
        std::fs::remove_dir(sub).unwrap();
        std::fs::remove_dir(dir).unwrap();
    }

    #[test]
    fn in_out_frames_are_evicted_last() {
        // the In / Out frames go only once all the others are gone, even when older
        let mut r = RamCache { map: HashMap::new(), bytes: 0, budget: 0, tick: 0, ready: HashMap::new(), keep: HashSet::new(), keep_range: Some((10, 20)), keep_video: HashMap::new() };
        r.keep.insert(norm("X:/shot/a.0010.exr"));
        let d = Arc::new(TiledData { tiles_x: 1, tiles_y: 1, words_per_tile: 1, data: vec![0] });
        r.map.insert("exr|in".into(), (d.clone(), 1, ready_key("X:/shot/a.0010.exr", 1), 1));
        r.map.insert("video|C:/v.mov|15|Rec709Video|1".into(), (d.clone(), 2, ready_key("C:/v.mov", 1), 1));
        r.map.insert("exr|out".into(), (d.clone(), 3, ready_key("X:/shot/a.0300.exr", 1), 1));
        r.map.insert("video|C:/v.mov|30|Rec709Video|1".into(), (d.clone(), 4, ready_key("C:/v.mov", 1), 1));
        let mut order = Vec::new();
        while let Some(k) = r.victim() {
            r.map.remove(&k);
            order.push(k);
        }
        assert_eq!(order, ["exr|out", "video|C:/v.mov|30|Rec709Video|1", "exr|in", "video|C:/v.mov|15|Rec709Video|1"]);
    }

    /// A video placed later in the timeline numbers its frames in the clip: the In / Out range
    /// (timeline 10-20) keeps its clip frames 110-120, not its frames 10-20.
    #[test]
    fn a_shifted_video_keeps_its_own_in_out_frames() {
        let mut r = RamCache { map: HashMap::new(), bytes: 0, budget: 0, tick: 0, ready: HashMap::new(), keep: HashSet::new(), keep_range: Some((10, 20)), keep_video: HashMap::new() };
        r.keep_video.insert("C:/v.mov".into(), (110, 120));
        let d = Arc::new(TiledData { tiles_x: 1, tiles_y: 1, words_per_tile: 1, data: vec![0] });
        r.map.insert("video|C:/v.mov|115|Rec709Video|1".into(), (d.clone(), 1, ready_key("C:/v.mov", 1), 1));
        r.map.insert("video|C:/v.mov|15|Rec709Video|1".into(), (d.clone(), 2, ready_key("C:/v.mov", 1), 1));
        r.map.insert("video|C:/w.mov|15|Rec709Video|1".into(), (d.clone(), 3, ready_key("C:/w.mov", 1), 1));
        let mut order = Vec::new();
        while let Some(k) = r.victim() {
            r.map.remove(&k);
            order.push(k);
        }
        // w.mov has no range of its own: the timeline's
        assert_eq!(order, ["video|C:/v.mov|15|Rec709Video|1", "video|C:/v.mov|115|Rec709Video|1", "video|C:/w.mov|15|Rec709Video|1"]);
        // no In / Out: nothing kept
        r.keep_range = None;
        assert!(!r.kept("video|C:/v.mov|115|Rec709Video|1", ""));
    }

    /// The local copies of a sequence: making room deletes the oldest copies, never the folder's
    /// `source.txt` (the oldest file of every folder: once gone, the folder's copies never expired and
    /// the Settings list lost their origin); and the list shows every copied sequence, PNG, DPX,
    /// TIFF or JPEG as well as EXR (only EXR frames were counted: an image sequence was not listed).
    #[test]
    fn sequence_copies_keep_their_origin_and_are_all_listed() {
        const A: &str = "00000000aaaaaaaa";
        const B: &str = "00000000bbbbbbbb";
        let dir = std::env::temp_dir().join(format!("adam_mirror_{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        let old = std::time::SystemTime::now() - std::time::Duration::from_secs(3600);
        let file = |d: &str, name: &str, len: usize, age: u64| {
            std::fs::create_dir_all(dir.join(d)).unwrap();
            let p = dir.join(d).join(name);
            std::fs::write(&p, vec![7u8; len]).unwrap();
            std::fs::File::options().append(true).open(&p).unwrap().set_modified(old + std::time::Duration::from_secs(age)).unwrap();
        };
        file(A, "source.txt", 10, 0);
        file(A, "plate.0001.png", 1000, 10);
        file(A, "plate.0002.png", 1000, 20);
        file(B, "source.txt", 10, 1);
        file(B, "shot.0001.exr", 1000, 30);
        // room for 1000 more bytes within 3020: the oldest copy goes, the origins stay (whatever
        // the drive's free space: a machine with under 20 GB free took everything)
        assert!(make_room_within(&dir, 1000, |_| 3020));
        assert!(dir.join(A).join(ORIGIN).is_file() && dir.join(B).join(ORIGIN).is_file());
        assert!(!dir.join(A).join("plate.0001.png").exists());
        assert!(dir.join(A).join("plate.0002.png").exists() && dir.join(B).join("shot.0001.exr").exists());
        let list = listing_in(&dir);
        let mut seen: Vec<(String, usize, u64)> = list.iter().map(|e| (e.key.clone(), e.files, e.bytes)).collect();
        seen.sort();
        assert_eq!(seen, [(A.to_string(), 1, 1000), (B.to_string(), 1, 1000)]);
        let _ = std::fs::remove_dir_all(&dir);
    }

    /// The folder of the copies is the user's to choose: what is theirs in it is never counted,
    /// listed or removed (every file of its folders was, by *Clear* and past the size limit).
    #[test]
    fn the_users_own_files_in_the_folder_of_the_copies_are_left_alone() {
        let dir = std::env::temp_dir().join(format!("adam_mirror_theirs_{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        let ours = "0123456789abcdef";
        let theirs = [
            "notes.txt",
            "footage/shot.0001.exr",
            "footage/shot.0002.part",
            // named like a folder of copies, or with its file, but not both
            "fedcba9876543210/plate.0001.exr",
            "archive/source.txt",
            "archive/plate.0001.exr",
            "0123456789ABCDEF0/source.txt",
        ];
        let write = |name: &str| {
            let p = dir.join(name);
            std::fs::create_dir_all(p.parent().unwrap()).unwrap();
            std::fs::write(&p, [7; 100]).unwrap();
        };
        theirs.iter().for_each(|f| write(f));
        let fill = || ["source.txt", "plate.0001.exr", "plate.0002.exr"].iter().for_each(|f| write(&format!("{ours}/{f}")));
        let kept = |what: &str| theirs.iter().for_each(|f| assert!(dir.join(f).is_file(), "{what} removed {f}"));
        let copies = || files_of(&dir.join(ours)).count();
        fill();
        assert_eq!(copies_size(&dir), 200);
        assert_eq!(listing_in(&dir).iter().map(|e| (e.key.as_str(), e.files)).collect::<Vec<_>>(), [(ours, 2)]);
        assert!(make_room_within(&dir, 50, |held| {
            assert_eq!(held, 200, "only the copies count");
            150
        }));
        kept("making room");
        assert_eq!(copies(), 1);
        assert!(!make_room_within(&dir, 50, |_| 0));
        kept("a limit of zero");
        assert_eq!(copies(), 0);
        fill();
        clear_in(&dir);
        kept("Clear");
        assert_eq!(copies(), 0);
        fill();
        expire_in(&dir, std::time::SystemTime::now() + std::time::Duration::from_secs(60));
        kept("the removal of old copies");
        assert!(!dir.join(ours).exists());
        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn png_sequence_frame_becomes_ready() {
        // a PNG frame decoded ahead: ready for playback, its pixels handed back without rereading
        let dir = std::env::temp_dir().join(format!("adam_seq_png_{}", std::process::id()));
        std::fs::create_dir_all(&dir).unwrap();
        let f = dir.join("shot.0007.png");
        let mut buf = Vec::new();
        {
            let mut enc = png::Encoder::new(&mut buf, 4, 2);
            enc.set_color(png::ColorType::Rgb);
            enc.set_depth(png::BitDepth::Eight);
            let mut w = enc.write_header().unwrap();
            w.write_image_data(&[200u8; 4 * 2 * 3]).unwrap();
        }
        std::fs::write(&f, &buf).unwrap();
        let p = f.to_string_lossy().to_string();
        let names = [crate::RGBA.to_string()];
        assert!(!is_ready(&p, 1, &names));
        assert!(image_claim(&f));
        assert!(!image_claim(&f), "being decoded: not claimed twice");
        prefetch_image(&f);
        assert!(is_ready(&p, 1, &names) && is_ready(&p, 0, &names));
        let (space, w, h) = image_meta(&f).expect("space and size kept");
        assert_eq!((w, h), (4, 2));
        let tiles = ram_get(&image_key(&p, space, 0)).expect("tiles in the RAM cache");
        assert!(!tiles.is_float());
        assert!(ram_get(&image_key(&p, space, 1)).is_some(), "proxy in the RAM cache");
        assert!(!image_claim(&f), "already decoded: not claimed again");
        // its ready mark lost (a small level evicted): the claim puts it back
        if let Ok(mut r) = ram().lock() {
            r.ready.clear();
        }
        assert!(!is_ready(&p, 1, &names));
        assert!(!image_claim(&f));
        assert!(is_ready(&p, 1, &names), "marked ready again");
        // a missing frame does not block playback either
        let gone = dir.join("shot.0008.png");
        prefetch_image(&gone);
        assert!(is_ready(&gone.to_string_lossy(), 1, &names));
        let _ = std::fs::remove_dir_all(&dir);
    }

    /// Throughput of the image prefetch on a real sequence: `GEAR_COMP_PNG_BENCH=<pattern ####>`
    /// (frames 1..24, 16 decoded at once like the prefetch worker); prints frames per second.
    #[test]
    fn png_prefetch_throughput() {
        let Some(pat) = std::env::var("GEAR_COMP_PNG_BENCH").ok() else { return };
        let n = std::env::var("GEAR_COMP_PNG_BENCH_N").ok().and_then(|v| v.parse().ok()).unwrap_or(24);
        let threads = std::env::var("GEAR_COMP_PNG_BENCH_T").ok().and_then(|v| v.parse().ok()).unwrap_or(16);
        let pool = rayon::ThreadPoolBuilder::new().num_threads(threads).build().unwrap();
        let paths: Vec<PathBuf> = (1..=n).map(|f| PathBuf::from(frame_path(&pat, f))).collect();
        let t0 = std::time::Instant::now();
        pool.scope(|sc| {
            for p in &paths {
                sc.spawn(move |_| {
                    if image_claim(p) {
                        prefetch_image(p);
                    }
                });
            }
        });
        let dt = t0.elapsed().as_secs_f64();
        let (used, _) = ram_usage();
        let (space, w, h) = image_meta(&paths[0]).expect("decoded");
        println!("{n} frames {w}x{h} ({space:?}) in {dt:.2} s = {:.1} frames/s; RAM {} MB", n as f64 / dt, used >> 20);
    }

    /// The direct bytes → tiles path gives the same tiles as the float image path (8 and 16
    /// bits, rgb and rgba, sRGB), to the rounding of a half.
    #[test]
    fn packed_tiles_match_image_tiles() {
        for (sixteen, rgba) in [(false, true), (true, false), (false, false), (true, true)] {
            let (w, h) = (300u32, 70u32);
            let ch = if rgba { 4 } else { 3 };
            let mut buf = Vec::new();
            {
                let mut enc = png::Encoder::new(&mut buf, w, h);
                enc.set_color(if rgba { png::ColorType::Rgba } else { png::ColorType::Rgb });
                enc.set_depth(if sixteen { png::BitDepth::Sixteen } else { png::BitDepth::Eight });
                let mut wr = enc.write_header().unwrap();
                let n = (w * h) as usize * ch * if sixteen { 2 } else { 1 };
                let mut seed = 12345u32;
                let data: Vec<u8> = (0..n)
                    .map(|_| {
                        seed = seed.wrapping_mul(1664525).wrapping_add(1013904223);
                        (seed >> 24) as u8
                    })
                    .collect();
                wr.write_image_data(&data).unwrap();
            }
            let dir = std::env::temp_dir().join(format!("adam_packed_{}_{sixteen}_{rgba}", std::process::id()));
            std::fs::create_dir_all(&dir).unwrap();
            let f = dir.join("t.0001.png");
            std::fs::write(&f, &buf).unwrap();
            let pk = image_io::decode_packed(&f).unwrap().expect("png");
            assert_eq!(pk.has_alpha(), rgba);
            let direct = crate::packed_tiles(&pk, image_io::InputSpace::Srgb);
            let via = crate::image_tiles(image_io::decode(&f).unwrap(), image_io::InputSpace::Srgb);
            assert_eq!(direct.data.len(), via.data.len());
            let mut worst = 0i32;
            for (a, b) in direct.data.iter().zip(via.data.iter()) {
                for sh in [0, 16] {
                    let (x, y) = (((a >> sh) & 0xffff) as u16, ((b >> sh) & 0xffff) as u16);
                    let (fx, fy) = (half::f16::from_bits(x).to_f32(), half::f16::from_bits(y).to_f32());
                    assert!((fx - fy).abs() <= 2e-3 * fx.abs().max(1e-3), "sixteen {sixteen} rgba {rgba}: {fx} vs {fy}");
                    worst = worst.max((x as i32 - y as i32).abs());
                }
            }
            assert!(worst <= 1, "sixteen {sixteen} rgba {rgba}: {worst} ulp");
            let _ = std::fs::remove_dir_all(&dir);
        }
    }

    #[test]
    fn frame_paths() {
        assert_eq!(frame_path("C:/a/b_v03.####.exr", 12), "C:/a/b_v03.0012.exr");
        assert_eq!(frame_path("x.#.exr", 7), "x.7.exr");
        assert_eq!(split_digits("Reveal_V01_v03.0001.exr").unwrap(), ("Reveal_V01_v03.".into(), "0001".into(), ".exr".into()));
    }

    #[test]
    fn frame_tokens() {
        // every notation, same file
        for p in ["/s/a.####.exr", "/s/a.%04d.exr", "/s/a.$F4.exr", "/s/a.@@@@.exr"] {
            assert!(is_pattern(p), "{p}");
            assert_eq!(frame_path(p, 12), "/s/a.0012.exr", "{p}");
            assert_eq!(to_hashes(p), "/s/a.####.exr", "{p}");
        }
        // no padding
        for p in ["a.#.exr", "a.%d.exr", "a.$F.exr", "a.@.exr"] {
            assert_eq!(frame_path(p, 7), "a.7.exr", "{p}");
            assert_eq!(frame_path(p, 1234), "a.1234.exr", "{p}");
        }
        assert_eq!(frame_path("a_$F3-b.png", 5), "a_005-b.png");
        // $F3_b is a variable named F3_b, not a frame number
        assert!(!is_pattern("a_$F3_b.png"));
        assert_eq!(frame_path("a.%4d.exr", 5), "a.0005.exr");
        // longer numbers than the padding, negative frames (sign counted, like printf)
        assert_eq!(frame_path("a.####.exr", 12345), "a.12345.exr");
        assert_eq!(frame_path("a.####.exr", -5), "a.-005.exr");
        assert_eq!(frame_path("a.%d.exr", -12), "a.-12.exr");
        // the last token counts
        assert_eq!(frame_path("/v###/a.####.exr", 3), "/v###/a.0003.exr");
        // in a folder's name, # and %d are part of the name
        for p in ["X:/shots/take#2/plate.exr", "X:\\out\\v#2\\comp.exr", "/r/100%done/a.exr", "/r/$F4/a.exr"] {
            assert!(!is_pattern(p), "{p}");
            assert_eq!(frame_path(p, 3), p);
        }
        assert_eq!(frame_path("X:/shots/take#2/plate.####.exr", 7), "X:/shots/take#2/plate.0007.exr");
        assert!(matches_pattern("X:/shots/take#2/plate.####.exr", "X:/shots/take#2/plate.0012.exr"));
        // not frame numbers
        for p in ["logo@2x.png", "/home/user@host/a.exr", "shot @ night.exr", "$FOO/a.exr", "a_%x.exr", "50%.exr", "plain.exr"] {
            assert!(!is_pattern(p), "{p}");
            assert_eq!(frame_path(p, 3), p);
        }
        // parsing back
        assert!(matches_pattern("/s/a.%04d.exr", "/s/a.0012.exr"));
        assert!(matches_pattern("/s/a.$F4.exr", "/s/a.-005.exr"));
        assert!(matches_pattern("/s/a.####.exr", "/s/a.10000.exr"));
        assert!(!matches_pattern("/s/a.####.exr", "/s/a.012.exr"));
        assert!(!matches_pattern("/s/a.####.exr", "/s/b.0012.exr"));
        assert_eq!(cfg!(windows), matches_pattern("/S/A.$F4.EXR", "/s/a.0012.exr"));
        assert_eq!(split_digits("shot.-005.exr").unwrap(), ("shot.".into(), "-005".into(), ".exr".into()));
        assert_eq!(split_digits("shot-0005.exr").unwrap(), ("shot-".into(), "0005".into(), ".exr".into()));
    }

    #[test]
    fn a_picked_frame_finds_frames_past_9999() {
        // 9998..10001 with padding 4: the last two have five digits; plate.009999.exr is another padding
        let dir = std::env::temp_dir().join(format!("adam_seq_10000_{}", std::process::id()));
        std::fs::create_dir_all(&dir).unwrap();
        for f in [9998, 9999, 10000, 10001] {
            std::fs::write(dir.join(format!("plate.{}.exr", frame_number(f, 4))), b"x").unwrap();
        }
        std::fs::write(dir.join("plate.009999.exr"), b"x").unwrap();
        let info = detect(&dir.join("plate.9998.exr")).unwrap();
        assert_eq!((info.first, info.last, info.frame), (9998, 10001, 9998));
        assert_eq!(scan(&info.pattern), Some((9998, 10001)));
        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn a_picked_frame_of_an_unpadded_sequence_finds_them_all() {
        // shot1..shot12 (no padding): any frame picked gives 1-12 (shot10 gave 10-12, two digits
        // taken for a padding of 2); a padded sequence picked at a frame without a leading zero keeps its padding
        let dir = std::env::temp_dir().join(format!("adam_seq_unpadded_{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(&dir).unwrap();
        for f in 1..=12 {
            std::fs::write(dir.join(format!("shot{f}.png")), b"x").unwrap();
            std::fs::write(dir.join(format!("pad.{f:02}.png")), b"x").unwrap();
        }
        let d = dir.to_string_lossy().replace('\\', "/");
        for picked in ["shot10.png", "shot3.png", "shot12.png"] {
            let info = detect(&dir.join(picked)).unwrap();
            assert_eq!((info.first, info.last), (1, 12), "{picked}");
            assert_eq!(info.pattern, format!("{d}/shot#.png"), "{picked}");
            assert_eq!(scan(&info.pattern), Some((1, 12)));
        }
        assert_eq!(detect(&dir.join("shot10.png")).unwrap().frame, 10);
        let info = detect(&dir.join("pad.10.png")).unwrap();
        assert_eq!((info.first, info.last, info.frame), (1, 12, 10));
        assert_eq!(info.pattern, format!("{d}/pad.##.png"));
        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn scan_sequences() {
        // frames -2..3 with a gap at 1, padding 4; another sequence and a stray file beside them
        let dir = std::env::temp_dir().join(format!("adam_seq_scan_{}", std::process::id()));
        std::fs::create_dir_all(&dir).unwrap();
        for f in [-2, -1, 0, 2, 3] {
            std::fs::write(dir.join(format!("plate.{}.exr", frame_number(f, 4))), b"x").unwrap();
        }
        std::fs::write(dir.join("plate.0002.png"), b"x").unwrap();
        std::fs::write(dir.join("plate.002.exr"), b"x").unwrap();
        std::fs::write(dir.join("other.0001.exr"), b"x").unwrap();
        let d = dir.to_string_lossy().replace('\\', "/");
        for p in ["plate.####.exr", "plate.%04d.exr", "plate.$F4.exr", "plate.@@@@.exr"] {
            let pat = format!("{d}/{p}");
            assert_eq!(scan_frames(&pat), vec![-2, -1, 0, 2, 3], "{p}");
            assert_eq!(scan(&pat), Some((-2, 3)));
        }
        assert_eq!(scan(&format!("{d}/nothing.####.exr")), None);
        // one picked frame: the whole sequence, negative frames included
        let info = detect(&dir.join("plate.0002.exr")).unwrap();
        assert_eq!((info.first, info.last, info.frame), (-2, 3, 2));
        assert_eq!(info.pattern, format!("{d}/plate.####.exr"));
        let info = detect(&dir.join("plate.-002.exr")).unwrap();
        assert_eq!((info.first, info.last, info.frame), (-2, 3, -2));
        assert_eq!(info.pattern, format!("{d}/plate.####.exr"));
        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn a_number_too_wide_for_a_frame_is_part_of_the_name() {
        // a space written %20 before a d, a width no frame has, a width the formatting refuses: plain names
        for p in ["C:/plates/my%20draft.png", "a.%70000d.exr", "a.$F999999999.exr", "a.%99999999999999999999999d.exr", "a.#############.exr"] {
            assert!(!is_pattern(p), "{p}");
            assert_eq!(frame_path(p, 7), p);
        }
        // the widths in use are tokens as before
        for (p, f) in [("a.%04d.exr", "a.0007.exr"), ("a.%d.exr", "a.7.exr"), ("a.%12d.exr", "a.000000000007.exr"), ("a.$F4.exr", "a.0007.exr"), ("a.$F.exr", "a.7.exr"), ("a.####.exr", "a.0007.exr")] {
            assert_eq!(frame_path(p, 7), f, "{p}");
        }
    }
}
